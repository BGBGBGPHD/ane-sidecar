//! TEI-style continuous micro-batching scheduler for ANE embedding inference.
//!
//! Coalesces concurrent single-string and multi-string `POST /v1/embeddings` requests into
//! static ANE batches (up to `max_batch_size = 8`) within a configurable wait window
//! (default `1.5 ms`, overridable via `ANE_SIDECAR_BATCH_WAIT_MS`). Dispatches immediately
//! the instant a full batch arrives, and pipelines batches across the multi-handle CoreML pool.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use anyhow::{anyhow, Result};
use serde::Serialize;
use tokio::runtime::Handle;
use tokio::sync::mpsc::error::TryRecvError;
use tokio::sync::{mpsc, oneshot, Notify, Semaphore};
use tokio::time::Instant as TokioInstant;

use ane_coreml::{
    current_thermal_state, default_pool_size, GpuSnapshot, QosClass, ScopedThreadQos, ThermalState,
};
use ane_engine::{AneEmbedder, EmbeddingOutput};

/// Bounded scheduler queue capacity.
pub const DEFAULT_QUEUE_CAPACITY: usize = 1024;
/// Default maximum coalesced batch size (matches ANE `b=8` compiled functions).
pub const DEFAULT_MAX_BATCH_SIZE: usize = 8;
/// Default micro-batch wait window (`1.5 ms`).
pub const DEFAULT_WAIT_WINDOW: Duration = Duration::from_micros(1500);
/// Environment variable overriding the wait window in floating-point milliseconds.
pub const BATCH_WAIT_MS_ENV: &str = "ANE_SIDECAR_BATCH_WAIT_MS";
/// Environment variable toggling foreground-safe interactive pacing (`1`/`true`/`yes`).
pub const INTERACTIVE_ENV: &str = "ANE_SIDECAR_INTERACTIVE";
/// Environment variable selecting worker thread QoS (`default`/`utility`/`background`).
pub const QOS_ENV: &str = "ANE_SIDECAR_QOS";
/// Upper clamp for `ANE_SIDECAR_BATCH_WAIT_MS` to guard against extreme values.
const MAX_WAIT_WINDOW_MS: f64 = 60_000.0;
/// Quiet duration after a multi-item batch before returning to 0 ms fast-flush mode.
const BURST_QUIET_RESET: Duration = Duration::from_millis(50);
/// Maximum recursive bisection depth when isolating a poisoned item inside a failing batch.
const MAX_BISECT_DEPTH: usize = 4;
/// Hard upper bound on executor calls spent on a single batch (prevents `2N - 1` retry storms).
const MAX_TOTAL_EXEC_CALLS_PER_BATCH: usize = 9;

/// Configuration for [`EmbedBatcher`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BatcherConfig {
    /// Maximum number of items coalesced into a single dispatched batch.
    pub max_batch_size: usize,
    /// Maximum time to wait for additional items after the first item arrives.
    pub wait_window: Duration,
    /// Whether `wait_window` was explicitly configured (disables adaptive 0 ms idle flush).
    pub explicit_wait_window: bool,
    /// Enable foreground-safe adaptive batch throttling & pacing based on GPU/thermal load.
    pub interactive: bool,
    /// Thread QoS class applied to blocking inference worker threads.
    pub qos: QosClass,
}

impl Default for BatcherConfig {
    fn default() -> Self {
        Self {
            max_batch_size: DEFAULT_MAX_BATCH_SIZE,
            wait_window: DEFAULT_WAIT_WINDOW,
            explicit_wait_window: false,
            interactive: false,
            qos: QosClass::Default,
        }
    }
}

fn parse_env_bool(raw: &str) -> bool {
    matches!(
        raw.trim().to_ascii_lowercase().as_str(),
        "1" | "true" | "yes" | "on"
    )
}

impl BatcherConfig {
    /// Build configuration from defaults, overriding fields from environment variables.
    pub fn from_env() -> Self {
        let mut cfg = Self::default();
        if let Ok(raw) = std::env::var(BATCH_WAIT_MS_ENV) {
            if let Some(window) = parse_wait_window_ms(&raw) {
                cfg.wait_window = window;
                cfg.explicit_wait_window = true;
            }
        }
        if let Ok(raw) = std::env::var(INTERACTIVE_ENV) {
            cfg.interactive = parse_env_bool(&raw);
        }
        if let Ok(raw) = std::env::var(QOS_ENV) {
            if let Ok(parsed) = raw.parse::<QosClass>() {
                cfg.qos = parsed;
            }
        } else if cfg.interactive {
            cfg.qos = QosClass::Utility;
        }
        cfg
    }
}

/// Parse a millisecond wait-window string into a [`Duration`].
///
/// Returns `None` for empty, unparseable, negative, or non-finite values.
pub fn parse_wait_window_ms(raw: &str) -> Option<Duration> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let ms = trimmed.parse::<f64>().ok()?;
    if !ms.is_finite() || ms < 0.0 {
        return None;
    }
    let clamped = ms.min(MAX_WAIT_WINDOW_MS);
    Some(Duration::from_secs_f64(clamped / 1000.0))
}

#[derive(Debug)]
struct AdaptiveThrottle {
    interactive: AtomicBool,
    base_max_batch: usize,
    effective_max_batch: AtomicUsize,
    pacing_us: AtomicU64,
    throttled: AtomicBool,
    thermal_level: AtomicU8,
    qos_class: AtomicU8,
}

impl AdaptiveThrottle {
    fn new(config: BatcherConfig) -> Self {
        let base_max_batch = config.max_batch_size.max(1);
        Self {
            interactive: AtomicBool::new(config.interactive),
            base_max_batch,
            effective_max_batch: AtomicUsize::new(base_max_batch),
            pacing_us: AtomicU64::new(0),
            throttled: AtomicBool::new(false),
            thermal_level: AtomicU8::new(current_thermal_state().as_u8()),
            qos_class: AtomicU8::new(config.qos.as_u8()),
        }
    }

    fn effective_max_batch(&self) -> usize {
        self.effective_max_batch.load(Ordering::Relaxed).max(1)
    }

    fn pacing_delay(&self) -> Duration {
        Duration::from_micros(self.pacing_us.load(Ordering::Relaxed))
    }

    fn is_throttled(&self) -> bool {
        self.throttled.load(Ordering::Relaxed)
    }

    fn update_from_telemetry(&self, gpu: &GpuSnapshot, thermal: ThermalState) {
        self.thermal_level.store(thermal.as_u8(), Ordering::Relaxed);
        let interactive = self.interactive.load(Ordering::Relaxed);
        let (eff_batch, pacing_us, throttled) = if thermal >= ThermalState::Serious {
            (1, 6_000u64, true)
        } else if interactive {
            let busy = gpu.device_util_pct.is_some_and(|u| u >= 45.0)
                || gpu.gpu_power_watts.is_some_and(|w| w >= 3.0)
                || thermal == ThermalState::Fair;
            let moderate = gpu.device_util_pct.is_some_and(|u| u >= 30.0)
                || gpu.gpu_power_watts.is_some_and(|w| w >= 1.8);
            if busy {
                (1, 5_000u64, true)
            } else if moderate {
                (2.min(self.base_max_batch), 1_500u64, true)
            } else {
                (self.base_max_batch, 0u64, false)
            }
        } else {
            (self.base_max_batch, 0u64, false)
        };
        self.effective_max_batch
            .store(eff_batch.max(1), Ordering::Relaxed);
        self.pacing_us.store(pacing_us, Ordering::Relaxed);
        self.throttled.store(throttled, Ordering::Relaxed);
    }
}

#[derive(Debug, Default)]
struct BatcherStats {
    batches_executed: AtomicU64,
    coalesced_items: AtomicU64,
    max_batch_seen: AtomicU64,
}

impl BatcherStats {
    fn record_batch(&self, batch_len: usize) {
        let len_u64 = batch_len as u64;
        self.batches_executed.fetch_add(1, Ordering::Relaxed);
        self.coalesced_items.fetch_add(len_u64, Ordering::Relaxed);
        self.max_batch_seen.fetch_max(len_u64, Ordering::Relaxed);
    }

    fn snapshot(&self, wait_window: Duration, throttle: &AdaptiveThrottle) -> BatcherStatsSnapshot {
        let batches_executed = self.batches_executed.load(Ordering::Relaxed);
        let coalesced_items = self.coalesced_items.load(Ordering::Relaxed);
        let max_batch_seen = self.max_batch_seen.load(Ordering::Relaxed);
        let avg_batch_size = if batches_executed == 0 {
            0.0
        } else {
            (coalesced_items as f64) / (batches_executed as f64)
        };
        BatcherStatsSnapshot {
            batches_executed,
            coalesced_items,
            avg_batch_size,
            max_batch_seen,
            wait_window_ms: wait_window.as_secs_f64() * 1000.0,
            interactive: throttle.interactive.load(Ordering::Relaxed),
            qos: QosClass::from_u8(throttle.qos_class.load(Ordering::Relaxed)).to_string(),
            thermal_state: ThermalState::from_u8(throttle.thermal_level.load(Ordering::Relaxed))
                .to_string(),
            throttle_active: throttle.throttled.load(Ordering::Relaxed),
            effective_max_batch: throttle.effective_max_batch(),
            pacing_ms: throttle.pacing_delay().as_secs_f64() * 1000.0,
        }
    }
}

/// Serializable point-in-time snapshot of continuous batcher telemetry.
#[derive(Debug, Clone, Serialize, Default)]
pub struct BatcherStatsSnapshot {
    pub batches_executed: u64,
    pub coalesced_items: u64,
    pub avg_batch_size: f64,
    pub max_batch_seen: u64,
    pub wait_window_ms: f64,
    pub interactive: bool,
    pub qos: String,
    pub thermal_state: String,
    pub throttle_active: bool,
    pub effective_max_batch: usize,
    pub pacing_ms: f64,
}

impl BatcherStatsSnapshot {
    /// Zero-initialized snapshot carrying the active `wait_window`.
    pub fn empty(wait_window: Duration) -> Self {
        Self {
            batches_executed: 0,
            coalesced_items: 0,
            avg_batch_size: 0.0,
            max_batch_seen: 0,
            wait_window_ms: wait_window.as_secs_f64() * 1000.0,
            interactive: false,
            qos: QosClass::Default.to_string(),
            thermal_state: current_thermal_state().to_string(),
            throttle_active: false,
            effective_max_batch: DEFAULT_MAX_BATCH_SIZE,
            pacing_ms: 0.0,
        }
    }
}

struct BatchItem {
    text: String,
    reply: oneshot::Sender<Result<EmbeddingOutput>>,
}

type BatchExecutor = Arc<dyn Fn(&[String]) -> Result<Vec<EmbeddingOutput>> + Send + Sync>;

/// Error variant preserving ownership of unsubmitted inputs when the batcher is closed.
pub(crate) enum SubmitError {
    Closed(Vec<String>),
    Failed(anyhow::Error),
}

/// Continuous micro-batching scheduler handle for [`AneEmbedder`].
///
/// Cloning is cheap and shares the same background scheduler task. When the last
/// `EmbedBatcher` handle is dropped, the bounded channel closes and the background
/// scheduler exits cleanly after flushing any in-flight items.
#[derive(Clone)]
pub struct EmbedBatcher {
    tx: mpsc::Sender<BatchItem>,
    stats: Arc<BatcherStats>,
    throttle: Arc<AdaptiveThrottle>,
    config: BatcherConfig,
}

impl EmbedBatcher {
    /// Spawn a continuous micro-batching scheduler on the current Tokio runtime.
    ///
    /// # Panics
    /// Panics if called outside a Tokio runtime context. Use [`Self::try_new`] when
    /// a runtime might not be active.
    pub fn new(embedder: Arc<AneEmbedder>, config: BatcherConfig) -> Self {
        Self::try_new(embedder, config)
            .expect("EmbedBatcher::new must be called inside a Tokio runtime")
    }

    /// Spawn a continuous micro-batching scheduler if a Tokio runtime is currently active.
    pub fn try_new(embedder: Arc<AneEmbedder>, config: BatcherConfig) -> Option<Self> {
        let handle = Handle::try_current().ok()?;
        let executor: BatchExecutor =
            Arc::new(move |texts: &[String]| embedder.embed_batch_serial(texts));
        let max_in_flight = default_pool_size().max(1);
        Some(Self::spawn_with_executor(
            &handle,
            executor,
            config,
            max_in_flight,
        ))
    }

    fn spawn_with_executor(
        handle: &Handle,
        executor: BatchExecutor,
        mut config: BatcherConfig,
        max_in_flight: usize,
    ) -> Self {
        config.max_batch_size = config.max_batch_size.max(1);
        let max_in_flight = max_in_flight.max(1);
        let (tx, rx) = mpsc::channel::<BatchItem>(DEFAULT_QUEUE_CAPACITY);
        let stats = Arc::new(BatcherStats::default());
        let stats_for_task = Arc::clone(&stats);
        let throttle = Arc::new(AdaptiveThrottle::new(config));
        let throttle_for_task = Arc::clone(&throttle);
        let semaphore = Arc::new(Semaphore::new(max_in_flight));

        handle.spawn(run_scheduler(
            rx,
            executor,
            config,
            stats_for_task,
            throttle_for_task,
            semaphore,
        ));

        Self {
            tx,
            stats,
            throttle,
            config,
        }
    }

    /// Active scheduler configuration.
    pub fn config(&self) -> &BatcherConfig {
        &self.config
    }

    /// Update adaptive foreground-safe throttling from fresh GPU and thermal telemetry.
    pub fn update_telemetry(&self, gpu: &GpuSnapshot, thermal: ThermalState) {
        self.throttle.update_from_telemetry(gpu, thermal);
    }

    /// Returns `true` if the background scheduler task has shut down.
    pub fn is_closed(&self) -> bool {
        self.tx.is_closed()
    }

    /// Snapshot current batching telemetry counters.
    pub fn stats(&self) -> BatcherStatsSnapshot {
        self.stats.snapshot(self.config.wait_window, &self.throttle)
    }

    /// Enqueue one or more texts into the shared scheduler and await their embeddings
    /// in original input order.
    pub async fn embed_texts(&self, texts: Vec<String>) -> Result<Vec<EmbeddingOutput>> {
        match self.embed_texts_or_return(texts).await {
            Ok(outputs) => Ok(outputs),
            Err(SubmitError::Closed(_)) => Err(anyhow!("embedding batcher channel closed")),
            Err(SubmitError::Failed(err)) => Err(err),
        }
    }

    /// Like [`Self::embed_texts`], but returns the original input `Vec<String>` if the
    /// scheduler channel closes before submission so callers can fall back without cloning.
    pub(crate) async fn embed_texts_or_return(
        &self,
        texts: Vec<String>,
    ) -> std::result::Result<Vec<EmbeddingOutput>, SubmitError> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }

        let count = texts.len();
        let chunk_size = self.config.max_batch_size.max(1);
        let mut receivers = Vec::with_capacity(count);
        let mut iter = texts.into_iter();
        let mut sent_in_chunk = 0usize;

        while let Some(text) = iter.next() {
            let (reply_tx, reply_rx) = oneshot::channel();
            let item = BatchItem {
                text,
                reply: reply_tx,
            };
            match self.tx.send(item).await {
                Ok(()) => {
                    receivers.push(reply_rx);
                    sent_in_chunk += 1;
                    // Yield between max_batch_size chunks so large multi-text requests
                    // don't monopolize the queue ahead of concurrent single-text callers.
                    if sent_in_chunk == chunk_size && iter.len() > 0 {
                        sent_in_chunk = 0;
                        tokio::task::yield_now().await;
                    }
                }
                Err(send_err) => {
                    // Only return unsubmitted inputs if nothing has been queued yet.
                    if receivers.is_empty() {
                        let mut unsubmitted = Vec::with_capacity(1 + iter.len());
                        unsubmitted.push(send_err.0.text);
                        unsubmitted.extend(iter);
                        return Err(SubmitError::Closed(unsubmitted));
                    }
                    return Err(SubmitError::Failed(anyhow!(
                        "embedding batcher closed mid-submission"
                    )));
                }
            }
        }

        let mut outputs = Vec::with_capacity(receivers.len());
        for rx in receivers {
            let out = rx
                .await
                .map_err(|_| SubmitError::Failed(anyhow!("embedding batcher dropped reply")))?
                .map_err(SubmitError::Failed)?;
            outputs.push(out);
        }

        Ok(outputs)
    }
}

struct InFlightGuard {
    count: Arc<AtomicUsize>,
    idle_notify: Arc<Notify>,
}

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        if self.count.fetch_sub(1, Ordering::AcqRel) == 1 {
            self.idle_notify.notify_waiters();
        }
    }
}

fn retain_live(batch: &mut Vec<BatchItem>) {
    batch.retain(|item| !item.reply.is_closed());
}

async fn recv_first_live(rx: &mut mpsc::Receiver<BatchItem>) -> Option<BatchItem> {
    loop {
        let item = rx.recv().await?;
        if !item.reply.is_closed() {
            return Some(item);
        }
    }
}

async fn run_scheduler(
    mut rx: mpsc::Receiver<BatchItem>,
    executor: BatchExecutor,
    config: BatcherConfig,
    stats: Arc<BatcherStats>,
    throttle: Arc<AdaptiveThrottle>,
    semaphore: Arc<Semaphore>,
) {
    let wait_window = config.wait_window;
    let in_flight = Arc::new(AtomicUsize::new(0));
    let in_flight_idle = Arc::new(Notify::new());
    let mut last_batch_len: usize = 1;
    let mut last_batch_at: Option<TokioInstant> = None;

    loop {
        let Some(first) = recv_first_live(&mut rx).await else {
            break;
        };

        // Acquire backpressure permit BEFORE coalescing additional items so pending callers
        // stay in the bounded `mpsc` queue rather than stranded in a local batch vector.
        let Ok(permit) = Arc::clone(&semaphore).acquire_owned().await else {
            let _ = first
                .reply
                .send(Err(anyhow!("embedding batcher semaphore closed")));
            break;
        };

        // Drop cancelled callers immediately instead of wasting an ANE dispatch.
        if first.reply.is_closed() {
            drop(permit);
            continue;
        }

        let cur_max_batch = throttle.effective_max_batch();
        let mut batch = Vec::with_capacity(cur_max_batch);
        batch.push(first);

        // Opportunistically drain already-queued live items without waiting.
        drain_ready(&mut rx, &mut batch, cur_max_batch);

        // Adaptive fast flush: dispatch a lone queued item immediately (0 ms wait) when
        // truly idle, avoiding the c=1 stall while keeping coalescing active during bursts
        // (even in the brief instant `in_flight` hits 0 between c=8 waves).
        let burst_active =
            last_batch_len > 1 && last_batch_at.is_some_and(|t| t.elapsed() < BURST_QUIET_RESET);
        let idle_single = batch.len() == 1
            && rx.is_empty()
            && !config.explicit_wait_window
            && in_flight.load(Ordering::Acquire) == 0
            && !burst_active;

        // Coalesce additional live arrivals up to `wait_window`, flushing immediately
        // the instant `batch.len() == cur_max_batch`.
        if batch.len() < cur_max_batch && !wait_window.is_zero() && !idle_single {
            let deadline = TokioInstant::now() + wait_window;
            while batch.len() < cur_max_batch {
                match tokio::time::timeout_at(deadline, rx.recv()).await {
                    Ok(Some(item)) => {
                        if !item.reply.is_closed() {
                            batch.push(item);
                        }
                    }
                    Ok(None) => break, // Channel closed; flush remaining items cleanly.
                    Err(_) => break,   // Wait window elapsed; flush now.
                }
            }
        }

        // Wait via `Notify` (zero polling) for prior in-flight work to drain when throttled
        // so at most 1 ANE call runs concurrently.
        if throttle.is_throttled() {
            while in_flight.load(Ordering::Acquire) > 0 {
                let notified = in_flight_idle.notified();
                if in_flight.load(Ordering::Acquire) == 0 {
                    break;
                }
                notified.await;
            }
        }

        // Re-prune callers that disconnected during coalescing or throttle drain.
        retain_live(&mut batch);
        if batch.is_empty() {
            drop(permit);
            continue;
        }

        stats.record_batch(batch.len());
        last_batch_len = batch.len();
        last_batch_at = Some(TokioInstant::now());
        in_flight.fetch_add(1, Ordering::AcqRel);
        let in_flight_guard = InFlightGuard {
            count: Arc::clone(&in_flight),
            idle_notify: Arc::clone(&in_flight_idle),
        };
        let exec = Arc::clone(&executor);
        let delay = throttle.pacing_delay();
        let qos = QosClass::from_u8(throttle.qos_class.load(Ordering::Relaxed));
        tokio::task::spawn_blocking(move || {
            let _permit = permit;
            let _in_flight = in_flight_guard;
            let _qos_guard = ScopedThreadQos::enter(qos);
            dispatch_batch(&*exec, batch);
        });

        if !delay.is_zero() {
            tokio::time::sleep(delay).await;
        }
    }
}

fn drain_ready(rx: &mut mpsc::Receiver<BatchItem>, batch: &mut Vec<BatchItem>, max_batch: usize) {
    while batch.len() < max_batch {
        match rx.try_recv() {
            Ok(item) => {
                if !item.reply.is_closed() {
                    batch.push(item);
                }
            }
            Err(TryRecvError::Empty | TryRecvError::Disconnected) => break,
        }
    }
}

fn dispatch_batch(
    executor: &(dyn Fn(&[String]) -> Result<Vec<EmbeddingOutput>> + Send + Sync),
    mut batch: Vec<BatchItem>,
) {
    retain_live(&mut batch);
    if batch.is_empty() {
        return;
    }
    let mut calls_used = 0usize;
    let _ = dispatch_items_bounded(executor, batch, 0, &mut calls_used);
}

fn try_run_items(
    executor: &(dyn Fn(&[String]) -> Result<Vec<EmbeddingOutput>> + Send + Sync),
    mut items: Vec<BatchItem>,
    calls_used: &mut usize,
) -> std::result::Result<(), (Vec<BatchItem>, String)> {
    retain_live(&mut items);
    if items.is_empty() {
        return Ok(());
    }
    *calls_used += 1;
    let texts: Vec<String> = items.iter().map(|i| i.text.clone()).collect();
    match executor(&texts) {
        Ok(outputs) if outputs.len() == items.len() => {
            for (item, output) in items.into_iter().zip(outputs) {
                let _ = item.reply.send(Ok(output));
            }
            Ok(())
        }
        Ok(outputs) => {
            let msg = format!(
                "embedding batch size mismatch: requested {}, got {}",
                items.len(),
                outputs.len()
            );
            Err((items, msg))
        }
        Err(err) => Err((items, err.to_string())),
    }
}

/// Circuit-broken sibling-probe bisection:
/// - Probes both halves before recursing deeper.
/// - If BOTH halves fail, treats the error as systemic/persistent and fails remaining items
///   immediately (at most 3 executor calls total for any batch size `N`).
/// - If one half succeeds, delivers it and recurses only into the failing half up to
///   `MAX_BISECT_DEPTH` and `MAX_TOTAL_EXEC_CALLS_PER_BATCH`.
fn dispatch_items_bounded(
    executor: &(dyn Fn(&[String]) -> Result<Vec<EmbeddingOutput>> + Send + Sync),
    items: Vec<BatchItem>,
    depth: usize,
    calls_used: &mut usize,
) -> bool {
    let mut items = items;
    retain_live(&mut items);
    if items.is_empty() {
        return true;
    }

    match try_run_items(executor, items, calls_used) {
        Ok(()) => true,
        Err((failed, err_msg)) => {
            if failed.len() == 1
                || depth >= MAX_BISECT_DEPTH
                || *calls_used + 2 > MAX_TOTAL_EXEC_CALLS_PER_BATCH
            {
                fail_batch(failed, &err_msg);
                return false;
            }
            bisect_with_circuit_breaker(executor, failed, depth + 1, calls_used)
        }
    }
}

fn bisect_with_circuit_breaker(
    executor: &(dyn Fn(&[String]) -> Result<Vec<EmbeddingOutput>> + Send + Sync),
    mut items: Vec<BatchItem>,
    depth: usize,
    calls_used: &mut usize,
) -> bool {
    let mid = items.len() / 2;
    let right = items.split_off(mid);
    let left = items;

    let left_res = try_run_items(executor, left, calls_used);
    let right_res = try_run_items(executor, right, calls_used);

    match (left_res, right_res) {
        (Ok(()), Ok(())) => true,
        (Err((left_items, left_err)), Err((right_items, right_err))) => {
            // Both halves failed: systemic/persistent backend failure -> trip circuit immediately.
            fail_batch(left_items, &left_err);
            fail_batch(right_items, &right_err);
            false
        }
        (Ok(()), Err((right_items, right_err))) => {
            if right_items.len() == 1
                || depth >= MAX_BISECT_DEPTH
                || *calls_used + 2 > MAX_TOTAL_EXEC_CALLS_PER_BATCH
            {
                fail_batch(right_items, &right_err);
                return false;
            }
            bisect_with_circuit_breaker(executor, right_items, depth + 1, calls_used)
        }
        (Err((left_items, left_err)), Ok(())) => {
            if left_items.len() == 1
                || depth >= MAX_BISECT_DEPTH
                || *calls_used + 2 > MAX_TOTAL_EXEC_CALLS_PER_BATCH
            {
                fail_batch(left_items, &left_err);
                return false;
            }
            bisect_with_circuit_breaker(executor, left_items, depth + 1, calls_used)
        }
    }
}

fn fail_batch(batch: Vec<BatchItem>, message: &str) {
    for item in batch {
        let _ = item.reply.send(Err(anyhow!("{message}")));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    fn mock_executor() -> BatchExecutor {
        Arc::new(|texts: &[String]| {
            Ok(texts
                .iter()
                .map(|t| EmbeddingOutput {
                    embedding: vec![t.len() as f32, texts.len() as f32],
                    token_count: t.len(),
                    bucket_len: 64,
                })
                .collect())
        })
    }

    #[test]
    fn default_config_and_env_parsing() {
        let cfg = BatcherConfig::default();
        assert_eq!(cfg.max_batch_size, 8);
        assert_eq!(cfg.wait_window, Duration::from_micros(1500));
        assert!(!cfg.explicit_wait_window);

        assert_eq!(parse_wait_window_ms("0"), Some(Duration::ZERO));
        assert_eq!(
            parse_wait_window_ms("1.5"),
            Some(Duration::from_micros(1500))
        );
        assert_eq!(
            parse_wait_window_ms("  2.25 "),
            Some(Duration::from_micros(2250))
        );
        assert_eq!(parse_wait_window_ms(""), None);
        assert_eq!(parse_wait_window_ms("-1.0"), None);
        assert_eq!(parse_wait_window_ms("NaN"), None);
        assert_eq!(parse_wait_window_ms("inf"), None);
        assert_eq!(parse_wait_window_ms("nope"), None);
    }

    #[tokio::test]
    async fn full_batch_flushes_immediately_without_waiting_window() {
        let handle = Handle::current();
        let config = BatcherConfig {
            max_batch_size: 8,
            wait_window: Duration::from_millis(500),
            explicit_wait_window: true,
            ..BatcherConfig::default()
        };
        let batcher = EmbedBatcher::spawn_with_executor(&handle, mock_executor(), config, 2);

        let inputs: Vec<String> = (0..8).map(|i| format!("item-{i}")).collect();
        let start = Instant::now();
        let outputs = batcher.embed_texts(inputs).await.unwrap();
        let elapsed = start.elapsed();

        assert_eq!(outputs.len(), 8);
        assert!(
            elapsed < Duration::from_millis(200),
            "expected immediate flush for full b=8 batch, took {elapsed:?}"
        );

        let snap = batcher.stats();
        assert_eq!(snap.batches_executed, 1);
        assert_eq!(snap.coalesced_items, 8);
        assert!((snap.avg_batch_size - 8.0).abs() < 1e-6);
        assert_eq!(snap.max_batch_seen, 8);
        assert!((snap.wait_window_ms - 500.0).abs() < 1e-6);
    }

    #[tokio::test]
    async fn partial_batch_flushes_after_wait_window() {
        let handle = Handle::current();
        let config = BatcherConfig {
            max_batch_size: 8,
            wait_window: Duration::from_millis(25),
            explicit_wait_window: true,
            ..BatcherConfig::default()
        };
        let batcher = EmbedBatcher::spawn_with_executor(&handle, mock_executor(), config, 1);

        let start = Instant::now();
        let out = batcher.embed_texts(vec!["solo".into()]).await.unwrap();
        let elapsed = start.elapsed();

        assert_eq!(out.len(), 1);
        assert_eq!(out[0].token_count, 4);
        assert!(
            elapsed >= Duration::from_millis(20),
            "expected partial batch to wait for window, took {elapsed:?}"
        );

        let snap = batcher.stats();
        assert_eq!(snap.batches_executed, 1);
        assert_eq!(snap.coalesced_items, 1);
        assert_eq!(snap.max_batch_seen, 1);
    }

    #[tokio::test]
    async fn idle_single_request_flushes_immediately_without_explicit_window() {
        let handle = Handle::current();
        let config = BatcherConfig {
            max_batch_size: 8,
            wait_window: Duration::from_millis(120),
            explicit_wait_window: false,
            ..BatcherConfig::default()
        };
        let batcher = EmbedBatcher::spawn_with_executor(&handle, mock_executor(), config, 1);

        let start = Instant::now();
        let out = batcher.embed_texts(vec!["solo".into()]).await.unwrap();
        let elapsed = start.elapsed();

        assert_eq!(out.len(), 1);
        assert_eq!(out[0].token_count, 4);
        assert!(
            elapsed < Duration::from_millis(40),
            "expected idle single request to bypass wait_window=120ms, took {elapsed:?}"
        );
    }

    #[tokio::test]
    async fn concurrent_requests_coalesce_and_preserve_order() {
        let handle = Handle::current();
        let config = BatcherConfig {
            max_batch_size: 8,
            wait_window: Duration::from_millis(40),
            explicit_wait_window: false,
            ..BatcherConfig::default()
        };
        let batcher = EmbedBatcher::spawn_with_executor(&handle, mock_executor(), config, 2);

        let mut tasks = Vec::new();
        for i in 0..16usize {
            let b = batcher.clone();
            let text = "x".repeat(i + 1);
            tasks.push(tokio::spawn(async move {
                let res = b.embed_texts(vec![text]).await.unwrap();
                assert_eq!(res.len(), 1);
                assert_eq!(res[0].token_count, i + 1);
            }));
        }

        for t in tasks {
            t.await.unwrap();
        }

        let snap = batcher.stats();
        assert_eq!(snap.coalesced_items, 16);
        assert!(
            snap.avg_batch_size > 1.0,
            "expected coalescing, got avg_batch_size={}",
            snap.avg_batch_size
        );
    }

    #[tokio::test]
    async fn multi_item_requests_coalesce_across_callers() {
        let handle = Handle::current();
        let config = BatcherConfig {
            max_batch_size: 8,
            wait_window: Duration::from_millis(100),
            explicit_wait_window: false,
            ..BatcherConfig::default()
        };
        let batcher = EmbedBatcher::spawn_with_executor(&handle, mock_executor(), config, 1);

        let b1 = batcher.clone();
        let b2 = batcher.clone();
        let (r1, r2) = tokio::join!(
            b1.embed_texts(vec!["a".into(), "bb".into(), "ccc".into(), "dddd".into()]),
            b2.embed_texts(vec![
                "eeeee".into(),
                "ffffff".into(),
                "ggggggg".into(),
                "hhhhhhhh".into()
            ]),
        );

        let o1 = r1.unwrap();
        let o2 = r2.unwrap();
        assert_eq!(
            o1.iter().map(|o| o.token_count).collect::<Vec<_>>(),
            vec![1, 2, 3, 4]
        );
        assert_eq!(
            o2.iter().map(|o| o.token_count).collect::<Vec<_>>(),
            vec![5, 6, 7, 8]
        );

        let snap = batcher.stats();
        assert_eq!(snap.coalesced_items, 8);
        assert_eq!(snap.batches_executed, 1);
        assert_eq!(snap.max_batch_seen, 8);
    }

    #[tokio::test]
    async fn fault_isolation_only_fails_poisoned_item_in_batch() {
        let handle = Handle::current();
        let flaky: BatchExecutor = Arc::new(|texts: &[String]| {
            if texts.iter().any(|t| t == "bad-2") {
                return Err(anyhow!("poisoned input"));
            }
            Ok(texts
                .iter()
                .map(|t| EmbeddingOutput {
                    embedding: vec![t.len() as f32],
                    token_count: t.len(),
                    bucket_len: 64,
                })
                .collect())
        });
        let config = BatcherConfig {
            max_batch_size: 4,
            wait_window: Duration::from_millis(50),
            explicit_wait_window: true,
            ..BatcherConfig::default()
        };
        let batcher = EmbedBatcher::spawn_with_executor(&handle, flaky, config, 1);

        let items = ["ok-0", "good-1", "bad-2", "fine-3"];
        let mut handles = Vec::new();
        for text in items {
            let b = batcher.clone();
            handles.push(tokio::spawn(async move {
                b.embed_texts(vec![text.to_string()]).await
            }));
        }

        let r0 = handles.remove(0).await.unwrap();
        let r1 = handles.remove(0).await.unwrap();
        let r2 = handles.remove(0).await.unwrap();
        let r3 = handles.remove(0).await.unwrap();

        assert_eq!(r0.unwrap()[0].token_count, 4);
        assert_eq!(r1.unwrap()[0].token_count, 6);
        assert!(r2.unwrap_err().to_string().contains("poisoned input"));
        assert_eq!(r3.unwrap()[0].token_count, 6);

        let snap = batcher.stats();
        assert_eq!(snap.coalesced_items, 4);
    }

    #[tokio::test]
    async fn head_of_line_slicing_preserves_order_for_large_request() {
        let handle = Handle::current();
        let config = BatcherConfig {
            max_batch_size: 8,
            wait_window: Duration::from_millis(20),
            explicit_wait_window: false,
            ..BatcherConfig::default()
        };
        let batcher = EmbedBatcher::spawn_with_executor(&handle, mock_executor(), config, 2);

        let inputs: Vec<String> = (1..=20).map(|n| "a".repeat(n)).collect();
        let outputs = batcher.embed_texts(inputs).await.unwrap();

        assert_eq!(outputs.len(), 20);
        let counts: Vec<usize> = outputs.iter().map(|o| o.token_count).collect();
        assert_eq!(counts, (1..=20).collect::<Vec<_>>());

        let snap = batcher.stats();
        assert_eq!(snap.coalesced_items, 20);
        assert!(snap.max_batch_seen <= 8);
    }

    #[tokio::test]
    async fn executor_error_propagates_to_all_items_in_batch() {
        let handle = Handle::current();
        let failing: BatchExecutor = Arc::new(|_| Err(anyhow!("simulated ANE failure")));
        let config = BatcherConfig {
            max_batch_size: 8,
            wait_window: Duration::from_millis(5),
            explicit_wait_window: false,
            ..BatcherConfig::default()
        };
        let batcher = EmbedBatcher::spawn_with_executor(&handle, failing, config, 1);

        let err = batcher
            .embed_texts(vec!["one".into(), "two".into()])
            .await
            .unwrap_err();
        assert!(err.to_string().contains("simulated ANE failure"));
    }

    #[tokio::test]
    async fn drop_closes_channel_cleanly() {
        let handle = Handle::current();
        let config = BatcherConfig {
            max_batch_size: 8,
            wait_window: Duration::from_millis(5),
            explicit_wait_window: false,
            ..BatcherConfig::default()
        };
        let batcher = EmbedBatcher::spawn_with_executor(&handle, mock_executor(), config, 1);
        let weak_tx = batcher.tx.downgrade();
        assert!(!batcher.is_closed());
        drop(batcher);
        tokio::task::yield_now().await;
        assert!(weak_tx.upgrade().is_none());
    }

    #[tokio::test]
    async fn burst_active_coalesces_immediately_after_multibatch() {
        let handle = Handle::current();
        let config = BatcherConfig {
            max_batch_size: 8,
            wait_window: Duration::from_millis(25),
            explicit_wait_window: false,
            ..BatcherConfig::default()
        };
        let batcher = EmbedBatcher::spawn_with_executor(&handle, mock_executor(), config, 1);

        // First trigger a multi-item batch (sets last_batch_len > 1).
        let _ = batcher
            .embed_texts(vec!["a".into(), "b".into()])
            .await
            .unwrap();

        // Two requests arriving 5 ms apart immediately after a multi-item batch must
        // coalesce inside the 25 ms window rather than fast-flushing as singles.
        let b1 = batcher.clone();
        let b2 = batcher.clone();
        let t1 = tokio::spawn(async move { b1.embed_texts(vec!["c".into()]).await.unwrap() });
        tokio::time::sleep(Duration::from_millis(5)).await;
        let t2 = tokio::spawn(async move { b2.embed_texts(vec!["d".into()]).await.unwrap() });
        let _ = (t1.await.unwrap(), t2.await.unwrap());

        let snap = batcher.stats();
        assert_eq!(snap.coalesced_items, 4);
        assert_eq!(
            snap.batches_executed, 2,
            "expected follow-up items during burst to coalesce into a single batch"
        );
    }

    #[test]
    fn adaptive_throttle_transitions_cleanly() {
        let cfg = BatcherConfig {
            max_batch_size: 8,
            interactive: true,
            qos: QosClass::Utility,
            ..BatcherConfig::default()
        };
        let throttle = AdaptiveThrottle::new(cfg);

        // Idle -> full batch, no pacing.
        let idle = GpuSnapshot {
            device_util_pct: Some(12.0),
            gpu_power_watts: Some(0.5),
            ..GpuSnapshot::default()
        };
        throttle.update_from_telemetry(&idle, ThermalState::Nominal);
        assert_eq!(throttle.effective_max_batch(), 8);
        assert_eq!(throttle.pacing_delay(), Duration::ZERO);
        assert!(!throttle.is_throttled());

        // Moderate -> clamp to batch=2, 1.5 ms pacing.
        let moderate = GpuSnapshot {
            device_util_pct: Some(35.0),
            gpu_power_watts: Some(1.2),
            ..GpuSnapshot::default()
        };
        throttle.update_from_telemetry(&moderate, ThermalState::Nominal);
        assert_eq!(throttle.effective_max_batch(), 2);
        assert_eq!(throttle.pacing_delay(), Duration::from_micros(1_500));
        assert!(throttle.is_throttled());

        // Busy foreground GPU -> clamp to batch=1, 5 ms pacing.
        let busy = GpuSnapshot {
            device_util_pct: Some(72.0),
            gpu_power_watts: Some(4.5),
            ..GpuSnapshot::default()
        };
        throttle.update_from_telemetry(&busy, ThermalState::Nominal);
        assert_eq!(throttle.effective_max_batch(), 1);
        assert_eq!(throttle.pacing_delay(), Duration::from_micros(5_000));
        assert!(throttle.is_throttled());

        // Thermal serious -> clamp to batch=1, 6 ms pacing even if GPU looks idle.
        throttle.update_from_telemetry(&idle, ThermalState::Serious);
        assert_eq!(throttle.effective_max_batch(), 1);
        assert_eq!(throttle.pacing_delay(), Duration::from_micros(6_000));
        assert!(throttle.is_throttled());

        // Recovery back to idle.
        throttle.update_from_telemetry(&idle, ThermalState::Nominal);
        assert_eq!(throttle.effective_max_batch(), 8);
        assert_eq!(throttle.pacing_delay(), Duration::ZERO);
        assert!(!throttle.is_throttled());
    }

    #[tokio::test]
    async fn cancelled_callers_are_pruned_before_executor_runs() {
        let handle = Handle::current();
        let entered = Arc::new(Notify::new());
        let release = Arc::new(Notify::new());
        let calls = Arc::new(AtomicUsize::new(0));
        let seen_texts = Arc::new(std::sync::Mutex::new(Vec::<String>::new()));

        let entered_bg = Arc::clone(&entered);
        let release_bg = Arc::clone(&release);
        let calls_bg = Arc::clone(&calls);
        let seen_bg = Arc::clone(&seen_texts);
        let exec: BatchExecutor = Arc::new(move |texts: &[String]| {
            let idx = calls_bg.fetch_add(1, Ordering::SeqCst);
            seen_bg.lock().unwrap().extend(texts.iter().cloned());
            if idx == 0 {
                entered_bg.notify_waiters();
                let rt = tokio::runtime::Handle::try_current();
                drop(rt);
                // Block until test releases the first slot.
                let start = Instant::now();
                while start.elapsed() < Duration::from_millis(80) {
                    std::thread::sleep(Duration::from_millis(5));
                }
            }
            let _ = &release_bg;
            Ok(texts
                .iter()
                .map(|t| EmbeddingOutput {
                    embedding: vec![t.len() as f32],
                    token_count: t.len(),
                    bucket_len: 64,
                })
                .collect())
        });

        let config = BatcherConfig {
            max_batch_size: 4,
            wait_window: Duration::ZERO,
            explicit_wait_window: true,
            ..BatcherConfig::default()
        };
        let batcher = EmbedBatcher::spawn_with_executor(&handle, exec, config, 1);

        let b1 = batcher.clone();
        let first_task = tokio::spawn(async move { b1.embed_texts(vec!["first".into()]).await });
        entered.notified().await;

        let b2 = batcher.clone();
        let cancelled_task =
            tokio::spawn(async move { b2.embed_texts(vec!["cancelled".into()]).await });
        tokio::time::sleep(Duration::from_millis(10)).await;
        cancelled_task.abort();
        let _ = cancelled_task.await;

        let first_res = first_task.await.unwrap();
        assert!(first_res.is_ok());
        tokio::time::sleep(Duration::from_millis(30)).await;

        assert_eq!(
            calls.load(Ordering::SeqCst),
            1,
            "cancelled caller must be pruned before running executor"
        );
        assert_eq!(*seen_texts.lock().unwrap(), vec!["first".to_string()]);
    }

    #[tokio::test]
    async fn persistent_failure_trips_circuit_breaker_without_2n_amplification() {
        let handle = Handle::current();
        let calls = Arc::new(AtomicUsize::new(0));
        let calls_bg = Arc::clone(&calls);
        let always_fail: BatchExecutor = Arc::new(move |_texts: &[String]| {
            calls_bg.fetch_add(1, Ordering::SeqCst);
            Err(anyhow!("persistent ANE failure"))
        });

        let config = BatcherConfig {
            max_batch_size: 8,
            wait_window: Duration::from_millis(50),
            explicit_wait_window: true,
            ..BatcherConfig::default()
        };
        let batcher = EmbedBatcher::spawn_with_executor(&handle, always_fail, config, 1);

        let mut tasks = Vec::new();
        for i in 0..8usize {
            let b = batcher.clone();
            tasks.push(tokio::spawn(async move {
                b.embed_texts(vec![format!("item-{i}")]).await
            }));
        }
        for t in tasks {
            assert!(t.await.unwrap().is_err());
        }

        let total_calls = calls.load(Ordering::SeqCst);
        assert!(
            total_calls <= 3,
            "expected circuit breaker to stop at <=3 calls for 8-item persistent failure, got {total_calls}"
        );
    }

    #[tokio::test]
    async fn throttled_mode_drains_via_notify_without_polling() {
        let handle = Handle::current();
        let active = Arc::new(AtomicUsize::new(0));
        let max_active = Arc::new(AtomicUsize::new(0));
        let active_bg = Arc::clone(&active);
        let max_bg = Arc::clone(&max_active);

        let exec: BatchExecutor = Arc::new(move |texts: &[String]| {
            let now = active_bg.fetch_add(1, Ordering::SeqCst) + 1;
            max_bg.fetch_max(now, Ordering::SeqCst);
            std::thread::sleep(Duration::from_millis(10));
            active_bg.fetch_sub(1, Ordering::SeqCst);
            Ok(texts
                .iter()
                .map(|t| EmbeddingOutput {
                    embedding: vec![t.len() as f32],
                    token_count: t.len(),
                    bucket_len: 64,
                })
                .collect())
        });

        let config = BatcherConfig {
            max_batch_size: 4,
            wait_window: Duration::ZERO,
            explicit_wait_window: true,
            interactive: true,
            ..BatcherConfig::default()
        };
        let batcher = EmbedBatcher::spawn_with_executor(&handle, exec, config, 2);
        // Simulate busy foreground GPU so throttling activates (batch=1, pacing=5ms).
        batcher.throttle.update_from_telemetry(
            &GpuSnapshot {
                device_util_pct: Some(80.0),
                gpu_power_watts: Some(4.0),
                ..GpuSnapshot::default()
            },
            ThermalState::Nominal,
        );

        let mut tasks = Vec::new();
        for i in 0..4usize {
            let b = batcher.clone();
            tasks.push(tokio::spawn(async move {
                b.embed_texts(vec![format!("t-{i}")]).await.unwrap()
            }));
        }
        for t in tasks {
            assert_eq!(t.await.unwrap().len(), 1);
        }
        assert_eq!(max_active.load(Ordering::SeqCst), 1);
    }
}
