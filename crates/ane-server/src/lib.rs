//! OpenAI-compatible HTTP server and MCP JSON-RPC 2.0 stdio server for `ane-sidecar`.

pub mod batcher;
pub mod mcp;
pub mod openai;

use std::collections::{HashMap, HashSet};
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::Result;
use serde::Serialize;
use tokio::sync::RwLock;

use ane_coreml::{
    current_thermal_state, sample_gpu_telemetry, ComputePlanReport, ComputeTarget, GpuSnapshot,
    PowerSampler, QosClass,
};
use ane_engine::{resolve_model_dir, AneClipEngine, AneEmbedder, AneReranker, StatefulAneEmbedder};
use ane_index::{default_memory_db_path, spawn_watcher, IndexStore, MemoryStore, WatcherHandle};

pub use batcher::{BatcherConfig, BatcherStatsSnapshot, EmbedBatcher};
pub use mcp::{
    bind_daemon_socket, default_daemon_meta_path, default_daemon_socket_path,
    handle_jsonrpc_message, handle_jsonrpc_message_with_workspace, read_daemon_metadata,
    run_mcp_stdio, run_mcp_uds_proxy, send_uds_register_workspace, serve_mcp_uds,
    write_daemon_metadata, DaemonMetadata, SocketFileGuard,
};
pub use openai::{build_router, serve_http};

const POWER_NONE_BITS: u64 = f64::NAN.to_bits();
const GPU_TELEMETRY_TTL: Duration = Duration::from_millis(1500);
/// Maximum concurrent + queued HTTP requests allowed for stateful long-context embeddings.
pub const MAX_STATEFUL_HTTP_QUEUED: usize = 4;

/// Lock-free server telemetry counters.
#[derive(Debug, Default)]
pub struct ServerStats {
    pub requests_served: AtomicU64,
    pub embed_requests: AtomicU64,
    pub rerank_requests: AtomicU64,
    pub mcp_requests: AtomicU64,
    pub total_tokens_embedded: AtomicU64,
    pub total_tokens_reranked: AtomicU64,
    pub total_latency_us: AtomicU64,
}

/// Serializable point-in-time snapshot of [`ServerStats`].
#[derive(Debug, Clone, Serialize)]
pub struct ServerStatsSnapshot {
    pub requests_served: u64,
    pub embed_requests: u64,
    pub rerank_requests: u64,
    pub mcp_requests: u64,
    pub total_tokens_embedded: u64,
    pub total_tokens_reranked: u64,
    pub avg_latency_ms: f64,
}

impl ServerStats {
    /// Create a zero-initialized counter set.
    pub fn new() -> Self {
        Self::default()
    }

    /// Record a completed embedding request.
    pub fn record_embed(&self, tokens: usize, latency_us: u64) {
        self.requests_served.fetch_add(1, Ordering::Relaxed);
        self.embed_requests.fetch_add(1, Ordering::Relaxed);
        self.total_tokens_embedded
            .fetch_add(tokens as u64, Ordering::Relaxed);
        self.total_latency_us
            .fetch_add(latency_us, Ordering::Relaxed);
    }

    /// Record a completed rerank request.
    pub fn record_rerank(&self, tokens: usize, latency_us: u64) {
        self.requests_served.fetch_add(1, Ordering::Relaxed);
        self.rerank_requests.fetch_add(1, Ordering::Relaxed);
        self.total_tokens_reranked
            .fetch_add(tokens as u64, Ordering::Relaxed);
        self.total_latency_us
            .fetch_add(latency_us, Ordering::Relaxed);
    }

    /// Record a completed MCP tool call (without double-counting embed/rerank token totals).
    pub fn record_mcp(&self, latency_us: u64) {
        self.requests_served.fetch_add(1, Ordering::Relaxed);
        self.mcp_requests.fetch_add(1, Ordering::Relaxed);
        self.total_latency_us
            .fetch_add(latency_us, Ordering::Relaxed);
    }

    /// Capture a consistent-enough relaxed snapshot of current metrics.
    pub fn snapshot(&self) -> ServerStatsSnapshot {
        let requests_served = self.requests_served.load(Ordering::Relaxed);
        let embed_requests = self.embed_requests.load(Ordering::Relaxed);
        let rerank_requests = self.rerank_requests.load(Ordering::Relaxed);
        let mcp_requests = self.mcp_requests.load(Ordering::Relaxed);
        let total_tokens_embedded = self.total_tokens_embedded.load(Ordering::Relaxed);
        let total_tokens_reranked = self.total_tokens_reranked.load(Ordering::Relaxed);
        let total_latency_us = self.total_latency_us.load(Ordering::Relaxed);
        let avg_latency_ms = if requests_served == 0 {
            0.0
        } else {
            (total_latency_us as f64) / (requests_served as f64) / 1000.0
        };

        ServerStatsSnapshot {
            requests_served,
            embed_requests,
            rerank_requests,
            mcp_requests,
            total_tokens_embedded,
            total_tokens_reranked,
            avg_latency_ms,
        }
    }
}

/// Shared application state used by both HTTP (`openai`) and stdio (`mcp`) servers.
pub struct AppState {
    pub embedder: Option<Arc<AneEmbedder>>,
    pub stateful_embedder: Option<Arc<StatefulAneEmbedder>>,
    pub stateful_queue_limiter: Arc<tokio::sync::Semaphore>,
    pub reranker: Option<Arc<AneReranker>>,
    pub batcher: Option<EmbedBatcher>,
    pub default_workspace: Option<PathBuf>,
    pub memory_db_path: PathBuf,
    pub allowed_roots: std::sync::RwLock<Vec<PathBuf>>,
    watched_workspaces: std::sync::Mutex<HashMap<PathBuf, WatcherHandle>>,
    index_stores: std::sync::Mutex<HashMap<PathBuf, Arc<IndexStore>>>,
    memory_store: std::sync::Mutex<Option<(PathBuf, Arc<MemoryStore>)>>,
    indexing_workspaces: Arc<std::sync::Mutex<HashSet<PathBuf>>>,
    bound_http_addr: std::sync::RwLock<Option<SocketAddr>>,
    clip_engine: std::sync::Mutex<Option<(String, Arc<AneClipEngine>)>>,
    pub http_mcp_enabled: bool,
    pub auth_token: Option<String>,
    pub stats: Arc<ServerStats>,
    pub start_time: Instant,
    pub cached_embed_audit: RwLock<Option<ComputePlanReport>>,
    pub cached_rerank_audit: RwLock<Option<ComputePlanReport>>,
    embed_audit_flight: tokio::sync::Mutex<()>,
    rerank_audit_flight: tokio::sync::Mutex<()>,
    pub gpu_power_watts: AtomicU64,
    cached_gpu_telemetry: std::sync::Mutex<Option<(Instant, GpuSnapshot)>>,
}

impl AppState {
    /// Construct a new shared state instance.
    pub fn new(
        embedder: Option<Arc<AneEmbedder>>,
        reranker: Option<Arc<AneReranker>>,
        default_workspace: Option<PathBuf>,
    ) -> Self {
        let batcher = embedder
            .as_ref()
            .and_then(|emb| EmbedBatcher::try_new(Arc::clone(emb), BatcherConfig::from_env()));
        let allowed_roots = default_workspace
            .as_deref()
            .and_then(|ws| std::fs::canonicalize(ws).ok())
            .into_iter()
            .collect();
        Self {
            embedder,
            stateful_embedder: None,
            stateful_queue_limiter: Arc::new(tokio::sync::Semaphore::new(MAX_STATEFUL_HTTP_QUEUED)),
            reranker,
            batcher,
            default_workspace,
            memory_db_path: default_memory_db_path(),
            allowed_roots: std::sync::RwLock::new(allowed_roots),
            watched_workspaces: std::sync::Mutex::new(HashMap::new()),
            index_stores: std::sync::Mutex::new(HashMap::new()),
            memory_store: std::sync::Mutex::new(None),
            indexing_workspaces: Arc::new(std::sync::Mutex::new(HashSet::new())),
            bound_http_addr: std::sync::RwLock::new(None),
            clip_engine: std::sync::Mutex::new(None),
            http_mcp_enabled: false,
            auth_token: None,
            stats: Arc::new(ServerStats::new()),
            start_time: Instant::now(),
            cached_embed_audit: RwLock::new(None),
            cached_rerank_audit: RwLock::new(None),
            embed_audit_flight: tokio::sync::Mutex::new(()),
            rerank_audit_flight: tokio::sync::Mutex::new(()),
            gpu_power_watts: AtomicU64::new(POWER_NONE_BITS),
            cached_gpu_telemetry: std::sync::Mutex::new(None),
        }
    }

    /// Attach a stateful long-context embedder (`MLState`, e.g. 8K Qwen3-Embedding).
    pub fn with_stateful_embedder(mut self, stateful: Arc<StatefulAneEmbedder>) -> Self {
        self.stateful_embedder = Some(stateful);
        self
    }

    /// Override the cross-agent semantic memory SQLite database path.
    pub fn with_memory_db_path(mut self, path: PathBuf) -> Self {
        self.memory_db_path = path;
        self
    }

    /// Lazily load and cache the CLIP dual-encoder model (`clip-vit-base-patch32` by default)
    /// for multimodal `ane_search_images` calls.
    pub fn get_or_load_clip_engine(&self, model_name: Option<&str>) -> Result<Arc<AneClipEngine>> {
        let name = model_name
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("clip-vit-base-patch32");
        {
            let guard = self
                .clip_engine
                .lock()
                .map_err(|_| anyhow::anyhow!("clip_engine mutex poisoned"))?;
            if let Some((cached_name, engine)) = guard.as_ref() {
                if cached_name.eq_ignore_ascii_case(name) {
                    return Ok(Arc::clone(engine));
                }
            }
        }
        let target = self
            .embedder
            .as_ref()
            .map(|e| e.compute_target())
            .unwrap_or(ComputeTarget::CpuAndNeuralEngine);
        let dir = resolve_model_dir(name)?;
        let loaded = Arc::new(AneClipEngine::load(&dir, target)?);
        let mut guard = self
            .clip_engine
            .lock()
            .map_err(|_| anyhow::anyhow!("clip_engine mutex poisoned"))?;
        *guard = Some((name.to_string(), Arc::clone(&loaded)));
        Ok(loaded)
    }

    /// Configure foreground-safe interactive adaptive throttling and worker thread QoS.
    pub fn with_interactive(mut self, interactive: bool, qos: Option<QosClass>) -> Self {
        if let Some(ref emb) = self.embedder {
            let mut cfg = BatcherConfig::from_env();
            cfg.interactive = interactive;
            cfg.qos = qos.unwrap_or(if interactive {
                QosClass::Utility
            } else {
                cfg.qos
            });
            self.batcher = EmbedBatcher::try_new(Arc::clone(emb), cfg);
        }
        self
    }

    /// Enable or disable the HTTP `POST /mcp` endpoint and configure its Bearer auth token.
    pub fn with_http_mcp(mut self, enabled: bool, token: Option<String>) -> Self {
        self.http_mcp_enabled = enabled;
        self.auth_token = token
            .map(|t| t.trim().to_string())
            .filter(|t| !t.is_empty());
        self
    }

    /// Configure allowed workspace roots for sandboxed search and indexing.
    ///
    /// Each existing root is canonicalized and deduplicated. If `default_workspace`
    /// is set and exists, its canonical path is always included as well.
    pub fn with_allowed_roots(self, roots: Vec<PathBuf>) -> Self {
        let mut canonical_roots: Vec<PathBuf> = Vec::new();
        for root in roots {
            if let Ok(canon) = std::fs::canonicalize(&root) {
                if !canonical_roots.contains(&canon) {
                    canonical_roots.push(canon);
                }
            }
        }
        if let Some(ws) = self.default_workspace.as_deref() {
            if let Ok(canon) = std::fs::canonicalize(ws) {
                if !canonical_roots.contains(&canon) {
                    canonical_roots.push(canon);
                }
            }
        }
        if let Ok(mut guard) = self.allowed_roots.write() {
            *guard = canonical_roots;
        }
        self
    }

    /// Canonicalize and add `root` to the sandboxed `allowed_roots` list if not already present.
    pub fn add_allowed_root(&self, root: &Path) -> std::result::Result<PathBuf, String> {
        let canonical = std::fs::canonicalize(root).map_err(|err| {
            format!(
                "workspace path '{}' does not exist or is unreadable: {err}",
                root.display()
            )
        })?;
        if !canonical.is_dir() {
            return Err(format!(
                "workspace path '{}' is not a directory",
                canonical.display()
            ));
        }
        let mut guard = self
            .allowed_roots
            .write()
            .map_err(|_| "allowed_roots lock poisoned".to_string())?;
        if !guard.contains(&canonical) {
            guard.push(canonical.clone());
        }
        Ok(canonical)
    }

    /// Return a cloned snapshot of currently allowed canonical workspace roots.
    pub fn allowed_roots_snapshot(&self) -> Vec<PathBuf> {
        self.allowed_roots
            .read()
            .map(|g| g.clone())
            .unwrap_or_default()
    }

    /// Return a sorted list of canonical workspace paths currently watched by this daemon.
    pub fn watched_workspaces_snapshot(&self) -> Vec<PathBuf> {
        let mut out: Vec<PathBuf> = self
            .watched_workspaces
            .lock()
            .map(|g| g.keys().cloned().collect())
            .unwrap_or_default();
        out.sort();
        out
    }

    /// Track an already-started filesystem watcher handle for the lifetime of this server.
    pub fn track_watcher(&self, root: PathBuf, handle: WatcherHandle) {
        let canon = std::fs::canonicalize(&root).unwrap_or(root);
        if let Ok(mut guard) = self.watched_workspaces.lock() {
            guard.insert(canon, handle);
        }
    }

    /// Register an already-opened [`IndexStore`] for `workspace` so watchers, HTTP `/v1/search`,
    /// and MCP tools share one instance and its warm `VectorCache`.
    pub fn register_index_store(&self, workspace: &Path, store: Arc<IndexStore>) {
        let canon = std::fs::canonicalize(workspace).unwrap_or_else(|_| workspace.to_path_buf());
        if let Ok(mut guard) = self.index_stores.lock() {
            guard.insert(canon, store);
        }
    }

    /// Return a cached [`IndexStore`] for `workspace`, opening and caching it on first access.
    pub fn get_or_open_index_store(&self, workspace: &Path) -> Result<Arc<IndexStore>> {
        let canon = std::fs::canonicalize(workspace).unwrap_or_else(|_| workspace.to_path_buf());
        {
            let guard = self
                .index_stores
                .lock()
                .map_err(|_| anyhow::anyhow!("index_stores mutex poisoned"))?;
            if let Some(store) = guard.get(&canon) {
                return Ok(Arc::clone(store));
            }
        }
        let opened = Arc::new(IndexStore::open_for_workspace(&canon)?);
        let mut guard = self
            .index_stores
            .lock()
            .map_err(|_| anyhow::anyhow!("index_stores mutex poisoned"))?;
        Ok(Arc::clone(
            guard.entry(canon).or_insert_with(|| Arc::clone(&opened)),
        ))
    }

    /// Return a cached [`MemoryStore`] for `self.memory_db_path`, opening it on first access.
    pub fn get_or_open_memory_store(&self) -> Result<Arc<MemoryStore>> {
        let path = self.memory_db_path.clone();
        {
            let guard = self
                .memory_store
                .lock()
                .map_err(|_| anyhow::anyhow!("memory_store mutex poisoned"))?;
            if let Some((cached_path, store)) = guard.as_ref() {
                if *cached_path == path {
                    return Ok(Arc::clone(store));
                }
            }
        }
        let opened = Arc::new(MemoryStore::open(&path)?);
        let mut guard = self
            .memory_store
            .lock()
            .map_err(|_| anyhow::anyhow!("memory_store mutex poisoned"))?;
        if let Some((cached_path, store)) = guard.as_ref() {
            if *cached_path == path {
                return Ok(Arc::clone(store));
            }
        }
        *guard = Some((path, Arc::clone(&opened)));
        Ok(opened)
    }

    /// Record the actual TCP address bound by the HTTP server (supports ephemeral port fallback).
    pub fn set_bound_http_addr(&self, addr: SocketAddr) {
        if let Ok(mut guard) = self.bound_http_addr.write() {
            *guard = Some(addr);
        }
    }

    /// Return the actual TCP address bound by the HTTP server, if started.
    pub fn bound_http_addr(&self) -> Option<SocketAddr> {
        self.bound_http_addr.read().ok().and_then(|g| *g)
    }

    /// Check whether a background initial index is currently running for `workspace`.
    pub fn is_workspace_indexing(&self, workspace: &Path) -> bool {
        let canon = std::fs::canonicalize(workspace).unwrap_or_else(|_| workspace.to_path_buf());
        self.indexing_workspaces
            .lock()
            .map(|g| g.contains(&canon))
            .unwrap_or(false)
    }

    /// Return a sorted list of workspaces currently undergoing background initial indexing.
    pub fn indexing_workspaces_snapshot(&self) -> Vec<PathBuf> {
        let mut out: Vec<PathBuf> = self
            .indexing_workspaces
            .lock()
            .map(|g| g.iter().cloned().collect())
            .unwrap_or_default();
        out.sort();
        out
    }

    /// Register a workspace root in the shared daemon: adds it to `allowed_roots` and, when
    /// `watch` is `true` and an embedder is loaded, starts a debounced filesystem watcher plus
    /// non-blocking background initial indexing if not already watched.
    pub fn register_workspace(
        &self,
        path: &Path,
        watch: bool,
    ) -> std::result::Result<PathBuf, String> {
        let canonical = self.add_allowed_root(path)?;
        if !watch {
            return Ok(canonical);
        }
        let Some(embedder) = self.embedder.clone() else {
            return Ok(canonical);
        };

        let mut guard = self
            .watched_workspaces
            .lock()
            .map_err(|_| "watched_workspaces lock poisoned".to_string())?;
        if guard.contains_key(&canonical) {
            return Ok(canonical);
        }

        let store = self.get_or_open_index_store(&canonical).map_err(|err| {
            format!(
                "failed to open index for workspace '{}': {err}",
                canonical.display()
            )
        })?;
        let handle = spawn_watcher(canonical.clone(), Arc::clone(&store), Arc::clone(&embedder))
            .map_err(|err| {
                format!(
                    "failed to start watcher for workspace '{}': {err}",
                    canonical.display()
                )
            })?;
        guard.insert(canonical.clone(), handle);
        drop(guard);

        let ws_for_task = canonical.clone();
        let indexing_set = Arc::clone(&self.indexing_workspaces);
        if let Ok(mut idx_guard) = indexing_set.lock() {
            idx_guard.insert(canonical.clone());
        }
        if let Ok(rt) = tokio::runtime::Handle::try_current() {
            rt.spawn_blocking(move || {
                struct IndexingGuard {
                    set: Arc<std::sync::Mutex<HashSet<PathBuf>>>,
                    ws: PathBuf,
                }
                impl Drop for IndexingGuard {
                    fn drop(&mut self) {
                        if let Ok(mut g) = self.set.lock() {
                            g.remove(&self.ws);
                        }
                    }
                }
                let _guard = IndexingGuard {
                    set: indexing_set,
                    ws: ws_for_task.clone(),
                };
                match store.index_workspace(&ws_for_task, &embedder) {
                    Ok(stats) => {
                        tracing::info!(
                            workspace = %ws_for_task.display(),
                            stats = ?stats,
                            "background workspace index complete"
                        );
                    }
                    Err(err) => {
                        tracing::warn!(
                            workspace = %ws_for_task.display(),
                            error = %err,
                            "background workspace index failed"
                        );
                    }
                }
            });
        } else if let Ok(mut idx_guard) = self.indexing_workspaces.lock() {
            idx_guard.remove(&canonical);
        }

        Ok(canonical)
    }

    /// Resolve and validate a requested workspace path against `self.allowed_roots`.
    pub fn resolve_allowed_workspace(
        &self,
        requested: Option<&str>,
    ) -> std::result::Result<PathBuf, String> {
        self.resolve_allowed_workspace_with_default(requested, None)
    }

    /// Resolve and validate a requested workspace path against `self.allowed_roots`, falling back
    /// to `session_default` (for per-connection MCP sessions) and then `self.default_workspace`.
    pub fn resolve_allowed_workspace_with_default(
        &self,
        requested: Option<&str>,
        session_default: Option<&Path>,
    ) -> std::result::Result<PathBuf, String> {
        let target = match requested.map(str::trim).filter(|s| !s.is_empty()) {
            Some(path) => PathBuf::from(path),
            None => session_default
                .map(Path::to_path_buf)
                .or_else(|| self.default_workspace.clone())
                .ok_or_else(|| {
                    "no workspace path provided and no default workspace configured (pass 'path' or start with --watch <dir>)".to_string()
                })?,
        };

        let roots = self.allowed_roots_snapshot();
        if roots.is_empty() {
            return Err(
                "no allowed workspace roots configured; restart the server with --watch <dir> or --allow-root <dir>".to_string(),
            );
        }

        let canonical = std::fs::canonicalize(&target).map_err(|err| {
            format!(
                "workspace path '{}' does not exist or is unreadable: {err}",
                target.display()
            )
        })?;

        if roots.iter().any(|root| canonical.starts_with(root)) {
            Ok(canonical)
        } else {
            Err(format!(
                "workspace path '{}' is outside allowed workspace roots",
                canonical.display()
            ))
        }
    }

    /// Snapshot continuous micro-batcher telemetry counters.
    pub fn batcher_stats(&self) -> BatcherStatsSnapshot {
        match &self.batcher {
            Some(batcher) => batcher.stats(),
            None => BatcherStatsSnapshot::empty(BatcherConfig::from_env().wait_window),
        }
    }

    /// Return the latest cached GPU power reading in watts, if available.
    pub fn cached_gpu_power_watts(&self) -> Option<f64> {
        let bits = self.gpu_power_watts.load(Ordering::Relaxed);
        let val = f64::from_bits(bits);
        if val.is_finite() && val >= 0.0 {
            Some(val)
        } else {
            None
        }
    }

    /// Update the cached GPU power reading in watts.
    pub fn set_gpu_power_watts(&self, watts: Option<f64>) {
        let bits = match watts {
            Some(w) if w.is_finite() && w >= 0.0 => w.to_bits(),
            _ => POWER_NONE_BITS,
        };
        self.gpu_power_watts.store(bits, Ordering::Relaxed);
    }

    /// Return the cached GPU telemetry snapshot (with latest power watts) if younger than
    /// `GPU_TELEMETRY_TTL`, avoiding a blocking `ioreg` spawn on cache hits.
    pub fn current_gpu_snapshot_cached_fast(&self) -> Option<GpuSnapshot> {
        let guard = self.cached_gpu_telemetry.lock().ok()?;
        let (sampled_at, snap) = guard.as_ref()?;
        if sampled_at.elapsed() < GPU_TELEMETRY_TTL {
            let mut out = snap.clone();
            drop(guard);
            out.gpu_power_watts = self.cached_gpu_power_watts();
            Some(out)
        } else {
            None
        }
    }

    /// Return the last cached GPU telemetry snapshot regardless of age (stale-while-revalidate)
    /// while attaching the latest `IOReport` GPU Watts. Returns `None` only before the first sample.
    pub fn current_gpu_snapshot_stale_fast(&self) -> Option<GpuSnapshot> {
        let guard = self.cached_gpu_telemetry.lock().ok()?;
        let (_, snap) = guard.as_ref()?;
        let mut out = snap.clone();
        drop(guard);
        out.gpu_power_watts = self.cached_gpu_power_watts();
        Some(out)
    }

    /// Sample `ioreg` GPU telemetry immediately, refresh the cache, and return the snapshot
    /// with the latest `IOReport` GPU Watts.
    pub fn refresh_gpu_telemetry(&self) -> GpuSnapshot {
        let snap = sample_gpu_telemetry();
        let mut guard = self
            .cached_gpu_telemetry
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        *guard = Some((Instant::now(), snap.clone()));
        drop(guard);
        let mut out = snap;
        out.gpu_power_watts = self.cached_gpu_power_watts();
        if let Some(ref batcher) = self.batcher {
            batcher.update_telemetry(&out, current_thermal_state());
        }
        out
    }

    /// Sample live GPU utilization/memory via `ioreg` (cached for 1.5s) and attach latest
    /// `IOReport` GPU Watts.
    pub fn current_gpu_snapshot(&self) -> GpuSnapshot {
        if let Some(cached) = self.current_gpu_snapshot_cached_fast() {
            return cached;
        }
        self.refresh_gpu_telemetry()
    }

    /// Elapsed uptime in seconds.
    pub fn uptime_secs(&self) -> f64 {
        self.start_time.elapsed().as_secs_f64()
    }

    /// Active compute target string derived from loaded models.
    pub fn compute_target_name(&self) -> Option<String> {
        if let Some(emb) = &self.embedder {
            Some(emb.compute_target().to_string())
        } else if let Some(stateful) = &self.stateful_embedder {
            Some(stateful.compute_target().to_string())
        } else {
            self.reranker
                .as_ref()
                .map(|r| r.compute_target().to_string())
        }
    }

    /// Return the cached `MLComputePlan` audit for the loaded embedder (standard or stateful),
    /// or compute and cache it with single-flight coalescing.
    pub async fn get_or_compute_embed_audit(&self) -> Result<Option<ComputePlanReport>> {
        if let Some(report) = self.cached_embed_audit.read().await.clone() {
            return Ok(Some(report));
        }

        let _flight = self.embed_audit_flight.lock().await;
        if let Some(report) = self.cached_embed_audit.read().await.clone() {
            return Ok(Some(report));
        }

        let report = if let Some(embedder) = self.embedder.clone() {
            tokio::task::spawn_blocking(move || embedder.audit()).await??
        } else if let Some(stateful) = self.stateful_embedder.clone() {
            tokio::task::spawn_blocking(move || -> Result<ComputePlanReport> {
                let reports = stateful.audit_all()?;
                Ok(aggregate_stage_audit_reports(
                    &stateful.manifest().name,
                    stateful.compute_target(),
                    reports,
                ))
            })
            .await??
        } else {
            return Ok(None);
        };

        if report.total_ops == 0 && report.unknown_ops > 0 {
            anyhow::bail!(
                "refusing to cache degenerate MLComputePlan report (0 scheduled, {} unknown)",
                report.unknown_ops
            );
        }

        let mut guard = self.cached_embed_audit.write().await;
        *guard = Some(report.clone());
        Ok(Some(report))
    }

    /// Return the cached `MLComputePlan` audit for the loaded reranker, or compute and cache it
    /// with single-flight coalescing.
    pub async fn get_or_compute_rerank_audit(&self) -> Result<Option<ComputePlanReport>> {
        let Some(reranker) = self.reranker.clone() else {
            return Ok(None);
        };

        if let Some(report) = self.cached_rerank_audit.read().await.clone() {
            return Ok(Some(report));
        }

        let _flight = self.rerank_audit_flight.lock().await;
        if let Some(report) = self.cached_rerank_audit.read().await.clone() {
            return Ok(Some(report));
        }

        let report = tokio::task::spawn_blocking(move || reranker.audit()).await??;
        if report.total_ops == 0 && report.unknown_ops > 0 {
            anyhow::bail!(
                "refusing to cache degenerate MLComputePlan report (0 scheduled, {} unknown)",
                report.unknown_ops
            );
        }
        let mut guard = self.cached_rerank_audit.write().await;
        *guard = Some(report.clone());
        Ok(Some(report))
    }
}

fn aggregate_stage_audit_reports(
    model_name: &str,
    target: ane_coreml::ComputeTarget,
    reports: Vec<ComputePlanReport>,
) -> ComputePlanReport {
    if reports.len() == 1 {
        return reports.into_iter().next().unwrap();
    }
    let stage_count = reports.len();
    let mut total_ops = 0usize;
    let mut ane_ops = 0usize;
    let mut gpu_ops = 0usize;
    let mut cpu_ops = 0usize;
    let mut unknown_ops = 0usize;
    let mut ane_cost_sum = 0.0f64;
    let mut gpu_cost_sum = 0.0f64;
    let mut cpu_cost_sum = 0.0f64;
    let mut top_cpu_fallback_ops = Vec::new();
    let model_path = reports
        .first()
        .map(|r| r.model_path.clone())
        .unwrap_or_default();

    for r in reports {
        total_ops += r.total_ops;
        ane_ops += r.ane_ops;
        gpu_ops += r.gpu_ops;
        cpu_ops += r.cpu_ops;
        unknown_ops += r.unknown_ops;
        ane_cost_sum += r.ane_cost_pct;
        gpu_cost_sum += r.gpu_cost_pct;
        cpu_cost_sum += r.cpu_cost_pct;
        for op in r.top_cpu_fallback_ops {
            if top_cpu_fallback_ops.len() < 12 && !top_cpu_fallback_ops.contains(&op) {
                top_cpu_fallback_ops.push(op);
            }
        }
    }

    let (ane_op_pct, gpu_op_pct, cpu_op_pct) = if total_ops > 0 {
        let denom = total_ops as f64;
        (
            ane_ops as f64 * 100.0 / denom,
            gpu_ops as f64 * 100.0 / denom,
            cpu_ops as f64 * 100.0 / denom,
        )
    } else {
        (0.0, 0.0, 0.0)
    };
    let n = stage_count.max(1) as f64;

    ComputePlanReport {
        model_path,
        compute_target: target.to_string(),
        total_ops,
        ane_ops,
        gpu_ops,
        cpu_ops,
        unknown_ops,
        ane_op_pct,
        gpu_op_pct,
        cpu_op_pct,
        ane_cost_pct: ane_cost_sum / n,
        gpu_cost_pct: gpu_cost_sum / n,
        cpu_cost_pct: cpu_cost_sum / n,
        preferred_device_summary: format!(
            "{model_name} ({stage_count}-stage): ane={ane_ops}/{total_ops} ({ane_op_pct:.1}%), gpu={gpu_ops}, cpu={cpu_ops}"
        ),
        top_cpu_fallback_ops,
    }
}

/// Spawn a background task refreshing both `ioreg` GPU telemetry and optional `IOReport` GPU
/// Watts every 1 second without blocking request handlers (stale-while-revalidate).
pub fn spawn_power_monitor(state: Arc<AppState>) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        // Prime ioreg telemetry immediately so even the first /health or /v1/stats is fast.
        let prime_state = Arc::clone(&state);
        let mut sampler: Option<PowerSampler> = tokio::task::spawn_blocking(move || {
            let _ = prime_state.refresh_gpu_telemetry();
            PowerSampler::new()
        })
        .await
        .ok()
        .flatten();

        let mut interval = tokio::time::interval(Duration::from_secs(1));
        // Consume the immediate initial tick so the first power delta spans ~1 second.
        interval.tick().await;

        loop {
            interval.tick().await;
            let tick_state = Arc::clone(&state);
            let Ok(returned_sampler) = tokio::task::spawn_blocking(move || {
                let _ = tick_state.refresh_gpu_telemetry();
                if let Some(ref mut s) = sampler {
                    let snap = s.sample_delta();
                    if snap.gpu_power_watts.is_some() {
                        tick_state.set_gpu_power_watts(snap.gpu_power_watts);
                    }
                }
                sampler
            })
            .await
            else {
                break;
            };
            sampler = returned_sampler;
        }
    })
}
