//! CoreML runtime wrapper, on-device `.mlpackage` compilation & caching,
//! `MLComputePlan` auditing, and GPU telemetry for Apple Silicon.

pub mod audit;
pub mod chip;
pub mod pipeline;
pub mod power;
pub mod qos;
pub mod stateful;
pub mod telemetry;
pub mod tensor;

use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{mpsc, Mutex, MutexGuard, TryLockError};
use std::time::{Duration, SystemTime};

use anyhow::{bail, ensure, Context, Result};
use block2::RcBlock;
use objc2::rc::{autoreleasepool, Retained};
use objc2::runtime::{AnyObject, ProtocolObject};
use objc2::AnyThread;
use objc2_core_ml::{
    MLComputeUnits, MLDictionaryFeatureProvider, MLFeatureProvider, MLFeatureValue, MLModel,
    MLModelConfiguration, MLMultiArray,
};
use objc2_foundation::{NSDictionary, NSError, NSString, NSURL};
use serde::{Deserialize, Serialize};
use tracing::{debug, info};

pub use audit::{audit_model, audit_model_function, ComputePlanReport};
pub use chip::{build_chip_profile, detect_chip_profile, ChipGeneration, ChipProfile, ChipTier};
pub use pipeline::CoreMLPipeline;
pub use power::{PowerSampler, PowerSnapshot};
pub use qos::{
    current_thermal_state, set_current_thread_qos, QosClass, ScopedThreadQos, ThermalState,
};
pub use stateful::{CoreMLState, FeatureTensor};
pub use telemetry::{
    parse_ioreg_gpu_output, sample_gpu_telemetry, sample_gpu_telemetry_with_power, GpuSnapshot,
};

/// Default input feature name for token IDs.
pub const DEFAULT_INPUT_IDS_NAME: &str = "input_ids";
/// Default input feature name for attention mask.
pub const DEFAULT_ATTENTION_MASK_NAME: &str = "attention_mask";

/// Compute unit selection for CoreML model execution and auditing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ComputeTarget {
    #[default]
    CpuAndNeuralEngine,
    CpuAndGpu,
    CpuOnly,
    All,
}

impl ComputeTarget {
    /// Convert to CoreML's `MLComputeUnits`.
    pub fn as_ml_compute_units(self) -> MLComputeUnits {
        match self {
            ComputeTarget::CpuAndNeuralEngine => MLComputeUnits::CPUAndNeuralEngine,
            ComputeTarget::CpuAndGpu => MLComputeUnits::CPUAndGPU,
            ComputeTarget::CpuOnly => MLComputeUnits::CPUOnly,
            ComputeTarget::All => MLComputeUnits::All,
        }
    }
}

impl fmt::Display for ComputeTarget {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ComputeTarget::CpuAndNeuralEngine => f.write_str("cpu_and_neural_engine"),
            ComputeTarget::CpuAndGpu => f.write_str("cpu_and_gpu"),
            ComputeTarget::CpuOnly => f.write_str("cpu_only"),
            ComputeTarget::All => f.write_str("all"),
        }
    }
}

impl FromStr for ComputeTarget {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "ane" | "ne" | "neural_engine" | "neural-engine" | "cpu_and_ne" | "cpu-and-ne"
            | "cpu_and_neural_engine" | "cpu-and-neural-engine" | "cpuandneuralengine" => {
                Ok(ComputeTarget::CpuAndNeuralEngine)
            }
            "gpu" | "cpu_and_gpu" | "cpu-and-gpu" | "cpuandgpu" => Ok(ComputeTarget::CpuAndGpu),
            "cpu" | "cpu_only" | "cpu-only" | "cpuonly" => Ok(ComputeTarget::CpuOnly),
            "all" => Ok(ComputeTarget::All),
            other => bail!(
                "invalid compute target '{other}' (expected cpu_and_neural_engine|ane, cpu_and_gpu|gpu, cpu_only|cpu, or all)"
            ),
        }
    }
}

/// Default CoreML handle pool size read from `ANE_SIDECAR_CONCURRENCY` (clamped `1..=8`),
/// otherwise auto-tuned from [`detect_chip_profile`].
pub fn default_pool_size() -> usize {
    std::env::var("ANE_SIDECAR_CONCURRENCY")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .map(|n| n.clamp(1, 8))
        .unwrap_or_else(|| detect_chip_profile().recommended_pool_size)
}

static NEXT_POOL_ID: AtomicU64 = AtomicU64::new(1);

pub(crate) type SlotGuard<'a> = MutexGuard<'a, ModelHandle>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CachedMaskKind {
    Int32_2D,
    MaskBiasF16,
    MaskBiasF32,
}

struct CachedTwoArrayInputs {
    input_ids_name: String,
    mask_name: String,
    mask_kind: CachedMaskKind,
    batch_size: usize,
    seq_len: usize,
    ids_arr: Retained<MLMultiArray>,
    mask_arr: Retained<MLMultiArray>,
    provider: Retained<MLDictionaryFeatureProvider>,
}

/// Wrapper ensuring `MLModel` (and its reusable input buffers) is only accessed through `Mutex`.
struct ModelHandle(Retained<MLModel>, Option<CachedTwoArrayInputs>);

// SAFETY: Access to `MLModel` is serialized by `Mutex<ModelHandle>` inside `CoreMLModel`.
// CoreML models can be evaluated from worker threads as long as calls are not concurrent
// on the same model instance.
unsafe impl Send for ModelHandle {}

/// Loaded CoreML model bound to a specific [`ComputeTarget`] and optional multi-function entry point,
/// backed by a pool of independent `MLModel` handles for concurrent dispatch.
pub struct CoreMLModel {
    pool_id: u64,
    compiled_path: PathBuf,
    target: ComputeTarget,
    function_name: Option<String>,
    pool: Vec<Mutex<ModelHandle>>,
    next_slot: AtomicUsize,
}

impl CoreMLModel {
    /// Compile (if needed and cached) and load a `.mlpackage`, `.mlmodel`, or `.mlmodelc`
    /// using its default function with a single handle.
    pub fn load(model_path: &Path, target: ComputeTarget) -> Result<Self> {
        Self::load_with_pool(model_path, target, None, 1)
    }

    /// Compile (if needed and cached) and load a specific named function from a multi-function
    /// CoreML model (`.mlpackage`, `.mlmodel`, or `.mlmodelc`) with a single handle.
    pub fn load_with_function(
        model_path: &Path,
        target: ComputeTarget,
        function_name: Option<&str>,
    ) -> Result<Self> {
        Self::load_with_pool(model_path, target, function_name, 1)
    }

    /// Compile (if needed and cached) and load a CoreML model function with `pool_size`
    /// independent `MLModel` handles for concurrent ANE dispatch (at least 1).
    pub fn load_with_pool(
        model_path: &Path,
        target: ComputeTarget,
        function_name: Option<&str>,
        pool_size: usize,
    ) -> Result<Self> {
        let pool_size = pool_size.max(1);
        let compiled_path = ensure_compiled_model(model_path)?;
        let fn_name_owned = function_name.map(str::to_string);

        let mut pool = Vec::with_capacity(pool_size);
        for _ in 0..pool_size {
            let model = autoreleasepool(|_| -> Result<Retained<MLModel>> {
                let config = unsafe { MLModelConfiguration::new() };
                unsafe {
                    config.setComputeUnits(target.as_ml_compute_units());
                    if let Some(ref fn_name) = fn_name_owned {
                        let fn_ns = NSString::from_str(fn_name);
                        config.setFunctionName(Some(&fn_ns));
                    }
                }

                let path_str = compiled_path.display().to_string();
                let path_ns = NSString::from_str(&path_str);
                let url = NSURL::fileURLWithPath_isDirectory(&path_ns, true);

                let model =
                    unsafe { MLModel::modelWithContentsOfURL_configuration_error(&url, &config) }
                        .map_err(|err| {
                        anyhow::anyhow!(
                            "failed to load CoreML model '{}' (target={}, function={:?}): {}",
                            compiled_path.display(),
                            target,
                            fn_name_owned,
                            err.localizedDescription()
                        )
                    })?;

                Ok(model)
            })?;
            pool.push(Mutex::new(ModelHandle(model, None)));
        }

        let pool_id = NEXT_POOL_ID.fetch_add(1, Ordering::Relaxed);
        info!(
            pool_id,
            compiled_path = %compiled_path.display(),
            target = %target,
            function_name = ?fn_name_owned,
            pool_size,
            "loaded CoreML model"
        );

        Ok(Self {
            pool_id,
            compiled_path,
            target,
            function_name: fn_name_owned,
            pool,
            next_slot: AtomicUsize::new(0),
        })
    }

    /// Unique identifier for this `CoreMLModel` handle pool.
    pub fn pool_id(&self) -> u64 {
        self.pool_id
    }

    /// Number of concurrent `MLModel` handles in this pool.
    pub fn pool_size(&self) -> usize {
        self.pool.len()
    }

    fn acquire_slot_with_index(&self) -> Result<(usize, SlotGuard<'_>)> {
        let len = self.pool.len();
        let start = self.next_slot.fetch_add(1, Ordering::Relaxed) % len;
        for offset in 0..len {
            let idx = (start + offset) % len;
            match self.pool[idx].try_lock() {
                Ok(guard) => return Ok((idx, guard)),
                Err(TryLockError::WouldBlock) => continue,
                Err(TryLockError::Poisoned(_)) => bail!("CoreML model mutex poisoned"),
            }
        }
        let guard = self.pool[start]
            .lock()
            .map_err(|_| anyhow::anyhow!("CoreML model mutex poisoned"))?;
        Ok((start, guard))
    }

    fn acquire_slot_index(&self, slot_idx: usize) -> Result<SlotGuard<'_>> {
        ensure!(
            slot_idx < self.pool.len(),
            "CoreMLState slot index {slot_idx} out of bounds for pool size {}",
            self.pool.len()
        );
        self.pool[slot_idx]
            .lock()
            .map_err(|_| anyhow::anyhow!("CoreML model mutex poisoned"))
    }

    fn acquire_slot(&self) -> Result<SlotGuard<'_>> {
        Ok(self.acquire_slot_with_index()?.1)
    }

    /// Path to the compiled `.mlmodelc` directory.
    pub fn compiled_path(&self) -> &Path {
        &self.compiled_path
    }

    /// Configured compute target for this model instance.
    pub fn compute_target(&self) -> ComputeTarget {
        self.target
    }

    /// Configured multi-function name, if any.
    pub fn function_name(&self) -> Option<&str> {
        self.function_name.as_deref()
    }

    /// Run `MLComputePlan` audit against this model's compiled artifact, compute target,
    /// and selected function.
    pub fn audit(&self) -> Result<ComputePlanReport> {
        audit_model_function(
            &self.compiled_path,
            self.target,
            self.function_name.as_deref(),
        )
    }

    /// Return the sorted list of input feature names declared by the model.
    pub fn input_names(&self) -> Result<Vec<String>> {
        let guard = self.acquire_slot()?;
        autoreleasepool(|_| {
            let desc = unsafe { guard.0.modelDescription() };
            let inputs = unsafe { desc.inputDescriptionsByName() };
            let (keys, _) = inputs.to_vecs();
            let mut names: Vec<String> = keys.into_iter().map(|k| k.to_string()).collect();
            names.sort();
            Ok(names)
        })
    }

    /// Return the sorted list of output feature names declared by the model.
    pub fn output_names(&self) -> Result<Vec<String>> {
        let guard = self.acquire_slot()?;
        autoreleasepool(|_| {
            let desc = unsafe { guard.0.modelDescription() };
            let outputs = unsafe { desc.outputDescriptionsByName() };
            let (keys, _) = outputs.to_vecs();
            let mut names: Vec<String> = keys.into_iter().map(|k| k.to_string()).collect();
            names.sort();
            Ok(names)
        })
    }

    /// Run inference with default feature names (`input_ids`, `attention_mask`) and extract
    /// the named output tensor as a contiguous `Vec<f32>`.
    pub fn predict_i32_pair(
        &self,
        input_ids: &[i32],
        attention_mask: &[i32],
        seq_len: usize,
        output_name: &str,
    ) -> Result<Vec<f32>> {
        self.predict_tokens(
            DEFAULT_INPUT_IDS_NAME,
            input_ids,
            DEFAULT_ATTENTION_MASK_NAME,
            attention_mask,
            seq_len,
            output_name,
        )
    }

    /// Run inference with custom input/output feature names for an `(input_ids, attention_mask)`
    /// pair of Int32 tensors of shape `[1, seq_len]`.
    pub fn predict_tokens(
        &self,
        input_ids_name: &str,
        input_ids: &[i32],
        attention_mask_name: &str,
        attention_mask: &[i32],
        seq_len: usize,
        output_name: &str,
    ) -> Result<Vec<f32>> {
        self.predict_batch_tokens(
            input_ids_name,
            input_ids,
            attention_mask_name,
            attention_mask,
            1,
            seq_len,
            output_name,
        )
    }

    /// Run batched inference with default feature names (`input_ids`, `attention_mask`)
    /// of shape `[batch_size, seq_len]`.
    pub fn predict_batch_i32_pair(
        &self,
        input_ids: &[i32],
        attention_mask: &[i32],
        batch_size: usize,
        seq_len: usize,
        output_name: &str,
    ) -> Result<Vec<f32>> {
        self.predict_batch_tokens(
            DEFAULT_INPUT_IDS_NAME,
            input_ids,
            DEFAULT_ATTENTION_MASK_NAME,
            attention_mask,
            batch_size,
            seq_len,
            output_name,
        )
    }

    /// Run batched inference with custom feature names for an `(input_ids, attention_mask)`
    /// pair of Int32 tensors of shape `[batch_size, seq_len]`, reusing per-slot input buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn predict_batch_tokens(
        &self,
        input_ids_name: &str,
        input_ids: &[i32],
        attention_mask_name: &str,
        attention_mask: &[i32],
        batch_size: usize,
        seq_len: usize,
        output_name: &str,
    ) -> Result<Vec<f32>> {
        self.run_cached_two_array_prediction(
            input_ids_name,
            input_ids,
            attention_mask_name,
            attention_mask,
            CachedMaskKind::Int32_2D,
            batch_size,
            seq_len,
            output_name,
        )
    }

    /// Run batched inference using an Int32 `input_ids` tensor of shape `[batch_size, seq_len]`
    /// and an additive 4D `mask_bias` tensor of shape `[batch_size, 1, 1, seq_len]`,
    /// reusing per-slot input buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn predict_batch_mask_bias(
        &self,
        input_ids_name: &str,
        input_ids: &[i32],
        mask_name: &str,
        attention_mask: &[i32],
        mask_f16: bool,
        batch_size: usize,
        seq_len: usize,
        output_name: &str,
    ) -> Result<Vec<f32>> {
        let mask_kind = if mask_f16 {
            CachedMaskKind::MaskBiasF16
        } else {
            CachedMaskKind::MaskBiasF32
        };
        self.run_cached_two_array_prediction(
            input_ids_name,
            input_ids,
            mask_name,
            attention_mask,
            mask_kind,
            batch_size,
            seq_len,
            output_name,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_cached_two_array_prediction(
        &self,
        input_ids_name: &str,
        input_ids: &[i32],
        mask_name: &str,
        attention_mask: &[i32],
        mask_kind: CachedMaskKind,
        batch_size: usize,
        seq_len: usize,
        output_name: &str,
    ) -> Result<Vec<f32>> {
        autoreleasepool(|_| {
            let mut guard = self.acquire_slot()?;

            let cache_hit = guard.1.as_ref().is_some_and(|c| {
                c.batch_size == batch_size
                    && c.seq_len == seq_len
                    && c.mask_kind == mask_kind
                    && c.input_ids_name == input_ids_name
                    && c.mask_name == mask_name
            });

            if cache_hit {
                let cached = guard.1.as_ref().unwrap();
                tensor::write_i32_2d_array(&cached.ids_arr, input_ids, batch_size, seq_len)?;
                match mask_kind {
                    CachedMaskKind::Int32_2D => {
                        tensor::write_i32_2d_array(
                            &cached.mask_arr,
                            attention_mask,
                            batch_size,
                            seq_len,
                        )?;
                    }
                    CachedMaskKind::MaskBiasF16 => {
                        tensor::write_mask_bias_4d_array(
                            &cached.mask_arr,
                            attention_mask,
                            batch_size,
                            seq_len,
                            true,
                        )?;
                    }
                    CachedMaskKind::MaskBiasF32 => {
                        tensor::write_mask_bias_4d_array(
                            &cached.mask_arr,
                            attention_mask,
                            batch_size,
                            seq_len,
                            false,
                        )?;
                    }
                }
            } else {
                let ids_arr = tensor::make_i32_2d_array(input_ids, batch_size, seq_len)?;
                let mask_arr = match mask_kind {
                    CachedMaskKind::Int32_2D => {
                        tensor::make_i32_2d_array(attention_mask, batch_size, seq_len)?
                    }
                    CachedMaskKind::MaskBiasF16 => {
                        tensor::make_mask_bias_4d_array(attention_mask, batch_size, seq_len, true)?
                    }
                    CachedMaskKind::MaskBiasF32 => {
                        tensor::make_mask_bias_4d_array(attention_mask, batch_size, seq_len, false)?
                    }
                };
                let ids_val = unsafe { MLFeatureValue::featureValueWithMultiArray(&ids_arr) };
                let mask_val = unsafe { MLFeatureValue::featureValueWithMultiArray(&mask_arr) };

                let k_ids = NSString::from_str(input_ids_name);
                let k_mask = NSString::from_str(mask_name);
                let values: [Retained<AnyObject>; 2] = [
                    Retained::<AnyObject>::from(ids_val),
                    Retained::<AnyObject>::from(mask_val),
                ];
                let dict: Retained<NSDictionary<NSString, AnyObject>> =
                    NSDictionary::from_retained_objects(&[&*k_ids, &*k_mask], &values);

                let provider = unsafe {
                    MLDictionaryFeatureProvider::initWithDictionary_error(
                        MLDictionaryFeatureProvider::alloc(),
                        &dict,
                    )
                }
                .map_err(|err| {
                    anyhow::anyhow!(
                        "failed to build MLDictionaryFeatureProvider: {}",
                        err.localizedDescription()
                    )
                })?;

                guard.1 = Some(CachedTwoArrayInputs {
                    input_ids_name: input_ids_name.to_string(),
                    mask_name: mask_name.to_string(),
                    mask_kind,
                    batch_size,
                    seq_len,
                    ids_arr,
                    mask_arr,
                    provider,
                });
            }

            let provider = &guard.1.as_ref().unwrap().provider;
            let input_proto: &ProtocolObject<dyn MLFeatureProvider> =
                ProtocolObject::from_ref(&**provider);

            let output_provider = unsafe { guard.0.predictionFromFeatures_error(input_proto) }
                .map_err(|err| {
                    anyhow::anyhow!(
                        "CoreML prediction failed (batch_size={batch_size}, seq_len={seq_len}, target={}): {}",
                        self.target,
                        err.localizedDescription()
                    )
                })?;

            let out_key = NSString::from_str(output_name);
            let Some(out_value) = (unsafe { output_provider.featureValueForName(&out_key) }) else {
                let available = unsafe { output_provider.featureNames() }
                    .to_vec()
                    .into_iter()
                    .map(|s| s.to_string())
                    .collect::<Vec<_>>();
                bail!(
                    "output feature '{output_name}' not found (available outputs: {})",
                    available.join(", ")
                );
            };

            let Some(out_array) = (unsafe { out_value.multiArrayValue() }) else {
                bail!("output feature '{output_name}' is not an MLMultiArray");
            };

            tensor::extract_f32_vec(&out_array)
        })
    }
}

/// Directory used to cache compiled `.mlmodelc` artifacts.
///
/// Uses `ANE_SIDECAR_CACHE_DIR` if set, otherwise `~/.ane-sidecar/cache`.
pub fn default_cache_dir() -> PathBuf {
    if let Ok(custom) = std::env::var("ANE_SIDECAR_CACHE_DIR") {
        let trimmed = custom.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    dirs::home_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join(".ane-sidecar")
        .join("cache")
}

/// Ensure a `.mlpackage` or `.mlmodel` is compiled to `.mlmodelc` and cached on disk.
///
/// If `model_path` is already a `.mlmodelc` directory, it is returned as-is.
/// Recompilation is skipped when the cached `.mlmodelc` exists and its modification time
/// is newer than or equal to the latest modification time in the source model.
pub fn ensure_compiled_model(model_path: &Path) -> Result<PathBuf> {
    ensure!(
        model_path.exists(),
        "CoreML model path does not exist: {}",
        model_path.display()
    );

    if model_path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("mlmodelc"))
    {
        return Ok(model_path.to_path_buf());
    }

    let canonical = fs::canonicalize(model_path).unwrap_or_else(|_| model_path.to_path_buf());
    let cache_dir = default_cache_dir();
    fs::create_dir_all(&cache_dir).with_context(|| {
        format!(
            "failed to create CoreML cache directory {}",
            cache_dir.display()
        )
    })?;

    let cache_path = cache_path_for_source(&cache_dir, &canonical);
    let src_mtime = latest_mtime(&canonical);

    if cache_path.exists() {
        let dst_mtime = latest_mtime(&cache_path);
        if let (Some(src), Some(dst)) = (src_mtime, dst_mtime) {
            if dst >= src {
                debug!(
                    source = %canonical.display(),
                    cached = %cache_path.display(),
                    "reusing cached compiled .mlmodelc"
                );
                return Ok(cache_path);
            }
        }
    }

    info!(
        source = %canonical.display(),
        dest = %cache_path.display(),
        "compiling CoreML model via CoreML.framework"
    );

    let temp_compiled = compile_model_to_temp(&canonical)?;
    replace_dir_atomic(&temp_compiled, &cache_path).with_context(|| {
        format!(
            "failed to persist compiled .mlmodelc from {} to {}",
            temp_compiled.display(),
            cache_path.display()
        )
    })?;

    Ok(cache_path)
}

fn cache_path_for_source(cache_dir: &Path, canonical_source: &Path) -> PathBuf {
    let hash = blake3::hash(canonical_source.to_string_lossy().as_bytes());
    let hash_hex = &hash.to_hex()[..16];
    let stem = canonical_source
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("model");
    cache_dir.join(format!("{stem}-{hash_hex}.mlmodelc"))
}

fn compile_model_to_temp(model_path: &Path) -> Result<PathBuf> {
    let is_dir = model_path.is_dir();
    let path_str = model_path.display().to_string();

    let (tx, rx) = mpsc::channel::<Result<PathBuf>>();
    let tx_slot = Mutex::new(Some(tx));

    autoreleasepool(|_| {
        let path_ns = NSString::from_str(&path_str);
        let url = NSURL::fileURLWithPath_isDirectory(&path_ns, is_dir);
        let src_label = path_str.clone();

        let handler = RcBlock::new(move |compiled_url: *mut NSURL, err_ptr: *mut NSError| {
            let result = autoreleasepool(|_| -> Result<PathBuf> {
                if !err_ptr.is_null() {
                    let err = unsafe { &*err_ptr };
                    bail!(
                        "CoreML compilation failed for '{}': {}",
                        src_label,
                        err.localizedDescription()
                    );
                }
                if compiled_url.is_null() {
                    bail!("CoreML compilation returned null URL and null error for '{src_label}'");
                }
                let url = unsafe { &*compiled_url };
                let compiled_ns = url
                    .path()
                    .context("CoreML compiled URL had no filesystem path")?;
                Ok(PathBuf::from(compiled_ns.to_string()))
            });

            if let Ok(mut slot) = tx_slot.lock() {
                if let Some(sender) = slot.take() {
                    let _ = sender.send(result);
                }
            }
        });

        unsafe {
            MLModel::compileModelAtURL_completionHandler(&url, &handler);
        }
    });

    rx.recv_timeout(Duration::from_secs(300))
        .context("timed out waiting for CoreML model compilation")?
}

fn latest_mtime(path: &Path) -> Option<SystemTime> {
    let meta = fs::metadata(path).ok()?;
    let mut latest = meta.modified().ok();
    if meta.is_dir() {
        if let Ok(entries) = fs::read_dir(path) {
            for entry in entries.flatten() {
                if let Some(child_time) = latest_mtime(&entry.path()) {
                    latest = match latest {
                        Some(cur) if cur >= child_time => Some(cur),
                        _ => Some(child_time),
                    };
                }
            }
        }
    }
    latest
}

fn replace_dir_atomic(src: &Path, dst: &Path) -> Result<()> {
    let parent = dst.parent().context("cache path has no parent directory")?;
    let staging = parent.join(format!(
        ".{}.tmp-{}",
        dst.file_name().and_then(|s| s.to_str()).unwrap_or("model"),
        std::process::id()
    ));

    if staging.exists() {
        let _ = fs::remove_dir_all(&staging);
    }

    if fs::rename(src, &staging).is_err() {
        copy_dir_recursive(src, &staging)?;
        let _ = fs::remove_dir_all(src);
    }

    if dst.exists() {
        fs::remove_dir_all(dst)?;
    }

    fs::rename(&staging, dst)?;
    Ok(())
}

fn copy_dir_recursive(src: &Path, dst: &Path) -> Result<()> {
    fs::create_dir_all(dst)?;
    for entry in fs::read_dir(src)? {
        let entry = entry?;
        let src_path = entry.path();
        let dst_path = dst.join(entry.file_name());
        if entry.file_type()?.is_dir() {
            copy_dir_recursive(&src_path, &dst_path)?;
        } else {
            fs::copy(&src_path, &dst_path)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compute_target_roundtrip_and_aliases() {
        for (input, expected) in [
            ("cpu_and_neural_engine", ComputeTarget::CpuAndNeuralEngine),
            ("ane", ComputeTarget::CpuAndNeuralEngine),
            ("CPU-AND-NE", ComputeTarget::CpuAndNeuralEngine),
            ("cpu_and_gpu", ComputeTarget::CpuAndGpu),
            ("gpu", ComputeTarget::CpuAndGpu),
            ("cpu_only", ComputeTarget::CpuOnly),
            ("cpu", ComputeTarget::CpuOnly),
            ("all", ComputeTarget::All),
        ] {
            let parsed: ComputeTarget = input.parse().unwrap();
            assert_eq!(parsed, expected);
        }

        assert_eq!(ComputeTarget::default(), ComputeTarget::CpuAndNeuralEngine);
        assert_eq!(
            ComputeTarget::CpuAndNeuralEngine.as_ml_compute_units(),
            MLComputeUnits::CPUAndNeuralEngine
        );
        assert_eq!(
            ComputeTarget::CpuAndGpu.as_ml_compute_units(),
            MLComputeUnits::CPUAndGPU
        );
        assert_eq!(
            ComputeTarget::CpuOnly.as_ml_compute_units(),
            MLComputeUnits::CPUOnly
        );
        assert_eq!(
            ComputeTarget::All.as_ml_compute_units(),
            MLComputeUnits::All
        );
        assert!("bogus".parse::<ComputeTarget>().is_err());
    }

    #[test]
    fn cache_path_is_deterministic_and_unique_per_source() {
        let cache = Path::new("/tmp/ane-cache");
        let a = cache_path_for_source(cache, Path::new("/models/a/embed.mlpackage"));
        let a2 = cache_path_for_source(cache, Path::new("/models/a/embed.mlpackage"));
        let b = cache_path_for_source(cache, Path::new("/models/b/embed.mlpackage"));
        assert_eq!(a, a2);
        assert_ne!(a, b);
        assert_eq!(a.extension().and_then(|e| e.to_str()), Some("mlmodelc"));
    }
}
