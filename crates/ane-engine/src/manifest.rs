//! Model manifest schema and loader.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{bail, ensure, Context, Result};
use serde::{Deserialize, Serialize};

use ane_coreml::{detect_chip_profile, ensure_compiled_model, ComputeTarget, CoreMLModel};

/// Supported model task types.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelKind {
    Embedding,
    Reranker,
    #[serde(alias = "multimodal_clip")]
    MultimodalClip,
}

fn default_pooling_none() -> PoolingMode {
    PoolingMode::None
}

/// Pooling strategy applied when a model emits token-level hidden states.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PoolingMode {
    Cls,
    Mean,
    #[serde(alias = "last_token_norm", alias = "last_token")]
    Last,
    None,
}

/// Metadata describing a locally converted ANE CoreML model package.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelManifest {
    pub name: String,
    pub hf_id: String,
    pub kind: ModelKind,
    #[serde(default = "default_pooling_none")]
    pub pooling: PoolingMode,
    pub dim: usize,
    #[serde(default)]
    pub buckets: Vec<usize>,
    #[serde(default)]
    pub max_length: usize,
    #[serde(default)]
    pub normalize: bool,
    #[serde(default)]
    pub query_prefix: Option<String>,
    #[serde(default)]
    pub model_file: String,
    pub tokenizer_file: String,
    #[serde(default)]
    pub compute_plan: Option<serde_json::Value>,
    #[serde(default)]
    pub vision_model_file: Option<String>,
    #[serde(default)]
    pub text_model_file: Option<String>,
    #[serde(default)]
    pub shape_mode: Option<String>,
    #[serde(default)]
    pub function_names: Option<BTreeMap<String, String>>,
    #[serde(default)]
    pub mask_input: Option<String>,
    #[serde(default)]
    pub mask_dtype: Option<String>,
    #[serde(default)]
    pub batch_sizes: Option<Vec<usize>>,
    #[serde(default)]
    pub batch_functions: Option<BTreeMap<String, String>>,
    #[serde(default)]
    pub compat_mode: Option<String>,
    #[serde(default)]
    pub bucket_files: Option<BTreeMap<String, String>>,
    #[serde(default)]
    pub quantize: Option<String>,
    #[serde(default)]
    pub stateful: bool,
    #[serde(default)]
    pub stateful_chunk_size: Option<usize>,
    #[serde(default)]
    pub pad_token_id: Option<i32>,
}

/// Resolve the padding token ID for fixed-bucket padding.
///
/// Prefers `manifest.pad_token_id`, then the tokenizer's configured padding ID, else `0` (BERT).
pub(crate) fn resolve_pad_token_id(
    manifest: &ModelManifest,
    tokenizer: &tokenizers::Tokenizer,
) -> i32 {
    manifest
        .pad_token_id
        .or_else(|| tokenizer.get_padding().map(|p| p.pad_id as i32))
        .unwrap_or(0)
}

/// Returns `true` if `dir` contains a recognized model manifest file
/// (`model_manifest.json` or `manifest.json`).
pub(crate) fn has_manifest_file(dir: &Path) -> bool {
    dir.join("model_manifest.json").is_file() || dir.join("manifest.json").is_file()
}

impl ModelManifest {
    /// Load and validate `model_manifest.json` (or legacy `manifest.json`) from a model directory.
    pub fn load_from_dir(dir: &Path) -> Result<Self> {
        let preferred = dir.join("model_manifest.json");
        let path = if preferred.is_file() {
            preferred
        } else {
            dir.join("manifest.json")
        };
        let raw = fs::read_to_string(&path)
            .with_context(|| format!("failed to read manifest file {}", path.display()))?;
        let manifest: Self = serde_json::from_str(&raw)
            .with_context(|| format!("failed to parse manifest JSON {}", path.display()))?;
        manifest.validate()?;
        Ok(manifest)
    }

    /// Validate structural invariants of the manifest.
    pub fn validate(&self) -> Result<()> {
        ensure!(
            !self.name.trim().is_empty(),
            "manifest.name cannot be empty"
        );
        match self.kind {
            ModelKind::MultimodalClip => {
                ensure!(self.dim > 0, "multimodal_clip manifest.dim must be > 0");
                ensure!(
                    self.vision_model_file
                        .as_deref()
                        .is_some_and(|s| !s.trim().is_empty()),
                    "multimodal_clip manifest.vision_model_file cannot be empty"
                );
                ensure!(
                    self.text_model_file
                        .as_deref()
                        .is_some_and(|s| !s.trim().is_empty()),
                    "multimodal_clip manifest.text_model_file cannot be empty"
                );
            }
            ModelKind::Embedding | ModelKind::Reranker => {
                if self.stateful {
                    ensure!(
                        !self.buckets.is_empty() || self.stateful_chunk_size.unwrap_or(0) > 0,
                        "stateful manifest must specify stateful_chunk_size or non-empty buckets"
                    );
                } else {
                    ensure!(
                        !self.buckets.is_empty(),
                        "manifest.buckets must contain at least one sequence length"
                    );
                    ensure!(
                        self.buckets.iter().all(|&b| b > 0),
                        "manifest.buckets entries must all be > 0"
                    );
                }
                if self.kind == ModelKind::Embedding {
                    ensure!(self.dim > 0, "embedding manifest.dim must be > 0");
                }
                ensure!(
                    !self.model_file.trim().is_empty(),
                    "manifest.model_file cannot be empty"
                );
            }
        }
        ensure!(
            !self.tokenizer_file.trim().is_empty(),
            "manifest.tokenizer_file cannot be empty"
        );
        Ok(())
    }

    /// Return sorted unique bucket lengths.
    pub fn sorted_buckets(&self) -> Vec<usize> {
        let mut sorted = self.buckets.clone();
        sorted.sort_unstable();
        sorted.dedup();
        sorted
    }

    /// Return `Some((mask_input_name, is_f16))` if the manifest specifies an additive
    /// float attention mask bias input (e.g. `mask_input: "mask_bias"` or
    /// `mask_dtype: "float16" | "float32"`).
    pub fn uses_mask_bias(&self) -> Option<(String, bool)> {
        let mask_name = self.mask_input.as_deref().map(str::trim);
        let dtype = self
            .mask_dtype
            .as_deref()
            .map(|d| d.trim().to_ascii_lowercase());
        match (mask_name, dtype.as_deref()) {
            (Some("mask_bias"), Some("float32" | "fp32" | "f32")) => {
                Some(("mask_bias".to_string(), false))
            }
            (Some("mask_bias"), _) => Some(("mask_bias".to_string(), true)),
            (Some(name), Some("float32" | "fp32" | "f32")) if !name.is_empty() => {
                Some((name.to_string(), false))
            }
            (Some(name), Some("float16" | "fp16" | "f16")) if !name.is_empty() => {
                Some((name.to_string(), true))
            }
            (None, Some("float32" | "fp32" | "f32")) => Some(("mask_bias".to_string(), false)),
            (None, Some("float16" | "fp16" | "f16")) => Some(("mask_bias".to_string(), true)),
            _ => None,
        }
    }

    /// Parse `batch_functions` keys of the form `"BxS"` (e.g. `"1x128"`, `"8x128"`, `"16x128"`)
    /// into a map keyed by `(batch_size, seq_len)`.
    pub fn parse_batch_functions(&self) -> BTreeMap<(usize, usize), String> {
        let mut out = BTreeMap::new();
        let Some(ref map) = self.batch_functions else {
            return out;
        };
        for (key, fn_name) in map {
            let trimmed = key.trim();
            let Some((b_str, s_str)) = trimmed.split_once('x').or_else(|| trimmed.split_once('X'))
            else {
                continue;
            };
            let (Ok(batch_size), Ok(seq_len)) =
                (b_str.trim().parse::<usize>(), s_str.trim().parse::<usize>())
            else {
                continue;
            };
            if batch_size > 0 && seq_len > 0 && !fn_name.trim().is_empty() {
                out.insert((batch_size, seq_len), fn_name.trim().to_string());
            }
        }
        out
    }
}

/// Choose the default bucket length (`128` if present, otherwise the smallest bucket).
pub(crate) fn pick_default_bucket(sorted_buckets: &[usize]) -> usize {
    if sorted_buckets.contains(&128) {
        128
    } else {
        sorted_buckets[0]
    }
}

/// Return an actionable error when a model requires macOS 15+ multi-function CoreML APIs
/// on an older macOS version without per-bucket `bucket_files`.
fn check_multifunction_compat(
    manifest: &ModelManifest,
    supports_multifunction: bool,
    macos_version: &str,
) -> Result<()> {
    let has_bucket_files = manifest
        .bucket_files
        .as_ref()
        .is_some_and(|m| !m.is_empty());
    let requires_multifunction = manifest.batch_functions.is_some()
        || manifest.function_names.is_some()
        || manifest.shape_mode.as_deref() == Some("multifunction");

    if !has_bucket_files && requires_multifunction && !supports_multifunction {
        let os_label = if macos_version.is_empty() {
            "this macOS version".to_string()
        } else {
            format!("macOS {macos_version}")
        };
        bail!(
            "model '{}' requires CoreML multi-function support (macOS 15+), which is unavailable on {os_label}. \
             Pull or convert the `--compat macos14` per-bucket variant instead (with `bucket_files` in model_manifest.json).",
            manifest.name
        );
    }

    Ok(())
}

/// Parse a `bucket_files` key such as `"128"` (interpreted as `(1, 128)`) or `"8x128"`.
fn parse_bucket_file_key(key: &str) -> Option<(usize, usize)> {
    let trimmed = key.trim();
    if let Some((b_str, s_str)) = trimmed.split_once('x').or_else(|| trimmed.split_once('X')) {
        let batch_size = b_str.trim().parse::<usize>().ok()?;
        let seq_len = s_str.trim().parse::<usize>().ok()?;
        if batch_size > 0 && seq_len > 0 {
            return Some((batch_size, seq_len));
        }
        return None;
    }
    let seq_len = trimmed.parse::<usize>().ok()?;
    (seq_len > 0).then_some((1, seq_len))
}

/// Compile the model package(s) and load a `CoreMLModel` handle pool for every declared
/// `(batch_size, seq_len)` entry point.
///
/// Precedence:
/// 1. `manifest.bucket_files` (macOS 14 Sonoma per-bucket `.mlpackage` files, no `setFunctionName`).
/// 2. `manifest.batch_functions` (plus any missing `batch_size=1` buckets from `manifest.function_names`).
/// 3. `manifest.function_names` mapped at `batch_size=1`.
/// 4. Single default CoreML model shared across all buckets at `batch_size=1`.
///
/// Returns `(compiled_path, batch_models, available_batch_sizes)`.
pub(crate) type LoadedBatchModels = (
    PathBuf,
    BTreeMap<(usize, usize), Arc<CoreMLModel>>,
    Vec<usize>,
);

pub(crate) fn load_batch_models(
    model_dir: &Path,
    manifest: &ModelManifest,
    target: ComputeTarget,
    pool_size: usize,
) -> Result<LoadedBatchModels> {
    let pool_size = pool_size.max(1);
    let sorted_buckets = manifest.sorted_buckets();

    let chip = detect_chip_profile();
    check_multifunction_compat(manifest, chip.supports_multifunction, &chip.macos_version)?;

    let mut batch_models: BTreeMap<(usize, usize), Arc<CoreMLModel>> = BTreeMap::new();

    if let Some(bucket_files) = manifest.bucket_files.as_ref().filter(|m| !m.is_empty()) {
        let mut compiled_cache: BTreeMap<String, PathBuf> = BTreeMap::new();
        let mut loaded_cache: BTreeMap<String, Arc<CoreMLModel>> = BTreeMap::new();

        for (key, rel_path) in bucket_files {
            let Some((batch_size, seq_len)) = parse_bucket_file_key(key) else {
                continue;
            };
            let rel_trimmed = rel_path.trim();
            ensure!(
                !rel_trimmed.is_empty(),
                "manifest '{}' has empty bucket_files path for key '{key}'",
                manifest.name
            );

            let model = if let Some(existing) = loaded_cache.get(rel_trimmed) {
                Arc::clone(existing)
            } else {
                let compiled = if let Some(c) = compiled_cache.get(rel_trimmed) {
                    c.clone()
                } else {
                    let pkg_path = model_dir.join(rel_trimmed);
                    let c = ensure_compiled_model(&pkg_path).with_context(|| {
                        format!(
                            "failed to compile bucket_files entry '{key}' ({}) for model '{}'",
                            pkg_path.display(),
                            manifest.name
                        )
                    })?;
                    compiled_cache.insert(rel_trimmed.to_string(), c.clone());
                    c
                };
                let loaded = Arc::new(CoreMLModel::load_with_pool(
                    &compiled, target, None, pool_size,
                )?);
                loaded_cache.insert(rel_trimmed.to_string(), Arc::clone(&loaded));
                loaded
            };

            batch_models.insert((batch_size, seq_len), model);
        }

        ensure!(
            !batch_models.is_empty(),
            "manifest '{}' has bucket_files but no valid bucket entries could be parsed",
            manifest.name
        );

        let default_bucket = pick_default_bucket(&sorted_buckets);
        let compiled_path = batch_models
            .get(&(1, default_bucket))
            .or_else(|| batch_models.values().next())
            .map(|m| m.compiled_path().to_path_buf())
            .context("bucket_files loaded no models")?;

        let mut available_batches: Vec<usize> = batch_models.keys().map(|&(b, _)| b).collect();
        available_batches.sort_unstable();
        available_batches.dedup();

        return Ok((compiled_path, batch_models, available_batches));
    }

    let model_path = model_dir.join(&manifest.model_file);
    let compiled_path = ensure_compiled_model(&model_path)?;

    let parsed_batch = manifest.parse_batch_functions();

    if !parsed_batch.is_empty() {
        for ((batch_size, seq_len), fn_name) in parsed_batch {
            let model =
                CoreMLModel::load_with_pool(&compiled_path, target, Some(&fn_name), pool_size)?;
            batch_models.insert((batch_size, seq_len), Arc::new(model));
        }

        if let Some(ref fn_map) = manifest.function_names {
            for &bucket in &sorted_buckets {
                if let std::collections::btree_map::Entry::Vacant(e) =
                    batch_models.entry((1, bucket))
                {
                    if let Some(fn_name) = fn_map.get(&bucket.to_string()) {
                        let model = CoreMLModel::load_with_pool(
                            &compiled_path,
                            target,
                            Some(fn_name),
                            pool_size,
                        )?;
                        e.insert(Arc::new(model));
                    }
                }
            }
        }
    } else if let Some(ref fn_map) = manifest.function_names {
        for &bucket in &sorted_buckets {
            let bucket_key = bucket.to_string();
            let fn_name = fn_map.get(&bucket_key).with_context(|| {
                format!(
                    "manifest '{}' missing function_names entry for bucket {bucket}",
                    manifest.name
                )
            })?;
            let model =
                CoreMLModel::load_with_pool(&compiled_path, target, Some(fn_name), pool_size)?;
            batch_models.insert((1, bucket), Arc::new(model));
        }
    } else {
        let shared = Arc::new(CoreMLModel::load_with_pool(
            &compiled_path,
            target,
            None,
            pool_size,
        )?);
        for &bucket in &sorted_buckets {
            batch_models.insert((1, bucket), Arc::clone(&shared));
        }
    }

    let mut available_batches: Vec<usize> = batch_models.keys().map(|&(b, _)| b).collect();
    available_batches.sort_unstable();
    available_batches.dedup();

    Ok((compiled_path, batch_models, available_batches))
}

/// Plan execution chunks `(start, valid_count, exec_batch_size)` for `total` items in a
/// single bucket given the sorted ascending list of available batch sizes for that bucket.
pub(crate) fn plan_batch_chunks(
    total: usize,
    available_for_bucket: &[usize],
) -> Vec<(usize, usize, usize)> {
    let mut plans = Vec::new();
    let mut start = 0usize;

    while start < total {
        let remaining = total - start;
        let chosen = available_for_bucket
            .iter()
            .copied()
            .rev()
            .find(|&b| {
                if b >= 16 {
                    remaining >= (b * 3) / 4
                } else if b >= 4 {
                    remaining > b / 2
                } else if b == 2 {
                    remaining >= 2
                } else {
                    true
                }
            })
            .unwrap_or_else(|| available_for_bucket.first().copied().unwrap_or(1));

        let valid_count = remaining.min(chosen);
        plans.push((start, valid_count, chosen));
        start += valid_count;
    }

    plans
}

/// Determine whether a model uses additive `mask_bias` input by inspecting manifest metadata
/// first and falling back to checking `model.input_names()` for `"mask_bias"`.
pub(crate) fn detect_mask_mode(
    manifest: &ModelManifest,
    model: &CoreMLModel,
) -> Option<(String, bool)> {
    if let Some(mode) = manifest.uses_mask_bias() {
        return Some(mode);
    }
    if let Ok(names) = model.input_names() {
        if names.iter().any(|n| n == "mask_bias") {
            return Some(("mask_bias".to_string(), true));
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deserialize_manifest_json() {
        let json = r#"{
            "name": "bge-small-en-v1.5",
            "hf_id": "BAAI/bge-small-en-v1.5",
            "kind": "embedding",
            "pooling": "cls",
            "dim": 384,
            "buckets": [64, 128, 256, 512],
            "max_length": 512,
            "normalize": true,
            "query_prefix": "Represent this sentence for searching relevant passages: ",
            "model_file": "model.mlpackage",
            "tokenizer_file": "tokenizer.json",
            "compute_plan": null
        }"#;
        let m: ModelManifest = serde_json::from_str(json).unwrap();
        assert_eq!(m.kind, ModelKind::Embedding);
        assert_eq!(m.pooling, PoolingMode::Cls);
        assert_eq!(m.dim, 384);
        assert_eq!(m.uses_mask_bias(), None);
        assert!(m.parse_batch_functions().is_empty());
        m.validate().unwrap();
    }

    #[test]
    fn parses_mask_bias_and_batch_functions() {
        let json = r#"{
            "name": "bge-small-en-v1.5",
            "hf_id": "BAAI/bge-small-en-v1.5",
            "kind": "embedding",
            "pooling": "cls",
            "dim": 384,
            "buckets": [64, 128],
            "max_length": 512,
            "normalize": true,
            "query_prefix": null,
            "model_file": "model.mlpackage",
            "tokenizer_file": "tokenizer.json",
            "compute_plan": null,
            "mask_input": "mask_bias",
            "mask_dtype": "float16",
            "batch_sizes": [1, 8, 16],
            "batch_functions": {
                "1x64": "fn_1x64",
                "8x128": "fn_8x128",
                "16x128": "fn_16x128",
                "invalid": "ignored"
            }
        }"#;
        let m: ModelManifest = serde_json::from_str(json).unwrap();
        assert_eq!(m.uses_mask_bias(), Some(("mask_bias".to_string(), true)));
        let parsed = m.parse_batch_functions();
        assert_eq!(parsed.get(&(1, 64)).map(String::as_str), Some("fn_1x64"));
        assert_eq!(parsed.get(&(8, 128)).map(String::as_str), Some("fn_8x128"));
        assert_eq!(
            parsed.get(&(16, 128)).map(String::as_str),
            Some("fn_16x128")
        );
        assert_eq!(parsed.len(), 3);
    }

    #[test]
    fn batch_chunk_planner_uses_expected_thresholds() {
        assert_eq!(plan_batch_chunks(12, &[1, 8, 16]), vec![(0, 12, 16)]);
        assert_eq!(
            plan_batch_chunks(11, &[1, 8, 16]),
            vec![(0, 8, 8), (8, 1, 1), (9, 1, 1), (10, 1, 1)]
        );
        assert_eq!(plan_batch_chunks(5, &[1, 8]), vec![(0, 5, 8)]);
        assert_eq!(
            plan_batch_chunks(4, &[1, 8]),
            vec![(0, 1, 1), (1, 1, 1), (2, 1, 1), (3, 1, 1)]
        );
        assert_eq!(
            plan_batch_chunks(32, &[1, 8, 16]),
            vec![(0, 16, 16), (16, 16, 16)]
        );
    }

    #[test]
    fn compat_fields_and_macos14_guard() {
        let json = r#"{
            "name": "bge-small-en-v1.5",
            "hf_id": "BAAI/bge-small-en-v1.5",
            "kind": "embedding",
            "pooling": "cls",
            "dim": 384,
            "buckets": [64, 128],
            "max_length": 512,
            "normalize": true,
            "query_prefix": null,
            "model_file": "model.mlpackage",
            "tokenizer_file": "tokenizer.json",
            "compute_plan": null,
            "shape_mode": "multifunction",
            "function_names": { "64": "fn_64", "128": "fn_128" },
            "quantize": "int8"
        }"#;
        let mut m: ModelManifest = serde_json::from_str(json).unwrap();
        assert_eq!(m.compat_mode, None);
        assert_eq!(m.bucket_files, None);
        assert_eq!(m.quantize.as_deref(), Some("int8"));

        // On macOS 15+, multi-function is allowed.
        check_multifunction_compat(&m, true, "15.2").unwrap();

        // On macOS 14 without bucket_files, fail with actionable --compat macos14 error.
        let err = check_multifunction_compat(&m, false, "14.7").unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("--compat macos14"), "unexpected error: {msg}");
        assert!(msg.contains("14.7"), "unexpected error: {msg}");

        // With bucket_files present, macOS 14 succeeds cleanly.
        m.compat_mode = Some("macos14".to_string());
        let mut files = BTreeMap::new();
        files.insert("64".to_string(), "model_64.mlpackage".to_string());
        files.insert("128".to_string(), "model_128.mlpackage".to_string());
        m.bucket_files = Some(files);
        check_multifunction_compat(&m, false, "14.7").unwrap();

        assert_eq!(parse_bucket_file_key("128"), Some((1, 128)));
        assert_eq!(parse_bucket_file_key("8x128"), Some((8, 128)));
        assert_eq!(parse_bucket_file_key("invalid"), None);
    }

    #[test]
    fn parse_real_clip_manifest_if_present() {
        let clip_dir = std::env::var_os("HOME")
            .map(|h| PathBuf::from(h).join(".ane-sidecar/models/clip-vit-base-patch32"));
        if let Some(clip_dir) = clip_dir
            .as_deref()
            .filter(|d| d.join("model_manifest.json").is_file())
        {
            let m = ModelManifest::load_from_dir(clip_dir).unwrap();
            assert_eq!(m.kind, ModelKind::MultimodalClip);
            assert_eq!(m.dim, 512);
            assert_eq!(m.vision_model_file.as_deref(), Some("vision.mlpackage"));
            assert_eq!(m.text_model_file.as_deref(), Some("text.mlpackage"));
            assert_eq!(m.pooling, PoolingMode::None);
            m.validate().unwrap();
        } else {
            let json = r#"{
                "name": "clip-vit-base-patch32",
                "hf_id": "openai/clip-vit-base-patch32",
                "kind": "multimodal_clip",
                "dim": 512,
                "normalize": true,
                "max_length": 77,
                "vision_model_file": "vision.mlpackage",
                "text_model_file": "text.mlpackage",
                "tokenizer_file": "tokenizer.json"
            }"#;
            let m: ModelManifest = serde_json::from_str(json).unwrap();
            assert_eq!(m.kind, ModelKind::MultimodalClip);
            assert_eq!(m.dim, 512);
            m.validate().unwrap();
        }
    }

    #[test]
    fn clip_manifest_validation_rejects_missing_vision_or_text_model() {
        let json = r#"{
            "name": "clip-bad",
            "hf_id": "openai/clip-vit-base-patch32",
            "kind": "multimodal_clip",
            "dim": 512,
            "tokenizer_file": "tokenizer.json"
        }"#;
        let m: ModelManifest = serde_json::from_str(json).unwrap();
        assert!(m.validate().is_err());
    }

    #[test]
    fn parse_stateful_last_token_norm_manifest() {
        let inline = r#"{
            "name": "qwen3-stateful-test",
            "hf_id": "Qwen/Qwen3-Embedding-0.6B",
            "kind": "embedding",
            "pooling": "last_token_norm",
            "dim": 1024,
            "max_length": 8192,
            "stateful": true,
            "stateful_chunk_size": 512,
            "normalize": true,
            "model_file": "stage_0.mlpackage",
            "tokenizer_file": "tokenizer.json"
        }"#;
        let m: ModelManifest = serde_json::from_str(inline).unwrap();
        assert_eq!(m.pooling, PoolingMode::Last);
        assert!(m.stateful);
        assert_eq!(m.stateful_chunk_size, Some(512));
        m.validate().unwrap();

        if let Some(real_dir) = std::env::var_os("HOME")
            .map(|h| PathBuf::from(h).join(".ane-sidecar/models/qwen3-embedding-0.6b-8k-fp16"))
            .filter(|d| d.join("model_manifest.json").is_file())
        {
            let real = ModelManifest::load_from_dir(&real_dir).unwrap();
            assert_eq!(real.kind, ModelKind::Embedding);
            assert_eq!(real.pooling, PoolingMode::Last);
            assert!(real.stateful);
            assert_eq!(real.stateful_chunk_size, Some(512));
            assert_eq!(real.dim, 1024);
            assert_eq!(real.max_length, 8192);
        }
    }
}
