//! Stateful chunked causal embedding inference using CoreML `MLState` KV-cache buffers
//! (macOS 15+). Enables streaming long documents up to 32K+ tokens with fixed chunk compute.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use anyhow::{ensure, Context, Result};
use serde::Deserialize;
use tokenizers::Tokenizer;

use ane_coreml::stateful::make_nd_array;
use ane_coreml::tensor::extract_f32_vec;
use ane_coreml::{
    ComputePlanReport, ComputeTarget, CoreMLModel, CoreMLState, FeatureTensor,
    DEFAULT_INPUT_IDS_NAME,
};

use crate::embedding::{l2_normalize, AneEmbedder, EmbeddingOutput};
use crate::manifest::{ModelKind, ModelManifest};

/// Default chunk size streamed per stateful CoreML invocation.
pub const DEFAULT_STATEFUL_CHUNK_SIZE: usize = 512;
/// Default maximum KV-cache sequence length when unspecified.
pub const DEFAULT_STATEFUL_MAX_SEQ_LEN: usize = 32_768;
/// Additive mask value used to block future (non-causal) positions.
const CAUSAL_MASK_BLOCKED: f32 = -1e4;

/// Optional stateful-model metadata read from `model_manifest.json` / `manifest.json`
/// without coupling to a specific `ModelManifest` struct revision.
#[derive(Debug, Default, Deserialize)]
struct StatefulManifestExtras {
    #[serde(default)]
    stateful: Option<bool>,
    #[serde(default)]
    chunk_size: Option<usize>,
    #[serde(default)]
    stateful_chunk_size: Option<usize>,
    #[serde(default)]
    max_seq_len: Option<usize>,
    #[serde(default)]
    stage_files: Option<Vec<String>>,
    #[serde(default)]
    mask_dtype: Option<String>,
    #[serde(default)]
    causal_mask_dtype: Option<String>,
    #[serde(default)]
    input_ids_input: Option<String>,
    #[serde(default)]
    pos_ids_input: Option<String>,
    #[serde(default)]
    causal_mask_input: Option<String>,
    #[serde(default)]
    write_start_input: Option<String>,
    #[serde(default)]
    compact_mask: Option<bool>,
    #[serde(default)]
    valid_key_mask_input: Option<String>,
    #[serde(default)]
    intra_causal_mask_input: Option<String>,
}

/// Reusable input/mask scratch buffers serialized via `Mutex` to avoid per-call
/// 64 MiB allocations and enforce single-flight access on stateful CoreML stages.
struct StatefulScratch {
    input_ids_buf: Vec<i32>,
    pos_ids_buf: Vec<i32>,
    write_start_buf: [i32; 1],
    causal_mask_buf: Vec<f32>,
    dirty_causal_cols: usize,
    valid_key_mask_buf: Vec<f32>,
    intra_causal_mask_buf: Vec<f32>,
}

/// Long-context causal embedder backed by a single or multi-stage stateful CoreML pipeline
/// (`MLState` KV cache).
pub struct StatefulAneEmbedder {
    manifest: ModelManifest,
    compiled_path: PathBuf,
    target: ComputeTarget,
    stages: Vec<CoreMLModel>,
    stage_hidden_in_names: Vec<String>,
    stage_output_names: Vec<String>,
    tokenizer: Tokenizer,
    chunk_size: usize,
    max_seq_len: usize,
    mask_f16: bool,
    compact_mask: bool,
    input_ids_name: String,
    pos_ids_name: Option<String>,
    causal_mask_name: Option<String>,
    valid_key_mask_name: Option<String>,
    intra_causal_mask_name: Option<String>,
    write_start_name: Option<String>,
    scratch: Mutex<StatefulScratch>,
    short_router: Option<Arc<AneEmbedder>>,
    short_router_max_tokens: usize,
}

impl StatefulAneEmbedder {
    /// Returns `true` if `model_dir` contains a manifest declaring `"stateful": true`.
    pub fn is_stateful_manifest(model_dir: &Path) -> bool {
        read_stateful_extras(model_dir)
            .ok()
            .and_then(|e| e.stateful)
            .unwrap_or(false)
    }

    /// Load a single-stage or multi-stage stateful chunked causal embedding model and tokenizer
    /// from `model_dir`.
    pub fn load(model_dir: &Path, target: ComputeTarget) -> Result<Self> {
        let manifest = ModelManifest::load_from_dir(model_dir)?;
        ensure!(
            manifest.kind == ModelKind::Embedding,
            "model '{}' has kind {:?}, expected Embedding",
            manifest.name,
            manifest.kind
        );

        let extras = read_stateful_extras(model_dir)?;
        let stage_rel_paths: Vec<String> = match extras.stage_files.as_ref() {
            Some(files) if !files.is_empty() => files.clone(),
            _ => vec![manifest.model_file.clone()],
        };

        let mut stages = Vec::with_capacity(stage_rel_paths.len());
        let mut stage_hidden_in_names = Vec::with_capacity(stage_rel_paths.len());
        let mut stage_output_names = Vec::with_capacity(stage_rel_paths.len());

        for (idx, rel) in stage_rel_paths.iter().enumerate() {
            let stage_path = model_dir.join(rel);
            // Single handle per stage guarantees new_state() and predict_with_state() match.
            let stage_model = CoreMLModel::load(&stage_path, target)?;
            let in_names = stage_model.input_names()?;
            let hidden_in = if idx == 0 {
                String::new()
            } else {
                resolve_input_name(
                    &in_names,
                    None,
                    &["hidden_states_in", "hidden_states", "input", "x"],
                )
                .unwrap_or_else(|| "hidden_states_in".to_string())
            };
            let out_name = pick_stateful_output_name(&stage_model)?;
            stages.push(stage_model);
            stage_hidden_in_names.push(hidden_in);
            stage_output_names.push(out_name);
        }

        let compiled_path = stages[0].compiled_path().to_path_buf();

        let tok_path = model_dir.join(&manifest.tokenizer_file);
        let mut tokenizer = Tokenizer::from_file(&tok_path).map_err(|err| {
            anyhow::anyhow!("failed to load tokenizer '{}': {err}", tok_path.display())
        })?;
        tokenizer.with_padding(None);
        let _ = tokenizer.with_truncation(None);

        let max_seq_len = extras
            .max_seq_len
            .filter(|&v| v > 0)
            .or_else(|| (manifest.max_length > 0).then_some(manifest.max_length))
            .unwrap_or(DEFAULT_STATEFUL_MAX_SEQ_LEN);

        let chunk_size = extras
            .stateful_chunk_size
            .or(extras.chunk_size)
            .filter(|&v| v > 0)
            .or_else(|| {
                manifest
                    .sorted_buckets()
                    .into_iter()
                    .find(|&b| b == DEFAULT_STATEFUL_CHUNK_SIZE)
            })
            .or_else(|| manifest.sorted_buckets().into_iter().next())
            .unwrap_or(DEFAULT_STATEFUL_CHUNK_SIZE);

        let mask_dtype_raw = extras
            .causal_mask_dtype
            .as_deref()
            .or(extras.mask_dtype.as_deref())
            .or(manifest.mask_dtype.as_deref())
            .map(|s| s.trim().to_ascii_lowercase());
        let mask_f16 = !matches!(mask_dtype_raw.as_deref(), Some("float32" | "fp32" | "f32"));

        let declared_inputs = stages[0].input_names()?;
        let input_ids_name = resolve_input_name(
            &declared_inputs,
            extras.input_ids_input.as_deref(),
            &[DEFAULT_INPUT_IDS_NAME],
        )
        .unwrap_or_else(|| DEFAULT_INPUT_IDS_NAME.to_string());

        let pos_ids_name = resolve_input_name(
            &declared_inputs,
            extras.pos_ids_input.as_deref(),
            &["pos_ids", "position_ids"],
        );
        let compact_mask = extras.compact_mask.unwrap_or(false);
        let (causal_mask_name, valid_key_mask_name, intra_causal_mask_name) = if compact_mask {
            let valid_name = resolve_input_name(
                &declared_inputs,
                extras.valid_key_mask_input.as_deref(),
                &["valid_key_mask", "kv_valid_mask"],
            );
            let intra_name = resolve_input_name(
                &declared_inputs,
                extras.intra_causal_mask_input.as_deref(),
                &["intra_causal_mask", "chunk_causal_mask"],
            );
            ensure!(
                valid_name.is_some() || intra_name.is_some(),
                "model '{}' declares compact_mask=true but none of the expected compact mask \
                 inputs ('valid_key_mask', 'intra_causal_mask') were found in {:?}",
                manifest.name,
                declared_inputs
            );
            (None, valid_name, intra_name)
        } else {
            let causal_name = resolve_input_name(
                &declared_inputs,
                extras.causal_mask_input.as_deref(),
                &["causal_mask", "mask_bias", "attention_mask"],
            );
            (causal_name, None, None)
        };
        let write_start_name = resolve_input_name(
            &declared_inputs,
            extras.write_start_input.as_deref(),
            &["write_start", "cache_offset", "kv_offset"],
        );

        let causal_mask_buf = if causal_mask_name.is_some() {
            let mask_len = chunk_size
                .checked_mul(max_seq_len)
                .context("chunk_size * max_seq_len overflow")?;
            vec![CAUSAL_MASK_BLOCKED; mask_len]
        } else {
            Vec::new()
        };
        let valid_key_mask_buf = if valid_key_mask_name.is_some() {
            vec![CAUSAL_MASK_BLOCKED; max_seq_len]
        } else {
            Vec::new()
        };
        let intra_causal_mask_buf = if intra_causal_mask_name.is_some() {
            build_intra_causal_mask(chunk_size)
        } else {
            Vec::new()
        };

        let scratch = Mutex::new(StatefulScratch {
            input_ids_buf: vec![0i32; chunk_size],
            pos_ids_buf: vec![0i32; chunk_size],
            write_start_buf: [0i32; 1],
            causal_mask_buf,
            dirty_causal_cols: 0,
            valid_key_mask_buf,
            intra_causal_mask_buf,
        });

        Ok(Self {
            manifest,
            compiled_path,
            target,
            stages,
            stage_hidden_in_names,
            stage_output_names,
            tokenizer,
            chunk_size,
            max_seq_len,
            mask_f16,
            compact_mask,
            input_ids_name,
            pos_ids_name,
            causal_mask_name,
            valid_key_mask_name,
            intra_causal_mask_name,
            write_start_name,
            scratch,
            short_router: None,
            short_router_max_tokens: 0,
        })
    }

    /// Check whether a static bucketed embedding model manifest is compatible as a short-text
    /// fast-path router for a stateful embedding model. Returns the maximum token length safely
    /// handled by the static router.
    pub fn check_short_router_compat(
        stateful: &ModelManifest,
        short: &ModelManifest,
    ) -> Result<usize> {
        ensure!(
            short.kind == ModelKind::Embedding,
            "short router '{}' has kind {:?}, expected Embedding",
            short.name,
            short.kind
        );
        ensure!(
            !short.hf_id.trim().is_empty() && stateful.hf_id.eq_ignore_ascii_case(&short.hf_id),
            "short router hf_id '{}' does not match stateful hf_id '{}'",
            short.hf_id,
            stateful.hf_id
        );
        ensure!(
            stateful.dim == short.dim,
            "short router dim {} does not match stateful dim {}",
            short.dim,
            stateful.dim
        );
        ensure!(
            stateful.normalize == short.normalize,
            "short router normalize={} does not match stateful normalize={}",
            short.normalize,
            stateful.normalize
        );
        ensure!(
            stateful.query_prefix == short.query_prefix,
            "short router query_prefix {:?} does not match stateful query_prefix {:?}",
            short.query_prefix,
            stateful.query_prefix
        );
        let max_bucket = short.sorted_buckets().last().copied().unwrap_or(0);
        let short_max = if short.max_length > 0 {
            max_bucket.min(short.max_length)
        } else {
            max_bucket
        };
        ensure!(
            short_max > 0,
            "short router '{}' has no usable sequence length buckets",
            short.name
        );
        Ok(short_max)
    }

    /// Attach a compatible static bucketed embedder in-place to serve inputs within its bucket
    /// range (`<= max_bucket`).
    pub fn attach_short_router(&mut self, embedder: Arc<AneEmbedder>) -> Result<()> {
        let short_max = Self::check_short_router_compat(&self.manifest, embedder.manifest())?;
        self.short_router = Some(embedder);
        self.short_router_max_tokens = short_max;
        Ok(())
    }

    /// Attach a compatible static bucketed embedder to serve inputs within its bucket range
    /// (`<= max_bucket`), avoiding full stateful chunked prefill overhead on short texts.
    pub fn with_short_router(mut self, embedder: Arc<AneEmbedder>) -> Result<Self> {
        self.attach_short_router(embedder)?;
        Ok(self)
    }

    /// Maximum token count routed to the attached static fast-path embedder, if any.
    pub fn short_router_max_tokens(&self) -> Option<usize> {
        self.short_router
            .as_ref()
            .map(|_| self.short_router_max_tokens)
    }

    /// Name of the attached static fast-path embedder model, if any.
    pub fn short_router_model_name(&self) -> Option<&str> {
        self.short_router
            .as_ref()
            .map(|r| r.manifest().name.as_str())
    }

    /// Return the parsed model manifest.
    pub fn manifest(&self) -> &ModelManifest {
        &self.manifest
    }

    /// Return the path to the first stage's compiled `.mlmodelc` directory.
    pub fn compiled_path(&self) -> &Path {
        &self.compiled_path
    }

    /// Return the active CoreML compute target.
    pub fn compute_target(&self) -> ComputeTarget {
        self.target
    }

    /// Fixed number of tokens streamed per stateful chunk call.
    pub fn chunk_size(&self) -> usize {
        self.chunk_size
    }

    /// Maximum KV-cache sequence length supported by the loaded stateful model.
    pub fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    /// Number of sequential stateful pipeline stages.
    pub fn stage_count(&self) -> usize {
        self.stages.len()
    }

    /// Whether compact mask inputs (`valid_key_mask` + `intra_causal_mask`) are enabled.
    pub fn uses_compact_mask(&self) -> bool {
        self.compact_mask
    }

    /// Run `MLComputePlan` audit against the first stage.
    pub fn audit(&self) -> Result<ComputePlanReport> {
        self.stages[0].audit()
    }

    /// Run `MLComputePlan` audit against every pipeline stage.
    pub fn audit_all(&self) -> Result<Vec<ComputePlanReport>> {
        self.stages.iter().map(CoreMLModel::audit).collect()
    }

    /// Tokenize `text` up to `max_length` (clamped by `max_seq_len`), stream chunks through a
    /// fresh `CoreMLState`, extract the last valid token's hidden state, and L2-normalize when
    /// `manifest.normalize` is `true`.
    pub fn embed_long(&self, text: &str) -> Result<EmbeddingOutput> {
        let (out, _truncated_from) = self.embed_long_with_truncation(text)?;
        Ok(out)
    }

    /// Same as [`Self::embed_long`], also returning `Some(original_token_count)` when the input
    /// exceeded `effective_max_len()` and was truncated.
    pub fn embed_long_with_truncation(
        &self,
        text: &str,
    ) -> Result<(EmbeddingOutput, Option<usize>)> {
        let encoding = self
            .tokenizer
            .encode(text, true)
            .map_err(|err| anyhow::anyhow!("tokenization failed: {err}"))?;

        let effective_max = self.effective_max_len();
        let raw_ids = encoding.get_ids();
        ensure!(!raw_ids.is_empty(), "tokenized input produced zero tokens");

        if let Some(ref router) = self.short_router {
            if raw_ids.len() <= self.short_router_max_tokens {
                let out = router.embed_one(text)?;
                return Ok((out, None));
            }
        }

        let truncated_from = (raw_ids.len() > effective_max).then_some(raw_ids.len());
        let used_len = raw_ids.len().min(effective_max);
        let mut token_ids = Vec::with_capacity(used_len);
        for &id in &raw_ids[..used_len] {
            token_ids.push(i32::try_from(id).context("token id overflows i32")?);
        }

        let num_chunks = used_len.div_ceil(self.chunk_size);
        let bucket_len = num_chunks
            .checked_mul(self.chunk_size)
            .context("chunk count * chunk_size overflow")?;

        let embedding = self.embed_tokens_long(&token_ids)?;
        Ok((
            EmbeddingOutput {
                embedding,
                token_count: used_len,
                bucket_len,
            },
            truncated_from,
        ))
    }

    /// Stream pre-tokenized `token_ids` through a fresh `CoreMLState` in chunks of
    /// `chunk_size`, returning the final valid token's hidden state (L2-normalized when
    /// `manifest.normalize` is `true`).
    pub fn embed_tokens_long(&self, token_ids: &[i32]) -> Result<Vec<f32>> {
        ensure!(!token_ids.is_empty(), "token_ids cannot be empty");

        let effective_max = self.effective_max_len();
        let used_len = token_ids.len().min(effective_max);
        let tokens = &token_ids[..used_len];

        let chunk = self.chunk_size;
        let max_seq = self.max_seq_len;
        let num_chunks = used_len.div_ceil(chunk);

        // Serialize concurrent stateful calls (semaphore=1) and reuse pre-allocated buffers.
        let mut scratch = self
            .scratch
            .lock()
            .map_err(|_| anyhow::anyhow!("stateful embedder scratch mutex poisoned"))?;

        if self.causal_mask_name.is_some() && scratch.dirty_causal_cols > 0 {
            let clear_cols = scratch.dirty_causal_cols.min(max_seq);
            for r in 0..chunk {
                let row_off = r * max_seq;
                scratch.causal_mask_buf[row_off..row_off + clear_cols].fill(CAUSAL_MASK_BLOCKED);
            }
            scratch.dirty_causal_cols = 0;
        }
        if self.valid_key_mask_name.is_some() {
            scratch.valid_key_mask_buf.fill(CAUSAL_MASK_BLOCKED);
        }

        let mut states: Vec<CoreMLState> = Vec::with_capacity(self.stages.len());
        for stage in &self.stages {
            states.push(stage.new_state()?);
        }

        let mask_shape = [1usize, 1, chunk, max_seq];
        let valid_key_shape = [1usize, 1, 1, max_seq];
        let intra_shape = [1usize, 1, chunk, chunk];
        let seq_shape = [1usize, chunk];
        let scalar_shape = [1usize];

        let intra_arr = if self.intra_causal_mask_name.is_some() {
            let ft = if self.mask_f16 {
                FeatureTensor::Float16FromF32 {
                    shape: &intra_shape,
                    data: &scratch.intra_causal_mask_buf,
                }
            } else {
                FeatureTensor::Float32 {
                    shape: &intra_shape,
                    data: &scratch.intra_causal_mask_buf,
                }
            };
            Some(make_nd_array(ft)?)
        } else {
            None
        };

        let mut last_raw = Vec::new();
        let mut last_valid_in_chunk = 0usize;

        for chunk_idx in 0..num_chunks {
            let offset = chunk_idx * chunk;
            let valid_in_chunk = (used_len - offset).min(chunk);

            scratch.input_ids_buf.fill(0);
            scratch.input_ids_buf[..valid_in_chunk]
                .copy_from_slice(&tokens[offset..offset + valid_in_chunk]);

            for (r, slot) in scratch.pos_ids_buf.iter_mut().enumerate().take(chunk) {
                let pos = (offset + r).min(max_seq - 1);
                *slot = i32::try_from(pos).context("position id overflows i32")?;
            }

            scratch.write_start_buf[0] =
                i32::try_from(offset).context("write_start offset overflows i32")?;

            if self.causal_mask_name.is_some() {
                update_causal_mask_incremental(
                    &mut scratch.causal_mask_buf,
                    chunk_idx,
                    chunk,
                    max_seq,
                );
                let touched_cols = offset.saturating_add(chunk).min(max_seq);
                scratch.dirty_causal_cols = scratch.dirty_causal_cols.max(touched_cols);
            }
            if self.valid_key_mask_name.is_some() {
                update_valid_key_mask_incremental(
                    &mut scratch.valid_key_mask_buf,
                    chunk_idx,
                    chunk,
                    valid_in_chunk,
                    max_seq,
                );
            }

            // Build shared per-chunk control arrays once and reuse zero-copy across all stages.
            let ids_arr = make_nd_array(FeatureTensor::Int32 {
                shape: &seq_shape,
                data: &scratch.input_ids_buf,
            })?;
            let pos_arr = if self.pos_ids_name.is_some() {
                Some(make_nd_array(FeatureTensor::Int32 {
                    shape: &seq_shape,
                    data: &scratch.pos_ids_buf,
                })?)
            } else {
                None
            };
            let mask_arr = if self.causal_mask_name.is_some() {
                let ft = if self.mask_f16 {
                    FeatureTensor::Float16FromF32 {
                        shape: &mask_shape,
                        data: &scratch.causal_mask_buf,
                    }
                } else {
                    FeatureTensor::Float32 {
                        shape: &mask_shape,
                        data: &scratch.causal_mask_buf,
                    }
                };
                Some(make_nd_array(ft)?)
            } else {
                None
            };
            let valid_key_arr = if self.valid_key_mask_name.is_some() {
                let ft = if self.mask_f16 {
                    FeatureTensor::Float16FromF32 {
                        shape: &valid_key_shape,
                        data: &scratch.valid_key_mask_buf,
                    }
                } else {
                    FeatureTensor::Float32 {
                        shape: &valid_key_shape,
                        data: &scratch.valid_key_mask_buf,
                    }
                };
                Some(make_nd_array(ft)?)
            } else {
                None
            };
            let ws_arr = if self.write_start_name.is_some() {
                Some(make_nd_array(FeatureTensor::Int32 {
                    shape: &scalar_shape,
                    data: &scratch.write_start_buf,
                })?)
            } else {
                None
            };

            let mut stage_hidden = None;
            for stage_idx in 0..self.stages.len() {
                let mut inputs = Vec::with_capacity(5);
                if stage_idx == 0 {
                    inputs.push((self.input_ids_name.as_str(), &*ids_arr));
                } else {
                    let prev = stage_hidden.as_deref().context(
                        "missing intermediate hidden_states tensor between stateful stages",
                    )?;
                    inputs.push((self.stage_hidden_in_names[stage_idx].as_str(), prev));
                }
                if let (Some(ref name), Some(ref arr)) = (&self.pos_ids_name, &pos_arr) {
                    inputs.push((name.as_str(), &**arr));
                }
                if let (Some(ref name), Some(ref arr)) = (&self.causal_mask_name, &mask_arr) {
                    inputs.push((name.as_str(), &**arr));
                }
                if let (Some(ref name), Some(ref arr)) = (&self.valid_key_mask_name, &valid_key_arr)
                {
                    inputs.push((name.as_str(), &**arr));
                }
                if let (Some(ref name), Some(ref arr)) = (&self.intra_causal_mask_name, &intra_arr)
                {
                    inputs.push((name.as_str(), &**arr));
                }
                if let (Some(ref name), Some(ref arr)) = (&self.write_start_name, &ws_arr) {
                    inputs.push((name.as_str(), &**arr));
                }

                let next_arr = self.stages[stage_idx]
                    .predict_arrays_with_state_raw(
                        &inputs,
                        &mut states[stage_idx],
                        &self.stage_output_names[stage_idx],
                    )
                    .with_context(|| {
                        format!(
                            "stateful prediction failed at stage {stage_idx}/{} chunk {chunk_idx}/{num_chunks} (offset={offset})",
                            self.stages.len()
                        )
                    })?;
                stage_hidden = Some(next_arr);
            }

            if chunk_idx + 1 == num_chunks {
                let final_arr = stage_hidden
                    .context("stateful pipeline produced no output tensor on final chunk")?;
                last_raw = extract_f32_vec(&final_arr)?;
            }
            last_valid_in_chunk = valid_in_chunk;
        }

        let mut embedding =
            extract_last_valid_embedding(last_raw, last_valid_in_chunk, chunk, self.manifest.dim)?;
        if self.manifest.normalize {
            l2_normalize(&mut embedding);
        }
        Ok(embedding)
    }

    fn effective_max_len(&self) -> usize {
        if self.manifest.max_length > 0 {
            self.max_seq_len.min(self.manifest.max_length)
        } else {
            self.max_seq_len
        }
    }
}

/// Build a full causal additive attention mask of shape `[1, 1, chunk_size, max_seq_len]`.
///
/// Writes `0.0` for valid causal positions `col <= offset + row` (clamped to `max_seq_len - 1`)
/// and `-1e4` elsewhere.
pub fn build_causal_mask(offset: usize, chunk_size: usize, max_seq_len: usize) -> Vec<f32> {
    let mut mask = vec![CAUSAL_MASK_BLOCKED; chunk_size * max_seq_len];
    if max_seq_len == 0 {
        return mask;
    }
    let last_col = max_seq_len - 1;
    for r in 0..chunk_size {
        let max_col = offset.saturating_add(r).min(last_col);
        let row_off = r * max_seq_len;
        mask[row_off..=row_off + max_col].fill(0.0);
    }
    mask
}

/// Incrementally update a pre-allocated `[1, 1, chunk_size, max_seq_len]` causal mask buffer
/// initialized to `-1e4`, turning newly visible causal entries to `0.0` in `O(chunk^2)` per chunk.
pub(crate) fn update_causal_mask_incremental(
    mask: &mut [f32],
    chunk_idx: usize,
    chunk_size: usize,
    max_seq_len: usize,
) {
    if max_seq_len == 0 {
        return;
    }
    let offset = chunk_idx * chunk_size;
    let last_col = max_seq_len - 1;
    for r in 0..chunk_size {
        let start_col = if chunk_idx == 0 {
            0
        } else {
            let prev_offset = (chunk_idx - 1) * chunk_size;
            prev_offset.saturating_add(r).saturating_add(1)
        };
        if start_col > last_col {
            continue;
        }
        let end_col = offset.saturating_add(r).min(last_col);
        if start_col <= end_col {
            let row_off = r * max_seq_len;
            mask[row_off + start_col..=row_off + end_col].fill(0.0);
        }
    }
}

/// Build the constant lower-triangular intra-chunk causal mask of shape `[1, 1, chunk_size, chunk_size]`.
///
/// Writes `0.0` where `col <= row` and `-1e4` where `col > row`.
pub fn build_intra_causal_mask(chunk_size: usize) -> Vec<f32> {
    let mut mask = vec![CAUSAL_MASK_BLOCKED; chunk_size * chunk_size];
    for r in 0..chunk_size {
        let row_off = r * chunk_size;
        mask[row_off..=row_off + r].fill(0.0);
    }
    mask
}

/// Incrementally update a pre-allocated `[1, 1, 1, max_seq_len]` valid-key mask
/// initialized to `-1e4`, turning positions `[chunk_idx * chunk_size, chunk_idx * chunk_size + valid_in_chunk)`
/// to `0.0` (matching `convert_qwen3_stateful.py::make_valid_key_mask`).
pub(crate) fn update_valid_key_mask_incremental(
    mask: &mut [f32],
    chunk_idx: usize,
    chunk_size: usize,
    valid_in_chunk: usize,
    max_seq_len: usize,
) {
    if max_seq_len == 0 || valid_in_chunk == 0 {
        return;
    }
    let start = chunk_idx.saturating_mul(chunk_size);
    let end = start
        .saturating_add(valid_in_chunk.min(chunk_size))
        .min(max_seq_len)
        .min(mask.len());
    if start < end {
        mask[start..end].fill(0.0);
    }
}

fn extract_last_valid_embedding(
    raw: Vec<f32>,
    valid_in_chunk: usize,
    chunk_size: usize,
    dim: usize,
) -> Result<Vec<f32>> {
    ensure!(valid_in_chunk > 0, "valid_in_chunk must be greater than 0");
    ensure!(
        valid_in_chunk <= chunk_size,
        "valid_in_chunk ({valid_in_chunk}) exceeds chunk_size ({chunk_size})"
    );
    if raw.len() == dim {
        return Ok(raw);
    }

    let expected_seq = chunk_size
        .checked_mul(dim)
        .context("chunk_size * dim overflow")?;
    ensure!(
        raw.len() == expected_seq,
        "unexpected stateful embedding output length {} (expected {} pooled or {} token-level [1, {}, {}])",
        raw.len(),
        dim,
        expected_seq,
        chunk_size,
        dim
    );

    let last_idx = valid_in_chunk - 1;
    let start = last_idx * dim;
    Ok(raw[start..start + dim].to_vec())
}

fn read_stateful_extras(model_dir: &Path) -> Result<StatefulManifestExtras> {
    let preferred = model_dir.join("model_manifest.json");
    let path = if preferred.is_file() {
        preferred
    } else {
        model_dir.join("manifest.json")
    };
    let raw = fs::read_to_string(&path)
        .with_context(|| format!("failed to read manifest file {}", path.display()))?;
    let extras: StatefulManifestExtras = serde_json::from_str(&raw).with_context(|| {
        format!(
            "failed to parse stateful manifest fields in {}",
            path.display()
        )
    })?;
    Ok(extras)
}

fn resolve_input_name(
    declared: &[String],
    explicit: Option<&str>,
    aliases: &[&str],
) -> Option<String> {
    if let Some(name) = explicit.map(str::trim).filter(|s| !s.is_empty()) {
        if declared.iter().any(|d| d == name) {
            return Some(name.to_string());
        }
    }
    for &alias in aliases {
        if let Some(found) = declared.iter().find(|d| d.as_str() == alias) {
            return Some(found.clone());
        }
    }
    None
}

fn pick_stateful_output_name(model: &CoreMLModel) -> Result<String> {
    let names = model.output_names()?;
    for preferred in [
        "embedding",
        "embeddings",
        "last_hidden_state",
        "hidden_states",
        "output",
    ] {
        if let Some(found) = names.iter().find(|n| n.as_str() == preferred) {
            return Ok(found.clone());
        }
    }
    names
        .into_iter()
        .next()
        .context("stateful CoreML embedding model declares no output features")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn causal_mask_values_and_bounds() {
        // Chunk 0 (offset=0, chunk_size=3, max_seq_len=6)
        let m0 = build_causal_mask(0, 3, 6);
        assert_eq!(
            m0,
            vec![
                0.0, -1e4, -1e4, -1e4, -1e4, -1e4, // pos 0
                0.0, 0.0, -1e4, -1e4, -1e4, -1e4, // pos 1
                0.0, 0.0, 0.0, -1e4, -1e4, -1e4, // pos 2
            ]
        );

        // Chunk 1 (offset=3, chunk_size=3, max_seq_len=6)
        let m1 = build_causal_mask(3, 3, 6);
        assert_eq!(
            m1,
            vec![
                0.0, 0.0, 0.0, 0.0, -1e4, -1e4, // pos 3
                0.0, 0.0, 0.0, 0.0, 0.0, -1e4, // pos 4
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, // pos 5
            ]
        );

        // Boundary clamp when offset + row >= max_seq_len
        let m_clamp = build_causal_mask(4, 3, 5);
        assert_eq!(
            m_clamp,
            vec![
                0.0, 0.0, 0.0, 0.0, 0.0, // pos 4
                0.0, 0.0, 0.0, 0.0, 0.0, // clamped to 4
                0.0, 0.0, 0.0, 0.0, 0.0, // clamped to 4
            ]
        );
    }

    #[test]
    fn incremental_causal_mask_matches_reference() {
        let chunk = 4;
        let max_seq = 14;
        let mut buf = vec![CAUSAL_MASK_BLOCKED; chunk * max_seq];

        for chunk_idx in 0..4 {
            let offset = chunk_idx * chunk;
            update_causal_mask_incremental(&mut buf, chunk_idx, chunk, max_seq);
            let expected = build_causal_mask(offset, chunk, max_seq);
            assert_eq!(
                buf, expected,
                "incremental causal mask mismatch at chunk_idx={chunk_idx} (offset={offset})"
            );
        }
    }

    #[test]
    fn extract_last_valid_embedding_handles_seq_and_pooled() {
        // [chunk=3, dim=2]
        let raw = vec![1.0, 2.0, 3.0, 4.0, 99.0, 100.0];
        assert_eq!(
            extract_last_valid_embedding(raw.clone(), 2, 3, 2).unwrap(),
            vec![3.0, 4.0]
        );
        assert_eq!(
            extract_last_valid_embedding(raw, 3, 3, 2).unwrap(),
            vec![99.0, 100.0]
        );
        assert_eq!(
            extract_last_valid_embedding(vec![7.0, 8.0], 1, 3, 2).unwrap(),
            vec![7.0, 8.0]
        );
        assert!(extract_last_valid_embedding(vec![1.0], 1, 3, 2).is_err());
        assert!(extract_last_valid_embedding(vec![1.0, 2.0], 0, 3, 2).is_err());
    }

    #[test]
    fn parse_stateful_manifest_extras() {
        let json = r#"{
            "name": "qwen3-0.6b-stateful",
            "hf_id": "Qwen/Qwen3-Embedding-0.6B",
            "kind": "embedding",
            "pooling": "last",
            "dim": 1024,
            "buckets": [512],
            "max_length": 32768,
            "normalize": true,
            "model_file": "model.mlpackage",
            "tokenizer_file": "tokenizer.json",
            "stateful": true,
            "chunk_size": 512,
            "max_seq_len": 32768,
            "mask_dtype": "float16"
        }"#;
        let extras: StatefulManifestExtras = serde_json::from_str(json).unwrap();
        assert_eq!(extras.stateful, Some(true));
        assert_eq!(extras.chunk_size, Some(512));
        assert_eq!(extras.max_seq_len, Some(32768));
        assert_eq!(extras.mask_dtype.as_deref(), Some("float16"));
        assert_eq!(extras.compact_mask, None);
    }

    #[test]
    fn compact_mask_helpers_and_manifest_fields() {
        let intra = build_intra_causal_mask(3);
        assert_eq!(
            intra,
            vec![
                0.0, -1e4, -1e4, //
                0.0, 0.0, -1e4, //
                0.0, 0.0, 0.0, //
            ]
        );

        let mut valid = vec![CAUSAL_MASK_BLOCKED; 10];
        // Chunk 0 partial (2 valid tokens): [0..2) unmasked.
        update_valid_key_mask_incremental(&mut valid, 0, 3, 2, 10);
        assert_eq!(
            valid,
            vec![0.0, 0.0, -1e4, -1e4, -1e4, -1e4, -1e4, -1e4, -1e4, -1e4]
        );

        // Chunk 0 full (3 valid tokens): [0..3) unmasked.
        update_valid_key_mask_incremental(&mut valid, 0, 3, 3, 10);
        assert_eq!(
            valid,
            vec![0.0, 0.0, 0.0, -1e4, -1e4, -1e4, -1e4, -1e4, -1e4, -1e4]
        );

        // Chunk 1 partial (2 valid tokens): [0..5) unmasked.
        update_valid_key_mask_incremental(&mut valid, 1, 3, 2, 10);
        assert_eq!(
            valid,
            vec![0.0, 0.0, 0.0, 0.0, 0.0, -1e4, -1e4, -1e4, -1e4, -1e4]
        );

        // Chunk 1 full, chunk 2 full, chunk 3 partial clamped at max_seq_len=10.
        update_valid_key_mask_incremental(&mut valid, 1, 3, 3, 10);
        update_valid_key_mask_incremental(&mut valid, 2, 3, 3, 10);
        update_valid_key_mask_incremental(&mut valid, 3, 3, 3, 10);
        assert_eq!(valid, vec![0.0; 10]);

        // Past max_seq_len is a no-op.
        update_valid_key_mask_incremental(&mut valid, 4, 3, 3, 10);
        assert_eq!(valid, vec![0.0; 10]);

        let json = r#"{
            "compact_mask": true,
            "valid_key_mask_input": "kv_valid_mask",
            "intra_causal_mask_input": "chunk_causal_mask"
        }"#;
        let extras: StatefulManifestExtras = serde_json::from_str(json).unwrap();
        assert_eq!(extras.compact_mask, Some(true));
        assert_eq!(
            extras.valid_key_mask_input.as_deref(),
            Some("kv_valid_mask")
        );
        assert_eq!(
            extras.intra_causal_mask_input.as_deref(),
            Some("chunk_causal_mask")
        );
    }

    fn sample_manifest(name: &str, hf_id: &str, dim: usize, buckets: Vec<usize>) -> ModelManifest {
        ModelManifest {
            name: name.to_string(),
            hf_id: hf_id.to_string(),
            kind: ModelKind::Embedding,
            pooling: crate::manifest::PoolingMode::Last,
            dim,
            buckets,
            max_length: 8192,
            normalize: true,
            query_prefix: Some("Instruct: test\nQuery: ".to_string()),
            model_file: "model.mlpackage".to_string(),
            tokenizer_file: "tokenizer.json".to_string(),
            compute_plan: None,
            vision_model_file: None,
            text_model_file: None,
            shape_mode: Some("multifunction".to_string()),
            function_names: None,
            mask_input: None,
            mask_dtype: None,
            batch_sizes: None,
            batch_functions: None,
            compat_mode: None,
            bucket_files: None,
            quantize: None,
            stateful: false,
            stateful_chunk_size: None,
            pad_token_id: None,
        }
    }

    #[test]
    fn short_router_compat_checks_manifest_invariants() {
        let stateful = sample_manifest(
            "qwen3-embedding-0.6b-8k-fp16",
            "Qwen/Qwen3-Embedding-0.6B",
            1024,
            vec![512],
        );
        let mut short = sample_manifest(
            "qwen3-embedding-0.6b-int8",
            "Qwen/Qwen3-Embedding-0.6B",
            1024,
            vec![128, 512, 1024],
        );
        short.max_length = 1024;
        assert_eq!(
            StatefulAneEmbedder::check_short_router_compat(&stateful, &short).unwrap(),
            1024
        );

        let mut bad_hf = short.clone();
        bad_hf.hf_id = "BAAI/bge-small-en-v1.5".to_string();
        assert!(StatefulAneEmbedder::check_short_router_compat(&stateful, &bad_hf).is_err());

        let mut bad_dim = short.clone();
        bad_dim.dim = 384;
        assert!(StatefulAneEmbedder::check_short_router_compat(&stateful, &bad_dim).is_err());

        let mut bad_norm = short.clone();
        bad_norm.normalize = false;
        assert!(StatefulAneEmbedder::check_short_router_compat(&stateful, &bad_norm).is_err());

        let mut bad_prefix = short.clone();
        bad_prefix.query_prefix = None;
        assert!(StatefulAneEmbedder::check_short_router_compat(&stateful, &bad_prefix).is_err());

        let mut empty_buckets = short;
        empty_buckets.buckets.clear();
        assert!(StatefulAneEmbedder::check_short_router_compat(&stateful, &empty_buckets).is_err());
    }
}
