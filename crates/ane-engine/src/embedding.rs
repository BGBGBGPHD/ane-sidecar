//! ANE-accelerated text embedding inference.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use anyhow::{bail, ensure, Context, Result};
use tokenizers::Tokenizer;

use ane_coreml::{
    default_pool_size, ComputePlanReport, ComputeTarget, CoreMLModel, DEFAULT_INPUT_IDS_NAME,
};

use crate::manifest::{
    detect_mask_mode, load_batch_models, pick_default_bucket, plan_batch_chunks,
    resolve_pad_token_id, ModelKind, ModelManifest, PoolingMode,
};

/// Output from a single embedding request.
#[derive(Debug, Clone)]
pub struct EmbeddingOutput {
    pub embedding: Vec<f32>,
    pub token_count: usize,
    pub bucket_len: usize,
}

/// Embedding model executed via CoreML (targeting ANE by default).
pub struct AneEmbedder {
    manifest: ModelManifest,
    sorted_buckets: Vec<usize>,
    available_batches: Vec<usize>,
    compiled_path: PathBuf,
    target: ComputeTarget,
    batch_models: BTreeMap<(usize, usize), Arc<CoreMLModel>>,
    default_bucket: usize,
    mask_mode: Option<(String, bool)>,
    pool_size: usize,
    tokenizer: Tokenizer,
    pad_token_id: i32,
    output_name: String,
    kernel_dispatches: Mutex<BTreeMap<String, u64>>,
}

impl AneEmbedder {
    /// Load an embedding model and its tokenizer from `model_dir` using the default pool size
    /// (`ANE_SIDECAR_CONCURRENCY`, clamped `1..=8`, default `2`).
    pub fn load(model_dir: &Path, target: ComputeTarget) -> Result<Self> {
        Self::load_with_pool(model_dir, target, default_pool_size())
    }

    /// Load an embedding model and its tokenizer from `model_dir` with an explicit handle pool size.
    pub fn load_with_pool(
        model_dir: &Path,
        target: ComputeTarget,
        pool_size: usize,
    ) -> Result<Self> {
        let pool_size = pool_size.max(1);
        let manifest = ModelManifest::load_from_dir(model_dir)?;
        ensure!(
            manifest.kind == ModelKind::Embedding,
            "model '{}' has kind {:?}, expected Embedding",
            manifest.name,
            manifest.kind
        );

        let (compiled_path, batch_models, available_batches) =
            load_batch_models(model_dir, &manifest, target, pool_size)?;

        let tok_path = model_dir.join(&manifest.tokenizer_file);
        let mut tokenizer = Tokenizer::from_file(&tok_path).map_err(|err| {
            anyhow::anyhow!("failed to load tokenizer '{}': {err}", tok_path.display())
        })?;

        let sorted_buckets = manifest.sorted_buckets();
        let default_bucket = pick_default_bucket(&sorted_buckets);
        let default_model = batch_models
            .get(&(1, default_bucket))
            .or_else(|| {
                batch_models
                    .iter()
                    .find(|(&(_, s), _)| s == default_bucket)
                    .map(|(_, m)| m)
            })
            .or_else(|| batch_models.values().next())
            .context("default bucket model missing after load")?;

        let output_name = pick_embedding_output_name(default_model)?;
        let mask_mode = detect_mask_mode(&manifest, default_model);
        let pad_token_id = resolve_pad_token_id(&manifest, &tokenizer);
        tokenizer.with_padding(None);
        let _ = tokenizer.with_truncation(None);

        Ok(Self {
            manifest,
            sorted_buckets,
            available_batches,
            compiled_path,
            target,
            batch_models,
            default_bucket,
            mask_mode,
            pool_size,
            tokenizer,
            pad_token_id,
            output_name,
            kernel_dispatches: Mutex::new(BTreeMap::new()),
        })
    }

    /// Snapshot of actual executed CoreML kernel dispatches keyed by `"b{batch}_s{seq_len}"`.
    pub fn kernel_dispatch_counts(&self) -> BTreeMap<String, u64> {
        self.kernel_dispatches
            .lock()
            .map(|m| m.clone())
            .unwrap_or_default()
    }

    fn record_kernel_dispatch(&self, batch_size: usize, bucket_len: usize) {
        if let Ok(mut map) = self.kernel_dispatches.lock() {
            let key = format!("b{batch_size}_s{bucket_len}");
            *map.entry(key).or_insert(0) += 1;
        }
    }

    /// Return the parsed model manifest.
    pub fn manifest(&self) -> &ModelManifest {
        &self.manifest
    }

    /// Return the path to the compiled `.mlmodelc` directory.
    pub fn compiled_path(&self) -> &Path {
        &self.compiled_path
    }

    /// Return the active CoreML compute target.
    pub fn compute_target(&self) -> ComputeTarget {
        self.target
    }

    /// Return the sorted available batch sizes loaded for the given bucket length.
    pub fn available_batch_sizes_for_bucket(&self, bucket_len: usize) -> Vec<usize> {
        let mut sizes: Vec<usize> = self
            .batch_models
            .keys()
            .filter_map(|&(b, s)| if s == bucket_len { Some(b) } else { None })
            .collect();
        sizes.sort_unstable();
        sizes.dedup();
        sizes
    }

    /// Return all unique sorted batch sizes loaded across any bucket.
    pub fn available_batch_sizes(&self) -> &[usize] {
        &self.available_batches
    }

    /// Run `MLComputePlan` audit against the default bucket function (128 if present, else smallest bucket).
    pub fn audit(&self) -> Result<ComputePlanReport> {
        self.audit_bucket(self.default_bucket)
    }

    /// Run `MLComputePlan` audit against the specified bucket's CoreML function.
    pub fn audit_bucket(&self, bucket_len: usize) -> Result<ComputePlanReport> {
        let model = self.model_for_bucket(bucket_len)?;
        model.audit()
    }

    fn model_for_bucket(&self, bucket_len: usize) -> Result<&CoreMLModel> {
        self.batch_models
            .get(&(1, bucket_len))
            .or_else(|| {
                self.batch_models
                    .iter()
                    .find(|(&(_, s), _)| s == bucket_len)
                    .map(|(_, m)| m)
            })
            .map(Arc::as_ref)
            .with_context(|| {
                format!(
                    "no loaded CoreML model for bucket {bucket_len} (available: {:?})",
                    self.sorted_buckets
                )
            })
    }

    fn model_for_batch(&self, batch_size: usize, bucket_len: usize) -> Result<&CoreMLModel> {
        self.batch_models
            .get(&(batch_size, bucket_len))
            .map(Arc::as_ref)
            .with_context(|| {
                format!(
                    "no loaded CoreML model for batch_size={batch_size}, bucket={bucket_len} (available batches for bucket: {:?})",
                    self.available_batch_sizes_for_bucket(bucket_len)
                )
            })
    }

    /// Embed a single document or text string.
    pub fn embed_one(&self, text: &str) -> Result<EmbeddingOutput> {
        let encoding = self
            .tokenizer
            .encode(text, true)
            .map_err(|err| anyhow::anyhow!("tokenization failed: {err}"))?;

        let (input_ids, attention_mask, token_count, bucket_len) = pad_to_bucket_with_pad_id(
            encoding.get_ids(),
            encoding.get_attention_mask(),
            &self.sorted_buckets,
            self.manifest.max_length,
            self.pad_token_id,
        )?;

        let embedding = self.embed_fixed_bucket(&input_ids, &attention_mask, bucket_len)?;

        Ok(EmbeddingOutput {
            embedding,
            token_count,
            bucket_len,
        })
    }

    /// Embed a batch of texts using bucket grouping, static batch packing, and parallel dispatch
    /// across the CoreML handle pool while preserving input order.
    pub fn embed_batch(&self, texts: &[String]) -> Result<Vec<EmbeddingOutput>> {
        self.embed_batch_inner(texts, true)
    }

    /// Embed a batch of texts sequentially without spawning nested worker threads.
    ///
    /// Prefer this over [`Self::embed_batch`] when callers (such as `EmbedBatcher`) already
    /// pipeline batches across multiple worker threads to avoid thread oversubscription.
    pub fn embed_batch_serial(&self, texts: &[String]) -> Result<Vec<EmbeddingOutput>> {
        self.embed_batch_inner(texts, false)
    }

    fn embed_batch_inner(&self, texts: &[String], parallel: bool) -> Result<Vec<EmbeddingOutput>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        if texts.len() == 1 {
            return Ok(vec![self.embed_one(&texts[0])?]);
        }

        let encodings = if texts.len() >= 4 {
            let inputs: Vec<&str> = texts.iter().map(String::as_str).collect();
            self.tokenizer
                .encode_batch_fast(inputs, true)
                .map_err(|err| anyhow::anyhow!("batch tokenization failed: {err}"))?
        } else {
            let mut out = Vec::with_capacity(texts.len());
            for text in texts {
                out.push(
                    self.tokenizer
                        .encode(text.as_str(), true)
                        .map_err(|err| anyhow::anyhow!("tokenization failed: {err}"))?,
                );
            }
            out
        };

        struct TokenizedRef {
            orig_idx: usize,
            enc_idx: usize,
            token_count: usize,
        }

        let mut grouped: BTreeMap<usize, Vec<TokenizedRef>> = BTreeMap::new();
        for (orig_idx, encoding) in encodings.iter().enumerate() {
            let ids = encoding.get_ids();
            let mask = encoding.get_attention_mask();
            let base_len = ids.len().min(mask.len());
            let raw_len = mask[..base_len]
                .iter()
                .rposition(|&m| m != 0)
                .map_or(0, |i| i + 1);
            let (token_count, bucket_len) =
                select_bucket(raw_len, &self.sorted_buckets, self.manifest.max_length)?;
            grouped.entry(bucket_len).or_default().push(TokenizedRef {
                orig_idx,
                enc_idx: orig_idx,
                token_count,
            });
        }

        struct ChunkPlan<'a> {
            bucket_len: usize,
            items: &'a [TokenizedRef],
            exec_batch_size: usize,
        }

        let mut plans: Vec<ChunkPlan<'_>> = Vec::new();
        for (&bucket_len, items) in &grouped {
            let avail = self.available_batch_sizes_for_bucket(bucket_len);
            ensure!(
                !avail.is_empty(),
                "no loaded CoreML model for bucket {bucket_len}"
            );
            for (start, valid_count, exec_batch_size) in plan_batch_chunks(items.len(), &avail) {
                plans.push(ChunkPlan {
                    bucket_len,
                    items: &items[start..start + valid_count],
                    exec_batch_size,
                });
            }
        }

        let dim = self.manifest.dim;
        let run_chunk = |plan: &ChunkPlan<'_>,
                         batch_ids: &mut Vec<i32>,
                         batch_mask: &mut Vec<i32>|
         -> Result<Vec<(usize, EmbeddingOutput)>> {
            let valid_count = plan.items.len();
            let total_elems = plan
                .exec_batch_size
                .checked_mul(plan.bucket_len)
                .context("batch_size * bucket_len overflow")?;
            batch_ids.resize(total_elems, self.pad_token_id);
            batch_ids[..total_elems].fill(self.pad_token_id);
            batch_mask.resize(total_elems, 0);
            batch_mask[..total_elems].fill(0);

            for (row, item) in plan.items.iter().enumerate() {
                let enc = &encodings[item.enc_idx];
                let ids = enc.get_ids();
                let mask = enc.get_attention_mask();
                let copy_len = item.token_count.min(plan.bucket_len);
                let off = row * plan.bucket_len;
                for i in 0..copy_len {
                    batch_ids[off + i] = i32::try_from(ids[i]).context("token id overflows i32")?;
                    batch_mask[off + i] = if mask[i] != 0 { 1 } else { 0 };
                }
            }

            let flat = self.embed_fixed_batch(
                &batch_ids[..total_elems],
                &batch_mask[..total_elems],
                plan.exec_batch_size,
                plan.bucket_len,
            )?;

            let mut outputs = Vec::with_capacity(valid_count);
            for (row, item) in plan.items.iter().enumerate() {
                let emb = flat[row * dim..(row + 1) * dim].to_vec();
                outputs.push((
                    item.orig_idx,
                    EmbeddingOutput {
                        embedding: emb,
                        token_count: item.token_count,
                        bucket_len: plan.bucket_len,
                    },
                ));
            }
            Ok(outputs)
        };

        let chunk_results: Vec<Result<Vec<(usize, EmbeddingOutput)>>> = if parallel
            && plans.len() > 1
            && self.pool_size > 1
        {
            let workers = self.pool_size.min(plans.len());
            let next_idx = AtomicUsize::new(0);
            let worker_outputs = std::thread::scope(|scope| {
                let handles: Vec<_> = (0..workers)
                    .map(|_| {
                        scope.spawn(|| {
                            let mut batch_ids = Vec::new();
                            let mut batch_mask = Vec::new();
                            let mut local = Vec::new();
                            loop {
                                let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                                if idx >= plans.len() {
                                    break;
                                }
                                local.push(run_chunk(&plans[idx], &mut batch_ids, &mut batch_mask));
                            }
                            local
                        })
                    })
                    .collect();

                let mut all = Vec::with_capacity(plans.len());
                for handle in handles {
                    match handle.join() {
                        Ok(mut local) => all.append(&mut local),
                        Err(_) => {
                            all.push(Err(anyhow::anyhow!("embedding worker thread panicked")));
                        }
                    }
                }
                all
            });
            worker_outputs
        } else {
            let mut batch_ids = Vec::new();
            let mut batch_mask = Vec::new();
            plans
                .iter()
                .map(|p| run_chunk(p, &mut batch_ids, &mut batch_mask))
                .collect()
        };

        let mut ordered: Vec<Option<EmbeddingOutput>> = vec![None; texts.len()];
        for res in chunk_results {
            for (orig_idx, output) in res? {
                ordered[orig_idx] = Some(output);
            }
        }

        ordered
            .into_iter()
            .enumerate()
            .map(|(i, slot)| {
                slot.with_context(|| format!("missing embedding result for index {i}"))
            })
            .collect()
    }

    /// Embed a query string, prepending `manifest.query_prefix` if configured.
    pub fn embed_query(&self, query: &str) -> Result<EmbeddingOutput> {
        match self.manifest.query_prefix.as_deref() {
            Some(prefix) if !prefix.is_empty() => {
                let mut full = String::with_capacity(prefix.len() + query.len());
                full.push_str(prefix);
                full.push_str(query);
                self.embed_one(&full)
            }
            _ => self.embed_one(query),
        }
    }

    /// Run inference directly on pre-tokenized fixed-bucket Int32 tensors.
    ///
    /// Useful for parity checks and raw kernel benchmarking.
    pub fn embed_fixed_bucket(
        &self,
        input_ids: &[i32],
        attention_mask: &[i32],
        bucket_len: usize,
    ) -> Result<Vec<f32>> {
        self.embed_fixed_batch(input_ids, attention_mask, 1, bucket_len)
    }

    /// Run batched inference directly on pre-tokenized row-major `[batch_size, bucket_len]` tensors.
    ///
    /// Returns a flattened `Vec<f32>` of length `batch_size * manifest.dim`, pooled and
    /// L2-normalized (when `manifest.normalize` is `true`).
    pub fn embed_fixed_batch(
        &self,
        input_ids: &[i32],
        attention_mask: &[i32],
        batch_size: usize,
        bucket_len: usize,
    ) -> Result<Vec<f32>> {
        ensure!(batch_size > 0, "batch_size must be greater than 0");
        let expected = batch_size
            .checked_mul(bucket_len)
            .context("batch_size * bucket_len overflow")?;
        ensure!(
            input_ids.len() == expected && attention_mask.len() == expected,
            "input tensor lengths ({}, {}) must equal batch_size * bucket_len ({})",
            input_ids.len(),
            attention_mask.len(),
            expected
        );

        let model = self.model_for_batch(batch_size, bucket_len)?;
        self.record_kernel_dispatch(batch_size, bucket_len);
        let raw = if let Some((ref mask_name, mask_f16)) = self.mask_mode {
            model.predict_batch_mask_bias(
                DEFAULT_INPUT_IDS_NAME,
                input_ids,
                mask_name,
                attention_mask,
                mask_f16,
                batch_size,
                bucket_len,
                &self.output_name,
            )?
        } else {
            model.predict_batch_i32_pair(
                input_ids,
                attention_mask,
                batch_size,
                bucket_len,
                &self.output_name,
            )?
        };

        let dim = self.manifest.dim;
        let expected_pooled = batch_size
            .checked_mul(dim)
            .context("batch_size * dim overflow")?;
        let expected_seq = expected
            .checked_mul(dim)
            .context("batch_size * bucket_len * dim overflow")?;

        let mut out = if raw.len() == expected_pooled {
            raw
        } else if raw.len() == expected_seq {
            let mut pooled = Vec::with_capacity(expected_pooled);
            let row_stride = bucket_len * dim;
            for b in 0..batch_size {
                let row_raw = raw[b * row_stride..(b + 1) * row_stride].to_vec();
                let row_mask = &attention_mask[b * bucket_len..(b + 1) * bucket_len];
                let mut row_vec =
                    pool_output(row_raw, row_mask, bucket_len, dim, self.manifest.pooling)?;
                pooled.append(&mut row_vec);
            }
            pooled
        } else {
            bail!(
                "unexpected batched embedding output length {} (expected {} pooled or {} token-level [{}, {}, {}])",
                raw.len(),
                expected_pooled,
                expected_seq,
                batch_size,
                bucket_len,
                dim
            );
        };

        if self.manifest.normalize {
            for row in out.chunks_exact_mut(dim) {
                l2_normalize(row);
            }
        }

        Ok(out)
    }
}

/// Normalize a vector in-place to unit L2 length (no-op if norm is zero).
pub fn l2_normalize(v: &mut [f32]) {
    let sum_sq: f64 = v.iter().map(|&x| (x as f64) * (x as f64)).sum();
    let norm = sum_sq.sqrt();
    if norm > 0.0 && norm.is_finite() {
        let inv = (1.0 / norm) as f32;
        for x in v.iter_mut() {
            *x *= inv;
        }
    }
}

/// Compute cosine similarity between two equal-length slices.
///
/// Returns `0.0` if lengths differ, either slice is empty, or either has zero norm.
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = x as f64;
        let yf = y as f64;
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    let denom = (na * nb).sqrt();
    if denom > 0.0 && denom.is_finite() {
        (dot / denom) as f32
    } else {
        0.0
    }
}

pub(crate) fn select_bucket(
    token_len: usize,
    sorted_buckets: &[usize],
    max_length: usize,
) -> Result<(usize, usize)> {
    ensure!(!sorted_buckets.is_empty(), "bucket list cannot be empty");
    let max_bucket = *sorted_buckets.last().unwrap();
    let effective_max = if max_length > 0 {
        max_length.min(max_bucket)
    } else {
        max_bucket
    };
    let clamped_len = token_len.min(effective_max);
    let bucket_len = sorted_buckets
        .iter()
        .copied()
        .find(|&b| b >= clamped_len)
        .unwrap_or(max_bucket);
    Ok((clamped_len, bucket_len))
}

pub(crate) fn pad_to_bucket_with_pad_id(
    ids: &[u32],
    mask: &[u32],
    sorted_buckets: &[usize],
    max_length: usize,
    pad_token_id: i32,
) -> Result<(Vec<i32>, Vec<i32>, usize, usize)> {
    let raw_len = ids.len().min(mask.len());
    let (used_len, bucket_len) = select_bucket(raw_len, sorted_buckets, max_length)?;

    let mut input_ids = vec![pad_token_id; bucket_len];
    let mut attention_mask = vec![0i32; bucket_len];

    for i in 0..used_len {
        input_ids[i] = i32::try_from(ids[i]).context("token id overflows i32")?;
        attention_mask[i] = if mask[i] != 0 { 1 } else { 0 };
    }

    Ok((input_ids, attention_mask, used_len, bucket_len))
}

#[cfg(test)]
pub(crate) fn pad_to_bucket(
    ids: &[u32],
    mask: &[u32],
    sorted_buckets: &[usize],
    max_length: usize,
) -> Result<(Vec<i32>, Vec<i32>, usize, usize)> {
    pad_to_bucket_with_pad_id(ids, mask, sorted_buckets, max_length, 0)
}

fn pool_output(
    raw: Vec<f32>,
    attention_mask: &[i32],
    bucket_len: usize,
    dim: usize,
    pooling: PoolingMode,
) -> Result<Vec<f32>> {
    if raw.len() == dim {
        return Ok(raw);
    }

    let expected_seq = bucket_len
        .checked_mul(dim)
        .context("bucket_len * dim overflow")?;
    ensure!(
        raw.len() == expected_seq,
        "unexpected embedding output length {} (expected {} pooled or {} token-level [{}, {}])",
        raw.len(),
        dim,
        expected_seq,
        bucket_len,
        dim
    );

    match pooling {
        PoolingMode::Cls => Ok(raw[..dim].to_vec()),
        PoolingMode::Mean => {
            let mut acc = vec![0.0f64; dim];
            let mut count = 0usize;
            for (t, &m) in attention_mask.iter().take(bucket_len).enumerate() {
                if m != 0 {
                    let row = &raw[t * dim..(t + 1) * dim];
                    for (j, &v) in row.iter().enumerate() {
                        acc[j] += v as f64;
                    }
                    count += 1;
                }
            }
            if count == 0 {
                return Ok(vec![0.0f32; dim]);
            }
            let inv = 1.0 / (count as f64);
            Ok(acc.into_iter().map(|v| (v * inv) as f32).collect())
        }
        PoolingMode::Last => {
            let last_idx = attention_mask
                .iter()
                .take(bucket_len)
                .enumerate()
                .rev()
                .find_map(|(i, &m)| if m != 0 { Some(i) } else { None })
                .unwrap_or(0);
            Ok(raw[last_idx * dim..(last_idx + 1) * dim].to_vec())
        }
        PoolingMode::None => {
            bail!(
                "model returned unpooled output of length {} ([{}, {}]) but pooling mode is None",
                raw.len(),
                bucket_len,
                dim
            );
        }
    }
}

fn pick_embedding_output_name(model: &CoreMLModel) -> Result<String> {
    let names = model.output_names()?;
    for preferred in ["embedding", "embeddings", "last_hidden_state", "output"] {
        if let Some(found) = names.iter().find(|n| n.as_str() == preferred) {
            return Ok(found.clone());
        }
    }
    names
        .into_iter()
        .next()
        .context("CoreML embedding model declares no output features")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bucket_selection_and_padding() {
        let buckets = vec![64, 128, 256, 512];
        assert_eq!(select_bucket(10, &buckets, 512).unwrap(), (10, 64));
        assert_eq!(select_bucket(64, &buckets, 512).unwrap(), (64, 64));
        assert_eq!(select_bucket(65, &buckets, 512).unwrap(), (65, 128));
        assert_eq!(select_bucket(900, &buckets, 512).unwrap(), (512, 512));
        assert_eq!(select_bucket(400, &buckets, 256).unwrap(), (256, 256));

        // Short-sequence s=32 bucket routes concise queries without extra padding.
        let short_buckets = vec![32, 64, 128, 256, 512];
        assert_eq!(select_bucket(12, &short_buckets, 512).unwrap(), (12, 32));
        assert_eq!(select_bucket(32, &short_buckets, 512).unwrap(), (32, 32));
        assert_eq!(select_bucket(33, &short_buckets, 512).unwrap(), (33, 64));

        let (ids, mask, used, bucket) =
            pad_to_bucket(&[101, 200, 102], &[1, 1, 1], &buckets, 512).unwrap();
        assert_eq!(used, 3);
        assert_eq!(bucket, 64);
        assert_eq!(&ids[..5], &[101, 200, 102, 0, 0]);
        assert_eq!(&mask[..5], &[1, 1, 1, 0, 0]);

        let (xlmr_ids, xlmr_mask, xlmr_used, xlmr_bucket) =
            pad_to_bucket_with_pad_id(&[0, 2500, 2], &[1, 1, 1], &buckets, 512, 1).unwrap();
        assert_eq!(xlmr_used, 3);
        assert_eq!(xlmr_bucket, 64);
        assert_eq!(&xlmr_ids[..6], &[0, 2500, 2, 1, 1, 1]);
        assert_eq!(&xlmr_mask[..6], &[1, 1, 1, 0, 0, 0]);
        assert!(xlmr_ids[3..].iter().all(|&t| t == 1));
    }

    #[test]
    fn pooling_modes_work() {
        // [bucket=3, dim=2]
        let raw = vec![1.0, 2.0, 3.0, 6.0, 99.0, 99.0];
        let mask = vec![1, 1, 0];

        assert_eq!(
            pool_output(raw.clone(), &mask, 3, 2, PoolingMode::Cls).unwrap(),
            vec![1.0, 2.0]
        );
        assert_eq!(
            pool_output(raw.clone(), &mask, 3, 2, PoolingMode::Mean).unwrap(),
            vec![2.0, 4.0]
        );
        assert_eq!(
            pool_output(raw.clone(), &mask, 3, 2, PoolingMode::Last).unwrap(),
            vec![3.0, 6.0]
        );
        assert_eq!(
            pool_output(vec![7.0, 8.0], &mask, 3, 2, PoolingMode::None).unwrap(),
            vec![7.0, 8.0]
        );
    }

    #[test]
    fn normalize_and_cosine_similarity() {
        let mut v = vec![3.0f32, 4.0];
        l2_normalize(&mut v);
        assert!((v[0] - 0.6).abs() < 1e-6);
        assert!((v[1] - 0.8).abs() < 1e-6);
        assert!((cosine_similarity(&v, &[6.0, 8.0]) - 1.0).abs() < 1e-6);
        assert!((cosine_similarity(&[1.0, 0.0], &[0.0, 1.0])).abs() < 1e-6);
        assert_eq!(cosine_similarity(&[1.0], &[1.0, 2.0]), 0.0);
        assert_eq!(cosine_similarity(&[0.0, 0.0], &[1.0, 0.0]), 0.0);
    }

    #[test]
    fn clearing_tokenizer_padding_and_truncation_preserves_pad_id_and_full_length() {
        let mut tok = Tokenizer::new(
            tokenizers::models::wordlevel::WordLevel::builder()
                .vocab(
                    [
                        ("[UNK]".to_string(), 0),
                        ("<pad>".to_string(), 1),
                        ("hi".to_string(), 2),
                    ]
                    .into_iter()
                    .collect(),
                )
                .unk_token("[UNK]".to_string())
                .build()
                .unwrap(),
        );
        tok.with_pre_tokenizer(Some(tokenizers::pre_tokenizers::whitespace::Whitespace));
        tok.with_padding(Some(tokenizers::PaddingParams {
            strategy: tokenizers::PaddingStrategy::Fixed(128),
            pad_id: 1,
            pad_token: "<pad>".to_string(),
            ..Default::default()
        }));
        tok.with_truncation(Some(tokenizers::TruncationParams {
            max_length: 128,
            ..Default::default()
        }))
        .unwrap();

        let manifest: ModelManifest = serde_json::from_value(serde_json::json!({
            "name": "test-tok",
            "hf_id": "test/tok",
            "kind": "embedding",
            "pooling": "mean",
            "dim": 4,
            "buckets": [64, 128, 256, 512],
            "max_length": 512,
            "normalize": true,
            "model_file": "model.mlpackage",
            "tokenizer_file": "tokenizer.json"
        }))
        .unwrap();

        let pad_id = resolve_pad_token_id(&manifest, &tok);
        assert_eq!(pad_id, 1);

        tok.with_padding(None);
        let _ = tok.with_truncation(None);

        let long_text = vec!["hi"; 200].join(" ");
        let enc = tok.encode(long_text, false).unwrap();
        assert_eq!(enc.get_ids().len(), 200);
        assert!(tok.get_padding().is_none());
        assert!(tok.get_truncation().is_none());
    }

    #[test]
    fn kernel_dispatch_key_formatting_helper() {
        let mut map: BTreeMap<String, u64> = BTreeMap::new();
        for (b, s) in [(4usize, 512usize), (4, 512), (8, 256), (1, 512)] {
            *map.entry(format!("b{b}_s{s}")).or_insert(0) += 1;
        }
        assert_eq!(map.get("b4_s512").copied(), Some(2));
        assert_eq!(map.get("b8_s256").copied(), Some(1));
        assert_eq!(map.get("b1_s512").copied(), Some(1));
    }
}
