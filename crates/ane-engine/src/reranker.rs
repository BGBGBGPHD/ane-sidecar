//! ANE-accelerated cross-encoder reranking inference.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use anyhow::{ensure, Context, Result};
use serde::{Deserialize, Serialize};
use tokenizers::Tokenizer;

use ane_coreml::{
    default_pool_size, ComputePlanReport, ComputeTarget, CoreMLModel, DEFAULT_INPUT_IDS_NAME,
};

use crate::embedding::pad_to_bucket_with_pad_id;
use crate::manifest::{
    detect_mask_mode, load_batch_models, pick_default_bucket, plan_batch_chunks,
    resolve_pad_token_id, ModelKind, ModelManifest,
};

/// Single scored document returned by [`AneReranker::rerank`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RerankResult {
    pub index: usize,
    pub score: f32,
    pub raw_logit: f32,
}

/// Cross-encoder reranker executed via CoreML (targeting ANE by default).
pub struct AneReranker {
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
}

impl AneReranker {
    /// Load a reranker model and its tokenizer from `model_dir` using the default pool size
    /// (`ANE_SIDECAR_CONCURRENCY`, clamped `1..=8`, default `2`).
    pub fn load(model_dir: &Path, target: ComputeTarget) -> Result<Self> {
        Self::load_with_pool(model_dir, target, default_pool_size())
    }

    /// Load a reranker model and its tokenizer from `model_dir` with an explicit handle pool size.
    pub fn load_with_pool(
        model_dir: &Path,
        target: ComputeTarget,
        pool_size: usize,
    ) -> Result<Self> {
        let pool_size = pool_size.max(1);
        let manifest = ModelManifest::load_from_dir(model_dir)?;
        ensure!(
            manifest.kind == ModelKind::Reranker,
            "model '{}' has kind {:?}, expected Reranker",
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

        let output_name = pick_reranker_output_name(default_model)?;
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
        })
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

    /// Run inference directly on pre-tokenized fixed-bucket Int32 tensors.
    ///
    /// Returns `(sigmoid_score, raw_logit)`.
    pub fn score_fixed_bucket(
        &self,
        input_ids: &[i32],
        attention_mask: &[i32],
        bucket_len: usize,
    ) -> Result<(f32, f32)> {
        let logits = self.score_fixed_batch(input_ids, attention_mask, 1, bucket_len)?;
        let raw_logit = *logits
            .first()
            .context("reranker model returned empty output tensor")?;
        Ok((sigmoid(raw_logit), raw_logit))
    }

    /// Run batched inference directly on pre-tokenized row-major `[batch_size, bucket_len]` tensors.
    ///
    /// Returns raw logits of length `batch_size`.
    pub fn score_fixed_batch(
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
        let mut raw = if let Some((ref mask_name, mask_f16)) = self.mask_mode {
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

        ensure!(
            raw.len() >= batch_size,
            "reranker model returned {} logits, expected at least batch_size {}",
            raw.len(),
            batch_size
        );
        raw.truncate(batch_size);
        Ok(raw)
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

    /// Score a `(query, doc)` pair.
    ///
    /// Returns `(sigmoid_score, raw_logit, token_count)`.
    pub fn score_pair(&self, query: &str, doc: &str) -> Result<(f32, f32, usize)> {
        let encoding = self
            .tokenizer
            .encode((query, doc), true)
            .map_err(|err| anyhow::anyhow!("pair tokenization failed: {err}"))?;

        let (input_ids, attention_mask, token_count, bucket_len) = pad_to_bucket_with_pad_id(
            encoding.get_ids(),
            encoding.get_attention_mask(),
            &self.sorted_buckets,
            self.manifest.max_length,
            self.pad_token_id,
        )?;

        let (score, raw_logit) =
            self.score_fixed_bucket(&input_ids, &attention_mask, bucket_len)?;

        Ok((score, raw_logit, token_count))
    }

    /// Rerank `documents` against `query`, using bucket grouping, static batch packing,
    /// and parallel dispatch across the CoreML handle pool. Returns results sorted descending
    /// by score along with the total number of tokens processed across all pairs.
    pub fn rerank(
        &self,
        query: &str,
        documents: &[String],
        top_n: Option<usize>,
    ) -> Result<(Vec<RerankResult>, usize)> {
        if documents.is_empty() {
            return Ok((Vec::new(), 0));
        }

        let encodings = if documents.len() >= 4 {
            let pairs: Vec<(&str, &str)> = documents.iter().map(|d| (query, d.as_str())).collect();
            self.tokenizer
                .encode_batch_fast(pairs, true)
                .map_err(|err| anyhow::anyhow!("batch pair tokenization failed: {err}"))?
        } else {
            let mut out = Vec::with_capacity(documents.len());
            for doc in documents {
                out.push(
                    self.tokenizer
                        .encode((query, doc.as_str()), true)
                        .map_err(|err| anyhow::anyhow!("pair tokenization failed: {err}"))?,
                );
            }
            out
        };

        struct TokenizedPairRef {
            orig_idx: usize,
            enc_idx: usize,
            token_count: usize,
        }

        let mut grouped: BTreeMap<usize, Vec<TokenizedPairRef>> = BTreeMap::new();
        let mut total_tokens = 0usize;

        for (orig_idx, encoding) in encodings.iter().enumerate() {
            let ids = encoding.get_ids();
            let mask = encoding.get_attention_mask();
            let base_len = ids.len().min(mask.len());
            let raw_len = mask[..base_len]
                .iter()
                .rposition(|&m| m != 0)
                .map_or(0, |i| i + 1);
            let (token_count, bucket_len) = crate::embedding::select_bucket(
                raw_len,
                &self.sorted_buckets,
                self.manifest.max_length,
            )?;
            total_tokens += token_count;
            grouped
                .entry(bucket_len)
                .or_default()
                .push(TokenizedPairRef {
                    orig_idx,
                    enc_idx: orig_idx,
                    token_count,
                });
        }

        struct ChunkPlan<'a> {
            bucket_len: usize,
            items: &'a [TokenizedPairRef],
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

        let run_chunk = |plan: &ChunkPlan<'_>,
                         batch_ids: &mut Vec<i32>,
                         batch_mask: &mut Vec<i32>|
         -> Result<Vec<RerankResult>> {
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

            let logits = self.score_fixed_batch(
                &batch_ids[..total_elems],
                &batch_mask[..total_elems],
                plan.exec_batch_size,
                plan.bucket_len,
            )?;

            let mut out = Vec::with_capacity(valid_count);
            for (row, item) in plan.items.iter().enumerate() {
                let raw_logit = logits[row];
                out.push(RerankResult {
                    index: item.orig_idx,
                    score: sigmoid(raw_logit),
                    raw_logit,
                });
            }
            Ok(out)
        };

        let chunk_results: Vec<Result<Vec<RerankResult>>> = if plans.len() > 1 && self.pool_size > 1
        {
            let workers = self.pool_size.min(plans.len());
            let next_idx = AtomicUsize::new(0);
            std::thread::scope(|scope| {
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
                            all.push(Err(anyhow::anyhow!("reranker worker thread panicked")));
                        }
                    }
                }
                all
            })
        } else {
            let mut batch_ids = Vec::new();
            let mut batch_mask = Vec::new();
            plans
                .iter()
                .map(|p| run_chunk(p, &mut batch_ids, &mut batch_mask))
                .collect()
        };

        let mut results = Vec::with_capacity(documents.len());
        for res in chunk_results {
            results.extend(res?);
        }

        results.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.index.cmp(&b.index))
        });

        if let Some(n) = top_n {
            results.truncate(n);
        }

        Ok((results, total_tokens))
    }
}

fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let ex = x.exp();
        ex / (1.0 + ex)
    }
}

fn pick_reranker_output_name(model: &CoreMLModel) -> Result<String> {
    let names = model.output_names()?;
    for preferred in ["logits", "logit", "score", "scores", "output"] {
        if let Some(found) = names.iter().find(|n| n.as_str() == preferred) {
            return Ok(found.clone());
        }
    }
    names
        .into_iter()
        .next()
        .context("CoreML reranker model declares no output features")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sigmoid_numerical_stability() {
        assert!((sigmoid(0.0) - 0.5).abs() < 1e-6);
        assert!(sigmoid(100.0) == 1.0);
        assert!(sigmoid(-100.0) < 1e-30 && sigmoid(-100.0).is_finite());
        assert!((sigmoid(2.0) + sigmoid(-2.0) - 1.0).abs() < 1e-6);
    }
}
