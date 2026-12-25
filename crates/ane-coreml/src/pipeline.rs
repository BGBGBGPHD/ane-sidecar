//! Sequential multi-stage CoreML pipeline for bisected transformer graphs.
//!
//! Runs stage `0` -> passes the output `MLMultiArray` directly to stage `1` -> ... -> returns
//! the final stage's output as a contiguous `Vec<f32>`, avoiding host round-trips between stages.

use std::path::PathBuf;

use anyhow::{ensure, Context, Result};
use objc2::rc::{autoreleasepool, Retained};
use objc2_core_ml::MLMultiArray;

use crate::{
    tensor, ComputePlanReport, ComputeTarget, CoreMLModel, DEFAULT_ATTENTION_MASK_NAME,
    DEFAULT_INPUT_IDS_NAME,
};

/// Multi-stage CoreML model pipeline loaded from sequential `.mlpackage` or `.mlmodelc` artifacts.
pub struct CoreMLPipeline {
    stages: Vec<CoreMLModel>,
    io_names: Vec<(String, String)>,
}

impl CoreMLPipeline {
    /// Load `stage_paths` sequentially for `target` and resolve inter-stage feature names.
    pub fn load(stage_paths: &[PathBuf], target: ComputeTarget) -> Result<Self> {
        ensure!(
            !stage_paths.is_empty(),
            "CoreMLPipeline requires at least one stage path"
        );

        let mut stages = Vec::with_capacity(stage_paths.len());
        for (idx, path) in stage_paths.iter().enumerate() {
            let model = CoreMLModel::load(path, target).with_context(|| {
                format!(
                    "failed to load pipeline stage {idx} from '{}'",
                    path.display()
                )
            })?;
            stages.push(model);
        }

        let mut io_names = Vec::with_capacity(stages.len());
        let mut prev_output: Option<String> = None;

        for (idx, stage) in stages.iter().enumerate() {
            let inputs = stage.input_names().with_context(|| {
                format!("failed to inspect input names for pipeline stage {idx}")
            })?;
            let outputs = stage.output_names().with_context(|| {
                format!("failed to inspect output names for pipeline stage {idx}")
            })?;

            let in_name = if idx == 0 {
                pick_preferred(
                    &inputs,
                    &[DEFAULT_INPUT_IDS_NAME, "hidden_states", "input", "x"],
                )
            } else {
                let mut candidates: Vec<&str> = Vec::with_capacity(5);
                if let Some(ref prev) = prev_output {
                    candidates.push(prev.as_str());
                }
                candidates.extend_from_slice(&["hidden_states", "stage_in", "input", "x"]);
                pick_preferred(&inputs, &candidates)
            }
            .with_context(|| format!("pipeline stage {idx} declares no input features"))?;

            let out_name = pick_preferred(
                &outputs,
                &[
                    "hidden_states",
                    "stage_out",
                    "embedding",
                    "embeddings",
                    "last_hidden_state",
                    "output",
                ],
            )
            .with_context(|| format!("pipeline stage {idx} declares no output features"))?;

            prev_output = Some(out_name.clone());
            io_names.push((in_name, out_name));
        }

        Ok(Self { stages, io_names })
    }

    /// Number of sequential stages in this pipeline.
    pub fn stage_count(&self) -> usize {
        self.stages.len()
    }

    /// Run `MLComputePlan` audit on every stage in order.
    pub fn audit_all(&self) -> Result<Vec<ComputePlanReport>> {
        self.stages
            .iter()
            .enumerate()
            .map(|(idx, stage)| {
                stage
                    .audit()
                    .with_context(|| format!("MLComputePlan audit failed for pipeline stage {idx}"))
            })
            .collect()
    }

    /// Run sequential inference for an `(input_ids, attention_mask)` pair of Int32 tensors
    /// of shape `[1, seq_len]`, passing each stage's output `MLMultiArray` directly to the next
    /// stage, and extracting `output_name` from the final stage as `Vec<f32>`.
    pub fn predict_i32_pair(
        &self,
        input_ids: &[i32],
        attention_mask: &[i32],
        seq_len: usize,
        output_name: &str,
    ) -> Result<Vec<f32>> {
        autoreleasepool(|_| {
            let ids_arr = tensor::make_i32_input_array(input_ids, seq_len)?;
            let mask_arr = tensor::make_i32_input_array(attention_mask, seq_len)?;
            let last_idx = self.stages.len() - 1;

            let mut current_arr: Option<Retained<MLMultiArray>> = None;

            for (idx, (stage, (in_name, stage_out_name))) in
                self.stages.iter().zip(self.io_names.iter()).enumerate()
            {
                let target_out = if idx == last_idx && !output_name.is_empty() {
                    output_name
                } else {
                    stage_out_name.as_str()
                };

                let out_arr = if idx == 0 {
                    let stage_inputs = stage.input_names()?;
                    if stage_inputs
                        .iter()
                        .any(|n| n == DEFAULT_ATTENTION_MASK_NAME)
                    {
                        stage.predict_arrays_raw(
                            &[
                                (in_name.as_str(), &ids_arr),
                                (DEFAULT_ATTENTION_MASK_NAME, &mask_arr),
                            ],
                            target_out,
                        )?
                    } else if stage_inputs.iter().any(|n| n == "mask_bias") {
                        let bias_arr =
                            tensor::make_mask_bias_4d_array(attention_mask, 1, seq_len, true)?;
                        stage.predict_arrays_raw(
                            &[(in_name.as_str(), &ids_arr), ("mask_bias", &bias_arr)],
                            target_out,
                        )?
                    } else {
                        stage.predict_arrays_raw(&[(in_name.as_str(), &ids_arr)], target_out)?
                    }
                } else {
                    let prev_arr = current_arr
                        .as_deref()
                        .context("missing intermediate MLMultiArray between pipeline stages")?;
                    let stage_inputs = stage.input_names()?;
                    if stage_inputs
                        .iter()
                        .any(|n| n == DEFAULT_ATTENTION_MASK_NAME)
                    {
                        stage.predict_arrays_raw(
                            &[
                                (in_name.as_str(), prev_arr),
                                (DEFAULT_ATTENTION_MASK_NAME, &mask_arr),
                            ],
                            target_out,
                        )?
                    } else if stage_inputs.iter().any(|n| n == "mask_bias") {
                        let bias_arr =
                            tensor::make_mask_bias_4d_array(attention_mask, 1, seq_len, true)?;
                        stage.predict_arrays_raw(
                            &[(in_name.as_str(), prev_arr), ("mask_bias", &bias_arr)],
                            target_out,
                        )?
                    } else {
                        stage.predict_arrays_raw(&[(in_name.as_str(), prev_arr)], target_out)?
                    }
                };

                current_arr = Some(out_arr);
            }

            let final_arr = current_arr.context("pipeline produced no output tensor")?;
            tensor::extract_f32_vec(&final_arr)
        })
    }
}

fn pick_preferred(names: &[String], preferred: &[&str]) -> Option<String> {
    for &cand in preferred {
        if let Some(found) = names.iter().find(|n| n.as_str() == cand) {
            return Some(found.clone());
        }
    }
    names.first().cloned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn load_rejects_empty_stage_paths() {
        let err = CoreMLPipeline::load(&[], ComputeTarget::CpuAndNeuralEngine);
        assert!(err.is_err());
    }

    #[test]
    fn pick_preferred_selects_expected_names() {
        let names = vec!["alpha".to_string(), "hidden_states".to_string()];
        assert_eq!(
            pick_preferred(&names, &["stage_out", "hidden_states"]),
            Some("hidden_states".to_string())
        );
        assert_eq!(
            pick_preferred(&names, &["missing"]),
            Some("alpha".to_string())
        );
        assert_eq!(pick_preferred(&[], &["alpha"]), None);
    }
}
