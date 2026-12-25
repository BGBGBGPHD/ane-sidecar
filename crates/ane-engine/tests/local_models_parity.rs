use std::fs;
use std::path::PathBuf;

use ane_engine::{
    cosine_similarity, list_local_models, resolve_model_dir, AneEmbedder, AneReranker,
    ComputeTarget,
};
use serde_json::Value;

fn model_dir_if_present(name: &str) -> Option<PathBuf> {
    let dir = resolve_model_dir(name).ok()?;
    if dir.join("ref_check.json").is_file() {
        Some(dir)
    } else {
        None
    }
}

#[test]
fn bge_small_multifunction_parity_and_audit() {
    let Some(dir) = model_dir_if_present("bge-small-en-v1.5") else {
        eprintln!("skipping: bge-small-en-v1.5 not installed locally");
        return;
    };

    let models = list_local_models().expect("list local models");
    assert!(models.iter().any(|(_, m)| m.name == "bge-small-en-v1.5"));

    let embedder =
        AneEmbedder::load(&dir, ComputeTarget::CpuAndNeuralEngine).expect("load bge-small-en-v1.5");
    assert_eq!(
        embedder.manifest().shape_mode.as_deref(),
        Some("multifunction")
    );

    let report = embedder
        .audit()
        .expect("audit bge-small-en-v1.5 default bucket");
    eprintln!(
        "bge-small-en-v1.5 audit (bucket 128): {}",
        report.preferred_device_summary
    );
    assert!(
        report.ane_op_pct > 90.0,
        "expected ANE op % > 90, got {:.2}% ({})",
        report.ane_op_pct,
        report.preferred_device_summary
    );
    assert_eq!(
        report.gpu_ops, 0,
        "expected 0 GPU ops, got {}",
        report.gpu_ops
    );

    let ref_data: Value =
        serde_json::from_str(&fs::read_to_string(dir.join("ref_check.json")).unwrap()).unwrap();
    let samples = ref_data["samples"].as_array().expect("samples array");
    assert!(!samples.is_empty());

    for (i, sample) in samples.iter().enumerate() {
        let bucket = sample["bucket"].as_u64().unwrap() as usize;
        let ids: Vec<i32> = sample["input_ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_i64().unwrap() as i32)
            .collect();
        let mask: Vec<i32> = sample["attention_mask"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_i64().unwrap() as i32)
            .collect();
        let expected: Vec<f32> = sample["pytorch_fp32_output"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap() as f32)
            .collect();

        let got = embedder
            .embed_fixed_bucket(&ids, &mask, bucket)
            .expect("embed_fixed_bucket");
        let sim = cosine_similarity(&got, &expected);
        eprintln!("bge sample {i} fixed bucket {bucket}: cosine_sim={sim:.6}");
        assert!(sim >= 0.999, "sample {i} cosine_sim={sim:.6} < 0.999");

        let text = sample["text"].as_str().unwrap();
        let live = embedder.embed_one(text).expect("embed_one");
        let live_sim = cosine_similarity(&live.embedding, &expected);
        eprintln!(
            "bge sample {i} live embed_one (tokens={}, bucket={}): cosine_sim={live_sim:.6}",
            live.token_count, live.bucket_len
        );
        assert!(
            live_sim >= 0.999,
            "sample {i} live cosine_sim={live_sim:.6} < 0.999"
        );
    }

    // Exercise every bucket function to verify dispatch works across all 4 shapes.
    for &b in &[64usize, 128, 256, 512] {
        let mut ids = vec![0i32; b];
        let mut mask = vec![0i32; b];
        ids[0] = 101;
        ids[1] = 2054;
        ids[2] = 102;
        mask[0] = 1;
        mask[1] = 1;
        mask[2] = 1;
        let vec = embedder
            .embed_fixed_bucket(&ids, &mask, b)
            .unwrap_or_else(|e| panic!("bucket {b} failed: {e}"));
        assert_eq!(vec.len(), embedder.manifest().dim);
    }
}

#[test]
fn ms_marco_multifunction_parity_and_audit() {
    let Some(dir) = model_dir_if_present("ms-marco-minilm-l6") else {
        eprintln!("skipping: ms-marco-minilm-l6 not installed locally");
        return;
    };

    let reranker = AneReranker::load(&dir, ComputeTarget::CpuAndNeuralEngine)
        .expect("load ms-marco-minilm-l6");
    assert_eq!(
        reranker.manifest().shape_mode.as_deref(),
        Some("multifunction")
    );

    let report = reranker
        .audit()
        .expect("audit ms-marco-minilm-l6 default bucket");
    eprintln!(
        "ms-marco-minilm-l6 audit (bucket 128): {}",
        report.preferred_device_summary
    );
    assert!(
        report.ane_op_pct > 90.0,
        "expected ANE op % > 90, got {:.2}% ({})",
        report.ane_op_pct,
        report.preferred_device_summary
    );
    assert_eq!(
        report.gpu_ops, 0,
        "expected 0 GPU ops, got {}",
        report.gpu_ops
    );

    let ref_data: Value =
        serde_json::from_str(&fs::read_to_string(dir.join("ref_check.json")).unwrap()).unwrap();
    let samples = ref_data["samples"].as_array().expect("samples array");
    assert!(!samples.is_empty());

    for (i, sample) in samples.iter().enumerate() {
        let bucket = sample["bucket"].as_u64().unwrap() as usize;
        let ids: Vec<i32> = sample["input_ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_i64().unwrap() as i32)
            .collect();
        let mask: Vec<i32> = sample["attention_mask"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_i64().unwrap() as i32)
            .collect();
        let expected_logit = sample["pytorch_fp32_output"]
            .as_array()
            .and_then(|a| a.first())
            .and_then(Value::as_f64)
            .or_else(|| sample["pytorch_fp32_output"].as_f64())
            .unwrap() as f32;

        let (_score, raw_logit) = reranker
            .score_fixed_bucket(&ids, &mask, bucket)
            .expect("score_fixed_bucket");
        let diff = (raw_logit - expected_logit).abs();
        eprintln!(
            "ms-marco sample {i} fixed bucket {bucket}: got={raw_logit:.6} ref={expected_logit:.6} diff={diff:.6}"
        );
        assert!(diff < 0.05, "sample {i} logit diff {diff:.6} >= 0.05");

        let query = sample["query"].as_str().unwrap();
        let doc = sample["document"].as_str().unwrap();
        let (live_score, live_logit, tok_count) =
            reranker.score_pair(query, doc).expect("score_pair");
        let live_diff = (live_logit - expected_logit).abs();
        eprintln!(
            "ms-marco sample {i} live score_pair (tokens={tok_count}): score={live_score:.6} logit={live_logit:.6} diff={live_diff:.6}"
        );
        assert!(
            live_diff < 0.05,
            "sample {i} live logit diff {live_diff:.6} >= 0.05"
        );
    }

    // Exercise every bucket function to verify dispatch works across all 4 shapes.
    for &b in &[64usize, 128, 256, 512] {
        let mut ids = vec![0i32; b];
        let mut mask = vec![0i32; b];
        ids[0] = 101;
        ids[1] = 2054;
        ids[2] = 102;
        mask[0] = 1;
        mask[1] = 1;
        mask[2] = 1;
        let (score, logit) = reranker
            .score_fixed_bucket(&ids, &mask, b)
            .unwrap_or_else(|e| panic!("bucket {b} failed: {e}"));
        assert!(score.is_finite() && logit.is_finite());
    }
}

#[test]
fn paraphrase_multilingual_4d_parity_and_audit() {
    let Some(dir) = model_dir_if_present("paraphrase-multilingual-minilm-ane4d") else {
        eprintln!("skipping: paraphrase-multilingual-minilm-ane4d not installed locally");
        return;
    };

    let embedder = AneEmbedder::load(&dir, ComputeTarget::CpuAndNeuralEngine)
        .expect("load paraphrase-multilingual-minilm-ane4d");
    assert_eq!(
        embedder.manifest().shape_mode.as_deref(),
        Some("multifunction")
    );

    let report = embedder
        .audit()
        .expect("audit paraphrase-multilingual-minilm-ane4d default bucket");
    eprintln!(
        "paraphrase-multilingual-minilm-ane4d audit (bucket 128): {}",
        report.preferred_device_summary
    );
    assert!(
        report.ane_op_pct > 90.0,
        "expected ANE op % > 90, got {:.2}% ({})",
        report.ane_op_pct,
        report.preferred_device_summary
    );
    assert_eq!(
        report.gpu_ops, 0,
        "expected 0 GPU ops, got {}",
        report.gpu_ops
    );

    let ref_data: Value =
        serde_json::from_str(&fs::read_to_string(dir.join("ref_check.json")).unwrap()).unwrap();
    let samples = ref_data["samples"].as_array().expect("samples array");
    assert!(!samples.is_empty());

    for (i, sample) in samples.iter().enumerate() {
        let bucket = sample["bucket"].as_u64().unwrap() as usize;
        let ids: Vec<i32> = sample["input_ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_i64().unwrap() as i32)
            .collect();
        let mask: Vec<i32> = sample["attention_mask"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_i64().unwrap() as i32)
            .collect();
        let expected: Vec<f32> = sample["pytorch_fp32_output"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap() as f32)
            .collect();

        let got = embedder
            .embed_fixed_bucket(&ids, &mask, bucket)
            .expect("embed_fixed_bucket");
        let sim = cosine_similarity(&got, &expected);
        eprintln!("multilingual-4d sample {i} fixed bucket {bucket}: cosine_sim={sim:.6}");
        assert!(sim >= 0.999, "sample {i} cosine_sim={sim:.6} < 0.999");

        let text = sample["text"].as_str().unwrap();
        let live = embedder.embed_one(text).expect("embed_one");
        let live_sim = cosine_similarity(&live.embedding, &expected);
        eprintln!(
            "multilingual-4d sample {i} live embed_one (tokens={}, bucket={}): cosine_sim={live_sim:.6}",
            live.token_count, live.bucket_len
        );
        assert!(
            live_sim >= 0.999,
            "sample {i} live cosine_sim={live_sim:.6} < 0.999"
        );
    }

    for &b in &[64usize, 128, 256, 512] {
        let mut ids = vec![0i32; b];
        let mut mask = vec![0i32; b];
        ids[0] = 101;
        ids[1] = 2054;
        ids[2] = 102;
        mask[0] = 1;
        mask[1] = 1;
        mask[2] = 1;
        let vec = embedder
            .embed_fixed_bucket(&ids, &mask, b)
            .unwrap_or_else(|e| panic!("bucket {b} failed: {e}"));
        assert_eq!(vec.len(), embedder.manifest().dim);
    }
}

#[test]
fn bge_reranker_base_4d_parity_and_audit() {
    let Some(dir) = model_dir_if_present("bge-reranker-base-ane4d") else {
        eprintln!("skipping: bge-reranker-base-ane4d not installed locally");
        return;
    };

    let reranker = AneReranker::load(&dir, ComputeTarget::CpuAndNeuralEngine)
        .expect("load bge-reranker-base-ane4d");
    assert_eq!(
        reranker.manifest().shape_mode.as_deref(),
        Some("multifunction")
    );
    assert_eq!(reranker.manifest().pad_token_id, Some(1));

    let report = reranker
        .audit()
        .expect("audit bge-reranker-base-ane4d default bucket");
    eprintln!(
        "bge-reranker-base-ane4d audit (bucket 128): {}",
        report.preferred_device_summary
    );
    assert!(
        report.ane_op_pct > 90.0,
        "expected ANE op % > 90, got {:.2}% ({})",
        report.ane_op_pct,
        report.preferred_device_summary
    );
    assert_eq!(
        report.gpu_ops, 0,
        "expected 0 GPU ops, got {}",
        report.gpu_ops
    );

    let ref_data: Value =
        serde_json::from_str(&fs::read_to_string(dir.join("ref_check.json")).unwrap()).unwrap();
    let samples = ref_data["samples"].as_array().expect("samples array");
    assert!(!samples.is_empty());

    for (i, sample) in samples.iter().enumerate() {
        let bucket = sample["bucket"].as_u64().unwrap() as usize;
        let ids: Vec<i32> = sample["input_ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_i64().unwrap() as i32)
            .collect();
        let mask: Vec<i32> = sample["attention_mask"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_i64().unwrap() as i32)
            .collect();
        let expected_logit = sample["pytorch_fp32_output"]
            .as_array()
            .and_then(|a| a.first())
            .and_then(Value::as_f64)
            .or_else(|| sample["pytorch_fp32_output"].as_f64())
            .unwrap() as f32;

        let (_score, raw_logit) = reranker
            .score_fixed_bucket(&ids, &mask, bucket)
            .expect("score_fixed_bucket");
        let diff = (raw_logit - expected_logit).abs();
        eprintln!(
            "bge-reranker-base-4d sample {i} fixed bucket {bucket}: got={raw_logit:.6} ref={expected_logit:.6} diff={diff:.6}"
        );
        assert!(diff < 0.05, "sample {i} logit diff {diff:.6} >= 0.05");

        let query = sample["query"].as_str().unwrap();
        let doc = sample["document"].as_str().unwrap();
        let (live_score, live_logit, tok_count) =
            reranker.score_pair(query, doc).expect("score_pair");
        let live_diff = (live_logit - expected_logit).abs();
        eprintln!(
            "bge-reranker-base-4d sample {i} live score_pair (tokens={tok_count}): score={live_score:.6} logit={live_logit:.6} diff={live_diff:.6}"
        );
        assert!(
            live_diff < 0.05,
            "sample {i} live logit diff {live_diff:.6} >= 0.05"
        );
    }

    // Verify real Chinese relevance ranking.
    let (rel_score, rel_logit, _) = reranker
        .score_pair(
            "引用验证器是怎么工作的",
            "引用验证器会逐条核对模型回答中的 citationId 是否真实存在于检索结果里，并拦截无效引用。",
        )
        .expect("chinese relevant pair");
    let (irrel_score, irrel_logit, _) = reranker
        .score_pair(
            "引用验证器是怎么工作的",
            "今天的晚餐是番茄炒蛋和米饭，非常美味。",
        )
        .expect("chinese irrelevant pair");
    eprintln!(
        "bge-reranker-base-4d ZH rank check: rel={rel_score:.4} (logit={rel_logit:.3}) vs irrel={irrel_score:.4} (logit={irrel_logit:.3})"
    );
    assert!(
        rel_score > irrel_score + 0.5,
        "expected Chinese relevant score ({rel_score}) >> irrelevant ({irrel_score})"
    );

    // Exercise every bucket function with XLM-RoBERTa pad_token_id=1.
    for &b in &[64usize, 128, 256, 512] {
        let mut ids = vec![1i32; b];
        let mut mask = vec![0i32; b];
        ids[0] = 0;
        ids[1] = 2500;
        ids[2] = 2;
        mask[0] = 1;
        mask[1] = 1;
        mask[2] = 1;
        let (score, logit) = reranker
            .score_fixed_bucket(&ids, &mask, b)
            .unwrap_or_else(|e| panic!("bucket {b} failed: {e}"));
        assert!(score.is_finite() && logit.is_finite());
    }
}
