//! Real-embedding-manifold IVF-Flat benchmark (50,000 real Python source chunks).
//!
//! Reads a binary dump produced by `bench/bench_ivf_real_manifold.py`:
//!   [u32 num_vecs, u32 dim, f16 data[num_vecs * dim]]
//! Computes exact brute-force ground-truth Top-10 for 100 real held-out queries,
//! measures Recall@10 and P50/P95/P99 latency across nprobe values (K=256), and
//! verifies non-blocking live-write behavior via `IndexStore` (mutation does NOT
//! delete `.ivf`, never blocks search, skips deleted rows, and rebuilds in background).

use std::collections::HashSet;
use std::env;
use std::fs::{self, File};
use std::io::Read;
use std::path::PathBuf;
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use ane_index::chunker::CodeChunk;
use ane_index::ivf::{convert_f16_to_f32, IvfBuildConfig, MmapIvfIndex};
use ane_index::{ivf_path_for_db, IndexStore, SearchOptions};
use serde::Serialize;

#[derive(Serialize)]
struct ProbeRow {
    nprobe: usize,
    avg_ms: f64,
    p50_ms: f64,
    p95_ms: f64,
    p99_ms: f64,
    recall_at_10: f64,
}

#[derive(Serialize)]
struct LiveWriteCheck {
    db_vectors: usize,
    ivf_exists_immediately_after_delete: bool,
    search_during_stale_ms: f64,
    deleted_row_reappeared: bool,
    bg_rebuild_completed: bool,
    rebuilt_generation_matches_db: bool,
}

#[derive(Serialize)]
struct RealIvfReport {
    benchmark: String,
    source_corpus: String,
    num_vectors: usize,
    dim: usize,
    num_lists: usize,
    queries: usize,
    build_secs: f64,
    ivf_file_mb: f64,
    exact_baseline_p50_ms: f64,
    probes: Vec<ProbeRow>,
    live_write_check: LiveWriteCheck,
}

fn percentile_sorted(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((p / 100.0) * (sorted.len() - 1) as f64).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut s = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        s += x * y;
    }
    s
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 3 {
        eprintln!("Usage: bench_ivf_real <embs.bin> <out.json>");
        std::process::exit(1);
    }
    let bin_path = PathBuf::from(&args[1]);
    let out_path = PathBuf::from(&args[2]);

    let mut f = File::open(&bin_path).expect("open embeddings bin");
    let mut hdr = [0u8; 8];
    f.read_exact(&mut hdr).expect("read header");
    let num_vectors = u32::from_le_bytes(hdr[0..4].try_into().unwrap()) as usize;
    let dim = u32::from_le_bytes(hdr[4..8].try_into().unwrap()) as usize;
    let mut raw = vec![0u8; num_vectors * dim * 2];
    f.read_exact(&mut raw).expect("read f16 payload");
    let vecs_f16: Vec<u16> = raw
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| u16::from_le_bytes(*c))
        .collect();
    drop(raw);

    let num_queries = 100usize.min(num_vectors / 10).max(10);
    let indexed_n = num_vectors - num_queries;
    let num_lists = 256usize;
    let ids: Vec<i64> = (1..=indexed_n as i64).collect();
    let indexed_f16 = &vecs_f16[..indexed_n * dim];
    let query_f16 = &vecs_f16[indexed_n * dim..];

    let mut indexed_f32 = vec![0.0f32; indexed_n * dim];
    convert_f16_to_f32(indexed_f16, &mut indexed_f32);
    let mut queries_f32 = vec![0.0f32; num_queries * dim];
    convert_f16_to_f32(query_f16, &mut queries_f32);

    // Exact brute-force ground truth for all held-out queries.
    let mut exact_truth: Vec<HashSet<i64>> = Vec::with_capacity(num_queries);
    let mut exact_lats = Vec::with_capacity(num_queries);
    for q in 0..num_queries {
        let qv = &queries_f32[q * dim..(q + 1) * dim];
        let t0 = Instant::now();
        let mut scores: Vec<(i64, f32)> = (0..indexed_n)
            .map(|i| (ids[i], dot(qv, &indexed_f32[i * dim..(i + 1) * dim])))
            .collect();
        scores.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        exact_lats.push(t0.elapsed().as_secs_f64() * 1000.0);
        exact_truth.push(scores.iter().take(10).map(|&(id, _)| id).collect());
    }
    exact_lats.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let exact_p50 = percentile_sorted(&exact_lats, 50.0);
    drop(indexed_f32);

    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let tmp_dir = std::env::temp_dir().join(format!("ane_ivf_real_{}_{nanos}", std::process::id()));
    fs::create_dir_all(&tmp_dir).unwrap();
    let ivf_path = tmp_dir.join("real.ivf");

    let stats = MmapIvfIndex::build_from_f16(
        &ivf_path,
        dim,
        &ids,
        indexed_f16,
        IvfBuildConfig {
            num_lists,
            kmeans_iters: 10,
            seed: 42,
            db_generation: 1,
        },
    )
    .expect("build real IVF");
    let idx = MmapIvfIndex::open(&ivf_path).expect("open real IVF");

    let mut probes = Vec::new();
    for &nprobe in &[8usize, 16, 24, 32, 48, 64] {
        // Warmup
        let _ = idx.search(&queries_f32[..dim], 10, nprobe);
        let mut lats = Vec::with_capacity(num_queries);
        let mut hits_total = 0usize;
        for q in 0..num_queries {
            let qv = &queries_f32[q * dim..(q + 1) * dim];
            let t0 = Instant::now();
            let res = idx.search(qv, 10, nprobe);
            lats.push(t0.elapsed().as_secs_f64() * 1000.0);
            for &(id, _) in &res {
                if exact_truth[q].contains(&id) {
                    hits_total += 1;
                }
            }
        }
        lats.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let avg_ms = lats.iter().sum::<f64>() / lats.len() as f64;
        let recall = hits_total as f64 / (num_queries * 10) as f64;
        println!(
            "nprobe={nprobe:>2}: p50={:.2}ms p95={:.2}ms p99={:.2}ms Recall@10={recall:.4}",
            percentile_sorted(&lats, 50.0),
            percentile_sorted(&lats, 95.0),
            percentile_sorted(&lats, 99.0),
        );
        probes.push(ProbeRow {
            nprobe,
            avg_ms: (avg_ms * 1000.0).round() / 1000.0,
            p50_ms: (percentile_sorted(&lats, 50.0) * 1000.0).round() / 1000.0,
            p95_ms: (percentile_sorted(&lats, 95.0) * 1000.0).round() / 1000.0,
            p99_ms: (percentile_sorted(&lats, 99.0) * 1000.0).round() / 1000.0,
            recall_at_10: (recall * 10000.0).round() / 10000.0,
        });
    }

    // Live-write non-blocking check on a 2,000-row real-vector IndexStore with threshold=500.
    let live_db = tmp_dir.join("live.db");
    let live_ivf = ivf_path_for_db(&live_db);
    let live_n = 2000usize.min(indexed_n);
    std::env::set_var("ANE_SIDECAR_IVF_THRESHOLD", "500");
    let live_store = IndexStore::open(&live_db).unwrap();
    let mut live_vecs_f32 = vec![0.0f32; live_n * dim];
    convert_f16_to_f32(&indexed_f16[..live_n * dim], &mut live_vecs_f32);
    for i in 0..live_n {
        let rel = format!("chunk_{i}.py");
        let chunk = CodeChunk {
            file_path: rel.clone(),
            start_line: 1,
            end_line: 10,
            language: "python".to_string(),
            content: format!("def handler_{i}(x): return x + {i}"),
            content_hash: format!("hash_{i}"),
        };
        let emb = live_vecs_f32[i * dim..(i + 1) * dim].to_vec();
        live_store
            .upsert_file_chunks(&rel, &format!("fh_{i}"), i as i64, &[chunk], &[emb])
            .unwrap();
    }
    live_store.build_ivf_index(Some(32)).unwrap();
    let deleted_target = "chunk_0.py";
    live_store
        .upsert_file_chunks(deleted_target, "deleted", 999_999, &[], &[])
        .unwrap();
    let ivf_exists_after = live_ivf.is_file();

    let t_stale = Instant::now();
    let stale_hits = live_store
        .search_with_vector(
            "handler_0",
            &live_vecs_f32[..dim],
            &SearchOptions {
                top_k: 5,
                use_rerank: false,
            },
        )
        .unwrap();
    let search_during_stale_ms = t_stale.elapsed().as_secs_f64() * 1000.0;
    let deleted_reappeared = stale_hits.iter().any(|h| h.file_path == deleted_target);

    let expected_gen = live_store.index_generation().unwrap();
    let deadline = Instant::now() + Duration::from_secs(15);
    let mut bg_done = false;
    while Instant::now() < deadline {
        if !live_store.is_ivf_rebuilding() {
            if let Ok(rebuilt) = MmapIvfIndex::open(&live_ivf) {
                if rebuilt.db_generation() == expected_gen {
                    bg_done = true;
                    break;
                }
            }
        }
        thread::sleep(Duration::from_millis(25));
    }
    std::env::remove_var("ANE_SIDECAR_IVF_THRESHOLD");

    let report = RealIvfReport {
        benchmark: "real_code_embedding_manifold_ivf_flat".to_string(),
        source_corpus: "real unmodified Python stdlib/site-packages chunks embedded with bge-small-en-v1.5-ane4d".to_string(),
        num_vectors: indexed_n,
        dim,
        num_lists,
        queries: num_queries,
        build_secs: ((stats.elapsed_ms / 1000.0) * 100.0).round() / 100.0,
        ivf_file_mb: ((stats.file_bytes as f64 / (1024.0 * 1024.0)) * 10.0).round() / 10.0,
        exact_baseline_p50_ms: (exact_p50 * 1000.0).round() / 1000.0,
        probes,
        live_write_check: LiveWriteCheck {
            db_vectors: live_n - 1,
            ivf_exists_immediately_after_delete: ivf_exists_after,
            search_during_stale_ms: (search_during_stale_ms * 1000.0).round() / 1000.0,
            deleted_row_reappeared: deleted_reappeared,
            bg_rebuild_completed: bg_done,
            rebuilt_generation_matches_db: bg_done,
        },
    };

    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent).unwrap();
    }
    fs::write(
        &out_path,
        serde_json::to_string_pretty(&report).unwrap() + "\n",
    )
    .unwrap();
    let _ = fs::remove_dir_all(&tmp_dir);
    println!("Saved -> {}", out_path.display());
}
