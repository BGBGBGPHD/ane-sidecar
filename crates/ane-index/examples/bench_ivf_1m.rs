//! 1,000,000-chunk `IVF-Flat + mmap` benchmark on Apple Silicon (`P99 < 10 ms`, `Recall@10 >= 0.95`).
//!
//! Uses 1,000,000 clustered 384-d unit vectors (512 semantic topic clusters + Gaussian-like spread
//! producing realistic nearest-neighbor cosine structure). Cleans up the temporary ~732 MB `.ivf`
//! file before exiting.
//!
//! Usage:
//!   cargo run --release --offline -p ane-index --example bench_ivf_1m -- --out bench/results/ivf_1m_m4.json

use std::collections::HashSet;
use std::env;
use std::fs;
use std::path::Path;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use ane_index::ivf::{
    convert_f16_to_f32, generate_clustered_f16_vectors, IvfBuildConfig, MmapIvfIndex,
};
use serde::Serialize;

const NUM_VECTORS: usize = 1_000_000;
const DIM: usize = 384;
const NUM_TOPICS: usize = 512;
const SPREAD: f32 = 0.06;
const NUM_LISTS: usize = 1024;
const NUM_QUERIES: usize = 50;
const TOP_K: usize = 10;
const NPROBES: [usize; 4] = [16, 24, 32, 48];

#[cfg(target_os = "macos")]
#[link(name = "Accelerate", kind = "framework")]
extern "C" {
    fn cblas_sgemv(
        order: i32,
        trans: i32,
        m: i32,
        n: i32,
        alpha: f32,
        a: *const f32,
        lda: i32,
        x: *const f32,
        inc_x: i32,
        beta: f32,
        y: *mut f32,
        inc_y: i32,
    );
}

#[derive(Debug, Serialize)]
struct ProbeRow {
    nprobe: usize,
    avg_ms: f64,
    p50_ms: f64,
    p95_ms: f64,
    p99_ms: f64,
    recall_at_10: f64,
    meets_gate: bool,
}

#[derive(Debug, Serialize)]
struct Ivf1mReport {
    benchmark: &'static str,
    distribution: &'static str,
    num_vectors: usize,
    dim: usize,
    num_topics: usize,
    spread: f32,
    num_lists: usize,
    queries: usize,
    build_ms: f64,
    file_size_mb: f64,
    exact_baseline_p50_ms: f64,
    results: Vec<ProbeRow>,
    gate_passed: bool,
    timestamp_unix: u64,
}

fn l2_norm(v: &mut [f32]) {
    let s: f32 = v.iter().map(|x| x * x).sum();
    let n = s.sqrt();
    if n > 1e-12 {
        for x in v.iter_mut() {
            *x /= n;
        }
    }
}

fn score_exact_block(
    vecs_f16: &[u16],
    dim: usize,
    query: &[f32],
    ids: &[i64],
    top_k: usize,
) -> (Vec<i64>, f64) {
    let t0 = Instant::now();
    let block = 16_384usize;
    let mut f32_buf = vec![0.0f32; block * dim];
    let mut scores = vec![0.0f32; block];
    let mut top: Vec<(i64, f32)> = Vec::with_capacity(top_k + 1);

    let mut base = 0usize;
    while base < ids.len() {
        let rows = (ids.len() - base).min(block);
        let elems = rows * dim;
        convert_f16_to_f32(
            &vecs_f16[base * dim..base * dim + elems],
            &mut f32_buf[..elems],
        );
        #[cfg(target_os = "macos")]
        unsafe {
            cblas_sgemv(
                101,
                111,
                rows as i32,
                dim as i32,
                1.0,
                f32_buf.as_ptr(),
                dim as i32,
                query.as_ptr(),
                1,
                0.0,
                scores.as_mut_ptr(),
                1,
            );
        }
        #[cfg(not(target_os = "macos"))]
        for r in 0..rows {
            let row = &f32_buf[r * dim..(r + 1) * dim];
            scores[r] = row.iter().zip(query.iter()).map(|(a, b)| a * b).sum();
        }
        for r in 0..rows {
            let cand = (ids[base + r], scores[r]);
            if top.len() < top_k || cand.1 > top[top.len() - 1].1 {
                top.push(cand);
                top.sort_by(|a, b| {
                    b.1.partial_cmp(&a.1)
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then_with(|| a.0.cmp(&b.0))
                });
                if top.len() > top_k {
                    top.truncate(top_k);
                }
            }
        }
        base += rows;
    }
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    (top.into_iter().map(|(id, _)| id).collect(), elapsed_ms)
}

fn parse_out_path() -> Option<String> {
    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        if arg == "--out" {
            return args.next();
        }
        if let Some(val) = arg.strip_prefix("--out=") {
            return Some(val.to_string());
        }
    }
    None
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    let idx = (((sorted.len() - 1) as f64) * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn main() {
    let out_path = parse_out_path();
    let ivf_path = env::temp_dir().join(format!("ane_bench_ivf_1m_{}.ivf", std::process::id()));
    let _ = fs::remove_file(&ivf_path);

    println!(
        "=== 1,000,000 x 384-d IVF-Flat + mmap Benchmark (512 topic clusters, K={NUM_LISTS}) ==="
    );
    let t_gen = Instant::now();
    let (ids, vecs_f16, centers) =
        generate_clustered_f16_vectors(NUM_VECTORS, DIM, NUM_TOPICS, SPREAD, 20261225);
    println!(
        "Generated {NUM_VECTORS} clustered f16 vectors ({:.1} MB) in {:.2}s",
        (vecs_f16.len() * 2) as f64 / (1024.0 * 1024.0),
        t_gen.elapsed().as_secs_f64()
    );

    let stats = MmapIvfIndex::build_from_f16(
        &ivf_path,
        DIM,
        &ids,
        &vecs_f16,
        IvfBuildConfig {
            num_lists: NUM_LISTS,
            kmeans_iters: 8,
            seed: 42,
            db_generation: 0,
        },
    )
    .expect("build 1M IVF index");
    let file_size_mb = stats.file_bytes as f64 / (1024.0 * 1024.0);
    println!(
        "Built IVF-Flat mmap index -> {:.1} MB in {:.2}s",
        file_size_mb,
        stats.elapsed_ms / 1000.0
    );

    // Build deterministic queries near topic centers (simulating real semantic search queries).
    let mut queries = Vec::with_capacity(NUM_QUERIES);
    for q in 0..NUM_QUERIES {
        let t = (q * 11) % NUM_TOPICS;
        let mut qv = centers[t * DIM..(t + 1) * DIM].to_vec();
        for (d, val) in qv.iter_mut().enumerate() {
            let jitter = ((((q * 997 + d * 31) % 1000) as f32) / 1000.0 - 0.5) * 0.04;
            *val += jitter;
        }
        l2_norm(&mut qv);
        queries.push(qv);
    }

    // Compute exact brute-force ground truth over all 1,000,000 vectors.
    println!("Computing exact brute-force Recall@10 ground truth for {NUM_QUERIES} queries...");
    let mut exact_truth: Vec<HashSet<i64>> = Vec::with_capacity(NUM_QUERIES);
    let mut exact_times = Vec::with_capacity(NUM_QUERIES);
    for qv in &queries {
        let (top_ids, ms) = score_exact_block(&vecs_f16, DIM, qv, &ids, TOP_K);
        exact_truth.push(top_ids.into_iter().collect());
        exact_times.push(ms);
    }
    exact_times.sort_by(|a, b| a.total_cmp(b));
    let exact_p50 = percentile(&exact_times, 0.50);
    println!("Exact 1M f16 brute-force baseline p50: {exact_p50:.2} ms");

    // Free raw generation buffers before benchmarking mmap queries cleanly.
    drop(vecs_f16);
    drop(ids);

    let idx = MmapIvfIndex::open(&ivf_path).expect("open 1M IVF mmap");
    // Warm up mmap page cache across queries once.
    for qv in queries.iter().take(10) {
        let _ = idx.search(qv, TOP_K, 32);
    }

    let mut rows = Vec::new();
    let mut gate_passed = false;
    for &nprobe in &NPROBES {
        let mut times = Vec::with_capacity(NUM_QUERIES);
        let mut hits = 0usize;
        for (qi, qv) in queries.iter().enumerate() {
            let t0 = Instant::now();
            let res = idx.search(qv, TOP_K, nprobe);
            times.push(t0.elapsed().as_secs_f64() * 1000.0);
            for &(id, _) in &res {
                if exact_truth[qi].contains(&id) {
                    hits += 1;
                }
            }
        }
        times.sort_by(|a, b| a.total_cmp(b));
        let avg_ms = times.iter().sum::<f64>() / times.len() as f64;
        let p50_ms = percentile(&times, 0.50);
        let p95_ms = percentile(&times, 0.95);
        let p99_ms = percentile(&times, 0.99);
        let recall = hits as f64 / (NUM_QUERIES * TOP_K) as f64;
        let meets = p99_ms < 10.0 && recall >= 0.95;
        if meets {
            gate_passed = true;
        }
        println!(
            "  nprobe={nprobe:<3} | avg={avg_ms:5.2} ms  p50={p50_ms:5.2} ms  p95={p95_ms:5.2} ms  p99={p99_ms:5.2} ms | Recall@10={recall:.4} | {}",
            if meets { "PASS" } else { "-" }
        );
        rows.push(ProbeRow {
            nprobe,
            avg_ms: (avg_ms * 100.0).round() / 100.0,
            p50_ms: (p50_ms * 100.0).round() / 100.0,
            p95_ms: (p95_ms * 100.0).round() / 100.0,
            p99_ms: (p99_ms * 100.0).round() / 100.0,
            recall_at_10: (recall * 10_000.0).round() / 10_000.0,
            meets_gate: meets,
        });
    }

    // Always clean up the temporary ~732 MB `.ivf` file!
    let _ = fs::remove_file(&ivf_path);
    println!("Cleaned up temporary IVF file.");

    if let Some(path) = out_path {
        let p = Path::new(&path);
        if let Some(parent) = p.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).expect("create output dir");
            }
        }
        let report = Ivf1mReport {
            benchmark: "MmapIvfIndex (pure-Rust IVF-Flat + mmap + Accelerate vImage/cblas_sgemv)",
            distribution: "synthetic 512-topic clustered 384-d unit vectors (spread=0.06)",
            num_vectors: NUM_VECTORS,
            dim: DIM,
            num_topics: NUM_TOPICS,
            spread: SPREAD,
            num_lists: NUM_LISTS,
            queries: NUM_QUERIES,
            build_ms: (stats.elapsed_ms * 10.0).round() / 10.0,
            file_size_mb: (file_size_mb * 100.0).round() / 100.0,
            exact_baseline_p50_ms: (exact_p50 * 100.0).round() / 100.0,
            results: rows,
            gate_passed,
            timestamp_unix: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0),
        };
        fs::write(
            p,
            format!("{}\n", serde_json::to_string_pretty(&report).unwrap()),
        )
        .expect("write report json");
        println!("Saved {path}");
    }

    assert!(
        gate_passed,
        "1M IVF gate failed: no nprobe hit both P99 < 10.0 ms and Recall@10 >= 0.95"
    );
}
