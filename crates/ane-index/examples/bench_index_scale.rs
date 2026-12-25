//! Reproducible synthetic scaling benchmark for `IndexStore` hybrid vector (`f16` DB /
//! pre-normalized `f32` memory cache) + FTS5 BM25 + RRF search.
//!
//! Usage:
//!   cargo run --release -p ane-index --example bench_index_scale -- --out bench/results/index_scale_m4.json

use std::env;
use std::fs;
use std::path::Path;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use ane_index::{CodeChunk, IndexStore, SearchOptions};
use serde::Serialize;

const DIM: usize = 384;
const QUERIES_PER_LEVEL: usize = 20;
const CHUNK_COUNTS: [usize; 3] = [10_000, 50_000, 100_000];

#[derive(Debug, Serialize)]
struct ScaleRow {
    chunks: usize,
    dim: usize,
    db_size_mb: f64,
    f32_cache_mb: f64,
    insert_ms: f64,
    cold_first_query_ms: f64,
    warm_avg_ms: f64,
    warm_p50_ms: f64,
    warm_p95_ms: f64,
    vector_only_p50_ms: f64,
    vector_only_p95_ms: f64,
    queries: usize,
}

#[derive(Debug, Serialize)]
struct ScaleReport {
    benchmark: &'static str,
    storage_format: &'static str,
    cache_format: &'static str,
    dim: usize,
    queries_per_level: usize,
    command: &'static str,
    timestamp_unix: u64,
    results: Vec<ScaleRow>,
}

fn make_unit_vec(seed: usize, dim: usize) -> Vec<f32> {
    let mut v = Vec::with_capacity(dim);
    let mut x = (seed as u64)
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    let mut norm_sq = 0.0f32;
    for _ in 0..dim {
        x = x.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        let val = (((x >> 33) as f32) / (u32::MAX as f32)) - 0.5;
        v.push(val);
        norm_sq += val * val;
    }
    let inv = 1.0 / norm_sq.sqrt().max(1e-8);
    for val in &mut v {
        *val *= inv;
    }
    v
}

fn remove_db_files(db_path: &Path) {
    let base = db_path.display().to_string();
    for suffix in ["", "-wal", "-shm"] {
        let _ = fs::remove_file(format!("{base}{suffix}"));
    }
}

fn bench_scale(total_chunks: usize) -> ScaleRow {
    let db_path = env::temp_dir().join(format!(
        "ane_index_scale_{}_{}.db",
        std::process::id(),
        total_chunks
    ));
    remove_db_files(&db_path);

    let store = IndexStore::open(&db_path).expect("open temp db");
    let chunks_per_file = 100usize;
    let num_files = total_chunks / chunks_per_file;

    let t_insert = Instant::now();
    for f in 0..num_files {
        let rel = format!("src/mod_{}/file_{}.rs", f / 100, f);
        let mut chunks = Vec::with_capacity(chunks_per_file);
        let mut embs = Vec::with_capacity(chunks_per_file);
        for c in 0..chunks_per_file {
            let idx = f * chunks_per_file + c;
            let content = format!(
                "pub fn handler_{idx}(ctx: &Context) -> Result<usize> {{ let token = \"sym_{}\"; Ok({idx}) }}",
                idx % 250
            );
            chunks.push(CodeChunk {
                file_path: rel.clone(),
                start_line: c * 10 + 1,
                end_line: c * 10 + 8,
                language: "rust".to_string(),
                content_hash: format!("ch-{idx}"),
                content,
            });
            embs.push(make_unit_vec(idx, DIM));
        }
        store
            .upsert_file_chunks(&rel, &format!("fh-{f}"), f as i64, &chunks, &embs)
            .expect("insert synthetic file batch");
    }
    let insert_ms = t_insert.elapsed().as_secs_f64() * 1000.0;

    let base = db_path.display().to_string();
    let db_bytes = fs::metadata(&db_path).map(|m| m.len()).unwrap_or(0)
        + fs::metadata(format!("{base}-wal"))
            .map(|m| m.len())
            .unwrap_or(0);
    drop(store);

    let store = IndexStore::open(&db_path).expect("reopen db");
    let opts = SearchOptions {
        top_k: 8,
        use_rerank: false,
    };
    let q0 = make_unit_vec(999_999, DIM);
    let t_cold = Instant::now();
    let cold_hits = store
        .search_with_vector("handler sym_42", &q0, &opts)
        .expect("cold search");
    let cold_first_query_ms = t_cold.elapsed().as_secs_f64() * 1000.0;
    assert!(!cold_hits.is_empty());

    let mut times_ms = Vec::with_capacity(QUERIES_PER_LEVEL);
    let mut vec_times_ms = Vec::with_capacity(QUERIES_PER_LEVEL);
    for q in 0..QUERIES_PER_LEVEL {
        let qv = make_unit_vec(500_000 + q, DIM);
        let qs = format!("handler sym_{}", (q * 13) % 250);
        let t0 = Instant::now();
        let res = store
            .search_with_vector(&qs, &qv, &opts)
            .expect("warm search");
        assert!(!res.is_empty());
        times_ms.push(t0.elapsed().as_secs_f64() * 1000.0);

        let tv = Instant::now();
        let vres = store
            .search_with_vector("", &qv, &opts)
            .expect("warm vector-only search");
        assert!(!vres.is_empty());
        vec_times_ms.push(tv.elapsed().as_secs_f64() * 1000.0);
    }
    times_ms.sort_by(|a, b| a.total_cmp(b));
    vec_times_ms.sort_by(|a, b| a.total_cmp(b));
    let warm_avg_ms = times_ms.iter().sum::<f64>() / times_ms.len() as f64;
    let warm_p50_ms = times_ms[times_ms.len() / 2];
    let warm_p95_ms = times_ms[((times_ms.len() - 1) as f64 * 0.95).round() as usize];
    let vector_only_p50_ms = vec_times_ms[vec_times_ms.len() / 2];
    let vector_only_p95_ms =
        vec_times_ms[((vec_times_ms.len() - 1) as f64 * 0.95).round() as usize];
    let db_size_mb = db_bytes as f64 / (1024.0 * 1024.0);
    let f32_cache_mb = (total_chunks * DIM * 4) as f64 / (1024.0 * 1024.0);

    println!(
        "{:>7} chunks | db={:5.1} MB | f32_cache={:5.1} MB | insert={:6.0} ms | cold_q={:6.1} ms | vec_p50={:5.2} ms (p95={:5.2}) | hybrid avg={:5.2} ms  p50={:5.2} ms  p95={:5.2} ms",
        total_chunks,
        db_size_mb,
        f32_cache_mb,
        insert_ms,
        cold_first_query_ms,
        vector_only_p50_ms,
        vector_only_p95_ms,
        warm_avg_ms,
        warm_p50_ms,
        warm_p95_ms
    );

    remove_db_files(&db_path);

    ScaleRow {
        chunks: total_chunks,
        dim: DIM,
        db_size_mb: (db_size_mb * 100.0).round() / 100.0,
        f32_cache_mb: (f32_cache_mb * 100.0).round() / 100.0,
        insert_ms: (insert_ms * 10.0).round() / 10.0,
        cold_first_query_ms: (cold_first_query_ms * 100.0).round() / 100.0,
        warm_avg_ms: (warm_avg_ms * 100.0).round() / 100.0,
        warm_p50_ms: (warm_p50_ms * 100.0).round() / 100.0,
        warm_p95_ms: (warm_p95_ms * 100.0).round() / 100.0,
        vector_only_p50_ms: (vector_only_p50_ms * 100.0).round() / 100.0,
        vector_only_p95_ms: (vector_only_p95_ms * 100.0).round() / 100.0,
        queries: QUERIES_PER_LEVEL,
    }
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

fn main() {
    let out_path = parse_out_path();
    println!("=== Synthetic 384-dim f16 Vector + FTS5 Hybrid Search Scaling (Release) ===");
    let results: Vec<ScaleRow> = CHUNK_COUNTS.into_iter().map(bench_scale).collect();

    if let Some(path) = out_path {
        let p = Path::new(&path);
        if let Some(parent) = p.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).expect("create output dir");
            }
        }
        let report = ScaleReport {
            benchmark: "IndexStore::search_with_vector (synthetic hybrid vector + FTS5 BM25 + RRF)",
            storage_format: "SQLite f16 BLOB (WAL, synchronous=NORMAL)",
            cache_format: "contiguous row-major f32 matrix (Apple Accelerate cblas_sgemv AMX/NEON)",
            dim: DIM,
            queries_per_level: QUERIES_PER_LEVEL,
            command: "cargo run --release -p ane-index --example bench_index_scale -- --out bench/results/index_scale_m4.json",
            timestamp_unix: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0),
            results,
        };
        let json = serde_json::to_string_pretty(&report).expect("serialize report");
        fs::write(p, format!("{json}\n")).expect("write report json");
        println!("Saved {path}");
    }
}
