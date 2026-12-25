//! Concurrent HTTP throughput shootout for continuous micro-batching on ANE.
//!
//! Spins up a real loopback `TcpListener` backed by `bge-small-en-v1.5-int8`
//! (falling back to `bge-small-en-v1.5`; skips cleanly if neither is installed).

use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use ane_coreml::ComputeTarget;
use ane_engine::AneEmbedder;
use ane_server::{build_router, AppState};
use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::{TcpListener, TcpStream};

const TOTAL_REQUESTS_PER_LEVEL: usize = 128;
const CONCURRENCY_LEVELS: [usize; 4] = [1, 8, 16, 32];

fn select_model_dir() -> Option<PathBuf> {
    let home = std::env::var_os("HOME")?;
    let root = PathBuf::from(home).join(".ane-sidecar").join("models");
    let int8 = root.join("bge-small-en-v1.5-int8");
    if int8.exists() {
        return Some(int8);
    }
    let fp16 = root.join("bge-small-en-v1.5");
    if fp16.exists() {
        return Some(fp16);
    }
    None
}

struct KeepAliveClient {
    reader: BufReader<TcpStream>,
    addr: SocketAddr,
}

impl KeepAliveClient {
    async fn connect(addr: SocketAddr) -> Self {
        let stream = TcpStream::connect(addr)
            .await
            .expect("connect to bench server");
        let _ = stream.set_nodelay(true);
        Self {
            reader: BufReader::new(stream),
            addr,
        }
    }

    async fn post_json(&mut self, path: &str, body: &[u8]) -> (u16, Vec<u8>) {
        let header = format!(
            "POST {path} HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: keep-alive\r\n\r\n",
            self.addr,
            body.len()
        );
        let stream = self.reader.get_mut();
        stream
            .write_all(header.as_bytes())
            .await
            .expect("write header");
        stream.write_all(body).await.expect("write body");
        stream.flush().await.expect("flush request");

        read_http_response(&mut self.reader).await
    }

    async fn get_json(&mut self, path: &str) -> Value {
        let header = format!(
            "GET {path} HTTP/1.1\r\nHost: {}\r\nConnection: keep-alive\r\n\r\n",
            self.addr
        );
        let stream = self.reader.get_mut();
        stream
            .write_all(header.as_bytes())
            .await
            .expect("write GET");
        stream.flush().await.expect("flush GET");

        let (status, body) = read_http_response(&mut self.reader).await;
        assert_eq!(status, 200, "GET {path} failed with status {status}");
        serde_json::from_slice(&body).expect("parse JSON response")
    }
}

async fn read_http_response(reader: &mut BufReader<TcpStream>) -> (u16, Vec<u8>) {
    let mut status_line = String::new();
    let n = reader
        .read_line(&mut status_line)
        .await
        .expect("read status line");
    assert!(n > 0, "unexpected EOF reading HTTP status line");
    let status: u16 = status_line
        .split_whitespace()
        .nth(1)
        .unwrap_or_else(|| panic!("malformed status line: {status_line}"))
        .parse()
        .unwrap_or_else(|_| panic!("invalid status code: {status_line}"));

    let mut content_length: Option<usize> = None;
    let mut chunked = false;
    loop {
        let mut line = String::new();
        let n = reader.read_line(&mut line).await.expect("read header line");
        assert!(n > 0, "unexpected EOF reading HTTP headers");
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            break;
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            if k.eq_ignore_ascii_case("content-length") {
                content_length = v.trim().parse().ok();
            } else if k.eq_ignore_ascii_case("transfer-encoding")
                && v.to_ascii_lowercase().contains("chunked")
            {
                chunked = true;
            }
        }
    }

    let body = if let Some(len) = content_length {
        let mut buf = vec![0u8; len];
        reader.read_exact(&mut buf).await.expect("read body");
        buf
    } else if chunked {
        let mut out = Vec::new();
        loop {
            let mut size_line = String::new();
            reader
                .read_line(&mut size_line)
                .await
                .expect("read chunk size");
            let size = usize::from_str_radix(size_line.split(';').next().unwrap_or("").trim(), 16)
                .expect("parse chunk size");
            if size == 0 {
                let mut crlf = String::new();
                let _ = reader.read_line(&mut crlf).await;
                break;
            }
            let start = out.len();
            out.resize(start + size, 0);
            reader
                .read_exact(&mut out[start..])
                .await
                .expect("read chunk data");
            let mut crlf = [0u8; 2];
            reader.read_exact(&mut crlf).await.expect("read chunk CRLF");
        }
        out
    } else {
        Vec::new()
    };

    (status, body)
}

fn percentile_ms(sorted: &[Duration], pct: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() as f64 - 1.0) * pct).round() as usize;
    let idx = idx.min(sorted.len() - 1);
    sorted[idx].as_secs_f64() * 1000.0
}

#[tokio::test]
async fn continuous_batching_concurrency_shootout() {
    let Some(model_dir) = select_model_dir() else {
        eprintln!(
            "skipping concurrency_bench: neither bge-small-en-v1.5-int8 nor bge-small-en-v1.5 found"
        );
        return;
    };

    let embedder = Arc::new(
        AneEmbedder::load(&model_dir, ComputeTarget::CpuAndNeuralEngine)
            .expect("load embedding model"),
    );
    let model_name = embedder.manifest().name.clone();
    let avail_batches = embedder.available_batch_sizes().to_vec();

    let state = Arc::new(AppState::new(Some(embedder), None, None));
    let wait_window_ms = state.batcher_stats().wait_window_ms;
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind loopback listener");
    let addr = listener.local_addr().expect("local addr");
    let app = build_router(Arc::clone(&state));
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    // Warm up single-item and concurrent b=8 paths so ANE kernels are resident.
    let mut ctl = KeepAliveClient::connect(addr).await;
    for i in 0..8usize {
        let payload = serde_json::to_vec(&json!({
            "input": format!("warmup sentence {i} for Apple Neural Engine continuous batching")
        }))
        .unwrap();
        let (status, _) = ctl.post_json("/v1/embeddings", &payload).await;
        assert_eq!(status, 200, "warmup request {i} failed");
    }
    let mut warm_tasks = Vec::new();
    for i in 0..8usize {
        warm_tasks.push(tokio::spawn(async move {
            let mut client = KeepAliveClient::connect(addr).await;
            let payload = serde_json::to_vec(&json!({
                "input": format!("parallel warmup {i} targeting ANE batch=8 execution")
            }))
            .unwrap();
            let (status, _) = client.post_json("/v1/embeddings", &payload).await;
            assert_eq!(status, 200, "parallel warmup {i} failed");
        }));
    }
    for task in warm_tasks {
        task.await.unwrap();
    }

    println!(
        "\n=== Continuous Batching Concurrency Shootout ({model_name}, batches={avail_batches:?}, wait_window={wait_window_ms:.2}ms, total={TOTAL_REQUESTS_PER_LEVEL}/level) ==="
    );
    println!(
        "{:<11} | {:>9} | {:>8} | {:>8} | {:>7} | {:>14}",
        "concurrency", "req/s", "p50_ms", "p95_ms", "batches", "avg_batch_size"
    );
    println!(
        "{:-<11}-+-{:-<9}-+-{:-<8}-+-{:-<8}-+-{:-<7}-+-{:-<14}",
        "", "", "", "", "", ""
    );

    for &concurrency in &CONCURRENCY_LEVELS {
        let reqs_per_client = TOTAL_REQUESTS_PER_LEVEL / concurrency;
        let total_reqs = reqs_per_client * concurrency;

        let stats_before = ctl.get_json("/v1/stats").await;
        let before_batches = stats_before["batcher"]["batches_executed"]
            .as_u64()
            .unwrap();
        let before_items = stats_before["batcher"]["coalesced_items"].as_u64().unwrap();

        // Pre-connect all clients and release them at the same instant with a Barrier.
        let barrier = Arc::new(tokio::sync::Barrier::new(concurrency));
        let mut handles = Vec::with_capacity(concurrency);
        let wall_start = Instant::now();

        for client_id in 0..concurrency {
            let barrier = Arc::clone(&barrier);
            handles.push(tokio::spawn(async move {
                let mut client = KeepAliveClient::connect(addr).await;
                let payloads: Vec<Vec<u8>> = (0..reqs_per_client)
                    .map(|j| {
                        serde_json::to_vec(&json!({
                            "input": format!(
                                "client {client_id} request {j}: Rust ANE continuous micro-batching benchmark"
                            )
                        }))
                        .unwrap()
                    })
                    .collect();

                barrier.wait().await;
                let mut latencies = Vec::with_capacity(reqs_per_client);
                for payload in &payloads {
                    let t0 = Instant::now();
                    let (status, body) = client.post_json("/v1/embeddings", payload).await;
                    let dt = t0.elapsed();
                    assert_eq!(
                        status,
                        200,
                        "client {client_id} HTTP error {status}: {}",
                        String::from_utf8_lossy(&body)
                    );
                    latencies.push(dt);
                }
                latencies
            }));
        }

        let mut all_latencies = Vec::with_capacity(total_reqs);
        for handle in handles {
            all_latencies.extend(handle.await.expect("bench client panicked"));
        }
        let wall_elapsed = wall_start.elapsed();

        let stats_after = ctl.get_json("/v1/stats").await;
        let after_batches = stats_after["batcher"]["batches_executed"].as_u64().unwrap();
        let after_items = stats_after["batcher"]["coalesced_items"].as_u64().unwrap();
        let batches_delta = after_batches - before_batches;
        let items_delta = after_items - before_items;
        assert_eq!(
            items_delta, total_reqs as u64,
            "expected {total_reqs} coalesced items at c={concurrency}, got {items_delta}"
        );
        let avg_batch_size = (items_delta as f64) / (batches_delta.max(1) as f64);

        all_latencies.sort_unstable();
        let rps = (total_reqs as f64) / wall_elapsed.as_secs_f64();
        let p50_ms = percentile_ms(&all_latencies, 0.50);
        let p95_ms = percentile_ms(&all_latencies, 0.95);

        println!(
            "{:<11} | {:>9.1} | {:>8.2} | {:>8.2} | {:>7} | {:>14.2}",
            concurrency, rps, p50_ms, p95_ms, batches_delta, avg_batch_size
        );

        if concurrency >= 8 {
            assert!(
                avg_batch_size > 1.0,
                "expected continuous batching coalescing (avg_batch_size > 1.0) at concurrency={concurrency}, got {avg_batch_size:.2}"
            );
        }
    }

    server.abort();
}
