//! End-to-end HTTP integration and concurrency stress tests for `ane-server`.
//!
//! Uses a real loopback `TcpListener` bound to `127.0.0.1:0` and a minimal raw
//! HTTP/1.1 client over `tokio::net::TcpStream` so zero extra crates are required.

use std::collections::HashMap;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;

use ane_coreml::ComputeTarget;
use ane_engine::{AneEmbedder, AneReranker};
use ane_server::{build_router, AppState};
use serde_json::{json, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::task::JoinHandle;

struct HttpResponse {
    status: u16,
    headers: HashMap<String, String>,
    body: String,
}

impl HttpResponse {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .get(&name.to_ascii_lowercase())
            .map(String::as_str)
    }

    fn json(&self) -> Value {
        serde_json::from_str(&self.body).unwrap_or_else(|err| {
            panic!(
                "expected valid JSON body (status={}): {err}\nbody={}",
                self.status, self.body
            )
        })
    }
}

struct TestServer {
    addr: SocketAddr,
    task: JoinHandle<()>,
}

impl TestServer {
    async fn spawn(state: Arc<AppState>) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind ephemeral loopback port");
        let addr = listener.local_addr().expect("local addr");
        let router = build_router(state);
        let task = tokio::spawn(async move {
            axum::serve(listener, router).await.expect("axum serve");
        });
        Self { addr, task }
    }

    async fn request(&self, method: &str, path: &str, body: Option<&str>) -> HttpResponse {
        send_http_request(self.addr, method, path, body, Some("application/json")).await
    }

    async fn get(&self, path: &str) -> HttpResponse {
        send_http_request(self.addr, "GET", path, None, None).await
    }

    async fn post_json(&self, path: &str, payload: &Value) -> HttpResponse {
        let body = serde_json::to_string(payload).expect("serialize request json");
        self.request("POST", path, Some(&body)).await
    }
}

impl Drop for TestServer {
    fn drop(&mut self) {
        self.task.abort();
    }
}

async fn send_http_request(
    addr: SocketAddr,
    method: &str,
    path: &str,
    body: Option<&str>,
    content_type: Option<&str>,
) -> HttpResponse {
    send_http_request_with_headers(addr, method, path, body, content_type, &[]).await
}

async fn send_http_request_with_headers(
    addr: SocketAddr,
    method: &str,
    path: &str,
    body: Option<&str>,
    content_type: Option<&str>,
    extra_headers: &[(&str, &str)],
) -> HttpResponse {
    let mut stream = TcpStream::connect(addr)
        .await
        .expect("connect to test server");

    let has_custom_host = extra_headers
        .iter()
        .any(|(k, _)| k.eq_ignore_ascii_case("host"));

    let payload = body.unwrap_or("");
    let mut raw = format!("{method} {path} HTTP/1.1\r\n");
    if !has_custom_host {
        raw.push_str(&format!("Host: {addr}\r\n"));
    }
    raw.push_str("Connection: close\r\n");
    for (k, v) in extra_headers {
        raw.push_str(&format!("{k}: {v}\r\n"));
    }
    if let Some(ct) = content_type {
        if body.is_some() {
            raw.push_str(&format!("Content-Type: {ct}\r\n"));
        }
    }
    if body.is_some() {
        raw.push_str(&format!("Content-Length: {}\r\n", payload.len()));
    }
    raw.push_str("\r\n");
    raw.push_str(payload);

    stream
        .write_all(raw.as_bytes())
        .await
        .expect("write HTTP request");
    stream.flush().await.expect("flush HTTP request");

    let mut buf = Vec::new();
    stream
        .read_to_end(&mut buf)
        .await
        .expect("read HTTP response");

    parse_http_response(&buf)
}

fn parse_http_response(raw: &[u8]) -> HttpResponse {
    let split = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .unwrap_or_else(|| {
            panic!(
                "HTTP response missing header terminator: {:?}",
                String::from_utf8_lossy(raw)
            )
        });

    let header_bytes = &raw[..split];
    let body_bytes = &raw[split + 4..];

    let header_text = String::from_utf8_lossy(header_bytes);
    let mut lines = header_text.split("\r\n");
    let status_line = lines.next().expect("status line");
    let status: u16 = status_line
        .split_whitespace()
        .nth(1)
        .unwrap_or_else(|| panic!("malformed status line: {status_line}"))
        .parse()
        .unwrap_or_else(|_| panic!("non-numeric status code in: {status_line}"));

    let mut headers = HashMap::new();
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
        }
    }

    let is_chunked = headers
        .get("transfer-encoding")
        .is_some_and(|v| v.to_ascii_lowercase().contains("chunked"));

    let decoded = if is_chunked {
        decode_chunked(body_bytes)
    } else {
        body_bytes.to_vec()
    };

    HttpResponse {
        status,
        headers,
        body: String::from_utf8_lossy(&decoded).into_owned(),
    }
}

fn decode_chunked(mut input: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    while let Some(pos) = input.windows(2).position(|w| w == b"\r\n") {
        let size_str = std::str::from_utf8(&input[..pos])
            .expect("chunk size utf-8")
            .split(';')
            .next()
            .unwrap_or("")
            .trim();
        let size = usize::from_str_radix(size_str, 16).expect("valid hex chunk size");
        input = &input[pos + 2..];
        if size == 0 {
            break;
        }
        out.extend_from_slice(&input[..size]);
        input = &input[size + 2..];
    }
    out
}

fn decode_base64(input: &str) -> Vec<u8> {
    fn val(b: u8) -> u8 {
        match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => panic!("invalid base64 byte: {b}"),
        }
    }

    let bytes: Vec<u8> = input.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
    assert_eq!(bytes.len() % 4, 0, "base64 length must be multiple of 4");

    let mut out = Vec::with_capacity((bytes.len() / 4) * 3);
    for chunk in bytes.as_chunks::<4>().0 {
        let a = val(chunk[0]);
        let b = val(chunk[1]);
        out.push((a << 2) | (b >> 4));
        if chunk[2] != b'=' {
            let c = val(chunk[2]);
            out.push((b << 4) | (c >> 2));
            if chunk[3] != b'=' {
                let d = val(chunk[3]);
                out.push((c << 6) | d);
            }
        }
    }
    out
}

fn assert_openai_error(resp: &HttpResponse, expected_status: u16) {
    assert_eq!(resp.status, expected_status, "body={}", resp.body);
    let json = resp.json();
    assert!(
        json["error"].is_object(),
        "expected OpenAI error object, got: {json}"
    );
    assert!(
        json["error"]["message"].is_string(),
        "expected error.message string, got: {json}"
    );
    assert!(
        json["error"]["type"].is_string(),
        "expected error.type string, got: {json}"
    );
}

fn models_root() -> Option<PathBuf> {
    let home = std::env::var_os("HOME")?;
    Some(PathBuf::from(home).join(".ane-sidecar").join("models"))
}

fn empty_server_state() -> Arc<AppState> {
    Arc::new(AppState::new(None, None, None))
}

#[tokio::test]
async fn dashboard_routes_serve_html() {
    let server = TestServer::spawn(empty_server_state()).await;

    for path in ["/", "/dashboard"] {
        let resp = server.get(path).await;
        assert_eq!(resp.status, 200, "GET {path} failed: {}", resp.body);
        let ct = resp.header("content-type").unwrap_or("");
        assert!(
            ct.to_ascii_lowercase().contains("text/html"),
            "GET {path} expected text/html content-type, got: {ct}"
        );
        assert!(
            resp.body.contains("ANE-Sidecar"),
            "GET {path} HTML body missing 'ANE-Sidecar'"
        );
    }
}

#[tokio::test]
async fn health_models_and_stats_endpoints() {
    let server = TestServer::spawn(empty_server_state()).await;

    let health = server.get("/health").await;
    assert_eq!(health.status, 200, "body={}", health.body);
    let h = health.json();
    assert_eq!(h["status"], "ok");
    assert!(h["gpu"].is_object(), "expected gpu object in /health: {h}");

    let models = server.get("/v1/models").await;
    assert_eq!(models.status, 200, "body={}", models.body);
    let m = models.json();
    assert_eq!(m["object"], "list");
    assert!(
        m["data"].is_array(),
        "expected data array in /v1/models: {m}"
    );

    let stats = server.get("/v1/stats").await;
    assert_eq!(stats.status, 200, "body={}", stats.body);
    let s = stats.json();
    assert!(s["requests_served"].is_u64(), "stats={s}");
    assert!(s["embed_requests"].is_u64(), "stats={s}");
    assert!(s["rerank_requests"].is_u64(), "stats={s}");
    assert!(s["total_tokens_embedded"].is_u64(), "stats={s}");
    assert!(s["total_tokens_reranked"].is_u64(), "stats={s}");
    assert!(s["avg_latency_ms"].is_f64(), "stats={s}");
    assert!(s["uptime_secs"].is_f64(), "stats={s}");
    assert!(s["gpu"].is_object(), "stats={s}");
}

#[tokio::test]
async fn error_responses_use_openai_envelope() {
    let server = TestServer::spawn(empty_server_state()).await;

    // Malformed JSON -> 400
    let malformed = server
        .request("POST", "/v1/embeddings", Some("{not valid json"))
        .await;
    assert_openai_error(&malformed, 400);

    // No embedding model loaded -> 503
    let no_embed = server
        .post_json("/v1/embeddings", &json!({ "input": "hello world" }))
        .await;
    assert_openai_error(&no_embed, 503);

    // No reranker model loaded -> 503
    let no_rerank = server
        .post_json(
            "/v1/rerank",
            &json!({ "query": "rust", "documents": ["a", "b"] }),
        )
        .await;
    assert_openai_error(&no_rerank, 503);

    // Unknown route -> 404
    let unknown = server.get("/does-not-exist").await;
    assert_openai_error(&unknown, 404);
}

#[tokio::test]
async fn mcp_http_endpoint_initialize_and_notification() {
    let state = Arc::new(
        AppState::new(None, None, None).with_http_mcp(true, Some("test-token".to_string())),
    );
    let server = TestServer::spawn(state).await;

    let init_body = serde_json::to_string(&json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": { "protocolVersion": "2025-03-26" }
    }))
    .unwrap();
    let init_resp = send_http_request_with_headers(
        server.addr,
        "POST",
        "/mcp",
        Some(&init_body),
        Some("application/json"),
        &[("Authorization", "Bearer test-token")],
    )
    .await;
    assert_eq!(init_resp.status, 200, "body={}", init_resp.body);
    let init = init_resp.json();
    assert_eq!(init["jsonrpc"], "2.0");
    assert_eq!(init["id"], 1);
    assert_eq!(init["result"]["protocolVersion"], "2025-03-26");
    assert!(init["result"]["capabilities"]["tools"].is_object());

    let notif_body = serde_json::to_string(&json!({
        "jsonrpc": "2.0",
        "method": "notifications/initialized"
    }))
    .unwrap();
    let notif_resp = send_http_request_with_headers(
        server.addr,
        "POST",
        "/mcp",
        Some(&notif_body),
        Some("application/json"),
        &[("Authorization", "Bearer test-token")],
    )
    .await;
    assert_eq!(notif_resp.status, 202, "body={}", notif_resp.body);
}

#[tokio::test]
async fn security_cors_host_origin_and_dns_rebinding_checks() {
    let server = TestServer::spawn(empty_server_state()).await;

    // Origin: https://evil.com -> 403
    let evil_origin = send_http_request_with_headers(
        server.addr,
        "GET",
        "/health",
        None,
        None,
        &[("Origin", "https://evil.com")],
    )
    .await;
    assert_openai_error(&evil_origin, 403);

    // Origin: null -> 403
    let null_origin = send_http_request_with_headers(
        server.addr,
        "GET",
        "/health",
        None,
        None,
        &[("Origin", "null")],
    )
    .await;
    assert_openai_error(&null_origin, 403);

    // Host: evil.com (DNS rebinding) -> 403
    let evil_host = send_http_request_with_headers(
        server.addr,
        "GET",
        "/health",
        None,
        None,
        &[("Host", "evil.com")],
    )
    .await;
    assert_openai_error(&evil_host, 403);

    // Allowed localhost Origin + loopback Host -> 200 with ACAO echoed
    let ok_local = send_http_request_with_headers(
        server.addr,
        "GET",
        "/health",
        None,
        None,
        &[
            ("Host", "127.0.0.1:8765"),
            ("Origin", "http://127.0.0.1:3000"),
        ],
    )
    .await;
    assert_eq!(ok_local.status, 200, "body={}", ok_local.body);
    assert_eq!(
        ok_local.header("access-control-allow-origin"),
        Some("http://127.0.0.1:3000")
    );
}

#[tokio::test]
async fn security_mcp_http_auth_guard() {
    let ping_body = serde_json::to_string(&json!({
        "jsonrpc": "2.0",
        "id": 99,
        "method": "ping"
    }))
    .unwrap();

    // Disabled by default -> 403
    let disabled_server = TestServer::spawn(empty_server_state()).await;
    let disabled_resp = send_http_request_with_headers(
        disabled_server.addr,
        "POST",
        "/mcp",
        Some(&ping_body),
        Some("application/json"),
        &[],
    )
    .await;
    assert_openai_error(&disabled_resp, 403);

    // Enabled without token configured -> 403
    let no_token_server = TestServer::spawn(Arc::new(
        AppState::new(None, None, None).with_http_mcp(true, None),
    ))
    .await;
    let no_token_resp = send_http_request_with_headers(
        no_token_server.addr,
        "POST",
        "/mcp",
        Some(&ping_body),
        Some("application/json"),
        &[],
    )
    .await;
    assert_openai_error(&no_token_resp, 403);

    // Enabled with token configured
    let auth_server = TestServer::spawn(Arc::new(
        AppState::new(None, None, None).with_http_mcp(true, Some("test-token".to_string())),
    ))
    .await;

    // Missing Bearer token -> 401
    let missing = send_http_request_with_headers(
        auth_server.addr,
        "POST",
        "/mcp",
        Some(&ping_body),
        Some("application/json"),
        &[],
    )
    .await;
    assert_openai_error(&missing, 401);

    // Wrong Bearer token -> 401
    let wrong = send_http_request_with_headers(
        auth_server.addr,
        "POST",
        "/mcp",
        Some(&ping_body),
        Some("application/json"),
        &[("Authorization", "Bearer wrong-token")],
    )
    .await;
    assert_openai_error(&wrong, 401);

    // Valid Bearer token -> 200
    let ok = send_http_request_with_headers(
        auth_server.addr,
        "POST",
        "/mcp",
        Some(&ping_body),
        Some("application/json"),
        &[("Authorization", "Bearer test-token")],
    )
    .await;
    assert_eq!(ok.status, 200, "body={}", ok.body);
    assert_eq!(ok.json()["id"], 99);
}

#[tokio::test]
async fn security_search_rejects_paths_outside_allowed_roots() {
    let allowed =
        std::env::temp_dir().join(format!("ane-http-sandbox-test-{}", std::process::id()));
    let _ = std::fs::create_dir_all(&allowed);

    let state = Arc::new(AppState::new(None, None, None).with_allowed_roots(vec![allowed.clone()]));
    let server = TestServer::spawn(state).await;

    let traversal = allowed.join("..").display().to_string();
    for bad_path in ["/etc", traversal.as_str()] {
        let resp = server
            .post_json(
                "/v1/search",
                &json!({ "query": "secret", "path": bad_path }),
            )
            .await;
        assert_openai_error(&resp, 400);
    }

    let _ = std::fs::remove_dir_all(&allowed);
}

#[tokio::test]
async fn live_models_embeddings_rerank_audit_and_concurrency_stress() {
    let Some(root) = models_root() else {
        eprintln!("skipping live model test: HOME not set");
        return;
    };
    let embed_dir = root.join("bge-small-en-v1.5");
    if !embed_dir.exists() {
        eprintln!(
            "skipping live model test: {} not found",
            embed_dir.display()
        );
        return;
    }

    let embedder = Arc::new(
        AneEmbedder::load(&embed_dir, ComputeTarget::CpuAndNeuralEngine)
            .expect("load bge-small-en-v1.5"),
    );

    let rerank_dir = root.join("ms-marco-minilm-l6");
    let reranker = if rerank_dir.exists() {
        Some(Arc::new(
            AneReranker::load(&rerank_dir, ComputeTarget::CpuAndNeuralEngine)
                .expect("load ms-marco-minilm-l6"),
        ))
    } else {
        eprintln!(
            "reranker {} not found; running embedder-only live assertions",
            rerank_dir.display()
        );
        None
    };

    let state = Arc::new(AppState::new(Some(embedder), reranker.clone(), None));
    let server = TestServer::spawn(state).await;

    // 1. Single embedding
    let single_resp = server
        .post_json(
            "/v1/embeddings",
            &json!({ "input": "Apple Neural Engine accelerated embeddings" }),
        )
        .await;
    assert_eq!(single_resp.status, 200, "body={}", single_resp.body);
    let single = single_resp.json();
    assert_eq!(single["object"], "list");
    let vec0 = single["data"][0]["embedding"]
        .as_array()
        .expect("single embedding array");
    assert!(!vec0.is_empty());
    assert!(vec0.iter().all(|v| v.as_f64().is_some_and(f64::is_finite)));

    // 2. Batch embedding
    let batch_resp = server
        .post_json(
            "/v1/embeddings",
            &json!({ "input": ["first sentence", "second sentence", "third sentence"] }),
        )
        .await;
    assert_eq!(batch_resp.status, 200, "body={}", batch_resp.body);
    let batch = batch_resp.json();
    let items = batch["data"].as_array().expect("batch data array");
    assert_eq!(items.len(), 3);
    for (idx, item) in items.iter().enumerate() {
        assert_eq!(item["index"], idx);
        let emb = item["embedding"].as_array().expect("embedding array");
        assert_eq!(emb.len(), vec0.len());
    }

    // 3. Matryoshka dimensions=128
    let mrl_resp = server
        .post_json(
            "/v1/embeddings",
            &json!({
                "input": "matryoshka truncated vector",
                "dimensions": 128
            }),
        )
        .await;
    assert_eq!(mrl_resp.status, 200, "body={}", mrl_resp.body);
    let mrl = mrl_resp.json();
    let mrl_vec = mrl["data"][0]["embedding"]
        .as_array()
        .expect("matryoshka embedding array");
    assert_eq!(mrl_vec.len(), 128);
    assert!(mrl_vec
        .iter()
        .all(|v| v.as_f64().is_some_and(f64::is_finite)));

    // 4. encoding_format="base64" (combined with dimensions=128)
    let b64_resp = server
        .post_json(
            "/v1/embeddings",
            &json!({
                "input": "base64 encoded embedding",
                "dimensions": 128,
                "encoding_format": "base64"
            }),
        )
        .await;
    assert_eq!(b64_resp.status, 200, "body={}", b64_resp.body);
    let b64_json = b64_resp.json();
    let b64_str = b64_json["data"][0]["embedding"]
        .as_str()
        .expect("base64 embedding string");
    let raw_bytes = decode_base64(b64_str);
    assert_eq!(raw_bytes.len(), 128 * 4, "expected 128 little-endian f32s");
    for chunk in raw_bytes.as_chunks::<4>().0 {
        let f = f32::from_le_bytes(*chunk);
        assert!(f.is_finite(), "decoded base64 float must be finite");
    }

    // 5. /v1/rerank (if reranker present)
    if reranker.is_some() {
        let rr_resp = server
            .post_json(
                "/v1/rerank",
                &json!({
                    "query": "How does Rust manage memory safely?",
                    "documents": [
                        "Bananas are yellow tropical fruits.",
                        "Rust ensures memory safety through ownership and borrowing at compile time.",
                        "HTTP/1.1 uses plaintext headers separated by CRLF."
                    ],
                    "top_n": 2,
                    "return_documents": true
                }),
            )
            .await;
        assert_eq!(rr_resp.status, 200, "body={}", rr_resp.body);
        let rr = rr_resp.json();
        let results = rr["results"].as_array().expect("rerank results array");
        assert_eq!(results.len(), 2);
        assert_eq!(
            results[0]["index"], 1,
            "expected Rust document to rank first: {rr}"
        );
        assert!(results[0]["document"]["text"].is_string());
    }

    // 6. /v1/ane/audit
    let audit_resp = server.get("/v1/ane/audit").await;
    assert_eq!(audit_resp.status, 200, "body={}", audit_resp.body);
    let audit = audit_resp.json();
    assert!(
        audit["embedder"].is_object(),
        "expected embedder audit report: {audit}"
    );
    if reranker.is_some() {
        assert!(
            audit["reranker"].is_object(),
            "expected reranker audit report: {audit}"
        );
    }

    // 7. 12-request concurrent stress test with zero errors
    let addr = server.addr;
    let mut handles = Vec::with_capacity(12);
    for i in 0..12usize {
        handles.push(tokio::spawn(async move {
            let body = serde_json::to_string(&json!({
                "input": format!("concurrent stress request #{i} targeting Apple Neural Engine"),
                "dimensions": if i % 2 == 0 { 128 } else { 384 }
            }))
            .expect("serialize");
            let resp = send_http_request(
                addr,
                "POST",
                "/v1/embeddings",
                Some(&body),
                Some("application/json"),
            )
            .await;
            assert_eq!(
                resp.status, 200,
                "concurrent request #{i} failed with status {}: {}",
                resp.status, resp.body
            );
            let parsed = resp.json();
            let expected_dim = if i % 2 == 0 { 128 } else { 384 };
            let emb = parsed["data"][0]["embedding"]
                .as_array()
                .expect("embedding array");
            assert_eq!(emb.len(), expected_dim, "request #{i} wrong dimension");
        }));
    }

    for (i, handle) in handles.into_iter().enumerate() {
        handle
            .await
            .unwrap_or_else(|err| panic!("stress task #{i} panicked: {err}"));
    }

    // Verify stats reflect all completed embedding requests (4 sequential + 12 concurrent = 16)
    let stats_resp = server.get("/v1/stats").await;
    assert_eq!(stats_resp.status, 200);
    let stats = stats_resp.json();
    assert_eq!(stats["embed_requests"], 16, "stats={stats}");
}
