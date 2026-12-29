//! OpenAI-compatible HTTP endpoints (plus Cohere/Jina-style rerank and ANE telemetry).

use std::collections::{BTreeMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};
use axum::body::Bytes;
use axum::extract::rejection::JsonRejection;
use axum::extract::{FromRequest, Request, State};
use axum::http::{header, HeaderMap, HeaderValue, Method, StatusCode};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::{Deserialize, Serialize};
use tokio::net::TcpListener;
use tower_http::cors::{AllowOrigin, CorsLayer};
use tracing::{info, warn};

use ane_coreml::{
    current_thermal_state, detect_chip_profile, ChipProfile, ComputePlanReport, GpuSnapshot,
    ThermalState,
};
use ane_engine::{l2_normalize, list_local_models, model_catalog};
use ane_index::{SearchHit, SearchOptions};

use crate::batcher::{BatcherStatsSnapshot, SubmitError};
use crate::mcp::handle_jsonrpc_message;
use crate::AppState;

const DASHBOARD_HTML: &str = include_str!("dashboard.html");

static RERANK_ID_COUNTER: AtomicU64 = AtomicU64::new(1);

/// Check whether an HTTP `Host` header refers to loopback (`127.0.0.1`, `localhost`, `[::1]`)
/// with an optional numeric port.
pub fn is_allowed_localhost_host(host: &str) -> bool {
    let trimmed = host.trim();
    if trimmed.is_empty() {
        return false;
    }

    if let Some(rest) = trimmed.strip_prefix("[::1]") {
        return rest.is_empty()
            || rest.strip_prefix(':').is_some_and(|port| {
                !port.is_empty()
                    && port.bytes().all(|b| b.is_ascii_digit())
                    && port.parse::<u16>().is_ok()
            });
    }

    let hostname = match trimmed.rsplit_once(':') {
        Some((name, port)) => {
            if port.is_empty()
                || !port.bytes().all(|b| b.is_ascii_digit())
                || port.parse::<u16>().is_err()
            {
                return false;
            }
            name
        }
        None => trimmed,
    };

    hostname == "127.0.0.1" || hostname.eq_ignore_ascii_case("localhost")
}

/// Check whether an HTTP `Origin` header is an allowed local HTTP origin
/// (`http://127.0.0.1`, `http://localhost`, or `http://[::1]` with optional `:port`).
pub fn is_allowed_localhost_origin(origin: &str) -> bool {
    let Some((scheme, host_port)) = origin.split_once("://") else {
        return false;
    };
    if !scheme.eq_ignore_ascii_case("http") {
        return false;
    }
    if host_port.contains(['/', '?', '#', '@']) {
        return false;
    }
    is_allowed_localhost_host(host_port)
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    let mut diff = (a.len() ^ b.len()) as u8;
    let max_len = a.len().max(b.len());
    for i in 0..max_len {
        let x = a.get(i).copied().unwrap_or(0);
        let y = b.get(i).copied().unwrap_or(0);
        diff |= x ^ y;
    }
    diff == 0 && a.len() == b.len()
}

async fn validate_host_and_origin(req: Request, next: Next) -> Response {
    let headers = req.headers();

    if let Some(host_val) = headers.get(header::HOST) {
        let valid = host_val
            .to_str()
            .map(is_allowed_localhost_host)
            .unwrap_or(false);
        if !valid {
            return ApiError::forbidden("forbidden Host header: only loopback hosts are allowed")
                .into_response();
        }
    }

    if let Some(origin_val) = headers.get(header::ORIGIN) {
        let valid = origin_val
            .to_str()
            .map(is_allowed_localhost_origin)
            .unwrap_or(false);
        if !valid {
            return ApiError::forbidden(
                "forbidden Origin header: only localhost HTTP origins are allowed",
            )
            .into_response();
        }
    }

    next.run(req).await
}

/// Build the axum HTTP router with all endpoints, strict localhost CORS, and Host/Origin checks.
pub fn build_router(state: Arc<AppState>) -> Router {
    let cors = CorsLayer::new()
        .allow_origin(AllowOrigin::predicate(|origin: &HeaderValue, _req| {
            origin
                .to_str()
                .map(is_allowed_localhost_origin)
                .unwrap_or(false)
        }))
        .allow_methods([Method::GET, Method::POST, Method::OPTIONS])
        .allow_headers([header::CONTENT_TYPE, header::AUTHORIZATION, header::ACCEPT]);

    Router::new()
        .route("/", get(dashboard_handler))
        .route("/dashboard", get(dashboard_handler))
        .route("/health", get(health_handler))
        .route("/v1/models", get(models_handler))
        .route("/v1/catalog", get(catalog_handler))
        .route("/v1/embeddings", post(embeddings_handler))
        .route("/v1/rerank", post(rerank_handler))
        .route("/v1/search", post(search_handler))
        .route("/v1/ane/audit", get(audit_handler))
        .route("/v1/stats", get(stats_handler))
        .route("/mcp", post(mcp_handler))
        .fallback(not_found_handler)
        .layer(cors)
        .layer(middleware::from_fn(validate_host_and_origin))
        .with_state(state)
}

/// Serve the OpenAI-compatible HTTP router on `listener` until Ctrl+C.
pub async fn serve_http(listener: TcpListener, state: Arc<AppState>) -> Result<()> {
    let power_task = crate::spawn_power_monitor(Arc::clone(&state));
    let app = build_router(state);
    let result = axum::serve(listener, app)
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
            info!("shutdown signal received, stopping HTTP server");
        })
        .await
        .context("HTTP server exited with error");
    power_task.abort();
    result
}

async fn dashboard_handler() -> impl IntoResponse {
    (
        [(header::CONTENT_TYPE, "text/html; charset=utf-8")],
        DASHBOARD_HTML,
    )
}

/// OpenAI-style JSON error envelope.
#[derive(Debug, Serialize)]
struct ErrorEnvelope {
    error: ErrorBody,
}

#[derive(Debug, Serialize)]
struct ErrorBody {
    message: String,
    #[serde(rename = "type")]
    error_type: String,
}

#[derive(Debug)]
struct ApiError {
    status: StatusCode,
    message: String,
    error_type: &'static str,
}

impl ApiError {
    fn bad_request(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::BAD_REQUEST,
            message: message.into(),
            error_type: "invalid_request_error",
        }
    }

    fn unauthorized(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::UNAUTHORIZED,
            message: message.into(),
            error_type: "authentication_error",
        }
    }

    fn forbidden(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::FORBIDDEN,
            message: message.into(),
            error_type: "forbidden_error",
        }
    }

    fn not_found(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::NOT_FOUND,
            message: message.into(),
            error_type: "not_found_error",
        }
    }

    fn too_many_requests(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::TOO_MANY_REQUESTS,
            message: message.into(),
            error_type: "rate_limit_error",
        }
    }

    fn service_unavailable(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::SERVICE_UNAVAILABLE,
            message: message.into(),
            error_type: "service_unavailable",
        }
    }

    fn internal(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::INTERNAL_SERVER_ERROR,
            message: message.into(),
            error_type: "server_error",
        }
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let body = ErrorEnvelope {
            error: ErrorBody {
                message: self.message,
                error_type: self.error_type.to_string(),
            },
        };
        (self.status, Json(body)).into_response()
    }
}

/// Custom JSON extractor returning OpenAI-formatted 400 errors on malformed payloads.
struct ApiJson<T>(T);

impl<S, T> FromRequest<S> for ApiJson<T>
where
    S: Send + Sync,
    T: serde::de::DeserializeOwned,
{
    type Rejection = ApiError;

    async fn from_request(req: Request, state: &S) -> Result<Self, Self::Rejection> {
        match Json::<T>::from_request(req, state).await {
            Ok(Json(value)) => Ok(Self(value)),
            Err(rejection) => Err(json_rejection_to_api_error(rejection)),
        }
    }
}

fn json_rejection_to_api_error(rejection: JsonRejection) -> ApiError {
    ApiError::bad_request(rejection.body_text())
}

#[derive(Debug, Serialize)]
struct HealthResponse {
    status: &'static str,
    device: &'static str,
    compute_target: Option<String>,
    embed_model: Option<String>,
    rerank_model: Option<String>,
    chip: ChipProfile,
    gpu: GpuSnapshot,
    uptime_secs: f64,
}

async fn health_handler(State(state): State<Arc<AppState>>) -> Json<HealthResponse> {
    let gpu = match state.current_gpu_snapshot_stale_fast() {
        Some(cached) => cached,
        None => {
            let gpu_state = Arc::clone(&state);
            tokio::task::spawn_blocking(move || gpu_state.current_gpu_snapshot())
                .await
                .unwrap_or_default()
        }
    };

    let embed_model = state
        .embedder
        .as_ref()
        .map(|m| m.manifest().name.clone())
        .or_else(|| {
            state
                .stateful_embedder
                .as_ref()
                .map(|m| m.manifest().name.clone())
        });

    Json(HealthResponse {
        status: "ok",
        device: "Apple Neural Engine",
        compute_target: state.compute_target_name(),
        embed_model,
        rerank_model: state.reranker.as_ref().map(|m| m.manifest().name.clone()),
        chip: detect_chip_profile().clone(),
        gpu,
        uptime_secs: state.uptime_secs(),
    })
}

#[derive(Debug, Serialize)]
struct ModelsListResponse {
    object: &'static str,
    data: Vec<ModelEntry>,
}

#[derive(Debug, Serialize)]
struct ModelEntry {
    id: String,
    object: &'static str,
    created: u64,
    owned_by: &'static str,
    kind: &'static str,
}

async fn models_handler(State(state): State<Arc<AppState>>) -> Json<ModelsListResponse> {
    let mut data = Vec::new();
    if let Some(embedder) = &state.embedder {
        data.push(ModelEntry {
            id: embedder.manifest().name.clone(),
            object: "model",
            created: 0,
            owned_by: "ane-sidecar",
            kind: "embedding",
        });
    } else if let Some(stateful) = &state.stateful_embedder {
        data.push(ModelEntry {
            id: stateful.manifest().name.clone(),
            object: "model",
            created: 0,
            owned_by: "ane-sidecar",
            kind: "embedding",
        });
    }
    if let Some(reranker) = &state.reranker {
        data.push(ModelEntry {
            id: reranker.manifest().name.clone(),
            object: "model",
            created: 0,
            owned_by: "ane-sidecar",
            kind: "reranker",
        });
    }

    Json(ModelsListResponse {
        object: "list",
        data,
    })
}

#[derive(Debug, Serialize)]
struct CatalogResponse {
    object: &'static str,
    data: Vec<CatalogEntryResponse>,
}

#[derive(Debug, Serialize)]
struct CatalogEntryResponse {
    name: &'static str,
    hf_id: &'static str,
    kind: &'static str,
    dim: usize,
    max_length: usize,
    quantize: &'static str,
    approx_size_mb: u32,
    description: &'static str,
    installed: bool,
}

fn build_catalog_entries(installed_names: &HashSet<String>) -> Vec<CatalogEntryResponse> {
    model_catalog()
        .iter()
        .map(|entry| CatalogEntryResponse {
            name: entry.name,
            hf_id: entry.hf_id,
            kind: entry.kind,
            dim: entry.dim,
            max_length: entry.max_length,
            quantize: entry.quantize,
            approx_size_mb: entry.approx_size_mb,
            description: entry.description,
            installed: installed_names.contains(entry.name),
        })
        .collect()
}

async fn catalog_handler() -> Json<CatalogResponse> {
    let installed_names = tokio::task::spawn_blocking(|| match list_local_models() {
        Ok(models) => models
            .into_iter()
            .map(|(_, manifest)| manifest.name)
            .collect::<HashSet<String>>(),
        Err(err) => {
            warn!(error = %err, "failed to enumerate local models for /v1/catalog");
            HashSet::new()
        }
    })
    .await
    .unwrap_or_default();

    Json(CatalogResponse {
        object: "list",
        data: build_catalog_entries(&installed_names),
    })
}

/// OpenAI Embeddings API request payload.
#[derive(Debug, Clone, Deserialize)]
pub struct EmbeddingRequest {
    pub input: EmbeddingInput,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub encoding_format: Option<String>,
    #[serde(default)]
    pub dimensions: Option<usize>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EmbeddingEncoding {
    Float,
    Base64,
}

impl EmbeddingEncoding {
    fn parse(raw: Option<&str>) -> Result<Self, ApiError> {
        match raw {
            None => Ok(Self::Float),
            Some(fmt) if fmt.eq_ignore_ascii_case("float") => Ok(Self::Float),
            Some(fmt) if fmt.eq_ignore_ascii_case("base64") => Ok(Self::Base64),
            Some(fmt) => Err(ApiError::bad_request(format!(
                "unsupported encoding_format '{fmt}' (expected 'float' or 'base64')"
            ))),
        }
    }
}

/// Apply optional Matryoshka truncation to `1..=embedding.len()` followed by L2 normalization.
fn apply_dimensions(
    mut embedding: Vec<f32>,
    dimensions: Option<usize>,
) -> Result<Vec<f32>, String> {
    if let Some(dim) = dimensions {
        if dim == 0 || dim > embedding.len() {
            return Err(format!(
                "dimensions must be between 1 and {}, got {dim}",
                embedding.len()
            ));
        }
        embedding.truncate(dim);
        l2_normalize(&mut embedding);
    }
    Ok(embedding)
}

/// Encode a slice of IEEE 754 `f32` values as little-endian bytes in RFC 4648 base64.
fn f32_slice_to_base64(values: &[f32]) -> String {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for &v in values {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    encode_base64(&bytes)
}

/// Zero-dependency RFC 4648 standard base64 encoder with `=` padding.
fn encode_base64(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    let (chunks, rem) = input.as_chunks::<3>();
    for chunk in chunks {
        let n = ((chunk[0] as usize) << 16) | ((chunk[1] as usize) << 8) | (chunk[2] as usize);
        out.push(TABLE[(n >> 18) & 0x3f] as char);
        out.push(TABLE[(n >> 12) & 0x3f] as char);
        out.push(TABLE[(n >> 6) & 0x3f] as char);
        out.push(TABLE[n & 0x3f] as char);
    }
    match rem {
        [b0] => {
            let n = (*b0 as usize) << 16;
            out.push(TABLE[(n >> 18) & 0x3f] as char);
            out.push(TABLE[(n >> 12) & 0x3f] as char);
            out.push('=');
            out.push('=');
        }
        [b0, b1] => {
            let n = ((*b0 as usize) << 16) | ((*b1 as usize) << 8);
            out.push(TABLE[(n >> 18) & 0x3f] as char);
            out.push(TABLE[(n >> 12) & 0x3f] as char);
            out.push(TABLE[(n >> 6) & 0x3f] as char);
            out.push('=');
        }
        _ => {}
    }
    out
}

/// OpenAI `input` field accepting either a single string or an array of strings.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(untagged)]
pub enum EmbeddingInput {
    Single(String),
    Batch(Vec<String>),
}

impl EmbeddingInput {
    /// Normalize single or batch input into a `Vec<String>`.
    pub fn into_vec(self) -> Vec<String> {
        match self {
            EmbeddingInput::Single(s) => vec![s],
            EmbeddingInput::Batch(v) => v,
        }
    }
}

#[derive(Debug, Serialize)]
struct EmbeddingResponse {
    object: &'static str,
    data: Vec<EmbeddingDataItem>,
    model: String,
    usage: EmbeddingUsage,
    #[serde(skip_serializing_if = "Option::is_none")]
    warning: Option<String>,
}

#[derive(Debug, Serialize)]
#[serde(untagged)]
enum EmbeddingVector {
    Float(Vec<f32>),
    Base64(String),
}

#[derive(Debug, Serialize)]
struct EmbeddingDataItem {
    object: &'static str,
    index: usize,
    embedding: EmbeddingVector,
}

#[derive(Debug, Serialize)]
struct EmbeddingUsage {
    prompt_tokens: usize,
    total_tokens: usize,
}

/// Safety caps for stateful long-context HTTP embedding requests (memory & latency guard).
const MAX_STATEFUL_HTTP_BATCH: usize = 8;
const MAX_STATEFUL_HTTP_BYTES: usize = 256_000;

fn validate_stateful_http_inputs(inputs: &[String]) -> Result<(), String> {
    if inputs.len() > MAX_STATEFUL_HTTP_BATCH {
        return Err(format!(
            "stateful long-context embedding supports at most {MAX_STATEFUL_HTTP_BATCH} inputs per request, got {}",
            inputs.len()
        ));
    }
    for (idx, text) in inputs.iter().enumerate() {
        if text.len() > MAX_STATEFUL_HTTP_BYTES {
            return Err(format!(
                "input[{idx}] exceeds stateful HTTP limit of {MAX_STATEFUL_HTTP_BYTES} bytes (got {})",
                text.len()
            ));
        }
    }
    Ok(())
}

async fn embeddings_handler(
    State(state): State<Arc<AppState>>,
    ApiJson(req): ApiJson<EmbeddingRequest>,
) -> Result<Json<EmbeddingResponse>, ApiError> {
    let encoding = EmbeddingEncoding::parse(req.encoding_format.as_deref())?;

    if state.embedder.is_none() {
        if let Some(stateful) = state.stateful_embedder.clone() {
            let model_dim = stateful.manifest().dim;
            if let Some(d) = req.dimensions {
                if d == 0 || d > model_dim {
                    return Err(ApiError::bad_request(format!(
                        "dimensions must be between 1 and {model_dim}, got {d}"
                    )));
                }
            }
            let model_name = stateful.manifest().name.clone();
            let inputs = req.input.into_vec();
            validate_stateful_http_inputs(&inputs).map_err(ApiError::bad_request)?;

            if inputs.is_empty() {
                state.stats.record_embed(0, 0);
                return Ok(Json(EmbeddingResponse {
                    object: "list",
                    data: Vec::new(),
                    model: model_name,
                    usage: EmbeddingUsage {
                        prompt_tokens: 0,
                        total_tokens: 0,
                    },
                    warning: None,
                }));
            }

            let _queue_permit = state
                .stateful_queue_limiter
                .clone()
                .try_acquire_owned()
                .map_err(|_| {
                    ApiError::too_many_requests(format!(
                        "stateful embedding queue full (max {} concurrent/queued requests); retry shortly",
                        crate::MAX_STATEFUL_HTTP_QUEUED
                    ))
                })?;

            let max_seq_len = stateful.max_seq_len();
            let start = Instant::now();
            // StatefulAneEmbedder enforces single concurrency internally via Mutex<StatefulScratch>.
            let outputs = tokio::task::spawn_blocking(move || {
                inputs
                    .iter()
                    .map(|text| stateful.embed_long_with_truncation(text))
                    .collect::<Result<Vec<_>>>()
            })
            .await
            .map_err(|err| ApiError::internal(format!("stateful embedding task panicked: {err}")))?
            .map_err(|err| {
                ApiError::internal(format!("stateful embedding inference failed: {err}"))
            })?;

            let elapsed_us = start.elapsed().as_micros() as u64;
            let total_tokens: usize = outputs.iter().map(|(o, _)| o.token_count).sum();
            state.stats.record_embed(total_tokens, elapsed_us);

            let mut truncated_notes: Vec<String> = Vec::new();
            let mut data = Vec::with_capacity(outputs.len());
            for (index, (item, truncated_from)) in outputs.into_iter().enumerate() {
                if let Some(orig_tokens) = truncated_from {
                    truncated_notes.push(format!(
                        "input[{index}]: {orig_tokens} -> {} tokens",
                        item.token_count
                    ));
                }
                let vec = apply_dimensions(item.embedding, req.dimensions)
                    .map_err(ApiError::bad_request)?;
                let embedding = match encoding {
                    EmbeddingEncoding::Float => EmbeddingVector::Float(vec),
                    EmbeddingEncoding::Base64 => EmbeddingVector::Base64(f32_slice_to_base64(&vec)),
                };
                data.push(EmbeddingDataItem {
                    object: "embedding",
                    index,
                    embedding,
                });
            }

            let warning = if truncated_notes.is_empty() {
                None
            } else {
                Some(format!(
                    "truncated to max context length ({max_seq_len} tokens): {}",
                    truncated_notes.join(", ")
                ))
            };

            return Ok(Json(EmbeddingResponse {
                object: "list",
                data,
                model: model_name,
                usage: EmbeddingUsage {
                    prompt_tokens: total_tokens,
                    total_tokens,
                },
                warning,
            }));
        }
    }

    let embedder = state
        .embedder
        .clone()
        .ok_or_else(|| ApiError::service_unavailable("no embedding model is loaded"))?;

    let model_dim = embedder.manifest().dim;
    if let Some(d) = req.dimensions {
        if d == 0 || d > model_dim {
            return Err(ApiError::bad_request(format!(
                "dimensions must be between 1 and {model_dim}, got {d}"
            )));
        }
    }

    let model_name = embedder.manifest().name.clone();
    let inputs = req.input.into_vec();

    if inputs.is_empty() {
        state.stats.record_embed(0, 0);
        return Ok(Json(EmbeddingResponse {
            object: "list",
            data: Vec::new(),
            model: model_name,
            usage: EmbeddingUsage {
                prompt_tokens: 0,
                total_tokens: 0,
            },
            warning: None,
        }));
    }

    let start = Instant::now();
    let outputs = if let Some(batcher) = state.batcher.as_ref().filter(|b| !b.is_closed()) {
        match batcher.embed_texts_or_return(inputs).await {
            Ok(out) => out,
            Err(SubmitError::Closed(returned_inputs)) => {
                warn!("embedding batcher closed; falling back to direct spawn_blocking");
                tokio::task::spawn_blocking(move || embedder.embed_batch(&returned_inputs))
                    .await
                    .map_err(|err| ApiError::internal(format!("embedding task panicked: {err}")))?
                    .map_err(|err| {
                        ApiError::internal(format!("embedding inference failed: {err}"))
                    })?
            }
            Err(SubmitError::Failed(err)) => {
                return Err(ApiError::internal(format!(
                    "embedding inference failed: {err}"
                )));
            }
        }
    } else {
        if state.batcher.is_some() {
            warn!("embedding batcher closed; falling back to direct spawn_blocking");
        }
        tokio::task::spawn_blocking(move || embedder.embed_batch(&inputs))
            .await
            .map_err(|err| ApiError::internal(format!("embedding task panicked: {err}")))?
            .map_err(|err| ApiError::internal(format!("embedding inference failed: {err}")))?
    };

    let elapsed_us = start.elapsed().as_micros() as u64;
    let total_tokens: usize = outputs.iter().map(|o| o.token_count).sum();
    state.stats.record_embed(total_tokens, elapsed_us);

    let mut data = Vec::with_capacity(outputs.len());
    for (index, item) in outputs.into_iter().enumerate() {
        let vec =
            apply_dimensions(item.embedding, req.dimensions).map_err(ApiError::bad_request)?;
        let embedding = match encoding {
            EmbeddingEncoding::Float => EmbeddingVector::Float(vec),
            EmbeddingEncoding::Base64 => EmbeddingVector::Base64(f32_slice_to_base64(&vec)),
        };
        data.push(EmbeddingDataItem {
            object: "embedding",
            index,
            embedding,
        });
    }

    Ok(Json(EmbeddingResponse {
        object: "list",
        data,
        model: model_name,
        usage: EmbeddingUsage {
            prompt_tokens: total_tokens,
            total_tokens,
        },
        warning: None,
    }))
}

/// Cohere/Jina-compatible rerank request payload.
#[derive(Debug, Clone, Deserialize)]
pub struct RerankRequest {
    #[serde(default)]
    pub model: Option<String>,
    pub query: String,
    pub documents: Vec<String>,
    #[serde(default)]
    pub top_n: Option<usize>,
    #[serde(default)]
    pub return_documents: bool,
}

#[derive(Debug, Serialize)]
struct RerankResponse {
    id: String,
    model: String,
    results: Vec<RerankItem>,
    usage: RerankUsage,
}

#[derive(Debug, Serialize)]
struct RerankItem {
    index: usize,
    relevance_score: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    document: Option<RerankDocument>,
}

#[derive(Debug, Serialize)]
struct RerankDocument {
    text: String,
}

#[derive(Debug, Serialize)]
struct RerankUsage {
    total_tokens: usize,
}

fn next_rerank_id() -> String {
    let seq = RERANK_ID_COUNTER.fetch_add(1, Ordering::Relaxed);
    let ts_ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);
    format!("rerank-{ts_ms}-{seq}")
}

async fn rerank_handler(
    State(state): State<Arc<AppState>>,
    ApiJson(req): ApiJson<RerankRequest>,
) -> Result<Json<RerankResponse>, ApiError> {
    let reranker = state
        .reranker
        .clone()
        .ok_or_else(|| ApiError::service_unavailable("no reranker model is loaded"))?;

    let model_name = reranker.manifest().name.clone();
    if req.documents.is_empty() {
        state.stats.record_rerank(0, 0);
        return Ok(Json(RerankResponse {
            id: next_rerank_id(),
            model: model_name,
            results: Vec::new(),
            usage: RerankUsage { total_tokens: 0 },
        }));
    }

    let query = req.query;
    let documents = req.documents;
    let top_n = req.top_n;
    let return_documents = req.return_documents;

    let docs_for_response = if return_documents {
        Some(documents.clone())
    } else {
        None
    };

    let start = Instant::now();
    let (ranked, total_tokens) =
        tokio::task::spawn_blocking(move || reranker.rerank(&query, &documents, top_n))
            .await
            .map_err(|err| ApiError::internal(format!("rerank task panicked: {err}")))?
            .map_err(|err| ApiError::internal(format!("rerank inference failed: {err}")))?;

    let elapsed_us = start.elapsed().as_micros() as u64;
    state.stats.record_rerank(total_tokens, elapsed_us);

    let results = ranked
        .into_iter()
        .map(|r| {
            let document = docs_for_response
                .as_ref()
                .and_then(|docs| docs.get(r.index))
                .map(|text| RerankDocument { text: text.clone() });
            RerankItem {
                index: r.index,
                relevance_score: r.score,
                document,
            }
        })
        .collect();

    Ok(Json(RerankResponse {
        id: next_rerank_id(),
        model: model_name,
        results,
        usage: RerankUsage { total_tokens },
    }))
}

fn default_search_top_k() -> usize {
    8
}

fn default_search_use_rerank() -> bool {
    true
}

/// Hybrid workspace search request payload.
#[derive(Debug, Clone, Deserialize)]
pub struct SearchRequest {
    pub query: String,
    #[serde(default)]
    pub path: Option<String>,
    #[serde(default = "default_search_top_k")]
    pub top_k: usize,
    #[serde(default = "default_search_use_rerank")]
    pub use_rerank: bool,
}

fn contains_cjk(s: &str) -> bool {
    s.chars().any(|c| {
        matches!(
            c as u32,
            0x3040..=0x309F // Hiragana
                | 0x30A0..=0x30FF // Katakana
                | 0x3400..=0x4DBF // CJK Unified Ideographs Extension A
                | 0x4E00..=0x9FFF // CJK Unified Ideographs
                | 0xAC00..=0xD7AF // Hangul Syllables
                | 0xF900..=0xFAFF // CJK Compatibility Ideographs
        )
    })
}

fn cjk_english_model_warning(query: &str, model_name: &str) -> Option<String> {
    if contains_cjk(query) && model_name.to_ascii_lowercase().contains("-en-") {
        Some(format!(
            "Query contains CJK characters, but the loaded embedding model '{model_name}' is English-only. Consider switching to 'paraphrase-multilingual-minilm' or 'qwen3-embedding-0.6b-int8'."
        ))
    } else {
        None
    }
}

#[derive(Debug, Serialize)]
struct SearchResponse {
    query: String,
    path: String,
    used_rerank: bool,
    elapsed_ms: f64,
    count: usize,
    hits: Vec<SearchHit>,
    #[serde(skip_serializing_if = "Option::is_none")]
    warning: Option<String>,
}

async fn search_handler(
    State(state): State<Arc<AppState>>,
    ApiJson(req): ApiJson<SearchRequest>,
) -> Result<Json<SearchResponse>, ApiError> {
    if state.embedder.is_none() && state.stateful_embedder.is_some() {
        return Err(ApiError::bad_request(
            "workspace /v1/search requires a standard bucketed embedder; stateful embedder supports POST /v1/embeddings only",
        ));
    }

    let workspace = state
        .resolve_allowed_workspace(req.path.as_deref())
        .map_err(ApiError::bad_request)?;

    let embedder = state
        .embedder
        .clone()
        .ok_or_else(|| ApiError::service_unavailable("no embedding model is loaded"))?;

    let top_k = req.top_k.max(1);
    let use_rerank = req.use_rerank;
    let reranker = if use_rerank {
        state.reranker.clone()
    } else {
        None
    };
    let used_rerank = reranker.is_some();

    let query = req.query;
    let warning = cjk_english_model_warning(&query, &embedder.manifest().name);
    let query_for_task = query.clone();
    let workspace_for_task = workspace.clone();
    let start = Instant::now();
    let state_for_task = Arc::clone(&state);
    let hits = tokio::task::spawn_blocking(move || -> Result<Vec<SearchHit>> {
        let store = state_for_task.get_or_open_index_store(&workspace_for_task)?;
        let opts = SearchOptions { top_k, use_rerank };
        store.search(&query_for_task, &embedder, reranker.as_deref(), &opts)
    })
    .await
    .map_err(|err| ApiError::internal(format!("search task panicked: {err}")))?
    .map_err(|err| ApiError::internal(format!("search failed: {err}")))?;

    let elapsed = start.elapsed();
    state
        .stats
        .requests_served
        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    state.stats.total_latency_us.fetch_add(
        elapsed.as_micros() as u64,
        std::sync::atomic::Ordering::Relaxed,
    );
    let elapsed_ms = elapsed.as_secs_f64() * 1000.0;
    let count = hits.len();

    Ok(Json(SearchResponse {
        query,
        path: workspace.display().to_string(),
        used_rerank,
        elapsed_ms,
        count,
        hits,
        warning,
    }))
}

async fn mcp_handler(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    if !state.http_mcp_enabled {
        return ApiError::forbidden(
            "HTTP /mcp endpoint is disabled by default; use stdio (`ane-sidecar mcp`) or restart with `serve --enable-http-mcp --auth-token <token>`",
        )
        .into_response();
    }

    let Some(expected_token) = state.auth_token.as_deref() else {
        return ApiError::forbidden(
            "HTTP /mcp requires an authentication token; pass --auth-token <token> or set ANE_SIDECAR_API_TOKEN",
        )
        .into_response();
    };

    let provided_token = headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| {
            let (scheme, token) = v.split_once(' ')?;
            if scheme.eq_ignore_ascii_case("bearer") {
                Some(token.trim())
            } else {
                None
            }
        });

    match provided_token {
        Some(token)
            if !token.is_empty()
                && constant_time_eq(token.as_bytes(), expected_token.as_bytes()) => {}
        _ => {
            return ApiError::unauthorized("missing or invalid Bearer token for HTTP /mcp")
                .into_response();
        }
    }

    let payload = match serde_json::from_slice::<serde_json::Value>(&body) {
        Ok(val) => val,
        Err(err) => {
            let err_resp = serde_json::json!({
                "jsonrpc": "2.0",
                "id": null,
                "error": {
                    "code": -32700,
                    "message": format!("Parse error: {err}")
                }
            });
            return (StatusCode::BAD_REQUEST, Json(err_resp)).into_response();
        }
    };

    match handle_jsonrpc_message(payload, &state).await {
        Some(resp) => (StatusCode::OK, Json(resp)).into_response(),
        None => StatusCode::ACCEPTED.into_response(),
    }
}

#[derive(Debug, Serialize)]
struct AuditResponse {
    embedder: Option<ComputePlanReport>,
    reranker: Option<ComputePlanReport>,
}

async fn audit_handler(
    State(state): State<Arc<AppState>>,
) -> Result<Json<AuditResponse>, ApiError> {
    let embedder = state
        .get_or_compute_embed_audit()
        .await
        .map_err(|err| ApiError::internal(format!("embedder MLComputePlan audit failed: {err}")))?;
    let reranker = state
        .get_or_compute_rerank_audit()
        .await
        .map_err(|err| ApiError::internal(format!("reranker MLComputePlan audit failed: {err}")))?;

    Ok(Json(AuditResponse { embedder, reranker }))
}

#[derive(Debug, Serialize)]
struct StatsResponse {
    requests_served: u64,
    embed_requests: u64,
    rerank_requests: u64,
    total_tokens_embedded: u64,
    total_tokens_reranked: u64,
    avg_latency_ms: f64,
    uptime_secs: f64,
    chip: ChipProfile,
    gpu: GpuSnapshot,
    thermal_state: ThermalState,
    batcher: BatcherStatsSnapshot,
    embed_kernel_dispatches: BTreeMap<String, u64>,
}

async fn stats_handler(State(state): State<Arc<AppState>>) -> Json<StatsResponse> {
    let snap = state.stats.snapshot();
    let batcher = state.batcher_stats();
    let embed_kernel_dispatches = state
        .embedder
        .as_ref()
        .map(|e| e.kernel_dispatch_counts())
        .unwrap_or_default();
    let gpu = match state.current_gpu_snapshot_stale_fast() {
        Some(cached) => cached,
        None => {
            let gpu_state = Arc::clone(&state);
            tokio::task::spawn_blocking(move || gpu_state.current_gpu_snapshot())
                .await
                .unwrap_or_default()
        }
    };

    Json(StatsResponse {
        requests_served: snap.requests_served,
        embed_requests: snap.embed_requests,
        rerank_requests: snap.rerank_requests,
        total_tokens_embedded: snap.total_tokens_embedded,
        total_tokens_reranked: snap.total_tokens_reranked,
        avg_latency_ms: snap.avg_latency_ms,
        uptime_secs: state.uptime_secs(),
        chip: detect_chip_profile().clone(),
        gpu,
        thermal_state: current_thermal_state(),
        batcher,
        embed_kernel_dispatches,
    })
}

async fn not_found_handler() -> ApiError {
    ApiError::not_found("endpoint not found")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deserialize_embedding_request_single_and_batch() {
        let single_json = r#"{"input": "hello world", "model": "bge-small-en-v1.5"}"#;
        let single: EmbeddingRequest = serde_json::from_str(single_json).unwrap();
        assert_eq!(single.input, EmbeddingInput::Single("hello world".into()));
        assert_eq!(single.model.as_deref(), Some("bge-small-en-v1.5"));
        assert_eq!(single.input.into_vec(), vec!["hello world".to_string()]);

        let batch_json = r#"{"input": ["first", "second"], "encoding_format": "float"}"#;
        let batch: EmbeddingRequest = serde_json::from_str(batch_json).unwrap();
        assert_eq!(
            batch.input,
            EmbeddingInput::Batch(vec!["first".into(), "second".into()])
        );
        assert_eq!(batch.encoding_format.as_deref(), Some("float"));
        assert_eq!(
            batch.input.into_vec(),
            vec!["first".to_string(), "second".to_string()]
        );

        let empty_json = r#"{"input": ""}"#;
        let empty: EmbeddingRequest = serde_json::from_str(empty_json).unwrap();
        assert_eq!(empty.input, EmbeddingInput::Single(String::new()));
        assert_eq!(empty.dimensions, None);
    }

    #[test]
    fn matryoshka_truncation_and_normalization() {
        let vec = vec![3.0_f32, 4.0, 12.0, 84.0];
        let truncated = apply_dimensions(vec.clone(), Some(2)).unwrap();
        assert_eq!(truncated.len(), 2);
        assert!((truncated[0] - 0.6).abs() < 1e-6);
        assert!((truncated[1] - 0.8).abs() < 1e-6);
        let norm: f32 = truncated.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-6);

        let untouched = apply_dimensions(vec.clone(), None).unwrap();
        assert_eq!(untouched, vec);

        assert!(apply_dimensions(vec.clone(), Some(0)).is_err());
        assert!(apply_dimensions(vec, Some(5)).is_err());
    }

    #[test]
    fn base64_encoding_matches_rfc4648_and_f32_le() {
        assert_eq!(encode_base64(b""), "");
        assert_eq!(encode_base64(b"f"), "Zg==");
        assert_eq!(encode_base64(b"fo"), "Zm8=");
        assert_eq!(encode_base64(b"foo"), "Zm9v");
        assert_eq!(encode_base64(b"foobar"), "Zm9vYmFy");

        // Verify 1.0_f32 (LE: 0x00, 0x00, 0x80, 0x3f) -> "AACAPw=="
        let b64 = f32_slice_to_base64(&[1.0_f32]);
        assert_eq!(b64, "AACAPw==");

        // Check EmbeddingEncoding parsing
        assert_eq!(
            EmbeddingEncoding::parse(None).unwrap(),
            EmbeddingEncoding::Float
        );
        assert_eq!(
            EmbeddingEncoding::parse(Some("float")).unwrap(),
            EmbeddingEncoding::Float
        );
        assert_eq!(
            EmbeddingEncoding::parse(Some("BASE64")).unwrap(),
            EmbeddingEncoding::Base64
        );
        assert!(EmbeddingEncoding::parse(Some("int8")).is_err());
    }

    #[tokio::test]
    async fn post_mcp_handles_requests_notifications_and_parse_errors() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let state = Arc::new(
            AppState::new(None, None, None).with_http_mcp(true, Some("test-token".to_string())),
        );
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let app = build_router(state);
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        async fn post_raw(addr: std::net::SocketAddr, body: &str) -> (u16, String) {
            let mut stream = tokio::net::TcpStream::connect(addr).await.unwrap();
            let req = format!(
                "POST /mcp HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer test-token\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            stream.write_all(req.as_bytes()).await.unwrap();
            let mut raw = String::new();
            stream.read_to_string(&mut raw).await.unwrap();
            let (head, resp_body) = raw.split_once("\r\n\r\n").unwrap();
            let status: u16 = head
                .lines()
                .next()
                .unwrap()
                .split_whitespace()
                .nth(1)
                .unwrap()
                .parse()
                .unwrap();
            (status, resp_body.to_string())
        }

        // Request -> 200 OK JSON-RPC response
        let (status, body) =
            post_raw(addr, r#"{"jsonrpc":"2.0","id":7,"method":"tools/list"}"#).await;
        assert_eq!(status, 200);
        let json: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(json["id"], 7);
        assert_eq!(json["result"]["tools"].as_array().unwrap().len(), 11);

        // Notification -> 202 Accepted with empty body
        let (status, body) = post_raw(
            addr,
            r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#,
        )
        .await;
        assert_eq!(status, 202);
        assert!(body.is_empty());

        // Malformed JSON -> 400 Bad Request with -32700
        let (status, body) = post_raw(addr, "{not-json").await;
        assert_eq!(status, 400);
        let json: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(json["error"]["code"], -32700);

        server.abort();
    }

    #[test]
    fn deserialize_rerank_request_defaults() {
        let raw = r#"{"query": "rust async", "documents": ["a", "b"]}"#;
        let req: RerankRequest = serde_json::from_str(raw).unwrap();
        assert_eq!(req.query, "rust async");
        assert_eq!(req.documents, vec!["a", "b"]);
        assert_eq!(req.top_n, None);
        assert!(!req.return_documents);
    }

    #[test]
    fn catalog_entries_mark_installed_models() {
        let mut installed = HashSet::new();
        installed.insert("bge-small-en-v1.5".to_string());

        let entries = build_catalog_entries(&installed);
        assert!(!entries.is_empty());

        let bge = entries
            .iter()
            .find(|e| e.name == "bge-small-en-v1.5")
            .expect("catalog should include bge-small-en-v1.5");
        assert!(bge.installed);

        let reranker = entries
            .iter()
            .find(|e| e.name == "ms-marco-minilm-l6")
            .expect("catalog should include ms-marco-minilm-l6");
        assert!(!reranker.installed);
    }

    #[tokio::test]
    async fn health_stats_and_catalog_endpoints_include_chip_and_schema() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let state = Arc::new(AppState::new(None, None, None));
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let app = build_router(state);
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        async fn get_raw(addr: std::net::SocketAddr, path: &str) -> (u16, String) {
            let mut stream = tokio::net::TcpStream::connect(addr).await.unwrap();
            let req =
                format!("GET {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
            stream.write_all(req.as_bytes()).await.unwrap();
            let mut raw = String::new();
            stream.read_to_string(&mut raw).await.unwrap();
            let (head, resp_body) = raw.split_once("\r\n\r\n").unwrap();
            let status: u16 = head
                .lines()
                .next()
                .unwrap()
                .split_whitespace()
                .nth(1)
                .unwrap()
                .parse()
                .unwrap();
            (status, resp_body.to_string())
        }

        let (status, body) = get_raw(addr, "/health").await;
        assert_eq!(status, 200);
        let health: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(health["status"], "ok");
        assert!(health["chip"]["chip_name"].is_string());
        assert!(health["chip"]["recommended_pool_size"].is_u64());

        let (status, body) = get_raw(addr, "/v1/stats").await;
        assert_eq!(status, 200);
        let stats: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert!(stats["chip"]["chip_name"].is_string());
        assert!(stats["chip"]["memory_gb"].is_u64());
        assert_eq!(stats["chip"], health["chip"]);
        assert!(stats["batcher"]["batches_executed"].is_u64());
        assert!(stats["batcher"]["coalesced_items"].is_u64());
        assert!(stats["batcher"]["avg_batch_size"].is_f64());
        assert!(stats["batcher"]["max_batch_seen"].is_u64());
        assert!(stats["batcher"]["wait_window_ms"].is_f64());

        let (status, body) = get_raw(addr, "/v1/catalog").await;
        assert_eq!(status, 200);
        let catalog: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(catalog["object"], "list");
        let data = catalog["data"].as_array().unwrap();
        assert_eq!(data.len(), model_catalog().len());
        for item in data {
            for field in [
                "name",
                "hf_id",
                "kind",
                "dim",
                "max_length",
                "quantize",
                "approx_size_mb",
                "description",
                "installed",
            ] {
                assert!(
                    item.get(field).is_some(),
                    "missing field '{field}' in catalog item: {item}"
                );
            }
            assert!(item["installed"].is_boolean());
        }

        server.abort();
    }

    #[test]
    fn host_and_origin_validators_accept_only_loopback() {
        assert!(is_allowed_localhost_host("127.0.0.1"));
        assert!(is_allowed_localhost_host("127.0.0.1:8765"));
        assert!(is_allowed_localhost_host("localhost"));
        assert!(is_allowed_localhost_host("LOCALHOST:3000"));
        assert!(is_allowed_localhost_host("[::1]"));
        assert!(is_allowed_localhost_host("[::1]:8765"));

        assert!(!is_allowed_localhost_host(""));
        assert!(!is_allowed_localhost_host("evil.com"));
        assert!(!is_allowed_localhost_host("evil.com:8765"));
        assert!(!is_allowed_localhost_host("localhost.evil.com"));
        assert!(!is_allowed_localhost_host("127.0.0.1.evil.com"));
        assert!(!is_allowed_localhost_host("127.0.0.1:abc"));
        assert!(!is_allowed_localhost_host("[::1]:abc"));
        assert!(!is_allowed_localhost_host("[::1]extra"));

        assert!(is_allowed_localhost_origin("http://127.0.0.1"));
        assert!(is_allowed_localhost_origin("http://127.0.0.1:3000"));
        assert!(is_allowed_localhost_origin("http://localhost"));
        assert!(is_allowed_localhost_origin("http://localhost:5173"));
        assert!(is_allowed_localhost_origin("http://[::1]"));
        assert!(is_allowed_localhost_origin("http://[::1]:8765"));

        assert!(!is_allowed_localhost_origin("null"));
        assert!(!is_allowed_localhost_origin("https://evil.com"));
        assert!(!is_allowed_localhost_origin("http://evil.com"));
        assert!(!is_allowed_localhost_origin("https://localhost:3000"));
        assert!(!is_allowed_localhost_origin("http://localhost:3000/path"));
        assert!(!is_allowed_localhost_origin("http://127.0.0.1@evil.com"));
    }

    #[test]
    fn cjk_detection_and_english_model_warning() {
        assert!(contains_cjk("你好世界"));
        assert!(contains_cjk("rust 异步编程"));
        assert!(contains_cjk("こんにちは"));
        assert!(contains_cjk("안녕하세요"));
        assert!(contains_cjk("中文ExtA 㐀"));
        assert!(!contains_cjk("hello world"));
        assert!(!contains_cjk("rust async tokio 123"));

        let warn = cjk_english_model_warning("中文查询", "bge-small-en-v1.5");
        assert!(warn.is_some());
        let msg = warn.unwrap();
        assert!(msg.contains("paraphrase-multilingual-minilm"));
        assert!(msg.contains("qwen3-embedding-0.6b-int8"));

        assert!(cjk_english_model_warning("english query", "bge-small-en-v1.5").is_none());
        assert!(cjk_english_model_warning("中文查询", "paraphrase-multilingual-minilm").is_none());
        assert!(cjk_english_model_warning("中文查询", "qwen3-embedding-0.6b-int8").is_none());
    }

    #[test]
    fn gpu_telemetry_cache_fast_hit_after_sample() {
        let state = AppState::new(None, None, None);
        assert!(state.current_gpu_snapshot_cached_fast().is_none());
        let _ = state.current_gpu_snapshot();
        let fast = state.current_gpu_snapshot_cached_fast();
        assert!(
            fast.is_some(),
            "expected warm cache hit immediately after current_gpu_snapshot()"
        );
    }

    #[test]
    fn constant_time_eq_checks_equality_and_length() {
        assert!(constant_time_eq(b"secret-token", b"secret-token"));
        assert!(!constant_time_eq(b"secret-token", b"secret-tokeN"));
        assert!(!constant_time_eq(b"secret", b"secret-token"));
        let a = vec![b'x'; 300];
        let b = vec![b'x'; 44]; // diff = 256
        assert!(!constant_time_eq(&a, &b));
    }

    #[test]
    fn stateful_http_limits_reject_oversized_batch_or_input() {
        let ok_batch = vec!["hello".to_string(); MAX_STATEFUL_HTTP_BATCH];
        assert!(validate_stateful_http_inputs(&ok_batch).is_ok());

        let too_many = vec!["x".to_string(); MAX_STATEFUL_HTTP_BATCH + 1];
        let err = validate_stateful_http_inputs(&too_many).unwrap_err();
        assert!(err.contains("at most"));

        let too_long = vec!["a".repeat(MAX_STATEFUL_HTTP_BYTES + 1)];
        let err = validate_stateful_http_inputs(&too_long).unwrap_err();
        assert!(err.contains("exceeds stateful HTTP limit"));
    }

    #[test]
    fn stateful_queue_limiter_rejects_when_full_and_recovers() {
        let state = AppState::new(None, None, None);
        let mut permits = Vec::new();
        for _ in 0..crate::MAX_STATEFUL_HTTP_QUEUED {
            permits.push(
                state
                    .stateful_queue_limiter
                    .clone()
                    .try_acquire_owned()
                    .expect("permit should be available"),
            );
        }
        assert!(state
            .stateful_queue_limiter
            .clone()
            .try_acquire_owned()
            .is_err());

        drop(permits.pop());
        assert!(state
            .stateful_queue_limiter
            .clone()
            .try_acquire_owned()
            .is_ok());

        let resp = ApiError::too_many_requests("queue full").into_response();
        assert_eq!(resp.status(), StatusCode::TOO_MANY_REQUESTS);
    }
}
