//! Model Context Protocol (MCP) JSON-RPC 2.0 stdio server.
//!
//! CRITICAL: Never write logs or non-JSON-RPC output to stdout. Only single-line
//! JSON-RPC 2.0 messages are written to stdout; diagnostics must go to stderr.

use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result};
use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tracing::{debug, warn};

use ane_index::{default_db_path_for_workspace, IndexStore, SearchOptions};

use crate::AppState;

const DEFAULT_PROTOCOL_VERSION: &str = "2024-11-05";
const SERVER_NAME: &str = "ane-sidecar";
const SERVER_VERSION: &str = "0.1.0";

/// Run the MCP server loop over `stdin` / `stdout` using newline-delimited JSON-RPC 2.0.
pub async fn run_mcp_stdio(state: Arc<AppState>) -> Result<()> {
    let stdin = tokio::io::stdin();
    let mut stdout = tokio::io::stdout();
    let mut lines = BufReader::new(stdin).lines();

    while let Some(line) = lines.next_line().await.context("failed reading stdin")? {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }

        let response = match serde_json::from_str::<Value>(trimmed) {
            Ok(msg) => handle_jsonrpc_message(msg, &state).await,
            Err(err) => {
                warn!(error = %err, "received invalid JSON on MCP stdin");
                Some(jsonrpc_error(
                    Value::Null,
                    -32700,
                    format!("Parse error: {err}"),
                ))
            }
        };

        if let Some(resp) = response {
            let serialized = serde_json::to_string(&resp)
                .context("failed to serialize MCP JSON-RPC response")?;
            stdout
                .write_all(serialized.as_bytes())
                .await
                .context("failed writing response to stdout")?;
            stdout
                .write_all(b"\n")
                .await
                .context("failed writing newline to stdout")?;
            stdout.flush().await.context("failed flushing stdout")?;
        }
    }

    Ok(())
}

/// Process a single parsed JSON-RPC 2.0 message in memory.
///
/// Returns `None` for notifications (messages without an `id`, including `notifications/initialized`).
pub async fn handle_jsonrpc_message(msg: Value, state: &Arc<AppState>) -> Option<Value> {
    let Some(obj) = msg.as_object() else {
        return Some(jsonrpc_error(
            Value::Null,
            -32600,
            "Invalid Request: expected JSON object",
        ));
    };

    let Some(method) = obj.get("method").and_then(Value::as_str) else {
        let id = obj.get("id").cloned().unwrap_or(Value::Null);
        return Some(jsonrpc_error(
            id,
            -32600,
            "Invalid Request: missing string 'method'",
        ));
    };

    let id = obj.get("id").cloned();
    let params = obj.get("params").cloned().unwrap_or_else(|| json!({}));

    // Notifications carry no `id` and MUST NOT produce a response.
    let Some(id) = id else {
        debug!(method = method, "ignoring MCP notification");
        return None;
    };

    if method == "notifications/initialized" {
        return None;
    }

    let response = match method {
        "initialize" => {
            let protocol_version = params
                .get("protocolVersion")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
                .unwrap_or(DEFAULT_PROTOCOL_VERSION);

            jsonrpc_ok(
                id,
                json!({
                    "protocolVersion": protocol_version,
                    "capabilities": {
                        "tools": {}
                    },
                    "serverInfo": {
                        "name": SERVER_NAME,
                        "version": SERVER_VERSION
                    }
                }),
            )
        }
        "ping" => jsonrpc_ok(id, json!({})),
        "tools/list" => jsonrpc_ok(id, json!({ "tools": tool_definitions() })),
        "tools/call" => handle_tools_call(id, &params, state).await,
        other => jsonrpc_error(id, -32601, format!("Method not found: {other}")),
    };

    Some(response)
}

fn jsonrpc_ok(id: Value, result: Value) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "result": result
    })
}

fn jsonrpc_error(id: Value, code: i64, message: impl Into<String>) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": {
            "code": code,
            "message": message.into()
        }
    })
}

fn mcp_tool_text(text: impl Into<String>) -> Value {
    json!({
        "content": [
            {
                "type": "text",
                "text": text.into()
            }
        ]
    })
}

fn mcp_tool_error(message: impl Into<String>) -> Value {
    json!({
        "content": [
            {
                "type": "text",
                "text": message.into()
            }
        ],
        "isError": true
    })
}

fn tool_definitions() -> Vec<Value> {
    vec![
        json!({
            "name": "ane_search",
            "description": "Hybrid semantic + BM25 + ANE rerank search over local codebase/docs.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Natural language or code search query."
                    },
                    "path": {
                        "type": "string",
                        "description": "Optional workspace path to search (defaults to configured workspace or current directory)."
                    },
                    "top_k": {
                        "type": "integer",
                        "minimum": 1,
                        "default": 8,
                        "description": "Maximum number of ranked hits to return."
                    },
                    "use_rerank": {
                        "type": "boolean",
                        "default": true,
                        "description": "Whether to run ANE cross-encoder reranking on top candidates."
                    }
                },
                "required": ["query"]
            }
        }),
        json!({
            "name": "ane_index_path",
            "description": "Incrementally index a local directory on the Apple Neural Engine.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Directory path to index."
                    }
                },
                "required": ["path"]
            }
        }),
        json!({
            "name": "ane_rerank",
            "description": "Rerank candidate passages on the Apple Neural Engine.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Query string to score documents against."
                    },
                    "documents": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Candidate text passages to rerank."
                    },
                    "top_n": {
                        "type": "integer",
                        "minimum": 1,
                        "description": "Optional limit on returned top documents."
                    }
                },
                "required": ["query", "documents"]
            }
        }),
        json!({
            "name": "ane_status",
            "description": "Inspect loaded models, MLComputePlan ANE op coverage %, live GPU utilization %, and workspace index stats.",
            "inputSchema": {
                "type": "object",
                "properties": {}
            }
        }),
        json!({
            "name": "ane_audit",
            "description": "Return cached or fresh CoreML MLComputePlan JSON for loaded embedder and reranker models.",
            "inputSchema": {
                "type": "object",
                "properties": {}
            }
        }),
    ]
}

async fn handle_tools_call(id: Value, params: &Value, state: &Arc<AppState>) -> Value {
    let Some(tool_name) = params.get("name").and_then(Value::as_str) else {
        return jsonrpc_error(id, -32602, "Invalid params: missing string 'name'");
    };
    let args = params
        .get("arguments")
        .cloned()
        .unwrap_or_else(|| json!({}));

    let result = match tool_name {
        "ane_search" => match call_ane_search(&args, state).await {
            Ok(val) => val,
            Err(msg) => return jsonrpc_error(id, -32602, msg),
        },
        "ane_index_path" => match call_ane_index_path(&args, state).await {
            Ok(val) => val,
            Err(msg) => return jsonrpc_error(id, -32602, msg),
        },
        "ane_rerank" => match call_ane_rerank(&args, state).await {
            Ok(val) => val,
            Err(msg) => return jsonrpc_error(id, -32602, msg),
        },
        "ane_status" => call_ane_status(state).await,
        "ane_audit" => call_ane_audit(state).await,
        other => mcp_tool_error(format!("unknown tool: {other}")),
    };

    jsonrpc_ok(id, result)
}

async fn call_ane_search(
    args: &Value,
    state: &Arc<AppState>,
) -> std::result::Result<Value, String> {
    let query = args
        .get("query")
        .and_then(Value::as_str)
        .ok_or_else(|| "Invalid params: missing required string argument 'query'".to_string())?
        .to_string();

    let workspace = state.resolve_allowed_workspace(args.get("path").and_then(Value::as_str))?;

    let Some(embedder) = state.embedder.clone() else {
        return Ok(mcp_tool_error("no embedding model is loaded"));
    };

    let top_k = args
        .get("top_k")
        .and_then(Value::as_u64)
        .map(|n| n as usize)
        .unwrap_or(8)
        .max(1);
    let use_rerank = args
        .get("use_rerank")
        .and_then(Value::as_bool)
        .unwrap_or(true);

    let reranker = if use_rerank {
        state.reranker.clone()
    } else {
        None
    };

    let workspace_for_task = workspace.clone();
    let query_for_task = query.clone();
    let outcome = tokio::task::spawn_blocking(move || -> Result<Value> {
        let store = IndexStore::open_for_workspace(&workspace_for_task)?;
        let opts = SearchOptions { top_k, use_rerank };
        let hits = store.search(&query_for_task, &embedder, reranker.as_deref(), &opts)?;
        Ok(json!({
            "query": query_for_task,
            "path": workspace_for_task.display().to_string(),
            "count": hits.len(),
            "hits": hits
        }))
    })
    .await;

    Ok(match outcome {
        Ok(Ok(payload)) => match serde_json::to_string_pretty(&payload) {
            Ok(text) => mcp_tool_text(text),
            Err(err) => mcp_tool_error(format!("failed to format search results: {err}")),
        },
        Ok(Err(err)) => mcp_tool_error(format!("search failed: {err}")),
        Err(err) => mcp_tool_error(format!("search task panicked: {err}")),
    })
}

async fn call_ane_index_path(
    args: &Value,
    state: &Arc<AppState>,
) -> std::result::Result<Value, String> {
    let path_str = args
        .get("path")
        .and_then(Value::as_str)
        .ok_or_else(|| "Invalid params: missing required string argument 'path'".to_string())?;

    let root = state.resolve_allowed_workspace(Some(path_str))?;

    let Some(embedder) = state.embedder.clone() else {
        return Ok(mcp_tool_error("no embedding model is loaded"));
    };

    let root_for_task = root.clone();

    let outcome = tokio::task::spawn_blocking(move || -> Result<Value> {
        let store = IndexStore::open_for_workspace(&root_for_task)?;
        let stats = store.index_workspace(&root_for_task, &embedder)?;
        Ok(json!({
            "path": root_for_task.display().to_string(),
            "stats": stats
        }))
    })
    .await;

    Ok(match outcome {
        Ok(Ok(payload)) => match serde_json::to_string_pretty(&payload) {
            Ok(text) => mcp_tool_text(text),
            Err(err) => mcp_tool_error(format!("failed to format index stats: {err}")),
        },
        Ok(Err(err)) => mcp_tool_error(format!("indexing failed: {err}")),
        Err(err) => mcp_tool_error(format!("indexing task panicked: {err}")),
    })
}

async fn call_ane_rerank(
    args: &Value,
    state: &Arc<AppState>,
) -> std::result::Result<Value, String> {
    let query = args
        .get("query")
        .and_then(Value::as_str)
        .ok_or_else(|| "Invalid params: missing required string argument 'query'".to_string())?
        .to_string();

    let docs_val = args
        .get("documents")
        .and_then(Value::as_array)
        .ok_or_else(|| "Invalid params: missing required array argument 'documents'".to_string())?;
    let mut documents = Vec::with_capacity(docs_val.len());
    for item in docs_val {
        let text = item.as_str().ok_or_else(|| {
            "Invalid params: all entries in 'documents' must be strings".to_string()
        })?;
        documents.push(text.to_string());
    }

    let Some(reranker) = state.reranker.clone() else {
        return Ok(mcp_tool_error("no reranker model is loaded"));
    };

    let top_n = args
        .get("top_n")
        .and_then(Value::as_u64)
        .map(|n| n as usize);

    let model_name = reranker.manifest().name.clone();
    let docs_copy = documents.clone();
    let start = Instant::now();
    let outcome =
        tokio::task::spawn_blocking(move || reranker.rerank(&query, &documents, top_n)).await;

    Ok(match outcome {
        Ok(Ok((ranked, total_tokens))) => {
            state
                .stats
                .record_rerank(total_tokens, start.elapsed().as_micros() as u64);
            let results: Vec<Value> = ranked
                .into_iter()
                .map(|r| {
                    json!({
                        "index": r.index,
                        "relevance_score": r.score,
                        "raw_logit": r.raw_logit,
                        "document": docs_copy.get(r.index).cloned().unwrap_or_default()
                    })
                })
                .collect();
            let payload = json!({
                "model": model_name,
                "results": results,
                "usage": { "total_tokens": total_tokens }
            });
            match serde_json::to_string_pretty(&payload) {
                Ok(text) => mcp_tool_text(text),
                Err(err) => mcp_tool_error(format!("failed to format rerank results: {err}")),
            }
        }
        Ok(Err(err)) => mcp_tool_error(format!("rerank failed: {err}")),
        Err(err) => mcp_tool_error(format!("rerank task panicked: {err}")),
    })
}

async fn call_ane_audit(state: &Arc<AppState>) -> Value {
    let embedder = match state.get_or_compute_embed_audit().await {
        Ok(report) => report,
        Err(err) => {
            return mcp_tool_error(format!("embedder MLComputePlan audit failed: {err}"));
        }
    };
    let reranker = match state.get_or_compute_rerank_audit().await {
        Ok(report) => report,
        Err(err) => {
            return mcp_tool_error(format!("reranker MLComputePlan audit failed: {err}"));
        }
    };

    let payload = json!({
        "embedder": embedder,
        "reranker": reranker
    });

    match serde_json::to_string_pretty(&payload) {
        Ok(text) => mcp_tool_text(text),
        Err(err) => mcp_tool_error(format!("failed to serialize audit report: {err}")),
    }
}

async fn call_ane_status(state: &Arc<AppState>) -> Value {
    let embed_audit = match state.get_or_compute_embed_audit().await {
        Ok(r) => r,
        Err(err) => {
            warn!(error = %err, "embedder audit failed during ane_status");
            None
        }
    };
    let rerank_audit = match state.get_or_compute_rerank_audit().await {
        Ok(r) => r,
        Err(err) => {
            warn!(error = %err, "reranker audit failed during ane_status");
            None
        }
    };

    let gpu_state = Arc::clone(state);
    let gpu = tokio::task::spawn_blocking(move || gpu_state.current_gpu_snapshot())
        .await
        .unwrap_or_default();

    let workspace = state.default_workspace.clone();
    let index_stats = match workspace.clone() {
        Some(ws) => tokio::task::spawn_blocking(move || -> Option<Value> {
            let db_path = default_db_path_for_workspace(&ws);
            if !db_path.exists() {
                return None;
            }
            let store = IndexStore::open(&db_path).ok()?;
            let stats = store.stats().ok()?;
            serde_json::to_value(stats).ok()
        })
        .await
        .unwrap_or(None),
        None => None,
    };

    let payload = json!({
        "device": "Apple Neural Engine",
        "compute_target": state.compute_target_name(),
        "uptime_secs": state.uptime_secs(),
        "models": {
            "embedder": state.embedder.as_ref().map(|m| json!({
                "name": m.manifest().name,
                "hf_id": m.manifest().hf_id,
                "dim": m.manifest().dim,
                "buckets": m.manifest().buckets,
                "compute_target": m.compute_target().to_string(),
                "ane_op_pct": embed_audit.as_ref().map(|a| a.ane_op_pct),
                "compute_plan": embed_audit
            })),
            "reranker": state.reranker.as_ref().map(|m| json!({
                "name": m.manifest().name,
                "hf_id": m.manifest().hf_id,
                "buckets": m.manifest().buckets,
                "compute_target": m.compute_target().to_string(),
                "ane_op_pct": rerank_audit.as_ref().map(|a| a.ane_op_pct),
                "compute_plan": rerank_audit
            }))
        },
        "gpu": gpu,
        "stats": state.stats.snapshot(),
        "workspace": workspace.map(|p| p.display().to_string()),
        "index_stats": index_stats
    });

    match serde_json::to_string_pretty(&payload) {
        Ok(text) => mcp_tool_text(text),
        Err(err) => mcp_tool_error(format!("failed to serialize status: {err}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn empty_state() -> Arc<AppState> {
        Arc::new(AppState::new(None, None, None))
    }

    #[tokio::test]
    async fn initialize_echoes_protocol_version_and_advertises_tools() {
        let state = empty_state();
        let req = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": { "protocolVersion": "2025-03-26" }
        });
        let resp = handle_jsonrpc_message(req, &state).await.unwrap();
        assert_eq!(resp["jsonrpc"], "2.0");
        assert_eq!(resp["id"], 1);
        assert_eq!(resp["result"]["protocolVersion"], "2025-03-26");
        assert_eq!(resp["result"]["serverInfo"]["name"], "ane-sidecar");
        assert!(resp["result"]["capabilities"]["tools"].is_object());

        let req_default = json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "initialize"
        });
        let resp_default = handle_jsonrpc_message(req_default, &state).await.unwrap();
        assert_eq!(
            resp_default["result"]["protocolVersion"],
            DEFAULT_PROTOCOL_VERSION
        );
    }

    #[tokio::test]
    async fn notifications_produce_no_response() {
        let state = empty_state();
        let notif = json!({
            "jsonrpc": "2.0",
            "method": "notifications/initialized"
        });
        assert!(handle_jsonrpc_message(notif, &state).await.is_none());

        let other_notif = json!({
            "jsonrpc": "2.0",
            "method": "notifications/cancelled",
            "params": { "requestId": 1 }
        });
        assert!(handle_jsonrpc_message(other_notif, &state).await.is_none());
    }

    #[tokio::test]
    async fn ping_returns_empty_object() {
        let state = empty_state();
        let req = json!({
            "jsonrpc": "2.0",
            "id": "ping-1",
            "method": "ping"
        });
        let resp = handle_jsonrpc_message(req, &state).await.unwrap();
        assert_eq!(resp["id"], "ping-1");
        assert_eq!(resp["result"], json!({}));
    }

    #[tokio::test]
    async fn tools_list_exposes_expected_five_tools() {
        let state = empty_state();
        let req = json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/list"
        });
        let resp = handle_jsonrpc_message(req, &state).await.unwrap();
        let tools = resp["result"]["tools"].as_array().unwrap();
        let names: Vec<&str> = tools.iter().map(|t| t["name"].as_str().unwrap()).collect();
        assert_eq!(
            names,
            vec![
                "ane_search",
                "ane_index_path",
                "ane_rerank",
                "ane_status",
                "ane_audit"
            ]
        );
        for tool in tools {
            assert!(tool["inputSchema"].is_object());
        }
    }

    #[tokio::test]
    async fn missing_required_tool_params_return_invalid_params() {
        let state = empty_state();
        for (id, name, args) in [
            (20, "ane_search", json!({})),
            (21, "ane_index_path", json!({})),
            (22, "ane_rerank", json!({ "query": "hello" })),
            (23, "ane_rerank", json!({ "documents": ["a"] })),
            (
                24,
                "ane_rerank",
                json!({ "query": "hello", "documents": [123] }),
            ),
        ] {
            let req = json!({
                "jsonrpc": "2.0",
                "id": id,
                "method": "tools/call",
                "params": { "name": name, "arguments": args }
            });
            let resp = handle_jsonrpc_message(req, &state).await.unwrap();
            assert_eq!(resp["id"], id);
            assert_eq!(resp["error"]["code"], -32602, "tool={name}");
        }
    }

    #[tokio::test]
    async fn ane_audit_returns_json_with_null_models_when_unloaded() {
        let state = empty_state();
        let req = json!({
            "jsonrpc": "2.0",
            "id": 30,
            "method": "tools/call",
            "params": { "name": "ane_audit", "arguments": {} }
        });
        let resp = handle_jsonrpc_message(req, &state).await.unwrap();
        assert_eq!(resp["id"], 30);
        assert!(resp["result"]["isError"].is_null());
        let text = resp["result"]["content"][0]["text"].as_str().unwrap();
        let parsed: Value = serde_json::from_str(text).unwrap();
        assert_eq!(parsed, json!({ "embedder": null, "reranker": null }));
    }

    #[tokio::test]
    async fn unknown_method_returns_method_not_found() {
        let state = empty_state();
        let req = json!({
            "jsonrpc": "2.0",
            "id": 9,
            "method": "nonexistent/method"
        });
        let resp = handle_jsonrpc_message(req, &state).await.unwrap();
        assert_eq!(resp["error"]["code"], -32601);
        assert_eq!(resp["id"], 9);
    }

    #[tokio::test]
    async fn tool_call_without_loaded_models_returns_is_error() {
        let state = Arc::new(AppState::new(
            None,
            None,
            Some(std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))),
        ));
        let req = json!({
            "jsonrpc": "2.0",
            "id": 10,
            "method": "tools/call",
            "params": {
                "name": "ane_search",
                "arguments": { "query": "hello" }
            }
        });
        let resp = handle_jsonrpc_message(req, &state).await.unwrap();
        assert_eq!(resp["result"]["isError"], true);
    }

    #[tokio::test]
    async fn sandbox_rejects_paths_outside_allowed_roots() {
        let allowed =
            std::env::temp_dir().join(format!("ane-mcp-sandbox-test-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&allowed);
        let state = Arc::new(AppState::new(None, None, Some(allowed.clone())));

        let outside = allowed.join("..").display().to_string();
        for (id, tool, args) in [
            (
                100,
                "ane_search",
                json!({ "query": "secret", "path": "/etc" }),
            ),
            (
                101,
                "ane_search",
                json!({ "query": "traversal", "path": outside }),
            ),
            (102, "ane_index_path", json!({ "path": "/etc" })),
            (103, "ane_index_path", json!({ "path": outside })),
        ] {
            let req = json!({
                "jsonrpc": "2.0",
                "id": id,
                "method": "tools/call",
                "params": { "name": tool, "arguments": args }
            });
            let resp = handle_jsonrpc_message(req, &state).await.unwrap();
            assert_eq!(
                resp["error"]["code"], -32602,
                "expected -32602 for {tool} with args={args}: {resp}"
            );
        }

        let _ = std::fs::remove_dir_all(&allowed);
    }
}
