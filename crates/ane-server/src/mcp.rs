//! Model Context Protocol (MCP) JSON-RPC 2.0 stdio server.
//!
//! CRITICAL: Never write logs or non-JSON-RPC output to stdout. Only single-line
//! JSON-RPC 2.0 messages are written to stdout; diagnostics must go to stderr.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tracing::{debug, info, warn};

use ane_index::{
    default_db_path_for_workspace, pack_context, ForgetFilter, RecallOptions, RememberOptions,
    SearchFilters, SearchOptions,
};

use crate::AppState;

const DEFAULT_PROTOCOL_VERSION: &str = "2024-11-05";
const SERVER_NAME: &str = "ane-sidecar";
const SERVER_VERSION: &str = "0.1.0";
const REGISTER_WORKSPACE_METHOD: &str = "ane/register_workspace";

/// Default Unix domain socket path for the shared local `ane-sidecar` daemon.
pub fn default_daemon_socket_path() -> PathBuf {
    if let Some(raw) = std::env::var_os("ANE_SIDECAR_DAEMON_SOCK") {
        let p = PathBuf::from(raw);
        if !p.as_os_str().is_empty() {
            return p;
        }
    }
    let home = std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."));
    home.join(".ane-sidecar").join("daemon.sock")
}

/// Metadata written next to `daemon.sock` (`daemon.json`) for port/PID discovery.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DaemonMetadata {
    pub pid: u32,
    pub socket: String,
    pub http_addr: String,
    pub dashboard_url: String,
    pub embed_model: Option<String>,
    pub rerank_model: Option<String>,
    pub started_at_unix: i64,
}

/// Default metadata path sibling to `sock_path` (e.g. `~/.ane-sidecar/daemon.json`).
pub fn default_daemon_meta_path(sock_path: &Path) -> PathBuf {
    let mut name = sock_path
        .file_stem()
        .map(|s| s.to_os_string())
        .unwrap_or_else(|| std::ffi::OsString::from("daemon"));
    name.push(".json");
    sock_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .map(|p| p.join(&name))
        .unwrap_or_else(|| PathBuf::from(name))
}

/// Atomically write owner-only (`0o600`) daemon metadata JSON.
pub fn write_daemon_metadata(sock_path: &Path, meta: &DaemonMetadata) -> Result<PathBuf> {
    let meta_path = default_daemon_meta_path(sock_path);
    if let Some(parent) = meta_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let tmp_path = meta_path.with_extension(format!("json.tmp.{}", std::process::id()));
    let body = serde_json::to_string_pretty(meta)?;
    std::fs::write(&tmp_path, format!("{body}\n"))
        .with_context(|| format!("failed to write {}", tmp_path.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(&tmp_path, std::fs::Permissions::from_mode(0o600));
    }
    std::fs::rename(&tmp_path, &meta_path).with_context(|| {
        format!(
            "failed to rename {} -> {}",
            tmp_path.display(),
            meta_path.display()
        )
    })?;
    Ok(meta_path)
}

/// Read daemon metadata JSON if present.
pub fn read_daemon_metadata(sock_path: &Path) -> Option<DaemonMetadata> {
    let meta_path = default_daemon_meta_path(sock_path);
    let raw = std::fs::read_to_string(meta_path).ok()?;
    serde_json::from_str(&raw).ok()
}

/// RAII guard that removes a bound Unix domain socket file and its metadata JSON on drop.
pub struct SocketFileGuard {
    sock_path: PathBuf,
    pid: u32,
}

impl SocketFileGuard {
    /// Return the guarded socket path.
    pub fn path(&self) -> &Path {
        &self.sock_path
    }
}

impl Drop for SocketFileGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.sock_path);
        let meta_path = default_daemon_meta_path(&self.sock_path);
        if let Some(meta) = read_daemon_metadata(&self.sock_path) {
            if meta.pid == self.pid {
                let _ = std::fs::remove_file(meta_path);
            }
        }
    }
}

/// Bind an owner-only (`0o600`) Unix domain socket, probing and cleaning up stale socket files.
#[cfg(unix)]
pub async fn bind_daemon_socket(
    path: &Path,
) -> Result<(tokio::net::UnixListener, SocketFileGuard)> {
    use std::os::unix::fs::PermissionsExt;

    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("failed to create socket dir {}", parent.display()))?;
            let _ = std::fs::set_permissions(parent, std::fs::Permissions::from_mode(0o700));
        }
    }

    if path.exists() {
        let probe = tokio::time::timeout(
            Duration::from_millis(300),
            tokio::net::UnixStream::connect(path),
        )
        .await;
        if matches!(probe, Ok(Ok(_))) {
            bail!(
                "another ane-sidecar daemon is already listening on {}",
                path.display()
            );
        }
        std::fs::remove_file(path)
            .with_context(|| format!("failed to remove stale socket {}", path.display()))?;
    }

    let listener = tokio::net::UnixListener::bind(path)
        .with_context(|| format!("failed to bind daemon socket {}", path.display()))?;
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600))
        .with_context(|| format!("failed to chmod 0600 on {}", path.display()))?;

    info!(socket = %path.display(), "bound shared MCP Unix domain socket (0600)");
    Ok((
        listener,
        SocketFileGuard {
            sock_path: path.to_path_buf(),
            pid: std::process::id(),
        },
    ))
}

/// Serve newline-delimited JSON-RPC 2.0 MCP sessions over an owner-only Unix domain socket.
///
/// Each connected client owns an isolated `session_default_workspace` and may call the
/// UDS-only `ane/register_workspace` control method (never exposed over HTTP `POST /mcp`).
#[cfg(unix)]
pub async fn serve_mcp_uds(listener: tokio::net::UnixListener, state: Arc<AppState>) {
    loop {
        let (stream, _) = match listener.accept().await {
            Ok(pair) => pair,
            Err(err) => {
                warn!(error = %err, "failed accepting UDS MCP client");
                tokio::time::sleep(Duration::from_millis(50)).await;
                continue;
            }
        };
        let conn_state = Arc::clone(&state);
        tokio::spawn(async move {
            if let Err(err) = handle_uds_client(stream, conn_state).await {
                debug!(error = %err, "UDS MCP client session ended");
            }
        });
    }
}

#[cfg(unix)]
async fn handle_uds_client(stream: tokio::net::UnixStream, state: Arc<AppState>) -> Result<()> {
    let (read_half, mut write_half) = stream.into_split();
    let mut lines = BufReader::new(read_half).lines();
    let mut session_default_workspace: Option<PathBuf> = None;

    while let Some(line) = lines.next_line().await? {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }

        let response = match serde_json::from_str::<Value>(trimmed) {
            Ok(msg) => {
                let is_register = msg
                    .get("method")
                    .and_then(Value::as_str)
                    .is_some_and(|m| m == REGISTER_WORKSPACE_METHOD);
                if is_register {
                    handle_uds_register_workspace(&msg, &state, &mut session_default_workspace)
                } else {
                    handle_jsonrpc_message_with_workspace(
                        msg,
                        &state,
                        session_default_workspace.as_deref(),
                    )
                    .await
                }
            }
            Err(err) => Some(jsonrpc_error(
                Value::Null,
                -32700,
                format!("Parse error: {err}"),
            )),
        };

        if let Some(resp) = response {
            let serialized = serde_json::to_string(&resp)?;
            write_half.write_all(serialized.as_bytes()).await?;
            write_half.write_all(b"\n").await?;
            write_half.flush().await?;
        }
    }

    Ok(())
}

#[cfg(unix)]
fn handle_uds_register_workspace(
    msg: &Value,
    state: &Arc<AppState>,
    session_default_workspace: &mut Option<PathBuf>,
) -> Option<Value> {
    let id = msg.get("id").cloned()?;
    let params = msg.get("params").cloned().unwrap_or_else(|| json!({}));
    let Some(path_str) = params.get("path").and_then(Value::as_str) else {
        return Some(jsonrpc_error(
            id,
            -32602,
            "Invalid params: missing required string 'path'",
        ));
    };
    let watch = params.get("watch").and_then(Value::as_bool).unwrap_or(true);
    let set_default = params
        .get("set_default")
        .and_then(Value::as_bool)
        .unwrap_or(false);

    match state.register_workspace(Path::new(path_str), watch) {
        Ok(canonical) => {
            if set_default {
                *session_default_workspace = Some(canonical.clone());
            }
            Some(jsonrpc_ok(
                id,
                json!({
                    "workspace": canonical.display().to_string(),
                    "watching": watch,
                    "default": set_default
                }),
            ))
        }
        Err(err) => Some(jsonrpc_error(id, -32602, err)),
    }
}

#[cfg(unix)]
async fn connect_and_register_uds(
    sock_path: &Path,
    workspaces: &[PathBuf],
    primary_workspace: Option<&Path>,
) -> Result<(
    tokio::io::Lines<BufReader<tokio::net::unix::OwnedReadHalf>>,
    tokio::net::unix::OwnedWriteHalf,
)> {
    let stream = tokio::net::UnixStream::connect(sock_path)
        .await
        .with_context(|| {
            format!(
                "failed to connect to shared ane-sidecar daemon socket {}",
                sock_path.display()
            )
        })?;
    let (read_half, mut write_half) = stream.into_split();
    let mut uds_lines = BufReader::new(read_half).lines();

    let primary_canon = primary_workspace.and_then(|p| std::fs::canonicalize(p).ok());
    let mut registered_default = false;
    for (idx, ws) in workspaces.iter().enumerate() {
        let ws_canon = std::fs::canonicalize(ws).unwrap_or_else(|_| ws.clone());
        let is_primary = match &primary_canon {
            Some(pc) => ws_canon == *pc,
            None => idx == 0,
        };
        if is_primary {
            registered_default = true;
        }
        let req = json!({
            "jsonrpc": "2.0",
            "id": format!("__ane_register_{idx}"),
            "method": REGISTER_WORKSPACE_METHOD,
            "params": {
                "path": ws_canon.display().to_string(),
                "watch": true,
                "set_default": is_primary
            }
        });
        let line = serde_json::to_string(&req)?;
        write_half.write_all(line.as_bytes()).await?;
        write_half.write_all(b"\n").await?;
        write_half.flush().await?;

        let Some(resp_line) = uds_lines.next_line().await? else {
            bail!("shared daemon closed socket during workspace registration");
        };
        if let Ok(resp) = serde_json::from_str::<Value>(&resp_line) {
            if let Some(err) = resp.get("error") {
                warn!(
                    workspace = %ws_canon.display(),
                    error = %err,
                    "failed to register workspace with shared daemon"
                );
            }
        }
    }

    if !registered_default {
        if let Some(ws) = primary_workspace {
            let ws_canon = std::fs::canonicalize(ws).unwrap_or_else(|_| ws.to_path_buf());
            let req = json!({
                "jsonrpc": "2.0",
                "id": "__ane_register_primary",
                "method": REGISTER_WORKSPACE_METHOD,
                "params": {
                    "path": ws_canon.display().to_string(),
                    "watch": true,
                    "set_default": true
                }
            });
            let line = serde_json::to_string(&req)?;
            write_half.write_all(line.as_bytes()).await?;
            write_half.write_all(b"\n").await?;
            write_half.flush().await?;
            let _ = uds_lines.next_line().await?;
        }
    }

    Ok((uds_lines, write_half))
}

/// Send a single `ane/register_workspace` control request to a running shared daemon over UDS.
#[cfg(unix)]
pub async fn send_uds_register_workspace(
    sock_path: &Path,
    workspace: &Path,
    watch: bool,
) -> Result<Value> {
    let ws_canon = std::fs::canonicalize(workspace).unwrap_or_else(|_| workspace.to_path_buf());
    let stream = tokio::net::UnixStream::connect(sock_path)
        .await
        .with_context(|| format!("failed to connect to daemon socket {}", sock_path.display()))?;
    let (read_half, mut write_half) = stream.into_split();
    let mut uds_lines = BufReader::new(read_half).lines();
    let req = json!({
        "jsonrpc": "2.0",
        "id": "cli_register",
        "method": REGISTER_WORKSPACE_METHOD,
        "params": {
            "path": ws_canon.display().to_string(),
            "watch": watch,
            "set_default": false
        }
    });
    let line = serde_json::to_string(&req)?;
    write_half.write_all(line.as_bytes()).await?;
    write_half.write_all(b"\n").await?;
    write_half.flush().await?;
    let Some(resp_line) = uds_lines.next_line().await? else {
        bail!("daemon closed socket before responding to ane/register_workspace");
    };
    let resp: Value = serde_json::from_str(&resp_line)?;
    if let Some(err) = resp.get("error") {
        bail!("daemon rejected workspace registration: {err}");
    }
    Ok(resp.get("result").cloned().unwrap_or(Value::Null))
}

/// Bridge local `stdin` / `stdout` to a running shared `ane-sidecar` daemon over Unix domain socket,
/// registering any workspace roots on connect and transparently reconnecting if the daemon restarts.
#[cfg(unix)]
pub async fn run_mcp_uds_proxy(
    sock_path: &Path,
    workspaces: &[PathBuf],
    primary_workspace: Option<&Path>,
) -> Result<()> {
    let (mut uds_lines, mut write_half) =
        connect_and_register_uds(sock_path, workspaces, primary_workspace).await?;
    let mut stdin_lines = BufReader::new(tokio::io::stdin()).lines();
    let mut stdout = tokio::io::stdout();

    while let Some(raw_line) = stdin_lines.next_line().await? {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let expects_response = serde_json::from_str::<Value>(trimmed)
            .map(|v| v.get("id").is_some())
            .unwrap_or(true);

        let mut sent = false;
        let mut resp_line_out: Option<String> = None;

        for attempt in 0..=1 {
            let write_res = async {
                write_half.write_all(trimmed.as_bytes()).await?;
                write_half.write_all(b"\n").await?;
                write_half.flush().await?;
                Ok::<(), std::io::Error>(())
            }
            .await;

            let exchange_ok = match write_res {
                Ok(()) if !expects_response => {
                    sent = true;
                    true
                }
                Ok(()) => match uds_lines.next_line().await {
                    Ok(Some(line)) => {
                        sent = true;
                        resp_line_out = Some(line);
                        true
                    }
                    Ok(None) | Err(_) => false,
                },
                Err(_) => false,
            };

            if exchange_ok {
                break;
            }
            if attempt == 1 {
                bail!(
                    "shared ane-sidecar daemon at {} disconnected and could not be reached",
                    sock_path.display()
                );
            }

            warn!(
                socket = %sock_path.display(),
                "shared daemon disconnected; attempting reconnect"
            );
            let mut reconnected = None;
            for retry in 0..15u64 {
                let delay_ms = (100 + retry * 150).min(500);
                tokio::time::sleep(Duration::from_millis(delay_ms)).await;
                if let Ok(pair) =
                    connect_and_register_uds(sock_path, workspaces, primary_workspace).await
                {
                    reconnected = Some(pair);
                    break;
                }
            }
            match reconnected {
                Some((new_r, new_w)) => {
                    uds_lines = new_r;
                    write_half = new_w;
                    info!(socket = %sock_path.display(), "reconnected to shared daemon");
                }
                None => {
                    bail!(
                        "shared ane-sidecar daemon at {} disconnected and did not come back",
                        sock_path.display()
                    );
                }
            }
        }

        if sent {
            if let Some(resp_line) = resp_line_out {
                stdout.write_all(resp_line.as_bytes()).await?;
                stdout.write_all(b"\n").await?;
                stdout.flush().await?;
            }
        }
    }

    let _ = write_half.shutdown().await;
    Ok(())
}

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
    handle_jsonrpc_message_with_workspace(msg, state, None).await
}

/// Process a single parsed JSON-RPC 2.0 message with an optional per-session default workspace.
pub async fn handle_jsonrpc_message_with_workspace(
    msg: Value,
    state: &Arc<AppState>,
    default_workspace: Option<&Path>,
) -> Option<Value> {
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
        "tools/call" => handle_tools_call(id, &params, state, default_workspace).await,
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
            "description": "Hybrid semantic + BM25 + ANE rerank search over local codebase/docs with optional path, language, and git-modified filters.",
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
                    },
                    "path_glob": {
                        "type": "string",
                        "description": "Optional glob filter relative to workspace root (e.g. '*.rs', 'crates/ane-server/**')."
                    },
                    "lang": {
                        "type": "string",
                        "description": "Optional language filter (e.g. 'rust'/'rs', 'python'/'py', 'typescript'/'ts')."
                    },
                    "git_modified_only": {
                        "type": "boolean",
                        "default": false,
                        "description": "Restrict results to files modified/untracked according to git status."
                    }
                },
                "required": ["query"]
            }
        }),
        json!({
            "name": "ane_pack_context",
            "description": "Retrieve, merge adjacent spans, hydrate from disk, and pack the highest-signal code snippets and optional shared memories strictly within a token budget.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Question or task description to pack context for."
                    },
                    "path": {
                        "type": "string",
                        "description": "Optional workspace root path."
                    },
                    "max_tokens": {
                        "type": "integer",
                        "minimum": 256,
                        "maximum": 32000,
                        "default": 4000,
                        "description": "Maximum estimated token budget for packed output."
                    },
                    "path_glob": {
                        "type": "string",
                        "description": "Optional glob filter relative to workspace root."
                    },
                    "lang": {
                        "type": "string",
                        "description": "Optional language filter."
                    },
                    "git_modified_only": {
                        "type": "boolean",
                        "default": false,
                        "description": "Restrict code spans to git-modified files."
                    },
                    "use_rerank": {
                        "type": "boolean",
                        "default": true,
                        "description": "Whether to apply ANE cross-encoder reranking."
                    },
                    "include_memories": {
                        "type": "boolean",
                        "default": true,
                        "description": "Include up to 15% budget of relevant cross-agent shared memories."
                    }
                },
                "required": ["query"]
            }
        }),
        json!({
            "name": "ane_remember",
            "description": "Store a persistent semantic memory shared across agents (Antigravity, WorkBuddy, Codex) on the local ANE.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "content": {
                        "type": "string",
                        "description": "Fact, architecture decision, pitfall, or preference to remember."
                    },
                    "scope": {
                        "type": "string",
                        "description": "Namespace: 'global', 'project' (current workspace), or custom string. Defaults to 'project' when a workspace is active."
                    },
                    "tags": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Optional lowercase tags for filtering."
                    },
                    "source": {
                        "type": "string",
                        "description": "Optional agent name (e.g. 'antigravity', 'codex', 'workbuddy')."
                    }
                },
                "required": ["content"]
            }
        }),
        json!({
            "name": "ane_recall",
            "description": "Recall relevant persistent memories shared across agents using hybrid vector + BM25 + recency + optional ANE reranking.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Natural language query to recall memories for."
                    },
                    "scope": {
                        "type": "string",
                        "description": "'all', 'global', 'project', or explicit scope. Default searches active project scope plus 'global'."
                    },
                    "tags": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Optional tags; returned memories must include all listed tags."
                    },
                    "top_k": {
                        "type": "integer",
                        "minimum": 1,
                        "default": 5,
                        "description": "Maximum number of memories to return."
                    },
                    "use_rerank": {
                        "type": "boolean",
                        "default": true,
                        "description": "Whether to rerank candidate memories on ANE."
                    }
                },
                "required": ["query"]
            }
        }),
        json!({
            "name": "ane_forget",
            "description": "Delete memories by ID or filter criteria (refuses unconfirmed wipe-all).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "id": {
                        "type": "integer",
                        "description": "Delete a specific memory by numeric ID."
                    },
                    "scope": {
                        "type": "string",
                        "description": "Delete memories matching this scope ('global', 'project', or explicit)."
                    },
                    "tag": {
                        "type": "string",
                        "description": "Delete memories carrying this tag."
                    },
                    "older_than_days": {
                        "type": "integer",
                        "minimum": 0,
                        "description": "Delete memories not updated within this many days."
                    },
                    "confirm_all": {
                        "type": "boolean",
                        "default": false,
                        "description": "Must be true to delete all memories when no filter is supplied."
                    }
                }
            }
        }),
        json!({
            "name": "ane_find_similar",
            "description": "Find semantically similar code/text chunks across the workspace given a file and line range (useful for deduplication and refactoring).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "file": {
                        "type": "string",
                        "description": "File path (relative to workspace or absolute inside allowed roots)."
                    },
                    "start_line": {
                        "type": "integer",
                        "minimum": 1,
                        "description": "1-indexed starting line of the reference snippet."
                    },
                    "end_line": {
                        "type": "integer",
                        "minimum": 1,
                        "description": "1-indexed ending line (inclusive) of the reference snippet."
                    },
                    "path": {
                        "type": "string",
                        "description": "Optional workspace root path."
                    },
                    "top_k": {
                        "type": "integer",
                        "minimum": 1,
                        "default": 8,
                        "description": "Maximum number of similar chunks to return."
                    },
                    "exclude_same_file": {
                        "type": "boolean",
                        "default": false,
                        "description": "If true, exclude all matches from the source file itself."
                    },
                    "path_glob": {
                        "type": "string",
                        "description": "Optional glob filter relative to workspace root."
                    },
                    "lang": {
                        "type": "string",
                        "description": "Optional language filter."
                    }
                },
                "required": ["file", "start_line", "end_line"]
            }
        }),
        json!({
            "name": "ane_search_images",
            "description": "Semantic image search over a local directory using CLIP-ViT-B/32 on the Apple Neural Engine (lazily loaded).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Visual or conceptual text description to match images against."
                    },
                    "dir": {
                        "type": "string",
                        "description": "Directory containing images (must be inside allowed workspace roots)."
                    },
                    "top_k": {
                        "type": "integer",
                        "minimum": 1,
                        "default": 5,
                        "description": "Maximum number of image hits to return."
                    },
                    "model": {
                        "type": "string",
                        "default": "clip-vit-base-patch32",
                        "description": "CLIP model preset name."
                    }
                },
                "required": ["query", "dir"]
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
            "description": "Inspect loaded models, MLComputePlan ANE op coverage %, live GPU utilization %, watched workspaces, and index/memory stats.",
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

async fn handle_tools_call(
    id: Value,
    params: &Value,
    state: &Arc<AppState>,
    default_workspace: Option<&Path>,
) -> Value {
    let Some(tool_name) = params.get("name").and_then(Value::as_str) else {
        return jsonrpc_error(id, -32602, "Invalid params: missing string 'name'");
    };
    let args = params
        .get("arguments")
        .cloned()
        .unwrap_or_else(|| json!({}));

    let call_start = Instant::now();
    let result = match tool_name {
        "ane_search" => match call_ane_search(&args, state, default_workspace).await {
            Ok(val) => val,
            Err(msg) => return jsonrpc_error(id, -32602, msg),
        },
        "ane_pack_context" => match call_ane_pack_context(&args, state, default_workspace).await {
            Ok(val) => val,
            Err(msg) => return jsonrpc_error(id, -32602, msg),
        },
        "ane_remember" => match call_ane_remember(&args, state, default_workspace).await {
            Ok(val) => val,
            Err(msg) => return jsonrpc_error(id, -32602, msg),
        },
        "ane_recall" => match call_ane_recall(&args, state, default_workspace).await {
            Ok(val) => val,
            Err(msg) => return jsonrpc_error(id, -32602, msg),
        },
        "ane_forget" => match call_ane_forget(&args, state, default_workspace).await {
            Ok(val) => val,
            Err(msg) => return jsonrpc_error(id, -32602, msg),
        },
        "ane_find_similar" => match call_ane_find_similar(&args, state, default_workspace).await {
            Ok(val) => val,
            Err(msg) => return jsonrpc_error(id, -32602, msg),
        },
        "ane_search_images" => {
            match call_ane_search_images(&args, state, default_workspace).await {
                Ok(val) => val,
                Err(msg) => return jsonrpc_error(id, -32602, msg),
            }
        }
        "ane_index_path" => match call_ane_index_path(&args, state, default_workspace).await {
            Ok(val) => val,
            Err(msg) => return jsonrpc_error(id, -32602, msg),
        },
        "ane_rerank" => match call_ane_rerank(&args, state).await {
            Ok(val) => val,
            Err(msg) => return jsonrpc_error(id, -32602, msg),
        },
        "ane_status" => call_ane_status(state, default_workspace).await,
        "ane_audit" => call_ane_audit(state).await,
        other => mcp_tool_error(format!("unknown tool: {other}")),
    };
    if tool_name != "ane_rerank" {
        state
            .stats
            .record_mcp(call_start.elapsed().as_micros() as u64);
    }

    jsonrpc_ok(id, result)
}

fn parse_search_filters(args: &Value) -> SearchFilters {
    SearchFilters {
        path_glob: args
            .get("path_glob")
            .and_then(Value::as_str)
            .map(str::to_string),
        lang: args.get("lang").and_then(Value::as_str).map(str::to_string),
        git_modified_only: args
            .get("git_modified_only")
            .and_then(Value::as_bool)
            .unwrap_or(false),
    }
}

fn parse_string_array(args: &Value, key: &str) -> std::result::Result<Vec<String>, String> {
    let Some(val) = args.get(key) else {
        return Ok(Vec::new());
    };
    let arr = val
        .as_array()
        .ok_or_else(|| format!("Invalid params: '{key}' must be an array of strings"))?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let s = item
            .as_str()
            .ok_or_else(|| format!("Invalid params: all entries in '{key}' must be strings"))?;
        out.push(s.to_string());
    }
    Ok(out)
}

fn active_project_scope(state: &AppState, default_workspace: Option<&Path>) -> Option<String> {
    let ws = default_workspace
        .map(Path::to_path_buf)
        .or_else(|| state.default_workspace.clone())?;
    let canon = std::fs::canonicalize(&ws).unwrap_or(ws);
    Some(format!("project:{}", canon.display()))
}

fn resolve_remember_scope(
    raw: Option<&str>,
    state: &AppState,
    default_workspace: Option<&Path>,
) -> String {
    match raw.map(str::trim).filter(|s| !s.is_empty()) {
        Some("project") => {
            active_project_scope(state, default_workspace).unwrap_or_else(|| "global".to_string())
        }
        Some(other) => other.to_string(),
        None => {
            active_project_scope(state, default_workspace).unwrap_or_else(|| "global".to_string())
        }
    }
}

fn resolve_recall_scopes(
    raw: Option<&str>,
    state: &AppState,
    default_workspace: Option<&Path>,
) -> Vec<String> {
    match raw.map(str::trim).filter(|s| !s.is_empty()) {
        Some("all") => Vec::new(),
        Some("global") => vec!["global".to_string()],
        Some("project") => active_project_scope(state, default_workspace)
            .into_iter()
            .collect(),
        Some(other) => vec![other.to_string()],
        None => {
            let mut scopes = vec!["global".to_string()];
            if let Some(proj) = active_project_scope(state, default_workspace) {
                scopes.push(proj);
            }
            scopes
        }
    }
}

async fn call_ane_search(
    args: &Value,
    state: &Arc<AppState>,
    default_workspace: Option<&Path>,
) -> std::result::Result<Value, String> {
    let query = args
        .get("query")
        .and_then(Value::as_str)
        .ok_or_else(|| "Invalid params: missing required string argument 'query'".to_string())?
        .to_string();

    let workspace = state.resolve_allowed_workspace_with_default(
        args.get("path").and_then(Value::as_str),
        default_workspace,
    )?;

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
    let filters = parse_search_filters(args);

    let reranker = if use_rerank {
        state.reranker.clone()
    } else {
        None
    };

    let state_for_task = Arc::clone(state);
    let workspace_for_task = workspace.clone();
    let query_for_task = query.clone();
    let outcome = tokio::task::spawn_blocking(move || -> Result<Value> {
        let store = state_for_task.get_or_open_index_store(&workspace_for_task)?;
        let indexing_in_progress = state_for_task.is_workspace_indexing(&workspace_for_task);
        let indexed_chunks = store.stats().map(|s| s.total_chunks).unwrap_or(0);
        let opts = SearchOptions { top_k, use_rerank };
        let hits = store.search_filtered(
            &query_for_task,
            &embedder,
            reranker.as_deref(),
            &opts,
            &filters,
            Some(&workspace_for_task),
        )?;
        let mut resp = json!({
            "query": query_for_task,
            "path": workspace_for_task.display().to_string(),
            "count": hits.len(),
            "indexing_in_progress": indexing_in_progress,
            "indexed_chunks": indexed_chunks,
            "hits": hits
        });
        if indexing_in_progress && indexed_chunks == 0 {
            resp["notice"] =
                json!("Background indexing is still running for this workspace; retry shortly.");
        }
        Ok(resp)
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

async fn call_ane_pack_context(
    args: &Value,
    state: &Arc<AppState>,
    default_workspace: Option<&Path>,
) -> std::result::Result<Value, String> {
    let query = args
        .get("query")
        .and_then(Value::as_str)
        .ok_or_else(|| "Invalid params: missing required string argument 'query'".to_string())?
        .to_string();
    let workspace = state.resolve_allowed_workspace_with_default(
        args.get("path").and_then(Value::as_str),
        default_workspace,
    )?;
    let Some(embedder) = state.embedder.clone() else {
        return Ok(mcp_tool_error("no embedding model is loaded"));
    };

    let max_tokens = args
        .get("max_tokens")
        .and_then(Value::as_u64)
        .map(|n| n as usize)
        .unwrap_or(4000)
        .clamp(256, 32_000);
    let use_rerank = args
        .get("use_rerank")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let include_memories = args
        .get("include_memories")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let filters = parse_search_filters(args);
    let reranker = if use_rerank {
        state.reranker.clone()
    } else {
        None
    };

    let state_for_task = Arc::clone(state);
    let mem_db_path = state.memory_db_path.clone();
    let mem_scopes = resolve_recall_scopes(None, state, Some(&workspace));
    let workspace_for_task = workspace.clone();
    let query_for_task = query.clone();
    let outcome = tokio::task::spawn_blocking(move || -> Result<Value> {
        let store = state_for_task.get_or_open_index_store(&workspace_for_task)?;
        let indexing_in_progress = state_for_task.is_workspace_indexing(&workspace_for_task);
        let indexed_chunks = store.stats().map(|s| s.total_chunks).unwrap_or(0);
        store.check_model_compatibility(&embedder)?;
        let emb_res = embedder.embed_query(&query_for_task)?;
        state_for_task.stats.total_tokens_embedded.fetch_add(
            emb_res.token_count as u64,
            std::sync::atomic::Ordering::Relaxed,
        );
        let query_vec = emb_res.embedding;
        let opts = SearchOptions {
            top_k: 24,
            use_rerank,
        };
        let hits = store.search_with_query_vec_filtered(
            &query_for_task,
            &query_vec,
            reranker.as_deref(),
            &opts,
            &filters,
            Some(&workspace_for_task),
        )?;
        let memories = if include_memories && mem_db_path.is_file() {
            state_for_task
                .get_or_open_memory_store()
                .and_then(|ms| {
                    ms.ensure_model_aligned(&embedder)?;
                    ms.recall_with_vector(
                        &query_for_task,
                        &query_vec,
                        reranker.as_deref(),
                        &RecallOptions {
                            scopes: mem_scopes,
                            tags: Vec::new(),
                            source: None,
                            top_k: 5,
                            use_rerank,
                        },
                    )
                })
                .unwrap_or_default()
        } else {
            Vec::new()
        };
        let packed = pack_context(
            &query_for_task,
            &workspace_for_task,
            &hits,
            memories,
            max_tokens,
        );
        let mut val = serde_json::to_value(packed)?;
        val["indexing_in_progress"] = json!(indexing_in_progress);
        val["indexed_chunks"] = json!(indexed_chunks);
        if indexing_in_progress && indexed_chunks == 0 {
            val["notice"] =
                json!("Background indexing is still running for this workspace; retry shortly.");
        }
        Ok(val)
    })
    .await;

    Ok(match outcome {
        Ok(Ok(payload)) => match serde_json::to_string_pretty(&payload) {
            Ok(text) => mcp_tool_text(text),
            Err(err) => mcp_tool_error(format!("failed to format packed context: {err}")),
        },
        Ok(Err(err)) => mcp_tool_error(format!("pack_context failed: {err}")),
        Err(err) => mcp_tool_error(format!("pack_context task panicked: {err}")),
    })
}

async fn call_ane_remember(
    args: &Value,
    state: &Arc<AppState>,
    default_workspace: Option<&Path>,
) -> std::result::Result<Value, String> {
    let content = args
        .get("content")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| "Invalid params: missing required non-empty string 'content'".to_string())?
        .to_string();
    let tags = parse_string_array(args, "tags")?;
    let source = args
        .get("source")
        .and_then(Value::as_str)
        .map(str::to_string);
    let scope = resolve_remember_scope(
        args.get("scope").and_then(Value::as_str),
        state,
        default_workspace,
    );
    let Some(embedder) = state.embedder.clone() else {
        return Ok(mcp_tool_error("no embedding model is loaded"));
    };
    let state_for_task = Arc::clone(state);
    let outcome = tokio::task::spawn_blocking(move || -> Result<Value> {
        let store = state_for_task.get_or_open_memory_store()?;
        store.ensure_model_aligned(&embedder)?;
        let emb_res = embedder.embed_one(content.trim())?;
        state_for_task.stats.total_tokens_embedded.fetch_add(
            emb_res.token_count as u64,
            std::sync::atomic::Ordering::Relaxed,
        );
        let (record, created) = store.remember_with_vector(
            content.trim(),
            &emb_res.embedding,
            &RememberOptions {
                scope,
                tags,
                source,
            },
        )?;
        let near_duplicate = if created {
            store
                .find_near_duplicate_in_scope(&record.scope, &emb_res.embedding, record.id, 0.94)
                .ok()
                .flatten()
                .map(|(dup, sim)| {
                    json!({
                        "id": dup.id,
                        "similarity": sim,
                        "content": dup.content
                    })
                })
        } else {
            None
        };
        let mut resp = json!({
            "created": created,
            "memory": record
        });
        if let Some(dup) = near_duplicate {
            resp["near_duplicate"] = dup;
        }
        Ok(resp)
    })
    .await;

    Ok(match outcome {
        Ok(Ok(payload)) => match serde_json::to_string_pretty(&payload) {
            Ok(text) => mcp_tool_text(text),
            Err(err) => mcp_tool_error(format!("failed to format memory result: {err}")),
        },
        Ok(Err(err)) => mcp_tool_error(format!("remember failed: {err}")),
        Err(err) => mcp_tool_error(format!("remember task panicked: {err}")),
    })
}

async fn call_ane_recall(
    args: &Value,
    state: &Arc<AppState>,
    default_workspace: Option<&Path>,
) -> std::result::Result<Value, String> {
    let query = args
        .get("query")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| "Invalid params: missing required non-empty string 'query'".to_string())?
        .to_string();
    let tags = parse_string_array(args, "tags")?;
    let scopes = resolve_recall_scopes(
        args.get("scope").and_then(Value::as_str),
        state,
        default_workspace,
    );
    let top_k = args
        .get("top_k")
        .and_then(Value::as_u64)
        .map(|n| n as usize)
        .unwrap_or(5)
        .max(1);
    let use_rerank = args
        .get("use_rerank")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let Some(embedder) = state.embedder.clone() else {
        return Ok(mcp_tool_error("no embedding model is loaded"));
    };
    let reranker = if use_rerank {
        state.reranker.clone()
    } else {
        None
    };
    let state_for_task = Arc::clone(state);
    let outcome = tokio::task::spawn_blocking(move || -> Result<Value> {
        let store = state_for_task.get_or_open_memory_store()?;
        let hits = store.recall(
            &query,
            &embedder,
            reranker.as_deref(),
            &RecallOptions {
                scopes,
                tags,
                source: None,
                top_k,
                use_rerank,
            },
        )?;
        Ok(json!({
            "query": query,
            "count": hits.len(),
            "memories": hits
        }))
    })
    .await;

    Ok(match outcome {
        Ok(Ok(payload)) => match serde_json::to_string_pretty(&payload) {
            Ok(text) => mcp_tool_text(text),
            Err(err) => mcp_tool_error(format!("failed to format recalled memories: {err}")),
        },
        Ok(Err(err)) => mcp_tool_error(format!("recall failed: {err}")),
        Err(err) => mcp_tool_error(format!("recall task panicked: {err}")),
    })
}

async fn call_ane_forget(
    args: &Value,
    state: &Arc<AppState>,
    default_workspace: Option<&Path>,
) -> std::result::Result<Value, String> {
    let scope = args.get("scope").and_then(Value::as_str).map(|s| {
        if s.trim() == "project" {
            active_project_scope(state, default_workspace).unwrap_or_else(|| "global".to_string())
        } else {
            s.trim().to_string()
        }
    });
    let filter = ForgetFilter {
        id: args.get("id").and_then(Value::as_i64),
        scope,
        tag: args.get("tag").and_then(Value::as_str).map(str::to_string),
        older_than_days: args.get("older_than_days").and_then(Value::as_u64),
        confirm_all: args
            .get("confirm_all")
            .and_then(Value::as_bool)
            .unwrap_or(false),
    };
    let state_for_task = Arc::clone(state);
    let outcome = tokio::task::spawn_blocking(move || -> Result<Value> {
        let store = state_for_task.get_or_open_memory_store()?;
        let deleted = store.forget(&filter)?;
        Ok(json!({ "deleted": deleted }))
    })
    .await;

    Ok(match outcome {
        Ok(Ok(payload)) => match serde_json::to_string_pretty(&payload) {
            Ok(text) => mcp_tool_text(text),
            Err(err) => mcp_tool_error(format!("failed to format forget result: {err}")),
        },
        Ok(Err(err)) => mcp_tool_error(format!("forget failed: {err}")),
        Err(err) => mcp_tool_error(format!("forget task panicked: {err}")),
    })
}

async fn call_ane_find_similar(
    args: &Value,
    state: &Arc<AppState>,
    default_workspace: Option<&Path>,
) -> std::result::Result<Value, String> {
    let file_str = args
        .get("file")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| "Invalid params: missing required string argument 'file'".to_string())?;
    let start_line = args
        .get("start_line")
        .and_then(Value::as_u64)
        .filter(|&n| n >= 1)
        .ok_or_else(|| "Invalid params: 'start_line' must be a positive integer".to_string())?
        as usize;
    let end_line = args
        .get("end_line")
        .and_then(Value::as_u64)
        .filter(|&n| n >= start_line as u64)
        .ok_or_else(|| "Invalid params: 'end_line' must be >= start_line".to_string())?
        as usize;

    let workspace = state.resolve_allowed_workspace_with_default(
        args.get("path").and_then(Value::as_str),
        default_workspace,
    )?;

    let raw_file = Path::new(file_str);
    let candidate_file = if raw_file.is_absolute() {
        raw_file.to_path_buf()
    } else {
        workspace.join(raw_file)
    };
    let canon_file = std::fs::canonicalize(&candidate_file).map_err(|err| {
        format!(
            "source file '{}' does not exist or is unreadable: {err}",
            candidate_file.display()
        )
    })?;
    if !canon_file.starts_with(&workspace) {
        return Err(format!(
            "source file '{}' is outside allowed workspace '{}'",
            canon_file.display(),
            workspace.display()
        ));
    }

    let Some(embedder) = state.embedder.clone() else {
        return Ok(mcp_tool_error("no embedding model is loaded"));
    };

    let top_k = args
        .get("top_k")
        .and_then(Value::as_u64)
        .map(|n| n as usize)
        .unwrap_or(8)
        .max(1);
    let exclude_same_file = args
        .get("exclude_same_file")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let filters = parse_search_filters(args);
    let rel_file = canon_file
        .strip_prefix(&workspace)
        .ok()
        .map(|p| p.display().to_string().replace('\\', "/"));

    let state_for_task = Arc::clone(state);
    let workspace_for_task = workspace.clone();
    let outcome = tokio::task::spawn_blocking(move || -> Result<Value> {
        let text = std::fs::read_to_string(&canon_file)?;
        let lines: Vec<&str> = text.lines().collect();
        anyhow::ensure!(!lines.is_empty(), "source file is empty");
        let s_idx = start_line.saturating_sub(1).min(lines.len() - 1);
        let e_idx = end_line.min(lines.len());
        let snippet = lines[s_idx..e_idx].join("\n");
        let emb_res = embedder.embed_one(&snippet)?;
        state_for_task.stats.total_tokens_embedded.fetch_add(
            emb_res.token_count as u64,
            std::sync::atomic::Ordering::Relaxed,
        );
        let query_vec = emb_res.embedding;
        let store = state_for_task.get_or_open_index_store(&workspace_for_task)?;
        let hits = store.find_similar_by_vector(
            &query_vec,
            top_k,
            rel_file.as_deref(),
            Some((start_line, end_line)),
            exclude_same_file,
            &filters,
            Some(&workspace_for_task),
        )?;
        Ok(json!({
            "source_file": rel_file,
            "start_line": start_line,
            "end_line": end_line,
            "count": hits.len(),
            "hits": hits
        }))
    })
    .await;

    Ok(match outcome {
        Ok(Ok(payload)) => match serde_json::to_string_pretty(&payload) {
            Ok(text) => mcp_tool_text(text),
            Err(err) => mcp_tool_error(format!("failed to format similar results: {err}")),
        },
        Ok(Err(err)) => mcp_tool_error(format!("find_similar failed: {err}")),
        Err(err) => mcp_tool_error(format!("find_similar task panicked: {err}")),
    })
}

async fn call_ane_search_images(
    args: &Value,
    state: &Arc<AppState>,
    default_workspace: Option<&Path>,
) -> std::result::Result<Value, String> {
    let query = args
        .get("query")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| "Invalid params: missing required string argument 'query'".to_string())?
        .to_string();
    let dir_str = args
        .get("dir")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| "Invalid params: missing required string argument 'dir'".to_string())?;
    let target_dir =
        state.resolve_allowed_workspace_with_default(Some(dir_str), default_workspace)?;
    let top_k = args
        .get("top_k")
        .and_then(Value::as_u64)
        .map(|n| n as usize)
        .unwrap_or(5)
        .max(1);
    let model_name = args
        .get("model")
        .and_then(Value::as_str)
        .map(str::to_string);

    let state_clone = Arc::clone(state);
    let dir_for_task = target_dir.clone();
    let query_for_task = query.clone();
    let outcome = tokio::task::spawn_blocking(move || -> Result<Value> {
        let clip = state_clone.get_or_load_clip_engine(model_name.as_deref())?;
        let hits = clip.search_images_in_dir(&dir_for_task, &query_for_task, top_k)?;
        Ok(json!({
            "query": query_for_task,
            "dir": dir_for_task.display().to_string(),
            "count": hits.len(),
            "hits": hits
        }))
    })
    .await;

    Ok(match outcome {
        Ok(Ok(payload)) => match serde_json::to_string_pretty(&payload) {
            Ok(text) => mcp_tool_text(text),
            Err(err) => mcp_tool_error(format!("failed to format image search results: {err}")),
        },
        Ok(Err(err)) => mcp_tool_error(format!("search_images failed: {err}")),
        Err(err) => mcp_tool_error(format!("search_images task panicked: {err}")),
    })
}

async fn call_ane_index_path(
    args: &Value,
    state: &Arc<AppState>,
    default_workspace: Option<&Path>,
) -> std::result::Result<Value, String> {
    let path_str = args
        .get("path")
        .and_then(Value::as_str)
        .ok_or_else(|| "Invalid params: missing required string argument 'path'".to_string())?;

    let root = state.resolve_allowed_workspace_with_default(Some(path_str), default_workspace)?;

    let Some(embedder) = state.embedder.clone() else {
        return Ok(mcp_tool_error("no embedding model is loaded"));
    };

    let state_for_task = Arc::clone(state);
    let root_for_task = root.clone();

    let outcome = tokio::task::spawn_blocking(move || -> Result<Value> {
        let store = state_for_task.get_or_open_index_store(&root_for_task)?;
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

async fn call_ane_status(state: &Arc<AppState>, default_workspace: Option<&Path>) -> Value {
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

    let workspace = default_workspace
        .map(Path::to_path_buf)
        .or_else(|| state.default_workspace.clone());
    let index_state = Arc::clone(state);
    let index_stats = match workspace.clone() {
        Some(ws) => tokio::task::spawn_blocking(move || -> Option<Value> {
            let db_path = default_db_path_for_workspace(&ws);
            if !db_path.exists() {
                return None;
            }
            let store = index_state.get_or_open_index_store(&ws).ok()?;
            let stats = store.stats().ok()?;
            serde_json::to_value(stats).ok()
        })
        .await
        .unwrap_or(None),
        None => None,
    };

    let allowed_roots: Vec<String> = state
        .allowed_roots_snapshot()
        .into_iter()
        .map(|p| p.display().to_string())
        .collect();
    let watched_workspaces: Vec<String> = state
        .watched_workspaces_snapshot()
        .into_iter()
        .map(|p| p.display().to_string())
        .collect();
    let indexing_workspaces: Vec<String> = state
        .indexing_workspaces_snapshot()
        .into_iter()
        .map(|p| p.display().to_string())
        .collect();
    let http_url = state.bound_http_addr().map(|a| format!("http://{a}"));
    let dashboard_url = http_url.as_ref().map(|u| format!("{u}/dashboard"));
    let mem_state = Arc::clone(state);
    let mem_db_path = state.memory_db_path.clone();
    let memory_stats = tokio::task::spawn_blocking(move || -> Option<Value> {
        if !mem_db_path.is_file() {
            return None;
        }
        let store = mem_state.get_or_open_memory_store().ok()?;
        let stats = store.stats().ok()?;
        Some(json!({
            "db_path": mem_db_path.display().to_string(),
            "stats": stats
        }))
    })
    .await
    .unwrap_or(None);

    let payload = json!({
        "device": "Apple Neural Engine",
        "compute_target": state.compute_target_name(),
        "uptime_secs": state.uptime_secs(),
        "http_url": http_url,
        "dashboard_url": dashboard_url,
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
        "allowed_roots": allowed_roots,
        "watched_workspaces": watched_workspaces,
        "indexing_workspaces": indexing_workspaces,
        "index_stats": index_stats,
        "memory_stats": memory_stats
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
                "ane_pack_context",
                "ane_remember",
                "ane_recall",
                "ane_forget",
                "ane_find_similar",
                "ane_search_images",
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

    #[tokio::test]
    async fn cached_index_store_and_status_dashboard_url() {
        let ws = std::env::temp_dir().join(format!("ane-mcp-cache-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&ws);
        std::fs::create_dir_all(&ws).unwrap();
        let state = Arc::new(AppState::new(None, None, Some(ws.clone())));
        let addr: std::net::SocketAddr = "127.0.0.1:9123".parse().unwrap();
        state.set_bound_http_addr(addr);

        let s1 = state.get_or_open_index_store(&ws).unwrap();
        let s2 = state.get_or_open_index_store(&ws).unwrap();
        assert!(
            Arc::ptr_eq(&s1, &s2),
            "IndexStore must be cached per workspace"
        );

        let req = json!({
            "jsonrpc": "2.0",
            "id": 7,
            "method": "tools/call",
            "params": { "name": "ane_status", "arguments": {} }
        });
        let resp = handle_jsonrpc_message(req, &state).await.unwrap();
        let text = resp["result"]["content"][0]["text"].as_str().unwrap();
        let status: Value = serde_json::from_str(text).unwrap();
        assert_eq!(status["http_url"], "http://127.0.0.1:9123");
        assert_eq!(status["dashboard_url"], "http://127.0.0.1:9123/dashboard");
        assert_eq!(state.stats.snapshot().mcp_requests, 1);

        let _ = std::fs::remove_dir_all(&ws);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn daemon_metadata_roundtrip_and_guard_cleanup() {
        let base = std::env::temp_dir().join(format!("ane-daemon-meta-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();
        let sock = base.join("daemon.sock");
        let (listener, guard) = bind_daemon_socket(&sock).await.unwrap();
        let meta = DaemonMetadata {
            pid: std::process::id(),
            socket: sock.display().to_string(),
            http_addr: "127.0.0.1:8765".to_string(),
            dashboard_url: "http://127.0.0.1:8765/dashboard".to_string(),
            embed_model: Some("bge-small-en-v1.5-ane4d".to_string()),
            rerank_model: None,
            started_at_unix: 1_700_000_000,
        };
        let meta_path = write_daemon_metadata(&sock, &meta).unwrap();
        assert!(meta_path.is_file());
        let loaded = read_daemon_metadata(&sock).unwrap();
        assert_eq!(loaded.pid, meta.pid);
        assert_eq!(loaded.dashboard_url, meta.dashboard_url);

        drop(listener);
        drop(guard);
        assert!(!sock.exists());
        assert!(!meta_path.exists());
        let _ = std::fs::remove_dir_all(&base);
    }
}
