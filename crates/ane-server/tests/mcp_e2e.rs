//! End-to-end in-memory MCP JSON-RPC 2.0 lifecycle tests for `ane-server`.

use std::sync::Arc;

use ane_server::{handle_jsonrpc_message, AppState};
use serde_json::{json, Value};

fn empty_state() -> Arc<AppState> {
    Arc::new(AppState::new(None, None, None))
}

fn is_tool_or_invalid_params_error(resp: &Value) -> bool {
    let tool_err = resp["result"]["isError"] == json!(true);
    let rpc_err = resp["error"]["code"] == json!(-32602);
    tool_err || rpc_err
}

#[tokio::test]
async fn mcp_full_lifecycle_and_error_handling() {
    let state = empty_state();

    // 1. initialize (echoes client protocolVersion, advertises tools capability)
    let init_resp = handle_jsonrpc_message(
        json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "clientInfo": { "name": "ane-mcp-e2e", "version": "1.0.0" }
            }
        }),
        &state,
    )
    .await
    .expect("initialize must return a response");
    assert_eq!(init_resp["jsonrpc"], "2.0");
    assert_eq!(init_resp["id"], 1);
    assert_eq!(init_resp["result"]["protocolVersion"], "2025-03-26");
    assert!(init_resp["result"]["capabilities"]["tools"].is_object());
    assert_eq!(init_resp["result"]["serverInfo"]["name"], "ane-sidecar");

    // 2. notifications/initialized (must return None)
    let notif_resp = handle_jsonrpc_message(
        json!({
            "jsonrpc": "2.0",
            "method": "notifications/initialized"
        }),
        &state,
    )
    .await;
    assert!(
        notif_resp.is_none(),
        "notifications/initialized must produce no response"
    );

    // 3. ping (returns {})
    let ping_resp = handle_jsonrpc_message(
        json!({
            "jsonrpc": "2.0",
            "id": "ping-42",
            "method": "ping"
        }),
        &state,
    )
    .await
    .expect("ping must return a response");
    assert_eq!(ping_resp["jsonrpc"], "2.0");
    assert_eq!(ping_resp["id"], "ping-42");
    assert_eq!(ping_resp["result"], json!({}));

    // 4. tools/list (all 5 expected tools present)
    let list_resp = handle_jsonrpc_message(
        json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/list"
        }),
        &state,
    )
    .await
    .expect("tools/list must return a response");
    assert_eq!(list_resp["id"], 2);
    let tools = list_resp["result"]["tools"]
        .as_array()
        .expect("tools array");
    let names: Vec<&str> = tools
        .iter()
        .map(|t| t["name"].as_str().expect("tool name"))
        .collect();
    for expected in [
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
        "ane_audit",
    ] {
        assert!(
            names.contains(&expected),
            "missing expected MCP tool '{expected}' in {names:?}"
        );
    }
    assert_eq!(tools.len(), 11, "expected exactly 11 tools, got {names:?}");
    for tool in tools {
        assert!(
            tool["inputSchema"].is_object(),
            "tool missing inputSchema: {tool}"
        );
    }

    // 5. tools/call ane_status (returns valid JSON text)
    let status_resp = handle_jsonrpc_message(
        json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "ane_status",
                "arguments": {}
            }
        }),
        &state,
    )
    .await
    .expect("ane_status must return a response");
    assert_eq!(status_resp["id"], 3);
    assert_ne!(status_resp["result"]["isError"], json!(true));
    let status_text = status_resp["result"]["content"][0]["text"]
        .as_str()
        .expect("ane_status content text");
    let status_json: Value =
        serde_json::from_str(status_text).expect("ane_status text must be valid JSON");
    assert!(status_json.is_object());
    assert!(status_json["gpu"].is_object());
    assert!(status_json["stats"].is_object());

    // 6. tools/call ane_audit (returns valid JSON text)
    let audit_resp = handle_jsonrpc_message(
        json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "ane_audit",
                "arguments": {}
            }
        }),
        &state,
    )
    .await
    .expect("ane_audit must return a response");
    assert_eq!(audit_resp["id"], 4);
    assert_ne!(audit_resp["result"]["isError"], json!(true));
    let audit_text = audit_resp["result"]["content"][0]["text"]
        .as_str()
        .expect("ane_audit content text");
    let audit_json: Value =
        serde_json::from_str(audit_text).expect("ane_audit text must be valid JSON");
    assert!(audit_json.is_object());

    // 7. tools/call ane_search missing required `query` -> isError: true or -32602
    let missing_query_resp = handle_jsonrpc_message(
        json!({
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {
                "name": "ane_search",
                "arguments": {}
            }
        }),
        &state,
    )
    .await
    .expect("ane_search missing query must return a response");
    assert_eq!(missing_query_resp["id"], 5);
    assert!(
        is_tool_or_invalid_params_error(&missing_query_resp),
        "expected isError:true or -32602, got: {missing_query_resp}"
    );

    // 8. Unknown method -> -32601
    let unknown_method_resp = handle_jsonrpc_message(
        json!({
            "jsonrpc": "2.0",
            "id": 6,
            "method": "does/not/exist"
        }),
        &state,
    )
    .await
    .expect("unknown method must return a response");
    assert_eq!(unknown_method_resp["id"], 6);
    assert_eq!(unknown_method_resp["error"]["code"], -32601);

    // 9. Unknown tool -> isError: true or -32602
    let unknown_tool_resp = handle_jsonrpc_message(
        json!({
            "jsonrpc": "2.0",
            "id": 7,
            "method": "tools/call",
            "params": {
                "name": "nonexistent_tool",
                "arguments": {}
            }
        }),
        &state,
    )
    .await
    .expect("unknown tool must return a response");
    assert_eq!(unknown_tool_resp["id"], 7);
    assert!(
        is_tool_or_invalid_params_error(&unknown_tool_resp),
        "expected isError:true or -32602, got: {unknown_tool_resp}"
    );
}

#[tokio::test]
async fn mcp_workspace_sandbox_enforced_for_search_and_index() {
    let allowed = std::env::temp_dir().join(format!("ane-mcp-e2e-sandbox-{}", std::process::id()));
    let _ = std::fs::create_dir_all(&allowed);
    let state = Arc::new(AppState::new(None, None, None).with_allowed_roots(vec![allowed.clone()]));
    let traversal = allowed.join("..").display().to_string();

    for (id, tool, args) in [
        (10, "ane_search", json!({ "query": "x", "path": "/etc" })),
        (11, "ane_search", json!({ "query": "x", "path": traversal })),
        (12, "ane_index_path", json!({ "path": "/etc" })),
        (13, "ane_index_path", json!({ "path": traversal })),
        (
            15,
            "ane_find_similar",
            json!({ "file": "/etc/hosts", "start_line": 1, "end_line": 2, "path": allowed.display().to_string() }),
        ),
        (
            16,
            "ane_search_images",
            json!({ "query": "cat", "dir": "/etc" }),
        ),
    ] {
        let resp = handle_jsonrpc_message(
            json!({
                "jsonrpc": "2.0",
                "id": id,
                "method": "tools/call",
                "params": { "name": tool, "arguments": args }
            }),
            &state,
        )
        .await
        .expect("sandboxed tool call must return a response");
        assert_eq!(resp["id"], id);
        assert_eq!(resp["error"]["code"], -32602, "tool={tool} args={args}");
    }

    // Valid path inside allowed root reaches model check (isError: true since no embedder loaded)
    let ok_resp = handle_jsonrpc_message(
        json!({
            "jsonrpc": "2.0",
            "id": 14,
            "method": "tools/call",
            "params": {
                "name": "ane_search",
                "arguments": { "query": "ok", "path": allowed.display().to_string() }
            }
        }),
        &state,
    )
    .await
    .expect("allowed path search must return a response");
    assert_eq!(ok_resp["result"]["isError"], true);

    let _ = std::fs::remove_dir_all(&allowed);
}

#[cfg(unix)]
#[tokio::test]
async fn uds_daemon_permissions_stale_cleanup_and_session_isolation() {
    use std::os::unix::fs::PermissionsExt;
    use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
    use tokio::net::UnixStream;

    let base = std::env::temp_dir().join(format!("ane-uds-e2e-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let ws_a = base.join("ws_a");
    let ws_b = base.join("ws_b");
    std::fs::create_dir_all(&ws_a).unwrap();
    std::fs::create_dir_all(&ws_b).unwrap();
    let sock_path = base.join("daemon.sock");

    // Pre-create a stale regular file to verify bind_daemon_socket replaces it cleanly.
    std::fs::write(&sock_path, b"stale").unwrap();

    let (listener, guard) = ane_server::bind_daemon_socket(&sock_path)
        .await
        .expect("bind_daemon_socket should succeed after stale cleanup");
    let mode = std::fs::metadata(&sock_path).unwrap().permissions().mode() & 0o777;
    assert_eq!(mode, 0o600, "daemon socket must be owner-only 0600");

    let state = Arc::new(AppState::new(None, None, None));

    // HTTP JSON-RPC path must NEVER expose ane/register_workspace.
    let http_resp = handle_jsonrpc_message(
        json!({
            "jsonrpc": "2.0",
            "id": 99,
            "method": "ane/register_workspace",
            "params": { "path": ws_a.display().to_string(), "watch": false, "set_default": true }
        }),
        &state,
    )
    .await
    .expect("unknown HTTP method must return error");
    assert_eq!(http_resp["error"]["code"], -32601);

    let srv_state = Arc::clone(&state);
    let server_task = tokio::spawn(async move {
        ane_server::serve_mcp_uds(listener, srv_state).await;
    });

    async fn send_recv(stream: &mut UnixStream, msg: &Value) -> Value {
        let mut line = serde_json::to_string(msg).unwrap();
        line.push('\n');
        stream.write_all(line.as_bytes()).await.unwrap();
        stream.flush().await.unwrap();
        let mut reader = BufReader::new(stream);
        let mut out = String::new();
        reader.read_line(&mut out).await.unwrap();
        serde_json::from_str(&out).expect("valid JSON-RPC response line")
    }

    let mut client_a = UnixStream::connect(&sock_path).await.unwrap();
    let mut client_b = UnixStream::connect(&sock_path).await.unwrap();

    let reg_a = send_recv(
        &mut client_a,
        &json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "ane/register_workspace",
            "params": { "path": ws_a.display().to_string(), "watch": true, "set_default": true }
        }),
    )
    .await;
    let reg_b = send_recv(
        &mut client_b,
        &json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "ane/register_workspace",
            "params": { "path": ws_b.display().to_string(), "watch": true, "set_default": true }
        }),
    )
    .await;

    let canon_a = std::fs::canonicalize(&ws_a).unwrap().display().to_string();
    let canon_b = std::fs::canonicalize(&ws_b).unwrap().display().to_string();
    assert_eq!(reg_a["result"]["workspace"], canon_a);
    assert_eq!(reg_b["result"]["workspace"], canon_b);

    let status_a = send_recv(
        &mut client_a,
        &json!({ "jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": { "name": "ane_status", "arguments": {} } }),
    )
    .await;
    let status_b = send_recv(
        &mut client_b,
        &json!({ "jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": { "name": "ane_status", "arguments": {} } }),
    )
    .await;

    let parsed_a: Value =
        serde_json::from_str(status_a["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    let parsed_b: Value =
        serde_json::from_str(status_b["result"]["content"][0]["text"].as_str().unwrap()).unwrap();

    assert_eq!(parsed_a["workspace"], canon_a);
    assert_eq!(parsed_b["workspace"], canon_b);
    let roots_a: Vec<&str> = parsed_a["allowed_roots"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(Value::as_str)
        .collect();
    assert!(roots_a.contains(&canon_a.as_str()));
    assert!(roots_a.contains(&canon_b.as_str()));

    drop(client_a);
    drop(client_b);
    server_task.abort();
    drop(guard);
    assert!(!sock_path.exists(), "SocketFileGuard must remove socket");
    let _ = std::fs::remove_dir_all(&base);
}
