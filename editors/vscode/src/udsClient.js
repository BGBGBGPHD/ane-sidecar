// @ts-check
"use strict";

const { spawn } = require("child_process");
const net = require("net");
const os = require("os");
const path = require("path");

/**
 * Resolve the shared ane-sidecar Unix domain socket path.
 * @param {string} [override]
 * @returns {string}
 */
function defaultSocketPath(override) {
  if (override && override.trim()) {
    return override.trim();
  }
  if (process.env.ANE_SIDECAR_DAEMON_SOCK && process.env.ANE_SIDECAR_DAEMON_SOCK.trim()) {
    return process.env.ANE_SIDECAR_DAEMON_SOCK.trim();
  }
  return path.join(os.homedir(), ".ane-sidecar", "daemon.sock");
}

/**
 * Probe whether a shared daemon is currently listening on `sockPath`.
 * @param {string} sockPath
 * @param {number} [timeoutMs]
 * @returns {Promise<boolean>}
 */
function isDaemonAlive(sockPath, timeoutMs = 400) {
  return new Promise((resolve) => {
    const socket = net.createConnection(sockPath);
    let settled = false;
    const done = (ok) => {
      if (settled) {
        return;
      }
      settled = true;
      socket.destroy();
      resolve(ok);
    };
    socket.setTimeout(timeoutMs);
    socket.once("connect", () => done(true));
    socket.once("timeout", () => done(false));
    socket.once("error", () => done(false));
  });
}

/**
 * Ensure the shared daemon is running, spawning it detached when missing.
 * @param {string} binaryPath
 * @param {string} sockPath
 * @param {number} [timeoutMs]
 * @returns {Promise<void>}
 */
async function ensureDaemon(binaryPath, sockPath, timeoutMs = 45000) {
  if (await isDaemonAlive(sockPath)) {
    return;
  }
  const child = spawn(
    binaryPath || "ane-sidecar",
    [
      "serve",
      "--host",
      "127.0.0.1",
      "--port",
      "8765",
      "--daemon-auto",
      "--daemon-sock",
      sockPath,
    ],
    {
      detached: true,
      stdio: "ignore",
    },
  );
  child.unref();

  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    if (await isDaemonAlive(sockPath, 300)) {
      return;
    }
    await new Promise((r) => setTimeout(r, 150));
  }
  throw new Error(`Timed out waiting for ane-sidecar daemon socket: ${sockPath}`);
}

/**
 * Send one or more newline-delimited JSON-RPC 2.0 requests over a Unix domain socket.
 * @param {string} sockPath
 * @param {Array<Record<string, any>>} requests
 * @param {number} [timeoutMs]
 * @returns {Promise<Array<Record<string, any>>>}
 */
function sendUdsRequests(sockPath, requests, timeoutMs = 30000) {
  return new Promise((resolve, reject) => {
    const socket = net.createConnection(sockPath);
    const responses = [];
    let buffer = "";
    let settled = false;

    const finish = (err) => {
      if (settled) {
        return;
      }
      settled = true;
      socket.destroy();
      if (err) {
        reject(err);
      } else {
        resolve(responses);
      }
    };

    socket.setTimeout(timeoutMs);
    socket.on("timeout", () => finish(new Error(`UDS request timed out after ${timeoutMs}ms`)));
    socket.on("error", (err) => finish(err));

    socket.on("connect", () => {
      for (const req of requests) {
        socket.write(`${JSON.stringify(req)}\n`);
      }
    });

    socket.on("data", (chunk) => {
      buffer += chunk.toString("utf8");
      while (true) {
        const nl = buffer.indexOf("\n");
        if (nl === -1) {
          break;
        }
        const line = buffer.slice(0, nl).trim();
        buffer = buffer.slice(nl + 1);
        if (!line) {
          continue;
        }
        try {
          responses.push(JSON.parse(line));
        } catch (err) {
          finish(new Error(`Invalid JSON-RPC response from daemon: ${err.message}`));
          return;
        }
        if (responses.length >= requests.length) {
          finish(null);
          return;
        }
      }
    });

    socket.on("end", () => {
      if (responses.length < requests.length) {
        finish(new Error("Daemon closed Unix socket before replying to all requests"));
      } else {
        finish(null);
      }
    });
  });
}

/**
 * Register a workspace directory with the shared daemon for dynamic watching.
 * @param {string} sockPath
 * @param {string} workspacePath
 * @param {boolean} [watch]
 * @param {boolean} [setDefault]
 * @returns {Promise<Record<string, any>>}
 */
async function registerWorkspace(sockPath, workspacePath, watch = true, setDefault = true) {
  const [resp] = await sendUdsRequests(sockPath, [
    {
      jsonrpc: "2.0",
      id: "vscode_register",
      method: "ane/register_workspace",
      params: { path: workspacePath, watch, set_default: setDefault },
    },
  ]);
  if (resp.error) {
    throw new Error(resp.error.message || "Failed to register workspace");
  }
  return resp.result || {};
}

/**
 * Call an MCP tool over the shared daemon Unix socket, optionally registering `workspacePath` first.
 * @param {string} sockPath
 * @param {string} toolName
 * @param {Record<string, any>} args
 * @param {string} [workspacePath]
 * @param {{ register?: boolean }} [options]
 * @returns {Promise<any>}
 */
async function callMcpTool(sockPath, toolName, args, workspacePath, options) {
  const shouldRegister = Boolean(workspacePath) && !(options && options.register === false);
  const reqs = [];
  if (shouldRegister) {
    reqs.push({
      jsonrpc: "2.0",
      id: "vscode_reg",
      method: "ane/register_workspace",
      params: { path: workspacePath, watch: true, set_default: true },
    });
  }
  reqs.push({
    jsonrpc: "2.0",
    id: "vscode_call",
    method: "tools/call",
    params: { name: toolName, arguments: args || {} },
  });

  const resps = await sendUdsRequests(sockPath, reqs);
  const callResp = resps[resps.length - 1];
  if (callResp.error) {
    throw new Error(callResp.error.message || `MCP error calling ${toolName}`);
  }
  const result = callResp.result || {};
  const text = result.content && result.content[0] && result.content[0].text;
  if (result.isError) {
    throw new Error(text || `Tool ${toolName} returned an error`);
  }
  if (typeof text === "string") {
    try {
      return JSON.parse(text);
    } catch {
      return text;
    }
  }
  return result;
}

/**
 * Format compact status bar label and rich tooltip text from an `ane_status` payload.
 * @param {Record<string, any> | null} status
 * @returns {{ text: string, tooltip: string }}
 */
function formatStatusBar(status) {
  if (!status) {
    return {
      text: "$(cpu) ANE offline",
      tooltip: "ANE-Sidecar shared daemon is not running. Click to start or run commands.",
    };
  }
  const emb = status.models && status.models.embedder;
  const pct = emb && typeof emb.ane_op_pct === "number" ? `${emb.ane_op_pct.toFixed(1)}%` : null;
  const watts =
    status.gpu && typeof status.gpu.gpu_power_watts === "number"
      ? `${status.gpu.gpu_power_watts.toFixed(2)}W`
      : null;

  const parts = ["ANE"];
  if (pct) {
    parts.push(pct);
  }
  if (watts) {
    parts.push(watts);
  }
  if (!pct && !watts) {
    parts.push("ready");
  }

  const lines = ["ANE-Sidecar (Apple Neural Engine)"];
  if (emb && emb.name) {
    lines.push(`Embedder: ${emb.name}${pct ? ` (${pct} ANE)` : ""}`);
  }
  const rr = status.models && status.models.reranker;
  if (rr && rr.name) {
    lines.push(`Reranker: ${rr.name}`);
  }
  if (watts) {
    lines.push(`GPU power: ${watts}`);
  }
  if (Array.isArray(status.watched_workspaces)) {
    lines.push(`Watched workspaces: ${status.watched_workspaces.length}`);
  }
  if (status.index_stats && typeof status.index_stats.total_chunks === "number") {
    lines.push(`Indexed chunks: ${status.index_stats.total_chunks}`);
  }
  if (
    status.memory_stats &&
    status.memory_stats.stats &&
    typeof status.memory_stats.stats.total_memories === "number"
  ) {
    lines.push(`Shared memories: ${status.memory_stats.stats.total_memories}`);
  }
  lines.push("Click for quick actions.");

  return {
    text: `$(cpu) ${parts.join(" · ")}`,
    tooltip: lines.join("\n"),
  };
}

/**
 * Return the live loopback `dashboard_url` advertised by `ane_status`, or `fallbackUrl`.
 * @param {Record<string, any> | null} status
 * @param {string} fallbackUrl
 * @returns {string}
 */
function resolveDashboardUrl(status, fallbackUrl) {
  const raw = status && typeof status.dashboard_url === "string" ? status.dashboard_url.trim() : "";
  if (/^http:\/\/(127\.0\.0\.1|localhost)(:\d+)?(\/|$)/i.test(raw)) {
    return raw;
  }
  return fallbackUrl;
}

module.exports = {
  defaultSocketPath,
  isDaemonAlive,
  ensureDaemon,
  sendUdsRequests,
  registerWorkspace,
  callMcpTool,
  formatStatusBar,
  resolveDashboardUrl,
};
