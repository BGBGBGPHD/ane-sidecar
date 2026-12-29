"use strict";

const assert = require("node:assert/strict");
const fs = require("node:fs");
const net = require("node:net");
const os = require("node:os");
const path = require("node:path");
const { test } = require("node:test");

const {
  isDaemonAlive,
  registerWorkspace,
  callMcpTool,
  formatStatusBar,
  resolveDashboardUrl,
} = require("../src/udsClient");

function startMockDaemon(sockPath, seenMethods) {
  return new Promise((resolve) => {
    const server = net.createServer((socket) => {
      let buf = "";
      socket.on("data", (chunk) => {
        buf += chunk.toString("utf8");
        while (true) {
          const nl = buf.indexOf("\n");
          if (nl === -1) break;
          const req = JSON.parse(buf.slice(0, nl));
          buf = buf.slice(nl + 1);
          if (seenMethods) {
            seenMethods.push(req.method);
          }
          let resp;
          if (req.method === "ane/register_workspace") {
            resp = {
              jsonrpc: "2.0",
              id: req.id,
              result: { workspace: req.params.path, watching: true },
            };
          } else if (req.method === "tools/call" && req.params.name === "ane_status") {
            resp = {
              jsonrpc: "2.0",
              id: req.id,
              result: {
                content: [
                  {
                    type: "text",
                    text: JSON.stringify({
                      models: { embedder: { name: "bge-small-en-v1.5-ane4d", ane_op_pct: 99.56 } },
                      gpu: { gpu_power_watts: 0.12 },
                      watched_workspaces: ["/repo"],
                      index_stats: { total_chunks: 1561 },
                      memory_stats: { stats: { total_memories: 7 } },
                    }),
                  },
                ],
              },
            };
          } else if (req.method === "tools/call" && req.params.name === "fail_tool") {
            resp = {
              jsonrpc: "2.0",
              id: req.id,
              result: { isError: true, content: [{ type: "text", text: "boom" }] },
            };
          } else {
            resp = {
              jsonrpc: "2.0",
              id: req.id,
              error: { code: -32601, message: "Method not found" },
            };
          }
          socket.write(`${JSON.stringify(resp)}\n`);
        }
      });
    });
    server.listen(sockPath, () => resolve(server));
  });
}

test("udsClient connects, registers workspace, calls tools, and handles errors", async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "ane-vscode-test-"));
  const sock = path.join(dir, "daemon.sock");
  assert.equal(await isDaemonAlive(sock), false);

  const seen = [];
  const server = await startMockDaemon(sock, seen);
  try {
    assert.equal(await isDaemonAlive(sock), true);
    const reg = await registerWorkspace(sock, "/repo", true, true);
    assert.equal(reg.workspace, "/repo");

    seen.length = 0;
    const statusNoReg = await callMcpTool(sock, "ane_status", {}, "/repo", { register: false });
    assert.equal(statusNoReg.index_stats.total_chunks, 1561);
    assert.deepEqual(seen, ["tools/call"]);

    seen.length = 0;
    const status = await callMcpTool(sock, "ane_status", {}, "/repo");
    assert.equal(status.index_stats.total_chunks, 1561);
    assert.deepEqual(seen, ["ane/register_workspace", "tools/call"]);

    assert.equal(
      resolveDashboardUrl({ dashboard_url: "http://127.0.0.1:9999/dashboard" }, "http://127.0.0.1:8765/dashboard"),
      "http://127.0.0.1:9999/dashboard",
    );
    assert.equal(
      resolveDashboardUrl({ dashboard_url: "https://evil.example.com/phish" }, "http://127.0.0.1:8765/dashboard"),
      "http://127.0.0.1:8765/dashboard",
    );

    const bar = formatStatusBar(status);
    assert.ok(bar.text.includes("99.6%"));
    assert.ok(bar.text.includes("0.12W"));
    assert.ok(bar.tooltip.includes("Shared memories: 7"));

    const offline = formatStatusBar(null);
    assert.ok(offline.text.includes("offline"));

    await assert.rejects(() => callMcpTool(sock, "fail_tool", {}), /boom/);
  } finally {
    server.close();
    fs.rmSync(dir, { recursive: true, force: true });
  }
});
