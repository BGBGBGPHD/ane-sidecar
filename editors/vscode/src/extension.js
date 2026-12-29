// @ts-check
"use strict";

const path = require("path");
const vscode = require("vscode");
const {
  defaultSocketPath,
  isDaemonAlive,
  ensureDaemon,
  registerWorkspace,
  callMcpTool,
  formatStatusBar,
  resolveDashboardUrl,
} = require("./udsClient");

function getConfig() {
  const cfg = vscode.workspace.getConfiguration("aneSidecar");
  return {
    binaryPath: cfg.get("binaryPath", "ane-sidecar"),
    socketPath: defaultSocketPath(cfg.get("socketPath", "")),
    dashboardUrl: cfg.get("dashboardUrl", "http://127.0.0.1:8765/dashboard"),
    autoStartDaemon: cfg.get("autoStartDaemon", true),
    pollSeconds: Math.max(5, Number(cfg.get("statusBarPollSeconds", 15)) || 15),
  };
}

function primaryWorkspacePath() {
  const folders = vscode.workspace.workspaceFolders;
  return folders && folders.length > 0 ? folders[0].uri.fsPath : undefined;
}

/**
 * Resolve the workspace folder containing `editor`, falling back to the primary folder.
 * @param {vscode.TextEditor | undefined} editor
 * @returns {string | undefined}
 */
function workspacePathForEditor(editor) {
  if (editor && editor.document && editor.document.uri) {
    const folder = vscode.workspace.getWorkspaceFolder(editor.document.uri);
    if (folder) {
      return folder.uri.fsPath;
    }
  }
  return primaryWorkspacePath();
}

/**
 * Open a search hit in the editor and highlight its line range.
 * @param {string} workspacePath
 * @param {{ file_path: string, start_line?: number, end_line?: number }} hit
 */
async function openHit(workspacePath, hit) {
  const fullPath = path.isAbsolute(hit.file_path)
    ? hit.file_path
    : path.join(workspacePath, hit.file_path);
  const doc = await vscode.workspace.openTextDocument(fullPath);
  const editor = await vscode.window.showTextDocument(doc);
  const start = Math.max(0, (hit.start_line || 1) - 1);
  const end = Math.max(start, (hit.end_line || hit.start_line || 1) - 1);
  const range = new vscode.Range(start, 0, end, doc.lineAt(Math.min(end, doc.lineCount - 1)).text.length);
  editor.selection = new vscode.Selection(range.start, range.end);
  editor.revealRange(range, vscode.TextEditorRevealType.InCenter);
}

/**
 * @param {vscode.ExtensionContext} context
 */
function activate(context) {
  const output = vscode.window.createOutputChannel("ANE-Sidecar");
  const statusBar = vscode.window.createStatusBarItem(vscode.StatusBarAlignment.Right, 100);
  /** @type {Record<string, any> | null} */
  let lastStatus = null;
  statusBar.command = "aneSidecar.quickMenu";
  statusBar.text = "$(cpu) ANE ...";
  statusBar.show();
  context.subscriptions.push(output, statusBar);

  async function readySocket() {
    const cfg = getConfig();
    if (!(await isDaemonAlive(cfg.socketPath))) {
      if (!cfg.autoStartDaemon) {
        throw new Error(`ANE-Sidecar daemon is not running (${cfg.socketPath})`);
      }
      await ensureDaemon(cfg.binaryPath, cfg.socketPath);
    }
    return cfg.socketPath;
  }

  async function syncWorkspaces() {
    try {
      const cfg = getConfig();
      if (!(await isDaemonAlive(cfg.socketPath))) {
        return;
      }
      const folders = vscode.workspace.workspaceFolders || [];
      for (let i = 0; i < folders.length; i += 1) {
        await registerWorkspace(cfg.socketPath, folders[i].uri.fsPath, true, i === 0);
      }
    } catch (err) {
      output.appendLine(`workspace sync error: ${err.message}`);
    }
  }

  async function refreshStatus() {
    try {
      const cfg = getConfig();
      if (!(await isDaemonAlive(cfg.socketPath))) {
        lastStatus = null;
        const offline = formatStatusBar(null);
        statusBar.text = offline.text;
        statusBar.tooltip = offline.tooltip;
        return;
      }
      const status = await callMcpTool(
        cfg.socketPath,
        "ane_status",
        {},
        undefined,
        { register: false },
      );
      lastStatus = status;
      const formatted = formatStatusBar(status);
      statusBar.text = formatted.text;
      statusBar.tooltip = formatted.tooltip;
    } catch (err) {
      statusBar.text = "$(cpu) ANE error";
      statusBar.tooltip = `ANE-Sidecar error: ${err.message}`;
    }
  }

  async function withErrors(label, fn) {
    try {
      await fn();
    } catch (err) {
      output.appendLine(`[${label}] ${err.message}`);
      vscode.window.showErrorMessage(`ANE-Sidecar: ${err.message}`);
    }
  }

  context.subscriptions.push(
    vscode.commands.registerCommand("aneSidecar.quickMenu", async () => {
      const choice = await vscode.window.showQuickPick(
        [
          { label: "$(search) Semantic Search", cmd: "aneSidecar.semanticSearch" },
          { label: "$(copy) Pack Context to Clipboard", cmd: "aneSidecar.packContext" },
          { label: "$(references) Find Similar Code", cmd: "aneSidecar.findSimilar" },
          { label: "$(book) Recall Shared Memory", cmd: "aneSidecar.recallMemory" },
          { label: "$(note-add) Remember Note or Selection", cmd: "aneSidecar.rememberNote" },
          { label: "$(graph) Open Web Dashboard", cmd: "aneSidecar.openDashboard" },
          { label: "$(shield) Show MLComputePlan Audit", cmd: "aneSidecar.showAudit" },
          { label: "$(play) Start Shared Daemon", cmd: "aneSidecar.startDaemon" },
        ],
        { placeHolder: "ANE-Sidecar actions" },
      );
      if (choice) {
        await vscode.commands.executeCommand(choice.cmd);
      }
    }),

    vscode.commands.registerCommand("aneSidecar.startDaemon", () =>
      withErrors("startDaemon", async () => {
        const cfg = getConfig();
        await ensureDaemon(cfg.binaryPath, cfg.socketPath);
        await syncWorkspaces();
        await refreshStatus();
        vscode.window.showInformationMessage("ANE-Sidecar shared daemon is running.");
      }),
    ),

    vscode.commands.registerCommand("aneSidecar.semanticSearch", () =>
      withErrors("semanticSearch", async () => {
        const ws = workspacePathForEditor(vscode.window.activeTextEditor);
        if (!ws) {
          throw new Error("Open a workspace folder first.");
        }
        const query = await vscode.window.showInputBox({
          prompt: "Semantic search query (hybrid ANE + BM25 + rerank)",
        });
        if (!query) {
          return;
        }
        const sock = await readySocket();
        const res = await callMcpTool(sock, "ane_search", { query, path: ws, top_k: 12 }, ws);
        const hits = Array.isArray(res && res.hits) ? res.hits : [];
        if (hits.length === 0) {
          vscode.window.showInformationMessage("No matches found.");
          return;
        }
        const picked = await vscode.window.showQuickPick(
          hits.map((h) => ({
            label: `${h.file_path}:${h.start_line}-${h.end_line}`,
            description: `score=${typeof h.score === "number" ? h.score.toFixed(3) : "?"}`,
            detail: String(h.snippet || "").replace(/\s+/g, " ").slice(0, 140),
            hit: h,
          })),
          { placeHolder: `Select a match for "${query}"` },
        );
        if (picked) {
          await openHit(ws, picked.hit);
        }
      }),
    ),

    vscode.commands.registerCommand("aneSidecar.packContext", () =>
      withErrors("packContext", async () => {
        const ws = workspacePathForEditor(vscode.window.activeTextEditor);
        if (!ws) {
          throw new Error("Open a workspace folder first.");
        }
        const query = await vscode.window.showInputBox({
          prompt: "Task query to pack context for",
        });
        if (!query) {
          return;
        }
        const sock = await readySocket();
        const res = await callMcpTool(
          sock,
          "ane_pack_context",
          { query, path: ws, max_tokens: 4000, include_memories: true },
          ws,
        );
        await vscode.env.clipboard.writeText(String((res && res.packed_markdown) || ""));
        vscode.window.showInformationMessage(
          `Copied packed context (~${(res && res.total_tokens_est) || 0} tokens) to clipboard.`,
        );
      }),
    ),

    vscode.commands.registerCommand("aneSidecar.findSimilar", () =>
      withErrors("findSimilar", async () => {
        const editor = vscode.window.activeTextEditor;
        const ws = workspacePathForEditor(editor);
        if (!editor || !ws) {
          throw new Error("Open a file inside a workspace and select lines first.");
        }
        const sel = editor.selection;
        const startLine = sel.start.line + 1;
        const endLine = sel.end.line + 1;
        const sock = await readySocket();
        const res = await callMcpTool(
          sock,
          "ane_find_similar",
          {
            file: editor.document.uri.fsPath,
            start_line: startLine,
            end_line: endLine,
            path: ws,
            top_k: 10,
          },
          ws,
        );
        const hits = Array.isArray(res && res.hits) ? res.hits : [];
        if (hits.length === 0) {
          vscode.window.showInformationMessage("No similar chunks found.");
          return;
        }
        const picked = await vscode.window.showQuickPick(
          hits.map((h) => ({
            label: `${h.file_path}:${h.start_line}-${h.end_line}`,
            description: `sim=${typeof h.vector_score === "number" ? h.vector_score.toFixed(3) : "?"}`,
            detail: String(h.snippet || "").replace(/\s+/g, " ").slice(0, 140),
            hit: h,
          })),
          { placeHolder: "Similar code chunks across workspace" },
        );
        if (picked) {
          await openHit(ws, picked.hit);
        }
      }),
    ),

    vscode.commands.registerCommand("aneSidecar.recallMemory", () =>
      withErrors("recallMemory", async () => {
        const query = await vscode.window.showInputBox({
          prompt: "Search shared cross-agent memories",
        });
        if (!query) {
          return;
        }
        const sock = await readySocket();
        const res = await callMcpTool(
          sock,
          "ane_recall",
          { query, top_k: 8 },
          workspacePathForEditor(vscode.window.activeTextEditor),
        );
        const items = Array.isArray(res && res.memories) ? res.memories : [];
        if (items.length === 0) {
          vscode.window.showInformationMessage("No matching memories.");
          return;
        }
        output.clear();
        output.appendLine(`Recalled ${items.length} memory item(s) for "${query}":\n`);
        for (const item of items) {
          const m = item.memory || {};
          output.appendLine(`#${m.id} [${m.scope}] (${(m.tags || []).join(", ")}) score=${Number(item.score || 0).toFixed(3)}`);
          output.appendLine(`  ${m.content}\n`);
        }
        output.show(true);
      }),
    ),

    vscode.commands.registerCommand("aneSidecar.rememberNote", () =>
      withErrors("rememberNote", async () => {
        const editor = vscode.window.activeTextEditor;
        const selected = editor && !editor.selection.isEmpty ? editor.document.getText(editor.selection).trim() : "";
        const content = await vscode.window.showInputBox({
          prompt: "Memory to save for Antigravity, WorkBuddy, and Codex",
          value: selected,
        });
        if (!content) {
          return;
        }
        const sock = await readySocket();
        const res = await callMcpTool(
          sock,
          "ane_remember",
          { content, source: "vscode" },
          workspacePathForEditor(editor),
        );
        const created = res && res.created ? "Saved" : "Updated";
        vscode.window.showInformationMessage(`${created} shared memory #${res && res.memory && res.memory.id}.`);
        await refreshStatus();
      }),
    ),

    vscode.commands.registerCommand("aneSidecar.openDashboard", async () => {
      const cfg = getConfig();
      const targetUrl = resolveDashboardUrl(lastStatus, cfg.dashboardUrl);
      await vscode.env.openExternal(vscode.Uri.parse(targetUrl));
    }),

    vscode.commands.registerCommand("aneSidecar.showAudit", () =>
      withErrors("showAudit", async () => {
        const sock = await readySocket();
        const audit = await callMcpTool(sock, "ane_audit", {}, primaryWorkspacePath());
        output.clear();
        output.appendLine(JSON.stringify(audit, null, 2));
        output.show(true);
      }),
    ),

    vscode.workspace.onDidChangeWorkspaceFolders(() => {
      void syncWorkspaces().then(refreshStatus);
    }),
  );

  void syncWorkspaces().then(refreshStatus);
  const pollMs = getConfig().pollSeconds * 1000;
  const timer = setInterval(() => {
    void refreshStatus();
  }, pollMs);
  context.subscriptions.push({ dispose: () => clearInterval(timer) });
}

function deactivate() {}

module.exports = { activate, deactivate };
