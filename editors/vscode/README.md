# ANE-Sidecar VS Code Extension

Lightweight zero-dependency VS Code extension that connects directly to the shared `ane-sidecar` Unix domain socket daemon (`~/.ane-sidecar/daemon.sock`).

## Features

- Status bar pill displaying live ANE op coverage %, GPU watts, watched workspace count, indexed chunks, and shared memories.
- Auto-registers opened workspace folders with the shared daemon for live incremental indexing.
- Commands (`Cmd+Shift+P`):
  - `ANE-Sidecar: Semantic Search` (hybrid ANE + BM25 + rerank, jumps directly to line range)
  - `ANE-Sidecar: Pack Context to Clipboard` (`ane_pack_context`, token-budgeted markdown)
  - `ANE-Sidecar: Find Similar Code` (also in editor right-click menu when text is selected)
  - `ANE-Sidecar: Recall Shared Memory` / `Remember Note or Selection` (shared with Antigravity, WorkBuddy, Codex)
  - `ANE-Sidecar: Open Web Dashboard`
  - `ANE-Sidecar: Show MLComputePlan Audit`
  - `ANE-Sidecar: Start Shared Daemon`

## Run Locally or Package

```bash
# Run in VS Code Extension Development Host (zero npm install needed)
code --extensionDevelopmentPath=editors/vscode

# Run unit tests
node --test editors/vscode/test/udsClient.test.js

# Optional: package a .vsix
cd editors/vscode && npx @vscode/vsce package
```
