#!/usr/bin/env node
"use strict";

const { spawn, spawnSync } = require("child_process");
const fs = require("fs");
const os = require("os");
const path = require("path");

function findBinary() {
  const candidates = [];
  if (process.env.ANE_SIDECAR_BIN) {
    candidates.push(process.env.ANE_SIDECAR_BIN);
  }
  const probe = spawnSync("/usr/bin/which", ["ane-sidecar"], { encoding: "utf8" });
  if (probe.status === 0 && probe.stdout.trim()) {
    candidates.push(probe.stdout.trim());
  }
  candidates.push(
    path.join(os.homedir(), ".local", "bin", "ane-sidecar"),
    "/opt/homebrew/bin/ane-sidecar",
    "/usr/local/bin/ane-sidecar",
  );
  for (const p of candidates) {
    if (p && fs.existsSync(p)) {
      try {
        fs.accessSync(p, fs.constants.X_OK);
        return p;
      } catch {
        // continue searching
      }
    }
  }
  return null;
}

if (process.platform !== "darwin" || process.arch !== "arm64") {
  process.stderr.write(
    `ane-sidecar-mcp requires Apple Silicon macOS (darwin/arm64), detected ${process.platform}/${process.arch}.\n`,
  );
  process.exit(1);
}

const bin = findBinary();
if (!bin) {
  process.stderr.write(
    [
      "ane-sidecar binary not found.",
      "Install it first with either:",
      "  brew tap BGBGBGPHD/ane-sidecar && brew install ane-sidecar",
      "  curl -fsSL https://raw.githubusercontent.com/BGBGBGPHD/ane-sidecar/main/scripts/install.sh | sh",
      "Or set ANE_SIDECAR_BIN=/path/to/ane-sidecar.",
      "",
    ].join("\n"),
  );
  process.exit(1);
}

const userArgs = process.argv.slice(2);
const args = userArgs.length > 0 && userArgs[0] === "mcp" ? userArgs : ["mcp", ...userArgs];

const child = spawn(bin, args, { stdio: "inherit" });
child.on("exit", (code, signal) => {
  if (signal) {
    process.kill(process.pid, signal);
  } else {
    process.exit(code == null ? 0 : code);
  }
});
child.on("error", (err) => {
  process.stderr.write(`Failed to launch ane-sidecar (${bin}): ${err.message}\n`);
  process.exit(1);
});
