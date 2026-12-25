---
name: Bug report
description: Report a crash, incorrect output, silent CPU/GPU fallback, or unexpected behavior in ane-sidecar.
title: "[Bug]: "
labels: ["bug"]
assignees: []
---

## Summary

A clear and concise description of what went wrong.

## Environment

- **Mac chip**: <!-- e.g. M1 / M1 Pro / M2 / M3 Max / M4 -->
- **Unified memory**: <!-- e.g. 16 GB -->
- **macOS version**: <!-- output of `sw_vers` -->
- **ane-sidecar version**: <!-- output of `ane-sidecar --version` or commit SHA -->
- **Install method**: <!-- Release tarball / Homebrew / `cargo build --release` -->
- **Model(s) affected**: <!-- e.g. bge-small-en-v1.5, ms-marco-minilm-l6 -->
- **Compute target**: <!-- e.g. ane / gpu / cpu -->

## `MLComputePlan` Audit Output

Please attach the output of:

```bash
ane-sidecar audit --model <model-name> --compute ane --json
```

```json
paste JSON output here
```

## Steps to Reproduce

1. Run '...'
2. Pass input / request '...'
3. Observe '...'

## Expected Behavior

What you expected to happen.

## Actual Behavior / Logs

Paste relevant stderr output, HTTP responses, or stack traces.
