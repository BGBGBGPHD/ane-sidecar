# ane-sidecar-mcp

Zero-dependency npm stdio launcher for [`ane-sidecar`](https://github.com/BGBGBGPHD/ane-sidecar), the local Apple Neural Engine retrieval, reranking, and cross-agent memory MCP server (`0` GPU ops, no Xcode, no runtime Python).

## Prerequisites (Apple Silicon macOS)

Install the native `ane-sidecar` binary once:

```bash
brew tap BGBGBGPHD/ane-sidecar && brew install ane-sidecar
# or:
curl -fsSL https://raw.githubusercontent.com/BGBGBGPHD/ane-sidecar/main/scripts/install.sh | sh
```

## Usage

```bash
npx -y ane-sidecar-mcp --workspace .
```
