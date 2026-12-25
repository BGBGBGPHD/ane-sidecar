#!/usr/bin/env bash
# End-to-end smoke test for a running ane-sidecar HTTP server.
#
# Usage:
#   ./examples/curl_demo.sh [BASE_URL]
#
# Defaults:
#   BASE_URL     = http://127.0.0.1:8765
#   MODEL        = bge-small-en-v1.5
#   RERANK_MODEL = ms-marco-minilm-l6
#   SEARCH_PATH  = .

set -euo pipefail

BASE_URL="${1:-http://127.0.0.1:8765}"
BASE_URL="${BASE_URL%/}"
MODEL="${MODEL:-bge-small-en-v1.5}"
RERANK_MODEL="${RERANK_MODEL:-ms-marco-minilm-l6}"
SEARCH_PATH="${SEARCH_PATH:-.}"

request() {
  local method="$1"
  local path="$2"
  local body="${3:-}"
  local raw code payload

  if [[ -n "$body" ]]; then
    raw="$(curl -sS -X "$method" "${BASE_URL}${path}" \
      -H "Content-Type: application/json" \
      -d "$body" \
      -w $'\n%{http_code}')"
  else
    raw="$(curl -sS -X "$method" "${BASE_URL}${path}" \
      -w $'\n%{http_code}')"
  fi

  code="${raw##*$'\n'}"
  payload="${raw%$'\n'*}"

  if [[ ! "$code" =~ ^2[0-9][0-9]$ ]]; then
    echo "FAIL: ${method} ${path} -> HTTP ${code}" >&2
    echo "${payload}" >&2
    return 1
  fi
  printf '%s' "$payload"
}

echo "=== ANE-Sidecar Smoke Test (${BASE_URL}) ==="

echo "[1/9] GET /health"
RESP="$(request GET /health)"
python3 - "$RESP" <<'PY'
import json, sys
data = json.loads(sys.argv[1])
assert data.get("status") == "ok", f"unexpected status: {data}"
print(f"  OK status={data['status']} device={data.get('device')} compute={data.get('compute_target')} embed={data.get('embed_model')} rerank={data.get('rerank_model')}")
PY

echo "[2/9] GET /v1/models"
RESP="$(request GET /v1/models)"
python3 - "$RESP" <<'PY'
import json, sys
data = json.loads(sys.argv[1])
assert data.get("object") == "list" and isinstance(data.get("data"), list), f"unexpected models: {data}"
ids = [m.get("id") for m in data["data"]]
print(f"  OK models={ids}")
PY

echo "[3/9] GET /v1/ane/audit"
RESP="$(request GET /v1/ane/audit)"
python3 - "$RESP" <<'PY'
import json, sys
data = json.loads(sys.argv[1])
assert "embedder" in data and "reranker" in data, f"unexpected audit: {data}"
for role in ("embedder", "reranker"):
    rep = data.get(role)
    if rep:
        print(f"  OK {role}: ANE {rep['ane_ops']}/{rep['total_ops']} ({rep['ane_op_pct']:.1f}%) GPU={rep['gpu_ops']} CPU={rep['cpu_ops']}")
    else:
        print(f"  OK {role}: not loaded")
PY

echo "[4/9] GET /v1/stats"
RESP="$(request GET /v1/stats)"
python3 - "$RESP" <<'PY'
import json, sys
data = json.loads(sys.argv[1])
assert "requests_served" in data and "uptime_secs" in data, f"unexpected stats: {data}"
print(f"  OK requests_served={data['requests_served']} tokens_embedded={data.get('total_tokens_embedded')} uptime_secs={data['uptime_secs']:.2f}")
PY

echo "[5/9] POST /v1/embeddings (batch of 3, float)"
BODY="$(python3 -c 'import json,sys; print(json.dumps({"model": sys.argv[1], "encoding_format": "float", "input": ["Apple Neural Engine embeddings", "Zero GPU CoreML inference", "Sourdough bread starter recipe"]}))' "$MODEL")"
RESP="$(request POST /v1/embeddings "$BODY")"
python3 - "$RESP" <<'PY'
import json, sys
data = json.loads(sys.argv[1])
assert data.get("object") == "list", f"unexpected object: {data}"
items = data.get("data", [])
assert len(items) == 3, f"expected 3 embeddings, got {len(items)}"
dim = len(items[0]["embedding"])
assert all(isinstance(x, (int, float)) for x in items[0]["embedding"]), "expected float list"
print(f"  OK count={len(items)} dim={dim} total_tokens={data['usage']['total_tokens']}")
PY

echo "[6/9] POST /v1/embeddings (Matryoshka dimensions=128, base64)"
BODY="$(python3 -c 'import json,sys; print(json.dumps({"model": sys.argv[1], "dimensions": 128, "encoding_format": "base64", "input": "Matryoshka truncated embedding over base64"}))' "$MODEL")"
RESP="$(request POST /v1/embeddings "$BODY")"
python3 - "$RESP" <<'PY'
import base64, json, struct, sys
data = json.loads(sys.argv[1])
items = data.get("data", [])
assert len(items) == 1, f"expected 1 embedding, got {len(items)}"
b64 = items[0]["embedding"]
assert isinstance(b64, str), f"expected base64 string, got {type(b64).__name__}"
raw = base64.b64decode(b64)
assert len(raw) == 128 * 4, f"expected {128 * 4} bytes (128 float32s), got {len(raw)}"
vec = struct.unpack("<128f", raw)
print(f"  OK base64_chars={len(b64)} decoded_dim={len(vec)} first3={[round(x, 5) for x in vec[:3]]}")
PY

echo "[7/9] POST /v1/rerank"
BODY="$(python3 -c 'import json,sys; print(json.dumps({"model": sys.argv[1], "query": "Apple Neural Engine", "documents": ["pasta recipe", "CoreML executes matrix ops on ANE", "bicycle maintenance"], "top_n": 2, "return_documents": True}))' "$RERANK_MODEL")"
RESP="$(request POST /v1/rerank "$BODY")"
python3 - "$RESP" <<'PY'
import json, sys
data = json.loads(sys.argv[1])
results = data.get("results", [])
assert len(results) == 2, f"expected 2 rerank results, got {len(results)}"
assert "relevance_score" in results[0] and "index" in results[0], f"bad result shape: {results[0]}"
print(f"  OK top_idx={results[0]['index']} top_score={results[0]['relevance_score']:.4f} total_tokens={data['usage']['total_tokens']}")
PY

echo "[8/9] POST /v1/search"
BODY="$(python3 -c 'import json,sys; print(json.dumps({"query": "MLComputePlan neural engine", "path": sys.argv[1], "top_k": 3}))' "$SEARCH_PATH")"
RESP="$(request POST /v1/search "$BODY")"
python3 - "$RESP" <<'PY'
import json, sys
data = json.loads(sys.argv[1])
hits = data.get("hits") if isinstance(data, dict) else None
if hits is None and isinstance(data, dict):
    hits = data.get("results")
assert isinstance(hits, list), f"expected hits/results list, got {data}"
print(f"  OK search_hits={len(hits)}")
PY

echo "[9/9] POST /mcp (initialize + tools/list)"
INIT_BODY='{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05","capabilities":{},"clientInfo":{"name":"curl-demo","version":"0.1.0"}}}'
RESP="$(request POST /mcp "$INIT_BODY")"
python3 - "$RESP" <<'PY'
import json, sys
data = json.loads(sys.argv[1])
assert data.get("jsonrpc") == "2.0" and "result" in data, f"bad MCP initialize response: {data}"
info = data["result"].get("serverInfo", {})
print(f"  OK mcp initialize server={info.get('name')} version={info.get('version')}")
PY

LIST_BODY='{"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}'
RESP="$(request POST /mcp "$LIST_BODY")"
python3 - "$RESP" <<'PY'
import json, sys
data = json.loads(sys.argv[1])
tools = data.get("result", {}).get("tools", [])
assert isinstance(tools, list) and len(tools) > 0, f"expected non-empty tools list, got {data}"
names = [t.get("name") for t in tools]
print(f"  OK mcp tools={names}")
PY

echo "=== All 9 smoke checks passed ==="
