#!/usr/bin/env bash
# Clean CoreML/ANE E5RT caches created by Cargo test binaries and stale temp model bundles.
# Environment:
#   TMP_MIN_AGE_MINUTES  Minimum age in minutes for temp .mlmodelc/.mlpackage cleanup (default: 1440 = 24h).
set -u

tmp_min_age="${TMP_MIN_AGE_MINUTES:-1440}"
removed=0

# Skip test cache dirs if matching test binaries are currently executing.
if pgrep -f '/(local_models_parity|tmp_ab_bench)-[0-9a-f]+' >/dev/null 2>&1; then
  echo "clean-ane-cache: test binary still running, skipped test cache dirs"
else
  for dir in "$HOME"/Library/Caches/local_models_parity-* "$HOME"/Library/Caches/tmp_ab_bench-*; do
    [ -e "$dir" ] || continue
    if [ -d "$dir" ] && [ ! -L "$dir" ]; then
      if rm -rf "$dir"; then
        removed=$((removed + 1))
      else
        echo "clean-ane-cache: warning: failed to remove $dir" >&2
      fi
    fi
  done
fi

tmpdir="$(getconf DARWIN_USER_TEMP_DIR 2>/dev/null || true)"
if [ -z "$tmpdir" ]; then
  tmpdir="${TMPDIR:-}"
fi
if [ -n "$tmpdir" ] && [ -d "$tmpdir" ]; then
  find "$tmpdir" -maxdepth 1 \( -name '*.mlmodelc' -o -name '*.mlpackage' \) -mmin "+$tmp_min_age" -exec rm -rf {} + 2>/dev/null || true
fi

if [ "$removed" -gt 0 ]; then
  echo "clean-ane-cache: removed $removed test cache dir(s)"
fi
