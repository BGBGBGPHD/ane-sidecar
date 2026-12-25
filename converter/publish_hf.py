#!/usr/bin/env python3
"""Package converted CoreML ANE models and optionally publish them to HuggingFace Hub."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import sys
import tarfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_MODELS_DIR = Path("~/.ane-sidecar/models").expanduser()
DEFAULT_OUT_DIR = Path("dist/hf-release")
DEFAULT_REPO = "ane-sidecar/ane-sidecar-models"


def _detect_compat_mode(manifest: dict[str, Any], model_dir: Path) -> str:
    explicit = manifest.get("compat_mode")
    if explicit:
        return str(explicit)
    if manifest.get("bucket_files"):
        return "macos14"
    if not (model_dir / manifest.get("model_file", "model.mlpackage")).exists():
        if list(model_dir.glob("model_*.mlpackage")):
            return "macos14"
    return "macos15"


def _collect_model_entries(model_dir: Path, manifest: dict[str, Any], compat_mode: str) -> list[Path]:
    """Return ordered list of relative paths inside model_dir to include in the release tarball."""
    tokenizer_file = manifest.get("tokenizer_file", "tokenizer.json")
    manifest_path = model_dir / "model_manifest.json"
    tokenizer_path = model_dir / tokenizer_file

    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing manifest: {manifest_path}")
    if not tokenizer_path.is_file():
        raise FileNotFoundError(f"Missing tokenizer: {tokenizer_path}")

    rel_entries: list[Path] = []
    if compat_mode == "macos14":
        bucket_files = manifest.get("bucket_files")
        if isinstance(bucket_files, dict) and bucket_files:
            pkg_names = sorted(set(str(v) for v in bucket_files.values()))
        else:
            pkg_names = sorted(p.name for p in model_dir.glob("model_*.mlpackage") if p.is_dir())
        if not pkg_names:
            raise FileNotFoundError(f"No model_*.mlpackage directories found in {model_dir}")
        for pkg_name in pkg_names:
            pkg_path = model_dir / pkg_name
            if not pkg_path.exists():
                raise FileNotFoundError(f"Missing package declared in manifest: {pkg_path}")
            rel_entries.append(Path(pkg_name))
    else:
        model_file = str(manifest.get("model_file", "model.mlpackage"))
        pkg_path = model_dir / model_file
        if not pkg_path.exists():
            raise FileNotFoundError(f"Missing model package: {pkg_path}")
        rel_entries.append(Path(model_file))

    rel_entries.append(Path(tokenizer_file))
    rel_entries.append(Path("model_manifest.json"))
    return rel_entries


def _add_path_deterministic(
    tf: tarfile.TarFile,
    src_path: Path,
    arcname: str,
) -> None:
    """Recursively add a file or directory to tarfile with deterministic metadata."""
    info = tarfile.TarInfo(name=arcname)
    info.uid = 0
    info.gid = 0
    info.uname = ""
    info.gname = ""
    info.mtime = 0

    if src_path.is_dir():
        info.type = tarfile.DIRTYPE
        info.mode = 0o755
        tf.addfile(info)
        for child_name in sorted(os.listdir(src_path)):
            if child_name == ".DS_Store":
                continue
            child = src_path / child_name
            if child.is_symlink():
                continue
            _add_path_deterministic(tf, child, f"{arcname}/{child_name}")
    elif src_path.is_file():
        info.type = tarfile.REGTYPE
        info.mode = 0o644
        info.size = src_path.stat().st_size
        with src_path.open("rb") as f:
            tf.addfile(info, f)
    else:
        raise ValueError(f"Unsupported path type while archiving: {src_path}")


def _package_model_tarball(
    name: str,
    model_dir: Path,
    entries: list[Path],
    out_path: Path,
) -> tuple[str, int]:
    """Create deterministic <name>.tar.gz and return (sha256_hex, size_bytes)."""
    tmp_path = out_path.with_suffix(out_path.suffix + f".tmp-{os.getpid()}")
    try:
        with tmp_path.open("wb") as raw_f:
            with gzip.GzipFile(filename="", mode="wb", fileobj=raw_f, mtime=0, compresslevel=6) as gz_f:
                with tarfile.open(fileobj=gz_f, mode="w", format=tarfile.GNU_FORMAT) as tf:
                    root_info = tarfile.TarInfo(name=name)
                    root_info.type = tarfile.DIRTYPE
                    root_info.mode = 0o755
                    root_info.uid = 0
                    root_info.gid = 0
                    root_info.uname = ""
                    root_info.gname = ""
                    root_info.mtime = 0
                    tf.addfile(root_info)

                    for rel in entries:
                        arcname = f"{name}/{rel.as_posix()}"
                        _add_path_deterministic(tf, model_dir / rel, arcname)
        tmp_path.replace(out_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)

    hasher = hashlib.sha256()
    size_bytes = 0
    with out_path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            hasher.update(chunk)
            size_bytes += len(chunk)
    return hasher.hexdigest(), size_bytes


def _discover_models(models_dir: Path, filter_names: list[str] | None) -> list[str]:
    if not models_dir.is_dir():
        raise FileNotFoundError(f"Models directory does not exist: {models_dir}")
    if filter_names is not None:
        missing = [n for n in filter_names if not (models_dir / n / "model_manifest.json").is_file()]
        if missing:
            raise FileNotFoundError(
                f"Requested model(s) not found or missing model_manifest.json in {models_dir}: {missing}"
            )
        return sorted(dict.fromkeys(filter_names))
    names = [
        p.name
        for p in sorted(models_dir.iterdir())
        if p.is_dir() and not p.name.startswith(".") and (p / "model_manifest.json").is_file()
    ]
    if not names:
        raise FileNotFoundError(f"No models with model_manifest.json found in {models_dir}")
    return names


def _build_readme(repo: str, generated_at: str, records: list[dict[str, Any]]) -> str:
    rows = []
    for m in records:
        buckets_str = ",".join(str(b) for b in m["buckets"])
        rows.append(
            f"| `{m['name']}` | `{m['hf_id']}` | {m['kind']} | {m['dim']} | "
            f"{buckets_str} | `{m['quantize']}` | `{m['compat_mode']}` | "
            f"{m['size_mb']:.2f} MB | {m['ane_op_pct']:.2f}% | {m['gpu_ops']} |"
        )
    table = "\n".join(rows)
    pull_examples = "\n".join(f"ane-sidecar pull {m['name']}" for m in records)
    return f"""---
library_name: coreml
tags:
  - coreml
  - apple-neural-engine
  - ane
  - embeddings
  - reranker
  - ane-sidecar
---

# {repo}

Pre-converted CoreML (`.mlpackage`) embedding and reranking models optimized for the **Apple Neural Engine (ANE)** via [`ane-sidecar`](https://github.com/BGBGBGPHD/ane-sidecar).

- Generated: `{generated_at}`
- Registry: `registry.json`
- Checksums: `SHA256SUMS.txt`

## Pre-Converted Models

| Model | Source HF Model | Kind | Dim | Buckets | Quantize | Compat | Size | M4 ANE Op % | GPU Ops |
| --- | --- | --- | ---: | --- | --- | --- | ---: | ---: | ---: |
{table}

## Pull With `ane-sidecar`

```bash
{pull_examples}
```

Or specify a custom repository mirror:

```bash
ane-sidecar pull {records[0]['name']} --repo {repo}
```

## Manual Verification

```bash
shasum -a 256 -c SHA256SUMS.txt
```

Each archive extracts cleanly into `<name>/` containing `model.mlpackage` (or `model_*.mlpackage` for `macos14` packages), `tokenizer.json`, and `model_manifest.json`.
"""


def _upload_to_hf(out_dir: Path, repo: str, private: bool) -> None:
    from huggingface_hub import HfApi, get_token
    from huggingface_hub.errors import HfHubHTTPError, LocalTokenNotFoundError, RepositoryNotFoundError

    token = os.environ.get("HF_TOKEN") or get_token()
    if not token:
        raise RuntimeError(
            "HuggingFace authentication token not found. "
            "Set the HF_TOKEN environment variable or run `huggingface-cli login` before publishing."
        )

    api = HfApi(token=token)
    try:
        api.repo_info(repo_id=repo, repo_type="model")
    except RepositoryNotFoundError:
        print(f"Repository '{repo}' not found; creating it (private={private})...")
        try:
            api.create_repo(repo_id=repo, repo_type="model", private=private, exist_ok=True)
        except (LocalTokenNotFoundError, HfHubHTTPError) as exc:
            raise RuntimeError(
                f"Failed to create HuggingFace repo '{repo}': {exc}. "
                "Verify HF_TOKEN has write permissions for this namespace."
            ) from exc
    except (LocalTokenNotFoundError, HfHubHTTPError) as exc:
        raise RuntimeError(
            f"Failed to access HuggingFace repo '{repo}': {exc}. "
            "Verify HF_TOKEN is valid and has access."
        ) from exc

    print(f"Uploading {out_dir} -> https://huggingface.co/{repo} ...")
    try:
        api.upload_folder(
            repo_id=repo,
            repo_type="model",
            folder_path=str(out_dir),
            commit_message=f"Publish ane-sidecar CoreML models ({datetime.now(timezone.utc).strftime('%Y-%m-%d')})",
        )
    except (LocalTokenNotFoundError, HfHubHTTPError) as exc:
        raise RuntimeError(
            f"Upload to '{repo}' failed: {exc}. "
            "Verify HF_TOKEN has write permissions."
        ) from exc
    print(f"Successfully uploaded release to https://huggingface.co/{repo}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Package converted CoreML ANE models for HuggingFace Hub distribution."
    )
    parser.add_argument(
        "--models-dir",
        type=str,
        default=str(DEFAULT_MODELS_DIR),
        help="Directory containing converted model subdirectories (default: ~/.ane-sidecar/models)",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=str(DEFAULT_OUT_DIR),
        help="Output staging directory for tarballs and metadata (default: dist/hf-release)",
    )
    parser.add_argument(
        "--models",
        type=str,
        default=None,
        help="Optional comma-separated list of model directory names to package",
    )
    parser.add_argument(
        "--repo",
        type=str,
        default=DEFAULT_REPO,
        help=f"Target HuggingFace repo id (default: {DEFAULT_REPO})",
    )
    parser.add_argument(
        "--package-only",
        action="store_true",
        help="Build tarballs, registry.json, SHA256SUMS.txt, and README.md without uploading",
    )
    parser.add_argument(
        "--private",
        action="store_true",
        help="Create the HuggingFace repository as private if it does not already exist",
    )
    args = parser.parse_args()

    models_dir = Path(args.models_dir).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    filter_names = (
        [x.strip() for x in args.models.split(",") if x.strip()]
        if args.models is not None
        else None
    )

    selected_models = _discover_models(models_dir, filter_names)
    out_dir.mkdir(parents=True, exist_ok=True)

    records: list[dict[str, Any]] = []
    sha_lines: list[str] = []

    for name in selected_models:
        model_dir = models_dir / name
        manifest_path = model_dir / "model_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        compat_mode = _detect_compat_mode(manifest, model_dir)
        entries = _collect_model_entries(model_dir, manifest, compat_mode)

        filename = f"{name}.tar.gz"
        tarball_path = out_dir / filename
        sha256_hex, size_bytes = _package_model_tarball(name, model_dir, entries, tarball_path)
        size_mb = round(size_bytes / (1024 * 1024), 2)

        compute_plan = manifest.get("compute_plan") or {}
        record = {
            "name": manifest.get("name", name),
            "hf_id": manifest["hf_id"],
            "kind": manifest["kind"],
            "dim": int(manifest["dim"]),
            "buckets": [int(b) for b in manifest["buckets"]],
            "max_length": int(manifest.get("max_length", max(manifest["buckets"]))),
            "quantize": str(manifest.get("quantize", "none")),
            "compat_mode": compat_mode,
            "filename": filename,
            "sha256": sha256_hex,
            "size_bytes": size_bytes,
            "size_mb": size_mb,
            "ane_op_pct": float(compute_plan.get("ane_op_pct", 0.0)),
            "gpu_ops": int(compute_plan.get("gpu_ops", 0)),
        }
        records.append(record)
        sha_lines.append(f"{sha256_hex}  {filename}")
        print(
            f"Packaged {filename} ({size_mb:.2f} MB, sha256={sha256_hex[:12]}..., "
            f"compat={compat_mode}, ANE={record['ane_op_pct']:.2f}%)"
        )

    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    registry = {
        "repo": args.repo,
        "generated_at": generated_at,
        "models": records,
    }
    registry_path = out_dir / "registry.json"
    registry_path.write_text(json.dumps(registry, indent=2) + "\n", encoding="utf-8")

    sha_path = out_dir / "SHA256SUMS.txt"
    sha_path.write_text("\n".join(sha_lines) + "\n", encoding="utf-8")

    readme_path = out_dir / "README.md"
    readme_path.write_text(_build_readme(args.repo, generated_at, records), encoding="utf-8")

    print(f"Wrote {registry_path}")
    print(f"Wrote {sha_path}")
    print(f"Wrote {readme_path}")

    if not args.package_only:
        _upload_to_hf(out_dir, args.repo, private=args.private)
    else:
        print("Skipping upload (--package-only).")

    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
