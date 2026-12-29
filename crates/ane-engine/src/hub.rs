//! Local model directory discovery, resolution, and zero-Python Hub bundle pulling.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{bail, ensure, Context, Result};
use serde::Serialize;

use crate::manifest::{has_manifest_file, ModelManifest};

const DEFAULT_HF_REPO: &str = "ane-sidecar/ane-sidecar-models";
const DEFAULT_HF_ENDPOINT: &str = "https://huggingface.co";
const DEFAULT_GH_RELEASE_BASE: &str =
    "https://github.com/BGBGBGPHD/ane-sidecar/releases/download/models-v1";

/// Catalog entry describing a pre-built ANE-sidecar model bundle.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct ModelCatalogEntry {
    pub name: &'static str,
    pub hf_id: &'static str,
    pub kind: &'static str,
    pub dim: usize,
    pub max_length: usize,
    pub quantize: &'static str,
    pub approx_size_mb: u32,
    pub description: &'static str,
}

const MODEL_CATALOG: &[ModelCatalogEntry] = &[
    ModelCatalogEntry {
        name: "bge-small-en-v1.5-ane4d",
        hf_id: "BAAI/bge-small-en-v1.5",
        kind: "embedding",
        dim: 384,
        max_length: 512,
        quantize: "fp16",
        approx_size_mb: 68,
        description: "Recommended default on 16 GB+ Macs: 4D Conv2d English retrieval embedder (FP16, 384-d).",
    },
    ModelCatalogEntry {
        name: "bge-small-en-v1.5",
        hf_id: "BAAI/bge-small-en-v1.5",
        kind: "embedding",
        dim: 384,
        max_length: 512,
        quantize: "fp16",
        approx_size_mb: 67,
        description: "Fast 3D English retrieval embedding model (FP16, 384-d; slightly faster at s=64).",
    },
    ModelCatalogEntry {
        name: "bge-small-en-v1.5-int8",
        hf_id: "BAAI/bge-small-en-v1.5",
        kind: "embedding",
        dim: 384,
        max_length: 512,
        quantize: "int8",
        approx_size_mb: 35,
        description: "Compact W8A16 INT8 English embedder for 8 GB or memory-constrained Macs (384-d).",
    },
    ModelCatalogEntry {
        name: "ms-marco-minilm-l6-ane4d",
        hf_id: "cross-encoder/ms-marco-MiniLM-L-6-v2",
        kind: "reranker",
        dim: 0,
        max_length: 512,
        quantize: "fp16",
        approx_size_mb: 46,
        description: "Recommended default reranker on 16 GB+ Macs: 4D Conv2d MS MARCO cross-encoder (FP16).",
    },
    ModelCatalogEntry {
        name: "ms-marco-minilm-l6",
        hf_id: "cross-encoder/ms-marco-MiniLM-L-6-v2",
        kind: "reranker",
        dim: 0,
        max_length: 512,
        quantize: "fp16",
        approx_size_mb: 46,
        description: "Lightweight 3D MS MARCO cross-encoder reranker (FP16).",
    },
    ModelCatalogEntry {
        name: "paraphrase-multilingual-minilm",
        hf_id: "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        kind: "embedding",
        dim: 384,
        max_length: 512,
        quantize: "fp16",
        approx_size_mb: 235,
        description: "Multilingual semantic similarity embedding model covering 50+ languages.",
    },
    ModelCatalogEntry {
        name: "paraphrase-multilingual-minilm-ane4d",
        hf_id: "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        kind: "embedding",
        dim: 384,
        max_length: 512,
        quantize: "fp16",
        approx_size_mb: 229,
        description: "4D Conv2d channels-first multilingual embedding model covering 50+ languages (FP16, 384-d).",
    },
    ModelCatalogEntry {
        name: "bge-small-zh-v1.5-ane4d",
        hf_id: "BAAI/bge-small-zh-v1.5",
        kind: "embedding",
        dim: 512,
        max_length: 512,
        quantize: "fp16",
        approx_size_mb: 47,
        description: "Recommended Chinese 4D Conv2d retrieval embedder (FP16, 512-d, official Chinese query prefix).",
    },
    ModelCatalogEntry {
        name: "bge-reranker-base-ane4d",
        hf_id: "BAAI/bge-reranker-base",
        kind: "reranker",
        dim: 0,
        max_length: 512,
        quantize: "fp16",
        approx_size_mb: 535,
        description: "4D Conv2d Chinese/English multilingual XLM-RoBERTa cross-encoder reranker (FP16).",
    },
    ModelCatalogEntry {
        name: "qwen3-embedding-0.6b-int8",
        hf_id: "Qwen/Qwen3-Embedding-0.6B",
        kind: "embedding",
        dim: 1024,
        max_length: 1024,
        quantize: "int8",
        approx_size_mb: 573,
        description: "High-accuracy multilingual Qwen3-0.6B embedding model (INT8, 1024-d).",
    },
    ModelCatalogEntry {
        name: "bge-small-zh-v1.5",
        hf_id: "BAAI/bge-small-zh-v1.5",
        kind: "embedding",
        dim: 512,
        max_length: 512,
        quantize: "fp16",
        approx_size_mb: 48,
        description: "Fast Chinese retrieval embedding model (FP16, 512-d).",
    },
];

/// Return the built-in catalog of supported pre-converted ANE models.
pub fn model_catalog() -> &'static [ModelCatalogEntry] {
    MODEL_CATALOG
}

/// Options controlling zero-Python model bundle download and installation.
#[derive(Debug, Clone, Default)]
pub struct PullOptions {
    pub model: String,
    pub url: Option<String>,
    pub repo: Option<String>,
    pub expected_sha256: Option<String>,
    pub models_dir: Option<PathBuf>,
    pub force: bool,
    pub allow_unverified: bool,
}

/// Default Hugging Face repository hosting pre-converted model bundles.
///
/// Honors `ANE_SIDECAR_HF_REPO` if set and non-empty, otherwise `"ane-sidecar/ane-sidecar-models"`.
pub fn default_hf_repo() -> String {
    if let Ok(custom) = std::env::var("ANE_SIDECAR_HF_REPO") {
        let trimmed = custom.trim();
        if !trimmed.is_empty() {
            return trimmed.to_string();
        }
    }
    DEFAULT_HF_REPO.to_string()
}

/// Default Hugging Face endpoint base URL without trailing slash.
///
/// Honors `HF_ENDPOINT` if set and non-empty, otherwise `"https://huggingface.co"`.
pub fn default_hf_endpoint() -> String {
    if let Ok(custom) = std::env::var("HF_ENDPOINT") {
        let trimmed = custom.trim().trim_end_matches('/');
        if !trimmed.is_empty() {
            return trimmed.to_string();
        }
    }
    DEFAULT_HF_ENDPOINT.to_string()
}

/// Default base URL hosting pre-converted model bundle tarballs and `SHA256SUMS.txt`.
///
/// Honors `ANE_SIDECAR_MODEL_BASE_URL`, then `ANE_SIDECAR_HF_REPO` (with `HF_ENDPOINT`),
/// otherwise falls back to the GitHub Releases `models-v1` tag.
pub fn default_model_base_url() -> String {
    if let Ok(custom) = std::env::var("ANE_SIDECAR_MODEL_BASE_URL") {
        let trimmed = custom.trim().trim_end_matches('/');
        if !trimmed.is_empty() {
            return trimmed.to_string();
        }
    }
    if let Ok(custom_repo) = std::env::var("ANE_SIDECAR_HF_REPO") {
        let trimmed = custom_repo.trim().trim_matches('/');
        if !trimmed.is_empty() {
            let endpoint = default_hf_endpoint();
            return format!("{endpoint}/{trimmed}/resolve/main");
        }
    }
    DEFAULT_GH_RELEASE_BASE.to_string()
}

/// Resolve the tarball download URL and whether it came from an explicit custom `--url`.
fn resolve_pull_download_url(
    model_name: &str,
    opts: &PullOptions,
    base_url_env: Option<&str>,
    hf_repo_env: Option<&str>,
    hf_endpoint: &str,
) -> (String, bool) {
    if let Some(u) = opts.url.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        return (u.to_string(), true);
    }
    if let Some(repo) = opts
        .repo
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let endpoint = hf_endpoint.trim_end_matches('/');
        let repo_clean = repo.trim_matches('/');
        return (
            format!("{endpoint}/{repo_clean}/resolve/main/{model_name}.tar.gz"),
            false,
        );
    }
    if let Some(base) = base_url_env
        .map(str::trim)
        .map(|s| s.trim_end_matches('/'))
        .filter(|s| !s.is_empty())
    {
        return (format!("{base}/{model_name}.tar.gz"), false);
    }
    if let Some(repo) = hf_repo_env
        .map(str::trim)
        .map(|s| s.trim_matches('/'))
        .filter(|s| !s.is_empty())
    {
        let endpoint = hf_endpoint.trim_end_matches('/');
        return (
            format!("{endpoint}/{repo}/resolve/main/{model_name}.tar.gz"),
            false,
        );
    }
    (
        format!("{DEFAULT_GH_RELEASE_BASE}/{model_name}.tar.gz"),
        false,
    )
}

/// RAII guard that removes a temporary staging directory on drop (both success and error paths).
struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        if self.0.exists() {
            let _ = fs::remove_dir_all(&self.0);
        }
    }
}

/// Download, verify, extract, validate, and atomically install a pre-built model bundle
/// without Python using macOS system tools (`/usr/bin/curl`, `/usr/bin/shasum`, `/usr/bin/tar`).
pub fn pull_model(opts: &PullOptions) -> Result<PathBuf> {
    let model_name = opts.model.trim();
    validate_model_name(model_name)?;

    let models_dir = opts.models_dir.clone().unwrap_or_else(default_models_dir);
    let target_dir = models_dir.join(model_name);

    if target_dir.is_dir() && has_manifest_file(&target_dir) && !opts.force {
        tracing::info!(
            model = model_name,
            dir = %target_dir.display(),
            "model already installed; skipping download (pass force=true to overwrite)"
        );
        return Ok(target_dir);
    }

    fs::create_dir_all(&models_dir)
        .with_context(|| format!("failed to create models directory {}", models_dir.display()))?;

    let base_url_env = std::env::var("ANE_SIDECAR_MODEL_BASE_URL").ok();
    let hf_repo_env = std::env::var("ANE_SIDECAR_HF_REPO").ok();
    let hf_endpoint = default_hf_endpoint();
    let (download_url, is_custom_url) = resolve_pull_download_url(
        model_name,
        opts,
        base_url_env.as_deref(),
        hf_repo_env.as_deref(),
        &hf_endpoint,
    );

    let temp_dir = allocate_temp_dir(&models_dir, model_name)?;
    let guard = TempDirGuard(temp_dir);
    let tarball_path = guard.path().join("bundle.tar.gz");
    let extract_dir = guard.path().join("extract");
    fs::create_dir_all(&extract_dir).with_context(|| {
        format!(
            "failed to create staging extract directory {}",
            extract_dir.display()
        )
    })?;

    tracing::info!(
        model = model_name,
        url = %download_url,
        dest = %target_dir.display(),
        "downloading model bundle"
    );

    download_with_curl(&download_url, &tarball_path, model_name)?;

    let actual_sha256 = compute_sha256(&tarball_path)?;
    let expected_sha256 = resolve_expected_sha256(
        opts.expected_sha256.as_deref(),
        is_custom_url,
        opts.allow_unverified,
        &download_url,
        model_name,
        guard.path(),
    )?;

    if let Some(expected) = expected_sha256 {
        if actual_sha256 != expected {
            bail!(
                "SHA256 checksum mismatch for model '{model_name}': expected {expected}, got {actual_sha256}. \
                 Aborting installation without modifying {}.",
                target_dir.display()
            );
        }
        tracing::info!(
            model = model_name,
            sha256 = %actual_sha256,
            "verified model bundle SHA256 checksum"
        );
    }

    extract_tar_gz(&tarball_path, &extract_dir)?;

    let extracted_model_dir = find_manifest_dir(&extract_dir)?;
    let manifest = ModelManifest::load_from_dir(&extracted_model_dir).with_context(|| {
        format!(
            "downloaded bundle for '{model_name}' failed manifest validation at {}",
            extracted_model_dir.display()
        )
    })?;

    install_dir_atomic(&extracted_model_dir, &target_dir, guard.path())?;

    tracing::info!(
        model = %manifest.name,
        dir = %target_dir.display(),
        "installed model bundle"
    );

    Ok(target_dir)
}

fn validate_model_name(name: &str) -> Result<()> {
    ensure!(!name.is_empty(), "model name cannot be empty");
    ensure!(
        !name.contains('/')
            && !name.contains('\\')
            && name != "."
            && name != ".."
            && !name.contains(".."),
        "invalid model name '{name}': must be a single path segment without slashes or '..'"
    );
    Ok(())
}

fn allocate_temp_dir(models_dir: &Path, model_name: &str) -> Result<PathBuf> {
    let pid = std::process::id();
    let base = models_dir.join(format!(".pull-{model_name}-{pid}"));
    if !base.exists() {
        fs::create_dir_all(&base)
            .with_context(|| format!("failed to create temp staging dir {}", base.display()))?;
        return Ok(base);
    }
    for attempt in 1..=1000u32 {
        let candidate = models_dir.join(format!(".pull-{model_name}-{pid}-{attempt}"));
        if !candidate.exists() {
            fs::create_dir_all(&candidate).with_context(|| {
                format!("failed to create temp staging dir {}", candidate.display())
            })?;
            return Ok(candidate);
        }
    }
    bail!(
        "failed to allocate unique temp staging directory under {}",
        models_dir.display()
    )
}

fn download_with_curl(url: &str, out_path: &Path, model_name: &str) -> Result<()> {
    let output = Command::new("/usr/bin/curl")
        .args(["-fL", "--retry", "2", "-o"])
        .arg(out_path)
        .arg(url)
        .output()
        .context("failed to execute /usr/bin/curl")?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        bail!(
            "failed to download model '{model_name}' from {url} (curl exit {:?}): {}\n\
             Hints:\n\
             - Override the release mirror base URL with `ANE_SIDECAR_MODEL_BASE_URL=<url>`.\n\
             - Download from a direct tarball via `--url <tarball-url> --sha256 <hex>`.\n\
             - Pull from a Hugging Face repo via `--repo <hf-org/repo>` (and optional `HF_ENDPOINT=https://hf-mirror.com`).\n\
             - For fully offline conversion, use `converter/convert.py` to build a local model directory.",
            output.status.code(),
            stderr.trim()
        );
    }
    Ok(())
}

fn compute_sha256(path: &Path) -> Result<String> {
    let output = Command::new("/usr/bin/shasum")
        .args(["-a", "256"])
        .arg(path)
        .output()
        .context("failed to execute /usr/bin/shasum")?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        bail!(
            "failed to compute SHA256 for {} (shasum exit {:?}): {}",
            path.display(),
            output.status.code(),
            stderr.trim()
        );
    }

    let stdout = String::from_utf8_lossy(&output.stdout);
    let digest = stdout
        .split_whitespace()
        .next()
        .context("unexpected empty output from /usr/bin/shasum")?
        .to_ascii_lowercase();

    ensure!(
        is_valid_sha256_hex(&digest),
        "unexpected SHA256 digest format from /usr/bin/shasum: '{digest}'"
    );
    Ok(digest)
}

fn resolve_expected_sha256(
    explicit: Option<&str>,
    is_custom_url: bool,
    allow_unverified: bool,
    download_url: &str,
    model_name: &str,
    temp_dir: &Path,
) -> Result<Option<String>> {
    if let Some(hex) = explicit.map(str::trim).filter(|s| !s.is_empty()) {
        return Ok(Some(hex.to_ascii_lowercase()));
    }

    if is_custom_url {
        if !allow_unverified {
            bail!(
                "refusing unverified custom URL download for model '{model_name}': \
                 pass `--sha256 <hex>` to verify integrity, or explicitly pass `--allow-unverified` to bypass"
            );
        }
        tracing::warn!(
            model = model_name,
            "no --sha256 provided for custom --url download; proceeding without checksum verification (--allow-unverified)"
        );
        return Ok(None);
    }

    let Some(parent_url) = url_parent_dir(download_url) else {
        return Ok(None);
    };
    let sums_url = format!("{parent_url}/SHA256SUMS.txt");
    let sums_path = temp_dir.join("SHA256SUMS.txt");
    let Ok(output) = Command::new("/usr/bin/curl")
        .args(["-fsSL", "--retry", "1", "-o"])
        .arg(&sums_path)
        .arg(&sums_url)
        .output()
    else {
        return Ok(None);
    };

    if !output.status.success() {
        tracing::warn!(
            model = model_name,
            url = %sums_url,
            "could not fetch SHA256SUMS.txt; proceeding without checksum verification"
        );
        return Ok(None);
    }

    let Ok(contents) = fs::read_to_string(&sums_path) else {
        return Ok(None);
    };
    let target_filename = format!("{model_name}.tar.gz");
    let parsed = parse_sha256_sums(&contents, &target_filename);
    if parsed.is_none() {
        tracing::warn!(
            model = model_name,
            filename = %target_filename,
            "SHA256SUMS.txt fetched but contained no entry for tarball; proceeding without checksum verification"
        );
    }
    Ok(parsed)
}

fn url_parent_dir(url: &str) -> Option<&str> {
    let without_query = url.split(&['?', '#'][..]).next()?;
    let idx = without_query.rfind('/')?;
    if idx == 0 {
        return None;
    }
    Some(&without_query[..idx])
}

fn parse_sha256_sums(contents: &str, filename: &str) -> Option<String> {
    for line in contents.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let mut parts = trimmed.splitn(2, char::is_whitespace);
        let hash = parts.next()?.trim().to_ascii_lowercase();
        let entry = parts
            .next()?
            .trim()
            .trim_start_matches('*')
            .trim_start_matches("./");
        if !is_valid_sha256_hex(&hash) {
            continue;
        }
        if entry == filename || entry.rsplit('/').next() == Some(filename) {
            return Some(hash);
        }
    }
    None
}

fn is_valid_sha256_hex(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

fn extract_tar_gz(tarball_path: &Path, extract_dir: &Path) -> Result<()> {
    // Inspect archive entries before extraction to reject path traversal, symlinks, hardlinks,
    // and special device/fifo nodes.
    let list_output = Command::new("/usr/bin/tar")
        .args(["-tzvf"])
        .arg(tarball_path)
        .output()
        .context("failed to execute /usr/bin/tar -tzvf")?;

    if !list_output.status.success() {
        let stderr = String::from_utf8_lossy(&list_output.stderr);
        bail!(
            "failed to inspect tarball {} (tar exit {:?}): {}",
            tarball_path.display(),
            list_output.status.code(),
            stderr.trim()
        );
    }

    let listing = String::from_utf8_lossy(&list_output.stdout);
    validate_tar_listing(&listing)
        .with_context(|| format!("unsafe tar archive rejected: {}", tarball_path.display()))?;

    let output = Command::new("/usr/bin/tar")
        .args(["-xzf"])
        .arg(tarball_path)
        .args(["-C"])
        .arg(extract_dir)
        .output()
        .context("failed to execute /usr/bin/tar")?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        bail!(
            "failed to extract tarball {} (tar exit {:?}): {}",
            tarball_path.display(),
            output.status.code(),
            stderr.trim()
        );
    }

    verify_extracted_tree(extract_dir)?;
    Ok(())
}

fn validate_tar_listing(listing: &str) -> Result<()> {
    for raw_line in listing.lines() {
        let line = raw_line.trim_end_matches('\r');
        if line.trim().is_empty() {
            continue;
        }
        let (file_type, entry_path) = parse_tar_verbose_entry(line)?;
        match file_type {
            'l' => bail!("archive entry is a forbidden symlink: '{entry_path}'"),
            'h' => bail!("archive entry is a forbidden hardlink: '{entry_path}'"),
            'b' | 'c' | 'p' => {
                bail!("archive entry is a forbidden special file (type '{file_type}'): '{entry_path}'")
            }
            '-' | 'd' => {}
            other => {
                bail!("archive entry has unsupported file type '{other}': '{entry_path}'")
            }
        }
        validate_tar_entry_path(entry_path)?;
    }
    Ok(())
}

fn parse_tar_verbose_entry(line: &str) -> Result<(char, &str)> {
    let bytes = line.as_bytes();
    let file_type = line.chars().next().context("empty tar listing line")?;
    let mut idx = 0usize;
    let len = bytes.len();

    // Standard `tar -tzvf` format has 8 whitespace-separated metadata fields before the path:
    // mode, links, owner, group, size, month, day, time_or_year, <path>.
    for field in 0..8 {
        while idx < len && bytes[idx].is_ascii_whitespace() {
            idx += 1;
        }
        if idx >= len {
            bail!("malformed tar listing line (missing field {field}): '{line}'");
        }
        while idx < len && !bytes[idx].is_ascii_whitespace() {
            idx += 1;
        }
    }
    while idx < len && bytes[idx].is_ascii_whitespace() {
        idx += 1;
    }
    let path = &line[idx..];
    ensure!(
        !path.is_empty(),
        "malformed tar listing line (empty path): '{line}'"
    );
    Ok((file_type, path))
}

fn validate_tar_entry_path(entry_path: &str) -> Result<()> {
    ensure!(
        !entry_path.contains('\0'),
        "archive entry contains NUL byte: '{entry_path}'"
    );
    ensure!(
        !entry_path.starts_with('/') && !entry_path.starts_with('\\'),
        "archive entry uses an absolute path: '{entry_path}'"
    );
    for segment in entry_path.split(['/', '\\']) {
        ensure!(
            segment != "..",
            "archive entry contains path traversal '..': '{entry_path}'"
        );
    }
    for component in Path::new(entry_path).components() {
        match component {
            std::path::Component::ParentDir => {
                bail!("archive entry contains parent directory traversal: '{entry_path}'")
            }
            std::path::Component::RootDir | std::path::Component::Prefix(_) => {
                bail!("archive entry uses a rooted path: '{entry_path}'")
            }
            std::path::Component::CurDir | std::path::Component::Normal(_) => {}
        }
    }
    Ok(())
}

fn verify_extracted_tree(extract_dir: &Path) -> Result<()> {
    let canonical_root = fs::canonicalize(extract_dir).with_context(|| {
        format!(
            "failed to canonicalize staging extract directory {}",
            extract_dir.display()
        )
    })?;
    let mut stack = vec![extract_dir.to_path_buf()];
    while let Some(cur) = stack.pop() {
        for entry in fs::read_dir(&cur)
            .with_context(|| format!("failed to read extracted directory {}", cur.display()))?
        {
            let entry = entry?;
            let path = entry.path();
            let meta = fs::symlink_metadata(&path)
                .with_context(|| format!("failed to inspect extracted entry {}", path.display()))?;
            ensure!(
                !meta.file_type().is_symlink(),
                "extracted archive contains forbidden symlink: {}",
                path.display()
            );
            let canonical_path = fs::canonicalize(&path).with_context(|| {
                format!("failed to canonicalize extracted entry {}", path.display())
            })?;
            ensure!(
                canonical_path.starts_with(&canonical_root),
                "extracted entry escapes staging directory (Zip Slip): {}",
                path.display()
            );
            if meta.is_dir() {
                stack.push(path);
            }
        }
    }
    Ok(())
}

fn find_manifest_dir(extract_dir: &Path) -> Result<PathBuf> {
    if has_manifest_file(extract_dir) {
        return Ok(extract_dir.to_path_buf());
    }

    let mut matches = Vec::new();
    let entries = fs::read_dir(extract_dir).with_context(|| {
        format!(
            "failed to inspect extracted directory {}",
            extract_dir.display()
        )
    })?;

    for entry in entries {
        let entry = entry?;
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if name_str == "__MACOSX" || name_str.starts_with("._") {
            continue;
        }
        let path = entry.path();
        if path.is_dir() && has_manifest_file(&path) {
            matches.push(path);
        }
    }

    match matches.len() {
        1 => Ok(matches.remove(0)),
        0 => bail!(
            "extracted archive in {} does not contain model_manifest.json or manifest.json (at root or inside a single top-level directory)",
            extract_dir.display()
        ),
        _ => {
            matches.sort();
            let list = matches
                .iter()
                .map(|p| p.display().to_string())
                .collect::<Vec<_>>()
                .join(", ");
            bail!(
                "extracted archive contains multiple directories with manifest files: {list}"
            )
        }
    }
}

fn install_dir_atomic(src_dir: &Path, target_dir: &Path, temp_dir: &Path) -> Result<()> {
    let backup_dir = temp_dir.join("previous-install");
    let had_existing = target_dir.exists();
    if had_existing {
        fs::rename(target_dir, &backup_dir).with_context(|| {
            format!(
                "failed to move existing model directory {} aside for replacement",
                target_dir.display()
            )
        })?;
    }

    if let Err(err) = fs::rename(src_dir, target_dir) {
        if had_existing && backup_dir.exists() {
            let _ = fs::rename(&backup_dir, target_dir);
        }
        return Err(err).with_context(|| {
            format!(
                "failed to atomically install extracted model from {} into {}",
                src_dir.display(),
                target_dir.display()
            )
        });
    }

    Ok(())
}

/// Default directory containing locally installed ANE models.
///
/// Honors `ANE_SIDECAR_MODEL_DIR` if set, otherwise `~/.ane-sidecar/models`.
pub fn default_models_dir() -> PathBuf {
    if let Ok(custom) = std::env::var("ANE_SIDECAR_MODEL_DIR") {
        let trimmed = custom.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    dirs::home_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join(".ane-sidecar")
        .join("models")
}

/// Enumerate all valid local model directories under [`default_models_dir`].
pub fn list_local_models() -> Result<Vec<(PathBuf, ModelManifest)>> {
    let root = default_models_dir();
    list_models_in_dir(&root)
}

pub type ModelScanReport = (Vec<(PathBuf, ModelManifest)>, Vec<(PathBuf, String)>);

/// Enumerate valid and invalid model directories inside `root`.
///
/// Returns `(valid_models, invalid_manifest_dirs_with_error)`.
pub fn scan_models_in_dir(root: &Path) -> Result<ModelScanReport> {
    if !root.exists() {
        return Ok((Vec::new(), Vec::new()));
    }

    let mut valid = Vec::new();
    let mut invalid = Vec::new();
    let entries = fs::read_dir(root)
        .with_context(|| format!("failed to read models directory {}", root.display()))?;

    for entry in entries {
        let entry = entry?;
        let path = entry.path();
        if !path.is_dir() || !has_manifest_file(&path) {
            continue;
        }
        match ModelManifest::load_from_dir(&path) {
            Ok(manifest) => valid.push((path, manifest)),
            Err(err) => {
                invalid.push((path, err.to_string()));
            }
        }
    }

    valid.sort_by(|a, b| a.1.name.cmp(&b.1.name));
    invalid.sort_by(|a, b| a.0.cmp(&b.0));
    Ok((valid, invalid))
}

/// Enumerate all valid model directories inside `root`.
pub fn list_models_in_dir(root: &Path) -> Result<Vec<(PathBuf, ModelManifest)>> {
    let (valid, invalid) = scan_models_in_dir(root)?;
    for (path, err) in invalid {
        tracing::warn!(
            dir = %path.display(),
            error = %err,
            "skipping model directory with invalid manifest"
        );
    }
    Ok(valid)
}

/// Resolve a user-supplied model name, Hugging Face ID, or filesystem path to a model directory.
pub fn resolve_model_dir(name_or_path: &str) -> Result<PathBuf> {
    let trimmed = name_or_path.trim();
    if trimmed.is_empty() {
        bail!("model name or path cannot be empty");
    }

    let direct = Path::new(trimmed);
    if direct.is_dir() && has_manifest_file(direct) {
        return Ok(fs::canonicalize(direct).unwrap_or_else(|_| direct.to_path_buf()));
    }

    let models_dir = default_models_dir();
    let direct_in_hub = models_dir.join(trimmed);
    if direct_in_hub.is_dir() && has_manifest_file(&direct_in_hub) {
        return Ok(direct_in_hub);
    }

    let sanitized = trimmed.replace('/', "--");
    let sanitized_in_hub = models_dir.join(&sanitized);
    if sanitized_in_hub.is_dir() && has_manifest_file(&sanitized_in_hub) {
        return Ok(sanitized_in_hub);
    }

    let target_lower = trimmed.to_ascii_lowercase();
    for (dir, manifest) in list_models_in_dir(&models_dir)? {
        if manifest.name.to_ascii_lowercase() == target_lower
            || manifest.hf_id.to_ascii_lowercase() == target_lower
        {
            return Ok(dir);
        }
    }

    bail!(
        "could not resolve model '{trimmed}' (checked direct path and {}). \
         Run `ane-sidecar pull {trimmed}` or `ane-sidecar up` to install starter models.",
        models_dir.display()
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn catalog_contains_expected_models() {
        let names: Vec<&str> = model_catalog().iter().map(|e| e.name).collect();
        for required in [
            "bge-small-en-v1.5",
            "bge-small-en-v1.5-int8",
            "ms-marco-minilm-l6",
            "paraphrase-multilingual-minilm",
            "qwen3-embedding-0.6b-int8",
            "bge-small-zh-v1.5",
        ] {
            assert!(
                names.contains(&required),
                "missing catalog model '{required}' in {names:?}"
            );
        }
    }

    #[test]
    fn parse_sha256_sums_formats() {
        let h1 = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
        let h2 = "fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210";
        let sums = format!(
            "# comment line\n\
             {h1}  bge-small-en-v1.5.tar.gz\n\
             {h2} *./ms-marco-minilm-l6.tar.gz\n\
             notahash  broken.tar.gz\n"
        );
        assert_eq!(
            parse_sha256_sums(&sums, "bge-small-en-v1.5.tar.gz").as_deref(),
            Some(h1)
        );
        assert_eq!(
            parse_sha256_sums(&sums, "ms-marco-minilm-l6.tar.gz").as_deref(),
            Some(h2)
        );
        assert_eq!(parse_sha256_sums(&sums, "missing.tar.gz"), None);
    }

    #[test]
    fn url_parent_dir_strips_filename_and_query() {
        assert_eq!(
            url_parent_dir(
                "https://huggingface.co/org/repo/resolve/main/model.tar.gz?download=true"
            ),
            Some("https://huggingface.co/org/repo/resolve/main")
        );
        assert_eq!(
            url_parent_dir("http://127.0.0.1:8080/bge.tar.gz"),
            Some("http://127.0.0.1:8080")
        );
    }

    #[test]
    fn validate_model_name_rejects_traversal() {
        assert!(validate_model_name("bge-small-en-v1.5").is_ok());
        assert!(validate_model_name("").is_err());
        assert!(validate_model_name("..").is_err());
        assert!(validate_model_name("../evil").is_err());
        assert!(validate_model_name("org/model").is_err());
        assert!(validate_model_name("foo\\bar").is_err());
    }

    #[test]
    fn custom_url_requires_sha256_unless_allow_unverified() {
        let temp = Path::new("/tmp");
        let err = resolve_expected_sha256(
            None,
            true,
            false,
            "https://example.com/model.tar.gz",
            "my-model",
            temp,
        )
        .unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("--sha256"), "unexpected error: {msg}");
        assert!(
            msg.contains("--allow-unverified"),
            "unexpected error: {msg}"
        );

        let ok_none = resolve_expected_sha256(
            None,
            true,
            true,
            "https://example.com/model.tar.gz",
            "my-model",
            temp,
        )
        .unwrap();
        assert_eq!(ok_none, None);

        let h = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
        let ok_explicit = resolve_expected_sha256(
            Some(h),
            true,
            false,
            "https://example.com/model.tar.gz",
            "my-model",
            temp,
        )
        .unwrap();
        assert_eq!(ok_explicit.as_deref(), Some(h));
    }

    #[test]
    fn resolve_pull_download_url_prioritizes_flags_and_defaults_to_github_release() {
        let base_opts = PullOptions {
            model: "bge-small-en-v1.5-ane4d".to_string(),
            ..Default::default()
        };

        // 1. Default -> GitHub Releases models-v1.
        let (url, custom) = resolve_pull_download_url(
            "bge-small-en-v1.5-ane4d",
            &base_opts,
            None,
            None,
            "https://huggingface.co",
        );
        assert!(!custom);
        assert_eq!(
            url,
            "https://github.com/BGBGBGPHD/ane-sidecar/releases/download/models-v1/bge-small-en-v1.5-ane4d.tar.gz"
        );

        // 2. ANE_SIDECAR_HF_REPO env var -> Hugging Face resolve/main.
        let (url, custom) = resolve_pull_download_url(
            "bge-small-en-v1.5-ane4d",
            &base_opts,
            None,
            Some("org/models"),
            "https://hf-mirror.com/",
        );
        assert!(!custom);
        assert_eq!(
            url,
            "https://hf-mirror.com/org/models/resolve/main/bge-small-en-v1.5-ane4d.tar.gz"
        );

        // 3. ANE_SIDECAR_MODEL_BASE_URL overrides ANE_SIDECAR_HF_REPO.
        let (url, custom) = resolve_pull_download_url(
            "bge-small-en-v1.5-ane4d",
            &base_opts,
            Some("http://127.0.0.1:9999/models/"),
            Some("org/models"),
            "https://huggingface.co",
        );
        assert!(!custom);
        assert_eq!(
            url,
            "http://127.0.0.1:9999/models/bge-small-en-v1.5-ane4d.tar.gz"
        );

        // 4. Explicit --repo overrides ANE_SIDECAR_MODEL_BASE_URL.
        let repo_opts = PullOptions {
            repo: Some("custom/hf-repo".to_string()),
            ..base_opts.clone()
        };
        let (url, custom) = resolve_pull_download_url(
            "bge-small-en-v1.5-ane4d",
            &repo_opts,
            Some("http://127.0.0.1:9999/models"),
            Some("org/models"),
            "https://huggingface.co",
        );
        assert!(!custom);
        assert_eq!(
            url,
            "https://huggingface.co/custom/hf-repo/resolve/main/bge-small-en-v1.5-ane4d.tar.gz"
        );

        // 5. Explicit --url wins and marks is_custom_url = true.
        let url_opts = PullOptions {
            url: Some("https://mirror.example/custom.tar.gz".to_string()),
            ..repo_opts
        };
        let (url, custom) = resolve_pull_download_url(
            "bge-small-en-v1.5-ane4d",
            &url_opts,
            Some("http://127.0.0.1:9999/models"),
            Some("org/models"),
            "https://huggingface.co",
        );
        assert!(custom);
        assert_eq!(url, "https://mirror.example/custom.tar.gz");
    }

    #[test]
    fn tar_listing_validation_accepts_normal_and_rejects_unsafe_entries() {
        let valid = "\
drwxr-xr-x  0 alex staff     0 Dec 24 00:00 model/
-rw-r--r--  0 alex staff   123 Dec 24 00:00 model/model_manifest.json
-rw-r--r--  0 alex staff  4096 Dec 24 00:00 ./model/tokenizer.json
";
        validate_tar_listing(valid).unwrap();

        let traversal = "-rw-r--r--  0 alex staff   123 Dec 24 00:00 ../evil\n";
        assert!(validate_tar_listing(traversal).is_err());

        let nested_traversal = "-rw-r--r--  0 alex staff   123 Dec 24 00:00 ./../evil\n";
        assert!(validate_tar_listing(nested_traversal).is_err());

        let mid_traversal = "-rw-r--r--  0 alex staff   123 Dec 24 00:00 a/../b\n";
        assert!(validate_tar_listing(mid_traversal).is_err());

        let absolute = "-rw-r--r--  0 alex staff   123 Dec 24 00:00 /etc/passwd\n";
        assert!(validate_tar_listing(absolute).is_err());

        let symlink = "lrwxr-xr-x  0 alex staff     0 Dec 24 00:00 model/link -> /etc/passwd\n";
        assert!(validate_tar_listing(symlink).is_err());

        let hardlink = "hrw-r--r--  0 alex staff     0 Dec 24 00:00 model/hl link to model/a\n";
        assert!(validate_tar_listing(hardlink).is_err());

        let device = "crw-r--r--  0 root wheel  1, 3 Dec 24 00:00 model/devnull\n";
        assert!(validate_tar_listing(device).is_err());

        let fifo = "prw-r--r--  0 alex staff     0 Dec 24 00:00 model/pipe\n";
        assert!(validate_tar_listing(fifo).is_err());
    }
}
