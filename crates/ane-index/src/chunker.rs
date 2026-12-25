//! Workspace file discovery, language detection, and boundary-aware code chunking.

use std::fs::{self, File};
use std::io::Read;
use std::path::{Component, Path, PathBuf};

use ignore::WalkBuilder;
use serde::{Deserialize, Serialize};

/// Maximum file size indexed (1 MiB).
pub(crate) const MAX_FILE_BYTES: u64 = 1_024 * 1_024;
/// Number of leading bytes scanned for null bytes during binary detection.
const BINARY_SNIFF_BYTES: usize = 8 * 1024;

/// Preferred minimum chunk length (characters, ~150 tokens) before splitting on a boundary.
/// Tuned via `bench/results/chunker_ab_m4.json` so ~81% of real code chunks fit inside `s=256`.
const CHUNK_SOFT_MIN_CHARS: usize = 600;
/// Maximum chunk length (characters, ~220 tokens) before forcing a split.
const CHUNK_MAX_CHARS: usize = 820;
/// Fallback minimum length when searching backwards for a clean split point.
const CHUNK_FALLBACK_MIN_CHARS: usize = 300;
/// Fraction of lines carried over from the previous chunk for context continuity.
const CHUNK_OVERLAP_RATIO: f64 = 0.15;
/// Soft cap on overlap characters so long lines do not dominate the next chunk.
const CHUNK_OVERLAP_MAX_CHARS: usize = 150;

/// Environment variable overriding `CHUNK_MAX_CHARS` for runtime chunk-size tuning/A-B tests.
pub const CHUNK_MAX_CHARS_ENV: &str = "ANE_SIDECAR_CHUNK_MAX_CHARS";
/// Environment variable overriding `CHUNK_SOFT_MIN_CHARS`.
pub const CHUNK_SOFT_MIN_CHARS_ENV: &str = "ANE_SIDECAR_CHUNK_SOFT_MIN_CHARS";

/// Configurable line-oriented chunking thresholds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChunkConfig {
    pub soft_min_chars: usize,
    pub max_chars: usize,
    pub fallback_min_chars: usize,
    pub overlap_max_chars: usize,
}

impl Default for ChunkConfig {
    fn default() -> Self {
        Self {
            soft_min_chars: CHUNK_SOFT_MIN_CHARS,
            max_chars: CHUNK_MAX_CHARS,
            fallback_min_chars: CHUNK_FALLBACK_MIN_CHARS,
            overlap_max_chars: CHUNK_OVERLAP_MAX_CHARS,
        }
    }
}

impl ChunkConfig {
    /// Resolve active chunking thresholds, honoring `ANE_SIDECAR_CHUNK_MAX_CHARS` and
    /// `ANE_SIDECAR_CHUNK_SOFT_MIN_CHARS` when set to valid positive integers.
    pub fn from_env() -> Self {
        let mut cfg = Self::default();
        if let Ok(raw) = std::env::var(CHUNK_MAX_CHARS_ENV) {
            if let Ok(max_c) = raw.trim().parse::<usize>() {
                if max_c >= 120 {
                    cfg.max_chars = max_c;
                    cfg.soft_min_chars = (max_c * 65 / 100).max(80);
                    cfg.fallback_min_chars = (max_c / 3).max(60);
                    cfg.overlap_max_chars = (max_c * 18 / 100).clamp(40, CHUNK_OVERLAP_MAX_CHARS);
                }
            }
        }
        if let Ok(raw) = std::env::var(CHUNK_SOFT_MIN_CHARS_ENV) {
            if let Ok(soft_c) = raw.trim().parse::<usize>() {
                if soft_c >= 60 {
                    cfg.soft_min_chars = soft_c.min(cfg.max_chars);
                    cfg.fallback_min_chars = (cfg.soft_min_chars / 2).max(40);
                }
            }
        }
        cfg
    }
}

/// Ignored directory names checked relative to the workspace root.
const IGNORED_DIRS: &[&str] = &[
    ".git",
    "target",
    "node_modules",
    ".ane-sidecar",
    ".venv",
    "__pycache__",
    "dist",
    "build",
];

/// Lockfiles excluded from indexing.
const IGNORED_FILENAMES: &[&str] = &[
    "Cargo.lock",
    "package-lock.json",
    "pnpm-lock.yaml",
    "uv.lock",
    "yarn.lock",
];

/// Common binary / generated file extensions excluded from indexing.
const BINARY_EXTENSIONS: &[&str] = &[
    "png",
    "jpg",
    "jpeg",
    "gif",
    "webp",
    "bmp",
    "ico",
    "tiff",
    "tif",
    "heic",
    "avif",
    "pdf",
    "zip",
    "tar",
    "gz",
    "bz2",
    "xz",
    "zst",
    "7z",
    "rar",
    "bin",
    "dylib",
    "so",
    "a",
    "o",
    "obj",
    "dll",
    "exe",
    "wasm",
    "class",
    "pyc",
    "pyo",
    "mlmodel",
    "mlmodelc",
    "mlpackage",
    "safetensors",
    "onnx",
    "pt",
    "pth",
    "gguf",
    "db",
    "db-wal",
    "db-shm",
    "sqlite",
    "sqlite3",
    "mp3",
    "mp4",
    "wav",
    "mov",
    "avi",
    "mkv",
    "flac",
    "ogg",
    "ttf",
    "otf",
    "woff",
    "woff2",
    "eot",
];

/// A contiguous line-range chunk extracted from a source or documentation file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CodeChunk {
    pub file_path: String,
    pub start_line: usize,
    pub end_line: usize,
    pub language: String,
    pub content: String,
    pub content_hash: String,
}

/// Detect a normalized language identifier from a file path.
pub fn detect_language(path: &Path) -> String {
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        return match ext.to_ascii_lowercase().as_str() {
            "rs" => "rust",
            "py" | "pyi" | "pyw" => "python",
            "ts" | "tsx" | "mts" | "cts" => "typescript",
            "js" | "jsx" | "mjs" | "cjs" => "javascript",
            "go" => "go",
            "swift" => "swift",
            "md" | "markdown" | "mdx" => "markdown",
            "toml" => "toml",
            "json" | "jsonc" => "json",
            "yaml" | "yml" => "yaml",
            "c" | "h" => "c",
            "cc" | "cpp" | "cxx" | "hpp" | "hxx" | "hh" => "cpp",
            "sh" | "bash" | "zsh" | "fish" => "shell",
            "java" => "java",
            "kt" | "kts" => "kotlin",
            "scala" => "scala",
            "rb" => "ruby",
            "php" => "php",
            "zig" => "zig",
            "sql" => "sql",
            "html" | "htm" => "html",
            "css" | "scss" | "sass" => "css",
            "xml" => "xml",
            "proto" => "protobuf",
            "m" | "mm" => "objc",
            "txt" | "rst" | "log" => "text",
            _ => "text",
        }
        .to_string();
    }

    match path
        .file_name()
        .and_then(|n| n.to_str())
        .map(|n| n.to_ascii_lowercase())
        .as_deref()
    {
        Some("makefile") | Some("gnumakefile") => "make",
        Some("dockerfile") => "dockerfile",
        Some(".gitignore") | Some(".ignore") | Some(".env") => "text",
        _ => "text",
    }
    .to_string()
}

/// Collect indexable text files under `root`, respecting `.gitignore` and skipping
/// build artifacts, lockfiles, large files (> 1 MiB), and binary files.
pub fn collect_workspace_files(root: &Path) -> Vec<PathBuf> {
    let canonical_root = fs::canonicalize(root).unwrap_or_else(|_| root.to_path_buf());
    let filter_root = canonical_root.clone();

    let walker = WalkBuilder::new(&canonical_root)
        .hidden(true)
        .ignore(true)
        .git_ignore(true)
        .git_global(true)
        .git_exclude(true)
        .require_git(false)
        .filter_entry(move |entry| {
            if entry.depth() == 0 {
                return true;
            }
            let path = entry.path();
            if entry.file_type().is_some_and(|ft| ft.is_dir()) {
                return !is_ignored_dir_entry(path);
            }
            !should_skip_relative_path(&filter_root, path)
        })
        .build();

    let mut files = Vec::new();
    for result in walker {
        let Ok(entry) = result else {
            continue;
        };
        if !entry.file_type().is_some_and(|ft| ft.is_file()) {
            continue;
        }
        let path = entry.path();
        if should_skip_relative_path(&canonical_root, path) {
            continue;
        }
        let Ok(meta) = entry.metadata() else {
            continue;
        };
        if meta.len() == 0 || meta.len() > MAX_FILE_BYTES {
            continue;
        }
        if is_binary_file(path) {
            continue;
        }
        files.push(path.to_path_buf());
    }

    files.sort();
    files
}

/// Check whether a directory entry should be pruned during workspace walking or watching.
pub(crate) fn is_ignored_dir_entry(path: &Path) -> bool {
    if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
        if IGNORED_DIRS.contains(&name) {
            return true;
        }
    }
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| {
            ext.eq_ignore_ascii_case("mlmodelc") || ext.eq_ignore_ascii_case("mlpackage")
        })
}

/// Check whether `path` (under `root`) should be ignored based on directory components,
/// lockfile names, or binary file extensions.
pub(crate) fn should_skip_relative_path(root: &Path, path: &Path) -> bool {
    let rel = path.strip_prefix(root).unwrap_or(path);
    for component in rel.components() {
        if let Component::Normal(os) = component {
            if let Some(name) = os.to_str() {
                if IGNORED_DIRS.contains(&name) {
                    return true;
                }
                if let Some((_, ext)) = name.rsplit_once('.') {
                    if ext.eq_ignore_ascii_case("mlmodelc") || ext.eq_ignore_ascii_case("mlpackage")
                    {
                        return true;
                    }
                }
            }
        }
    }

    if let Some(file_name) = rel.file_name().and_then(|n| n.to_str()) {
        if IGNORED_FILENAMES.contains(&file_name) {
            return true;
        }
    }

    if let Some(ext) = rel.extension().and_then(|e| e.to_str()) {
        let lower = ext.to_ascii_lowercase();
        if BINARY_EXTENSIONS.contains(&lower.as_str()) {
            return true;
        }
    }

    false
}

/// Return `true` if `bytes` contains a NUL byte within the first 8 KiB.
pub(crate) fn is_binary_bytes(bytes: &[u8]) -> bool {
    let sample_len = bytes.len().min(BINARY_SNIFF_BYTES);
    bytes[..sample_len].contains(&0u8)
}

/// Inspect up to the first 8 KiB of a file for NUL bytes.
fn is_binary_file(path: &Path) -> bool {
    let Ok(mut file) = File::open(path) else {
        return true;
    };
    let mut buf = [0u8; BINARY_SNIFF_BYTES];
    match file.read(&mut buf) {
        Ok(n) => buf[..n].contains(&0u8),
        Err(_) => true,
    }
}

/// Split text into boundary-aware, overlapping chunks with accurate 1-based line numbers
/// and `blake3` content hashes.
///
/// Chunks target roughly 900–1400 characters (~200–350 tokens), preferring splits at
/// blank lines, Markdown headings, and top-level language declarations, with ~15% line
/// overlap between consecutive chunks.
pub fn chunk_text(file_path: &str, text: &str, language: &str) -> Vec<CodeChunk> {
    chunk_text_with_config(file_path, text, language, &ChunkConfig::from_env())
}

/// Split `text` using explicit [`ChunkConfig`] character budgets.
pub fn chunk_text_with_config(
    file_path: &str,
    text: &str,
    language: &str,
    cfg: &ChunkConfig,
) -> Vec<CodeChunk> {
    if text.trim().is_empty() {
        return Vec::new();
    }

    let lines: Vec<&str> = text.lines().collect();
    if lines.is_empty() {
        return Vec::new();
    }

    // Fast path: entire file fits in a single chunk.
    let total_chars = lines_char_len(&lines, 0, lines.len() - 1);
    if total_chars <= cfg.max_chars {
        return vec![build_chunk(file_path, language, &lines, 0, lines.len() - 1)];
    }

    let mut chunks = Vec::new();
    let mut start = 0usize;

    while start < lines.len() {
        let mut end = start;
        let mut char_len = lines[start].len();
        let mut last_soft_split: Option<usize> = None;

        while end + 1 < lines.len() {
            let next_idx = end + 1;
            let next_line = lines[next_idx];
            let next_len = char_len + 1 + next_line.len();

            // Prefer splitting right BEFORE a declaration / heading once we're in the target range.
            if char_len >= cfg.soft_min_chars && is_start_boundary(next_line, language) {
                break;
            }

            // Record clean split points (ending at `end`) for fallback if we hit the hard limit.
            if char_len >= cfg.fallback_min_chars
                && (is_blank_line(next_line) || is_start_boundary(next_line, language))
            {
                last_soft_split = Some(end);
            }

            if next_len > cfg.max_chars {
                if let Some(split_end) = last_soft_split {
                    if split_end >= start {
                        end = split_end;
                    }
                }
                break;
            }

            // Split on a blank line once we are already inside the preferred [soft_min, max] window.
            if next_len >= cfg.soft_min_chars && is_blank_line(next_line) {
                end = next_idx;
                break;
            }

            end = next_idx;
            char_len = next_len;
        }

        chunks.push(build_chunk(file_path, language, &lines, start, end));

        if end + 1 >= lines.len() {
            break;
        }

        let next_start = compute_overlap_start(&lines, start, end, cfg.overlap_max_chars);
        // Guarantee strict forward progress on pathological inputs.
        start = if next_start <= start {
            end + 1
        } else {
            next_start
        };
    }

    chunks
}

fn build_chunk(
    file_path: &str,
    language: &str,
    lines: &[&str],
    start: usize,
    end: usize,
) -> CodeChunk {
    let content = lines[start..=end].join("\n");
    let content_hash = blake3::hash(content.as_bytes()).to_hex().to_string();
    CodeChunk {
        file_path: file_path.to_string(),
        start_line: start + 1,
        end_line: end + 1,
        language: language.to_string(),
        content,
        content_hash,
    }
}

fn lines_char_len(lines: &[&str], start: usize, end: usize) -> usize {
    let mut len = 0usize;
    for (offset, line) in lines[start..=end].iter().enumerate() {
        if offset > 0 {
            len += 1;
        }
        len += line.len();
    }
    len
}

fn compute_overlap_start(
    lines: &[&str],
    start: usize,
    end: usize,
    overlap_max_chars: usize,
) -> usize {
    let chunk_lines = end - start + 1;
    if chunk_lines <= 1 {
        return end + 1;
    }

    let target_overlap = ((chunk_lines as f64) * CHUNK_OVERLAP_RATIO)
        .round()
        .max(1.0) as usize;
    let max_overlap = chunk_lines.saturating_sub(1);
    let desired_overlap = target_overlap.min(max_overlap);

    let mut overlap_chars = 0usize;
    let mut actual_overlap = 0usize;
    let mut idx = end + 1;
    while actual_overlap < desired_overlap && idx > start + 1 {
        idx -= 1;
        let line_cost = lines[idx].len() + usize::from(actual_overlap > 0);
        if actual_overlap > 0 && overlap_chars + line_cost > overlap_max_chars {
            break;
        }
        overlap_chars += line_cost;
        actual_overlap += 1;
    }

    let candidate = end + 1 - actual_overlap;
    if candidate <= start {
        end + 1
    } else {
        candidate
    }
}

fn is_blank_line(line: &str) -> bool {
    line.trim().is_empty()
}

fn is_start_boundary(line: &str, language: &str) -> bool {
    let trimmed = line.trim_start();
    if trimmed.is_empty() {
        return false;
    }

    // Markdown headings
    if language == "markdown" || trimmed.starts_with('#') {
        let hashes = trimmed.bytes().take_while(|&b| b == b'#').count();
        if hashes > 0 && trimmed.as_bytes().get(hashes) == Some(&b' ') {
            return true;
        }
    }

    // Only treat top-level (or lightly indented) declarations as split boundaries.
    let indent = line.len() - trimmed.len();
    if indent > 4 {
        return false;
    }

    const PREFIXES: &[&str] = &[
        "fn ",
        "pub fn ",
        "pub(crate) fn ",
        "pub(super) fn ",
        "async fn ",
        "pub async fn ",
        "pub(crate) async fn ",
        "struct ",
        "pub struct ",
        "pub(crate) struct ",
        "enum ",
        "pub enum ",
        "impl ",
        "impl<",
        "trait ",
        "pub trait ",
        "mod ",
        "pub mod ",
        "def ",
        "async def ",
        "class ",
        "function ",
        "async function ",
        "export ",
        "func ",
        "interface ",
        "type ",
    ];

    PREFIXES.iter().any(|prefix| trimmed.starts_with(prefix))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn make_temp_dir(label: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "ane-index-chunker-{label}-{}-{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn language_detection_covers_common_types() {
        assert_eq!(detect_language(Path::new("src/main.rs")), "rust");
        assert_eq!(detect_language(Path::new("app.py")), "python");
        assert_eq!(detect_language(Path::new("index.ts")), "typescript");
        assert_eq!(detect_language(Path::new("view.tsx")), "typescript");
        assert_eq!(detect_language(Path::new("util.js")), "javascript");
        assert_eq!(detect_language(Path::new("main.go")), "go");
        assert_eq!(detect_language(Path::new("App.swift")), "swift");
        assert_eq!(detect_language(Path::new("README.md")), "markdown");
        assert_eq!(detect_language(Path::new("Cargo.toml")), "toml");
        assert_eq!(detect_language(Path::new("config.json")), "json");
        assert_eq!(detect_language(Path::new("ci.yaml")), "yaml");
        assert_eq!(detect_language(Path::new("lib.c")), "c");
        assert_eq!(detect_language(Path::new("engine.cpp")), "cpp");
        assert_eq!(detect_language(Path::new("run.sh")), "shell");
        assert_eq!(detect_language(Path::new("notes.unknown")), "text");
        assert_eq!(detect_language(Path::new("Makefile")), "make");
    }

    #[test]
    fn chunk_text_handles_empty_and_small_files() {
        assert!(chunk_text("empty.rs", "", "rust").is_empty());
        assert!(chunk_text("ws.rs", "   \n\t\n", "rust").is_empty());

        let small = "pub fn add(a: i32, b: i32) -> i32 {\n    a + b\n}\n";
        let chunks = chunk_text("math.rs", small, "rust");
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].file_path, "math.rs");
        assert_eq!(chunks[0].language, "rust");
        assert_eq!(chunks[0].start_line, 1);
        assert_eq!(chunks[0].end_line, 3);
        assert_eq!(
            chunks[0].content_hash,
            blake3::hash(chunks[0].content.as_bytes())
                .to_hex()
                .to_string()
        );
    }

    #[test]
    fn chunk_text_splits_on_declarations_with_overlap_and_accurate_lines() {
        let mut src = String::new();
        for i in 0..12 {
            src.push_str(&format!(
                "pub fn handler_{i}(input: &str) -> String {{\n\
                 \x20   let step_one = format!(\"processing item {i}: {{input}}\");\n\
                 \x20   let step_two = step_one.trim().to_ascii_lowercase();\n\
                 \x20   let step_three = format!(\"validated={{step_two}}-checksum-{i}\");\n\
                 \x20   step_three\n\
                 }}\n\n"
            ));
        }

        let total_lines = src.lines().count();
        let chunks = chunk_text("src/handlers.rs", &src, "rust");
        assert!(
            chunks.len() >= 2,
            "expected multiple chunks, got {}",
            chunks.len()
        );
        assert_eq!(chunks.first().unwrap().start_line, 1);
        assert_eq!(chunks.last().unwrap().end_line, total_lines);

        // Verify consecutive chunks overlap and cover lines accurately.
        let file_lines: Vec<&str> = src.lines().collect();
        for chunk in &chunks {
            let expected = file_lines[(chunk.start_line - 1)..chunk.end_line].join("\n");
            assert_eq!(chunk.content, expected);
            assert!(chunk.start_line <= chunk.end_line);
            assert_eq!(
                chunk.content_hash,
                blake3::hash(chunk.content.as_bytes()).to_hex().to_string()
            );
        }

        for pair in chunks.windows(2) {
            assert!(
                pair[1].start_line <= pair[0].end_line,
                "expected overlap between ({}..={}) and ({}..={})",
                pair[0].start_line,
                pair[0].end_line,
                pair[1].start_line,
                pair[1].end_line
            );
            assert!(pair[1].start_line > pair[0].start_line);
        }
    }

    #[test]
    fn chunk_text_handles_markdown_headings() {
        let mut doc = String::new();
        for i in 0..8 {
            doc.push_str(&format!("# Section {i}\n\n"));
            for j in 0..6 {
                doc.push_str(&format!(
                    "This is paragraph {j} of section {i} describing hybrid search architecture in detail.\n"
                ));
            }
            doc.push('\n');
        }
        let chunks = chunk_text("docs/guide.md", &doc, "markdown");
        assert!(chunks.len() >= 2);
        // At least one subsequent chunk should start on or very near a heading.
        assert!(chunks[1..].iter().any(|c| c.content.contains("# Section ")));
    }

    #[test]
    fn chunk_text_handles_single_huge_line_without_panicking() {
        let huge = "a".repeat(3000);
        let chunks = chunk_text("minified.js", &huge, "javascript");
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].start_line, 1);
        assert_eq!(chunks[0].end_line, 1);
        assert_eq!(chunks[0].content.len(), 3000);
    }

    #[test]
    fn collect_workspace_files_filters_ignored_binary_lockfiles_and_large() {
        let dir = make_temp_dir("collect");
        fs::write(dir.join(".gitignore"), "ignored_dir/\n*.secret\n").unwrap();

        fs::create_dir_all(dir.join("src")).unwrap();
        fs::write(dir.join("src/lib.rs"), "pub fn ok() {}\n").unwrap();
        fs::write(dir.join("README.md"), "# Hello\n").unwrap();

        // Ignored via .gitignore
        fs::create_dir_all(dir.join("ignored_dir")).unwrap();
        fs::write(dir.join("ignored_dir/skip.rs"), "pub fn no() {}\n").unwrap();
        fs::write(dir.join("keys.secret"), "top-secret").unwrap();

        // Built-in ignored directories
        for d in [
            "target",
            "node_modules",
            ".ane-sidecar",
            ".venv",
            "__pycache__",
            "dist",
            "build",
            "model.mlmodelc",
        ] {
            fs::create_dir_all(dir.join(d)).unwrap();
            fs::write(dir.join(d).join("skip.rs"), "nope\n").unwrap();
        }

        // Lockfiles
        for lock in [
            "Cargo.lock",
            "package-lock.json",
            "pnpm-lock.yaml",
            "uv.lock",
            "yarn.lock",
        ] {
            fs::write(dir.join(lock), "lock content").unwrap();
        }

        // Binary extension & null byte content
        fs::write(dir.join("image.png"), "not really png").unwrap();
        fs::write(dir.join("index.db"), "sqlite bytes").unwrap();
        fs::write(dir.join("data.txt"), b"hello\0world").unwrap();

        // Oversized (> 1 MiB)
        fs::write(
            dir.join("huge.txt"),
            vec![b'x'; MAX_FILE_BYTES as usize + 1],
        )
        .unwrap();

        // Empty file
        fs::write(dir.join("empty.rs"), "").unwrap();

        let files = collect_workspace_files(&dir);
        let rels: Vec<String> = files
            .iter()
            .map(|p| {
                let canon = fs::canonicalize(&dir).unwrap();
                p.strip_prefix(&canon)
                    .unwrap_or(p)
                    .to_string_lossy()
                    .replace('\\', "/")
            })
            .collect();

        assert_eq!(
            rels,
            vec!["README.md".to_string(), "src/lib.rs".to_string()]
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn chunk_text_with_config_respects_custom_bounds() {
        let mut doc = String::new();
        for i in 0..20 {
            doc.push_str(&format!(
                "pub fn helper_{i}(value: usize) -> usize {{ value + {i} * 2 }}\n\n"
            ));
        }
        let cfg_small = ChunkConfig {
            soft_min_chars: 320,
            max_chars: 460,
            fallback_min_chars: 160,
            overlap_max_chars: 80,
        };
        let cfg_large = ChunkConfig::default();
        let small = chunk_text_with_config("lib.rs", &doc, "rust", &cfg_small);
        let large = chunk_text_with_config("lib.rs", &doc, "rust", &cfg_large);
        assert!(small.len() > large.len());
        assert!(small.iter().all(|c| c.content.len() <= cfg_small.max_chars));
    }
}
