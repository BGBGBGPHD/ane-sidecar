//! SQLite + FTS5 hybrid index store with cosine vector search, RRF fusion, and reranking.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use anyhow::{ensure, Context, Result};
use half::f16;
use rusqlite::{params, Connection, OptionalExtension};
use serde::{Deserialize, Serialize};
use tracing::{debug, info, warn};

use ane_engine::{l2_normalize, AneEmbedder, AneReranker};

use crate::chunker::{
    chunk_text, collect_workspace_files, detect_language, is_binary_bytes,
    should_skip_relative_path, CodeChunk, MAX_FILE_BYTES,
};

const META_EMBEDDING_DIM: &str = "embedding_dim";
const META_MODEL_NAME: &str = "model_name";
const META_MODEL_HF_ID: &str = "model_hf_id";
const META_INDEX_GENERATION: &str = "index_generation";

const VECTOR_TOP_K: usize = 30;
const BM25_TOP_K: usize = 30;
const RRF_CANDIDATE_POOL: usize = 20;
const MAX_RERANK_CANDIDATES: usize = 32;
const RRF_K: f32 = 60.0;
const MEGA_BATCH_SIZE: usize = 128;
const INDEX_COMMIT_MAX_FILES: usize = 64;
const INDEX_COMMIT_MAX_CHUNKS: usize = 512;
const RERANK_MAX_CHARS: usize = 380;
const RERANK_HEADER_MAX_CHARS: usize = 80;
const RERANK_BASE_WEIGHT: f32 = 0.35;
const RERANK_MIN_MAX_LOGIT: f32 = -2.0;
const RERANK_MIN_LOGIT_SPREAD: f32 = 0.75;
const RERANK_FULL_MAX_LOGIT: f32 = 1.0;
const RERANK_FULL_LOGIT_SPREAD: f32 = 3.0;

const MAX_FTS_TERMS: usize = 8;
const MAX_FTS_AND_TERMS: usize = 3;
const DELTA_COMPACT_THRESHOLD: usize = 2_000;

#[derive(Debug, Clone)]
struct CachedVectors {
    dim: usize,
    /// Sorted ascending by `chunk_id`.
    ids: Vec<i64>,
    /// Contiguous row-major `[ids.len(), dim]` L2-normalized `f32` matrix.
    vectors: Vec<f32>,
    /// Reusable score buffer of length `ids.len()` (protected by `vector_cache` mutex).
    scores_scratch: Vec<f32>,
    /// IDs deleted from `ids` since last full load/compaction.
    deleted: HashSet<i64>,
    /// Newly inserted/updated chunk IDs appended since last compaction.
    delta_ids: Vec<i64>,
    /// Contiguous row-major `[delta_ids.len(), dim]` L2-normalized `f32` vectors.
    delta_vectors: Vec<f32>,
    /// Reusable score buffer of length `delta_ids.len()`.
    delta_scores_scratch: Vec<f32>,
}

/// Summary metrics for an index snapshot or incremental indexing run.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct IndexStats {
    pub indexed_files: usize,
    pub skipped_files: usize,
    pub removed_files: usize,
    pub total_chunks: usize,
    pub total_files: usize,
    pub embedding_dim: usize,
    pub total_tokens: usize,
    pub elapsed_ms: f64,
}

/// Single ranked search result returned by [`IndexStore::search`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchHit {
    pub file_path: String,
    pub start_line: usize,
    pub end_line: usize,
    pub language: String,
    pub snippet: String,
    pub vector_score: f32,
    /// Positive BM25 relevance magnitude (higher is better), or `None` if no keyword match.
    pub bm25_score: Option<f32>,
    pub rrf_score: f32,
    pub rerank_score: Option<f32>,
    pub score: f32,
}

/// Options controlling hybrid retrieval and reranking.
#[derive(Debug, Clone)]
pub struct SearchOptions {
    pub top_k: usize,
    pub use_rerank: bool,
}

impl Default for SearchOptions {
    fn default() -> Self {
        Self {
            top_k: 8,
            use_rerank: true,
        }
    }
}

/// Optional metadata filters applied to hybrid code search and similarity lookup.
#[derive(Debug, Clone, Default)]
pub struct SearchFilters {
    pub path_glob: Option<String>,
    pub lang: Option<String>,
    pub git_modified_only: bool,
}

impl SearchFilters {
    /// Returns `true` when no filter constraint is active.
    pub fn is_empty(&self) -> bool {
        self.path_glob
            .as_deref()
            .is_none_or(|s| s.trim().is_empty())
            && self.lang.as_deref().is_none_or(|s| s.trim().is_empty())
            && !self.git_modified_only
    }
}

/// Zero-dependency glob matcher supporting `*`, `?`, and `**` against normalized `/` paths.
pub fn glob_matches(pattern: &str, path: &str) -> bool {
    let pat = pattern.trim().replace('\\', "/");
    let text = path.trim().replace('\\', "/");
    if pat.is_empty() {
        return true;
    }
    let pat_chars: Vec<char> = pat.chars().collect();
    let txt_chars: Vec<char> = text.chars().collect();
    let (m, n) = (pat_chars.len(), txt_chars.len());
    let mut dp = vec![vec![false; n + 1]; m + 1];
    dp[0][0] = true;
    for i in 1..=m {
        if pat_chars[i - 1] == '*' {
            dp[i][0] = dp[i - 1][0];
        }
    }
    for i in 1..=m {
        let p = pat_chars[i - 1];
        let is_double_star =
            p == '*' && ((i >= 2 && pat_chars[i - 2] == '*') || (i < m && pat_chars[i] == '*'));
        for j in 1..=n {
            let t = txt_chars[j - 1];
            dp[i][j] = if p == '*' {
                if is_double_star {
                    dp[i - 1][j] || dp[i][j - 1]
                } else {
                    dp[i - 1][j] || (t != '/' && dp[i][j - 1])
                }
            } else if p == '?' {
                t != '/' && dp[i - 1][j - 1]
            } else {
                p == t && dp[i - 1][j - 1]
            };
        }
    }
    // Also allow basename-only patterns like "*.rs" without "**/" prefix.
    if dp[m][n] {
        return true;
    }
    if !pat.contains('/') {
        if let Some(pos) = text.rfind('/') {
            return glob_matches(&pat, &text[pos + 1..]);
        }
    }
    false
}

fn normalize_lang_filter(lang: &str) -> String {
    match lang.trim().to_ascii_lowercase().as_str() {
        "rs" => "rust".to_string(),
        "py" => "python".to_string(),
        "ts" | "tsx" => "typescript".to_string(),
        "js" | "jsx" | "mjs" | "cjs" => "javascript".to_string(),
        "md" => "markdown".to_string(),
        "yml" => "yaml".to_string(),
        "sh" | "zsh" | "bash" => "shell".to_string(),
        other => other.to_string(),
    }
}

fn git_modified_paths(workspace: &Path) -> Result<HashSet<String>> {
    let output = std::process::Command::new("git")
        .arg("-C")
        .arg(workspace)
        .args(["status", "--porcelain", "-uall"])
        .output()
        .with_context(|| format!("failed to invoke git status in {}", workspace.display()))?;
    ensure!(
        output.status.success(),
        "git status failed in {}: {}",
        workspace.display(),
        String::from_utf8_lossy(&output.stderr).trim()
    );
    let mut paths = HashSet::new();
    for line in String::from_utf8_lossy(&output.stdout).lines() {
        if line.len() <= 3 {
            continue;
        }
        let raw_path = line[3..].trim();
        let path_part = raw_path
            .rsplit_once(" -> ")
            .map(|(_, new_p)| new_p)
            .unwrap_or(raw_path)
            .trim_matches('"')
            .replace('\\', "/");
        if !path_part.is_empty() {
            paths.insert(path_part);
        }
    }
    Ok(paths)
}

fn apply_search_filters(
    candidates: Vec<SearchHit>,
    filters: &SearchFilters,
    workspace_root: Option<&Path>,
) -> Result<Vec<SearchHit>> {
    if filters.is_empty() {
        return Ok(candidates);
    }
    let glob_pat = filters
        .path_glob
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let lang_norm = filters
        .lang
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(normalize_lang_filter);
    let modified = if filters.git_modified_only {
        let root = workspace_root
            .context("git_modified_only filter requires a workspace_root directory")?;
        Some(git_modified_paths(root)?)
    } else {
        None
    };

    Ok(candidates
        .into_iter()
        .filter(|hit| {
            if let Some(pat) = glob_pat {
                if !glob_matches(pat, &hit.file_path) {
                    return false;
                }
            }
            if let Some(ref want_lang) = lang_norm {
                if normalize_lang_filter(&hit.language) != *want_lang {
                    return false;
                }
            }
            if let Some(ref mod_set) = modified {
                let norm = hit.file_path.replace('\\', "/");
                if !mod_set.contains(&norm) {
                    return false;
                }
            }
            true
        })
        .collect())
}

/// Compute the default SQLite index database path for `workspace`:
/// `<canonical_workspace>/.ane-sidecar/index.db`.
pub fn default_db_path_for_workspace(workspace: &Path) -> PathBuf {
    let canonical = fs::canonicalize(workspace).unwrap_or_else(|_| workspace.to_path_buf());
    canonical.join(".ane-sidecar").join("index.db")
}

/// Default chunk count threshold above which `IndexStore` auto-builds an `mmap` IVF-Flat index.
pub const DEFAULT_IVF_THRESHOLD: usize = 100_000;
/// Default number of inverted lists probed per query.
pub const DEFAULT_IVF_NPROBE: usize = 32;

/// Compute the sidecar `mmap` IVF-Flat index path for a SQLite DB: `<db_path>.ivf`.
pub fn ivf_path_for_db(db_path: &Path) -> PathBuf {
    let mut os = db_path.as_os_str().to_os_string();
    os.push(".ivf");
    PathBuf::from(os)
}

fn ivf_threshold() -> usize {
    std::env::var("ANE_SIDECAR_IVF_THRESHOLD")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(DEFAULT_IVF_THRESHOLD)
}

fn ivf_nprobe() -> usize {
    std::env::var("ANE_SIDECAR_IVF_NPROBE")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&n| n > 0)
        .unwrap_or(DEFAULT_IVF_NPROBE)
}

/// Thread-safe hybrid RAG index backed by SQLite + FTS5.
///
/// Lock ordering invariant: whenever multiple mutexes are acquired, `conn` must
/// always be locked before `vector_cache` and `ivf_index`.
pub struct IndexStore {
    conn: Mutex<Connection>,
    vector_cache: Mutex<Option<CachedVectors>>,
    ivf_index: Mutex<Option<crate::ivf::MmapIvfIndex>>,
    ivf_rebuilding: Arc<AtomicBool>,
    db_path: PathBuf,
}

impl IndexStore {
    /// Open or initialize an [`IndexStore`] at `db_path`.
    pub fn open(db_path: &Path) -> Result<Self> {
        if let Some(parent) = db_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).with_context(|| {
                    format!("failed to create index directory {}", parent.display())
                })?;
            }
        }

        let conn = Connection::open(db_path)
            .with_context(|| format!("failed to open SQLite index at {}", db_path.display()))?;

        conn.execute_batch(
            "PRAGMA journal_mode = WAL;
             PRAGMA synchronous = NORMAL;
             PRAGMA busy_timeout = 5000;
             PRAGMA foreign_keys = ON;

             CREATE TABLE IF NOT EXISTS meta (
                 key   TEXT PRIMARY KEY,
                 value TEXT NOT NULL
             );

             CREATE TABLE IF NOT EXISTS files (
                 path   TEXT PRIMARY KEY,
                 blake3 TEXT NOT NULL,
                 mtime  INTEGER NOT NULL
             );

             CREATE TABLE IF NOT EXISTS chunks (
                 id           INTEGER PRIMARY KEY AUTOINCREMENT,
                 file_path    TEXT NOT NULL,
                 start_line   INTEGER NOT NULL,
                 end_line     INTEGER NOT NULL,
                 language     TEXT NOT NULL,
                 content      TEXT NOT NULL,
                 content_hash TEXT NOT NULL,
                 embedding    BLOB NOT NULL
             );

             CREATE INDEX IF NOT EXISTS idx_chunks_file_path ON chunks(file_path);

             CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                 content,
                 file_path,
                 language,
                 tokenize = 'unicode61'
             );",
        )
        .context("failed to initialize SQLite index schema")?;

        Ok(Self {
            conn: Mutex::new(conn),
            vector_cache: Mutex::new(None),
            ivf_index: Mutex::new(None),
            ivf_rebuilding: Arc::new(AtomicBool::new(false)),
            db_path: db_path.to_path_buf(),
        })
    }

    /// Open or initialize an [`IndexStore`] at [`default_db_path_for_workspace`].
    pub fn open_for_workspace(workspace: &Path) -> Result<Self> {
        Self::open(&default_db_path_for_workspace(workspace))
    }

    /// Return the path to the backing SQLite database file.
    pub fn db_path(&self) -> &Path {
        &self.db_path
    }

    /// Return aggregate statistics for the currently persisted index.
    pub fn stats(&self) -> Result<IndexStats> {
        let conn = self.lock_conn()?;
        let (total_files, total_chunks, embedding_dim) = query_totals(&conn)?;
        Ok(IndexStats {
            total_files,
            total_chunks,
            embedding_dim,
            ..IndexStats::default()
        })
    }

    /// Atomically replace all chunks and embeddings for a single relative file path.
    pub fn upsert_file_chunks(
        &self,
        rel_path: &str,
        file_hash: &str,
        mtime: i64,
        chunks: &[CodeChunk],
        embeddings: &[Vec<f32>],
    ) -> Result<()> {
        ensure!(
            chunks.len() == embeddings.len(),
            "chunk count ({}) must equal embedding count ({}) for '{rel_path}'",
            chunks.len(),
            embeddings.len()
        );

        let dim = embeddings.first().map(|v| v.len());
        if let Some(expected_dim) = dim {
            ensure!(expected_dim > 0, "embedding dimension cannot be zero");
            for (idx, emb) in embeddings.iter().enumerate() {
                ensure!(
                    emb.len() == expected_dim,
                    "embedding dim mismatch at chunk {idx} for '{rel_path}': got {}, expected {expected_dim}",
                    emb.len()
                );
            }
        }

        let mut conn = self.lock_conn()?;
        let tx = conn.transaction()?;
        let (deleted_ids, inserted_ids) =
            upsert_file_chunks_tx(&tx, rel_path, file_hash, mtime, chunks, embeddings, dim)?;
        bump_index_generation_tx(&tx)?;
        tx.commit()?;
        drop(conn);
        let inserted: Vec<(i64, Vec<f32>)> = inserted_ids
            .into_iter()
            .zip(embeddings.iter().cloned())
            .collect();
        self.apply_vector_cache_delta(&deleted_ids, &inserted);
        Ok(())
    }

    /// Incrementally index an entire workspace directory using `embedder`.
    ///
    /// Unchanged files (matching `blake3` hash, embedding dimension, and model identity `hf_id`)
    /// are skipped. Deleted files are pruned from `files`, `chunks`, and `chunks_fts`. If the
    /// embedding dimension or model identity (`hf_id`) changed since the last run, all files
    /// are cleared and re-indexed cleanly. Variants sharing the same `hf_id` (such as FP16,
    /// INT8, and 4D `Conv2d` builds of the same model) do not force a rebuild.
    pub fn index_workspace(&self, root: &Path, embedder: &AneEmbedder) -> Result<IndexStats> {
        let started = Instant::now();
        let canonical_root = fs::canonicalize(root)
            .with_context(|| format!("failed to canonicalize workspace {}", root.display()))?;

        let model_dim = embedder.manifest().dim;
        let model_name = embedder.manifest().name.clone();
        let model_hf_id = embedder.manifest().hf_id.clone();

        let (force_reindex, existing) = {
            let mut conn = self.lock_conn()?;
            let stored_dim =
                get_meta(&conn, META_EMBEDDING_DIM)?.and_then(|v| v.parse::<usize>().ok());
            let stored_name = get_meta(&conn, META_MODEL_NAME)?;
            let stored_hf_id = get_meta(&conn, META_MODEL_HF_ID)?;

            let dim_changed = match stored_dim {
                Some(d) if d > 0 => d != model_dim,
                _ => {
                    // Handle existing v0.1 DBs missing `embedding_dim` metadata.
                    let sample_blob_len: Option<i64> = conn
                        .query_row("SELECT LENGTH(embedding) FROM chunks LIMIT 1", [], |r| {
                            r.get(0)
                        })
                        .optional()?;
                    sample_blob_len.is_some_and(|len| {
                        let len = len.max(0) as usize;
                        len != model_dim * 2 && len != model_dim * 4
                    })
                }
            };

            let model_changed = (stored_hf_id.is_some() || stored_name.is_some())
                && !models_are_compatible(
                    stored_hf_id.as_deref(),
                    stored_name.as_deref(),
                    &model_hf_id,
                    &model_name,
                );

            if dim_changed || model_changed {
                info!(
                    stored_model = stored_name.as_deref().unwrap_or("<unknown>"),
                    stored_hf_id = stored_hf_id.as_deref().unwrap_or("<unknown>"),
                    stored_dim = ?stored_dim,
                    new_model = %model_name,
                    new_hf_id = %model_hf_id,
                    new_dim = model_dim,
                    "embedding model or dimension changed; rebuilding workspace index from scratch"
                );
                let tx = conn.transaction()?;
                tx.execute("DELETE FROM chunks_fts", [])?;
                tx.execute("DELETE FROM chunks", [])?;
                tx.execute("DELETE FROM files", [])?;
                set_meta(&tx, META_EMBEDDING_DIM, &model_dim.to_string())?;
                set_meta(&tx, META_MODEL_NAME, &model_name)?;
                set_meta(&tx, META_MODEL_HF_ID, &model_hf_id)?;
                bump_index_generation_tx(&tx)?;
                tx.commit()?;
                self.reset_for_model_change();
                (true, HashMap::new())
            } else {
                // Only backfill missing metadata; never overwrite an existing model label on skip.
                if stored_dim.is_none() {
                    set_meta(&conn, META_EMBEDDING_DIM, &model_dim.to_string())?;
                }
                if stored_name.is_none() {
                    set_meta(&conn, META_MODEL_NAME, &model_name)?;
                }
                if stored_hf_id.is_none() {
                    set_meta(&conn, META_MODEL_HF_ID, &model_hf_id)?;
                }
                let map = load_file_hashes(&conn)?;
                (false, map)
            }
        };

        let files = collect_workspace_files(&canonical_root);
        let total_discovered_files = files.len();
        let mut seen_paths = HashSet::with_capacity(total_discovered_files);
        let mut skipped_files = 0usize;
        let mut indexed_files = 0usize;
        let mut committed_chunks = 0usize;
        let mut pending_chunks = 0usize;
        let mut total_tokens = 0usize;
        let mut read_chunk_secs = 0.0f64;
        let mut embed_secs = 0.0f64;
        let mut sqlite_commit_secs = 0.0f64;
        let mut pending_files: Vec<PendingFile> = Vec::new();
        let mut batch_texts: Vec<String> = Vec::with_capacity(MEGA_BATCH_SIZE);
        let mut batch_owners: Vec<usize> = Vec::with_capacity(MEGA_BATCH_SIZE);

        let flush_mega_batch = |embedder: &AneEmbedder,
                                pending_files: &mut [PendingFile],
                                batch_texts: &mut Vec<String>,
                                batch_owners: &mut Vec<usize>,
                                total_tokens: &mut usize,
                                embed_secs: &mut f64|
         -> Result<()> {
            if batch_texts.is_empty() {
                return Ok(());
            }
            let t_embed = Instant::now();
            let outputs = embedder.embed_batch(batch_texts).with_context(|| {
                format!("failed to embed mega-batch of {} chunks", batch_texts.len())
            })?;
            *embed_secs += t_embed.elapsed().as_secs_f64();
            ensure!(
                outputs.len() == batch_owners.len(),
                "embed_batch returned {} outputs for {} inputs",
                outputs.len(),
                batch_owners.len()
            );
            for (owner_idx, out) in batch_owners.iter().copied().zip(outputs) {
                ensure!(
                    out.embedding.len() == model_dim,
                    "embedding dim mismatch for '{}': got {}, expected {model_dim}",
                    pending_files[owner_idx].rel_path,
                    out.embedding.len()
                );
                *total_tokens += out.token_count;
                pending_files[owner_idx].embeddings.push(out.embedding);
            }
            batch_texts.clear();
            batch_owners.clear();
            Ok(())
        };

        for abs_path in files {
            let t_rc = Instant::now();
            let rel_path = to_rel_key(&canonical_root, &abs_path);
            seen_paths.insert(rel_path.clone());

            let bytes = match fs::read(&abs_path) {
                Ok(b) => b,
                Err(err) => {
                    warn!(path = %abs_path.display(), error = %err, "skipping unreadable file");
                    skipped_files += 1;
                    read_chunk_secs += t_rc.elapsed().as_secs_f64();
                    continue;
                }
            };
            if bytes.is_empty() || bytes.len() as u64 > MAX_FILE_BYTES || is_binary_bytes(&bytes) {
                skipped_files += 1;
                read_chunk_secs += t_rc.elapsed().as_secs_f64();
                continue;
            }

            let file_hash = blake3::hash(&bytes).to_hex().to_string();
            if !force_reindex && existing.get(&rel_path) == Some(&file_hash) {
                skipped_files += 1;
                read_chunk_secs += t_rc.elapsed().as_secs_f64();
                continue;
            }

            let Ok(text) = String::from_utf8(bytes) else {
                debug!(path = %rel_path, "skipping non-UTF-8 file");
                skipped_files += 1;
                read_chunk_secs += t_rc.elapsed().as_secs_f64();
                continue;
            };

            let mtime = file_mtime_secs(&abs_path);
            let language = detect_language(&abs_path);
            let chunks = chunk_text(&rel_path, &text, &language);
            let file_idx = pending_files.len();
            let chunk_count = chunks.len();

            pending_files.push(PendingFile {
                rel_path,
                file_hash,
                mtime,
                chunks,
                embeddings: Vec::with_capacity(chunk_count),
            });
            pending_chunks += chunk_count;

            for chunk_idx in 0..chunk_count {
                batch_texts.push(pending_files[file_idx].chunks[chunk_idx].content.clone());
                batch_owners.push(file_idx);
                if batch_texts.len() == MEGA_BATCH_SIZE {
                    read_chunk_secs += t_rc.elapsed().as_secs_f64();
                    flush_mega_batch(
                        embedder,
                        &mut pending_files,
                        &mut batch_texts,
                        &mut batch_owners,
                        &mut total_tokens,
                        &mut embed_secs,
                    )?;
                }
            }
            if batch_texts.len() < MEGA_BATCH_SIZE {
                read_chunk_secs += t_rc.elapsed().as_secs_f64();
            }

            // Stream completed batches to SQLite and drop in-memory chunks/vectors so
            // large repositories stay bounded in memory and resume cleanly after crashes.
            if pending_files.len() >= INDEX_COMMIT_MAX_FILES
                || pending_chunks >= INDEX_COMMIT_MAX_CHUNKS
            {
                flush_mega_batch(
                    embedder,
                    &mut pending_files,
                    &mut batch_texts,
                    &mut batch_owners,
                    &mut total_tokens,
                    &mut embed_secs,
                )?;
                let t_commit = Instant::now();
                let (files_done, chunks_done) = self.commit_pending_batch(
                    &mut pending_files,
                    model_dim,
                    &model_name,
                    &model_hf_id,
                )?;
                sqlite_commit_secs += t_commit.elapsed().as_secs_f64();
                indexed_files += files_done;
                committed_chunks += chunks_done;
                pending_chunks = 0;
                info!(
                    indexed_files,
                    total_files = total_discovered_files,
                    chunks = committed_chunks,
                    elapsed_secs = format!("{:.2}", started.elapsed().as_secs_f64()),
                    "indexing progress"
                );
            }
        }

        flush_mega_batch(
            embedder,
            &mut pending_files,
            &mut batch_texts,
            &mut batch_owners,
            &mut total_tokens,
            &mut embed_secs,
        )?;
        if !pending_files.is_empty() {
            let t_commit = Instant::now();
            let (files_done, chunks_done) = self.commit_pending_batch(
                &mut pending_files,
                model_dim,
                &model_name,
                &model_hf_id,
            )?;
            sqlite_commit_secs += t_commit.elapsed().as_secs_f64();
            indexed_files += files_done;
            committed_chunks += chunks_done;
            info!(
                indexed_files,
                total_files = total_discovered_files,
                chunks = committed_chunks,
                elapsed_secs = format!("{:.2}", started.elapsed().as_secs_f64()),
                "indexing progress"
            );
        }

        let mut removed_files = 0usize;
        let stale_paths: Vec<String> = existing
            .keys()
            .filter(|p| !seen_paths.contains(*p))
            .cloned()
            .collect();

        let (total_files, total_chunks, embedding_dim) = {
            let mut conn = self.lock_conn()?;
            if !stale_paths.is_empty() {
                let mut all_deleted = Vec::new();
                let tx = conn.transaction()?;
                for stale in &stale_paths {
                    let (changed, del_ids) = delete_file_tx(&tx, stale)?;
                    if changed {
                        removed_files += 1;
                    }
                    all_deleted.extend(del_ids);
                }
                bump_index_generation_tx(&tx)?;
                tx.commit()?;
                drop(conn);
                self.apply_vector_cache_delta(&all_deleted, &[]);
                let conn2 = self.lock_conn()?;
                query_totals(&conn2)?
            } else {
                query_totals(&conn)?
            }
        };

        info!(
            indexed_files,
            total_chunks,
            read_chunk_ms = format!("{:.1}", read_chunk_secs * 1000.0),
            embed_ms = format!("{:.1}", embed_secs * 1000.0),
            sqlite_commit_ms = format!("{:.1}", sqlite_commit_secs * 1000.0),
            total_ms = format!("{:.1}", started.elapsed().as_secs_f64() * 1000.0),
            "indexing stage timing"
        );

        Ok(IndexStats {
            indexed_files,
            skipped_files,
            removed_files,
            total_chunks,
            total_files,
            embedding_dim,
            total_tokens,
            elapsed_ms: started.elapsed().as_secs_f64() * 1000.0,
        })
    }

    /// Incrementally re-index a single file, or remove it from the index if deleted.
    ///
    /// Returns `true` if the index contents changed.
    pub fn reindex_file(
        &self,
        root: &Path,
        file_path: &Path,
        embedder: &AneEmbedder,
    ) -> Result<bool> {
        let canonical_root = fs::canonicalize(root).unwrap_or_else(|_| root.to_path_buf());
        let rel_path = match strip_rel_path(&canonical_root, root, file_path) {
            Some(rel) => rel,
            None => return Ok(false),
        };

        if !file_path.exists() || !file_path.is_file() {
            return self.remove_file(&rel_path);
        }

        if should_skip_relative_path(&canonical_root, file_path) {
            return self.remove_file(&rel_path);
        }

        let meta = match fs::metadata(file_path) {
            Ok(m) => m,
            Err(_) => return self.remove_file(&rel_path),
        };
        if meta.len() == 0 || meta.len() > MAX_FILE_BYTES {
            return self.remove_file(&rel_path);
        }

        let bytes = match fs::read(file_path) {
            Ok(b) => b,
            Err(err) => {
                warn!(path = %file_path.display(), error = %err, "failed to read file for reindex");
                return Ok(false);
            }
        };
        if is_binary_bytes(&bytes) {
            return self.remove_file(&rel_path);
        }

        let file_hash = blake3::hash(&bytes).to_hex().to_string();
        let model_dim = embedder.manifest().dim;
        let model_name = embedder.manifest().name.as_str();
        let model_hf_id = embedder.manifest().hf_id.as_str();

        {
            let conn = self.lock_conn()?;
            let stored_dim =
                get_meta(&conn, META_EMBEDDING_DIM)?.and_then(|v| v.parse::<usize>().ok());
            let stored_name = get_meta(&conn, META_MODEL_NAME)?;
            let stored_hf_id = get_meta(&conn, META_MODEL_HF_ID)?;
            if let Some(d) = stored_dim {
                if d != model_dim {
                    warn!(
                        stored_dim = d,
                        model_dim,
                        path = %rel_path,
                        "embedding dimension changed; run full index_workspace to rebuild index"
                    );
                    return Ok(false);
                }
            }
            if (stored_hf_id.is_some() || stored_name.is_some())
                && !models_are_compatible(
                    stored_hf_id.as_deref(),
                    stored_name.as_deref(),
                    model_hf_id,
                    model_name,
                )
            {
                warn!(
                    stored_model = stored_name.as_deref().unwrap_or("<unknown>"),
                    stored_hf_id = stored_hf_id.as_deref().unwrap_or("<unknown>"),
                    model_name,
                    model_hf_id,
                    path = %rel_path,
                    "embedding model changed; run full index_workspace to rebuild index"
                );
                return Ok(false);
            }
            if let Some(existing_hash) = get_file_hash(&conn, &rel_path)? {
                if existing_hash == file_hash {
                    return Ok(false);
                }
            }
        }

        let Ok(text) = String::from_utf8(bytes) else {
            return self.remove_file(&rel_path);
        };

        let mtime = file_mtime_secs(file_path);
        let language = detect_language(file_path);
        let chunks = chunk_text(&rel_path, &text, &language);

        let embeddings = if chunks.is_empty() {
            Vec::new()
        } else {
            let texts: Vec<String> = chunks.iter().map(|c| c.content.clone()).collect();
            embedder
                .embed_batch(&texts)
                .with_context(|| format!("failed to embed updated file '{rel_path}'"))?
                .into_iter()
                .map(|o| o.embedding)
                .collect()
        };

        self.upsert_file_chunks(&rel_path, &file_hash, mtime, &chunks, &embeddings)?;
        Ok(true)
    }

    /// Run hybrid search (vector cosine + FTS5 BM25 + RRF) and optionally cross-encoder rerank.
    pub fn search(
        &self,
        query: &str,
        embedder: &AneEmbedder,
        reranker: Option<&AneReranker>,
        opts: &SearchOptions,
    ) -> Result<Vec<SearchHit>> {
        if opts.top_k == 0 || query.trim().is_empty() {
            return Ok(Vec::new());
        }

        // Refuse to mix incompatible embedding vector spaces (even when dimensions match).
        {
            let conn = self.lock_conn()?;
            check_model_compatibility_conn(
                &conn,
                &self.db_path,
                &embedder.manifest().name,
                &embedder.manifest().hf_id,
                embedder.manifest().dim,
            )?;
        }

        let query_vec = embedder.embed_query(query)?.embedding;
        let use_active_rerank = opts.use_rerank && reranker.is_some();
        let pool_size = if use_active_rerank {
            adaptive_rerank_pool_size(opts.top_k).max(opts.top_k)
        } else {
            RRF_CANDIDATE_POOL.max(opts.top_k)
        };
        let mut candidates = self.retrieve_candidates(query, &query_vec, pool_size)?;

        if opts.use_rerank {
            if let Some(reranker) = reranker {
                if !candidates.is_empty() {
                    let rerank_limit = candidates.len().min(MAX_RERANK_CANDIDATES);
                    let rerank_slice = &candidates[..rerank_limit];
                    let docs: Vec<String> = rerank_slice
                        .iter()
                        .map(|c| {
                            extract_rerank_window(&c.file_path, &c.snippet, query, RERANK_MAX_CHARS)
                        })
                        .collect();
                    let (reranked, _tokens) = reranker.rerank(query, &docs, None)?;
                    let rerank_scores: Vec<(usize, f32)> = reranked
                        .into_iter()
                        .map(|r| (r.index, r.raw_logit))
                        .collect();
                    let mut hits = fuse_rrf_and_rerank(rerank_slice, &rerank_scores, opts.top_k);
                    if opts.top_k > rerank_limit && candidates.len() > rerank_limit {
                        let max_rrf = candidates
                            .iter()
                            .map(|h| h.rrf_score)
                            .fold(0.0f32, f32::max);
                        let tail_end = opts.top_k.min(candidates.len());
                        for mut tail_hit in candidates.drain(rerank_limit..tail_end) {
                            tail_hit.score = if max_rrf > 0.0 {
                                (tail_hit.rrf_score / max_rrf).clamp(0.0, 1.0) * 0.5
                            } else {
                                0.0
                            };
                            hits.push(tail_hit);
                        }
                    }
                    return Ok(hits);
                }
            }
        }

        candidates.truncate(opts.top_k);
        normalize_rrf_scores(&mut candidates);
        Ok(candidates)
    }

    /// Run hybrid search using a caller-supplied query embedding (no CoreML model required).
    pub fn search_with_vector(
        &self,
        query: &str,
        query_vec: &[f32],
        opts: &SearchOptions,
    ) -> Result<Vec<SearchHit>> {
        self.search_with_vector_filtered(query, query_vec, opts, &SearchFilters::default(), None)
    }

    /// Run filtered hybrid search (`path_glob`, `lang`, `git_modified_only`) with optional
    /// ANE reranking. Delegates directly to [`Self::search`] when `filters` is empty.
    /// Verify that the stored index metadata is compatible with `embedder`.
    pub fn check_model_compatibility(&self, embedder: &AneEmbedder) -> Result<()> {
        let conn = self.lock_conn()?;
        check_model_compatibility_conn(
            &conn,
            &self.db_path,
            &embedder.manifest().name,
            &embedder.manifest().hf_id,
            embedder.manifest().dim,
        )
    }

    pub fn search_filtered(
        &self,
        query: &str,
        embedder: &AneEmbedder,
        reranker: Option<&AneReranker>,
        opts: &SearchOptions,
        filters: &SearchFilters,
        workspace_root: Option<&Path>,
    ) -> Result<Vec<SearchHit>> {
        if filters.is_empty() {
            return self.search(query, embedder, reranker, opts);
        }
        if opts.top_k == 0 || query.trim().is_empty() {
            return Ok(Vec::new());
        }
        self.check_model_compatibility(embedder)?;
        let query_vec = embedder.embed_query(query)?.embedding;
        self.search_with_query_vec_filtered(
            query,
            &query_vec,
            reranker,
            opts,
            filters,
            workspace_root,
        )
    }

    /// Run filtered hybrid search (and optional cross-encoder reranking) using a precomputed
    /// query embedding vector so callers such as `ane_pack_context` avoid embedding twice.
    pub fn search_with_query_vec_filtered(
        &self,
        query: &str,
        query_vec: &[f32],
        reranker: Option<&AneReranker>,
        opts: &SearchOptions,
        filters: &SearchFilters,
        workspace_root: Option<&Path>,
    ) -> Result<Vec<SearchHit>> {
        if opts.top_k == 0 || query.trim().is_empty() || query_vec.is_empty() {
            return Ok(Vec::new());
        }
        let use_active_rerank = opts.use_rerank && reranker.is_some();
        let base_pool = if use_active_rerank {
            adaptive_rerank_pool_size(opts.top_k).max(opts.top_k)
        } else {
            RRF_CANDIDATE_POOL.max(opts.top_k)
        };
        let fetch_pool = if filters.is_empty() {
            base_pool
        } else {
            (base_pool.saturating_mul(8)).max(200)
        };
        let raw_candidates = self.retrieve_candidates(query, query_vec, fetch_pool)?;
        let mut candidates = apply_search_filters(raw_candidates, filters, workspace_root)?;

        if opts.use_rerank {
            if let Some(reranker) = reranker {
                if !candidates.is_empty() {
                    let rerank_limit = candidates.len().min(MAX_RERANK_CANDIDATES);
                    let rerank_slice = &candidates[..rerank_limit];
                    let docs: Vec<String> = rerank_slice
                        .iter()
                        .map(|c| {
                            extract_rerank_window(&c.file_path, &c.snippet, query, RERANK_MAX_CHARS)
                        })
                        .collect();
                    let (reranked, _tokens) = reranker.rerank(query, &docs, None)?;
                    let rerank_scores: Vec<(usize, f32)> = reranked
                        .into_iter()
                        .map(|r| (r.index, r.raw_logit))
                        .collect();
                    let mut hits = fuse_rrf_and_rerank(rerank_slice, &rerank_scores, opts.top_k);
                    if opts.top_k > rerank_limit && candidates.len() > rerank_limit {
                        let max_rrf = candidates
                            .iter()
                            .map(|h| h.rrf_score)
                            .fold(0.0f32, f32::max);
                        let tail_end = opts.top_k.min(candidates.len());
                        for mut tail_hit in candidates.drain(rerank_limit..tail_end) {
                            tail_hit.score = if max_rrf > 0.0 {
                                (tail_hit.rrf_score / max_rrf).clamp(0.0, 1.0) * 0.5
                            } else {
                                0.0
                            };
                            hits.push(tail_hit);
                        }
                    }
                    return Ok(hits);
                }
            }
        }

        candidates.truncate(opts.top_k);
        normalize_rrf_scores(&mut candidates);
        Ok(candidates)
    }

    /// Run filtered hybrid search using a caller-supplied query embedding.
    pub fn search_with_vector_filtered(
        &self,
        query: &str,
        query_vec: &[f32],
        opts: &SearchOptions,
        filters: &SearchFilters,
        workspace_root: Option<&Path>,
    ) -> Result<Vec<SearchHit>> {
        if opts.top_k == 0 {
            return Ok(Vec::new());
        }
        let base_pool = RRF_CANDIDATE_POOL.max(opts.top_k);
        let pool_size = if filters.is_empty() {
            base_pool
        } else {
            (base_pool.saturating_mul(8)).max(200)
        };
        let raw = self.retrieve_candidates(query, query_vec, pool_size)?;
        let mut hits = apply_search_filters(raw, filters, workspace_root)?;
        hits.truncate(opts.top_k);
        normalize_rrf_scores(&mut hits);
        Ok(hits)
    }

    /// Find semantically similar chunks across the workspace using a query embedding, excluding
    /// overlapping lines from `source_file` (or the entire file when `exclude_same_file` is set).
    #[allow(clippy::too_many_arguments)]
    pub fn find_similar_by_vector(
        &self,
        query_vec: &[f32],
        top_k: usize,
        source_file: Option<&str>,
        exclude_lines: Option<(usize, usize)>,
        exclude_same_file: bool,
        filters: &SearchFilters,
        workspace_root: Option<&Path>,
    ) -> Result<Vec<SearchHit>> {
        if top_k == 0 || query_vec.is_empty() {
            return Ok(Vec::new());
        }
        let pool_size = (top_k.saturating_mul(10)).max(200);
        let raw = self.retrieve_candidates("", query_vec, pool_size)?;
        let filtered = apply_search_filters(raw, filters, workspace_root)?;
        let src_norm = source_file.map(|s| s.replace('\\', "/"));

        let mut hits: Vec<SearchHit> = filtered
            .into_iter()
            .filter(|h| {
                let Some(ref src) = src_norm else {
                    return true;
                };
                if h.file_path.replace('\\', "/") != *src {
                    return true;
                }
                if exclude_same_file {
                    return false;
                }
                if let Some((ex_start, ex_end)) = exclude_lines {
                    let overlaps = h.start_line <= ex_end && h.end_line >= ex_start;
                    return !overlaps;
                }
                true
            })
            .collect();

        hits.truncate(top_k);
        let max_vec = hits.iter().map(|h| h.vector_score).fold(0.0f32, f32::max);
        for h in &mut hits {
            h.score = if max_vec > 0.0 {
                (h.vector_score / max_vec).clamp(0.0, 1.0)
            } else {
                0.0
            };
        }
        Ok(hits)
    }

    fn retrieve_candidates(
        &self,
        query: &str,
        query_vec: &[f32],
        limit: usize,
    ) -> Result<Vec<SearchHit>> {
        struct Candidate {
            id: i64,
            file_path: String,
            start_line: usize,
            end_line: usize,
            language: String,
            snippet: String,
            vector_score: f32,
            bm25_score: Option<f32>,
            rrf_score: f32,
        }

        // 1. Vector cosine similarity scan (NO synchronous IVF rebuild & NO FTS5 lock overlap).
        let mut all_vec_scores: Vec<(i64, f32)> = Vec::new();
        let mut vec_score_by_id: HashMap<i64, f32> = HashMap::new();
        let mut chunk_meta_by_id: HashMap<i64, (String, usize, usize, String, String)> =
            HashMap::new();

        let query_norm = normalize_query_vector(query_vec);
        let (db_gen, chunk_count) = {
            let conn = self.lock_conn()?;
            let gen = read_index_generation(&conn);
            let cnt = conn
                .query_row("SELECT COUNT(*) FROM chunks", [], |r| r.get::<_, i64>(0))
                .unwrap_or(0)
                .max(0) as usize;
            (gen, cnt)
        };
        let threshold = ivf_threshold();

        // 1. Vector cosine similarity scan (NO synchronous IVF rebuild & NO FTS5 lock overlap).
        let mut used_ivf_dim: Option<usize> = None;
        let mut used_exact_cache = false;
        if !query_vec.is_empty() {
            let ivf_path = ivf_path_for_db(&self.db_path);
            let mut need_rebuild = false;
            {
                let mut ivf_guard = self.lock_ivf_index()?;
                let should_try_open = ivf_path.is_file()
                    && ivf_guard
                        .as_ref()
                        .is_none_or(|idx| idx.db_generation() != db_gen);
                if should_try_open {
                    match crate::ivf::MmapIvfIndex::open(&ivf_path) {
                        Ok(idx) => {
                            let disk_gen = idx.db_generation();
                            if ivf_guard.is_none() || disk_gen == db_gen {
                                *ivf_guard = Some(idx);
                            }
                            if disk_gen != db_gen && chunk_count > threshold {
                                need_rebuild = true;
                            }
                        }
                        Err(err) => {
                            warn!(path = %ivf_path.display(), error = %err, "failed to open IVF index; keeping fallback");
                            if chunk_count > threshold {
                                need_rebuild = true;
                            }
                        }
                    }
                } else if let Some(idx) = ivf_guard.as_ref() {
                    if idx.db_generation() != db_gen && chunk_count > threshold {
                        need_rebuild = true;
                    }
                } else if chunk_count > threshold {
                    need_rebuild = true;
                }

                if let Some(ivf) = ivf_guard.as_ref() {
                    if ivf.dim() > 0 && query_norm.len() == ivf.dim() {
                        all_vec_scores = ivf.search(&query_norm, VECTOR_TOP_K, ivf_nprobe());
                        used_ivf_dim = Some(ivf.dim());
                    }
                }
            } // `ivf_guard` released before any fallback scan or FTS5 BM25 query.

            if need_rebuild {
                self.spawn_ivf_rebuild_if_needed();
            }

            if used_ivf_dim.is_none() {
                if chunk_count <= threshold {
                    let mut cache_guard = self.lock_vector_cache()?;
                    if cache_guard.is_none() {
                        let conn = self.lock_conn()?;
                        *cache_guard = Some(load_vector_cache(&conn)?);
                    }
                    let cache = cache_guard.as_mut().expect("vector cache populated");
                    let can_score = cache.dim > 0 && query_norm.len() == cache.dim;

                    if can_score && (!cache.ids.is_empty() || !cache.delta_ids.is_empty()) {
                        let mut merged_top: Vec<(i64, f32)> = Vec::new();
                        if !cache.ids.is_empty() {
                            cache.scores_scratch.resize(cache.ids.len(), 0.0);
                            score_matrix_dot(
                                &cache.vectors,
                                cache.dim,
                                &query_norm,
                                &mut cache.scores_scratch,
                            );
                            if !cache.deleted.is_empty() {
                                for &del_id in &cache.deleted {
                                    if let Ok(idx) = cache.ids.binary_search(&del_id) {
                                        cache.scores_scratch[idx] = f32::NEG_INFINITY;
                                    }
                                }
                            }
                            merged_top = select_top_k_scores(
                                &cache.ids,
                                &cache.scores_scratch,
                                VECTOR_TOP_K,
                            );
                            if !cache.deleted.is_empty() {
                                merged_top.retain(|&(id, s)| {
                                    !cache.deleted.contains(&id) && s.is_finite()
                                });
                            }
                        }
                        if !cache.delta_ids.is_empty() {
                            cache
                                .delta_scores_scratch
                                .resize(cache.delta_ids.len(), 0.0);
                            score_matrix_dot(
                                &cache.delta_vectors,
                                cache.dim,
                                &query_norm,
                                &mut cache.delta_scores_scratch,
                            );
                            merged_top.extend(select_top_k_scores(
                                &cache.delta_ids,
                                &cache.delta_scores_scratch,
                                VECTOR_TOP_K,
                            ));
                            merged_top.sort_by(|a, b| {
                                b.1.partial_cmp(&a.1)
                                    .unwrap_or(std::cmp::Ordering::Equal)
                                    .then_with(|| a.0.cmp(&b.0))
                            });
                            merged_top.truncate(VECTOR_TOP_K);
                        }
                        all_vec_scores = merged_top;
                    } else if !cache.ids.is_empty() {
                        let take = cache.ids.len().min(VECTOR_TOP_K);
                        all_vec_scores = cache.ids[..take]
                            .iter()
                            .filter(|id| !cache.deleted.contains(id))
                            .map(|&id| (id, 0.0))
                            .collect();
                    }
                    used_exact_cache = true;
                } else {
                    // Brand-new >threshold DB before first background IVF finishes:
                    // bounded streaming scan (4,096 rows/batch) avoids a 1.5 GB heap spike.
                    let conn = self.lock_conn()?;
                    all_vec_scores = streaming_exact_top_k(&conn, &query_norm, VECTOR_TOP_K)?;
                    used_ivf_dim = Some(query_norm.len());
                }
            }

            for &(id, sim) in &all_vec_scores {
                vec_score_by_id.insert(id, sim);
            }
        }

        // 2. Keyword BM25 search holding ONLY `conn` (never blocks concurrent IVF/vector scans).
        //    Two-stage: run narrow `AND` over top distinctive terms first; backfill with `OR`
        //    only if fewer than `BM25_TOP_K` rows matched.
        let conn = self.lock_conn()?;
        let mut bm25_hits: Vec<(i64, f32)> = Vec::new();
        let mut bm25_seen: HashSet<i64> = HashSet::new();
        if let Some((and_query, or_query)) = build_fts_queries(query) {
            let run_fts = |fts_q: &str,
                           limit: usize,
                           hits: &mut Vec<(i64, f32)>,
                           seen: &mut HashSet<i64>,
                           meta: &mut HashMap<i64, (String, usize, usize, String, String)>|
             -> Result<(), rusqlite::Error> {
                let mut stmt = conn.prepare_cached(
                    "SELECT m.rowid, m.rank,
                            c.file_path, c.start_line, c.end_line, c.language, c.content
                     FROM (
                         SELECT rowid, bm25(chunks_fts) AS rank
                         FROM chunks_fts
                         WHERE chunks_fts MATCH ?1
                         ORDER BY rank ASC
                         LIMIT ?2
                     ) m
                     JOIN chunks c ON c.id = m.rowid
                     ORDER BY m.rank ASC",
                )?;
                let rows = stmt.query_map(params![fts_q, limit as i64], |row| {
                    Ok((
                        row.get::<_, i64>(0)?,
                        row.get::<_, f64>(1)?,
                        row.get::<_, String>(2)?,
                        row.get::<_, i64>(3)?,
                        row.get::<_, i64>(4)?,
                        row.get::<_, String>(5)?,
                        row.get::<_, String>(6)?,
                    ))
                })?;

                for row in rows {
                    let (id, raw_bm25, file_path, start_line, end_line, language, content) = row?;
                    if !seen.insert(id) {
                        continue;
                    }
                    // FTS5 `bm25()` returns lower/more-negative values for stronger matches.
                    let score = (-raw_bm25) as f32;
                    hits.push((id, score));
                    meta.entry(id).or_insert((
                        file_path,
                        start_line as usize,
                        end_line as usize,
                        language,
                        content,
                    ));
                    if hits.len() >= BM25_TOP_K {
                        break;
                    }
                }
                Ok(())
            };

            let mut failed = false;
            if let Some(ref aq) = and_query {
                if let Err(err) = run_fts(
                    aq,
                    BM25_TOP_K,
                    &mut bm25_hits,
                    &mut bm25_seen,
                    &mut chunk_meta_by_id,
                ) {
                    warn!(query = %query, fts_query = %aq, error = %err, "FTS5 AND query failed; falling back to OR");
                    failed = true;
                }
            }
            if !failed && bm25_hits.len() < BM25_TOP_K {
                if let Err(err) = run_fts(
                    &or_query,
                    BM25_TOP_K,
                    &mut bm25_hits,
                    &mut bm25_seen,
                    &mut chunk_meta_by_id,
                ) {
                    warn!(query = %query, fts_query = %or_query, error = %err, "FTS5 BM25 query failed; falling back to vector results");
                    bm25_hits.clear();
                }
            } else if failed {
                bm25_hits.clear();
                bm25_seen.clear();
                if let Err(err) = run_fts(
                    &or_query,
                    BM25_TOP_K,
                    &mut bm25_hits,
                    &mut bm25_seen,
                    &mut chunk_meta_by_id,
                ) {
                    warn!(query = %query, fts_query = %or_query, error = %err, "FTS5 BM25 fallback failed");
                    bm25_hits.clear();
                }
            }
        }

        // Backfill exact cosine scores for BM25 hits outside the top-K vector pool.
        let mut backfilled_from_cache = false;
        if used_exact_cache {
            let cache_guard = self.lock_vector_cache()?;
            if let Some(cache) = cache_guard.as_ref() {
                if cache.dim > 0 && query_norm.len() == cache.dim {
                    for &(id, _) in &bm25_hits {
                        if let std::collections::hash_map::Entry::Vacant(e) =
                            vec_score_by_id.entry(id)
                        {
                            if let Some(pos) = cache.delta_ids.iter().position(|&did| did == id) {
                                let off = pos * cache.dim;
                                let sim = dot_product_unrolled(
                                    &query_norm,
                                    &cache.delta_vectors[off..off + cache.dim],
                                );
                                e.insert(sim);
                            } else if !cache.deleted.contains(&id) {
                                if let Ok(idx) = cache.ids.binary_search(&id) {
                                    let off = idx * cache.dim;
                                    let sim = dot_product_unrolled(
                                        &query_norm,
                                        &cache.vectors[off..off + cache.dim],
                                    );
                                    e.insert(sim);
                                }
                            }
                        }
                    }
                    backfilled_from_cache = true;
                }
            }
        }
        if !backfilled_from_cache {
            if let Some(expected_dim) = used_ivf_dim {
                if let Ok(mut stmt) =
                    conn.prepare_cached("SELECT embedding FROM chunks WHERE id = ?1")
                {
                    for &(id, _) in &bm25_hits {
                        if let std::collections::hash_map::Entry::Vacant(e) =
                            vec_score_by_id.entry(id)
                        {
                            if let Ok(blob) =
                                stmt.query_row(params![id], |r| r.get::<_, Vec<u8>>(0))
                            {
                                let mut emb = decode_embedding(&blob, expected_dim);
                                if emb.len() == expected_dim {
                                    l2_normalize(&mut emb);
                                    e.insert(dot_product_unrolled(&query_norm, &emb));
                                }
                            }
                        }
                    }
                }
            }
        }

        // Load metadata only for top-K vector hits not already fetched via BM25.
        if !all_vec_scores.is_empty() {
            let mut stmt = conn.prepare_cached(
                "SELECT file_path, start_line, end_line, language, content
                 FROM chunks
                 WHERE id = ?1",
            )?;
            for &(id, _) in &all_vec_scores {
                if chunk_meta_by_id.contains_key(&id) {
                    continue;
                }
                let meta_row = stmt
                    .query_row(params![id], |row| {
                        Ok((
                            row.get::<_, String>(0)?,
                            row.get::<_, i64>(1)?,
                            row.get::<_, i64>(2)?,
                            row.get::<_, String>(3)?,
                            row.get::<_, String>(4)?,
                        ))
                    })
                    .optional()?;
                if let Some((file_path, start_line, end_line, language, content)) = meta_row {
                    chunk_meta_by_id.insert(
                        id,
                        (
                            file_path,
                            start_line as usize,
                            end_line as usize,
                            language,
                            content,
                        ),
                    );
                }
            }
        }

        // 3. Reciprocal Rank Fusion (k = 60).
        let mut merged: HashMap<i64, Candidate> = HashMap::new();

        for (rank, (id, sim)) in all_vec_scores.iter().enumerate() {
            if let Some((file_path, start_line, end_line, language, snippet)) =
                chunk_meta_by_id.get(id)
            {
                let entry = merged.entry(*id).or_insert_with(|| Candidate {
                    id: *id,
                    file_path: file_path.clone(),
                    start_line: *start_line,
                    end_line: *end_line,
                    language: language.clone(),
                    snippet: snippet.clone(),
                    vector_score: *sim,
                    bm25_score: None,
                    rrf_score: 0.0,
                });
                entry.rrf_score += 1.0 / (RRF_K + rank as f32 + 1.0);
            }
        }

        for (rank, (id, bm25)) in bm25_hits.iter().enumerate() {
            if let Some((file_path, start_line, end_line, language, snippet)) =
                chunk_meta_by_id.get(id)
            {
                let vector_score = vec_score_by_id.get(id).copied().unwrap_or(0.0);
                let entry = merged.entry(*id).or_insert_with(|| Candidate {
                    id: *id,
                    file_path: file_path.clone(),
                    start_line: *start_line,
                    end_line: *end_line,
                    language: language.clone(),
                    snippet: snippet.clone(),
                    vector_score,
                    bm25_score: None,
                    rrf_score: 0.0,
                });
                entry.bm25_score = Some(*bm25);
                entry.rrf_score += 1.0 / (RRF_K + rank as f32 + 1.0);
            }
        }

        let mut ranked: Vec<Candidate> = merged.into_values().collect();
        ranked.sort_by(|a, b| {
            b.rrf_score
                .partial_cmp(&a.rrf_score)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| {
                    b.vector_score
                        .partial_cmp(&a.vector_score)
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .then_with(|| a.id.cmp(&b.id))
        });
        ranked.truncate(limit);

        Ok(ranked
            .into_iter()
            .map(|c| SearchHit {
                file_path: c.file_path,
                start_line: c.start_line,
                end_line: c.end_line,
                language: c.language,
                snippet: c.snippet,
                vector_score: c.vector_score,
                bm25_score: c.bm25_score,
                rrf_score: c.rrf_score,
                rerank_score: None,
                score: c.rrf_score,
            })
            .collect())
    }

    fn commit_pending_batch(
        &self,
        pending_files: &mut Vec<PendingFile>,
        model_dim: usize,
        model_name: &str,
        model_hf_id: &str,
    ) -> Result<(usize, usize)> {
        if pending_files.is_empty() {
            return Ok((0, 0));
        }

        let files_count = pending_files.len();
        let mut chunks_count = 0usize;
        let mut deleted_ids = Vec::new();
        let mut inserted: Vec<(i64, Vec<f32>)> = Vec::new();
        {
            let mut conn = self.lock_conn()?;
            let tx = conn.transaction()?;
            for file in pending_files.iter() {
                ensure!(
                    file.chunks.len() == file.embeddings.len(),
                    "chunk count ({}) must equal embedding count ({}) for '{}'",
                    file.chunks.len(),
                    file.embeddings.len(),
                    file.rel_path
                );
                let (del_ids, ins_ids) = upsert_file_chunks_tx(
                    &tx,
                    &file.rel_path,
                    &file.file_hash,
                    file.mtime,
                    &file.chunks,
                    &file.embeddings,
                    None,
                )?;
                deleted_ids.extend(del_ids);
                for (id, emb) in ins_ids.into_iter().zip(file.embeddings.iter()) {
                    inserted.push((id, emb.clone()));
                }
                chunks_count += file.chunks.len();
            }
            if get_meta(&tx, META_EMBEDDING_DIM)?.is_none() {
                set_meta(&tx, META_EMBEDDING_DIM, &model_dim.to_string())?;
            }
            if get_meta(&tx, META_MODEL_NAME)?.is_none() {
                set_meta(&tx, META_MODEL_NAME, model_name)?;
            }
            if get_meta(&tx, META_MODEL_HF_ID)?.is_none() {
                set_meta(&tx, META_MODEL_HF_ID, model_hf_id)?;
            }
            bump_index_generation_tx(&tx)?;
            tx.commit()?;
        }
        self.apply_vector_cache_delta(&deleted_ids, &inserted);
        pending_files.clear();
        Ok((files_count, chunks_count))
    }

    fn remove_file(&self, rel_path: &str) -> Result<bool> {
        let mut conn = self.lock_conn()?;
        let tx = conn.transaction()?;
        let (changed, del_ids) = delete_file_tx(&tx, rel_path)?;
        if changed {
            bump_index_generation_tx(&tx)?;
        }
        tx.commit()?;
        drop(conn);
        if changed || !del_ids.is_empty() {
            self.apply_vector_cache_delta(&del_ids, &[]);
        }
        Ok(changed)
    }

    /// Build (or rebuild) the persistent `mmap` IVF-Flat index (`<db_path>.ivf`) from SQLite.
    pub fn build_ivf_index(&self, num_lists: Option<usize>) -> Result<crate::ivf::IvfBuildStats> {
        let conn = self.lock_conn()?;
        let db_gen = read_index_generation(&conn);
        let ivf_path = ivf_path_for_db(&self.db_path);
        let stats = build_ivf_from_conn(&conn, &ivf_path, num_lists, db_gen)?;
        drop(conn);
        let loaded = crate::ivf::MmapIvfIndex::open(&ivf_path)?;
        let mut ivf_guard = self.lock_ivf_index()?;
        *ivf_guard = Some(loaded);
        Ok(stats)
    }

    /// Current persisted database generation counter (bumped on every write transaction).
    pub fn index_generation(&self) -> Result<u64> {
        let conn = self.lock_conn()?;
        Ok(read_index_generation(&conn))
    }

    /// Returns `true` while a background IVF rebuild thread is active.
    pub fn is_ivf_rebuilding(&self) -> bool {
        self.ivf_rebuilding.load(Ordering::Acquire)
    }

    fn spawn_ivf_rebuild_if_needed(&self) {
        if self
            .ivf_rebuilding
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return;
        }
        let db_path = self.db_path.clone();
        let flag = Arc::clone(&self.ivf_rebuilding);
        let threshold = ivf_threshold();
        thread::spawn(move || {
            struct RebuildGuard(Arc<AtomicBool>);
            impl Drop for RebuildGuard {
                fn drop(&mut self) {
                    self.0.store(false, Ordering::Release);
                }
            }
            let _guard = RebuildGuard(flag);
            let bg_conn = match Connection::open(&db_path) {
                Ok(c) => {
                    let _ = c.execute_batch("PRAGMA busy_timeout = 5000;");
                    c
                }
                Err(err) => {
                    warn!(path = %db_path.display(), error = %err, "background IVF rebuild failed to open SQLite");
                    return;
                }
            };
            let count = bg_conn
                .query_row("SELECT COUNT(*) FROM chunks", [], |r| r.get::<_, i64>(0))
                .unwrap_or(0)
                .max(0) as usize;
            if count <= threshold {
                return;
            }
            let db_gen = read_index_generation(&bg_conn);
            let ivf_path = ivf_path_for_db(&db_path);
            match build_ivf_from_conn(&bg_conn, &ivf_path, None, db_gen) {
                Ok(stats) => {
                    info!(
                        vectors = stats.num_vectors,
                        lists = stats.num_lists,
                        db_generation = db_gen,
                        elapsed_ms = format!("{:.1}", stats.elapsed_ms),
                        "background IVF index rebuild complete"
                    );
                }
                Err(err) => {
                    warn!(path = %ivf_path.display(), error = %err, "background IVF rebuild failed");
                }
            }
        });
    }

    fn reset_for_model_change(&self) {
        match self.ivf_index.lock() {
            Ok(mut ivf) => *ivf = None,
            Err(poisoned) => *poisoned.into_inner() = None,
        }
        let ivf_path = ivf_path_for_db(&self.db_path);
        if ivf_path.exists() {
            let _ = fs::remove_file(&ivf_path);
        }
        self.invalidate_vector_cache();
    }

    fn apply_vector_cache_delta(&self, deleted_ids: &[i64], inserted: &[(i64, Vec<f32>)]) {
        if deleted_ids.is_empty() && inserted.is_empty() {
            return;
        }
        let mut guard = match self.vector_cache.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        let Some(cache) = guard.as_mut() else {
            return;
        };
        for &id in deleted_ids {
            cache.deleted.insert(id);
            if let Some(pos) = cache.delta_ids.iter().position(|&did| did == id) {
                let dim = cache.dim;
                cache.delta_ids.swap_remove(pos);
                let last_start = cache.delta_vectors.len().saturating_sub(dim);
                if pos * dim < last_start && dim > 0 {
                    cache
                        .delta_vectors
                        .copy_within(last_start..last_start + dim, pos * dim);
                }
                cache.delta_vectors.truncate(last_start);
            }
        }
        for (id, raw_emb) in inserted {
            if cache.dim == 0 {
                cache.dim = raw_emb.len();
            } else if raw_emb.len() != cache.dim {
                *guard = None;
                return;
            }
            let mut emb = raw_emb.clone();
            l2_normalize(&mut emb);
            cache.deleted.remove(id);
            if let Some(pos) = cache.delta_ids.iter().position(|&did| did == *id) {
                let off = pos * cache.dim;
                cache.delta_vectors[off..off + cache.dim].copy_from_slice(&emb);
            } else {
                cache.delta_ids.push(*id);
                cache.delta_vectors.extend_from_slice(&emb);
            }
        }
        if cache.deleted.len() + cache.delta_ids.len() >= DELTA_COMPACT_THRESHOLD {
            *guard = None;
        }
    }

    fn invalidate_vector_cache(&self) {
        match self.vector_cache.lock() {
            Ok(mut cache) => {
                *cache = None;
            }
            Err(poisoned) => {
                *poisoned.into_inner() = None;
            }
        }
    }

    fn lock_ivf_index(
        &self,
    ) -> Result<std::sync::MutexGuard<'_, Option<crate::ivf::MmapIvfIndex>>> {
        self.ivf_index
            .lock()
            .map_err(|_| anyhow::anyhow!("index IVF mutex poisoned"))
    }

    fn lock_vector_cache(&self) -> Result<std::sync::MutexGuard<'_, Option<CachedVectors>>> {
        self.vector_cache
            .lock()
            .map_err(|_| anyhow::anyhow!("index vector cache mutex poisoned"))
    }

    fn lock_conn(&self) -> Result<std::sync::MutexGuard<'_, Connection>> {
        self.conn
            .lock()
            .map_err(|_| anyhow::anyhow!("index SQLite connection mutex poisoned"))
    }
}

/// Normalize a model name into its base family identifier by stripping known
/// precision/layout suffixes (`-ane4d`, `-int8`, `-fp16`, `-fp32`) for legacy DB fallback.
fn normalize_model_family_name(name: &str) -> String {
    let mut s = name.trim().to_ascii_lowercase();
    loop {
        let stripped = s
            .strip_suffix("-ane4d")
            .or_else(|| s.strip_suffix("-int8"))
            .or_else(|| s.strip_suffix("-fp16"))
            .or_else(|| s.strip_suffix("-fp32"));
        match stripped {
            Some(next) => s = next.to_string(),
            None => return s,
        }
    }
}

/// Return `true` if a persisted index model is vector-space-compatible with the active embedder.
///
/// Prefers exact case-insensitive `hf_id` equality (so 3D FP16, INT8, and 4D `Conv2d` builds of
/// the same base model share an index without rebuilding). Falls back to normalized family name
/// equality for legacy DBs created before `model_hf_id` metadata existed.
pub fn models_are_compatible(
    stored_hf_id: Option<&str>,
    stored_name: Option<&str>,
    current_hf_id: &str,
    current_name: &str,
) -> bool {
    if let Some(sh) = stored_hf_id.map(str::trim).filter(|s| !s.is_empty()) {
        if !current_hf_id.trim().is_empty() {
            return sh.eq_ignore_ascii_case(current_hf_id.trim());
        }
    }
    if let Some(sn) = stored_name.map(str::trim).filter(|s| !s.is_empty()) {
        return normalize_model_family_name(sn) == normalize_model_family_name(current_name);
    }
    true
}

fn check_model_compatibility_conn(
    conn: &Connection,
    db_path: &Path,
    model_name: &str,
    model_hf_id: &str,
    model_dim: usize,
) -> Result<()> {
    let has_chunks: Option<i64> = conn
        .query_row("SELECT 1 FROM chunks LIMIT 1", [], |r| r.get(0))
        .optional()?;
    if has_chunks.is_none() {
        return Ok(());
    }

    let stored_dim = get_meta(conn, META_EMBEDDING_DIM)?.and_then(|v| v.parse::<usize>().ok());
    let stored_name = get_meta(conn, META_MODEL_NAME)?;
    let stored_hf_id = get_meta(conn, META_MODEL_HF_ID)?;

    if let Some(d) = stored_dim {
        if d > 0 && d != model_dim {
            anyhow::bail!(
                "index '{}' was built with dim={d} (model '{}'), incompatible with active model '{model_name}' (dim={model_dim}). Re-index with: ane-sidecar index <workspace> --model {model_name}",
                db_path.display(),
                stored_name.as_deref().unwrap_or("<unknown>")
            );
        }
    }

    if (stored_hf_id.is_some() || stored_name.is_some())
        && !models_are_compatible(
            stored_hf_id.as_deref(),
            stored_name.as_deref(),
            model_hf_id,
            model_name,
        )
    {
        anyhow::bail!(
            "index '{}' was built with model '{}' (hf_id='{}'), incompatible with active model '{model_name}' (hf_id='{model_hf_id}'). Re-index with: ane-sidecar index <workspace> --model {model_name}",
            db_path.display(),
            stored_name.as_deref().unwrap_or("<unknown>"),
            stored_hf_id.as_deref().unwrap_or("<unknown>")
        );
    }
    Ok(())
}

/// Compute an adaptive candidate pool size for cross-encoder reranking.
///
/// Scales at `4 * top_k`, clamped to `[12, 20]`, always at least `top_k`, and hard-capped
/// at `MAX_RERANK_CANDIDATES` (`32`) so extreme `top_k` values cannot stall reranking.
pub fn adaptive_rerank_pool_size(top_k: usize) -> usize {
    top_k
        .saturating_mul(4)
        .clamp(12, 20)
        .max(top_k)
        .min(MAX_RERANK_CANDIDATES)
}

/// Extract a compact, query-aware, UTF-8-safe snippet window for cross-encoder reranking.
///
/// Prepends `file_path\n` when the path is compact (`<= 80` chars) and enough room remains for
/// snippet content. If the entire `file_path\nsnippet` already fits in `max_chars`, it is
/// returned intact.
pub fn extract_rerank_window(
    file_path: &str,
    snippet: &str,
    query: &str,
    max_chars: usize,
) -> String {
    if max_chars == 0 {
        return String::new();
    }

    let full_chars = if file_path.is_empty() {
        snippet.chars().count()
    } else {
        file_path.chars().count() + 1 + snippet.chars().count()
    };
    if full_chars <= max_chars {
        return if file_path.is_empty() {
            snippet.to_string()
        } else {
            format!("{file_path}\n{snippet}")
        };
    }

    let path_chars = file_path.chars().count();
    let header_cost = path_chars + 1;
    let include_header = !file_path.is_empty()
        && path_chars <= RERANK_HEADER_MAX_CHARS
        && header_cost + 16 <= max_chars;

    let body_budget = if include_header {
        max_chars - header_cost
    } else {
        max_chars
    };

    let terms = extract_query_terms(query);
    let body = select_snippet_window(snippet, &terms, body_budget);

    if include_header {
        format!("{file_path}\n{body}")
    } else {
        body
    }
}

fn normalize_rrf_scores(hits: &mut [SearchHit]) {
    let max_rrf = hits.iter().map(|h| h.rrf_score).fold(0.0f32, f32::max);
    if max_rrf > 0.0 {
        for hit in hits {
            hit.score = (hit.rrf_score / max_rrf).clamp(0.0, 1.0);
        }
    }
}

struct PendingFile {
    rel_path: String,
    file_hash: String,
    mtime: i64,
    chunks: Vec<CodeChunk>,
    embeddings: Vec<Vec<f32>>,
}

/// Fuse normalized RRF scores with cross-encoder raw logits using confidence gating.
///
/// Because `ms-marco-minilm-l6` is trained on English web QA rather than source code, RRF
/// remains strongly anchored (`RERANK_BASE_WEIGHT`). When reranker logits are weak
/// (`max_logit < -2.0`), flat (`logit_spread < 0.75`), or too sparse (`< 2` scores), the fusion
/// smoothly falls back to pure normalized RRF.
pub fn fuse_rrf_and_rerank(
    candidates: &[SearchHit],
    rerank_scores: &[(usize, f32)],
    top_k: usize,
) -> Vec<SearchHit> {
    if candidates.is_empty() || top_k == 0 {
        return Vec::new();
    }

    let max_rrf = candidates
        .iter()
        .map(|c| c.rrf_score)
        .fold(0.0f32, f32::max);

    let mut logit_by_idx: HashMap<usize, f32> = HashMap::with_capacity(rerank_scores.len());
    let mut min_logit = f32::INFINITY;
    let mut max_logit = f32::NEG_INFINITY;
    let mut valid_count = 0usize;

    for &(idx, logit) in rerank_scores {
        if idx < candidates.len() && logit.is_finite() {
            if logit_by_idx.insert(idx, logit).is_none() {
                valid_count += 1;
            }
            if logit < min_logit {
                min_logit = logit;
            }
            if logit > max_logit {
                max_logit = logit;
            }
        }
    }

    // Recompute min/max strictly from deduplicated map values if any index appeared twice.
    if valid_count > 0 && valid_count < rerank_scores.len() {
        min_logit = f32::INFINITY;
        max_logit = f32::NEG_INFINITY;
        for &logit in logit_by_idx.values() {
            if logit < min_logit {
                min_logit = logit;
            }
            if logit > max_logit {
                max_logit = logit;
            }
        }
    }

    let logit_spread = if valid_count >= 2 {
        (max_logit - min_logit).max(0.0)
    } else {
        0.0
    };

    let rerank_weight = if valid_count < 2
        || max_logit < RERANK_MIN_MAX_LOGIT
        || logit_spread < RERANK_MIN_LOGIT_SPREAD
    {
        0.0
    } else {
        let max_conf = ((max_logit - RERANK_MIN_MAX_LOGIT)
            / (RERANK_FULL_MAX_LOGIT - RERANK_MIN_MAX_LOGIT))
            .clamp(0.0, 1.0);
        let spread_conf = ((logit_spread - RERANK_MIN_LOGIT_SPREAD)
            / (RERANK_FULL_LOGIT_SPREAD - RERANK_MIN_LOGIT_SPREAD))
            .clamp(0.0, 1.0);
        RERANK_BASE_WEIGHT * max_conf * spread_conf
    };

    let mut hits: Vec<SearchHit> = candidates
        .iter()
        .enumerate()
        .map(|(idx, cand)| {
            let mut hit = cand.clone();
            let rrf_norm = if max_rrf > 0.0 {
                (hit.rrf_score / max_rrf).clamp(0.0, 1.0)
            } else {
                0.0
            };

            if let Some(&logit) = logit_by_idx.get(&idx) {
                hit.rerank_score = Some(logit);
                if rerank_weight > 0.0 {
                    let rerank_prob = sigmoid_f32(logit);
                    let rerank_minmax = if logit_spread > 1e-6 {
                        ((logit - min_logit) / logit_spread).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    let rerank_signal = 0.5 * rerank_prob + 0.5 * rerank_minmax;
                    hit.score = (1.0 - rerank_weight) * rrf_norm + rerank_weight * rerank_signal;
                } else {
                    hit.score = rrf_norm;
                }
            } else {
                hit.rerank_score = None;
                hit.score = (1.0 - rerank_weight) * rrf_norm;
            }
            hit
        })
        .collect();

    hits.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| {
                b.rrf_score
                    .partial_cmp(&a.rrf_score)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .then_with(|| {
                b.vector_score
                    .partial_cmp(&a.vector_score)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .then_with(|| a.file_path.cmp(&b.file_path))
            .then_with(|| a.start_line.cmp(&b.start_line))
    });
    hits.truncate(top_k);
    hits
}

fn sigmoid_f32(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let ex = x.exp();
        ex / (1.0 + ex)
    }
}

fn extract_query_terms(query: &str) -> Vec<String> {
    let mut terms = Vec::new();
    let mut seen = HashSet::new();
    let mut buf = String::new();

    let flush = |raw: &mut String, terms: &mut Vec<String>, seen: &mut HashSet<String>| {
        if raw.is_empty() {
            return;
        }
        let lower = std::mem::take(raw).to_lowercase();
        if lower.chars().count() >= 2 && seen.insert(lower.clone()) {
            terms.push(lower.clone());
        }
        if lower.contains('_') {
            for part in lower.split('_') {
                if part.chars().count() >= 2 && seen.insert(part.to_string()) {
                    terms.push(part.to_string());
                }
            }
        }
    };

    for ch in query.chars() {
        if ch.is_alphanumeric() || ch == '_' {
            buf.push(ch);
        } else {
            flush(&mut buf, &mut terms, &mut seen);
        }
    }
    flush(&mut buf, &mut terms, &mut seen);

    terms
}

fn select_snippet_window(snippet: &str, terms: &[String], max_chars: usize) -> String {
    if max_chars == 0 || snippet.is_empty() {
        return String::new();
    }
    if snippet.chars().count() <= max_chars {
        return snippet.to_string();
    }
    if terms.is_empty() {
        return slice_chars(snippet, 0, max_chars).to_string();
    }

    let lines: Vec<&str> = snippet.lines().collect();
    if lines.is_empty() {
        return slice_chars(snippet, 0, max_chars).to_string();
    }

    let term_chars: Vec<Vec<char>> = terms.iter().map(|t| t.chars().collect()).collect();

    let mut best_line_idx = 0usize;
    let mut best_score = 0usize;
    for (idx, line) in lines.iter().enumerate() {
        let lower = line.to_lowercase();
        let mut distinct = 0usize;
        let mut total = 0usize;
        for term in terms {
            let count = lower.matches(term.as_str()).count();
            if count > 0 {
                distinct += 1;
                total += count;
            }
        }
        let score = distinct * 10 + total;
        if score > best_score {
            best_score = score;
            best_line_idx = idx;
        }
    }

    if best_score == 0 {
        return slice_chars(snippet, 0, max_chars).to_string();
    }

    let best_line = lines[best_line_idx];
    let best_line_len = best_line.chars().count();
    if lines.len() == 1 || best_line_len > max_chars {
        let center_char = find_best_match_char_center(best_line, &term_chars).unwrap_or(0);
        return centered_char_window(best_line, center_char, max_chars).to_string();
    }

    let line_lens: Vec<usize> = lines.iter().map(|l| l.chars().count()).collect();
    let mut lo = best_line_idx;
    let mut hi = best_line_idx;
    let mut used = line_lens[best_line_idx];

    loop {
        let can_up = lo > 0 && used + 1 + line_lens[lo - 1] <= max_chars;
        let can_down = hi + 1 < lines.len() && used + 1 + line_lens[hi + 1] <= max_chars;
        if !can_up && !can_down {
            break;
        }
        if can_up && can_down {
            let up_span = best_line_idx - (lo - 1);
            let down_span = (hi + 1) - best_line_idx;
            if up_span <= down_span {
                lo -= 1;
                used += 1 + line_lens[lo];
            } else {
                hi += 1;
                used += 1 + line_lens[hi];
            }
        } else if can_up {
            lo -= 1;
            used += 1 + line_lens[lo];
        } else {
            hi += 1;
            used += 1 + line_lens[hi];
        }
    }

    let joined = lines[lo..=hi].join("\n");
    if joined.chars().count() > max_chars {
        slice_chars(&joined, 0, max_chars).to_string()
    } else {
        joined
    }
}

fn find_best_match_char_center(text: &str, term_chars: &[Vec<char>]) -> Option<usize> {
    let mut lower_chars: Vec<char> = Vec::new();
    let mut orig_char_indices: Vec<usize> = Vec::new();
    for (orig_ci, ch) in text.chars().enumerate() {
        for lc in ch.to_lowercase() {
            lower_chars.push(lc);
            orig_char_indices.push(orig_ci);
        }
    }

    let mut best: Option<(usize, usize)> = None; // (term_len, center_orig_char)
    for tc in term_chars {
        if tc.is_empty() || tc.len() > lower_chars.len() {
            continue;
        }
        if let Some(pos) = lower_chars
            .windows(tc.len())
            .position(|w| w == tc.as_slice())
        {
            let start_orig = orig_char_indices[pos];
            let end_orig = orig_char_indices[pos + tc.len() - 1];
            let center = start_orig + (end_orig.saturating_sub(start_orig)) / 2;
            match best {
                Some((best_len, _)) if tc.len() <= best_len => {}
                _ => best = Some((tc.len(), center)),
            }
        }
    }

    best.map(|(_, center)| center)
}

fn centered_char_window(text: &str, center_char: usize, max_chars: usize) -> &str {
    let total_chars = text.chars().count();
    if total_chars <= max_chars {
        return text;
    }
    let half = max_chars / 2;
    let start_char = if center_char <= half {
        0
    } else if center_char + (max_chars - half) > total_chars {
        total_chars.saturating_sub(max_chars)
    } else {
        center_char - half
    };
    slice_chars(text, start_char, max_chars)
}

fn slice_chars(s: &str, start_char: usize, len_chars: usize) -> &str {
    if len_chars == 0 || s.is_empty() {
        return "";
    }
    let mut start_byte = s.len();
    let mut end_byte = s.len();
    let end_char = start_char.saturating_add(len_chars);

    for (ci, (bi, _)) in s.char_indices().enumerate() {
        if ci == start_char {
            start_byte = bi;
        }
        if ci == end_char {
            end_byte = bi;
            break;
        }
    }

    if start_byte >= end_byte {
        ""
    } else {
        &s[start_byte..end_byte]
    }
}

/// Sanitize arbitrary natural-language or code queries into a safe SQLite FTS5 expression.
///
/// Extracts alphanumeric/`_` tokens, wraps each in double quotes (neutralizing FTS5 operators
/// such as `AND`, `OR`, `NOT`, `NEAR`, `*`, `^`, `:`, parens, and quotes), and joins them
/// with `OR`. Returns `None` if no searchable terms remain.
fn is_fts_stopword(lower: &str) -> bool {
    matches!(
        lower,
        "the"
            | "a"
            | "an"
            | "of"
            | "to"
            | "in"
            | "is"
            | "are"
            | "be"
            | "was"
            | "were"
            | "and"
            | "or"
            | "not"
            | "for"
            | "with"
            | "on"
            | "at"
            | "by"
            | "from"
            | "as"
            | "it"
            | "this"
            | "that"
            | "how"
            | "what"
            | "why"
            | "when"
            | "where"
            | "does"
            | "do"
            | "did"
            | "can"
            | "could"
            | "should"
            | "would"
            | "fn"
            | "pub"
            | "self"
            | "let"
            | "mut"
            | "return"
            | "impl"
            | "struct"
            | "enum"
            | "trait"
            | "mod"
            | "use"
            | "const"
            | "static"
            | "def"
            | "class"
            | "import"
            | "async"
            | "await"
            | "true"
            | "false"
            | "none"
            | "null"
            | "var"
            | "val"
            | "func"
    )
}

fn fts_term_score(term: &str) -> usize {
    let has_underscore = term.contains('_');
    let has_upper = term.chars().any(|c| c.is_ascii_uppercase());
    let has_lower = term.chars().any(|c| c.is_ascii_lowercase());
    let has_digit = term.chars().any(|c| c.is_ascii_digit());
    let bonus = usize::from(has_underscore) * 8
        + usize::from(has_upper && has_lower) * 8
        + usize::from(has_digit) * 6;
    bonus + term.chars().count()
}

pub(crate) fn extract_fts_terms(raw: &str) -> Vec<String> {
    let mut all_dedup = Vec::new();
    let mut filtered = Vec::new();
    let mut seen = HashSet::new();
    let mut buf = String::new();

    let mut push_term = |term: String| {
        let lower = term.to_lowercase();
        if !seen.insert(lower.clone()) {
            return;
        }
        let is_short_ascii = term.is_ascii() && term.len() < 2;
        if !is_short_ascii && !is_fts_stopword(&lower) {
            filtered.push(term.clone());
        }
        all_dedup.push(term);
    };

    for ch in raw.chars() {
        if ch.is_alphanumeric() || ch == '_' {
            buf.push(ch);
        } else if !buf.is_empty() {
            push_term(std::mem::take(&mut buf));
        }
    }
    if !buf.is_empty() {
        push_term(buf);
    }

    let mut chosen = if filtered.is_empty() {
        all_dedup
    } else {
        filtered
    };
    if chosen.len() > MAX_FTS_TERMS {
        chosen.sort_by_key(|term| std::cmp::Reverse(fts_term_score(term)));
        chosen.truncate(MAX_FTS_TERMS);
    }
    chosen
}

pub(crate) fn build_fts_queries(raw: &str) -> Option<(Option<String>, String)> {
    let terms = extract_fts_terms(raw);
    if terms.is_empty() {
        return None;
    }
    let or_query = terms
        .iter()
        .map(|t| format!("\"{t}\""))
        .collect::<Vec<_>>()
        .join(" OR ");
    let and_query = if terms.len() >= 2 {
        let mut ranked = terms;
        ranked.sort_by_key(|term| std::cmp::Reverse(fts_term_score(term)));
        ranked.truncate(MAX_FTS_AND_TERMS);
        Some(
            ranked
                .iter()
                .map(|t| format!("\"{t}\""))
                .collect::<Vec<_>>()
                .join(" AND "),
        )
    } else {
        None
    };
    Some((and_query, or_query))
}

#[cfg(test)]
pub(crate) fn build_fts_query(raw: &str) -> Option<String> {
    build_fts_queries(raw).map(|(_, or_q)| or_q)
}

fn encode_embedding(vec: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vec.len() * 2);
    for &v in vec {
        out.extend_from_slice(&f16::from_f32(v).to_le_bytes());
    }
    out
}

fn decode_embedding(bytes: &[u8], expected_dim: usize) -> Vec<f32> {
    if expected_dim > 0 {
        if bytes.len() == expected_dim * 2 {
            return bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|chunk| f16::from_le_bytes(*chunk).to_f32())
                .collect();
        }
        if bytes.len() == expected_dim * 4 {
            return bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|chunk| f32::from_le_bytes(*chunk))
                .collect();
        }
        return Vec::new();
    }

    if bytes.len().is_multiple_of(2) {
        bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|chunk| f16::from_le_bytes(*chunk).to_f32())
            .collect()
    } else {
        Vec::new()
    }
}

#[cfg(target_os = "macos")]
#[link(name = "Accelerate", kind = "framework")]
extern "C" {
    fn cblas_sgemv(
        order: i32,
        trans: i32,
        m: i32,
        n: i32,
        alpha: f32,
        a: *const f32,
        lda: i32,
        x: *const f32,
        inc_x: i32,
        beta: f32,
        y: *mut f32,
        inc_y: i32,
    );
}

#[cfg(target_os = "macos")]
const CBLAS_ROW_MAJOR: i32 = 101;
#[cfg(target_os = "macos")]
const CBLAS_NO_TRANS: i32 = 111;

/// Compute row-wise dot products `out_scores[r] = dot(vectors[r*dim..(r+1)*dim], query_norm)`.
/// Uses Apple Accelerate `cblas_sgemv` (AMX/NEON) on macOS with scalar/auto-vectorized fallback elsewhere.
fn score_matrix_dot(vectors: &[f32], dim: usize, query_norm: &[f32], out_scores: &mut [f32]) {
    let rows = out_scores.len();
    if rows == 0 || dim == 0 || query_norm.len() != dim || vectors.len() != rows * dim {
        out_scores.fill(0.0);
        return;
    }

    #[cfg(target_os = "macos")]
    {
        if let Ok(n) = i32::try_from(dim) {
            let max_chunk_rows = i32::MAX as usize;
            let mut row_off = 0usize;
            while row_off < rows {
                let chunk_rows = (rows - row_off).min(max_chunk_rows);
                let vec_off = row_off * dim;
                unsafe {
                    cblas_sgemv(
                        CBLAS_ROW_MAJOR,
                        CBLAS_NO_TRANS,
                        chunk_rows as i32,
                        n,
                        1.0,
                        vectors.as_ptr().add(vec_off),
                        n,
                        query_norm.as_ptr(),
                        1,
                        0.0,
                        out_scores.as_mut_ptr().add(row_off),
                        1,
                    );
                }
                row_off += chunk_rows;
            }
            return;
        }
    }

    for (r, slot) in out_scores.iter_mut().enumerate() {
        let off = r * dim;
        *slot = dot_product_unrolled(query_norm, &vectors[off..off + dim]);
    }
}

#[inline]
fn score_cmp_desc(a: &(i64, f32), b: &(i64, f32)) -> std::cmp::Ordering {
    b.1.partial_cmp(&a.1)
        .unwrap_or(std::cmp::Ordering::Equal)
        .then_with(|| a.0.cmp(&b.0))
}

/// Select the top `k` `(chunk_id, score)` entries without allocating an `O(N)` tuple vector.
/// Maintains descending `score` with ascending `chunk_id` tie-breaking.
fn select_top_k_scores(ids: &[i64], scores: &[f32], k: usize) -> Vec<(i64, f32)> {
    let n = ids.len().min(scores.len());
    if k == 0 || n == 0 {
        return Vec::new();
    }
    let cap = k.min(n);
    let mut top: Vec<(i64, f32)> = Vec::with_capacity(cap);
    let mut worst_idx = 0usize;

    for i in 0..n {
        let cand = (ids[i], scores[i]);
        if top.len() < cap {
            top.push(cand);
            if top.len() == cap {
                worst_idx = 0;
                for (j, item) in top.iter().enumerate().skip(1) {
                    if score_cmp_desc(item, &top[worst_idx]) == std::cmp::Ordering::Greater {
                        worst_idx = j;
                    }
                }
            }
        } else if score_cmp_desc(&cand, &top[worst_idx]) == std::cmp::Ordering::Less {
            top[worst_idx] = cand;
            worst_idx = 0;
            for (j, item) in top.iter().enumerate().skip(1) {
                if score_cmp_desc(item, &top[worst_idx]) == std::cmp::Ordering::Greater {
                    worst_idx = j;
                }
            }
        }
    }

    top.sort_by(score_cmp_desc);
    top
}

/// 8-way unrolled dot product structured with independent accumulators so LLVM
/// auto-vectorizes cleanly to ARM64 NEON `fmla.4s` under `-O3`.
#[inline]
fn dot_product_unrolled(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() {
        return 0.0;
    }

    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let mut s4 = 0.0f32;
    let mut s5 = 0.0f32;
    let mut s6 = 0.0f32;
    let mut s7 = 0.0f32;

    let (a_chunks, a_rem) = a.as_chunks::<8>();
    let (b_chunks, b_rem) = b.as_chunks::<8>();

    for (ac, bc) in a_chunks.iter().zip(b_chunks.iter()) {
        s0 += ac[0] * bc[0];
        s1 += ac[1] * bc[1];
        s2 += ac[2] * bc[2];
        s3 += ac[3] * bc[3];
        s4 += ac[4] * bc[4];
        s5 += ac[5] * bc[5];
        s6 += ac[6] * bc[6];
        s7 += ac[7] * bc[7];
    }

    let mut tail = 0.0f32;
    for (&x, &y) in a_rem.iter().zip(b_rem.iter()) {
        tail += x * y;
    }

    ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7)) + tail
}

fn normalize_query_vector(query_vec: &[f32]) -> Vec<f32> {
    let mut q = query_vec.to_vec();
    l2_normalize(&mut q);
    q
}

fn read_index_generation(conn: &Connection) -> u64 {
    get_meta(conn, META_INDEX_GENERATION)
        .ok()
        .flatten()
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(0)
}

fn bump_index_generation_tx(tx: &rusqlite::Transaction<'_>) -> Result<u64> {
    let next = read_index_generation(tx).wrapping_add(1);
    set_meta(tx, META_INDEX_GENERATION, &next.to_string())?;
    Ok(next)
}

fn streaming_exact_top_k(
    conn: &Connection,
    query_norm: &[f32],
    top_k: usize,
) -> Result<Vec<(i64, f32)>> {
    if query_norm.is_empty() || top_k == 0 {
        return Ok(Vec::new());
    }
    const BATCH_ROWS: usize = 4096;
    let stored_dim = get_meta(conn, META_EMBEDDING_DIM)?
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(query_norm.len());
    let mut stmt = conn.prepare_cached("SELECT id, embedding FROM chunks ORDER BY id ASC")?;
    let mut rows = stmt.query([])?;

    let mut batch_ids: Vec<i64> = Vec::with_capacity(BATCH_ROWS);
    let mut batch_vecs: Vec<f32> = Vec::with_capacity(BATCH_ROWS * stored_dim.max(1));
    let mut scratch: Vec<f32> = Vec::with_capacity(BATCH_ROWS);
    let mut best: Vec<(i64, f32)> = Vec::with_capacity(top_k * 2);

    while let Some(row) = rows.next()? {
        let id: i64 = row.get(0)?;
        let blob: Vec<u8> = row.get(1)?;
        let mut emb = decode_embedding(&blob, stored_dim);
        if emb.len() != query_norm.len() {
            continue;
        }
        l2_normalize(&mut emb);
        batch_ids.push(id);
        batch_vecs.extend_from_slice(&emb);
        if batch_ids.len() >= BATCH_ROWS {
            scratch.resize(batch_ids.len(), 0.0);
            score_matrix_dot(&batch_vecs, query_norm.len(), query_norm, &mut scratch);
            best.extend(select_top_k_scores(&batch_ids, &scratch, top_k));
            best.sort_by(|a, b| {
                b.1.partial_cmp(&a.1)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| a.0.cmp(&b.0))
            });
            best.truncate(top_k);
            batch_ids.clear();
            batch_vecs.clear();
        }
    }
    if !batch_ids.is_empty() {
        scratch.resize(batch_ids.len(), 0.0);
        score_matrix_dot(&batch_vecs, query_norm.len(), query_norm, &mut scratch);
        best.extend(select_top_k_scores(&batch_ids, &scratch, top_k));
        best.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
        best.truncate(top_k);
    }
    Ok(best)
}

fn build_ivf_from_conn(
    conn: &Connection,
    ivf_path: &Path,
    num_lists_override: Option<usize>,
    db_generation: u64,
) -> Result<crate::ivf::IvfBuildStats> {
    let stored_dim = get_meta(conn, META_EMBEDDING_DIM)?
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(0);
    let est_rows = conn
        .query_row("SELECT COUNT(*) FROM chunks", [], |row| {
            row.get::<_, i64>(0)
        })
        .unwrap_or(0)
        .max(0) as usize;
    ensure!(
        est_rows > 0,
        "cannot build IVF index from empty index store"
    );

    let mut stmt = conn.prepare_cached("SELECT id, embedding FROM chunks ORDER BY id ASC")?;
    let rows = stmt.query_map([], |row| {
        Ok((row.get::<_, i64>(0)?, row.get::<_, Vec<u8>>(1)?))
    })?;

    let mut dim = stored_dim;
    let mut ids = Vec::with_capacity(est_rows);
    let mut vecs_f16 = Vec::with_capacity(est_rows.saturating_mul(stored_dim));
    let mut row_f16 = Vec::new();
    for row in rows {
        let (id, blob) = row?;
        let mut emb = decode_embedding(&blob, stored_dim);
        if emb.is_empty() {
            continue;
        }
        if dim == 0 {
            dim = emb.len();
        } else if emb.len() != dim {
            continue;
        }
        l2_normalize(&mut emb);
        row_f16.resize(dim, 0);
        crate::ivf::convert_f32_to_f16(&emb, &mut row_f16);
        ids.push(id);
        vecs_f16.extend_from_slice(&row_f16);
    }

    let mut cfg = crate::ivf::IvfBuildConfig::auto_for_count(ids.len());
    cfg.db_generation = db_generation;
    if let Some(k) = num_lists_override {
        cfg.num_lists = k.clamp(1, ids.len().max(1));
    }
    crate::ivf::MmapIvfIndex::build_from_f16(ivf_path, dim, &ids, &vecs_f16, cfg)
}

fn load_vector_cache(conn: &Connection) -> Result<CachedVectors> {
    let stored_dim = get_meta(conn, META_EMBEDDING_DIM)?
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(0);
    let est_rows = conn
        .query_row("SELECT COUNT(*) FROM chunks", [], |row| {
            row.get::<_, i64>(0)
        })
        .unwrap_or(0)
        .max(0) as usize;

    let mut stmt = conn.prepare_cached("SELECT id, embedding FROM chunks ORDER BY id ASC")?;
    let rows = stmt.query_map([], |row| {
        Ok((row.get::<_, i64>(0)?, row.get::<_, Vec<u8>>(1)?))
    })?;

    let mut dim = stored_dim;
    let mut ids = Vec::with_capacity(est_rows);
    let mut vectors = Vec::with_capacity(est_rows.saturating_mul(stored_dim));
    for row in rows {
        let (id, blob) = row?;
        let mut emb = decode_embedding(&blob, stored_dim);
        if emb.is_empty() {
            continue;
        }
        if dim == 0 {
            dim = emb.len();
        } else if emb.len() != dim {
            warn!(
                chunk_id = id,
                chunk_dim = emb.len(),
                expected_dim = dim,
                "skipping chunk with mismatched embedding dimension in vector cache"
            );
            continue;
        }
        l2_normalize(&mut emb);
        ids.push(id);
        vectors.extend_from_slice(&emb);
    }

    Ok(CachedVectors {
        dim,
        ids,
        vectors,
        scores_scratch: Vec::new(),
        deleted: HashSet::new(),
        delta_ids: Vec::new(),
        delta_vectors: Vec::new(),
        delta_scores_scratch: Vec::new(),
    })
}

fn upsert_file_chunks_tx(
    tx: &rusqlite::Transaction<'_>,
    rel_path: &str,
    file_hash: &str,
    mtime: i64,
    chunks: &[CodeChunk],
    embeddings: &[Vec<f32>],
    dim_meta: Option<usize>,
) -> Result<(Vec<i64>, Vec<i64>)> {
    let mut deleted_ids = Vec::new();
    {
        let mut sel = tx.prepare_cached("SELECT id FROM chunks WHERE file_path = ?1")?;
        let rows = sel.query_map(params![rel_path], |r| r.get::<_, i64>(0))?;
        for r in rows {
            deleted_ids.push(r?);
        }
    }

    // Keep standalone FTS5 synchronized with `chunks` by rowid.
    tx.execute(
        "DELETE FROM chunks_fts WHERE rowid IN (SELECT id FROM chunks WHERE file_path = ?1)",
        params![rel_path],
    )?;
    tx.execute("DELETE FROM chunks WHERE file_path = ?1", params![rel_path])?;

    let mut inserted_ids = Vec::with_capacity(chunks.len());
    {
        let mut insert_chunk = tx.prepare_cached(
            "INSERT INTO chunks (file_path, start_line, end_line, language, content, content_hash, embedding)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
        )?;
        let mut insert_fts = tx.prepare_cached(
            "INSERT INTO chunks_fts (rowid, content, file_path, language)
             VALUES (?1, ?2, ?3, ?4)",
        )?;

        for (chunk, emb) in chunks.iter().zip(embeddings.iter()) {
            let blob = encode_embedding(emb);
            insert_chunk.execute(params![
                rel_path,
                chunk.start_line as i64,
                chunk.end_line as i64,
                chunk.language,
                chunk.content,
                chunk.content_hash,
                blob,
            ])?;
            let row_id = tx.last_insert_rowid();
            inserted_ids.push(row_id);
            insert_fts.execute(params![row_id, chunk.content, rel_path, chunk.language,])?;
        }
    }

    tx.execute(
        "INSERT INTO files (path, blake3, mtime)
         VALUES (?1, ?2, ?3)
         ON CONFLICT(path) DO UPDATE SET blake3 = excluded.blake3, mtime = excluded.mtime",
        params![rel_path, file_hash, mtime],
    )?;

    if let Some(d) = dim_meta {
        set_meta(tx, META_EMBEDDING_DIM, &d.to_string())?;
    }

    Ok((deleted_ids, inserted_ids))
}

fn get_meta(conn: &Connection, key: &str) -> Result<Option<String>> {
    conn.query_row(
        "SELECT value FROM meta WHERE key = ?1",
        params![key],
        |row| row.get(0),
    )
    .optional()
    .map_err(Into::into)
}

fn set_meta(conn: &Connection, key: &str, value: &str) -> Result<()> {
    conn.execute(
        "INSERT INTO meta (key, value) VALUES (?1, ?2)
         ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        params![key, value],
    )?;
    Ok(())
}

fn query_totals(conn: &Connection) -> Result<(usize, usize, usize)> {
    let total_files: i64 = conn.query_row("SELECT COUNT(*) FROM files", [], |r| r.get(0))?;
    let total_chunks: i64 = conn.query_row("SELECT COUNT(*) FROM chunks", [], |r| r.get(0))?;
    let embedding_dim = get_meta(conn, META_EMBEDDING_DIM)?
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(0);
    Ok((total_files as usize, total_chunks as usize, embedding_dim))
}

fn load_file_hashes(conn: &Connection) -> Result<HashMap<String, String>> {
    let mut stmt = conn.prepare("SELECT path, blake3 FROM files")?;
    let rows = stmt.query_map([], |row| {
        Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
    })?;
    let mut map = HashMap::new();
    for row in rows {
        let (path, hash) = row?;
        map.insert(path, hash);
    }
    Ok(map)
}

fn get_file_hash(conn: &Connection, rel_path: &str) -> Result<Option<String>> {
    conn.query_row(
        "SELECT blake3 FROM files WHERE path = ?1",
        params![rel_path],
        |row| row.get(0),
    )
    .optional()
    .map_err(Into::into)
}

fn delete_file_tx(tx: &rusqlite::Transaction<'_>, rel_path: &str) -> Result<(bool, Vec<i64>)> {
    let mut deleted_ids = Vec::new();
    {
        let mut sel = tx.prepare_cached("SELECT id FROM chunks WHERE file_path = ?1")?;
        let rows = sel.query_map(params![rel_path], |r| r.get::<_, i64>(0))?;
        for r in rows {
            deleted_ids.push(r?);
        }
    }
    tx.execute(
        "DELETE FROM chunks_fts WHERE rowid IN (SELECT id FROM chunks WHERE file_path = ?1)",
        params![rel_path],
    )?;
    tx.execute("DELETE FROM chunks WHERE file_path = ?1", params![rel_path])?;
    let deleted = tx.execute("DELETE FROM files WHERE path = ?1", params![rel_path])?;
    Ok((deleted > 0, deleted_ids))
}

fn to_rel_key(root: &Path, abs_path: &Path) -> String {
    abs_path
        .strip_prefix(root)
        .unwrap_or(abs_path)
        .to_string_lossy()
        .replace('\\', "/")
}

fn strip_rel_path(canonical_root: &Path, raw_root: &Path, file_path: &Path) -> Option<String> {
    let candidate = if file_path.exists() {
        fs::canonicalize(file_path).unwrap_or_else(|_| file_path.to_path_buf())
    } else if file_path.is_absolute() {
        file_path.to_path_buf()
    } else {
        raw_root.join(file_path)
    };

    candidate
        .strip_prefix(canonical_root)
        .or_else(|_| candidate.strip_prefix(raw_root))
        .or_else(|_| file_path.strip_prefix(canonical_root))
        .or_else(|_| file_path.strip_prefix(raw_root))
        .ok()
        .map(|p| p.to_string_lossy().replace('\\', "/"))
}

fn file_mtime_secs(path: &Path) -> i64 {
    fs::metadata(path)
        .and_then(|m| m.modified())
        .ok()
        .and_then(|t: SystemTime| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_temp_db(label: &str) -> (PathBuf, PathBuf) {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "ane-index-store-{label}-{}-{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).unwrap();
        let db = dir.join("index.db");
        (dir, db)
    }

    fn make_chunk(path: &str, start: usize, end: usize, lang: &str, content: &str) -> CodeChunk {
        CodeChunk {
            file_path: path.to_string(),
            start_line: start,
            end_line: end,
            language: lang.to_string(),
            content: content.to_string(),
            content_hash: blake3::hash(content.as_bytes()).to_hex().to_string(),
        }
    }

    #[test]
    fn fts_query_sanitization_handles_special_chars_and_operators() {
        assert_eq!(build_fts_query(""), None);
        assert_eq!(build_fts_query("   *** ():^\"   "), None);
        // Stopwords `AND`/`NOT` are filtered when meaningful identifiers exist.
        assert_eq!(
            build_fts_query("cosine_similarity AND NOT foo*(bar)"),
            Some("\"cosine_similarity\" OR \"foo\" OR \"bar\"".to_string())
        );
        assert_eq!(
            build_fts_query("store.rs store.rs"),
            Some("\"store\" OR \"rs\"".to_string())
        );
        // Falls back to unfiltered tokens if all tokens are short ASCII.
        assert_eq!(
            build_fts_query("a::b::c"),
            Some("\"a\" OR \"b\" OR \"c\"".to_string())
        );
    }

    #[test]
    fn fts_query_filters_stopwords_caps_terms_and_builds_and_first() {
        let (and_q, or_q) = build_fts_queries(
            "how does the MLComputePlan batcher handle self cancellation timeout retry budget extra1 extra2",
        )
        .unwrap();
        assert!(!or_q.contains("\"how\""));
        assert!(!or_q.contains("\"does\""));
        assert!(!or_q.contains("\"the\""));
        assert!(!or_q.contains("\"self\""));
        assert!(or_q.contains("\"MLComputePlan\""));
        assert!(or_q.split(" OR ").count() <= MAX_FTS_TERMS);
        let aq = and_q.expect("expected AND query for multi-term input");
        assert!(aq.contains("\"MLComputePlan\""));
        assert!(aq.split(" AND ").count() <= MAX_FTS_AND_TERMS);

        // Single-char CJK tokens must NOT be dropped.
        assert_eq!(build_fts_query("中"), Some("\"中\"".to_string()));
        assert_eq!(
            build_fts_query("pub fn"),
            Some("\"pub\" OR \"fn\"".to_string())
        );
    }

    #[test]
    fn vector_cache_updates_incrementally_without_full_reload() {
        let (dir, db) = make_temp_db("vec-delta");
        let store = IndexStore::open(&db).unwrap();
        let c1 = make_chunk("a.rs", 1, 1, "rust", "alpha target");
        let c2 = make_chunk("b.rs", 1, 1, "rust", "beta other");
        store
            .upsert_file_chunks("a.rs", "h1", 1, &[c1], &[vec![1.0, 0.0, 0.0]])
            .unwrap();
        store
            .upsert_file_chunks("b.rs", "h2", 1, &[c2], &[vec![0.0, 1.0, 0.0]])
            .unwrap();

        let opts = SearchOptions {
            top_k: 3,
            use_rerank: false,
        };
        let h0 = store
            .search_with_vector("alpha", &[1.0, 0.0, 0.0], &opts)
            .unwrap();
        assert_eq!(h0[0].file_path, "a.rs");
        assert!(store.vector_cache.lock().unwrap().is_some());

        // Insert c.rs and remove a.rs: cache must stay hot (`Some`) without full reload.
        let c3 = make_chunk("c.rs", 1, 1, "rust", "gamma fresh");
        store
            .upsert_file_chunks("c.rs", "h3", 2, &[c3], &[vec![0.99, 0.1, 0.0]])
            .unwrap();
        store.remove_file("a.rs").unwrap();
        assert!(store.vector_cache.lock().unwrap().is_some());

        let h1 = store
            .search_with_vector("gamma", &[1.0, 0.0, 0.0], &opts)
            .unwrap();
        assert_eq!(h1[0].file_path, "c.rs");
        assert!(h1.iter().all(|h| h.file_path != "a.rs"));

        let _ = fs::remove_dir_all(&dir);
    }

    fn encode_embedding_f32(vec: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vec.len() * 4);
        for &v in vec {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn naive_dot_product(a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
    }

    #[test]
    fn f16_encode_decode_roundtrip_precision() {
        // Deterministic pseudo-random unit vector of dim 384.
        let dim = 384usize;
        let mut unit: Vec<f32> = (0..dim)
            .map(|i| (i as f32 * 0.731_9).sin() + (i as f32 * 1.193_7).cos() * 0.5)
            .collect();
        l2_normalize(&mut unit);

        let blob = encode_embedding(&unit);
        assert_eq!(
            blob.len(),
            dim * 2,
            "f16 blob must be exactly 2 bytes per dim"
        );

        let decoded = decode_embedding(&blob, dim);
        assert_eq!(decoded.len(), dim);

        let max_err = unit
            .iter()
            .zip(decoded.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err < 1e-3,
            "f16 roundtrip max abs error {max_err} exceeded 1e-3"
        );

        // When dim == 0, even-length blobs decode as f16.
        let decoded_auto = decode_embedding(&blob, 0);
        assert_eq!(decoded, decoded_auto);

        // Cosine similarity between original and decoded unit vector stays ~1.0.
        let cos = dot_product_unrolled(&unit, &decoded);
        assert!(
            cos > 0.9999,
            "expected near-identical cosine similarity, got {cos}"
        );

        // Odd-length blob with dim == 0 safely decodes to empty.
        assert!(decode_embedding(&[1, 2, 3], 0).is_empty());
        // Mismatched non-zero dim safely decodes to empty.
        assert!(decode_embedding(&blob, dim + 1).is_empty());
    }

    #[test]
    fn legacy_f32_blob_backward_compatibility() {
        let orig = vec![0.0f32, -1.5, std::f32::consts::PI, f32::MIN_POSITIVE, 42.0];
        let legacy_blob = encode_embedding_f32(&orig);
        assert_eq!(legacy_blob.len(), orig.len() * 4);
        assert_eq!(decode_embedding(&legacy_blob, orig.len()), orig);

        // End-to-end: DB containing a legacy f32 chunk AND a new f16 chunk must search cleanly.
        let (dir, db) = make_temp_db("legacy-f32");
        let store = IndexStore::open(&db).unwrap();

        let legacy_vec = vec![1.0f32, 0.0, 0.0];
        let f16_chunk = make_chunk("new.rs", 1, 2, "rust", "pub fn new_f16_entry() {}");
        store
            .upsert_file_chunks("new.rs", "h-new", 2, &[f16_chunk], &[vec![0.0, 1.0, 0.0]])
            .unwrap();

        // Insert a legacy v0.1 f32 BLOB directly into SQLite (dim = 3 -> 12 bytes).
        {
            let conn = store.lock_conn().unwrap();
            let blob = encode_embedding_f32(&legacy_vec);
            conn.execute(
                "INSERT INTO chunks (file_path, start_line, end_line, language, content, content_hash, embedding)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
                params![
                    "legacy.rs",
                    1i64,
                    2i64,
                    "rust",
                    "pub fn legacy_f32_entry() {}",
                    "hash-legacy",
                    blob,
                ],
            )
            .unwrap();
            let row_id = conn.last_insert_rowid();
            conn.execute(
                "INSERT INTO chunks_fts (rowid, content, file_path, language)
                 VALUES (?1, ?2, ?3, ?4)",
                params![row_id, "pub fn legacy_f32_entry() {}", "legacy.rs", "rust"],
            )
            .unwrap();
            conn.execute(
                "INSERT INTO files (path, blake3, mtime) VALUES (?1, ?2, ?3)",
                params!["legacy.rs", "h-legacy", 1i64],
            )
            .unwrap();
        }
        // Invalidate cache so both legacy f32 and new f16 rows are loaded together.
        store.invalidate_vector_cache();

        let hits = store
            .search_with_vector(
                "entry",
                &[1.0, 0.0, 0.0],
                &SearchOptions {
                    top_k: 2,
                    use_rerank: false,
                },
            )
            .unwrap();
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].file_path, "legacy.rs");
        assert!((hits[0].vector_score - 1.0).abs() < 1e-5);
        assert_eq!(hits[1].file_path, "new.rs");
        assert!(hits[1].vector_score.abs() < 1e-5);

        // Verify stored blob sizes on disk: legacy is 12 bytes, new is 6 bytes (f16).
        {
            let conn = store.lock_conn().unwrap();
            let legacy_len: i64 = conn
                .query_row(
                    "SELECT LENGTH(embedding) FROM chunks WHERE file_path = 'legacy.rs'",
                    [],
                    |r| r.get(0),
                )
                .unwrap();
            let new_len: i64 = conn
                .query_row(
                    "SELECT LENGTH(embedding) FROM chunks WHERE file_path = 'new.rs'",
                    [],
                    |r| r.get(0),
                )
                .unwrap();
            assert_eq!(legacy_len, 12);
            assert_eq!(new_len, 6);
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn dot_product_unrolled_matches_naive_across_lengths() {
        for &len in &[0usize, 1, 7, 8, 9, 384, 513] {
            let a: Vec<f32> = (0..len)
                .map(|i| ((i as f32 * 0.37) - 1.2).sin() * 1.5)
                .collect();
            let b: Vec<f32> = (0..len)
                .map(|i| ((i as f32 * 0.91) + 0.4).cos() * 2.0)
                .collect();
            let expected = naive_dot_product(&a, &b);
            let actual = dot_product_unrolled(&a, &b);
            let tol = 1e-4_f32.max(expected.abs() * 1e-5);
            assert!(
                (actual - expected).abs() <= tol,
                "len={len}: actual={actual}, expected={expected}, diff={}",
                (actual - expected).abs()
            );
        }

        // Mismatched lengths return 0.0 safely.
        assert_eq!(dot_product_unrolled(&[1.0, 2.0], &[1.0]), 0.0);
    }

    #[test]
    fn score_matrix_dot_matches_dot_product_unrolled() {
        for &(rows, dim) in &[(1usize, 7usize), (17, 16), (256, 384), (2048, 384)] {
            let mut vectors = Vec::with_capacity(rows * dim);
            for r in 0..rows {
                for c in 0..dim {
                    let v = (((r * 37 + c * 17) as f32) * 0.013).sin();
                    vectors.push(v);
                }
            }
            let query: Vec<f32> = (0..dim).map(|c| ((c as f32) * 0.19).cos()).collect();
            let mut got = vec![0.0f32; rows];
            score_matrix_dot(&vectors, dim, &query, &mut got);

            let mut max_diff = 0.0f32;
            for (r, &actual) in got.iter().enumerate() {
                let off = r * dim;
                let expected = dot_product_unrolled(&query, &vectors[off..off + dim]);
                max_diff = max_diff.max((actual - expected).abs());
            }
            assert!(
                max_diff < 1e-4,
                "rows={rows} dim={dim} max_diff={max_diff} >= 1e-4"
            );
        }
    }

    #[test]
    fn top_k_selection_matches_full_sort_with_tie_breaking() {
        let ids: Vec<i64> = vec![10, 20, 30, 40, 50, 60, 70, 80];
        let scores: Vec<f32> = vec![0.5, 0.9, 0.5, 0.9, 0.1, 0.7, 0.9, 0.5];
        let got = select_top_k_scores(&ids, &scores, 5);
        let mut expected: Vec<(i64, f32)> =
            ids.iter().copied().zip(scores.iter().copied()).collect();
        expected.sort_by(score_cmp_desc);
        expected.truncate(5);
        assert_eq!(got, expected);
    }

    #[test]
    fn vector_cache_populates_and_invalidates_on_mutations() {
        let (dir, db) = make_temp_db("vector-cache");
        let store = IndexStore::open(&db).unwrap();

        // Initially empty (not yet populated).
        assert!(store.vector_cache.lock().unwrap().is_none());

        let c1 = make_chunk("one.rs", 1, 1, "rust", "alpha signal");
        store
            .upsert_file_chunks("one.rs", "h1", 1, &[c1], &[vec![3.0, 4.0, 0.0]])
            .unwrap();
        assert!(store.vector_cache.lock().unwrap().is_none());

        // First search populates the cache with pre-normalized unit vectors.
        let hits = store
            .search_with_vector(
                "alpha",
                &[6.0, 8.0, 0.0],
                &SearchOptions {
                    top_k: 5,
                    use_rerank: false,
                },
            )
            .unwrap();
        assert_eq!(hits.len(), 1);
        assert!((hits[0].vector_score - 1.0).abs() < 1e-3);
        {
            let guard = store.vector_cache.lock().unwrap();
            let cache = guard
                .as_ref()
                .expect("cache must be populated after search");
            assert_eq!(cache.dim, 3);
            assert_eq!(cache.ids.len(), 1);
            assert_eq!(cache.vectors.len(), 3);
            let norm: f32 = cache.vectors[..3].iter().map(|x| x * x).sum::<f32>().sqrt();
            assert!(
                (norm - 1.0).abs() < 1e-5,
                "cached vector must be unit-normalized"
            );
        }

        // Upsert new file -> cache updated incrementally (stays `Some`, delta holds 1 new row).
        let c2 = make_chunk("two.rs", 1, 1, "rust", "beta signal");
        store
            .upsert_file_chunks("two.rs", "h2", 2, &[c2], &[vec![0.0, 0.0, 5.0]])
            .unwrap();
        {
            let guard = store.vector_cache.lock().unwrap();
            let cache = guard
                .as_ref()
                .expect("cache must stay hot on incremental upsert");
            assert_eq!(cache.ids.len(), 1);
            assert_eq!(cache.delta_ids.len(), 1);
        }

        // Search merges base matrix + delta and ranks two.rs #1.
        let hits = store
            .search_with_vector(
                "",
                &[0.0, 0.0, 1.0],
                &SearchOptions {
                    top_k: 2,
                    use_rerank: false,
                },
            )
            .unwrap();
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].file_path, "two.rs");
        assert!((hits[0].vector_score - 1.0).abs() < 1e-3);

        // Update existing file vector -> cache stays hot, old id tombstoned, fresh score returned.
        let c1_updated = make_chunk("one.rs", 1, 1, "rust", "alpha updated");
        store
            .upsert_file_chunks("one.rs", "h1-v2", 3, &[c1_updated], &[vec![0.0, 1.0, 0.0]])
            .unwrap();
        assert!(store.vector_cache.lock().unwrap().is_some());

        let hits = store
            .search_with_vector(
                "",
                &[0.0, 1.0, 0.0],
                &SearchOptions {
                    top_k: 2,
                    use_rerank: false,
                },
            )
            .unwrap();
        assert_eq!(hits[0].file_path, "one.rs");
        assert!((hits[0].vector_score - 1.0).abs() < 1e-3);

        // Remove non-existent file does not panic; removing existing file tombstones cache entry.
        assert!(!store.remove_file("missing.rs").unwrap());
        assert!(store.vector_cache.lock().unwrap().is_some());

        assert!(store.remove_file("one.rs").unwrap());
        assert!(store.vector_cache.lock().unwrap().is_some());

        let hits = store
            .search_with_vector(
                "",
                &[0.0, 1.0, 0.0],
                &SearchOptions {
                    top_k: 5,
                    use_rerank: false,
                },
            )
            .unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].file_path, "two.rs");
        assert_eq!(
            store
                .vector_cache
                .lock()
                .unwrap()
                .as_ref()
                .unwrap()
                .ids
                .len(),
            1
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn ivf_index_build_search_and_background_rebuild_work() {
        let (dir, db) = make_temp_db("ivf-store");
        let store = IndexStore::open(&db).unwrap();
        let ivf_path = ivf_path_for_db(&db);

        for i in 0..24 {
            let rel = format!("f{i}.rs");
            let c = make_chunk(&rel, 1, 1, "rust", &format!("symbol_{i} token"));
            let mut v = vec![0.0f32; 8];
            v[i % 8] = 1.0;
            v[(i + 1) % 8] = 0.05 * (i as f32);
            store
                .upsert_file_chunks(&rel, &format!("h{i}"), i as i64, &[c], &[v])
                .unwrap();
        }

        let gen_before = store.index_generation().unwrap();
        assert_eq!(gen_before, 24);
        let stats = store.build_ivf_index(Some(4)).unwrap();
        assert_eq!(stats.num_vectors, 24);
        assert!(ivf_path.is_file());
        assert_eq!(
            crate::ivf::MmapIvfIndex::open(&ivf_path)
                .unwrap()
                .db_generation(),
            gen_before
        );

        let hits = store
            .search_with_vector(
                "symbol_3",
                &[0.0, 0.0, 0.0, 1.0, 0.15, 0.0, 0.0, 0.0],
                &SearchOptions {
                    top_k: 3,
                    use_rerank: false,
                },
            )
            .unwrap();
        assert!(!hits.is_empty());
        assert_eq!(hits[0].file_path, "f3.rs");

        // Deleting a file MUST NOT delete `.ivf` or drop the active mmap handle,
        // and search must skip the deleted chunk (no ghost results) while bumping generation.
        assert!(store.remove_file("f3.rs").unwrap());
        assert!(ivf_path.is_file());
        assert!(store.ivf_index.lock().unwrap().is_some());
        let gen_after = store.index_generation().unwrap();
        assert_eq!(gen_after, gen_before + 1);

        let hits_after = store
            .search_with_vector(
                "symbol_3",
                &[0.0, 0.0, 0.0, 1.0, 0.15, 0.0, 0.0, 0.0],
                &SearchOptions {
                    top_k: 5,
                    use_rerank: false,
                },
            )
            .unwrap();
        assert!(
            hits_after.iter().all(|h| h.file_path != "f3.rs"),
            "deleted chunk must never reappear from stale IVF snapshot"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn ivf_stale_generation_after_crash_skips_deleted_rows_and_triggers_rebuild() {
        let (dir, db) = make_temp_db("ivf-stale-gen");
        let ivf_path = ivf_path_for_db(&db);

        {
            let store = IndexStore::open(&db).unwrap();
            for i in 0..24 {
                let rel = format!("s{i}.rs");
                let c = make_chunk(&rel, 1, 1, "rust", &format!("item_{i} alpha"));
                let mut v = vec![0.0f32; 8];
                v[i % 8] = 1.0;
                store
                    .upsert_file_chunks(&rel, &format!("hs{i}"), i as i64, &[c], &[v])
                    .unwrap();
            }
            store.build_ivf_index(Some(4)).unwrap();
            // Simulate crash: delete row from SQLite AFTER IVF build without replacing `.ivf`.
            store.remove_file("s0.rs").unwrap();
        }

        // Reopen store fresh: stale `.ivf` has older generation than SQLite.
        std::env::set_var("ANE_SIDECAR_IVF_THRESHOLD", "10");
        let reopened = IndexStore::open(&db).unwrap();
        let hits = reopened
            .search_with_vector(
                "item_0",
                &[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                &SearchOptions {
                    top_k: 5,
                    use_rerank: false,
                },
            )
            .unwrap();
        assert!(hits.iter().all(|h| h.file_path != "s0.rs"));

        // Wait briefly for the background rebuild to finish and verify header generation matches.
        let expected_gen = reopened.index_generation().unwrap();
        let deadline = Instant::now() + std::time::Duration::from_secs(5);
        while Instant::now() < deadline {
            if !reopened.is_ivf_rebuilding() {
                if let Ok(idx) = crate::ivf::MmapIvfIndex::open(&ivf_path) {
                    if idx.db_generation() == expected_gen {
                        break;
                    }
                }
            }
            thread::sleep(std::time::Duration::from_millis(20));
        }
        std::env::remove_var("ANE_SIDECAR_IVF_THRESHOLD");

        let rebuilt = crate::ivf::MmapIvfIndex::open(&ivf_path).unwrap();
        assert_eq!(rebuilt.db_generation(), expected_gen);
        assert_eq!(rebuilt.num_vectors(), 23);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn default_db_path_uses_ane_sidecar_subdir() {
        let (dir, _) = make_temp_db("default-path");
        let db_path = default_db_path_for_workspace(&dir);
        let canon = fs::canonicalize(&dir).unwrap();
        assert_eq!(db_path, canon.join(".ane-sidecar").join("index.db"));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn upsert_update_and_delete_keep_chunks_and_fts_in_sync() {
        let (dir, db) = make_temp_db("upsert-sync");
        let store = IndexStore::open(&db).unwrap();

        let c1 = make_chunk(
            "src/auth.rs",
            1,
            5,
            "rust",
            "pub fn verify_jwt_signature(token: &str) -> bool { true }",
        );
        let c2 = make_chunk(
            "src/math.rs",
            1,
            4,
            "rust",
            "pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 { 0.0 }",
        );

        store
            .upsert_file_chunks("src/auth.rs", "hash1", 100, &[c1], &[vec![1.0, 0.0, 0.0]])
            .unwrap();
        store
            .upsert_file_chunks("src/math.rs", "hash2", 101, &[c2], &[vec![0.0, 1.0, 0.0]])
            .unwrap();

        let st = store.stats().unwrap();
        assert_eq!(st.total_files, 2);
        assert_eq!(st.total_chunks, 2);
        assert_eq!(st.embedding_dim, 3);

        // Update auth.rs with completely new text; old token must disappear from FTS.
        let c1_new = make_chunk(
            "src/auth.rs",
            1,
            5,
            "rust",
            "pub fn validate_session_cookie(cookie: &str) -> bool { true }",
        );
        store
            .upsert_file_chunks(
                "src/auth.rs",
                "hash1-v2",
                102,
                &[c1_new],
                &[vec![0.0, 0.0, 1.0]],
            )
            .unwrap();

        let st = store.stats().unwrap();
        assert_eq!(st.total_files, 2);
        assert_eq!(st.total_chunks, 2);
        {
            let conn = store.lock_conn().unwrap();
            let fts_count: i64 = conn
                .query_row("SELECT COUNT(*) FROM chunks_fts", [], |r| r.get(0))
                .unwrap();
            assert_eq!(fts_count, 2);
        }

        let old_hits = store
            .search_with_vector(
                "verify_jwt_signature",
                &[0.0, 0.0, 0.0],
                &SearchOptions {
                    top_k: 5,
                    use_rerank: false,
                },
            )
            .unwrap();
        assert!(
            old_hits.iter().all(|h| h.bm25_score.is_none()),
            "stale FTS row should have been removed: {old_hits:?}"
        );
        assert!(
            old_hits
                .iter()
                .all(|h| !h.snippet.contains("verify_jwt_signature")),
            "stale chunk content should have been replaced"
        );

        let new_hits = store
            .search_with_vector(
                "validate_session_cookie",
                &[0.0, 0.0, 1.0],
                &SearchOptions {
                    top_k: 5,
                    use_rerank: false,
                },
            )
            .unwrap();
        assert!(!new_hits.is_empty());
        assert_eq!(new_hits[0].file_path, "src/auth.rs");
        assert!(new_hits[0].bm25_score.is_some());

        // Delete auth.rs and verify both tables and FTS are clean.
        assert!(store.remove_file("src/auth.rs").unwrap());
        assert!(!store.remove_file("src/auth.rs").unwrap());
        let st = store.stats().unwrap();
        assert_eq!(st.total_files, 1);
        assert_eq!(st.total_chunks, 1);
        {
            let conn = store.lock_conn().unwrap();
            let fts_count: i64 = conn
                .query_row("SELECT COUNT(*) FROM chunks_fts", [], |r| r.get(0))
                .unwrap();
            assert_eq!(fts_count, 1);
        }

        let removed_hits = store
            .search_with_vector(
                "validate_session_cookie",
                &[0.0, 0.0, 0.0],
                &SearchOptions::default(),
            )
            .unwrap();
        assert!(removed_hits.iter().all(|h| h.bm25_score.is_none()));
        assert!(removed_hits.iter().all(|h| h.file_path != "src/auth.rs"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn hybrid_rrf_combines_vector_and_bm25_rankings() {
        let (dir, db) = make_temp_db("hybrid-rrf");
        let store = IndexStore::open(&db).unwrap();

        // Doc A: strong vector match only (no keyword match).
        let doc_a = make_chunk("a.rs", 1, 2, "rust", "unrelated semantic neighbor content");
        // Doc B: strong vector match AND strong keyword match -> should win RRF!
        let doc_b = make_chunk(
            "b.rs",
            1,
            2,
            "rust",
            "hybrid retrieval with reciprocal rank fusion",
        );
        // Doc C: keyword match only (orthogonal vector).
        let doc_c = make_chunk(
            "c.rs",
            1,
            2,
            "rust",
            "reciprocal rank fusion notes with examples",
        );

        store
            .upsert_file_chunks("a.rs", "ha", 1, &[doc_a], &[vec![1.0, 0.0, 0.0]])
            .unwrap();
        store
            .upsert_file_chunks("b.rs", "hb", 1, &[doc_b], &[vec![0.95, 0.31, 0.0]])
            .unwrap();
        store
            .upsert_file_chunks("c.rs", "hc", 1, &[doc_c], &[vec![0.0, 0.0, 1.0]])
            .unwrap();

        let hits = store
            .search_with_vector(
                "reciprocal rank fusion? (test)*",
                &[1.0, 0.0, 0.0],
                &SearchOptions {
                    top_k: 3,
                    use_rerank: false,
                },
            )
            .unwrap();

        assert_eq!(hits.len(), 3);
        assert_eq!(
            hits[0].file_path, "b.rs",
            "both-signal doc should rank #1 under RRF"
        );
        assert!(hits[0].bm25_score.is_some());
        assert!(hits[0].vector_score > 0.9);
        assert!(hits[0].rrf_score > hits[1].rrf_score);
        assert!(
            (hits[0].score - 1.0).abs() < 1e-6,
            "top non-rerank hit should have normalized score 1.0, got {}",
            hits[0].score
        );
        assert!(
            hits[1].score > 0.0 && hits[1].score < 1.0,
            "expected normalized score in (0, 1), got {}",
            hits[1].score
        );
        assert!(hits[0].rerank_score.is_none());

        // Doc a has no BM25 score; doc c has a BM25 score.
        let hit_a = hits.iter().find(|h| h.file_path == "a.rs").unwrap();
        let hit_c = hits.iter().find(|h| h.file_path == "c.rs").unwrap();
        assert!(hit_a.bm25_score.is_none());
        assert!(hit_c.bm25_score.is_some());

        // Top-k truncation works.
        let top1 = store
            .search_with_vector(
                "reciprocal rank fusion",
                &[1.0, 0.0, 0.0],
                &SearchOptions {
                    top_k: 1,
                    use_rerank: false,
                },
            )
            .unwrap();
        assert_eq!(top1.len(), 1);
        assert_eq!(top1[0].file_path, "b.rs");

        // Natural language query with FTS syntax noise never errors.
        let messy = store
            .search_with_vector(
                "how does \"fusion\" work^2 AND (NOT foo*) :bar?",
                &[1.0, 0.0, 0.0],
                &SearchOptions {
                    top_k: 5,
                    use_rerank: false,
                },
            )
            .unwrap();
        assert!(!messy.is_empty());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn upsert_rejects_mismatched_counts_and_dims() {
        let (dir, db) = make_temp_db("validate");
        let store = IndexStore::open(&db).unwrap();
        let c = make_chunk("x.rs", 1, 1, "rust", "fn x() {}");

        assert!(store
            .upsert_file_chunks("x.rs", "h", 1, std::slice::from_ref(&c), &[])
            .is_err());
        assert!(store
            .upsert_file_chunks("x.rs", "h", 1, std::slice::from_ref(&c), &[vec![]])
            .is_err());
        assert!(store
            .upsert_file_chunks(
                "x.rs",
                "h",
                1,
                &[c.clone(), c],
                &[vec![1.0, 2.0], vec![1.0, 2.0, 3.0]]
            )
            .is_err());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn index_store_is_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<IndexStore>();
    }

    fn make_hit(file_path: &str, rrf_score: f32, vector_score: f32) -> SearchHit {
        SearchHit {
            file_path: file_path.to_string(),
            start_line: 1,
            end_line: 10,
            language: "rust".to_string(),
            snippet: format!("snippet for {file_path}"),
            vector_score,
            bm25_score: None,
            rrf_score,
            rerank_score: None,
            score: rrf_score,
        }
    }

    #[test]
    fn adaptive_rerank_pool_size_scales_and_clamps() {
        assert_eq!(adaptive_rerank_pool_size(1), 12);
        assert_eq!(adaptive_rerank_pool_size(3), 12);
        assert_eq!(adaptive_rerank_pool_size(4), 16);
        assert_eq!(adaptive_rerank_pool_size(8), 20);
        assert_eq!(adaptive_rerank_pool_size(25), 25);
        assert_eq!(adaptive_rerank_pool_size(0), 12);
    }

    #[test]
    fn extract_rerank_window_short_text_intact() {
        let out =
            extract_rerank_window("src/agent.ts", "export function verify() {}", "verify", 380);
        assert_eq!(out, "src/agent.ts\nexport function verify() {}");
    }

    #[test]
    fn extract_rerank_window_centers_on_query_match() {
        let mut lines = Vec::new();
        for i in 0..30 {
            lines.push(format!(
                "const filler_line_{i} = 'padding content value {i}';"
            ));
        }
        lines[15] = "export function verify_grounded_memo(citations: string[]) { return true; }"
            .to_string();
        let snippet = lines.join("\n");

        let out = extract_rerank_window("src/lib/agent.ts", &snippet, "verify grounded memo", 220);
        assert!(out.starts_with("src/lib/agent.ts\n"));
        assert!(out.chars().count() <= 220);
        assert!(
            out.contains("verify_grounded_memo"),
            "expected window to contain matched line, got: {out}"
        );
        assert!(
            !out.contains("filler_line_0 "),
            "expected window to drop leading filler"
        );
    }

    #[test]
    fn extract_rerank_window_handles_underscore_identifiers() {
        let snippet = format!(
            "{}\nfn check_citation_links() {{ ok() }}\n{}",
            "x".repeat(300),
            "y".repeat(300)
        );
        let out = extract_rerank_window("src/verify.rs", &snippet, "citation_links", 120);
        assert!(out.chars().count() <= 120);
        assert!(out.contains("check_citation_links"));
    }

    #[test]
    fn extract_rerank_window_utf8_cjk_and_emoji_safe() {
        let cjk = "前缀说明🚀".repeat(40);
        let target = "核心引用校验器✨ citation_verifier ✅";
        let tail = "后缀文本🔥".repeat(40);
        let single_line = format!("{cjk}{target}{tail}");

        let out = extract_rerank_window("文档/校验.md", &single_line, "citation verifier", 100);
        assert!(out.chars().count() <= 100);
        assert!(out.contains("citation_verifier"));

        // No-match fallback on CJK/emoji text also stays UTF-8 safe.
        let nomatch = "你好世界🎉".repeat(50);
        let out2 = extract_rerank_window("a/b.txt", &nomatch, "zzzzz", 40);
        assert!(out2.chars().count() <= 40);
        assert!(out2.starts_with("a/b.txt\n"));

        // Multi-line CJK with long path (>80 chars) skips header safely.
        let long_path = format!("{}/file.rs", "目录".repeat(45));
        let out3 = extract_rerank_window(&long_path, &nomatch, "missing", 30);
        assert!(out3.chars().count() <= 30);
        assert!(!out3.starts_with("目录"));
    }

    #[test]
    fn extract_rerank_window_no_match_falls_back_to_prefix() {
        let snippet = "line zero header\nline one body\nline two body\nline three footer";
        let out = extract_rerank_window("src/a.rs", snippet, "nonexistent token", 35);
        assert!(out.chars().count() <= 35);
        assert!(out.starts_with("src/a.rs\nline zero header"));
    }

    #[test]
    fn fuse_rrf_and_rerank_preserves_rrf_when_low_confidence() {
        let candidates = vec![
            make_hit("a.ts", 0.032, 0.9),
            make_hit("b.ts", 0.028, 0.8),
            make_hit("c.ts", 0.024, 0.7),
        ];

        // Case 1: All negative logits (max_logit < -2.0).
        let neg = vec![(2, -2.5), (1, -4.0), (0, -9.0)];
        let hits = fuse_rrf_and_rerank(&candidates, &neg, 3);
        assert_eq!(
            hits.iter()
                .map(|h| h.file_path.as_str())
                .collect::<Vec<_>>(),
            vec!["a.ts", "b.ts", "c.ts"]
        );
        assert_eq!(hits[0].rerank_score, Some(-9.0));

        // Case 2: Flat logits (spread < 0.75).
        let flat = vec![(2, 2.4), (1, 2.1), (0, 1.9)];
        let hits = fuse_rrf_and_rerank(&candidates, &flat, 3);
        assert_eq!(
            hits.iter()
                .map(|h| h.file_path.as_str())
                .collect::<Vec<_>>(),
            vec!["a.ts", "b.ts", "c.ts"]
        );

        // Case 3: Fewer than 2 scores.
        let single = vec![(2, 10.0)];
        let hits = fuse_rrf_and_rerank(&candidates, &single, 3);
        assert_eq!(
            hits.iter()
                .map(|h| h.file_path.as_str())
                .collect::<Vec<_>>(),
            vec!["a.ts", "b.ts", "c.ts"]
        );
    }

    #[test]
    fn fuse_rrf_and_rerank_promotes_strong_candidate_without_ignoring_rrf() {
        let candidates = vec![
            make_hit("rrf1.ts", 0.032, 0.90),
            make_hit("rrf2.ts", 0.028, 0.82), // strong RRF + strong rerank -> promoted to #1
            make_hit("rrf3.ts", 0.012, 0.40), // weak RRF even with high rerank -> should NOT beat strong rrf1
        ];

        // Strong reranker promotes rrf2.ts over rrf1.ts.
        let scores = vec![(1, 5.0), (0, -4.0), (2, -3.5)];
        let hits = fuse_rrf_and_rerank(&candidates, &scores, 3);
        assert_eq!(hits[0].file_path, "rrf2.ts");
        assert_eq!(hits[1].file_path, "rrf1.ts");
        assert_eq!(hits[0].rerank_score, Some(5.0));

        // Weak RRF candidate cannot leapfrog RRF #1 purely on cross-encoder logit.
        let weak_rrf_scores = vec![(2, 5.0), (0, -4.0), (1, -4.5)];
        let hits2 = fuse_rrf_and_rerank(&candidates, &weak_rrf_scores, 2);
        assert_eq!(hits2.len(), 2);
        assert_eq!(hits2[0].file_path, "rrf1.ts");
        assert_eq!(hits2[1].file_path, "rrf3.ts");
    }

    #[test]
    fn commit_pending_batch_streams_and_frees_memory_across_batches() {
        let (dir, db) = make_temp_db("streaming-commit");
        let store = IndexStore::open(&db).unwrap();
        let total_files = INDEX_COMMIT_MAX_FILES + 6;
        let mut pending: Vec<PendingFile> = Vec::new();
        let mut committed_files = 0usize;
        let mut committed_chunks = 0usize;

        for i in 0..total_files {
            let rel = format!("src/file_{i}.rs");
            let content = format!("pub fn streaming_fn_{i}() {{ /* item {i} */ }}");
            let chunk = make_chunk(&rel, 1, 1, "rust", &content);
            pending.push(PendingFile {
                rel_path: rel,
                file_hash: format!("hash-{i}"),
                mtime: i as i64,
                chunks: vec![chunk],
                embeddings: vec![vec![1.0, 0.0, 0.0, 0.0]],
            });
            if pending.len() >= INDEX_COMMIT_MAX_FILES {
                let (f_done, c_done) = store
                    .commit_pending_batch(&mut pending, 4, "test-model", "org/test-model")
                    .unwrap();
                assert!(pending.is_empty(), "batch commit must clear pending buffer");
                committed_files += f_done;
                committed_chunks += c_done;
            }
        }
        let (f_done, c_done) = store
            .commit_pending_batch(&mut pending, 4, "test-model", "org/test-model")
            .unwrap();
        assert!(pending.is_empty());
        committed_files += f_done;
        committed_chunks += c_done;

        assert_eq!(committed_files, total_files);
        assert_eq!(committed_chunks, total_files);
        let stats = store.stats().unwrap();
        assert_eq!(stats.total_files, total_files);
        assert_eq!(stats.total_chunks, total_files);
        assert_eq!(stats.embedding_dim, 4);

        let hits = store
            .search_with_vector(
                "streaming_fn_69",
                &[1.0, 0.0, 0.0, 0.0],
                &SearchOptions {
                    top_k: 5,
                    use_rerank: false,
                },
            )
            .unwrap();
        assert!(hits.iter().any(|h| h.file_path == "src/file_69.rs"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn models_are_compatible_handles_variants_and_same_dim_mismatch() {
        // Same hf_id (e.g. 3D, 4D, int8 variants) are compatible.
        assert!(models_are_compatible(
            Some("BAAI/bge-small-en-v1.5"),
            Some("bge-small-en-v1.5-ane4d"),
            "BAAI/bge-small-en-v1.5",
            "bge-small-en-v1.5",
        ));
        assert!(models_are_compatible(
            Some("BAAI/bge-small-en-v1.5"),
            Some("bge-small-en-v1.5"),
            "BAAI/bge-small-en-v1.5",
            "bge-small-en-v1.5-int8",
        ));
        // Different hf_id (even with identical 384 dims) MUST be rejected.
        assert!(!models_are_compatible(
            Some("BAAI/bge-small-en-v1.5"),
            Some("bge-small-en-v1.5-ane4d"),
            "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
            "paraphrase-multilingual-minilm",
        ));
        // Legacy DB without model_hf_id falls back to normalized model family name.
        assert!(models_are_compatible(
            None,
            Some("bge-small-en-v1.5-ane4d"),
            "BAAI/bge-small-en-v1.5",
            "bge-small-en-v1.5-int8",
        ));
        assert!(!models_are_compatible(
            None,
            Some("bge-small-en-v1.5-ane4d"),
            "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
            "paraphrase-multilingual-minilm",
        ));
    }

    #[test]
    fn check_model_compatibility_rejects_mismatched_same_dim_model() {
        let (dir, db) = make_temp_db("model-compat");
        let store = IndexStore::open(&db).unwrap();
        let chunk = make_chunk("a.rs", 1, 1, "rust", "pub fn hello() {}");
        let mut pending = vec![PendingFile {
            rel_path: "a.rs".to_string(),
            file_hash: "h1".to_string(),
            mtime: 1,
            chunks: vec![chunk],
            embeddings: vec![vec![1.0; 384]],
        }];
        store
            .commit_pending_batch(
                &mut pending,
                384,
                "bge-small-en-v1.5-ane4d",
                "BAAI/bge-small-en-v1.5",
            )
            .unwrap();

        let conn = store.lock_conn().unwrap();
        // Same hf_id 3D variant is allowed.
        check_model_compatibility_conn(
            &conn,
            &db,
            "bge-small-en-v1.5",
            "BAAI/bge-small-en-v1.5",
            384,
        )
        .unwrap();
        // Same dim (384) but different hf_id must fail loudly with re-index guidance.
        let err = check_model_compatibility_conn(
            &conn,
            &db,
            "paraphrase-multilingual-minilm",
            "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
            384,
        )
        .unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("incompatible"), "unexpected error: {msg}");
        assert!(
            msg.contains("ane-sidecar index"),
            "expected re-index guidance: {msg}"
        );
        drop(conn);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn adaptive_rerank_pool_size_caps_extreme_top_k() {
        assert_eq!(adaptive_rerank_pool_size(1), 12);
        assert_eq!(adaptive_rerank_pool_size(4), 16);
        assert_eq!(adaptive_rerank_pool_size(8), 20);
        assert_eq!(adaptive_rerank_pool_size(25), 25);
        assert_eq!(adaptive_rerank_pool_size(100), MAX_RERANK_CANDIDATES);
    }

    #[test]
    fn glob_matches_supports_star_double_star_question_and_basename() {
        assert!(glob_matches("*.rs", "crates/ane-cli/src/main.rs"));
        assert!(!glob_matches("*.py", "crates/ane-cli/src/main.rs"));
        assert!(glob_matches(
            "crates/ane-server/**",
            "crates/ane-server/src/mcp.rs"
        ));
        assert!(!glob_matches(
            "crates/ane-server/**",
            "crates/ane-index/src/store.rs"
        ));
        assert!(glob_matches("src/*/mod.rs", "src/foo/mod.rs"));
        assert!(!glob_matches("src/*/mod.rs", "src/a/b/mod.rs"));
        assert!(glob_matches("file?.rs", "file1.rs"));
    }

    #[test]
    fn filtered_search_and_find_similar_exclude_source_overlap() {
        let dir = std::env::temp_dir().join(format!("ane-filters-similar-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let db = dir.join("index.db");
        let store = IndexStore::open(&db).unwrap();

        let make_chunk =
            |file: &str, line_start: usize, line_end: usize, lang: &str, text: &str| CodeChunk {
                file_path: file.to_string(),
                start_line: line_start,
                end_line: line_end,
                language: lang.to_string(),
                content: text.to_string(),
                content_hash: blake3::hash(text.as_bytes()).to_hex().to_string(),
            };

        store
            .upsert_file_chunks(
                "crates/a/lib.rs",
                "h1",
                4,
                &[
                    make_chunk("crates/a/lib.rs", 1, 10, "rust", "alpha target snippet"),
                    make_chunk("crates/a/lib.rs", 20, 30, "rust", "alpha duplicate later"),
                ],
                &[vec![1.0, 0.0, 0.0, 0.0], vec![0.98, 0.02, 0.0, 0.0]],
            )
            .unwrap();
        store
            .upsert_file_chunks(
                "scripts/tool.py",
                "h2",
                4,
                &[make_chunk(
                    "scripts/tool.py",
                    1,
                    8,
                    "python",
                    "alpha python mirror",
                )],
                &[vec![0.95, 0.05, 0.0, 0.0]],
            )
            .unwrap();

        let py_only = store
            .search_with_vector_filtered(
                "alpha",
                &[1.0, 0.0, 0.0, 0.0],
                &SearchOptions {
                    top_k: 5,
                    use_rerank: false,
                },
                &SearchFilters {
                    lang: Some("py".to_string()),
                    ..Default::default()
                },
                None,
            )
            .unwrap();
        assert_eq!(py_only.len(), 1);
        assert_eq!(py_only[0].file_path, "scripts/tool.py");

        let sim = store
            .find_similar_by_vector(
                &[1.0, 0.0, 0.0, 0.0],
                5,
                Some("crates/a/lib.rs"),
                Some((1, 10)),
                false,
                &SearchFilters::default(),
                None,
            )
            .unwrap();
        assert_eq!(sim.len(), 2);
        assert_eq!(sim[0].start_line, 20);

        let sim_other_file = store
            .find_similar_by_vector(
                &[1.0, 0.0, 0.0, 0.0],
                5,
                Some("crates/a/lib.rs"),
                Some((1, 10)),
                true,
                &SearchFilters::default(),
                None,
            )
            .unwrap();
        assert_eq!(sim_other_file.len(), 1);
        assert_eq!(sim_other_file[0].file_path, "scripts/tool.py");

        let _ = fs::remove_dir_all(&dir);
    }
}
