//! Cross-agent persistent semantic memory store backed by SQLite, FTS5 BM25,
//! f16 dense embeddings, RRF fusion, recency boost, and optional ANE reranking.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{bail, ensure, Context, Result};
use half::f16;
use rusqlite::{params, Connection, OptionalExtension};
use serde::{Deserialize, Serialize};
use tracing::info;

use ane_engine::{l2_normalize, AneEmbedder, AneReranker};

const META_EMBEDDING_DIM: &str = "embedding_dim";
const META_MODEL_NAME: &str = "model_name";
const META_MODEL_HF_ID: &str = "model_hf_id";
const RRF_K: f32 = 60.0;
const RECENCY_BOOST_MAX: f32 = 0.10;
const RECENCY_HALF_SCALE_DAYS: f64 = 30.0;
const MIGRATE_BATCH_SIZE: usize = 64;

/// Default cross-agent memory database path: `$ANE_SIDECAR_MEMORY_DB` or `~/.ane-sidecar/memories.db`.
pub fn default_memory_db_path() -> PathBuf {
    if let Some(raw) = std::env::var_os("ANE_SIDECAR_MEMORY_DB") {
        let p = PathBuf::from(raw);
        if !p.as_os_str().is_empty() {
            return p;
        }
    }
    dirs::home_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join(".ane-sidecar")
        .join("memories.db")
}

/// Stored semantic memory record shared across agents (Antigravity, WorkBuddy, Codex, etc.).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryRecord {
    pub id: i64,
    pub content: String,
    pub scope: String,
    pub tags: Vec<String>,
    pub source: Option<String>,
    pub created_at: i64,
    pub updated_at: i64,
    pub access_count: i64,
}

/// Ranked memory hit returned by [`MemoryStore::recall`] / [`MemoryStore::recall_with_vector`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryRecallHit {
    pub memory: MemoryRecord,
    pub vector_score: f32,
    pub bm25_score: Option<f32>,
    pub recency_score: f32,
    pub rerank_score: Option<f32>,
    pub score: f32,
}

/// Options controlling [`MemoryStore::remember`].
#[derive(Debug, Clone)]
pub struct RememberOptions {
    pub scope: String,
    pub tags: Vec<String>,
    pub source: Option<String>,
}

impl Default for RememberOptions {
    fn default() -> Self {
        Self {
            scope: "global".to_string(),
            tags: Vec::new(),
            source: None,
        }
    }
}

/// Options controlling [`MemoryStore::recall`].
#[derive(Debug, Clone)]
pub struct RecallOptions {
    /// When empty, searches all scopes.
    pub scopes: Vec<String>,
    /// Memory must contain every listed tag (case-insensitive).
    pub tags: Vec<String>,
    pub source: Option<String>,
    pub top_k: usize,
    pub use_rerank: bool,
}

impl Default for RecallOptions {
    fn default() -> Self {
        Self {
            scopes: Vec::new(),
            tags: Vec::new(),
            source: None,
            top_k: 5,
            use_rerank: true,
        }
    }
}

/// Filter controlling [`MemoryStore::forget`].
#[derive(Debug, Clone, Default)]
pub struct ForgetFilter {
    pub id: Option<i64>,
    pub scope: Option<String>,
    pub tag: Option<String>,
    pub older_than_days: Option<u64>,
    pub confirm_all: bool,
}

/// Aggregate memory store summary metrics.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct MemoryStats {
    pub total_memories: usize,
    pub scopes: Vec<(String, usize)>,
    pub embedding_dim: usize,
    pub model_name: Option<String>,
}

/// Thread-safe SQLite + FTS5 + f16 vector store for cross-agent semantic memories.
pub struct MemoryStore {
    conn: Mutex<Connection>,
    db_path: PathBuf,
}

impl MemoryStore {
    /// Open (creating parent directories and schema if needed) the memory database at `db_path`.
    pub fn open(db_path: &Path) -> Result<Self> {
        if let Some(parent) = db_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).with_context(|| {
                    format!("failed to create memory dir '{}'", parent.display())
                })?;
            }
        }
        let conn = Connection::open(db_path)
            .with_context(|| format!("failed to open memory DB '{}'", db_path.display()))?;
        init_memory_schema(&conn)?;
        Ok(Self {
            conn: Mutex::new(conn),
            db_path: db_path.to_path_buf(),
        })
    }

    /// Return the path to the backing SQLite file.
    pub fn db_path(&self) -> &Path {
        &self.db_path
    }

    /// Store a memory using `embedder` (deduplicating on `(scope, content)` and auto-migrating
    /// existing embeddings when the active model changes). Returns `(record, created)`.
    pub fn remember(
        &self,
        content: &str,
        embedder: &AneEmbedder,
        opts: &RememberOptions,
    ) -> Result<(MemoryRecord, bool)> {
        let trimmed = content.trim();
        ensure!(!trimmed.is_empty(), "memory content cannot be empty");
        self.ensure_model_aligned(embedder)?;
        let emb = embedder.embed_one(trimmed)?.embedding;
        let (record, created) = self.remember_with_vector(trimmed, &emb, opts)?;
        self.record_model_meta(
            embedder.manifest().dim,
            &embedder.manifest().name,
            &embedder.manifest().hf_id,
        )?;
        Ok((record, created))
    }

    /// Store a memory using a caller-supplied embedding vector (no CoreML model required).
    /// Returns `(record, created)` where `created == false` indicates an existing duplicate was
    /// refreshed and its tags merged.
    pub fn remember_with_vector(
        &self,
        content: &str,
        embedding: &[f32],
        opts: &RememberOptions,
    ) -> Result<(MemoryRecord, bool)> {
        let trimmed = content.trim();
        ensure!(!trimmed.is_empty(), "memory content cannot be empty");
        ensure!(!embedding.is_empty(), "memory embedding cannot be empty");

        let scope = normalize_scope(&opts.scope);
        let new_tags = normalize_tags(&opts.tags);
        let source = opts
            .source
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        let hash = memory_content_hash(&scope, trimmed);
        let now = unix_now_secs();

        let mut vec_norm = embedding.to_vec();
        l2_normalize(&mut vec_norm);
        let blob = encode_f16_blob(&vec_norm);

        let conn = self.lock_conn()?;
        if let Some(dim) =
            read_meta(&conn, META_EMBEDDING_DIM).and_then(|v| v.parse::<usize>().ok())
        {
            ensure!(
                dim == 0 || dim == vec_norm.len(),
                "memory embedding dim mismatch: store expects {dim}, got {}",
                vec_norm.len()
            );
        } else {
            write_meta(&conn, META_EMBEDDING_DIM, &vec_norm.len().to_string())?;
        }

        let existing: Option<(i64, String, Option<String>, i64, i64)> = conn
            .query_row(
                "SELECT id, tags_json, source, created_at, access_count
                 FROM memories WHERE content_hash = ?1",
                params![hash],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?)),
            )
            .optional()?;

        if let Some((id, tags_json, old_source, created_at, access_count)) = existing {
            let mut merged_tags: Vec<String> = serde_json::from_str(&tags_json).unwrap_or_default();
            for t in new_tags {
                if !merged_tags.contains(&t) {
                    merged_tags.push(t);
                }
            }
            merged_tags.sort();
            let merged_json = serde_json::to_string(&merged_tags)?;
            let tags_text = merged_tags.join(" ");
            let final_source = source.or(old_source);

            conn.execute(
                "UPDATE memories
                 SET tags_json = ?1, tags_text = ?2, source = ?3, embedding = ?4, updated_at = ?5
                 WHERE id = ?6",
                params![merged_json, tags_text, final_source, blob, now, id],
            )?;

            return Ok((
                MemoryRecord {
                    id,
                    content: trimmed.to_string(),
                    scope,
                    tags: merged_tags,
                    source: final_source,
                    created_at,
                    updated_at: now,
                    access_count,
                },
                false,
            ));
        }

        let tags_json = serde_json::to_string(&new_tags)?;
        let tags_text = new_tags.join(" ");
        conn.execute(
            "INSERT INTO memories (
                content, content_hash, scope, tags_json, tags_text, source,
                embedding, created_at, updated_at, access_count
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, 0)",
            params![trimmed, hash, scope, tags_json, tags_text, source, blob, now, now],
        )?;
        let id = conn.last_insert_rowid();

        Ok((
            MemoryRecord {
                id,
                content: trimmed.to_string(),
                scope,
                tags: new_tags,
                source,
                created_at: now,
                updated_at: now,
                access_count: 0,
            },
            true,
        ))
    }

    /// Recall relevant memories using `embedder` and optional ANE `reranker`.
    pub fn recall(
        &self,
        query: &str,
        embedder: &AneEmbedder,
        reranker: Option<&AneReranker>,
        opts: &RecallOptions,
    ) -> Result<Vec<MemoryRecallHit>> {
        if opts.top_k == 0 || query.trim().is_empty() {
            return Ok(Vec::new());
        }
        self.ensure_model_aligned(embedder)?;
        let query_vec = embedder.embed_query(query)?.embedding;
        self.recall_with_vector(query, &query_vec, reranker, opts)
    }

    /// Recall relevant memories using a caller-supplied query embedding.
    pub fn recall_with_vector(
        &self,
        query: &str,
        query_vec: &[f32],
        reranker: Option<&AneReranker>,
        opts: &RecallOptions,
    ) -> Result<Vec<MemoryRecallHit>> {
        if opts.top_k == 0 || query.trim().is_empty() || query_vec.is_empty() {
            return Ok(Vec::new());
        }

        let scope_filter: HashSet<String> =
            opts.scopes.iter().map(|s| normalize_scope(s)).collect();
        let tag_filter: Vec<String> = normalize_tags(&opts.tags);
        let source_filter = opts
            .source
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| s.to_ascii_lowercase());

        let mut q_norm = query_vec.to_vec();
        l2_normalize(&mut q_norm);
        let now = unix_now_secs();

        let (rows, bm25_map) = {
            let conn = self.lock_conn()?;
            let mut stmt = conn.prepare(
                "SELECT id, content, scope, tags_json, source, embedding, created_at, updated_at, access_count
                 FROM memories",
            )?;
            let iter = stmt.query_map([], |r| {
                let tags_json: String = r.get(3)?;
                let tags: Vec<String> = serde_json::from_str(&tags_json).unwrap_or_default();
                let blob: Vec<u8> = r.get(5)?;
                Ok((
                    MemoryRecord {
                        id: r.get(0)?,
                        content: r.get(1)?,
                        scope: r.get(2)?,
                        tags,
                        source: r.get(4)?,
                        created_at: r.get(6)?,
                        updated_at: r.get(7)?,
                        access_count: r.get(8)?,
                    },
                    blob,
                ))
            })?;

            let mut loaded = Vec::new();
            for item in iter {
                let (rec, blob) = item?;
                if !scope_filter.is_empty() && !scope_filter.contains(&rec.scope) {
                    continue;
                }
                if !tag_filter.is_empty() && !tag_filter.iter().all(|req| rec.tags.contains(req)) {
                    continue;
                }
                if let Some(ref src) = source_filter {
                    let matches = rec
                        .source
                        .as_deref()
                        .is_some_and(|s| s.to_ascii_lowercase() == *src);
                    if !matches {
                        continue;
                    }
                }
                loaded.push((rec, blob));
            }

            let bm25_map = query_memory_bm25(&conn, query);
            (loaded, bm25_map)
        };

        if rows.is_empty() {
            return Ok(Vec::new());
        }

        let mut vec_scored: Vec<(usize, f32)> = Vec::with_capacity(rows.len());
        let mut bm25_scored: Vec<(usize, f32)> = Vec::new();
        for (idx, (rec, blob)) in rows.iter().enumerate() {
            let emb = decode_embedding_blob(blob, q_norm.len());
            let sim = if emb.len() == q_norm.len() {
                dot_product(&q_norm, &emb)
            } else {
                0.0
            };
            vec_scored.push((idx, sim));
            if let Some(&bm) = bm25_map.get(&rec.id) {
                bm25_scored.push((idx, bm));
            }
        }

        vec_scored.sort_by(|a, b| b.1.total_cmp(&a.1));
        bm25_scored.sort_by(|a, b| b.1.total_cmp(&a.1));

        let mut rrf_by_idx: HashMap<usize, f32> = HashMap::new();
        for (rank, &(idx, _)) in vec_scored.iter().enumerate() {
            *rrf_by_idx.entry(idx).or_insert(0.0) += 1.0 / (RRF_K + rank as f32 + 1.0);
        }
        for (rank, &(idx, _)) in bm25_scored.iter().enumerate() {
            *rrf_by_idx.entry(idx).or_insert(0.0) += 1.0 / (RRF_K + rank as f32 + 1.0);
        }

        let vec_by_idx: HashMap<usize, f32> = vec_scored.into_iter().collect();
        let mut hits: Vec<MemoryRecallHit> = rrf_by_idx
            .into_iter()
            .map(|(idx, rrf)| {
                let rec = rows[idx].0.clone();
                let age_days = ((now - rec.updated_at).max(0) as f64) / 86_400.0;
                let recency = (-age_days / RECENCY_HALF_SCALE_DAYS).exp() as f32;
                let combined = rrf + RECENCY_BOOST_MAX * recency * (1.0 / (RRF_K + 1.0));
                MemoryRecallHit {
                    bm25_score: bm25_map.get(&rec.id).copied(),
                    vector_score: vec_by_idx.get(&idx).copied().unwrap_or(0.0),
                    recency_score: recency,
                    rerank_score: None,
                    score: combined,
                    memory: rec,
                }
            })
            .collect();

        hits.sort_by(|a, b| b.score.total_cmp(&a.score));

        let max_pool = (opts.top_k * 3).max(16).min(hits.len());
        hits.truncate(max_pool);

        if opts.use_rerank {
            if let Some(rr) = reranker {
                if !hits.is_empty() {
                    let docs: Vec<String> = hits.iter().map(|h| h.memory.content.clone()).collect();
                    if let Ok((ranked, _)) = rr.rerank(query, &docs, None) {
                        for r in ranked {
                            if let Some(hit) = hits.get_mut(r.index) {
                                hit.rerank_score = Some(r.raw_logit);
                            }
                        }
                        let max_base = hits.iter().map(|h| h.score).fold(0.0f32, f32::max);
                        for h in &mut hits {
                            let base_norm = if max_base > 0.0 {
                                (h.score / max_base).clamp(0.0, 1.0)
                            } else {
                                0.0
                            };
                            let rr_sig = h
                                .rerank_score
                                .map(|l| 1.0 / (1.0 + (-l).exp()))
                                .unwrap_or(0.0);
                            h.score = 0.65 * base_norm + 0.35 * rr_sig;
                        }
                        hits.sort_by(|a, b| b.score.total_cmp(&a.score));
                    }
                }
            }
        }

        let max_score = hits.iter().map(|h| h.score).fold(0.0f32, f32::max);
        if max_score > 0.0 && hits.iter().any(|h| h.rerank_score.is_none()) {
            for h in &mut hits {
                h.score = (h.score / max_score).clamp(0.0, 1.0);
            }
        }

        hits.truncate(opts.top_k);

        // Increment access_count for returned memories.
        if !hits.is_empty() {
            if let Ok(conn) = self.lock_conn() {
                for h in &mut hits {
                    let _ = conn.execute(
                        "UPDATE memories SET access_count = access_count + 1 WHERE id = ?1",
                        params![h.memory.id],
                    );
                    h.memory.access_count += 1;
                }
            }
        }

        Ok(hits)
    }

    /// Delete memories matching `filter`. Refuses to delete all rows unless `confirm_all` is `true`.
    pub fn forget(&self, filter: &ForgetFilter) -> Result<usize> {
        let conn = self.lock_conn()?;
        if let Some(id) = filter.id {
            return Ok(conn.execute("DELETE FROM memories WHERE id = ?1", params![id])?);
        }

        let has_criteria = filter
            .scope
            .as_deref()
            .is_some_and(|s| !s.trim().is_empty())
            || filter.tag.as_deref().is_some_and(|s| !s.trim().is_empty())
            || filter.older_than_days.is_some();

        if !has_criteria && !filter.confirm_all {
            bail!(
                "refusing to delete all memories without a filter (pass id, scope, tag, older_than_days, or confirm_all=true)"
            );
        }

        let cutoff = filter
            .older_than_days
            .map(|days| unix_now_secs() - (days.saturating_mul(86_400) as i64));
        let scope_norm = filter
            .scope
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .map(normalize_scope);
        let tag_norm = filter
            .tag
            .as_deref()
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty());

        if !has_criteria && filter.confirm_all {
            return Ok(conn.execute("DELETE FROM memories", [])?);
        }

        let mut stmt = conn.prepare("SELECT id, scope, tags_json, updated_at FROM memories")?;
        let to_delete: Vec<i64> = stmt
            .query_map([], |r| {
                let id: i64 = r.get(0)?;
                let scope: String = r.get(1)?;
                let tags_json: String = r.get(2)?;
                let updated_at: i64 = r.get(3)?;
                Ok((id, scope, tags_json, updated_at))
            })?
            .filter_map(Result::ok)
            .filter(|(_, scope, tags_json, updated_at)| {
                if let Some(ref want_scope) = scope_norm {
                    if scope != want_scope {
                        return false;
                    }
                }
                if let Some(ref want_tag) = tag_norm {
                    let tags: Vec<String> = serde_json::from_str(tags_json).unwrap_or_default();
                    if !tags.contains(want_tag) {
                        return false;
                    }
                }
                if let Some(cut) = cutoff {
                    if *updated_at > cut {
                        return false;
                    }
                }
                true
            })
            .map(|(id, _, _, _)| id)
            .collect();
        drop(stmt);

        let mut deleted = 0usize;
        for id in to_delete {
            deleted += conn.execute("DELETE FROM memories WHERE id = ?1", params![id])?;
        }
        Ok(deleted)
    }

    /// Return aggregate statistics about stored memories.
    pub fn stats(&self) -> Result<MemoryStats> {
        let conn = self.lock_conn()?;
        let mut by_scope: BTreeMap<String, usize> = BTreeMap::new();
        let mut total = 0usize;
        let mut stmt = conn.prepare("SELECT scope, COUNT(*) FROM memories GROUP BY scope")?;
        let rows = stmt.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)?)))?;
        for row in rows {
            let (scope, cnt) = row?;
            let c = cnt.max(0) as usize;
            total += c;
            by_scope.insert(scope, c);
        }
        let dim = read_meta(&conn, META_EMBEDDING_DIM)
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(0);
        let model_name = read_meta(&conn, META_MODEL_NAME);
        Ok(MemoryStats {
            total_memories: total,
            scopes: by_scope.into_iter().collect(),
            embedding_dim: dim,
            model_name,
        })
    }

    /// Find the closest semantically similar memory in `scope` (excluding `exclude_id`)
    /// whose cosine similarity meets or exceeds `threshold`.
    pub fn find_near_duplicate_in_scope(
        &self,
        scope: &str,
        embedding: &[f32],
        exclude_id: i64,
        threshold: f32,
    ) -> Result<Option<(MemoryRecord, f32)>> {
        if embedding.is_empty() {
            return Ok(None);
        }
        let norm_scope = normalize_scope(scope);
        let mut q_norm = embedding.to_vec();
        l2_normalize(&mut q_norm);

        let conn = self.lock_conn()?;
        let mut stmt = conn.prepare(
            "SELECT id, content, scope, tags_json, source, embedding, created_at, updated_at, access_count
             FROM memories WHERE scope = ?1 AND id != ?2",
        )?;
        let rows = stmt.query_map(params![norm_scope, exclude_id], |r| {
            let tags_json: String = r.get(3)?;
            let tags: Vec<String> = serde_json::from_str(&tags_json).unwrap_or_default();
            let blob: Vec<u8> = r.get(5)?;
            Ok((
                MemoryRecord {
                    id: r.get(0)?,
                    content: r.get(1)?,
                    scope: r.get(2)?,
                    tags,
                    source: r.get(4)?,
                    created_at: r.get(6)?,
                    updated_at: r.get(7)?,
                    access_count: r.get(8)?,
                },
                blob,
            ))
        })?;

        let mut best: Option<(MemoryRecord, f32)> = None;
        for item in rows {
            let (rec, blob) = item?;
            let emb = decode_embedding_blob(&blob, q_norm.len());
            if emb.len() != q_norm.len() {
                continue;
            }
            let sim = dot_product(&q_norm, &emb);
            if sim >= threshold && best.as_ref().is_none_or(|(_, b)| sim > *b) {
                best = Some((rec, sim));
            }
        }
        Ok(best)
    }

    /// Automatically re-embed existing memories if the active embedding model changed.
    pub fn ensure_model_aligned(&self, embedder: &AneEmbedder) -> Result<()> {
        let target_dim = embedder.manifest().dim;
        let target_name = embedder.manifest().name.as_str();
        let target_hf = embedder.manifest().hf_id.as_str();

        let (stored_rows, needs_migrate) = {
            let conn = self.lock_conn()?;
            let cur_dim = read_meta(&conn, META_EMBEDDING_DIM)
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(0);
            let cur_name = read_meta(&conn, META_MODEL_NAME);
            let cur_hf = read_meta(&conn, META_MODEL_HF_ID);

            let aligned = cur_dim == target_dim
                && cur_hf
                    .as_deref()
                    .is_some_and(|h| h.eq_ignore_ascii_case(target_hf));
            if aligned {
                return Ok(());
            }

            let count: i64 = conn
                .query_row("SELECT COUNT(*) FROM memories", [], |r| r.get(0))
                .unwrap_or(0);
            if count == 0 || (cur_dim == 0 && cur_name.is_none()) {
                write_meta(&conn, META_EMBEDDING_DIM, &target_dim.to_string())?;
                write_meta(&conn, META_MODEL_NAME, target_name)?;
                write_meta(&conn, META_MODEL_HF_ID, target_hf)?;
                return Ok(());
            }

            let mut stmt = conn.prepare("SELECT id, content FROM memories ORDER BY id ASC")?;
            let rows: Vec<(i64, String)> = stmt
                .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?
                .collect::<rusqlite::Result<Vec<_>>>()?;
            (rows, true)
        };

        if !needs_migrate {
            return Ok(());
        }

        info!(
            count = stored_rows.len(),
            new_model = target_name,
            new_dim = target_dim,
            "re-embedding cross-agent memories after model change"
        );

        let mut updated_blobs: Vec<(i64, Vec<u8>)> = Vec::with_capacity(stored_rows.len());
        for chunk in stored_rows.chunks(MIGRATE_BATCH_SIZE) {
            let texts: Vec<String> = chunk.iter().map(|(_, c)| c.clone()).collect();
            let outputs = embedder.embed_batch(&texts)?;
            for ((id, _), out) in chunk.iter().zip(outputs) {
                let mut v = out.embedding;
                l2_normalize(&mut v);
                updated_blobs.push((*id, encode_f16_blob(&v)));
            }
        }

        let conn = self.lock_conn()?;
        conn.execute_batch("BEGIN IMMEDIATE;")?;
        let tx_res = (|| -> Result<()> {
            for (id, blob) in &updated_blobs {
                conn.execute(
                    "UPDATE memories SET embedding = ?1 WHERE id = ?2",
                    params![blob, id],
                )?;
            }
            write_meta(&conn, META_EMBEDDING_DIM, &target_dim.to_string())?;
            write_meta(&conn, META_MODEL_NAME, target_name)?;
            write_meta(&conn, META_MODEL_HF_ID, target_hf)?;
            Ok(())
        })();
        match tx_res {
            Ok(()) => {
                conn.execute_batch("COMMIT;")?;
                Ok(())
            }
            Err(err) => {
                let _ = conn.execute_batch("ROLLBACK;");
                Err(err)
            }
        }
    }

    fn record_model_meta(&self, dim: usize, name: &str, hf_id: &str) -> Result<()> {
        let conn = self.lock_conn()?;
        write_meta(&conn, META_EMBEDDING_DIM, &dim.to_string())?;
        write_meta(&conn, META_MODEL_NAME, name)?;
        write_meta(&conn, META_MODEL_HF_ID, hf_id)?;
        Ok(())
    }

    fn lock_conn(&self) -> Result<std::sync::MutexGuard<'_, Connection>> {
        self.conn
            .lock()
            .map_err(|_| anyhow::anyhow!("memory SQLite mutex poisoned"))
    }
}

fn init_memory_schema(conn: &Connection) -> Result<()> {
    conn.execute_batch(
        "PRAGMA journal_mode = WAL;
         PRAGMA synchronous = NORMAL;
         PRAGMA busy_timeout = 5000;

         CREATE TABLE IF NOT EXISTS meta (
             key   TEXT PRIMARY KEY,
             value TEXT NOT NULL
         );

         CREATE TABLE IF NOT EXISTS memories (
             id           INTEGER PRIMARY KEY AUTOINCREMENT,
             content      TEXT NOT NULL,
             content_hash TEXT NOT NULL UNIQUE,
             scope        TEXT NOT NULL,
             tags_json    TEXT NOT NULL DEFAULT '[]',
             tags_text    TEXT NOT NULL DEFAULT '',
             source       TEXT,
             embedding    BLOB NOT NULL,
             created_at   INTEGER NOT NULL,
             updated_at   INTEGER NOT NULL,
             access_count INTEGER NOT NULL DEFAULT 0
         );

         CREATE INDEX IF NOT EXISTS idx_memories_scope ON memories(scope);
         CREATE INDEX IF NOT EXISTS idx_memories_updated ON memories(updated_at);

         CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
             content,
             tags_text,
             content='memories',
             content_rowid='id'
         );

         CREATE TRIGGER IF NOT EXISTS memories_ai AFTER INSERT ON memories BEGIN
             INSERT INTO memories_fts(rowid, content, tags_text)
             VALUES (new.id, new.content, new.tags_text);
         END;

         CREATE TRIGGER IF NOT EXISTS memories_ad AFTER DELETE ON memories BEGIN
             INSERT INTO memories_fts(memories_fts, rowid, content, tags_text)
             VALUES ('delete', old.id, old.content, old.tags_text);
         END;

         CREATE TRIGGER IF NOT EXISTS memories_au AFTER UPDATE OF content, tags_text ON memories BEGIN
             INSERT INTO memories_fts(memories_fts, rowid, content, tags_text)
             VALUES ('delete', old.id, old.content, old.tags_text);
             INSERT INTO memories_fts(rowid, content, tags_text)
             VALUES (new.id, new.content, new.tags_text);
         END;",
    )?;
    Ok(())
}

fn read_meta(conn: &Connection, key: &str) -> Option<String> {
    conn.query_row("SELECT value FROM meta WHERE key = ?1", params![key], |r| {
        r.get::<_, String>(0)
    })
    .optional()
    .ok()
    .flatten()
}

fn write_meta(conn: &Connection, key: &str, value: &str) -> Result<()> {
    conn.execute(
        "INSERT INTO meta (key, value) VALUES (?1, ?2)
         ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        params![key, value],
    )?;
    Ok(())
}

fn normalize_scope(scope: &str) -> String {
    let s = scope.trim();
    if s.is_empty() {
        "global".to_string()
    } else {
        s.to_string()
    }
}

fn normalize_tags(tags: &[String]) -> Vec<String> {
    let mut out = Vec::with_capacity(tags.len());
    for t in tags {
        let norm = t.trim().to_ascii_lowercase();
        if !norm.is_empty() && !out.contains(&norm) {
            out.push(norm);
        }
    }
    out.sort();
    out
}

fn memory_content_hash(scope: &str, content: &str) -> String {
    let mut hasher = blake3::Hasher::new();
    hasher.update(scope.as_bytes());
    hasher.update(&[0u8]);
    hasher.update(content.as_bytes());
    hasher.finalize().to_hex().to_string()
}

fn unix_now_secs() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

fn encode_f16_blob(vec: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vec.len() * 2);
    for &v in vec {
        out.extend_from_slice(&f16::from_f32(v).to_le_bytes());
    }
    out
}

fn decode_embedding_blob(blob: &[u8], expected_dim: usize) -> Vec<f32> {
    if blob.len() == expected_dim * 2 {
        blob.as_chunks::<2>()
            .0
            .iter()
            .map(|c| f16::from_le_bytes(*c).to_f32())
            .collect()
    } else if blob.len() == expected_dim * 4 {
        blob.as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect()
    } else {
        Vec::new()
    }
}

fn dot_product(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

fn build_memory_fts_query(query: &str) -> Option<String> {
    let mut terms = Vec::new();
    for raw in query.split(|c: char| !c.is_alphanumeric() && c != '_' && c != '-') {
        let tok = raw.trim();
        if tok.is_empty() {
            continue;
        }
        let is_cjk = tok.chars().any(|c| (c as u32) >= 0x3400);
        if tok.len() >= 2 || is_cjk {
            let escaped = tok.replace('"', "\"\"");
            terms.push(format!("\"{escaped}\""));
        }
        if terms.len() >= 10 {
            break;
        }
    }
    if terms.is_empty() {
        None
    } else {
        Some(terms.join(" OR "))
    }
}

fn query_memory_bm25(conn: &Connection, query: &str) -> HashMap<i64, f32> {
    let Some(fts_query) = build_memory_fts_query(query) else {
        return HashMap::new();
    };
    let mut map = HashMap::new();
    if let Ok(mut stmt) = conn.prepare(
        "SELECT rowid, bm25(memories_fts) FROM memories_fts
         WHERE memories_fts MATCH ?1 ORDER BY rank ASC LIMIT 50",
    ) {
        if let Ok(rows) = stmt.query_map(params![fts_query], |r| {
            Ok((r.get::<_, i64>(0)?, r.get::<_, f64>(1)?))
        }) {
            for r in rows.flatten() {
                map.insert(r.0, (-r.1).max(0.0) as f32);
            }
        }
    }
    map
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_mem_db(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("ane-mem-test-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir.join("memories.db")
    }

    #[test]
    fn remember_deduplicates_and_merges_tags() {
        let db = temp_mem_db("dedup");
        let store = MemoryStore::open(&db).unwrap();
        let (r1, c1) = store
            .remember_with_vector(
                "Use per_channel INT8 quantization on M4 ANE.",
                &[1.0, 0.0, 0.0, 0.0],
                &RememberOptions {
                    scope: "project:/repo".to_string(),
                    tags: vec!["ANE".to_string(), "quant".to_string()],
                    source: Some("antigravity".to_string()),
                },
            )
            .unwrap();
        assert!(c1);
        assert_eq!(r1.tags, vec!["ane", "quant"]);

        let (r2, c2) = store
            .remember_with_vector(
                "Use per_channel INT8 quantization on M4 ANE.",
                &[1.0, 0.0, 0.0, 0.0],
                &RememberOptions {
                    scope: "project:/repo".to_string(),
                    tags: vec!["quant".to_string(), "coreml".to_string()],
                    source: Some("codex".to_string()),
                },
            )
            .unwrap();
        assert!(!c2);
        assert_eq!(r1.id, r2.id);
        assert_eq!(r2.tags, vec!["ane", "coreml", "quant"]);
        assert_eq!(r2.source.as_deref(), Some("codex"));

        let stats = store.stats().unwrap();
        assert_eq!(stats.total_memories, 1);
        assert_eq!(stats.embedding_dim, 4);
        let _ = fs::remove_dir_all(db.parent().unwrap());
    }

    #[test]
    fn recall_filters_by_scope_tag_and_source_and_ranks_hybrids() {
        let db = temp_mem_db("recall");
        let store = MemoryStore::open(&db).unwrap();

        store
            .remember_with_vector(
                "Always pass --no-default-features to disable IOReport",
                &[0.9, 0.1, 0.0, 0.0],
                &RememberOptions {
                    scope: "global".to_string(),
                    tags: vec!["build".to_string()],
                    source: Some("codex".to_string()),
                },
            )
            .unwrap();
        store
            .remember_with_vector(
                "Use ModelScope mirror for BGE Chinese weights",
                &[0.0, 0.0, 1.0, 0.0],
                &RememberOptions {
                    scope: "project:/repo".to_string(),
                    tags: vec!["zh".to_string()],
                    source: Some("workbuddy".to_string()),
                },
            )
            .unwrap();

        let hits = store
            .recall_with_vector(
                "IOReport build flag",
                &[1.0, 0.0, 0.0, 0.0],
                None,
                &RecallOptions {
                    scopes: vec!["global".to_string()],
                    tags: vec!["build".to_string()],
                    source: Some("codex".to_string()),
                    top_k: 5,
                    use_rerank: false,
                },
            )
            .unwrap();
        assert_eq!(hits.len(), 1);
        assert!(hits[0].memory.content.contains("IOReport"));
        assert_eq!(hits[0].memory.access_count, 1);
        assert!(hits[0].score > 0.0 && hits[0].score <= 1.0);

        let all_hits = store
            .recall_with_vector(
                "ModelScope Chinese",
                &[0.0, 0.0, 1.0, 0.0],
                None,
                &RecallOptions {
                    scopes: Vec::new(),
                    tags: Vec::new(),
                    source: None,
                    top_k: 5,
                    use_rerank: false,
                },
            )
            .unwrap();
        assert_eq!(all_hits.len(), 2);
        assert!(all_hits[0].memory.content.contains("ModelScope"));

        let _ = fs::remove_dir_all(db.parent().unwrap());
    }

    #[test]
    fn forget_guards_against_unconfirmed_wipe_and_deletes_filtered() {
        let db = temp_mem_db("forget");
        let store = MemoryStore::open(&db).unwrap();

        let (r1, _) = store
            .remember_with_vector(
                "memory one",
                &[1.0, 0.0],
                &RememberOptions {
                    scope: "global".to_string(),
                    tags: vec!["keep".to_string()],
                    source: None,
                },
            )
            .unwrap();
        store
            .remember_with_vector(
                "memory two",
                &[0.0, 1.0],
                &RememberOptions {
                    scope: "project:/a".to_string(),
                    tags: vec!["drop".to_string()],
                    source: None,
                },
            )
            .unwrap();

        // Refuses accidental wipe-all.
        assert!(store.forget(&ForgetFilter::default()).is_err());

        // Delete by tag.
        let n = store
            .forget(&ForgetFilter {
                tag: Some("drop".to_string()),
                ..Default::default()
            })
            .unwrap();
        assert_eq!(n, 1);
        assert_eq!(store.stats().unwrap().total_memories, 1);

        // Delete by id.
        let n2 = store
            .forget(&ForgetFilter {
                id: Some(r1.id),
                ..Default::default()
            })
            .unwrap();
        assert_eq!(n2, 1);
        assert_eq!(store.stats().unwrap().total_memories, 0);

        let _ = fs::remove_dir_all(db.parent().unwrap());
    }

    #[test]
    fn find_near_duplicate_detects_high_cosine_in_same_scope_only() {
        let db = std::env::temp_dir()
            .join(format!("ane-mem-dup-{}", std::process::id()))
            .join("memories.db");
        let _ = fs::remove_dir_all(db.parent().unwrap());
        let store = MemoryStore::open(&db).unwrap();

        let (m1, _) = store
            .remember_with_vector(
                "Use 4D Conv2d on M4",
                &[1.0, 0.0, 0.0],
                &RememberOptions {
                    scope: "project:/a".to_string(),
                    tags: vec![],
                    source: Some("codex".to_string()),
                },
            )
            .unwrap();
        let (m2, _) = store
            .remember_with_vector(
                "On M4 prefer 4D Conv2d layout",
                &[0.99, 0.14, 0.0],
                &RememberOptions {
                    scope: "project:/a".to_string(),
                    tags: vec![],
                    source: Some("antigravity".to_string()),
                },
            )
            .unwrap();
        // Same vector in a different scope should not match.
        let (m3, _) = store
            .remember_with_vector(
                "Use 4D Conv2d on M4 in repo B",
                &[1.0, 0.0, 0.0],
                &RememberOptions {
                    scope: "project:/b".to_string(),
                    tags: vec![],
                    source: None,
                },
            )
            .unwrap();

        let dup = store
            .find_near_duplicate_in_scope("project:/a", &[0.99, 0.14, 0.0], m2.id, 0.94)
            .unwrap();
        assert!(dup.is_some());
        let (rec, sim) = dup.unwrap();
        assert_eq!(rec.id, m1.id);
        assert!(sim >= 0.94, "expected sim >= 0.94, got {sim}");

        let none_in_c = store
            .find_near_duplicate_in_scope("project:/b", &[1.0, 0.0, 0.0], m3.id, 0.94)
            .unwrap();
        assert!(none_in_c.is_none());

        let _ = fs::remove_dir_all(db.parent().unwrap());
    }
}
