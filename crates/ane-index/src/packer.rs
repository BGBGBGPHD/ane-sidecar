//! Token-budget-aware context packer for agent MCP calls.
//!
//! Groups hits by file, merges overlapping or near-adjacent line intervals, refreshes code
//! spans from disk when available, and greedily packs the highest-scoring spans and optional
//! shared memories within a target token budget.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::memory::MemoryRecallHit;
use crate::store::SearchHit;

/// Maximum gap (in lines) between two hits in the same file to merge them into one span.
const MERGE_LINE_GAP: usize = 3;
/// Maximum fraction of `max_tokens` reserved for shared memories.
const MEMORY_BUDGET_FRACTION: f64 = 0.15;

/// Single merged contiguous code/text span included in a [`PackedContext`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PackedSpan {
    pub file_path: String,
    pub start_line: usize,
    pub end_line: usize,
    pub language: String,
    pub score: f32,
    pub tokens_est: usize,
    pub content: String,
}

/// Token-budgeted retrieval bundle formatted for direct agent consumption.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PackedContext {
    pub query: String,
    pub max_tokens: usize,
    pub total_tokens_est: usize,
    pub spans: Vec<PackedSpan>,
    pub memories: Vec<MemoryRecallHit>,
    pub packed_markdown: String,
}

/// Fast deterministic token estimate handling both CJK characters and ASCII/code text.
pub fn estimate_tokens(text: &str) -> usize {
    if text.is_empty() {
        return 0;
    }
    let mut cjk = 0usize;
    let mut other = 0usize;
    for ch in text.chars() {
        let code = ch as u32;
        if matches!(
            code,
            0x3040..=0x30FF | 0x3400..=0x4DBF | 0x4E00..=0x9FFF | 0xAC00..=0xD7AF | 0xF900..=0xFAFF
        ) {
            cjk += 1;
        } else {
            other += 1;
        }
    }
    let est = (cjk as f64 * 1.5 + other as f64 / 3.5).ceil() as usize;
    est.max(1)
}

#[derive(Debug, Clone)]
struct RawSpan {
    file_path: String,
    start_line: usize,
    end_line: usize,
    language: String,
    score: f32,
    snippets: Vec<String>,
}

/// Merge overlapping/adjacent search hits, hydrate spans from `workspace_root`, and pack
/// code spans + optional memories strictly inside `max_tokens`.
pub fn pack_context(
    query: &str,
    workspace_root: &Path,
    hits: &[SearchHit],
    memories: Vec<MemoryRecallHit>,
    max_tokens: usize,
) -> PackedContext {
    let budget = max_tokens.max(1);

    // Reserve up to 15% of budget for shared memories when present.
    let mem_budget = if memories.is_empty() {
        0
    } else {
        ((budget as f64) * MEMORY_BUDGET_FRACTION).round() as usize
    };
    let mut packed_memories = Vec::new();
    let mut mem_tokens_used = 0usize;
    for mem in memories {
        let line = format!("- [{}] {}", mem.memory.scope, mem.memory.content);
        let tok = estimate_tokens(&line) + 1;
        if mem_tokens_used + tok <= mem_budget {
            mem_tokens_used += tok;
            packed_memories.push(mem);
        }
    }

    // Group hits by file and merge overlapping / near-adjacent intervals.
    let mut by_file: BTreeMap<&str, Vec<&SearchHit>> = BTreeMap::new();
    for hit in hits {
        by_file.entry(hit.file_path.as_str()).or_default().push(hit);
    }

    let mut merged: Vec<RawSpan> = Vec::new();
    for (file_path, mut group) in by_file {
        group.sort_by_key(|h| (h.start_line, h.end_line));
        let mut current: Option<RawSpan> = None;
        for h in group {
            match current.as_mut() {
                Some(cur) if h.start_line <= cur.end_line.saturating_add(MERGE_LINE_GAP) => {
                    cur.end_line = cur.end_line.max(h.end_line);
                    cur.score = cur.score.max(h.score);
                    if !cur.snippets.contains(&h.snippet) {
                        cur.snippets.push(h.snippet.clone());
                    }
                }
                _ => {
                    if let Some(prev) = current.take() {
                        merged.push(prev);
                    }
                    current = Some(RawSpan {
                        file_path: file_path.to_string(),
                        start_line: h.start_line.max(1),
                        end_line: h.end_line.max(h.start_line.max(1)),
                        language: h.language.clone(),
                        score: h.score,
                        snippets: vec![h.snippet.clone()],
                    });
                }
            }
        }
        if let Some(prev) = current {
            merged.push(prev);
        }
    }

    // Highest-scoring merged spans go first.
    merged.sort_by(|a, b| b.score.total_cmp(&a.score));

    let code_budget = budget.saturating_sub(mem_tokens_used);
    let mut used_code_tokens = 0usize;
    let mut spans: Vec<PackedSpan> = Vec::new();

    for raw in merged {
        let content = hydrate_span_from_disk(workspace_root, &raw)
            .unwrap_or_else(|| raw.snippets.join("\n...\n"));
        let header = format!(
            "### {}:{}–{} (score={:.3})\n```{}\n",
            raw.file_path, raw.start_line, raw.end_line, raw.score, raw.language
        );
        let footer = "\n```\n";
        let overhead = estimate_tokens(&header) + estimate_tokens(footer);
        let content_tokens = estimate_tokens(&content);
        let total = overhead + content_tokens;

        if used_code_tokens + total <= code_budget {
            used_code_tokens += total;
            spans.push(PackedSpan {
                file_path: raw.file_path,
                start_line: raw.start_line,
                end_line: raw.end_line,
                language: raw.language,
                score: raw.score,
                tokens_est: total,
                content,
            });
        } else if spans.is_empty() && code_budget > overhead {
            // Ensure at least the top span is included (clipped to fit the budget).
            let allow_content = code_budget.saturating_sub(overhead);
            let clipped = clip_to_tokens(&content, allow_content);
            let clipped_tok = overhead + estimate_tokens(&clipped);
            if clipped_tok <= code_budget {
                used_code_tokens += clipped_tok;
                spans.push(PackedSpan {
                    file_path: raw.file_path,
                    start_line: raw.start_line,
                    end_line: raw.end_line,
                    language: raw.language,
                    score: raw.score,
                    tokens_est: clipped_tok,
                    content: clipped,
                });
            }
            break;
        }
    }

    let mut md = String::new();
    if !packed_memories.is_empty() {
        md.push_str("### Shared Memories\n");
        for m in &packed_memories {
            let tag_str = if m.memory.tags.is_empty() {
                String::new()
            } else {
                format!(" [{}]", m.memory.tags.join(", "))
            };
            md.push_str(&format!(
                "- ({}{}) {}\n",
                m.memory.scope, tag_str, m.memory.content
            ));
        }
        md.push('\n');
    }
    for s in &spans {
        md.push_str(&format!(
            "### {}:{}–{} (score={:.3})\n```{}\n{}\n```\n\n",
            s.file_path, s.start_line, s.end_line, s.score, s.language, s.content
        ));
    }

    let total_tokens_est = used_code_tokens + mem_tokens_used;
    PackedContext {
        query: query.to_string(),
        max_tokens: budget,
        total_tokens_est,
        spans,
        memories: packed_memories,
        packed_markdown: md.trim_end().to_string(),
    }
}

fn hydrate_span_from_disk(workspace_root: &Path, span: &RawSpan) -> Option<String> {
    let canon_root = fs::canonicalize(workspace_root).ok()?;
    let full = canon_root.join(&span.file_path);
    let canon_file = fs::canonicalize(&full).ok()?;
    if !canon_file.starts_with(&canon_root) {
        return None;
    }
    let text = fs::read_to_string(canon_file).ok()?;
    let lines: Vec<&str> = text.lines().collect();
    if lines.is_empty() {
        return None;
    }
    let start_idx = span.start_line.saturating_sub(1).min(lines.len() - 1);
    let end_idx = span.end_line.min(lines.len());
    if start_idx >= end_idx {
        return None;
    }
    Some(lines[start_idx..end_idx].join("\n"))
}

const TRUNCATED_LINE_MARKER: &str = "\n// ... (truncated)";
const TRUNCATED_INLINE_MARKER: &str = " ... (truncated)";

fn clip_to_tokens(content: &str, max_tokens: usize) -> String {
    if max_tokens == 0 {
        return String::new();
    }
    let mut out = String::new();
    let mut used = 0usize;
    let mut truncated = false;
    let marker_tokens = estimate_tokens(TRUNCATED_LINE_MARKER) + 1;
    let line_budget = max_tokens.saturating_sub(marker_tokens);

    for line in content.lines() {
        let tok = estimate_tokens(line) + 1;
        if !out.is_empty() && used + tok > line_budget {
            truncated = true;
            break;
        }
        if !out.is_empty() {
            out.push('\n');
        }
        if used + tok > line_budget {
            let inline_marker_tok = estimate_tokens(TRUNCATED_INLINE_MARKER);
            let avail_tokens = max_tokens.saturating_sub(inline_marker_tok);
            let max_chars = avail_tokens.saturating_mul(3);
            let partial: String = line.chars().take(max_chars).collect();
            out.push_str(&partial);
            if avail_tokens > 0 && line.chars().count() > max_chars {
                out.push_str(TRUNCATED_INLINE_MARKER);
            }
            return out;
        }
        out.push_str(line);
        used += tok;
    }
    if truncated && used + marker_tokens <= max_tokens {
        out.push_str(TRUNCATED_LINE_MARKER);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::MemoryRecord;

    fn sample_hit(file: &str, start: usize, end: usize, score: f32, snippet: &str) -> SearchHit {
        SearchHit {
            file_path: file.to_string(),
            start_line: start,
            end_line: end,
            language: "rust".to_string(),
            snippet: snippet.to_string(),
            vector_score: score,
            bm25_score: None,
            rrf_score: score,
            rerank_score: None,
            score,
        }
    }

    #[test]
    fn estimate_tokens_handles_ascii_and_cjk() {
        assert_eq!(estimate_tokens(""), 0);
        let en = estimate_tokens("pub fn hello_world() -> usize { 42 }");
        let zh = estimate_tokens("苹果神经引擎本地向量检索服务");
        assert!((8..=20).contains(&en), "unexpected en est: {en}");
        assert!((15..=30).contains(&zh), "unexpected zh est: {zh}");
    }

    #[test]
    fn pack_context_merges_adjacent_spans_hydrates_disk_and_respects_budget() {
        let dir = std::env::temp_dir().join(format!("ane-pack-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let file = dir.join("lib.rs");
        let lines: Vec<String> = (1..=40).map(|i| format!("let line_{i} = {i};")).collect();
        fs::write(&file, lines.join("\n")).unwrap();

        let hits = vec![
            sample_hit("lib.rs", 2, 6, 0.95, "old snippet 1"),
            sample_hit("lib.rs", 8, 12, 0.80, "old snippet 2"),
            sample_hit("other.rs", 1, 5, 0.50, &"x".repeat(400)),
        ];
        let memories = vec![MemoryRecallHit {
            memory: MemoryRecord {
                id: 1,
                content: "Prefer 4D Conv2d models on M4".to_string(),
                scope: "global".to_string(),
                tags: vec!["ane".to_string()],
                source: Some("codex".to_string()),
                created_at: 0,
                updated_at: 0,
                access_count: 1,
            },
            vector_score: 0.9,
            bm25_score: None,
            recency_score: 1.0,
            rerank_score: None,
            score: 0.95,
        }];

        let packed = pack_context("line_5", &dir, &hits, memories, 180);
        assert!(
            packed.total_tokens_est <= 180,
            "exceeded budget: {} > 180",
            packed.total_tokens_est
        );
        assert_eq!(packed.spans.len(), 1);
        assert_eq!(packed.spans[0].start_line, 2);
        assert_eq!(packed.spans[0].end_line, 12);
        assert!(packed.spans[0].content.contains("let line_7 = 7;"));
        assert!(packed.packed_markdown.contains("lib.rs:2–12"));
        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn hydrate_span_rejects_symlink_outside_workspace() {
        let base = std::env::temp_dir().join(format!("ane-pack-sym-{}", std::process::id()));
        let ws = base.join("ws");
        let outside = base.join("outside");
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&ws).unwrap();
        fs::create_dir_all(&outside).unwrap();
        let secret = outside.join("secret.txt");
        fs::write(&secret, "TOP_SECRET_LINE").unwrap();
        std::os::unix::fs::symlink(&secret, ws.join("escape.rs")).unwrap();

        let span = RawSpan {
            file_path: "escape.rs".to_string(),
            start_line: 1,
            end_line: 1,
            language: "rust".to_string(),
            score: 0.9,
            snippets: vec!["fallback".to_string()],
        };
        assert!(hydrate_span_from_disk(&ws, &span).is_none());
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn clip_to_tokens_appends_truncation_marker() {
        let long: String = (1..=60)
            .map(|i| format!("let variable_{i} = \"value_{i}\";"))
            .collect::<Vec<_>>()
            .join("\n");
        let clipped = clip_to_tokens(&long, 40);
        assert!(
            clipped.contains("(truncated)"),
            "expected truncation marker in: {clipped}"
        );
        assert!(
            estimate_tokens(&clipped) <= 40,
            "exceeded token cap: {}",
            estimate_tokens(&clipped)
        );
    }
}
