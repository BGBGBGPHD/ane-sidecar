---
name: ane-sidecar
description: Local Apple Neural Engine hybrid semantic search, token-budget context packing, cross-agent shared semantic memory, similarity lookup, multimodal image search, and cross-encoder reranking via ane-sidecar MCP.
---

# ANE-Sidecar Local Semantic Retrieval & Shared Memory

Use the `ane-sidecar` MCP tools backed by the shared local ANE daemon (zero GPU contention, millisecond latency):

1. **Task-focused context bundle**: call `ane_pack_context(query, path?, max_tokens=4000, path_glob?, lang?, git_modified_only?, include_memories=true)` when gathering code context for a task; it merges adjacent spans, hydrates lines from disk, and stays inside your token budget.
2. **Conceptual or cross-file code lookup**: call `ane_search(query, path?, top_k=8, path_glob?, lang?, git_modified_only?, use_rerank=true)` instead of broad `grep` loops or reading whole files. Continue using `rg` when you already know an exact symbol name.
3. **Cross-agent shared memory (Antigravity, WorkBuddy, Codex)**:
   - Call `ane_remember(content, scope="project"|"global", tags?, source?)` to persist architecture decisions, debugging pitfalls, and user conventions in `~/.ane-sidecar/memories.db`.
   - Call `ane_recall(query, scope?, tags?, top_k=5)` before non-trivial tasks to reuse lessons saved by any agent.
   - Call `ane_forget(id?|scope?|tag?|older_than_days?)` to remove outdated entries.
4. **Find duplicate or similar implementations**: call `ane_find_similar(file, start_line, end_line, top_k=8, exclude_same_file?)`.
5. **Search local screenshots/diagrams**: call `ane_search_images(query, dir, top_k=5)` (lazily loads `CLIP-ViT-B/32` on ANE).
6. **Utilities**: `ane_rerank(query, documents, top_n?)`, `ane_index_path(path)`, `ane_status` (models, watched workspaces, index & memory stats), and `ane_audit` (`MLComputePlan`).
