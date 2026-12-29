# ANE-Sidecar Plugin Rules

When the `ane-sidecar` MCP tools are available:

- For conceptual, architectural, or cross-file code questions, prefer `ane_pack_context` (when gathering task context inside a token budget) or `ane_search` (with `path_glob`, `lang`, or `git_modified_only` filters) before running broad `grep` loops or reading full files.
- Keep using exact literal search (`rg`) when you already know an exact symbol name.
- Use `ane_recall` before non-trivial tasks to pull shared lessons saved by Antigravity, WorkBuddy, or Codex, and `ane_remember` to record durable decisions, pitfalls, or conventions worth reusing across sessions.
- Use `ane_find_similar` before adding new helpers to check whether similar logic already exists in the repository.
