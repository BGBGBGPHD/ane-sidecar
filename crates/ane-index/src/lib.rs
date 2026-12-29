//! Local hybrid RAG indexing backed by SQLite, FTS5 BM25, cosine vector search,
//! Reciprocal Rank Fusion (RRF), cross-encoder reranking, and filesystem watching.

pub mod chunker;
pub mod ivf;
pub mod memory;
pub mod packer;
pub mod store;
pub mod watcher;

pub use chunker::{chunk_text, collect_workspace_files, detect_language, CodeChunk};
pub use ivf::{IvfBuildConfig, IvfBuildStats, MmapIvfIndex};
pub use memory::{
    default_memory_db_path, ForgetFilter, MemoryRecallHit, MemoryRecord, MemoryStats, MemoryStore,
    RecallOptions, RememberOptions,
};
pub use packer::{estimate_tokens, pack_context, PackedContext, PackedSpan};
pub use store::{
    default_db_path_for_workspace, glob_matches, ivf_path_for_db, IndexStats, IndexStore,
    SearchFilters, SearchHit, SearchOptions,
};
pub use watcher::{spawn_watcher, WatcherHandle};
