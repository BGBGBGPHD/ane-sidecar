//! Local hybrid RAG indexing backed by SQLite, FTS5 BM25, cosine vector search,
//! Reciprocal Rank Fusion (RRF), cross-encoder reranking, and filesystem watching.

pub mod chunker;
pub mod ivf;
pub mod store;
pub mod watcher;

pub use chunker::{chunk_text, collect_workspace_files, detect_language, CodeChunk};
pub use ivf::{IvfBuildConfig, IvfBuildStats, MmapIvfIndex};
pub use store::{
    default_db_path_for_workspace, ivf_path_for_db, IndexStats, IndexStore, SearchHit,
    SearchOptions,
};
pub use watcher::{spawn_watcher, WatcherHandle};
