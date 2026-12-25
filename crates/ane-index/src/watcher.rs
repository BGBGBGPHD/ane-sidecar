//! Debounced filesystem watcher for incremental index updates.

use std::collections::HashSet;
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result};
use notify::{Event, EventKind, RecommendedWatcher, RecursiveMode, Watcher};
use tokio::sync::mpsc;
use tokio::task::JoinHandle;
use tracing::{debug, info, warn};

use ane_engine::AneEmbedder;

use crate::chunker::should_skip_relative_path;
use crate::store::IndexStore;

/// Debounce window applied before flushing modified paths to the indexer.
const DEBOUNCE_WINDOW: Duration = Duration::from_millis(400);

/// Handle owning the active filesystem watcher and debounce background task.
///
/// Dropping this handle stops filesystem notifications; call [`WatcherHandle::stop`]
/// to immediately abort the background task as well.
pub struct WatcherHandle {
    _watcher: RecommendedWatcher,
    _task: JoinHandle<()>,
}

impl WatcherHandle {
    /// Stop watching and abort the background debounce task.
    pub fn stop(self) {
        self._task.abort();
        drop(self._watcher);
    }
}

/// Start a recursive, debounced (~400ms) filesystem watcher on `root`.
///
/// Relevant create/modify/remove events are coalesced and forwarded to
/// [`IndexStore::reindex_file`] on a blocking worker thread.
pub fn spawn_watcher(
    root: PathBuf,
    store: Arc<IndexStore>,
    embedder: Arc<AneEmbedder>,
) -> Result<WatcherHandle> {
    let watch_root = fs::canonicalize(&root).unwrap_or_else(|_| root.clone());
    let (tx, mut rx) = mpsc::unbounded_channel::<PathBuf>();

    let mut watcher = notify::recommended_watcher(move |res: notify::Result<Event>| match res {
        Ok(event) => {
            if matches!(event.kind, EventKind::Access(_)) {
                return;
            }
            for path in event.paths {
                let _ = tx.send(path);
            }
        }
        Err(err) => {
            warn!(error = %err, "filesystem watcher error");
        }
    })
    .context("failed to initialize filesystem watcher")?;

    watcher
        .watch(&watch_root, RecursiveMode::Recursive)
        .with_context(|| format!("failed to watch workspace {}", watch_root.display()))?;

    info!(root = %watch_root.display(), "started workspace filesystem watcher");

    let task_root = watch_root.clone();
    let task = tokio::spawn(async move {
        let mut pending: HashSet<PathBuf> = HashSet::new();

        loop {
            let Some(first) = rx.recv().await else {
                break;
            };
            if !should_ignore_watch_path(&task_root, &first) {
                pending.insert(first);
            }
            if pending.is_empty() {
                continue;
            }

            // Coalesce bursts of filesystem events inside a bounded debounce window.
            let deadline = tokio::time::Instant::now() + DEBOUNCE_WINDOW;
            loop {
                match tokio::time::timeout_at(deadline, rx.recv()).await {
                    Ok(Some(path)) => {
                        if !should_ignore_watch_path(&task_root, &path) {
                            pending.insert(path);
                        }
                    }
                    Ok(None) => {
                        flush_pending(&task_root, &store, &embedder, &mut pending).await;
                        return;
                    }
                    Err(_) => break,
                }
            }

            flush_pending(&task_root, &store, &embedder, &mut pending).await;
        }
    });

    Ok(WatcherHandle {
        _watcher: watcher,
        _task: task,
    })
}

async fn flush_pending(
    root: &Path,
    store: &Arc<IndexStore>,
    embedder: &Arc<AneEmbedder>,
    pending: &mut HashSet<PathBuf>,
) {
    let paths: Vec<PathBuf> = pending.drain().collect();
    for path in paths {
        let root_cloned = root.to_path_buf();
        let store_cloned = Arc::clone(store);
        let embedder_cloned = Arc::clone(embedder);
        let path_cloned = path.clone();

        let join_res = tokio::task::spawn_blocking(move || {
            store_cloned.reindex_file(&root_cloned, &path_cloned, &embedder_cloned)
        })
        .await;

        match join_res {
            Ok(Ok(true)) => {
                debug!(path = %path.display(), "incrementally reindexed changed file");
            }
            Ok(Ok(false)) => {}
            Ok(Err(err)) => {
                warn!(path = %path.display(), error = %err, "failed to reindex changed file");
            }
            Err(err) => {
                warn!(path = %path.display(), error = %err, "reindex blocking task panicked");
            }
        }
    }
}

/// Return `true` for ignored, hidden, database, lockfile, or binary paths relative to `root`.
pub(crate) fn should_ignore_watch_path(root: &Path, path: &Path) -> bool {
    if should_skip_relative_path(root, path) {
        return true;
    }

    let rel = path.strip_prefix(root).unwrap_or(path);
    for component in rel.components() {
        if let Component::Normal(os) = component {
            if let Some(name) = os.to_str() {
                if name.starts_with('.') {
                    return true;
                }
            }
        }
    }

    // Ignore SQLite sidecar WAL/SHM journal files if located outside `.ane-sidecar/`.
    if let Some(name) = rel.file_name().and_then(|n| n.to_str()) {
        if name.ends_with(".db-wal")
            || name.ends_with(".db-shm")
            || name.ends_with(".db-journal")
            || name.ends_with('~')
        {
            return true;
        }
    }

    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn watch_path_filter_skips_ignored_hidden_and_db_files() {
        let root = Path::new("/workspace");

        assert!(should_ignore_watch_path(
            root,
            Path::new("/workspace/.ane-sidecar/index.db")
        ));
        assert!(should_ignore_watch_path(
            root,
            Path::new("/workspace/.ane-sidecar/index.db-wal")
        ));
        assert!(should_ignore_watch_path(
            root,
            Path::new("/workspace/.git/HEAD")
        ));
        assert!(should_ignore_watch_path(
            root,
            Path::new("/workspace/target/debug/app")
        ));
        assert!(should_ignore_watch_path(
            root,
            Path::new("/workspace/node_modules/pkg/index.js")
        ));
        assert!(should_ignore_watch_path(
            root,
            Path::new("/workspace/.env.local")
        ));
        assert!(should_ignore_watch_path(
            root,
            Path::new("/workspace/custom.db-wal")
        ));
        assert!(should_ignore_watch_path(
            root,
            Path::new("/workspace/Cargo.lock")
        ));
        assert!(should_ignore_watch_path(
            root,
            Path::new("/workspace/src/main.rs~")
        ));

        assert!(!should_ignore_watch_path(
            root,
            Path::new("/workspace/src/main.rs")
        ));
        assert!(!should_ignore_watch_path(
            root,
            Path::new("/workspace/README.md")
        ));
    }
}
