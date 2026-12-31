//! `ane-sidecar` CLI: OpenAI-compatible HTTP server, MCP stdio server, local hybrid
//! code search, `MLComputePlan` auditing, and ANE vs GPU vs CPU benchmarking.

use std::fs;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{bail, ensure, Context, Result};
use clap::{Parser, Subcommand, ValueEnum};
use serde::Serialize;
use serde_json::{json, Map, Value};
use tracing::{info, warn};
use tracing_subscriber::EnvFilter;

use ane_coreml::{
    audit_model_function, default_cache_dir, default_pool_size, detect_chip_profile,
    sample_gpu_telemetry, ChipProfile, ComputePlanReport, ComputeTarget, CoreMLModel, GpuSnapshot,
    PowerSampler, DEFAULT_INPUT_IDS_NAME,
};
use ane_engine::{
    default_hf_endpoint, default_model_base_url, default_models_dir, list_local_models,
    list_models_in_dir, model_catalog, pull_model, resolve_model_dir, scan_models_in_dir,
    AneClipEngine, AneEmbedder, AneReranker, ModelCatalogEntry, ModelKind, ModelManifest,
    PullOptions, StatefulAneEmbedder,
};
use ane_index::{spawn_watcher, IndexStore, SearchOptions};
use ane_server::{
    bind_daemon_socket, default_daemon_meta_path, default_daemon_socket_path, read_daemon_metadata,
    run_mcp_stdio, run_mcp_uds_proxy, send_uds_register_workspace, serve_http, serve_mcp_uds,
    write_daemon_metadata, AppState, DaemonMetadata,
};

const DEFAULT_EMBED_MODEL: &str = "bge-small-en-v1.5";
const PREFERRED_4D_EMBED_MODEL: &str = "bge-small-en-v1.5-ane4d";
const DEFAULT_RERANK_MODEL: &str = "ms-marco-minilm-l6";
const PREFERRED_4D_RERANK_MODEL: &str = "ms-marco-minilm-l6-ane4d";

#[derive(Debug, Parser)]
#[command(
    name = "ane-sidecar",
    version,
    about = "Apple Neural Engine embedding, reranking, hybrid search, OpenAI API, and MCP sidecar"
)]
struct Cli {
    /// Override the default local models directory (same effect as ANE_SIDECAR_MODEL_DIR).
    #[arg(long, global = true)]
    model_dir: Option<PathBuf>,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum McpClient {
    #[value(name = "claude-code", alias = "claude")]
    ClaudeCode,
    Cursor,
    Codex,
    Trae,
    #[value(name = "antigravity", alias = "agy")]
    Antigravity,
    #[value(name = "workbuddy", alias = "wb")]
    Workbuddy,
    #[value(name = "vscode", alias = "vs-code")]
    Vscode,
    All,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum SkillClient {
    #[value(name = "antigravity", alias = "agy")]
    Antigravity,
    #[value(name = "workbuddy", alias = "wb")]
    Workbuddy,
    Codex,
    All,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// One-command quickstart: pull starter 4D ANE models if missing, index & serve locally.
    Up {
        /// Workspace directory to index and watch (defaults to current directory unless in $HOME or /; pass --no-watch to skip).
        workspace: Option<PathBuf>,
        /// Use Chinese 4D retrieval stack (`bge-small-zh-v1.5-ane4d` + `bge-reranker-base-ane4d`).
        #[arg(long)]
        zh: bool,
        /// Use compact W8A16 INT8 English embedder (`bge-small-en-v1.5-int8`, ~35 MB).
        #[arg(long)]
        int8: bool,
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        #[arg(long, default_value_t = 8765)]
        port: u16,
        /// Fail instead of downloading missing models.
        #[arg(long)]
        no_pull: bool,
        /// Disable cross-encoder reranking.
        #[arg(long)]
        no_rerank: bool,
        /// Skip indexing and watching the workspace directory.
        #[arg(long)]
        no_watch: bool,
        /// Open the local web dashboard in your default browser once ready.
        #[arg(long)]
        open: bool,
        /// Enable foreground-safe adaptive throttling under GPU/thermal load.
        #[arg(long, env = "ANE_SIDECAR_INTERACTIVE")]
        interactive: bool,
    },

    /// Run the OpenAI-compatible HTTP server (/v1/embeddings, /v1/rerank, /v1/ane/audit, ...).
    Serve {
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        #[arg(long, default_value_t = 8765)]
        port: u16,
        /// Embedding model [default: auto-prefer bge-small-en-v1.5-ane4d if installed, else bge-small-en-v1.5].
        #[arg(long)]
        embed_model: Option<String>,
        /// Reranker model [default: auto-prefer ms-marco-minilm-l6-ane4d if installed, else ms-marco-minilm-l6]; pass empty string to disable.
        #[arg(long)]
        rerank_model: Option<String>,
        #[arg(long, default_value = "ane")]
        compute: String,
        #[arg(long)]
        watch: Option<PathBuf>,
        /// Allow workspace root paths for MCP HTTP/tool access (repeatable).
        #[arg(long = "allow-root")]
        allow_root: Vec<PathBuf>,
        /// Enable the HTTP /mcp JSON-RPC endpoint (disabled by default; requires --auth-token).
        #[arg(long)]
        enable_http_mcp: bool,
        /// Bearer token required for HTTP /mcp requests (or set ANE_SIDECAR_API_TOKEN).
        #[arg(long, env = "ANE_SIDECAR_API_TOKEN")]
        auth_token: Option<String>,
        /// Enable foreground-safe adaptive throttling (shrinks batches & paces under GPU/thermal load).
        #[arg(long, env = "ANE_SIDECAR_INTERACTIVE")]
        interactive: bool,
        /// Worker thread QoS class: default, utility, or background (defaults to utility when --interactive).
        #[arg(long, env = "ANE_SIDECAR_QOS")]
        qos: Option<String>,
        /// Custom Unix domain socket path for the shared MCP daemon.
        #[arg(long, env = "ANE_SIDECAR_DAEMON_SOCK")]
        daemon_sock: Option<PathBuf>,
        /// Disable binding the shared MCP Unix domain socket.
        #[arg(long)]
        no_daemon_sock: bool,
        /// Internal flag used when auto-spawned by `ane-sidecar mcp` (falls back to port 0 if 8765 is busy).
        #[arg(long, hide = true)]
        daemon_auto: bool,
    },

    /// Run the MCP JSON-RPC 2.0 server over stdin/stdout (logs go to stderr only).
    Mcp {
        #[arg(long, default_value = ".")]
        workspace: Option<PathBuf>,
        /// Embedding model [default: auto-prefer bge-small-en-v1.5-ane4d if installed, else bge-small-en-v1.5].
        #[arg(long)]
        embed_model: Option<String>,
        /// Reranker model [default: auto-prefer ms-marco-minilm-l6-ane4d if installed, else ms-marco-minilm-l6]; pass empty string to disable.
        #[arg(long)]
        rerank_model: Option<String>,
        #[arg(long, default_value = "ane")]
        compute: String,
        /// Allow additional workspace root paths for MCP tool access (repeatable).
        #[arg(long = "allow-root")]
        allow_root: Vec<PathBuf>,
        /// Run an isolated in-process MCP server instead of proxying to the shared daemon.
        #[arg(long, env = "ANE_SIDECAR_MCP_STANDALONE")]
        standalone: bool,
        /// Custom Unix domain socket path for the shared MCP daemon.
        #[arg(long, env = "ANE_SIDECAR_DAEMON_SOCK")]
        daemon_sock: Option<PathBuf>,
    },

    /// Incrementally index a local workspace directory on the Apple Neural Engine.
    Index {
        path: PathBuf,
        /// Embedding model [default: auto-prefer bge-small-en-v1.5-ane4d if installed, else bge-small-en-v1.5].
        #[arg(long)]
        model: Option<String>,
        #[arg(long, default_value = "ane")]
        compute: String,
    },

    /// Hybrid semantic + BM25 + ANE rerank search over an indexed workspace.
    Search {
        query: String,
        #[arg(long, default_value = ".")]
        path: PathBuf,
        #[arg(long, default_value_t = 8)]
        top_k: usize,
        /// Embedding model [default: auto-prefer bge-small-en-v1.5-ane4d if installed, else bge-small-en-v1.5].
        #[arg(long)]
        model: Option<String>,
        /// Reranker model [default: auto-prefer ms-marco-minilm-l6-ane4d if installed, else ms-marco-minilm-l6].
        #[arg(long)]
        rerank_model: Option<String>,
        #[arg(long)]
        no_rerank: bool,
        #[arg(long, default_value = "ane")]
        compute: String,
        #[arg(long)]
        json: bool,
    },

    /// Generate embeddings for one or more texts.
    Embed {
        #[arg(required = true)]
        text: Vec<String>,
        #[arg(long, default_value = DEFAULT_EMBED_MODEL)]
        model: String,
        #[arg(long, default_value = "ane")]
        compute: String,
        #[arg(long)]
        json: bool,
    },

    /// Rerank candidate documents against a query.
    Rerank {
        #[arg(long)]
        query: String,
        #[arg(required = true)]
        doc: Vec<String>,
        #[arg(long, default_value = DEFAULT_RERANK_MODEL)]
        model: String,
        #[arg(long)]
        top_n: Option<usize>,
        #[arg(long, default_value = "ane")]
        compute: String,
        #[arg(long)]
        json: bool,
    },

    /// Run Apple MLComputePlan device-placement audit for a model.
    Audit {
        #[arg(long, default_value = DEFAULT_EMBED_MODEL)]
        model: String,
        #[arg(long, default_value = "ane")]
        compute: String,
        #[arg(long)]
        json: bool,
    },

    /// Benchmark raw CoreML inference latency, throughput, GPU power/util, and ANE op %.
    Bench {
        #[arg(long, default_value = DEFAULT_EMBED_MODEL)]
        model: String,
        /// Benchmark mode: "single" (default) or "h2h" (alternating ANE/GPU/CPU suite).
        #[arg(long, default_value = "single")]
        suite: String,
        /// Number of alternating interleaved rounds for `--suite h2h`.
        #[arg(long, default_value_t = 15)]
        rounds: usize,
        /// Optional path to write JSON benchmark output (never contains home directory paths).
        #[arg(long)]
        out: Option<PathBuf>,
        #[arg(long, default_value_t = 200)]
        iters: usize,
        #[arg(long, default_value_t = 10)]
        warmup: usize,
        #[arg(long, default_value_t = 128)]
        seq_len: usize,
        #[arg(long, default_value_t = 1)]
        batch_size: usize,
        #[arg(long, default_value_t = 1)]
        workers: usize,
        #[arg(long, default_value = "ane")]
        compute: String,
        #[arg(long)]
        compare_devices: bool,
        #[arg(long)]
        duration_secs: Option<f64>,
        #[arg(long)]
        json: bool,
    },

    /// Download and install a pre-converted ANE model bundle without Python.
    Pull {
        /// Model preset name (see `ane-sidecar models catalog`).
        model: String,
        /// Override tarball URL directly instead of resolving from Hugging Face.
        #[arg(long)]
        url: Option<String>,
        /// Override Hugging Face repository (`org/repo`); default pulls from GitHub Releases `models-v1` (or `ANE_SIDECAR_MODEL_BASE_URL`).
        #[arg(long)]
        repo: Option<String>,
        /// Expected SHA-256 hex digest for bundle verification.
        #[arg(long)]
        sha256: Option<String>,
        /// Re-download and replace an already installed model.
        #[arg(long)]
        force: bool,
        /// Allow downloading bundles without SHA-256 verification.
        #[arg(long)]
        allow_unverified: bool,
    },

    /// Run Apple Silicon readiness diagnostics (chip, cache, power, GPU telemetry, model audits).
    Doctor {
        #[arg(long)]
        json: bool,
    },

    /// Live terminal monitor for GPU power, utilization, unified memory, models, and server stats.
    Top {
        #[arg(long, default_value = "http://127.0.0.1:8765")]
        url: String,
        #[arg(long, default_value_t = 1000)]
        interval_ms: u64,
        #[arg(long)]
        once: bool,
    },

    /// Print or write MCP server configuration for Claude Code, Cursor, Codex, Trae, Antigravity, WorkBuddy, VS Code, or all detected clients.
    InstallMcp {
        #[arg(long, value_enum)]
        client: McpClient,
        #[arg(long)]
        workspace: Option<PathBuf>,
        #[arg(long)]
        dry_run: bool,
    },

    /// Install the ane-sidecar agent skill (`SKILL.md`) for Antigravity, WorkBuddy, Codex, or all detected clients.
    InstallSkill {
        #[arg(long, value_enum)]
        client: SkillClient,
        #[arg(long)]
        dry_run: bool,
    },

    /// Install the native Antigravity plugin bundle (MCP + Skill + Rules + SessionStart hook) to ~/.gemini/config/plugins/ane-sidecar/.
    InstallPlugin {
        #[arg(long)]
        workspace: Option<PathBuf>,
        #[arg(long)]
        dry_run: bool,
    },

    /// Embed an image file on the Apple Neural Engine using CLIP.
    EmbedImage {
        path: PathBuf,
        #[arg(long, default_value = "clip-vit-base-patch32")]
        model: String,
        #[arg(long, default_value = "ane")]
        compute: String,
        #[arg(long)]
        json: bool,
    },

    /// Semantic image search over a directory using CLIP on the Apple Neural Engine.
    SearchImages {
        dir: PathBuf,
        query: String,
        #[arg(long, default_value_t = 5)]
        top_k: usize,
        #[arg(long, default_value = "clip-vit-base-patch32")]
        model: String,
        #[arg(long, default_value = "ane")]
        compute: String,
        #[arg(long)]
        json: bool,
    },

    /// Manage the shared background `ane-sidecar` daemon (status, stop, restart).
    Daemon {
        #[command(subcommand)]
        action: DaemonAction,
    },

    /// Register a workspace directory with the running shared daemon over UDS (zero-Python hook helper).
    RegisterWorkspace {
        /// Workspace directory path to register and watch.
        path: PathBuf,
        #[arg(long, env = "ANE_SIDECAR_DAEMON_SOCK")]
        daemon_sock: Option<PathBuf>,
        #[arg(long)]
        no_watch: bool,
        #[arg(long)]
        ensure_daemon: bool,
        /// Exit 0 silently if no daemon is running and --ensure-daemon is not set.
        #[arg(long)]
        quiet: bool,
    },

    /// Inspect locally installed ANE models.
    Models {
        #[command(subcommand)]
        action: ModelsAction,
    },
}

#[derive(Debug, Subcommand)]
enum DaemonAction {
    /// Show shared daemon status, PID, socket path, and actual HTTP/Dashboard URL.
    Status {
        #[arg(long, env = "ANE_SIDECAR_DAEMON_SOCK")]
        daemon_sock: Option<PathBuf>,
        #[arg(long)]
        json: bool,
    },
    /// Stop the running shared daemon gracefully (SIGTERM).
    Stop {
        #[arg(long, env = "ANE_SIDECAR_DAEMON_SOCK")]
        daemon_sock: Option<PathBuf>,
    },
    /// Restart the shared daemon (optionally switching models).
    Restart {
        #[arg(long, env = "ANE_SIDECAR_DAEMON_SOCK")]
        daemon_sock: Option<PathBuf>,
        #[arg(long)]
        embed_model: Option<String>,
        #[arg(long)]
        rerank_model: Option<String>,
        #[arg(long, default_value = "ane")]
        compute: String,
    },
}

#[derive(Debug, Subcommand)]
enum ModelsAction {
    /// List locally installed models and their manifest metadata.
    List {
        #[arg(long)]
        json: bool,
    },
    /// Show the built-in catalog of supported pre-converted ANE models.
    Catalog {
        #[arg(long)]
        json: bool,
    },
}

fn init_tracing() {
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));
    // CRITICAL: Always log to stderr so stdout remains clean for MCP JSON-RPC and `--json` output.
    let _ = tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_writer(std::io::stderr)
        .with_target(false)
        .try_init();
}

fn has_manifest_file(dir: &Path) -> bool {
    dir.join("model_manifest.json").is_file() || dir.join("manifest.json").is_file()
}

fn resolve_model_with_dir(model_name: &str, model_dir: Option<&Path>) -> Result<PathBuf> {
    if let Some(root) = model_dir {
        let trimmed = model_name.trim();
        ensure!(!trimmed.is_empty(), "model name or path cannot be empty");

        let direct = Path::new(trimmed);
        if direct.is_dir() && has_manifest_file(direct) {
            return Ok(fs::canonicalize(direct).unwrap_or_else(|_| direct.to_path_buf()));
        }

        let candidate = root.join(trimmed);
        if candidate.is_dir() && has_manifest_file(&candidate) {
            return Ok(fs::canonicalize(&candidate).unwrap_or(candidate));
        }

        let sanitized = root.join(trimmed.replace('/', "--"));
        if sanitized.is_dir() && has_manifest_file(&sanitized) {
            return Ok(fs::canonicalize(&sanitized).unwrap_or(sanitized));
        }

        let target_lower = trimmed.to_ascii_lowercase();
        for (dir, manifest) in list_models_in_dir(root)? {
            if manifest.name.to_ascii_lowercase() == target_lower
                || manifest.hf_id.to_ascii_lowercase() == target_lower
            {
                return Ok(dir);
            }
        }
    }
    resolve_model_dir(model_name)
}

fn list_models_with_dir(model_dir: Option<&Path>) -> Result<Vec<(PathBuf, ModelManifest)>> {
    match model_dir {
        Some(root) => list_models_in_dir(root),
        None => list_local_models(),
    }
}

fn try_attach_short_router(
    stateful: StatefulAneEmbedder,
    target: ComputeTarget,
    model_dir: Option<&Path>,
) -> StatefulAneEmbedder {
    let disabled = std::env::var("ANE_SIDECAR_DISABLE_SHORT_ROUTER")
        .ok()
        .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"));
    if disabled {
        info!(
            stateful_model = %stateful.manifest().name,
            "short-text fast-path router disabled via ANE_SIDECAR_DISABLE_SHORT_ROUTER"
        );
        return stateful;
    }

    let candidates = match list_models_with_dir(model_dir) {
        Ok(models) => models,
        Err(err) => {
            warn!(error = %err, "failed to scan local models for short-text router");
            return stateful;
        }
    };

    let mut best: Option<(usize, String, PathBuf)> = None;
    for (dir, manifest) in candidates {
        if StatefulAneEmbedder::is_stateful_manifest(&dir) {
            continue;
        }
        if let Ok(short_max) =
            StatefulAneEmbedder::check_short_router_compat(stateful.manifest(), &manifest)
        {
            let replace = match &best {
                None => true,
                Some((best_max, best_name, _)) => {
                    short_max > *best_max || (short_max == *best_max && manifest.name < *best_name)
                }
            };
            if replace {
                best = Some((short_max, manifest.name, dir));
            }
        }
    }

    let Some((short_max, short_name, best_dir)) = best else {
        return stateful;
    };

    let short = match AneEmbedder::load(&best_dir, target) {
        Ok(short) => Arc::new(short),
        Err(err) => {
            warn!(
                stateful_model = %stateful.manifest().name,
                short_router_model = %short_name,
                error = %err,
                "failed to load short-text router; using stateful model for all lengths"
            );
            return stateful;
        }
    };

    let mut stateful = stateful;
    let stateful_name = stateful.manifest().name.clone();
    match stateful.attach_short_router(short) {
        Ok(()) => {
            info!(
                stateful_model = %stateful_name,
                short_router_model = %short_name,
                max_tokens = short_max,
                "attached short-text fast-path router to stateful embedder"
            );
        }
        Err(err) => {
            warn!(
                stateful_model = %stateful_name,
                short_router_model = %short_name,
                error = %err,
                "failed to attach short-text router; continuing without it"
            );
        }
    }
    stateful
}

fn load_embedder(
    model_name: &str,
    target: ComputeTarget,
    model_dir: Option<&Path>,
) -> Result<Arc<AneEmbedder>> {
    let dir = resolve_model_with_dir(model_name, model_dir)?;
    let embedder = AneEmbedder::load(&dir, target)?;
    Ok(Arc::new(embedder))
}

fn try_load_reranker(
    model_name: Option<&str>,
    target: ComputeTarget,
    model_dir: Option<&Path>,
) -> Option<Arc<AneReranker>> {
    let name = model_name?.trim();
    if name.is_empty() {
        return None;
    }
    match resolve_model_with_dir(name, model_dir).and_then(|dir| AneReranker::load(&dir, target)) {
        Ok(reranker) => Some(Arc::new(reranker)),
        Err(err) => {
            warn!(
                model = name,
                error = %err,
                "reranker model unavailable; continuing without reranking"
            );
            None
        }
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    init_tracing();
    let cli = Cli::parse();
    let model_dir = cli.model_dir.as_deref();

    match cli.command {
        Commands::Up {
            workspace,
            zh,
            int8,
            host,
            port,
            no_pull,
            no_rerank,
            no_watch,
            open,
            interactive,
        } => {
            cmd_up(
                workspace,
                zh,
                int8,
                host,
                port,
                no_pull,
                no_rerank,
                no_watch,
                open,
                interactive,
                model_dir,
            )
            .await
        }

        Commands::Serve {
            host,
            port,
            embed_model,
            rerank_model,
            compute,
            watch,
            allow_root,
            enable_http_mcp,
            auth_token,
            interactive,
            qos,
            daemon_sock,
            no_daemon_sock,
            daemon_auto,
        } => {
            cmd_serve(
                ServeOptions {
                    host,
                    port,
                    embed_model,
                    rerank_model,
                    compute,
                    watch,
                    allow_root,
                    enable_http_mcp,
                    auth_token,
                    interactive,
                    qos,
                    daemon_sock,
                    no_daemon_sock,
                    daemon_auto,
                    print_banner: false,
                    open_browser: false,
                },
                model_dir,
            )
            .await
        }

        Commands::Mcp {
            workspace,
            embed_model,
            rerank_model,
            compute,
            allow_root,
            standalone,
            daemon_sock,
        } => {
            cmd_mcp(
                workspace,
                embed_model,
                rerank_model,
                compute,
                allow_root,
                standalone,
                daemon_sock,
                model_dir,
            )
            .await
        }

        Commands::Index {
            path,
            model,
            compute,
        } => cmd_index(path, model, compute, model_dir),

        Commands::Search {
            query,
            path,
            top_k,
            model,
            rerank_model,
            no_rerank,
            compute,
            json: as_json,
        } => cmd_search(
            query,
            path,
            top_k,
            model,
            rerank_model,
            no_rerank,
            compute,
            as_json,
            model_dir,
        ),

        Commands::Embed {
            text,
            model,
            compute,
            json: as_json,
        } => cmd_embed(text, model, compute, as_json, model_dir),

        Commands::Rerank {
            query,
            doc,
            model,
            top_n,
            compute,
            json: as_json,
        } => cmd_rerank(query, doc, model, top_n, compute, as_json, model_dir),

        Commands::Audit {
            model,
            compute,
            json: as_json,
        } => cmd_audit(model, compute, as_json, model_dir),

        Commands::Bench {
            model,
            suite,
            rounds,
            out,
            iters,
            warmup,
            seq_len,
            batch_size,
            workers,
            compute,
            compare_devices,
            duration_secs,
            json: as_json,
        } => cmd_bench(
            model,
            suite,
            rounds,
            out,
            iters,
            warmup,
            seq_len,
            batch_size,
            workers,
            compute,
            compare_devices,
            duration_secs,
            as_json,
            model_dir,
        ),

        Commands::Pull {
            model,
            url,
            repo,
            sha256,
            force,
            allow_unverified,
        } => cmd_pull(model, url, repo, sha256, force, allow_unverified, model_dir),

        Commands::Doctor { json: as_json } => cmd_doctor(as_json, model_dir).await,

        Commands::Top {
            url,
            interval_ms,
            once,
        } => cmd_top(url, interval_ms, once, model_dir).await,

        Commands::InstallMcp {
            client,
            workspace,
            dry_run,
        } => cmd_install_mcp(client, workspace, dry_run),

        Commands::InstallSkill { client, dry_run } => cmd_install_skill(client, dry_run),

        Commands::InstallPlugin { workspace, dry_run } => cmd_install_plugin(workspace, dry_run),

        Commands::EmbedImage {
            path,
            model,
            compute,
            json: as_json,
        } => cmd_embed_image(path, model, compute, as_json, model_dir),

        Commands::SearchImages {
            dir,
            query,
            top_k,
            model,
            compute,
            json: as_json,
        } => cmd_search_images(dir, query, top_k, model, compute, as_json, model_dir),

        Commands::Daemon { action } => match action {
            DaemonAction::Status {
                daemon_sock,
                json: as_json,
            } => cmd_daemon_status(daemon_sock, as_json).await,
            DaemonAction::Stop { daemon_sock } => cmd_daemon_stop(daemon_sock).await,
            DaemonAction::Restart {
                daemon_sock,
                embed_model,
                rerank_model,
                compute,
            } => {
                cmd_daemon_restart(daemon_sock, embed_model, rerank_model, compute, model_dir).await
            }
        },

        Commands::RegisterWorkspace {
            path,
            daemon_sock,
            no_watch,
            ensure_daemon,
            quiet,
        } => {
            cmd_register_workspace(
                path,
                daemon_sock,
                !no_watch,
                ensure_daemon,
                quiet,
                model_dir,
            )
            .await
        }

        Commands::Models { action } => match action {
            ModelsAction::List { json: as_json } => cmd_models_list(as_json, model_dir),
            ModelsAction::Catalog { json: as_json } => cmd_models_catalog(as_json, model_dir),
        },
    }
}

fn collect_allowed_roots(allow_root: Vec<PathBuf>, primary: Option<&Path>) -> Vec<PathBuf> {
    let mut roots = allow_root;
    if let Some(p) = primary {
        let p_canon = fs::canonicalize(p).ok();
        let already_present = roots.iter().any(|existing| {
            existing == p
                || p_canon
                    .as_ref()
                    .is_some_and(|pc| fs::canonicalize(existing).ok().as_ref() == Some(pc))
        });
        if !already_present {
            roots.push(p.to_path_buf());
        }
    }
    roots
}

fn contains_cjk(text: &str) -> bool {
    text.chars().any(|c| {
        matches!(
            c as u32,
            0x3040..=0x309F // Hiragana
                | 0x30A0..=0x30FF // Katakana
                | 0x3400..=0x4DBF // CJK Unified Ideographs Extension A
                | 0x4E00..=0x9FFF // CJK Unified Ideographs
                | 0xAC00..=0xD7AF // Hangul Syllables
                | 0xF900..=0xFAFF // CJK Compatibility Ideographs
        )
    })
}

fn is_model_present_in_dir(model_name: &str, model_dir: Option<&Path>) -> bool {
    match model_dir {
        Some(root) => {
            let candidate = root.join(model_name);
            if candidate.is_dir() && has_manifest_file(&candidate) {
                return true;
            }
            let target_lower = model_name.to_ascii_lowercase();
            list_models_in_dir(root).ok().is_some_and(|models| {
                models.into_iter().any(|(_, m)| {
                    m.name.to_ascii_lowercase() == target_lower
                        || m.hf_id.to_ascii_lowercase() == target_lower
                })
            })
        }
        None => resolve_model_dir(model_name).is_ok(),
    }
}

fn resolve_default_or_explicit_model(
    explicit: Option<String>,
    default_base: &str,
    preferred_4d: Option<&str>,
    model_dir: Option<&Path>,
) -> String {
    if let Some(name) = explicit {
        return name.trim().to_string();
    }
    if let Some(name_4d) = preferred_4d {
        if is_model_present_in_dir(name_4d, model_dir) {
            info!(
                model = name_4d,
                fallback = default_base,
                "auto-selecting installed 4D ANE model (pass explicit flag to override)"
            );
            return name_4d.to_string();
        }
    }
    default_base.to_string()
}

fn resolve_optional_rerank_model(
    explicit: Option<String>,
    model_dir: Option<&Path>,
) -> Option<String> {
    match explicit {
        Some(raw) => {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                None
            } else {
                Some(trimmed.to_string())
            }
        }
        None => Some(resolve_default_or_explicit_model(
            None,
            DEFAULT_RERANK_MODEL,
            Some(PREFERRED_4D_RERANK_MODEL),
            model_dir,
        )),
    }
}

fn select_up_models(zh: bool, int8: bool, no_rerank: bool) -> (&'static str, Option<&'static str>) {
    let embed = if zh {
        "bge-small-zh-v1.5-ane4d"
    } else if int8 {
        "bge-small-en-v1.5-int8"
    } else {
        PREFERRED_4D_EMBED_MODEL
    };
    let rerank = if no_rerank {
        None
    } else if zh {
        Some("bge-reranker-base-ane4d")
    } else {
        Some(PREFERRED_4D_RERANK_MODEL)
    };
    (embed, rerank)
}

fn should_skip_implicit_up_watch(cwd: &Path, home: Option<&Path>) -> bool {
    let cwd_canon = fs::canonicalize(cwd).unwrap_or_else(|_| cwd.to_path_buf());
    if cwd_canon == Path::new("/") {
        return true;
    }
    if let Some(h) = home {
        let home_canon = fs::canonicalize(h).unwrap_or_else(|_| h.to_path_buf());
        if cwd_canon == home_canon {
            return true;
        }
    }
    false
}

#[allow(clippy::too_many_arguments)]
async fn cmd_up(
    workspace: Option<PathBuf>,
    zh: bool,
    int8: bool,
    host: String,
    port: u16,
    no_pull: bool,
    no_rerank: bool,
    no_watch: bool,
    open: bool,
    interactive: bool,
    model_dir: Option<&Path>,
) -> Result<()> {
    let (embed_name, rerank_opt) = select_up_models(zh, int8, no_rerank);

    if !is_model_present_in_dir(embed_name, model_dir) {
        if no_pull {
            bail!(
                "starter embedding model '{embed_name}' is not installed. \
                 Run `ane-sidecar pull {embed_name}` or omit --no-pull."
            );
        }
        eprintln!("[ane-sidecar] Downloading starter ANE model: {embed_name} ...");
        let name = embed_name.to_string();
        let target_dir = model_dir.map(Path::to_path_buf);
        tokio::task::spawn_blocking(move || {
            pull_model(&PullOptions {
                model: name,
                models_dir: target_dir,
                ..Default::default()
            })
        })
        .await??;
    }

    let rerank_model_arg = match rerank_opt {
        None => Some(String::new()),
        Some(rname) => {
            if is_model_present_in_dir(rname, model_dir) {
                Some(rname.to_string())
            } else if no_pull {
                warn!(
                    model = rname,
                    "reranker not installed and --no-pull set; continuing without reranking"
                );
                Some(String::new())
            } else {
                eprintln!("[ane-sidecar] Downloading optional reranker model: {rname} ...");
                let name = rname.to_string();
                let target_dir = model_dir.map(Path::to_path_buf);
                match tokio::task::spawn_blocking(move || {
                    pull_model(&PullOptions {
                        model: name,
                        models_dir: target_dir,
                        ..Default::default()
                    })
                })
                .await?
                {
                    Ok(_) => Some(rname.to_string()),
                    Err(err) => {
                        warn!(
                            model = rname,
                            error = %err,
                            "optional reranker download failed; continuing without reranking"
                        );
                        Some(String::new())
                    }
                }
            }
        }
    };

    let watch = if no_watch {
        None
    } else if let Some(ws) = workspace {
        Some(ws)
    } else {
        let cwd = std::env::current_dir().context("failed to determine current directory")?;
        let home = std::env::var_os("HOME").map(PathBuf::from);
        if should_skip_implicit_up_watch(&cwd, home.as_deref()) {
            eprintln!(
                "[ane-sidecar] Skipping auto-indexing of '{}' to avoid indexing your entire home/root directory.",
                cwd.display()
            );
            eprintln!(
                "[ane-sidecar] Run `cd /path/to/your/project && ane-sidecar up --open` or pass `ane-sidecar up <dir>` explicitly."
            );
            None
        } else {
            Some(cwd)
        }
    };

    cmd_serve(
        ServeOptions {
            host,
            port,
            embed_model: Some(embed_name.to_string()),
            rerank_model: rerank_model_arg,
            compute: "ane".to_string(),
            watch,
            allow_root: Vec::new(),
            enable_http_mcp: false,
            auth_token: None,
            interactive,
            qos: None,
            daemon_sock: None,
            no_daemon_sock: false,
            daemon_auto: false,
            print_banner: true,
            open_browser: open,
        },
        model_dir,
    )
    .await
}

struct ServeOptions {
    host: String,
    port: u16,
    embed_model: Option<String>,
    rerank_model: Option<String>,
    compute: String,
    watch: Option<PathBuf>,
    allow_root: Vec<PathBuf>,
    enable_http_mcp: bool,
    auth_token: Option<String>,
    interactive: bool,
    qos: Option<String>,
    daemon_sock: Option<PathBuf>,
    no_daemon_sock: bool,
    daemon_auto: bool,
    print_banner: bool,
    open_browser: bool,
}

async fn cmd_serve(opts: ServeOptions, model_dir: Option<&Path>) -> Result<()> {
    let ServeOptions {
        host,
        port,
        embed_model,
        rerank_model,
        compute,
        watch,
        allow_root,
        enable_http_mcp,
        auth_token,
        interactive,
        qos,
        daemon_sock,
        no_daemon_sock,
        daemon_auto,
        print_banner,
        open_browser,
    } = opts;
    let parsed_qos = match qos {
        Some(ref raw) if !raw.trim().is_empty() => Some(raw.parse::<ane_coreml::QosClass>()?),
        _ => None,
    };
    let normalized_token = auth_token
        .map(|t| t.trim().to_string())
        .filter(|t| !t.is_empty());
    if enable_http_mcp && normalized_token.is_none() {
        bail!(
            "--enable-http-mcp requires a non-empty bearer token via --auth-token or ANE_SIDECAR_API_TOKEN"
        );
    }

    let allowed_roots = collect_allowed_roots(allow_root, watch.as_deref());
    let allowed_roots_count = allowed_roots.len();

    let target: ComputeTarget = compute.parse()?;
    let embed_name = resolve_default_or_explicit_model(
        embed_model,
        DEFAULT_EMBED_MODEL,
        Some(PREFERRED_4D_EMBED_MODEL),
        model_dir,
    );
    let rerank_name = resolve_optional_rerank_model(rerank_model, model_dir);
    let embed_dir = resolve_model_with_dir(&embed_name, model_dir)?;
    let reranker = try_load_reranker(rerank_name.as_deref(), target, model_dir);

    let watch_path_for_banner = watch.clone();
    let is_stateful_mode = StatefulAneEmbedder::is_stateful_manifest(&embed_dir);
    let state = if is_stateful_mode {
        if watch.is_some() {
            bail!(
                "--watch workspace indexing requires a standard bucketed embedder; stateful model '{embed_name}' supports HTTP /v1/embeddings only"
            );
        }
        let stateful = Arc::new(try_attach_short_router(
            StatefulAneEmbedder::load(&embed_dir, target)?,
            target,
            model_dir,
        ));
        info!(
            model = %stateful.manifest().name,
            max_seq_len = stateful.max_seq_len(),
            chunk_size = stateful.chunk_size(),
            stages = stateful.stage_count(),
            short_router = stateful.short_router_model_name().unwrap_or("none"),
            short_router_max_tokens = stateful.short_router_max_tokens().unwrap_or(0),
            max_batch = 8,
            "loaded stateful MLState embedder for HTTP /v1/embeddings (single-concurrency Mutex)"
        );
        Arc::new(
            AppState::new(None, reranker, None)
                .with_stateful_embedder(stateful)
                .with_allowed_roots(allowed_roots)
                .with_http_mcp(enable_http_mcp, normalized_token),
        )
    } else {
        let embedder = Arc::new(AneEmbedder::load(&embed_dir, target)?);
        let watcher = if let Some(watch_path) = watch.clone() {
            let store = Arc::new(IndexStore::open_for_workspace(&watch_path)?);
            let store_for_index = store.clone();
            let embedder_for_index = embedder.clone();
            let root_for_index = watch_path.clone();
            let stats = tokio::task::spawn_blocking(move || {
                store_for_index.index_workspace(&root_for_index, &embedder_for_index)
            })
            .await??;
            info!(
                path = %watch_path.display(),
                stats = ?stats,
                "initial workspace index complete"
            );
            Some((
                watch_path.clone(),
                Arc::clone(&store),
                spawn_watcher(watch_path, store, embedder.clone())?,
            ))
        } else {
            None
        };
        let state = Arc::new(
            AppState::new(Some(embedder), reranker, watch)
                .with_interactive(interactive, parsed_qos)
                .with_allowed_roots(allowed_roots)
                .with_http_mcp(enable_http_mcp, normalized_token),
        );
        if let Some((watch_root, store, handle)) = watcher {
            state.register_index_store(&watch_root, store);
            state.track_watcher(watch_root, handle);
        }
        state
    };

    let addr: SocketAddr = format!("{host}:{port}")
        .parse()
        .with_context(|| format!("invalid bind address '{host}:{port}'"))?;
    let listener = match tokio::net::TcpListener::bind(addr).await {
        Ok(l) => l,
        Err(err) if daemon_auto && err.kind() == std::io::ErrorKind::AddrInUse => {
            let fallback: SocketAddr = format!("{host}:0").parse()?;
            warn!(
                requested = %addr,
                "port already in use during auto-daemon startup; binding ephemeral loopback port"
            );
            tokio::net::TcpListener::bind(fallback)
                .await
                .with_context(|| format!("failed to bind fallback HTTP server on {fallback}"))?
        }
        Err(err) => {
            return Err(err).with_context(|| format!("failed to bind HTTP server on {addr}"));
        }
    };
    let bound_addr = listener.local_addr().unwrap_or(addr);
    state.set_bound_http_addr(bound_addr);

    #[cfg(unix)]
    let uds_runtime = if !is_stateful_mode && !no_daemon_sock {
        let explicit_sock = daemon_sock.is_some();
        let sock_path = daemon_sock.unwrap_or_else(default_daemon_socket_path);
        if explicit_sock || port == 8765 || daemon_auto {
            match bind_daemon_socket(&sock_path).await {
                Ok((uds_listener, sock_guard)) => {
                    let started_at_unix = std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .map(|d| d.as_secs() as i64)
                        .unwrap_or(0);
                    let meta = DaemonMetadata {
                        pid: std::process::id(),
                        socket: sock_path.display().to_string(),
                        http_addr: bound_addr.to_string(),
                        dashboard_url: format!("http://{bound_addr}/dashboard"),
                        embed_model: state.embedder.as_ref().map(|e| e.manifest().name.clone()),
                        rerank_model: state.reranker.as_ref().map(|r| r.manifest().name.clone()),
                        started_at_unix,
                    };
                    if let Err(err) = write_daemon_metadata(&sock_path, &meta) {
                        warn!(error = %err, "failed to write daemon metadata JSON");
                    }
                    let uds_state = Arc::clone(&state);
                    let uds_task = tokio::spawn(async move {
                        serve_mcp_uds(uds_listener, uds_state).await;
                    });
                    Some((uds_task, sock_guard))
                }
                Err(err) if explicit_sock || daemon_auto => return Err(err),
                Err(err) => {
                    info!(
                        socket = %sock_path.display(),
                        error = %err,
                        "skipping shared MCP daemon socket; continuing HTTP serve"
                    );
                    None
                }
            }
        } else {
            None
        }
    } else {
        None
    };

    if enable_http_mcp {
        info!(
            addr = %bound_addr,
            target = %target,
            http_mcp = "enabled (bearer auth)",
            allowed_roots = allowed_roots_count,
            "ane-sidecar HTTP server listening"
        );
    } else {
        info!(
            addr = %bound_addr,
            target = %target,
            http_mcp = "disabled",
            allowed_roots = allowed_roots_count,
            "ane-sidecar HTTP server listening (HTTP /mcp disabled by default; pass --enable-http-mcp with --auth-token to enable)"
        );
    }

    if print_banner {
        let base_url = format!("http://{bound_addr}");
        let dashboard_url = format!("{base_url}/dashboard");
        let watch_label = watch_path_for_banner
            .as_deref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "disabled (--no-watch)".to_string());
        let mcp_ws = watch_path_for_banner
            .as_deref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| ".".to_string());
        let rerank_label = rerank_name
            .as_deref()
            .filter(|s| !s.is_empty())
            .unwrap_or("disabled");
        eprintln!(
            "\n\
             ============================================================\n\
               ane-sidecar is ready on Apple Neural Engine ({target})\n\
             ============================================================\n\
               Embed model : {embed_name}\n\
               Rerank model: {rerank_label}\n\
               Workspace   : {watch_label}\n\
               Dashboard   : {dashboard_url}\n\
               OpenAI API  : {base_url}/v1\n\
             \n\
               Connect Claude Code (MCP):\n\
                 ane-sidecar install-mcp --client claude-code --workspace \"{mcp_ws}\"\n\
               Live ANE / GPU watts monitor:\n\
                 ane-sidecar top\n\
             ============================================================\n"
        );
    }

    if open_browser {
        #[cfg(target_os = "macos")]
        {
            let dashboard_url = format!("http://{host}:{port}/dashboard");
            let _ = std::process::Command::new("/usr/bin/open")
                .arg(&dashboard_url)
                .spawn();
        }
    }

    let res = serve_http(listener, state).await;

    #[cfg(unix)]
    if let Some((uds_task, sock_guard)) = uds_runtime {
        uds_task.abort();
        drop(sock_guard);
    }

    res
}

#[allow(clippy::too_many_arguments)]
async fn cmd_mcp(
    workspace: Option<PathBuf>,
    embed_model: Option<String>,
    rerank_model: Option<String>,
    compute: String,
    allow_root: Vec<PathBuf>,
    standalone: bool,
    daemon_sock: Option<PathBuf>,
    model_dir: Option<&Path>,
) -> Result<()> {
    let allowed_roots = collect_allowed_roots(allow_root, workspace.as_deref());
    let allowed_roots_count = allowed_roots.len();

    #[cfg(unix)]
    if !standalone {
        let sock_path = daemon_sock.unwrap_or_else(default_daemon_socket_path);
        ensure_shared_daemon_running(
            &sock_path,
            embed_model.as_deref(),
            rerank_model.as_deref(),
            &compute,
            model_dir,
        )
        .await?;
        info!(
            socket = %sock_path.display(),
            workspaces = allowed_roots_count,
            "starting thin MCP stdio proxy to shared ane-sidecar daemon"
        );
        return run_mcp_uds_proxy(&sock_path, &allowed_roots, workspace.as_deref()).await;
    }

    let _ = (standalone, daemon_sock);
    let target: ComputeTarget = compute.parse()?;
    let embed_name = resolve_default_or_explicit_model(
        embed_model,
        DEFAULT_EMBED_MODEL,
        Some(PREFERRED_4D_EMBED_MODEL),
        model_dir,
    );
    let rerank_name = resolve_optional_rerank_model(rerank_model, model_dir);
    let embedder = load_embedder(&embed_name, target, model_dir)?;
    let reranker = try_load_reranker(rerank_name.as_deref(), target, model_dir);
    let state = Arc::new(
        AppState::new(Some(embedder), reranker, workspace).with_allowed_roots(allowed_roots),
    );

    info!(
        target = %target,
        allowed_roots = allowed_roots_count,
        "starting standalone ane-sidecar MCP stdio server"
    );
    run_mcp_stdio(state).await
}

#[cfg(unix)]
struct DaemonSpawnLock(fs::File);

#[cfg(unix)]
impl DaemonSpawnLock {
    fn acquire(lock_path: &Path) -> Result<Self> {
        use std::os::unix::io::AsRawFd;
        extern "C" {
            fn flock(fd: i32, operation: i32) -> i32;
        }
        const LOCK_EX: i32 = 2;

        if let Some(parent) = lock_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let file = fs::OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(lock_path)
            .with_context(|| format!("failed to open daemon lock {}", lock_path.display()))?;
        // SAFETY: `file` holds a valid open descriptor for the duration of the call.
        let rc = unsafe { flock(file.as_raw_fd(), LOCK_EX) };
        if rc != 0 {
            bail!(
                "failed to acquire daemon lock {}: {}",
                lock_path.display(),
                std::io::Error::last_os_error()
            );
        }
        Ok(Self(file))
    }
}

#[cfg(unix)]
impl Drop for DaemonSpawnLock {
    fn drop(&mut self) {
        use std::os::unix::io::AsRawFd;
        extern "C" {
            fn flock(fd: i32, operation: i32) -> i32;
        }
        const LOCK_UN: i32 = 8;
        // SAFETY: descriptor remains open until `self.0` drops after `Drop::drop`.
        let _ = unsafe { flock(self.0.as_raw_fd(), LOCK_UN) };
    }
}

#[cfg(unix)]
fn daemon_lock_path_for(sock_path: &Path) -> PathBuf {
    let mut name = sock_path
        .file_stem()
        .map(|s| s.to_os_string())
        .unwrap_or_else(|| std::ffi::OsString::from("daemon"));
    name.push(".lock");
    sock_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .map(|p| p.join(&name))
        .unwrap_or_else(|| PathBuf::from(name))
}

#[cfg(unix)]
async fn is_daemon_socket_alive(sock_path: &Path) -> bool {
    sock_path.exists()
        && tokio::time::timeout(
            Duration::from_millis(300),
            tokio::net::UnixStream::connect(sock_path),
        )
        .await
        .is_ok_and(|r| r.is_ok())
}

#[cfg(unix)]
async fn ensure_shared_daemon_running(
    sock_path: &Path,
    embed_model: Option<&str>,
    rerank_model: Option<&str>,
    compute: &str,
    model_dir: Option<&Path>,
) -> Result<()> {
    use std::os::unix::process::CommandExt;
    use std::process::Stdio;

    if is_daemon_socket_alive(sock_path).await {
        return Ok(());
    }

    // Serialize concurrent cold starts across multiple IDE windows / agents.
    let lock_path = daemon_lock_path_for(sock_path);
    let _spawn_lock = DaemonSpawnLock::acquire(&lock_path)?;

    // Re-check after acquiring the cross-process lock.
    if is_daemon_socket_alive(sock_path).await {
        return Ok(());
    }

    let raw_exe = std::env::current_exe().context("failed to resolve current executable path")?;
    let exe = fs::canonicalize(&raw_exe).unwrap_or(raw_exe);

    let log_dir = sock_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."));
    let _ = fs::create_dir_all(&log_dir);
    let log_path = log_dir.join("daemon.log");
    let stderr_stdio = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&log_path)
        .map(Stdio::from)
        .unwrap_or_else(|_| Stdio::null());

    let mut cmd = std::process::Command::new(&exe);
    if let Some(dir) = model_dir {
        cmd.arg("--model-dir").arg(dir);
    }
    cmd.args([
        "serve",
        "--host",
        "127.0.0.1",
        "--port",
        "8765",
        "--compute",
        compute,
        "--daemon-auto",
        "--daemon-sock",
    ])
    .arg(sock_path);
    if let Some(em) = embed_model {
        cmd.args(["--embed-model", em]);
    }
    if let Some(rm) = rerank_model {
        cmd.args(["--rerank-model", rm]);
    }
    cmd.stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(stderr_stdio)
        .process_group(0);

    let mut child = cmd.spawn().with_context(|| {
        format!(
            "failed to auto-spawn shared ane-sidecar daemon ({})",
            exe.display()
        )
    })?;
    info!(
        pid = child.id(),
        socket = %sock_path.display(),
        log = %log_path.display(),
        "auto-spawned shared ane-sidecar daemon"
    );

    let deadline = Instant::now() + Duration::from_secs(45);
    while Instant::now() < deadline {
        if let Some(status) = child.try_wait()? {
            if tokio::net::UnixStream::connect(sock_path).await.is_ok() {
                return Ok(());
            }
            bail!(
                "auto-spawned ane-sidecar daemon exited early ({status}); see {}",
                log_path.display()
            );
        }
        if tokio::time::timeout(
            Duration::from_millis(200),
            tokio::net::UnixStream::connect(sock_path),
        )
        .await
        .is_ok_and(|r| r.is_ok())
        {
            return Ok(());
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }

    bail!(
        "timed out waiting for shared ane-sidecar daemon socket {} (see {})",
        sock_path.display(),
        log_path.display()
    )
}

#[cfg(unix)]
fn is_pid_alive(pid: u32) -> bool {
    extern "C" {
        fn kill(pid: i32, sig: i32) -> i32;
    }
    if pid == 0 {
        return false;
    }
    // SAFETY: signal 0 performs existence/permission check without delivering a signal.
    unsafe { kill(pid as i32, 0) == 0 }
}

#[cfg(unix)]
fn send_sigterm(pid: u32) -> Result<()> {
    extern "C" {
        fn kill(pid: i32, sig: i32) -> i32;
    }
    const SIGTERM: i32 = 15;
    // SAFETY: caller sends graceful termination signal to daemon PID read from owner-only metadata.
    let rc = unsafe { kill(pid as i32, SIGTERM) };
    if rc != 0 {
        let err = std::io::Error::last_os_error();
        bail!("failed to send SIGTERM to pid {pid}: {err}");
    }
    Ok(())
}

async fn cmd_daemon_status(daemon_sock: Option<PathBuf>, as_json: bool) -> Result<()> {
    #[cfg(unix)]
    {
        let sock_path = daemon_sock.unwrap_or_else(default_daemon_socket_path);
        let alive = is_daemon_socket_alive(&sock_path).await;
        let meta = read_daemon_metadata(&sock_path);
        let meta_path = default_daemon_meta_path(&sock_path);
        if as_json {
            let payload = json!({
                "running": alive,
                "socket": sock_path.display().to_string(),
                "metadata_path": meta_path.display().to_string(),
                "metadata": meta,
            });
            println!("{}", serde_json::to_string_pretty(&payload)?);
        } else if alive {
            println!("ane-sidecar daemon: running");
            println!("  socket: {}", sock_path.display());
            if let Some(m) = meta {
                println!("  pid: {}", m.pid);
                println!("  http: http://{}", m.http_addr);
                println!("  dashboard: {}", m.dashboard_url);
                if let Some(em) = m.embed_model {
                    println!("  embed_model: {em}");
                }
                if let Some(rm) = m.rerank_model {
                    println!("  rerank_model: {rm}");
                }
            }
        } else {
            println!("ane-sidecar daemon: stopped ({})", sock_path.display());
        }
        Ok(())
    }
    #[cfg(not(unix))]
    {
        let _ = (daemon_sock, as_json);
        bail!("shared Unix domain socket daemon is only supported on Unix platforms");
    }
}

async fn cmd_daemon_stop(daemon_sock: Option<PathBuf>) -> Result<()> {
    #[cfg(unix)]
    {
        let sock_path = daemon_sock.unwrap_or_else(default_daemon_socket_path);
        let meta = read_daemon_metadata(&sock_path);
        let Some(meta) = meta else {
            if is_daemon_socket_alive(&sock_path).await {
                bail!(
                    "daemon socket {} is active but metadata file {} is missing; stop the process manually",
                    sock_path.display(),
                    default_daemon_meta_path(&sock_path).display()
                );
            }
            println!("ane-sidecar daemon is not running");
            return Ok(());
        };
        if is_pid_alive(meta.pid) {
            send_sigterm(meta.pid)?;
            let deadline = Instant::now() + Duration::from_secs(5);
            while Instant::now() < deadline {
                if !is_pid_alive(meta.pid) && !is_daemon_socket_alive(&sock_path).await {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(100)).await;
            }
            if is_pid_alive(meta.pid) {
                bail!(
                    "daemon pid {} did not exit within 5s after SIGTERM",
                    meta.pid
                );
            }
            println!("stopped ane-sidecar daemon (pid {})", meta.pid);
        } else {
            let _ = fs::remove_file(&sock_path);
            let _ = fs::remove_file(default_daemon_meta_path(&sock_path));
            println!("cleaned up stale daemon metadata (pid {})", meta.pid);
        }
        Ok(())
    }
    #[cfg(not(unix))]
    {
        let _ = daemon_sock;
        bail!("shared Unix domain socket daemon is only supported on Unix platforms");
    }
}

async fn cmd_daemon_restart(
    daemon_sock: Option<PathBuf>,
    embed_model: Option<String>,
    rerank_model: Option<String>,
    compute: String,
    model_dir: Option<&Path>,
) -> Result<()> {
    #[cfg(unix)]
    {
        let sock_path = daemon_sock.unwrap_or_else(default_daemon_socket_path);
        let prev = read_daemon_metadata(&sock_path);
        cmd_daemon_stop(Some(sock_path.clone())).await?;
        let eff_embed = embed_model.or_else(|| prev.as_ref().and_then(|m| m.embed_model.clone()));
        let eff_rerank =
            rerank_model.or_else(|| prev.as_ref().and_then(|m| m.rerank_model.clone()));
        ensure_shared_daemon_running(
            &sock_path,
            eff_embed.as_deref(),
            eff_rerank.as_deref(),
            &compute,
            model_dir,
        )
        .await?;
        cmd_daemon_status(Some(sock_path), false).await
    }
    #[cfg(not(unix))]
    {
        let _ = (daemon_sock, embed_model, rerank_model, compute, model_dir);
        bail!("shared Unix domain socket daemon is only supported on Unix platforms");
    }
}

async fn cmd_register_workspace(
    path: PathBuf,
    daemon_sock: Option<PathBuf>,
    watch: bool,
    ensure_daemon: bool,
    quiet: bool,
    model_dir: Option<&Path>,
) -> Result<()> {
    #[cfg(unix)]
    {
        let sock_path = daemon_sock.unwrap_or_else(default_daemon_socket_path);
        if !is_daemon_socket_alive(&sock_path).await {
            if ensure_daemon {
                ensure_shared_daemon_running(&sock_path, None, None, "ane", model_dir).await?;
            } else if quiet {
                return Ok(());
            } else {
                bail!(
                    "ane-sidecar daemon is not running on {}",
                    sock_path.display()
                );
            }
        }
        match send_uds_register_workspace(&sock_path, &path, watch).await {
            Ok(res) => {
                if !quiet {
                    println!("{}", serde_json::to_string_pretty(&res)?);
                }
                Ok(())
            }
            Err(_) if quiet => Ok(()),
            Err(err) => Err(err),
        }
    }
    #[cfg(not(unix))]
    {
        let _ = (path, daemon_sock, watch, ensure_daemon, quiet, model_dir);
        if quiet {
            Ok(())
        } else {
            bail!("shared Unix domain socket daemon is only supported on Unix platforms")
        }
    }
}

fn cmd_index(
    path: PathBuf,
    model: Option<String>,
    compute: String,
    model_dir: Option<&Path>,
) -> Result<()> {
    let target: ComputeTarget = compute.parse()?;
    let model_name = resolve_default_or_explicit_model(
        model,
        DEFAULT_EMBED_MODEL,
        Some(PREFERRED_4D_EMBED_MODEL),
        model_dir,
    );
    let embedder = load_embedder(&model_name, target, model_dir)?;
    let store = IndexStore::open_for_workspace(&path)?;

    let start = Instant::now();
    let stats = store.index_workspace(&path, &embedder)?;
    let elapsed = start.elapsed().as_secs_f64();

    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "path": path.display().to_string(),
            "model": embedder.manifest().name,
            "compute_target": target.to_string(),
            "elapsed_secs": elapsed,
            "stats": stats
        }))?
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn cmd_search(
    query: String,
    path: PathBuf,
    top_k: usize,
    model: Option<String>,
    rerank_model: Option<String>,
    no_rerank: bool,
    compute: String,
    as_json: bool,
    model_dir: Option<&Path>,
) -> Result<()> {
    let target: ComputeTarget = compute.parse()?;
    let model_name = resolve_default_or_explicit_model(
        model,
        DEFAULT_EMBED_MODEL,
        Some(PREFERRED_4D_EMBED_MODEL),
        model_dir,
    );
    let embedder = load_embedder(&model_name, target, model_dir)?;
    if contains_cjk(&query)
        && embedder
            .manifest()
            .name
            .to_ascii_lowercase()
            .contains("-en-")
    {
        eprintln!(
            "Warning: query contains CJK characters, but model '{}' is English-only. Consider using --model paraphrase-multilingual-minilm or --model qwen3-embedding-0.6b-int8.",
            embedder.manifest().name
        );
    }
    let reranker = if no_rerank {
        None
    } else {
        let rr_name = resolve_optional_rerank_model(rerank_model, model_dir);
        try_load_reranker(rr_name.as_deref(), target, model_dir)
    };
    let use_rerank = !no_rerank && reranker.is_some();

    let store = IndexStore::open_for_workspace(&path)?;
    let opts = SearchOptions { top_k, use_rerank };

    let start = Instant::now();
    let hits = store.search(&query, &embedder, reranker.as_deref(), &opts)?;
    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;

    if as_json {
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({
                "query": query,
                "path": path.display().to_string(),
                "used_rerank": use_rerank,
                "elapsed_ms": elapsed_ms,
                "hits": hits
            }))?
        );
        return Ok(());
    }

    println!(
        "Search: \"{query}\" ({} hits, rerank={use_rerank}, {elapsed_ms:.2} ms)",
        hits.len()
    );
    for (i, hit) in hits.iter().enumerate() {
        let rerank_info = hit
            .rerank_score
            .map(|s| format!(" rerank={s:.4}"))
            .unwrap_or_default();
        let bm25_info = hit
            .bm25_score
            .map(|s| format!(" bm25={s:.4}"))
            .unwrap_or_default();
        println!(
            "\n[{}] {}:{}-{} ({}) score={:.4} vec={:.4}{bm25_info} rrf={:.4}{rerank_info}",
            i + 1,
            hit.file_path,
            hit.start_line,
            hit.end_line,
            hit.language,
            hit.score,
            hit.vector_score,
            hit.rrf_score
        );
        for line in hit.snippet.lines().take(6) {
            println!("    {line}");
        }
    }

    Ok(())
}

fn cmd_embed(
    texts: Vec<String>,
    model: String,
    compute: String,
    as_json: bool,
    model_dir: Option<&Path>,
) -> Result<()> {
    let target: ComputeTarget = compute.parse()?;
    let resolved_dir = resolve_model_with_dir(&model, model_dir)?;
    if StatefulAneEmbedder::is_stateful_manifest(&resolved_dir) {
        let embedder = try_attach_short_router(
            StatefulAneEmbedder::load(&resolved_dir, target)?,
            target,
            model_dir,
        );
        let short_router_json = match (
            embedder.short_router_model_name(),
            embedder.short_router_max_tokens(),
        ) {
            (Some(name), Some(max_tokens)) => json!({
                "model": name,
                "max_tokens": max_tokens
            }),
            _ => Value::Null,
        };
        let start = Instant::now();
        let mut outputs = Vec::with_capacity(texts.len());
        for t in &texts {
            outputs.push(embedder.embed_long(t)?);
        }
        let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
        let total_tokens: usize = outputs.iter().map(|o| o.token_count).sum();
        if as_json {
            let data: Vec<Value> = outputs
                .into_iter()
                .enumerate()
                .map(|(index, out)| {
                    json!({
                        "object": "embedding",
                        "index": index,
                        "token_count": out.token_count,
                        "bucket_len": out.bucket_len,
                        "embedding": out.embedding
                    })
                })
                .collect();
            println!(
                "{}",
                serde_json::to_string_pretty(&json!({
                    "object": "list",
                    "model": model,
                    "mode": "stateful_mlstate",
                    "short_router": short_router_json,
                    "compute_target": target.to_string(),
                    "elapsed_ms": elapsed_ms,
                    "data": data,
                    "usage": {
                        "prompt_tokens": total_tokens,
                        "total_tokens": total_tokens
                    }
                }))?
            );
            return Ok(());
        }
        println!(
            "Model: {} (stateful MLState) | target: {} | texts: {} | tokens: {} | {:.2} ms",
            model,
            target,
            outputs.len(),
            total_tokens,
            elapsed_ms
        );
        for (i, out) in outputs.iter().enumerate() {
            let preview: Vec<String> = out
                .embedding
                .iter()
                .take(6)
                .map(|v| format!("{v:.4}"))
                .collect();
            println!(
                "  [{}] tokens={} len={} dim={} [{} ...]",
                i,
                out.token_count,
                out.bucket_len,
                out.embedding.len(),
                preview.join(", ")
            );
        }
        return Ok(());
    }

    let embedder = Arc::new(AneEmbedder::load(&resolved_dir, target)?);

    let start = Instant::now();
    let outputs = embedder.embed_batch(&texts)?;
    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
    let total_tokens: usize = outputs.iter().map(|o| o.token_count).sum();

    if as_json {
        let data: Vec<Value> = outputs
            .into_iter()
            .enumerate()
            .map(|(index, out)| {
                json!({
                    "object": "embedding",
                    "index": index,
                    "token_count": out.token_count,
                    "bucket_len": out.bucket_len,
                    "embedding": out.embedding
                })
            })
            .collect();
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({
                "object": "list",
                "model": embedder.manifest().name,
                "compute_target": target.to_string(),
                "elapsed_ms": elapsed_ms,
                "data": data,
                "usage": {
                    "prompt_tokens": total_tokens,
                    "total_tokens": total_tokens
                }
            }))?
        );
        return Ok(());
    }

    println!(
        "Model: {} | target: {} | texts: {} | tokens: {} | {:.2} ms",
        embedder.manifest().name,
        target,
        outputs.len(),
        total_tokens,
        elapsed_ms
    );
    for (i, out) in outputs.iter().enumerate() {
        let preview: Vec<String> = out
            .embedding
            .iter()
            .take(5)
            .map(|v| format!("{v:.5}"))
            .collect();
        println!(
            "  [{i}] dim={} tokens={} bucket={} head=[{}, ...]",
            out.embedding.len(),
            out.token_count,
            out.bucket_len,
            preview.join(", ")
        );
    }
    Ok(())
}

fn cmd_rerank(
    query: String,
    docs: Vec<String>,
    model: String,
    top_n: Option<usize>,
    compute: String,
    as_json: bool,
    model_dir: Option<&Path>,
) -> Result<()> {
    let target: ComputeTarget = compute.parse()?;
    let dir = resolve_model_with_dir(&model, model_dir)?;
    let reranker = AneReranker::load(&dir, target)?;

    let start = Instant::now();
    let (ranked, total_tokens) = reranker.rerank(&query, &docs, top_n)?;
    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;

    if as_json {
        let results: Vec<Value> = ranked
            .into_iter()
            .map(|r| {
                json!({
                    "index": r.index,
                    "relevance_score": r.score,
                    "raw_logit": r.raw_logit,
                    "document": docs.get(r.index).cloned().unwrap_or_default()
                })
            })
            .collect();
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({
                "model": reranker.manifest().name,
                "compute_target": target.to_string(),
                "elapsed_ms": elapsed_ms,
                "results": results,
                "usage": { "total_tokens": total_tokens }
            }))?
        );
        return Ok(());
    }

    println!(
        "Model: {} | target: {} | docs: {} | tokens: {} | {:.2} ms",
        reranker.manifest().name,
        target,
        docs.len(),
        total_tokens,
        elapsed_ms
    );
    for (rank, r) in ranked.iter().enumerate() {
        let snippet = docs.get(r.index).map(String::as_str).unwrap_or("");
        let display: String = snippet.chars().take(100).collect();
        println!(
            "  #{} [doc {}] score={:.5} logit={:.4} | {}",
            rank + 1,
            r.index,
            r.score,
            r.raw_logit,
            display
        );
    }
    Ok(())
}

fn parse_batch_seq_key(key: &str) -> Option<(usize, usize)> {
    let trimmed = key.trim();
    if let Some((b_str, s_str)) = trimmed.split_once('x').or_else(|| trimmed.split_once('X')) {
        let batch_size = b_str.trim().parse::<usize>().ok()?;
        let seq_len = s_str.trim().parse::<usize>().ok()?;
        if batch_size > 0 && seq_len > 0 {
            return Some((batch_size, seq_len));
        }
    }
    let lower = trimmed.to_ascii_lowercase();
    if let Some(rest) = lower.strip_prefix('b') {
        if let Some((b_str, s_str)) = rest.split_once("_s") {
            let batch_size = b_str.parse::<usize>().ok()?;
            let seq_len = s_str.parse::<usize>().ok()?;
            if batch_size > 0 && seq_len > 0 {
                return Some((batch_size, seq_len));
            }
        }
    }
    None
}

fn lookup_batch_function_entry(
    manifest: &ModelManifest,
    batch_size: usize,
    seq_len: usize,
) -> Option<String> {
    let parsed_batch = manifest.parse_batch_functions();
    if let Some(fn_name) = parsed_batch.get(&(batch_size, seq_len)) {
        let trimmed = fn_name.trim();
        if !trimmed.is_empty() {
            return Some(trimmed.to_string());
        }
    }

    if let Some(ref map) = manifest.batch_functions {
        let target_b_s = format!("b{batch_size}_s{seq_len}");
        let target_x = format!("{batch_size}x{seq_len}");
        for (k, v) in map {
            let trimmed_v = v.trim();
            if trimmed_v.is_empty() {
                continue;
            }
            let k_norm = k.trim().to_ascii_lowercase();
            let v_norm = trimmed_v.to_ascii_lowercase();
            if k_norm == target_x || k_norm == target_b_s || v_norm == target_b_s {
                return Some(trimmed_v.to_string());
            }
        }
    }

    None
}

fn lookup_seq_function_name(manifest: &ModelManifest, seq_len: usize) -> Option<String> {
    let fn_map = manifest.function_names.as_ref()?;
    let seq_key = seq_len.to_string();
    if let Some(fn_name) = fn_map.get(&seq_key) {
        let trimmed = fn_name.trim();
        if !trimmed.is_empty() {
            return Some(trimmed.to_string());
        }
    }
    for (k, v) in fn_map {
        let trimmed_v = v.trim();
        if trimmed_v.is_empty() {
            continue;
        }
        if k.trim().parse::<usize>().ok() == Some(seq_len) {
            return Some(trimmed_v.to_string());
        }
    }
    None
}

fn select_audit_function(manifest: &ModelManifest) -> Option<String> {
    // 1. Prefer batch=1, seq=128 if exported (matches typical embedding/audit baseline).
    if let Some(fn_name) = lookup_batch_function_entry(manifest, 1, 128) {
        return Some(fn_name);
    }
    if let Some(fn_name) = lookup_seq_function_name(manifest, 128) {
        return Some(fn_name);
    }

    // 2. Prefer batch=1 at the smallest declared bucket (handles [128, 512, 1024] or [512, 1024]
    //    without falling prey to lexicographic BTreeMap sorting where "1024" < "512").
    for bucket in manifest.sorted_buckets() {
        if let Some(fn_name) = lookup_batch_function_entry(manifest, 1, bucket) {
            return Some(fn_name);
        }
        if let Some(fn_name) = lookup_seq_function_name(manifest, bucket) {
            return Some(fn_name);
        }
    }

    // 3. Fall back to the numerically smallest (batch_size, seq_len) pair available.
    let pairs = available_batch_seq_pairs(manifest);
    for (batch_size, seq_len) in pairs {
        if let Some(fn_name) = lookup_batch_function_entry(manifest, batch_size, seq_len) {
            return Some(fn_name);
        }
        if batch_size == 1 {
            if let Some(fn_name) = lookup_seq_function_name(manifest, seq_len) {
                return Some(fn_name);
            }
        }
    }

    if let Some(fn_name) = manifest
        .batch_functions
        .as_ref()
        .and_then(|m| m.values().find(|v| !v.trim().is_empty()))
    {
        return Some(fn_name.trim().to_string());
    }
    manifest
        .function_names
        .as_ref()
        .and_then(|m| m.values().find(|v| !v.trim().is_empty()))
        .map(|v| v.trim().to_string())
}

fn read_stage_files(dir: &Path) -> Option<Vec<String>> {
    let preferred = dir.join("model_manifest.json");
    let path = if preferred.is_file() {
        preferred
    } else {
        dir.join("manifest.json")
    };
    let raw = fs::read_to_string(path).ok()?;
    let val: Value = serde_json::from_str(&raw).ok()?;
    let arr = val.get("stage_files")?.as_array()?;
    let files: Vec<String> = arr
        .iter()
        .filter_map(|v| v.as_str().map(|s| s.to_string()))
        .collect();
    if files.is_empty() {
        None
    } else {
        Some(files)
    }
}

fn cmd_audit(
    model: String,
    compute: String,
    as_json: bool,
    model_dir: Option<&Path>,
) -> Result<()> {
    let target: ComputeTarget = compute.parse()?;
    let dir = resolve_model_with_dir(&model, model_dir)?;
    let manifest = ModelManifest::load_from_dir(&dir)?;

    if manifest.kind == ModelKind::MultimodalClip {
        let mut branches: Vec<(&str, PathBuf)> = Vec::new();
        if let Some(ref vf) = manifest.vision_model_file {
            branches.push(("vision", dir.join(vf)));
        }
        if let Some(ref tf) = manifest.text_model_file {
            branches.push(("text", dir.join(tf)));
        }
        if branches.is_empty() {
            bail!(
                "CLIP manifest '{}' does not declare vision_model_file or text_model_file",
                manifest.name
            );
        }

        let mut reports: Vec<(&str, String, ComputePlanReport)> =
            Vec::with_capacity(branches.len());
        let mut total_ops = 0usize;
        let mut ane_ops = 0usize;
        let mut gpu_ops = 0usize;
        let mut cpu_ops = 0usize;
        let mut unknown_ops = 0usize;

        for (label, path) in &branches {
            let r = audit_model_function(path, target, None)?;
            total_ops += r.total_ops;
            ane_ops += r.ane_ops;
            gpu_ops += r.gpu_ops;
            cpu_ops += r.cpu_ops;
            unknown_ops += r.unknown_ops;
            let file_name = path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("")
                .to_string();
            reports.push((label, file_name, r));
        }

        let ane_op_pct = if total_ops > 0 {
            (ane_ops as f64 / total_ops as f64) * 100.0
        } else {
            0.0
        };
        let gpu_op_pct = if total_ops > 0 {
            (gpu_ops as f64 / total_ops as f64) * 100.0
        } else {
            0.0
        };
        let cpu_op_pct = if total_ops > 0 {
            (cpu_ops as f64 / total_ops as f64) * 100.0
        } else {
            0.0
        };

        if as_json {
            let vision_report = reports
                .iter()
                .find(|(label, _, _)| *label == "vision")
                .map(|(_, _, r)| r);
            let text_report = reports
                .iter()
                .find(|(label, _, _)| *label == "text")
                .map(|(_, _, r)| r);
            let encoders_json: Vec<Value> = reports
                .iter()
                .map(|(label, file_name, r)| {
                    json!({
                        "encoder": label,
                        "model_file": file_name,
                        "report": r
                    })
                })
                .collect();
            println!(
                "{}",
                serde_json::to_string_pretty(&json!({
                    "model": manifest.name,
                    "kind": "multimodal_clip",
                    "compute_target": target.to_string(),
                    "total_ops": total_ops,
                    "ane_ops": ane_ops,
                    "gpu_ops": gpu_ops,
                    "cpu_ops": cpu_ops,
                    "unknown_ops": unknown_ops,
                    "ane_op_pct": ane_op_pct,
                    "gpu_op_pct": gpu_op_pct,
                    "cpu_op_pct": cpu_op_pct,
                    "vision": vision_report,
                    "text": text_report,
                    "encoders": encoders_json
                }))?
            );
            return Ok(());
        }

        println!("MLComputePlan Audit: {} (multimodal CLIP)", manifest.name);
        println!("  Compute target: {target}");
        println!(
            "  Aggregate Ops : total={total_ops} ane={ane_ops} ({ane_op_pct:.1}%) gpu={gpu_ops} ({gpu_op_pct:.1}%) cpu={cpu_ops} ({cpu_op_pct:.1}%) unknown={unknown_ops}"
        );
        for (label, file_name, r) in &reports {
            println!();
            print_audit_report(
                &format!("{} [{label}: {file_name}]", manifest.name),
                None,
                r,
            );
        }
        return Ok(());
    }

    if let Some(stage_files) = read_stage_files(&dir) {
        let mut reports = Vec::with_capacity(stage_files.len());
        let mut total_ops = 0usize;
        let mut ane_ops = 0usize;
        let mut gpu_ops = 0usize;
        let mut cpu_ops = 0usize;
        let mut unknown_ops = 0usize;

        for sf in &stage_files {
            let r = audit_model_function(&dir.join(sf), target, None)?;
            total_ops += r.total_ops;
            ane_ops += r.ane_ops;
            gpu_ops += r.gpu_ops;
            cpu_ops += r.cpu_ops;
            unknown_ops += r.unknown_ops;
            reports.push((sf.clone(), r));
        }

        let ane_op_pct = if total_ops > 0 {
            (ane_ops as f64 / total_ops as f64) * 100.0
        } else {
            0.0
        };

        if as_json {
            let stages_json: Vec<Value> = reports
                .iter()
                .map(|(sf, r)| json!({ "stage": sf, "report": r }))
                .collect();
            println!(
                "{}",
                serde_json::to_string_pretty(&json!({
                    "model": manifest.name,
                    "compute_target": target.to_string(),
                    "pipeline_stages": stage_files.len(),
                    "total_ops": total_ops,
                    "ane_ops": ane_ops,
                    "gpu_ops": gpu_ops,
                    "cpu_ops": cpu_ops,
                    "unknown_ops": unknown_ops,
                    "ane_op_pct": ane_op_pct,
                    "stages": stages_json
                }))?
            );
            return Ok(());
        }

        println!(
            "MLComputePlan Audit: {} ({}-stage pipeline)",
            manifest.name,
            stage_files.len()
        );
        println!("  Compute target: {target}");
        println!(
            "  Aggregate Ops : total={total_ops} ane={ane_ops} ({ane_op_pct:.2}%) gpu={gpu_ops} cpu={cpu_ops} unknown={unknown_ops}"
        );
        for (sf, r) in &reports {
            println!("  [{sf}] {}", r.preferred_device_summary);
        }
        return Ok(());
    }

    let model_path = dir.join(&manifest.model_file);
    let fn_name = select_audit_function(&manifest);
    let report = audit_model_function(&model_path, target, fn_name.as_deref())?;

    if as_json {
        println!("{}", serde_json::to_string_pretty(&report)?);
        return Ok(());
    }

    print_audit_report(&manifest.name, fn_name.as_deref(), &report);
    Ok(())
}

fn print_audit_report(model_name: &str, fn_name: Option<&str>, report: &ComputePlanReport) {
    println!("MLComputePlan Audit: {model_name}");
    println!("  Compiled path : {}", report.model_path);
    println!("  Compute target: {}", report.compute_target);
    if let Some(name) = fn_name {
        println!("  Function      : {name}");
    }
    println!("  Summary       : {}", report.preferred_device_summary);
    println!(
        "  Ops           : total={} ane={} ({:.1}%) gpu={} ({:.1}%) cpu={} ({:.1}%) unknown={}",
        report.total_ops,
        report.ane_ops,
        report.ane_op_pct,
        report.gpu_ops,
        report.gpu_op_pct,
        report.cpu_ops,
        report.cpu_op_pct,
        report.unknown_ops
    );
    println!(
        "  Est. Cost     : ane={:.1}% gpu={:.1}% cpu={:.1}%",
        report.ane_cost_pct, report.gpu_cost_pct, report.cpu_cost_pct
    );
    if !report.top_cpu_fallback_ops.is_empty() {
        println!("  Top CPU fallback ops:");
        for op in &report.top_cpu_fallback_ops {
            println!("    - {op}");
        }
    }
}

#[derive(Debug, Clone, Serialize)]
struct BenchReport {
    model: String,
    compute_target: String,
    batch_size: usize,
    workers: usize,
    seq_len: usize,
    calls: usize,
    iters: usize,
    items_processed: usize,
    warmup: usize,
    duration_secs_target: Option<f64>,
    elapsed_secs: f64,
    avg_ms: f64,
    avg_item_ms: f64,
    p50_ms: f64,
    p95_ms: f64,
    min_ms: f64,
    max_ms: f64,
    throughput_per_sec: f64,
    gpu_samples: usize,
    avg_gpu_util_pct: Option<f64>,
    max_gpu_util_pct: Option<f64>,
    gpu_power_watts: Option<f64>,
    ane_op_pct: Option<f64>,
    ane_cost_pct: Option<f64>,
    gpu_op_pct: Option<f64>,
    cpu_op_pct: Option<f64>,
}

fn available_batch_seq_pairs(manifest: &ModelManifest) -> Vec<(usize, usize)> {
    let mut pairs: Vec<(usize, usize)> = manifest.parse_batch_functions().into_keys().collect();
    if let Some(ref map) = manifest.batch_functions {
        for key in map.keys() {
            if let Some(pair) = parse_batch_seq_key(key) {
                pairs.push(pair);
            }
        }
    }
    if let Some(ref fn_map) = manifest.function_names {
        for key in fn_map.keys() {
            if let Ok(seq) = key.trim().parse::<usize>() {
                if seq > 0 && !pairs.contains(&(1, seq)) {
                    pairs.push((1, seq));
                }
            }
        }
    }
    pairs.sort_unstable();
    pairs.dedup();
    pairs
}

fn resolve_bench_function(
    manifest: &ModelManifest,
    batch_size: usize,
    seq_len: usize,
) -> Result<Option<String>> {
    ensure!(batch_size >= 1, "--batch-size must be >= 1");
    ensure!(seq_len >= 1, "--seq-len must be >= 1");

    if let Some(fn_name) = lookup_batch_function_entry(manifest, batch_size, seq_len) {
        return Ok(Some(fn_name));
    }

    if batch_size == 1 {
        if let Some(fn_name) = lookup_seq_function_name(manifest, seq_len) {
            return Ok(Some(fn_name));
        }
    }

    let available = available_batch_seq_pairs(manifest);
    if available.is_empty() {
        if batch_size == 1 {
            return Ok(None);
        }
        bail!(
            "model '{}' does not export multi-function batch entry points; cannot benchmark batch_size={batch_size}, seq_len={seq_len} (only default batch_size=1 is available)",
            manifest.name
        );
    }

    let formatted = available
        .iter()
        .map(|(b, s)| format!("{b}x{s}"))
        .collect::<Vec<_>>()
        .join(", ");
    bail!(
        "model '{}' does not export (batch_size={batch_size}, seq_len={seq_len}); available pairs: [{formatted}]",
        manifest.name
    )
}

fn detect_bench_mask_mode(manifest: &ModelManifest, model: &CoreMLModel) -> Option<(String, bool)> {
    if let Some(mode) = manifest.uses_mask_bias() {
        return Some(mode);
    }
    if let Ok(names) = model.input_names() {
        if names.iter().any(|n| n == "mask_bias") {
            return Some(("mask_bias".to_string(), true));
        }
    }
    None
}

fn pick_bench_output_name(model: &CoreMLModel, kind: ModelKind) -> Result<String> {
    let names = model.output_names()?;
    let preferred: &[&str] = match kind {
        ModelKind::Embedding => &["embedding", "embeddings", "last_hidden_state", "output"],
        ModelKind::Reranker => &["logits", "logit", "score", "scores", "output"],
        ModelKind::MultimodalClip => &["image_embedding", "text_embedding", "output"],
    };
    for p in preferred {
        if let Some(found) = names.iter().find(|n| n.as_str() == *p) {
            return Ok(found.clone());
        }
    }
    names
        .into_iter()
        .next()
        .context("CoreML model declares no output features")
}

fn make_synthetic_tokens(batch_size: usize, seq_len: usize) -> (Vec<i32>, Vec<i32>) {
    let total = batch_size * seq_len;
    let mut input_ids = Vec::with_capacity(total);
    for _ in 0..batch_size {
        for i in 0..seq_len {
            if i == 0 {
                input_ids.push(101);
            } else if i + 1 == seq_len {
                input_ids.push(102);
            } else {
                input_ids.push(1000 + ((i as i32) % 2000));
            }
        }
    }
    let attention_mask = vec![1i32; total];
    (input_ids, attention_mask)
}

fn percentile_sorted(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((p / 100.0) * ((sorted.len() - 1) as f64)).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn run_bench_call(
    model: &CoreMLModel,
    mask_mode: Option<&(String, bool)>,
    input_ids: &[i32],
    attention_mask: &[i32],
    batch_size: usize,
    seq_len: usize,
    output_name: &str,
) -> Result<()> {
    match mask_mode {
        Some((mask_name, mask_f16)) => {
            let _ = model.predict_batch_mask_bias(
                DEFAULT_INPUT_IDS_NAME,
                input_ids,
                mask_name,
                attention_mask,
                *mask_f16,
                batch_size,
                seq_len,
                output_name,
            )?;
        }
        None => {
            let _ = model.predict_batch_i32_pair(
                input_ids,
                attention_mask,
                batch_size,
                seq_len,
                output_name,
            )?;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_single_bench(
    manifest: &ModelManifest,
    model_path: &Path,
    target: ComputeTarget,
    seq_len: usize,
    batch_size: usize,
    workers: usize,
    iters: usize,
    warmup: usize,
    duration_secs: Option<f64>,
) -> Result<BenchReport> {
    ensure!(batch_size >= 1, "--batch-size must be >= 1");
    ensure!(workers >= 1, "--workers must be >= 1");

    let fn_name = resolve_bench_function(manifest, batch_size, seq_len)?;
    let model = CoreMLModel::load_with_pool(model_path, target, fn_name.as_deref(), workers)?;
    let output_name = pick_bench_output_name(&model, manifest.kind)?;
    let mask_mode = detect_bench_mask_mode(manifest, &model);
    let (input_ids, attention_mask) = make_synthetic_tokens(batch_size, seq_len);

    // Optional MLComputePlan audit for ANE/GPU/CPU op coverage %.
    let (ane_op_pct, ane_cost_pct, gpu_op_pct, cpu_op_pct) = match model.audit() {
        Ok(report) => (
            Some(report.ane_op_pct),
            Some(report.ane_cost_pct),
            Some(report.gpu_op_pct),
            Some(report.cpu_op_pct),
        ),
        Err(err) => {
            warn!(target = %target, error = %err, "audit skipped during bench");
            (None, None, None, None)
        }
    };

    for _ in 0..warmup {
        run_bench_call(
            &model,
            mask_mode.as_ref(),
            &input_ids,
            &attention_mask,
            batch_size,
            seq_len,
            &output_name,
        )?;
    }

    // Background GPU utilization sampler.
    let stop_flag = Arc::new(AtomicBool::new(false));
    let stop_worker = stop_flag.clone();
    let sampler = thread::spawn(move || {
        let mut samples = Vec::new();
        while !stop_worker.load(Ordering::Relaxed) {
            if let Some(util) = sample_gpu_telemetry().device_util_pct {
                samples.push(util);
            }
            thread::sleep(Duration::from_millis(50));
        }
        if samples.is_empty() {
            if let Some(util) = sample_gpu_telemetry().device_util_pct {
                samples.push(util);
            }
        }
        samples
    });

    // Zero-sudo native IOReport GPU power sampler scoped around the timed loop only.
    let mut power_sampler = PowerSampler::new();
    let bench_start = Instant::now();

    let mut latencies_ms = if workers > 1 {
        let mut all = Vec::with_capacity(iters.max(64));
        let deadline = duration_secs.map(|d| Duration::from_secs_f64(d.max(0.0)));
        let base_iters = iters / workers;
        let rem_iters = iters % workers;

        let worker_results: Vec<Result<Vec<f64>>> = thread::scope(|scope| {
            let handles: Vec<_> = (0..workers)
                .map(|worker_idx| {
                    let model_ref = &model;
                    let mask_ref = mask_mode.as_ref();
                    let ids_ref = input_ids.as_slice();
                    let mask_slice = attention_mask.as_slice();
                    let out_ref = output_name.as_str();
                    let my_iters = base_iters + usize::from(worker_idx < rem_iters);
                    scope.spawn(move || -> Result<Vec<f64>> {
                        let mut local = Vec::with_capacity(my_iters.max(16));
                        if let Some(dur) = deadline {
                            while bench_start.elapsed() < dur {
                                let t0 = Instant::now();
                                run_bench_call(
                                    model_ref, mask_ref, ids_ref, mask_slice, batch_size, seq_len,
                                    out_ref,
                                )?;
                                local.push(t0.elapsed().as_secs_f64() * 1000.0);
                            }
                        } else {
                            for _ in 0..my_iters {
                                let t0 = Instant::now();
                                run_bench_call(
                                    model_ref, mask_ref, ids_ref, mask_slice, batch_size, seq_len,
                                    out_ref,
                                )?;
                                local.push(t0.elapsed().as_secs_f64() * 1000.0);
                            }
                        }
                        Ok(local)
                    })
                })
                .collect();

            handles
                .into_iter()
                .map(|h| {
                    h.join().unwrap_or_else(|_| {
                        Err(anyhow::anyhow!("benchmark worker thread panicked"))
                    })
                })
                .collect()
        });

        for res in worker_results {
            all.extend(res?);
        }
        all
    } else {
        let mut local = Vec::with_capacity(iters.max(64));
        if let Some(dur_secs) = duration_secs {
            let deadline = Duration::from_secs_f64(dur_secs.max(0.0));
            while bench_start.elapsed() < deadline {
                let t0 = Instant::now();
                run_bench_call(
                    &model,
                    mask_mode.as_ref(),
                    &input_ids,
                    &attention_mask,
                    batch_size,
                    seq_len,
                    &output_name,
                )?;
                local.push(t0.elapsed().as_secs_f64() * 1000.0);
            }
        } else {
            for _ in 0..iters {
                let t0 = Instant::now();
                run_bench_call(
                    &model,
                    mask_mode.as_ref(),
                    &input_ids,
                    &attention_mask,
                    batch_size,
                    seq_len,
                    &output_name,
                )?;
                local.push(t0.elapsed().as_secs_f64() * 1000.0);
            }
        }
        local
    };

    let elapsed_secs = bench_start.elapsed().as_secs_f64();
    let gpu_power_watts = power_sampler
        .as_mut()
        .and_then(|s| s.sample_delta().gpu_power_watts);

    stop_flag.store(true, Ordering::Relaxed);
    let gpu_util_samples = sampler.join().unwrap_or_default();

    let calls = latencies_ms.len();
    let items_processed = calls * batch_size;
    let sum_ms: f64 = latencies_ms.iter().sum();
    let avg_ms = if calls == 0 {
        0.0
    } else {
        sum_ms / (calls as f64)
    };
    let avg_item_ms = avg_ms / (batch_size as f64);

    latencies_ms.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let min_ms = latencies_ms.first().copied().unwrap_or(0.0);
    let max_ms = latencies_ms.last().copied().unwrap_or(0.0);
    let p50_ms = percentile_sorted(&latencies_ms, 50.0);
    let p95_ms = percentile_sorted(&latencies_ms, 95.0);
    let throughput_per_sec = if elapsed_secs > 0.0 {
        (items_processed as f64) / elapsed_secs
    } else {
        0.0
    };

    let (avg_gpu_util_pct, max_gpu_util_pct) = if gpu_util_samples.is_empty() {
        (None, None)
    } else {
        let sum: f64 = gpu_util_samples.iter().sum();
        let max = gpu_util_samples
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        (Some(sum / (gpu_util_samples.len() as f64)), Some(max))
    };

    Ok(BenchReport {
        model: manifest.name.clone(),
        compute_target: target.to_string(),
        batch_size,
        workers,
        seq_len,
        calls,
        iters: calls,
        items_processed,
        warmup,
        duration_secs_target: duration_secs,
        elapsed_secs,
        avg_ms,
        avg_item_ms,
        p50_ms,
        p95_ms,
        min_ms,
        max_ms,
        throughput_per_sec,
        gpu_samples: gpu_util_samples.len(),
        avg_gpu_util_pct,
        max_gpu_util_pct,
        gpu_power_watts,
        ane_op_pct,
        ane_cost_pct,
        gpu_op_pct,
        cpu_op_pct,
    })
}

#[derive(Debug, Clone, Serialize)]
struct H2hSuiteEntry {
    label: String,
    target: String,
    batch_size: usize,
    seq_len: usize,
    rounds: usize,
    calls_per_round: usize,
    throughput_mean: f64,
    throughput_stdev: f64,
    latency_p50_ms: f64,
    latency_p95_ms: f64,
    latency_p99_ms: f64,
    item_ms_p50: f64,
    gpu_power_watts_mean: Option<f64>,
    ane_op_pct: Option<f64>,
}

#[derive(Debug, Clone, Serialize)]
struct H2hSuiteReport {
    suite: String,
    model: String,
    chip: String,
    os_version: String,
    rounds: usize,
    entries: Vec<H2hSuiteEntry>,
}

fn summarize_mean_stdev(values: &[f64]) -> (f64, f64) {
    if values.is_empty() {
        return (0.0, 0.0);
    }
    let n = values.len() as f64;
    let mean = values.iter().sum::<f64>() / n;
    if values.len() < 2 {
        return (mean, 0.0);
    }
    let var = values.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / (n - 1.0);
    (mean, var.sqrt())
}

fn summarize_percentiles(values: &[f64]) -> (f64, f64, f64) {
    if values.is_empty() {
        return (0.0, 0.0, 0.0);
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    (
        percentile_sorted(&sorted, 50.0),
        percentile_sorted(&sorted, 95.0),
        percentile_sorted(&sorted, 99.0),
    )
}

#[allow(clippy::too_many_arguments)]
fn build_h2h_entry(
    label: String,
    target: String,
    batch_size: usize,
    seq_len: usize,
    calls_per_round: usize,
    round_throughputs: &[f64],
    latencies_ms: &[f64],
    power_samples_w: &[f64],
    ane_op_pct: Option<f64>,
) -> H2hSuiteEntry {
    let (throughput_mean, throughput_stdev) = summarize_mean_stdev(round_throughputs);
    let (latency_p50_ms, latency_p95_ms, latency_p99_ms) = summarize_percentiles(latencies_ms);
    let item_ms_p50 = latency_p50_ms / (batch_size.max(1) as f64);
    let gpu_power_watts_mean = if power_samples_w.is_empty() {
        None
    } else {
        Some(power_samples_w.iter().sum::<f64>() / (power_samples_w.len() as f64))
    };
    H2hSuiteEntry {
        label,
        target,
        batch_size,
        seq_len,
        rounds: round_throughputs.len(),
        calls_per_round,
        throughput_mean,
        throughput_stdev,
        latency_p50_ms,
        latency_p95_ms,
        latency_p99_ms,
        item_ms_p50,
        gpu_power_watts_mean,
        ane_op_pct,
    }
}

fn format_h2h_markdown(report: &H2hSuiteReport) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "### H2H Suite: `{}` on {} ({}, {} alternating rounds)\n\n",
        report.model, report.chip, report.os_version, report.rounds
    ));
    out.push_str("| Config | Target | b | s | Throughput (emb/s) | P50 (ms) | P95 (ms) | P99 (ms) | ms/item P50 | GPU (W) | ANE ops |\n");
    out.push_str("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n");
    for e in &report.entries {
        let gpu_w = e
            .gpu_power_watts_mean
            .map(|v| format!("{v:.2} W"))
            .unwrap_or_else(|| "n/a".to_string());
        let ane_pct = e
            .ane_op_pct
            .map(|v| format!("{v:.1}%"))
            .unwrap_or_else(|| "n/a".to_string());
        out.push_str(&format!(
            "| {} | {} | {} | {} | {:.1} ± {:.1} | {:.3} | {:.3} | {:.3} | {:.3} | {} | {} |\n",
            e.label,
            e.target,
            e.batch_size,
            e.seq_len,
            e.throughput_mean,
            e.throughput_stdev,
            e.latency_p50_ms,
            e.latency_p95_ms,
            e.latency_p99_ms,
            e.item_ms_p50,
            gpu_w,
            ane_pct,
        ));
    }
    out
}

fn write_json_out(path: &Path, json_str: &str) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .with_context(|| format!("failed to create directory {}", parent.display()))?;
        }
    }
    fs::write(path, format!("{json_str}\n"))
        .with_context(|| format!("failed to write benchmark JSON to {}", path.display()))?;
    Ok(())
}

fn run_h2h_suite(
    model_arg: &str,
    rounds: usize,
    warmup: usize,
    out: Option<&Path>,
    as_json: bool,
    model_dir: Option<&Path>,
) -> Result<()> {
    ensure!(rounds >= 1, "--rounds must be >= 1");

    let effective_model = if model_arg == DEFAULT_EMBED_MODEL
        && is_model_present_in_dir(PREFERRED_4D_EMBED_MODEL, model_dir)
    {
        PREFERRED_4D_EMBED_MODEL.to_string()
    } else {
        model_arg.to_string()
    };

    let dir = resolve_model_with_dir(&effective_model, model_dir)?;
    let manifest = ModelManifest::load_from_dir(&dir)?;
    let model_path = dir.join(&manifest.model_file);

    let mut specs: Vec<(&str, ComputeTarget, usize, usize)> = vec![
        ("ANE b=1 s=128", ComputeTarget::CpuAndNeuralEngine, 1, 128),
        ("ANE b=8 s=128", ComputeTarget::CpuAndNeuralEngine, 8, 128),
        ("ANE b=8 s=256", ComputeTarget::CpuAndNeuralEngine, 8, 256),
        ("GPU b=1 s=128", ComputeTarget::CpuAndGpu, 1, 128),
        ("CPU b=1 s=128", ComputeTarget::CpuOnly, 1, 128),
    ];
    if resolve_bench_function(&manifest, 1, 64).is_ok() {
        specs.insert(
            0,
            ("ANE b=1 s=64", ComputeTarget::CpuAndNeuralEngine, 1, 64),
        );
    }

    struct LoadedH2hSlot {
        label: String,
        target: ComputeTarget,
        batch_size: usize,
        seq_len: usize,
        calls_per_round: usize,
        model: CoreMLModel,
        output_name: String,
        mask_mode: Option<(String, bool)>,
        input_ids: Vec<i32>,
        attention_mask: Vec<i32>,
        ane_op_pct: Option<f64>,
        round_throughputs: Vec<f64>,
        latencies_ms: Vec<f64>,
        power_samples_w: Vec<f64>,
    }

    let mut slots: Vec<LoadedH2hSlot> = Vec::new();
    for (label, target, b, s) in specs {
        let fn_name = match resolve_bench_function(&manifest, b, s) {
            Ok(name) => name,
            Err(err) => {
                warn!(label = label, error = %err, "skipping unavailable h2h config");
                continue;
            }
        };
        let model = CoreMLModel::load_with_pool(&model_path, target, fn_name.as_deref(), 1)?;
        let output_name = pick_bench_output_name(&model, manifest.kind)?;
        let mask_mode = detect_bench_mask_mode(&manifest, &model);
        let (input_ids, attention_mask) = make_synthetic_tokens(b, s);
        let ane_op_pct = model.audit().ok().map(|r| r.ane_op_pct);
        let calls_per_round = (128 / b).max(16);

        for _ in 0..warmup {
            run_bench_call(
                &model,
                mask_mode.as_ref(),
                &input_ids,
                &attention_mask,
                b,
                s,
                &output_name,
            )?;
        }

        info!(
            label = label,
            model = %manifest.name,
            target = %target,
            batch_size = b,
            seq_len = s,
            calls_per_round = calls_per_round,
            "loaded and warmed h2h slot"
        );
        slots.push(LoadedH2hSlot {
            label: label.to_string(),
            target,
            batch_size: b,
            seq_len: s,
            calls_per_round,
            model,
            output_name,
            mask_mode,
            input_ids,
            attention_mask,
            ane_op_pct,
            round_throughputs: Vec::with_capacity(rounds),
            latencies_ms: Vec::with_capacity(rounds * calls_per_round),
            power_samples_w: Vec::with_capacity(rounds),
        });
    }

    ensure!(
        !slots.is_empty(),
        "no runnable h2h benchmark configs found for '{}'",
        manifest.name
    );

    let mut power_sampler = PowerSampler::new();
    for round in 0..rounds {
        let mut order: Vec<usize> = (0..slots.len()).collect();
        if round % 2 == 1 {
            order.reverse();
        }
        for idx in order {
            let slot = &mut slots[idx];
            if let Some(ps) = power_sampler.as_mut() {
                let _ = ps.sample_delta();
            }
            let t_round = Instant::now();
            for _ in 0..slot.calls_per_round {
                let t0 = Instant::now();
                run_bench_call(
                    &slot.model,
                    slot.mask_mode.as_ref(),
                    &slot.input_ids,
                    &slot.attention_mask,
                    slot.batch_size,
                    slot.seq_len,
                    &slot.output_name,
                )?;
                slot.latencies_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
            }
            let elapsed_secs = t_round.elapsed().as_secs_f64();
            let watts = power_sampler
                .as_mut()
                .and_then(|ps| ps.sample_delta().gpu_power_watts)
                .filter(|w| w.is_finite() && *w >= 0.0);
            if let Some(w) = watts {
                slot.power_samples_w.push(w);
            }
            let items = (slot.calls_per_round * slot.batch_size) as f64;
            slot.round_throughputs.push(if elapsed_secs > 0.0 {
                items / elapsed_secs
            } else {
                0.0
            });
        }
    }

    let chip = detect_chip_profile();
    let entries: Vec<H2hSuiteEntry> = slots
        .into_iter()
        .map(|s| {
            build_h2h_entry(
                s.label,
                s.target.to_string(),
                s.batch_size,
                s.seq_len,
                s.calls_per_round,
                &s.round_throughputs,
                &s.latencies_ms,
                &s.power_samples_w,
                s.ane_op_pct,
            )
        })
        .collect();

    let report = H2hSuiteReport {
        suite: "h2h".to_string(),
        model: manifest.name,
        chip: chip.chip_name.clone(),
        os_version: chip.macos_version.clone(),
        rounds,
        entries,
    };

    let json_str = serde_json::to_string_pretty(&report)?;
    if let Some(path) = out {
        write_json_out(path, &json_str)?;
    }

    if as_json {
        println!("{json_str}");
    } else {
        print!("{}", format_h2h_markdown(&report));
        if let Some(path) = out {
            println!("\nSaved JSON report to {}", path.display());
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn cmd_bench(
    model: String,
    suite: String,
    rounds: usize,
    out: Option<PathBuf>,
    iters: usize,
    warmup: usize,
    seq_len: usize,
    batch_size: usize,
    workers: usize,
    compute: String,
    compare_devices: bool,
    duration_secs: Option<f64>,
    as_json: bool,
    model_dir: Option<&Path>,
) -> Result<()> {
    match suite.as_str() {
        "single" => {}
        "h2h" => {
            return run_h2h_suite(&model, rounds, warmup, out.as_deref(), as_json, model_dir);
        }
        other => bail!("unsupported --suite '{other}'; expected 'single' or 'h2h'"),
    }

    ensure!(batch_size >= 1, "--batch-size must be >= 1");
    ensure!(workers >= 1, "--workers must be >= 1");

    let dir = resolve_model_with_dir(&model, model_dir)?;
    let manifest = ModelManifest::load_from_dir(&dir)?;
    let model_path = dir.join(&manifest.model_file);

    let targets: Vec<ComputeTarget> = if compare_devices {
        vec![
            ComputeTarget::CpuAndNeuralEngine,
            ComputeTarget::CpuAndGpu,
            ComputeTarget::CpuOnly,
        ]
    } else {
        vec![compute.parse()?]
    };

    let mut reports = Vec::with_capacity(targets.len());
    for target in targets {
        info!(
            model = %manifest.name,
            target = %target,
            seq_len = seq_len,
            batch_size = batch_size,
            workers = workers,
            "running CoreML benchmark"
        );
        let report = run_single_bench(
            &manifest,
            &model_path,
            target,
            seq_len,
            batch_size,
            workers,
            iters,
            warmup,
            duration_secs,
        )?;
        reports.push(report);
    }

    if let Some(ref path) = out {
        let json_str = if compare_devices {
            serde_json::to_string_pretty(&reports)?
        } else {
            serde_json::to_string_pretty(&reports[0])?
        };
        write_json_out(path, &json_str)?;
    }

    if as_json {
        if compare_devices {
            println!("{}", serde_json::to_string_pretty(&reports)?);
        } else {
            println!("{}", serde_json::to_string_pretty(&reports[0])?);
        }
        return Ok(());
    }

    println!(
        "Benchmark: {} (batch_size={}, workers={}, seq_len={}, warmup={})",
        manifest.name, batch_size, workers, seq_len, warmup
    );
    println!(
        "{:<22} {:>6} {:>9} {:>9} {:>9} {:>9} {:>10} {:>9} {:>9} {:>9} {:>8}",
        "target",
        "calls",
        "avg_ms",
        "item_ms",
        "p50_ms",
        "p95_ms",
        "items/sec",
        "avg_gpu%",
        "max_gpu%",
        "gpu_W",
        "ane_op%"
    );
    println!("{}", "-".repeat(120));
    for r in &reports {
        let fmt_pct = |o: Option<f64>| {
            o.map(|v| format!("{v:.1}%"))
                .unwrap_or_else(|| "n/a".to_string())
        };
        let fmt_w = |o: Option<f64>| {
            o.map(|v| format!("{v:.2} W"))
                .unwrap_or_else(|| "n/a".to_string())
        };
        println!(
            "{:<22} {:>6} {:>9.3} {:>9.3} {:>9.3} {:>9.3} {:>10.1} {:>9} {:>9} {:>9} {:>8}",
            r.compute_target,
            r.calls,
            r.avg_ms,
            r.avg_item_ms,
            r.p50_ms,
            r.p95_ms,
            r.throughput_per_sec,
            fmt_pct(r.avg_gpu_util_pct),
            fmt_pct(r.max_gpu_util_pct),
            fmt_w(r.gpu_power_watts),
            fmt_pct(r.ane_op_pct),
        );
    }
    Ok(())
}

fn cmd_pull(
    model: String,
    url: Option<String>,
    repo: Option<String>,
    sha256: Option<String>,
    force: bool,
    allow_unverified: bool,
    model_dir: Option<&Path>,
) -> Result<()> {
    let source = if let Some(ref custom_url) = url {
        custom_url.clone()
    } else if let Some(ref custom_repo) = repo {
        format!("{}/{custom_repo}", default_hf_endpoint())
    } else {
        default_model_base_url()
    };
    println!("Pulling '{model}' from {source}...");
    if force {
        println!("  (force reinstall enabled)");
    }
    if allow_unverified {
        println!("  (allow unverified bundle enabled)");
    }

    let opts = PullOptions {
        model: model.clone(),
        url,
        repo,
        expected_sha256: sha256,
        models_dir: model_dir.map(Path::to_path_buf),
        force,
        allow_unverified,
    };
    let installed_path = pull_model(&opts)?;

    println!("Installed '{model}' -> {}", installed_path.display());
    println!("Next: verify ANE placement with `ane-sidecar audit --model {model}`");
    Ok(())
}

// ---------------------------------------------------------------------------
// Apple Silicon readiness diagnostics (`ane-sidecar doctor`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "UPPERCASE")]
enum CheckStatus {
    Pass,
    Warn,
}

impl CheckStatus {
    fn as_str(&self) -> &'static str {
        match self {
            CheckStatus::Pass => "PASS",
            CheckStatus::Warn => "WARN",
        }
    }
}

#[derive(Debug, Clone, Serialize)]
struct DoctorCheck {
    name: String,
    status: CheckStatus,
    detail: String,
}

#[derive(Debug, Clone, Serialize)]
struct DoctorModelAudit {
    name: String,
    path: String,
    function: Option<String>,
    status: CheckStatus,
    ane_op_pct: Option<f64>,
    gpu_ops: Option<usize>,
    cpu_ops: Option<usize>,
    total_ops: Option<usize>,
    detail: String,
}

#[derive(Debug, Clone, Serialize)]
struct DoctorReport {
    status: CheckStatus,
    chip: ChipProfile,
    effective_pool_size: usize,
    concurrency_override: Option<String>,
    cache_dir: String,
    cache_writable: bool,
    ioreport_available: bool,
    gpu_power_watts: Option<f64>,
    gpu_telemetry: GpuSnapshot,
    checks: Vec<DoctorCheck>,
    models: Vec<DoctorModelAudit>,
}

fn check_cache_dir_writable(cache_dir: &Path) -> Result<()> {
    fs::create_dir_all(cache_dir).with_context(|| {
        format!(
            "failed to create CoreML cache directory {}",
            cache_dir.display()
        )
    })?;
    let probe = cache_dir.join(format!(".doctor-write-probe-{}", std::process::id()));
    fs::write(&probe, b"ok").with_context(|| {
        format!(
            "CoreML cache directory is not writable: {}",
            cache_dir.display()
        )
    })?;
    let _ = fs::remove_file(&probe);
    Ok(())
}

fn classify_model_audit(
    model_name: &str,
    model_path: &Path,
    fn_name: Option<String>,
    report: Result<ComputePlanReport>,
) -> DoctorModelAudit {
    match report {
        Ok(r) => {
            let pass = r.gpu_ops == 0 && r.ane_op_pct >= 85.0;
            let status = if pass {
                CheckStatus::Pass
            } else {
                CheckStatus::Warn
            };
            let detail = format!(
                "ane={:.1}% ({}/{}) gpu={} cpu={}",
                r.ane_op_pct, r.ane_ops, r.total_ops, r.gpu_ops, r.cpu_ops
            );
            DoctorModelAudit {
                name: model_name.to_string(),
                path: model_path.display().to_string(),
                function: fn_name,
                status,
                ane_op_pct: Some(r.ane_op_pct),
                gpu_ops: Some(r.gpu_ops),
                cpu_ops: Some(r.cpu_ops),
                total_ops: Some(r.total_ops),
                detail,
            }
        }
        Err(err) => DoctorModelAudit {
            name: model_name.to_string(),
            path: model_path.display().to_string(),
            function: fn_name,
            status: CheckStatus::Warn,
            ane_op_pct: None,
            gpu_ops: None,
            cpu_ops: None,
            total_ops: None,
            detail: format!("audit failed: {err}"),
        },
    }
}

#[allow(clippy::too_many_arguments)]
fn build_doctor_report(
    chip: ChipProfile,
    effective_pool_size: usize,
    concurrency_override: Option<String>,
    cache_dir: &Path,
    cache_result: Result<()>,
    ioreport_available: bool,
    gpu_power_watts: Option<f64>,
    gpu_telemetry: GpuSnapshot,
    models: Vec<DoctorModelAudit>,
) -> DoctorReport {
    let mut checks = Vec::with_capacity(6 + models.len());

    let mf_label = if chip.supports_multifunction {
        "macOS 15+ multi-function"
    } else {
        "macOS 14 Sonoma compat (no multi-function)"
    };
    let tops_label = if chip.ane_tops_estimate > 0.0 {
        format!("~{} TOPS", format_tops(chip.ane_tops_estimate))
    } else {
        "TOPS unknown".to_string()
    };
    let override_label = match concurrency_override.as_deref() {
        Some(v) => format!(" (override ANE_SIDECAR_CONCURRENCY={v})"),
        None => String::new(),
    };
    checks.push(DoctorCheck {
        name: "chip_profile".to_string(),
        status: if chip.generation != ane_coreml::ChipGeneration::Unknown {
            CheckStatus::Pass
        } else {
            CheckStatus::Warn
        },
        detail: format!(
            "{} ({:?}/{:?}), {} GB unified, {} cores, macOS {} [{}], {}, pool={effective_pool_size} (rec={}), batch={}{override_label}",
            chip.chip_name,
            chip.generation,
            chip.tier,
            chip.memory_gb,
            chip.cpu_cores,
            if chip.macos_version.is_empty() {
                "unknown"
            } else {
                &chip.macos_version
            },
            mf_label,
            tops_label,
            chip.recommended_pool_size,
            chip.recommended_batch_size,
        ),
    });

    let (cache_writable, cache_check) = match cache_result {
        Ok(()) => (
            true,
            DoctorCheck {
                name: "coreml_cache".to_string(),
                status: CheckStatus::Pass,
                detail: format!("{} (writable)", cache_dir.display()),
            },
        ),
        Err(err) => (
            false,
            DoctorCheck {
                name: "coreml_cache".to_string(),
                status: CheckStatus::Warn,
                detail: format!("{} ({err})", cache_dir.display()),
            },
        ),
    };
    checks.push(cache_check);

    let ioreport_check = match (ioreport_available, gpu_power_watts) {
        (true, Some(w)) => DoctorCheck {
            name: "ioreport_power".to_string(),
            status: CheckStatus::Pass,
            detail: format!("zero-sudo IOReport active (live GPU power: {w:.2} W)"),
        },
        (true, None) => DoctorCheck {
            name: "ioreport_power".to_string(),
            status: CheckStatus::Warn,
            detail: "IOReport initialized, but 200ms delta returned no GPU power reading"
                .to_string(),
        },
        (false, _) => DoctorCheck {
            name: "ioreport_power".to_string(),
            status: CheckStatus::Warn,
            detail: "libIOReport Energy Model unavailable".to_string(),
        },
    };
    checks.push(ioreport_check);

    let ioreg_ok = gpu_telemetry.device_util_pct.is_some()
        || gpu_telemetry.in_use_memory_bytes.is_some()
        || gpu_telemetry.alloc_memory_bytes.is_some();
    checks.push(DoctorCheck {
        name: "gpu_telemetry".to_string(),
        status: if ioreg_ok {
            CheckStatus::Pass
        } else {
            CheckStatus::Warn
        },
        detail: if ioreg_ok {
            let util = gpu_telemetry
                .device_util_pct
                .map(|u| format!("{u:.1}%"))
                .unwrap_or_else(|| "n/a".to_string());
            let gib = 1024.0 * 1024.0 * 1024.0;
            let mem = gpu_telemetry
                .in_use_memory_bytes
                .map(|b| format!("{:.2} GB", (b as f64) / gib))
                .unwrap_or_else(|| "n/a".to_string());
            format!("ioreg IOAccelerator ok (util={util}, in_use_mem={mem})")
        } else {
            "ioreg IOAccelerator returned no PerformanceStatistics".to_string()
        },
    });

    if models.is_empty() {
        checks.push(DoctorCheck {
            name: "installed_models".to_string(),
            status: CheckStatus::Warn,
            detail: "no local models installed (run `ane-sidecar models catalog` or `ane-sidecar pull <model>`)".to_string(),
        });
    } else {
        for m in &models {
            let fn_suffix = m
                .function
                .as_deref()
                .map(|f| format!(" [{f}]"))
                .unwrap_or_default();
            checks.push(DoctorCheck {
                name: format!("model:{}", m.name),
                status: m.status.clone(),
                detail: format!("{}{fn_suffix}", m.detail),
            });
        }
    }

    let overall = if checks.iter().all(|c| c.status == CheckStatus::Pass) {
        CheckStatus::Pass
    } else {
        CheckStatus::Warn
    };

    DoctorReport {
        status: overall,
        chip,
        effective_pool_size,
        concurrency_override,
        cache_dir: cache_dir.display().to_string(),
        cache_writable,
        ioreport_available,
        gpu_power_watts,
        gpu_telemetry,
        checks,
        models,
    }
}

fn render_doctor_table(report: &DoctorReport) -> String {
    let mut lines = Vec::new();
    lines.push(format!("ane-sidecar doctor  [{}]", report.status.as_str()));
    lines.push("-".repeat(92));
    for c in &report.checks {
        lines.push(format!(
            "[{}] {:<36} {}",
            c.status.as_str(),
            truncate_display(&c.name, 36),
            c.detail
        ));
    }
    let pass_count = report
        .checks
        .iter()
        .filter(|c| c.status == CheckStatus::Pass)
        .count();
    let warn_count = report.checks.len() - pass_count;
    lines.push("-".repeat(92));
    lines.push(format!("Summary: {pass_count} PASS, {warn_count} WARN"));
    lines.join("\n")
}

async fn cmd_doctor(as_json: bool, model_dir: Option<&Path>) -> Result<()> {
    let chip = detect_chip_profile().clone();
    let effective_pool_size = default_pool_size();
    let concurrency_override = std::env::var("ANE_SIDECAR_CONCURRENCY")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let cache_dir = default_cache_dir();
    let cache_result = check_cache_dir_writable(&cache_dir);

    let (ioreport_available, gpu_power_watts) = tokio::task::spawn_blocking(|| {
        let mut sampler = match PowerSampler::new() {
            Some(s) => s,
            None => return (false, None),
        };
        thread::sleep(Duration::from_millis(200));
        let watts = sampler.sample_delta().gpu_power_watts;
        (true, watts)
    })
    .await?;

    let gpu_telemetry = tokio::task::spawn_blocking(sample_gpu_telemetry).await?;

    let effective_models_dir = model_dir
        .map(Path::to_path_buf)
        .unwrap_or_else(default_models_dir);
    let (installed, invalid_models) = match scan_models_in_dir(&effective_models_dir) {
        Ok(pair) => pair,
        Err(err) => (
            Vec::new(),
            vec![(effective_models_dir.clone(), err.to_string())],
        ),
    };
    let mut model_audits = tokio::task::spawn_blocking(move || {
        installed
            .into_iter()
            .map(|(dir, manifest)| {
                if manifest.kind == ModelKind::MultimodalClip {
                    let vision_file = manifest.vision_model_file.as_deref();
                    let text_file = manifest.text_model_file.as_deref();
                    let (Some(vf), Some(tf)) = (vision_file, text_file) else {
                        return DoctorModelAudit {
                            name: manifest.name,
                            path: dir.display().to_string(),
                            function: Some("vision+text".to_string()),
                            status: CheckStatus::Warn,
                            ane_op_pct: None,
                            gpu_ops: None,
                            cpu_ops: None,
                            total_ops: None,
                            detail: "CLIP manifest missing vision_model_file or text_model_file"
                                .to_string(),
                        };
                    };
                    let vision_res = audit_model_function(
                        &dir.join(vf),
                        ComputeTarget::CpuAndNeuralEngine,
                        None,
                    );
                    let text_res = audit_model_function(
                        &dir.join(tf),
                        ComputeTarget::CpuAndNeuralEngine,
                        None,
                    );
                    return match (vision_res, text_res) {
                        (Ok(vr), Ok(tr)) => {
                            let total_ops = vr.total_ops + tr.total_ops;
                            let ane_ops = vr.ane_ops + tr.ane_ops;
                            let gpu_ops = vr.gpu_ops + tr.gpu_ops;
                            let cpu_ops = vr.cpu_ops + tr.cpu_ops;
                            let ane_op_pct = if total_ops > 0 {
                                (ane_ops as f64 / total_ops as f64) * 100.0
                            } else {
                                0.0
                            };
                            let status = if vr.gpu_ops == 0 && tr.gpu_ops == 0 {
                                CheckStatus::Pass
                            } else {
                                CheckStatus::Warn
                            };
                            let detail = format!(
                                "vision: ane={:.1}% gpu={} cpu={}, text: ane={:.1}% gpu={} cpu={}",
                                vr.ane_op_pct,
                                vr.gpu_ops,
                                vr.cpu_ops,
                                tr.ane_op_pct,
                                tr.gpu_ops,
                                tr.cpu_ops
                            );
                            DoctorModelAudit {
                                name: manifest.name,
                                path: dir.display().to_string(),
                                function: Some("vision+text".to_string()),
                                status,
                                ane_op_pct: Some(ane_op_pct),
                                gpu_ops: Some(gpu_ops),
                                cpu_ops: Some(cpu_ops),
                                total_ops: Some(total_ops),
                                detail,
                            }
                        }
                        (vr, tr) => {
                            let mut errs = Vec::new();
                            if let Err(e) = vr {
                                errs.push(format!("vision: {e}"));
                            }
                            if let Err(e) = tr {
                                errs.push(format!("text: {e}"));
                            }
                            DoctorModelAudit {
                                name: manifest.name,
                                path: dir.display().to_string(),
                                function: Some("vision+text".to_string()),
                                status: CheckStatus::Warn,
                                ane_op_pct: None,
                                gpu_ops: None,
                                cpu_ops: None,
                                total_ops: None,
                                detail: format!("audit failed: {}", errs.join("; ")),
                            }
                        }
                    };
                }
                if let Some(stage_files) = read_stage_files(&dir) {
                    let mut agg: Option<ComputePlanReport> = None;
                    let mut first_err = None;
                    for sf in &stage_files {
                        match audit_model_function(
                            &dir.join(sf),
                            ComputeTarget::CpuAndNeuralEngine,
                            None,
                        ) {
                            Ok(r) => match agg.as_mut() {
                                None => agg = Some(r),
                                Some(a) => {
                                    a.total_ops += r.total_ops;
                                    a.ane_ops += r.ane_ops;
                                    a.cpu_ops += r.cpu_ops;
                                    a.gpu_ops += r.gpu_ops;
                                    a.unknown_ops += r.unknown_ops;
                                    if a.total_ops > 0 {
                                        a.ane_op_pct =
                                            (a.ane_ops as f64 / a.total_ops as f64) * 100.0;
                                        a.cpu_op_pct =
                                            (a.cpu_ops as f64 / a.total_ops as f64) * 100.0;
                                        a.gpu_op_pct =
                                            (a.gpu_ops as f64 / a.total_ops as f64) * 100.0;
                                    }
                                }
                            },
                            Err(e) => {
                                first_err = Some(e);
                                break;
                            }
                        }
                    }
                    let res = match (first_err, agg) {
                        (Some(e), _) => Err(e),
                        (None, Some(r)) => Ok(r),
                        (None, None) => Err(anyhow::anyhow!("no stage_files audited")),
                    };
                    return classify_model_audit(
                        &manifest.name,
                        &dir,
                        Some(format!("{} stages", stage_files.len())),
                        res,
                    );
                }
                let model_path = dir.join(&manifest.model_file);
                let fn_name = select_audit_function(&manifest);
                let audit_res = audit_model_function(
                    &model_path,
                    ComputeTarget::CpuAndNeuralEngine,
                    fn_name.as_deref(),
                );
                classify_model_audit(&manifest.name, &dir, fn_name, audit_res)
            })
            .collect::<Vec<_>>()
    })
    .await?;

    for (bad_dir, err_msg) in invalid_models {
        let dir_name = bad_dir
            .file_name()
            .and_then(|n| n.to_str())
            .map(ToString::to_string)
            .unwrap_or_else(|| bad_dir.display().to_string());
        model_audits.push(DoctorModelAudit {
            name: dir_name,
            path: bad_dir.display().to_string(),
            function: Some("manifest".to_string()),
            status: CheckStatus::Warn,
            ane_op_pct: None,
            gpu_ops: None,
            cpu_ops: None,
            total_ops: None,
            detail: format!("invalid manifest: {err_msg}"),
        });
    }

    let report = build_doctor_report(
        chip,
        effective_pool_size,
        concurrency_override,
        &cache_dir,
        cache_result,
        ioreport_available,
        gpu_power_watts,
        gpu_telemetry,
        model_audits,
    );

    if as_json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        println!("{}", render_doctor_table(&report));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Live TUI monitor (`ane-sidecar top`)
// ---------------------------------------------------------------------------

fn parse_http_url(base_url: &str, suffix: &str) -> Result<(String, u16, String)> {
    let trimmed = base_url.trim().trim_end_matches('/');
    let rest = if let Some(s) = trimmed.strip_prefix("http://") {
        s
    } else if trimmed.starts_with("https://") {
        bail!("HTTPS is not supported by minimal top poller (use http://)");
    } else {
        trimmed
    };

    let (authority, base_path) = match rest.find('/') {
        Some(idx) => (&rest[..idx], &rest[idx..]),
        None => (rest, ""),
    };
    ensure!(!authority.is_empty(), "empty host in URL '{base_url}'");

    let (host, port) = if let Some(ipv6) = authority.strip_prefix('[') {
        let (h, after) = ipv6
            .split_once(']')
            .with_context(|| format!("invalid IPv6 host in URL '{base_url}'"))?;
        let port = if let Some(p_str) = after.strip_prefix(':') {
            p_str
                .parse::<u16>()
                .with_context(|| format!("invalid port in URL '{base_url}'"))?
        } else {
            80
        };
        (h.to_string(), port)
    } else if let Some((h, p_str)) = authority.rsplit_once(':') {
        let port = p_str
            .parse::<u16>()
            .with_context(|| format!("invalid port in URL '{base_url}'"))?;
        (h.to_string(), port)
    } else {
        (authority.to_string(), 80)
    };

    let path = format!("{}{}", base_path.trim_end_matches('/'), suffix);
    Ok((host, port, path))
}

fn decode_chunked_body(raw: &[u8]) -> Option<Vec<u8>> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    loop {
        let rel_end = raw[pos..].windows(2).position(|w| w == b"\r\n")?;
        let size_line = std::str::from_utf8(&raw[pos..pos + rel_end]).ok()?;
        let size_hex = size_line.split(';').next()?.trim();
        let chunk_len = usize::from_str_radix(size_hex, 16).ok()?;
        pos += rel_end + 2;
        if chunk_len == 0 {
            return Some(out);
        }
        if pos + chunk_len + 2 > raw.len() {
            return None;
        }
        out.extend_from_slice(&raw[pos..pos + chunk_len]);
        pos += chunk_len + 2;
    }
}

fn fetch_server_stats(base_url: &str) -> Option<Value> {
    let (host, port, path) = parse_http_url(base_url, "/v1/stats").ok()?;
    let addr = (host.as_str(), port).to_socket_addrs().ok()?.next()?;
    let timeout = Duration::from_millis(250);
    let mut stream = TcpStream::connect_timeout(&addr, timeout).ok()?;
    let _ = stream.set_read_timeout(Some(timeout));
    let _ = stream.set_write_timeout(Some(timeout));

    let host_header = if host.contains(':') {
        format!("[{host}]:{port}")
    } else {
        format!("{host}:{port}")
    };
    let req = format!("GET {path} HTTP/1.1\r\nHost: {host_header}\r\nConnection: close\r\n\r\n");
    stream.write_all(req.as_bytes()).ok()?;

    let mut resp = Vec::with_capacity(4096);
    stream.read_to_end(&mut resp).ok()?;
    let split = resp.windows(4).position(|w| w == b"\r\n\r\n")?;
    let headers = String::from_utf8_lossy(&resp[..split]);
    let first_line = headers.lines().next()?;
    if !first_line.contains(" 200 ") && !first_line.ends_with(" 200") {
        return None;
    }
    let body_raw = &resp[split + 4..];
    let is_chunked = headers.lines().any(|line| {
        let lower = line.to_ascii_lowercase();
        lower.starts_with("transfer-encoding:") && lower.contains("chunked")
    });
    let body = if is_chunked {
        decode_chunked_body(body_raw)?
    } else {
        body_raw.to_vec()
    };
    serde_json::from_slice::<Value>(&body).ok()
}

fn format_ascii_bar(ratio: f64, width: usize) -> String {
    let clamped = if ratio.is_finite() {
        ratio.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let filled = (clamped * (width as f64)).round() as usize;
    let empty = width.saturating_sub(filled);
    format!("{}{}", "█".repeat(filled), "░".repeat(empty))
}

fn truncate_display(text: &str, max_chars: usize) -> String {
    if max_chars == 0 {
        return String::new();
    }
    let char_count = text.chars().count();
    if char_count <= max_chars {
        return text.to_string();
    }
    if max_chars == 1 {
        return "…".to_string();
    }
    let mut out: String = text.chars().take(max_chars - 1).collect();
    out.push('…');
    out
}

fn format_tops(tops: f32) -> String {
    if (tops - tops.round()).abs() < 0.05 {
        format!("{tops:.0}")
    } else {
        format!("{tops:.1}")
    }
}

fn format_chip_summary(chip: &ChipProfile, pool_size: usize) -> String {
    let mut parts = vec![chip.chip_name.clone()];
    if chip.memory_gb > 0 {
        parts.push(format!("{}GB", chip.memory_gb));
    }
    if chip.ane_tops_estimate > 0.0 {
        parts.push(format!("~{} TOPS", format_tops(chip.ane_tops_estimate)));
    }
    parts.push(format!("pool={pool_size}"));
    parts.join(" · ")
}

fn box_line(inner_width: usize, text: &str) -> String {
    let char_len = text.chars().count();
    let content: String = if char_len > inner_width {
        text.chars().take(inner_width).collect()
    } else {
        let pad = inner_width - char_len;
        format!("{text}{}", " ".repeat(pad))
    };
    format!("│ {content} │")
}

fn render_top_dashboard(
    gpu: &GpuSnapshot,
    power_watts: Option<f64>,
    models: &[(PathBuf, ModelManifest)],
    url: &str,
    server_stats: Option<&Value>,
    interval_ms: u64,
    chip_summary: &str,
) -> String {
    const INNER: usize = 76;
    const BAR_W: usize = 24;
    let border_top = format!("┌{}┐", "─".repeat(INNER + 2));
    let border_mid = format!("├{}┤", "─".repeat(INNER + 2));
    let border_bot = format!("└{}┘", "─".repeat(INNER + 2));

    let mut lines = Vec::with_capacity(28);
    lines.push(border_top);

    let status_tag = if server_stats.is_some() {
        "SERVER ONLINE"
    } else {
        "STANDALONE"
    };
    lines.push(box_line(
        INNER,
        &format!("ane-sidecar top   |   interval: {interval_ms}ms   |   mode: {status_tag}"),
    ));
    lines.push(box_line(INNER, &truncate_display(chip_summary, INNER)));
    lines.push(border_mid.clone());

    // GPU Power (W)
    let power_scale_w = 20.0;
    let (power_bar, power_label) = match power_watts {
        Some(w) => (
            format_ascii_bar(w / power_scale_w, BAR_W),
            format!("{w:>6.2} W  (scale {power_scale_w:.0}W)"),
        ),
        None => (
            format_ascii_bar(0.0, BAR_W),
            "   n/a    (IOReport)".to_string(),
        ),
    };
    lines.push(box_line(
        INNER,
        &format!("GPU Power (W)     [{power_bar}] {power_label}"),
    ));

    // GPU Utilization %
    let (util_bar, util_label) = match gpu.device_util_pct {
        Some(u) => (format_ascii_bar(u / 100.0, BAR_W), format!("{u:>5.1}%")),
        None => (format_ascii_bar(0.0, BAR_W), "  n/a ".to_string()),
    };
    let sub_util = match (gpu.renderer_util_pct, gpu.tiler_util_pct) {
        (Some(r), Some(t)) => format!("  (ren {r:.0}% / til {t:.0}%)"),
        _ => String::new(),
    };
    lines.push(box_line(
        INNER,
        &format!("GPU Utilization   [{util_bar}] {util_label}{sub_util}"),
    ));

    // Unified Memory In-Use (GB)
    let gib = 1024.0 * 1024.0 * 1024.0;
    let (mem_bar, mem_label) = match (gpu.in_use_memory_bytes, gpu.alloc_memory_bytes) {
        (Some(used), Some(alloc)) if alloc > 0 => {
            let used_gb = (used as f64) / gib;
            let alloc_gb = (alloc as f64) / gib;
            (
                format_ascii_bar(used_gb / alloc_gb, BAR_W),
                format!("{used_gb:>5.2} / {alloc_gb:.2} GB"),
            )
        }
        (Some(used), _) => {
            let used_gb = (used as f64) / gib;
            (
                format_ascii_bar(used_gb / 16.0, BAR_W),
                format!("{used_gb:>5.2} GB in-use"),
            )
        }
        _ => (format_ascii_bar(0.0, BAR_W), "  n/a".to_string()),
    };
    lines.push(box_line(
        INNER,
        &format!("Unified Mem GPU   [{mem_bar}] {mem_label}"),
    ));

    lines.push(border_mid.clone());
    lines.push(box_line(INNER, &format!("Server Stats ({url}/v1/stats)")));
    if let Some(stats) = server_stats {
        let reqs = stats
            .get("requests_served")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let embed_reqs = stats
            .get("embed_requests")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let rerank_reqs = stats
            .get("rerank_requests")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let tok_emb = stats
            .get("total_tokens_embedded")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let tok_rer = stats
            .get("total_tokens_reranked")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let avg_ms = stats
            .get("avg_latency_ms")
            .and_then(Value::as_f64)
            .unwrap_or(0.0);
        let uptime = stats
            .get("uptime_secs")
            .and_then(Value::as_f64)
            .unwrap_or(0.0);
        lines.push(box_line(
            INNER,
            &format!(
                "  Requests: {reqs} total (embed={embed_reqs}, rerank={rerank_reqs})  uptime={uptime:.1}s"
            ),
        ));
        lines.push(box_line(
            INNER,
            &format!("  Tokens  : embedded={tok_emb}, reranked={tok_rer}  avg_lat={avg_ms:.2} ms"),
        ));
    } else {
        lines.push(box_line(
            INNER,
            "  Offline (not reachable; displaying local hardware telemetry)",
        ));
    }

    lines.push(border_mid);
    lines.push(box_line(
        INNER,
        &format!("Local Models ({} installed)", models.len()),
    ));
    if models.is_empty() {
        lines.push(box_line(INNER, "  (none found)"));
    } else {
        for (_dir, m) in models.iter().take(8) {
            let kind = match m.kind {
                ModelKind::Embedding => "embed",
                ModelKind::Reranker => "rerank",
                ModelKind::MultimodalClip => "clip",
            };
            let ane_pct = extract_ane_op_pct(m)
                .map(|v| format!("{v:.1}%"))
                .unwrap_or_else(|| "n/a".to_string());
            let batches = m
                .batch_sizes
                .as_ref()
                .filter(|b| !b.is_empty())
                .map(|b| {
                    let s = b
                        .iter()
                        .map(|n| n.to_string())
                        .collect::<Vec<_>>()
                        .join(",");
                    format!("b=[{s}]")
                })
                .unwrap_or_else(|| "b=[1]".to_string());
            let name_col = truncate_display(&m.name, 30);
            let batch_col = truncate_display(&batches, 13);
            lines.push(box_line(
                INNER,
                &format!(
                    "  {name_col:<30} {kind:<6} d={:<4} {batch_col:<13} ANE={ane_pct:>6}",
                    m.dim
                ),
            ));
        }
        if models.len() > 8 {
            lines.push(box_line(
                INNER,
                &format!("  ... and {} more", models.len() - 8),
            ));
        }
    }

    lines.push(border_bot);
    lines.join("\n")
}

async fn cmd_top(
    url: String,
    interval_ms: u64,
    once: bool,
    model_dir: Option<&Path>,
) -> Result<()> {
    let interval = Duration::from_millis(interval_ms.max(100));
    let models = list_models_with_dir(model_dir).unwrap_or_default();
    let chip_summary = format_chip_summary(detect_chip_profile(), default_pool_size());

    // Keep the PowerSampler alive on a dedicated blocking cycle so we get clean energy deltas.
    let mut power_sampler = tokio::task::spawn_blocking(PowerSampler::new)
        .await
        .ok()
        .flatten();

    if once {
        let start = Instant::now();
        let url_clone = url.clone();
        let server_stats = tokio::task::spawn_blocking(move || fetch_server_stats(&url_clone))
            .await
            .ok()
            .flatten();
        let remaining = interval.saturating_sub(start.elapsed());
        if !remaining.is_zero() {
            tokio::time::sleep(remaining).await;
        }
        let (gpu, power_watts) = tokio::task::spawn_blocking(move || {
            let gpu = sample_gpu_telemetry();
            let watts = power_sampler
                .as_mut()
                .and_then(|s| s.sample_delta().gpu_power_watts);
            (gpu, watts)
        })
        .await?;
        let frame = render_top_dashboard(
            &gpu,
            power_watts,
            &models,
            &url,
            server_stats.as_ref(),
            interval_ms,
            &chip_summary,
        );
        println!("{frame}");
        return Ok(());
    }

    let sampler_slot = Arc::new(std::sync::Mutex::new(power_sampler));
    loop {
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {
                println!("\x1b[0m");
                let _ = std::io::stdout().flush();
                break;
            }
            _ = tokio::time::sleep(interval) => {
                let url_clone = url.clone();
                let sampler_ref = Arc::clone(&sampler_slot);
                let (gpu, power_watts, server_stats) = tokio::task::spawn_blocking(move || {
                    let gpu = sample_gpu_telemetry();
                    let watts = sampler_ref
                        .lock()
                        .ok()
                        .and_then(|mut guard| guard.as_mut().and_then(|s| s.sample_delta().gpu_power_watts));
                    let stats = fetch_server_stats(&url_clone);
                    (gpu, watts, stats)
                })
                .await?;
                let frame = render_top_dashboard(
                    &gpu,
                    power_watts,
                    &models,
                    &url,
                    server_stats.as_ref(),
                    interval_ms,
                    &chip_summary,
                );
                print!("\x1b[2J\x1b[H{frame}\nPress Ctrl+C to exit.\n");
                let _ = std::io::stdout().flush();
            }
        }
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// MCP auto-installer (`ane-sidecar install-mcp`)
// ---------------------------------------------------------------------------

fn shell_quote(s: &str) -> String {
    if !s.is_empty()
        && s.bytes().all(|b| {
            b.is_ascii_alphanumeric() || matches!(b, b'/' | b'-' | b'_' | b'.' | b':' | b'=')
        })
    {
        s.to_string()
    } else {
        format!("'{}'", s.replace('\'', "'\\''"))
    }
}

fn toml_escape(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"")
}

fn format_install_mcp_claude_command(exe: &Path, workspace: &Path) -> String {
    format!(
        "claude mcp add ane-sidecar -- {} mcp --workspace {}",
        shell_quote(&exe.display().to_string()),
        shell_quote(&workspace.display().to_string())
    )
}

fn format_install_mcp_codex_toml(exe: &Path, workspace: &Path) -> String {
    let exe_esc = toml_escape(&exe.display().to_string());
    let ws_esc = toml_escape(&workspace.display().to_string());
    format!(
        "[mcp_servers.ane-sidecar]\ncommand = \"{exe_esc}\"\nargs = [\"mcp\", \"--workspace\", \"{ws_esc}\"]\n"
    )
}

fn merge_mcp_json(
    existing: Option<&str>,
    exe: &Path,
    workspace: &Path,
    config_label: &str,
) -> Result<String> {
    let mut root: Map<String, Value> = match existing {
        Some(raw) if !raw.trim().is_empty() => {
            let parsed: Value = serde_json::from_str(raw)
                .with_context(|| format!("existing {config_label} is not valid JSON"))?;
            match parsed {
                Value::Object(map) => map,
                _ => bail!("existing {config_label} root must be a JSON object"),
            }
        }
        _ => Map::new(),
    };

    let servers_entry = root
        .entry("mcpServers".to_string())
        .or_insert_with(|| Value::Object(Map::new()));
    let servers_obj = servers_entry.as_object_mut().with_context(|| {
        format!("existing {config_label} 'mcpServers' field must be a JSON object")
    })?;

    servers_obj.insert(
        "ane-sidecar".to_string(),
        json!({
            "command": exe.display().to_string(),
            "args": ["mcp", "--workspace", workspace.display().to_string()]
        }),
    );

    let mut rendered = serde_json::to_string_pretty(&Value::Object(root))?;
    rendered.push('\n');
    Ok(rendered)
}

fn merge_cursor_mcp_json(existing: Option<&str>, exe: &Path, workspace: &Path) -> Result<String> {
    merge_mcp_json(existing, exe, workspace, ".cursor/mcp.json")
}

fn merge_vscode_mcp_json(existing: Option<&str>, exe: &Path, workspace: &Path) -> Result<String> {
    let mut root: Map<String, Value> = match existing {
        Some(raw) if !raw.trim().is_empty() => {
            let parsed: Value =
                serde_json::from_str(raw).context("existing .vscode/mcp.json is not valid JSON")?;
            match parsed {
                Value::Object(map) => map,
                _ => bail!("existing .vscode/mcp.json root must be a JSON object"),
            }
        }
        _ => Map::new(),
    };

    let servers_entry = root
        .entry("servers".to_string())
        .or_insert_with(|| Value::Object(Map::new()));
    let servers_obj = servers_entry
        .as_object_mut()
        .context("existing .vscode/mcp.json 'servers' field must be a JSON object")?;

    servers_obj.insert(
        "ane-sidecar".to_string(),
        json!({
            "type": "stdio",
            "command": exe.display().to_string(),
            "args": ["mcp", "--workspace", workspace.display().to_string()]
        }),
    );

    let mut rendered = serde_json::to_string_pretty(&Value::Object(root))?;
    rendered.push('\n');
    Ok(rendered)
}

fn merge_codex_mcp_toml(existing: Option<&str>, exe: &Path, workspace: &Path) -> String {
    let block = format_install_mcp_codex_toml(exe, workspace);
    let raw = match existing {
        Some(s) if !s.trim().is_empty() => s,
        _ => return block,
    };

    let mut kept_lines: Vec<&str> = Vec::new();
    let mut skipping = false;
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with('[') && trimmed.ends_with(']') {
            let section = trimmed[1..trimmed.len() - 1].trim();
            if section == "mcp_servers.ane-sidecar"
                || section.starts_with("mcp_servers.ane-sidecar.")
            {
                skipping = true;
                continue;
            }
            skipping = false;
        }
        if !skipping {
            kept_lines.push(line);
        }
    }

    while kept_lines.last().is_some_and(|l| l.trim().is_empty()) {
        kept_lines.pop();
    }

    if kept_lines.is_empty() {
        block
    } else {
        format!("{}\n\n{block}", kept_lines.join("\n"))
    }
}

fn write_file_atomic(path: &Path, content: &str) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .with_context(|| format!("failed to create {}", parent.display()))?;
    }
    let fname = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("config");
    let tmp_path = path.with_file_name(format!(".{fname}.tmp-{}", std::process::id()));
    fs::write(&tmp_path, content)
        .with_context(|| format!("failed to write temporary file {}", tmp_path.display()))?;
    fs::rename(&tmp_path, path).with_context(|| {
        format!(
            "failed to rename {} -> {}",
            tmp_path.display(),
            path.display()
        )
    })
}

fn home_dir() -> Result<PathBuf> {
    std::env::var_os("HOME")
        .map(PathBuf::from)
        .context("HOME environment variable is not set")
}

fn antigravity_mcp_config_path() -> Result<PathBuf> {
    Ok(home_dir()?
        .join(".gemini")
        .join("config")
        .join("mcp_config.json"))
}

fn workbuddy_mcp_config_path() -> Result<PathBuf> {
    Ok(home_dir()?.join(".workbuddy-ai").join("mcp.json"))
}

fn codex_config_toml_path() -> Result<PathBuf> {
    Ok(home_dir()?.join(".codex").join("config.toml"))
}

fn trae_mcp_config_path() -> Result<PathBuf> {
    Ok(home_dir()?
        .join("Library")
        .join("Application Support")
        .join("Trae")
        .join("User")
        .join("mcp.json"))
}

fn write_or_preview_config(
    client_label: &str,
    path: &Path,
    content: &str,
    dry_run: bool,
) -> Result<()> {
    if dry_run {
        println!("# Dry run ({client_label}): would write {}", path.display());
        print!("{content}");
    } else {
        write_file_atomic(path, content)?;
        println!("Wrote {client_label} MCP config to {}", path.display());
    }
    Ok(())
}

fn install_mcp_json_client(
    client_label: &str,
    mcp_path: &Path,
    exe: &Path,
    ws: &Path,
    dry_run: bool,
) -> Result<()> {
    let label = mcp_path.display().to_string();
    let existing = if mcp_path.is_file() {
        Some(fs::read_to_string(mcp_path).with_context(|| format!("failed to read {label}"))?)
    } else {
        None
    };
    let merged = merge_mcp_json(existing.as_deref(), exe, ws, &label)?;
    write_or_preview_config(client_label, mcp_path, &merged, dry_run)
}

fn install_mcp_codex_client(exe: &Path, ws: &Path, dry_run: bool) -> Result<()> {
    let path = codex_config_toml_path()?;
    let existing = if path.is_file() {
        Some(
            fs::read_to_string(&path)
                .with_context(|| format!("failed to read {}", path.display()))?,
        )
    } else {
        None
    };
    let merged = merge_codex_mcp_toml(existing.as_deref(), exe, ws);
    write_or_preview_config("Codex", &path, &merged, dry_run)
}

fn install_mcp_vscode_client(exe: &Path, ws: &Path, dry_run: bool) -> Result<()> {
    let path = ws.join(".vscode").join("mcp.json");
    let existing = if path.is_file() {
        Some(
            fs::read_to_string(&path)
                .with_context(|| format!("failed to read {}", path.display()))?,
        )
    } else {
        None
    };
    let merged = merge_vscode_mcp_json(existing.as_deref(), exe, ws)?;
    write_or_preview_config("VS Code", &path, &merged, dry_run)
}

fn cmd_install_mcp(client: McpClient, workspace: Option<PathBuf>, dry_run: bool) -> Result<()> {
    let raw_exe = std::env::current_exe().context("failed to resolve current executable path")?;
    let exe = fs::canonicalize(&raw_exe).unwrap_or(raw_exe);

    let raw_ws = workspace.unwrap_or_else(|| PathBuf::from("."));
    let ws = fs::canonicalize(&raw_ws)
        .with_context(|| format!("workspace path does not exist: {}", raw_ws.display()))?;

    match client {
        McpClient::ClaudeCode => {
            let cmd = format_install_mcp_claude_command(&exe, &ws);
            let json_cfg = merge_cursor_mcp_json(None, &exe, &ws)?;
            println!("# Claude Code MCP setup (run in your terminal):");
            println!("{cmd}\n");
            println!("# Or add to ~/.claude.json:");
            print!("{json_cfg}");
        }
        McpClient::Cursor => {
            let mcp_path = ws.join(".cursor").join("mcp.json");
            let existing = if mcp_path.is_file() {
                Some(
                    fs::read_to_string(&mcp_path)
                        .with_context(|| format!("failed to read {}", mcp_path.display()))?,
                )
            } else {
                None
            };
            let merged = merge_cursor_mcp_json(existing.as_deref(), &exe, &ws)?;
            write_or_preview_config("Cursor", &mcp_path, &merged, dry_run)?;
        }
        McpClient::Codex => {
            install_mcp_codex_client(&exe, &ws, dry_run)?;
        }
        McpClient::Trae => {
            let mcp_path = trae_mcp_config_path()?;
            install_mcp_json_client("Trae", &mcp_path, &exe, &ws, dry_run)?;
        }
        McpClient::Antigravity => {
            let mcp_path = antigravity_mcp_config_path()?;
            install_mcp_json_client("Antigravity", &mcp_path, &exe, &ws, dry_run)?;
        }
        McpClient::Workbuddy => {
            let mcp_path = workbuddy_mcp_config_path()?;
            install_mcp_json_client("WorkBuddy", &mcp_path, &exe, &ws, dry_run)?;
        }
        McpClient::Vscode => {
            install_mcp_vscode_client(&exe, &ws, dry_run)?;
        }
        McpClient::All => {
            let home = home_dir()?;
            let mut installed = Vec::new();
            if home.join(".gemini").join("config").is_dir() {
                let p = antigravity_mcp_config_path()?;
                install_mcp_json_client("Antigravity", &p, &exe, &ws, dry_run)?;
                installed.push("antigravity");
            }
            if home.join(".workbuddy-ai").is_dir() {
                let p = workbuddy_mcp_config_path()?;
                install_mcp_json_client("WorkBuddy", &p, &exe, &ws, dry_run)?;
                installed.push("workbuddy");
            }
            if home.join(".codex").is_dir() {
                install_mcp_codex_client(&exe, &ws, dry_run)?;
                installed.push("codex");
            }
            if let Ok(trae_path) = trae_mcp_config_path() {
                if trae_path.parent().is_some_and(Path::is_dir) {
                    install_mcp_json_client("Trae", &trae_path, &exe, &ws, dry_run)?;
                    installed.push("trae");
                }
            }
            install_mcp_vscode_client(&exe, &ws, dry_run)?;
            installed.push("vscode");
            if ws.join(".cursor").is_dir() {
                let p = ws.join(".cursor").join("mcp.json");
                install_mcp_json_client("Cursor", &p, &exe, &ws, dry_run)?;
                installed.push("cursor");
            }
            println!(
                "# {} MCP for {} client(s): {}",
                if dry_run {
                    "Would configure"
                } else {
                    "Configured"
                },
                installed.len(),
                installed.join(", ")
            );
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Agent skill installer (`ane-sidecar install-skill`)
// ---------------------------------------------------------------------------

fn render_ane_sidecar_skill_md() -> &'static str {
    r#"---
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
"#
}

fn skill_install_path(home: &Path, client: SkillClient) -> PathBuf {
    match client {
        SkillClient::Antigravity => home
            .join(".gemini")
            .join("config")
            .join("skills")
            .join("ane-sidecar")
            .join("SKILL.md"),
        SkillClient::Workbuddy => home
            .join(".workbuddy-ai")
            .join("skills")
            .join("ane-sidecar")
            .join("SKILL.md"),
        SkillClient::Codex => home
            .join(".codex")
            .join("skills")
            .join("ane-sidecar")
            .join("SKILL.md"),
        SkillClient::All => unreachable!("SkillClient::All expands to individual targets"),
    }
}

fn cmd_install_skill(client: SkillClient, dry_run: bool) -> Result<()> {
    let home = home_dir()?;
    let content = render_ane_sidecar_skill_md();

    let targets: Vec<(&str, SkillClient)> = match client {
        SkillClient::Antigravity => vec![("Antigravity", SkillClient::Antigravity)],
        SkillClient::Workbuddy => vec![("WorkBuddy", SkillClient::Workbuddy)],
        SkillClient::Codex => vec![("Codex", SkillClient::Codex)],
        SkillClient::All => {
            let mut list = Vec::new();
            if home.join(".gemini").join("config").is_dir() {
                list.push(("Antigravity", SkillClient::Antigravity));
            }
            if home.join(".workbuddy-ai").is_dir() {
                list.push(("WorkBuddy", SkillClient::Workbuddy));
            }
            if home.join(".codex").is_dir() {
                list.push(("Codex", SkillClient::Codex));
            }
            list
        }
    };

    if targets.is_empty() {
        bail!("no supported agent config directories found (~/.gemini/config, ~/.workbuddy-ai, ~/.codex)");
    }

    for (label, target) in targets {
        let dest = skill_install_path(&home, target);
        if dry_run {
            println!("# Dry run ({label}): would write {}", dest.display());
        } else {
            write_file_atomic(&dest, content)?;
            println!("Wrote {label} skill to {}", dest.display());
        }
    }
    if dry_run {
        println!("\n{content}");
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Antigravity native plugin installer (`ane-sidecar install-plugin`)
// ---------------------------------------------------------------------------

fn render_plugin_json() -> String {
    let val = json!({
        "name": "ane-sidecar",
        "description": "Apple Neural Engine hybrid semantic search, token-budget context packer, cross-agent shared memory, and multimodal image search (0 GPU ops).",
        "author": {
            "name": "ANE-Sidecar Contributors",
            "url": "https://github.com/BGBGBGPHD/ane-sidecar"
        },
        "homepage": "https://github.com/BGBGBGPHD/ane-sidecar",
        "repository": {
            "type": "git",
            "url": "https://github.com/BGBGBGPHD/ane-sidecar"
        }
    });
    let mut s = serde_json::to_string_pretty(&val).expect("plugin.json serializable");
    s.push('\n');
    s
}

fn render_plugin_mcp_config(exe: &Path, workspace: Option<&Path>) -> String {
    let mut args = vec!["mcp".to_string()];
    if let Some(ws) = workspace {
        args.push("--workspace".to_string());
        args.push(ws.display().to_string());
    }
    let val = json!({
        "mcpServers": {
            "ane-sidecar": {
                "command": exe.display().to_string(),
                "args": args
            }
        }
    });
    let mut s = serde_json::to_string_pretty(&val).expect("mcp_config.json serializable");
    s.push('\n');
    s
}

fn render_plugin_hooks_json() -> &'static str {
    include_str!("../../../plugins/ane-sidecar/hooks.json")
}

fn render_plugin_session_register_sh() -> &'static str {
    include_str!("../../../plugins/ane-sidecar/scripts/session_register.sh")
}

fn render_plugin_rules_agents_md() -> &'static str {
    include_str!("../../../plugins/ane-sidecar/rules/AGENTS.md")
}

fn install_plugin_files(
    plugin_dir: &Path,
    exe: &Path,
    workspace: Option<&Path>,
    dry_run: bool,
) -> Result<Vec<PathBuf>> {
    let files: Vec<(PathBuf, String, bool)> = vec![
        (plugin_dir.join("plugin.json"), render_plugin_json(), false),
        (
            plugin_dir.join("mcp_config.json"),
            render_plugin_mcp_config(exe, workspace),
            false,
        ),
        (
            plugin_dir.join("hooks.json"),
            render_plugin_hooks_json().to_string(),
            false,
        ),
        (
            plugin_dir.join("scripts").join("session_register.sh"),
            render_plugin_session_register_sh().to_string(),
            true,
        ),
        (
            plugin_dir.join("rules").join("AGENTS.md"),
            render_plugin_rules_agents_md().to_string(),
            false,
        ),
        (
            plugin_dir
                .join("skills")
                .join("ane-sidecar")
                .join("SKILL.md"),
            render_ane_sidecar_skill_md().to_string(),
            false,
        ),
    ];

    let mut paths = Vec::with_capacity(files.len());
    for (dest, content, executable) in files {
        if dry_run {
            println!("# Dry run (plugin): would write {}", dest.display());
        } else {
            write_file_atomic(&dest, &content)?;
            #[cfg(unix)]
            if executable {
                use std::os::unix::fs::PermissionsExt;
                fs::set_permissions(&dest, fs::Permissions::from_mode(0o755))
                    .with_context(|| format!("failed to chmod 0755 {}", dest.display()))?;
            }
            #[cfg(not(unix))]
            let _ = executable;
        }
        paths.push(dest);
    }
    Ok(paths)
}

fn cmd_install_plugin(workspace: Option<PathBuf>, dry_run: bool) -> Result<()> {
    let raw_exe = std::env::current_exe().context("failed to resolve current executable path")?;
    let exe = fs::canonicalize(&raw_exe).unwrap_or(raw_exe);
    let canon_ws = match workspace {
        Some(raw) => Some(
            fs::canonicalize(&raw)
                .with_context(|| format!("workspace path does not exist: {}", raw.display()))?,
        ),
        None => None,
    };

    let plugin_dir = home_dir()?
        .join(".gemini")
        .join("config")
        .join("plugins")
        .join("ane-sidecar");
    let paths = install_plugin_files(&plugin_dir, &exe, canon_ws.as_deref(), dry_run)?;
    if !dry_run {
        println!(
            "Installed Antigravity native plugin to {} ({} files).",
            plugin_dir.display(),
            paths.len()
        );
        println!(
            "Note: Open Customizations / Plugins in Antigravity (or restart) to load/enable 'ane-sidecar'."
        );
    } else {
        println!(
            "# Dry run: would install {} files into {}",
            paths.len(),
            plugin_dir.display()
        );
    }
    Ok(())
}

fn extract_ane_op_pct(manifest: &ModelManifest) -> Option<f64> {
    let plan = manifest.compute_plan.as_ref()?;
    plan.get("ane_op_pct").and_then(Value::as_f64)
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
struct CatalogRow {
    name: String,
    hf_id: String,
    kind: String,
    dim: usize,
    max_length: usize,
    quantize: String,
    approx_size_mb: u32,
    installed: bool,
    installed_path: Option<String>,
    description: String,
}

fn build_catalog_rows(
    catalog: &[ModelCatalogEntry],
    installed: &[(PathBuf, ModelManifest)],
) -> Vec<CatalogRow> {
    catalog
        .iter()
        .map(|entry| {
            let match_info = installed
                .iter()
                .find(|(_, m)| m.name.eq_ignore_ascii_case(entry.name));
            CatalogRow {
                name: entry.name.to_string(),
                hf_id: entry.hf_id.to_string(),
                kind: entry.kind.to_string(),
                dim: entry.dim,
                max_length: entry.max_length,
                quantize: entry.quantize.to_string(),
                approx_size_mb: entry.approx_size_mb,
                installed: match_info.is_some(),
                installed_path: match_info.map(|(p, _)| p.display().to_string()),
                description: entry.description.to_string(),
            }
        })
        .collect()
}

fn render_catalog_table(rows: &[CatalogRow]) -> String {
    let mut lines = Vec::with_capacity(rows.len() * 2 + 2);
    lines.push(format!(
        "{:<11} {:<30} {:<9} {:>5} {:>6} {:<5} {:>7}  {}",
        "status", "name", "kind", "dim", "ctx", "quant", "size", "description"
    ));
    lines.push("-".repeat(120));
    for r in rows {
        let status = if r.installed {
            "[installed]"
        } else {
            "[available]"
        };
        let dim_str = if r.dim > 0 {
            r.dim.to_string()
        } else {
            "-".to_string()
        };
        let size_str = format!("~{}MB", r.approx_size_mb);
        lines.push(format!(
            "{:<11} {:<30} {:<9} {:>5} {:>6} {:<5} {:>7}  {}",
            status,
            truncate_display(&r.name, 30),
            r.kind,
            dim_str,
            r.max_length,
            r.quantize,
            size_str,
            r.description
        ));
    }
    lines.join("\n")
}

fn cmd_models_catalog(as_json: bool, model_dir: Option<&Path>) -> Result<()> {
    let installed = list_models_with_dir(model_dir).unwrap_or_default();
    let rows = build_catalog_rows(model_catalog(), &installed);

    if as_json {
        println!("{}", serde_json::to_string_pretty(&rows)?);
        return Ok(());
    }

    println!("{}", render_catalog_table(&rows));
    Ok(())
}

fn cmd_models_list(as_json: bool, model_dir: Option<&Path>) -> Result<()> {
    let models = list_models_with_dir(model_dir)?;

    if as_json {
        let rows: Vec<Value> = models
            .into_iter()
            .map(|(dir, m)| {
                let ane_op_pct = extract_ane_op_pct(&m);
                let dim = if m.kind == ModelKind::MultimodalClip && m.dim == 0 {
                    512
                } else {
                    m.dim
                };
                let mut obj = Map::new();
                obj.insert("name".to_string(), json!(m.name));
                obj.insert("hf_id".to_string(), json!(m.hf_id));
                obj.insert("kind".to_string(), json!(m.kind));
                obj.insert("dim".to_string(), json!(dim));
                obj.insert("buckets".to_string(), json!(m.buckets));
                obj.insert("batch_sizes".to_string(), json!(m.batch_sizes));
                if let Some(ref vf) = m.vision_model_file {
                    obj.insert("vision_model_file".to_string(), json!(vf));
                }
                if let Some(ref tf) = m.text_model_file {
                    obj.insert("text_model_file".to_string(), json!(tf));
                }
                obj.insert("ane_op_pct".to_string(), json!(ane_op_pct));
                obj.insert("path".to_string(), json!(dir.display().to_string()));
                Value::Object(obj)
            })
            .collect();
        println!("{}", serde_json::to_string_pretty(&rows)?);
        return Ok(());
    }

    if models.is_empty() {
        println!("No local models found.");
        return Ok(());
    }

    println!(
        "{:<24} {:<15} {:>5} {:<24} {:>9}",
        "name", "kind", "dim", "buckets / files", "ane_op%"
    );
    println!("{}", "-".repeat(83));
    for (_dir, m) in models {
        let kind = match m.kind {
            ModelKind::Embedding => "embedding",
            ModelKind::Reranker => "reranker",
            ModelKind::MultimodalClip => "multimodal_clip",
        };
        let dim = if m.kind == ModelKind::MultimodalClip && m.dim == 0 {
            512
        } else {
            m.dim
        };
        let buckets_or_files = if m.kind == ModelKind::MultimodalClip {
            match (m.vision_model_file.as_deref(), m.text_model_file.as_deref()) {
                (Some(v), Some(t)) => format!("{v} + {t}"),
                (Some(v), None) => v.to_string(),
                (None, Some(t)) => t.to_string(),
                (None, None) => "vision + text".to_string(),
            }
        } else if m.stateful && m.buckets.is_empty() {
            format!(
                "chunk={} max={}",
                m.stateful_chunk_size.unwrap_or(512),
                m.max_length
            )
        } else {
            m.buckets
                .iter()
                .map(|b| b.to_string())
                .collect::<Vec<_>>()
                .join(",")
        };
        let ane_pct = extract_ane_op_pct(&m)
            .map(|v| format!("{v:.1}%"))
            .unwrap_or_else(|| "n/a".to_string());
        println!(
            "{:<24} {:<15} {:>5} {:<24} {:>9}",
            m.name, kind, dim, buckets_or_files, ane_pct
        );
    }
    Ok(())
}

fn cmd_embed_image(
    path: PathBuf,
    model: String,
    compute: String,
    as_json: bool,
    model_dir: Option<&Path>,
) -> Result<()> {
    let target: ComputeTarget = compute.parse()?;
    let dir = resolve_model_with_dir(&model, model_dir)?;
    let engine = AneClipEngine::load(&dir, target)?;
    let start = Instant::now();
    let embedding = engine.embed_image(&path)?;
    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;

    if as_json {
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({
                "object": "embedding",
                "model": model,
                "path": path.display().to_string(),
                "compute_target": target.to_string(),
                "elapsed_ms": elapsed_ms,
                "dim": embedding.len(),
                "embedding": embedding
            }))?
        );
        return Ok(());
    }

    let preview: Vec<String> = embedding
        .iter()
        .take(6)
        .map(|v| format!("{v:.4}"))
        .collect();
    println!(
        "CLIP image embedding: {} | target: {} | dim={} | {:.2} ms | [{} ...]",
        path.display(),
        target,
        embedding.len(),
        elapsed_ms,
        preview.join(", ")
    );
    Ok(())
}

fn cmd_search_images(
    dir_path: PathBuf,
    query: String,
    top_k: usize,
    model: String,
    compute: String,
    as_json: bool,
    model_dir: Option<&Path>,
) -> Result<()> {
    let target: ComputeTarget = compute.parse()?;
    let model_path = resolve_model_with_dir(&model, model_dir)?;
    let engine = AneClipEngine::load(&model_path, target)?;
    let start = Instant::now();
    let hits = engine.search_images_in_dir(&dir_path, &query, top_k)?;
    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;

    if as_json {
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({
                "query": query,
                "dir": dir_path.display().to_string(),
                "model": model,
                "compute_target": target.to_string(),
                "elapsed_ms": elapsed_ms,
                "hits": hits
            }))?
        );
        return Ok(());
    }

    println!(
        "Image search: \"{query}\" in {} ({} hits, {:.2} ms)",
        dir_path.display(),
        hits.len(),
        elapsed_ms
    );
    for (i, hit) in hits.iter().enumerate() {
        println!(
            "  [{}] score={:.4}  {}",
            i + 1,
            hit.score,
            hit.path.display()
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    fn sample_manifest() -> ModelManifest {
        let mut fn_names = BTreeMap::new();
        fn_names.insert("64".to_string(), "legacy_64".to_string());
        fn_names.insert("128".to_string(), "legacy_128".to_string());

        let mut batch_fns = BTreeMap::new();
        batch_fns.insert("1x64".to_string(), "b1_s64".to_string());
        batch_fns.insert("1x128".to_string(), "b1_s128".to_string());
        batch_fns.insert("8x128".to_string(), "b8_s128".to_string());

        ModelManifest {
            name: "test-embed".to_string(),
            hf_id: "org/test-embed".to_string(),
            kind: ModelKind::Embedding,
            pooling: ane_engine::PoolingMode::Cls,
            dim: 384,
            buckets: vec![64, 128],
            max_length: 512,
            normalize: true,
            query_prefix: None,
            model_file: "model.mlpackage".to_string(),
            tokenizer_file: "tokenizer.json".to_string(),
            compute_plan: Some(json!({ "ane_op_pct": 97.5 })),
            shape_mode: None,
            function_names: Some(fn_names),
            mask_input: Some("mask_bias".to_string()),
            mask_dtype: Some("float16".to_string()),
            batch_sizes: Some(vec![1, 8]),
            batch_functions: Some(batch_fns),
            compat_mode: None,
            bucket_files: None,
            quantize: None,
            vision_model_file: None,
            text_model_file: None,
            stateful: false,
            stateful_chunk_size: None,
            pad_token_id: None,
        }
    }

    #[test]
    fn resolve_bench_function_matches_and_errors_with_available_pairs() {
        let m = sample_manifest();
        assert_eq!(
            resolve_bench_function(&m, 8, 128).unwrap().as_deref(),
            Some("b8_s128")
        );
        assert_eq!(
            resolve_bench_function(&m, 1, 64).unwrap().as_deref(),
            Some("b1_s64")
        );

        let err = resolve_bench_function(&m, 16, 128).unwrap_err().to_string();
        assert!(err.contains("1x64"), "err={err}");
        assert!(err.contains("1x128"), "err={err}");
        assert!(err.contains("8x128"), "err={err}");

        let mut legacy = sample_manifest();
        legacy.batch_functions = None;
        assert_eq!(
            resolve_bench_function(&legacy, 1, 128).unwrap().as_deref(),
            Some("legacy_128")
        );
        let err_legacy = resolve_bench_function(&legacy, 4, 128)
            .unwrap_err()
            .to_string();
        assert!(err_legacy.contains("1x128"), "err={err_legacy}");

        let mut plain = sample_manifest();
        plain.batch_functions = None;
        plain.function_names = None;
        assert_eq!(resolve_bench_function(&plain, 1, 128).unwrap(), None);
        assert!(resolve_bench_function(&plain, 2, 128).is_err());
    }

    #[test]
    fn select_audit_function_prefers_b1_s128_then_128_then_first() {
        let m = sample_manifest();
        assert_eq!(select_audit_function(&m).as_deref(), Some("b1_s128"));

        let mut named = sample_manifest();
        named.batch_functions = Some(BTreeMap::from([(
            "b1_s128".to_string(),
            "entry_b1_s128".to_string(),
        )]));
        assert_eq!(
            select_audit_function(&named).as_deref(),
            Some("entry_b1_s128")
        );

        let mut only_fn = sample_manifest();
        only_fn.batch_functions = None;
        assert_eq!(
            select_audit_function(&only_fn).as_deref(),
            Some("legacy_128")
        );

        let mut fallback = sample_manifest();
        fallback.batch_functions = Some(BTreeMap::from([(
            "8x256".to_string(),
            "b8_s256".to_string(),
        )]));
        fallback.function_names = None;
        assert_eq!(select_audit_function(&fallback).as_deref(), Some("b8_s256"));

        // qwen3-style buckets: [128, 512, 1024]
        let mut qwen = sample_manifest();
        qwen.name = "qwen3-embedding-0.6b-int8".to_string();
        qwen.buckets = vec![128, 512, 1024];
        qwen.batch_functions = Some(BTreeMap::from([
            ("1x128".to_string(), "b1_s128".to_string()),
            ("1x512".to_string(), "b1_s512".to_string()),
            ("1x1024".to_string(), "b1_s1024".to_string()),
        ]));
        qwen.function_names = None;
        assert_eq!(select_audit_function(&qwen).as_deref(), Some("b1_s128"));
        assert_eq!(
            resolve_bench_function(&qwen, 1, 128).unwrap().as_deref(),
            Some("b1_s128")
        );
        assert_eq!(
            resolve_bench_function(&qwen, 1, 512).unwrap().as_deref(),
            Some("b1_s512")
        );
        assert_eq!(
            resolve_bench_function(&qwen, 1, 1024).unwrap().as_deref(),
            Some("b1_s1024")
        );

        // Numeric bucket ordering even when lexicographically "1024" < "512"
        let mut long_ctx = sample_manifest();
        long_ctx.buckets = vec![512, 1024];
        long_ctx.batch_functions = None;
        long_ctx.function_names = Some(BTreeMap::from([
            ("1024".to_string(), "fn_1024".to_string()),
            ("512".to_string(), "fn_512".to_string()),
        ]));
        assert_eq!(select_audit_function(&long_ctx).as_deref(), Some("fn_512"));
        assert_eq!(
            resolve_bench_function(&long_ctx, 1, 512)
                .unwrap()
                .as_deref(),
            Some("fn_512")
        );
        assert_eq!(
            resolve_bench_function(&long_ctx, 1, 1024)
                .unwrap()
                .as_deref(),
            Some("fn_1024")
        );
    }

    #[test]
    fn make_synthetic_tokens_builds_batched_shapes() {
        let (ids, mask) = make_synthetic_tokens(4, 16);
        assert_eq!(ids.len(), 64);
        assert_eq!(mask.len(), 64);
        for row in 0..4 {
            assert_eq!(ids[row * 16], 101);
            assert_eq!(ids[row * 16 + 15], 102);
        }
        assert!(mask.iter().all(|&v| v == 1));
    }

    #[test]
    fn bench_report_serializes_required_fields() {
        let report = BenchReport {
            model: "m".to_string(),
            compute_target: "cpu_and_neural_engine".to_string(),
            batch_size: 8,
            workers: 2,
            seq_len: 128,
            calls: 10,
            iters: 10,
            items_processed: 80,
            warmup: 2,
            duration_secs_target: None,
            elapsed_secs: 0.5,
            avg_ms: 50.0,
            avg_item_ms: 6.25,
            p50_ms: 49.0,
            p95_ms: 55.0,
            min_ms: 45.0,
            max_ms: 56.0,
            throughput_per_sec: 160.0,
            gpu_samples: 5,
            avg_gpu_util_pct: Some(1.0),
            max_gpu_util_pct: Some(2.0),
            gpu_power_watts: Some(0.42),
            ane_op_pct: Some(98.0),
            ane_cost_pct: Some(99.0),
            gpu_op_pct: Some(1.0),
            cpu_op_pct: Some(1.0),
        };
        let v = serde_json::to_value(&report).unwrap();
        assert_eq!(v["calls"], 10);
        assert_eq!(v["iters"], 10);
        assert_eq!(v["batch_size"], 8);
        assert_eq!(v["workers"], 2);
        assert_eq!(v["items_processed"], 80);
        assert_eq!(v["gpu_power_watts"], 0.42);
        assert_eq!(v["gpu_op_pct"], 1.0);
        assert_eq!(v["cpu_op_pct"], 1.0);
    }

    #[test]
    fn top_helpers_parse_urls_chunks_and_render_dashboard() {
        let (host, port, path) = parse_http_url("http://127.0.0.1:8765/", "/v1/stats").unwrap();
        assert_eq!(host, "127.0.0.1");
        assert_eq!(port, 8765);
        assert_eq!(path, "/v1/stats");

        let chunked = b"5\r\nhello\r\n6\r\n world\r\n0\r\n\r\n";
        assert_eq!(
            decode_chunked_body(chunked).as_deref(),
            Some(&b"hello world"[..])
        );

        let gpu = GpuSnapshot {
            device_util_pct: Some(25.0),
            renderer_util_pct: Some(20.0),
            tiler_util_pct: Some(10.0),
            in_use_memory_bytes: Some(2 * 1024 * 1024 * 1024),
            alloc_memory_bytes: Some(8 * 1024 * 1024 * 1024),
            gpu_power_watts: Some(3.5),
        };
        let mut multi = sample_manifest();
        multi.name = "paraphrase-multilingual-minilm".to_string();
        multi.dim = 384;
        multi.batch_sizes = Some(vec![1, 8, 16]);
        let mut qwen = sample_manifest();
        qwen.name = "qwen3-embedding-0.6b-int8".to_string();
        qwen.dim = 1024;
        qwen.batch_sizes = Some(vec![1, 4]);
        let models = vec![
            (PathBuf::from("/tmp/m1"), multi),
            (PathBuf::from("/tmp/m2"), qwen),
        ];
        let stats = json!({
            "requests_served": 12,
            "embed_requests": 10,
            "rerank_requests": 2,
            "total_tokens_embedded": 512,
            "total_tokens_reranked": 128,
            "avg_latency_ms": 4.2,
            "uptime_secs": 30.5
        });
        let chip = ane_coreml::build_chip_profile("Apple M4", 16 * 1024 * 1024 * 1024, 10, "15.2");
        let chip_summary = format_chip_summary(&chip, 2);
        assert_eq!(chip_summary, "Apple M4 · 16GB · ~38 TOPS · pool=2");
        let dash = render_top_dashboard(
            &gpu,
            Some(3.5),
            &models,
            "http://127.0.0.1:8765",
            Some(&stats),
            1000,
            &chip_summary,
        );
        assert!(dash.contains("Apple M4 · 16GB · ~38 TOPS · pool=2"));
        assert!(dash.contains("GPU Power (W)"));
        assert!(dash.contains("3.50 W"));
        assert!(dash.contains("GPU Utilization"));
        assert!(dash.contains("25.0%"));
        assert!(dash.contains("Unified Mem GPU"));
        assert!(dash.contains("paraphrase-multilingual-minilm"));
        assert!(dash.contains("qwen3-embedding-0.6b-int8"));
        assert!(dash.contains("ANE= 97.5%"));
        assert!(dash.contains("SERVER ONLINE"));
        for line in dash.lines() {
            assert_eq!(line.chars().count(), 80, "misaligned line: {line:?}");
        }
    }

    #[test]
    fn catalog_helper_marks_installed_and_renders_json_and_table() {
        let mut installed_m = sample_manifest();
        installed_m.name = "bge-small-en-v1.5".to_string();
        let installed = vec![(PathBuf::from("/models/bge-small-en-v1.5"), installed_m)];
        let rows = build_catalog_rows(model_catalog(), &installed);

        assert!(!rows.is_empty());
        let bge = rows
            .iter()
            .find(|r| r.name == "bge-small-en-v1.5")
            .expect("catalog should include bge-small-en-v1.5");
        assert!(bge.installed);
        assert_eq!(
            bge.installed_path.as_deref(),
            Some("/models/bge-small-en-v1.5")
        );

        let qwen = rows
            .iter()
            .find(|r| r.name == "qwen3-embedding-0.6b-int8")
            .expect("catalog should include qwen3-embedding-0.6b-int8");
        assert!(!qwen.installed);
        assert!(qwen.installed_path.is_none());

        let json_val = serde_json::to_value(&rows).unwrap();
        assert!(json_val.is_array());
        let table = render_catalog_table(&rows);
        assert!(table.contains("[installed]"));
        assert!(table.contains("[available]"));
        assert!(table.contains("qwen3-embedding-0.6b-int8"));
    }

    #[test]
    fn doctor_report_classifies_models_and_serializes_json() {
        let chip = ane_coreml::build_chip_profile("Apple M4", 16 * 1024 * 1024 * 1024, 10, "15.2");
        let good_plan = ComputePlanReport {
            model_path: "/models/good.mlmodelc".to_string(),
            compute_target: "cpu_and_neural_engine".to_string(),
            total_ops: 100,
            ane_ops: 95,
            cpu_ops: 5,
            gpu_ops: 0,
            unknown_ops: 0,
            ane_op_pct: 95.0,
            cpu_op_pct: 5.0,
            gpu_op_pct: 0.0,
            ane_cost_pct: 98.0,
            cpu_cost_pct: 2.0,
            gpu_cost_pct: 0.0,
            top_cpu_fallback_ops: vec![],
            preferred_device_summary: "ANE".to_string(),
        };
        let bad_plan = ComputePlanReport {
            gpu_ops: 2,
            gpu_op_pct: 2.0,
            ane_ops: 80,
            ane_op_pct: 80.0,
            ..good_plan.clone()
        };

        let m_pass = classify_model_audit(
            "bge-small-en-v1.5",
            Path::new("/models/bge"),
            Some("b1_s128".to_string()),
            Ok(good_plan),
        );
        assert_eq!(m_pass.status, CheckStatus::Pass);

        let m_warn = classify_model_audit(
            "gpu-leak-model",
            Path::new("/models/bad"),
            None,
            Ok(bad_plan),
        );
        assert_eq!(m_warn.status, CheckStatus::Warn);

        let gpu = GpuSnapshot {
            device_util_pct: Some(5.0),
            renderer_util_pct: Some(4.0),
            tiler_util_pct: Some(1.0),
            in_use_memory_bytes: Some(1024 * 1024 * 1024),
            alloc_memory_bytes: Some(4 * 1024 * 1024 * 1024),
            gpu_power_watts: Some(0.25),
        };
        let report = build_doctor_report(
            chip,
            2,
            None,
            Path::new("/tmp/cache"),
            Ok(()),
            true,
            Some(0.25),
            gpu,
            vec![m_pass, m_warn],
        );
        assert_eq!(report.status, CheckStatus::Warn);

        let val = serde_json::to_value(&report).unwrap();
        assert_eq!(val["status"], "WARN");
        assert_eq!(val["chip"]["chip_name"], "Apple M4");
        assert_eq!(val["chip"]["supports_multifunction"], true);
        assert_eq!(val["effective_pool_size"], 2);
        assert_eq!(val["cache_writable"], true);
        assert_eq!(val["ioreport_available"], true);
        assert_eq!(val["gpu_power_watts"], 0.25);
        assert!(val["checks"].is_array());
        assert_eq!(val["models"].as_array().unwrap().len(), 2);

        let table = render_doctor_table(&report);
        assert!(table.contains("ane-sidecar doctor  [WARN]"));
        assert!(table.contains("[PASS]"));
        assert!(table.contains("[WARN]"));
        assert!(table.contains("bge-small-en-v1.5"));
        assert!(table.contains("gpu-leak-model"));
    }

    #[test]
    fn install_mcp_formats_and_merges_cursor_json() {
        let exe = Path::new("/usr/local/bin/ane-sidecar");
        let ws = Path::new("/tmp/my workspace");

        let claude = format_install_mcp_claude_command(exe, ws);
        assert!(claude.starts_with("claude mcp add ane-sidecar -- "));
        assert!(claude.contains("'/tmp/my workspace'"));

        let codex = format_install_mcp_codex_toml(exe, ws);
        assert!(codex.contains("[mcp_servers.ane-sidecar]"));
        assert!(codex.contains("command = \"/usr/local/bin/ane-sidecar\""));

        let existing = r#"{"mcpServers":{"other":{"command":"foo","args":[]}}}"#;
        let merged = merge_cursor_mcp_json(Some(existing), exe, ws).unwrap();
        let val: Value = serde_json::from_str(&merged).unwrap();
        assert_eq!(val["mcpServers"]["other"]["command"], "foo");
        assert_eq!(
            val["mcpServers"]["ane-sidecar"]["command"],
            "/usr/local/bin/ane-sidecar"
        );
        assert_eq!(
            val["mcpServers"]["ane-sidecar"]["args"],
            json!(["mcp", "--workspace", "/tmp/my workspace"])
        );

        assert!(merge_cursor_mcp_json(Some("[]"), exe, ws).is_err());
    }

    #[test]
    fn contains_cjk_detects_scripts() {
        assert!(!contains_cjk("hello world rust async"));
        assert!(contains_cjk("查找嵌入模型"));
        assert!(contains_cjk("検索クエリ"));
        assert!(contains_cjk("カタカナ"));
        assert!(contains_cjk("한국어 검색"));
        assert!(contains_cjk("hybrid search 中文"));
    }

    #[test]
    fn collect_allowed_roots_deduplicates_primary() {
        let roots = collect_allowed_roots(
            vec![PathBuf::from("/tmp/a"), PathBuf::from("/tmp/b")],
            Some(Path::new("/tmp/a")),
        );
        assert_eq!(roots.len(), 2);

        let roots = collect_allowed_roots(vec![PathBuf::from("/tmp/a")], Some(Path::new("/tmp/c")));
        assert_eq!(roots.len(), 2);
        assert!(roots.contains(&PathBuf::from("/tmp/c")));
    }

    #[test]
    fn trae_mcp_config_path_points_to_app_support() {
        let path = trae_mcp_config_path().unwrap();
        assert!(path.ends_with("Library/Application Support/Trae/User/mcp.json"));
    }

    #[test]
    fn resolve_default_or_explicit_model_honors_explicit_and_fallback() {
        // Explicit model name must never be overridden.
        assert_eq!(
            resolve_default_or_explicit_model(
                Some("  custom-model  ".to_string()),
                DEFAULT_EMBED_MODEL,
                Some(PREFERRED_4D_EMBED_MODEL),
                None,
            ),
            "custom-model"
        );
        // Empty temporary model dir must fall back cleanly to 3D base default.
        let empty = std::env::temp_dir().join(format!("ane-empty-models-{}", std::process::id()));
        let _ = fs::create_dir_all(&empty);
        assert_eq!(
            resolve_default_or_explicit_model(
                None,
                DEFAULT_EMBED_MODEL,
                Some(PREFERRED_4D_EMBED_MODEL),
                Some(&empty),
            ),
            DEFAULT_EMBED_MODEL
        );
        let _ = fs::remove_dir_all(&empty);
    }

    #[test]
    fn h2h_stats_and_report_serialization() {
        let (mean, stdev) = summarize_mean_stdev(&[10.0, 12.0, 14.0]);
        assert!((mean - 12.0).abs() < 1e-9);
        assert!((stdev - 2.0).abs() < 1e-9);
        assert_eq!(summarize_mean_stdev(&[42.0]), (42.0, 0.0));
        assert_eq!(summarize_mean_stdev(&[]), (0.0, 0.0));

        let lats: Vec<f64> = (1..=101).map(|i| i as f64).collect();
        let (p50, p95, p99) = summarize_percentiles(&lats);
        assert!((p50 - 51.0).abs() < 1e-9);
        assert!((p95 - 96.0).abs() < 1e-9);
        assert!((p99 - 100.0).abs() < 1e-9);

        let entry = build_h2h_entry(
            "ANE b=8 s=128".to_string(),
            "ane".to_string(),
            8,
            128,
            16,
            &[1000.0, 1100.0],
            &[6.0, 7.0, 8.0],
            &[0.01, 0.03],
            Some(99.5),
        );
        let report = H2hSuiteReport {
            suite: "h2h".to_string(),
            model: "bge-small-en-v1.5-ane4d".to_string(),
            chip: "Apple M4".to_string(),
            os_version: "macOS 27.2".to_string(),
            rounds: 2,
            entries: vec![entry],
        };
        let encoded = serde_json::to_string(&report).unwrap();
        let val: Value = serde_json::from_str(&encoded).unwrap();
        assert_eq!(val["suite"], "h2h");
        assert_eq!(val["entries"][0]["batch_size"], 8);
        assert_eq!(val["entries"][0]["gpu_power_watts_mean"], 0.02);
        let md = format_h2h_markdown(&report);
        assert!(md.contains("| ANE b=8 s=128 | ane | 8 | 128 |"));
        assert!(md.contains("0.02 W"));
    }

    #[test]
    fn select_up_models_handles_default_zh_int8_and_no_rerank() {
        assert_eq!(
            select_up_models(false, false, false),
            (PREFERRED_4D_EMBED_MODEL, Some(PREFERRED_4D_RERANK_MODEL))
        );
        assert_eq!(
            select_up_models(true, false, false),
            ("bge-small-zh-v1.5-ane4d", Some("bge-reranker-base-ane4d"))
        );
        assert_eq!(
            select_up_models(false, true, false),
            ("bge-small-en-v1.5-int8", Some(PREFERRED_4D_RERANK_MODEL))
        );
        assert_eq!(
            select_up_models(true, true, true),
            ("bge-small-zh-v1.5-ane4d", None)
        );
    }

    #[test]
    fn merge_mcp_json_handles_empty_and_existing_workbuddy() {
        let exe = Path::new("/usr/local/bin/ane-sidecar");
        let ws = Path::new("/tmp/project");

        // 0-byte empty file (like an unconfigured Antigravity mcp_config.json)
        let from_empty = merge_mcp_json(Some(""), exe, ws, "mcp_config.json").unwrap();
        let val: Value = serde_json::from_str(&from_empty).unwrap();
        assert_eq!(
            val["mcpServers"]["ane-sidecar"]["command"],
            "/usr/local/bin/ane-sidecar"
        );
        assert_eq!(
            val["mcpServers"]["ane-sidecar"]["args"],
            json!(["mcp", "--workspace", "/tmp/project"])
        );

        // Populated WorkBuddy mcp.json preserves sibling entries
        let existing = r#"{"mcpServers":{"designkit":{"command":"dk","args":[]}}}"#;
        let merged = merge_mcp_json(Some(existing), exe, ws, "mcp.json").unwrap();
        let val: Value = serde_json::from_str(&merged).unwrap();
        assert_eq!(val["mcpServers"]["designkit"]["command"], "dk");
        assert_eq!(
            val["mcpServers"]["ane-sidecar"]["command"],
            "/usr/local/bin/ane-sidecar"
        );
    }

    #[test]
    fn merge_vscode_mcp_json_preserves_servers_and_inputs() {
        let exe = Path::new("/usr/local/bin/ane-sidecar");
        let ws = Path::new("/tmp/project");
        let existing = r#"{"inputs":[{"id":"apiKey","type":"promptString"}],"servers":{"other":{"type":"stdio","command":"x"}}}"#;
        let merged = merge_vscode_mcp_json(Some(existing), exe, ws).unwrap();
        let val: Value = serde_json::from_str(&merged).unwrap();
        assert_eq!(val["inputs"][0]["id"], "apiKey");
        assert_eq!(val["servers"]["other"]["command"], "x");
        assert_eq!(val["servers"]["ane-sidecar"]["type"], "stdio");
        assert_eq!(
            val["servers"]["ane-sidecar"]["command"],
            "/usr/local/bin/ane-sidecar"
        );
        assert_eq!(
            val["servers"]["ane-sidecar"]["args"],
            json!(["mcp", "--workspace", "/tmp/project"])
        );
    }

    #[test]
    fn merge_codex_mcp_toml_appends_replaces_and_drops_subtables() {
        let exe = Path::new("/usr/local/bin/ane-sidecar");
        let ws1 = Path::new("/tmp/ws1");
        let ws2 = Path::new("/tmp/ws2");

        let base =
            "# user comment\nmodel = \"o3\"\n\n[mcp_servers.node_repl]\ncommand = \"node\"\n";
        let added = merge_codex_mcp_toml(Some(base), exe, ws1);
        assert!(added.contains("# user comment"));
        assert!(added.contains("[mcp_servers.node_repl]"));
        assert!(added.contains("args = [\"mcp\", \"--workspace\", \"/tmp/ws1\"]"));

        let with_subtable = format!(
            "{added}\n[mcp_servers.ane-sidecar.env]\nFOO = \"1\"\n\n[mcp_servers.other]\ncommand = \"other\"\n"
        );
        let replaced = merge_codex_mcp_toml(Some(&with_subtable), exe, ws2);
        assert!(!replaced.contains("/tmp/ws1"));
        assert!(!replaced.contains("[mcp_servers.ane-sidecar.env]"));
        assert!(replaced.contains("[mcp_servers.other]"));
        assert!(replaced.contains("args = [\"mcp\", \"--workspace\", \"/tmp/ws2\"]"));
        assert_eq!(replaced.matches("[mcp_servers.ane-sidecar]").count(), 1);
    }

    #[test]
    fn skill_md_and_install_paths_are_valid() {
        let md = render_ane_sidecar_skill_md();
        assert!(md.starts_with("---\nname: ane-sidecar\n"));
        for tool in [
            "ane_search",
            "ane_pack_context",
            "ane_remember",
            "ane_recall",
            "ane_forget",
            "ane_find_similar",
            "ane_search_images",
            "ane_rerank",
            "ane_index_path",
            "ane_status",
            "ane_audit",
        ] {
            assert!(md.contains(tool), "SKILL.md missing {tool}");
        }
        let home = Path::new("/tmp/fake-home");
        assert_eq!(
            skill_install_path(home, SkillClient::Antigravity),
            home.join(".gemini/config/skills/ane-sidecar/SKILL.md")
        );
        assert_eq!(
            skill_install_path(home, SkillClient::Workbuddy),
            home.join(".workbuddy-ai/skills/ane-sidecar/SKILL.md")
        );
        assert_eq!(
            skill_install_path(home, SkillClient::Codex),
            home.join(".codex/skills/ane-sidecar/SKILL.md")
        );
    }

    #[test]
    fn install_plugin_files_creates_valid_antigravity_bundle() {
        let dir = std::env::temp_dir().join(format!("ane-plugin-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let plugin_dir = dir.join("ane-sidecar");
        let exe = Path::new("/usr/local/bin/ane-sidecar");
        let ws = Path::new("/tmp/sample-ws");

        let paths = install_plugin_files(&plugin_dir, exe, Some(ws), false).unwrap();
        assert_eq!(paths.len(), 6);

        let pj: Value =
            serde_json::from_str(&fs::read_to_string(plugin_dir.join("plugin.json")).unwrap())
                .unwrap();
        assert_eq!(pj["name"], "ane-sidecar");

        let mc: Value =
            serde_json::from_str(&fs::read_to_string(plugin_dir.join("mcp_config.json")).unwrap())
                .unwrap();
        assert_eq!(
            mc["mcpServers"]["ane-sidecar"]["command"],
            "/usr/local/bin/ane-sidecar"
        );
        assert_eq!(
            mc["mcpServers"]["ane-sidecar"]["args"],
            json!(["mcp", "--workspace", "/tmp/sample-ws"])
        );

        let hj: Value =
            serde_json::from_str(&fs::read_to_string(plugin_dir.join("hooks.json")).unwrap())
                .unwrap();
        assert!(hj["ane-sidecar-session-register"]["SessionStart"].is_array());
        assert_eq!(hj["ane-sidecar-post-edit"]["enabled"], false);
        assert!(plugin_dir.join("rules/AGENTS.md").is_file());
        assert!(plugin_dir.join("skills/ane-sidecar/SKILL.md").is_file());
        assert!(plugin_dir.join("scripts/session_register.sh").is_file());

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(plugin_dir.join("scripts/session_register.sh"))
                .unwrap()
                .permissions()
                .mode();
            assert_ne!(mode & 0o111, 0, "session_register.sh must be executable");
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn daemon_and_register_workspace_cli_parse() {
        let parsed = Cli::try_parse_from(["ane-sidecar", "daemon", "status", "--json"]).unwrap();
        assert!(matches!(
            parsed.command,
            Commands::Daemon {
                action: DaemonAction::Status { json: true, .. }
            }
        ));

        let reg = Cli::try_parse_from([
            "ane-sidecar",
            "register-workspace",
            "/tmp/my-repo",
            "--quiet",
        ])
        .unwrap();
        assert!(matches!(
            reg.command,
            Commands::RegisterWorkspace {
                quiet: true,
                no_watch: false,
                ..
            }
        ));
    }

    #[test]
    fn up_watch_guard_skips_implicit_home_and_root() {
        let home = Path::new("/tmp/fake-home-ane-test");
        assert!(should_skip_implicit_up_watch(home, Some(home)));
        assert!(should_skip_implicit_up_watch(Path::new("/"), Some(home)));
        assert!(!should_skip_implicit_up_watch(
            &home.join("projects/demo"),
            Some(home)
        ));
    }
}
