//! High-level ANE embedding and reranking inference engine backed by `ane-coreml`.

pub mod embedding;
pub mod hub;
pub mod manifest;
pub mod reranker;
pub mod stateful_embedder;
pub mod vision;

pub use ane_coreml::{
    audit_model, audit_model_function, build_chip_profile, default_pool_size, detect_chip_profile,
    sample_gpu_telemetry, sample_gpu_telemetry_with_power, ChipGeneration, ChipProfile, ChipTier,
    ComputePlanReport, ComputeTarget, CoreMLModel, GpuSnapshot, PowerSampler, PowerSnapshot,
};
pub use embedding::{cosine_similarity, l2_normalize, AneEmbedder, EmbeddingOutput};
pub use hub::{
    default_hf_endpoint, default_hf_repo, default_model_base_url, default_models_dir,
    list_local_models, list_models_in_dir, model_catalog, pull_model, resolve_model_dir,
    scan_models_in_dir, ModelCatalogEntry, PullOptions,
};
pub use manifest::{ModelKind, ModelManifest, PoolingMode};
pub use reranker::{AneReranker, RerankResult};
pub use stateful_embedder::StatefulAneEmbedder;
pub use vision::{
    parse_bmp_to_rgb, preprocess_rgb_to_nchw, AneClipEngine, ImageSearchHit, CLIP_CONTEXT_LENGTH,
    CLIP_EMBEDDING_DIM, CLIP_IMAGE_SIZE, CLIP_MEAN, CLIP_STD,
};
