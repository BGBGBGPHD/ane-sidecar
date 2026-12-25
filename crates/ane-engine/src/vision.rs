//! ANE-accelerated multimodal CLIP Vision + Text inference engine.
//!
//! Loads paired `vision.mlpackage` and `text.mlpackage` CoreML artifacts alongside
//! `tokenizer.json` and `model_manifest.json` (e.g. `~/.ane-sidecar/models/clip-vit-base-patch32/`).
//! Image decoding and resizing use macOS native `/usr/bin/sips` into a temporary 224x224
//! uncompressed BMP parsed directly in pure Rust with zero external image crates.

use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{bail, ensure, Context, Result};
use serde::{Deserialize, Serialize};
use tokenizers::Tokenizer;
use tracing::{debug, warn};

use ane_coreml::{default_pool_size, ComputePlanReport, ComputeTarget, CoreMLModel, FeatureTensor};

use crate::embedding::{cosine_similarity, l2_normalize};

/// Default CLIP ViT-B/32 input image edge length.
pub const CLIP_IMAGE_SIZE: usize = 224;
/// Default CLIP text context length (including BOS and EOS tokens).
pub const CLIP_CONTEXT_LENGTH: usize = 77;
/// Default CLIP ViT-B/32 joint embedding dimensionality.
pub const CLIP_EMBEDDING_DIM: usize = 512;
/// Standard OpenAI CLIP RGB normalization mean.
pub const CLIP_MEAN: [f32; 3] = [0.48145466, 0.4578275, 0.40821073];
/// Standard OpenAI CLIP RGB normalization standard deviation.
#[allow(clippy::excessive_precision)]
pub const CLIP_STD: [f32; 3] = [0.26862954, 0.26130258, 0.27577711];

const SIPS_BIN: &str = "/usr/bin/sips";
const CLIP_CACHE_DIR: &str = ".ane-sidecar";
const CLIP_CACHE_FILE: &str = "clip-cache.json";
const DEFAULT_BOS_TOKEN_ID: i32 = 49406;
const DEFAULT_EOS_TOKEN_ID: i32 = 49407;

const BMP_FILE_HEADER_LEN: usize = 14;
const BMP_INFO_HEADER_MIN_LEN: usize = 40;
const BMP_MIN_HEADER_LEN: usize = BMP_FILE_HEADER_LEN + BMP_INFO_HEADER_MIN_LEN;
const BI_RGB: u32 = 0;
const BI_BITFIELDS: u32 = 3;

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Single ranked result from [`AneClipEngine::search_images_in_dir`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ImageSearchHit {
    pub path: PathBuf,
    pub score: f32,
}

/// Persistent CLIP image embedding cache entry keyed by relative path.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct ClipCacheEntry {
    mtime_secs: i64,
    #[serde(default)]
    mtime_nanos: u32,
    size_bytes: u64,
    model_name: String,
    embedding: Vec<f32>,
}

/// On-disk JSON cache stored at `<dir>/.ane-sidecar/clip-cache.json`.
#[derive(Debug, Default, Serialize, Deserialize)]
struct ClipCacheFile {
    #[serde(default)]
    entries: BTreeMap<String, ClipCacheEntry>,
}

fn clip_cache_path(dir: &Path) -> PathBuf {
    dir.join(CLIP_CACHE_DIR).join(CLIP_CACHE_FILE)
}

fn file_mtime_and_size(path: &Path) -> Result<(i64, u32, u64)> {
    let meta = fs::metadata(path)
        .with_context(|| format!("failed to stat image file '{}'", path.display()))?;
    let size_bytes = meta.len();
    let modified = meta
        .modified()
        .with_context(|| format!("failed to read mtime for '{}'", path.display()))?;
    let (mtime_secs, mtime_nanos) = match modified.duration_since(UNIX_EPOCH) {
        Ok(d) => (
            i64::try_from(d.as_secs()).unwrap_or(i64::MAX),
            d.subsec_nanos(),
        ),
        Err(e) => {
            let d = e.duration();
            (
                -i64::try_from(d.as_secs()).unwrap_or(i64::MAX),
                d.subsec_nanos(),
            )
        }
    };
    Ok((mtime_secs, mtime_nanos, size_bytes))
}

fn load_clip_cache(dir: &Path) -> ClipCacheFile {
    let path = clip_cache_path(dir);
    let Ok(raw) = fs::read_to_string(&path) else {
        return ClipCacheFile::default();
    };
    match serde_json::from_str::<ClipCacheFile>(&raw) {
        Ok(cache) => cache,
        Err(err) => {
            warn!(path = %path.display(), error = %err, "ignoring corrupt CLIP cache file");
            ClipCacheFile::default()
        }
    }
}

fn save_clip_cache_atomic(dir: &Path, cache: &ClipCacheFile) -> Result<()> {
    let cache_dir = dir.join(CLIP_CACHE_DIR);
    fs::create_dir_all(&cache_dir).with_context(|| {
        format!(
            "failed to create CLIP cache directory '{}'",
            cache_dir.display()
        )
    })?;
    let final_path = cache_dir.join(CLIP_CACHE_FILE);
    let pid = std::process::id();
    let seq = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp_path = cache_dir.join(format!("{CLIP_CACHE_FILE}.tmp-{pid}-{seq}"));
    let json = serde_json::to_vec(cache).context("failed to serialize CLIP cache JSON")?;
    fs::write(&tmp_path, &json).with_context(|| {
        format!(
            "failed to write temporary CLIP cache '{}'",
            tmp_path.display()
        )
    })?;
    if let Err(err) = fs::rename(&tmp_path, &final_path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(err).with_context(|| {
            format!(
                "failed to atomically rename CLIP cache '{}' -> '{}'",
                tmp_path.display(),
                final_path.display()
            )
        });
    }
    Ok(())
}

fn lookup_clip_cache<'a>(
    cache: &'a ClipCacheFile,
    rel_key: &str,
    mtime_secs: i64,
    mtime_nanos: u32,
    size_bytes: u64,
    model_name: &str,
    expected_dim: Option<usize>,
) -> Option<&'a [f32]> {
    let entry = cache.entries.get(rel_key)?;
    if entry.mtime_secs != mtime_secs
        || entry.mtime_nanos != mtime_nanos
        || entry.size_bytes != size_bytes
        || entry.model_name != model_name
        || entry.embedding.is_empty()
    {
        return None;
    }
    if expected_dim.is_some_and(|d| entry.embedding.len() != d) {
        return None;
    }
    Some(&entry.embedding)
}

/// Optional CLIP metadata read permissively from `model_manifest.json` / `manifest.json`.
#[derive(Debug, Default, Deserialize)]
struct ClipManifest {
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    vision_model_file: Option<String>,
    #[serde(default)]
    text_model_file: Option<String>,
    #[serde(default)]
    tokenizer_file: Option<String>,
    #[serde(default)]
    vision_input_name: Option<String>,
    #[serde(default)]
    vision_output_name: Option<String>,
    #[serde(default)]
    text_input_ids_name: Option<String>,
    #[serde(default)]
    text_attention_mask_name: Option<String>,
    #[serde(default)]
    text_output_name: Option<String>,
    #[serde(default, alias = "pixel_dtype", alias = "input_dtype")]
    vision_dtype: Option<String>,
    #[serde(default)]
    image_size: Option<usize>,
    #[serde(default, alias = "max_length")]
    context_length: Option<usize>,
    #[serde(default)]
    dim: Option<usize>,
    #[serde(default, alias = "image_mean")]
    mean: Option<[f32; 3]>,
    #[serde(default, alias = "image_std")]
    std: Option<[f32; 3]>,
    #[serde(default)]
    normalize: Option<bool>,
}

/// RAII guard that removes a temporary file when dropped.
struct TempFileGuard(PathBuf);

impl TempFileGuard {
    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

fn unique_temp_path(prefix: &str, ext: &str) -> PathBuf {
    let pid = std::process::id();
    let seq = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    std::env::temp_dir().join(format!("{prefix}-{pid}-{nanos}-{seq}.{ext}"))
}

/// Convert any macOS-supported image format (PNG/JPEG/WebP/HEIC/TIFF/...) into an
/// uncompressed `size x size` BMP buffer using `/usr/bin/sips`.
fn convert_image_to_bmp(image_path: &Path, size: usize) -> Result<Vec<u8>> {
    ensure!(
        image_path.is_file(),
        "image file does not exist: {}",
        image_path.display()
    );
    ensure!(size > 0, "target image size must be > 0");

    let temp = TempFileGuard(unique_temp_path("ane-clip", "bmp"));
    let size_arg = size.to_string();

    let output = Command::new(SIPS_BIN)
        .args(["-z", &size_arg, &size_arg, "-s", "format", "bmp"])
        .arg(image_path)
        .arg("--out")
        .arg(temp.path())
        .output()
        .with_context(|| {
            format!(
                "failed to invoke {SIPS_BIN} for image '{}'",
                image_path.display()
            )
        })?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let stdout = String::from_utf8_lossy(&output.stdout);
        bail!(
            "{SIPS_BIN} failed (status={}) for '{}': {} {}",
            output.status,
            image_path.display(),
            stderr.trim(),
            stdout.trim()
        );
    }

    let bytes = fs::read(temp.path()).with_context(|| {
        format!(
            "failed to read converted BMP '{}' for image '{}'",
            temp.path().display(),
            image_path.display()
        )
    })?;
    Ok(bytes)
}

#[inline]
fn read_u16_le(bytes: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes([bytes[offset], bytes[offset + 1]])
}

#[inline]
fn read_u32_le(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
    ])
}

#[inline]
fn read_i32_le(bytes: &[u8], offset: usize) -> i32 {
    i32::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
    ])
}

#[inline]
fn extract_masked_u8(pixel: u32, mask: u32, shift: u32, max_val: u32) -> u8 {
    let raw = (pixel & mask) >> shift;
    if max_val == 255 {
        raw as u8
    } else {
        ((raw as u64 * 255 + (max_val as u64 / 2)) / max_val as u64) as u8
    }
}

/// Parse an uncompressed 24-bit or 32-bit BMP (`BI_RGB` or `BI_BITFIELDS`, bottom-up or top-down,
/// with 4-byte row padding) into tightly packed top-down RGB bytes of length `width * height * 3`.
pub fn parse_bmp_to_rgb(bytes: &[u8]) -> Result<(Vec<u8>, usize, usize)> {
    ensure!(
        bytes.len() >= BMP_MIN_HEADER_LEN,
        "BMP data too short: {} bytes (expected at least {BMP_MIN_HEADER_LEN})",
        bytes.len()
    );
    ensure!(
        &bytes[0..2] == b"BM",
        "invalid BMP signature: expected 'BM', got {:?}",
        &bytes[0..2]
    );

    let pixel_offset = read_u32_le(bytes, 10) as usize;
    let dib_size = read_u32_le(bytes, 14) as usize;
    ensure!(
        dib_size >= BMP_INFO_HEADER_MIN_LEN,
        "unsupported BMP DIB header size {dib_size} (expected >= {BMP_INFO_HEADER_MIN_LEN})"
    );

    let raw_width = read_i32_le(bytes, 18);
    let raw_height = read_i32_le(bytes, 22);
    ensure!(raw_width > 0, "invalid BMP width: {raw_width}");
    ensure!(raw_height != 0, "invalid BMP height: 0");

    let planes = read_u16_le(bytes, 26);
    ensure!(
        planes == 1,
        "unsupported BMP plane count: {planes} (expected 1)"
    );

    let bpp = read_u16_le(bytes, 28);
    ensure!(
        bpp == 24 || bpp == 32,
        "unsupported BMP bit depth: {bpp} (expected 24 or 32)"
    );

    let compression = read_u32_le(bytes, 30);
    let bitfield_masks = match (bpp, compression) {
        (_, BI_RGB) => None,
        (32, BI_BITFIELDS) => {
            ensure!(
                bytes.len() >= BMP_MIN_HEADER_LEN + 12,
                "truncated BI_BITFIELDS BMP header ({} bytes)",
                bytes.len()
            );
            let r_mask = read_u32_le(bytes, BMP_MIN_HEADER_LEN);
            let g_mask = read_u32_le(bytes, BMP_MIN_HEADER_LEN + 4);
            let b_mask = read_u32_le(bytes, BMP_MIN_HEADER_LEN + 8);
            ensure!(
                r_mask != 0 && g_mask != 0 && b_mask != 0,
                "BI_BITFIELDS BMP has zero RGB channel mask (r={r_mask:#x}, g={g_mask:#x}, b={b_mask:#x})"
            );
            Some((r_mask, g_mask, b_mask))
        }
        _ => bail!("unsupported BMP compression {compression} for {bpp}-bit BMP"),
    };

    let width = usize::try_from(raw_width).context("BMP width overflows usize")?;
    let height =
        usize::try_from(raw_height.unsigned_abs()).context("BMP height overflows usize")?;
    let top_down = raw_height < 0;
    let bytes_per_pixel = (bpp / 8) as usize;

    let row_unpadded = width
        .checked_mul(bytes_per_pixel)
        .context("BMP row width overflow")?;
    let row_stride = row_unpadded
        .checked_add(3)
        .context("BMP row stride overflow")?
        & !3usize;

    let pixel_bytes_len = row_stride
        .checked_mul(height)
        .context("BMP pixel buffer size overflow")?;
    let pixel_end = pixel_offset
        .checked_add(pixel_bytes_len)
        .context("BMP pixel offset overflow")?;
    ensure!(
        pixel_end <= bytes.len(),
        "BMP pixel data truncated: need {pixel_end} bytes, got {}",
        bytes.len()
    );

    let out_len = width
        .checked_mul(height)
        .and_then(|px| px.checked_mul(3))
        .context("RGB output buffer size overflow")?;
    let mut rgb = vec![0u8; out_len];

    let pixel_data = &bytes[pixel_offset..pixel_end];

    if let Some((r_mask, g_mask, b_mask)) = bitfield_masks {
        let fast_bgra = r_mask == 0x00ff_0000 && g_mask == 0x0000_ff00 && b_mask == 0x0000_00ff;
        let r_shift = r_mask.trailing_zeros();
        let g_shift = g_mask.trailing_zeros();
        let b_shift = b_mask.trailing_zeros();
        let r_max = r_mask >> r_shift;
        let g_max = g_mask >> g_shift;
        let b_max = b_mask >> b_shift;

        for bmp_row in 0..height {
            let dst_y = if top_down {
                bmp_row
            } else {
                height - 1 - bmp_row
            };
            let src_row = &pixel_data[bmp_row * row_stride..bmp_row * row_stride + row_unpadded];
            let dst_row = &mut rgb[dst_y * width * 3..(dst_y + 1) * width * 3];

            if fast_bgra {
                for (src_px, dst_px) in src_row
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .zip(dst_row.as_chunks_mut::<3>().0.iter_mut())
                {
                    dst_px[0] = src_px[2];
                    dst_px[1] = src_px[1];
                    dst_px[2] = src_px[0];
                }
            } else {
                for (src_px, dst_px) in src_row
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .zip(dst_row.as_chunks_mut::<3>().0.iter_mut())
                {
                    let word = u32::from_le_bytes([src_px[0], src_px[1], src_px[2], src_px[3]]);
                    dst_px[0] = extract_masked_u8(word, r_mask, r_shift, r_max);
                    dst_px[1] = extract_masked_u8(word, g_mask, g_shift, g_max);
                    dst_px[2] = extract_masked_u8(word, b_mask, b_shift, b_max);
                }
            }
        }
    } else {
        for bmp_row in 0..height {
            let dst_y = if top_down {
                bmp_row
            } else {
                height - 1 - bmp_row
            };
            let src_row = &pixel_data[bmp_row * row_stride..bmp_row * row_stride + row_unpadded];
            let dst_row = &mut rgb[dst_y * width * 3..(dst_y + 1) * width * 3];

            for (src_px, dst_px) in src_row
                .chunks_exact(bytes_per_pixel)
                .zip(dst_row.as_chunks_mut::<3>().0.iter_mut())
            {
                dst_px[0] = src_px[2];
                dst_px[1] = src_px[1];
                dst_px[2] = src_px[0];
            }
        }
    }

    Ok((rgb, width, height))
}

/// Convert packed 224x224 RGB bytes (`[H, W, 3]`) into a CLIP-normalized planar NCHW
/// `f32` tensor of shape `[1, 3, 224, 224]` using standard OpenAI CLIP mean/std:
/// - `mean = [0.48145466, 0.4578275, 0.40821073]`
/// - `std  = [0.26862954, 0.26130258, 0.27577711]`
pub fn preprocess_rgb_to_nchw(rgb: &[u8], width: usize, height: usize) -> Result<Vec<f32>> {
    preprocess_rgb_to_nchw_with_stats(rgb, width, height, CLIP_IMAGE_SIZE, CLIP_MEAN, CLIP_STD)
}

fn preprocess_rgb_to_nchw_with_stats(
    rgb: &[u8],
    width: usize,
    height: usize,
    expected_size: usize,
    mean: [f32; 3],
    std: [f32; 3],
) -> Result<Vec<f32>> {
    ensure!(
        width == expected_size && height == expected_size,
        "expected {expected_size}x{expected_size} RGB image, got {width}x{height}"
    );
    ensure!(
        std.iter().all(|&s| s > 0.0 && s.is_finite()),
        "CLIP normalization std must be finite and positive: {std:?}"
    );

    let hw = width
        .checked_mul(height)
        .context("width * height overflow")?;
    let expected_rgb = hw.checked_mul(3).context("width * height * 3 overflow")?;
    ensure!(
        rgb.len() == expected_rgb,
        "RGB buffer length {} does not match {width}x{height}x3 ({expected_rgb})",
        rgb.len()
    );

    let mut out = vec![0.0f32; expected_rgb];
    let (r_plane, gb_planes) = out.split_at_mut(hw);
    let (g_plane, b_plane) = gb_planes.split_at_mut(hw);

    for (i, px) in rgb.as_chunks::<3>().0.iter().enumerate() {
        r_plane[i] = ((px[0] as f32 / 255.0) - mean[0]) / std[0];
        g_plane[i] = ((px[1] as f32 / 255.0) - mean[1]) / std[1];
        b_plane[i] = ((px[2] as f32 / 255.0) - mean[2]) / std[2];
    }

    Ok(out)
}

/// Build padded/truncated CLIP text token IDs and attention mask of length `context_length`:
/// `[BOS, content[..=context_length-2], EOS, PAD, ...]`.
fn format_clip_tokens(
    raw_ids: &[u32],
    context_length: usize,
    bos_id: i32,
    eos_id: i32,
    pad_id: i32,
) -> Result<(Vec<i32>, Vec<i32>)> {
    ensure!(
        context_length >= 2,
        "CLIP context_length must be >= 2, got {context_length}"
    );

    let mut input_ids = vec![pad_id; context_length];
    let mut attention_mask = vec![0i32; context_length];

    let max_content = context_length - 2;
    let used_content = raw_ids.len().min(max_content);

    input_ids[0] = bos_id;
    attention_mask[0] = 1;

    for (i, &id) in raw_ids.iter().take(used_content).enumerate() {
        input_ids[i + 1] = i32::try_from(id).context("token id overflows i32")?;
        attention_mask[i + 1] = 1;
    }

    let eos_pos = used_content + 1;
    input_ids[eos_pos] = eos_id;
    attention_mask[eos_pos] = 1;

    Ok((input_ids, attention_mask))
}

fn load_clip_manifest(model_dir: &Path) -> Result<ClipManifest> {
    let preferred = model_dir.join("model_manifest.json");
    let path = if preferred.is_file() {
        preferred
    } else {
        let legacy = model_dir.join("manifest.json");
        if legacy.is_file() {
            legacy
        } else {
            return Ok(ClipManifest::default());
        }
    };

    let raw = fs::read_to_string(&path)
        .with_context(|| format!("failed to read CLIP manifest {}", path.display()))?;
    serde_json::from_str(&raw)
        .with_context(|| format!("failed to parse CLIP manifest JSON {}", path.display()))
}

fn resolve_artifact_path(
    model_dir: &Path,
    manifest_entry: Option<&str>,
    candidates: &[&str],
    label: &str,
) -> Result<PathBuf> {
    if let Some(rel) = manifest_entry.map(str::trim).filter(|s| !s.is_empty()) {
        let p = model_dir.join(rel);
        ensure!(
            p.exists(),
            "CLIP {label} artifact declared in manifest does not exist: {}",
            p.display()
        );
        return Ok(p);
    }

    for candidate in candidates {
        let p = model_dir.join(candidate);
        if p.exists() {
            return Ok(p);
        }
    }

    bail!(
        "could not locate CLIP {label} artifact in '{}' (tried: {})",
        model_dir.display(),
        candidates.join(", ")
    );
}

fn pick_feature_name(
    available: &[String],
    manifest_override: Option<&str>,
    preferred: &[&str],
    label: &str,
) -> Result<String> {
    if let Some(name) = manifest_override.map(str::trim).filter(|s| !s.is_empty()) {
        return Ok(name.to_string());
    }
    for candidate in preferred {
        if let Some(found) = available.iter().find(|n| n.as_str() == *candidate) {
            return Ok(found.clone());
        }
    }
    available
        .first()
        .cloned()
        .with_context(|| format!("CoreML CLIP model declares no {label} features"))
}

fn pick_optional_feature_name(
    available: &[String],
    manifest_override: Option<&str>,
    preferred: &[&str],
) -> Option<String> {
    if let Some(name) = manifest_override.map(str::trim).filter(|s| !s.is_empty()) {
        if available.is_empty() || available.iter().any(|n| n == name) {
            return Some(name.to_string());
        }
        return None;
    }
    for candidate in preferred {
        if let Some(found) = available.iter().find(|n| n.as_str() == *candidate) {
            return Some(found.clone());
        }
    }
    None
}

fn parse_vision_dtype_f16(dtype: Option<&str>) -> bool {
    matches!(
        dtype.map(|d| d.trim().to_ascii_lowercase()).as_deref(),
        Some("float16" | "fp16" | "f16")
    )
}

fn resolve_token_id(tokenizer: &Tokenizer, candidates: &[&str], fallback: i32) -> i32 {
    for tok in candidates {
        if let Some(id) = tokenizer.token_to_id(tok) {
            if let Ok(id_i32) = i32::try_from(id) {
                return id_i32;
            }
        }
    }
    fallback
}

fn is_dtype_mismatch_error(err: &anyhow::Error) -> bool {
    let msg = err.to_string().to_ascii_lowercase();
    msg.contains("float16")
        || msg.contains("float32")
        || msg.contains("data type")
        || msg.contains("datatype")
        || msg.contains("dtype")
}

fn is_supported_image_extension(path: &Path) -> bool {
    matches!(
        path.extension()
            .and_then(|e| e.to_str())
            .map(|e| e.to_ascii_lowercase())
            .as_deref(),
        Some("png" | "jpg" | "jpeg" | "webp" | "heic")
    )
}

fn is_hidden_name(name: &std::ffi::OsStr) -> bool {
    name.to_string_lossy().starts_with('.')
}

/// Recursively collect supported image files (PNG/JPG/JPEG/WebP/HEIC) under `dir`,
/// skipping hidden directories and hidden files. Results are sorted deterministically.
fn collect_image_paths(dir: &Path) -> Result<Vec<PathBuf>> {
    ensure!(
        dir.is_dir(),
        "image search directory does not exist or is not a directory: {}",
        dir.display()
    );

    let mut out = Vec::new();
    let mut stack = vec![dir.to_path_buf()];

    while let Some(cur) = stack.pop() {
        let entries = match fs::read_dir(&cur) {
            Ok(rd) => rd,
            Err(err) => {
                warn!(dir = %cur.display(), error = %err, "skipping unreadable directory");
                continue;
            }
        };

        for entry in entries.flatten() {
            let name = entry.file_name();
            if is_hidden_name(&name) {
                continue;
            }
            let Ok(file_type) = entry.file_type() else {
                continue;
            };
            let path = entry.path();
            if file_type.is_dir() {
                stack.push(path);
            } else if file_type.is_file() && is_supported_image_extension(&path) {
                out.push(path);
            }
        }
    }

    out.sort();
    Ok(out)
}

/// Multimodal CLIP Vision + Text inference engine backed by CoreML/ANE.
pub struct AneClipEngine {
    model_name: String,
    vision_model: CoreMLModel,
    text_model: CoreMLModel,
    tokenizer: Tokenizer,
    vision_input_name: String,
    vision_output_name: String,
    text_input_ids_name: String,
    text_attention_mask_name: Option<String>,
    text_output_name: String,
    vision_use_f16: AtomicBool,
    image_size: usize,
    context_length: usize,
    dim: Option<usize>,
    mean: [f32; 3],
    std: [f32; 3],
    normalize: bool,
    bos_token_id: i32,
    eos_token_id: i32,
    pad_token_id: i32,
    target: ComputeTarget,
}

impl AneClipEngine {
    /// Load CLIP vision model, text model, and tokenizer from `model_dir` targeting `target`.
    pub fn load(model_dir: &Path, target: ComputeTarget) -> Result<Self> {
        let manifest = load_clip_manifest(model_dir)?;
        let pool_size = default_pool_size();

        let vision_path = resolve_artifact_path(
            model_dir,
            manifest.vision_model_file.as_deref(),
            &[
                "vision.mlpackage",
                "vision.mlmodelc",
                "image_encoder.mlpackage",
            ],
            "vision",
        )?;
        let text_path = resolve_artifact_path(
            model_dir,
            manifest.text_model_file.as_deref(),
            &["text.mlpackage", "text.mlmodelc", "text_encoder.mlpackage"],
            "text",
        )?;
        let tokenizer_path = resolve_artifact_path(
            model_dir,
            manifest.tokenizer_file.as_deref(),
            &["tokenizer.json"],
            "tokenizer",
        )?;

        let vision_model = CoreMLModel::load_with_pool(&vision_path, target, None, pool_size)
            .with_context(|| {
                format!(
                    "failed to load CLIP vision model '{}'",
                    vision_path.display()
                )
            })?;
        let text_model = CoreMLModel::load_with_pool(&text_path, target, None, pool_size)
            .with_context(|| format!("failed to load CLIP text model '{}'", text_path.display()))?;

        let tokenizer = Tokenizer::from_file(&tokenizer_path).map_err(|err| {
            anyhow::anyhow!(
                "failed to load CLIP tokenizer '{}': {err}",
                tokenizer_path.display()
            )
        })?;

        let vision_inputs = vision_model.input_names()?;
        let vision_outputs = vision_model.output_names()?;
        let text_inputs = text_model.input_names()?;
        let text_outputs = text_model.output_names()?;

        let vision_input_name = pick_feature_name(
            &vision_inputs,
            manifest.vision_input_name.as_deref(),
            &["pixel_values", "image", "images", "input"],
            "vision input",
        )?;
        let vision_output_name = pick_feature_name(
            &vision_outputs,
            manifest.vision_output_name.as_deref(),
            &[
                "image_embeds",
                "image_embedding",
                "embedding",
                "embeddings",
                "pooler_output",
                "output",
            ],
            "vision output",
        )?;

        let text_input_ids_name = pick_feature_name(
            &text_inputs,
            manifest.text_input_ids_name.as_deref(),
            &["input_ids", "ids", "text"],
            "text input",
        )?;
        let text_attention_mask_name = pick_optional_feature_name(
            &text_inputs,
            manifest.text_attention_mask_name.as_deref(),
            &["attention_mask", "mask"],
        );
        let text_output_name = pick_feature_name(
            &text_outputs,
            manifest.text_output_name.as_deref(),
            &[
                "text_embeds",
                "text_embedding",
                "embedding",
                "embeddings",
                "pooler_output",
                "output",
            ],
            "text output",
        )?;

        let image_size = manifest.image_size.unwrap_or(CLIP_IMAGE_SIZE);
        let context_length = manifest.context_length.unwrap_or(CLIP_CONTEXT_LENGTH);
        ensure!(image_size > 0, "CLIP image_size must be > 0");
        ensure!(
            context_length >= 2,
            "CLIP context_length must be >= 2, got {context_length}"
        );

        let mean = manifest.mean.unwrap_or(CLIP_MEAN);
        let std = manifest.std.unwrap_or(CLIP_STD);
        ensure!(
            std.iter().all(|&s| s > 0.0 && s.is_finite()),
            "CLIP normalization std must be finite and positive: {std:?}"
        );

        let bos_token_id = resolve_token_id(
            &tokenizer,
            &["<|startoftext|>", "<bos>", "<s>"],
            DEFAULT_BOS_TOKEN_ID,
        );
        let eos_token_id = resolve_token_id(
            &tokenizer,
            &["<|endoftext|>", "<eos>", "</s>"],
            DEFAULT_EOS_TOKEN_ID,
        );
        let pad_token_id = tokenizer
            .get_padding()
            .and_then(|p| i32::try_from(p.pad_id).ok())
            .unwrap_or_else(|| resolve_token_id(&tokenizer, &["<pad>"], eos_token_id));

        let vision_use_f16 = parse_vision_dtype_f16(manifest.vision_dtype.as_deref());
        let normalize = manifest.normalize.unwrap_or(true);

        debug!(
            model_dir = %model_dir.display(),
            target = %target,
            vision_input = %vision_input_name,
            vision_output = %vision_output_name,
            vision_f16 = vision_use_f16,
            text_input_ids = %text_input_ids_name,
            text_attention_mask = ?text_attention_mask_name,
            text_output = %text_output_name,
            image_size,
            context_length,
            bos_token_id,
            eos_token_id,
            pad_token_id,
            "loaded AneClipEngine"
        );

        let model_name = manifest
            .name
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .or_else(|| {
                model_dir
                    .file_name()
                    .map(|n| n.to_string_lossy().into_owned())
            })
            .unwrap_or_else(|| "clip".to_string());

        Ok(Self {
            model_name,
            vision_model,
            text_model,
            tokenizer,
            vision_input_name,
            vision_output_name,
            text_input_ids_name,
            text_attention_mask_name,
            text_output_name,
            vision_use_f16: AtomicBool::new(vision_use_f16),
            image_size,
            context_length,
            dim: manifest.dim.or(Some(CLIP_EMBEDDING_DIM)),
            mean,
            std,
            normalize,
            bos_token_id,
            eos_token_id,
            pad_token_id,
            target,
        })
    }

    /// Configured compute target for both vision and text CoreML models.
    pub fn compute_target(&self) -> ComputeTarget {
        self.target
    }

    /// Expected square input image resolution (default `224`).
    pub fn image_size(&self) -> usize {
        self.image_size
    }

    /// Fixed text sequence length (default `77`).
    pub fn context_length(&self) -> usize {
        self.context_length
    }

    /// Expected embedding dimensionality (default `512`).
    pub fn dim(&self) -> usize {
        self.dim.unwrap_or(CLIP_EMBEDDING_DIM)
    }

    /// Decode, resize via `/usr/bin/sips`, normalize, and embed an image file into an
    /// L2-normalized CLIP vector (`[512]` for ViT-B/32).
    pub fn embed_image(&self, image_path: &Path) -> Result<Vec<f32>> {
        let nchw = self.decode_image_to_nchw(image_path)?;
        self.embed_nchw(&nchw)
    }

    fn decode_image_to_nchw(&self, image_path: &Path) -> Result<Vec<f32>> {
        let bmp_bytes = convert_image_to_bmp(image_path, self.image_size)?;
        let (rgb, width, height) = parse_bmp_to_rgb(&bmp_bytes).with_context(|| {
            format!(
                "failed to parse BMP produced by sips for '{}'",
                image_path.display()
            )
        })?;
        preprocess_rgb_to_nchw_with_stats(&rgb, width, height, self.image_size, self.mean, self.std)
    }

    fn embed_nchw(&self, nchw: &[f32]) -> Result<Vec<f32>> {
        let shape = [1usize, 3, self.image_size, self.image_size];
        let use_f16 = self.vision_use_f16.load(Ordering::Relaxed);

        let mut emb = match self.run_vision(&shape, nchw, use_f16) {
            Ok(out) => out,
            Err(err) if is_dtype_mismatch_error(&err) => {
                let alt = !use_f16;
                debug!(
                    previous_f16 = use_f16,
                    retry_f16 = alt,
                    error = %err,
                    "retrying CLIP vision inference with alternate float precision"
                );
                let out = self.run_vision(&shape, nchw, alt)?;
                self.vision_use_f16.store(alt, Ordering::Relaxed);
                out
            }
            Err(err) => return Err(err),
        };

        self.finalize_embedding(&mut emb, "vision")?;
        Ok(emb)
    }

    fn run_vision(&self, shape: &[usize; 4], data: &[f32], use_f16: bool) -> Result<Vec<f32>> {
        let tensor = if use_f16 {
            FeatureTensor::Float16FromF32 { shape, data }
        } else {
            FeatureTensor::Float32 { shape, data }
        };
        self.vision_model.predict_features(
            &[(&self.vision_input_name, tensor)],
            &self.vision_output_name,
        )
    }

    /// Tokenize, pad/truncate to `context_length` (77), and embed text into an
    /// L2-normalized CLIP vector (`[512]` for ViT-B/32).
    pub fn embed_text(&self, text: &str) -> Result<Vec<f32>> {
        let encoding = self
            .tokenizer
            .encode(text, false)
            .map_err(|err| anyhow::anyhow!("CLIP tokenization failed: {err}"))?;

        let (input_ids, attention_mask) = format_clip_tokens(
            encoding.get_ids(),
            self.context_length,
            self.bos_token_id,
            self.eos_token_id,
            self.pad_token_id,
        )?;

        let shape = [1usize, self.context_length];
        let mut inputs = Vec::with_capacity(2);
        inputs.push((
            self.text_input_ids_name.as_str(),
            FeatureTensor::Int32 {
                shape: &shape,
                data: &input_ids,
            },
        ));
        if let Some(ref mask_name) = self.text_attention_mask_name {
            inputs.push((
                mask_name.as_str(),
                FeatureTensor::Int32 {
                    shape: &shape,
                    data: &attention_mask,
                },
            ));
        }

        let mut emb = self
            .text_model
            .predict_features(&inputs, &self.text_output_name)?;

        self.finalize_embedding(&mut emb, "text")?;
        Ok(emb)
    }

    fn finalize_embedding(&self, emb: &mut [f32], branch: &str) -> Result<()> {
        ensure!(
            !emb.is_empty(),
            "CLIP {branch} model returned empty embedding"
        );
        if let Some(expected_dim) = self.dim {
            ensure!(
                emb.len() == expected_dim,
                "CLIP {branch} model returned {} dims, expected {expected_dim}",
                emb.len()
            );
        }
        if self.normalize {
            l2_normalize(emb);
        }
        Ok(())
    }

    /// Recursively scan `dir` for PNG/JPG/JPEG/WebP/HEIC images (skipping hidden directories
    /// and files), embed each image (reusing `<dir>/.ane-sidecar/clip-cache.json` when mtime,
    /// size, and model name match) and `query`, and return the top `top_k` hits sorted
    /// descending by cosine similarity.
    pub fn search_images_in_dir(
        &self,
        dir: &Path,
        query: &str,
        top_k: usize,
    ) -> Result<Vec<ImageSearchHit>> {
        if top_k == 0 {
            return Ok(Vec::new());
        }

        let image_paths = collect_image_paths(dir)?;
        if image_paths.is_empty() {
            return Ok(Vec::new());
        }

        let query_emb = self.embed_text(query)?;
        let mut cache = load_clip_cache(dir);
        let mut seen_keys = HashSet::with_capacity(image_paths.len());
        let mut hits = Vec::with_capacity(image_paths.len());

        struct CacheMiss {
            path: PathBuf,
            rel_key: String,
            mtime_secs: i64,
            mtime_nanos: u32,
            size_bytes: u64,
        }
        let mut misses: Vec<CacheMiss> = Vec::new();

        for path in image_paths {
            let rel_key = path
                .strip_prefix(dir)
                .unwrap_or(&path)
                .to_string_lossy()
                .into_owned();
            let (mtime_secs, mtime_nanos, size_bytes) = match file_mtime_and_size(&path) {
                Ok(meta) => meta,
                Err(err) => {
                    warn!(path = %path.display(), error = %err, "skipping unreadable image");
                    continue;
                }
            };
            seen_keys.insert(rel_key.clone());

            if let Some(cached_emb) = lookup_clip_cache(
                &cache,
                &rel_key,
                mtime_secs,
                mtime_nanos,
                size_bytes,
                &self.model_name,
                self.dim,
            ) {
                let score = cosine_similarity(&query_emb, cached_emb);
                hits.push(ImageSearchHit { path, score });
            } else {
                misses.push(CacheMiss {
                    path,
                    rel_key,
                    mtime_secs,
                    mtime_nanos,
                    size_bytes,
                });
            }
        }

        let before_len = cache.entries.len();
        cache.entries.retain(|k, _| seen_keys.contains(k));
        let mut cache_dirty = cache.entries.len() != before_len;

        if !misses.is_empty() {
            let worker_count = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4)
                .min(8)
                .min(misses.len());
            let next_idx = AtomicUsize::new(0);
            let misses_ref = &misses;

            let decoded_batches: Vec<Vec<(usize, Result<Vec<f32>>)>> = std::thread::scope(|s| {
                let handles: Vec<_> = (0..worker_count)
                    .map(|_| {
                        s.spawn(|| {
                            let mut local = Vec::new();
                            loop {
                                let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                                if idx >= misses_ref.len() {
                                    break;
                                }
                                let res = self.decode_image_to_nchw(&misses_ref[idx].path);
                                local.push((idx, res));
                            }
                            local
                        })
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|h| h.join().expect("CLIP decode worker panicked"))
                    .collect()
            });

            for batch in decoded_batches {
                for (idx, decoded) in batch {
                    let miss = &misses[idx];
                    let nchw = match decoded {
                        Ok(t) => t,
                        Err(err) => {
                            warn!(path = %miss.path.display(), error = %err, "skipping unreadable image");
                            continue;
                        }
                    };
                    match self.embed_nchw(&nchw) {
                        Ok(img_emb) => {
                            let score = cosine_similarity(&query_emb, &img_emb);
                            hits.push(ImageSearchHit {
                                path: miss.path.clone(),
                                score,
                            });
                            cache.entries.insert(
                                miss.rel_key.clone(),
                                ClipCacheEntry {
                                    mtime_secs: miss.mtime_secs,
                                    mtime_nanos: miss.mtime_nanos,
                                    size_bytes: miss.size_bytes,
                                    model_name: self.model_name.clone(),
                                    embedding: img_emb,
                                },
                            );
                            cache_dirty = true;
                        }
                        Err(err) => {
                            warn!(path = %miss.path.display(), error = %err, "skipping image after vision inference error");
                        }
                    }
                }
            }
        }

        if cache_dirty {
            if let Err(err) = save_clip_cache_atomic(dir, &cache) {
                warn!(
                    dir = %dir.display(),
                    error = %err,
                    "failed to persist CLIP image cache"
                );
            }
        }

        hits.sort_by(|a, b| b.score.total_cmp(&a.score));
        hits.truncate(top_k);
        Ok(hits)
    }

    /// Run `MLComputePlan` audits for both the vision and text CoreML models.
    pub fn audit(&self) -> Result<(ComputePlanReport, ComputePlanReport)> {
        let vision_report = self
            .vision_model
            .audit()
            .context("failed to audit CLIP vision model")?;
        let text_report = self
            .text_model
            .audit()
            .context("failed to audit CLIP text model")?;
        Ok((vision_report, text_report))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_bmp(
        width: usize,
        height: usize,
        bpp: u16,
        top_down: bool,
        bitfields: Option<(u32, u32, u32)>,
        pixels_rgb: &[[u8; 3]],
    ) -> Vec<u8> {
        assert_eq!(pixels_rgb.len(), width * height);
        let bytes_per_pixel = (bpp / 8) as usize;
        let row_unpadded = width * bytes_per_pixel;
        let row_stride = (row_unpadded + 3) & !3;
        let dib_size: u32 = if bitfields.is_some() { 124 } else { 40 };
        let header_total = BMP_FILE_HEADER_LEN + dib_size as usize;
        let pixel_bytes_len = row_stride * height;
        let file_size = header_total + pixel_bytes_len;

        let mut buf = vec![0u8; file_size];
        buf[0..2].copy_from_slice(b"BM");
        buf[2..6].copy_from_slice(&(file_size as u32).to_le_bytes());
        buf[10..14].copy_from_slice(&(header_total as u32).to_le_bytes());
        buf[14..18].copy_from_slice(&dib_size.to_le_bytes());
        buf[18..22].copy_from_slice(&(width as i32).to_le_bytes());
        let signed_h = if top_down {
            -(height as i32)
        } else {
            height as i32
        };
        buf[22..26].copy_from_slice(&signed_h.to_le_bytes());
        buf[26..28].copy_from_slice(&1u16.to_le_bytes());
        buf[28..30].copy_from_slice(&bpp.to_le_bytes());
        let comp = if bitfields.is_some() {
            BI_BITFIELDS
        } else {
            BI_RGB
        };
        buf[30..34].copy_from_slice(&comp.to_le_bytes());

        if let Some((r_mask, g_mask, b_mask)) = bitfields {
            buf[54..58].copy_from_slice(&r_mask.to_le_bytes());
            buf[58..62].copy_from_slice(&g_mask.to_le_bytes());
            buf[62..66].copy_from_slice(&b_mask.to_le_bytes());
        }

        for bmp_row in 0..height {
            let src_y = if top_down {
                bmp_row
            } else {
                height - 1 - bmp_row
            };
            let row_off = header_total + bmp_row * row_stride;
            for x in 0..width {
                let [r, g, b] = pixels_rgb[src_y * width + x];
                let px_off = row_off + x * bytes_per_pixel;
                if let Some((r_mask, g_mask, b_mask)) = bitfields {
                    let word = ((r as u32) << r_mask.trailing_zeros()) & r_mask
                        | ((g as u32) << g_mask.trailing_zeros()) & g_mask
                        | ((b as u32) << b_mask.trailing_zeros()) & b_mask;
                    buf[px_off..px_off + 4].copy_from_slice(&word.to_le_bytes());
                } else {
                    buf[px_off] = b;
                    buf[px_off + 1] = g;
                    buf[px_off + 2] = r;
                    if bpp == 32 {
                        buf[px_off + 3] = 0xAA;
                    }
                }
            }
        }

        buf
    }

    #[test]
    fn bmp_parser_24bit_bottom_up_and_top_down_with_row_padding() {
        // Width 3 * 3 bytes = 9 bytes -> padded stride = 12 bytes per row.
        let pixels = [
            [255, 0, 0],
            [0, 255, 0],
            [0, 0, 255],
            [10, 20, 30],
            [200, 150, 100],
            [255, 255, 255],
        ];
        let expected: Vec<u8> = pixels.iter().flatten().copied().collect();

        let bottom_up = build_bmp(3, 2, 24, false, None, &pixels);
        let (rgb_bu, w, h) = parse_bmp_to_rgb(&bottom_up).unwrap();
        assert_eq!((w, h), (3, 2));
        assert_eq!(rgb_bu, expected);

        let top_down = build_bmp(3, 2, 24, true, None, &pixels);
        let (rgb_td, w, h) = parse_bmp_to_rgb(&top_down).unwrap();
        assert_eq!((w, h), (3, 2));
        assert_eq!(rgb_td, expected);
    }

    #[test]
    fn bmp_parser_32bit_rgb_and_bitfields() {
        let pixels = [[12, 34, 56], [250, 128, 1], [0, 0, 0], [255, 255, 255]];
        let expected: Vec<u8> = pixels.iter().flatten().copied().collect();

        // Standard 32-bit BI_RGB bottom-up & top-down.
        let bu = build_bmp(2, 2, 32, false, None, &pixels);
        let (rgb_bu, w, h) = parse_bmp_to_rgb(&bu).unwrap();
        assert_eq!((w, h), (2, 2));
        assert_eq!(rgb_bu, expected);

        let td = build_bmp(2, 2, 32, true, None, &pixels);
        let (rgb_td, w, h) = parse_bmp_to_rgb(&td).unwrap();
        assert_eq!((w, h), (2, 2));
        assert_eq!(rgb_td, expected);

        // macOS sips RGBA style: BITMAPV5HEADER + BI_BITFIELDS BGRA masks.
        let bf_bgra = build_bmp(
            2,
            2,
            32,
            true,
            Some((0x00ff_0000, 0x0000_ff00, 0x0000_00ff)),
            &pixels,
        );
        let (rgb_bf, w, h) = parse_bmp_to_rgb(&bf_bgra).unwrap();
        assert_eq!((w, h), (2, 2));
        assert_eq!(rgb_bf, expected);

        // Custom BI_BITFIELDS channel order (RGBX in LE).
        let bf_custom = build_bmp(
            2,
            2,
            32,
            true,
            Some((0x0000_00ff, 0x0000_ff00, 0x00ff_0000)),
            &pixels,
        );
        let (rgb_custom, w, h) = parse_bmp_to_rgb(&bf_custom).unwrap();
        assert_eq!((w, h), (2, 2));
        assert_eq!(rgb_custom, expected);
    }

    #[test]
    fn bmp_parser_rejects_invalid_headers() {
        assert!(parse_bmp_to_rgb(b"short").is_err());

        let mut bad_magic = build_bmp(1, 1, 24, true, None, &[[0, 0, 0]]);
        bad_magic[0] = b'X';
        assert!(parse_bmp_to_rgb(&bad_magic).is_err());

        let mut bad_bpp = build_bmp(1, 1, 24, true, None, &[[0, 0, 0]]);
        bad_bpp[28..30].copy_from_slice(&16u16.to_le_bytes());
        assert!(parse_bmp_to_rgb(&bad_bpp).is_err());

        let mut truncated = build_bmp(2, 2, 24, true, None, &[[0, 0, 0]; 4]);
        truncated.pop();
        assert!(parse_bmp_to_rgb(&truncated).is_err());
    }

    #[test]
    fn clip_nchw_normalization_exact_values() {
        let w = CLIP_IMAGE_SIZE;
        let h = CLIP_IMAGE_SIZE;
        let hw = w * h;
        let mut rgb = vec![0u8; hw * 3];

        // Pixel (0, 0) = (255, 0, 128)
        rgb[0] = 255;
        rgb[1] = 0;
        rgb[2] = 128;

        // Pixel (1, 2) = (64, 192, 255)
        let idx = (w + 2) * 3;
        rgb[idx] = 64;
        rgb[idx + 1] = 192;
        rgb[idx + 2] = 255;

        let nchw = preprocess_rgb_to_nchw(&rgb, w, h).unwrap();
        assert_eq!(nchw.len(), 3 * hw);

        let expected =
            |val: u8, c: usize| -> f32 { ((val as f32 / 255.0) - CLIP_MEAN[c]) / CLIP_STD[c] };

        assert!((nchw[0] - expected(255, 0)).abs() < 1e-6);
        assert!((nchw[hw] - expected(0, 1)).abs() < 1e-6);
        assert!((nchw[2 * hw] - expected(128, 2)).abs() < 1e-6);

        let p = w + 2;
        assert!((nchw[p] - expected(64, 0)).abs() < 1e-6);
        assert!((nchw[hw + p] - expected(192, 1)).abs() < 1e-6);
        assert!((nchw[2 * hw + p] - expected(255, 2)).abs() < 1e-6);

        // Wrong dimensions or buffer length rejected.
        assert!(preprocess_rgb_to_nchw(&rgb, 112, 112).is_err());
        assert!(preprocess_rgb_to_nchw(&rgb[..10], w, h).is_err());
    }

    #[test]
    fn clip_token_formatting_pads_and_truncates() {
        let (ids, mask) = format_clip_tokens(&[100, 200, 300], 8, 49406, 49407, 49407).unwrap();
        assert_eq!(ids, vec![49406, 100, 200, 300, 49407, 49407, 49407, 49407]);
        assert_eq!(mask, vec![1, 1, 1, 1, 1, 0, 0, 0]);

        let long: Vec<u32> = (10..50).collect();
        let (ids, mask) = format_clip_tokens(&long, 6, 49406, 49407, 0).unwrap();
        assert_eq!(ids, vec![49406, 10, 11, 12, 13, 49407]);
        assert_eq!(mask, vec![1, 1, 1, 1, 1, 1]);

        let (ids, mask) = format_clip_tokens(&[], 4, 49406, 49407, 49407).unwrap();
        assert_eq!(ids, vec![49406, 49407, 49407, 49407]);
        assert_eq!(mask, vec![1, 1, 0, 0]);
    }

    #[test]
    fn sips_roundtrip_bmp_to_png_to_224_bmp() {
        // Generate a tiny solid-red 8x8 BMP, ask sips to convert it to PNG, then run our
        // live convert_image_to_bmp -> parse_bmp_to_rgb -> preprocess_rgb_to_nchw pipeline.
        let src_bmp_path = TempFileGuard(unique_temp_path("ane-clip-src", "bmp"));
        let src_png_path = TempFileGuard(unique_temp_path("ane-clip-src", "png"));

        let red_pixels = [[255u8, 0, 0]; 8 * 8];
        let src_bmp = build_bmp(8, 8, 24, false, None, &red_pixels);
        fs::write(src_bmp_path.path(), &src_bmp).unwrap();

        let status = Command::new(SIPS_BIN)
            .args(["-s", "format", "png"])
            .arg(src_bmp_path.path())
            .arg("--out")
            .arg(src_png_path.path())
            .status()
            .expect("failed to execute /usr/bin/sips");
        assert!(status.success(), "sips BMP->PNG conversion failed");

        let out_bmp = convert_image_to_bmp(src_png_path.path(), CLIP_IMAGE_SIZE).unwrap();
        let (rgb, w, h) = parse_bmp_to_rgb(&out_bmp).unwrap();
        assert_eq!((w, h), (CLIP_IMAGE_SIZE, CLIP_IMAGE_SIZE));
        assert_eq!(rgb.len(), CLIP_IMAGE_SIZE * CLIP_IMAGE_SIZE * 3);
        assert!(
            rgb[0] >= 250 && rgb[1] <= 5 && rgb[2] <= 5,
            "pixel(0,0)={:?}",
            &rgb[..3]
        );

        let nchw = preprocess_rgb_to_nchw(&rgb, w, h).unwrap();
        assert_eq!(nchw.len(), 3 * CLIP_IMAGE_SIZE * CLIP_IMAGE_SIZE);
        let expected_r = ((rgb[0] as f32 / 255.0) - CLIP_MEAN[0]) / CLIP_STD[0];
        assert!((nchw[0] - expected_r).abs() < 1e-6);

        // Also verify RGBA PNG (which triggers BITMAPV5HEADER + BI_BITFIELDS in sips).
        let src_rgba_bmp = TempFileGuard(unique_temp_path("ane-clip-rgba", "bmp"));
        let src_rgba_png = TempFileGuard(unique_temp_path("ane-clip-rgba", "png"));
        let blue_pixels = [[0u8, 0, 255]; 8 * 8];
        let mut rgba_bmp = build_bmp(
            8,
            8,
            32,
            true,
            Some((0x00ff_0000, 0x0000_ff00, 0x0000_00ff)),
            &blue_pixels,
        );
        // Set alpha channel to 0xff so PNG retains RGB accurately.
        for px in rgba_bmp[138..].as_chunks_mut::<4>().0 {
            px[3] = 0xff;
        }
        fs::write(src_rgba_bmp.path(), &rgba_bmp).unwrap();
        let status = Command::new(SIPS_BIN)
            .args(["-s", "format", "png"])
            .arg(src_rgba_bmp.path())
            .arg("--out")
            .arg(src_rgba_png.path())
            .status()
            .expect("failed to execute /usr/bin/sips");
        assert!(status.success(), "sips RGBA BMP->PNG conversion failed");

        let out_bmp2 = convert_image_to_bmp(src_rgba_png.path(), CLIP_IMAGE_SIZE).unwrap();
        let (rgb2, w2, h2) = parse_bmp_to_rgb(&out_bmp2).unwrap();
        assert_eq!((w2, h2), (CLIP_IMAGE_SIZE, CLIP_IMAGE_SIZE));
        assert!(
            rgb2[0] <= 5 && rgb2[1] <= 5 && rgb2[2] >= 250,
            "pixel(0,0)={:?}",
            &rgb2[..3]
        );
    }

    #[test]
    fn collect_image_paths_filters_extensions_and_hidden_entries() {
        let root = unique_temp_path("ane-clip-scan", "dir");
        let sub = root.join("nested");
        let hidden_dir = root.join(".hidden");
        let cache_dir = root.join(CLIP_CACHE_DIR);
        fs::create_dir_all(&sub).unwrap();
        fs::create_dir_all(&hidden_dir).unwrap();
        fs::create_dir_all(&cache_dir).unwrap();

        fs::write(root.join("a.png"), b"").unwrap();
        fs::write(root.join("b.JPEG"), b"").unwrap();
        fs::write(root.join("c.webp"), b"").unwrap();
        fs::write(sub.join("d.heic"), b"").unwrap();
        fs::write(sub.join("e.jpg"), b"").unwrap();
        fs::write(root.join("ignore.txt"), b"").unwrap();
        fs::write(root.join(".dotfile.png"), b"").unwrap();
        fs::write(hidden_dir.join("secret.png"), b"").unwrap();
        fs::write(cache_dir.join("clip-cache.png"), b"").unwrap();

        let found = collect_image_paths(&root).unwrap();
        let _ = fs::remove_dir_all(&root);

        let names: Vec<String> = found
            .iter()
            .filter_map(|p| p.file_name().map(|n| n.to_string_lossy().into_owned()))
            .collect();
        assert_eq!(names, vec!["a.png", "b.JPEG", "c.webp", "d.heic", "e.jpg"]);
    }

    #[test]
    fn clip_cache_roundtrip_hit_and_invalidation() {
        let root = unique_temp_path("ane-clip-cache", "dir");
        fs::create_dir_all(&root).unwrap();

        let mut cache = ClipCacheFile::default();
        let emb = vec![0.25f32, 0.5, 0.75, 1.0];
        cache.entries.insert(
            "photos/cat.png".to_string(),
            ClipCacheEntry {
                mtime_secs: 1_700_000_000,
                mtime_nanos: 123_456_789,
                size_bytes: 1234,
                model_name: "clip-vit-base-patch32".to_string(),
                embedding: emb.clone(),
            },
        );

        save_clip_cache_atomic(&root, &cache).unwrap();
        let cache_file = clip_cache_path(&root);
        assert!(cache_file.is_file());

        let reloaded = load_clip_cache(&root);
        // Exact match -> cache hit.
        assert_eq!(
            lookup_clip_cache(
                &reloaded,
                "photos/cat.png",
                1_700_000_000,
                123_456_789,
                1234,
                "clip-vit-base-patch32",
                Some(4),
            ),
            Some(emb.as_slice())
        );
        // Same-second sub-second mtime change -> miss.
        assert_eq!(
            lookup_clip_cache(
                &reloaded,
                "photos/cat.png",
                1_700_000_000,
                987_654_321,
                1234,
                "clip-vit-base-patch32",
                Some(4),
            ),
            None
        );
        // mtime change -> miss.
        assert_eq!(
            lookup_clip_cache(
                &reloaded,
                "photos/cat.png",
                1_700_000_001,
                123_456_789,
                1234,
                "clip-vit-base-patch32",
                Some(4),
            ),
            None
        );
        // size change -> miss.
        assert_eq!(
            lookup_clip_cache(
                &reloaded,
                "photos/cat.png",
                1_700_000_000,
                123_456_789,
                1235,
                "clip-vit-base-patch32",
                Some(4),
            ),
            None
        );
        // model name change -> miss.
        assert_eq!(
            lookup_clip_cache(
                &reloaded,
                "photos/cat.png",
                1_700_000_000,
                123_456_789,
                1234,
                "clip-vit-large-patch14",
                Some(4),
            ),
            None
        );
        // dimension mismatch -> miss.
        assert_eq!(
            lookup_clip_cache(
                &reloaded,
                "photos/cat.png",
                1_700_000_000,
                123_456_789,
                1234,
                "clip-vit-base-patch32",
                Some(512),
            ),
            None
        );

        // Corrupt cache file degrades gracefully to empty cache.
        fs::write(&cache_file, b"{not json").unwrap();
        assert!(load_clip_cache(&root).entries.is_empty());

        let _ = fs::remove_dir_all(&root);
    }
}
