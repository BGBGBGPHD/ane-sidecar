//! Pure-Rust memory-mapped `IVF-Flat` (FP16 storage + Accelerate AMX/NEON scoring) index.
//!
//! Zero external dependencies: uses POSIX `mmap`/`munmap` on Unix and Apple Accelerate
//! (`cblas_sgemv`, `cblas_sgemm`, `vImageConvert_Planar16FtoPlanarF`, `vImageConvert_PlanarFtoPlanar16F`)
//! on macOS with portable fallbacks elsewhere.
//!
//! Binary layout (`ANEIVF01`, version 2, all sections 64-byte aligned):
//! - Header (128 bytes): magic `"ANEIVF01"`, `version=2`, `dim`, `num_lists`, `reserved`,
//!   `num_vectors`, `centroids_offset`, `offsets_offset`, `ids_offset`, `vectors_offset`,
//!   `db_generation` (bytes 64..72), zero padding (72..128).
//! - `centroids`: `[num_lists, dim]` unit-normalized `f32`.
//! - `list_offsets`: `[num_lists + 1]` CSR boundaries (`u64`).
//! - `ids`: `[num_vectors]` `i64` chunk IDs grouped by list.
//! - `vectors`: `[num_vectors, dim]` IEEE-754 `f16` bits (`u16`) of unit-normalized vectors.

use std::cell::RefCell;
use std::cmp::Ordering;
use std::ffi::c_void;
use std::fs::{self, File};
use std::io::{BufWriter, Read, Write};
use std::os::unix::io::AsRawFd;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};
use std::time::Instant;

use anyhow::{ensure, Context, Result};
use half::f16;
use serde::{Deserialize, Serialize};

const MAGIC: &[u8; 8] = b"ANEIVF01";
const FORMAT_VERSION: u32 = 2;
const HEADER_SIZE: usize = 128;
const SECTION_ALIGN: usize = 64;
const DEFAULT_KMEANS_ITERS: usize = 8;
const DEFAULT_ASSIGN_BLOCK: usize = 4096;
const SEARCH_BLOCK_ROWS: usize = 2048;
/// Indexes up to 128 MiB (~180K 384-d FP16 vectors) load into 8-byte-aligned owned memory
/// to eliminate `SIGBUS` crashes from external truncation/replacement. Larger files fall back
/// to read-only `mmap` guarded by an advisory `LOCK_SH` `flock`.
const DEFAULT_IVF_MMAP_MIN_BYTES: usize = 128 * 1024 * 1024;
/// Environment variable forcing IVF storage mode: `"owned"` or `"mmap"`.
const IVF_STORAGE_ENV: &str = "ANE_SIDECAR_IVF_STORAGE";
static TMP_FILE_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Configuration for building an [`MmapIvfIndex`].
#[derive(Debug, Clone, Copy)]
pub struct IvfBuildConfig {
    pub num_lists: usize,
    pub kmeans_iters: usize,
    pub seed: u64,
    pub db_generation: u64,
}

impl IvfBuildConfig {
    /// Suggest a balanced cluster count for `num_vectors` (`sqrt(N)` clamped to `[16, 4096]`,
    /// never exceeding `num_vectors`).
    pub fn auto_for_count(num_vectors: usize) -> Self {
        let raw = (num_vectors as f64).sqrt().round() as usize;
        let num_lists = raw.clamp(16, 4096).min(num_vectors.max(1));
        Self {
            num_lists,
            kmeans_iters: DEFAULT_KMEANS_ITERS,
            seed: 0x414E_455F_4956_4631,
            db_generation: 0,
        }
    }
}

/// Summary metrics emitted after building an [`MmapIvfIndex`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IvfBuildStats {
    pub num_vectors: usize,
    pub dim: usize,
    pub num_lists: usize,
    pub file_bytes: u64,
    pub elapsed_ms: f64,
}

#[cfg(unix)]
extern "C" {
    fn mmap(
        addr: *mut c_void,
        len: usize,
        prot: i32,
        flags: i32,
        fd: i32,
        offset: i64,
    ) -> *mut c_void;
    fn munmap(addr: *mut c_void, len: usize) -> i32;
    fn flock(fd: i32, operation: i32) -> i32;
}

#[cfg(unix)]
const PROT_READ: i32 = 0x01;
#[cfg(unix)]
const MAP_PRIVATE: i32 = 0x02;
#[cfg(unix)]
const MAP_FAILED: *mut c_void = (!0usize) as *mut c_void;
#[cfg(unix)]
const LOCK_SH: i32 = 1;
#[cfg(unix)]
const LOCK_UN: i32 = 8;

struct MmapRegion {
    ptr: *mut c_void,
    len: usize,
    file: File,
}

// SAFETY: `MmapRegion` is an immutable read-only `MAP_PRIVATE` mapping; concurrent reads
// from multiple threads are safe until `Drop` runs exclusively and releases `LOCK_SH`.
unsafe impl Send for MmapRegion {}
unsafe impl Sync for MmapRegion {}

impl MmapRegion {
    fn open_readonly(file: File, len: usize) -> Result<Self> {
        ensure!(len > 0, "cannot mmap empty IVF index file");
        // Advisory shared lock signals cooperating processes not to truncate while mapped.
        #[cfg(unix)]
        unsafe {
            let _ = flock(file.as_raw_fd(), LOCK_SH);
        }
        let ptr = unsafe {
            mmap(
                std::ptr::null_mut(),
                len,
                PROT_READ,
                MAP_PRIVATE,
                file.as_raw_fd(),
                0,
            )
        };
        if ptr == MAP_FAILED || ptr.is_null() {
            let err = std::io::Error::last_os_error();
            #[cfg(unix)]
            unsafe {
                let _ = flock(file.as_raw_fd(), LOCK_UN);
            }
            return Err(err).context("mmap failed for IVF index");
        }
        Ok(Self { ptr, len, file })
    }

    #[inline]
    fn as_bytes(&self) -> &[u8] {
        // SAFETY: `ptr` is valid for `len` bytes for the lifetime of `self`.
        // Note: on POSIX, an uncooperative external process calling `ftruncate` on the
        // backing file can still raise SIGBUS; files <= 128 MiB use `IvfBacking::Owned`
        // to avoid this entirely.
        unsafe { std::slice::from_raw_parts(self.ptr.cast::<u8>(), self.len) }
    }
}

impl Drop for MmapRegion {
    fn drop(&mut self) {
        if !self.ptr.is_null() && self.ptr != MAP_FAILED && self.len > 0 {
            unsafe {
                let _ = munmap(self.ptr, self.len);
            }
        }
        #[cfg(unix)]
        unsafe {
            let _ = flock(self.file.as_raw_fd(), LOCK_UN);
        }
    }
}

enum IvfBacking {
    Owned { buf: Vec<u64>, len: usize },
    Mmap(MmapRegion),
}

impl IvfBacking {
    fn open(mut file: File, len: usize) -> Result<Self> {
        ensure!(len > 0, "cannot load empty IVF index file");
        if select_ivf_use_mmap(len) {
            return Ok(Self::Mmap(MmapRegion::open_readonly(file, len)?));
        }
        // `Vec<u64>` guarantees 8-byte alignment for all typed section slices (`f32`/`u64`/`i64`/`u16`).
        let words = len.div_ceil(std::mem::size_of::<u64>());
        let mut buf = vec![0u64; words];
        let byte_slice =
            unsafe { std::slice::from_raw_parts_mut(buf.as_mut_ptr().cast::<u8>(), len) };
        file.read_exact(byte_slice)
            .context("failed to read IVF index into owned buffer")?;
        Ok(Self::Owned { buf, len })
    }

    #[inline]
    fn as_bytes(&self) -> &[u8] {
        match self {
            Self::Owned { buf, len } => unsafe {
                std::slice::from_raw_parts(buf.as_ptr().cast::<u8>(), *len)
            },
            Self::Mmap(region) => region.as_bytes(),
        }
    }

    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::Owned { len, .. } => *len,
            Self::Mmap(region) => region.len,
        }
    }
}

fn select_ivf_use_mmap(file_len: usize) -> bool {
    if let Ok(raw) = std::env::var(IVF_STORAGE_ENV) {
        match raw.trim().to_ascii_lowercase().as_str() {
            "owned" => return false,
            "mmap" => return true,
            _ => {}
        }
    }
    file_len > DEFAULT_IVF_MMAP_MIN_BYTES
}

#[cfg(target_os = "macos")]
#[repr(C)]
struct VImageBuffer {
    data: *mut c_void,
    height: usize,
    width: usize,
    row_bytes: usize,
}

#[cfg(target_os = "macos")]
#[link(name = "Accelerate", kind = "framework")]
extern "C" {
    fn cblas_sgemv(
        order: i32,
        trans: i32,
        m: i32,
        n: i32,
        alpha: f32,
        a: *const f32,
        lda: i32,
        x: *const f32,
        inc_x: i32,
        beta: f32,
        y: *mut f32,
        inc_y: i32,
    );
    fn cblas_sgemm(
        order: i32,
        trans_a: i32,
        trans_b: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: f32,
        a: *const f32,
        lda: i32,
        b: *const f32,
        ldb: i32,
        beta: f32,
        c: *mut f32,
        ldc: i32,
    );
    fn vImageConvert_Planar16FtoPlanarF(
        src: *const VImageBuffer,
        dest: *const VImageBuffer,
        flags: u32,
    ) -> isize;
    fn vImageConvert_PlanarFtoPlanar16F(
        src: *const VImageBuffer,
        dest: *const VImageBuffer,
        flags: u32,
    ) -> isize;
}

#[cfg(target_os = "macos")]
const CBLAS_ROW_MAJOR: i32 = 101;
#[cfg(target_os = "macos")]
const CBLAS_NO_TRANS: i32 = 111;
#[cfg(target_os = "macos")]
const CBLAS_TRANS: i32 = 112;

/// Convert a flat slice of IEEE-754 `f16` bit patterns into `f32`.
#[inline]
pub fn convert_f16_to_f32(src: &[u16], dst: &mut [f32]) {
    assert_eq!(src.len(), dst.len(), "f16->f32 slice length mismatch");
    if src.is_empty() {
        return;
    }

    #[cfg(target_os = "macos")]
    {
        let n = src.len();
        let src_buf = VImageBuffer {
            data: src.as_ptr() as *mut c_void,
            height: 1,
            width: n,
            row_bytes: std::mem::size_of_val(src),
        };
        let dst_buf = VImageBuffer {
            data: dst.as_mut_ptr() as *mut c_void,
            height: 1,
            width: n,
            row_bytes: std::mem::size_of_val(dst),
        };
        let err = unsafe { vImageConvert_Planar16FtoPlanarF(&src_buf, &dst_buf, 0) };
        if err == 0 {
            return;
        }
    }

    for (d, &bits) in dst.iter_mut().zip(src.iter()) {
        *d = f16::from_bits(bits).to_f32();
    }
}

/// Convert a flat slice of `f32` values into IEEE-754 `f16` bit patterns.
#[inline]
pub fn convert_f32_to_f16(src: &[f32], dst: &mut [u16]) {
    assert_eq!(src.len(), dst.len(), "f32->f16 slice length mismatch");
    if src.is_empty() {
        return;
    }

    #[cfg(target_os = "macos")]
    {
        let n = src.len();
        let src_buf = VImageBuffer {
            data: src.as_ptr() as *mut c_void,
            height: 1,
            width: n,
            row_bytes: std::mem::size_of_val(src),
        };
        let dst_buf = VImageBuffer {
            data: dst.as_mut_ptr() as *mut c_void,
            height: 1,
            width: n,
            row_bytes: std::mem::size_of_val(dst),
        };
        let err = unsafe { vImageConvert_PlanarFtoPlanar16F(&src_buf, &dst_buf, 0) };
        if err == 0 {
            return;
        }
    }

    for (d, &v) in dst.iter_mut().zip(src.iter()) {
        *d = f16::from_f32(v).to_bits();
    }
}

/// Compute `out[r] = dot(matrix[r*dim..(r+1)*dim], query)`.
#[inline]
fn matvec_dot(matrix: &[f32], rows: usize, dim: usize, query: &[f32], out: &mut [f32]) {
    if rows == 0 || dim == 0 {
        return;
    }
    debug_assert_eq!(matrix.len(), rows * dim);
    debug_assert_eq!(query.len(), dim);
    debug_assert_eq!(out.len(), rows);

    #[cfg(target_os = "macos")]
    {
        unsafe {
            cblas_sgemv(
                CBLAS_ROW_MAJOR,
                CBLAS_NO_TRANS,
                rows as i32,
                dim as i32,
                1.0,
                matrix.as_ptr(),
                dim as i32,
                query.as_ptr(),
                1,
                0.0,
                out.as_mut_ptr(),
                1,
            );
        }
    }

    #[cfg(not(target_os = "macos"))]
    for r in 0..rows {
        let row = &matrix[r * dim..(r + 1) * dim];
        let mut s = 0.0f32;
        for (&a, &b) in row.iter().zip(query.iter()) {
            s += a * b;
        }
        out[r] = s;
    }
}

/// Compute `C[m, n] = A[m, k] * B[n, k]^T`.
fn matmul_nt(a: &[f32], b: &[f32], m: usize, n: usize, k: usize, c: &mut [f32]) {
    if m == 0 || n == 0 || k == 0 {
        return;
    }
    debug_assert_eq!(a.len(), m * k);
    debug_assert_eq!(b.len(), n * k);
    debug_assert_eq!(c.len(), m * n);

    #[cfg(target_os = "macos")]
    {
        unsafe {
            cblas_sgemm(
                CBLAS_ROW_MAJOR,
                CBLAS_NO_TRANS,
                CBLAS_TRANS,
                m as i32,
                n as i32,
                k as i32,
                1.0,
                a.as_ptr(),
                k as i32,
                b.as_ptr(),
                k as i32,
                0.0,
                c.as_mut_ptr(),
                n as i32,
            );
        }
    }

    #[cfg(not(target_os = "macos"))]
    for i in 0..m {
        let ai = &a[i * k..(i + 1) * k];
        for j in 0..n {
            let bj = &b[j * k..(j + 1) * k];
            let mut s = 0.0f32;
            for (&x, &y) in ai.iter().zip(bj.iter()) {
                s += x * y;
            }
            c[i * n + j] = s;
        }
    }
}

#[inline]
fn align_up(offset: usize, align: usize) -> usize {
    (offset + align - 1) & !(align - 1)
}

#[inline]
fn l2_norm_inplace(v: &mut [f32]) {
    let mut sum_sq = 0.0f32;
    for &x in v.iter() {
        sum_sq += x * x;
    }
    let norm = sum_sq.sqrt();
    if norm > 1e-12 && norm.is_finite() {
        let inv = 1.0 / norm;
        for x in v.iter_mut() {
            *x *= inv;
        }
    }
}

#[inline]
fn score_cmp_desc(a: &(i64, f32), b: &(i64, f32)) -> Ordering {
    b.1.partial_cmp(&a.1)
        .unwrap_or(Ordering::Equal)
        .then_with(|| a.0.cmp(&b.0))
}

#[derive(Default)]
struct IvfSearchScratch {
    centroid_scores: Vec<f32>,
    probed: Vec<(usize, f32)>,
    f32_block: Vec<f32>,
    scores_block: Vec<f32>,
    top_k: Vec<(i64, f32)>,
}

thread_local! {
    static SEARCH_SCRATCH: RefCell<IvfSearchScratch> = RefCell::new(IvfSearchScratch::default());
}

struct Rng64(u64);

impl Rng64 {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32)
    }

    fn next_usize(&mut self, upper: usize) -> usize {
        if upper <= 1 {
            return 0;
        }
        (self.next_u64() as usize) % upper
    }
}

/// Immutable memory-mapped `IVF-Flat` index storing unit-normalized `f16` vectors.
pub struct MmapIvfIndex {
    backing: IvfBacking,
    dim: usize,
    num_lists: usize,
    num_vectors: usize,
    db_generation: u64,
    centroids_offset: usize,
    offsets_offset: usize,
    ids_offset: usize,
    vectors_offset: usize,
}

impl MmapIvfIndex {
    /// Open and strictly validate an existing `ANEIVF01` (v2) index file.
    ///
    /// Files up to 128 MiB load into an 8-byte-aligned owned buffer to avoid `SIGBUS`
    /// if the file is later truncated externally; larger files use read-only `mmap`
    /// with an advisory `LOCK_SH` `flock` (override via `ANE_SIDECAR_IVF_STORAGE`).
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path)
            .with_context(|| format!("failed to open IVF index '{}'", path.display()))?;
        let file_len = usize::try_from(file.metadata()?.len())
            .context("IVF index file size overflows usize")?;
        ensure!(
            file_len >= HEADER_SIZE,
            "IVF index '{}' is truncated ({file_len} < {HEADER_SIZE} bytes)",
            path.display()
        );

        let backing = IvfBacking::open(file, file_len)?;
        let bytes = backing.as_bytes();
        ensure!(&bytes[0..8] == MAGIC, "invalid IVF index magic header");

        let version = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
        ensure!(
            version == FORMAT_VERSION,
            "unsupported IVF index version {version} (expected {FORMAT_VERSION})"
        );
        let dim = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        let num_lists = u32::from_le_bytes(bytes[16..20].try_into().unwrap()) as usize;
        let num_vectors = u64::from_le_bytes(bytes[24..32].try_into().unwrap()) as usize;
        let centroids_offset = u64::from_le_bytes(bytes[32..40].try_into().unwrap()) as usize;
        let offsets_offset = u64::from_le_bytes(bytes[40..48].try_into().unwrap()) as usize;
        let ids_offset = u64::from_le_bytes(bytes[48..56].try_into().unwrap()) as usize;
        let vectors_offset = u64::from_le_bytes(bytes[56..64].try_into().unwrap()) as usize;
        let db_generation = u64::from_le_bytes(bytes[64..72].try_into().unwrap());

        ensure!(dim > 0, "IVF index dim must be > 0");
        ensure!(num_lists > 0, "IVF index num_lists must be > 0");

        let centroids_bytes = num_lists
            .checked_mul(dim)
            .and_then(|n| n.checked_mul(std::mem::size_of::<f32>()))
            .context("IVF centroids size overflow")?;
        let offsets_bytes = (num_lists + 1)
            .checked_mul(std::mem::size_of::<u64>())
            .context("IVF offsets size overflow")?;
        let ids_bytes = num_vectors
            .checked_mul(std::mem::size_of::<i64>())
            .context("IVF ids size overflow")?;
        let vectors_bytes = num_vectors
            .checked_mul(dim)
            .and_then(|n| n.checked_mul(std::mem::size_of::<u16>()))
            .context("IVF vectors size overflow")?;

        let mut ranges: [(&str, usize, usize); 4] = [
            ("centroids", centroids_offset, 0),
            ("offsets", offsets_offset, 0),
            ("ids", ids_offset, 0),
            ("vectors", vectors_offset, 0),
        ];
        let sizes = [centroids_bytes, offsets_bytes, ids_bytes, vectors_bytes];
        let aligns = [4usize, 8usize, 8usize, 2usize];
        for i in 0..4 {
            let (name, off, _) = ranges[i];
            let sz = sizes[i];
            let align = aligns[i];
            ensure!(
                off >= HEADER_SIZE,
                "IVF {name} offset {off} overlaps header (< {HEADER_SIZE})"
            );
            ensure!(
                off % align == 0,
                "IVF {name} offset {off} is not {align}-byte aligned"
            );
            let end = off.checked_add(sz).context("IVF section end overflow")?;
            ensure!(
                end <= file_len,
                "IVF {name} section exceeds file size ({end} > {file_len})"
            );
            ranges[i].2 = end;
        }
        // Reject overlapping or aliased sections.
        ranges.sort_by_key(|&(_, start, _)| start);
        for pair in ranges.windows(2) {
            let (prev_name, _, prev_end) = pair[0];
            let (next_name, next_start, _) = pair[1];
            ensure!(
                prev_end <= next_start,
                "IVF section '{prev_name}' (end {prev_end}) overlaps '{next_name}' (start {next_start})"
            );
        }

        // Validate monotonically non-decreasing CSR offsets.
        let offsets = unsafe {
            std::slice::from_raw_parts(
                bytes.as_ptr().add(offsets_offset).cast::<u64>(),
                num_lists + 1,
            )
        };
        ensure!(offsets[0] == 0, "IVF list_offsets[0] must be 0");
        for w in offsets.windows(2) {
            ensure!(w[0] <= w[1], "IVF list_offsets must be non-decreasing");
        }
        ensure!(
            offsets[num_lists] as usize == num_vectors,
            "IVF list_offsets end ({}) != num_vectors ({num_vectors})",
            offsets[num_lists]
        );

        Ok(Self {
            backing,
            dim,
            num_lists,
            num_vectors,
            db_generation,
            centroids_offset,
            offsets_offset,
            ids_offset,
            vectors_offset,
        })
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    pub fn num_lists(&self) -> usize {
        self.num_lists
    }

    pub fn num_vectors(&self) -> usize {
        self.num_vectors
    }

    pub fn db_generation(&self) -> u64 {
        self.db_generation
    }

    pub fn file_bytes(&self) -> usize {
        self.backing.len()
    }

    #[inline]
    fn centroids(&self) -> &[f32] {
        unsafe {
            std::slice::from_raw_parts(
                self.backing
                    .as_bytes()
                    .as_ptr()
                    .add(self.centroids_offset)
                    .cast::<f32>(),
                self.num_lists * self.dim,
            )
        }
    }

    #[inline]
    fn list_offsets(&self) -> &[u64] {
        unsafe {
            std::slice::from_raw_parts(
                self.backing
                    .as_bytes()
                    .as_ptr()
                    .add(self.offsets_offset)
                    .cast::<u64>(),
                self.num_lists + 1,
            )
        }
    }

    #[inline]
    fn ids(&self) -> &[i64] {
        unsafe {
            std::slice::from_raw_parts(
                self.backing
                    .as_bytes()
                    .as_ptr()
                    .add(self.ids_offset)
                    .cast::<i64>(),
                self.num_vectors,
            )
        }
    }

    #[inline]
    fn vectors_f16(&self) -> &[u16] {
        unsafe {
            std::slice::from_raw_parts(
                self.backing
                    .as_bytes()
                    .as_ptr()
                    .add(self.vectors_offset)
                    .cast::<u16>(),
                self.num_vectors * self.dim,
            )
        }
    }

    /// Build an `IVF-Flat` index from contiguous unit-normalized `f32` vectors.
    pub fn build_from_f32(
        path: &Path,
        dim: usize,
        ids: &[i64],
        vectors_f32: &[f32],
        config: IvfBuildConfig,
    ) -> Result<IvfBuildStats> {
        let num_vectors = ids.len();
        ensure!(dim > 0, "dim must be > 0");
        ensure!(
            vectors_f32.len() == num_vectors * dim,
            "vectors_f32 length {} != num_vectors * dim ({})",
            vectors_f32.len(),
            num_vectors * dim
        );
        let mut f16_buf = vec![0u16; vectors_f32.len()];
        convert_f32_to_f16(vectors_f32, &mut f16_buf);
        Self::build_from_f16(path, dim, ids, &f16_buf, config)
    }

    /// Build an `IVF-Flat` index from contiguous unit-normalized `f16` vectors (`u16` bits).
    pub fn build_from_f16(
        path: &Path,
        dim: usize,
        ids: &[i64],
        vectors_f16: &[u16],
        config: IvfBuildConfig,
    ) -> Result<IvfBuildStats> {
        let start = Instant::now();
        let num_vectors = ids.len();
        ensure!(dim > 0, "dim must be > 0");
        ensure!(num_vectors > 0, "cannot build IVF index with 0 vectors");
        ensure!(
            vectors_f16.len() == num_vectors * dim,
            "vectors_f16 length {} != num_vectors * dim ({})",
            vectors_f16.len(),
            num_vectors * dim
        );

        let num_lists = config.num_lists.clamp(1, num_vectors);
        let mut rng = Rng64(config.seed.max(1));

        // 1. Stratified sample for spherical k-means++ training.
        let sample_cap = (num_lists * 64).max(32_768).min(num_vectors);
        let sample_stride = (num_vectors as f64) / (sample_cap as f64);
        let mut samples_f32 = vec![0.0f32; sample_cap * dim];
        for s in 0..sample_cap {
            let src_idx = ((s as f64 * sample_stride) as usize).min(num_vectors - 1);
            let src_off = src_idx * dim;
            let dst_off = s * dim;
            convert_f16_to_f32(
                &vectors_f16[src_off..src_off + dim],
                &mut samples_f32[dst_off..dst_off + dim],
            );
            l2_norm_inplace(&mut samples_f32[dst_off..dst_off + dim]);
        }

        // 2. Spherical k-means++ seeding.
        let mut centroids = vec![0.0f32; num_lists * dim];
        let first = rng.next_usize(sample_cap);
        centroids[..dim].copy_from_slice(&samples_f32[first * dim..(first + 1) * dim]);

        let mut min_dist_sq = vec![f32::MAX; sample_cap];
        let mut dots_tmp = vec![0.0f32; sample_cap];
        for c in 1..num_lists {
            let prev = &centroids[(c - 1) * dim..c * dim];
            matvec_dot(&samples_f32, sample_cap, dim, prev, &mut dots_tmp);
            let mut total_w = 0.0f64;
            for i in 0..sample_cap {
                let d2 = (2.0 - 2.0 * dots_tmp[i]).max(0.0);
                if d2 < min_dist_sq[i] {
                    min_dist_sq[i] = d2;
                }
                total_w += min_dist_sq[i] as f64;
            }
            let chosen = if total_w <= 1e-12 || !total_w.is_finite() {
                rng.next_usize(sample_cap)
            } else {
                let target = (rng.next_f32() as f64) * total_w;
                let mut acc = 0.0f64;
                let mut pick = sample_cap - 1;
                for (i, &w) in min_dist_sq.iter().enumerate() {
                    acc += w as f64;
                    if acc >= target {
                        pick = i;
                        break;
                    }
                }
                pick
            };
            centroids[c * dim..(c + 1) * dim]
                .copy_from_slice(&samples_f32[chosen * dim..(chosen + 1) * dim]);
        }

        // 3. Spherical Lloyd iterations via batched `cblas_sgemm`.
        let train_block = 1024usize.min(sample_cap);
        let mut sim_buf = vec![0.0f32; train_block * num_lists];
        let mut new_centroids = vec![0.0f32; num_lists * dim];
        let mut counts = vec![0usize; num_lists];

        for _iter in 0..config.kmeans_iters.max(1) {
            new_centroids.fill(0.0);
            counts.fill(0);

            let mut off = 0usize;
            while off < sample_cap {
                let rows = (sample_cap - off).min(train_block);
                let a = &samples_f32[off * dim..(off + rows) * dim];
                let c_slice = &mut sim_buf[..rows * num_lists];
                matmul_nt(a, &centroids, rows, num_lists, dim, c_slice);
                for r in 0..rows {
                    let row_sims = &c_slice[r * num_lists..(r + 1) * num_lists];
                    let mut best_k = 0usize;
                    let mut best_v = row_sims[0];
                    for (k, &v) in row_sims.iter().enumerate().skip(1) {
                        if v > best_v {
                            best_v = v;
                            best_k = k;
                        }
                    }
                    counts[best_k] += 1;
                    let src_vec = &samples_f32[(off + r) * dim..(off + r + 1) * dim];
                    let dst_acc = &mut new_centroids[best_k * dim..(best_k + 1) * dim];
                    for (d, &s) in dst_acc.iter_mut().zip(src_vec.iter()) {
                        *d += s;
                    }
                }
                off += rows;
            }

            for k in 0..num_lists {
                let dst = &mut centroids[k * dim..(k + 1) * dim];
                if counts[k] == 0 {
                    let pick = rng.next_usize(sample_cap);
                    dst.copy_from_slice(&samples_f32[pick * dim..(pick + 1) * dim]);
                } else {
                    dst.copy_from_slice(&new_centroids[k * dim..(k + 1) * dim]);
                    l2_norm_inplace(dst);
                }
            }
        }
        drop(samples_f32);
        drop(min_dist_sq);
        drop(dots_tmp);
        drop(new_centroids);

        // 4. Assign all vectors to nearest centroid using batched `cblas_sgemm`.
        let mut assignments = vec![0u32; num_vectors];
        let mut list_counts = vec![0usize; num_lists];
        let assign_block = DEFAULT_ASSIGN_BLOCK.min(num_vectors);
        let mut block_f32 = vec![0.0f32; assign_block * dim];
        let mut assign_sims = vec![0.0f32; assign_block * num_lists];

        let mut base = 0usize;
        while base < num_vectors {
            let rows = (num_vectors - base).min(assign_block);
            let f16_slice = &vectors_f16[base * dim..(base + rows) * dim];
            let f32_slice = &mut block_f32[..rows * dim];
            convert_f16_to_f32(f16_slice, f32_slice);
            let c_slice = &mut assign_sims[..rows * num_lists];
            matmul_nt(f32_slice, &centroids, rows, num_lists, dim, c_slice);

            for r in 0..rows {
                let row_sims = &c_slice[r * num_lists..(r + 1) * num_lists];
                let mut best_k = 0usize;
                let mut best_v = row_sims[0];
                for (k, &v) in row_sims.iter().enumerate().skip(1) {
                    if v > best_v {
                        best_v = v;
                        best_k = k;
                    }
                }
                assignments[base + r] = best_k as u32;
                list_counts[best_k] += 1;
            }
            base += rows;
        }
        drop(block_f32);
        drop(assign_sims);

        // 5. Build CSR offsets and permute IDs/vectors into list-grouped layout.
        let mut list_offsets = vec![0u64; num_lists + 1];
        for k in 0..num_lists {
            list_offsets[k + 1] = list_offsets[k] + list_counts[k] as u64;
        }
        let mut cursor: Vec<usize> = list_offsets[..num_lists]
            .iter()
            .map(|&v| v as usize)
            .collect();
        let mut order = vec![0u32; num_vectors];
        for (src_idx, &k) in assignments.iter().enumerate() {
            let dst_idx = cursor[k as usize];
            cursor[k as usize] += 1;
            order[dst_idx] = src_idx as u32;
        }
        drop(assignments);
        drop(cursor);

        // 6. Compute 64-byte aligned section offsets and write atomically.
        let centroids_offset = HEADER_SIZE;
        let centroids_bytes = centroids.len() * std::mem::size_of::<f32>();
        let offsets_offset = align_up(centroids_offset + centroids_bytes, SECTION_ALIGN);
        let offsets_bytes = list_offsets.len() * std::mem::size_of::<u64>();
        let ids_offset = align_up(offsets_offset + offsets_bytes, SECTION_ALIGN);
        let ids_bytes = std::mem::size_of_val(ids);
        let vectors_offset = align_up(ids_offset + ids_bytes, SECTION_ALIGN);
        let vectors_bytes = num_vectors * dim * std::mem::size_of::<u16>();
        let total_file_bytes = (vectors_offset + vectors_bytes) as u64;

        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let seq = TMP_FILE_COUNTER.fetch_add(1, AtomicOrdering::Relaxed);
        let tmp_name = format!(
            "{}.tmp.{}.{seq}",
            path.file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("index.ivf"),
            std::process::id()
        );
        let tmp_path = path.with_file_name(tmp_name);
        let write_result = (|| -> Result<()> {
            let file = File::create(&tmp_path)?;
            let mut w = BufWriter::with_capacity(4 * 1024 * 1024, file);

            let mut header = [0u8; HEADER_SIZE];
            header[0..8].copy_from_slice(MAGIC);
            header[8..12].copy_from_slice(&FORMAT_VERSION.to_le_bytes());
            header[12..16].copy_from_slice(&(dim as u32).to_le_bytes());
            header[16..20].copy_from_slice(&(num_lists as u32).to_le_bytes());
            header[24..32].copy_from_slice(&(num_vectors as u64).to_le_bytes());
            header[32..40].copy_from_slice(&(centroids_offset as u64).to_le_bytes());
            header[40..48].copy_from_slice(&(offsets_offset as u64).to_le_bytes());
            header[48..56].copy_from_slice(&(ids_offset as u64).to_le_bytes());
            header[56..64].copy_from_slice(&(vectors_offset as u64).to_le_bytes());
            header[64..72].copy_from_slice(&config.db_generation.to_le_bytes());
            w.write_all(&header)?;
            let mut written = HEADER_SIZE;

            let c_bytes = unsafe {
                std::slice::from_raw_parts(centroids.as_ptr().cast::<u8>(), centroids_bytes)
            };
            w.write_all(c_bytes)?;
            written += centroids_bytes;
            write_zeros(&mut w, offsets_offset - written)?;
            written = offsets_offset;

            let o_bytes = unsafe {
                std::slice::from_raw_parts(list_offsets.as_ptr().cast::<u8>(), offsets_bytes)
            };
            w.write_all(o_bytes)?;
            written += offsets_bytes;
            write_zeros(&mut w, ids_offset - written)?;
            written = ids_offset;

            for &src in &order {
                w.write_all(&ids[src as usize].to_le_bytes())?;
            }
            written += ids_bytes;
            write_zeros(&mut w, vectors_offset - written)?;

            let row_bytes = dim * std::mem::size_of::<u16>();
            for &src in &order {
                let off = src as usize * dim;
                let row_ptr = unsafe { vectors_f16.as_ptr().add(off).cast::<u8>() };
                let row_slice = unsafe { std::slice::from_raw_parts(row_ptr, row_bytes) };
                w.write_all(row_slice)?;
            }

            w.flush()?;
            let file = w.into_inner().map_err(|e| e.into_error())?;
            file.sync_all()?;
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let _ = file.set_permissions(fs::Permissions::from_mode(0o444));
            }
            Ok(())
        })();

        if let Err(err) = write_result {
            let _ = fs::remove_file(&tmp_path);
            return Err(err);
        }
        fs::rename(&tmp_path, path)?;

        Ok(IvfBuildStats {
            num_vectors,
            dim,
            num_lists,
            file_bytes: total_file_bytes,
            elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
        })
    }

    /// Search for the top `top_k` approximate nearest neighbors by probing `nprobe` lists.
    ///
    /// Expects `query_norm` to be L2-normalized with length `self.dim()`.
    pub fn search(&self, query_norm: &[f32], top_k: usize, nprobe: usize) -> Vec<(i64, f32)> {
        if top_k == 0 || self.num_vectors == 0 || query_norm.len() != self.dim {
            return Vec::new();
        }
        let eff_probe = nprobe.clamp(1, self.num_lists);
        let centroids = self.centroids();
        let offsets = self.list_offsets();
        let all_ids = self.ids();
        let all_vecs_f16 = self.vectors_f16();
        let dim = self.dim;

        SEARCH_SCRATCH.with(|cell| {
            let mut scratch = cell.borrow_mut();
            let IvfSearchScratch {
                centroid_scores,
                probed,
                f32_block,
                scores_block,
                top_k: top_buf,
            } = &mut *scratch;

            centroid_scores.resize(self.num_lists, 0.0);
            matvec_dot(centroids, self.num_lists, dim, query_norm, centroid_scores);

            probed.clear();
            probed.reserve(self.num_lists);
            for (k, &s) in centroid_scores.iter().enumerate() {
                probed.push((k, s));
            }
            if probed.len() > eff_probe {
                probed.select_nth_unstable_by(eff_probe - 1, |a, b| {
                    b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal)
                });
                probed.truncate(eff_probe);
            }

            top_buf.clear();
            top_buf.reserve(top_k);
            let mut worst_idx = 0usize;

            for &(list_id, _) in probed.iter() {
                let start = offsets[list_id] as usize;
                let end = offsets[list_id + 1] as usize;
                let mut cur = start;
                while cur < end {
                    let rows = (end - cur).min(SEARCH_BLOCK_ROWS);
                    let elems = rows * dim;
                    f32_block.resize(elems, 0.0);
                    scores_block.resize(rows, 0.0);

                    convert_f16_to_f32(
                        &all_vecs_f16[cur * dim..cur * dim + elems],
                        &mut f32_block[..elems],
                    );
                    matvec_dot(
                        &f32_block[..elems],
                        rows,
                        dim,
                        query_norm,
                        &mut scores_block[..rows],
                    );

                    for r in 0..rows {
                        let cand = (all_ids[cur + r], scores_block[r]);
                        if top_buf.len() < top_k {
                            top_buf.push(cand);
                            if top_buf.len() == top_k {
                                worst_idx = find_worst_idx(top_buf);
                            }
                        } else if score_cmp_desc(&cand, &top_buf[worst_idx]) == Ordering::Less {
                            top_buf[worst_idx] = cand;
                            worst_idx = find_worst_idx(top_buf);
                        }
                    }
                    cur += rows;
                }
            }

            top_buf.sort_by(score_cmp_desc);
            top_buf.clone()
        })
    }
}

#[inline]
fn find_worst_idx(items: &[(i64, f32)]) -> usize {
    let mut worst = 0usize;
    for (j, item) in items.iter().enumerate().skip(1) {
        if score_cmp_desc(item, &items[worst]) == Ordering::Greater {
            worst = j;
        }
    }
    worst
}

fn write_zeros(w: &mut BufWriter<File>, count: usize) -> Result<()> {
    if count == 0 {
        return Ok(());
    }
    let zeros = vec![0u8; count];
    w.write_all(&zeros)?;
    Ok(())
}

/// Build realistic clustered unit-normalized `f16` vectors for testing & benchmarking.
#[doc(hidden)]
pub fn generate_clustered_f16_vectors(
    num_vectors: usize,
    dim: usize,
    num_topics: usize,
    spread: f32,
    seed: u64,
) -> (Vec<i64>, Vec<u16>, Vec<f32>) {
    let mut rng = Rng64(seed.max(1));
    let topics = num_topics.max(1);
    let mut topic_centers = vec![0.0f32; topics * dim];
    for t in 0..topics {
        let off = t * dim;
        for d in 0..dim {
            topic_centers[off + d] = rng.next_f32() - 0.5;
        }
        l2_norm_inplace(&mut topic_centers[off..off + dim]);
    }

    let mut ids = Vec::with_capacity(num_vectors);
    let mut vecs_f16 = vec![0u16; num_vectors * dim];
    let mut row_f32 = vec![0.0f32; dim];
    for i in 0..num_vectors {
        ids.push((i + 1) as i64);
        let t = rng.next_usize(topics);
        let c_off = t * dim;
        for d in 0..dim {
            // Simple centered noise approximated by sum of 2 uniforms - 1.
            let noise = (rng.next_f32() + rng.next_f32() - 1.0) * spread;
            row_f32[d] = topic_centers[c_off + d] + noise;
        }
        l2_norm_inplace(&mut row_f32);
        convert_f32_to_f16(&row_f32, &mut vecs_f16[i * dim..(i + 1) * dim]);
    }
    (ids, vecs_f16, topic_centers)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_ivf_path(tag: &str) -> std::path::PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!(
            "ane_ivf_test_{tag}_{}_{nanos}.ivf",
            std::process::id()
        ))
    }

    #[test]
    fn vimage_f16_f32_roundtrip_matches_half() {
        let src: Vec<f32> = (-256..256).map(|i| i as f32 * 0.013).collect();
        let mut bits = vec![0u16; src.len()];
        let mut back = vec![0.0f32; src.len()];
        convert_f32_to_f16(&src, &mut bits);
        convert_f16_to_f32(&bits, &mut back);
        for (i, &v) in src.iter().enumerate() {
            let exp_bits = f16::from_f32(v).to_bits();
            assert_eq!(bits[i], exp_bits, "f32->f16 mismatch at {i}");
            assert!((back[i] - f16::from_bits(exp_bits).to_f32()).abs() < 1e-6);
        }
    }

    #[test]
    fn build_open_search_achieves_high_recall() {
        let path = temp_ivf_path("recall");
        let n = 10_000usize;
        let dim = 64usize;
        let (ids, vecs_f16, centers) = generate_clustered_f16_vectors(n, dim, 64, 0.08, 42);
        let stats = MmapIvfIndex::build_from_f16(
            &path,
            dim,
            &ids,
            &vecs_f16,
            IvfBuildConfig {
                num_lists: 64,
                kmeans_iters: 8,
                seed: 7,
                db_generation: 42,
            },
        )
        .unwrap();
        assert_eq!(stats.num_vectors, n);
        assert!(stats.file_bytes > HEADER_SIZE as u64);

        let idx = MmapIvfIndex::open(&path).unwrap();
        assert_eq!(idx.dim(), dim);
        assert_eq!(idx.num_lists(), 64);
        assert_eq!(idx.num_vectors(), n);
        assert_eq!(idx.db_generation(), 42);

        // Exact reference buffer.
        let mut all_f32 = vec![0.0f32; n * dim];
        convert_f16_to_f32(&vecs_f16, &mut all_f32);
        let mut exact_scores = vec![0.0f32; n];

        let mut hit_total = 0usize;
        let queries = 20usize;
        for q in 0..queries {
            let mut qvec = centers[(q % 64) * dim..((q % 64) + 1) * dim].to_vec();
            qvec[0] += 0.02 * (q as f32 - 10.0);
            l2_norm_inplace(&mut qvec);

            matvec_dot(&all_f32, n, dim, &qvec, &mut exact_scores);
            let mut exact_pairs: Vec<(i64, f32)> = ids
                .iter()
                .copied()
                .zip(exact_scores.iter().copied())
                .collect();
            exact_pairs.sort_by(score_cmp_desc);
            let truth: HashSet<i64> = exact_pairs.iter().take(10).map(|&(id, _)| id).collect();

            let ann = idx.search(&qvec, 10, 8);
            assert_eq!(ann.len(), 10);
            for &(id, _) in &ann {
                if truth.contains(&id) {
                    hit_total += 1;
                }
            }
        }
        let recall = hit_total as f64 / (queries * 10) as f64;
        assert!(
            recall >= 0.98,
            "expected Recall@10 >= 0.98, got {recall:.4}"
        );

        let _ = fs::remove_file(&path);
    }

    #[test]
    fn open_rejects_corrupt_or_truncated_files() {
        let path = temp_ivf_path("corrupt");
        fs::write(&path, b"BADMAGIC1234").unwrap();
        assert!(MmapIvfIndex::open(&path).is_err());

        fs::write(&path, vec![0u8; 128]).unwrap();
        assert!(MmapIvfIndex::open(&path).is_err());

        let _ = fs::remove_file(&path);
    }

    #[test]
    fn open_rejects_overlapping_and_header_aliasing_sections() {
        let path = temp_ivf_path("overlap");
        let make_header = |centroids_off: u64, offsets_off: u64, ids_off: u64, vecs_off: u64| {
            let mut buf = vec![0u8; 512];
            buf[0..8].copy_from_slice(MAGIC);
            buf[8..12].copy_from_slice(&FORMAT_VERSION.to_le_bytes());
            buf[12..16].copy_from_slice(&4u32.to_le_bytes()); // dim=4
            buf[16..20].copy_from_slice(&2u32.to_le_bytes()); // num_lists=2
            buf[24..32].copy_from_slice(&2u64.to_le_bytes()); // num_vectors=2
            buf[32..40].copy_from_slice(&centroids_off.to_le_bytes());
            buf[40..48].copy_from_slice(&offsets_off.to_le_bytes());
            buf[48..56].copy_from_slice(&ids_off.to_le_bytes());
            buf[56..64].copy_from_slice(&vecs_off.to_le_bytes());
            buf
        };

        // Case 1: centroids starts inside the 128-byte header (offset 64).
        let buf = make_header(64, 192, 256, 320);
        fs::write(&path, &buf).unwrap();
        let err = MmapIvfIndex::open(&path)
            .err()
            .expect("expected header overlap error")
            .to_string();
        assert!(err.contains("overlaps header"), "unexpected err: {err}");

        // Case 2: offsets overlaps centroids (centroids is [128..160], offsets starts at 144).
        let buf = make_header(128, 144, 256, 320);
        fs::write(&path, &buf).unwrap();
        let err = MmapIvfIndex::open(&path)
            .err()
            .expect("expected section overlap error")
            .to_string();
        assert!(err.contains("overlaps"), "unexpected err: {err}");

        let _ = fs::remove_file(&path);
    }

    #[test]
    fn owned_backing_survives_external_file_truncation_without_sigbus() {
        let path = temp_ivf_path("owned-truncate");
        let dim = 8usize;
        let ids = vec![101i64, 202, 303];
        let mut f16_vecs = vec![0u16; ids.len() * dim];
        let mut v0 = vec![0.0f32; dim];
        v0[0] = 1.0;
        let mut v1 = vec![0.0f32; dim];
        v1[1] = 1.0;
        let mut v2 = vec![0.0f32; dim];
        v2[2] = 1.0;
        convert_f32_to_f16(&v0, &mut f16_vecs[0..dim]);
        convert_f32_to_f16(&v1, &mut f16_vecs[dim..2 * dim]);
        convert_f32_to_f16(&v2, &mut f16_vecs[2 * dim..3 * dim]);

        let cfg = IvfBuildConfig {
            num_lists: 2,
            kmeans_iters: 4,
            seed: 42,
            db_generation: 7,
        };
        MmapIvfIndex::build_from_f16(&path, dim, &ids, &f16_vecs, cfg).unwrap();

        let idx = MmapIvfIndex::open(&path).unwrap();
        // Simulate an external process making the file writable and truncating it to 0 bytes.
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&path, fs::Permissions::from_mode(0o644)).unwrap();
        }
        File::create(&path).unwrap().set_len(0).unwrap();

        let hits = idx.search(&v1, 1, 2);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].0, 202);
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn saved_ivf_file_is_readonly_and_atomic_rebuild_replaces_it() {
        let path = temp_ivf_path("readonly-rebuild");
        let dim = 4usize;
        let ids = vec![1i64, 2];
        let mut f16_vecs = vec![0u16; ids.len() * dim];
        convert_f32_to_f16(&[1.0, 0.0, 0.0, 0.0], &mut f16_vecs[0..4]);
        convert_f32_to_f16(&[0.0, 1.0, 0.0, 0.0], &mut f16_vecs[4..8]);

        let cfg1 = IvfBuildConfig {
            num_lists: 1,
            kmeans_iters: 2,
            seed: 1,
            db_generation: 1,
        };
        MmapIvfIndex::build_from_f16(&path, dim, &ids, &f16_vecs, cfg1).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(&path).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o444, "expected read-only 0o444 mode, got {mode:o}");
        }

        // Atomic rename replacement succeeds cleanly even over a 0o444 file.
        let cfg2 = IvfBuildConfig {
            db_generation: 2,
            ..cfg1
        };
        MmapIvfIndex::build_from_f16(&path, dim, &ids, &f16_vecs, cfg2).unwrap();
        let reopened = MmapIvfIndex::open(&path).unwrap();
        assert_eq!(reopened.db_generation(), 2);

        let _ = fs::remove_file(&path);
    }
}
