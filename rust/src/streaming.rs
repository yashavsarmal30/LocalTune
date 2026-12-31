// SPDX-License-Identifier: Apache-2.0
//! Memory-bounded streaming kernels and SHA-256-verified weight offloading
//! (`#![forbid(unsafe_code)]`).
//!
//! Includes:
//! - Tiled online-softmax causal GQA attention without materializing `[T, T]` scores.
//! - Vocab-chunked streaming LM-head cross-entropy and analytical gradients without
//!   materializing `[T, V]` logits.
//! - [`OffloadStore`]: a symlink-refusing, SHA-256-verified disk lease manager for frozen weights.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use crate::sha256::Sha256;
use crate::tensor::Tensor;
use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

/// Default tile size used by [`streaming_causal_attention`].
pub const DEFAULT_ATTENTION_BLOCK_SIZE: usize = 32;

/// Chunk size (in `f32` elements, 64 KiB) used for streaming disk I/O and hashing.
const IO_CHUNK_FLOATS: usize = 16 * 1024;

/// Monotonic per-process counter guaranteeing unique shard filenames and temp directories.
static STORE_SEQ: AtomicU64 = AtomicU64::new(0);

/// Tiled online-softmax causal grouped-query attention on 2D `[T, H * D]` tensors.
///
/// Uses [`DEFAULT_ATTENTION_BLOCK_SIZE`] and never materializes a full `[T_q, T_k]`
/// score matrix. Matches [`crate::tensor::causal_attention`] within `1e-5`.
pub fn streaming_causal_attention(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    scale: f32,
) -> Result<Tensor, String> {
    streaming_causal_attention_tiled(
        q,
        k,
        v,
        n_heads,
        n_kv_heads,
        head_dim,
        scale,
        DEFAULT_ATTENTION_BLOCK_SIZE,
    )
}

/// Tiled online-softmax causal GQA attention with an explicit key/query `block_size`.
///
/// Working scratch is strictly `O(block_size + head_dim)`. Requires 2D packed
/// token-major tensors `q: [T_q, n_heads * head_dim]` and
/// `k, v: [T_k, n_kv_heads * head_dim]` with `T_k >= T_q`.
#[allow(clippy::too_many_arguments)]
pub fn streaming_causal_attention_tiled(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    scale: f32,
    block_size: usize,
) -> Result<Tensor, String> {
    q.validate()?;
    k.validate()?;
    v.validate()?;
    if block_size == 0 {
        return Err("streaming_causal_attention: block_size must be > 0".to_string());
    }
    if n_heads == 0 || n_kv_heads == 0 || head_dim == 0 {
        return Err(
            "streaming_causal_attention: n_heads, n_kv_heads, and head_dim must be > 0".to_string(),
        );
    }
    if n_heads % n_kv_heads != 0 {
        return Err(format!(
            "streaming_causal_attention: n_heads ({n_heads}) must be divisible by n_kv_heads ({n_kv_heads})"
        ));
    }
    if !scale.is_finite() {
        return Err(format!(
            "streaming_causal_attention: non-finite scale {scale}"
        ));
    }
    if k.shape != v.shape {
        return Err(format!(
            "streaming_causal_attention: k shape {:?} must match v shape {:?}",
            k.shape, v.shape
        ));
    }
    if q.shape.len() != 2 || k.shape.len() != 2 {
        return Err(format!(
            "streaming_causal_attention expects 2D [T, H*D] tensors, got q={:?}, k={:?}",
            q.shape, k.shape
        ));
    }

    let q_hidden = n_heads
        .checked_mul(head_dim)
        .ok_or_else(|| "streaming_causal_attention: q hidden size overflows usize".to_string())?;
    let kv_hidden = n_kv_heads
        .checked_mul(head_dim)
        .ok_or_else(|| "streaming_causal_attention: kv hidden size overflows usize".to_string())?;
    let t_q = q.shape[0];
    let t_k = k.shape[0];
    if q.shape[1] != q_hidden || k.shape[1] != kv_hidden {
        return Err(format!(
            "streaming_causal_attention dim mismatch: q={:?} (expected last {q_hidden}), k={:?} (expected last {kv_hidden})",
            q.shape, k.shape
        ));
    }
    if t_k < t_q {
        return Err(format!(
            "streaming_causal_attention: t_k ({t_k}) must be >= t_q ({t_q})"
        ));
    }
    if t_q == 0 {
        return Ok(Tensor {
            data: Vec::new(),
            shape: q.shape.clone(),
        });
    }

    let group = n_heads / n_kv_heads;
    let offset = t_k - t_q;
    let scale_d = f64::from(scale);
    let mut out = vec![0.0_f32; q.data.len()];
    let mut tile_scores = vec![0.0_f64; block_size];
    let mut acc = vec![0.0_f64; head_dim];

    for h in 0..n_heads {
        let kv_h = h / group;
        let q_col = h * head_dim;
        let kv_col = kv_h * head_dim;

        let mut q_start = 0;
        while q_start < t_q {
            let q_end = (q_start + block_size).min(t_q);
            for i in q_start..q_end {
                let q_base = i * q_hidden + q_col;
                let q_slice = &q.data[q_base..q_base + head_dim];
                let causal_end = i + offset;

                let mut m = f64::NEG_INFINITY;
                let mut l = 0.0_f64;
                acc.fill(0.0);

                let mut k_start = 0;
                while k_start <= causal_end {
                    let k_end = (k_start + block_size).min(causal_end + 1);
                    let tile_len = k_end - k_start;

                    let mut tile_max = f64::NEG_INFINITY;
                    for (idx, score_slot) in tile_scores.iter_mut().take(tile_len).enumerate() {
                        let j = k_start + idx;
                        let k_base = j * kv_hidden + kv_col;
                        let k_slice = &k.data[k_base..k_base + head_dim];
                        let mut dot = 0.0_f64;
                        for (&qv, &kv) in q_slice.iter().zip(k_slice.iter()) {
                            dot += f64::from(qv) * f64::from(kv);
                        }
                        let s = dot * scale_d;
                        if !s.is_finite() {
                            return Err("streaming_causal_attention: non-finite attention score"
                                .to_string());
                        }
                        *score_slot = s;
                        if s > tile_max {
                            tile_max = s;
                        }
                    }

                    let m_new = m.max(tile_max);
                    let alpha = if m.is_finite() {
                        (m - m_new).exp()
                    } else {
                        0.0
                    };
                    l *= alpha;
                    for a in &mut acc {
                        *a *= alpha;
                    }

                    for (idx, &s) in tile_scores.iter().take(tile_len).enumerate() {
                        let j = k_start + idx;
                        let w = (s - m_new).exp();
                        l += w;
                        let v_base = j * kv_hidden + kv_col;
                        let v_slice = &v.data[v_base..v_base + head_dim];
                        for (a, &vv) in acc.iter_mut().zip(v_slice.iter()) {
                            *a += w * f64::from(vv);
                        }
                    }

                    m = m_new;
                    k_start = k_end;
                }

                let inv_l = if l > 0.0 { 1.0 / l } else { 0.0 };
                let o_slice = &mut out[q_base..q_base + head_dim];
                for (dst, &a) in o_slice.iter_mut().zip(acc.iter()) {
                    *dst = (a * inv_l) as f32;
                }
            }
            q_start = q_end;
        }
    }

    Ok(Tensor {
        data: out,
        shape: q.shape.clone(),
    })
}

/// Shift-free vocab-chunked LM-head cross-entropy and analytical gradients.
///
/// Given `hidden: [T, H]` and `lm_head_w: [V, H]`, computes the exact same mean
/// loss and gradients `(mean_loss, d_hidden, d_lm_head_w)` as materializing
/// `logits = hidden @ lm_head_w^T` and calling
/// [`crate::losses::causal_lm_cross_entropy`], while keeping logit scratch
/// bounded to `O(chunk_vocab)` instead of `O(T * V)`.
///
/// Rows with `targets[t] == ignore_index` contribute zero loss and zero gradient.
/// When no active rows remain, returns `(0.0, zeros, zeros)`.
pub fn streaming_lm_cross_entropy(
    hidden: &Tensor,
    lm_head_w: &Tensor,
    targets: &[i64],
    ignore_index: i64,
    chunk_vocab: usize,
) -> Result<(f32, Vec<f32>, Vec<f32>), String> {
    hidden.validate()?;
    lm_head_w.validate()?;
    if hidden.shape.len() != 2 || lm_head_w.shape.len() != 2 {
        return Err(format!(
            "streaming_lm_cross_entropy expects 2D hidden [T, H] and weight [V, H], got {:?} and {:?}",
            hidden.shape, lm_head_w.shape
        ));
    }
    let t_len = hidden.shape[0];
    let h_dim = hidden.shape[1];
    let vocab = lm_head_w.shape[0];
    if lm_head_w.shape[1] != h_dim {
        return Err(format!(
            "streaming_lm_cross_entropy: hidden width {h_dim} does not match weight width {}",
            lm_head_w.shape[1]
        ));
    }
    if vocab == 0 {
        return Err("streaming_lm_cross_entropy: vocab must be positive".to_string());
    }
    if targets.len() != t_len {
        return Err(format!(
            "streaming_lm_cross_entropy: targets length {} does not match hidden rows {t_len}",
            targets.len()
        ));
    }
    if chunk_vocab == 0 {
        return Err("streaming_lm_cross_entropy: chunk_vocab must be > 0".to_string());
    }

    let mut d_hidden = vec![0.0_f32; hidden.data.len()];
    let mut d_lm_head_w = vec![0.0_f32; lm_head_w.data.len()];

    let mut valid_count = 0usize;
    for &target in targets {
        if target == ignore_index {
            continue;
        }
        if target < 0 || (target as u64) >= (vocab as u64) {
            return Err(
                "streaming_lm_cross_entropy: target token id out of vocabulary range".to_string(),
            );
        }
        valid_count += 1;
    }

    if valid_count == 0 {
        return Ok((0.0, d_hidden, d_lm_head_w));
    }

    let inv_n = 1.0_f64 / (valid_count as f64);
    let tile_cap = chunk_vocab.min(vocab);
    let mut tile_logits = vec![0.0_f64; tile_cap];
    let mut dh_acc = vec![0.0_f64; h_dim];
    let mut loss_sum = 0.0_f64;

    for (t, &target) in targets.iter().enumerate() {
        if target == ignore_index {
            continue;
        }
        let cls = target as usize;
        let h_base = t * h_dim;
        let h_row = &hidden.data[h_base..h_base + h_dim];

        // Pass 1: online logsumexp across vocab tiles.
        let mut m = f64::NEG_INFINITY;
        let mut l = 0.0_f64;
        let mut target_logit = 0.0_f64;

        let mut v_start = 0;
        while v_start < vocab {
            let v_end = (v_start + chunk_vocab).min(vocab);
            let tile_len = v_end - v_start;
            let mut tile_max = f64::NEG_INFINITY;

            for (offset, slot) in tile_logits.iter_mut().take(tile_len).enumerate() {
                let v = v_start + offset;
                let w_base = v * h_dim;
                let w_row = &lm_head_w.data[w_base..w_base + h_dim];
                let mut z = 0.0_f64;
                for (&hv, &wv) in h_row.iter().zip(w_row.iter()) {
                    z += f64::from(hv) * f64::from(wv);
                }
                if !z.is_finite() {
                    return Err(
                        "streaming_lm_cross_entropy: non-finite logit encountered".to_string()
                    );
                }
                *slot = z;
                if v == cls {
                    target_logit = z;
                }
                if z > tile_max {
                    tile_max = z;
                }
            }

            let m_new = m.max(tile_max);
            let alpha = if m.is_finite() {
                (m - m_new).exp()
            } else {
                0.0
            };
            l *= alpha;
            for &z in tile_logits.iter().take(tile_len) {
                l += (z - m_new).exp();
            }
            m = m_new;
            v_start = v_end;
        }

        loss_sum += (m + l.ln()) - target_logit;

        // Pass 2: recompute vocab tiles to accumulate d_hidden[t] and d_lm_head_w.
        let inv_l = 1.0_f64 / l;
        dh_acc.fill(0.0);

        let mut v_start = 0;
        while v_start < vocab {
            let v_end = (v_start + chunk_vocab).min(vocab);
            for v in v_start..v_end {
                let w_base = v * h_dim;
                let w_row = &lm_head_w.data[w_base..w_base + h_dim];
                let mut z = 0.0_f64;
                for (&hv, &wv) in h_row.iter().zip(w_row.iter()) {
                    z += f64::from(hv) * f64::from(wv);
                }
                let p = (z - m).exp() * inv_l;
                let one_hot = if v == cls { 1.0_f64 } else { 0.0_f64 };
                let g = (p - one_hot) * inv_n;

                let dw_row = &mut d_lm_head_w[w_base..w_base + h_dim];
                for ((dh, &wv), (dw, &hv)) in dh_acc
                    .iter_mut()
                    .zip(w_row.iter())
                    .zip(dw_row.iter_mut().zip(h_row.iter()))
                {
                    *dh += g * f64::from(wv);
                    *dw = (f64::from(*dw) + g * f64::from(hv)) as f32;
                }
            }
            v_start = v_end;
        }

        let dh_dst = &mut d_hidden[h_base..h_base + h_dim];
        for (dst, &val) in dh_dst.iter_mut().zip(dh_acc.iter()) {
            *dst = val as f32;
        }
    }

    Ok(((loss_sum * inv_n) as f32, d_hidden, d_lm_head_w))
}

struct OffloadEntry {
    path: PathBuf,
    numel: usize,
    bytes: u64,
    sha256: String,
    resident: bool,
}

/// SHA-256-verified frozen-weight disk lease manager.
///
/// Writes registered `f32` slices atomically using little-endian bytes and opaque
/// numeric shard filenames (preventing path traversal and name collisions).
/// Rejects symlinks on the backing directory and every shard file via
/// [`fs::symlink_metadata`], and verifies exact byte length and SHA-256 digest
/// on every [`OffloadStore::load`].
pub struct OffloadStore {
    dir: PathBuf,
    remove_dir_on_cleanup: bool,
    store_id: u64,
    next_shard: u64,
    entries: BTreeMap<String, OffloadEntry>,
    loads: u64,
    evictions: u64,
    bytes_written: u64,
    bytes_read: u64,
}

impl OffloadStore {
    /// Open or create an offload store rooted at `dir`.
    ///
    /// Rejects paths that are symlinks or non-directory entries. When `dir`
    /// already exists, [`OffloadStore::cleanup`] deletes only shards created by
    /// this store; when `dir` is newly created here, `cleanup` also removes `dir`.
    pub fn new(dir: impl Into<PathBuf>) -> Result<Self, String> {
        let dir = dir.into();
        if dir.as_os_str().is_empty() {
            return Err("OffloadStore: directory path must not be empty".to_string());
        }

        let remove_dir_on_cleanup = match fs::symlink_metadata(&dir) {
            Ok(meta) => {
                if !meta.file_type().is_dir() {
                    return Err(
                        "OffloadStore: backing path must be a regular non-symlink directory"
                            .to_string(),
                    );
                }
                false
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                fs::create_dir_all(&dir)
                    .map_err(|e| format!("OffloadStore: failed creating directory: {e}"))?;
                verify_regular_dir(&dir)?;
                true
            }
            Err(err) => {
                return Err(format!(
                    "OffloadStore: failed inspecting directory metadata: {err}"
                ));
            }
        };

        Ok(Self {
            dir,
            remove_dir_on_cleanup,
            store_id: STORE_SEQ.fetch_add(1, Ordering::Relaxed),
            next_shard: 0,
            entries: BTreeMap::new(),
            loads: 0,
            evictions: 0,
            bytes_written: 0,
            bytes_read: 0,
        })
    }

    /// Create an offload store in a fresh unique directory under `std::env::temp_dir()`.
    pub fn new_temp(prefix: &str) -> Result<Self, String> {
        let clean_prefix: String = prefix
            .chars()
            .filter(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_')
            .collect();
        let tag = if clean_prefix.is_empty() {
            "localtune-offload"
        } else {
            clean_prefix.as_str()
        };
        let pid = std::process::id();
        let base = std::env::temp_dir();
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);

        loop {
            let id = STORE_SEQ.fetch_add(1, Ordering::Relaxed);
            let dir = base.join(format!("{tag}-{pid}-{nanos}-{id}"));
            match fs::create_dir(&dir) {
                Ok(()) => {
                    verify_regular_dir(&dir)?;
                    return Ok(Self {
                        dir,
                        remove_dir_on_cleanup: true,
                        store_id: id,
                        next_shard: 0,
                        entries: BTreeMap::new(),
                        loads: 0,
                        evictions: 0,
                        bytes_written: 0,
                        bytes_read: 0,
                    });
                }
                Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(err) => {
                    return Err(format!(
                        "OffloadStore: failed creating temp directory: {err}"
                    ));
                }
            }
        }
    }

    /// Return the store's backing directory path.
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Return the on-disk shard path for a registered tensor name, if present.
    pub fn shard_path(&self, name: &str) -> Option<&Path> {
        self.entries.get(name).map(|entry| entry.path.as_path())
    }

    /// Number of registered shard entries.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether the store has no registered shard entries.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Number of completed verified shard loads from disk.
    pub fn loads(&self) -> u64 {
        self.loads
    }

    /// Number of lease evictions performed.
    pub fn evictions(&self) -> u64 {
        self.evictions
    }

    /// Total payload bytes written to disk by [`OffloadStore::register`].
    pub fn bytes_written(&self) -> u64 {
        self.bytes_written
    }

    /// Total payload bytes read and verified from disk by [`OffloadStore::load`].
    pub fn bytes_read(&self) -> u64 {
        self.bytes_read
    }

    /// Persist a frozen `f32` tensor shard to disk and record its SHA-256 digest.
    pub fn register(&mut self, name: &str, data: &[f32]) -> Result<(), String> {
        if name.is_empty() {
            return Err("OffloadStore::register: name must not be empty".to_string());
        }
        if self.entries.contains_key(name) {
            return Err(format!("OffloadStore::register: duplicate name '{name}'"));
        }
        verify_regular_dir(&self.dir)?;

        let byte_len = (data.len() as u64)
            .checked_mul(4)
            .ok_or_else(|| "OffloadStore::register: payload size overflows u64".to_string())?;

        let seq = self.next_shard;
        self.next_shard = self
            .next_shard
            .checked_add(1)
            .ok_or_else(|| "OffloadStore::register: shard counter overflow".to_string())?;
        let pid = std::process::id();
        let final_path = self
            .dir
            .join(format!("lt-{pid}-{}-{seq}.shard", self.store_id));
        let tmp_path = self
            .dir
            .join(format!("lt-{pid}-{}-{seq}.shard.tmp", self.store_id));

        ensure_not_present(&final_path)?;
        let sha256 = write_shard_atomic(&tmp_path, &final_path, data)?;

        self.entries.insert(
            name.to_string(),
            OffloadEntry {
                path: final_path,
                numel: data.len(),
                bytes: byte_len,
                sha256,
                resident: true,
            },
        );
        self.bytes_written = self.bytes_written.saturating_add(byte_len);
        Ok(())
    }

    /// Load a registered shard from disk after rejecting symlinks and verifying SHA-256.
    pub fn load(&mut self, name: &str) -> Result<Vec<f32>, String> {
        verify_regular_dir(&self.dir)?;
        let entry = self
            .entries
            .get_mut(name)
            .ok_or_else(|| format!("OffloadStore::load: unknown entry '{name}'"))?;

        let meta = fs::symlink_metadata(&entry.path)
            .map_err(|e| format!("OffloadStore::load: missing shard for '{name}': {e}"))?;
        if !meta.file_type().is_file() {
            return Err(format!(
                "OffloadStore::load: shard for '{name}' must be a regular non-symlink file"
            ));
        }
        if meta.len() != entry.bytes {
            return Err(format!(
                "OffloadStore::load: size mismatch for '{name}' (expected {} bytes, got {})",
                entry.bytes,
                meta.len()
            ));
        }

        let file = File::open(&entry.path)
            .map_err(|e| format!("OffloadStore::load: failed opening shard for '{name}': {e}"))?;
        let mut bounded = file.take(entry.bytes.saturating_add(1));
        let mut buf = vec![0u8; IO_CHUNK_FLOATS * 4];
        let mut values = Vec::with_capacity(entry.numel);
        let mut hasher = Sha256::new();
        let mut total_read = 0u64;
        let mut carry = [0u8; 4];
        let mut carry_len = 0usize;

        loop {
            let n = bounded
                .read(&mut buf)
                .map_err(|e| format!("OffloadStore::load: read failed for '{name}': {e}"))?;
            if n == 0 {
                break;
            }
            total_read = total_read.saturating_add(n as u64);
            if total_read > entry.bytes {
                return Err(format!(
                    "OffloadStore::load: shard for '{name}' grew beyond expected {} bytes",
                    entry.bytes
                ));
            }
            let chunk = &buf[..n];
            hasher.update(chunk);

            let mut idx = 0usize;
            if carry_len > 0 {
                let need = 4 - carry_len;
                let take = need.min(chunk.len());
                carry[carry_len..carry_len + take].copy_from_slice(&chunk[..take]);
                carry_len += take;
                idx = take;
                if carry_len == 4 {
                    values.push(f32::from_le_bytes(carry));
                    carry_len = 0;
                }
            }
            let rest = &chunk[idx..];
            let mut pairs = rest.chunks_exact(4);
            for word in &mut pairs {
                values.push(f32::from_le_bytes([word[0], word[1], word[2], word[3]]));
            }
            let rem = pairs.remainder();
            if !rem.is_empty() {
                carry[..rem.len()].copy_from_slice(rem);
                carry_len = rem.len();
            }
        }

        if total_read != entry.bytes || carry_len != 0 || values.len() != entry.numel {
            return Err(format!(
                "OffloadStore::load: truncated payload for '{name}' (read {total_read} of {} bytes)",
                entry.bytes
            ));
        }

        let digest = hasher.finalize_hex();
        if digest != entry.sha256 {
            return Err(format!(
                "OffloadStore::load: SHA-256 mismatch for '{name}' (expected {}, got {digest})",
                entry.sha256
            ));
        }

        entry.resident = true;
        self.loads = self.loads.saturating_add(1);
        self.bytes_read = self.bytes_read.saturating_add(entry.bytes);
        Ok(values)
    }

    /// Mark a registered tensor's in-memory lease as evicted while retaining its disk shard.
    ///
    /// Calling `evict` on an already-evicted entry is a no-op.
    pub fn evict(&mut self, name: &str) -> Result<(), String> {
        let entry = self
            .entries
            .get_mut(name)
            .ok_or_else(|| format!("OffloadStore::evict: unknown entry '{name}'"))?;
        if entry.resident {
            entry.resident = false;
            self.evictions = self.evictions.saturating_add(1);
        }
        Ok(())
    }

    /// Remove all regular shard files owned by this store and, if owned, its backing directory.
    ///
    /// Refuses to unlink symlinks or non-regular files reported by [`fs::symlink_metadata`].
    pub fn cleanup(&mut self) -> Result<(), String> {
        let mut first_err: Option<String> = None;
        let drained = std::mem::take(&mut self.entries);

        for (name, entry) in drained {
            match fs::symlink_metadata(&entry.path) {
                Ok(meta) => {
                    if !meta.file_type().is_file() {
                        let msg = format!(
                            "OffloadStore::cleanup: refusing to remove non-regular shard for '{name}'"
                        );
                        if first_err.is_none() {
                            first_err = Some(msg);
                        }
                        continue;
                    }
                    if let Err(err) = fs::remove_file(&entry.path) {
                        if first_err.is_none() {
                            first_err = Some(format!(
                                "OffloadStore::cleanup: failed removing shard for '{name}': {err}"
                            ));
                        }
                    }
                }
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
                Err(err) => {
                    if first_err.is_none() {
                        first_err = Some(format!(
                            "OffloadStore::cleanup: failed inspecting shard for '{name}': {err}"
                        ));
                    }
                }
            }
        }

        if self.remove_dir_on_cleanup {
            match fs::symlink_metadata(&self.dir) {
                Ok(meta) => {
                    if !meta.file_type().is_dir() {
                        if first_err.is_none() {
                            first_err = Some(
                                "OffloadStore::cleanup: refusing to remove non-directory path"
                                    .to_string(),
                            );
                        }
                    } else if let Err(err) = fs::remove_dir(&self.dir) {
                        if first_err.is_none() {
                            first_err = Some(format!(
                                "OffloadStore::cleanup: failed removing directory: {err}"
                            ));
                        }
                    } else {
                        self.remove_dir_on_cleanup = false;
                    }
                }
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                    self.remove_dir_on_cleanup = false;
                }
                Err(err) => {
                    if first_err.is_none() {
                        first_err = Some(format!(
                            "OffloadStore::cleanup: failed inspecting directory: {err}"
                        ));
                    }
                }
            }
        }

        if let Some(err) = first_err {
            Err(err)
        } else {
            Ok(())
        }
    }
}

impl Drop for OffloadStore {
    fn drop(&mut self) {
        let _ = self.cleanup();
    }
}

fn verify_regular_dir(dir: &Path) -> Result<(), String> {
    let meta = fs::symlink_metadata(dir)
        .map_err(|e| format!("OffloadStore: failed inspecting directory metadata: {e}"))?;
    if !meta.file_type().is_dir() {
        return Err(
            "OffloadStore: backing path must be a regular non-symlink directory".to_string(),
        );
    }
    Ok(())
}

fn ensure_not_present(path: &Path) -> Result<(), String> {
    match fs::symlink_metadata(path) {
        Ok(_) => Err("OffloadStore: refusing to overwrite pre-existing shard path".to_string()),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(err) => Err(format!("OffloadStore: failed inspecting shard path: {err}")),
    }
}

fn write_shard_atomic(tmp_path: &Path, final_path: &Path, data: &[f32]) -> Result<String, String> {
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(tmp_path)
        .map_err(|e| format!("OffloadStore::register: failed creating temp shard: {e}"))?;

    let mut hasher = Sha256::new();
    let mut buf = Vec::with_capacity(IO_CHUNK_FLOATS.min(data.len()) * 4);
    let write_res = (|| -> Result<String, String> {
        for chunk in data.chunks(IO_CHUNK_FLOATS) {
            buf.clear();
            for &v in chunk {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            hasher.update(&buf);
            file.write_all(&buf)
                .map_err(|e| format!("OffloadStore::register: write failed: {e}"))?;
        }
        file.flush()
            .map_err(|e| format!("OffloadStore::register: flush failed: {e}"))?;
        Ok(hasher.finalize_hex())
    })();

    drop(file);

    let digest = match write_res {
        Ok(d) => d,
        Err(err) => {
            let _ = fs::remove_file(tmp_path);
            return Err(err);
        }
    };

    if let Err(err) = fs::rename(tmp_path, final_path) {
        let _ = fs::remove_file(tmp_path);
        return Err(format!(
            "OffloadStore::register: atomic rename failed: {err}"
        ));
    }

    Ok(digest)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::losses::causal_lm_cross_entropy;
    use crate::tensor::{causal_attention, matmul, matmul_rhs_t};

    fn assert_close(actual: f32, expected: f32, tol: f32, label: &str) {
        let diff = (actual - expected).abs();
        assert!(
            diff <= tol,
            "{label}: expected {expected}, got {actual} (diff {diff} > tol {tol})"
        );
    }

    #[test]
    fn streaming_causal_attention_matches_reference_mha_gqa_and_odd_tiles() {
        let scale = 1.0_f32 / 8.0_f32.sqrt();

        // MHA square case across default and odd tile sizes.
        let q_mha = Tensor::randn_seeded(vec![19, 4 * 8], 1, 0.7).unwrap();
        let k_mha = Tensor::randn_seeded(vec![19, 4 * 8], 2, 0.7).unwrap();
        let v_mha = Tensor::randn_seeded(vec![19, 4 * 8], 3, 0.7).unwrap();
        let ref_mha = causal_attention(&q_mha, &k_mha, &v_mha, 4, 4, 8, scale).unwrap();
        let out_default =
            streaming_causal_attention(&q_mha, &k_mha, &v_mha, 4, 4, 8, scale).unwrap();
        for (idx, (&a, &b)) in out_default.data.iter().zip(ref_mha.data.iter()).enumerate() {
            assert_close(a, b, 1e-5, &format!("mha_default[{idx}]"));
        }
        for bs in [1, 3, 5, 7, 64] {
            let out = streaming_causal_attention_tiled(&q_mha, &k_mha, &v_mha, 4, 4, 8, scale, bs)
                .unwrap();
            for (idx, (&a, &b)) in out.data.iter().zip(ref_mha.data.iter()).enumerate() {
                assert_close(a, b, 1e-5, &format!("mha_bs{bs}[{idx}]"));
            }
        }

        // GQA rectangular case (t_k > t_q) with odd tile sizes.
        let q_gqa = Tensor::randn_seeded(vec![11, 6 * 8], 4, 0.9).unwrap();
        let k_gqa = Tensor::randn_seeded(vec![17, 2 * 8], 5, 0.9).unwrap();
        let v_gqa = Tensor::randn_seeded(vec![17, 2 * 8], 6, 0.9).unwrap();
        let ref_gqa = causal_attention(&q_gqa, &k_gqa, &v_gqa, 6, 2, 8, scale).unwrap();
        for bs in [1, 2, 3, 7, 13, 32] {
            let out = streaming_causal_attention_tiled(&q_gqa, &k_gqa, &v_gqa, 6, 2, 8, scale, bs)
                .unwrap();
            assert_eq!(out.shape, ref_gqa.shape);
            for (idx, (&a, &b)) in out.data.iter().zip(ref_gqa.data.iter()).enumerate() {
                assert_close(a, b, 1e-5, &format!("gqa_bs{bs}[{idx}]"));
            }
        }

        // Invalid inputs rejected cleanly.
        assert!(
            streaming_causal_attention_tiled(&q_gqa, &k_gqa, &v_gqa, 6, 2, 8, scale, 0).is_err()
        );
        assert!(streaming_causal_attention(&k_gqa, &q_gqa, &q_gqa, 6, 2, 8, scale).is_err());
        assert!(streaming_causal_attention(&q_gqa, &k_gqa, &v_gqa, 5, 2, 8, scale).is_err());
    }

    #[test]
    fn streaming_lm_cross_entropy_matches_dense_and_gradients() {
        let t = 6;
        let h = 12;
        let v = 23; // Prime vocab forces partial tail tiles for every chunk size < v.
        let hidden = Tensor::randn_seeded(vec![t, h], 17, 0.8).unwrap();
        let lm_head_w = Tensor::randn_seeded(vec![v, h], 19, 0.6).unwrap();
        let targets = vec![5_i64, -100, 0, 22, -100, 11];

        let logits = matmul_rhs_t(&hidden, &lm_head_w).unwrap();
        let (ref_loss, ref_d_logits_vec) =
            causal_lm_cross_entropy(&logits.data, &targets, v, -100).unwrap();
        let ref_d_logits = Tensor::from_vec(ref_d_logits_vec, vec![t, v]).unwrap();
        let ref_d_hidden = matmul(&ref_d_logits, &lm_head_w).unwrap();
        let ref_d_logits_t = ref_d_logits.transpose_2d().unwrap();
        let ref_d_w = matmul(&ref_d_logits_t, &hidden).unwrap();

        for chunk_vocab in [1, 4, 7, 23, 64] {
            let (loss, d_hidden, d_w) =
                streaming_lm_cross_entropy(&hidden, &lm_head_w, &targets, -100, chunk_vocab)
                    .unwrap();
            assert_close(loss, ref_loss, 1e-5, &format!("loss_cv{chunk_vocab}"));
            assert_eq!(d_hidden.len(), t * h);
            assert_eq!(d_w.len(), v * h);

            for (idx, (&a, &b)) in d_hidden.iter().zip(ref_d_hidden.data.iter()).enumerate() {
                assert_close(a, b, 1e-5, &format!("dh_cv{chunk_vocab}[{idx}]"));
            }
            for (idx, (&a, &b)) in d_w.iter().zip(ref_d_w.data.iter()).enumerate() {
                assert_close(a, b, 1e-5, &format!("dw_cv{chunk_vocab}[{idx}]"));
            }
            // Ignored rows must have strictly zero hidden gradient.
            assert!(d_hidden[h..2 * h].iter().all(|&x| x == 0.0));
            assert!(d_hidden[4 * h..5 * h].iter().all(|&x| x == 0.0));
        }

        // All-ignored sequence returns zero loss and zero gradients.
        let (zero_loss, zero_dh, zero_dw) =
            streaming_lm_cross_entropy(&hidden, &lm_head_w, &[-100; 6], -100, 5).unwrap();
        assert_eq!(zero_loss, 0.0);
        assert!(zero_dh.iter().all(|&x| x == 0.0));
        assert!(zero_dw.iter().all(|&x| x == 0.0));

        // Invalid chunk size and out-of-range target rejected.
        assert!(streaming_lm_cross_entropy(&hidden, &lm_head_w, &targets, -100, 0).is_err());
        let mut bad_targets = targets;
        bad_targets[0] = v as i64;
        assert!(streaming_lm_cross_entropy(&hidden, &lm_head_w, &bad_targets, -100, 5).is_err());
    }

    #[test]
    fn offload_store_register_evict_reload_tamper_and_cleanup() {
        let mut store = OffloadStore::new_temp("lt-offload-test").unwrap();
        let dir = store.dir().to_path_buf();

        let weights: Vec<f32> = (0..(IO_CHUNK_FLOATS + 37))
            .map(|i| ((i as f32) * 0.001_f32).sin())
            .collect();
        let expected_bytes = (weights.len() * 4) as u64;

        store.register("layer.0/weight", &weights).unwrap();
        store.register("empty", &[]).unwrap();
        assert_eq!(store.len(), 2);
        assert_eq!(store.bytes_written(), expected_bytes);
        assert_eq!(store.loads(), 0);
        assert_eq!(store.evictions(), 0);

        // Duplicate and empty names rejected.
        assert!(store.register("layer.0/weight", &weights).is_err());
        assert!(store.register("", &weights).is_err());

        // Eviction is tracked once per resident lease.
        store.evict("layer.0/weight").unwrap();
        store.evict("layer.0/weight").unwrap();
        assert_eq!(store.evictions(), 1);
        assert!(store.evict("missing").is_err());

        // Reload verifies SHA-256 and reproduces exact f32 bits.
        let reloaded = store.load("layer.0/weight").unwrap();
        assert_eq!(reloaded.len(), weights.len());
        for (&a, &b) in reloaded.iter().zip(weights.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        assert_eq!(store.load("empty").unwrap(), Vec::<f32>::new());
        assert_eq!(store.loads(), 2);
        assert_eq!(store.bytes_read(), expected_bytes);

        // Tampering a single bit on disk must fail SHA-256 verification.
        let shard = store.shard_path("layer.0/weight").unwrap().to_path_buf();
        let mut raw = fs::read(&shard).unwrap();
        raw[17] ^= 0x01;
        fs::write(&shard, &raw).unwrap();
        let loads_before = store.loads();
        assert!(store.load("layer.0/weight").is_err());
        assert_eq!(store.loads(), loads_before);

        // Truncated shard must fail size check.
        raw.pop();
        fs::write(&shard, &raw).unwrap();
        assert!(store.load("layer.0/weight").is_err());

        // Symlink rejection when the OS allows creating symlinks.
        let link_path = dir.join("symlink-dir");
        #[cfg(unix)]
        let symlink_res = std::os::unix::fs::symlink(&dir, &link_path);
        #[cfg(windows)]
        let symlink_res = std::os::windows::fs::symlink_dir(&dir, &link_path);
        if symlink_res.is_ok() {
            assert!(OffloadStore::new(&link_path).is_err());
            #[cfg(unix)]
            let _ = fs::remove_file(&link_path);
            #[cfg(windows)]
            let _ = fs::remove_dir(&link_path);
        }

        // Cleanup removes tracked shards and owned temp directory.
        store.cleanup().unwrap();
        assert!(store.is_empty());
        assert!(!dir.exists());
    }

    #[test]
    fn offload_store_preserves_caller_owned_directory_and_unrelated_files() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir =
            std::env::temp_dir().join(format!("lt-offload-shared-{}-{nanos}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let sentinel = dir.join("keep.txt");
        fs::write(&sentinel, b"sentinel").unwrap();

        let mut store = OffloadStore::new(&dir).unwrap();
        store.register("w", &[1.0, -2.5, 3.25]).unwrap();
        let shard = store.shard_path("w").unwrap().to_path_buf();
        assert!(shard.exists());

        store.cleanup().unwrap();
        assert!(!shard.exists());
        assert!(dir.exists());
        assert_eq!(fs::read(&sentinel).unwrap(), b"sentinel");

        let _ = fs::remove_file(&sentinel);
        let _ = fs::remove_dir(&dir);
    }
}
