// SPDX-License-Identifier: Apache-2.0
//! Pure-Rust `Q8_0` block quantization, fused quantized matmul, and `LTQ8` serialization
//! (`#![forbid(unsafe_code)]`).
//!
//! Block format matches ggml / llama.cpp `block_q8_0` (34 bytes per 32 elements):
//! a 2-byte little-endian IEEE-754 `f16` scale `d = amax / -128.0` followed by
//! 32 signed 8-bit quants `qs` in `[-128, 127]`.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use crate::tensor::{checked_numel, f16_to_f32, f32_to_f16};

/// Number of scalar elements encoded per `Q8_0` block.
pub const QK8_0: usize = 32;

/// Serialized byte width of one `Q8_0` block (`f16` scale + 32 `i8` quants).
pub const BLOCK_BYTES: usize = 34;

/// Four-byte magic prefix for serialized `LTQ8` tensors.
const LTQ8_MAGIC: [u8; 4] = *b"LTQ8";

/// Current `LTQ8` binary format version.
const LTQ8_VERSION: u32 = 1;

/// Upper bound on tensor rank accepted during `LTQ8` deserialization.
const MAX_RANK: usize = 16;

/// Single `Q8_0` quantization block covering [`QK8_0`] contiguous values.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Q8Block {
    /// IEEE-754 binary16 scale factor bits (`amax / -128.0`), stored little-endian on disk.
    pub d: u16,
    /// Quantized signed 8-bit values such that `x[j] ≈ f16_to_f32(d) * qs[j]`.
    pub qs: [i8; QK8_0],
}

impl Q8Block {
    /// Decode the block's IEEE-754 `f16` scale factor to `f32`.
    #[inline]
    pub fn scale(self) -> f32 {
        f16_to_f32(self.d)
    }
}

/// Row-major tensor stored as contiguous `Q8_0` quantization blocks.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Q8Tensor {
    /// Logical tensor dimensions; total element count must be a multiple of [`QK8_0`].
    pub shape: Vec<usize>,
    /// Contiguous row-major blocks (`checked_numel(&shape) / QK8_0` entries).
    pub blocks: Vec<Q8Block>,
}

/// Quantize a row-major `f32` buffer into `Q8_0` blocks.
///
/// Requires `checked_numel(&shape) == data.len()`, `data.len() % QK8_0 == 0`,
/// and finite input values whose per-block `f16` scale does not overflow.
/// All-zero blocks (and blocks whose scale underflows `f16` to zero) encode as
/// `Q8Block { d: 0, qs: [0; QK8_0] }` with no division by zero or `NaN`.
pub fn quantize_q8_0(data: &[f32], shape: Vec<usize>) -> Result<Q8Tensor, String> {
    let numel = checked_numel(&shape)?;
    if data.len() != numel {
        return Err(format!(
            "quantize_q8_0: data length {} does not match shape {:?} (expected {})",
            data.len(),
            shape,
            numel
        ));
    }
    if numel % QK8_0 != 0 {
        return Err(format!(
            "quantize_q8_0: element count {} must be a multiple of QK8_0 ({})",
            numel, QK8_0
        ));
    }

    let nblocks = numel / QK8_0;
    let mut blocks = Vec::with_capacity(nblocks);

    for chunk in data.chunks_exact(QK8_0) {
        let mut amax = 0.0_f32;
        for &v in chunk {
            if !v.is_finite() {
                return Err("quantize_q8_0: input contains non-finite value".to_string());
            }
            let a = v.abs();
            if a > amax {
                amax = a;
            }
        }

        if amax == 0.0 {
            blocks.push(Q8Block {
                d: 0,
                qs: [0; QK8_0],
            });
            continue;
        }

        let d = amax / -128.0_f32;
        let d_bits = f32_to_f16(d);
        let d_q = f16_to_f32(d_bits);
        if !d_q.is_finite() {
            return Err("quantize_q8_0: block scale overflows f16".to_string());
        }
        if d_q == 0.0 {
            blocks.push(Q8Block {
                d: 0,
                qs: [0; QK8_0],
            });
            continue;
        }

        let inv_d = 1.0_f32 / d_q;
        let mut qs = [0_i8; QK8_0];
        for (dst, &v) in qs.iter_mut().zip(chunk.iter()) {
            let q = (v * inv_d).round().clamp(-128.0, 127.0);
            *dst = q as i8;
        }
        blocks.push(Q8Block { d: d_bits, qs });
    }

    Ok(Q8Tensor { shape, blocks })
}

/// Dequantize a [`Q8Tensor`] back into a contiguous row-major `f32` buffer.
pub fn dequantize_q8_0(q: &Q8Tensor) -> Vec<f32> {
    let mut out = Vec::with_capacity(q.blocks.len().saturating_mul(QK8_0));
    for block in &q.blocks {
        let d = f16_to_f32(block.d);
        for &qv in &block.qs {
            out.push(f32::from(qv) * d);
        }
    }
    out
}

/// Compute `[M, K] x [N, K]^T -> [M, N]` directly from `Q8_0` quantized weights.
///
/// Dequantizes each weight block on the fly inside the inner dot product so the
/// full FP32 weight matrix is never materialized. Accumulates in `f64` and
/// rejects non-finite weight scales.
pub fn matmul_q8_0_rhs_t(
    x: &[f32],
    m: usize,
    k: usize,
    w_q8: &Q8Tensor,
) -> Result<Vec<f32>, String> {
    if w_q8.shape.len() != 2 {
        return Err(format!(
            "matmul_q8_0_rhs_t: w_q8 must be 2D, got shape {:?}",
            w_q8.shape
        ));
    }
    let n = w_q8.shape[0];
    let wk = w_q8.shape[1];
    if wk != k {
        return Err(format!(
            "matmul_q8_0_rhs_t: inner dimension mismatch (x k={}, w_q8 cols={})",
            k, wk
        ));
    }
    if k % QK8_0 != 0 {
        return Err(format!(
            "matmul_q8_0_rhs_t: k ({}) must be a multiple of QK8_0 ({})",
            k, QK8_0
        ));
    }

    let x_len = m
        .checked_mul(k)
        .ok_or_else(|| "matmul_q8_0_rhs_t: x size overflows usize".to_string())?;
    if x.len() != x_len {
        return Err(format!(
            "matmul_q8_0_rhs_t: x length {} does not match [{}, {}] (expected {})",
            x.len(),
            m,
            k,
            x_len
        ));
    }

    let kb = k / QK8_0;
    let expected_blocks = n
        .checked_mul(kb)
        .ok_or_else(|| "matmul_q8_0_rhs_t: block count overflows usize".to_string())?;
    if w_q8.blocks.len() != expected_blocks {
        return Err(format!(
            "matmul_q8_0_rhs_t: w_q8 has {} blocks, expected {} for shape {:?}",
            w_q8.blocks.len(),
            expected_blocks,
            w_q8.shape
        ));
    }

    for block in &w_q8.blocks {
        if !f16_to_f32(block.d).is_finite() {
            return Err("matmul_q8_0_rhs_t: w_q8 contains non-finite block scale".to_string());
        }
    }

    let out_len = m
        .checked_mul(n)
        .ok_or_else(|| "matmul_q8_0_rhs_t: output size overflows usize".to_string())?;
    if m == 0 || n == 0 {
        return Ok(Vec::new());
    }

    let mut out = vec![0.0_f32; out_len];
    if k == 0 {
        return Ok(out);
    }

    for i in 0..m {
        let x_row = &x[i * k..(i + 1) * k];
        let out_row = &mut out[i * n..(i + 1) * n];
        for (j, dst) in out_row.iter_mut().enumerate() {
            let w_row = &w_q8.blocks[j * kb..(j + 1) * kb];
            let mut acc = 0.0_f64;
            for (block, x_blk) in w_row.iter().zip(x_row.chunks_exact(QK8_0)) {
                let d = f64::from(f16_to_f32(block.d));
                let mut blk_dot = 0.0_f64;
                for (&xv, &qv) in x_blk.iter().zip(block.qs.iter()) {
                    blk_dot += f64::from(xv) * f64::from(qv);
                }
                acc += blk_dot * d;
            }
            *dst = acc as f32;
        }
    }

    Ok(out)
}

/// Serialize a [`Q8Tensor`] into the little-endian `LTQ8` binary format.
///
/// Layout:
/// - `magic`: `b"LTQ8"` (4 bytes)
/// - `version`: `u32` LE (`1`)
/// - `rank`: `u32` LE (`shape.len()`)
/// - `shape`: `rank` x `u64` LE
/// - `nblocks`: `u64` LE (`blocks.len()`)
/// - `blocks`: `nblocks` x 34 bytes (`d: u16` LE + `qs: [i8; 32]`)
pub fn serialize_q8_file(q: &Q8Tensor) -> Vec<u8> {
    let rank = u32::try_from(q.shape.len()).expect("Q8Tensor rank fits in u32");
    let nblocks = q.blocks.len() as u64;
    let header_len = 4usize
        .saturating_add(4)
        .saturating_add(4)
        .saturating_add(q.shape.len().saturating_mul(8))
        .saturating_add(8);
    let total_len = header_len.saturating_add(q.blocks.len().saturating_mul(BLOCK_BYTES));

    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(&LTQ8_MAGIC);
    out.extend_from_slice(&LTQ8_VERSION.to_le_bytes());
    out.extend_from_slice(&rank.to_le_bytes());
    for &dim in &q.shape {
        out.extend_from_slice(&(dim as u64).to_le_bytes());
    }
    out.extend_from_slice(&nblocks.to_le_bytes());
    for block in &q.blocks {
        out.extend_from_slice(&block.d.to_le_bytes());
        for &qv in &block.qs {
            out.push(qv as u8);
        }
    }
    out
}

struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn take(&mut self, len: usize, field: &str) -> Result<&'a [u8], String> {
        let end = self
            .pos
            .checked_add(len)
            .ok_or_else(|| format!("LTQ8 offset overflow reading {field}"))?;
        let slice = self
            .bytes
            .get(self.pos..end)
            .ok_or_else(|| format!("LTQ8 truncated while reading {field}"))?;
        self.pos = end;
        Ok(slice)
    }

    fn read_u16_le(&mut self, field: &str) -> Result<u16, String> {
        let s = self.take(2, field)?;
        Ok(u16::from_le_bytes([s[0], s[1]]))
    }

    fn read_u32_le(&mut self, field: &str) -> Result<u32, String> {
        let s = self.take(4, field)?;
        Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }

    fn read_u64_le(&mut self, field: &str) -> Result<u64, String> {
        let s = self.take(8, field)?;
        Ok(u64::from_le_bytes([
            s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
        ]))
    }

    fn remaining(&self) -> usize {
        self.bytes.len() - self.pos
    }
}

/// Deserialize and validate a [`Q8Tensor`] from `LTQ8` bytes.
///
/// Enforces magic/version checks, rank bounds, checked shape multiplication,
/// exact `shape` vs `nblocks` consistency, exact payload length (rejecting both
/// truncation and trailing bytes before allocating blocks), and finite `f16`
/// block scales.
pub fn deserialize_q8_file(bytes: &[u8]) -> Result<Q8Tensor, String> {
    let mut reader = Reader::new(bytes);
    let magic = reader.take(4, "magic")?;
    if magic != LTQ8_MAGIC {
        return Err("LTQ8 invalid magic prefix".to_string());
    }

    let version = reader.read_u32_le("version")?;
    if version != LTQ8_VERSION {
        return Err(format!("LTQ8 unsupported version {version}"));
    }

    let rank = reader.read_u32_le("rank")? as usize;
    if rank > MAX_RANK {
        return Err(format!("LTQ8 rank {rank} exceeds limit {MAX_RANK}"));
    }

    let mut shape = Vec::with_capacity(rank);
    for _ in 0..rank {
        let dim_u64 = reader.read_u64_le("shape dim")?;
        let dim = usize::try_from(dim_u64)
            .map_err(|_| format!("LTQ8 dimension {dim_u64} overflows usize"))?;
        shape.push(dim);
    }

    let numel = checked_numel(&shape)?;
    if numel % QK8_0 != 0 {
        return Err(format!(
            "LTQ8 element count {numel} is not a multiple of QK8_0 ({QK8_0})"
        ));
    }
    let expected_blocks = numel / QK8_0;

    let nblocks_u64 = reader.read_u64_le("nblocks")?;
    let nblocks = usize::try_from(nblocks_u64)
        .map_err(|_| format!("LTQ8 block count {nblocks_u64} overflows usize"))?;
    if nblocks != expected_blocks {
        return Err(format!(
            "LTQ8 block count {nblocks} does not match shape {:?} (expected {expected_blocks})",
            shape
        ));
    }

    let payload_bytes = nblocks
        .checked_mul(BLOCK_BYTES)
        .ok_or_else(|| "LTQ8 payload byte length overflows usize".to_string())?;
    let remaining = reader.remaining();
    if remaining < payload_bytes {
        return Err(format!(
            "LTQ8 truncated payload: expected {payload_bytes} bytes, got {remaining}"
        ));
    }
    if remaining > payload_bytes {
        return Err(format!(
            "LTQ8 unexpected trailing bytes: expected {payload_bytes} bytes, got {remaining}"
        ));
    }

    let mut blocks = Vec::with_capacity(nblocks);
    for _ in 0..nblocks {
        let d = reader.read_u16_le("block scale")?;
        if !f16_to_f32(d).is_finite() {
            return Err(format!(
                "LTQ8 block contains non-finite f16 scale 0x{d:04x}"
            ));
        }
        let raw_qs = reader.take(QK8_0, "block quants")?;
        let mut qs = [0_i8; QK8_0];
        for (dst, &b) in qs.iter_mut().zip(raw_qs.iter()) {
            *dst = b as i8;
        }
        blocks.push(Q8Block { d, qs });
    }

    Ok(Q8Tensor { shape, blocks })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::{matmul_rhs_t, Tensor};

    #[test]
    fn roundtrip_error_bound_and_block_layout() {
        let t = Tensor::randn_seeded(vec![4, 64], 123, 0.75).unwrap();
        let q = quantize_q8_0(&t.data, t.shape.clone()).unwrap();
        assert_eq!(q.shape, vec![4, 64]);
        assert_eq!(q.blocks.len(), 8);

        let dq = dequantize_q8_0(&q);
        assert_eq!(dq.len(), t.data.len());

        let mut sq_err = 0.0_f64;
        for (blk_idx, (src_blk, dq_blk)) in t
            .data
            .chunks_exact(QK8_0)
            .zip(dq.chunks_exact(QK8_0))
            .enumerate()
        {
            let amax = src_blk.iter().fold(0.0_f32, |acc, &v| acc.max(v.abs()));
            let expected_d = f32_to_f16(amax / -128.0_f32);
            assert_eq!(q.blocks[blk_idx].d, expected_d);
            // Q8_0 step is amax / 128; max error is half a step plus f16 scale rounding.
            let tol = amax / 128.0_f32 + 2e-3_f32 * amax;
            for (&orig, &rec) in src_blk.iter().zip(dq_blk.iter()) {
                let err = (orig - rec).abs();
                assert!(
                    err <= tol,
                    "block {blk_idx}: orig={orig}, rec={rec}, err={err} > tol={tol}"
                );
                sq_err += f64::from(err) * f64::from(err);
            }
        }
        let rmse = (sq_err / (t.data.len() as f64)).sqrt();
        assert!(rmse < 0.015, "unexpectedly large Q8_0 RMSE: {rmse}");
    }

    #[test]
    fn all_zero_neg_zero_and_underflow_blocks_are_safe() {
        let mut data = vec![0.0_f32; QK8_0 * 3];
        for v in data.iter_mut().take(QK8_0) {
            *v = -0.0_f32;
        }
        // Smaller than the smallest f16 subnormal (2^-24) divided by -128.
        data[QK8_0] = 1.0e-30_f32;
        data[QK8_0 * 2 + 5] = 2.0_f32;

        let q = quantize_q8_0(&data, vec![3, QK8_0]).unwrap();
        assert_eq!(
            q.blocks[0],
            Q8Block {
                d: 0,
                qs: [0; QK8_0]
            }
        );
        assert_eq!(
            q.blocks[1],
            Q8Block {
                d: 0,
                qs: [0; QK8_0]
            }
        );
        assert_ne!(q.blocks[2].d, 0);

        let dq = dequantize_q8_0(&q);
        assert!(dq.iter().all(|v| v.is_finite()));
        assert!(dq[..QK8_0 * 2].iter().all(|&v| v == 0.0));
        assert!((dq[QK8_0 * 2 + 5] - 2.0).abs() < 0.02);
    }

    #[test]
    fn quantize_rejects_bad_shape_non_multiple_and_non_finite() {
        assert!(quantize_q8_0(&[0.0; 31], vec![31]).is_err());
        assert!(quantize_q8_0(&[0.0; 32], vec![64]).is_err());
        assert!(quantize_q8_0(&[0.0; 32], vec![]).is_err());

        let mut bad = vec![0.0; QK8_0];
        bad[3] = f32::NAN;
        assert!(quantize_q8_0(&bad, vec![1, QK8_0]).is_err());

        bad[3] = f32::INFINITY;
        assert!(quantize_q8_0(&bad, vec![1, QK8_0]).is_err());

        // Overflowing f16 scale (65504 * 128 ≈ 8.38e6).
        bad[3] = 1.0e12_f32;
        assert!(quantize_q8_0(&bad, vec![1, QK8_0]).is_err());
    }

    #[test]
    fn matmul_q8_0_rhs_t_matches_fp32_reference() {
        let m = 5;
        let k = 64;
        let n = 7;
        let x = Tensor::randn_seeded(vec![m, k], 11, 0.5).unwrap();
        let w = Tensor::randn_seeded(vec![n, k], 29, 0.5).unwrap();
        let w_q8 = quantize_q8_0(&w.data, w.shape.clone()).unwrap();
        let w_dq = Tensor::from_vec(dequantize_q8_0(&w_q8), w.shape.clone()).unwrap();

        let y_q8 = matmul_q8_0_rhs_t(&x.data, m, k, &w_q8).unwrap();
        let y_dq_ref = matmul_rhs_t(&x, &w_dq).unwrap();
        let y_fp32_ref = matmul_rhs_t(&x, &w).unwrap();

        assert_eq!(y_q8.len(), m * n);
        for (&a, &b) in y_q8.iter().zip(y_dq_ref.data.iter()) {
            assert!(
                (a - b).abs() <= 1e-5,
                "fused vs dequantized mismatch: {a} vs {b}"
            );
        }
        for (&a, &b) in y_q8.iter().zip(y_fp32_ref.data.iter()) {
            assert!(
                (a - b).abs() <= 0.05,
                "quantized vs fp32 mismatch: {a} vs {b}"
            );
        }

        // Dimension and scale validation.
        assert!(matmul_q8_0_rhs_t(&x.data, m, k + 32, &w_q8).is_err());
        assert!(matmul_q8_0_rhs_t(&[0.0; 5], 1, 5, &w_q8).is_err());
        assert!(matmul_q8_0_rhs_t(&x.data[..k], 2, k, &w_q8).is_err());

        let mut bad_q = w_q8.clone();
        bad_q.blocks[0].d = 0x7C00; // +inf
        assert!(matmul_q8_0_rhs_t(&x.data, m, k, &bad_q).is_err());
    }

    #[test]
    fn ltq8_serialization_roundtrip_and_corruption_rejection() {
        let t = Tensor::randn_seeded(vec![3, 64], 77, 1.2).unwrap();
        let q = quantize_q8_0(&t.data, t.shape.clone()).unwrap();
        let bytes = serialize_q8_file(&q);
        // Header: 4 (magic) + 4 (version) + 4 (rank) + 2*8 (shape) + 8 (nblocks) = 36 bytes.
        assert_eq!(bytes.len(), 36 + 6 * BLOCK_BYTES);
        assert_eq!(&bytes[..4], b"LTQ8");

        let decoded = deserialize_q8_file(&bytes).unwrap();
        assert_eq!(decoded, q);

        // Zero-element valid shape roundtrips cleanly.
        let empty = Q8Tensor {
            shape: vec![0, QK8_0],
            blocks: Vec::new(),
        };
        assert_eq!(
            deserialize_q8_file(&serialize_q8_file(&empty)).unwrap(),
            empty
        );

        // Bad magic.
        let mut bad_magic = bytes.clone();
        bad_magic[0] = b'X';
        assert!(deserialize_q8_file(&bad_magic).is_err());

        // Unsupported version.
        let mut bad_ver = bytes.clone();
        bad_ver[4..8].copy_from_slice(&2u32.to_le_bytes());
        assert!(deserialize_q8_file(&bad_ver).is_err());

        // Truncation at header, shape, and payload boundaries.
        for cut in [0, 3, 7, 11, 20, 35, 36, bytes.len() - 1] {
            assert!(
                deserialize_q8_file(&bytes[..cut]).is_err(),
                "expected truncation error for cut={cut}"
            );
        }

        // Trailing byte.
        let mut trailing = bytes.clone();
        trailing.push(0xAA);
        assert!(deserialize_q8_file(&trailing).is_err());

        // Mismatched block count vs shape.
        let mut bad_nb = bytes.clone();
        bad_nb[28..36].copy_from_slice(&5u64.to_le_bytes());
        assert!(deserialize_q8_file(&bad_nb).is_err());

        // Non-finite f16 scales (+inf, -inf, NaN).
        for bad_bits in [0x7C00_u16, 0xFC00_u16, 0x7E00_u16] {
            let mut bad_scale = bytes.clone();
            bad_scale[36..38].copy_from_slice(&bad_bits.to_le_bytes());
            assert!(
                deserialize_q8_file(&bad_scale).is_err(),
                "expected non-finite scale error for 0x{bad_bits:04x}"
            );
        }

        // Huge claimed shape rejected without attempting allocation.
        let mut huge = Vec::new();
        huge.extend_from_slice(b"LTQ8");
        huge.extend_from_slice(&1u32.to_le_bytes());
        huge.extend_from_slice(&2u32.to_le_bytes());
        huge.extend_from_slice(&(1u64 << 30).to_le_bytes());
        huge.extend_from_slice(&(QK8_0 as u64).to_le_bytes());
        huge.extend_from_slice(&(1u64 << 30).to_le_bytes());
        assert!(deserialize_q8_file(&huge).is_err());
    }
}
