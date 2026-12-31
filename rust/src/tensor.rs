// SPDX-License-Identifier: Apache-2.0
//! Pure-Rust IEEE-754 half-precision conversions, checked dense `f32` tensors, and CPU kernels.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use std::f64::consts::{PI, TAU};

/// `sqrt(2 / pi)` used in the tanh approximation of GELU.
const SQRT_2_OVER_PI: f64 = 0.797_884_560_802_865_4;

/// Cubic coefficient used in the tanh approximation of GELU.
const GELU_TANH_COEFF: f64 = 0.044_715;

/// Convert an IEEE-754 binary16 bit pattern (`f16`) to `f32`.
///
/// Exact for normals, all subnormals, `+0.0`, `-0.0`, `+inf`, `-inf`, and NaNs.
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = (bits >> 10) & 0x1F;
    let frac = (bits & 0x03FF) as u32;

    let out_bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let mut m = frac;
            let mut e: i32 = 1;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            let f32_exp = (e + (127 - 15)) as u32;
            sign | (f32_exp << 23) | (m << 13)
        }
    } else if exp == 0x1F {
        if frac == 0 {
            sign | 0x7F80_0000
        } else {
            sign | 0x7F80_0000 | (frac << 13)
        }
    } else {
        let f32_exp = (exp as u32) + (127 - 15);
        sign | (f32_exp << 23) | (frac << 13)
    };

    f32::from_bits(out_bits)
}

/// Convert an `f32` value to an IEEE-754 binary16 bit pattern (`f16`) using round-to-nearest-even.
///
/// Handles subnormals, underflow to signed zero, overflow to signed infinity, `-0.0`, and NaNs
/// (preserving sign and setting the quiet bit so NaN never collapses to infinity).
pub fn f32_to_f16(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x007F_FFFF;

    if exp == 0xFF {
        if frac == 0 {
            return sign | 0x7C00;
        }
        let payload = ((frac >> 13) as u16) | 0x0200;
        return sign | 0x7C00 | payload;
    }

    let h_exp = (exp - 127) + 15;
    if h_exp >= 31 {
        return sign | 0x7C00;
    }

    if h_exp <= 0 {
        if h_exp < -10 {
            return sign;
        }
        let mant = frac | 0x0080_0000;
        let shift = (14 - h_exp) as u32;
        let mut shifted = mant >> shift;
        let rem = mant & ((1u32 << shift) - 1);
        let half = 1u32 << (shift - 1);
        if rem > half || (rem == half && (shifted & 1) != 0) {
            shifted += 1;
        }
        return sign | (shifted as u16);
    }

    let mut mant = frac >> 13;
    let rem = frac & 0x1FFF;
    let mut he = h_exp as u32;
    if rem > 0x1000 || (rem == 0x1000 && (mant & 1) != 0) {
        mant += 1;
        if mant == 0x0400 {
            mant = 0;
            he += 1;
            if he >= 31 {
                return sign | 0x7C00;
            }
        }
    }

    sign | ((he as u16) << 10) | (mant as u16)
}

/// Convert a Brain Float 16 (`bf16`) bit pattern to `f32`.
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Convert an `f32` value to `bf16` using round-to-nearest-even.
///
/// Preserves signed zeros, infinities, and NaNs (setting the quiet bit so NaN stays NaN).
pub fn f32_to_bf16(value: f32) -> u16 {
    let bits = value.to_bits();
    if (bits & 0x7F80_0000) == 0x7F80_0000 && (bits & 0x007F_FFFF) != 0 {
        return ((bits >> 16) | 0x0040) as u16;
    }
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7FFF + lsb);
    (rounded >> 16) as u16
}

/// Compute the product of `shape` dimensions with checked arithmetic.
///
/// An empty shape represents a scalar and has `1` element.
pub fn checked_numel(shape: &[usize]) -> Result<usize, String> {
    let mut total: usize = 1;
    for &dim in shape {
        total = total
            .checked_mul(dim)
            .ok_or_else(|| format!("tensor shape {:?} overflows usize", shape))?;
    }
    Ok(total)
}

/// Compute the tanh-approximate GELU activation for a single `f32` element in `f64`.
#[inline]
pub(crate) fn gelu_tanh_scalar(x: f32) -> f32 {
    let xd = x as f64;
    let inner = SQRT_2_OVER_PI * (xd + GELU_TANH_COEFF * xd * xd * xd);
    (0.5 * xd * (1.0 + inner.tanh())) as f32
}

/// Compute a numerically stable sigmoid in `f64`.
#[inline]
pub(crate) fn sigmoid_f64(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// Compute the SiLU (`x * sigmoid(x)`) activation for a single `f32` element in `f64`.
#[inline]
pub(crate) fn silu_scalar(x: f32) -> f32 {
    let xd = x as f64;
    (xd * sigmoid_f64(xd)) as f32
}

/// Dense row-major `f32` tensor with checked shape invariants.
#[derive(Clone, Debug, PartialEq)]
pub struct Tensor {
    /// Contiguous row-major element buffer.
    pub data: Vec<f32>,
    /// Dimension extents. An empty vector represents a scalar (1 element).
    pub shape: Vec<usize>,
}

impl Tensor {
    /// Compute the element count from `self.shape` using checked multiplication.
    pub fn numel(&self) -> Result<usize, String> {
        checked_numel(&self.shape)
    }

    /// Return the tensor rank (`shape.len()`).
    pub fn rank(&self) -> usize {
        self.shape.len()
    }

    /// Validate that `self.data.len()` matches the checked product of `self.shape`.
    pub fn validate(&self) -> Result<usize, String> {
        let n = self.numel()?;
        if self.data.len() != n {
            return Err(format!(
                "tensor data length {} does not match shape {:?} (expected {})",
                self.data.len(),
                self.shape,
                n
            ));
        }
        Ok(n)
    }

    /// Allocate a zero-filled tensor with the given shape.
    pub fn zeros(shape: Vec<usize>) -> Result<Self, String> {
        let n = checked_numel(&shape)?;
        Ok(Self {
            data: vec![0.0; n],
            shape,
        })
    }

    /// Construct a tensor from an existing buffer, validating its length against `shape`.
    pub fn from_vec(data: Vec<f32>, shape: Vec<usize>) -> Result<Self, String> {
        let n = checked_numel(&shape)?;
        if data.len() != n {
            return Err(format!(
                "from_vec: data length {} does not match shape {:?} (expected {})",
                data.len(),
                shape,
                n
            ));
        }
        Ok(Self { data, shape })
    }

    /// Generate a deterministic Gaussian tensor using xorshift64 and the Box-Muller transform.
    pub fn randn_seeded(shape: Vec<usize>, seed: u64, std: f32) -> Result<Self, String> {
        if !std.is_finite() || std < 0.0 {
            return Err(format!("randn_seeded: invalid std {}", std));
        }
        let n = checked_numel(&shape)?;
        let mut state = if seed == 0 {
            0x9E37_79B9_7F4A_7C15_u64
        } else {
            seed
        };
        let mut next_u01 = || -> f64 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            // Use the top 53 bits to produce a uniform sample in [0, 1).
            ((state >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
        };

        let mut data = Vec::with_capacity(n);
        let std_d = std as f64;
        let mut i = 0;
        while i < n {
            let u1 = next_u01().max(1e-12);
            let u2 = next_u01();
            let radius = (-2.0 * u1.ln()).sqrt();
            let theta = 2.0 * PI * u2;
            data.push((radius * theta.cos() * std_d) as f32);
            i += 1;
            if i < n {
                data.push((radius * theta.sin() * std_d) as f32);
                i += 1;
            }
        }
        Ok(Self { data, shape })
    }

    /// Transpose a 2D tensor `[M, N]` into `[N, M]`.
    pub fn transpose_2d(&self) -> Result<Self, String> {
        self.validate()?;
        if self.shape.len() != 2 {
            return Err(format!(
                "transpose_2d expects a 2D tensor, got shape {:?}",
                self.shape
            ));
        }
        let m = self.shape[0];
        let n = self.shape[1];
        let mut out = vec![0.0; self.data.len()];
        for i in 0..m {
            let src_row = i * n;
            for j in 0..n {
                out[j * m + i] = self.data[src_row + j];
            }
        }
        Ok(Self {
            data: out,
            shape: vec![n, m],
        })
    }

    /// Return a reshaped copy of this tensor after checking element count compatibility.
    pub fn reshape(&self, new_shape: Vec<usize>) -> Result<Self, String> {
        let n = self.validate()?;
        let new_n = checked_numel(&new_shape)?;
        if n != new_n {
            return Err(format!(
                "cannot reshape {:?} ({} elements) to {:?} ({} elements)",
                self.shape, n, new_shape, new_n
            ));
        }
        Ok(Self {
            data: self.data.clone(),
            shape: new_shape,
        })
    }

    /// Slice `[start..start+len]` along the last dimension `[..., D]` -> `[..., len]`.
    pub fn slice_last_dim(&self, start: usize, len: usize) -> Result<Self, String> {
        self.validate()?;
        if self.shape.is_empty() {
            return Err("slice_last_dim requires rank >= 1".to_string());
        }
        let last = *self.shape.last().unwrap_or(&0);
        let end = start
            .checked_add(len)
            .ok_or_else(|| "slice_last_dim range overflows usize".to_string())?;
        if end > last {
            return Err(format!(
                "slice_last_dim range {}..{} out of bounds for last dim {}",
                start, end, last
            ));
        }
        let mut out_shape = self.shape.clone();
        if let Some(d) = out_shape.last_mut() {
            *d = len;
        }
        let out_n = checked_numel(&out_shape)?;
        let rows = self.data.len().checked_div(last).unwrap_or(0);
        let mut out = Vec::with_capacity(out_n);
        for r in 0..rows {
            let base = r * last;
            out.extend_from_slice(&self.data[base + start..base + end]);
        }
        Ok(Self {
            data: out,
            shape: out_shape,
        })
    }

    /// Slice `[start..start+len]` along the leading dimension `[M, ...]` -> `[len, ...]`.
    pub fn slice_rows(&self, start: usize, len: usize) -> Result<Self, String> {
        self.validate()?;
        if self.shape.is_empty() {
            return Err("slice_rows requires rank >= 1".to_string());
        }
        let rows = self.shape[0];
        let end = start
            .checked_add(len)
            .ok_or_else(|| "slice_rows range overflows usize".to_string())?;
        if end > rows {
            return Err(format!(
                "slice_rows range {}..{} out of bounds for leading dim {}",
                start, end, rows
            ));
        }
        let row_stride = checked_numel(&self.shape[1..])?;
        let data_start = start
            .checked_mul(row_stride)
            .ok_or_else(|| "slice_rows offset overflows usize".to_string())?;
        let data_end = end
            .checked_mul(row_stride)
            .ok_or_else(|| "slice_rows end offset overflows usize".to_string())?;
        let mut out_shape = self.shape.clone();
        out_shape[0] = len;
        Ok(Self {
            data: self.data[data_start..data_end].to_vec(),
            shape: out_shape,
        })
    }
}

fn ensure_same_shape(op_name: &str, a: &Tensor, b: &Tensor) -> Result<(), String> {
    a.validate()?;
    b.validate()?;
    if a.shape != b.shape {
        return Err(format!(
            "{}: shape mismatch {:?} vs {:?}",
            op_name, a.shape, b.shape
        ));
    }
    Ok(())
}

type BroadcastLayout = (Vec<usize>, Vec<usize>, Vec<usize>);

fn broadcast_shape_and_strides(
    a_shape: &[usize],
    b_shape: &[usize],
) -> Result<BroadcastLayout, String> {
    let out_rank = a_shape.len().max(b_shape.len());
    let mut a_raw_strides = vec![1usize; a_shape.len()];
    for i in (0..a_shape.len().saturating_sub(1)).rev() {
        a_raw_strides[i] = a_raw_strides[i + 1]
            .checked_mul(a_shape[i + 1])
            .ok_or_else(|| format!("tensor shape {:?} overflows usize", a_shape))?;
    }
    let mut b_raw_strides = vec![1usize; b_shape.len()];
    for i in (0..b_shape.len().saturating_sub(1)).rev() {
        b_raw_strides[i] = b_raw_strides[i + 1]
            .checked_mul(b_shape[i + 1])
            .ok_or_else(|| format!("tensor shape {:?} overflows usize", b_shape))?;
    }

    let mut out_shape = vec![0usize; out_rank];
    let mut a_strides = vec![0usize; out_rank];
    let mut b_strides = vec![0usize; out_rank];

    for i in 0..out_rank {
        let ai = i + a_shape.len();
        let (ad, astr) = if ai >= out_rank {
            let idx = ai - out_rank;
            (a_shape[idx], a_raw_strides[idx])
        } else {
            (1, 0)
        };
        let bi = i + b_shape.len();
        let (bd, bstr) = if bi >= out_rank {
            let idx = bi - out_rank;
            (b_shape[idx], b_raw_strides[idx])
        } else {
            (1, 0)
        };

        if ad == bd {
            out_shape[i] = ad;
            a_strides[i] = if ad == 1 { 0 } else { astr };
            b_strides[i] = if bd == 1 { 0 } else { bstr };
        } else if ad == 1 {
            out_shape[i] = bd;
            a_strides[i] = 0;
            b_strides[i] = bstr;
        } else if bd == 1 {
            out_shape[i] = ad;
            a_strides[i] = astr;
            b_strides[i] = 0;
        } else {
            return Err(format!(
                "shapes {:?} and {:?} are not broadcast-compatible",
                a_shape, b_shape
            ));
        }
    }
    let _ = checked_numel(&out_shape)?;
    Ok((out_shape, a_strides, b_strides))
}

fn elem_broadcast_op<F: Fn(f32, f32) -> f32>(
    a: &Tensor,
    b: &Tensor,
    f: F,
) -> Result<Tensor, String> {
    a.validate()?;
    b.validate()?;
    let (out_shape, a_strides, b_strides) = broadcast_shape_and_strides(&a.shape, &b.shape)?;
    let out_n = checked_numel(&out_shape)?;
    if out_n == 0 {
        return Ok(Tensor {
            data: Vec::new(),
            shape: out_shape,
        });
    }
    if out_shape.is_empty() {
        return Ok(Tensor {
            data: vec![f(a.data[0], b.data[0])],
            shape: out_shape,
        });
    }

    let mut out = Vec::with_capacity(out_n);
    let mut coord = vec![0usize; out_shape.len()];
    let mut ai: usize = 0;
    let mut bi: usize = 0;
    let rank = out_shape.len();
    for _ in 0..out_n {
        out.push(f(a.data[ai], b.data[bi]));
        for d in (0..rank).rev() {
            coord[d] += 1;
            ai += a_strides[d];
            bi += b_strides[d];
            if coord[d] < out_shape[d] {
                break;
            }
            ai -= coord[d] * a_strides[d];
            bi -= coord[d] * b_strides[d];
            coord[d] = 0;
        }
    }
    Ok(Tensor {
        data: out,
        shape: out_shape,
    })
}

/// Element-wise addition of two identically shaped tensors.
pub fn add(a: &Tensor, b: &Tensor) -> Result<Tensor, String> {
    ensure_same_shape("add", a, b)?;
    let data = a
        .data
        .iter()
        .zip(b.data.iter())
        .map(|(&x, &y)| x + y)
        .collect();
    Ok(Tensor {
        data,
        shape: a.shape.clone(),
    })
}

/// Add a 1D bias `[N]` (or `[1, N]`) to every row of a 2D tensor `[M, N]`.
pub fn add_bias_2d(x: &Tensor, bias: &Tensor) -> Result<Tensor, String> {
    x.validate()?;
    bias.validate()?;
    if x.shape.len() != 2 {
        return Err(format!(
            "add_bias_2d expects a 2D input, got shape {:?}",
            x.shape
        ));
    }
    let m = x.shape[0];
    let n = x.shape[1];
    let bias_ok = bias.shape == [n] || bias.shape == [1, n];
    if !bias_ok {
        return Err(format!(
            "add_bias_2d: bias shape {:?} does not match input cols {}",
            bias.shape, n
        ));
    }
    let mut out = vec![0.0; x.data.len()];
    for i in 0..m {
        let row = i * n;
        for j in 0..n {
            out[row + j] = x.data[row + j] + bias.data[j];
        }
    }
    Ok(Tensor {
        data: out,
        shape: x.shape.clone(),
    })
}

/// Element-wise subtraction of two identically shaped tensors.
pub fn sub(a: &Tensor, b: &Tensor) -> Result<Tensor, String> {
    ensure_same_shape("sub", a, b)?;
    let data = a
        .data
        .iter()
        .zip(b.data.iter())
        .map(|(&x, &y)| x - y)
        .collect();
    Ok(Tensor {
        data,
        shape: a.shape.clone(),
    })
}

/// Element-wise multiplication of two identically shaped tensors.
pub fn mul(a: &Tensor, b: &Tensor) -> Result<Tensor, String> {
    ensure_same_shape("mul", a, b)?;
    let data = a
        .data
        .iter()
        .zip(b.data.iter())
        .map(|(&x, &y)| x * y)
        .collect();
    Ok(Tensor {
        data,
        shape: a.shape.clone(),
    })
}

/// Multiply every element of `a` by scalar `factor`.
pub fn scale(a: &Tensor, factor: f32) -> Result<Tensor, String> {
    a.validate()?;
    let data = a.data.iter().map(|&x| x * factor).collect();
    Ok(Tensor {
        data,
        shape: a.shape.clone(),
    })
}

/// Right-aligned broadcast element-wise addition.
pub fn elem_broadcast_add(a: &Tensor, b: &Tensor) -> Result<Tensor, String> {
    elem_broadcast_op(a, b, |x, y| x + y)
}

/// Right-aligned broadcast element-wise multiplication.
pub fn elem_broadcast_mul(a: &Tensor, b: &Tensor) -> Result<Tensor, String> {
    elem_broadcast_op(a, b, |x, y| x * y)
}

/// Matrix multiplication `[M, K] x [K, N] -> [M, N]`.
pub fn matmul(a: &Tensor, b: &Tensor) -> Result<Tensor, String> {
    a.validate()?;
    b.validate()?;
    if a.shape.len() != 2 || b.shape.len() != 2 {
        return Err(format!(
            "matmul expects 2D tensors, got {:?} and {:?}",
            a.shape, b.shape
        ));
    }
    let m = a.shape[0];
    let k = a.shape[1];
    if b.shape[0] != k {
        return Err(format!(
            "matmul inner dimension mismatch: {:?} x {:?}",
            a.shape, b.shape
        ));
    }
    let n = b.shape[1];
    let out_n = m
        .checked_mul(n)
        .ok_or_else(|| format!("matmul output shape [{}, {}] overflows usize", m, n))?;
    let mut out = vec![0.0; out_n];
    for i in 0..m {
        let a_row = i * k;
        let c_row = i * n;
        for p in 0..k {
            let a_val = a.data[a_row + p];
            let b_row = p * n;
            for j in 0..n {
                out[c_row + j] += a_val * b.data[b_row + j];
            }
        }
    }
    Ok(Tensor {
        data: out,
        shape: vec![m, n],
    })
}

/// Matrix multiplication with transposed right-hand side: `[M, K] x [N, K]^T -> [M, N]`.
pub fn matmul_rhs_t(a: &Tensor, b: &Tensor) -> Result<Tensor, String> {
    a.validate()?;
    b.validate()?;
    if a.shape.len() != 2 || b.shape.len() != 2 {
        return Err(format!(
            "matmul_rhs_t expects 2D tensors, got {:?} and {:?}",
            a.shape, b.shape
        ));
    }
    let m = a.shape[0];
    let k = a.shape[1];
    let n = b.shape[0];
    if b.shape[1] != k {
        return Err(format!(
            "matmul_rhs_t inner dimension mismatch: {:?} x {:?}^T",
            a.shape, b.shape
        ));
    }
    let out_n = m
        .checked_mul(n)
        .ok_or_else(|| format!("matmul_rhs_t output shape [{}, {}] overflows usize", m, n))?;
    let mut out = vec![0.0; out_n];
    for i in 0..m {
        let a_row = &a.data[i * k..(i + 1) * k];
        let c_row = i * n;
        for j in 0..n {
            let b_row = &b.data[j * k..(j + 1) * k];
            let mut acc = 0.0_f64;
            for p in 0..k {
                acc += (a_row[p] as f64) * (b_row[p] as f64);
            }
            out[c_row + j] = acc as f32;
        }
    }
    Ok(Tensor {
        data: out,
        shape: vec![m, n],
    })
}

/// Layer normalization over the last dimension using `f64` mean/variance accumulation.
///
/// Computes `((x - mean) / sqrt(var + eps)) * weight + bias`.
pub fn layernorm(x: &Tensor, weight: &Tensor, bias: &Tensor, eps: f32) -> Result<Tensor, String> {
    x.validate()?;
    weight.validate()?;
    bias.validate()?;
    if x.shape.is_empty() {
        return Err("layernorm expects rank >= 1".to_string());
    }
    if !eps.is_finite() || eps < 0.0 {
        return Err(format!("layernorm: invalid eps {}", eps));
    }
    let d = *x.shape.last().unwrap_or(&0);
    if d == 0 {
        return Err("layernorm: normalized dimension must be > 0".to_string());
    }
    if weight.shape != [d] || bias.shape != [d] {
        return Err(format!(
            "layernorm: weight {:?} and bias {:?} must both have shape [{}]",
            weight.shape, bias.shape, d
        ));
    }
    let rows = x.data.len() / d;
    let mut out = vec![0.0; x.data.len()];
    let eps_d = eps as f64;
    let inv_d = 1.0 / (d as f64);

    for r in 0..rows {
        let base = r * d;
        let row = &x.data[base..base + d];
        let mut mean = 0.0_f64;
        for &v in row {
            mean += v as f64;
        }
        mean *= inv_d;

        let mut var = 0.0_f64;
        for &v in row {
            let diff = (v as f64) - mean;
            var += diff * diff;
        }
        var *= inv_d;
        let inv_std = 1.0 / (var + eps_d).sqrt();

        for j in 0..d {
            let x_hat = ((row[j] as f64) - mean) * inv_std;
            out[base + j] = (x_hat * (weight.data[j] as f64) + (bias.data[j] as f64)) as f32;
        }
    }

    Ok(Tensor {
        data: out,
        shape: x.shape.clone(),
    })
}

/// Affine RMS normalization over the last dimension using `f64` sum-of-squares accumulation.
///
/// Computes `(x / sqrt(mean(x^2) + eps)) * weight` (standard Llama/Qwen affine convention,
/// without Gemma's `+ 1` weight offset).
pub fn rmsnorm(x: &Tensor, weight: &Tensor, eps: f32) -> Result<Tensor, String> {
    x.validate()?;
    weight.validate()?;
    if x.shape.is_empty() {
        return Err("rmsnorm expects rank >= 1".to_string());
    }
    if !eps.is_finite() || eps < 0.0 {
        return Err(format!("rmsnorm: invalid eps {}", eps));
    }
    let d = *x.shape.last().unwrap_or(&0);
    if d == 0 {
        return Err("rmsnorm: normalized dimension must be > 0".to_string());
    }
    if weight.shape != [d] {
        return Err(format!(
            "rmsnorm: weight {:?} must have shape [{}]",
            weight.shape, d
        ));
    }
    let rows = x.data.len() / d;
    let mut out = vec![0.0; x.data.len()];
    let eps_d = eps as f64;
    let inv_d = 1.0 / (d as f64);

    for r in 0..rows {
        let base = r * d;
        let row = &x.data[base..base + d];
        let mut sq_sum = 0.0_f64;
        for &v in row {
            let vd = v as f64;
            sq_sum += vd * vd;
        }
        let inv_rms = 1.0 / (sq_sum * inv_d + eps_d).sqrt();
        for j in 0..d {
            out[base + j] = ((row[j] as f64) * inv_rms * (weight.data[j] as f64)) as f32;
        }
    }

    Ok(Tensor {
        data: out,
        shape: x.shape.clone(),
    })
}

/// Tanh-approximate GELU activation: `0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))`.
pub fn gelu_tanh(x: &Tensor) -> Result<Tensor, String> {
    x.validate()?;
    let data = x.data.iter().map(|&v| gelu_tanh_scalar(v)).collect();
    Ok(Tensor {
        data,
        shape: x.shape.clone(),
    })
}

/// SiLU (Swish) activation: `x * sigmoid(x)`.
pub fn silu(x: &Tensor) -> Result<Tensor, String> {
    x.validate()?;
    let data = x.data.iter().map(|&v| silu_scalar(v)).collect();
    Ok(Tensor {
        data,
        shape: x.shape.clone(),
    })
}

/// Numerically stable softmax along the last dimension using `f64` accumulation.
pub fn softmax_last_dim(x: &Tensor) -> Result<Tensor, String> {
    x.validate()?;
    if x.shape.is_empty() {
        return Err("softmax_last_dim expects rank >= 1".to_string());
    }
    let d = *x.shape.last().unwrap_or(&0);
    if d == 0 {
        return Err("softmax_last_dim: last dimension must be > 0".to_string());
    }
    let rows = x.data.len() / d;
    let mut out = vec![0.0; x.data.len()];
    let mut tmp = vec![0.0_f64; d];

    for r in 0..rows {
        let base = r * d;
        let row = &x.data[base..base + d];
        let mut max_v = f64::NEG_INFINITY;
        for &v in row {
            let vd = v as f64;
            if vd > max_v {
                max_v = vd;
            }
        }
        let mut sum = 0.0_f64;
        for j in 0..d {
            let e = ((row[j] as f64) - max_v).exp();
            tmp[j] = e;
            sum += e;
        }
        let inv_sum = 1.0 / sum;
        for j in 0..d {
            out[base + j] = (tmp[j] * inv_sum) as f32;
        }
    }

    Ok(Tensor {
        data: out,
        shape: x.shape.clone(),
    })
}

/// Compute the inverse angular frequency for RoPE pair `d` with optional Llama-3 smooth scaling.
///
/// When `scaling_factor == 1.0`, standard RoPE frequencies are returned without applying Llama-3
/// wavelength scaling. Otherwise, Llama-3 smooth frequency scaling is validated and applied.
pub fn rope_inv_frequency(
    d: usize,
    head_dim: usize,
    base_theta: f32,
    scaling_factor: f32,
    low_freq_factor: f32,
    high_freq_factor: f32,
    orig_max_pos: usize,
) -> Result<f32, String> {
    if head_dim == 0 || head_dim % 2 != 0 {
        return Err(format!(
            "rope: head_dim must be positive and even, got {}",
            head_dim
        ));
    }
    if d >= head_dim / 2 {
        return Err(format!(
            "rope: pair index {} out of bounds for head_dim {}",
            d, head_dim
        ));
    }
    if !base_theta.is_finite() || base_theta <= 0.0 {
        return Err(format!("rope: invalid base_theta {}", base_theta));
    }
    if !scaling_factor.is_finite() || scaling_factor <= 0.0 {
        return Err(format!("rope: invalid scaling_factor {}", scaling_factor));
    }

    let inv_freq = 1.0_f64 / (base_theta as f64).powf(2.0 * (d as f64) / (head_dim as f64));
    if scaling_factor == 1.0 {
        return Ok(inv_freq as f32);
    }

    if !low_freq_factor.is_finite()
        || low_freq_factor <= 0.0
        || !high_freq_factor.is_finite()
        || high_freq_factor <= low_freq_factor
        || orig_max_pos == 0
    {
        return Err(format!(
            "rope: invalid Llama-3 scaling parameters (low={}, high={}, orig_max_pos={})",
            low_freq_factor, high_freq_factor, orig_max_pos
        ));
    }

    let wavelen = TAU / inv_freq;
    let old_ctx = orig_max_pos as f64;
    let low_freq_wavelen = old_ctx / (low_freq_factor as f64);
    let high_freq_wavelen = old_ctx / (high_freq_factor as f64);
    let sf = scaling_factor as f64;

    let scaled = if wavelen < high_freq_wavelen {
        inv_freq
    } else if wavelen > low_freq_wavelen {
        inv_freq / sf
    } else {
        let low_f = low_freq_factor as f64;
        let high_f = high_freq_factor as f64;
        let smooth = (old_ctx / wavelen - low_f) / (high_f - low_f);
        (1.0 - smooth) * inv_freq / sf + smooth * inv_freq
    };

    Ok(scaled as f32)
}

/// Apply Rotary Position Embeddings (RoPE) using HuggingFace/Qwen/Llama `rotate_half` pairing.
///
/// Pairs dimension `d` with `d + head_dim / 2`. Supports:
/// - 2D packed token-major layout `[seq_len, n_heads * head_dim]`
/// - 3D head-major layout `[n_heads, seq_len, head_dim]`
/// - 4D batched head-major layout `[batch, n_heads, seq_len, head_dim]`
///
/// When `scaling_factor == 1.0`, standard RoPE is applied. Otherwise, Llama-3 smooth scaling is
/// applied using `scaling_factor`, `low_freq_factor`, `high_freq_factor`, and `orig_max_pos`.
#[allow(clippy::too_many_arguments)]
pub fn apply_rope(
    x: &Tensor,
    seq_len: usize,
    n_heads: usize,
    head_dim: usize,
    base_theta: f32,
    pos_offset: usize,
    scaling_factor: f32,
    low_freq_factor: f32,
    high_freq_factor: f32,
    orig_max_pos: usize,
) -> Result<Tensor, String> {
    x.validate()?;
    if head_dim == 0 || head_dim % 2 != 0 {
        return Err(format!(
            "apply_rope: head_dim must be positive and even, got {}",
            head_dim
        ));
    }
    if n_heads == 0 {
        return Err("apply_rope: n_heads must be > 0".to_string());
    }
    let half = head_dim / 2;
    let mut inv_freqs = Vec::with_capacity(half);
    for d in 0..half {
        inv_freqs.push(rope_inv_frequency(
            d,
            head_dim,
            base_theta,
            scaling_factor,
            low_freq_factor,
            high_freq_factor,
            orig_max_pos,
        )?);
    }

    let hidden = n_heads
        .checked_mul(head_dim)
        .ok_or_else(|| "apply_rope: n_heads * head_dim overflows usize".to_string())?;
    let mut out = x.data.clone();

    if x.shape == [seq_len, hidden] {
        for t in 0..seq_len {
            let pos = (pos_offset + t) as f64;
            for h in 0..n_heads {
                let base = (t * n_heads + h) * head_dim;
                for (d, &freq) in inv_freqs.iter().enumerate() {
                    let angle = pos * (freq as f64);
                    let c = angle.cos() as f32;
                    let s = angle.sin() as f32;
                    let x1 = x.data[base + d];
                    let x2 = x.data[base + half + d];
                    out[base + d] = x1 * c - x2 * s;
                    out[base + half + d] = x1 * s + x2 * c;
                }
            }
        }
    } else if x.shape == [n_heads, seq_len, head_dim] {
        for h in 0..n_heads {
            for t in 0..seq_len {
                let pos = (pos_offset + t) as f64;
                let base = (h * seq_len + t) * head_dim;
                for (d, &freq) in inv_freqs.iter().enumerate() {
                    let angle = pos * (freq as f64);
                    let c = angle.cos() as f32;
                    let s = angle.sin() as f32;
                    let x1 = x.data[base + d];
                    let x2 = x.data[base + half + d];
                    out[base + d] = x1 * c - x2 * s;
                    out[base + half + d] = x1 * s + x2 * c;
                }
            }
        }
    } else if x.shape.len() == 4
        && x.shape[1] == n_heads
        && x.shape[2] == seq_len
        && x.shape[3] == head_dim
    {
        let batch = x.shape[0];
        let stride_head = seq_len * head_dim;
        let stride_batch = n_heads * stride_head;
        for b in 0..batch {
            for h in 0..n_heads {
                for t in 0..seq_len {
                    let pos = (pos_offset + t) as f64;
                    let base = b * stride_batch + h * stride_head + t * head_dim;
                    for (d, &freq) in inv_freqs.iter().enumerate() {
                        let angle = pos * (freq as f64);
                        let c = angle.cos() as f32;
                        let s = angle.sin() as f32;
                        let x1 = x.data[base + d];
                        let x2 = x.data[base + half + d];
                        out[base + d] = x1 * c - x2 * s;
                        out[base + half + d] = x1 * s + x2 * c;
                    }
                }
            }
        }
    } else {
        return Err(format!(
            "apply_rope: unsupported shape {:?} for seq_len={}, n_heads={}, head_dim={}",
            x.shape, seq_len, n_heads, head_dim
        ));
    }

    Ok(Tensor {
        data: out,
        shape: x.shape.clone(),
    })
}

/// Repeat key/value heads for grouped-query attention (GQA).
///
/// Supports 3D `[n_kv_heads, seq_len, head_dim]` -> `[n_kv_heads * n_rep, seq_len, head_dim]`
/// and 4D `[batch, n_kv_heads, seq_len, head_dim]` -> `[batch, n_kv_heads * n_rep, seq_len, head_dim]`.
pub fn repeat_kv(kv: &Tensor, n_rep: usize) -> Result<Tensor, String> {
    kv.validate()?;
    if n_rep == 0 {
        return Err("repeat_kv: n_rep must be >= 1".to_string());
    }
    match kv.shape.as_slice() {
        [n_kv, seq_len, head_dim] => {
            let out_heads = n_kv
                .checked_mul(n_rep)
                .ok_or_else(|| "repeat_kv: head count overflows usize".to_string())?;
            let out_shape = vec![out_heads, *seq_len, *head_dim];
            let out_n = checked_numel(&out_shape)?;
            let head_stride = seq_len * head_dim;
            let mut out = Vec::with_capacity(out_n);
            for h in 0..*n_kv {
                let slice = &kv.data[h * head_stride..(h + 1) * head_stride];
                for _ in 0..n_rep {
                    out.extend_from_slice(slice);
                }
            }
            Ok(Tensor {
                data: out,
                shape: out_shape,
            })
        }
        [batch, n_kv, seq_len, head_dim] => {
            let out_heads = n_kv
                .checked_mul(n_rep)
                .ok_or_else(|| "repeat_kv: head count overflows usize".to_string())?;
            let out_shape = vec![*batch, out_heads, *seq_len, *head_dim];
            let out_n = checked_numel(&out_shape)?;
            let head_stride = seq_len * head_dim;
            let batch_stride = n_kv * head_stride;
            let mut out = Vec::with_capacity(out_n);
            for b in 0..*batch {
                let b_base = b * batch_stride;
                for h in 0..*n_kv {
                    let start = b_base + h * head_stride;
                    let slice = &kv.data[start..start + head_stride];
                    for _ in 0..n_rep {
                        out.extend_from_slice(slice);
                    }
                }
            }
            Ok(Tensor {
                data: out,
                shape: out_shape,
            })
        }
        _ => Err(format!(
            "repeat_kv expects 3D [H_kv, T, D] or 4D [B, H_kv, T, D], got {:?}",
            kv.shape
        )),
    }
}

/// Scaled dot-product causal attention with grouped-query attention (GQA) support.
///
/// Supported layouts:
/// - **2D packed token-major**: `q: [T_q, n_heads * head_dim]`,
///   `k, v: [T_k, n_kv_heads * head_dim]` -> `[T_q, n_heads * head_dim]`.
/// - **3D head-major**: `q: [n_heads, T_q, head_dim]`,
///   `k, v: [n_kv_heads, T_k, head_dim]` -> `[n_heads, T_q, head_dim]`.
///
/// Requires `T_k >= T_q`. Query token `i` attends to key positions `0..=(i + T_k - T_q)`.
/// `scale` is typically `1.0 / (head_dim as f32).sqrt()`.
pub fn causal_attention(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    scale: f32,
) -> Result<Tensor, String> {
    q.validate()?;
    k.validate()?;
    v.validate()?;
    if n_heads == 0 || n_kv_heads == 0 || head_dim == 0 {
        return Err("causal_attention: n_heads, n_kv_heads, and head_dim must be > 0".to_string());
    }
    if n_heads % n_kv_heads != 0 {
        return Err(format!(
            "causal_attention: n_heads ({}) must be divisible by n_kv_heads ({})",
            n_heads, n_kv_heads
        ));
    }
    if !scale.is_finite() {
        return Err(format!("causal_attention: non-finite scale {}", scale));
    }
    if k.shape != v.shape {
        return Err(format!(
            "causal_attention: k shape {:?} must match v shape {:?}",
            k.shape, v.shape
        ));
    }

    let q_hidden = n_heads
        .checked_mul(head_dim)
        .ok_or_else(|| "causal_attention: q hidden size overflows usize".to_string())?;
    let kv_hidden = n_kv_heads
        .checked_mul(head_dim)
        .ok_or_else(|| "causal_attention: kv hidden size overflows usize".to_string())?;
    let group = n_heads / n_kv_heads;
    let scale_d = scale as f64;

    if q.shape.len() == 2 && k.shape.len() == 2 {
        let t_q = q.shape[0];
        let t_k = k.shape[0];
        if q.shape[1] != q_hidden || k.shape[1] != kv_hidden {
            return Err(format!(
                "causal_attention 2D dim mismatch: q={:?} (expected last {}), k={:?} (expected last {})",
                q.shape, q_hidden, k.shape, kv_hidden
            ));
        }
        if t_k < t_q {
            return Err(format!(
                "causal_attention: t_k ({}) must be >= t_q ({})",
                t_k, t_q
            ));
        }
        let offset = t_k - t_q;
        let mut out = vec![0.0; q.data.len()];
        let mut scores = vec![0.0_f64; t_k];

        for h in 0..n_heads {
            let kv_h = h / group;
            let q_col = h * head_dim;
            let kv_col = kv_h * head_dim;
            for i in 0..t_q {
                let q_slice = &q.data[i * q_hidden + q_col..i * q_hidden + q_col + head_dim];
                let causal_end = i + offset;
                let mut max_s = f64::NEG_INFINITY;
                for (j, slot) in scores.iter_mut().enumerate().take(causal_end + 1) {
                    let k_slice =
                        &k.data[j * kv_hidden + kv_col..j * kv_hidden + kv_col + head_dim];
                    let mut dot = 0.0_f64;
                    for d in 0..head_dim {
                        dot += (q_slice[d] as f64) * (k_slice[d] as f64);
                    }
                    let s = dot * scale_d;
                    *slot = s;
                    if s > max_s {
                        max_s = s;
                    }
                }
                let mut sum_e = 0.0_f64;
                for s in scores.iter_mut().take(causal_end + 1) {
                    let e = (*s - max_s).exp();
                    *s = e;
                    sum_e += e;
                }
                let inv_sum = 1.0 / sum_e;
                let o_slice = &mut out[i * q_hidden + q_col..i * q_hidden + q_col + head_dim];
                for (d, dst) in o_slice.iter_mut().enumerate().take(head_dim) {
                    let mut acc = 0.0_f64;
                    for (j, &e) in scores.iter().take(causal_end + 1).enumerate() {
                        acc += (e * inv_sum) * (v.data[j * kv_hidden + kv_col + d] as f64);
                    }
                    *dst = acc as f32;
                }
            }
        }
        return Ok(Tensor {
            data: out,
            shape: q.shape.clone(),
        });
    }

    if q.shape.len() == 3 && k.shape.len() == 3 {
        if q.shape[0] != n_heads
            || q.shape[2] != head_dim
            || k.shape[0] != n_kv_heads
            || k.shape[2] != head_dim
        {
            return Err(format!(
                "causal_attention 3D dim mismatch: q={:?}, k={:?}, n_heads={}, n_kv_heads={}, head_dim={}",
                q.shape, k.shape, n_heads, n_kv_heads, head_dim
            ));
        }
        let t_q = q.shape[1];
        let t_k = k.shape[1];
        if t_k < t_q {
            return Err(format!(
                "causal_attention: t_k ({}) must be >= t_q ({})",
                t_k, t_q
            ));
        }
        let offset = t_k - t_q;
        let mut out = vec![0.0; q.data.len()];
        let mut scores = vec![0.0_f64; t_k];
        let q_head_stride = t_q * head_dim;
        let kv_head_stride = t_k * head_dim;

        for h in 0..n_heads {
            let kv_h = h / group;
            let q_h_base = h * q_head_stride;
            let kv_h_base = kv_h * kv_head_stride;
            for i in 0..t_q {
                let q_slice = &q.data[q_h_base + i * head_dim..q_h_base + (i + 1) * head_dim];
                let causal_end = i + offset;
                let mut max_s = f64::NEG_INFINITY;
                for (j, slot) in scores.iter_mut().enumerate().take(causal_end + 1) {
                    let k_slice = &k.data[kv_h_base + j * head_dim..kv_h_base + (j + 1) * head_dim];
                    let mut dot = 0.0_f64;
                    for d in 0..head_dim {
                        dot += (q_slice[d] as f64) * (k_slice[d] as f64);
                    }
                    let s = dot * scale_d;
                    *slot = s;
                    if s > max_s {
                        max_s = s;
                    }
                }
                let mut sum_e = 0.0_f64;
                for s in scores.iter_mut().take(causal_end + 1) {
                    let e = (*s - max_s).exp();
                    *s = e;
                    sum_e += e;
                }
                let inv_sum = 1.0 / sum_e;
                let o_slice = &mut out[q_h_base + i * head_dim..q_h_base + (i + 1) * head_dim];
                for (d, dst) in o_slice.iter_mut().enumerate().take(head_dim) {
                    let mut acc = 0.0_f64;
                    for (j, &e) in scores.iter().take(causal_end + 1).enumerate() {
                        acc += (e * inv_sum) * (v.data[kv_h_base + j * head_dim + d] as f64);
                    }
                    *dst = acc as f32;
                }
            }
        }
        return Ok(Tensor {
            data: out,
            shape: q.shape.clone(),
        });
    }

    Err(format!(
        "causal_attention expects both 2D [T, H*D] or both 3D [H, T, D], got q={:?}, k={:?}",
        q.shape, k.shape
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(actual: f32, expected: f32, tol: f32) {
        let diff = (actual - expected).abs();
        assert!(
            diff <= tol,
            "expected {}, got {} (diff {} > tol {})",
            expected,
            actual,
            diff,
            tol
        );
    }

    #[test]
    fn f16_special_values_and_subnormals() {
        assert_eq!(f16_to_f32(0x0000).to_bits(), 0.0_f32.to_bits());
        assert_eq!(f16_to_f32(0x8000).to_bits(), (-0.0_f32).to_bits());
        assert_eq!(f32_to_f16(0.0_f32), 0x0000);
        assert_eq!(f32_to_f16(-0.0_f32), 0x8000);

        assert_eq!(f16_to_f32(0x7C00), f32::INFINITY);
        assert_eq!(f16_to_f32(0xFC00), f32::NEG_INFINITY);
        assert_eq!(f32_to_f16(f32::INFINITY), 0x7C00);
        assert_eq!(f32_to_f16(f32::NEG_INFINITY), 0xFC00);

        let nan_f32 = f16_to_f32(0x7E00);
        assert!(nan_f32.is_nan());
        let nan_f16 = f32_to_f16(f32::from_bits(0x7F80_0001));
        assert!(f16_to_f32(nan_f16).is_nan());
        assert_eq!(nan_f16 & 0x7C00, 0x7C00);

        // Smallest positive f16 subnormal = 2^-24.
        let min_sub = f16_to_f32(0x0001);
        assert_eq!(min_sub, 2.0_f32.powi(-24));
        assert_eq!(f32_to_f16(min_sub), 0x0001);
        assert_eq!(f16_to_f32(0x8001), -2.0_f32.powi(-24));
        assert_eq!(f32_to_f16(-2.0_f32.powi(-24)), 0x8001);

        // Largest f16 subnormal = 1023 * 2^-24.
        let max_sub = f16_to_f32(0x03FF);
        assert_eq!(max_sub, 1023.0_f32 * 2.0_f32.powi(-24));
        assert_eq!(f32_to_f16(max_sub), 0x03FF);

        // Exact ties-to-even at subnormal boundary and normal overflow boundary.
        assert_eq!(f32_to_f16(2.0_f32.powi(-25)), 0x0000);
        assert_eq!(f32_to_f16(3.0_f32 * 2.0_f32.powi(-25)), 0x0002);
        assert_eq!(f32_to_f16(65504.0), 0x7BFF);
        assert_eq!(f32_to_f16(65520.0), 0x7C00);

        // Round-trip every single finite f16 bit pattern.
        for raw in 0u16..=u16::MAX {
            let exp = (raw >> 10) & 0x1F;
            if exp == 0x1F {
                continue;
            }
            let f = f16_to_f32(raw);
            assert_eq!(
                f32_to_f16(f),
                raw,
                "round-trip mismatch for f16 0x{:04X}",
                raw
            );
        }
    }

    #[test]
    fn bf16_conversions_and_rounding() {
        assert_eq!(bf16_to_f32(0x0000).to_bits(), 0.0_f32.to_bits());
        assert_eq!(bf16_to_f32(0x8000).to_bits(), (-0.0_f32).to_bits());
        assert_eq!(f32_to_bf16(-0.0_f32), 0x8000);
        assert_eq!(bf16_to_f32(0x7F80), f32::INFINITY);
        assert_eq!(bf16_to_f32(0xFF80), f32::NEG_INFINITY);
        assert_eq!(f32_to_bf16(f32::INFINITY), 0x7F80);

        // NaN with low payload bits must remain NaN instead of rounding to infinity.
        let nan_bits = f32_to_bf16(f32::from_bits(0x7F80_0001));
        assert!(bf16_to_f32(nan_bits).is_nan());

        // Round-to-nearest-even ties.
        assert_eq!(f32_to_bf16(f32::from_bits(0x3F80_8000)), 0x3F80);
        assert_eq!(f32_to_bf16(f32::from_bits(0x3F81_8000)), 0x3F82);

        // Subnormal bf16 round-trip (0x0001 << 16 == 2^-126 / 128 == 2^-133).
        // Avoid `2.0_f32.powi(-133)` because `__powisf2` can overflow `2^133` to `inf` and return `0.0`.
        let sub_bf16 = 0x0001_u16;
        let sub_f32 = bf16_to_f32(sub_bf16);
        assert_eq!(sub_f32.to_bits(), 0x0001_0000);
        assert_eq!(sub_f32, f32::MIN_POSITIVE / 128.0_f32);
        assert_eq!(f32_to_bf16(sub_f32), sub_bf16);
    }

    #[test]
    fn shape_overflow_and_bounds_rejected() {
        assert!(Tensor::zeros(vec![usize::MAX, 2]).is_err());
        assert!(Tensor::from_vec(vec![1.0, 2.0], vec![3]).is_err());
        assert!(checked_numel(&[]).unwrap() == 1);
        let t = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]).unwrap();
        assert!(t.reshape(vec![3]).is_err());
        assert!(t.slice_last_dim(1, 2).is_err());
        assert!(t.slice_rows(2, 1).is_err());
    }

    #[test]
    fn matmul_transpose_and_broadcast() {
        let a = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3]).unwrap();
        let b = Tensor::from_vec(vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0], vec![3, 2]).unwrap();
        let c = matmul(&a, &b).unwrap();
        assert_eq!(c.shape, vec![2, 2]);
        assert_eq!(c.data, vec![58.0, 64.0, 139.0, 154.0]);

        let bt = b.transpose_2d().unwrap();
        let c2 = matmul_rhs_t(&a, &bt).unwrap();
        assert_eq!(c2, c);

        let bias = Tensor::from_vec(vec![1.0, -1.0], vec![2]).unwrap();
        let cb = add_bias_2d(&c, &bias).unwrap();
        assert_eq!(cb.data, vec![59.0, 63.0, 140.0, 153.0]);

        let b_add = elem_broadcast_add(&c, &bias).unwrap();
        assert_eq!(b_add, cb);

        let scale_col = Tensor::from_vec(vec![2.0, 0.5], vec![2, 1]).unwrap();
        let bm = elem_broadcast_mul(&c, &scale_col).unwrap();
        assert_eq!(bm.data, vec![116.0, 128.0, 69.5, 77.0]);

        let s1 = a.slice_last_dim(1, 2).unwrap();
        assert_eq!(s1.shape, vec![2, 2]);
        assert_eq!(s1.data, vec![2.0, 3.0, 5.0, 6.0]);

        let s2 = a.slice_rows(1, 1).unwrap();
        assert_eq!(s2.shape, vec![1, 3]);
        assert_eq!(s2.data, vec![4.0, 5.0, 6.0]);
    }

    #[test]
    fn layernorm_and_rmsnorm() {
        let x = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0], vec![1, 4]).unwrap();
        let w = Tensor::from_vec(vec![1.0, 1.0, 1.0, 1.0], vec![4]).unwrap();
        let b = Tensor::from_vec(vec![0.0, 0.0, 0.0, 0.0], vec![4]).unwrap();

        let ln = layernorm(&x, &w, &b, 1e-5).unwrap();
        let mean: f32 = ln.data.iter().sum::<f32>() / 4.0;
        let var: f32 = ln.data.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / 4.0;
        assert_close(mean, 0.0, 1e-6);
        assert_close(var, 1.0, 1e-4);

        let rn = rmsnorm(&x, &w, 1e-5).unwrap();
        let out_rms = (rn.data.iter().map(|v| v * v).sum::<f32>() / 4.0).sqrt();
        assert_close(out_rms, 1.0, 1e-5);
    }

    #[test]
    fn activations_and_softmax_stability() {
        let x = Tensor::from_vec(vec![-2.0, 0.0, 2.0], vec![3]).unwrap();
        let g = gelu_tanh(&x).unwrap();
        assert_close(g.data[0], -0.045_402_3, 1e-5);
        assert_close(g.data[1], 0.0, 1e-6);
        assert_close(g.data[2], 1.954_597_7, 1e-5);

        let s = silu(&Tensor::from_vec(vec![-1000.0, 0.0, 2.0], vec![3]).unwrap()).unwrap();
        assert_close(s.data[0], 0.0, 1e-6);
        assert_close(s.data[1], 0.0, 1e-6);
        assert_close(s.data[2], 2.0 / (1.0 + (-2.0_f32).exp()), 1e-6);

        let shifted = Tensor::from_vec(
            vec![1000.0, 1001.0, 1002.0, -1000.0, -999.0, -998.0],
            vec![2, 3],
        )
        .unwrap();
        let p = softmax_last_dim(&shifted).unwrap();
        assert!(p.data.iter().all(|v| v.is_finite()));
        for r in 0..2 {
            let sum: f32 = p.data[r * 3..(r + 1) * 3].iter().sum();
            assert_close(sum, 1.0, 1e-6);
        }
        for c in 0..3 {
            assert_close(p.data[c], p.data[3 + c], 1e-6);
        }
    }

    #[test]
    fn rope_preserves_norm_and_supports_llama3_scaling() {
        let x = Tensor::randn_seeded(vec![4, 2 * 8], 42, 1.0).unwrap();
        let y_std = apply_rope(&x, 4, 2, 8, 10_000.0, 5, 1.0, 1.0, 4.0, 0).unwrap();
        let y_l3 = apply_rope(&x, 4, 2, 8, 500_000.0, 5, 32.0, 1.0, 4.0, 8192).unwrap();

        for t in 0..4 {
            for h in 0..2 {
                let base = (t * 2 + h) * 8;
                let nx: f32 = x.data[base..base + 8].iter().map(|v| v * v).sum();
                let ny_std: f32 = y_std.data[base..base + 8].iter().map(|v| v * v).sum();
                let ny_l3: f32 = y_l3.data[base..base + 8].iter().map(|v| v * v).sum();
                assert_close(ny_std, nx, 1e-5);
                assert_close(ny_l3, nx, 1e-5);
            }
        }
        assert_ne!(y_std.data, y_l3.data);
        // Invalid Llama-3 parameters must be rejected when scaling_factor != 1.0.
        assert!(apply_rope(&x, 4, 2, 8, 500_000.0, 0, 8.0, 4.0, 2.0, 8192).is_err());

        // Verify GQA repeat_kv and causal_attention consistency between 2D and 3D layouts.
        let q_2d = Tensor::randn_seeded(vec![3, 4 * 2], 7, 0.5).unwrap();
        let k_2d = Tensor::randn_seeded(vec![3, 2 * 2], 8, 0.5).unwrap();
        let v_2d = Tensor::randn_seeded(vec![3, 2 * 2], 9, 0.5).unwrap();
        let scale = 1.0 / 2.0_f32.sqrt();
        let o_2d = causal_attention(&q_2d, &k_2d, &v_2d, 4, 2, 2, scale).unwrap();

        let to_3d = |src: &Tensor, t: usize, h: usize, d: usize| -> Tensor {
            let mut out = vec![0.0; h * t * d];
            for hi in 0..h {
                for ti in 0..t {
                    let s = (ti * h + hi) * d;
                    let dst = (hi * t + ti) * d;
                    out[dst..dst + d].copy_from_slice(&src.data[s..s + d]);
                }
            }
            Tensor::from_vec(out, vec![h, t, d]).unwrap()
        };
        let q_3d = to_3d(&q_2d, 3, 4, 2);
        let k_3d = to_3d(&k_2d, 3, 2, 2);
        let v_3d = to_3d(&v_2d, 3, 2, 2);
        let k_rep = repeat_kv(&k_3d, 2).unwrap();
        let v_rep = repeat_kv(&v_3d, 2).unwrap();
        let o_3d_gqa = causal_attention(&q_3d, &k_3d, &v_3d, 4, 2, 2, scale).unwrap();
        let o_3d_mha = causal_attention(&q_3d, &k_rep, &v_rep, 4, 4, 2, scale).unwrap();
        for (a, b) in o_3d_gqa.data.iter().zip(o_3d_mha.data.iter()) {
            assert_close(*a, *b, 1e-6);
        }
        for hi in 0..4 {
            for ti in 0..3 {
                for di in 0..2 {
                    assert_close(
                        o_2d.data[(ti * 4 + hi) * 2 + di],
                        o_3d_gqa.data[(hi * 3 + ti) * 2 + di],
                        1e-6,
                    );
                }
            }
        }
    }
}
