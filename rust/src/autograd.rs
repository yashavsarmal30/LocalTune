// SPDX-License-Identifier: Apache-2.0
//! Arena/tape-based reverse-mode autograd engine (`#![forbid(unsafe_code)]`, no `Rc<RefCell>` cycles).

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};

use crate::tensor::{
    checked_numel, gelu_tanh_scalar, rope_inv_frequency, sigmoid_f64, silu_scalar, Tensor,
};

/// `sqrt(2 / pi)` used in the tanh approximation of GELU.
const SQRT_2_OVER_PI: f64 = 0.797_884_560_802_865_4;

/// Cubic coefficient used in the tanh approximation of GELU.
const GELU_TANH_COEFF: f64 = 0.044_715;

/// Opaque handle identifying a node stored inside a [`Tape`].
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub struct VarId(pub usize);

struct Node {
    data: Vec<f32>,
    shape: Vec<usize>,
    is_leaf: bool,
    requires_grad: bool,
    retains_grad: bool,
    grad: Option<Vec<f32>>,
    op: Op,
}

enum Op {
    Leaf,
    Cleared,
    Add {
        a: VarId,
        b: VarId,
    },
    AddBias2d {
        x: VarId,
        bias: VarId,
        rows: usize,
        cols: usize,
    },
    Mul {
        a: VarId,
        b: VarId,
    },
    Scale {
        x: VarId,
        factor: f32,
    },
    Matmul {
        a: VarId,
        b: VarId,
        m: usize,
        k: usize,
        n: usize,
    },
    MatmulRhsT {
        a: VarId,
        b: VarId,
        m: usize,
        k: usize,
        n: usize,
    },
    Reshape {
        x: VarId,
    },
    Transpose2d {
        x: VarId,
        rows: usize,
        cols: usize,
    },
    SliceCols {
        x: VarId,
        rows: usize,
        total_cols: usize,
        col_start: usize,
        col_len: usize,
    },
    GeluTanh {
        x: VarId,
    },
    Silu {
        x: VarId,
    },
    LayerNorm {
        x: VarId,
        weight: VarId,
        bias: VarId,
        rows: usize,
        cols: usize,
        eps: f32,
    },
    RmsNorm {
        x: VarId,
        weight: VarId,
        rows: usize,
        cols: usize,
        eps: f32,
    },
    SoftmaxCeMean {
        logits: VarId,
        targets: Vec<i64>,
        probs: Vec<f32>,
        rows: usize,
        vocab: usize,
        valid_count: usize,
    },
    EmbeddingLookup {
        table: VarId,
        ids: Vec<usize>,
        dim: usize,
    },
    Rope2d {
        x: VarId,
        seq_len: usize,
        n_heads: usize,
        head_dim: usize,
        base_theta: f32,
        pos_offset: usize,
        scaling_factor: f32,
        low_freq_factor: f32,
        high_freq_factor: f32,
        orig_max_pos: usize,
    },
    CausalSelfAttn {
        q: VarId,
        k: VarId,
        v: VarId,
        seq_len: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        scale: f32,
        attn_probs: Vec<f32>,
    },
    MeanAll {
        x: VarId,
        count: usize,
    },
}

/// Arena/tape-based reverse-mode automatic differentiation engine.
///
/// Nodes are stored contiguously in a `Vec` in topological creation order so backward traversal is
/// a single reverse index scan with zero reference cycles and zero recursion.
pub struct Tape {
    nodes: Vec<Node>,
    grad_enabled: bool,
}

impl Default for Tape {
    fn default() -> Self {
        Self::new()
    }
}

impl Tape {
    /// Create an empty tape with gradient recording enabled.
    pub fn new() -> Self {
        Self {
            nodes: Vec::new(),
            grad_enabled: true,
        }
    }

    /// Return the number of slots currently stored in the tape.
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// Return `true` if the tape holds no nodes.
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Return whether forward ops currently record backward metadata.
    pub fn is_grad_enabled(&self) -> bool {
        self.grad_enabled
    }

    /// Set gradient recording on or off and return the previous state.
    pub fn set_grad_enabled(&mut self, enabled: bool) -> bool {
        let prev = self.grad_enabled;
        self.grad_enabled = enabled;
        prev
    }

    /// Execute `f` with gradient recording disabled, restoring the previous flag even on panic.
    pub fn with_no_grad<R, F: FnOnce(&mut Self) -> R>(&mut self, f: F) -> R {
        let prev = self.grad_enabled;
        self.grad_enabled = false;
        let result = catch_unwind(AssertUnwindSafe(|| f(self)));
        self.grad_enabled = prev;
        match result {
            Ok(val) => val,
            Err(payload) => resume_unwind(payload),
        }
    }

    fn node(&self, id: VarId) -> Result<&Node, String> {
        let n = self
            .nodes
            .get(id.0)
            .ok_or_else(|| format!("invalid VarId({})", id.0))?;
        if matches!(n.op, Op::Cleared) {
            return Err(format!("VarId({}) was cleared", id.0));
        }
        Ok(n)
    }

    fn push_node(
        &mut self,
        data: Vec<f32>,
        shape: Vec<usize>,
        requires_grad: bool,
        op: Op,
    ) -> VarId {
        let id = VarId(self.nodes.len());
        let (eff_req, eff_op) = if self.grad_enabled && requires_grad {
            (true, op)
        } else {
            (false, Op::Leaf)
        };
        self.nodes.push(Node {
            data,
            shape,
            is_leaf: false,
            requires_grad: eff_req,
            retains_grad: false,
            grad: None,
            op: eff_op,
        });
        id
    }

    /// Insert a leaf parameter or constant tensor into the tape.
    pub fn param(
        &mut self,
        data: Vec<f32>,
        shape: Vec<usize>,
        requires_grad: bool,
    ) -> Result<VarId, String> {
        let n = checked_numel(&shape)?;
        if data.len() != n {
            return Err(format!(
                "param: data length {} does not match shape {:?} (expected {})",
                data.len(),
                shape,
                n
            ));
        }
        let id = VarId(self.nodes.len());
        self.nodes.push(Node {
            data,
            shape,
            is_leaf: true,
            requires_grad,
            retains_grad: false,
            grad: None,
            op: Op::Leaf,
        });
        Ok(id)
    }

    /// Insert a copy of a [`Tensor`] as a leaf node.
    pub fn param_tensor(&mut self, tensor: &Tensor, requires_grad: bool) -> Result<VarId, String> {
        tensor.validate()?;
        self.param(tensor.data.clone(), tensor.shape.clone(), requires_grad)
    }

    /// Control whether an intermediate node retains its `.grad` after backward.
    pub fn set_retains_grad(&mut self, id: VarId, retains: bool) -> Result<(), String> {
        let node = self
            .nodes
            .get_mut(id.0)
            .ok_or_else(|| format!("invalid VarId({})", id.0))?;
        if matches!(node.op, Op::Cleared) {
            return Err(format!("VarId({}) was cleared", id.0));
        }
        node.retains_grad = retains;
        Ok(())
    }

    /// Toggle `requires_grad` on an existing node (typically a leaf parameter).
    pub fn set_requires_grad(&mut self, id: VarId, requires: bool) -> Result<(), String> {
        let node = self
            .nodes
            .get_mut(id.0)
            .ok_or_else(|| format!("invalid VarId({})", id.0))?;
        if matches!(node.op, Op::Cleared) {
            return Err(format!("VarId({}) was cleared", id.0));
        }
        node.requires_grad = requires;
        Ok(())
    }

    /// Borrow a node's forward data slice.
    pub fn data(&self, id: VarId) -> Result<&[f32], String> {
        Ok(&self.node(id)?.data)
    }

    /// Borrow a node's shape slice.
    pub fn shape(&self, id: VarId) -> Result<&[usize], String> {
        Ok(&self.node(id)?.shape)
    }

    /// Borrow a node's accumulated gradient, if allocated.
    pub fn grad(&self, id: VarId) -> Option<&[f32]> {
        self.nodes.get(id.0).and_then(|n| n.grad.as_deref())
    }

    /// Clone a node's forward value into a detached [`Tensor`].
    pub fn detach_value(&self, id: VarId) -> Result<Tensor, String> {
        let node = self.node(id)?;
        Ok(Tensor {
            data: node.data.clone(),
            shape: node.shape.clone(),
        })
    }

    /// Mutate a leaf node's data buffer in place (for optimizers and finite-difference checks).
    pub fn mutate_leaf_data<F: FnOnce(&mut [f32])>(
        &mut self,
        id: VarId,
        f: F,
    ) -> Result<(), String> {
        let node = self
            .nodes
            .get_mut(id.0)
            .ok_or_else(|| format!("invalid VarId({})", id.0))?;
        if !node.is_leaf {
            return Err(format!("VarId({}) is not a leaf node", id.0));
        }
        f(&mut node.data);
        Ok(())
    }

    /// Reset all stored `.grad` buffers to `None` (freeing gradient memory).
    pub fn zero_grads(&mut self) {
        for node in &mut self.nodes {
            node.grad = None;
        }
    }

    /// Free all non-leaf activation nodes while keeping every surviving leaf [`VarId`] valid.
    ///
    /// Trailing non-leaf nodes are truncated so repeated training steps reuse constant memory.
    /// Interior non-leaf slots (if leaves were inserted after ops) are tombstoned and their
    /// buffers dropped.
    pub fn clear_non_leaf(&mut self) {
        let keep_len = self
            .nodes
            .iter()
            .rposition(|n| n.is_leaf)
            .map_or(0, |i| i + 1);
        self.nodes.truncate(keep_len);
        for node in &mut self.nodes {
            if !node.is_leaf {
                node.data = Vec::new();
                node.shape.clear();
                node.grad = None;
                node.requires_grad = false;
                node.retains_grad = false;
                node.op = Op::Cleared;
            }
        }
    }

    /// Element-wise addition of two identically shaped variables.
    pub fn add(&mut self, a: VarId, b: VarId) -> Result<VarId, String> {
        let (out, shape, req) = {
            let na = self.node(a)?;
            let nb = self.node(b)?;
            if na.shape != nb.shape {
                return Err(format!(
                    "add: shape mismatch {:?} vs {:?}",
                    na.shape, nb.shape
                ));
            }
            let out: Vec<f32> = na
                .data
                .iter()
                .zip(nb.data.iter())
                .map(|(&x, &y)| x + y)
                .collect();
            (out, na.shape.clone(), na.requires_grad || nb.requires_grad)
        };
        Ok(self.push_node(out, shape, req, Op::Add { a, b }))
    }

    /// Add a 1D bias `[N]` to every row of a 2D matrix `[M, N]`.
    pub fn add_bias_2d(&mut self, x: VarId, bias: VarId) -> Result<VarId, String> {
        let (out, shape, rows, cols, req) = {
            let nx = self.node(x)?;
            let nb = self.node(bias)?;
            if nx.shape.len() != 2 {
                return Err(format!(
                    "add_bias_2d expects a 2D input, got {:?}",
                    nx.shape
                ));
            }
            let rows = nx.shape[0];
            let cols = nx.shape[1];
            if nb.shape != [cols] && nb.shape != [1, cols] {
                return Err(format!(
                    "add_bias_2d: bias shape {:?} does not match input cols {}",
                    nb.shape, cols
                ));
            }
            let mut out = vec![0.0; nx.data.len()];
            for i in 0..rows {
                let base = i * cols;
                for j in 0..cols {
                    out[base + j] = nx.data[base + j] + nb.data[j];
                }
            }
            (
                out,
                nx.shape.clone(),
                rows,
                cols,
                nx.requires_grad || nb.requires_grad,
            )
        };
        Ok(self.push_node(
            out,
            shape,
            req,
            Op::AddBias2d {
                x,
                bias,
                rows,
                cols,
            },
        ))
    }

    /// Element-wise multiplication of two identically shaped variables.
    pub fn mul(&mut self, a: VarId, b: VarId) -> Result<VarId, String> {
        let (out, shape, req) = {
            let na = self.node(a)?;
            let nb = self.node(b)?;
            if na.shape != nb.shape {
                return Err(format!(
                    "mul: shape mismatch {:?} vs {:?}",
                    na.shape, nb.shape
                ));
            }
            let out: Vec<f32> = na
                .data
                .iter()
                .zip(nb.data.iter())
                .map(|(&x, &y)| x * y)
                .collect();
            (out, na.shape.clone(), na.requires_grad || nb.requires_grad)
        };
        Ok(self.push_node(out, shape, req, Op::Mul { a, b }))
    }

    /// Multiply every element of `x` by scalar `factor`.
    pub fn scale(&mut self, x: VarId, factor: f32) -> Result<VarId, String> {
        let (out, shape, req) = {
            let nx = self.node(x)?;
            let out: Vec<f32> = nx.data.iter().map(|&v| v * factor).collect();
            (out, nx.shape.clone(), nx.requires_grad)
        };
        Ok(self.push_node(out, shape, req, Op::Scale { x, factor }))
    }

    /// Matrix multiplication `[M, K] x [K, N] -> [M, N]`.
    pub fn matmul(&mut self, a: VarId, b: VarId) -> Result<VarId, String> {
        let (out, m, k, n, req) = {
            let na = self.node(a)?;
            let nb = self.node(b)?;
            if na.shape.len() != 2 || nb.shape.len() != 2 {
                return Err(format!(
                    "matmul expects 2D tensors, got {:?} and {:?}",
                    na.shape, nb.shape
                ));
            }
            let m = na.shape[0];
            let k = na.shape[1];
            if nb.shape[0] != k {
                return Err(format!(
                    "matmul inner dimension mismatch: {:?} x {:?}",
                    na.shape, nb.shape
                ));
            }
            let n = nb.shape[1];
            let out_n = m
                .checked_mul(n)
                .ok_or_else(|| format!("matmul output [{}, {}] overflows usize", m, n))?;
            let mut out = vec![0.0; out_n];
            for i in 0..m {
                let a_row = i * k;
                let c_row = i * n;
                for p in 0..k {
                    let av = na.data[a_row + p];
                    let b_row = p * n;
                    for j in 0..n {
                        out[c_row + j] += av * nb.data[b_row + j];
                    }
                }
            }
            (out, m, k, n, na.requires_grad || nb.requires_grad)
        };
        Ok(self.push_node(out, vec![m, n], req, Op::Matmul { a, b, m, k, n }))
    }

    /// Matrix multiplication with transposed right-hand side: `[M, K] x [N, K]^T -> [M, N]`.
    pub fn matmul_rhs_t(&mut self, a: VarId, b: VarId) -> Result<VarId, String> {
        let (out, m, k, n, req) = {
            let na = self.node(a)?;
            let nb = self.node(b)?;
            if na.shape.len() != 2 || nb.shape.len() != 2 {
                return Err(format!(
                    "matmul_rhs_t expects 2D tensors, got {:?} and {:?}",
                    na.shape, nb.shape
                ));
            }
            let m = na.shape[0];
            let k = na.shape[1];
            let n = nb.shape[0];
            if nb.shape[1] != k {
                return Err(format!(
                    "matmul_rhs_t inner dimension mismatch: {:?} x {:?}^T",
                    na.shape, nb.shape
                ));
            }
            let out_n = m
                .checked_mul(n)
                .ok_or_else(|| format!("matmul_rhs_t output [{}, {}] overflows usize", m, n))?;
            let mut out = vec![0.0; out_n];
            for i in 0..m {
                let a_row = &na.data[i * k..(i + 1) * k];
                let c_row = i * n;
                for j in 0..n {
                    let b_row = &nb.data[j * k..(j + 1) * k];
                    let mut acc = 0.0_f64;
                    for p in 0..k {
                        acc += (a_row[p] as f64) * (b_row[p] as f64);
                    }
                    out[c_row + j] = acc as f32;
                }
            }
            (out, m, k, n, na.requires_grad || nb.requires_grad)
        };
        Ok(self.push_node(out, vec![m, n], req, Op::MatmulRhsT { a, b, m, k, n }))
    }

    /// Reshape a variable without reordering its underlying flat data.
    pub fn reshape(&mut self, x: VarId, new_shape: Vec<usize>) -> Result<VarId, String> {
        let new_n = checked_numel(&new_shape)?;
        let (out, req) = {
            let nx = self.node(x)?;
            if nx.data.len() != new_n {
                return Err(format!(
                    "reshape: cannot reshape {:?} ({}) to {:?} ({})",
                    nx.shape,
                    nx.data.len(),
                    new_shape,
                    new_n
                ));
            }
            (nx.data.clone(), nx.requires_grad)
        };
        Ok(self.push_node(out, new_shape, req, Op::Reshape { x }))
    }

    /// Transpose a 2D variable `[M, N]` to `[N, M]`.
    pub fn transpose_2d(&mut self, x: VarId) -> Result<VarId, String> {
        let (out, rows, cols, req) = {
            let nx = self.node(x)?;
            if nx.shape.len() != 2 {
                return Err(format!(
                    "transpose_2d expects a 2D tensor, got {:?}",
                    nx.shape
                ));
            }
            let rows = nx.shape[0];
            let cols = nx.shape[1];
            let mut out = vec![0.0; nx.data.len()];
            for i in 0..rows {
                let src = i * cols;
                for j in 0..cols {
                    out[j * rows + i] = nx.data[src + j];
                }
            }
            (out, rows, cols, nx.requires_grad)
        };
        Ok(self.push_node(
            out,
            vec![cols, rows],
            req,
            Op::Transpose2d { x, rows, cols },
        ))
    }

    /// Slice columns `[col_start..col_start+col_len]` from a 2D variable `[M, N]`.
    pub fn slice_cols(
        &mut self,
        x: VarId,
        col_start: usize,
        col_len: usize,
    ) -> Result<VarId, String> {
        let (out, rows, total_cols, req) = {
            let nx = self.node(x)?;
            if nx.shape.len() != 2 {
                return Err(format!(
                    "slice_cols expects a 2D tensor, got {:?}",
                    nx.shape
                ));
            }
            let rows = nx.shape[0];
            let total_cols = nx.shape[1];
            let end = col_start
                .checked_add(col_len)
                .ok_or_else(|| "slice_cols range overflows usize".to_string())?;
            if end > total_cols {
                return Err(format!(
                    "slice_cols range {}..{} out of bounds for {} cols",
                    col_start, end, total_cols
                ));
            }
            let out_n = rows
                .checked_mul(col_len)
                .ok_or_else(|| "slice_cols output overflows usize".to_string())?;
            let mut out = Vec::with_capacity(out_n);
            for i in 0..rows {
                let base = i * total_cols;
                out.extend_from_slice(&nx.data[base + col_start..base + end]);
            }
            (out, rows, total_cols, nx.requires_grad)
        };
        Ok(self.push_node(
            out,
            vec![rows, col_len],
            req,
            Op::SliceCols {
                x,
                rows,
                total_cols,
                col_start,
                col_len,
            },
        ))
    }

    /// Tanh-approximate GELU activation.
    pub fn gelu_tanh(&mut self, x: VarId) -> Result<VarId, String> {
        let (out, shape, req) = {
            let nx = self.node(x)?;
            let out: Vec<f32> = nx.data.iter().map(|&v| gelu_tanh_scalar(v)).collect();
            (out, nx.shape.clone(), nx.requires_grad)
        };
        Ok(self.push_node(out, shape, req, Op::GeluTanh { x }))
    }

    /// SiLU (Swish) activation: `x * sigmoid(x)`.
    pub fn silu(&mut self, x: VarId) -> Result<VarId, String> {
        let (out, shape, req) = {
            let nx = self.node(x)?;
            let out: Vec<f32> = nx.data.iter().map(|&v| silu_scalar(v)).collect();
            (out, nx.shape.clone(), nx.requires_grad)
        };
        Ok(self.push_node(out, shape, req, Op::Silu { x }))
    }

    /// Layer normalization over the last dimension.
    pub fn layernorm(
        &mut self,
        x: VarId,
        weight: VarId,
        bias: VarId,
        eps: f32,
    ) -> Result<VarId, String> {
        if !eps.is_finite() || eps < 0.0 {
            return Err(format!("layernorm: invalid eps {}", eps));
        }
        let (out, shape, rows, cols, req) = {
            let nx = self.node(x)?;
            let nw = self.node(weight)?;
            let nb = self.node(bias)?;
            if nx.shape.is_empty() {
                return Err("layernorm expects rank >= 1".to_string());
            }
            let cols = *nx.shape.last().unwrap_or(&0);
            if cols == 0 {
                return Err("layernorm: normalized dimension must be > 0".to_string());
            }
            if nw.shape != [cols] || nb.shape != [cols] {
                return Err(format!(
                    "layernorm: weight {:?} and bias {:?} must have shape [{}]",
                    nw.shape, nb.shape, cols
                ));
            }
            let rows = nx.data.len() / cols;
            let mut out = vec![0.0; nx.data.len()];
            let eps_d = eps as f64;
            let inv_d = 1.0 / (cols as f64);
            for r in 0..rows {
                let base = r * cols;
                let row = &nx.data[base..base + cols];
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
                for j in 0..cols {
                    let x_hat = ((row[j] as f64) - mean) * inv_std;
                    out[base + j] = (x_hat * (nw.data[j] as f64) + (nb.data[j] as f64)) as f32;
                }
            }
            (
                out,
                nx.shape.clone(),
                rows,
                cols,
                nx.requires_grad || nw.requires_grad || nb.requires_grad,
            )
        };
        Ok(self.push_node(
            out,
            shape,
            req,
            Op::LayerNorm {
                x,
                weight,
                bias,
                rows,
                cols,
                eps,
            },
        ))
    }

    /// Affine RMS normalization over the last dimension: `(x / rms(x)) * weight`.
    pub fn rmsnorm(&mut self, x: VarId, weight: VarId, eps: f32) -> Result<VarId, String> {
        if !eps.is_finite() || eps < 0.0 {
            return Err(format!("rmsnorm: invalid eps {}", eps));
        }
        let (out, shape, rows, cols, req) = {
            let nx = self.node(x)?;
            let nw = self.node(weight)?;
            if nx.shape.is_empty() {
                return Err("rmsnorm expects rank >= 1".to_string());
            }
            let cols = *nx.shape.last().unwrap_or(&0);
            if cols == 0 {
                return Err("rmsnorm: normalized dimension must be > 0".to_string());
            }
            if nw.shape != [cols] {
                return Err(format!(
                    "rmsnorm: weight {:?} must have shape [{}]",
                    nw.shape, cols
                ));
            }
            let rows = nx.data.len() / cols;
            let mut out = vec![0.0; nx.data.len()];
            let eps_d = eps as f64;
            let inv_d = 1.0 / (cols as f64);
            for r in 0..rows {
                let base = r * cols;
                let row = &nx.data[base..base + cols];
                let mut sq_sum = 0.0_f64;
                for &v in row {
                    let vd = v as f64;
                    sq_sum += vd * vd;
                }
                let inv_rms = 1.0 / (sq_sum * inv_d + eps_d).sqrt();
                for j in 0..cols {
                    out[base + j] = ((row[j] as f64) * inv_rms * (nw.data[j] as f64)) as f32;
                }
            }
            (
                out,
                nx.shape.clone(),
                rows,
                cols,
                nx.requires_grad || nw.requires_grad,
            )
        };
        Ok(self.push_node(
            out,
            shape,
            req,
            Op::RmsNorm {
                x,
                weight,
                rows,
                cols,
                eps,
            },
        ))
    }

    /// Mean softmax cross-entropy loss over `[rows, vocab]` logits and `targets`.
    ///
    /// Negative targets are ignored (matching `ignore_index = -100` style masking). Returns a
    /// scalar node (`shape = []`).
    pub fn softmax_ce_mean(&mut self, logits: VarId, targets: &[i64]) -> Result<VarId, String> {
        let (loss, probs, rows, vocab, valid_count, req) = {
            let nl = self.node(logits)?;
            if nl.shape.len() != 2 {
                return Err(format!(
                    "softmax_ce_mean expects 2D [rows, vocab] logits, got {:?}",
                    nl.shape
                ));
            }
            let rows = nl.shape[0];
            let vocab = nl.shape[1];
            if vocab == 0 {
                return Err("softmax_ce_mean: vocab size must be > 0".to_string());
            }
            if targets.len() != rows {
                return Err(format!(
                    "softmax_ce_mean: targets len {} != rows {}",
                    targets.len(),
                    rows
                ));
            }
            let mut probs = vec![0.0_f32; nl.data.len()];
            let mut tmp = vec![0.0_f64; vocab];
            let mut loss_sum = 0.0_f64;
            let mut valid_count = 0usize;

            for (r, &target) in targets.iter().enumerate() {
                if target < 0 {
                    continue;
                }
                let t = target as usize;
                if t >= vocab {
                    return Err(format!(
                        "softmax_ce_mean: target {} out of bounds for vocab {}",
                        target, vocab
                    ));
                }
                let base = r * vocab;
                let row = &nl.data[base..base + vocab];
                let mut max_v = f64::NEG_INFINITY;
                for &v in row {
                    let vd = v as f64;
                    if vd > max_v {
                        max_v = vd;
                    }
                }
                let mut sum_e = 0.0_f64;
                for j in 0..vocab {
                    let e = ((row[j] as f64) - max_v).exp();
                    tmp[j] = e;
                    sum_e += e;
                }
                let inv_sum = 1.0 / sum_e;
                for j in 0..vocab {
                    probs[base + j] = (tmp[j] * inv_sum) as f32;
                }
                loss_sum += -(row[t] as f64 - max_v - sum_e.ln());
                valid_count += 1;
            }

            let loss = if valid_count == 0 {
                0.0_f32
            } else {
                (loss_sum / (valid_count as f64)) as f32
            };
            (loss, probs, rows, vocab, valid_count, nl.requires_grad)
        };
        Ok(self.push_node(
            vec![loss],
            Vec::new(),
            req,
            Op::SoftmaxCeMean {
                logits,
                targets: targets.to_vec(),
                probs,
                rows,
                vocab,
                valid_count,
            },
        ))
    }

    /// Differentiable row lookup from an embedding matrix `[vocab, dim]` -> `[ids.len(), dim]`.
    pub fn embedding_lookup(&mut self, table: VarId, ids: &[usize]) -> Result<VarId, String> {
        let (out, _vocab, dim, req) = {
            let nt = self.node(table)?;
            if nt.shape.len() != 2 {
                return Err(format!(
                    "embedding_lookup expects 2D [vocab, dim] table, got {:?}",
                    nt.shape
                ));
            }
            let vocab = nt.shape[0];
            let dim = nt.shape[1];
            let out_n = ids
                .len()
                .checked_mul(dim)
                .ok_or_else(|| "embedding_lookup output overflows usize".to_string())?;
            let mut out = Vec::with_capacity(out_n);
            for &id in ids {
                if id >= vocab {
                    return Err(format!(
                        "embedding_lookup: token id {} out of bounds for vocab {}",
                        id, vocab
                    ));
                }
                let start = id * dim;
                out.extend_from_slice(&nt.data[start..start + dim]);
            }
            (out, vocab, dim, nt.requires_grad)
        };
        Ok(self.push_node(
            out,
            vec![ids.len(), dim],
            req,
            Op::EmbeddingLookup {
                table,
                ids: ids.to_vec(),
                dim,
            },
        ))
    }

    /// Apply Rotary Position Embeddings (RoPE) on a 2D packed tensor `[seq_len, n_heads * head_dim]`.
    ///
    /// Uses HuggingFace/Qwen/Llama `rotate_half` pairing `(d, d + head_dim / 2)`. Set
    /// `scaling_factor == 1.0` for standard RoPE or pass Llama-3 scaling parameters otherwise.
    #[allow(clippy::too_many_arguments)]
    pub fn rope_2d(
        &mut self,
        x: VarId,
        seq_len: usize,
        n_heads: usize,
        head_dim: usize,
        base_theta: f32,
        pos_offset: usize,
        scaling_factor: f32,
        low_freq_factor: f32,
        high_freq_factor: f32,
        orig_max_pos: usize,
    ) -> Result<VarId, String> {
        if head_dim == 0 || head_dim % 2 != 0 {
            return Err(format!(
                "rope_2d: head_dim must be positive and even, got {}",
                head_dim
            ));
        }
        if n_heads == 0 {
            return Err("rope_2d: n_heads must be > 0".to_string());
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
            .ok_or_else(|| "rope_2d: n_heads * head_dim overflows usize".to_string())?;
        let (out, shape, req) = {
            let nx = self.node(x)?;
            if nx.shape != [seq_len, hidden] {
                return Err(format!(
                    "rope_2d: expected shape [{}, {}], got {:?}",
                    seq_len, hidden, nx.shape
                ));
            }
            let mut out = nx.data.clone();
            for t in 0..seq_len {
                let pos = (pos_offset + t) as f64;
                for h in 0..n_heads {
                    let base = (t * n_heads + h) * head_dim;
                    for (d, &freq) in inv_freqs.iter().enumerate() {
                        let angle = pos * (freq as f64);
                        let c = angle.cos() as f32;
                        let s = angle.sin() as f32;
                        let x1 = nx.data[base + d];
                        let x2 = nx.data[base + half + d];
                        out[base + d] = x1 * c - x2 * s;
                        out[base + half + d] = x1 * s + x2 * c;
                    }
                }
            }
            (out, nx.shape.clone(), nx.requires_grad)
        };
        Ok(self.push_node(
            out,
            shape,
            req,
            Op::Rope2d {
                x,
                seq_len,
                n_heads,
                head_dim,
                base_theta,
                pos_offset,
                scaling_factor,
                low_freq_factor,
                high_freq_factor,
                orig_max_pos,
            },
        ))
    }

    /// Differentiable causal self-attention on 2D packed token-major tensors.
    ///
    /// Expects `q: [T, n_heads * head_dim]` and `k, v: [T, n_kv_heads * head_dim]`, returning
    /// `[T, n_heads * head_dim]`. Supports single-head, multi-head (MHA), and grouped-query (GQA)
    /// attention.
    #[allow(clippy::too_many_arguments)]
    pub fn causal_self_attn(
        &mut self,
        q: VarId,
        k: VarId,
        v: VarId,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        scale: f32,
    ) -> Result<VarId, String> {
        if n_heads == 0 || n_kv_heads == 0 || head_dim == 0 {
            return Err(
                "causal_self_attn: n_heads, n_kv_heads, and head_dim must be > 0".to_string(),
            );
        }
        if n_heads % n_kv_heads != 0 {
            return Err(format!(
                "causal_self_attn: n_heads ({}) must be divisible by n_kv_heads ({})",
                n_heads, n_kv_heads
            ));
        }
        if !scale.is_finite() {
            return Err(format!("causal_self_attn: non-finite scale {}", scale));
        }
        let q_hidden = n_heads
            .checked_mul(head_dim)
            .ok_or_else(|| "causal_self_attn: q hidden size overflows usize".to_string())?;
        let kv_hidden = n_kv_heads
            .checked_mul(head_dim)
            .ok_or_else(|| "causal_self_attn: kv hidden size overflows usize".to_string())?;

        let (out, attn_probs, seq_len, req) = {
            let nq = self.node(q)?;
            let nk = self.node(k)?;
            let nv = self.node(v)?;
            if nq.shape.len() != 2 || nk.shape.len() != 2 || nv.shape.len() != 2 {
                return Err(format!(
                    "causal_self_attn expects 2D tensors, got q={:?}, k={:?}, v={:?}",
                    nq.shape, nk.shape, nv.shape
                ));
            }
            let seq_len = nq.shape[0];
            if nq.shape[1] != q_hidden
                || nk.shape != [seq_len, kv_hidden]
                || nv.shape != [seq_len, kv_hidden]
            {
                return Err(format!(
                    "causal_self_attn shape mismatch: q={:?}, k={:?}, v={:?}",
                    nq.shape, nk.shape, nv.shape
                ));
            }
            let prob_n = n_heads
                .checked_mul(seq_len)
                .and_then(|x| x.checked_mul(seq_len))
                .ok_or_else(|| "causal_self_attn: attention matrix overflows usize".to_string())?;
            let group = n_heads / n_kv_heads;
            let scale_d = scale as f64;
            let mut out = vec![0.0_f32; nq.data.len()];
            let mut attn_probs = vec![0.0_f32; prob_n];
            let mut scores = vec![0.0_f64; seq_len];

            for h in 0..n_heads {
                let kv_h = h / group;
                let q_col = h * head_dim;
                let kv_col = kv_h * head_dim;
                let ph_base = h * seq_len * seq_len;
                for i in 0..seq_len {
                    let q_slice = &nq.data[i * q_hidden + q_col..i * q_hidden + q_col + head_dim];
                    let mut max_s = f64::NEG_INFINITY;
                    for (j, slot) in scores.iter_mut().enumerate().take(i + 1) {
                        let k_slice =
                            &nk.data[j * kv_hidden + kv_col..j * kv_hidden + kv_col + head_dim];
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
                    for s in scores.iter_mut().take(i + 1) {
                        let e = (*s - max_s).exp();
                        *s = e;
                        sum_e += e;
                    }
                    let inv_sum = 1.0 / sum_e;
                    let p_row = ph_base + i * seq_len;
                    for (j, &e) in scores.iter().take(i + 1).enumerate() {
                        attn_probs[p_row + j] = (e * inv_sum) as f32;
                    }
                    let o_slice = &mut out[i * q_hidden + q_col..i * q_hidden + q_col + head_dim];
                    for (d, dst) in o_slice.iter_mut().enumerate().take(head_dim) {
                        let mut acc = 0.0_f64;
                        for j in 0..=i {
                            acc += (attn_probs[p_row + j] as f64)
                                * (nv.data[j * kv_hidden + kv_col + d] as f64);
                        }
                        *dst = acc as f32;
                    }
                }
            }
            (
                out,
                attn_probs,
                seq_len,
                nq.requires_grad || nk.requires_grad || nv.requires_grad,
            )
        };
        Ok(self.push_node(
            out,
            vec![seq_len, q_hidden],
            req,
            Op::CausalSelfAttn {
                q,
                k,
                v,
                seq_len,
                n_heads,
                n_kv_heads,
                head_dim,
                scale,
                attn_probs,
            },
        ))
    }

    /// Mean of all elements in `x`, returning a scalar node (`shape = []`).
    pub fn mean_all(&mut self, x: VarId) -> Result<VarId, String> {
        let (mean, count, req) = {
            let nx = self.node(x)?;
            let count = nx.data.len();
            if count == 0 {
                return Err("mean_all: cannot reduce empty tensor".to_string());
            }
            let mut sum = 0.0_f64;
            for &v in &nx.data {
                sum += v as f64;
            }
            ((sum / (count as f64)) as f32, count, nx.requires_grad)
        };
        Ok(self.push_node(vec![mean], Vec::new(), req, Op::MeanAll { x, count }))
    }

    /// Run reverse-mode autodiff from a scalar loss node.
    ///
    /// Gradients are written/accumulated **only** on nodes where `requires_grad || retains_grad`
    /// and the node is either a leaf or explicitly retained. Frozen base weights
    /// (`requires_grad == false && retains_grad == false`) never receive `.grad` allocations or
    /// transient pending buffers.
    ///
    /// Calling `backward` repeatedly without [`Tape::zero_grads`] accumulates gradients (`+=`).
    pub fn backward(&mut self, loss_id: VarId) -> Result<(), String> {
        {
            let loss = self.node(loss_id)?;
            if loss.data.len() != 1 {
                return Err(format!(
                    "backward expects a scalar output (numel == 1), got shape {:?} ({} elements)",
                    loss.shape,
                    loss.data.len()
                ));
            }
            if !loss.requires_grad && !loss.retains_grad {
                return Err("backward target does not require gradients".to_string());
            }
        }

        let n = loss_id.0 + 1;
        let mut pending: Vec<Option<Vec<f32>>> = vec![None; n];
        pending[loss_id.0] = Some(vec![1.0]);

        for idx in (0..n).rev() {
            let Some(gy) = pending[idx].take() else {
                continue;
            };

            // Read-only borrow of `self.nodes` paired with `&mut pending`.
            // Multi-input ops update one pending slot at a time so aliased inputs (e.g. add(x, x)
            // or self-attention with q == k == v) never trigger overlapping mutable borrows.
            let nodes = &self.nodes;
            match &nodes[idx].op {
                Op::Leaf | Op::Cleared => {}
                Op::Add { a, b } => {
                    add_slice_pending(&mut pending, nodes, *a, &gy)?;
                    add_slice_pending(&mut pending, nodes, *b, &gy)?;
                }
                Op::AddBias2d {
                    x,
                    bias,
                    rows,
                    cols,
                } => {
                    add_slice_pending(&mut pending, nodes, *x, &gy)?;
                    if let Some(db) = ensure_pending(&mut pending, nodes, *bias)? {
                        for j in 0..*cols {
                            let mut acc = 0.0_f64;
                            for i in 0..*rows {
                                acc += gy[i * *cols + j] as f64;
                            }
                            db[j] += acc as f32;
                        }
                    }
                }
                Op::Mul { a, b } => {
                    if let Some(da) = ensure_pending(&mut pending, nodes, *a)? {
                        let b_data = &nodes[b.0].data;
                        for (dst, (&g, &bv)) in da.iter_mut().zip(gy.iter().zip(b_data.iter())) {
                            *dst += g * bv;
                        }
                    }
                    if let Some(db) = ensure_pending(&mut pending, nodes, *b)? {
                        let a_data = &nodes[a.0].data;
                        for (dst, (&g, &av)) in db.iter_mut().zip(gy.iter().zip(a_data.iter())) {
                            *dst += g * av;
                        }
                    }
                }
                Op::Scale { x, factor } => {
                    if let Some(dx) = ensure_pending(&mut pending, nodes, *x)? {
                        let f = *factor;
                        for (dst, &g) in dx.iter_mut().zip(gy.iter()) {
                            *dst += g * f;
                        }
                    }
                }
                Op::Matmul {
                    a,
                    b,
                    m,
                    k,
                    n: cols,
                } => {
                    let (m, k, cols) = (*m, *k, *cols);
                    if let Some(da) = ensure_pending(&mut pending, nodes, *a)? {
                        let b_data = &nodes[b.0].data;
                        for i in 0..m {
                            let gy_row = i * cols;
                            let da_row = i * k;
                            for p in 0..k {
                                let b_row = p * cols;
                                let mut acc = 0.0_f64;
                                for j in 0..cols {
                                    acc += (gy[gy_row + j] as f64) * (b_data[b_row + j] as f64);
                                }
                                da[da_row + p] += acc as f32;
                            }
                        }
                    }
                    if let Some(db) = ensure_pending(&mut pending, nodes, *b)? {
                        let a_data = &nodes[a.0].data;
                        for p in 0..k {
                            let db_row = p * cols;
                            for j in 0..cols {
                                let mut acc = 0.0_f64;
                                for i in 0..m {
                                    acc += (a_data[i * k + p] as f64) * (gy[i * cols + j] as f64);
                                }
                                db[db_row + j] += acc as f32;
                            }
                        }
                    }
                }
                Op::MatmulRhsT {
                    a,
                    b,
                    m,
                    k,
                    n: cols,
                } => {
                    let (m, k, cols) = (*m, *k, *cols);
                    if let Some(da) = ensure_pending(&mut pending, nodes, *a)? {
                        let b_data = &nodes[b.0].data;
                        for i in 0..m {
                            let gy_row = i * cols;
                            let da_row = i * k;
                            for p in 0..k {
                                let mut acc = 0.0_f64;
                                for j in 0..cols {
                                    acc += (gy[gy_row + j] as f64) * (b_data[j * k + p] as f64);
                                }
                                da[da_row + p] += acc as f32;
                            }
                        }
                    }
                    if let Some(db) = ensure_pending(&mut pending, nodes, *b)? {
                        let a_data = &nodes[a.0].data;
                        for j in 0..cols {
                            let db_row = j * k;
                            for p in 0..k {
                                let mut acc = 0.0_f64;
                                for i in 0..m {
                                    acc += (gy[i * cols + j] as f64) * (a_data[i * k + p] as f64);
                                }
                                db[db_row + p] += acc as f32;
                            }
                        }
                    }
                }
                Op::Reshape { x } => {
                    add_slice_pending(&mut pending, nodes, *x, &gy)?;
                }
                Op::Transpose2d { x, rows, cols } => {
                    if let Some(dx) = ensure_pending(&mut pending, nodes, *x)? {
                        for i in 0..*rows {
                            let dx_row = i * *cols;
                            for j in 0..*cols {
                                dx[dx_row + j] += gy[j * *rows + i];
                            }
                        }
                    }
                }
                Op::SliceCols {
                    x,
                    rows,
                    total_cols,
                    col_start,
                    col_len,
                } => {
                    if let Some(dx) = ensure_pending(&mut pending, nodes, *x)? {
                        for i in 0..*rows {
                            let dx_base = i * *total_cols + *col_start;
                            let gy_base = i * *col_len;
                            for j in 0..*col_len {
                                dx[dx_base + j] += gy[gy_base + j];
                            }
                        }
                    }
                }
                Op::GeluTanh { x } => {
                    if let Some(dx) = ensure_pending(&mut pending, nodes, *x)? {
                        let x_data = &nodes[x.0].data;
                        for (dst, (&g, &xv)) in dx.iter_mut().zip(gy.iter().zip(x_data.iter())) {
                            let xd = xv as f64;
                            let u = SQRT_2_OVER_PI * (xd + GELU_TANH_COEFF * xd * xd * xd);
                            let t = u.tanh();
                            let du = SQRT_2_OVER_PI * (1.0 + 3.0 * GELU_TANH_COEFF * xd * xd);
                            let dy = 0.5 * (1.0 + t) + 0.5 * xd * (1.0 - t * t) * du;
                            *dst += ((g as f64) * dy) as f32;
                        }
                    }
                }
                Op::Silu { x } => {
                    if let Some(dx) = ensure_pending(&mut pending, nodes, *x)? {
                        let x_data = &nodes[x.0].data;
                        for (dst, (&g, &xv)) in dx.iter_mut().zip(gy.iter().zip(x_data.iter())) {
                            let xd = xv as f64;
                            let s = sigmoid_f64(xd);
                            let dy = s * (1.0 + xd * (1.0 - s));
                            *dst += ((g as f64) * dy) as f32;
                        }
                    }
                }
                Op::LayerNorm {
                    x,
                    weight,
                    bias,
                    rows,
                    cols,
                    eps,
                } => {
                    let (rows, cols) = (*rows, *cols);
                    let need_x = needs_grad(nodes, *x);
                    let need_w = needs_grad(nodes, *weight);
                    let need_b = needs_grad(nodes, *bias);
                    let x_data = &nodes[x.0].data;
                    let w_data = &nodes[weight.0].data;
                    let eps_d = *eps as f64;
                    let inv_d = 1.0 / (cols as f64);

                    let mut dx_buf = if need_x {
                        vec![0.0_f32; x_data.len()]
                    } else {
                        Vec::new()
                    };
                    let mut dw_buf = if need_w {
                        vec![0.0_f64; cols]
                    } else {
                        Vec::new()
                    };
                    let mut db_buf = if need_b {
                        vec![0.0_f64; cols]
                    } else {
                        Vec::new()
                    };
                    let mut x_hat = vec![0.0_f64; cols];
                    let mut dx_hat = vec![0.0_f64; cols];

                    for r in 0..rows {
                        let base = r * cols;
                        let row = &x_data[base..base + cols];
                        let gy_row = &gy[base..base + cols];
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

                        let mut sum_dxh = 0.0_f64;
                        let mut sum_dxh_xh = 0.0_f64;
                        for j in 0..cols {
                            let xh = ((row[j] as f64) - mean) * inv_std;
                            let g = gy_row[j] as f64;
                            x_hat[j] = xh;
                            if need_w {
                                dw_buf[j] += g * xh;
                            }
                            if need_b {
                                db_buf[j] += g;
                            }
                            if need_x {
                                let dxh = g * (w_data[j] as f64);
                                dx_hat[j] = dxh;
                                sum_dxh += dxh;
                                sum_dxh_xh += dxh * xh;
                            }
                        }
                        if need_x {
                            let mean_dxh = sum_dxh * inv_d;
                            let mean_dxh_xh = sum_dxh_xh * inv_d;
                            for j in 0..cols {
                                dx_buf[base + j] = (inv_std
                                    * (dx_hat[j] - mean_dxh - x_hat[j] * mean_dxh_xh))
                                    as f32;
                            }
                        }
                    }

                    if need_x {
                        add_slice_pending(&mut pending, nodes, *x, &dx_buf)?;
                    }
                    if need_w {
                        add_f64_slice_pending(&mut pending, nodes, *weight, &dw_buf)?;
                    }
                    if need_b {
                        add_f64_slice_pending(&mut pending, nodes, *bias, &db_buf)?;
                    }
                }
                Op::RmsNorm {
                    x,
                    weight,
                    rows,
                    cols,
                    eps,
                } => {
                    let (rows, cols) = (*rows, *cols);
                    let need_x = needs_grad(nodes, *x);
                    let need_w = needs_grad(nodes, *weight);
                    let x_data = &nodes[x.0].data;
                    let w_data = &nodes[weight.0].data;
                    let eps_d = *eps as f64;
                    let inv_d = 1.0 / (cols as f64);

                    let mut dx_buf = if need_x {
                        vec![0.0_f32; x_data.len()]
                    } else {
                        Vec::new()
                    };
                    let mut dw_buf = if need_w {
                        vec![0.0_f64; cols]
                    } else {
                        Vec::new()
                    };
                    let mut x_hat = vec![0.0_f64; cols];
                    let mut dx_hat = vec![0.0_f64; cols];

                    for r in 0..rows {
                        let base = r * cols;
                        let row = &x_data[base..base + cols];
                        let gy_row = &gy[base..base + cols];
                        let mut sq_sum = 0.0_f64;
                        for &v in row {
                            let vd = v as f64;
                            sq_sum += vd * vd;
                        }
                        let inv_rms = 1.0 / (sq_sum * inv_d + eps_d).sqrt();

                        let mut sum_dxh_xh = 0.0_f64;
                        for j in 0..cols {
                            let xh = (row[j] as f64) * inv_rms;
                            let g = gy_row[j] as f64;
                            x_hat[j] = xh;
                            if need_w {
                                dw_buf[j] += g * xh;
                            }
                            if need_x {
                                let dxh = g * (w_data[j] as f64);
                                dx_hat[j] = dxh;
                                sum_dxh_xh += dxh * xh;
                            }
                        }
                        if need_x {
                            let mean_dxh_xh = sum_dxh_xh * inv_d;
                            for j in 0..cols {
                                dx_buf[base + j] =
                                    (inv_rms * (dx_hat[j] - x_hat[j] * mean_dxh_xh)) as f32;
                            }
                        }
                    }

                    if need_x {
                        add_slice_pending(&mut pending, nodes, *x, &dx_buf)?;
                    }
                    if need_w {
                        add_f64_slice_pending(&mut pending, nodes, *weight, &dw_buf)?;
                    }
                }
                Op::SoftmaxCeMean {
                    logits,
                    targets,
                    probs,
                    rows,
                    vocab,
                    valid_count,
                } => {
                    if *valid_count > 0 {
                        if let Some(dl) = ensure_pending(&mut pending, nodes, *logits)? {
                            let scale_g = (gy[0] as f64) / (*valid_count as f64);
                            for (r, &target) in targets.iter().enumerate().take(*rows) {
                                if target < 0 {
                                    continue;
                                }
                                let t = target as usize;
                                let base = r * *vocab;
                                for j in 0..*vocab {
                                    let one_hot = if j == t { 1.0_f64 } else { 0.0_f64 };
                                    dl[base + j] +=
                                        (scale_g * ((probs[base + j] as f64) - one_hot)) as f32;
                                }
                            }
                        }
                    }
                }
                Op::EmbeddingLookup { table, ids, dim } => {
                    if let Some(dt) = ensure_pending(&mut pending, nodes, *table)? {
                        let d = *dim;
                        for (t, &id) in ids.iter().enumerate() {
                            let dst_base = id * d;
                            let src_base = t * d;
                            for j in 0..d {
                                dt[dst_base + j] += gy[src_base + j];
                            }
                        }
                    }
                }
                Op::Rope2d {
                    x,
                    seq_len,
                    n_heads,
                    head_dim,
                    base_theta,
                    pos_offset,
                    scaling_factor,
                    low_freq_factor,
                    high_freq_factor,
                    orig_max_pos,
                } => {
                    if let Some(dx) = ensure_pending(&mut pending, nodes, *x)? {
                        let half = *head_dim / 2;
                        let mut inv_freqs = Vec::with_capacity(half);
                        for d in 0..half {
                            inv_freqs.push(rope_inv_frequency(
                                d,
                                *head_dim,
                                *base_theta,
                                *scaling_factor,
                                *low_freq_factor,
                                *high_freq_factor,
                                *orig_max_pos,
                            )?);
                        }
                        for t in 0..*seq_len {
                            let pos = (*pos_offset + t) as f64;
                            for h in 0..*n_heads {
                                let base = (t * *n_heads + h) * *head_dim;
                                for (d, &freq) in inv_freqs.iter().enumerate() {
                                    let angle = pos * (freq as f64);
                                    let c = angle.cos() as f32;
                                    let s = angle.sin() as f32;
                                    let g1 = gy[base + d];
                                    let g2 = gy[base + half + d];
                                    dx[base + d] += g1 * c + g2 * s;
                                    dx[base + half + d] += -g1 * s + g2 * c;
                                }
                            }
                        }
                    }
                }
                Op::CausalSelfAttn {
                    q,
                    k,
                    v,
                    seq_len,
                    n_heads,
                    n_kv_heads,
                    head_dim,
                    scale,
                    attn_probs,
                } => {
                    let need_q = needs_grad(nodes, *q);
                    let need_k = needs_grad(nodes, *k);
                    let need_v = needs_grad(nodes, *v);
                    if need_q || need_k || need_v {
                        let (seq_len, n_heads, n_kv_heads, head_dim) =
                            (*seq_len, *n_heads, *n_kv_heads, *head_dim);
                        let q_hidden = n_heads * head_dim;
                        let kv_hidden = n_kv_heads * head_dim;
                        let group = n_heads / n_kv_heads;
                        let scale_d = *scale as f64;

                        let q_data = &nodes[q.0].data;
                        let k_data = &nodes[k.0].data;
                        let v_data = &nodes[v.0].data;

                        let mut dq_buf = if need_q {
                            vec![0.0_f64; q_data.len()]
                        } else {
                            Vec::new()
                        };
                        let mut dk_buf = if need_k {
                            vec![0.0_f64; k_data.len()]
                        } else {
                            Vec::new()
                        };
                        let mut dv_buf = if need_v {
                            vec![0.0_f64; v_data.len()]
                        } else {
                            Vec::new()
                        };
                        let mut dp = vec![0.0_f64; seq_len];

                        for h in 0..n_heads {
                            let kv_h = h / group;
                            let q_col = h * head_dim;
                            let kv_col = kv_h * head_dim;
                            let ph_base = h * seq_len * seq_len;
                            for i in 0..seq_len {
                                let p_row = ph_base + i * seq_len;
                                let gy_base = i * q_hidden + q_col;
                                let mut dot = 0.0_f64;
                                for j in 0..=i {
                                    let kv_base = j * kv_hidden + kv_col;
                                    let p = attn_probs[p_row + j] as f64;
                                    let mut acc = 0.0_f64;
                                    for d in 0..head_dim {
                                        let g = gy[gy_base + d] as f64;
                                        acc += g * (v_data[kv_base + d] as f64);
                                        if need_v {
                                            dv_buf[kv_base + d] += p * g;
                                        }
                                    }
                                    dp[j] = acc;
                                    dot += p * acc;
                                }
                                if need_q || need_k {
                                    let q_base = i * q_hidden + q_col;
                                    for j in 0..=i {
                                        let kv_base = j * kv_hidden + kv_col;
                                        let p = attn_probs[p_row + j] as f64;
                                        let ds = scale_d * p * (dp[j] - dot);
                                        for d in 0..head_dim {
                                            if need_q {
                                                dq_buf[q_base + d] +=
                                                    ds * (k_data[kv_base + d] as f64);
                                            }
                                            if need_k {
                                                dk_buf[kv_base + d] +=
                                                    ds * (q_data[q_base + d] as f64);
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        if need_q {
                            add_f64_slice_pending(&mut pending, nodes, *q, &dq_buf)?;
                        }
                        if need_k {
                            add_f64_slice_pending(&mut pending, nodes, *k, &dk_buf)?;
                        }
                        if need_v {
                            add_f64_slice_pending(&mut pending, nodes, *v, &dv_buf)?;
                        }
                    }
                }
                Op::MeanAll { x, count } => {
                    if let Some(dx) = ensure_pending(&mut pending, nodes, *x)? {
                        let g = (gy[0] as f64) / (*count as f64);
                        for dst in dx.iter_mut() {
                            *dst += g as f32;
                        }
                    }
                }
            }

            // Write back / accumulate `.grad` ONLY on leaves or explicitly retained nodes with
            // `requires_grad || retains_grad`. Frozen base weights never receive allocations.
            let node = &mut self.nodes[idx];
            if node.retains_grad || (node.requires_grad && node.is_leaf) {
                if let Some(ref mut existing) = node.grad {
                    if existing.len() != gy.len() {
                        return Err(format!(
                            "gradient shape mismatch on VarId({}): {} vs {}",
                            idx,
                            existing.len(),
                            gy.len()
                        ));
                    }
                    for (dst, src) in existing.iter_mut().zip(gy.iter()) {
                        *dst += *src;
                    }
                } else {
                    node.grad = Some(gy);
                }
            }
        }

        Ok(())
    }
}

fn needs_grad(nodes: &[Node], target: VarId) -> bool {
    nodes
        .get(target.0)
        .is_some_and(|n| n.requires_grad || n.retains_grad)
}

fn ensure_pending<'a>(
    pending: &'a mut [Option<Vec<f32>>],
    nodes: &[Node],
    target: VarId,
) -> Result<Option<&'a mut [f32]>, String> {
    if !needs_grad(nodes, target) {
        return Ok(None);
    }
    if target.0 >= pending.len() {
        return Err(format!(
            "tape invariant violated: target VarId({}) >= current node",
            target.0
        ));
    }
    let expected_len = nodes[target.0].data.len();
    let slot = pending[target.0].get_or_insert_with(|| vec![0.0_f32; expected_len]);
    Ok(Some(slot.as_mut_slice()))
}

fn add_slice_pending(
    pending: &mut [Option<Vec<f32>>],
    nodes: &[Node],
    target: VarId,
    contrib: &[f32],
) -> Result<(), String> {
    if let Some(dst) = ensure_pending(pending, nodes, target)? {
        for (d, &s) in dst.iter_mut().zip(contrib.iter()) {
            *d += s;
        }
    }
    Ok(())
}

fn add_f64_slice_pending(
    pending: &mut [Option<Vec<f32>>],
    nodes: &[Node],
    target: VarId,
    contrib: &[f64],
) -> Result<(), String> {
    if let Some(dst) = ensure_pending(pending, nodes, target)? {
        for (d, &s) in dst.iter_mut().zip(contrib.iter()) {
            *d += s as f32;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_fd_close(label: &str, analytic: f32, numeric: f32) {
        let tol = 1e-5_f32 + 1e-4_f32 * numeric.abs();
        let err = (analytic - numeric).abs();
        assert!(
            err <= tol,
            "{}: analytic={}, numeric={}, err={} > tol={}",
            label,
            analytic,
            numeric,
            err,
            tol
        );
    }

    fn check_fd<F>(label: &str, vals: &[f32], h: f32, analytic: &[f32], mut eval: F)
    where
        F: FnMut(&[f32]) -> f32,
    {
        assert_eq!(vals.len(), analytic.len());
        let mut buf = vals.to_vec();
        for i in 0..vals.len() {
            let orig = buf[i];
            let xp = orig + h;
            let xm = orig - h;
            buf[i] = xp;
            let fp = eval(&buf);
            buf[i] = xm;
            let fm = eval(&buf);
            buf[i] = orig;
            let num = (fp - fm) / (xp - xm);
            assert_fd_close(&format!("{}[{}]", label, i), analytic[i], num);
        }
    }

    fn weighted_mean(tape: &mut Tape, y: VarId, weights: &[f32]) -> f32 {
        let w = tape
            .param(weights.to_vec(), tape.shape(y).unwrap().to_vec(), false)
            .unwrap();
        let prod = tape.mul(y, w).unwrap();
        let loss = tape.mean_all(prod).unwrap();
        tape.data(loss).unwrap()[0]
    }

    #[test]
    fn fd_matmul_and_matmul_rhs_t_and_bias() {
        let a_vals = vec![0.3, -0.4, 0.5, -0.2, 0.6, 0.1];
        let b_vals = vec![-0.5, 0.2, 0.7, -0.3, 0.4, -0.6];
        let bias_vals = vec![0.1, -0.2];
        let up = vec![0.4, -0.7, 0.3, 0.5];

        let mut tape = Tape::new();
        let a = tape.param(a_vals.clone(), vec![2, 3], true).unwrap();
        let b = tape.param(b_vals.clone(), vec![3, 2], true).unwrap();
        let bias = tape.param(bias_vals.clone(), vec![2], true).unwrap();
        let w = tape.param(up.clone(), vec![2, 2], false).unwrap();
        let mm = tape.matmul(a, b).unwrap();
        let yb = tape.add_bias_2d(mm, bias).unwrap();
        let prod = tape.mul(yb, w).unwrap();
        let loss = tape.mean_all(prod).unwrap();
        tape.backward(loss).unwrap();

        let da = tape.grad(a).unwrap().to_vec();
        let db = tape.grad(b).unwrap().to_vec();
        let dbias = tape.grad(bias).unwrap().to_vec();

        check_fd("matmul.a", &a_vals, 5e-3, &da, |v| {
            let mut t = Tape::new();
            let ta = t.param(v.to_vec(), vec![2, 3], false).unwrap();
            let tb = t.param(b_vals.clone(), vec![3, 2], false).unwrap();
            let tbi = t.param(bias_vals.clone(), vec![2], false).unwrap();
            let y = t.matmul(ta, tb).unwrap();
            let yb = t.add_bias_2d(y, tbi).unwrap();
            weighted_mean(&mut t, yb, &up)
        });
        check_fd("matmul.b", &b_vals, 5e-3, &db, |v| {
            let mut t = Tape::new();
            let ta = t.param(a_vals.clone(), vec![2, 3], false).unwrap();
            let tb = t.param(v.to_vec(), vec![3, 2], false).unwrap();
            let tbi = t.param(bias_vals.clone(), vec![2], false).unwrap();
            let y = t.matmul(ta, tb).unwrap();
            let yb = t.add_bias_2d(y, tbi).unwrap();
            weighted_mean(&mut t, yb, &up)
        });
        check_fd("add_bias_2d.bias", &bias_vals, 5e-3, &dbias, |v| {
            let mut t = Tape::new();
            let ta = t.param(a_vals.clone(), vec![2, 3], false).unwrap();
            let tb = t.param(b_vals.clone(), vec![3, 2], false).unwrap();
            let tbi = t.param(v.to_vec(), vec![2], false).unwrap();
            let y = t.matmul(ta, tb).unwrap();
            let yb = t.add_bias_2d(y, tbi).unwrap();
            weighted_mean(&mut t, yb, &up)
        });

        // matmul_rhs_t: [2, 3] x [2, 3]^T -> [2, 2]
        let mut tape2 = Tape::new();
        let a2 = tape2.param(a_vals.clone(), vec![2, 3], true).unwrap();
        let b2 = tape2.param(b_vals.clone(), vec![2, 3], true).unwrap();
        let w2 = tape2.param(up.clone(), vec![2, 2], false).unwrap();
        let y2 = tape2.matmul_rhs_t(a2, b2).unwrap();
        let m2 = tape2.mul(y2, w2).unwrap();
        let loss2 = tape2.mean_all(m2).unwrap();
        tape2.backward(loss2).unwrap();
        let da2 = tape2.grad(a2).unwrap().to_vec();
        let db2 = tape2.grad(b2).unwrap().to_vec();

        check_fd("matmul_rhs_t.a", &a_vals, 5e-3, &da2, |v| {
            let mut t = Tape::new();
            let ta = t.param(v.to_vec(), vec![2, 3], false).unwrap();
            let tb = t.param(b_vals.clone(), vec![2, 3], false).unwrap();
            let y = t.matmul_rhs_t(ta, tb).unwrap();
            weighted_mean(&mut t, y, &up)
        });
        check_fd("matmul_rhs_t.b", &b_vals, 5e-3, &db2, |v| {
            let mut t = Tape::new();
            let ta = t.param(a_vals.clone(), vec![2, 3], false).unwrap();
            let tb = t.param(v.to_vec(), vec![2, 3], false).unwrap();
            let y = t.matmul_rhs_t(ta, tb).unwrap();
            weighted_mean(&mut t, y, &up)
        });
    }

    #[test]
    fn fd_activations_and_norms() {
        let x_vals = vec![-0.7, -0.1, 0.2, 0.6, -0.3, 0.5];
        let up = vec![0.3, -0.5, 0.4, 0.2, -0.6, 0.7];

        // GELU
        let mut tg = Tape::new();
        let xg = tg.param(x_vals.clone(), vec![2, 3], true).unwrap();
        let wg = tg.param(up.clone(), vec![2, 3], false).unwrap();
        let yg = tg.gelu_tanh(xg).unwrap();
        let mg = tg.mul(yg, wg).unwrap();
        let lg = tg.mean_all(mg).unwrap();
        tg.backward(lg).unwrap();
        let dxg = tg.grad(xg).unwrap().to_vec();
        check_fd("gelu_tanh", &x_vals, 3e-3, &dxg, |v| {
            let mut t = Tape::new();
            let tx = t.param(v.to_vec(), vec![2, 3], false).unwrap();
            let y = t.gelu_tanh(tx).unwrap();
            weighted_mean(&mut t, y, &up)
        });

        // SiLU
        let mut ts = Tape::new();
        let xs = ts.param(x_vals.clone(), vec![2, 3], true).unwrap();
        let ws = ts.param(up.clone(), vec![2, 3], false).unwrap();
        let ys = ts.silu(xs).unwrap();
        let ms = ts.mul(ys, ws).unwrap();
        let ls = ts.mean_all(ms).unwrap();
        ts.backward(ls).unwrap();
        let dxs = ts.grad(xs).unwrap().to_vec();
        check_fd("silu", &x_vals, 3e-3, &dxs, |v| {
            let mut t = Tape::new();
            let tx = t.param(v.to_vec(), vec![2, 3], false).unwrap();
            let y = t.silu(tx).unwrap();
            weighted_mean(&mut t, y, &up)
        });

        // LayerNorm
        let ln_w = vec![0.8, -0.5, 1.1];
        let ln_b = vec![0.1, 0.2, -0.3];
        let mut tl = Tape::new();
        let xl = tl.param(x_vals.clone(), vec![2, 3], true).unwrap();
        let wl = tl.param(ln_w.clone(), vec![3], true).unwrap();
        let bl = tl.param(ln_b.clone(), vec![3], true).unwrap();
        let ul = tl.param(up.clone(), vec![2, 3], false).unwrap();
        let yl = tl.layernorm(xl, wl, bl, 1e-4).unwrap();
        let ml = tl.mul(yl, ul).unwrap();
        let ll = tl.mean_all(ml).unwrap();
        tl.backward(ll).unwrap();
        let dxl = tl.grad(xl).unwrap().to_vec();
        let dwl = tl.grad(wl).unwrap().to_vec();
        let dbl = tl.grad(bl).unwrap().to_vec();

        check_fd("layernorm.x", &x_vals, 3e-3, &dxl, |v| {
            let mut t = Tape::new();
            let tx = t.param(v.to_vec(), vec![2, 3], false).unwrap();
            let tw = t.param(ln_w.clone(), vec![3], false).unwrap();
            let tb = t.param(ln_b.clone(), vec![3], false).unwrap();
            let y = t.layernorm(tx, tw, tb, 1e-4).unwrap();
            weighted_mean(&mut t, y, &up)
        });
        check_fd("layernorm.w", &ln_w, 3e-3, &dwl, |v| {
            let mut t = Tape::new();
            let tx = t.param(x_vals.clone(), vec![2, 3], false).unwrap();
            let tw = t.param(v.to_vec(), vec![3], false).unwrap();
            let tb = t.param(ln_b.clone(), vec![3], false).unwrap();
            let y = t.layernorm(tx, tw, tb, 1e-4).unwrap();
            weighted_mean(&mut t, y, &up)
        });
        check_fd("layernorm.b", &ln_b, 3e-3, &dbl, |v| {
            let mut t = Tape::new();
            let tx = t.param(x_vals.clone(), vec![2, 3], false).unwrap();
            let tw = t.param(ln_w.clone(), vec![3], false).unwrap();
            let tb = t.param(v.to_vec(), vec![3], false).unwrap();
            let y = t.layernorm(tx, tw, tb, 1e-4).unwrap();
            weighted_mean(&mut t, y, &up)
        });

        // RMSNorm
        let mut tr = Tape::new();
        let xr = tr.param(x_vals.clone(), vec![2, 3], true).unwrap();
        let wr = tr.param(ln_w.clone(), vec![3], true).unwrap();
        let ur = tr.param(up.clone(), vec![2, 3], false).unwrap();
        let yr = tr.rmsnorm(xr, wr, 1e-4).unwrap();
        let mr = tr.mul(yr, ur).unwrap();
        let lr = tr.mean_all(mr).unwrap();
        tr.backward(lr).unwrap();
        let dxr = tr.grad(xr).unwrap().to_vec();
        let dwr = tr.grad(wr).unwrap().to_vec();

        check_fd("rmsnorm.x", &x_vals, 3e-3, &dxr, |v| {
            let mut t = Tape::new();
            let tx = t.param(v.to_vec(), vec![2, 3], false).unwrap();
            let tw = t.param(ln_w.clone(), vec![3], false).unwrap();
            let y = t.rmsnorm(tx, tw, 1e-4).unwrap();
            weighted_mean(&mut t, y, &up)
        });
        check_fd("rmsnorm.w", &ln_w, 3e-3, &dwr, |v| {
            let mut t = Tape::new();
            let tx = t.param(x_vals.clone(), vec![2, 3], false).unwrap();
            let tw = t.param(v.to_vec(), vec![3], false).unwrap();
            let y = t.rmsnorm(tx, tw, 1e-4).unwrap();
            weighted_mean(&mut t, y, &up)
        });
    }

    #[test]
    fn fd_embedding_lookup_rope_and_softmax_ce() {
        // Embedding lookup with duplicate token id (verifies accumulation).
        let emb_vals = vec![0.1, -0.2, 0.3, 0.4, -0.5, 0.6, -0.1, 0.2, -0.3];
        let ids = vec![2, 0, 2, 1];
        let up = vec![
            0.3, -0.4, 0.5, 0.2, 0.6, -0.1, -0.3, 0.4, 0.2, 0.1, -0.5, 0.7,
        ];

        let mut te = Tape::new();
        let table = te.param(emb_vals.clone(), vec![3, 3], true).unwrap();
        let we = te.param(up.clone(), vec![4, 3], false).unwrap();
        let emb = te.embedding_lookup(table, &ids).unwrap();
        let me = te.mul(emb, we).unwrap();
        let le = te.mean_all(me).unwrap();
        te.backward(le).unwrap();
        let dtable = te.grad(table).unwrap().to_vec();
        check_fd("embedding_lookup", &emb_vals, 5e-3, &dtable, |v| {
            let mut t = Tape::new();
            let tbl = t.param(v.to_vec(), vec![3, 3], false).unwrap();
            let y = t.embedding_lookup(tbl, &ids).unwrap();
            weighted_mean(&mut t, y, &up)
        });

        // RoPE 2D (Llama-3 scaling)
        let rx_vals = vec![0.2, -0.3, 0.4, -0.1, 0.5, 0.2, -0.6, 0.3];
        let rup = vec![0.3, 0.1, -0.4, 0.5, -0.2, 0.6, 0.2, -0.3];
        let mut tr = Tape::new();
        let rx = tr.param(rx_vals.clone(), vec![2, 4], true).unwrap();
        let rw = tr.param(rup.clone(), vec![2, 4], false).unwrap();
        let ry = tr
            .rope_2d(rx, 2, 1, 4, 500_000.0, 3, 8.0, 1.0, 4.0, 8192)
            .unwrap();
        let mr = tr.mul(ry, rw).unwrap();
        let lr = tr.mean_all(mr).unwrap();
        tr.backward(lr).unwrap();
        let drx = tr.grad(rx).unwrap().to_vec();
        check_fd("rope_2d", &rx_vals, 5e-3, &drx, |v| {
            let mut t = Tape::new();
            let x = t.param(v.to_vec(), vec![2, 4], false).unwrap();
            let y = t
                .rope_2d(x, 2, 1, 4, 500_000.0, 3, 8.0, 1.0, 4.0, 8192)
                .unwrap();
            weighted_mean(&mut t, y, &rup)
        });

        // Softmax CE with an ignored target.
        let logits_vals = vec![
            0.2, -0.3, 0.5, 0.1, 0.4, 0.2, -0.1, -0.2, -0.3, 0.6, 0.1, 0.0,
        ];
        let targets = vec![2_i64, -100, 1];
        let mut tc = Tape::new();
        let logits = tc.param(logits_vals.clone(), vec![3, 4], true).unwrap();
        let lc = tc.softmax_ce_mean(logits, &targets).unwrap();
        tc.backward(lc).unwrap();
        let dl = tc.grad(logits).unwrap().to_vec();
        check_fd("softmax_ce_mean", &logits_vals, 1e-2, &dl, |v| {
            let mut t = Tape::new();
            let lg = t.param(v.to_vec(), vec![3, 4], false).unwrap();
            let l = t.softmax_ce_mean(lg, &targets).unwrap();
            t.data(l).unwrap()[0]
        });
    }

    #[test]
    fn fd_causal_self_attn_gqa_and_aliasing() {
        // GQA: T=3, n_heads=2, n_kv_heads=1, head_dim=2
        let q_vals = vec![
            0.2, -0.3, 0.4, 0.1, -0.5, 0.2, 0.3, -0.4, 0.1, 0.6, -0.2, 0.5,
        ];
        let k_vals = vec![-0.4, 0.3, 0.2, 0.5, -0.1, -0.3];
        let v_vals = vec![0.5, -0.2, -0.3, 0.4, 0.2, 0.6];
        let up = vec![
            0.3, -0.2, 0.1, 0.4, -0.5, 0.3, 0.2, -0.1, 0.4, 0.2, -0.3, 0.5,
        ];
        let scale = 1.0 / 2.0_f32.sqrt();

        let mut tape = Tape::new();
        let q = tape.param(q_vals.clone(), vec![3, 4], true).unwrap();
        let k = tape.param(k_vals.clone(), vec![3, 2], true).unwrap();
        let v = tape.param(v_vals.clone(), vec![3, 2], true).unwrap();
        let w = tape.param(up.clone(), vec![3, 4], false).unwrap();
        let out = tape.causal_self_attn(q, k, v, 2, 1, 2, scale).unwrap();
        let m = tape.mul(out, w).unwrap();
        let loss = tape.mean_all(m).unwrap();
        tape.backward(loss).unwrap();

        let dq = tape.grad(q).unwrap().to_vec();
        let dk = tape.grad(k).unwrap().to_vec();
        let dv = tape.grad(v).unwrap().to_vec();

        check_fd("attn.q", &q_vals, 3e-3, &dq, |vals| {
            let mut t = Tape::new();
            let tq = t.param(vals.to_vec(), vec![3, 4], false).unwrap();
            let tk = t.param(k_vals.clone(), vec![3, 2], false).unwrap();
            let tv = t.param(v_vals.clone(), vec![3, 2], false).unwrap();
            let y = t.causal_self_attn(tq, tk, tv, 2, 1, 2, scale).unwrap();
            weighted_mean(&mut t, y, &up)
        });
        check_fd("attn.k", &k_vals, 3e-3, &dk, |vals| {
            let mut t = Tape::new();
            let tq = t.param(q_vals.clone(), vec![3, 4], false).unwrap();
            let tk = t.param(vals.to_vec(), vec![3, 2], false).unwrap();
            let tv = t.param(v_vals.clone(), vec![3, 2], false).unwrap();
            let y = t.causal_self_attn(tq, tk, tv, 2, 1, 2, scale).unwrap();
            weighted_mean(&mut t, y, &up)
        });
        check_fd("attn.v", &v_vals, 3e-3, &dv, |vals| {
            let mut t = Tape::new();
            let tq = t.param(q_vals.clone(), vec![3, 4], false).unwrap();
            let tk = t.param(k_vals.clone(), vec![3, 2], false).unwrap();
            let tv = t.param(vals.to_vec(), vec![3, 2], false).unwrap();
            let y = t.causal_self_attn(tq, tk, tv, 2, 1, 2, scale).unwrap();
            weighted_mean(&mut t, y, &up)
        });

        // Aliased MHA self-attention: q == k == v.
        let s_vals = vec![0.1, -0.2, 0.3, 0.4, -0.5, 0.2];
        let sup = vec![0.2, -0.4, 0.5, 0.1, -0.3, 0.6];
        let mut ta = Tape::new();
        let x = ta.param(s_vals.clone(), vec![3, 2], true).unwrap();
        let sw = ta.param(sup.clone(), vec![3, 2], false).unwrap();
        let ao = ta.causal_self_attn(x, x, x, 1, 1, 2, scale).unwrap();
        let ma = ta.mul(ao, sw).unwrap();
        let al = ta.mean_all(ma).unwrap();
        ta.backward(al).unwrap();
        let dx = ta.grad(x).unwrap().to_vec();
        check_fd("attn_aliased", &s_vals, 3e-3, &dx, |vals| {
            let mut t = Tape::new();
            let tx = t.param(vals.to_vec(), vec![3, 2], false).unwrap();
            let y = t.causal_self_attn(tx, tx, tx, 1, 1, 2, scale).unwrap();
            weighted_mean(&mut t, y, &sup)
        });
    }

    #[test]
    fn frozen_base_weights_never_allocate_grad_and_repeated_backward_accumulates() {
        let mut tape = Tape::new();
        let x = tape
            .param(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2], true)
            .unwrap();
        let w_frozen = tape
            .param(vec![0.5, -0.5, 1.0, 0.25], vec![2, 2], false)
            .unwrap();
        let lora_a = tape
            .param(vec![0.1, 0.2, -0.1, 0.3], vec![2, 2], true)
            .unwrap();
        let lora_b = tape
            .param(vec![0.4, -0.2, 0.3, 0.1], vec![2, 2], true)
            .unwrap();

        let base = tape.matmul(x, w_frozen).unwrap();
        let ab = tape.matmul(lora_a, lora_b).unwrap();
        let delta = tape.matmul(x, ab).unwrap();
        let y = tape.add(base, delta).unwrap();
        let loss = tape.mean_all(y).unwrap();

        tape.backward(loss).unwrap();
        assert!(
            tape.grad(w_frozen).is_none(),
            "frozen base weight must keep grad == None"
        );
        assert!(
            tape.grad(base).is_none(),
            "non-retained intermediate must keep grad == None"
        );
        assert!(
            tape.grad(y).is_none(),
            "non-retained intermediate must keep grad == None"
        );

        let g1_a = tape.grad(lora_a).unwrap().to_vec();
        let g1_b = tape.grad(lora_b).unwrap().to_vec();
        let g1_x = tape.grad(x).unwrap().to_vec();

        // Repeated backward must accumulate (+=) instead of overwriting.
        tape.backward(loss).unwrap();
        assert!(tape.grad(w_frozen).is_none());
        let g2_a = tape.grad(lora_a).unwrap();
        let g2_b = tape.grad(lora_b).unwrap();
        let g2_x = tape.grad(x).unwrap();
        for i in 0..4 {
            assert!((g2_a[i] - 2.0 * g1_a[i]).abs() <= 1e-6);
            assert!((g2_b[i] - 2.0 * g1_b[i]).abs() <= 1e-6);
            assert!((g2_x[i] - 2.0 * g1_x[i]).abs() <= 1e-6);
        }

        // Retains-grad intermediate receives a gradient while frozen leaf still stays None.
        tape.zero_grads();
        assert!(tape.grad(lora_a).is_none());
        tape.set_retains_grad(y, true).unwrap();
        tape.backward(loss).unwrap();
        assert!(tape.grad(w_frozen).is_none());
        assert!(tape.grad(y).is_some());

        // with_no_grad disables graph recording and restores flag afterwards.
        let before = tape.is_grad_enabled();
        let out_ng = tape.with_no_grad(|t| t.matmul(x, w_frozen).unwrap());
        assert_eq!(tape.is_grad_enabled(), before);
        assert!(tape.backward(out_ng).is_err());

        // clear_non_leaf truncates trailing activations while preserving leaf handles.
        tape.clear_non_leaf();
        assert_eq!(tape.len(), 4);
        assert_eq!(tape.data(lora_a).unwrap().len(), 4);
    }

    #[test]
    fn transpose_reshape_slice_cols_and_scale_backward() {
        let vals = vec![0.2, -0.3, 0.4, 0.5, -0.1, 0.6];
        let up = vec![0.3, -0.4, 0.2, 0.7];
        let mut tape = Tape::new();
        let x = tape.param(vals.clone(), vec![2, 3], true).unwrap();
        let s = tape.slice_cols(x, 1, 2).unwrap();
        let tr = tape.transpose_2d(s).unwrap();
        let rs = tape.reshape(tr, vec![4]).unwrap();
        let sc = tape.scale(rs, 1.5).unwrap();
        let w = tape.param(up.clone(), vec![4], false).unwrap();
        let m = tape.mul(sc, w).unwrap();
        let loss = tape.mean_all(m).unwrap();
        tape.backward(loss).unwrap();
        let dx = tape.grad(x).unwrap().to_vec();

        check_fd("slice_transpose_reshape_scale", &vals, 5e-3, &dx, |v| {
            let mut t = Tape::new();
            let tx = t.param(v.to_vec(), vec![2, 3], false).unwrap();
            let ts = t.slice_cols(tx, 1, 2).unwrap();
            let ttr = t.transpose_2d(ts).unwrap();
            let trs = t.reshape(ttr, vec![4]).unwrap();
            let tsc = t.scale(trs, 1.5).unwrap();
            weighted_mean(&mut t, tsc, &up)
        });
    }
}
