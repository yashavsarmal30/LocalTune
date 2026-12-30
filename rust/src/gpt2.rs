// SPDX-License-Identifier: Apache-2.0
//! Pure-Rust GPT-2 SFT LoRA model and trainer built on [`crate::autograd::Tape`].

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

use crate::autograd::{Tape, VarId};
use crate::journal::TensorSnapshot;
use crate::json_lite::{parse_json_strict, JsonValue};
use crate::losses::log_prob_sum_masked;
use crate::optim::Adam;
use crate::safetensors::{load_model_tensors, LoadedTensor};
use crate::sha256::Sha256;
use crate::tensor::Tensor;

const MAX_CONFIG_BYTES: u64 = 1024 * 1024;
const DEFAULT_LAYER_NORM_EPS: f32 = 1e-5;

/// Architectural configuration for a GPT-2 causal language model.
#[derive(Debug, Clone, PartialEq)]
pub struct Gpt2Config {
    /// Vocabulary size (`vocab_size`).
    pub vocab_size: usize,
    /// Transformer hidden dimension (`n_embd` or `hidden_size`).
    pub hidden_size: usize,
    /// Number of decoder blocks (`n_layer` or `num_hidden_layers`).
    pub num_hidden_layers: usize,
    /// Number of attention heads (`n_head` or `num_attention_heads`).
    pub num_attention_heads: usize,
    /// Maximum context length (`n_positions`, `n_ctx`, or `max_position_embeddings`).
    pub max_position_embeddings: usize,
    /// LayerNorm epsilon (`layer_norm_epsilon` or `layer_norm_eps`).
    pub layer_norm_eps: f32,
}

impl Gpt2Config {
    /// Validate internal architectural invariants.
    pub fn validate(&self) -> Result<(), String> {
        if self.vocab_size == 0
            || self.hidden_size == 0
            || self.num_hidden_layers == 0
            || self.num_attention_heads == 0
            || self.max_position_embeddings == 0
        {
            return Err("gpt2 config dimensions must all be positive".to_string());
        }
        if self.hidden_size % self.num_attention_heads != 0 {
            return Err(format!(
                "gpt2 hidden_size ({}) must be divisible by num_attention_heads ({})",
                self.hidden_size, self.num_attention_heads
            ));
        }
        if !self.layer_norm_eps.is_finite() || self.layer_norm_eps <= 0.0 {
            return Err(format!(
                "gpt2 invalid layer_norm_eps {}",
                self.layer_norm_eps
            ));
        }
        Ok(())
    }

    /// Parse and validate `config.json` from a local GPT-2 model directory.
    pub fn from_model_dir(model_dir: &Path) -> Result<Self, String> {
        let dir_meta = fs::symlink_metadata(model_dir)
            .map_err(|_| "model directory does not exist".to_string())?;
        if !dir_meta.file_type().is_dir() {
            return Err("model path must be a non-symlink directory".to_string());
        }
        let cfg_path = model_dir.join("config.json");
        let cfg_meta =
            fs::symlink_metadata(&cfg_path).map_err(|_| "config.json is missing".to_string())?;
        if !cfg_meta.file_type().is_file() || cfg_meta.len() > MAX_CONFIG_BYTES {
            return Err("config.json must be a regular file within size limit".to_string());
        }
        let cfg_text =
            fs::read_to_string(&cfg_path).map_err(|_| "failed reading config.json".to_string())?;
        let doc = parse_json_strict(&cfg_text, 16)
            .map_err(|c| format!("invalid config.json: {}", c.as_str()))?;
        let obj = doc
            .as_object()
            .ok_or_else(|| "config.json root must be an object".to_string())?;

        if let Some(mt) = obj
            .get("model_type")
            .and_then(JsonValue::as_str)
            .filter(|mt| !mt.eq_ignore_ascii_case("gpt2"))
        {
            return Err(format!("expected gpt2 model_type, got '{mt}'"));
        }

        let vocab_size = required_usize(obj, &["vocab_size"])?;
        let hidden_size = required_usize(obj, &["n_embd", "hidden_size"])?;
        let num_hidden_layers = required_usize(obj, &["n_layer", "num_hidden_layers"])?;
        let num_attention_heads = required_usize(obj, &["n_head", "num_attention_heads"])?;
        let max_position_embeddings =
            required_usize(obj, &["n_positions", "n_ctx", "max_position_embeddings"])?;
        let layer_norm_eps = match obj
            .get("layer_norm_epsilon")
            .or_else(|| obj.get("layer_norm_eps"))
        {
            Some(v) => v
                .as_f64()
                .ok_or_else(|| "layer_norm_eps must be a finite number".to_string())?
                as f32,
            None => DEFAULT_LAYER_NORM_EPS,
        };

        let cfg = Self {
            vocab_size,
            hidden_size,
            num_hidden_layers,
            num_attention_heads,
            max_position_embeddings,
            layer_norm_eps,
        };
        cfg.validate()?;
        Ok(cfg)
    }
}

fn required_usize(obj: &BTreeMap<String, JsonValue>, keys: &[&str]) -> Result<usize, String> {
    for &key in keys {
        if let Some(val) = obj.get(key) {
            let n = val
                .as_u64()
                .filter(|&v| v > 0)
                .ok_or_else(|| format!("config field '{key}' must be a positive integer"))?;
            return usize::try_from(n)
                .map_err(|_| format!("config field '{key}' exceeds platform usize"));
        }
    }
    Err(format!("config.json missing required field '{}'", keys[0]))
}

/// LoRA adapter hyperparameters attached to GPT-2 attention projections
/// (split Q/K/V slices on `attn.qkv` plus `attn.proj`, matching C++ `GPT2Model`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LoraConfig {
    /// Bottleneck adapter rank (`> 0`).
    pub rank: usize,
    /// Scaling numerator (`scaling = alpha / rank`).
    pub alpha: f32,
    /// Deterministic RNG seed used to initialize `lora_A` weights.
    pub seed: u64,
}

impl Default for LoraConfig {
    fn default() -> Self {
        Self {
            rank: 8,
            alpha: 16.0,
            seed: 42,
        }
    }
}

impl LoraConfig {
    /// Validate LoRA configuration parameters.
    pub fn validate(&self) -> Result<f32, String> {
        if self.rank == 0 {
            return Err("lora rank must be positive".to_string());
        }
        if !self.alpha.is_finite() || self.alpha <= 0.0 {
            return Err(format!(
                "lora alpha must be finite and > 0, got {}",
                self.alpha
            ));
        }
        let scaling = self.alpha / (self.rank as f32);
        if !scaling.is_finite() || scaling <= 0.0 {
            return Err("lora scaling must be finite and positive".to_string());
        }
        Ok(scaling)
    }
}

struct LoraPair {
    a: VarId,
    b: VarId,
}

struct Gpt2LayerWeights {
    ln_1_w: VarId,
    ln_1_b: VarId,
    c_attn_w: VarId,
    c_attn_b: VarId,
    q_lora: LoraPair,
    k_lora: LoraPair,
    v_lora: LoraPair,
    c_proj_w: VarId,
    c_proj_b: VarId,
    proj_lora: LoraPair,
    ln_2_w: VarId,
    ln_2_b: VarId,
    mlp_fc_w: VarId,
    mlp_fc_b: VarId,
    mlp_proj_w: VarId,
    mlp_proj_b: VarId,
}

struct Gpt2Weights {
    wte: VarId,
    wpe: VarId,
    layers: Vec<Gpt2LayerWeights>,
    ln_f_w: VarId,
    ln_f_b: VarId,
}

fn mix_seed(base: u64, layer_idx: usize, slot: u64) -> u64 {
    let mut z = base
        .wrapping_add((layer_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
        .wrapping_add(slot.wrapping_mul(0xBF58_476D_1CE4_E5B9));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn load_frozen_tensor(
    tape: &mut Tape,
    tensors: &BTreeMap<String, LoadedTensor>,
    frozen_params: &mut BTreeMap<String, VarId>,
    name: &str,
    expected_shape: &[usize],
) -> Result<VarId, String> {
    let t = tensors
        .get(name)
        .ok_or_else(|| format!("missing GPT-2 tensor '{name}'"))?;
    if t.shape != expected_shape {
        return Err(format!(
            "tensor '{name}' shape {:?} does not match expected {:?}",
            t.shape, expected_shape
        ));
    }
    if t.data.iter().any(|v| !v.is_finite()) {
        return Err(format!("tensor '{name}' contains non-finite value"));
    }
    let id = tape.param(t.data.clone(), t.shape.clone(), false)?;
    frozen_params.insert(name.to_string(), id);
    Ok(id)
}

fn init_lora_pair(
    tape: &mut Tape,
    lora_params: &mut BTreeMap<String, VarId>,
    prefix: &str,
    in_dim: usize,
    out_dim: usize,
    rank: usize,
    seed: u64,
) -> Result<LoraPair, String> {
    let std = 1.0_f32 / (in_dim as f32).sqrt();
    let a_tensor = Tensor::randn_seeded(vec![in_dim, rank], seed, std)?;
    let a = tape.param(a_tensor.data, a_tensor.shape, true)?;
    let b_numel = rank
        .checked_mul(out_dim)
        .ok_or_else(|| format!("LoRA B shape [{rank}, {out_dim}] overflows usize"))?;
    let b = tape.param(vec![0.0_f32; b_numel], vec![rank, out_dim], true)?;
    lora_params.insert(format!("{prefix}.lora_A.weight"), a);
    lora_params.insert(format!("{prefix}.lora_B.weight"), b);
    Ok(LoraPair { a, b })
}

fn apply_lora_delta(
    tape: &mut Tape,
    x: VarId,
    base: VarId,
    lora: &LoraPair,
    scaling: f32,
) -> Result<VarId, String> {
    let a = tape.matmul(x, lora.a)?;
    let ab = tape.matmul(a, lora.b)?;
    let delta = tape.scale(ab, scaling)?;
    tape.add(base, delta)
}

fn forward_hidden_on_tape(
    tape: &mut Tape,
    cfg: &Gpt2Config,
    weights: &Gpt2Weights,
    lora_scaling: f32,
    input_ids: &[usize],
) -> Result<VarId, String> {
    if input_ids.is_empty() {
        return Err("forward_logits: input_ids must not be empty".to_string());
    }
    if input_ids.len() > cfg.max_position_embeddings {
        return Err(format!(
            "forward_logits: sequence length {} exceeds max_position_embeddings {}",
            input_ids.len(),
            cfg.max_position_embeddings
        ));
    }

    let hidden = cfg.hidden_size;
    let n_heads = cfg.num_attention_heads;
    let head_dim = hidden / n_heads;
    let attn_scale = 1.0_f32 / (head_dim as f32).sqrt();
    let pos_ids: Vec<usize> = (0..input_ids.len()).collect();

    let tok_emb = tape.embedding_lookup(weights.wte, input_ids)?;
    let pos_emb = tape.embedding_lookup(weights.wpe, &pos_ids)?;
    let mut h = tape.add(tok_emb, pos_emb)?;

    for layer in &weights.layers {
        let ln1 = tape.layernorm(h, layer.ln_1_w, layer.ln_1_b, cfg.layer_norm_eps)?;
        let qkv_base = tape.matmul(ln1, layer.c_attn_w)?;
        let qkv_base_b = tape.add_bias_2d(qkv_base, layer.c_attn_b)?;

        let q_base = tape.slice_cols(qkv_base_b, 0, hidden)?;
        let k_base = tape.slice_cols(qkv_base_b, hidden, hidden)?;
        let v_base = tape.slice_cols(qkv_base_b, 2 * hidden, hidden)?;

        let q = apply_lora_delta(tape, ln1, q_base, &layer.q_lora, lora_scaling)?;
        let k = apply_lora_delta(tape, ln1, k_base, &layer.k_lora, lora_scaling)?;
        let v = apply_lora_delta(tape, ln1, v_base, &layer.v_lora, lora_scaling)?;
        let attn_out = tape.causal_self_attn(q, k, v, n_heads, n_heads, head_dim, attn_scale)?;

        let proj_base = tape.matmul(attn_out, layer.c_proj_w)?;
        let proj_base_b = tape.add_bias_2d(proj_base, layer.c_proj_b)?;
        let proj = apply_lora_delta(tape, attn_out, proj_base_b, &layer.proj_lora, lora_scaling)?;
        h = tape.add(h, proj)?;

        let ln2 = tape.layernorm(h, layer.ln_2_w, layer.ln_2_b, cfg.layer_norm_eps)?;
        let fc = tape.matmul(ln2, layer.mlp_fc_w)?;
        let fc_b = tape.add_bias_2d(fc, layer.mlp_fc_b)?;
        let act = tape.gelu_tanh(fc_b)?;
        let mlp_out = tape.matmul(act, layer.mlp_proj_w)?;
        let mlp_out_b = tape.add_bias_2d(mlp_out, layer.mlp_proj_b)?;
        h = tape.add(h, mlp_out_b)?;
    }

    tape.layernorm(h, weights.ln_f_w, weights.ln_f_b, cfg.layer_norm_eps)
}

fn forward_logits_on_tape(
    tape: &mut Tape,
    cfg: &Gpt2Config,
    weights: &Gpt2Weights,
    lora_scaling: f32,
    input_ids: &[usize],
) -> Result<VarId, String> {
    let ln_f = forward_hidden_on_tape(tape, cfg, weights, lora_scaling, input_ids)?;
    tape.matmul_rhs_t(ln_f, weights.wte)
}

fn compute_d_hidden(
    wte: &[f32],
    d_logits: &[f32],
    seq_len: usize,
    vocab: usize,
    hidden: usize,
    coeff: f32,
) -> Result<Vec<f32>, String> {
    if !coeff.is_finite() {
        return Err(format!("non-finite upstream gradient coefficient {coeff}"));
    }
    let expected = seq_len
        .checked_mul(vocab)
        .ok_or_else(|| "d_logits size overflow".to_string())?;
    if d_logits.len() != expected {
        return Err(format!(
            "d_logits length {} != seq_len ({seq_len}) * vocab ({vocab})",
            d_logits.len()
        ));
    }
    let out_len = seq_len
        .checked_mul(hidden)
        .ok_or_else(|| "d_hidden size overflow".to_string())?;
    let mut d_hidden_f64 = vec![0.0_f64; out_len];
    let coeff_d = f64::from(coeff);
    for t in 0..seq_len {
        let g_row = &d_logits[t * vocab..(t + 1) * vocab];
        let out_row = &mut d_hidden_f64[t * hidden..(t + 1) * hidden];
        for (v, &raw_g) in g_row.iter().enumerate() {
            let g = f64::from(raw_g) * coeff_d;
            if !g.is_finite() {
                return Err("non-finite weighted logit gradient".to_string());
            }
            if g == 0.0 {
                continue;
            }
            let w_row = &wte[v * hidden..(v + 1) * hidden];
            for (dst, &w) in out_row.iter_mut().zip(w_row.iter()) {
                *dst += g * f64::from(w);
            }
        }
    }
    let d_hidden: Vec<f32> = d_hidden_f64.into_iter().map(|v| v as f32).collect();
    if d_hidden.iter().any(|v| !v.is_finite()) {
        return Err("non-finite hidden gradient".to_string());
    }
    Ok(d_hidden)
}

/// Frozen GPT-2 base model with trainable LoRA adapters matching C++ `GPT2Model` keys:
/// split Q/K/V slices (`blocks.{i}.attn.qkv.{0,1,2}.lora_{A,B}.weight`) and attention output
/// projection (`blocks.{i}.attn.proj.lora_{A,B}.weight`), with `lora_A` shaped `[C, r]` and
/// `lora_B` shaped `[r, C]`.
///
/// Base tensors live inside the internal [`Tape`] with `requires_grad = false`; only LoRA
/// adapter matrices receive gradients and optimizer updates.
pub struct Gpt2Model {
    cfg: Gpt2Config,
    lora_cfg: LoraConfig,
    lora_scaling: f32,
    tape: Tape,
    weights: Gpt2Weights,
    frozen_params: BTreeMap<String, VarId>,
    lora_params: BTreeMap<String, VarId>,
    d_hidden_scratch: BTreeMap<usize, VarId>,
}

impl Gpt2Model {
    /// Load a GPT-2 SafeTensors model directory and attach freshly initialized LoRA adapters.
    pub fn from_model_dir(
        model_dir: &Path,
        lora: LoraConfig,
        max_total_bytes: u64,
    ) -> Result<Self, String> {
        let cfg = Gpt2Config::from_model_dir(model_dir)?;
        let tensors = load_model_tensors(model_dir, max_total_bytes)?;
        Self::from_tensors(cfg, &tensors, lora)
    }

    /// Build a [`Gpt2Model`] from pre-decoded SafeTensors weights in LocalTune `[in, out]` layout.
    pub fn from_tensors(
        cfg: Gpt2Config,
        tensors: &BTreeMap<String, LoadedTensor>,
        lora: LoraConfig,
    ) -> Result<Self, String> {
        cfg.validate()?;
        let lora_scaling = lora.validate()?;
        let hidden = cfg.hidden_size;
        let qkv_dim = hidden
            .checked_mul(3)
            .ok_or_else(|| "gpt2 3 * hidden_size overflows usize".to_string())?;

        let mut tape = Tape::new();
        let mut frozen_params = BTreeMap::new();
        let mut lora_params = BTreeMap::new();

        let wte = load_frozen_tensor(
            &mut tape,
            tensors,
            &mut frozen_params,
            "wte.weight",
            &[cfg.vocab_size, hidden],
        )?;
        let wpe = load_frozen_tensor(
            &mut tape,
            tensors,
            &mut frozen_params,
            "wpe.weight",
            &[cfg.max_position_embeddings, hidden],
        )?;

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            let prefix = format!("h.{i}");
            let ln_1_w = load_frozen_tensor(
                &mut tape,
                tensors,
                &mut frozen_params,
                &format!("{prefix}.ln_1.weight"),
                &[hidden],
            )?;
            let ln_1_b = load_frozen_tensor(
                &mut tape,
                tensors,
                &mut frozen_params,
                &format!("{prefix}.ln_1.bias"),
                &[hidden],
            )?;
            let c_attn_name = format!("{prefix}.attn.c_attn");
            let c_attn_w = load_frozen_tensor(
                &mut tape,
                tensors,
                &mut frozen_params,
                &format!("{c_attn_name}.weight"),
                &[hidden, qkv_dim],
            )?;
            let c_attn_b = load_frozen_tensor(
                &mut tape,
                tensors,
                &mut frozen_params,
                &format!("{c_attn_name}.bias"),
                &[qkv_dim],
            )?;
            let q_lora = init_lora_pair(
                &mut tape,
                &mut lora_params,
                &format!("blocks.{i}.attn.qkv.0"),
                hidden,
                hidden,
                lora.rank,
                mix_seed(lora.seed, i, 1),
            )?;
            let k_lora = init_lora_pair(
                &mut tape,
                &mut lora_params,
                &format!("blocks.{i}.attn.qkv.1"),
                hidden,
                hidden,
                lora.rank,
                mix_seed(lora.seed, i, 2),
            )?;
            let v_lora = init_lora_pair(
                &mut tape,
                &mut lora_params,
                &format!("blocks.{i}.attn.qkv.2"),
                hidden,
                hidden,
                lora.rank,
                mix_seed(lora.seed, i, 3),
            )?;

            let c_proj_name = format!("{prefix}.attn.c_proj");
            let c_proj_w = load_frozen_tensor(
                &mut tape,
                tensors,
                &mut frozen_params,
                &format!("{c_proj_name}.weight"),
                &[hidden, hidden],
            )?;
            let c_proj_b = load_frozen_tensor(
                &mut tape,
                tensors,
                &mut frozen_params,
                &format!("{c_proj_name}.bias"),
                &[hidden],
            )?;
            let proj_lora = init_lora_pair(
                &mut tape,
                &mut lora_params,
                &format!("blocks.{i}.attn.proj"),
                hidden,
                hidden,
                lora.rank,
                mix_seed(lora.seed, i, 4),
            )?;

            let ln_2_w = load_frozen_tensor(
                &mut tape,
                tensors,
                &mut frozen_params,
                &format!("{prefix}.ln_2.weight"),
                &[hidden],
            )?;
            let ln_2_b = load_frozen_tensor(
                &mut tape,
                tensors,
                &mut frozen_params,
                &format!("{prefix}.ln_2.bias"),
                &[hidden],
            )?;

            let fc_w_name = format!("{prefix}.mlp.c_fc.weight");
            let fc_tensor = tensors
                .get(&fc_w_name)
                .ok_or_else(|| format!("missing GPT-2 tensor '{fc_w_name}'"))?;
            if fc_tensor.shape.len() != 2 || fc_tensor.shape[0] != hidden || fc_tensor.shape[1] == 0
            {
                return Err(format!(
                    "tensor '{fc_w_name}' shape {:?} must be [{hidden}, inter > 0]",
                    fc_tensor.shape
                ));
            }
            let inter = fc_tensor.shape[1];
            let mlp_fc_w = load_frozen_tensor(
                &mut tape,
                tensors,
                &mut frozen_params,
                &fc_w_name,
                &[hidden, inter],
            )?;
            let mlp_fc_b = load_frozen_tensor(
                &mut tape,
                tensors,
                &mut frozen_params,
                &format!("{prefix}.mlp.c_fc.bias"),
                &[inter],
            )?;
            let mlp_proj_w = load_frozen_tensor(
                &mut tape,
                tensors,
                &mut frozen_params,
                &format!("{prefix}.mlp.c_proj.weight"),
                &[inter, hidden],
            )?;
            let mlp_proj_b = load_frozen_tensor(
                &mut tape,
                tensors,
                &mut frozen_params,
                &format!("{prefix}.mlp.c_proj.bias"),
                &[hidden],
            )?;

            layers.push(Gpt2LayerWeights {
                ln_1_w,
                ln_1_b,
                c_attn_w,
                c_attn_b,
                q_lora,
                k_lora,
                v_lora,
                c_proj_w,
                c_proj_b,
                proj_lora,
                ln_2_w,
                ln_2_b,
                mlp_fc_w,
                mlp_fc_b,
                mlp_proj_w,
                mlp_proj_b,
            });
        }

        let ln_f_w = load_frozen_tensor(
            &mut tape,
            tensors,
            &mut frozen_params,
            "ln_f.weight",
            &[hidden],
        )?;
        let ln_f_b = load_frozen_tensor(
            &mut tape,
            tensors,
            &mut frozen_params,
            "ln_f.bias",
            &[hidden],
        )?;

        Ok(Self {
            cfg,
            lora_cfg: lora,
            lora_scaling,
            tape,
            weights: Gpt2Weights {
                wte,
                wpe,
                layers,
                ln_f_w,
                ln_f_b,
            },
            frozen_params,
            lora_params,
            d_hidden_scratch: BTreeMap::new(),
        })
    }

    /// Borrow the model architecture configuration.
    pub fn config(&self) -> &Gpt2Config {
        &self.cfg
    }

    /// Return the LoRA configuration.
    pub fn lora_config(&self) -> LoraConfig {
        self.lora_cfg
    }

    /// Return the effective LoRA scaling factor (`alpha / rank`).
    pub fn lora_scaling(&self) -> f32 {
        self.lora_scaling
    }

    /// Borrow the underlying [`Tape`] for read-only inspection of tensors or logits.
    pub fn tape(&self) -> &Tape {
        &self.tape
    }

    /// Reset all accumulated gradients stored on the internal [`Tape`].
    pub fn zero_grads(&mut self) {
        self.tape.zero_grads();
    }

    /// Release all non-leaf activations from the internal [`Tape`].
    pub fn clear_non_leaf(&mut self) {
        self.tape.clear_non_leaf();
    }

    fn ensure_d_hidden_scratch(&mut self, seq_len: usize) -> Result<VarId, String> {
        if let Some(&id) = self.d_hidden_scratch.get(&seq_len) {
            return Ok(id);
        }
        let numel = seq_len
            .checked_mul(self.cfg.hidden_size)
            .ok_or_else(|| "d_hidden scratch size overflow".to_string())?;
        let id = self.tape.param(
            vec![0.0_f32; numel],
            vec![seq_len, self.cfg.hidden_size],
            false,
        )?;
        self.d_hidden_scratch.insert(seq_len, id);
        Ok(id)
    }

    fn backward_hidden_with_d_hidden(
        &mut self,
        hidden_id: VarId,
        g_const: VarId,
        d_hidden: &[f32],
    ) -> Result<(), String> {
        if d_hidden.iter().all(|&v| v == 0.0) {
            return Ok(());
        }
        self.tape.mutate_leaf_data(g_const, |dst| {
            dst.copy_from_slice(d_hidden);
        })?;
        let count = d_hidden.len();
        let prod = self.tape.mul(hidden_id, g_const)?;
        let mean = self.tape.mean_all(prod)?;
        let surrogate = self.tape.scale(mean, count as f32)?;
        self.tape.backward(surrogate)
    }

    /// Evaluate masked summed sequence log-probability under `with_no_grad`, clearing all
    /// non-leaf activations afterward.
    pub fn eval_logp_sum_no_grad(
        &mut self,
        input_ids: &[usize],
        targets: &[i64],
        ignore_index: i64,
    ) -> Result<f32, String> {
        let vocab = self.cfg.vocab_size;
        let res = self.tape.with_no_grad(|tape| {
            let logits = forward_logits_on_tape(
                tape,
                &self.cfg,
                &self.weights,
                self.lora_scaling,
                input_ids,
            )?;
            let logits_data = tape.data(logits)?;
            let (logp, _) = log_prob_sum_masked(logits_data, targets, vocab, ignore_index)?;
            if !logp.is_finite() {
                return Err(format!(
                    "eval_logp_sum: non-finite log-probability sum {logp}"
                ));
            }
            Ok(logp)
        });
        self.tape.clear_non_leaf();
        res
    }

    /// Evaluate masked summed sequence log-probability of the frozen base model by temporarily
    /// zeroing all `lora_B.weight` matrices under `with_no_grad` and restoring them on every path.
    pub fn eval_logp_sum_no_lora(
        &mut self,
        input_ids: &[usize],
        targets: &[i64],
        ignore_index: i64,
    ) -> Result<f32, String> {
        let b_ids: Vec<VarId> = self
            .lora_params
            .iter()
            .filter(|(name, _)| name.ends_with(".lora_B.weight"))
            .map(|(_, &id)| id)
            .collect();
        let mut saved: Vec<(VarId, Vec<f32>)> = Vec::with_capacity(b_ids.len());
        for id in b_ids {
            let data = self.tape.data(id)?.to_vec();
            saved.push((id, data));
        }
        for &(id, _) in &saved {
            self.tape.mutate_leaf_data(id, |dst| {
                dst.fill(0.0_f32);
            })?;
        }
        let eval_res = self.eval_logp_sum_no_grad(input_ids, targets, ignore_index);
        let mut restore_err = None;
        for (id, orig) in saved {
            if let Err(err) = self.tape.mutate_leaf_data(id, |dst| {
                dst.copy_from_slice(&orig);
            }) {
                restore_err = Some(err);
            }
        }
        self.tape.clear_non_leaf();
        if let Some(err) = restore_err {
            return Err(err);
        }
        eval_res
    }

    /// Backpropagate an external `[seq_len, vocab_size]` logit gradient into the LoRA adapters,
    /// accumulating onto existing gradients and clearing non-leaf activations afterward.
    pub fn accumulate_weighted_logits_grad(
        &mut self,
        input_ids: &[usize],
        d_logits: &[f32],
    ) -> Result<(), String> {
        let seq_len = input_ids.len();
        if seq_len == 0 {
            return Err("accumulate_weighted_logits_grad: input_ids must not be empty".to_string());
        }
        let d_hidden = compute_d_hidden(
            self.tape.data(self.weights.wte)?,
            d_logits,
            seq_len,
            self.cfg.vocab_size,
            self.cfg.hidden_size,
            1.0_f32,
        )?;
        if d_hidden.iter().all(|&v| v == 0.0) {
            return Ok(());
        }
        let g_const = self.ensure_d_hidden_scratch(seq_len)?;
        let res = (|| -> Result<(), String> {
            let hidden = forward_hidden_on_tape(
                &mut self.tape,
                &self.cfg,
                &self.weights,
                self.lora_scaling,
                input_ids,
            )?;
            self.backward_hidden_with_d_hidden(hidden, g_const, &d_hidden)
        })();
        self.tape.clear_non_leaf();
        res
    }

    /// Accumulate `coeff * d(log_prob_sum_masked)/d(theta)` into LoRA adapter gradients in a
    /// single hidden-state backward pass, clearing non-leaf activations afterward.
    pub fn accumulate_weighted_logp_grad(
        &mut self,
        input_ids: &[usize],
        targets: &[i64],
        ignore_index: i64,
        coeff: f32,
    ) -> Result<(), String> {
        if !coeff.is_finite() {
            return Err(format!("non-finite upstream gradient coefficient {coeff}"));
        }
        let seq_len = input_ids.len();
        if seq_len == 0 {
            return Err("accumulate_weighted_logp_grad: input_ids must not be empty".to_string());
        }
        if targets.len() != seq_len {
            return Err(format!(
                "accumulate_weighted_logp_grad: targets len {} != input_ids len {seq_len}",
                targets.len()
            ));
        }
        if coeff == 0.0 {
            return Ok(());
        }
        let g_const = self.ensure_d_hidden_scratch(seq_len)?;
        let vocab = self.cfg.vocab_size;
        let hidden_dim = self.cfg.hidden_size;
        let res = (|| -> Result<(), String> {
            let hidden = forward_hidden_on_tape(
                &mut self.tape,
                &self.cfg,
                &self.weights,
                self.lora_scaling,
                input_ids,
            )?;
            let d_hidden = self.tape.with_no_grad(|tape| {
                let logits = tape.matmul_rhs_t(hidden, self.weights.wte)?;
                let (_, d_logits) =
                    log_prob_sum_masked(tape.data(logits)?, targets, vocab, ignore_index)?;
                compute_d_hidden(
                    tape.data(self.weights.wte)?,
                    &d_logits,
                    seq_len,
                    vocab,
                    hidden_dim,
                    coeff,
                )
            })?;
            self.backward_hidden_with_d_hidden(hidden, g_const, &d_hidden)
        })();
        self.tape.clear_non_leaf();
        res
    }

    /// Verify frozen base weights received no gradients, apply `optim` across LoRA parameters
    /// (treating absent gradients as zeros), zero all gradients, and clear non-leaf activations.
    ///
    /// Returns the pre-clip global L2 gradient norm reported by [`Adam::update`].
    pub fn step_and_clear(&mut self, optim: &mut Adam) -> Result<f32, String> {
        let res = (|| -> Result<f32, String> {
            for (name, &id) in &self.frozen_params {
                if self.tape.grad(id).is_some() {
                    return Err(format!(
                        "frozen base parameter '{name}' unexpectedly received a gradient"
                    ));
                }
            }

            let mut staged: Vec<(String, VarId, Vec<f32>, Vec<f32>)> =
                Vec::with_capacity(self.lora_params.len());
            for (name, &id) in &self.lora_params {
                let data = self.tape.data(id)?.to_vec();
                let grad = self
                    .tape
                    .grad(id)
                    .map_or_else(|| vec![0.0_f32; data.len()], <[f32]>::to_vec);
                staged.push((name.clone(), id, data, grad));
            }

            let update_refs: Vec<(&str, &mut [f32], &[f32])> = staged
                .iter_mut()
                .map(|(name, _, data, grad)| (name.as_str(), data.as_mut_slice(), grad.as_slice()))
                .collect();
            let grad_norm = optim.update(update_refs)?;

            for (_, id, updated, _) in staged {
                self.tape.mutate_leaf_data(id, |dst| {
                    dst.copy_from_slice(&updated);
                })?;
            }
            Ok(grad_norm)
        })();

        self.tape.zero_grads();
        self.tape.clear_non_leaf();
        res
    }

    /// Return `true` if every frozen base parameter currently has `grad == None`.
    pub fn all_frozen_grads_none(&self) -> bool {
        self.frozen_params
            .values()
            .all(|&id| self.tape.grad(id).is_none())
    }

    /// Run a forward pass and return the `[seq_len, vocab_size]` logits [`VarId`].
    pub fn forward_logits(&mut self, input_ids: &[usize]) -> Result<VarId, String> {
        forward_logits_on_tape(
            &mut self.tape,
            &self.cfg,
            &self.weights,
            self.lora_scaling,
            input_ids,
        )
    }

    /// Execute one SFT LoRA training step, verifying frozen weights receive no gradients.
    ///
    /// Computes mean causal cross-entropy loss (ignoring negative targets), runs reverse-mode
    /// autodiff, updates only LoRA adapter parameters via `optim`, zeroes gradients, and clears
    /// all non-leaf activation nodes from the tape.
    pub fn train_step(
        &mut self,
        optim: &mut Adam,
        input_ids: &[usize],
        targets: &[i64],
    ) -> Result<f32, String> {
        if targets.len() != input_ids.len() {
            return Err(format!(
                "train_step: targets len {} != input_ids len {}",
                targets.len(),
                input_ids.len()
            ));
        }
        if targets.iter().all(|&t| t < 0) {
            return Err("train_step: no valid (non-negative) targets".to_string());
        }

        let res = (|| -> Result<f32, String> {
            self.tape.zero_grads();
            let logits = forward_logits_on_tape(
                &mut self.tape,
                &self.cfg,
                &self.weights,
                self.lora_scaling,
                input_ids,
            )?;
            let loss_id = self.tape.softmax_ce_mean(logits, targets)?;
            let loss = self.tape.data(loss_id)?[0];
            if !loss.is_finite() {
                return Err(format!("train_step: non-finite loss {loss}"));
            }

            self.tape.backward(loss_id)?;

            for (name, &id) in &self.frozen_params {
                if self.tape.grad(id).is_some() {
                    return Err(format!(
                        "frozen base parameter '{name}' unexpectedly received a gradient"
                    ));
                }
            }

            // Copy trainable parameter buffers and gradients into disjoint storage so Adam can
            // mutably update all LoRA matrices simultaneously without violating Tape privacy.
            let mut staged: Vec<(String, VarId, Vec<f32>, Vec<f32>)> =
                Vec::with_capacity(self.lora_params.len());
            for (name, &id) in &self.lora_params {
                let data = self.tape.data(id)?.to_vec();
                let grad = self
                    .tape
                    .grad(id)
                    .ok_or_else(|| format!("missing gradient for LoRA parameter '{name}'"))?
                    .to_vec();
                staged.push((name.clone(), id, data, grad));
            }

            let update_refs: Vec<(&str, &mut [f32], &[f32])> = staged
                .iter_mut()
                .map(|(name, _, data, grad)| (name.as_str(), data.as_mut_slice(), grad.as_slice()))
                .collect();
            optim.update(update_refs)?;

            for (_, id, updated, _) in staged {
                self.tape.mutate_leaf_data(id, |dst| {
                    dst.copy_from_slice(&updated);
                })?;
            }
            Ok(loss)
        })();

        self.tape.zero_grads();
        self.tape.clear_non_leaf();
        res
    }

    /// Evaluate mean cross-entropy loss under `with_no_grad` without allocating gradients or
    /// mutating any adapter weights.
    pub fn eval_loss(&mut self, input_ids: &[usize], targets: &[i64]) -> Result<f32, String> {
        if targets.len() != input_ids.len() {
            return Err(format!(
                "eval_loss: targets len {} != input_ids len {}",
                targets.len(),
                input_ids.len()
            ));
        }
        if targets.iter().all(|&t| t < 0) {
            return Err("eval_loss: no valid (non-negative) targets".to_string());
        }

        let res = self.tape.with_no_grad(|tape| {
            let logits = forward_logits_on_tape(
                tape,
                &self.cfg,
                &self.weights,
                self.lora_scaling,
                input_ids,
            )?;
            let loss_id = tape.softmax_ce_mean(logits, targets)?;
            let loss = tape.data(loss_id)?[0];
            if !loss.is_finite() {
                return Err(format!("eval_loss: non-finite loss {loss}"));
            }
            Ok(loss)
        });

        self.tape.clear_non_leaf();
        res
    }

    /// Export all trainable LoRA adapter tensors sorted deterministically by name.
    pub fn snapshot_adapters(&self) -> Vec<TensorSnapshot> {
        self.lora_params
            .iter()
            .map(|(name, &id)| {
                let shape = self
                    .tape
                    .shape(id)
                    .expect("LoRA leaf VarId must remain valid")
                    .iter()
                    .map(|&d| d as i64)
                    .collect();
                let data = self
                    .tape
                    .data(id)
                    .expect("LoRA leaf VarId must remain valid")
                    .to_vec();
                TensorSnapshot {
                    name: name.clone(),
                    shape,
                    data,
                }
            })
            .collect()
    }

    /// Validate and atomically restore all LoRA adapter tensors from a checkpoint snapshot.
    pub fn load_adapters(&mut self, snaps: &[TensorSnapshot]) -> Result<(), String> {
        if snaps.len() != self.lora_params.len() {
            return Err(format!(
                "load_adapters: expected {} tensors, got {}",
                self.lora_params.len(),
                snaps.len()
            ));
        }

        let mut seen = BTreeSet::new();
        let mut updates: Vec<(VarId, &[f32])> = Vec::with_capacity(snaps.len());
        for snap in snaps {
            if !seen.insert(snap.name.as_str()) {
                return Err(format!(
                    "load_adapters: duplicate tensor name '{}'",
                    snap.name
                ));
            }
            let &id = self
                .lora_params
                .get(&snap.name)
                .ok_or_else(|| format!("load_adapters: unexpected tensor name '{}'", snap.name))?;
            let expected_shape = self.tape.shape(id)?;
            if snap.shape.len() != expected_shape.len() {
                return Err(format!(
                    "load_adapters: tensor '{}' rank mismatch {:?} vs {:?}",
                    snap.name, snap.shape, expected_shape
                ));
            }
            for (&got, &exp) in snap.shape.iter().zip(expected_shape.iter()) {
                if got < 0 || (got as u64) != (exp as u64) {
                    return Err(format!(
                        "load_adapters: tensor '{}' shape mismatch {:?} vs {:?}",
                        snap.name, snap.shape, expected_shape
                    ));
                }
            }
            let expected_len = self.tape.data(id)?.len();
            if snap.data.len() != expected_len {
                return Err(format!(
                    "load_adapters: tensor '{}' length {} != expected {}",
                    snap.name,
                    snap.data.len(),
                    expected_len
                ));
            }
            if snap.data.iter().any(|v| !v.is_finite()) {
                return Err(format!(
                    "load_adapters: tensor '{}' contains non-finite value",
                    snap.name
                ));
            }
            updates.push((id, snap.data.as_slice()));
        }

        for (id, src) in updates {
            self.tape.mutate_leaf_data(id, |dst| {
                dst.copy_from_slice(src);
            })?;
        }
        Ok(())
    }

    /// Compute a deterministic SHA-256 hex digest over all frozen base weights, names, and shapes.
    pub fn frozen_base_digest(&self) -> String {
        let mut hasher = Sha256::new();
        for (name, &id) in &self.frozen_params {
            hasher.update(&(name.len() as u64).to_le_bytes());
            hasher.update(name.as_bytes());
            let shape = self
                .tape
                .shape(id)
                .expect("frozen base VarId must remain valid");
            hasher.update(&(shape.len() as u64).to_le_bytes());
            for &dim in shape {
                hasher.update(&(dim as u64).to_le_bytes());
            }
            let data = self
                .tape
                .data(id)
                .expect("frozen base VarId must remain valid");
            hasher.update(&(data.len() as u64).to_le_bytes());
            for &val in data {
                hasher.update(&val.to_bits().to_le_bytes());
            }
        }
        hasher.finalize_hex()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::journal::{CheckpointJournal, JournalGeneration};
    use crate::optim::AdamConfig;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(label: &str) -> Self {
            let seq = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "localtune_gpt2_test_{label}_{}_{}",
                std::process::id(),
                seq
            ));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).unwrap();
            Self(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn write_safetensors(path: &Path, tensors: &BTreeMap<String, (Vec<usize>, Vec<f32>)>) {
        let mut payload = Vec::new();
        let mut parts = Vec::with_capacity(tensors.len() + 1);
        parts.push("\"__metadata__\":{\"format\":\"pt\"}".to_string());
        for (name, (shape, vals)) in tensors {
            let start = payload.len();
            for &v in vals {
                payload.extend_from_slice(&v.to_le_bytes());
            }
            let end = payload.len();
            let shape_str = shape
                .iter()
                .map(|d| d.to_string())
                .collect::<Vec<_>>()
                .join(",");
            parts.push(format!(
                "\"{name}\":{{\"dtype\":\"F32\",\"shape\":[{shape_str}],\"data_offsets\":[{start},{end}]}}"
            ));
        }
        let header = format!("{{{}}}", parts.join(","));
        let mut out = Vec::with_capacity(8 + header.len() + payload.len());
        out.extend_from_slice(&(header.len() as u64).to_le_bytes());
        out.extend_from_slice(header.as_bytes());
        out.extend_from_slice(&payload);
        fs::write(path, out).unwrap();
    }

    fn make_pattern(seed: u64, numel: usize, scale: f32, bias: f32) -> Vec<f32> {
        let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        (0..numel)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                let u = ((state >> 11) as f64) / ((1u64 << 53) as f64);
                bias + scale * (2.0 * u as f32 - 1.0)
            })
            .collect()
    }

    fn write_tiny_gpt2_fixture(dir: &Path) {
        let vocab = 16usize;
        let hidden = 8usize;
        let layers = 2usize;
        let heads = 2usize;
        let max_pos = 16usize;
        let inter = 4 * hidden;

        let config = format!(
            "{{\n  \"model_type\": \"gpt2\",\n  \"vocab_size\": {vocab},\n  \"n_embd\": {hidden},\n  \"n_layer\": {layers},\n  \"n_head\": {heads},\n  \"n_positions\": {max_pos},\n  \"layer_norm_epsilon\": 1e-5\n}}\n"
        );
        fs::write(dir.join("config.json"), config).unwrap();

        let mut tensors: BTreeMap<String, (Vec<usize>, Vec<f32>)> = BTreeMap::new();
        tensors.insert(
            "wte.weight".to_string(),
            (
                vec![vocab, hidden],
                make_pattern(1, vocab * hidden, 0.1, 0.0),
            ),
        );
        tensors.insert(
            "wpe.weight".to_string(),
            (
                vec![max_pos, hidden],
                make_pattern(2, max_pos * hidden, 0.05, 0.0),
            ),
        );
        for i in 0..layers {
            let s = 100 + (i as u64) * 20;
            tensors.insert(
                format!("h.{i}.ln_1.weight"),
                (vec![hidden], make_pattern(s + 1, hidden, 0.02, 1.0)),
            );
            tensors.insert(
                format!("h.{i}.ln_1.bias"),
                (vec![hidden], make_pattern(s + 2, hidden, 0.01, 0.0)),
            );
            tensors.insert(
                format!("h.{i}.attn.c_attn.weight"),
                (
                    vec![hidden, 3 * hidden],
                    make_pattern(s + 3, hidden * 3 * hidden, 0.1, 0.0),
                ),
            );
            tensors.insert(
                format!("h.{i}.attn.c_attn.bias"),
                (vec![3 * hidden], make_pattern(s + 4, 3 * hidden, 0.01, 0.0)),
            );
            tensors.insert(
                format!("h.{i}.attn.c_proj.weight"),
                (
                    vec![hidden, hidden],
                    make_pattern(s + 5, hidden * hidden, 0.1, 0.0),
                ),
            );
            tensors.insert(
                format!("h.{i}.attn.c_proj.bias"),
                (vec![hidden], make_pattern(s + 6, hidden, 0.01, 0.0)),
            );
            tensors.insert(
                format!("h.{i}.ln_2.weight"),
                (vec![hidden], make_pattern(s + 7, hidden, 0.02, 1.0)),
            );
            tensors.insert(
                format!("h.{i}.ln_2.bias"),
                (vec![hidden], make_pattern(s + 8, hidden, 0.01, 0.0)),
            );
            tensors.insert(
                format!("h.{i}.mlp.c_fc.weight"),
                (
                    vec![hidden, inter],
                    make_pattern(s + 9, hidden * inter, 0.1, 0.0),
                ),
            );
            tensors.insert(
                format!("h.{i}.mlp.c_fc.bias"),
                (vec![inter], make_pattern(s + 10, inter, 0.01, 0.0)),
            );
            tensors.insert(
                format!("h.{i}.mlp.c_proj.weight"),
                (
                    vec![inter, hidden],
                    make_pattern(s + 11, inter * hidden, 0.1, 0.0),
                ),
            );
            tensors.insert(
                format!("h.{i}.mlp.c_proj.bias"),
                (vec![hidden], make_pattern(s + 12, hidden, 0.01, 0.0)),
            );
        }
        tensors.insert(
            "ln_f.weight".to_string(),
            (vec![hidden], make_pattern(900, hidden, 0.02, 1.0)),
        );
        tensors.insert(
            "ln_f.bias".to_string(),
            (vec![hidden], make_pattern(901, hidden, 0.01, 0.0)),
        );

        write_safetensors(&dir.join("model.safetensors"), &tensors);
    }

    fn bits_vec(data: &[f32]) -> Vec<u32> {
        data.iter().map(|v| v.to_bits()).collect()
    }

    #[test]
    fn two_sft_lora_steps_keep_base_frozen_and_update_lora_b() {
        let model_dir = TempDir::new("two_steps");
        write_tiny_gpt2_fixture(model_dir.path());

        let lora = LoraConfig {
            rank: 2,
            alpha: 4.0,
            seed: 7,
        };
        let mut model =
            Gpt2Model::from_model_dir(model_dir.path(), lora, 16 * 1024 * 1024).unwrap();
        let digest_before = model.frozen_base_digest();
        let snap_init = model.snapshot_adapters();
        let expected_names: Vec<String> = (0..2)
            .flat_map(|i| {
                [
                    (format!("blocks.{i}.attn.proj.lora_A.weight"), vec![8, 2]),
                    (format!("blocks.{i}.attn.proj.lora_B.weight"), vec![2, 8]),
                    (format!("blocks.{i}.attn.qkv.0.lora_A.weight"), vec![8, 2]),
                    (format!("blocks.{i}.attn.qkv.0.lora_B.weight"), vec![2, 8]),
                    (format!("blocks.{i}.attn.qkv.1.lora_A.weight"), vec![8, 2]),
                    (format!("blocks.{i}.attn.qkv.1.lora_B.weight"), vec![2, 8]),
                    (format!("blocks.{i}.attn.qkv.2.lora_A.weight"), vec![8, 2]),
                    (format!("blocks.{i}.attn.qkv.2.lora_B.weight"), vec![2, 8]),
                ]
            })
            .map(|(name, _)| name)
            .collect();
        assert_eq!(snap_init.len(), 16); // 2 layers * (qkv.{0,1,2}, proj) * (A, B)
        let actual_names: Vec<String> = snap_init.iter().map(|s| s.name.clone()).collect();
        assert_eq!(actual_names, expected_names);

        // Shapes match C++ GPT2Model ([C, rank] for A, [rank, C] for B) and B starts at zero.
        for s in &snap_init {
            if s.name.ends_with(".lora_A.weight") {
                assert_eq!(s.shape, vec![8, 2], "{}", s.name);
            } else {
                assert!(s.name.ends_with(".lora_B.weight"), "{}", s.name);
                assert_eq!(s.shape, vec![2, 8], "{}", s.name);
                assert!(s.data.iter().all(|&v| v == 0.0));
            }
        }

        let mut optim = Adam::new(AdamConfig {
            lr: 5e-3,
            ..AdamConfig::default()
        });
        let input_ids = [1usize, 3, 5, 7, 2];
        let targets = [3i64, 5, 7, 2, -100];

        let loss1 = model.train_step(&mut optim, &input_ids, &targets).unwrap();
        assert!(loss1.is_finite() && loss1 > 0.0);
        assert!(model.all_frozen_grads_none());
        assert_eq!(model.frozen_base_digest(), digest_before);
        let snap_step1 = model.snapshot_adapters();

        let mut b_changed_step1 = 0usize;
        for s in snap_step1
            .iter()
            .filter(|s| s.name.ends_with(".lora_B.weight"))
        {
            assert!(s.data.iter().any(|&v| v != 0.0), "{} stayed zero", s.name);
            b_changed_step1 += 1;
        }
        assert_eq!(b_changed_step1, 8);

        let loss2 = model.train_step(&mut optim, &input_ids, &targets).unwrap();
        assert!(loss2.is_finite() && loss2 > 0.0);
        assert!(model.all_frozen_grads_none());
        assert_eq!(model.frozen_base_digest(), digest_before);
        let snap_step2 = model.snapshot_adapters();

        for (s1, s2) in snap_step1.iter().zip(snap_step2.iter()) {
            assert_eq!(s1.name, s2.name);
            if s1.name.ends_with(".lora_B.weight") {
                assert_ne!(
                    bits_vec(&s1.data),
                    bits_vec(&s2.data),
                    "{} did not change on step 2",
                    s1.name
                );
            }
        }
        assert_eq!(optim.step_num(), 2);
    }

    #[test]
    fn pause_and_resume_via_checkpoint_journal_is_bit_identical() {
        let model_dir = TempDir::new("resume_model");
        let job_dir = TempDir::new("resume_job");
        write_tiny_gpt2_fixture(model_dir.path());

        let lora = LoraConfig {
            rank: 2,
            alpha: 4.0,
            seed: 123,
        };
        let adam_cfg = AdamConfig {
            lr: 3e-3,
            weight_decay: 0.01,
            max_grad_norm: 0.5,
            ..AdamConfig::default()
        };
        let batch1_ids = [0usize, 2, 4, 6];
        let batch1_tgts = [2i64, 4, 6, 8];
        let batch2_ids = [3usize, 1, 9, 11, 14];
        let batch2_tgts = [1i64, 9, 11, 14, -100];

        // Uninterrupted 2-step baseline.
        let mut model_full =
            Gpt2Model::from_model_dir(model_dir.path(), lora, 16 * 1024 * 1024).unwrap();
        let mut optim_full = Adam::new(adam_cfg);
        let loss1_full = model_full
            .train_step(&mut optim_full, &batch1_ids, &batch1_tgts)
            .unwrap();
        let loss2_full = model_full
            .train_step(&mut optim_full, &batch2_ids, &batch2_tgts)
            .unwrap();
        let final_full = model_full.snapshot_adapters();

        // Paused after step 1, serialized into CheckpointJournal.
        let mut model_paused =
            Gpt2Model::from_model_dir(model_dir.path(), lora, 16 * 1024 * 1024).unwrap();
        let mut optim_paused = Adam::new(adam_cfg);
        let loss1_paused = model_paused
            .train_step(&mut optim_paused, &batch1_ids, &batch1_tgts)
            .unwrap();
        assert_eq!(loss1_paused.to_bits(), loss1_full.to_bits());

        let journal = CheckpointJournal::new(job_dir.path());
        journal.initialize_and_recover().unwrap();
        let fp = model_paused.frozen_base_digest();
        let gen = JournalGeneration {
            generation: 1,
            parent_generation: 0,
            schema: "localtune.journal.v1".to_string(),
            model_fingerprint: fp,
            objective: "sft_lora".to_string(),
            lifecycle: "paused".to_string(),
            global_step: 1,
            epoch: 0,
            sampler_cursor: 1,
            rng_seed: lora.seed,
            adam_step: optim_paused.step_num(),
            grad_accumulation_steps: 1,
            sampler_order: vec![0, 1],
            has_eval_loss: false,
            eval_loss: 0.0,
            adapter_tensors: model_paused.snapshot_adapters(),
            adam_slots: optim_paused.export_slots(),
        };
        journal.commit_generation(&gen, true).unwrap();

        // Fresh model + optimizer resume from CURRENT.
        let mut model_resumed =
            Gpt2Model::from_model_dir(model_dir.path(), lora, 16 * 1024 * 1024).unwrap();
        let mut optim_resumed = Adam::new(adam_cfg);
        let loaded = journal
            .load_current(&model_resumed.frozen_base_digest())
            .unwrap();
        assert_eq!(loaded.lifecycle, "paused");
        assert_eq!(loaded.global_step, 1);
        model_resumed
            .load_adapters(&loaded.adapter_tensors)
            .unwrap();
        optim_resumed
            .import_slots(loaded.adam_step, &loaded.adam_slots)
            .unwrap();

        let loss2_resumed = model_resumed
            .train_step(&mut optim_resumed, &batch2_ids, &batch2_tgts)
            .unwrap();
        let final_resumed = model_resumed.snapshot_adapters();

        assert_eq!(loss2_resumed.to_bits(), loss2_full.to_bits());
        assert_eq!(final_resumed.len(), final_full.len());
        for (a, b) in final_full.iter().zip(final_resumed.iter()) {
            assert_eq!(a.name, b.name);
            assert_eq!(a.shape, b.shape);
            assert_eq!(bits_vec(&a.data), bits_vec(&b.data));
        }
        assert_eq!(optim_full.export_slots(), optim_resumed.export_slots());
    }

    #[test]
    fn eval_loss_is_no_grad_and_preserves_adapters() {
        let model_dir = TempDir::new("eval_only");
        write_tiny_gpt2_fixture(model_dir.path());

        let lora = LoraConfig {
            rank: 2,
            alpha: 4.0,
            seed: 9,
        };
        let mut model =
            Gpt2Model::from_model_dir(model_dir.path(), lora, 16 * 1024 * 1024).unwrap();
        let before = model.snapshot_adapters();
        let leaf_count_before = model.tape().len();

        let loss_a = model
            .eval_loss(&[2usize, 4, 6, 8], &[4i64, 6, 8, 10])
            .unwrap();
        let loss_b = model
            .eval_loss(&[2usize, 4, 6, 8], &[4i64, 6, 8, 10])
            .unwrap();

        assert!(loss_a.is_finite() && loss_a > 0.0);
        assert_eq!(loss_a.to_bits(), loss_b.to_bits());
        assert_eq!(model.tape().len(), leaf_count_before);
        assert!(model.all_frozen_grads_none());
        assert_eq!(model.snapshot_adapters(), before);
        assert!(model.tape().is_grad_enabled());
    }
}
