// SPDX-License-Identifier: Apache-2.0
//! Pure-Rust Llama / Llama-3 SFT LoRA model and trainer built on [`crate::autograd::Tape`].

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

use crate::autograd::{Tape, VarId};
pub use crate::gpt2::LoraConfig;
use crate::journal::TensorSnapshot;
use crate::json_lite::{parse_json_strict, JsonValue};
use crate::optim::Adam;
use crate::safetensors::{load_model_tensors, LoadedTensor};
use crate::sha256::Sha256;
use crate::tensor::Tensor;

const MAX_CONFIG_BYTES: u64 = 1024 * 1024;
const DEFAULT_RMS_NORM_EPS: f32 = 1e-6;
const DEFAULT_ROPE_THETA: f32 = 10_000.0;

/// Llama-3 smooth RoPE scaling parameters from HuggingFace `config.json`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LlamaRopeScaling {
    /// Context scaling factor (`factor`, `> 0.0`).
    pub factor: f32,
    /// Low-frequency wavelength factor (`low_freq_factor`, `> 0.0`).
    pub low_freq_factor: f32,
    /// High-frequency wavelength factor (`high_freq_factor`, `> low_freq_factor`).
    pub high_freq_factor: f32,
    /// Pre-scaling maximum context length (`original_max_position_embeddings`, `> 0`).
    pub original_max_position_embeddings: usize,
}

impl LlamaRopeScaling {
    /// Validate Llama-3 RoPE scaling parameters.
    pub fn validate(&self) -> Result<(), String> {
        if !self.factor.is_finite() || self.factor <= 0.0 {
            return Err(format!("llama invalid rope_scaling factor {}", self.factor));
        }
        if self.factor == 1.0 {
            return Ok(());
        }
        if !self.low_freq_factor.is_finite()
            || self.low_freq_factor <= 0.0
            || !self.high_freq_factor.is_finite()
            || self.high_freq_factor <= self.low_freq_factor
            || self.original_max_position_embeddings == 0
        {
            return Err(format!(
                "llama invalid rope_scaling parameters (low={}, high={}, orig_max_pos={})",
                self.low_freq_factor, self.high_freq_factor, self.original_max_position_embeddings
            ));
        }
        Ok(())
    }
}

/// Architectural configuration for a Llama or Llama-3 causal language model.
#[derive(Debug, Clone, PartialEq)]
pub struct LlamaConfig {
    /// Vocabulary size (`vocab_size`).
    pub vocab_size: usize,
    /// Transformer hidden dimension (`hidden_size`).
    pub hidden_size: usize,
    /// SwiGLU MLP intermediate dimension (`intermediate_size`).
    pub intermediate_size: usize,
    /// Number of decoder blocks (`num_hidden_layers`).
    pub num_hidden_layers: usize,
    /// Number of query attention heads (`num_attention_heads`).
    pub num_attention_heads: usize,
    /// Number of key/value attention heads (`num_key_value_heads`).
    pub num_key_value_heads: usize,
    /// Per-head dimension (`head_dim`, defaults to `hidden_size / num_attention_heads`).
    pub head_dim: usize,
    /// RMSNorm epsilon (`rms_norm_eps`).
    pub rms_norm_eps: f32,
    /// Base RoPE frequency theta (`rope_theta`).
    pub rope_theta: f32,
    /// Maximum context length (`max_position_embeddings`).
    pub max_position_embeddings: usize,
    /// Whether `lm_head.weight` is tied to `model.embed_tokens.weight`.
    pub tie_word_embeddings: bool,
    /// Whether attention projections include bias vectors (`attention_bias`).
    pub attention_bias: bool,
    /// Optional Llama-3 smooth RoPE scaling parameters (`rope_scaling`).
    pub rope_scaling: Option<LlamaRopeScaling>,
}

impl LlamaConfig {
    /// Validate internal architectural invariants.
    pub fn validate(&self) -> Result<(), String> {
        if self.vocab_size == 0
            || self.hidden_size == 0
            || self.intermediate_size == 0
            || self.num_hidden_layers == 0
            || self.num_attention_heads == 0
            || self.num_key_value_heads == 0
            || self.head_dim == 0
            || self.max_position_embeddings == 0
        {
            return Err("llama config dimensions must all be positive".to_string());
        }
        if self.num_attention_heads % self.num_key_value_heads != 0 {
            return Err(format!(
                "llama num_attention_heads ({}) must be divisible by num_key_value_heads ({})",
                self.num_attention_heads, self.num_key_value_heads
            ));
        }
        if self.head_dim % 2 != 0 {
            return Err(format!(
                "llama head_dim ({}) must be even for RoPE",
                self.head_dim
            ));
        }
        let q_dim = self
            .num_attention_heads
            .checked_mul(self.head_dim)
            .ok_or_else(|| "llama num_attention_heads * head_dim overflows usize".to_string())?;
        if q_dim != self.hidden_size {
            return Err(format!(
                "llama hidden_size ({}) must equal num_attention_heads * head_dim ({q_dim})",
                self.hidden_size
            ));
        }
        if !self.rms_norm_eps.is_finite() || self.rms_norm_eps <= 0.0 {
            return Err(format!("llama invalid rms_norm_eps {}", self.rms_norm_eps));
        }
        if !self.rope_theta.is_finite() || self.rope_theta <= 0.0 {
            return Err(format!("llama invalid rope_theta {}", self.rope_theta));
        }
        if let Some(rs) = &self.rope_scaling {
            rs.validate()?;
        }
        Ok(())
    }

    /// Parse and validate `config.json` from a local Llama model directory.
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
            .filter(|mt| !mt.eq_ignore_ascii_case("llama"))
        {
            return Err(format!("expected llama model_type, got '{mt}'"));
        }
        if let Some(act) = obj
            .get("hidden_act")
            .and_then(JsonValue::as_str)
            .filter(|act| !act.eq_ignore_ascii_case("silu"))
        {
            return Err(format!(
                "llama only supports hidden_act='silu', got '{act}'"
            ));
        }

        let vocab_size = required_usize(obj, "vocab_size")?;
        let hidden_size = required_usize(obj, "hidden_size")?;
        let intermediate_size = required_usize(obj, "intermediate_size")?;
        let num_hidden_layers = required_usize(obj, "num_hidden_layers")?;
        let num_attention_heads = required_usize(obj, "num_attention_heads")?;
        let num_key_value_heads =
            optional_usize(obj, "num_key_value_heads")?.unwrap_or(num_attention_heads);
        let head_dim =
            optional_usize(obj, "head_dim")?.unwrap_or(hidden_size / num_attention_heads);
        let max_position_embeddings = required_usize(obj, "max_position_embeddings")?;
        let rms_norm_eps = optional_f32(obj, "rms_norm_eps")?.unwrap_or(DEFAULT_RMS_NORM_EPS);
        let rope_theta = optional_f32(obj, "rope_theta")?.unwrap_or(DEFAULT_ROPE_THETA);
        let tie_word_embeddings = optional_bool(obj, "tie_word_embeddings")?.unwrap_or(false);
        let attention_bias = optional_bool(obj, "attention_bias")?.unwrap_or(false);
        let rope_scaling = parse_rope_scaling(obj)?;

        let cfg = Self {
            vocab_size,
            hidden_size,
            intermediate_size,
            num_hidden_layers,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            rms_norm_eps,
            rope_theta,
            max_position_embeddings,
            tie_word_embeddings,
            attention_bias,
            rope_scaling,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    fn rope_scaling_args(&self) -> (f32, f32, f32, usize) {
        match self.rope_scaling {
            Some(rs) => (
                rs.factor,
                rs.low_freq_factor,
                rs.high_freq_factor,
                rs.original_max_position_embeddings,
            ),
            None => (1.0, 1.0, 4.0, 0),
        }
    }
}

fn parse_rope_scaling(
    obj: &BTreeMap<String, JsonValue>,
) -> Result<Option<LlamaRopeScaling>, String> {
    let Some(val) = obj.get("rope_scaling") else {
        return Ok(None);
    };
    if matches!(val, JsonValue::Null) {
        return Ok(None);
    }
    let rs = val
        .as_object()
        .ok_or_else(|| "config field 'rope_scaling' must be an object or null".to_string())?;
    if let Some(kind) = rs
        .get("rope_type")
        .or_else(|| rs.get("type"))
        .and_then(JsonValue::as_str)
        .filter(|kind| !kind.eq_ignore_ascii_case("llama3"))
    {
        return Err(format!(
            "llama only supports rope_scaling type 'llama3', got '{kind}'"
        ));
    }
    let factor = required_f32(rs, "factor")?;
    let low_freq_factor = required_f32(rs, "low_freq_factor")?;
    let high_freq_factor = required_f32(rs, "high_freq_factor")?;
    let original_max_position_embeddings = required_usize(rs, "original_max_position_embeddings")?;
    let scaling = LlamaRopeScaling {
        factor,
        low_freq_factor,
        high_freq_factor,
        original_max_position_embeddings,
    };
    scaling.validate()?;
    Ok(Some(scaling))
}

fn required_usize(obj: &BTreeMap<String, JsonValue>, key: &str) -> Result<usize, String> {
    let val = obj
        .get(key)
        .ok_or_else(|| format!("config.json missing required field '{key}'"))?;
    let n = val
        .as_u64()
        .filter(|&v| v > 0)
        .ok_or_else(|| format!("config field '{key}' must be a positive integer"))?;
    usize::try_from(n).map_err(|_| format!("config field '{key}' exceeds platform usize"))
}

fn optional_usize(obj: &BTreeMap<String, JsonValue>, key: &str) -> Result<Option<usize>, String> {
    let Some(val) = obj.get(key) else {
        return Ok(None);
    };
    if matches!(val, JsonValue::Null) {
        return Ok(None);
    }
    let n = val
        .as_u64()
        .filter(|&v| v > 0)
        .ok_or_else(|| format!("config field '{key}' must be a positive integer"))?;
    usize::try_from(n)
        .map(Some)
        .map_err(|_| format!("config field '{key}' exceeds platform usize"))
}

fn required_f32(obj: &BTreeMap<String, JsonValue>, key: &str) -> Result<f32, String> {
    let val = obj
        .get(key)
        .ok_or_else(|| format!("rope_scaling missing required field '{key}'"))?;
    val.as_f64()
        .map(|v| v as f32)
        .ok_or_else(|| format!("config field '{key}' must be a finite number"))
}

fn optional_f32(obj: &BTreeMap<String, JsonValue>, key: &str) -> Result<Option<f32>, String> {
    let Some(val) = obj.get(key) else {
        return Ok(None);
    };
    if matches!(val, JsonValue::Null) {
        return Ok(None);
    }
    val.as_f64()
        .map(|v| Some(v as f32))
        .ok_or_else(|| format!("config field '{key}' must be a finite number"))
}

fn optional_bool(obj: &BTreeMap<String, JsonValue>, key: &str) -> Result<Option<bool>, String> {
    let Some(val) = obj.get(key) else {
        return Ok(None);
    };
    val.as_bool()
        .map(Some)
        .ok_or_else(|| format!("config field '{key}' must be a boolean"))
}

struct LoraPair {
    a: VarId,
    b: VarId,
}

struct LlamaLayerWeights {
    input_norm_w: VarId,
    post_attn_norm_w: VarId,
    q_proj_w: VarId,
    q_proj_b: Option<VarId>,
    q_lora: LoraPair,
    k_proj_w: VarId,
    k_proj_b: Option<VarId>,
    k_lora: LoraPair,
    v_proj_w: VarId,
    v_proj_b: Option<VarId>,
    v_lora: LoraPair,
    o_proj_w: VarId,
    o_proj_b: Option<VarId>,
    o_lora: LoraPair,
    gate_proj_w: VarId,
    up_proj_w: VarId,
    down_proj_w: VarId,
}

struct LlamaWeights {
    embed_tokens: VarId,
    layers: Vec<LlamaLayerWeights>,
    final_norm_w: VarId,
    lm_head_w: Option<VarId>,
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
        .ok_or_else(|| format!("missing Llama tensor '{name}'"))?;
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

fn load_frozen_linear(
    tape: &mut Tape,
    tensors: &BTreeMap<String, LoadedTensor>,
    frozen_params: &mut BTreeMap<String, VarId>,
    name: &str,
    hf_out_in: [usize; 2],
) -> Result<VarId, String> {
    let t = tensors
        .get(name)
        .ok_or_else(|| format!("missing Llama tensor '{name}'"))?;
    if t.shape != hf_out_in {
        return Err(format!(
            "tensor '{name}' shape {:?} does not match expected HF [out, in] {:?}",
            t.shape, hf_out_in
        ));
    }
    if t.data.iter().any(|v| !v.is_finite()) {
        return Err(format!("tensor '{name}' contains non-finite value"));
    }
    let transposed = t.transpose_2d_f32()?;
    let id = tape.param(transposed.data, transposed.shape, false)?;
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
    lora_params.insert(format!("{prefix}.lora_A"), a);
    lora_params.insert(format!("{prefix}.lora_B"), b);
    Ok(LoraPair { a, b })
}

fn lora_linear(
    tape: &mut Tape,
    x: VarId,
    weight: VarId,
    bias: Option<VarId>,
    lora: &LoraPair,
    lora_scaling: f32,
) -> Result<VarId, String> {
    let base = tape.matmul(x, weight)?;
    let base_b = match bias {
        Some(b) => tape.add_bias_2d(base, b)?,
        None => base,
    };
    let la = tape.matmul(x, lora.a)?;
    let lab = tape.matmul(la, lora.b)?;
    let delta = tape.scale(lab, lora_scaling)?;
    tape.add(base_b, delta)
}

fn forward_logits_on_tape(
    tape: &mut Tape,
    cfg: &LlamaConfig,
    weights: &LlamaWeights,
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

    let seq_len = input_ids.len();
    let n_heads = cfg.num_attention_heads;
    let n_kv_heads = cfg.num_key_value_heads;
    let head_dim = cfg.head_dim;
    let attn_scale = 1.0_f32 / (head_dim as f32).sqrt();
    let (scaling_factor, low_freq_factor, high_freq_factor, orig_max_pos) = cfg.rope_scaling_args();

    let mut h = tape.embedding_lookup(weights.embed_tokens, input_ids)?;

    for layer in &weights.layers {
        let norm1 = tape.rmsnorm(h, layer.input_norm_w, cfg.rms_norm_eps)?;
        let q = lora_linear(
            tape,
            norm1,
            layer.q_proj_w,
            layer.q_proj_b,
            &layer.q_lora,
            lora_scaling,
        )?;
        let k = lora_linear(
            tape,
            norm1,
            layer.k_proj_w,
            layer.k_proj_b,
            &layer.k_lora,
            lora_scaling,
        )?;
        let v = lora_linear(
            tape,
            norm1,
            layer.v_proj_w,
            layer.v_proj_b,
            &layer.v_lora,
            lora_scaling,
        )?;

        let q_rot = tape.rope_2d(
            q,
            seq_len,
            n_heads,
            head_dim,
            cfg.rope_theta,
            0,
            scaling_factor,
            low_freq_factor,
            high_freq_factor,
            orig_max_pos,
        )?;
        let k_rot = tape.rope_2d(
            k,
            seq_len,
            n_kv_heads,
            head_dim,
            cfg.rope_theta,
            0,
            scaling_factor,
            low_freq_factor,
            high_freq_factor,
            orig_max_pos,
        )?;

        let attn_out =
            tape.causal_self_attn(q_rot, k_rot, v, n_heads, n_kv_heads, head_dim, attn_scale)?;
        let o_out = lora_linear(
            tape,
            attn_out,
            layer.o_proj_w,
            layer.o_proj_b,
            &layer.o_lora,
            lora_scaling,
        )?;
        h = tape.add(h, o_out)?;

        let norm2 = tape.rmsnorm(h, layer.post_attn_norm_w, cfg.rms_norm_eps)?;
        let gate = tape.matmul(norm2, layer.gate_proj_w)?;
        let gate_act = tape.silu(gate)?;
        let up = tape.matmul(norm2, layer.up_proj_w)?;
        let prod = tape.mul(gate_act, up)?;
        let mlp_out = tape.matmul(prod, layer.down_proj_w)?;
        h = tape.add(h, mlp_out)?;
    }

    let final_h = tape.rmsnorm(h, weights.final_norm_w, cfg.rms_norm_eps)?;
    match weights.lm_head_w {
        Some(lm_w) => tape.matmul(final_h, lm_w),
        None => tape.matmul_rhs_t(final_h, weights.embed_tokens),
    }
}

/// Frozen Llama / Llama-3 base model with trainable LoRA adapters on `q_proj`, `k_proj`,
/// `v_proj`, and `o_proj`.
///
/// HuggingFace `[out, in]` linear projection weights are transposed on load into `[in, out]`
/// layout and stored on the internal [`Tape`] with `requires_grad = false`.
pub struct LlamaModel {
    cfg: LlamaConfig,
    lora_cfg: LoraConfig,
    lora_scaling: f32,
    tape: Tape,
    weights: LlamaWeights,
    frozen_params: BTreeMap<String, VarId>,
    lora_params: BTreeMap<String, VarId>,
}

impl LlamaModel {
    /// Load a Llama SafeTensors model directory and attach freshly initialized LoRA adapters.
    pub fn from_model_dir(
        model_dir: &Path,
        lora: LoraConfig,
        max_total_bytes: u64,
    ) -> Result<Self, String> {
        let cfg = LlamaConfig::from_model_dir(model_dir)?;
        let tensors = load_model_tensors(model_dir, max_total_bytes)?;
        Self::from_tensors(cfg, &tensors, lora)
    }

    /// Build a [`LlamaModel`] from pre-decoded HuggingFace SafeTensors weights (`[out, in]` linears).
    pub fn from_tensors(
        cfg: LlamaConfig,
        tensors: &BTreeMap<String, LoadedTensor>,
        lora: LoraConfig,
    ) -> Result<Self, String> {
        cfg.validate()?;
        let lora_scaling = lora.validate()?;
        let hidden = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let kv_dim = cfg
            .num_key_value_heads
            .checked_mul(cfg.head_dim)
            .ok_or_else(|| "llama num_key_value_heads * head_dim overflows usize".to_string())?;

        let mut tape = Tape::new();
        let mut frozen_params = BTreeMap::new();
        let mut lora_params = BTreeMap::new();

        let embed_tokens = load_frozen_tensor(
            &mut tape,
            tensors,
            &mut frozen_params,
            "model.embed_tokens.weight",
            &[cfg.vocab_size, hidden],
        )?;

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            let hf = format!("model.layers.{i}");
            let lp = format!("layers.{i}");
            let input_norm_w = load_frozen_tensor(
                &mut tape,
                tensors,
                &mut frozen_params,
                &format!("{hf}.input_layernorm.weight"),
                &[hidden],
            )?;
            let post_attn_norm_w = load_frozen_tensor(
                &mut tape,
                tensors,
                &mut frozen_params,
                &format!("{hf}.post_attention_layernorm.weight"),
                &[hidden],
            )?;

            let q_proj_w = load_frozen_linear(
                &mut tape,
                tensors,
                &mut frozen_params,
                &format!("{hf}.self_attn.q_proj.weight"),
                [hidden, hidden],
            )?;
            let k_proj_w = load_frozen_linear(
                &mut tape,
                tensors,
                &mut frozen_params,
                &format!("{hf}.self_attn.k_proj.weight"),
                [kv_dim, hidden],
            )?;
            let v_proj_w = load_frozen_linear(
                &mut tape,
                tensors,
                &mut frozen_params,
                &format!("{hf}.self_attn.v_proj.weight"),
                [kv_dim, hidden],
            )?;
            let o_proj_w = load_frozen_linear(
                &mut tape,
                tensors,
                &mut frozen_params,
                &format!("{hf}.self_attn.o_proj.weight"),
                [hidden, hidden],
            )?;

            let (q_proj_b, k_proj_b, v_proj_b, o_proj_b) = if cfg.attention_bias {
                (
                    Some(load_frozen_tensor(
                        &mut tape,
                        tensors,
                        &mut frozen_params,
                        &format!("{hf}.self_attn.q_proj.bias"),
                        &[hidden],
                    )?),
                    Some(load_frozen_tensor(
                        &mut tape,
                        tensors,
                        &mut frozen_params,
                        &format!("{hf}.self_attn.k_proj.bias"),
                        &[kv_dim],
                    )?),
                    Some(load_frozen_tensor(
                        &mut tape,
                        tensors,
                        &mut frozen_params,
                        &format!("{hf}.self_attn.v_proj.bias"),
                        &[kv_dim],
                    )?),
                    Some(load_frozen_tensor(
                        &mut tape,
                        tensors,
                        &mut frozen_params,
                        &format!("{hf}.self_attn.o_proj.bias"),
                        &[hidden],
                    )?),
                )
            } else {
                (None, None, None, None)
            };

            let q_lora = init_lora_pair(
                &mut tape,
                &mut lora_params,
                &format!("{lp}.self_attn.q_proj"),
                hidden,
                hidden,
                lora.rank,
                mix_seed(lora.seed, i, 1),
            )?;
            let k_lora = init_lora_pair(
                &mut tape,
                &mut lora_params,
                &format!("{lp}.self_attn.k_proj"),
                hidden,
                kv_dim,
                lora.rank,
                mix_seed(lora.seed, i, 2),
            )?;
            let v_lora = init_lora_pair(
                &mut tape,
                &mut lora_params,
                &format!("{lp}.self_attn.v_proj"),
                hidden,
                kv_dim,
                lora.rank,
                mix_seed(lora.seed, i, 3),
            )?;
            let o_lora = init_lora_pair(
                &mut tape,
                &mut lora_params,
                &format!("{lp}.self_attn.o_proj"),
                hidden,
                hidden,
                lora.rank,
                mix_seed(lora.seed, i, 4),
            )?;

            let gate_proj_w = load_frozen_linear(
                &mut tape,
                tensors,
                &mut frozen_params,
                &format!("{hf}.mlp.gate_proj.weight"),
                [inter, hidden],
            )?;
            let up_proj_w = load_frozen_linear(
                &mut tape,
                tensors,
                &mut frozen_params,
                &format!("{hf}.mlp.up_proj.weight"),
                [inter, hidden],
            )?;
            let down_proj_w = load_frozen_linear(
                &mut tape,
                tensors,
                &mut frozen_params,
                &format!("{hf}.mlp.down_proj.weight"),
                [hidden, inter],
            )?;

            layers.push(LlamaLayerWeights {
                input_norm_w,
                post_attn_norm_w,
                q_proj_w,
                q_proj_b,
                q_lora,
                k_proj_w,
                k_proj_b,
                k_lora,
                v_proj_w,
                v_proj_b,
                v_lora,
                o_proj_w,
                o_proj_b,
                o_lora,
                gate_proj_w,
                up_proj_w,
                down_proj_w,
            });
        }

        let final_norm_w = load_frozen_tensor(
            &mut tape,
            tensors,
            &mut frozen_params,
            "model.norm.weight",
            &[hidden],
        )?;
        let lm_head_w = if cfg.tie_word_embeddings {
            None
        } else {
            Some(load_frozen_linear(
                &mut tape,
                tensors,
                &mut frozen_params,
                "lm_head.weight",
                [cfg.vocab_size, hidden],
            )?)
        };

        Ok(Self {
            cfg,
            lora_cfg: lora,
            lora_scaling,
            tape,
            weights: LlamaWeights {
                embed_tokens,
                layers,
                final_norm_w,
                lm_head_w,
            },
            frozen_params,
            lora_params,
        })
    }

    /// Borrow the model architecture configuration.
    pub fn config(&self) -> &LlamaConfig {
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

    /// Release all non-leaf activations from the internal [`Tape`].
    pub fn clear_non_leaf(&mut self) {
        self.tape.clear_non_leaf();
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
    use crate::optim::AdamConfig;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(label: &str) -> Self {
            let seq = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "localtune_llama_test_{label}_{}_{}",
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

    fn bits_vec(data: &[f32]) -> Vec<u32> {
        data.iter().map(|v| v.to_bits()).collect()
    }

    fn write_tiny_llama_fixture(
        dir: &Path,
        tie_word_embeddings: bool,
        attention_bias: bool,
        llama3_scaling: bool,
    ) {
        let vocab = 24usize;
        let hidden = 16usize;
        let inter = 32usize;
        let layers = 2usize;
        let heads = 4usize;
        let kv_heads = 2usize;
        let head_dim = 4usize;
        let kv_dim = kv_heads * head_dim;
        let max_pos = 16usize;

        let rope_scaling_json = if llama3_scaling {
            "  \"rope_scaling\": {\n    \"rope_type\": \"llama3\",\n    \"factor\": 8.0,\n    \"low_freq_factor\": 1.0,\n    \"high_freq_factor\": 4.0,\n    \"original_max_position_embeddings\": 8\n  },\n"
        } else {
            ""
        };
        let rope_theta = if llama3_scaling { 500_000.0 } else { 10_000.0 };
        let config = format!(
            "{{\n  \"model_type\": \"llama\",\n  \"vocab_size\": {vocab},\n  \"hidden_size\": {hidden},\n  \"intermediate_size\": {inter},\n  \"num_hidden_layers\": {layers},\n  \"num_attention_heads\": {heads},\n  \"num_key_value_heads\": {kv_heads},\n  \"head_dim\": {head_dim},\n  \"max_position_embeddings\": {max_pos},\n  \"rms_norm_eps\": 1e-6,\n  \"rope_theta\": {rope_theta},\n  \"hidden_act\": \"silu\",\n  \"tie_word_embeddings\": {tie_word_embeddings},\n{rope_scaling_json}  \"attention_bias\": {attention_bias}\n}}\n"
        );
        fs::write(dir.join("config.json"), config).unwrap();

        let mut tensors: BTreeMap<String, (Vec<usize>, Vec<f32>)> = BTreeMap::new();
        tensors.insert(
            "model.embed_tokens.weight".to_string(),
            (
                vec![vocab, hidden],
                make_pattern(1, vocab * hidden, 0.1, 0.0),
            ),
        );
        for i in 0..layers {
            let s = 100 + (i as u64) * 30;
            let p = format!("model.layers.{i}");
            tensors.insert(
                format!("{p}.input_layernorm.weight"),
                (vec![hidden], make_pattern(s + 1, hidden, 0.02, 1.0)),
            );
            tensors.insert(
                format!("{p}.post_attention_layernorm.weight"),
                (vec![hidden], make_pattern(s + 2, hidden, 0.02, 1.0)),
            );
            // HuggingFace linear layout is [out, in].
            tensors.insert(
                format!("{p}.self_attn.q_proj.weight"),
                (
                    vec![hidden, hidden],
                    make_pattern(s + 3, hidden * hidden, 0.1, 0.0),
                ),
            );
            tensors.insert(
                format!("{p}.self_attn.k_proj.weight"),
                (
                    vec![kv_dim, hidden],
                    make_pattern(s + 4, kv_dim * hidden, 0.1, 0.0),
                ),
            );
            tensors.insert(
                format!("{p}.self_attn.v_proj.weight"),
                (
                    vec![kv_dim, hidden],
                    make_pattern(s + 5, kv_dim * hidden, 0.1, 0.0),
                ),
            );
            tensors.insert(
                format!("{p}.self_attn.o_proj.weight"),
                (
                    vec![hidden, hidden],
                    make_pattern(s + 6, hidden * hidden, 0.1, 0.0),
                ),
            );
            if attention_bias {
                tensors.insert(
                    format!("{p}.self_attn.q_proj.bias"),
                    (vec![hidden], make_pattern(s + 7, hidden, 0.02, 0.0)),
                );
                tensors.insert(
                    format!("{p}.self_attn.k_proj.bias"),
                    (vec![kv_dim], make_pattern(s + 8, kv_dim, 0.02, 0.0)),
                );
                tensors.insert(
                    format!("{p}.self_attn.v_proj.bias"),
                    (vec![kv_dim], make_pattern(s + 9, kv_dim, 0.02, 0.0)),
                );
                tensors.insert(
                    format!("{p}.self_attn.o_proj.bias"),
                    (vec![hidden], make_pattern(s + 10, hidden, 0.02, 0.0)),
                );
            }
            tensors.insert(
                format!("{p}.mlp.gate_proj.weight"),
                (
                    vec![inter, hidden],
                    make_pattern(s + 11, inter * hidden, 0.1, 0.0),
                ),
            );
            tensors.insert(
                format!("{p}.mlp.up_proj.weight"),
                (
                    vec![inter, hidden],
                    make_pattern(s + 12, inter * hidden, 0.1, 0.0),
                ),
            );
            tensors.insert(
                format!("{p}.mlp.down_proj.weight"),
                (
                    vec![hidden, inter],
                    make_pattern(s + 13, hidden * inter, 0.1, 0.0),
                ),
            );
        }
        tensors.insert(
            "model.norm.weight".to_string(),
            (vec![hidden], make_pattern(900, hidden, 0.02, 1.0)),
        );
        if !tie_word_embeddings {
            tensors.insert(
                "lm_head.weight".to_string(),
                (
                    vec![vocab, hidden],
                    make_pattern(901, vocab * hidden, 0.1, 0.0),
                ),
            );
        }
        write_safetensors(&dir.join("model.safetensors"), &tensors);
    }

    #[test]
    fn untied_llama3_rope_scaling_two_step_sft_lora() {
        let model_dir = TempDir::new("llama3_untied");
        write_tiny_llama_fixture(model_dir.path(), false, false, true);

        let lora = LoraConfig {
            rank: 2,
            alpha: 4.0,
            seed: 17,
        };
        let mut model =
            LlamaModel::from_model_dir(model_dir.path(), lora, 16 * 1024 * 1024).unwrap();
        assert!(!model.config().tie_word_embeddings);
        assert!(model.config().rope_scaling.is_some());
        let digest_before = model.frozen_base_digest();
        let snap_init = model.snapshot_adapters();
        assert_eq!(snap_init.len(), 16); // 2 layers * (q,k,v,o) * (A,B)

        for s in snap_init.iter().filter(|s| s.name.ends_with(".lora_B")) {
            assert!(s.data.iter().all(|&v| v == 0.0));
        }

        let mut optim = Adam::new(AdamConfig {
            lr: 5e-3,
            ..AdamConfig::default()
        });
        let input_ids = [1usize, 4, 7, 10, 2];
        let targets = [4i64, 7, 10, 2, -100];

        let loss1 = model.train_step(&mut optim, &input_ids, &targets).unwrap();
        assert!(loss1.is_finite() && loss1 > 0.0);
        assert!(model.all_frozen_grads_none());
        assert_eq!(model.frozen_base_digest(), digest_before);
        let snap_step1 = model.snapshot_adapters();

        let mut b_nonzero = 0usize;
        for s in snap_step1.iter().filter(|s| s.name.ends_with(".lora_B")) {
            assert!(s.data.iter().any(|&v| v != 0.0), "{} stayed zero", s.name);
            b_nonzero += 1;
        }
        assert_eq!(b_nonzero, 8);

        let loss2 = model.train_step(&mut optim, &input_ids, &targets).unwrap();
        assert!(loss2.is_finite() && loss2 > 0.0);
        assert!(model.all_frozen_grads_none());
        assert_eq!(model.frozen_base_digest(), digest_before);
        let snap_step2 = model.snapshot_adapters();

        for (s1, s2) in snap_step1.iter().zip(snap_step2.iter()) {
            assert_eq!(s1.name, s2.name);
            if s1.name.ends_with(".lora_B") {
                assert_ne!(
                    bits_vec(&s1.data),
                    bits_vec(&s2.data),
                    "{} did not update on step 2",
                    s1.name
                );
            }
        }
        assert_eq!(optim.step_num(), 2);

        let leaf_count_before = model.tape().len();
        let eval_a = model.eval_loss(&input_ids, &targets).unwrap();
        let eval_b = model.eval_loss(&input_ids, &targets).unwrap();
        assert!(eval_a.is_finite() && eval_a > 0.0);
        assert_eq!(eval_a.to_bits(), eval_b.to_bits());
        assert_eq!(model.tape().len(), leaf_count_before);
        assert!(model.all_frozen_grads_none());
        assert!(model.tape().is_grad_enabled());
        assert_eq!(model.snapshot_adapters(), snap_step2);
    }

    #[test]
    fn tied_head_with_attention_bias_two_step_sft_lora() {
        let model_dir = TempDir::new("llama_tied_bias");
        write_tiny_llama_fixture(model_dir.path(), true, true, false);

        let lora = LoraConfig {
            rank: 2,
            alpha: 4.0,
            seed: 29,
        };
        let mut model =
            LlamaModel::from_model_dir(model_dir.path(), lora, 16 * 1024 * 1024).unwrap();
        assert!(model.config().tie_word_embeddings);
        assert!(model.config().attention_bias);
        assert!(model.config().rope_scaling.is_none());

        let digest_before = model.frozen_base_digest();
        let init_snaps = model.snapshot_adapters();
        let mut optim = Adam::new(AdamConfig {
            lr: 4e-3,
            ..AdamConfig::default()
        });
        let input_ids = [0usize, 3, 6, 9];
        let targets = [3i64, 6, 9, 12];

        let loss1 = model.train_step(&mut optim, &input_ids, &targets).unwrap();
        assert!(loss1.is_finite() && loss1 > 0.0);
        assert!(model.all_frozen_grads_none());
        assert_eq!(model.frozen_base_digest(), digest_before);
        let snap1 = model.snapshot_adapters();

        for s in snap1.iter().filter(|s| s.name.ends_with(".lora_B")) {
            assert!(s.data.iter().any(|&v| v != 0.0), "{} stayed zero", s.name);
        }

        let loss2 = model.train_step(&mut optim, &input_ids, &targets).unwrap();
        assert!(loss2.is_finite() && loss2 > 0.0);
        assert!(model.all_frozen_grads_none());
        assert_eq!(model.frozen_base_digest(), digest_before);
        let snap2 = model.snapshot_adapters();

        for (s1, s2) in snap1.iter().zip(snap2.iter()) {
            if s1.name.ends_with(".lora_B") {
                assert_ne!(bits_vec(&s1.data), bits_vec(&s2.data));
            }
        }

        // Snapshot restore must be exact and invalid snapshots must fail without mutation.
        let mut bad = init_snaps.clone();
        bad[0].data[0] = f32::NAN;
        assert!(model.load_adapters(&bad).is_err());
        assert_eq!(model.snapshot_adapters(), snap2);

        model.load_adapters(&snap1).unwrap();
        assert_eq!(model.snapshot_adapters(), snap1);
        assert_eq!(
            model.eval_loss(&input_ids, &targets).unwrap().to_bits(),
            loss2.to_bits()
        );
    }

    #[test]
    fn rejects_invalid_rope_scaling_and_bad_shapes() {
        let bad_dir = TempDir::new("llama_bad_cfg");
        fs::write(
            bad_dir.path().join("config.json"),
            r#"{"model_type":"llama","vocab_size":8,"hidden_size":8,"intermediate_size":16,"num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":2,"max_position_embeddings":8,"rope_scaling":{"rope_type":"yarn","factor":4.0,"low_freq_factor":1.0,"high_freq_factor":4.0,"original_max_position_embeddings":4}}"#,
        )
        .unwrap();
        assert!(LlamaConfig::from_model_dir(bad_dir.path()).is_err());

        let bad_rs = LlamaRopeScaling {
            factor: 8.0,
            low_freq_factor: 4.0,
            high_freq_factor: 2.0,
            original_max_position_embeddings: 8,
        };
        assert!(bad_rs.validate().is_err());

        let cfg = LlamaConfig {
            vocab_size: 8,
            hidden_size: 8,
            intermediate_size: 16,
            num_hidden_layers: 1,
            num_attention_heads: 2,
            num_key_value_heads: 2,
            head_dim: 4,
            rms_norm_eps: 1e-6,
            rope_theta: 10_000.0,
            max_position_embeddings: 8,
            tie_word_embeddings: true,
            attention_bias: false,
            rope_scaling: None,
        };
        let empty = BTreeMap::new();
        assert!(LlamaModel::from_tensors(cfg, &empty, LoraConfig::default()).is_err());
    }
}
