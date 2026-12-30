// SPDX-License-Identifier: Apache-2.0
//! Pure-Rust Gemma 3 text SFT LoRA model and trainer built on [`crate::autograd::Tape`].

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
const DEFAULT_ROPE_THETA: f32 = 1_000_000.0;
const DEFAULT_ROPE_LOCAL_BASE_FREQ: f32 = 10_000.0;

/// Architectural configuration for a text-only Gemma 3 causal language model (`gemma3_text`).
#[derive(Debug, Clone, PartialEq)]
pub struct GemmaConfig {
    /// Vocabulary size (`vocab_size`).
    pub vocab_size: usize,
    /// Transformer hidden dimension (`hidden_size`).
    pub hidden_size: usize,
    /// GeGLU MLP intermediate dimension (`intermediate_size`).
    pub intermediate_size: usize,
    /// Number of decoder blocks (`num_hidden_layers`).
    pub num_hidden_layers: usize,
    /// Number of query attention heads (`num_attention_heads`).
    pub num_attention_heads: usize,
    /// Number of key/value attention heads (`num_key_value_heads`).
    pub num_key_value_heads: usize,
    /// Per-head dimension (`head_dim`, may differ from `hidden_size / num_attention_heads`).
    pub head_dim: usize,
    /// Maximum context length (`max_position_embeddings`).
    pub max_position_embeddings: usize,
    /// RMSNorm epsilon (`rms_norm_eps`).
    pub rms_norm_eps: f32,
    /// Pre-attention scaling divisor (`query_pre_attn_scalar`; scale = `1 / sqrt(scalar)`).
    pub query_pre_attn_scalar: f32,
    /// Global attention RoPE frequency base (`rope_theta`).
    pub rope_theta: f32,
    /// Local / sliding attention RoPE frequency base (`rope_local_base_freq`).
    pub rope_local_base_freq: f32,
    /// Per-layer attention type (`"sliding_attention"` or `"full_attention"`).
    ///
    /// Selects `rope_local_base_freq` vs `rope_theta` per layer; full causal attention is used on
    /// [`Tape`] because no sliding-window mask op is exposed.
    pub layer_types: Vec<String>,
    /// Whether `lm_head.weight` is tied to `model.embed_tokens.weight`.
    pub tie_word_embeddings: bool,
}

impl GemmaConfig {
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
            return Err("gemma config dimensions must all be positive".to_string());
        }
        if self.num_attention_heads % self.num_key_value_heads != 0 {
            return Err(format!(
                "gemma num_attention_heads ({}) must be divisible by num_key_value_heads ({})",
                self.num_attention_heads, self.num_key_value_heads
            ));
        }
        if self.head_dim % 2 != 0 {
            return Err(format!(
                "gemma head_dim ({}) must be even for RoPE",
                self.head_dim
            ));
        }
        if self
            .num_attention_heads
            .checked_mul(self.head_dim)
            .is_none()
        {
            return Err("gemma num_attention_heads * head_dim overflows usize".to_string());
        }
        if !self.rms_norm_eps.is_finite() || self.rms_norm_eps <= 0.0 {
            return Err(format!("gemma invalid rms_norm_eps {}", self.rms_norm_eps));
        }
        if !self.query_pre_attn_scalar.is_finite() || self.query_pre_attn_scalar <= 0.0 {
            return Err(format!(
                "gemma invalid query_pre_attn_scalar {}",
                self.query_pre_attn_scalar
            ));
        }
        if !self.rope_theta.is_finite() || self.rope_theta <= 0.0 {
            return Err(format!("gemma invalid rope_theta {}", self.rope_theta));
        }
        if !self.rope_local_base_freq.is_finite() || self.rope_local_base_freq <= 0.0 {
            return Err(format!(
                "gemma invalid rope_local_base_freq {}",
                self.rope_local_base_freq
            ));
        }
        if !self.layer_types.is_empty() && self.layer_types.len() != self.num_hidden_layers {
            return Err(format!(
                "gemma layer_types len ({}) must equal num_hidden_layers ({})",
                self.layer_types.len(),
                self.num_hidden_layers
            ));
        }
        for lt in &self.layer_types {
            if lt != "sliding_attention" && lt != "full_attention" {
                return Err(format!("gemma unsupported layer_type '{lt}'"));
            }
        }
        Ok(())
    }

    /// Parse and validate `config.json` from a local Gemma 3 text model directory.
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
            .filter(|mt| !mt.eq_ignore_ascii_case("gemma3_text"))
        {
            return Err(format!("expected gemma3_text model_type, got '{mt}'"));
        }
        if let Some(act) = obj
            .get("hidden_activation")
            .and_then(JsonValue::as_str)
            .filter(|act| {
                !act.eq_ignore_ascii_case("gelu_pytorch_tanh")
                    && !act.eq_ignore_ascii_case("gelu_tanh")
                    && !act.eq_ignore_ascii_case("gelu")
            })
        {
            return Err(format!("gemma unsupported hidden_activation '{act}'"));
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
        let query_pre_attn_scalar =
            optional_f32(obj, "query_pre_attn_scalar")?.unwrap_or(head_dim as f32);
        let rope_theta = optional_f32(obj, "rope_theta")?.unwrap_or(DEFAULT_ROPE_THETA);
        let rope_local_base_freq =
            optional_f32(obj, "rope_local_base_freq")?.unwrap_or(DEFAULT_ROPE_LOCAL_BASE_FREQ);
        let tie_word_embeddings = optional_bool(obj, "tie_word_embeddings")?.unwrap_or(true);
        let layer_types = match obj.get("layer_types") {
            Some(v) if !matches!(v, JsonValue::Null) => {
                let arr = v
                    .as_array()
                    .ok_or_else(|| "config field 'layer_types' must be an array".to_string())?;
                arr.iter()
                    .map(|item| {
                        item.as_str()
                            .map(str::to_string)
                            .ok_or_else(|| "layer_types entries must be strings".to_string())
                    })
                    .collect::<Result<Vec<_>, _>>()?
            }
            _ => vec!["sliding_attention".to_string(); num_hidden_layers],
        };

        let cfg = Self {
            vocab_size,
            hidden_size,
            intermediate_size,
            num_hidden_layers,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            max_position_embeddings,
            rms_norm_eps,
            query_pre_attn_scalar,
            rope_theta,
            rope_local_base_freq,
            layer_types,
            tie_word_embeddings,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    fn rope_theta_for_layer(&self, layer_idx: usize) -> f32 {
        let is_sliding = self
            .layer_types
            .get(layer_idx)
            .map_or(true, |lt| lt == "sliding_attention");
        if is_sliding {
            self.rope_local_base_freq
        } else {
            self.rope_theta
        }
    }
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

struct GemmaLayerWeights {
    input_norm_w: VarId,
    post_attn_norm_w: VarId,
    pre_ff_norm_w: VarId,
    post_ff_norm_w: VarId,
    q_proj_w: VarId,
    q_lora: LoraPair,
    k_proj_w: VarId,
    k_lora: LoraPair,
    v_proj_w: VarId,
    v_lora: LoraPair,
    o_proj_w: VarId,
    o_lora: LoraPair,
    q_norm_w: Option<VarId>,
    k_norm_w: Option<VarId>,
    gate_proj_w: VarId,
    gate_lora: LoraPair,
    up_proj_w: VarId,
    up_lora: LoraPair,
    down_proj_w: VarId,
    down_lora: LoraPair,
}

struct GemmaWeights {
    embed_tokens: VarId,
    layers: Vec<GemmaLayerWeights>,
    final_norm_w: VarId,
    lm_head_w: Option<VarId>,
    ones_hidden: VarId,
    ones_head: Option<VarId>,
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
        .ok_or_else(|| format!("missing Gemma tensor '{name}'"))?;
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
        .ok_or_else(|| format!("missing Gemma tensor '{name}'"))?;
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
    lora: &LoraPair,
    lora_scaling: f32,
) -> Result<VarId, String> {
    let base = tape.matmul(x, weight)?;
    let la = tape.matmul(x, lora.a)?;
    let lab = tape.matmul(la, lora.b)?;
    let delta = tape.scale(lab, lora_scaling)?;
    tape.add(base, delta)
}

/// Gemma 3 RMSNorm multiplies by `(1.0 + weight)` (delta-parameterized scale), matching
/// `ops::rms_norm` in LocalTune's C++ Gemma backend without modifying `tensor::rmsnorm`.
fn gemma_rmsnorm(
    tape: &mut Tape,
    x: VarId,
    weight: VarId,
    ones: VarId,
    eps: f32,
) -> Result<VarId, String> {
    let eff_w = tape.add(weight, ones)?;
    tape.rmsnorm(x, eff_w, eps)
}

fn forward_logits_on_tape(
    tape: &mut Tape,
    cfg: &GemmaConfig,
    weights: &GemmaWeights,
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
    let q_dim = n_heads * head_dim;
    let kv_dim = n_kv_heads * head_dim;
    let attn_scale = 1.0_f32 / cfg.query_pre_attn_scalar.sqrt();
    let emb_scale = (cfg.hidden_size as f32).sqrt();

    let tok_emb = tape.embedding_lookup(weights.embed_tokens, input_ids)?;
    let mut h = tape.scale(tok_emb, emb_scale)?;

    for (layer_idx, layer) in weights.layers.iter().enumerate() {
        let norm1 = gemma_rmsnorm(
            tape,
            h,
            layer.input_norm_w,
            weights.ones_hidden,
            cfg.rms_norm_eps,
        )?;
        let mut q = lora_linear(tape, norm1, layer.q_proj_w, &layer.q_lora, lora_scaling)?;
        let mut k = lora_linear(tape, norm1, layer.k_proj_w, &layer.k_lora, lora_scaling)?;
        let v = lora_linear(tape, norm1, layer.v_proj_w, &layer.v_lora, lora_scaling)?;

        if let (Some(q_norm_w), Some(k_norm_w), Some(ones_head)) =
            (layer.q_norm_w, layer.k_norm_w, weights.ones_head)
        {
            let q_heads = tape.reshape(q, vec![seq_len * n_heads, head_dim])?;
            let q_normed = gemma_rmsnorm(tape, q_heads, q_norm_w, ones_head, cfg.rms_norm_eps)?;
            q = tape.reshape(q_normed, vec![seq_len, q_dim])?;

            let k_heads = tape.reshape(k, vec![seq_len * n_kv_heads, head_dim])?;
            let k_normed = gemma_rmsnorm(tape, k_heads, k_norm_w, ones_head, cfg.rms_norm_eps)?;
            k = tape.reshape(k_normed, vec![seq_len, kv_dim])?;
        }

        let rope_theta = cfg.rope_theta_for_layer(layer_idx);
        let q_rot = tape.rope_2d(
            q, seq_len, n_heads, head_dim, rope_theta, 0, 1.0, 1.0, 4.0, 0,
        )?;
        let k_rot = tape.rope_2d(
            k, seq_len, n_kv_heads, head_dim, rope_theta, 0, 1.0, 1.0, 4.0, 0,
        )?;

        let attn_out =
            tape.causal_self_attn(q_rot, k_rot, v, n_heads, n_kv_heads, head_dim, attn_scale)?;
        let o_out = lora_linear(tape, attn_out, layer.o_proj_w, &layer.o_lora, lora_scaling)?;
        let post_attn = gemma_rmsnorm(
            tape,
            o_out,
            layer.post_attn_norm_w,
            weights.ones_hidden,
            cfg.rms_norm_eps,
        )?;
        h = tape.add(h, post_attn)?;

        let pre_ff = gemma_rmsnorm(
            tape,
            h,
            layer.pre_ff_norm_w,
            weights.ones_hidden,
            cfg.rms_norm_eps,
        )?;
        let gate = lora_linear(
            tape,
            pre_ff,
            layer.gate_proj_w,
            &layer.gate_lora,
            lora_scaling,
        )?;
        let gate_act = tape.gelu_tanh(gate)?;
        let up = lora_linear(tape, pre_ff, layer.up_proj_w, &layer.up_lora, lora_scaling)?;
        let prod = tape.mul(gate_act, up)?;
        let down = lora_linear(
            tape,
            prod,
            layer.down_proj_w,
            &layer.down_lora,
            lora_scaling,
        )?;
        let post_ff = gemma_rmsnorm(
            tape,
            down,
            layer.post_ff_norm_w,
            weights.ones_hidden,
            cfg.rms_norm_eps,
        )?;
        h = tape.add(h, post_ff)?;
    }

    let final_h = gemma_rmsnorm(
        tape,
        h,
        weights.final_norm_w,
        weights.ones_hidden,
        cfg.rms_norm_eps,
    )?;
    match weights.lm_head_w {
        Some(lm_w) => tape.matmul(final_h, lm_w),
        None => tape.matmul_rhs_t(final_h, weights.embed_tokens),
    }
}

/// Frozen Gemma 3 text base model with trainable LoRA adapters on attention (`q_proj`, `k_proj`,
/// `v_proj`, `o_proj`) and GeGLU MLP (`gate_proj`, `up_proj`, `down_proj`).
///
/// Matches LocalTune's C++ Gemma 3 semantics: embeddings are scaled by `sqrt(hidden_size)` and all
/// RMSNorm layers apply `(1.0 + weight)` scaling via a frozen `ones` leaf so raw checkpoint
/// weights stay untouched in `frozen_params`.
pub struct GemmaModel {
    cfg: GemmaConfig,
    lora_cfg: LoraConfig,
    lora_scaling: f32,
    tape: Tape,
    weights: GemmaWeights,
    frozen_params: BTreeMap<String, VarId>,
    lora_params: BTreeMap<String, VarId>,
}

impl GemmaModel {
    /// Load a Gemma 3 text SafeTensors model directory and attach freshly initialized LoRA adapters.
    pub fn from_model_dir(
        model_dir: &Path,
        lora: LoraConfig,
        max_total_bytes: u64,
    ) -> Result<Self, String> {
        let cfg = GemmaConfig::from_model_dir(model_dir)?;
        let tensors = load_model_tensors(model_dir, max_total_bytes)?;
        Self::from_tensors(cfg, &tensors, lora)
    }

    /// Build a [`GemmaModel`] from pre-decoded HuggingFace SafeTensors weights (`[out, in]` linears).
    pub fn from_tensors(
        cfg: GemmaConfig,
        tensors: &BTreeMap<String, LoadedTensor>,
        lora: LoraConfig,
    ) -> Result<Self, String> {
        cfg.validate()?;
        let lora_scaling = lora.validate()?;
        let hidden = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let head_dim = cfg.head_dim;
        let q_dim = cfg
            .num_attention_heads
            .checked_mul(head_dim)
            .ok_or_else(|| "gemma num_attention_heads * head_dim overflows usize".to_string())?;
        let kv_dim = cfg
            .num_key_value_heads
            .checked_mul(head_dim)
            .ok_or_else(|| "gemma num_key_value_heads * head_dim overflows usize".to_string())?;

        let mut tape = Tape::new();
        let mut frozen_params = BTreeMap::new();
        let mut lora_params = BTreeMap::new();

        let ones_hidden = tape.param(vec![1.0_f32; hidden], vec![hidden], false)?;
        let mut ones_head: Option<VarId> = None;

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
            let pre_ff_norm_w = load_frozen_tensor(
                &mut tape,
                tensors,
                &mut frozen_params,
                &format!("{hf}.pre_feedforward_layernorm.weight"),
                &[hidden],
            )?;
            let post_ff_norm_w = load_frozen_tensor(
                &mut tape,
                tensors,
                &mut frozen_params,
                &format!("{hf}.post_feedforward_layernorm.weight"),
                &[hidden],
            )?;

            let q_proj_w = load_frozen_linear(
                &mut tape,
                tensors,
                &mut frozen_params,
                &format!("{hf}.self_attn.q_proj.weight"),
                [q_dim, hidden],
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
                [hidden, q_dim],
            )?;

            let q_norm_key = format!("{hf}.self_attn.q_norm.weight");
            let k_norm_key = format!("{hf}.self_attn.k_norm.weight");
            let (q_norm_w, k_norm_w) = match (
                tensors.contains_key(&q_norm_key),
                tensors.contains_key(&k_norm_key),
            ) {
                (true, true) => {
                    if ones_head.is_none() {
                        ones_head =
                            Some(tape.param(vec![1.0_f32; head_dim], vec![head_dim], false)?);
                    }
                    let qw = load_frozen_tensor(
                        &mut tape,
                        tensors,
                        &mut frozen_params,
                        &q_norm_key,
                        &[head_dim],
                    )?;
                    let kw = load_frozen_tensor(
                        &mut tape,
                        tensors,
                        &mut frozen_params,
                        &k_norm_key,
                        &[head_dim],
                    )?;
                    (Some(qw), Some(kw))
                }
                (false, false) => (None, None),
                _ => {
                    return Err(format!(
                        "gemma layer {i} must provide both q_norm and k_norm weights or neither"
                    ));
                }
            };

            let q_lora = init_lora_pair(
                &mut tape,
                &mut lora_params,
                &format!("{lp}.self_attn.q_proj"),
                hidden,
                q_dim,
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
                q_dim,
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

            let gate_lora = init_lora_pair(
                &mut tape,
                &mut lora_params,
                &format!("{lp}.mlp.gate_proj"),
                hidden,
                inter,
                lora.rank,
                mix_seed(lora.seed, i, 5),
            )?;
            let up_lora = init_lora_pair(
                &mut tape,
                &mut lora_params,
                &format!("{lp}.mlp.up_proj"),
                hidden,
                inter,
                lora.rank,
                mix_seed(lora.seed, i, 6),
            )?;
            let down_lora = init_lora_pair(
                &mut tape,
                &mut lora_params,
                &format!("{lp}.mlp.down_proj"),
                inter,
                hidden,
                lora.rank,
                mix_seed(lora.seed, i, 7),
            )?;

            layers.push(GemmaLayerWeights {
                input_norm_w,
                post_attn_norm_w,
                pre_ff_norm_w,
                post_ff_norm_w,
                q_proj_w,
                q_lora,
                k_proj_w,
                k_lora,
                v_proj_w,
                v_lora,
                o_proj_w,
                o_lora,
                q_norm_w,
                k_norm_w,
                gate_proj_w,
                gate_lora,
                up_proj_w,
                up_lora,
                down_proj_w,
                down_lora,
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
            weights: GemmaWeights {
                embed_tokens,
                layers,
                final_norm_w,
                lm_head_w,
                ones_hidden,
                ones_head,
            },
            frozen_params,
            lora_params,
        })
    }

    /// Borrow the model architecture configuration.
    pub fn config(&self) -> &GemmaConfig {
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
                "localtune_gemma_test_{label}_{}_{}",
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

    fn write_tiny_gemma_fixture(dir: &Path, tie_word_embeddings: bool, with_qk_norm: bool) {
        let vocab = 20usize;
        let hidden = 8usize;
        let inter = 16usize;
        let layers = 2usize;
        // Mirrors real Gemma 3 270M where num_attention_heads * head_dim != hidden_size.
        let heads = 4usize;
        let kv_heads = 2usize;
        let head_dim = 4usize;
        let q_dim = heads * head_dim;
        let kv_dim = kv_heads * head_dim;
        let max_pos = 16usize;

        let config = format!(
            "{{\n  \"model_type\": \"gemma3_text\",\n  \"vocab_size\": {vocab},\n  \"hidden_size\": {hidden},\n  \"intermediate_size\": {inter},\n  \"num_hidden_layers\": {layers},\n  \"num_attention_heads\": {heads},\n  \"num_key_value_heads\": {kv_heads},\n  \"head_dim\": {head_dim},\n  \"max_position_embeddings\": {max_pos},\n  \"rms_norm_eps\": 1e-6,\n  \"query_pre_attn_scalar\": 4.0,\n  \"rope_theta\": 1000000.0,\n  \"rope_local_base_freq\": 10000.0,\n  \"hidden_activation\": \"gelu_pytorch_tanh\",\n  \"layer_types\": [\"sliding_attention\", \"full_attention\"],\n  \"tie_word_embeddings\": {tie_word_embeddings}\n}}\n"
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
            let s = 200 + (i as u64) * 40;
            let p = format!("model.layers.{i}");
            // Gemma 3 RMSNorm weights are delta-parameterized around 0.0 -> effective scale (1 + w).
            tensors.insert(
                format!("{p}.input_layernorm.weight"),
                (vec![hidden], make_pattern(s + 1, hidden, 0.05, 0.0)),
            );
            tensors.insert(
                format!("{p}.post_attention_layernorm.weight"),
                (vec![hidden], make_pattern(s + 2, hidden, 0.05, 0.0)),
            );
            tensors.insert(
                format!("{p}.pre_feedforward_layernorm.weight"),
                (vec![hidden], make_pattern(s + 3, hidden, 0.05, 0.0)),
            );
            tensors.insert(
                format!("{p}.post_feedforward_layernorm.weight"),
                (vec![hidden], make_pattern(s + 4, hidden, 0.05, 0.0)),
            );
            tensors.insert(
                format!("{p}.self_attn.q_proj.weight"),
                (
                    vec![q_dim, hidden],
                    make_pattern(s + 5, q_dim * hidden, 0.1, 0.0),
                ),
            );
            tensors.insert(
                format!("{p}.self_attn.k_proj.weight"),
                (
                    vec![kv_dim, hidden],
                    make_pattern(s + 6, kv_dim * hidden, 0.1, 0.0),
                ),
            );
            tensors.insert(
                format!("{p}.self_attn.v_proj.weight"),
                (
                    vec![kv_dim, hidden],
                    make_pattern(s + 7, kv_dim * hidden, 0.1, 0.0),
                ),
            );
            tensors.insert(
                format!("{p}.self_attn.o_proj.weight"),
                (
                    vec![hidden, q_dim],
                    make_pattern(s + 8, hidden * q_dim, 0.1, 0.0),
                ),
            );
            if with_qk_norm {
                tensors.insert(
                    format!("{p}.self_attn.q_norm.weight"),
                    (vec![head_dim], make_pattern(s + 9, head_dim, 0.05, 0.0)),
                );
                tensors.insert(
                    format!("{p}.self_attn.k_norm.weight"),
                    (vec![head_dim], make_pattern(s + 10, head_dim, 0.05, 0.0)),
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
            (vec![hidden], make_pattern(950, hidden, 0.05, 0.0)),
        );
        if !tie_word_embeddings {
            tensors.insert(
                "lm_head.weight".to_string(),
                (
                    vec![vocab, hidden],
                    make_pattern(951, vocab * hidden, 0.1, 0.0),
                ),
            );
        }
        write_safetensors(&dir.join("model.safetensors"), &tensors);
    }

    #[test]
    fn two_step_gemma3_text_sft_lora_with_qk_norm() {
        let model_dir = TempDir::new("gemma3_qk_norm");
        write_tiny_gemma_fixture(model_dir.path(), true, true);

        let lora = LoraConfig {
            rank: 2,
            alpha: 4.0,
            seed: 31,
        };
        let mut model =
            GemmaModel::from_model_dir(model_dir.path(), lora, 16 * 1024 * 1024).unwrap();
        let digest_before = model.frozen_base_digest();
        let snap_init = model.snapshot_adapters();
        assert_eq!(snap_init.len(), 28); // 2 layers * 7 linear modules * (A, B)

        for s in snap_init.iter().filter(|s| s.name.ends_with(".lora_B")) {
            assert!(s.data.iter().all(|&v| v == 0.0));
        }

        let mut optim = Adam::new(AdamConfig {
            lr: 5e-3,
            ..AdamConfig::default()
        });
        let input_ids = [2usize, 5, 8, 11, 3];
        let targets = [5i64, 8, 11, 3, -100];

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
        assert_eq!(b_nonzero, 14);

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
    fn gemma3_rmsnorm_plus_one_and_untied_without_qk_norm() {
        let model_dir = TempDir::new("gemma3_untied");
        write_tiny_gemma_fixture(model_dir.path(), false, false);

        let lora = LoraConfig {
            rank: 2,
            alpha: 4.0,
            seed: 41,
        };
        let mut model =
            GemmaModel::from_model_dir(model_dir.path(), lora, 16 * 1024 * 1024).unwrap();
        assert!(!model.config().tie_word_embeddings);
        let digest_before = model.frozen_base_digest();
        let mut optim = Adam::new(AdamConfig {
            lr: 4e-3,
            ..AdamConfig::default()
        });
        let loss = model
            .train_step(&mut optim, &[1usize, 3, 7], &[3i64, 7, 9])
            .unwrap();
        assert!(loss.is_finite() && loss > 0.0);
        assert!(model.all_frozen_grads_none());
        assert_eq!(model.frozen_base_digest(), digest_before);

        // Verify zero-valued Gemma RMSNorm weight yields scale (1.0 + 0.0) = 1.0, not 0.0,
        // and verify sqrt(hidden_size) embedding scaling.
        let mut tape = Tape::new();
        let x = tape
            .param(vec![1.0_f32, 2.0, 3.0, 4.0], vec![1, 4], false)
            .unwrap();
        let zero_w = tape.param(vec![0.0_f32; 4], vec![4], false).unwrap();
        let ones = tape.param(vec![1.0_f32; 4], vec![4], false).unwrap();
        let y = gemma_rmsnorm(&mut tape, x, zero_w, ones, 1e-6).unwrap();
        let y_data = tape.data(y).unwrap();
        let rms = ((1.0_f64 + 4.0 + 9.0 + 16.0) / 4.0 + 1e-6).sqrt() as f32;
        assert!((y_data[0] - 1.0 / rms).abs() < 1e-5);
        assert!((y_data[3] - 4.0 / rms).abs() < 1e-5);

        let emb_table = tape
            .param(vec![0.5_f32, -0.25, 1.0, 2.0], vec![1, 4], false)
            .unwrap();
        let emb = tape.embedding_lookup(emb_table, &[0]).unwrap();
        let emb_scaled = tape.scale(emb, (4.0_f32).sqrt()).unwrap();
        assert_eq!(tape.data(emb_scaled).unwrap(), &[1.0, -0.5, 2.0, 4.0]);
    }

    #[test]
    fn snapshot_load_adapters_and_validation() {
        let model_dir = TempDir::new("gemma3_snap");
        write_tiny_gemma_fixture(model_dir.path(), true, true);
        let lora = LoraConfig {
            rank: 2,
            alpha: 4.0,
            seed: 55,
        };
        let mut model =
            GemmaModel::from_model_dir(model_dir.path(), lora, 16 * 1024 * 1024).unwrap();
        let init = model.snapshot_adapters();
        let mut optim = Adam::new(AdamConfig {
            lr: 5e-3,
            ..AdamConfig::default()
        });
        model
            .train_step(&mut optim, &[0usize, 2, 4], &[2i64, 4, 6])
            .unwrap();
        let after = model.snapshot_adapters();

        let mut bad = init.clone();
        bad[0].data[0] = f32::INFINITY;
        assert!(model.load_adapters(&bad).is_err());
        assert_eq!(model.snapshot_adapters(), after);

        let mut dup = init.clone();
        dup[1].name = dup[0].name.clone();
        assert!(model.load_adapters(&dup).is_err());
        assert_eq!(model.snapshot_adapters(), after);

        model.load_adapters(&init).unwrap();
        assert_eq!(model.snapshot_adapters(), init);

        // Inconsistent q_norm without k_norm must be rejected.
        let cfg = GemmaConfig::from_model_dir(model_dir.path()).unwrap();
        let mut tensors = load_model_tensors(model_dir.path(), 16 * 1024 * 1024).unwrap();
        tensors.remove("model.layers.0.self_attn.k_norm.weight");
        assert!(GemmaModel::from_tensors(cfg, &tensors, lora).is_err());
    }
}
