// SPDX-License-Identifier: Apache-2.0
//! Pure-Rust Qwen2/Qwen3 dense text LoRA model and trainer built on [`crate::autograd::Tape`].

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

use crate::autograd::{Tape, VarId};
use crate::gpt2::LoraConfig;
use crate::journal::TensorSnapshot;
use crate::json_lite::{parse_json_strict, JsonValue};
use crate::optim::Adam;
use crate::safetensors::{load_model_tensors, LoadedTensor};
use crate::sha256::Sha256;
use crate::tensor::Tensor;

const MAX_CONFIG_BYTES: u64 = 1024 * 1024;
const DEFAULT_MAX_POSITION_EMBEDDINGS: usize = 32_768;
const DEFAULT_RMS_NORM_EPS: f32 = 1e-6;
const DEFAULT_QWEN2_ROPE_THETA: f32 = 1_000_000.0;
const DEFAULT_QWEN3_ROPE_THETA: f32 = 10_000.0;
const DEFAULT_QWEN3_HEAD_DIM: usize = 128;

/// Architectural configuration for a dense Qwen2 or Qwen3 causal language model.
#[derive(Debug, Clone, PartialEq)]
pub struct QwenConfig {
    /// Model architecture tag (`"qwen2"` or `"qwen3"`).
    pub model_type: String,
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
    /// Explicit per-head dimension (`0` infers `128` for `qwen3` or `hidden_size / n_heads` for `qwen2`).
    pub head_dim: usize,
    /// Maximum supported context length (`max_position_embeddings`).
    pub max_position_embeddings: usize,
    /// RMSNorm epsilon (`rms_norm_eps`).
    pub rms_norm_eps: f32,
    /// RoPE base frequency (`rope_theta`).
    pub rope_theta: f32,
    /// Whether attention linear projections include bias terms (`attention_bias`).
    pub attention_bias: bool,
    /// Whether the LM head shares weights with `model.embed_tokens.weight` (`tie_word_embeddings`).
    pub tie_word_embeddings: bool,
}

impl QwenConfig {
    /// Resolve the effective per-head attention dimension.
    pub fn resolved_head_dim(&self) -> Result<usize, String> {
        if self.head_dim > 0 {
            return Ok(self.head_dim);
        }
        if self.model_type == "qwen3" {
            return Ok(DEFAULT_QWEN3_HEAD_DIM);
        }
        if self.num_attention_heads == 0 || self.hidden_size % self.num_attention_heads != 0 {
            return Err(format!(
                "qwen hidden_size ({}) must be divisible by num_attention_heads ({}) when head_dim is unset",
                self.hidden_size, self.num_attention_heads
            ));
        }
        Ok(self.hidden_size / self.num_attention_heads)
    }

    /// Return `true` when this configuration uses per-head Q/K RMSNorm (Qwen3).
    pub fn uses_qk_norm(&self) -> bool {
        self.model_type == "qwen3"
    }

    /// Validate internal architectural invariants.
    pub fn validate(&self) -> Result<(), String> {
        if self.model_type != "qwen2" && self.model_type != "qwen3" {
            return Err(format!(
                "unsupported qwen model_type '{}'; expected 'qwen2' or 'qwen3'",
                self.model_type
            ));
        }
        if self.model_type == "qwen2" && !self.attention_bias {
            return Err(
                "qwen2 requires Q/K/V attention biases (attention_bias = true)".to_string(),
            );
        }
        if self.vocab_size == 0
            || self.hidden_size == 0
            || self.intermediate_size == 0
            || self.num_hidden_layers == 0
            || self.num_attention_heads == 0
            || self.num_key_value_heads == 0
            || self.max_position_embeddings == 0
        {
            return Err("qwen config dimensions must all be positive".to_string());
        }
        let head_dim = self.resolved_head_dim()?;
        if head_dim == 0 || head_dim % 2 != 0 {
            return Err(format!(
                "qwen head_dim ({head_dim}) must be positive and even"
            ));
        }
        if self.num_attention_heads % self.num_key_value_heads != 0 {
            return Err(format!(
                "qwen num_attention_heads ({}) must be divisible by num_key_value_heads ({})",
                self.num_attention_heads, self.num_key_value_heads
            ));
        }
        self.num_attention_heads
            .checked_mul(head_dim)
            .ok_or_else(|| "qwen num_attention_heads * head_dim overflows usize".to_string())?;
        self.num_key_value_heads
            .checked_mul(head_dim)
            .ok_or_else(|| "qwen num_key_value_heads * head_dim overflows usize".to_string())?;
        if !self.rms_norm_eps.is_finite() || self.rms_norm_eps <= 0.0 {
            return Err(format!("qwen invalid rms_norm_eps {}", self.rms_norm_eps));
        }
        if !self.rope_theta.is_finite() || self.rope_theta <= 0.0 {
            return Err(format!("qwen invalid rope_theta {}", self.rope_theta));
        }
        Ok(())
    }

    /// Parse and validate `config.json` from a local Qwen2/Qwen3 model directory.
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

        let model_type = match obj.get("model_type") {
            Some(v) => v
                .as_str()
                .ok_or_else(|| "config field 'model_type' must be a string".to_string())?
                .to_ascii_lowercase(),
            None => "qwen2".to_string(),
        };
        if model_type != "qwen2" && model_type != "qwen3" {
            return Err(format!(
                "unsupported qwen model_type '{model_type}'; expected 'qwen2' or 'qwen3'"
            ));
        }
        if obj
            .get("hidden_act")
            .and_then(JsonValue::as_str)
            .is_some_and(|act| act != "silu")
        {
            return Err("qwen supports hidden_act='silu' only".to_string());
        }
        if let Some(val) = obj.get("attention_dropout") {
            let drop = val
                .as_f64()
                .ok_or_else(|| "config field 'attention_dropout' must be numeric".to_string())?;
            if drop != 0.0 {
                return Err("qwen attention_dropout must be 0".to_string());
            }
        }
        if obj.get("use_sliding_window").and_then(JsonValue::as_bool) == Some(true) {
            return Err("qwen sliding-window attention is not supported".to_string());
        }
        if obj
            .get("rope_scaling")
            .is_some_and(|v| !matches!(v, JsonValue::Null))
        {
            return Err("qwen non-default rope_scaling is not supported".to_string());
        }

        let vocab_size = required_usize(obj, "vocab_size")?;
        let hidden_size = required_usize(obj, "hidden_size")?;
        let intermediate_size = required_usize(obj, "intermediate_size")?;
        let num_hidden_layers = required_usize(obj, "num_hidden_layers")?;
        let num_attention_heads = required_usize(obj, "num_attention_heads")?;
        let num_key_value_heads = required_usize(obj, "num_key_value_heads")?;
        let head_dim = optional_nonneg_usize(obj, "head_dim", 0)?;
        let max_position_embeddings = optional_positive_usize(
            obj,
            "max_position_embeddings",
            DEFAULT_MAX_POSITION_EMBEDDINGS,
        )?;
        let rms_norm_eps = optional_f32(obj, "rms_norm_eps", DEFAULT_RMS_NORM_EPS)?;
        let default_theta = if model_type == "qwen3" {
            DEFAULT_QWEN3_ROPE_THETA
        } else {
            DEFAULT_QWEN2_ROPE_THETA
        };
        let rope_theta = optional_f32(obj, "rope_theta", default_theta)?;
        let attention_bias = optional_bool(obj, "attention_bias", model_type == "qwen2")?;
        let tie_word_embeddings = optional_bool(obj, "tie_word_embeddings", false)?;

        let cfg = Self {
            model_type,
            vocab_size,
            hidden_size,
            intermediate_size,
            num_hidden_layers,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            max_position_embeddings,
            rms_norm_eps,
            rope_theta,
            attention_bias,
            tie_word_embeddings,
        };
        cfg.validate()?;
        Ok(cfg)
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

fn optional_positive_usize(
    obj: &BTreeMap<String, JsonValue>,
    key: &str,
    default: usize,
) -> Result<usize, String> {
    match obj.get(key) {
        Some(val) => {
            let n = val
                .as_u64()
                .filter(|&v| v > 0)
                .ok_or_else(|| format!("config field '{key}' must be a positive integer"))?;
            usize::try_from(n).map_err(|_| format!("config field '{key}' exceeds platform usize"))
        }
        None => Ok(default),
    }
}

fn optional_nonneg_usize(
    obj: &BTreeMap<String, JsonValue>,
    key: &str,
    default: usize,
) -> Result<usize, String> {
    match obj.get(key) {
        Some(val) => {
            let n = val
                .as_u64()
                .ok_or_else(|| format!("config field '{key}' must be a non-negative integer"))?;
            usize::try_from(n).map_err(|_| format!("config field '{key}' exceeds platform usize"))
        }
        None => Ok(default),
    }
}

fn optional_f32(obj: &BTreeMap<String, JsonValue>, key: &str, default: f32) -> Result<f32, String> {
    match obj.get(key) {
        Some(val) => Ok(val
            .as_f64()
            .ok_or_else(|| format!("config field '{key}' must be a finite number"))?
            as f32),
        None => Ok(default),
    }
}

fn optional_bool(
    obj: &BTreeMap<String, JsonValue>,
    key: &str,
    default: bool,
) -> Result<bool, String> {
    match obj.get(key) {
        Some(val) => val
            .as_bool()
            .ok_or_else(|| format!("config field '{key}' must be a boolean")),
        None => Ok(default),
    }
}

struct LoraPair {
    a: VarId,
    b: VarId,
}

struct QwenLayerWeights {
    input_norm_w: VarId,
    post_norm_w: VarId,
    q_proj_w: VarId,
    q_proj_b: Option<VarId>,
    q_proj_lora: LoraPair,
    k_proj_w: VarId,
    k_proj_b: Option<VarId>,
    k_proj_lora: LoraPair,
    v_proj_w: VarId,
    v_proj_b: Option<VarId>,
    v_proj_lora: LoraPair,
    o_proj_w: VarId,
    o_proj_b: Option<VarId>,
    o_proj_lora: LoraPair,
    q_norm_w: Option<VarId>,
    k_norm_w: Option<VarId>,
    gate_proj_w: VarId,
    gate_proj_lora: LoraPair,
    up_proj_w: VarId,
    up_proj_lora: LoraPair,
    down_proj_w: VarId,
    down_proj_lora: LoraPair,
}

struct QwenWeights {
    embed_tokens: VarId,
    lm_head_w: Option<VarId>,
    layers: Vec<QwenLayerWeights>,
    final_norm_w: VarId,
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
        .ok_or_else(|| format!("missing Qwen tensor '{name}'"))?;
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
    lora_params.insert(format!("{prefix}.lora_A"), a);
    lora_params.insert(format!("{prefix}.lora_B"), b);
    Ok(LoraPair { a, b })
}

fn transpose_hf_linear(
    tensors: &mut BTreeMap<String, LoadedTensor>,
    name: &str,
    expected_hf_shape: [usize; 2],
) -> Result<(), String> {
    let t = tensors
        .get(name)
        .ok_or_else(|| format!("missing Qwen tensor '{name}'"))?;
    if t.shape != expected_hf_shape {
        return Err(format!(
            "tensor '{name}' HF shape {:?} does not match expected {:?}",
            t.shape, expected_hf_shape
        ));
    }
    let transposed = t.transpose_2d_f32()?;
    tensors.insert(name.to_string(), transposed);
    Ok(())
}

fn apply_lora_linear(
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
    let lo_a = tape.matmul(x, lora.a)?;
    let lo_ab = tape.matmul(lo_a, lora.b)?;
    let lo_delta = tape.scale(lo_ab, lora_scaling)?;
    tape.add(base_b, lo_delta)
}

fn apply_optional_head_norm(
    tape: &mut Tape,
    x: VarId,
    norm_w: Option<VarId>,
    seq_len: usize,
    n_heads: usize,
    head_dim: usize,
    eps: f32,
) -> Result<VarId, String> {
    let Some(w) = norm_w else {
        return Ok(x);
    };
    let packed_dim = n_heads
        .checked_mul(head_dim)
        .ok_or_else(|| "qwen packed head dimension overflows usize".to_string())?;
    let flat_heads = seq_len
        .checked_mul(n_heads)
        .ok_or_else(|| "qwen seq_len * n_heads overflows usize".to_string())?;
    let heads = tape.reshape(x, vec![flat_heads, head_dim])?;
    let normed = tape.rmsnorm(heads, w, eps)?;
    tape.reshape(normed, vec![seq_len, packed_dim])
}

fn forward_logits_on_tape(
    tape: &mut Tape,
    cfg: &QwenConfig,
    weights: &QwenWeights,
    head_dim: usize,
    lora_scaling: f32,
    input_ids: &[usize],
) -> Result<VarId, String> {
    if input_ids.is_empty() {
        return Err("forward_logits: input_ids must not be empty".to_string());
    }
    let seq_len = input_ids.len();
    if seq_len > cfg.max_position_embeddings {
        return Err(format!(
            "forward_logits: sequence length {seq_len} exceeds max_position_embeddings {}",
            cfg.max_position_embeddings
        ));
    }

    let n_heads = cfg.num_attention_heads;
    let n_kv_heads = cfg.num_key_value_heads;
    let attn_scale = 1.0_f32 / (head_dim as f32).sqrt();

    let mut h = tape.embedding_lookup(weights.embed_tokens, input_ids)?;

    for layer in &weights.layers {
        let ln1 = tape.rmsnorm(h, layer.input_norm_w, cfg.rms_norm_eps)?;

        let q_raw = apply_lora_linear(
            tape,
            ln1,
            layer.q_proj_w,
            layer.q_proj_b,
            &layer.q_proj_lora,
            lora_scaling,
        )?;
        let k_raw = apply_lora_linear(
            tape,
            ln1,
            layer.k_proj_w,
            layer.k_proj_b,
            &layer.k_proj_lora,
            lora_scaling,
        )?;
        let v = apply_lora_linear(
            tape,
            ln1,
            layer.v_proj_w,
            layer.v_proj_b,
            &layer.v_proj_lora,
            lora_scaling,
        )?;

        let q_normed = apply_optional_head_norm(
            tape,
            q_raw,
            layer.q_norm_w,
            seq_len,
            n_heads,
            head_dim,
            cfg.rms_norm_eps,
        )?;
        let k_normed = apply_optional_head_norm(
            tape,
            k_raw,
            layer.k_norm_w,
            seq_len,
            n_kv_heads,
            head_dim,
            cfg.rms_norm_eps,
        )?;

        let q_rope = tape.rope_2d(
            q_normed,
            seq_len,
            n_heads,
            head_dim,
            cfg.rope_theta,
            0,
            1.0,
            1.0,
            1.0,
            cfg.max_position_embeddings,
        )?;
        let k_rope = tape.rope_2d(
            k_normed,
            seq_len,
            n_kv_heads,
            head_dim,
            cfg.rope_theta,
            0,
            1.0,
            1.0,
            1.0,
            cfg.max_position_embeddings,
        )?;
        let attn_out =
            tape.causal_self_attn(q_rope, k_rope, v, n_heads, n_kv_heads, head_dim, attn_scale)?;
        let o_out = apply_lora_linear(
            tape,
            attn_out,
            layer.o_proj_w,
            layer.o_proj_b,
            &layer.o_proj_lora,
            lora_scaling,
        )?;
        h = tape.add(h, o_out)?;

        let ln2 = tape.rmsnorm(h, layer.post_norm_w, cfg.rms_norm_eps)?;
        let gate = apply_lora_linear(
            tape,
            ln2,
            layer.gate_proj_w,
            None,
            &layer.gate_proj_lora,
            lora_scaling,
        )?;
        let gate_act = tape.silu(gate)?;
        let up = apply_lora_linear(
            tape,
            ln2,
            layer.up_proj_w,
            None,
            &layer.up_proj_lora,
            lora_scaling,
        )?;
        let swiglu = tape.mul(gate_act, up)?;
        let down = apply_lora_linear(
            tape,
            swiglu,
            layer.down_proj_w,
            None,
            &layer.down_proj_lora,
            lora_scaling,
        )?;
        h = tape.add(h, down)?;
    }

    let final_h = tape.rmsnorm(h, weights.final_norm_w, cfg.rms_norm_eps)?;
    let head_w = weights.lm_head_w.unwrap_or(weights.embed_tokens);
    tape.matmul_rhs_t(final_h, head_w)
}

/// Frozen Qwen2/Qwen3 dense text base model with trainable LoRA adapters on all linear projections.
///
/// Base tensors live inside the internal [`Tape`] with `requires_grad = false`; only LoRA
/// adapters on `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, and `down_proj`
/// receive gradients and optimizer updates.
pub struct QwenModel {
    cfg: QwenConfig,
    head_dim: usize,
    lora_cfg: LoraConfig,
    lora_scaling: f32,
    tape: Tape,
    weights: QwenWeights,
    frozen_params: BTreeMap<String, VarId>,
    lora_params: BTreeMap<String, VarId>,
}

impl QwenModel {
    /// Load a HuggingFace Qwen2/Qwen3 SafeTensors directory and attach freshly initialized LoRA adapters.
    ///
    /// Linear weights in SafeTensors are validated in HuggingFace `[out, in]` layout and transposed
    /// into LocalTune `[in, out]` layout; `model.embed_tokens.weight` and optional `lm_head.weight`
    /// remain in `[vocab_size, hidden_size]` layout.
    pub fn from_model_dir(
        model_dir: &Path,
        lora: LoraConfig,
        max_total_bytes: u64,
    ) -> Result<Self, String> {
        let cfg = QwenConfig::from_model_dir(model_dir)?;
        let head_dim = cfg.resolved_head_dim()?;
        let hidden = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let q_dim = cfg
            .num_attention_heads
            .checked_mul(head_dim)
            .ok_or_else(|| "qwen q_dim overflows usize".to_string())?;
        let kv_dim = cfg
            .num_key_value_heads
            .checked_mul(head_dim)
            .ok_or_else(|| "qwen kv_dim overflows usize".to_string())?;

        let mut tensors = load_model_tensors(model_dir, max_total_bytes)?;
        for i in 0..cfg.num_hidden_layers {
            let prefix = format!("model.layers.{i}");
            transpose_hf_linear(
                &mut tensors,
                &format!("{prefix}.self_attn.q_proj.weight"),
                [q_dim, hidden],
            )?;
            transpose_hf_linear(
                &mut tensors,
                &format!("{prefix}.self_attn.k_proj.weight"),
                [kv_dim, hidden],
            )?;
            transpose_hf_linear(
                &mut tensors,
                &format!("{prefix}.self_attn.v_proj.weight"),
                [kv_dim, hidden],
            )?;
            transpose_hf_linear(
                &mut tensors,
                &format!("{prefix}.self_attn.o_proj.weight"),
                [hidden, q_dim],
            )?;
            transpose_hf_linear(
                &mut tensors,
                &format!("{prefix}.mlp.gate_proj.weight"),
                [inter, hidden],
            )?;
            transpose_hf_linear(
                &mut tensors,
                &format!("{prefix}.mlp.up_proj.weight"),
                [inter, hidden],
            )?;
            transpose_hf_linear(
                &mut tensors,
                &format!("{prefix}.mlp.down_proj.weight"),
                [hidden, inter],
            )?;
        }
        Self::from_tensors(cfg, &tensors, lora)
    }

    /// Build a [`QwenModel`] from pre-decoded SafeTensors weights in LocalTune `[in, out]` layout.
    ///
    /// `model.embed_tokens.weight` and optional `lm_head.weight` must have shape
    /// `[vocab_size, hidden_size]`; attention and MLP projection weights must have shape `[in, out]`.
    pub fn from_tensors(
        cfg: QwenConfig,
        tensors: &BTreeMap<String, LoadedTensor>,
        lora: LoraConfig,
    ) -> Result<Self, String> {
        cfg.validate()?;
        let lora_scaling = lora.validate()?;
        let head_dim = cfg.resolved_head_dim()?;
        let hidden = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let q_dim = cfg
            .num_attention_heads
            .checked_mul(head_dim)
            .ok_or_else(|| "qwen q_dim overflows usize".to_string())?;
        let kv_dim = cfg
            .num_key_value_heads
            .checked_mul(head_dim)
            .ok_or_else(|| "qwen kv_dim overflows usize".to_string())?;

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
        let lm_head_w = if cfg.tie_word_embeddings {
            None
        } else {
            Some(load_frozen_tensor(
                &mut tape,
                tensors,
                &mut frozen_params,
                "lm_head.weight",
                &[cfg.vocab_size, hidden],
            )?)
        };

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            let prefix = format!("model.layers.{i}");
            let input_norm_w = load_frozen_tensor(
                &mut tape,
                tensors,
                &mut frozen_params,
                &format!("{prefix}.input_layernorm.weight"),
                &[hidden],
            )?;
            let post_norm_w = load_frozen_tensor(
                &mut tape,
                tensors,
                &mut frozen_params,
                &format!("{prefix}.post_attention_layernorm.weight"),
                &[hidden],
            )?;

            let q_name = format!("{prefix}.self_attn.q_proj");
            let q_proj_w = load_frozen_tensor(
                &mut tape,
                tensors,
                &mut frozen_params,
                &format!("{q_name}.weight"),
                &[hidden, q_dim],
            )?;
            let q_proj_b = if cfg.attention_bias {
                Some(load_frozen_tensor(
                    &mut tape,
                    tensors,
                    &mut frozen_params,
                    &format!("{q_name}.bias"),
                    &[q_dim],
                )?)
            } else {
                None
            };
            let q_proj_lora = init_lora_pair(
                &mut tape,
                &mut lora_params,
                &q_name,
                hidden,
                q_dim,
                lora.rank,
                mix_seed(lora.seed, i, 1),
            )?;

            let k_name = format!("{prefix}.self_attn.k_proj");
            let k_proj_w = load_frozen_tensor(
                &mut tape,
                tensors,
                &mut frozen_params,
                &format!("{k_name}.weight"),
                &[hidden, kv_dim],
            )?;
            let k_proj_b = if cfg.attention_bias {
                Some(load_frozen_tensor(
                    &mut tape,
                    tensors,
                    &mut frozen_params,
                    &format!("{k_name}.bias"),
                    &[kv_dim],
                )?)
            } else {
                None
            };
            let k_proj_lora = init_lora_pair(
                &mut tape,
                &mut lora_params,
                &k_name,
                hidden,
                kv_dim,
                lora.rank,
                mix_seed(lora.seed, i, 2),
            )?;

            let v_name = format!("{prefix}.self_attn.v_proj");
            let v_proj_w = load_frozen_tensor(
                &mut tape,
                tensors,
                &mut frozen_params,
                &format!("{v_name}.weight"),
                &[hidden, kv_dim],
            )?;
            let v_proj_b = if cfg.attention_bias {
                Some(load_frozen_tensor(
                    &mut tape,
                    tensors,
                    &mut frozen_params,
                    &format!("{v_name}.bias"),
                    &[kv_dim],
                )?)
            } else {
                None
            };
            let v_proj_lora = init_lora_pair(
                &mut tape,
                &mut lora_params,
                &v_name,
                hidden,
                kv_dim,
                lora.rank,
                mix_seed(lora.seed, i, 3),
            )?;

            let o_name = format!("{prefix}.self_attn.o_proj");
            let o_proj_w = load_frozen_tensor(
                &mut tape,
                tensors,
                &mut frozen_params,
                &format!("{o_name}.weight"),
                &[q_dim, hidden],
            )?;
            let o_proj_b = if cfg.attention_bias && cfg.model_type == "qwen3" {
                Some(load_frozen_tensor(
                    &mut tape,
                    tensors,
                    &mut frozen_params,
                    &format!("{o_name}.bias"),
                    &[hidden],
                )?)
            } else {
                None
            };
            let o_proj_lora = init_lora_pair(
                &mut tape,
                &mut lora_params,
                &o_name,
                q_dim,
                hidden,
                lora.rank,
                mix_seed(lora.seed, i, 4),
            )?;

            let (q_norm_w, k_norm_w) = if cfg.uses_qk_norm() {
                (
                    Some(load_frozen_tensor(
                        &mut tape,
                        tensors,
                        &mut frozen_params,
                        &format!("{prefix}.self_attn.q_norm.weight"),
                        &[head_dim],
                    )?),
                    Some(load_frozen_tensor(
                        &mut tape,
                        tensors,
                        &mut frozen_params,
                        &format!("{prefix}.self_attn.k_norm.weight"),
                        &[head_dim],
                    )?),
                )
            } else {
                (None, None)
            };

            let gate_name = format!("{prefix}.mlp.gate_proj");
            let gate_proj_w = load_frozen_tensor(
                &mut tape,
                tensors,
                &mut frozen_params,
                &format!("{gate_name}.weight"),
                &[hidden, inter],
            )?;
            let gate_proj_lora = init_lora_pair(
                &mut tape,
                &mut lora_params,
                &gate_name,
                hidden,
                inter,
                lora.rank,
                mix_seed(lora.seed, i, 5),
            )?;

            let up_name = format!("{prefix}.mlp.up_proj");
            let up_proj_w = load_frozen_tensor(
                &mut tape,
                tensors,
                &mut frozen_params,
                &format!("{up_name}.weight"),
                &[hidden, inter],
            )?;
            let up_proj_lora = init_lora_pair(
                &mut tape,
                &mut lora_params,
                &up_name,
                hidden,
                inter,
                lora.rank,
                mix_seed(lora.seed, i, 6),
            )?;

            let down_name = format!("{prefix}.mlp.down_proj");
            let down_proj_w = load_frozen_tensor(
                &mut tape,
                tensors,
                &mut frozen_params,
                &format!("{down_name}.weight"),
                &[inter, hidden],
            )?;
            let down_proj_lora = init_lora_pair(
                &mut tape,
                &mut lora_params,
                &down_name,
                inter,
                hidden,
                lora.rank,
                mix_seed(lora.seed, i, 7),
            )?;

            layers.push(QwenLayerWeights {
                input_norm_w,
                post_norm_w,
                q_proj_w,
                q_proj_b,
                q_proj_lora,
                k_proj_w,
                k_proj_b,
                k_proj_lora,
                v_proj_w,
                v_proj_b,
                v_proj_lora,
                o_proj_w,
                o_proj_b,
                o_proj_lora,
                q_norm_w,
                k_norm_w,
                gate_proj_w,
                gate_proj_lora,
                up_proj_w,
                up_proj_lora,
                down_proj_w,
                down_proj_lora,
            });
        }

        let final_norm_w = load_frozen_tensor(
            &mut tape,
            tensors,
            &mut frozen_params,
            "model.norm.weight",
            &[hidden],
        )?;

        Ok(Self {
            cfg,
            head_dim,
            lora_cfg: lora,
            lora_scaling,
            tape,
            weights: QwenWeights {
                embed_tokens,
                lm_head_w,
                layers,
                final_norm_w,
            },
            frozen_params,
            lora_params,
        })
    }

    /// Borrow the model architecture configuration.
    pub fn config(&self) -> &QwenConfig {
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
            self.head_dim,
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
                self.head_dim,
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

    /// Evaluate mean cross-entropy loss under `with_no_grad` without mutating adapter weights.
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
                self.head_dim,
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
                "localtune_qwen_test_{label}_{}_{}",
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

    fn write_tiny_qwen_fixture(
        dir: &Path,
        model_type: &str,
        head_dim_cfg: usize,
        attention_bias: bool,
        tie_word_embeddings: bool,
        qk_norm: bool,
    ) {
        let vocab = 16usize;
        let hidden = 8usize;
        let inter = 16usize;
        let layers = 2usize;
        let n_heads = 4usize;
        let n_kv_heads = 2usize;
        let head_dim = if head_dim_cfg > 0 {
            head_dim_cfg
        } else {
            hidden / n_heads
        };
        let q_dim = n_heads * head_dim;
        let kv_dim = n_kv_heads * head_dim;
        let max_pos = 16usize;
        let rope_theta = if model_type == "qwen3" {
            10_000.0
        } else {
            1_000_000.0
        };

        let head_dim_line = if head_dim_cfg > 0 {
            format!("  \"head_dim\": {head_dim_cfg},\n")
        } else {
            String::new()
        };
        let config = format!(
            "{{\n  \"model_type\": \"{model_type}\",\n  \"vocab_size\": {vocab},\n  \"hidden_size\": {hidden},\n  \"intermediate_size\": {inter},\n  \"num_hidden_layers\": {layers},\n  \"num_attention_heads\": {n_heads},\n  \"num_key_value_heads\": {n_kv_heads},\n{head_dim_line}  \"max_position_embeddings\": {max_pos},\n  \"rms_norm_eps\": 1e-6,\n  \"rope_theta\": {rope_theta},\n  \"attention_bias\": {attention_bias},\n  \"tie_word_embeddings\": {tie_word_embeddings},\n  \"hidden_act\": \"silu\"\n}}\n"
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
        if !tie_word_embeddings {
            tensors.insert(
                "lm_head.weight".to_string(),
                (
                    vec![vocab, hidden],
                    make_pattern(2, vocab * hidden, 0.1, 0.0),
                ),
            );
        }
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
            // HuggingFace [out, in] layout.
            tensors.insert(
                format!("{p}.self_attn.q_proj.weight"),
                (
                    vec![q_dim, hidden],
                    make_pattern(s + 3, q_dim * hidden, 0.1, 0.0),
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
                    vec![hidden, q_dim],
                    make_pattern(s + 6, hidden * q_dim, 0.1, 0.0),
                ),
            );
            if attention_bias {
                tensors.insert(
                    format!("{p}.self_attn.q_proj.bias"),
                    (vec![q_dim], make_pattern(s + 7, q_dim, 0.01, 0.0)),
                );
                tensors.insert(
                    format!("{p}.self_attn.k_proj.bias"),
                    (vec![kv_dim], make_pattern(s + 8, kv_dim, 0.01, 0.0)),
                );
                tensors.insert(
                    format!("{p}.self_attn.v_proj.bias"),
                    (vec![kv_dim], make_pattern(s + 9, kv_dim, 0.01, 0.0)),
                );
                if model_type == "qwen3" {
                    tensors.insert(
                        format!("{p}.self_attn.o_proj.bias"),
                        (vec![hidden], make_pattern(s + 10, hidden, 0.01, 0.0)),
                    );
                }
            }
            if qk_norm {
                tensors.insert(
                    format!("{p}.self_attn.q_norm.weight"),
                    (vec![head_dim], make_pattern(s + 11, head_dim, 0.02, 1.0)),
                );
                tensors.insert(
                    format!("{p}.self_attn.k_norm.weight"),
                    (vec![head_dim], make_pattern(s + 12, head_dim, 0.02, 1.0)),
                );
            }
            tensors.insert(
                format!("{p}.mlp.gate_proj.weight"),
                (
                    vec![inter, hidden],
                    make_pattern(s + 13, inter * hidden, 0.1, 0.0),
                ),
            );
            tensors.insert(
                format!("{p}.mlp.up_proj.weight"),
                (
                    vec![inter, hidden],
                    make_pattern(s + 14, inter * hidden, 0.1, 0.0),
                ),
            );
            tensors.insert(
                format!("{p}.mlp.down_proj.weight"),
                (
                    vec![hidden, inter],
                    make_pattern(s + 15, hidden * inter, 0.1, 0.0),
                ),
            );
        }
        tensors.insert(
            "model.norm.weight".to_string(),
            (vec![hidden], make_pattern(900, hidden, 0.02, 1.0)),
        );
        write_safetensors(&dir.join("model.safetensors"), &tensors);
    }

    fn bits_vec(data: &[f32]) -> Vec<u32> {
        data.iter().map(|v| v.to_bits()).collect()
    }

    fn assert_two_steps_and_eval_no_grad(model: &mut QwenModel) {
        let digest_before = model.frozen_base_digest();
        let snap_init = model.snapshot_adapters();
        assert_eq!(snap_init.len(), 28); // 2 layers * 7 linear projections * (A, B)

        for s in &snap_init {
            if s.name.ends_with(".lora_B") {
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

        // Verify eval_loss is no-grad and preserves tape length and adapters.
        let before_eval = model.snapshot_adapters();
        let leaf_count_before = model.tape().len();
        let eval1 = model
            .eval_loss(&[2usize, 4, 6, 8], &[4i64, 6, 8, 10])
            .unwrap();
        let eval2 = model
            .eval_loss(&[2usize, 4, 6, 8], &[4i64, 6, 8, 10])
            .unwrap();
        assert!(eval1.is_finite() && eval1 > 0.0);
        assert_eq!(eval1.to_bits(), eval2.to_bits());
        assert_eq!(model.tape().len(), leaf_count_before);
        assert!(model.all_frozen_grads_none());
        assert_eq!(model.snapshot_adapters(), before_eval);
        assert!(model.tape().is_grad_enabled());
        assert_eq!(model.frozen_base_digest(), digest_before);
    }

    #[test]
    fn two_step_tied_qwen2_with_qkv_bias() {
        let model_dir = TempDir::new("qwen2_tied");
        write_tiny_qwen_fixture(model_dir.path(), "qwen2", 0, true, true, false);
        let lora = LoraConfig {
            rank: 2,
            alpha: 4.0,
            seed: 11,
        };
        let mut model =
            QwenModel::from_model_dir(model_dir.path(), lora, 16 * 1024 * 1024).unwrap();
        assert_eq!(model.config().model_type, "qwen2");
        assert!(model.config().attention_bias);
        assert!(model.config().tie_word_embeddings);
        assert_two_steps_and_eval_no_grad(&mut model);
    }

    #[test]
    fn two_step_untied_qwen3_with_qk_norm() {
        let model_dir = TempDir::new("qwen3_untied");
        // head_dim = 4 with 4 q heads -> q_dim = 16 != hidden_size = 8.
        write_tiny_qwen_fixture(model_dir.path(), "qwen3", 4, false, false, true);
        let lora = LoraConfig {
            rank: 2,
            alpha: 4.0,
            seed: 19,
        };
        let mut model =
            QwenModel::from_model_dir(model_dir.path(), lora, 16 * 1024 * 1024).unwrap();
        assert_eq!(model.config().model_type, "qwen3");
        assert!(!model.config().attention_bias);
        assert!(!model.config().tie_word_embeddings);
        assert!(model.config().uses_qk_norm());
        assert_two_steps_and_eval_no_grad(&mut model);
    }

    #[test]
    fn qwen2_requires_attention_bias_and_untied_requires_lm_head() {
        let no_bias = TempDir::new("qwen2_no_bias");
        write_tiny_qwen_fixture(no_bias.path(), "qwen2", 0, false, true, false);
        let lora = LoraConfig {
            rank: 2,
            alpha: 4.0,
            seed: 3,
        };
        assert!(QwenModel::from_model_dir(no_bias.path(), lora, 16 * 1024 * 1024).is_err());

        let missing_head = TempDir::new("qwen3_no_head");
        write_tiny_qwen_fixture(missing_head.path(), "qwen3", 4, false, true, true);
        let mut cfg = QwenConfig::from_model_dir(missing_head.path()).unwrap();
        cfg.tie_word_embeddings = false;
        let tensors = load_model_tensors(missing_head.path(), 16 * 1024 * 1024).unwrap();
        assert!(QwenModel::from_tensors(cfg, &tensors, lora).is_err());
    }
}
