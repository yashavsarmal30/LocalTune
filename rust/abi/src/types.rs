// SPDX-License-Identifier: Apache-2.0
//! Exact `#[repr(C)]` definitions mirroring `native/include/localtune/localtune.h`.

#![allow(non_camel_case_types)]
#![deny(unsafe_op_in_unsafe_fn)]

use std::ffi::c_char;

/// Public C ABI version (`LOCALTUNE_ABI_VERSION`).
pub const LOCALTUNE_ABI_VERSION: u32 = 1;

/// Public version string (`LOCALTUNE_VERSION_STRING`).
pub const LOCALTUNE_VERSION_STRING: &str = "0.1.0";

/// Opaque session handle owned by the Rust ABI provider.
#[repr(C)]
pub struct lt_session {
    pub(crate) inner: localtune_edge::session::Session,
    pub(crate) inspected: Option<localtune_edge::inspector::ModelInspection>,
    pub(crate) planned: bool,
}

/// Opaque loaded model handle owned by the Rust ABI provider.
#[repr(C)]
pub struct lt_model {
    pub(crate) model_dir: std::path::PathBuf,
    pub(crate) family: lt_model_family,
    pub(crate) max_bytes: u64,
    pub(crate) trainable_tensors: usize,
    pub(crate) lora_ready: bool,
}

/// Opaque tokenizer handle owned by the Rust ABI provider.
#[repr(C)]
pub struct lt_tokenizer {
    pub(crate) inner: localtune_edge::tokenizer::BpeTokenizer,
}

/// Single-execution opaque job result handle.
#[repr(C)]
pub struct lt_job_result {
    pub(crate) status: lt_status,
    pub(crate) json: std::ffi::CString,
    pub(crate) error: std::ffi::CString,
}

/// Status codes matching `enum lt_status`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum lt_status {
    LT_STATUS_OK = 0,
    LT_STATUS_INVALID_ARGUMENT = 1,
    LT_STATUS_INVALID_STATE = 2,
    LT_STATUS_UNSUPPORTED = 3,
    LT_STATUS_BUDGET_REFUSED = 4,
    LT_STATUS_DATA_ERROR = 5,
    LT_STATUS_IO_ERROR = 6,
    LT_STATUS_NUMERIC_ERROR = 7,
    LT_STATUS_BUFFER_TOO_SMALL = 8,
    LT_STATUS_CANCELLED = 9,
    LT_STATUS_VERSION_MISMATCH = 10,
    LT_STATUS_INTERNAL_ERROR = 11,
}

/// Session lifecycle states matching `enum lt_session_state`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum lt_session_state {
    LT_STATE_NEW = 0,
    LT_STATE_INSPECTED = 1,
    LT_STATE_PLANNED = 2,
    LT_STATE_RUNNING = 3,
    LT_STATE_PAUSING = 4,
    LT_STATE_PAUSED = 5,
    LT_STATE_EVALUATING = 6,
    LT_STATE_CANDIDATE = 7,
    LT_STATE_ACTIVE = 8,
    LT_STATE_CANCELLED = 9,
    LT_STATE_FAILED = 10,
}

/// Model families matching `enum lt_model_family`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum lt_model_family {
    LT_MODEL_FAMILY_UNKNOWN = 0,
    LT_MODEL_FAMILY_GPT2 = 1,
    LT_MODEL_FAMILY_GEMMA = 2,
    LT_MODEL_FAMILY_QWEN = 3,
    LT_MODEL_FAMILY_LLAMA = 4,
}

/// Training objectives matching `enum lt_objective`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum lt_objective {
    LT_OBJECTIVE_UNKNOWN = 0,
    LT_OBJECTIVE_SFT_LORA = 1,
    LT_OBJECTIVE_DPO_LORA = 2,
    LT_OBJECTIVE_KTO_LORA = 3,
}

/// Event kinds matching `enum lt_event_kind`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum lt_event_kind {
    LT_EVENT_NONE = 0,
    LT_EVENT_STATE_CHANGE = 1,
    LT_EVENT_PROGRESS = 2,
    LT_EVENT_WARNING = 3,
    LT_EVENT_TERMINAL = 4,
}

/// Borrowed UTF-8 byte slice matching `struct lt_string_view`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct lt_string_view {
    pub data: *const c_char,
    pub size: usize,
}

/// Capabilities struct matching `struct lt_capabilities`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct lt_capabilities {
    pub struct_size: u32,
    pub abi_version: u32,
    pub has_inspect: bool,
    pub has_plan: bool,
    pub has_sft_lora: bool,
    pub has_dpo_lora: bool,
    pub has_kto_lora: bool,
    pub has_durable_resume: bool,
    pub has_blas: bool,
    pub has_autograd_engine: bool,
}

/// Session configuration matching `struct lt_session_config`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct lt_session_config {
    pub struct_size: u32,
    pub abi_version: u32,
    pub max_event_queue: u32,
    pub max_threads: u32,
}

/// Model inspection struct matching `struct lt_inspect_result`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct lt_inspect_result {
    pub struct_size: u32,
    pub abi_version: u32,
    pub family: lt_model_family,
    pub tie_word_embeddings: bool,
    pub has_tokenizer_json: bool,
    pub has_vocab_merges: bool,
    pub has_sharded_index: bool,
    pub has_single_safetensors: bool,
    pub causal_lm_lora: bool,
    pub streamed_attention: bool,
    pub activation_checkpointing: bool,
    pub frozen_parameter_offload: bool,
    pub hidden_size: i64,
    pub num_hidden_layers: i64,
    pub num_attention_heads: i64,
    pub num_key_value_heads: i64,
    pub vocab_size: i64,
    pub max_position_embeddings: i64,
    pub shard_count: i64,
    pub tensor_count: i64,
    pub total_tensor_bytes: u64,
    pub estimated_fp32_bytes: u64,
    pub model_type: [c_char; 64],
}

/// Plan configuration struct matching `struct lt_plan_config`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct lt_plan_config {
    pub struct_size: u32,
    pub abi_version: u32,
    pub objective: lt_objective,
    pub max_memory_bytes: u64,
    pub lora_rank: i32,
    pub lora_alpha: f32,
    pub sequence_length: i32,
    pub batch_size: i32,
    pub grad_accumulation_steps: i32,
    pub seed: u64,
}

/// Session event struct matching `struct lt_event`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct lt_event {
    pub struct_size: u32,
    pub abi_version: u32,
    pub kind: lt_event_kind,
    pub state: lt_session_state,
    pub status: lt_status,
    pub sequence: u64,
    pub step: u64,
    pub message: [c_char; 160],
}

/// Direct model load params matching `struct lt_model_params`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct lt_model_params {
    pub struct_size: u32,
    pub abi_version: u32,
    pub load_weights: bool,
    pub auto_promote_fp16: bool,
    pub strict_shape_check: bool,
}

/// LoRA init params matching `struct lt_lora_params`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct lt_lora_params {
    pub struct_size: u32,
    pub abi_version: u32,
    pub rank: i32,
    pub alpha: f32,
    pub dropout: f32,
    pub seed: u64,
    pub target_modules: *const lt_string_view,
    pub target_module_count: usize,
}

/// Tokenizer encode params matching `struct lt_tokenizer_encode_params`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct lt_tokenizer_encode_params {
    pub struct_size: u32,
    pub abi_version: u32,
    pub add_special_tokens: bool,
    pub max_length: i32,
    pub truncation: bool,
}

/// Tokenizer decode params matching `struct lt_tokenizer_decode_params`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct lt_tokenizer_decode_params {
    pub struct_size: u32,
    pub abi_version: u32,
    pub skip_special_tokens: bool,
}

/// Offline job options matching `struct lt_job_options`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct lt_job_options {
    pub struct_size: u32,
    pub abi_version: u32,
    pub model_dir: *const c_char,
    pub data_path: *const c_char,
    pub config_path: *const c_char,
    pub job_dir: *const c_char,
    pub split: *const c_char,
    pub max_updates: i32,
    pub pause_after_update: i32,
    pub available_memory_bytes: u64,
    pub available_disk_bytes: u64,
    pub generation: u64,
    pub confirm_synthetic: bool,
}

/// Validate `struct_size` and `abi_version` on any versioned ABI struct.
pub fn validate_header<T>(struct_size: u32, abi_version: u32) -> Result<(), lt_status> {
    if struct_size != std::mem::size_of::<T>() as u32 {
        return Err(lt_status::LT_STATUS_INVALID_ARGUMENT);
    }
    if abi_version != LOCALTUNE_ABI_VERSION {
        return Err(lt_status::LT_STATUS_VERSION_MISMATCH);
    }
    Ok(())
}

/// Copy a UTF-8 string into a fixed NUL-terminated C char array without splitting codepoints.
pub fn copy_str_to_c_array<const N: usize>(src: &str, dst: &mut [c_char; N]) {
    dst.fill(0);
    if N == 0 {
        return;
    }
    let max_bytes = N - 1;
    let mut end = src.len().min(max_bytes);
    while end > 0 && !src.is_char_boundary(end) {
        end -= 1;
    }
    for (i, &b) in src.as_bytes()[..end].iter().enumerate() {
        dst[i] = b as c_char;
    }
}
