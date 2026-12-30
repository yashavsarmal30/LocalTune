// SPDX-License-Identifier: Apache-2.0
//! Pure-Rust C11 ABI provider exporting all 53 `lt_*` / `lt_job_*` symbols
//! declared in `native/include/localtune/localtune.h`.
//!
//! No Rust `Vec`, `String`, or references cross the C boundary, and every
//! fallible `extern "C"` entrypoint wraps execution in `catch_status` so no
//! panic can ever unwind into C callers.

#![allow(non_camel_case_types)]
#![deny(unsafe_op_in_unsafe_fn)]

pub mod errors;
pub mod types;

use crate::errors::{
    catch_status, clear_last_error, copy_last_error, last_error_ptr, set_last_error,
};
use crate::types::{
    copy_str_to_c_array, lt_capabilities, lt_event, lt_event_kind, lt_inspect_result,
    lt_job_options, lt_job_result, lt_lora_params, lt_model, lt_model_family, lt_model_params,
    lt_objective, lt_plan_config, lt_session, lt_session_config, lt_session_state, lt_status,
    lt_string_view, lt_tokenizer, lt_tokenizer_decode_params, lt_tokenizer_encode_params,
    validate_header, LOCALTUNE_ABI_VERSION, LOCALTUNE_VERSION_STRING,
};
use localtune_edge::bench::{format_bench_json, run_gpt2_bench, BenchConfig};
use localtune_edge::budget::{evaluate_budget, BudgetRequest};
use localtune_edge::gemma::GemmaModel;
use localtune_edge::gpt2::{Gpt2Model, LoraConfig};
use localtune_edge::inspector::{inspect_model_dir, ModelInspection};
use localtune_edge::json_lite::{parse_json_strict, JsonValue};
use localtune_edge::jsonl::DataObjective;
use localtune_edge::llama::LlamaModel;
use localtune_edge::qwen::QwenModel;
use localtune_edge::runner::{
    activate_job_generation, delete_job, evaluate_sft_job, rollback_job, run_sft_job, RunConfig,
};
use localtune_edge::session::{EventKind, Session, SessionState};
use localtune_edge::tokenizer::BpeTokenizer;
use std::ffi::{c_char, c_int, CStr, CString};
use std::path::Path;

static VERSION_CSTR: &[u8] = b"0.1.0\0";

unsafe fn read_cstr<'a>(ptr: *const c_char) -> Result<&'a str, lt_status> {
    if ptr.is_null() {
        return Err(lt_status::LT_STATUS_INVALID_ARGUMENT);
    }
    // SAFETY: Caller guarantees `ptr` points to a valid NUL-terminated C string.
    unsafe { CStr::from_ptr(ptr) }
        .to_str()
        .map_err(|_| lt_status::LT_STATUS_DATA_ERROR)
}

unsafe fn read_opt_cstr<'a>(ptr: *const c_char) -> Result<Option<&'a str>, lt_status> {
    if ptr.is_null() {
        return Ok(None);
    }
    // SAFETY: Non-null `ptr` is guaranteed NUL-terminated by caller.
    unsafe { read_cstr(ptr) }.map(Some)
}

fn family_from_str(s: &str) -> lt_model_family {
    match s {
        "gpt2" => lt_model_family::LT_MODEL_FAMILY_GPT2,
        "gemma" => lt_model_family::LT_MODEL_FAMILY_GEMMA,
        "qwen" => lt_model_family::LT_MODEL_FAMILY_QWEN,
        "llama" => lt_model_family::LT_MODEL_FAMILY_LLAMA,
        _ => lt_model_family::LT_MODEL_FAMILY_UNKNOWN,
    }
}

fn map_state(s: SessionState) -> lt_session_state {
    match s {
        SessionState::New => lt_session_state::LT_STATE_NEW,
        SessionState::Inspected => lt_session_state::LT_STATE_INSPECTED,
        SessionState::Planned => lt_session_state::LT_STATE_PLANNED,
        SessionState::Running => lt_session_state::LT_STATE_RUNNING,
        SessionState::Pausing => lt_session_state::LT_STATE_PAUSING,
        SessionState::Paused => lt_session_state::LT_STATE_PAUSED,
        SessionState::Evaluating => lt_session_state::LT_STATE_EVALUATING,
        SessionState::Candidate => lt_session_state::LT_STATE_CANDIDATE,
        SessionState::Active => lt_session_state::LT_STATE_ACTIVE,
        SessionState::Cancelled => lt_session_state::LT_STATE_CANCELLED,
        SessionState::Failed => lt_session_state::LT_STATE_FAILED,
    }
}

fn map_event_kind(k: EventKind) -> lt_event_kind {
    match k {
        EventKind::None => lt_event_kind::LT_EVENT_NONE,
        EventKind::StateChange => lt_event_kind::LT_EVENT_STATE_CHANGE,
        EventKind::Progress => lt_event_kind::LT_EVENT_PROGRESS,
        EventKind::Warning => lt_event_kind::LT_EVENT_WARNING,
        EventKind::Terminal => lt_event_kind::LT_EVENT_TERMINAL,
    }
}

fn status_from_i32(code: i32) -> lt_status {
    match code {
        0 => lt_status::LT_STATUS_OK,
        1 => lt_status::LT_STATUS_INVALID_ARGUMENT,
        2 => lt_status::LT_STATUS_DATA_ERROR,
        3 => lt_status::LT_STATUS_UNSUPPORTED,
        4 => lt_status::LT_STATUS_BUDGET_REFUSED,
        5 => lt_status::LT_STATUS_IO_ERROR,
        6 => lt_status::LT_STATUS_NUMERIC_ERROR,
        7 => lt_status::LT_STATUS_CANCELLED,
        8 => lt_status::LT_STATUS_VERSION_MISMATCH,
        _ => lt_status::LT_STATUS_INTERNAL_ERROR,
    }
}

fn fill_inspect_result(info: &ModelInspection, out: &mut lt_inspect_result) {
    out.struct_size = std::mem::size_of::<lt_inspect_result>() as u32;
    out.abi_version = LOCALTUNE_ABI_VERSION;
    out.family = family_from_str(info.family);
    out.tie_word_embeddings = info.tie_word_embeddings;
    out.has_tokenizer_json = info.has_tokenizer_json;
    out.has_vocab_merges = info.has_vocab_merges;
    out.has_sharded_index = info.has_sharded_index;
    out.has_single_safetensors = info.has_single_safetensors;
    out.causal_lm_lora = true;
    out.streamed_attention = info.family != "llama";
    out.activation_checkpointing = info.family != "llama";
    out.frozen_parameter_offload = info.family != "llama";
    out.hidden_size = info.hidden_size;
    out.num_hidden_layers = info.num_hidden_layers;
    out.num_attention_heads = info.num_attention_heads;
    out.num_key_value_heads = info.num_key_value_heads;
    out.vocab_size = info.vocab_size;
    out.max_position_embeddings = info.max_position_embeddings;
    out.shard_count = info.shard_count as i64;
    out.tensor_count = info.tensor_count as i64;
    out.total_tensor_bytes = info.total_tensor_bytes;
    out.estimated_fp32_bytes = info.estimated_fp32_bytes;
    copy_str_to_c_array(&info.model_type, &mut out.model_type);
}

unsafe fn write_c_string_buf(
    text: &str,
    buf: *mut c_char,
    capacity: usize,
    out_required: *mut usize,
) -> lt_status {
    let bytes = text.as_bytes();
    let req = bytes.len().saturating_add(1);
    if !out_required.is_null() {
        // SAFETY: Non-null `out_required` is valid for one `usize` write.
        unsafe { *out_required = req };
    }
    if buf.is_null() || capacity < req {
        return lt_status::LT_STATUS_BUFFER_TOO_SMALL;
    }
    // SAFETY: `capacity >= req == bytes.len() + 1` and `buf` is caller-owned writable memory.
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr().cast::<c_char>(), buf, bytes.len());
        *buf.add(bytes.len()) = 0;
    }
    lt_status::LT_STATUS_OK
}

unsafe fn store_job_result(
    out_result: *mut *mut lt_job_result,
    status: lt_status,
    json: String,
    err: String,
) -> lt_status {
    if out_result.is_null() {
        set_last_error("out_result pointer must not be null");
        return lt_status::LT_STATUS_INVALID_ARGUMENT;
    }
    if !err.is_empty() {
        set_last_error(&err);
    } else {
        clear_last_error();
    }
    let clean_json = CString::new(json.replace('\0', "")).unwrap_or_default();
    let clean_err = CString::new(err.replace('\0', "")).unwrap_or_default();
    let boxed = Box::new(lt_job_result {
        status,
        json: clean_json,
        error: clean_err,
    });
    // SAFETY: Caller guarantees `out_result` is valid for writing a pointer.
    unsafe { *out_result = Box::into_raw(boxed) };
    status
}

/* ---- 1..8: Version, status, capabilities, TLS errors ---- */

#[no_mangle]
pub extern "C" fn lt_abi_version() -> u32 {
    LOCALTUNE_ABI_VERSION
}

#[no_mangle]
pub extern "C" fn lt_version_string() -> *const c_char {
    VERSION_CSTR.as_ptr().cast::<c_char>()
}

#[no_mangle]
pub extern "C" fn lt_status_string(status: lt_status) -> *const c_char {
    let s: &[u8] = match status {
        lt_status::LT_STATUS_OK => b"ok\0",
        lt_status::LT_STATUS_INVALID_ARGUMENT => b"invalid_argument\0",
        lt_status::LT_STATUS_INVALID_STATE => b"invalid_state\0",
        lt_status::LT_STATUS_UNSUPPORTED => b"unsupported\0",
        lt_status::LT_STATUS_BUDGET_REFUSED => b"budget_refused\0",
        lt_status::LT_STATUS_DATA_ERROR => b"data_error\0",
        lt_status::LT_STATUS_IO_ERROR => b"io_error\0",
        lt_status::LT_STATUS_NUMERIC_ERROR => b"numeric_error\0",
        lt_status::LT_STATUS_BUFFER_TOO_SMALL => b"buffer_too_small\0",
        lt_status::LT_STATUS_CANCELLED => b"cancelled\0",
        lt_status::LT_STATUS_VERSION_MISMATCH => b"version_mismatch\0",
        lt_status::LT_STATUS_INTERNAL_ERROR => b"internal_error\0",
    };
    s.as_ptr().cast::<c_char>()
}

#[no_mangle]
pub extern "C" fn lt_session_state_string(state: lt_session_state) -> *const c_char {
    let s: &[u8] = match state {
        lt_session_state::LT_STATE_NEW => b"new\0",
        lt_session_state::LT_STATE_INSPECTED => b"inspected\0",
        lt_session_state::LT_STATE_PLANNED => b"planned\0",
        lt_session_state::LT_STATE_RUNNING => b"running\0",
        lt_session_state::LT_STATE_PAUSING => b"pausing\0",
        lt_session_state::LT_STATE_PAUSED => b"paused\0",
        lt_session_state::LT_STATE_EVALUATING => b"evaluating\0",
        lt_session_state::LT_STATE_CANDIDATE => b"candidate\0",
        lt_session_state::LT_STATE_ACTIVE => b"active\0",
        lt_session_state::LT_STATE_CANCELLED => b"cancelled\0",
        lt_session_state::LT_STATE_FAILED => b"failed\0",
    };
    s.as_ptr().cast::<c_char>()
}

#[no_mangle]
pub extern "C" fn lt_exit_code_for_status(status: lt_status) -> c_int {
    match status {
        lt_status::LT_STATUS_OK => 0,
        lt_status::LT_STATUS_INVALID_ARGUMENT
        | lt_status::LT_STATUS_INVALID_STATE
        | lt_status::LT_STATUS_DATA_ERROR
        | lt_status::LT_STATUS_BUFFER_TOO_SMALL => 2,
        lt_status::LT_STATUS_UNSUPPORTED => 3,
        lt_status::LT_STATUS_BUDGET_REFUSED => 4,
        lt_status::LT_STATUS_IO_ERROR | lt_status::LT_STATUS_INTERNAL_ERROR => 5,
        lt_status::LT_STATUS_NUMERIC_ERROR => 6,
        lt_status::LT_STATUS_CANCELLED => 7,
        lt_status::LT_STATUS_VERSION_MISMATCH => 8,
    }
}

#[no_mangle]
pub extern "C" fn lt_last_error() -> *const c_char {
    last_error_ptr()
}

/// # Safety
/// If `buffer` is non-null, it must be valid for writes of `capacity` bytes.
#[no_mangle]
pub unsafe extern "C" fn lt_get_last_error(buffer: *mut c_char, capacity: usize) -> usize {
    // SAFETY: Forwarded with caller contract.
    unsafe { copy_last_error(buffer, capacity) }
}

/// # Safety
/// `out_caps` must be a valid writable pointer to `lt_capabilities`.
#[no_mangle]
pub unsafe extern "C" fn lt_get_capabilities(out_caps: *mut lt_capabilities) -> lt_status {
    catch_status(|| {
        if out_caps.is_null() {
            set_last_error("out_caps must not be null");
            return lt_status::LT_STATUS_INVALID_ARGUMENT;
        }
        // SAFETY: Caller guarantees `out_caps` is valid for writes.
        unsafe {
            *out_caps = lt_capabilities {
                struct_size: std::mem::size_of::<lt_capabilities>() as u32,
                abi_version: LOCALTUNE_ABI_VERSION,
                has_inspect: true,
                has_plan: true,
                has_sft_lora: true,
                has_dpo_lora: false,
                has_kto_lora: false,
                has_durable_resume: true,
                has_blas: false,
                has_autograd_engine: true,
            };
        }
        clear_last_error();
        lt_status::LT_STATUS_OK
    })
}

/* ---- 9..15: Default struct initializers ---- */

#[no_mangle]
pub extern "C" fn lt_session_default_config() -> lt_session_config {
    lt_session_config {
        struct_size: std::mem::size_of::<lt_session_config>() as u32,
        abi_version: LOCALTUNE_ABI_VERSION,
        max_event_queue: 64,
        max_threads: 1,
    }
}

#[no_mangle]
pub extern "C" fn lt_plan_default_config() -> lt_plan_config {
    lt_plan_config {
        struct_size: std::mem::size_of::<lt_plan_config>() as u32,
        abi_version: LOCALTUNE_ABI_VERSION,
        objective: lt_objective::LT_OBJECTIVE_SFT_LORA,
        max_memory_bytes: 0,
        lora_rank: 4,
        lora_alpha: 8.0,
        sequence_length: 128,
        batch_size: 1,
        grad_accumulation_steps: 1,
        seed: 42,
    }
}

#[no_mangle]
pub extern "C" fn lt_model_default_params() -> lt_model_params {
    lt_model_params {
        struct_size: std::mem::size_of::<lt_model_params>() as u32,
        abi_version: LOCALTUNE_ABI_VERSION,
        load_weights: true,
        auto_promote_fp16: true,
        strict_shape_check: true,
    }
}

#[no_mangle]
pub extern "C" fn lt_lora_default_params() -> lt_lora_params {
    lt_lora_params {
        struct_size: std::mem::size_of::<lt_lora_params>() as u32,
        abi_version: LOCALTUNE_ABI_VERSION,
        rank: 4,
        alpha: 8.0,
        dropout: 0.0,
        seed: 42,
        target_modules: std::ptr::null(),
        target_module_count: 0,
    }
}

#[no_mangle]
pub extern "C" fn lt_tokenizer_encode_default_params() -> lt_tokenizer_encode_params {
    lt_tokenizer_encode_params {
        struct_size: std::mem::size_of::<lt_tokenizer_encode_params>() as u32,
        abi_version: LOCALTUNE_ABI_VERSION,
        add_special_tokens: false,
        max_length: 0,
        truncation: false,
    }
}

#[no_mangle]
pub extern "C" fn lt_tokenizer_decode_default_params() -> lt_tokenizer_decode_params {
    lt_tokenizer_decode_params {
        struct_size: std::mem::size_of::<lt_tokenizer_decode_params>() as u32,
        abi_version: LOCALTUNE_ABI_VERSION,
        skip_special_tokens: true,
    }
}

#[no_mangle]
pub extern "C" fn lt_job_default_options() -> lt_job_options {
    lt_job_options {
        struct_size: std::mem::size_of::<lt_job_options>() as u32,
        abi_version: LOCALTUNE_ABI_VERSION,
        model_dir: std::ptr::null(),
        data_path: std::ptr::null(),
        config_path: std::ptr::null(),
        job_dir: std::ptr::null(),
        split: std::ptr::null(),
        max_updates: 1,
        pause_after_update: 0,
        available_memory_bytes: 0,
        available_disk_bytes: 0,
        generation: 0,
        confirm_synthetic: false,
    }
}

/* ---- 16..33: Session lifecycle ---- */

/// # Safety
/// `out_session` must be non-null writable; `config`, if non-null, must point to an initialized `lt_session_config`.
#[no_mangle]
pub unsafe extern "C" fn lt_session_create(
    config: *const lt_session_config,
    out_session: *mut *mut lt_session,
) -> lt_status {
    catch_status(|| {
        if out_session.is_null() {
            set_last_error("out_session must not be null");
            return lt_status::LT_STATUS_INVALID_ARGUMENT;
        }
        let max_q = if config.is_null() {
            64usize
        } else {
            // SAFETY: Non-null `config` is valid per caller contract.
            let cfg = unsafe { &*config };
            if let Err(st) = validate_header::<lt_session_config>(cfg.struct_size, cfg.abi_version)
            {
                set_last_error("invalid lt_session_config header");
                return st;
            }
            if cfg.max_event_queue == 0 {
                64usize
            } else {
                cfg.max_event_queue as usize
            }
        };
        let boxed = Box::new(lt_session {
            inner: Session::new(max_q),
            inspected: None,
            planned: false,
        });
        // SAFETY: `out_session` is non-null writable per caller contract.
        unsafe { *out_session = Box::into_raw(boxed) };
        clear_last_error();
        lt_status::LT_STATUS_OK
    })
}

/// # Safety
/// `session` must be null or a handle returned by `lt_session_create`.
#[no_mangle]
pub unsafe extern "C" fn lt_session_destroy(session: *mut lt_session) {
    if !session.is_null() {
        // SAFETY: Caller transfers ownership back for deallocation exactly once.
        unsafe {
            drop(Box::from_raw(session));
        }
    }
}

/// # Safety
/// `session` and `out_state` must be valid pointers.
#[no_mangle]
pub unsafe extern "C" fn lt_session_get_state(
    session: *const lt_session,
    out_state: *mut lt_session_state,
) -> lt_status {
    catch_status(|| {
        if session.is_null() || out_state.is_null() {
            set_last_error("session and out_state must not be null");
            return lt_status::LT_STATUS_INVALID_ARGUMENT;
        }
        // SAFETY: Validated non-null pointers from caller.
        unsafe {
            *out_state = map_state((*session).inner.state());
        }
        clear_last_error();
        lt_status::LT_STATUS_OK
    })
}

/// # Safety
/// `session`, `model_dir`, and `out_result` must be valid pointers.
#[no_mangle]
pub unsafe extern "C" fn lt_session_inspect_model(
    session: *mut lt_session,
    model_dir: *const c_char,
    out_result: *mut lt_inspect_result,
) -> lt_status {
    catch_status(|| {
        if session.is_null() || out_result.is_null() {
            set_last_error("session and out_result must not be null");
            return lt_status::LT_STATUS_INVALID_ARGUMENT;
        }
        // SAFETY: Validated non-null `model_dir` C string.
        let dir_str = match unsafe { read_cstr(model_dir) } {
            Ok(s) => s,
            Err(st) => {
                set_last_error("invalid model_dir string");
                return st;
            }
        };
        let info = match inspect_model_dir(Path::new(dir_str)) {
            Ok(i) => i,
            Err(e) => {
                set_last_error(&e.message);
                if e.code == "invalid_argument" {
                    return lt_status::LT_STATUS_INVALID_ARGUMENT;
                }
                return status_from_i32(e.exit_code);
            }
        };
        // SAFETY: Caller guarantees valid writable `out_result` and exclusive `session`.
        unsafe {
            fill_inspect_result(&info, &mut *out_result);
            let s = &mut *session;
            let _ = s.inner.mark_inspected("inspected");
            s.inspected = Some(info);
        }
        clear_last_error();
        lt_status::LT_STATUS_OK
    })
}

/// # Safety
/// `session` and `model_dir` must be valid; `json_buffer` writable for `capacity` bytes if non-null.
#[no_mangle]
pub unsafe extern "C" fn lt_session_inspect_json(
    session: *mut lt_session,
    model_dir: *const c_char,
    json_buffer: *mut c_char,
    capacity: usize,
    out_required_size: *mut usize,
) -> lt_status {
    catch_status(|| {
        if session.is_null() {
            set_last_error("session must not be null");
            return lt_status::LT_STATUS_INVALID_ARGUMENT;
        }
        // SAFETY: Caller guarantees valid C string.
        let dir_str = match unsafe { read_cstr(model_dir) } {
            Ok(s) => s,
            Err(st) => {
                set_last_error("invalid model_dir");
                return st;
            }
        };
        let info = match inspect_model_dir(Path::new(dir_str)) {
            Ok(i) => i,
            Err(e) => {
                set_last_error(&e.message);
                if e.code == "invalid_argument" {
                    return lt_status::LT_STATUS_INVALID_ARGUMENT;
                }
                return status_from_i32(e.exit_code);
            }
        };
        let json = format!(
            "{{\"schema\":\"localtune.cli.v1\",\"status\":\"ok\",\"family\":\"{}\",\"model_type\":\"{}\",\"hidden_size\":{},\"num_hidden_layers\":{},\"vocab_size\":{},\"tensor_count\":{},\"total_tensor_bytes\":{},\"fingerprint\":\"{}\"}}",
            info.family,
            localtune_edge::json_escape(&info.model_type),
            info.hidden_size,
            info.num_hidden_layers,
            info.vocab_size,
            info.tensor_count,
            info.total_tensor_bytes,
            info.fingerprint
        );
        // SAFETY: Caller owns session and buffer.
        let st = unsafe { write_c_string_buf(&json, json_buffer, capacity, out_required_size) };
        if st == lt_status::LT_STATUS_OK {
            unsafe {
                let s = &mut *session;
                let _ = s.inner.mark_inspected("inspected");
                s.inspected = Some(info);
            }
            clear_last_error();
        }
        st
    })
}

/// # Safety
/// `session` and `plan_cfg` must be valid pointers.
#[no_mangle]
pub unsafe extern "C" fn lt_session_plan(
    session: *mut lt_session,
    plan_cfg: *const lt_plan_config,
) -> lt_status {
    catch_status(|| {
        if session.is_null() || plan_cfg.is_null() {
            set_last_error("session and plan_cfg must not be null");
            return lt_status::LT_STATUS_INVALID_ARGUMENT;
        }
        // SAFETY: Caller provides valid pointers.
        let cfg = unsafe { &*plan_cfg };
        if let Err(st) = validate_header::<lt_plan_config>(cfg.struct_size, cfg.abi_version) {
            set_last_error("invalid lt_plan_config header");
            return st;
        }
        let s = unsafe { &mut *session };
        let Some(ref info) = s.inspected else {
            set_last_error("call lt_session_inspect_model before planning");
            return lt_status::LT_STATUS_INVALID_STATE;
        };
        let obj = match cfg.objective {
            lt_objective::LT_OBJECTIVE_SFT_LORA => DataObjective::Sft,
            lt_objective::LT_OBJECTIVE_DPO_LORA => DataObjective::Dpo,
            lt_objective::LT_OBJECTIVE_KTO_LORA => DataObjective::Kto,
            lt_objective::LT_OBJECTIVE_UNKNOWN => {
                set_last_error("unknown objective");
                return lt_status::LT_STATUS_INVALID_ARGUMENT;
            }
        };
        let bd = evaluate_budget(
            info,
            &BudgetRequest {
                objective: obj,
                lora_rank: cfg.lora_rank,
                sequence_length: cfg.sequence_length,
                batch_size: cfg.batch_size,
                grad_accumulation_steps: cfg.grad_accumulation_steps,
                max_threads: 1,
                streamed_attention: true,
                streamed_head_loss: true,
                cached_reference_logps: true,
                user_cap_bytes: cfg.max_memory_bytes,
                available_memory_bytes: cfg.max_memory_bytes,
                available_disk_bytes: 0,
            },
        );
        if !bd.admitted {
            set_last_error(&bd.reason);
            return lt_status::LT_STATUS_BUDGET_REFUSED;
        }
        let _ = s.inner.mark_planned("planned");
        s.planned = true;
        clear_last_error();
        lt_status::LT_STATUS_OK
    })
}

/// # Safety
/// `session` and `config_json` must be valid; `out_buffer` writable for `capacity` bytes if non-null.
#[no_mangle]
pub unsafe extern "C" fn lt_session_plan_json(
    session: *mut lt_session,
    config_json: *const c_char,
    out_buffer: *mut c_char,
    capacity: usize,
    out_required_size: *mut usize,
) -> lt_status {
    catch_status(|| {
        if session.is_null() {
            set_last_error("session must not be null");
            return lt_status::LT_STATUS_INVALID_ARGUMENT;
        }
        // SAFETY: Validated non-null pointers.
        let txt = match unsafe { read_cstr(config_json) } {
            Ok(v) => v,
            Err(st) => {
                set_last_error("invalid config_json");
                return st;
            }
        };
        let doc = match parse_json_strict(txt, 8) {
            Ok(d) => d,
            Err(e) => {
                set_last_error(e.as_str());
                return lt_status::LT_STATUS_DATA_ERROR;
            }
        };
        let Some(obj) = doc.as_object() else {
            set_last_error("plan config JSON must be an object");
            return lt_status::LT_STATUS_DATA_ERROR;
        };
        let s = unsafe { &mut *session };
        let Some(ref info) = s.inspected else {
            set_last_error("call lt_session_inspect_model before planning");
            return lt_status::LT_STATUS_INVALID_STATE;
        };
        let cap = obj
            .get("max_memory_bytes")
            .and_then(JsonValue::as_u64)
            .unwrap_or(0);
        let rank = obj
            .get("lora_rank")
            .and_then(JsonValue::as_i64)
            .unwrap_or(4) as i32;
        let seq = obj
            .get("sequence_length")
            .and_then(JsonValue::as_i64)
            .unwrap_or(64) as i32;
        let bd = evaluate_budget(
            info,
            &BudgetRequest {
                objective: DataObjective::Sft,
                lora_rank: rank,
                sequence_length: seq,
                batch_size: 1,
                grad_accumulation_steps: 1,
                max_threads: 1,
                streamed_attention: true,
                streamed_head_loss: true,
                cached_reference_logps: true,
                user_cap_bytes: cap,
                available_memory_bytes: cap,
                available_disk_bytes: 0,
            },
        );
        let json = format!(
            "{{\"schema\":\"localtune.cli.v1\",\"status\":\"{}\",\"admitted\":{},\"limiting_resource\":\"{}\",\"predicted_peak_bytes\":{}}}",
            if bd.admitted { "ok" } else { "error" },
            bd.admitted,
            bd.limiting_resource,
            bd.stages.predicted_peak_bytes
        );
        let st = unsafe { write_c_string_buf(&json, out_buffer, capacity, out_required_size) };
        if st != lt_status::LT_STATUS_OK {
            return st;
        }
        if !bd.admitted {
            set_last_error(&bd.reason);
            return lt_status::LT_STATUS_BUDGET_REFUSED;
        }
        let _ = s.inner.mark_planned("planned");
        s.planned = true;
        clear_last_error();
        lt_status::LT_STATUS_OK
    })
}

/// # Safety
/// `session` must be a valid handle.
#[no_mangle]
pub unsafe extern "C" fn lt_session_start(session: *mut lt_session) -> lt_status {
    catch_status(|| {
        if session.is_null() {
            return lt_status::LT_STATUS_INVALID_ARGUMENT;
        }
        // SAFETY: Validated non-null handle.
        let s = unsafe { &mut *session };
        match s.inner.start("started") {
            Ok(()) => lt_status::LT_STATUS_OK,
            Err((_, msg)) => {
                set_last_error(&msg);
                lt_status::LT_STATUS_INVALID_STATE
            }
        }
    })
}

/// # Safety
/// `session` must be a valid handle.
#[no_mangle]
pub unsafe extern "C" fn lt_session_request_pause(session: *mut lt_session) -> lt_status {
    catch_status(|| {
        if session.is_null() {
            return lt_status::LT_STATUS_INVALID_ARGUMENT;
        }
        let s = unsafe { &mut *session };
        match s.inner.request_pause() {
            Ok(()) => lt_status::LT_STATUS_OK,
            Err((_, msg)) => {
                set_last_error(&msg);
                lt_status::LT_STATUS_INVALID_STATE
            }
        }
    })
}

/// # Safety
/// `session` must be a valid handle.
#[no_mangle]
pub unsafe extern "C" fn lt_session_cancel(session: *mut lt_session) -> lt_status {
    catch_status(|| {
        if session.is_null() {
            return lt_status::LT_STATUS_INVALID_ARGUMENT;
        }
        let s = unsafe { &mut *session };
        s.inner.cancel();
        lt_status::LT_STATUS_OK
    })
}

/// # Safety
/// `session` and `job_dir` must be valid pointers.
#[no_mangle]
pub unsafe extern "C" fn lt_session_resume(
    session: *mut lt_session,
    job_dir: *const c_char,
) -> lt_status {
    catch_status(|| {
        if session.is_null() {
            return lt_status::LT_STATUS_INVALID_ARGUMENT;
        }
        let jdir = match unsafe { read_cstr(job_dir) } {
            Ok(v) => v,
            Err(st) => return st,
        };
        match localtune_edge::journal::verify_journal_dir(Path::new(jdir)) {
            Ok(_) => lt_status::LT_STATUS_OK,
            Err((ec, msg)) => {
                set_last_error(&msg);
                status_from_i32(ec)
            }
        }
    })
}

/// # Safety
/// `session`, `job_dir`, and `split` must be valid pointers.
#[no_mangle]
pub unsafe extern "C" fn lt_session_evaluate(
    session: *mut lt_session,
    job_dir: *const c_char,
    split: *const c_char,
) -> lt_status {
    catch_status(|| {
        if session.is_null() {
            return lt_status::LT_STATUS_INVALID_ARGUMENT;
        }
        let jdir = match unsafe { read_cstr(job_dir) } {
            Ok(v) => v,
            Err(st) => return st,
        };
        let _split = match unsafe { read_opt_cstr(split) } {
            Ok(v) => v.unwrap_or("validation"),
            Err(st) => return st,
        };
        match localtune_edge::journal::verify_journal_dir(Path::new(jdir)) {
            Ok(_) => lt_status::LT_STATUS_OK,
            Err((ec, msg)) => {
                set_last_error(&msg);
                status_from_i32(ec)
            }
        }
    })
}

/// # Safety
/// `session` and `job_dir` must be valid pointers.
#[no_mangle]
pub unsafe extern "C" fn lt_session_activate(
    session: *mut lt_session,
    job_dir: *const c_char,
) -> lt_status {
    catch_status(|| {
        if session.is_null() {
            return lt_status::LT_STATUS_INVALID_ARGUMENT;
        }
        let jdir = match unsafe { read_cstr(job_dir) } {
            Ok(v) => v,
            Err(st) => return st,
        };
        let report = match localtune_edge::journal::verify_journal_dir(Path::new(jdir)) {
            Ok(r) => r,
            Err((ec, msg)) => {
                set_last_error(&msg);
                return status_from_i32(ec);
            }
        };
        match activate_job_generation(Path::new(jdir), report.current_generation) {
            Ok(_) => lt_status::LT_STATUS_OK,
            Err((ec, msg)) => {
                set_last_error(&msg);
                status_from_i32(ec)
            }
        }
    })
}

/// # Safety
/// `session` and `job_dir` must be valid pointers.
#[no_mangle]
pub unsafe extern "C" fn lt_session_rollback(
    session: *mut lt_session,
    job_dir: *const c_char,
) -> lt_status {
    catch_status(|| {
        if session.is_null() {
            return lt_status::LT_STATUS_INVALID_ARGUMENT;
        }
        let jdir = match unsafe { read_cstr(job_dir) } {
            Ok(v) => v,
            Err(st) => return st,
        };
        match rollback_job(Path::new(jdir)) {
            Ok(_) => lt_status::LT_STATUS_OK,
            Err((ec, msg)) => {
                set_last_error(&msg);
                status_from_i32(ec)
            }
        }
    })
}

/// # Safety
/// `session` and `job_dir` must be valid pointers.
#[no_mangle]
pub unsafe extern "C" fn lt_session_delete(
    session: *mut lt_session,
    job_dir: *const c_char,
    confirm_synthetic: bool,
) -> lt_status {
    catch_status(|| {
        if session.is_null() {
            return lt_status::LT_STATUS_INVALID_ARGUMENT;
        }
        let jdir = match unsafe { read_cstr(job_dir) } {
            Ok(v) => v,
            Err(st) => return st,
        };
        match delete_job(Path::new(jdir), confirm_synthetic) {
            Ok(()) => lt_status::LT_STATUS_OK,
            Err((ec, msg)) => {
                set_last_error(&msg);
                status_from_i32(ec)
            }
        }
    })
}

/// # Safety
/// `session`, `out_event`, and `out_has_event` must be valid pointers.
#[no_mangle]
pub unsafe extern "C" fn lt_session_poll_event(
    session: *mut lt_session,
    out_event: *mut lt_event,
    out_has_event: *mut bool,
) -> lt_status {
    catch_status(|| {
        if session.is_null() || out_event.is_null() || out_has_event.is_null() {
            return lt_status::LT_STATUS_INVALID_ARGUMENT;
        }
        let s = unsafe { &mut *session };
        match s.inner.poll_event() {
            Some(ev) => {
                let mut msg = [0 as c_char; 160];
                copy_str_to_c_array(&ev.message, &mut msg);
                unsafe {
                    *out_event = lt_event {
                        struct_size: std::mem::size_of::<lt_event>() as u32,
                        abi_version: LOCALTUNE_ABI_VERSION,
                        kind: map_event_kind(ev.kind),
                        state: map_state(ev.state),
                        status: status_from_i32(ev.status),
                        sequence: ev.sequence,
                        step: ev.step,
                        message: msg,
                    };
                    *out_has_event = true;
                }
            }
            None => unsafe {
                *out_has_event = false;
            },
        }
        lt_status::LT_STATUS_OK
    })
}

/// # Safety
/// `session` and `out_count` must be valid pointers.
#[no_mangle]
pub unsafe extern "C" fn lt_session_overflow_count(
    session: *const lt_session,
    out_count: *mut u64,
) -> lt_status {
    catch_status(|| {
        if session.is_null() || out_count.is_null() {
            return lt_status::LT_STATUS_INVALID_ARGUMENT;
        }
        unsafe {
            *out_count = (*session).inner.overflow_count();
        }
        lt_status::LT_STATUS_OK
    })
}

/// # Safety
/// `session` must be null or a valid handle.
#[no_mangle]
pub unsafe extern "C" fn lt_session_is_cancelled(session: *const lt_session) -> bool {
    if session.is_null() {
        return false;
    }
    unsafe { (*session).inner.is_cancelled() }
}

/* ---- 34..38: Direct model handle ---- */

/// # Safety
/// `model_dir` and `out_model` must be valid; `params`, if non-null, must be initialized.
#[no_mangle]
pub unsafe extern "C" fn lt_model_load_from_dir(
    model_dir: *const c_char,
    params: *const lt_model_params,
    out_model: *mut *mut lt_model,
) -> lt_status {
    catch_status(|| {
        if out_model.is_null() {
            return lt_status::LT_STATUS_INVALID_ARGUMENT;
        }
        if !params.is_null() {
            let p = unsafe { &*params };
            if let Err(st) = validate_header::<lt_model_params>(p.struct_size, p.abi_version) {
                set_last_error("invalid lt_model_params header");
                return st;
            }
        }
        let dir_str = match unsafe { read_cstr(model_dir) } {
            Ok(v) => v,
            Err(st) => return st,
        };
        let info = match inspect_model_dir(Path::new(dir_str)) {
            Ok(i) => i,
            Err(e) => {
                set_last_error(&e.message);
                if e.code == "invalid_argument" {
                    return lt_status::LT_STATUS_INVALID_ARGUMENT;
                }
                return status_from_i32(e.exit_code);
            }
        };
        let fam = family_from_str(info.family);
        if fam == lt_model_family::LT_MODEL_FAMILY_UNKNOWN {
            set_last_error("unsupported model family");
            return lt_status::LT_STATUS_UNSUPPORTED;
        }
        let max_bytes = info
            .estimated_fp32_bytes
            .max(info.total_tensor_bytes)
            .saturating_add(64 * 1024 * 1024);
        let boxed = Box::new(lt_model {
            model_dir: Path::new(dir_str).to_path_buf(),
            family: fam,
            max_bytes,
            trainable_tensors: 0,
            lora_ready: false,
        });
        unsafe { *out_model = Box::into_raw(boxed) };
        clear_last_error();
        lt_status::LT_STATUS_OK
    })
}

/// # Safety
/// `model` must be null or returned by `lt_model_load_from_dir`.
#[no_mangle]
pub unsafe extern "C" fn lt_model_free(model: *mut lt_model) {
    if !model.is_null() {
        unsafe {
            drop(Box::from_raw(model));
        }
    }
}

/// # Safety
/// `model` and `out_family` must be valid pointers.
#[no_mangle]
pub unsafe extern "C" fn lt_model_get_family(
    model: *const lt_model,
    out_family: *mut lt_model_family,
) -> lt_status {
    catch_status(|| {
        if model.is_null() || out_family.is_null() {
            return lt_status::LT_STATUS_INVALID_ARGUMENT;
        }
        unsafe { *out_family = (*model).family };
        lt_status::LT_STATUS_OK
    })
}

/// # Safety
/// `model` and `params` must be valid pointers.
#[no_mangle]
pub unsafe extern "C" fn lt_model_init_lora(
    model: *mut lt_model,
    params: *const lt_lora_params,
) -> lt_status {
    catch_status(|| {
        if model.is_null() || params.is_null() {
            return lt_status::LT_STATUS_INVALID_ARGUMENT;
        }
        let p = unsafe { &*params };
        if let Err(st) = validate_header::<lt_lora_params>(p.struct_size, p.abi_version) {
            set_last_error("invalid lt_lora_params header");
            return st;
        }
        if p.rank <= 0 || !p.alpha.is_finite() || p.alpha <= 0.0 {
            set_last_error("invalid LoRA rank or alpha");
            return lt_status::LT_STATUS_INVALID_ARGUMENT;
        }
        let m = unsafe { &mut *model };
        let lcfg = LoraConfig {
            rank: p.rank as usize,
            alpha: p.alpha,
            seed: p.seed,
        };
        let count_res = match m.family {
            lt_model_family::LT_MODEL_FAMILY_GPT2 => {
                Gpt2Model::from_model_dir(&m.model_dir, lcfg, m.max_bytes)
                    .map(|g| g.snapshot_adapters().len())
            }
            lt_model_family::LT_MODEL_FAMILY_LLAMA => {
                LlamaModel::from_model_dir(&m.model_dir, lcfg, m.max_bytes)
                    .map(|g| g.snapshot_adapters().len())
            }
            lt_model_family::LT_MODEL_FAMILY_GEMMA => {
                GemmaModel::from_model_dir(&m.model_dir, lcfg, m.max_bytes)
                    .map(|g| g.snapshot_adapters().len())
            }
            lt_model_family::LT_MODEL_FAMILY_QWEN => {
                QwenModel::from_model_dir(&m.model_dir, lcfg, m.max_bytes)
                    .map(|g| g.snapshot_adapters().len())
            }
            lt_model_family::LT_MODEL_FAMILY_UNKNOWN => Err("unsupported family".to_string()),
        };
        match count_res {
            Ok(n) => {
                m.trainable_tensors = n;
                m.lora_ready = true;
                clear_last_error();
                lt_status::LT_STATUS_OK
            }
            Err(e) => {
                set_last_error(&e);
                lt_status::LT_STATUS_DATA_ERROR
            }
        }
    })
}

/// # Safety
/// `model` and `out_count` must be valid pointers.
#[no_mangle]
pub unsafe extern "C" fn lt_model_get_trainable_tensor_count(
    model: *const lt_model,
    out_count: *mut usize,
) -> lt_status {
    catch_status(|| {
        if model.is_null() || out_count.is_null() {
            return lt_status::LT_STATUS_INVALID_ARGUMENT;
        }
        unsafe { *out_count = (*model).trainable_tensors };
        lt_status::LT_STATUS_OK
    })
}

/* ---- 39..42: Tokenizer handle ---- */

/// # Safety
/// `model_dir` and `out_tokenizer` must be valid pointers.
#[no_mangle]
pub unsafe extern "C" fn lt_tokenizer_load_from_dir(
    model_dir: *const c_char,
    out_tokenizer: *mut *mut lt_tokenizer,
) -> lt_status {
    catch_status(|| {
        if out_tokenizer.is_null() {
            return lt_status::LT_STATUS_INVALID_ARGUMENT;
        }
        let dir = match unsafe { read_cstr(model_dir) } {
            Ok(v) => v,
            Err(st) => return st,
        };
        match BpeTokenizer::from_dir(Path::new(dir)) {
            Ok(tok) => {
                unsafe { *out_tokenizer = Box::into_raw(Box::new(lt_tokenizer { inner: tok })) };
                clear_last_error();
                lt_status::LT_STATUS_OK
            }
            Err(e) => {
                set_last_error(&e);
                lt_status::LT_STATUS_DATA_ERROR
            }
        }
    })
}

/// # Safety
/// `tokenizer` must be null or returned by `lt_tokenizer_load_from_dir`.
#[no_mangle]
pub unsafe extern "C" fn lt_tokenizer_free(tokenizer: *mut lt_tokenizer) {
    if !tokenizer.is_null() {
        unsafe {
            drop(Box::from_raw(tokenizer));
        }
    }
}

/// # Safety
/// Pointer parameters must be valid for the requested lengths.
#[no_mangle]
pub unsafe extern "C" fn lt_tokenizer_encode(
    tokenizer: *mut lt_tokenizer,
    text: lt_string_view,
    params: *const lt_tokenizer_encode_params,
    tokens: *mut i32,
    token_capacity: usize,
    out_token_count: *mut usize,
) -> lt_status {
    catch_status(|| {
        if tokenizer.is_null() || out_token_count.is_null() {
            return lt_status::LT_STATUS_INVALID_ARGUMENT;
        }
        let (add_bos, max_len) = if params.is_null() {
            (false, None)
        } else {
            let p = unsafe { &*params };
            if let Err(st) =
                validate_header::<lt_tokenizer_encode_params>(p.struct_size, p.abi_version)
            {
                return st;
            }
            let ml = if p.truncation && p.max_length > 0 {
                Some(p.max_length as usize)
            } else {
                None
            };
            (p.add_special_tokens, ml)
        };
        let slice = if text.size == 0 {
            &[]
        } else if text.data.is_null() {
            return lt_status::LT_STATUS_INVALID_ARGUMENT;
        } else {
            unsafe { std::slice::from_raw_parts(text.data.cast::<u8>(), text.size) }
        };
        let Ok(s) = std::str::from_utf8(slice) else {
            set_last_error("input text is not valid UTF-8");
            return lt_status::LT_STATUS_DATA_ERROR;
        };
        let ids = unsafe { (*tokenizer).inner.encode(s, add_bos, max_len) };
        unsafe { *out_token_count = ids.len() };
        if tokens.is_null() || token_capacity < ids.len() {
            return lt_status::LT_STATUS_BUFFER_TOO_SMALL;
        }
        for (i, &id) in ids.iter().enumerate() {
            unsafe { *tokens.add(i) = id as i32 };
        }
        lt_status::LT_STATUS_OK
    })
}

/// # Safety
/// Pointer parameters must be valid for the requested lengths.
#[no_mangle]
pub unsafe extern "C" fn lt_tokenizer_decode(
    tokenizer: *mut lt_tokenizer,
    tokens: *const i32,
    token_count: usize,
    params: *const lt_tokenizer_decode_params,
    text: *mut c_char,
    text_capacity: usize,
    out_text_size: *mut usize,
) -> lt_status {
    catch_status(|| {
        if tokenizer.is_null() || out_text_size.is_null() {
            return lt_status::LT_STATUS_INVALID_ARGUMENT;
        }
        let skip_special = if params.is_null() {
            true
        } else {
            let p = unsafe { &*params };
            if let Err(st) =
                validate_header::<lt_tokenizer_decode_params>(p.struct_size, p.abi_version)
            {
                return st;
            }
            p.skip_special_tokens
        };
        let ids: Vec<u32> = if token_count == 0 {
            Vec::new()
        } else if tokens.is_null() {
            return lt_status::LT_STATUS_INVALID_ARGUMENT;
        } else {
            let raw = unsafe { std::slice::from_raw_parts(tokens, token_count) };
            raw.iter().filter(|&&v| v >= 0).map(|&v| v as u32).collect()
        };
        let decoded = unsafe { (*tokenizer).inner.decode(&ids, skip_special) };
        unsafe { write_c_string_buf(&decoded, text, text_capacity, out_text_size) }
    })
}

/* ---- 43..53: Single-execution job operations ---- */

/// # Safety
/// `options` and `out_result` must be valid pointers.
#[no_mangle]
pub unsafe extern "C" fn lt_job_plan(
    options: *const lt_job_options,
    out_result: *mut *mut lt_job_result,
) -> lt_status {
    catch_status(|| {
        if options.is_null() {
            return unsafe {
                store_job_result(
                    out_result,
                    lt_status::LT_STATUS_INVALID_ARGUMENT,
                    String::new(),
                    "options must not be null".to_string(),
                )
            };
        }
        let o = unsafe { &*options };
        if let Err(st) = validate_header::<lt_job_options>(o.struct_size, o.abi_version) {
            return unsafe {
                store_job_result(
                    out_result,
                    st,
                    String::new(),
                    "invalid lt_job_options header".to_string(),
                )
            };
        }
        let (Ok(model_dir), Ok(config_path)) = (unsafe { read_cstr(o.model_dir) }, unsafe {
            read_cstr(o.config_path)
        }) else {
            return unsafe {
                store_job_result(
                    out_result,
                    lt_status::LT_STATUS_INVALID_ARGUMENT,
                    String::new(),
                    "model_dir and config_path are required".to_string(),
                )
            };
        };
        let info = match inspect_model_dir(Path::new(model_dir)) {
            Ok(i) => i,
            Err(e) => {
                return unsafe {
                    store_job_result(
                        out_result,
                        status_from_i32(e.exit_code),
                        String::new(),
                        e.message,
                    )
                };
            }
        };
        let txt = match std::fs::read_to_string(config_path) {
            Ok(t) => t,
            Err(_) => {
                return unsafe {
                    store_job_result(
                        out_result,
                        lt_status::LT_STATUS_IO_ERROR,
                        String::new(),
                        "failed reading config_path".to_string(),
                    )
                };
            }
        };
        let doc = match parse_json_strict(&txt, 8) {
            Ok(d) => d,
            Err(e) => {
                return unsafe {
                    store_job_result(
                        out_result,
                        lt_status::LT_STATUS_DATA_ERROR,
                        String::new(),
                        e.as_str().to_string(),
                    )
                };
            }
        };
        let Some(obj) = doc.as_object() else {
            return unsafe {
                store_job_result(
                    out_result,
                    lt_status::LT_STATUS_DATA_ERROR,
                    String::new(),
                    "config must be JSON object".to_string(),
                )
            };
        };
        let bd = evaluate_budget(
            &info,
            &BudgetRequest {
                objective: DataObjective::Sft,
                lora_rank: obj
                    .get("lora_rank")
                    .and_then(JsonValue::as_i64)
                    .unwrap_or(4) as i32,
                sequence_length: obj
                    .get("sequence_length")
                    .and_then(JsonValue::as_i64)
                    .unwrap_or(64) as i32,
                batch_size: 1,
                grad_accumulation_steps: 1,
                max_threads: 1,
                streamed_attention: true,
                streamed_head_loss: true,
                cached_reference_logps: true,
                user_cap_bytes: obj
                    .get("max_memory_bytes")
                    .and_then(JsonValue::as_u64)
                    .unwrap_or(0),
                available_memory_bytes: o.available_memory_bytes,
                available_disk_bytes: o.available_disk_bytes,
            },
        );
        let json = format!(
            "{{\"schema\":\"localtune.cli.v1\",\"status\":\"{}\",\"admitted\":{},\"limiting_resource\":\"{}\",\"predicted_peak_bytes\":{}}}",
            if bd.admitted { "ok" } else { "error" },
            bd.admitted,
            bd.limiting_resource,
            bd.stages.predicted_peak_bytes
        );
        let st = if bd.admitted {
            lt_status::LT_STATUS_OK
        } else {
            lt_status::LT_STATUS_BUDGET_REFUSED
        };
        unsafe {
            store_job_result(
                out_result,
                st,
                json,
                if bd.admitted {
                    String::new()
                } else {
                    bd.reason
                },
            )
        }
    })
}

/// # Safety
/// `options` and `out_result` must be valid pointers.
#[no_mangle]
pub unsafe extern "C" fn lt_job_train(
    options: *const lt_job_options,
    resume_existing: bool,
    out_result: *mut *mut lt_job_result,
) -> lt_status {
    catch_status(|| {
        if options.is_null() {
            return unsafe {
                store_job_result(
                    out_result,
                    lt_status::LT_STATUS_INVALID_ARGUMENT,
                    String::new(),
                    "options must not be null".to_string(),
                )
            };
        }
        let o = unsafe { &*options };
        if let Err(st) = validate_header::<lt_job_options>(o.struct_size, o.abi_version) {
            return unsafe {
                store_job_result(
                    out_result,
                    st,
                    String::new(),
                    "invalid lt_job_options header".to_string(),
                )
            };
        }
        let (Ok(model), Ok(data), Ok(config), Ok(job)) = (
            unsafe { read_cstr(o.model_dir) },
            unsafe { read_cstr(o.data_path) },
            unsafe { read_cstr(o.config_path) },
            unsafe { read_cstr(o.job_dir) },
        ) else {
            return unsafe {
                store_job_result(
                    out_result,
                    lt_status::LT_STATUS_INVALID_ARGUMENT,
                    String::new(),
                    "model_dir, data_path, config_path, and job_dir are required".to_string(),
                )
            };
        };
        let cfg = RunConfig {
            model_dir: model.into(),
            data_path: data.into(),
            config_path: config.into(),
            job_dir: job.into(),
            max_updates: o.max_updates.max(0) as u64,
            pause_after_update: o.pause_after_update.max(0) as u64,
            available_memory_bytes: o.available_memory_bytes,
            available_disk_bytes: o.available_disk_bytes,
        };
        match run_sft_job(&cfg, resume_existing) {
            Ok(s) => {
                let json = format!(
                    "{{\"schema\":\"localtune.cli.v1\",\"status\":\"ok\",\"backend\":\"{}\",\"objective\":\"{}\",\"lifecycle\":\"{}\",\"generation\":{},\"global_step\":{},\"final_loss\":{:.6},\"state_sha256\":\"{}\"}}",
                    s.backend, s.objective, s.lifecycle, s.generation, s.global_step, s.final_loss, s.state_sha256
                );
                unsafe {
                    store_job_result(out_result, lt_status::LT_STATUS_OK, json, String::new())
                }
            }
            Err((ec, msg)) => unsafe {
                store_job_result(out_result, status_from_i32(ec), String::new(), msg)
            },
        }
    })
}

/// # Safety
/// `options` and `out_result` must be valid pointers.
#[no_mangle]
pub unsafe extern "C" fn lt_job_evaluate(
    options: *const lt_job_options,
    out_result: *mut *mut lt_job_result,
) -> lt_status {
    catch_status(|| {
        if options.is_null() {
            return unsafe {
                store_job_result(
                    out_result,
                    lt_status::LT_STATUS_INVALID_ARGUMENT,
                    String::new(),
                    "options null".to_string(),
                )
            };
        }
        let o = unsafe { &*options };
        if let Err(st) = validate_header::<lt_job_options>(o.struct_size, o.abi_version) {
            return unsafe {
                store_job_result(out_result, st, String::new(), "bad header".to_string())
            };
        }
        let (Ok(model), Ok(data), Ok(job)) = (
            unsafe { read_cstr(o.model_dir) },
            unsafe { read_cstr(o.data_path) },
            unsafe { read_cstr(o.job_dir) },
        ) else {
            return unsafe {
                store_job_result(
                    out_result,
                    lt_status::LT_STATUS_INVALID_ARGUMENT,
                    String::new(),
                    "model_dir, data_path, job_dir required".to_string(),
                )
            };
        };
        match evaluate_sft_job(Path::new(model), Path::new(data), Path::new(job)) {
            Ok(s) => {
                let eval_v = s.eval_loss.unwrap_or(0.0);
                let json = format!(
                    "{{\"schema\":\"localtune.cli.v1\",\"status\":\"ok\",\"backend\":\"{}\",\"eval_loss\":{eval_v:.6},\"state_sha256\":\"{}\"}}",
                    s.backend, s.state_sha256
                );
                unsafe {
                    store_job_result(out_result, lt_status::LT_STATUS_OK, json, String::new())
                }
            }
            Err((ec, msg)) => unsafe {
                store_job_result(out_result, status_from_i32(ec), String::new(), msg)
            },
        }
    })
}

/// # Safety
/// `options` and `out_result` must be valid pointers.
#[no_mangle]
pub unsafe extern "C" fn lt_job_activate(
    options: *const lt_job_options,
    out_result: *mut *mut lt_job_result,
) -> lt_status {
    catch_status(|| {
        if options.is_null() {
            return unsafe {
                store_job_result(
                    out_result,
                    lt_status::LT_STATUS_INVALID_ARGUMENT,
                    String::new(),
                    "options null".to_string(),
                )
            };
        }
        let o = unsafe { &*options };
        if let Err(st) = validate_header::<lt_job_options>(o.struct_size, o.abi_version) {
            return unsafe {
                store_job_result(out_result, st, String::new(), "bad header".to_string())
            };
        }
        let Ok(job) = (unsafe { read_cstr(o.job_dir) }) else {
            return unsafe {
                store_job_result(
                    out_result,
                    lt_status::LT_STATUS_INVALID_ARGUMENT,
                    String::new(),
                    "job_dir required".to_string(),
                )
            };
        };
        match activate_job_generation(Path::new(job), o.generation) {
            Ok(prev) => {
                let json = format!(
                    "{{\"schema\":\"localtune.cli.v1\",\"status\":\"ok\",\"generation\":{},\"previous_active\":{prev}}}",
                    o.generation
                );
                unsafe {
                    store_job_result(out_result, lt_status::LT_STATUS_OK, json, String::new())
                }
            }
            Err((ec, msg)) => unsafe {
                store_job_result(out_result, status_from_i32(ec), String::new(), msg)
            },
        }
    })
}

/// # Safety
/// `options` and `out_result` must be valid pointers.
#[no_mangle]
pub unsafe extern "C" fn lt_job_rollback(
    options: *const lt_job_options,
    out_result: *mut *mut lt_job_result,
) -> lt_status {
    catch_status(|| {
        if options.is_null() {
            return unsafe {
                store_job_result(
                    out_result,
                    lt_status::LT_STATUS_INVALID_ARGUMENT,
                    String::new(),
                    "options null".to_string(),
                )
            };
        }
        let o = unsafe { &*options };
        if let Err(st) = validate_header::<lt_job_options>(o.struct_size, o.abi_version) {
            return unsafe {
                store_job_result(out_result, st, String::new(), "bad header".to_string())
            };
        }
        let Ok(job) = (unsafe { read_cstr(o.job_dir) }) else {
            return unsafe {
                store_job_result(
                    out_result,
                    lt_status::LT_STATUS_INVALID_ARGUMENT,
                    String::new(),
                    "job_dir required".to_string(),
                )
            };
        };
        match rollback_job(Path::new(job)) {
            Ok(gen) => {
                let json = format!(
                    "{{\"schema\":\"localtune.cli.v1\",\"status\":\"ok\",\"generation\":{gen}}}"
                );
                unsafe {
                    store_job_result(out_result, lt_status::LT_STATUS_OK, json, String::new())
                }
            }
            Err((ec, msg)) => unsafe {
                store_job_result(out_result, status_from_i32(ec), String::new(), msg)
            },
        }
    })
}

/// # Safety
/// `options` and `out_result` must be valid pointers.
#[no_mangle]
pub unsafe extern "C" fn lt_job_delete(
    options: *const lt_job_options,
    out_result: *mut *mut lt_job_result,
) -> lt_status {
    catch_status(|| {
        if options.is_null() {
            return unsafe {
                store_job_result(
                    out_result,
                    lt_status::LT_STATUS_INVALID_ARGUMENT,
                    String::new(),
                    "options null".to_string(),
                )
            };
        }
        let o = unsafe { &*options };
        if let Err(st) = validate_header::<lt_job_options>(o.struct_size, o.abi_version) {
            return unsafe {
                store_job_result(out_result, st, String::new(), "bad header".to_string())
            };
        }
        let Ok(job) = (unsafe { read_cstr(o.job_dir) }) else {
            return unsafe {
                store_job_result(
                    out_result,
                    lt_status::LT_STATUS_INVALID_ARGUMENT,
                    String::new(),
                    "job_dir required".to_string(),
                )
            };
        };
        match delete_job(Path::new(job), o.confirm_synthetic) {
            Ok(()) => unsafe {
                store_job_result(
                    out_result,
                    lt_status::LT_STATUS_OK,
                    "{\"schema\":\"localtune.cli.v1\",\"status\":\"ok\",\"deleted\":true}"
                        .to_string(),
                    String::new(),
                )
            },
            Err((ec, msg)) => unsafe {
                store_job_result(out_result, status_from_i32(ec), String::new(), msg)
            },
        }
    })
}

/// # Safety
/// `options` and `out_result` must be valid pointers.
#[no_mangle]
pub unsafe extern "C" fn lt_job_benchmark(
    options: *const lt_job_options,
    out_result: *mut *mut lt_job_result,
) -> lt_status {
    catch_status(|| {
        if options.is_null() {
            return unsafe {
                store_job_result(
                    out_result,
                    lt_status::LT_STATUS_INVALID_ARGUMENT,
                    String::new(),
                    "options null".to_string(),
                )
            };
        }
        let o = unsafe { &*options };
        if let Err(st) = validate_header::<lt_job_options>(o.struct_size, o.abi_version) {
            return unsafe {
                store_job_result(out_result, st, String::new(), "bad header".to_string())
            };
        }
        let Ok(model_dir) = (unsafe { read_cstr(o.model_dir) }) else {
            return unsafe {
                store_job_result(
                    out_result,
                    lt_status::LT_STATUS_INVALID_ARGUMENT,
                    String::new(),
                    "model_dir required".to_string(),
                )
            };
        };
        let iters = o.max_updates.max(1) as usize;
        match run_gpt2_bench(&BenchConfig {
            model_dir: Path::new(model_dir).to_path_buf(),
            seq_len: 4,
            lora_rank: 2,
            lora_alpha: 4.0,
            warmup_iters: 1,
            measure_iters: iters,
            check_journal: true,
            max_total_bytes: 0,
        }) {
            Ok(report) => unsafe {
                store_job_result(
                    out_result,
                    lt_status::LT_STATUS_OK,
                    format_bench_json(&report),
                    String::new(),
                )
            },
            Err((ec, msg)) => unsafe {
                store_job_result(out_result, status_from_i32(ec), String::new(), msg)
            },
        }
    })
}

/// # Safety
/// `result` must be null or returned by an `lt_job_*` function.
#[no_mangle]
pub unsafe extern "C" fn lt_job_result_status(result: *const lt_job_result) -> lt_status {
    if result.is_null() {
        return lt_status::LT_STATUS_INVALID_ARGUMENT;
    }
    unsafe { (*result).status }
}

/// # Safety
/// `result` must be null or returned by an `lt_job_*` function.
#[no_mangle]
pub unsafe extern "C" fn lt_job_result_json(result: *const lt_job_result) -> *const c_char {
    if result.is_null() {
        return std::ptr::null();
    }
    unsafe { (*result).json.as_ptr() }
}

/// # Safety
/// `result` must be null or returned by an `lt_job_*` function.
#[no_mangle]
pub unsafe extern "C" fn lt_job_result_error(result: *const lt_job_result) -> *const c_char {
    if result.is_null() {
        return std::ptr::null();
    }
    unsafe { (*result).error.as_ptr() }
}

/// # Safety
/// `result` must be null or returned by an `lt_job_*` function and freed at most once.
#[no_mangle]
pub unsafe extern "C" fn lt_job_result_free(result: *mut lt_job_result) {
    if !result.is_null() {
        unsafe {
            drop(Box::from_raw(result));
        }
    }
}

#[allow(dead_code)]
fn _version_const_used() -> &'static str {
    LOCALTUNE_VERSION_STRING
}
