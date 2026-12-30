// SPDX-License-Identifier: Apache-2.0
//! Safe RAII Rust bindings over the pure C11 LocalTune ABI (`native/include/localtune/localtune.h`).
//!
//! Compiled only with `--features native-ffi` when `LOCALTUNE_LIB_DIR` points to
//! a matching-ABI `liblocaltune_core.a` / `localtune_core.lib`.

use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int};
use std::ptr;

#[repr(C)]
#[allow(non_camel_case_types)]
struct lt_session {
    _private: [u8; 0],
}

#[repr(C)]
#[allow(non_camel_case_types)]
struct lt_job_result {
    _private: [u8; 0],
}

/// C11 `lt_job_options` mirror.
#[repr(C)]
pub struct LtJobOptions {
    /// Struct size in bytes.
    pub struct_size: u32,
    /// ABI version (`1`).
    pub abi_version: u32,
    /// Optional model directory C string.
    pub model_dir: *const c_char,
    /// Optional JSONL dataset path C string.
    pub data_path: *const c_char,
    /// Optional JSON config path C string.
    pub config_path: *const c_char,
    /// Optional job directory C string.
    pub job_dir: *const c_char,
    /// Optional split name C string.
    pub split: *const c_char,
    /// Maximum optimizer updates.
    pub max_updates: i32,
    /// Pause cleanly after N updates (`0` = disabled).
    pub pause_after_update: i32,
    /// Available memory override (`0` = host probe).
    pub available_memory_bytes: u64,
    /// Available disk override (`0` = volume probe).
    pub available_disk_bytes: u64,
    /// Target generation ID for `activate`.
    pub generation: u64,
    /// Required safety confirmation flag for `delete`.
    pub confirm_synthetic: bool,
}

extern "C" {
    fn lt_abi_version() -> u32;
    fn lt_version_string() -> *const c_char;
    fn lt_exit_code_for_status(status: c_int) -> c_int;
    fn lt_last_error() -> *const c_char;
    fn lt_job_default_options() -> LtJobOptions;
    fn lt_job_plan(options: *const LtJobOptions, out: *mut *mut lt_job_result) -> c_int;
    fn lt_job_train(
        options: *const LtJobOptions,
        resume_existing: bool,
        out: *mut *mut lt_job_result,
    ) -> c_int;
    fn lt_job_evaluate(options: *const LtJobOptions, out: *mut *mut lt_job_result) -> c_int;
    fn lt_job_activate(options: *const LtJobOptions, out: *mut *mut lt_job_result) -> c_int;
    fn lt_job_rollback(options: *const LtJobOptions, out: *mut *mut lt_job_result) -> c_int;
    fn lt_job_delete(options: *const LtJobOptions, out: *mut *mut lt_job_result) -> c_int;
    fn lt_job_benchmark(options: *const LtJobOptions, out: *mut *mut lt_job_result) -> c_int;
    fn lt_job_result_json(result: *const lt_job_result) -> *const c_char;
    fn lt_job_result_error(result: *const lt_job_result) -> *const c_char;
    fn lt_job_result_free(result: *mut lt_job_result);
    fn lt_session_destroy(session: *mut lt_session);
}

/// Safe owned handle for an `lt_job_result`.
pub struct JobResultHandle {
    ptr: *mut lt_job_result,
}

impl JobResultHandle {
    /// Return the JSON payload owned by the native handle.
    pub fn json(&self) -> String {
        // SAFETY: `self.ptr` is guaranteed non-null while alive.
        unsafe {
            let p = lt_job_result_json(self.ptr);
            if p.is_null() {
                String::new()
            } else {
                CStr::from_ptr(p).to_string_lossy().into_owned()
            }
        }
    }

    /// Return the sanitized error message owned by the native handle.
    pub fn error(&self) -> String {
        // SAFETY: `self.ptr` is guaranteed non-null while alive.
        unsafe {
            let p = lt_job_result_error(self.ptr);
            if p.is_null() {
                String::new()
            } else {
                CStr::from_ptr(p).to_string_lossy().into_owned()
            }
        }
    }
}

impl Drop for JobResultHandle {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: `self.ptr` was allocated by `lt_job_*` and is freed exactly once.
            unsafe { lt_job_result_free(self.ptr) };
            self.ptr = ptr::null_mut();
        }
    }
}

/// Safe wrapper over `lt_session` ensuring deterministic cleanup.
pub struct SessionHandle {
    ptr: *mut lt_session,
}

impl Drop for SessionHandle {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: `self.ptr` is owned and freed exactly once.
            unsafe { lt_session_destroy(self.ptr) };
            self.ptr = ptr::null_mut();
        }
    }
}

/// Query ABI version from the linked C library.
pub fn abi_version() -> u32 {
    // SAFETY: pure constant getter.
    unsafe { lt_abi_version() }
}

/// Query version string from the linked C library.
pub fn version_string() -> String {
    // SAFETY: returns static NUL-terminated C string.
    unsafe {
        let p = lt_version_string();
        if p.is_null() {
            String::new()
        } else {
            CStr::from_ptr(p).to_string_lossy().into_owned()
        }
    }
}

/// Execute any `lt_job_*` verb safely and return `(exit_code, json_payload, error_msg)`.
pub fn run_native_job(
    verb: &str,
    model_dir: Option<&str>,
    data_path: Option<&str>,
    config_path: Option<&str>,
    job_dir: Option<&str>,
    split: &str,
    max_updates: i32,
    pause_after_update: i32,
    available_memory_bytes: u64,
    available_disk_bytes: u64,
    generation: u64,
    confirm_synthetic: bool,
) -> (i32, String, String) {
    let to_c = |opt: Option<&str>| opt.and_then(|s| CString::new(s).ok());
    let c_model = to_c(model_dir);
    let c_data = to_c(data_path);
    let c_cfg = to_c(config_path);
    let c_job = to_c(job_dir);
    let c_split = CString::new(split).unwrap_or_else(|_| CString::new("validation").unwrap());

    // SAFETY: pure value struct initialization.
    let mut opts = unsafe { lt_job_default_options() };
    opts.model_dir = c_model.as_ref().map_or(ptr::null(), |s| s.as_ptr());
    opts.data_path = c_data.as_ref().map_or(ptr::null(), |s| s.as_ptr());
    opts.config_path = c_cfg.as_ref().map_or(ptr::null(), |s| s.as_ptr());
    opts.job_dir = c_job.as_ref().map_or(ptr::null(), |s| s.as_ptr());
    opts.split = c_split.as_ptr();
    opts.max_updates = max_updates;
    opts.pause_after_update = pause_after_update;
    opts.available_memory_bytes = available_memory_bytes;
    opts.available_disk_bytes = available_disk_bytes;
    opts.generation = generation;
    opts.confirm_synthetic = confirm_synthetic;

    let mut raw: *mut lt_job_result = ptr::null_mut();
    // SAFETY: all pointers inside `opts` outlive this synchronous C call.
    let status = unsafe {
        match verb {
            "plan" => lt_job_plan(&opts, &mut raw),
            "train" => lt_job_train(&opts, false, &mut raw),
            "resume" => lt_job_train(&opts, true, &mut raw),
            "evaluate" => lt_job_evaluate(&opts, &mut raw),
            "activate" => lt_job_activate(&opts, &mut raw),
            "rollback" => lt_job_rollback(&opts, &mut raw),
            "delete" => lt_job_delete(&opts, &mut raw),
            "benchmark" => lt_job_benchmark(&opts, &mut raw),
            _ => return (2, String::new(), "unknown native job verb".to_string()),
        }
    };
    let exit_code = unsafe { lt_exit_code_for_status(status) };
    if raw.is_null() {
        let msg = unsafe {
            let p = lt_last_error();
            if p.is_null() {
                "native call failed".to_string()
            } else {
                CStr::from_ptr(p).to_string_lossy().into_owned()
            }
        };
        return (exit_code, String::new(), msg);
    }
    let handle = JobResultHandle { ptr: raw };
    (exit_code, handle.json(), handle.error())
}
