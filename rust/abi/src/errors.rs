// SPDX-License-Identifier: Apache-2.0
//! Thread-local sanitized error buffer and panic-containment wrapper.

#![deny(unsafe_op_in_unsafe_fn)]

use crate::types::lt_status;
use std::cell::RefCell;
use std::ffi::{c_char, CString};
use std::panic::{catch_unwind, AssertUnwindSafe};

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::new("").unwrap_or_default());
}

/// Store a sanitized error message in thread-local storage.
pub fn set_last_error(msg: &str) {
    let clean: String = msg
        .chars()
        .map(|c| if c == '\0' { ' ' } else { c })
        .take(512)
        .collect();
    let cs = CString::new(clean).unwrap_or_else(|_| CString::new("error").unwrap_or_default());
    LAST_ERROR.with(|slot| {
        *slot.borrow_mut() = cs;
    });
}

/// Clear the thread-local error message.
pub fn clear_last_error() {
    LAST_ERROR.with(|slot| {
        *slot.borrow_mut() = CString::new("").unwrap_or_default();
    });
}

/// Return a borrowed pointer to the current thread's NUL-terminated error string.
pub fn last_error_ptr() -> *const c_char {
    LAST_ERROR.with(|slot| slot.borrow().as_ptr())
}

/// Copy the current thread's error string into `buffer`, returning required bytes excl. NUL (`strlen`),
/// matching `localtune.h` and `snprintf` semantics.
///
/// # Safety
/// If `buffer` is non-null, it must be valid for writes of `capacity` bytes.
pub unsafe fn copy_last_error(buffer: *mut c_char, capacity: usize) -> usize {
    LAST_ERROR.with(|slot| {
        let borrow = slot.borrow();
        let bytes = borrow.as_bytes_with_nul();
        let len_no_nul = bytes.len().saturating_sub(1);
        if !buffer.is_null() && capacity > 0 {
            let n = bytes.len().min(capacity);
            // SAFETY: Caller guarantees `buffer` is writable for `capacity >= n` bytes.
            unsafe {
                std::ptr::copy_nonoverlapping(bytes.as_ptr().cast::<c_char>(), buffer, n);
                if n == capacity {
                    *buffer.add(capacity - 1) = 0;
                }
            }
        }
        len_no_nul
    })
}

/// Execute an FFI body while guaranteeing no Rust panic ever unwinds across C.
pub fn catch_status<F: FnOnce() -> lt_status>(f: F) -> lt_status {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(st) => st,
        Err(_) => {
            set_last_error("internal Rust panic contained at ABI boundary");
            lt_status::LT_STATUS_INTERNAL_ERROR
        }
    }
}
