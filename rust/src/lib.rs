// SPDX-License-Identifier: Apache-2.0
//! Memory-safe, zero-dependency Rust edge utilities and optional C11 FFI host for LocalTune.
//!
//! Works strictly offline on Windows, macOS, Linux, and Android arm64.

#![warn(missing_docs)]
#![deny(unsafe_op_in_unsafe_fn)]

pub mod autograd;
pub mod bench;
pub mod budget;
pub mod dispatch;
pub mod gemma;
pub mod gpt2;
pub mod inspector;
pub mod journal;
pub mod json_lite;
pub mod jsonl;
pub mod llama;
pub mod losses;
pub mod optim;
pub mod platform;
pub mod preference;
pub mod quant;
pub mod qwen;
pub mod runner;
pub mod safetensors;
pub mod session;
pub mod sha256;
pub mod streaming;
pub mod tensor;
pub mod tokenizer;

#[cfg(feature = "native-ffi")]
pub mod ffi;

/// LocalTune CLI schema identifier.
pub const CLI_SCHEMA: &str = "localtune.cli.v1";

/// Public C11 ABI version mirrored by this crate.
pub const ABI_VERSION: u32 = 1;

/// Package version string.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Exit codes matching `lt_exit_code_for_status` in `localtune.h`.
pub mod exit_code {
    /// Success.
    pub const OK: i32 = 0;
    /// Invalid arguments, state, or dataset/format error.
    pub const DATA_OR_ARG: i32 = 2;
    /// Feature unsupported in this build configuration.
    pub const UNSUPPORTED: i32 = 3;
    /// Memory or disk admission refused before loading weights.
    pub const BUDGET_REFUSED: i32 = 4;
    /// I/O or internal error.
    pub const IO_OR_INTERNAL: i32 = 5;
    /// Numeric error (NaN/Inf).
    pub const NUMERIC: i32 = 6;
    /// Cancelled.
    pub const CANCELLED: i32 = 7;
    /// ABI or schema version mismatch.
    pub const VERSION_MISMATCH: i32 = 8;
}

/// Escape a string safely for JSON output without external crates.
pub fn json_escape(input: &str) -> String {
    let mut out = String::with_capacity(input.len() + 2);
    for ch in input.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0C}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out
}
