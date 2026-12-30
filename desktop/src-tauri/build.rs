// SPDX-License-Identifier: Apache-2.0
//! Build script for `localtune-desktop`.
//!
//! Invokes `tauri_build::build()` only when the optional `tauri-host` feature
//! is enabled so default offline builds remain zero-dependency.

fn main() {
    #[cfg(feature = "tauri-host")]
    tauri_build::build();
}
