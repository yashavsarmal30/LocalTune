// SPDX-License-Identifier: Apache-2.0
//! LocalTune hardened Tauri v2 desktop host library.
//!
//! Default builds compile with `std` and `localtune-edge` only. Enable the
//! optional `tauri-host` feature to compile the Tauri v2 IPC command bridge.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod service;
pub mod types;

#[cfg(feature = "tauri-host")]
pub mod tauri_host;
