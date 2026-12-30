<!-- SPDX-License-Identifier: Apache-2.0 -->
# `localtune-edge` (Rust Edge Runtime & Safe Control Plane)

Zero-dependency, offline-first Rust binary and library crate for **Windows,
macOS, Linux PCs/workstations, and Android arm64** edge hosts.

## Desktop engine migration status

The Rust engine provides a pure-Rust GPT-2
SFT LoRA path with durable checkpoint writing, exact pause/resume, and
read-only evaluation, plus multi-family SFT dispatch (`llama`, `gemma`, `qwen`)
and DPO/KTO library primitives. Default builds also include the offline
`localtune.bench.v1` benchmark harness and synthetic `localtune.memory_matrix.v1`
planner sweep. The `native-ffi` feature selects the matching C++ provider for
delegated jobs while `plan`, `bench`, and `memory-matrix` remain pure Rust.
Check `capabilities --json`
before enabling additional CLI objectives. The full CMake Rust provider remains
gated.

The Tauri v2 desktop host consumes this
library separately. Android keeps its current C++ implementation.

## Why Rust here?

- `#![forbid(unsafe_code)]` on all 24 pure-Rust modules:
  `autograd`, `bench`, `budget`, `dispatch`, `gemma`, `gpt2`, `inspector`,
  `journal`, `json_lite`, `jsonl`, `llama`, `losses`, `main`, `optim`,
  `preference`, `quant`, `qwen`, `runner`, `safetensors`, `session`, `sha256`,
  `streaming`, `tensor`, and `tokenizer`.
- Only `platform.rs` (OS memory/disk queries via Win32 / mach / `statvfs`) and
  optional `ffi.rs` (`--features native-ffi` C11 `lt_*` bridge) touch `unsafe`,
  each with documented `// SAFETY:` invariants.
- Constant-memory streaming validation for JSONL v1 datasets and SHA-256
  `CheckpointJournal` verification, plus checked-overflow `u64` admission
  budgeting before loading any model weights.
- Zero external crates: builds 100% offline with `std` only.

## Bidirectional GPT-2 checkpoint parity

The pure-Rust `runner` and the C++ core share the exact `localtune.journal.v1`
on-disk contract (`CURRENT`, `gen-<N>/manifest.json`, `gen-<N>/state.bin`, and
SHA-256 digests). A GPT-2 SFT LoRA job paused in C++ can be verified and
resumed in Rust, and a GPT-2 job paused in Rust can be verified and resumed in
C++ (`tests/test_rust_parity.py`).

## Sibling C11 ABI crate (`rust/abi/`)

The sibling [`rust/abi/`](./abi/) crate (`localtune-abi` / `localtune_core_rs`,
built as `rlib`, `staticlib`, and `cdylib`) exports all 53 `lt_*` / `lt_job_*`
C11 ABI symbols declared in `native/include/localtune/localtune.h`, with C ABI
layout checks in [`rust/abi/tests/abi_layout.rs`](./abi/tests/abi_layout.rs).
It keeps `panic = "unwind"` in `[profile.release]` so `catch_status` traps
every fallible entrypoint and prevents panics from unwinding across C callers.

## Build and test offline

```sh
cargo build --release --offline --target-dir ../build/rust
cargo test --offline --target-dir ../build/rust
cargo clippy --offline --target-dir ../build/rust --all-targets -- -D warnings
cargo fmt --check
```

## Subcommands

| Verb | Mode | Purpose |
| --- | --- | --- |
| `probe` | Pure Rust | Detect OS, arch, logical CPUs, total/available RAM, free disk, and edge device class |
| `inspect` | Pure Rust | Bounded zero-weight-load `config.json` + `safetensors` validation & SHA-256 fingerprint |
| `inspect-data` | Pure Rust | Streaming strict JSONL v1 validator (`sft`, `dpo`, `kto`) with canary-free errors |
| `plan` | Pure Rust | Overflow-checked stage-wise RAM & disk admission check (exit `4` on refusal) |
| `verify-journal` | Pure Rust | Read-only SHA-256 verification of `CURRENT`, `manifest.json`, `state.bin`, and orphan `.staging` dirs |
| `train` | Pure Rust | Durable GPT-2 SFT LoRA training via `runner::run_sft_job`, or non-GPT-2 (`llama`, `gemma`, `qwen`) SFT via `dispatch::dispatch_sft_any_family` when `vocab.json` + `merges.txt` exist (`tokenizer.json`-only models return exit `3` `UNSUPPORTED`) |
| `resume` | Pure Rust | Resume a paused GPT-2 SFT LoRA `CheckpointJournal` (supports bidirectional `Rust <-> C++` checkpoints) |
| `evaluate` | Pure Rust | Read-only validation loss evaluation over a committed GPT-2 generation |
| `activate` / `rollback` / `delete` | Pure Rust | Journal lifecycle management (`delete` requires explicit `--confirm-synthetic`) |
| `benchmark` / `bench` | Pure Rust (or `--features native-ffi` for `benchmark`) | Run offline GPT-2 SFT LoRA benchmark emitting `localtune.bench.v1` JSON (compatible with `benchmarks/bench_compare.py`; supports `--seq-len`, `--lora-rank`, `--lora-alpha`, `--warmup`, `--iters`, `--check-journal`) |
| `memory-matrix` | Pure Rust | Emit synthetic `localtune.memory_matrix.v1` admission sweep across edge host tiers (`--streamed` default, `--dense` toggle) |

## Optional native C11 FFI link

When Rust and C++ share the same toolchain ABI (e.g. Linux/macOS GNU/Clang, or
Windows with matching MSVC or GNU toolchains):

```sh
LOCALTUNE_LIB_DIR="$PWD/../out/install/lib" \
  cargo build --release --offline --features native-ffi --target-dir ../build/rust-ffi
```

On Windows, use matching MSVC or GNU toolchains for both sides of an FFI
build. A default Cargo build runs independently of the C++ link toolchain.
