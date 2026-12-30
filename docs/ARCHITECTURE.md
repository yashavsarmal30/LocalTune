
<!-- SPDX-License-Identifier: Apache-2.0 -->

# LocalTune Architecture

The CMake provider defaults to C++. The separate Cargo build includes native
GPT-2 SFT and journal operations. The Tauri v2 host calls the Rust library
through typed commands. The host manages windows and user selections, while
the engine owns admission, training and persistence. Android retains C++ and JNI.

LocalTune is an **offline-first local and edge-device fine-tuning and
preference-alignment runtime**. It runs SFT LoRA, pairwise DPO, and binary KTO
directly on the user's local hardware — **Windows, macOS, Linux PCs/laptops,
and Android arm64 devices** — with zero cloud calls, zero telemetry, zero
federated servers, and zero automatic model downloads.

## Architectural layers

1. **Native C++17 engine (`native/finetune_ops/`):**
   - Tensor storage, FP32/FP16/BF16 dtype helpers, optional BLAS (default `OFF`, pure portable C++), and memory manager / arena / step arena.
   - Topological autograd engine (`autograd_engine.cpp`, `backward_functions.cpp`) with `GradModeGuard`, `clear_graph()`, and strict `requires_grad()` writeback gating so frozen base parameters never receive gradients or waste RAM.
   - Streaming memory-efficient attention (`memory_efficient_attention.cpp`), activation checkpointing, and frozen-parameter disk offload (`memory/parameter_sharder.cpp`).
   - Model graphs: `GPT2Model`, `GemmaModel`, `QwenModel` (Qwen2 / Qwen3 / Qwen3.5 text), and `LlamaModel` (with 9-arg Llama-3 RoPE scaling), unified behind `AutoModelForCausalLM` and `ModelRegistry` with `[V, H]` `lm_head_weight_for_loss()` and `forward_hidden()`.
   - Trainers and losses: SFT LoRA (`streaming_lm_cross_entropy`, `LoRALinear`, `Adam` with `export_slot`/`import_slot`), pairwise DPO (`dpo_loss`, `preference_batch`, `preference_scoring`, `dpo_trainer`), and binary KTO (`kto_batch`, `kto_trainer` with detached KL baseline).
   - Bounded `SafeTensorsReader` (`nlohmann/json` v3.12.0, strict shape/offset/path checks), tokenizers (`tokenizer_bpe`, `tokenizer_gemma`, `TokenizerFactory`), and `PowerMonitor`.

2. **Runtime & durable session layer (`native/runtime/`):**
   - `model_inspector`: bounded pre-allocation validator for `config.json`, tokenizers, and single/sharded safetensors (`gpt2`, `gemma`, `qwen`, `llama`).
   - `jsonl_data`: zero-DOM SAX strict JSONL v1 reader with RFC 3629 UTF-8 checks, duplicate/escaped-key rejection, and canary-free `row N [CODE]` errors.
   - `budget_planner`: overflow-safe stage-wise RAM and disk admission estimator plus `ThermalController` hysteresis.
   - `checkpoint_journal`: versioned generation journal (`localtune.journal.v1`), SHA-256 integrity checks, orphan `.staging` recovery, atomic `CURRENT` pointer replace (Windows `MoveFileExW` / POSIX `fsync` + `rename`), rollback, and confirmed erase.
   - `job_runner`: end-to-end execution over Windows (`GlobalMemoryStatusEx`), macOS (`host_statistics64`), and Linux (`/proc/meminfo` / `sysconf`).
   - `session`: thread-safe state machine with bounded event queue preserving terminal events.

3. **Stable public ABI (`native/include/localtune/` & `native/api/`):**
   - Pure C11 ABI (`localtune.h`, `lt_*`, **53** exported symbols, `0` legacy symbols) including single-execution opaque `lt_job_*` result handles.
   - Move-only C++17 RAII facade (`localtune.hpp`).

4. **Command-line & control-plane binaries:**
   - **C++ CLI (`cli/`, target `localtune`):** modular `cli_args`, `cli_output`, `cli_commands`, `main` strictly over `<localtune/localtune.h>` (`help`, `version`, `capabilities`, `inspect`, `inspect-data`, `plan`, `train`, `resume`, `evaluate`, `activate`, `rollback`, `delete`, `benchmark`).
   - **Rust Edge CLI** (`rust/`) provides inspection, planning, GPT-2 SFT, journal verification and lifecycle operations. Optional `native-ffi` selects C++ job delegation. Check `capabilities --json` for the selected build.
   - **Benchmarks (`benchmarks/`):** `localtune_bench`, `localtune_memory_matrix`, and `bench_compare.py`.

5. **Android SDK, Sample, and Compose App (`android/`):**
   - `:sdk` (`dev.localtune.sdk.LocalTune`, hardened `localtune_jni.cpp` over `lt_*` only, opaque handle registry, 16 KB ELF page-size alignment, no OpenBLAS).
   - `:sample` (`dev.localtune.sample`, minimal offline consumer).
   - `:app` (`dev.localtune.app`, zero `INTERNET`/cleartext/backup, 5-destination Material 3 UI, `Home`/`Session`/`Compare`/`Versions`/`Privacy`, off-main `Dispatchers.IO`).

## Design invariants

- **Current native core:** CLI, C++ SDK, Rust `native-ffi` host, benchmarks, and Android JNI consume the C++ `LocalTune::core` target. During migration, explicitly select one provider per artifact; Android must continue resolving the target to C++ without Cargo. A validated Rust desktop provider will preserve the installed C ABI and C++ header facade.
- **No-load admission:** `plan` and `train` check RAM and disk budgets against inspected metadata **before** reading tensor payloads.
- **Sanitized offline boundaries:** private paths and training-row text are redacted from diagnostics and never transmitted over a network.
- **Immutable base + exact resume:** frozen base weights remain byte-identical; `CheckpointJournal` snapshots adapter tensors, Adam `m`/`v`/`step`, and sampler order/cursor so pause+resume matches uninterrupted runs bit-for-bit.

See [ARCHITECTURE_DIAGRAMS.md](ARCHITECTURE_DIAGRAMS.md) for Mermaid diagrams.
