<!-- SPDX-License-Identifier: Apache-2.0 -->
# Problem Statement (PS)

## Background

On-device large language model (LLM) adaptation has historically been trapped
between two extremes:

1. **Cloud-only fine-tuning:** Private notes, domain prompts, and user
   feedback leave the device, requiring recurring GPU bills, internet access,
   API keys, and remote trust boundaries.
2. **Phone-only research prototypes:** Early mobile training stacks proved
   native C++ backpropagation is feasible on smartphones, yet remained split
   across separate SFT LoRA and DPO/KTO script repositories, tied to
   phone-centric framing, fragile scripts, and limited cross-platform
   durability.

## Core Problem

> How can a single, offline-first, license-clean open-source runtime perform
> verifiable **supervised (`SFT LoRA`) and preference-aligned (`DPO`, `KTO`)**
> fine-tuning across **generic local and edge environments** — Windows, macOS,
> Linux PCs/laptops/mini-PCs/SBCs, and Android arm64 devices — without network
> calls, silent out-of-memory crashes, unrecoverable checkpoint corruption, or
> fabricated hardware claims?

## Specific Failure Modes LocalTune Addresses

| # | Failure Mode in Earlier Stacks | LocalTune Solution |
| --- | --- | --- |
| 1 | **Split engines & drifting semantics** between separate SFT and DPO/KTO stacks | One unified C++17 core (`LocalTune::core`) behind a single pure C11 ABI (`lt_*`, `lt_job_*`, 53 exported symbols, 0 legacy symbols). |
| 2 | **Loading full weights before checking fit**, causing OS kills / swap storms on constrained edge devices | Zero-weight-load `model_inspector` + overflow-checked stage-wise `BudgetPlanner` that refuses infeasible plans (`exit 4`) before reading tensors. |
| 3 | **Unsafe dataset parsing & path/row leaks** in diagnostics | Zero-DOM SAX strict JSONL v1 reader (`RFC 3629` UTF-8, duplicate/escaped-key rejection) emitting canary-free `row N [CODE]` errors. |
| 4 | **Non-atomic checkpoints & drifted resume state** | Versioned `CheckpointJournal` (`localtune.journal.v1`) storing adapter tensors, Adam `m`/`v`/`step`, and sampler order/cursor with SHA-256 checksums, `.staging` recovery, and atomic pointer swap (`MoveFileExW` on Windows, `fsync` + `rename` on POSIX). |
| 5 | **Silent gradient bugs on frozen weights or fused projections** | Strict `requires_grad()` writeback gating in `autograd_engine.cpp` (preventing wasted RAM / corrupted `.grad()` on frozen base weights), autograd-aware QKV slices, and deterministic finite-loss checks. |
| 6 | **Mobile-only tooling & unsafe control-plane parsing** | Cross-platform OS memory/disk telemetry (`Windows`, `macOS`, `Linux`, `Android`) plus a zero-dependency Rust edge binary (`localtune-edge`, `#![forbid(unsafe_code)]` on 6 of 8 modules) for safe preflight, probing, and independent SHA-256 journal verification. |

## Non-Goals (Explicit Boundaries)

- No cloud training API, remote LLM judge, telemetry, or automatic model downloads.
- No federated multi-device server orchestration or ADB phone-farm scripts.
- No GGUF inference runtime (fine-tuning consumes local Hugging Face SafeTensors snapshots and exports versioned JSONL LoRA adapters).
- No fabricated GPU, macOS-hardware, Android-device, or real-weight benchmark claims where those assets or devices were not executed.

## Target Users & Edge Environments

- **Local developers & researchers** adapting compact models (GPT-2, Gemma 3, Qwen2/3/3.5, Llama/Llama-3) privately on Windows, macOS, or Linux machines.
- **Edge & embedded integrators** embedding `LocalTune::core` via C11 (`lt_*`), C++17 RAII (`localtune.hpp`), or Rust (`localtune-edge` / optional `--features native-ffi`).
- **Mobile app builders** shipping an offline-only Android arm64 SDK/AAR (`:sdk`, zero `INTERNET` permission) and Material 3 companion app (`:app`).

## Verification Gates

Every capability in LocalTune is gated on honest, reproducible evidence:

1. **Zero network & zero leaks** verified statically (`check_tree.py`, manifest audit, canary-free logs).
2. **Exact resume parity** (pause + resume matches uninterrupted training bit-for-bit on host synthetic workloads).
3. **Out-of-tree ABI conformance** (`ConsumerC11`, `ConsumerCXX17`, `nm` symbol audit: `53+` `lt_*` symbols, `0` legacy symbols).
4. **Clear separation** between verified host synthetic runs, prior reference benchmarks, and untested real-weight/hardware targets.
