# Changelog

## 0.1.0 (2026-12-30)

- Consolidated single C++17 native training runtime (`LocalTune::core`) merging
  supervised LoRA, autograd, streaming attention, memory/power monitors, and
  model breadth with standalone DPO, KTO, and preference scoring.
- Wired `LlamaModel` with 9-arg Llama-3 RoPE scaling (`LT_MODEL_FAMILY_LLAMA = 4`,
  `LLAMA(4)` in `LocalTune.java`), and fixed a frozen-base gradient writeback bug
  in `autograd_engine.cpp` by checking `requires_grad()` / `retains_grad()`.
- Unified public C11 ABI (`<localtune/localtune.h>`, `lt_*`, `lt_job_*`),
  move-only C++17 RAII facade (`<localtune/localtune.hpp>`, `localtune::`),
  modular CLI (`localtune`), CMake package (`LocalTune::core`) + warning/sanitizer
  helpers (`cmake/`), Android SDK (`dev.localtune.sdk.LocalTune`, `localtune_jni`),
  redesigned 5-destination Material 3 Android app (`dev.localtune.app`), and
  sample (`dev.localtune.sample`).
- Added zero-dependency, `#![forbid(unsafe_code)]`-first Rust edge binary &
  library (`rust/localtune-edge`) for `probe`, `inspect`, `inspect-data`, `plan`,
  `verify-journal`, and optional `--features native-ffi` C11 bindings.
- Added macOS `mach` `host_statistics64` memory telemetry alongside Windows and
  Linux host queries in `job_runner.cpp` and `rust/src/platform.rs`.
- Added offline benchmark harness (`benchmarks/localtune_bench`,
  `localtune_memory_matrix`, `bench_compare.py`), 7 pure-offline Python tools
  (`tools/offline/`), and `localtune.plan.v1` example recipes (`examples/`).
- Added bounded pre-allocation model inspector (`model_inspector`), SAX-based
  strict JSONL v1 reader (`jsonl_data`), crash-safe versioned generation journal
  with SHA-256 verification and atomic pointer swap (`checkpoint_journal`), and
  stage-wise resource budget + thermal hysteresis controller (`budget_planner`).
- Added consolidated edge documentation (`docs/INDEX.md`, `PROBLEM_STATEMENT.md`,
  `ROADMAP.md`, `HISTORICAL_VALIDATION.md` with prior reference benchmark
  tables), white-background paginated documentation website (`tools/build_site.py`
  -> `site/`), GitHub Pages workflow (`.github/workflows/pages.yml`),
  cross-OS GitHub Actions CI workflow (`.github/workflows/ci.yml`), synthetic
  fixture generator (`tools/make_tiny_fixture.py`), source-tree hygiene auditor
  (`tools/check_tree.py`), and out-of-tree C11/C++17 consumer checks.
