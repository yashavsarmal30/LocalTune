<!-- SPDX-License-Identifier: Apache-2.0 -->
# LocalTune

LocalTune is an **offline-first local and edge-device fine-tuning and
preference-alignment runtime** (`SFT LoRA`, `DPO`, `KTO`) built for
**Windows, macOS, Linux PCs/laptops/mini-PCs, and Android arm64 devices**.

All training, inspection, validation, admission planning, checkpointing, and
benchmarking execute locally with zero network calls, zero cloud judges, zero
telemetry, zero federated servers, and zero automatic model downloads.

## Rust engine and desktop app

The [Rust CLI](rust/README.md) and [Tauri desktop app](desktop/README.md)
share a Rust training library. The CLI runs independently in a terminal.
The desktop frontend uses React, TypeScript and shadcn/ui. Check the
[platform guide](docs/PLATFORM_GUIDE.md) for tested scope. CMake still defaults
to C++ and Android retains the existing engine, JNI, SDK and app.

## Repository layout

| Path | Contents |
| --- | --- |
| `native/include/localtune/` | Public C11 (`localtune.h`, `lt_*` / `lt_job_*`) and move-only C++17 RAII (`localtune.hpp`) headers |
| `native/api/` | `lt_*` C ABI implementation (`53` exported symbols, `0` legacy symbols) |
| `native/runtime/` | Pre-flight model inspector, strict JSONL v1 SAX reader, crash-safe SHA-256 `CheckpointJournal`, overflow-safe `BudgetPlanner`, `ThermalController`, cross-platform job runner (`Windows`/`macOS`/`Linux`) |
| `native/finetune_ops/` | Unified C++17 tensor, autograd, streaming attention, tokenizer, GPT-2 / Gemma 3 / Qwen2–3.5 / Llama model graphs, LoRA, SFT, DPO, KTO, memory, Q8_0, and energy engine |
| `native/third_party/nlohmann/` | Bundled `nlohmann/json` v3.12.0 (MIT, embedded Apache-2.0 attribution) |
| `cli/` | Modular C++17 `localtune` CLI strictly over `<localtune/localtune.h>` |
| `rust/` | Zero-dependency, memory-safe Rust edge binary & library (`localtune-edge`: `probe`, `inspect`, `inspect-data`, `plan`, `verify-journal`, optional `--features native-ffi` C11 bindings) |
| `benchmarks/` | Offline `localtune_bench`, `localtune_memory_matrix`, and `bench_compare.py` |
| `cmake/` | Package config (`LocalTuneConfig.cmake.in`), warnings, and ASan/UBSan helpers |
| `android/` | `:sdk` (`dev.localtune.sdk.LocalTune` + hardened `localtune_jni`), `:app` (5-destination offline Material 3 Compose app), `:sample` |
| `tools/` | `make_tiny_fixture.py`, `check_tree.py`, and 7 pure-offline Python tools under `tools/offline/` |
| `examples/` | `localtune.plan.v1` JSON recipes (`sft`, `dpo`, `kto`, `*_qwen`) and synthetic JSONL v1 data |
| `tests/` | Native C++ tests, `test_cli_e2e.py`, tooling tests (`tests/tooling/`), and out-of-tree C11/C++17 consumers |
| `docs/` | Complete architecture, platform, API, model-support, Android, memory, energy, quantization, historical reference, and provenance docs ([docs/INDEX.md](docs/INDEX.md)) |

## Quickstart (offline)

### 1. Build & test the C++17 engine, CLI, and benchmarks

```sh
cmake -S . -B build/release -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_TESTS=ON \
  -DLOCALTUNE_BUILD_BENCHMARKS=ON \
  -DUSE_BLAS=OFF \
  -DLOCALTUNE_ENABLE_TEST_ASSERTS=ON
cmake --build build/release --parallel 2
ctest --test-dir build/release --no-tests=error --output-on-failure
cmake --install build/release --prefix "$PWD/out/install"
```

### 2. Build & run the memory-safe Rust edge binary (`localtune-edge`)

```sh
cargo build --manifest-path rust/Cargo.toml --release --offline --target-dir build/rust
cargo test --manifest-path rust/Cargo.toml --offline --target-dir build/rust
./build/rust/release/localtune-edge probe --json
```

See [rust/README.md](rust/README.md) for optional `--features native-ffi`
linking against a matching-ABI `liblocaltune_core.a` / `localtune_core.lib`.

### 3. Verify out-of-tree C11 and C++17 consumers

```sh
cmake -S tests/consumer -B build/consumer -G Ninja -DCMAKE_PREFIX_PATH="$PWD/out/install"
cmake --build build/consumer --parallel 2
ctest --test-dir build/consumer --no-tests=error --output-on-failure
```

### 4. Generate a tiny deterministic fixture and run offline

```sh
python3 -B tools/make_tiny_fixture.py --out .private/tiny --kind gpt2 --seed 42
./out/install/bin/localtune inspect --model .private/tiny --json
./out/install/bin/localtune plan --model .private/tiny --config examples/sft.json --json
```

## Documentation & Website (GitHub Pages)

Start at [docs/INDEX.md](docs/INDEX.md) for [Problem Statement (PS)](docs/PROBLEM_STATEMENT.md),
Architecture, Getting Started, Platform Guide (`Windows`, `macOS`, `Linux`, `Android`),
Model Support Matrix, C11 ABI, Rust edge CLI, Android SDK/App, Benchmarks,
[Roadmap](docs/ROADMAP.md), and [Historical Upstream Validation](docs/HISTORICAL_VALIDATION.md).

A white-background, zero-CDN, paginated static documentation website lives under
`site/` and is generated from repository Markdown and CSV files using pure Python
stdlib:

```sh
python3 -B tools/build_site.py --out site
```

`.github/workflows/pages.yml` builds and publishes `_site/` to GitHub Pages on
push to `main` or manual dispatch (enable **Settings → Pages → Source: GitHub
Actions** on the repository).

## Licensing & provenance

LocalTune is licensed under the **Apache License, Version 2.0** (`LICENSE` / `LICENSES/Apache-2.0.txt`).

- Bundled third-party dependencies retain their own copyright and license notices; see `THIRD_PARTY_NOTICES.md`.
- No license to separately supplied model weights or personal datasets is granted here.

See [docs/MODEL_SUPPORT.md](docs/MODEL_SUPPORT.md) and [docs/HISTORICAL_VALIDATION.md](docs/HISTORICAL_VALIDATION.md) — real pretrained weights and physical Android device runs are not validated in this offline workspace.
