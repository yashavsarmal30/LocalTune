
<!-- LocalTune modification (2026-12-30): Rebranded and rewritten for generic local and edge hosts (Windows, macOS, Linux, Android arm64) plus the Rust localtune-edge CLI. -->

# Getting Started with LocalTune

LocalTune runs entirely offline on your **local PC (Windows, Linux), Mac
(Apple Silicon / Intel), or Android arm64 device**. No cloud account, API key,
or automatic weight download is required.

## Prerequisites

- **Core C++17 runtime & CLI:** CMake 3.22+, Ninja, C11/C++17 compiler (GCC, Clang, AppleClang, or MSVC), Python 3.10+ (for synthetic fixtures and tooling tests).
- **Rust edge binary (`rust/localtune-edge`):** Rust 1.75+ (`rustc` / `cargo`); zero external crates needed (builds with `--offline`).
- **Android SDK / App (optional):** Android SDK 35, NDK `26.1.10909125`, CMake `3.22.1`, Gradle 8.7 wrapper JAR provisioned locally (`android/README.md`).

## 1. Build and test the C++17 engine & CLI

```sh
cmake -S . -B build/release -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_TESTS=ON \
  -DLOCALTUNE_BUILD_BENCHMARKS=ON \
  -DUSE_BLAS=OFF \
  -DLOCALTUNE_ENABLE_TEST_ASSERTS=ON
cmake --build build/release --parallel 2
ctest --test-dir build/release --no-tests=error --output-on-failure
```

Install headers, `liblocaltune_core`, CMake package config, and `localtune`:

```sh
cmake --install build/release --prefix "$PWD/out/install"
```

## 2. Build and run the memory-safe Rust edge binary (`localtune-edge`)

```sh
cargo build --manifest-path rust/Cargo.toml --release --offline --target-dir build/rust
cargo test --manifest-path rust/Cargo.toml --offline --target-dir build/rust
```

Probe your Windows, macOS, or Linux machine and validate assets without loading
any weights into memory:

```sh
./build/rust/release/localtune-edge probe --json
python3 -B tools/make_tiny_fixture.py --out .private/tiny-gpt2 --kind gpt2 --seed 42
./build/rust/release/localtune-edge inspect --model .private/tiny-gpt2 --json
./build/rust/release/localtune-edge inspect-data --data examples/data/sft.jsonl --objective sft --json
./build/rust/release/localtune-edge plan --model .private/tiny-gpt2 --config examples/sft.json --json
```

When Rust and C++ share the same ABI toolchain (Linux/macOS or matching Windows
MSVC/GNU), you can also link the native engine directly into `localtune-edge`:

```sh
LOCALTUNE_LIB_DIR="$PWD/out/install/lib" \
  cargo build --manifest-path rust/Cargo.toml --release --offline --features native-ffi --target-dir build/rust-ffi
```

## 3. Run an end-to-end offline SFT / DPO / KTO cycle (`localtune` CLI)

```sh
./out/install/bin/localtune inspect --model .private/tiny-gpt2 --json
./out/install/bin/localtune plan --model .private/tiny-gpt2 --config examples/sft.json --json
./out/install/bin/localtune train --model .private/tiny-gpt2 --config examples/sft.json --data .private/sft.jsonl --job .private/job-sft --max-updates 2 --pause-after-update 1 --json
./build/rust/release/localtune-edge verify-journal --job .private/job-sft --json
./out/install/bin/localtune resume --model .private/tiny-gpt2 --config examples/sft.json --data .private/sft.jsonl --job .private/job-sft --max-updates 1 --json
./out/install/bin/localtune evaluate --model .private/tiny-gpt2 --data .private/sft.jsonl --job .private/job-sft --split validation --json
./out/install/bin/localtune rollback --job .private/job-sft --json
./out/install/bin/localtune delete --job .private/job-sft --confirm-synthetic --json
```

See [examples/README.md](../examples/README.md) and [benchmarks/README.md](../benchmarks/README.md).
