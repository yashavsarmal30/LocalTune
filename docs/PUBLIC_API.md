
<!-- LocalTune modification (2026-12-30): Consolidated and rebranded public API documentation. Updated for LocalTune C11 lt_* / lt_job_* ABI, C++17 facade, Rust crate, and Android SDK. -->

# LocalTune Public API Overview

LocalTune exposes one unified native core (`LocalTune::core`) through four
clean public surfaces:

| Surface | Header / Entry Point | Target Use |
| --- | --- | --- |
| **Pure C11 ABI** | `native/include/localtune/localtune.h` (`lt_*`, `lt_job_*`) | Language-neutral embedding, CLI, Android JNI, Rust FFI |
| **C++17 RAII Facade** | `native/include/localtune/localtune.hpp` (`localtune::Session`, `Model`, `Tokenizer`, `Error`) | Native desktop/server/edge C++17 apps (move-only, zero private includes) |
| **Rust Control Plane & FFI** | `rust/src/lib.rs` (`localtune_edge`, optional `--features native-ffi`) | Memory-safe Windows/macOS/Linux/Android host probe, pre-flight inspection, JSONL v1 validation, admission planning, journal verification, and safe RAII C11 delegation |
| **Android Java SDK** | `android/sdk/src/main/java/dev/localtune/sdk/LocalTune.java` | Offline `arm64-v8a` Android apps (`dev.localtune:localtune-android:0.1.0`) |

## Core ABI guarantees

- ABI version: `LOCALTUNE_ABI_VERSION == 1` (`0.1.0`), **53** exported `lt_*` symbols, **0** legacy symbols.
- Every parameter/output struct starts with `uint32_t struct_size; uint32_t abi_version;` and has a `lt_*_default_*()` initializer.
- Thread-local sanitized errors (`lt_last_error()`, `lt_get_last_error(buf, cap)`) never echo raw private paths or training text.
- `lt_get_capabilities()` reports truthful runtime capabilities (`inspect`, `plan`, `sft_lora`, `dpo_lora`, `kto_lora`, `durable_resume`, `blas`, `autograd_engine`).
- Out-of-tree CMake integration: `find_package(LocalTune REQUIRED)` and link `LocalTune::core` (verified by `tests/consumer/`).

See [C_API.md](C_API.md) for status/exit codes and function groups.
