
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Platform Guide (Windows, macOS, Linux, Android)

<!-- LocalTune modification (2026-12-30): Add desktop-only Rust migration boundary and per-target validation requirement. -->

<!-- LocalTune modification: Separate Windows Rust evidence from default CMake routing. -->
The table records historical host checks. The Rust CLI includes a GPT-2
SFT path with synthetic Windows coverage. The CMake default remains C++.
The Tauri v2 workbench builds separately. Native installer validation is
pending for each OS and architecture. Android uses C++ without Cargo.

LocalTune targets **generic edge devices and local developer machines** rather
than only smartphones. Every host shares the same `localtune.plan.v1`,
`localtune.journal.v1`, strict JSONL v1, and C11 `lt_*` contracts.

| Platform | C++ Core & CLI | Rust `localtune-edge` | Memory Telemetry | Atomic Replace | Build Status in This Workspace |
| --- | --- | --- | --- | --- | --- |
| **Windows x86_64** | MinGW GCC / MSVC | `x86_64-pc-windows-msvc` / `gnu` | `GlobalMemoryStatusEx` + `GetProcessMemoryInfo` | `FlushFileBuffers` + `MoveFileExW` | **Verified** (MinGW GCC 16 Debug/Release `56/56`, consumers `2/2`, Rust `localtune-edge` MSVC) |
| **Linux x86_64 / arm64** | GCC / Clang | `unknown-linux-gnu` | `sysconf(_SC_AVPHYS_PAGES)` / `/proc/meminfo` | `fsync` + `rename` | CI lane authored (`.github/workflows/ci.yml`); WSL lacks CMake/Ninja/Clang |
| **macOS Apple Silicon / Intel** | AppleClang + optional Accelerate (`USE_BLAS=ON`) | `apple-darwin` | `mach` `host_statistics64` (`free + inactive`) | `fsync` + `rename` | Source implemented; untested on macOS hardware here |
| **Android arm64-v8a** | NDK `26.1.10909125` + `localtune_jni` | Optional cross-target | `/proc/meminfo` + Android thermal/battery APIs | `fsync` + `rename` | Source statically verified; Gradle/APK/device **BLOCKED** (SDK/device absent) |

## Windows notes

- Always open streaming datasets and checkpoint blobs in **binary mode** (`std::ios::binary`) to avoid CRLF `tellg`/`seekg` drift.
- Close `SafeTensorsReader` scopes before renaming/replacing weight files (NTFS locks open file handles).
- Match MSVC or GNU toolchains across Rust and C++ for `native-ffi`. Default Rust GPT-2 training does not require linking the C++ provider.

## macOS stability notes

- Optional Accelerate BLAS uses `-DUSE_BLAS=ON` (`ACCELERATE_NEW_LAPACK` aware). Pure portable C++ (`-DUSE_BLAS=OFF`) remains the default for deterministic cross-platform parity.
- Keep worker parallelism bounded (`--parallel 2` for builds on 16 GiB hosts) and prefer streaming attention + streaming LM-head loss to reduce unified-memory pressure.
- `query_available_memory_bytes()` uses `mach` `host_statistics64` (`free + inactive` pages) because macOS does not implement `_SC_AVPHYS_PAGES`.

## Linux notes

- Enable `-DLOCALTUNE_ENABLE_SANITIZERS=ON` on Linux GCC/Clang to exercise ASan/UBSan via `cmake/LocalTuneSanitizers.cmake`.
- On ARM64 Linux SBCs (mini-PCs, boards, edge gateways), pass explicit `--available-memory-bytes` or let `localtune-edge probe` classify the host (`desktop_workstation`, `laptop_or_mini_pc`, `edge_pc_constrained`).

## Android arm64 notes

- Keep JNI calls strictly off the main thread, use `localtune_jni` with `-Wl,-z,max-page-size=16384`, no OpenBLAS prebuilts, and no `INTERNET` / backup / cleartext permissions.
- See [ANDROID_SDK.md](ANDROID_SDK.md) and [ANDROID_APP.md](ANDROID_APP.md).
