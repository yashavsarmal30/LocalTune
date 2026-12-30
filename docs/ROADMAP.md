<!-- SPDX-License-Identifier: Apache-2.0 -->
# LocalTune product status

LocalTune has two desktop interfaces in development for Windows, macOS
and Linux. The Rust `localtune-edge` command runs in a terminal. The desktop
workbench uses Tauri v2 and the same Rust library. Current source builds and
synthetic Windows checks do not establish installer availability.

| Interface | Current scope |
| --- | --- |
| Rust CLI | Local inspection, validation, resource planning, GPT-2 SFT, journal operations and benchmarking. Query `capabilities --json` for the selected build. |
| Desktop workbench | New run, Runs, Adapters, Benchmarks and Privacy views with a native host. Native installer validation remains open. |
| CMake and Android | C++ remains the default CMake provider and the Android engine. |

See [Getting started](GETTING_STARTED.md), [platform coverage](PLATFORM_GUIDE.md),
[model support](MODEL_SUPPORT.md) and [Rust CLI usage](../rust/README.md).
