
<!-- SPDX-License-Identifier: Apache-2.0 -->

# LocalTune Android SDK (`:sdk`)

- **Package / class:** `dev.localtune.sdk.LocalTune` (`AutoCloseable`)
- **Maven coordinates (local):** `dev.localtune:localtune-android:0.1.0`
- **Native library:** `localtune_jni` (links root `LocalTune::core`, `-DUSE_BLAS=OFF`, `-DBUILD_TESTS=OFF`, `-fvisibility=hidden`, `-Wl,--exclude-libs,ALL`, `-Wl,-z,max-page-size=16384`, zero prebuilt OpenBLAS, no `-O3 -DNDEBUG`).
- **Target:** `arm64-v8a`, `compileSdk = 35`, `minSdk = 29`, `ndkVersion = "26.1.10909125"`, `cmake = "3.22.1"`.
- **Model families:** `UNKNOWN(0)`, `GPT2(1)`, `GEMMA(2)`, `QWEN(3)`, `LLAMA(4)`.

## Security & JNI contract

- Zero raw native pointers exposed to Java; mutex-guarded `std::unordered_map<jlong, std::shared_ptr<SessionHandle>>` opaque handle registry.
- No cached `JNIEnv*` or local references; RAII `StringUtfCharsGuard` checks `nullptr`, length bounds, embedded `\0`, and Modified UTF-8 `0xC0 0x80`.
- Tokenizer `encode`/`decode` use standard UTF-8 `byte[]`.
- Every `JNIEXPORT` wraps C++ exceptions (`std::invalid_argument`, `std::bad_alloc`, `std::exception`, `...`), checks `ExceptionCheck()`, releases local refs via `DeleteLocalRef`, and redacts private paths.
- Manifest (`android/sdk/src/main/AndroidManifest.xml`) declares zero permissions and zero exported components.

## Current status

Statically verified (`javac --release 17 -Xlint:all -Werror` exit `0`, `g++ -std=c++17 -Wall -Wextra -Werror -fsyntax-only` exit `0`, `34/34` JNI symbols matched). Gradle AAR build, R8 check, and physical-device `LocalTuneDeviceSmokeTest` are **BLOCKED** pending Android SDK 35, NDK, CMake `3.22.1`, ADB, and an arm64 device.
