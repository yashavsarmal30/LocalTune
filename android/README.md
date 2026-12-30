# LocalTune Android

Offline-first Android SDK (`:sdk`), Compose app (`:app`), and minimal AAR/SDK
consumer (`:sample`) built on the single root LocalTune C++17 runtime
(`../CMakeLists.txt`, target `LocalTune::core`) via the pure C11 ABI
(`<localtune/localtune.h>`).

## Modules

| Module | Namespace / Application ID | Role |
| --- | --- | --- |
| `:sdk` | `dev.localtune.sdk` | Android Library (AAR) wrapping `localtune_jni` and `LocalTune.java` |
| `:app` | `dev.localtune.app` | Offline-first Jetpack Compose frontend |
| `:sample` | `dev.localtune.sample` | Minimal offline consumer exercising `:sdk` lifecycle and capabilities |

## Pinned toolchain

- **Gradle**: `8.7` (`gradle/wrapper/gradle-wrapper.properties`, `validateDistributionUrl=true`)
- **Android Gradle Plugin**: `8.5.2`
- **Kotlin**: `1.9.24`
- **JDK**: `17`
- **compileSdk / targetSdk**: `35`
- **minSdk**: `29`
- **NDK**: `26.1.10909125`
- **CMake**: `3.22.1`
- **ABI**: `arm64-v8a` only, `ANDROID_STL=c++_shared`, `USE_BLAS=OFF`

## No prebuilt binaries committed

This repository intentionally excludes prebuilt `.jar`, `.aar`, `.so`, `.a`
archives, OpenBLAS binaries, model weights, and datasets:

- `gradle/wrapper/gradle-wrapper.jar` is **not** committed. Before invoking
  `./gradlew`, provision the verified Gradle 8.7 wrapper locally using a
  system Gradle 8.7 installation:

  ```sh
  cd android
  gradle wrapper --gradle-version 8.7 --distribution-type bin --validate-url
  ```

  Alternatively, install Gradle 8.7 directly and run `gradle` in place of
  `./gradlew`, or pass `--offline` once dependencies are cached in
  `GRADLE_USER_HOME`.
- Verify any downloaded `gradle-wrapper.jar` checksum against the official
  Gradle release metadata before use. Do not commit the generated `.jar` if
  repository hygiene checks forbid binary artifacts.

## Building (requires Android SDK, NDK, and cached Gradle deps)

```sh
cd android
./gradlew :sdk:assembleRelease
./gradlew :sdk:publishReleasePublicationToLocalReleaseRepository
./gradlew :sample:assembleDebug
./gradlew :app:assembleDebug
```

Optional offline verification after warming Gradle's cache:

```sh
./gradlew --offline :sdk:lintDebug :sample:lintDebug :sample:assembleDebug
```

On-device instrumentation smoke test (arm64-v8a device or emulator required):

```sh
./gradlew :sdk:connectedDebugAndroidTest
```

## Security and privacy defaults

- Zero network permissions (`INTERNET` omitted) in `:sdk` and `:sample`.
- `android:allowBackup="false"` in `:sample`.
- `:sdk` declares an empty `<manifest />` with zero permissions and zero
  exported components.
- `localtune_jni` links `LocalTune::core` statically with `-fvisibility=hidden`,
  `-Wl,--exclude-libs,ALL`, and `-Wl,-z,max-page-size=16384` (on Android) so
  only `JNIEXPORT` entrypoints are exported.
- All JNI session handles are managed by a native mutex-protected opaque handle
  registry; Java never holds raw native pointers.
- No C++ exceptions cross JNI boundaries, and error messages are sanitized to
  avoid disclosing private filesystem paths.
- Hardware support and 4 KB / 16 KB page-size compatibility require separate
  physical-device validation before release claims.

## Licensing

LocalTune Android sources and resources are licensed under the Apache License,
Version 2.0 (`../LICENSE` / `../LICENSES/Apache-2.0.txt`). See
`../THIRD_PARTY_NOTICES.md` for third-party dependency notices.
