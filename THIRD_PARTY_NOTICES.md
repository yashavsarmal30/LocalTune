# Third-party notices

LocalTune is distributed under the **Apache License, Version 2.0** (`LICENSE` /
`LICENSES/Apache-2.0.txt`). Third-party dependencies retain their own notices
as listed below.

## Bundled third-party dependencies

- **nlohmann/json v3.12.0** (`native/third_party/nlohmann/json.hpp`):
  - License: MIT (`native/third_party/nlohmann/LICENSE.MIT`), compatible with
    distribution under Apache-2.0.
  - Embedded header notices include Evan Nemerson and The Abseil Authors
    (Apache-2.0 attribution for the C++11 fallback code), preserved verbatim.

## Explicitly excluded upstream material

- Prebuilt Android arm64 OpenBLAS archives (`libopenblas*.a`, symlink stub, and
  hardcoded pkg-config path).
- Unverified binary fixtures (`gemma_forward_golden.bin`).
- Unlicensed demo datasets, duplicate font binaries without
  accompanying OFL notices, Gradle wrapper binary JAR, and duplicate
  `examples/checkpoint_resume/` runtime.
- Federated orchestration, cloud/download scripts, and online judge helpers.
