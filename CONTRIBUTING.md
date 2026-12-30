# Contributing to LocalTune

Thank you for contributing to LocalTune.

## Local checks before submitting a change

1. Build and test Debug and Release with assertions active:
   ```sh
   cmake -S . -B build/release -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTS=ON -DUSE_BLAS=OFF -DLOCALTUNE_ENABLE_TEST_ASSERTS=ON
   cmake --build build/release --parallel 2
   ctest --test-dir build/release --no-tests=error --output-on-failure
   ```
2. Install and verify the out-of-tree C11 and C++17 consumers:
   ```sh
   cmake --install build/release --prefix "$PWD/out/install"
   cmake -S tests/consumer -B build/consumer -G Ninja -DCMAKE_PREFIX_PATH="$PWD/out/install"
   cmake --build build/consumer --parallel 2
   ctest --test-dir build/consumer --no-tests=error --output-on-failure
   ```
3. Run tooling tests and source-tree hygiene checks:
   ```sh
   python3 -B -m unittest discover -s tests/tooling -v
   python3 -B tools/check_tree.py --root .
   ```

## Licensing

- All LocalTune contributions are licensed under the Apache License, Version 2.0
  (`LICENSE` / `LICENSES/Apache-2.0.txt`).
- Modified files should carry a prominent change notice header.
- Never commit model weights, private datasets, signing keys, or unaudited binaries.
