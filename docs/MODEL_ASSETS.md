
<!-- LocalTune modification (2026-12-30): Consolidated and rebranded local model asset provisioning guide. Removed download/HF fetch instructions; enforces strictly local asset provisioning. -->

# Local Model Assets & Validation Contract

LocalTune **never downloads models or datasets** and never bundles model
weights inside Git, release tarballs, or Android AAR/APK artifacts.

## Expected local model directory layout

- `config.json` (<= 1 MiB, UTF-8, required string `model_type`).
- Tokenizer files: `tokenizer.json` and/or `vocab.json` + `merges.txt`. (`tokenizer.model` SentencePiece assets are explicitly rejected by `TokenizerFactory`.)
- Weights: either `model.safetensors` or `model.safetensors.index.json` + referenced regular shard files in the same directory.

## Pre-allocation safety checks (both C++ `model_inspector` and Rust `localtune-edge inspect`)

Before allocating weight tensors, LocalTune verifies:

1. Directory and metadata files are non-symlink regular files within bounded sizes (`config.json` <= 1 MiB, index <= 16 MiB, safetensors header <= 64 MiB).
2. Shard names in `model.safetensors.index.json` contain no `/`, `\`, `..`, `:`, or `\0` (prevents path traversal).
3. Tensor dtypes are recognized (`F64`, `F32`, `F16`, `BF16`, `I64`, `I32`, `I16`, `I8`, `U64`, `U32`, `U16`, `U8`, `F8_E4M3`, `F8_E5M2`, `BOOL`).
4. Dimensions are non-negative and `checked_mul` does not overflow.
5. `data_offsets` satisfy `start <= end <= payload_len` and `end - start == numel * elem_bytes`.
6. Raw filesystem paths are never echoed in sanitized error payloads.

## Local asset environment variables (offline tools)

Use `LOCALTUNE_MODEL_ROOT` and `LOCALTUNE_DATA_ROOT` with
[tools/offline/asset_paths.py](../tools/offline/asset_paths.py).

## Synthetic test fixtures

Generate deterministic offline fixtures anytime with Python 3 stdlib:

```sh
python3 -B tools/make_tiny_fixture.py --out .private/gpt2 --kind gpt2 --seed 42
python3 -B tools/make_tiny_fixture.py --out .private/qwen --kind tied-qwen --seed 42
```

Negative fixture kinds: `bad-index`, `missing-shard`, `bad-shape`, `bad-dtype`.
