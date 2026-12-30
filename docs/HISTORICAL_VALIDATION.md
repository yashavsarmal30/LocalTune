
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Historical Reference Benchmarks

> **Honesty notice:** Every table below records **prior reference benchmark
> runs** reproduced verbatim for historical context only. These hardware and
> real-weight runs were **not** re-executed in this offline workspace and do not
> constitute current LocalTune verification evidence.

Current model support status lives in [`docs/MODEL_SUPPORT.md`](MODEL_SUPPORT.md)
and current offline host benchmarking instructions live in
[`benchmarks/README.md`](../benchmarks/README.md).

## 1. Q8_0 Quantization Reference (`GPT-2 small 124M`)

Configuration: AMD Ryzen 9 8945HX, x86-64, single-threaded, WikiText-2, LoRA
`r=4`, `alpha=8`, `seq_len=128`, `batch=1`, `seed=1234`. Note that subsequent
QKV-gradient and FP16 subnormal fixes were **not** rerun on these historical
numbers.

| Metric | FP32 Baseline | Q8_0 Quantized | Ratio / Delta |
| --- | ---: | ---: | ---: |
| Base inference PPL (`16,384` tokens, `seq_len=512`, 48 layers) | `48.7261` | `48.6568` | `-0.0693 (-0.14%)` |
| 200-step LoRA PPL (`25,600` tokens) | `44.24` | `44.31` | `+0.07 (+0.16%)` |
| Whole checkpoint file size | `522.7 MiB` (`548,105,171 B`) | `236.8 MiB` (`248,270,500 B`) | `2.21x` smaller |
| 48 linear layer weights | `324.0 MiB` (`339,738,624 B`) | `86.06 MiB` (`90,243,072 B`) | `3.76x` smaller |
| Training step time (3 alternating 8-step runs) | `25,953–26,283 ms` | `16,072–16,159 ms` | `1.61–1.63x` faster |

## 2. macOS Regression Reference (`2026-11-14`, Apple M2 / 16 GiB)

Configuration: macOS 26.5.1, arm64, Apple Accelerate `USE_BLAS=ON`.

- Fixed disconnected GPT-2 fused QKV `memcpy` gradient path using autograd-aware slices.
- Core Release CTest: `28/28` passed (including `16` HuggingFace tokenizer reference cases).
- Android arm64 cross-compiled (`NDK 26.1.10909125`, API 29, BLAS off); phone execution was pending at that time.

## 3. Architecture & Optimization Matrix Reference (`2026-11-17` / `2026-11-18`)

Configuration: Apple M2 / 16 GiB.

- **CTest:** `34` entries passed with BLAS on and off.
- **HF numerical references:** `12` tiny dense/hybrid fixtures × `8` memory/attention profiles = `96` comparisons passed.
- **Official Qwen3.5 full-weight 8-profile matrix:** serialized run completed in `131.30 s`, sampled peak RSS `3867.47 MiB`, max logit error `6.38962e-5`, max adapter gradient error `4.84467e-4`, one-SGD-update error `4.84288e-7`.
- **Gemma 3 3-update real-weight checks:**

| Model / Profile | Logged Losses | Adapter Tensors Changed | Sampled Peak RSS (MiB) |
| --- | --- | ---: | ---: |
| Gemma 3 270M ordinary | `6.75599, 9.061, 5.603` | `252/252` | `3235.16` |
| Gemma 3 270M combined | `6.75599, 9.061, 5.603` | `252/252` | `3269.00` |
| Gemma 3 1B-PT ordinary | `6.27291, 7.817, 5.218` | `364/364` | `4412.69` |
| Gemma 3 1B-PT combined | `6.27292, 7.817, 5.218` | `364/364` | `4531.27` |

## 4. Combined-Optimization Long-Run Reference (`2026-11-18`, Apple M2 / 16 GiB)

Configuration: streamed attention + activation checkpointing + FP32
frozen-weight offload; `seq=32`, `rank=4`, `alpha=8`, `lr=2e-4`, 4 threads.

| Model | Updates | Sampled Peak RSS (MiB) | Median Step (s) | Median RSS Growth (MiB) | Late/Early Step Ratio |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen3.5-0.8B | `300 + 30` | `2787.34` | `3.808` | `-735.93` | `1.147` |
| Qwen3-0.6B | `300 + 30` | `2715.13` | `2.165` | `-9.45` | `0.995` |
| Qwen2.5-0.5B | `300 + 30` | `2250.14` | `1.391` | `-5.57` | `1.007` |
| Gemma 3 270M (indexed reader) | `300` | `3229.19` | `4.396` | `+0.60` | `1.005` |
| Gemma 3 1B-PT (indexed reader) | `300` | `5780.56` | `7.559` | `-401.26` | `1.135` |

- Indexed `WikiText2Dataset` reader comparison (Gemma 270M, 3 updates, `max_abs=0` identical adapters): training interval dropped from `63.324 s` to `14.068 s` (whole-process `177.365 s` → `129.133 s`).

## 5. Physical Android Snapshot Reference (`2026-11-18`, vivo V2505A / SM8850)

Configuration: arm64-v8a, Android 16 / API 36, `~15 GiB` RAM, Qwen3.5-0.8B,
`seq=8`, `rank=2`, `alpha=4`, `lr=2e-4`, CPU only, BLAS off.

| Case | Updates | Process Duration (s) | Sampled Peak RSS (MiB) | Battery Temp (C) |
| --- | ---: | ---: | ---: | ---: |
| Native BF16 base, ordinary | `3` | `21.653` | `1812.82` | `29.6` |
| FP32 base, ordinary | `3` | `21.657` | `3305.43` | `31.1` |
| FP32 base, combined (streamed + checkpoint + offload) | `3` | `27.926` | `2962.58` | `30.2–30.3` |
| Adapter resumed with FP32 combined | `3` | `27.897` | `2970.84` | `30.7` |

- Strict `2e-5` per-coordinate adapter diagnostic **did not pass** on FP32 ordinary vs FP32 combined (`max_abs=1.3547507e-4`, `9` of `1,352,832` coordinates exceeding `2e-5`), preserved honestly rather than relaxed.
