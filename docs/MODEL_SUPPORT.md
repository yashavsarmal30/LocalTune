
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Model Support Matrix

Truthful status of model families implemented in `native/finetune_ops/graph/`
and recognized by `ModelRegistry`, `model_inspector`, `localtune.h`,
`localtune-edge`, and `LocalTune.java`.

| Family | `model_type` | `lm_head_weight_for_loss()` | LoRA Targets (default) | Streamed Attn / Checkpoint / Offload | Real-Weight Status in LocalTune | Synthetic Test Evidence |
| --- | --- | --- | --- | --- | --- | --- |
| **GPT-2** | `gpt2` | `wte_weight_` (tied, `[V, H]`) | `attn_qkv`, `attn_proj` | Supported | **Untested** (weights absent) | `GPT2LoRATwoStepSmoke`, `LoRARoundTrip`, `Phase04Models`, `Phase05_07Training`, `CLIE2E` (SFT/DPO/KTO exact resume), `BenchRunnerSmoke` |
| **Gemma 3 text** | `gemma3_text` | `transpose(lm_head_weight_, 0, 1)` (`[V, H]`) | `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` | Supported | **Untested** (weights absent) | `GemmaTrainer`, `GemmaLoRARoundTrip`, `model_memory_optimizations` |
| **Qwen2 / Qwen3 / Qwen3.5 text** | `qwen2`, `qwen3`, `qwen3_5_text`, `qwen3_5` | `qwen_->output_weight()` (`[V, H]`) | `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` | Supported | **Untested** (`QwenHFParity` skipped exit 77) | `QwenArchitecture`, `Qwen35OpsGradients`, `QwenHead`, `QwenReshapeFiniteDifference`, `Phase04Models` (tied Qwen2), `Phase05_07Training` |
| **Llama / Llama-3** | `llama` | Tied `embed_tokens_` or `transpose(lm_head_weight_, 0, 1)` (`[V, H]`) | `q_proj`, `k_proj`, `v_proj`, `o_proj` | Standard dense (`false` for streamed/checkpoint/offload) | **Untested** (weights absent) | `LlamaArchitecture` (untied Llama-3 RoPE & tied with bias, frozen base invariance, `LlamaKeyMapper`, `ModelRegistry`, 9-arg `apply_rope`), `LlamaSmoke` |

## Key contract notes

- **Weight layout:** HF Gemma, Qwen, and Llama linear weights are `[out, in]`; LocalTune transposes them at load time (`transpose_linear = true`). GPT-2 safetensors are already `[in, out]` (`transpose_linear = false`).
- **Low-precision policy:** `model_family_adapter.cpp` does **not** silently override `preserve_low_precision_key_substrings`.
- **Mistral / other architectures:** Not implemented; `ModelRegistry` and `model_inspector` reject unknown `model_type` values explicitly (`LT_STATUS_UNSUPPORTED`, exit `3`).

See [HISTORICAL_VALIDATION.md](HISTORICAL_VALIDATION.md) for prior reference benchmark measurements (not re-executed in this workspace).
