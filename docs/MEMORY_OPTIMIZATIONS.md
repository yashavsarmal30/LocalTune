
<!-- LocalTune modification (2026-12-30): Rebranded and generalized memory optimizations documentation for edge devices and local PCs/Macs/Linux/Android hosts. -->

# Memory Optimizations (Edge Devices & Local Hosts)

Memory pressure matters on **every local target** — from 4–8 GiB Android
phones and ARM64 mini-PCs to 16 GiB laptops running full-precision FP32 models
alongside desktop apps. LocalTune layers five composable controls:

1. **Streaming memory-efficient attention** (`core/memory_efficient_attention.{h,cpp}`): avoids materializing full `O(S^2)` attention score buffers during backward (enabled on GPT-2, Gemma, Qwen).
2. **Streaming LM-head cross-entropy / DPO / KTO loss** (`core/lm_loss.cpp`, `core/dpo_loss.cpp`): computes exact loss and gradients directly from `forward_hidden()` (`[B, S, H]`) and `lm_head_weight_for_loss()` (`[V, H]`) without allocating `[B, S, V]` logits.
3. **Activation checkpointing** (`core/autograd_engine.cpp` dependency capture): recomputes forward activations during backward to trade compute for lower peak RSS.
4. **Frozen-parameter disk offload** (`memory/parameter_sharder.cpp`): persists frozen base weights outside resident RAM and rebinds on demand.
5. **Cached preference reference log-probs** (`optim/preference_scoring.{h,cpp}`): computes reference log-probs under `GradModeGuard(false)` once so policy training does not hold two resident model graphs simultaneously.

Additionally, LocalTune enforces **`requires_grad()` writeback gating** in
`autograd_engine.cpp` so frozen base weights never allocate `.grad()` buffers
during backward.

Use `localtune-edge plan` or `localtune_memory_matrix` (`benchmarks/`) to sweep
estimated peak bytes across model tiers (`tiny`, `125M`, `350M`, `1B`, `3B`),
objectives, sequence lengths, LoRA ranks, and host RAM budgets (`2`–`8` GiB)
before loading weights.
