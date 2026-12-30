
<!-- LocalTune modification (2026-12-30): Rebranded and converted Mermaid architecture diagrams. Updated for LocalTune edge hosts (Windows, macOS, Linux, Android) and Rust control plane; legacy PNGs intentionally omitted. -->

# LocalTune Architecture Diagrams

## 1. Unified system architecture

```mermaid
flowchart LR
    consumers["C++ / Rust localtune-edge / Android SDK & JNI"] --> abi["Stable C11 ABI (localtune.h, lt_* / lt_job_*)"]
    assets["Local assets (config, SafeTensors, tokenizer, JSONL v1)"] --> inspect["Bounded pre-flight inspector & budget planner"]
    abi --> inspect
    inspect --> models["ModelRegistry & AutoModelForCausalLM"]
    models --> gpt["GPT2Model"]
    models --> gemma["GemmaModel (Gemma 3)"]
    models --> qwen["QwenModel (Qwen2 / Qwen3 / Qwen3.5 text)"]
    models --> llama["LlamaModel (Llama + Llama-3 RoPE)"]
    gpt --> core["Shared C++17 core (Tensor, Autograd, LoRA, SFT/DPO/KTO, Adam)"]
    gemma --> core
    qwen --> core
    llama --> core
    core --> hosts["Local & edge hosts (Windows / macOS / Linux / Android arm64)"]
    core --> journal["Crash-safe CheckpointJournal (SHA-256, atomic CURRENT, rollback)"]
```

## 2. Execution contracts

```mermaid
flowchart TB
    entry["Surfaces: C++ CLI / Rust localtune-edge / Android JNI"] --> registry["Discovery & capabilities (ModelRegistry, lt_get_capabilities)"]
    registry --> model_graph["Model graphs (GPT-2 / Gemma / Qwen / Llama)"]
    model_graph --> load["Strict bounded loading (shape, dtype, offset, path checks)"]
    model_graph --> lora["LoRA adapters (named trainable tensors, frozen base)"]
    model_graph --> mem["Memory controls (streaming attention, checkpointing, offload)"]
    load --> core["Shared compute core (Tensor, Autograd, Loss, Adam)"]
    lora --> core
    mem --> core
    core --> policy["Numerical & safety gates (finite check, grad clip, exact resume)"]
    policy --> out["Sanitized outputs (journal generations, JSON reports, benchmarks)"]
```

## 3. Qwen3.5 hybrid text block overview

```mermaid
flowchart TB
    tokens["Input token IDs"] --> embed["Embedding"]
    embed --> layerin["Decoder layer input"]
    layerin --> norm1["Zero-centered RMSNorm"]
    norm1 --> kind["layer_types dispatch"]
    kind -->|"linear"| linear["Linear attention (Gated DeltaNet: causal conv, Q/K norm, recurrent state, gated RMSNorm)"]
    kind -->|"full"| full["Gated full attention (GQA, Q/K norm, partial RoPE, causal attention, output gate)"]
    linear --> add1["Residual add"]
    full --> add1
    layerin -. "residual" .-> add1
    add1 --> norm2["Zero-centered RMSNorm"]
    norm2 --> mlp["SwiGLU MLP (gate_proj, up_proj, down_proj)"]
    mlp --> add2["Residual add"]
    add1 -. "residual" .-> add2
    add2 --> finalnorm["Final RMSNorm -> LM head"]
    finalnorm --> train["Streaming Causal LM / DPO / KTO -> Backward -> Adam (frozen base)"]
```

## 4. DPO & KTO preference alignment flow

```mermaid
flowchart LR
    dataset["Strict JSONL v1 preference dataset"] --> batch["PreferenceBatch / KTOBatch builder (tokenize, pad, response mask)"]
    batch --> chosen["Chosen / matched branch"]
    batch --> rejected["Rejected / KL-mismatched branch"]
    chosen --> pol["Trainable policy LoRA model"]
    rejected --> pol
    pol --> mode{"Loss compute path"}
    mode -->|"desktop parity"| dense["Dense logits (B x S x V)"]
    mode -->|"memory-first edge"| stream["Streaming hidden + LM head (no full logits)"]
    dense --> logps["Policy response logprobs"]
    stream --> logps
    chosen --> refsrc{"Reference source"}
    rejected --> refsrc
    refsrc -->|"workstation / live"| refm["Frozen base reference (GradModeGuard false)"]
    refsrc -->|"constrained edge"| refc["Cached reference logprobs"]
    refm --> rlogps["Reference response logprobs"]
    refc --> rlogps
    logps --> obj["DPO / KTO objective (detached KL baseline for KTO)"]
    rlogps --> obj
    obj --> bwd["Backward (policy LoRA only; base requires_grad=false)"]
    bwd --> adam["Clip grad norm + Adam step + CheckpointJournal commit"]
```
