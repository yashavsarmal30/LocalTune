# SPDX-License-Identifier: Apache-2.0
"""Generate deterministic tiny model directories for LocalTune tests.

Pure Python 3 standard library; no external packages or network access.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import struct
import sys
from typing import Dict, List, Optional, Tuple


KINDS = ("gpt2", "tied-qwen", "bad-index", "missing-shard", "bad-shape", "bad-dtype")
TensorSpec = Tuple[str, List[int], bytes]


def _seed_offset(seed: int, name: str) -> float:
    digest = hashlib.sha256(f"{seed}:{name}".encode("utf-8")).digest()
    raw = int.from_bytes(digest[:4], byteorder="little", signed=False)
    return (raw % 10000) / 1000.0


def _pack_f32_pattern(
    seed: int,
    name: str,
    shape: List[int],
    *,
    mode: str = "weight",
    scale: float = 0.05,
) -> TensorSpec:
    numel = 1
    for dim in shape:
        numel *= dim
    phase = _seed_offset(seed, name)
    if mode == "norm":
        values = [1.0 + 0.01 * math.sin(phase + i * 0.37) for i in range(numel)]
    elif mode == "bias":
        values = [0.01 * math.cos(phase + i * 0.29) for i in range(numel)]
    elif mode == "cos":
        values = [scale * math.cos(phase + i * 0.23) for i in range(numel)]
    else:
        values = [scale * math.sin(phase + i * 0.19) for i in range(numel)]
    payload = struct.pack(f"<{numel}f", *values) if numel > 0 else b""
    return ("F32", shape, payload)


def _write_json(path: Path, obj: object) -> None:
    text = json.dumps(obj, indent=2, ensure_ascii=True) + "\n"
    path.write_bytes(text.encode("utf-8"))


def _write_safetensors(
    path: Path,
    tensors: Dict[str, TensorSpec],
    *,
    metadata: Optional[Dict[str, str]] = None,
) -> None:
    header: Dict[str, object] = {}
    if metadata is not None:
        header["__metadata__"] = metadata
    chunks: List[bytes] = []
    offset = 0
    for name in sorted(tensors.keys()):
        dtype, shape, payload = tensors[name]
        end = offset + len(payload)
        header[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [offset, end],
        }
        chunks.append(payload)
        offset = end
    header_bytes = json.dumps(header, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    with path.open("wb") as handle:
        handle.write(struct.pack("<Q", len(header_bytes)))
        handle.write(header_bytes)
        for chunk in chunks:
            handle.write(chunk)


def _gpt2_vocab() -> Dict[str, int]:
    tokens: List[str] = ["\u0120"]
    tokens.extend(chr(c) for c in range(ord("A"), ord("Z") + 1))
    tokens.extend(chr(c) for c in range(ord("a"), ord("z") + 1))
    tokens.extend(chr(c) for c in range(ord("0"), ord("9") + 1))
    tokens.append("<|endoftext|>")
    if len(tokens) != 64:
        raise RuntimeError(f"Expected 64 GPT-2 fixture tokens, got {len(tokens)}")
    return {tok: idx for idx, tok in enumerate(tokens)}


def _write_gpt2_tokenizer(out_dir: Path) -> None:
    _write_json(out_dir / "vocab.json", _gpt2_vocab())
    (out_dir / "merges.txt").write_bytes(b"#version: 0.2\n")


def _write_qwen_tokenizer(out_dir: Path) -> None:
    tokens = _gpt2_vocab()
    # Keep <|endoftext|> (id 63) in tokenizer.json added_tokens for QwenBPETokenizer.
    del tokens["<|endoftext|>"]
    _write_json(out_dir / "vocab.json", tokens)
    (out_dir / "merges.txt").write_bytes(b"#version: 0.2\n")
    tokenizer_json = {
        "added_tokens": [
            {"id": 63, "content": "<|endoftext|>", "special": True},
        ]
    }
    _write_json(out_dir / "tokenizer.json", tokenizer_json)


def _gpt2_config() -> Dict[str, object]:
    return {
        "model_type": "gpt2",
        "vocab_size": 64,
        "n_embd": 16,
        "n_layer": 1,
        "n_head": 2,
        "n_positions": 32,
        "n_ctx": 32,
        "layer_norm_epsilon": 1e-5,
        "tie_word_embeddings": True,
    }


def _gpt2_tensors(seed: int) -> Dict[str, TensorSpec]:
    # Matches GPT2KeyMapper::generate_gpt2_mapping(1) and internal [in, out] layout
    # expected by AutoModelForCausalLM (transpose_linear=false for GPT-2).
    vocab_size = 64
    n_positions = 32
    n_embd = 16
    return {
        "wte.weight": _pack_f32_pattern(seed, "wte.weight", [vocab_size, n_embd], mode="weight"),
        "wpe.weight": _pack_f32_pattern(seed, "wpe.weight", [n_positions, n_embd], mode="cos"),
        "h.0.ln_1.weight": _pack_f32_pattern(seed, "h.0.ln_1.weight", [n_embd], mode="norm"),
        "h.0.ln_1.bias": _pack_f32_pattern(seed, "h.0.ln_1.bias", [n_embd], mode="bias"),
        "h.0.attn.c_attn.weight": _pack_f32_pattern(
            seed, "h.0.attn.c_attn.weight", [n_embd, 3 * n_embd], mode="weight"
        ),
        "h.0.attn.c_attn.bias": _pack_f32_pattern(
            seed, "h.0.attn.c_attn.bias", [3 * n_embd], mode="bias"
        ),
        "h.0.attn.c_proj.weight": _pack_f32_pattern(
            seed, "h.0.attn.c_proj.weight", [n_embd, n_embd], mode="cos"
        ),
        "h.0.attn.c_proj.bias": _pack_f32_pattern(seed, "h.0.attn.c_proj.bias", [n_embd], mode="bias"),
        "h.0.ln_2.weight": _pack_f32_pattern(seed, "h.0.ln_2.weight", [n_embd], mode="norm"),
        "h.0.ln_2.bias": _pack_f32_pattern(seed, "h.0.ln_2.bias", [n_embd], mode="bias"),
        "h.0.mlp.c_fc.weight": _pack_f32_pattern(
            seed, "h.0.mlp.c_fc.weight", [n_embd, 4 * n_embd], mode="weight"
        ),
        "h.0.mlp.c_fc.bias": _pack_f32_pattern(
            seed, "h.0.mlp.c_fc.bias", [4 * n_embd], mode="bias"
        ),
        "h.0.mlp.c_proj.weight": _pack_f32_pattern(
            seed, "h.0.mlp.c_proj.weight", [4 * n_embd, n_embd], mode="cos"
        ),
        "h.0.mlp.c_proj.bias": _pack_f32_pattern(seed, "h.0.mlp.c_proj.bias", [n_embd], mode="bias"),
        "ln_f.weight": _pack_f32_pattern(seed, "ln_f.weight", [n_embd], mode="norm"),
        "ln_f.bias": _pack_f32_pattern(seed, "ln_f.bias", [n_embd], mode="bias"),
    }


def _qwen_config() -> Dict[str, object]:
    return {
        "model_type": "qwen2",
        "vocab_size": 64,
        "hidden_size": 16,
        "intermediate_size": 32,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "max_position_embeddings": 32,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "hidden_act": "silu",
        "attention_bias": True,
        "tie_word_embeddings": True,
        "eos_token_id": 63,
        "pad_token_id": 63,
    }


def _qwen_tensors(seed: int) -> Dict[str, TensorSpec]:
    # Matches QwenKeyMapper::generate_qwen_mapping(cfg) with HF [out, in] linear weights
    # (AutoModelForCausalLM / QwenModel loads with transpose_linear=true).
    vocab_size = 64
    hidden = 16
    inter = 32
    qout = 16  # num_attention_heads(2) * head_dim(8)
    kvout = 8  # num_key_value_heads(1) * head_dim(8)
    return {
        "model.embed_tokens.weight": _pack_f32_pattern(
            seed, "model.embed_tokens.weight", [vocab_size, hidden], mode="weight"
        ),
        "model.norm.weight": _pack_f32_pattern(seed, "model.norm.weight", [hidden], mode="norm"),
        "model.layers.0.input_layernorm.weight": _pack_f32_pattern(
            seed, "model.layers.0.input_layernorm.weight", [hidden], mode="norm"
        ),
        "model.layers.0.post_attention_layernorm.weight": _pack_f32_pattern(
            seed, "model.layers.0.post_attention_layernorm.weight", [hidden], mode="norm"
        ),
        "model.layers.0.self_attn.q_proj.weight": _pack_f32_pattern(
            seed, "model.layers.0.self_attn.q_proj.weight", [qout, hidden], mode="weight"
        ),
        "model.layers.0.self_attn.q_proj.bias": _pack_f32_pattern(
            seed, "model.layers.0.self_attn.q_proj.bias", [qout], mode="bias"
        ),
        "model.layers.0.self_attn.k_proj.weight": _pack_f32_pattern(
            seed, "model.layers.0.self_attn.k_proj.weight", [kvout, hidden], mode="cos"
        ),
        "model.layers.0.self_attn.k_proj.bias": _pack_f32_pattern(
            seed, "model.layers.0.self_attn.k_proj.bias", [kvout], mode="bias"
        ),
        "model.layers.0.self_attn.v_proj.weight": _pack_f32_pattern(
            seed, "model.layers.0.self_attn.v_proj.weight", [kvout, hidden], mode="weight"
        ),
        "model.layers.0.self_attn.v_proj.bias": _pack_f32_pattern(
            seed, "model.layers.0.self_attn.v_proj.bias", [kvout], mode="bias"
        ),
        "model.layers.0.self_attn.o_proj.weight": _pack_f32_pattern(
            seed, "model.layers.0.self_attn.o_proj.weight", [hidden, qout], mode="cos"
        ),
        "model.layers.0.mlp.gate_proj.weight": _pack_f32_pattern(
            seed, "model.layers.0.mlp.gate_proj.weight", [inter, hidden], mode="weight"
        ),
        "model.layers.0.mlp.up_proj.weight": _pack_f32_pattern(
            seed, "model.layers.0.mlp.up_proj.weight", [inter, hidden], mode="cos"
        ),
        "model.layers.0.mlp.down_proj.weight": _pack_f32_pattern(
            seed, "model.layers.0.mlp.down_proj.weight", [hidden, inter], mode="weight"
        ),
    }


def build_fixture(out_dir: Path, kind: str, seed: int) -> None:
    if out_dir.is_symlink() or (out_dir.exists() and not out_dir.is_dir()):
        raise ValueError("Output path must be a non-symlink directory path")
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {"format": "pt", "generator": "localtune-tiny-fixture"}

    if kind == "gpt2":
        _write_json(out_dir / "config.json", _gpt2_config())
        _write_gpt2_tokenizer(out_dir)
        _write_safetensors(out_dir / "model.safetensors", _gpt2_tensors(seed), metadata=meta)
        return

    if kind == "tied-qwen":
        _write_json(out_dir / "config.json", _qwen_config())
        _write_qwen_tokenizer(out_dir)
        _write_safetensors(out_dir / "model.safetensors", _qwen_tensors(seed), metadata=meta)
        return

    if kind == "bad-index":
        _write_json(out_dir / "config.json", _gpt2_config())
        _write_gpt2_tokenizer(out_dir)
        shard_name = "model-00001-of-00001.safetensors"
        tensors = _gpt2_tensors(seed)
        _write_safetensors(out_dir / shard_name, tensors, metadata=meta)
        weight_map = {name: shard_name for name in sorted(tensors.keys())}
        weight_map["wte.weight"] = "../outside.safetensors"
        _write_json(out_dir / "model.safetensors.index.json", {"weight_map": weight_map})
        return

    if kind == "missing-shard":
        _write_json(out_dir / "config.json", _gpt2_config())
        _write_gpt2_tokenizer(out_dir)
        tensors = _gpt2_tensors(seed)
        first_shard = "model-00001-of-00002.safetensors"
        second_shard = "model-00002-of-00002.safetensors"
        keys = sorted(tensors.keys())
        split = len(keys) // 2
        first_tensors = {k: tensors[k] for k in keys[:split]}
        _write_safetensors(out_dir / first_shard, first_tensors, metadata=meta)
        weight_map = {k: first_shard for k in keys[:split]}
        for k in keys[split:]:
            weight_map[k] = second_shard
        _write_json(out_dir / "model.safetensors.index.json", {"weight_map": weight_map})
        return

    if kind == "bad-shape":
        _write_json(out_dir / "config.json", _gpt2_config())
        _write_gpt2_tokenizer(out_dir)
        header = {
            "__metadata__": meta,
            "wte.weight": {"dtype": "F32", "shape": [4, -2], "data_offsets": [0, 32]},
        }
        header_bytes = json.dumps(header, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
        payload = struct.pack("<8f", *(0.01 * math.sin(seed + i) for i in range(8)))
        with (out_dir / "model.safetensors").open("wb") as handle:
            handle.write(struct.pack("<Q", len(header_bytes)))
            handle.write(header_bytes)
            handle.write(payload)
        return

    if kind == "bad-dtype":
        _write_json(out_dir / "config.json", _gpt2_config())
        _write_gpt2_tokenizer(out_dir)
        header = {
            "__metadata__": meta,
            "wte.weight": {"dtype": "F99", "shape": [4], "data_offsets": [0, 16]},
        }
        header_bytes = json.dumps(header, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
        payload = struct.pack("<4f", *(0.01 * math.cos(seed + i) for i in range(4)))
        with (out_dir / "model.safetensors").open("wb") as handle:
            handle.write(struct.pack("<Q", len(header_bytes)))
            handle.write(header_bytes)
            handle.write(payload)
        return

    raise ValueError(f"Unsupported fixture kind: {kind}")


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Build deterministic tiny LocalTune test fixtures.")
    parser.add_argument("--out", required=True, help="Destination directory for the fixture.")
    parser.add_argument(
        "--kind",
        default="gpt2",
        choices=KINDS,
        help="Fixture variant to create (default: gpt2).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic weight seed (default: 42).")
    args = parser.parse_args(argv)
    build_fixture(Path(args.out), args.kind, args.seed)
    return 0


if __name__ == "__main__":
    sys.exit(main())
