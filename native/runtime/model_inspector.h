// SPDX-License-Identifier: Apache-2.0
// Read-only pretrained model directory validator and metadata inspector.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace localtune::runtime {

enum class InspectStatus : int {
    Ok = 0,
    InvalidArg = 1,
    Unsupported = 3,
    DataError = 5,
    IoError = 6,
};

struct ModelInspection {
    bool ok = false;
    int status_code = 0;  // InspectStatus value
    std::string error;    // Sanitized actionable error (never echoes private paths)
    std::string model_type;
    std::string family = "unknown";  // "gpt2", "gemma", "qwen", "unknown"
    bool tie_word_embeddings = false;
    bool has_tokenizer_json = false;
    bool has_vocab_merges = false;
    bool has_sharded_index = false;
    bool has_single_safetensors = false;
    int64_t hidden_size = 0;
    int64_t num_hidden_layers = 0;
    int64_t num_attention_heads = 0;
    int64_t num_key_value_heads = 0;
    int64_t vocab_size = 0;
    int64_t max_position_embeddings = 0;
    int64_t shard_count = 0;
    int64_t tensor_count = 0;
    uint64_t total_tensor_bytes = 0;
    // Floating-point tensors (F32/F16/BF16) counted at 4 bytes/elem; integer/bool at stored size.
    uint64_t estimated_fp32_bytes = 0;
    std::vector<std::string> dtypes;  // Sorted unique safetensors dtype codes
    std::vector<std::string> default_lora_targets;
    std::vector<std::string> warnings;
    bool causal_lm_lora = false;
    bool streamed_attention = false;
    bool activation_checkpointing = false;
    bool frozen_parameter_offload = false;
    bool standard_peft_adapter_io = false;
};

// Inspect and validate config.json, tokenizer assets, and safetensors header(s)
// without reading payload bytes or allocating tensor weight buffers.
// Never throws; reports failures via ok=false, status_code, and sanitized error.
ModelInspection inspect_model_dir(const std::string& model_dir);

}  // namespace localtune::runtime
