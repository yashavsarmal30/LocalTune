// SPDX-License-Identifier: Apache-2.0
// Read-only pretrained model directory validator and metadata inspector.

#include "model_inspector.h"

#include "../finetune_ops/graph/model_registry.h"
#include "../third_party/nlohmann/json.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <set>
#include <string>
#include <string_view>
#include <system_error>
#include <unordered_map>
#include <utility>
#include <vector>

namespace localtune::runtime {

namespace {

namespace fs = std::filesystem;
using json = nlohmann::json;

constexpr uint64_t kMaxConfigBytes = 1ULL * 1024ULL * 1024ULL;       // 1 MiB
constexpr uint64_t kMaxIndexBytes = 16ULL * 1024ULL * 1024ULL;       // 16 MiB
constexpr uint64_t kMaxHeaderBytes = 64ULL * 1024ULL * 1024ULL;      // 64 MiB

ModelInspection fail(ModelInspection result, InspectStatus status, std::string message) {
    result.ok = false;
    result.status_code = static_cast<int>(status);
    result.error = std::move(message);
    return result;
}

std::string lowercase_ascii(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return value;
}

bool json_to_nonneg_u64(const json& value, uint64_t& out) {
    if (!value.is_number_integer()) {
        return false;
    }
    if (value.is_number_unsigned()) {
        out = value.get<uint64_t>();
        return true;
    }
    const int64_t signed_val = value.get<int64_t>();
    if (signed_val < 0) {
        return false;
    }
    out = static_cast<uint64_t>(signed_val);
    return true;
}

bool json_to_bounded_int64(const json& value, int64_t min_val, int64_t max_val, int64_t& out) {
    uint64_t uval = 0;
    if (!json_to_nonneg_u64(value, uval)) {
        if (!value.is_number_integer()) {
            return false;
        }
        const int64_t sval = value.get<int64_t>();
        if (sval < min_val || sval > max_val) {
            return false;
        }
        out = sval;
        return true;
    }
    if (uval > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
        return false;
    }
    const int64_t sval = static_cast<int64_t>(uval);
    if (sval < min_val || sval > max_val) {
        return false;
    }
    out = sval;
    return true;
}

bool check_optional_int_field(const json& obj,
                              const char* key,
                              int64_t min_val,
                              int64_t max_val,
                              int64_t& out,
                              std::string& error) {
    auto it = obj.find(key);
    if (it == obj.end()) {
        return true;
    }
    if (!json_to_bounded_int64(*it, min_val, max_val, out)) {
        error = std::string("config.json field '") + key + "' must be an integer within valid bounds";
        return false;
    }
    return true;
}

bool check_required_pos_int32(const json& obj,
                              const char* key,
                              int64_t& out,
                              std::string& error) {
    auto it = obj.find(key);
    if (it == obj.end()) {
        error = std::string("config.json is missing required field '") + key + "'";
        return false;
    }
    if (!json_to_bounded_int64(*it, 1, std::numeric_limits<int32_t>::max(), out)) {
        error = std::string("config.json field '") + key + "' must be a positive 32-bit integer";
        return false;
    }
    return true;
}

bool read_bounded_regular_file(const fs::path& path,
                               const char* label,
                               uint64_t max_bytes,
                               std::string& out,
                               InspectStatus& status,
                               std::string& error) {
    std::error_code ec;
    const fs::file_status st = fs::symlink_status(path, ec);
    if (ec) {
        status = (ec == std::errc::no_such_file_or_directory) ? InspectStatus::DataError
                                                              : InspectStatus::IoError;
        error = std::string("Unable to stat ") + label;
        return false;
    }
    if (st.type() == fs::file_type::not_found) {
        status = InspectStatus::DataError;
        error = std::string("Missing required ") + label;
        return false;
    }
    if (st.type() == fs::file_type::symlink) {
        status = InspectStatus::DataError;
        error = std::string(label) + " must not be a symbolic link";
        return false;
    }
    if (st.type() != fs::file_type::regular) {
        status = InspectStatus::DataError;
        error = std::string(label) + " must be a regular file";
        return false;
    }

    const uint64_t size = fs::file_size(path, ec);
    if (ec) {
        status = InspectStatus::IoError;
        error = std::string("Unable to determine size of ") + label;
        return false;
    }
    if (size == 0) {
        status = InspectStatus::DataError;
        error = std::string(label) + " is empty";
        return false;
    }
    if (size > max_bytes) {
        status = InspectStatus::DataError;
        error = std::string(label) + " exceeds maximum allowed size";
        return false;
    }

    std::ifstream input(path, std::ios::binary);
    if (!input.is_open()) {
        status = InspectStatus::IoError;
        error = std::string("Cannot open ") + label;
        return false;
    }

    out.assign(static_cast<size_t>(size), '\0');
    input.read(out.data(), static_cast<std::streamsize>(size));
    if (input.fail() || static_cast<uint64_t>(input.gcount()) != size) {
        input.close();
        status = InspectStatus::IoError;
        error = std::string("Failed to read ") + label;
        return false;
    }
    char extra = '\0';
    input.read(&extra, 1);
    const bool grew = input.gcount() > 0;
    input.close();
    if (grew) {
        status = InspectStatus::DataError;
        error = std::string(label) + " changed size during inspection";
        return false;
    }
    return true;
}

bool check_optional_regular_file(const fs::path& path,
                                 const char* label,
                                 bool& exists,
                                 InspectStatus& status,
                                 std::string& error) {
    exists = false;
    std::error_code ec;
    const fs::file_status st = fs::symlink_status(path, ec);
    if (ec) {
        if (ec == std::errc::no_such_file_or_directory) {
            return true;
        }
        status = InspectStatus::IoError;
        error = std::string("Unable to stat ") + label;
        return false;
    }
    if (st.type() == fs::file_type::not_found) {
        return true;
    }
    if (st.type() == fs::file_type::symlink) {
        status = InspectStatus::DataError;
        error = std::string(label) + " must not be a symbolic link";
        return false;
    }
    if (st.type() != fs::file_type::regular) {
        status = InspectStatus::DataError;
        error = std::string(label) + " must be a regular file";
        return false;
    }
    exists = true;
    return true;
}

bool is_safe_shard_filename(std::string_view name) {
    if (name.empty() || name == "." || name == "..") {
        return false;
    }
    for (char ch : name) {
        if (ch == '\0' || ch == '/' || ch == '\\' || ch == ':') {
            return false;
        }
    }
    if (name.find("..") != std::string_view::npos) {
        return false;
    }
    constexpr std::string_view kSuffix = ".safetensors";
    if (name.size() <= kSuffix.size()) {
        return false;
    }
    if (name.substr(name.size() - kSuffix.size()) != kSuffix) {
        return false;
    }
    const fs::path p{std::string(name)};
    if (p.is_absolute() || p.has_parent_path() || p.filename() != p) {
        return false;
    }
    return true;
}

bool dtype_info(std::string_view dtype, uint64_t& elem_bytes, bool& is_float) {
    if (dtype == "F32") {
        elem_bytes = 4;
        is_float = true;
        return true;
    }
    if (dtype == "F16" || dtype == "BF16") {
        elem_bytes = 2;
        is_float = true;
        return true;
    }
    if (dtype == "I64") {
        elem_bytes = 8;
        is_float = false;
        return true;
    }
    if (dtype == "I32") {
        elem_bytes = 4;
        is_float = false;
        return true;
    }
    if (dtype == "I16") {
        elem_bytes = 2;
        is_float = false;
        return true;
    }
    if (dtype == "I8" || dtype == "U8" || dtype == "BOOL") {
        elem_bytes = 1;
        is_float = false;
        return true;
    }
    return false;
}

uint64_t decode_u64_le(const unsigned char* bytes) {
    uint64_t value = 0;
    for (int i = 0; i < 8; ++i) {
        value |= static_cast<uint64_t>(bytes[i]) << (i * 8);
    }
    return value;
}

bool validate_rope_fields(const json& obj, bool hybrid, InspectStatus& status, std::string& error) {
    if (auto it = obj.find("rope_scaling"); it != obj.end() && !it->is_null()) {
        status = InspectStatus::Unsupported;
        error = "Unsupported rope_scaling configuration in config.json";
        return false;
    }
    if (auto it = obj.find("rope_parameters"); it != obj.end() && !it->is_null()) {
        if (!it->is_object()) {
            status = InspectStatus::DataError;
            error = "config.json field 'rope_parameters' must be an object or null";
            return false;
        }
        const auto& rope = *it;
        if (auto type_it = rope.find("rope_type"); type_it != rope.end()) {
            if (!type_it->is_string() || type_it->get<std::string>() != "default") {
                status = InspectStatus::Unsupported;
                error = "Unsupported rope_type in config.json; only 'default' is supported";
                return false;
            }
        }
        if (!hybrid) {
            if (auto prf_it = rope.find("partial_rotary_factor"); prf_it != rope.end()) {
                if (!prf_it->is_number() || prf_it->get<double>() != 1.0) {
                    status = InspectStatus::Unsupported;
                    error = "Unsupported partial_rotary_factor for dense architecture";
                    return false;
                }
            }
            for (const auto& item : rope.items()) {
                if (item.key() != "rope_type" && item.key() != "rope_theta" &&
                    item.key() != "partial_rotary_factor") {
                    status = InspectStatus::Unsupported;
                    error = "Unsupported rope_parameters key in config.json";
                    return false;
                }
            }
        }
    }
    return true;
}

bool validate_shard_header(const fs::path& shard_path,
                           const std::string& shard_name,
                           bool has_index,
                           const std::unordered_map<std::string, std::string>& weight_map,
                           std::unordered_map<std::string, std::string>& seen_tensors,
                           std::set<std::string>& dtype_set,
                           uint64_t& total_tensor_bytes,
                           uint64_t& estimated_fp32_bytes,
                           InspectStatus& status,
                           std::string& error) {
    std::error_code ec;
    const fs::file_status st = fs::symlink_status(shard_path, ec);
    if (ec) {
        status = InspectStatus::IoError;
        error = "Unable to access safetensors shard file";
        return false;
    }
    if (st.type() == fs::file_type::not_found) {
        status = InspectStatus::IoError;
        error = "Referenced safetensors shard file is missing";
        return false;
    }
    if (st.type() == fs::file_type::symlink) {
        status = InspectStatus::DataError;
        error = "Safetensors shard file must not be a symbolic link";
        return false;
    }
    if (st.type() != fs::file_type::regular) {
        status = InspectStatus::DataError;
        error = "Safetensors shard file must be a regular file";
        return false;
    }

    const uint64_t file_size = fs::file_size(shard_path, ec);
    if (ec) {
        status = InspectStatus::IoError;
        error = "Unable to determine safetensors file size";
        return false;
    }
    if (file_size < 8) {
        status = InspectStatus::DataError;
        error = "Safetensors file is truncated before the 8-byte header length";
        return false;
    }

    std::ifstream input(shard_path, std::ios::binary);
    if (!input.is_open()) {
        status = InspectStatus::IoError;
        error = "Cannot open safetensors shard file";
        return false;
    }

    unsigned char len_bytes[8] = {};
    input.read(reinterpret_cast<char*>(len_bytes), 8);
    if (input.fail() || input.gcount() != 8) {
        input.close();
        status = InspectStatus::IoError;
        error = "Failed to read safetensors header length";
        return false;
    }

    const uint64_t header_len = decode_u64_le(len_bytes);
    if (header_len == 0 || header_len > kMaxHeaderBytes || header_len > file_size - 8) {
        input.close();
        status = InspectStatus::DataError;
        error = "Invalid safetensors header length";
        return false;
    }

    std::string header_text(static_cast<size_t>(header_len), '\0');
    input.read(header_text.data(), static_cast<std::streamsize>(header_len));
    const bool read_ok = !input.fail() && static_cast<uint64_t>(input.gcount()) == header_len;
    input.close();  // Release handle immediately (Windows compatibility).
    if (!read_ok) {
        status = InspectStatus::IoError;
        error = "Failed to read safetensors JSON header";
        return false;
    }

    const json header = json::parse(header_text, nullptr, false);
    if (header.is_discarded() || !header.is_object()) {
        status = InspectStatus::DataError;
        error = "Safetensors header must be a valid JSON object";
        return false;
    }

    const uint64_t payload_size = file_size - 8 - header_len;
    uint64_t shard_tensor_count = 0;

    for (const auto& item : header.items()) {
        const std::string& tname = item.key();
        if (tname == "__metadata__") {
            continue;
        }
        if (tname.empty()) {
            status = InspectStatus::DataError;
            error = "Safetensors header contains an empty tensor name";
            return false;
        }
        const json& entry = item.value();
        if (!entry.is_object()) {
            status = InspectStatus::DataError;
            error = "Safetensors tensor entry must be a JSON object";
            return false;
        }

        if (!seen_tensors.emplace(tname, shard_name).second) {
            status = InspectStatus::DataError;
            error = "Duplicate tensor name detected across safetensors shards";
            return false;
        }

        if (has_index) {
            const auto map_it = weight_map.find(tname);
            if (map_it == weight_map.end() || map_it->second != shard_name) {
                status = InspectStatus::DataError;
                error = "Safetensors index weight_map does not match shard tensor contents";
                return false;
            }
        }

        const auto dtype_it = entry.find("dtype");
        if (dtype_it == entry.end() || !dtype_it->is_string()) {
            status = InspectStatus::DataError;
            error = "Safetensors tensor entry is missing string dtype";
            return false;
        }
        const std::string dtype = dtype_it->get<std::string>();
        uint64_t elem_bytes = 0;
        bool is_float = false;
        if (!dtype_info(dtype, elem_bytes, is_float)) {
            status = InspectStatus::DataError;
            error = "Unsupported safetensors tensor dtype";
            return false;
        }

        const auto shape_it = entry.find("shape");
        if (shape_it == entry.end() || !shape_it->is_array()) {
            status = InspectStatus::DataError;
            error = "Safetensors tensor entry is missing shape array";
            return false;
        }
        uint64_t numel = 1;
        bool has_zero = false;
        for (const auto& dim_val : *shape_it) {
            uint64_t dim = 0;
            if (!json_to_nonneg_u64(dim_val, dim) ||
                dim > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
                status = InspectStatus::DataError;
                error = "Safetensors tensor shape dimensions must be non-negative integers";
                return false;
            }
            if (dim == 0) {
                has_zero = true;
                numel = 0;
            } else if (!has_zero) {
                if (numel > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) / dim) {
                    status = InspectStatus::DataError;
                    error = "Safetensors tensor shape overflows element count";
                    return false;
                }
                numel *= dim;
            }
        }

        if (numel > std::numeric_limits<uint64_t>::max() / elem_bytes) {
            status = InspectStatus::DataError;
            error = "Safetensors tensor byte size overflows uint64";
            return false;
        }
        const uint64_t expected_bytes = numel * elem_bytes;

        const auto offsets_it = entry.find("data_offsets");
        if (offsets_it == entry.end() || !offsets_it->is_array() || offsets_it->size() != 2) {
            status = InspectStatus::DataError;
            error = "Safetensors tensor entry must have a 2-element data_offsets array";
            return false;
        }
        uint64_t start = 0;
        uint64_t end = 0;
        if (!json_to_nonneg_u64((*offsets_it)[0], start) ||
            !json_to_nonneg_u64((*offsets_it)[1], end)) {
            status = InspectStatus::DataError;
            error = "Safetensors data_offsets must be non-negative integers";
            return false;
        }
        if (start > end || end > payload_size) {
            status = InspectStatus::DataError;
            error = "Safetensors tensor data_offsets are out of bounds";
            return false;
        }
        if (end - start != expected_bytes) {
            status = InspectStatus::DataError;
            error = "Safetensors tensor byte length does not match shape and dtype";
            return false;
        }

        if (total_tensor_bytes > std::numeric_limits<uint64_t>::max() - expected_bytes) {
            status = InspectStatus::DataError;
            error = "Total safetensors byte size overflows uint64";
            return false;
        }
        total_tensor_bytes += expected_bytes;

        const uint64_t fp32_elem_bytes = is_float ? 4ULL : elem_bytes;
        if (numel > std::numeric_limits<uint64_t>::max() / fp32_elem_bytes) {
            status = InspectStatus::DataError;
            error = "Estimated FP32 tensor byte size overflows uint64";
            return false;
        }
        const uint64_t est_bytes = numel * fp32_elem_bytes;
        if (estimated_fp32_bytes > std::numeric_limits<uint64_t>::max() - est_bytes) {
            status = InspectStatus::DataError;
            error = "Estimated FP32 total byte size overflows uint64";
            return false;
        }
        estimated_fp32_bytes += est_bytes;

        dtype_set.insert(dtype);
        ++shard_tensor_count;
    }

    if (shard_tensor_count == 0) {
        status = InspectStatus::DataError;
        error = "Safetensors shard contains no tensors";
        return false;
    }
    return true;
}

}  // namespace

ModelInspection inspect_model_dir(const std::string& model_dir) {
    ModelInspection result;
    try {
        if (model_dir.empty()) {
            return fail(std::move(result), InspectStatus::InvalidArg,
                        "Model directory path must not be empty");
        }

        const fs::path root(model_dir);
        std::error_code ec;
        const fs::file_status root_st = fs::symlink_status(root, ec);
        if (ec) {
            const InspectStatus st = (ec == std::errc::no_such_file_or_directory)
                                         ? InspectStatus::InvalidArg
                                         : InspectStatus::IoError;
            return fail(std::move(result), st, "Model directory does not exist or cannot be accessed");
        }
        if (root_st.type() == fs::file_type::not_found) {
            return fail(std::move(result), InspectStatus::InvalidArg,
                        "Model directory does not exist");
        }
        if (root_st.type() == fs::file_type::symlink) {
            return fail(std::move(result), InspectStatus::InvalidArg,
                        "Model directory must not be a symbolic link");
        }
        if (root_st.type() != fs::file_type::directory) {
            return fail(std::move(result), InspectStatus::InvalidArg,
                        "Model path must be a regular directory");
        }

        // 1. Read and validate config.json.
        std::string config_text;
        InspectStatus status = InspectStatus::Ok;
        std::string err;
        if (!read_bounded_regular_file(root / "config.json", "config.json", kMaxConfigBytes,
                                       config_text, status, err)) {
            return fail(std::move(result), status, std::move(err));
        }

        const json config_root = json::parse(config_text, nullptr, false);
        if (config_root.is_discarded() || !config_root.is_object()) {
            return fail(std::move(result), InspectStatus::DataError,
                        "config.json must be a valid JSON object");
        }

        const auto model_type_it = config_root.find("model_type");
        if (model_type_it == config_root.end() || !model_type_it->is_string()) {
            return fail(std::move(result), InspectStatus::DataError,
                        "config.json is missing string field 'model_type'");
        }
        const std::string raw_model_type = model_type_it->get<std::string>();
        if (raw_model_type.empty()) {
            return fail(std::move(result), InspectStatus::DataError,
                        "config.json field 'model_type' must not be empty");
        }
        const std::string norm_type = lowercase_ascii(raw_model_type);
        result.model_type = raw_model_type;

        ops::ModelFamily family_enum = ops::ModelFamily::Unknown;
        bool is_qwen35_wrapper = false;
        bool is_hybrid = false;
        if (norm_type == "gpt2") {
            family_enum = ops::ModelFamily::GPT2;
        } else if (norm_type == "gemma3_text") {
            family_enum = ops::ModelFamily::Gemma;
        } else if (norm_type == "qwen2" || norm_type == "qwen3") {
            family_enum = ops::ModelFamily::Qwen;
        } else if (norm_type == "qwen3_5_text") {
            family_enum = ops::ModelFamily::Qwen;
            is_hybrid = true;
        } else if (norm_type == "qwen3_5") {
            family_enum = ops::ModelFamily::Qwen;
            is_qwen35_wrapper = true;
            is_hybrid = true;
        } else if (norm_type == "llama") {
            family_enum = ops::ModelFamily::Llama;
        } else {
            return fail(std::move(result), InspectStatus::Unsupported,
                        "Unsupported model_type in config.json");
        }
        result.family = ops::to_string(family_enum);

        const json* arch_ptr = &config_root;
        if (is_qwen35_wrapper) {
            const auto text_it = config_root.find("text_config");
            if (text_it == config_root.end() || !text_it->is_object()) {
                return fail(std::move(result), InspectStatus::DataError,
                            "qwen3_5 config.json must contain a text_config object");
            }
            arch_ptr = &(*text_it);
            const auto inner_it = arch_ptr->find("model_type");
            const std::string inner_type =
                (inner_it != arch_ptr->end() && inner_it->is_string())
                    ? lowercase_ascii(inner_it->get<std::string>())
                    : (inner_it == arch_ptr->end() ? std::string("qwen3_5_text") : std::string());
            if (inner_type != "qwen3_5_text") {
                return fail(std::move(result), InspectStatus::Unsupported,
                            "qwen3_5 wrapper requires text_config.model_type='qwen3_5_text'");
            }
            if (!validate_rope_fields(config_root, true, status, err)) {
                return fail(std::move(result), status, std::move(err));
            }
        }
        const json& arch = *arch_ptr;

        if (!validate_rope_fields(arch, is_hybrid, status, err)) {
            return fail(std::move(result), status, std::move(err));
        }

        // Validate tie_word_embeddings type if present.
        result.tie_word_embeddings = (family_enum == ops::ModelFamily::GPT2);
        if (auto tie_it = arch.find("tie_word_embeddings"); tie_it != arch.end()) {
            if (!tie_it->is_boolean()) {
                return fail(std::move(result), InspectStatus::DataError,
                            "config.json field 'tie_word_embeddings' must be a boolean");
            }
            result.tie_word_embeddings = tie_it->get<bool>();
        } else if (is_qwen35_wrapper) {
            if (auto root_tie = config_root.find("tie_word_embeddings");
                root_tie != config_root.end()) {
                if (!root_tie->is_boolean()) {
                    return fail(std::move(result), InspectStatus::DataError,
                                "config.json field 'tie_word_embeddings' must be a boolean");
                }
                result.tie_word_embeddings = root_tie->get<bool>();
            }
        }

        // Query engine capabilities via ModelRegistry without re-reading unbounded files.
        const ops::ModelTrainingCapabilities caps =
            ops::ModelRegistry::capabilities_for(norm_type);
        result.causal_lm_lora = caps.causal_lm_lora;
        result.streamed_attention = caps.streamed_attention;
        result.activation_checkpointing = caps.activation_checkpointing;
        result.frozen_parameter_offload = caps.frozen_parameter_offload;
        result.standard_peft_adapter_io = caps.standard_peft_adapter_io;

        // Validate family-specific architecture fields and integer types.
        constexpr int64_t kMaxI32 = std::numeric_limits<int32_t>::max();
        if (family_enum == ops::ModelFamily::GPT2) {
            int64_t head_dim = 0;
            int64_t n_ctx = 0;
            if (!check_optional_int_field(arch, "vocab_size", 1, kMaxI32, result.vocab_size, err) ||
                !check_optional_int_field(arch, "n_embd", 1, kMaxI32, result.hidden_size, err) ||
                !check_optional_int_field(arch, "n_layer", 1, kMaxI32, result.num_hidden_layers, err) ||
                !check_optional_int_field(arch, "n_head", 1, kMaxI32, result.num_attention_heads, err) ||
                !check_optional_int_field(arch, "n_positions", 1, kMaxI32, result.max_position_embeddings, err) ||
                !check_optional_int_field(arch, "n_ctx", 1, kMaxI32, n_ctx, err) ||
                !check_optional_int_field(arch, "head_dim", 1, kMaxI32, head_dim, err)) {
                return fail(std::move(result), InspectStatus::DataError, std::move(err));
            }
            if (result.max_position_embeddings == 0 && n_ctx > 0) {
                result.max_position_embeddings = n_ctx;
            }
            if (result.num_attention_heads > 0) {
                result.num_key_value_heads = result.num_attention_heads;
                if (result.hidden_size > 0 && result.hidden_size % result.num_attention_heads != 0) {
                    return fail(std::move(result), InspectStatus::DataError,
                                "GPT-2 n_embd must be divisible by n_head");
                }
            }
            if (result.hidden_size == 0 || result.num_hidden_layers == 0 ||
                result.num_attention_heads == 0 || result.vocab_size == 0) {
                result.warnings.push_back(
                    "GPT-2 config.json omits one or more standard dimension fields");
            }
            result.default_lora_targets = {"attn_qkv", "attn_proj"};
        } else if (family_enum == ops::ModelFamily::Gemma) {
            int64_t intermediate_size = 0;
            int64_t head_dim = 0;
            int64_t sliding_window = 0;
            if (!check_optional_int_field(arch, "vocab_size", 1, kMaxI32, result.vocab_size, err) ||
                !check_optional_int_field(arch, "hidden_size", 1, kMaxI32, result.hidden_size, err) ||
                !check_optional_int_field(arch, "intermediate_size", 1, kMaxI32, intermediate_size, err) ||
                !check_optional_int_field(arch, "num_hidden_layers", 1, kMaxI32, result.num_hidden_layers, err) ||
                !check_optional_int_field(arch, "num_attention_heads", 1, kMaxI32, result.num_attention_heads, err) ||
                !check_optional_int_field(arch, "num_key_value_heads", 1, kMaxI32, result.num_key_value_heads, err) ||
                !check_optional_int_field(arch, "head_dim", 1, kMaxI32, head_dim, err) ||
                !check_optional_int_field(arch, "max_position_embeddings", 1, kMaxI32, result.max_position_embeddings, err) ||
                !check_optional_int_field(arch, "sliding_window", 1, kMaxI32, sliding_window, err)) {
                return fail(std::move(result), InspectStatus::DataError, std::move(err));
            }
            if (result.num_attention_heads > 0 && result.num_key_value_heads > 0 &&
                result.num_attention_heads % result.num_key_value_heads != 0) {
                return fail(std::move(result), InspectStatus::DataError,
                            "num_attention_heads must be divisible by num_key_value_heads");
            }
            if (head_dim > 0 && head_dim % 2 != 0) {
                return fail(std::move(result), InspectStatus::DataError,
                            "head_dim must be even");
            }
            result.default_lora_targets = {
                "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"};
        } else if (family_enum == ops::ModelFamily::Llama) {
            int64_t intermediate_size = 0;
            int64_t head_dim = 0;
            if (!check_required_pos_int32(arch, "vocab_size", result.vocab_size, err) ||
                !check_required_pos_int32(arch, "hidden_size", result.hidden_size, err) ||
                !check_required_pos_int32(arch, "intermediate_size", intermediate_size, err) ||
                !check_required_pos_int32(arch, "num_hidden_layers", result.num_hidden_layers, err) ||
                !check_required_pos_int32(arch, "num_attention_heads", result.num_attention_heads, err) ||
                !check_required_pos_int32(arch, "num_key_value_heads", result.num_key_value_heads, err) ||
                !check_optional_int_field(arch, "head_dim", 1, kMaxI32, head_dim, err) ||
                !check_optional_int_field(arch, "max_position_embeddings", 1, kMaxI32, result.max_position_embeddings, err)) {
                return fail(std::move(result), InspectStatus::DataError, std::move(err));
            }
            if (result.num_attention_heads > 0 && result.num_key_value_heads > 0 &&
                result.num_attention_heads % result.num_key_value_heads != 0) {
                return fail(std::move(result), InspectStatus::DataError,
                            "num_attention_heads must be divisible by num_key_value_heads");
            }
            const int64_t eff_head_dim = (head_dim > 0) ? head_dim : (result.hidden_size / result.num_attention_heads);
            if (eff_head_dim <= 0 || eff_head_dim % 2 != 0) {
                return fail(std::move(result), InspectStatus::DataError,
                            "Llama head_dim must be a positive even integer");
            }
            result.default_lora_targets = {"q_proj", "k_proj", "v_proj", "o_proj"};
        } else {
            // Qwen2 / Qwen3 / Qwen3.5 text
            int64_t intermediate_size = 0;
            int64_t head_dim = 0;
            int64_t lin_k_heads = 16;
            int64_t lin_v_heads = 32;
            int64_t lin_k_dim = 128;
            int64_t lin_v_dim = 128;
            int64_t lin_conv = 4;
            int64_t full_attn_interval = 4;
            if (!check_required_pos_int32(arch, "vocab_size", result.vocab_size, err) ||
                !check_required_pos_int32(arch, "hidden_size", result.hidden_size, err) ||
                !check_required_pos_int32(arch, "intermediate_size", intermediate_size, err) ||
                !check_required_pos_int32(arch, "num_hidden_layers", result.num_hidden_layers, err) ||
                !check_required_pos_int32(arch, "num_attention_heads", result.num_attention_heads, err) ||
                !check_required_pos_int32(arch, "num_key_value_heads", result.num_key_value_heads, err) ||
                !check_optional_int_field(arch, "head_dim", 0, kMaxI32, head_dim, err) ||
                !check_optional_int_field(arch, "max_position_embeddings", 1, kMaxI32, result.max_position_embeddings, err) ||
                !check_optional_int_field(arch, "linear_num_key_heads", 1, kMaxI32, lin_k_heads, err) ||
                !check_optional_int_field(arch, "linear_num_value_heads", 1, kMaxI32, lin_v_heads, err) ||
                !check_optional_int_field(arch, "linear_key_head_dim", 1, kMaxI32, lin_k_dim, err) ||
                !check_optional_int_field(arch, "linear_value_head_dim", 1, kMaxI32, lin_v_dim, err) ||
                !check_optional_int_field(arch, "linear_conv_kernel_dim", 1, kMaxI32, lin_conv, err) ||
                !check_optional_int_field(arch, "full_attention_interval", 1, kMaxI32, full_attn_interval, err)) {
                return fail(std::move(result), InspectStatus::DataError, std::move(err));
            }
            if (auto drop_it = arch.find("attention_dropout"); drop_it != arch.end()) {
                if (!drop_it->is_number() || drop_it->get<double>() != 0.0) {
                    return fail(std::move(result), InspectStatus::Unsupported,
                                "Qwen attention_dropout must be 0");
                }
            }
            if (auto sw_it = arch.find("use_sliding_window"); sw_it != arch.end()) {
                if (!sw_it->is_boolean()) {
                    return fail(std::move(result), InspectStatus::DataError,
                                "config.json field 'use_sliding_window' must be a boolean");
                }
                if (sw_it->get<bool>()) {
                    return fail(std::move(result), InspectStatus::Unsupported,
                                "Qwen sliding-window attention is not supported");
                }
            }
            if (auto act_it = arch.find("hidden_act"); act_it != arch.end()) {
                if (!act_it->is_string() || act_it->get<std::string>() != "silu") {
                    return fail(std::move(result), InspectStatus::Unsupported,
                                "Qwen config supports hidden_act='silu' only");
                }
            }
            const bool is_qwen2 = (norm_type == "qwen2");
            bool attn_bias = is_qwen2;
            if (auto bias_it = arch.find("attention_bias"); bias_it != arch.end()) {
                if (!bias_it->is_boolean()) {
                    return fail(std::move(result), InspectStatus::DataError,
                                "config.json field 'attention_bias' must be a boolean");
                }
                attn_bias = bias_it->get<bool>();
            }
            if (is_qwen2 && !attn_bias) {
                return fail(std::move(result), InspectStatus::DataError,
                            "Qwen2 requires attention_bias=true");
            }
            if (is_hybrid && attn_bias) {
                return fail(std::move(result), InspectStatus::Unsupported,
                            "Qwen3.5 requires attention_bias=false");
            }
            int64_t effective_head_dim = head_dim;
            if (effective_head_dim == 0) {
                if (norm_type == "qwen3") {
                    effective_head_dim = 128;
                } else if (is_hybrid) {
                    effective_head_dim = 256;
                } else {
                    if (result.hidden_size % result.num_attention_heads != 0) {
                        return fail(std::move(result), InspectStatus::DataError,
                                    "Qwen2 hidden_size must be divisible by num_attention_heads when head_dim is omitted");
                    }
                    effective_head_dim = result.hidden_size / result.num_attention_heads;
                }
            }
            if (effective_head_dim <= 0 || effective_head_dim % 2 != 0 ||
                result.num_attention_heads % result.num_key_value_heads != 0 ||
                result.num_attention_heads * effective_head_dim > kMaxI32 ||
                result.num_key_value_heads * effective_head_dim > kMaxI32) {
                return fail(std::move(result), InspectStatus::DataError,
                            "Invalid Qwen attention head dimensions");
            }
            if (is_hybrid) {
                if (auto gate_it = arch.find("attn_output_gate"); gate_it != arch.end()) {
                    if (!gate_it->is_boolean() || !gate_it->get<bool>()) {
                        return fail(std::move(result), InspectStatus::Unsupported,
                                    "Qwen3.5 requires attn_output_gate=true");
                    }
                }
                double partial_rotary = 0.25;
                if (auto prf = arch.find("partial_rotary_factor"); prf != arch.end()) {
                    if (!prf->is_number()) {
                        return fail(std::move(result), InspectStatus::DataError,
                                    "partial_rotary_factor must be numeric");
                    }
                    partial_rotary = prf->get<double>();
                }
                if (auto rope_it = arch.find("rope_parameters");
                    rope_it != arch.end() && rope_it->is_object()) {
                    if (auto prf = rope_it->find("partial_rotary_factor"); prf != rope_it->end()) {
                        if (!prf->is_number()) {
                            return fail(std::move(result), InspectStatus::DataError,
                                        "partial_rotary_factor must be numeric");
                        }
                        partial_rotary = prf->get<double>();
                    }
                }
                const int64_t rotary_dim =
                    static_cast<int64_t>(static_cast<double>(effective_head_dim) * partial_rotary);
                if (!std::isfinite(partial_rotary) || partial_rotary <= 0.0 ||
                    partial_rotary > 1.0 || rotary_dim <= 0 || rotary_dim % 2 != 0) {
                    return fail(std::move(result), InspectStatus::DataError,
                                "Invalid Qwen3.5 partial_rotary_factor");
                }
                if (lin_v_heads % lin_k_heads != 0 ||
                    lin_k_heads * lin_k_dim * 2 + lin_v_heads * lin_v_dim > kMaxI32) {
                    return fail(std::move(result), InspectStatus::DataError,
                                "Invalid Qwen3.5 linear attention dimensions");
                }
                std::vector<std::string> layer_types;
                if (auto lt_it = arch.find("layer_types"); lt_it != arch.end()) {
                    if (!lt_it->is_array()) {
                        return fail(std::move(result), InspectStatus::DataError,
                                    "config.json field 'layer_types' must be an array");
                    }
                    for (const auto& entry : *lt_it) {
                        if (!entry.is_string()) {
                            return fail(std::move(result), InspectStatus::DataError,
                                        "config.json field 'layer_types' must contain strings");
                        }
                        const std::string lt = entry.get<std::string>();
                        if (lt != "full_attention" && lt != "linear_attention") {
                            return fail(std::move(result), InspectStatus::Unsupported,
                                        "Unsupported Qwen3.5 layer type");
                        }
                        layer_types.push_back(lt);
                    }
                    if (static_cast<int64_t>(layer_types.size()) != result.num_hidden_layers) {
                        return fail(std::move(result), InspectStatus::DataError,
                                    "Qwen3.5 layer_types length does not match num_hidden_layers");
                    }
                } else {
                    for (int64_t i = 0; i < result.num_hidden_layers; ++i) {
                        layer_types.emplace_back(((i + 1) % full_attn_interval != 0)
                                                     ? "linear_attention"
                                                     : "full_attention");
                    }
                }
                for (const auto& lt : layer_types) {
                    const std::vector<std::string> names =
                        (lt == "linear_attention")
                            ? std::vector<std::string>{"in_proj_qkv", "in_proj_z", "in_proj_a",
                                                       "in_proj_b", "out_proj"}
                            : std::vector<std::string>{"q_proj", "k_proj", "v_proj", "o_proj"};
                    for (const auto& name : names) {
                        if (std::find(result.default_lora_targets.begin(),
                                      result.default_lora_targets.end(),
                                      name) == result.default_lora_targets.end()) {
                            result.default_lora_targets.push_back(name);
                        }
                    }
                }
            } else {
                if (auto lt_it = arch.find("layer_types"); lt_it != arch.end()) {
                    if (!lt_it->is_array()) {
                        return fail(std::move(result), InspectStatus::DataError,
                                    "config.json field 'layer_types' must be an array");
                    }
                    for (const auto& entry : *lt_it) {
                        if (!entry.is_string() || entry.get<std::string>() != "full_attention") {
                            return fail(std::move(result), InspectStatus::Unsupported,
                                        "Unsupported dense Qwen layer type");
                        }
                    }
                    if (static_cast<int64_t>(lt_it->size()) != result.num_hidden_layers) {
                        return fail(std::move(result), InspectStatus::DataError,
                                    "Qwen layer_types length does not match num_hidden_layers");
                    }
                }
                result.default_lora_targets = {"q_proj", "k_proj", "v_proj", "o_proj"};
            }
        }

        // 2. Validate tokenizer asset presence without following symlinks.
        bool has_vocab = false;
        bool has_merges = false;
        if (!check_optional_regular_file(root / "tokenizer.json", "tokenizer.json",
                                         result.has_tokenizer_json, status, err) ||
            !check_optional_regular_file(root / "vocab.json", "vocab.json", has_vocab, status,
                                         err) ||
            !check_optional_regular_file(root / "merges.txt", "merges.txt", has_merges, status,
                                         err)) {
            return fail(std::move(result), status, std::move(err));
        }
        result.has_vocab_merges = has_vocab && has_merges;
        if (!result.has_tokenizer_json && !result.has_vocab_merges) {
            return fail(std::move(result), InspectStatus::DataError,
                        "Missing tokenizer assets: expected tokenizer.json or vocab.json and merges.txt");
        }

        // 3. Validate safetensors index and/or single safetensors headers without reading payloads.
        bool index_exists = false;
        bool single_exists = false;
        if (!check_optional_regular_file(root / "model.safetensors.index.json",
                                         "model.safetensors.index.json", index_exists, status,
                                         err) ||
            !check_optional_regular_file(root / "model.safetensors", "model.safetensors",
                                         single_exists, status, err)) {
            return fail(std::move(result), status, std::move(err));
        }
        result.has_sharded_index = index_exists;
        result.has_single_safetensors = single_exists;

        std::vector<std::string> shard_names;
        std::unordered_map<std::string, std::string> weight_map;

        if (index_exists) {
            if (single_exists) {
                result.warnings.push_back(
                    "Both model.safetensors.index.json and model.safetensors exist; inspecting sharded index");
            }
            std::string index_text;
            if (!read_bounded_regular_file(root / "model.safetensors.index.json",
                                           "model.safetensors.index.json", kMaxIndexBytes,
                                           index_text, status, err)) {
                return fail(std::move(result), status, std::move(err));
            }
            const json index_json = json::parse(index_text, nullptr, false);
            if (index_json.is_discarded() || !index_json.is_object()) {
                return fail(std::move(result), InspectStatus::DataError,
                            "model.safetensors.index.json must be a valid JSON object");
            }
            const auto wm_it = index_json.find("weight_map");
            if (wm_it == index_json.end() || !wm_it->is_object() || wm_it->empty()) {
                return fail(std::move(result), InspectStatus::DataError,
                            "model.safetensors.index.json must contain a non-empty weight_map object");
            }
            std::set<std::string> unique_shards;
            for (const auto& item : wm_it->items()) {
                if (item.key().empty() || item.key() == "__metadata__") {
                    return fail(std::move(result), InspectStatus::DataError,
                                "model.safetensors.index.json contains an invalid tensor key");
                }
                if (!item.value().is_string()) {
                    return fail(std::move(result), InspectStatus::DataError,
                                "weight_map shard entries must be strings");
                }
                const std::string shard = item.value().get<std::string>();
                if (!is_safe_shard_filename(shard)) {
                    return fail(std::move(result), InspectStatus::DataError,
                                "weight_map contains an unsafe or invalid shard filename");
                }
                weight_map.emplace(item.key(), shard);
                unique_shards.insert(shard);
            }
            shard_names.assign(unique_shards.begin(), unique_shards.end());
        } else if (single_exists) {
            shard_names.emplace_back("model.safetensors");
        } else {
            return fail(std::move(result), InspectStatus::IoError,
                        "Missing model.safetensors or model.safetensors.index.json");
        }

        std::unordered_map<std::string, std::string> seen_tensors;
        std::set<std::string> dtype_set;
        uint64_t total_tensor_bytes = 0;
        uint64_t estimated_fp32_bytes = 0;

        for (const auto& shard_name : shard_names) {
            if (!validate_shard_header(root / shard_name, shard_name, index_exists, weight_map,
                                       seen_tensors, dtype_set, total_tensor_bytes,
                                       estimated_fp32_bytes, status, err)) {
                return fail(std::move(result), status, std::move(err));
            }
        }

        if (index_exists) {
            if (seen_tensors.size() != weight_map.size()) {
                return fail(std::move(result), InspectStatus::DataError,
                            "Safetensors index weight_map references tensors missing from shards");
            }
            for (const auto& kv : weight_map) {
                const auto found = seen_tensors.find(kv.first);
                if (found == seen_tensors.end() || found->second != kv.second) {
                    return fail(std::move(result), InspectStatus::DataError,
                                "Safetensors index weight_map does not match tensors in shards");
                }
            }
        }

        result.shard_count = static_cast<int64_t>(shard_names.size());
        result.tensor_count = static_cast<int64_t>(seen_tensors.size());
        result.total_tensor_bytes = total_tensor_bytes;
        result.estimated_fp32_bytes = estimated_fp32_bytes;
        result.dtypes.assign(dtype_set.begin(), dtype_set.end());

        if (dtype_set.count("F16") || dtype_set.count("BF16")) {
            result.warnings.push_back(
                "Low-precision weights detected; FP32 promotion may increase peak CPU RAM");
        }
        for (const auto& dt : dtype_set) {
            if (dt != "F32" && dt != "F16" && dt != "BF16" && dt != "I32") {
                result.warnings.push_back(
                    "Checkpoint contains non-loader dtype '" + dt + "'");
            }
        }

        result.ok = true;
        result.status_code = static_cast<int>(InspectStatus::Ok);
        return result;
    } catch (const std::exception&) {
        return fail(std::move(result), InspectStatus::DataError,
                    "Unexpected error while inspecting model directory");
    } catch (...) {
        return fail(std::move(result), InspectStatus::DataError,
                    "Unexpected non-standard error while inspecting model directory");
    }
}

}  // namespace localtune::runtime
