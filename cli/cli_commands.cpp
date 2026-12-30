// SPDX-License-Identifier: Apache-2.0
// Command handlers for the LocalTune CLI over the public C11 ABI.
#include "cli_commands.h"

#include "cli_output.h"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <string_view>
#include <system_error>
#include <unordered_set>
#include <vector>

namespace localtune::cli {

namespace {

namespace fs = std::filesystem;

constexpr uint64_t kMaxDataFileBytes = 64ull * 1024ull * 1024ull;
constexpr size_t kMaxDataLineBytes = 256u * 1024u;
constexpr size_t kDataReadChunkBytes = 64u * 1024u;

bool is_valid_utf8(std::string_view s) {
    const auto* bytes = reinterpret_cast<const uint8_t*>(s.data());
    const size_t n = s.size();
    size_t i = 0;
    while (i < n) {
        const uint8_t b0 = bytes[i];
        if (b0 <= 0x7Fu) {
            ++i;
            continue;
        }
        if (b0 >= 0xC2u && b0 <= 0xDFu) {
            if (i + 1 >= n || (bytes[i + 1] & 0xC0u) != 0x80u) {
                return false;
            }
            i += 2;
            continue;
        }
        if (b0 == 0xE0u) {
            if (i + 2 >= n) {
                return false;
            }
            const uint8_t b1 = bytes[i + 1];
            const uint8_t b2 = bytes[i + 2];
            if (b1 < 0xA0u || b1 > 0xBFu || (b2 & 0xC0u) != 0x80u) {
                return false;
            }
            i += 3;
            continue;
        }
        if ((b0 >= 0xE1u && b0 <= 0xECu) || b0 == 0xEEu || b0 == 0xEFu) {
            if (i + 2 >= n || (bytes[i + 1] & 0xC0u) != 0x80u || (bytes[i + 2] & 0xC0u) != 0x80u) {
                return false;
            }
            i += 3;
            continue;
        }
        if (b0 == 0xEDu) {
            if (i + 2 >= n) {
                return false;
            }
            const uint8_t b1 = bytes[i + 1];
            const uint8_t b2 = bytes[i + 2];
            if (b1 < 0x80u || b1 > 0x9Fu || (b2 & 0xC0u) != 0x80u) {
                return false;
            }
            i += 3;
            continue;
        }
        if (b0 == 0xF0u) {
            if (i + 3 >= n) {
                return false;
            }
            const uint8_t b1 = bytes[i + 1];
            const uint8_t b2 = bytes[i + 2];
            const uint8_t b3 = bytes[i + 3];
            if (b1 < 0x90u || b1 > 0xBFu || (b2 & 0xC0u) != 0x80u || (b3 & 0xC0u) != 0x80u) {
                return false;
            }
            i += 4;
            continue;
        }
        if (b0 >= 0xF1u && b0 <= 0xF3u) {
            if (i + 3 >= n ||
                (bytes[i + 1] & 0xC0u) != 0x80u ||
                (bytes[i + 2] & 0xC0u) != 0x80u ||
                (bytes[i + 3] & 0xC0u) != 0x80u) {
                return false;
            }
            i += 4;
            continue;
        }
        if (b0 == 0xF4u) {
            if (i + 3 >= n) {
                return false;
            }
            const uint8_t b1 = bytes[i + 1];
            const uint8_t b2 = bytes[i + 2];
            const uint8_t b3 = bytes[i + 3];
            if (b1 < 0x80u || b1 > 0x8Fu || (b2 & 0xC0u) != 0x80u || (b3 & 0xC0u) != 0x80u) {
                return false;
            }
            i += 4;
            continue;
        }
        return false;
    }
    return true;
}

bool is_blank_ascii(std::string_view s) {
    for (unsigned char c : s) {
        if (!std::isspace(c)) {
            return false;
        }
    }
    return true;
}

int hex_digit(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
}

void append_utf8_codepoint(uint32_t cp, std::string& out) {
    if (cp <= 0x7Fu) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
        out.push_back(static_cast<char>(0xC0u | (cp >> 6u)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
        out.push_back(static_cast<char>(0xE0u | (cp >> 12u)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6u) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
        out.push_back(static_cast<char>(0xF0u | (cp >> 18u)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 12u) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6u) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
}

enum class DataObjective {
    Auto,
    Sft,
    Dpo,
    Kto,
};

DataObjective objective_from_string(const std::string& norm) {
    if (norm == "sft_lora") return DataObjective::Sft;
    if (norm == "dpo_lora") return DataObjective::Dpo;
    if (norm == "kto_lora") return DataObjective::Kto;
    return DataObjective::Auto;
}

const char* objective_to_string(DataObjective obj) {
    switch (obj) {
        case DataObjective::Sft: return "sft_lora";
        case DataObjective::Dpo: return "dpo_lora";
        case DataObjective::Kto: return "kto_lora";
        default: return "unknown";
    }
}

struct FlatField {
    std::string key;
    bool is_string = false;
    bool is_bool = false;
    std::string str_value;
    bool bool_value = false;
};

class FlatJsonObjectParser {
public:
    explicit FlatJsonObjectParser(std::string_view input) : input_(input) {}

    bool parse(std::vector<FlatField>& out_fields, const char*& out_reason) {
        out_fields.clear();
        skip_ws();
        if (pos_ >= input_.size() || input_[pos_] != '{') {
            out_reason = (pos_ < input_.size() && input_[pos_] == '[') ? "TYPE_ERROR" : "INVALID_JSON";
            return false;
        }
        ++pos_;
        skip_ws();
        if (pos_ < input_.size() && input_[pos_] == '}') {
            ++pos_;
            skip_ws();
            if (pos_ != input_.size()) {
                out_reason = "INVALID_JSON";
                return false;
            }
            return true;
        }

        std::unordered_set<std::string> seen_keys;
        while (true) {
            skip_ws();
            FlatField field;
            if (!parse_string(field.key, out_reason)) {
                return false;
            }
            if (!seen_keys.insert(field.key).second) {
                out_reason = "DUPLICATE_KEY";
                return false;
            }
            skip_ws();
            if (pos_ >= input_.size() || input_[pos_] != ':') {
                out_reason = "INVALID_JSON";
                return false;
            }
            ++pos_;
            skip_ws();
            if (pos_ >= input_.size()) {
                out_reason = "INVALID_JSON";
                return false;
            }
            const char c = input_[pos_];
            if (c == '"') {
                field.is_string = true;
                if (!parse_string(field.str_value, out_reason)) {
                    return false;
                }
            } else if (c == 't' && input_.substr(pos_, 4) == "true") {
                field.is_bool = true;
                field.bool_value = true;
                pos_ += 4;
            } else if (c == 'f' && input_.substr(pos_, 5) == "false") {
                field.is_bool = true;
                field.bool_value = false;
                pos_ += 5;
            } else if (c == '{' || c == '[') {
                out_reason = "EXCESS_DEPTH";
                return false;
            } else {
                out_reason = "TYPE_ERROR";
                return false;
            }
            out_fields.push_back(std::move(field));
            skip_ws();
            if (pos_ >= input_.size()) {
                out_reason = "INVALID_JSON";
                return false;
            }
            if (input_[pos_] == ',') {
                ++pos_;
                continue;
            }
            if (input_[pos_] == '}') {
                ++pos_;
                break;
            }
            out_reason = "INVALID_JSON";
            return false;
        }
        skip_ws();
        if (pos_ != input_.size()) {
            out_reason = "INVALID_JSON";
            return false;
        }
        return true;
    }

private:
    void skip_ws() {
        while (pos_ < input_.size()) {
            const char c = input_[pos_];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
                ++pos_;
            } else {
                break;
            }
        }
    }

    bool parse_hex4(uint32_t& out_val) {
        if (pos_ + 4u > input_.size()) {
            return false;
        }
        uint32_t v = 0u;
        for (size_t k = 0; k < 4u; ++k) {
            const int d = hex_digit(input_[pos_ + k]);
            if (d < 0) {
                return false;
            }
            v = (v << 4u) | static_cast<uint32_t>(d);
        }
        pos_ += 4u;
        out_val = v;
        return true;
    }

    bool parse_string(std::string& out, const char*& out_reason) {
        if (pos_ >= input_.size() || input_[pos_] != '"') {
            out_reason = "INVALID_JSON";
            return false;
        }
        ++pos_;
        out.clear();
        while (pos_ < input_.size()) {
            const unsigned char c = static_cast<unsigned char>(input_[pos_++]);
            if (c == '"') {
                return true;
            }
            if (c < 0x20u) {
                out_reason = "INVALID_JSON";
                return false;
            }
            if (c != '\\') {
                out.push_back(static_cast<char>(c));
                continue;
            }
            if (pos_ >= input_.size()) {
                out_reason = "INVALID_JSON";
                return false;
            }
            const char esc = input_[pos_++];
            switch (esc) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    uint32_t cp = 0u;
                    if (!parse_hex4(cp)) {
                        out_reason = "INVALID_JSON";
                        return false;
                    }
                    if (cp >= 0xD800u && cp <= 0xDBFFu) {
                        if (pos_ + 2u > input_.size() || input_[pos_] != '\\' || input_[pos_ + 1u] != 'u') {
                            out_reason = "INVALID_UTF8";
                            return false;
                        }
                        pos_ += 2u;
                        uint32_t low = 0u;
                        if (!parse_hex4(low) || low < 0xDC00u || low > 0xDFFFu) {
                            out_reason = "INVALID_UTF8";
                            return false;
                        }
                        cp = 0x10000u + (((cp - 0xD800u) << 10u) | (low - 0xDC00u));
                    } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
                        out_reason = "INVALID_UTF8";
                        return false;
                    }
                    append_utf8_codepoint(cp, out);
                    break;
                }
                default:
                    out_reason = "INVALID_JSON";
                    return false;
            }
        }
        out_reason = "INVALID_JSON";
        return false;
    }

    std::string_view input_;
    size_t pos_ = 0u;
};

struct DataInspectState {
    DataObjective objective = DataObjective::Auto;
    uint64_t file_bytes = 0u;
    uint64_t total_lines = 0u;
    uint64_t non_empty_rows = 0u;
    uint64_t empty_lines = 0u;
    size_t max_line_bytes = 0u;
    std::unordered_set<std::string> seen_ids;
    std::unordered_set<std::string> seen_groups;
    uint64_t error_row = 0u;
    const char* error_reason = nullptr;
};

const FlatField* find_field(const std::vector<FlatField>& fields, std::string_view key) {
    for (const auto& f : fields) {
        if (f.key == key) {
            return &f;
        }
    }
    return nullptr;
}

bool validate_string_field(const FlatField* field,
                           bool is_completion,
                           const char*& out_reason) {
    if (!field) {
        out_reason = "MISSING_KEY";
        return false;
    }
    if (!field->is_string) {
        out_reason = "TYPE_ERROR";
        return false;
    }
    if (is_blank_ascii(field->str_value)) {
        out_reason = is_completion ? "EMPTY_COMPLETION" : "EMPTY_FIELD";
        return false;
    }
    return true;
}

bool validate_row_schema(const std::vector<FlatField>& fields,
                         DataInspectState& state,
                         const char*& out_reason) {
    if (state.objective == DataObjective::Auto) {
        if (find_field(fields, "chosen") || find_field(fields, "rejected")) {
            state.objective = DataObjective::Dpo;
        } else if (find_field(fields, "desirable")) {
            state.objective = DataObjective::Kto;
        } else {
            state.objective = DataObjective::Sft;
        }
    }

    const size_t expected_count = (state.objective == DataObjective::Sft) ? 4u : 5u;
    for (const auto& f : fields) {
        bool allowed = (f.key == "id" || f.key == "group" || f.key == "prompt");
        if (state.objective == DataObjective::Sft) {
            allowed = allowed || (f.key == "completion");
        } else if (state.objective == DataObjective::Dpo) {
            allowed = allowed || (f.key == "chosen" || f.key == "rejected");
        } else if (state.objective == DataObjective::Kto) {
            allowed = allowed || (f.key == "completion" || f.key == "desirable");
        }
        if (!allowed) {
            out_reason = "UNKNOWN_KEY";
            return false;
        }
    }
    if (fields.size() != expected_count) {
        out_reason = "MISSING_KEY";
        return false;
    }

    const FlatField* id_f = find_field(fields, "id");
    const FlatField* group_f = find_field(fields, "group");
    const FlatField* prompt_f = find_field(fields, "prompt");
    if (!validate_string_field(id_f, false, out_reason) ||
        !validate_string_field(group_f, false, out_reason) ||
        !validate_string_field(prompt_f, false, out_reason)) {
        return false;
    }

    if (state.objective == DataObjective::Sft) {
        if (!validate_string_field(find_field(fields, "completion"), true, out_reason)) {
            return false;
        }
    } else if (state.objective == DataObjective::Dpo) {
        const FlatField* chosen_f = find_field(fields, "chosen");
        const FlatField* rejected_f = find_field(fields, "rejected");
        if (!validate_string_field(chosen_f, false, out_reason) ||
            !validate_string_field(rejected_f, false, out_reason)) {
            return false;
        }
        if (chosen_f->str_value == rejected_f->str_value) {
            out_reason = "IDENTICAL_PAIR";
            return false;
        }
    } else if (state.objective == DataObjective::Kto) {
        const FlatField* completion_f = find_field(fields, "completion");
        const FlatField* desirable_f = find_field(fields, "desirable");
        if (!validate_string_field(completion_f, true, out_reason)) {
            return false;
        }
        if (!desirable_f) {
            out_reason = "MISSING_KEY";
            return false;
        }
        if (!desirable_f->is_bool) {
            out_reason = "LABEL_TYPE";
            return false;
        }
    }

    if (!state.seen_ids.insert(id_f->str_value).second) {
        out_reason = "DUPLICATE_ID";
        return false;
    }
    state.seen_groups.insert(group_f->str_value);
    return true;
}

bool process_data_line(std::string_view line, DataInspectState& state) {
    ++state.total_lines;
    if (line.empty()) {
        ++state.empty_lines;
        return true;
    }
    if (line.size() > state.max_line_bytes) {
        state.max_line_bytes = line.size();
    }
    if (!is_valid_utf8(line)) {
        state.error_row = state.total_lines;
        state.error_reason = "INVALID_UTF8";
        return false;
    }
    std::vector<FlatField> fields;
    const char* reason = "INVALID_JSON";
    FlatJsonObjectParser parser(line);
    if (!parser.parse(fields, reason)) {
        state.error_row = state.total_lines;
        state.error_reason = reason;
        return false;
    }
    if (!validate_row_schema(fields, state, reason)) {
        state.error_row = state.total_lines;
        state.error_reason = reason;
        return false;
    }
    ++state.non_empty_rows;
    return true;
}

std::string format_data_error(uint64_t row, const char* reason) {
    if (row == 0u) {
        return std::string("jsonl error [") + reason + "]";
    }
    return "row " + std::to_string(row) + " [" + reason + "]";
}

lt_job_options build_job_options(const CliArgs& args) {
    lt_job_options jopts = lt_job_default_options();
    jopts.model_dir = args.model_dir.empty() ? nullptr : args.model_dir.c_str();
    jopts.data_path = args.data_path.empty() ? nullptr : args.data_path.c_str();
    jopts.config_path = args.config_path.empty() ? nullptr : args.config_path.c_str();
    jopts.job_dir = args.job_dir.empty() ? nullptr : args.job_dir.c_str();
    jopts.split = args.split.c_str();
    jopts.max_updates = args.max_updates;
    jopts.pause_after_update = args.pause_after_update;
    jopts.available_memory_bytes = args.available_memory_bytes;
    jopts.available_disk_bytes = args.available_disk_bytes;
    jopts.generation = args.generation;
    jopts.confirm_synthetic = args.confirm_synthetic;
    return jopts;
}

}  // namespace

int handle_help(const CliArgs& args) {
    emit_help(args.as_json);
    return 0;
}

int handle_version(const CliArgs& args) {
    if (args.as_json) {
        std::cout << "{\"schema\":\"localtune.cli.v1\",\"version\":\""
                  << lt_version_string() << "\",\"abi_version\":"
                  << lt_abi_version() << "}\n";
    } else {
        std::cout << "localtune " << lt_version_string()
                  << " (ABI v" << lt_abi_version() << ")\n";
    }
    return 0;
}

int handle_capabilities(const CliArgs& args) {
    lt_capabilities caps{};
    caps.struct_size = sizeof(caps);
    caps.abi_version = LOCALTUNE_ABI_VERSION;
    lt_status st = lt_get_capabilities(&caps);
    if (st != LT_STATUS_OK) {
        emit_error(args.as_json, st, lt_last_error());
        return lt_exit_code_for_status(st);
    }
    if (args.as_json) {
        std::cout << "{\n"
                  << "  \"schema\": \"localtune.cli.v1\",\n"
                  << "  \"version\": \"" << lt_version_string() << "\",\n"
                  << "  \"abi_version\": " << caps.abi_version << ",\n"
                  << "  \"capabilities\": {\n"
                  << "    \"inspect\": " << (caps.has_inspect ? "true" : "false") << ",\n"
                  << "    \"plan\": " << (caps.has_plan ? "true" : "false") << ",\n"
                  << "    \"sft_lora\": " << (caps.has_sft_lora ? "true" : "false") << ",\n"
                  << "    \"dpo_lora\": " << (caps.has_dpo_lora ? "true" : "false") << ",\n"
                  << "    \"kto_lora\": " << (caps.has_kto_lora ? "true" : "false") << ",\n"
                  << "    \"durable_resume\": " << (caps.has_durable_resume ? "true" : "false") << ",\n"
                  << "    \"blas\": " << (caps.has_blas ? "true" : "false") << ",\n"
                  << "    \"autograd_engine\": " << (caps.has_autograd_engine ? "true" : "false") << "\n"
                  << "  }\n}\n";
    } else {
        std::cout << "inspect=" << caps.has_inspect
                  << " plan=" << caps.has_plan
                  << " sft_lora=" << caps.has_sft_lora
                  << " dpo_lora=" << caps.has_dpo_lora
                  << " kto_lora=" << caps.has_kto_lora
                  << " resume=" << caps.has_durable_resume
                  << " blas=" << caps.has_blas << "\n";
    }
    return 0;
}

int handle_inspect_data(const CliArgs& args) {
    if (args.data_path.empty()) {
        emit_error(args.as_json, LT_STATUS_INVALID_ARGUMENT, "inspect-data requires --data <path>");
        return lt_exit_code_for_status(LT_STATUS_INVALID_ARGUMENT);
    }

    const fs::path path(args.data_path);
    std::error_code ec;
    const fs::file_status fst = fs::symlink_status(path, ec);
    if (ec || fst.type() == fs::file_type::not_found) {
        emit_error(args.as_json, LT_STATUS_IO_ERROR, format_data_error(0u, "IO_ERROR"));
        return lt_exit_code_for_status(LT_STATUS_IO_ERROR);
    }
    if (fst.type() == fs::file_type::symlink || fst.type() != fs::file_type::regular) {
        emit_error(args.as_json, LT_STATUS_IO_ERROR, format_data_error(0u, "IO_ERROR"));
        return lt_exit_code_for_status(LT_STATUS_IO_ERROR);
    }

    const uint64_t expected_size = fs::file_size(path, ec);
    if (ec) {
        emit_error(args.as_json, LT_STATUS_IO_ERROR, format_data_error(0u, "IO_ERROR"));
        return lt_exit_code_for_status(LT_STATUS_IO_ERROR);
    }
    if (expected_size == 0u) {
        emit_error(args.as_json, LT_STATUS_DATA_ERROR, format_data_error(0u, "EMPTY_DATASET"));
        return lt_exit_code_for_status(LT_STATUS_DATA_ERROR);
    }
    if (expected_size > kMaxDataFileBytes) {
        emit_error(args.as_json, LT_STATUS_DATA_ERROR, format_data_error(0u, "SIZE_LIMIT"));
        return lt_exit_code_for_status(LT_STATUS_DATA_ERROR);
    }

    std::ifstream in(path, std::ios::binary);
    if (!in.is_open()) {
        emit_error(args.as_json, LT_STATUS_IO_ERROR, format_data_error(0u, "IO_ERROR"));
        return lt_exit_code_for_status(LT_STATUS_IO_ERROR);
    }

    DataInspectState state;
    state.objective = objective_from_string(args.objective);
    state.file_bytes = expected_size;

    std::string line;
    line.reserve(4096u);
    bool pending_cr = false;
    std::vector<char> chunk(kDataReadChunkBytes);
    uint64_t total_read = 0u;

    auto append_char = [&](char ch) -> bool {
        if (line.size() >= kMaxDataLineBytes) {
            state.error_row = state.total_lines + 1u;
            state.error_reason = "SIZE_LIMIT";
            return false;
        }
        line.push_back(ch);
        return true;
    };

    while (in) {
        in.read(chunk.data(), static_cast<std::streamsize>(chunk.size()));
        const std::streamsize got = in.gcount();
        if (got < 0) {
            emit_error(args.as_json, LT_STATUS_IO_ERROR, format_data_error(0u, "IO_ERROR"));
            return lt_exit_code_for_status(LT_STATUS_IO_ERROR);
        }
        if (got > 0) {
            const uint64_t count = static_cast<uint64_t>(got);
            if (count > kMaxDataFileBytes - total_read) {
                emit_error(args.as_json, LT_STATUS_DATA_ERROR, format_data_error(0u, "SIZE_LIMIT"));
                return lt_exit_code_for_status(LT_STATUS_DATA_ERROR);
            }
            total_read += count;
            const std::string_view view(chunk.data(), static_cast<size_t>(got));
            size_t pos = 0u;
            while (pos < view.size()) {
                const size_t eol = view.find_first_of("\r\n", pos);
                const size_t end = (eol == std::string_view::npos) ? view.size() : eol;
                if (end > pos) {
                    if (pending_cr) {
                        if (!append_char('\r')) {
                            emit_error(args.as_json, LT_STATUS_DATA_ERROR,
                                       format_data_error(state.error_row, state.error_reason));
                            return lt_exit_code_for_status(LT_STATUS_DATA_ERROR);
                        }
                        pending_cr = false;
                    }
                    const size_t run_len = end - pos;
                    if (run_len > kMaxDataLineBytes - line.size()) {
                        emit_error(args.as_json, LT_STATUS_DATA_ERROR,
                                   format_data_error(state.total_lines + 1u, "SIZE_LIMIT"));
                        return lt_exit_code_for_status(LT_STATUS_DATA_ERROR);
                    }
                    line.append(view.data() + pos, run_len);
                    pos = end;
                }
                if (pos >= view.size()) {
                    break;
                }
                const char c = view[pos++];
                if (c == '\r') {
                    if (pending_cr && !append_char('\r')) {
                        emit_error(args.as_json, LT_STATUS_DATA_ERROR,
                                   format_data_error(state.error_row, state.error_reason));
                        return lt_exit_code_for_status(LT_STATUS_DATA_ERROR);
                    }
                    pending_cr = true;
                } else {
                    pending_cr = false;
                    if (!process_data_line(line, state)) {
                        emit_error(args.as_json, LT_STATUS_DATA_ERROR,
                                   format_data_error(state.error_row, state.error_reason));
                        return lt_exit_code_for_status(LT_STATUS_DATA_ERROR);
                    }
                    line.clear();
                }
            }
        }
        if (in.bad()) {
            emit_error(args.as_json, LT_STATUS_IO_ERROR, format_data_error(0u, "IO_ERROR"));
            return lt_exit_code_for_status(LT_STATUS_IO_ERROR);
        }
        if (in.eof()) {
            break;
        }
        if (in.fail()) {
            emit_error(args.as_json, LT_STATUS_IO_ERROR, format_data_error(0u, "IO_ERROR"));
            return lt_exit_code_for_status(LT_STATUS_IO_ERROR);
        }
    }

    if (total_read != expected_size) {
        emit_error(args.as_json, LT_STATUS_IO_ERROR, format_data_error(0u, "IO_ERROR"));
        return lt_exit_code_for_status(LT_STATUS_IO_ERROR);
    }
    if (pending_cr && !append_char('\r')) {
        emit_error(args.as_json, LT_STATUS_DATA_ERROR,
                   format_data_error(state.error_row, state.error_reason));
        return lt_exit_code_for_status(LT_STATUS_DATA_ERROR);
    }
    if (!line.empty() && !process_data_line(line, state)) {
        emit_error(args.as_json, LT_STATUS_DATA_ERROR,
                   format_data_error(state.error_row, state.error_reason));
        return lt_exit_code_for_status(LT_STATUS_DATA_ERROR);
    }
    if (state.non_empty_rows == 0u) {
        emit_error(args.as_json, LT_STATUS_DATA_ERROR, format_data_error(0u, "EMPTY_DATASET"));
        return lt_exit_code_for_status(LT_STATUS_DATA_ERROR);
    }

    if (args.as_json) {
        std::cout << "{\n"
                  << "  \"schema\": \"localtune.cli.v1\",\n"
                  << "  \"status\": \"ok\",\n"
                  << "  \"objective\": \"" << objective_to_string(state.objective) << "\",\n"
                  << "  \"file_bytes\": " << state.file_bytes << ",\n"
                  << "  \"total_lines\": " << state.total_lines << ",\n"
                  << "  \"rows\": " << state.non_empty_rows << ",\n"
                  << "  \"empty_lines\": " << state.empty_lines << ",\n"
                  << "  \"unique_ids\": " << state.seen_ids.size() << ",\n"
                  << "  \"unique_groups\": " << state.seen_groups.size() << ",\n"
                  << "  \"max_line_bytes\": " << state.max_line_bytes << ",\n"
                  << "  \"utf8_valid\": true\n"
                  << "}\n";
    } else {
        std::cout << "ok objective=" << objective_to_string(state.objective)
                  << " rows=" << state.non_empty_rows
                  << " groups=" << state.seen_groups.size()
                  << " bytes=" << state.file_bytes
                  << " max_line_bytes=" << state.max_line_bytes << "\n";
    }
    return 0;
}

int handle_inspect(lt_session* session, const CliArgs& args) {
    if (args.model_dir.empty()) {
        emit_error(args.as_json, LT_STATUS_INVALID_ARGUMENT, "inspect requires --model <dir>");
        return 2;
    }
    size_t needed = 0u;
    lt_status st = LT_STATUS_OK;
    {
        CoutSilenceGuard silence(args.as_json);
        st = lt_session_inspect_json(session, args.model_dir.c_str(), nullptr, 0u, &needed);
    }
    if (st != LT_STATUS_BUFFER_TOO_SMALL && st != LT_STATUS_OK) {
        emit_error(args.as_json, st, lt_last_error());
        return lt_exit_code_for_status(st);
    }
    std::string buf(needed + 1u, '\0');
    {
        CoutSilenceGuard silence(args.as_json);
        st = lt_session_inspect_json(session, args.model_dir.c_str(), &buf[0], buf.size(), &needed);
    }
    if (st != LT_STATUS_OK) {
        emit_error(args.as_json, st, lt_last_error());
        return lt_exit_code_for_status(st);
    }
    buf.resize(needed);
    std::cout << buf << "\n";
    return 0;
}

int handle_job_verb(const CliArgs& args) {
    lt_job_options jopts = build_job_options(args);
    lt_job_result* res = nullptr;
    lt_status st = LT_STATUS_OK;

    if (args.verb == "plan") {
        { CoutSilenceGuard silence(args.as_json); st = lt_job_plan(&jopts, &res); }
        return emit_job_result(args.as_json, st, res);
    }
    if (args.verb == "train") {
        { CoutSilenceGuard silence(args.as_json); st = lt_job_train(&jopts, false, &res); }
        return emit_job_result(args.as_json, st, res);
    }
    if (args.verb == "resume") {
        { CoutSilenceGuard silence(args.as_json); st = lt_job_train(&jopts, true, &res); }
        return emit_job_result(args.as_json, st, res);
    }
    if (args.verb == "evaluate") {
        { CoutSilenceGuard silence(args.as_json); st = lt_job_evaluate(&jopts, &res); }
        return emit_job_result(args.as_json, st, res);
    }
    if (args.verb == "activate") {
        { CoutSilenceGuard silence(args.as_json); st = lt_job_activate(&jopts, &res); }
        return emit_job_result(args.as_json, st, res);
    }
    if (args.verb == "rollback") {
        { CoutSilenceGuard silence(args.as_json); st = lt_job_rollback(&jopts, &res); }
        return emit_job_result(args.as_json, st, res);
    }
    if (args.verb == "delete") {
        { CoutSilenceGuard silence(args.as_json); st = lt_job_delete(&jopts, &res); }
        return emit_job_result(args.as_json, st, res);
    }
    if (args.verb == "benchmark") {
        { CoutSilenceGuard silence(args.as_json); st = lt_job_benchmark(&jopts, &res); }
        return emit_job_result(args.as_json, st, res);
    }

    emit_error(args.as_json, LT_STATUS_INVALID_ARGUMENT, "unknown verb: " + args.verb);
    return 2;
}

int dispatch_command(const CliArgs& args) {
    if (args.show_help || args.verb == "help") {
        return handle_help(args);
    }
    if (args.verb == "version") {
        return handle_version(args);
    }
    if (args.verb == "capabilities") {
        return handle_capabilities(args);
    }
    if (args.verb == "inspect-data") {
        return handle_inspect_data(args);
    }

    lt_session_config scfg = lt_session_default_config();
    lt_session* session = nullptr;
    lt_status st = lt_session_create(&scfg, &session);
    if (st != LT_STATUS_OK) {
        emit_error(args.as_json, st, lt_last_error());
        return lt_exit_code_for_status(st);
    }

    const int exit_code = (args.verb == "inspect")
        ? handle_inspect(session, args)
        : handle_job_verb(args);

    lt_session_destroy(session);
    return exit_code;
}

}  // namespace localtune::cli
