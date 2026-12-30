// SPDX-License-Identifier: Apache-2.0
// Strict command-line argument parsing for the LocalTune CLI.
#include "cli_args.h"

#include <cctype>
#include <limits>
#include <string>

namespace localtune::cli {

namespace {

bool is_ascii_digit(char c) {
    return c >= '0' && c <= '9';
}

bool prescan_json_flag(int argc, char** argv, int start_index) {
    for (int i = start_index; i < argc; ++i) {
        if (std::string(argv[i]) == "--json") {
            return true;
        }
    }
    return false;
}

bool require_value(int& i, int argc, char** argv, std::string& out_value) {
    if (i + 1 >= argc) {
        return false;
    }
    out_value = argv[++i];
    return true;
}

ParseOutcome fail_arg(const std::string& message) {
    ParseOutcome outcome;
    outcome.ok = false;
    outcome.status = LT_STATUS_INVALID_ARGUMENT;
    outcome.error = message;
    return outcome;
}

}  // namespace

bool parse_u64_strict(const std::string& text, uint64_t& out) {
    if (text.empty()) {
        return false;
    }
    uint64_t value = 0u;
    constexpr uint64_t kMaxU64 = std::numeric_limits<uint64_t>::max();
    for (char c : text) {
        if (!is_ascii_digit(c)) {
            return false;
        }
        const uint64_t digit = static_cast<uint64_t>(c - '0');
        if (value > (kMaxU64 - digit) / 10u) {
            return false;
        }
        value = value * 10u + digit;
    }
    out = value;
    return true;
}

bool parse_i32_strict(const std::string& text, int32_t& out, int32_t min_val, int32_t max_val) {
    uint64_t v = 0u;
    if (!parse_u64_strict(text, v)) {
        return false;
    }
    if (max_val < 0 || v > static_cast<uint64_t>(max_val)) {
        return false;
    }
    const int64_t signed_v = static_cast<int64_t>(v);
    if (signed_v < static_cast<int64_t>(min_val)) {
        return false;
    }
    out = static_cast<int32_t>(signed_v);
    return true;
}

std::string normalize_objective(const std::string& raw) {
    std::string lower;
    lower.reserve(raw.size());
    for (unsigned char c : raw) {
        lower.push_back(static_cast<char>(std::tolower(c)));
    }
    if (lower == "sft" || lower == "sft_lora") {
        return "sft_lora";
    }
    if (lower == "dpo" || lower == "dpo_lora") {
        return "dpo_lora";
    }
    if (lower == "kto" || lower == "kto_lora") {
        return "kto_lora";
    }
    return "";
}

ParseOutcome parse_cli_args(int argc, char** argv, CliArgs& out) {
    out = CliArgs{};
    ParseOutcome outcome;

    if (argc < 2) {
        outcome.ok = false;
        outcome.missing_verb = true;
        outcome.status = LT_STATUS_INVALID_ARGUMENT;
        return outcome;
    }

    const std::string first = argv[1];
    out.as_json = prescan_json_flag(argc, argv, 2);

    if (first == "--help" || first == "-h" || first == "help") {
        out.verb = "help";
        out.show_help = true;
        for (int i = 2; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--json") {
                out.as_json = true;
            } else if (arg == "--help" || arg == "-h") {
                out.show_help = true;
            } else {
                return fail_arg("unknown or incomplete option: " + arg);
            }
        }
        return outcome;
    }

    out.verb = first;

    for (int i = 2; i < argc; ++i) {
        const std::string arg = argv[i];
        std::string val;
        if (arg == "--json") {
            out.as_json = true;
        } else if (arg == "--help" || arg == "-h") {
            out.show_help = true;
        } else if (arg == "--model") {
            if (!require_value(i, argc, argv, out.model_dir)) {
                return fail_arg("unknown or incomplete option: " + arg);
            }
        } else if (arg == "--data") {
            if (!require_value(i, argc, argv, out.data_path)) {
                return fail_arg("unknown or incomplete option: " + arg);
            }
        } else if (arg == "--config") {
            if (!require_value(i, argc, argv, out.config_path)) {
                return fail_arg("unknown or incomplete option: " + arg);
            }
        } else if (arg == "--job") {
            if (!require_value(i, argc, argv, out.job_dir)) {
                return fail_arg("unknown or incomplete option: " + arg);
            }
        } else if (arg == "--split") {
            if (!require_value(i, argc, argv, out.split)) {
                return fail_arg("unknown or incomplete option: " + arg);
            }
        } else if (arg == "--objective") {
            if (!require_value(i, argc, argv, val)) {
                return fail_arg("unknown or incomplete option: " + arg);
            }
            const std::string norm = normalize_objective(val);
            if (norm.empty()) {
                return fail_arg("--objective must be one of: sft, dpo, kto, sft_lora, dpo_lora, kto_lora");
            }
            out.objective = norm;
        } else if (arg == "--max-updates") {
            if (!require_value(i, argc, argv, val) || !parse_i32_strict(val, out.max_updates, 1)) {
                return fail_arg("--max-updates must be a positive integer");
            }
        } else if (arg == "--pause-after-update") {
            if (!require_value(i, argc, argv, val) || !parse_i32_strict(val, out.pause_after_update, 0)) {
                return fail_arg("--pause-after-update must be a non-negative integer");
            }
        } else if (arg == "--available-memory-bytes") {
            if (!require_value(i, argc, argv, val) || !parse_u64_strict(val, out.available_memory_bytes)) {
                return fail_arg("--available-memory-bytes must be unsigned integer");
            }
        } else if (arg == "--available-disk-bytes") {
            if (!require_value(i, argc, argv, val) || !parse_u64_strict(val, out.available_disk_bytes)) {
                return fail_arg("--available-disk-bytes must be unsigned integer");
            }
        } else if (arg == "--generation") {
            if (!require_value(i, argc, argv, val) || !parse_u64_strict(val, out.generation) || out.generation == 0u) {
                return fail_arg("--generation must be positive integer");
            }
        } else if (arg == "--confirm-synthetic") {
            out.confirm_synthetic = true;
        } else {
            return fail_arg("unknown or incomplete option: " + arg);
        }
    }

    return outcome;
}

}  // namespace localtune::cli
