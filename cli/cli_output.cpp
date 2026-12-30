// SPDX-License-Identifier: Apache-2.0
// Output helpers and RAII stdout silencer for the LocalTune CLI.
#include "cli_output.h"

#include <iostream>
#include <string>

namespace localtune::cli {

CoutSilenceGuard::CoutSilenceGuard(bool active) {
    if (active) {
        saved_ = std::cout.rdbuf(&sink_);
    }
}

CoutSilenceGuard::~CoutSilenceGuard() {
    if (saved_) {
        std::cout.rdbuf(saved_);
    }
}

std::string json_escape(const std::string& s) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out;
    out.reserve(s.size() + 4u);
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20u) {
                    out += "\\u00";
                    out.push_back(kHex[(c >> 4u) & 0x0Fu]);
                    out.push_back(kHex[c & 0x0Fu]);
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

void emit_error(bool as_json, lt_status status, const std::string& message) {
    if (as_json) {
        std::cout << "{\n"
                  << "  \"schema\": \"localtune.cli.v1\",\n"
                  << "  \"status\": \"error\",\n"
                  << "  \"code\": \"" << lt_status_string(status) << "\",\n"
                  << "  \"exit_code\": " << lt_exit_code_for_status(status) << ",\n"
                  << "  \"message\": \"" << json_escape(message) << "\"\n"
                  << "}\n";
    } else {
        std::cerr << "error [" << lt_status_string(status) << "]: " << message << "\n";
    }
}

int emit_job_result(bool as_json, lt_status st, lt_job_result* res) {
    if (!res) {
        emit_error(as_json, st, lt_last_error());
        return lt_exit_code_for_status(st);
    }
    const char* json = lt_job_result_json(res);
    if (as_json || st == LT_STATUS_OK) {
        std::cout << json << "\n";
    } else {
        std::cerr << "error [" << lt_status_string(st) << "]: " << lt_job_result_error(res) << "\n";
    }
    lt_job_result_free(res);
    return lt_exit_code_for_status(st);
}

void print_usage(std::ostream& out) {
    out << "Usage: localtune <verb> [options]\n"
        << "Verbs: help | version | capabilities | inspect | inspect-data | plan | train | resume | "
        << "evaluate | activate | rollback | delete | benchmark\n"
        << "Options:\n"
        << "  --json                        Emit machine-readable JSON output\n"
        << "  --model <dir>                 Local pretrained model directory\n"
        << "  --data <path>                 Local JSONL dataset file\n"
        << "  --config <path>               Local JSON plan/training config file\n"
        << "  --job <dir>                   Local durable job directory\n"
        << "  --split <name>                Evaluation split (default: validation)\n"
        << "  --objective <name>            Dataset objective: sft|dpo|kto (or *_lora)\n"
        << "  --max-updates <n>             Max optimizer updates (1..1000000)\n"
        << "  --pause-after-update <n>      Pause cleanly after N updates (0=disabled)\n"
        << "  --available-memory-bytes <n>  Explicit memory budget override\n"
        << "  --available-disk-bytes <n>    Explicit disk budget override\n"
        << "  --generation <n>              Target generation for activate\n"
        << "  --confirm-synthetic           Required safety flag for delete\n"
        << "  --help, -h                    Show usage information\n";
}

void print_usage() {
    print_usage(std::cerr);
}

void emit_help(bool as_json) {
    if (as_json) {
        std::cout << "{\n"
                  << "  \"schema\": \"localtune.cli.v1\",\n"
                  << "  \"status\": \"ok\",\n"
                  << "  \"verbs\": [\n"
                  << "    \"help\",\n"
                  << "    \"version\",\n"
                  << "    \"capabilities\",\n"
                  << "    \"inspect\",\n"
                  << "    \"inspect-data\",\n"
                  << "    \"plan\",\n"
                  << "    \"train\",\n"
                  << "    \"resume\",\n"
                  << "    \"evaluate\",\n"
                  << "    \"activate\",\n"
                  << "    \"rollback\",\n"
                  << "    \"delete\",\n"
                  << "    \"benchmark\"\n"
                  << "  ]\n"
                  << "}\n";
    } else {
        print_usage(std::cout);
    }
}

}  // namespace localtune::cli
