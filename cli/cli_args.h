// SPDX-License-Identifier: Apache-2.0
// Strict command-line argument parsing for the LocalTune CLI.
#ifndef LOCALTUNE_CLI_ARGS_H
#define LOCALTUNE_CLI_ARGS_H

#include <localtune/localtune.h>

#include <cstdint>
#include <string>

namespace localtune::cli {

struct CliArgs {
    std::string verb;
    bool as_json = false;
    bool show_help = false;
    std::string model_dir;
    std::string data_path;
    std::string config_path;
    std::string job_dir;
    std::string split = "validation";
    std::string objective;
    int32_t max_updates = 2;
    int32_t pause_after_update = 0;
    uint64_t available_memory_bytes = 0u;
    uint64_t available_disk_bytes = 0u;
    uint64_t generation = 0u;
    bool confirm_synthetic = false;
};

struct ParseOutcome {
    bool ok = true;
    bool missing_verb = false;
    lt_status status = LT_STATUS_OK;
    std::string error;
};

bool parse_u64_strict(const std::string& text, uint64_t& out);
bool parse_i32_strict(const std::string& text, int32_t& out, int32_t min_val, int32_t max_val = 1000000);
std::string normalize_objective(const std::string& raw);
ParseOutcome parse_cli_args(int argc, char** argv, CliArgs& out);

}  // namespace localtune::cli

#endif  // LOCALTUNE_CLI_ARGS_H
