// SPDX-License-Identifier: Apache-2.0
// Output helpers and RAII stdout silencer for the LocalTune CLI.
#ifndef LOCALTUNE_CLI_OUTPUT_H
#define LOCALTUNE_CLI_OUTPUT_H

#include <localtune/localtune.h>

#include <ostream>
#include <streambuf>
#include <string>

namespace localtune::cli {

struct NullStreamBuf final : std::streambuf {
    int overflow(int c) override { return c; }
};

class CoutSilenceGuard {
public:
    explicit CoutSilenceGuard(bool active);
    ~CoutSilenceGuard();

    CoutSilenceGuard(const CoutSilenceGuard&) = delete;
    CoutSilenceGuard& operator=(const CoutSilenceGuard&) = delete;

private:
    std::streambuf* saved_ = nullptr;
    NullStreamBuf sink_;
};

std::string json_escape(const std::string& s);
void emit_error(bool as_json, lt_status status, const std::string& message);
int emit_job_result(bool as_json, lt_status st, lt_job_result* res);
void print_usage(std::ostream& out);
void print_usage();
void emit_help(bool as_json);

}  // namespace localtune::cli

#endif  // LOCALTUNE_CLI_OUTPUT_H
