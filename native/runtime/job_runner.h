// SPDX-License-Identifier: Apache-2.0
// End-to-end offline job runner connecting budget admission, strict JSONL v1,
// SFT/DPO/KTO LoRA trainers, evaluation, crash-safe CheckpointJournal,
// rollback, erasure, and host benchmark output.
#ifndef LOCALTUNE_RUNTIME_JOB_RUNNER_H
#define LOCALTUNE_RUNTIME_JOB_RUNNER_H

#include "localtune/localtune.h"

#include <cstdint>
#include <string>

namespace localtune::runtime {

struct JobRunOptions {
    std::string model_dir;
    std::string data_path;
    std::string config_path;
    std::string job_dir;
    std::string split = "validation";
    int32_t max_updates = 2;
    int32_t pause_after_update = 0;  // 0 = run to completion
    uint64_t available_memory_bytes = 0;  // 0 = auto-query host OS
    uint64_t available_disk_bytes = 0;    // 0 = auto-query volume
    bool confirm_synthetic = false;
};

struct JobRunResult {
    lt_status status = LT_STATUS_OK;
    std::string error;
    std::string json;
};

// Queries current host available RAM and free disk bytes (portable Windows/POSIX).
uint64_t query_available_memory_bytes();
uint64_t query_available_disk_bytes(const std::string& path);

JobRunResult run_job_plan(const JobRunOptions& opts);
JobRunResult run_job_train(const JobRunOptions& opts, bool resume_existing);
JobRunResult run_job_evaluate(const JobRunOptions& opts);
JobRunResult run_job_activate(const JobRunOptions& opts, uint64_t generation);
JobRunResult run_job_rollback(const JobRunOptions& opts);
JobRunResult run_job_delete(const JobRunOptions& opts);
JobRunResult run_job_benchmark(const JobRunOptions& opts);

}  // namespace localtune::runtime

#endif  // LOCALTUNE_RUNTIME_JOB_RUNNER_H
