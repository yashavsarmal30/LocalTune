// SPDX-License-Identifier: Apache-2.0
// Crash-safe versioned generation journal, atomic CURRENT pointer,
// integrity check, exact optimizer/adapter resume store, and rollback/erase.
#ifndef LOCALTUNE_RUNTIME_CHECKPOINT_JOURNAL_H
#define LOCALTUNE_RUNTIME_CHECKPOINT_JOURNAL_H

#include <cstdint>
#include <string>
#include <vector>

namespace localtune::runtime {

struct TensorSnapshot {
    std::string name;
    std::vector<int64_t> shape;
    std::vector<float> data;
};

struct AdamSlotSnapshot {
    std::string name;
    std::vector<float> m;
    std::vector<float> v;
};

struct JournalGeneration {
    uint64_t generation = 0;
    uint64_t parent_generation = 0;
    std::string schema = "localtune.journal.v1";
    std::string model_fingerprint;
    std::string objective;  // "sft_lora", "dpo_lora", "kto_lora"
    std::string lifecycle = "candidate";  // "paused", "candidate", "active", "rolled_back"
    uint64_t global_step = 0;
    uint64_t epoch = 0;
    uint64_t sampler_cursor = 0;
    uint64_t rng_seed = 42;
    uint64_t adam_step = 0;
    int32_t grad_accumulation_steps = 1;
    std::vector<size_t> sampler_order;
    bool has_eval_loss = false;
    double eval_loss = 0.0;
    std::vector<TensorSnapshot> adapter_tensors;
    std::vector<AdamSlotSnapshot> adam_slots;
};

struct JournalResult {
    bool ok = false;
    int status_code = 0;  // 0=ok, 1=invalid_arg, 5=data/corrupt, 6=io, 10=version_mismatch
    std::string error;    // sanitized error (never echoes private paths)
};

// Computes SHA-256 hex digest of raw bytes (pure C++, zero external libs).
std::string sha256_hex(const uint8_t* data, size_t size);
std::string sha256_hex(const std::string& text);

// Portable atomic file replace (Flush + MoveFileExW on Windows, fsync + rename on POSIX).
bool atomic_write_file(const std::string& path,
                       const uint8_t* data,
                       size_t size,
                       std::string& out_error);

class CheckpointJournal {
public:
    explicit CheckpointJournal(std::string job_dir);

    // Creates job directory if absent and removes orphan *.staging dirs.
    JournalResult initialize_and_recover(uint64_t& out_orphans_removed);

    // Writes a complete generation (tensors + optimizer + manifest + hash) and
    // atomically promotes the CURRENT pointer only after full validation.
    JournalResult commit_generation(const JournalGeneration& gen, bool promote_active = false);

    // Loads and verifies the CURRENT generation (rejects corruption/version mismatch).
    JournalResult load_current(JournalGeneration& out_gen,
                               const std::string& expected_model_fingerprint = "");

    // Loads and verifies a specific generation number.
    JournalResult load_generation(uint64_t generation,
                                  JournalGeneration& out_gen,
                                  const std::string& expected_model_fingerprint = "");

    // Atomically flips CURRENT to a verified candidate generation (records prior active for rollback).
    JournalResult activate_generation(uint64_t generation);

    // Atomically restores CURRENT to the prior active generation.
    JournalResult rollback();

    // Deletes the job directory and all derived generations (requires explicit confirmation).
    JournalResult erase(bool confirmed);

    bool has_current() const;
    uint64_t current_generation() const;
    uint64_t previous_active_generation() const;
    const std::string& job_dir() const noexcept { return job_dir_; }

private:
    std::string job_dir_;
};

}  // namespace localtune::runtime

#endif  // LOCALTUNE_RUNTIME_CHECKPOINT_JOURNAL_H
