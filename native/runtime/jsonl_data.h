// SPDX-License-Identifier: Apache-2.0
// Strict bounded UTF-8 JSONL v1 reader for SFT, DPO, and KTO datasets.
#ifndef LOCALTUNE_RUNTIME_JSONL_DATA_H
#define LOCALTUNE_RUNTIME_JSONL_DATA_H

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

namespace localtune::runtime {

constexpr size_t kDefaultMaxJsonlFileBytes = 64u * 1024u * 1024u;
constexpr size_t kDefaultMaxJsonlRecordBytes = 64u * 1024u;

struct SftRecord {
    std::string id;
    std::string group;
    std::string prompt;
    std::string completion;
};

struct DpoRecord {
    std::string id;
    std::string group;
    std::string prompt;
    std::string chosen;
    std::string rejected;
};

struct KtoRecord {
    std::string id;
    std::string group;
    std::string prompt;
    std::string completion;
    bool desirable = false;
};

template <typename T>
struct ParseResult {
    bool ok = false;
    std::vector<T> records;
    size_t error_row = 0;  // 1-based row number, or 0 for file/dataset-level errors.
    std::string reason_code;
    // Sanitized diagnostic containing only row number and reason code (never record text or paths).
    std::string message;
};

ParseResult<SftRecord> parse_sft_jsonl_file(
    const std::string& path,
    size_t max_file_bytes = kDefaultMaxJsonlFileBytes,
    size_t max_record_bytes = kDefaultMaxJsonlRecordBytes);

ParseResult<DpoRecord> parse_dpo_jsonl_file(
    const std::string& path,
    size_t max_file_bytes = kDefaultMaxJsonlFileBytes,
    size_t max_record_bytes = kDefaultMaxJsonlRecordBytes);

ParseResult<KtoRecord> parse_kto_jsonl_file(
    const std::string& path,
    size_t max_file_bytes = kDefaultMaxJsonlFileBytes,
    size_t max_record_bytes = kDefaultMaxJsonlRecordBytes);

ParseResult<SftRecord> parse_sft_jsonl_text(
    std::string_view text,
    size_t max_file_bytes = kDefaultMaxJsonlFileBytes,
    size_t max_record_bytes = kDefaultMaxJsonlRecordBytes);

ParseResult<DpoRecord> parse_dpo_jsonl_text(
    std::string_view text,
    size_t max_file_bytes = kDefaultMaxJsonlFileBytes,
    size_t max_record_bytes = kDefaultMaxJsonlRecordBytes);

ParseResult<KtoRecord> parse_kto_jsonl_text(
    std::string_view text,
    size_t max_file_bytes = kDefaultMaxJsonlFileBytes,
    size_t max_record_bytes = kDefaultMaxJsonlRecordBytes);

// Returns true when a_groups and b_groups are disjoint (no shared group id).
bool check_no_group_overlap(const std::vector<std::string>& a_groups,
                            const std::vector<std::string>& b_groups);

}  // namespace localtune::runtime

#endif  // LOCALTUNE_RUNTIME_JSONL_DATA_H
