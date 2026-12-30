// SPDX-License-Identifier: Apache-2.0
// Strict bounded UTF-8 JSONL v1 reader for SFT, DPO, and KTO datasets.

#include "jsonl_data.h"

#include "../third_party/nlohmann/json.hpp"

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <system_error>
#include <unordered_set>
#include <utility>
#include <vector>

namespace localtune::runtime {

namespace {

namespace fs = std::filesystem;
using json = nlohmann::json;

constexpr size_t kIoChunkBytes = 64u * 1024u;
constexpr size_t kInitialLineReserveBytes = 4096u;

std::string format_error_message(size_t row, std::string_view reason_code) {
    if (row == 0) {
        return "jsonl error [" + std::string(reason_code) + "]";
    }
    return "row " + std::to_string(row) + " [" + std::string(reason_code) + "]";
}

template <typename T>
ParseResult<T> make_error(size_t row, std::string_view reason_code) {
    ParseResult<T> res;
    res.ok = false;
    res.error_row = row;
    res.reason_code = std::string(reason_code);
    res.message = format_error_message(row, reason_code);
    return res;
}

struct ParseError {
    bool failed = false;
    size_t row = 0;
    const char* reason = "";
};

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
            if (i + 1 >= n) {
                return false;
            }
            const uint8_t b1 = bytes[i + 1];
            if ((b1 & 0xC0u) != 0x80u) {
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
            if (i + 2 >= n) {
                return false;
            }
            const uint8_t b1 = bytes[i + 1];
            const uint8_t b2 = bytes[i + 2];
            if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u) {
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
            if (i + 3 >= n) {
                return false;
            }
            const uint8_t b1 = bytes[i + 1];
            const uint8_t b2 = bytes[i + 2];
            const uint8_t b3 = bytes[i + 3];
            if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u || (b3 & 0xC0u) != 0x80u) {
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
    for (char c : s) {
        if (!std::isspace(static_cast<unsigned char>(c))) {
            return false;
        }
    }
    return true;
}

enum class FieldKind {
    String,
    CompletionString,
    BoolLabel,
};

struct FieldSpec {
    std::string_view name;
    FieldKind kind;
    uint8_t bit;
};

constexpr FieldSpec kSftFields[] = {
    {"id", FieldKind::String, 1u << 0},
    {"group", FieldKind::String, 1u << 1},
    {"prompt", FieldKind::String, 1u << 2},
    {"completion", FieldKind::CompletionString, 1u << 3},
};
constexpr uint8_t kSftRequiredMask = (1u << 4) - 1u;

constexpr FieldSpec kDpoFields[] = {
    {"id", FieldKind::String, 1u << 0},
    {"group", FieldKind::String, 1u << 1},
    {"prompt", FieldKind::String, 1u << 2},
    {"chosen", FieldKind::String, 1u << 3},
    {"rejected", FieldKind::String, 1u << 4},
};
constexpr uint8_t kDpoRequiredMask = (1u << 5) - 1u;

constexpr FieldSpec kKtoFields[] = {
    {"id", FieldKind::String, 1u << 0},
    {"group", FieldKind::String, 1u << 1},
    {"prompt", FieldKind::String, 1u << 2},
    {"completion", FieldKind::CompletionString, 1u << 3},
    {"desirable", FieldKind::BoolLabel, 1u << 4},
};
constexpr uint8_t kKtoRequiredMask = (1u << 5) - 1u;

class StrictFlatObjectSax final : public json::json_sax_t {
public:
    StrictFlatObjectSax(const FieldSpec* fields, size_t field_count, uint8_t required_mask)
        : fields_(fields), field_count_(field_count), required_mask_(required_mask) {
        values_.resize(field_count);
    }

    bool ok() const noexcept { return !has_error_ && finished_; }
    const char* reason_code() const noexcept { return reason_; }
    const std::vector<std::string>& string_values() const noexcept { return values_; }
    bool bool_value(size_t index) const noexcept { return bool_values_[index]; }

    bool null() override { return reject_scalar(); }

    bool boolean(bool val) override {
        if (depth_ != 1 || current_index_ >= field_count_) {
            return set_error("TYPE_ERROR");
        }
        if (fields_[current_index_].kind == FieldKind::BoolLabel) {
            bool_values_[current_index_] = val;
            current_index_ = field_count_;
            return true;
        }
        return set_error("TYPE_ERROR");
    }

    bool number_integer(number_integer_t) override { return reject_scalar(); }
    bool number_unsigned(number_unsigned_t) override { return reject_scalar(); }
    bool number_float(number_float_t, const string_t&) override { return reject_scalar(); }

    bool string(string_t& val) override {
        if (depth_ != 1 || current_index_ >= field_count_) {
            return set_error("TYPE_ERROR");
        }
        const FieldSpec& spec = fields_[current_index_];
        if (spec.kind == FieldKind::BoolLabel) {
            return set_error("LABEL_TYPE");
        }
        if (is_blank_ascii(val)) {
            return set_error(spec.kind == FieldKind::CompletionString ? "EMPTY_COMPLETION"
                                                                      : "EMPTY_FIELD");
        }
        values_[current_index_] = std::move(val);
        current_index_ = field_count_;
        return true;
    }

    bool binary(binary_t&) override { return reject_scalar(); }

    bool start_object(std::size_t) override {
        if (depth_ == 0) {
            depth_ = 1;
            return true;
        }
        return set_error("EXCESS_DEPTH");
    }

    bool key(string_t& val) override {
        if (depth_ != 1) {
            return set_error("EXCESS_DEPTH");
        }
        size_t idx = field_count_;
        for (size_t i = 0; i < field_count_; ++i) {
            if (fields_[i].name == val) {
                idx = i;
                break;
            }
        }
        if (idx == field_count_) {
            return set_error("UNKNOWN_KEY");
        }
        if ((seen_mask_ & fields_[idx].bit) != 0u) {
            return set_error("DUPLICATE_KEY");
        }
        seen_mask_ |= fields_[idx].bit;
        current_index_ = idx;
        return true;
    }

    bool end_object() override {
        if (depth_ != 1) {
            return set_error("INVALID_JSON");
        }
        depth_ = 0;
        if (seen_mask_ != required_mask_) {
            return set_error("MISSING_KEY");
        }
        finished_ = true;
        return true;
    }

    bool start_array(std::size_t) override {
        if (depth_ == 0) {
            return set_error("TYPE_ERROR");
        }
        return set_error("EXCESS_DEPTH");
    }

    bool end_array() override { return set_error("EXCESS_DEPTH"); }

    bool parse_error(std::size_t, const std::string&, const json::exception&) override {
        return set_error("INVALID_JSON");
    }

private:
    bool reject_scalar() {
        if (depth_ != 1 || current_index_ >= field_count_) {
            return set_error("TYPE_ERROR");
        }
        if (fields_[current_index_].kind == FieldKind::BoolLabel) {
            return set_error("LABEL_TYPE");
        }
        return set_error("TYPE_ERROR");
    }

    bool set_error(const char* code) {
        if (!has_error_) {
            has_error_ = true;
            reason_ = code;
        }
        return false;
    }

    const FieldSpec* fields_;
    size_t field_count_;
    uint8_t required_mask_;
    size_t depth_ = 0;
    uint8_t seen_mask_ = 0;
    size_t current_index_ = field_count_;
    bool finished_ = false;
    bool has_error_ = false;
    const char* reason_ = "INVALID_JSON";
    std::vector<std::string> values_;
    bool bool_values_[8] = {false, false, false, false, false, false, false, false};
};

struct SftSchema {
    using Record = SftRecord;
    static constexpr const FieldSpec* kFields = kSftFields;
    static constexpr size_t kFieldCount = sizeof(kSftFields) / sizeof(kSftFields[0]);
    static constexpr uint8_t kRequiredMask = kSftRequiredMask;

    static const char* build_record(const StrictFlatObjectSax& sax, Record& out) {
        const auto& v = sax.string_values();
        out.id = v[0];
        out.group = v[1];
        out.prompt = v[2];
        out.completion = v[3];
        return nullptr;
    }
};

struct DpoSchema {
    using Record = DpoRecord;
    static constexpr const FieldSpec* kFields = kDpoFields;
    static constexpr size_t kFieldCount = sizeof(kDpoFields) / sizeof(kDpoFields[0]);
    static constexpr uint8_t kRequiredMask = kDpoRequiredMask;

    static const char* build_record(const StrictFlatObjectSax& sax, Record& out) {
        const auto& v = sax.string_values();
        if (v[3] == v[4]) {
            return "IDENTICAL_PAIR";
        }
        out.id = v[0];
        out.group = v[1];
        out.prompt = v[2];
        out.chosen = v[3];
        out.rejected = v[4];
        return nullptr;
    }
};

struct KtoSchema {
    using Record = KtoRecord;
    static constexpr const FieldSpec* kFields = kKtoFields;
    static constexpr size_t kFieldCount = sizeof(kKtoFields) / sizeof(kKtoFields[0]);
    static constexpr uint8_t kRequiredMask = kKtoRequiredMask;

    static const char* build_record(const StrictFlatObjectSax& sax, Record& out) {
        const auto& v = sax.string_values();
        out.id = v[0];
        out.group = v[1];
        out.prompt = v[2];
        out.completion = v[3];
        out.desirable = sax.bool_value(4);
        return nullptr;
    }
};

template <typename Schema>
class StreamingJsonlParser {
public:
    using Record = typename Schema::Record;

    explicit StreamingJsonlParser(size_t max_record_bytes)
        : max_record_bytes_(max_record_bytes) {
        line_.reserve(std::min(max_record_bytes_, kInitialLineReserveBytes));
    }

    bool feed(std::string_view chunk) {
        size_t pos = 0;
        while (pos < chunk.size()) {
            const size_t eol = chunk.find_first_of("\r\n", pos);
            const size_t end = (eol == std::string_view::npos) ? chunk.size() : eol;
            if (end > pos) {
                if (pending_cr_) {
                    if (!append_char('\r')) {
                        return false;
                    }
                    pending_cr_ = false;
                }
                const size_t run_len = end - pos;
                if (run_len > max_record_bytes_ - line_.size()) {
                    return fail(current_row_, "SIZE_LIMIT");
                }
                line_.append(chunk.data() + pos, run_len);
                pos = end;
            }
            if (pos >= chunk.size()) {
                break;
            }
            const char c = chunk[pos++];
            if (c == '\r') {
                if (pending_cr_) {
                    if (!append_char('\r')) {
                        return false;
                    }
                }
                pending_cr_ = true;
            } else {  // '\n'
                pending_cr_ = false;
                if (!emit_line()) {
                    return false;
                }
            }
        }
        return true;
    }

    ParseResult<Record> finish() {
        if (err_.failed) {
            return make_error<Record>(err_.row, err_.reason);
        }
        if (pending_cr_) {
            if (!append_char('\r')) {
                return make_error<Record>(err_.row, err_.reason);
            }
            pending_cr_ = false;
        }
        if (!line_.empty()) {
            if (!emit_line()) {
                return make_error<Record>(err_.row, err_.reason);
            }
        }
        if (records_.empty()) {
            return make_error<Record>(0, "EMPTY_DATASET");
        }
        ParseResult<Record> res;
        res.ok = true;
        res.records = std::move(records_);
        return res;
    }

private:
    bool append_char(char c) {
        if (line_.size() >= max_record_bytes_) {
            return fail(current_row_, "SIZE_LIMIT");
        }
        line_.push_back(c);
        return true;
    }

    bool emit_line() {
        const size_t row = current_row_++;
        if (line_.empty()) {
            return true;
        }
        const bool ok = parse_line(row, line_);
        line_.clear();
        return ok;
    }

    bool parse_line(size_t row, std::string_view line) {
        if (!is_valid_utf8(line)) {
            return fail(row, "INVALID_UTF8");
        }
        StrictFlatObjectSax sax(Schema::kFields, Schema::kFieldCount, Schema::kRequiredMask);
        const bool parsed = json::sax_parse(
            line.begin(), line.end(), &sax, json::input_format_t::json, true, false);
        if (!parsed || !sax.ok()) {
            const char* code = sax.ok() ? "INVALID_JSON" : sax.reason_code();
            return fail(row, code);
        }
        Record rec{};
        if (const char* build_err = Schema::build_record(sax, rec)) {
            return fail(row, build_err);
        }
        if (!seen_ids_.insert(rec.id).second) {
            return fail(row, "DUPLICATE_ID");
        }
        records_.push_back(std::move(rec));
        return true;
    }

    bool fail(size_t row, const char* code) {
        err_.failed = true;
        err_.row = row;
        err_.reason = code;
        return false;
    }

    size_t max_record_bytes_;
    std::string line_;
    bool pending_cr_ = false;
    size_t current_row_ = 1;
    std::unordered_set<std::string> seen_ids_;
    std::vector<Record> records_;
    ParseError err_;
};

template <typename Schema>
ParseResult<typename Schema::Record> parse_text_impl(std::string_view text,
                                                     size_t max_file_bytes,
                                                     size_t max_record_bytes) {
    using Record = typename Schema::Record;
    try {
        if (text.size() > max_file_bytes) {
            return make_error<Record>(0, "SIZE_LIMIT");
        }
        if (text.empty()) {
            return make_error<Record>(0, "EMPTY_DATASET");
        }
        StreamingJsonlParser<Schema> parser(max_record_bytes);
        parser.feed(text);
        return parser.finish();
    } catch (...) {
        return make_error<Record>(0, "IO_ERROR");
    }
}

template <typename Schema>
ParseResult<typename Schema::Record> parse_file_impl(const std::string& path,
                                                     size_t max_file_bytes,
                                                     size_t max_record_bytes) {
    using Record = typename Schema::Record;
    try {
        if (path.empty()) {
            return make_error<Record>(0, "IO_ERROR");
        }
        const fs::path fs_path(path);
        std::error_code ec;
        const fs::file_status st = fs::symlink_status(fs_path, ec);
        if (ec || st.type() == fs::file_type::not_found) {
            return make_error<Record>(0, "IO_ERROR");
        }
        if (st.type() == fs::file_type::symlink || st.type() != fs::file_type::regular) {
            return make_error<Record>(0, "IO_ERROR");
        }
        const uint64_t expected_size = fs::file_size(fs_path, ec);
        if (ec) {
            return make_error<Record>(0, "IO_ERROR");
        }
        if (expected_size == 0) {
            return make_error<Record>(0, "EMPTY_DATASET");
        }
        if (expected_size > static_cast<uint64_t>(max_file_bytes)) {
            return make_error<Record>(0, "SIZE_LIMIT");
        }

        std::ifstream input(fs_path, std::ios::binary);
        if (!input.is_open()) {
            return make_error<Record>(0, "IO_ERROR");
        }

        StreamingJsonlParser<Schema> parser(max_record_bytes);
        std::vector<char> chunk(kIoChunkBytes);
        uint64_t total_read = 0;

        while (input) {
            input.read(chunk.data(), static_cast<std::streamsize>(chunk.size()));
            const std::streamsize got = input.gcount();
            if (got < 0) {
                return make_error<Record>(0, "IO_ERROR");
            }
            if (got > 0) {
                const uint64_t count = static_cast<uint64_t>(got);
                if (count > static_cast<uint64_t>(max_file_bytes) - total_read) {
                    return make_error<Record>(0, "SIZE_LIMIT");
                }
                total_read += count;
                if (!parser.feed(std::string_view(chunk.data(), static_cast<size_t>(got)))) {
                    return parser.finish();
                }
            }
            if (input.bad()) {
                return make_error<Record>(0, "IO_ERROR");
            }
            if (input.eof()) {
                break;
            }
            if (input.fail()) {
                return make_error<Record>(0, "IO_ERROR");
            }
        }
        input.close();
        if (total_read != expected_size) {
            return make_error<Record>(0, "IO_ERROR");
        }
        return parser.finish();
    } catch (...) {
        return make_error<Record>(0, "IO_ERROR");
    }
}

}  // namespace

ParseResult<SftRecord> parse_sft_jsonl_file(const std::string& path,
                                            size_t max_file_bytes,
                                            size_t max_record_bytes) {
    return parse_file_impl<SftSchema>(path, max_file_bytes, max_record_bytes);
}

ParseResult<DpoRecord> parse_dpo_jsonl_file(const std::string& path,
                                            size_t max_file_bytes,
                                            size_t max_record_bytes) {
    return parse_file_impl<DpoSchema>(path, max_file_bytes, max_record_bytes);
}

ParseResult<KtoRecord> parse_kto_jsonl_file(const std::string& path,
                                            size_t max_file_bytes,
                                            size_t max_record_bytes) {
    return parse_file_impl<KtoSchema>(path, max_file_bytes, max_record_bytes);
}

ParseResult<SftRecord> parse_sft_jsonl_text(std::string_view text,
                                            size_t max_file_bytes,
                                            size_t max_record_bytes) {
    return parse_text_impl<SftSchema>(text, max_file_bytes, max_record_bytes);
}

ParseResult<DpoRecord> parse_dpo_jsonl_text(std::string_view text,
                                            size_t max_file_bytes,
                                            size_t max_record_bytes) {
    return parse_text_impl<DpoSchema>(text, max_file_bytes, max_record_bytes);
}

ParseResult<KtoRecord> parse_kto_jsonl_text(std::string_view text,
                                            size_t max_file_bytes,
                                            size_t max_record_bytes) {
    return parse_text_impl<KtoSchema>(text, max_file_bytes, max_record_bytes);
}

bool check_no_group_overlap(const std::vector<std::string>& a_groups,
                            const std::vector<std::string>& b_groups) {
    const auto& smaller = (a_groups.size() <= b_groups.size()) ? a_groups : b_groups;
    const auto& larger = (a_groups.size() <= b_groups.size()) ? b_groups : a_groups;
    if (smaller.empty() || larger.empty()) {
        return true;
    }
    std::unordered_set<std::string_view> seen;
    seen.reserve(smaller.size());
    for (const std::string& g : smaller) {
        seen.emplace(g);
    }
    for (const std::string& g : larger) {
        if (seen.find(g) != seen.end()) {
            return false;
        }
    }
    return true;
}

}  // namespace localtune::runtime
