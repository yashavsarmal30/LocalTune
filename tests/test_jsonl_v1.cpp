// SPDX-License-Identifier: Apache-2.0
// Unit tests for strict bounded UTF-8 JSONL v1 reader (SFT, DPO, KTO).

#include "runtime/jsonl_data.h"
#include "third_party/nlohmann/json.hpp"

#include <chrono>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

namespace {

namespace fs = std::filesystem;
namespace rt = localtune::runtime;
using json = nlohmann::json;

int g_checks = 0;

void require(bool ok, const std::string& msg) {
    ++g_checks;
    if (!ok) {
        throw std::runtime_error("FAILED: " + msg);
    }
}

template <typename T>
void require_error(const rt::ParseResult<T>& res,
                   size_t expected_row,
                   std::string_view expected_code,
                   const std::string& label,
                   std::string_view canary = {}) {
    require(!res.ok, label + ": expected failure");
    require(res.error_row == expected_row,
            label + ": expected row " + std::to_string(expected_row) + ", got " +
                std::to_string(res.error_row));
    require(res.reason_code == expected_code,
            label + ": expected code " + std::string(expected_code) + ", got " + res.reason_code);
    require(!res.message.empty(), label + ": error message must be non-empty");
    require(res.message.find(expected_code) != std::string::npos,
            label + ": error message must include reason code");
    if (expected_row > 0) {
        require(res.message.find(std::to_string(expected_row)) != std::string::npos,
                label + ": error message must include row number");
    }
    if (!canary.empty()) {
        require(res.message.find(canary) == std::string::npos,
                label + ": error message leaked canary text");
    }
}

struct TempDirGuard {
    fs::path dir;
    explicit TempDirGuard(const std::string& tag) {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        dir = fs::temp_directory_path() / ("localtune_jsonl_test_" + tag + "_" + std::to_string(stamp));
        fs::create_directories(dir);
    }
    ~TempDirGuard() {
        std::error_code ec;
        fs::remove_all(dir, ec);
    }
};

void write_bytes(const fs::path& p, std::string_view data) {
    std::ofstream out(p, std::ios::binary | std::ios::trunc);
    require(out.is_open(), "unable to create temp fixture");
    out.write(data.data(), static_cast<std::streamsize>(data.size()));
    out.close();
    require(out.good(), "unable to write temp fixture");
}

void run_inline_tests() {
    // 1. Valid SFT, DPO, KTO including multi-byte UTF-8 and preserved internal whitespace.
    {
        const std::string sft_text =
            "{\"id\":\"s1\",\"group\":\"g1\",\"prompt\":\"caf\xC3\xA9 \\n \xE6\x97\xA5\xE6\x9C\xAC\xE8\xAA\x9E\","
            "\"completion\":\" ok \xF0\x9F\x9A\x80 \"}\n";
        const auto res = rt::parse_sft_jsonl_text(sft_text);
        require(res.ok && res.records.size() == 1, "valid SFT UTF-8 parse");
        require(res.records[0].id == "s1", "SFT id");
        require(res.records[0].group == "g1", "SFT group");
        require(res.records[0].prompt == "caf\xC3\xA9 \n \xE6\x97\xA5\xE6\x9C\xAC\xE8\xAA\x9E",
                "SFT prompt preserved");
        require(res.records[0].completion == " ok \xF0\x9F\x9A\x80 ", "SFT completion preserved");
    }
    {
        const std::string dpo_text =
            "{\"id\":\"d1\",\"group\":\"g1\",\"prompt\":\"p\",\"chosen\":\"good\",\"rejected\":\"bad\"}\n";
        const auto res = rt::parse_dpo_jsonl_text(dpo_text);
        require(res.ok && res.records.size() == 1, "valid DPO parse");
        require(res.records[0].chosen == "good" && res.records[0].rejected == "bad",
                "DPO fields");
    }
    {
        const std::string kto_text =
            "{\"id\":\"k1\",\"group\":\"g1\",\"prompt\":\"p\",\"completion\":\"c\",\"desirable\":true}\n"
            "{\"id\":\"k2\",\"group\":\"g2\",\"prompt\":\"p\",\"completion\":\"c\",\"desirable\":false}\n";
        const auto res = rt::parse_kto_jsonl_text(kto_text);
        require(res.ok && res.records.size() == 2, "valid KTO parse");
        require(res.records[0].desirable && !res.records[1].desirable, "KTO bool values");
    }

    // 2. Duplicate JSON key (literal and Unicode-escaped).
    {
        const std::string canary = "CANARY_DUP_98a7b6";
        const std::string dup =
            "{\"id\":\"1\",\"id\":\"2\",\"group\":\"g\",\"prompt\":\"" + canary +
            "\",\"completion\":\"ok\"}\n";
        require_error(rt::parse_sft_jsonl_text(dup), 1, "DUPLICATE_KEY", "literal duplicate key",
                      canary);

        const std::string dup_esc =
            "{\"id\":\"1\",\"\\u0069d\":\"2\",\"group\":\"g\",\"prompt\":\"" + canary +
            "\",\"completion\":\"ok\"}\n";
        require_error(rt::parse_sft_jsonl_text(dup_esc), 1, "DUPLICATE_KEY",
                      "escaped duplicate key", canary);
    }

    // 3. Unknown key and canary non-leakage on key name.
    {
        const std::string key_canary = "CANARY_KEY_77d1e2";
        const std::string txt =
            "{\"id\":\"1\",\"group\":\"g\",\"prompt\":\"p\",\"completion\":\"c\",\"" +
            key_canary + "\":\"x\"}\n";
        require_error(rt::parse_sft_jsonl_text(txt), 1, "UNKNOWN_KEY", "unknown key", key_canary);
    }

    // 4. Missing key and empty object.
    {
        const std::string missing =
            "{\"id\":\"1\",\"group\":\"g\",\"prompt\":\"p\"}\n";
        require_error(rt::parse_sft_jsonl_text(missing), 1, "MISSING_KEY", "missing completion");
        require_error(rt::parse_dpo_jsonl_text("{}\n"), 1, "MISSING_KEY", "empty object DPO");
        require_error(rt::parse_kto_jsonl_text(
                          "{\"id\":\"1\",\"group\":\"g\",\"prompt\":\"p\",\"completion\":\"c\"}\n"),
                      1, "MISSING_KEY", "missing desirable");
    }

    // 5. Invalid UTF-8 sequences (including row 2 detection).
    {
        const std::string ok_row =
            "{\"id\":\"1\",\"group\":\"g\",\"prompt\":\"p\",\"completion\":\"c\"}\n";
        require_error(rt::parse_sft_jsonl_text(ok_row + std::string("{\"id\":\"2\",\"group\":\"g\","
                                                                    "\"prompt\":\"\x80\",\"completion\":\"c\"}\n")),
                      2, "INVALID_UTF8", "lone continuation byte");
        require_error(rt::parse_sft_jsonl_text(std::string("{\"id\":\"1\",\"group\":\"g\","
                                                           "\"prompt\":\"\xC0\xAF\",\"completion\":\"c\"}\n")),
                      1, "INVALID_UTF8", "overlong 2-byte UTF-8");
        require_error(rt::parse_sft_jsonl_text(std::string("{\"id\":\"1\",\"group\":\"g\","
                                                           "\"prompt\":\"\xED\xA0\x80\",\"completion\":\"c\"}\n")),
                      1, "INVALID_UTF8", "UTF-8 surrogate");
        require_error(rt::parse_sft_jsonl_text(std::string("{\"id\":\"1\",\"group\":\"g\","
                                                           "\"prompt\":\"\xE2\x82\",\"completion\":\"c\"}\n")),
                      1, "INVALID_UTF8", "truncated 3-byte UTF-8");
        require_error(rt::parse_sft_jsonl_text(std::string("{\"id\":\"1\",\"group\":\"g\","
                                                           "\"prompt\":\"\xFF\",\"completion\":\"c\"}\n")),
                      1, "INVALID_UTF8", "0xFF byte");
    }

    // 6. Invalid JSON, trailing garbage, bare CR, lone UTF-16 surrogate, canary non-leakage.
    {
        const std::string canary = "CANARY_BADJSON_5512ab";
        require_error(rt::parse_sft_jsonl_text("{\"id\":\"1\",\"prompt\":\"" + canary + "\n"),
                      1, "INVALID_JSON", "truncated JSON", canary);
        require_error(rt::parse_sft_jsonl_text(
                          "{\"id\":\"1\",\"group\":\"g\",\"prompt\":\"p\",\"completion\":\"c\"} " +
                          canary + "\n"),
                      1, "INVALID_JSON", "trailing garbage", canary);
        require_error(rt::parse_sft_jsonl_text(
                          "{\"id\":\"1\",\"group\":\"g\",\"prompt\":\"a\rb\",\"completion\":\"c\"}\n"),
                      1, "INVALID_JSON", "bare CR in JSON string");
        require_error(rt::parse_sft_jsonl_text(
                          "{\"id\":\"1\",\"group\":\"g\",\"prompt\":\"\\uD800\",\"completion\":\"c\"}\n"),
                      1, "INVALID_JSON", "lone UTF-16 surrogate");
    }

    // 7. Type errors.
    {
        require_error(rt::parse_sft_jsonl_text("[]\n"), 1, "TYPE_ERROR", "root array");
        require_error(rt::parse_sft_jsonl_text("\"hello\"\n"), 1, "TYPE_ERROR", "root string");
        require_error(rt::parse_sft_jsonl_text(
                          "{\"id\":123,\"group\":\"g\",\"prompt\":\"p\",\"completion\":\"c\"}\n"),
                      1, "TYPE_ERROR", "integer id");
        require_error(rt::parse_sft_jsonl_text(
                          "{\"id\":\"1\",\"group\":null,\"prompt\":\"p\",\"completion\":\"c\"}\n"),
                      1, "TYPE_ERROR", "null group");
        require_error(rt::parse_dpo_jsonl_text(
                          "{\"id\":\"1\",\"group\":\"g\",\"prompt\":true,\"chosen\":\"a\",\"rejected\":\"b\"}\n"),
                      1, "TYPE_ERROR", "bool prompt");
    }

    // 8. KTO label type errors (LABEL_TYPE).
    {
        const std::string canary = "CANARY_LABEL_33cc44";
        require_error(rt::parse_kto_jsonl_text(
                          "{\"id\":\"1\",\"group\":\"g\",\"prompt\":\"" + canary +
                          "\",\"completion\":\"c\",\"desirable\":\"true\"}\n"),
                      1, "LABEL_TYPE", "KTO string true", canary);
        require_error(rt::parse_kto_jsonl_text(
                          "{\"id\":\"1\",\"group\":\"g\",\"prompt\":\"p\",\"completion\":\"c\",\"desirable\":\"false\"}\n"),
                      1, "LABEL_TYPE", "KTO string false");
        require_error(rt::parse_kto_jsonl_text(
                          "{\"id\":\"1\",\"group\":\"g\",\"prompt\":\"p\",\"completion\":\"c\",\"desirable\":1}\n"),
                      1, "LABEL_TYPE", "KTO int 1");
        require_error(rt::parse_kto_jsonl_text(
                          "{\"id\":\"1\",\"group\":\"g\",\"prompt\":\"p\",\"completion\":\"c\",\"desirable\":0}\n"),
                      1, "LABEL_TYPE", "KTO int 0");
        require_error(rt::parse_kto_jsonl_text(
                          "{\"id\":\"1\",\"group\":\"g\",\"prompt\":\"p\",\"completion\":\"c\",\"desirable\":null}\n"),
                      1, "LABEL_TYPE", "KTO null label");
    }

    // 9. Empty completion vs empty non-completion fields.
    {
        const std::string canary = "CANARY_EMPTY_112233";
        require_error(rt::parse_sft_jsonl_text(
                          "{\"id\":\"1\",\"group\":\"g\",\"prompt\":\"" + canary +
                          "\",\"completion\":\"\"}\n"),
                      1, "EMPTY_COMPLETION", "SFT empty completion", canary);
        require_error(rt::parse_sft_jsonl_text(
                          "{\"id\":\"1\",\"group\":\"g\",\"prompt\":\"p\",\"completion\":\"  \\t \"}\n"),
                      1, "EMPTY_COMPLETION", "SFT whitespace completion");
        require_error(rt::parse_kto_jsonl_text(
                          "{\"id\":\"1\",\"group\":\"g\",\"prompt\":\"p\",\"completion\":\"\",\"desirable\":true}\n"),
                      1, "EMPTY_COMPLETION", "KTO empty completion");
        require_error(rt::parse_sft_jsonl_text(
                          "{\"id\":\"   \",\"group\":\"g\",\"prompt\":\"p\",\"completion\":\"c\"}\n"),
                      1, "EMPTY_FIELD", "whitespace id");
        require_error(rt::parse_dpo_jsonl_text(
                          "{\"id\":\"1\",\"group\":\"g\",\"prompt\":\"p\",\"chosen\":\"  \",\"rejected\":\"b\"}\n"),
                      1, "EMPTY_FIELD", "whitespace chosen");
        require_error(rt::parse_dpo_jsonl_text(
                          "{\"id\":\"1\",\"group\":\"g\",\"prompt\":\"p\",\"chosen\":\"\",\"rejected\":\"\"}\n"),
                      1, "EMPTY_FIELD", "both empty chosen/rejected");
    }

    // 10. Identical DPO pair.
    {
        const std::string canary = "CANARY_PAIR_8899aa";
        require_error(rt::parse_dpo_jsonl_text(
                          "{\"id\":\"1\",\"group\":\"g\",\"prompt\":\"p\",\"chosen\":\"" + canary +
                          "\",\"rejected\":\"" + canary + "\"}\n"),
                      1, "IDENTICAL_PAIR", "identical DPO pair", canary);
    }

    // 11. Excess nesting depth.
    {
        require_error(rt::parse_sft_jsonl_text(
                          "{\"id\":\"1\",\"group\":\"g\",\"prompt\":{\"nested\":1},\"completion\":\"c\"}\n"),
                      1, "EXCESS_DEPTH", "nested object value");
        require_error(rt::parse_sft_jsonl_text(
                          "{\"id\":\"1\",\"group\":\"g\",\"prompt\":[\"a\"],\"completion\":\"c\"}\n"),
                      1, "EXCESS_DEPTH", "array value");
        require_error(rt::parse_kto_jsonl_text(
                          "{\"id\":\"1\",\"group\":\"g\",\"prompt\":\"p\",\"completion\":\"c\",\"desirable\":[true]}\n"),
                      1, "EXCESS_DEPTH", "array desirable");
    }

    // 12. Duplicate ID across rows.
    {
        const std::string canary = "CANARY_DUPID_665544";
        const std::string txt =
            "{\"id\":\"" + canary + "\",\"group\":\"g1\",\"prompt\":\"p1\",\"completion\":\"c1\"}\n"
            "{\"id\":\"" + canary + "\",\"group\":\"g2\",\"prompt\":\"p2\",\"completion\":\"c2\"}\n";
        require_error(rt::parse_sft_jsonl_text(txt), 2, "DUPLICATE_ID", "duplicate ID", canary);
    }

    // 13. Oversized record and exact boundary + CRLF normalization.
    {
        const std::string line1 =
            "{\"id\":\"1\",\"group\":\"g\",\"prompt\":\"p\",\"completion\":\"c\"}";
        const std::string crlf_exact = line1 + "\r\n";
        const auto ok_exact =
            rt::parse_sft_jsonl_text(crlf_exact, rt::kDefaultMaxJsonlFileBytes, line1.size());
        require(ok_exact.ok && ok_exact.records.size() == 1,
                "exact max_record_bytes with CRLF accepted");

        const auto fail_over =
            rt::parse_sft_jsonl_text(crlf_exact, rt::kDefaultMaxJsonlFileBytes, line1.size() - 1);
        require_error(fail_over, 1, "SIZE_LIMIT", "oversized record");

        const std::string crlf_multi =
            "{\"id\":\"1\",\"group\":\"g1\",\"prompt\":\"p1\",\"completion\":\"c1\"}\r\n"
            "{\"id\":\"2\",\"group\":\"g2\",\"prompt\":\"p2\",\"completion\":\"c2\"}\r\n"
            "\r\n";
        const auto ok_multi = rt::parse_sft_jsonl_text(crlf_multi);
        require(ok_multi.ok && ok_multi.records.size() == 2, "CRLF multi-row + trailing blank");
        require(ok_multi.records[1].id == "2", "CRLF second record id");

        const auto fail_file_limit = rt::parse_sft_jsonl_text(crlf_multi, crlf_multi.size() - 1, 1024);
        require_error(fail_file_limit, 0, "SIZE_LIMIT", "max_file_bytes on text");

        // Record exceeding limit on row 2.
        const std::string row2_big =
            "{\"id\":\"1\",\"group\":\"g\",\"prompt\":\"p\",\"completion\":\"c\"}\r\n"
            "{\"id\":\"2\",\"group\":\"g2\",\"prompt\":\"long_payload\",\"completion\":\"c\"}\r\n";
        require_error(rt::parse_sft_jsonl_text(row2_big, 4096, line1.size()), 2, "SIZE_LIMIT",
                      "oversized record on row 2");
    }

    // 14. Empty dataset.
    {
        require_error(rt::parse_sft_jsonl_text(""), 0, "EMPTY_DATASET", "empty text");
        require_error(rt::parse_sft_jsonl_text("\n\r\n"), 0, "EMPTY_DATASET", "blank lines only");
    }

    // 15. Group overlap detection.
    {
        require(rt::check_no_group_overlap({}, {}), "empty groups disjoint");
        require(rt::check_no_group_overlap({"a", "a", "b"}, {"c", "d"}),
                "disjoint with intra-split dup");
        require(!rt::check_no_group_overlap({"a", "b", "c"}, {"c", "d"}),
                "overlap detected");
        require(!rt::check_no_group_overlap({"x"}, {"y", "x"}), "overlap reverse sizes");
    }

    // 16. File-level checks (valid roundtrip, empty file, oversized file, missing file, dir, symlink).
    {
        TempDirGuard tmp("io");
        const fs::path good = tmp.dir / "good.jsonl";
        write_bytes(good,
                    "{\"id\":\"f1\",\"group\":\"g1\",\"prompt\":\"p1\",\"completion\":\"c1\"}\r\n"
                    "{\"id\":\"f2\",\"group\":\"g2\",\"prompt\":\"p2\",\"completion\":\"c2\"}\r\n");
        const auto good_res = rt::parse_sft_jsonl_file(good.string());
        require(good_res.ok && good_res.records.size() == 2, "valid file roundtrip");

        const fs::path empty = tmp.dir / "empty.jsonl";
        write_bytes(empty, "");
        require_error(rt::parse_sft_jsonl_file(empty.string()), 0, "EMPTY_DATASET", "empty file");

        const fs::path big = tmp.dir / "big.jsonl";
        write_bytes(big,
                    "{\"id\":\"f1\",\"group\":\"g1\",\"prompt\":\"abcdef\",\"completion\":\"c\"}\n");
        require_error(rt::parse_sft_jsonl_file(big.string(), 16, 1024), 0, "SIZE_LIMIT",
                      "oversized file");

        const std::string path_canary = (tmp.dir / "missing_CANARY_PATH.jsonl").string();
        require_error(rt::parse_sft_jsonl_file(path_canary), 0, "IO_ERROR", "missing file",
                      "CANARY_PATH");
        require_error(rt::parse_sft_jsonl_file(""), 0, "IO_ERROR", "empty path");
        require_error(rt::parse_sft_jsonl_file(tmp.dir.string()), 0, "IO_ERROR", "directory path",
                      tmp.dir.filename().string());

        const fs::path link = tmp.dir / "link_CANARY_LINK.jsonl";
        std::error_code ec;
        fs::create_symlink(good, link, ec);
        if (!ec) {
            require_error(rt::parse_sft_jsonl_file(link.string()), 0, "IO_ERROR", "symlink rejected",
                          "CANARY_LINK");
        } else {
            std::cout << "SKIP: symlink test (OS refused symlink creation without privilege)\n";
        }
    }
}

void run_fixture_tests(const std::string& sft_path,
                       const std::string& dpo_path,
                       const std::string& kto_path,
                       const std::string& invalid_path) {
    const auto sft = rt::parse_sft_jsonl_file(sft_path);
    require(sft.ok && sft.records.size() == 3, "fixture sft.jsonl parse");
    require(sft.records[0].id == "s1" && sft.records[1].id == "s2" && sft.records[2].id == "s3",
            "fixture sft ids");

    const auto dpo = rt::parse_dpo_jsonl_file(dpo_path);
    require(dpo.ok && dpo.records.size() == 3, "fixture dpo.jsonl parse");
    require(dpo.records[0].id == "d1" && dpo.records[1].id == "d2" && dpo.records[2].id == "d3",
            "fixture dpo ids");

    const auto kto = rt::parse_kto_jsonl_file(kto_path);
    require(kto.ok && kto.records.size() == 3, "fixture kto.jsonl parse");
    require(kto.records[0].id == "k1" && kto.records[0].desirable, "fixture kto k1");
    require(kto.records[1].id == "k2" && !kto.records[1].desirable, "fixture kto k2");
    require(kto.records[2].id == "k3" && kto.records[2].desirable, "fixture kto k3");

    std::vector<std::string> sft_groups, dpo_groups, kto_groups;
    for (const auto& r : sft.records) sft_groups.push_back(r.group);
    for (const auto& r : dpo.records) dpo_groups.push_back(r.group);
    for (const auto& r : kto.records) kto_groups.push_back(r.group);
    require(rt::check_no_group_overlap(sft_groups, dpo_groups), "sft/dpo fixture groups disjoint");
    require(rt::check_no_group_overlap(sft_groups, kto_groups), "sft/kto fixture groups disjoint");
    require(rt::check_no_group_overlap(dpo_groups, kto_groups), "dpo/kto fixture groups disjoint");

    std::ifstream inv(invalid_path, std::ios::binary);
    require(inv.is_open(), "open fixture invalid.jsonl");
    std::string line;
    size_t count = 0;
    while (std::getline(inv, line)) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (line.empty()) {
            continue;
        }
        ++count;
        const json manifest = json::parse(line);
        const std::string objective = manifest.at("objective").get<std::string>();
        const std::string expected = manifest.at("expected").get<std::string>();
        const std::string record_json = manifest.at("record").dump() + "\n";
        if (objective == "sft") {
            require_error(rt::parse_sft_jsonl_text(record_json), 1, expected,
                          "invalid.jsonl sft row " + std::to_string(count), "Label");
        } else if (objective == "dpo") {
            require_error(rt::parse_dpo_jsonl_text(record_json), 1, expected,
                          "invalid.jsonl dpo row " + std::to_string(count), "Label");
        } else if (objective == "kto") {
            require_error(rt::parse_kto_jsonl_text(record_json), 1, expected,
                          "invalid.jsonl kto row " + std::to_string(count), "Label");
        } else {
            require(false, "unknown objective in invalid.jsonl");
        }
    }
    require(count == 3, "invalid.jsonl expected 3 manifest cases");
}

}  // namespace

int main(int argc, char** argv) try {
    if (argc != 1 && argc != 5) {
        std::cerr << "usage: test_jsonl_v1 [<sft.jsonl> <dpo.jsonl> <kto.jsonl> <invalid.jsonl>]\n";
        return 2;
    }
    run_inline_tests();
    if (argc == 5) {
        run_fixture_tests(argv[1], argv[2], argv[3], argv[4]);
    }
    std::cout << "PASS: test_jsonl_v1 (" << g_checks << " checks"
              << (argc == 5 ? ", with fixtures" : ", inline only") << ")\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
}
