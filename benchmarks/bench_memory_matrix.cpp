// SPDX-License-Identifier: Apache-2.0
// Synthetic memory-budget matrix sweep exercising localtune::runtime::evaluate_budget.
// Outputs localtune.memory_matrix.v1 JSON and optional CSV table.

#include "runtime/budget_planner.h"
#include "runtime/model_inspector.h"
#include "third_party/nlohmann/json.hpp"

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace {

using Json = nlohmann::json;
using localtune::runtime::BudgetRequest;
using localtune::runtime::ModelInspection;
using localtune::runtime::PlanObjective;

constexpr std::uint64_t kGiB = 1024ULL * 1024ULL * 1024ULL;
constexpr std::uint64_t kMiB = 1024ULL * 1024ULL;

struct MatrixOptions {
    std::string out_path;
    std::string csv_path;
    int disk_gib = 16;
    int threads = 2;
    bool dense = false;
    bool show_help = false;
};

struct ModelTier {
    const char* name;
    const char* family;
    std::uint64_t nominal_params;
    int64_t hidden_size;
    int64_t num_hidden_layers;
    int64_t num_attention_heads;
    int64_t num_key_value_heads;
    int64_t vocab_size;
    int64_t max_position_embeddings;
    std::uint64_t stored_bytes;
    std::uint64_t fp32_bytes;
    std::vector<std::string> targets;
};

struct ObjectiveSpec {
    const char* name;
    PlanObjective value;
};

struct TierAggregate {
    int admitted = 0;
    int refused = 0;
    std::uint64_t min_peak_bytes = std::numeric_limits<std::uint64_t>::max();
    std::uint64_t max_peak_bytes = 0;
};

bool parse_int_arg(const char* text, int& out_value) {
    if (!text || *text == '\0') {
        return false;
    }
    try {
        std::size_t pos = 0;
        const int val = std::stoi(text, &pos);
        if (text[pos] != '\0') {
            return false;
        }
        out_value = val;
        return true;
    } catch (const std::exception&) {
        return false;
    }
}

void print_usage(std::ostream& os) {
    os << "Usage: localtune_memory_matrix [options]\n"
       << "Options:\n"
       << "  --out <json_path>   Write JSON summary to file (default: stdout)\n"
       << "  --csv <csv_path>    Write CSV table to file (use '-' for stdout)\n"
       << "  --disk-gib <int>    Assumed free disk GiB for staging checks (default: 16, >= 1)\n"
       << "  --threads <int>     Worker thread count for workspace estimate (default: 2, >= 1)\n"
       << "  --dense             Use dense attention/head and dual-branch uncached prefs\n"
       << "  --help              Show this help text\n";
}

bool parse_args(int argc, char** argv, MatrixOptions& opts, std::string& error) {
    auto next_value = [&](int& i, const char* flag, std::string& out) -> bool {
        if (i + 1 >= argc) {
            error = std::string("missing value for ") + flag;
            return false;
        }
        out = argv[++i];
        return true;
    };

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            opts.show_help = true;
            return true;
        } else if (arg == "--dense") {
            opts.dense = true;
        } else if (arg == "--out") {
            if (!next_value(i, "--out", opts.out_path)) return false;
        } else if (arg == "--csv") {
            if (!next_value(i, "--csv", opts.csv_path)) return false;
        } else if (arg == "--disk-gib") {
            std::string raw;
            if (!next_value(i, "--disk-gib", raw)) return false;
            if (!parse_int_arg(raw.c_str(), opts.disk_gib) || opts.disk_gib < 1) {
                error = "--disk-gib must be a positive integer";
                return false;
            }
        } else if (arg == "--threads") {
            std::string raw;
            if (!next_value(i, "--threads", raw)) return false;
            if (!parse_int_arg(raw.c_str(), opts.threads) || opts.threads < 1) {
                error = "--threads must be a positive integer";
                return false;
            }
        } else {
            error = "unknown argument: " + arg;
            return false;
        }
    }
    return true;
}

ModelInspection make_inspection(const ModelTier& tier) {
    ModelInspection info;
    info.ok = true;
    info.family = tier.family;
    info.model_type = tier.family;
    info.hidden_size = tier.hidden_size;
    info.num_hidden_layers = tier.num_hidden_layers;
    info.num_attention_heads = tier.num_attention_heads;
    info.num_key_value_heads = tier.num_key_value_heads;
    info.vocab_size = tier.vocab_size;
    info.max_position_embeddings = tier.max_position_embeddings;
    info.total_tensor_bytes = tier.stored_bytes;
    info.estimated_fp32_bytes = tier.fp32_bytes;
    info.default_lora_targets = tier.targets;
    return info;
}

bool write_text_file(const std::string& path, const std::string& content) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        return false;
    }
    out.write(content.data(), static_cast<std::streamsize>(content.size()));
    return static_cast<bool>(out);
}

}  // namespace

int main(int argc, char** argv) try {
    MatrixOptions opts;
    std::string error;
    if (!parse_args(argc, argv, opts, error)) {
        std::cerr << "Error: " << error << "\n";
        print_usage(std::cerr);
        return 2;
    }
    if (opts.show_help) {
        print_usage(std::cout);
        return 0;
    }

    const std::vector<ModelTier> tiers = {
        {"tiny", "gpt2", 524288ULL, 64, 2, 4, 4, 1024, 1024,
         2ULL * kMiB, 2ULL * kMiB, {"attn_qkv", "attn_proj"}},
        {"125M", "gpt2", 125000000ULL, 768, 12, 12, 12, 50257, 1024,
         250000000ULL, 500000000ULL, {"attn_qkv", "attn_proj"}},
        {"350M", "gpt2", 350000000ULL, 1024, 24, 16, 16, 50257, 1024,
         700000000ULL, 1400000000ULL, {"attn_qkv", "attn_proj"}},
        {"1B", "qwen", 1000000000ULL, 2048, 22, 16, 4, 151936, 4096,
         2000000000ULL, 4000000000ULL, {"q_proj", "k_proj", "v_proj", "o_proj"}},
        {"3B", "qwen", 3000000000ULL, 2048, 36, 16, 2, 151936, 4096,
         6000000000ULL, 12000000000ULL, {"q_proj", "k_proj", "v_proj", "o_proj"}},
    };

    const std::vector<ObjectiveSpec> objectives = {
        {"sft_lora", PlanObjective::SftLora},
        {"dpo_lora", PlanObjective::DpoLora},
        {"kto_lora", PlanObjective::KtoLora},
    };
    const std::vector<int32_t> seq_lens = {64, 256, 512, 1024};
    const std::vector<int32_t> lora_ranks = {4, 8, 16};
    const std::vector<int> ram_budgets_gib = {2, 4, 6, 8};

    const bool streamed_attention = !opts.dense;
    const bool streamed_head_loss = !opts.dense;
    const bool serial_pref = !opts.dense;
    const bool cached_ref = !opts.dense;
    const std::uint64_t disk_bytes = static_cast<std::uint64_t>(opts.disk_gib) * kGiB;

    int total_cases = 0;
    int admitted_cases = 0;
    int refused_cases = 0;
    std::map<std::string, int> refusal_counts;
    std::map<std::string, TierAggregate> by_tier;

    Json entries = Json::array();
    std::ostringstream csv;
    csv << "tier,objective,seq_len,lora_rank,ram_budget_gib,admitted,limiting_resource,"
        << "effective_limit_bytes,predicted_peak_bytes,cold_load_peak_bytes,train_step_peak_bytes,"
        << "base_weights_bytes,lora_state_bytes,activation_bytes,logits_scratch_bytes,"
        << "reference_bytes,workspace_bytes,os_reserve_bytes,checkpoint_disk_bytes\n";

    for (const auto& tier : tiers) {
        const ModelInspection info = make_inspection(tier);
        TierAggregate& agg = by_tier[tier.name];
        for (const auto& obj : objectives) {
            for (int32_t seq_len : seq_lens) {
                for (int32_t rank : lora_ranks) {
                    for (int ram_gib : ram_budgets_gib) {
                        BudgetRequest req;
                        req.objective = obj.value;
                        req.lora_rank = rank;
                        req.sequence_length = seq_len;
                        req.batch_size = 1;
                        req.grad_accumulation_steps = 1;
                        req.max_threads = opts.threads;
                        req.streamed_attention = streamed_attention;
                        req.streamed_head_loss = streamed_head_loss;
                        req.serial_preference_replay = serial_pref;
                        req.cached_reference_logps = cached_ref;
                        req.user_cap_bytes = 0;
                        req.available_memory_bytes = static_cast<std::uint64_t>(ram_gib) * kGiB;
                        req.available_disk_bytes = disk_bytes;
                        req.check_disk = true;

                        const auto dec = localtune::runtime::evaluate_budget(info, req);
                        ++total_cases;
                        if (dec.admitted) {
                            ++admitted_cases;
                            ++agg.admitted;
                        } else {
                            ++refused_cases;
                            ++agg.refused;
                            ++refusal_counts[dec.limiting_resource];
                        }
                        agg.min_peak_bytes = std::min(agg.min_peak_bytes, dec.stages.predicted_peak_bytes);
                        agg.max_peak_bytes = std::max(agg.max_peak_bytes, dec.stages.predicted_peak_bytes);

                        entries.push_back(Json{
                            {"tier", tier.name},
                            {"objective", obj.name},
                            {"seq_len", seq_len},
                            {"lora_rank", rank},
                            {"ram_budget_gib", ram_gib},
                            {"ram_budget_bytes", req.available_memory_bytes},
                            {"admitted", dec.admitted},
                            {"limiting_resource", dec.limiting_resource},
                            {"effective_limit_bytes", dec.stages.effective_limit_bytes},
                            {"predicted_peak_bytes", dec.stages.predicted_peak_bytes},
                            {"cold_load_peak_bytes", dec.stages.cold_load_peak_bytes},
                            {"train_step_peak_bytes", dec.stages.train_step_peak_bytes},
                            {"base_weights_bytes", dec.stages.base_weights_bytes},
                            {"lora_state_bytes", dec.stages.lora_state_bytes},
                            {"activation_bytes", dec.stages.activation_bytes},
                            {"logits_scratch_bytes", dec.stages.logits_scratch_bytes},
                            {"reference_bytes", dec.stages.reference_bytes},
                            {"workspace_bytes", dec.stages.workspace_bytes},
                            {"os_reserve_bytes", dec.stages.os_reserve_bytes},
                            {"checkpoint_disk_bytes", dec.stages.checkpoint_disk_bytes},
                        });

                        csv << tier.name << ','
                            << obj.name << ','
                            << seq_len << ','
                            << rank << ','
                            << ram_gib << ','
                            << (dec.admitted ? "true" : "false") << ','
                            << dec.limiting_resource << ','
                            << dec.stages.effective_limit_bytes << ','
                            << dec.stages.predicted_peak_bytes << ','
                            << dec.stages.cold_load_peak_bytes << ','
                            << dec.stages.train_step_peak_bytes << ','
                            << dec.stages.base_weights_bytes << ','
                            << dec.stages.lora_state_bytes << ','
                            << dec.stages.activation_bytes << ','
                            << dec.stages.logits_scratch_bytes << ','
                            << dec.stages.reference_bytes << ','
                            << dec.stages.workspace_bytes << ','
                            << dec.stages.os_reserve_bytes << ','
                            << dec.stages.checkpoint_disk_bytes << '\n';
                    }
                }
            }
        }
    }

    Json tiers_json = Json::array();
    Json by_tier_json = Json::object();
    for (const auto& tier : tiers) {
        tiers_json.push_back(Json{
            {"name", tier.name},
            {"family", tier.family},
            {"nominal_params", tier.nominal_params},
            {"hidden_size", tier.hidden_size},
            {"num_hidden_layers", tier.num_hidden_layers},
            {"num_attention_heads", tier.num_attention_heads},
            {"num_key_value_heads", tier.num_key_value_heads},
            {"vocab_size", tier.vocab_size},
            {"max_position_embeddings", tier.max_position_embeddings},
            {"stored_bytes", tier.stored_bytes},
            {"estimated_fp32_bytes", tier.fp32_bytes},
        });
        const auto& agg = by_tier[tier.name];
        by_tier_json[tier.name] = Json{
            {"admitted", agg.admitted},
            {"refused", agg.refused},
            {"min_predicted_peak_bytes", agg.min_peak_bytes == std::numeric_limits<std::uint64_t>::max() ? 0 : agg.min_peak_bytes},
            {"max_predicted_peak_bytes", agg.max_peak_bytes},
        };
    }

    Json report = Json{
        {"schema", "localtune.memory_matrix.v1"},
        {"synthetic_model_disclaimer",
         "Synthetic planner estimates only; not measured from real pretrained weights or mobile hardware."},
        {"assumptions", Json{
            {"batch_size", 1},
            {"grad_accumulation_steps", 1},
            {"max_threads", opts.threads},
            {"disk_budget_gib", opts.disk_gib},
            {"streamed_attention", streamed_attention},
            {"streamed_head_loss", streamed_head_loss},
            {"serial_preference_replay", serial_pref},
            {"cached_reference_logps", cached_ref},
        }},
        {"axes", Json{
            {"tiers", tiers_json},
            {"objectives", Json::array({"sft_lora", "dpo_lora", "kto_lora"})},
            {"seq_lens", seq_lens},
            {"lora_ranks", lora_ranks},
            {"ram_budgets_gib", ram_budgets_gib},
        }},
        {"summary", Json{
            {"total_cases", total_cases},
            {"admitted_cases", admitted_cases},
            {"refused_cases", refused_cases},
            {"refusal_counts", refusal_counts},
            {"by_tier", by_tier_json},
        }},
        {"entries", entries},
    };

    const std::string json_text = report.dump(2) + "\n";
    const std::string csv_text = csv.str();

    if (!opts.csv_path.empty() && opts.csv_path != "-") {
        if (!write_text_file(opts.csv_path, csv_text)) {
            std::cerr << "Error: failed to write CSV output file\n";
            return 1;
        }
    }

    if (!opts.out_path.empty()) {
        if (!write_text_file(opts.out_path, json_text)) {
            std::cerr << "Error: failed to write JSON output file\n";
            return 1;
        }
    }

    if (opts.csv_path == "-") {
        std::cout << csv_text;
    } else if (opts.out_path.empty()) {
        std::cout << json_text;
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << "Error: " << e.what() << "\n";
    return 1;
}
