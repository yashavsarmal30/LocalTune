// SPDX-License-Identifier: Apache-2.0
// Offline host benchmark harness emitting sanitized localtune.bench.v1 JSON.
// Measures cold inspect, cold load, LoRA init, per-step forward+backward+Adam
// latency percentiles, throughput, peak RSS, and optional CheckpointJournal IO.

#include "runtime/checkpoint_journal.h"
#include "runtime/model_inspector.h"

#include "finetune_ops/core/autograd_engine.h"
#include "finetune_ops/core/lm_loss.h"
#include "finetune_ops/core/utils.h"
#include "finetune_ops/data/kto_batch.h"
#include "finetune_ops/data/preference_batch.h"
#include "finetune_ops/graph/auto_model.h"
#include "finetune_ops/optim/adam.h"
#include "finetune_ops/optim/dpo_trainer.h"
#include "finetune_ops/optim/kto_trainer.h"
#include "finetune_ops/optim/preference_scoring.h"
#include "third_party/nlohmann/json.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
using Json = nlohmann::json;

struct BenchOptions {
    std::string model_dir;
    std::string objective = "all";  // sft | dpo | kto | all
    int warmup = 2;
    int iters = 10;
    int seq_len = 8;
    int lora_rank = 4;
    std::string out_path;
    bool check_journal = false;
    bool show_help = false;
};

struct StepStats {
    double min_ms = 0.0;
    double p50_ms = 0.0;
    double p95_ms = 0.0;
    double max_ms = 0.0;
    double mean_ms = 0.0;
};

struct ObjectiveMetrics {
    double cold_load_ms = 0.0;
    double lora_init_ms = 0.0;
    double ref_score_ms = 0.0;
    std::size_t trainable_tensors = 0;
    std::size_t trainable_params = 0;
    int tokens_per_iter = 0;
    int warmup_iters = 0;
    int measure_iters = 0;
    int failed_iters = 0;
    double final_loss = 0.0;
    StepStats step_ms;
    double tokens_per_sec = 0.0;
    std::uint64_t peak_rss_bytes = 0;
};

double elapsed_ms(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - start).count();
}

double percentile_linear(const std::vector<double>& sorted, double p) {
    if (sorted.empty()) {
        return 0.0;
    }
    if (sorted.size() == 1) {
        return sorted.front();
    }
    const double clamped = std::max(0.0, std::min(1.0, p));
    const double pos = clamped * static_cast<double>(sorted.size() - 1);
    const auto lo = static_cast<std::size_t>(std::floor(pos));
    const auto hi = static_cast<std::size_t>(std::ceil(pos));
    const double frac = pos - static_cast<double>(lo);
    return sorted[lo] + (sorted[hi] - sorted[lo]) * frac;
}

StepStats compute_stats(const std::vector<double>& samples) {
    StepStats stats;
    if (samples.empty()) {
        return stats;
    }
    std::vector<double> sorted = samples;
    std::sort(sorted.begin(), sorted.end());
    stats.min_ms = sorted.front();
    stats.max_ms = sorted.back();
    stats.p50_ms = percentile_linear(sorted, 0.50);
    stats.p95_ms = percentile_linear(sorted, 0.95);
    const double sum = std::accumulate(sorted.begin(), sorted.end(), 0.0);
    stats.mean_ms = sum / static_cast<double>(sorted.size());
    return stats;
}

std::string sanitize_model_label(const std::string& raw_path) {
    if (raw_path.empty()) {
        return "synthetic";
    }
    std::string trimmed = raw_path;
    while (trimmed.size() > 1 && (trimmed.back() == '/' || trimmed.back() == '\\')) {
        trimmed.pop_back();
    }
    std::string base = fs::path(trimmed).filename().string();
    if (base.empty() || base == "." || base == ".." || base.find(':') != std::string::npos) {
        return "synthetic";
    }
    std::string clean;
    clean.reserve(std::min<std::size_t>(base.size(), 64));
    for (unsigned char ch : base) {
        if (clean.size() >= 64) {
            break;
        }
        if (std::isalnum(ch) || ch == '-' || ch == '_' || ch == '.') {
            clean.push_back(static_cast<char>(ch));
        } else {
            clean.push_back('_');
        }
    }
    return clean.empty() ? "synthetic" : clean;
}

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
    os << "Usage: localtune_bench --model <dir> [options]\n"
       << "Options:\n"
       << "  --model <dir>                Pretrained or synthetic model directory (required)\n"
       << "  --objective <sft|dpo|kto|all> Benchmark objective (default: all)\n"
       << "  --warmup <int>               Warmup iterations per objective (default: 2, >= 0)\n"
       << "  --iters <int>                Measured iterations per objective (default: 10, >= 1)\n"
       << "  --seq-len <int>              Sequence length (default: 8, >= 2)\n"
       << "  --lora-rank <int>            LoRA rank (default: 4, >= 1)\n"
       << "  --out <json_path>            Optional JSON output file (default: stdout)\n"
       << "  --check-journal              Benchmark atomic write/verify/load/erase in temp dir\n"
       << "  --help                       Show this help text\n";
}

bool parse_args(int argc, char** argv, BenchOptions& opts, std::string& error) {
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
        } else if (arg == "--check-journal") {
            opts.check_journal = true;
        } else if (arg == "--model") {
            if (!next_value(i, "--model", opts.model_dir)) return false;
        } else if (arg == "--objective") {
            if (!next_value(i, "--objective", opts.objective)) return false;
        } else if (arg == "--out") {
            if (!next_value(i, "--out", opts.out_path)) return false;
        } else if (arg == "--warmup") {
            std::string raw;
            if (!next_value(i, "--warmup", raw)) return false;
            if (!parse_int_arg(raw.c_str(), opts.warmup)) {
                error = "invalid integer for --warmup";
                return false;
            }
        } else if (arg == "--iters") {
            std::string raw;
            if (!next_value(i, "--iters", raw)) return false;
            if (!parse_int_arg(raw.c_str(), opts.iters)) {
                error = "invalid integer for --iters";
                return false;
            }
        } else if (arg == "--seq-len") {
            std::string raw;
            if (!next_value(i, "--seq-len", raw)) return false;
            if (!parse_int_arg(raw.c_str(), opts.seq_len)) {
                error = "invalid integer for --seq-len";
                return false;
            }
        } else if (arg == "--lora-rank") {
            std::string raw;
            if (!next_value(i, "--lora-rank", raw)) return false;
            if (!parse_int_arg(raw.c_str(), opts.lora_rank)) {
                error = "invalid integer for --lora-rank";
                return false;
            }
        } else {
            error = "unknown argument: " + arg;
            return false;
        }
    }

    if (opts.show_help) {
        return true;
    }
    if (opts.model_dir.empty()) {
        error = "--model <dir> is required";
        return false;
    }
    if (opts.objective != "sft" && opts.objective != "dpo" &&
        opts.objective != "kto" && opts.objective != "all") {
        error = "--objective must be one of: sft, dpo, kto, all";
        return false;
    }
    if (opts.warmup < 0) {
        error = "--warmup must be >= 0";
        return false;
    }
    if (opts.iters < 1) {
        error = "--iters must be >= 1";
        return false;
    }
    if (opts.seq_len < 2) {
        error = "--seq-len must be >= 2";
        return false;
    }
    if (opts.lora_rank < 1) {
        error = "--lora-rank must be >= 1";
        return false;
    }
    return true;
}

int32_t synth_token(int64_t vocab_size, int index, int salt) {
    if (vocab_size <= 1) {
        return 0;
    }
    const int64_t span = vocab_size - 1;
    const int64_t raw = (static_cast<int64_t>(index) * 7LL + static_cast<int64_t>(salt) * 13LL + 3LL) % span;
    return static_cast<int32_t>(1 + (raw < 0 ? raw + span : raw));
}

ops::TensorPtr make_i32_2d(int rows, int cols, const std::vector<int32_t>& vals) {
    auto t = std::make_shared<ops::Tensor>(std::vector<int64_t>{rows, cols}, ops::kInt32, ops::kCPU);
    if (!vals.empty()) {
        std::memcpy(t->data<int32_t>(), vals.data(), vals.size() * sizeof(int32_t));
    }
    return t;
}

ops::TensorPtr make_f32_2d(int rows, int cols, const std::vector<float>& vals) {
    auto t = std::make_shared<ops::Tensor>(std::vector<int64_t>{rows, cols}, ops::kFloat32, ops::kCPU);
    if (!vals.empty()) {
        std::memcpy(t->data<float>(), vals.data(), vals.size() * sizeof(float));
    }
    return t;
}

std::size_t count_elements(const std::vector<ops::TensorPtr>& tensors) {
    std::size_t total = 0;
    for (const auto& t : tensors) {
        if (t && t->numel() > 0) {
            total += static_cast<std::size_t>(t->numel());
        }
    }
    return total;
}

ops::AutoModelLoadOptions make_load_options() {
    ops::AutoModelLoadOptions mopts;
    mopts.load_weights = true;
    mopts.verbose = false;
    mopts.safetensors_options.verbose = false;
    return mopts;
}

ops::AutoLoraConfig make_lora_config(int rank, uint64_t seed) {
    ops::AutoLoraConfig lcfg;
    lcfg.rank = rank;
    lcfg.alpha = 2.0f * static_cast<float>(rank);
    lcfg.dropout = 0.0f;
    lcfg.seed = seed;
    return lcfg;
}

std::vector<localtune::runtime::TensorSnapshot> capture_adapter_snapshot(
    const ops::AutoModelForCausalLM& model) {
    const auto named = model.named_trainable_parameters();
    std::vector<std::string> keys;
    keys.reserve(named.size());
    for (const auto& kv : named) {
        keys.push_back(kv.first);
    }
    std::sort(keys.begin(), keys.end());

    std::vector<localtune::runtime::TensorSnapshot> out;
    out.reserve(keys.size());
    for (const auto& key : keys) {
        const auto& tensor = named.at(key);
        if (!tensor || tensor->dtype() != ops::kFloat32) {
            continue;
        }
        localtune::runtime::TensorSnapshot snap;
        snap.name = key;
        snap.shape = tensor->shape();
        const auto n = static_cast<std::size_t>(std::max<int64_t>(0, tensor->numel()));
        snap.data.resize(n);
        if (n > 0) {
            std::memcpy(snap.data.data(), tensor->data<float>(), n * sizeof(float));
        }
        out.push_back(std::move(snap));
    }
    return out;
}

ObjectiveMetrics bench_sft(const BenchOptions& opts,
                           const localtune::runtime::ModelInspection& info,
                           std::vector<localtune::runtime::TensorSnapshot>& out_snapshot) {
    ObjectiveMetrics m;
    const auto t_load_0 = Clock::now();
    auto model = ops::AutoModelForCausalLM::from_pretrained(opts.model_dir, make_load_options());
    const auto t_load_1 = Clock::now();
    m.cold_load_ms = elapsed_ms(t_load_0, t_load_1);

    const auto t_lora_0 = Clock::now();
    model->init_lora(make_lora_config(opts.lora_rank, 42u));
    const auto t_lora_1 = Clock::now();
    m.lora_init_ms = elapsed_ms(t_lora_0, t_lora_1);

    auto train_params = model->trainable_parameters();
    if (train_params.empty()) {
        throw std::runtime_error("SFT benchmark: no trainable LoRA parameters");
    }
    m.trainable_tensors = train_params.size();
    m.trainable_params = count_elements(train_params);
    m.tokens_per_iter = opts.seq_len;
    m.warmup_iters = opts.warmup;
    m.measure_iters = opts.iters;

    const int resp_start = std::max(1, opts.seq_len / 2);
    std::vector<int32_t> id_vals(static_cast<std::size_t>(opts.seq_len));
    std::vector<float> mask_vals(static_cast<std::size_t>(opts.seq_len), 1.0f);
    std::vector<int32_t> label_vals(static_cast<std::size_t>(opts.seq_len), -100);
    for (int t = 0; t < opts.seq_len; ++t) {
        id_vals[static_cast<std::size_t>(t)] = synth_token(info.vocab_size, t, 1);
        if (t >= resp_start) {
            label_vals[static_cast<std::size_t>(t)] = id_vals[static_cast<std::size_t>(t)];
        }
    }
    auto input_ids = make_i32_2d(1, opts.seq_len, id_vals);
    auto attn_mask = make_f32_2d(1, opts.seq_len, mask_vals);
    auto labels = make_i32_2d(1, opts.seq_len, label_vals);

    ops::AdamConfig adam_cfg;
    adam_cfg.learning_rate = 1e-3f;
    adam_cfg.clip_grad_norm = 1.0f;
    ops::Adam opt(adam_cfg);

    std::vector<double> samples;
    samples.reserve(static_cast<std::size_t>(opts.iters));

    const int total = opts.warmup + opts.iters;
    for (int step = 0; step < total; ++step) {
        const auto t0 = Clock::now();
        auto hidden = model->forward_hidden(input_ids, attn_mask);
        auto head = model->lm_head_weight_for_loss();
        auto loss = ops::streaming_lm_cross_entropy(hidden, head, labels, -100, "mean");
        const double lval = static_cast<double>(loss->data<float>()[0]);
        if (!std::isfinite(lval)) {
            ops::autograd::Engine::instance().clear_graph();
            opt.zero_grad(train_params);
            throw std::runtime_error("SFT benchmark: non-finite loss");
        }
        loss->backward();
        opt.clip_grad_norm(train_params, 1.0f);
        std::vector<ops::TensorPtr> grads;
        grads.reserve(train_params.size());
        for (const auto& p : train_params) {
            if (!p->grad()) {
                ops::autograd::Engine::instance().clear_graph();
                opt.zero_grad(train_params);
                throw std::runtime_error("SFT benchmark: missing gradient");
            }
            grads.push_back(p->grad());
        }
        opt.step(train_params, grads);
        opt.zero_grad(train_params);
        ops::autograd::Engine::instance().clear_graph();
        const auto t1 = Clock::now();

        m.final_loss = lval;
        if (step >= opts.warmup) {
            samples.push_back(elapsed_ms(t0, t1));
        }
    }

    if (opts.check_journal && out_snapshot.empty()) {
        out_snapshot = capture_adapter_snapshot(*model);
    }

    m.step_ms = compute_stats(samples);
    m.tokens_per_sec = m.step_ms.mean_ms > 0.0
                           ? static_cast<double>(m.tokens_per_iter) / (m.step_ms.mean_ms / 1000.0)
                           : 0.0;
    m.peak_rss_bytes = static_cast<std::uint64_t>(ops::utils::get_memory_usage());
    return m;
}

ObjectiveMetrics bench_dpo(const BenchOptions& opts,
                           const localtune::runtime::ModelInspection& info,
                           std::vector<localtune::runtime::TensorSnapshot>& out_snapshot) {
    ObjectiveMetrics m;
    const auto t_load_0 = Clock::now();
    auto policy = ops::AutoModelForCausalLM::from_pretrained(opts.model_dir, make_load_options());
    auto reference = ops::AutoModelForCausalLM::from_pretrained(opts.model_dir, make_load_options());
    const auto t_load_1 = Clock::now();
    m.cold_load_ms = elapsed_ms(t_load_0, t_load_1);

    const auto t_lora_0 = Clock::now();
    policy->init_lora(make_lora_config(opts.lora_rank, 7u));
    const auto t_lora_1 = Clock::now();
    m.lora_init_ms = elapsed_ms(t_lora_0, t_lora_1);

    auto train_params = policy->trainable_parameters();
    if (train_params.empty()) {
        throw std::runtime_error("DPO benchmark: no trainable LoRA parameters");
    }
    m.trainable_tensors = train_params.size();
    m.trainable_params = count_elements(train_params);
    m.tokens_per_iter = 2 * opts.seq_len;
    m.warmup_iters = opts.warmup;
    m.measure_iters = opts.iters;

    const int resp_start = std::max(1, opts.seq_len / 2);
    const int resp_tokens = opts.seq_len - resp_start;
    std::vector<int32_t> chosen(static_cast<std::size_t>(opts.seq_len));
    std::vector<int32_t> rejected(static_cast<std::size_t>(opts.seq_len));
    std::vector<float> mask(static_cast<std::size_t>(opts.seq_len), 1.0f);
    std::vector<int32_t> resp(static_cast<std::size_t>(opts.seq_len), 0);
    for (int t = 0; t < opts.seq_len; ++t) {
        chosen[static_cast<std::size_t>(t)] = synth_token(info.vocab_size, t, 2);
        rejected[static_cast<std::size_t>(t)] =
            (t < resp_start) ? chosen[static_cast<std::size_t>(t)] : synth_token(info.vocab_size, t, 5);
        if (t >= resp_start) {
            resp[static_cast<std::size_t>(t)] = 1;
        }
    }

    ops::PreferenceBatch batch;
    batch.batch_size = 1;
    batch.sequence_length = opts.seq_len;
    batch.valid_response_token_count = 2 * resp_tokens;
    batch.chosen_input_ids = make_i32_2d(1, opts.seq_len, chosen);
    batch.rejected_input_ids = make_i32_2d(1, opts.seq_len, rejected);
    batch.chosen_attention_mask = make_f32_2d(1, opts.seq_len, mask);
    batch.rejected_attention_mask = batch.chosen_attention_mask;
    batch.chosen_response_mask = make_i32_2d(1, opts.seq_len, resp);
    batch.rejected_response_mask = batch.chosen_response_mask;

    const auto t_ref_0 = Clock::now();
    const auto scores = ops::score_preference_logps(*reference, batch);
    const auto t_ref_1 = Clock::now();
    m.ref_score_ms = elapsed_ms(t_ref_0, t_ref_1);
    batch.ref_chosen_logps = scores.chosen_logps;
    batch.ref_rejected_logps = scores.rejected_logps;

    ops::DPOTrainerConfig cfg;
    cfg.learning_rate = 1e-3f;
    cfg.beta = 0.2f;
    cfg.use_streaming_dpo_loss = true;
    cfg.gradient_accumulation_steps = 1;
    ops::DPOTrainer trainer(*policy, *reference, cfg);

    std::vector<double> samples;
    samples.reserve(static_cast<std::size_t>(opts.iters));

    const int total = opts.warmup + opts.iters;
    for (int step = 0; step < total; ++step) {
        const auto t0 = Clock::now();
        const auto res = trainer.train_step(batch);
        const auto t1 = Clock::now();
        if (!res.optimizer_step || !std::isfinite(res.loss)) {
            throw std::runtime_error("DPO benchmark: step failed or produced non-finite loss");
        }
        m.final_loss = static_cast<double>(res.loss);
        if (step >= opts.warmup) {
            samples.push_back(elapsed_ms(t0, t1));
        }
    }

    if (opts.check_journal && out_snapshot.empty()) {
        out_snapshot = capture_adapter_snapshot(*policy);
    }

    m.step_ms = compute_stats(samples);
    m.tokens_per_sec = m.step_ms.mean_ms > 0.0
                           ? static_cast<double>(m.tokens_per_iter) / (m.step_ms.mean_ms / 1000.0)
                           : 0.0;
    m.peak_rss_bytes = static_cast<std::uint64_t>(ops::utils::get_memory_usage());
    return m;
}

ObjectiveMetrics bench_kto(const BenchOptions& opts,
                           const localtune::runtime::ModelInspection& info,
                           std::vector<localtune::runtime::TensorSnapshot>& out_snapshot) {
    ObjectiveMetrics m;
    const auto t_load_0 = Clock::now();
    auto policy = ops::AutoModelForCausalLM::from_pretrained(opts.model_dir, make_load_options());
    auto reference = ops::AutoModelForCausalLM::from_pretrained(opts.model_dir, make_load_options());
    const auto t_load_1 = Clock::now();
    m.cold_load_ms = elapsed_ms(t_load_0, t_load_1);

    const auto t_lora_0 = Clock::now();
    policy->init_lora(make_lora_config(opts.lora_rank, 11u));
    const auto t_lora_1 = Clock::now();
    m.lora_init_ms = elapsed_ms(t_lora_0, t_lora_1);

    auto train_params = policy->trainable_parameters();
    if (train_params.empty()) {
        throw std::runtime_error("KTO benchmark: no trainable LoRA parameters");
    }
    m.trainable_tensors = train_params.size();
    m.trainable_params = count_elements(train_params);
    m.tokens_per_iter = 4 * opts.seq_len;
    m.warmup_iters = opts.warmup;
    m.measure_iters = opts.iters;

    const int seq = opts.seq_len;
    const int resp_start = std::max(1, seq / 2);
    const int resp_tokens = seq - resp_start;

    std::vector<int32_t> ids(static_cast<std::size_t>(2 * seq));
    std::vector<int32_t> kl_ids(static_cast<std::size_t>(2 * seq));
    std::vector<float> mask(static_cast<std::size_t>(2 * seq), 1.0f);
    std::vector<int32_t> resp(static_cast<std::size_t>(2 * seq), 0);
    for (int t = 0; t < seq; ++t) {
        const int32_t p0 = synth_token(info.vocab_size, t, 3);
        const int32_t p1 = synth_token(info.vocab_size, t, 4);
        const int32_t c0 = synth_token(info.vocab_size, t, 6);
        const int32_t c1 = synth_token(info.vocab_size, t, 9);
        const auto s0 = static_cast<std::size_t>(t);
        const auto s1 = static_cast<std::size_t>(seq + t);
        if (t < resp_start) {
            ids[s0] = p0;
            ids[s1] = p1;
            kl_ids[s0] = p0;
            kl_ids[s1] = p1;
        } else {
            ids[s0] = c0;
            ids[s1] = c1;
            kl_ids[s0] = c1;
            kl_ids[s1] = c0;
            resp[s0] = 1;
            resp[s1] = 1;
        }
    }

    ops::KTOBatch batch;
    batch.batch_size = 2;
    batch.sequence_length = seq;
    batch.valid_response_token_count = 2 * resp_tokens;
    batch.valid_kl_response_token_count = 2 * resp_tokens;
    batch.input_ids = make_i32_2d(2, seq, ids);
    batch.attention_mask = make_f32_2d(2, seq, mask);
    batch.response_mask = make_i32_2d(2, seq, resp);
    batch.kl_input_ids = make_i32_2d(2, seq, kl_ids);
    batch.kl_attention_mask = batch.attention_mask;
    batch.kl_response_mask = batch.response_mask;
    batch.labels = {1.0f, -1.0f};
    batch.kl_completion_indices = {1, 0};

    const auto t_ref_0 = Clock::now();
    const auto scores = ops::score_kto_logps(*reference, batch);
    const auto t_ref_1 = Clock::now();
    m.ref_score_ms = elapsed_ms(t_ref_0, t_ref_1);
    batch.ref_logps = scores.response_logps;
    batch.ref_kl_logps = scores.kl_response_logps;

    ops::KTOTrainerConfig cfg;
    cfg.learning_rate = 1e-3f;
    cfg.beta = 0.2f;
    cfg.desirable_weight = 1.0f;
    cfg.undesirable_weight = 1.0f;
    cfg.use_streaming_kto_loss = true;
    cfg.gradient_accumulation_steps = 1;
    ops::KTOTrainer trainer(*policy, *reference, cfg);

    std::vector<double> samples;
    samples.reserve(static_cast<std::size_t>(opts.iters));

    const int total = opts.warmup + opts.iters;
    for (int step = 0; step < total; ++step) {
        const auto t0 = Clock::now();
        const auto res = trainer.train_step(batch);
        const auto t1 = Clock::now();
        if (!res.optimizer_step || !std::isfinite(res.loss) || res.kl_estimate < 0.0f) {
            throw std::runtime_error("KTO benchmark: step failed or produced non-finite loss");
        }
        m.final_loss = static_cast<double>(res.loss);
        if (step >= opts.warmup) {
            samples.push_back(elapsed_ms(t0, t1));
        }
    }

    if (opts.check_journal && out_snapshot.empty()) {
        out_snapshot = capture_adapter_snapshot(*policy);
    }

    m.step_ms = compute_stats(samples);
    m.tokens_per_sec = m.step_ms.mean_ms > 0.0
                           ? static_cast<double>(m.tokens_per_iter) / (m.step_ms.mean_ms / 1000.0)
                           : 0.0;
    m.peak_rss_bytes = static_cast<std::uint64_t>(ops::utils::get_memory_usage());
    return m;
}

Json run_journal_benchmark(const std::string& model_label,
                           const std::string& objective_name,
                           const std::vector<localtune::runtime::TensorSnapshot>& snapshot) {
    const auto stamp = Clock::now().time_since_epoch().count();
    const fs::path job_dir =
        fs::temp_directory_path() / ("localtune_bench_journal_" + std::to_string(stamp));
    std::error_code ec;
    fs::remove_all(job_dir, ec);

    localtune::runtime::CheckpointJournal journal(job_dir.string());
    uint64_t orphans = 0;
    const auto init_res = journal.initialize_and_recover(orphans);
    if (!init_res.ok) {
        fs::remove_all(job_dir, ec);
        throw std::runtime_error("journal benchmark init failed");
    }

    localtune::runtime::JournalGeneration gen;
    gen.generation = 1;
    gen.parent_generation = 0;
    gen.model_fingerprint = "bench-" + model_label;
    gen.objective = objective_name;
    gen.global_step = 1;
    gen.epoch = 1;
    gen.adam_step = 1;
    if (!snapshot.empty()) {
        gen.adapter_tensors = snapshot;
    } else {
        gen.adapter_tensors.push_back({"bench.dummy.weight", {4, 4}, std::vector<float>(16, 0.25f)});
    }

    const auto t_write_0 = Clock::now();
    const auto write_res = journal.commit_generation(gen, true);
    const auto t_write_1 = Clock::now();
    if (!write_res.ok) {
        fs::remove_all(job_dir, ec);
        throw std::runtime_error("journal benchmark commit failed");
    }

    std::uint64_t state_bytes = 0;
    const fs::path state_path = job_dir / "gen-1" / "state.bin";
    if (fs::exists(state_path, ec) && !ec) {
        state_bytes = static_cast<std::uint64_t>(fs::file_size(state_path, ec));
    }

    localtune::runtime::JournalGeneration loaded;
    const auto t_load_0 = Clock::now();
    const auto load_res = journal.load_current(loaded, gen.model_fingerprint);
    const auto t_load_1 = Clock::now();
    if (!load_res.ok || loaded.adapter_tensors.size() != gen.adapter_tensors.size()) {
        fs::remove_all(job_dir, ec);
        throw std::runtime_error("journal benchmark verify/load failed");
    }
    for (std::size_t i = 0; i < gen.adapter_tensors.size(); ++i) {
        if (loaded.adapter_tensors[i].name != gen.adapter_tensors[i].name ||
            loaded.adapter_tensors[i].data != gen.adapter_tensors[i].data) {
            fs::remove_all(job_dir, ec);
            throw std::runtime_error("journal benchmark roundtrip mismatch");
        }
    }

    const auto t_erase_0 = Clock::now();
    const auto erase_res = journal.erase(true);
    const auto t_erase_1 = Clock::now();
    if (!erase_res.ok) {
        fs::remove_all(job_dir, ec);
        throw std::runtime_error("journal benchmark erase failed");
    }

    return Json{
        {"checked", true},
        {"ok", true},
        {"tensor_count", gen.adapter_tensors.size()},
        {"state_bytes", state_bytes},
        {"write_ms", elapsed_ms(t_write_0, t_write_1)},
        {"verify_load_ms", elapsed_ms(t_load_0, t_load_1)},
        {"erase_ms", elapsed_ms(t_erase_0, t_erase_1)},
    };
}

Json objective_to_json(const ObjectiveMetrics& m) {
    return Json{
        {"cold_load_ms", m.cold_load_ms},
        {"lora_init_ms", m.lora_init_ms},
        {"ref_score_ms", m.ref_score_ms},
        {"trainable_tensors", m.trainable_tensors},
        {"trainable_params", m.trainable_params},
        {"tokens_per_iter", m.tokens_per_iter},
        {"warmup_iters", m.warmup_iters},
        {"measure_iters", m.measure_iters},
        {"failed_iters", m.failed_iters},
        {"final_loss", m.final_loss},
        {"step_ms", Json{
            {"min", m.step_ms.min_ms},
            {"p50", m.step_ms.p50_ms},
            {"p95", m.step_ms.p95_ms},
            {"max", m.step_ms.max_ms},
            {"mean", m.step_ms.mean_ms},
        }},
        {"tokens_per_sec", m.tokens_per_sec},
        {"peak_rss_bytes", m.peak_rss_bytes},
    };
}

}  // namespace

int main(int argc, char** argv) try {
    BenchOptions opts;
    std::string parse_error;
    if (!parse_args(argc, argv, opts, parse_error)) {
        std::cerr << "Error: " << parse_error << "\n";
        print_usage(std::cerr);
        return 2;
    }
    if (opts.show_help) {
        print_usage(std::cout);
        return 0;
    }

    const std::string model_label = sanitize_model_label(opts.model_dir);

    const auto t_inspect_0 = Clock::now();
    const auto info = localtune::runtime::inspect_model_dir(opts.model_dir);
    const auto t_inspect_1 = Clock::now();
    if (!info.ok) {
        std::cerr << "Error: model inspection failed: " << info.error << "\n";
        return 1;
    }
    if (info.vocab_size < 1) {
        std::cerr << "Error: model vocab_size must be positive\n";
        return 1;
    }
    if (info.max_position_embeddings > 0 && opts.seq_len > info.max_position_embeddings) {
        std::cerr << "Error: --seq-len exceeds model max_position_embeddings ("
                  << info.max_position_embeddings << ")\n";
        return 2;
    }

    const double cold_inspect_ms = elapsed_ms(t_inspect_0, t_inspect_1);
    std::vector<localtune::runtime::TensorSnapshot> journal_snapshot;
    std::string journal_objective = "sft_lora";
    Json objectives_json = Json::object();

    bool have_primary = false;
    double primary_load_ms = 0.0;
    double primary_lora_ms = 0.0;

    auto record = [&](const std::string& key, const ObjectiveMetrics& m) {
        if (!have_primary) {
            have_primary = true;
            primary_load_ms = m.cold_load_ms;
            primary_lora_ms = m.lora_init_ms;
            journal_objective = key + "_lora";
        }
        objectives_json[key] = objective_to_json(m);
    };

    if (opts.objective == "sft" || opts.objective == "all") {
        record("sft", bench_sft(opts, info, journal_snapshot));
    }
    if (opts.objective == "dpo" || opts.objective == "all") {
        record("dpo", bench_dpo(opts, info, journal_snapshot));
    }
    if (opts.objective == "kto" || opts.objective == "all") {
        record("kto", bench_kto(opts, info, journal_snapshot));
    }

    Json journal_json = Json{{"checked", false}};
    if (opts.check_journal) {
        journal_json = run_journal_benchmark(model_label, journal_objective, journal_snapshot);
    }

    Json report = Json{
        {"schema", "localtune.bench.v1"},
        {"status", "ok"},
        {"synthetic_host_disclaimer",
         "Host synthetic benchmark numbers do not represent phone hardware or real pretrained-weight performance."},
        {"model_label", model_label},
        {"family", info.family},
        {"vocab_size", info.vocab_size},
        {"hidden_size", info.hidden_size},
        {"num_hidden_layers", info.num_hidden_layers},
        {"num_attention_heads", info.num_attention_heads},
        {"max_position_embeddings", info.max_position_embeddings},
        {"total_tensor_bytes", info.total_tensor_bytes},
        {"estimated_fp32_bytes", info.estimated_fp32_bytes},
        {"config", Json{
            {"objective", opts.objective},
            {"warmup_iters", opts.warmup},
            {"measure_iters", opts.iters},
            {"seq_len", opts.seq_len},
            {"lora_rank", opts.lora_rank},
            {"lora_alpha", 2.0f * static_cast<float>(opts.lora_rank)},
            {"check_journal", opts.check_journal},
#if defined(USE_BLAS)
            {"blas_enabled", true},
#else
            {"blas_enabled", false},
#endif
#if defined(USE_NEW_AUTOGRAD_ENGINE)
            {"autograd_engine_enabled", true},
#else
            {"autograd_engine_enabled", false},
#endif
        }},
        {"setup", Json{
            {"cold_inspect_ms", cold_inspect_ms},
            {"cold_load_ms", primary_load_ms},
            {"lora_init_ms", primary_lora_ms},
        }},
        {"peak_rss_bytes", static_cast<std::uint64_t>(ops::utils::get_memory_usage())},
        {"objectives", objectives_json},
        {"journal", journal_json},
    };

    const std::string payload = report.dump(2) + "\n";
    if (!opts.out_path.empty()) {
        std::ofstream out(opts.out_path, std::ios::binary | std::ios::trunc);
        if (!out) {
            std::cerr << "Error: failed to open output file for writing\n";
            return 1;
        }
        out.write(payload.data(), static_cast<std::streamsize>(payload.size()));
        if (!out) {
            std::cerr << "Error: failed to write benchmark report\n";
            return 1;
        }
    } else {
        std::cout << payload;
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << "Error: " << e.what() << "\n";
    return 1;
}
