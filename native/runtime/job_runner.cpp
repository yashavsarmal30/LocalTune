// SPDX-License-Identifier: Apache-2.0
#include "job_runner.h"

#include "budget_planner.h"
#include "checkpoint_journal.h"
#include "jsonl_data.h"
#include "model_inspector.h"
#include "session.h"

#include "finetune_ops/core/autograd_engine.h"
#include "finetune_ops/core/dpo_loss.h"
#include "finetune_ops/core/lm_loss.h"
#include "finetune_ops/core/tokenizer.h"
#include "finetune_ops/core/utils.h"
#include "finetune_ops/graph/auto_model.h"
#include "finetune_ops/optim/adam.h"
#include "finetune_ops/optim/preference_scoring.h"
#include "third_party/nlohmann/json.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <random>
#include <sstream>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#elif defined(__APPLE__)
#include <mach/mach.h>
#include <unistd.h>
#else
#include <unistd.h>
#endif

namespace localtune::runtime {

namespace {

namespace fs = std::filesystem;
using Json = nlohmann::json;

bool read_file_bounded_local(const std::string& path, size_t max_bytes, std::string& out, std::string& err) {
    std::error_code ec;
    const auto st = fs::symlink_status(path, ec);
    if (ec || st.type() != fs::file_type::regular) {
        err = "config file is missing or not a regular file";
        return false;
    }
    const auto sz = fs::file_size(path, ec);
    if (ec || sz > max_bytes) {
        err = "config file exceeds size limit";
        return false;
    }
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        err = "cannot open config file";
        return false;
    }
    out.resize(static_cast<size_t>(sz));
    if (sz > 0 && !in.read(&out[0], static_cast<std::streamsize>(sz))) {
        err = "failed reading config file";
        return false;
    }
    return true;
}

lt_status inspect_code_to_status(int code) {
    switch (code) {
        case 0: return LT_STATUS_OK;
        case 1: return LT_STATUS_INVALID_ARGUMENT;
        case 3: return LT_STATUS_UNSUPPORTED;
        case 5: return LT_STATUS_DATA_ERROR;
        case 6: return LT_STATUS_IO_ERROR;
        default: return LT_STATUS_INTERNAL_ERROR;
    }
}

lt_status journal_code_to_status(int code) {
    switch (code) {
        case 0: return LT_STATUS_OK;
        case 1: return LT_STATUS_INVALID_ARGUMENT;
        case 5: return LT_STATUS_DATA_ERROR;
        case 6: return LT_STATUS_IO_ERROR;
        case 10: return LT_STATUS_VERSION_MISMATCH;
        default: return LT_STATUS_INTERNAL_ERROR;
    }
}

std::string model_fingerprint_for(const ModelInspection& info) {
    std::ostringstream oss;
    oss << info.model_type << "|" << info.hidden_size << "|" << info.num_hidden_layers
        << "|" << info.vocab_size << "|" << info.tensor_count << "|" << info.total_tensor_bytes;
    return sha256_hex(oss.str());
}

PlanObjective to_plan_objective(lt_objective obj) {
    switch (obj) {
        case LT_OBJECTIVE_DPO_LORA: return PlanObjective::DpoLora;
        case LT_OBJECTIVE_KTO_LORA: return PlanObjective::KtoLora;
        default: return PlanObjective::SftLora;
    }
}

std::string objective_name(lt_objective obj) {
    switch (obj) {
        case LT_OBJECTIVE_SFT_LORA: return "sft_lora";
        case LT_OBJECTIVE_DPO_LORA: return "dpo_lora";
        case LT_OBJECTIVE_KTO_LORA: return "kto_lora";
        default: return "unknown";
    }
}

BudgetDecision run_budget_check(const ModelInspection& info,
                                const lt_plan_config& plan,
                                const JobRunOptions& opts) {
    BudgetRequest req;
    req.objective = to_plan_objective(plan.objective);
    req.lora_rank = plan.lora_rank;
    req.sequence_length = plan.sequence_length;
    req.batch_size = plan.batch_size;
    req.grad_accumulation_steps = plan.grad_accumulation_steps;
    req.max_threads = 1;
    req.streamed_attention = true;
    req.streamed_head_loss = true;
    req.cached_reference_logps = true;
    req.user_cap_bytes = plan.max_memory_bytes;
    req.available_memory_bytes = opts.available_memory_bytes > 0
                                     ? opts.available_memory_bytes
                                     : query_available_memory_bytes();
    const std::string disk_probe = opts.job_dir.empty() ? "." : opts.job_dir;
    req.available_disk_bytes = opts.available_disk_bytes > 0
                                   ? opts.available_disk_bytes
                                   : query_available_disk_bytes(disk_probe);
    req.check_disk = (req.available_disk_bytes > 0);
    return evaluate_budget(info, req);
}

ops::TensorPtr make_i32_2d(int B, int S, const std::vector<int32_t>& vals) {
    auto t = std::make_shared<ops::Tensor>(std::vector<int64_t>{B, S}, ops::kInt32, ops::kCPU);
    std::memcpy(t->data<int32_t>(), vals.data(), vals.size() * sizeof(int32_t));
    return t;
}

ops::TensorPtr make_f32_2d(int B, int S, const std::vector<float>& vals) {
    auto t = std::make_shared<ops::Tensor>(std::vector<int64_t>{B, S}, ops::kFloat32, ops::kCPU);
    std::memcpy(t->data<float>(), vals.data(), vals.size() * sizeof(float));
    return t;
}

// Encodes prompt + completion into aligned [1, S] tensors with causal shift inside loss.
bool encode_sft_example(ops::Tokenizer& tok,
                        const std::string& prompt,
                        const std::string& completion,
                        int seq_len,
                        ops::TensorPtr& out_ids,
                        ops::TensorPtr& out_mask,
                        ops::TensorPtr& out_labels,
                        std::string& out_error) {
    if (seq_len < 2) {
        out_error = "sequence_length must be >= 2";
        return false;
    }
    auto p_ids = tok.encode(prompt);
    auto c_ids = tok.encode(completion);
    if (c_ids.empty()) {
        out_error = "EMPTY_COMPLETION: tokenized completion is empty";
        return false;
    }
    const int vocab = tok.get_vocab_size();
    const int pad_id = std::clamp(tok.get_pad_token() >= 0 ? tok.get_pad_token() : 0, 0, vocab - 1);
    const int eos_id = std::clamp(tok.get_eos_token() >= 0 ? tok.get_eos_token() : pad_id, 0, vocab - 1);
    c_ids.push_back(eos_id);

    std::vector<int32_t> full;
    full.reserve(p_ids.size() + c_ids.size());
    std::vector<int32_t> full_labels;
    full_labels.reserve(p_ids.size() + c_ids.size());
    for (int id : p_ids) {
        full.push_back(static_cast<int32_t>(std::clamp(id, 0, vocab - 1)));
        full_labels.push_back(-100);
    }
    for (int id : c_ids) {
        const int32_t clamped = static_cast<int32_t>(std::clamp(id, 0, vocab - 1));
        full.push_back(clamped);
        full_labels.push_back(clamped);
    }
    if (static_cast<int>(full.size()) > seq_len) {
        full.resize(static_cast<size_t>(seq_len));
        full_labels.resize(static_cast<size_t>(seq_len));
    }
    int valid_shifted = 0;
    for (size_t i = 1; i < full_labels.size(); ++i) {
        if (full_labels[i] != -100) ++valid_shifted;
    }
    if (valid_shifted == 0) {
        out_error = "EMPTY_RESPONSE_MASK: no supervised completion tokens fit sequence_length";
        return false;
    }
    std::vector<int32_t> ids(static_cast<size_t>(seq_len), static_cast<int32_t>(pad_id));
    std::vector<float> mask(static_cast<size_t>(seq_len), 0.0f);
    std::vector<int32_t> labels(static_cast<size_t>(seq_len), -100);
    for (size_t i = 0; i < full.size(); ++i) {
        ids[i] = full[i];
        mask[i] = 1.0f;
        labels[i] = full_labels[i];
    }
    out_ids = make_i32_2d(1, seq_len, ids);
    out_mask = make_f32_2d(1, seq_len, mask);
    out_labels = make_i32_2d(1, seq_len, labels);
    return true;
}

void encode_prompt_resp_row(ops::Tokenizer& tok,
                            const std::string& prompt,
                            const std::string& completion,
                            int seq_len,
                            std::vector<int32_t>& ids_out,
                            std::vector<float>& attn_out,
                            std::vector<int32_t>& resp_out,
                            int& valid_count_out) {
    const int vocab = tok.get_vocab_size();
    const int pad_id = std::clamp(tok.get_pad_token() >= 0 ? tok.get_pad_token() : 0, 0, vocab - 1);
    const int eos_id = std::clamp(tok.get_eos_token() >= 0 ? tok.get_eos_token() : pad_id, 0, vocab - 1);
    auto p_ids = tok.encode(prompt);
    auto c_ids = tok.encode(completion);
    c_ids.push_back(eos_id);
    ids_out.assign(static_cast<size_t>(seq_len), static_cast<int32_t>(pad_id));
    attn_out.assign(static_cast<size_t>(seq_len), 0.0f);
    resp_out.assign(static_cast<size_t>(seq_len), 0);
    size_t pos = 0;
    for (int id : p_ids) {
        if (pos >= static_cast<size_t>(seq_len)) break;
        ids_out[pos] = static_cast<int32_t>(std::clamp(id, 0, vocab - 1));
        attn_out[pos] = 1.0f;
        ++pos;
    }
    for (int id : c_ids) {
        if (pos >= static_cast<size_t>(seq_len)) break;
        ids_out[pos] = static_cast<int32_t>(std::clamp(id, 0, vocab - 1));
        attn_out[pos] = 1.0f;
        resp_out[pos] = 1;
        ++pos;
    }
    valid_count_out = 0;
    for (int i = 1; i < seq_len; ++i) {
        if (resp_out[static_cast<size_t>(i)] != 0) ++valid_count_out;
    }
}

void snapshot_lora_and_adam(ops::AutoModelForCausalLM& model,
                            const ops::Adam& opt,
                            JournalGeneration& gen) {
    gen.adapter_tensors.clear();
    gen.adam_slots.clear();
    const auto named = model.named_trainable_parameters();
    std::vector<std::string> keys;
    keys.reserve(named.size());
    for (const auto& kv : named) keys.push_back(kv.first);
    std::sort(keys.begin(), keys.end());
    for (const auto& key : keys) {
        const auto& t = named.at(key);
        TensorSnapshot ts;
        ts.name = key;
        ts.shape = t->shape();
        const size_t n = static_cast<size_t>(t->numel());
        ts.data.resize(n);
        if (n > 0) std::memcpy(ts.data.data(), t->data<float>(), n * sizeof(float));
        gen.adapter_tensors.push_back(std::move(ts));

        AdamSlotSnapshot slot;
        slot.name = key;
        size_t sstep = 0;
        if (opt.export_slot(t, slot.m, slot.v, sstep)) {
            gen.adam_step = std::max<uint64_t>(gen.adam_step, static_cast<uint64_t>(sstep));
            gen.adam_slots.push_back(std::move(slot));
        }
    }
}

bool restore_lora_and_adam(ops::AutoModelForCausalLM& model,
                           ops::Adam& opt,
                           const JournalGeneration& gen,
                           std::string& out_error) {
    auto named = model.named_trainable_parameters();
    for (const auto& ts : gen.adapter_tensors) {
        auto it = named.find(ts.name);
        if (it == named.end()) {
            out_error = "checkpoint adapter key missing from model";
            return false;
        }
        if (it->second->shape() != ts.shape ||
            static_cast<size_t>(it->second->numel()) != ts.data.size()) {
            out_error = "checkpoint adapter shape mismatch";
            return false;
        }
        if (!ts.data.empty()) {
            std::memcpy(it->second->data<float>(), ts.data.data(), ts.data.size() * sizeof(float));
        }
    }
    for (const auto& slot : gen.adam_slots) {
        auto it = named.find(slot.name);
        if (it == named.end()) continue;
        opt.import_slot(it->second, slot.m, slot.v, static_cast<size_t>(gen.adam_step));
    }
    return true;
}

JobRunResult fail_job(lt_status status, const std::string& msg) {
    return JobRunResult{status, msg, SessionImpl::error_to_json(status, msg)};
}

}  // namespace

uint64_t query_available_memory_bytes() {
#ifdef _WIN32
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) {
        return static_cast<uint64_t>(ms.ullAvailPhys);
    }
    return 0;
#elif defined(__APPLE__)
    mach_port_t host = mach_host_self();
    vm_size_t page_size = 0;
    vm_statistics64_data_t vm_stat{};
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    if (host_page_size(host, &page_size) == KERN_SUCCESS &&
        host_statistics64(host, HOST_VM_INFO64,
                          reinterpret_cast<host_info64_t>(&vm_stat), &count) == KERN_SUCCESS) {
        const uint64_t reclaimable =
            static_cast<uint64_t>(vm_stat.free_count) +
            static_cast<uint64_t>(vm_stat.inactive_count);
        return reclaimable * static_cast<uint64_t>(page_size);
    }
    return 0;
#else
    long pages = ::sysconf(_SC_AVPHYS_PAGES);
    long page_size = ::sysconf(_SC_PAGE_SIZE);
    if (pages > 0 && page_size > 0) {
        return static_cast<uint64_t>(pages) * static_cast<uint64_t>(page_size);
    }
    return 0;
#endif
}

uint64_t query_available_disk_bytes(const std::string& path) {
    std::error_code ec;
    const fs::path p = path.empty() ? fs::path(".") : fs::path(path);
    const fs::path probe = fs::exists(p, ec) ? p : (p.has_parent_path() ? p.parent_path() : fs::path("."));
    const auto sp = fs::space(probe, ec);
    return ec ? 0ULL : static_cast<uint64_t>(sp.available);
}

JobRunResult run_job_plan(const JobRunOptions& opts) {
    if (opts.model_dir.empty() || opts.config_path.empty()) {
        return fail_job(LT_STATUS_INVALID_ARGUMENT, "plan requires --model <dir> and --config <file>");
    }
    std::string cfg_text, io_err;
    if (!read_file_bounded_local(opts.config_path, 1024u * 1024u, cfg_text, io_err)) {
        return fail_job(LT_STATUS_IO_ERROR, io_err);
    }
    lt_plan_config plan = lt_plan_default_config();
    std::string err;
    lt_status st = parse_plan_json(cfg_text, plan, err);
    if (st != LT_STATUS_OK) return fail_job(st, err);

    const auto info = inspect_model_dir(opts.model_dir);
    if (!info.ok) return fail_job(inspect_code_to_status(info.status_code), info.error);

    const auto bd = run_budget_check(info, plan, opts);
    Json j = {
        {"schema", "localtune.cli.v1"},
        {"status", bd.admitted ? "ok" : "error"},
        {"admitted", bd.admitted},
        {"objective", objective_name(plan.objective)},
        {"family", info.family},
        {"limiting_resource", bd.limiting_resource},
        {"reason", bd.reason},
        {"alternative", bd.alternative},
        {"stages", {
            {"base_weights_bytes", bd.stages.base_weights_bytes},
            {"lora_state_bytes", bd.stages.lora_state_bytes},
            {"activation_bytes", bd.stages.activation_bytes},
            {"logits_scratch_bytes", bd.stages.logits_scratch_bytes},
            {"reference_bytes", bd.stages.reference_bytes},
            {"workspace_bytes", bd.stages.workspace_bytes},
            {"cold_load_peak_bytes", bd.stages.cold_load_peak_bytes},
            {"train_step_peak_bytes", bd.stages.train_step_peak_bytes},
            {"checkpoint_disk_bytes", bd.stages.checkpoint_disk_bytes},
            {"os_reserve_bytes", bd.stages.os_reserve_bytes},
            {"effective_limit_bytes", bd.stages.effective_limit_bytes},
            {"predicted_peak_bytes", bd.stages.predicted_peak_bytes}
        }}
    };
    if (!bd.admitted) {
        return JobRunResult{LT_STATUS_BUDGET_REFUSED, bd.reason, j.dump(2)};
    }
    return JobRunResult{LT_STATUS_OK, {}, j.dump(2)};
}

JobRunResult run_job_train(const JobRunOptions& opts, bool resume_existing) {
    if (opts.model_dir.empty() || opts.config_path.empty() ||
        opts.data_path.empty() || opts.job_dir.empty()) {
        return fail_job(LT_STATUS_INVALID_ARGUMENT,
                        "train/resume requires --model, --config, --data, and --job");
    }
    std::string cfg_text, io_err;
    if (!read_file_bounded_local(opts.config_path, 1024u * 1024u, cfg_text, io_err)) {
        return fail_job(LT_STATUS_IO_ERROR, io_err);
    }
    lt_plan_config plan = lt_plan_default_config();
    std::string err;
    lt_status st = parse_plan_json(cfg_text, plan, err);
    if (st != LT_STATUS_OK) return fail_job(st, err);

    const auto info = inspect_model_dir(opts.model_dir);
    if (!info.ok) return fail_job(inspect_code_to_status(info.status_code), info.error);

    // No-load admission gate BEFORE reading weights.
    const auto bd = run_budget_check(info, plan, opts);
    if (!bd.admitted) {
        return fail_job(LT_STATUS_BUDGET_REFUSED, bd.reason + " (" + bd.limiting_resource + ")");
    }

    const std::string fp = model_fingerprint_for(info);
    CheckpointJournal journal(opts.job_dir);
    uint64_t orphans = 0;
    auto ir = journal.initialize_and_recover(orphans);
    if (!ir.ok) return fail_job(journal_code_to_status(ir.status_code), ir.error);

    JournalGeneration prior;
    uint64_t start_step = 0;
    uint64_t next_gen = 1;
    uint64_t parent_gen = 0;
    uint64_t cursor = 0;
    std::vector<size_t> order;
    if (resume_existing) {
        auto lr = journal.load_current(prior, fp);
        if (!lr.ok) return fail_job(journal_code_to_status(lr.status_code), lr.error);
        if (prior.objective != objective_name(plan.objective)) {
            return fail_job(LT_STATUS_DATA_ERROR, "resume objective mismatch");
        }
        start_step = prior.global_step;
        cursor = prior.sampler_cursor;
        order = prior.sampler_order;
        parent_gen = prior.generation;
        next_gen = prior.generation + 1;
    }

    try {
        ops::AutoModelLoadOptions mopts;
        mopts.verbose = false;
        mopts.safetensors_options.verbose = false;
        auto model = ops::AutoModelForCausalLM::from_pretrained(opts.model_dir, mopts);
        auto tok = ops::TokenizerFactory::from_pretrained(opts.model_dir);

        ops::AutoLoraConfig lcfg;
        lcfg.rank = plan.lora_rank;
        lcfg.alpha = plan.lora_alpha;
        lcfg.dropout = 0.0f;
        lcfg.seed = plan.seed;
        model->init_lora(lcfg);

        ops::AdamConfig adam_cfg;
        adam_cfg.learning_rate = 5e-3f;
        adam_cfg.weight_decay = 0.0f;
        adam_cfg.clip_grad_norm = 1.0f;
        ops::Adam opt(adam_cfg);

        if (resume_existing) {
            std::string rerr;
            if (!restore_lora_and_adam(*model, opt, prior, rerr)) {
                return fail_job(LT_STATUS_DATA_ERROR, rerr);
            }
        }

        auto train_params = model->trainable_parameters();
        if (train_params.empty()) {
            return fail_job(LT_STATUS_INTERNAL_ERROR, "model has zero trainable LoRA parameters");
        }

        const int32_t target_updates = std::max<int32_t>(1, opts.max_updates);
        const int32_t pause_at = opts.pause_after_update > 0 ? opts.pause_after_update : 0;
        double last_loss = 0.0;
        uint64_t step = start_step;
        bool paused = false;

        if (plan.objective == LT_OBJECTIVE_SFT_LORA) {
            auto parsed = parse_sft_jsonl_file(opts.data_path);
            if (!parsed.ok) return fail_job(LT_STATUS_DATA_ERROR, parsed.message);
            if (order.size() != parsed.records.size()) {
                order.resize(parsed.records.size());
                std::iota(order.begin(), order.end(), 0);
                std::mt19937_64 rng(plan.seed);
                std::shuffle(order.begin(), order.end(), rng);
                cursor = 0;
            }
            for (int32_t i = 0; i < target_updates; ++i) {
                const auto& rec = parsed.records[order[cursor % order.size()]];
                ++cursor;
                ops::TensorPtr ids, mask, labels;
                std::string eerr;
                if (!encode_sft_example(*tok, rec.prompt, rec.completion, plan.sequence_length,
                                        ids, mask, labels, eerr)) {
                    return fail_job(LT_STATUS_DATA_ERROR, eerr);
                }
                auto hidden = model->forward_hidden(ids, mask);
                auto head = model->lm_head_weight_for_loss();
                auto loss = ops::streaming_lm_cross_entropy(hidden, head, labels, -100, "mean");
                last_loss = loss->data<float>()[0];
                if (!std::isfinite(last_loss)) {
                    ops::autograd::Engine::instance().clear_graph();
                    opt.zero_grad(train_params);
                    return fail_job(LT_STATUS_NUMERIC_ERROR, "non-finite SFT loss");
                }
                loss->backward();
                opt.clip_grad_norm(train_params, 1.0f);
                std::vector<ops::TensorPtr> grads;
                grads.reserve(train_params.size());
                for (const auto& p : train_params) grads.push_back(p->grad());
                opt.step(train_params, grads);
                opt.zero_grad(train_params);
                ops::autograd::Engine::instance().clear_graph();
                ++step;
                if (pause_at > 0 && static_cast<int32_t>(step - start_step) >= pause_at) {
                    paused = true;
                    break;
                }
            }
        } else if (plan.objective == LT_OBJECTIVE_DPO_LORA) {
            auto parsed = parse_dpo_jsonl_file(opts.data_path);
            if (!parsed.ok) return fail_job(LT_STATUS_DATA_ERROR, parsed.message);
            if (order.size() != parsed.records.size()) {
                order.resize(parsed.records.size());
                std::iota(order.begin(), order.end(), 0);
                std::mt19937_64 rng(plan.seed);
                std::shuffle(order.begin(), order.end(), rng);
                cursor = 0;
            }
            // Frozen reference scores use initial model state before updates.
            auto ref_model = ops::AutoModelForCausalLM::from_pretrained(opts.model_dir, mopts);
            for (int32_t i = 0; i < target_updates; ++i) {
                const auto& rec = parsed.records[order[cursor % order.size()]];
                ++cursor;
                std::vector<int32_t> ci, cr, ri, rr;
                std::vector<float> ca, ra;
                int cv = 0, rv = 0;
                encode_prompt_resp_row(*tok, rec.prompt, rec.chosen, plan.sequence_length, ci, ca, cr, cv);
                encode_prompt_resp_row(*tok, rec.prompt, rec.rejected, plan.sequence_length, ri, ra, rr, rv);
                if (cv == 0 || rv == 0) {
                    return fail_job(LT_STATUS_DATA_ERROR, "EMPTY_RESPONSE_MASK: DPO response truncated empty");
                }
                ops::PreferenceBatch pb;
                pb.batch_size = 1;
                pb.sequence_length = plan.sequence_length;
                pb.valid_response_token_count = cv + rv;
                pb.chosen_input_ids = make_i32_2d(1, plan.sequence_length, ci);
                pb.chosen_attention_mask = make_f32_2d(1, plan.sequence_length, ca);
                pb.chosen_response_mask = make_i32_2d(1, plan.sequence_length, cr);
                pb.rejected_input_ids = make_i32_2d(1, plan.sequence_length, ri);
                pb.rejected_attention_mask = make_f32_2d(1, plan.sequence_length, ra);
                pb.rejected_response_mask = make_i32_2d(1, plan.sequence_length, rr);
                const auto scores = ops::score_preference_logps(*ref_model, pb);
                auto ch_h = model->forward_hidden(pb.chosen_input_ids, pb.chosen_attention_mask);
                auto rj_h = model->forward_hidden(pb.rejected_input_ids, pb.rejected_attention_mask);
                auto head = model->lm_head_weight_for_loss();
                auto loss = ops::streaming_dpo_loss_with_ref_logps(
                    ch_h, rj_h, head, scores.chosen_logps, scores.rejected_logps,
                    pb.chosen_input_ids, pb.rejected_input_ids,
                    pb.chosen_response_mask, pb.rejected_response_mask, 0.1f);
                last_loss = loss->data<float>()[0];
                if (!std::isfinite(last_loss)) {
                    ops::autograd::Engine::instance().clear_graph();
                    opt.zero_grad(train_params);
                    return fail_job(LT_STATUS_NUMERIC_ERROR, "non-finite DPO loss");
                }
                loss->backward();
                opt.clip_grad_norm(train_params, 1.0f);
                std::vector<ops::TensorPtr> grads;
                grads.reserve(train_params.size());
                for (const auto& p : train_params) grads.push_back(p->grad());
                opt.step(train_params, grads);
                opt.zero_grad(train_params);
                ops::autograd::Engine::instance().clear_graph();
                ++step;
                if (pause_at > 0 && static_cast<int32_t>(step - start_step) >= pause_at) {
                    paused = true;
                    break;
                }
            }
        } else {
            // KTO canonical logical group of >= 2 rows with (i + n - 1) % n rotation.
            auto parsed = parse_kto_jsonl_file(opts.data_path);
            if (!parsed.ok) return fail_job(LT_STATUS_DATA_ERROR, parsed.message);
            if (parsed.records.size() < 2) {
                return fail_job(LT_STATUS_DATA_ERROR, "KTO requires at least 2 samples per logical group");
            }
            if (order.size() != parsed.records.size()) {
                order.resize(parsed.records.size());
                std::iota(order.begin(), order.end(), 0);
                std::mt19937_64 rng(plan.seed);
                std::shuffle(order.begin(), order.end(), rng);
                cursor = 0;
            }
            auto ref_model = ops::AutoModelForCausalLM::from_pretrained(opts.model_dir, mopts);
            const int n = std::max<int>(2, std::min<int>(plan.batch_size, static_cast<int>(parsed.records.size())));
            const int S = plan.sequence_length;
            for (int32_t i = 0; i < target_updates; ++i) {
                std::vector<int32_t> ids_flat(static_cast<size_t>(n * S));
                std::vector<float> attn_flat(static_cast<size_t>(n * S));
                std::vector<int32_t> resp_flat(static_cast<size_t>(n * S));
                std::vector<int32_t> kl_ids_flat(static_cast<size_t>(n * S));
                std::vector<float> kl_attn_flat(static_cast<size_t>(n * S));
                std::vector<int32_t> kl_resp_flat(static_cast<size_t>(n * S));
                std::vector<float> labels;
                std::vector<size_t> group_idx;
                group_idx.reserve(static_cast<size_t>(n));
                for (int r = 0; r < n; ++r) {
                    group_idx.push_back(order[(cursor + static_cast<size_t>(r)) % order.size()]);
                }
                cursor += static_cast<size_t>(n);
                int valid_m = 0, valid_kl = 0;
                for (int r = 0; r < n; ++r) {
                    const auto& rec = parsed.records[group_idx[static_cast<size_t>(r)]];
                    const auto& kl_rec = parsed.records[group_idx[static_cast<size_t>((r + n - 1) % n)]];
                    std::vector<int32_t> ri, rr, ki, kr;
                    std::vector<float> ra, ka;
                    int vm = 0, vk = 0;
                    encode_prompt_resp_row(*tok, rec.prompt, rec.completion, S, ri, ra, rr, vm);
                    encode_prompt_resp_row(*tok, rec.prompt, kl_rec.completion, S, ki, ka, kr, vk);
                    if (vm == 0 || vk == 0) {
                        return fail_job(LT_STATUS_DATA_ERROR, "EMPTY_RESPONSE_MASK: KTO completion truncated empty");
                    }
                    valid_m += vm;
                    valid_kl += vk;
                    std::memcpy(ids_flat.data() + r * S, ri.data(), static_cast<size_t>(S) * sizeof(int32_t));
                    std::memcpy(attn_flat.data() + r * S, ra.data(), static_cast<size_t>(S) * sizeof(float));
                    std::memcpy(resp_flat.data() + r * S, rr.data(), static_cast<size_t>(S) * sizeof(int32_t));
                    std::memcpy(kl_ids_flat.data() + r * S, ki.data(), static_cast<size_t>(S) * sizeof(int32_t));
                    std::memcpy(kl_attn_flat.data() + r * S, ka.data(), static_cast<size_t>(S) * sizeof(float));
                    std::memcpy(kl_resp_flat.data() + r * S, kr.data(), static_cast<size_t>(S) * sizeof(int32_t));
                    labels.push_back(rec.desirable ? 1.0f : -1.0f);
                }
                ops::KTOBatch kb;
                kb.batch_size = n;
                kb.sequence_length = S;
                kb.valid_response_token_count = valid_m;
                kb.valid_kl_response_token_count = valid_kl;
                kb.input_ids = make_i32_2d(n, S, ids_flat);
                kb.attention_mask = make_f32_2d(n, S, attn_flat);
                kb.response_mask = make_i32_2d(n, S, resp_flat);
                kb.kl_input_ids = make_i32_2d(n, S, kl_ids_flat);
                kb.kl_attention_mask = make_f32_2d(n, S, kl_attn_flat);
                kb.kl_response_mask = make_i32_2d(n, S, kl_resp_flat);
                kb.labels = labels;
                const auto kscores = ops::score_kto_logps(*ref_model, kb);
                auto h = model->forward_hidden(kb.input_ids, kb.attention_mask);
                auto kh = model->forward_hidden(kb.kl_input_ids, kb.kl_attention_mask);
                auto head = model->lm_head_weight_for_loss();
                auto loss = ops::streaming_kto_loss_with_ref_logps_and_kl(
                    h, kh, head, kscores.response_logps, kscores.kl_response_logps,
                    kb.input_ids, kb.kl_input_ids, kb.response_mask, kb.kl_response_mask,
                    kb.labels, 0.1f, 1.0f, 1.0f);
                last_loss = loss->data<float>()[0];
                if (!std::isfinite(last_loss)) {
                    ops::autograd::Engine::instance().clear_graph();
                    opt.zero_grad(train_params);
                    return fail_job(LT_STATUS_NUMERIC_ERROR, "non-finite KTO loss");
                }
                loss->backward();
                opt.clip_grad_norm(train_params, 1.0f);
                std::vector<ops::TensorPtr> grads;
                grads.reserve(train_params.size());
                for (const auto& p : train_params) grads.push_back(p->grad());
                opt.step(train_params, grads);
                opt.zero_grad(train_params);
                ops::autograd::Engine::instance().clear_graph();
                ++step;
                if (pause_at > 0 && static_cast<int32_t>(step - start_step) >= pause_at) {
                    paused = true;
                    break;
                }
            }
        }

        JournalGeneration out_gen;
        out_gen.generation = next_gen;
        out_gen.parent_generation = parent_gen;
        out_gen.model_fingerprint = fp;
        out_gen.objective = objective_name(plan.objective);
        out_gen.lifecycle = paused ? "paused" : "candidate";
        out_gen.global_step = step;
        out_gen.epoch = 1;
        out_gen.sampler_cursor = cursor;
        out_gen.rng_seed = plan.seed;
        out_gen.grad_accumulation_steps = plan.grad_accumulation_steps;
        out_gen.sampler_order = order;
        out_gen.has_eval_loss = true;
        out_gen.eval_loss = last_loss;
        snapshot_lora_and_adam(*model, opt, out_gen);

        auto cr = journal.commit_generation(out_gen, /*promote_active=*/true);
        if (!cr.ok) return fail_job(journal_code_to_status(cr.status_code), cr.error);

        Json out = {
            {"schema", "localtune.cli.v1"},
            {"status", "ok"},
            {"state", paused ? "paused" : "candidate"},
            {"objective", out_gen.objective},
            {"generation", out_gen.generation},
            {"parent_generation", out_gen.parent_generation},
            {"global_step", out_gen.global_step},
            {"adam_step", out_gen.adam_step},
            {"sampler_cursor", out_gen.sampler_cursor},
            {"last_loss", last_loss},
            {"orphans_recovered", orphans},
            {"resumed", resume_existing}
        };
        return JobRunResult{LT_STATUS_OK, {}, out.dump(2)};
    } catch (const std::invalid_argument&) {
        return fail_job(LT_STATUS_DATA_ERROR, "training rejected invalid input configuration");
    } catch (const std::exception&) {
        return fail_job(LT_STATUS_INTERNAL_ERROR, "training execution failed");
    }
}

JobRunResult run_job_evaluate(const JobRunOptions& opts) {
    if (opts.model_dir.empty() || opts.data_path.empty() || opts.job_dir.empty()) {
        return fail_job(LT_STATUS_INVALID_ARGUMENT, "evaluate requires --model, --data, and --job");
    }
    const auto info = inspect_model_dir(opts.model_dir);
    if (!info.ok) return fail_job(inspect_code_to_status(info.status_code), info.error);
    CheckpointJournal journal(opts.job_dir);
    JournalGeneration gen;
    auto lr = journal.load_current(gen, model_fingerprint_for(info));
    if (!lr.ok) return fail_job(journal_code_to_status(lr.status_code), lr.error);

    auto parsed = parse_sft_jsonl_file(opts.data_path);
    if (!parsed.ok) return fail_job(LT_STATUS_DATA_ERROR, parsed.message);

    try {
        ops::AutoModelLoadOptions mopts;
        mopts.verbose = false;
        mopts.safetensors_options.verbose = false;
        auto model = ops::AutoModelForCausalLM::from_pretrained(opts.model_dir, mopts);
        auto tok = ops::TokenizerFactory::from_pretrained(opts.model_dir);
        ops::AutoLoraConfig lcfg;
        lcfg.rank = 2;
        lcfg.alpha = 4.0f;
        lcfg.dropout = 0.0f;
        // Infer rank from first saved lora_A tensor when available.
        for (const auto& t : gen.adapter_tensors) {
            if (t.name.find("lora_A") != std::string::npos && t.shape.size() == 2) {
                lcfg.rank = static_cast<int>(t.shape[1]);
                lcfg.alpha = static_cast<float>(lcfg.rank * 2);
                break;
            }
        }
        model->init_lora(lcfg);
        ops::Adam opt(ops::AdamConfig{});
        std::string rerr;
        if (!restore_lora_and_adam(*model, opt, gen, rerr)) {
            return fail_job(LT_STATUS_DATA_ERROR, rerr);
        }
        double sum_loss = 0.0;
        size_t evaluated = 0;
        const int seq_len = static_cast<int>(std::min<int64_t>(info.max_position_embeddings > 0 ? info.max_position_embeddings : 32, 32));
        {
            ops::autograd::GradModeGuard no_grad(false);
            for (const auto& rec : parsed.records) {
                ops::TensorPtr ids, mask, labels;
                std::string eerr;
                if (!encode_sft_example(*tok, rec.prompt, rec.completion, seq_len, ids, mask, labels, eerr)) {
                    return fail_job(LT_STATUS_DATA_ERROR, eerr);
                }
                auto loss = ops::streaming_lm_cross_entropy(
                    model->forward_hidden(ids, mask), model->lm_head_weight_for_loss(), labels, -100, "mean");
                sum_loss += loss->data<float>()[0];
                ++evaluated;
            }
        }
        const double mean_loss = evaluated > 0 ? (sum_loss / static_cast<double>(evaluated)) : 0.0;
        Json out = {
            {"schema", "localtune.cli.v1"},
            {"status", "ok"},
            {"split", opts.split},
            {"generation", gen.generation},
            {"examples", evaluated},
            {"mean_loss", mean_loss}
        };
        return JobRunResult{LT_STATUS_OK, {}, out.dump(2)};
    } catch (const std::exception&) {
        return fail_job(LT_STATUS_INTERNAL_ERROR, "evaluation failed");
    }
}

JobRunResult run_job_activate(const JobRunOptions& opts, uint64_t generation) {
    if (opts.job_dir.empty()) {
        return fail_job(LT_STATUS_INVALID_ARGUMENT, "activate requires --job <dir>");
    }
    CheckpointJournal journal(opts.job_dir);
    const uint64_t target = generation > 0 ? generation : journal.current_generation();
    if (target == 0) {
        return fail_job(LT_STATUS_DATA_ERROR, "no generation available to activate");
    }
    auto ar = journal.activate_generation(target);
    if (!ar.ok) return fail_job(journal_code_to_status(ar.status_code), ar.error);
    Json out = {
        {"schema", "localtune.cli.v1"},
        {"status", "ok"},
        {"state", "active"},
        {"generation", target},
        {"previous_active", journal.previous_active_generation()}
    };
    return JobRunResult{LT_STATUS_OK, {}, out.dump(2)};
}

JobRunResult run_job_rollback(const JobRunOptions& opts) {
    if (opts.job_dir.empty()) {
        return fail_job(LT_STATUS_INVALID_ARGUMENT, "rollback requires --job <dir>");
    }
    CheckpointJournal journal(opts.job_dir);
    auto rr = journal.rollback();
    if (!rr.ok) return fail_job(journal_code_to_status(rr.status_code), rr.error);
    Json out = {
        {"schema", "localtune.cli.v1"},
        {"status", "ok"},
        {"state", "active"},
        {"generation", journal.current_generation()}
    };
    return JobRunResult{LT_STATUS_OK, {}, out.dump(2)};
}

JobRunResult run_job_delete(const JobRunOptions& opts) {
    if (opts.job_dir.empty()) {
        return fail_job(LT_STATUS_INVALID_ARGUMENT, "delete requires --job <dir>");
    }
    CheckpointJournal journal(opts.job_dir);
    auto er = journal.erase(opts.confirm_synthetic);
    if (!er.ok) return fail_job(journal_code_to_status(er.status_code), er.error);
    Json out = {
        {"schema", "localtune.cli.v1"},
        {"status", "ok"},
        {"deleted", true}
    };
    return JobRunResult{LT_STATUS_OK, {}, out.dump(2)};
}

JobRunResult run_job_benchmark(const JobRunOptions& opts) {
    if (opts.model_dir.empty() || opts.config_path.empty()) {
        return fail_job(LT_STATUS_INVALID_ARGUMENT, "benchmark requires --model <dir> and --config <file>");
    }
    auto plan_res = run_job_plan(opts);
    if (plan_res.status != LT_STATUS_OK) return plan_res;
    try {
        const auto t0 = std::chrono::steady_clock::now();
        ops::AutoModelLoadOptions mopts;
        mopts.verbose = false;
        mopts.safetensors_options.verbose = false;
        auto model = ops::AutoModelForCausalLM::from_pretrained(opts.model_dir, mopts);
        const auto t1 = std::chrono::steady_clock::now();
        ops::AutoLoraConfig lcfg;
        lcfg.rank = 2;
        lcfg.alpha = 4.0f;
        lcfg.dropout = 0.0f;
        model->init_lora(lcfg);
        auto ids = make_i32_2d(1, 4, {1, 2, 3, 4});
        auto mask = make_f32_2d(1, 4, {1, 1, 1, 1});
        auto labels = make_i32_2d(1, 4, {-100, -100, 3, 4});
        const auto t2 = std::chrono::steady_clock::now();
        auto loss = ops::streaming_lm_cross_entropy(
            model->forward_hidden(ids, mask), model->lm_head_weight_for_loss(), labels, -100, "mean");
        loss->backward();
        ops::autograd::Engine::instance().clear_graph();
        const auto t3 = std::chrono::steady_clock::now();
        const double load_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        const double step_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
        Json out = {
            {"schema", "localtune.cli.v1"},
            {"status", "ok"},
            {"cold_load_ms", load_ms},
            {"single_step_ms", step_ms},
            {"peak_process_bytes", ops::utils::get_memory_usage()},
#if defined(USE_BLAS)
            {"blas_enabled", true}
#else
            {"blas_enabled", false}
#endif
        };
        return JobRunResult{LT_STATUS_OK, {}, out.dump(2)};
    } catch (const std::exception&) {
        return fail_job(LT_STATUS_INTERNAL_ERROR, "benchmark failed");
    }
}

}  // namespace localtune::runtime
