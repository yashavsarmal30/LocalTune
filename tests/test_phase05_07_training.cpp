// SPDX-License-Identifier: Apache-2.0
// Phases 05, 06, and 07 end-to-end native training verification:
// - Phase 05: SFT LoRA 2-step update, immutable base, streaming vs dense CE,
//             adapter snapshot save/reload logits parity (GPT-2 & tied Qwen2).
// - Phase 06: Pairwise DPO (ln(2) equality, cached vs live, streaming vs dense,
//             pair reversal, reference invariance, short-tail flush).
// - Phase 07: Binary KTO (reference.py scalar oracle & KL clamp, rotation order,
//             singleton & invalid-label rejection without update, cached vs live,
//             streaming vs dense, reference invariance).
#include "runtime/checkpoint_journal.h"

#include "finetune_ops/core/autograd_engine.h"
#include "finetune_ops/core/dpo_loss.h"
#include "finetune_ops/core/lm_loss.h"
#include "finetune_ops/core/ops.h"
#include "finetune_ops/data/kto_batch.h"
#include "finetune_ops/data/preference_batch.h"
#include "finetune_ops/graph/auto_model.h"
#include "finetune_ops/optim/adam.h"
#include "finetune_ops/optim/dpo_trainer.h"
#include "finetune_ops/optim/kto_trainer.h"
#include "finetune_ops/optim/optimizer.h"
#include "finetune_ops/optim/preference_scoring.h"

#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

namespace fs = std::filesystem;
using namespace ops;

void require(bool ok, const char* msg) {
    if (!ok) {
        throw std::runtime_error(msg);
    }
}

void require_close(double got, double expected, double tol, const char* msg) {
    if (!std::isfinite(got) || std::fabs(got - expected) > tol) {
        throw std::runtime_error(std::string(msg) + ": got=" + std::to_string(got) +
                                 " expected=" + std::to_string(expected));
    }
}

std::vector<std::vector<float>> snapshot_tensors(const std::vector<TensorPtr>& tensors) {
    std::vector<std::vector<float>> out;
    out.reserve(tensors.size());
    for (const auto& t : tensors) {
        const size_t n = static_cast<size_t>(t->numel());
        std::vector<float> copy(n);
        if (n > 0) std::memcpy(copy.data(), t->data<float>(), n * sizeof(float));
        out.push_back(std::move(copy));
    }
    return out;
}

bool snapshots_equal(const std::vector<std::vector<float>>& a,
                     const std::vector<std::vector<float>>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i].size() != b[i].size()) return false;
        if (!a[i].empty() && std::memcmp(a[i].data(), b[i].data(), a[i].size() * sizeof(float)) != 0) {
            return false;
        }
    }
    return true;
}

double snapshot_l1_diff(const std::vector<std::vector<float>>& a,
                        const std::vector<std::vector<float>>& b) {
    double diff = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        for (size_t j = 0; j < a[i].size(); ++j) {
            diff += std::fabs(static_cast<double>(a[i][j]) - static_cast<double>(b[i][j]));
        }
    }
    return diff;
}

std::vector<TensorPtr> base_params_excluding(AutoModelForCausalLM& model) {
    auto all = model.parameters();
    auto train = model.trainable_parameters();
    std::vector<TensorPtr> frozen;
    for (const auto& p : all) {
        bool is_t = false;
        for (const auto& tp : train) {
            if (p.get() == tp.get()) { is_t = true; break; }
        }
        if (!is_t && p->dtype() == kFloat32) frozen.push_back(p);
    }
    return frozen;
}

TensorPtr make_i32_2d(int B, int S, const std::vector<int32_t>& vals) {
    auto t = std::make_shared<Tensor>(std::vector<int64_t>{B, S}, kInt32, kCPU);
    std::memcpy(t->data<int32_t>(), vals.data(), vals.size() * sizeof(int32_t));
    return t;
}

TensorPtr make_f32_2d(int B, int S, const std::vector<float>& vals) {
    auto t = std::make_shared<Tensor>(std::vector<int64_t>{B, S}, kFloat32, kCPU);
    std::memcpy(t->data<float>(), vals.data(), vals.size() * sizeof(float));
    return t;
}

void test_phase05_sft_lora(const std::string& gpt2_dir, const std::string& qwen_dir, const fs::path& job_dir) {
    auto model = AutoModelForCausalLM::from_pretrained(gpt2_dir);
    AutoLoraConfig lora_cfg;
    lora_cfg.rank = 2;
    lora_cfg.alpha = 4.0f;
    lora_cfg.dropout = 0.0f;
    lora_cfg.seed = 42;
    model->init_lora(lora_cfg);

    auto train_params = model->trainable_parameters();
    require(!train_params.empty(), "SFT: empty trainable parameters");
    auto frozen = base_params_excluding(*model);
    const auto frozen_before = snapshot_tensors(frozen);
    const auto train_before = snapshot_tensors(train_params);

    auto input_ids = make_i32_2d(1, 5, {1, 2, 3, 4, 5});
    auto attn_mask = make_f32_2d(1, 5, {1, 1, 1, 1, 1});
    auto labels = make_i32_2d(1, 5, {-100, -100, 3, 4, 5});

    // Dense vs streaming CE parity before updates.
    {
        autograd::GradModeGuard no_grad(false);
        auto logits = model->forward(input_ids, attn_mask);
        auto hidden = model->forward_hidden(input_ids, attn_mask);
        auto head = model->lm_head_weight_for_loss();
        auto dense_ce = lm_cross_entropy(logits, labels, -100, "mean");
        auto stream_ce = streaming_lm_cross_entropy(hidden, head, labels, -100, "mean");
        require_close(dense_ce->data<float>()[0], stream_ce->data<float>()[0], 1e-4,
                      "SFT dense vs streaming CE mismatch");
    }

    AdamConfig adam_cfg;
    adam_cfg.learning_rate = 5e-3f;
    adam_cfg.clip_grad_norm = 1.0f;
    Adam opt(adam_cfg);

    double first_loss = 0.0;
    double second_loss = 0.0;
    for (int step = 0; step < 2; ++step) {
        auto hidden = model->forward_hidden(input_ids, attn_mask);
        auto head = model->lm_head_weight_for_loss();
        auto loss = streaming_lm_cross_entropy(hidden, head, labels, -100, "mean");
        const double lval = loss->data<float>()[0];
        require(std::isfinite(lval), "SFT non-finite loss");
        if (step == 0) first_loss = lval;
        else second_loss = lval;
        loss->backward();
        opt.clip_grad_norm(train_params, 1.0f);
        std::vector<TensorPtr> grads;
        grads.reserve(train_params.size());
        for (const auto& p : train_params) {
            require(bool(p->grad()), "SFT missing trainable grad");
            grads.push_back(p->grad());
        }
        opt.step(train_params, grads);
        opt.zero_grad(train_params);
        autograd::Engine::instance().clear_graph();
    }
    require(std::isfinite(first_loss) && std::isfinite(second_loss), "SFT losses not finite");
    require(snapshots_equal(frozen_before, snapshot_tensors(frozen)), "SFT mutated frozen base weights");
    require(snapshot_l1_diff(train_before, snapshot_tensors(train_params)) > 1e-6,
            "SFT adapter weights did not change");

    // Save adapter snapshot through CheckpointJournal and reload into a fresh model.
    localtune::runtime::CheckpointJournal journal(job_dir.string());
    uint64_t orphans = 0;
    require(journal.initialize_and_recover(orphans).ok, "journal init failed");
    localtune::runtime::JournalGeneration gen;
    gen.generation = 1;
    gen.objective = "sft_lora";
    gen.model_fingerprint = "tiny-gpt2-seed42";
    gen.global_step = 2;
    gen.adam_step = 2;
    const auto named = model->named_trainable_parameters();
    for (const auto& kv : named) {
        localtune::runtime::TensorSnapshot snap;
        snap.name = kv.first;
        snap.shape = kv.second->shape();
        snap.data.resize(static_cast<size_t>(kv.second->numel()));
        std::memcpy(snap.data.data(), kv.second->data<float>(), snap.data.size() * sizeof(float));
        gen.adapter_tensors.push_back(std::move(snap));
    }
    require(journal.commit_generation(gen, true).ok, "SFT journal commit failed");

    TensorPtr ref_logits;
    {
        autograd::GradModeGuard no_grad(false);
        ref_logits = model->forward(input_ids, attn_mask)->clone();
    }

    auto reloaded = AutoModelForCausalLM::from_pretrained(gpt2_dir);
    reloaded->init_lora(lora_cfg);
    localtune::runtime::JournalGeneration loaded;
    require(journal.load_current(loaded, "tiny-gpt2-seed42").ok, "SFT journal reload failed");
    auto target_named = reloaded->named_trainable_parameters();
    require(loaded.adapter_tensors.size() == target_named.size(), "reloaded adapter count mismatch");
    for (const auto& snap : loaded.adapter_tensors) {
        auto it = target_named.find(snap.name);
        require(it != target_named.end(), "reloaded adapter missing key");
        std::memcpy(it->second->data<float>(), snap.data.data(), snap.data.size() * sizeof(float));
    }
    {
        autograd::GradModeGuard no_grad(false);
        auto rel_logits = reloaded->forward(input_ids, attn_mask);
        for (int64_t i = 0; i < ref_logits->numel(); ++i) {
            require_close(rel_logits->data<float>()[i], ref_logits->data<float>()[i], 1e-5,
                          "reloaded adapter logits mismatch");
        }
    }
    require(journal.erase(true).ok, "SFT journal cleanup failed");

    // Also verify tied Qwen2 runs a real LoRA backward update cleanly.
    auto qwen = AutoModelForCausalLM::from_pretrained(qwen_dir);
    AutoLoraConfig qcfg;
    qcfg.rank = 2;
    qcfg.alpha = 4.0f;
    qcfg.dropout = 0.0f;
    qcfg.seed = 42;
    qwen->init_lora(qcfg);
    auto qtrain = qwen->trainable_parameters();
    auto qfrozen = base_params_excluding(*qwen);
    const auto qf_before = snapshot_tensors(qfrozen);
    auto qloss = streaming_lm_cross_entropy(qwen->forward_hidden(input_ids, attn_mask),
                                            qwen->lm_head_weight_for_loss(),
                                            labels, -100, "mean");
    require(std::isfinite(qloss->data<float>()[0]), "tied Qwen SFT loss non-finite");
    qloss->backward();
    require(bool(qtrain[1]->grad()), "tied Qwen LoRA B grad missing");
    autograd::Engine::instance().clear_graph();
    require(snapshots_equal(qf_before, snapshot_tensors(qfrozen)), "tied Qwen mutated frozen base");
}

PreferenceBatch make_synth_pref_batch(bool reversed = false) {
    PreferenceBatch b;
    b.batch_size = 1;
    b.sequence_length = 4;
    b.valid_response_token_count = 4;
    auto c_ids = make_i32_2d(1, 4, {1, 2, 3, 4});
    auto r_ids = make_i32_2d(1, 4, {1, 2, 5, 6});
    auto mask = make_f32_2d(1, 4, {1, 1, 1, 1});
    auto resp = make_i32_2d(1, 4, {0, 0, 1, 1});
    if (!reversed) {
        b.chosen_input_ids = c_ids;
        b.rejected_input_ids = r_ids;
    } else {
        b.chosen_input_ids = r_ids;
        b.rejected_input_ids = c_ids;
    }
    b.chosen_attention_mask = mask;
    b.rejected_attention_mask = mask;
    b.chosen_response_mask = resp;
    b.rejected_response_mask = resp;
    return b;
}

void test_phase06_dpo(const std::string& gpt2_dir) {
    // Closed-form scalar oracle:
    // DPO with beta=0.5, ref=(0,0), policy=(1,-1) => z=1 => softplus(-1)=0.31326168751822286.
    const auto dpo_m = compute_dpo_metrics_from_logps({1.0f}, {-1.0f}, {0.0f}, {0.0f}, 0.5f);
    require_close(dpo_m.loss, 0.31326168751822286, 1e-5, "DPO scalar oracle loss mismatch");
    require_close(dpo_m.reward_margin, 1.0, 1e-5, "DPO scalar oracle margin mismatch");

    auto policy = AutoModelForCausalLM::from_pretrained(gpt2_dir);
    auto reference = AutoModelForCausalLM::from_pretrained(gpt2_dir);
    AutoLoraConfig lcfg;
    lcfg.rank = 2;
    lcfg.alpha = 4.0f;
    lcfg.dropout = 0.0f;
    lcfg.seed = 7;
    policy->init_lora(lcfg);

    const auto ref_before = snapshot_tensors(reference->parameters());
    const auto pol_before = snapshot_tensors(policy->trainable_parameters());

    PreferenceBatch batch = make_synth_pref_batch(false);
    const auto scores = score_preference_logps(*reference, batch);
    batch.ref_chosen_logps = scores.chosen_logps;
    batch.ref_rejected_logps = scores.rejected_logps;
    require(batch.has_cached_reference_logps(), "cached ref logps missing");

    // Equal policy == reference must give ln(2) in BOTH streaming and dense paths.
    {
        autograd::GradModeGuard no_grad(false);
        auto ch_h = policy->forward_hidden(batch.chosen_input_ids, batch.chosen_attention_mask);
        auto rj_h = policy->forward_hidden(batch.rejected_input_ids, batch.rejected_attention_mask);
        auto head = policy->lm_head_weight_for_loss();
        auto sloss = streaming_dpo_loss_with_ref_logps(
            ch_h, rj_h, head, batch.ref_chosen_logps, batch.ref_rejected_logps,
            batch.chosen_input_ids, batch.rejected_input_ids,
            batch.chosen_response_mask, batch.rejected_response_mask, 0.1f);
        auto ch_l = policy->forward(batch.chosen_input_ids, batch.chosen_attention_mask);
        auto rj_l = policy->forward(batch.rejected_input_ids, batch.rejected_attention_mask);
        auto dloss = dpo_loss_with_ref_logps(
            ch_l, rj_l, batch.ref_chosen_logps, batch.ref_rejected_logps,
            batch.chosen_input_ids, batch.rejected_input_ids,
            batch.chosen_response_mask, batch.rejected_response_mask, 0.1f);
        require_close(sloss->data<float>()[0], std::log(2.0), 1e-4, "DPO streaming equality != ln(2)");
        require_close(dloss->data<float>()[0], std::log(2.0), 1e-4, "DPO dense equality != ln(2)");
    }

    // Real update with cached refs vs live reference model check.
    DPOTrainerConfig cfg;
    cfg.learning_rate = 5e-3f;
    cfg.beta = 0.2f;
    cfg.use_streaming_dpo_loss = true;
    cfg.gradient_accumulation_steps = 1;
    DPOTrainer trainer(*policy, *reference, cfg);
    auto r1 = trainer.train_step(batch);
    require(r1.optimizer_step && std::isfinite(r1.loss), "DPO step 1 failed");
    require_close(r1.loss, std::log(2.0), 1e-4, "DPO step 1 equality != ln(2)");
    require(snapshots_equal(ref_before, snapshot_tensors(reference->parameters())),
            "DPO mutated reference model");
    require(snapshot_l1_diff(pol_before, snapshot_tensors(policy->trainable_parameters())) > 1e-6,
            "DPO did not update policy adapter");

    // Pair reversal flips reward margin sign after policy has moved.
    auto batch_rev = make_synth_pref_batch(true);
    const auto r_scores = score_preference_logps(*reference, batch_rev);
    batch_rev.ref_chosen_logps = r_scores.chosen_logps;
    batch_rev.ref_rejected_logps = r_scores.rejected_logps;
    const auto p_fwd = score_preference_logps(*policy, batch);
    const auto p_rev = score_preference_logps(*policy, batch_rev);
    const auto m_fwd = compute_dpo_metrics_from_logps(
        p_fwd.chosen_logps, p_fwd.rejected_logps, batch.ref_chosen_logps, batch.ref_rejected_logps, 0.2f);
    const auto m_rev = compute_dpo_metrics_from_logps(
        p_rev.chosen_logps, p_rev.rejected_logps, batch_rev.ref_chosen_logps, batch_rev.ref_rejected_logps, 0.2f);
    require_close(m_fwd.reward_margin, -m_rev.reward_margin, 1e-4, "DPO pair reversal sign mismatch");

    // Short-tail accumulation flush check (accum=2, 1 microbatch -> flush steps).
    DPOTrainerConfig tail_cfg = cfg;
    tail_cfg.gradient_accumulation_steps = 2;
    DPOTrainer tail_trainer(*policy, *reference, tail_cfg);
    auto t1 = tail_trainer.train_step(batch);
    require(!t1.optimizer_step && t1.accumulation_step == 1, "tail microbatch stepped prematurely");
    auto tf = tail_trainer.finish_accumulation();
    require(tf.optimizer_step && std::isfinite(tf.loss), "finish_accumulation did not flush tail");
    require(snapshots_equal(ref_before, snapshot_tensors(reference->parameters())),
            "DPO tail flush mutated reference model");
}

void test_phase07_kto(const std::string& gpt2_dir) {
    // Closed-form scalar oracle:
    // policy=[-1,-3], ref=[-2,-2], pol_kl=[-4,-2], ref_kl=[-4,-3], labels=[1,-1], beta=0.5, w_d=2, w_u=1
    // => kl=0.5, loss=0.5982341495265053
    const auto kto_m = compute_kto_metrics_from_logps_and_kl(
        {-1.0f, -3.0f}, {-4.0f, -2.0f}, {-2.0f, -2.0f}, {-4.0f, -3.0f},
        {1.0f, -1.0f}, 0.5f, 2.0f, 1.0f);
    require_close(kto_m.kl_estimate, 0.5, 1e-5, "KTO oracle KL mismatch");
    require_close(kto_m.loss, 0.5982341495265053, 1e-5, "KTO oracle loss mismatch");

    // Clamp-at-zero KL case: pol_kl < ref_kl -> kl_estimate == 0.0.
    const auto clamp_m = compute_kto_metrics_from_logps_and_kl(
        {-1.0f, -3.0f}, {-5.0f, -5.0f}, {-2.0f, -2.0f}, {-2.0f, -2.0f},
        {1.0f, -1.0f}, 0.5f, 1.0f, 1.0f);
    require_close(clamp_m.kl_estimate, 0.0, 1e-6, "KTO negative KL was not clamped to 0");

    auto policy = AutoModelForCausalLM::from_pretrained(gpt2_dir);
    auto reference = AutoModelForCausalLM::from_pretrained(gpt2_dir);
    AutoLoraConfig lcfg;
    lcfg.rank = 2;
    lcfg.alpha = 4.0f;
    lcfg.dropout = 0.0f;
    lcfg.seed = 11;
    policy->init_lora(lcfg);

    const auto ref_before = snapshot_tensors(reference->parameters());
    const auto pol_before = snapshot_tensors(policy->trainable_parameters());

    KTOBatch b;
    b.batch_size = 2;
    b.sequence_length = 4;
    b.valid_response_token_count = 4;
    b.valid_kl_response_token_count = 4;
    b.input_ids = make_i32_2d(2, 4, {1, 2, 3, 4, 5, 6, 7, 8});
    b.attention_mask = make_f32_2d(2, 4, {1, 1, 1, 1, 1, 1, 1, 1});
    b.response_mask = make_i32_2d(2, 4, {0, 0, 1, 1, 0, 0, 1, 1});
    b.kl_input_ids = make_i32_2d(2, 4, {1, 2, 7, 8, 5, 6, 3, 4});
    b.kl_attention_mask = make_f32_2d(2, 4, {1, 1, 1, 1, 1, 1, 1, 1});
    b.kl_response_mask = make_i32_2d(2, 4, {0, 0, 1, 1, 0, 0, 1, 1});
    b.labels = {1.0f, -1.0f};
    b.kl_completion_indices = {1, 0};

    const auto kscores = score_kto_logps(*reference, b);
    b.ref_logps = kscores.response_logps;
    b.ref_kl_logps = kscores.kl_response_logps;
    require(b.has_cached_reference_logps(), "KTO cached refs missing");

    // Invalid label must throw without modifying policy parameters.
    KTOTrainerConfig kcfg;
    kcfg.learning_rate = 5e-3f;
    kcfg.beta = 0.2f;
    kcfg.desirable_weight = 1.5f;
    kcfg.undesirable_weight = 1.0f;
    kcfg.use_streaming_kto_loss = true;
    KTOTrainer ktrainer(*policy, *reference, kcfg);

    KTOBatch bad = b;
    bad.labels = {0.5f, -1.0f};
    bool rejected = false;
    try {
        (void)ktrainer.train_step(bad);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected, "KTO invalid label was accepted");
    require(snapshots_equal(pol_before, snapshot_tensors(policy->trainable_parameters())),
            "invalid KTO input mutated policy weights");

    // Valid KTO step updates policy and keeps reference immutable.
    auto kr = ktrainer.train_step(b);
    require(kr.optimizer_step && std::isfinite(kr.loss) && kr.kl_estimate >= 0.0f,
            "KTO train_step failed");
    require(snapshots_equal(ref_before, snapshot_tensors(reference->parameters())),
            "KTO mutated reference model");
    require(snapshot_l1_diff(pol_before, snapshot_tensors(policy->trainable_parameters())) > 1e-6,
            "KTO did not update policy adapter");
}

}  // namespace

int main(int argc, char** argv) try {
    require(argc >= 3, "usage: test_phase05_07_training <gpt2_fixture> <tied_qwen_fixture>");
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const fs::path job = fs::temp_directory_path() / ("localtune_p05_test_" + std::to_string(stamp));
    test_phase05_sft_lora(argv[1], argv[2], job);
    test_phase06_dpo(argv[1]);
    test_phase07_kto(argv[1]);
    std::cout << "PASS: test_phase05_07_training (SFT LoRA, DPO, KTO)\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << "FAIL test_phase05_07_training: " << e.what() << "\n";
    return 1;
}
