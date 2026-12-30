// SPDX-License-Identifier: Apache-2.0
// LocalTune modification (2026-12-30): adapted for LocalTune with LF line endings,
// GradModeGuard(false) around reference forward passes, finite config/loss/
// clamp/weight/grad checks, NaN/Inf reference logp rejection, and exception
// cleanup.
#include "kto_trainer.h"

#include "../core/autograd_engine.h"
#include "../core/ops.h"
#include "preference_scoring.h"

#include <cmath>
#include <cstddef>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace ops {

namespace {

struct LegacyKTOBatch {
    TensorPtr input_ids;
    TensorPtr attention_mask;
    TensorPtr response_mask;
    std::vector<float> labels;
    std::vector<float> ref_logps;
    int pair_count = 0;
    int sample_count = 0;
    int sequence_length = 0;
    int valid_response_token_count = 0;
};

void validate_config(const KTOTrainerConfig& config) {
    if (!std::isfinite(config.learning_rate) || config.learning_rate < 0.0f ||
        !std::isfinite(config.weight_decay) || config.weight_decay < 0.0f ||
        !std::isfinite(config.max_grad_norm) || config.max_grad_norm < 0.0f) {
        throw std::invalid_argument(
            "KTOTrainer requires finite nonnegative learning_rate, weight_decay, and max_grad_norm");
    }
    if (!std::isfinite(config.beta) || !(config.beta > 0.0f)) {
        throw std::invalid_argument("KTOTrainer requires finite beta > 0");
    }
    if (!std::isfinite(config.desirable_weight) || !(config.desirable_weight > 0.0f) ||
        !std::isfinite(config.undesirable_weight) || !(config.undesirable_weight > 0.0f)) {
        throw std::invalid_argument("KTOTrainer requires finite positive KTO weights");
    }
    if (config.gradient_accumulation_steps <= 0) {
        throw std::invalid_argument("KTOTrainer requires gradient_accumulation_steps > 0");
    }
}

void validate_batch(const PreferenceBatch& batch) {
    if (!batch.chosen_input_ids || !batch.chosen_attention_mask || !batch.chosen_response_mask ||
        !batch.rejected_input_ids || !batch.rejected_attention_mask || !batch.rejected_response_mask) {
        throw std::invalid_argument("KTOTrainer::train_step received an incomplete PreferenceBatch");
    }
    if (batch.batch_size <= 0 || batch.sequence_length <= 1) {
        throw std::invalid_argument("KTOTrainer::train_step requires at least one preference pair");
    }
}

void validate_batch(const KTOBatch& batch) {
    if (!batch.input_ids || !batch.attention_mask || !batch.response_mask ||
        !batch.kl_input_ids || !batch.kl_attention_mask ||
        !batch.kl_response_mask) {
        throw std::invalid_argument(
            "KTOTrainer::train_step received an incomplete KTOBatch");
    }
    if (batch.batch_size < 2 || batch.sequence_length <= 1) {
        throw std::invalid_argument(
            "KTOTrainer::train_step requires at least two KTO samples");
    }
    if (static_cast<int>(batch.labels.size()) != batch.batch_size) {
        throw std::invalid_argument("KTOTrainer::train_step KTO label count mismatch");
    }
    for (float label : batch.labels) {
        if (label != 1.0f && label != -1.0f) {
            throw std::invalid_argument(
                "KTOTrainer::train_step labels must be exactly +1 or -1");
        }
    }
}

void validate_finite_logps(const std::vector<float>& logps,
                           int expected_count,
                           const char* context) {
    if (static_cast<int>(logps.size()) != expected_count) {
        throw std::invalid_argument(
            std::string(context) + ": reference logp count mismatch");
    }
    for (std::size_t i = 0; i < logps.size(); ++i) {
        if (!std::isfinite(logps[i])) {
            throw std::runtime_error(
                std::string(context) + ": non-finite reference logp at index " +
                std::to_string(i));
        }
    }
}

void validate_finite_metrics(const DPOMetrics& metrics, const char* context) {
    if (!std::isfinite(metrics.kl_estimate) || metrics.kl_estimate < 0.0f ||
        !std::isfinite(metrics.chosen_reward) || !std::isfinite(metrics.rejected_reward) ||
        !std::isfinite(metrics.reward_margin) || !std::isfinite(metrics.reward_accuracy)) {
        throw std::runtime_error(
            std::string(context) + ": non-finite or invalid KTO metrics/KL clamp");
    }
}

template <typename T>
void copy_rows(T* dst,
               const T* chosen,
               const T* rejected,
               int batch_size,
               int sequence_length) {
    const std::size_t row_count = static_cast<std::size_t>(batch_size) *
                                  static_cast<std::size_t>(sequence_length);
    std::memcpy(dst, chosen, row_count * sizeof(T));
    std::memcpy(dst + row_count, rejected, row_count * sizeof(T));
}

LegacyKTOBatch expand_preference_batch(const PreferenceBatch& batch) {
    validate_batch(batch);
    const int pair_count = batch.batch_size;
    const int seq = batch.sequence_length;
    const int samples = pair_count * 2;
    const std::vector<int64_t> shape{samples, seq};

    LegacyKTOBatch out;
    out.input_ids = std::make_shared<Tensor>(shape, kInt32, kCPU);
    out.attention_mask = std::make_shared<Tensor>(shape, kFloat32, kCPU);
    out.response_mask = std::make_shared<Tensor>(shape, kInt32, kCPU);
    out.labels.reserve(static_cast<std::size_t>(samples));
    out.pair_count = pair_count;
    out.sample_count = samples;
    out.sequence_length = seq;
    out.valid_response_token_count = batch.valid_response_token_count;

    copy_rows(out.input_ids->data<int32_t>(),
              batch.chosen_input_ids->data<int32_t>(),
              batch.rejected_input_ids->data<int32_t>(),
              pair_count,
              seq);
    copy_rows(out.attention_mask->data<float>(),
              batch.chosen_attention_mask->data<float>(),
              batch.rejected_attention_mask->data<float>(),
              pair_count,
              seq);
    copy_rows(out.response_mask->data<int32_t>(),
              batch.chosen_response_mask->data<int32_t>(),
              batch.rejected_response_mask->data<int32_t>(),
              pair_count,
              seq);

    for (int i = 0; i < pair_count; ++i) {
        out.labels.push_back(1.0f);
    }
    for (int i = 0; i < pair_count; ++i) {
        out.labels.push_back(-1.0f);
    }

    if (batch.has_cached_reference_logps()) {
        out.ref_logps.reserve(static_cast<std::size_t>(samples));
        out.ref_logps.insert(out.ref_logps.end(),
                             batch.ref_chosen_logps.begin(),
                             batch.ref_chosen_logps.end());
        out.ref_logps.insert(out.ref_logps.end(),
                             batch.ref_rejected_logps.begin(),
                             batch.ref_rejected_logps.end());
    }
    return out;
}

}  // namespace

KTOTrainer::KTOTrainer(AutoModelForCausalLM& policy_model,
                       const KTOTrainerConfig& config)
    : policy_model_(policy_model), config_(config) {
    validate_config(config_);
    AdamConfig adam_cfg;
    adam_cfg.learning_rate = config_.learning_rate;
    adam_cfg.weight_decay = config_.weight_decay;
    adam_cfg.clip_grad_norm = config_.max_grad_norm;
    optimizer_ = std::make_unique<Adam>(adam_cfg);
}

KTOTrainer::KTOTrainer(AutoModelForCausalLM& policy_model,
                       AutoModelForCausalLM& reference_model,
                       const KTOTrainerConfig& config)
    : policy_model_(policy_model), reference_model_(&reference_model), config_(config) {
    validate_config(config_);
    AdamConfig adam_cfg;
    adam_cfg.learning_rate = config_.learning_rate;
    adam_cfg.weight_decay = config_.weight_decay;
    adam_cfg.clip_grad_norm = config_.max_grad_norm;
    optimizer_ = std::make_unique<Adam>(adam_cfg);
}

void KTOTrainer::clear_failed_step(const std::vector<TensorPtr>& params) {
    autograd::Engine::instance().clear_graph();
    optimizer_->zero_grad(params);
    accum_counter_ = 0;
    accum_loss_ = 0.0f;
}

void KTOTrainer::apply_optimizer_step(const std::vector<TensorPtr>& params,
                                      KTOTrainStepResult& result) {
    if (config_.max_grad_norm > 0.0f) {
        optimizer_->clip_grad_norm(params, config_.max_grad_norm);
    }
    std::vector<TensorPtr> grads;
    grads.reserve(params.size());
    for (const auto& param : params) {
        const auto gradient = param ? param->grad() : nullptr;
        if (!gradient || gradient->dtype() != kFloat32 || gradient->shape() != param->shape()) {
            throw std::runtime_error(
                "KTOTrainer::train_step: missing or incompatible trainable gradient");
        }
        const float* data = gradient->data<float>();
        for (int64_t i = 0; i < gradient->numel(); ++i) {
            if (!std::isfinite(data[i])) {
                throw std::runtime_error(
                    "KTOTrainer::train_step: non-finite trainable gradient");
            }
        }
        grads.push_back(gradient);
    }
    optimizer_->step(params, grads);
    optimizer_->zero_grad(params);

    result.accumulated_loss =
        accum_loss_ / static_cast<float>(accum_counter_);
    accum_counter_ = 0;
    accum_loss_ = 0.0f;
}

KTOTrainStepResult KTOTrainer::train_step(const KTOBatch& batch) {
    validate_batch(batch);
    if (!batch.ref_logps.empty() || !batch.ref_kl_logps.empty()) {
        validate_finite_logps(batch.ref_logps, batch.batch_size,
                              "KTOTrainer::train_step (cached matched)");
        validate_finite_logps(batch.ref_kl_logps, batch.batch_size,
                              "KTOTrainer::train_step (cached kl)");
    }

    auto params = policy_model_.trainable_parameters();
    if (params.empty()) {
        throw std::runtime_error(
            "KTOTrainer::train_step requires trainable parameters; call init_lora first");
    }

    try {
        std::vector<float> ref_logps = batch.ref_logps;
        std::vector<float> ref_kl_logps = batch.ref_kl_logps;
        if (!batch.has_cached_reference_logps()) {
            if (!reference_model_) {
                throw std::invalid_argument(
                    "KTOTrainer::train_step requires complete cached main+KL reference "
                    "logps or a reference model");
            }
            autograd::GradModeGuard no_grad(false);
            const KTOLogps reference_scores = score_kto_logps(*reference_model_, batch);
            ref_logps = reference_scores.response_logps;
            ref_kl_logps = reference_scores.kl_response_logps;
        }
        validate_finite_logps(ref_logps, batch.batch_size,
                              "KTOTrainer::train_step (matched)");
        validate_finite_logps(ref_kl_logps, batch.batch_size,
                              "KTOTrainer::train_step (kl)");

        TensorPtr loss;
        DPOMetrics metrics;
        if (config_.use_streaming_kto_loss) {
            const TensorPtr hidden =
                policy_model_.forward_hidden(batch.input_ids, batch.attention_mask);
            const TensorPtr kl_hidden =
                policy_model_.forward_hidden(batch.kl_input_ids, batch.kl_attention_mask);
            const TensorPtr lm_head_weight = policy_model_.lm_head_weight_for_loss();
            loss = streaming_kto_loss_with_ref_logps_and_kl(
                hidden,
                kl_hidden,
                lm_head_weight,
                ref_logps,
                ref_kl_logps,
                batch.input_ids,
                batch.kl_input_ids,
                batch.response_mask,
                batch.kl_response_mask,
                batch.labels,
                config_.beta,
                config_.desirable_weight,
                config_.undesirable_weight);
            metrics = compute_kto_metrics_from_policy_hidden_and_ref_logps_and_kl(
                hidden,
                kl_hidden,
                lm_head_weight,
                ref_logps,
                ref_kl_logps,
                batch.input_ids,
                batch.kl_input_ids,
                batch.response_mask,
                batch.kl_response_mask,
                batch.labels,
                config_.beta,
                config_.desirable_weight,
                config_.undesirable_weight);
        } else {
            const TensorPtr logits =
                policy_model_.forward(batch.input_ids, batch.attention_mask);
            const TensorPtr kl_logits =
                policy_model_.forward(batch.kl_input_ids, batch.kl_attention_mask);
            loss = kto_loss_with_ref_logps_and_kl(
                logits,
                kl_logits,
                ref_logps,
                ref_kl_logps,
                batch.input_ids,
                batch.kl_input_ids,
                batch.response_mask,
                batch.kl_response_mask,
                batch.labels,
                config_.beta,
                config_.desirable_weight,
                config_.undesirable_weight);
            metrics = compute_kto_metrics_from_logps_and_kl(
                sequence_logprob_masked(logits, batch.input_ids, batch.response_mask),
                sequence_logprob_masked(
                    kl_logits, batch.kl_input_ids, batch.kl_response_mask),
                ref_logps,
                ref_kl_logps,
                batch.labels,
                config_.beta,
                config_.desirable_weight,
                config_.undesirable_weight);
        }

        if (!loss || loss->numel() != 1) {
            throw std::runtime_error("KTOTrainer::train_step: invalid loss tensor");
        }
        const float raw_loss = loss->data<float>()[0];
        if (!std::isfinite(raw_loss)) {
            throw std::runtime_error("KTOTrainer::train_step: non-finite loss");
        }
        validate_finite_metrics(metrics, "KTOTrainer::train_step");

        TensorPtr backward_loss = loss;
        if (config_.gradient_accumulation_steps > 1) {
            backward_loss = mul(
                loss, 1.0f / static_cast<float>(config_.gradient_accumulation_steps));
        }
        backward_loss->backward();

        accum_counter_ += 1;
        accum_loss_ += raw_loss;

        KTOTrainStepResult result;
        result.loss = raw_loss;
        result.desirable_reward = metrics.chosen_reward;
        result.undesirable_reward = metrics.rejected_reward;
        result.reward_margin = metrics.reward_margin;
        result.reward_accuracy = metrics.reward_accuracy;
        result.kl_estimate = metrics.kl_estimate;
        result.trainable_tensor_count = static_cast<int>(params.size());
        result.pair_count = 0;
        result.sample_count = batch.batch_size;
        result.valid_response_token_count = batch.valid_response_token_count;
        result.valid_kl_response_token_count = batch.valid_kl_response_token_count;
        for (float label : batch.labels) {
            if (label > 0.0f) {
                ++result.desirable_count;
            } else {
                ++result.undesirable_count;
            }
        }
        result.accumulation_step = accum_counter_;
        result.gradient_accumulation_steps = config_.gradient_accumulation_steps;
        result.optimizer_step = accum_counter_ >= config_.gradient_accumulation_steps;

        if (!result.optimizer_step) {
            return result;
        }

        apply_optimizer_step(params, result);
        return result;
    } catch (...) {
        clear_failed_step(params);
        throw;
    }
}

KTOTrainStepResult KTOTrainer::train_step(const PreferenceBatch& batch) {
    validate_batch(batch);
    if (!batch.ref_chosen_logps.empty() || !batch.ref_rejected_logps.empty()) {
        validate_finite_logps(batch.ref_chosen_logps, batch.batch_size,
                              "KTOTrainer::train_step (cached chosen)");
        validate_finite_logps(batch.ref_rejected_logps, batch.batch_size,
                              "KTOTrainer::train_step (cached rejected)");
    }

    auto params = policy_model_.trainable_parameters();
    if (params.empty()) {
        throw std::runtime_error("KTOTrainer::train_step requires trainable parameters; call init_lora first");
    }

    try {
        LegacyKTOBatch kto_batch = expand_preference_batch(batch);
        if (!batch.has_cached_reference_logps()) {
            if (!reference_model_) {
                throw std::invalid_argument(
                    "KTOTrainer::train_step requires cached reference logps or a reference model");
            }
            autograd::GradModeGuard no_grad(false);
            auto ref_hidden = reference_model_->forward_hidden(kto_batch.input_ids, kto_batch.attention_mask);
            kto_batch.ref_logps = sequence_logprob_masked_from_hidden(
                ref_hidden,
                reference_model_->lm_head_weight_for_loss(),
                kto_batch.input_ids,
                kto_batch.response_mask);
        }
        validate_finite_logps(kto_batch.ref_logps, kto_batch.sample_count,
                              "KTOTrainer::train_step (legacy ref)");

        TensorPtr loss;
        DPOMetrics metrics;
        if (config_.use_streaming_kto_loss) {
            auto hidden = policy_model_.forward_hidden(kto_batch.input_ids, kto_batch.attention_mask);
            auto lm_head_weight = policy_model_.lm_head_weight_for_loss();
            loss = streaming_kto_loss_with_ref_logps(
                hidden,
                lm_head_weight,
                kto_batch.ref_logps,
                kto_batch.input_ids,
                kto_batch.response_mask,
                kto_batch.labels,
                config_.beta,
                config_.desirable_weight,
                config_.undesirable_weight);
            metrics = compute_kto_metrics_from_policy_hidden_and_ref_logps(
                hidden,
                lm_head_weight,
                kto_batch.ref_logps,
                kto_batch.input_ids,
                kto_batch.response_mask,
                kto_batch.labels,
                config_.beta,
                config_.desirable_weight,
                config_.undesirable_weight);
        } else {
            auto logits = policy_model_.forward(kto_batch.input_ids, kto_batch.attention_mask);
            loss = kto_loss_with_ref_logps(
                logits,
                kto_batch.ref_logps,
                kto_batch.input_ids,
                kto_batch.response_mask,
                kto_batch.labels,
                config_.beta,
                config_.desirable_weight,
                config_.undesirable_weight);
            metrics = compute_kto_metrics_from_logps(
                sequence_logprob_masked(logits, kto_batch.input_ids, kto_batch.response_mask),
                kto_batch.ref_logps,
                kto_batch.labels,
                config_.beta,
                config_.desirable_weight,
                config_.undesirable_weight);
        }

        if (!loss || loss->numel() != 1) {
            throw std::runtime_error("KTOTrainer::train_step: invalid loss tensor");
        }
        const float raw_loss = loss->data<float>()[0];
        if (!std::isfinite(raw_loss)) {
            throw std::runtime_error("KTOTrainer::train_step: non-finite loss");
        }
        validate_finite_metrics(metrics, "KTOTrainer::train_step");

        TensorPtr backward_loss = loss;
        if (config_.gradient_accumulation_steps > 1) {
            backward_loss = mul(loss, 1.0f / static_cast<float>(config_.gradient_accumulation_steps));
        }
        backward_loss->backward();

        accum_counter_ += 1;
        accum_loss_ += raw_loss;

        KTOTrainStepResult result;
        result.loss = raw_loss;
        result.desirable_reward = metrics.chosen_reward;
        result.undesirable_reward = metrics.rejected_reward;
        result.reward_margin = metrics.reward_margin;
        result.reward_accuracy = metrics.reward_accuracy;
        result.trainable_tensor_count = static_cast<int>(params.size());
        result.pair_count = kto_batch.pair_count;
        result.sample_count = kto_batch.sample_count;
        result.desirable_count = kto_batch.pair_count;
        result.undesirable_count = kto_batch.pair_count;
        result.valid_response_token_count = kto_batch.valid_response_token_count;
        result.accumulation_step = accum_counter_;
        result.gradient_accumulation_steps = config_.gradient_accumulation_steps;
        result.optimizer_step = accum_counter_ >= config_.gradient_accumulation_steps;

        if (!result.optimizer_step) {
            return result;
        }

        apply_optimizer_step(params, result);
        return result;
    } catch (...) {
        clear_failed_step(params);
        throw;
    }
}

}  // namespace ops
