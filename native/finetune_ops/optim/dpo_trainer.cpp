// SPDX-License-Identifier: Apache-2.0
// LocalTune modification (2026-12-30): adapted for LocalTune with LF line endings,
// GradModeGuard(false) around reference forward passes, finite loss/metric/grad
// validation, reference logp count checks, exception cleanup, and short-tail
// finish_accumulation() semantics.
#include "dpo_trainer.h"

#include "../core/autograd_engine.h"
#include "../core/ops.h"

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

namespace ops {

namespace {

void validate_config(const DPOTrainerConfig& config) {
    if (!std::isfinite(config.learning_rate) || config.learning_rate < 0.0f ||
        !std::isfinite(config.weight_decay) || config.weight_decay < 0.0f ||
        !std::isfinite(config.max_grad_norm) || config.max_grad_norm < 0.0f) {
        throw std::invalid_argument(
            "DPOTrainer requires finite nonnegative learning_rate, weight_decay, and max_grad_norm");
    }
    if (!std::isfinite(config.beta) || !(config.beta > 0.0f)) {
        throw std::invalid_argument("DPOTrainer requires finite beta > 0");
    }
    if (config.gradient_accumulation_steps <= 0) {
        throw std::invalid_argument("DPOTrainer requires gradient_accumulation_steps > 0");
    }
}

void validate_batch(const PreferenceBatch& batch) {
    if (!batch.chosen_input_ids || !batch.chosen_attention_mask || !batch.chosen_response_mask ||
        !batch.rejected_input_ids || !batch.rejected_attention_mask || !batch.rejected_response_mask) {
        throw std::invalid_argument("DPOTrainer::train_step received an incomplete PreferenceBatch");
    }
    if (batch.batch_size <= 0) {
        throw std::invalid_argument("DPOTrainer::train_step requires at least one preference pair");
    }
}

void validate_ref_logps(const std::vector<float>& ref_chosen_logps,
                        const std::vector<float>& ref_rejected_logps,
                        int expected_batch_size,
                        const char* context) {
    const std::size_t expected = static_cast<std::size_t>(expected_batch_size);
    if (ref_chosen_logps.size() != expected || ref_rejected_logps.size() != expected) {
        throw std::invalid_argument(
            std::string(context) + ": reference logp count mismatch");
    }
    for (std::size_t i = 0; i < expected; ++i) {
        if (!std::isfinite(ref_chosen_logps[i]) || !std::isfinite(ref_rejected_logps[i])) {
            throw std::runtime_error(
                std::string(context) + ": non-finite reference logp at index " + std::to_string(i));
        }
    }
}

void validate_finite_metrics(const DPOMetrics& metrics, const char* context) {
    if (!std::isfinite(metrics.chosen_reward) || !std::isfinite(metrics.rejected_reward) ||
        !std::isfinite(metrics.reward_margin) || !std::isfinite(metrics.reward_accuracy)) {
        throw std::runtime_error(std::string(context) + ": non-finite DPO metrics");
    }
}

std::vector<TensorPtr> collect_and_validate_grads(const std::vector<TensorPtr>& params,
                                                  const char* context) {
    std::vector<TensorPtr> grads;
    grads.reserve(params.size());
    for (const auto& param : params) {
        const auto gradient = param ? param->grad() : nullptr;
        if (!gradient || gradient->dtype() != kFloat32 || gradient->shape() != param->shape()) {
            throw std::runtime_error(
                std::string(context) + ": missing or incompatible trainable gradient");
        }
        const float* data = gradient->data<float>();
        for (int64_t i = 0; i < gradient->numel(); ++i) {
            if (!std::isfinite(data[i])) {
                throw std::runtime_error(
                    std::string(context) + ": non-finite trainable gradient");
            }
        }
        grads.push_back(gradient);
    }
    return grads;
}

}  // namespace

DPOTrainer::DPOTrainer(AutoModelForCausalLM& policy_model,
                       const DPOTrainerConfig& config)
    : policy_model_(policy_model), config_(config) {
    validate_config(config_);
    AdamConfig adam_cfg;
    adam_cfg.learning_rate = config_.learning_rate;
    adam_cfg.weight_decay = config_.weight_decay;
    adam_cfg.clip_grad_norm = config_.max_grad_norm;
    optimizer_ = std::make_unique<Adam>(adam_cfg);
}

DPOTrainer::DPOTrainer(AutoModelForCausalLM& policy_model,
                       AutoModelForCausalLM& reference_model,
                       const DPOTrainerConfig& config)
    : policy_model_(policy_model), reference_model_(&reference_model), config_(config) {
    validate_config(config_);
    AdamConfig adam_cfg;
    adam_cfg.learning_rate = config_.learning_rate;
    adam_cfg.weight_decay = config_.weight_decay;
    adam_cfg.clip_grad_norm = config_.max_grad_norm;
    optimizer_ = std::make_unique<Adam>(adam_cfg);
}

void DPOTrainer::clear_failed_step(const std::vector<TensorPtr>& params) {
    autograd::Engine::instance().clear_graph();
    optimizer_->zero_grad(params);
    accum_counter_ = 0;
    accum_loss_ = 0.0f;
}

DPOTrainStepResult DPOTrainer::train_step(const PreferenceBatch& batch) {
    validate_batch(batch);
    if (!batch.ref_chosen_logps.empty() || !batch.ref_rejected_logps.empty()) {
        validate_ref_logps(batch.ref_chosen_logps, batch.ref_rejected_logps,
                           batch.batch_size, "DPOTrainer::train_step");
    }

    auto params = policy_model_.trainable_parameters();
    if (params.empty()) {
        throw std::runtime_error("DPOTrainer::train_step requires trainable parameters; call init_lora first");
    }

    try {
        TensorPtr loss;
        DPOMetrics metrics;

        if (config_.use_streaming_dpo_loss) {
            auto chosen_hidden =
                policy_model_.forward_hidden(batch.chosen_input_ids, batch.chosen_attention_mask);
            auto rejected_hidden =
                policy_model_.forward_hidden(batch.rejected_input_ids, batch.rejected_attention_mask);
            auto lm_head_weight = policy_model_.lm_head_weight_for_loss();

            std::vector<float> ref_chosen_logps;
            std::vector<float> ref_rejected_logps;
            if (batch.has_cached_reference_logps()) {
                ref_chosen_logps = batch.ref_chosen_logps;
                ref_rejected_logps = batch.ref_rejected_logps;
            } else if (reference_model_) {
                autograd::GradModeGuard no_grad(false);
                auto ref_chosen_hidden =
                    reference_model_->forward_hidden(batch.chosen_input_ids, batch.chosen_attention_mask);
                auto ref_rejected_hidden =
                    reference_model_->forward_hidden(batch.rejected_input_ids, batch.rejected_attention_mask);
                auto ref_weight = reference_model_->lm_head_weight_for_loss();
                ref_chosen_logps = sequence_logprob_masked_from_hidden(
                    ref_chosen_hidden, ref_weight, batch.chosen_input_ids, batch.chosen_response_mask);
                ref_rejected_logps = sequence_logprob_masked_from_hidden(
                    ref_rejected_hidden, ref_weight, batch.rejected_input_ids, batch.rejected_response_mask);
            } else {
                throw std::invalid_argument(
                    "DPOTrainer::train_step requires cached reference logps or a reference model");
            }
            validate_ref_logps(ref_chosen_logps, ref_rejected_logps,
                               batch.batch_size, "DPOTrainer::train_step");

            loss = streaming_dpo_loss_with_ref_logps(
                chosen_hidden,
                rejected_hidden,
                lm_head_weight,
                ref_chosen_logps,
                ref_rejected_logps,
                batch.chosen_input_ids,
                batch.rejected_input_ids,
                batch.chosen_response_mask,
                batch.rejected_response_mask,
                config_.beta);
            metrics = compute_dpo_metrics_from_policy_hidden_and_ref_logps(
                chosen_hidden,
                rejected_hidden,
                lm_head_weight,
                ref_chosen_logps,
                ref_rejected_logps,
                batch.chosen_input_ids,
                batch.rejected_input_ids,
                batch.chosen_response_mask,
                batch.rejected_response_mask,
                config_.beta);
        } else {
            auto policy_chosen_logits =
                policy_model_.forward(batch.chosen_input_ids, batch.chosen_attention_mask);
            auto policy_rejected_logits =
                policy_model_.forward(batch.rejected_input_ids, batch.rejected_attention_mask);

            std::vector<float> ref_chosen_logps;
            std::vector<float> ref_rejected_logps;
            if (batch.has_cached_reference_logps()) {
                ref_chosen_logps = batch.ref_chosen_logps;
                ref_rejected_logps = batch.ref_rejected_logps;
            } else if (reference_model_) {
                autograd::GradModeGuard no_grad(false);
                auto ref_chosen_logits =
                    reference_model_->forward(batch.chosen_input_ids, batch.chosen_attention_mask);
                auto ref_rejected_logits =
                    reference_model_->forward(batch.rejected_input_ids, batch.rejected_attention_mask);
                ref_chosen_logps = sequence_logprob_masked(
                    ref_chosen_logits, batch.chosen_input_ids, batch.chosen_response_mask);
                ref_rejected_logps = sequence_logprob_masked(
                    ref_rejected_logits, batch.rejected_input_ids, batch.rejected_response_mask);
            } else {
                throw std::invalid_argument(
                    "DPOTrainer::train_step requires cached reference logps or a reference model");
            }
            validate_ref_logps(ref_chosen_logps, ref_rejected_logps,
                               batch.batch_size, "DPOTrainer::train_step");

            loss = dpo_loss_with_ref_logps(
                policy_chosen_logits,
                policy_rejected_logits,
                ref_chosen_logps,
                ref_rejected_logps,
                batch.chosen_input_ids,
                batch.rejected_input_ids,
                batch.chosen_response_mask,
                batch.rejected_response_mask,
                config_.beta);
            metrics = compute_dpo_metrics_from_policy_logits_and_ref_logps(
                policy_chosen_logits,
                policy_rejected_logits,
                ref_chosen_logps,
                ref_rejected_logps,
                batch.chosen_input_ids,
                batch.rejected_input_ids,
                batch.chosen_response_mask,
                batch.rejected_response_mask,
                config_.beta);
        }

        if (!loss || loss->numel() != 1) {
            throw std::runtime_error("DPOTrainer::train_step: invalid loss tensor");
        }
        const float raw_loss = loss->data<float>()[0];
        if (!std::isfinite(raw_loss)) {
            throw std::runtime_error("DPOTrainer::train_step: non-finite loss");
        }
        validate_finite_metrics(metrics, "DPOTrainer::train_step");

        TensorPtr backward_loss = loss;
        if (config_.gradient_accumulation_steps > 1) {
            backward_loss = mul(loss, 1.0f / static_cast<float>(config_.gradient_accumulation_steps));
        }
        backward_loss->backward();

        accum_counter_ += 1;
        accum_loss_ += raw_loss;

        DPOTrainStepResult result;
        result.loss = raw_loss;
        result.chosen_reward = metrics.chosen_reward;
        result.rejected_reward = metrics.rejected_reward;
        result.reward_margin = metrics.reward_margin;
        result.reward_accuracy = metrics.reward_accuracy;
        result.trainable_tensor_count = static_cast<int>(params.size());
        result.pair_count = batch.batch_size;
        result.valid_response_token_count = batch.valid_response_token_count;
        result.accumulation_step = accum_counter_;
        result.gradient_accumulation_steps = config_.gradient_accumulation_steps;
        result.optimizer_step = accum_counter_ >= config_.gradient_accumulation_steps;

        if (!result.optimizer_step) {
            return result;
        }

        if (config_.max_grad_norm > 0.0f) {
            optimizer_->clip_grad_norm(params, config_.max_grad_norm);
        }
        auto grads = collect_and_validate_grads(params, "DPOTrainer::train_step");
        optimizer_->step(params, grads);
        optimizer_->zero_grad(params);

        result.accumulated_loss =
            accum_loss_ / static_cast<float>(accum_counter_);
        accum_counter_ = 0;
        accum_loss_ = 0.0f;
        return result;
    } catch (...) {
        clear_failed_step(params);
        throw;
    }
}

DPOTrainStepResult DPOTrainer::finish_accumulation() {
    auto params = policy_model_.trainable_parameters();
    if (accum_counter_ <= 0) {
        throw std::logic_error("DPOTrainer::finish_accumulation: no accumulated micro-batches");
    }
    if (params.empty()) {
        clear_failed_step(params);
        throw std::runtime_error(
            "DPOTrainer::finish_accumulation requires trainable parameters; call init_lora first");
    }

    try {
        if (accum_counter_ != config_.gradient_accumulation_steps) {
            const float correction =
                static_cast<float>(config_.gradient_accumulation_steps) /
                static_cast<float>(accum_counter_);
            for (const auto& param : params) {
                const auto gradient = param ? param->grad() : nullptr;
                if (!gradient || gradient->dtype() != kFloat32 ||
                    gradient->shape() != param->shape()) {
                    throw std::runtime_error(
                        "DPOTrainer::finish_accumulation: missing or incompatible gradient");
                }
                float* data = gradient->data<float>();
                for (int64_t i = 0; i < gradient->numel(); ++i) {
                    data[i] *= correction;
                    if (!std::isfinite(data[i])) {
                        throw std::runtime_error(
                            "DPOTrainer::finish_accumulation: non-finite gradient after rescaling");
                    }
                }
            }
        }

        if (config_.max_grad_norm > 0.0f) {
            optimizer_->clip_grad_norm(params, config_.max_grad_norm);
        }
        auto grads = collect_and_validate_grads(params, "DPOTrainer::finish_accumulation");
        optimizer_->step(params, grads);
        optimizer_->zero_grad(params);

        DPOTrainStepResult result;
        result.accumulated_loss =
            accum_loss_ / static_cast<float>(accum_counter_);
        result.loss = result.accumulated_loss;
        result.trainable_tensor_count = static_cast<int>(params.size());
        result.accumulation_step = accum_counter_;
        result.gradient_accumulation_steps = config_.gradient_accumulation_steps;
        result.optimizer_step = true;

        accum_counter_ = 0;
        accum_loss_ = 0.0f;
        return result;
    } catch (...) {
        clear_failed_step(params);
        throw;
    }
}

DPOFitResult DPOTrainer::fit(PreferenceBatchProvider& provider,
                             const DPOFitConfig& fit_config,
                             DPOFitStepCallback on_step) {
    if (fit_config.max_steps <= 0) {
        throw std::invalid_argument("DPOTrainer::fit requires max_steps > 0");
    }
    if (fit_config.batch_size == 0) {
        throw std::invalid_argument("DPOTrainer::fit requires batch_size > 0");
    }

    DPOFitResult result;
    float loss_sum = 0.0f;
    for (int step = 1; step <= fit_config.max_steps; ++step) {
        PreferenceBatch batch = provider.next_batch(fit_config.batch_size, fit_config.loop_dataset);
        if (!batch.chosen_input_ids) {
            result.stopped_early = true;
            if (accum_counter_ > 0) {
                finish_accumulation();
            }
            break;
        }

        DPOTrainStepResult step_result = train_step(batch);
        result.completed_steps += 1;
        result.final_loss = step_result.loss;
        result.final_reward_margin = step_result.reward_margin;
        result.final_reward_accuracy = step_result.reward_accuracy;
        result.trainable_tensor_count = step_result.trainable_tensor_count;
        result.total_pairs += step_result.pair_count;
        loss_sum += step_result.loss;

        if (on_step) {
            on_step(DPOFitStep{result.completed_steps, step_result});
        }
    }

    if (result.completed_steps > 0) {
        result.mean_loss = loss_sum / static_cast<float>(result.completed_steps);
    }
    return result;
}

}  // namespace ops
