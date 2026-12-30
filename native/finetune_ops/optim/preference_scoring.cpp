// SPDX-License-Identifier: Apache-2.0
// LocalTune modification (2026-12-30): adapted for LocalTune with LF line endings,
// GradModeGuard(false) around scoring forward passes, and finite logp checks.
#include "preference_scoring.h"

#include "../core/autograd_engine.h"
#include "../core/dpo_loss.h"

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>

namespace ops {

namespace {

void validate_finite_logps(const std::vector<float>& logps,
                           int expected_size,
                           const char* context) {
    if (static_cast<int>(logps.size()) != expected_size) {
        throw std::runtime_error(std::string(context) + ": logp count mismatch");
    }
    for (std::size_t i = 0; i < logps.size(); ++i) {
        if (!std::isfinite(logps[i])) {
            throw std::runtime_error(
                std::string(context) + ": non-finite logp at index " + std::to_string(i));
        }
    }
}

}  // namespace

PreferenceLogps score_preference_logps(AutoModelForCausalLM& model,
                                       const PreferenceBatch& batch) {
    if (batch.batch_size <= 0) {
        throw std::runtime_error("score_preference_logps: empty preference batch");
    }
    if (!batch.chosen_input_ids || !batch.rejected_input_ids ||
        !batch.chosen_attention_mask || !batch.rejected_attention_mask ||
        !batch.chosen_response_mask || !batch.rejected_response_mask) {
        throw std::runtime_error("score_preference_logps: incomplete preference batch tensors");
    }

    autograd::GradModeGuard no_grad(false);
    const TensorPtr lm_head = model.lm_head_weight_for_loss();
    const TensorPtr chosen_hidden =
        model.forward_hidden(batch.chosen_input_ids, batch.chosen_attention_mask);
    const TensorPtr rejected_hidden =
        model.forward_hidden(batch.rejected_input_ids, batch.rejected_attention_mask);

    PreferenceLogps scores;
    scores.chosen_logps = sequence_logprob_masked_from_hidden(
        chosen_hidden, lm_head, batch.chosen_input_ids, batch.chosen_response_mask);
    scores.rejected_logps = sequence_logprob_masked_from_hidden(
        rejected_hidden, lm_head, batch.rejected_input_ids, batch.rejected_response_mask);
    validate_finite_logps(scores.chosen_logps, batch.batch_size,
                          "score_preference_logps (chosen)");
    validate_finite_logps(scores.rejected_logps, batch.batch_size,
                          "score_preference_logps (rejected)");
    scores.valid_response_token_count = batch.valid_response_token_count;
    return scores;
}

KTOLogps score_kto_logps(AutoModelForCausalLM& model,
                         const KTOBatch& batch) {
    if (batch.batch_size < 2) {
        throw std::runtime_error(
            "score_kto_logps: KTO batches require at least two samples");
    }
    if (!batch.input_ids || !batch.attention_mask || !batch.response_mask ||
        !batch.kl_input_ids || !batch.kl_attention_mask ||
        !batch.kl_response_mask) {
        throw std::runtime_error("score_kto_logps: incomplete KTO batch tensors");
    }

    autograd::GradModeGuard no_grad(false);
    const TensorPtr lm_head = model.lm_head_weight_for_loss();
    const TensorPtr hidden =
        model.forward_hidden(batch.input_ids, batch.attention_mask);
    const TensorPtr kl_hidden =
        model.forward_hidden(batch.kl_input_ids, batch.kl_attention_mask);

    KTOLogps scores;
    scores.response_logps = sequence_logprob_masked_from_hidden(
        hidden, lm_head, batch.input_ids, batch.response_mask);
    scores.kl_response_logps = sequence_logprob_masked_from_hidden(
        kl_hidden, lm_head, batch.kl_input_ids, batch.kl_response_mask);
    validate_finite_logps(scores.response_logps, batch.batch_size,
                          "score_kto_logps (matched)");
    validate_finite_logps(scores.kl_response_logps, batch.batch_size,
                          "score_kto_logps (kl)");
    scores.valid_response_token_count = batch.valid_response_token_count;
    scores.valid_kl_response_token_count = batch.valid_kl_response_token_count;
    return scores;
}

}  // namespace ops
