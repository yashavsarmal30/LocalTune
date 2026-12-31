// SPDX-License-Identifier: Apache-2.0
#include "budget_planner.h"

#include <algorithm>
#include <limits>

namespace localtune::runtime {

namespace {

constexpr uint64_t kMiB = 1024ULL * 1024ULL;
constexpr uint64_t kMinOsReserveBytes = 512ULL * kMiB;

bool checked_mul(uint64_t a, uint64_t b, uint64_t& out) {
    if (a == 0 || b == 0) {
        out = 0;
        return true;
    }
    if (a > std::numeric_limits<uint64_t>::max() / b) {
        return false;
    }
    out = a * b;
    return true;
}

bool checked_add(uint64_t a, uint64_t b, uint64_t& out) {
    if (a > std::numeric_limits<uint64_t>::max() - b) {
        return false;
    }
    out = a + b;
    return true;
}

uint64_t estimate_lora_params(const ModelInspection& model, uint64_t rank) {
    const uint64_t layers = static_cast<uint64_t>(std::max<int64_t>(0, model.num_hidden_layers));
    const uint64_t h = static_cast<uint64_t>(std::max<int64_t>(0, model.hidden_size));
    const uint64_t targets = std::max<uint64_t>(1, model.default_lora_targets.size());
    // Conservative upper bound: each target projects h -> h (or up to 4*h for MLP/QKV).
    const uint64_t mult = (model.family == "gpt2") ? 4ULL : 2ULL;
    uint64_t per_layer = 0;
    uint64_t in_plus_out = 0;
    if (!checked_add(h, mult * h, in_plus_out) ||
        !checked_mul(rank, in_plus_out, per_layer) ||
        !checked_mul(per_layer, targets, per_layer) ||
        !checked_mul(per_layer, layers, per_layer)) {
        return std::numeric_limits<uint64_t>::max();
    }
    return per_layer;
}

}  // namespace

BudgetDecision evaluate_budget(const ModelInspection& model, const BudgetRequest& req) {
    BudgetDecision out;
    if (!model.ok || model.hidden_size <= 0 || model.num_hidden_layers <= 0 || model.vocab_size <= 0) {
        out.limiting_resource = "invalid_request";
        out.reason = "model inspection must succeed with positive dimensions before budgeting";
        return out;
    }
    if (req.lora_rank <= 0 || req.sequence_length <= 0 || req.batch_size <= 0 ||
        req.grad_accumulation_steps <= 0 || req.max_threads <= 0) {
        out.limiting_resource = "invalid_request";
        out.reason = "rank, sequence_length, batch_size, accumulation, and threads must be positive";
        return out;
    }
    if (req.user_cap_bytes == 0 && req.available_memory_bytes == 0) {
        out.limiting_resource = "missing_telemetry";
        out.reason = "neither explicit memory cap nor available memory observation was supplied";
        out.alternative = "provide an explicit --max-memory-bytes cap or valid host memory telemetry";
        return out;
    }

    StageBreakdown& s = out.stages;
    s.base_weights_bytes = std::max<uint64_t>(model.total_tensor_bytes, model.estimated_fp32_bytes);

    const uint64_t lora_params = estimate_lora_params(model, static_cast<uint64_t>(req.lora_rank));
    if (lora_params == std::numeric_limits<uint64_t>::max() ||
        !checked_mul(lora_params, 16ULL, s.lora_state_bytes)) {
        out.limiting_resource = "overflow";
        out.reason = "LoRA state byte calculation overflowed";
        return out;
    }

    const uint64_t B = static_cast<uint64_t>(req.batch_size);
    const uint64_t S = static_cast<uint64_t>(req.sequence_length);
    const uint64_t H = static_cast<uint64_t>(model.hidden_size);
    const uint64_t V = static_cast<uint64_t>(model.vocab_size);
    const uint64_t L = static_cast<uint64_t>(model.num_hidden_layers);

    uint64_t bsh = 0;
    if (!checked_mul(B, S, bsh) || !checked_mul(bsh, H, bsh) || !checked_mul(bsh, 4ULL, bsh)) {
        out.limiting_resource = "overflow";
        out.reason = "activation shape byte calculation overflowed";
        return out;
    }
    // Attention + MLP + backward tape factor per layer (streamed avoids O(S^2) matrix).
    const uint64_t layer_factor = req.streamed_attention ? 8ULL : 16ULL;
    uint64_t act_layers = 0;
    if (!checked_mul(bsh, layer_factor, act_layers) || !checked_mul(act_layers, L, s.activation_bytes)) {
        out.limiting_resource = "overflow";
        out.reason = "layer activation byte calculation overflowed";
        return out;
    }
    // Preference objectives process two branches unless serial replay is enabled.
    const bool is_pref = (req.objective == PlanObjective::DpoLora || req.objective == PlanObjective::KtoLora);
    if (is_pref && !req.serial_preference_replay) {
        if (!checked_mul(s.activation_bytes, 2ULL, s.activation_bytes)) {
            out.limiting_resource = "overflow";
            out.reason = "dual-branch preference activation overflowed";
            return out;
        }
    }

    // Logits scratch: dense FP32 [B, S, V] = 4*B*S*V vs streamed single-row tile.
    uint64_t logits_tile = 0;
    if (req.streamed_head_loss) {
        if (!checked_mul(V, 4ULL, logits_tile) || !checked_mul(logits_tile, 2ULL, s.logits_scratch_bytes)) {
            out.limiting_resource = "overflow";
            out.reason = "streamed logits scratch overflowed";
            return out;
        }
    } else {
        uint64_t bsv = 0;
        if (!checked_mul(B, S, bsv) || !checked_mul(bsv, V, bsv) || !checked_mul(bsv, 4ULL, s.logits_scratch_bytes)) {
            out.limiting_resource = "overflow";
            out.reason = "dense logits scratch overflowed";
            return out;
        }
    }

    // Uncached live reference model requires co-resident base weights.
    if (is_pref && !req.cached_reference_logps) {
        s.reference_bytes = s.base_weights_bytes;
    }

    // Workspace: 8 MiB per worker thread + 16 MiB allocator slack.
    uint64_t thread_ws = 0;
    if (!checked_mul(static_cast<uint64_t>(req.max_threads), 8ULL * kMiB, thread_ws) ||
        !checked_add(thread_ws, 16ULL * kMiB, s.workspace_bytes)) {
        out.limiting_resource = "overflow";
        out.reason = "workspace byte calculation overflowed";
        return out;
    }

    // Cold load peak: base weights + workspace + conversion scratch (25% of base).
    uint64_t conv_scratch = s.base_weights_bytes / 4ULL;
    if (!checked_add(s.base_weights_bytes, conv_scratch, s.cold_load_peak_bytes) ||
        !checked_add(s.cold_load_peak_bytes, s.workspace_bytes, s.cold_load_peak_bytes)) {
        out.limiting_resource = "overflow";
        out.reason = "cold load peak overflowed";
        return out;
    }

    // Training step peak: base + LoRA + activations + logits + reference + workspace.
    uint64_t train_peak = 0;
    if (!checked_add(s.base_weights_bytes, s.lora_state_bytes, train_peak) ||
        !checked_add(train_peak, s.activation_bytes, train_peak) ||
        !checked_add(train_peak, s.logits_scratch_bytes, train_peak) ||
        !checked_add(train_peak, s.reference_bytes, train_peak) ||
        !checked_add(train_peak, s.workspace_bytes, train_peak)) {
        out.limiting_resource = "overflow";
        out.reason = "training step peak overflowed";
        return out;
    }
    s.train_step_peak_bytes = train_peak;
    s.predicted_peak_bytes = std::max(s.cold_load_peak_bytes, s.train_step_peak_bytes);

    // Checkpoint disk budget: 2x LoRA/Adam state + 16 MiB journal/manifest reserve.
    if (!checked_mul(s.lora_state_bytes, 2ULL, s.checkpoint_disk_bytes) ||
        !checked_add(s.checkpoint_disk_bytes, 16ULL * kMiB, s.checkpoint_disk_bytes)) {
        out.limiting_resource = "overflow";
        out.reason = "checkpoint disk budget overflowed";
        return out;
    }

    // Effective limit = min(user_cap, available - max(512 MiB, 20% available)).
    uint64_t limit = std::numeric_limits<uint64_t>::max();
    bool cap_from_user = false;
    if (req.user_cap_bytes > 0) {
        limit = req.user_cap_bytes;
        cap_from_user = true;
    }
    if (req.available_memory_bytes > 0) {
        s.os_reserve_bytes = std::max(kMinOsReserveBytes, req.available_memory_bytes / uint64_t{5});
        const uint64_t headroom = req.available_memory_bytes > s.os_reserve_bytes
                                      ? (req.available_memory_bytes - s.os_reserve_bytes)
                                      : 0ULL;
        if (headroom < limit) {
            limit = headroom;
            cap_from_user = false;
        }
    }
    s.effective_limit_bytes = limit;

    if (s.predicted_peak_bytes > limit) {
        out.limiting_resource = cap_from_user ? "memory_cap" : "os_headroom";
        out.reason = "estimated peak exceeds allowed memory budget before loading weights";
        out.alternative = req.streamed_head_loss
                              ? "enable serial preference replay, reduce microbatch, or use cached reference scores"
                              : "enable streamed_head_loss and streamed_attention";
        return out;
    }

    if (req.check_disk && req.available_disk_bytes > 0 &&
        s.checkpoint_disk_bytes > req.available_disk_bytes) {
        out.limiting_resource = "disk_space";
        out.reason = "insufficient free disk space for double-buffered checkpoint staging";
        out.alternative = "free storage on the job volume before starting training";
        return out;
    }

    out.admitted = true;
    out.limiting_resource = "none";
    out.reason = "plan fits conservative stage-wise memory and disk estimate";
    return out;
}

ThermalController::ThermalController(HysteresisPolicy policy) : policy_(policy) {}

ControllerAction ThermalController::update(const ThermalSample& sample) {
    ControllerAction action;
    if (!initialized_) {
        initialized_ = true;
        last_transition_ms_ = sample.timestamp_ms;
    }

    // Battery floor takes priority even when temperature telemetry is unavailable.
    if (sample.valid_battery && !sample.charging && sample.battery_pct <= policy_.battery_floor_pct) {
        state_ = PressureState::Severe;
        last_transition_ms_ = sample.timestamp_ms;
        action.state = state_;
        action.pause_requested = true;
        action.reason_code = "LOW_BATTERY_FLOOR";
        return action;
    }

    if (!sample.valid_temp) {
        action.state = state_;
        action.conservative_mode = true;
        action.recommended_sleep_ms = 50;
        action.reason_code = "TEMP_UNAVAILABLE_CONSERVATIVE";
        return action;
    }

    if (sample.temp_c >= policy_.critical_enter_c) {
        state_ = PressureState::Critical;
        last_transition_ms_ = sample.timestamp_ms;
        action.state = state_;
        action.abort_requested = true;
        action.pause_requested = true;
        action.reason_code = "CRITICAL_THERMAL";
        return action;
    }

    const bool dwell_elapsed = (sample.timestamp_ms - last_transition_ms_) >= policy_.min_dwell_ms;

    switch (state_) {
        case PressureState::Normal:
            if (sample.temp_c >= policy_.severe_enter_c) {
                state_ = PressureState::Severe;
                last_transition_ms_ = sample.timestamp_ms;
                action.reason_code = "ENTER_SEVERE";
            } else if (sample.temp_c >= policy_.moderate_enter_c) {
                state_ = PressureState::Moderate;
                last_transition_ms_ = sample.timestamp_ms;
                action.reason_code = "ENTER_MODERATE";
            } else {
                action.reason_code = "STEADY_NORMAL";
            }
            break;
        case PressureState::Moderate:
            if (sample.temp_c >= policy_.severe_enter_c) {
                state_ = PressureState::Severe;
                last_transition_ms_ = sample.timestamp_ms;
                action.reason_code = "ENTER_SEVERE";
            } else if (dwell_elapsed && sample.temp_c <= policy_.moderate_exit_c) {
                state_ = PressureState::Normal;
                last_transition_ms_ = sample.timestamp_ms;
                action.reason_code = "EXIT_MODERATE";
            } else {
                action.reason_code = "HOLD_MODERATE";
            }
            break;
        case PressureState::Severe:
            if (dwell_elapsed && sample.temp_c <= policy_.severe_exit_c) {
                state_ = PressureState::Moderate;
                last_transition_ms_ = sample.timestamp_ms;
                action.reason_code = "EXIT_SEVERE";
            } else {
                action.reason_code = "HOLD_SEVERE";
            }
            break;
        case PressureState::Critical:
            if (dwell_elapsed && sample.temp_c <= policy_.severe_exit_c) {
                state_ = PressureState::Severe;
                last_transition_ms_ = sample.timestamp_ms;
                action.reason_code = "RECOVER_FROM_CRITICAL";
            } else {
                action.reason_code = "HOLD_CRITICAL";
            }
            break;
    }

    action.state = state_;
    if (state_ == PressureState::Moderate) {
        action.recommended_sleep_ms = 200;
    } else if (state_ == PressureState::Severe) {
        action.pause_requested = true;
    } else if (state_ == PressureState::Critical) {
        action.pause_requested = true;
        action.abort_requested = true;
    }
    return action;
}

}  // namespace localtune::runtime
