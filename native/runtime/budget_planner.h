// SPDX-License-Identifier: Apache-2.0
// Stage-wise memory budget estimator, no-load admission gate, and
// thermal/battery hysteresis controller (Phase 09).
#ifndef LOCALTUNE_RUNTIME_BUDGET_PLANNER_H
#define LOCALTUNE_RUNTIME_BUDGET_PLANNER_H

#include "model_inspector.h"

#include <cstdint>
#include <string>

namespace localtune::runtime {

enum class PlanObjective {
    SftLora,
    DpoLora,
    KtoLora,
};

struct BudgetRequest {
    PlanObjective objective = PlanObjective::SftLora;
    int32_t lora_rank = 4;
    int32_t sequence_length = 32;
    int32_t batch_size = 1;
    int32_t grad_accumulation_steps = 1;
    int32_t max_threads = 1;
    bool streamed_attention = true;
    bool streamed_head_loss = true;
    bool serial_preference_replay = false;
    bool cached_reference_logps = true;
    // User incremental memory cap (0 means derive from available_memory_bytes minus reserve).
    uint64_t user_cap_bytes = 0;
    // Observed available host/device memory (0 means unknown; high-risk plans refuse).
    uint64_t available_memory_bytes = 0;
    // Available free disk space for staging checkpoint (0 skips disk check only if caller explicitly opts out).
    uint64_t available_disk_bytes = 0;
    bool check_disk = true;
};

struct StageBreakdown {
    uint64_t base_weights_bytes = 0;
    uint64_t lora_state_bytes = 0;       // param + grad + Adam m + v (16 B/trainable)
    uint64_t activation_bytes = 0;       // hidden + attention scratch + tape
    uint64_t logits_scratch_bytes = 0;   // 4*B*S*V if dense, or streamed tile
    uint64_t reference_bytes = 0;        // extra live base if uncached ref co-resident
    uint64_t workspace_bytes = 0;        // per-thread scratch + allocator slack
    uint64_t cold_load_peak_bytes = 0;
    uint64_t train_step_peak_bytes = 0;
    uint64_t checkpoint_disk_bytes = 0;  // 2x adapter/optimizer staging + reserve
    uint64_t os_reserve_bytes = 0;
    uint64_t effective_limit_bytes = 0;
    uint64_t predicted_peak_bytes = 0;
};

struct BudgetDecision {
    bool admitted = false;
    std::string limiting_resource;  // "none", "memory_cap", "os_headroom", "disk_space", "overflow", "invalid_request", "missing_telemetry"
    std::string reason;
    std::string alternative;
    StageBreakdown stages{};
};

// Overflow-safe stage-wise estimate performed BEFORE loading weights.
BudgetDecision evaluate_budget(const ModelInspection& model, const BudgetRequest& req);

enum class PressureState {
    Normal,
    Moderate,
    Severe,
    Critical,
};

struct ThermalSample {
    int64_t timestamp_ms = 0;
    bool valid_temp = false;
    float temp_c = 0.0f;
    bool valid_battery = false;
    float battery_pct = 100.0f;
    bool charging = false;
};

struct HysteresisPolicy {
    float moderate_enter_c = 42.0f;
    float moderate_exit_c = 38.0f;
    float severe_enter_c = 48.0f;
    float severe_exit_c = 43.0f;
    float critical_enter_c = 54.0f;
    float battery_floor_pct = 15.0f;
    int64_t min_dwell_ms = 5000;
};

struct ControllerAction {
    PressureState state = PressureState::Normal;
    bool pause_requested = false;
    bool abort_requested = false;
    bool conservative_mode = false;
    uint32_t recommended_sleep_ms = 0;
    std::string reason_code;
};

class ThermalController {
public:
    explicit ThermalController(HysteresisPolicy policy = HysteresisPolicy{});
    ControllerAction update(const ThermalSample& sample);
    PressureState state() const noexcept { return state_; }

private:
    HysteresisPolicy policy_;
    PressureState state_ = PressureState::Normal;
    int64_t last_transition_ms_ = 0;
    bool initialized_ = false;
};

}  // namespace localtune::runtime

#endif  // LOCALTUNE_RUNTIME_BUDGET_PLANNER_H
