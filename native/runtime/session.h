// SPDX-License-Identifier: Apache-2.0
// Internal session state machine, bounded event queue, and JSON config check.
#ifndef LOCALTUNE_RUNTIME_SESSION_H
#define LOCALTUNE_RUNTIME_SESSION_H

#include "localtune/localtune.h"
#include "model_inspector.h"

#include <atomic>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>

namespace localtune::runtime {

class SessionImpl {
public:
    explicit SessionImpl(const lt_session_config& cfg);

    lt_session_state state() const;
    lt_status inspect_model(const std::string& model_dir,
                            ModelInspection& out_inspection,
                            std::string& out_error);
    lt_status plan(const lt_plan_config& cfg, std::string& out_error);
    lt_status plan_json(const std::string& json_text,
                        std::string& out_json,
                        std::string& out_error);
    lt_status cancel(std::string& out_error);
    lt_status request_pause(std::string& out_error);
    bool is_cancelled() const noexcept;

    bool poll_event(lt_event& out_event);
    uint64_t overflow_count() const;

    static std::string inspection_to_json(const ModelInspection& info);
    static std::string capabilities_to_json(const lt_capabilities& caps);
    static std::string error_to_json(lt_status status, const std::string& message);

private:
    void push_event_locked(lt_event_kind kind,
                           lt_session_state st,
                           lt_status status,
                           uint64_t step,
                           const std::string& msg);

    uint32_t max_event_queue_ = 64;
    uint32_t max_threads_ = 1;
    std::atomic<bool> cancelled_{false};
    std::atomic<bool> pause_requested_{false};

    mutable std::mutex mutex_;
    lt_session_state state_ = LT_STATE_NEW;
    uint64_t next_seq_ = 1;
    uint64_t overflow_count_ = 0;
    std::deque<lt_event> events_;
    bool has_inspection_ = false;
    ModelInspection last_inspection_{};
    bool has_plan_ = false;
    lt_plan_config last_plan_{};
};

// Rejects unknown JSON keys and validates plan fields against capabilities.
lt_status parse_plan_json(const std::string& json_text,
                          lt_plan_config& out_cfg,
                          std::string& out_error);

}  // namespace localtune::runtime

#endif  // LOCALTUNE_RUNTIME_SESSION_H
