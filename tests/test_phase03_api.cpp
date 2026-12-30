// SPDX-License-Identifier: Apache-2.0
// Phase 03 unit/integration test for the C11 ABI, session state machine,
// bounded event queue (terminal preservation), JSON unknown-field rejection,
// cancellation, and model inspection via the public API.
#include "localtune/localtune.hpp"

#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

void require(bool ok, const char* msg) {
    if (!ok) {
        throw std::runtime_error(msg);
    }
}

}  // namespace

int main(int argc, char** argv) try {
    require(argc >= 3, "usage: test_phase03_api <gpt2_fixture_dir> <bad_index_dir>");
    const std::string gpt2_dir = argv[1];
    const std::string bad_dir = argv[2];

    // 1. Capabilities must accurately reflect verified end-to-end runtime features.
    const auto caps = localtune::capabilities();
    require(caps.has_inspect, "inspect capability must be true");
    require(caps.has_plan, "plan capability must be true");
    require(caps.has_sft_lora, "sft_lora capability must be true");
    require(caps.has_dpo_lora, "dpo_lora capability must be true");
    require(caps.has_kto_lora, "kto_lora capability must be true");
    require(caps.has_durable_resume, "durable_resume capability must be true");

    // 2. ABI version mismatch must return LT_STATUS_VERSION_MISMATCH (exit 8).
    lt_session_config bad_cfg = lt_session_default_config();
    bad_cfg.abi_version = 999u;
    lt_session* raw = nullptr;
    require(lt_session_create(&bad_cfg, &raw) == LT_STATUS_VERSION_MISMATCH,
            "version mismatch not rejected");
    require(raw == nullptr, "handle must remain null on failure");
    require(lt_exit_code_for_status(LT_STATUS_VERSION_MISMATCH) == 8,
            "version mismatch exit code != 8");

    // 3. Unknown JSON config field must be rejected (exit 2).
    localtune::Session s;
    auto info = s.inspect_model(gpt2_dir);
    require(info.family == LT_MODEL_FAMILY_GPT2, "expected GPT2 family");
    require(info.tie_word_embeddings, "expected tied embeddings");
    require(info.tensor_count == 16, "expected 16 GPT-2 tensors");
    require(info.total_tensor_bytes == 19392u, "unexpected GPT-2 tensor bytes");
    require(s.state() == LT_STATE_INSPECTED, "session did not enter INSPECTED");

    size_t needed = 0;
    const char* unknown_json = R"({"schema":"localtune.plan.v1","objective":"sft_lora","bogus_field":1})";
    require(lt_session_plan_json(s.raw(), unknown_json, nullptr, 0, &needed) == LT_STATUS_INVALID_ARGUMENT,
            "unknown JSON config field was accepted");

    // 4. Inspecting malformed model must fail without changing state or leaking path.
    bool caught_bad = false;
    try {
        (void)s.inspect_model(bad_dir);
    } catch (const localtune::Error& e) {
        caught_bad = (e.status() == LT_STATUS_DATA_ERROR || e.status() == LT_STATUS_IO_ERROR);
        require(std::string(e.what()).find(bad_dir) == std::string::npos,
                "error leaked raw model path");
    }
    require(caught_bad, "malformed index fixture was accepted");
    require(s.state() == LT_STATE_INSPECTED, "failed inspect mutated state");

    const char* valid_json = R"({"schema":"localtune.plan.v1","objective":"sft_lora","lora_rank":2})";
    require(lt_session_plan_json(s.raw(), valid_json, nullptr, 0, &needed) == LT_STATUS_BUFFER_TOO_SMALL &&
                needed > 0,
            "valid sft_lora plan JSON was rejected");
    require(s.state() == LT_STATE_PLANNED, "valid plan did not transition to PLANNED");

    // 5. Bounded event queue (size 1) must still preserve terminal cancel event.
    lt_session_config tiny_q = lt_session_default_config();
    tiny_q.max_event_queue = 1u;
    localtune::Session qs(&tiny_q);
    (void)qs.inspect_model(gpt2_dir);  // pushes non-terminal INSPECTED event
    qs.cancel();                       // must drop non-terminal event and retain terminal CANCELLED
    require(qs.overflow_count() == 1u, "expected 1 dropped non-terminal event");
    lt_event ev{};
    require(qs.poll_event(ev), "terminal cancel event was lost");
    require(ev.kind == LT_EVENT_TERMINAL && ev.state == LT_STATE_CANCELLED,
            "retained event is not terminal CANCELLED");
    require(!qs.poll_event(ev), "expected empty event queue");

    std::cout << "PASS: test_phase03_api\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << "FAIL test_phase03_api: " << e.what() << "\n";
    return 1;
}
