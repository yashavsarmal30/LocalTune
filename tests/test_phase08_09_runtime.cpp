// SPDX-License-Identifier: Apache-2.0
// Phase 08 (crash-safe journal, rollback, erase) and Phase 09 (stage-wise budget
// admission, no-load refusal, thermal/battery hysteresis) verification suite.
#include "runtime/budget_planner.h"
#include "runtime/checkpoint_journal.h"
#include "runtime/model_inspector.h"

#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

namespace fs = std::filesystem;
using namespace localtune::runtime;

void require(bool ok, const char* msg) {
    if (!ok) {
        throw std::runtime_error(msg);
    }
}

void test_checkpoint_journal(const fs::path& job_dir) {
    fs::remove_all(job_dir);
    fs::create_directories(job_dir / "gen-99.staging");
    {
        std::ofstream(job_dir / "gen-99.staging" / "orphan.tmp") << "partial";
    }

    CheckpointJournal journal(job_dir.string());
    uint64_t orphans = 0;
    auto ir = journal.initialize_and_recover(orphans);
    require(ir.ok && orphans == 1, "orphan staging directory was not recovered");

    JournalGeneration g1;
    g1.generation = 1;
    g1.parent_generation = 0;
    g1.model_fingerprint = "fp-synth-gpt2-v1";
    g1.objective = "sft_lora";
    g1.global_step = 2;
    g1.epoch = 1;
    g1.sampler_cursor = 2;
    g1.rng_seed = 42;
    g1.adam_step = 2;
    g1.sampler_order = {2, 0, 1};
    g1.has_eval_loss = true;
    g1.eval_loss = 4.125;
    g1.adapter_tensors.push_back({"blocks.0.attn.qkv.lora_A.weight", {2, 2}, {0.1f, -0.2f, 0.3f, 0.4f}});
    g1.adam_slots.push_back({"blocks.0.attn.qkv.lora_A.weight", {0.01f, 0.02f, 0.03f, 0.04f}, {0.001f, 0.002f, 0.003f, 0.004f}});
    require(journal.commit_generation(g1, true).ok, "commit gen 1 failed");
    require(journal.current_generation() == 1, "current != 1 after promote");

    JournalGeneration loaded1;
    require(journal.load_current(loaded1, "fp-synth-gpt2-v1").ok, "load gen 1 failed");
    require(loaded1.global_step == 2 && loaded1.adam_step == 2, "step mismatch");
    require(loaded1.sampler_order == g1.sampler_order, "sampler_order mismatch");
    require(loaded1.adapter_tensors.size() == 1 &&
                loaded1.adapter_tensors[0].data[1] == -0.2f,
            "adapter tensor mismatch");
    require(loaded1.adam_slots.size() == 1 && loaded1.adam_slots[0].v[3] == 0.004f,
            "adam slot mismatch");

    // Stale model fingerprint must be rejected.
    JournalGeneration wrong_fp;
    require(!journal.load_current(wrong_fp, "fp-other-model").ok,
            "stale model fingerprint was accepted");

    // Commit gen 2 as candidate, verify rollback restores gen 1.
    JournalGeneration g2 = g1;
    g2.generation = 2;
    g2.parent_generation = 1;
    g2.global_step = 4;
    g2.adam_step = 4;
    g2.adapter_tensors[0].data[0] = 0.9f;
    require(journal.commit_generation(g2, false).ok, "commit gen 2 failed");
    require(journal.current_generation() == 1, "unactivated candidate displaced CURRENT");
    require(journal.activate_generation(2).ok, "activate gen 2 failed");
    require(journal.current_generation() == 2, "current != 2 after activate");
    require(journal.rollback().ok, "rollback failed");
    require(journal.current_generation() == 1, "rollback did not restore gen 1");

    // Corrupt gen 2 state.bin; loading must fail without affecting CURRENT (gen 1).
    {
        const fs::path bin = job_dir / "gen-2" / "state.bin";
        std::fstream f(bin, std::ios::in | std::ios::out | std::ios::binary);
        char b = 0;
        f.read(&b, 1);
        f.seekp(0);
        b ^= 0x55;
        f.write(&b, 1);
    }
    JournalGeneration corrupt;
    require(!journal.load_generation(2, corrupt).ok, "corrupt state.bin was accepted");
    require(journal.current_generation() == 1, "corrupt gen changed CURRENT");

    // Incompatible schema version must return status 10.
    {
        const fs::path mp = job_dir / "gen-2" / "manifest.json";
        std::ofstream(mp) << R"({"schema":"localtune.journal.v99","state_bytes":1,"state_sha256":"0"})";
    }
    auto vr = journal.load_generation(2, corrupt);
    require(!vr.ok && vr.status_code == 10, "incompatible schema version not rejected with code 10");

    // Erase requires explicit confirmation.
    require(!journal.erase(false).ok, "erase succeeded without confirmation");
    require(fs::exists(job_dir), "unconfirmed erase removed job dir");
    require(journal.erase(true).ok, "confirmed erase failed");
    require(!fs::exists(job_dir), "confirmed erase left job dir behind");
}

void test_budget_planner() {
    ModelInspection model;
    model.ok = true;
    model.family = "gpt2";
    model.hidden_size = 64;
    model.num_hidden_layers = 2;
    model.num_attention_heads = 4;
    model.num_key_value_heads = 4;
    model.vocab_size = 1024;
    model.total_tensor_bytes = 2ULL * 1024ULL * 1024ULL;
    model.estimated_fp32_bytes = 2ULL * 1024ULL * 1024ULL;
    model.default_lora_targets = {"attn_qkv", "attn_proj"};

    BudgetRequest req;
    req.objective = PlanObjective::SftLora;
    req.lora_rank = 4;
    req.sequence_length = 64;
    req.batch_size = 1;
    req.grad_accumulation_steps = 1;
    req.max_threads = 1;
    req.user_cap_bytes = 256ULL * 1024ULL * 1024ULL;
    req.available_memory_bytes = 4ULL * 1024ULL * 1024ULL * 1024ULL;
    req.available_disk_bytes = 512ULL * 1024ULL * 1024ULL;

    auto ok = evaluate_budget(model, req);
    require(ok.admitted && ok.limiting_resource == "none", "valid plan rejected");

    // Tiny cap must refuse before weight allocation.
    BudgetRequest tiny = req;
    tiny.user_cap_bytes = 1024ULL;
    auto refused = evaluate_budget(model, tiny);
    require(!refused.admitted && refused.limiting_resource == "memory_cap",
            "over-budget plan was admitted");

    // Missing telemetry must refuse.
    BudgetRequest notel = req;
    notel.user_cap_bytes = 0;
    notel.available_memory_bytes = 0;
    require(!evaluate_budget(model, notel).admitted, "missing telemetry was admitted");

    // Insufficient disk space must refuse.
    BudgetRequest nodisk = req;
    nodisk.available_disk_bytes = 1024ULL;
    auto dr = evaluate_budget(model, nodisk);
    require(!dr.admitted && dr.limiting_resource == "disk_space", "low-disk plan was admitted");

    // Dense logits scratch must equal 4*B*S*V.
    BudgetRequest dense = req;
    dense.streamed_head_loss = false;
    dense.batch_size = 2;
    dense.sequence_length = 32;
    auto dres = evaluate_budget(model, dense);
    require(dres.stages.logits_scratch_bytes == 4ULL * 2ULL * 32ULL * 1024ULL,
            "dense logits formula mismatch");

    // DPO serial replay halves activations; uncached reference adds base_weights_bytes.
    BudgetRequest dpo_joint = req;
    dpo_joint.objective = PlanObjective::DpoLora;
    dpo_joint.serial_preference_replay = false;
    dpo_joint.cached_reference_logps = false;
    auto jr = evaluate_budget(model, dpo_joint);

    BudgetRequest dpo_serial = dpo_joint;
    dpo_serial.serial_preference_replay = true;
    dpo_serial.cached_reference_logps = true;
    auto sr = evaluate_budget(model, dpo_serial);
    require(jr.stages.reference_bytes == model.estimated_fp32_bytes,
            "uncached DPO missing reference base charge");
    require(sr.stages.reference_bytes == 0, "cached DPO charged reference base");
    require(sr.stages.activation_bytes * 2 == jr.stages.activation_bytes,
            "serial replay did not halve preference activations");
}

void test_thermal_controller() {
    ThermalController ctrl;
    // Unknown temp -> conservative mode.
    auto a0 = ctrl.update({0, false, 0.0f, true, 80.0f, false});
    require(a0.conservative_mode && !a0.abort_requested, "missing temp did not enter conservative mode");
    // Enter moderate at 43 C.
    auto a1 = ctrl.update({1000, true, 43.0f, true, 80.0f, false});
    require(a1.state == PressureState::Moderate && a1.recommended_sleep_ms > 0, "did not enter moderate");
    // Before min_dwell_ms (5000), cooling to 37 C must NOT oscillate back to normal.
    auto a2 = ctrl.update({3000, true, 37.0f, true, 80.0f, false});
    require(a2.state == PressureState::Moderate, "oscillated before dwell elapsed");
    // After dwell elapsed, cooling returns to normal.
    auto a3 = ctrl.update({7000, true, 37.0f, true, 80.0f, false});
    require(a3.state == PressureState::Normal, "did not recover to normal");
    // Low battery floor requests pause even without temperature reading.
    auto a4 = ctrl.update({8000, false, 0.0f, true, 10.0f, false});
    require(a4.pause_requested && a4.state == PressureState::Severe, "low battery floor ignored");
    // Critical thermal requests immediate abort.
    auto a5 = ctrl.update({9000, true, 56.0f, true, 80.0f, true});
    require(a5.abort_requested && a5.state == PressureState::Critical, "critical temp did not abort");
}

}  // namespace

int main() try {
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const fs::path job = fs::temp_directory_path() / ("localtune_p08_test_" + std::to_string(stamp));
    test_checkpoint_journal(job);
    test_budget_planner();
    test_thermal_controller();
    std::cout << "PASS: test_phase08_09_runtime\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << "FAIL test_phase08_09_runtime: " << e.what() << "\n";
    return 1;
}
