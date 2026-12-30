// SPDX-License-Identifier: Apache-2.0
#include "session.h"

#include "third_party/nlohmann/json.hpp"

#include <algorithm>
#include <cstring>
#include <set>

namespace localtune::runtime {

namespace {

using Json = nlohmann::json;

bool is_terminal_state(lt_session_state st) {
    return st == LT_STATE_PAUSED || st == LT_STATE_CANDIDATE ||
           st == LT_STATE_ACTIVE || st == LT_STATE_CANCELLED ||
           st == LT_STATE_FAILED;
}

lt_status map_inspect_status(int code) {
    switch (code) {
        case 0: return LT_STATUS_OK;
        case 1: return LT_STATUS_INVALID_ARGUMENT;
        case 3: return LT_STATUS_UNSUPPORTED;
        case 5: return LT_STATUS_DATA_ERROR;
        case 6: return LT_STATUS_IO_ERROR;
        default: return LT_STATUS_INTERNAL_ERROR;
    }
}

void copy_message(char* dst, size_t cap, const std::string& msg) {
    if (!dst || cap == 0) return;
    const size_t n = std::min(msg.size(), cap - 1);
    std::memcpy(dst, msg.data(), n);
    dst[n] = '\0';
}

bool parse_objective(const std::string& name, lt_objective& out) {
    if (name == "sft_lora") { out = LT_OBJECTIVE_SFT_LORA; return true; }
    if (name == "dpo_lora") { out = LT_OBJECTIVE_DPO_LORA; return true; }
    if (name == "kto_lora") { out = LT_OBJECTIVE_KTO_LORA; return true; }
    return false;
}

}  // namespace

SessionImpl::SessionImpl(const lt_session_config& cfg)
    : max_event_queue_(cfg.max_event_queue > 0 ? std::min<uint32_t>(cfg.max_event_queue, 4096u) : 64u),
      max_threads_(cfg.max_threads > 0 ? std::min<uint32_t>(cfg.max_threads, 16u) : 1u) {}

lt_session_state SessionImpl::state() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return state_;
}

void SessionImpl::push_event_locked(lt_event_kind kind,
                                    lt_session_state st,
                                    lt_status status,
                                    uint64_t step,
                                    const std::string& msg) {
    lt_event ev{};
    ev.struct_size = sizeof(ev);
    ev.abi_version = LOCALTUNE_ABI_VERSION;
    ev.kind = kind;
    ev.state = st;
    ev.status = status;
    ev.sequence = next_seq_++;
    ev.step = step;
    copy_message(ev.message, sizeof(ev.message), msg);

    if (events_.size() >= max_event_queue_) {
        if (kind == LT_EVENT_TERMINAL || is_terminal_state(st)) {
            // Drop oldest non-terminal event so terminal events are never lost.
            auto it = std::find_if(events_.begin(), events_.end(), [](const lt_event& e) {
                return e.kind != LT_EVENT_TERMINAL && !is_terminal_state(e.state);
            });
            if (it != events_.end()) {
                events_.erase(it);
                ++overflow_count_;
            } else if (!events_.empty()) {
                events_.pop_front();
                ++overflow_count_;
            }
        } else {
            ++overflow_count_;
            return;
        }
    }
    events_.push_back(ev);
}

lt_status SessionImpl::inspect_model(const std::string& model_dir,
                                     ModelInspection& out_inspection,
                                     std::string& out_error) {
    if (is_cancelled()) {
        out_error = "session is cancelled";
        return LT_STATUS_CANCELLED;
    }
    ModelInspection info = inspect_model_dir(model_dir);
    out_inspection = info;
    if (!info.ok) {
        out_error = info.error.empty() ? "model inspection failed" : info.error;
        return map_inspect_status(info.status_code);
    }
    std::lock_guard<std::mutex> lock(mutex_);
    if (cancelled_.load()) {
        out_error = "session is cancelled";
        return LT_STATUS_CANCELLED;
    }
    last_inspection_ = info;
    has_inspection_ = true;
    state_ = LT_STATE_INSPECTED;
    push_event_locked(LT_EVENT_STATE_CHANGE, state_, LT_STATUS_OK, 0, "model inspected");
    return LT_STATUS_OK;
}

lt_status SessionImpl::plan(const lt_plan_config& cfg, std::string& out_error) {
    if (is_cancelled()) {
        out_error = "session is cancelled";
        return LT_STATUS_CANCELLED;
    }
    if (cfg.abi_version != LOCALTUNE_ABI_VERSION) {
        out_error = "incompatible plan ABI version";
        return LT_STATUS_VERSION_MISMATCH;
    }
    if (cfg.lora_rank <= 0 || cfg.lora_alpha <= 0.0f ||
        cfg.sequence_length <= 0 || cfg.batch_size <= 0 ||
        cfg.grad_accumulation_steps <= 0) {
        out_error = "plan numeric parameters must be positive";
        return LT_STATUS_INVALID_ARGUMENT;
    }
    lt_capabilities caps{};
    caps.struct_size = sizeof(caps);
    caps.abi_version = LOCALTUNE_ABI_VERSION;
    lt_get_capabilities(&caps);

    if (cfg.objective == LT_OBJECTIVE_SFT_LORA && !caps.has_sft_lora) {
        out_error = "objective sft_lora is not yet enabled in this build (pending phase 05)";
        return LT_STATUS_UNSUPPORTED;
    }
    if (cfg.objective == LT_OBJECTIVE_DPO_LORA && !caps.has_dpo_lora) {
        out_error = "objective dpo_lora is not yet enabled in this build (pending phase 06)";
        return LT_STATUS_UNSUPPORTED;
    }
    if (cfg.objective == LT_OBJECTIVE_KTO_LORA && !caps.has_kto_lora) {
        out_error = "objective kto_lora is not yet enabled in this build (pending phase 07)";
        return LT_STATUS_UNSUPPORTED;
    }
    if (cfg.objective == LT_OBJECTIVE_UNKNOWN) {
        out_error = "unknown training objective";
        return LT_STATUS_INVALID_ARGUMENT;
    }

    std::lock_guard<std::mutex> lock(mutex_);
    if (state_ != LT_STATE_INSPECTED && state_ != LT_STATE_PLANNED) {
        out_error = "inspect a model before planning";
        return LT_STATUS_INVALID_STATE;
    }
    last_plan_ = cfg;
    has_plan_ = true;
    state_ = LT_STATE_PLANNED;
    push_event_locked(LT_EVENT_STATE_CHANGE, state_, LT_STATUS_OK, 0, "plan accepted");
    return LT_STATUS_OK;
}

lt_status SessionImpl::plan_json(const std::string& json_text,
                                 std::string& out_json,
                                 std::string& out_error) {
    lt_plan_config cfg = lt_plan_default_config();
    lt_status st = parse_plan_json(json_text, cfg, out_error);
    if (st != LT_STATUS_OK) {
        return st;
    }
    st = plan(cfg, out_error);
    if (st != LT_STATUS_OK) {
        return st;
    }
    Json out = {
        {"schema", "localtune.cli.v1"},
        {"status", "ok"},
        {"state", lt_session_state_string(state())},
        {"objective", cfg.objective == LT_OBJECTIVE_SFT_LORA ? "sft_lora"
                    : cfg.objective == LT_OBJECTIVE_DPO_LORA ? "dpo_lora" : "kto_lora"},
        {"lora_rank", cfg.lora_rank},
        {"sequence_length", cfg.sequence_length},
        {"batch_size", cfg.batch_size},
        {"grad_accumulation_steps", cfg.grad_accumulation_steps},
        {"max_memory_bytes", cfg.max_memory_bytes},
        {"seed", cfg.seed}
    };
    out_json = out.dump(2);
    return LT_STATUS_OK;
}

lt_status SessionImpl::cancel(std::string& out_error) {
    cancelled_.store(true);
    std::lock_guard<std::mutex> lock(mutex_);
    state_ = LT_STATE_CANCELLED;
    push_event_locked(LT_EVENT_TERMINAL, state_, LT_STATUS_CANCELLED, 0, "session cancelled");
    out_error.clear();
    return LT_STATUS_OK;
}

lt_status SessionImpl::request_pause(std::string& out_error) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (state_ == LT_STATE_CANCELLED) {
        out_error = "session is cancelled";
        return LT_STATUS_CANCELLED;
    }
    pause_requested_.store(true);
    if (state_ == LT_STATE_RUNNING) {
        state_ = LT_STATE_PAUSING;
        push_event_locked(LT_EVENT_STATE_CHANGE, state_, LT_STATUS_OK, 0, "pause requested");
    }
    return LT_STATUS_OK;
}

bool SessionImpl::is_cancelled() const noexcept {
    return cancelled_.load();
}

bool SessionImpl::poll_event(lt_event& out_event) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (events_.empty()) {
        return false;
    }
    out_event = events_.front();
    events_.pop_front();
    return true;
}

uint64_t SessionImpl::overflow_count() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return overflow_count_;
}

std::string SessionImpl::inspection_to_json(const ModelInspection& info) {
    Json j = {
        {"schema", "localtune.cli.v1"},
        {"status", info.ok ? "ok" : "error"},
        {"model_type", info.model_type},
        {"family", info.family},
        {"tie_word_embeddings", info.tie_word_embeddings},
        {"has_tokenizer_json", info.has_tokenizer_json},
        {"has_vocab_merges", info.has_vocab_merges},
        {"has_sharded_index", info.has_sharded_index},
        {"has_single_safetensors", info.has_single_safetensors},
        {"hidden_size", info.hidden_size},
        {"num_hidden_layers", info.num_hidden_layers},
        {"num_attention_heads", info.num_attention_heads},
        {"num_key_value_heads", info.num_key_value_heads},
        {"vocab_size", info.vocab_size},
        {"max_position_embeddings", info.max_position_embeddings},
        {"shard_count", info.shard_count},
        {"tensor_count", info.tensor_count},
        {"total_tensor_bytes", info.total_tensor_bytes},
        {"estimated_fp32_bytes", info.estimated_fp32_bytes},
        {"dtypes", info.dtypes},
        {"default_lora_targets", info.default_lora_targets},
        {"warnings", info.warnings},
        {"capabilities", {
            {"causal_lm_lora", info.causal_lm_lora},
            {"streamed_attention", info.streamed_attention},
            {"activation_checkpointing", info.activation_checkpointing},
            {"frozen_parameter_offload", info.frozen_parameter_offload},
            {"standard_peft_adapter_io", info.standard_peft_adapter_io}
        }}
    };
    return j.dump(2);
}

std::string SessionImpl::capabilities_to_json(const lt_capabilities& caps) {
    Json j = {
        {"schema", "localtune.cli.v1"},
        {"abi_version", caps.abi_version},
        {"version", LOCALTUNE_VERSION_STRING},
        {"capabilities", {
            {"inspect", caps.has_inspect},
            {"plan", caps.has_plan},
            {"sft_lora", caps.has_sft_lora},
            {"dpo_lora", caps.has_dpo_lora},
            {"kto_lora", caps.has_kto_lora},
            {"durable_resume", caps.has_durable_resume},
            {"blas", caps.has_blas},
            {"autograd_engine", caps.has_autograd_engine}
        }}
    };
    return j.dump(2);
}

std::string SessionImpl::error_to_json(lt_status status, const std::string& message) {
    Json j = {
        {"schema", "localtune.cli.v1"},
        {"status", "error"},
        {"code", lt_status_string(status)},
        {"exit_code", lt_exit_code_for_status(status)},
        {"message", message}
    };
    return j.dump(2);
}

lt_status parse_plan_json(const std::string& json_text,
                          lt_plan_config& out_cfg,
                          std::string& out_error) {
    if (json_text.size() > 1024u * 1024u) {
        out_error = "config JSON exceeds 1 MiB limit";
        return LT_STATUS_INVALID_ARGUMENT;
    }
    Json doc;
    try {
        doc = Json::parse(json_text);
    } catch (const std::exception&) {
        out_error = "invalid JSON syntax in plan config";
        return LT_STATUS_INVALID_ARGUMENT;
    }
    if (!doc.is_object()) {
        out_error = "plan config must be a JSON object";
        return LT_STATUS_INVALID_ARGUMENT;
    }
    static const std::set<std::string> kAllowedKeys = {
        "schema", "objective", "max_memory_bytes", "lora_rank", "lora_alpha",
        "sequence_length", "batch_size", "grad_accumulation_steps", "seed"
    };
    for (auto it = doc.begin(); it != doc.end(); ++it) {
        if (kAllowedKeys.find(it.key()) == kAllowedKeys.end()) {
            out_error = "unknown config field: " + it.key();
            return LT_STATUS_INVALID_ARGUMENT;
        }
    }
    if (doc.contains("schema")) {
        if (!doc["schema"].is_string() || doc["schema"].get<std::string>() != "localtune.plan.v1") {
            out_error = "unsupported plan schema; expected localtune.plan.v1";
            return LT_STATUS_VERSION_MISMATCH;
        }
    }
    out_cfg = lt_plan_default_config();
    if (!doc.contains("objective") || !doc["objective"].is_string() ||
        !parse_objective(doc["objective"].get<std::string>(), out_cfg.objective)) {
        out_error = "missing or unknown objective (expected sft_lora, dpo_lora, or kto_lora)";
        return LT_STATUS_INVALID_ARGUMENT;
    }
    auto read_i32 = [&](const char* key, int32_t& dst) -> bool {
        if (!doc.contains(key)) return true;
        if (!doc[key].is_number_integer()) {
            out_error = std::string("field must be integer: ") + key;
            return false;
        }
        const int64_t v = doc[key].get<int64_t>();
        if (v <= 0 || v > 1000000) {
            out_error = std::string("field out of range: ") + key;
            return false;
        }
        dst = static_cast<int32_t>(v);
        return true;
    };
    if (!read_i32("lora_rank", out_cfg.lora_rank) ||
        !read_i32("sequence_length", out_cfg.sequence_length) ||
        !read_i32("batch_size", out_cfg.batch_size) ||
        !read_i32("grad_accumulation_steps", out_cfg.grad_accumulation_steps)) {
        return LT_STATUS_INVALID_ARGUMENT;
    }
    if (doc.contains("lora_alpha")) {
        if (!doc["lora_alpha"].is_number()) {
            out_error = "field must be number: lora_alpha";
            return LT_STATUS_INVALID_ARGUMENT;
        }
        out_cfg.lora_alpha = doc["lora_alpha"].get<float>();
    }
    if (doc.contains("max_memory_bytes")) {
        if (!doc["max_memory_bytes"].is_number_unsigned()) {
            out_error = "field must be unsigned integer: max_memory_bytes";
            return LT_STATUS_INVALID_ARGUMENT;
        }
        out_cfg.max_memory_bytes = doc["max_memory_bytes"].get<uint64_t>();
    }
    if (doc.contains("seed")) {
        if (!doc["seed"].is_number_unsigned()) {
            out_error = "field must be unsigned integer: seed";
            return LT_STATUS_INVALID_ARGUMENT;
        }
        out_cfg.seed = doc["seed"].get<uint64_t>();
    }
    return LT_STATUS_OK;
}

}  // namespace localtune::runtime
