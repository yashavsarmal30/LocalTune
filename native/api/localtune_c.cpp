// SPDX-License-Identifier: Apache-2.0
// Pure C11 ABI implementation for LocalTune.
#include "localtune/localtune.h"

#include "runtime/job_runner.h"
#include "runtime/model_inspector.h"
#include "runtime/session.h"

#include "finetune_ops/core/tokenizer.h"
#include "finetune_ops/graph/auto_model.h"

#include <algorithm>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

struct lt_session {
    std::unique_ptr<localtune::runtime::SessionImpl> impl;
};

struct lt_model {
    std::unique_ptr<ops::AutoModelForCausalLM> model;
};

struct lt_tokenizer {
    std::unique_ptr<ops::Tokenizer> tokenizer;
};

struct lt_job_result {
    localtune::runtime::JobRunResult inner;
};

namespace {

thread_local std::string g_last_error;

lt_status set_error(lt_status status, const std::string& msg) {
    g_last_error = msg;
    return status;
}

void clear_error() {
    g_last_error.clear();
}

bool check_header(uint32_t struct_size, uint32_t abi_version, uint32_t expected_size, lt_status& out_status) {
    if (struct_size < sizeof(uint32_t) * 2u || struct_size < expected_size) {
        out_status = set_error(LT_STATUS_INVALID_ARGUMENT, "invalid struct_size");
        return false;
    }
    if (abi_version != LOCALTUNE_ABI_VERSION) {
        out_status = set_error(LT_STATUS_VERSION_MISMATCH, "incompatible ABI version");
        return false;
    }
    return true;
}

lt_model_family map_family(ops::ModelFamily fam) {
    switch (fam) {
        case ops::ModelFamily::GPT2: return LT_MODEL_FAMILY_GPT2;
        case ops::ModelFamily::Gemma: return LT_MODEL_FAMILY_GEMMA;
        case ops::ModelFamily::Qwen: return LT_MODEL_FAMILY_QWEN;
        case ops::ModelFamily::Llama: return LT_MODEL_FAMILY_LLAMA;
        default: return LT_MODEL_FAMILY_UNKNOWN;
    }
}

lt_model_family map_family_str(const std::string& fam) {
    if (fam == "gpt2") return LT_MODEL_FAMILY_GPT2;
    if (fam == "gemma") return LT_MODEL_FAMILY_GEMMA;
    if (fam == "qwen") return LT_MODEL_FAMILY_QWEN;
    if (fam == "llama") return LT_MODEL_FAMILY_LLAMA;
    return LT_MODEL_FAMILY_UNKNOWN;
}

lt_status copy_string_out(const std::string& src, char* dst, size_t capacity, size_t* out_required) {
    if (out_required) {
        *out_required = src.size();
    }
    if (!dst || capacity == 0) {
        return set_error(LT_STATUS_BUFFER_TOO_SMALL, "output buffer too small");
    }
    if (capacity < src.size() + 1u) {
        const size_t n = capacity - 1u;
        std::memcpy(dst, src.data(), n);
        dst[n] = '\0';
        return set_error(LT_STATUS_BUFFER_TOO_SMALL, "output buffer too small");
    }
    std::memcpy(dst, src.data(), src.size());
    dst[src.size()] = '\0';
    clear_error();
    return LT_STATUS_OK;
}

void copy_fixed_str(char* dst, size_t cap, const std::string& src) {
    if (!dst || cap == 0) return;
    const size_t n = std::min(src.size(), cap - 1u);
    std::memcpy(dst, src.data(), n);
    dst[n] = '\0';
}

template <typename Fn>
lt_status run_job_c(const lt_job_options* options, lt_job_result** out_result, Fn&& fn) {
    if (!options || !out_result) {
        return set_error(LT_STATUS_INVALID_ARGUMENT, "options or out_result is null");
    }
    *out_result = nullptr;
    lt_status err = LT_STATUS_OK;
    if (!check_header(options->struct_size, options->abi_version, sizeof(lt_job_options), err)) {
        return err;
    }
    localtune::runtime::JobRunOptions opts;
    if (options->model_dir) opts.model_dir = options->model_dir;
    if (options->data_path) opts.data_path = options->data_path;
    if (options->config_path) opts.config_path = options->config_path;
    if (options->job_dir) opts.job_dir = options->job_dir;
    opts.split = (options->split && options->split[0] != '\0') ? options->split : "validation";
    opts.max_updates = options->max_updates;
    opts.pause_after_update = options->pause_after_update;
    opts.available_memory_bytes = options->available_memory_bytes;
    opts.available_disk_bytes = options->available_disk_bytes;
    opts.confirm_synthetic = options->confirm_synthetic;
    try {
        auto* handle = new lt_job_result();
        handle->inner = fn(opts);
        *out_result = handle;
        if (handle->inner.status != LT_STATUS_OK) {
            return set_error(handle->inner.status, handle->inner.error);
        }
        clear_error();
        return LT_STATUS_OK;
    } catch (const std::exception&) {
        return set_error(LT_STATUS_INTERNAL_ERROR, "unexpected error running job");
    }
}

}  // namespace

extern "C" {

uint32_t lt_abi_version(void) { return LOCALTUNE_ABI_VERSION; }
const char* lt_version_string(void) { return LOCALTUNE_VERSION_STRING; }

const char* lt_status_string(lt_status status) {
    switch (status) {
        case LT_STATUS_OK: return "ok";
        case LT_STATUS_INVALID_ARGUMENT: return "invalid_argument";
        case LT_STATUS_INVALID_STATE: return "invalid_state";
        case LT_STATUS_UNSUPPORTED: return "unsupported";
        case LT_STATUS_BUDGET_REFUSED: return "budget_refused";
        case LT_STATUS_DATA_ERROR: return "data_error";
        case LT_STATUS_IO_ERROR: return "io_error";
        case LT_STATUS_NUMERIC_ERROR: return "numeric_error";
        case LT_STATUS_BUFFER_TOO_SMALL: return "buffer_too_small";
        case LT_STATUS_CANCELLED: return "cancelled";
        case LT_STATUS_VERSION_MISMATCH: return "version_mismatch";
        case LT_STATUS_INTERNAL_ERROR: return "internal_error";
        default: return "unknown";
    }
}

const char* lt_session_state_string(lt_session_state state) {
    switch (state) {
        case LT_STATE_NEW: return "new";
        case LT_STATE_INSPECTED: return "inspected";
        case LT_STATE_PLANNED: return "planned";
        case LT_STATE_RUNNING: return "running";
        case LT_STATE_PAUSING: return "pausing";
        case LT_STATE_PAUSED: return "paused";
        case LT_STATE_EVALUATING: return "evaluating";
        case LT_STATE_CANDIDATE: return "candidate";
        case LT_STATE_ACTIVE: return "active";
        case LT_STATE_CANCELLED: return "cancelled";
        case LT_STATE_FAILED: return "failed";
        default: return "unknown";
    }
}

int lt_exit_code_for_status(lt_status status) {
    switch (status) {
        case LT_STATUS_OK: return 0;
        case LT_STATUS_INVALID_ARGUMENT:
        case LT_STATUS_INVALID_STATE:
        case LT_STATUS_DATA_ERROR:
        case LT_STATUS_BUFFER_TOO_SMALL:
            return 2;
        case LT_STATUS_UNSUPPORTED: return 3;
        case LT_STATUS_BUDGET_REFUSED: return 4;
        case LT_STATUS_IO_ERROR:
        case LT_STATUS_INTERNAL_ERROR:
            return 5;
        case LT_STATUS_NUMERIC_ERROR: return 6;
        case LT_STATUS_CANCELLED: return 7;
        case LT_STATUS_VERSION_MISMATCH: return 8;
        default: return 5;
    }
}

const char* lt_last_error(void) {
    return g_last_error.c_str();
}

size_t lt_get_last_error(char* buffer, size_t capacity) {
    const size_t required = g_last_error.size();
    if (buffer && capacity > 0) {
        const size_t n = std::min(required, capacity - 1u);
        if (n > 0) {
            std::memcpy(buffer, g_last_error.data(), n);
        }
        buffer[n] = '\0';
    }
    return required;
}

lt_status lt_get_capabilities(lt_capabilities* out_caps) {
    if (!out_caps) {
        return set_error(LT_STATUS_INVALID_ARGUMENT, "out_caps is null");
    }
    lt_status err = LT_STATUS_OK;
    if (!check_header(out_caps->struct_size, out_caps->abi_version, sizeof(lt_capabilities), err)) {
        return err;
    }
    out_caps->has_inspect = true;
    out_caps->has_plan = true;
    out_caps->has_sft_lora = true;
    out_caps->has_dpo_lora = true;
    out_caps->has_kto_lora = true;
    out_caps->has_durable_resume = true;
#if defined(USE_BLAS)
    out_caps->has_blas = true;
#else
    out_caps->has_blas = false;
#endif
#if defined(USE_NEW_AUTOGRAD_ENGINE)
    out_caps->has_autograd_engine = true;
#else
    out_caps->has_autograd_engine = false;
#endif
    clear_error();
    return LT_STATUS_OK;
}

lt_session_config lt_session_default_config(void) {
    lt_session_config cfg{};
    cfg.struct_size = sizeof(cfg);
    cfg.abi_version = LOCALTUNE_ABI_VERSION;
    cfg.max_event_queue = 64u;
    cfg.max_threads = 1u;
    return cfg;
}

lt_plan_config lt_plan_default_config(void) {
    lt_plan_config cfg{};
    cfg.struct_size = sizeof(cfg);
    cfg.abi_version = LOCALTUNE_ABI_VERSION;
    cfg.objective = LT_OBJECTIVE_SFT_LORA;
    cfg.max_memory_bytes = 0u;
    cfg.lora_rank = 4;
    cfg.lora_alpha = 8.0f;
    cfg.sequence_length = 32;
    cfg.batch_size = 1;
    cfg.grad_accumulation_steps = 1;
    cfg.seed = 42u;
    return cfg;
}

lt_model_params lt_model_default_params(void) {
    lt_model_params p{};
    p.struct_size = sizeof(p);
    p.abi_version = LOCALTUNE_ABI_VERSION;
    p.load_weights = true;
    p.auto_promote_fp16 = true;
    p.strict_shape_check = true;
    return p;
}

lt_lora_params lt_lora_default_params(void) {
    lt_lora_params p{};
    p.struct_size = sizeof(p);
    p.abi_version = LOCALTUNE_ABI_VERSION;
    p.rank = 4;
    p.alpha = 8.0f;
    p.dropout = 0.0f;
    p.seed = 42u;
    p.target_modules = nullptr;
    p.target_module_count = 0u;
    return p;
}

lt_tokenizer_encode_params lt_tokenizer_encode_default_params(void) {
    lt_tokenizer_encode_params p{};
    p.struct_size = sizeof(p);
    p.abi_version = LOCALTUNE_ABI_VERSION;
    p.add_special_tokens = false;
    p.max_length = 0;
    p.truncation = true;
    return p;
}

lt_tokenizer_decode_params lt_tokenizer_decode_default_params(void) {
    lt_tokenizer_decode_params p{};
    p.struct_size = sizeof(p);
    p.abi_version = LOCALTUNE_ABI_VERSION;
    p.skip_special_tokens = true;
    return p;
}

lt_job_options lt_job_default_options(void) {
    lt_job_options opts{};
    opts.struct_size = sizeof(opts);
    opts.abi_version = LOCALTUNE_ABI_VERSION;
    opts.model_dir = nullptr;
    opts.data_path = nullptr;
    opts.config_path = nullptr;
    opts.job_dir = nullptr;
    opts.split = "validation";
    opts.max_updates = 2;
    opts.pause_after_update = 0;
    opts.available_memory_bytes = 0u;
    opts.available_disk_bytes = 0u;
    opts.generation = 0u;
    opts.confirm_synthetic = false;
    return opts;
}

lt_status lt_session_create(const lt_session_config* config, lt_session** out_session) {
    if (!out_session) {
        return set_error(LT_STATUS_INVALID_ARGUMENT, "out_session is null");
    }
    *out_session = nullptr;
    lt_session_config cfg = lt_session_default_config();
    if (config) {
        lt_status err = LT_STATUS_OK;
        if (!check_header(config->struct_size, config->abi_version, sizeof(lt_session_config), err)) {
            return err;
        }
        cfg = *config;
    }
    try {
        auto* handle = new lt_session();
        handle->impl = std::make_unique<localtune::runtime::SessionImpl>(cfg);
        *out_session = handle;
        clear_error();
        return LT_STATUS_OK;
    } catch (const std::exception&) {
        return set_error(LT_STATUS_INTERNAL_ERROR, "failed to allocate session");
    }
}

void lt_session_destroy(lt_session* session) {
    delete session;
}

lt_status lt_session_get_state(const lt_session* session, lt_session_state* out_state) {
    if (!session || !session->impl || !out_state) {
        return set_error(LT_STATUS_INVALID_ARGUMENT, "session or out_state is null");
    }
    *out_state = session->impl->state();
    clear_error();
    return LT_STATUS_OK;
}

lt_status lt_session_inspect_model(lt_session* session, const char* model_dir, lt_inspect_result* out_result) {
    if (!session || !session->impl || !model_dir || !out_result) {
        return set_error(LT_STATUS_INVALID_ARGUMENT, "invalid argument to lt_session_inspect_model");
    }
    lt_status err = LT_STATUS_OK;
    if (!check_header(out_result->struct_size, out_result->abi_version, sizeof(lt_inspect_result), err)) {
        return err;
    }
    try {
        localtune::runtime::ModelInspection info;
        std::string msg;
        lt_status st = session->impl->inspect_model(model_dir, info, msg);
        if (st != LT_STATUS_OK) {
            return set_error(st, msg);
        }
        out_result->family = map_family_str(info.family);
        out_result->tie_word_embeddings = info.tie_word_embeddings;
        out_result->has_tokenizer_json = info.has_tokenizer_json;
        out_result->has_vocab_merges = info.has_vocab_merges;
        out_result->has_sharded_index = info.has_sharded_index;
        out_result->has_single_safetensors = info.has_single_safetensors;
        out_result->causal_lm_lora = info.causal_lm_lora;
        out_result->streamed_attention = info.streamed_attention;
        out_result->activation_checkpointing = info.activation_checkpointing;
        out_result->frozen_parameter_offload = info.frozen_parameter_offload;
        out_result->hidden_size = info.hidden_size;
        out_result->num_hidden_layers = info.num_hidden_layers;
        out_result->num_attention_heads = info.num_attention_heads;
        out_result->num_key_value_heads = info.num_key_value_heads;
        out_result->vocab_size = info.vocab_size;
        out_result->max_position_embeddings = info.max_position_embeddings;
        out_result->shard_count = info.shard_count;
        out_result->tensor_count = info.tensor_count;
        out_result->total_tensor_bytes = info.total_tensor_bytes;
        out_result->estimated_fp32_bytes = info.estimated_fp32_bytes;
        copy_fixed_str(out_result->model_type, sizeof(out_result->model_type), info.model_type);
        clear_error();
        return LT_STATUS_OK;
    } catch (const std::exception&) {
        return set_error(LT_STATUS_INTERNAL_ERROR, "unexpected error inspecting model");
    }
}

lt_status lt_session_inspect_json(lt_session* session,
                                  const char* model_dir,
                                  char* json_buffer,
                                  size_t capacity,
                                  size_t* out_required_size) {
    if (!session || !session->impl || !model_dir || !out_required_size) {
        return set_error(LT_STATUS_INVALID_ARGUMENT, "invalid argument to lt_session_inspect_json");
    }
    try {
        localtune::runtime::ModelInspection info;
        std::string msg;
        lt_status st = session->impl->inspect_model(model_dir, info, msg);
        if (st != LT_STATUS_OK) {
            return set_error(st, msg);
        }
        return copy_string_out(localtune::runtime::SessionImpl::inspection_to_json(info),
                               json_buffer, capacity, out_required_size);
    } catch (const std::exception&) {
        return set_error(LT_STATUS_INTERNAL_ERROR, "unexpected error serializing inspection");
    }
}

lt_status lt_session_plan(lt_session* session, const lt_plan_config* plan_cfg) {
    if (!session || !session->impl || !plan_cfg) {
        return set_error(LT_STATUS_INVALID_ARGUMENT, "invalid argument to lt_session_plan");
    }
    lt_status err = LT_STATUS_OK;
    if (!check_header(plan_cfg->struct_size, plan_cfg->abi_version, sizeof(lt_plan_config), err)) {
        return err;
    }
    std::string msg;
    lt_status st = session->impl->plan(*plan_cfg, msg);
    if (st != LT_STATUS_OK) {
        return set_error(st, msg);
    }
    clear_error();
    return LT_STATUS_OK;
}

lt_status lt_session_plan_json(lt_session* session,
                               const char* config_json,
                               char* out_buffer,
                               size_t capacity,
                               size_t* out_required_size) {
    if (!session || !session->impl || !config_json || !out_required_size) {
        return set_error(LT_STATUS_INVALID_ARGUMENT, "invalid argument to lt_session_plan_json");
    }
    try {
        std::string out_json;
        std::string msg;
        lt_status st = session->impl->plan_json(config_json, out_json, msg);
        if (st != LT_STATUS_OK) {
            return set_error(st, msg);
        }
        return copy_string_out(out_json, out_buffer, capacity, out_required_size);
    } catch (const std::exception&) {
        return set_error(LT_STATUS_INTERNAL_ERROR, "unexpected error planning job");
    }
}

lt_status lt_session_start(lt_session* session) {
    if (!session || !session->impl) {
        return set_error(LT_STATUS_INVALID_ARGUMENT, "session is null");
    }
    return set_error(LT_STATUS_UNSUPPORTED, "training execution is not enabled yet (pending phases 05-07)");
}

lt_status lt_session_request_pause(lt_session* session) {
    if (!session || !session->impl) {
        return set_error(LT_STATUS_INVALID_ARGUMENT, "session is null");
    }
    std::string msg;
    lt_status st = session->impl->request_pause(msg);
    return st == LT_STATUS_OK ? (clear_error(), st) : set_error(st, msg);
}

lt_status lt_session_cancel(lt_session* session) {
    if (!session || !session->impl) {
        return set_error(LT_STATUS_INVALID_ARGUMENT, "session is null");
    }
    std::string msg;
    lt_status st = session->impl->cancel(msg);
    return st == LT_STATUS_OK ? (clear_error(), st) : set_error(st, msg);
}

lt_status lt_session_resume(lt_session* session, const char* job_dir) {
    if (!session || !session->impl || !job_dir) {
        return set_error(LT_STATUS_INVALID_ARGUMENT, "invalid argument to lt_session_resume");
    }
    return set_error(LT_STATUS_UNSUPPORTED, "durable resume is not enabled yet (pending phase 08)");
}

lt_status lt_session_evaluate(lt_session* session, const char* job_dir, const char* split) {
    if (!session || !session->impl || !job_dir || !split) {
        return set_error(LT_STATUS_INVALID_ARGUMENT, "invalid argument to lt_session_evaluate");
    }
    return set_error(LT_STATUS_UNSUPPORTED, "evaluation is not enabled yet (pending phase 05)");
}

lt_status lt_session_activate(lt_session* session, const char* job_dir) {
    if (!session || !session->impl || !job_dir) {
        return set_error(LT_STATUS_INVALID_ARGUMENT, "invalid argument to lt_session_activate");
    }
    return set_error(LT_STATUS_UNSUPPORTED, "candidate activation is not enabled yet (pending phase 08)");
}

lt_status lt_session_rollback(lt_session* session, const char* job_dir) {
    if (!session || !session->impl || !job_dir) {
        return set_error(LT_STATUS_INVALID_ARGUMENT, "invalid argument to lt_session_rollback");
    }
    return set_error(LT_STATUS_UNSUPPORTED, "rollback is not enabled yet (pending phase 08)");
}

lt_status lt_session_delete(lt_session* session, const char* job_dir, bool confirm_synthetic) {
    if (!session || !session->impl || !job_dir) {
        return set_error(LT_STATUS_INVALID_ARGUMENT, "invalid argument to lt_session_delete");
    }
    (void)confirm_synthetic;
    return set_error(LT_STATUS_UNSUPPORTED, "job deletion is not enabled yet (pending phase 08)");
}

lt_status lt_session_poll_event(lt_session* session, lt_event* out_event, bool* out_has_event) {
    if (!session || !session->impl || !out_event || !out_has_event) {
        return set_error(LT_STATUS_INVALID_ARGUMENT, "invalid argument to lt_session_poll_event");
    }
    lt_status err = LT_STATUS_OK;
    if (!check_header(out_event->struct_size, out_event->abi_version, sizeof(lt_event), err)) {
        return err;
    }
    *out_has_event = session->impl->poll_event(*out_event);
    clear_error();
    return LT_STATUS_OK;
}

lt_status lt_session_overflow_count(const lt_session* session, uint64_t* out_count) {
    if (!session || !session->impl || !out_count) {
        return set_error(LT_STATUS_INVALID_ARGUMENT, "invalid argument to lt_session_overflow_count");
    }
    *out_count = session->impl->overflow_count();
    clear_error();
    return LT_STATUS_OK;
}

bool lt_session_is_cancelled(const lt_session* session) {
    return session && session->impl ? session->impl->is_cancelled() : false;
}

lt_status lt_model_load_from_dir(const char* model_dir, const lt_model_params* params, lt_model** out_model) {
    if (!model_dir || !out_model) {
        return set_error(LT_STATUS_INVALID_ARGUMENT, "model_dir or out_model is null");
    }
    *out_model = nullptr;
    lt_model_params p = lt_model_default_params();
    if (params) {
        lt_status err = LT_STATUS_OK;
        if (!check_header(params->struct_size, params->abi_version, sizeof(lt_model_params), err)) {
            return err;
        }
        p = *params;
    }
    // Always run bounded header/config inspection before allocating weight buffers.
    auto info = localtune::runtime::inspect_model_dir(model_dir);
    if (!info.ok) {
        lt_status st = info.status_code == 3 ? LT_STATUS_UNSUPPORTED
                     : info.status_code == 5 ? LT_STATUS_DATA_ERROR
                     : info.status_code == 6 ? LT_STATUS_IO_ERROR
                     : LT_STATUS_INVALID_ARGUMENT;
        return set_error(st, info.error);
    }
    try {
        ops::AutoModelLoadOptions opts;
        opts.load_weights = p.load_weights;
        opts.verbose = false;
        opts.safetensors_options.auto_promote_fp16 = p.auto_promote_fp16;
        opts.safetensors_options.strict_shape_check = p.strict_shape_check;
        opts.safetensors_options.verbose = false;
        auto* handle = new lt_model();
        handle->model = ops::AutoModelForCausalLM::from_pretrained(model_dir, opts);
        *out_model = handle;
        clear_error();
        return LT_STATUS_OK;
    } catch (const std::invalid_argument&) {
        return set_error(LT_STATUS_DATA_ERROR, "model configuration rejected by loader");
    } catch (const std::exception&) {
        return set_error(LT_STATUS_IO_ERROR, "failed to load model weights");
    }
}

void lt_model_free(lt_model* model) {
    delete model;
}

lt_status lt_model_get_family(const lt_model* model, lt_model_family* out_family) {
    if (!model || !model->model || !out_family) {
        return set_error(LT_STATUS_INVALID_ARGUMENT, "model or out_family is null");
    }
    *out_family = map_family(model->model->family());
    clear_error();
    return LT_STATUS_OK;
}

lt_status lt_model_init_lora(lt_model* model, const lt_lora_params* params) {
    if (!model || !model->model) {
        return set_error(LT_STATUS_INVALID_ARGUMENT, "model is null");
    }
    lt_lora_params p = lt_lora_default_params();
    if (params) {
        lt_status err = LT_STATUS_OK;
        if (!check_header(params->struct_size, params->abi_version, sizeof(lt_lora_params), err)) {
            return err;
        }
        p = *params;
    }
    try {
        ops::AutoLoraConfig cfg;
        cfg.rank = p.rank;
        cfg.alpha = p.alpha;
        cfg.dropout = p.dropout;
        cfg.seed = p.seed;
        if (p.target_modules && p.target_module_count > 0) {
            cfg.target_modules.reserve(p.target_module_count);
            for (size_t i = 0; i < p.target_module_count; ++i) {
                if (!p.target_modules[i].data && p.target_modules[i].size > 0) {
                    return set_error(LT_STATUS_INVALID_ARGUMENT, "null target module string");
                }
                cfg.target_modules.emplace_back(p.target_modules[i].data, p.target_modules[i].size);
            }
        }
        model->model->init_lora(cfg);
        clear_error();
        return LT_STATUS_OK;
    } catch (const std::invalid_argument&) {
        return set_error(LT_STATUS_INVALID_ARGUMENT, "invalid LoRA configuration");
    } catch (const std::exception&) {
        return set_error(LT_STATUS_INVALID_STATE, "failed to initialize LoRA adapters");
    }
}

lt_status lt_model_get_trainable_tensor_count(const lt_model* model, size_t* out_count) {
    if (!model || !model->model || !out_count) {
        return set_error(LT_STATUS_INVALID_ARGUMENT, "model or out_count is null");
    }
    *out_count = const_cast<ops::AutoModelForCausalLM*>(model->model.get())->trainable_parameters().size();
    clear_error();
    return LT_STATUS_OK;
}

lt_status lt_tokenizer_load_from_dir(const char* model_dir, lt_tokenizer** out_tokenizer) {
    if (!model_dir || !out_tokenizer) {
        return set_error(LT_STATUS_INVALID_ARGUMENT, "model_dir or out_tokenizer is null");
    }
    *out_tokenizer = nullptr;
    try {
        auto* handle = new lt_tokenizer();
        handle->tokenizer = ops::TokenizerFactory::from_pretrained(model_dir);
        *out_tokenizer = handle;
        clear_error();
        return LT_STATUS_OK;
    } catch (const std::exception&) {
        return set_error(LT_STATUS_DATA_ERROR, "failed to load tokenizer assets");
    }
}

void lt_tokenizer_free(lt_tokenizer* tokenizer) {
    delete tokenizer;
}

lt_status lt_tokenizer_encode(lt_tokenizer* tokenizer,
                              lt_string_view text,
                              const lt_tokenizer_encode_params* params,
                              int32_t* tokens,
                              size_t token_capacity,
                              size_t* out_token_count) {
    if (!tokenizer || !tokenizer->tokenizer || !out_token_count) {
        return set_error(LT_STATUS_INVALID_ARGUMENT, "invalid argument to lt_tokenizer_encode");
    }
    if (!text.data && text.size > 0) {
        return set_error(LT_STATUS_INVALID_ARGUMENT, "null text buffer with nonzero size");
    }
    lt_tokenizer_encode_params p = lt_tokenizer_encode_default_params();
    if (params) {
        lt_status err = LT_STATUS_OK;
        if (!check_header(params->struct_size, params->abi_version, sizeof(lt_tokenizer_encode_params), err)) {
            return err;
        }
        p = *params;
    }
    try {
        const std::string input = text.data ? std::string(text.data, text.size) : std::string();
        auto encoded = tokenizer->tokenizer->encode_with_attention(input, p.max_length, p.truncation);
        *out_token_count = encoded.input_ids.size();
        if (encoded.input_ids.empty()) {
            clear_error();
            return LT_STATUS_OK;
        }
        if (!tokens || token_capacity < encoded.input_ids.size()) {
            return set_error(LT_STATUS_BUFFER_TOO_SMALL, "token buffer too small");
        }
        for (size_t i = 0; i < encoded.input_ids.size(); ++i) {
            tokens[i] = static_cast<int32_t>(encoded.input_ids[i]);
        }
        clear_error();
        return LT_STATUS_OK;
    } catch (const std::exception&) {
        return set_error(LT_STATUS_DATA_ERROR, "tokenizer encode failed");
    }
}

lt_status lt_tokenizer_decode(lt_tokenizer* tokenizer,
                              const int32_t* tokens,
                              size_t token_count,
                              const lt_tokenizer_decode_params* params,
                              char* text,
                              size_t text_capacity,
                              size_t* out_text_size) {
    if (!tokenizer || !tokenizer->tokenizer || !out_text_size) {
        return set_error(LT_STATUS_INVALID_ARGUMENT, "invalid argument to lt_tokenizer_decode");
    }
    if (!tokens && token_count > 0) {
        return set_error(LT_STATUS_INVALID_ARGUMENT, "null tokens buffer with nonzero count");
    }
    if (params) {
        lt_status err = LT_STATUS_OK;
        if (!check_header(params->struct_size, params->abi_version, sizeof(lt_tokenizer_decode_params), err)) {
            return err;
        }
    }
    try {
        std::vector<int> ids;
        ids.reserve(token_count);
        for (size_t i = 0; i < token_count; ++i) {
            ids.push_back(static_cast<int>(tokens[i]));
        }
        const std::string decoded = tokenizer->tokenizer->decode(ids);
        return copy_string_out(decoded, text, text_capacity, out_text_size);
    } catch (const std::exception&) {
        return set_error(LT_STATUS_DATA_ERROR, "tokenizer decode failed");
    }
}

lt_status lt_job_plan(const lt_job_options* options, lt_job_result** out_result) {
    return run_job_c(options, out_result, [](const auto& opts) {
        return localtune::runtime::run_job_plan(opts);
    });
}

lt_status lt_job_train(const lt_job_options* options, bool resume_existing, lt_job_result** out_result) {
    return run_job_c(options, out_result, [resume_existing](const auto& opts) {
        return localtune::runtime::run_job_train(opts, resume_existing);
    });
}

lt_status lt_job_evaluate(const lt_job_options* options, lt_job_result** out_result) {
    return run_job_c(options, out_result, [](const auto& opts) {
        return localtune::runtime::run_job_evaluate(opts);
    });
}

lt_status lt_job_activate(const lt_job_options* options, lt_job_result** out_result) {
    const uint64_t gen = options ? options->generation : 0u;
    return run_job_c(options, out_result, [gen](const auto& opts) {
        return localtune::runtime::run_job_activate(opts, gen);
    });
}

lt_status lt_job_rollback(const lt_job_options* options, lt_job_result** out_result) {
    return run_job_c(options, out_result, [](const auto& opts) {
        return localtune::runtime::run_job_rollback(opts);
    });
}

lt_status lt_job_delete(const lt_job_options* options, lt_job_result** out_result) {
    return run_job_c(options, out_result, [](const auto& opts) {
        return localtune::runtime::run_job_delete(opts);
    });
}

lt_status lt_job_benchmark(const lt_job_options* options, lt_job_result** out_result) {
    return run_job_c(options, out_result, [](const auto& opts) {
        return localtune::runtime::run_job_benchmark(opts);
    });
}

lt_status lt_job_result_status(const lt_job_result* result) {
    return result ? result->inner.status : LT_STATUS_INVALID_ARGUMENT;
}

const char* lt_job_result_json(const lt_job_result* result) {
    return result ? result->inner.json.c_str() : "";
}

const char* lt_job_result_error(const lt_job_result* result) {
    return result ? result->inner.error.c_str() : "null result";
}

void lt_job_result_free(lt_job_result* result) {
    delete result;
}

}  // extern "C"
