/* SPDX-License-Identifier: Apache-2.0 */
/* Public C11 ABI for LocalTune. No private includes, no C++ syntax. */
#ifndef LOCALTUNE_H
#define LOCALTUNE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32) && defined(LOCALTUNE_SHARED)
#  if defined(LOCALTUNE_BUILD)
#    define LT_API __declspec(dllexport)
#  else
#    define LT_API __declspec(dllimport)
#  endif
#elif defined(__GNUC__) || defined(__clang__)
#  define LT_API __attribute__((visibility("default")))
#else
#  define LT_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define LOCALTUNE_ABI_VERSION 1u
#define LOCALTUNE_VERSION_MAJOR 0
#define LOCALTUNE_VERSION_MINOR 1
#define LOCALTUNE_VERSION_PATCH 0
#define LOCALTUNE_VERSION_STRING "0.1.0"

typedef struct lt_session lt_session;
typedef struct lt_model lt_model;
typedef struct lt_tokenizer lt_tokenizer;
typedef struct lt_job_result lt_job_result;

typedef enum lt_status {
    LT_STATUS_OK = 0,
    LT_STATUS_INVALID_ARGUMENT = 1,
    LT_STATUS_INVALID_STATE = 2,
    LT_STATUS_UNSUPPORTED = 3,
    LT_STATUS_BUDGET_REFUSED = 4,
    LT_STATUS_DATA_ERROR = 5,
    LT_STATUS_IO_ERROR = 6,
    LT_STATUS_NUMERIC_ERROR = 7,
    LT_STATUS_BUFFER_TOO_SMALL = 8,
    LT_STATUS_CANCELLED = 9,
    LT_STATUS_VERSION_MISMATCH = 10,
    LT_STATUS_INTERNAL_ERROR = 11
} lt_status;

typedef enum lt_session_state {
    LT_STATE_NEW = 0,
    LT_STATE_INSPECTED = 1,
    LT_STATE_PLANNED = 2,
    LT_STATE_RUNNING = 3,
    LT_STATE_PAUSING = 4,
    LT_STATE_PAUSED = 5,
    LT_STATE_EVALUATING = 6,
    LT_STATE_CANDIDATE = 7,
    LT_STATE_ACTIVE = 8,
    LT_STATE_CANCELLED = 9,
    LT_STATE_FAILED = 10
} lt_session_state;

typedef enum lt_model_family {
    LT_MODEL_FAMILY_UNKNOWN = 0,
    LT_MODEL_FAMILY_GPT2 = 1,
    LT_MODEL_FAMILY_GEMMA = 2,
    LT_MODEL_FAMILY_QWEN = 3,
    LT_MODEL_FAMILY_LLAMA = 4
} lt_model_family;

typedef enum lt_objective {
    LT_OBJECTIVE_UNKNOWN = 0,
    LT_OBJECTIVE_SFT_LORA = 1,
    LT_OBJECTIVE_DPO_LORA = 2,
    LT_OBJECTIVE_KTO_LORA = 3
} lt_objective;

typedef enum lt_event_kind {
    LT_EVENT_NONE = 0,
    LT_EVENT_STATE_CHANGE = 1,
    LT_EVENT_PROGRESS = 2,
    LT_EVENT_WARNING = 3,
    LT_EVENT_TERMINAL = 4
} lt_event_kind;

typedef struct lt_string_view {
    const char *data;
    size_t size;
} lt_string_view;

typedef struct lt_capabilities {
    uint32_t struct_size;
    uint32_t abi_version;
    bool has_inspect;
    bool has_plan;
    bool has_sft_lora;
    bool has_dpo_lora;
    bool has_kto_lora;
    bool has_durable_resume;
    bool has_blas;
    bool has_autograd_engine;
} lt_capabilities;

typedef struct lt_session_config {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t max_event_queue;
    uint32_t max_threads;
} lt_session_config;

typedef struct lt_inspect_result {
    uint32_t struct_size;
    uint32_t abi_version;
    lt_model_family family;
    bool tie_word_embeddings;
    bool has_tokenizer_json;
    bool has_vocab_merges;
    bool has_sharded_index;
    bool has_single_safetensors;
    bool causal_lm_lora;
    bool streamed_attention;
    bool activation_checkpointing;
    bool frozen_parameter_offload;
    int64_t hidden_size;
    int64_t num_hidden_layers;
    int64_t num_attention_heads;
    int64_t num_key_value_heads;
    int64_t vocab_size;
    int64_t max_position_embeddings;
    int64_t shard_count;
    int64_t tensor_count;
    uint64_t total_tensor_bytes;
    uint64_t estimated_fp32_bytes;
    char model_type[64];
} lt_inspect_result;

typedef struct lt_plan_config {
    uint32_t struct_size;
    uint32_t abi_version;
    lt_objective objective;
    uint64_t max_memory_bytes;
    int32_t lora_rank;
    float lora_alpha;
    int32_t sequence_length;
    int32_t batch_size;
    int32_t grad_accumulation_steps;
    uint64_t seed;
} lt_plan_config;

typedef struct lt_event {
    uint32_t struct_size;
    uint32_t abi_version;
    lt_event_kind kind;
    lt_session_state state;
    lt_status status;
    uint64_t sequence;
    uint64_t step;
    char message[160];
} lt_event;

typedef struct lt_model_params {
    uint32_t struct_size;
    uint32_t abi_version;
    bool load_weights;
    bool auto_promote_fp16;
    bool strict_shape_check;
} lt_model_params;

typedef struct lt_lora_params {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t rank;
    float alpha;
    float dropout;
    uint64_t seed;
    const lt_string_view *target_modules;
    size_t target_module_count;
} lt_lora_params;

typedef struct lt_tokenizer_encode_params {
    uint32_t struct_size;
    uint32_t abi_version;
    bool add_special_tokens;
    int32_t max_length;
    bool truncation;
} lt_tokenizer_encode_params;

typedef struct lt_tokenizer_decode_params {
    uint32_t struct_size;
    uint32_t abi_version;
    bool skip_special_tokens;
} lt_tokenizer_decode_params;

typedef struct lt_job_options {
    uint32_t struct_size;
    uint32_t abi_version;
    const char *model_dir;
    const char *data_path;
    const char *config_path;
    const char *job_dir;
    const char *split;
    int32_t max_updates;
    int32_t pause_after_update;
    uint64_t available_memory_bytes;
    uint64_t available_disk_bytes;
    uint64_t generation;
    bool confirm_synthetic;
} lt_job_options;

/* Version, status, capabilities, and thread-local sanitized error reporting. */
LT_API uint32_t lt_abi_version(void);
LT_API const char *lt_version_string(void);
LT_API const char *lt_status_string(lt_status status);
LT_API const char *lt_session_state_string(lt_session_state state);
LT_API int lt_exit_code_for_status(lt_status status);
LT_API const char *lt_last_error(void);
LT_API size_t lt_get_last_error(char *buffer, size_t capacity);
LT_API lt_status lt_get_capabilities(lt_capabilities *out_caps);

/* Default struct initializers (always populate struct_size and abi_version). */
LT_API lt_session_config lt_session_default_config(void);
LT_API lt_plan_config lt_plan_default_config(void);
LT_API lt_model_params lt_model_default_params(void);
LT_API lt_lora_params lt_lora_default_params(void);
LT_API lt_tokenizer_encode_params lt_tokenizer_encode_default_params(void);
LT_API lt_tokenizer_decode_params lt_tokenizer_decode_default_params(void);
LT_API lt_job_options lt_job_default_options(void);

/* Session lifecycle and state machine. */
LT_API lt_status lt_session_create(
    const lt_session_config *config,
    lt_session **out_session);
LT_API void lt_session_destroy(lt_session *session);
LT_API lt_status lt_session_get_state(
    const lt_session *session,
    lt_session_state *out_state);
LT_API lt_status lt_session_inspect_model(
    lt_session *session,
    const char *model_dir,
    lt_inspect_result *out_result);
LT_API lt_status lt_session_inspect_json(
    lt_session *session,
    const char *model_dir,
    char *json_buffer,
    size_t capacity,
    size_t *out_required_size);
LT_API lt_status lt_session_plan(
    lt_session *session,
    const lt_plan_config *plan_cfg);
LT_API lt_status lt_session_plan_json(
    lt_session *session,
    const char *config_json,
    char *out_buffer,
    size_t capacity,
    size_t *out_required_size);
LT_API lt_status lt_session_start(lt_session *session);
LT_API lt_status lt_session_request_pause(lt_session *session);
LT_API lt_status lt_session_cancel(lt_session *session);
LT_API lt_status lt_session_resume(lt_session *session, const char *job_dir);
LT_API lt_status lt_session_evaluate(lt_session *session, const char *job_dir, const char *split);
LT_API lt_status lt_session_activate(lt_session *session, const char *job_dir);
LT_API lt_status lt_session_rollback(lt_session *session, const char *job_dir);
LT_API lt_status lt_session_delete(lt_session *session, const char *job_dir, bool confirm_synthetic);
LT_API lt_status lt_session_poll_event(
    lt_session *session,
    lt_event *out_event,
    bool *out_has_event);
LT_API lt_status lt_session_overflow_count(
    const lt_session *session,
    uint64_t *out_count);
LT_API bool lt_session_is_cancelled(const lt_session *session);

/* Direct model and tokenizer opaque handles. */
LT_API lt_status lt_model_load_from_dir(
    const char *model_dir,
    const lt_model_params *params,
    lt_model **out_model);
LT_API void lt_model_free(lt_model *model);
LT_API lt_status lt_model_get_family(
    const lt_model *model,
    lt_model_family *out_family);
LT_API lt_status lt_model_init_lora(
    lt_model *model,
    const lt_lora_params *params);
LT_API lt_status lt_model_get_trainable_tensor_count(
    const lt_model *model,
    size_t *out_count);

LT_API lt_status lt_tokenizer_load_from_dir(
    const char *model_dir,
    lt_tokenizer **out_tokenizer);
LT_API void lt_tokenizer_free(lt_tokenizer *tokenizer);
LT_API lt_status lt_tokenizer_encode(
    lt_tokenizer *tokenizer,
    lt_string_view text,
    const lt_tokenizer_encode_params *params,
    int32_t *tokens,
    size_t token_capacity,
    size_t *out_token_count);
LT_API lt_status lt_tokenizer_decode(
    lt_tokenizer *tokenizer,
    const int32_t *tokens,
    size_t token_count,
    const lt_tokenizer_decode_params *params,
    char *text,
    size_t text_capacity,
    size_t *out_text_size);

/* Offline end-to-end job operations (single execution, opaque result handle). */
LT_API lt_status lt_job_plan(const lt_job_options *options, lt_job_result **out_result);
LT_API lt_status lt_job_train(const lt_job_options *options, bool resume_existing, lt_job_result **out_result);
LT_API lt_status lt_job_evaluate(const lt_job_options *options, lt_job_result **out_result);
LT_API lt_status lt_job_activate(const lt_job_options *options, lt_job_result **out_result);
LT_API lt_status lt_job_rollback(const lt_job_options *options, lt_job_result **out_result);
LT_API lt_status lt_job_delete(const lt_job_options *options, lt_job_result **out_result);
LT_API lt_status lt_job_benchmark(const lt_job_options *options, lt_job_result **out_result);
LT_API lt_status lt_job_result_status(const lt_job_result *result);
LT_API const char *lt_job_result_json(const lt_job_result *result);
LT_API const char *lt_job_result_error(const lt_job_result *result);
LT_API void lt_job_result_free(lt_job_result *result);

#ifdef __cplusplus
}
#endif

#endif /* LOCALTUNE_H */
