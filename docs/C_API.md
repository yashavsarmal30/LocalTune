
<!-- LocalTune modification (2026-12-30): Rebranded and updated for LocalTune's pure C11 lt_* and lt_job_* ABI. -->

# Pure C11 ABI Reference (`localtune.h`)

Include `<localtune/localtune.h>`. Zero C++ syntax or private headers are
required.

## Status & CLI exit-code mapping

| `lt_status` | Exit Code | Meaning |
| --- | --- | --- |
| `LT_STATUS_OK` | `0` | Success |
| `LT_STATUS_INVALID_ARGUMENT` | `2` | Bad flag, NULL pointer, malformed `struct_size`, missing directory |
| `LT_STATUS_INVALID_STATE` | `2` | Invalid session transition |
| `LT_STATUS_DATA_ERROR` | `2` | Corrupt JSON/JSONL, bad safetensors header, checksum mismatch |
| `LT_STATUS_BUFFER_TOO_SMALL` | `2` | Two-call sizing query returned required length |
| `LT_STATUS_UNSUPPORTED` | `3` | Unsupported architecture or build feature |
| `LT_STATUS_BUDGET_REFUSED` | `4` | Refused pre-load due to memory/disk budget or missing telemetry |
| `LT_STATUS_IO_ERROR` | `5` | Unreadable file or atomic write failure |
| `LT_STATUS_INTERNAL_ERROR` | `5` | Unexpected internal failure |
| `LT_STATUS_NUMERIC_ERROR` | `6` | Non-finite loss/gradient detected |
| `LT_STATUS_CANCELLED` | `7` | Cooperative cancellation requested |
| `LT_STATUS_VERSION_MISMATCH` | `8` | Incompatible `abi_version` or manifest/plan schema |

## Model families (`lt_model_family`)

- `LT_MODEL_FAMILY_UNKNOWN = 0`
- `LT_MODEL_FAMILY_GPT2 = 1`
- `LT_MODEL_FAMILY_GEMMA = 2`
- `LT_MODEL_FAMILY_QWEN = 3`
- `LT_MODEL_FAMILY_LLAMA = 4`

## Function groups

- **Version, capabilities & errors:** `lt_abi_version`, `lt_version_string`, `lt_status_string`, `lt_session_state_string`, `lt_exit_code_for_status`, `lt_last_error`, `lt_get_last_error`, `lt_get_capabilities`.
- **Session lifecycle:** `lt_session_create`, `lt_session_destroy`, `lt_session_get_state`, `lt_session_inspect_model`, `lt_session_inspect_json`, `lt_session_plan`, `lt_session_plan_json`, `lt_session_request_pause`, `lt_session_cancel`, `lt_session_poll_event`, `lt_session_overflow_count`, `lt_session_is_cancelled`.
- **Single-execution job handles (`lt_job_*`):** `lt_job_default_options`, `lt_job_plan`, `lt_job_train` (`resume_existing`), `lt_job_evaluate`, `lt_job_activate`, `lt_job_rollback`, `lt_job_delete`, `lt_job_benchmark`, `lt_job_result_status`, `lt_job_result_json`, `lt_job_result_error`, `lt_job_result_free`.
  - Returning an opaque `lt_job_result*` avoids double-executing jobs during buffer sizing and preserves full JSON payloads even on `LT_STATUS_BUDGET_REFUSED` (exit `4`).
- **Direct model & tokenizer handles:** `lt_model_load_from_dir`, `lt_model_free`, `lt_model_get_family`, `lt_model_init_lora`, `lt_model_get_trainable_tensor_count`, `lt_tokenizer_load_from_dir`, `lt_tokenizer_free`, `lt_tokenizer_encode`, `lt_tokenizer_decode`.

## Symbol verification

Release installs are verified via:

```sh
nm --defined-only -g out/install/lib/liblocaltune_core.a
```

Expect `53+` `lt_*` symbols and `0` legacy non-`lt_*` C ABI symbols.
