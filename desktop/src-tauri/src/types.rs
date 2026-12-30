// SPDX-License-Identifier: Apache-2.0
//! Strictly typed, path-free request and response contracts for the LocalTune desktop host.
//!
//! Raw filesystem paths stay strictly inside Rust behind opaque [`SelectionHandle`] values.
//! Byte counts that can exceed IEEE-754 safe integer precision (`2^53 - 1`) are serialized
//! losslessly as decimal `*_bytes_str` strings alongside an optional safe numeric summary.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use localtune_edge::json_escape;
use std::fmt;

/// Maximum integer represented exactly by JavaScript `number` (`2^53 - 1`).
pub const MAX_SAFE_JS_INT: u64 = (1u64 << 53) - 1;

/// Convert a `u64` into an optional JS-safe integer (`None` if above `2^53 - 1`).
pub fn to_safe_js_int(value: u64) -> Option<u64> {
    (value <= MAX_SAFE_JS_INT).then_some(value)
}

/// Opaque monotonic identifier for a validated local filesystem selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "tauri-host", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "tauri-host", serde(transparent))]
pub struct SelectionHandle(u64);

impl SelectionHandle {
    /// Wrap a monotonic handle identifier.
    pub const fn new(id: u64) -> Self {
        Self(id)
    }

    /// Return the underlying opaque integer value.
    pub const fn value(self) -> u64 {
        self.0
    }
}

/// Kind of local asset represented by a [`SelectionHandle`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "tauri-host", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "tauri-host", serde(rename_all = "snake_case"))]
pub enum SelectionKind {
    /// Local model directory containing `config.json`, tokenizer, and SafeTensors shards.
    ModelDir,
    /// Strict JSONL v1 dataset file.
    DatasetFile,
    /// Versioned `localtune.plan.v1` JSON config file.
    ConfigFile,
    /// Durable checkpoint journal directory (`CURRENT` + `gen-<N>/`).
    JobDir,
}

impl SelectionKind {
    /// Canonical snake_case identifier.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ModelDir => "model_dir",
            Self::DatasetFile => "dataset_file",
            Self::ConfigFile => "config_file",
            Self::JobDir => "job_dir",
        }
    }
}

/// Operation channel used for monotonic request-ID deduplication and stale-reply rejection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "tauri-host", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "tauri-host", serde(rename_all = "snake_case"))]
pub enum OperationChannel {
    /// Model directory inspection channel.
    InspectModel,
    /// Dataset file inspection channel.
    InspectData,
    /// Admission budget planning channel.
    PlanRun,
}

/// Sanitized desktop error returned across the IPC boundary.
///
/// Never echoes raw absolute filesystem paths, stack traces, or dataset row contents.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "tauri-host", derive(serde::Serialize, serde::Deserialize))]
pub struct DesktopError {
    /// Stable machine-readable error code.
    pub code: String,
    /// Engine-compatible exit status code (`0`, `2`, `3`, `4`, `5`, `6`, `7`, `8`).
    pub exit_code: i32,
    /// Sanitized human-readable error message.
    pub message: String,
    /// Actionable, sanitized recovery guidance.
    pub remedy: String,
}

impl DesktopError {
    /// Construct a new sanitized error.
    pub fn new(
        code: impl Into<String>,
        exit_code: i32,
        message: impl Into<String>,
        remedy: impl Into<String>,
    ) -> Self {
        Self {
            code: code.into(),
            exit_code,
            message: message.into(),
            remedy: remedy.into(),
        }
    }
}

impl fmt::Display for DesktopError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "[{} / {}] {}", self.code, self.exit_code, self.message)
    }
}

impl std::error::Error for DesktopError {}

/// Static and build-time capability disclosure for the desktop frontend.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "tauri-host", derive(serde::Serialize, serde::Deserialize))]
pub struct DesktopCapabilities {
    /// Desktop IPC schema identifier.
    pub schema: String,
    /// Crate version string.
    pub version: String,
    /// Mirrored `localtune-edge` C11 ABI version.
    pub abi_version: u32,
    /// Active pure-Rust execution backend tag.
    pub backend: String,
    /// Model families supported by pre-flight metadata inspection.
    pub inspectable_model_families: Vec<String>,
    /// Model families runnable for training/evaluation on the current backend.
    pub runnable_model_families: Vec<String>,
    /// Objectives supported by streaming JSONL validation and planning.
    pub inspectable_objectives: Vec<String>,
    /// Objectives runnable on the current pure-Rust backend.
    pub runnable_objectives: Vec<String>,
    /// Whether this binary was compiled with the optional `tauri-host` feature.
    pub tauri_host_enabled: bool,
    /// Whether execution is strictly offline with zero network capabilities.
    pub offline_only: bool,
    /// Whether optional C11 `native-ffi` linkage is enabled (always `false` by default).
    pub native_ffi_enabled: bool,
    /// Whether job deletion is restricted to confirmed synthetic journals.
    pub synthetic_delete_only: bool,
}

impl DesktopCapabilities {
    /// Format capabilities as deterministic JSON without external crates.
    pub fn to_json(&self) -> String {
        let fmt_list = |items: &[String]| -> String {
            let quoted: Vec<String> = items
                .iter()
                .map(|s| format!("\"{}\"", json_escape(s)))
                .collect();
            format!("[{}]", quoted.join(","))
        };
        format!(
            "{{\"schema\":\"{}\",\"version\":\"{}\",\"abi_version\":{},\"backend\":\"{}\",\"inspectable_model_families\":{},\"runnable_model_families\":{},\"inspectable_objectives\":{},\"runnable_objectives\":{},\"tauri_host_enabled\":{},\"offline_only\":{},\"native_ffi_enabled\":{},\"synthetic_delete_only\":{}}}",
            json_escape(&self.schema),
            json_escape(&self.version),
            self.abi_version,
            json_escape(&self.backend),
            fmt_list(&self.inspectable_model_families),
            fmt_list(&self.runnable_model_families),
            fmt_list(&self.inspectable_objectives),
            fmt_list(&self.runnable_objectives),
            self.tauri_host_enabled,
            self.offline_only,
            self.native_ffi_enabled,
            self.synthetic_delete_only,
        )
    }
}

/// Sanitized host hardware and OS telemetry summary.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "tauri-host", derive(serde::Serialize, serde::Deserialize))]
pub struct HostSummary {
    /// Operating system tag (`windows`, `macos`, `linux`, etc.).
    pub os: String,
    /// CPU architecture tag (`x86_64`, `aarch64`, etc.).
    pub arch: String,
    /// Logical CPU count reported by the OS.
    pub logical_cpus: usize,
    /// Total physical RAM in bytes as a lossless decimal string.
    pub total_memory_bytes_str: String,
    /// Total physical RAM in bytes when within JS safe integer range.
    pub total_memory_bytes_safe: Option<u64>,
    /// Currently available physical RAM in bytes as a lossless decimal string.
    pub available_memory_bytes_str: String,
    /// Currently available physical RAM in bytes when within JS safe integer range.
    pub available_memory_bytes_safe: Option<u64>,
    /// Free disk bytes on the probed volume as a lossless decimal string.
    pub available_disk_bytes_str: String,
    /// Free disk bytes when within JS safe integer range.
    pub available_disk_bytes_safe: Option<u64>,
    /// Coarse device tier label.
    pub device_class: String,
    /// Conservative recommended maximum sequence length.
    pub recommended_max_seq_len: i32,
}

impl HostSummary {
    /// Format host summary as deterministic JSON without external crates.
    pub fn to_json(&self) -> String {
        let opt_u64 = |v: Option<u64>| match v {
            Some(n) => n.to_string(),
            None => "null".to_string(),
        };
        format!(
            "{{\"os\":\"{}\",\"arch\":\"{}\",\"logical_cpus\":{},\"total_memory_bytes_str\":\"{}\",\"total_memory_bytes_safe\":{},\"available_memory_bytes_str\":\"{}\",\"available_memory_bytes_safe\":{},\"available_disk_bytes_str\":\"{}\",\"available_disk_bytes_safe\":{},\"device_class\":\"{}\",\"recommended_max_seq_len\":{}}}",
            json_escape(&self.os),
            json_escape(&self.arch),
            self.logical_cpus,
            json_escape(&self.total_memory_bytes_str),
            opt_u64(self.total_memory_bytes_safe),
            json_escape(&self.available_memory_bytes_str),
            opt_u64(self.available_memory_bytes_safe),
            json_escape(&self.available_disk_bytes_str),
            opt_u64(self.available_disk_bytes_safe),
            json_escape(&self.device_class),
            self.recommended_max_seq_len,
        )
    }
}

/// Sanitized summary returned after validating and registering a local selection.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "tauri-host", derive(serde::Serialize, serde::Deserialize))]
pub struct SelectionSummary {
    /// Opaque handle to reference this selection in subsequent commands.
    pub handle: SelectionHandle,
    /// Asset kind validated for this handle.
    pub kind: SelectionKind,
    /// Safe display basename (never a full path).
    pub display_name: String,
    /// Whether the target is a directory (`true` for existing dirs or planned job dirs).
    pub is_dir: bool,
    /// Whether the path already exists on disk.
    pub exists: bool,
    /// Regular file byte length as a lossless decimal string (`"0"` for directories).
    pub size_bytes_str: String,
    /// Regular file byte length when within JS safe integer range.
    pub size_bytes_safe: Option<u64>,
}

/// Sanitized pre-flight model inspection result (no weights loaded).
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "tauri-host", derive(serde::Serialize, serde::Deserialize))]
pub struct ModelInspectView {
    /// Monotonic request ID echoed for client-side stale-reply guards.
    pub request_id: u64,
    /// Model directory handle inspected.
    pub handle: SelectionHandle,
    /// Safe display basename of the model directory.
    pub display_name: String,
    /// Raw `model_type` string from `config.json`.
    pub model_type: String,
    /// Normalized architecture family (`gpt2`, `gemma`, `qwen`, `llama`).
    pub family: String,
    /// Whether this model family is runnable on the pure-Rust SFT trainer.
    pub runnable_sft: bool,
    /// Whether embeddings and LM head are tied.
    pub tie_word_embeddings: bool,
    /// Whether `tokenizer.json` is present.
    pub has_tokenizer_json: bool,
    /// Whether both `vocab.json` and `merges.txt` are present.
    pub has_vocab_merges: bool,
    /// Whether `model.safetensors.index.json` is present.
    pub has_sharded_index: bool,
    /// Whether single-file `model.safetensors` is present.
    pub has_single_safetensors: bool,
    /// Hidden width.
    pub hidden_size: i64,
    /// Transformer layer count.
    pub num_hidden_layers: i64,
    /// Query attention head count.
    pub num_attention_heads: i64,
    /// Key/value head count.
    pub num_key_value_heads: i64,
    /// Vocabulary size.
    pub vocab_size: i64,
    /// Maximum context length.
    pub max_position_embeddings: i64,
    /// Validated SafeTensors shard count.
    pub shard_count: usize,
    /// Total tensor count discovered in headers.
    pub tensor_count: usize,
    /// Raw tensor payload byte total as a lossless decimal string.
    pub total_tensor_bytes_str: String,
    /// Raw tensor payload byte total when within JS safe integer range.
    pub total_tensor_bytes_safe: Option<u64>,
    /// Conservative FP32 equivalent bytes as a lossless decimal string.
    pub estimated_fp32_bytes_str: String,
    /// Conservative FP32 equivalent bytes when within JS safe integer range.
    pub estimated_fp32_bytes_safe: Option<u64>,
    /// Distinct dtype tags observed in headers.
    pub dtypes: Vec<String>,
    /// Deterministic SHA-256 model fingerprint.
    pub fingerprint: String,
}

/// Sanitized streaming JSONL v1 dataset validation summary (no row contents echoed).
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "tauri-host", derive(serde::Serialize, serde::Deserialize))]
pub struct DataInspectView {
    /// Monotonic request ID echoed for client-side stale-reply guards.
    pub request_id: u64,
    /// Dataset file handle inspected.
    pub handle: SelectionHandle,
    /// Safe display basename of the dataset file.
    pub display_name: String,
    /// Canonical objective schema validated (`sft_lora`, `dpo_lora`, `kto_lora`).
    pub objective: String,
    /// File size in bytes as a lossless decimal string.
    pub file_bytes_str: String,
    /// File size in bytes when within JS safe integer range.
    pub file_bytes_safe: Option<u64>,
    /// Total physical lines scanned.
    pub total_lines: usize,
    /// Valid non-empty record count.
    pub rows: usize,
    /// Blank lines skipped.
    pub empty_lines: usize,
    /// Distinct record IDs.
    pub unique_ids: usize,
    /// Distinct group labels.
    pub unique_groups: usize,
    /// Largest physical line length in bytes.
    pub max_line_bytes: usize,
}

/// Typed admission planning request sent across the desktop IPC bridge.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "tauri-host", derive(serde::Serialize, serde::Deserialize))]
pub struct PlanRequest {
    /// Handle to the inspected model directory.
    pub model_handle: SelectionHandle,
    /// Optional handle to a `localtune.plan.v1` JSON config file bound to this plan.
    pub config_handle: Option<SelectionHandle>,
    /// Objective label (`sft_lora`, `dpo_lora`, `kto_lora`).
    pub objective: String,
    /// Sequence length in tokens.
    pub sequence_length: i32,
    /// LoRA adapter rank.
    pub lora_rank: i32,
    /// LoRA scaling alpha.
    pub lora_alpha: f32,
    /// Explicit user memory cap in bytes as a lossless decimal string (`"0"` disables cap).
    pub mem_cap_bytes_str: String,
    /// Available OS memory in bytes as a lossless decimal string (`"0"` when unknown).
    pub available_memory_bytes_str: String,
    /// Available disk bytes as a lossless decimal string (`"0"` when unknown).
    pub available_disk_bytes_str: String,
    /// Monotonic client request ID.
    pub request_id: u64,
}

/// Lossless stage-wise memory and disk breakdown emitted by the admission planner.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "tauri-host", derive(serde::Serialize, serde::Deserialize))]
pub struct StageBreakdownView {
    /// Base weight residency bytes (lossless string).
    pub base_weights_bytes_str: String,
    /// Base weight residency bytes when JS-safe.
    pub base_weights_bytes_safe: Option<u64>,
    /// LoRA adapters + grads + Adam state bytes (lossless string).
    pub lora_state_bytes_str: String,
    /// LoRA state bytes when JS-safe.
    pub lora_state_bytes_safe: Option<u64>,
    /// Activation bytes estimate (lossless string).
    pub activation_bytes_str: String,
    /// Activation bytes estimate when JS-safe.
    pub activation_bytes_safe: Option<u64>,
    /// Logits scratch bytes estimate (lossless string).
    pub logits_scratch_bytes_str: String,
    /// Logits scratch bytes estimate when JS-safe.
    pub logits_scratch_bytes_safe: Option<u64>,
    /// Reference branch bytes for preference objectives (lossless string).
    pub reference_bytes_str: String,
    /// Reference branch bytes when JS-safe.
    pub reference_bytes_safe: Option<u64>,
    /// Workspace and thread scratch bytes (lossless string).
    pub workspace_bytes_str: String,
    /// Workspace bytes when JS-safe.
    pub workspace_bytes_safe: Option<u64>,
    /// Cold-load peak bytes estimate (lossless string).
    pub cold_load_peak_bytes_str: String,
    /// Cold-load peak bytes when JS-safe.
    pub cold_load_peak_bytes_safe: Option<u64>,
    /// Steady-state training step peak bytes estimate (lossless string).
    pub train_step_peak_bytes_str: String,
    /// Steady-state training step peak bytes when JS-safe.
    pub train_step_peak_bytes_safe: Option<u64>,
    /// Estimated checkpoint disk requirement bytes (lossless string).
    pub checkpoint_disk_bytes_str: String,
    /// Checkpoint disk requirement bytes when JS-safe.
    pub checkpoint_disk_bytes_safe: Option<u64>,
    /// OS headroom reserve bytes (lossless string).
    pub os_reserve_bytes_str: String,
    /// OS headroom reserve bytes when JS-safe.
    pub os_reserve_bytes_safe: Option<u64>,
    /// Effective admitted ceiling bytes (lossless string).
    pub effective_limit_bytes_str: String,
    /// Effective admitted ceiling bytes when JS-safe.
    pub effective_limit_bytes_safe: Option<u64>,
    /// Overall predicted peak bytes (lossless string).
    pub predicted_peak_bytes_str: String,
    /// Overall predicted peak bytes when JS-safe.
    pub predicted_peak_bytes_safe: Option<u64>,
}

/// Admission planner outcome bound to an explicit `plan_id`.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "tauri-host", derive(serde::Serialize, serde::Deserialize))]
pub struct PlanView {
    /// Monotonic request ID echoed for stale-reply guards.
    pub request_id: u64,
    /// SHA-256 digest binding every planning input; invalidated when inputs change.
    pub plan_id: String,
    /// Exit code (`0` when admitted, `4` when budget refused).
    pub exit_code: i32,
    /// Whether the budget planner admitted this configuration.
    pub admitted: bool,
    /// Whether the current pure-Rust backend can execute this model/objective pair.
    pub runnable: bool,
    /// Limiting resource label (`none`, `memory_cap`, `os_headroom`, `disk_space`, etc.).
    pub limiting_resource: String,
    /// Sanitized reason string from the engine.
    pub reason: String,
    /// Suggested mitigation when refused.
    pub alternative: String,
    /// Canonical objective string (`sft_lora`, `dpo_lora`, `kto_lora`).
    pub objective: String,
    /// Normalized model family.
    pub model_family: String,
    /// Model SHA-256 fingerprint bound to this plan.
    pub model_fingerprint: String,
    /// Stage-wise byte breakdown.
    pub stages: StageBreakdownView,
    /// Available memory passed to the planner (lossless string).
    pub available_memory_bytes_str: String,
    /// Available memory when JS-safe.
    pub available_memory_bytes_safe: Option<u64>,
    /// Available disk space passed to the planner (lossless string).
    pub available_disk_bytes_str: String,
    /// Available disk space when JS-safe.
    pub available_disk_bytes_safe: Option<u64>,
}

/// Bounded progress snapshot retained for reconnection and UI observation.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "tauri-host", derive(serde::Serialize, serde::Deserialize))]
pub struct JobSnapshot {
    /// Monotonic job identifier (`0` before any job runs).
    pub job_id: u64,
    /// Monotonic snapshot sequence number for out-of-order rejection.
    pub sequence: u64,
    /// High-level state (`idle`, `running`, `paused`, `completed`, `verified`, `evaluated`, `activated`, `rolled_back`, `deleted`, `failed`).
    pub state: String,
    /// Current committed generation ID (`0` if none).
    pub generation: u64,
    /// Previous active generation ID available for rollback (`0` if none).
    pub previous_active_generation: u64,
    /// Total completed optimizer steps.
    pub global_step: u64,
    /// Optional target optimizer update count.
    pub total_steps: Option<u64>,
    /// Latest finite training loss sample, if recorded.
    pub last_loss: Option<f64>,
    /// Latest finite evaluation loss sample, if recorded.
    pub eval_loss: Option<f64>,
    /// Durable manifest lifecycle string.
    pub lifecycle: String,
    /// Verified SHA-256 digest of the generation's `state.bin`.
    pub state_sha256: String,
    /// SHA-256 digest of frozen base model weights.
    pub frozen_base_digest: String,
    /// Model SHA-256 fingerprint.
    pub model_fingerprint: String,
    /// Execution backend tag (`rust-cpu`).
    pub backend: String,
    /// Optional sanitized warning message.
    pub warning: Option<String>,
    /// Bounded history of recent finite loss samples (at most 64 entries).
    pub recent_losses: Vec<f64>,
}

/// Authoritative result returned after a job execution, verification, or lifecycle action.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "tauri-host", derive(serde::Serialize, serde::Deserialize))]
pub struct RunActionResult {
    /// Action label (`start`, `resume`, `verify`, `evaluate`, `activate`, `rollback`, `delete`).
    pub action: String,
    /// Exit status code (`0` on success).
    pub exit_code: i32,
    /// Objective label recorded in the generation.
    pub objective: String,
    /// Durable generation lifecycle label.
    pub lifecycle: String,
    /// Current generation ID after the action.
    pub generation: u64,
    /// Previous active generation ID after the action.
    pub previous_active_generation: u64,
    /// Total completed optimizer steps.
    pub global_step: u64,
    /// Final finite training loss, when applicable.
    pub final_loss: Option<f64>,
    /// Mean read-only evaluation loss, when returned by evaluation.
    pub eval_loss: Option<f64>,
    /// Pre-load structural model fingerprint.
    pub model_fingerprint: String,
    /// SHA-256 digest over frozen base weights.
    pub frozen_base_digest: String,
    /// Verified `state.bin` SHA-256 digest.
    pub state_sha256: String,
    /// Verified `state.bin` size in bytes as a lossless decimal string.
    pub state_bytes_str: String,
    /// Verified `state.bin` size in bytes when JS-safe.
    pub state_bytes_safe: Option<u64>,
    /// Orphan `*.staging` directories observed in the journal.
    pub orphan_staging_dirs: usize,
    /// Execution backend tag (`rust-cpu`).
    pub backend: String,
    /// Updated bounded job snapshot.
    pub snapshot: JobSnapshot,
}

/// Step latency percentiles in milliseconds.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "tauri-host", derive(serde::Serialize, serde::Deserialize))]
pub struct StepStatsView {
    /// Minimum latency (ms).
    pub min: f64,
    /// Median latency (ms).
    pub p50: f64,
    /// 95th percentile latency (ms).
    pub p95: f64,
    /// Maximum latency (ms).
    pub max: f64,
    /// Mean latency (ms).
    pub mean: f64,
}

/// Sanitized offline benchmark summary matching `localtune.bench.v1`.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "tauri-host", derive(serde::Serialize, serde::Deserialize))]
pub struct BenchView {
    /// Benchmark schema identifier (`localtune.bench.v1`).
    pub schema: String,
    /// Backend tag (`rust-cpu`).
    pub backend: String,
    /// Explicit synthetic host disclaimer.
    pub synthetic_disclaimer: String,
    /// Sanitized model directory basename (never a full path).
    pub model_label: String,
    /// Normalized model family.
    pub family: String,
    /// Sequence length measured.
    pub seq_len: usize,
    /// LoRA rank measured.
    pub lora_rank: usize,
    /// LoRA alpha measured.
    pub lora_alpha: f32,
    /// Warmup iteration count.
    pub warmup_iters: usize,
    /// Measured iteration count.
    pub measure_iters: usize,
    /// Cold metadata inspection duration (ms).
    pub cold_inspect_ms: f64,
    /// Cold weight load duration (ms).
    pub cold_load_ms: f64,
    /// Trainable LoRA tensor count.
    pub trainable_tensors: usize,
    /// Trainable LoRA scalar parameter count.
    pub trainable_params: usize,
    /// Final training loss.
    pub final_loss: f64,
    /// Step latency percentile stats (ms).
    pub step_ms: StepStatsView,
    /// Tokens per second derived from mean step latency.
    pub tokens_per_sec: f64,
    /// Whether the journal write/verify/erase roundtrip was executed.
    pub journal_checked: bool,
    /// Whether the journal roundtrip succeeded.
    pub journal_ok: bool,
    /// Serialized benchmark `state.bin` byte count as a lossless decimal string.
    pub journal_state_bytes_str: String,
    /// Serialized benchmark `state.bin` byte count when JS-safe.
    pub journal_state_bytes_safe: Option<u64>,
    /// Canonical `localtune.bench.v1` JSON string.
    pub raw_json: String,
}
