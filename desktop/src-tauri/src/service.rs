// SPDX-License-Identifier: Apache-2.0
//! Thread-safe, hardened desktop application service wrapping `localtune-edge`.
//!
//! Security and lifecycle invariants:
//! - `#![forbid(unsafe_code)]`; raw filesystem paths stay inside Rust behind opaque handles.
//! - Rejects symlinks and Windows reparse points on registration and before every use.
//! - Rejects output/input overlap (`job_dir` inside/containing/equal to model, dataset, or config).
//! - Deduplicates requests per channel with monotonic request IDs and discards stale replies.
//! - Binds every `start_sft_job` / `resume_sft_job` call to a verified, current `plan_id`.
//! - Enforces a single-writer RAII guard so concurrent mutating jobs cannot race.
//! - Redacts filesystem paths and dataset content from all returned errors and snapshots.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use std::collections::BTreeMap;
use std::fs;
use std::io::ErrorKind;
use std::path::{Component, Path, PathBuf, Prefix};
use std::sync::{Arc, Mutex};

use localtune_edge::bench::{
    format_bench_json, run_gpt2_bench, run_memory_matrix_json, BenchConfig,
};
use localtune_edge::budget::{evaluate_budget, BudgetRequest, StageBreakdown};
use localtune_edge::exit_code;
use localtune_edge::inspector::inspect_model_dir;
use localtune_edge::journal::verify_journal_dir;
use localtune_edge::json_lite::{parse_json_strict, JsonValue};
use localtune_edge::jsonl::{validate_jsonl_file, DataObjective};
use localtune_edge::platform::probe_host;
use localtune_edge::runner::{
    activate_job_generation, delete_job, evaluate_sft_job, rollback_job, run_sft_job_with_control,
    RunConfig, RunControl,
};
use localtune_edge::sha256::sha256_hex;
use localtune_edge::{ABI_VERSION, VERSION};

use crate::types::{
    to_safe_js_int, BenchView, DataInspectView, DesktopCapabilities, DesktopError, HostSummary,
    JobSnapshot, ModelInspectView, OperationChannel, PlanRequest, PlanView, RunActionResult,
    SelectionHandle, SelectionKind, SelectionSummary, StageBreakdownView, StepStatsView,
};

const DESKTOP_SCHEMA: &str = "localtune.desktop.v1";
const PLAN_SCHEMA: &str = "localtune.plan.v1";
const BACKEND_RUST_CPU: &str = "rust-cpu";
const MAX_CONFIG_BYTES: u64 = 1024 * 1024;
const MAX_RECENT_LOSSES: usize = 64;
const MAX_ERROR_MESSAGE_CHARS: usize = 240;
const MAX_DISPLAY_NAME_CHARS: usize = 120;

#[derive(Debug, Clone)]
struct SelectionEntry {
    kind: SelectionKind,
    original_path: PathBuf,
    canonical_path: PathBuf,
    display_name: String,
    is_dir: bool,
}

#[derive(Debug, Clone)]
struct BoundPlan {
    plan_id: String,
    admitted: bool,
    runnable: bool,
    model_handle: SelectionHandle,
    config_handle: Option<SelectionHandle>,
    model_fingerprint: String,
    config_sha256: Option<String>,
}

#[derive(Debug)]
struct ServiceState {
    next_handle: u64,
    next_job_id: u64,
    selections: BTreeMap<SelectionHandle, SelectionEntry>,
    latest_request_ids: BTreeMap<OperationChannel, u64>,
    latest_plan: Option<BoundPlan>,
    active_writer: Option<u64>,
    active_control: Option<Arc<RunControl>>,
    snapshot: JobSnapshot,
}

impl ServiceState {
    fn new() -> Self {
        Self {
            next_handle: 1,
            next_job_id: 1,
            selections: BTreeMap::new(),
            latest_request_ids: BTreeMap::new(),
            latest_plan: None,
            active_writer: None,
            active_control: None,
            snapshot: JobSnapshot {
                job_id: 0,
                sequence: 0,
                state: "idle".to_string(),
                generation: 0,
                previous_active_generation: 0,
                global_step: 0,
                total_steps: None,
                last_loss: None,
                eval_loss: None,
                lifecycle: "none".to_string(),
                state_sha256: String::new(),
                frozen_base_digest: String::new(),
                model_fingerprint: String::new(),
                backend: BACKEND_RUST_CPU.to_string(),
                warning: None,
                recent_losses: Vec::new(),
            },
        }
    }

    fn known_paths(&self) -> Vec<PathBuf> {
        let mut paths = Vec::with_capacity(self.selections.len() * 2);
        for entry in self.selections.values() {
            paths.push(entry.original_path.clone());
            paths.push(entry.canonical_path.clone());
        }
        paths
    }
}

struct WriterGuard<'a> {
    state: &'a Mutex<ServiceState>,
    job_id: u64,
    finished: bool,
}

impl<'a> WriterGuard<'a> {
    fn finish(mut self) {
        self.finished = true;
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if guard.active_writer == Some(self.job_id) {
            guard.active_writer = None;
            guard.active_control = None;
        }
    }

    fn finish_with_error(mut self, message: &str) {
        self.finished = true;
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if guard.active_writer == Some(self.job_id) {
            guard.active_writer = None;
            guard.active_control = None;
        }
        guard.snapshot.job_id = self.job_id;
        guard.snapshot.sequence = guard.snapshot.sequence.saturating_add(1);
        guard.snapshot.state = "failed".to_string();
        guard.snapshot.warning = Some(bound_clean_text(message, MAX_ERROR_MESSAGE_CHARS));
    }
}

impl Drop for WriterGuard<'_> {
    fn drop(&mut self) {
        if self.finished {
            return;
        }
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if guard.active_writer == Some(self.job_id) {
            guard.active_writer = None;
            guard.active_control = None;
        }
        guard.snapshot.job_id = self.job_id;
        guard.snapshot.sequence = guard.snapshot.sequence.saturating_add(1);
        guard.snapshot.state = "failed".to_string();
        guard.snapshot.warning =
            Some("background writer terminated before finalizing state".to_string());
    }
}

/// Thread-safe application service wrapping `localtune-edge` for the desktop host.
pub struct DesktopService {
    state: Mutex<ServiceState>,
}

impl Default for DesktopService {
    fn default() -> Self {
        Self::new()
    }
}

impl DesktopService {
    /// Construct a fresh desktop service with empty selection handles and idle snapshot.
    pub fn new() -> Self {
        Self {
            state: Mutex::new(ServiceState::new()),
        }
    }

    /// Return honest static and build-time capability metadata.
    pub fn capabilities(&self) -> DesktopCapabilities {
        DesktopCapabilities {
            schema: DESKTOP_SCHEMA.to_string(),
            version: VERSION.to_string(),
            abi_version: ABI_VERSION,
            backend: BACKEND_RUST_CPU.to_string(),
            inspectable_model_families: vec![
                "gpt2".to_string(),
                "gemma".to_string(),
                "qwen".to_string(),
                "llama".to_string(),
            ],
            runnable_model_families: vec!["gpt2".to_string()],
            inspectable_objectives: vec![
                "sft_lora".to_string(),
                "dpo_lora".to_string(),
                "kto_lora".to_string(),
            ],
            runnable_objectives: vec!["sft_lora".to_string()],
            tauri_host_enabled: cfg!(feature = "tauri-host"),
            offline_only: true,
            native_ffi_enabled: false,
            synthetic_delete_only: true,
        }
    }

    /// Probe host CPU, memory, and free disk space without performing network access.
    pub fn probe_host_summary(&self) -> HostSummary {
        let profile = probe_host(Path::new("."));
        HostSummary {
            os: profile.os.to_string(),
            arch: profile.arch.to_string(),
            logical_cpus: profile.logical_cpus,
            total_memory_bytes_str: profile.total_memory_bytes.to_string(),
            total_memory_bytes_safe: to_safe_js_int(profile.total_memory_bytes),
            available_memory_bytes_str: profile.available_memory_bytes.to_string(),
            available_memory_bytes_safe: to_safe_js_int(profile.available_memory_bytes),
            available_disk_bytes_str: profile.available_disk_bytes.to_string(),
            available_disk_bytes_safe: to_safe_js_int(profile.available_disk_bytes),
            device_class: profile.device_class.to_string(),
            recommended_max_seq_len: profile.recommended_max_seq_len,
        }
    }

    /// Validate, canonicalize, and register a local path behind an opaque [`SelectionHandle`].
    ///
    /// Rejects symlinks, Windows reparse points, parent-directory traversal in planned job paths,
    /// wrong file/directory kinds, and missing paths for inputs.
    pub fn register_selection(
        &self,
        kind: SelectionKind,
        path: &Path,
    ) -> Result<SelectionSummary, DesktopError> {
        let (canonical_path, is_dir, exists, size_bytes) = validate_and_canonicalize(kind, path)?;
        let display_name = sanitize_display_name(path);

        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let handle = SelectionHandle::new(guard.next_handle);
        guard.next_handle = guard.next_handle.checked_add(1).ok_or_else(|| {
            DesktopError::new(
                "handle_exhausted",
                exit_code::IO_OR_INTERNAL,
                "selection handle counter exhausted",
                "restart the desktop application",
            )
        })?;

        if matches!(kind, SelectionKind::ModelDir | SelectionKind::ConfigFile) {
            guard.latest_plan = None;
        }

        guard.selections.insert(
            handle,
            SelectionEntry {
                kind,
                original_path: path.to_path_buf(),
                canonical_path,
                display_name: display_name.clone(),
                is_dir,
            },
        );

        Ok(SelectionSummary {
            handle,
            kind,
            display_name,
            is_dir,
            exists,
            size_bytes_str: size_bytes.to_string(),
            size_bytes_safe: to_safe_js_int(size_bytes),
        })
    }

    /// Return `true` when `request_id` is zero or superseded by a newer request on `channel`.
    pub fn is_stale_reply(&self, channel: OperationChannel, request_id: u64) -> bool {
        if request_id == 0 {
            return true;
        }
        let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .latest_request_ids
            .get(&channel)
            .is_some_and(|&latest| latest > request_id)
    }

    /// Inspect a registered model directory without allocating tensor weight buffers.
    pub fn inspect_model_handle(
        &self,
        handle: SelectionHandle,
        request_id: u64,
    ) -> Result<ModelInspectView, DesktopError> {
        self.begin_request(OperationChannel::InspectModel, request_id)?;
        let (entry, known_paths) = self.revalidate_handle(handle, SelectionKind::ModelDir, true)?;
        let info = inspect_model_dir(&entry.canonical_path).map_err(|e| {
            DesktopError::new(
                e.code,
                e.exit_code,
                redact_message(&e.message, &known_paths),
                model_inspect_remedy(e.exit_code),
            )
        })?;
        self.ensure_request_current(OperationChannel::InspectModel, request_id)?;

        Ok(ModelInspectView {
            request_id,
            handle,
            display_name: entry.display_name,
            model_type: info.model_type,
            family: info.family.to_string(),
            runnable_sft: info.family == "gpt2",
            tie_word_embeddings: info.tie_word_embeddings,
            has_tokenizer_json: info.has_tokenizer_json,
            has_vocab_merges: info.has_vocab_merges,
            has_sharded_index: info.has_sharded_index,
            has_single_safetensors: info.has_single_safetensors,
            hidden_size: info.hidden_size,
            num_hidden_layers: info.num_hidden_layers,
            num_attention_heads: info.num_attention_heads,
            num_key_value_heads: info.num_key_value_heads,
            vocab_size: info.vocab_size,
            max_position_embeddings: info.max_position_embeddings,
            shard_count: info.shard_count,
            tensor_count: info.tensor_count,
            total_tensor_bytes_str: info.total_tensor_bytes.to_string(),
            total_tensor_bytes_safe: to_safe_js_int(info.total_tensor_bytes),
            estimated_fp32_bytes_str: info.estimated_fp32_bytes.to_string(),
            estimated_fp32_bytes_safe: to_safe_js_int(info.estimated_fp32_bytes),
            dtypes: info.dtypes,
            fingerprint: info.fingerprint,
        })
    }

    /// Stream-validate a registered JSONL v1 dataset without echoing row text or raw paths.
    pub fn inspect_data_handle(
        &self,
        handle: SelectionHandle,
        objective: &str,
        request_id: u64,
    ) -> Result<DataInspectView, DesktopError> {
        self.begin_request(OperationChannel::InspectData, request_id)?;
        let obj = parse_objective(objective)?;
        let (entry, _) = self.revalidate_handle(handle, SelectionKind::DatasetFile, true)?;
        let summary = validate_jsonl_file(&entry.canonical_path, obj).map_err(|e| {
            DesktopError::new(
                "dataset_invalid",
                exit_code::DATA_OR_ARG,
                e.format_message(),
                "fix the flagged dataset row to match the strict JSONL v1 schema",
            )
        })?;
        self.ensure_request_current(OperationChannel::InspectData, request_id)?;

        Ok(DataInspectView {
            request_id,
            handle,
            display_name: entry.display_name,
            objective: summary.objective.as_str().to_string(),
            file_bytes_str: summary.file_bytes.to_string(),
            file_bytes_safe: to_safe_js_int(summary.file_bytes),
            total_lines: summary.total_lines,
            rows: summary.rows,
            empty_lines: summary.empty_lines,
            unique_ids: summary.unique_ids,
            unique_groups: summary.unique_groups,
            max_line_bytes: summary.max_line_bytes,
        })
    }

    /// Evaluate a stage-wise memory and disk admission plan and bind a fresh `plan_id`.
    #[allow(clippy::too_many_arguments)]
    pub fn plan_run(
        &self,
        model_h: SelectionHandle,
        config_h: Option<SelectionHandle>,
        objective: &str,
        seq_len: i32,
        rank: i32,
        alpha: f32,
        mem_cap_bytes: u64,
        avail_mem_bytes: u64,
        avail_disk_bytes: u64,
        req_id: u64,
    ) -> Result<PlanView, DesktopError> {
        self.begin_request(OperationChannel::PlanRun, req_id)?;
        let obj = parse_objective(objective)?;
        if !alpha.is_finite() || alpha <= 0.0 {
            return Err(DesktopError::new(
                "invalid_argument",
                exit_code::DATA_OR_ARG,
                "lora_alpha must be finite and greater than zero",
                "provide a positive finite LoRA alpha value",
            ));
        }

        let (model_entry, model_paths) =
            self.revalidate_handle(model_h, SelectionKind::ModelDir, true)?;
        let info = inspect_model_dir(&model_entry.canonical_path).map_err(|e| {
            DesktopError::new(
                e.code,
                e.exit_code,
                redact_message(&e.message, &model_paths),
                model_inspect_remedy(e.exit_code),
            )
        })?;

        let (config_sha256, batch_size, grad_accum) = if let Some(cfg_h) = config_h {
            let (cfg_entry, cfg_paths) =
                self.revalidate_handle(cfg_h, SelectionKind::ConfigFile, true)?;
            let parsed = read_and_hash_plan_config(&cfg_entry.canonical_path, &cfg_paths)?;
            (Some(parsed.sha256), parsed.batch_size, parsed.grad_accum)
        } else {
            (None, 1, 1)
        };

        let budget_req = BudgetRequest {
            objective: obj,
            lora_rank: rank,
            sequence_length: seq_len,
            batch_size,
            grad_accumulation_steps: grad_accum,
            max_threads: 1,
            streamed_attention: true,
            streamed_head_loss: true,
            cached_reference_logps: true,
            user_cap_bytes: mem_cap_bytes,
            available_memory_bytes: avail_mem_bytes,
            available_disk_bytes: avail_disk_bytes,
        };
        let decision = evaluate_budget(&info, &budget_req);
        let runnable = decision.admitted && info.family == "gpt2" && obj == DataObjective::Sft;

        let plan_seed = format!(
            "{}|{}|{}|{}|{}|{}|{}|{:08x}|{}|{}|{}|{}|{}|{}|{}",
            model_h.value(),
            info.fingerprint,
            config_h.map_or(0, SelectionHandle::value),
            config_sha256.as_deref().unwrap_or(""),
            obj.as_str(),
            seq_len,
            rank,
            alpha.to_bits(),
            batch_size,
            grad_accum,
            mem_cap_bytes,
            avail_mem_bytes,
            avail_disk_bytes,
            decision.admitted,
            decision.limiting_resource
        );
        let plan_id = sha256_hex(plan_seed.as_bytes());

        {
            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if guard
                .latest_request_ids
                .get(&OperationChannel::PlanRun)
                .is_some_and(|&latest| latest > req_id)
            {
                return Err(stale_request_error());
            }
            guard.latest_plan = Some(BoundPlan {
                plan_id: plan_id.clone(),
                admitted: decision.admitted,
                runnable,
                model_handle: model_h,
                config_handle: config_h,
                model_fingerprint: info.fingerprint.clone(),
                config_sha256,
            });
        }

        let plan_exit = if decision.admitted {
            exit_code::OK
        } else {
            exit_code::BUDGET_REFUSED
        };

        Ok(PlanView {
            request_id: req_id,
            plan_id,
            exit_code: plan_exit,
            admitted: decision.admitted,
            runnable,
            limiting_resource: decision.limiting_resource.to_string(),
            reason: redact_message(&decision.reason, &model_paths),
            alternative: bound_clean_text(&decision.alternative, MAX_ERROR_MESSAGE_CHARS),
            objective: obj.as_str().to_string(),
            model_family: info.family.to_string(),
            model_fingerprint: info.fingerprint,
            stages: stage_breakdown_to_view(&decision.stages),
            available_memory_bytes_str: avail_mem_bytes.to_string(),
            available_memory_bytes_safe: to_safe_js_int(avail_mem_bytes),
            available_disk_bytes_str: avail_disk_bytes.to_string(),
            available_disk_bytes_safe: to_safe_js_int(avail_disk_bytes),
        })
    }

    /// Evaluate an admission plan from a lossless IPC [`PlanRequest`].
    pub fn plan_run_request(&self, req: &PlanRequest) -> Result<PlanView, DesktopError> {
        let mem_cap = parse_u64_decimal(&req.mem_cap_bytes_str, "mem_cap_bytes_str")?;
        let avail_mem = parse_u64_decimal(
            &req.available_memory_bytes_str,
            "available_memory_bytes_str",
        )?;
        let avail_disk =
            parse_u64_decimal(&req.available_disk_bytes_str, "available_disk_bytes_str")?;
        self.plan_run(
            req.model_handle,
            req.config_handle,
            &req.objective,
            req.sequence_length,
            req.lora_rank,
            req.lora_alpha,
            mem_cap,
            avail_mem,
            avail_disk,
            req.request_id,
        )
    }

    /// Start a new pure-Rust GPT-2 SFT LoRA job bound to an admitted, current `expected_plan_id`.
    #[allow(clippy::too_many_arguments)]
    pub fn start_sft_job(
        &self,
        model_h: SelectionHandle,
        data_h: SelectionHandle,
        config_h: SelectionHandle,
        job_h: SelectionHandle,
        expected_plan_id: &str,
        max_updates: u64,
        pause_after_update: u64,
        avail_mem_bytes: u64,
        avail_disk_bytes: u64,
    ) -> Result<RunActionResult, DesktopError> {
        self.execute_sft_job(
            "start",
            false,
            model_h,
            data_h,
            config_h,
            job_h,
            expected_plan_id,
            max_updates,
            pause_after_update,
            avail_mem_bytes,
            avail_disk_bytes,
        )
    }

    /// Resume a paused or existing pure-Rust GPT-2 SFT LoRA job bound to a current `expected_plan_id`.
    #[allow(clippy::too_many_arguments)]
    pub fn resume_sft_job(
        &self,
        model_h: SelectionHandle,
        data_h: SelectionHandle,
        config_h: SelectionHandle,
        job_h: SelectionHandle,
        expected_plan_id: &str,
        max_updates: u64,
        pause_after_update: u64,
        avail_mem_bytes: u64,
        avail_disk_bytes: u64,
    ) -> Result<RunActionResult, DesktopError> {
        self.execute_sft_job(
            "resume",
            true,
            model_h,
            data_h,
            config_h,
            job_h,
            expected_plan_id,
            max_updates,
            pause_after_update,
            avail_mem_bytes,
            avail_disk_bytes,
        )
    }

    /// Request cooperative pause at the next optimizer step boundary for the active job.
    pub fn request_pause(&self) -> Result<JobSnapshot, DesktopError> {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let Some(control) = guard.active_control.as_ref().map(Arc::clone) else {
            return Err(DesktopError::new(
                "no_active_job",
                exit_code::DATA_OR_ARG,
                "no active training job is running to pause",
                "start or resume a run before requesting pause",
            ));
        };
        control.request_pause();
        guard.snapshot.sequence = guard.snapshot.sequence.saturating_add(1);
        guard.snapshot.state = "pausing".to_string();
        Ok(guard.snapshot.clone())
    }

    /// Request cooperative cancellation at the next optimizer step boundary for the active job.
    pub fn request_cancel(&self) -> Result<JobSnapshot, DesktopError> {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let Some(control) = guard.active_control.as_ref().map(Arc::clone) else {
            return Err(DesktopError::new(
                "no_active_job",
                exit_code::DATA_OR_ARG,
                "no active training job is running to cancel",
                "start or resume a run before requesting cancel",
            ));
        };
        control.request_cancel();
        guard.snapshot.sequence = guard.snapshot.sequence.saturating_add(1);
        guard.snapshot.state = "cancelling".to_string();
        Ok(guard.snapshot.clone())
    }

    /// Verify integrity of a registered checkpoint journal directory without mutating it.
    pub fn verify_job_handle(
        &self,
        job_h: SelectionHandle,
    ) -> Result<RunActionResult, DesktopError> {
        self.ensure_no_active_writer()?;
        let (job_entry, known_paths) =
            self.revalidate_handle(job_h, SelectionKind::JobDir, true)?;
        let report = verify_journal_dir(&job_entry.canonical_path).map_err(|(ec, msg)| {
            DesktopError::new(
                code_for_exit(ec),
                ec,
                redact_message(&msg, &known_paths),
                "ensure the selected directory holds a valid LocalTune journal",
            )
        })?;
        let snapshot = self.update_snapshot_from_report("verified", &report, None, None, None);
        Ok(RunActionResult {
            action: "verify".to_string(),
            exit_code: exit_code::OK,
            objective: report.objective,
            lifecycle: report.lifecycle,
            generation: report.current_generation,
            previous_active_generation: report.previous_active_generation,
            global_step: report.global_step,
            final_loss: None,
            eval_loss: None,
            model_fingerprint: snapshot.model_fingerprint.clone(),
            frozen_base_digest: snapshot.frozen_base_digest.clone(),
            state_sha256: report.state_sha256,
            state_bytes_str: report.state_bytes.to_string(),
            state_bytes_safe: to_safe_js_int(report.state_bytes),
            orphan_staging_dirs: report.orphan_staging_dirs,
            backend: BACKEND_RUST_CPU.to_string(),
            snapshot,
        })
    }

    /// Evaluate the current checkpoint generation against a compatible dataset without mutating state.
    pub fn evaluate_job_handle(
        &self,
        model_h: SelectionHandle,
        data_h: SelectionHandle,
        job_h: SelectionHandle,
    ) -> Result<RunActionResult, DesktopError> {
        self.ensure_no_active_writer()?;
        let (model_entry, mut known_paths) =
            self.revalidate_handle(model_h, SelectionKind::ModelDir, true)?;
        let (data_entry, data_paths) =
            self.revalidate_handle(data_h, SelectionKind::DatasetFile, true)?;
        let (job_entry, job_paths) = self.revalidate_handle(job_h, SelectionKind::JobDir, true)?;
        known_paths.extend(data_paths);
        known_paths.extend(job_paths);

        check_job_overlap(
            &job_entry.canonical_path,
            &model_entry.canonical_path,
            &data_entry.canonical_path,
            None,
        )?;

        let summary = evaluate_sft_job(
            &model_entry.canonical_path,
            &data_entry.canonical_path,
            &job_entry.canonical_path,
        )
        .map_err(|(ec, msg)| {
            DesktopError::new(
                code_for_exit(ec),
                ec,
                redact_message(&msg, &known_paths),
                "verify model, dataset, and checkpoint compatibility before evaluating",
            )
        })?;
        let report = verify_journal_dir(&job_entry.canonical_path).map_err(|(ec, msg)| {
            DesktopError::new(
                code_for_exit(ec),
                ec,
                redact_message(&msg, &known_paths),
                "verify the journal directory after evaluation",
            )
        })?;
        let eval_loss = summary.eval_loss.map(f64::from).filter(|v| v.is_finite());
        let final_loss = Some(f64::from(summary.final_loss)).filter(|v| v.is_finite());
        let snapshot = self.update_snapshot_from_report(
            "evaluated",
            &report,
            final_loss,
            eval_loss,
            Some((&summary.frozen_base_digest, &summary.model_fingerprint)),
        );

        Ok(RunActionResult {
            action: "evaluate".to_string(),
            exit_code: exit_code::OK,
            objective: summary.objective,
            lifecycle: report.lifecycle,
            generation: report.current_generation,
            previous_active_generation: report.previous_active_generation,
            global_step: report.global_step,
            final_loss,
            eval_loss,
            model_fingerprint: summary.model_fingerprint,
            frozen_base_digest: summary.frozen_base_digest,
            state_sha256: report.state_sha256,
            state_bytes_str: report.state_bytes.to_string(),
            state_bytes_safe: to_safe_js_int(report.state_bytes),
            orphan_staging_dirs: report.orphan_staging_dirs,
            backend: summary.backend.to_string(),
            snapshot,
        })
    }

    /// Atomically activate a verified checkpoint generation (or current when `generation == 0`).
    pub fn activate_generation(
        &self,
        job_h: SelectionHandle,
        generation: u64,
    ) -> Result<RunActionResult, DesktopError> {
        let guard = self.acquire_writer(None)?;
        let (job_entry, known_paths) =
            match self.revalidate_handle(job_h, SelectionKind::JobDir, true) {
                Ok(pair) => pair,
                Err(err) => {
                    guard.finish_with_error(&err.message);
                    return Err(err);
                }
            };
        if let Err((ec, msg)) = activate_job_generation(&job_entry.canonical_path, generation) {
            let clean = redact_message(&msg, &known_paths);
            guard.finish_with_error(&clean);
            return Err(DesktopError::new(
                code_for_exit(ec),
                ec,
                clean,
                "verify the requested generation exists and passes SHA-256 verification",
            ));
        }
        let report = match verify_journal_dir(&job_entry.canonical_path) {
            Ok(rep) => rep,
            Err((ec, msg)) => {
                let clean = redact_message(&msg, &known_paths);
                guard.finish_with_error(&clean);
                return Err(DesktopError::new(
                    code_for_exit(ec),
                    ec,
                    clean,
                    "inspect the journal directory before retrying",
                ));
            }
        };
        let snapshot = self.update_snapshot_from_report("activated", &report, None, None, None);
        guard.finish();

        Ok(RunActionResult {
            action: "activate".to_string(),
            exit_code: exit_code::OK,
            objective: report.objective,
            lifecycle: report.lifecycle,
            generation: report.current_generation,
            previous_active_generation: report.previous_active_generation,
            global_step: report.global_step,
            final_loss: None,
            eval_loss: None,
            model_fingerprint: snapshot.model_fingerprint.clone(),
            frozen_base_digest: snapshot.frozen_base_digest.clone(),
            state_sha256: report.state_sha256,
            state_bytes_str: report.state_bytes.to_string(),
            state_bytes_safe: to_safe_js_int(report.state_bytes),
            orphan_staging_dirs: report.orphan_staging_dirs,
            backend: BACKEND_RUST_CPU.to_string(),
            snapshot,
        })
    }

    /// Atomically roll `CURRENT` back to `previous_active` after verifying the target generation.
    pub fn rollback_generation(
        &self,
        job_h: SelectionHandle,
    ) -> Result<RunActionResult, DesktopError> {
        let guard = self.acquire_writer(None)?;
        let (job_entry, known_paths) =
            match self.revalidate_handle(job_h, SelectionKind::JobDir, true) {
                Ok(pair) => pair,
                Err(err) => {
                    guard.finish_with_error(&err.message);
                    return Err(err);
                }
            };
        if let Err((ec, msg)) = rollback_job(&job_entry.canonical_path) {
            let clean = redact_message(&msg, &known_paths);
            guard.finish_with_error(&clean);
            return Err(DesktopError::new(
                code_for_exit(ec),
                ec,
                clean,
                "rollback requires a verified previous active generation",
            ));
        }
        let report = match verify_journal_dir(&job_entry.canonical_path) {
            Ok(rep) => rep,
            Err((ec, msg)) => {
                let clean = redact_message(&msg, &known_paths);
                guard.finish_with_error(&clean);
                return Err(DesktopError::new(
                    code_for_exit(ec),
                    ec,
                    clean,
                    "inspect the journal directory before retrying",
                ));
            }
        };
        let snapshot = self.update_snapshot_from_report("rolled_back", &report, None, None, None);
        guard.finish();

        Ok(RunActionResult {
            action: "rollback".to_string(),
            exit_code: exit_code::OK,
            objective: report.objective,
            lifecycle: report.lifecycle,
            generation: report.current_generation,
            previous_active_generation: report.previous_active_generation,
            global_step: report.global_step,
            final_loss: None,
            eval_loss: None,
            model_fingerprint: snapshot.model_fingerprint.clone(),
            frozen_base_digest: snapshot.frozen_base_digest.clone(),
            state_sha256: report.state_sha256,
            state_bytes_str: report.state_bytes.to_string(),
            state_bytes_safe: to_safe_js_int(report.state_bytes),
            orphan_staging_dirs: report.orphan_staging_dirs,
            backend: BACKEND_RUST_CPU.to_string(),
            snapshot,
        })
    }

    /// Delete a verified synthetic journal directory only when `confirm_synthetic` is `true`.
    pub fn delete_synthetic_job(
        &self,
        job_h: SelectionHandle,
        confirm_synthetic: bool,
    ) -> Result<RunActionResult, DesktopError> {
        if !confirm_synthetic {
            return Err(DesktopError::new(
                "confirmation_required",
                exit_code::DATA_OR_ARG,
                "synthetic job deletion requires explicit confirmation",
                "confirm synthetic scope explicitly before deleting",
            ));
        }
        let guard = self.acquire_writer(None)?;
        let (job_entry, known_paths) =
            match self.revalidate_handle(job_h, SelectionKind::JobDir, true) {
                Ok(pair) => pair,
                Err(err) => {
                    guard.finish_with_error(&err.message);
                    return Err(err);
                }
            };

        let other_inputs: Vec<(PathBuf, bool)> = {
            let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            state
                .selections
                .iter()
                .filter(|(&h, e)| h != job_h && e.kind != SelectionKind::JobDir)
                .map(|(_, e)| (e.canonical_path.clone(), e.is_dir))
                .collect()
        };
        for (input_path, is_dir) in &other_inputs {
            if paths_overlap(&job_entry.canonical_path, input_path, *is_dir) {
                let err = DesktopError::new(
                    "path_overlap",
                    exit_code::DATA_OR_ARG,
                    "output directory overlaps a selected model or input file",
                    "choose an isolated job directory before deleting",
                );
                guard.finish_with_error(&err.message);
                return Err(err);
            }
        }

        // Refuse foreign directories that do not contain a valid LocalTune journal.
        if let Err((ec, msg)) = verify_journal_dir(&job_entry.canonical_path) {
            let clean = redact_message(&msg, &known_paths);
            guard.finish_with_error(&clean);
            return Err(DesktopError::new(
                "foreign_directory",
                ec,
                format!("refusing to delete non-journal directory: {clean}"),
                "select a verified synthetic LocalTune journal directory",
            ));
        }

        if let Err((ec, msg)) = delete_job(&job_entry.canonical_path, true) {
            let clean = redact_message(&msg, &known_paths);
            guard.finish_with_error(&clean);
            return Err(DesktopError::new(
                code_for_exit(ec),
                ec,
                clean,
                "verify file permissions and close other readers before deleting",
            ));
        }
        if job_entry.canonical_path.exists() {
            let err = DesktopError::new(
                "delete_incomplete",
                exit_code::IO_OR_INTERNAL,
                "job directory still exists after deletion attempt",
                "check local permissions and retry deletion",
            );
            guard.finish_with_error(&err.message);
            return Err(err);
        }

        let snapshot = {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            state.selections.remove(&job_h);
            state.snapshot.sequence = state.snapshot.sequence.saturating_add(1);
            state.snapshot.state = "deleted".to_string();
            state.snapshot.generation = 0;
            state.snapshot.previous_active_generation = 0;
            state.snapshot.global_step = 0;
            state.snapshot.total_steps = None;
            state.snapshot.last_loss = None;
            state.snapshot.eval_loss = None;
            state.snapshot.lifecycle = "deleted".to_string();
            state.snapshot.state_sha256.clear();
            state.snapshot.warning = None;
            state.snapshot.recent_losses.clear();
            state.snapshot.clone()
        };
        guard.finish();

        Ok(RunActionResult {
            action: "delete".to_string(),
            exit_code: exit_code::OK,
            objective: String::new(),
            lifecycle: "deleted".to_string(),
            generation: 0,
            previous_active_generation: 0,
            global_step: 0,
            final_loss: None,
            eval_loss: None,
            model_fingerprint: snapshot.model_fingerprint.clone(),
            frozen_base_digest: snapshot.frozen_base_digest.clone(),
            state_sha256: String::new(),
            state_bytes_str: "0".to_string(),
            state_bytes_safe: Some(0),
            orphan_staging_dirs: 0,
            backend: BACKEND_RUST_CPU.to_string(),
            snapshot,
        })
    }

    /// Run an offline pure-Rust GPT-2 benchmark against a registered model directory handle.
    #[allow(clippy::too_many_arguments)]
    pub fn run_bench_handle(
        &self,
        model_h: SelectionHandle,
        seq_len: usize,
        lora_rank: usize,
        lora_alpha: f32,
        warmup_iters: usize,
        measure_iters: usize,
        check_journal: bool,
    ) -> Result<BenchView, DesktopError> {
        let (model_entry, known_paths) =
            self.revalidate_handle(model_h, SelectionKind::ModelDir, true)?;
        let report = run_gpt2_bench(&BenchConfig {
            model_dir: model_entry.canonical_path,
            seq_len,
            lora_rank,
            lora_alpha,
            warmup_iters,
            measure_iters,
            check_journal,
            max_total_bytes: 0,
        })
        .map_err(|(ec, msg)| {
            DesktopError::new(
                code_for_exit(ec),
                ec,
                redact_message(&msg, &known_paths),
                "ensure a valid local GPT-2 model directory and positive benchmark parameters",
            )
        })?;
        let raw_json = format_bench_json(&report);

        Ok(BenchView {
            schema: "localtune.bench.v1".to_string(),
            backend: BACKEND_RUST_CPU.to_string(),
            synthetic_disclaimer:
                "Host synthetic pure-Rust benchmark; does not represent physical mobile device or real pretrained model performance."
                    .to_string(),
            model_label: sanitize_label(&report.model_label),
            family: report.family.to_string(),
            seq_len: report.seq_len,
            lora_rank: report.lora_rank,
            lora_alpha: report.lora_alpha,
            warmup_iters: report.warmup_iters,
            measure_iters: report.measure_iters,
            cold_inspect_ms: report.cold_inspect_ms,
            cold_load_ms: report.cold_load_ms,
            trainable_tensors: report.trainable_tensors,
            trainable_params: report.trainable_params,
            final_loss: f64::from(report.final_loss),
            step_ms: StepStatsView {
                min: report.step_ms.min,
                p50: report.step_ms.p50,
                p95: report.step_ms.p95,
                max: report.step_ms.max,
                mean: report.step_ms.mean,
            },
            tokens_per_sec: report.tokens_per_sec,
            journal_checked: report.journal.checked,
            journal_ok: report.journal.ok,
            journal_state_bytes_str: report.journal.state_bytes.to_string(),
            journal_state_bytes_safe: to_safe_js_int(report.journal.state_bytes),
            raw_json,
        })
    }

    /// Return the synthetic `localtune.memory_matrix.v1` planning sweep JSON.
    pub fn memory_matrix(&self, streamed: bool) -> String {
        run_memory_matrix_json(streamed)
    }

    /// Return a cloned snapshot of the latest bounded job progress state.
    pub fn latest_snapshot(&self) -> JobSnapshot {
        let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.snapshot.clone()
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_sft_job(
        &self,
        action: &str,
        resume_existing: bool,
        model_h: SelectionHandle,
        data_h: SelectionHandle,
        config_h: SelectionHandle,
        job_h: SelectionHandle,
        expected_plan_id: &str,
        max_updates: u64,
        pause_after_update: u64,
        avail_mem_bytes: u64,
        avail_disk_bytes: u64,
    ) -> Result<RunActionResult, DesktopError> {
        if expected_plan_id.is_empty() {
            return Err(stale_plan_error("plan_id is missing or invalidated"));
        }

        let bound_plan = {
            let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let Some(plan) = guard.latest_plan.clone() else {
                return Err(stale_plan_error("no current admission plan is available"));
            };
            if plan.plan_id != expected_plan_id {
                return Err(stale_plan_error(
                    "plan_id no longer matches the latest admission plan",
                ));
            }
            if !plan.admitted {
                return Err(DesktopError::new(
                    "budget_refused",
                    exit_code::BUDGET_REFUSED,
                    "cannot launch a job with a refused admission plan",
                    "adjust sequence length, rank, or memory limits and re-plan",
                ));
            }
            if !plan.runnable {
                return Err(DesktopError::new(
                    "unsupported",
                    exit_code::UNSUPPORTED,
                    "selected model family or objective is not runnable on rust-cpu",
                    "select a gpt2 model directory and sft_lora objective",
                ));
            }
            if plan.model_handle != model_h {
                return Err(stale_plan_error("model selection changed since planning"));
            }
            if plan
                .config_handle
                .is_some_and(|planned_cfg| planned_cfg != config_h)
            {
                return Err(stale_plan_error("config selection changed since planning"));
            }
            plan
        };

        let guard = self.acquire_writer(Some(max_updates))?;

        let revalidated = (|| -> Result<_, DesktopError> {
            let (m, mut paths) = self.revalidate_handle(model_h, SelectionKind::ModelDir, true)?;
            let (d, dp) = self.revalidate_handle(data_h, SelectionKind::DatasetFile, true)?;
            let (c, cp) = self.revalidate_handle(config_h, SelectionKind::ConfigFile, true)?;
            let (j, jp) = self.revalidate_handle(job_h, SelectionKind::JobDir, resume_existing)?;
            paths.extend(dp);
            paths.extend(cp);
            paths.extend(jp);
            Ok((m, d, c, j, paths))
        })();
        let (model_entry, data_entry, config_entry, job_entry, known_paths) = match revalidated {
            Ok(values) => values,
            Err(err) => {
                guard.finish_with_error(&err.message);
                return Err(err);
            }
        };

        if let Err(err) = check_job_overlap(
            &job_entry.canonical_path,
            &model_entry.canonical_path,
            &data_entry.canonical_path,
            Some(&config_entry.canonical_path),
        ) {
            guard.finish_with_error(&err.message);
            return Err(err);
        }

        let current_model = match inspect_model_dir(&model_entry.canonical_path) {
            Ok(info) => info,
            Err(e) => {
                let clean = redact_message(&e.message, &known_paths);
                guard.finish_with_error(&clean);
                return Err(DesktopError::new(
                    e.code,
                    e.exit_code,
                    clean,
                    model_inspect_remedy(e.exit_code),
                ));
            }
        };
        if current_model.fingerprint != bound_plan.model_fingerprint {
            let err = stale_plan_error("model directory contents changed since planning");
            guard.finish_with_error(&err.message);
            return Err(err);
        }

        if let Some(expected_cfg_sha) = &bound_plan.config_sha256 {
            let current_cfg =
                match read_and_hash_plan_config(&config_entry.canonical_path, &known_paths) {
                    Ok(c) => c,
                    Err(err) => {
                        guard.finish_with_error(&err.message);
                        return Err(err);
                    }
                };
            if &current_cfg.sha256 != expected_cfg_sha {
                let err = stale_plan_error("plan config file changed since planning");
                guard.finish_with_error(&err.message);
                return Err(err);
            }
        }

        let run_cfg = RunConfig {
            model_dir: model_entry.canonical_path.clone(),
            data_path: data_entry.canonical_path.clone(),
            config_path: config_entry.canonical_path.clone(),
            job_dir: job_entry.canonical_path.clone(),
            max_updates,
            pause_after_update,
            available_memory_bytes: avail_mem_bytes,
            available_disk_bytes: avail_disk_bytes,
        };
        let control = Arc::new(RunControl::new());
        {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            state.active_control = Some(Arc::clone(&control));
        }
        let summary = match run_sft_job_with_control(&run_cfg, resume_existing, Some(&control)) {
            Ok(s) => s,
            Err((ec, msg)) => {
                let clean = redact_message(&msg, &known_paths);
                if ec == exit_code::CANCELLED {
                    let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
                    state.snapshot.sequence = state.snapshot.sequence.saturating_add(1);
                    state.snapshot.state = "cancelled".to_string();
                    state.snapshot.warning = Some(clean.clone());
                }
                guard.finish_with_error(&clean);
                return Err(DesktopError::new(
                    code_for_exit(ec),
                    ec,
                    clean,
                    run_remedy(ec),
                ));
            }
        };
        let report = match verify_journal_dir(&job_entry.canonical_path) {
            Ok(r) => r,
            Err((ec, msg)) => {
                let clean = redact_message(&msg, &known_paths);
                guard.finish_with_error(&clean);
                return Err(DesktopError::new(
                    code_for_exit(ec),
                    ec,
                    clean,
                    "inspect the journal directory before resuming",
                ));
            }
        };

        let final_loss = Some(f64::from(summary.final_loss)).filter(|v| v.is_finite());
        let state_label = if report.lifecycle == "paused" {
            "paused"
        } else {
            "completed"
        };
        let snapshot = self.update_snapshot_from_report(
            state_label,
            &report,
            final_loss,
            None,
            Some((&summary.frozen_base_digest, &summary.model_fingerprint)),
        );
        guard.finish();

        Ok(RunActionResult {
            action: action.to_string(),
            exit_code: exit_code::OK,
            objective: summary.objective,
            lifecycle: report.lifecycle,
            generation: report.current_generation,
            previous_active_generation: report.previous_active_generation,
            global_step: report.global_step,
            final_loss,
            eval_loss: None,
            model_fingerprint: summary.model_fingerprint,
            frozen_base_digest: summary.frozen_base_digest,
            state_sha256: report.state_sha256,
            state_bytes_str: report.state_bytes.to_string(),
            state_bytes_safe: to_safe_js_int(report.state_bytes),
            orphan_staging_dirs: report.orphan_staging_dirs,
            backend: summary.backend.to_string(),
            snapshot,
        })
    }

    fn begin_request(
        &self,
        channel: OperationChannel,
        request_id: u64,
    ) -> Result<(), DesktopError> {
        if request_id == 0 {
            return Err(DesktopError::new(
                "invalid_request_id",
                exit_code::DATA_OR_ARG,
                "request_id must be a positive monotonic integer",
                "increment request_id for each new operation",
            ));
        }
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if guard
            .latest_request_ids
            .get(&channel)
            .is_some_and(|&latest| request_id <= latest)
        {
            return Err(stale_request_error());
        }
        guard.latest_request_ids.insert(channel, request_id);
        Ok(())
    }

    fn ensure_request_current(
        &self,
        channel: OperationChannel,
        request_id: u64,
    ) -> Result<(), DesktopError> {
        if self.is_stale_reply(channel, request_id) {
            return Err(stale_request_error());
        }
        Ok(())
    }

    fn ensure_no_active_writer(&self) -> Result<(), DesktopError> {
        let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if guard.active_writer.is_some() {
            return Err(writer_busy_error());
        }
        Ok(())
    }

    fn acquire_writer(&self, total_steps: Option<u64>) -> Result<WriterGuard<'_>, DesktopError> {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if guard.active_writer.is_some() {
            return Err(writer_busy_error());
        }
        let job_id = guard.next_job_id;
        guard.next_job_id = guard.next_job_id.saturating_add(1);
        guard.active_writer = Some(job_id);
        guard.snapshot.job_id = job_id;
        guard.snapshot.sequence = guard.snapshot.sequence.saturating_add(1);
        guard.snapshot.state = "running".to_string();
        guard.snapshot.total_steps = total_steps;
        guard.snapshot.warning = None;
        Ok(WriterGuard {
            state: &self.state,
            job_id,
            finished: false,
        })
    }

    fn revalidate_handle(
        &self,
        handle: SelectionHandle,
        expected_kind: SelectionKind,
        require_exists: bool,
    ) -> Result<(SelectionEntry, Vec<PathBuf>), DesktopError> {
        let (entry, known_paths) = {
            let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let entry = guard.selections.get(&handle).cloned().ok_or_else(|| {
                DesktopError::new(
                    "stale_handle",
                    exit_code::DATA_OR_ARG,
                    "selection handle is unknown or no longer valid",
                    "select the local file or folder again",
                )
            })?;
            if entry.kind != expected_kind {
                return Err(DesktopError::new(
                    "handle_kind_mismatch",
                    exit_code::DATA_OR_ARG,
                    format!(
                        "selection handle does not refer to a {}",
                        expected_kind.as_str()
                    ),
                    "select the expected asset kind",
                ));
            }
            (entry, guard.known_paths())
        };

        let (revalidated_canon, _, exists, _) =
            validate_and_canonicalize(expected_kind, &entry.original_path)?;
        if revalidated_canon != entry.canonical_path {
            return Err(DesktopError::new(
                "stale_handle",
                exit_code::DATA_OR_ARG,
                "selected path changed after registration",
                "re-select the local file or folder before continuing",
            ));
        }
        if require_exists && !exists {
            return Err(DesktopError::new(
                "not_found",
                exit_code::DATA_OR_ARG,
                "selected directory does not exist on disk",
                "select an existing local directory",
            ));
        }
        Ok((entry, known_paths))
    }

    fn update_snapshot_from_report(
        &self,
        state_label: &str,
        report: &localtune_edge::journal::JournalReport,
        last_loss: Option<f64>,
        eval_loss: Option<f64>,
        digests: Option<(&str, &str)>,
    ) -> JobSnapshot {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.snapshot.sequence = guard.snapshot.sequence.saturating_add(1);
        guard.snapshot.state = state_label.to_string();
        guard.snapshot.generation = report.current_generation;
        guard.snapshot.previous_active_generation = report.previous_active_generation;
        guard.snapshot.global_step = report.global_step;
        guard.snapshot.lifecycle = report.lifecycle.clone();
        guard.snapshot.state_sha256 = report.state_sha256.clone();
        guard.snapshot.warning = (report.orphan_staging_dirs > 0).then(|| {
            format!(
                "{} orphan staging directory entries found",
                report.orphan_staging_dirs
            )
        });
        if let Some(loss) = last_loss.filter(|v| v.is_finite()) {
            guard.snapshot.last_loss = Some(loss);
            if guard.snapshot.recent_losses.len() >= MAX_RECENT_LOSSES {
                let drop_count = guard.snapshot.recent_losses.len() + 1 - MAX_RECENT_LOSSES;
                guard.snapshot.recent_losses.drain(0..drop_count);
            }
            guard.snapshot.recent_losses.push(loss);
        }
        if let Some(ev) = eval_loss.filter(|v| v.is_finite()) {
            guard.snapshot.eval_loss = Some(ev);
        }
        if let Some((frozen_digest, model_fp)) = digests {
            guard.snapshot.frozen_base_digest = frozen_digest.to_string();
            guard.snapshot.model_fingerprint = model_fp.to_string();
        }
        guard.snapshot.clone()
    }
}

struct ParsedPlanConfig {
    sha256: String,
    batch_size: i32,
    grad_accum: i32,
}

fn read_and_hash_plan_config(
    path: &Path,
    known_paths: &[PathBuf],
) -> Result<ParsedPlanConfig, DesktopError> {
    let meta = fs::symlink_metadata(path).map_err(|_| {
        DesktopError::new(
            "io_error",
            exit_code::IO_OR_INTERNAL,
            "cannot access plan config file",
            "verify the plan config file exists and is readable",
        )
    })?;
    if is_symlink_or_reparse(&meta) || !meta.file_type().is_file() {
        return Err(DesktopError::new(
            "invalid_selection",
            exit_code::DATA_OR_ARG,
            "plan config must be a regular non-symlink file",
            "choose a local JSON plan configuration file",
        ));
    }
    if meta.len() > MAX_CONFIG_BYTES {
        return Err(DesktopError::new(
            "data_error",
            exit_code::DATA_OR_ARG,
            "plan config file exceeds 1 MiB limit",
            "use a concise localtune.plan.v1 JSON file",
        ));
    }
    let bytes = fs::read(path).map_err(|_| {
        DesktopError::new(
            "io_error",
            exit_code::IO_OR_INTERNAL,
            "cannot read plan config file",
            "check file permissions and retry",
        )
    })?;
    let text = std::str::from_utf8(&bytes).map_err(|_| {
        DesktopError::new(
            "data_error",
            exit_code::DATA_OR_ARG,
            "plan config file is not valid UTF-8",
            "save the plan config as UTF-8 JSON",
        )
    })?;
    let doc = parse_json_strict(text, 4).map_err(|c| {
        DesktopError::new(
            "data_error",
            exit_code::DATA_OR_ARG,
            redact_message(&format!("invalid plan config: {}", c.as_str()), known_paths),
            "fix the JSON syntax or duplicate keys in the plan config",
        )
    })?;
    let obj = doc.as_object().ok_or_else(|| {
        DesktopError::new(
            "data_error",
            exit_code::DATA_OR_ARG,
            "plan config root must be a JSON object",
            "supply a valid localtune.plan.v1 object",
        )
    })?;
    if obj.get("schema").and_then(JsonValue::as_str) != Some(PLAN_SCHEMA) {
        return Err(DesktopError::new(
            "version_mismatch",
            exit_code::VERSION_MISMATCH,
            format!("expected plan config schema {PLAN_SCHEMA}"),
            "update the config schema to localtune.plan.v1",
        ));
    }
    let parse_i32_pos = |key: &str| -> Result<i32, DesktopError> {
        match obj.get(key) {
            None => Ok(1),
            Some(v) => v
                .as_i64()
                .and_then(|n| i32::try_from(n).ok())
                .filter(|&n| n >= 1)
                .ok_or_else(|| {
                    DesktopError::new(
                        "data_error",
                        exit_code::DATA_OR_ARG,
                        format!("config field '{key}' must be a positive integer"),
                        "set the config field to an integer >= 1",
                    )
                }),
        }
    };

    Ok(ParsedPlanConfig {
        sha256: sha256_hex(&bytes),
        batch_size: parse_i32_pos("batch_size")?,
        grad_accum: parse_i32_pos("grad_accumulation_steps")?,
    })
}

fn validate_and_canonicalize(
    kind: SelectionKind,
    path: &Path,
) -> Result<(PathBuf, bool, bool, u64), DesktopError> {
    if path.as_os_str().is_empty() {
        return Err(DesktopError::new(
            "invalid_selection",
            exit_code::DATA_OR_ARG,
            "selected path must not be empty",
            "select a local file or directory",
        ));
    }
    if path.as_os_str().as_encoded_bytes().contains(&0) {
        return Err(DesktopError::new(
            "invalid_selection",
            exit_code::DATA_OR_ARG,
            "selected path contains an invalid NUL byte",
            "select a valid local filesystem path",
        ));
    }

    match fs::symlink_metadata(path) {
        Ok(meta) => {
            if is_symlink_or_reparse(&meta) {
                return Err(DesktopError::new(
                    "symlink_rejected",
                    exit_code::DATA_OR_ARG,
                    "symbolic links and reparse points are not permitted",
                    "select the real local directory or file directly",
                ));
            }
            let expect_dir = matches!(kind, SelectionKind::ModelDir | SelectionKind::JobDir);
            if expect_dir && !meta.file_type().is_dir() {
                return Err(DesktopError::new(
                    "invalid_selection",
                    exit_code::DATA_OR_ARG,
                    "selected path must be a regular directory",
                    "choose a local folder rather than a file",
                ));
            }
            if !expect_dir && !meta.file_type().is_file() {
                return Err(DesktopError::new(
                    "invalid_selection",
                    exit_code::DATA_OR_ARG,
                    "selected path must be a regular file",
                    "choose a local regular file rather than a folder",
                ));
            }
            let canonical = fs::canonicalize(path).map_err(|_| {
                DesktopError::new(
                    "io_error",
                    exit_code::IO_OR_INTERNAL,
                    "unable to resolve selected local path",
                    "verify the file or directory is accessible",
                )
            })?;
            let canon_meta = fs::symlink_metadata(&canonical).map_err(|_| {
                DesktopError::new(
                    "io_error",
                    exit_code::IO_OR_INTERNAL,
                    "unable to verify resolved local path",
                    "verify the file or directory still exists",
                )
            })?;
            if is_symlink_or_reparse(&canon_meta) {
                return Err(DesktopError::new(
                    "symlink_rejected",
                    exit_code::DATA_OR_ARG,
                    "resolved target must not be a symbolic link or reparse point",
                    "select a regular local path directly",
                ));
            }
            let size = if expect_dir { 0 } else { meta.len() };
            Ok((canonical, expect_dir, true, size))
        }
        Err(err) if err.kind() == ErrorKind::NotFound => {
            if kind != SelectionKind::JobDir {
                return Err(DesktopError::new(
                    "not_found",
                    exit_code::DATA_OR_ARG,
                    "selected local file or directory does not exist",
                    "select an existing local path",
                ));
            }
            let resolved = resolve_nonexistent_job_dir(path)?;
            Ok((resolved, true, false, 0))
        }
        Err(_) => Err(DesktopError::new(
            "io_error",
            exit_code::IO_OR_INTERNAL,
            "unable to inspect selected local path",
            "check permissions and retry selection",
        )),
    }
}

fn resolve_nonexistent_job_dir(path: &Path) -> Result<PathBuf, DesktopError> {
    if path.components().any(|c| matches!(c, Component::ParentDir)) {
        return Err(DesktopError::new(
            "invalid_selection",
            exit_code::DATA_OR_ARG,
            "job directory path must not contain parent traversal segments",
            "choose a direct local folder path without '..'",
        ));
    }

    let mut tail = Vec::new();
    let mut probe = path;
    loop {
        match fs::symlink_metadata(probe) {
            Ok(meta) => {
                if is_symlink_or_reparse(&meta) {
                    return Err(DesktopError::new(
                        "symlink_rejected",
                        exit_code::DATA_OR_ARG,
                        "job directory ancestor must not be a symlink or reparse point",
                        "choose a destination under a regular local directory",
                    ));
                }
                if !meta.file_type().is_dir() {
                    return Err(DesktopError::new(
                        "invalid_selection",
                        exit_code::DATA_OR_ARG,
                        "job directory parent must be a directory",
                        "choose a destination inside an existing folder",
                    ));
                }
                let mut resolved = fs::canonicalize(probe).map_err(|_| {
                    DesktopError::new(
                        "io_error",
                        exit_code::IO_OR_INTERNAL,
                        "unable to resolve job directory parent",
                        "verify parent folder permissions",
                    )
                })?;
                for seg in tail.into_iter().rev() {
                    resolved.push(seg);
                }
                return Ok(resolved);
            }
            Err(e) if e.kind() == ErrorKind::NotFound => {
                let Some(name) = probe.file_name() else {
                    return Err(DesktopError::new(
                        "invalid_selection",
                        exit_code::DATA_OR_ARG,
                        "job directory has no existing local parent directory",
                        "choose a destination under an existing drive or directory",
                    ));
                };
                tail.push(name.to_os_string());
                let Some(parent) = probe.parent() else {
                    return Err(DesktopError::new(
                        "invalid_selection",
                        exit_code::DATA_OR_ARG,
                        "job directory has no existing local parent directory",
                        "choose a destination under an existing local folder",
                    ));
                };
                if parent.as_os_str().is_empty() {
                    return Err(DesktopError::new(
                        "invalid_selection",
                        exit_code::DATA_OR_ARG,
                        "relative job directory parent does not exist",
                        "use an existing parent directory",
                    ));
                }
                probe = parent;
            }
            Err(_) => {
                return Err(DesktopError::new(
                    "io_error",
                    exit_code::IO_OR_INTERNAL,
                    "unable to inspect job directory parent",
                    "check permissions and retry",
                ));
            }
        }
    }
}

fn is_symlink_or_reparse(meta: &fs::Metadata) -> bool {
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0400;
        meta.file_type().is_symlink()
            || (meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT) != 0
    }
    #[cfg(not(windows))]
    {
        meta.file_type().is_symlink()
    }
}

fn norm_components(path: &Path) -> Vec<String> {
    let mut out = Vec::new();
    for comp in path.components() {
        match comp {
            Component::Prefix(prefix) => match prefix.kind() {
                Prefix::VerbatimDisk(d) | Prefix::Disk(d) => {
                    out.push(format!("{}:", (d as char).to_ascii_lowercase()));
                }
                _ => {
                    let s = prefix.as_os_str().to_string_lossy();
                    out.push(normalize_segment(&s));
                }
            },
            Component::RootDir => out.push("/".to_string()),
            Component::CurDir => {}
            Component::ParentDir => out.push("..".to_string()),
            Component::Normal(seg) => {
                let s = seg.to_string_lossy();
                out.push(normalize_segment(&s));
            }
        }
    }
    out
}

fn normalize_segment(seg: &str) -> String {
    #[cfg(windows)]
    {
        seg.to_ascii_lowercase()
    }
    #[cfg(not(windows))]
    {
        seg.to_string()
    }
}

fn paths_overlap(job: &Path, input: &Path, input_is_dir: bool) -> bool {
    let jc = norm_components(job);
    let ic = norm_components(input);
    if input_is_dir {
        jc.starts_with(&ic) || ic.starts_with(&jc)
    } else {
        jc == ic || ic.starts_with(&jc)
    }
}

fn check_job_overlap(
    job_dir: &Path,
    model_dir: &Path,
    data_path: &Path,
    config_path: Option<&Path>,
) -> Result<(), DesktopError> {
    if paths_overlap(job_dir, model_dir, true)
        || paths_overlap(job_dir, data_path, false)
        || config_path.is_some_and(|c| paths_overlap(job_dir, c, false))
    {
        return Err(DesktopError::new(
            "path_overlap",
            exit_code::DATA_OR_ARG,
            "job directory must not overlap model, dataset, or config paths",
            "choose an isolated output directory outside all input folders",
        ));
    }
    Ok(())
}

fn parse_objective(raw: &str) -> Result<DataObjective, DesktopError> {
    DataObjective::parse(raw).ok_or_else(|| {
        DesktopError::new(
            "invalid_argument",
            exit_code::DATA_OR_ARG,
            "unsupported training objective label",
            "choose sft_lora, dpo_lora, or kto_lora",
        )
    })
}

fn parse_u64_decimal(raw: &str, field: &str) -> Result<u64, DesktopError> {
    raw.trim().parse::<u64>().map_err(|_| {
        DesktopError::new(
            "invalid_argument",
            exit_code::DATA_OR_ARG,
            format!("field '{field}' must be an unsigned decimal integer string"),
            "provide a non-negative integer string",
        )
    })
}

fn stage_breakdown_to_view(st: &StageBreakdown) -> StageBreakdownView {
    StageBreakdownView {
        base_weights_bytes_str: st.base_weights_bytes.to_string(),
        base_weights_bytes_safe: to_safe_js_int(st.base_weights_bytes),
        lora_state_bytes_str: st.lora_state_bytes.to_string(),
        lora_state_bytes_safe: to_safe_js_int(st.lora_state_bytes),
        activation_bytes_str: st.activation_bytes.to_string(),
        activation_bytes_safe: to_safe_js_int(st.activation_bytes),
        logits_scratch_bytes_str: st.logits_scratch_bytes.to_string(),
        logits_scratch_bytes_safe: to_safe_js_int(st.logits_scratch_bytes),
        reference_bytes_str: st.reference_bytes.to_string(),
        reference_bytes_safe: to_safe_js_int(st.reference_bytes),
        workspace_bytes_str: st.workspace_bytes.to_string(),
        workspace_bytes_safe: to_safe_js_int(st.workspace_bytes),
        cold_load_peak_bytes_str: st.cold_load_peak_bytes.to_string(),
        cold_load_peak_bytes_safe: to_safe_js_int(st.cold_load_peak_bytes),
        train_step_peak_bytes_str: st.train_step_peak_bytes.to_string(),
        train_step_peak_bytes_safe: to_safe_js_int(st.train_step_peak_bytes),
        checkpoint_disk_bytes_str: st.checkpoint_disk_bytes.to_string(),
        checkpoint_disk_bytes_safe: to_safe_js_int(st.checkpoint_disk_bytes),
        os_reserve_bytes_str: st.os_reserve_bytes.to_string(),
        os_reserve_bytes_safe: to_safe_js_int(st.os_reserve_bytes),
        effective_limit_bytes_str: st.effective_limit_bytes.to_string(),
        effective_limit_bytes_safe: to_safe_js_int(st.effective_limit_bytes),
        predicted_peak_bytes_str: st.predicted_peak_bytes.to_string(),
        predicted_peak_bytes_safe: to_safe_js_int(st.predicted_peak_bytes),
    }
}

fn sanitize_display_name(path: &Path) -> String {
    let raw = path
        .file_name()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("selection");
    sanitize_label(raw)
}

fn sanitize_label(raw: &str) -> String {
    let cleaned = bound_clean_text(raw, MAX_DISPLAY_NAME_CHARS);
    if cleaned.is_empty() {
        "selection".to_string()
    } else {
        cleaned
    }
}

fn bound_clean_text(raw: &str, max_chars: usize) -> String {
    let mut out = String::new();
    for ch in raw.chars() {
        if out.chars().count() >= max_chars {
            break;
        }
        if ch.is_control() {
            out.push(' ');
        } else {
            out.push(ch);
        }
    }
    out.trim().to_string()
}

fn redact_message(raw: &str, known_paths: &[PathBuf]) -> String {
    let mut msg = raw.to_string();
    for p in known_paths {
        let s = p.to_string_lossy();
        if !s.is_empty() {
            msg = msg.replace(s.as_ref(), "<path>");
            if let Some(stripped) = s.strip_prefix(r"\\?\") {
                msg = msg.replace(stripped, "<path>");
            }
        }
    }

    let mut sanitized_tokens = Vec::new();
    for token in msg.split_whitespace() {
        let trimmed = token.trim_matches(|c| matches!(c, '"' | '\'' | '(' | ')' | ',' | ';'));
        let bytes = trimmed.as_bytes();
        let is_drive_path = bytes.len() >= 3
            && bytes[0].is_ascii_alphabetic()
            && bytes[1] == b':'
            && (bytes[2] == b'\\' || bytes[2] == b'/');
        let is_abs_or_unc =
            trimmed.starts_with('/') || trimmed.starts_with("\\\\") || trimmed.contains('\\');
        if is_drive_path || is_abs_or_unc {
            sanitized_tokens.push("<path>");
        } else {
            sanitized_tokens.push(token);
        }
    }

    bound_clean_text(&sanitized_tokens.join(" "), MAX_ERROR_MESSAGE_CHARS)
}

fn stale_request_error() -> DesktopError {
    DesktopError::new(
        "stale_request",
        exit_code::CANCELLED,
        "request was superseded or duplicated by a newer request_id",
        "ignore this reply and use the response matching the latest request_id",
    )
}

fn stale_plan_error(message: &str) -> DesktopError {
    DesktopError::new(
        "stale_plan",
        exit_code::DATA_OR_ARG,
        message,
        "run admission planning again before starting or resuming training",
    )
}

fn writer_busy_error() -> DesktopError {
    DesktopError::new(
        "job_already_running",
        exit_code::DATA_OR_ARG,
        "another mutating job operation is currently active",
        "wait for the active operation to complete before starting another",
    )
}

fn code_for_exit(code: i32) -> &'static str {
    match code {
        exit_code::OK => "ok",
        exit_code::DATA_OR_ARG => "data_error",
        exit_code::UNSUPPORTED => "unsupported",
        exit_code::BUDGET_REFUSED => "budget_refused",
        exit_code::IO_OR_INTERNAL => "io_error",
        exit_code::NUMERIC => "numeric_error",
        exit_code::CANCELLED => "cancelled",
        exit_code::VERSION_MISMATCH => "version_mismatch",
        _ => "internal_error",
    }
}

fn model_inspect_remedy(code: i32) -> &'static str {
    match code {
        exit_code::UNSUPPORTED => "choose a supported family (gpt2, gemma, qwen, or llama)",
        exit_code::IO_OR_INTERNAL => "verify model.safetensors or shard index and permissions",
        _ => "ensure config.json, tokenizer files, and SafeTensors headers are valid",
    }
}

fn run_remedy(code: i32) -> &'static str {
    match code {
        exit_code::BUDGET_REFUSED => "lower sequence_length, lora_rank, or adjust memory limits",
        exit_code::UNSUPPORTED => "select a gpt2 model directory and sft_lora objective",
        exit_code::NUMERIC => "lower learning_rate and inspect dataset tokens",
        exit_code::VERSION_MISMATCH => "update config and journal files to schema v1",
        _ => "verify inputs, journal integrity, and disk permissions before retrying",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

    struct TempDirGuard(PathBuf);

    impl TempDirGuard {
        fn new(label: &str) -> Self {
            let seq = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "localtune_desktop_test_{label}_{}_{}",
                std::process::id(),
                seq
            ));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir).expect("create temp test dir");
            Self(dir)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn write_safetensors(path: &Path, tensors: &BTreeMap<String, (Vec<usize>, Vec<f32>)>) {
        let mut payload = Vec::new();
        let mut parts = Vec::with_capacity(tensors.len() + 1);
        parts.push("\"__metadata__\":{\"format\":\"pt\"}".to_string());
        for (name, (shape, vals)) in tensors {
            let start = payload.len();
            for &v in vals {
                payload.extend_from_slice(&v.to_le_bytes());
            }
            let end = payload.len();
            let shape_str = shape
                .iter()
                .map(|d| d.to_string())
                .collect::<Vec<_>>()
                .join(",");
            parts.push(format!(
                "\"{name}\":{{\"dtype\":\"F32\",\"shape\":[{shape_str}],\"data_offsets\":[{start},{end}]}}"
            ));
        }
        let header = format!("{{{}}}", parts.join(","));
        let mut out = Vec::with_capacity(8 + header.len() + payload.len());
        out.extend_from_slice(&(header.len() as u64).to_le_bytes());
        out.extend_from_slice(header.as_bytes());
        out.extend_from_slice(&payload);
        fs::write(path, out).expect("write model.safetensors");
    }

    fn make_pattern(seed: u64, numel: usize, scale: f32, bias: f32) -> Vec<f32> {
        let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        (0..numel)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                let u = ((state >> 11) as f64) / ((1u64 << 53) as f64);
                bias + scale * (2.0 * u as f32 - 1.0)
            })
            .collect()
    }

    fn write_tiny_gpt2_fixture(root: &Path) -> (PathBuf, PathBuf, PathBuf) {
        let model_dir = root.join("model");
        fs::create_dir_all(&model_dir).expect("create model dir");

        let vocab = 16usize;
        let hidden = 8usize;
        let layers = 2usize;
        let heads = 2usize;
        let max_pos = 16usize;
        let inter = 4 * hidden;

        let config = format!(
            "{{\n  \"model_type\": \"gpt2\",\n  \"vocab_size\": {vocab},\n  \"n_embd\": {hidden},\n  \"n_layer\": {layers},\n  \"n_head\": {heads},\n  \"n_positions\": {max_pos},\n  \"layer_norm_epsilon\": 1e-5\n}}\n"
        );
        fs::write(model_dir.join("config.json"), config).expect("write config.json");

        let vocab_json = r#"{
  "<|endoftext|>": 0,
  "a": 1,
  "b": 2,
  "c": 3,
  "d": 4,
  "e": 5,
  "f": 6,
  "g": 7,
  "h": 8,
  "i": 9,
  "j": 10,
  "\u0120": 11,
  "ab": 12,
  "cd": 13,
  "\u0120ab": 14,
  "\u0120cd": 15
}"#;
        fs::write(model_dir.join("vocab.json"), vocab_json).expect("write vocab.json");
        fs::write(model_dir.join("merges.txt"), "#version: 0.2\na b\nc d\n")
            .expect("write merges.txt");

        let mut tensors: BTreeMap<String, (Vec<usize>, Vec<f32>)> = BTreeMap::new();
        tensors.insert(
            "wte.weight".to_string(),
            (
                vec![vocab, hidden],
                make_pattern(1, vocab * hidden, 0.1, 0.0),
            ),
        );
        tensors.insert(
            "wpe.weight".to_string(),
            (
                vec![max_pos, hidden],
                make_pattern(2, max_pos * hidden, 0.05, 0.0),
            ),
        );
        for i in 0..layers {
            let s = 100 + (i as u64) * 20;
            tensors.insert(
                format!("h.{i}.ln_1.weight"),
                (vec![hidden], make_pattern(s + 1, hidden, 0.02, 1.0)),
            );
            tensors.insert(
                format!("h.{i}.ln_1.bias"),
                (vec![hidden], make_pattern(s + 2, hidden, 0.01, 0.0)),
            );
            tensors.insert(
                format!("h.{i}.attn.c_attn.weight"),
                (
                    vec![hidden, 3 * hidden],
                    make_pattern(s + 3, hidden * 3 * hidden, 0.1, 0.0),
                ),
            );
            tensors.insert(
                format!("h.{i}.attn.c_attn.bias"),
                (vec![3 * hidden], make_pattern(s + 4, 3 * hidden, 0.01, 0.0)),
            );
            tensors.insert(
                format!("h.{i}.attn.c_proj.weight"),
                (
                    vec![hidden, hidden],
                    make_pattern(s + 5, hidden * hidden, 0.1, 0.0),
                ),
            );
            tensors.insert(
                format!("h.{i}.attn.c_proj.bias"),
                (vec![hidden], make_pattern(s + 6, hidden, 0.01, 0.0)),
            );
            tensors.insert(
                format!("h.{i}.ln_2.weight"),
                (vec![hidden], make_pattern(s + 7, hidden, 0.02, 1.0)),
            );
            tensors.insert(
                format!("h.{i}.ln_2.bias"),
                (vec![hidden], make_pattern(s + 8, hidden, 0.01, 0.0)),
            );
            tensors.insert(
                format!("h.{i}.mlp.c_fc.weight"),
                (
                    vec![hidden, inter],
                    make_pattern(s + 9, hidden * inter, 0.1, 0.0),
                ),
            );
            tensors.insert(
                format!("h.{i}.mlp.c_fc.bias"),
                (vec![inter], make_pattern(s + 10, inter, 0.01, 0.0)),
            );
            tensors.insert(
                format!("h.{i}.mlp.c_proj.weight"),
                (
                    vec![inter, hidden],
                    make_pattern(s + 11, inter * hidden, 0.1, 0.0),
                ),
            );
            tensors.insert(
                format!("h.{i}.mlp.c_proj.bias"),
                (vec![hidden], make_pattern(s + 12, hidden, 0.01, 0.0)),
            );
        }
        tensors.insert(
            "ln_f.weight".to_string(),
            (vec![hidden], make_pattern(900, hidden, 0.02, 1.0)),
        );
        tensors.insert(
            "ln_f.bias".to_string(),
            (vec![hidden], make_pattern(901, hidden, 0.01, 0.0)),
        );
        write_safetensors(&model_dir.join("model.safetensors"), &tensors);

        let data_path = root.join("sft.jsonl");
        let data = concat!(
            "{\"id\":\"r1\",\"group\":\"g1\",\"prompt\":\"ab\",\"completion\":\" cd\"}\n",
            "{\"id\":\"r2\",\"group\":\"g2\",\"prompt\":\"ef\",\"completion\":\"gh\"}\n"
        );
        fs::write(&data_path, data).expect("write sft.jsonl");

        let config_path = root.join("sft.json");
        let plan = r#"{
  "schema": "localtune.plan.v1",
  "objective": "sft_lora",
  "lora_rank": 2,
  "lora_alpha": 4.0,
  "sequence_length": 16,
  "batch_size": 1,
  "grad_accumulation_steps": 1,
  "max_memory_bytes": 536870912,
  "seed": 42
}
"#;
        fs::write(&config_path, plan).expect("write sft.json");

        (model_dir, data_path, config_path)
    }

    #[test]
    fn rejects_nonexistent_wrong_kind_traversal_symlink_and_stale_handle() {
        let root = TempDirGuard::new("selection_guards");
        let (model_dir, data_path, _) = write_tiny_gpt2_fixture(root.path());
        let svc = DesktopService::new();

        let missing = root.path().join("SECRET_MISSING_SEGMENT_4321");
        let err = svc
            .register_selection(SelectionKind::ModelDir, &missing)
            .expect_err("missing model dir must fail");
        assert_eq!(err.code, "not_found");
        assert!(!err.message.contains("SECRET_MISSING_SEGMENT_4321"));
        assert!(!err.remedy.contains("SECRET_MISSING_SEGMENT_4321"));

        let wrong_kind = svc
            .register_selection(SelectionKind::ModelDir, &data_path)
            .expect_err("file as model dir must fail");
        assert_eq!(wrong_kind.code, "invalid_selection");

        let traversal = root.path().join("ok").join("..").join("job_escape");
        let trav_err = svc
            .register_selection(SelectionKind::JobDir, &traversal)
            .expect_err("parent traversal must fail");
        assert_eq!(trav_err.code, "invalid_selection");

        let stale_err = svc
            .inspect_model_handle(SelectionHandle::new(9999), 1)
            .expect_err("unknown handle must fail");
        assert_eq!(stale_err.code, "stale_handle");

        // Exercise symlink rejection wherever OS permissions allow creating symlinks.
        let link_path = root.path().join("model_link");
        #[cfg(unix)]
        let link_created = std::os::unix::fs::symlink(&model_dir, &link_path).is_ok();
        #[cfg(windows)]
        let link_created = std::os::windows::fs::symlink_dir(&model_dir, &link_path).is_ok();
        #[cfg(not(any(unix, windows)))]
        let link_created = false;
        if link_created {
            let link_err = svc
                .register_selection(SelectionKind::ModelDir, &link_path)
                .expect_err("symlink model dir must be rejected");
            assert_eq!(link_err.code, "symlink_rejected");
        }
    }

    #[test]
    fn rejects_input_output_overlap() {
        let root = TempDirGuard::new("overlap");
        let (model_dir, data_path, config_path) = write_tiny_gpt2_fixture(root.path());
        let svc = DesktopService::new();

        let model_h = svc
            .register_selection(SelectionKind::ModelDir, &model_dir)
            .expect("register model")
            .handle;
        let data_h = svc
            .register_selection(SelectionKind::DatasetFile, &data_path)
            .expect("register data")
            .handle;
        let cfg_h = svc
            .register_selection(SelectionKind::ConfigFile, &config_path)
            .expect("register config")
            .handle;
        let nested_job_h = svc
            .register_selection(SelectionKind::JobDir, &model_dir.join("nested_job"))
            .expect("register nested job")
            .handle;

        let plan = svc
            .plan_run(
                model_h,
                Some(cfg_h),
                "sft_lora",
                16,
                2,
                4.0,
                536_870_912,
                1_073_741_824,
                67_108_864,
                1,
            )
            .expect("plan admitted");
        assert!(plan.admitted);

        let err = svc
            .start_sft_job(
                model_h,
                data_h,
                cfg_h,
                nested_job_h,
                &plan.plan_id,
                1,
                0,
                1_073_741_824,
                67_108_864,
            )
            .expect_err("nested job_dir inside model_dir must be rejected");
        assert_eq!(err.code, "path_overlap");
        assert!(!model_dir.join("nested_job").exists());

        assert!(paths_overlap(&data_path, &data_path, false));
    }

    #[test]
    fn rejects_stale_duplicate_request_ids_and_sanitizes_canary_errors() {
        let root = TempDirGuard::new("req_ids_canary");
        let (model_dir, _, _) = write_tiny_gpt2_fixture(root.path());
        let svc = DesktopService::new();

        let model_h = svc
            .register_selection(SelectionKind::ModelDir, &model_dir)
            .expect("register model")
            .handle;

        let zero_err = svc
            .inspect_model_handle(model_h, 0)
            .expect_err("zero request id must fail");
        assert_eq!(zero_err.code, "invalid_request_id");

        let ok = svc
            .inspect_model_handle(model_h, 5)
            .expect("request 5 should succeed");
        assert_eq!(ok.request_id, 5);
        assert_eq!(ok.family, "gpt2");
        assert!(ok.runnable_sft);

        assert!(svc.is_stale_reply(OperationChannel::InspectModel, 4));
        assert!(!svc.is_stale_reply(OperationChannel::InspectModel, 5));

        let dup = svc
            .inspect_model_handle(model_h, 5)
            .expect_err("duplicate request id must fail");
        assert_eq!(dup.code, "stale_request");

        let stale = svc
            .inspect_model_handle(model_h, 3)
            .expect_err("older request id must fail");
        assert_eq!(stale.code, "stale_request");

        let canary_path = root.path().join("canary.jsonl");
        fs::write(
            &canary_path,
            "{\"id\":\"a\",\"id\":\"b\",\"group\":\"g\",\"prompt\":\"SECRET_CANARY_TOKEN_9876\",\"completion\":\"ok\"}\n",
        )
        .expect("write canary jsonl");
        let data_h = svc
            .register_selection(SelectionKind::DatasetFile, &canary_path)
            .expect("register canary file")
            .handle;
        let data_err = svc
            .inspect_data_handle(data_h, "sft_lora", 1)
            .expect_err("duplicate key must fail");
        assert_eq!(data_err.message, "row 1 [DUPLICATE_KEY]");
        assert!(!data_err.message.contains("SECRET_CANARY_TOKEN_9876"));
        assert!(!data_err
            .message
            .contains(root.path().to_string_lossy().as_ref()));
    }

    #[test]
    fn plan_admit_refuse_and_stale_plan_invalidation() {
        let root = TempDirGuard::new("plan_invalidation");
        let (model_dir, data_path, config_path) = write_tiny_gpt2_fixture(root.path());
        let job_dir = root.path().join("job_plan_test");
        let svc = DesktopService::new();

        let model_h = svc
            .register_selection(SelectionKind::ModelDir, &model_dir)
            .expect("register model")
            .handle;
        let data_h = svc
            .register_selection(SelectionKind::DatasetFile, &data_path)
            .expect("register data")
            .handle;
        let cfg_h = svc
            .register_selection(SelectionKind::ConfigFile, &config_path)
            .expect("register config")
            .handle;
        let job_h = svc
            .register_selection(SelectionKind::JobDir, &job_dir)
            .expect("register job")
            .handle;

        let admitted = svc
            .plan_run(
                model_h,
                Some(cfg_h),
                "sft_lora",
                16,
                2,
                4.0,
                536_870_912,
                1_073_741_824,
                67_108_864,
                1,
            )
            .expect("plan 1");
        assert_eq!(admitted.exit_code, exit_code::OK);
        assert!(admitted.admitted);
        assert!(admitted.runnable);

        // Tight memory triggers budget refusal (exit 4) and invalidates previous plan_id.
        let refused = svc
            .plan_run(
                model_h,
                Some(cfg_h),
                "sft_lora",
                16,
                2,
                4.0,
                536_870_912,
                1024,
                67_108_864,
                2,
            )
            .expect("plan 2");
        assert_eq!(refused.exit_code, exit_code::BUDGET_REFUSED);
        assert!(!refused.admitted);
        assert!(!refused.runnable);
        assert_eq!(refused.limiting_resource, "os_headroom");
        assert_ne!(refused.plan_id, admitted.plan_id);

        let stale_err = svc
            .start_sft_job(
                model_h,
                data_h,
                cfg_h,
                job_h,
                &admitted.plan_id,
                1,
                0,
                1_073_741_824,
                67_108_864,
            )
            .expect_err("stale plan id must be refused");
        assert_eq!(stale_err.code, "stale_plan");
        assert!(!job_dir.exists());

        // Re-admit, then tamper with config file on disk; launch must refuse as stale.
        let admitted2 = svc
            .plan_run(
                model_h,
                Some(cfg_h),
                "sft_lora",
                16,
                2,
                4.0,
                536_870_912,
                1_073_741_824,
                67_108_864,
                3,
            )
            .expect("plan 3");
        assert!(admitted2.admitted);
        let modified = fs::read_to_string(&config_path)
            .expect("read config")
            .replace("\"seed\": 42", "\"seed\": 43");
        fs::write(&config_path, modified).expect("update config");

        let tampered_err = svc
            .start_sft_job(
                model_h,
                data_h,
                cfg_h,
                job_h,
                &admitted2.plan_id,
                1,
                0,
                1_073_741_824,
                67_108_864,
            )
            .expect_err("modified config must invalidate plan");
        assert_eq!(tampered_err.code, "stale_plan");
        assert!(!job_dir.exists());

        // Registering another model clears latest_plan.
        let _ = svc
            .register_selection(SelectionKind::ModelDir, &model_dir)
            .expect("re-register model");
        let cleared_err = svc
            .start_sft_job(
                model_h,
                data_h,
                cfg_h,
                job_h,
                &admitted2.plan_id,
                1,
                0,
                1_073_741_824,
                67_108_864,
            )
            .expect_err("re-registered model must invalidate plan");
        assert_eq!(cleared_err.code, "stale_plan");
    }

    #[test]
    fn single_writer_guard_blocks_concurrent_start() {
        let root = TempDirGuard::new("writer_guard");
        let (model_dir, data_path, config_path) = write_tiny_gpt2_fixture(root.path());
        let job_dir = root.path().join("job_busy");
        let svc = DesktopService::new();

        let model_h = svc
            .register_selection(SelectionKind::ModelDir, &model_dir)
            .expect("model")
            .handle;
        let data_h = svc
            .register_selection(SelectionKind::DatasetFile, &data_path)
            .expect("data")
            .handle;
        let cfg_h = svc
            .register_selection(SelectionKind::ConfigFile, &config_path)
            .expect("cfg")
            .handle;
        let job_h = svc
            .register_selection(SelectionKind::JobDir, &job_dir)
            .expect("job")
            .handle;

        let plan = svc
            .plan_run(
                model_h,
                Some(cfg_h),
                "sft_lora",
                16,
                2,
                4.0,
                536_870_912,
                1_073_741_824,
                67_108_864,
                1,
            )
            .expect("plan");
        assert!(plan.admitted);

        let writer = svc.acquire_writer(Some(1)).expect("first writer lock");
        let dup_err = svc
            .start_sft_job(
                model_h,
                data_h,
                cfg_h,
                job_h,
                &plan.plan_id,
                1,
                0,
                1_073_741_824,
                67_108_864,
            )
            .expect_err("second writer must be rejected");
        assert_eq!(dup_err.code, "job_already_running");
        writer.finish();

        let started = svc
            .start_sft_job(
                model_h,
                data_h,
                cfg_h,
                job_h,
                &plan.plan_id,
                1,
                0,
                1_073_741_824,
                67_108_864,
            )
            .expect("start succeeds after writer releases");
        assert_eq!(started.generation, 1);
    }

    #[test]
    fn end_to_end_gpt2_pause_resume_verify_eval_rollback_and_delete() {
        let root = TempDirGuard::new("e2e_lifecycle");
        let (model_dir, data_path, config_path) = write_tiny_gpt2_fixture(root.path());
        let job_dir = root.path().join("job_e2e");
        let svc = DesktopService::new();

        let model_h = svc
            .register_selection(SelectionKind::ModelDir, &model_dir)
            .expect("register model")
            .handle;
        let data_h = svc
            .register_selection(SelectionKind::DatasetFile, &data_path)
            .expect("register data")
            .handle;
        let cfg_h = svc
            .register_selection(SelectionKind::ConfigFile, &config_path)
            .expect("register config")
            .handle;
        let job_h = svc
            .register_selection(SelectionKind::JobDir, &job_dir)
            .expect("register job")
            .handle;

        let plan = svc
            .plan_run(
                model_h,
                Some(cfg_h),
                "sft_lora",
                16,
                2,
                4.0,
                536_870_912,
                1_073_741_824,
                67_108_864,
                1,
            )
            .expect("plan admitted");
        assert!(plan.admitted);
        assert!(plan.runnable);

        let paused = svc
            .start_sft_job(
                model_h,
                data_h,
                cfg_h,
                job_h,
                &plan.plan_id,
                2,
                1,
                1_073_741_824,
                67_108_864,
            )
            .expect("start paused");
        assert_eq!(paused.generation, 1);
        assert_eq!(paused.global_step, 1);
        assert_eq!(paused.lifecycle, "paused");

        let resumed = svc
            .resume_sft_job(
                model_h,
                data_h,
                cfg_h,
                job_h,
                &plan.plan_id,
                1,
                0,
                1_073_741_824,
                67_108_864,
            )
            .expect("resume to completion");
        assert_eq!(resumed.generation, 2);
        assert_eq!(resumed.global_step, 2);
        assert_eq!(resumed.lifecycle, "candidate");
        assert_eq!(resumed.previous_active_generation, 1);
        assert_eq!(resumed.frozen_base_digest, paused.frozen_base_digest);

        let verified = svc.verify_job_handle(job_h).expect("verify journal");
        assert_eq!(verified.generation, 2);
        assert_eq!(verified.state_sha256, resumed.state_sha256);
        assert_eq!(verified.orphan_staging_dirs, 0);

        let evaluated = svc
            .evaluate_job_handle(model_h, data_h, job_h)
            .expect("evaluate generation");
        assert!(evaluated.eval_loss.is_some_and(|v| v.is_finite()));
        assert_eq!(evaluated.state_sha256, resumed.state_sha256);
        assert_eq!(evaluated.frozen_base_digest, resumed.frozen_base_digest);

        let rolled_back = svc.rollback_generation(job_h).expect("rollback to gen 1");
        assert_eq!(rolled_back.generation, 1);
        assert_eq!(rolled_back.previous_active_generation, 0);

        let refused_del = svc
            .delete_synthetic_job(job_h, false)
            .expect_err("unconfirmed deletion must fail");
        assert_eq!(refused_del.code, "confirmation_required");
        assert!(job_dir.exists());

        let deleted = svc
            .delete_synthetic_job(job_h, true)
            .expect("confirmed deletion succeeds");
        assert_eq!(deleted.action, "delete");
        assert!(!job_dir.exists());

        let snap = svc.latest_snapshot();
        assert_eq!(snap.state, "deleted");
        assert_eq!(snap.generation, 0);

        let after_del = svc
            .verify_job_handle(job_h)
            .expect_err("deleted handle must be stale");
        assert_eq!(after_del.code, "stale_handle");
    }

    #[test]
    fn pause_and_cancel_refuse_cleanly_when_no_job_is_running() {
        let svc = DesktopService::new();
        let pause_err = svc.request_pause().expect_err("idle pause must refuse");
        assert_eq!(pause_err.code, "no_active_job");
        let cancel_err = svc.request_cancel().expect_err("idle cancel must refuse");
        assert_eq!(cancel_err.code, "no_active_job");
    }
}
