// SPDX-License-Identifier: Apache-2.0
//! Tauri v2 IPC command bridge exposing [`DesktopService`] to the React frontend.
//!
//! Compiled strictly behind `--features tauri-host`. Raw filesystem paths are
//! obtained solely via native OS open dialogs and never cross IPC back to JS.

#![forbid(unsafe_code)]

use std::sync::Arc;

use tauri::async_runtime::spawn_blocking;
use tauri::{AppHandle, State};
use tauri_plugin_dialog::DialogExt;

use crate::service::DesktopService;
use crate::types::{
    BenchView, DataInspectView, DesktopCapabilities, DesktopError, HostSummary, JobSnapshot,
    ModelInspectView, PlanRequest, PlanView, RunActionResult, SelectionHandle, SelectionKind,
    SelectionSummary,
};

type SharedService = Arc<DesktopService>;

fn internal_task_err() -> DesktopError {
    DesktopError::new(
        "worker_panic",
        localtune_edge::exit_code::IO_OR_INTERNAL,
        "background desktop operation exited unexpectedly",
        "retry the action after verifying local inputs",
    )
}

async fn run_blocking<T, F>(work: F) -> Result<T, DesktopError>
where
    T: Send + 'static,
    F: FnOnce() -> Result<T, DesktopError> + Send + 'static,
{
    spawn_blocking(work)
        .await
        .map_err(|_| internal_task_err())?
}

#[tauri::command]
fn get_capabilities(state: State<'_, SharedService>) -> DesktopCapabilities {
    state.capabilities()
}

#[tauri::command]
async fn probe_host(state: State<'_, SharedService>) -> Result<HostSummary, DesktopError> {
    let svc = Arc::clone(state.inner());
    run_blocking(move || Ok(svc.probe_host_summary())).await
}

#[tauri::command]
async fn pick_selection(
    app: AppHandle,
    state: State<'_, SharedService>,
    kind: SelectionKind,
) -> Result<Option<SelectionSummary>, DesktopError> {
    let svc = Arc::clone(state.inner());
    run_blocking(move || {
        let dialog = app.dialog().file();
        let picked = match kind {
            SelectionKind::ModelDir | SelectionKind::JobDir => dialog.blocking_pick_folder(),
            SelectionKind::DatasetFile => dialog
                .add_filter("JSONL dataset", &["jsonl"])
                .blocking_pick_file(),
            SelectionKind::ConfigFile => dialog
                .add_filter("Plan config", &["json"])
                .blocking_pick_file(),
        };
        let Some(file_path) = picked else {
            return Ok(None);
        };
        let path = file_path.into_path().map_err(|_| {
            DesktopError::new(
                "invalid_selection",
                localtune_edge::exit_code::DATA_OR_ARG,
                "selected item is not a local filesystem path",
                "choose a local directory or file on disk",
            )
        })?;
        let summary = svc.register_selection(kind, &path)?;
        Ok(Some(summary))
    })
    .await
}

#[tauri::command]
async fn inspect_model(
    state: State<'_, SharedService>,
    handle: SelectionHandle,
    request_id: u64,
) -> Result<ModelInspectView, DesktopError> {
    let svc = Arc::clone(state.inner());
    run_blocking(move || svc.inspect_model_handle(handle, request_id)).await
}

#[tauri::command]
async fn inspect_data(
    state: State<'_, SharedService>,
    handle: SelectionHandle,
    objective: String,
    request_id: u64,
) -> Result<DataInspectView, DesktopError> {
    let svc = Arc::clone(state.inner());
    run_blocking(move || svc.inspect_data_handle(handle, &objective, request_id)).await
}

#[tauri::command]
async fn plan_run(
    state: State<'_, SharedService>,
    request: PlanRequest,
) -> Result<PlanView, DesktopError> {
    let svc = Arc::clone(state.inner());
    run_blocking(move || svc.plan_run_request(&request)).await
}

#[tauri::command]
async fn start_sft_job(
    state: State<'_, SharedService>,
    model_handle: SelectionHandle,
    data_handle: SelectionHandle,
    config_handle: SelectionHandle,
    job_handle: SelectionHandle,
    expected_plan_id: String,
    max_updates: u64,
    pause_after_update: u64,
    available_memory_bytes_str: String,
    available_disk_bytes_str: String,
) -> Result<RunActionResult, DesktopError> {
    let svc = Arc::clone(state.inner());
    run_blocking(move || {
        let avail_mem = parse_u64_ipc(&available_memory_bytes_str, "available_memory_bytes_str")?;
        let avail_disk = parse_u64_ipc(&available_disk_bytes_str, "available_disk_bytes_str")?;
        svc.start_sft_job(
            model_handle,
            data_handle,
            config_handle,
            job_handle,
            &expected_plan_id,
            max_updates,
            pause_after_update,
            avail_mem,
            avail_disk,
        )
    })
    .await
}

#[tauri::command]
async fn resume_sft_job(
    state: State<'_, SharedService>,
    model_handle: SelectionHandle,
    data_handle: SelectionHandle,
    config_handle: SelectionHandle,
    job_handle: SelectionHandle,
    expected_plan_id: String,
    max_updates: u64,
    pause_after_update: u64,
    available_memory_bytes_str: String,
    available_disk_bytes_str: String,
) -> Result<RunActionResult, DesktopError> {
    let svc = Arc::clone(state.inner());
    run_blocking(move || {
        let avail_mem = parse_u64_ipc(&available_memory_bytes_str, "available_memory_bytes_str")?;
        let avail_disk = parse_u64_ipc(&available_disk_bytes_str, "available_disk_bytes_str")?;
        svc.resume_sft_job(
            model_handle,
            data_handle,
            config_handle,
            job_handle,
            &expected_plan_id,
            max_updates,
            pause_after_update,
            avail_mem,
            avail_disk,
        )
    })
    .await
}

#[tauri::command]
async fn verify_job(
    state: State<'_, SharedService>,
    job_handle: SelectionHandle,
) -> Result<RunActionResult, DesktopError> {
    let svc = Arc::clone(state.inner());
    run_blocking(move || svc.verify_job_handle(job_handle)).await
}

#[tauri::command]
async fn evaluate_job(
    state: State<'_, SharedService>,
    model_handle: SelectionHandle,
    data_handle: SelectionHandle,
    job_handle: SelectionHandle,
) -> Result<RunActionResult, DesktopError> {
    let svc = Arc::clone(state.inner());
    run_blocking(move || svc.evaluate_job_handle(model_handle, data_handle, job_handle)).await
}

#[tauri::command]
async fn activate_generation(
    state: State<'_, SharedService>,
    job_handle: SelectionHandle,
    generation: u64,
) -> Result<RunActionResult, DesktopError> {
    let svc = Arc::clone(state.inner());
    run_blocking(move || svc.activate_generation(job_handle, generation)).await
}

#[tauri::command]
async fn rollback_generation(
    state: State<'_, SharedService>,
    job_handle: SelectionHandle,
) -> Result<RunActionResult, DesktopError> {
    let svc = Arc::clone(state.inner());
    run_blocking(move || svc.rollback_generation(job_handle)).await
}

#[tauri::command]
async fn delete_synthetic_job(
    state: State<'_, SharedService>,
    job_handle: SelectionHandle,
    confirm_synthetic: bool,
) -> Result<RunActionResult, DesktopError> {
    let svc = Arc::clone(state.inner());
    run_blocking(move || svc.delete_synthetic_job(job_handle, confirm_synthetic)).await
}

#[tauri::command]
async fn run_bench(
    state: State<'_, SharedService>,
    model_handle: SelectionHandle,
    seq_len: usize,
    lora_rank: usize,
    lora_alpha: f32,
    warmup_iters: usize,
    measure_iters: usize,
    check_journal: bool,
) -> Result<BenchView, DesktopError> {
    let svc = Arc::clone(state.inner());
    run_blocking(move || {
        svc.run_bench_handle(
            model_handle,
            seq_len,
            lora_rank,
            lora_alpha,
            warmup_iters,
            measure_iters,
            check_journal,
        )
    })
    .await
}

#[tauri::command]
fn get_memory_matrix(state: State<'_, SharedService>, streamed: bool) -> String {
    state.memory_matrix(streamed)
}

#[tauri::command]
fn get_latest_snapshot(state: State<'_, SharedService>) -> JobSnapshot {
    state.latest_snapshot()
}

#[tauri::command]
fn request_pause(state: State<'_, SharedService>) -> Result<JobSnapshot, DesktopError> {
    state.request_pause()
}

#[tauri::command]
fn request_cancel(state: State<'_, SharedService>) -> Result<JobSnapshot, DesktopError> {
    state.request_cancel()
}

fn parse_u64_ipc(raw: &str, field: &str) -> Result<u64, DesktopError> {
    raw.trim().parse::<u64>().map_err(|_| {
        DesktopError::new(
            "invalid_argument",
            localtune_edge::exit_code::DATA_OR_ARG,
            format!("field '{field}' must be an unsigned decimal integer string"),
            "supply a non-negative integer string",
        )
    })
}

/// Launch the hardened Tauri v2 desktop window with least-privilege IPC commands.
pub fn run() {
    let service: SharedService = Arc::new(DesktopService::new());
    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .manage(service)
        .invoke_handler(tauri::generate_handler![
            get_capabilities,
            probe_host,
            pick_selection,
            inspect_model,
            inspect_data,
            plan_run,
            start_sft_job,
            resume_sft_job,
            verify_job,
            evaluate_job,
            activate_generation,
            rollback_generation,
            delete_synthetic_job,
            run_bench,
            get_memory_matrix,
            get_latest_snapshot,
            request_pause,
            request_cancel,
        ])
        .run(tauri::generate_context!())
        .expect("error while running LocalTune desktop host");
}
