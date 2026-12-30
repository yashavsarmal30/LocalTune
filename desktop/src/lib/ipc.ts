// SPDX-License-Identifier: Apache-2.0
/**
 * Typed IPC bridge matching `desktop/src-tauri/src/tauri_host.rs` exactly.
 * Detects `window.__TAURI_INTERNALS__` at call time. Outside Tauri (for example
 * in a plain browser preview), every command returns an honest
 * `tauri_unavailable` error — never fabricated mock metrics or synthetic runs.
 *
 * Native file/folder picking runs inside Rust via `pick_selection` so raw
 * absolute paths never cross IPC into JavaScript.
 */

import { invoke } from "@tauri-apps/api/core";
import type {
  BenchView,
  DataInspectView,
  DesktopCapabilities,
  DesktopError,
  HostSummary,
  IpcResult,
  JobSnapshot,
  MemoryMatrixRow,
  MemoryMatrixView,
  ModelInspectView,
  ObjectiveId,
  PlanRequest,
  PlanView,
  RunActionResult,
  SelectionHandle,
  SelectionKind,
  SelectionSummary,
} from "@/lib/types";

export const TAURI_UNAVAILABLE_ERROR: DesktopError = {
  code: "tauri_unavailable",
  exit_code: 3,
  message:
    "Desktop host IPC is unavailable in this window (running outside Tauri v2).",
  remedy:
    "Launch the built LocalTune Tauri desktop binary (`cargo tauri dev` or packaged app) to inspect local files and run training.",
};

export function isTauriAvailable(): boolean {
  return (
    typeof window !== "undefined" &&
    typeof window.__TAURI_INTERNALS__ !== "undefined" &&
    window.__TAURI_INTERNALS__ !== null
  );
}

function isDesktopError(value: unknown): value is DesktopError {
  if (typeof value !== "object" || value === null) {
    return false;
  }
  const v = value as Record<string, unknown>;
  return (
    typeof v.code === "string" &&
    typeof v.exit_code === "number" &&
    typeof v.message === "string" &&
    typeof v.remedy === "string"
  );
}

function normalizeError(err: unknown): DesktopError {
  if (isDesktopError(err)) {
    return err;
  }
  if (typeof err === "string") {
    try {
      const parsed: unknown = JSON.parse(err);
      if (isDesktopError(parsed)) {
        return parsed;
      }
    } catch {
      // Fall through to plain sanitized string message.
    }
    return {
      code: "ipc_error",
      exit_code: 5,
      message: err,
      remedy: "Check local selection state and retry the operation.",
    };
  }
  if (err instanceof Error) {
    return {
      code: "ipc_error",
      exit_code: 5,
      message: err.message || "Unexpected desktop IPC error.",
      remedy: "Check local selection state and retry the operation.",
    };
  }
  return {
    code: "ipc_error",
    exit_code: 5,
    message: "Unexpected desktop IPC error.",
    remedy: "Retry the action or restart the desktop application.",
  };
}

async function callCommand<T>(
  command: string,
  args?: Record<string, unknown>
): Promise<IpcResult<T>> {
  if (!isTauriAvailable()) {
    return { ok: false, error: TAURI_UNAVAILABLE_ERROR };
  }
  try {
    const data = await invoke<T>(command, args);
    return { ok: true, data };
  } catch (err) {
    return { ok: false, error: normalizeError(err) };
  }
}

export async function getCapabilities(): Promise<
  IpcResult<DesktopCapabilities>
> {
  return callCommand<DesktopCapabilities>("get_capabilities");
}

export async function probeHost(): Promise<IpcResult<HostSummary>> {
  return callCommand<HostSummary>("probe_host");
}

export async function pickSelection(
  kind: SelectionKind
): Promise<IpcResult<SelectionSummary | null>> {
  return callCommand<SelectionSummary | null>("pick_selection", { kind });
}

export async function inspectModel(
  handle: SelectionHandle,
  requestId: number
): Promise<IpcResult<ModelInspectView>> {
  return callCommand<ModelInspectView>("inspect_model", {
    handle,
    requestId,
  });
}

export async function inspectData(
  handle: SelectionHandle,
  objective: ObjectiveId,
  requestId: number
): Promise<IpcResult<DataInspectView>> {
  return callCommand<DataInspectView>("inspect_data", {
    handle,
    objective,
    requestId,
  });
}

export async function planRun(
  request: PlanRequest
): Promise<IpcResult<PlanView>> {
  return callCommand<PlanView>("plan_run", { request });
}

export interface JobRunParams {
  modelHandle: SelectionHandle;
  dataHandle: SelectionHandle;
  configHandle: SelectionHandle;
  jobHandle: SelectionHandle;
  expectedPlanId: string;
  maxUpdates: number;
  pauseAfterUpdate: number;
  availableMemoryBytesStr: string;
  availableDiskBytesStr: string;
}

export async function startSftJob(
  params: JobRunParams
): Promise<IpcResult<RunActionResult>> {
  return callCommand<RunActionResult>("start_sft_job", {
    modelHandle: params.modelHandle,
    dataHandle: params.dataHandle,
    configHandle: params.configHandle,
    jobHandle: params.jobHandle,
    expectedPlanId: params.expectedPlanId,
    maxUpdates: params.maxUpdates,
    pauseAfterUpdate: params.pauseAfterUpdate,
    availableMemoryBytesStr: params.availableMemoryBytesStr,
    availableDiskBytesStr: params.availableDiskBytesStr,
  });
}

export async function resumeSftJob(
  params: JobRunParams
): Promise<IpcResult<RunActionResult>> {
  return callCommand<RunActionResult>("resume_sft_job", {
    modelHandle: params.modelHandle,
    dataHandle: params.dataHandle,
    configHandle: params.configHandle,
    jobHandle: params.jobHandle,
    expectedPlanId: params.expectedPlanId,
    maxUpdates: params.maxUpdates,
    pauseAfterUpdate: params.pauseAfterUpdate,
    availableMemoryBytesStr: params.availableMemoryBytesStr,
    availableDiskBytesStr: params.availableDiskBytesStr,
  });
}

export async function verifyJob(
  jobHandle: SelectionHandle
): Promise<IpcResult<RunActionResult>> {
  return callCommand<RunActionResult>("verify_job", { jobHandle });
}

export async function evaluateJob(
  modelHandle: SelectionHandle,
  dataHandle: SelectionHandle,
  jobHandle: SelectionHandle
): Promise<IpcResult<RunActionResult>> {
  return callCommand<RunActionResult>("evaluate_job", {
    modelHandle,
    dataHandle,
    jobHandle,
  });
}

export async function activateGeneration(
  jobHandle: SelectionHandle,
  generation: number
): Promise<IpcResult<RunActionResult>> {
  return callCommand<RunActionResult>("activate_generation", {
    jobHandle,
    generation,
  });
}

export async function rollbackGeneration(
  jobHandle: SelectionHandle
): Promise<IpcResult<RunActionResult>> {
  return callCommand<RunActionResult>("rollback_generation", { jobHandle });
}

export async function deleteSyntheticJob(
  jobHandle: SelectionHandle,
  confirmSynthetic: boolean
): Promise<IpcResult<RunActionResult>> {
  return callCommand<RunActionResult>("delete_synthetic_job", {
    jobHandle,
    confirmSynthetic,
  });
}

export interface RunBenchParams {
  modelHandle: SelectionHandle;
  seqLen: number;
  loraRank: number;
  loraAlpha: number;
  warmupIters: number;
  measureIters: number;
  checkJournal: boolean;
}

export async function runBench(
  params: RunBenchParams
): Promise<IpcResult<BenchView>> {
  return callCommand<BenchView>("run_bench", {
    modelHandle: params.modelHandle,
    seqLen: params.seqLen,
    loraRank: params.loraRank,
    loraAlpha: params.loraAlpha,
    warmupIters: params.warmupIters,
    measureIters: params.measureIters,
    checkJournal: params.checkJournal,
  });
}

function isMemoryMatrixRow(value: unknown): value is MemoryMatrixRow {
  if (typeof value !== "object" || value === null) {
    return false;
  }
  const r = value as Record<string, unknown>;
  return (
    typeof r.tier === "string" &&
    typeof r.family === "string" &&
    typeof r.objective === "string" &&
    typeof r.admitted === "boolean" &&
    typeof r.limiting_resource === "string" &&
    (typeof r.predicted_peak_bytes === "number" ||
      typeof r.predicted_peak_bytes === "string") &&
    (typeof r.checkpoint_disk_bytes === "number" ||
      typeof r.checkpoint_disk_bytes === "string")
  );
}

export async function getMemoryMatrix(
  streamed: boolean
): Promise<IpcResult<MemoryMatrixView>> {
  const rawRes = await callCommand<string>("get_memory_matrix", { streamed });
  if (!rawRes.ok) {
    return rawRes;
  }
  try {
    const parsed: unknown = JSON.parse(rawRes.data);
    if (typeof parsed !== "object" || parsed === null) {
      return {
        ok: false,
        error: {
          code: "invalid_response",
          exit_code: 5,
          message: "Memory matrix JSON payload was not an object.",
          remedy: "Rebuild desktop host and frontend from the same revision.",
        },
      };
    }
    const obj = parsed as Record<string, unknown>;
    const rows = Array.isArray(obj.rows) ? obj.rows.filter(isMemoryMatrixRow) : [];
    return {
      ok: true,
      data: {
        schema:
          typeof obj.schema === "string"
            ? obj.schema
            : "localtune.memory_matrix.v1",
        synthetic_model_disclaimer:
          typeof obj.synthetic_model_disclaimer === "string"
            ? obj.synthetic_model_disclaimer
            : "Synthetic planning estimates only; not real device RSS measurements.",
        streamed: Boolean(obj.streamed),
        rows,
      },
    };
  } catch {
    return {
      ok: false,
      error: {
        code: "invalid_response",
        exit_code: 5,
        message: "Failed to parse memory matrix JSON from desktop host.",
        remedy: "Retry the sweep or check host compatibility.",
      },
    };
  }
}

export async function getLatestSnapshot(): Promise<IpcResult<JobSnapshot>> {
  return callCommand<JobSnapshot>("get_latest_snapshot");
}

export async function requestPause(): Promise<IpcResult<JobSnapshot>> {
  return callCommand<JobSnapshot>("request_pause");
}

export async function requestCancel(): Promise<IpcResult<JobSnapshot>> {
  return callCommand<JobSnapshot>("request_cancel");
}
