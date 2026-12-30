// SPDX-License-Identifier: Apache-2.0
/**
 * Exact TypeScript mirror of `desktop/src-tauri/src/types.rs`.
 * Raw filesystem paths stay strictly inside Rust behind opaque numeric
 * `SelectionHandle` values. Byte counts that can exceed `Number.MAX_SAFE_INTEGER`
 * are encoded losslessly as decimal `*_bytes_str` strings alongside optional
 * `*_bytes_safe` numeric summaries.
 */

export type SelectionHandle = number;

export type SelectionKind =
  | "model_dir"
  | "dataset_file"
  | "config_file"
  | "job_dir";

export type ObjectiveId = "sft_lora" | "dpo_lora" | "kto_lora";

export interface DesktopError {
  code: string;
  exit_code: number;
  message: string;
  remedy: string;
}

export interface DesktopCapabilities {
  schema: string;
  version: string;
  abi_version: number;
  backend: string;
  inspectable_model_families: string[];
  runnable_model_families: string[];
  inspectable_objectives: string[];
  runnable_objectives: string[];
  tauri_host_enabled: boolean;
  offline_only: boolean;
  native_ffi_enabled: boolean;
  synthetic_delete_only: boolean;
}

export interface HostSummary {
  os: string;
  arch: string;
  logical_cpus: number;
  total_memory_bytes_str: string;
  total_memory_bytes_safe: number | null;
  available_memory_bytes_str: string;
  available_memory_bytes_safe: number | null;
  available_disk_bytes_str: string;
  available_disk_bytes_safe: number | null;
  device_class: string;
  recommended_max_seq_len: number;
}

export interface SelectionSummary {
  handle: SelectionHandle;
  kind: SelectionKind;
  display_name: string;
  is_dir: boolean;
  exists: boolean;
  size_bytes_str: string;
  size_bytes_safe: number | null;
}

export interface ModelInspectView {
  request_id: number;
  handle: SelectionHandle;
  display_name: string;
  model_type: string;
  family: string;
  runnable_sft: boolean;
  tie_word_embeddings: boolean;
  has_tokenizer_json: boolean;
  has_vocab_merges: boolean;
  has_sharded_index: boolean;
  has_single_safetensors: boolean;
  hidden_size: number;
  num_hidden_layers: number;
  num_attention_heads: number;
  num_key_value_heads: number;
  vocab_size: number;
  max_position_embeddings: number;
  shard_count: number;
  tensor_count: number;
  total_tensor_bytes_str: string;
  total_tensor_bytes_safe: number | null;
  estimated_fp32_bytes_str: string;
  estimated_fp32_bytes_safe: number | null;
  dtypes: string[];
  fingerprint: string;
}

export interface DataInspectView {
  request_id: number;
  handle: SelectionHandle;
  display_name: string;
  objective: string;
  file_bytes_str: string;
  file_bytes_safe: number | null;
  total_lines: number;
  rows: number;
  empty_lines: number;
  unique_ids: number;
  unique_groups: number;
  max_line_bytes: number;
}

export interface PlanRequest {
  model_handle: SelectionHandle;
  config_handle: SelectionHandle | null;
  objective: string;
  sequence_length: number;
  lora_rank: number;
  lora_alpha: number;
  mem_cap_bytes_str: string;
  available_memory_bytes_str: string;
  available_disk_bytes_str: string;
  request_id: number;
}

export interface StageBreakdownView {
  base_weights_bytes_str: string;
  base_weights_bytes_safe: number | null;
  lora_state_bytes_str: string;
  lora_state_bytes_safe: number | null;
  activation_bytes_str: string;
  activation_bytes_safe: number | null;
  logits_scratch_bytes_str: string;
  logits_scratch_bytes_safe: number | null;
  reference_bytes_str: string;
  reference_bytes_safe: number | null;
  workspace_bytes_str: string;
  workspace_bytes_safe: number | null;
  cold_load_peak_bytes_str: string;
  cold_load_peak_bytes_safe: number | null;
  train_step_peak_bytes_str: string;
  train_step_peak_bytes_safe: number | null;
  checkpoint_disk_bytes_str: string;
  checkpoint_disk_bytes_safe: number | null;
  os_reserve_bytes_str: string;
  os_reserve_bytes_safe: number | null;
  effective_limit_bytes_str: string;
  effective_limit_bytes_safe: number | null;
  predicted_peak_bytes_str: string;
  predicted_peak_bytes_safe: number | null;
}

export interface PlanView {
  request_id: number;
  plan_id: string;
  exit_code: number;
  admitted: boolean;
  runnable: boolean;
  limiting_resource: string;
  reason: string;
  alternative: string;
  objective: string;
  model_family: string;
  model_fingerprint: string;
  stages: StageBreakdownView;
  available_memory_bytes_str: string;
  available_memory_bytes_safe: number | null;
  available_disk_bytes_str: string;
  available_disk_bytes_safe: number | null;
}

export interface JobSnapshot {
  job_id: number;
  sequence: number;
  state: string;
  generation: number;
  previous_active_generation: number;
  global_step: number;
  total_steps: number | null;
  last_loss: number | null;
  eval_loss: number | null;
  lifecycle: string;
  state_sha256: string;
  frozen_base_digest: string;
  model_fingerprint: string;
  backend: string;
  warning: string | null;
  recent_losses: number[];
}

export interface RunActionResult {
  action: string;
  exit_code: number;
  objective: string;
  lifecycle: string;
  generation: number;
  previous_active_generation: number;
  global_step: number;
  final_loss: number | null;
  eval_loss: number | null;
  model_fingerprint: string;
  frozen_base_digest: string;
  state_sha256: string;
  state_bytes_str: string;
  state_bytes_safe: number | null;
  orphan_staging_dirs: number;
  backend: string;
  snapshot: JobSnapshot;
}

export interface StepStatsView {
  min: number;
  p50: number;
  p95: number;
  max: number;
  mean: number;
}

export interface BenchView {
  schema: string;
  backend: string;
  synthetic_disclaimer: string;
  model_label: string;
  family: string;
  seq_len: number;
  lora_rank: number;
  lora_alpha: number;
  warmup_iters: number;
  measure_iters: number;
  cold_inspect_ms: number;
  cold_load_ms: number;
  trainable_tensors: number;
  trainable_params: number;
  final_loss: number;
  step_ms: StepStatsView;
  tokens_per_sec: number;
  journal_checked: boolean;
  journal_ok: boolean;
  journal_state_bytes_str: string;
  journal_state_bytes_safe: number | null;
  raw_json: string;
}

export interface MemoryMatrixRow {
  tier: string;
  family: string;
  objective: string;
  admitted: boolean;
  limiting_resource: string;
  predicted_peak_bytes: number | string;
  checkpoint_disk_bytes: number | string;
}

export interface MemoryMatrixView {
  schema: string;
  synthetic_model_disclaimer: string;
  streamed: boolean;
  rows: MemoryMatrixRow[];
}

export type IpcResult<T> =
  | { ok: true; data: T }
  | { ok: false; error: DesktopError };

export type DestinationId =
  | "new-run"
  | "runs"
  | "adapters"
  | "benchmarks"
  | "privacy";
