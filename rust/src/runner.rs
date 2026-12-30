// SPDX-License-Identifier: Apache-2.0
//! Pure-Rust CPU SFT LoRA job runner integrating inspection, admission budgeting,
//! tokenization, GPT-2 autodiff training, and crash-safe checkpoint journaling.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

use crate::budget::{evaluate_budget, BudgetRequest};
use crate::exit_code;
use crate::gpt2::{Gpt2Model, LoraConfig};
use crate::inspector::inspect_model_dir;
use crate::journal::{verify_journal_dir, CheckpointJournal, JournalGeneration};
use crate::json_lite::{parse_json_strict, JsonValue};
use crate::jsonl::{validate_jsonl_file, DataObjective};
use crate::optim::{Adam, AdamConfig};
use crate::tokenizer::BpeTokenizer;

const PLAN_SCHEMA: &str = "localtune.plan.v1";
const JOURNAL_SCHEMA: &str = "localtune.journal.v1";
const BACKEND_RUST_CPU: &str = "rust-cpu";
const MAX_PLAN_BYTES: u64 = 1024 * 1024;
const MAX_DATA_FILE_BYTES: u64 = 64 * 1024 * 1024;
const MAX_DATA_LINE_BYTES: usize = 256 * 1024;
const DEFAULT_EVAL_SEQ_LEN: usize = 32;

/// Input paths and runtime budgets for a pure-Rust SFT LoRA training or resume run.
#[derive(Debug, Clone)]
pub struct RunConfig {
    /// Local model directory containing `config.json`, tokenizer files, and SafeTensors weights.
    pub model_dir: PathBuf,
    /// Path to a strict JSONL v1 SFT dataset.
    pub data_path: PathBuf,
    /// Path to a `localtune.plan.v1` JSON configuration file.
    pub config_path: PathBuf,
    /// Durable journal directory storing `CURRENT` and `gen-<N>/`.
    pub job_dir: PathBuf,
    /// Maximum optimizer updates to execute during this invocation (`>= 1`).
    pub max_updates: u64,
    /// Pause and commit after this many updates in this invocation (`0` disables early pause).
    pub pause_after_update: u64,
    /// Observed host available memory in bytes (`0` relies on config `max_memory_bytes`).
    pub available_memory_bytes: u64,
    /// Observed host available disk space in bytes (`0` skips free-disk enforcement).
    pub available_disk_bytes: u64,
}

/// Cooperative cross-thread step-boundary pause/cancel flags for [`run_sft_job_with_control`].
#[derive(Debug, Default)]
pub struct RunControl {
    pause_requested: AtomicBool,
    cancel_requested: AtomicBool,
}

impl RunControl {
    /// Create a fresh control handle with neither flag set.
    pub fn new() -> Self {
        Self::default()
    }

    /// Request a clean pause and durable checkpoint commit at the next step boundary.
    pub fn request_pause(&self) {
        self.pause_requested.store(true, Ordering::Release);
    }

    /// Request cooperative cancellation at the next step boundary without mutating `CURRENT`.
    pub fn request_cancel(&self) {
        self.cancel_requested.store(true, Ordering::Release);
    }

    /// Return whether pause has been requested.
    pub fn is_pause_requested(&self) -> bool {
        self.pause_requested.load(Ordering::Acquire)
    }

    /// Return whether cancellation has been requested.
    pub fn is_cancel_requested(&self) -> bool {
        self.cancel_requested.load(Ordering::Acquire)
    }
}

/// Summary returned after training, resume, or read-only evaluation on the pure-Rust engine.
#[derive(Debug, Clone)]
pub struct RunSummary {
    /// Training objective identifier (e.g. `"sft_lora"`).
    pub objective: String,
    /// Generation lifecycle state (`"paused"`, `"candidate"`, or `"active"`).
    pub lifecycle: String,
    /// Checkpoint generation ID referenced by this summary.
    pub generation: u64,
    /// Total completed optimizer steps recorded in the generation.
    pub global_step: u64,
    /// Adam bias-correction step counter recorded in the generation.
    pub adam_step: u64,
    /// Final training loss from the latest optimizer step (or recorded generation loss on eval).
    pub final_loss: f32,
    /// Mean read-only validation loss when returned by [`evaluate_sft_job`].
    pub eval_loss: Option<f32>,
    /// Pre-load structural model fingerprint from [`inspect_model_dir`].
    pub model_fingerprint: String,
    /// SHA-256 hex digest over all frozen base weights, names, and shapes.
    pub frozen_base_digest: String,
    /// Verified SHA-256 hex digest of the generation's `state.bin`.
    pub state_sha256: String,
    /// Execution backend identifier (always `"rust-cpu"`).
    pub backend: &'static str,
}

#[derive(Debug, Clone)]
struct PlanConfig {
    objective: DataObjective,
    lora_rank: usize,
    lora_alpha: f32,
    sequence_length: usize,
    batch_size: i32,
    grad_accumulation_steps: i32,
    max_memory_bytes: u64,
    seed: u64,
}

#[derive(Debug, Clone)]
struct TokenizedExample {
    input_ids: Vec<usize>,
    targets: Vec<i64>,
}

fn parse_pos_int_field(
    obj: &BTreeMap<String, JsonValue>,
    key: &str,
    default: i64,
    min_val: i64,
) -> Result<i64, (i32, String)> {
    let val = match obj.get(key) {
        Some(v) => v.as_i64().ok_or_else(|| {
            (
                exit_code::DATA_OR_ARG,
                format!("config field '{key}' must be an integer"),
            )
        })?,
        None => default,
    };
    if val < min_val || val > i64::from(i32::MAX) {
        return Err((
            exit_code::DATA_OR_ARG,
            format!("config field '{key}' must be >= {min_val} and fit i32"),
        ));
    }
    Ok(val)
}

fn parse_pos_f32_field(
    obj: &BTreeMap<String, JsonValue>,
    key: &str,
    default: f32,
) -> Result<f32, (i32, String)> {
    let val = match obj.get(key) {
        Some(v) => {
            let f = v.as_f64().ok_or_else(|| {
                (
                    exit_code::DATA_OR_ARG,
                    format!("config field '{key}' must be a finite number"),
                )
            })? as f32;
            if !f.is_finite() || f <= 0.0 {
                return Err((
                    exit_code::DATA_OR_ARG,
                    format!("config field '{key}' must be finite and > 0"),
                ));
            }
            f
        }
        None => default,
    };
    Ok(val)
}

fn parse_plan_config(path: &Path) -> Result<PlanConfig, (i32, String)> {
    let meta = fs::symlink_metadata(path).map_err(|_| {
        (
            exit_code::IO_OR_INTERNAL,
            "cannot access plan config file".to_string(),
        )
    })?;
    if !meta.file_type().is_file() || meta.len() > MAX_PLAN_BYTES {
        return Err((
            exit_code::DATA_OR_ARG,
            "plan config must be a regular file within size limit".to_string(),
        ));
    }
    let raw = fs::read_to_string(path).map_err(|_| {
        (
            exit_code::IO_OR_INTERNAL,
            "cannot read plan config file".to_string(),
        )
    })?;
    let doc = parse_json_strict(&raw, 4).map_err(|c| {
        (
            exit_code::DATA_OR_ARG,
            format!("invalid plan config: {}", c.as_str()),
        )
    })?;
    let obj = doc.as_object().ok_or_else(|| {
        (
            exit_code::DATA_OR_ARG,
            "plan config root must be a JSON object".to_string(),
        )
    })?;

    let allowed: BTreeSet<&str> = [
        "schema",
        "objective",
        "max_memory_bytes",
        "lora_rank",
        "lora_alpha",
        "sequence_length",
        "batch_size",
        "grad_accumulation_steps",
        "seed",
    ]
    .into_iter()
    .collect();
    for key in obj.keys() {
        if !allowed.contains(key.as_str()) {
            return Err((
                exit_code::DATA_OR_ARG,
                format!("unknown config field: {key}"),
            ));
        }
    }

    if obj.get("schema").and_then(JsonValue::as_str) != Some(PLAN_SCHEMA) {
        return Err((
            exit_code::VERSION_MISMATCH,
            format!("expected schema {PLAN_SCHEMA}"),
        ));
    }

    let objective = match obj
        .get("objective")
        .and_then(JsonValue::as_str)
        .and_then(DataObjective::parse)
    {
        Some(DataObjective::Sft) => DataObjective::Sft,
        Some(other) => {
            return Err((
                exit_code::UNSUPPORTED,
                format!(
                    "objective '{}' is not supported by {BACKEND_RUST_CPU}",
                    other.as_str()
                ),
            ));
        }
        None => {
            return Err((
                exit_code::DATA_OR_ARG,
                "missing or invalid objective".to_string(),
            ));
        }
    };

    let lora_rank = parse_pos_int_field(obj, "lora_rank", 4, 1)? as usize;
    let lora_alpha = parse_pos_f32_field(obj, "lora_alpha", (lora_rank as f32) * 2.0)?;
    let sequence_length = parse_pos_int_field(obj, "sequence_length", 32, 2)? as usize;
    let batch_size = parse_pos_int_field(obj, "batch_size", 1, 1)? as i32;
    let grad_accumulation_steps = parse_pos_int_field(obj, "grad_accumulation_steps", 1, 1)? as i32;

    let max_memory_bytes = match obj.get("max_memory_bytes") {
        Some(v) => v.as_u64().ok_or_else(|| {
            (
                exit_code::DATA_OR_ARG,
                "config field 'max_memory_bytes' must be a non-negative integer".to_string(),
            )
        })?,
        None => 0,
    };
    let seed = match obj.get("seed") {
        Some(v) => v.as_u64().ok_or_else(|| {
            (
                exit_code::DATA_OR_ARG,
                "config field 'seed' must be a non-negative integer".to_string(),
            )
        })?,
        None => 42,
    };

    let lora_check = LoraConfig {
        rank: lora_rank,
        alpha: lora_alpha,
        seed,
    };
    lora_check
        .validate()
        .map_err(|e| (exit_code::DATA_OR_ARG, e))?;

    Ok(PlanConfig {
        objective,
        lora_rank,
        lora_alpha,
        sequence_length,
        batch_size,
        grad_accumulation_steps,
        max_memory_bytes,
        seed,
    })
}

fn encode_sft_example(
    tok: &BpeTokenizer,
    prompt: &str,
    completion: &str,
    seq_len: usize,
    vocab_size: usize,
) -> Result<TokenizedExample, (i32, String)> {
    if seq_len < 2 {
        return Err((
            exit_code::DATA_OR_ARG,
            "sequence_length must be >= 2".to_string(),
        ));
    }

    let p_ids = tok.encode(prompt, false, None);
    let mut c_ids = tok.encode(completion, false, None);
    if c_ids.is_empty() {
        return Err((
            exit_code::DATA_OR_ARG,
            "EMPTY_COMPLETION: tokenized completion is empty".to_string(),
        ));
    }
    if let Some(eos) = tok.eos_id().filter(|&id| (id as usize) < vocab_size) {
        c_ids.push(eos);
    }

    let mut full = Vec::with_capacity(p_ids.len() + c_ids.len());
    let mut full_labels = Vec::with_capacity(p_ids.len() + c_ids.len());

    for id in p_ids {
        let uid = id as usize;
        if uid >= vocab_size {
            return Err((
                exit_code::DATA_OR_ARG,
                "prompt token id exceeds model vocab_size".to_string(),
            ));
        }
        full.push(uid);
        full_labels.push(-100_i64);
    }
    for id in c_ids {
        let uid = id as usize;
        if uid >= vocab_size {
            return Err((
                exit_code::DATA_OR_ARG,
                "completion token id exceeds model vocab_size".to_string(),
            ));
        }
        full.push(uid);
        full_labels.push(uid as i64);
    }

    if full.len() > seq_len {
        full.truncate(seq_len);
        full_labels.truncate(seq_len);
    }
    if full.len() < 2 {
        return Err((
            exit_code::DATA_OR_ARG,
            "EMPTY_RESPONSE_MASK: sequence too short for causal shift".to_string(),
        ));
    }

    // Shift once so logits[i] predicts full[i + 1] while prompt positions stay masked (-100).
    let input_ids = full[..full.len() - 1].to_vec();
    let targets = full_labels[1..].to_vec();
    if targets.iter().all(|&t| t < 0) {
        return Err((
            exit_code::DATA_OR_ARG,
            "EMPTY_RESPONSE_MASK: no supervised completion tokens fit sequence_length".to_string(),
        ));
    }

    Ok(TokenizedExample { input_ids, targets })
}

fn load_sft_examples(
    data_path: &Path,
    tok: &BpeTokenizer,
    seq_len: usize,
    vocab_size: usize,
) -> Result<Vec<TokenizedExample>, (i32, String)> {
    validate_jsonl_file(data_path, DataObjective::Sft)
        .map_err(|e| (exit_code::DATA_OR_ARG, e.format_message()))?;

    let meta = fs::symlink_metadata(data_path).map_err(|_| {
        (
            exit_code::IO_OR_INTERNAL,
            "dataset file missing".to_string(),
        )
    })?;
    if !meta.file_type().is_file() || meta.len() > MAX_DATA_FILE_BYTES {
        return Err((
            exit_code::DATA_OR_ARG,
            "dataset file invalid or exceeds size limit".to_string(),
        ));
    }

    let file = File::open(data_path).map_err(|_| {
        (
            exit_code::IO_OR_INTERNAL,
            "failed opening dataset".to_string(),
        )
    })?;
    let mut reader = BufReader::with_capacity(64 * 1024, file);
    let mut buf = Vec::with_capacity(1024);
    let mut examples = Vec::new();
    let mut row_num = 0usize;

    loop {
        buf.clear();
        let read = reader.read_until(b'\n', &mut buf).map_err(|_| {
            (
                exit_code::IO_OR_INTERNAL,
                "failed reading dataset".to_string(),
            )
        })?;
        if read == 0 {
            break;
        }
        row_num += 1;
        if buf.ends_with(b"\n") {
            buf.pop();
        }
        if buf.ends_with(b"\r") {
            buf.pop();
        }
        if buf.len() > MAX_DATA_LINE_BYTES {
            return Err((
                exit_code::DATA_OR_ARG,
                format!("row {row_num} [SIZE_LIMIT]"),
            ));
        }
        let line = std::str::from_utf8(&buf).map_err(|_| {
            (
                exit_code::DATA_OR_ARG,
                format!("row {row_num} [INVALID_UTF8]"),
            )
        })?;
        if line.trim().is_empty() {
            continue;
        }
        let doc = parse_json_strict(line, 1).map_err(|c| {
            (
                exit_code::DATA_OR_ARG,
                format!("row {row_num} [{}]", c.as_str()),
            )
        })?;
        let obj = doc.as_object().ok_or_else(|| {
            (
                exit_code::DATA_OR_ARG,
                format!("row {row_num} [TYPE_ERROR]"),
            )
        })?;
        let prompt = obj
            .get("prompt")
            .and_then(JsonValue::as_str)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                (
                    exit_code::DATA_OR_ARG,
                    format!("row {row_num} [MISSING_OR_INVALID_FIELD]"),
                )
            })?;
        let completion = obj
            .get("completion")
            .and_then(JsonValue::as_str)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                (
                    exit_code::DATA_OR_ARG,
                    format!("row {row_num} [MISSING_OR_INVALID_FIELD]"),
                )
            })?;
        let ex = encode_sft_example(tok, prompt, completion, seq_len, vocab_size)
            .map_err(|(code, msg)| (code, format!("row {row_num}: {msg}")))?;
        examples.push(ex);
    }

    if examples.is_empty() {
        return Err((exit_code::DATA_OR_ARG, "row 0 [EMPTY_DATASET]".to_string()));
    }
    Ok(examples)
}

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn build_sampler_order(num_rows: usize, seed: u64) -> Vec<u64> {
    let mut order: Vec<u64> = (0..num_rows as u64).collect();
    let mut rng = seed;
    for i in (1..order.len()).rev() {
        let j = (splitmix64(&mut rng) % ((i as u64) + 1)) as usize;
        order.swap(i, j);
    }
    order
}

fn map_train_err(err: String) -> (i32, String) {
    if err.contains("non-finite") {
        (exit_code::NUMERIC, err)
    } else {
        (exit_code::IO_OR_INTERNAL, err)
    }
}

fn infer_lora_config(gen: &JournalGeneration) -> Result<LoraConfig, (i32, String)> {
    for snap in &gen.adapter_tensors {
        if snap.name.contains("lora_A") && snap.shape.len() == 2 && snap.shape[1] > 0 {
            let rank = usize::try_from(snap.shape[1]).map_err(|_| {
                (
                    exit_code::DATA_OR_ARG,
                    "checkpoint lora_A rank exceeds platform usize".to_string(),
                )
            })?;
            let cfg = LoraConfig {
                rank,
                alpha: (rank as f32) * 2.0,
                seed: gen.rng_seed,
            };
            cfg.validate().map_err(|e| (exit_code::DATA_OR_ARG, e))?;
            return Ok(cfg);
        }
    }
    Err((
        exit_code::DATA_OR_ARG,
        "checkpoint does not contain a valid lora_A tensor".to_string(),
    ))
}

/// Execute or resume a pure-Rust CPU SFT LoRA job with pre-load budget admission and atomic journaling.
///
/// Refuses with exit code `4` (`BUDGET_REFUSED`) before reading weights, tokenizer files, dataset rows,
/// or touching `job_dir` when the estimated peak exceeds memory or disk limits.
pub fn run_sft_job(cfg: &RunConfig, resume_existing: bool) -> Result<RunSummary, (i32, String)> {
    run_sft_job_with_control(cfg, resume_existing, None)
}

/// Execute or resume a pure-Rust GPT-2 SFT LoRA job with optional step-boundary pause/cancel flags.
pub fn run_sft_job_with_control(
    cfg: &RunConfig,
    resume_existing: bool,
    control: Option<&RunControl>,
) -> Result<RunSummary, (i32, String)> {
    if cfg.max_updates == 0 {
        return Err((
            exit_code::DATA_OR_ARG,
            "max_updates must be >= 1".to_string(),
        ));
    }

    // 1. Inspect model metadata without allocating weight buffers.
    let info = inspect_model_dir(&cfg.model_dir).map_err(|e| (e.exit_code, e.message))?;

    // 2. Parse localtune.plan.v1 configuration strictly.
    let plan = parse_plan_config(&cfg.config_path)?;

    // 3. Evaluate admission budget BEFORE loading any weights or touching job_dir.
    let budget_req = BudgetRequest {
        objective: plan.objective,
        lora_rank: plan.lora_rank as i32,
        sequence_length: plan.sequence_length as i32,
        batch_size: plan.batch_size,
        grad_accumulation_steps: plan.grad_accumulation_steps,
        max_threads: 1,
        streamed_attention: true,
        streamed_head_loss: true,
        cached_reference_logps: true,
        user_cap_bytes: plan.max_memory_bytes,
        available_memory_bytes: cfg.available_memory_bytes,
        available_disk_bytes: cfg.available_disk_bytes,
    };
    let decision = evaluate_budget(&info, &budget_req);
    if !decision.admitted {
        return Err((
            exit_code::BUDGET_REFUSED,
            format!("{} ({})", decision.reason, decision.limiting_resource),
        ));
    }

    if info.family != "gpt2" {
        return Err((
            exit_code::UNSUPPORTED,
            format!(
                "model family '{}' is not yet supported by {BACKEND_RUST_CPU} (expected gpt2)",
                info.family
            ),
        ));
    }
    if info.max_position_embeddings > 0
        && plan.sequence_length > info.max_position_embeddings as usize
    {
        return Err((
            exit_code::DATA_OR_ARG,
            format!(
                "sequence_length {} exceeds model max_position_embeddings {}",
                plan.sequence_length, info.max_position_embeddings
            ),
        ));
    }
    if info.vocab_size <= 0 {
        return Err((
            exit_code::DATA_OR_ARG,
            "model config missing positive vocab_size".to_string(),
        ));
    }

    // 4. Load tokenizer and validated strict JSONL v1 SFT rows with completion-only masking.
    let tok = BpeTokenizer::from_dir(&cfg.model_dir).map_err(|e| (exit_code::DATA_OR_ARG, e))?;
    let examples = load_sft_examples(
        &cfg.data_path,
        &tok,
        plan.sequence_length,
        info.vocab_size as usize,
    )?;

    // 5. Acquire exclusive cross-process writer lock, initialize/recover journal,
    //    validate resume state, and load model + optimizer.
    let journal = CheckpointJournal::new(&cfg.job_dir);
    let _writer_lock = journal.acquire_writer_lock()?;
    journal.initialize_and_recover()?;

    let prior = if resume_existing {
        let loaded = journal.load_current(&info.fingerprint)?;
        if loaded.objective != DataObjective::Sft.as_str() {
            return Err((
                exit_code::DATA_OR_ARG,
                "resume objective mismatch".to_string(),
            ));
        }
        if loaded.sampler_order.len() != examples.len() {
            return Err((
                exit_code::DATA_OR_ARG,
                "resume sampler_order length does not match dataset".to_string(),
            ));
        }
        let max_idx = examples.len() as u64;
        if loaded.sampler_order.iter().any(|&idx| idx >= max_idx) {
            return Err((
                exit_code::DATA_OR_ARG,
                "resume sampler_order contains out-of-range row index".to_string(),
            ));
        }
        Some(loaded)
    } else {
        if journal.has_current() {
            return Err((
                exit_code::DATA_OR_ARG,
                "job directory already has a CURRENT generation; pass resume_existing = true"
                    .to_string(),
            ));
        }
        None
    };

    let lora_cfg = LoraConfig {
        rank: plan.lora_rank,
        alpha: plan.lora_alpha,
        seed: plan.seed,
    };
    let max_total_bytes = decision.stages.base_weights_bytes.max(1);
    let mut model = Gpt2Model::from_model_dir(&cfg.model_dir, lora_cfg, max_total_bytes)
        .map_err(|e| (exit_code::DATA_OR_ARG, e))?;
    let frozen_base_digest = model.frozen_base_digest();
    let mut optim = Adam::new(AdamConfig::default());

    let (start_step, parent_gen, next_gen, mut cursor, order) = if let Some(loaded) = prior {
        model
            .load_adapters(&loaded.adapter_tensors)
            .map_err(|e| (exit_code::DATA_OR_ARG, e))?;
        optim
            .import_slots(loaded.adam_step, &loaded.adam_slots)
            .map_err(|e| (exit_code::DATA_OR_ARG, e))?;
        let next = loaded.generation.checked_add(1).ok_or_else(|| {
            (
                exit_code::DATA_OR_ARG,
                "generation counter overflow".to_string(),
            )
        })?;
        (
            loaded.global_step,
            loaded.generation,
            next,
            loaded.sampler_cursor,
            loaded.sampler_order,
        )
    } else {
        (0, 0, 1, 0, build_sampler_order(examples.len(), plan.seed))
    };

    // 6. Execute up to max_updates steps while checking frozen base immutability after every step.
    let mut step = start_step;
    let mut last_loss = 0.0_f32;
    let mut paused = false;
    let order_len = order.len() as u64;

    for idx in 0..cfg.max_updates {
        if control.is_some_and(RunControl::is_cancel_requested) {
            return Err((
                exit_code::CANCELLED,
                "training cancelled at step boundary".to_string(),
            ));
        }
        let row_idx = order[(cursor % order_len) as usize] as usize;
        cursor = cursor.checked_add(1).ok_or_else(|| {
            (
                exit_code::DATA_OR_ARG,
                "sampler cursor overflow".to_string(),
            )
        })?;
        let ex = &examples[row_idx];
        let loss = model
            .train_step(&mut optim, &ex.input_ids, &ex.targets)
            .map_err(map_train_err)?;
        if model.frozen_base_digest() != frozen_base_digest {
            return Err((
                exit_code::IO_OR_INTERNAL,
                "frozen base model weights mutated during training".to_string(),
            ));
        }
        last_loss = loss;
        step = step
            .checked_add(1)
            .ok_or_else(|| (exit_code::DATA_OR_ARG, "global step overflow".to_string()))?;
        if control.is_some_and(RunControl::is_cancel_requested) {
            return Err((
                exit_code::CANCELLED,
                "training cancelled at step boundary".to_string(),
            ));
        }
        if (cfg.pause_after_update > 0 && idx + 1 >= cfg.pause_after_update)
            || control.is_some_and(RunControl::is_pause_requested)
        {
            paused = true;
            break;
        }
    }

    let lifecycle = if paused { "paused" } else { "candidate" };
    let gen = JournalGeneration {
        generation: next_gen,
        parent_generation: parent_gen,
        schema: JOURNAL_SCHEMA.to_string(),
        model_fingerprint: info.fingerprint.clone(),
        objective: DataObjective::Sft.as_str().to_string(),
        lifecycle: lifecycle.to_string(),
        global_step: step,
        epoch: cursor / order_len,
        sampler_cursor: cursor,
        rng_seed: plan.seed,
        adam_step: optim.step_num(),
        grad_accumulation_steps: plan.grad_accumulation_steps,
        sampler_order: order,
        has_eval_loss: false,
        eval_loss: 0.0,
        adapter_tensors: model.snapshot_adapters(),
        adam_slots: optim.export_slots(),
    };

    // Keep manifest lifecycle as "candidate" on completion (journal promotes promote_active=true to
    // "active"), then advance CURRENT when resuming from an earlier generation.
    journal.commit_generation(&gen, paused)?;
    if !paused && journal.current_generation() != gen.generation {
        journal.activate_generation(gen.generation)?;
    }
    let report = verify_journal_dir(&cfg.job_dir)?;

    Ok(RunSummary {
        objective: gen.objective,
        lifecycle: report.lifecycle,
        generation: report.current_generation,
        global_step: report.global_step,
        adam_step: report.adam_step,
        final_loss: last_loss,
        eval_loss: None,
        model_fingerprint: info.fingerprint,
        frozen_base_digest,
        state_sha256: report.state_sha256,
        backend: BACKEND_RUST_CPU,
    })
}

/// Evaluate mean causal cross-entropy loss on the current checkpoint generation without modifying weights or journal state.
///
/// Because `localtune.journal.v1` stores adapter shapes without `lora_alpha`, this infers
/// `rank` from the first saved `lora_A` tensor and uses `alpha = 2 * rank`, matching the C++ runner.
pub fn evaluate_sft_job(
    model_dir: &Path,
    data_path: &Path,
    job_dir: &Path,
) -> Result<RunSummary, (i32, String)> {
    let info = inspect_model_dir(model_dir).map_err(|e| (e.exit_code, e.message))?;
    if info.family != "gpt2" {
        return Err((
            exit_code::UNSUPPORTED,
            format!(
                "model family '{}' is not yet supported by {BACKEND_RUST_CPU} (expected gpt2)",
                info.family
            ),
        ));
    }

    let journal = CheckpointJournal::new(job_dir);
    let gen = journal.load_current(&info.fingerprint)?;
    if gen.objective != DataObjective::Sft.as_str() {
        return Err((
            exit_code::DATA_OR_ARG,
            "current generation objective is not sft_lora".to_string(),
        ));
    }
    let report = verify_journal_dir(job_dir)?;

    let lora_cfg = infer_lora_config(&gen)?;
    let max_total_bytes = info
        .total_tensor_bytes
        .max(info.estimated_fp32_bytes)
        .max(1);
    let mut model = Gpt2Model::from_model_dir(model_dir, lora_cfg, max_total_bytes)
        .map_err(|e| (exit_code::DATA_OR_ARG, e))?;
    model
        .load_adapters(&gen.adapter_tensors)
        .map_err(|e| (exit_code::DATA_OR_ARG, e))?;
    let frozen_base_digest = model.frozen_base_digest();

    let seq_len = model
        .config()
        .max_position_embeddings
        .min(DEFAULT_EVAL_SEQ_LEN);
    let tok = BpeTokenizer::from_dir(model_dir).map_err(|e| (exit_code::DATA_OR_ARG, e))?;
    let examples = load_sft_examples(data_path, &tok, seq_len, model.config().vocab_size)?;

    let mut sum_loss = 0.0_f64;
    for ex in &examples {
        let loss = model
            .eval_loss(&ex.input_ids, &ex.targets)
            .map_err(map_train_err)?;
        sum_loss += f64::from(loss);
    }
    let mean_loss = (sum_loss / (examples.len() as f64)) as f32;
    if !mean_loss.is_finite() {
        return Err((exit_code::NUMERIC, "non-finite evaluation loss".to_string()));
    }
    if model.frozen_base_digest() != frozen_base_digest || !model.all_frozen_grads_none() {
        return Err((
            exit_code::IO_OR_INTERNAL,
            "evaluation unexpectedly modified frozen state or gradients".to_string(),
        ));
    }

    Ok(RunSummary {
        objective: gen.objective,
        lifecycle: gen.lifecycle,
        generation: gen.generation,
        global_step: gen.global_step,
        adam_step: gen.adam_step,
        final_loss: if gen.has_eval_loss {
            gen.eval_loss as f32
        } else {
            mean_loss
        },
        eval_loss: Some(mean_loss),
        model_fingerprint: info.fingerprint,
        frozen_base_digest,
        state_sha256: report.state_sha256,
        backend: BACKEND_RUST_CPU,
    })
}

/// Atomically flip `CURRENT` in `job_dir` to a verified generation (or current when `generation == 0`).
pub fn activate_job_generation(job_dir: &Path, generation: u64) -> Result<u64, (i32, String)> {
    let journal = CheckpointJournal::new(job_dir);
    let _writer_lock = journal.acquire_writer_lock()?;
    let target = if generation > 0 {
        generation
    } else {
        journal.current_generation()
    };
    if target == 0 {
        return Err((
            exit_code::DATA_OR_ARG,
            "no generation available to activate".to_string(),
        ));
    }
    journal.activate_generation(target)?;
    Ok(journal.current_generation())
}

/// Atomically roll `CURRENT` in `job_dir` back to `previous_active`.
pub fn rollback_job(job_dir: &Path) -> Result<u64, (i32, String)> {
    let journal = CheckpointJournal::new(job_dir);
    let _writer_lock = journal.acquire_writer_lock()?;
    journal.rollback()?;
    Ok(journal.current_generation())
}

/// Delete a job directory and all generations after explicit synthetic confirmation.
pub fn delete_job(job_dir: &Path, confirm_synthetic: bool) -> Result<(), (i32, String)> {
    let journal = CheckpointJournal::new(job_dir);
    if !confirm_synthetic {
        return journal.delete_all(false);
    }
    let meta = fs::symlink_metadata(job_dir).map_err(|_| {
        (
            exit_code::DATA_OR_ARG,
            "job directory does not exist".to_string(),
        )
    })?;
    if !meta.file_type().is_dir() {
        return journal.delete_all(true);
    }
    let _writer_lock = journal.acquire_writer_lock()?;
    journal.delete_all(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(label: &str) -> Self {
            let seq = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "localtune_runner_test_{label}_{}_{}",
                std::process::id(),
                seq
            ));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).unwrap();
            Self(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDir {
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
        fs::write(path, out).unwrap();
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

    fn write_tiny_gpt2_model(dir: &Path) {
        let vocab = 16usize;
        let hidden = 8usize;
        let layers = 2usize;
        let heads = 2usize;
        let max_pos = 16usize;
        let inter = 4 * hidden;

        let config = format!(
            "{{\n  \"model_type\": \"gpt2\",\n  \"vocab_size\": {vocab},\n  \"n_embd\": {hidden},\n  \"n_layer\": {layers},\n  \"n_head\": {heads},\n  \"n_positions\": {max_pos},\n  \"layer_norm_epsilon\": 1e-5\n}}\n"
        );
        fs::write(dir.join("config.json"), config).unwrap();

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
        let merges_txt = "#version: 0.2\na b\nc d\n";
        fs::write(dir.join("vocab.json"), vocab_json).unwrap();
        fs::write(dir.join("merges.txt"), merges_txt).unwrap();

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

        write_safetensors(&dir.join("model.safetensors"), &tensors);
    }

    fn write_fixture_files(root: &Path) -> (PathBuf, PathBuf, PathBuf) {
        let model_dir = root.join("model");
        fs::create_dir_all(&model_dir).unwrap();
        write_tiny_gpt2_model(&model_dir);

        let data_path = root.join("sft.jsonl");
        let data = concat!(
            "{\"id\":\"r1\",\"group\":\"g1\",\"prompt\":\"ab\",\"completion\":\" cd\"}\n",
            "{\"id\":\"r2\",\"group\":\"g2\",\"prompt\":\"ef\",\"completion\":\"gh\"}\n"
        );
        fs::write(&data_path, data).unwrap();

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
        fs::write(&config_path, plan).unwrap();

        (model_dir, data_path, config_path)
    }

    #[test]
    fn budget_refusal_exits_4_before_creating_current() {
        let root = TempDir::new("budget_refusal");
        let (model_dir, data_path, config_path) = write_fixture_files(root.path());
        let job_dir = root.path().join("job_refused");

        let cfg = RunConfig {
            model_dir,
            data_path,
            config_path,
            job_dir: job_dir.clone(),
            max_updates: 2,
            pause_after_update: 0,
            available_memory_bytes: 1024,
            available_disk_bytes: 64 * 1024 * 1024,
        };
        let (ec, msg) = run_sft_job(&cfg, false).unwrap_err();
        assert_eq!(ec, exit_code::BUDGET_REFUSED);
        assert!(msg.contains("os_headroom"));
        assert!(!job_dir.join("CURRENT").exists());
        assert!(!job_dir.exists());
    }

    #[test]
    fn pause_resume_matches_uninterrupted_bit_identically_and_supports_lifecycle() {
        let root = TempDir::new("pause_resume");
        let (model_dir, data_path, config_path) = write_fixture_files(root.path());
        let full_job = root.path().join("job_full");
        let pr_job = root.path().join("job_paused_resumed");

        // Uninterrupted 2-step run.
        let full_cfg = RunConfig {
            model_dir: model_dir.clone(),
            data_path: data_path.clone(),
            config_path: config_path.clone(),
            job_dir: full_job.clone(),
            max_updates: 2,
            pause_after_update: 0,
            available_memory_bytes: 1024 * 1024 * 1024,
            available_disk_bytes: 64 * 1024 * 1024,
        };
        let full_summary = run_sft_job(&full_cfg, false).unwrap();
        assert_eq!(full_summary.backend, "rust-cpu");
        assert_eq!(full_summary.objective, "sft_lora");
        assert_eq!(full_summary.lifecycle, "candidate");
        assert_eq!(full_summary.generation, 1);
        assert_eq!(full_summary.global_step, 2);
        assert!(full_summary.final_loss.is_finite() && full_summary.final_loss > 0.0);
        assert!(full_summary.eval_loss.is_none());

        // Step 1 paused.
        let pause_cfg = RunConfig {
            job_dir: pr_job.clone(),
            max_updates: 2,
            pause_after_update: 1,
            ..full_cfg.clone()
        };
        let paused_summary = run_sft_job(&pause_cfg, false).unwrap();
        assert_eq!(paused_summary.backend, "rust-cpu");
        assert_eq!(paused_summary.lifecycle, "paused");
        assert_eq!(paused_summary.generation, 1);
        assert_eq!(paused_summary.global_step, 1);
        assert_eq!(
            paused_summary.frozen_base_digest,
            full_summary.frozen_base_digest
        );

        // Step 2 resumed from CURRENT.
        let resume_cfg = RunConfig {
            job_dir: pr_job.clone(),
            max_updates: 1,
            pause_after_update: 0,
            ..full_cfg
        };
        let resumed_summary = run_sft_job(&resume_cfg, true).unwrap();
        assert_eq!(resumed_summary.backend, "rust-cpu");
        assert_eq!(resumed_summary.lifecycle, "candidate");
        assert_eq!(resumed_summary.generation, 2);
        assert_eq!(resumed_summary.global_step, 2);
        assert_eq!(resumed_summary.adam_step, full_summary.adam_step);
        assert_eq!(
            resumed_summary.final_loss.to_bits(),
            full_summary.final_loss.to_bits()
        );
        assert_eq!(
            resumed_summary.frozen_base_digest,
            full_summary.frozen_base_digest
        );
        assert_eq!(
            resumed_summary.model_fingerprint,
            full_summary.model_fingerprint
        );

        // Verify persisted adapters and Adam slots match bit-identically too.
        let full_gen = CheckpointJournal::new(&full_job)
            .load_current(&full_summary.model_fingerprint)
            .unwrap();
        let resumed_gen = CheckpointJournal::new(&pr_job)
            .load_current(&resumed_summary.model_fingerprint)
            .unwrap();
        assert_eq!(resumed_gen.adam_step, full_gen.adam_step);
        assert_eq!(resumed_gen.sampler_cursor, full_gen.sampler_cursor);
        assert_eq!(resumed_gen.sampler_order, full_gen.sampler_order);
        assert_eq!(resumed_gen.adam_slots, full_gen.adam_slots);
        assert_eq!(
            resumed_gen.adapter_tensors.len(),
            full_gen.adapter_tensors.len()
        );
        for (a, b) in full_gen
            .adapter_tensors
            .iter()
            .zip(resumed_gen.adapter_tensors.iter())
        {
            assert_eq!(a.name, b.name);
            assert_eq!(a.shape, b.shape);
            let abits: Vec<u32> = a.data.iter().map(|v| v.to_bits()).collect();
            let bbits: Vec<u32> = b.data.iter().map(|v| v.to_bits()).collect();
            assert_eq!(abits, bbits);
        }

        // Read-only evaluation matches across both jobs without modifying journal state.
        let eval_full = evaluate_sft_job(&model_dir, &data_path, &full_job).unwrap();
        let eval_resumed = evaluate_sft_job(&model_dir, &data_path, &pr_job).unwrap();
        assert_eq!(eval_full.backend, "rust-cpu");
        assert_eq!(eval_resumed.state_sha256, resumed_summary.state_sha256);
        assert_eq!(
            eval_full.eval_loss.unwrap().to_bits(),
            eval_resumed.eval_loss.unwrap().to_bits()
        );
        assert_eq!(
            eval_resumed.frozen_base_digest,
            full_summary.frozen_base_digest
        );

        // Activation, rollback, and confirmed deletion lifecycle.
        assert_eq!(activate_job_generation(&pr_job, 2).unwrap(), 2);
        assert_eq!(rollback_job(&pr_job).unwrap(), 1);
        assert_eq!(activate_job_generation(&pr_job, 2).unwrap(), 2);

        let del_err = delete_job(&pr_job, false).unwrap_err();
        assert_eq!(del_err.0, exit_code::DATA_OR_ARG);
        assert!(pr_job.exists());
        delete_job(&pr_job, true).unwrap();
        assert!(!pr_job.exists());
    }

    #[test]
    fn rejects_learning_rate_unknown_field_matching_cpp_contract() {
        let root = TempDir::new("reject_lr");
        let (model_dir, data_path, config_path) = write_fixture_files(root.path());
        let bad_cfg = config_path.with_file_name("bad_lr.json");
        let text = fs::read_to_string(&config_path)
            .unwrap()
            .replace("\"seed\": 42", "\"learning_rate\": 0.005,\n  \"seed\": 42");
        fs::write(&bad_cfg, text).unwrap();
        let (ec, msg) = run_sft_job(
            &RunConfig {
                model_dir,
                data_path,
                config_path: bad_cfg,
                job_dir: root.path().join("job_bad"),
                max_updates: 1,
                pause_after_update: 0,
                available_memory_bytes: 1024 * 1024 * 1024,
                available_disk_bytes: 64 * 1024 * 1024,
            },
            false,
        )
        .unwrap_err();
        assert_eq!(ec, exit_code::DATA_OR_ARG);
        assert!(msg.contains("unknown config field: learning_rate"));
    }

    #[test]
    fn control_pause_and_cancel_honor_step_boundaries() {
        let root = TempDir::new("control_signals");
        let (model_dir, data_path, config_path) = write_fixture_files(root.path());
        let job_cancel = root.path().join("job_cancel");
        let cancel = RunControl::new();
        cancel.request_cancel();
        let (ec, msg) = run_sft_job_with_control(
            &RunConfig {
                model_dir: model_dir.clone(),
                data_path: data_path.clone(),
                config_path: config_path.clone(),
                job_dir: job_cancel.clone(),
                max_updates: 2,
                pause_after_update: 0,
                available_memory_bytes: 1024 * 1024 * 1024,
                available_disk_bytes: 64 * 1024 * 1024,
            },
            false,
            Some(&cancel),
        )
        .unwrap_err();
        assert_eq!(ec, exit_code::CANCELLED);
        assert!(msg.contains("cancelled"));
        assert!(!job_cancel.join("CURRENT").exists());

        let job_pause = root.path().join("job_pause");
        let pause = RunControl::new();
        pause.request_pause();
        let summary = run_sft_job_with_control(
            &RunConfig {
                model_dir,
                data_path,
                config_path,
                job_dir: job_pause.clone(),
                max_updates: 4,
                pause_after_update: 0,
                available_memory_bytes: 1024 * 1024 * 1024,
                available_disk_bytes: 64 * 1024 * 1024,
            },
            false,
            Some(&pause),
        )
        .unwrap();
        assert_eq!(summary.lifecycle, "paused");
        assert_eq!(summary.global_step, 1);
        assert!(job_pause.join("CURRENT").exists());
    }
}
