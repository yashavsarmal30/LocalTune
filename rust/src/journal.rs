// SPDX-License-Identifier: Apache-2.0
//! Crash-safe `CheckpointJournal` reader, writer, and verifier (`#![forbid(unsafe_code)]`).
//!
//! Implements the frozen `localtune.journal.v1` / `localtune.current.v1` / `JLT1`
//! binary snapshot contract shared with the C++17 engine (`checkpoint-format.md`).

#![forbid(unsafe_code)]

use crate::exit_code;
use crate::json_escape;
use crate::json_lite::{parse_json_strict, JsonValue};
use crate::sha256::{sha256_hex, Sha256};
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

const JLT1_MAGIC: u32 = 0x3154_4C4A; // "JLT1" little-endian
const WRITER_LOCK_FILE: &str = ".localtune.writer.lock";
const CURRENT_SCHEMA: &str = "localtune.current.v1";
const JOURNAL_SCHEMA: &str = "localtune.journal.v1";
const MAX_CURRENT_BYTES: u64 = 65_536;
const MAX_MANIFEST_BYTES: u64 = 4 * 1024 * 1024;
const MAX_STATE_BYTES: u64 = 256 * 1024 * 1024;
const MAX_STRING_BYTES: usize = 4_096;
const MAX_COUNT: usize = 100_000;
const MAX_NDIM: usize = 8;

/// Verification summary for a LocalTune job directory.
#[derive(Debug, Clone)]
pub struct JournalReport {
    /// Active/current generation ID.
    pub current_generation: u64,
    /// Previous active generation ID for rollback (`0` if none).
    pub previous_active_generation: u64,
    /// Objective recorded in manifest.
    pub objective: String,
    /// Lifecycle recorded in manifest (`paused`, `candidate`, `active`).
    pub lifecycle: String,
    /// Optimizer global step recorded in manifest.
    pub global_step: u64,
    /// Adam step recorded in manifest.
    pub adam_step: u64,
    /// Verified `state.bin` byte count.
    pub state_bytes: u64,
    /// Verified SHA-256 hex digest.
    pub state_sha256: String,
    /// Count of leftover `*.staging` orphan directories found.
    pub orphan_staging_dirs: usize,
}

/// Snapshot of a single LoRA adapter tensor stored in `state.bin`.
#[derive(Debug, Clone, PartialEq)]
pub struct TensorSnapshot {
    /// Parameter tensor name.
    pub name: String,
    /// Tensor shape dimensions (`<= 8` dims).
    pub shape: Vec<i64>,
    /// Row-major FP32 tensor elements.
    pub data: Vec<f32>,
}

/// Snapshot of Adam first and second moment buffers for a parameter tensor.
#[derive(Debug, Clone, PartialEq)]
pub struct AdamSlotSnapshot {
    /// Parameter tensor name.
    pub name: String,
    /// First moment vector (`m`).
    pub m: Vec<f32>,
    /// Second moment vector (`v`), length must equal `m.len()`.
    pub v: Vec<f32>,
}

/// Full checkpoint generation payload matching `localtune.journal.v1` and `JLT1`.
#[derive(Debug, Clone, PartialEq)]
pub struct JournalGeneration {
    /// Strictly positive generation ID.
    pub generation: u64,
    /// Parent generation ID (`0` for the initial generation).
    pub parent_generation: u64,
    /// Schema string (must equal `"localtune.journal.v1"`).
    pub schema: String,
    /// Model SHA-256 fingerprint verified on load when an expected value is supplied.
    pub model_fingerprint: String,
    /// Objective label (`"sft_lora"`, `"dpo_lora"`, or `"kto_lora"`).
    pub objective: String,
    /// Lifecycle state (`"paused"`, `"candidate"`, `"active"`, `"rolled_back"`).
    pub lifecycle: String,
    /// Completed optimizer steps.
    pub global_step: u64,
    /// Completed epoch counter.
    pub epoch: u64,
    /// Next index inside `sampler_order`.
    pub sampler_cursor: u64,
    /// Deterministic RNG seed.
    pub rng_seed: u64,
    /// Adam bias-correction step counter.
    pub adam_step: u64,
    /// Microbatch gradient accumulation factor.
    pub grad_accumulation_steps: i32,
    /// Deterministic sampler permutation indices.
    pub sampler_order: Vec<u64>,
    /// Whether `eval_loss` holds a valid evaluation measurement.
    pub has_eval_loss: bool,
    /// Validation loss snapshot.
    pub eval_loss: f64,
    /// Trainable LoRA adapter tensor snapshots.
    pub adapter_tensors: Vec<TensorSnapshot>,
    /// Adam optimizer moment snapshots.
    pub adam_slots: Vec<AdamSlotSnapshot>,
}

impl Default for JournalGeneration {
    fn default() -> Self {
        Self {
            generation: 0,
            parent_generation: 0,
            schema: JOURNAL_SCHEMA.to_string(),
            model_fingerprint: String::new(),
            objective: String::new(),
            lifecycle: "candidate".to_string(),
            global_step: 0,
            epoch: 0,
            sampler_cursor: 0,
            rng_seed: 42,
            adam_step: 0,
            grad_accumulation_steps: 1,
            sampler_order: Vec::new(),
            has_eval_loss: false,
            eval_loss: 0.0,
            adapter_tensors: Vec::new(),
            adam_slots: Vec::new(),
        }
    }
}

/// Serialize adapter tensors, Adam slots, and sampler order to `JLT1` little-endian bytes.
pub fn serialize_state(gen: &JournalGeneration) -> Result<Vec<u8>, String> {
    if gen.adapter_tensors.len() > MAX_COUNT {
        return Err("adapter tensor count exceeds JLT1 limit".to_string());
    }
    if gen.adam_slots.len() > MAX_COUNT {
        return Err("adam slot count exceeds JLT1 limit".to_string());
    }

    let mut total: usize = 8; // magic + n_tensors
    for t in &gen.adapter_tensors {
        if t.name.len() > MAX_STRING_BYTES {
            return Err("tensor name exceeds JLT1 length limit".to_string());
        }
        if t.shape.len() > MAX_NDIM {
            return Err("tensor rank exceeds JLT1 limit".to_string());
        }
        let shape_bytes = t
            .shape
            .len()
            .checked_mul(8)
            .ok_or_else(|| "tensor shape size overflow".to_string())?;
        let data_bytes = t
            .data
            .len()
            .checked_mul(4)
            .ok_or_else(|| "tensor data size overflow".to_string())?;
        total = total
            .checked_add(4)
            .and_then(|n| n.checked_add(t.name.len()))
            .and_then(|n| n.checked_add(4))
            .and_then(|n| n.checked_add(shape_bytes))
            .and_then(|n| n.checked_add(8))
            .and_then(|n| n.checked_add(data_bytes))
            .ok_or_else(|| "JLT1 state size overflow".to_string())?;
    }

    total = total
        .checked_add(4) // n_slots
        .ok_or_else(|| "JLT1 state size overflow".to_string())?;
    for s in &gen.adam_slots {
        if s.name.len() > MAX_STRING_BYTES {
            return Err("adam slot name exceeds JLT1 length limit".to_string());
        }
        if s.v.len() != s.m.len() {
            return Err("adam slot v length must equal m length".to_string());
        }
        let m_bytes =
            s.m.len()
                .checked_mul(4)
                .ok_or_else(|| "adam slot size overflow".to_string())?;
        let v_bytes =
            s.v.len()
                .checked_mul(4)
                .ok_or_else(|| "adam slot size overflow".to_string())?;
        total = total
            .checked_add(4)
            .and_then(|n| n.checked_add(s.name.len()))
            .and_then(|n| n.checked_add(8))
            .and_then(|n| n.checked_add(m_bytes))
            .and_then(|n| n.checked_add(8))
            .and_then(|n| n.checked_add(v_bytes))
            .ok_or_else(|| "JLT1 state size overflow".to_string())?;
    }

    let order_bytes = gen
        .sampler_order
        .len()
        .checked_mul(8)
        .ok_or_else(|| "sampler order size overflow".to_string())?;
    total = total
        .checked_add(8) // n_order
        .and_then(|n| n.checked_add(order_bytes))
        .ok_or_else(|| "JLT1 state size overflow".to_string())?;

    if (total as u64) > MAX_STATE_BYTES {
        return Err("serialized JLT1 state exceeds size limit".to_string());
    }

    let mut buf = Vec::with_capacity(total);
    buf.extend_from_slice(&JLT1_MAGIC.to_le_bytes());
    buf.extend_from_slice(&(gen.adapter_tensors.len() as u32).to_le_bytes());
    for t in &gen.adapter_tensors {
        buf.extend_from_slice(&(t.name.len() as u32).to_le_bytes());
        buf.extend_from_slice(t.name.as_bytes());
        buf.extend_from_slice(&(t.shape.len() as u32).to_le_bytes());
        for &d in &t.shape {
            buf.extend_from_slice(&d.to_le_bytes());
        }
        buf.extend_from_slice(&(t.data.len() as u64).to_le_bytes());
        for &v in &t.data {
            buf.extend_from_slice(&v.to_le_bytes());
        }
    }

    buf.extend_from_slice(&(gen.adam_slots.len() as u32).to_le_bytes());
    for s in &gen.adam_slots {
        buf.extend_from_slice(&(s.name.len() as u32).to_le_bytes());
        buf.extend_from_slice(s.name.as_bytes());
        buf.extend_from_slice(&(s.m.len() as u64).to_le_bytes());
        for &v in &s.m {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        buf.extend_from_slice(&(s.v.len() as u64).to_le_bytes());
        for &v in &s.v {
            buf.extend_from_slice(&v.to_le_bytes());
        }
    }

    buf.extend_from_slice(&(gen.sampler_order.len() as u64).to_le_bytes());
    for &idx in &gen.sampler_order {
        buf.extend_from_slice(&idx.to_le_bytes());
    }
    Ok(buf)
}

fn read_u32_le(raw: &[u8], pos: &mut usize) -> Result<u32, String> {
    let end = pos
        .checked_add(4)
        .filter(|&e| e <= raw.len())
        .ok_or_else(|| "truncated JLT1 payload".to_string())?;
    let val = u32::from_le_bytes([raw[*pos], raw[*pos + 1], raw[*pos + 2], raw[*pos + 3]]);
    *pos = end;
    Ok(val)
}

fn read_u64_le(raw: &[u8], pos: &mut usize) -> Result<u64, String> {
    let end = pos
        .checked_add(8)
        .filter(|&e| e <= raw.len())
        .ok_or_else(|| "truncated JLT1 payload".to_string())?;
    let val = u64::from_le_bytes([
        raw[*pos],
        raw[*pos + 1],
        raw[*pos + 2],
        raw[*pos + 3],
        raw[*pos + 4],
        raw[*pos + 5],
        raw[*pos + 6],
        raw[*pos + 7],
    ]);
    *pos = end;
    Ok(val)
}

fn read_string_le(raw: &[u8], pos: &mut usize) -> Result<String, String> {
    let len = read_u32_le(raw, pos)? as usize;
    if len > MAX_STRING_BYTES || raw.len() - *pos < len {
        return Err("invalid or truncated JLT1 string".to_string());
    }
    let slice = &raw[*pos..*pos + len];
    *pos += len;
    std::str::from_utf8(slice)
        .map(str::to_string)
        .map_err(|_| "JLT1 string is not valid UTF-8".to_string())
}

fn read_f32_vec_le(raw: &[u8], pos: &mut usize, count: u64) -> Result<Vec<f32>, String> {
    let remaining = raw.len() - *pos;
    if count > (remaining / 4) as u64 {
        return Err("truncated JLT1 float array".to_string());
    }
    let n = count as usize;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let v = f32::from_le_bytes([raw[*pos], raw[*pos + 1], raw[*pos + 2], raw[*pos + 3]]);
        *pos += 4;
        out.push(v);
    }
    Ok(out)
}

/// Deserialize a `JLT1` little-endian binary state blob strictly (rejecting trailing bytes).
pub fn deserialize_state(raw: &[u8]) -> Result<JournalGeneration, String> {
    if (raw.len() as u64) > MAX_STATE_BYTES {
        return Err("JLT1 state blob exceeds size limit".to_string());
    }
    let mut pos = 0usize;
    let magic = read_u32_le(raw, &mut pos)?;
    if magic != JLT1_MAGIC {
        return Err("invalid JLT1 magic header".to_string());
    }

    let n_tensors = read_u32_le(raw, &mut pos)? as usize;
    if n_tensors > MAX_COUNT || n_tensors > (raw.len() - pos) / 16 {
        return Err("invalid JLT1 tensor count".to_string());
    }
    let mut adapter_tensors = Vec::with_capacity(n_tensors);
    for _ in 0..n_tensors {
        let name = read_string_le(raw, &mut pos)?;
        let ndim = read_u32_le(raw, &mut pos)? as usize;
        if ndim > MAX_NDIM || ndim > (raw.len() - pos) / 8 {
            return Err("invalid JLT1 tensor rank".to_string());
        }
        let mut shape = Vec::with_capacity(ndim);
        for _ in 0..ndim {
            shape.push(read_u64_le(raw, &mut pos)? as i64);
        }
        let count = read_u64_le(raw, &mut pos)?;
        let data = read_f32_vec_le(raw, &mut pos, count)?;
        adapter_tensors.push(TensorSnapshot { name, shape, data });
    }

    let n_slots = read_u32_le(raw, &mut pos)? as usize;
    if n_slots > MAX_COUNT || n_slots > (raw.len() - pos) / 20 {
        return Err("invalid JLT1 adam slot count".to_string());
    }
    let mut adam_slots = Vec::with_capacity(n_slots);
    for _ in 0..n_slots {
        let name = read_string_le(raw, &mut pos)?;
        let m_count = read_u64_le(raw, &mut pos)?;
        let m = read_f32_vec_le(raw, &mut pos, m_count)?;
        let v_count = read_u64_le(raw, &mut pos)?;
        if v_count != m_count {
            return Err("JLT1 adam slot v_count does not match m_count".to_string());
        }
        let v = read_f32_vec_le(raw, &mut pos, v_count)?;
        adam_slots.push(AdamSlotSnapshot { name, m, v });
    }

    let n_order = read_u64_le(raw, &mut pos)?;
    if n_order > ((raw.len() - pos) / 8) as u64 {
        return Err("truncated JLT1 sampler order".to_string());
    }
    let order_len = n_order as usize;
    let mut sampler_order = Vec::with_capacity(order_len);
    for _ in 0..order_len {
        sampler_order.push(read_u64_le(raw, &mut pos)?);
    }

    if pos != raw.len() {
        return Err("unexpected trailing bytes in JLT1 payload".to_string());
    }

    Ok(JournalGeneration {
        adapter_tensors,
        adam_slots,
        sampler_order,
        ..JournalGeneration::default()
    })
}

fn sync_dir_best_effort(dir: &Path) {
    #[cfg(unix)]
    {
        if let Ok(d) = File::open(dir) {
            let _ = d.sync_all();
        }
    }
    #[cfg(not(unix))]
    {
        let _ = dir;
    }
}

/// Atomically write `bytes` to `path` via a synced sibling temp file and rename.
pub fn atomic_write_file(path: &Path, bytes: &[u8]) -> Result<(), String> {
    if path.as_os_str().is_empty() {
        return Err("atomic write target path must not be empty".to_string());
    }
    if let Ok(meta) = fs::symlink_metadata(path) {
        if meta.file_type().is_symlink() || !meta.file_type().is_file() {
            return Err("atomic write target must be a regular file".to_string());
        }
    }
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|_| "failed creating parent directory for atomic write".to_string())?;
        }
    }

    let mut tmp_os = path.as_os_str().to_os_string();
    tmp_os.push(".tmp");
    let tmp = PathBuf::from(tmp_os);
    if let Ok(meta) = fs::symlink_metadata(&tmp) {
        if meta.file_type().is_symlink() || !meta.file_type().is_file() {
            return Err("atomic write temp path must not be a symlink or directory".to_string());
        }
    }

    let write_res = (|| -> Result<(), String> {
        let mut f = File::create(&tmp)
            .map_err(|_| "failed creating temp file for atomic write".to_string())?;
        f.write_all(bytes)
            .map_err(|_| "failed writing temp file".to_string())?;
        f.sync_all()
            .map_err(|_| "failed syncing temp file".to_string())?;
        Ok(()) // File handle dropped before rename (required on Windows).
    })();
    if let Err(e) = write_res {
        let _ = fs::remove_file(&tmp);
        return Err(e);
    }

    if fs::rename(&tmp, path).is_err() {
        let _ = fs::remove_file(&tmp);
        return Err("atomic rename failed".to_string());
    }
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            sync_dir_best_effort(parent);
        }
    }
    Ok(())
}

fn read_small_text(path: &Path, max_bytes: u64) -> Result<String, String> {
    let meta =
        fs::symlink_metadata(path).map_err(|_| "required journal file missing".to_string())?;
    if !meta.file_type().is_file() || meta.len() > max_bytes {
        return Err("journal file invalid or exceeds size limit".to_string());
    }
    fs::read_to_string(path).map_err(|_| "failed reading journal file".to_string())
}

fn read_regular_bytes_bounded(path: &Path, max_bytes: u64) -> Result<Vec<u8>, String> {
    let meta =
        fs::symlink_metadata(path).map_err(|_| "required journal file missing".to_string())?;
    if !meta.file_type().is_file() || meta.len() > max_bytes {
        return Err("journal file invalid or exceeds size limit".to_string());
    }
    fs::read(path).map_err(|_| "failed reading journal file".to_string())
}

fn sha256_file_bounded(path: &Path, max_bytes: u64) -> Result<(u64, String), String> {
    let meta = fs::symlink_metadata(path).map_err(|_| "state.bin missing".to_string())?;
    if !meta.file_type().is_file() || meta.len() > max_bytes {
        return Err("state.bin invalid or exceeds size limit".to_string());
    }
    let mut f = File::open(path).map_err(|_| "failed opening state.bin".to_string())?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    let mut total = 0u64;
    loop {
        let n = f
            .read(&mut buf)
            .map_err(|_| "failed reading state.bin".to_string())?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        total += n as u64;
    }
    Ok((total, hasher.finalize_hex()))
}

fn read_pointer_file(path: &Path) -> Result<(u64, u64), (i32, String)> {
    let cur_text =
        read_small_text(path, MAX_CURRENT_BYTES).map_err(|e| (exit_code::DATA_OR_ARG, e))?;
    let cur_doc = parse_json_strict(&cur_text, 4).map_err(|c| {
        (
            exit_code::DATA_OR_ARG,
            format!("corrupt CURRENT pointer: {}", c.as_str()),
        )
    })?;
    let cur_obj = cur_doc.as_object().ok_or_else(|| {
        (
            exit_code::DATA_OR_ARG,
            "CURRENT pointer must be an object".to_string(),
        )
    })?;
    if cur_obj.get("schema").and_then(JsonValue::as_str) != Some(CURRENT_SCHEMA) {
        return Err((
            exit_code::VERSION_MISMATCH,
            "incompatible CURRENT pointer schema".to_string(),
        ));
    }
    let current_generation = cur_obj
        .get("generation")
        .and_then(JsonValue::as_u64)
        .filter(|g| *g > 0)
        .ok_or_else(|| {
            (
                exit_code::DATA_OR_ARG,
                "CURRENT pointer missing positive generation".to_string(),
            )
        })?;
    let previous_active_generation = cur_obj
        .get("previous_active")
        .and_then(JsonValue::as_u64)
        .unwrap_or(0);
    Ok((current_generation, previous_active_generation))
}

fn write_pointer_file(path: &Path, generation: u64, previous_active: u64) -> Result<(), String> {
    let text = format!(
        "{{\n  \"schema\": \"{CURRENT_SCHEMA}\",\n  \"generation\": {generation},\n  \"previous_active\": {previous_active}\n}}\n"
    );
    atomic_write_file(path, text.as_bytes())
}

fn remove_entry_no_follow(path: &Path) -> Result<(), String> {
    let meta = match fs::symlink_metadata(path) {
        Ok(m) => m,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(_) => return Err("failed inspecting staging entry".to_string()),
    };
    if meta.file_type().is_symlink() || meta.file_type().is_file() {
        fs::remove_file(path).map_err(|_| "failed removing staging entry".to_string())
    } else if meta.file_type().is_dir() {
        fs::remove_dir_all(path).map_err(|_| "failed removing staging directory".to_string())
    } else {
        fs::remove_file(path).map_err(|_| "failed removing staging entry".to_string())
    }
}

fn format_manifest_json(
    gen: &JournalGeneration,
    effective_lifecycle: &str,
    state_bytes: u64,
    state_sha256: &str,
) -> String {
    format!(
        "{{\n  \"schema\": \"{}\",\n  \"generation\": {},\n  \"parent_generation\": {},\n  \"model_fingerprint\": \"{}\",\n  \"objective\": \"{}\",\n  \"lifecycle\": \"{}\",\n  \"global_step\": {},\n  \"epoch\": {},\n  \"sampler_cursor\": {},\n  \"rng_seed\": {},\n  \"adam_step\": {},\n  \"grad_accumulation_steps\": {},\n  \"has_eval_loss\": {},\n  \"eval_loss\": {},\n  \"state_bytes\": {},\n  \"state_sha256\": \"{}\"\n}}\n",
        json_escape(&gen.schema),
        gen.generation,
        gen.parent_generation,
        json_escape(&gen.model_fingerprint),
        json_escape(&gen.objective),
        json_escape(effective_lifecycle),
        gen.global_step,
        gen.epoch,
        gen.sampler_cursor,
        gen.rng_seed,
        gen.adam_step,
        gen.grad_accumulation_steps,
        gen.has_eval_loss,
        gen.eval_loss,
        state_bytes,
        json_escape(state_sha256),
    )
}

/// Exclusive cross-process writer lock stored at `<job_dir>/.localtune.writer.lock`.
///
/// Created atomically with `create_new(true)` so concurrent writer processes
/// refuse cleanly before mutating `CURRENT` or staging directories.
#[derive(Debug)]
pub struct JobWriteLock {
    path: PathBuf,
}

impl Drop for JobWriteLock {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

/// Crash-safe generation journal backed by `<job_dir>/CURRENT` and `gen-<N>/`.
#[derive(Debug, Clone)]
pub struct CheckpointJournal {
    job_dir: PathBuf,
}

impl CheckpointJournal {
    /// Construct a journal handle targeting `job_dir`.
    pub fn new(job_dir: impl Into<PathBuf>) -> Self {
        Self {
            job_dir: job_dir.into(),
        }
    }

    /// Borrow the underlying job directory path.
    pub fn job_dir(&self) -> &Path {
        &self.job_dir
    }

    /// Atomically acquire the cross-process writer lock for `job_dir`.
    ///
    /// Rejects symlink job directories and refuses if another writer already holds
    /// `.localtune.writer.lock`. Creates `job_dir` only when it does not yet exist.
    pub fn acquire_writer_lock(&self) -> Result<JobWriteLock, (i32, String)> {
        match fs::symlink_metadata(&self.job_dir) {
            Ok(meta) => {
                if !meta.file_type().is_dir() {
                    return Err((
                        exit_code::DATA_OR_ARG,
                        "job path must be a non-symlink directory".to_string(),
                    ));
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                fs::create_dir_all(&self.job_dir).map_err(|_| {
                    (
                        exit_code::IO_OR_INTERNAL,
                        "failed to create job directory".to_string(),
                    )
                })?;
            }
            Err(_) => {
                return Err((
                    exit_code::IO_OR_INTERNAL,
                    "failed inspecting job directory".to_string(),
                ));
            }
        }
        let lock_path = self.job_dir.join(WRITER_LOCK_FILE);
        let mut f = match fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&lock_path)
        {
            Ok(file) => file,
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                return Err((
                    exit_code::DATA_OR_ARG,
                    "job directory is locked by another writer process".to_string(),
                ));
            }
            Err(_) => {
                return Err((
                    exit_code::IO_OR_INTERNAL,
                    "failed creating job writer lock".to_string(),
                ));
            }
        };
        let _ = writeln!(f, "pid={}", std::process::id());
        let _ = f.sync_all();
        Ok(JobWriteLock { path: lock_path })
    }

    fn gen_dir(&self, generation: u64) -> PathBuf {
        self.job_dir.join(format!("gen-{generation}"))
    }

    fn current_path(&self) -> PathBuf {
        self.job_dir.join("CURRENT")
    }

    fn ensure_non_symlink_job_dir(&self) -> Result<(), (i32, String)> {
        let meta = fs::symlink_metadata(&self.job_dir).map_err(|_| {
            (
                exit_code::DATA_OR_ARG,
                "job directory does not exist".to_string(),
            )
        })?;
        if !meta.file_type().is_dir() {
            return Err((
                exit_code::DATA_OR_ARG,
                "job path must be a non-symlink directory".to_string(),
            ));
        }
        Ok(())
    }

    /// Create `job_dir` if absent and remove leftover `*.staging` entries without following symlinks.
    pub fn initialize_and_recover(&self) -> Result<u64, (i32, String)> {
        if self.job_dir.as_os_str().is_empty() {
            return Err((
                exit_code::DATA_OR_ARG,
                "job directory must not be empty".to_string(),
            ));
        }
        if let Ok(meta) = fs::symlink_metadata(&self.job_dir) {
            if !meta.file_type().is_dir() {
                return Err((
                    exit_code::DATA_OR_ARG,
                    "job path must be a non-symlink directory".to_string(),
                ));
            }
        } else {
            fs::create_dir_all(&self.job_dir).map_err(|_| {
                (
                    exit_code::IO_OR_INTERNAL,
                    "failed to create job directory".to_string(),
                )
            })?;
        }

        let mut orphans_removed = 0u64;
        let entries = fs::read_dir(&self.job_dir).map_err(|_| {
            (
                exit_code::IO_OR_INTERNAL,
                "failed reading job directory".to_string(),
            )
        })?;
        for entry in entries.flatten() {
            let name_os = entry.file_name();
            if let Some(name) = name_os.to_str() {
                if name.len() > 8
                    && name.ends_with(".staging")
                    && remove_entry_no_follow(&entry.path()).is_ok()
                {
                    orphans_removed += 1;
                }
            }
        }
        Ok(orphans_removed)
    }

    /// Stage, write, verify, and finalize a generation; promotes `CURRENT` when requested or absent.
    pub fn commit_generation(
        &self,
        gen: &JournalGeneration,
        promote_active: bool,
    ) -> Result<(), (i32, String)> {
        if gen.generation == 0 || gen.schema != JOURNAL_SCHEMA {
            return Err((
                exit_code::VERSION_MISMATCH,
                "invalid journal generation or schema version".to_string(),
            ));
        }
        if !gen.eval_loss.is_finite() {
            return Err((
                exit_code::DATA_OR_ARG,
                "eval_loss must be finite".to_string(),
            ));
        }
        if let Ok(meta) = fs::symlink_metadata(&self.job_dir) {
            if !meta.file_type().is_dir() {
                return Err((
                    exit_code::DATA_OR_ARG,
                    "job path must be a non-symlink directory".to_string(),
                ));
            }
        }

        let final_dir = self.gen_dir(gen.generation);
        let staging_dir = self.job_dir.join(format!("gen-{}.staging", gen.generation));
        let _ = remove_entry_no_follow(&staging_dir);
        fs::create_dir_all(&staging_dir).map_err(|_| {
            (
                exit_code::IO_OR_INTERNAL,
                "failed to create staging generation directory".to_string(),
            )
        })?;

        let state_blob = match serialize_state(gen) {
            Ok(b) => b,
            Err(e) => {
                let _ = remove_entry_no_follow(&staging_dir);
                return Err((exit_code::DATA_OR_ARG, e));
            }
        };
        let state_sha = sha256_hex(&state_blob);
        if let Err(e) = atomic_write_file(&staging_dir.join("state.bin"), &state_blob) {
            let _ = remove_entry_no_follow(&staging_dir);
            return Err((exit_code::IO_OR_INTERNAL, e));
        }

        let effective_lifecycle = if promote_active && gen.lifecycle != "paused" {
            "active"
        } else {
            gen.lifecycle.as_str()
        };
        let manifest_text = format_manifest_json(
            gen,
            effective_lifecycle,
            state_blob.len() as u64,
            &state_sha,
        );
        if (manifest_text.len() as u64) > MAX_MANIFEST_BYTES {
            let _ = remove_entry_no_follow(&staging_dir);
            return Err((
                exit_code::DATA_OR_ARG,
                "manifest.json exceeds size limit".to_string(),
            ));
        }
        if let Err(e) =
            atomic_write_file(&staging_dir.join("manifest.json"), manifest_text.as_bytes())
        {
            let _ = remove_entry_no_follow(&staging_dir);
            return Err((exit_code::IO_OR_INTERNAL, e));
        }

        if fs::symlink_metadata(&final_dir).is_ok() {
            let _ = remove_entry_no_follow(&staging_dir);
            return Err((
                exit_code::DATA_OR_ARG,
                "generation directory already exists".to_string(),
            ));
        }
        if fs::rename(&staging_dir, &final_dir).is_err() {
            let _ = remove_entry_no_follow(&staging_dir);
            return Err((
                exit_code::IO_OR_INTERNAL,
                "failed finalizing generation directory".to_string(),
            ));
        }
        sync_dir_best_effort(&self.job_dir);

        // Re-read and SHA-256 verify before updating CURRENT.
        self.load_generation(gen.generation, &gen.model_fingerprint)?;

        let existing = read_pointer_file(&self.current_path()).ok();
        if promote_active || existing.is_none() {
            let prev_active = if promote_active {
                existing.map(|(cur, _)| cur).unwrap_or(0)
            } else {
                0
            };
            write_pointer_file(&self.current_path(), gen.generation, prev_active)
                .map_err(|e| (exit_code::IO_OR_INTERNAL, e))?;
        }
        Ok(())
    }

    /// Load and verify a specific generation number and optional model fingerprint.
    pub fn load_generation(
        &self,
        generation: u64,
        expected_fp: &str,
    ) -> Result<JournalGeneration, (i32, String)> {
        if generation == 0 {
            return Err((
                exit_code::DATA_OR_ARG,
                "generation must be positive".to_string(),
            ));
        }
        self.ensure_non_symlink_job_dir()?;
        let gdir = self.gen_dir(generation);
        let gmeta = fs::symlink_metadata(&gdir).map_err(|_| {
            (
                exit_code::DATA_OR_ARG,
                "generation directory does not exist".to_string(),
            )
        })?;
        if !gmeta.file_type().is_dir() {
            return Err((
                exit_code::DATA_OR_ARG,
                "generation path must be a non-symlink directory".to_string(),
            ));
        }

        let man_text = read_small_text(&gdir.join("manifest.json"), MAX_MANIFEST_BYTES)
            .map_err(|e| (exit_code::DATA_OR_ARG, e))?;
        let man_doc = parse_json_strict(&man_text, 8).map_err(|c| {
            (
                exit_code::DATA_OR_ARG,
                format!("corrupt manifest.json: {}", c.as_str()),
            )
        })?;
        let man_obj = man_doc.as_object().ok_or_else(|| {
            (
                exit_code::DATA_OR_ARG,
                "manifest.json must be an object".to_string(),
            )
        })?;
        if man_obj.get("schema").and_then(JsonValue::as_str) != Some(JOURNAL_SCHEMA) {
            return Err((
                exit_code::VERSION_MISMATCH,
                "incompatible journal manifest schema".to_string(),
            ));
        }
        let expected_bytes = man_obj
            .get("state_bytes")
            .and_then(JsonValue::as_u64)
            .ok_or_else(|| {
                (
                    exit_code::DATA_OR_ARG,
                    "manifest missing state_bytes".to_string(),
                )
            })?;
        let expected_sha = man_obj
            .get("state_sha256")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| {
                (
                    exit_code::DATA_OR_ARG,
                    "manifest missing state_sha256".to_string(),
                )
            })?;
        let model_fingerprint = man_obj
            .get("model_fingerprint")
            .and_then(JsonValue::as_str)
            .unwrap_or("")
            .to_string();
        if !expected_fp.is_empty() && model_fingerprint != expected_fp {
            return Err((
                exit_code::DATA_OR_ARG,
                "checkpoint model fingerprint mismatch".to_string(),
            ));
        }

        let sraw = read_regular_bytes_bounded(&gdir.join("state.bin"), MAX_STATE_BYTES)
            .map_err(|e| (exit_code::DATA_OR_ARG, e))?;
        if (sraw.len() as u64) != expected_bytes {
            return Err((
                exit_code::DATA_OR_ARG,
                "state.bin byte length mismatch".to_string(),
            ));
        }
        if sha256_hex(&sraw) != expected_sha {
            return Err((
                exit_code::DATA_OR_ARG,
                "state.bin SHA-256 checksum mismatch".to_string(),
            ));
        }

        let mut parsed = deserialize_state(&sraw).map_err(|e| (exit_code::DATA_OR_ARG, e))?;
        parsed.schema = JOURNAL_SCHEMA.to_string();
        parsed.generation = man_obj
            .get("generation")
            .and_then(JsonValue::as_u64)
            .unwrap_or(generation);
        parsed.parent_generation = man_obj
            .get("parent_generation")
            .and_then(JsonValue::as_u64)
            .unwrap_or(0);
        parsed.model_fingerprint = model_fingerprint;
        parsed.objective = man_obj
            .get("objective")
            .and_then(JsonValue::as_str)
            .unwrap_or("")
            .to_string();
        parsed.lifecycle = man_obj
            .get("lifecycle")
            .and_then(JsonValue::as_str)
            .unwrap_or("candidate")
            .to_string();
        parsed.global_step = man_obj
            .get("global_step")
            .and_then(JsonValue::as_u64)
            .unwrap_or(0);
        parsed.epoch = man_obj
            .get("epoch")
            .and_then(JsonValue::as_u64)
            .unwrap_or(0);
        parsed.sampler_cursor = man_obj
            .get("sampler_cursor")
            .and_then(JsonValue::as_u64)
            .unwrap_or(0);
        parsed.rng_seed = man_obj
            .get("rng_seed")
            .and_then(JsonValue::as_u64)
            .unwrap_or(42);
        parsed.adam_step = man_obj
            .get("adam_step")
            .and_then(JsonValue::as_u64)
            .unwrap_or(0);
        parsed.grad_accumulation_steps = man_obj
            .get("grad_accumulation_steps")
            .and_then(JsonValue::as_i64)
            .and_then(|v| i32::try_from(v).ok())
            .unwrap_or(1);
        parsed.has_eval_loss = man_obj
            .get("has_eval_loss")
            .and_then(JsonValue::as_bool)
            .unwrap_or(false);
        parsed.eval_loss = man_obj
            .get("eval_loss")
            .and_then(JsonValue::as_f64)
            .unwrap_or(0.0);
        Ok(parsed)
    }

    /// Load and verify the generation currently referenced by `CURRENT`.
    pub fn load_current(&self, expected_fp: &str) -> Result<JournalGeneration, (i32, String)> {
        self.ensure_non_symlink_job_dir()?;
        let (cur, _) = read_pointer_file(&self.current_path())?;
        self.load_generation(cur, expected_fp)
    }

    /// Atomically flip `CURRENT` to a verified generation (preserving `previous_active` on re-activation).
    pub fn activate_generation(&self, generation: u64) -> Result<(), (i32, String)> {
        self.load_generation(generation, "")?;
        let (cur, cur_prev) = read_pointer_file(&self.current_path()).unwrap_or((0, 0));
        let prev_active = if cur == generation { cur_prev } else { cur };
        write_pointer_file(&self.current_path(), generation, prev_active)
            .map_err(|e| (exit_code::IO_OR_INTERNAL, e))
    }

    /// Atomically restore `CURRENT` to `previous_active` after verifying the rollback target.
    pub fn rollback(&self) -> Result<(), (i32, String)> {
        self.ensure_non_symlink_job_dir()?;
        let (_, prev) = read_pointer_file(&self.current_path())?;
        if prev == 0 {
            return Err((
                exit_code::DATA_OR_ARG,
                "no previous active generation available for rollback".to_string(),
            ));
        }
        self.load_generation(prev, "")?;
        write_pointer_file(&self.current_path(), prev, 0)
            .map_err(|e| (exit_code::IO_OR_INTERNAL, e))
    }

    /// Delete the job directory and all generations (requires explicit confirmation).
    pub fn delete_all(&self, confirm_synthetic: bool) -> Result<(), (i32, String)> {
        if !confirm_synthetic {
            return Err((
                exit_code::DATA_OR_ARG,
                "erase requires explicit confirmation".to_string(),
            ));
        }
        let meta = fs::symlink_metadata(&self.job_dir).map_err(|_| {
            (
                exit_code::DATA_OR_ARG,
                "job directory does not exist".to_string(),
            )
        })?;
        if meta.file_type().is_symlink() {
            return Err((
                exit_code::DATA_OR_ARG,
                "refusing to erase symbolic link".to_string(),
            ));
        }
        if !meta.file_type().is_dir() {
            return Err((
                exit_code::DATA_OR_ARG,
                "job path must be a non-symlink directory".to_string(),
            ));
        }
        fs::remove_dir_all(&self.job_dir).map_err(|_| {
            (
                exit_code::IO_OR_INTERNAL,
                "failed erasing job directory".to_string(),
            )
        })
    }

    /// Return whether `CURRENT` exists and parses cleanly.
    pub fn has_current(&self) -> bool {
        read_pointer_file(&self.current_path()).is_ok()
    }

    /// Return the current generation ID (`0` if absent or invalid).
    pub fn current_generation(&self) -> u64 {
        read_pointer_file(&self.current_path())
            .map(|(cur, _)| cur)
            .unwrap_or(0)
    }

    /// Return the previous active rollback generation ID (`0` if absent or invalid).
    pub fn previous_active_generation(&self) -> u64 {
        read_pointer_file(&self.current_path())
            .map(|(_, prev)| prev)
            .unwrap_or(0)
    }
}

/// Verify integrity of a LocalTune durable checkpoint journal directory.
pub fn verify_journal_dir(job_dir: &Path) -> Result<JournalReport, (i32, String)> {
    let meta = fs::symlink_metadata(job_dir).map_err(|_| {
        (
            exit_code::DATA_OR_ARG,
            "job directory does not exist".to_string(),
        )
    })?;
    if !meta.file_type().is_dir() {
        return Err((
            exit_code::DATA_OR_ARG,
            "job path must be a non-symlink directory".to_string(),
        ));
    }

    let mut orphan_staging_dirs = 0usize;
    if let Ok(entries) = fs::read_dir(job_dir) {
        for entry in entries.flatten() {
            if let Some(name) = entry.file_name().to_str() {
                if name.ends_with(".staging") {
                    orphan_staging_dirs += 1;
                }
            }
        }
    }

    let (current_generation, previous_active_generation) =
        read_pointer_file(&job_dir.join("CURRENT"))?;

    let gdir = job_dir.join(format!("gen-{current_generation}"));
    let man_text = read_small_text(&gdir.join("manifest.json"), MAX_MANIFEST_BYTES)
        .map_err(|e| (exit_code::DATA_OR_ARG, e))?;
    let man_doc = parse_json_strict(&man_text, 8).map_err(|c| {
        (
            exit_code::DATA_OR_ARG,
            format!("corrupt manifest.json: {}", c.as_str()),
        )
    })?;
    let man_obj = man_doc.as_object().ok_or_else(|| {
        (
            exit_code::DATA_OR_ARG,
            "manifest.json must be an object".to_string(),
        )
    })?;
    if man_obj.get("schema").and_then(JsonValue::as_str) != Some(JOURNAL_SCHEMA) {
        return Err((
            exit_code::VERSION_MISMATCH,
            "incompatible journal manifest schema".to_string(),
        ));
    }
    let expected_bytes = man_obj
        .get("state_bytes")
        .and_then(JsonValue::as_u64)
        .ok_or_else(|| {
            (
                exit_code::DATA_OR_ARG,
                "manifest missing state_bytes".to_string(),
            )
        })?;
    let expected_sha = man_obj
        .get("state_sha256")
        .and_then(JsonValue::as_str)
        .ok_or_else(|| {
            (
                exit_code::DATA_OR_ARG,
                "manifest missing state_sha256".to_string(),
            )
        })?;

    let (actual_bytes, actual_sha) = sha256_file_bounded(&gdir.join("state.bin"), MAX_STATE_BYTES)
        .map_err(|e| (exit_code::DATA_OR_ARG, e))?;
    if actual_bytes != expected_bytes {
        return Err((
            exit_code::DATA_OR_ARG,
            "state.bin byte length mismatch".to_string(),
        ));
    }
    if actual_sha != expected_sha {
        return Err((
            exit_code::DATA_OR_ARG,
            "state.bin SHA-256 checksum mismatch".to_string(),
        ));
    }

    Ok(JournalReport {
        current_generation,
        previous_active_generation,
        objective: man_obj
            .get("objective")
            .and_then(JsonValue::as_str)
            .unwrap_or("unknown")
            .to_string(),
        lifecycle: man_obj
            .get("lifecycle")
            .and_then(JsonValue::as_str)
            .unwrap_or("unknown")
            .to_string(),
        global_step: man_obj
            .get("global_step")
            .and_then(JsonValue::as_u64)
            .unwrap_or(0),
        adam_step: man_obj
            .get("adam_step")
            .and_then(JsonValue::as_u64)
            .unwrap_or(0),
        state_bytes: actual_bytes,
        state_sha256: actual_sha,
        orphan_staging_dirs,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(label: &str) -> Self {
            let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "localtune_journal_test_{label}_{}_{}",
                std::process::id(),
                id
            ));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).unwrap();
            Self(path)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn sample_gen(generation: u64, lifecycle: &str) -> JournalGeneration {
        JournalGeneration {
            generation,
            parent_generation: generation.saturating_sub(1),
            schema: JOURNAL_SCHEMA.to_string(),
            model_fingerprint: "deadbeef".to_string(),
            objective: "sft_lora".to_string(),
            lifecycle: lifecycle.to_string(),
            global_step: generation,
            epoch: 0,
            sampler_cursor: generation * 2,
            rng_seed: 42,
            adam_step: generation,
            grad_accumulation_steps: 2,
            sampler_order: vec![2, 0, 1],
            has_eval_loss: true,
            eval_loss: 1.25,
            adapter_tensors: vec![TensorSnapshot {
                name: "h.0.attn.c_attn.lora_A".to_string(),
                shape: vec![2, 16],
                data: vec![0.1, -0.25, 3.5, 0.0],
            }],
            adam_slots: vec![AdamSlotSnapshot {
                name: "h.0.attn.c_attn.lora_A".to_string(),
                m: vec![0.01, -0.02, 0.03, 0.04],
                v: vec![0.001, 0.002, 0.003, 0.004],
            }],
        }
    }

    #[test]
    fn jlt1_roundtrip() {
        let orig = sample_gen(1, "candidate");
        let blob = serialize_state(&orig).unwrap();
        assert_eq!(&blob[..4], b"JLT1");
        let parsed = deserialize_state(&blob).unwrap();
        assert_eq!(parsed.adapter_tensors, orig.adapter_tensors);
        assert_eq!(parsed.adam_slots, orig.adam_slots);
        assert_eq!(parsed.sampler_order, orig.sampler_order);
    }

    #[test]
    fn jlt1_rejects_corrupt_magic_truncation_trailing_and_mismatch() {
        let blob = serialize_state(&sample_gen(1, "candidate")).unwrap();

        let mut bad_magic = blob.clone();
        bad_magic[0] = b'X';
        assert!(deserialize_state(&bad_magic).is_err());

        assert!(deserialize_state(&blob[..blob.len() - 1]).is_err());
        assert!(deserialize_state(&blob[..3]).is_err());

        let mut trailing = blob.clone();
        trailing.push(0xAA);
        assert!(deserialize_state(&trailing).is_err());

        let mut bad_count = Vec::new();
        bad_count.extend_from_slice(&JLT1_MAGIC.to_le_bytes());
        bad_count.extend_from_slice(&(MAX_COUNT as u32 + 1).to_le_bytes());
        assert!(deserialize_state(&bad_count).is_err());

        // Construct valid header with v_count != m_count.
        let mut mismatch = Vec::new();
        mismatch.extend_from_slice(&JLT1_MAGIC.to_le_bytes());
        mismatch.extend_from_slice(&0u32.to_le_bytes()); // n_tensors
        mismatch.extend_from_slice(&1u32.to_le_bytes()); // n_slots
        mismatch.extend_from_slice(&1u32.to_le_bytes()); // name_len
        mismatch.extend_from_slice(b"a");
        mismatch.extend_from_slice(&1u64.to_le_bytes()); // m_count = 1
        mismatch.extend_from_slice(&1.0f32.to_le_bytes());
        mismatch.extend_from_slice(&2u64.to_le_bytes()); // v_count = 2
        mismatch.extend_from_slice(&1.0f32.to_le_bytes());
        mismatch.extend_from_slice(&2.0f32.to_le_bytes());
        mismatch.extend_from_slice(&0u64.to_le_bytes()); // n_order
        assert!(deserialize_state(&mismatch).is_err());
    }

    #[test]
    fn orphan_recovery_sha_mismatch_and_fingerprint_check() {
        let tmp = TempDir::new("recover_sha");
        let orphan = tmp.0.join("gen-9.staging");
        fs::create_dir_all(&orphan).unwrap();
        fs::write(orphan.join("partial"), b"abc").unwrap();

        let journal = CheckpointJournal::new(&tmp.0);
        let removed = journal.initialize_and_recover().unwrap();
        assert_eq!(removed, 1);
        assert!(!orphan.exists());

        let g1 = sample_gen(1, "candidate");
        journal.commit_generation(&g1, false).unwrap();

        let fp_err = journal.load_current("other_fp").unwrap_err();
        assert_eq!(fp_err.0, exit_code::DATA_OR_ARG);

        let report = verify_journal_dir(&tmp.0).unwrap();
        assert_eq!(report.current_generation, 1);
        assert_eq!(report.orphan_staging_dirs, 0);

        let state_path = tmp.0.join("gen-1").join("state.bin");
        let mut bytes = fs::read(&state_path).unwrap();
        let last = bytes.len() - 1;
        bytes[last] ^= 0xFF;
        fs::write(&state_path, &bytes).unwrap();

        let sha_err = journal.load_current("deadbeef").unwrap_err();
        assert_eq!(sha_err.0, exit_code::DATA_OR_ARG);
        assert!(verify_journal_dir(&tmp.0).is_err());
    }

    #[test]
    fn pause_lifecycle_activate_previous_active_and_rollback() {
        let tmp = TempDir::new("lifecycle");
        let journal = CheckpointJournal::new(&tmp.0);
        journal.initialize_and_recover().unwrap();

        let g1 = sample_gen(1, "paused");
        journal.commit_generation(&g1, true).unwrap();
        let loaded1 = journal.load_current("deadbeef").unwrap();
        assert_eq!(loaded1.lifecycle, "paused");
        assert_eq!(journal.current_generation(), 1);
        assert_eq!(journal.previous_active_generation(), 0);

        let g2 = sample_gen(2, "candidate");
        journal.commit_generation(&g2, false).unwrap();
        assert_eq!(journal.current_generation(), 1);

        journal.activate_generation(2).unwrap();
        assert_eq!(journal.current_generation(), 2);
        assert_eq!(journal.previous_active_generation(), 1);

        // Re-activating the current generation must preserve previous_active.
        journal.activate_generation(2).unwrap();
        assert_eq!(journal.current_generation(), 2);
        assert_eq!(journal.previous_active_generation(), 1);

        journal.rollback().unwrap();
        assert_eq!(journal.current_generation(), 1);
        assert_eq!(journal.previous_active_generation(), 0);

        assert!(journal.delete_all(false).is_err());
        assert!(tmp.0.exists());
        journal.delete_all(true).unwrap();
        assert!(!tmp.0.exists());
    }

    #[test]
    fn writer_lock_excludes_concurrent_writers_and_releases_on_drop() {
        let dir = std::env::temp_dir().join(format!("lt_rs_lock_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let journal = CheckpointJournal::new(&dir);
        let first = journal.acquire_writer_lock().unwrap();
        let err = journal.acquire_writer_lock().unwrap_err();
        assert_eq!(err.0, exit_code::DATA_OR_ARG);
        assert!(err.1.contains("locked"));
        drop(first);
        let second = journal.acquire_writer_lock().unwrap();
        drop(second);
        let _ = fs::remove_dir_all(&dir);
    }
}
