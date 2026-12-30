// SPDX-License-Identifier: Apache-2.0
//! Bounded pre-flight model directory inspector (`#![forbid(unsafe_code)]`).
//!
//! Validates `config.json`, `tokenizer.json`/`vocab.json`, and `safetensors`
//! headers (single-file or sharded index) without allocating weight buffers.

#![forbid(unsafe_code)]

use crate::json_lite::{parse_json_strict, JsonValue};
use crate::sha256::sha256_hex;
use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

const MAX_CONFIG_BYTES: u64 = 1024 * 1024;
const MAX_INDEX_BYTES: u64 = 16 * 1024 * 1024;
const MAX_HEADER_BYTES: u64 = 64 * 1024 * 1024;

/// Sanitized model inspection summary matching `ModelInspection` fields.
#[derive(Debug, Clone)]
pub struct ModelInspection {
    /// Raw `model_type` string from `config.json`.
    pub model_type: String,
    /// Normalized architecture family (`gpt2`, `gemma`, `qwen`, `llama`).
    pub family: &'static str,
    /// Whether embeddings and LM head are tied.
    pub tie_word_embeddings: bool,
    /// Whether `tokenizer.json` exists.
    pub has_tokenizer_json: bool,
    /// Whether both `vocab.json` and `merges.txt` exist.
    pub has_vocab_merges: bool,
    /// Whether `model.safetensors.index.json` exists.
    pub has_sharded_index: bool,
    /// Whether `model.safetensors` exists.
    pub has_single_safetensors: bool,
    /// Hidden width.
    pub hidden_size: i64,
    /// Number of transformer layers.
    pub num_hidden_layers: i64,
    /// Number of query attention heads.
    pub num_attention_heads: i64,
    /// Number of key/value heads.
    pub num_key_value_heads: i64,
    /// Vocabulary size.
    pub vocab_size: i64,
    /// Maximum context length.
    pub max_position_embeddings: i64,
    /// Validated shard count.
    pub shard_count: usize,
    /// Total tensors discovered across headers.
    pub tensor_count: usize,
    /// Total raw tensor payload bytes.
    pub total_tensor_bytes: u64,
    /// Conservative FP32 equivalent weight bytes.
    pub estimated_fp32_bytes: u64,
    /// Distinct tensor dtype tags observed.
    pub dtypes: Vec<String>,
    /// Deterministic SHA-256 fingerprint for journal compatibility checks.
    pub fingerprint: String,
}

/// Sanitized inspection error (never echoes raw filesystem paths).
#[derive(Debug, Clone)]
pub struct InspectError {
    /// Exit code (`2` for invalid/data error, `3` for unsupported, `5` for I/O).
    pub exit_code: i32,
    /// Short machine-readable code string.
    pub code: &'static str,
    /// Safe sanitized message.
    pub message: String,
}

fn err(exit_code: i32, code: &'static str, message: impl Into<String>) -> InspectError {
    InspectError {
        exit_code,
        code,
        message: message.into(),
    }
}

fn read_regular_bounded(path: &Path, max_bytes: u64) -> Result<Vec<u8>, InspectError> {
    let meta = fs::symlink_metadata(path).map_err(|e| {
        if e.kind() == std::io::ErrorKind::NotFound {
            err(2, "invalid_argument", "required model file is missing")
        } else {
            err(5, "io_error", "unable to access model metadata file")
        }
    })?;
    if !meta.file_type().is_file() {
        return Err(err(2, "data_error", "model asset must be a regular file"));
    }
    if meta.len() > max_bytes {
        return Err(err(
            2,
            "data_error",
            "model metadata file exceeds size limit",
        ));
    }
    fs::read(path).map_err(|_| err(5, "io_error", "failed reading model metadata file"))
}

fn is_safe_shard_name(name: &str) -> bool {
    if name.is_empty() || name.starts_with('/') || name.starts_with('\\') {
        return false;
    }
    if name.contains("..") || name.contains(':') || name.contains('\0') {
        return false;
    }
    !name.contains('/') && !name.contains('\\')
}

fn dtype_bytes(dtype: &str) -> Option<(u64, u64)> {
    // Returns (stored_bytes_per_elem, fp32_equiv_bytes_per_elem).
    match dtype {
        "F64" | "I64" | "U64" => Some((8, 8)),
        "F32" | "I32" | "U32" => Some((4, 4)),
        "F16" | "BF16" | "I16" | "U16" => Some((2, 4)),
        "I8" | "U8" | "F8_E4M3" | "F8_E5M2" | "BOOL" => Some((1, 4)),
        _ => None,
    }
}

fn parse_safetensors_header(
    path: &Path,
    dtypes: &mut BTreeSet<String>,
) -> Result<(usize, u64, u64), InspectError> {
    let meta = fs::symlink_metadata(path)
        .map_err(|_| err(5, "io_error", "referenced safetensors shard is missing"))?;
    if !meta.file_type().is_file() {
        return Err(err(
            2,
            "data_error",
            "safetensors shard must be a regular file",
        ));
    }
    let file_len = meta.len();
    if file_len < 8 {
        return Err(err(
            2,
            "data_error",
            "safetensors file truncated before header length",
        ));
    }
    let mut f =
        fs::File::open(path).map_err(|_| err(5, "io_error", "failed opening safetensors shard"))?;
    use std::io::Read;
    let mut len_buf = [0u8; 8];
    f.read_exact(&mut len_buf)
        .map_err(|_| err(5, "io_error", "failed reading safetensors header length"))?;
    let header_len = u64::from_le_bytes(len_buf);
    if header_len == 0 || header_len > MAX_HEADER_BYTES || header_len > file_len - 8 {
        return Err(err(
            2,
            "data_error",
            "safetensors header length is out of bounds",
        ));
    }
    let payload_len = file_len - 8 - header_len;
    let mut header_bytes = vec![0u8; header_len as usize];
    f.read_exact(&mut header_bytes)
        .map_err(|_| err(5, "io_error", "failed reading safetensors header payload"))?;
    let header_str = std::str::from_utf8(&header_bytes)
        .map_err(|_| err(2, "data_error", "safetensors header is not valid UTF-8"))?;
    let doc = parse_json_strict(header_str, 8).map_err(|c| {
        err(
            2,
            "data_error",
            format!("invalid safetensors header: {}", c.as_str()),
        )
    })?;
    let obj = doc
        .as_object()
        .ok_or_else(|| err(2, "data_error", "safetensors header must be a JSON object"))?;

    let mut tensor_count = 0usize;
    let mut total_bytes = 0u64;
    let mut fp32_bytes = 0u64;

    for (key, val) in obj {
        if key == "__metadata__" {
            continue;
        }
        let entry = val.as_object().ok_or_else(|| {
            err(
                2,
                "data_error",
                "safetensors tensor entry must be an object",
            )
        })?;
        let dtype = entry
            .get("dtype")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| err(2, "data_error", "tensor entry missing dtype string"))?;
        let (elem_bytes, fp32_elem) = dtype_bytes(dtype)
            .ok_or_else(|| err(2, "data_error", "unsupported safetensors tensor dtype"))?;
        dtypes.insert(dtype.to_string());

        let shape = entry
            .get("shape")
            .and_then(JsonValue::as_array)
            .ok_or_else(|| err(2, "data_error", "tensor entry missing shape array"))?;
        let mut numel = 1u64;
        for dim in shape {
            let d = dim
                .as_i64()
                .ok_or_else(|| err(2, "data_error", "tensor shape dimension must be integer"))?;
            if d < 0 {
                return Err(err(
                    2,
                    "data_error",
                    "tensor shape contains negative dimension",
                ));
            }
            numel = numel
                .checked_mul(d as u64)
                .ok_or_else(|| err(2, "data_error", "tensor shape element count overflow"))?;
        }
        let expected_bytes = numel
            .checked_mul(elem_bytes)
            .ok_or_else(|| err(2, "data_error", "tensor byte size overflow"))?;
        let expected_fp32 = numel
            .checked_mul(fp32_elem)
            .ok_or_else(|| err(2, "data_error", "tensor fp32 byte estimate overflow"))?;

        let offsets = entry
            .get("data_offsets")
            .and_then(JsonValue::as_array)
            .ok_or_else(|| err(2, "data_error", "tensor entry missing data_offsets"))?;
        if offsets.len() != 2 {
            return Err(err(
                2,
                "data_error",
                "tensor data_offsets must have length 2",
            ));
        }
        let start = offsets[0]
            .as_u64()
            .ok_or_else(|| err(2, "data_error", "invalid tensor data_offsets start"))?;
        let end = offsets[1]
            .as_u64()
            .ok_or_else(|| err(2, "data_error", "invalid tensor data_offsets end"))?;
        if end < start || end > payload_len || end - start != expected_bytes {
            return Err(err(
                2,
                "data_error",
                "tensor data_offsets mismatch or out of bounds",
            ));
        }

        tensor_count += 1;
        total_bytes = total_bytes
            .checked_add(expected_bytes)
            .ok_or_else(|| err(2, "data_error", "total tensor byte count overflow"))?;
        fp32_bytes = fp32_bytes
            .checked_add(expected_fp32)
            .ok_or_else(|| err(2, "data_error", "estimated fp32 byte count overflow"))?;
    }

    Ok((tensor_count, total_bytes, fp32_bytes))
}

fn opt_pos_i64(
    obj: &std::collections::BTreeMap<String, JsonValue>,
    key: &str,
) -> Result<i64, InspectError> {
    match obj.get(key) {
        None => Ok(0),
        Some(v) => {
            let n = v.as_i64().ok_or_else(|| {
                err(
                    2,
                    "data_error",
                    format!("config field '{key}' must be integer"),
                )
            })?;
            if n <= 0 {
                return Err(err(
                    2,
                    "data_error",
                    format!("config field '{key}' must be positive"),
                ));
            }
            Ok(n)
        }
    }
}

/// Inspect a local model directory safely before loading tensor weights.
pub fn inspect_model_dir(dir: &Path) -> Result<ModelInspection, InspectError> {
    let dir_meta = fs::symlink_metadata(dir)
        .map_err(|_| err(2, "invalid_argument", "model directory does not exist"))?;
    if !dir_meta.file_type().is_dir() {
        return Err(err(
            2,
            "invalid_argument",
            "model path must be a non-symlink directory",
        ));
    }

    let cfg_raw = read_regular_bounded(&dir.join("config.json"), MAX_CONFIG_BYTES)?;
    let cfg_str = std::str::from_utf8(&cfg_raw)
        .map_err(|_| err(2, "data_error", "config.json is not valid UTF-8"))?;
    let cfg_doc = parse_json_strict(cfg_str, 16).map_err(|c| {
        err(
            2,
            "data_error",
            format!("invalid config.json: {}", c.as_str()),
        )
    })?;
    let cfg_root = cfg_doc
        .as_object()
        .ok_or_else(|| err(2, "data_error", "config.json root must be an object"))?;

    let model_type = cfg_root
        .get("model_type")
        .and_then(JsonValue::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            err(
                2,
                "data_error",
                "config.json missing non-empty string model_type",
            )
        })?
        .to_string();
    let norm = model_type.to_ascii_lowercase();

    let (family, arch) = match norm.as_str() {
        "gpt2" => ("gpt2", cfg_root),
        "gemma3_text" => ("gemma", cfg_root),
        "qwen2" | "qwen3" | "qwen3_5_text" => ("qwen", cfg_root),
        "qwen3_5" => {
            let text_cfg = cfg_root
                .get("text_config")
                .and_then(JsonValue::as_object)
                .ok_or_else(|| {
                    err(
                        2,
                        "data_error",
                        "qwen3_5 config.json requires text_config object",
                    )
                })?;
            ("qwen", text_cfg)
        }
        "llama" => ("llama", cfg_root),
        _ => {
            return Err(err(
                3,
                "unsupported",
                "unsupported model_type in config.json",
            ))
        }
    };

    let tie_word_embeddings = match arch.get("tie_word_embeddings") {
        Some(v) => v
            .as_bool()
            .ok_or_else(|| err(2, "data_error", "tie_word_embeddings must be boolean"))?,
        None => family == "gpt2",
    };

    let (
        hidden_size,
        num_hidden_layers,
        num_attention_heads,
        num_key_value_heads,
        vocab_size,
        max_position_embeddings,
    ) = if family == "gpt2" {
        let h = opt_pos_i64(arch, "n_embd")?;
        let l = opt_pos_i64(arch, "n_layer")?;
        let a = opt_pos_i64(arch, "n_head")?;
        let v = opt_pos_i64(arch, "vocab_size")?;
        let pos = opt_pos_i64(arch, "n_positions")?;
        let ctx = opt_pos_i64(arch, "n_ctx")?;
        (h, l, a, a, v, if pos > 0 { pos } else { ctx })
    } else {
        let h = opt_pos_i64(arch, "hidden_size")?;
        let l = opt_pos_i64(arch, "num_hidden_layers")?;
        let a = opt_pos_i64(arch, "num_attention_heads")?;
        let kv = opt_pos_i64(arch, "num_key_value_heads")?;
        let v = opt_pos_i64(arch, "vocab_size")?;
        let pos = opt_pos_i64(arch, "max_position_embeddings")?;
        (h, l, a, kv, v, pos)
    };

    if num_attention_heads > 0
        && num_key_value_heads > 0
        && num_attention_heads % num_key_value_heads != 0
    {
        return Err(err(
            2,
            "data_error",
            "num_attention_heads must be divisible by num_key_value_heads",
        ));
    }

    let has_tokenizer_json = dir.join("tokenizer.json").is_file();
    let has_vocab_merges = dir.join("vocab.json").is_file() && dir.join("merges.txt").is_file();
    let index_path = dir.join("model.safetensors.index.json");
    let single_path = dir.join("model.safetensors");
    let has_sharded_index = index_path.exists();
    let has_single_safetensors = single_path.exists();

    let mut shard_names = BTreeSet::new();
    if has_sharded_index {
        let raw = read_regular_bounded(&index_path, MAX_INDEX_BYTES)?;
        let txt = std::str::from_utf8(&raw)
            .map_err(|_| err(2, "data_error", "safetensors index is not valid UTF-8"))?;
        let doc = parse_json_strict(txt, 8).map_err(|c| {
            err(
                2,
                "data_error",
                format!("invalid safetensors index: {}", c.as_str()),
            )
        })?;
        let wm = doc
            .as_object()
            .and_then(|m| m.get("weight_map"))
            .and_then(JsonValue::as_object)
            .ok_or_else(|| {
                err(
                    2,
                    "data_error",
                    "safetensors index missing weight_map object",
                )
            })?;
        if wm.is_empty() {
            return Err(err(
                2,
                "data_error",
                "safetensors index weight_map is empty",
            ));
        }
        for shard_val in wm.values() {
            let sname = shard_val
                .as_str()
                .ok_or_else(|| err(2, "data_error", "weight_map shard name must be string"))?;
            if !is_safe_shard_name(sname) {
                return Err(err(
                    2,
                    "data_error",
                    "unsafe shard filename in safetensors index",
                ));
            }
            shard_names.insert(sname.to_string());
        }
    } else if has_single_safetensors {
        shard_names.insert("model.safetensors".to_string());
    } else {
        return Err(err(
            5,
            "io_error",
            "missing model.safetensors or model.safetensors.index.json",
        ));
    }

    let mut dtypes_set = BTreeSet::new();
    let mut tensor_count = 0usize;
    let mut total_tensor_bytes = 0u64;
    let mut estimated_fp32_bytes = 0u64;

    for sname in &shard_names {
        let (cnt, bytes, fp32) = parse_safetensors_header(&dir.join(sname), &mut dtypes_set)?;
        tensor_count += cnt;
        total_tensor_bytes = total_tensor_bytes
            .checked_add(bytes)
            .ok_or_else(|| err(2, "data_error", "total tensor bytes overflow"))?;
        estimated_fp32_bytes = estimated_fp32_bytes
            .checked_add(fp32)
            .ok_or_else(|| err(2, "data_error", "estimated fp32 bytes overflow"))?;
    }

    let fp_src = format!(
        "{model_type}|{hidden_size}|{num_hidden_layers}|{vocab_size}|{tensor_count}|{total_tensor_bytes}"
    );
    let fingerprint = sha256_hex(fp_src.as_bytes());

    Ok(ModelInspection {
        model_type,
        family,
        tie_word_embeddings,
        has_tokenizer_json,
        has_vocab_merges,
        has_sharded_index,
        has_single_safetensors,
        hidden_size,
        num_hidden_layers,
        num_attention_heads,
        num_key_value_heads,
        vocab_size,
        max_position_embeddings,
        shard_count: shard_names.len(),
        tensor_count,
        total_tensor_bytes,
        estimated_fp32_bytes,
        dtypes: dtypes_set.into_iter().collect(),
        fingerprint,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

    struct TempDirGuard(PathBuf);

    impl TempDirGuard {
        fn new(label: &str) -> Self {
            let seq = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "localtune_inspector_test_{}_{}_{}",
                std::process::id(),
                seq,
                label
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

    #[test]
    fn missing_weights_and_index_returns_io_error_exit_5() {
        let tmp = TempDirGuard::new("missing_safetensors");
        fs::write(
            tmp.path().join("config.json"),
            r#"{"model_type":"gpt2","n_embd":64,"n_layer":2,"n_head":2,"vocab_size":128,"n_positions":64}"#,
        )
        .expect("write config.json");
        fs::write(tmp.path().join("tokenizer.json"), "{}").expect("write tokenizer.json");

        let e = inspect_model_dir(tmp.path()).expect_err("expected missing weights error");
        assert_eq!(e.exit_code, 5);
        assert_eq!(e.code, "io_error");
        assert_eq!(
            e.message,
            "missing model.safetensors or model.safetensors.index.json"
        );
    }
}
