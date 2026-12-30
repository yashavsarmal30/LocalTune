// SPDX-License-Identifier: Apache-2.0
//! Safe bounded SafeTensors tensor payload loader (`#![forbid(unsafe_code)]`).
//!
//! Supports single-file `model.safetensors` checkpoints and sharded
//! `model.safetensors.index.json` layouts strictly offline. Rejects symlinks,
//! unsafe shard filenames, oversized metadata headers, overlapping or truncated
//! byte spans, integer overflows, and budgets exceeding `max_total_bytes`.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use crate::json_lite::{parse_json_strict, JsonValue};
use crate::tensor::{bf16_to_f32, f16_to_f32};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

const MAX_INDEX_BYTES: u64 = 16 * 1024 * 1024;
const MAX_HEADER_BYTES: u64 = 64 * 1024 * 1024;
const DECODE_CHUNK_BYTES: usize = 64 * 1024;

/// A tensor decoded into row-major FP32 storage.
#[derive(Debug, Clone, PartialEq)]
pub struct LoadedTensor {
    /// Full tensor name from the SafeTensors header.
    pub name: String,
    /// Tensor dimensions in row-major order.
    pub shape: Vec<usize>,
    /// Decoded FP32 elements in row-major order.
    pub data: Vec<f32>,
}

impl LoadedTensor {
    /// Transpose a 2-D tensor from `[rows, cols]` to `[cols, rows]`.
    ///
    /// Useful when converting HuggingFace linear weights (`[out, in]`) to
    /// `[in, out]` layout.
    pub fn transpose_2d_f32(&self) -> Result<LoadedTensor, String> {
        if self.shape.len() != 2 {
            return Err("transpose_2d_f32 requires a 2-D tensor".to_string());
        }
        let rows = self.shape[0];
        let cols = self.shape[1];
        let numel = rows
            .checked_mul(cols)
            .ok_or_else(|| "transpose_2d_f32 shape element count overflow".to_string())?;
        if numel != self.data.len() {
            return Err("transpose_2d_f32 shape does not match data length".to_string());
        }
        let mut transposed = vec![0.0f32; numel];
        for r in 0..rows {
            let src_row = r * cols;
            for c in 0..cols {
                transposed[c * rows + r] = self.data[src_row + c];
            }
        }
        Ok(LoadedTensor {
            name: self.name.clone(),
            shape: vec![cols, rows],
            data: transposed,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TensorDtype {
    F32,
    F16,
    Bf16,
}

impl TensorDtype {
    fn parse(tag: &str) -> Result<Self, String> {
        match tag {
            "F32" => Ok(TensorDtype::F32),
            "F16" => Ok(TensorDtype::F16),
            "BF16" => Ok(TensorDtype::Bf16),
            _ => {
                Err("unsupported safetensors tensor dtype (expected F32, F16, or BF16)".to_string())
            }
        }
    }

    fn byte_width(self) -> u64 {
        match self {
            TensorDtype::F32 => 4,
            TensorDtype::F16 | TensorDtype::Bf16 => 2,
        }
    }
}

struct PendingTensor {
    name: String,
    dtype: TensorDtype,
    shape: Vec<usize>,
    numel: usize,
    start: u64,
    end: u64,
}

fn is_safe_shard_name(name: &str) -> bool {
    if name.is_empty() || name == "." || name.starts_with('/') || name.starts_with('\\') {
        return false;
    }
    if name.contains("..") || name.contains(':') || name.contains('\0') {
        return false;
    }
    !name.contains('/') && !name.contains('\\')
}

fn read_regular_bounded(path: &Path, max_bytes: u64) -> Result<Vec<u8>, String> {
    let meta = fs::symlink_metadata(path)
        .map_err(|_| "required model metadata file is missing".to_string())?;
    if !meta.file_type().is_file() {
        return Err("model metadata file must be a regular non-symlink file".to_string());
    }
    if meta.len() > max_bytes {
        return Err("model metadata file exceeds size limit".to_string());
    }
    let file = File::open(path).map_err(|_| "failed opening model metadata file".to_string())?;
    let mut buf = Vec::new();
    file.take(max_bytes.saturating_add(1))
        .read_to_end(&mut buf)
        .map_err(|_| "failed reading model metadata file".to_string())?;
    if (buf.len() as u64) > max_bytes {
        return Err("model metadata file exceeds size limit".to_string());
    }
    Ok(buf)
}

fn path_exists_no_follow(path: &Path) -> Result<bool, String> {
    match fs::symlink_metadata(path) {
        Ok(meta) => {
            if !meta.file_type().is_file() {
                return Err("safetensors asset must be a regular non-symlink file".to_string());
            }
            Ok(true)
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(_) => Err("failed inspecting safetensors asset metadata".to_string()),
    }
}

fn decode_tensor_payload(
    file: &mut File,
    abs_start: u64,
    dtype: TensorDtype,
    numel: usize,
) -> Result<Vec<f32>, String> {
    if numel == 0 {
        return Ok(Vec::new());
    }
    file.seek(SeekFrom::Start(abs_start))
        .map_err(|_| "failed seeking to safetensors tensor payload".to_string())?;

    let elem_bytes = dtype.byte_width() as usize;
    let total_bytes = numel
        .checked_mul(elem_bytes)
        .ok_or_else(|| "tensor byte length overflow".to_string())?;

    let mut out = Vec::with_capacity(numel);
    let mut chunk = vec![0u8; total_bytes.min(DECODE_CHUNK_BYTES)];
    let mut remaining = total_bytes;

    while remaining > 0 {
        let to_read = remaining.min(chunk.len());
        let slice = &mut chunk[..to_read];
        file.read_exact(slice)
            .map_err(|_| "truncated safetensors tensor payload".to_string())?;
        match dtype {
            TensorDtype::F32 => {
                for b in slice.chunks_exact(4) {
                    out.push(f32::from_le_bytes([b[0], b[1], b[2], b[3]]));
                }
            }
            TensorDtype::F16 => {
                for b in slice.chunks_exact(2) {
                    out.push(f16_to_f32(u16::from_le_bytes([b[0], b[1]])));
                }
            }
            TensorDtype::Bf16 => {
                for b in slice.chunks_exact(2) {
                    out.push(bf16_to_f32(u16::from_le_bytes([b[0], b[1]])));
                }
            }
        }
        remaining -= to_read;
    }

    Ok(out)
}

fn load_shard_into(
    shard_path: &Path,
    out: &mut BTreeMap<String, LoadedTensor>,
    total_decoded_bytes: &mut u64,
    max_total_bytes: u64,
) -> Result<(), String> {
    let meta = fs::symlink_metadata(shard_path)
        .map_err(|_| "referenced safetensors shard is missing".to_string())?;
    if !meta.file_type().is_file() {
        return Err("safetensors shard must be a regular non-symlink file".to_string());
    }
    let file_len = meta.len();
    if file_len < 8 {
        return Err("safetensors file truncated before header length".to_string());
    }

    let mut file =
        File::open(shard_path).map_err(|_| "failed opening safetensors shard".to_string())?;
    let mut len_buf = [0u8; 8];
    file.read_exact(&mut len_buf)
        .map_err(|_| "failed reading safetensors header length".to_string())?;
    let header_len = u64::from_le_bytes(len_buf);
    if header_len == 0 || header_len > MAX_HEADER_BYTES || header_len > file_len - 8 {
        return Err("safetensors header length is out of bounds".to_string());
    }
    let header_len_usize = usize::try_from(header_len)
        .map_err(|_| "safetensors header length exceeds platform usize".to_string())?;
    let payload_start = 8u64
        .checked_add(header_len)
        .ok_or_else(|| "safetensors payload start overflow".to_string())?;
    let payload_len = file_len - payload_start;

    let mut header_bytes = vec![0u8; header_len_usize];
    file.read_exact(&mut header_bytes)
        .map_err(|_| "failed reading safetensors header payload".to_string())?;
    let header_str = std::str::from_utf8(&header_bytes)
        .map_err(|_| "safetensors header is not valid UTF-8".to_string())?;
    let doc = parse_json_strict(header_str, 8)
        .map_err(|c| format!("invalid safetensors header: {}", c.as_str()))?;
    let obj = doc
        .as_object()
        .ok_or_else(|| "safetensors header must be a JSON object".to_string())?;

    let mut pending = Vec::new();
    let mut shard_names = BTreeSet::new();

    for (key, val) in obj {
        if key == "__metadata__" {
            continue;
        }
        if out.contains_key(key) || !shard_names.insert(key.as_str()) {
            return Err("duplicate tensor name across safetensors shards".to_string());
        }

        let entry = val
            .as_object()
            .ok_or_else(|| "safetensors tensor entry must be a JSON object".to_string())?;
        let dtype_str = entry
            .get("dtype")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| "tensor entry missing dtype string".to_string())?;
        let dtype = TensorDtype::parse(dtype_str)?;

        let shape_arr = entry
            .get("shape")
            .and_then(JsonValue::as_array)
            .ok_or_else(|| "tensor entry missing shape array".to_string())?;
        let mut shape = Vec::with_capacity(shape_arr.len());
        let mut numel_u64 = 1u64;
        for dim_val in shape_arr {
            let dim_i64 = dim_val
                .as_i64()
                .ok_or_else(|| "tensor shape dimension must be an integer".to_string())?;
            if dim_i64 < 0 {
                return Err("tensor shape contains negative dimension".to_string());
            }
            let dim_u64 = dim_i64 as u64;
            let dim_usize = usize::try_from(dim_u64)
                .map_err(|_| "tensor shape dimension exceeds platform usize".to_string())?;
            numel_u64 = numel_u64
                .checked_mul(dim_u64)
                .ok_or_else(|| "tensor shape element count overflow".to_string())?;
            shape.push(dim_usize);
        }

        let numel = usize::try_from(numel_u64)
            .map_err(|_| "tensor element count exceeds platform usize".to_string())?;
        let expected_bytes = numel_u64
            .checked_mul(dtype.byte_width())
            .ok_or_else(|| "tensor byte size overflow".to_string())?;
        let decoded_bytes = numel_u64
            .checked_mul(std::mem::size_of::<f32>() as u64)
            .ok_or_else(|| "decoded tensor byte size overflow".to_string())?;

        let offsets = entry
            .get("data_offsets")
            .and_then(JsonValue::as_array)
            .ok_or_else(|| "tensor entry missing data_offsets".to_string())?;
        if offsets.len() != 2 {
            return Err("tensor data_offsets must have length 2".to_string());
        }
        let start = offsets[0]
            .as_u64()
            .ok_or_else(|| "invalid tensor data_offsets start".to_string())?;
        let end = offsets[1]
            .as_u64()
            .ok_or_else(|| "invalid tensor data_offsets end".to_string())?;
        if start > end || end > payload_len {
            return Err("tensor data_offsets out of bounds".to_string());
        }
        if end - start != expected_bytes {
            return Err("tensor data_offsets span does not match shape and dtype".to_string());
        }
        payload_start
            .checked_add(end)
            .ok_or_else(|| "tensor payload absolute offset overflow".to_string())?;

        *total_decoded_bytes = total_decoded_bytes
            .checked_add(decoded_bytes)
            .ok_or_else(|| "total decoded tensor byte count overflow".to_string())?;
        if *total_decoded_bytes > max_total_bytes {
            return Err("model tensors exceed max_total_bytes budget".to_string());
        }

        pending.push(PendingTensor {
            name: key.clone(),
            dtype,
            shape,
            numel,
            start,
            end,
        });
    }

    pending.sort_by_key(|t| (t.start, t.end));
    let mut prev_end = 0u64;
    for t in &pending {
        if t.start < t.end && t.start < prev_end {
            return Err("safetensors tensor data_offsets overlap".to_string());
        }
        if t.end > prev_end {
            prev_end = t.end;
        }
    }

    for t in pending {
        let abs_start = payload_start
            .checked_add(t.start)
            .ok_or_else(|| "tensor payload start offset overflow".to_string())?;
        let data = decode_tensor_payload(&mut file, abs_start, t.dtype, t.numel)?;
        out.insert(
            t.name.clone(),
            LoadedTensor {
                name: t.name,
                shape: t.shape,
                data,
            },
        );
    }

    Ok(())
}

/// Load all tensors from a local SafeTensors model directory into FP32 vectors.
///
/// Checks `model.safetensors.index.json` first and falls back to single-file
/// `model.safetensors`. `max_total_bytes` bounds the cumulative decoded FP32
/// payload bytes (`numel * 4`) across all loaded tensors.
pub fn load_model_tensors(
    model_dir: &Path,
    max_total_bytes: u64,
) -> Result<BTreeMap<String, LoadedTensor>, String> {
    let dir_meta = fs::symlink_metadata(model_dir)
        .map_err(|_| "model directory does not exist".to_string())?;
    if !dir_meta.file_type().is_dir() {
        return Err("model path must be a non-symlink directory".to_string());
    }

    let index_path = model_dir.join("model.safetensors.index.json");
    let single_path = model_dir.join("model.safetensors");

    let mut shard_names = BTreeSet::new();
    let mut expected_weight_map: BTreeMap<String, String> = BTreeMap::new();

    if path_exists_no_follow(&index_path)? {
        let raw = read_regular_bounded(&index_path, MAX_INDEX_BYTES)?;
        let txt = std::str::from_utf8(&raw)
            .map_err(|_| "safetensors index is not valid UTF-8".to_string())?;
        let doc = parse_json_strict(txt, 8)
            .map_err(|c| format!("invalid safetensors index: {}", c.as_str()))?;
        let wm = doc
            .as_object()
            .and_then(|m| m.get("weight_map"))
            .and_then(JsonValue::as_object)
            .ok_or_else(|| "safetensors index missing weight_map object".to_string())?;
        if wm.is_empty() {
            return Err("safetensors index weight_map is empty".to_string());
        }
        for (tensor_name, shard_val) in wm {
            let shard_name = shard_val
                .as_str()
                .ok_or_else(|| "weight_map shard name must be a string".to_string())?;
            if !is_safe_shard_name(shard_name) {
                return Err("unsafe shard filename in safetensors index".to_string());
            }
            shard_names.insert(shard_name.to_string());
            expected_weight_map.insert(tensor_name.clone(), shard_name.to_string());
        }
    } else if path_exists_no_follow(&single_path)? {
        shard_names.insert("model.safetensors".to_string());
    } else {
        return Err("model directory has no safetensors weights or index".to_string());
    }

    let mut tensors = BTreeMap::new();
    let mut total_decoded_bytes = 0u64;

    for shard_name in &shard_names {
        let shard_path = model_dir.join(shard_name);
        let mut shard_tensors = BTreeMap::new();
        load_shard_into(
            &shard_path,
            &mut shard_tensors,
            &mut total_decoded_bytes,
            max_total_bytes,
        )?;
        for (name, tensor) in shard_tensors {
            if let Some(expected_shard) = expected_weight_map.get(&name) {
                if expected_shard != shard_name {
                    return Err("tensor found in unexpected safetensors shard".to_string());
                }
            }
            if tensors.insert(name, tensor).is_some() {
                return Err("duplicate tensor name across safetensors shards".to_string());
            }
        }
    }

    for expected_name in expected_weight_map.keys() {
        if !tensors.contains_key(expected_name) {
            return Err("safetensors index references a missing tensor".to_string());
        }
    }

    Ok(tensors)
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
                "localtune_safetensors_test_{}_{}_{}",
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

    fn build_safetensors_bytes(entries: &[(&str, &str, &[usize], &[u8])]) -> Vec<u8> {
        let mut payload = Vec::new();
        let mut header_parts = Vec::with_capacity(entries.len() + 1);
        header_parts.push("\"__metadata__\":{\"format\":\"pt\"}".to_string());
        for (name, dtype, shape, raw) in entries {
            let start = payload.len();
            payload.extend_from_slice(raw);
            let end = payload.len();
            let shape_str = shape
                .iter()
                .map(|d| d.to_string())
                .collect::<Vec<_>>()
                .join(",");
            header_parts.push(format!(
                "\"{}\":{{\"dtype\":\"{}\",\"shape\":[{}],\"data_offsets\":[{},{}]}}",
                name, dtype, shape_str, start, end
            ));
        }
        let header = format!("{{{}}}", header_parts.join(","));
        let header_bytes = header.as_bytes();
        let mut out = Vec::with_capacity(8 + header_bytes.len() + payload.len());
        out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(header_bytes);
        out.extend_from_slice(&payload);
        out
    }

    #[test]
    fn loads_f32_f16_and_bf16_single_file() {
        let dir = TempDirGuard::new("dtypes");
        let f32_vals = [1.5f32, -2.25f32, 0.0f32, 3.75f32];
        let mut f32_bytes = Vec::new();
        for v in f32_vals {
            f32_bytes.extend_from_slice(&v.to_le_bytes());
        }
        // 1.0, -2.0, smallest positive subnormal (2^-24), -0.0
        let f16_bits: [u16; 4] = [0x3C00, 0xC000, 0x0001, 0x8000];
        let mut f16_bytes = Vec::new();
        for bits in f16_bits {
            f16_bytes.extend_from_slice(&bits.to_le_bytes());
        }
        // 1.0, -0.5, 3.140625, smallest positive bf16 subnormal (0x0001_0000)
        let bf16_bits: [u16; 4] = [0x3F80, 0xBF00, 0x4049, 0x0001];
        let mut bf16_bytes = Vec::new();
        for bits in bf16_bits {
            bf16_bytes.extend_from_slice(&bits.to_le_bytes());
        }

        let file_bytes = build_safetensors_bytes(&[
            ("w_f32", "F32", &[2, 2], &f32_bytes),
            ("w_f16", "F16", &[4], &f16_bytes),
            ("w_bf16", "BF16", &[2, 2], &bf16_bytes),
        ]);
        fs::write(dir.path().join("model.safetensors"), file_bytes).unwrap();

        let tensors = load_model_tensors(dir.path(), 1024).unwrap();
        assert_eq!(tensors.len(), 3);
        assert_eq!(tensors["w_f32"].shape, vec![2, 2]);
        assert_eq!(tensors["w_f32"].data, f32_vals);

        let tf16 = &tensors["w_f16"];
        assert_eq!(tf16.shape, vec![4]);
        assert_eq!(tf16.data[0], 1.0);
        assert_eq!(tf16.data[1], -2.0);
        assert!((tf16.data[2] - 2.0f32.powi(-24)).abs() < 1e-12);
        assert_eq!(tf16.data[3].to_bits(), (-0.0f32).to_bits());

        let tbf16 = &tensors["w_bf16"];
        assert_eq!(tbf16.shape, vec![2, 2]);
        assert_eq!(tbf16.data[0], 1.0);
        assert_eq!(tbf16.data[1], -0.5);
        assert_eq!(tbf16.data[2], f32::from_bits(0x4049_0000));
        assert_eq!(tbf16.data[3], f32::from_bits(0x0001_0000));
    }

    #[test]
    fn loads_sharded_index_and_rejects_duplicates_or_missing() {
        let dir = TempDirGuard::new("sharded");
        let a_bytes: Vec<u8> = [1.0f32, 2.0f32]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let b_bytes: Vec<u8> = [3.0f32, 4.0f32]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        fs::write(
            dir.path().join("shard-00001.safetensors"),
            build_safetensors_bytes(&[("a", "F32", &[2], &a_bytes)]),
        )
        .unwrap();
        fs::write(
            dir.path().join("shard-00002.safetensors"),
            build_safetensors_bytes(&[("b", "F32", &[2], &b_bytes)]),
        )
        .unwrap();
        fs::write(
            dir.path().join("model.safetensors.index.json"),
            r#"{"weight_map":{"a":"shard-00001.safetensors","b":"shard-00002.safetensors"}}"#,
        )
        .unwrap();

        let tensors = load_model_tensors(dir.path(), 64).unwrap();
        assert_eq!(tensors["a"].data, vec![1.0, 2.0]);
        assert_eq!(tensors["b"].data, vec![3.0, 4.0]);

        // Duplicate tensor across shards must fail.
        fs::write(
            dir.path().join("shard-00002.safetensors"),
            build_safetensors_bytes(&[("a", "F32", &[2], &a_bytes), ("b", "F32", &[2], &b_bytes)]),
        )
        .unwrap();
        assert!(load_model_tensors(dir.path(), 64).is_err());

        // Missing tensor declared in weight_map must fail.
        fs::write(
            dir.path().join("shard-00002.safetensors"),
            build_safetensors_bytes(&[("b", "F32", &[2], &b_bytes)]),
        )
        .unwrap();
        fs::write(
            dir.path().join("model.safetensors.index.json"),
            r#"{"weight_map":{"a":"shard-00001.safetensors","missing":"shard-00002.safetensors"}}"#,
        )
        .unwrap();
        assert!(load_model_tensors(dir.path(), 64).is_err());
    }

    #[test]
    fn rejects_path_traversal_in_index() {
        let dir = TempDirGuard::new("traversal");
        let bad_raw = [
            "../evil.safetensors",
            "sub/shard.safetensors",
            "sub\\shard.safetensors",
            "C:shard.safetensors",
            "bad\0.safetensors",
            ".",
            "",
        ];
        for bad in bad_raw {
            assert!(!is_safe_shard_name(bad), "expected false for {bad:?}");
        }
        let bad_json_names = [
            "../evil.safetensors",
            "sub/shard.safetensors",
            "sub\\\\shard.safetensors",
            "C:shard.safetensors",
            "bad\\u0000.safetensors",
            ".",
            "",
        ];
        for bad in bad_json_names {
            let index = format!(r#"{{"weight_map":{{"w":"{}"}}}}"#, bad);
            fs::write(dir.path().join("model.safetensors.index.json"), index).unwrap();
            assert!(
                load_model_tensors(dir.path(), 1024).is_err(),
                "expected rejection for shard name: {bad}"
            );
        }
    }

    #[test]
    fn rejects_truncated_offsets_overlap_and_budget() {
        let dir = TempDirGuard::new("bounds");
        let raw = [0u8; 8];

        // Offset extends past payload length.
        let bad_hdr = r#"{"w":{"dtype":"F32","shape":[2],"data_offsets":[0,16]}}"#;
        let mut buf = Vec::new();
        buf.extend_from_slice(&(bad_hdr.len() as u64).to_le_bytes());
        buf.extend_from_slice(bad_hdr.as_bytes());
        buf.extend_from_slice(&raw);
        fs::write(dir.path().join("model.safetensors"), &buf).unwrap();
        assert!(load_model_tensors(dir.path(), 1024).is_err());

        // Start > end.
        let rev_hdr = r#"{"w":{"dtype":"F32","shape":[2],"data_offsets":[8,0]}}"#;
        let mut buf = Vec::new();
        buf.extend_from_slice(&(rev_hdr.len() as u64).to_le_bytes());
        buf.extend_from_slice(rev_hdr.as_bytes());
        buf.extend_from_slice(&raw);
        fs::write(dir.path().join("model.safetensors"), &buf).unwrap();
        assert!(load_model_tensors(dir.path(), 1024).is_err());

        // Truncated header length.
        fs::write(dir.path().join("model.safetensors"), [1u8, 2, 3, 4]).unwrap();
        assert!(load_model_tensors(dir.path(), 1024).is_err());

        // Overlapping payload spans.
        let ov_hdr = r#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"b":{"dtype":"F32","shape":[2],"data_offsets":[4,12]}}"#;
        let mut buf = Vec::new();
        buf.extend_from_slice(&(ov_hdr.len() as u64).to_le_bytes());
        buf.extend_from_slice(ov_hdr.as_bytes());
        buf.extend_from_slice(&[0u8; 12]);
        fs::write(dir.path().join("model.safetensors"), &buf).unwrap();
        assert!(load_model_tensors(dir.path(), 1024).is_err());

        // Budget exceeded (F16 expands to 4 bytes/elem decoded).
        let f16_bytes = [0x00u8, 0x3C, 0x00, 0x40]; // 2 elems -> 4 raw bytes, 8 decoded bytes
        fs::write(
            dir.path().join("model.safetensors"),
            build_safetensors_bytes(&[("w", "F16", &[2], &f16_bytes)]),
        )
        .unwrap();
        assert!(load_model_tensors(dir.path(), 7).is_err());
        assert!(load_model_tensors(dir.path(), 8).is_ok());
    }

    #[test]
    fn rejects_unsupported_dtype() {
        let dir = TempDirGuard::new("dtype_err");
        fs::write(
            dir.path().join("model.safetensors"),
            build_safetensors_bytes(&[("ids", "I64", &[1], &[0u8; 8])]),
        )
        .unwrap();
        assert!(load_model_tensors(dir.path(), 1024).is_err());
    }

    #[test]
    fn transposes_2d_tensor() {
        let t = LoadedTensor {
            name: "proj.weight".to_string(),
            shape: vec![2, 3],
            data: vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        };
        let tr = t.transpose_2d_f32().unwrap();
        assert_eq!(tr.name, "proj.weight");
        assert_eq!(tr.shape, vec![3, 2]);
        assert_eq!(tr.data, vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);

        let t1d = LoadedTensor {
            name: "bias".to_string(),
            shape: vec![3],
            data: vec![1.0, 2.0, 3.0],
        };
        assert!(t1d.transpose_2d_f32().is_err());
    }

    #[cfg(unix)]
    #[test]
    fn rejects_symlink_shard() {
        use std::os::unix::fs::symlink;
        let dir = TempDirGuard::new("symlink");
        let real = dir.path().join("real.safetensors");
        let bytes = build_safetensors_bytes(&[("w", "F32", &[1], &1.0f32.to_le_bytes())]);
        fs::write(&real, bytes).unwrap();
        symlink(&real, dir.path().join("model.safetensors")).unwrap();
        assert!(load_model_tensors(dir.path(), 1024).is_err());
    }
}
