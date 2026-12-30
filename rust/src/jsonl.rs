// SPDX-License-Identifier: Apache-2.0
//! Constant-memory streaming strict JSONL v1 validator (`#![forbid(unsafe_code)]`).
//!
//! Rejects invalid UTF-8, duplicate/escaped keys, nested objects/arrays, missing
//! required fields, duplicate IDs, and oversized lines without echoing row contents.

#![forbid(unsafe_code)]

use crate::json_lite::{parse_json_strict, JsonValue};
use std::collections::HashSet;
use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::Path;

const MAX_FILE_BYTES: u64 = 64 * 1024 * 1024;
const MAX_LINE_BYTES: usize = 256 * 1024;

/// Supported strict JSONL v1 objective schemas.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DataObjective {
    /// Supervised fine-tuning (`id`, `group`, `prompt`, `completion`).
    Sft,
    /// Pairwise DPO (`id`, `group`, `prompt`, `chosen`, `rejected`).
    Dpo,
    /// Binary KTO (`id`, `group`, `prompt`, `completion`, `desirable`).
    Kto,
}

impl DataObjective {
    /// Parse CLI objective string (`sft`/`sft_lora`, `dpo`/`dpo_lora`, `kto`/`kto_lora`).
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.to_ascii_lowercase().as_str() {
            "sft" | "sft_lora" => Some(Self::Sft),
            "dpo" | "dpo_lora" => Some(Self::Dpo),
            "kto" | "kto_lora" => Some(Self::Kto),
            _ => None,
        }
    }

    /// Canonical CLI name.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Sft => "sft_lora",
            Self::Dpo => "dpo_lora",
            Self::Kto => "kto_lora",
        }
    }
}

/// Summary metrics for a validated JSONL v1 dataset.
#[derive(Debug, Clone)]
pub struct DatasetSummary {
    /// Validated schema objective.
    pub objective: DataObjective,
    /// Total file size in bytes.
    pub file_bytes: u64,
    /// Total physical lines scanned.
    pub total_lines: usize,
    /// Non-empty validated records.
    pub rows: usize,
    /// Blank lines skipped.
    pub empty_lines: usize,
    /// Distinct record IDs.
    pub unique_ids: usize,
    /// Distinct group labels.
    pub unique_groups: usize,
    /// Largest line length in bytes.
    pub max_line_bytes: usize,
}

/// Canary-free validation error (`row N [CODE]`).
#[derive(Debug, Clone)]
pub struct DatasetError {
    /// 1-based row number (`0` for file-level errors).
    pub row: usize,
    /// Canonical uppercase error code.
    pub code: &'static str,
}

impl DatasetError {
    /// Format as sanitized diagnostic string matching `localtune`.
    pub fn format_message(&self) -> String {
        format!("row {} [{}]", self.row, self.code)
    }
}

fn non_empty_string<'a>(
    obj: &'a std::collections::BTreeMap<String, JsonValue>,
    key: &str,
) -> Option<&'a str> {
    match obj.get(key) {
        Some(JsonValue::String(s)) if !s.is_empty() => Some(s.as_str()),
        _ => None,
    }
}

/// Stream-validate a JSONL v1 dataset without buffering the full file in RAM.
pub fn validate_jsonl_file(
    path: &Path,
    objective: DataObjective,
) -> Result<DatasetSummary, DatasetError> {
    let meta = fs::symlink_metadata(path).map_err(|_| DatasetError {
        row: 0,
        code: "IO_ERROR",
    })?;
    if !meta.file_type().is_file() {
        return Err(DatasetError {
            row: 0,
            code: "IO_ERROR",
        });
    }
    let file_bytes = meta.len();
    if file_bytes > MAX_FILE_BYTES {
        return Err(DatasetError {
            row: 0,
            code: "SIZE_LIMIT",
        });
    }

    let file = File::open(path).map_err(|_| DatasetError {
        row: 0,
        code: "IO_ERROR",
    })?;
    let mut reader = BufReader::with_capacity(64 * 1024, file);
    let mut buf = Vec::with_capacity(1024);
    let mut total_lines = 0usize;
    let mut rows = 0usize;
    let mut empty_lines = 0usize;
    let mut max_line_bytes = 0usize;
    let mut seen_ids = HashSet::new();
    let mut seen_groups = HashSet::new();

    loop {
        buf.clear();
        let read = reader
            .read_until(b'\n', &mut buf)
            .map_err(|_| DatasetError {
                row: total_lines + 1,
                code: "IO_ERROR",
            })?;
        if read == 0 {
            break;
        }
        total_lines += 1;
        if buf.ends_with(b"\n") {
            buf.pop();
        }
        if buf.ends_with(b"\r") {
            buf.pop();
        }
        if buf.len() > MAX_LINE_BYTES {
            return Err(DatasetError {
                row: total_lines,
                code: "SIZE_LIMIT",
            });
        }
        max_line_bytes = max_line_bytes.max(buf.len());
        let line = std::str::from_utf8(&buf).map_err(|_| DatasetError {
            row: total_lines,
            code: "INVALID_UTF8",
        })?;
        if line.trim().is_empty() {
            empty_lines += 1;
            continue;
        }
        let doc = parse_json_strict(line, 1).map_err(|c| DatasetError {
            row: total_lines,
            code: c.as_str(),
        })?;
        let obj = doc.as_object().ok_or(DatasetError {
            row: total_lines,
            code: "TYPE_ERROR",
        })?;

        let Some(id) = non_empty_string(obj, "id") else {
            return Err(DatasetError {
                row: total_lines,
                code: "MISSING_OR_INVALID_FIELD",
            });
        };
        let Some(group) = non_empty_string(obj, "group") else {
            return Err(DatasetError {
                row: total_lines,
                code: "MISSING_OR_INVALID_FIELD",
            });
        };
        if !seen_ids.insert(id.to_string()) {
            return Err(DatasetError {
                row: total_lines,
                code: "DUPLICATE_ID",
            });
        }
        seen_groups.insert(group.to_string());

        let allowed_count = match objective {
            DataObjective::Sft => {
                if non_empty_string(obj, "prompt").is_none()
                    || non_empty_string(obj, "completion").is_none()
                {
                    return Err(DatasetError {
                        row: total_lines,
                        code: "MISSING_OR_INVALID_FIELD",
                    });
                }
                4
            }
            DataObjective::Dpo => {
                let prompt = non_empty_string(obj, "prompt");
                let chosen = non_empty_string(obj, "chosen");
                let rejected = non_empty_string(obj, "rejected");
                if prompt.is_none() || chosen.is_none() || rejected.is_none() {
                    return Err(DatasetError {
                        row: total_lines,
                        code: "MISSING_OR_INVALID_FIELD",
                    });
                }
                if chosen == rejected {
                    return Err(DatasetError {
                        row: total_lines,
                        code: "IDENTICAL_PAIR",
                    });
                }
                5
            }
            DataObjective::Kto => {
                if non_empty_string(obj, "prompt").is_none()
                    || non_empty_string(obj, "completion").is_none()
                    || !matches!(obj.get("desirable"), Some(JsonValue::Bool(_)))
                {
                    return Err(DatasetError {
                        row: total_lines,
                        code: "MISSING_OR_INVALID_FIELD",
                    });
                }
                5
            }
        };
        if obj.len() != allowed_count {
            return Err(DatasetError {
                row: total_lines,
                code: "UNKNOWN_FIELD",
            });
        }
        rows += 1;
    }

    if rows == 0 {
        return Err(DatasetError {
            row: 0,
            code: "EMPTY_DATASET",
        });
    }

    Ok(DatasetSummary {
        objective,
        file_bytes,
        total_lines,
        rows,
        empty_lines,
        unique_ids: seen_ids.len(),
        unique_groups: seen_groups.len(),
        max_line_bytes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn rejects_canary_leaking_duplicate_key_without_echoing_text() {
        let dir = std::env::temp_dir().join("localtune_rs_jsonl_test");
        let _ = fs::create_dir_all(&dir);
        let p = dir.join("dup.jsonl");
        let mut f = File::create(&p).expect("create");
        writeln!(
            f,
            "{{\"id\":\"a\",\"id\":\"b\",\"group\":\"g\",\"prompt\":\"SECRET_CANARY\",\"completion\":\"ok\"}}"
        )
        .expect("write");
        let err = validate_jsonl_file(&p, DataObjective::Sft).expect_err("should reject");
        let msg = err.format_message();
        assert_eq!(msg, "row 1 [DUPLICATE_KEY]");
        assert!(!msg.contains("SECRET_CANARY"));
        let _ = fs::remove_dir_all(&dir);
    }
}
