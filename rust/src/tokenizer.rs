// SPDX-License-Identifier: Apache-2.0
//! Pure-Rust offline byte/whitespace/BPE tokenizer (`#![forbid(unsafe_code)]`).
//!
//! Loads local `vocab.json` and `merges.txt` files with strict JSON parsing,
//! symlink rejection, and bounded file sizes (`<= 32 MiB`). Supports both
//! GPT-2/Qwen-style byte-level BPE vocabularies (`#version:` header optional)
//! and plain character/whitespace vocabularies with exact token fallback.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use crate::json_lite::parse_json_strict;
use std::collections::{BTreeSet, HashMap};
use std::fs::{self, File};
use std::io::Read;
use std::path::Path;

const MAX_TOKENIZER_FILE_BYTES: u64 = 32 * 1024 * 1024;

const BOS_CANDIDATES: &[&str] = &["<|begin_of_text|>", "<bos>", "<s>", "<|startoftext|>"];
const EOS_CANDIDATES: &[&str] = &[
    "<|endoftext|>",
    "<|end_of_text|>",
    "<eos>",
    "</s>",
    "<|im_end|>",
];
const PAD_CANDIDATES: &[&str] = &["<|pad|>", "<pad>", "<|finetune_right_pad_id|>"];
const UNK_CANDIDATES: &[&str] = &["<unk>", "<|unk|>", "[UNK]"];
const KNOWN_SPECIAL_TOKENS: &[&str] = &[
    "<|endoftext|>",
    "<|end_of_text|>",
    "<|begin_of_text|>",
    "<|startoftext|>",
    "<|im_start|>",
    "<|im_end|>",
    "<|pad|>",
    "<|finetune_right_pad_id|>",
    "<bos>",
    "<eos>",
    "<pad>",
    "<unk>",
    "<|unk|>",
    "[UNK]",
    "<s>",
    "</s>",
];
const CONTRACTIONS: &[&str] = &["'s", "'t", "'re", "'ve", "'m", "'ll", "'d"];

/// Offline BPE tokenizer backed by local `vocab.json` and `merges.txt`.
#[derive(Debug, Clone)]
pub struct BpeTokenizer {
    vocab: HashMap<String, u32>,
    id_to_token: HashMap<u32, String>,
    bpe_ranks: HashMap<(String, String), usize>,
    byte_level: bool,
    byte_to_char: [char; 256],
    char_to_byte: HashMap<char, u8>,
    vocab_size: usize,
    bos_id: Option<u32>,
    eos_id: Option<u32>,
    pad_id: Option<u32>,
    unk_id: Option<u32>,
    special_ids: BTreeSet<u32>,
    special_tokens_sorted: Vec<(String, u32)>,
}

fn build_byte_tables() -> ([char; 256], HashMap<char, u8>) {
    let mut direct = [false; 256];
    for b in b'!'..=b'~' {
        direct[b as usize] = true;
    }
    for b in 161u8..=172u8 {
        direct[b as usize] = true;
    }
    for b in 174u8..=255u8 {
        direct[b as usize] = true;
    }

    let mut byte_to_char = ['\0'; 256];
    let mut char_to_byte = HashMap::with_capacity(256);
    let mut next_extra = 256u32;

    for b in 0u16..=255u16 {
        let ch = if direct[b as usize] {
            char::from(b as u8)
        } else {
            let c = char::from_u32(next_extra).expect("GPT-2 byte unicode range is valid");
            next_extra += 1;
            c
        };
        byte_to_char[b as usize] = ch;
        char_to_byte.insert(ch, b as u8);
    }

    (byte_to_char, char_to_byte)
}

fn read_regular_bounded(path: &Path, max_bytes: u64, label: &str) -> Result<String, String> {
    let meta =
        fs::symlink_metadata(path).map_err(|_| format!("tokenizer file '{label}' is missing"))?;
    if !meta.file_type().is_file() {
        return Err(format!(
            "tokenizer file '{label}' must be a regular non-symlink file"
        ));
    }
    if meta.len() > max_bytes {
        return Err(format!("tokenizer file '{label}' exceeds size limit"));
    }
    let file = File::open(path).map_err(|_| format!("failed opening tokenizer file '{label}'"))?;
    let mut buf = Vec::new();
    file.take(max_bytes.saturating_add(1))
        .read_to_end(&mut buf)
        .map_err(|_| format!("failed reading tokenizer file '{label}'"))?;
    if (buf.len() as u64) > max_bytes {
        return Err(format!("tokenizer file '{label}' exceeds size limit"));
    }
    String::from_utf8(buf).map_err(|_| format!("tokenizer file '{label}' is not valid UTF-8"))
}

fn find_first_id(vocab: &HashMap<String, u32>, candidates: &[&str]) -> Option<u32> {
    for &tok in candidates {
        if let Some(&id) = vocab.get(tok) {
            return Some(id);
        }
    }
    None
}

fn split_to_words(text: &str) -> Vec<&str> {
    let mut words = Vec::new();
    let len = text.len();
    let mut pos = 0usize;

    while pos < len {
        let rest = &text[pos..];

        if let Some(&c) = CONTRACTIONS.iter().find(|&&c| rest.starts_with(c)) {
            words.push(&rest[..c.len()]);
            pos += c.len();
            continue;
        }

        let mut chars = rest.char_indices();
        let (_, first) = chars.next().expect("pos < len guarantees a char");

        if first == ' ' {
            if let Some((second_off, second)) = chars.next() {
                if second.is_alphabetic() {
                    let mut end = second_off + second.len_utf8();
                    for (off, ch) in chars {
                        if ch.is_alphabetic() {
                            end = off + ch.len_utf8();
                        } else {
                            break;
                        }
                    }
                    words.push(&rest[..end]);
                    pos += end;
                    continue;
                } else if second.is_numeric() {
                    let mut end = second_off + second.len_utf8();
                    for (off, ch) in chars {
                        if ch.is_numeric() {
                            end = off + ch.len_utf8();
                        } else {
                            break;
                        }
                    }
                    words.push(&rest[..end]);
                    pos += end;
                    continue;
                } else if !second.is_whitespace() {
                    let mut end = second_off + second.len_utf8();
                    for (off, ch) in chars {
                        if !ch.is_whitespace() && !ch.is_alphabetic() && !ch.is_numeric() {
                            end = off + ch.len_utf8();
                        } else {
                            break;
                        }
                    }
                    words.push(&rest[..end]);
                    pos += end;
                    continue;
                }
            }
        }

        if first.is_alphabetic() {
            let mut end = first.len_utf8();
            for (off, ch) in chars {
                if ch.is_alphabetic() {
                    end = off + ch.len_utf8();
                } else {
                    break;
                }
            }
            words.push(&rest[..end]);
            pos += end;
        } else if first.is_numeric() {
            let mut end = first.len_utf8();
            for (off, ch) in chars {
                if ch.is_numeric() {
                    end = off + ch.len_utf8();
                } else {
                    break;
                }
            }
            words.push(&rest[..end]);
            pos += end;
        } else if first.is_whitespace() {
            let mut last_start = 0usize;
            let mut end = first.len_utf8();
            let mut followed_by_non_ws = false;
            for (off, ch) in chars {
                if ch.is_whitespace() {
                    last_start = off;
                    end = off + ch.len_utf8();
                } else {
                    followed_by_non_ws = true;
                    break;
                }
            }
            // Leave the final whitespace char attached to the following token when
            // multiple consecutive whitespace chars precede text (matches GPT-2 regex).
            if followed_by_non_ws && last_start > 0 {
                end = last_start;
            }
            words.push(&rest[..end]);
            pos += end;
        } else {
            let mut end = first.len_utf8();
            for (off, ch) in chars {
                if !ch.is_whitespace() && !ch.is_alphabetic() && !ch.is_numeric() {
                    end = off + ch.len_utf8();
                } else {
                    break;
                }
            }
            words.push(&rest[..end]);
            pos += end;
        }
    }

    words
}

enum TextSegment<'a> {
    Special(u32),
    Text(&'a str),
}

impl BpeTokenizer {
    /// Load `vocab.json` and `merges.txt` from a local model directory.
    pub fn from_dir(model_dir: &Path) -> Result<Self, String> {
        let dir_meta = fs::symlink_metadata(model_dir)
            .map_err(|_| "model directory does not exist".to_string())?;
        if !dir_meta.file_type().is_dir() {
            return Err("model path must be a non-symlink directory".to_string());
        }
        Self::from_files(&model_dir.join("vocab.json"), &model_dir.join("merges.txt"))
    }

    /// Load a tokenizer from explicit local `vocab.json` and `merges.txt` paths.
    pub fn from_files(vocab_path: &Path, merges_path: &Path) -> Result<Self, String> {
        let vocab_text = read_regular_bounded(vocab_path, MAX_TOKENIZER_FILE_BYTES, "vocab.json")?;
        let merges_text =
            read_regular_bounded(merges_path, MAX_TOKENIZER_FILE_BYTES, "merges.txt")?;
        Self::from_vocab_and_merges(&vocab_text, &merges_text)
    }

    fn from_vocab_and_merges(vocab_json: &str, merges_txt: &str) -> Result<Self, String> {
        let doc = parse_json_strict(vocab_json, 4)
            .map_err(|c| format!("invalid vocab.json: {}", c.as_str()))?;
        let obj = doc
            .as_object()
            .ok_or_else(|| "vocab.json root must be a JSON object".to_string())?;
        if obj.is_empty() {
            return Err("vocab.json must not be empty".to_string());
        }

        let mut vocab = HashMap::with_capacity(obj.len());
        let mut id_to_token = HashMap::with_capacity(obj.len());
        let mut max_id = 0u32;

        for (tok, id_val) in obj {
            let id_u64 = id_val
                .as_u64()
                .ok_or_else(|| "vocab.json token id must be a non-negative integer".to_string())?;
            let id = u32::try_from(id_u64)
                .map_err(|_| "vocab.json token id exceeds u32 range".to_string())?;
            if id > max_id {
                max_id = id;
            }
            vocab.insert(tok.clone(), id);
            id_to_token.insert(id, tok.clone());
        }

        let vocab_size = usize::try_from(u64::from(max_id) + 1)
            .map_err(|_| "vocab size exceeds platform usize".to_string())?;

        let mut bpe_ranks = HashMap::new();
        let mut rank = 0usize;
        let mut saw_first_non_empty = false;
        let merges_clean = merges_txt.strip_prefix('\u{feff}').unwrap_or(merges_txt);
        for line in merges_clean.lines() {
            let trimmed = line.trim_end_matches('\r');
            if trimmed.trim().is_empty() {
                continue;
            }
            if !saw_first_non_empty {
                saw_first_non_empty = true;
                if trimmed.trim_start().starts_with("#version:") {
                    continue;
                }
            }
            let mut parts = trimmed.split_whitespace();
            if let (Some(a), Some(b), None) = (parts.next(), parts.next(), parts.next()) {
                bpe_ranks
                    .entry((a.to_string(), b.to_string()))
                    .or_insert_with(|| {
                        let r = rank;
                        rank += 1;
                        r
                    });
            }
        }

        let byte_level = vocab.contains_key("\u{0120}")
            || vocab.contains_key("\u{010A}")
            || vocab.keys().any(|k| k.starts_with('\u{0120}'));
        let (byte_to_char, char_to_byte) = build_byte_tables();

        let bos_id = find_first_id(&vocab, BOS_CANDIDATES);
        let eos_id = find_first_id(&vocab, EOS_CANDIDATES);
        let pad_id = find_first_id(&vocab, PAD_CANDIDATES);
        let unk_id = find_first_id(&vocab, UNK_CANDIDATES);

        let mut special_ids = BTreeSet::new();
        let mut special_tokens_sorted = Vec::new();
        for &tok in KNOWN_SPECIAL_TOKENS {
            if let Some(&id) = vocab.get(tok) {
                special_ids.insert(id);
                special_tokens_sorted.push((tok.to_string(), id));
            }
        }
        special_tokens_sorted.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.0.cmp(&b.0)));

        Ok(Self {
            vocab,
            id_to_token,
            bpe_ranks,
            byte_level,
            byte_to_char,
            char_to_byte,
            vocab_size,
            bos_id,
            eos_id,
            pad_id,
            unk_id,
            special_ids,
            special_tokens_sorted,
        })
    }

    fn split_special_tokens<'a>(&self, text: &'a str) -> Vec<TextSegment<'a>> {
        if self.special_tokens_sorted.is_empty() || text.is_empty() {
            return vec![TextSegment::Text(text)];
        }
        let mut segments = Vec::new();
        let mut pos = 0usize;
        let mut plain_start = 0usize;

        while pos < text.len() {
            let rest = &text[pos..];
            let matched = self
                .special_tokens_sorted
                .iter()
                .find(|(tok, _)| rest.starts_with(tok.as_str()));
            if let Some((tok, id)) = matched {
                if pos > plain_start {
                    segments.push(TextSegment::Text(&text[plain_start..pos]));
                }
                segments.push(TextSegment::Special(*id));
                pos += tok.len();
                plain_start = pos;
            } else {
                let ch = rest.chars().next().expect("pos < len guarantees a char");
                pos += ch.len_utf8();
            }
        }
        if plain_start < text.len() {
            segments.push(TextSegment::Text(&text[plain_start..]));
        }
        segments
    }

    fn map_bytes_to_unicode(&self, text: &str) -> String {
        let mut out = String::with_capacity(text.len() * 2);
        for &b in text.as_bytes() {
            out.push(self.byte_to_char[b as usize]);
        }
        out
    }

    fn bpe_merge(&self, piece: &str) -> (Vec<String>, bool) {
        let mut symbols: Vec<String> = piece.chars().map(|c| c.to_string()).collect();
        let initial_len = symbols.len();
        if initial_len <= 1 || self.bpe_ranks.is_empty() {
            return (symbols, false);
        }

        while symbols.len() > 1 {
            let mut best_rank = usize::MAX;
            let mut best_idx = None;
            for i in 0..(symbols.len() - 1) {
                if let Some(&r) = self
                    .bpe_ranks
                    .get(&(symbols[i].clone(), symbols[i + 1].clone()))
                {
                    if r < best_rank {
                        best_rank = r;
                        best_idx = Some(i);
                    }
                }
            }
            let Some(merge_idx) = best_idx else {
                break;
            };
            let mut next = Vec::with_capacity(symbols.len() - 1);
            let mut i = 0usize;
            while i < symbols.len() {
                if i == merge_idx {
                    let mut merged = String::with_capacity(symbols[i].len() + symbols[i + 1].len());
                    merged.push_str(&symbols[i]);
                    merged.push_str(&symbols[i + 1]);
                    next.push(merged);
                    i += 2;
                } else {
                    next.push(symbols[i].clone());
                    i += 1;
                }
            }
            symbols = next;
        }

        let merged_any = symbols.len() < initial_len;
        (symbols, merged_any)
    }

    fn push_unknown_or_chars(&self, piece: &str, out: &mut Vec<u32>) {
        let mut buf = [0u8; 4];
        for ch in piece.chars() {
            let s = ch.encode_utf8(&mut buf);
            if let Some(&id) = self.vocab.get(s) {
                out.push(id);
            } else if let Some(unk) = self.unk_id {
                out.push(unk);
            }
        }
    }

    fn encode_piece(&self, raw_word: &str, out: &mut Vec<u32>) {
        let piece = if self.byte_level {
            self.map_bytes_to_unicode(raw_word)
        } else {
            raw_word.to_string()
        };
        if piece.is_empty() {
            return;
        }

        let (symbols, merged_any) = self.bpe_merge(&piece);
        // Apply exact token lookup fallback only when no merge rule matched, so
        // explicit merge priority order in merges.txt is always honored.
        if !merged_any {
            if let Some(&id) = self.vocab.get(&piece) {
                out.push(id);
                return;
            }
            // If pre-tokenization attached a leading space that is stored as its
            // own token (e.g. plain whitespace vocab or unmerged byte-level vocab),
            // emit the space token and exact tail token when present.
            let space_tok = if self.byte_level { "\u{0120}" } else { " " };
            if let Some(tail) = piece.strip_prefix(space_tok) {
                if !tail.is_empty() {
                    if let Some(&tail_id) = self.vocab.get(tail) {
                        if let Some(&space_id) = self.vocab.get(space_tok) {
                            out.push(space_id);
                        }
                        out.push(tail_id);
                        return;
                    }
                }
            }
        }

        for sym in &symbols {
            if let Some(&id) = self.vocab.get(sym) {
                out.push(id);
            } else {
                self.push_unknown_or_chars(sym, out);
            }
        }
    }

    /// Encode UTF-8 text into token IDs without network access or panicking.
    pub fn encode(&self, text: &str, add_bos: bool, max_len: Option<usize>) -> Vec<u32> {
        let mut ids = Vec::new();
        if add_bos {
            if let Some(bos) = self.bos_id {
                ids.push(bos);
            }
        }

        for segment in self.split_special_tokens(text) {
            match segment {
                TextSegment::Special(id) => ids.push(id),
                TextSegment::Text(slice) => {
                    for word in split_to_words(slice) {
                        self.encode_piece(word, &mut ids);
                    }
                }
            }
            if let Some(limit) = max_len {
                if ids.len() >= limit {
                    ids.truncate(limit);
                    return ids;
                }
            }
        }

        if let Some(limit) = max_len {
            ids.truncate(limit);
        }
        ids
    }

    /// Decode token IDs back to UTF-8 text, optionally skipping special tokens.
    pub fn decode(&self, ids: &[u32], skip_special: bool) -> String {
        let mut out = String::new();
        let mut pending_bytes = Vec::new();
        let mut utf8_buf = [0u8; 4];

        for &id in ids {
            if self.special_ids.contains(&id) {
                if skip_special {
                    continue;
                }
                if !pending_bytes.is_empty() {
                    out.push_str(&String::from_utf8_lossy(&pending_bytes));
                    pending_bytes.clear();
                }
                if let Some(tok) = self.id_to_token.get(&id) {
                    out.push_str(tok);
                }
                continue;
            }
            let Some(tok) = self.id_to_token.get(&id) else {
                continue;
            };
            if self.byte_level {
                for ch in tok.chars() {
                    if let Some(&b) = self.char_to_byte.get(&ch) {
                        pending_bytes.push(b);
                    } else {
                        pending_bytes.extend_from_slice(ch.encode_utf8(&mut utf8_buf).as_bytes());
                    }
                }
            } else {
                out.push_str(tok);
            }
        }

        if !pending_bytes.is_empty() {
            out.push_str(&String::from_utf8_lossy(&pending_bytes));
        }
        out
    }

    /// Vocabulary size (`max_token_id + 1`).
    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    /// End-of-sequence token ID, if present in `vocab.json`.
    pub fn eos_id(&self) -> Option<u32> {
        self.eos_id
    }

    /// Beginning-of-sequence token ID, if present in `vocab.json`.
    pub fn bos_id(&self) -> Option<u32> {
        self.bos_id
    }

    /// Padding token ID, if present in `vocab.json`.
    pub fn pad_id(&self) -> Option<u32> {
        self.pad_id
    }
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
                "localtune_tokenizer_test_{}_{}_{}",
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
    fn byte_level_roundtrip_with_version_header_and_specials() {
        let dir = TempDirGuard::new("byte_roundtrip");
        let vocab = r#"{
            "h": 0, "i": 1, "hi": 2,
            "\u0120": 3, "t": 4, "o": 5, "to": 6,
            "\u0120to": 7, "\u010a": 8,
            "<bos>": 9, "<|endoftext|>": 10, "<pad>": 11
        }"#;
        let merges = "#version: 0.2\nh i\nt o\n\u{0120} to\n";
        fs::write(dir.path().join("vocab.json"), vocab).unwrap();
        fs::write(dir.path().join("merges.txt"), merges).unwrap();

        let tok = BpeTokenizer::from_dir(dir.path()).unwrap();
        assert_eq!(tok.vocab_size(), 12);
        assert_eq!(tok.bos_id(), Some(9));
        assert_eq!(tok.eos_id(), Some(10));
        assert_eq!(tok.pad_id(), Some(11));

        let ids = tok.encode("hi to\n<|endoftext|>", true, None);
        assert_eq!(ids, vec![9, 2, 7, 8, 10]);
        assert_eq!(tok.decode(&ids, false), "<bos>hi to\n<|endoftext|>");
        assert_eq!(tok.decode(&ids, true), "hi to\n");
    }

    #[test]
    fn respects_merge_priority_order() {
        let vocab = r#"{"a": 0, "b": 1, "c": 2, "ab": 3, "bc": 4, "abc": 5}"#;

        let tok_bc_first = BpeTokenizer::from_vocab_and_merges(vocab, "b c\na b\n").unwrap();
        assert_eq!(tok_bc_first.encode("abc", false, None), vec![0, 4]);

        let tok_ab_first = BpeTokenizer::from_vocab_and_merges(vocab, "a b\nb c\n").unwrap();
        assert_eq!(tok_ab_first.encode("abc", false, None), vec![3, 2]);
    }

    #[test]
    fn truncation_and_exact_fallback() {
        let vocab = r#"{"<bos>": 0, "alpha": 1, " ": 2, "beta": 3}"#;
        let tok = BpeTokenizer::from_vocab_and_merges(vocab, "").unwrap();

        let full = tok.encode("alpha beta", true, None);
        assert_eq!(full, vec![0, 1, 2, 3]);
        assert_eq!(tok.encode("alpha beta", true, Some(2)), vec![0, 1]);
        assert_eq!(tok.encode("alpha beta", true, Some(0)), Vec::<u32>::new());
        assert_eq!(tok.decode(&full, true), "alpha beta");
    }

    #[test]
    fn handles_unknown_chars_with_and_without_unk() {
        let vocab_with_unk = r#"{"a": 0, "b": 1, "<unk>": 2}"#;
        let tok_unk = BpeTokenizer::from_vocab_and_merges(vocab_with_unk, "").unwrap();
        assert_eq!(tok_unk.encode("a?b", false, None), vec![0, 2, 1]);
        assert_eq!(tok_unk.decode(&[0, 2, 1], true), "ab");

        let vocab_no_unk = r#"{"a": 0, "b": 1}"#;
        let tok_skip = BpeTokenizer::from_vocab_and_merges(vocab_no_unk, "").unwrap();
        assert_eq!(tok_skip.encode("a?b", false, None), vec![0, 1]);
    }

    #[test]
    fn missing_file_and_duplicate_vocab_keys_return_clean_errors() {
        let dir = TempDirGuard::new("missing");
        let err = BpeTokenizer::from_dir(dir.path()).unwrap_err();
        assert!(!err.contains(&dir.path().to_string_lossy().to_string()));

        let dup = r#"{"a": 0, "a": 1}"#;
        assert!(BpeTokenizer::from_vocab_and_merges(dup, "").is_err());
    }

    #[cfg(unix)]
    #[test]
    fn rejects_symlink_vocab_file() {
        use std::os::unix::fs::symlink;
        let dir = TempDirGuard::new("symlink");
        let real_vocab = dir.path().join("real_vocab.json");
        fs::write(&real_vocab, r#"{"a": 0}"#).unwrap();
        fs::write(dir.path().join("merges.txt"), "").unwrap();
        symlink(&real_vocab, dir.path().join("vocab.json")).unwrap();
        assert!(BpeTokenizer::from_dir(dir.path()).is_err());
    }
}
