// SPDX-License-Identifier: Apache-2.0
//! Bounded, strict RFC 8259 JSON parser (`#![forbid(unsafe_code)]`).
//!
//! Rejects duplicate object keys (including after `\uXXXX` unescaping), trailing
//! garbage, control characters in strings, invalid UTF-16 surrogate pairs, and
//! nesting beyond a caller-supplied depth limit.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;

/// Parsed JSON value.
#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    /// JSON `null`.
    Null,
    /// JSON boolean.
    Bool(bool),
    /// JSON integer or floating-point number.
    Number(f64),
    /// JSON string.
    String(String),
    /// JSON array.
    Array(Vec<JsonValue>),
    /// JSON object preserving sorted key lookup without duplicate keys.
    Object(BTreeMap<String, JsonValue>),
}

impl JsonValue {
    /// Borrow as an object map.
    pub fn as_object(&self) -> Option<&BTreeMap<String, JsonValue>> {
        match self {
            JsonValue::Object(m) => Some(m),
            _ => None,
        }
    }

    /// Borrow as a string slice.
    pub fn as_str(&self) -> Option<&str> {
        match self {
            JsonValue::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    /// Read as a boolean.
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            JsonValue::Bool(b) => Some(*b),
            _ => None,
        }
    }

    /// Read as a non-negative integer if integral and finite.
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            JsonValue::Number(n) if n.is_finite() && *n >= 0.0 && n.fract() == 0.0 => {
                if *n <= (u64::MAX as f64) {
                    Some(*n as u64)
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    /// Read as a signed integer if integral and finite.
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            JsonValue::Number(n) if n.is_finite() && n.fract() == 0.0 => {
                if *n >= (i64::MIN as f64) && *n <= (i64::MAX as f64) {
                    Some(*n as i64)
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    /// Read as a finite `f64`.
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            JsonValue::Number(n) if n.is_finite() => Some(*n),
            _ => None,
        }
    }

    /// Borrow as an array slice.
    pub fn as_array(&self) -> Option<&[JsonValue]> {
        match self {
            JsonValue::Array(a) => Some(a.as_slice()),
            _ => None,
        }
    }
}

/// Machine-readable JSON rejection code (never echoes private values).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JsonErrorCode {
    /// Malformed JSON syntax.
    InvalidJson,
    /// Duplicate key inside an object.
    DuplicateKey,
    /// Nesting exceeded configured limit.
    ExcessDepth,
    /// Unexpected type error during parsing.
    TypeError,
}

impl JsonErrorCode {
    /// Canonical uppercase error label matching `localtune`'s JSONL diagnostics.
    pub fn as_str(self) -> &'static str {
        match self {
            JsonErrorCode::InvalidJson => "INVALID_JSON",
            JsonErrorCode::DuplicateKey => "DUPLICATE_KEY",
            JsonErrorCode::ExcessDepth => "EXCESS_DEPTH",
            JsonErrorCode::TypeError => "TYPE_ERROR",
        }
    }
}

struct Parser<'a> {
    bytes: &'a [u8],
    pos: usize,
    max_depth: usize,
}

/// Parse a strict UTF-8 JSON document with bounded nesting depth.
pub fn parse_json_strict(input: &str, max_depth: usize) -> Result<JsonValue, JsonErrorCode> {
    let mut parser = Parser {
        bytes: input.as_bytes(),
        pos: 0,
        max_depth,
    };
    parser.skip_ws();
    let val = parser.parse_value(0)?;
    parser.skip_ws();
    if parser.pos != parser.bytes.len() {
        return Err(JsonErrorCode::InvalidJson);
    }
    Ok(val)
}

impl<'a> Parser<'a> {
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b' ' | b'\t' | b'\r' | b'\n' => self.pos += 1,
                _ => break,
            }
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn parse_value(&mut self, depth: usize) -> Result<JsonValue, JsonErrorCode> {
        let Some(b) = self.peek() else {
            return Err(JsonErrorCode::InvalidJson);
        };
        match b {
            b'"' => Ok(JsonValue::String(self.parse_string()?)),
            b'{' => {
                if depth >= self.max_depth {
                    return Err(JsonErrorCode::ExcessDepth);
                }
                self.parse_object(depth + 1)
            }
            b'[' => {
                if depth >= self.max_depth {
                    return Err(JsonErrorCode::ExcessDepth);
                }
                self.parse_array(depth + 1)
            }
            b't' => self.expect_literal(b"true", JsonValue::Bool(true)),
            b'f' => self.expect_literal(b"false", JsonValue::Bool(false)),
            b'n' => self.expect_literal(b"null", JsonValue::Null),
            b'-' | b'0'..=b'9' => self.parse_number(),
            _ => Err(JsonErrorCode::InvalidJson),
        }
    }

    fn expect_literal(&mut self, lit: &[u8], val: JsonValue) -> Result<JsonValue, JsonErrorCode> {
        if self.bytes.get(self.pos..self.pos + lit.len()) == Some(lit) {
            self.pos += lit.len();
            Ok(val)
        } else {
            Err(JsonErrorCode::InvalidJson)
        }
    }

    fn parse_object(&mut self, depth: usize) -> Result<JsonValue, JsonErrorCode> {
        self.pos += 1; // '{'
        self.skip_ws();
        let mut map = BTreeMap::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonValue::Object(map));
        }
        loop {
            self.skip_ws();
            if self.peek() != Some(b'"') {
                return Err(JsonErrorCode::InvalidJson);
            }
            let key = self.parse_string()?;
            if map.contains_key(&key) {
                return Err(JsonErrorCode::DuplicateKey);
            }
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(JsonErrorCode::InvalidJson);
            }
            self.pos += 1;
            self.skip_ws();
            let val = self.parse_value(depth)?;
            map.insert(key, val);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JsonValue::Object(map));
                }
                _ => return Err(JsonErrorCode::InvalidJson),
            }
        }
    }

    fn parse_array(&mut self, depth: usize) -> Result<JsonValue, JsonErrorCode> {
        self.pos += 1; // '['
        self.skip_ws();
        let mut arr = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonValue::Array(arr));
        }
        loop {
            self.skip_ws();
            arr.push(self.parse_value(depth)?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JsonValue::Array(arr));
                }
                _ => return Err(JsonErrorCode::InvalidJson),
            }
        }
    }

    fn parse_hex4(&mut self) -> Result<u16, JsonErrorCode> {
        let slice = self
            .bytes
            .get(self.pos..self.pos + 4)
            .ok_or(JsonErrorCode::InvalidJson)?;
        let mut val = 0u16;
        for &b in slice {
            let d = match b {
                b'0'..=b'9' => (b - b'0') as u16,
                b'a'..=b'f' => (10 + b - b'a') as u16,
                b'A'..=b'F' => (10 + b - b'A') as u16,
                _ => return Err(JsonErrorCode::InvalidJson),
            };
            val = (val << 4) | d;
        }
        self.pos += 4;
        Ok(val)
    }

    fn parse_string(&mut self) -> Result<String, JsonErrorCode> {
        if self.peek() != Some(b'"') {
            return Err(JsonErrorCode::InvalidJson);
        }
        self.pos += 1;
        let mut out = String::new();
        let start_slice = self.bytes;
        while self.pos < start_slice.len() {
            let b = start_slice[self.pos];
            match b {
                b'"' => {
                    self.pos += 1;
                    return Ok(out);
                }
                b'\\' => {
                    self.pos += 1;
                    let esc = self.peek().ok_or(JsonErrorCode::InvalidJson)?;
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{08}'),
                        b'f' => out.push('\u{0C}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let u1 = self.parse_hex4()?;
                            if (0xD800..=0xDBFF).contains(&u1) {
                                if self.bytes.get(self.pos..self.pos + 2) != Some(b"\\u") {
                                    return Err(JsonErrorCode::InvalidJson);
                                }
                                self.pos += 2;
                                let u2 = self.parse_hex4()?;
                                if !(0xDC00..=0xDFFF).contains(&u2) {
                                    return Err(JsonErrorCode::InvalidJson);
                                }
                                let cp = 0x10000
                                    + (((u1 - 0xD800) as u32) << 10)
                                    + ((u2 - 0xDC00) as u32);
                                let ch = char::from_u32(cp).ok_or(JsonErrorCode::InvalidJson)?;
                                out.push(ch);
                            } else if (0xDC00..=0xDFFF).contains(&u1) {
                                return Err(JsonErrorCode::InvalidJson);
                            } else {
                                let ch =
                                    char::from_u32(u1 as u32).ok_or(JsonErrorCode::InvalidJson)?;
                                out.push(ch);
                            }
                        }
                        _ => return Err(JsonErrorCode::InvalidJson),
                    }
                }
                0x00..=0x1F => return Err(JsonErrorCode::InvalidJson),
                _ => {
                    let rest = std::str::from_utf8(&start_slice[self.pos..])
                        .map_err(|_| JsonErrorCode::InvalidJson)?;
                    let ch = rest.chars().next().ok_or(JsonErrorCode::InvalidJson)?;
                    out.push(ch);
                    self.pos += ch.len_utf8();
                }
            }
        }
        Err(JsonErrorCode::InvalidJson)
    }

    fn parse_number(&mut self) -> Result<JsonValue, JsonErrorCode> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => self.pos += 1,
            Some(b'1'..=b'9') => {
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => return Err(JsonErrorCode::InvalidJson),
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            let frac_start = self.pos;
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
            if self.pos == frac_start {
                return Err(JsonErrorCode::InvalidJson);
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            let exp_start = self.pos;
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
            if self.pos == exp_start {
                return Err(JsonErrorCode::InvalidJson);
            }
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| JsonErrorCode::InvalidJson)?;
        let n = s.parse::<f64>().map_err(|_| JsonErrorCode::InvalidJson)?;
        if !n.is_finite() {
            return Err(JsonErrorCode::InvalidJson);
        }
        Ok(JsonValue::Number(n))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_duplicate_and_escaped_keys() {
        assert_eq!(
            parse_json_strict(r#"{"a":1,"a":2}"#, 4),
            Err(JsonErrorCode::DuplicateKey)
        );
        assert_eq!(
            parse_json_strict(r#"{"id":"1","\u0069d":"2"}"#, 4),
            Err(JsonErrorCode::DuplicateKey)
        );
    }

    #[test]
    fn rejects_excess_depth() {
        assert_eq!(
            parse_json_strict(r#"{"a":{"b":1}}"#, 1),
            Err(JsonErrorCode::ExcessDepth)
        );
    }
}
