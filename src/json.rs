//! Minimal strict JSON parser and serializer with zero dependencies.
//!
//! The parser is fail-closed: it rejects duplicate object keys, trailing
//! garbage, lone surrogates, unescaped control characters, out-of-range
//! numbers and nesting deeper than [`MAX_DEPTH`]. Inputs larger than
//! [`MAX_JSON_BYTES`] are rejected before scanning.

use crate::error::InferError;

/// Maximum JSON container nesting depth accepted by [`parse`].
pub const MAX_DEPTH: usize = 32;
/// Maximum accepted JSON document size in bytes (`4 MiB`).
pub const MAX_JSON_BYTES: usize = 4 * 1024 * 1024;

/// A parsed JSON value.
///
/// Integers keep their exact width (`Uint` / `Int`) so 64-bit values such as
/// random seeds round-trip without floating-point precision loss.
#[derive(Debug, Clone, PartialEq)]
pub enum Json {
    Null,
    Bool(bool),
    Uint(u64),
    Int(i64),
    Float(f64),
    Str(String),
    Array(Vec<Json>),
    Object(Vec<(String, Json)>),
}

impl Json {
    /// Build an object from `(key, value)` pairs, preserving insertion order.
    pub fn object<I, K>(entries: I) -> Json
    where
        I: IntoIterator<Item = (K, Json)>,
        K: Into<String>,
    {
        Json::Object(
            entries
                .into_iter()
                .map(|(key, value)| (key.into(), value))
                .collect(),
        )
    }

    /// Look up an object member (`None` for non-objects or missing keys).
    pub fn get(&self, key: &str) -> Option<&Json> {
        match self {
            Json::Object(entries) => entries
                .iter()
                .find(|(entry_key, _)| entry_key == key)
                .map(|(_, value)| value),
            _ => None,
        }
    }

    pub fn as_object(&self) -> Option<&[(String, Json)]> {
        match self {
            Json::Object(entries) => Some(entries),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[Json]> {
        match self {
            Json::Array(items) => Some(items),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Json::Str(value) => Some(value),
            _ => None,
        }
    }

    pub fn is_null(&self) -> bool {
        matches!(self, Json::Null)
    }

    /// Parse a JSON document, enforcing size and nesting caps.
    pub fn parse(input: &str) -> Result<Json, InferError> {
        if input.len() > MAX_JSON_BYTES {
            return Err(InferError::Protocol(format!(
                "JSON document exceeds {MAX_JSON_BYTES} bytes"
            )));
        }
        let mut parser = Parser {
            input,
            bytes: input.as_bytes(),
            pos: 0,
        };
        parser.skip_whitespace();
        let value = parser.parse_value(0)?;
        parser.skip_whitespace();
        if parser.pos != parser.bytes.len() {
            return Err(parser.error("trailing characters after JSON value"));
        }
        Ok(value)
    }

    /// Serialize to a compact, valid JSON document.
    pub fn to_json_string(&self) -> String {
        let mut out = String::new();
        self.write_into(&mut out);
        out
    }

    fn write_into(&self, out: &mut String) {
        match self {
            Json::Null => out.push_str("null"),
            Json::Bool(true) => out.push_str("true"),
            Json::Bool(false) => out.push_str("false"),
            Json::Uint(value) => {
                use std::fmt::Write as _;
                let _ = write!(out, "{value}");
            }
            Json::Int(value) => {
                use std::fmt::Write as _;
                let _ = write!(out, "{value}");
            }
            Json::Float(value) => {
                if value.is_finite() {
                    use std::fmt::Write as _;
                    let _ = write!(out, "{value}");
                } else {
                    out.push_str("null");
                }
            }
            Json::Str(value) => write_escaped(value, out),
            Json::Array(items) => {
                out.push('[');
                for (index, item) in items.iter().enumerate() {
                    if index > 0 {
                        out.push(',');
                    }
                    item.write_into(out);
                }
                out.push(']');
            }
            Json::Object(entries) => {
                out.push('{');
                for (index, (key, value)) in entries.iter().enumerate() {
                    if index > 0 {
                        out.push(',');
                    }
                    write_escaped(key, out);
                    out.push(':');
                    value.write_into(out);
                }
                out.push('}');
            }
        }
    }
}

impl From<&str> for Json {
    fn from(value: &str) -> Self {
        Json::Str(value.to_string())
    }
}

impl From<String> for Json {
    fn from(value: String) -> Self {
        Json::Str(value)
    }
}

impl From<bool> for Json {
    fn from(value: bool) -> Self {
        Json::Bool(value)
    }
}

impl From<u8> for Json {
    fn from(value: u8) -> Self {
        Json::Uint(u64::from(value))
    }
}

impl From<u16> for Json {
    fn from(value: u16) -> Self {
        Json::Uint(u64::from(value))
    }
}

impl From<u32> for Json {
    fn from(value: u32) -> Self {
        Json::Uint(u64::from(value))
    }
}

impl From<u64> for Json {
    fn from(value: u64) -> Self {
        Json::Uint(value)
    }
}

impl From<usize> for Json {
    fn from(value: usize) -> Self {
        Json::Uint(value as u64)
    }
}

impl From<i64> for Json {
    fn from(value: i64) -> Self {
        Json::Int(value)
    }
}

impl From<f64> for Json {
    fn from(value: f64) -> Self {
        Json::Float(value)
    }
}

fn write_escaped(value: &str, out: &mut String) {
    out.push('"');
    for ch in value.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            control if (control as u32) < 0x20 => {
                use std::fmt::Write as _;
                let _ = write!(out, "\\u{:04x}", control as u32);
            }
            other => out.push(other),
        }
    }
    out.push('"');
}

struct Parser<'a> {
    input: &'a str,
    bytes: &'a [u8],
    pos: usize,
}

impl Parser<'_> {
    fn error(&self, message: &str) -> InferError {
        InferError::Protocol(format!("invalid JSON at byte {}: {message}", self.pos))
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn skip_whitespace(&mut self) {
        while matches!(self.bytes.get(self.pos), Some(b' ' | b'\n' | b'\r' | b'\t')) {
            self.pos += 1;
        }
    }

    fn parse_value(&mut self, depth: usize) -> Result<Json, InferError> {
        let byte = self
            .peek()
            .ok_or_else(|| self.error("unexpected end of input"))?;
        match byte {
            b'{' | b'[' => {
                if depth >= MAX_DEPTH {
                    return Err(self.error("nesting exceeds maximum depth of 32"));
                }
                if byte == b'{' {
                    self.parse_object(depth)
                } else {
                    self.parse_array(depth)
                }
            }
            b'"' => Ok(Json::Str(self.parse_string()?)),
            b't' => self.parse_literal("true", Json::Bool(true)),
            b'f' => self.parse_literal("false", Json::Bool(false)),
            b'n' => self.parse_literal("null", Json::Null),
            b'-' | b'0'..=b'9' => self.parse_number(),
            _ => Err(self.error("unexpected character")),
        }
    }

    fn parse_literal(&mut self, literal: &str, value: Json) -> Result<Json, InferError> {
        if self.bytes[self.pos..].starts_with(literal.as_bytes()) {
            self.pos += literal.len();
            Ok(value)
        } else {
            Err(self.error("invalid literal"))
        }
    }

    fn parse_object(&mut self, depth: usize) -> Result<Json, InferError> {
        self.pos += 1; // '{'
        let mut entries: Vec<(String, Json)> = Vec::new();
        self.skip_whitespace();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(Json::Object(entries));
        }
        loop {
            self.skip_whitespace();
            if self.peek() != Some(b'"') {
                return Err(self.error("expected object key string"));
            }
            let key = self.parse_string()?;
            if entries.iter().any(|(existing, _)| existing == &key) {
                return Err(self.error("duplicate object key"));
            }
            self.skip_whitespace();
            if self.peek() != Some(b':') {
                return Err(self.error("expected ':' after object key"));
            }
            self.pos += 1;
            self.skip_whitespace();
            let value = self.parse_value(depth + 1)?;
            entries.push((key, value));
            self.skip_whitespace();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(Json::Object(entries));
                }
                _ => return Err(self.error("expected ',' or '}' in object")),
            }
        }
    }

    fn parse_array(&mut self, depth: usize) -> Result<Json, InferError> {
        self.pos += 1; // '['
        let mut items = Vec::new();
        self.skip_whitespace();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(Json::Array(items));
        }
        loop {
            self.skip_whitespace();
            let value = self.parse_value(depth + 1)?;
            items.push(value);
            self.skip_whitespace();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b']') => {
                    self.pos += 1;
                    return Ok(Json::Array(items));
                }
                _ => return Err(self.error("expected ',' or ']' in array")),
            }
        }
    }

    fn parse_string(&mut self) -> Result<String, InferError> {
        if self.peek() != Some(b'"') {
            return Err(self.error("expected string"));
        }
        self.pos += 1;
        let mut out = String::new();
        let mut chunk_start = self.pos;
        loop {
            let Some(&byte) = self.bytes.get(self.pos) else {
                return Err(self.error("unterminated string"));
            };
            match byte {
                b'"' => {
                    out.push_str(&self.input[chunk_start..self.pos]);
                    self.pos += 1;
                    return Ok(out);
                }
                b'\\' => {
                    out.push_str(&self.input[chunk_start..self.pos]);
                    self.pos += 1;
                    let Some(&escape) = self.bytes.get(self.pos) else {
                        return Err(self.error("unterminated escape sequence"));
                    };
                    self.pos += 1;
                    match escape {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{08}'),
                        b'f' => out.push('\u{0c}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let code = self.parse_hex4()?;
                            if (0xD800..=0xDBFF).contains(&code) {
                                let has_low = self.bytes.get(self.pos) == Some(&b'\\')
                                    && self.bytes.get(self.pos + 1) == Some(&b'u');
                                if !has_low {
                                    return Err(self.error("unpaired high surrogate"));
                                }
                                self.pos += 2;
                                let low = self.parse_hex4()?;
                                if !(0xDC00..=0xDFFF).contains(&low) {
                                    return Err(self.error("invalid low surrogate"));
                                }
                                let scalar = 0x1_0000
                                    + ((u32::from(code) - 0xD800) << 10)
                                    + (u32::from(low) - 0xDC00);
                                let ch = char::from_u32(scalar)
                                    .ok_or_else(|| self.error("invalid unicode scalar"))?;
                                out.push(ch);
                            } else if (0xDC00..=0xDFFF).contains(&code) {
                                return Err(self.error("unpaired low surrogate"));
                            } else {
                                let ch = char::from_u32(u32::from(code))
                                    .ok_or_else(|| self.error("invalid unicode scalar"))?;
                                out.push(ch);
                            }
                        }
                        _ => return Err(self.error("invalid escape sequence")),
                    }
                    chunk_start = self.pos;
                }
                0x00..=0x1f => {
                    return Err(self.error("unescaped control character in string"));
                }
                _ => self.pos += 1,
            }
        }
    }

    fn parse_hex4(&mut self) -> Result<u16, InferError> {
        if self.pos + 4 > self.bytes.len() {
            return Err(self.error("truncated unicode escape"));
        }
        let mut value = 0_u16;
        for _ in 0..4 {
            let digit = match self.bytes[self.pos] {
                byte @ b'0'..=b'9' => u16::from(byte - b'0'),
                byte @ b'a'..=b'f' => u16::from(byte - b'a') + 10,
                byte @ b'A'..=b'F' => u16::from(byte - b'A') + 10,
                _ => return Err(self.error("invalid hex digit in unicode escape")),
            };
            value = (value << 4) | digit;
            self.pos += 1;
        }
        Ok(value)
    }

    fn parse_number(&mut self) -> Result<Json, InferError> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => {
                self.pos += 1;
                if matches!(self.peek(), Some(b'0'..=b'9')) {
                    return Err(self.error("leading zeros are not allowed"));
                }
            }
            Some(b'1'..=b'9') => {
                self.pos += 1;
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => return Err(self.error("invalid number")),
        }
        let mut is_float = false;
        if self.peek() == Some(b'.') {
            is_float = true;
            self.pos += 1;
            let digits_start = self.pos;
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
            if self.pos == digits_start {
                return Err(self.error("missing digits after decimal point"));
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            is_float = true;
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            let digits_start = self.pos;
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
            if self.pos == digits_start {
                return Err(self.error("missing digits in exponent"));
            }
        }
        let token = &self.input[start..self.pos];
        if is_float {
            let value: f64 = token
                .parse()
                .map_err(|_| self.error("invalid floating-point number"))?;
            if !value.is_finite() {
                return Err(self.error("number is out of range"));
            }
            Ok(Json::Float(value))
        } else if token.starts_with('-') {
            let value: i64 = token
                .parse()
                .map_err(|_| self.error("integer is out of range"))?;
            Ok(Json::Int(value))
        } else {
            let value: u64 = token
                .parse()
                .map_err(|_| self.error("integer is out of range"))?;
            Ok(Json::Uint(value))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_nested_values() {
        let source = r#"{"a":[1,-2,3.5,true,false,null,"x\"y\\z\n\u00e9\uD83D\uDE00"],"b":{"c":18446744073709551615}}"#;
        let value = Json::parse(source).expect("parse");
        let encoded = value.to_json_string();
        let reparsed = Json::parse(&encoded).expect("reparse");
        assert_eq!(value, reparsed);
        assert_eq!(
            value.get("b").and_then(|b| b.get("c")),
            Some(&Json::Uint(u64::MAX))
        );
        assert_eq!(
            value.get("a").and_then(Json::as_array).map(<[Json]>::len),
            Some(7)
        );
        assert_eq!(
            value
                .get("a")
                .and_then(Json::as_array)
                .and_then(|items| items[6].as_str()),
            Some("x\"y\\z\n\u{00e9}\u{1f600}")
        );
    }

    #[test]
    fn serializer_escapes_controls_and_quotes() {
        let value = Json::Str("a\"b\\c\n\r\t\u{08}\u{0c}\u{01}".to_string());
        let encoded = value.to_json_string();
        assert_eq!(encoded, "\"a\\\"b\\\\c\\n\\r\\t\\b\\f\\u0001\"");
        assert_eq!(Json::parse(&encoded).expect("parse"), value);
    }

    #[test]
    fn rejects_malformed_documents() {
        for bad in [
            "",
            "{",
            "{\"a\":}",
            "{\"a\":1,}",
            "[1,]",
            "{\"a\":1} trailing",
            "{\"a\":1,\"a\":2}",
            "\"unterminated",
            "\"bad \\x escape\"",
            "\"lone \\uD800 surrogate\"",
            "\"lone \\uDC00 surrogate\"",
            "\"raw \u{0001} control\"",
            "01",
            "1.",
            ".5",
            "1e",
            "+1",
            "1e999",
            "18446744073709551616",
            "NaN",
            "tru",
        ] {
            assert!(
                matches!(Json::parse(bad), Err(InferError::Protocol(_))),
                "expected rejection for {bad:?}"
            );
        }
    }

    #[test]
    fn enforces_nesting_depth_cap() {
        let depth_ok = format!("{}0{}", "[".repeat(MAX_DEPTH), "]".repeat(MAX_DEPTH));
        assert!(Json::parse(&depth_ok).is_ok());
        let depth_too_deep = format!(
            "{}0{}",
            "[".repeat(MAX_DEPTH + 1),
            "]".repeat(MAX_DEPTH + 1)
        );
        assert!(Json::parse(&depth_too_deep).is_err());
        let empty_too_deep = format!("{}{}", "[".repeat(MAX_DEPTH + 1), "]".repeat(MAX_DEPTH + 1));
        assert!(Json::parse(&empty_too_deep).is_err());
    }

    #[test]
    fn enforces_size_cap() {
        let oversized = format!("\"{}\"", "a".repeat(MAX_JSON_BYTES));
        assert!(Json::parse(&oversized).is_err());
    }

    #[test]
    fn serializes_non_finite_floats_as_null() {
        assert_eq!(Json::from(f64::NAN).to_json_string(), "null");
        assert_eq!(Json::from(f64::INFINITY).to_json_string(), "null");
        assert_eq!(Json::from(-0.5_f64).to_json_string(), "-0.5");
    }
}
