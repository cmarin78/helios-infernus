//! Minimal GPT-2 / Qwen2 byte-level BPE tokenizer read from GGUF metadata.
//!
//! The tokenizer consumes the `tokenizer.ggml.*` tables embedded in the GGUF
//! header, builds a merge-rank table keyed by symbol ids, and implements the
//! Qwen2 pre-tokenization pattern without any regex dependency.

use crate::error::InferError;
use crate::gguf::{Gguf, GgufValue};
use std::collections::HashMap;

/// Tokenizer extracted from GGUF metadata.
pub struct Tokenizer {
    tokens: Vec<String>,
    token_to_id: HashMap<String, u32>,
    /// (pair_key -> (merge_rank, merged_token_id))
    merges: HashMap<u64, (u32, u32)>,
    char_to_byte: HashMap<char, u8>,
    byte_char_id: [u32; 256],
    /// BOS token id, if the model defines one.
    pub bos_token_id: Option<u32>,
    /// EOS token id, if the model defines one.
    pub eos_token_id: Option<u32>,
    /// Padding token id, if the model defines one.
    pub padding_token_id: Option<u32>,
    /// Unknown token id, if the model defines one.
    pub unk_token_id: Option<u32>,
    /// Whether `encode` should prepend the BOS token.
    pub add_bos_token: bool,
}

impl Tokenizer {
    /// Build a tokenizer from the metadata of `gguf`.
    ///
    /// The large tokenizer arrays are removed from `gguf.metadata` as they are
    /// consumed, so the metadata map does not keep a second copy.
    pub fn from_gguf(gguf: &mut Gguf) -> Result<Self, InferError> {
        let model = gguf
            .get_string("tokenizer.ggml.model")
            .ok_or_else(|| InferError::MissingMetadata("tokenizer.ggml.model".to_string()))?
            .to_string();
        if model != "gpt2" {
            return Err(InferError::Tokenizer(format!(
                "unsupported tokenizer.ggml.model `{model}` (only gpt2 BPE is supported)"
            )));
        }

        let tokens = take_string_array(gguf, "tokenizer.ggml.tokens")?;
        if tokens.is_empty() {
            return Err(InferError::Tokenizer(
                "tokenizer vocabulary is empty".to_string(),
            ));
        }
        if tokens.len() > u32::MAX as usize {
            return Err(InferError::Tokenizer(
                "tokenizer vocabulary exceeds u32::MAX entries".to_string(),
            ));
        }

        if let Some(token_types) = gguf.take_metadata("tokenizer.ggml.token_type") {
            let values = token_types.as_array().ok_or_else(|| {
                InferError::Tokenizer("tokenizer.ggml.token_type is not an array".to_string())
            })?;
            if values.len() != tokens.len() {
                return Err(InferError::Tokenizer(format!(
                    "token_type has {} entries but vocabulary has {}",
                    values.len(),
                    tokens.len()
                )));
            }
        }

        let merges_raw = take_string_array(gguf, "tokenizer.ggml.merges")?;

        let mut token_to_id = HashMap::new();
        token_to_id
            .try_reserve(tokens.len())
            .map_err(|_| InferError::Tokenizer("cannot allocate token map".to_string()))?;
        for (id, token) in tokens.iter().enumerate() {
            let id = id as u32;
            if token_to_id.insert(token.clone(), id).is_some() {
                return Err(InferError::Tokenizer(format!(
                    "duplicate vocabulary entry `{token}`"
                )));
            }
        }

        let mut merges = HashMap::new();
        merges
            .try_reserve(merges_raw.len())
            .map_err(|_| InferError::Tokenizer("cannot allocate merge map".to_string()))?;
        for (rank, merge) in merges_raw.iter().enumerate() {
            let (left, right) = merge
                .split_once(' ')
                .ok_or_else(|| InferError::Tokenizer(format!("malformed merge entry `{merge}`")))?;
            let left_id = *token_to_id.get(left).ok_or_else(|| {
                InferError::Tokenizer(format!("merge `{merge}` references unknown left token"))
            })?;
            let right_id = *token_to_id.get(right).ok_or_else(|| {
                InferError::Tokenizer(format!("merge `{merge}` references unknown right token"))
            })?;
            let merged = format!("{left}{right}");
            let merged_id = *token_to_id.get(&merged).ok_or_else(|| {
                InferError::Tokenizer(format!(
                    "merge `{merge}` produces token `{merged}` missing from vocabulary"
                ))
            })?;
            let rank = u32::try_from(rank)
                .map_err(|_| InferError::Tokenizer("merge rank overflow".to_string()))?;
            merges.insert(pair_key(left_id, right_id), (rank, merged_id));
        }

        let byte_to_char = gpt2_bytes_to_unicode();
        let mut char_to_byte = HashMap::with_capacity(256);
        let mut byte_char_id = [0u32; 256];
        for (byte, ch) in byte_to_char.iter().enumerate() {
            char_to_byte.insert(*ch, byte as u8);
            let single = ch.to_string();
            byte_char_id[byte] = *token_to_id.get(&single).ok_or_else(|| {
                InferError::Tokenizer(format!(
                    "vocabulary is missing single-byte token for byte {byte}"
                ))
            })?;
        }

        let bos_token_id = optional_token_id(gguf, "tokenizer.ggml.bos_token_id")?;
        let eos_token_id = optional_token_id(gguf, "tokenizer.ggml.eos_token_id")?;
        let padding_token_id = optional_token_id(gguf, "tokenizer.ggml.padding_token_id")?;
        let unk_token_id = optional_token_id(gguf, "tokenizer.ggml.unk_token_id")?;
        let add_bos_token = match gguf.get("tokenizer.ggml.add_bos_token") {
            None => false,
            Some(value) => value.as_bool().ok_or_else(|| {
                InferError::Tokenizer("tokenizer.ggml.add_bos_token is not a boolean".to_string())
            })?,
        };

        Ok(Self {
            tokens,
            token_to_id,
            merges,
            char_to_byte,
            byte_char_id,
            bos_token_id,
            eos_token_id,
            padding_token_id,
            unk_token_id,
            add_bos_token,
        })
    }

    /// Number of tokens in the vocabulary.
    pub fn vocab_size(&self) -> usize {
        self.tokens.len()
    }

    /// Raw token string as stored in the vocabulary.
    pub fn token_text(&self, id: u32) -> Option<&str> {
        self.tokens.get(id as usize).map(String::as_str)
    }

    /// Look up the token id of a vocabulary string.
    pub fn token_id(&self, token: &str) -> Option<u32> {
        self.token_to_id.get(token).copied()
    }

    /// Whether `id` terminates generation (end-of-sequence token).
    pub fn is_stop_token(&self, id: u32) -> bool {
        self.eos_token_id == Some(id)
    }

    /// Encode UTF-8 text into token ids using byte-level BPE.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>, InferError> {
        let mut out = Vec::new();
        if self.add_bos_token {
            if let Some(bos) = self.bos_token_id {
                out.push(bos);
            }
        }
        for piece in pretokenize(text) {
            self.bpe_piece(&piece, &mut out)?;
        }
        Ok(out)
    }

    /// Strict byte-level decode: every token must map to valid UTF-8.
    pub fn decode(&self, ids: &[u32]) -> Result<String, InferError> {
        let mut bytes = Vec::new();
        for &id in ids {
            self.token_bytes_into(id, &mut bytes)?;
        }
        String::from_utf8(bytes)
            .map_err(|error| InferError::Tokenizer(format!("decoded bytes are not UTF-8: {error}")))
    }

    /// Lossy decode for generated token streams that may end mid-codepoint.
    pub fn decode_lossy(&self, ids: &[u32]) -> Result<String, InferError> {
        let mut bytes = Vec::new();
        for &id in ids {
            self.token_bytes_into(id, &mut bytes)?;
        }
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }

    /// Append the byte representation of token `id` to `out`.
    pub fn token_bytes_into(&self, id: u32, out: &mut Vec<u8>) -> Result<(), InferError> {
        let token = self
            .tokens
            .get(id as usize)
            .ok_or_else(|| InferError::Tokenizer(format!("token id {id} out of range")))?;
        let mut buf = [0u8; 4];
        for ch in token.chars() {
            if let Some(&byte) = self.char_to_byte.get(&ch) {
                out.push(byte);
            } else {
                out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
            }
        }
        Ok(())
    }

    fn bpe_piece(&self, piece: &str, out: &mut Vec<u32>) -> Result<(), InferError> {
        if piece.is_empty() {
            return Ok(());
        }
        let mut symbols: Vec<u32> = piece
            .as_bytes()
            .iter()
            .map(|&b| self.byte_char_id[b as usize])
            .collect();
        while symbols.len() > 1 {
            let mut best: Option<(u32, u32, usize)> = None; // (rank, merged, index)
            for i in 0..symbols.len() - 1 {
                let key = pair_key(symbols[i], symbols[i + 1]);
                if let Some(&(rank, merged)) = self.merges.get(&key) {
                    if best.is_none_or(|(best_rank, _, _)| rank < best_rank) {
                        best = Some((rank, merged, i));
                    }
                }
            }
            let Some((_, merged, index)) = best else {
                break;
            };
            let left = symbols[index];
            let right = symbols[index + 1];
            let mut next = Vec::with_capacity(symbols.len());
            let mut i = 0;
            while i < symbols.len() {
                if i + 1 < symbols.len() && symbols[i] == left && symbols[i + 1] == right {
                    next.push(merged);
                    i += 2;
                } else {
                    next.push(symbols[i]);
                    i += 1;
                }
            }
            symbols = next;
        }
        out.extend_from_slice(&symbols);
        Ok(())
    }
}

fn pair_key(left: u32, right: u32) -> u64 {
    ((left as u64) << 32) | right as u64
}

fn optional_token_id(gguf: &Gguf, key: &str) -> Result<Option<u32>, InferError> {
    match gguf.get(key) {
        None => Ok(None),
        Some(value) => {
            let raw = value.as_u64().ok_or_else(|| {
                InferError::Tokenizer(format!("{key} is not an unsigned integer"))
            })?;
            let id = u32::try_from(raw)
                .map_err(|_| InferError::Tokenizer(format!("{key} does not fit in u32")))?;
            Ok(Some(id))
        }
    }
}

fn take_string_array(gguf: &mut Gguf, key: &str) -> Result<Vec<String>, InferError> {
    let value = gguf
        .take_metadata(key)
        .ok_or_else(|| InferError::MissingMetadata(key.to_string()))?;
    let GgufValue::Array(items) = value else {
        return Err(InferError::Tokenizer(format!("{key} is not an array")));
    };
    let mut out = Vec::new();
    out.try_reserve(items.len())
        .map_err(|_| InferError::Tokenizer(format!("cannot allocate {key}")))?;
    for item in items {
        let GgufValue::String(text) = item else {
            return Err(InferError::Tokenizer(format!(
                "{key} contains a non-string element"
            )));
        };
        out.push(text);
    }
    Ok(out)
}

/// GPT-2 byte-to-unicode table used by the Qwen2 tokenizer.
fn gpt2_bytes_to_unicode() -> [char; 256] {
    let mut bytes: Vec<u8> = Vec::with_capacity(256);
    let mut codepoints: Vec<u32> = Vec::with_capacity(256);
    for b in 33u8..=126 {
        bytes.push(b);
        codepoints.push(b as u32);
    }
    for b in 161u8..=172 {
        bytes.push(b);
        codepoints.push(b as u32);
    }
    for b in 174u8..=255 {
        bytes.push(b);
        codepoints.push(b as u32);
    }
    let mut extra = 0u32;
    for b in 0u16..=255 {
        let b = b as u8;
        if !bytes.contains(&b) {
            bytes.push(b);
            codepoints.push(256 + extra);
            extra += 1;
        }
    }
    let mut map = ['\0'; 256];
    for (&byte, &codepoint) in bytes.iter().zip(codepoints.iter()) {
        map[byte as usize] = char::from_u32(codepoint).unwrap_or('\u{fffd}');
    }
    map
}

fn is_letter(c: char) -> bool {
    c.is_alphabetic()
}

fn is_number(c: char) -> bool {
    c.is_numeric()
}

fn is_space(c: char) -> bool {
    c.is_whitespace()
}

fn is_newline(c: char) -> bool {
    c == '\r' || c == '\n'
}

/// Qwen2 pre-tokenizer pattern, implemented by hand:
/// `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
fn pretokenize(text: &str) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    let n = chars.len();
    let mut pieces = Vec::new();
    let mut pos = 0;
    while pos < n {
        let end = match_piece(&chars, pos).unwrap_or(pos + 1);
        pieces.push(chars[pos..end].iter().collect());
        pos = end;
    }
    pieces
}

fn match_contraction(chars: &[char], pos: usize) -> Option<usize> {
    if chars[pos] != '\'' {
        return None;
    }
    let rest = &chars[pos + 1..];
    for suffix in ["re", "ve", "ll", "s", "t", "m", "d"] {
        let ok = rest.len() >= suffix.len()
            && rest[..suffix.len()]
                .iter()
                .zip(suffix.chars())
                .all(|(&a, b)| a.is_ascii() && (a as u8).to_ascii_lowercase() == b as u8);
        if ok {
            return Some(pos + 1 + suffix.len());
        }
    }
    None
}

fn match_piece(chars: &[char], pos: usize) -> Option<usize> {
    let n = chars.len();
    let current = chars[pos];

    // 1. Contractions: (?i:'s|'t|'re|'ve|'m|'ll|'d)
    if let Some(end) = match_contraction(chars, pos) {
        return Some(end);
    }

    // 2. [^\r\n\p{L}\p{N}]?\p{L}+
    if is_letter(current) {
        let mut j = pos;
        while j < n && is_letter(chars[j]) {
            j += 1;
        }
        return Some(j);
    }
    if !is_newline(current)
        && !is_letter(current)
        && !is_number(current)
        && pos + 1 < n
        && is_letter(chars[pos + 1])
    {
        let mut j = pos + 1;
        while j < n && is_letter(chars[j]) {
            j += 1;
        }
        return Some(j);
    }

    // 3. \p{N}
    if is_number(current) {
        return Some(pos + 1);
    }

    // 4. ?[^\s\p{L}\p{N}]+[\r\n]*
    let mut j = pos;
    if chars[j] == ' '
        && j + 1 < n
        && !is_space(chars[j + 1])
        && !is_letter(chars[j + 1])
        && !is_number(chars[j + 1])
    {
        j += 1;
    }
    if !is_space(chars[j]) && !is_letter(chars[j]) && !is_number(chars[j]) {
        while j < n && !is_space(chars[j]) && !is_letter(chars[j]) && !is_number(chars[j]) {
            j += 1;
        }
        while j < n && is_newline(chars[j]) {
            j += 1;
        }
        return Some(j);
    }

    // 5. \s*[\r\n]+
    if is_space(current) {
        let mut k = pos;
        let mut last_newline = None;
        while k < n && is_space(chars[k]) {
            if is_newline(chars[k]) {
                last_newline = Some(k);
            }
            k += 1;
        }
        if let Some(last) = last_newline {
            return Some(last + 1);
        }
    }

    // 6. \s+(?!\S)
    if is_space(current) {
        let mut k = pos;
        while k < n && is_space(chars[k]) {
            k += 1;
        }
        let run = k - pos;
        if k == n {
            return Some(k);
        }
        if run >= 2 {
            return Some(k - 1);
        }
    }

    // 7. \s+
    if is_space(current) {
        let mut k = pos;
        while k < n && is_space(chars[k]) {
            k += 1;
        }
        return Some(k);
    }

    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::GGUF_VERSION;
    use crate::mmap::Mmap;

    const REAL_MODEL: &str =
        "/home/cmarin78/Documents/Projects/Antigravity/light-reasoning/models/qwen2.5-0.5b-instruct-q8_0.gguf";

    #[test]
    fn byte_encoder_maps_space_and_ascii() {
        let map = gpt2_bytes_to_unicode();
        assert_eq!(map[b' ' as usize], '\u{0120}');
        assert_eq!(map[b'A' as usize], 'A');
        assert_eq!(map[0], '\u{0100}');
        assert_eq!(map[255], '\u{00ff}');
        // No duplicates.
        let mut seen = std::collections::HashSet::new();
        for ch in map {
            assert!(seen.insert(ch), "duplicate byte mapping {ch:?}");
        }
    }

    #[test]
    fn pretokenizer_matches_qwen2_pattern() {
        let pieces = pretokenize("The capital of France is");
        assert_eq!(pieces, vec!["The", " capital", " of", " France", " is"]);

        let pieces = pretokenize("Hello, world!\n\nNext");
        assert_eq!(pieces, vec!["Hello", ",", " world", "!\n\n", "Next"]);

        let pieces = pretokenize("it's 42  spaces");
        assert_eq!(pieces, vec!["it", "'s", " ", "4", "2", " ", " spaces"]);

        let pieces = pretokenize("a  b");
        assert_eq!(pieces, vec!["a", " ", " b"]);
    }

    fn build_tokenizer_buf(tokens: &[&str], merges: &[&str]) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&GGUF_VERSION.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes()); // tensors
        buf.extend_from_slice(&3u64.to_le_bytes()); // kv count
        let push_str = |buf: &mut Vec<u8>, s: &str| {
            buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
            buf.extend_from_slice(s.as_bytes());
        };
        // tokenizer.ggml.model = gpt2
        push_str(&mut buf, "tokenizer.ggml.model");
        buf.extend_from_slice(&8u32.to_le_bytes());
        push_str(&mut buf, "gpt2");
        // tokens array
        push_str(&mut buf, "tokenizer.ggml.tokens");
        buf.extend_from_slice(&9u32.to_le_bytes());
        buf.extend_from_slice(&8u32.to_le_bytes()); // element type string
        buf.extend_from_slice(&(tokens.len() as u64).to_le_bytes());
        for token in tokens {
            push_str(&mut buf, token);
        }
        // merges array
        push_str(&mut buf, "tokenizer.ggml.merges");
        buf.extend_from_slice(&9u32.to_le_bytes());
        buf.extend_from_slice(&8u32.to_le_bytes());
        buf.extend_from_slice(&(merges.len() as u64).to_le_bytes());
        for merge in merges {
            push_str(&mut buf, merge);
        }
        let pos = buf.len();
        buf.extend(std::iter::repeat_n(0u8, (32 - pos % 32) % 32));
        buf
    }

    fn synthetic_tokenizer() -> Tokenizer {
        let map = gpt2_bytes_to_unicode();
        let mut tokens: Vec<String> = map.iter().map(|ch| ch.to_string()).collect();
        tokens.push("ab".to_string());
        tokens.push("abc".to_string());
        let refs: Vec<&str> = tokens.iter().map(String::as_str).collect();
        let mut buf = build_tokenizer_buf(&refs, &["a b", "ab c"]);
        let mut gguf = Gguf::parse(&buf).expect("synthetic tokenizer parses");
        buf.clear();
        Tokenizer::from_gguf(&mut gguf).expect("synthetic tokenizer loads")
    }

    #[test]
    fn synthetic_bpe_merges_and_roundtrips() {
        let tokenizer = synthetic_tokenizer();
        let ids = tokenizer.encode("abc ab").expect("encode");
        assert_eq!(
            ids,
            vec![
                tokenizer.token_to_id["abc"],
                tokenizer.token_to_id["\u{0120}"],
                tokenizer.token_to_id["ab"],
            ]
        );
        let text = tokenizer.decode(&ids).expect("decode");
        assert_eq!(text, "abc ab");
    }

    #[test]
    fn real_model_roundtrip_if_present() {
        if !std::path::Path::new(REAL_MODEL).exists() {
            eprintln!("skipping real-model tokenizer test: {REAL_MODEL} not found");
            return;
        }
        let mmap = Mmap::open(REAL_MODEL).expect("map real model");
        let mut gguf = Gguf::parse(mmap.as_slice()).expect("parse real GGUF");
        let tokenizer = Tokenizer::from_gguf(&mut gguf).expect("load real tokenizer");
        assert!(tokenizer.vocab_size() > 150_000);
        for text in [
            "The capital of France is",
            "Hello, world!\n\nNext line with 123 numbers.",
            "Héllo, 世界! café — naïve",
        ] {
            let ids = tokenizer.encode(text).expect("encode");
            assert!(!ids.is_empty(), "empty tokenization for {text:?}");
            let decoded = tokenizer.decode(&ids).expect("decode");
            assert_eq!(decoded, text, "roundtrip mismatch for {text:?}");
        }

        let prefix_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("benches/prompts/fixed_prefix.txt");
        let tails_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("benches/prompts/variable_tails.json");
        if let (Ok(prefix), Ok(tails)) = (
            std::fs::read_to_string(&prefix_path),
            std::fs::read_to_string(&tails_path),
        ) {
            // Parse the first tail's "text" value without external crates.
            if let Some(start) = tails.find("\"text\": \"") {
                let rest = &tails[start + "\"text\": \"".len()..];
                if let Some(end) = rest.find('"') {
                    let prompt = format!("{prefix}\n\n{}", &rest[..end]);
                    let ids = tokenizer.encode(&prompt).expect("encode baseline prompt");
                    assert_eq!(
                        ids.len(),
                        477,
                        "baseline prompt must tokenize to 477 tokens like llama.cpp"
                    );
                }
            }
        }
    }
}
