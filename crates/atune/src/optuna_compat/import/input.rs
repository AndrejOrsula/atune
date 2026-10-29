//! Source admission for the Optuna journal importer: bounded JSONL line
//! reading, the allocation-free JSON entry preflight, and the string-aware
//! rewrite of Python's bare non-finite tokens into quoted sentinels.

use std::borrow::Cow;
use std::io::BufRead;

use atune_core::error::{Error, Result};
use serde_json::Value;

use super::importer;
use super::importer::{
    IMPORT_LINE_BYTES_RESOURCE, IMPORT_MODEL_ENTRIES_RESOURCE, IMPORT_OPERATIONS_RESOURCE,
    IMPORT_SOURCE_BYTES_RESOURCE, ImportOptions,
};

// Quoted sentinels the non-finite sanitizer substitutes for the bare Python
// JSON tokens, chosen so they cannot collide with real string data.
const SENTINEL_NAN: &str = "\"@@atune_nonfinite:nan@@\"";
const SENTINEL_POS_INF: &str = "\"@@atune_nonfinite:+inf@@\"";
const SENTINEL_NEG_INF: &str = "\"@@atune_nonfinite:-inf@@\"";

// serde_json 1.0.151's Deserializer starts with remaining_depth = 128 and
// accepts 127 nested containers; the container that would decrement it to
// zero is rejected. Keep the admission walk at that accepted maximum, so
// malformed deep input cannot grow its own frame stack up to the much larger
// model-entry limit. The unit test below checks this boundary against the
// actual dependency as well as checking the import path's error.
pub(super) const JSON_MAX_FRAMES: usize = 127;

/// Reads bounded lines, sanitizing non-finite tokens and passing one decoded
/// operation at a time to `consume`. A malformed line or source admission
/// failure aborts before destination creation.
pub(super) fn parse_ops<R, F>(reader: R, options: &ImportOptions, mut consume: F) -> Result<()>
where
    R: BufRead,
    F: FnMut(Value) -> Result<()>,
{
    let mut reader = reader;
    let mut source_bytes = 0usize;
    let mut line_number = 0usize;
    let mut operations = 0usize;
    loop {
        line_number = line_number.checked_add(1).ok_or_else(|| {
            importer::resource_limit(IMPORT_LINE_BYTES_RESOURCE, options.line_bytes)
        })?;
        let Some(raw_line) = read_bounded_line(&mut reader, options, &mut source_bytes)? else {
            break;
        };
        let line = String::from_utf8(raw_line).map_err(|error| {
            importer::malformed(format!(
                "journal line {line_number} is not valid UTF-8: {error}"
            ))
        })?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        operations = operations.checked_add(1).ok_or_else(|| {
            importer::resource_limit(IMPORT_OPERATIONS_RESOURCE, options.operations)
        })?;
        if operations > options.operations {
            return Err(importer::resource_limit(
                IMPORT_OPERATIONS_RESOURCE,
                options.operations,
            ));
        }
        let sanitized = sanitize_non_finite_limited(trimmed, options.line_bytes)?;
        preflight_json_entries(sanitized.as_ref(), options.model_entries)?;
        let value = serde_json::from_str::<Value>(&sanitized)
            .map_err(|err| importer::malformed(format!("journal line {line_number}: {err}")))?;
        if !value.is_object() {
            return Err(importer::malformed(format!(
                "journal line {line_number} is not an object"
            )));
        }
        consume(value)?;
    }
    Ok(())
}

/// Reads one JSONL line without letting `BufRead` allocate an unbounded line.
/// The line limit excludes the newline delimiter; the source limit includes
/// every consumed byte, including delimiters and blank lines. At most one byte
/// beyond either limit is consumed to distinguish an exact boundary from an
/// oversize source.
fn read_bounded_line<R: BufRead>(
    reader: &mut R,
    options: &ImportOptions,
    source_bytes: &mut usize,
) -> Result<Option<Vec<u8>>> {
    let mut line = Vec::new();
    let mut line_len = 0usize;
    loop {
        let buffer = reader
            .fill_buf()
            .map_err(|error| Error::Storage(format!("reading journal: {error}")))?;
        if buffer.is_empty() {
            return if line.is_empty() {
                Ok(None)
            } else {
                Ok(Some(line))
            };
        }

        let source_remaining = options.source_bytes.saturating_sub(*source_bytes);
        if source_remaining == 0 {
            reader.consume(1);
            *source_bytes = options.source_bytes.checked_add(1).ok_or_else(|| {
                importer::resource_limit(IMPORT_SOURCE_BYTES_RESOURCE, options.source_bytes)
            })?;
            return Err(importer::resource_limit(
                IMPORT_SOURCE_BYTES_RESOURCE,
                options.source_bytes,
            ));
        }

        let line_remaining = options.line_bytes - line_len;
        let scan_limit = line_remaining
            .checked_add(1)
            .ok_or_else(|| {
                importer::resource_limit(IMPORT_LINE_BYTES_RESOURCE, options.line_bytes)
            })?
            .min(source_remaining)
            .min(buffer.len());
        let prefix = &buffer[..scan_limit];
        let newline = prefix.iter().position(|&byte| byte == b'\n');
        let payload_len = newline.unwrap_or(scan_limit);
        if payload_len > line_remaining {
            let extra = line_remaining.checked_add(1).ok_or_else(|| {
                importer::resource_limit(IMPORT_LINE_BYTES_RESOURCE, options.line_bytes)
            })?;
            if extra > source_remaining {
                reader.consume(source_remaining);
                *source_bytes = source_bytes.checked_add(source_remaining).ok_or_else(|| {
                    importer::resource_limit(IMPORT_SOURCE_BYTES_RESOURCE, options.source_bytes)
                })?;
                return Err(importer::resource_limit(
                    IMPORT_SOURCE_BYTES_RESOURCE,
                    options.source_bytes,
                ));
            }
            reader.consume(extra);
            *source_bytes = source_bytes.checked_add(extra).ok_or_else(|| {
                importer::resource_limit(IMPORT_SOURCE_BYTES_RESOURCE, options.source_bytes)
            })?;
            return Err(importer::resource_limit(
                IMPORT_LINE_BYTES_RESOURCE,
                options.line_bytes,
            ));
        }

        let take = newline.map_or(scan_limit, |index| index + 1);
        if payload_len != 0 {
            line.try_reserve_exact(payload_len)
                .map_err(|_| Error::Storage("allocating bounded Optuna journal line".to_owned()))?;
        }
        line.extend_from_slice(&buffer[..payload_len]);
        reader.consume(take);
        *source_bytes = source_bytes.checked_add(take).ok_or_else(|| {
            importer::resource_limit(IMPORT_SOURCE_BYTES_RESOURCE, options.source_bytes)
        })?;
        line_len = line_len.checked_add(payload_len).ok_or_else(|| {
            importer::resource_limit(IMPORT_LINE_BYTES_RESOURCE, options.line_bytes)
        })?;
        if newline.is_some() {
            return Ok(Some(line));
        }
    }
}

/// Counts JSON container entries without materializing a [`Value`]. This
/// preflight runs before the normal decode, so an otherwise compact line with
/// millions of ignored fields or array elements cannot first allocate a large
/// tree and only then be refused by [`ModelAdmission`](super::model::ModelAdmission).
pub(super) fn preflight_json_entries(text: &str, limit: usize) -> Result<()> {
    match JsonEntryScanner::new(text.as_bytes(), limit).scan() {
        Err(JsonScanError::Limit) => Err(importer::resource_limit(
            IMPORT_MODEL_ENTRIES_RESOURCE,
            limit,
        )),
        // Let serde_json produce the authoritative malformed-source error on
        // the normal decode pass. The scanner only exists for admission.
        Ok(()) | Err(JsonScanError::Malformed) => Ok(()),
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum JsonFrame {
    Array(ArrayState),
    Object(ObjectState),
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ArrayState {
    ValueOrEnd,
    ValueRequired,
    CommaOrEnd,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ObjectState {
    KeyOrEnd,
    KeyRequired,
    Colon,
    Value,
    CommaOrEnd,
}

pub(super) enum JsonScanError {
    Malformed,
    Limit,
}

/// A bounded lexical JSON walk used solely for collection admission. Syntax
/// validity remains `serde_json`'s responsibility; this walk only needs to
/// distinguish a complete value from a malformed one and count entries before
/// the allocating decode.
pub(super) struct JsonEntryScanner<'json_bytes> {
    bytes: &'json_bytes [u8],
    index: usize,
    limit: usize,
    entries: usize,
    frames: Vec<JsonFrame>,
    root_done: bool,
}

impl<'json_bytes> JsonEntryScanner<'json_bytes> {
    pub(super) fn new(bytes: &'json_bytes [u8], limit: usize) -> Self {
        Self {
            bytes,
            index: 0,
            limit,
            entries: 0,
            frames: Vec::new(),
            root_done: false,
        }
    }

    pub(super) fn scan(mut self) -> core::result::Result<(), JsonScanError> {
        loop {
            self.skip_whitespace();
            match self.frames.last().copied() {
                Some(JsonFrame::Array(ArrayState::ValueOrEnd)) => {
                    if self.take(b']') {
                        self.frames.pop();
                        self.complete_value()?;
                    } else {
                        self.start_value(true)?;
                    }
                }
                Some(JsonFrame::Array(ArrayState::ValueRequired)) => {
                    if self.peek() == Some(b']') {
                        return Err(JsonScanError::Malformed);
                    }
                    self.start_value(true)?;
                }
                Some(JsonFrame::Array(ArrayState::CommaOrEnd)) => match self.peek() {
                    Some(b',') => {
                        self.index += 1;
                        self.set_array_state(ArrayState::ValueRequired)?;
                    }
                    Some(b']') => {
                        self.index += 1;
                        self.frames.pop();
                        self.complete_value()?;
                    }
                    _ => return Err(JsonScanError::Malformed),
                },
                Some(JsonFrame::Object(ObjectState::KeyOrEnd)) => {
                    if self.take(b'}') {
                        self.frames.pop();
                        self.complete_value()?;
                    } else {
                        self.start_object_key()?;
                    }
                }
                Some(JsonFrame::Object(ObjectState::KeyRequired)) => {
                    if self.peek() != Some(b'"') {
                        return Err(JsonScanError::Malformed);
                    }
                    self.start_object_key()?;
                }
                Some(JsonFrame::Object(ObjectState::Colon)) => {
                    if !self.take(b':') {
                        return Err(JsonScanError::Malformed);
                    }
                    self.set_object_state(ObjectState::Value)?;
                }
                Some(JsonFrame::Object(ObjectState::Value)) => {
                    self.start_value(false)?;
                }
                Some(JsonFrame::Object(ObjectState::CommaOrEnd)) => match self.peek() {
                    Some(b',') => {
                        self.index += 1;
                        self.set_object_state(ObjectState::KeyRequired)?;
                    }
                    Some(b'}') => {
                        self.index += 1;
                        self.frames.pop();
                        self.complete_value()?;
                    }
                    _ => return Err(JsonScanError::Malformed),
                },
                None if !self.root_done => self.start_value(false)?,
                None => {
                    return if self.index == self.bytes.len() {
                        Ok(())
                    } else {
                        Err(JsonScanError::Malformed)
                    };
                }
            }
        }
    }

    fn start_value(&mut self, count_entry: bool) -> core::result::Result<(), JsonScanError> {
        self.skip_whitespace();
        let byte = self.peek().ok_or(JsonScanError::Malformed)?;
        if count_entry {
            self.bump_entry()?;
        }
        match byte {
            b'{' => {
                self.index += 1;
                self.push_frame(JsonFrame::Object(ObjectState::KeyOrEnd))?;
            }
            b'[' => {
                self.index += 1;
                self.push_frame(JsonFrame::Array(ArrayState::ValueOrEnd))?;
            }
            b'"' => {
                self.scan_string()?;
                self.complete_value()?;
            }
            b't' => {
                self.scan_literal(b"true")?;
                self.complete_value()?;
            }
            b'f' => {
                self.scan_literal(b"false")?;
                self.complete_value()?;
            }
            b'n' => {
                self.scan_literal(b"null")?;
                self.complete_value()?;
            }
            b'-' | b'0'..=b'9' => {
                self.scan_number();
                self.complete_value()?;
            }
            _ => return Err(JsonScanError::Malformed),
        }
        Ok(())
    }

    fn start_object_key(&mut self) -> core::result::Result<(), JsonScanError> {
        if self.peek() != Some(b'"') {
            return Err(JsonScanError::Malformed);
        }
        self.scan_string()?;
        self.bump_entry()?;
        self.set_object_state(ObjectState::Colon)
    }

    fn complete_value(&mut self) -> core::result::Result<(), JsonScanError> {
        match self.frames.last_mut() {
            None => {
                if self.root_done {
                    return Err(JsonScanError::Malformed);
                }
                self.root_done = true;
            }
            Some(JsonFrame::Array(state)) => {
                if !matches!(*state, ArrayState::ValueOrEnd | ArrayState::ValueRequired) {
                    return Err(JsonScanError::Malformed);
                }
                *state = ArrayState::CommaOrEnd;
            }
            Some(JsonFrame::Object(state)) => {
                if *state != ObjectState::Value {
                    return Err(JsonScanError::Malformed);
                }
                *state = ObjectState::CommaOrEnd;
            }
        }
        Ok(())
    }

    fn set_array_state(&mut self, state: ArrayState) -> core::result::Result<(), JsonScanError> {
        match self.frames.last_mut() {
            Some(JsonFrame::Array(current)) if *current == ArrayState::CommaOrEnd => {
                *current = state;
                Ok(())
            }
            _ => Err(JsonScanError::Malformed),
        }
    }

    fn set_object_state(&mut self, state: ObjectState) -> core::result::Result<(), JsonScanError> {
        match self.frames.last_mut() {
            Some(JsonFrame::Object(current)) => {
                *current = state;
                Ok(())
            }
            _ => Err(JsonScanError::Malformed),
        }
    }

    fn push_frame(&mut self, frame: JsonFrame) -> core::result::Result<(), JsonScanError> {
        if self.frames.len() >= JSON_MAX_FRAMES {
            return Err(JsonScanError::Malformed);
        }
        self.frames
            .try_reserve_exact(1)
            .map_err(|_| JsonScanError::Limit)?;
        self.frames.push(frame);
        Ok(())
    }

    fn bump_entry(&mut self) -> core::result::Result<(), JsonScanError> {
        let next = self.entries.checked_add(1).ok_or(JsonScanError::Limit)?;
        if next > self.limit {
            return Err(JsonScanError::Limit);
        }
        self.entries = next;
        Ok(())
    }

    fn scan_string(&mut self) -> core::result::Result<(), JsonScanError> {
        if !self.take(b'"') {
            return Err(JsonScanError::Malformed);
        }
        while let Some(byte) = self.peek() {
            self.index += 1;
            match byte {
                b'"' => return Ok(()),
                b'\\' => {
                    if self.peek().is_none() {
                        return Err(JsonScanError::Malformed);
                    }
                    self.index += 1;
                }
                0..=0x1f => return Err(JsonScanError::Malformed),
                _ => {}
            }
        }
        Err(JsonScanError::Malformed)
    }

    fn scan_literal(&mut self, literal: &[u8]) -> core::result::Result<(), JsonScanError> {
        let end = self
            .index
            .checked_add(literal.len())
            .ok_or(JsonScanError::Malformed)?;
        if self.bytes.get(self.index..end) != Some(literal) {
            return Err(JsonScanError::Malformed);
        }
        self.index = end;
        Ok(())
    }

    fn scan_number(&mut self) {
        while let Some(byte) = self.peek() {
            if byte.is_ascii_whitespace() || matches!(byte, b',' | b']' | b'}') {
                break;
            }
            self.index += 1;
        }
    }

    fn skip_whitespace(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\n' | b'\r' | b'\t')) {
            self.index += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.index).copied()
    }

    fn take(&mut self, expected: u8) -> bool {
        if self.peek() == Some(expected) {
            self.index += 1;
            true
        } else {
            false
        }
    }
}

/// Replaces the bare Python-JSON tokens `NaN` / `Infinity` / `-Infinity` with
/// quoted sentinels, **only outside JSON strings**, so `serde_json` (which
/// rejects the bare tokens) can parse the line. Lines with no such token are
/// borrowed unchanged.
pub(super) fn sanitize_non_finite(line: &str) -> Cow<'_, str> {
    if !line.contains("Infinity") && !line.contains("NaN") {
        return Cow::Borrowed(line);
    }
    let bytes = line.as_bytes();
    let mut out: Vec<u8> = Vec::with_capacity(bytes.len());
    let mut i = 0;
    let mut in_string = false;
    let mut escaped = false;
    while i < bytes.len() {
        let byte = bytes[i];
        if in_string {
            out.push(byte);
            if escaped {
                escaped = false;
            } else if byte == b'\\' {
                escaped = true;
            } else if byte == b'"' {
                in_string = false;
            }
            i += 1;
            continue;
        }
        if byte == b'"' {
            in_string = true;
            out.push(byte);
            i += 1;
            continue;
        }
        // Match longest first: `-Infinity` before `Infinity`.
        if let Some((len, sentinel)) = match_non_finite(&bytes[i..]) {
            out.extend_from_slice(sentinel.as_bytes());
            i += len;
        } else {
            out.push(byte);
            i += 1;
        }
    }
    // Every out byte is either a copied UTF-8 byte or ASCII sentinel text, so
    // the result is valid UTF-8; the fallback keeps the function total.
    Cow::Owned(String::from_utf8(out).unwrap_or_else(|_| line.to_owned()))
}

/// Sanitizes one already bounded line without first allocating an unchecked
/// replacement buffer. Non-finite replacements count toward the line budget,
/// because they expand the JSON document before decoding.
pub(super) fn sanitize_non_finite_limited(line: &str, limit: usize) -> Result<Cow<'_, str>> {
    let length = sanitized_non_finite_len(line)?;
    if length > limit {
        return Err(importer::resource_limit(IMPORT_LINE_BYTES_RESOURCE, limit));
    }
    Ok(sanitize_non_finite(line))
}

/// Computes the sanitized byte length while preserving the sanitizer's
/// string-aware token matching rules.
fn sanitized_non_finite_len(line: &str) -> Result<usize> {
    let bytes = line.as_bytes();
    let mut length = bytes.len();
    let mut i = 0usize;
    let mut in_string = false;
    let mut escaped = false;
    while i < bytes.len() {
        let byte = bytes[i];
        if in_string {
            if escaped {
                escaped = false;
            } else if byte == b'\\' {
                escaped = true;
            } else if byte == b'"' {
                in_string = false;
            }
            i += 1;
            continue;
        }
        if byte == b'"' {
            in_string = true;
            i += 1;
            continue;
        }
        if let Some((token_len, sentinel)) = match_non_finite(&bytes[i..]) {
            length = length
                .checked_sub(token_len)
                .and_then(|length| length.checked_add(sentinel.len()))
                .ok_or_else(|| importer::resource_limit(IMPORT_LINE_BYTES_RESOURCE, usize::MAX))?;
            i += token_len;
        } else {
            i += 1;
        }
    }
    Ok(length)
}

/// If `rest` begins with a bare non-finite token, the token's byte length and
/// the quoted sentinel that replaces it.
fn match_non_finite(rest: &[u8]) -> Option<(usize, &'static str)> {
    if rest.starts_with(b"-Infinity") {
        Some((9, SENTINEL_NEG_INF))
    } else if rest.starts_with(b"Infinity") {
        Some((8, SENTINEL_POS_INF))
    } else if rest.starts_with(b"NaN") {
        Some((3, SENTINEL_NAN))
    } else {
        None
    }
}
