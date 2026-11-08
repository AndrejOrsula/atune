//! Test-only v6 fault injection and virtual-stream inspection.
#![allow(
    dead_code,
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "shared test support uses assertions and is included by different test targets"
)]
use serde_json::{Value, json};
use std::path::{Path, PathBuf};

pub fn data_dir(path: &Path) -> PathBuf {
    let mut name = path.as_os_str().to_os_string();
    name.push(".d");
    PathBuf::from(name)
}

pub fn head(path: &Path) -> Value {
    serde_json::from_str(
        std::fs::read_to_string(path)
            .unwrap()
            .lines()
            .nth(1)
            .unwrap(),
    )
    .unwrap()
}

pub fn logical_len(path: &Path) -> u64 {
    head(path)["bytes"].as_u64().unwrap()
}

pub fn tip_path(path: &Path) -> PathBuf {
    data_dir(path).join(head(path)["tip"]["file"].as_str().unwrap())
}

pub fn virtual_bytes(path: &Path) -> Vec<u8> {
    let canonical = std::fs::read(path).unwrap();
    let header_end = canonical.iter().position(|byte| *byte == b'\n').unwrap() + 1;
    let header: Value = serde_json::from_slice(&canonical[..header_end]).unwrap();
    // v6 to v8 store extents behind a bounded head; v1-v5 are the stream.
    if header["format"].as_u64() < Some(6) {
        return canonical;
    }
    let head: Value = serde_json::from_slice(&canonical[header_end..]).unwrap();
    let mut pointer = head["tip"].clone();
    let mut payloads = Vec::new();
    while !pointer.is_null() {
        let data = std::fs::read(data_dir(path).join(pointer["file"].as_str().unwrap())).unwrap();
        let offset = usize::try_from(pointer["offset"].as_u64().unwrap()).unwrap();
        let len = usize::try_from(pointer["len"].as_u64().unwrap()).unwrap();
        let extent = &data[offset..offset + len];
        let end = extent.iter().position(|byte| *byte == b'\n').unwrap() + 1;
        let metadata: Value = serde_json::from_slice(&extent[..end]).unwrap();
        payloads.push(extent[end..].to_vec());
        pointer = metadata["previous"].clone();
    }
    let mut stream = canonical[..header_end].to_vec();
    for payload in payloads.into_iter().rev() {
        stream.extend(payload);
    }
    stream
}

/// Rewrites an extent-backed journal as the in-file v5 stream, so a test can
/// cut it at arbitrary offsets. A v8 header (a pruned trial kept its
/// values) is rewritten too; the operation lines are identical across formats.
pub fn legacy_bytes(path: &Path) -> Vec<u8> {
    let stream = virtual_bytes(path);
    let header_end = stream.iter().position(|byte| *byte == b'\n').unwrap() + 1;
    let mut header = String::from_utf8(stream[..header_end].to_vec()).unwrap();
    for format in ["\"format\":8", "\"format\":7", "\"format\":6"] {
        header = header.replacen(format, "\"format\":5", 1);
    }
    let mut legacy = header.into_bytes();
    legacy.extend_from_slice(&stream[header_end..]);
    legacy
}

pub fn write_legacy(path: &Path) {
    let bytes = legacy_bytes(path);
    std::fs::write(path, bytes).unwrap();
}

pub fn checksum(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
        (hash ^ u64::from(*byte)).wrapping_mul(0x0100_0000_01b3)
    })
}

/// Publish a deterministic one-extent test fixture, with valid framing and
/// checksums. Semantic mutations still reach the real replay validation.
pub fn write_v6(path: &Path, stream: &[u8]) {
    let header_end = stream.iter().position(|byte| *byte == b'\n').unwrap() + 1;
    let header = &stream[..header_end];
    let payload = &stream[header_end..];
    let ops = payload
        .split(|byte| *byte == b'\n')
        .filter(|line| !line.is_empty())
        .count();
    let tip = if ops > 0 {
        let metadata = json!({"magic":"atune.extent/6", "previous":null, "first":1, "last":ops,
            "start":header_end, "payload_len":payload.len(), "checksum":checksum(payload)});
        let mut data = serde_json::to_vec(&metadata).unwrap();
        data.push(b'\n');
        data.extend(payload);
        std::fs::create_dir_all(data_dir(path)).unwrap();
        std::fs::write(data_dir(path).join("data-fixture"), &data).unwrap();
        json!({"file":"data-fixture", "offset":0, "len":data.len()})
    } else {
        Value::Null
    };
    let head = json!({"tip":tip, "ops":ops, "bytes":stream.len()});
    let mut canonical = header.to_vec();
    canonical.extend(serde_json::to_vec(&head).unwrap());
    canonical.push(b'\n');
    std::fs::write(path, canonical).unwrap();
}

/// Copy committed v6 data as well as the head for a disposable fault case.
pub fn copy_data(source: &Path, destination: &Path) {
    let directory = data_dir(source);
    if !directory.exists() {
        return;
    }
    std::fs::create_dir_all(data_dir(destination)).unwrap();
    for entry in std::fs::read_dir(directory).unwrap() {
        let entry = entry.unwrap();
        std::fs::copy(entry.path(), data_dir(destination).join(entry.file_name())).unwrap();
    }
}

/// Fault injection that extends the published chain without altering already
/// applied extents. A reader reaches malformed records through the real head.
pub fn append_committed_payload(path: &Path, payload: &[u8]) {
    append_committed_records(path, payload, 1);
}

/// [`append_committed_payload`] for an extent of `records` records.
pub fn append_committed_records(path: &Path, payload: &[u8], records: u64) {
    let previous = head(path);
    let first = previous["ops"].as_u64().unwrap() + 1;
    let last = first + records - 1;
    let start = previous["bytes"].as_u64().unwrap();
    let metadata = json!({"magic":"atune.extent/6", "previous":previous["tip"],
        "first":first, "last":last, "start":start, "payload_len":payload.len(), "checksum":checksum(payload)});
    let mut extent = serde_json::to_vec(&metadata).unwrap();
    extent.push(b'\n');
    extent.extend(payload);
    std::fs::write(data_dir(path).join("data-fixture-next"), &extent).unwrap();
    let new_head = json!({"tip":{"file":"data-fixture-next", "offset":0, "len":extent.len()},
        "ops":last, "bytes":start + payload.len() as u64});
    let mut canonical = std::fs::read(path).unwrap();
    let end = canonical.iter().position(|byte| *byte == b'\n').unwrap() + 1;
    canonical.truncate(end);
    canonical.extend(serde_json::to_vec(&new_head).unwrap());
    canonical.push(b'\n');
    std::fs::write(path, canonical).unwrap();
}
