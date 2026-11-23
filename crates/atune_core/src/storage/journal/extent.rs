//! Journal v6 immutable data extents and bounded publication heads.

use super::admission::JournalLimits;
use super::lock::FileLock;
use super::{admission, durable_dir};
use crate::error::{Error, Result};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
#[cfg(test)]
use std::cell::Cell;
use std::fmt::Display;
use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::{fs, io, process};

pub(super) const METADATA_BYTES: usize = 2048;
const MAGIC: &str = "atune.extent/6";
static NEXT_DATA: AtomicU64 = AtomicU64::new(0);

#[cfg(test)]
std::thread_local! { static FAIL_AFTER_HEADER: Cell<bool> = const { Cell::new(false) }; }
#[cfg(test)]
std::thread_local! { static FAIL_DATA_SYNC: Cell<bool> = const { Cell::new(false) }; }

#[cfg(test)]
pub(super) fn fail_next_payload_write() {
    FAIL_AFTER_HEADER.set(true);
}

#[cfg(test)]
pub(super) fn fail_next_data_sync() {
    FAIL_DATA_SYNC.set(true);
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Pointer {
    /// The safe basename of one writer's data file under `<journal>.d/`.
    pub file: String,
    /// The physical byte offset of the immutable extent in that file.
    pub offset: u64,
    /// The complete physical extent length, metadata newline plus payload.
    pub len: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Head {
    /// The committed tip pointer, or null for a header-only history.
    pub tip: Option<Pointer>,
    /// The total committed operation sequence count.
    pub ops: u64,
    /// The total logical bytes in the virtual header-and-operation stream.
    pub bytes: u64,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Extent {
    /// The literal format marker `atune.extent/6`.
    magic: String,
    /// The previous committed extent, or null at the beginning of history.
    pub previous: Option<Pointer>,
    /// The first operation sequence in this payload, inclusive.
    pub first: u64,
    /// The last operation sequence in this payload, inclusive.
    pub last: u64,
    /// The payload's starting logical byte offset in the virtual stream.
    pub start: u64,
    /// The exact encoded JSONL payload length following this metadata line.
    pub payload_len: u64,
    /// The unsigned FNV-1a 64-bit checksum of the payload bytes.
    checksum: u64,
}

#[derive(Debug)]
pub(super) struct DataWriter {
    file: File,
    name: String,
    offset: u64,
    introduced: bool,
}

pub(super) fn corrupt(detail: impl Display) -> Error {
    Error::Storage(format!("journal v6: {detail}"))
}

pub(super) fn json_line<T: Serialize>(value: &T) -> Result<Vec<u8>> {
    let len = admission::encoded_json_len(value, METADATA_BYTES - 1, "journal metadata bytes")?;
    let mut bytes =
        admission::encode_json(value, len, "journal metadata bytes", METADATA_BYTES - 1)?;
    bytes.push(b'\n');
    Ok(bytes)
}

pub(super) fn read_metadata<T: DeserializeOwned, R: BufRead>(reader: &mut R) -> Result<(T, u64)> {
    let (bytes, complete) =
        admission::read_line_limited(reader, METADATA_BYTES, "journal metadata bytes")?;
    if !complete || bytes.is_empty() {
        return Err(corrupt("missing or short committed metadata"));
    }
    let value = serde_json::from_slice(&bytes).map_err(corrupt)?;
    Ok((value, bytes.len() as u64))
}

/// FNV-1a 64's offset basis: the hash of no bytes.
pub(super) const FNV_BASIS: u64 = 0xcbf2_9ce4_8422_2325;

/// Continues an FNV-1a 64 hash over `bytes`, so hashing a stream in pieces
/// gives the hash of the whole.
pub(super) fn fnv1a(hash: u64, bytes: &[u8]) -> u64 {
    bytes.iter().fold(hash, |hash, byte| {
        (hash ^ u64::from(*byte)).wrapping_mul(0x0100_0000_01b3)
    })
}

// FNV-1a detects torn writes and accidental corruption; it is not authentication.
fn checksum(bytes: &[u8]) -> u64 {
    fnv1a(FNV_BASIS, bytes)
}

fn validate_pointer(pointer: &Pointer) -> Result<()> {
    if pointer.file.len() > 128
        || !pointer.file.starts_with("data-")
        || !pointer
            .file
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-')
        || pointer.len == 0
        || pointer.offset.checked_add(pointer.len).is_none()
    {
        return Err(corrupt("invalid extent pointer"));
    }
    Ok(())
}

pub(super) fn read(
    path: &Path,
    pointer: &Pointer,
    limits: JournalLimits,
) -> Result<(Extent, Vec<u8>)> {
    validate_pointer(pointer)?;
    limits.check_u64_journal_bytes(pointer.len.saturating_sub(METADATA_BYTES as u64))?;
    let mut file = File::open(super::sibling(path, ".d").join(&pointer.file)).map_err(corrupt)?;
    if file.metadata().map_err(corrupt)?.len() < pointer.offset + pointer.len {
        return Err(corrupt("short committed extent"));
    }
    file.seek(SeekFrom::Start(pointer.offset))
        .map_err(corrupt)?;
    let mut reader = BufReader::new(file.take(pointer.len));
    let extent = read_committed_extent_header(&mut reader, pointer)?;
    let payload = read_extent_payload(&mut reader, &extent, limits)?;
    Ok((extent, payload))
}

fn read_committed_extent_header<R: BufRead>(reader: &mut R, pointer: &Pointer) -> Result<Extent> {
    let (extent, header_len): (Extent, _) = read_metadata(reader)?;
    if extent.magic != MAGIC
        || extent.first == 0
        || extent.last < extent.first
        || extent.payload_len.checked_add(header_len) != Some(pointer.len)
    {
        return Err(corrupt("invalid committed extent framing"));
    }
    Ok(extent)
}

fn read_extent_payload<R: Read>(
    reader: &mut R,
    extent: &Extent,
    limits: JournalLimits,
) -> Result<Vec<u8>> {
    limits.check_u64_journal_bytes(extent.payload_len)?;
    let capacity = usize::try_from(extent.payload_len).map_err(corrupt)?;
    let mut payload = Vec::with_capacity(capacity);
    reader.read_to_end(&mut payload).map_err(corrupt)?;
    if payload.len() != capacity || checksum(&payload) != extent.checksum {
        return Err(corrupt("short or corrupt committed extent payload"));
    }
    Ok(payload)
}

impl DataWriter {
    pub fn has_expected_length(&self) -> Result<bool> {
        Ok(self.file.metadata().map_err(corrupt)?.len() == self.offset)
    }

    pub fn try_new(path: &Path, lock: &FileLock) -> Result<Self> {
        let directory = super::sibling(path, ".d");
        fs::create_dir_all(&directory).map_err(corrupt)?;
        // The generation-bearing ticket plus a process-local counter names an
        // exclusive writer file. A collision never opens an existing file.
        let generation = checksum(lock.append_ticket_path().as_os_str().as_encoded_bytes());
        loop {
            let nonce = NEXT_DATA.fetch_add(1, Ordering::Relaxed);
            let name = format!("data-{generation:016x}-{:08x}-{nonce:016x}", process::id());
            match OpenOptions::new()
                .append(true)
                .create_new(true)
                .open(directory.join(&name))
            {
                Ok(file) => {
                    return Ok(Self {
                        file,
                        name,
                        offset: 0,
                        introduced: false,
                    });
                }
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {}
                Err(error) => return Err(corrupt(error)),
            }
        }
    }

    pub fn append(
        &mut self,
        path: &Path,
        previous: Option<Pointer>,
        first: u64,
        last: u64,
        start: u64,
        payload: &[u8],
    ) -> Result<Pointer> {
        let extent = Extent {
            magic: MAGIC.into(),
            previous,
            first,
            last,
            start,
            payload_len: payload.len() as u64,
            checksum: checksum(payload),
        };
        let header = json_line(&extent)?;
        let len = (header.len() as u64)
            .checked_add(payload.len() as u64)
            .ok_or_else(|| corrupt("extent length overflow"))?;
        let pointer = Pointer {
            file: self.name.clone(),
            offset: self.offset,
            len,
        };
        let next = self
            .offset
            .checked_add(len)
            .ok_or_else(|| corrupt("data offset overflow"))?;
        // O_APPEND only: no truncate, seek, repair, or equal-size overwrite.
        self.file.write_all(&header).map_err(corrupt)?;
        #[cfg(test)]
        if FAIL_AFTER_HEADER.replace(false) {
            return Err(corrupt("injected failure after extent header write"));
        }
        self.write_payload(payload)?;
        self.sync_introduced_data_file(path)?;
        self.offset = next;
        Ok(pointer)
    }

    fn write_payload(&mut self, payload: &[u8]) -> Result<()> {
        self.file.write_all(payload).map_err(corrupt)?;
        #[cfg(test)]
        if FAIL_DATA_SYNC.replace(false) {
            return Err(corrupt("injected failure syncing complete extent"));
        }
        self.file.sync_all().map_err(corrupt)
    }

    fn sync_introduced_data_file(&mut self, path: &Path) -> Result<()> {
        if !self.introduced {
            durable_dir::sync_containing_dir(&super::sibling(path, ".d").join(&self.name))
                .map_err(corrupt)?;
            durable_dir::sync_containing_dir(&super::sibling(path, ".d")).map_err(corrupt)?;
            self.introduced = true;
        }
        Ok(())
    }
}
