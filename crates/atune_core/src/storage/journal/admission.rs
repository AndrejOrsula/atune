//! Finite admission policy for Journal input and durable images.
//!
//! These limits bound the bytes and decoded collection cardinalities a Journal
//! handle will admit.  They are intentionally finite: `usize::MAX` is not an
//! "unlimited" escape hatch, because every reader must be able to form a
//! bounded `limit + 1` request without unchecked arithmetic.

use crate::error::{Error, Result};
use serde::Deserializer;
use serde::de::{DeserializeSeed, MapAccess, SeqAccess, Visitor};
use std::fmt;
use std::io::{self, BufRead, Read, Write};

/// The default maximum encoded bytes in one JSONL header or operation line.
pub(super) const DEFAULT_MAX_RECORD_BYTES: usize = 64 * 1024 * 1024;

/// The default maximum encoded bytes in the virtual header-and-operation stream.
pub(super) const DEFAULT_MAX_JOURNAL_BYTES: usize = 128 * 1024 * 1024;

/// The default maximum encoded bytes in one snapshot side file.
pub(super) const DEFAULT_MAX_SNAPSHOT_BYTES: usize = 128 * 1024 * 1024;

/// The default maximum number of decoded Journal operation records.
pub(super) const DEFAULT_MAX_RECORDS: usize = 1_048_576;

/// The default maximum number of decoded JSON array/map entries in one line or
/// state document (snapshot side file, compaction base). A state holds about
/// 69 entries per trial, so this admits about 122,000 trials.
pub(super) const DEFAULT_MAX_RECORD_ENTRIES: usize = 8_388_608;

/// Error resource names used by Journal admission failures.
pub(super) const RECORD_BYTES_RESOURCE: &str = "journal record bytes";
pub(super) const JOURNAL_BYTES_RESOURCE: &str = "journal bytes";
pub(super) const SNAPSHOT_BYTES_RESOURCE: &str = "journal snapshot bytes";
pub(super) const RECORDS_RESOURCE: &str = "journal records";
pub(super) const RECORD_ENTRIES_RESOURCE: &str = "journal record entries";

/// The finite limits carried by one Journal handle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct JournalLimits {
    /// Maximum bytes in one header or operation line, including its newline.
    pub(super) record_bytes: usize,
    /// Maximum bytes in the virtual header-and-operation stream.
    pub(super) journal_bytes: usize,
    /// Maximum bytes in the complete snapshot side file.
    pub(super) snapshot_bytes: usize,
    /// Maximum decoded operation records / snapshot collection entries.
    pub(super) records: usize,
    /// Maximum decoded JSON array/map entries in one header or operation line.
    pub(super) record_entries: usize,
}

impl Default for JournalLimits {
    fn default() -> Self {
        Self {
            record_bytes: DEFAULT_MAX_RECORD_BYTES,
            journal_bytes: DEFAULT_MAX_JOURNAL_BYTES,
            snapshot_bytes: DEFAULT_MAX_SNAPSHOT_BYTES,
            records: DEFAULT_MAX_RECORDS,
            record_entries: DEFAULT_MAX_RECORD_ENTRIES,
        }
    }
}

impl JournalLimits {
    /// Validates that every bound is positive and can be incremented for a
    /// bounded reader's oversize probe.
    pub(super) fn validate(self) -> Result<()> {
        validate_bound(RECORD_BYTES_RESOURCE, self.record_bytes)?;
        validate_bound(JOURNAL_BYTES_RESOURCE, self.journal_bytes)?;
        validate_bound(SNAPSHOT_BYTES_RESOURCE, self.snapshot_bytes)?;
        validate_bound(RECORDS_RESOURCE, self.records)?;
        validate_bound(RECORD_ENTRIES_RESOURCE, self.record_entries)?;
        Ok(())
    }

    /// Refuses a size above `limit` without performing any allocation.
    pub(super) fn check_record_bytes(self, size: usize) -> Result<()> {
        check_size(RECORD_BYTES_RESOURCE, size, self.record_bytes)
    }

    /// Refuses a snapshot image above its configured byte limit.
    pub(super) fn check_snapshot_bytes(self, size: usize) -> Result<()> {
        check_size(SNAPSHOT_BYTES_RESOURCE, size, self.snapshot_bytes)
    }

    /// Refuses a decoded byte/count value represented as `u64` when it is
    /// above the finite `usize` policy on the current target.
    pub(super) fn check_u64_records(self, count: u64) -> Result<()> {
        check_u64(RECORDS_RESOURCE, count, self.records)
    }

    /// Refuses a virtual record-stream length represented as `u64`.
    pub(super) fn check_u64_journal_bytes(self, size: u64) -> Result<()> {
        check_u64(JOURNAL_BYTES_RESOURCE, size, self.journal_bytes)
    }

    /// Refuses a state document's identifier counter above the per-document
    /// entry policy: counters grow with the state, not with the
    /// operation lines a compaction restarts.
    pub(super) fn check_u64_state_entries(self, count: u64) -> Result<()> {
        check_u64(RECORD_ENTRIES_RESOURCE, count, self.record_entries)
    }

    /// Refuses a decoded state document whose collections hold more entries
    /// than the per-document policy.
    pub(super) fn check_state_entries(self, count: usize) -> Result<()> {
        check_size(RECORD_ENTRIES_RESOURCE, count, self.record_entries)
    }

    /// Refuses decoded JSON collection growth above the per-line policy.
    pub(super) fn check_record_entries(self, bytes: &[u8]) -> Result<()> {
        check_json_collection_budget(bytes, self.record_entries, RECORD_ENTRIES_RESOURCE)
    }
}

/// Reads one JSONL line without ever retaining more than its configured byte
/// limit.  The returned boolean says whether a newline terminated the line;
/// callers keep the existing torn-final-record behavior for `false`.
pub(super) fn read_line_limited<R: BufRead>(
    reader: &mut R,
    limit: usize,
    resource: &str,
) -> Result<(Vec<u8>, bool)> {
    validate_bound(resource, limit)?;
    let mut bytes = Vec::new();
    loop {
        let available = reader
            .fill_buf()
            .map_err(|error| Error::Storage(format!("journal: reading a line: {error}")))?;
        if available.is_empty() {
            return Ok((bytes, false));
        }
        let newline = available.iter().position(|byte| *byte == b'\n');
        let take = newline.map_or(available.len(), |position| position + 1);
        let next = bytes
            .len()
            .checked_add(take)
            .ok_or_else(|| limit_error(resource, limit))?;
        if next > limit {
            return Err(limit_error(resource, limit));
        }
        bytes
            .try_reserve_exact(take)
            .map_err(|_| limit_error(resource, limit))?;
        bytes.extend_from_slice(&available[..take]);
        reader.consume(take);
        if newline.is_some() {
            return Ok((bytes, true));
        }
    }
}

/// Reads at most `limit + 1` bytes from a source and reports an oversize input
/// as a typed admission error.  Unlike `Read::read_to_end`, this never grows a
/// destination in response to an attacker-controlled length or EOF.
pub(super) fn read_bytes_limited<R: Read>(
    reader: &mut R,
    limit: usize,
    resource: &str,
) -> Result<Vec<u8>> {
    let probe = probe_limit(resource, limit)?;
    let mut bytes = Vec::new();
    let mut chunk = [0_u8; 8 * 1024];
    while bytes.len() < probe {
        let remaining = probe - bytes.len();
        let amount = remaining.min(chunk.len());
        let read = reader
            .read(&mut chunk[..amount])
            .map_err(|error| Error::Storage(format!("journal: reading input: {error}")))?;
        if read == 0 {
            break;
        }
        bytes
            .try_reserve_exact(read)
            .map_err(|_| limit_error(resource, limit))?;
        bytes.extend_from_slice(&chunk[..read]);
    }
    if bytes.len() > limit {
        return Err(limit_error(resource, limit));
    }
    Ok(bytes)
}

/// Counts JSON array elements and object entries before a typed snapshot is
/// decoded into its nested `Vec`/map representation.  This second pass keeps a
/// forged but compact collection from turning into an unbounded allocation
/// merely because its encoded bytes fit the snapshot cap.
pub(super) fn check_json_collection_budget(
    bytes: &[u8],
    limit: usize,
    resource: &str,
) -> Result<()> {
    validate_bound(resource, limit)?;
    let mut counter = CollectionCounter {
        count: 0,
        limit,
        exceeded: false,
    };
    let mut deserializer = serde_json::Deserializer::from_slice(bytes);
    let result = deserializer.deserialize_any(CollectionVisitor {
        counter: &mut counter,
    });
    if counter.exceeded {
        return Err(limit_error(resource, limit));
    }
    result.map_err(|error| Error::Storage(format!("journal: bad JSON input: {error}")))?;
    deserializer
        .end()
        .map_err(|error| Error::Storage(format!("journal: trailing JSON input: {error}")))
}

/// A serializer pass that counts bytes without allocating the encoded value.
pub(super) fn encoded_json_len<T: serde::Serialize>(
    value: &T,
    limit: usize,
    resource: &str,
) -> Result<usize> {
    validate_bound(resource, limit)?;
    let mut writer = CountingWriter {
        count: 0,
        limit,
        exceeded: false,
    };
    serde_json::to_writer(&mut writer, value)
        .map_err(|error| Error::Storage(format!("journal: cannot serialize input: {error}")))?;
    if writer.exceeded {
        return Err(limit_error(resource, limit));
    }
    Ok(writer.count)
}

/// Writes a JSON value into a pre-sized vector after a bounded counting pass.
pub(super) fn encode_json<T: serde::Serialize>(
    value: &T,
    encoded_len: usize,
    resource: &str,
    limit: usize,
) -> Result<Vec<u8>> {
    check_size(resource, encoded_len, limit)?;
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(encoded_len)
        .map_err(|_| limit_error(resource, limit))?;
    serde_json::to_writer(&mut bytes, value)
        .map_err(|error| Error::Storage(format!("journal: cannot serialize input: {error}")))?;
    if bytes.len() != encoded_len {
        return Err(Error::Storage(
            "journal: serialized input changed between admission passes".to_owned(),
        ));
    }
    Ok(bytes)
}

/// A no-allocation writer used for serialization admission.
struct CountingWriter {
    count: usize,
    limit: usize,
    exceeded: bool,
}

impl Write for CountingWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.count = self.count.saturating_add(buf.len());
        if self.count > self.limit {
            self.exceeded = true;
        }
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// Mutable state shared by the preflight JSON visitor.
struct CollectionCounter {
    count: usize,
    limit: usize,
    exceeded: bool,
}

impl CollectionCounter {
    fn bump<E: serde::de::Error>(&mut self) -> core::result::Result<(), E> {
        let Some(next) = self.count.checked_add(1) else {
            self.exceeded = true;
            return Err(E::custom("journal collection count overflowed"));
        };
        if next > self.limit {
            self.exceeded = true;
            return Err(E::custom("journal collection count exceeded"));
        }
        self.count = next;
        Ok(())
    }
}

struct CollectionSeed<'counter> {
    counter: &'counter mut CollectionCounter,
}

impl<'de> DeserializeSeed<'de> for CollectionSeed<'_> {
    type Value = ();

    fn deserialize<D: Deserializer<'de>>(
        self,
        deserializer: D,
    ) -> core::result::Result<Self::Value, D::Error> {
        deserializer.deserialize_any(CollectionVisitor {
            counter: self.counter,
        })
    }
}

struct CollectionVisitor<'counter> {
    counter: &'counter mut CollectionCounter,
}

impl<'de> Visitor<'de> for CollectionVisitor<'_> {
    type Value = ();

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("any JSON value")
    }

    fn visit_bool<E: serde::de::Error>(self, _value: bool) -> core::result::Result<(), E> {
        Ok(())
    }

    fn visit_i64<E: serde::de::Error>(self, _value: i64) -> core::result::Result<(), E> {
        Ok(())
    }

    fn visit_u64<E: serde::de::Error>(self, _value: u64) -> core::result::Result<(), E> {
        Ok(())
    }

    fn visit_f64<E: serde::de::Error>(self, _value: f64) -> core::result::Result<(), E> {
        Ok(())
    }

    fn visit_str<E: serde::de::Error>(self, _value: &str) -> core::result::Result<(), E> {
        Ok(())
    }

    fn visit_borrowed_str<E: serde::de::Error>(
        self,
        _value: &'de str,
    ) -> core::result::Result<(), E> {
        Ok(())
    }

    fn visit_string<E: serde::de::Error>(self, _value: String) -> core::result::Result<(), E> {
        Ok(())
    }

    fn visit_none<E: serde::de::Error>(self) -> core::result::Result<(), E> {
        Ok(())
    }

    fn visit_unit<E: serde::de::Error>(self) -> core::result::Result<(), E> {
        Ok(())
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> core::result::Result<(), A::Error> {
        while seq
            .next_element_seed(CollectionSeed {
                counter: self.counter,
            })?
            .is_some()
        {
            self.counter.bump()?;
        }
        Ok(())
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> core::result::Result<(), A::Error> {
        while map
            .next_key_seed(CollectionSeed {
                counter: self.counter,
            })?
            .is_some()
        {
            self.counter.bump()?;
            map.next_value_seed(CollectionSeed {
                counter: self.counter,
            })?;
        }
        Ok(())
    }
}

/// Creates the common typed resource-limit error.
pub(super) fn limit_error(resource: &str, limit: usize) -> Error {
    Error::ResourceLimit {
        resource: resource.to_owned(),
        limit,
    }
}

fn validate_bound(resource: &str, limit: usize) -> Result<()> {
    if limit == 0 || limit == usize::MAX {
        return Err(limit_error(resource, limit));
    }
    // `validate_bound` rejects `usize::MAX`, so the probe increment below is
    // representable on every supported target. Keep this assertion expressed
    // as checked arithmetic in case the policy changes later.
    let _ = limit
        .checked_add(1)
        .ok_or_else(|| limit_error(resource, limit))?;
    Ok(())
}

fn probe_limit(resource: &str, limit: usize) -> Result<usize> {
    validate_bound(resource, limit)?;
    limit
        .checked_add(1)
        .ok_or_else(|| limit_error(resource, limit))
}

fn check_size(resource: &str, size: usize, limit: usize) -> Result<()> {
    validate_bound(resource, limit)?;
    if size > limit {
        return Err(limit_error(resource, limit));
    }
    Ok(())
}

fn check_u64(resource: &str, size: u64, limit: usize) -> Result<()> {
    validate_bound(resource, limit)?;
    if u64::try_from(limit).is_ok_and(|limit| size > limit) {
        return Err(limit_error(resource, limit));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{
        DEFAULT_MAX_JOURNAL_BYTES, DEFAULT_MAX_RECORD_BYTES, DEFAULT_MAX_RECORD_ENTRIES,
        DEFAULT_MAX_RECORDS, DEFAULT_MAX_SNAPSHOT_BYTES, JOURNAL_BYTES_RESOURCE, JournalLimits,
        RECORD_BYTES_RESOURCE, RECORD_ENTRIES_RESOURCE, RECORDS_RESOURCE, SNAPSHOT_BYTES_RESOURCE,
    };
    use crate::error::Error;

    #[test]
    fn defaults_are_finite_and_match_d74() {
        let limits = JournalLimits::default();
        assert_eq!(limits.record_bytes, 64 * 1024 * 1024);
        assert_eq!(limits.journal_bytes, 128 * 1024 * 1024);
        assert_eq!(limits.snapshot_bytes, 128 * 1024 * 1024);
        assert_eq!(limits.records, 1_048_576);
        assert_eq!(limits.record_entries, 8_388_608);
        assert_eq!(DEFAULT_MAX_RECORD_BYTES, limits.record_bytes);
        assert_eq!(DEFAULT_MAX_JOURNAL_BYTES, limits.journal_bytes);
        assert_eq!(DEFAULT_MAX_SNAPSHOT_BYTES, limits.snapshot_bytes);
        assert_eq!(DEFAULT_MAX_RECORDS, limits.records);
        assert_eq!(DEFAULT_MAX_RECORD_ENTRIES, limits.record_entries);
        limits.validate().expect("default limits are valid");
    }

    #[test]
    fn zero_and_max_are_not_unlimited_sentinels() {
        for (resource, limits) in [
            (
                RECORD_BYTES_RESOURCE,
                JournalLimits {
                    record_bytes: 0,
                    ..JournalLimits::default()
                },
            ),
            (
                JOURNAL_BYTES_RESOURCE,
                JournalLimits {
                    journal_bytes: usize::MAX,
                    ..JournalLimits::default()
                },
            ),
            (
                SNAPSHOT_BYTES_RESOURCE,
                JournalLimits {
                    snapshot_bytes: 0,
                    ..JournalLimits::default()
                },
            ),
            (
                RECORDS_RESOURCE,
                JournalLimits {
                    records: usize::MAX,
                    ..JournalLimits::default()
                },
            ),
            (
                RECORD_ENTRIES_RESOURCE,
                JournalLimits {
                    record_entries: 0,
                    ..JournalLimits::default()
                },
            ),
        ] {
            let error = limits.validate().unwrap_err();
            assert!(matches!(error, Error::ResourceLimit { resource: got, .. } if got == resource));
        }
    }

    #[test]
    fn checked_probes_and_sizes_are_typed() {
        let limits = JournalLimits {
            record_bytes: 3,
            journal_bytes: 5,
            snapshot_bytes: 7,
            records: 2,
            record_entries: 2,
        };
        assert_eq!(super::probe_limit(RECORD_BYTES_RESOURCE, 3).unwrap(), 4);
        assert_eq!(super::probe_limit(SNAPSHOT_BYTES_RESOURCE, 7).unwrap(), 8);
        assert_eq!(super::probe_limit(RECORDS_RESOURCE, 2).unwrap(), 3);
        assert_eq!(super::probe_limit(RECORD_ENTRIES_RESOURCE, 2).unwrap(), 3);
        limits
            .check_record_bytes(3)
            .expect("record bytes are within limit");
        limits
            .check_u64_journal_bytes(5)
            .expect("journal bytes are within limit");
        limits
            .check_snapshot_bytes(7)
            .expect("snapshot bytes are within limit");
        limits
            .check_u64_records(2)
            .expect("record count is within limit");
        limits
            .check_state_entries(2)
            .expect("state entries are within limit");
        limits
            .check_record_entries(b"[0,1]")
            .expect("record entries are within limit");
        for error in [
            limits.check_record_bytes(4).unwrap_err(),
            limits.check_u64_journal_bytes(6).unwrap_err(),
            limits.check_snapshot_bytes(8).unwrap_err(),
            limits.check_u64_records(3).unwrap_err(),
            limits.check_state_entries(3).unwrap_err(),
            limits.check_record_entries(b"[0,1,2]").unwrap_err(),
        ] {
            assert!(matches!(error, Error::ResourceLimit { .. }));
        }
    }
}
