//! Journal opening, virtual record replay, and generation-bound head publishing.

use super::admission::{self, JournalLimits};
use super::durable_dir;
use super::extent::{self, DataWriter, Extent, Head, Pointer};
use super::lock::FileLock;
use super::record::{
    self, Compaction, DEFAULT_FORMAT_VERSION, FIRST_EXTENT_FORMAT, FORMAT_VERSION, Header, Line,
    Op, OpRecord,
};
use super::state::JournalState;
use crate::error::{Error, Result};
use crate::id::WorkerId;
use crate::telemetry;
use crate::telemetry::{Metric, OperationId, Outcome};
#[cfg(test)]
use std::cell::Cell;
#[cfg(test)]
use std::cell::RefCell;
use std::ffi::OsString;
use std::fs::{File, OpenOptions};
use std::io::{BufReader, Cursor, ErrorKind, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::{fs, io};

type CatchUpChain = Vec<(Extent, Vec<u8>)>;

/// Widens a byte count. Infallible on every target `atune` builds for; the
/// saturating fallback exists so that no arithmetic on this path can panic.
fn as_u64(count: usize) -> u64 {
    u64::try_from(count).unwrap_or(u64::MAX)
}

fn open_writable_journal(path: &Path) -> Result<(File, u64)> {
    let file = OpenOptions::new()
        .read(true)
        .append(true)
        .create(true)
        .open(path)
        .map_err(|err| path_io_error(path, &err))?;
    let len = file
        .metadata()
        .map_err(|err| path_io_error(path, &err))?
        .len();
    Ok((file, len))
}

fn validate_chain_extent(extent: &Extent, ops: u64, bytes: u64, header: u64) -> Result<()> {
    if extent.last != ops
        || extent.start.checked_add(extent.payload_len) != Some(bytes)
        || extent.start < header
        || extent.payload_len == 0
    {
        return Err(extent::corrupt("extent chain totals disagree"));
    }
    Ok(())
}

fn append_extent_record(
    records: &mut Vec<(u64, OpRecord)>,
    bytes: &[u8],
    offset: u64,
    next: u64,
    seq: &mut u64,
    limits: JournalLimits,
) -> Result<()> {
    if bytes.iter().all(u8::is_ascii_whitespace) {
        return Ok(());
    }
    let Line::Op(record) = record::decode_limited(bytes, offset, limits)? else {
        return Err(extent::corrupt("header in committed extent"));
    };
    if record.seq != *seq {
        return Err(extent::corrupt("record sequence gap or repeat"));
    }
    records.push((next, record));
    *seq = seq
        .checked_add(1)
        .ok_or_else(|| extent::corrupt("record sequence overflow"))?;
    Ok(())
}

fn hash_extent_position(
    extent: &Extent,
    payload: &[u8],
    offset: u64,
    ops: u64,
    hash: &mut u64,
    found: &mut Option<u64>,
) {
    if extent.start >= offset {
        return;
    }
    if extent.start + extent.payload_len < offset {
        *hash = extent::fnv1a(*hash, payload);
        return;
    }
    let mut position = extent.start;
    let mut sequence = extent.first - 1;
    for line in payload.split_inclusive(|byte| *byte == b'\n') {
        position += as_u64(line.len());
        *hash = extent::fnv1a(*hash, line);
        if !line.iter().all(u8::is_ascii_whitespace) {
            sequence += 1;
        }
        if position == offset && sequence == ops {
            *found = Some(*hash);
        }
    }
}

/// The bytes of an extent's payload past the virtual-stream position `from`;
/// all of them when the extent starts there or later.
fn payload_after<'payload>(
    extent: &Extent,
    payload: &'payload [u8],
    from: u64,
) -> Result<&'payload [u8]> {
    usize::try_from(from.saturating_sub(extent.start))
        .ok()
        .and_then(|skip| payload.get(skip..))
        .ok_or_else(|| extent::corrupt("hashed position past its extent"))
}

fn extend_catch_up_hash(
    extent: &Extent,
    payload: &[u8],
    start: u64,
    hash: &mut Option<u64>,
) -> Result<()> {
    if extent.start + extent.payload_len > start
        && let Some(hash) = hash
    {
        *hash = extent::fnv1a(*hash, payload_after(extent, payload, start)?);
    }
    Ok(())
}

#[cfg(test)]
std::thread_local! {
    /// Runs once between a catch-up's refresh and its walk, so a test can
    /// compact the journal in exactly that window.
    static AFTER_REFRESH: RefCell<Option<Box<dyn FnOnce()>>> =
        const { RefCell::new(None) };
}

/// Runs `hook` after the refresh of this thread's next catch-up.
#[cfg(test)]
pub(super) fn after_next_refresh(hook: impl FnOnce() + 'static) {
    AFTER_REFRESH.set(Some(Box::new(hook)));
}

#[cfg(test)]
std::thread_local! {
    /// Runs after snapshot validation fails, so a test can compact before the
    /// retry refresh observes the new generation.
    static AFTER_RESUME_ERROR: RefCell<Option<Box<dyn FnOnce()>>> =
        const { RefCell::new(None) };
}

/// Runs `hook` after the next failed extent snapshot validation.
#[cfg(test)]
pub(super) fn after_next_resume_error(hook: impl FnOnce() + 'static) {
    AFTER_RESUME_ERROR.set(Some(Box::new(hook)));
}

#[cfg(test)]
std::thread_local! {
    /// Runs once immediately before a head rename, so a test can race the
    /// publication with a takeover or an unlinked ticket.
    static BEFORE_HEAD_RENAME: RefCell<Option<Box<dyn FnOnce()>>> =
        const { RefCell::new(None) };
}

/// Runs `hook` immediately before this thread's next head rename.
#[cfg(test)]
pub(super) fn before_next_head_rename(hook: impl FnOnce() + 'static) {
    BEFORE_HEAD_RENAME.set(Some(Box::new(hook)));
}

#[cfg(test)]
std::thread_local! {
    /// Fails this thread's next post-compaction directory sync. No
    /// real filesystem fault fails that sync alone: the same directory is
    /// opened and synced before the rename, when its first data file is
    /// introduced.
    static FAIL_COMPACTION_DIR_SYNC: Cell<bool> = const { Cell::new(false) };
}

/// Fails the directory sync of this thread's next compaction.
#[cfg(test)]
pub(super) fn fail_next_compaction_dir_sync() {
    FAIL_COMPACTION_DIR_SYNC.set(true);
}

#[cfg(test)]
std::thread_local! {
    /// Heads this thread renamed into place: one per durable publication.
    static PUBLICATIONS: Cell<usize> = const { Cell::new(0) };
}

#[cfg(test)]
std::thread_local! {
    /// Reports `NotFound` after this thread's next head rename took effect.
    static REPORT_RENAMED_HEAD_MISSING: Cell<bool> = const { Cell::new(false) };
}

#[cfg(test)]
pub(super) fn report_next_head_rename_missing() {
    REPORT_RENAMED_HEAD_MISSING.set(true);
}

/// The durable publications this thread made since the last call.
#[cfg(test)]
pub(super) fn take_publications() -> usize {
    PUBLICATIONS.replace(0)
}

/// Wraps an I/O failure opening or inspecting the journal at `path`, before a
/// [`Log`] exists to name it.
fn path_io_error(path: &Path, err: &io::Error) -> Error {
    Error::Storage(format!("journal {}: {err}", path.display()))
}

/// When the log asks the filesystem to make publication metadata durable.
///
/// Both settings sync each immutable extent and the bounded head before its
/// generation-bound rename. New data files and their directories are synced
/// before the first referencing head. Filesystem/NFS power-loss guarantees
/// remain mount-specific.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Durability {
    /// Additionally request a containing-directory sync after each head rename.
    #[default]
    Record,
    /// Leave metadata durability after head publication to the operating system.
    /// Extent data, first-file directory entries, and staged heads remain synced,
    /// and a compaction still syncs its head before deleting superseded data.
    Os,
}

/// The journal file, plus where replay has got to.
#[derive(Debug)]
pub(super) struct Log {
    /// The journal path, for error messages and re-opening.
    path: PathBuf,
    /// Opened canonical head or legacy stream for reading.
    file: File,
    /// Bytes read *and applied*. Always a record boundary.
    applied: u64,
    /// The sequence number of the last applied record; `0` = header only.
    ops: u64,
    /// Bytes of an incomplete legacy trailing record observed by the last catch-up.
    ///
    /// A worker killed mid-`write` leaves one. It is never applied, and it is
    /// excluded from the next staged image — otherwise the next record would
    /// be glued onto the stump.
    partial: u64,
    /// The journal's first line, verbatim, as the journal's identity.
    header_line: String,
    /// Whether this handle may reopen the journal for append.
    writable: bool,
    /// Finite local-input and image admission policy.
    limits: JournalLimits,
    format: u32,
    /// The header's compaction generation; `0` until the first compaction.
    generation: u64,
    head: Option<Head>,
    tip: Option<Pointer>,
    /// The `(ops, applied)` totals at `tip`, where a [`chain`](Self::chain)
    /// walk that stops there must arrive. The cursor is ahead of them only
    /// after a catch-up applied part of a chain and then failed: the retry
    /// walks back to the same tip and resumes at the failing record.
    tip_totals: (u64, u64),
    /// A snapshot-resume validation that catch-up can consume if the head is
    /// still the same. Keeping the decoded extents avoids reading the chain a
    /// second time during the initial replay.
    validated_chain: Option<ValidatedChain>,
    /// The [`stream hash`](Self::stream_hash) at a record boundary, as
    /// `(position, hash)`, so the next one extends it instead of rereading
    /// the journal. Dropped when a compaction or a migration replaces
    /// the stream under the handle.
    stream_hash: Option<(u64, u64)>,
    data: Option<DataWriter>,
}

/// A validated chain: the tip it was read up to and its decoded extents.
type ValidatedChain = (Option<Pointer>, Vec<(Extent, Vec<u8>)>);

/// How the header a refresh read relates to the one this handle had.
#[derive(Clone, Copy)]
enum Change {
    /// It is the same header.
    None,
    /// A writer migrated a v1-v5 stream to extents.
    Migration,
    /// A writer compacted the journal.
    Compaction,
}

/// A compacted journal not yet published: its header line and its `base`
/// record, encoded.
pub(super) struct CompactionImage {
    header_line: String,
    payload: Vec<u8>,
}

impl CompactionImage {
    /// Its size on disk, header included.
    pub(super) fn len(&self) -> u64 {
        as_u64(self.header_line.len()).saturating_add(as_u64(self.payload.len()))
    }
}

impl Log {
    fn empty(path: &Path, file: File, writable: bool, limits: JournalLimits) -> Self {
        Self {
            path: path.to_path_buf(),
            file,
            applied: 0,
            ops: 0,
            partial: 0,
            header_line: String::new(),
            writable,
            limits,
            format: 0,
            generation: 0,
            head: None,
            tip: None,
            tip_totals: (0, 0),
            validated_chain: None,
            stream_hash: None,
            data: None,
        }
    }

    fn publish_empty_header(
        &mut self,
        worker: WorkerId,
        now_millis: u64,
        lock: &FileLock,
        durability: Durability,
    ) -> Result<()> {
        let line =
            record::encode_limited(&Line::Header(Header::new(now_millis, worker)), self.limits)?;
        self.limits.check_u64_journal_bytes(as_u64(line.len()))?;
        let head = Head {
            tip: None,
            ops: 0,
            bytes: as_u64(line.len()),
        };
        let mut bytes = line;
        bytes.extend(extent::json_line(&head)?);
        self.stage_head(&bytes, 0, lock)?;
        lock.assert_current()?;
        self.publish_staged(lock, durability, Some(&head))
    }

    /// Opens (creating if necessary) the journal at `path`.
    ///
    /// The caller must already hold the append lock: creating the file and
    /// writing its header is a two-step operation that two workers must not
    /// interleave.
    ///
    /// # Errors
    ///
    /// [`Error::Storage`] if the file cannot be opened or created, if its
    /// first line is not a journal header. [`Error::Incompatible`] if its
    /// header declares a format version this build does not understand.
    #[cfg_attr(
        not(test),
        allow(dead_code, reason = "a test seam; only tests call it")
    )]
    pub(super) fn try_new(
        path: &Path,
        worker: WorkerId,
        now_millis: u64,
        lock: &FileLock,
        durability: Durability,
    ) -> Result<Self> {
        Self::try_new_with_limits(
            path,
            worker,
            now_millis,
            lock,
            durability,
            JournalLimits::default(),
        )
    }

    /// Opens (creating if necessary) the journal with finite admission limits.
    pub(super) fn try_new_with_limits(
        path: &Path,
        worker: WorkerId,
        now_millis: u64,
        lock: &FileLock,
        durability: Durability,
        limits: JournalLimits,
    ) -> Result<Self> {
        limits.validate()?;
        let (file, len) = open_writable_journal(path)?;
        let mut log = Self::empty(path, file, true, limits);
        log.finish_open(len, worker, now_millis, lock, durability)?;
        Ok(log)
    }

    fn finish_open(
        &mut self,
        len: u64,
        worker: WorkerId,
        now_millis: u64,
        lock: &FileLock,
        durability: Durability,
    ) -> Result<()> {
        if len == 0 {
            // Brand new, or created-but-never-written by a worker that died
            // between `create` and the first `write`. Publish the header
            // through the same generation-bound ticket as ordinary records.
            self.publish_empty_header(worker, now_millis, lock, durability)?;
        }
        self.read_header()?;
        self.limits.check_u64_journal_bytes(self.len()?)?;
        if self.format < FIRST_EXTENT_FORMAT {
            self.migrate(lock, durability)?;
        }
        Ok(())
    }

    /// Opens the journal at `path` **read-only**, for a pure query.
    ///
    /// Unlike [`try_new_with_limits`](Self::try_new_with_limits) this never creates the file, never writes a
    /// header, and opens without `O_APPEND`, so it works against a study in a
    /// directory the caller cannot write. Only the read paths
    /// ([`catch_up`](Self::catch_up), [`resume_at`](Self::resume_at)) may be used
    /// on the result; [`append`](Self::append) and [`sync`](Self::sync) would
    /// fail on the read-only handle, and a read-only journal never calls them.
    ///
    /// # Errors
    ///
    /// [`Error::Storage`] if the file does not exist or cannot be read, if its
    /// first line is not a journal header. [`Error::Incompatible`] if its
    /// header declares a format version this build does not understand.
    /// Opens a journal read-only with finite admission limits.
    pub(super) fn try_new_read_only_with_limits(
        path: &Path,
        limits: JournalLimits,
    ) -> Result<Self> {
        limits.validate()?;
        let file = OpenOptions::new()
            .read(true)
            .open(path)
            .map_err(|err| path_io_error(path, &err))?;

        let mut log = Self::empty(path, file, false, limits);
        log.read_header()?;
        limits.check_u64_journal_bytes(log.len()?)?;
        Ok(log)
    }

    /// Reads and validates the first line, leaving `applied` just past it.
    fn read_header(&mut self) -> Result<()> {
        let mut reader = self.reader_from(0)?;
        let (bytes, complete) = admission::read_line_limited(
            &mut reader,
            self.limits.record_bytes,
            admission::RECORD_BYTES_RESOURCE,
        )?;
        if bytes.is_empty() || !complete {
            return Err(Error::Storage(format!(
                "journal {}: the header record is missing or incomplete",
                self.path.display()
            )));
        }
        let line = record::decode_limited(&bytes, 0, self.limits)?;
        self.adopt_header(line, &bytes, &mut reader)
    }

    fn adopt_header(
        &mut self,
        line: Line,
        bytes: &[u8],
        reader: &mut BufReader<File>,
    ) -> Result<()> {
        match line {
            Line::Header(header) => self.adopt_header_value(&header, bytes, reader),
            Line::Op(_) => Err(Error::Storage(format!(
                "journal {}: the first line is an op, not a header",
                self.path.display()
            ))),
        }
    }

    fn adopt_header_value(
        &mut self,
        header: &Header,
        bytes: &[u8],
        reader: &mut BufReader<File>,
    ) -> Result<()> {
        record::check_format_version(
            header.format,
            FORMAT_VERSION,
            "<journal>",
            &format!("journal {} (atune {})", self.path.display(), header.atune),
        )?;
        if header.format == 0 {
            return Err(Error::Incompatible {
                param: "<journal>".into(),
                reason: "unsupported format 0".into(),
            });
        }
        self.format = header.format;
        self.generation = header.generation();
        self.adopt_header_layout(bytes, reader)?;
        self.applied = as_u64(bytes.len());
        self.header_line = String::from_utf8_lossy(bytes).into_owned();
        Ok(())
    }

    fn adopt_header_layout(&mut self, bytes: &[u8], reader: &mut BufReader<File>) -> Result<()> {
        if self.format < FIRST_EXTENT_FORMAT {
            self.head = None;
            return Ok(());
        }
        let (head, _): (Head, _) = extent::read_metadata(reader)?;
        self.validate_head(&head, as_u64(bytes.len()))?;
        self.head = Some(head);
        let mut trailing = [0_u8; 1];
        if reader.read(&mut trailing).map_err(extent::corrupt)? != 0 {
            return Err(extent::corrupt("bytes after the bounded head"));
        }
        Ok(())
    }

    fn validate_head(&self, head: &Head, header_bytes: u64) -> Result<()> {
        self.limits.check_u64_records(head.ops)?;
        self.limits.check_u64_journal_bytes(head.bytes)?;
        if head.bytes < header_bytes
            || (head.tip.is_none() && (head.ops != 0 || head.bytes != header_bytes))
        {
            return Err(extent::corrupt("invalid head totals"));
        }
        Ok(())
    }

    /// Walk only committed back-pointers, stopping at this reader's applied
    /// tip. Strictly decreasing sequence/byte totals bound traversal and reject
    /// cycles, gaps, and histories that dropped an already-applied extent.
    fn chain(&self, stop: Option<&Pointer>) -> Result<Vec<(Extent, Vec<u8>)>> {
        let head = self
            .head
            .as_ref()
            .ok_or_else(|| extent::corrupt("missing head"))?;
        let mut pointer = head.tip.clone();
        let mut ops = head.ops;
        let mut bytes = head.bytes;
        let mut chain = Vec::new();
        self.read_chain_until(stop, &mut pointer, &mut ops, &mut bytes, &mut chain)?;
        self.validate_chain_end(stop, ops, bytes)?;
        chain.reverse();
        Ok(chain)
    }

    fn read_chain_until(
        &self,
        stop: Option<&Pointer>,
        pointer: &mut Option<Pointer>,
        ops: &mut u64,
        bytes: &mut u64,
        chain: &mut Vec<(Extent, Vec<u8>)>,
    ) -> Result<()> {
        while pointer.as_ref() != stop {
            let tip = pointer
                .as_ref()
                .ok_or_else(|| extent::corrupt("applied tip is not reachable"))?;
            let (extent, payload) = extent::read(&self.path, tip, self.limits)?;
            validate_chain_extent(&extent, *ops, *bytes, as_u64(self.header_line.len()))?;
            *ops = extent.first - 1;
            *bytes = extent.start;
            pointer.clone_from(&extent.previous);
            chain.push((extent, payload));
        }
        Ok(())
    }

    fn validate_chain_end(&self, stop: Option<&Pointer>, ops: u64, bytes: u64) -> Result<()> {
        if stop.is_some() {
            if (ops, bytes) != self.tip_totals {
                return Err(extent::corrupt("applied tip totals disagree"));
            }
        } else if ops != 0 || bytes != as_u64(self.header_line.len()) {
            return Err(extent::corrupt("incomplete extent chain"));
        }
        Ok(())
    }

    fn extent_records(&self, extent: &Extent, payload: &[u8]) -> Result<Vec<(u64, OpRecord)>> {
        let mut reader = Cursor::new(payload);
        let mut offset = extent.start;
        let mut seq = extent.first;
        let mut records = Vec::new();
        loop {
            let (bytes, complete) = admission::read_line_limited(
                &mut reader,
                self.limits.record_bytes,
                admission::RECORD_BYTES_RESOURCE,
            )?;
            if bytes.is_empty() {
                break;
            }
            if !complete {
                return Err(extent::corrupt("torn record in committed extent"));
            }
            let next = offset
                .checked_add(as_u64(bytes.len()))
                .ok_or_else(|| extent::corrupt("record offset overflow"))?;
            append_extent_record(&mut records, &bytes, offset, next, &mut seq, self.limits)?;
            offset = next;
        }
        if seq.checked_sub(1) != Some(extent.last) || offset != extent.start + extent.payload_len {
            return Err(extent::corrupt("extent record totals disagree"));
        }
        Ok(records)
    }

    /// Folds one validated record into `state` and moves the cursor past it,
    /// for both formats.
    ///
    /// The cursor moves only once `apply` has succeeded, and in the same step,
    /// so an error later in a batch leaves every earlier record applied
    /// exactly once and behind the cursor; the next catch-up resumes at the
    /// failing record instead of re-applying them. In v6 the tip stays where
    /// the failed catch-up started, and [`tip_totals`](Self::tip_totals) lets
    /// the retry's walk stop there although the cursor has moved on.
    ///
    /// A [`base`](Op::Base) record replaces `state` instead. Only
    /// compaction writes one, as the first record behind a header that
    /// records the compaction; anywhere else it is corruption.
    fn apply_and_advance(
        &mut self,
        state: &mut JournalState,
        record: OpRecord,
        end: u64,
    ) -> Result<()> {
        match record.op {
            Op::Base { state: base } => {
                if record.seq != 1 || self.generation == 0 {
                    return Err(extent::corrupt(
                        "a base record that is not a compacted journal's first record",
                    ));
                }
                *state = JournalState::from_repr_with_limits(*base, self.limits)?;
            }
            op => state.apply(&op, record.at_millis, record.worker)?,
        }
        self.ops = record.seq;
        self.applied = end;
        Ok(())
    }

    fn catch_up_v6(&mut self, state: &mut JournalState) -> Result<u64> {
        let (chain, validated) = self.catch_up_chain()?;
        // The walk has the new payloads in hand, so it extends a stream hash
        // that ends at the cursor for free.
        let start = self.applied;
        let mut hash = self.catch_up_hash(start);
        let mut count = 0;
        for (extent, payload) in chain {
            count +=
                self.catch_up_v6_extent(state, &extent, &payload, validated, start, &mut hash)?;
        }
        self.finish_catch_up_v6(hash)?;
        Ok(count)
    }

    fn catch_up_chain(&mut self) -> Result<(CatchUpChain, bool)> {
        match self.validated_chain.take() {
            Some((head_tip, chain))
                if self.head.as_ref().and_then(|head| head.tip.clone()) == head_tip =>
            {
                Ok((chain, true))
            }
            _ => Ok((self.chain(self.tip.as_ref())?, false)),
        }
    }

    fn catch_up_hash(&self, start: u64) -> Option<u64> {
        match self.stream_hash {
            Some((position, hash)) if position == start => Some(hash),
            None if start == as_u64(self.header_line.len()) => Some(extent::fnv1a(
                extent::FNV_BASIS,
                self.header_line.as_bytes(),
            )),
            _ => None,
        }
    }

    fn finish_catch_up_v6(&mut self, hash: Option<u64>) -> Result<()> {
        let head = self
            .head
            .as_ref()
            .ok_or_else(|| extent::corrupt("missing head"))?;
        if self.ops != head.ops || self.applied != head.bytes {
            return Err(extent::corrupt("reader totals mismatch"));
        }
        self.tip = head.tip.clone();
        self.tip_totals = (head.ops, head.bytes);
        self.partial = 0;
        if let Some(hash) = hash {
            self.stream_hash = Some((self.applied, hash));
        }
        Ok(())
    }

    fn catch_up_v6_extent(
        &mut self,
        state: &mut JournalState,
        extent: &Extent,
        payload: &[u8],
        validated: bool,
        start: u64,
        hash: &mut Option<u64>,
    ) -> Result<u64> {
        // `resume_v6` already decoded every record of a cached chain, so
        // an extent wholly behind the cursor needs no second decode.
        if validated && extent.start + extent.payload_len <= self.applied {
            return Ok(0);
        }
        extend_catch_up_hash(extent, payload, start, hash)?;
        let count = self.apply_extent_records(state, extent, payload)?;
        // A snapshot may already cover several earlier extents. Skipping
        // them must never move its virtual byte position backward.
        self.applied = self.applied.max(extent.start + extent.payload_len);
        Ok(count)
    }

    fn apply_extent_records(
        &mut self,
        state: &mut JournalState,
        extent: &Extent,
        payload: &[u8],
    ) -> Result<u64> {
        let mut count = 0;
        for (end, record) in self.extent_records(extent, payload)? {
            if end <= self.applied {
                continue;
            }
            if record.seq != self.ops + 1 {
                return Err(extent::corrupt("reader sequence mismatch"));
            }
            self.apply_and_advance(state, record, end)?;
            count += 1;
        }
        Ok(count)
    }

    /// Validates a position against the whole chain: it must be a record
    /// boundary after exactly `ops` records. A snapshot's position must also
    /// hash to its `chain_hash`, or the snapshot describes some other
    /// stream that shares this one's header; a migrated reader's own cursor
    /// has no hash to check.
    fn resume_v6(&mut self, ops: u64, offset: u64, chain_hash: Option<u64>) -> Result<bool> {
        if offset < self.applied {
            return Ok(false);
        }
        let chain = self.chain(None)?;
        let found = self.hash_position_in_chain(&chain, ops, offset)?;
        let valid = found.is_some_and(|hash| chain_hash.is_none_or(|expected| expected == hash));
        if valid {
            self.applied = offset;
            self.ops = ops;
            self.stream_hash = found.map(|hash| (offset, hash));
            // A snapshot may end inside a multi-record import extent. The
            // next catch-up validates the chain and skips this virtual prefix.
            self.tip = None;
            self.validated_chain =
                Some((self.head.as_ref().and_then(|head| head.tip.clone()), chain));
        }
        Ok(valid)
    }

    fn hash_position_in_chain(
        &self,
        chain: &[(Extent, Vec<u8>)],
        ops: u64,
        offset: u64,
    ) -> Result<Option<u64>> {
        let mut hash = extent::fnv1a(extent::FNV_BASIS, self.header_line.as_bytes());
        let mut found = (ops == 0 && offset == as_u64(self.header_line.len())).then_some(hash);
        for (extent, payload) in chain {
            self.extent_records(extent, payload)?;
            hash_extent_position(extent, payload, offset, ops, &mut hash, &mut found);
        }
        Ok(found)
    }

    pub(super) fn virtual_stream(&self) -> Result<Vec<u8>> {
        if self.head.is_some() {
            let mut stream = self.header_line.as_bytes().to_vec();
            for (extent, payload) in self.chain(None)? {
                self.extent_records(&extent, &payload)?;
                stream.extend(payload);
            }
            Ok(stream)
        } else {
            let mut stream = Vec::new();
            self.reader_from(0)?
                .take(self.applied)
                .read_to_end(&mut stream)
                .map_err(|error| self.io("reading legacy prefix", &error))?;
            Ok(stream)
        }
    }

    /// Writable legacy opens migrate once under the lease. Operators must stop
    /// all older handles before upgrading; read-only legacy opens never write.
    fn migrate(&mut self, lock: &FileLock, durability: Durability) -> Result<()> {
        self.catch_up(&mut JournalState::default())?;
        let stream = self.virtual_stream()?;
        let old_header_len = self.header_line.len();
        let last = self.ops;
        let migrated_header = self.migration_header()?;
        self.header_line = migrated_header;
        self.format = DEFAULT_FORMAT_VERSION;
        self.applied = as_u64(self.header_line.len());
        self.ops = 0;
        let committed = self.stage_migration(&stream, old_header_len, last, lock)?;
        lock.assert_current()?;
        self.publish_staged(lock, durability, Some(&committed))?;
        self.partial = 0;
        Ok(())
    }

    fn migration_header(&self) -> Result<String> {
        self.header_at_format(DEFAULT_FORMAT_VERSION, "missing migration header")
    }

    fn stage_migration(
        &mut self,
        stream: &[u8],
        old_header_len: usize,
        last: u64,
        lock: &FileLock,
    ) -> Result<Head> {
        if last == 0 {
            self.limits.check_u64_journal_bytes(self.applied)?;
            let head = Head {
                tip: None,
                ops: 0,
                bytes: self.applied,
            };
            let mut publication = self.header_line.as_bytes().to_vec();
            publication.extend(extent::json_line(&head)?);
            self.stage_head(&publication, 0, lock)?;
            Ok(head)
        } else {
            self.stage_extent(&stream[old_header_len..], last, lock)
        }
    }

    /// The journal's identity: its header line, verbatim.
    ///
    /// A snapshot records it so that a snapshot left next to a *replaced* log
    /// is recognised as unrelated instead of being folded into it.
    pub(super) fn header_line(&self) -> &str {
        &self.header_line
    }

    /// How many op records have been applied.
    pub(super) const fn ops(&self) -> u64 {
        self.ops
    }

    /// The byte offset just past the last applied record.
    pub(super) const fn applied(&self) -> u64 {
        self.applied
    }

    /// FNV-1a 64 over the virtual stream up to [`applied`](Self::applied):
    /// the header line, then every committed record byte before the cursor.
    /// A snapshot taken now records it, and resumes only on a stream that
    /// hashes the same.
    ///
    /// The hash extends the last one this handle knew, reading only the
    /// extents committed after it, so a snapshot costs the bytes written
    /// since the previous one rather than the whole journal.
    ///
    /// # Errors
    ///
    /// [`Error::Storage`] for a legacy stream (writable opens migrate it, so
    /// none is snapshotted), a cursor a failed catch-up left past its tip, or
    /// an extent that cannot be read or does not continue the chain.
    pub(super) fn stream_hash(&mut self) -> Result<u64> {
        let (from, mut hash) = match self.stream_hash {
            Some((position, hash)) if position <= self.applied => (position, hash),
            _ => (
                as_u64(self.header_line.len()),
                extent::fnv1a(extent::FNV_BASIS, self.header_line.as_bytes()),
            ),
        };
        if from == self.applied {
            self.stream_hash = Some((from, hash));
            return Ok(hash);
        }
        hash = self.extend_stream_hash(from, hash)?;
        self.stream_hash = Some((self.applied, hash));
        Ok(hash)
    }

    fn extend_stream_hash(&self, from: u64, mut hash: u64) -> Result<u64> {
        if self.head.is_none() {
            return Err(extent::corrupt("a legacy stream has no snapshot hash"));
        }
        if (self.ops, self.applied) != self.tip_totals {
            return Err(extent::corrupt("the cursor is not at its applied tip"));
        }
        let extents = self.read_stream_hash_extents(from)?;
        for (extent, payload) in extents.iter().rev() {
            // The walk has the new payloads in hand, so it extends a stream
            // hash that ends at the cursor for free.
            hash = extent::fnv1a(hash, payload_after(extent, payload, from)?);
        }
        Ok(hash)
    }

    fn read_stream_hash_extents(&self, from: u64) -> Result<Vec<(Extent, Vec<u8>)>> {
        let mut pointer = self.tip.clone();
        let mut end = self.applied;
        let mut extents = Vec::new();
        while end > from {
            let tip = pointer
                .as_ref()
                .ok_or_else(|| extent::corrupt("hashed prefix is not reachable"))?;
            let (extent, payload) = extent::read(&self.path, tip, self.limits)?;
            if extent.payload_len == 0 || extent.start.checked_add(extent.payload_len) != Some(end)
            {
                return Err(extent::corrupt("extent chain totals disagree"));
            }
            end = extent.start;
            pointer.clone_from(&extent.previous);
            extents.push((extent, payload));
        }
        Ok(extents)
    }

    /// Adopts a snapshot's position, so replay can start from its tail.
    ///
    /// The caller has already checked that the snapshot names *this*
    /// journal's header. The position is accepted only after the
    /// authoritative prefix has confirmed its framing and op sequence,
    /// because a newline boundary alone does not establish the snapshot's op
    /// count, and only if that prefix hashes to `chain_hash`: a copy of the
    /// journal that diverged keeps the header, so the header alone does not
    /// establish that the snapshot's state came from this stream.
    pub(super) fn resume_at(
        &mut self,
        ops: u64,
        byte_offset: u64,
        chain_hash: u64,
    ) -> Result<bool> {
        self.limits.check_u64_records(ops)?;
        self.limits.check_u64_journal_bytes(byte_offset)?;
        let generation = self.generation;
        self.refresh()?;
        if self.generation != generation {
            // The snapshot describes the stream a compaction has replaced.
            return Ok(false);
        }
        if self.head.is_some() {
            self.resume_extent_snapshot(ops, byte_offset, chain_hash, generation)
        } else {
            self.resume_legacy_snapshot(ops, byte_offset, chain_hash)
        }
    }

    fn resume_extent_snapshot(
        &mut self,
        ops: u64,
        byte_offset: u64,
        chain_hash: u64,
        generation: u64,
    ) -> Result<bool> {
        match self.resume_v6(ops, byte_offset, Some(chain_hash)) {
            // A compaction may have collected the extents being validated.
            Err(error) => {
                #[cfg(test)]
                if let Some(hook) = AFTER_RESUME_ERROR.take() {
                    hook();
                }
                if self.refresh().is_err() || self.generation == generation {
                    Err(error)
                } else {
                    Ok(false)
                }
            }
            resumed => resumed,
        }
    }

    fn resume_legacy_snapshot(
        &mut self,
        ops: u64,
        byte_offset: u64,
        chain_hash: u64,
    ) -> Result<bool> {
        let len = self.len()?;
        self.limits.check_u64_journal_bytes(len)?;
        if byte_offset > len || byte_offset < self.applied {
            return Ok(false);
        }
        let Some((authoritative_ops, hash)) = self.authoritative_ops_at(byte_offset)? else {
            return Ok(false);
        };
        if authoritative_ops != ops || hash != chain_hash {
            return Ok(false);
        }
        self.applied = byte_offset;
        self.ops = ops;
        self.stream_hash = Some((byte_offset, hash));
        Ok(true)
    }

    /// Counts and validates the authoritative op prefix ending at `offset`,
    /// and hashes the stream up to it.
    ///
    /// This deliberately does not apply records to state: a valid snapshot
    /// still skips that expensive work and replays only its tail. It does read
    /// the prefix to establish that the metadata pair is real, rather than
    /// trusting a stale op count merely because the offset follows a newline.
    /// Blank lines are valid framing and do not advance the op count.
    fn authoritative_ops_at(&self, offset: u64) -> Result<Option<(u64, u64)>> {
        let mut reader = self.reader_from(self.applied)?;
        let mut applied = self.applied;
        let mut ops = 0_u64;
        let mut hash = extent::fnv1a(extent::FNV_BASIS, self.header_line.as_bytes());

        while applied < offset {
            let Some(next) = self.authoritative_line(&mut reader, applied, offset, ops, hash)?
            else {
                return Ok(None);
            };
            (applied, ops, hash) = next;
        }

        Ok((applied == offset).then_some((ops, hash)))
    }

    fn authoritative_line(
        &self,
        reader: &mut BufReader<File>,
        applied: u64,
        offset: u64,
        ops: u64,
        hash: u64,
    ) -> Result<Option<(u64, u64, u64)>> {
        let Some((bytes, next)) = self.authoritative_bytes(reader, applied, offset)? else {
            return Ok(None);
        };
        let hash = extent::fnv1a(hash, &bytes);
        if bytes.iter().all(u8::is_ascii_whitespace) {
            return Ok(Some((next, ops, hash)));
        }
        let Some(ops) = self.authoritative_op_count(&bytes, applied, ops)? else {
            return Ok(None);
        };
        Ok(Some((next, ops, hash)))
    }

    fn authoritative_bytes(
        &self,
        reader: &mut BufReader<File>,
        applied: u64,
        offset: u64,
    ) -> Result<Option<(Vec<u8>, u64)>> {
        let (bytes, complete) = admission::read_line_limited(
            reader,
            self.limits.record_bytes,
            admission::RECORD_BYTES_RESOURCE,
        )?;
        if bytes.is_empty() || !complete {
            return Ok(None);
        }
        let next = applied.checked_add(as_u64(bytes.len())).ok_or_else(|| {
            Error::Storage("journal: snapshot prefix offset overflowed".to_owned())
        })?;
        if next > offset || !bytes.ends_with(b"\n") {
            return Ok(None);
        }
        Ok(Some((bytes, next)))
    }

    fn authoritative_op_count(&self, bytes: &[u8], applied: u64, ops: u64) -> Result<Option<u64>> {
        let Ok(line) = record::decode_limited(bytes, applied, self.limits) else {
            return Ok(None);
        };
        let Line::Op(record) = line else {
            return Ok(None);
        };
        let expected = ops
            .checked_add(1)
            .ok_or_else(|| Error::Storage("journal: record sequence overflowed".to_owned()))?;
        if record.seq != expected {
            return Ok(None);
        }
        self.limits.check_u64_records(expected)?;
        Ok(Some(expected))
    }

    pub(super) fn seal_data(&mut self) {
        self.data = None;
    }

    fn canonical_size(&self) -> Result<u64> {
        self.file
            .metadata()
            .map(|metadata| metadata.len())
            .map_err(|error| self.io("reading canonical size", &error))
    }

    /// The file's current length.
    pub(super) fn len(&self) -> Result<u64> {
        if let Some(head) = &self.head {
            return Ok(head.bytes);
        }
        self.file
            .metadata()
            .map(|meta| meta.len())
            .map_err(|err| self.io("reading the length", &err))
    }

    /// Applies every complete record that has appeared since the last call.
    ///
    /// V6 follows the published head back to the cached applied tip and applies
    /// the new extents forward. Unpublished tails are ignored; short committed
    /// extents are corruption. Legacy streams advance only past complete lines
    /// and ignore an incomplete trailing record. Both advance the cursor with
    /// each applied record.
    ///
    /// # Errors
    ///
    /// [`Error::Storage`] if the file shrank under us, if a complete record
    /// does not parse, if its sequence number is not the expected one, or if
    /// applying it fails. Records applied before the failing one stay applied
    /// and behind the cursor, so a later call resumes at the failing record.
    pub(super) fn catch_up(&mut self, state: &mut JournalState) -> Result<u64> {
        // A writer publishes by replacing the inode. Reopen before every
        // catch-up so handles created before that replacement follow the
        // canonical path rather than retaining an old file descriptor.
        self.refresh()?;
        #[cfg(test)]
        if let Some(hook) = AFTER_REFRESH.take() {
            hook();
        }
        if self.head.is_some() {
            return self.catch_up_v6_with_retry(state);
        }
        self.catch_up_legacy(state)
    }

    fn catch_up_v6_with_retry(&mut self, state: &mut JournalState) -> Result<u64> {
        let generation = self.generation;
        match self.catch_up_v6(state) {
            // A compaction published after the refresh above may have
            // collected the extents this walk was reading. Its head names
            // the ones to read instead.
            Err(error) => {
                if self.refresh().is_err() || self.generation == generation {
                    Err(error)
                } else {
                    self.catch_up_v6(state)
                }
            }
            applied => applied,
        }
    }

    fn catch_up_legacy(&mut self, state: &mut JournalState) -> Result<u64> {
        let len = self.len()?;
        self.limits.check_u64_journal_bytes(len)?;
        if len == self.applied {
            self.partial = 0;
            return Ok(0);
        }
        if len < self.applied {
            return Err(Error::Storage(format!(
                "journal {}: shrank from {} to {len} bytes — it was replaced or truncated under a \
                 reader",
                self.path.display(),
                self.applied
            )));
        }

        let mut reader = self.reader_from(self.applied)?;
        self.catch_up_legacy_records(&mut reader, state)
    }

    fn catch_up_legacy_records(
        &mut self,
        reader: &mut BufReader<File>,
        state: &mut JournalState,
    ) -> Result<u64> {
        let mut partial = 0;
        let mut count = 0_u64;
        loop {
            let (bytes, complete) = admission::read_line_limited(
                reader,
                self.limits.record_bytes,
                admission::RECORD_BYTES_RESOURCE,
            )?;
            if bytes.is_empty() {
                break;
            }
            if !complete {
                // The tail of a record that is still being written, or the
                // stump of a worker that died mid-write. Either way: not ours
                // to apply.
                partial = as_u64(bytes.len());
                break;
            }
            let applied = self.applied;
            let end = applied.checked_add(as_u64(bytes.len())).ok_or_else(|| {
                Error::Storage("journal: applied byte offset overflowed".to_owned())
            })?;
            count = count
                .checked_add(self.apply_legacy_bytes(state, &bytes, applied, end)?)
                .ok_or_else(|| Error::Storage("journal: record count overflowed".to_owned()))?;
        }

        self.partial = partial;
        Ok(count)
    }

    fn apply_legacy_bytes(
        &mut self,
        state: &mut JournalState,
        bytes: &[u8],
        applied: u64,
        end: u64,
    ) -> Result<u64> {
        if bytes.iter().all(u8::is_ascii_whitespace) {
            // A blank line costs nothing to skip and makes a hand-edited
            // file forgiving.
            self.applied = end;
            return Ok(0);
        }
        self.apply_legacy_line(state, bytes, applied, end)
    }

    fn apply_legacy_line(
        &mut self,
        state: &mut JournalState,
        bytes: &[u8],
        applied: u64,
        end: u64,
    ) -> Result<u64> {
        match record::decode_limited(bytes, applied, self.limits)? {
            Line::Op(record) => {
                let expected = self.ops.checked_add(1).ok_or_else(|| {
                    Error::Storage("journal: record sequence overflowed".to_owned())
                })?;
                if record.seq != expected {
                    return Err(Error::Storage(format!(
                        "journal {}: record at byte {applied} carries sequence {} where {} was \
                         expected — the log has a gap or a repeat",
                        self.path.display(),
                        record.seq,
                        expected
                    )));
                }
                self.limits.check_u64_records(expected)?;
                // Advance per record, as v6 does: a later error in this
                // batch must not leave `state` ahead of the cursor.
                self.apply_and_advance(state, record, end)?;
                Ok(1)
            }
            Line::Header(_) => Err(Error::Storage(format!(
                "journal {}: a second header record at byte {applied}",
                self.path.display()
            ))),
        }
    }

    /// Appends one record.
    ///
    /// The caller must hold the append lock and must have caught up first, so
    /// that the record's sequence number really is the next one. One immutable
    /// extent is appended and synced, then a bounded head is staged in the
    /// lease's pre-created ticket. The ticket rename is the commit fence.
    ///
    /// # Errors
    ///
    /// [`Error::Storage`] if the record cannot be serialized or written. A
    /// failure before `rename` leaves memory and file agreeing. A refresh that
    /// fails after `rename` is retried once as reconciliation; if both refresh
    /// attempts fail, the returned error says publication committed and the
    /// caller must reopen before retrying.
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "a test seam; storage encodes once and appends the line"
        )
    )]
    pub(super) fn append(
        &mut self,
        record: &OpRecord,
        durability: Durability,
        lock: &FileLock,
    ) -> Result<()> {
        self.limits.check_u64_records(record.seq)?;
        let line = self.encode(record)?;
        self.append_encoded(&line, record.seq, record.op.format(), durability, lock)
    }

    /// Encodes one record as the line [`append_encoded`](Self::append_encoded)
    /// writes, admitting it against the per-record caps.
    pub(super) fn encode(&self, record: &OpRecord) -> Result<Vec<u8>> {
        record::encode_limited(&Line::Op(record.clone()), self.limits)
    }

    /// Whether a `line` of `len` bytes as record `seq` stays within the record
    /// and byte caps, which count the journal since its last compaction.
    pub(super) fn fits(&self, seq: u64, len: usize) -> bool {
        self.limits.check_u64_records(seq).is_ok()
            && self
                .applied
                .checked_add(as_u64(len))
                .is_some_and(|bytes| self.limits.check_u64_journal_bytes(bytes).is_ok())
    }

    /// Publishes the first value-bearing terminal and its v8 header together.
    pub(super) fn append_encoded(
        &mut self,
        line: &[u8],
        seq: u64,
        format: u32,
        durability: Durability,
        lock: &FileLock,
    ) -> Result<()> {
        let result = (|| {
            self.limits.check_u64_records(seq)?;
            let committed = self.stage_format_extent(line, seq, format, lock)?;
            // Takeover unlinks this generation's pre-created ticket. Only the
            // bounded head is renamed; orphan data is never reader-visible.
            lock.assert_current()?;
            self.publish_staged(lock, durability, Some(&committed))?;
            self.adopt_committed(committed);
            Ok(())
        })();
        if result.is_err() {
            self.data = None;
        }
        result
    }

    /// Stages an append in the current lease's pre-created ticket.
    #[cfg(test)]
    pub(super) fn stage_append(
        &mut self,
        record: &OpRecord,
        durability: Durability,
        lock: &FileLock,
    ) -> Result<()> {
        self.limits.check_u64_records(record.seq)?;
        let bytes = record::encode_limited(&Line::Op(record.clone()), self.limits)?;
        let _ = durability;
        let result = self.stage_extent(&bytes, record.seq, lock).map(|_| ());
        if result.is_err() {
            self.data = None;
        }
        result
    }

    /// Attempts the atomic publication of a staged append.
    ///
    /// This is split out for the deterministic takeover regression: it is the
    /// exact operation that must fail when a successor has already removed the
    /// stale generation's ticket.
    #[cfg(test)]
    pub(super) fn publish_append(&mut self, lock: &FileLock) -> Result<()> {
        self.publish_staged(lock, Durability::Record, None)
    }

    /// Publishes a staged append while injecting the canonical-size lookup.
    ///
    /// The test seam proves that a post-rename length failure is emitted as a
    /// failed metric while the already committed publication remains
    /// successful.
    #[cfg(test)]
    pub(super) fn publish_append_with_size<F>(&mut self, lock: &FileLock, size: F) -> Result<()>
    where
        F: FnOnce(&Self) -> Result<u64>,
    {
        self.publish_staged_with_size(lock, size)
    }

    /// Publishes a staged append while injecting the refresh and
    /// reconciliation callbacks. The seam makes the committed-publication
    /// contract deterministic without pretending that a real filesystem can
    /// be forced to fail a pathname reopen.
    #[cfg(test)]
    pub(super) fn publish_append_with_refresh_and_size<Refresh, Reconcile, Size>(
        &mut self,
        lock: &FileLock,
        refresh: Refresh,
        reconcile: Reconcile,
        size: Size,
    ) -> Result<()>
    where
        Refresh: FnOnce(&mut Self) -> Result<()>,
        Reconcile: FnOnce(&mut Self) -> Result<()>,
        Size: FnOnce(&Self) -> Result<u64>,
    {
        self.publish_staged_with_observers(lock, Durability::Record, None, refresh, reconcile, size)
    }

    /// Stages just the bounded head into the generation-bound ticket.
    fn stage_head(&self, bytes: &[u8], extent_bytes: u64, lock: &FileLock) -> Result<()> {
        let mut ticket = OpenOptions::new()
            .write(true)
            .truncate(true)
            .open(lock.append_ticket_path())
            .map_err(|error| {
                if error.kind() == ErrorKind::NotFound {
                    Error::LeaseLost
                } else {
                    self.io("opening the append ticket", &error)
                }
            })?;
        ticket
            .write_all(bytes)
            .map_err(|error| self.io("staging the head", &error))?;
        ticket
            .sync_all()
            .map_err(|error| self.io("syncing the head", &error))?;
        telemetry::record(
            Metric::JournalBytesStaged,
            Outcome::Ok,
            extent_bytes.saturating_add(as_u64(bytes.len())),
            OperationId::NONE,
        );
        Ok(())
    }

    /// Reframes an unchanged operation prefix only when its header needs a
    /// higher version. Publication remains one fenced rename; no v7 head can
    /// expose a value-bearing pruned record. Other handles follow the existing
    /// migration cursor translation, including noncanonical header widths.
    fn stage_format_extent(
        &mut self,
        suffix: &[u8],
        last: u64,
        format: u32,
        lock: &FileLock,
    ) -> Result<Head> {
        if format <= self.format {
            return self.stage_extent(suffix, last, lock);
        }
        let header = self.header_at_format(format, "missing versioned header")?;
        let stream = self.virtual_stream()?;
        let mut payload = stream[self.header_line.len()..].to_vec();
        payload.extend_from_slice(suffix);
        self.data = None;
        self.stage_extent_after(Some(&header), &payload, last, lock)
    }

    fn header_at_format(&self, format: u32, missing_header: &str) -> Result<String> {
        let Line::Header(mut header) =
            record::decode_limited(self.header_line.as_bytes(), 0, self.limits)?
        else {
            return Err(extent::corrupt(missing_header));
        };
        header.format = format;
        String::from_utf8(record::encode_limited(&Line::Header(header), self.limits)?)
            .map_err(extent::corrupt)
    }

    fn stage_extent(&mut self, payload: &[u8], last: u64, lock: &FileLock) -> Result<Head> {
        self.stage_extent_after(None, payload, last, lock)
    }

    /// Stages `payload` as the extent after this handle's tip or, given the
    /// header of a compacted stream, as that stream's first extent.
    fn stage_extent_after(
        &mut self,
        restart: Option<&str>,
        payload: &[u8],
        last: u64,
        lock: &FileLock,
    ) -> Result<Head> {
        let (previous, first, start) = self.extent_start(restart);
        let bytes = start
            .checked_add(as_u64(payload.len()))
            .ok_or_else(|| extent::corrupt("logical byte overflow"))?;
        self.limits.check_u64_records(last)?;
        self.limits.check_u64_journal_bytes(bytes)?;
        lock.assert_current()?;
        let tip = self.append_extent(previous, first, last, start, payload, lock)?;
        let head = Head {
            tip: Some(tip.clone()),
            ops: last,
            bytes,
        };
        let mut publication = restart.unwrap_or(&self.header_line).as_bytes().to_vec();
        publication.extend(extent::json_line(&head)?);
        self.stage_head(&publication, tip.len, lock)?;
        Ok(head)
    }

    fn extent_start(&self, restart: Option<&str>) -> (Option<Pointer>, u64, u64) {
        match restart {
            Some(header) => (None, 1, as_u64(header.len())),
            None => (self.tip.clone(), self.ops + 1, self.applied),
        }
    }

    fn append_extent(
        &mut self,
        previous: Option<Pointer>,
        first: u64,
        last: u64,
        start: u64,
        payload: &[u8],
        lock: &FileLock,
    ) -> Result<Pointer> {
        if let Some(writer) = &self.data
            && !writer.has_expected_length()?
        {
            self.data = None;
        }
        if self.data.is_none() {
            self.data = Some(DataWriter::try_new(&self.path, lock)?);
        }
        let writer = self
            .data
            .as_mut()
            .ok_or_else(|| extent::corrupt("missing data writer"))?;
        writer.append(&self.path, previous, first, last, start, payload)
    }

    /// The compacted image of `state`, for [`compact`](Self::compact).
    ///
    /// `state` must be what this handle replayed up to its tip. It becomes the
    /// one [`base`](Op::Base) record of a new stream, behind a header whose
    /// compaction generation is one higher, stamped with `worker` and
    /// `now_millis`. Building it writes nothing.
    ///
    /// # Errors
    ///
    /// [`Error::ResourceLimit`] when the base exceeds a per-record cap, or
    /// holds more collection entries than the record cap admits.
    pub(super) fn compaction_image(
        &self,
        state: &JournalState,
        worker: WorkerId,
        now_millis: u64,
        minimum_format: u32,
    ) -> Result<CompactionImage> {
        if self.head.is_none() {
            return Err(extent::corrupt("only an extent journal compacts"));
        }
        let Line::Header(mut header) =
            record::decode_limited(self.header_line.as_bytes(), 0, self.limits)?
        else {
            return Err(extent::corrupt("missing compaction header"));
        };
        header.format = self
            .format
            .max(state.format())
            .max(minimum_format)
            .max(DEFAULT_FORMAT_VERSION);
        header.compaction = Some(Compaction {
            generation: self
                .generation
                .checked_add(1)
                .ok_or_else(|| extent::corrupt("compaction generation overflow"))?,
            at_millis: now_millis,
            by: worker,
        });
        let header_line =
            String::from_utf8(record::encode_limited(&Line::Header(header), self.limits)?)
                .map_err(extent::corrupt)?;
        let base = state.to_repr();
        // A reader rebuilds its state from the base under its own caps, the
        // record cap bounding the base's collection entries. Build it the same
        // way here, so a base no reader with these options could load is
        // never written.
        JournalState::from_repr_with_limits(base.clone(), self.limits)?;
        let payload = self.encode(&OpRecord {
            seq: 1,
            worker,
            at_millis: now_millis,
            op: Op::Base {
                state: Box::new(base),
            },
        })?;
        Ok(CompactionImage {
            header_line,
            payload,
        })
    }

    /// Publishes a [`compaction_image`](Self::compaction_image) under the
    /// lease.
    ///
    /// The base goes into a new data file; the head names only that extent,
    /// so the record and byte totals restart there. Once that head is
    /// published and its directory synced, the data files listed before the
    /// new one existed are deleted: nothing the new head reaches is among
    /// them, and a reader still walking them re-reads the head. If the sync
    /// fails they stay, unreachable, for the next compaction.
    ///
    /// `then`, a record planned against the image's state, follows the base
    /// as record 2 in the same publication: a lease publishes once, so a
    /// mutation that had to compact first cannot append afterwards.
    ///
    /// # Errors
    ///
    /// [`Error::ResourceLimit`] when `then` exceeds a per-record cap;
    /// otherwise as [`append`](Self::append). A failure before the rename
    /// leaves the journal as it was; after it, the error says the publication
    /// committed, and the next catch-up follows the compaction.
    pub(super) fn compact(
        &mut self,
        image: CompactionImage,
        then: Option<&OpRecord>,
        lock: &FileLock,
        durability: Durability,
    ) -> Result<()> {
        let CompactionImage {
            header_line,
            mut payload,
        } = image;
        if let Some(record) = then {
            payload.extend(self.encode(&OpRecord {
                seq: 2,
                ..record.clone()
            })?);
        }
        let last = 1 + u64::from(then.is_some());
        let superseded = self.data_files()?;
        // The base starts a data file of its own, created after the listing.
        self.data = None;
        let result = (|| {
            let committed = self.stage_extent_after(Some(&header_line), &payload, last, lock)?;
            lock.assert_current()?;
            self.publish_staged(lock, durability, Some(&committed))?;
            self.adopt_committed(committed);
            Ok(())
        })();
        if result.is_err() {
            self.data = None;
        }
        result?;
        self.remove_superseded(superseded);
        Ok(())
    }

    /// Deletes the data files a just-published compaction superseded, once
    /// its head's directory is synced.
    ///
    /// The deletions need the new head's name on disk first, under either
    /// durability: a power loss that kept them but not the rename would leave
    /// the old head naming files that are gone. The rename has
    /// committed, so a failed sync is not the caller's error (`durable_dir`); it
    /// only keeps the superseded files for the next compaction.
    fn remove_superseded(&self, mut superseded: Vec<OsString>) {
        if self.sync_compacted_head().is_err() {
            return;
        }
        if let Some(tip) = &self.tip {
            superseded.retain(|name| name.to_str() != Some(tip.file.as_str()));
        }
        let directory = super::sibling(&self.path, ".d");
        for name in superseded {
            // Best effort: a file left behind is unreachable, and the next
            // compaction lists it again.
            let _ = fs::remove_file(directory.join(name));
        }
    }

    /// Syncs the directory holding the head a compaction just renamed into
    /// place, before it deletes what that head superseded.
    fn sync_compacted_head(&self) -> io::Result<()> {
        #[cfg(test)]
        if FAIL_COMPACTION_DIR_SYNC.replace(false) {
            return Err(io::Error::other(
                "injected compaction directory sync failure",
            ));
        }
        durable_dir::sync_containing_dir(&self.path)
    }

    /// The data files in the journal's data directory now.
    fn data_files(&self) -> Result<Vec<OsString>> {
        let entries = match fs::read_dir(super::sibling(&self.path, ".d")) {
            Ok(entries) => entries,
            Err(error) if error.kind() == ErrorKind::NotFound => return Ok(Vec::new()),
            Err(error) => return Err(self.io("listing the data files", &error)),
        };
        let mut names = Vec::new();
        for entry in entries {
            let name = entry
                .map_err(|error| self.io("listing the data files", &error))?
                .file_name();
            if name.to_str().is_some_and(|name| name.starts_with("data-")) {
                names.push(name);
            }
        }
        Ok(names)
    }

    /// The committed head belongs to our own rename. A successor may publish
    /// again before our post-rename refresh, so its observed tip must never be
    /// mistaken for the tip whose operations this handle actually applied.
    pub(super) fn adopt_committed(&mut self, committed: Head) {
        if self
            .head
            .as_ref()
            .is_some_and(|observed| observed.tip != committed.tip)
        {
            // A different observed head after our rename proves takeover or
            // uncertain visibility. Seal the writer without undoing its commit.
            self.data = None;
        }
        self.applied = committed.bytes;
        self.ops = committed.ops;
        self.tip = committed.tip;
        self.tip_totals = (committed.ops, committed.bytes);
        self.partial = 0;
    }

    /// Atomically replaces the canonical journal with the staged image.
    fn publish_staged(
        &mut self,
        lock: &FileLock,
        durability: Durability,
        committed: Option<&Head>,
    ) -> Result<()> {
        self.publish_staged_with_observers(
            lock,
            durability,
            committed,
            Self::refresh,
            Self::reconcile,
            Self::canonical_size,
        )
    }

    /// Publishes the shadow suffix in one extent owned by this importer.
    ///
    /// The shadow's back-pointers never escape its private directory. Its
    /// virtual suffix is copied into this writer's data file and only the new
    /// head enters this lease's already-created publication ticket.
    pub(super) fn publish_image_from(
        &mut self,
        image: &Self,
        lock: &FileLock,
        durability: Durability,
    ) -> Result<()> {
        let (image_format, image_prefix) = self.validate_image_source(image)?;
        let result = self.publish_image_suffix(image, image_format, image_prefix, lock, durability);
        if result.is_err() {
            self.data = None;
        }
        result
    }

    fn validate_image_source(&self, image: &Self) -> Result<(u32, u64)> {
        let (Line::Header(source), Line::Header(mut shadow)) = (
            record::decode_limited(self.header_line.as_bytes(), 0, self.limits)?,
            record::decode_limited(image.header_line.as_bytes(), 0, image.limits)?,
        ) else {
            return Err(extent::corrupt("missing source or shadow header"));
        };
        // The shadow migrated to this build's format, which a v6 source keeps
        // until it compacts; the rest of the header is the identity.
        let format = if shadow.format > DEFAULT_FORMAT_VERSION {
            shadow.format
        } else {
            source.format
        };
        shadow.format = source.format;
        if source != shadow {
            return Err(Error::Conflict(
                "shadow journal header does not match the source journal".into(),
            ));
        }
        if image.partial != 0 {
            return Err(Error::Storage(
                "shadow journal has an incomplete trailing record".into(),
            ));
        }
        // The private shadow serializes its header canonically. Its operation
        // prefix is identical, but valid source JSON whitespace can change the
        // header width. Translate only that header width before slicing.
        let prefix = self
            .applied
            .checked_sub(as_u64(self.header_line.len()))
            .and_then(|bytes| bytes.checked_add(as_u64(image.header_line.len())))
            .ok_or_else(|| extent::corrupt("shadow prefix offset overflow"))?;
        if image.applied < prefix || image.ops < self.ops {
            return Err(Error::Conflict(
                "shadow journal does not extend the source journal".into(),
            ));
        }
        Ok((format, prefix))
    }

    fn publish_image_suffix(
        &mut self,
        image: &Self,
        format: u32,
        prefix: u64,
        lock: &FileLock,
        durability: Durability,
    ) -> Result<()> {
        let stream = image.virtual_stream()?;
        let offset = usize::try_from(prefix).map_err(extent::corrupt)?;
        let suffix = stream
            .get(offset..)
            .ok_or_else(|| extent::corrupt("short shadow stream"))?;
        if suffix.is_empty() {
            return Ok(());
        }
        let committed = self.stage_format_extent(suffix, image.ops, format, lock)?;
        lock.assert_current()?;
        self.publish_staged(lock, durability, Some(&committed))?;
        self.adopt_committed(committed);
        Ok(())
    }

    /// Atomically replaces the canonical journal and measures its new size.
    /// A post-rename size-observer failure is recorded but does not turn the
    /// committed publication into a caller-visible write failure.
    #[cfg(test)]
    fn publish_staged_with_size<F>(&mut self, lock: &FileLock, size: F) -> Result<()>
    where
        F: FnOnce(&Self) -> Result<u64>,
    {
        self.publish_staged_with_observers(
            lock,
            Durability::Record,
            None,
            Self::refresh,
            Self::reconcile,
            size,
        )
    }

    /// Atomically replaces the canonical journal and observes the resulting
    /// image. A successful rename is a committed publication. If the first
    /// local refresh fails, one reconciliation attempt is made; if that also
    /// fails, the error explicitly says the commit happened and the caller
    /// must reopen/reconcile before retrying. This avoids treating a committed
    /// record as an ordinary retryable write failure.
    fn publish_staged_with_observers<Refresh, Reconcile, Size>(
        &mut self,
        lock: &FileLock,
        durability: Durability,
        committed: Option<&Head>,
        refresh: Refresh,
        reconcile: Reconcile,
        size: Size,
    ) -> Result<()>
    where
        Refresh: FnOnce(&mut Self) -> Result<()>,
        Reconcile: FnOnce(&mut Self) -> Result<()>,
        Size: FnOnce(&Self) -> Result<u64>,
    {
        if let Err(error) = self.rename_staged_head(lock, committed) {
            self.data = None;
            return Err(error);
        }
        #[cfg(test)]
        PUBLICATIONS.set(PUBLICATIONS.get() + 1);
        if durability == Durability::Record {
            // The rename has already committed. A directory-sync failure can
            // only leave the name less durable after a power loss; it cannot
            // make the publication un-happen, so the post-commit error is
            // deliberately ignored (see durable_dir).
            let _ = durable_dir::sync_containing_dir(&self.path);
        }
        if let Err(refresh_error) = refresh(self)
            && let Err(reconcile_error) = reconcile(self)
        {
            telemetry::record(
                Metric::JournalCanonicalSize,
                Outcome::Failed,
                0,
                OperationId::NONE,
            );
            self.data = None;
            return Err(Error::Storage(format!(
                "journal {}: publication committed but local view is unknown; refresh failed: {refresh_error}; reconciliation failed: {reconcile_error}; reopen before retrying",
                self.path.display()
            )));
        }
        let size = match size(self) {
            Ok(size) => Some(size),
            Err(_error) => {
                telemetry::record(
                    Metric::JournalCanonicalSize,
                    Outcome::Failed,
                    0,
                    OperationId::NONE,
                );
                // The rename already committed the complete head. Keep the
                // mutation successful so a caller does not retry it and
                // mistake an observer-size failure for a failed publication.
                None
            }
        };
        if let Some(size) = size {
            telemetry::record(
                Metric::JournalCanonicalSize,
                Outcome::Ok,
                size,
                OperationId::NONE,
            );
        }
        Ok(())
    }

    /// Publishes the staged head, reconciling a missing-ticket response.
    fn rename_staged_head(&mut self, lock: &FileLock, committed: Option<&Head>) -> Result<()> {
        #[cfg(test)]
        let report_missing = REPORT_RENAMED_HEAD_MISSING.replace(false);
        #[cfg(test)]
        if let Some(hook) = BEFORE_HEAD_RENAME.take() {
            hook();
        }
        let rename = fs::rename(lock.append_ticket_path(), &self.path);
        #[cfg(test)]
        let rename = if rename.is_ok() && report_missing {
            Err(io::Error::from(ErrorKind::NotFound))
        } else {
            rename
        };
        match rename {
            Ok(()) => Ok(()),
            Err(error) if error.kind() == ErrorKind::NotFound => {
                self.reconcile_missing_head(lock, committed)
            }
            Err(error) => Err(self.io("publishing the staged journal", &error)),
        }
    }

    /// Checks whether a missing-ticket response followed our own rename.
    ///
    /// A canonical head equal to the staged one means the rename committed
    /// and only its reply was lost. Otherwise a lease that is no longer
    /// current means a successor unlinked the ticket before the rename, so
    /// nothing committed. With the lease still current, or its state
    /// unreadable, the outcome is unknown.
    fn reconcile_missing_head(&mut self, lock: &FileLock, committed: Option<&Head>) -> Result<()> {
        let Some(expected) = committed else {
            return Err(Error::LeaseLost);
        };
        let verified = Self::refresh(self).is_ok()
            && self.head.as_ref().is_some_and(|observed| {
                observed.tip == expected.tip
                    && observed.ops == expected.ops
                    && observed.bytes == expected.bytes
            });
        if verified {
            Ok(())
        } else if matches!(lock.assert_current(), Err(Error::LeaseLost)) {
            Err(Error::LeaseLost)
        } else {
            Err(Error::OutcomeUncertain(format!(
                "journal {}: head rename reported NotFound and the staged publication could not be verified; reopen before retrying",
                self.path.display()
            )))
        }
    }

    /// Reopens the canonical path after a post-publication observer failure.
    /// Callers use this as the explicit reconciliation step before retrying a
    /// mutation whose rename already committed.
    pub(super) fn reconcile(&mut self) -> Result<()> {
        self.refresh()
    }

    /// Copies the complete committed prefix into an exclusively-created
    /// destination image.
    ///
    /// A torn tail is intentionally excluded: `applied` advances only past
    /// complete records. The caller holds the source generation lease while
    /// copying, so the prefix remains the image that will be published if the
    /// shadow import succeeds.
    pub(super) fn copy_committed_prefix_to(&self, destination: &mut File) -> Result<u64> {
        let stream = self.virtual_stream()?;
        let Line::Header(mut header) =
            record::decode_limited(self.header_line.as_bytes(), 0, self.limits)?
        else {
            return Err(extent::corrupt("missing import header"));
        };
        header.format = 5;
        let header = record::encode_limited(&Line::Header(header), self.limits)?;
        let payload = &stream[self.header_line.len()..];
        destination
            .write_all(&header)
            .and_then(|()| destination.write_all(payload))
            .map_err(|error| self.io("copying import stream", &error))?;
        destination
            .sync_all()
            .map_err(|error| self.io("syncing import stream", &error))?;
        Ok(as_u64(header.len()).saturating_add(as_u64(payload.len())))
    }

    /// Reopens the canonical path, following an atomic replacement by another
    /// writer. Existing offsets remain valid because every replacement keeps
    /// the previously applied prefix byte-for-byte.
    fn refresh(&mut self) -> Result<()> {
        let file = if self.writable {
            OpenOptions::new().read(true).append(true).open(&self.path)
        } else {
            OpenOptions::new().read(true).open(&self.path)
        }
        .map_err(|err| self.io("re-opening the journal", &err))?;
        self.file = file;
        // Every refresh revalidates the header, including unsupported versions.
        let applied = self.applied;
        let ops = self.ops;
        let identity = self.header_line.clone();
        let format = self.format;
        let generation = self.generation;
        let head = self.head.clone();
        let validation = self
            .read_header()
            .and_then(|()| self.header_change(&identity));
        self.applied = applied;
        self.ops = ops;
        let validation =
            validation.and_then(|change| self.follow_header_change(change, identity.len()));
        if validation.is_err() {
            self.restore_refresh_state(identity, format, generation, head, applied, ops);
        }
        validation
    }

    fn header_change(&self, identity: &str) -> Result<Change> {
        if identity.is_empty() || self.header_line == identity {
            Ok(Change::None)
        } else if self.is_migration_of(identity)? {
            Ok(Change::Migration)
        } else if self.is_compaction_of(identity)? {
            Ok(Change::Compaction)
        } else {
            Err(Error::Storage(
                "journal header changed under a reader".into(),
            ))
        }
    }

    fn follow_header_change(&mut self, change: Change, old_header_len: usize) -> Result<()> {
        match change {
            Change::None => Ok(()),
            Change::Migration => self.follow_migration(old_header_len),
            Change::Compaction => {
                self.follow_compaction();
                Ok(())
            }
        }
    }

    fn restore_refresh_state(
        &mut self,
        identity: String,
        format: u32,
        generation: u64,
        head: Option<Head>,
        applied: u64,
        ops: u64,
    ) {
        self.header_line = identity;
        self.format = format;
        self.generation = generation;
        self.head = head;
        self.applied = applied;
        self.ops = ops;
    }

    /// Whether the header just read is `identity` migrated to v6: the same
    /// journal, with only its format raised.
    fn is_migration_of(&self, identity: &str) -> Result<bool> {
        let (Line::Header(mut old), Line::Header(new)) = (
            record::decode_limited(identity.as_bytes(), 0, self.limits)?,
            record::decode_limited(self.header_line.as_bytes(), 0, self.limits)?,
        ) else {
            return Ok(false);
        };
        let raised = new.format > old.format;
        old.format = new.format;
        Ok(raised && (DEFAULT_FORMAT_VERSION..=FORMAT_VERSION).contains(&new.format) && old == new)
    }

    /// Whether the header just read is `identity` compacted: the same journal,
    /// at this build's format, with a higher compaction generation.
    fn is_compaction_of(&self, identity: &str) -> Result<bool> {
        let (Line::Header(mut old), Line::Header(new)) = (
            record::decode_limited(identity.as_bytes(), 0, self.limits)?,
            record::decode_limited(self.header_line.as_bytes(), 0, self.limits)?,
        ) else {
            return Ok(false);
        };
        if !(DEFAULT_FORMAT_VERSION..=FORMAT_VERSION).contains(&new.format)
            || new.format < old.format
            || new.generation() <= old.generation()
        {
            return Ok(false);
        }
        old.format = new.format;
        old.compaction.clone_from(&new.compaction);
        Ok(old == new)
    }

    /// Moves this handle onto a stream a compaction started. Replay
    /// restarts at the base, which replaces the state, so the cursor rewinds
    /// to the header. The data file this handle appended to may have been
    /// collected, so it is sealed.
    fn follow_compaction(&mut self) {
        self.applied = as_u64(self.header_line.len());
        self.ops = 0;
        self.partial = 0;
        self.tip = None;
        self.tip_totals = (0, self.applied);
        self.validated_chain = None;
        self.stream_hash = None;
        self.data = None;
    }

    /// Moves a legacy reader onto the v6 journal a writer migrated it to.
    /// [`migrate`](Self::migrate) keeps every record byte for byte
    /// behind the new header, so the cursor shifts by the header's change in
    /// length and is then validated against the new chain like a snapshot
    /// position.
    fn follow_migration(&mut self, old_header_len: usize) -> Result<()> {
        let (ops, applied) = (self.ops, self.applied);
        let offset = applied
            .checked_sub(as_u64(old_header_len))
            .and_then(|records| records.checked_add(as_u64(self.header_line.len())))
            .ok_or_else(|| extent::corrupt("legacy cursor before its header"))?;
        self.applied = as_u64(self.header_line.len());
        self.ops = 0;
        self.partial = 0;
        self.tip = None;
        self.validated_chain = None;
        self.stream_hash = None;
        if self.resume_v6(ops, offset, None)? {
            Ok(())
        } else {
            Err(extent::corrupt(
                "the migrated journal does not continue this reader's records",
            ))
        }
    }

    /// Flushes everything written so far to the storage device.
    ///
    /// # Errors
    ///
    /// [`Error::Storage`] if the sync fails.
    pub(super) fn sync(&self) -> Result<()> {
        self.file
            .sync_data()
            .map_err(|err| self.io("syncing", &err))
    }

    /// A buffered reader positioned at `offset`.
    fn reader_from(&self, offset: u64) -> Result<BufReader<File>> {
        let mut file = self
            .file
            .try_clone()
            .map_err(|err| self.io("re-opening for reading", &err))?;
        file.seek(SeekFrom::Start(offset))
            .map_err(|err| self.io("seeking", &err))?;
        Ok(BufReader::new(file))
    }

    /// Wraps an I/O failure, naming the file and what was being done.
    fn io(&self, what: &str, err: &io::Error) -> Error {
        Error::Storage(format!("journal {}: {what}: {err}", self.path.display()))
    }
}

#[cfg(test)]
mod tests {
    use super::Log;
    use crate::error::Error;
    use crate::id::StudyId;
    use crate::storage::journal::admission::JournalLimits;
    use crate::storage::journal::test_support;
    use crate::storage::{JournalStorage, Storage};
    use std::io::Write;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::{env, fs, iter, process};

    struct Scratch(PathBuf);

    impl Scratch {
        fn new() -> Self {
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let path = env::temp_dir().join(format!(
                "atune-journal-log-{}-{}",
                process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir(&path).expect("create journal log test directory");
            Self(path)
        }

        fn copy_legacy(&self, name: &str) -> PathBuf {
            let path = self.0.join(name);
            fs::write(
                &path,
                include_bytes!(concat!(
                    env!("CARGO_MANIFEST_DIR"),
                    "/tests/goldens/journal_full_study_v5.jsonl"
                )),
            )
            .expect("write legacy journal fixture");
            path
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            fs::remove_dir_all(&self.0).expect("remove journal log test directory");
        }
    }

    fn legacy_log(path: &Path) -> Log {
        Log::try_new_read_only_with_limits(path, JournalLimits::default())
            .expect("open legacy journal fixture")
    }

    fn legacy_log_with_limits(path: &Path, limits: JournalLimits) -> Log {
        Log::try_new_read_only_with_limits(path, limits).expect("open limited legacy fixture")
    }

    fn stream_hash(bytes: &[u8]) -> u64 {
        super::extent::fnv1a(super::extent::FNV_BASIS, bytes)
    }

    fn generation(path: &Path) -> u64 {
        let canonical = fs::read(path).expect("read journal header");
        let header_end = canonical
            .iter()
            .position(|byte| *byte == b'\n')
            .expect("journal header boundary")
            + 1;
        let header: serde_json::Value =
            serde_json::from_slice(&canonical[..header_end]).expect("decode journal header");
        header["compaction"]["generation"].as_u64().unwrap_or(0)
    }

    fn v6_fixture(scratch: &Scratch, name: &str) -> PathBuf {
        let path = scratch.0.join(name);
        let fixture = include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/goldens/journal_full_study_v5.jsonl"
        ));
        let newline = fixture.iter().position(|byte| *byte == b'\n').unwrap() + 1;
        let mut header: serde_json::Value =
            serde_json::from_slice(&fixture[..newline]).expect("decode legacy fixture header");
        header["format"] = serde_json::json!(7);
        let mut stream = serde_json::to_vec(&header).expect("encode v6 fixture header");
        stream.push(b'\n');
        stream.extend_from_slice(&fixture[newline..]);
        test_support::write_v6(&path, &stream);
        path
    }

    fn rewrite_extent(path: &Path, change: impl FnOnce(&mut serde_json::Value, &mut Vec<u8>)) {
        let mut head = test_support::head(path);
        let data_path = test_support::tip_path(path);
        let data = fs::read(&data_path).expect("read fixture extent");
        let newline = data.iter().position(|byte| *byte == b'\n').unwrap() + 1;
        let mut metadata: serde_json::Value =
            serde_json::from_slice(&data[..newline]).expect("decode fixture extent");
        let mut payload = data[newline..].to_vec();
        change(&mut metadata, &mut payload);
        metadata["payload_len"] = serde_json::json!(payload.len());
        metadata["checksum"] = serde_json::json!(test_support::checksum(&payload));
        let mut encoded = serde_json::to_vec(&metadata).expect("encode fixture extent");
        encoded.push(b'\n');
        encoded.extend_from_slice(&payload);
        head["tip"]["len"] = serde_json::json!(encoded.len());
        fs::write(data_path, encoded).expect("write altered fixture extent");

        let canonical = fs::read(path).expect("read fixture head");
        let header_end = canonical.iter().position(|byte| *byte == b'\n').unwrap() + 1;
        let mut updated = canonical[..header_end].to_vec();
        updated.extend(serde_json::to_vec(&head).expect("encode fixture head"));
        updated.push(b'\n');
        fs::write(path, updated).expect("write altered fixture head");
    }

    fn rewrite_header(path: &Path, change: impl FnOnce(&mut serde_json::Value)) {
        let canonical = fs::read(path).expect("read fixture journal");
        let header_end = canonical
            .iter()
            .position(|byte| *byte == b'\n')
            .expect("journal header boundary")
            + 1;
        let mut header: serde_json::Value =
            serde_json::from_slice(&canonical[..header_end]).expect("decode journal header");
        change(&mut header);
        let mut updated = serde_json::to_vec(&header).expect("encode journal header");
        updated.push(b'\n');
        updated.extend_from_slice(&canonical[header_end..]);
        fs::write(path, updated).expect("write altered journal header");
    }

    fn chain_error(path: &Path) -> String {
        match JournalStorage::try_new_read_only(path) {
            Err(Error::Storage(detail)) => detail,
            other => panic!("corrupt committed extent must be refused: {other:?}"),
        }
    }

    #[test]
    fn legacy_snapshot_resume_accepts_only_an_authoritative_prefix() {
        let scratch = Scratch::new();
        let source = scratch.copy_legacy("source.jsonl");
        let stream = fs::read(&source).expect("read legacy fixture");
        let first_op_end = stream
            .iter()
            .enumerate()
            .skip(stream.iter().position(|byte| *byte == b'\n').unwrap() + 1)
            .find_map(|(index, byte)| (*byte == b'\n').then_some(index + 1))
            .expect("first operation boundary");
        let hash = stream_hash(&stream[..first_op_end]);

        let mut accepted = legacy_log(&source);
        assert!(accepted.resume_at(1, first_op_end as u64, hash).unwrap());
        assert_eq!(accepted.applied(), first_op_end as u64);
        assert_eq!(accepted.ops(), 1);

        let mut wrong_count = legacy_log(&source);
        assert!(!wrong_count.resume_at(0, first_op_end as u64, hash).unwrap());
        let mut wrong_hash = legacy_log(&source);
        assert!(
            !wrong_hash
                .resume_at(1, first_op_end as u64, hash ^ 1)
                .unwrap()
        );
        let mut inside_record = legacy_log(&source);
        assert!(
            !inside_record
                .resume_at(1, (first_op_end - 1) as u64, hash)
                .unwrap()
        );
        let mut past_end = legacy_log(&source);
        assert!(
            !past_end
                .resume_at(1, stream.len() as u64 + 1, hash)
                .unwrap()
        );
    }

    #[test]
    fn legacy_snapshot_resume_rejects_incomplete_or_malformed_lines() {
        let scratch = Scratch::new();
        let source = scratch.copy_legacy("source.jsonl");
        let complete = fs::read(&source).expect("read legacy fixture");
        let first_op_start = complete.iter().position(|byte| *byte == b'\n').unwrap() + 1;
        let first_op_end = complete[first_op_start..]
            .iter()
            .position(|byte| *byte == b'\n')
            .map(|offset| first_op_start + offset + 1)
            .expect("first operation boundary");

        let partial_path = scratch.0.join("partial.jsonl");
        let mut partial = complete[..first_op_end - 1].to_vec();
        partial.extend_from_slice(b"{\"record\":\"op\"");
        let partial_hash = stream_hash(&partial);
        fs::write(&partial_path, partial).expect("write partial journal");
        let partial_len = fs::metadata(&partial_path)
            .expect("inspect partial journal")
            .len();
        assert!(
            !legacy_log(&partial_path)
                .resume_at(1, partial_len, partial_hash)
                .unwrap()
        );

        let blank_partial_path = scratch.0.join("blank-partial.jsonl");
        let mut blank_partial = complete[..first_op_end].to_vec();
        blank_partial.extend_from_slice(b"  \t");
        fs::write(&blank_partial_path, &blank_partial).expect("write partial blank line");
        let blank_partial_hash = stream_hash(&blank_partial);
        assert!(
            !legacy_log(&blank_partial_path)
                .resume_at(1, blank_partial.len() as u64, blank_partial_hash)
                .unwrap()
        );

        let malformed_path = scratch.0.join("malformed.jsonl");
        let mut malformed = complete[..first_op_start].to_vec();
        malformed.extend_from_slice(b"not-json\n");
        let malformed_hash = stream_hash(&malformed);
        fs::write(&malformed_path, malformed).expect("write malformed journal");
        let malformed_len = fs::metadata(&malformed_path)
            .expect("inspect malformed journal")
            .len();
        assert!(
            !legacy_log(&malformed_path)
                .resume_at(1, malformed_len, malformed_hash)
                .unwrap()
        );
    }

    #[test]
    fn legacy_snapshot_resume_counts_blank_lines_without_advancing_ops() {
        let scratch = Scratch::new();
        let path = scratch.copy_legacy("blank-lines.jsonl");
        let mut stream = fs::read(&path).expect("read legacy fixture");
        let first_op_end = stream
            .iter()
            .enumerate()
            .skip(stream.iter().position(|byte| *byte == b'\n').unwrap() + 1)
            .find_map(|(index, byte)| (*byte == b'\n').then_some(index + 1))
            .expect("first operation boundary");
        stream.splice(first_op_end..first_op_end, b" \t\n".iter().copied());
        fs::write(&path, &stream).expect("write blank-line fixture");
        let offset = first_op_end + 3;
        let hash = stream_hash(&stream[..offset]);

        let mut log = legacy_log(&path);
        assert!(log.resume_at(1, offset as u64, hash).unwrap());
        assert_eq!(log.applied(), offset as u64);
        assert_eq!(log.ops(), 1);
    }

    #[test]
    fn legacy_snapshot_inside_over_limit_record_is_rejected_without_decoding_it() {
        let scratch = Scratch::new();
        let path = scratch.copy_legacy("over-limit-prefix.jsonl");
        let stream = fs::read(&path).expect("read legacy fixture");
        let header_end = stream.iter().position(|byte| *byte == b'\n').unwrap() + 1;
        let first_op_end = stream[header_end..]
            .iter()
            .position(|byte| *byte == b'\n')
            .map(|offset| header_end + offset + 1)
            .expect("first operation boundary");
        let second_op_end = stream[first_op_end..]
            .iter()
            .position(|byte| *byte == b'\n')
            .map(|offset| first_op_end + offset + 1)
            .expect("second operation boundary");
        let offset_inside_second = first_op_end + 1;
        assert!(offset_inside_second < second_op_end);

        let limits = JournalLimits {
            records: 1,
            ..JournalLimits::default()
        };
        let accepted_prefix_hash = stream_hash(&stream[..first_op_end]);
        let mut positive_control = legacy_log_with_limits(&path, limits);
        assert!(
            positive_control
                .resume_at(1, first_op_end as u64, accepted_prefix_hash)
                .expect("accept valid bounded prefix")
        );

        let interior_hash = stream_hash(&stream[..offset_inside_second]);
        let mut interior = legacy_log_with_limits(&path, limits);
        assert!(
            !interior
                .resume_at(1, offset_inside_second as u64, interior_hash)
                .expect("reject a snapshot inside the next over-limit record")
        );
    }

    #[test]
    fn legacy_catch_up_reports_each_applied_operation() {
        let scratch = Scratch::new();
        let path = scratch.copy_legacy("catch-up-count.jsonl");
        let mut stream = fs::read(&path).expect("read legacy journal");
        let header_end = stream.iter().position(|byte| *byte == b'\n').unwrap() + 1;
        stream.splice(header_end..header_end, b" \t\n".iter().copied());
        fs::write(&path, stream).expect("insert blank record line");
        let mut log = legacy_log(&path);

        let applied = log
            .catch_up(&mut super::JournalState::default())
            .expect("replay legacy journal");

        assert_eq!(applied, 27, "the fixture contains 27 operations");
        assert_eq!(applied, log.ops());
        let replayed = JournalStorage::try_new_read_only(&path).unwrap();
        assert_eq!(
            replayed.study_config(StudyId::new(0)).unwrap().name(),
            "golden"
        );
    }

    #[test]
    fn malformed_header_errors_report_the_header_start_offset() {
        let scratch = Scratch::new();
        let path = scratch.0.join("malformed-header.jsonl");
        fs::write(&path, b"not-json\n").expect("write malformed header");

        assert!(matches!(
            Log::try_new_read_only_with_limits(&path, JournalLimits::default()),
            Err(Error::Storage(detail)) if detail.contains("byte 0")
        ));
    }

    #[test]
    fn extent_head_rejects_bytes_after_bounded_metadata() {
        let scratch = Scratch::new();
        let path = v6_fixture(&scratch, "trailing-head.atj");
        fs::OpenOptions::new()
            .append(true)
            .open(&path)
            .expect("open fixture head for append")
            .write_all(b"x")
            .expect("append trailing byte");

        assert!(matches!(
            JournalStorage::try_new_read_only(&path),
            Err(Error::Storage(detail)) if detail.contains("bytes after the bounded head")
        ));
    }

    #[test]
    fn extent_chain_rejects_each_inconsistent_boundary_before_replay() {
        let scratch = Scratch::new();

        let wrong_end = v6_fixture(&scratch, "wrong-end.atj");
        rewrite_extent(&wrong_end, |metadata, _payload| {
            let start = metadata["start"].as_u64().unwrap();
            metadata["start"] = serde_json::json!(start + 1);
        });
        assert!(chain_error(&wrong_end).contains("extent chain totals disagree"));

        let before_header = v6_fixture(&scratch, "before-header.atj");
        let header_len = fs::read(&before_header)
            .expect("read v6 fixture")
            .iter()
            .position(|byte| *byte == b'\n')
            .unwrap() as u64
            + 1;
        rewrite_extent(&before_header, |metadata, payload| {
            metadata["start"] = serde_json::json!(0);
            payload.extend(iter::repeat_n(b'\n', usize::try_from(header_len).unwrap()));
        });
        assert!(chain_error(&before_header).contains("extent chain totals disagree"));

        let empty_payload = v6_fixture(&scratch, "empty-payload.atj");
        let header_len = fs::read(&empty_payload)
            .expect("read v6 fixture")
            .iter()
            .position(|byte| *byte == b'\n')
            .unwrap() as u64
            + 1;
        rewrite_extent(&empty_payload, |metadata, payload| {
            metadata["first"] = serde_json::json!(1);
            metadata["last"] = serde_json::json!(1);
            metadata["start"] = serde_json::json!(header_len);
            payload.clear();
        });
        let mut head = test_support::head(&empty_payload);
        head["ops"] = serde_json::json!(1);
        head["bytes"] = serde_json::json!(header_len);
        let canonical = fs::read(&empty_payload).expect("read empty extent head");
        let header_end = canonical.iter().position(|byte| *byte == b'\n').unwrap() + 1;
        let mut updated = canonical[..header_end].to_vec();
        updated.extend(serde_json::to_vec(&head).expect("encode empty extent head"));
        updated.push(b'\n');
        fs::write(&empty_payload, updated).expect("write empty extent head");
        assert!(chain_error(&empty_payload).contains("extent chain totals disagree"));
    }

    #[test]
    fn extent_snapshot_requires_the_op_count_at_a_valid_byte_boundary() {
        let scratch = Scratch::new();
        let path = v6_fixture(&scratch, "snapshot.atj");
        let stream = test_support::virtual_bytes(&path);
        let header_end = stream.iter().position(|byte| *byte == b'\n').unwrap() + 1;
        let first_op_end = stream[header_end..]
            .iter()
            .position(|byte| *byte == b'\n')
            .map(|offset| header_end + offset + 1)
            .expect("first operation boundary");
        let hash = stream_hash(&stream[..first_op_end]);
        let past_end_ops = test_support::head(&path)["ops"].as_u64().unwrap() + 1;
        let header_hash = stream_hash(&stream[..header_end]);
        let mut header_snapshot = legacy_log(&path);
        assert!(
            !header_snapshot
                .resume_at(0, (header_end + 1) as u64, header_hash)
                .expect("reject zero ops away from the header boundary")
        );
        assert!(
            header_snapshot
                .resume_at(0, header_end as u64, header_hash)
                .expect("accept the empty prefix at the header boundary")
        );

        let mut log = legacy_log(&path);

        assert!(
            !log.resume_at(past_end_ops, first_op_end as u64, hash)
                .expect("reject false op count at an exact boundary")
        );
        assert!(
            log.resume_at(1, first_op_end as u64, hash)
                .expect("accept authoritative op count and hash")
        );
    }

    #[test]
    fn extent_catch_up_extends_a_resumed_prefix_hash_and_reuses_validated_chain() {
        let scratch = Scratch::new();
        let path = v6_fixture(&scratch, "resumed-hash.atj");
        let stream = test_support::virtual_bytes(&path);
        let header_end = stream.iter().position(|byte| *byte == b'\n').unwrap() + 1;
        let first_op_end = stream[header_end..]
            .iter()
            .position(|byte| *byte == b'\n')
            .map(|offset| header_end + offset + 1)
            .expect("first operation boundary");
        let expected_hash = stream_hash(&stream);

        let mut resumed = legacy_log(&path);
        let (extent, payload) = resumed.chain(None).unwrap().pop().unwrap();
        let mut resumed_hash = Some(stream_hash(&stream[..first_op_end]));
        super::extend_catch_up_hash(&extent, &payload, first_op_end as u64, &mut resumed_hash)
            .expect("extend the hash from a record boundary inside the extent");
        assert_eq!(resumed_hash, Some(expected_hash));

        let header_end = stream.iter().position(|byte| *byte == b'\n').unwrap() + 1;
        assert!(
            resumed
                .resume_at(0, header_end as u64, stream_hash(&stream[..header_end]))
                .expect("resume at the header boundary")
        );
        assert_eq!(
            resumed
                .catch_up(&mut super::JournalState::default())
                .expect("apply the validated extent after the header"),
            test_support::head(&path)["ops"].as_u64().unwrap()
        );
        assert_eq!(resumed.stream_hash().unwrap(), expected_hash);

        let head = test_support::head(&path);
        let mut at_tip = legacy_log(&path);
        assert!(
            at_tip
                .resume_at(
                    head["ops"].as_u64().unwrap(),
                    head["bytes"].as_u64().unwrap(),
                    expected_hash,
                )
                .expect("resume at the committed tip")
        );
        assert_eq!(
            at_tip
                .catch_up(&mut super::JournalState::default())
                .expect("skip the already validated extent"),
            0
        );
        assert_eq!(at_tip.stream_hash().unwrap(), expected_hash);
        assert_eq!(
            at_tip
                .catch_up(&mut super::JournalState::default())
                .expect("replay an empty chain after the cached chain was consumed"),
            0
        );
    }

    #[test]
    fn extent_snapshot_resume_propagates_same_generation_corruption() {
        // `resume_at` decodes and validates every record before caching this
        // chain. Catch-up's validated-chain fast path therefore skips only
        // records already decoded from the same in-memory payload; decoding
        // them again can add work but cannot expose a different parse error.
        let scratch = Scratch::new();
        let path = v6_fixture(&scratch, "corrupt-snapshot.atj");
        let stream = test_support::virtual_bytes(&path);
        let header_end = stream.iter().position(|byte| *byte == b'\n').unwrap() + 1;
        let first_op_end = stream[header_end..]
            .iter()
            .position(|byte| *byte == b'\n')
            .map(|offset| header_end + offset + 1)
            .expect("first operation boundary");
        let hash = stream_hash(&stream[..first_op_end]);
        let data_path = test_support::tip_path(&path);
        let mut data = fs::read(&data_path).expect("read committed extent");
        let last = data.len() - 1;
        data[last] ^= 1;
        fs::write(data_path, data).expect("corrupt committed payload");

        let mut log = legacy_log(&path);
        assert!(matches!(
            log.resume_at(1, first_op_end as u64, hash),
            Err(Error::Storage(detail))
                if detail.contains("short or corrupt committed extent payload")
        ));
    }

    #[test]
    fn extent_snapshot_after_compaction_is_reported_as_stale() {
        use crate::clock::{Clock, ManualClock};
        use crate::id::WorkerId;
        use std::sync::Arc;

        let scratch = Scratch::new();
        let path = v6_fixture(&scratch, "stale-snapshot.atj");
        let lock_path = scratch.0.join("stale-snapshot.lock");
        let worker = WorkerId::new(10);
        let clock = Arc::new(ManualClock::new(10));
        let clock_ref = Arc::clone(&clock) as Arc<dyn Clock>;
        let lock = super::super::lock::FileLock::acquire(&lock_path, worker, &clock_ref, 0, 1000)
            .expect("acquire journal lease");
        let mut writer = Log::try_new(&path, worker, 10, &lock, super::Durability::Os)
            .expect("open writable fixture");
        let mut state = super::JournalState::default();
        writer
            .catch_up(&mut state)
            .expect("read complete fixture before compaction");
        let image = writer
            .compaction_image(&state, worker, 11, super::record::DEFAULT_FORMAT_VERSION)
            .expect("build compaction image");
        let original_generation = generation(&path);

        let stream = test_support::virtual_bytes(&path);
        let header_end = stream.iter().position(|byte| *byte == b'\n').unwrap() + 1;
        let first_op_end = stream[header_end..]
            .iter()
            .position(|byte| *byte == b'\n')
            .map(|offset| header_end + offset + 1)
            .expect("first operation boundary");
        let hash = stream_hash(&stream[..first_op_end]);
        let data_path = test_support::tip_path(&path);
        let mut data = fs::read(&data_path).expect("read committed extent");
        let last = data.len() - 1;
        data[last] ^= 1;
        fs::write(data_path, data).expect("corrupt committed payload");

        let mut reader = legacy_log(&path);
        super::after_next_resume_error(move || {
            writer
                .compact(image, None, &lock, super::Durability::Os)
                .expect("compact after stale snapshot validation");
        });
        assert!(
            !reader
                .resume_at(1, first_op_end as u64, hash)
                .expect("stale snapshot is rejected after compaction")
        );
        assert_eq!(
            generation(&path),
            original_generation + 1,
            "the stale snapshot case must publish a replacement generation"
        );
        assert_eq!(
            reader
                .catch_up(&mut super::JournalState::default())
                .expect("replay replacement generation"),
            1,
            "replacement base is replayed after the stale snapshot is refused"
        );
    }

    #[test]
    fn extent_catch_up_propagates_same_generation_corruption() {
        // A failed refresh restores the saved generation, so the retry guard's
        // `refresh failed || generation unchanged` is equivalent to `&&` for
        // that branch. Keep the observable same-generation corruption check.
        let scratch = Scratch::new();
        let path = v6_fixture(&scratch, "corrupt-catch-up.atj");
        let data_path = test_support::tip_path(&path);
        let mut data = fs::read(&data_path).expect("read committed extent");
        let last = data.len() - 1;
        data[last] ^= 1;
        fs::write(data_path, data).expect("corrupt committed payload");

        let mut log = legacy_log(&path);
        assert!(matches!(
            log.catch_up(&mut super::JournalState::default()),
            Err(Error::Storage(detail))
                if detail.contains("short or corrupt committed extent payload")
        ));
    }

    #[cfg(unix)]
    #[test]
    fn read_only_catch_up_reopens_a_read_only_head() {
        use std::os::unix::fs::PermissionsExt;

        let scratch = Scratch::new();
        let path = v6_fixture(&scratch, "read-only-head.atj");
        fs::set_permissions(&path, fs::Permissions::from_mode(0o444))
            .expect("make fixture head read-only");

        let append_denied = fs::OpenOptions::new().append(true).open(&path).is_err();

        let mut log = legacy_log(&path);
        let applied = log
            .catch_up(&mut super::JournalState::default())
            .expect("reopen and replay the read-only journal");

        assert!(applied > 0);
        if append_denied {
            assert_eq!(applied, 27, "the fixture contains 27 operations");
        }
    }

    #[cfg(unix)]
    #[test]
    fn writable_catch_up_does_not_downgrade_its_head_handle() {
        use crate::clock::{Clock, ManualClock};
        use crate::id::WorkerId;
        use std::os::unix::fs::PermissionsExt;
        use std::sync::Arc;

        let scratch = Scratch::new();
        let path = scratch.0.join("writable-head.atj");
        let lock_path = scratch.0.join("writable-head.lock");
        let worker = WorkerId::new(9);
        let clock = Arc::new(ManualClock::new(10));
        let clock_ref = Arc::clone(&clock) as Arc<dyn Clock>;
        let lock = super::super::lock::FileLock::acquire(&lock_path, worker, &clock_ref, 0, 1000)
            .expect("acquire journal lease");
        let mut log = Log::try_new(&path, worker, 10, &lock, super::Durability::Os)
            .expect("create writable log");
        fs::set_permissions(&path, fs::Permissions::from_mode(0o444))
            .expect("make current head read-only");

        let append_denied = fs::OpenOptions::new().append(true).open(&path).is_err();
        let caught_up = log.catch_up(&mut super::JournalState::default());
        if append_denied {
            assert!(matches!(
                caught_up,
                Err(Error::Storage(detail)) if detail.contains("re-opening the journal")
            ));
        } else {
            assert_eq!(caught_up.expect("read-only mode is not enforced"), 0);
        }
    }

    #[test]
    fn migrated_log_can_be_used_as_a_complete_image() {
        use crate::clock::{Clock, ManualClock};
        use crate::id::WorkerId;
        use std::sync::Arc;

        let scratch = Scratch::new();
        let source_path = scratch.copy_legacy("migration-source.jsonl");
        let image_path = scratch.copy_legacy("migration-image.jsonl");
        let clock = Arc::new(ManualClock::new(10));
        let clock_ref = Arc::clone(&clock) as Arc<dyn Clock>;
        let worker = WorkerId::new(20);
        let source_lock_path = scratch.0.join("migration-source.lock");
        let source_lock =
            super::super::lock::FileLock::acquire(&source_lock_path, worker, &clock_ref, 0, 1000)
                .expect("acquire source lease");
        let image_lock = super::super::lock::FileLock::acquire(
            &scratch.0.join("migration-image.lock"),
            worker,
            &clock_ref,
            0,
            1000,
        )
        .expect("acquire image lease");
        let source = Log::try_new(
            &source_path,
            worker,
            10,
            &source_lock,
            super::Durability::Os,
        )
        .expect("migrate source");
        let image = Log::try_new(&image_path, worker, 10, &image_lock, super::Durability::Os)
            .expect("migrate image");

        drop(source);
        drop(source_lock);
        let source_lock =
            super::super::lock::FileLock::acquire(&source_lock_path, worker, &clock_ref, 0, 1000)
                .expect("reacquire source lease for image publication");
        let mut source = Log::try_new(
            &source_path,
            worker,
            10,
            &source_lock,
            super::Durability::Os,
        )
        .expect("reopen migrated source");

        source
            .publish_image_from(&image, &source_lock, super::Durability::Os)
            .expect("a completed migration is a publishable journal image");
    }

    #[test]
    fn image_publication_refuses_mismatched_or_incomplete_sources() {
        use crate::clock::{Clock, ManualClock};
        use crate::id::WorkerId;
        use std::sync::Arc;

        let scratch = Scratch::new();
        let clock = Arc::new(ManualClock::new(10));
        let clock_ref = Arc::clone(&clock) as Arc<dyn Clock>;
        let source_path = v6_fixture(&scratch, "source.atj");
        let mismatch_path = v6_fixture(&scratch, "mismatch.atj");
        let incomplete_path = scratch.copy_legacy("incomplete.jsonl");
        fs::OpenOptions::new()
            .append(true)
            .open(&incomplete_path)
            .expect("open shadow fixture")
            .write_all(b"{\"record\":\"op\"")
            .expect("append incomplete shadow record");
        rewrite_header(&mismatch_path, |header| {
            header["created_at_millis"] = serde_json::json!(1_000_001);
        });
        let source_lock_path = scratch.0.join("source.lock");
        let worker = WorkerId::new(7);
        let source_lock =
            super::super::lock::FileLock::acquire(&source_lock_path, worker, &clock_ref, 0, 1000)
                .expect("acquire source lease");
        let mut source = Log::try_new(
            &source_path,
            worker,
            10,
            &source_lock,
            super::Durability::Os,
        )
        .expect("create source log");
        source
            .catch_up(&mut super::JournalState::default())
            .expect("replay source journal");
        let mut mismatched = legacy_log(&mismatch_path);
        mismatched
            .catch_up(&mut super::JournalState::default())
            .expect("replay mismatched shadow");
        assert!(matches!(
            source.publish_image_from(&mismatched, &source_lock, super::Durability::Os),
            Err(Error::Conflict(detail)) if detail.contains("header does not match")
        ));

        let mut incomplete = legacy_log(&incomplete_path);
        incomplete
            .catch_up(&mut super::JournalState::default())
            .expect("replay complete prefix of incomplete shadow");
        assert!(matches!(
            source.publish_image_from(&incomplete, &source_lock, super::Durability::Os),
            Err(Error::Storage(detail))
                if detail.contains("incomplete trailing record")
        ));
    }

    #[test]
    fn image_publication_refuses_a_shadow_that_does_not_extend_the_source() {
        use crate::clock::{Clock, ManualClock};
        use crate::id::WorkerId;
        use std::sync::Arc;

        let scratch = Scratch::new();
        let clock = Arc::new(ManualClock::new(10));
        let clock_ref = Arc::clone(&clock) as Arc<dyn Clock>;
        let source_path = v6_fixture(&scratch, "source.atj");
        let image_path = scratch.copy_legacy("short-shadow.jsonl");
        let mut shorter = fs::read(&image_path).expect("read shadow fixture");
        let header_end = shorter.iter().position(|byte| *byte == b'\n').unwrap() + 1;
        let first_op_end = shorter[header_end..]
            .iter()
            .position(|byte| *byte == b'\n')
            .map(|offset| header_end + offset + 1)
            .expect("first operation boundary");
        shorter.truncate(first_op_end);
        fs::write(&image_path, shorter).expect("truncate shadow to one operation");
        let source_lock_path = scratch.0.join("source.lock");
        let worker = WorkerId::new(8);
        let source_lock =
            super::super::lock::FileLock::acquire(&source_lock_path, worker, &clock_ref, 0, 1000)
                .expect("acquire source lease");
        let mut source = Log::try_new(
            &source_path,
            worker,
            10,
            &source_lock,
            super::Durability::Os,
        )
        .expect("create source log");
        source
            .catch_up(&mut super::JournalState::default())
            .expect("replay source journal");
        let mut image = legacy_log(&image_path);
        image
            .catch_up(&mut super::JournalState::default())
            .expect("replay shorter shadow");
        assert!(matches!(
            source.publish_image_from(&image, &source_lock, super::Durability::Os),
            Err(Error::Conflict(detail))
                if detail.contains("does not extend the source")
        ));
        let unchanged = JournalStorage::try_new_read_only(&source_path).unwrap();
        assert_eq!(unchanged.ops().unwrap(), 27);
        assert_eq!(
            unchanged.study_config(StudyId::new(0)).unwrap().name(),
            "golden"
        );
    }

    #[test]
    fn image_publication_appends_a_real_shadow_suffix() {
        use crate::clock::{Clock, ManualClock};
        use crate::id::WorkerId;
        use std::sync::Arc;

        let scratch = Scratch::new();
        let source_path = scratch.copy_legacy("source-prefix.jsonl");
        let full_path = scratch.copy_legacy("full-shadow.jsonl");
        let mut prefix = fs::read(&source_path).expect("read source fixture");
        let header_end = prefix.iter().position(|byte| *byte == b'\n').unwrap() + 1;
        let first_op_end = prefix[header_end..]
            .iter()
            .position(|byte| *byte == b'\n')
            .map(|offset| header_end + offset + 1)
            .expect("first operation boundary");
        prefix.truncate(first_op_end);
        fs::write(&source_path, prefix).expect("write source prefix");

        let clock = Arc::new(ManualClock::new(10));
        let clock_ref = Arc::clone(&clock) as Arc<dyn Clock>;
        let worker = WorkerId::new(21);
        let lock_path = scratch.0.join("source-prefix.lock");
        let source_lock =
            super::super::lock::FileLock::acquire(&lock_path, worker, &clock_ref, 0, 1000)
                .expect("acquire source lease");
        let source = Log::try_new(
            &source_path,
            worker,
            10,
            &source_lock,
            super::Durability::Os,
        )
        .expect("migrate source prefix");
        let mut image = legacy_log(&full_path);
        image
            .catch_up(&mut super::JournalState::default())
            .expect("replay full shadow");

        drop(source);
        drop(source_lock);
        let source_lock =
            super::super::lock::FileLock::acquire(&lock_path, worker, &clock_ref, 0, 1000)
                .expect("reacquire source lease for publication");
        let mut source = Log::try_new(
            &source_path,
            worker,
            10,
            &source_lock,
            super::Durability::Os,
        )
        .expect("reopen migrated source");
        source
            .publish_image_from(&image, &source_lock, super::Durability::Os)
            .expect("append the shadow suffix");

        let published = JournalStorage::try_new_read_only(&source_path).unwrap();
        assert_eq!(published.ops().unwrap(), 27);
        assert_eq!(
            published.study_config(StudyId::new(0)).unwrap().name(),
            "golden"
        );
    }

    #[test]
    fn a_stale_snapshot_does_not_skip_a_corrupted_extent() {
        use super::super::record::{Op, OpRecord};
        use crate::id::{TrialId, TrialNumber, WorkerId};

        let scratch = Scratch::new();
        let source = scratch.copy_legacy("one-record.jsonl");
        let original = fs::read(&source).expect("read legacy fixture");
        let header_end = original.iter().position(|byte| *byte == b'\n').unwrap() + 1;
        let first_op_end = original[header_end..]
            .iter()
            .position(|byte| *byte == b'\n')
            .map(|offset| header_end + offset + 1)
            .expect("first operation boundary");
        let mut one_record = original[..first_op_end].to_vec();
        let mut header: serde_json::Value =
            serde_json::from_slice(&one_record[..header_end]).expect("decode legacy header");
        header["format"] = serde_json::json!(7);
        let mut encoded_header = serde_json::to_vec(&header).expect("encode v6 header");
        encoded_header.push(b'\n');
        encoded_header.extend_from_slice(&one_record[header_end..]);
        one_record = encoded_header;
        test_support::write_v6(&source, &one_record);

        let mut reader = legacy_log(&source);
        let hash = stream_hash(&one_record);
        let first_head = test_support::head(&source);
        let first_tip = first_head["tip"].clone();
        assert!(
            reader
                .resume_at(1, first_head["bytes"].as_u64().unwrap(), hash)
                .unwrap()
        );

        let second_worker = WorkerId::new(32);
        let second_record = OpRecord {
            seq: 2,
            worker: second_worker,
            at_millis: 11,
            op: Op::CreateTrial {
                study: StudyId::new(0),
                trial: TrialId::new(0),
                number: TrialNumber::new(0),
                template: None,
            },
        };
        let second_payload = reader.encode(&second_record).expect("encode second record");
        test_support::append_committed_records(&source, &second_payload, 1);

        let old_data_path =
            test_support::data_dir(&source).join(first_tip["file"].as_str().unwrap());
        let first_pointer = first_tip;
        let mut old_data = fs::read(&old_data_path).expect("read first extent file");
        let first_offset = usize::try_from(first_pointer["offset"].as_u64().unwrap()).unwrap();
        let first_len = usize::try_from(first_pointer["len"].as_u64().unwrap()).unwrap();
        let first_extent = &mut old_data[first_offset..first_offset + first_len];
        let metadata_end = first_extent.iter().position(|byte| *byte == b'\n').unwrap() + 1;
        let mut metadata: serde_json::Value =
            serde_json::from_slice(&first_extent[..metadata_end]).expect("decode first extent");
        let payload_len = first_extent.len() - metadata_end;
        let mut payload = vec![b' '; payload_len];
        if let Some(last) = payload.last_mut() {
            *last = b'\n';
        }
        metadata["payload_len"] = serde_json::json!(payload.len());
        metadata["checksum"] = serde_json::json!(test_support::checksum(&payload));
        let mut encoded_metadata =
            serde_json::to_vec(&metadata).expect("encode corrupted first extent");
        // Keep the extent's physical width so the following link stays valid.
        assert!(encoded_metadata.len() < metadata_end);
        encoded_metadata.resize(metadata_end - 1, b' ');
        encoded_metadata.push(b'\n');
        let mut rewritten_extent = encoded_metadata;
        rewritten_extent.extend_from_slice(&payload);
        assert_eq!(rewritten_extent.len(), first_extent.len());
        first_extent.copy_from_slice(&rewritten_extent);
        fs::write(&old_data_path, old_data).expect("rewrite first extent payload");

        assert!(matches!(
            reader.catch_up(&mut super::JournalState::default()),
            Err(Error::Storage(detail)) if detail.contains("extent record totals disagree")
        ));
    }

    #[test]
    fn catch_up_replays_the_compacted_base_after_its_old_extent_is_collected() {
        use crate::storage::Cursor;
        use crate::study_data::StudyConfig;
        use std::rc::Rc;

        let scratch = Scratch::new();
        let path = scratch.0.join("compaction-race.atj");
        let options = super::super::JournalOptions::new().snapshot_every(None);
        let writer = Rc::new(
            JournalStorage::try_new_with_options(&path, options.clone())
                .expect("create race journal"),
        );
        let study = writer
            .create_study(StudyConfig::new("catch-up-race"))
            .expect("create study");
        let reader = JournalStorage::try_new_read_only_with_options(&path, options)
            .expect("open read-only reader");
        writer
            .create_trial(study, None)
            .expect("append record before reader refresh");
        let collected = test_support::tip_path(&path);

        let compactor = Rc::clone(&writer);
        super::after_next_refresh(move || {
            compactor.compact().expect("compact after reader refresh");
        });
        let page = reader
            .sync(study, Cursor::BEGIN)
            .expect("reader retries against the compacted base");

        assert!(
            !collected.exists(),
            "the old committed extent was collected"
        );
        assert_eq!(page.deltas.len(), 1);
        assert_eq!(reader.ops().expect("read replayed op count"), 1);
    }

    #[test]
    fn image_publication_rejects_a_shadow_shortened_during_open() {
        use crate::clock::Clock;
        use crate::storage::{AtomicImportStorage, ImportBatch, StudyCatalog};
        use crate::study_data::StudyConfig;
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, Ordering};

        #[derive(Debug)]
        struct RenameShadowClock {
            source: PathBuf,
            renamed: AtomicBool,
        }

        impl Clock for RenameShadowClock {
            fn now_millis(&self) -> u64 {
                if !self.renamed.load(Ordering::SeqCst)
                    && let Some(parent) = self.source.parent()
                    && let Ok(entries) = fs::read_dir(parent)
                {
                    for entry in entries.flatten() {
                        let name = entry.file_name();
                        if !name.to_string_lossy().contains(".import-") {
                            continue;
                        }
                        let shadow = entry.path().join("journal.jsonl");
                        let Ok(contents) = fs::read_to_string(&shadow) else {
                            continue;
                        };
                        let shortened = contents.replace("\"long-source-name\"", "\"x\"");
                        if shortened != contents && fs::write(&shadow, shortened).is_ok() {
                            self.renamed.store(true, Ordering::SeqCst);
                        }
                    }
                }
                10
            }
        }

        let scratch = Scratch::new();
        let path = scratch.0.join("study.jsonl");
        let clock = Arc::new(RenameShadowClock {
            source: path.clone(),
            renamed: AtomicBool::new(false),
        });
        let options =
            super::super::JournalOptions::new().clock(Arc::clone(&clock) as Arc<dyn Clock>);
        let storage =
            JournalStorage::try_new_with_options(&path, options).expect("create source journal");
        storage
            .create_study(StudyConfig::new("long-source-name"))
            .expect("create long-name study");

        assert!(matches!(
            storage.import_batch(&ImportBatch {
                studies: Vec::new(),
                trials: Vec::new(),
            }),
            Err(Error::Conflict(detail)) if detail.contains("does not extend the source")
        ));
        assert!(clock.renamed.load(Ordering::SeqCst));
        assert_eq!(storage.list_studies().unwrap().len(), 1);
        assert_eq!(
            storage.study_config(StudyId::new(0)).unwrap().name(),
            "long-source-name"
        );
    }
}
