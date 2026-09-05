//! The JSONL file itself: opening, replaying and generation-bound publishing.

use super::durable_dir;
use super::lock::FileLock;
use super::record::{FORMAT_VERSION, Header, Line, OpRecord, decode, encode};
use super::state::JournalState;
use crate::error::{Error, Result};
use crate::id::WorkerId;
use crate::telemetry::{Metric, OperationId, Outcome, record};
use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, ErrorKind, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

/// Widens a byte count. Infallible on every target `atune` builds for; the
/// saturating fallback exists so that no arithmetic on this path can panic.
fn as_u64(count: usize) -> u64 {
    u64::try_from(count).unwrap_or(u64::MAX)
}

/// When the log asks the filesystem to make a publication durable.
///
/// Both settings stage a complete JSONL image, call `sync_data` on that image,
/// and publish it with one atomic `rename`, so no reader — in this process or
/// another — can ever observe a half-written record or a stale-generation
/// append. `Record` additionally syncs the containing directory after the
/// rename where the platform exposes that operation. Neither setting can
/// promise power-loss behavior for an arbitrary filesystem or NFS mount.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Durability {
    /// Sync the staged image after every record and request a containing-
    /// directory sync after every publication.
    ///
    /// The default. Each mutation still stages the complete current image, so
    /// its I/O grows with the image size; see the journal durability
    /// documentation and size metrics. The directory sync is a best-effort
    /// publication-durability request: arbitrary filesystems and NFS mounts
    /// may not provide a power-loss guarantee.
    #[default]
    Record,
    /// Leave publication metadata durability to the operating system.
    ///
    /// The generation-bound copy-on-write protocol still syncs every staged
    /// image before its atomic rename: without that, a machine crash could
    /// expose a torn prefix rather than lose only a tail. It does not request
    /// a containing-directory sync after the journal rename, so the name's
    /// power-loss durability remains filesystem policy. Snapshots retain their
    /// own atomic, synced cache publication.
    Os,
}

/// The journal file, plus where replay has got to.
#[derive(Debug)]
pub(super) struct Log {
    /// The journal path, for error messages and re-opening.
    path: PathBuf,
    /// Opened for reading and appending.
    file: File,
    /// Bytes read *and applied*. Always a record boundary.
    applied: u64,
    /// The sequence number of the last applied record; `0` = header only.
    ops: u64,
    /// Bytes of an incomplete trailing record observed by the last catch-up.
    ///
    /// A worker killed mid-`write` leaves one. It is never applied, and it is
    /// excluded from the next staged image — otherwise the next record would
    /// be glued onto the stump.
    partial: u64,
    /// The journal's first line, verbatim, as the journal's identity.
    header_line: String,
    /// Whether this handle may reopen the journal for append.
    writable: bool,
}

impl Log {
    /// Opens (creating if necessary) the journal at `path`.
    ///
    /// The caller must already hold the append lock: creating the file and
    /// writing its header is a two-step operation that two workers must not
    /// interleave.
    ///
    /// # Errors
    ///
    /// [`Error::Storage`] if the file cannot be opened or created, if its
    /// first line is not a journal header, or if that header declares a format
    /// version this build does not understand.
    pub(super) fn open(
        path: &Path,
        worker: WorkerId,
        now_millis: u64,
        lock: &FileLock,
        durability: Durability,
    ) -> Result<Self> {
        let file = OpenOptions::new()
            .read(true)
            .append(true)
            .create(true)
            .open(path)
            .map_err(|err| Error::Storage(format!("journal {}: {err}", path.display())))?;

        let len = file
            .metadata()
            .map_err(|err| Error::Storage(format!("journal {}: {err}", path.display())))?
            .len();
        let mut log = Self {
            path: path.to_path_buf(),
            file,
            applied: 0,
            ops: 0,
            partial: 0,
            header_line: String::new(),
            writable: true,
        };
        if len == 0 {
            // Brand new, or created-but-never-written by a worker that died
            // between `create` and the first `write`. Publish the header
            // through the same generation-bound ticket as ordinary records.
            let line = encode(&Line::Header(Header::current(now_millis, worker)))?;
            log.stage_bytes(&line, lock, durability)?;
            lock.assert_current()?;
            log.publish_staged(lock, durability)?;
        }
        log.read_header()?;
        Ok(log)
    }

    /// Opens the journal at `path` **read-only**, for a pure query.
    ///
    /// Unlike [`open`](Self::open) this never creates the file, never writes a
    /// header, and opens without `O_APPEND`, so it works against a study in a
    /// directory the caller cannot write. Only the read paths
    /// ([`catch_up`](Self::catch_up), [`resume_at`](Self::resume_at)) may be used
    /// on the result; [`append`](Self::append) and [`sync`](Self::sync) would
    /// fail on the read-only handle, and a read-only journal never calls them.
    ///
    /// # Errors
    ///
    /// [`Error::Storage`] if the file does not exist or cannot be read, if its
    /// first line is not a journal header, or if that header declares a format
    /// version this build does not understand.
    pub(super) fn open_read_only(path: &Path) -> Result<Self> {
        let file = OpenOptions::new()
            .read(true)
            .open(path)
            .map_err(|err| Error::Storage(format!("journal {}: {err}", path.display())))?;

        let mut log = Self {
            path: path.to_path_buf(),
            file,
            applied: 0,
            ops: 0,
            partial: 0,
            header_line: String::new(),
            writable: false,
        };
        log.read_header()?;
        Ok(log)
    }

    /// Reads and validates the first line, leaving `applied` just past it.
    fn read_header(&mut self) -> Result<()> {
        let mut reader = self.reader_from(0)?;
        let mut bytes = Vec::new();
        let read = reader
            .read_until(b'\n', &mut bytes)
            .map_err(|err| self.io("reading the header", &err))?;
        if read == 0 || !bytes.ends_with(b"\n") {
            return Err(Error::Storage(format!(
                "journal {}: the header record is missing or incomplete",
                self.path.display()
            )));
        }
        match decode(&bytes, 0)? {
            Line::Header(header) => {
                if header.format > FORMAT_VERSION {
                    return Err(Error::Storage(format!(
                        "journal {}: format version {} was written by a newer atune ({}); this \
                         build understands up to {FORMAT_VERSION}",
                        self.path.display(),
                        header.format,
                        header.atune
                    )));
                }
                self.applied = as_u64(read);
                self.header_line = String::from_utf8_lossy(&bytes).into_owned();
                Ok(())
            }
            Line::Op(_) => Err(Error::Storage(format!(
                "journal {}: the first line is an op, not a header",
                self.path.display()
            ))),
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

    /// Adopts a snapshot's position, so replay can start from its tail.
    ///
    /// The caller has already checked that the snapshot describes *this*
    /// journal. The position is accepted only after the authoritative prefix
    /// has confirmed both its framing and op sequence, because a newline
    /// boundary alone does not establish the snapshot's op count.
    pub(super) fn resume_at(&mut self, ops: u64, byte_offset: u64) -> Result<bool> {
        self.refresh()?;
        let len = self.len()?;
        if byte_offset > len || byte_offset < self.applied {
            return Ok(false);
        }
        let Some(authoritative_ops) = self.authoritative_ops_at(byte_offset)? else {
            return Ok(false);
        };
        if authoritative_ops != ops {
            return Ok(false);
        }
        self.applied = byte_offset;
        self.ops = ops;
        Ok(true)
    }

    /// Counts and validates the authoritative op prefix ending at `offset`.
    ///
    /// This deliberately does not apply records to state: a valid snapshot
    /// still skips that expensive work and replays only its tail. It does read
    /// the prefix to establish that the metadata pair is real, rather than
    /// trusting a stale op count merely because the offset follows a newline.
    /// Blank lines are valid framing and do not advance the op count.
    fn authoritative_ops_at(&self, offset: u64) -> Result<Option<u64>> {
        let mut reader = self.reader_from(self.applied)?;
        let mut applied = self.applied;
        let mut ops = 0_u64;

        while applied < offset {
            let mut bytes = Vec::new();
            let read = reader
                .read_until(b'\n', &mut bytes)
                .map_err(|err| self.io("reading the snapshot prefix", &err))?;
            if read == 0 {
                return Ok(None);
            }
            let read = as_u64(read);
            let Some(next) = applied.checked_add(read) else {
                return Err(Error::Storage(
                    "journal: snapshot prefix offset overflowed".to_owned(),
                ));
            };
            if next > offset || !bytes.ends_with(b"\n") {
                return Ok(None);
            }
            if bytes.iter().all(u8::is_ascii_whitespace) {
                applied = next;
                continue;
            }

            let Ok(line) = decode(&bytes, applied) else {
                return Ok(None);
            };
            match line {
                Line::Op(record) => {
                    let expected = ops.checked_add(1).ok_or_else(|| {
                        Error::Storage("journal: record sequence overflowed".to_owned())
                    })?;
                    if record.seq != expected {
                        return Ok(None);
                    }
                    ops = expected;
                }
                Line::Header(_) => return Ok(None),
            }
            applied = next;
        }

        Ok((applied == offset).then_some(ops))
    }

    /// The file's current length.
    pub(super) fn len(&self) -> Result<u64> {
        self.file
            .metadata()
            .map(|meta| meta.len())
            .map_err(|err| self.io("reading the length", &err))
    }

    /// Applies every complete record that has appeared since the last call.
    ///
    /// This is how a worker learns what the other workers did: nothing is
    /// cached across the call except the byte offset, and the offset only ever
    /// advances past records that were **complete** — a trailing fragment is
    /// left for the next round (it may be the beginning of a record another
    /// worker is writing right now) or excluded from the next complete-image
    /// publish (it may be the stump of a worker that was killed).
    ///
    /// # Errors
    ///
    /// [`Error::Storage`] if the file shrank under us, if a complete record
    /// does not parse, if its sequence number is not the expected one, or if
    /// applying it fails.
    pub(super) fn catch_up(&mut self, state: &mut JournalState) -> Result<u64> {
        // A writer publishes by replacing the inode. Reopen before every
        // catch-up so handles created before that replacement follow the
        // canonical path rather than retaining an old file descriptor.
        self.refresh()?;
        let len = self.len()?;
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
        let mut applied = self.applied;
        let mut ops = self.ops;
        let mut partial = 0;
        let mut count = 0_u64;
        loop {
            let mut bytes = Vec::new();
            let read = reader
                .read_until(b'\n', &mut bytes)
                .map_err(|err| self.io("reading the tail", &err))?;
            if read == 0 {
                break;
            }
            if !bytes.ends_with(b"\n") {
                // The tail of a record that is still being written, or the
                // stump of a worker that died mid-write. Either way: not ours
                // to apply.
                partial = as_u64(read);
                break;
            }
            if bytes.iter().all(u8::is_ascii_whitespace) {
                // A blank line costs nothing to skip and makes a hand-edited
                // file forgiving.
                applied += as_u64(read);
                continue;
            }
            match decode(&bytes, applied)? {
                Line::Op(record) => {
                    let expected = ops.checked_add(1).ok_or_else(|| {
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
                    state.apply(&record.op, record.at_millis, record.worker)?;
                    ops = expected;
                    count += 1;
                }
                Line::Header(_) => {
                    return Err(Error::Storage(format!(
                        "journal {}: a second header record at byte {applied}",
                        self.path.display()
                    )));
                }
            }
            applied += as_u64(read);
        }

        self.applied = applied;
        self.ops = ops;
        self.partial = partial;
        Ok(count)
    }

    /// Appends one record.
    ///
    /// The caller must hold the append lock and must have caught up first, so
    /// that the record's sequence number really is the next one. The complete
    /// prefix through the last applied record and the new line are staged in
    /// the lease's pre-created ticket. After the final lease check, the only
    /// mutation of the canonical path is an atomic `rename` of that ticket.
    ///
    /// # Errors
    ///
    /// [`Error::Storage`] if the record cannot be serialized or written. A
    /// failure before `rename` leaves memory and file agreeing. A refresh that
    /// fails after `rename` is retried once as reconciliation; if both refresh
    /// attempts fail, the returned error says publication committed and the
    /// caller must reopen before retrying.
    pub(super) fn append(
        &mut self,
        record: &OpRecord,
        durability: Durability,
        lock: &FileLock,
    ) -> Result<()> {
        let bytes = encode(&Line::Op(record.clone()))?;
        self.stage_bytes(&bytes, lock, durability)?;
        // The ticket was created before the lease was published. If takeover
        // wins after this check, the breaker unlinks that ticket and the
        // rename below fails; it cannot fall through to a successor ticket.
        lock.assert_current()?;
        self.publish_staged(lock, durability)?;
        self.applied += as_u64(bytes.len());
        self.ops = record.seq;
        self.partial = 0;
        Ok(())
    }

    /// Stages an append in the current lease's pre-created ticket.
    #[cfg(test)]
    pub(super) fn stage_append(
        &mut self,
        record: &OpRecord,
        durability: Durability,
        lock: &FileLock,
    ) -> Result<()> {
        let bytes = encode(&Line::Op(record.clone()))?;
        self.stage_bytes(&bytes, lock, durability)
    }

    /// Attempts the atomic publication of a staged append.
    ///
    /// This is split out for the deterministic takeover regression: it is the
    /// exact operation that must fail when a successor has already removed the
    /// stale generation's ticket.
    #[cfg(test)]
    pub(super) fn publish_append(&mut self, lock: &FileLock) -> Result<()> {
        self.publish_staged(lock, Durability::Record)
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
        self.publish_staged_with_observers(lock, Durability::Record, refresh, reconcile, size)
    }

    /// Copies the complete applied prefix and appends one staged suffix.
    /// `partial` is intentionally excluded, so torn-tail repair and record
    /// publication happen in one generation-bound rename.
    fn stage_bytes(&self, suffix: &[u8], lock: &FileLock, durability: Durability) -> Result<()> {
        let mut ticket = OpenOptions::new()
            .read(true)
            .write(true)
            .truncate(true)
            .open(lock.append_ticket_path())
            .map_err(|err| {
                if err.kind() == ErrorKind::NotFound {
                    Error::LeaseLost
                } else {
                    self.io("opening the append ticket", &err)
                }
            })?;
        let mut prefix = self.reader_from(0)?.take(self.applied);
        let copied = std::io::copy(&mut prefix, &mut ticket)
            .map_err(|err| self.io("staging the journal prefix", &err))?;
        if copied != self.applied {
            return Err(Error::Storage(format!(
                "journal {}: staging stopped at {copied} of {} bytes",
                self.path.display(),
                self.applied
            )));
        }
        ticket
            .write_all(suffix)
            .map_err(|err| self.io("staging a record", &err))?;
        // The published object is a complete replacement image, not one
        // append-only tail. It must be synced before rename under either
        // public durability setting; otherwise a machine crash could expose a
        // torn prefix rather than merely lose the final record. `Record` also
        // syncs the containing directory after the rename.
        let _ = durability;
        ticket
            .sync_data()
            .map_err(|err| self.io("syncing a staged record", &err))?;
        record(
            Metric::JournalBytesStaged,
            Outcome::Ok,
            copied.saturating_add(as_u64(suffix.len())),
            OperationId::NONE,
        );
        Ok(())
    }

    /// Atomically replaces the canonical journal with the staged image.
    fn publish_staged(&mut self, lock: &FileLock, durability: Durability) -> Result<()> {
        self.publish_staged_with_observers(
            lock,
            durability,
            Self::refresh,
            Self::reconcile,
            Self::len,
        )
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
        refresh: Refresh,
        reconcile: Reconcile,
        size: Size,
    ) -> Result<()>
    where
        Refresh: FnOnce(&mut Self) -> Result<()>,
        Reconcile: FnOnce(&mut Self) -> Result<()>,
        Size: FnOnce(&Self) -> Result<u64>,
    {
        std::fs::rename(lock.append_ticket_path(), &self.path).map_err(|err| {
            if err.kind() == ErrorKind::NotFound {
                Error::LeaseLost
            } else {
                self.io("publishing the staged journal", &err)
            }
        })?;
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
            record(
                Metric::JournalCanonicalSize,
                Outcome::Failed,
                0,
                OperationId::NONE,
            );
            return Err(Error::Storage(format!(
                "journal {}: publication committed but local view is unknown; refresh failed: {refresh_error}; reconciliation failed: {reconcile_error}; reopen before retrying",
                self.path.display()
            )));
        }
        let size = match size(self) {
            Ok(size) => Some(size),
            Err(_error) => {
                record(
                    Metric::JournalCanonicalSize,
                    Outcome::Failed,
                    0,
                    OperationId::NONE,
                );
                // The rename already committed the complete image. Keep the
                // mutation successful so a caller does not retry it and
                // mistake an observer-size failure for a failed publication.
                None
            }
        };
        if let Some(size) = size {
            record(
                Metric::JournalCanonicalSize,
                Outcome::Ok,
                size,
                OperationId::NONE,
            );
        }
        Ok(())
    }

    /// Reopens the canonical path after a post-publication observer failure.
    /// Callers use this as the explicit reconciliation step before retrying a
    /// mutation whose rename already committed.
    pub(super) fn reconcile(&mut self) -> Result<()> {
        self.refresh()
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
        Ok(())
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
    fn io(&self, what: &str, err: &std::io::Error) -> Error {
        Error::Storage(format!("journal {}: {what}: {err}", self.path.display()))
    }
}
