//! The append-only file itself: opening, replaying, repairing, appending.

use super::record::{FORMAT_VERSION, Header, Line, OpRecord, decode, encode};
use super::state::JournalState;
use crate::error::{Error, Result};
use crate::id::WorkerId;
use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

/// Widens a byte count. Infallible on every target `atune` builds for; the
/// saturating fallback exists so that no arithmetic on this path can panic.
fn as_u64(count: usize) -> u64 {
    u64::try_from(count).unwrap_or(u64::MAX)
}

/// When the log is made durable.
///
/// Both settings write the record with a single `write(2)` while holding the
/// append lock, so no reader — in this process or another — can ever observe
/// half a record or two records in the wrong order. What they differ on is how
/// much of a *machine* failure the tail survives.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Durability {
    /// `fsync` the log after every record (and before every snapshot rename).
    ///
    /// The default, and the one that makes "the study is what the file says"
    /// literally true: a record that a call returned from is on the disk. Costs
    /// one round trip per mutation — roughly a handful per trial, which is
    /// nothing next to an objective evaluation, and is why this is the default
    /// rather than the fast option.
    #[default]
    Record,
    /// Hand every record to the operating system, `fsync` only at snapshots.
    ///
    /// Other processes (including on NFS, after the server has the write) see
    /// records immediately, and a *process* crash — `kill -9`, a panic, an
    /// objective that aborts — loses nothing. A *machine* crash may lose the
    /// tail written since the last snapshot; replay then resumes from the last
    /// complete record, which is what the recovery path does anyway.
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
    /// truncated away before this process appends — otherwise the next record
    /// would be glued onto the stump.
    partial: u64,
    /// The journal's first line, verbatim, as the journal's identity.
    header_line: String,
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
    pub(super) fn open(path: &Path, worker: WorkerId, now_millis: u64) -> Result<Self> {
        let mut file = OpenOptions::new()
            .read(true)
            .append(true)
            .create(true)
            .open(path)
            .map_err(|err| Error::Storage(format!("journal {}: {err}", path.display())))?;

        let len = file
            .metadata()
            .map_err(|err| Error::Storage(format!("journal {}: {err}", path.display())))?
            .len();
        if len == 0 {
            // Brand new, or created-but-never-written by a worker that died
            // between `create` and the first `write`.
            let line = encode(&Line::Header(Header::current(now_millis, worker)))?;
            file.write_all(&line)
                .and_then(|()| file.sync_data())
                .map_err(|err| {
                    Error::Storage(format!("journal {}: writing header: {err}", path.display()))
                })?;
        }

        let mut log = Self {
            path: path.to_path_buf(),
            file,
            applied: 0,
            ops: 0,
            partial: 0,
            header_line: String::new(),
        };
        log.read_header()?;
        Ok(log)
    }

    /// Opens the journal at `path` **read-only**, for a pure query.
    ///
    /// Unlike [`open`](Self::open) this never creates the file, never writes a
    /// header, and opens without `O_APPEND`, so it works against a study in a
    /// directory the caller cannot write. Only the read paths
    /// ([`catch_up`](Self::catch_up), [`resume_at`](Self::resume_at)) may be used
    /// on the result; [`append`](Self::append), [`repair`](Self::repair) and
    /// [`sync`](Self::sync) would fail on the read-only handle, and a read-only
    /// journal never calls them.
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

    /// `true` if the last catch-up saw a torn trailing record.
    pub(super) const fn has_partial_record(&self) -> bool {
        self.partial > 0
    }

    /// Adopts a snapshot's position, so replay can start from its tail.
    ///
    /// The caller has already checked that the snapshot describes *this*
    /// journal; this only asserts that the offset is inside the file and on a
    /// plausible boundary, because a snapshot that points past the end (a log
    /// that was truncated by hand, say) must fall back to a full replay rather
    /// than skipping records.
    pub(super) fn resume_at(&mut self, ops: u64, byte_offset: u64) -> Result<bool> {
        let len = self.len()?;
        if byte_offset > len || byte_offset < self.applied {
            return Ok(false);
        }
        if byte_offset > 0 {
            let mut file = &self.file;
            file.seek(SeekFrom::Start(byte_offset - 1))
                .map_err(|err| self.io("seeking to the snapshot boundary", &err))?;
            let mut byte = [0_u8; 1];
            file.read_exact(&mut byte)
                .map_err(|err| self.io("reading the snapshot boundary", &err))?;
            if byte[0] != b'\n' {
                return Ok(false);
            }
        }
        self.applied = byte_offset;
        self.ops = ops;
        Ok(true)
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
    /// worker is writing right now) or for [`repair`](Self::repair) (it may be
    /// the stump of a worker that was killed).
    ///
    /// # Errors
    ///
    /// [`Error::Storage`] if the file shrank under us, if a complete record
    /// does not parse, if its sequence number is not the expected one, or if
    /// applying it fails.
    pub(super) fn catch_up(&mut self, state: &mut JournalState) -> Result<u64> {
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

    /// Truncates a torn trailing record away.
    ///
    /// Only ever called with the append lock held, and only after a catch-up:
    /// everything below `applied` is a complete record that has been folded
    /// into the state, so cutting there loses exactly the bytes nobody could
    /// interpret. This is what makes `kill -9` mid-write a non-event.
    ///
    /// # Errors
    ///
    /// [`Error::Storage`] if the file cannot be truncated.
    pub(super) fn repair(&mut self) -> Result<u64> {
        if self.partial == 0 {
            return Ok(0);
        }
        let discarded = self.partial;
        self.file
            .set_len(self.applied)
            .map_err(|err| self.io("truncating a torn record", &err))?;
        if let Err(err) = self.file.sync_data() {
            return Err(self.io("syncing after a repair", &err));
        }
        self.partial = 0;
        Ok(discarded)
    }

    /// Appends one record.
    ///
    /// The caller must hold the append lock and must have caught up first, so
    /// that the record's sequence number really is the next one.
    ///
    /// # Errors
    ///
    /// [`Error::Storage`] if the record cannot be serialized or written. The
    /// state is *not* advanced on failure — the caller applies the op only
    /// after this returns `Ok`, so a failed write leaves memory and file
    /// agreeing with each other.
    pub(super) fn append(&mut self, record: &OpRecord, durability: Durability) -> Result<()> {
        let bytes = encode(&Line::Op(record.clone()))?;
        // One `write_all` of a whole record, under the lock, on a file opened
        // with `O_APPEND`: no interleaving, no partial record for anyone else
        // to read.
        self.file
            .write_all(&bytes)
            .map_err(|err| self.io("appending a record", &err))?;
        if durability == Durability::Record {
            self.file
                .sync_data()
                .map_err(|err| self.io("syncing a record", &err))?;
        }
        self.applied += as_u64(bytes.len());
        self.ops = record.seq;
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
