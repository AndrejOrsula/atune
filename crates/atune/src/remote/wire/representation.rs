use atune_core::id::{StudyId, TrialId};
use atune_core::storage::{Cursor, StudyCreateOutcome, StudyLoadOutcome, SyncPage};
use atune_core::trial::{FrozenTrial, Intermediate, TrialDelta};
use serde::de::{self, Visitor};
use serde::ser::{SerializeSeq, SerializeTuple};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::io::{self, Write};

use super::conversions::{FrozenTrialRepr, TrialDeltaRepr};
use super::{
    DEFAULT_PAGE_BYTES, DEFAULT_PAGE_INTERMEDIATES, DEFAULT_PAGE_TRIALS, MAX_FRAME_BYTES,
    PageToken, Payload,
};
use core::fmt::Formatter;
use core::{fmt, mem};

/// The floor a byte budget is clamped to, so a hostile or clumsy peer cannot
/// ask for pages too small to carry one trial head and make progress.
pub(super) const MIN_PAGE_BYTES: usize = 64 * 1024;

/// Room left inside [`MAX_FRAME_BYTES`] for the envelope a paged body sits in
/// (the `WireResult`/`Payload` tags, the cursor, the chunk bookkeeping).
pub(super) const FRAME_RESERVE: usize = 1024 * 1024;

// =========================================================================
// floats
// =========================================================================

/// An `f64` that survives JSON, non-finite values included.
///
/// Finite values serialize as JSON numbers (`float_roundtrip` makes the parse
/// bit-exact); `NaN`, `inf` and `-inf` become the strings `"NaN"`, `"Infinity"`
/// and `"-Infinity"`. Mirrors the journal's `JsonF64` and the seed protocol's
/// `SafeF64` — both unreachable from here (they are `pub(super)`/private inside
/// `cfg`-gated modules), so the mechanism is re-implemented rather than shared.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct WireF64(pub(crate) f64);

impl WireF64 {
    /// Wraps a slice of raw values for the wire.
    pub(crate) fn wrap_all(values: &[f64]) -> Vec<Self> {
        values.iter().copied().map(Self).collect()
    }

    /// Unwraps a slice that came off the wire.
    pub(crate) fn unwrap_all(values: &[Self]) -> Vec<f64> {
        values.iter().map(|value| value.0).collect()
    }
}

impl Serialize for WireF64 {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        if self.0.is_finite() {
            serializer.serialize_f64(self.0)
        } else if self.0.is_nan() {
            serializer.serialize_str("NaN")
        } else if self.0.is_sign_positive() {
            serializer.serialize_str("Infinity")
        } else {
            serializer.serialize_str("-Infinity")
        }
    }
}

impl<'de> Deserialize<'de> for WireF64 {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        /// Accepts a JSON number or one of the three non-finite spellings.
        struct AnyFloat;

        impl Visitor<'_> for AnyFloat {
            type Value = WireF64;

            fn expecting(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
                formatter.write_str(r#"a number, or "NaN", "Infinity" or "-Infinity""#)
            }

            fn visit_f64<E: de::Error>(self, v: f64) -> Result<WireF64, E> {
                Ok(WireF64(v))
            }

            #[expect(
                clippy::cast_precision_loss,
                reason = "a JSON integer this large is already beyond f64's exact range; reading it \
                          as closely as f64 allows beats refusing it"
            )]
            fn visit_i64<E: de::Error>(self, v: i64) -> Result<WireF64, E> {
                Ok(WireF64(v as f64))
            }

            #[expect(
                clippy::cast_precision_loss,
                reason = "see visit_i64: read as closely as f64 allows"
            )]
            fn visit_u64<E: de::Error>(self, v: u64) -> Result<WireF64, E> {
                Ok(WireF64(v as f64))
            }

            fn visit_str<E: de::Error>(self, v: &str) -> Result<WireF64, E> {
                match v {
                    "NaN" => Ok(WireF64(f64::NAN)),
                    "Infinity" => Ok(WireF64(f64::INFINITY)),
                    "-Infinity" => Ok(WireF64(f64::NEG_INFINITY)),
                    other => Err(E::custom(format!("not a wire float: {other:?}"))),
                }
            }
        }

        deserializer.deserialize_any(AnyFloat)
    }
}

// =========================================================================
// paging
// =========================================================================

/// What a reader is willing to receive in one response.
///
/// The cap alone was never a *lever*: a client that asked for a study denser
/// than the frame limit got an error telling it to use a smaller window it had
/// no way to ask for. These are that window, sent with the request, so the
/// server can size its answer instead of discovering afterwards that it does
/// not fit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[expect(
    clippy::struct_field_names,
    reason = "every field is a maximum and says so; dropping the prefix would leave `trials` and \
              `bytes`, which read as counts of what is present rather than bounds on it"
)]
pub(crate) struct PageLimit {
    /// Trials per `sync` page.
    pub(crate) max_trials: u32,
    /// Intermediate reports per trial chunk.
    pub(crate) max_intermediates: u32,
    /// Encoded-payload accounting budget for the response body.
    pub(crate) max_bytes: u32,
}

impl Default for PageLimit {
    fn default() -> Self {
        Self {
            max_trials: DEFAULT_PAGE_TRIALS,
            max_intermediates: DEFAULT_PAGE_INTERMEDIATES,
            max_bytes: DEFAULT_PAGE_BYTES,
        }
    }
}

impl PageLimit {
    /// The byte budget, clamped into the range the server will honour.
    ///
    /// A peer's number is advisory in both directions: too small and no page
    /// could carry a trial head, too large and the frame cap would reject the
    /// result anyway.
    pub(crate) fn budget(self) -> usize {
        (self.max_bytes as usize).clamp(MIN_PAGE_BYTES, MAX_FRAME_BYTES - FRAME_RESERVE)
    }

    /// The trial bound as a `usize`, with `0` meaning *no bound* exactly as
    /// [`Storage::sync_limited`](atune_core::storage::Storage::sync_limited)
    /// defines it.
    pub(crate) fn trials(self) -> usize {
        self.max_trials as usize
    }

    /// The intermediate bound, never zero: a chunk that carries no report can
    /// never finish a trial, so a peer asking for zero gets one.
    fn intermediates(self) -> usize {
        (self.max_intermediates as usize).max(1)
    }
}

/// A `Write` that allocates nothing and only counts.
///
/// Sizing a payload by serializing it into a `Vec` is exactly the bug this
/// writer exists to prevent, so every budget decision below measures through
/// this instead.
struct CountingWriter {
    bytes: usize,
}

impl Write for CountingWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.bytes = self.bytes.saturating_add(buf.len());
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// The exact serialized length of `value`, without allocating it.
///
/// # Errors
///
/// An [`io::Error`] if serialization fails.
pub(crate) fn encoded_len<T: Serialize>(value: &T) -> io::Result<usize> {
    let mut counter = CountingWriter { bytes: 0 };
    serde_json::to_writer(&mut counter, value).map_err(io::Error::other)?;
    Ok(counter.bytes)
}

/// A borrowed JSON representation of one intermediate report.  It exists for
/// sizing retained sessions without first cloning every report into wire
/// wrappers.  The emitted chunk still owns its selected rows.
struct IntermediateRef<'values> {
    step: u64,
    values: &'values [f64],
}

impl Serialize for IntermediateRef<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut tuple = serializer.serialize_tuple(2)?;
        tuple.serialize_element(&self.step)?;
        tuple.serialize_element(&WireValuesRef(self.values))?;
        tuple.end()
    }
}

struct WireValuesRef<'values>(&'values [f64]);

impl Serialize for WireValuesRef<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut sequence = serializer.serialize_seq(Some(self.0.len()))?;
        for value in self.0 {
            sequence.serialize_element(&WireF64(*value))?;
        }
        sequence.end()
    }
}

/// Exact JSON size of the elements of an intermediates array, with the commas
/// between them and without its brackets (the head's empty array counts those).
fn encoded_len_intermediates(intermediates: &[Intermediate]) -> io::Result<usize> {
    let mut bytes: usize = 0;
    for (index, report) in intermediates.iter().enumerate() {
        bytes = bytes.saturating_add(encoded_len(&IntermediateRef {
            step: report.step,
            values: &report.values,
        })?);
        if index != 0 {
            bytes = bytes.saturating_add(1);
        }
    }
    Ok(bytes)
}

/// Exact JSON size of a full trial representation, measured without cloning
/// its report history.
pub(crate) fn encoded_len_frozen_trial(trial: &FrozenTrial) -> io::Result<usize> {
    let head = FrozenTrialRepr::from_trial_head(trial);
    Ok(encoded_len(&head)?.saturating_add(encoded_len_intermediates(&trial.intermediates)?))
}

/// Exact JSON size of one full sync delta representation, measured without
/// cloning its report history.
pub(crate) fn encoded_len_trial_delta(delta: &TrialDelta) -> io::Result<usize> {
    let head = TrialDeltaRepr {
        seq: delta.seq,
        trial: FrozenTrialRepr::from_trial_head(&delta.trial),
    };
    Ok(encoded_len(&head)?.saturating_add(encoded_len_intermediates(&delta.trial.intermediates)?))
}

/// Exact JSON size of a vector of full sync delta representations, measured
/// without cloning report histories.
pub(crate) fn encoded_len_trial_deltas(deltas: &[TrialDelta]) -> io::Result<usize> {
    let mut bytes = 2_usize; // `[]`
    for (index, delta) in deltas.iter().enumerate() {
        if index != 0 {
            bytes = bytes.saturating_add(1);
        }
        bytes = bytes.saturating_add(encoded_len_trial_delta(delta)?);
    }
    Ok(bytes)
}

/// Structural work performed while making one trial chunk.  These counters
/// describe emitted work, not elapsed time or throughput.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct ChunkWork {
    /// Number of fixed trial heads copied into wire chunks.
    pub(crate) trial_heads_cloned: usize,
    /// Number of report rows inspected from the indexed continuation window.
    pub(crate) report_rows_scanned: usize,
    /// Number of report rows copied into the emitted chunk.
    pub(crate) report_rows_cloned: usize,
    /// Number of sizing serializations performed.
    pub(crate) encoded_components: usize,
}

/// One trial, or as much of it as the budget allowed.
///
/// A trial's unbounded dimension is its intermediate reports, so that is the
/// only field a chunk splits: `trial.intermediates` holds the window starting
/// at `from`, and `total` says how many exist. A reader that has not got them
/// all asks again from where it stopped, so a legal trial is retrievable at
/// any size.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct TrialChunkRepr {
    /// The trial, carrying only this window of intermediates.
    pub(crate) trial: FrozenTrialRepr,
    /// Index of the first intermediate carried.
    pub(crate) from: u64,
    /// How many intermediates the sender holds in total.
    pub(crate) total: u64,
    /// The server-pinned session used for follow-up chunks, if incomplete.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) session: Option<PageToken>,
}

impl TrialChunkRepr {
    /// Whether this chunk carries the trial's last intermediate.
    pub(crate) fn is_complete(&self) -> bool {
        self.next_from() >= self.total
    }

    /// The index a follow-up request must resume from.
    pub(crate) fn next_from(&self) -> u64 {
        self.from
            .saturating_add(self.trial.intermediates.len() as u64)
    }

    /// How many intermediates this chunk actually carries.
    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.trial.intermediates.len()
    }

    /// Whether this chunk carries no intermediates at all.
    pub(crate) fn is_empty(&self) -> bool {
        self.trial.intermediates.is_empty()
    }

    /// The trial being walked, for the reader's own bookkeeping.
    pub(crate) fn trial_id(&self) -> TrialId {
        self.trial.id
    }

    /// Consumes the chunk into its trial head and that trial's intermediates.
    pub(crate) fn split(self) -> (FrozenTrialRepr, Vec<(u64, Vec<WireF64>)>) {
        let mut trial = self.trial;
        let intermediates = mem::take(&mut trial.intermediates);
        (trial, intermediates)
    }
}

/// A `sync` delta whose trial may have been split.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct TrialDeltaChunkRepr {
    /// The delta's sequence number.
    pub(crate) seq: u64,
    /// The trial, whole or windowed.
    pub(crate) chunk: TrialChunkRepr,
}

/// Splits `trial` into the chunk starting at `from` that fits `budget`.
///
/// Every first item must fit the encoded page budget. A page that carries no
/// item cannot advance, but emitting an over-budget item would violate the
/// bound and force the transport to replace the response after sizing. The
/// caller can retry with a larger page budget or handle the typed refusal.
///
/// # Errors
///
/// An [`io::Error`] if measuring the payload fails.
pub(crate) fn chunk_trial(
    trial: &FrozenTrial,
    from: u64,
    limit: PageLimit,
    budget: usize,
) -> io::Result<(TrialChunkRepr, usize)> {
    let mut work = ChunkWork::default();
    chunk_trial_with_work(trial, from, limit, budget, &mut work)
}

/// [`chunk_trial`] with structural work counters for the remote server's
/// diagnostics and deterministic allocation-shape tests.
pub(crate) fn chunk_trial_with_work(
    trial: &FrozenTrial,
    from: u64,
    limit: PageLimit,
    budget: usize,
    work: &mut ChunkWork,
) -> io::Result<(TrialChunkRepr, usize)> {
    let mut repr = FrozenTrialRepr::from_trial_head(trial);
    work.trial_heads_cloned = work.trial_heads_cloned.saturating_add(1);
    // `repr` is now the head — everything whose size the study's shape bounds
    // rather than its history.
    let mut used = encoded_len(&repr)?;
    work.encoded_components = work.encoded_components.saturating_add(1);
    if used > budget {
        return Err(super::framing::page_item_too_large(
            "trial head",
            used,
            budget,
        ));
    }

    let start = usize::try_from(from)
        .unwrap_or(usize::MAX)
        .min(trial.intermediates.len());
    let end = start
        .saturating_add(limit.intermediates())
        .min(trial.intermediates.len());
    let mut window = Vec::with_capacity(end.saturating_sub(start));
    for report in &trial.intermediates[start..end] {
        work.report_rows_scanned = work.report_rows_scanned.saturating_add(1);
        // One separator per entry, so the accounting never undershoots.
        let entry_bytes = encoded_len(&IntermediateRef {
            step: report.step,
            values: &report.values,
        })?
        .saturating_add(1);
        work.encoded_components = work.encoded_components.saturating_add(1);
        if used.saturating_add(entry_bytes) > budget {
            if window.is_empty() {
                return Err(super::framing::page_item_too_large(
                    "trial intermediate",
                    entry_bytes,
                    budget.saturating_sub(used),
                ));
            }
            break;
        }
        used = used.saturating_add(entry_bytes);
        work.report_rows_cloned = work.report_rows_cloned.saturating_add(1);
        window.push((report.step, WireF64::wrap_all(&report.values)));
    }
    repr.intermediates = window;

    Ok((
        TrialChunkRepr {
            trial: repr,
            from,
            total: trial.intermediates.len() as u64,
            session: None,
        },
        used,
    ))
}

/// Turns a bounded [`SyncPage`] into a response body that fits `limit`.
///
/// The page arrives already bounded by trial count; this bounds it by *bytes*,
/// which is the dimension a dense study actually blows. A delta dropped here is
/// simply not covered by the returned cursor, so the reader gets it next time.
///
/// # Errors
///
/// An [`io::Error`] if measuring a payload fails.
#[cfg_attr(
    not(test),
    allow(dead_code, reason = "a test seam; only tests call it")
)]
pub(crate) fn chunk_sync_page(page: SyncPage, limit: PageLimit) -> io::Result<Payload> {
    let budget = limit.budget();
    let mut deltas = Vec::new();
    let mut dropped = false;
    let mut spent = false;
    let mut last = page.cursor;
    let mut used = 0_usize;

    for delta in page.deltas {
        // `spent` is the honest signal: a chunk that had to be truncated used up
        // whatever was left, and comparing bytes alone would miss it by the
        // width of one report — the loop stops just *below* the budget.
        if !deltas.is_empty() && (spent || used >= budget) {
            // Stop before this delta and leave the cursor behind it.
            dropped = true;
            break;
        }
        let seq = delta.seq;
        let (chunk, bytes) = match chunk_trial(&delta.trial, 0, limit, budget) {
            Ok(result) => result,
            Err(error) if !deltas.is_empty() && super::framing::is_page_item_too_large(&error) => {
                dropped = true;
                break;
            }
            Err(error) => return Err(error),
        };
        if !deltas.is_empty() && used.saturating_add(bytes) > budget {
            dropped = true;
            break;
        }
        used = used.saturating_add(bytes);
        spent = !chunk.is_complete();
        last = Cursor::new(seq);
        deltas.push(TrialDeltaChunkRepr { seq, chunk });
    }

    Ok(Payload::Sync {
        deltas,
        // A dropped delta must stay uncovered; otherwise it is lost silently.
        cursor: if dropped { last } else { page.cursor },
        more: page.more || dropped,
        session: None,
    })
}

// =========================================================================
// requests and responses
// =========================================================================

/// Wire-isolated result of an atomic catalog create.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub(crate) enum CatalogCreateOutcomeRepr {
    Created(StudyId),
    Occupied,
}

impl From<StudyCreateOutcome> for CatalogCreateOutcomeRepr {
    fn from(outcome: StudyCreateOutcome) -> Self {
        match outcome {
            StudyCreateOutcome::Created(id) => Self::Created(id),
            StudyCreateOutcome::Occupied => Self::Occupied,
        }
    }
}

impl From<CatalogCreateOutcomeRepr> for StudyCreateOutcome {
    fn from(outcome: CatalogCreateOutcomeRepr) -> Self {
        match outcome {
            CatalogCreateOutcomeRepr::Created(id) => Self::Created(id),
            CatalogCreateOutcomeRepr::Occupied => Self::Occupied,
        }
    }
}

/// Wire-isolated result of a catalog lookup.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub(crate) enum CatalogLoadOutcomeRepr {
    Loaded(StudyId),
    NotFound,
    Conflict,
}

impl From<StudyLoadOutcome> for CatalogLoadOutcomeRepr {
    fn from(outcome: StudyLoadOutcome) -> Self {
        match outcome {
            StudyLoadOutcome::Loaded(id) => Self::Loaded(id),
            StudyLoadOutcome::NotFound => Self::NotFound,
            StudyLoadOutcome::Conflict => Self::Conflict,
        }
    }
}

impl From<CatalogLoadOutcomeRepr> for StudyLoadOutcome {
    fn from(outcome: CatalogLoadOutcomeRepr) -> Self {
        match outcome {
            CatalogLoadOutcomeRepr::Loaded(id) => Self::Loaded(id),
            CatalogLoadOutcomeRepr::NotFound => Self::NotFound,
            CatalogLoadOutcomeRepr::Conflict => Self::Conflict,
        }
    }
}
