use atune_core::id::{StudyId, TrialId};
use atune_core::storage::{Cursor, StudyCreateOutcome, StudyLoadOutcome, SyncPage};
use atune_core::trial::{FrozenTrial, Intermediate, TrialDelta};
use serde::ser::{SerializeSeq, SerializeTuple};
use serde::{Deserialize, Serialize, Serializer};
use std::io::{self, Write};

use super::conversions::{FrozenTrialRepr, TrialDeltaRepr};
use super::{
    DEFAULT_PAGE_BYTES, DEFAULT_PAGE_INTERMEDIATES, DEFAULT_PAGE_TRIALS, MAX_FRAME_BYTES,
    PageToken, Payload,
};
use core::mem;

/// The floor a byte budget is clamped to, so a hostile or clumsy peer cannot
/// ask for pages too small to carry one trial head and make progress.
pub(super) const MIN_PAGE_BYTES: usize = 64 * 1024;

/// Room left inside [`MAX_FRAME_BYTES`] for the envelope a paged body sits in
/// (the `WireResult`/`Payload` tags, the cursor, the chunk bookkeeping).
pub(super) const FRAME_RESERVE: usize = 1024 * 1024;

// =========================================================================
// floats
// =========================================================================

/// An `f64` that survives JSON, non-finite values included: finite values
/// are JSON numbers (`float_roundtrip` makes the parse bit-exact), and `NaN`,
/// `inf` and `-inf` are the strings `"NaN"`, `"Infinity"` and `"-Infinity"`.
/// The wire uses `atune_core`'s codec, which the journal, staged imports and
/// replicate fans share, so the encodings cannot drift apart.
pub(crate) use atune_core::storage::SafeF64 as WireF64;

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
        if let Some(cursor) =
            append_sync_delta(&delta, limit, budget, &mut deltas, &mut used, &mut spent)?
        {
            last = cursor;
        } else {
            dropped = true;
            break;
        }
    }

    Ok(Payload::Sync {
        deltas,
        // A dropped delta must stay uncovered; otherwise it is lost silently.
        cursor: if dropped { last } else { page.cursor },
        more: page.more || dropped,
        session: None,
    })
}

/// Adds one delta when its chunk fits, returning the new cursor; `None` leaves
/// the delta uncovered so the caller can return a progressing partial page.
fn append_sync_delta(
    delta: &TrialDelta,
    limit: PageLimit,
    budget: usize,
    deltas: &mut Vec<TrialDeltaChunkRepr>,
    used: &mut usize,
    spent: &mut bool,
) -> io::Result<Option<Cursor>> {
    if !deltas.is_empty() && (*spent || *used >= budget) {
        return Ok(None);
    }
    let seq = delta.seq;
    // Stop before this delta and leave the cursor behind it.
    let Some((chunk, bytes)) = try_sync_chunk(delta, limit, budget, !deltas.is_empty())? else {
        return Ok(None);
    };
    if !deltas.is_empty() && used.saturating_add(bytes) > budget {
        return Ok(None);
    }
    *used = used.saturating_add(bytes);
    *spent = !chunk.is_complete();
    deltas.push(TrialDeltaChunkRepr { seq, chunk });
    Ok(Some(Cursor::new(seq)))
}

fn try_sync_chunk(
    delta: &TrialDelta,
    limit: PageLimit,
    budget: usize,
    has_previous: bool,
) -> io::Result<Option<(TrialChunkRepr, usize)>> {
    match chunk_trial(&delta.trial, 0, limit, budget) {
        Ok((chunk, bytes)) => Ok(Some((chunk, bytes))),
        Err(error) if has_previous && super::framing::is_page_item_too_large(&error) => Ok(None),
        Err(error) => Err(error),
    }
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

#[cfg(test)]
mod tests {
    use super::{
        MIN_PAGE_BYTES, PageLimit, Payload, append_sync_delta, chunk_sync_page, chunk_trial,
        try_sync_chunk,
    };
    use atune_core::id::{StudyId, TrialId, TrialNumber};
    use atune_core::storage::{Cursor, SyncPage};
    use atune_core::trial::{FrozenTrial, Intermediate, TrialDelta};

    fn delta(seq: u64, report_count: u64) -> TrialDelta {
        let mut trial =
            FrozenTrial::new(TrialId::new(seq), TrialNumber::new(seq), StudyId::new(1), 0);
        trial.intermediates = (0..report_count)
            .map(|step| Intermediate {
                step,
                values: vec![0.5],
            })
            .collect();
        TrialDelta::new(seq, trial)
    }

    #[test]
    fn sync_packet_starts_at_zero_and_keeps_the_backend_cursor_when_complete() {
        let page = SyncPage {
            deltas: vec![delta(7, 2)],
            cursor: Cursor::new(9),
            more: false,
        };
        let payload = chunk_sync_page(page, PageLimit::default()).expect("page must chunk");
        let Payload::Sync {
            deltas,
            cursor,
            more,
            ..
        } = payload
        else {
            panic!("expected sync packet");
        };

        assert_eq!(deltas.len(), 1);
        assert_eq!(deltas[0].seq, 7);
        assert_eq!(deltas[0].chunk.from, 0);
        assert_eq!(deltas[0].chunk.trial.intermediates[0].0, 0);
        assert!(deltas[0].chunk.is_complete());
        assert_eq!(cursor.get(), 9);
        assert!(!more);
    }

    #[test]
    fn sync_packet_does_not_advance_past_an_unfitted_delta() {
        let mut large_head = delta(20, 0);
        large_head.trial.user_attrs.insert(
            "large".to_owned(),
            serde_json::Value::String("x".repeat(MIN_PAGE_BYTES)),
        );
        let page = SyncPage {
            deltas: vec![delta(10, 0), large_head],
            cursor: Cursor::new(20),
            more: false,
        };
        let payload = chunk_sync_page(
            page,
            PageLimit {
                max_bytes: u32::try_from(MIN_PAGE_BYTES).expect("page minimum fits a wire integer"),
                ..PageLimit::default()
            },
        )
        .expect("a later oversized delta should leave a partial packet");
        let Payload::Sync {
            deltas,
            cursor,
            more,
            ..
        } = payload
        else {
            panic!("expected sync packet");
        };

        assert_eq!(deltas.len(), 1);
        assert_eq!(deltas[0].seq, 10);
        assert_eq!(cursor.get(), 10);
        assert!(more);
    }

    #[test]
    fn sync_packet_leaves_a_delta_uncovered_when_combined_bytes_exceed_budget() {
        let mut first = delta(1, 0);
        first.trial.user_attrs.insert(
            "large".to_owned(),
            serde_json::Value::String("x".repeat(MIN_PAGE_BYTES / 2 + 1024)),
        );
        let mut second = delta(2, 0);
        second.trial.user_attrs.insert(
            "large".to_owned(),
            serde_json::Value::String("x".repeat(MIN_PAGE_BYTES / 2 + 1024)),
        );
        let page = SyncPage {
            deltas: vec![first, second],
            cursor: Cursor::new(2),
            more: false,
        };

        let payload = chunk_sync_page(
            page,
            PageLimit {
                max_bytes: u32::try_from(MIN_PAGE_BYTES).expect("page minimum fits a wire integer"),
                ..PageLimit::default()
            },
        )
        .expect("individually fitting deltas should produce a partial packet");
        let Payload::Sync {
            deltas,
            cursor,
            more,
            ..
        } = payload
        else {
            panic!("expected sync packet");
        };

        assert_eq!(deltas.len(), 1);
        assert_eq!(deltas[0].seq, 1);
        assert_eq!(cursor.get(), 1);
        assert!(more);
    }

    #[test]
    fn a_first_oversized_sync_delta_is_an_error() {
        let mut oversized = delta(1, 0);
        oversized.trial.user_attrs.insert(
            "large".to_owned(),
            serde_json::Value::String("x".repeat(MIN_PAGE_BYTES)),
        );

        let result = try_sync_chunk(&oversized, PageLimit::default(), MIN_PAGE_BYTES, false);
        assert!(
            result
                .expect_err("the first oversized item must fail closed")
                .to_string()
                .contains("page budget"),
        );
    }

    #[test]
    fn a_first_chunk_may_be_emitted_even_when_prior_state_is_spent() {
        let first = delta(1, 0);
        let mut chunks = Vec::new();
        let mut used = 0;
        let mut spent = true;

        let cursor = append_sync_delta(
            &first,
            PageLimit::default(),
            MIN_PAGE_BYTES,
            &mut chunks,
            &mut used,
            &mut spent,
        )
        .expect("first item should not be rejected by empty packet state");

        assert_eq!(cursor.expect("first item should be emitted").get(), 1);
        assert_eq!(chunks.len(), 1);
    }

    #[test]
    fn an_incomplete_chunk_spends_the_packet_and_blocks_later_deltas() {
        let limit = PageLimit {
            max_intermediates: 1,
            ..PageLimit::default()
        };
        let first = delta(1, 2);
        let second = delta(2, 0);
        let mut chunks = Vec::new();
        let mut used = 0;
        let mut spent = false;

        assert!(
            append_sync_delta(
                &first,
                limit,
                MIN_PAGE_BYTES,
                &mut chunks,
                &mut used,
                &mut spent,
            )
            .unwrap()
            .is_some()
        );
        assert!(spent, "a partial first chunk spends the packet");
        assert!(
            append_sync_delta(
                &second,
                limit,
                MIN_PAGE_BYTES,
                &mut chunks,
                &mut used,
                &mut spent,
            )
            .unwrap()
            .is_none()
        );
        assert_eq!(chunks.len(), 1);
    }

    #[test]
    fn deltas_that_exactly_fill_the_packet_budget_are_both_kept() {
        let limit = PageLimit::default();
        let first = delta(1, 0);
        let second = delta(2, 0);
        let (_, first_bytes) = chunk_trial(&first.trial, 0, limit, MIN_PAGE_BYTES).unwrap();
        let (_, second_bytes) = chunk_trial(&second.trial, 0, limit, MIN_PAGE_BYTES).unwrap();
        let budget = first_bytes + second_bytes;
        let mut chunks = Vec::new();
        let mut used = 0;
        let mut spent = false;

        for item in [&first, &second] {
            assert!(
                append_sync_delta(item, limit, budget, &mut chunks, &mut used, &mut spent,)
                    .unwrap()
                    .is_some()
            );
        }

        assert_eq!(used, budget);
        assert_eq!(chunks.len(), 2);
    }

    #[test]
    fn a_page_item_too_large_after_a_previous_delta_is_left_for_retry() {
        let mut oversized = delta(2, 0);
        oversized.trial.user_attrs.insert(
            "large".to_owned(),
            serde_json::Value::String("x".repeat(MIN_PAGE_BYTES)),
        );

        assert!(
            try_sync_chunk(&oversized, PageLimit::default(), MIN_PAGE_BYTES, true)
                .expect("oversized later item should be omitted")
                .is_none()
        );
    }
}
