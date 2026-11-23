//! Finalization outbox rows: their column encoding, insertion and update, and
//! the bounded page reader that never decodes more payload than a page can
//! return.

use super::{capability, encode, lifecycle};
use atune_core::error::{Error, Result};
use atune_core::id::{StudyId, TrialId, WorkerId};
use atune_core::storage::{
    OutboxCursor, OutboxEffectIntent, OutboxEffectKey, OutboxKey, OutboxPage, OutboxPageItem,
    OutboxPageRequest, OutboxPhase, OutboxRecord, TerminalOutcome, lifecycle as core_lifecycle,
};
use atune_core::trial::TrialState;
use rusqlite::{Connection, OptionalExtension};
use std::ops::Deref;

pub(super) fn outbox_phase_text(phase: OutboxPhase) -> &'static str {
    match phase {
        OutboxPhase::Initial => "initial",
        OutboxPhase::Sampler => "sampler",
        OutboxPhase::Scheduler => "scheduler",
        OutboxPhase::Resume => "resume",
        OutboxPhase::Effects => "effects",
        OutboxPhase::Done => "done",
    }
}

pub(super) fn outbox_phase_from_text(raw: &str) -> Result<OutboxPhase> {
    match raw {
        "initial" => Ok(OutboxPhase::Initial),
        "sampler" => Ok(OutboxPhase::Sampler),
        "scheduler" => Ok(OutboxPhase::Scheduler),
        "resume" => Ok(OutboxPhase::Resume),
        "effects" => Ok(OutboxPhase::Effects),
        "done" => Ok(OutboxPhase::Done),
        _ => Err(Error::Storage(format!(
            "sqlite: unknown outbox phase {raw:?}"
        ))),
    }
}

pub(super) fn outbox_record<C: Deref<Target = Connection>>(
    tx: &C,
    key: OutboxKey,
) -> Result<Option<OutboxRecord>> {
    let row: Option<(String, String, String, String)> = tx
        .query_row(
            "SELECT phase, terminal, intent, completed_effects
             FROM outbox
             WHERE trial = ?1 AND worker = ?2 AND epoch = ?3",
            rusqlite::params![
                encode::to_i64(key.trial_id().get()),
                encode::to_i64(key.worker().get()),
                encode::to_i64(key.epoch()),
            ],
            |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?)),
        )
        .optional()
        .map_err(|err| encode::sql("reading a finalization outbox", &err))?;
    let Some((phase, terminal, intent, completed_effects)) = row else {
        return Ok(None);
    };
    Ok(Some(decode_outbox_record(
        key,
        &phase,
        &terminal,
        &intent,
        &completed_effects,
    )?))
}

/// `SQLite` v8 extends the legacy terminal grammar without changing the shared
/// serializer used by older journal and remote formats. Bits preserve every
/// float, including signed zero and non-finite objectives, in JSON.
#[derive(serde::Serialize, serde::Deserialize)]
enum StoredTerminal {
    Complete(Vec<f64>),
    Pruned,
    PrunedWithValueBits(Vec<u64>),
    Failed(String),
}

fn decode_terminal(raw: &str) -> Result<TerminalOutcome> {
    let stored = encode::from_json("a finalization terminal outcome", raw)?;
    Ok(match stored {
        StoredTerminal::Complete(values) => TerminalOutcome::Complete(values),
        StoredTerminal::Pruned => TerminalOutcome::Pruned(None),
        StoredTerminal::PrunedWithValueBits(bits) => {
            TerminalOutcome::Pruned(Some(bits.into_iter().map(f64::from_bits).collect()))
        }
        StoredTerminal::Failed(reason) => TerminalOutcome::Failed(reason),
    })
}

fn encode_terminal(terminal: &TerminalOutcome) -> Result<String> {
    if let TerminalOutcome::Pruned(Some(values)) = terminal {
        let stored = StoredTerminal::PrunedWithValueBits(
            values.iter().map(|value| value.to_bits()).collect(),
        );
        encode::to_json("a finalization terminal outcome", &stored)
    } else {
        encode::to_json("a finalization terminal outcome", terminal)
    }
}

pub(super) fn decode_outbox_record(
    key: OutboxKey,
    phase: &str,
    terminal: &str,
    intent: &str,
    completed_effects: &str,
) -> Result<OutboxRecord> {
    Ok(OutboxRecord {
        key,
        phase: outbox_phase_from_text(phase)?,
        terminal: decode_terminal(terminal)?,
        intent: encode::from_json("a finalization intent", intent)?,
        completed_effects: encode::from_json("completed finalization effects", completed_effects)?,
    })
}

/// The metadata selected for one bounded outbox candidate.
///
/// Payload contents stay out of this query on purpose.  `SQLite` can therefore
/// select one ordered key and its byte lengths before this backend admits and
/// decodes the payload.
#[derive(Debug)]
pub(super) struct OutboxPageCandidate {
    pub(super) key: OutboxKey,
    pub(super) terminal_seq: u64,
    pub(super) state: TrialState,
    pub(super) phase: String,
    pub(super) terminal_bytes: usize,
    pub(super) intent_bytes: usize,
    pub(super) completed_effects_bytes: usize,
}

pub(super) type OutboxPageRow = (i64, i64, i64, i64, String, String, i64, i64, i64);
type OutboxPageIdentity = (i64, i64, i64);
type OutboxPageState = (i64, String, String);
type OutboxPageLengths = (i64, i64, i64);

/// Converts a `SQLite` BLOB length while retaining a useful backend error.
pub(super) fn outbox_payload_len(raw: i64, column: &str) -> Result<usize> {
    usize::try_from(raw).map_err(|_| {
        Error::Storage(format!(
            "sqlite: outbox {column} payload length {raw} does not fit in usize"
        ))
    })
}

/// Selects the least ordered outbox candidate after `after`.
///
/// The `LIMIT 1` is important: a page does not first materialize all outbox
/// rows and then trim them.  The three payload lengths are measured as UTF-8
/// bytes (`CAST(... AS BLOB)`), not characters, before any JSON decoding.
pub(super) fn next_outbox_page_candidate<C: Deref<Target = Connection>>(
    tx: &C,
    study: StudyId,
    horizon: u64,
    after: Option<(u64, OutboxKey)>,
) -> Result<Option<OutboxPageCandidate>> {
    let Some(row) = query_outbox_page_row(tx, study, horizon, after)? else {
        return Ok(None);
    };
    Ok(Some(decode_outbox_page_row(row)?))
}

fn query_outbox_page_row<C: Deref<Target = Connection>>(
    tx: &C,
    study: StudyId,
    horizon: u64,
    after: Option<(u64, OutboxKey)>,
) -> Result<Option<OutboxPageRow>> {
    let after_position = after.map(|(position, _)| encode::seq_bound(position));
    let after_key = after.map(|(_, key)| key);
    let (after_trial, after_worker, after_epoch) = outbox_cursor_key(after_key);
    tx.query_row(
        "SELECT o.trial, o.worker, o.epoch, t.seq, t.state, o.phase,
                    length(CAST(o.terminal AS BLOB)),
                    length(CAST(o.intent AS BLOB)),
                    length(CAST(o.completed_effects AS BLOB))
             FROM outbox AS o
             JOIN trial AS t ON t.id = o.trial
             WHERE t.study = ?1
               AND t.seq <= ?2
               AND (
                    ?3 IS NULL
                    OR t.seq > ?3
                    OR (t.seq = ?3 AND (
                        o.trial > ?4
                        OR (o.trial = ?4 AND (
                            o.worker > ?5
                            OR (o.worker = ?5 AND o.epoch > ?6)
                        ))
                    ))
               )
             ORDER BY t.seq ASC, o.trial ASC, o.worker ASC, o.epoch ASC
             LIMIT 1",
        rusqlite::params![
            encode::to_i64(study.get()),
            encode::seq_bound(horizon),
            after_position,
            after_trial,
            after_worker,
            after_epoch,
        ],
        outbox_page_columns,
    )
    .optional()
    .map_err(|err| encode::sql("reading a bounded finalization outbox candidate", &err))
}

fn outbox_page_columns(row: &rusqlite::Row<'_>) -> rusqlite::Result<OutboxPageRow> {
    let (trial, worker, epoch) = outbox_page_identity(row)?;
    let (seq, state, phase) = outbox_page_state(row)?;
    let (terminal, intent, effects) = outbox_page_lengths(row)?;
    Ok((
        trial, worker, epoch, seq, state, phase, terminal, intent, effects,
    ))
}

fn outbox_page_identity(row: &rusqlite::Row<'_>) -> rusqlite::Result<OutboxPageIdentity> {
    Ok((row.get(0)?, row.get(1)?, row.get(2)?))
}

fn outbox_page_state(row: &rusqlite::Row<'_>) -> rusqlite::Result<OutboxPageState> {
    Ok((row.get(3)?, row.get(4)?, row.get(5)?))
}

fn outbox_page_lengths(row: &rusqlite::Row<'_>) -> rusqlite::Result<OutboxPageLengths> {
    Ok((row.get(6)?, row.get(7)?, row.get(8)?))
}

fn outbox_cursor_key(key: Option<OutboxKey>) -> (i64, i64, i64) {
    (
        key.map_or(0, |key| encode::to_i64(key.trial_id().get())),
        key.map_or(0, |key| encode::to_i64(key.worker().get())),
        key.map_or(0, |key| encode::to_i64(key.epoch())),
    )
}

fn decode_outbox_page_row(row: OutboxPageRow) -> Result<OutboxPageCandidate> {
    let (
        trial,
        worker,
        epoch,
        terminal_seq,
        state,
        phase,
        terminal_bytes,
        intent_bytes,
        completed_effects_bytes,
    ) = row;
    Ok(OutboxPageCandidate {
        key: OutboxKey::new(
            TrialId::new(encode::to_u64(trial)),
            WorkerId::new(encode::to_u64(worker)),
            encode::to_u64(epoch),
        ),
        terminal_seq: encode::to_u64(terminal_seq),
        state: encode::state_from_text(&state)?,
        phase,
        terminal_bytes: outbox_payload_len(terminal_bytes, "terminal")?,
        intent_bytes: outbox_payload_len(intent_bytes, "intent")?,
        completed_effects_bytes: outbox_payload_len(completed_effects_bytes, "completed effects")?,
    })
}

/// Computes a conservative serialized `OutboxRecord` length from stored JSON.
///
/// `SQLite` stores each nested value in the same compact JSON representation
/// that the record serializer emits.  Whitespace or another accepted JSON
/// spelling only makes the stored byte length larger, so this remains an
/// upper bound while avoiding a payload decode or temporary full encoding.
pub(super) fn outbox_candidate_encoded_len(candidate: &OutboxPageCandidate) -> Result<usize> {
    let phase = outbox_phase_from_text(&candidate.phase)?;
    let key_bytes = serde_json::to_vec(&candidate.key)
        .map_err(|err| Error::Storage(format!("sqlite: serializing an outbox key: {err}")))?
        .len();
    let phase_bytes = serde_json::to_vec(&phase)
        .map_err(|err| Error::Storage(format!("sqlite: serializing an outbox phase: {err}")))?
        .len();
    let fixed_bytes = b"{\"key\":".len()
        + b",\"terminal\":".len()
        + b",\"phase\":".len()
        + b",\"intent\":".len()
        + b",\"completed_effects\":".len()
        + 1; // closing `}`
    key_bytes
        .checked_add(phase_bytes)
        .and_then(|bytes| bytes.checked_add(candidate.terminal_bytes))
        .and_then(|bytes| bytes.checked_add(candidate.intent_bytes))
        .and_then(|bytes| bytes.checked_add(candidate.completed_effects_bytes))
        .and_then(|bytes| bytes.checked_add(fixed_bytes))
        .ok_or_else(|| Error::ResourceLimit {
            resource: "outbox page bytes".into(),
            limit: usize::MAX,
        })
}

/// Captures and validates the horizon/anchor for one bounded page request.
pub(super) fn outbox_page_horizon<C: Deref<Target = Connection>>(
    tx: &C,
    request: &OutboxPageRequest,
) -> Result<u64> {
    let study = capability::study_row(tx, request.study())?;
    let Some(cursor) = request.after() else {
        return Ok(study.seq);
    };
    validate_outbox_page_cursor(tx, request, cursor, study.seq)
}

fn validate_outbox_page_cursor<C: Deref<Target = Connection>>(
    tx: &C,
    request: &OutboxPageRequest,
    cursor: OutboxCursor,
    study_seq: u64,
) -> Result<u64> {
    validate_outbox_cursor_bounds(request, cursor, study_seq)?;
    let record = outbox_record(tx, cursor.key())?.ok_or_else(|| {
        Error::Conflict("sqlite outbox page cursor anchor is no longer present".into())
    })?;
    let (raw_study, raw_seq, raw_state) = read_outbox_cursor_anchor(tx, cursor)?;
    validate_outbox_anchor_study(request, raw_study)?;
    let anchor_state = encode::state_from_text(&raw_state)?;
    validate_outbox_anchor_sequence(cursor, raw_seq)?;
    validate_outbox_anchor_terminal(cursor, &record, anchor_state)?;
    Ok(cursor.horizon())
}

fn validate_outbox_cursor_bounds(
    request: &OutboxPageRequest,
    cursor: OutboxCursor,
    study_seq: u64,
) -> Result<()> {
    if cursor.study() != request.study() {
        return Err(Error::Conflict(
            "sqlite outbox page cursor belongs to another study".into(),
        ));
    }
    if cursor.horizon() > study_seq {
        return Err(Error::Conflict(
            "sqlite outbox page cursor is beyond the current study history".into(),
        ));
    }
    Ok(())
}

fn read_outbox_cursor_anchor<C: Deref<Target = Connection>>(
    tx: &C,
    cursor: OutboxCursor,
) -> Result<(i64, i64, String)> {
    let anchor: Option<(i64, i64, String)> = tx
        .query_row(
            "SELECT study, seq, state FROM trial WHERE id = ?1",
            [encode::to_i64(cursor.key().trial_id().get())],
            |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
        )
        .optional()
        .map_err(|err| encode::sql("reading an outbox page cursor anchor", &err))?;
    let Some((anchor_study, anchor_seq, anchor_state)) = anchor else {
        return Err(Error::Conflict(
            "sqlite outbox page cursor anchor trial is no longer present".into(),
        ));
    };
    Ok((anchor_study, anchor_seq, anchor_state))
}

fn validate_outbox_anchor_study(request: &OutboxPageRequest, raw_study: i64) -> Result<()> {
    let anchor_study = StudyId::new(encode::to_u64(raw_study));
    if anchor_study != request.study() {
        return Err(Error::Conflict(
            "sqlite outbox page cursor anchor belongs to another study".into(),
        ));
    }
    Ok(())
}

fn validate_outbox_anchor_sequence(cursor: OutboxCursor, raw_seq: i64) -> Result<()> {
    let anchor_seq = encode::to_u64(raw_seq);
    if anchor_seq != cursor.position() || anchor_seq > cursor.horizon() {
        return Err(Error::Conflict(
            "sqlite outbox page cursor anchor has an incompatible terminal sequence".into(),
        ));
    }
    Ok(())
}

fn validate_outbox_anchor_terminal(
    cursor: OutboxCursor,
    record: &OutboxRecord,
    anchor_state: TrialState,
) -> Result<()> {
    if !anchor_state.is_finished() {
        return Err(Error::Conflict(
            "sqlite outbox page cursor anchor trial is not terminal".into(),
        ));
    }
    core_lifecycle::validate_outbox_terminal("sqlite outbox", cursor.key(), record, anchor_state)?;
    Ok(())
}

/// Ends a bounded page that has more records after its last item.
fn continued_page(
    items: Vec<OutboxPageItem>,
    horizon: u64,
    missing_cursor: &str,
) -> Result<OutboxPage> {
    let cursor = items
        .last()
        .map(|item| item.cursor)
        .ok_or_else(|| Error::Storage(missing_cursor.to_owned()))?;
    Ok(OutboxPage::new(
        items,
        Some(cursor),
        horizon,
        /* more */ true,
    ))
}

/// Rejects a selected candidate that breaks the page's ordering or terminal
/// invariants.
fn check_page_candidate(
    candidate: &OutboxPageCandidate,
    horizon: u64,
    after: Option<(u64, OutboxKey)>,
) -> Result<()> {
    if candidate.terminal_seq > horizon {
        return Err(Error::Conflict(format!(
            "sqlite outbox page candidate {}:{} is beyond history horizon {horizon}",
            candidate.key.trial_id(),
            candidate.key.epoch()
        )));
    }
    if after.is_some_and(|after| (candidate.terminal_seq, candidate.key) <= after) {
        return Err(Error::Conflict(
            "sqlite outbox page selector returned a non-progressing candidate".into(),
        ));
    }
    if !candidate.state.is_finished() {
        return Err(Error::Conflict(format!(
            "sqlite outbox {}:{} belongs to nonterminal trial {}",
            candidate.key.trial_id(),
            candidate.key.epoch(),
            candidate.key.trial_id()
        )));
    }
    Ok(())
}

/// What the page does with the next candidate under its record and byte bounds.
enum PageStep {
    /// The page ends before the candidate; the text reports a missing cursor.
    End(&'static str),
    /// The candidate fits; the page then holds this many encoded bytes.
    Admit(usize),
}

/// The page built so far, as the next candidate sees it.
struct PageState {
    /// The page's fixed history horizon.
    horizon: u64,
    /// The position and key of the last listed record, if any.
    after: Option<(u64, OutboxKey)>,
    /// How many records the page holds.
    len: usize,
    /// How many encoded bytes the page holds.
    encoded_bytes: usize,
}

/// Checks the next candidate, then applies the page's record and byte bounds.
fn page_step(
    request: &OutboxPageRequest,
    page: &PageState,
    candidate: &OutboxPageCandidate,
) -> Result<PageStep> {
    check_page_candidate(candidate, page.horizon, page.after)?;
    let (page_len, encoded_bytes) = (page.len, page.encoded_bytes);
    if page_len >= request.max_records() {
        return Ok(PageStep::End(
            "sqlite outbox page reached its record bound without a cursor",
        ));
    }
    let max_bytes = request.max_bytes();
    let encoded = outbox_candidate_encoded_len(candidate)?;
    if encoded > max_bytes {
        if page_len == 0 {
            return Err(Error::ResourceLimit {
                resource: "outbox record bytes".into(),
                limit: max_bytes,
            });
        }
        return Ok(PageStep::End(
            "sqlite outbox oversized candidate lost its predecessor",
        ));
    }
    if encoded > max_bytes - encoded_bytes {
        return Ok(PageStep::End(
            "sqlite outbox page byte bound stopped before its first record",
        ));
    }
    // The bound above keeps the sum within `max_bytes`, so it cannot overflow.
    Ok(PageStep::Admit(encoded_bytes + encoded))
}

/// Loads a listed candidate's record and checks it against its terminal trial.
fn page_record<C: Deref<Target = Connection>>(
    tx: &C,
    candidate: &OutboxPageCandidate,
) -> Result<OutboxRecord> {
    let record = outbox_record(tx, candidate.key)?.ok_or_else(|| {
        Error::Storage(format!(
            "sqlite: outbox {:?} disappeared during bounded listing",
            candidate.key
        ))
    })?;
    core_lifecycle::validate_outbox_terminal(
        "sqlite outbox",
        candidate.key,
        &record,
        candidate.state,
    )?;
    Ok(record)
}

/// Reads one bounded `SQLite` outbox page inside one read transaction.
pub(super) fn list_outbox_page_tx<C: Deref<Target = Connection>>(
    tx: &C,
    request: &OutboxPageRequest,
) -> Result<OutboxPage> {
    request.validate()?;
    let horizon = outbox_page_horizon(tx, request)?;
    let mut after = request
        .after()
        .map(|cursor| (cursor.position(), cursor.key()));
    let mut items = Vec::new();
    let mut encoded_bytes = 0_usize;

    loop {
        let Some(candidate) = next_outbox_page_candidate(tx, request.study(), horizon, after)?
        else {
            return Ok(OutboxPage::new(items, None, horizon, /* more */ false));
        };
        let page = PageState {
            horizon,
            after,
            len: items.len(),
            encoded_bytes,
        };
        encoded_bytes = match page_step(request, &page, &candidate)? {
            PageStep::End(missing_cursor) => {
                return continued_page(items, horizon, missing_cursor);
            }
            PageStep::Admit(total) => total,
        };
        let record = page_record(tx, &candidate)?;
        let cursor = OutboxCursor::new(
            request.study(),
            horizon,
            candidate.terminal_seq,
            candidate.key,
        );
        after = Some((candidate.terminal_seq, candidate.key));
        items.push(OutboxPageItem::new(cursor, record));
    }
}

pub(super) fn outbox_payload(record: &OutboxRecord) -> Result<(String, String, String)> {
    Ok((
        encode_terminal(&record.terminal)?,
        encode::to_json("a finalization intent", &record.intent)?,
        encode::to_json("completed finalization effects", &record.completed_effects)?,
    ))
}

pub(super) fn insert_outbox<C: Deref<Target = Connection>>(
    tx: &C,
    record: &OutboxRecord,
) -> Result<()> {
    let (terminal, intent, completed_effects) = outbox_payload(record)?;
    tx.execute(
        "INSERT INTO outbox
            (trial, worker, epoch, phase, terminal, intent, completed_effects)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
        rusqlite::params![
            encode::to_i64(record.key.trial_id().get()),
            encode::to_i64(record.key.worker().get()),
            encode::to_i64(record.key.epoch()),
            outbox_phase_text(record.phase),
            terminal,
            intent,
            completed_effects,
        ],
    )
    .map_err(|err| encode::sql("creating a finalization outbox", &err))?;
    Ok(())
}

pub(super) fn update_outbox<C: Deref<Target = Connection>>(
    tx: &C,
    record: &OutboxRecord,
) -> Result<()> {
    let (terminal, intent, completed_effects) = outbox_payload(record)?;
    let changed = tx
        .execute(
            "UPDATE outbox SET phase = ?1, terminal = ?2, intent = ?3,
                    completed_effects = ?4
             WHERE trial = ?5 AND worker = ?6 AND epoch = ?7",
            rusqlite::params![
                outbox_phase_text(record.phase),
                terminal,
                intent,
                completed_effects,
                encode::to_i64(record.key.trial_id().get()),
                encode::to_i64(record.key.worker().get()),
                encode::to_i64(record.key.epoch()),
            ],
        )
        .map_err(|err| encode::sql("updating a finalization outbox", &err))?;
    if changed == 0 {
        return Err(Error::NotFound(format!(
            "outbox {}:{}:{}",
            record.key.trial_id(),
            record.key.worker(),
            record.key.epoch()
        )));
    }
    Ok(())
}

pub(super) fn missing_outbox<C: Deref<Target = Connection>>(
    tx: &C,
    key: OutboxKey,
) -> Result<Error> {
    if lifecycle::lifecycle_row(tx, key.trial_id())?.is_some_and(|row| row.epoch > key.epoch()) {
        return Ok(Error::LeaseLost);
    }
    let known: Option<i64> = tx
        .query_row(
            "SELECT id FROM trial WHERE id = ?1",
            [encode::to_i64(key.trial_id().get())],
            |row| row.get(0),
        )
        .optional()
        .map_err(|err| encode::sql("checking a missing finalization outbox", &err))?;
    Ok(if known.is_some() {
        Error::NotFound(format!(
            "outbox {}:{}:{}",
            key.trial_id(),
            key.worker(),
            key.epoch()
        ))
    } else {
        encode::no_trial(key.trial_id())
    })
}

pub(super) fn find_effect(
    record: &OutboxRecord,
    key: OutboxEffectKey,
) -> Result<&OutboxEffectIntent> {
    record
        .intent
        .effects
        .iter()
        .find(|effect| effect.id == key.effect_id())
        .ok_or_else(|| {
            Error::NotFound(format!(
                "outbox effect {}:{}:{}:{}",
                key.outbox().trial_id(),
                key.outbox().worker(),
                key.outbox().epoch(),
                key.effect_id()
            ))
        })
}

#[cfg(test)]
mod tests {
    use super::OutboxPageCandidate;
    use atune_core::error::Error;
    use atune_core::id::{TrialId, WorkerId};
    use atune_core::storage::OutboxKey;
    use atune_core::trial::TrialState;

    fn candidate(terminal_seq: u64, key: OutboxKey) -> OutboxPageCandidate {
        OutboxPageCandidate {
            key,
            terminal_seq,
            state: TrialState::Complete,
            phase: String::new(),
            terminal_bytes: 0,
            intent_bytes: 0,
            completed_effects_bytes: 0,
        }
    }

    #[test]
    fn a_candidate_repeating_the_cursor_is_a_non_progressing_conflict() {
        let key = OutboxKey::new(TrialId::new(3), WorkerId::new(1), 0);
        let repeated = super::check_page_candidate(&candidate(5, key), 9, Some((5, key)));
        assert!(
            matches!(&repeated, Err(Error::Conflict(message)) if message.contains("non-progressing")),
            "a candidate equal to the cursor must not progress: {repeated:?}"
        );
        let next = OutboxKey::new(TrialId::new(4), WorkerId::new(1), 0);
        let progressing = super::check_page_candidate(&candidate(5, next), 9, Some((5, key)));
        assert!(
            progressing.is_ok(),
            "a later key at the same sequence progresses: {progressing:?}"
        );
    }
}
