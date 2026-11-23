//! Incremental `sync` conformance checks: cursors, deltas, paging, and
//! interleaved writers.

use super::support;
use crate::direction::Direction;
#[cfg(all(feature = "system", not(target_family = "wasm")))]
use crate::error::Result;
use crate::id::{StudyId, TrialId};
use crate::storage::{Cursor, Storage, SyncPage};
use crate::study::StudyView;
use crate::trial::{Intermediate, TrialDelta, TrialState};
#[cfg(all(feature = "system", not(target_family = "wasm")))]
use std::thread;

// =========================================================================
// sync
// =========================================================================

/// Folds every delta of a sync into `view`, asserting the ordering contract on
/// the way, and returns the new cursor.
fn fold(check: &str, storage: &dyn Storage, study: StudyId, view: &mut StudyView) -> Cursor {
    let before = view.cursor();
    let SyncPage {
        deltas,
        cursor,
        more,
    } = support::expect_ok(
        check,
        "sync must succeed for an existing study",
        storage.sync(study, before),
    );
    support::expect_true(
        check,
        "unbounded sync is never truncated",
        !more,
        "sync returned more=true",
    );

    // Starting from the cursor makes one comparison do both jobs: the first
    // delta must be strictly after the cursor, and each later one strictly
    // after its predecessor.
    let mut previous = before.get();
    for delta in &deltas {
        support::expect_true(
            check,
            "sync returns deltas strictly after the cursor, in strictly increasing sequence order",
            delta.seq > previous,
            &format!(
                "cursor {before}, sequence {previous} followed by {}",
                delta.seq
            ),
        );
        previous = delta.seq;
        support::expect_true(
            check,
            "every delta belongs to the study that was synced",
            delta.trial.study == study,
            &format!("delta for {}", delta.trial.study),
        );
    }
    support::expect_true(
        check,
        "the returned cursor is monotone",
        cursor >= before,
        &format!("cursor moved from {before} to {cursor}"),
    );
    support::expect_true(
        check,
        "the returned cursor covers every delta it returned",
        deltas.last().is_none_or(|delta| cursor.get() >= delta.seq),
        &format!("cursor {cursor} does not cover the last delta"),
    );

    support::expect_ok(
        check,
        "the folded deltas must apply to a view",
        view.apply(deltas, cursor),
    );
    cursor
}

/// `sync` returns exactly what happened after the cursor, and folding the
/// increments reproduces a full re-read.
pub fn check_sync_returns_deltas_after_the_cursor(new_storage: &dyn Fn() -> Box<dyn Storage>) {
    const CHECK: &str = "check_sync_returns_deltas_after_the_cursor";
    let storage = new_storage();
    let study = support::single_objective(CHECK, storage.as_ref(), "sync");

    let mut incremental = StudyView::new(study, vec![Direction::Minimize], None);
    fold(CHECK, storage.as_ref(), study, &mut incremental);

    // Build a small history, folding after every step.
    let mut trials = Vec::new();
    for _ in 0..4 {
        let trial = support::new_trial(CHECK, storage.as_ref(), study);
        trials.push(trial);
        fold(CHECK, storage.as_ref(), study, &mut incremental);
    }
    for (index, trial) in trials.iter().enumerate() {
        support::expect_ok(
            CHECK,
            "Waiting -> Running",
            storage.try_transition(*trial, TrialState::Waiting, TrialState::Running),
        );
        support::expect_ok(
            CHECK,
            "write_params must be accepted",
            #[expect(clippy::cast_precision_loss, reason = "a test index below 2^53")]
            storage.write_params(
                *trial,
                &[support::float_param("lr", 0.0, 1.0, index as f64 / 8.0)],
            ),
        );
        support::expect_ok(
            CHECK,
            "report must be accepted",
            storage.report(*trial, 1, &[0.5]),
        );
        support::expect_ok(
            CHECK,
            "set_values must be accepted",
            storage.set_values(*trial, &[0.5]),
        );
        support::expect_ok(
            CHECK,
            "Running -> Complete",
            storage.try_transition(*trial, TrialState::Running, TrialState::Complete),
        );
        fold(CHECK, storage.as_ref(), study, &mut incremental);
    }

    // A full re-read from the beginning must agree with the incremental fold.
    let mut full = StudyView::new(study, vec![Direction::Minimize], None);
    fold(CHECK, storage.as_ref(), study, &mut full);
    let folded: Vec<_> = incremental.all().cloned().collect();
    let reread: Vec<_> = full.all().cloned().collect();
    support::expect_true(
        CHECK,
        "folding increments must reproduce a full re-read from Cursor::BEGIN",
        folded == reread,
        &format!("incremental: {folded:?}\n             full: {reread:?}"),
    );
    support::expect_true(
        CHECK,
        "Cursor::BEGIN returns the whole study",
        reread.len() == trials.len(),
        &format!("{} trials created, {} returned", trials.len(), reread.len()),
    );
    support::expect_true(
        CHECK,
        "the synced snapshots carry the writes that produced them",
        reread.iter().all(|trial| {
            trial.state == TrialState::Complete
                && trial.values == Some(vec![0.5])
                && trial.params.contains("lr")
                && trial.intermediates.len() == 1
        }),
        &format!("{reread:?}"),
    );

    check_sync_pages_after_cursor(CHECK, storage.as_ref(), study);
}

/// Compares paging after a nonzero cursor with a filtered full reread.
fn check_sync_pages_after_cursor(check: &str, storage: &dyn Storage, study: StudyId) {
    // Coalesce updates to older records after a nonzero cursor, in an order
    // different from trial-number order. An unrelated study must not leak in.
    let active: Vec<_> = (0..5)
        .map(|_| support::new_trial(check, storage, study))
        .collect();
    let SyncPage { cursor: before, .. } = support::expect_ok(
        check,
        "sync before updates",
        storage.sync(study, Cursor::BEGIN),
    );
    let other = support::single_objective(check, storage, "other-sync");
    support::new_trial(check, storage, other);
    for index in [4_usize, 1, 3, 1, 4] {
        support::expect_ok(
            check,
            "heartbeat older trial",
            storage.heartbeat(active[index], 42),
        );
        support::expect_ok(
            check,
            "report older trial",
            storage.report(active[index], 1, &[0.25]),
        );
    }
    let SyncPage {
        deltas: full,
        cursor: head,
        more,
    } = support::expect_ok(
        check,
        "full after updates",
        storage.sync(study, Cursor::BEGIN),
    );
    support::expect_true(check, "full sync is complete", !more, "more=true");
    let expected: Vec<_> = full
        .iter()
        .filter(|delta| delta.seq > before.get())
        .collect();
    support::expect_true(
        check,
        "only three distinct records changed",
        expected.len() == 3,
        &format!("{expected:?}"),
    );
    check_pages_after_cursor(check, storage, study, before, &expected, head, active.len());
}

fn check_pages_after_cursor(
    check: &str,
    storage: &dyn Storage,
    study: StudyId,
    before: Cursor,
    expected: &[&TrialDelta],
    head: Cursor,
    trials: usize,
) {
    for page_size in [0_usize, 1, 2, 3, 10] {
        let (paged, cursor) =
            fold_pages_after_cursor(check, storage, study, before, page_size, trials);
        check_pages_match_filtered_feed(check, page_size, &paged, cursor, expected, head);
    }
}

fn fold_pages_after_cursor(
    check: &str,
    storage: &dyn Storage,
    study: StudyId,
    before: Cursor,
    page_size: usize,
    trials: usize,
) -> (Vec<TrialDelta>, Cursor) {
    let mut cursor = before;
    let mut paged = Vec::new();
    for _ in 0..=trials {
        let page = support::expect_ok(
            check,
            "page after nonzero cursor",
            storage.sync_limited(study, cursor, page_size),
        );
        check_sync_page_after_cursor(check, &page, cursor, page_size);
        cursor = page.cursor;
        paged.extend(page.deltas);
        if !page.more {
            break;
        }
    }
    (paged, cursor)
}

fn check_sync_page_after_cursor(check: &str, page: &SyncPage, cursor: Cursor, page_size: usize) {
    support::expect_true(
        check,
        "bounded page and strict sequence order",
        (page_size == 0 || page.deltas.len() <= page_size)
            && page.deltas.iter().all(|delta| delta.seq > cursor.get())
            && page.deltas.windows(2).all(|pair| pair[0].seq < pair[1].seq),
        &format!("{page:?}"),
    );
    support::expect_true(
        check,
        "continuations advance",
        !page.more || page.cursor > cursor,
        &format!("{page:?}"),
    );
}

fn check_pages_match_filtered_feed(
    check: &str,
    page_size: usize,
    paged: &[TrialDelta],
    cursor: Cursor,
    expected: &[&TrialDelta],
    head: Cursor,
) {
    support::expect_true(
        check,
        "pages after cursor equal the filtered full feed",
        cursor == head
            && paged.len() == expected.len()
            && paged
                .iter()
                .zip(expected.iter())
                .all(|(a, b)| a.seq == b.seq && a.trial == b.trial),
        &format!("page_size={page_size}: {paged:?} vs {expected:?}"),
    );
}

/// A sync that has nothing new returns no deltas and the same cursor, however
/// often it is repeated.
pub fn check_sync_at_head_is_empty_and_idempotent(new_storage: &dyn Fn() -> Box<dyn Storage>) {
    const CHECK: &str = "check_sync_at_head_is_empty_and_idempotent";
    let storage = new_storage();
    let study = support::single_objective(CHECK, storage.as_ref(), "head");
    support::new_trial(CHECK, storage.as_ref(), study);

    let SyncPage { cursor: head, .. } = support::expect_ok(
        CHECK,
        "sync must succeed",
        storage.sync(study, Cursor::BEGIN),
    );
    for round in 0..3 {
        let SyncPage {
            deltas,
            cursor,
            more,
        } = support::expect_ok(CHECK, "sync must succeed", storage.sync(study, head));
        support::expect_true(
            CHECK,
            "a sync at the head returns nothing",
            deltas.is_empty() && !more,
            &format!("round {round}: {} deltas", deltas.len()),
        );
        support::expect_true(
            CHECK,
            "the cursor equals the input exactly when there is nothing new",
            cursor == head,
            &format!("round {round}: {head} -> {cursor}"),
        );
    }
}

/// A refused or lost write leaves nothing a [`Storage::sync`] reader can see:
/// a sync at the head stays empty and keeps its cursor.
///
/// Pins [`Storage::try_transition`]'s "a rejected or lost call leaves the
/// trial untouched" (a stale `from`, a race lost against a finished trial, an
/// illegal `to`, a self-transition, a transition out of a finished state),
/// [`Storage::write_params`]'s all-or-nothing batch, and the immutability of
/// finished trials under [`Storage::write_params`], [`Storage::report`],
/// [`Storage::set_values`], [`Storage::set_error`] and [`Storage::heartbeat`],
/// against [`Storage::sync`]'s cursor that is "equal to it exactly when there
/// is nothing new". An untouched trial is nothing new, so a backend that
/// re-emits it as a delta after a refusal fails.
pub fn check_refused_writes_leave_sync_at_the_head(new_storage: &dyn Fn() -> Box<dyn Storage>) {
    const CHECK: &str = "check_refused_writes_leave_sync_at_the_head";
    let storage = new_storage();
    let storage = storage.as_ref();
    let study = support::single_objective(CHECK, storage, "refused-sync");
    let running = support::trial_in(CHECK, storage, study, TrialState::Running);
    support::expect_ok(
        CHECK,
        "write_params must accept a valid batch",
        storage.write_params(running, &[support::float_param("x", 0.0, 1.0, 0.5)]),
    );
    let finished = support::trial_in(CHECK, storage, study, TrialState::Complete);
    let waiting = support::new_trial(CHECK, storage, study);
    let SyncPage { cursor: head, .. } = support::expect_ok(
        CHECK,
        "sync must succeed",
        storage.sync(study, Cursor::BEGIN),
    );

    // Each entry reports whether the storage accepted the write.
    let refusals: [(&str, &dyn Fn() -> bool); 11] = [
        ("a transition from a stale state", &|| {
            storage
                .try_transition(running, TrialState::Waiting, TrialState::Running)
                .is_ok_and(|won| won)
        }),
        ("a race lost against a finished trial", &|| {
            storage
                .try_transition(finished, TrialState::Running, TrialState::Complete)
                .is_ok_and(|won| won)
        }),
        ("an illegal transition from the current state", &|| {
            storage
                .try_transition(waiting, TrialState::Waiting, TrialState::Complete)
                .is_ok_and(|won| won)
        }),
        ("a self-transition", &|| {
            storage
                .try_transition(running, TrialState::Running, TrialState::Running)
                .is_ok_and(|won| won)
        }),
        ("a transition out of a finished state", &|| {
            storage
                .try_transition(finished, TrialState::Complete, TrialState::Running)
                .is_ok_and(|won| won)
        }),
        ("a batch with one incompatible entry", &|| {
            storage
                .write_params(
                    running,
                    &[
                        support::float_param("y", 0.0, 1.0, 0.5),
                        support::cat_param("x", &["a", "b"], 0),
                    ],
                )
                .is_ok()
        }),
        ("write_params against a finished trial", &|| {
            storage
                .write_params(finished, &[support::float_param("x", 0.0, 1.0, 0.75)])
                .is_ok()
        }),
        ("report against a finished trial", &|| {
            storage.report(finished, 9, &[0.5]).is_ok()
        }),
        ("set_values against a finished trial", &|| {
            storage.set_values(finished, &[0.75]).is_ok()
        }),
        ("set_error against a finished trial", &|| {
            storage.set_error(finished, "after the fact").is_ok()
        }),
        ("heartbeat against a finished trial", &|| {
            storage.heartbeat(finished, 99).is_ok()
        }),
    ];
    for (what, refusal) in refusals {
        support::expect_true(
            CHECK,
            "each write under test is refused or lost",
            !refusal(),
            &format!("{what} was accepted"),
        );
        let SyncPage {
            deltas,
            cursor,
            more,
        } = support::expect_ok(CHECK, "sync must succeed", storage.sync(study, head));
        support::expect_true(
            CHECK,
            "a refused or lost write leaves no delta for a sync at the head",
            deltas.is_empty() && !more,
            &format!("after {what}: {deltas:?}"),
        );
        support::expect_true(
            CHECK,
            "a refused or lost write leaves the head cursor where it was",
            cursor == head,
            &format!("after {what}: {head} -> {cursor}"),
        );
    }
}

/// A cursor from the future is tolerated: no deltas, no error, no backwards
/// cursor.
pub fn check_sync_tolerates_a_cursor_from_the_future(new_storage: &dyn Fn() -> Box<dyn Storage>) {
    const CHECK: &str = "check_sync_tolerates_a_cursor_from_the_future";
    let storage = new_storage();
    let study = support::single_objective(CHECK, storage.as_ref(), "future");
    support::new_trial(CHECK, storage.as_ref(), study);

    for far in [Cursor::new(u64::MAX), Cursor::new(u64::MAX / 2)] {
        let SyncPage {
            deltas,
            cursor,
            more,
        } = support::expect_ok(
            CHECK,
            "a cursor beyond the study's head must not be an error",
            storage.sync(study, far),
        );
        support::expect_true(
            CHECK,
            "nothing is strictly after a cursor from the future",
            deltas.is_empty() && !more,
            &format!("{} deltas after {far}", deltas.len()),
        );
        support::expect_true(
            CHECK,
            "the returned cursor never moves backwards, even for a bogus input",
            cursor >= far,
            &format!("{far} -> {cursor}"),
        );
    }
}

/// Sync coalesces all unseen mutations into one latest complete snapshot for
/// each changed trial.
pub fn check_sync_coalesces_latest_snapshot_per_changed_trial(
    new_storage: &dyn Fn() -> Box<dyn Storage>,
) {
    const CHECK: &str = "check_sync_coalesces_latest_snapshot_per_changed_trial";
    let storage = new_storage();
    let study = support::single_objective(CHECK, storage.as_ref(), "coalesced-deltas");

    let SyncPage { cursor, .. } = support::expect_ok(
        CHECK,
        "sync must succeed",
        storage.sync(study, Cursor::BEGIN),
    );

    let first = support::new_trial(CHECK, storage.as_ref(), study);

    support::expect_ok(
        CHECK,
        "Waiting -> Running",
        storage.try_transition(first, TrialState::Waiting, TrialState::Running),
    );
    support::expect_ok(
        CHECK,
        "write_params",
        storage.write_params(first, &[support::float_param("lr", 0.0, 1.0, 0.5)]),
    );
    support::expect_ok(CHECK, "report", storage.report(first, 1, &[0.5]));
    support::expect_ok(CHECK, "set_values", storage.set_values(first, &[0.5]));
    support::expect_ok(CHECK, "heartbeat", storage.heartbeat(first, 99));
    support::expect_ok(CHECK, "set_error", storage.set_error(first, "note"));

    // Interleave a second trial, then mutate the first again. The feed is one
    // latest snapshot per changed trial, ordered by each trial's last change.
    let second = support::new_trial(CHECK, storage.as_ref(), study);
    support::expect_ok(CHECK, "second heartbeat", storage.heartbeat(second, 7));
    support::expect_ok(
        CHECK,
        "first heartbeat again",
        storage.heartbeat(first, 100),
    );
    check_coalesced_latest_snapshot(CHECK, storage.as_ref(), study, first, second, cursor);
}

fn check_coalesced_latest_snapshot(
    check: &str,
    storage: &dyn Storage,
    study: StudyId,
    first: TrialId,
    second: TrialId,
    cursor: Cursor,
) {
    let SyncPage {
        deltas,
        cursor: next,
        more,
    } = support::expect_ok(check, "coalesced sync", storage.sync(study, cursor));
    support::expect_true(
        check,
        "many unseen mutations coalesce to one complete snapshot per changed trial",
        deltas.len() == 2 && !more,
        &format!("expected 2 changed trials, got {deltas:?}"),
    );
    check_coalesced_delta_details(check, &deltas, first, second);
    support::expect_true(
        check,
        "the cursor advances to cover all coalesced mutations",
        next > cursor && deltas.last().is_some_and(|delta| next.get() >= delta.seq),
        &format!("{cursor} -> {next}, {deltas:?}"),
    );

    let SyncPage {
        deltas: empty,
        cursor: same,
        more,
    } = support::expect_ok(check, "head sync", storage.sync(study, next));
    support::expect_true(
        check,
        "repeating at the returned cursor is empty and idempotent",
        empty.is_empty() && !more && same == next,
        &format!("{empty:?}, {next} -> {same}"),
    );
}

fn check_coalesced_delta_details(
    check: &str,
    deltas: &[TrialDelta],
    first: TrialId,
    second: TrialId,
) {
    support::expect_true(
        check,
        "deltas are ordered by each trial's latest mutation",
        deltas.first().is_some_and(|delta| delta.trial.id == second)
            && deltas.last().is_some_and(|delta| delta.trial.id == first),
        &format!("{deltas:?}"),
    );
    let latest_first = deltas.iter().find(|delta| delta.trial.id == first);
    support::expect_true(
        check,
        "the coalesced snapshot contains every accepted write",
        latest_first.is_some_and(|delta| {
            delta.trial.params.contains("lr")
                && delta.trial.intermediates == [Intermediate::from((1, vec![0.5]))]
                && delta.trial.values == Some(vec![0.5])
                && delta.trial.error.as_deref() == Some("note")
                && delta.trial.heartbeat_millis == Some(100)
        }),
        &format!("{latest_first:?}"),
    );
}

/// Walks `study` in `page_size` pages, checking each page's own invariants,
/// and returns the folded feed with the cursor it finished on.
fn fold_paged_sync(
    check: &str,
    storage: &dyn Storage,
    study: StudyId,
    page_size: usize,
    trials: usize,
) -> (Vec<TrialDelta>, Cursor) {
    let mut cursor = Cursor::BEGIN;
    let mut folded = Vec::new();
    let mut pages = 0_usize;
    loop {
        let page = support::expect_ok(
            check,
            "paged sync must succeed",
            storage.sync_limited(study, cursor, page_size),
        );
        support::expect_true(
            check,
            "a page never exceeds its bound",
            page.deltas.len() <= page_size,
            &format!("{page_size} -> {}", page.deltas.len()),
        );
        support::expect_true(
            check,
            "the page cursor is monotone",
            page.cursor >= cursor,
            &format!("{cursor} -> {}", page.cursor),
        );
        support::expect_true(
            check,
            "a truncated page still hands out work",
            !page.more || !page.deltas.is_empty(),
            "a `more` page with no deltas cannot make progress",
        );
        let more = page.more;
        cursor = page.cursor;
        folded.extend(page.deltas);
        pages += 1;
        support::expect_true(
            check,
            "paging terminates",
            pages <= trials + 2,
            &format!("{pages} pages for {trials} trials at {page_size}"),
        );
        if !more {
            return (folded, cursor);
        }
    }
}

/// The `more` boundary: a page exactly as large as what is left was not cut
/// short, so it must not send the caller after a page that does not exist —
/// neither from the start nor for the last page after a nonzero cursor.
fn check_exactly_full_pages_are_complete(
    check: &str,
    storage: &dyn Storage,
    study: StudyId,
    full: &[TrialDelta],
    head: Cursor,
) {
    let exact = support::expect_ok(
        check,
        "sync_limited(exact) must succeed",
        storage.sync_limited(study, Cursor::BEGIN, full.len()),
    );
    support::expect_true(
        check,
        "an exactly full page is not marked as truncated",
        !exact.more && exact.cursor == head && exact.deltas.len() == full.len(),
        &format!("more={}, {} -> {:?}", exact.more, head, exact.cursor),
    );
    let [.., before_last, last_delta] = full else {
        return;
    };
    let last = support::expect_ok(
        check,
        "sync_limited(last) must succeed",
        storage.sync_limited(study, Cursor::new(before_last.seq), 1),
    );
    support::expect_true(
        check,
        "an exactly full last page is not marked as truncated",
        !last.more
            && last.cursor == head
            && last.deltas.len() == 1
            && last.deltas[0].seq == last_delta.seq,
        &format!("{last:?}"),
    );
}

/// A bounded sync pages the same feed: fold the pages and you get exactly what
/// one unbounded [`Storage::sync`] returns, with an honest `more` flag.
///
/// This is what a transport with a finite output buffer stands on — without
/// it, "sync incrementally" is advice with no operation behind it.
pub fn check_sync_limited_pages_fold_to_one_full_sync(new_storage: &dyn Fn() -> Box<dyn Storage>) {
    const CHECK: &str = "check_sync_limited_pages_fold_to_one_full_sync";
    const TRIALS: usize = 5;
    let storage = new_storage();
    let study = support::single_objective(CHECK, storage.as_ref(), "paged-sync");

    for index in 0..TRIALS {
        let trial = support::new_trial(CHECK, storage.as_ref(), study);
        let nth = u64::try_from(index).unwrap_or(0);
        // Mutate each trial more than once so coalescing is exercised too.
        support::expect_ok(CHECK, "heartbeat", storage.heartbeat(trial, 10 + nth));
        support::expect_ok(
            CHECK,
            "report",
            storage.report(trial, 1, &[f64::from(1_u8)]),
        );
    }

    let SyncPage {
        deltas: full,
        cursor: head,
        more,
    } = support::expect_ok(CHECK, "full sync", storage.sync(study, Cursor::BEGIN));
    support::expect_true(
        CHECK,
        "the unbounded feed has one snapshot per trial",
        full.len() == TRIALS && !more,
        &format!("expected {TRIALS}, got {}", full.len()),
    );

    check_sync_limited_boundaries(CHECK, storage.as_ref(), study, &full, head, TRIALS);
}

fn check_sync_limited_boundaries(
    check: &str,
    storage: &dyn Storage,
    study: StudyId,
    full: &[TrialDelta],
    head: Cursor,
    trials: usize,
) {
    // An unbounded page is exactly a full sync, and never claims more.
    let unbounded = support::expect_ok(
        check,
        "sync_limited(0) must succeed",
        storage.sync_limited(study, Cursor::BEGIN, 0),
    );
    support::expect_true(
        check,
        "max_trials == 0 is the unbounded feed",
        !unbounded.more
            && unbounded.cursor == head
            && unbounded.deltas.len() == full.len()
            && unbounded
                .deltas
                .iter()
                .zip(full.iter())
                .all(|(paged, whole)| paged.seq == whole.seq && paged.trial == whole.trial),
        &format!("{:?} vs {full:?}", unbounded.deltas),
    );

    // A bound larger than the feed does not invent a continuation.
    let roomy = support::expect_ok(
        check,
        "sync_limited(large) must succeed",
        storage.sync_limited(study, Cursor::BEGIN, trials + 1),
    );
    support::expect_true(
        check,
        "a page that fits is not marked as truncated",
        !roomy.more && roomy.cursor == head && roomy.deltas.len() == trials,
        &format!("more={}, {} -> {:?}", roomy.more, head, roomy.cursor),
    );
    check_exactly_full_pages_are_complete(check, storage, study, full, head);
    check_folded_pages(check, storage, study, full, head, trials);

    // Paging at the head is empty, idempotent and never claims more.
    let at_head = support::expect_ok(
        check,
        "paged head sync",
        storage.sync_limited(study, head, 1),
    );
    support::expect_true(
        check,
        "a bounded sync at the head is empty and idempotent",
        at_head.deltas.is_empty() && !at_head.more && at_head.cursor == head,
        &format!("{at_head:?}"),
    );
}

fn check_folded_pages(
    check: &str,
    storage: &dyn Storage,
    study: StudyId,
    full: &[TrialDelta],
    head: Cursor,
    trials: usize,
) {
    // Page it a few sizes at a time and fold.
    for page_size in [1_usize, 2, trials] {
        let (folded, cursor) = fold_paged_sync(check, storage, study, page_size, trials);
        support::expect_true(
            check,
            "folding the pages reproduces the unbounded feed exactly",
            folded.len() == full.len()
                && folded
                    .iter()
                    .zip(full.iter())
                    .all(|(paged, whole)| paged.seq == whole.seq && paged.trial == whole.trial),
            &format!("page_size={page_size}: {folded:?} vs {full:?}"),
        );
        support::expect_true(
            check,
            "the final page lands on the head cursor",
            cursor == head,
            &format!("page_size={page_size}: {cursor} vs {head}"),
        );
    }
}

/// [`Storage::sync_head`] is exactly the cursor a full [`Storage::sync`]
/// from [`Cursor::BEGIN`] returns, on an empty study, after writes and after a
/// refused write, and a missing study is [`Error::NotFound`](crate::error::Error::NotFound).
///
/// A remote server pins this value as a walk's read epoch, so a head
/// that ran behind the feed would hide changes and one ahead would end a walk
/// at a cursor no page reached.
pub fn check_sync_head_is_the_full_sync_cursor(new_storage: &dyn Fn() -> Box<dyn Storage>) {
    const CHECK: &str = "check_sync_head_is_the_full_sync_cursor";
    let storage = new_storage();
    let study = support::single_objective(CHECK, storage.as_ref(), "sync-head");
    let agrees = |stage: &str| {
        let head = support::expect_ok(CHECK, "sync_head must succeed", storage.sync_head(study));
        let SyncPage {
            cursor: full, more, ..
        } = support::expect_ok(CHECK, "full sync", storage.sync(study, Cursor::BEGIN));
        support::expect_true(
            CHECK,
            "sync_head equals the cursor of a full sync",
            head == full && !more,
            &format!("{stage}: sync_head {head}, full sync {full}"),
        );
    };
    agrees("empty study");
    let first = support::new_trial(CHECK, storage.as_ref(), study);
    for index in 0..3_u8 {
        let trial = support::new_trial(CHECK, storage.as_ref(), study);
        support::expect_ok(
            CHECK,
            "report",
            storage.report(trial, 1, &[f64::from(index)]),
        );
    }
    support::expect_ok(CHECK, "report", storage.report(first, 2, &[1.0]));
    agrees("after writes");
    let refused = storage.try_transition(first, TrialState::Complete, TrialState::Running);
    support::expect_true(
        CHECK,
        "a transition from the wrong state is refused",
        !matches!(refused, Ok(true)),
        &format!("{refused:?}"),
    );
    agrees("after a refused write");
    support::expect_not_found(
        CHECK,
        "sync_head of a missing study is NotFound",
        storage.sync_head(StudyId::new(u64::MAX)),
    );
}

/// With several writers hammering one study, an incremental reader still ends
/// up with exactly the study a full re-read reports.
///
/// Compiles to a no-op without threads (see the [module docs](super)).
pub fn check_sync_survives_interleaved_writers(new_storage: &dyn Fn() -> Box<dyn Storage>) {
    #[cfg(all(feature = "system", not(target_family = "wasm")))]
    {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::{Arc, Barrier};

        const CHECK: &str = "check_sync_survives_interleaved_writers";
        const WRITERS: usize = 4;
        const PER_WRITER: usize = 8;
        /// Bounds the reader's spin so a broken backend fails instead of hanging.
        const MAX_SPINS: usize = 1_000_000;

        let storage: Arc<dyn Storage> = Arc::from(new_storage());
        let study = support::single_objective(CHECK, storage.as_ref(), "interleaved");
        let barrier = Arc::new(Barrier::new(WRITERS + 1));
        let done = Arc::new(AtomicUsize::new(0));

        let mut handles = Vec::new();
        for _ in 0..WRITERS {
            let storage = Arc::clone(&storage);
            let barrier = Arc::clone(&barrier);
            let done = Arc::clone(&done);
            handles.push(thread::spawn(move || {
                barrier.wait();
                for _ in 0..PER_WRITER {
                    let trial = storage
                        .create_trial(study, None)
                        .unwrap_or_else(|err| panic!("[{CHECK}] create_trial: {err:?}"))
                        .id;
                    let run = |result: Result<()>| {
                        result.unwrap_or_else(|err| panic!("[{CHECK}] concurrent write: {err:?}"));
                    };
                    let won = storage
                        .try_transition(trial, TrialState::Waiting, TrialState::Running)
                        .unwrap_or_else(|err| panic!("[{CHECK}] try_transition: {err:?}"));
                    assert!(won, "[{CHECK}] a private trial's first transition must win");
                    run(storage.write_params(trial, &[support::float_param("lr", 0.0, 1.0, 0.5)]));
                    run(storage.report(trial, 1, &[0.5]));
                    run(storage.heartbeat(trial, 1));
                    run(storage.set_values(trial, &[0.5]));
                    let won = storage
                        .try_transition(trial, TrialState::Running, TrialState::Complete)
                        .unwrap_or_else(|err| panic!("[{CHECK}] try_transition: {err:?}"));
                    assert!(won, "[{CHECK}] a private trial's completion must win");
                }
                done.fetch_add(1, Ordering::SeqCst);
            }));
        }

        // The reader is this thread: it folds increments while the writers run.
        let mut view = StudyView::new(study, vec![Direction::Minimize], None);
        barrier.wait();
        let mut spins = 0_usize;
        while done.load(Ordering::SeqCst) < WRITERS {
            fold(CHECK, storage.as_ref(), study, &mut view);
            spins += 1;
            if spins > MAX_SPINS {
                support::fail(
                    CHECK,
                    "writers must finish in bounded time",
                    "reader spun without the writers finishing",
                );
            }
            thread::yield_now();
        }
        for handle in handles {
            handle.join().unwrap_or_else(|_| {
                support::fail(CHECK, "a writer must not panic", "writer thread panicked")
            });
        }
        fold(CHECK, storage.as_ref(), study, &mut view);

        let mut full = StudyView::new(study, vec![Direction::Minimize], None);
        fold(CHECK, storage.as_ref(), study, &mut full);

        let folded: Vec<_> = view.all().cloned().collect();
        let reread: Vec<_> = full.all().cloned().collect();
        support::expect_true(
            CHECK,
            "an incremental reader converges on the same study a full re-read reports",
            folded == reread,
            &format!("{} incremental vs {} full", folded.len(), reread.len()),
        );
        support::expect_true(
            CHECK,
            "every trial every writer created is visible, exactly once, and complete",
            folded.len() == WRITERS * PER_WRITER
                && folded
                    .iter()
                    .all(|trial| trial.state == TrialState::Complete),
            &format!("{} of {} trials", folded.len(), WRITERS * PER_WRITER),
        );
    }
    #[cfg(not(all(feature = "system", not(target_family = "wasm"))))]
    {
        let _ = new_storage;
    }
}
