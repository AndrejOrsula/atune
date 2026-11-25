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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::{Error, Result};
    use crate::storage::{MemStorage, ParamWrite, Scope, StateBlob};
    use crate::study::StudyConfig;
    use crate::trial::{FrozenTrial, TrialRecord, TrialTemplate};
    use std::any::Any;
    use std::collections::VecDeque;
    use std::sync::{Arc, Mutex};
    use std::thread;

    /// Supplies scripted sync pages while rejecting unrelated storage calls.
    struct SyncScriptStorage {
        sync_pages: Mutex<VecDeque<SyncPage>>,
        limited_pages: Mutex<VecDeque<SyncPage>>,
    }

    impl SyncScriptStorage {
        /// Creates a storage that returns the provided pages in order.
        fn new(sync_pages: Vec<SyncPage>, limited_pages: Vec<SyncPage>) -> Self {
            Self {
                sync_pages: Mutex::new(sync_pages.into()),
                limited_pages: Mutex::new(limited_pages.into()),
            }
        }

        /// Returns the next scripted page or reports a fixture error.
        fn next_page(pages: &Mutex<VecDeque<SyncPage>>) -> Result<SyncPage> {
            pages
                .lock()
                .map_err(|_| Error::Storage("sync fixture lock poisoned".into()))?
                .pop_front()
                .ok_or_else(|| Error::Storage("no scripted sync page".into()))
        }
    }

    impl Storage for SyncScriptStorage {
        fn create_study(&self, _cfg: StudyConfig) -> Result<StudyId> {
            Err(Error::Unsupported("unused sync fixture method".into()))
        }

        fn study_config(&self, _study: StudyId) -> Result<StudyConfig> {
            Err(Error::Unsupported("unused sync fixture method".into()))
        }

        fn create_trial(
            &self,
            _study: StudyId,
            _template: Option<TrialTemplate>,
        ) -> Result<TrialRecord> {
            Err(Error::Unsupported("unused sync fixture method".into()))
        }

        fn try_transition(
            &self,
            _trial: TrialId,
            _from: TrialState,
            _to: TrialState,
        ) -> Result<bool> {
            Err(Error::Unsupported("unused sync fixture method".into()))
        }

        fn write_params(&self, _trial: TrialId, _batch: &[ParamWrite]) -> Result<()> {
            Err(Error::Unsupported("unused sync fixture method".into()))
        }

        fn report(&self, _trial: TrialId, _step: u64, _values: &[f64]) -> Result<()> {
            Err(Error::Unsupported("unused sync fixture method".into()))
        }

        fn set_values(&self, _trial: TrialId, _values: &[f64]) -> Result<()> {
            Err(Error::Unsupported("unused sync fixture method".into()))
        }

        fn set_error(&self, _trial: TrialId, _message: &str) -> Result<()> {
            Err(Error::Unsupported("unused sync fixture method".into()))
        }

        fn heartbeat(&self, _trial: TrialId, _now_millis: u64) -> Result<()> {
            Err(Error::Unsupported("unused sync fixture method".into()))
        }

        fn put_state(&self, _scope: Scope, _blob: StateBlob) -> Result<()> {
            Err(Error::Unsupported("unused sync fixture method".into()))
        }

        fn get_state(&self, _scope: &Scope) -> Result<Option<StateBlob>> {
            Err(Error::Unsupported("unused sync fixture method".into()))
        }

        fn sync(&self, _study: StudyId, _cursor: Cursor) -> Result<SyncPage> {
            Self::next_page(&self.sync_pages)
        }

        fn sync_limited(
            &self,
            _study: StudyId,
            _cursor: Cursor,
            _max_trials: usize,
        ) -> Result<SyncPage> {
            Self::next_page(&self.limited_pages)
        }

        fn get_trial(&self, _trial: TrialId) -> Result<FrozenTrial> {
            Err(Error::Unsupported("unused sync fixture method".into()))
        }
    }

    /// Forwards the five-trial public check while recording bounded reads and
    /// optionally reproducing a backend that claims a full page was truncated.
    struct RecordingSyncStorage {
        inner: MemStorage,
        requests: Arc<Mutex<Vec<(StudyId, Cursor, usize)>>>,
        head: Arc<Mutex<Option<(StudyId, Cursor)>>>,
        claims_more_on_full_page: bool,
    }

    impl RecordingSyncStorage {
        fn new(
            requests: Arc<Mutex<Vec<(StudyId, Cursor, usize)>>>,
            head: Arc<Mutex<Option<(StudyId, Cursor)>>>,
            claims_more_on_full_page: bool,
        ) -> Self {
            Self {
                inner: MemStorage::new(),
                requests,
                head,
                claims_more_on_full_page,
            }
        }
    }

    impl Storage for RecordingSyncStorage {
        fn create_study(&self, cfg: StudyConfig) -> Result<StudyId> {
            self.inner.create_study(cfg)
        }

        fn study_config(&self, study: StudyId) -> Result<StudyConfig> {
            self.inner.study_config(study)
        }

        fn create_trial(
            &self,
            study: StudyId,
            template: Option<TrialTemplate>,
        ) -> Result<TrialRecord> {
            self.inner.create_trial(study, template)
        }

        fn try_transition(&self, trial: TrialId, from: TrialState, to: TrialState) -> Result<bool> {
            self.inner.try_transition(trial, from, to)
        }

        fn write_params(&self, trial: TrialId, batch: &[ParamWrite]) -> Result<()> {
            self.inner.write_params(trial, batch)
        }

        fn report(&self, trial: TrialId, step: u64, values: &[f64]) -> Result<()> {
            self.inner.report(trial, step, values)
        }

        fn set_values(&self, trial: TrialId, values: &[f64]) -> Result<()> {
            self.inner.set_values(trial, values)
        }

        fn set_error(&self, trial: TrialId, message: &str) -> Result<()> {
            self.inner.set_error(trial, message)
        }

        fn heartbeat(&self, trial: TrialId, now_millis: u64) -> Result<()> {
            self.inner.heartbeat(trial, now_millis)
        }

        fn put_state(&self, scope: Scope, blob: StateBlob) -> Result<()> {
            self.inner.put_state(scope, blob)
        }

        fn get_state(&self, scope: &Scope) -> Result<Option<StateBlob>> {
            self.inner.get_state(scope)
        }

        fn sync(&self, study: StudyId, cursor: Cursor) -> Result<SyncPage> {
            let page = self.inner.sync(study, cursor)?;
            *self
                .head
                .lock()
                .map_err(|_| Error::Storage("sync head lock poisoned".into()))? =
                Some((study, page.cursor));
            Ok(page)
        }

        fn sync_limited(
            &self,
            study: StudyId,
            cursor: Cursor,
            max_trials: usize,
        ) -> Result<SyncPage> {
            self.requests
                .lock()
                .map_err(|_| Error::Storage("sync request lock poisoned".into()))?
                .push((study, cursor, max_trials));
            let mut page = self.inner.sync_limited(study, cursor, max_trials)?;
            if self.claims_more_on_full_page
                && max_trials != 0
                && page.deltas.len() == max_trials
                && !page.more
            {
                page.more = true;
                page.cursor = page
                    .deltas
                    .last()
                    .map_or(cursor, |delta| Cursor::new(delta.seq));
            }
            Ok(page)
        }

        fn get_trial(&self, trial: TrialId) -> Result<FrozenTrial> {
            self.inner.get_trial(trial)
        }
    }

    /// Creates two deltas for the sync-page validation cases.
    fn sample_deltas() -> Vec<TrialDelta> {
        let storage = MemStorage::new();
        let study = support::single_objective("sync unit checks", &storage, "sync-unit-checks");
        support::new_trial("sync unit checks", &storage, study);
        support::new_trial("sync unit checks", &storage, study);
        support::expect_ok(
            "sync unit checks",
            "sample sync must succeed",
            storage.sync(study, Cursor::BEGIN),
        )
        .deltas
    }

    /// Creates complete snapshots with the accepted writes the coalescing check expects.
    fn sample_coalesced_deltas() -> (StudyId, TrialId, TrialId, Vec<TrialDelta>) {
        let storage = MemStorage::new();
        let study = support::single_objective("sync unit checks", &storage, "coalesced-checks");
        let first = support::new_trial("sync unit checks", &storage, study);
        support::expect_ok(
            "sync unit checks",
            "first trial starts running",
            storage.try_transition(first, TrialState::Waiting, TrialState::Running),
        );
        support::expect_ok(
            "sync unit checks",
            "first trial parameters are written",
            storage.write_params(first, &[support::float_param("lr", 0.0, 1.0, 0.5)]),
        );
        support::expect_ok(
            "sync unit checks",
            "first trial report is written",
            storage.report(first, 1, &[0.5]),
        );
        support::expect_ok(
            "sync unit checks",
            "first trial values are written",
            storage.set_values(first, &[0.5]),
        );
        support::expect_ok(
            "sync unit checks",
            "first trial error is written",
            storage.set_error(first, "note"),
        );
        let second = support::new_trial("sync unit checks", &storage, study);
        support::expect_ok(
            "sync unit checks",
            "second trial heartbeat is written",
            storage.heartbeat(second, 7),
        );
        support::expect_ok(
            "sync unit checks",
            "latest first trial heartbeat is written",
            storage.heartbeat(first, 100),
        );
        let deltas = support::expect_ok(
            "sync unit checks",
            "coalesced snapshots are read",
            storage.sync(study, Cursor::BEGIN),
        )
        .deltas;
        (study, first, second, deltas)
    }

    /// Runs a check on a thread and returns its panic text.
    fn failure_report(check: impl FnOnce() + Send + 'static) -> String {
        let outcome = thread::spawn(check).join();
        let Err(payload) = outcome else {
            panic!("the malformed sync page was accepted");
        };
        panic_message(payload)
    }

    /// Converts a thread panic payload into its string message.
    fn panic_message(payload: Box<dyn Any + Send>) -> String {
        match payload.downcast::<String>() {
            Ok(message) => *message,
            Err(payload) => match payload.downcast::<&str>() {
                Ok(message) => (*message).to_owned(),
                Err(_) => String::new(),
            },
        }
    }

    /// Asserts that a malformed page fails with the named invariant.
    fn expect_failure_with(invariant: &str, check: impl FnOnce() + Send + 'static) {
        let report = failure_report(check);
        assert!(
            report.contains(invariant),
            "expected `{invariant}` failure, got:\n{report}"
        );
    }

    #[test]
    fn sync_page_after_cursor_checks_bounds_order_and_continuation_progress() {
        let deltas = sample_deltas();
        let cursor = Cursor::new(deltas[0].seq);
        let ordered = SyncPage {
            deltas: deltas.clone(),
            cursor: Cursor::new(deltas[1].seq),
            more: false,
        };
        check_sync_page_after_cursor("ordered page", &ordered, Cursor::BEGIN, 2);

        let page = SyncPage {
            deltas: vec![deltas[1].clone()],
            cursor: Cursor::new(deltas[1].seq),
            more: false,
        };
        check_sync_page_after_cursor("valid page", &page, cursor, 1);

        let empty_at_cursor = SyncPage {
            deltas: Vec::new(),
            cursor,
            more: false,
        };
        check_sync_page_after_cursor("empty page at cursor", &empty_at_cursor, cursor, 1);

        let oversized = SyncPage {
            deltas: deltas.clone(),
            cursor: Cursor::new(deltas[1].seq),
            more: false,
        };
        expect_failure_with("bounded page and strict sequence order", move || {
            check_sync_page_after_cursor("oversized page", &oversized, Cursor::BEGIN, 1);
        });

        let stale = SyncPage {
            deltas: vec![deltas[0].clone()],
            cursor,
            more: false,
        };
        expect_failure_with("bounded page and strict sequence order", move || {
            check_sync_page_after_cursor("stale page", &stale, cursor, 1);
        });

        let mut unordered = deltas.clone();
        unordered.reverse();
        let unordered = SyncPage {
            deltas: unordered,
            cursor: Cursor::new(3),
            more: false,
        };
        expect_failure_with("bounded page and strict sequence order", move || {
            check_sync_page_after_cursor("unordered page", &unordered, Cursor::BEGIN, 2);
        });

        let mut tied = deltas;
        tied[1].seq = tied[0].seq;
        let tied = SyncPage {
            deltas: tied,
            cursor,
            more: false,
        };
        expect_failure_with("bounded page and strict sequence order", move || {
            check_sync_page_after_cursor("tied page", &tied, Cursor::BEGIN, 2);
        });

        let stalled = SyncPage {
            deltas: vec![page.deltas[0].clone()],
            cursor,
            more: true,
        };
        expect_failure_with("continuations advance", move || {
            check_sync_page_after_cursor("stalled continuation", &stalled, cursor, 1);
        });
    }

    #[test]
    fn filtered_pages_match_the_cursor_count_sequence_and_snapshot() {
        let deltas = sample_deltas();
        let expected = [&deltas[0], &deltas[1]];
        let head = Cursor::new(deltas[1].seq);
        check_pages_match_filtered_feed("matching page", 2, &deltas, head, &expected, head);

        let wrong_cursor = head.get().saturating_add(1);
        let bad_cursor = deltas.clone();
        expect_failure_with(
            "pages after cursor equal the filtered full feed",
            move || {
                let expected = [&bad_cursor[0], &bad_cursor[1]];
                check_pages_match_filtered_feed(
                    "wrong cursor",
                    2,
                    &bad_cursor,
                    Cursor::new(wrong_cursor),
                    &expected,
                    head,
                );
            },
        );

        let short_expected = deltas.clone();
        let short_page = vec![deltas[0].clone()];
        expect_failure_with(
            "pages after cursor equal the filtered full feed",
            move || {
                let expected = [&short_expected[0], &short_expected[1]];
                check_pages_match_filtered_feed(
                    "short page",
                    2,
                    &short_page,
                    head,
                    &expected,
                    head,
                );
            },
        );

        let sequence_expected = deltas.clone();
        let mut wrong_sequence = deltas.clone();
        wrong_sequence[0].seq = wrong_sequence[0].seq.saturating_add(1);
        expect_failure_with(
            "pages after cursor equal the filtered full feed",
            move || {
                let expected = [&sequence_expected[0], &sequence_expected[1]];
                check_pages_match_filtered_feed(
                    "wrong sequence",
                    2,
                    &wrong_sequence,
                    head,
                    &expected,
                    head,
                );
            },
        );

        let snapshot_expected = deltas.clone();
        let mut wrong_snapshot = deltas.clone();
        wrong_snapshot[0].trial = wrong_snapshot[1].trial.clone();
        expect_failure_with(
            "pages after cursor equal the filtered full feed",
            move || {
                let expected = [&snapshot_expected[0], &snapshot_expected[1]];
                check_pages_match_filtered_feed(
                    "wrong snapshot",
                    2,
                    &wrong_snapshot,
                    head,
                    &expected,
                    head,
                );
            },
        );
    }

    #[test]
    fn paging_after_a_nonzero_cursor_keeps_the_first_page() {
        let storage = MemStorage::new();
        let study = support::single_objective("first page", &storage, "first-page");
        support::new_trial("first page", &storage, study);
        let before = support::expect_ok(
            "first page",
            "initial sync",
            storage.sync(study, Cursor::BEGIN),
        )
        .cursor;
        support::new_trial("first page", &storage, study);
        support::new_trial("first page", &storage, study);
        let full = support::expect_ok(
            "first page",
            "full sync",
            storage.sync(study, Cursor::BEGIN),
        );
        let expected: Vec<_> = full
            .deltas
            .iter()
            .filter(|delta| delta.seq > before.get())
            .cloned()
            .collect();

        let (folded, cursor) =
            fold_pages_after_cursor("first page", &storage, study, before, 1, expected.len());
        assert_eq!(folded, expected);
        assert_eq!(cursor, full.cursor);
    }

    #[test]
    fn valid_coalesced_cursor_boundaries_are_accepted() {
        check_sync_coalesces_latest_snapshot_per_changed_trial(&|| {
            Box::new(MemStorage::new()) as Box<dyn Storage>
        });
    }

    #[test]
    fn coalesced_sync_requires_the_cursor_to_advance_past_its_input() {
        let (study, first, second, deltas) = sample_coalesced_deltas();
        let cursor = Cursor::new(deltas[1].seq);
        let page = SyncPage {
            deltas,
            cursor,
            more: false,
        };
        let storage = SyncScriptStorage::new(
            vec![
                page,
                SyncPage {
                    deltas: Vec::new(),
                    cursor,
                    more: false,
                },
            ],
            Vec::new(),
        );
        expect_failure_with(
            "the cursor advances to cover all coalesced mutations",
            move || {
                check_coalesced_latest_snapshot(
                    "coalesced cursor boundary",
                    &storage,
                    study,
                    first,
                    second,
                    cursor,
                );
            },
        );
    }

    #[test]
    fn coalesced_sync_rejects_an_inconsistent_repeated_page() {
        let (study, first, second, deltas) = sample_coalesced_deltas();
        let next = Cursor::new(deltas[1].seq.saturating_add(1));
        let first_page = SyncPage {
            deltas: deltas.clone(),
            cursor: next,
            more: false,
        };
        let repeated_page = SyncPage {
            deltas,
            cursor: next,
            more: true,
        };
        let storage = SyncScriptStorage::new(vec![first_page, repeated_page], Vec::new());
        expect_failure_with(
            "repeating at the returned cursor is empty and idempotent",
            move || {
                check_coalesced_latest_snapshot(
                    "coalesced repeat boundary",
                    &storage,
                    study,
                    first,
                    second,
                    Cursor::BEGIN,
                );
            },
        );
    }

    #[test]
    fn coalesced_sync_rejects_a_changed_empty_page_cursor() {
        let (study, first, second, deltas) = sample_coalesced_deltas();
        let next = Cursor::new(deltas[1].seq.saturating_add(1));
        let first_page = SyncPage {
            deltas,
            cursor: next,
            more: false,
        };
        let empty_page = SyncPage {
            deltas: Vec::new(),
            cursor: Cursor::new(next.get().saturating_add(1)),
            more: true,
        };
        let storage = SyncScriptStorage::new(vec![first_page, empty_page], Vec::new());

        expect_failure_with(
            "repeating at the returned cursor is empty and idempotent",
            move || {
                check_coalesced_latest_snapshot(
                    "coalesced empty-page cursor",
                    &storage,
                    study,
                    first,
                    second,
                    Cursor::BEGIN,
                );
            },
        );
    }

    #[test]
    fn paging_rejects_a_nonadvancing_continuation_at_the_iteration_bound() {
        let delta = sample_deltas().remove(0);
        let cursor = Cursor::new(delta.seq);
        let storage = SyncScriptStorage::new(
            Vec::new(),
            vec![
                SyncPage {
                    deltas: vec![delta],
                    cursor,
                    more: true,
                },
                SyncPage {
                    deltas: Vec::new(),
                    cursor,
                    more: true,
                },
            ],
        );

        expect_failure_with("continuations advance", move || {
            fold_pages_after_cursor(
                "bounded continuation",
                &storage,
                StudyId::new(1),
                Cursor::BEGIN,
                1,
                1,
            );
        });
    }

    #[test]
    fn five_trial_check_rejects_a_full_page_claimed_as_truncated() {
        let requests = Arc::new(Mutex::new(Vec::new()));
        let head = Arc::new(Mutex::new(None));
        let check_requests = Arc::clone(&requests);
        let check_head = Arc::clone(&head);
        expect_failure_with(
            "an exactly full page is not marked as truncated",
            move || {
                check_sync_limited_pages_fold_to_one_full_sync(&|| {
                    Box::new(RecordingSyncStorage::new(
                        Arc::clone(&check_requests),
                        Arc::clone(&check_head),
                        true,
                    )) as Box<dyn Storage>
                });
            },
        );
    }

    #[test]
    fn paged_head_check_requests_a_one_trial_bound() {
        let requests = Arc::new(Mutex::new(Vec::new()));
        let head = Arc::new(Mutex::new(None));
        let check_requests = Arc::clone(&requests);
        let check_head = Arc::clone(&head);
        check_sync_limited_pages_fold_to_one_full_sync(&|| {
            Box::new(RecordingSyncStorage::new(
                Arc::clone(&check_requests),
                Arc::clone(&check_head),
                false,
            )) as Box<dyn Storage>
        });

        let (study, head) = head.lock().expect("sync head lock").expect("sync head");
        let requests = requests.lock().expect("sync requests lock");
        assert_eq!(requests.last(), Some(&(study, head, 1)));
    }

    #[test]
    fn roomy_sync_page_must_be_complete() {
        let (_study, _first, _second, deltas) = sample_coalesced_deltas();
        let head = Cursor::new(deltas[1].seq);
        let full = SyncPage {
            deltas: deltas.clone(),
            cursor: head,
            more: false,
        };
        let falsely_truncated = SyncPage {
            more: true,
            ..full.clone()
        };
        let storage = SyncScriptStorage::new(Vec::new(), vec![full, falsely_truncated]);

        expect_failure_with("a page that fits is not marked as truncated", move || {
            check_sync_limited_boundaries(
                "roomy sync boundary",
                &storage,
                StudyId::new(1),
                &deltas,
                head,
                deltas.len(),
            );
        });
    }

    #[test]
    fn sync_at_the_head_must_be_empty_and_complete() {
        let empty = SyncPage {
            deltas: Vec::new(),
            cursor: Cursor::BEGIN,
            more: false,
        };
        let falsely_truncated = SyncPage {
            more: true,
            ..empty.clone()
        };
        let storage = SyncScriptStorage::new(
            Vec::new(),
            vec![
                empty.clone(),
                empty.clone(),
                empty.clone(),
                empty.clone(),
                empty.clone(),
                empty,
                falsely_truncated,
            ],
        );

        expect_failure_with(
            "a bounded sync at the head is empty and idempotent",
            move || {
                check_sync_limited_boundaries(
                    "head sync boundary",
                    &storage,
                    StudyId::new(1),
                    &[],
                    Cursor::BEGIN,
                    0,
                );
            },
        );
    }
}
