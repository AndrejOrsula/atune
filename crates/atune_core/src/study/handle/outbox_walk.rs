//! Recovery's walk over a study's outboxes, page by page, in
//! terminal-sequence order.
//!
//! Every page and item is checked against the traversal before its record
//! is drained, so a backend whose pages drift, repeat or skip ends recovery
//! with a conflict instead of draining out of order. The checks are free
//! functions so each refusal is tested on its own (they were split out of the
//! drain loop).

use super::outbox_group::DrainGroup;
use super::{Error, OutboxKey, Result, Study};
use crate::id::StudyId;
use crate::storage::{OutboxCursor, OutboxPageItem, OutboxPageRequest};
use crate::study::finalization::FinalizationLease;

/// Where an item sits in the traversal: its terminal sequence position, then
/// its key.
type Position = (u64, OutboxKey);

impl Study {
    /// Visits every outbox of this study in terminal-sequence order and
    /// drains each through `group`.
    pub(super) fn walk_outbox_pages(
        &self,
        group: &mut DrainGroup,
        admission: &FinalizationLease<'_>,
    ) -> Result<()> {
        let lifecycle = self.lifecycle()?;
        let mut request = OutboxPageRequest::new_with_defaults(self.id);
        let mut horizon = None;
        loop {
            let page = lifecycle.list_outbox_page(request.clone())?;
            pin_horizon(&mut horizon, page.horizon)?;
            let last = page.items.last().map(|item| item.cursor);
            let after = request.after().map(position);
            self.drain_page(group, &page.items, (page.horizon, after), admission)?;
            let Some(next) = continuation((page.more, page.next), last, page.horizon)? else {
                return Ok(());
            };
            request = OutboxPageRequest::new_with_defaults(self.id).with_after(next);
        }
    }

    /// Checks and drains one page's `items`, read at `horizon` after the
    /// traversal position `previous`, through `group`; outboxes of trials
    /// of another study are skipped.
    fn drain_page(
        &self,
        group: &mut DrainGroup,
        items: &[OutboxPageItem],
        (horizon, mut previous): (u64, Option<Position>),
        admission: &FinalizationLease<'_>,
    ) -> Result<()> {
        for item in items {
            previous = Some(next_position(self.id, horizon, previous, item)?);
            if self.storage.get_trial(item.record.key.trial_id())?.study == self.id {
                self.drain_in_group(group, &item.record, admission)?;
            }
        }
        Ok(())
    }
}

/// `cursor`'s place in the traversal.
const fn position(cursor: OutboxCursor) -> Position {
    (cursor.position(), cursor.key())
}

/// Pins the traversal to its first page's horizon; a later page with
/// another one is a conflict.
fn pin_horizon(pinned: &mut Option<u64>, horizon: u64) -> Result<()> {
    if *pinned.get_or_insert(horizon) != horizon {
        return Err(Error::Conflict(
            "outbox page horizon changed during recovery traversal".into(),
        ));
    }
    Ok(())
}

/// The position of `item`, which must belong to `study` at `horizon`, agree
/// with its cursor, and come after `previous`.
fn next_position(
    study: StudyId,
    horizon: u64,
    previous: Option<Position>,
    item: &OutboxPageItem,
) -> Result<Position> {
    let cursor = item.cursor;
    if cursor.study() != study || cursor.horizon() != horizon {
        return Err(Error::Conflict(
            "outbox page cursor is not scoped to this recovery".into(),
        ));
    }
    if item.record.key != cursor.key() {
        return Err(Error::Conflict(
            "outbox page record key disagrees with its cursor".into(),
        ));
    }
    let position = position(cursor);
    if previous.is_some_and(|previous| position <= previous) {
        return Err(Error::Conflict(
            "outbox page records did not advance during recovery".into(),
        ));
    }
    Ok(position)
}

/// Where the traversal goes after a page at `horizon` whose last item has
/// cursor `last`: `None` when the page ends it, else the cursor to continue
/// after, which must be that last item's.
fn continuation(
    (more, next): (bool, Option<OutboxCursor>),
    last: Option<OutboxCursor>,
    horizon: u64,
) -> Result<Option<OutboxCursor>> {
    let refusal = match (more, next, last) {
        (false, None, _) => return Ok(None),
        (true, Some(next), Some(last)) if next == last && next.horizon() == horizon => {
            return Ok(Some(next));
        }
        (false, Some(_), _) => "outbox page supplied a continuation after recovery ended",
        (true, None, _) => "outbox page omitted its recovery continuation",
        (true, Some(_), Some(_)) => "outbox page continuation does not follow recovery order",
        (true, Some(_), None) => "outbox page continued recovery without records",
    };
    Err(Error::Conflict(refusal.into()))
}

#[cfg(test)]
mod tests {
    use crate::error;
    use crate::error::Error;
    use crate::id::{StudyId, TrialId, WorkerId};
    use crate::storage::{
        FinalizationIntent, OutboxCursor, OutboxKey, OutboxPageItem, OutboxPhase, OutboxRecord,
        TerminalOutcome,
    };

    use std::fmt::Debug;

    const STUDY: StudyId = StudyId::new(1);

    fn key(trial: u64) -> OutboxKey {
        OutboxKey::new(TrialId::new(trial), WorkerId::new(1), 1)
    }

    fn cursor(horizon: u64, position: u64, trial: u64) -> OutboxCursor {
        OutboxCursor::new(STUDY, horizon, position, key(trial))
    }

    fn item(cursor: OutboxCursor, trial: u64) -> OutboxPageItem {
        let record = OutboxRecord {
            key: key(trial),
            terminal: TerminalOutcome::Complete(Vec::new()),
            phase: OutboxPhase::Initial,
            intent: FinalizationIntent::new(),
            completed_effects: Vec::new(),
        };
        OutboxPageItem::new(cursor, record)
    }

    fn refusal<T: Debug>(outcome: error::Result<T>) -> String {
        match outcome {
            Err(Error::Conflict(message)) => message,
            other => panic!("expected a conflict, got {other:?}"),
        }
    }

    #[test]
    fn the_first_page_pins_the_horizon_and_a_later_one_must_match() {
        let mut pinned = None;
        super::pin_horizon(&mut pinned, 7).expect("the first page pins");
        super::pin_horizon(&mut pinned, 7).expect("the same horizon");
        assert_eq!(pinned, Some(7));
        assert!(refusal(super::pin_horizon(&mut pinned, 8)).contains("horizon changed"));
    }

    #[test]
    fn an_item_must_be_scoped_keyed_and_ahead_of_the_last() {
        let first = super::next_position(STUDY, 7, None, &item(cursor(7, 3, 4), 4));
        assert_eq!(first.expect("in scope"), (3, key(4)));
        let after = super::next_position(STUDY, 7, Some((3, key(4))), &item(cursor(7, 5, 2), 2));
        assert_eq!(after.expect("ahead"), (5, key(2)));

        let foreign = OutboxCursor::new(StudyId::new(2), 7, 3, key(4));
        for wrong in [foreign, cursor(8, 3, 4)] {
            let scope = refusal(super::next_position(STUDY, 7, None, &item(wrong, 4)));
            assert!(scope.contains("not scoped"), "{scope}");
        }
        let mismatch = refusal(super::next_position(
            STUDY,
            7,
            None,
            &item(cursor(7, 3, 4), 5),
        ));
        assert!(mismatch.contains("disagrees"), "{mismatch}");
        for previous in [(3, key(4)), (4, key(1))] {
            let stalled = refusal(super::next_position(
                STUDY,
                7,
                Some(previous),
                &item(cursor(7, 3, 4), 4),
            ));
            assert!(stalled.contains("did not advance"), "{stalled}");
        }
    }

    #[test]
    fn a_page_continues_only_after_its_own_last_item() {
        let last = cursor(7, 3, 4);
        assert_eq!(
            super::continuation((false, None), Some(last), 7).expect("the end"),
            None
        );
        assert_eq!(
            super::continuation((false, None), None, 7).expect("an empty end"),
            None
        );
        assert_eq!(
            super::continuation((true, Some(last)), Some(last), 7).expect("go on"),
            Some(last)
        );
        let refusals = [
            ((false, Some(last)), Some(last), "after recovery ended"),
            ((true, None), Some(last), "omitted"),
            ((true, Some(cursor(7, 2, 4))), Some(last), "does not follow"),
            (
                (true, Some(cursor(8, 3, 4))),
                Some(cursor(8, 3, 4)),
                "does not follow",
            ),
            ((true, Some(last)), None, "without records"),
        ];
        for (page, page_last, expected) in refusals {
            let message = refusal(super::continuation(page, page_last, 7));
            assert!(message.contains(expected), "{message}");
        }
    }
}
