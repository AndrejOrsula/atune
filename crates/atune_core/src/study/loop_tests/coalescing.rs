//! Lease renewal coalescing: one handle renews every live trial lease it holds
//! through one batched storage call per tick.

use super::support::{HookedStorage, LeaseHooks};
use crate::clock::ManualClock;
use crate::error::Error;
use crate::storage::Storage;
use crate::study::{Budget, Study, StudyConfig};
use std::sync::Arc;
use std::sync::atomic::Ordering;

const LIVE: usize = 4;

fn hooked_study(hooks: &Arc<LeaseHooks>, name: &str) -> (Arc<HookedStorage>, Study) {
    let storage = Arc::new(HookedStorage::new(hooks));
    let study = Study::builder()
        .storage(Arc::<HookedStorage>::clone(&storage))
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::new_with_trials(LIVE as u64))
        .create(StudyConfig::new(name))
        .unwrap();
    (storage, study)
}

/// Every renewal of a handle's live trials goes through `renew_batch`, and
/// each batch that starts once they are all live carries every one of them.
#[test]
fn one_handle_renews_all_its_live_trials_in_one_batch_per_tick() {
    let hooks = Arc::new(LeaseHooks::default());
    let (_storage, study) = hooked_study(&hooks, "coalesced-renewal");
    let live: Vec<_> = (0..LIVE).map(|_| study.ask().unwrap().unwrap()).collect();

    let seen = hooks.progress();
    let progress = hooks.wait_until("three ticks of every live trial", |progress| {
        progress.renewals >= seen.renewals + 3 * LIVE
    });

    assert_eq!(progress.unbatched, 0, "a renewal bypassed the batch");
    let batches = progress.batches - seen.batches;
    assert!(batches >= 2, "{batches} batches carried the renewals");
    assert_eq!(
        progress.batched - seen.batched,
        batches * LIVE,
        "a batch that began with {LIVE} live trials left one out"
    );
    for ctx in live {
        study.tell(ctx, 1.0.into()).unwrap();
    }
}

/// A lease the backend fences inside a batch is lost for its own trial only;
/// the other live trials keep renewing in the following batches.
#[test]
fn a_fenced_lease_in_a_batch_loses_only_its_own_trial() {
    let hooks = Arc::new(LeaseHooks::default());
    let (storage, study) = hooked_study(&hooks, "fenced-in-batch");
    let live: Vec<_> = (0..LIVE).map(|_| study.ask().unwrap().unwrap()).collect();

    hooks.renew_fenced.store(1, Ordering::SeqCst);
    let fenced = hooks.wait_until("the injected fence", |_| {
        hooks.renew_fenced.load(Ordering::SeqCst) == 0
    });
    hooks.wait_until("two more ticks of the survivors", |progress| {
        progress.renewals >= fenced.renewals + 2 * LIVE
    });

    let lost: Vec<bool> = live
        .iter()
        .map(|ctx| matches!(ctx.handoff_token(), Err(Error::LeaseLost)))
        .collect();
    assert_eq!(
        lost.iter().filter(|lost| **lost).count(),
        1,
        "exactly the fenced trial lost its lease: {lost:?}"
    );
    let lifecycle = storage.trial_lifecycle().unwrap();
    let heartbeats = || -> Vec<u64> {
        live.iter()
            .map(|ctx| lifecycle.observe(ctx.meta().id).unwrap().heartbeat_seq())
            .collect()
    };
    let before = heartbeats();
    let at = hooks.progress().renewals;
    hooks.wait_until("two more ticks of the survivors", |progress| {
        progress.renewals >= at + 2 * (LIVE - 1)
    });
    for ((before, after), lost) in before.iter().zip(heartbeats()).zip(&lost) {
        assert_eq!(
            after > *before,
            !lost,
            "only a live lease renews: {before} then {after}"
        );
    }
    for (ctx, lost) in live.into_iter().zip(lost) {
        if !lost {
            study.tell(ctx, 1.0.into()).unwrap();
        }
    }
}
