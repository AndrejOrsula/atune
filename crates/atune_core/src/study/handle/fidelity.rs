use super::Study;
use crate::error::Result;
use crate::id::{StudyId, TrialId, TrialNumber};
use crate::storage::{Cursor, Storage};
use crate::study::{ForkOrigin, StudyView, ledger, lineage};
use crate::trial::TrialDelta;
use std::collections::BTreeMap;

fn read_fork_base(storage: &dyn Storage, study: StudyId, trial: TrialId) -> Result<u64> {
    let origin = lineage::LINEAGE_STATE.read::<ForkOrigin>(storage, study, trial)?;
    Ok(ledger::charge_base(origin.as_ref()))
}

impl Study {
    /// The fidelity this study has consumed, in its declared
    /// [`ResourceUnit`](crate::study::ResourceUnit): the view's tally, which
    /// charges the trials synced since the last call and reads each reporting
    /// trial's `atune.lineage` record once.
    ///
    /// The tally is exact for the locked view. Another sync since ask's
    /// clone can only increase it: bases are fixed, highest steps only grow,
    /// and trials are never removed. A newer tally can stop asking earlier
    /// but can never undercharge the snapshot used by the budget check.
    pub(super) fn fidelity_used(&self) -> Result<u64> {
        self.lock_view()?
            .fidelity_used(|trial| read_fork_base(self.storage.as_ref(), self.id, trial))
    }

    /// `trial`'s fidelity charge base ([`charge_base`](crate::study::ledger::charge_base)), read from its
    /// `atune.lineage` record. The record is written once, at the claim, so
    /// the base is cached.
    pub(super) fn fork_base(&self, trial: TrialId) -> Result<u64> {
        self.lock_view()?.fork_base(trial, |trial| {
            read_fork_base(self.storage.as_ref(), self.id, trial)
        })
    }
}

#[cfg(test)]
pub(in crate::study) fn fidelity_used(view: &StudyView, base_of: impl Fn(TrialId) -> u64) -> u64 {
    view.all()
        .map(|trial| ledger::trained(trial, base_of(trial.id)))
        .fold(0_u64, u64::saturating_add)
}

/// The view and its optional budget tally share one lock and cursor.
///
/// A sync only marks the trials it changed; their charges, and the
/// `atune.lineage` reads behind them, wait for the next budget check. A
/// lineage record that cannot be read therefore fails that check, as it did
/// before the tally existed, and never a view sync, a finalization, or a load.
pub(super) struct CachedView {
    pub view: StudyView,
    bases: BTreeMap<TrialId, u64>,
    fidelity: Option<FidelityTally>,
}

impl CachedView {
    pub fn new(view: StudyView, budgeted: bool) -> Self {
        let fidelity = budgeted.then(|| {
            let mut tally = FidelityTally::default();
            tally.mark(view.all().map(|trial| (trial.id, trial.number)));
            tally
        });
        Self {
            view,
            bases: BTreeMap::new(),
            fidelity,
        }
    }

    pub fn apply(&mut self, deltas: Vec<TrialDelta>, cursor: Cursor) -> Result<()> {
        let changed: Vec<_> = self
            .fidelity
            .as_ref()
            .map(|_| {
                deltas
                    .iter()
                    .map(|delta| (delta.trial.id, delta.trial.number))
                    .collect()
            })
            .unwrap_or_default();
        self.view.apply(deltas, cursor)?;
        if let Some(tally) = &mut self.fidelity {
            tally.mark(changed);
        }
        Ok(())
    }

    pub fn fork_base(
        &mut self,
        trial: TrialId,
        mut read_base: impl FnMut(TrialId) -> Result<u64>,
    ) -> Result<u64> {
        cached_base(&mut self.bases, trial, &mut read_base)
    }

    /// The fidelity the view has consumed, charging the trials marked since
    /// the last call; `0` without a budget.
    ///
    /// # Errors
    ///
    /// The first failed lineage read. Nothing is charged then, and every
    /// marked trial stays marked for the next call.
    pub fn fidelity_used(
        &mut self,
        mut read_base: impl FnMut(TrialId) -> Result<u64>,
    ) -> Result<u64> {
        let Some(tally) = &mut self.fidelity else {
            return Ok(0);
        };
        let bases = &mut self.bases;
        tally.charge(&self.view, |trial| {
            cached_base(bases, trial, &mut read_base)
        })?;
        Ok(tally.total())
    }
}

fn cached_base(
    bases: &mut BTreeMap<TrialId, u64>,
    trial: TrialId,
    read_base: &mut impl FnMut(TrialId) -> Result<u64>,
) -> Result<u64> {
    if let Some(base) = bases.get(&trial) {
        return Ok(*base);
    }
    let base = read_base(trial)?;
    bases.insert(trial, base);
    Ok(base)
}

#[derive(Default)]
struct FidelityTally {
    charges: BTreeMap<TrialId, u64>,
    /// At most 2^64 distinct trial identities, each charged at most
    /// `u64::MAX`: u128 keeps replacement subtraction exact even after the
    /// externally reported total saturates.
    total: u128,
    /// Trials synced since the last charge, by number for the view lookup.
    marked: BTreeMap<TrialId, TrialNumber>,
}

impl FidelityTally {
    fn mark(&mut self, trials: impl IntoIterator<Item = (TrialId, TrialNumber)>) {
        self.marked.extend(trials);
    }

    fn charge(
        &mut self,
        view: &StudyView,
        mut base_of: impl FnMut(TrialId) -> Result<u64>,
    ) -> Result<()> {
        // Resolve every fallible read before committing charges. A failed
        // read leaves the total and the marks untouched; successful base reads
        // may stay cached because lineage is immutable after claim.
        let charges: Vec<_> = self
            .marked
            .values()
            .filter_map(|number| view.get(*number))
            .filter(|trial| !trial.intermediates.is_empty())
            .map(|trial| Ok((trial.id, ledger::trained(trial, base_of(trial.id)?))))
            .collect::<Result<_>>()?;
        for (trial, charge) in charges {
            let previous = self.charges.insert(trial, charge).unwrap_or(0);
            self.total = self.total - u128::from(previous) + u128::from(charge);
        }
        self.marked.clear();
        Ok(())
    }

    fn total(&self) -> u64 {
        u64::try_from(self.total).unwrap_or(u64::MAX)
    }
}

#[cfg(test)]
mod tests {
    use super::{CachedView, FidelityTally};
    use crate::clock::ManualClock;
    use crate::error::Error;
    use crate::id::{StudyId, TrialId, TrialNumber};
    use crate::storage::{Cursor, MemStorage, Storage};
    use crate::study::{Budget, Direction, Study, StudyConfig, StudyView, handle};
    use crate::trial::{FrozenTrial, Intermediate, TrialDelta};
    use std::collections::BTreeMap;
    use std::sync::Arc;

    fn trial(number: u64, steps: &[u64]) -> FrozenTrial {
        let mut trial = FrozenTrial::new(
            TrialId::new(number + 1),
            TrialNumber::new(number),
            StudyId::new(1),
            0,
        );
        trial.intermediates = steps
            .iter()
            .map(|step| Intermediate {
                step: *step,
                values: vec![1.0],
            })
            .collect();
        trial
    }

    fn empty() -> StudyView {
        StudyView::new(StudyId::new(1), vec![Direction::Minimize], None)
    }

    #[test]
    fn fidelity_accounting_visits_only_changed_trials() {
        let mut view = empty();
        for number in 0..128 {
            view.upsert(trial(number, &[4]));
        }
        let mut tally = FidelityTally::default();
        tally.mark(view.all().map(|trial| (trial.id, trial.number)));
        let mut visits = 0;
        tally
            .charge(&view, |_| {
                visits += 1;
                Ok(0)
            })
            .unwrap();
        assert_eq!(visits, 128);
        assert_eq!(tally.total(), 512);
        visits = 0;
        for _ in 0..8 {
            tally
                .charge(&view, |_| {
                    visits += 1;
                    Ok(0)
                })
                .unwrap();
            assert_eq!(tally.total(), 512);
        }
        assert_eq!(visits, 0, "unchanged asks must not revisit charged trials");
        let changed = trial(64, &[4, 9]);
        tally.mark([(changed.id, changed.number)]);
        view.upsert(changed);
        tally
            .charge(&view, |_| {
                visits += 1;
                Ok(0)
            })
            .unwrap();
        assert_eq!(visits, 1);
        assert_eq!(tally.total(), 517);
    }

    #[test]
    fn fidelity_cache_matches_full_walk_across_syncs_and_begin_load() {
        let bases = BTreeMap::from([(TrialId::new(2), 8), (TrialId::new(3), 12)]);
        let base = |id| bases.get(&id).copied().unwrap_or(0);
        let mut cache = CachedView::new(empty(), true);
        let mut full = empty();
        let mut reads = BTreeMap::<TrialId, usize>::new();
        let batches = [
            vec![trial(0, &[4, 8]), trial(1, &[])],
            // A fork's claim precedes its first report. Do not cache a
            // missing lineage record while the trial is still waiting.
            vec![trial(0, &[4, 8, 16]), trial(1, &[6])],
            vec![trial(1, &[6, 12]), trial(2, &[14]), trial(3, &[6])],
            // A report below the previous maximum and a rewritten report
            // must leave that trial's charge unchanged.
            vec![trial(1, &[6, 12, 9]), trial(2, &[18]), trial(4, &[])],
            vec![],
            vec![trial(4, &[u64::MAX]), trial(5, &[u64::MAX])],
            vec![trial(4, &[u64::MAX]), trial(2, &[u64::MAX])],
        ];
        for (index, trials) in batches.into_iter().enumerate() {
            let deltas: Vec<_> = trials
                .into_iter()
                .map(|trial| {
                    full.upsert(trial.clone());
                    TrialDelta::new(u64::try_from(index + 1).unwrap(), trial)
                })
                .collect();
            cache
                .apply(deltas, Cursor::new(u64::try_from(index + 1).unwrap()))
                .unwrap();
            let used = cache
                .fidelity_used(|id| {
                    *reads.entry(id).or_default() += 1;
                    Ok(base(id))
                })
                .unwrap();
            assert_eq!(used, handle::fidelity_used(&full, base));
            let mut load_reads = 0;
            let mut loaded = CachedView::new(full.clone(), true);
            let loaded_used = loaded
                .fidelity_used(|id| {
                    load_reads += 1;
                    Ok(base(id))
                })
                .unwrap();
            assert_eq!(loaded_used, used);
            assert_eq!(
                load_reads,
                full.all()
                    .filter(|trial| !trial.intermediates.is_empty())
                    .count()
            );
        }
        assert_eq!(
            cache
                .fidelity_used(|_| panic!("nothing is marked"))
                .unwrap(),
            u64::MAX
        );
        assert_eq!(reads.len(), 6);
        assert!(reads.values().all(|count| *count == 1));
        // Fan execution and budget accounting share the lineage cache.
        assert_eq!(
            cache
                .fork_base(TrialId::new(2), |_| panic!("base already cached"))
                .unwrap(),
            8
        );
    }

    #[test]
    fn fidelity_cache_does_no_accounting_without_a_budget() {
        let mut view = empty();
        view.upsert(trial(0, &[8]));
        let mut cache = CachedView::new(view, false);
        cache
            .apply(vec![TrialDelta::new(1, trial(0, &[8, 16]))], Cursor::new(1))
            .unwrap();
        assert_eq!(
            cache
                .fidelity_used(|_| panic!("unbudgeted check read lineage"))
                .unwrap(),
            0
        );
        assert!(cache.fidelity.is_none());
        assert!(cache.bases.is_empty());
        assert_eq!(
            cache
                .view
                .get(TrialNumber::new(0))
                .unwrap()
                .intermediates
                .len(),
            2
        );
    }

    #[test]
    fn a_failed_lineage_read_fails_only_the_budget_check_and_is_retried_once() {
        let mut cache = CachedView::new(empty(), true);
        let deltas = vec![
            TrialDelta::new(1, trial(0, &[8])),
            TrialDelta::new(2, trial(1, &[12])),
        ];
        // The sync reads no lineage, so a bad record cannot stop the view, a
        // finalization, or a load.
        cache.apply(deltas, Cursor::new(2)).unwrap();
        assert_eq!(cache.view.cursor(), Cursor::new(2));
        assert_eq!(cache.view.len(), 2);
        let error = cache
            .fidelity_used(|id| {
                if id == TrialId::new(2) {
                    Err(Error::Storage("injected lineage read failure".into()))
                } else {
                    Ok(0)
                }
            })
            .unwrap_err();
        assert!(error.to_string().contains("injected lineage read failure"));
        assert_eq!(
            cache
                .fidelity_used(|id| {
                    assert_eq!(id, TrialId::new(2), "successful base read remains cached");
                    Ok(0)
                })
                .unwrap(),
            20
        );
        assert_eq!(
            cache
                .fidelity_used(|_| panic!("charged trials are not read again"))
                .unwrap(),
            20
        );
        let error = cache
            .apply(vec![TrialDelta::new(1, trial(0, &[24]))], Cursor::new(1))
            .unwrap_err();
        assert!(matches!(error, Error::Conflict(_)));
        assert_eq!(
            cache
                .fidelity_used(|_| panic!("a refused sync marks nothing"))
                .unwrap(),
            20
        );
        assert_eq!(cache.view.cursor(), Cursor::new(2));
    }

    #[test]
    fn fidelity_budget_tracks_reports_and_begin_load_with_older_view_clones() {
        let storage: Arc<dyn Storage> = Arc::new(MemStorage::new());
        let builder = || {
            Study::builder()
                .storage(Arc::clone(&storage))
                .clock(Arc::new(ManualClock::new(0)))
                .budget(Budget::default().with_fidelity_units(12))
        };
        let study = builder()
            .create(StudyConfig::new("incremental-fidelity"))
            .unwrap();
        let mut first = study.ask().unwrap().unwrap();
        first.report(4, &[1.0]).unwrap();
        let old = study.view().unwrap();
        assert_eq!(study.fidelity_used().unwrap(), 4);
        first.report(8, &[1.0]).unwrap();
        let new = study.view().unwrap();
        assert_eq!(
            study.fidelity_used().unwrap(),
            handle::fidelity_used(&new, |_| 0)
        );
        assert_eq!(study.fidelity_used().unwrap(), 8);
        assert_eq!(handle::fidelity_used(&old, |_| 0), 4);

        // Builder::load really syncs from BEGIN. Its first unchanged view
        // must keep the initialized tally instead of dropping old charges.
        let loaded = builder().load(study.id()).unwrap();
        assert_eq!(loaded.fidelity_used().unwrap(), 8);
        assert_eq!(handle::fidelity_used(&loaded.view().unwrap(), |_| 0), 8);
        let mut second = loaded.ask().unwrap().unwrap();
        second.report(4, &[1.0]).unwrap();
        assert!(loaded.ask().unwrap().is_none());
        assert_eq!(loaded.fidelity_used().unwrap(), 12);
        assert_eq!(loaded.resource_ledger().unwrap().total, 12);
        assert!(study.ask().unwrap().is_none());
        assert_eq!(study.fidelity_used().unwrap(), 12);
    }
}
