//! Public read-only observation API for the study viewer.
//!
//! Renderer-neutral: nothing here names an egui type. The viewer's charts
//! paint an observation through [`EguiChartsExt`](crate::EguiChartsExt).

use crate::data;
use crate::derived::Derived;
use atune_core::id::TrialNumber;
use atune_core::study::{StudySnapshot, StudyView};
use core::mem;

/// A read-only observation of one study in the viewer's display model.
///
/// The seam other crates use to show a study they own without handing the
/// viewer any mutable optimizer state: build it from a hydrated
/// [`StudySnapshot`](atune_core::study::StudySnapshot),
/// [`update`](Self::update) it with each new snapshot the owner takes, and
/// paint it with the viewer's own charts through
/// [`EguiChartsExt`](crate::EguiChartsExt). Each chart's geometry is derived on
/// its first paint and kept until an update moves what it plots, so
/// repainting an unchanged observation derives nothing.
///
/// Two observations are equal when they observe equal studies; the kept
/// geometry is not part of an observation's value, and a clone starts without
/// it.
#[derive(Debug)]
pub struct StudyObservation {
    data: data::StudyData,
    derived: Derived,
}

impl StudyObservation {
    /// Builds the display model from one snapshot. `name` labels the study and
    /// `source` describes where the observation came from.
    #[must_use]
    pub fn new(
        name: impl Into<String>,
        source: impl Into<String>,
        snapshot: &StudySnapshot,
    ) -> Self {
        Self {
            data: data::StudyData::observed(name.into(), source.into(), snapshot),
            derived: Derived::default(),
        }
    }

    /// Brings the observation up to `snapshot`, a later snapshot of the same
    /// study in which only the trials numbered in `changed` differ from the
    /// one it last observed — the trials the owner touched since.
    ///
    /// A revision costs its delta, not the study: it copies the changed
    /// trials and keeps the rest. The history and Pareto geometry stays while
    /// no changed trial moves a plotted value (a new running trial, a report,
    /// a pause, a failure) and is derived again on the next paint otherwise,
    /// since both charts normalize every point over the whole study. A
    /// snapshot that cannot be the successor — another study or objective
    /// count, a changed trial it lacks, a new trial `changed` misses — is
    /// observed from scratch, as [`new`](Self::new) would.
    pub fn update(
        &mut self,
        snapshot: &StudySnapshot,
        changed: impl IntoIterator<Item = TrialNumber>,
    ) {
        match self.data.update(snapshot, changed) {
            Some(charts) => self.derived.forget(charts),
            None => {
                *self = Self::new(
                    mem::take(&mut self.data.name),
                    mem::take(&mut self.data.source),
                    snapshot,
                );
            }
        }
    }

    /// The observed trials.
    #[must_use]
    pub fn view(&self) -> &StudyView {
        &self.data.view
    }

    /// The display model and the chart geometry kept for it, which the
    /// viewer's charts paint.
    pub(crate) fn charted(&self) -> (&data::StudyData, &Derived) {
        (&self.data, &self.derived)
    }
}

impl Clone for StudyObservation {
    fn clone(&self) -> Self {
        Self {
            data: self.data.clone(),
            derived: Derived::default(),
        }
    }
}

impl PartialEq for StudyObservation {
    fn eq(&self, other: &Self) -> bool {
        self.data == other.data
    }
}

#[cfg(all(test, not(target_arch = "wasm32"), feature = "system"))]
mod tests {
    use super::StudyObservation;
    use crate::data::StudyData;
    use crate::data::test_support::copy_fixture;
    use atune_core::id::StudyId;
    use atune_core::storage::{JournalStorage, Storage};
    use atune_core::study::StudyReader;
    use std::sync::Arc;

    /// An observation carries the view its charts paint and none of the
    /// analysis the viewer's other views read, which its owner would otherwise
    /// recompute on every snapshot.
    #[test]
    fn an_observation_skips_the_analysis_it_never_paints() {
        let fixture = copy_fixture("single.atj");
        let storage = Arc::new(
            JournalStorage::try_new_read_only(fixture.path()).expect("open copied fixture"),
        );
        let reader =
            StudyReader::try_new(Arc::clone(&storage) as Arc<dyn Storage>, StudyId::new(0))
                .expect("hydrate copied canonical fixture");
        let snapshot = reader.snapshot();
        let loaded = StudyData::try_new("s".to_owned(), "f".to_owned(), snapshot)
            .expect("the viewer's own model");
        assert!(!loaded.importances.is_empty() && !loaded.findings.is_empty());

        let observation = StudyObservation::new("s", "f", snapshot);
        assert!(observation.data.importances.is_empty());
        assert!(observation.data.findings.is_empty());
        assert_eq!(observation.view(), &loaded.view);
        assert_eq!(observation.data.consistency, loaded.consistency);
        assert_eq!(observation.data.policies, loaded.policies);
        assert_eq!(observation.clone(), observation);
    }
}

#[cfg(test)]
mod update_tests {
    use super::StudyObservation;
    use crate::data::copies;
    use crate::geometry::history::HistoryGeometry;
    use crate::geometry::pareto::ParetoGeometry;
    use atune_core::error::Result;
    use atune_core::id::TrialNumber;
    use atune_core::objective::TrialCtx;
    use atune_core::space::Scale;
    use atune_core::storage::MemStorage;
    use atune_core::study::{Direction, Study, StudyConfig, StudySnapshot};
    use core::mem;
    use std::sync::Arc;

    fn study(storage: &Arc<MemStorage>, objectives: usize) -> Result<Study> {
        Study::builder()
            .storage(Arc::<MemStorage>::clone(storage))
            .create(
                StudyConfig::new("update")
                    .with_directions(vec![Direction::Minimize; objectives])?,
            )
    }

    /// Asks for a trial and suggests its one parameter.
    fn ask(study: &Study) -> Result<Option<TrialCtx<'_>>> {
        let Some(mut ctx) = study.ask()? else {
            return Ok(None);
        };
        ctx.suggest_f64("x", 0.0..=1.0, Scale::Linear)?;
        Ok(Some(ctx))
    }

    fn observe(snapshot: &StudySnapshot) -> StudyObservation {
        StudyObservation::new("update", "test", snapshot)
    }

    /// The charts' geometry as a painted observation holds it.
    fn charts(
        observation: &StudyObservation,
    ) -> (Option<(usize, HistoryGeometry)>, ParetoGeometry) {
        let data = &observation.data;
        let derived = &observation.derived;
        (
            derived
                .history(data)
                .map(|history| (history.points, history.geometry.clone())),
            derived.pareto(data).clone(),
        )
    }

    /// A revision copies the trials it changed, not the study, and a change
    /// the charts cannot see leaves their painted geometry in place.
    #[test]
    fn a_revision_copies_only_the_trials_it_changed() {
        let storage = Arc::new(MemStorage::new());
        let study = study(&storage, 1).unwrap();
        for value in 0..30 {
            let ctx = ask(&study).unwrap().unwrap();
            study.tell(ctx, f64::from(value).into()).unwrap();
        }
        let mut observation = observe(&study.snapshot().unwrap());
        let painted = observation
            .derived
            .history(&observation.data)
            .unwrap()
            .geometry
            .markers
            .as_ptr();
        assert_eq!(copies::take(), 30);

        let ctx = ask(&study).unwrap().unwrap();
        let number = ctx.meta().number;
        observation.update(&study.snapshot().unwrap(), [number]);
        assert_eq!(copies::take(), 1, "a new running trial copies itself only");
        let kept = observation.derived.history(&observation.data).unwrap();
        assert_eq!(
            kept.geometry.markers.as_ptr(),
            painted,
            "a running trial is not charted"
        );

        study.tell(ctx, (-1.0).into()).unwrap();
        let snapshot = study.snapshot().unwrap();
        observation.update(&snapshot, [number]);
        assert_eq!(copies::take(), 1, "a finished trial copies itself only");
        let fresh = observe(&snapshot);
        assert_eq!(observation, fresh);
        assert_eq!(charts(&observation), charts(&fresh));
        assert_eq!(charts(&observation).0.map(|(points, _)| points), Some(31));
    }

    /// `objectives` scripted objective values drawn from `roll`.
    fn values(roll: u64, objectives: usize) -> Vec<f64> {
        (0..objectives)
            .map(|objective| {
                let bits = (roll >> (8 * objective + 3)) % 97;
                f64::from(u8::try_from(bits).unwrap_or(0)) / 7.0
            })
            .collect()
    }

    /// Ends or advances `ctx` as `kind` says: a report that keeps it open, a
    /// prune, a failure, a constrained completion, or a plain completion.
    /// Returns the trial when it stays open.
    fn finish<'a>(
        study: &'a Study,
        mut ctx: TrialCtx<'a>,
        kind: u64,
        values: &[f64],
    ) -> Result<Option<TrialCtx<'a>>> {
        let outcome = || values.to_vec().into();
        match kind {
            0 => ctx.report(2, values).map(|()| Some(ctx)),
            1 => ctx
                .report(1, values)
                .and_then(|()| study.tell_pruned(ctx))
                .map(|()| None),
            2 => study.tell_failed(ctx, "scripted").map(|()| None),
            3 => ctx
                .record_constraints(&[values[0] - 6.0])
                .and_then(|()| study.tell(ctx, outcome()))
                .map(|()| None),
            _ => study.tell(ctx, outcome()).map(|()| None),
        }
    }

    /// One step of a scripted run: a new trial, or what [`finish`] does to an
    /// open one.
    fn step<'a>(
        study: &'a Study,
        objectives: usize,
        open: &mut Vec<TrialCtx<'a>>,
        touched: &mut Vec<TrialNumber>,
        roll: u64,
    ) -> Result<()> {
        if open.len() < 2 || roll.is_multiple_of(7) {
            if let Some(ctx) = ask(study)? {
                touched.push(ctx.meta().number);
                open.push(ctx);
            }
            return Ok(());
        }
        let ctx = open.remove(usize::try_from(roll / 7).unwrap_or(0) % open.len());
        touched.push(ctx.meta().number);
        open.extend(finish(study, ctx, roll % 6, &values(roll, objectives))?);
        Ok(())
    }

    /// A painted observation updated after every few scripted steps — new,
    /// reporting, pruned, failed, constrained and completed trials, one or
    /// two objectives — always equals, charts included, the observation built
    /// from scratch from the latest snapshot.
    #[test]
    fn updates_fold_to_the_observation_of_the_latest_snapshot() {
        for objectives in [1, 2] {
            let storage = Arc::new(MemStorage::new());
            let study = study(&storage, objectives).unwrap();
            let mut observation = observe(&study.snapshot().unwrap());
            let mut open = Vec::new();
            let mut touched = Vec::new();
            let mut state = 0x9e37_79b9_7f4a_7c15_u64;
            for round in 0..120_u32 {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                step(&study, objectives, &mut open, &mut touched, state >> 11).unwrap();
                if round.is_multiple_of(3) {
                    continue;
                }
                let snapshot = study.snapshot().unwrap();
                observation.update(&snapshot, mem::take(&mut touched));
                let fresh = observe(&snapshot);
                assert_eq!(observation, fresh, "{objectives} objectives, round {round}");
                assert_eq!(charts(&observation), charts(&fresh), "round {round}");
            }
            let view = observation.view();
            assert!(view.completed().count() > 10 && view.failed().count() > 0);
            assert!(
                view.visible().count() > view.completed().count(),
                "some pruned"
            );
        }
    }

    /// A new `objectives`-objective study in `storage` with three completed
    /// trials, and its snapshot.
    fn completed(storage: &Arc<MemStorage>, objectives: usize) -> Result<(Study, StudySnapshot)> {
        let study = study(storage, objectives)?;
        for value in 0..3 {
            let Some(ctx) = ask(&study)? else { break };
            study.tell(ctx, vec![f64::from(value); objectives].into())?;
        }
        let snapshot = study.snapshot()?;
        Ok((study, snapshot))
    }

    /// A snapshot that cannot follow the observed one is observed from
    /// scratch, keeping the observation's name and source.
    #[test]
    fn a_snapshot_that_cannot_follow_is_observed_from_scratch() {
        let storage = Arc::new(MemStorage::new());
        let (first, start) = completed(&storage, 1).unwrap();
        let (_, other_study) = completed(&storage, 1).unwrap();
        assert_ne!(other_study.view().study(), start.view().study());
        let (_, other_directions) = completed(&Arc::new(MemStorage::new()), 2).unwrap();
        assert_eq!(other_directions.view().study(), start.view().study());

        let ctx = ask(&first).unwrap().unwrap();
        let running = first.snapshot().unwrap();
        let number = ctx.meta().number;
        first.tell(ctx, 9.0.into()).unwrap();
        let finished = first.snapshot().unwrap();
        assert_eq!(running.view().len(), finished.view().len());

        let cases: [(&StudySnapshot, &StudySnapshot, &[TrialNumber]); 5] = [
            (&start, &other_study, &[]),
            (&start, &other_directions, &[]),
            (&start, &finished, &[]),
            (&start, &start, &[TrialNumber::new(99)]),
            (&finished, &running, &[]),
        ];
        for (index, (from, to, changed)) in cases.into_iter().enumerate() {
            let mut observation = observe(from);
            charts(&observation);
            observation.update(to, changed.iter().copied());
            let fresh = observe(to);
            assert_eq!(observation, fresh, "case {index}");
            assert_eq!(charts(&observation), charts(&fresh), "case {index}");
        }
        let mut observation = observe(&running);
        observation.update(&finished, [number]);
        assert_eq!(observation, observe(&finished), "the successor folds in");
    }
}
