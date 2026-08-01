//! Transfer / warm-start: seed a fresh study from a prior study's history.
//!
//! A new study starts cold — its history is empty, so a history-reading sampler
//! ([`Tpe`](crate::sampler::Tpe), the feature-gated `GpEi`/`Cmaes`/`Carbs`, …)
//! spends its first trials exploring blind. **Warm-start** carries a related
//! prior study's *already-evaluated* configurations across so the new study's
//! sampler models them from trial zero.
//!
//! # No new sampler seam is needed
//!
//! Every view-reading sampler recomputes its model from
//! [`StudyView::completed`](crate::study::StudyView) on each `ask`, so
//! warm-start is just **writing the prior's completed trials into the new
//! study's storage as completed trials**. This is deliberately *not*
//! [`Study::enqueue`](crate::study::Study::enqueue): an enqueued config is one
//! the loop **re-evaluates**, spending budget and recomputing the objective;
//! warm-start injects the already-known value as finished history and runs
//! nothing.
//!
//! # The write-path
//!
//! [`seed_study`] mirrors the raw [`Storage`] sequence the Optuna importer uses
//! to replay a completed trial (`optuna_compat::import`): `create_trial` →
//! `write_params` →
//! `report` (the intermediate curve) → `set_values` → `try_transition`
//! (`Waiting → Running → Complete`). It never routes through `ask`/`tell`,
//! which would re-sample the parameters and discard the ones the prior study
//! recorded.
//!
//! # What is carried, and what is skipped
//!
//! - **Only `Complete` trials.** The source is
//!   [`StudyView::completed`](crate::study::StudyView), which excludes
//!   `Running`/`Failed`/`Waiting` **and `Pruned`**. A pruned trial's
//!   "objective" is a partial-curve proxy, not a value the configuration ever
//!   actually achieved, so injecting it as *completed* history would teach the
//!   new sampler a number that never happened; pruned trials are therefore not
//!   seeded.
//! - **Stable order.** Trials are seeded in prior-trial-**number** order
//!   (`completed()` iterates the view's number-keyed `BTreeMap`), so the seeded
//!   study is replayable and seeding twice yields identical storage state.
//! - **Faithful values.** Each trial's parameters, the distribution each was
//!   drawn from, its intermediate curve and its final objective vector are
//!   carried verbatim; nothing is re-derived.
//! - **Graceful on a space mismatch.** The destination's declared space is not
//!   re-imposed here — a prior trial's own recorded distributions are written,
//!   and the study-wide compatibility gate on
//!   [`Storage::write_params`](crate::storage::Storage) accepts numeric bound
//!   drift. A prior trial whose objective **arity** disagrees with the
//!   destination's direction count, or whose distributions the gate rejects, is
//!   **skipped** (not counted, never a panic), not aborted — so a partially
//!   compatible prior still contributes what it can.

use atune_core::error::Result;
use atune_core::id::StudyId;
use atune_core::storage::{Cursor, Storage};
use atune_core::study::StudyView;
use atune_core::trial::{FrozenTrial, TrialState};

/// Seeds `into`'s study `into_study` from the `Complete` trials of `prior`'s
/// study `prior_study`, and returns how many trials were seeded.
///
/// Call this **before** running the new study's loop: the seeded trials take
/// contiguous trial numbers `0..seeded`, and the study's own trials continue
/// after them, so a history-reading sampler sees the warm prior on its very
/// first `ask`.
///
/// Both handles are the raw [`Storage`] seam, so this is testable against an
/// in-memory backend and works across backends: the prior can be a journal, a
/// `SQLite` database or a remote server (open it with
/// [`open_storage`](crate::open_storage), or use [`seed_from_spec`]) while the
/// destination is any storage the new study runs on.
///
/// See the [module docs](self) for exactly what is carried and what is skipped.
///
/// # Errors
///
/// [`Error::NotFound`](crate::Error) if either study does not exist, and any
/// backend fault from reading the prior ([`sync`](crate::storage::Storage)) or
/// creating a destination trial. A prior trial that merely cannot be
/// represented in the destination (arity or distribution mismatch) is skipped,
/// not raised.
pub fn seed_study(
    prior: &dyn Storage,
    prior_study: StudyId,
    into: &dyn Storage,
    into_study: StudyId,
) -> Result<usize> {
    // Build a read view of the prior study, exactly as `StudyBuilder::load`
    // does: config for the directions/space, then a full sync from the start.
    let prior_cfg = prior.study_config(prior_study)?;
    let mut view = StudyView::new(
        prior_study,
        prior_cfg.directions().to_vec(),
        prior_cfg.space().cloned(),
    );
    let (deltas, cursor) = prior.sync(prior_study, Cursor::BEGIN)?;
    view.apply(deltas, cursor)?;

    // The destination's objective arity: a prior whose objective vector is a
    // different width is not a compatible warm-start source, trial by trial.
    let into_arity = into.study_config(into_study)?.directions().len();

    let mut seeded = 0usize;
    // `completed()` yields `Complete` trials in trial-number order (the view's
    // `all` is a `BTreeMap` keyed by number), so the write order is stable and
    // the seeded study is replayable.
    for trial in view.completed() {
        if seed_one(into, into_study, trial, into_arity)? {
            seeded += 1;
        }
    }
    Ok(seeded)
}

/// Opens a prior storage from a spec string and seeds `into` from it.
///
/// The convenience over [`seed_study`] for the common case where the prior
/// lives in a file: `prior_spec` is any [`open_storage`](crate::open_storage)
/// spec (`":memory:"`, a `*.atj` journal, a `*.db` database, an
/// `atune://host:port` server). `prior_study` names the study within it — a
/// single-study file is [`StudyId::new(0)`](crate::id::StudyId).
///
/// # Errors
///
/// Whatever [`open_storage`](crate::open_storage) raises for a bad or
/// unsupported spec, plus everything [`seed_study`] can return.
pub fn seed_from_spec(
    prior_spec: &str,
    prior_study: StudyId,
    into: &dyn Storage,
    into_study: StudyId,
) -> Result<usize> {
    let prior = crate::open_storage(prior_spec)?;
    seed_study(prior.as_ref(), prior_study, into, into_study)
}

/// Writes one completed prior trial into `into` as a completed trial.
///
/// Returns `Ok(true)` when the trial was seeded, `Ok(false)` when it was
/// skipped (an arity or distribution mismatch), and `Err` only on a genuine
/// backend fault creating or transitioning the destination trial.
fn seed_one(
    into: &dyn Storage,
    into_study: StudyId,
    trial: &FrozenTrial,
    into_arity: usize,
) -> Result<bool> {
    // A `Complete` trial carries its final objective vector; skip a prior whose
    // objective arity disagrees with the destination's direction count.
    let Some(values) = trial.objective_value() else {
        return Ok(false);
    };
    if values.len() != into_arity {
        return Ok(false);
    }
    let values = values.to_vec();

    // The params batch: each recorded parameter paired with the distribution it
    // was drawn from. A parameter with no recorded distribution cannot be
    // replayed faithfully and is dropped.
    let mut batch = Vec::with_capacity(trial.params.len());
    for (name, value) in &trial.params {
        if let Some(dist) = trial.distributions.get(name) {
            batch.push((name.clone(), dist.clone(), *value));
        }
    }

    // Create the destination trial. A fault here is a real backend error, not a
    // per-trial mismatch, so it propagates.
    let id = into.create_trial(into_study, None)?.id;

    // `write_params` is all-or-nothing and study-wide compatibility-gated: a
    // prior whose recorded distributions clash with an already-seeded parameter
    // is rejected here. Treat that as "skip this trial" — leave it `Waiting`
    // (invisible to samplers via `completed()`) rather than abort the whole
    // seed or record a value-only, param-less point.
    if !batch.is_empty() && into.write_params(id, &batch).is_err() {
        return Ok(false);
    }

    // Carry the intermediate curve faithfully. Best-effort: a rejected report
    // only makes the seeded curve less complete, it never fails the seed.
    for (step, curve) in &trial.intermediates {
        let _ = into.report(id, *step, curve);
    }

    // Set the final objective, then walk `Waiting -> Running -> Complete`
    // through the legal transitions — the exact terminal-state path
    // `optuna_compat::import` uses for a completed trial.
    if into.set_values(id, &values).is_err() {
        return Ok(false);
    }
    let ran = into.try_transition(id, TrialState::Waiting, TrialState::Running)?;
    let done = ran && into.try_transition(id, TrialState::Running, TrialState::Complete)?;
    Ok(done)
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::float_cmp,
    reason = "tests may panic and compare exact constants"
)]
mod tests {
    use std::sync::Arc;

    use super::seed_study;
    use atune_core::id::StudyId;
    use atune_core::space::{Distribution, ParamValue};
    use atune_core::storage::{MemStorage, Storage};
    use atune_core::study::{Direction, StudyConfig};
    use atune_core::trial::TrialState;

    /// Builds a prior study with `values` completed trials, each carrying one
    /// float parameter `x` (drawn from `[0, 1]`) and one objective value.
    fn prior_with(storage: &dyn Storage, name: &str, points: &[(f64, f64)]) -> StudyId {
        let study = storage
            .create_study(StudyConfig::new(name).with_seed(7))
            .unwrap();
        let dist = Distribution::new_float(0.0, 1.0, false, None).unwrap();
        for (x, y) in points {
            let id = storage.create_trial(study, None).unwrap().id;
            storage
                .write_params(id, &[("x".to_owned(), dist.clone(), ParamValue::F64(*x))])
                .unwrap();
            storage.set_values(id, &[*y]).unwrap();
            assert!(
                storage
                    .try_transition(id, TrialState::Waiting, TrialState::Running)
                    .unwrap()
            );
            assert!(
                storage
                    .try_transition(id, TrialState::Running, TrialState::Complete)
                    .unwrap()
            );
        }
        study
    }

    /// A fresh single-objective destination study in a fresh backend.
    fn fresh_dest() -> (MemStorage, StudyId) {
        let storage = MemStorage::new();
        let study = storage.create_study(StudyConfig::new("dest")).unwrap();
        (storage, study)
    }

    /// A completed view over `storage`'s study `id`.
    fn view_of(storage: &dyn Storage, id: StudyId) -> atune_core::study::StudyView {
        let cfg = storage.study_config(id).unwrap();
        let mut view =
            atune_core::study::StudyView::new(id, cfg.directions().to_vec(), cfg.space().cloned());
        let (deltas, cursor) = storage
            .sync(id, atune_core::storage::Cursor::BEGIN)
            .unwrap();
        view.apply(deltas, cursor).unwrap();
        view
    }

    #[test]
    fn seeds_prior_completed_trials_with_params_values_and_count() {
        let prior_storage = MemStorage::new();
        let points = [(0.10, 1.0), (0.20, 2.0), (0.30, 3.0)];
        let prior = prior_with(&prior_storage, "prior", &points);

        let (dest_storage, dest) = fresh_dest();
        let seeded = seed_study(&prior_storage, prior, &dest_storage, dest).unwrap();
        assert_eq!(seeded, 3, "every completed prior trial is seeded");

        // The destination now holds the same completed trials, in the same
        // (trial-number) order, with the same params and values.
        let view = view_of(&dest_storage, dest);
        let seeded_trials: Vec<_> = view.completed().collect();
        assert_eq!(seeded_trials.len(), 3);
        for (trial, (x, y)) in seeded_trials.iter().zip(points.iter()) {
            assert_eq!(trial.params.get("x"), Some(&ParamValue::F64(*x)));
            assert_eq!(trial.single_objective_value(), Some(*y));
            assert!(matches!(
                trial.distributions.get("x"),
                Some(Distribution::Float { .. })
            ));
        }
        // Stable order: seeded numbers are contiguous from zero, in value order.
        let numbers: Vec<u64> = seeded_trials.iter().map(|t| t.number.get()).collect();
        assert_eq!(numbers, [0, 1, 2]);
    }

    #[test]
    fn a_seeded_study_sees_the_warm_history_before_any_new_trial() {
        let prior_storage = MemStorage::new();
        let prior = prior_with(
            &prior_storage,
            "prior",
            &[(0.1, 1.0), (0.5, 0.25), (0.9, 4.0)],
        );

        // Warm-start a fresh study, then load it through the public handle: the
        // sampler's view already carries the prior history, and `best` is the
        // prior's minimum — all before the loop runs a single new trial.
        let dest_storage: Arc<dyn Storage> = Arc::new(MemStorage::new());
        let dest = dest_storage.create_study(StudyConfig::new("warm")).unwrap();
        let seeded = seed_study(&prior_storage, prior, dest_storage.as_ref(), dest).unwrap();
        assert_eq!(seeded, 3);

        let study = atune_core::study::Study::builder()
            .storage(Arc::clone(&dest_storage))
            .load(dest)
            .unwrap();
        let view = study.view().unwrap();
        assert_eq!(
            view.completed().count(),
            3,
            "the sampler sees the warm history on its first ask"
        );
        assert_eq!(
            view.best()
                .map(atune_core::trial::FrozenTrial::single_objective_value),
            Some(Some(0.25)),
            "the prior's best is already the study's best"
        );
    }

    #[test]
    fn seeding_twice_yields_identical_storage_state() {
        let prior_storage = MemStorage::new();
        let prior = prior_with(&prior_storage, "prior", &[(0.1, 1.0), (0.2, 2.0)]);

        let seed_into_fresh = || {
            let (dest_storage, dest) = fresh_dest();
            seed_study(&prior_storage, prior, &dest_storage, dest).unwrap();
            // Serialize the resulting completed trials as the observable state.
            let view = view_of(&dest_storage, dest);
            serde_json::to_string(&view).unwrap()
        };

        assert_eq!(
            seed_into_fresh(),
            seed_into_fresh(),
            "the seed is a pure function of the prior; the frozen clock keeps it byte-stable"
        );
    }

    #[test]
    fn multi_objective_arity_mismatch_is_skipped_not_seeded() {
        // A single-objective prior cannot warm-start a two-objective study: the
        // objective width disagrees, so nothing is seeded and nothing panics.
        let prior_storage = MemStorage::new();
        let prior = prior_with(&prior_storage, "prior", &[(0.1, 1.0), (0.2, 2.0)]);

        let dest_storage = MemStorage::new();
        let dest = dest_storage
            .create_study(
                StudyConfig::new("mo")
                    .with_directions([Direction::Minimize, Direction::Maximize])
                    .unwrap(),
            )
            .unwrap();

        let seeded = seed_study(&prior_storage, prior, &dest_storage, dest).unwrap();
        assert_eq!(seeded, 0, "arity mismatch seeds nothing, gracefully");
        assert_eq!(view_of(&dest_storage, dest).completed().count(), 0);
    }

    #[test]
    fn a_missing_prior_study_is_an_error_not_a_panic() {
        let prior_storage = MemStorage::new();
        let (dest_storage, dest) = fresh_dest();
        // Nothing was ever created in the prior storage.
        let result = seed_study(&prior_storage, StudyId::new(0), &dest_storage, dest);
        assert!(result.is_err(), "a missing prior study is a typed error");
    }

    /// A prior whose distributions CLASH with a parameter already seeded into the
    /// destination hits the create-then-reject branch: `create_trial` succeeds, the
    /// study-wide compat gate refuses `write_params`, so the trial is left `Waiting`
    /// (uncounted, invisible to `completed()`), the seed is NOT aborted, and nothing
    /// panics — the reachable multi-prior case the module doc promises to handle.
    #[test]
    fn a_prior_with_clashing_distributions_is_skipped_not_aborted() {
        let (dest_storage, dest) = fresh_dest();
        // First seed a Float-`x` prior — succeeds and fixes `x` as Float in `dest`.
        let base_storage = MemStorage::new();
        let base = prior_with(&base_storage, "base", &[(0.2, 1.0)]);
        assert_eq!(
            seed_study(&base_storage, base, &dest_storage, dest).unwrap(),
            1
        );

        // A second prior whose `x` is an Int — a kind clash the dest's gate rejects.
        let clash_storage = MemStorage::new();
        let clash = clash_storage
            .create_study(StudyConfig::new("clash"))
            .unwrap();
        let int_dist = Distribution::int(0, 10).unwrap();
        let clash_trial = clash_storage.create_trial(clash, None).unwrap().id;
        clash_storage
            .write_params(
                clash_trial,
                &[("x".to_owned(), int_dist, ParamValue::I64(3))],
            )
            .unwrap();
        clash_storage.set_values(clash_trial, &[2.0]).unwrap();
        clash_storage
            .try_transition(clash_trial, TrialState::Waiting, TrialState::Running)
            .unwrap();
        clash_storage
            .try_transition(clash_trial, TrialState::Running, TrialState::Complete)
            .unwrap();

        // Zero trials seeded, no panic, no abort; the dest still shows only the
        // first compatible trial as completed (the Int trial is a Waiting orphan).
        let seeded = seed_study(&clash_storage, clash, &dest_storage, dest).unwrap();
        assert_eq!(seeded, 0, "a distribution clash is skipped, not counted");
        assert_eq!(view_of(&dest_storage, dest).completed().count(), 1);
    }

    /// The intermediate learning curve is carried verbatim onto the seeded trial.
    #[test]
    fn intermediate_curves_are_carried() {
        let prior_storage = MemStorage::new();
        let prior = prior_storage
            .create_study(StudyConfig::new("prior"))
            .unwrap();
        let float_dist = Distribution::new_float(0.0, 1.0, false, None).unwrap();
        let id = prior_storage.create_trial(prior, None).unwrap().id;
        prior_storage
            .write_params(id, &[("x".to_owned(), float_dist, ParamValue::F64(0.4))])
            .unwrap();
        // Report a two-point curve (the seed_one order: report before the final
        // value and the terminal transition).
        prior_storage.report(id, 1, &[0.9]).unwrap();
        prior_storage.report(id, 2, &[0.5]).unwrap();
        prior_storage.set_values(id, &[0.3]).unwrap();
        prior_storage
            .try_transition(id, TrialState::Waiting, TrialState::Running)
            .unwrap();
        prior_storage
            .try_transition(id, TrialState::Running, TrialState::Complete)
            .unwrap();

        let (dest_storage, dest) = fresh_dest();
        assert_eq!(
            seed_study(&prior_storage, prior, &dest_storage, dest).unwrap(),
            1
        );

        let view = view_of(&dest_storage, dest);
        let seeded = view.completed().next().expect("one seeded trial");
        assert_eq!(
            seeded.intermediates,
            vec![(1, vec![0.9]), (2, vec![0.5])],
            "the (step, value) curve survives the transfer"
        );
    }
}
