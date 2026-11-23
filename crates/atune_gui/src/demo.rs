//! The bundled deterministic demo studies.
//!
//! Both entry points need something to render with no file present — native so
//! the app opens to a populated window, wasm because a browser has no filesystem
//! — and the headless tests need fixed data. [`demo_studies`] builds three studies
//! **entirely from constants** (no RNG, no clock, no I/O), so it is byte-for-byte
//! reproducible on every machine and every run:
//!
//! - a single-objective **PBT** study that exercises the history, per-seed band,
//!   parallel-coordinates, importance, lineage and slice views — a fork tree,
//!   multi-seed replicate fans with learning curves, running trials, and an
//!   objective that `lr` dominates (so PED-ANOVA ranks it first); and
//! - a two-objective study whose completed trials form a clear **Pareto** front
//!   plus a dominated cloud.
//!
//! Nothing here is an approximation of a *real* run — it is a fixture chosen to
//! light up every view, and it is labelled as a demo in the UI.

use atune_core::id::{StudyId, TrialId, TrialNumber};
use atune_core::seed_protocol::ReplicateResult;
#[cfg(not(target_arch = "wasm32"))]
use atune_core::space::Open;
use atune_core::space::{Distribution, ParamValue, SpacePolicy};
use atune_core::storage::SnapshotConsistency;
use atune_core::study::{Direction, StudyView};
use atune_core::trial::{FrozenTrial, Intermediate, TrialState};

use crate::data::{self, StudyData};
use crate::findings;
use atune::importance;

/// The three bundled demo studies:
/// `[single-objective PBT, two-objective Pareto, grown open range]`.
///
/// Deterministic: two calls return equal [`StudyData`], which the app and the
/// determinism test both rely on.
pub(crate) fn demo_studies() -> Vec<StudyData> {
    vec![pbt_demo(), pareto_demo(), growth_demo()]
}

/// The small native-only fixtures used by the deterministic visual harness to
/// exercise no-data states that the bundled demos intentionally populate.
///
/// These are selected only when the native capture path has explicitly set
/// `ATUNE_GUI_VISUAL_FIXTURE`; they never enter [`demo_studies`] or the browser
/// build's ordinary startup path.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn visual_edge_studies(fixture: &str) -> Option<Vec<StudyData>> {
    match fixture {
        "running-only" => Some(vec![running_only_visual_fixture()]),
        "policy-only" => Some(vec![policy_only_visual_fixture()?]),
        _ => None,
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn running_only_visual_fixture() -> StudyData {
    let study = StudyId::new(7);
    let mut view = StudyView::new(study, vec![Direction::Minimize], None);
    let mut trial = base_trial(study, 0, None);
    trial.state = TrialState::Running;
    trial.params.insert("running", ParamValue::F64(0.5));
    trial.distributions.insert(
        "running".to_owned(),
        Distribution::Float {
            low: 0.0,
            high: 1.0,
            log: false,
            step: None,
        },
    );
    trial.intermediates = [(1, vec![1.0]), (2, vec![0.5]), (3, vec![0.2])]
        .into_iter()
        .map(Intermediate::from)
        .collect();
    view.upsert(trial);
    let findings = findings::finding_lines(&view);
    StudyData {
        name: "visual edge · running only".to_owned(),
        source: "native visual fixture".to_owned(),
        consistency: SnapshotConsistency::Atomic,
        pending_finalizations: Vec::new(),
        view,
        policies: SpacePolicy::new(),
        importances: Vec::new(),
        findings,
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn policy_only_visual_fixture() -> Option<StudyData> {
    let study = StudyId::new(8);
    let view = StudyView::new(study, vec![Direction::Minimize], None);
    let policies = SpacePolicy::new()
        .insert("policy_only", Open::new_with_linear(0.0..=1.0))
        .ok()?;
    let findings = findings::finding_lines(&view);
    Some(StudyData {
        name: "visual edge · policy only".to_owned(),
        source: "native visual fixture".to_owned(),
        consistency: SnapshotConsistency::Atomic,
        pending_finalizations: Vec::new(),
        view,
        policies,
        importances: Vec::new(),
        findings,
    })
}

// --------------------------------------------------------------------- PBT ---

/// One completed PBT-demo trial:
/// `(number, parent, lr, momentum, adam, dropout, loss)`.
type PbtRow = (u64, Option<u64>, f64, f64, bool, f64, f64);

/// One running PBT-demo trial:
/// `(number, parent, lr, momentum, adam, dropout, reports)`.
type RunningRow = (u64, u64, f64, f64, bool, f64, &'static [(u64, f64)]);

/// The completed trials of the PBT demo. The best two losses (`0.20`, `0.22`)
/// sit in a narrow `lr` band while the other knobs stay spread, which is what
/// makes `lr` the dominant PED-ANOVA importance.
const PBT_TRIALS: &[PbtRow] = &[
    (0, None, 0.010, 0.80, true, 0.0, 0.20),
    (1, None, 0.030, 0.85, false, 0.1, 0.66),
    (2, None, 0.003, 0.90, true, 0.2, 0.74),
    (3, Some(0), 0.100, 0.95, false, 0.3, 2.20),
    (4, Some(1), 0.001, 0.99, true, 0.4, 2.20),
    (5, Some(0), 0.0001, 0.80, false, 0.5, 8.20),
    (6, Some(3), 0.050, 0.85, true, 0.0, 1.18),
    (7, Some(4), 0.006, 0.90, false, 0.1, 0.30),
    (8, Some(5), 0.015, 0.95, true, 0.2, 0.27),
    (9, Some(6), 0.008, 0.99, false, 0.3, 0.22),
    (10, Some(8), 0.002, 0.80, true, 0.4, 1.18),
    (11, Some(9), 0.040, 0.85, false, 0.5, 0.92),
];

/// The running trials of the PBT demo — no final value yet, only intermediate
/// progress.
const PBT_RUNNING: &[RunningRow] = &[
    (
        12,
        9,
        0.012,
        0.90,
        true,
        0.1,
        &[(10, 0.90), (20, 0.50), (30, 0.35)],
    ),
    (13, 8, 0.005, 0.88, false, 0.2, &[(10, 1.10), (20, 0.70)]),
];

/// Trials that carry a multi-seed replicate fan (for the band view): the best
/// trials plus a couple across the tree.
const PBT_FANNED: &[u64] = &[0, 6, 8, 9];

fn pbt_demo() -> StudyData {
    let study = StudyId::new(0);
    let mut view = StudyView::new(study, vec![Direction::Minimize], None);

    for &(number, parent, lr, momentum, adam, dropout, loss) in PBT_TRIALS {
        let mut trial = base_trial(study, number, parent);
        trial.state = TrialState::Complete;
        set_pbt_params(&mut trial, lr, momentum, adam, dropout);
        trial.values = Some(vec![loss]);
        if PBT_FANNED.contains(&number) {
            trial.replicates = fan(loss);
        }
        view.upsert(trial);
    }

    for &(number, parent, lr, momentum, adam, dropout, reports) in PBT_RUNNING {
        let mut trial = base_trial(study, number, Some(parent));
        trial.state = TrialState::Running;
        set_pbt_params(&mut trial, lr, momentum, adam, dropout);
        trial.intermediates = reports
            .iter()
            .map(|&(step, v)| Intermediate {
                step,
                values: vec![v],
            })
            .collect();
        view.upsert(trial);
    }

    let raw = importance::param_importances(&view, 0).unwrap_or_default();
    let importances = data::normalized_pairs(&raw);

    let findings = findings::finding_lines(&view);
    StudyData {
        name: "demo · PBT (single-objective)".to_owned(),
        source: "bundled demo data".to_owned(),
        consistency: SnapshotConsistency::Atomic,
        pending_finalizations: Vec::new(),
        view,
        policies: SpacePolicy::new(),
        importances,
        findings,
    }
}

/// The four hyperparameters of the PBT demo, with distributions set identically
/// on every trial (so PED-ANOVA's intersection space keeps them).
fn set_pbt_params(trial: &mut FrozenTrial, lr: f64, momentum: f64, adam: bool, dropout: f64) {
    trial.params.insert("lr", ParamValue::F64(lr));
    trial.params.insert("momentum", ParamValue::F64(momentum));
    trial.params.insert("use_adam", ParamValue::Bool(adam));
    trial.params.insert("dropout", ParamValue::F64(dropout));

    // Hand-built variants (the pub fields) so construction is infallible — no
    // `unwrap` on a fallible constructor of a known-valid constant.
    trial.distributions.insert(
        "lr".to_owned(),
        Distribution::Float {
            low: 1e-4,
            high: 1e-1,
            log: true,
            step: None,
        },
    );
    trial.distributions.insert(
        "momentum".to_owned(),
        Distribution::Float {
            low: 0.80,
            high: 0.99,
            log: false,
            step: None,
        },
    );
    trial
        .distributions
        .insert("use_adam".to_owned(), Distribution::Bool);
    trial.distributions.insert(
        "dropout".to_owned(),
        Distribution::Float {
            low: 0.0,
            high: 0.5,
            log: false,
            step: None,
        },
    );
}

/// A three-seed replicate fan whose per-seed learning curves converge to `loss`
/// with a fixed ±spread — data for the per-seed band view.
fn fan(loss: f64) -> Vec<ReplicateResult> {
    const SEED_FACTOR: [f64; 3] = [0.82, 1.0, 1.18];
    (0..3u32)
        .map(|seed| {
            let factor = SEED_FACTOR[seed as usize];
            let intermediates: Vec<Intermediate> = (1..=5u64)
                .map(|step| {
                    let gap = 1.6 * step_gap(step);
                    Intermediate {
                        step,
                        values: vec![loss + gap * factor],
                    }
                })
                .collect();
            let mut rep = ReplicateResult::new(seed, 1000 + u64::from(seed), vec![loss]);
            rep.intermediates = intermediates;
            rep
        })
        .collect()
}

/// The remaining fraction of the learning gap at `step` of five (`1.0` at step
/// one, `0.0` at step five).
#[expect(
    clippy::cast_precision_loss,
    reason = "steps 1..=5 are exactly representable in f64"
)]
fn step_gap(step: u64) -> f64 {
    (5 - step) as f64 / 4.0
}

// ------------------------------------------------------------------ Pareto ---

/// `(number, error, latency, dominated)` for the two-objective demo. Both
/// objectives are minimized; the non-dominated rows form the front.
const PARETO_TRIALS: &[(u64, f64, f64, bool)] = &[
    (0, 0.10, 50.0, false),
    (1, 0.14, 30.0, false),
    (2, 0.20, 20.0, false),
    (3, 0.30, 12.0, false),
    (4, 0.50, 8.0, false),
    (5, 0.25, 45.0, true),
    (6, 0.40, 25.0, true),
    (7, 0.60, 20.0, true),
];

fn pareto_demo() -> StudyData {
    let study = StudyId::new(1);
    let mut view = StudyView::new(study, vec![Direction::Minimize, Direction::Minimize], None);
    for &(number, error, latency, _) in PARETO_TRIALS {
        let mut trial = base_trial(study, number, None);
        trial.state = TrialState::Complete;
        trial.values = Some(vec![error, latency]);
        view.upsert(trial);
    }
    let findings = findings::finding_lines(&view);
    StudyData {
        name: "demo · error vs latency (two-objective)".to_owned(),
        source: "bundled demo data".to_owned(),
        consistency: SnapshotConsistency::Atomic,
        pending_finalizations: Vec::new(),
        view,
        policies: SpacePolicy::new(),
        importances: Vec::new(),
        findings,
    }
}

// -------------------------------------------------------------- growth ---

/// The trials of the open-range demo:
/// `(number, x, recorded upper bound, loss)`.
///
/// The story the bounds-over-time view is for: the seed guessed `[0, 10]`,
/// the study grew the upper bound `10 → 20 → 40 → 80` as the best trials
/// crowded it, and the optimum near `x = 60` only became reachable after the
/// third move. Each trial records the range it was actually drawn from,
/// exactly as a live open study would (`docs/concepts/search-spaces.md`,
/// *Open search spaces*).
const GROWTH_TRIALS: &[(u64, f64, f64, f64)] = &[
    (0, 2.0, 10.0, 3.36),
    (1, 9.6, 10.0, 2.54),
    (2, 9.9, 10.0, 2.51),
    (3, 9.2, 10.0, 2.58),
    (4, 18.4, 20.0, 1.73),
    (5, 19.7, 20.0, 1.62),
    (6, 12.5, 20.0, 2.26),
    (7, 19.9, 20.0, 1.61),
    (8, 38.6, 40.0, 0.46),
    (9, 39.8, 40.0, 0.41),
    (10, 31.0, 40.0, 0.84),
    (11, 39.5, 40.0, 0.42),
    (12, 61.3, 80.0, 0.02),
    (13, 58.9, 80.0, 0.01),
    (14, 72.4, 80.0, 0.15),
    (15, 60.2, 80.0, 0.00),
];

/// A single-parameter study whose recorded ranges widen mid-run — the demo
/// for the bounds-over-time view (and an honest slice/history subject too).
fn growth_demo() -> StudyData {
    let study = StudyId::new(2);
    let mut view = StudyView::new(study, vec![Direction::Minimize], None);
    for &(number, x, high, loss) in GROWTH_TRIALS {
        let mut trial = base_trial(study, number, None);
        trial.state = TrialState::Complete;
        trial.values = Some(vec![loss]);
        trial.params.insert("x", ParamValue::F64(x));
        trial.distributions.insert(
            "x".to_owned(),
            Distribution::Float {
                low: 0.0,
                high,
                log: false,
                step: None,
            },
        );
        view.upsert(trial);
    }
    let findings = findings::finding_lines(&view);
    StudyData {
        name: "demo · open range (grown 10 to 80)".to_owned(),
        source: "bundled demo data".to_owned(),
        consistency: SnapshotConsistency::Atomic,
        pending_finalizations: Vec::new(),
        view,
        policies: SpacePolicy::new(),
        importances: Vec::new(),
        findings,
    }
}

// ------------------------------------------------------------------ shared ---

/// A fresh trial with identity and an optional fork parent set, nothing else.
fn base_trial(study: StudyId, number: u64, parent: Option<u64>) -> FrozenTrial {
    let mut trial = FrozenTrial::new(TrialId::new(number + 1), TrialNumber::new(number), study, 0);
    trial.parent = parent.map(|p| TrialId::new(p + 1));
    trial
}

#[cfg(test)]
#[allow(clippy::float_cmp, reason = "the demo is built from exact constants")]
mod tests {
    use super::PBT_TRIALS;
    use atune_core::space::Distribution;
    use atune_core::study::Direction;

    #[test]
    fn the_demo_is_deterministic() {
        assert_eq!(
            super::demo_studies(),
            super::demo_studies(),
            "constants only — byte-identical"
        );
    }

    #[test]
    fn the_bundled_studies_have_the_expected_shape() {
        let studies = super::demo_studies();
        let [pbt, pareto, grown] = studies.as_slice() else {
            panic!("expected three demo studies");
        };

        // Single-objective PBT study: completed + running trials, a fork tree.
        assert_eq!(pbt.view.directions(), [Direction::Minimize]);
        assert_eq!(pbt.view.completed().count(), PBT_TRIALS.len());
        assert_eq!(pbt.view.running().count(), 2);
        assert!(pbt.view.all().any(|t| t.parent.is_some()), "it forks");
        assert!(
            !pbt.importances.is_empty(),
            "PED-ANOVA importances are computed"
        );

        // Two-objective study for the Pareto view.
        assert_eq!(pareto.view.directions().len(), 2);
        assert_eq!(
            pareto.view.pareto_front().len(),
            5,
            "five non-dominated trials"
        );

        // The open-range study: recorded upper bounds actually widen, so the
        // bounds-over-time view has something true to draw.
        assert_eq!(grown.name, "demo · open range (grown 10 to 80)");
        let highs: Vec<f64> = grown
            .view
            .completed()
            .filter_map(|t| match t.distributions.get("x") {
                Some(Distribution::Float { high, .. }) => Some(*high),
                _ => None,
            })
            .collect();
        assert_eq!(highs.len(), super::GROWTH_TRIALS.len());
        assert_eq!(highs.iter().copied().fold(f64::NAN, f64::max), 80.0);
        assert!(
            highs.first() == Some(&10.0),
            "the seed ceiling opens the strip"
        );
    }

    #[test]
    fn importances_sum_to_one_and_rank_lr_first() {
        let pbt = &super::demo_studies()[0];
        let total: f64 = pbt.importances.iter().map(|(_, v)| v).sum();
        assert!(
            (total - 1.0).abs() < 1e-9,
            "normalized importances sum to one"
        );
        assert_eq!(pbt.importances[0].0, "lr", "lr dominates the objective");
    }
}
