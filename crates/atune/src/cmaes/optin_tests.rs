//! Tests of the opt-in CMA-ES settings: active weights, separable mode, margin
//! and warm start.
//!
//! What is pinned here: every setting off is the default sampler bit for bit;
//! Optuna's incompatible combinations are typed errors; each setting's
//! formula on a hand-checkable case (the active weights and covariance term,
//! the separable learning rates, the margin's thresholds and probability
//! floor, the warm-start mean and covariance); every mode is deterministic,
//! stays in its declared support and restores exactly; and each converges on
//! its reference problem within a fixed budget — including the case margin
//! exists for, an integer that plain CMA-ES freezes at the wrong value.

#![expect(clippy::float_cmp, reason = "tests compare exact values")]

use super::margin::Corrected;
use super::{Cmaes, CmaesState, Constants, Settings, WARM_START_ALPHA, linalg, margin};
use atune_core::error::Error;
use atune_core::id::{StudyId, TrialId, TrialNumber};
use atune_core::sampler::{Random, Sampler};
use atune_core::seed;
use atune_core::space::{Assignment, Distribution, ParamSpec, ParamValue, SpaceSchema};
use atune_core::storage::StateBlob;
use atune_core::study::{Direction, StudyView};
use atune_core::trial::{FrozenTrial, TrialMeta, TrialState};

/// The earlier default sampler: [`Cmaes::new`] without Optuna
/// initialization, the configuration these white-box tests and their
/// hand-computed goldens were written for, bit for bit.
fn legacy() -> Cmaes {
    Cmaes::new().with_optuna_init(false)
}

// ---- helpers ------------------------------------------------------------

/// `d` floats `x0 … x{d-1}` on `[-1, 1]`.
fn floats(d: usize) -> SpaceSchema {
    SpaceSchema::try_new((0..d).map(|i| {
        ParamSpec::try_new(
            format!("x{i}"),
            Distribution::try_new_with_float(-1.0, 1.0).unwrap(),
        )
        .unwrap()
    }))
    .unwrap()
}

/// A space with two floats, a linear integer, a stepped integer, a log integer,
/// a stepped float, a categorical and a boolean.
fn mixed() -> SpaceSchema {
    SpaceSchema::try_new([
        ParamSpec::try_new("x0", Distribution::try_new_with_float(-1.0, 1.0).unwrap()).unwrap(),
        ParamSpec::try_new(
            "lr",
            Distribution::try_new_with_log_float(1e-4, 1e-1).unwrap(),
        )
        .unwrap(),
        ParamSpec::try_new("n", Distribution::try_new_with_int(0, 10).unwrap()).unwrap(),
        ParamSpec::try_new(
            "k",
            Distribution::try_new_with_stepped_int(0, 100, 5).unwrap(),
        )
        .unwrap(),
        ParamSpec::try_new("width", Distribution::try_new_with_log_int(8, 512).unwrap()).unwrap(),
        ParamSpec::try_new(
            "p",
            Distribution::try_new_with_stepped_float(0.0, 1.0, 0.125).unwrap(),
        )
        .unwrap(),
        ParamSpec::try_new(
            "opt",
            Distribution::try_new_with_categorical_labels(["adam", "sgd"]).unwrap(),
        )
        .unwrap(),
        ParamSpec::try_new("amp", Distribution::new_with_boolean()).unwrap(),
    ])
    .unwrap()
}

fn view(space: &SpaceSchema) -> StudyView {
    view_with(space, Direction::Minimize)
}

fn view_with(space: &SpaceSchema, direction: Direction) -> StudyView {
    StudyView::new(StudyId::new(1), vec![direction], Some(space.clone()))
}

fn meta(n: u64, seed: u64) -> TrialMeta {
    TrialMeta::new_with_study_seed(TrialId::new(100 + n), TrialNumber::new(n), seed)
}

fn finished(n: u64, params: Assignment, value: f64) -> FrozenTrial {
    let mut trial = FrozenTrial::new(
        TrialId::new(100 + n),
        TrialNumber::new(n),
        StudyId::new(1),
        0,
    );
    trial.state = TrialState::Complete;
    trial.params = params;
    trial.values = Some(vec![value]);
    trial
}

fn f(a: &Assignment, name: &str) -> f64 {
    a.get(name).and_then(ParamValue::as_f64).unwrap()
}

fn i(a: &Assignment, name: &str) -> i64 {
    match a.get(name) {
        Some(ParamValue::I64(v)) => *v,
        other => panic!("{name} is not an integer: {other:?}"),
    }
}

fn as_f64(n: usize) -> f64 {
    f64::from(u32::try_from(n).unwrap())
}

/// Runs `trials` sequential ask/tell rounds and returns every `(assignment,
/// value)` pair in order.
fn run(
    cmaes: &Cmaes,
    space: &SpaceSchema,
    seed: u64,
    trials: u64,
    objective: impl Fn(&Assignment) -> f64,
) -> Vec<(Assignment, f64)> {
    let v = view(space);
    (0..trials)
        .map(|n| {
            let drawn = cmaes.sample_relative(&v, &meta(n, seed), space).unwrap();
            let value = objective(&drawn);
            cmaes
                .after_trial(&v, &finished(n, drawn.clone(), value))
                .unwrap();
            (drawn, value)
        })
        .collect()
}

fn best(trace: &[(Assignment, f64)]) -> f64 {
    trace.iter().map(|(_, v)| *v).fold(f64::INFINITY, f64::min)
}

/// Every value of the trace lies in its declared support.
fn assert_in_support(space: &SpaceSchema, trace: &[(Assignment, f64)], what: &str) {
    for (assignment, _) in trace {
        for spec in space {
            let value = assignment.get(spec.name()).unwrap();
            assert!(
                spec.distribution().contains(value),
                "{what}: {} = {value:?} is outside its support",
                spec.name()
            );
        }
    }
}

/// The sphere `Σ (xᵢ − 0.3)²` over the floats of `a`.
fn sphere(a: &Assignment, d: usize) -> f64 {
    (0..d)
        .map(|k| {
            let x = f(a, &format!("x{k}")) - 0.3;
            x * x
        })
        .sum()
}

/// `Σ 10^(3k/(d−1)) zₖ²`: an ellipsoid of condition `10³`, with
/// `z = R(x − 0.3)` for a fixed rotation `R` (`rotated`) or `z = x − 0.3`.
fn ellipsoid(a: &Assignment, d: usize, rotated: bool) -> f64 {
    let mut z: Vec<f64> = (0..d).map(|k| f(a, &format!("x{k}")) - 0.3).collect();
    if rotated {
        // Givens rotations by a fixed angle over every coordinate pair.
        let (sin, cos) = 0.7_f64.sin_cos();
        for p in 0..d {
            for q in (p + 1)..d {
                let (zp, zq) = (z[p], z[q]);
                z[p] = cos * zp - sin * zq;
                z[q] = sin * zp + cos * zq;
            }
        }
    }
    let span = as_f64(d.max(2) - 1);
    z.iter()
        .enumerate()
        .map(|(k, zk)| 10f64.powf(3.0 * as_f64(k) / span) * zk * zk)
        .sum()
}

/// A sampler with every setting given, panicking on an incompatible pair.
fn configured(active: bool, separable: bool, margin: bool) -> Cmaes {
    legacy()
        .with_active(active)
        .with_separable(separable)
        .unwrap()
        .with_margin(margin)
        .unwrap()
}

/// `count` completed source trials over `x0, x1` on `[-1, 1]` with
/// deterministic, well-spread parameters and value `Σ (xᵢ − centre)²`.
fn sources(count: u64, centre: f64) -> Vec<FrozenTrial> {
    (0..count)
        .map(|n| {
            let t = f64::from(u32::try_from(n).unwrap());
            // Two incommensurate sequences in [-1, 1].
            let x0 = ((t * 0.618_033_988_75).fract() * 2.0) - 1.0;
            let x1 = ((t * 0.414_213_562_37 + 0.1).fract() * 2.0) - 1.0;
            let mut params = Assignment::new();
            params.insert("x0", ParamValue::F64(x0));
            params.insert("x1", ParamValue::F64(x1));
            let value = (x0 - centre).powi(2) + (x1 - centre).powi(2);
            let mut trial = finished(n, params, value);
            trial.distributions.insert(
                "x0".into(),
                Distribution::try_new_with_float(-1.0, 1.0).unwrap(),
            );
            trial.distributions.insert(
                "x1".into(),
                Distribution::try_new_with_float(-1.0, 1.0).unwrap(),
            );
            trial
        })
        .collect()
}

// ---- defaults are untouched ---------------------------------------------

/// Every setting explicitly **off** is the earlier default ([`legacy`]), bit
/// for bit: the same assignments on a mixed space, the same state blob, and a
/// blob that carries no trace of the settings (so pre-existing blobs and
/// goldens are unchanged).
#[test]
fn every_setting_off_is_the_earlier_default_bit_for_bit() {
    let space = mixed();
    let objective = |a: &Assignment| {
        let x = f(a, "x0") - 0.2;
        x.mul_add(x, f(a, "lr").ln().abs() * 1e-3)
    };
    let plain = legacy();
    let off = configured(false, false, false).with_optuna_init(false);
    assert_eq!(
        serde_json::to_value(Settings::default()).unwrap(),
        serde_json::json!({"active": false, "separable": false, "margin": false})
    );
    assert!(
        !off.active()
            && !off.separable()
            && !off.margin()
            && !off.optuna_init()
            && !off.warm_started()
    );
    let a = run(&plain, &space, 7, 90, objective);
    let b = run(&off, &space, 7, 90, objective);
    assert_eq!(
        a, b,
        "settings off must sample exactly what the earlier default does"
    );
    let (blob_a, blob_b) = (
        plain.state().unwrap().unwrap(),
        off.state().unwrap().unwrap(),
    );
    assert_eq!(blob_a, blob_b);
    let text = serde_json::to_string(&blob_a.data).unwrap();
    assert!(
        !text.contains("settings") && !text.contains("margin_scale"),
        "a default blob must not grow new keys: {text}"
    );
    assert_eq!(
        Constants::new_with_settings(5, 8, Settings::default()),
        Constants::new(5, 8)
    );
    assert!(
        plain.generation().unwrap() >= 10,
        "the run must span many generations"
    );
}

/// [`Cmaes::new`] is Optuna initialization with every other setting off, bit
/// for bit: the same assignments and version-2 state blob as the earlier
/// default with the setting turned on, a different trace from the earlier
/// default itself, and a seeded trace pinned once when the setting was
/// promoted. Regenerating the digest is not a repair.
#[test]
fn the_default_is_optuna_initialization_bit_for_bit() {
    let space = mixed();
    let objective = |a: &Assignment| {
        let x = f(a, "x0") - 0.2;
        x.mul_add(x, f(a, "lr").ln().abs() * 1e-3)
    };
    let default = Cmaes::new();
    let spelled = configured(false, false, false).with_optuna_init(true);
    assert!(default.optuna_init() && spelled.optuna_init());
    assert!(!default.active() && !default.separable() && !default.margin());
    assert!(!default.warm_started());
    assert!((default.initial_sigma() - 1.0 / 6.0).abs() < 1e-15);
    let a = run(&default, &space, 7, 90, objective);
    let b = run(&spelled, &space, 7, 90, objective);
    assert_eq!(a, b, "the default must be Optuna initialization exactly");
    assert_ne!(a, run(&legacy(), &space, 7, 90, objective));
    let blob = default.state().unwrap().unwrap();
    assert_eq!(blob, spelled.state().unwrap().unwrap());
    assert_eq!((blob.kind.as_str(), blob.version), ("cmaes", 2));
    assert_eq!(Cmaes::new().state().unwrap().unwrap().version, 2);
    assert_eq!(Cmaes::default().optuna_init(), Cmaes::new().optuna_init());
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        let digest = trace_digest(&a);
        assert_eq!(digest, 0x8723_dddc_0702_fbd4, "got {digest:#018x}");
    }
}

/// An FNV-1a digest of every sampled value's exact bits and objective, in
/// trial order.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn trace_digest(trace: &[(Assignment, f64)]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    let mut eat = |bytes: &[u8]| {
        for &byte in bytes {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    for (assignment, value) in trace {
        for (name, param) in assignment {
            eat(name.as_bytes());
            match param {
                ParamValue::F64(v) => eat(&v.to_bits().to_le_bytes()),
                ParamValue::I64(v) => eat(&v.to_le_bytes()),
                ParamValue::Cat(v) => eat(&v.to_le_bytes()),
                ParamValue::Bool(v) => eat(&[u8::from(*v)]),
            }
        }
        eat(&value.to_bits().to_le_bytes());
    }
    hash
}

/// A version-1 blob — the legacy initialization's — never restores into the
/// default (Optuna-initialized) sampler: the refusal is a typed
/// [`Error::Sampler`] naming `with_optuna_init(false)`, which restores it and
/// continues the search identically. A version-2 blob is refused the other
/// way round, naming `with_optuna_init(true)`.
#[test]
fn a_v1_blob_restores_only_with_optuna_init_off_and_says_so() {
    let space = floats(2);
    let mut study = view(&space);
    let original = legacy();
    for number in 0..20 {
        let params = original
            .sample_relative(&study, &meta(number, 23), &space)
            .unwrap();
        let trial = finished(number, params.clone(), sphere(&params, 2));
        original.after_trial(&study, &trial).unwrap();
        study.upsert(trial);
    }
    assert!(original.generation().unwrap() > 0);
    let v1 = original.state().unwrap().unwrap();
    assert_eq!((v1.kind.as_str(), v1.version), ("cmaes", 1));

    match Cmaes::new().restore_state(&v1) {
        Err(Error::Sampler(message)) => {
            assert!(
                message.contains("with_optuna_init(false)") && message.contains("cmaes/v1"),
                "the refusal must name the restoring builder: {message}"
            );
        }
        other => panic!("a v1 blob must be a typed sampler error, got {other:?}"),
    }
    // Foreign or unknown-version data is incompatible state, not a
    // configuration mismatch.
    for (kind, version) in [("dehb", 1), ("cmaes", 3)] {
        let wrong = StateBlob::new(kind, version, v1.data.clone());
        for sampler in [Cmaes::new(), legacy()] {
            assert!(matches!(
                sampler.restore_state(&wrong),
                Err(Error::Incompatible { ref param, .. }) if param == "sampler state"
            ));
        }
    }

    let resumed = legacy();
    resumed.restore_state(&v1).unwrap();
    for number in 20..32 {
        let metadata = meta(number, 23);
        let left = original.sample_relative(&study, &metadata, &space).unwrap();
        let right = resumed.sample_relative(&study, &metadata, &space).unwrap();
        assert_eq!(left, right, "trial {number}");
        let trial = finished(number, left.clone(), sphere(&left, 2));
        original.after_trial(&study, &trial).unwrap();
        resumed.after_trial(&study, &trial).unwrap();
        study.upsert(trial);
    }
    assert_eq!(original.state().unwrap(), resumed.state().unwrap());

    let v2 = Cmaes::new().state().unwrap().unwrap();
    match legacy().restore_state(&v2) {
        Err(Error::Sampler(message)) => assert!(
            message.contains("with_optuna_init(true)"),
            "the refusal must name the restoring builder: {message}"
        ),
        other => panic!("a v2 blob must be a typed sampler error, got {other:?}"),
    }
    Cmaes::new().restore_state(&v2).unwrap();
}

/// Optuna initialization uses one completed-trial startup, then starts CMA-ES
/// at σ₀ = 1/6. The independent startup draw leaves no pending offspring.
#[test]
fn optuna_init_has_one_independent_startup_and_sigma_sixth() {
    let space = floats(2);
    let mut study = view(&space);
    let cmaes = legacy().with_optuna_init(true);
    assert!(cmaes.optuna_init());
    let startup_meta = meta(0, 77);
    let startup = cmaes
        .sample_relative(&study, &startup_meta, &space)
        .unwrap();
    for spec in &space {
        let expected = Random::new()
            .draw(startup_meta.sampler_seed, spec.name(), spec.distribution())
            .unwrap();
        assert_eq!(startup.get(spec.name()), Some(&expected), "{}", spec.name());
    }
    assert!(!cmaes.state.lock().unwrap().initialised);
    let first = finished(0, startup, 1.0);
    cmaes.after_trial(&study, &first).unwrap();
    study.upsert(first);

    let _ = cmaes.sample_relative(&study, &meta(1, 77), &space).unwrap();
    assert_eq!(cmaes.initial_sigma(), 1.0 / 6.0);
    assert_eq!(cmaes.sigma().unwrap(), Some(1.0 / 6.0));
    assert_eq!(cmaes.generation().unwrap(), 0);

    let explicit = legacy().with_optuna_init(true).with_initial_sigma(0.2);
    assert_eq!(explicit.initial_sigma(), 0.2);
    assert_eq!(
        legacy()
            .with_initial_sigma(0.3)
            .with_optuna_init(true)
            .initial_sigma(),
        0.3
    );
}

/// `SepCMA` asks for one final candidate after all `10*d` rejection attempts.
/// Advancing an independent RNG by that exact count pins the fallback limit.
#[test]
fn optuna_separable_clips_final_draw_after_resampling_limit() {
    use rand::RngExt;

    let mut config = super::Config::default();
    config.settings.optuna_init = true;
    config.settings.separable = true;
    let mut state = CmaesState::default();
    state.ensure_initialised(&config, &["x".into(), "y".into()]);
    // A deliberately infeasible mean makes every candidate fail the bounds
    // test, independently of the seed and normal draw.
    state.mean = vec![1e100; 2];
    let mut actual_rng = seed::rng_from_seed(77);
    let mut reference_rng = seed::rng_from_seed(77);
    for _ in 0..21 {
        let _ = super::standard_normals(&mut reference_rng, 2);
    }
    let point = state.draw_offspring(&mut actual_rng);
    assert_eq!(point.x, [1.0, 1.0]);
    assert_eq!(actual_rng.random::<u64>(), reference_rng.random::<u64>());
}

#[test]
fn optuna_init_resumes_and_rejects_a_different_initialized_setting() {
    let space = floats(2);
    let mut study = view(&space);
    let build = || {
        legacy()
            .with_separable(true)
            .unwrap()
            .with_optuna_init(true)
    };
    let sampler = build();
    let blank = sampler.state().unwrap().unwrap();
    assert_eq!(blank.version, 2);
    build().restore_state(&blank).unwrap();
    for number in 0..25 {
        let params = sampler
            .sample_relative(&study, &meta(number, 19), &space)
            .unwrap();
        let trial = finished(number, params.clone(), sphere(&params, 2));
        sampler.after_trial(&study, &trial).unwrap();
        study.upsert(trial);
    }
    assert!(sampler.generation().unwrap() > 0);
    let blob = sampler.state().unwrap().unwrap();
    assert_eq!(blob.version, 2);
    assert!(
        !blob.is("cmaes", 1),
        "a v1 reader must refuse the opt-in state"
    );
    assert_eq!(legacy().state().unwrap().unwrap().version, 1);

    let _ = legacy()
        .with_separable(true)
        .unwrap()
        .restore_state(&blob)
        .unwrap_err();
    let resumed = build();
    resumed.restore_state(&blob).unwrap();
    for number in 25..40 {
        let metadata = meta(number, 19);
        let left = sampler.sample_relative(&study, &metadata, &space).unwrap();
        let right = resumed.sample_relative(&study, &metadata, &space).unwrap();
        assert_eq!(left, right);
        let trial = finished(number, left.clone(), sphere(&left, 2));
        sampler.after_trial(&study, &trial).unwrap();
        resumed.after_trial(&study, &trial).unwrap();
        study.upsert(trial);
    }
    assert_eq!(sampler.state().unwrap(), resumed.state().unwrap());
    // A builder applied after initialization must not relabel an Optuna
    // machine as v1, where an older reader would ignore its persisted flag.
    let reconfigured = sampler.with_optuna_init(false);
    assert_eq!(reconfigured.state().unwrap().unwrap().version, 2);
}

/// The reverse toggle: a default machine relabelled with the opt-in after
/// initialization keeps its v1 equations, so the configuration it ran under
/// still restores the snapshot (no snapshot is unrestorable).
#[test]
fn optuna_init_applied_after_initialization_keeps_a_restorable_v1_state() {
    let space = floats(2);
    let mut study = view(&space);
    let build = || legacy().with_separable(true).unwrap();
    let sampler = build();
    for number in 0..12 {
        let params = sampler
            .sample_relative(&study, &meta(number, 19), &space)
            .unwrap();
        let trial = finished(number, params.clone(), sphere(&params, 2));
        sampler.after_trial(&study, &trial).unwrap();
        study.upsert(trial);
    }
    let reconfigured = sampler.with_optuna_init(true);
    let blob = reconfigured.state().unwrap().unwrap();
    assert_eq!(blob.version, 1);
    build().restore_state(&blob).unwrap();
    let _ = build()
        .with_optuna_init(true)
        .restore_state(&blob)
        .unwrap_err();
}

/// Optuna's `SepCMA` mode retries a boundary-crossing point before repairing it.
#[test]
fn optuna_separable_resamples_before_clipping() {
    let mut config = super::Config::default();
    config.settings.optuna_init = true;
    config.settings.separable = true;
    let mut resampling = CmaesState::default();
    resampling.ensure_initialised(&config, &["x".into(), "y".into()]);
    resampling.mean = vec![0.02, 0.8];
    resampling.sigma = 0.7;

    let mut clipped_config = config.clone();
    clipped_config.settings.optuna_init = false;
    let mut clipped = CmaesState::default();
    clipped.ensure_initialised(&clipped_config, &["x".into(), "y".into()]);
    clipped.mean = resampling.mean.clone();
    clipped.sigma = resampling.sigma;

    let mut differs_from_first_repaired_candidate = false;
    for seed in 0..100 {
        let first_candidate = clipped.draw_offspring(&mut seed::rng_from_seed(seed));
        let retried = resampling.draw_offspring(&mut seed::rng_from_seed(seed));
        assert!(retried.x.iter().all(|x| (0.0..=1.0).contains(x)));
        if retried.x != first_candidate.x {
            differs_from_first_repaired_candidate = true;
            break;
        }
    }
    assert!(
        differs_from_first_repaired_candidate,
        "fixture must reject at least one first candidate before clipping"
    );
}

// ---- incompatible combinations ------------------------------------------

/// Margin and warm start cannot combine with separable mode, in either builder
/// order — a typed [`Error::Sampler`], never a panic — while every other
/// combination, and switching a setting off, is accepted.
#[test]
fn optunas_incompatible_combinations_are_typed_errors() {
    let refused = |result: atune_core::Result<Cmaes>, what: &str| match result {
        Err(Error::Sampler(message)) => {
            assert!(message.contains("separable"), "{what}: {message}");
        }
        other => panic!("{what}: expected a typed refusal, got {other:?}"),
    };
    refused(
        legacy().with_margin(true).unwrap().with_separable(true),
        "margin, then separable",
    );
    refused(
        legacy().with_separable(true).unwrap().with_margin(true),
        "separable, then margin",
    );
    refused(
        legacy()
            .with_warm_start(sources(20, 0.0))
            .unwrap()
            .with_separable(true),
        "warm start, then separable",
    );
    refused(
        legacy()
            .with_separable(true)
            .unwrap()
            .with_warm_start(sources(20, 0.0)),
        "separable, then warm start",
    );

    // Compatible combinations.
    let both = legacy().with_separable(true).unwrap().with_active(true);
    assert!(both.separable() && both.active());
    let both = legacy()
        .with_margin(true)
        .unwrap()
        .with_warm_start(sources(20, 0.0))
        .unwrap()
        .with_active(true);
    assert!(both.margin() && both.warm_started() && both.active());
    // Switching off is never refused.
    let switched = legacy()
        .with_margin(true)
        .unwrap()
        .with_margin(false)
        .unwrap()
        .with_separable(true)
        .unwrap();
    assert!(switched.separable() && !switched.margin());

    // A warm start with nothing usable is refused at the builder.
    let mut failed = sources(3, 0.0);
    failed[0].state = TrialState::Failed;
    failed[1].values = Some(vec![f64::NAN]);
    failed[2].values = Some(vec![1.0, 2.0]);
    assert!(matches!(
        legacy().with_warm_start(failed),
        Err(Error::Sampler(_))
    ));
}

// ---- active ---------------------------------------------------------------

/// The active weights are Hansen's (2016) eq. 53, recomputed here longhand:
/// the positive half untouched, the negative half summing to `−α⁻` with the
/// smallest of the three bounds, and `Σw = 1 − α⁻`.
#[test]
fn the_active_weights_follow_the_tutorial() {
    for (dim, lambda) in [(2_usize, 6_usize), (5, 12), (3, 7), (10, 10)] {
        let plain = Constants::new(dim, lambda);
        let active = Constants::new_with_settings(
            dim,
            lambda,
            Settings {
                active: true,
                ..Settings::default()
            },
        );
        let n = as_f64(dim);
        let lambda_f = as_f64(lambda);
        let mu = lambda / 2;
        assert_eq!(active.weights, plain.weights, "positive weights unchanged");
        assert_eq!(active.mu_eff, plain.mu_eff);
        assert_eq!(active.c_1, plain.c_1);
        assert_eq!(active.c_mu, plain.c_mu);
        let c_mu_reference = (1.0 - plain.c_1 - 1e-8).min(
            2.0 * (plain.mu_eff - 2.0 + 1.0 / plain.mu_eff) / ((n + 2.0).powi(2) + plain.mu_eff),
        );
        assert_eq!(active.c_mu, c_mu_reference);

        let raw: Vec<f64> = (mu + 1..=lambda)
            .map(|k| ((lambda_f + 1.0) / 2.0).ln() - as_f64(k).ln())
            .collect();
        let neg_sum: f64 = raw.iter().filter(|w| **w < 0.0).map(|w| -w).sum();
        let neg_sq: f64 = raw.iter().filter(|w| **w < 0.0).map(|w| w * w).sum();
        let mu_eff_minus = neg_sum * neg_sum / neg_sq;
        let (c_1, c_mu, mu_eff) = (plain.c_1, plain.c_mu, plain.mu_eff);
        let alpha = (1.0 + c_1 / c_mu)
            .min(1.0 + 2.0 * mu_eff_minus / (mu_eff + 2.0))
            .min((1.0 - c_1 - c_mu) / (n * c_mu));

        assert_eq!(active.negative_weights.len(), lambda - mu);
        for (got, w) in active.negative_weights.iter().zip(&raw) {
            let want = if *w < 0.0 { alpha * w / neg_sum } else { 0.0 };
            assert!(
                (got - want).abs() < 1e-15,
                "d={dim} λ={lambda}: {got} vs {want}"
            );
            assert!(*got <= 0.0);
        }
        let sum: f64 = active.negative_weights.iter().sum();
        assert!(
            (sum + alpha).abs() < 1e-14,
            "negative weights sum to -alpha"
        );
        assert!((active.weight_sum - (1.0 - alpha)).abs() < 1e-14);
        if lambda % 2 == 1 {
            assert_eq!(
                active.negative_weights[0], 0.0,
                "the middle rank of an odd λ"
            );
        }
    }
    // c_μ = 0 (λ = 2, μ_eff = 1): no rank-μ term, so no negative weights.
    let tiny = Constants::new_with_settings(
        1,
        2,
        Settings {
            active: true,
            ..Settings::default()
        },
    );
    assert_eq!(tiny.weight_sum, 1.0);
    assert!(tiny.negative_weights.iter().all(|w| *w == 0.0));
}

/// One generation from `C = I`: the active update differs from the default
/// one by exactly `c_μ·α⁻·C + c_μ·Σ w°ᵢ yᵢyᵢᵀ` with `w°ᵢ = wᵢ·d/‖yᵢ‖²`, and the
/// mean, `σ` and both paths are identical.
#[test]
fn the_active_covariance_term_matches_a_hand_computation() {
    let names = ["x".to_owned(), "y".to_owned()];
    let lambda = 6;
    let config = |active| super::Config {
        lambda: Some(lambda),
        settings: Settings {
            active,
            ..Settings::default()
        },
        ..super::Config::default()
    };
    // Six offspring, admitted best first (losses ascending).
    let members: Vec<Vec<f64>> = vec![
        vec![0.62, 0.41],
        vec![0.55, 0.60],
        vec![0.47, 0.52],
        vec![0.30, 0.71],
        vec![0.66, 0.22],
        vec![0.38, 0.35],
    ];
    let plain = advance_generation(&config(false), &names, &members);
    let active = advance_generation(&config(true), &names, &members);
    assert_eq!(plain.mean, active.mean);
    assert_eq!(plain.sigma, active.sigma);
    assert_eq!(plain.p_sigma, active.p_sigma);
    assert_eq!(plain.p_c, active.p_c);

    let k = Constants::new_with_settings(
        2,
        lambda,
        Settings {
            active: true,
            ..Settings::default()
        },
    );
    let alpha = 1.0 - k.weight_sum;
    let sigma0 = super::DEFAULT_INITIAL_SIGMA;
    let want = expected_active_covariance(&k, &members, alpha, sigma0);
    for (r, row) in want.iter().enumerate() {
        for (c, delta) in row.iter().enumerate() {
            let got = linalg::at(&active.cov, 2, r, c) - linalg::at(&plain.cov, 2, r, c);
            assert!(
                (got - delta).abs() < 1e-12,
                "C[{r}][{c}]: active - default = {got}, hand-computed {delta}"
            );
        }
    }
    assert!(
        (alpha - 0.0).abs() > 1e-3,
        "the fixture must exercise a non-trivial alpha"
    );
}

fn advance_generation(
    config: &super::Config,
    names: &[String],
    members: &[Vec<f64>],
) -> CmaesState {
    let mut state = CmaesState::default();
    state.ensure_initialised(config, names);
    for (rank, x) in members.iter().enumerate() {
        state.admit(as_f64(rank), x.clone());
    }
    assert_eq!(state.generation, 1);
    state
}

fn expected_active_covariance(
    constants: &Constants,
    members: &[Vec<f64>],
    alpha: f64,
    sigma: f64,
) -> [[f64; 2]; 2] {
    let mut expected = [[0.0; 2]; 2];
    for (row, values) in expected.iter_mut().enumerate() {
        for (column, value) in values.iter_mut().enumerate() {
            *value = if row == column {
                constants.c_mu * alpha
            } else {
                0.0
            };
        }
    }
    for (offset, weight) in constants.negative_weights.iter().enumerate() {
        let y: Vec<f64> = members[3 + offset]
            .iter()
            .map(|x| (x - 0.5) / sigma)
            .collect();
        // C^(-1/2) = I in the first generation.
        let length = y[0] * y[0] + y[1] * y[1] + super::ACTIVE_EPS;
        let corrected_weight = weight * 2.0 / length;
        for (row, values) in expected.iter_mut().enumerate() {
            for (column, value) in values.iter_mut().enumerate() {
                *value += constants.c_mu * corrected_weight * y[row] * y[column];
            }
        }
    }
    expected
}

// ---- separable ------------------------------------------------------------

/// sep-CMA-ES keeps the full model's `c₁` and multiplies the reference
/// `c_μ_full` by `(d + 2)/3` (Ros & Hansen 2008), as the `cmaes` library's
/// `SepCMA` does (`_sepcma.py`), then caps it at `1 - c₁` as pycma does
/// at `d = 1` the factor is `1` and every constant coincides.
#[test]
fn separable_rates_are_scaled_by_d_plus_two_over_three() {
    let sep = Settings {
        separable: true,
        ..Settings::default()
    };
    for dim in [2_usize, 4, 10, 40] {
        let lambda = super::default_population_size(dim);
        let full = Constants::new(dim, lambda);
        let diag = Constants::new_with_settings(dim, lambda, sep);
        let factor = (as_f64(dim) + 2.0) / 3.0;
        let n = as_f64(dim);
        let cmu_full = 2.0 / full.mu_eff / (n + 2.0_f64.sqrt()).powi(2)
            + (1.0 - 1.0 / full.mu_eff)
                * 1.0_f64.min((2.0 * full.mu_eff - 1.0) / ((n + 2.0).powi(2) + full.mu_eff));
        assert_eq!(diag.c_1, full.c_1);
        assert!((diag.c_mu - (factor * cmu_full).min(1.0 - diag.c_1)).abs() < 1e-15);
        assert_eq!(diag.eigen_interval, 1);
        assert_eq!(diag.weights, full.weights);
        assert_eq!(diag.c_sigma, (full.mu_eff + 2.0) / (n + full.mu_eff + 3.0));
        assert_eq!(
            diag.d_sigma,
            1.0 + diag.c_sigma + 2.0 * (((diag.mu_eff - 1.0) / (n + 1.0)).sqrt() - 1.0).max(0.0)
        );
        assert_eq!(diag.c_c, 4.0 / (n + 4.0));
    }
    let one = Constants::new(1, 4);
    assert_eq!(Constants::new_with_settings(1, 4, sep), one);
}

#[test]
fn separable_rank_mu_rate_is_capped_after_scaling() {
    let settings = Settings {
        separable: true,
        ..Settings::default()
    };
    let constants = Constants::new_with_settings(2, 100, settings);
    assert!(constants.c_mu > 1.0 - constants.c_1 - 1e-12);
    assert!(constants.c_mu <= 1.0 - constants.c_1);
}

/// The covariance stays exactly diagonal and `B = I` on a rotated problem,
/// where the full model would learn off-diagonal terms.
#[test]
fn separable_mode_keeps_the_covariance_diagonal() {
    let d = 4;
    let space = floats(d);
    let full = legacy();
    let sep = configured(false, true, false);
    run(&full, &space, 3, 240, |a| ellipsoid(a, d, true));
    run(&sep, &space, 3, 240, |a| ellipsoid(a, d, true));
    let full_cov = full.covariance().unwrap().unwrap();
    assert!(
        (0..d).any(|r| (0..d).any(|c| r != c && full_cov[r][c].abs() > 1e-6)),
        "the full model must learn the rotation (else this test is vacuous)"
    );
    let cov = sep.covariance().unwrap().unwrap();
    for (r, row) in cov.iter().enumerate() {
        for (c, value) in row.iter().enumerate() {
            if r != c {
                assert_eq!(*value, 0.0, "C[{r}][{c}]");
            }
        }
    }
    assert_eq!(sep.covariance_resets().unwrap(), 0);
    let state = sep.state.lock().unwrap();
    assert_eq!(state.basis, linalg::identity(d));
}

/// One diagonal covariance update matches sep-CMA-ES's rank-one plus weighted
/// rank-μ formula by hand.
#[test]
fn separable_diagonal_update_matches_reference_formula() {
    let constants = Constants::new_with_settings(
        2,
        4,
        Settings {
            separable: true,
            ..Settings::default()
        },
    );
    let steps = vec![
        vec![0.2, -0.1],
        vec![-0.3, 0.4],
        vec![0.5, 0.2],
        vec![-0.1, -0.6],
    ];
    let pc = [0.15, -0.25];
    let delta_h = 0.12;
    let state = CmaesState {
        dim: 2,
        cov: linalg::identity(2),
        p_c: pc.to_vec(),
        inv_sqrt: linalg::identity(2),
        settings: Settings {
            separable: true,
            ..Settings::default()
        },
        ..CmaesState::default()
    };
    let got = state.updated_covariance(&constants, &steps, delta_h);
    let decay = 1.0 + constants.c_1 * delta_h - constants.c_1 - constants.c_mu;
    for i in 0..2 {
        let rank_mu: f64 = constants
            .weights
            .iter()
            .zip(&steps)
            .map(|(weight, step)| weight * step[i] * step[i])
            .sum();
        let want = decay + constants.c_1 * pc[i] * pc[i] + constants.c_mu * rank_mu;
        assert!((linalg::at(&got, 2, i, i) - want).abs() < 1e-15);
        assert_eq!(linalg::at(&got, 2, i, 1 - i), 0.0);
    }
}

// ---- margin ---------------------------------------------------------------

/// The standard-normal helpers the margin needs: `Φ`, and its upper-tail
/// inverse, at textbook values and round-tripping each other.
#[test]
fn the_normal_helpers_are_calibrated() {
    // The shared `Φ` (`atune_core::special`) is far inside this bound; the
    // full-precision accuracy test lives with it.
    let relative = |got: f64, want: f64| ((got - want) / want).abs();
    assert!(relative(margin::norm_cdf(0.0), 0.5) < 1.2e-7);
    assert!(relative(margin::norm_cdf(1.959_963_984_540_054), 0.975) < 1.2e-7);
    assert!(relative(margin::norm_cdf(-3.0), 0.001_349_898_031_630_094_6) < 1.2e-7);
    assert!(relative(margin::norm_cdf(-6.0), 9.865_876_450_376_982e-10) < 1.2e-7);
    assert!((margin::norm_upper_quantile(0.025) - 1.959_963_984_540_054).abs() < 1e-8);
    assert!((margin::norm_upper_quantile(0.5)).abs() < 1e-12);
    for p in [1e-8, 1e-4, 0.01, 0.05, 0.2, 0.45] {
        let q = margin::norm_upper_quantile(p);
        let back = 1.0 - margin::norm_cdf(q);
        assert!(((back - p) / p).abs() < 1e-6, "p = {p}: {back}");
    }
}

/// The thresholds are the exact rounding points of `from_unit`: midway
/// between grid points for linear integers and stepped floats, at
/// `ln(v ± ½)` for a log integer, and a single threshold, returned twice, for
/// an edge cell.
#[test]
fn margin_cell_limits_are_the_rounding_points() {
    let int = Distribution::try_new_with_int(0, 10).unwrap();
    let (low, up) = margin::cell_limits(&int, 0.33).unwrap();
    assert!((low - 0.25).abs() < 1e-12 && (up - 0.35).abs() < 1e-12);
    let (low, up) = margin::cell_limits(&int, 0.01).unwrap();
    assert!((low - 0.05).abs() < 1e-12 && low == up, "the lowest cell");
    let (low, up) = margin::cell_limits(&int, 1.0).unwrap();
    assert!((low - 0.95).abs() < 1e-12 && low == up, "the highest cell");

    let stepped = Distribution::try_new_with_stepped_float(0.0, 1.0, 0.125).unwrap();
    let (low, up) = margin::cell_limits(&stepped, 0.5).unwrap();
    assert!((low - 0.4375).abs() < 1e-12 && (up - 0.5625).abs() < 1e-12);

    let log = Distribution::try_new_with_log_int(8, 512).unwrap();
    let u = log.to_unit(&ParamValue::I64(20)).unwrap();
    let (low, up) = margin::cell_limits(&log, u).unwrap();
    let span = 512f64.ln() - 8f64.ln();
    assert!((low - (19.5f64.ln() - 8f64.ln()) / span).abs() < 1e-9);
    assert!((up - (20.5f64.ln() - 8f64.ln()) / span).abs() < 1e-9);
    for limit in [low, up] {
        let below = log.from_unit(limit - 1e-9).unwrap();
        let above = log.from_unit(limit + 1e-9).unwrap();
        assert_ne!(below, above, "{limit} must be a rounding point");
    }

    assert!(margin::is_discrete_axis(&int));
    assert!(margin::is_discrete_axis(&stepped));
    assert!(!margin::is_discrete_axis(&log));
    assert!(margin::is_log_axis(&log));
    assert!(!margin::is_log_axis(
        &Distribution::try_new_with_log_int(8, 8).unwrap()
    ));
    assert!(!margin::is_discrete_axis(
        &Distribution::try_new_with_int(3, 3).unwrap()
    ));
    assert!(!margin::is_discrete_axis(&Distribution::new_with_boolean()));
    assert!(!margin::is_discrete_axis(
        &Distribution::try_new_with_categorical_labels(["a", "b"]).unwrap()
    ));
    assert!(!margin::is_discrete_axis(
        &Distribution::try_new_with_float(0.0, 1.0).unwrap()
    ));
}

/// Regular integer and stepped-float cells use the same midpoint limits as
/// `CMAwM`'s `(low + high) / 2` grid formula.
#[test]
fn regular_margin_cell_limits_equal_reference_midpoints() {
    let integer = Distribution::try_new_with_stepped_int(-4, 20, 4).unwrap();
    let (low, high) = (-4.0, 20.0);
    let u = integer.to_unit(&ParamValue::I64(8)).unwrap();
    let limits = margin::cell_limits(&integer, u).unwrap();
    assert!((limits.0 - ((4.0 + 8.0) / 2.0 - low) / (high - low)).abs() < 1e-15);
    assert!((limits.1 - ((8.0 + 12.0) / 2.0 - low) / (high - low)).abs() < 1e-15);

    let stepped = Distribution::try_new_with_stepped_float(-1.0, 2.0, 0.5).unwrap();
    let u = stepped.to_unit(&ParamValue::F64(0.5)).unwrap();
    let limits = margin::cell_limits(&stepped, u).unwrap();
    assert!((limits.0 - ((0.0 + 0.5) / 2.0 + 1.0) / 3.0).abs() < 1e-15);
    assert!((limits.1 - ((0.5 + 1.0) / 2.0 + 1.0) / 3.0).abs() < 1e-15);
}

/// The correction restores the margin: an interior cell's two tails are each
/// raised to `α/2`, an edge cell's single tail to `α`, and a cell whose tails
/// already meet the floor is left exactly as it was.
#[test]
fn the_margin_correction_lower_bounds_the_probability_of_leaving_the_cell() {
    let alpha = 0.05;
    // Interior cell [0.25, 0.35], collapsed spread.
    let fixed = margin::correct(0.31, 1e-3, 1.0, alpha, (0.25, 0.35));
    let sd = 1e-3 * fixed.scale;
    let low = margin::norm_cdf((0.25 - fixed.mean) / sd);
    let up = 1.0 - margin::norm_cdf((0.35 - fixed.mean) / sd);
    assert!(
        (low - alpha / 2.0).abs() < 1e-6 && (up - alpha / 2.0).abs() < 1e-6,
        "{low} {up}"
    );
    assert!(fixed.scale > 1.0, "a collapsed axis must be widened");

    // Edge cell: one threshold at 0.05, mean at the bottom.
    let edge = margin::correct(0.0, 1e-3, 1.0, alpha, (0.05, 0.05));
    let cross = 1.0 - margin::norm_cdf((0.05 - edge.mean) / 1e-3);
    assert!((cross - alpha).abs() < 1e-6, "{cross}");
    assert_eq!(edge.scale, 1.0, "the edge case moves only the mean");
    let edge = margin::correct(1.0, 1e-3, 1.0, alpha, (0.95, 0.95));
    let cross = margin::norm_cdf((0.95 - edge.mean) / 1e-3);
    assert!((cross - alpha).abs() < 1e-6, "{cross}");

    // Nothing to correct: unchanged to the bit.
    let wide = margin::correct(0.3, 0.05, 1.3, alpha, (0.25, 0.35));
    assert_eq!((wide.mean, wide.scale), (0.3, 1.3));
    let wide = margin::correct(0.0, 0.5, 1.0, alpha, (0.05, 0.05));
    assert_eq!((wide.mean, wide.scale), (0.0, 1.0));
}

/// One-tail correction matches `CMAwM`'s equations by hand: only tails are
/// floored, while `mid_cdf` remains the original middle probability.
#[test]
fn margin_correction_uses_original_middle_probability() {
    let (mean, base_sd, scale, alpha) = (0.251, 0.01, 1.0, 0.05);
    let (low_limit, up_limit) = (0.25, 0.35);
    let low = margin::norm_cdf((low_limit - mean) / (base_sd * scale));
    let up = margin::norm_cdf((mean - up_limit) / (base_sd * scale));
    let mid = 1.0 - (low + up);
    let floor = alpha / 2.0;
    let (low, up) = (low.max(floor), up.max(floor));
    let (low, up) = (
        low + (1.0 - low - up - mid) * (low - floor) / (low + mid + up - 3.0 * floor),
        up + (1.0 - low - up - mid) * (up - floor) / (low + mid + up - 3.0 * floor),
    );
    let low = low.clamp(1e-10, 0.5 - 1e-10);
    let up = up.clamp(1e-10, 0.5 - 1e-10);
    let chi_low = margin::norm_upper_quantile(low);
    let chi_up = margin::norm_upper_quantile(up);
    let want = Corrected {
        mean: (low_limit * chi_up + up_limit * chi_low) / (chi_low + chi_up),
        scale: (up_limit - low_limit) / ((chi_low + chi_up) * base_sd),
    };
    let got = margin::correct(mean, base_sd, scale, alpha, (low_limit, up_limit));
    assert!((got.mean - want.mean).abs() < 1e-12);
    assert!((got.scale - want.scale).abs() < 1e-12);
}

/// With both tails at or above `alpha/2` the reference's correction moves no
/// probability (its excess term is zero), so it is an identity whatever the
/// middle probability is. Here the middle is below `alpha/2`: the cell is
/// returned unchanged rather than through an approximate `Φ`/`Φ⁻¹` round trip.
#[test]
fn interior_with_satisfied_tails_is_exact_noop() {
    let (mean, base_sd, scale, alpha) = (0.3, 2.0, 1.0, 0.05);
    let limits = (0.25, 0.35);
    let low = margin::norm_cdf((limits.0 - mean) / (base_sd * scale));
    let up = margin::norm_cdf((mean - limits.1) / (base_sd * scale));
    assert!(low >= alpha / 2.0 && up >= alpha / 2.0 && low.max(up) <= 0.5);
    assert!(
        1.0 - low - up < alpha / 2.0,
        "the middle must be below the floor"
    );
    let got = margin::correct(mean, base_sd, scale, alpha, limits);
    assert_eq!(
        (got.mean.to_bits(), got.scale.to_bits()),
        (mean.to_bits(), scale.to_bits())
    );
}

/// Under margin, integer and stepped axes are driven and categoricals and
/// booleans are not; without it a discrete-only space is refused and with it
/// accepted.
#[test]
fn margin_drives_the_integer_and_stepped_axes() {
    let space = mixed();
    let cmaes = configured(false, false, true);
    let trace = run(&cmaes, &space, 11, 40, |a| f(a, "x0").abs());
    assert_eq!(
        cmaes.driven().unwrap(),
        ["x0", "lr", "n", "k", "width", "p"]
    );
    assert_in_support(&space, &trace, "margin on a mixed space");
    let state = cmaes.state.lock().unwrap();
    assert!(state.discrete.get(4).is_some_and(Option::is_none));
    assert_eq!(state.margin_scale.get(4), Some(&1.0));

    let ints = SpaceSchema::try_new([
        ParamSpec::try_new("a", Distribution::try_new_with_int(0, 5).unwrap()).unwrap(),
        ParamSpec::try_new("b", Distribution::try_new_with_int(-3, 3).unwrap()).unwrap(),
    ])
    .unwrap();
    let v = view(&ints);
    assert!(matches!(
        legacy().sample_relative(&v, &meta(0, 1), &ints),
        Err(Error::Sampler(_))
    ));
    let margin = configured(false, false, true);
    let trace = run(&margin, &ints, 1, 30, |a| {
        let (x, y) = (i(a, "a") - 2, i(a, "b") + 1);
        as_f64(usize::try_from(x * x + y * y).unwrap())
    });
    assert_in_support(&ints, &trace, "margin on an integer-only space");
    assert_eq!(margin.driven().unwrap(), ["a", "b"]);
}

/// The case margin exists for. One float and one integer `n ∈ [0, 10]`; the
/// float dominates the objective, so the step size collapses while `n` still
/// sits where the early random walk left it. Plain CMA-ES — the integer
/// encoded as a continuous coordinate rounded in the objective, which is what
/// an unmargined CMA-ES does with an integer — freezes `n` at a wrong value:
/// every offspring of its last generations evaluates the same integer. With
/// margin, `n` keeps moving and reaches the optimum `n = 8`.
///
/// Measured over seeds `0..128` with this fixture and budget: plain CMA-ES
/// froze `n` at a wrong value (one integer across the last 120 offspring) on
/// 86/128 seeds, and margin kept sampling several integers and found `n = 8`
/// on 128/128. The asserted seed is one of the 86.
#[test]
fn plain_cmaes_freezes_an_integer_and_margin_does_not() {
    const TRIALS: u64 = 600;
    const SEED: u64 = 4;
    let score = |x: f64, n: i64| {
        let dx = x - 0.3;
        let dn = as_f64(usize::try_from((n - 8).abs()).unwrap());
        100.0 * dx * dx + 1e-3 * dn
    };

    // Plain: n as a float over [-0.5, 10.5], rounded by the objective.
    let plain_space = SpaceSchema::try_new([
        ParamSpec::try_new("x", Distribution::try_new_with_float(-1.0, 1.0).unwrap()).unwrap(),
        ParamSpec::try_new("n", Distribution::try_new_with_float(-0.5, 10.5).unwrap()).unwrap(),
    ])
    .unwrap();
    let rounded = |a: &Assignment| {
        #[expect(clippy::cast_possible_truncation, reason = "a small rounded float")]
        let n = f(a, "n").round().clamp(0.0, 10.0) as i64;
        n
    };
    let plain = legacy();
    let plain_trace = run(&plain, &plain_space, SEED, TRIALS, |a| {
        score(f(a, "x"), rounded(a))
    });

    // Margin: n as a genuine integer.
    let margin_space = SpaceSchema::try_new([
        ParamSpec::try_new("x", Distribution::try_new_with_float(-1.0, 1.0).unwrap()).unwrap(),
        ParamSpec::try_new("n", Distribution::try_new_with_int(0, 10).unwrap()).unwrap(),
    ])
    .unwrap();
    let margin = configured(false, false, true);
    let margin_trace = run(&margin, &margin_space, SEED, TRIALS, |a| {
        score(f(a, "x"), i(a, "n"))
    });
    assert_in_support(&margin_space, &margin_trace, "margin");

    let tail = 120;
    let plain_tail: Vec<i64> = plain_trace[plain_trace.len() - tail..]
        .iter()
        .map(|(a, _)| rounded(a))
        .collect();
    assert!(
        plain_tail.iter().all(|n| *n == plain_tail[0]) && plain_tail[0] != 8,
        "plain CMA-ES should have frozen n at a wrong value, last {tail}: {plain_tail:?}"
    );
    let margin_tail: Vec<i64> = margin_trace[margin_trace.len() - tail..]
        .iter()
        .map(|(a, _)| i(a, "n"))
        .collect();
    assert!(
        margin_tail.iter().any(|n| *n != margin_tail[0]),
        "margin must keep sampling more than one integer: {margin_tail:?}"
    );
    let (best_assignment, _) = margin_trace
        .iter()
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .unwrap();
    assert_eq!(i(best_assignment, "n"), 8, "margin must find n = 8");
}

// ---- warm start -----------------------------------------------------------

/// The warm-start distribution is the formula, recomputed longhand on a fixed
/// source set: the best `⌊0.1·N⌋` compatible sources (unusable and
/// incompatible ones are dropped first) give `μ`, `Σ = α²I + (1/k)Σxxᵀ − μμᵀ`,
/// `σ₀ = det(Σ)^(1/4)` and `C₀ = Σ/√det(Σ)` in unit coordinates.
#[test]
fn the_warm_start_distribution_is_the_formula() {
    let space = floats(2);
    let mut trials = sources(30, 0.25);
    // Dropped at the builder: not complete, non-finite, multi-objective.
    let mut extra = sources(3, 0.25);
    extra[0].state = TrialState::Pruned;
    extra[1].values = Some(vec![f64::INFINITY]);
    extra[2].values = Some(vec![0.0, 0.0]);
    trials.extend(extra);
    // Dropped at the first sample: missing x1, out of the live range, and a
    // recorded-distribution name set that is incomplete.
    let mut missing = sources(1, 0.25).remove(0);
    missing.params = Assignment::from_iter([("x0", ParamValue::F64(0.25))]);
    missing.values = Some(vec![-10.0]);
    let mut outside = sources(1, 0.25).remove(0);
    outside.params.insert("x0", ParamValue::F64(3.0));
    outside.values = Some(vec![-10.0]);
    let mut missing_distribution = sources(1, 0.25).remove(0);
    missing_distribution.distributions.remove("x1");
    missing_distribution.values = Some(vec![-10.0]);
    trials.extend([missing, outside, missing_distribution]);

    // Longhand: the 30 compatible sources, best three by value.
    let mut ranked: Vec<(Vec<f64>, f64)> = sources(30, 0.25)
        .iter()
        .map(|t| {
            let unit = |name| (f(&t.params, name) + 1.0) / 2.0;
            (vec![unit("x0"), unit("x1")], t.values.as_ref().unwrap()[0])
        })
        .collect();
    ranked.sort_by(|a, b| a.1.total_cmp(&b.1));
    let top = &ranked[..3];
    let mu: Vec<f64> = (0..2)
        .map(|d| top.iter().map(|(x, _)| x[d]).sum::<f64>() / 3.0)
        .collect();
    let mut sigma = [[0.0; 2]; 2];
    for (r, row) in sigma.iter_mut().enumerate() {
        for (c, slot) in row.iter_mut().enumerate() {
            let second = top.iter().map(|(x, _)| x[r] * x[c]).sum::<f64>() / 3.0;
            let prior = if r == c {
                WARM_START_ALPHA.powi(2)
            } else {
                0.0
            };
            *slot = prior + second - mu[r] * mu[c];
        }
    }
    let det = sigma[0][0].mul_add(sigma[1][1], -(sigma[0][1] * sigma[1][0]));
    let sigma0 = det.powf(0.25);

    let cmaes = legacy().with_warm_start(trials).unwrap();
    let v = view(&space);
    cmaes.sample_relative(&v, &meta(0, 9), &space).unwrap();
    let mean = cmaes.mean().unwrap().unwrap();
    for d in 0..2 {
        assert!(
            (mean[d] - mu[d]).abs() < 1e-12,
            "mean[{d}] {} vs {}",
            mean[d],
            mu[d]
        );
    }
    let got_sigma = cmaes.sigma().unwrap().unwrap();
    assert!(
        (got_sigma - sigma0).abs() < 1e-12,
        "{got_sigma} vs {sigma0}"
    );
    let cov = cmaes.covariance().unwrap().unwrap();
    for r in 0..2 {
        for c in 0..2 {
            let want = sigma[r][c] / det.sqrt();
            assert!(
                (cov[r][c] - want).abs() < 1e-10,
                "C[{r}][{c}] {} vs {want}",
                cov[r][c]
            );
        }
    }
    // det C₀ = 1, so σ₀²C₀ = Σ.
    let det_c = cov[0][0].mul_add(cov[1][1], -(cov[0][1] * cov[1][0]));
    assert!((det_c - 1.0).abs() < 1e-10);

    // The live direction ranks the sources: maximizing picks the worst three.
    let worst: Vec<f64> = {
        let tail = &ranked[ranked.len() - 3..];
        (0..2)
            .map(|d| tail.iter().map(|(x, _)| x[d]).sum::<f64>() / 3.0)
            .collect()
    };
    let maximizing = legacy().with_warm_start(sources(30, 0.25)).unwrap();
    maximizing
        .sample_relative(&view_with(&space, Direction::Maximize), &meta(0, 9), &space)
        .unwrap();
    let mean = maximizing.mean().unwrap().unwrap();
    for d in 0..2 {
        assert!((mean[d] - worst[d]).abs() < 1e-12);
    }
}

/// Too few compatible sources for `⌊0.1·N⌋ ≥ 1`, or none at all, is a typed
/// error from the first sample — and the sampler stays uninitialised rather
/// than half-built.
#[test]
fn too_few_compatible_sources_is_a_typed_error() {
    let space = floats(2);
    let v = view(&space);
    let few = legacy().with_warm_start(sources(9, 0.0)).unwrap();
    assert!(matches!(
        few.sample_relative(&v, &meta(0, 1), &space),
        Err(Error::Sampler(_))
    ));
    assert!(few.mean().unwrap().is_none());

    let other = SpaceSchema::try_new([ParamSpec::try_new(
        "a",
        Distribution::try_new_with_float(0.0, 1.0).unwrap(),
    )
    .unwrap()])
    .unwrap();
    let none = legacy().with_warm_start(sources(40, 0.0)).unwrap();
    assert!(matches!(
        none.sample_relative(&view(&other), &meta(0, 1), &other),
        Err(Error::Sampler(_))
    ));
    // Ten sources select exactly one.
    let ten = legacy().with_warm_start(sources(10, 0.0)).unwrap();
    ten.sample_relative(&v, &meta(0, 1), &space).unwrap();
    assert!(ten.mean().unwrap().is_some());
}

// ---- every mode: deterministic, in bounds, restorable ---------------------

/// Every setting and every compatible combination: a fixed seed reproduces
/// the run, every value lies in its declared support, the state stays finite,
/// and a restore into a fresh, identically configured sampler draws the
/// identical next offspring.
#[test]
fn every_mode_is_deterministic_in_bounds_and_restorable() {
    let space = mixed();
    for name in [
        "active",
        "separable",
        "margin",
        "warm",
        "active+separable",
        "active+margin",
        "margin+warm",
    ] {
        assert_mode_replays(name, &space, &build_mode, &mixed_objective);
    }
}

fn build_mode(name: &str) -> Cmaes {
    match name {
        "active" => configured(true, false, false),
        "separable" => configured(false, true, false),
        "margin" => configured(false, false, true),
        "warm" => legacy().with_warm_start(mixed_sources()).unwrap(),
        "active+separable" => configured(true, true, false),
        "active+margin" => configured(true, false, true),
        "margin+warm" => configured(false, false, true)
            .with_warm_start(mixed_sources())
            .unwrap(),
        other => panic!("unknown mode {other}"),
    }
}

fn mixed_objective(a: &Assignment) -> f64 {
    let x = f(a, "x0") - 0.4;
    let n = f64::from(i32::try_from(i(a, "n")).unwrap()) - 6.0;
    let p = f(a, "p") - 0.25;
    x.mul_add(x, 0.01 * n * n) + p * p + (f(a, "lr").ln() + 6.0).powi(2) * 1e-3
}

fn assert_mode_replays(
    name: &str,
    space: &SpaceSchema,
    build: &impl Fn(&str) -> Cmaes,
    objective: &impl Fn(&Assignment) -> f64,
) {
    let first = build(name);
    let a = run(&first, space, 21, 150, objective);
    let b = run(&build(name), space, 21, 150, objective);
    assert_eq!(a, b, "{name}: a fixed seed must reproduce the run");
    assert!(
        a.iter().any(|(x, _)| *x != a[0].0),
        "{name}: the sampler must not be constant"
    );
    assert_in_support(space, &a, name);
    {
        let state = first.state.lock().unwrap();
        assert!(
            state.generation > 5,
            "{name}: {} generations",
            state.generation
        );
        assert!(linalg::all_finite(&state.cov) && linalg::all_finite(&state.mean));
        assert!(state.mean.iter().all(|m| (0.0..=1.0).contains(m)));
        assert!(state.sigma.is_finite() && state.sigma > 0.0);
    }

    // Restore into a fresh sampler and continue identically.
    let blob = first.state().unwrap().unwrap();
    let resumed = build(name);
    resumed.restore_state(&blob).unwrap();
    let v = view(space);
    for n in 150..160 {
        let left = first.sample_relative(&v, &meta(n, 21), space).unwrap();
        let right = resumed.sample_relative(&v, &meta(n, 21), space).unwrap();
        assert_eq!(left, right, "{name}: trial {n} after a restore");
        let value = objective(&left);
        first
            .after_trial(&v, &finished(n, left.clone(), value))
            .unwrap();
        resumed.after_trial(&v, &finished(n, right, value)).unwrap();
    }
    assert_eq!(
        first.state().unwrap().unwrap(),
        resumed.state().unwrap().unwrap(),
        "{name}: the resumed state must match"
    );
}

/// Sources over the [`mixed`] space for the warm-start modes.
fn mixed_sources() -> Vec<FrozenTrial> {
    let space = mixed();
    (0..40_u64)
        .map(|n| {
            let t = f64::from(u32::try_from(n).unwrap());
            let mut params = Assignment::new();
            for (k, spec) in space.iter().enumerate() {
                let u = (t * 0.618_033_988_75 + as_f64(k) * 0.29).fract();
                params.insert(spec.name(), spec.distribution().from_unit(u).unwrap());
            }
            let value = (f(&params, "x0") - 0.4).powi(2);
            let mut trial = finished(n, params, value);
            for spec in &space {
                trial
                    .distributions
                    .insert(spec.name().to_owned(), spec.distribution().clone());
            }
            trial
        })
        .collect()
}

/// Active, separable and margin are part of the sampler's identity: a blob
/// saved under one setting is refused by a sampler configured otherwise, in
/// both directions, and a default blob still restores into a default sampler.
#[test]
fn a_restore_under_different_settings_is_refused() {
    let space = floats(2);
    let objective = |a: &Assignment| sphere(a, 2);
    for (saved, live) in [
        (configured(true, false, false), legacy()),
        (legacy(), configured(true, false, false)),
        (configured(false, true, false), legacy()),
        (
            configured(false, false, true),
            configured(true, false, true),
        ),
    ] {
        run(&saved, &space, 5, 20, objective);
        let blob = saved.state().unwrap().unwrap();
        assert!(
            matches!(live.restore_state(&blob), Err(Error::Sampler(_))),
            "{:?} restored into a sampler configured {:?}",
            saved.config.settings,
            live.config.settings
        );
    }
    let plain = legacy();
    run(&plain, &space, 5, 20, objective);
    legacy()
        .restore_state(&plain.state().unwrap().unwrap())
        .unwrap();
    // Warm start only chooses the start: not part of the identity.
    let warm = legacy().with_warm_start(sources(20, 0.3)).unwrap();
    run(&warm, &space, 5, 20, objective);
    legacy()
        .restore_state(&warm.state().unwrap().unwrap())
        .unwrap();
}

/// A margin blob with a corrupted axis scaling, and a separable blob with an
/// off-diagonal entry, are refused field by field.
#[test]
fn a_corrupt_opt_in_blob_is_refused() {
    let space = floats(2);
    let margin = configured(false, false, true);
    run(&margin, &space, 5, 20, |a| sphere(a, 2));
    let mut state = margin.state.lock().unwrap().clone();
    state.margin_scale = vec![1.0];
    let blob = StateBlob::encode("cmaes", 1, &state).unwrap();
    assert!(matches!(
        configured(false, false, true).restore_state(&blob),
        Err(Error::Sampler(_))
    ));
    state.margin_scale = vec![1.0, -2.0];
    let blob = StateBlob::encode("cmaes", 1, &state).unwrap();
    let _ = configured(false, false, true)
        .restore_state(&blob)
        .unwrap_err();

    let sep = configured(false, true, false);
    run(&sep, &space, 5, 20, |a| sphere(a, 2));
    let mut state = sep.state.lock().unwrap().clone();
    state.cov[1] = 0.1;
    state.cov[2] = 0.1;
    let blob = StateBlob::encode("cmaes", 1, &state).unwrap();
    assert!(matches!(
        configured(false, true, false).restore_state(&blob),
        Err(Error::Sampler(_))
    ));
}

// ---- every opt-in changes the seeded trajectory ---------------------------

/// A run's `(assignment, value)` pairs, in trial order.
type Trace = Vec<(Assignment, f64)>;

/// The index of the first trial whose assignment differs between two traces.
fn first_divergence(a: &[(Assignment, f64)], b: &[(Assignment, f64)]) -> Option<usize> {
    a.iter().zip(b).position(|(x, y)| x.0 != y.0)
}

/// How many trials from `from` on draw a different assignment in the two
/// traces.
fn differing_from(a: &[(Assignment, f64)], b: &[(Assignment, f64)], from: usize) -> usize {
    a.iter()
        .zip(b)
        .skip(from)
        .filter(|(x, y)| x.0 != y.0)
        .count()
}

/// Runs `opt_in` and a default [`Cmaes`] on the same space, seed and
/// objective, and asserts the opt-in's assignments differ from the default's
/// on at least nine in ten trials past the first generation. Returns both
/// traces and the opt-in's `λ`.
fn assert_changes_trajectory(
    name: &str,
    opt_in: &Cmaes,
    space: &SpaceSchema,
    seed: u64,
    trials: u64,
    objective: impl Fn(&Assignment) -> f64,
) -> (Trace, Trace, usize) {
    let plain = legacy();
    let changed = run(opt_in, space, seed, trials, &objective);
    let default = run(&plain, space, seed, trials, &objective);
    let lambda = opt_in.population_size().unwrap().unwrap();
    assert!(
        opt_in.generation().unwrap() >= 10,
        "{name}: the run must span many generations"
    );
    let later = changed.len() - lambda;
    let differing = differing_from(&changed, &default, lambda);
    assert!(
        differing * 10 >= later * 9,
        "{name}: only {differing}/{later} trials past the first generation differ from the default"
    );
    (changed, default, lambda)
}

/// Active weights change the search, not the start: on a rotated ellipsoid
/// the first generation (same seed, same initial distribution) is the
/// default's draw for draw, and the very first offspring of the second
/// generation — sampled after one active covariance update — already differs.
#[test]
fn active_weights_change_the_seeded_trajectory() {
    const D: usize = 4;
    let space = floats(D);
    let active = configured(true, false, false);
    let (changed, default, lambda) =
        assert_changes_trajectory("active", &active, &space, 3, 200, |a| ellipsoid(a, D, true));
    assert_eq!(
        first_divergence(&changed, &default),
        Some(lambda),
        "active must match the default for exactly one generation"
    );
}

/// Separable mode likewise shares the first generation with the default and
/// departs from it right after the first (diagonal-only) covariance update, on
/// the rotated ellipsoid the full model would learn the rotation of.
#[test]
fn separable_mode_changes_the_seeded_trajectory() {
    const D: usize = 4;
    let space = floats(D);
    let sep = configured(false, true, false);
    let (changed, default, lambda) =
        assert_changes_trajectory("separable", &sep, &space, 3, 200, |a| ellipsoid(a, D, true));
    assert_eq!(
        first_divergence(&changed, &default),
        Some(lambda),
        "separable must match the default for exactly one generation"
    );
}

/// Margin on the [`mixed`] space: the float `x0` dominates, so the step size
/// collapses while `n`, `k` and `p` carry a small residual. The default draws
/// those three independently; margin drives them, and its correction actually
/// fires (a widened axis), so the trajectory differs throughout.
#[test]
fn margin_changes_the_seeded_trajectory_on_a_mixed_space() {
    let space = mixed();
    let objective = |a: &Assignment| {
        let x = f(a, "x0") - 0.3;
        let n = as_f64(usize::try_from((i(a, "n") - 7).abs()).unwrap());
        let k = as_f64(usize::try_from((i(a, "k") - 35).abs()).unwrap());
        let p = f(a, "p") - 0.625;
        100.0 * x * x + 1e-3 * (n + 0.1 * k) + 1e-3 * p * p + (f(a, "lr").ln() + 6.0).powi(2) * 1e-4
    };
    let margin = configured(false, false, true);
    let plain = legacy();
    run(&plain, &space, 11, 1, objective);
    let default_driven = plain.driven().unwrap();
    let (changed, _, _) = assert_changes_trajectory("margin", &margin, &space, 11, 400, objective);
    assert_in_support(&space, &changed, "margin");
    assert_eq!(
        margin.driven().unwrap(),
        ["x0", "lr", "n", "k", "width", "p"]
    );
    assert_ne!(
        margin.driven().unwrap(),
        default_driven,
        "margin must drive the discrete axes the default leaves to independent draws"
    );
    let state = margin.state.lock().unwrap();
    assert!(
        state
            .margin_scale
            .iter()
            .zip(&state.discrete)
            .any(|(scale, axis)| axis.is_some() && *scale > 1.0),
        "the margin correction must have widened a discrete axis: {:?}",
        state.margin_scale
    );
}

/// Warm start moves the very first proposals to the sources' best region:
/// with sources centred at `0.8`, the first generation sits several times
/// closer to that centre than the default's (centred at `0`), and the whole
/// trajectory differs.
#[test]
fn warm_start_changes_the_seeded_trajectory() {
    const CENTRE: f64 = 0.8;
    let space = floats(2);
    let warm = legacy().with_warm_start(sources(30, CENTRE)).unwrap();
    let (changed, default, lambda) =
        assert_changes_trajectory("warm start", &warm, &space, 5, 120, |a| sphere(a, 2));
    assert_eq!(
        first_divergence(&changed, &default),
        Some(0),
        "warm start must change the very first proposal"
    );
    let distance = |trace: &[(Assignment, f64)]| {
        trace[..lambda]
            .iter()
            .map(|(a, _)| (f(a, "x0") - CENTRE).hypot(f(a, "x1") - CENTRE))
            .sum::<f64>()
            / as_f64(lambda)
    };
    let (warm_distance, default_distance) = (distance(&changed), distance(&default));
    assert!(
        warm_distance * 3.0 < default_distance,
        "first generation's mean distance to the source centre: warm {warm_distance}, default {default_distance}"
    );
}

// ---- convergence within a fixed budget ------------------------------------

/// Each mode converges on its reference problem within a fixed budget: the
/// sphere and a rotated ellipsoid (condition `10³`) for active weights and
/// warm start; a separable ellipsoid (and the sphere) for sep-CMA-ES; and, for
/// margin, a sphere with an integer coordinate — plus a rotated ellipsoid on a
/// continuous space, where margin has no discrete axis and must sample exactly
/// what the default does.
///
/// The tolerances are a stated property of a measured distribution, not of
/// this one seed. Over seeds `0..128` (release build, same fixtures and
/// budgets) the **worst** best-value was `2.0e-7` for active / sphere,
/// `2.1e-7` for warm / sphere, `3.0e-7` for margin / integer sphere (which
/// found `n = 3` on 128/128 seeds), `7.1e-18` for active / rotated ellipsoid,
/// `6.9e-15` for warm / rotated ellipsoid and `3.1e-13` for sep / separable
/// ellipsoid; the gates below sit at least 3× above every one of those.
#[test]
fn every_mode_converges_within_a_fixed_budget() {
    const D: usize = 4;
    const SEED: u64 = 17;
    let space = floats(D);
    let warm = || legacy().with_warm_start(four_d_sources()).unwrap();

    // (name, sampler, problem, budget, tolerance); problem 0 = sphere,
    // 1 = rotated ellipsoid, 2 = separable ellipsoid.
    let cases: Vec<(&str, Cmaes, u8, u64, f64)> = vec![
        (
            "active / sphere",
            configured(true, false, false),
            0,
            500,
            1e-6,
        ),
        (
            "active / rotated ellipsoid",
            configured(true, false, false),
            1,
            1500,
            1e-10,
        ),
        ("warm / sphere", warm(), 0, 500, 1e-6),
        ("warm / rotated ellipsoid", warm(), 1, 1500, 1e-10),
        (
            "separable / sphere",
            configured(false, true, false),
            0,
            500,
            1e-6,
        ),
        (
            "separable / separable ellipsoid",
            configured(false, true, false),
            2,
            1000,
            1e-10,
        ),
    ];
    for (name, cmaes, problem, budget, tolerance) in cases {
        let trace = run(&cmaes, &space, SEED, budget, |a| match problem {
            0 => sphere(a, D),
            1 => ellipsoid(a, D, true),
            _ => ellipsoid(a, D, false),
        });
        let got = best(&trace);
        assert!(
            got < tolerance,
            "{name}: best {got:e} after {budget} trials"
        );
        assert_eq!(cmaes.covariance_resets().unwrap(), 0, "{name}");
    }

    // Margin on a continuous space is the default search, bit for bit.
    let margin = configured(false, false, true);
    let with_margin = run(&margin, &space, SEED, 1500, |a| ellipsoid(a, D, true));
    let plain = run(&legacy(), &space, SEED, 1500, |a| ellipsoid(a, D, true));
    assert_eq!(with_margin, plain, "margin without a discrete axis");
    assert!(best(&with_margin) < 1e-10, "margin / rotated ellipsoid");

    // Margin on a sphere with an integer coordinate.
    let mixed_space = SpaceSchema::try_new(
        (0..3)
            .map(|k| {
                ParamSpec::try_new(
                    format!("x{k}"),
                    Distribution::try_new_with_float(-1.0, 1.0).unwrap(),
                )
                .unwrap()
            })
            .chain([
                ParamSpec::try_new("n", Distribution::try_new_with_int(-10, 10).unwrap()).unwrap(),
            ]),
    )
    .unwrap();
    let margin = configured(false, false, true);
    let trace = run(&margin, &mixed_space, SEED, 600, |a| {
        let dn = as_f64(usize::try_from((i(a, "n") - 3).abs()).unwrap());
        sphere(a, 3) + dn * dn
    });
    let (best_assignment, got) = trace.iter().min_by(|a, b| a.1.total_cmp(&b.1)).unwrap();
    assert_eq!(i(best_assignment, "n"), 3, "margin / integer sphere");
    assert!(*got < 1e-6, "margin / integer sphere: best {got:e}");
}

/// Forty sources over the 4-D float space, from a related task whose optimum
/// sits at `0.25` instead of `0.3`.
fn four_d_sources() -> Vec<FrozenTrial> {
    (0..40_u64)
        .map(|n| {
            let t = f64::from(u32::try_from(n).unwrap());
            let mut params = Assignment::new();
            let mut value = 0.0;
            for k in 0..4 {
                let x = ((t * 0.618_033_988_75 + as_f64(k) * 0.37).fract() * 2.0) - 1.0;
                value += (x - 0.25) * (x - 0.25);
                params.insert(format!("x{k}"), ParamValue::F64(x));
            }
            let mut trial = finished(n, params, value);
            for k in 0..4 {
                trial.distributions.insert(
                    format!("x{k}"),
                    Distribution::try_new_with_float(-1.0, 1.0).unwrap(),
                );
            }
            trial
        })
        .collect()
}
