//! The sampler state-seam acceptance test, driven by a real stateful sampler.
//!
//! CMA-ES is the sharpest test the seam can be given: its covariance matrix and
//! its two evolution paths are accumulated history that **cannot** be recomputed
//! from the trial record, so a study torn down and resumed only continues
//! correctly if `Sampler::state`/`restore_state` and the storage round-trip are
//! exact to the last bit. If the seam were subtly wrong, nothing would crash —
//! the resumed study would simply search a different landscape, quietly.
//!
//! Each test here therefore
//!
//! 1. runs a **never-closed** reference study of `2N` trials and records every
//!    sampled configuration;
//! 2. runs `N` trials, drops the handle, and resumes through storage with a
//!    **fresh** `Cmaes` instance — so the state can only travel as data;
//! 3. asserts the two halves of the reference differ (a lost restore has to be
//!    detectable) and that the resumed run reproduces the reference exactly;
//! 4. asserts the resumed sampler's mean, step size and covariance are
//!    bit-identical to a never-closed one's.
//!
//! It runs over `MemStorage` **and** — behind the `system` feature —
//! `JournalStorage`, so the journal float-exactness path (`serde_json`'s
//! `float_roundtrip`, without which a reopened f64 can land 1 ULP off) is
//! exercised through a whole covariance matrix rather than a scalar.
#![cfg(feature = "cmaes")]
#![expect(clippy::unwrap_used, reason = "test helpers may unwrap")]
#![allow(
    clippy::float_cmp,
    reason = "tests compare exact values; exactness is the point"
)]

#[cfg(feature = "system")]
use atune::clock::Clock;
use atune::clock::ManualClock;
use atune::cmaes::Cmaes;
use atune::error::Result;
use atune::objective::{Outcome, TrialCtx};
use atune::sampler::Sampler;
use atune::space::{Assignment, Distribution, ParamSpec, ParamValue, SpaceSchema};
use atune::storage::{MemStorage, Storage};
use atune::study::{Budget, Study, StudyConfig};
#[cfg(feature = "system")]
use std::env;
#[cfg(feature = "system")]
use std::fs;
#[cfg(feature = "system")]
use std::process;
use std::sync::Arc;

mod support;

/// Half a run. Two halves must cover several CMA-ES generations (λ = 6 for this
/// two-parameter space), or the test could pass with a broken restore.
const HALF: usize = 18;

/// The tuned space: two continuous parameters plus one categorical, so the
/// mixed-space split is exercised by the acceptance test too.
fn space() -> SpaceSchema {
    SpaceSchema::try_new([
        ParamSpec::try_new("x", Distribution::try_new_with_float(-5.0, 5.0).unwrap()).unwrap(),
        ParamSpec::try_new(
            "y",
            Distribution::try_new_with_log_float(1e-3, 1e3).unwrap(),
        )
        .unwrap(),
        ParamSpec::try_new(
            "opt",
            Distribution::try_new_with_categorical_labels(["adam", "sgd"]).unwrap(),
        )
        .unwrap(),
    ])
    .unwrap()
}

/// A deterministic objective over the space above.
fn objective(ctx: &mut TrialCtx<'_>) -> Result<Outcome> {
    let x = ctx
        .suggest("x", &Distribution::try_new_with_float(-5.0, 5.0)?)?
        .as_f64()
        .unwrap();
    let y = ctx
        .suggest("y", &Distribution::try_new_with_log_float(1e-3, 1e3)?)?
        .as_f64()
        .unwrap();
    let opt = ctx.suggest(
        "opt",
        &Distribution::try_new_with_categorical_labels(["adam", "sgd"])?,
    )?;
    let bonus = if matches!(opt, ParamValue::Cat(0)) {
        0.0
    } else {
        1.0
    };
    Ok(x.mul_add(x, y.ln().powi(2) + bonus).into())
}

/// Every trial's parameters in trial-number order — the observable trace.
fn trace(study: &Study) -> Vec<Assignment> {
    study
        .view()
        .unwrap()
        .all()
        .map(|trial| trial.params.clone())
        .collect()
}

/// The sampler's distribution as a comparable tuple.
fn distribution(cmaes: &Cmaes) -> (Vec<f64>, f64, Vec<Vec<f64>>, u64) {
    (
        cmaes.mean().unwrap().unwrap(),
        cmaes.sigma().unwrap().unwrap(),
        cmaes.covariance().unwrap().unwrap(),
        cmaes.generation().unwrap(),
    )
}

/// A trial budget as the `u64` the builder wants, without a lossy cast.
fn trials(n: usize) -> u64 {
    u64::try_from(n).unwrap_or(u64::MAX)
}

/// Builds a CMA-ES study over `storage` with the given budget.
fn build(storage: Arc<dyn Storage>, trials: u64, sampler: Arc<Cmaes>) -> Study {
    Study::builder()
        .storage(storage)
        .sampler(sampler as Arc<dyn Sampler>)
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::new_with_trials(trials))
        .create(
            StudyConfig::new("cmaes-seam")
                .with_seed(2026)
                .with_space(space()),
        )
        .unwrap()
}

/// The acceptance test for the default sampler, parameterized over the
/// backend.
fn acceptance(fresh_storage: &dyn Fn() -> Arc<dyn Storage>, label: &str) {
    acceptance_with(fresh_storage, label, Cmaes::new);
}

/// The acceptance test, parameterized over the backend and the sampler's
/// configuration.
fn acceptance_with(fresh_storage: &dyn Fn() -> Arc<dyn Storage>, label: &str, make: fn() -> Cmaes) {
    // 1. The never-closed reference.
    let reference_sampler = Arc::new(make());
    let reference = {
        let study = build(
            fresh_storage(),
            trials(2 * HALF),
            Arc::clone(&reference_sampler),
        );
        study.optimize(objective).unwrap();
        trace(&study)
    };
    assert_eq!(reference.len(), 2 * HALF, "{label}");
    assert!(
        reference_sampler.generation().unwrap() >= 4,
        "{label}: the reference must cross several generations, got {}",
        reference_sampler.generation().unwrap()
    );

    // 2. Half a run, then a resume through storage with a FRESH sampler.
    let storage = fresh_storage();
    let id = {
        let study = build(Arc::clone(&storage), trials(HALF), Arc::new(make()));
        study.optimize(objective).unwrap();
        study.id()
    };
    let resumed_sampler = Arc::new(make());
    let resumed_study = Study::builder()
        .storage(Arc::clone(&storage))
        .sampler(Arc::clone(&resumed_sampler) as Arc<dyn Sampler>)
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::new_with_trials(trials(2 * HALF)))
        .load(id)
        .unwrap();
    resumed_study.optimize(objective).unwrap();
    let resumed = trace(&resumed_study);

    // 3. The test only bites if the sampler's state really changes what it
    //    draws: the second half must differ from the first.
    let first_half: Vec<&Assignment> = reference.iter().take(HALF).collect();
    let second_half: Vec<&Assignment> = reference.iter().skip(HALF).collect();
    assert_ne!(
        first_half, second_half,
        "{label}: a stateless sampler would make this test vacuous"
    );

    // 4. Bit-for-bit equality of the whole trace…
    assert_eq!(
        resumed.len(),
        reference.len(),
        "{label}: the resumed study must finish the budget"
    );
    for (n, (got, want)) in resumed.iter().zip(&reference).enumerate() {
        assert_eq!(got, want, "{label}: trial {n} diverged after the reopen");
    }

    // …and of the search distribution itself: the mean, the step size and every
    // entry of the covariance matrix, which is the state that cannot be
    // recomputed from history.
    assert_eq!(
        distribution(&resumed_sampler),
        distribution(&reference_sampler),
        "{label}: the resumed search distribution must be the reference's"
    );
    assert_eq!(resumed_sampler.covariance_resets().unwrap(), 0, "{label}");
}

#[test]
fn a_reopened_cmaes_study_continues_identically_over_memory() {
    acceptance(&|| Arc::new(MemStorage::new()) as Arc<dyn Storage>, "mem");
}

/// The earlier default (Optuna initialization off), whose state is the
/// version-1 blob, resumes identically too.
#[test]
fn a_reopened_legacy_cmaes_study_continues_identically_over_memory() {
    acceptance_with(
        &|| Arc::new(MemStorage::new()) as Arc<dyn Storage>,
        "mem-legacy",
        || Cmaes::new().with_optuna_init(false),
    );
}

/// A study saved by the earlier default sampler holds a version-1 blob. Its
/// reopen with the default (Optuna-initialized) sampler is a typed sampler
/// error naming `with_optuna_init(false)`, never a silent switch of update
/// equations, and that builder reopens and finishes it.
#[test]
fn a_v1_study_reopens_only_with_optuna_init_off() {
    use atune::error::Error;
    use atune::storage::Scope;

    let storage: Arc<dyn Storage> = Arc::new(MemStorage::new());
    let id = {
        let study = build(
            Arc::clone(&storage),
            trials(HALF),
            Arc::new(Cmaes::new().with_optuna_init(false)),
        );
        study.optimize(objective).unwrap();
        study.id()
    };
    let saved = storage.get_state(&Scope::Sampler(id)).unwrap().unwrap();
    assert_eq!((saved.kind.as_str(), saved.version), ("cmaes", 1));

    let reopen = |sampler: Cmaes| {
        Study::builder()
            .storage(Arc::clone(&storage))
            .sampler(Arc::new(sampler) as Arc<dyn Sampler>)
            .clock(Arc::new(ManualClock::new(0)))
            .budget(Budget::new_with_trials(trials(2 * HALF)))
            .load(id)
    };
    match reopen(Cmaes::new()) {
        Err(Error::Sampler(message)) => assert!(
            message.contains("with_optuna_init(false)"),
            "the refusal must name the restoring builder: {message}"
        ),
        other => panic!("a v1 blob under the default must be a typed error, got {other:?}"),
    }
    let study = reopen(Cmaes::new().with_optuna_init(false)).unwrap();
    study.optimize(objective).unwrap();
    assert_eq!(trace(&study).len(), 2 * HALF);
}

/// A **hostile** sampler blob is a typed error on the real reopen path, not a
/// process abort.
///
/// `CmaesState::validate` used to return `Ok(())` the instant a blob said
/// `initialised: false` — before the dimension, the population or a single
/// vector length had been looked at. `restore_state` then ran
/// `linalg::inv_sqrt`, which allocates `dim·dim` floats and loops `O(dim³)`
/// times, straight off that unchecked number: a blob carrying
/// `dim = 3_000_000_000` aborted the process with `capacity overflow` (an
/// allocation sized by an attacker-supplied bound is a panic).
///
/// It is driven through `Study::load` rather than `Cmaes::restore_state`
/// directly, because the whole point is that a *stored* blob reaches the
/// sampler without any other check in between: `load` → `restore_seam_state` →
/// `Sampler::restore_state`.
#[test]
fn a_hostile_sampler_blob_is_a_typed_error_on_reopen() {
    use atune::error::Error;
    use atune::storage::{Scope, StateBlob};

    /// The blob a study writes before its first sample: blank, and honest
    /// about it. `overrides` mutate it into the hostile shapes.
    fn blank() -> serde_json::Value {
        serde_json::json!({
            "initialised": false,
            "dim": 0,
            "driven": [],
            "lambda": 0,
            "mu": 0,
            "generation": 0,
            "mean": [],
            "sigma": 0.0,
            "cov": [],
            "basis": [],
            "scales": [],
            "p_sigma": [],
            "p_c": [],
            "eigen_generation": 0,
            "population": [],
            "pending": {},
            "resets": 0,
        })
    }

    let reopen = |data: serde_json::Value| {
        // Each case supplies independently persisted input before the first
        // writable load activates finalization fencing. Reusing the previous
        // case's backend would test rejection of an unowned canonical write,
        // not the hostile blob's restore validation.
        let storage: Arc<dyn Storage> = Arc::new(MemStorage::new());
        // Version-1 blobs belong to the legacy initialization.
        let legacy = || Cmaes::new().with_optuna_init(false);
        let id = build(Arc::clone(&storage), 1, Arc::new(legacy())).id();
        storage
            .put_state(Scope::Sampler(id), StateBlob::new("cmaes", 1, data))
            .unwrap();
        Study::builder()
            .storage(Arc::clone(&storage))
            .sampler(Arc::new(legacy()) as Arc<dyn Sampler>)
            .clock(Arc::new(ManualClock::new(0)))
            .budget(Budget::new_with_trials(1))
            .load(id)
    };

    // 1. The abort: an uninitialised blob carrying a dimension of billions.
    let mut hostile = blank();
    hostile["dim"] = serde_json::json!(3_000_000_000_u64);
    match reopen(hostile) {
        Err(Error::Sampler(message)) => assert!(
            message.contains("dimension"),
            "the error must name the failed check, got: {message}"
        ),
        other => panic!("a hostile dimension must be a typed sampler error, got {other:?}"),
    }

    // 2. …and an uninitialised blob that carries a distribution it claims not
    //    to have: the flag decides whether the rest is checked, so it may not
    //    disagree with the payload.
    let mut inconsistent = blank();
    inconsistent["driven"] = serde_json::json!(["x", "y"]);
    inconsistent["cov"] = serde_json::json!([1.0, 0.0, 0.0, 1.0]);
    match reopen(inconsistent) {
        Err(Error::Sampler(message)) => assert!(message.contains("blank"), "{message}"),
        other => panic!("an inconsistent blob must be a typed sampler error, got {other:?}"),
    }

    // 3. The honest blank blob still restores — the guard rejects lies, not the
    //    legitimate before-first-sample state.
    let study = reopen(blank()).unwrap();
    study.optimize(objective).unwrap();
    assert_eq!(study.view().unwrap().len(), 1);
}

/// The same acceptance test through the journal — the on-disk path, where a
/// covariance matrix is written as JSON, read back by a second handle and has to
/// return bit-identical (the journal `float_roundtrip` fix).
#[cfg(feature = "system")]
#[test]
fn a_reopened_cmaes_study_continues_identically_over_a_journal() {
    use atune::storage::{Durability, JournalOptions, JournalStorage};
    use std::sync::atomic::{AtomicU64, Ordering};

    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let dir = support::TempDir::new("cmaes-seam");
    let root = dir.path().to_path_buf();

    acceptance(
        &move || {
            let n = COUNTER.fetch_add(1, Ordering::Relaxed);
            let file = root.join(format!("study-{n}.atj"));
            let options = JournalOptions::new()
                .clock(Arc::new(ManualClock::new(0)) as Arc<dyn Clock>)
                .durability(Durability::Record)
                .snapshot_every(None);
            Arc::new(JournalStorage::try_new_with_options(&file, options).unwrap())
                as Arc<dyn Storage>
        },
        "journal",
    );
}

/// The covariance really does survive the round trip *as numbers*: a study
/// resumed from a journal carries the identical matrix, entry by entry, not a
/// matrix that merely looks similar.
#[cfg(feature = "system")]
#[test]
fn the_covariance_survives_a_journal_round_trip_bit_for_bit() {
    use atune::storage::{Durability, JournalOptions, JournalStorage};

    let path = env::temp_dir().join(format!("atune-cmaes-cov-{}-{}.atj", process::id(), line!()));
    let _ = fs::remove_file(&path);

    let options = || {
        JournalOptions::new()
            .clock(Arc::new(ManualClock::new(0)) as Arc<dyn Clock>)
            .durability(Durability::Record)
            .snapshot_every(None)
    };

    let first = Arc::new(Cmaes::new());
    let id = {
        let storage: Arc<dyn Storage> =
            Arc::new(JournalStorage::try_new_with_options(&path, options()).unwrap());
        let study = build(storage, 24, Arc::clone(&first));
        study.optimize(objective).unwrap();
        study.id()
    };
    assert!(first.generation().unwrap() > 0);

    // A second process-like handle: new storage handle, new sampler instance.
    let second = Arc::new(Cmaes::new());
    let storage: Arc<dyn Storage> =
        Arc::new(JournalStorage::try_new_with_options(&path, options()).unwrap());
    let _resumed = Study::builder()
        .storage(storage)
        .sampler(Arc::clone(&second) as Arc<dyn Sampler>)
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::new_with_trials(24))
        .load(id)
        .unwrap();

    let (mean_a, sigma_a, cov_a, gen_a) = distribution(&first);
    let (mean_b, sigma_b, cov_b, gen_b) = distribution(&second);
    assert_eq!(gen_a, gen_b);
    assert_eq!(
        sigma_a.to_bits(),
        sigma_b.to_bits(),
        "sigma is not bit-equal"
    );
    for (a, b) in mean_a.iter().zip(&mean_b) {
        assert_eq!(a.to_bits(), b.to_bits(), "mean is not bit-equal");
    }
    for (row_a, row_b) in cov_a.iter().zip(&cov_b) {
        for (a, b) in row_a.iter().zip(row_b) {
            assert_eq!(a.to_bits(), b.to_bits(), "covariance is not bit-equal");
        }
    }
    // The covariance must be a real, adapted matrix — not the identity it
    // started from, or this would prove nothing.
    assert_ne!(cov_a[0][1], 0.0, "the covariance never left the identity");

    let _ = fs::remove_file(&path);
}
