//! Stops a study, reopens it from a file, and proves the resume was exact.
//!
//! A study lives in storage, not in a handle. Point one at a journal file and it
//! survives the process that created it: a later handle re-reads the file,
//! continues the trial numbering, restores whatever state the sampler and
//! scheduler persisted, and carries on. That is what makes a long study
//! survivable — a lost machine costs the trials in flight, not the study.
//!
//! Run it with:
//!
//! ```text
//! cargo run -p atune --example resume
//! ```
//!
//! # What it checks, and why that is the interesting part
//!
//! "Resume works" is easy to demonstrate and easy to get subtly wrong: a resumed
//! study that quietly restarts its seed, or renumbers its trials, still *looks*
//! like it worked. So this example runs the same study **twice** —
//! [`SEGMENT`] + [`SEGMENT`] trials across two handles on a journal file, and
//! [`TRIALS`] trials in one uninterrupted in-memory handle — and requires the two
//! to agree on the best trial's number, its value **and every parameter, bit for
//! bit**. If the interruption changed anything at all, this example exits
//! non-zero, and `cargo dev run-examples` reddens with it.
//!
//! # The parity block
//!
//! `examples/python/resume.py` is this same program in Python — `atune.load_study`
//! is that arm's second handle — and both versions end by printing the same
//! `atune-parity/1` block. `cargo dev check-parity` runs both and compares the two
//! blocks field by field, floats **bit for bit**, so "a study resumed from Python
//! and a study resumed from Rust reach the same answer" is a test rather than a
//! claim.
//!
//! The objective is a plain quadratic — no transcendental, so nothing here depends
//! on the platform's libm — and the block's `best.*` fields are the *resumed*
//! study's, which puts the whole reopen path upstream of every compared field.
//!
//! # The journal file
//!
//! It goes in the platform temporary directory, not the working directory: an
//! example that writes a study file next to itself leaves the repository dirty
//! and, worse, resumes *that* file on its next run. The path is removed before
//! the run as well as after it, so a crashed run cannot poison the next one.

use std::path::{Path, PathBuf};

use atune::id::{StudyId, TrialNumber};
use atune::{
    Budget, Error, FrozenTrial, Outcome, ParamValue, Result, Scale, Study, StudyConfig, TrialCtx,
};
use std::{env, fs, process};

/// The study's name.
const STUDY: &str = "resume";

/// How many trials the study runs in total.
const TRIALS: u64 = 40;

/// How many of them the first handle runs before the study is put down.
const SEGMENT: u64 = 20;

/// The seed that makes both runs reproducible.
const SEED: u64 = 42;

/// The sampler this study runs under, for the parity block.
///
/// Written out rather than queried: building the study *without* `.sampler(…)` is
/// what selects the default `Random`, and the `Sampler` trait exposes no name for
/// a printer to ask for.
const SAMPLER: &str = "Random";

/// The study id every single-study journal file uses — the same convention
/// `atune run` follows for a `.atj` file it owns.
const ONLY_STUDY: StudyId = StudyId::new(0);

// --8<-- [start:objective]
/// A 2-D quadratic bowl, minimised at the origin.
///
/// Deliberately dull: this example is about storage, so the objective is the
/// least interesting thing in it. It is also *pure*, which is what lets the
/// resumed run be compared against an uninterrupted one.
fn bowl(x: f64, y: f64) -> f64 {
    x * x + y * y
}

/// Suggests both parameters and evaluates them.
fn evaluate(ctx: &mut TrialCtx<'_>) -> Result<Outcome> {
    let x = ctx.suggest_f64("x", -5.0..=5.0, Scale::Linear)?;
    let y = ctx.suggest_f64("y", -5.0..=5.0, Scale::Linear)?;
    Ok(bowl(x, y).into())
}
// --8<-- [end:objective]

// --8<-- [start:resume]
/// Runs the study in two halves, with the handle dropped in between.
///
/// The second handle knows only the file and the study id. Everything else — the
/// seed, the direction, the declared space, the seed protocol, the trial
/// numbering, and any state the sampler or scheduler persisted — comes back out
/// of storage, which is why a resumed study cannot silently disagree with the one
/// it continues.
fn run_in_two_halves(path: &Path) -> Result<FrozenTrial> {
    let spec = path.to_string_lossy().into_owned();

    // First handle: create the study in the journal file and spend half the
    // budget. Dropping it at the end of this scope is the "interruption" — a
    // crashed worker, a pre-empted spot instance, a laptop closing.
    {
        let study = Study::builder()
            .storage(atune::open_storage(&spec)?)
            .budget(Budget::new_with_trials(SEGMENT))
            .create(StudyConfig::new(STUDY).with_seed(SEED))?;
        study.optimize(evaluate)?;
        expect_count(&study, SEGMENT, "the first handle")?;
    }

    // Second handle: a fresh `open_storage` on the same path, then `load` rather
    // than `create`. The budget counts the trials already in the study, so
    // `trials(TRIALS)` means "run up to TRIALS", not "run TRIALS more".
    let study = Study::builder()
        .storage(atune::open_storage(&spec)?)
        .budget(Budget::new_with_trials(TRIALS))
        .load(ONLY_STUDY)?;
    study.optimize(evaluate)?;
    expect_count(&study, TRIALS, "the resumed handle")?;

    // The numbering continued rather than restarting: trial `SEGMENT` is the
    // first one the second handle ran, and it exists exactly once.
    let view = study.view()?;
    let first_after = TrialNumber::new(SEGMENT);
    if view.get(first_after).is_none() {
        return Err(Error::Conflict(format!(
            "the resumed study has no trial #{SEGMENT}: the numbering restarted"
        )));
    }

    study
        .best_trial()?
        .ok_or_else(|| Error::NotFound("the resumed study has no best trial".to_owned()))
}
// --8<-- [end:resume]

/// Runs the same study once, in memory, as the control.
fn run_uninterrupted() -> Result<FrozenTrial> {
    let study = Study::builder()
        .budget(Budget::new_with_trials(TRIALS))
        .create(StudyConfig::new(STUDY).with_seed(SEED))?;
    study.optimize(evaluate)?;
    study
        .best_trial()?
        .ok_or_else(|| Error::NotFound("the control study has no best trial".to_owned()))
}

/// Fails unless the study holds exactly `expected` trials.
fn expect_count(study: &Study, expected: u64, whose: &str) -> Result<()> {
    let count = u64::try_from(study.trial_count()?).unwrap_or(u64::MAX);
    if count == expected {
        return Ok(());
    }
    Err(Error::Conflict(format!(
        "{whose} left {count} trials in the study, not {expected}"
    )))
}

// --8<-- [start:check]
/// Fails unless two trials are the same answer, to the bit.
///
/// Values and parameters are compared as `f64::to_bits`, not with `==`: two
/// numbers that print identically can still differ in the last place, and "the
/// resumed run agrees to six decimals" is not the claim being made.
fn require_identical(resumed: &FrozenTrial, control: &FrozenTrial) -> Result<()> {
    if resumed.number != control.number {
        return Err(Error::Conflict(format!(
            "the resumed study's best is #{}, the uninterrupted study's is #{}",
            resumed.number.get(),
            control.number.get()
        )));
    }
    let (left, right) = (value_of(resumed)?, value_of(control)?);
    if left.to_bits() != right.to_bits() {
        return Err(Error::Conflict(format!(
            "best values differ: resumed {left:?} (bits {:#018x}) vs uninterrupted {right:?} \
             (bits {:#018x})",
            left.to_bits(),
            right.to_bits()
        )));
    }
    for (name, value) in &resumed.params {
        let other = control.params.get(name).ok_or_else(|| {
            Error::Conflict(format!("the uninterrupted study's best has no `{name}`"))
        })?;
        if !same_bits(*value, *other) {
            return Err(Error::Conflict(format!(
                "parameter `{name}` differs: resumed {value} vs uninterrupted {other}"
            )));
        }
    }
    Ok(())
}

/// `true` when two parameter values are identical — floats by their bits.
fn same_bits(left: ParamValue, right: ParamValue) -> bool {
    match (left, right) {
        (ParamValue::F64(left), ParamValue::F64(right)) => left.to_bits() == right.to_bits(),
        (left, right) => left == right,
    }
}
// --8<-- [end:check]

/// A trial's single objective value, or an error naming it.
fn value_of(trial: &FrozenTrial) -> Result<f64> {
    trial.single_objective_value().ok_or_else(|| {
        Error::NotFound(format!(
            "trial #{} has no objective value",
            trial.number.get()
        ))
    })
}

/// Where the journal file lives: the temporary directory, keyed by process id so
/// two concurrent runs cannot share one.
fn journal_path() -> PathBuf {
    env::temp_dir().join(format!("atune-example-resume-{}.atj", process::id()))
}

/// Deletes a journal after its last handle closed: the head, then its `.d/`
/// extent directory and its optional `.snapshot` cache. `ok()` because a part
/// that is not there is the normal case.
fn remove_journal(path: &Path) {
    fs::remove_file(path).ok();
    fs::remove_file(sibling(path, ".snapshot")).ok();
    fs::remove_dir_all(sibling(path, ".d")).ok();
}

/// `path` with `suffix` appended to its file name, as the journal names its parts.
fn sibling(path: &Path, suffix: &str) -> PathBuf {
    let mut name = path.as_os_str().to_owned();
    name.push(suffix);
    PathBuf::from(name)
}

/// Prints the `atune-parity/1` block: the last thing this program writes, and the
/// only part `cargo dev check-parity` reads.
///
/// One `key: value` per line, one space after the colon, the fixed keys first and
/// the `best.param.*` lines last — **sorted here, by name**, rather than left to
/// the iteration order of whatever map holds the parameters.
///
/// `best` is the **resumed** study's best trial, which is the point: every field
/// below is downstream of the file being closed and reopened. Floats print with
/// `{:?}`, which is shortest-round-trip, so the text parses back to the same bits
/// on the other side.
fn print_parity_block(best: &FrozenTrial, value: f64) {
    println!("atune-parity/1");
    println!("study: {STUDY}");
    println!("seed: {SEED}");
    println!("trials: {TRIALS}");
    println!("sampler: {SAMPLER}");
    println!("best.number: {}", best.number.get());
    println!("best.value: {value:?}");

    let mut params: Vec<(&String, &ParamValue)> = best.params.iter().collect();
    params.sort_by_key(|(name, _)| *name);
    for (name, param) in params {
        println!("best.param.{name}: {}", parity_value(*param));
    }
}

/// One parameter value, spelled so that Python's `repr` of the same value is
/// byte-identical.
///
/// `{}` on an `f64` prints `1` where Python's `repr` prints `1.0`, and both are
/// shortest-round-trip; `{:?}` is the spelling the two languages share. This
/// example's space is float-only, so the other kinds are here for completeness
/// rather than exercised by the gate.
fn parity_value(value: ParamValue) -> String {
    match value {
        ParamValue::F64(v) => format!("{v:?}"),
        other => other.to_string(),
    }
}

fn main() -> Result<()> {
    let path = journal_path();
    // Before, not only after: a crashed earlier run must not be resumed by this
    // one.
    remove_journal(&path);

    let resumed = run_in_two_halves(&path);
    let bytes = fs::metadata(&path).map_or(0, |meta| meta.len());
    remove_journal(&path);
    let resumed = resumed?;

    let control = run_uninterrupted()?;
    require_identical(&resumed, &control)?;

    println!(
        "{TRIALS} trials, seed {SEED}: {SEGMENT} in the first handle, {} after reopening the file",
        TRIALS - SEGMENT
    );
    println!("journal     : {} ({bytes} bytes, removed)", path.display());
    println!(
        "best trial  : #{}, f = {:.6}",
        resumed.number.get(),
        value_of(&resumed)?
    );
    for (name, param) in &resumed.params {
        println!("  {name} = {param}");
    }
    println!("uninterrupted control: identical trial, value and parameters, bit for bit");

    // Last, always: the comparator starts at the header line and ignores
    // everything a reader-friendly example prints above it.
    print_parity_block(&resumed, value_of(&resumed)?);
    Ok(())
}
