//! Replays **real captured kurobako traffic** through the real `atune-solver`.
//!
//! `solver_cli.rs` proves the binary speaks a protocol we wrote down. This file
//! proves it speaks the one kurobako 0.2.10 actually spoke: the fixtures in
//! `tests/fixtures/kurobako-0.2.10/` are the exact bytes kurobako sent during a
//! live benchmark run on 2026-07-25 (Linux, `kurobako_problems=0.1.14`,
//! `--seed 3`, from which kurobako derived `random_seed` 15502951449190938183 for
//! each study). They exist because a description of *another repository's*
//! behaviour decays silently, and CI has no kurobako binary to contradict it, so
//! the wire format is pinned as data instead of prose.
//!
//! | Fixture | Problem | Protocol case |
//! |---|---|---|
//! | `uniform.jsonl` | sigopt Ackley(dim=2) | `CONTINUOUS` + `UNIFORM` |
//! | `ln.jsonl` | the same problem and seed through kurobako's `ln` wrapper | `CONTINUOUS` + `LOG_UNIFORM` |
//! | `discrete.jsonl` | sigopt integer Sphere(dim=3) | `DISCRETE`, half-open `[low, high)` |
//!
//! To recapture, build `atune-solver` and follow the live-run recipe in the
//! `kurobako` module docs (`src/kurobako.rs`), which also list the protocol cases
//! that need temporary external problems and so have no fixture.
//!
//! The three claims the live run established, and where each is asserted here:
//!
//! | Live observation | Test |
//! |---|---|
//! | every message is answered, one reply per call | [`every_captured_session_is_answered_message_for_message`] |
//! | `LOG_UNIFORM [eᵃ, eᵇ]` suggestions are `exp` of the `UNIFORM [a, b]` ones | [`the_log_uniform_domain_is_the_exp_of_the_uniform_one`] |
//! | a `DISCRETE [low, high)` domain never yields `high` | [`the_captured_discrete_session_stays_inside_the_half_open_range`] |
//!
//! The solver's *replies* are deliberately not pinned as goldens: they are the
//! sampler's output, and the sampler has its own baseline
//! (`tests/goldens/tpe_baseline.json`).
//!
//! # Replay is not enough: the closed-loop driver
//!
//! A replayed capture cannot express **feedback** — every `TELL_CALL` in a
//! fixture carries a value fixed before the run, so the objective the solver is
//! told is independent of the point it suggested. That is invisible for a
//! stateless sampler and fatal for a stateful one: it is exactly the regime in
//! which a CMA-ES whose learning callback is never invoked looks identical to a
//! CMA-ES that works. [`drive`] therefore closes the loop the way kurobako does
//! — ask, evaluate *the point that came back*, tell, repeat — and is what
//! [`a_stateful_sampler_actually_learns_from_what_it_is_told`] and
//! [`an_exhausted_search_space_keeps_answering_instead_of_failing_the_run`] run
//! on.

#![expect(
    clippy::expect_used,
    clippy::panic,
    clippy::float_cmp,
    reason = "an integration test may panic and check exact encoded values"
)]

use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::process::{Command, Stdio};

/// The captured-fixture directory, resolved from the crate root so the test is
/// independent of the working directory `cargo test` happens to use.
fn fixture_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/kurobako-0.2.10")
}

/// Loads one captured session: the lines kurobako sent, in order.
fn fixture(name: &str) -> Vec<String> {
    let path = fixture_dir().join(format!("{name}.jsonl"));
    let text = fs::read_to_string(&path)
        .unwrap_or_else(|err| panic!("cannot read {}: {err}", path.display()));
    text.lines().map(str::to_owned).collect()
}

/// Feeds `lines` to `atune-solver <args>` and returns its stdout lines.
///
/// The same pipe discipline kurobako uses: one JSON message per line in, one per
/// line out, stdin closed to end the session.
fn run_solver(args: &[&str], lines: &[String]) -> Vec<String> {
    let exe = env!("CARGO_BIN_EXE_atune-solver");
    let mut child = Command::new(exe)
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("spawn atune-solver");
    {
        let mut pipe = child.stdin.take().expect("stdin");
        for line in lines {
            writeln!(pipe, "{line}").expect("write line");
        }
        // Dropping the pipe closes it, so the solver's read loop reaches EOF.
    }
    let output = child.wait_with_output().expect("wait");
    assert!(
        output.status.success(),
        "solver exited with {:?}",
        output.status
    );
    String::from_utf8(output.stdout)
        .expect("utf8")
        .lines()
        .map(str::to_owned)
        .collect()
}

/// The `"type"` tag of every line, in order.
fn types(lines: &[String]) -> Vec<String> {
    lines
        .iter()
        .map(|line| {
            let value: serde_json::Value = serde_json::from_str(line).expect("a JSON line");
            value["type"].as_str().expect("a type tag").to_owned()
        })
        .collect()
}

/// The suggested parameter vectors, one per `ASK_REPLY`, in order.
fn suggestions(lines: &[String]) -> Vec<Vec<f64>> {
    lines
        .iter()
        .filter_map(|line| {
            let value: serde_json::Value = serde_json::from_str(line).expect("a JSON line");
            (value["type"] == "ASK_REPLY").then(|| {
                value["trial"]["params"]
                    .as_array()
                    .expect("params array")
                    .iter()
                    .map(|param| param.as_f64().expect("a finite param"))
                    .collect()
            })
        })
        .collect()
}

/// A `CREATE_SOLVER_CAST` whose `params_domain` is exactly `params` (a JSON
/// array body), with the seed kurobako really transmitted (see `uniform.jsonl`).
fn create_cast_domain(params: &str) -> String {
    format!(
        r#"{{"type":"CREATE_SOLVER_CAST","solver_id":0,"random_seed":{CAPTURED_SEED},"problem":{{"name":"synthetic","params_domain":{params},"values_domain":[{{"name":"Objective Value","range":{{"type":"CONTINUOUS"}},"distribution":"UNIFORM"}}],"steps":1}}}}"#
    )
}

/// A `CREATE_SOLVER_CAST` for a single-variable domain.
fn create_cast(range_and_distribution: &str) -> String {
    create_cast_domain(&format!(r#"[{{"name":"p0",{range_and_distribution}}}]"#))
}

/// The `random_seed` kurobako 0.2.10 transmitted in every captured session
/// (study `--seed 3`). Reused by the synthetic sessions so nothing in this file
/// invents a seed — every seed derives from the study seed, never ambient entropy
/// (`docs/concepts/determinism.md`), and using the real one keeps the
/// synthetic cases on the same footing as the captured ones.
const CAPTURED_SEED: u64 = 15_502_951_449_190_938_183;

/// A synthetic session over one variable: the create cast, then `count`
/// ask/tell rounds with the id counter kurobako would have used.
///
/// The reported objective is a fixed, param-independent sequence. A history the
/// samplers can *model* is what matters here — a model-based sampler that never
/// sees a completed trial stays in its space-filling warmup forever, and then
/// every sampler's session looks alike — while making the values depend on the
/// suggested points would mean predicting the sampler inside its own test.
fn ask_tell_session(range_and_distribution: &str, count: u32) -> Vec<String> {
    let mut session = vec![create_cast(range_and_distribution)];
    for id in 0..count {
        session.push(format!(
            r#"{{"type":"ASK_CALL","solver_id":0,"next_trial_id":{id}}}"#
        ));
        let value = f64::from((id * 7) % 11);
        session.push(format!(
            r#"{{"type":"TELL_CALL","solver_id":0,"trial":{{"id":{id},"values":[{value}],"current_step":1}}}}"#
        ));
    }
    session
}

// ------------------------------------------------------- the closed-loop path

/// What one closed-loop session produced.
struct LiveSession {
    /// Every suggested point, in ask order.
    points: Vec<Vec<f64>>,
    /// The objective reported for each point, in the same order.
    values: Vec<f64>,
    /// Everything the solver wrote to stderr during the session.
    complaints: String,
}

impl LiveSession {
    /// The best (smallest) objective the session reached.
    fn best(&self) -> f64 {
        self.values.iter().copied().fold(f64::INFINITY, f64::min)
    }
}

/// Reads one JSON message from the solver, failing loudly on a short stream.
fn next_message(output: &mut impl BufRead) -> serde_json::Value {
    let mut line = String::new();
    let read = output.read_line(&mut line).expect("read a reply");
    assert!(read > 0, "the solver closed its output before replying");
    serde_json::from_str(&line).unwrap_or_else(|err| panic!("not a JSON line: {line}: {err}"))
}

/// Drives a live session: ask, evaluate the point that came back, tell, repeat.
///
/// This is kurobako's own sequential protocol — it blocks on each reply and the
/// objective it reports is a function of the suggested point — which is the
/// property a replayed fixture cannot have (see the module docs). `params` is a
/// kurobako `params_domain` array body; `objective` is evaluated on the decoded
/// parameter vector.
fn drive(
    args: &[&str],
    params: &str,
    rounds: u64,
    objective: &dyn Fn(&[f64]) -> f64,
) -> LiveSession {
    let exe = env!("CARGO_BIN_EXE_atune-solver");
    let mut child = Command::new(exe)
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn atune-solver");
    let mut input = child.stdin.take().expect("stdin");
    let mut output = BufReader::new(child.stdout.take().expect("stdout"));

    let spec = next_message(&mut output);
    assert_eq!(spec["type"], "SOLVER_SPEC_CAST", "the spec comes first");
    writeln!(input, "{}", create_cast_domain(params)).expect("write the create cast");

    let mut points = Vec::with_capacity(usize::try_from(rounds).expect("a sane round count"));
    let mut values = Vec::with_capacity(points.capacity());
    for id in 0..rounds {
        writeln!(
            input,
            r#"{{"type":"ASK_CALL","solver_id":0,"next_trial_id":{id}}}"#
        )
        .expect("write an ask");
        let reply = next_message(&mut output);
        assert_eq!(
            reply["type"], "ASK_REPLY",
            "ask {id} was not answered: {reply}"
        );
        let point: Vec<f64> = reply["trial"]["params"]
            .as_array()
            .expect("a params array")
            .iter()
            .map(|param| param.as_f64().expect("a finite param"))
            .collect();
        let value = objective(&point);
        writeln!(
            input,
            r#"{{"type":"TELL_CALL","solver_id":0,"trial":{{"id":{id},"values":[{value}],"current_step":1}}}}"#
        )
        .expect("write a tell");
        let ack = next_message(&mut output);
        assert_eq!(
            ack["type"], "TELL_REPLY",
            "tell {id} was not answered: {ack}"
        );
        points.push(point);
        values.push(value);
    }

    // Closing stdin ends the solver's read loop; stdout was taken above, so
    // `wait_with_output` only collects stderr.
    drop(input);
    let rest = child.wait_with_output().expect("wait");
    assert!(
        rest.status.success(),
        "solver exited with {:?}",
        rest.status
    );
    LiveSession {
        points,
        values,
        complaints: String::from_utf8(rest.stderr).expect("utf8 stderr"),
    }
}

/// A `dim`-dimensional `CONTINUOUS [-5, 5]` uniform domain, in kurobako's JSON.
fn continuous_box(dim: usize) -> String {
    let variables: Vec<String> = (0..dim)
        .map(|i| {
            format!(
                r#"{{"name":"x{i}","range":{{"type":"CONTINUOUS","low":-5.0,"high":5.0}},"distribution":"UNIFORM"}}"#
            )
        })
        .collect();
    format!("[{}]", variables.join(","))
}

/// The **shifted** sphere `Σ (xᵢ − cᵢ)²`, with the same alternating
/// `+1.234 / −2.345` offsets [`atune_bench::Problem::new_with_shifted_sphere`] uses.
///
/// Shifted, never centered (`docs/project/contributing.md#numerical-validation`): a centered bowl on
/// `[-5, 5]` puts its optimum exactly on a Sobol warmup node, so *every*
/// QMC-warmed sampler hits the optimum before any model fits and a "beats
/// random" claim measures the warmup instead of the sampler.
fn shifted_sphere(point: &[f64]) -> f64 {
    point
        .iter()
        .enumerate()
        .map(|(i, x)| {
            let offset = if i % 2 == 0 { 1.234 } else { -2.345 };
            (x - offset) * (x - offset)
        })
        .sum()
}

/// The learning callback is what makes a stateful sampler a sampler: with it,
/// CMA-ES converges on a smooth bowl; without it, it *is* random search with a
/// covariance matrix nobody updates.
///
/// # The structural claim, first (mechanical, seed-free)
///
/// [`Cmaes`](atune::cmaes::Cmaes)'s `sample_relative` ignores the
/// [`StudyView`](atune_core::study::StudyView) entirely — it draws from its own
/// evolved `N(m, σ²C)` — and
/// [`after_trial`](atune_core::sampler::Sampler::after_trial) is the *only*
/// writer of that state. So "the suggestions depend on the reported values at
/// all" holds **if and only if** the callback runs, on every seed, with no
/// distributional argument. The test states it that way: the same session told a
/// **constant** objective — a control that carries no information about which
/// point was better — must diverge from the honestly-evaluated one. Measured
/// on the earlier default (`--opt-out optuna-init`): it diverges at ask **6**,
/// exactly CMA-ES's first generation boundary at `dim = 2` (population
/// `4 + ⌊3·ln 2⌋ = 6`), which is the earliest ask at which a *correct*
/// implementation could possibly differ. The default (Optuna initialization)
/// spends ask 0 on one independent startup trial, so its boundary, and its
/// divergence, is ask **7**.
///
/// # The quality differential
///
/// Two arms drive the identical closed-loop session (same domain, same
/// transmitted seed, same 120 rounds, the objective evaluated on the point that
/// came back) and differ only in `--sampler`:
///
/// | arm | best of 120 |
/// |---|---|
/// | `--sampler cmaes --opt-out optuna-init` | `0.00014287` |
/// | `--sampler random` | `0.45700695` |
///
/// — a **3199×** margin, asserted at 100× so the claim keeps a wide corridor
/// below the measured value (`docs/project/contributing.md#numerical-validation`).
///
/// # The bite
///
/// **The mutation**: delete the
/// `self.sampler.after_trial(&self.view, finished)` call in `Session::tell`
/// (`src/kurobako.rs`). Verified by actually removing it and re-running:
///
/// - the structural assertion failed first — the honest and constant-feedback
///   arms became **bit-identical for all 120 suggestions**, i.e. nothing the
///   solver was told reached the sampler;
/// - the quality margin collapsed from 3199× to **6×** (`0.07583001` vs the
///   unchanged `0.45700695`), failing the 100× floor. That residue is not
///   learning: an unadapted `N(m, σ²C)` is a fixed Gaussian centred in the box,
///   which beats a uniform draw on a bowl for the same reason any concentrated
///   prior does — which is exactly why the structural claim leads and the
///   margin is asserted with a wide corridor rather than at the boundary.
#[test]
fn a_stateful_sampler_actually_learns_from_what_it_is_told() {
    /// Twenty CMA-ES generations on a 2-D bowl (its default population there is
    /// six), and a budget a real benchmark would use.
    const ROUNDS: u64 = 120;
    /// Measured 3199×; asserted a factor of 32 lower (a threshold sitting on the
    /// population value is a latent failure).
    const MARGIN: f64 = 100.0;

    let space = continuous_box(2);
    let baseline = drive(&["--sampler", "random"], &space, ROUNDS, &shifted_sphere);
    // The earlier default first, whose figures the table records, then the
    // default, one startup trial later.
    for (words, boundary) in [
        (&["--sampler", "cmaes", "--opt-out", "optuna-init"][..], 6),
        (&["--sampler", "cmaes"][..], 7),
    ] {
        let learned = drive(words, &space, ROUNDS, &shifted_sphere);

        // With a constant objective there is nothing to learn, so a sampler
        // that learns must diverge from the honest run — the mechanical claim.
        let blind = drive(words, &space, ROUNDS, &|_| 1.0);
        let first_divergence = learned
            .points
            .iter()
            .zip(&blind.points)
            .position(|(honest, constant)| honest != constant);
        println!(
            "{words:?} diverges from the constant-feedback control at ask {first_divergence:?}"
        );
        assert_eq!(
            first_divergence,
            Some(boundary),
            "{words:?}: the honest and constant-feedback runs must first differ at CMA-ES's \
             first generation boundary (population 6 at dim 2, after any startup trial); \
             identical throughout means the reported objective reached the sampler nowhere, \
             i.e. `after_trial` is not being called"
        );

        // And the quality that follows from it.
        println!(
            "{words:?} best {:.8} vs random best {:.8} ({:.0}x)",
            learned.best(),
            baseline.best(),
            baseline.best() / learned.best()
        );
        assert!(
            learned.best() * MARGIN < baseline.best(),
            "{words:?}: CMA-ES best {} is not {MARGIN}x better than random's {} — is \
             `after_trial` still wired?",
            learned.best(),
            baseline.best()
        );
    }
}

/// A sampler that runs out of search space keeps answering instead of failing
/// the run, and says so once on stderr.
///
/// `--sampler auto` on a nine-point integer domain with a 100-trial budget hits
/// rule 3 of [`atune::auto_sampler`] and gets an exhaustive
/// [`Grid`](atune_core::sampler::Grid), which reports
/// [`SpaceExhausted`](atune_core::Error::SpaceExhausted) on its tenth ask.
/// kurobako has no message for "no points left" — an `ERROR_REPLY` is fatal for
/// the *whole run*, discarding every other solver's and problem's completed
/// studies — so the session substitutes uniform `Random` for the remainder (see
/// the `kurobako` module docs for what that means when reading a result).
///
/// The assertions are that every ask is answered, that the answers stay in the
/// declared domain, and that the substitution is announced exactly once. The
/// mutation this bites on: returning the `SpaceExhausted` error instead of
/// substituting — [`drive`] then panics on the tenth ask with an `ERROR_REPLY`.
#[test]
fn an_exhausted_search_space_keeps_answering_instead_of_failing_the_run() {
    /// `Int(0, 2)` squared: nine grid points, well under the 256-point ceiling
    /// rule 3 enumerates and under the declared budget, so `auto` picks `Grid`.
    const POINTS: u64 = 9;
    /// Comfortably past exhaustion, so the substituted tail is the majority of
    /// the session.
    const ROUNDS: u64 = 25;

    let domain = r#"[{"name":"a","range":{"type":"DISCRETE","low":0,"high":3},"distribution":"UNIFORM"},{"name":"b","range":{"type":"DISCRETE","low":0,"high":3},"distribution":"UNIFORM"}]"#;
    let session = drive(
        &["--sampler", "auto", "--budget", "100"],
        domain,
        ROUNDS,
        &shifted_sphere,
    );

    assert_eq!(
        session.points.len() as u64,
        ROUNDS,
        "every ask must be answered, exhausted or not"
    );
    for (ask, point) in session.points.iter().enumerate() {
        assert_eq!(point.len(), 2, "ask {ask}: two integral dimensions");
        for value in point {
            assert!(
                (0.0..=2.0).contains(value) && value.fract() == 0.0,
                "ask {ask}: {value} left the declared Int(0, 2) domain"
            );
        }
    }

    // The grid really did run out — otherwise this test proves nothing about
    // the substitution path.
    let announcements = session
        .complaints
        .lines()
        .filter(|line| line.contains("exhausted the search space"))
        .count();
    assert_eq!(
        announcements, 1,
        "expected exactly one substitution notice, got {announcements} in: {}",
        session.complaints
    );
    assert!(
        session
            .complaints
            .contains(&format!("after {POINTS} trials")),
        "the notice should name the trial the grid ran out at: {}",
        session.complaints
    );
}

// ------------------------------------------------------------ captured replay

/// Every captured session is answered message for message: one startup spec,
/// one reply per call, no errors.
///
/// This is the shape kurobako enforces at runtime — it blocks on a reply for
/// every call it makes, and treats an `ERROR_REPLY` as a failed study — so a
/// desynchronized stream or an unhandled message kind would have hung or failed
/// the live run. Replaying the exact bytes keeps that property without the
/// binary.
#[test]
fn every_captured_session_is_answered_message_for_message() {
    for name in ["uniform", "ln", "discrete"] {
        let sent = fixture(name);
        let received = run_solver(&["--sampler", "tpe"], &sent);

        let sent_types = types(&sent);
        let received_types = types(&received);
        let asks = sent_types.iter().filter(|t| *t == "ASK_CALL").count();
        let tells = sent_types.iter().filter(|t| *t == "TELL_CALL").count();
        assert!(asks > 0, "{name}: a session with no asks");
        assert!(tells > 0, "{name}: a session with no tells");

        assert_eq!(
            received_types
                .iter()
                .filter(|t| *t == "SOLVER_SPEC_CAST")
                .count(),
            1,
            "{name}: exactly one startup spec"
        );
        assert_eq!(received_types[0], "SOLVER_SPEC_CAST", "{name}: spec first");
        assert_eq!(
            received_types.iter().filter(|t| *t == "ASK_REPLY").count(),
            asks,
            "{name}: one ASK_REPLY per ASK_CALL"
        );
        assert_eq!(
            received_types.iter().filter(|t| *t == "TELL_REPLY").count(),
            tells,
            "{name}: one TELL_REPLY per TELL_CALL"
        );
        assert!(
            !received_types.iter().any(|t| t == "ERROR_REPLY"),
            "{name}: the solver reported an error: {received:?}"
        );
        assert_eq!(
            received.len(),
            1 + asks + tells,
            "{name}: nothing else on the wire"
        );

        // The casts (`CREATE_SOLVER_CAST`, `DROP_SOLVER_CAST`) are the messages
        // that must NOT be answered; the counts above only add up if they were
        // silently consumed.
        assert!(
            sent_types.iter().any(|t| t == "CREATE_SOLVER_CAST")
                && sent_types.iter().any(|t| t == "DROP_SOLVER_CAST"),
            "{name}: the capture should contain both casts"
        );
    }
}

/// Replaying a captured session twice produces byte-identical output — for
/// **every** `--sampler` arm, not just the default.
///
/// The determinism contract (`docs/concepts/determinism.md`) as kurobako
/// sees it: everything the solver does is derived from the `random_seed` on the
/// wire, so nothing — no clock, no address, no ambient entropy — can move a
/// suggestion between two runs of the same session.
///
/// Driving one arm would state the property for the solver while testing a
/// third of it. The arms that need it most are the newest: GP-EI's hyperparameter
/// fit is a **seeded multi-start** and CMA-ES restarts from its own RNG stream,
/// so either is one `SystemTime::now()` or one `HashMap` iteration away from
/// being irreproducible, and `auto` inherits whichever it picks. All six arms
/// replay identically today; this is the standing guard that they keep doing so.
#[test]
fn replaying_a_captured_session_twice_is_byte_identical() {
    let sent = fixture("uniform");
    for label in ["random", "sobol", "tpe", "gp", "cmaes", "auto"] {
        let first = run_solver(&["--sampler", label], &sent);
        let second = run_solver(&["--sampler", label], &sent);
        assert_eq!(
            first, second,
            "{label}: the same session must replay identically"
        );
        assert!(
            first.len() > 1,
            "{label}: the replay produced no work to compare"
        );
    }
}

/// The captured `LOG_UNIFORM` session's suggestions are exactly `exp` of the
/// captured `UNIFORM` session's — the strongest thing the live run proved.
///
/// kurobako's `problem ln` wrapper turns a `UNIFORM [a, b]` domain into
/// `LOG_UNIFORM [eᵃ, eᵇ]` and evaluates `f(ln x)`. So a solver whose log
/// handling is the exact inverse of kurobako's sees the *same* problem twice:
/// the two captures carry byte-identical objective values (asserted below, since
/// the whole comparison rests on it) and the suggestions must differ by exactly
/// `exp`. A sign error, a missing transform, or a `log10`/`ln` mix-up all break
/// this, and none of them is visible in a one-domain test.
///
/// The comparison is `ln(log_suggestion)` against the uniform suggestion within
/// a relative `1e-12`, not a bit-exact assert. On this capture the round trip
/// happens to be **exact** — all 12 values recover to 0 ULP — but `ln(exp(x))`
/// is not the identity in binary floating point (neither operation is required
/// to be correctly rounded, and the composition of two roundings need not
/// cancel), so asserting bit equality would be pinning a coincidence of these
/// particular values. `1e-12` is astronomically tighter than any real transform
/// bug — a missing or mismatched log transform moves a suggestion by orders of
/// magnitude, not by ULPs.
#[test]
fn the_log_uniform_domain_is_the_exp_of_the_uniform_one() {
    /// Loose enough to survive the `exp`/`ln` round trip on any libm, tight
    /// enough that only a genuinely correct inverse passes; see the test docs.
    const TOLERANCE: f64 = 1e-12;

    let plain_session = fixture("uniform");
    let logged_session = fixture("ln");

    // The fixtures are only comparable if kurobako gave both sessions the same
    // seed and the same objective values; a recapture that broke either would
    // otherwise turn this proof into a coincidence.
    let telling = |lines: &[String]| -> Vec<String> {
        lines
            .iter()
            .filter(|line| line.contains(r#""type":"TELL_CALL""#))
            .cloned()
            .collect()
    };
    assert_eq!(
        telling(&plain_session),
        telling(&logged_session),
        "the ln wrapper evaluates f(ln x), so both captures must carry the same values"
    );
    for session in [&plain_session, &logged_session] {
        let created = session
            .iter()
            .find(|line| line.contains(r#""type":"CREATE_SOLVER_CAST""#))
            .expect("a create cast");
        assert!(
            created.contains(&format!(r#""random_seed":{CAPTURED_SEED}"#)),
            "both captures must carry the same transmitted seed: {created}"
        );
    }

    let plain = suggestions(&run_solver(&["--sampler", "tpe"], &plain_session));
    let logged = suggestions(&run_solver(&["--sampler", "tpe"], &logged_session));
    assert_eq!(plain.len(), logged.len(), "the same number of trials");
    assert!(plain.len() >= 6, "the capture should carry several trials");

    for (trial, (flat, curved)) in plain.iter().zip(&logged).enumerate() {
        assert_eq!(flat.len(), curved.len(), "trial {trial}: the same arity");
        for (dim, (linear, exponential)) in flat.iter().zip(curved).enumerate() {
            let recovered = exponential.ln();
            let slack = TOLERANCE * linear.abs().max(1.0);
            assert!(
                (recovered - linear).abs() <= slack,
                "trial {trial} dim {dim}: ln({exponential}) = {recovered}, expected {linear}"
            );
        }
    }
}

/// The captured `DISCRETE {low: -5, high: 2}` session never suggests `2`, and
/// does reach both `-5` and `1`.
///
/// kurobako's discrete range is half-open, atune's is closed, so the translation
/// is `Int(low, high - 1)`. An off-by-one there is invisible in aggregate
/// benchmark numbers — the point is simply out of the problem's domain — and
/// only a live run would catch it, by luck. The upper end must also be
/// *reachable*: a translation that dropped one value too many (`high - 2`)
/// would satisfy the "never `high`" half on its own.
#[test]
fn the_captured_discrete_session_stays_inside_the_half_open_range() {
    /// The captured domain, from `discrete.jsonl`: `{"type":"DISCRETE","low":-5,"high":2}`.
    const LOW: f64 = -5.0;
    /// The exclusive upper bound — the value that must never be suggested.
    const HIGH: f64 = 2.0;

    let sent = fixture("discrete");
    assert!(
        sent[0].contains(r#"{"type":"DISCRETE","low":-5,"high":2}"#),
        "the fixture's domain changed; update this test's bounds"
    );

    let drawn = suggestions(&run_solver(&["--sampler", "tpe"], &sent));
    let mut seen_low = false;
    let mut seen_top = false;
    for (trial, params) in drawn.iter().enumerate() {
        assert_eq!(params.len(), 3, "trial {trial}: three integral dimensions");
        for value in params {
            assert!(
                (LOW..HIGH).contains(value),
                "trial {trial}: {value} is outside the half-open [{LOW}, {HIGH})"
            );
            assert_eq!(value.fract(), 0.0, "trial {trial}: {value} is not integral");
            seen_low |= *value == LOW;
            seen_top |= *value == HIGH - 1.0;
        }
    }
    assert!(seen_low, "the inclusive low end was never reached");
    assert!(
        seen_top,
        "the inclusive high end (high - 1) was never reached"
    );
}

/// On a deliberately tiny `DISCRETE [0, 3)` domain, a long session emits every
/// one of `{0, 1, 2}` and never `3`.
///
/// The captured session's range has seven values and eight trials, so it can
/// only ever be suggestive about coverage. Three values over sixty draws makes
/// the boundary claim exhaustive instead: the mapping is onto the whole closed
/// range `[low, high - 1]`, and off it nowhere.
#[test]
fn a_tiny_discrete_range_covers_every_legal_value_and_never_the_exclusive_high() {
    /// Every value a `DISCRETE {low: 0, high: 3}` domain may yield: the closed
    /// `[low, high - 1]`, which is what the half-open kurobako range means.
    const LEGAL: [f64; 3] = [0.0, 1.0, 2.0];

    let session = ask_tell_session(
        r#""range":{"type":"DISCRETE","low":0,"high":3},"distribution":"UNIFORM""#,
        60,
    );

    let drawn = suggestions(&run_solver(&["--sampler", "random"], &session));
    assert_eq!(drawn.len(), 60, "one suggestion per ask");
    let mut seen = [false; LEGAL.len()];
    for params in &drawn {
        let value = params[0];
        let Some(index) = LEGAL.iter().position(|legal| *legal == value) else {
            panic!("{value} is outside the legal {LEGAL:?} — `high` itself leaked");
        };
        seen[index] = true;
    }
    assert_eq!(seen, [true; LEGAL.len()], "every legal value is reachable");
}

// -------------------------------------------------------------- the new flags

/// Every `--sampler` label the CLI accepts starts, names itself, and answers —
/// including the frontier arms, which reach the facade's feature-gated
/// samplers.
#[test]
fn every_sampler_flag_runs_a_session() {
    let session = ask_tell_session(
        r#""range":{"type":"CONTINUOUS","low":-5.0,"high":5.0},"distribution":"UNIFORM""#,
        12,
    );

    for label in ["random", "sobol", "qmc", "tpe", "gp", "cmaes", "auto"] {
        let out = run_solver(&["--sampler", label], &session);
        let name = if label == "qmc" { "sobol" } else { label };
        assert!(
            out[0].contains(&format!(r#""name":"atune-{name}""#)),
            "{label}: unexpected spec {}",
            out[0]
        );
        let drawn = suggestions(&out);
        assert_eq!(drawn.len(), 12, "{label}: one suggestion per ask");
        for params in &drawn {
            assert!(
                (-5.0..=5.0).contains(&params[0]),
                "{label}: {} out of range",
                params[0]
            );
        }
    }
}

/// `--budget` reaches `auto`'s rule ladder, and nothing else.
///
/// kurobako never transmits its own budget, so this flag is the only way `auto`
/// can know how many trials it is choosing for — which makes "does the number
/// actually change the pick" the one thing worth asserting. It is asserted
/// *behaviourally*: at a starved budget `auto`'s session is identical to the
/// space-filling `sobol` session it should have picked, and at a model-sized one
/// it is identical to `gp` — an equality a wrong pick cannot produce. The same
/// two runs under a fixed sampler must be unaffected.
#[test]
fn the_budget_flag_selects_what_auto_picks() {
    let session = ask_tell_session(
        r#""range":{"type":"CONTINUOUS","low":-5.0,"high":5.0},"distribution":"UNIFORM""#,
        12,
    );

    // Rule 4: below eight trials there is no history to model, so QMC wins.
    let starved = suggestions(&run_solver(
        &["--sampler", "auto", "--budget", "6"],
        &session,
    ));
    let qmc = suggestions(&run_solver(&["--sampler", "sobol"], &session));
    assert_eq!(starved, qmc, "a starved budget must pick the Sobol design");

    // Rule 6: a low-dimensional continuous space with room for a model picks GP.
    let ample = suggestions(&run_solver(
        &["--sampler", "auto", "--budget", "100"],
        &session,
    ));
    let gp = suggestions(&run_solver(&["--sampler", "gp"], &session));
    assert_eq!(ample, gp, "an ample budget must pick GP-EI");
    assert_ne!(starved, ample, "the budget must change the pick at all");

    // A fixed sampler ignores the flag entirely.
    let tight = suggestions(&run_solver(
        &["--sampler", "tpe", "--budget", "6"],
        &session,
    ));
    let loose = suggestions(&run_solver(
        &["--sampler", "tpe", "--budget", "1000"],
        &session,
    ));
    assert_eq!(tight, loose, "--budget must not perturb a named sampler");
}

/// The flags a recipe can get wrong fail loudly, with the label in the message.
///
/// Including `carbs`, which is **deliberately** not an arm: it needs a declared
/// cost objective that a kurobako problem cannot express, so a silent fallback
/// would benchmark something other than what the recipe asked for.
#[test]
fn a_bad_flag_is_a_clean_failure() {
    let exe = env!("CARGO_BIN_EXE_atune-solver");
    for (args, expected) in [
        (&["--sampler", "carbs"][..], "unknown sampler `carbs`"),
        (&["--sampler", "nope"][..], "unknown sampler `nope`"),
        (&["--budget", "0"][..], "--budget must be at least 1"),
        (&["--budget", "many"][..], "invalid budget `many`"),
        (&["--opt-in", "nope"][..], "unknown opt-in `nope`"),
        (
            &["--sampler", "tpe", "--opt-in", "margin"][..],
            "opt-in `margin` applies to --sampler cmaes, not --sampler tpe",
        ),
    ] {
        let output = Command::new(exe).args(args).output().expect("run");
        assert!(!output.status.success(), "{args:?} should have failed");
        let complaint = String::from_utf8(output.stderr).expect("utf8");
        assert!(
            complaint.contains(expected),
            "{args:?}: expected `{expected}`, got `{complaint}`"
        );
    }
}
