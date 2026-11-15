//! `#[derive(Space)]` end to end, through the facade.
//!
//! The derive is the static, well-lit path of the two-layer search space
//! (`docs/concepts/search-spaces.md`): a typed Rust config *is* a search space.
//! These tests pin the three things the derive must get right — the schema it
//! produces (names in declaration order, right distributions, fixed fields
//! excluded), the `encode`/`decode` round-trips, and that a derived space can
//! actually drive an optimization — plus the failure modes (a hostile
//! assignment decodes to a clean `Err`, never a panic).

use atune::Space;
use atune::error::Error;
use atune::sampler::Tpe;
use atune::space::{Assignment, Distribution, ParamValue, Scale};
use atune::study::{Budget, Study, StudyConfig};
use std::f64::consts;
use std::sync::Arc;

/// An enum expressed as a categorical via `choices` (v1 has no automatic
/// variant enumeration; that is the companion `#[derive(Categorical)]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Optimizer {
    Adam,
    Sgd,
    RmsProp,
}

/// The `docs/concepts/search-spaces.md` headline struct: every attribute form
/// that a flat config exercises. `Default` is required by the bare
/// `#[space(fixed)]` field.
#[derive(Space, Default)]
struct Ppo {
    #[space(log, range = 1e-5..=1e-2)]
    learning_rate: f64,
    #[space(range = 0.9..=0.999)]
    gae_lambda: f64,
    #[space(choices = [64, 128, 256])]
    hidden: usize,
    #[space(range = 1..=16)]
    epochs: u32,
    #[space(fixed)]
    seed_base: u64,
}

/// The remaining kinds: a bare-`#[space]` bool, an `f32`, a log integer, a
/// stepped integer, an enum categorical, and a `fixed = EXPR` field.
#[derive(Space)]
struct Mixed {
    #[space]
    use_gae: bool,
    #[space(range = 0.0..=1.0)]
    clip: f32,
    #[space(range = 16..=512, log)]
    batch: u32,
    #[space(range = 0..=100, step = 5)]
    warmup: i64,
    #[space(choices = [Optimizer::Adam, Optimizer::Sgd, Optimizer::RmsProp])]
    opt: Optimizer,
    #[space(fixed = 4242)]
    run_id: u64,
}

#[derive(Space)]
struct WhitespaceChoices {
    #[space(choices = ["a b", "ab"])]
    choice: &'static str,
}

/// A minimal derived space for the end-to-end optimization test.
#[derive(Space)]
struct Rastrigin2 {
    #[space(range = -5.12..=5.12)]
    x: f64,
    #[space(range = -5.12..=5.12)]
    y: f64,
}

/// A valid, in-support point for [`Ppo`].
fn ppo_point() -> Assignment {
    let mut point = Assignment::new();
    point.insert("learning_rate", ParamValue::F64(1e-3));
    point.insert("gae_lambda", ParamValue::F64(0.95));
    point.insert("hidden", ParamValue::Cat(1)); // 128
    point.insert("epochs", ParamValue::I64(8));
    point
}

#[test]
fn schema_keeps_declaration_order_and_lowers_each_kind() {
    let schema = Ppo::schema().unwrap();
    assert_eq!(
        schema.names().collect::<Vec<_>>(),
        ["learning_rate", "gae_lambda", "hidden", "epochs"],
        "declaration order, fixed field excluded"
    );
    assert_eq!(schema.len(), 4);
    assert_eq!(
        schema.distribution("learning_rate"),
        Some(&Distribution::try_new_with_log_float(1e-5, 1e-2).unwrap())
    );
    assert_eq!(
        schema.distribution("gae_lambda"),
        Some(&Distribution::try_new_with_float(0.9, 0.999).unwrap())
    );
    assert_eq!(
        schema.distribution("hidden"),
        Some(&Distribution::try_new_with_categorical_labels(["64", "128", "256"]).unwrap())
    );
    assert_eq!(
        schema.distribution("epochs"),
        Some(&Distribution::try_new_with_int(1, 16).unwrap())
    );
    assert!(
        schema.distribution("seed_base").is_none(),
        "a fixed field is not in the schema"
    );
}

#[test]
fn mixed_kinds_lower_correctly() {
    let schema = Mixed::schema().unwrap();
    assert_eq!(
        schema.names().collect::<Vec<_>>(),
        ["use_gae", "clip", "batch", "warmup", "opt"],
        "run_id (fixed) excluded"
    );
    assert_eq!(
        schema.distribution("use_gae"),
        Some(&Distribution::new_with_boolean())
    );
    assert_eq!(
        schema.distribution("clip"),
        Some(&Distribution::try_new_with_float(0.0, 1.0).unwrap())
    );
    assert_eq!(
        schema.distribution("batch"),
        Some(&Distribution::try_new_with_log_int(16, 512).unwrap())
    );
    assert_eq!(
        schema.distribution("warmup"),
        Some(&Distribution::try_new_with_stepped_int(0, 100, 5).unwrap())
    );
    assert_eq!(
        schema.distribution("opt"),
        Some(
            &Distribution::try_new_with_categorical_labels([
                "Optimizer::Adam",
                "Optimizer::Sgd",
                "Optimizer::RmsProp"
            ])
            .unwrap()
        )
    );
}

#[test]
fn schema_preserves_whitespace_inside_derived_choice_labels() {
    let schema = WhitespaceChoices::schema().unwrap();
    assert_eq!(
        schema.distribution("choice"),
        Some(&Distribution::try_new_with_categorical_labels(["\"a b\"", "\"ab\""]).unwrap())
    );
}

/// a raw-identifier field names its parameter without the `r#` prefix.
#[derive(Space)]
struct RawField {
    #[space(range = 1..=4)]
    r#type: i64,
}

#[test]
fn raw_identifier_field_names_its_parameter_without_the_prefix() {
    let schema = RawField::schema().unwrap();
    assert_eq!(schema.names().collect::<Vec<_>>(), ["type"]);
    let point = RawField { r#type: 3 }.encode();
    assert_eq!(point.get("type"), Some(&ParamValue::I64(3)));
    assert!(point.get("r#type").is_none());
    assert_eq!(RawField::decode(&point).unwrap().r#type, 3);
}

#[test]
fn fixed_field_is_excluded_from_schema_but_present_after_decode() {
    let cfg = Ppo::decode(&ppo_point()).unwrap();
    assert_eq!(cfg.hidden, 128);
    assert_eq!(cfg.epochs, 8);
    // The fixed field is not in the assignment; it decodes from `Default`.
    assert_eq!(cfg.seed_base, 0);
    assert!((cfg.learning_rate - 1e-3).abs() < f64::EPSILON);
}

#[test]
fn fixed_expr_field_takes_its_provided_value() {
    let mut point = Assignment::new();
    point.insert("use_gae", ParamValue::Bool(true));
    point.insert("clip", ParamValue::F64(0.3));
    point.insert("batch", ParamValue::I64(64));
    point.insert("warmup", ParamValue::I64(25));
    point.insert("opt", ParamValue::Cat(1));
    let cfg = Mixed::decode(&point).unwrap();
    assert_eq!(cfg.run_id, 4242, "fixed = EXPR provides the value");
    assert_eq!(cfg.opt, Optimizer::Sgd);
    assert_eq!(cfg.warmup, 25);
}

#[test]
fn encode_omits_fixed_fields_and_round_trips_the_declared_ones() {
    let cfg = Ppo {
        learning_rate: 3e-4,
        gae_lambda: 0.97,
        hidden: 256,
        epochs: 5,
        seed_base: 999,
    };
    let point = cfg.encode();
    assert!(
        point.get("seed_base").is_none(),
        "fixed field is not encoded"
    );
    assert_eq!(point.get("hidden"), Some(&ParamValue::Cat(2)));
    assert_eq!(point.get("epochs"), Some(&ParamValue::I64(5)));

    // encode(decode(encode(x))) is stable on the declared parameters.
    let round = Ppo::decode(&point).unwrap().encode();
    assert_eq!(round, point);
}

#[test]
fn decode_then_encode_is_the_identity_on_a_sampled_point() {
    let schema = Ppo::schema().unwrap();
    let sample = ppo_point();
    schema.validate_assignment(&sample).unwrap();
    let round = Ppo::decode(&sample).unwrap().encode();
    assert_eq!(round, sample);
}

#[test]
fn mixed_round_trips_every_kind() {
    let cfg = Mixed {
        use_gae: true,
        clip: 0.2,
        batch: 64,
        warmup: 30,
        opt: Optimizer::RmsProp,
        run_id: 777,
    };
    let point = cfg.encode();
    assert_eq!(point.get("use_gae"), Some(&ParamValue::Bool(true)));
    assert_eq!(point.get("opt"), Some(&ParamValue::Cat(2)));
    assert_eq!(point.get("batch"), Some(&ParamValue::I64(64)));
    assert_eq!(point.get("warmup"), Some(&ParamValue::I64(30)));
    assert!(point.get("run_id").is_none());

    let back = Mixed::decode(&point).unwrap();
    assert!(back.use_gae);
    assert_eq!(back.opt, Optimizer::RmsProp);
    assert_eq!(back.batch, 64);
    assert_eq!(back.warmup, 30);
    assert_eq!(
        back.run_id, 4242,
        "run_id is fixed, not carried by the point"
    );
    // f32 survives the f32 -> f64 -> f32 round trip exactly.
    assert!((f64::from(back.clip) - 0.2).abs() < 1e-6);
}

#[test]
fn transform_edges_decode_to_in_support_values() {
    // The log float, the categorical, the log integer and the stepped integer
    // must all yield in-support values across the whole unit interval.
    for schema in [Ppo::schema().unwrap(), Mixed::schema().unwrap()] {
        for spec in &schema {
            for &u in &[0.0_f64, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0] {
                let value = spec.distribution().from_unit(u).unwrap();
                assert!(
                    spec.distribution().contains(&value),
                    "{} at u={u} produced an out-of-support value",
                    spec.name()
                );
            }
        }
    }

    // And a full mid-interval point decodes to a valid typed config.
    let schema = Ppo::schema().unwrap();
    let mut point = Assignment::new();
    for spec in &schema {
        point.insert(spec.name(), spec.distribution().from_unit(0.5).unwrap());
    }
    let cfg = Ppo::decode(&point).unwrap();
    assert!(
        (1e-5..=1e-2).contains(&cfg.learning_rate),
        "log field in support"
    );
    assert!([64_usize, 128, 256].contains(&cfg.hidden), "choice value");
    assert!((1..=16).contains(&cfg.epochs));
}

#[test]
fn decode_rejects_a_hostile_assignment_cleanly() {
    // Missing parameter.
    let empty = Assignment::new();
    assert!(
        matches!(Ppo::decode(&empty), Err(Error::OutOfRange { param, .. }) if param == "learning_rate")
    );

    // Wrong kind (float where an integer is declared).
    let mut wrong_kind = ppo_point();
    wrong_kind.insert("epochs", ParamValue::F64(3.0));
    assert!(
        matches!(Ppo::decode(&wrong_kind), Err(Error::OutOfRange { param, .. }) if param == "epochs")
    );

    // Integer that does not fit the field type (u32 cannot hold -1).
    let mut out_of_range = ppo_point();
    out_of_range.insert("epochs", ParamValue::I64(-1));
    assert!(
        matches!(Ppo::decode(&out_of_range), Err(Error::OutOfRange { param, .. }) if param == "epochs")
    );

    // Categorical index past the choice set.
    let mut bad_choice = ppo_point();
    bad_choice.insert("hidden", ParamValue::Cat(9));
    assert!(
        matches!(Ppo::decode(&bad_choice), Err(Error::OutOfRange { param, .. }) if param == "hidden")
    );
}

/// A malformed *value* (low > high) is a run-time `Err` from `schema`, never a
/// panic — the whole reason `schema` is fallible.
#[derive(Space)]
struct BadRange {
    #[space(range = 5.0..=1.0)]
    x: f64,
}

#[test]
fn schema_surfaces_a_bad_range_as_err_not_a_panic() {
    assert!(matches!(BadRange::schema(), Err(Error::InvalidSpace(_))));
}

#[test]
fn a_study_optimizes_a_derived_space_with_tpe() {
    let schema = Rastrigin2::schema().unwrap();
    let study = Study::builder()
        .sampler(Arc::new(Tpe::new()))
        .budget(Budget::new_with_trials(48))
        .create(
            StudyConfig::new("derived-rastrigin")
                .with_seed(7)
                .with_space(schema.clone()),
        )
        .unwrap();

    study
        .optimize(move |ctx| {
            // Sample the derived schema define-by-run, then decode to the typed
            // config the objective actually computes on.
            let mut point = Assignment::new();
            for spec in &schema {
                point.insert(spec.name(), ctx.suggest_declared(spec.name())?);
            }
            let cfg = Rastrigin2::decode(&point)?;
            let bowl = |v: f64| v.mul_add(v, -10.0 * (consts::TAU * v).cos());
            Ok((20.0 + bowl(cfg.x) + bowl(cfg.y)).into())
        })
        .unwrap();

    assert_eq!(study.trial_count().unwrap(), 48);

    // Every completed trial's recorded point decodes to a valid config.
    let view = study.view().unwrap();
    let mut decoded = 0_usize;
    for trial in view.completed() {
        let cfg = Rastrigin2::decode(&trial.params).expect("every completed trial decodes");
        assert!((-5.12..=5.12).contains(&cfg.x));
        assert!((-5.12..=5.12).contains(&cfg.y));
        decoded += 1;
    }
    assert_eq!(decoded, 48);
    assert!(study.best_trial().unwrap().is_some());
}

/// narrowing keeps a declared range's `f32` inside its bounds, and
/// leaves a value an `open` range grew to untouched.
#[derive(Space)]
struct Narrowed {
    #[space(range = 0.7..=0.999_999_99)]
    closed: f32,
    #[space(range = 1.0..=4.0, open = up)]
    grown: f32,
}

#[test]
fn f32_decode_stays_inside_declared_bounds_and_ignores_grown_values() {
    let mut a = Narrowed {
        closed: 0.8,
        grown: 2.0,
    }
    .encode();
    // 0.7_f64 narrows to 0.69999999f32 and 0.99999999_f64 to 1.0f32: both
    // past their bound, so each steps one f32 back inside.
    a.insert("closed", ParamValue::F64(0.7));
    a.insert("grown", ParamValue::F64(6.0));
    let low = Narrowed::decode(&a).unwrap();
    assert!(f64::from(low.closed) >= 0.7, "{}", low.closed);
    assert_eq!(
        low.grown.to_bits(),
        6.0_f32.to_bits(),
        "a grown value outside the declared range narrows unchanged"
    );
    a.insert("closed", ParamValue::F64(0.999_999_99));
    let high = Narrowed::decode(&a).unwrap();
    assert!(f64::from(high.closed) <= 0.999_999_99, "{}", high.closed);
}

/// The `f32` precision caveat, both directions, pinned exactly (the
/// `Space` round-trip contract documents this asymmetry — see
/// `atune_core::space::Space`).
///
/// The direction the framework relies on — a typed value survives a trip
/// through a point — is *exact* for `f32`, because `f32 -> f64 -> f32` is
/// lossless. The reverse — an arbitrary sampled point survives a trip through
/// the typed struct — is only `f32`-precise, because the schema stores `f64`
/// and `decode` must narrow it.
#[test]
#[expect(
    clippy::cast_possible_truncation,
    reason = "the f64 -> f32 narrowing is exactly the behaviour under test"
)]
fn f32_fields_round_trip_exactly_one_way_and_to_precision_the_other() {
    // A tiny helper so the test never panics on a shape mismatch (a failed
    // `unwrap` is the assertion, which the module already allows).
    let clip_of = |a: &Assignment| match a.get("clip") {
        Some(&ParamValue::F64(v)) => Some(v),
        _ => None,
    };

    // decode(encode(x)) == x, EXACTLY, for an f32 that is not an f64-round number.
    let x = Mixed {
        use_gae: false,
        clip: 0.1, // 0.1_f32 is not 0.1_f64; the trip must still recover it bit-for-bit
        batch: 128,
        warmup: 5,
        opt: Optimizer::Adam,
        run_id: 1,
    };
    let back = Mixed::decode(&x.encode()).unwrap();
    assert_eq!(
        back.clip.to_bits(),
        x.clip.to_bits(),
        "f32 must survive decode(encode(x)) bit-for-bit"
    );

    // encode(decode(a)) reproduces `a` only to f32 precision: an assignment
    // carrying an f64 not representable in f32 comes back changed, but is
    // exactly the f32-narrowing of the original. Start from a valid point,
    // then overwrite `clip` with an exact f64 0.1 that f32 cannot hold.
    let mut a = x.encode();
    a.insert("clip", ParamValue::F64(0.1));
    let before = clip_of(&a).unwrap();
    let after = clip_of(&Mixed::decode(&a).unwrap().encode()).unwrap();
    // Compare through `ParamValue` (whose `PartialEq` is derived) rather than
    // as bare floats, matching the rest of this file and keeping the exact
    // comparison the caveat is about.
    assert_ne!(
        ParamValue::F64(before),
        ParamValue::F64(after),
        "an f64-precise clip cannot survive the f32 round trip exactly"
    );
    assert_eq!(
        ParamValue::F64(after),
        ParamValue::F64(f64::from(before as f32)),
        "but it must be exactly the f32-narrowing of the original: {before} -> {after}"
    );
}

/// The derive's open-search-space surface: `open`/`around`/`limit`
/// lower to the same `Open` values every other surface produces, `policy()`
/// reports them, `schema()` seeds an `around` field from its own computed
/// seed, and the whole thing drives a study end to end through
/// `StudyBuilder::policy` — with the closed-suggest refusal proving the policy is
/// live, not decorative.
#[test]
fn the_derive_declares_open_parameters_and_the_study_enforces_them() {
    use atune::space::{Open, Space, Spread};

    #[derive(Debug, Default, atune::Space)]
    struct Config {
        #[space(log, range = 1e-5..=1e-2, open = up, limit = ..=1.0)]
        lr: f64,
        #[space(around = 0.99, plus = 0.009)]
        gamma: f64,
        #[space(range = 64..=512)]
        width: i64,
    }

    let policy = Config::policy().unwrap();
    let lr = policy.get("lr").expect("lr is open");
    assert_eq!(
        *lr,
        Open::new_with_log(1e-5..=1e-2).up().limit(..=1.0),
        "the derive lowers to the same `Open` the Rust builder writes"
    );
    let gamma = policy.get("gamma").expect("around declares gamma open");
    assert_eq!(*gamma, Open::new_with_around(0.99, Spread::Plus(0.009)));
    assert!(policy.get("width").is_none(), "width stays closed");

    // `schema()` seeds the `around` field from the policy's own computed
    // seed, so the two surfaces cannot drift.
    let schema = Config::schema().unwrap();
    assert_eq!(
        schema.distribution("gamma"),
        Some(gamma.seed()),
        "the declared seed IS `Open::new_with_around`'s seed"
    );

    // End to end: the policy is live on a real study.
    let study = Study::builder()
        .policy(Config::policy().unwrap())
        .create(StudyConfig::new("derived-open").with_space(schema))
        .unwrap();
    let mut ctx = study.ask().unwrap().unwrap();
    let decoded = Config::decode(&{
        let mut all = Assignment::new();
        for name in ["lr", "gamma", "width"] {
            all.insert(name, ctx.suggest_declared(name).unwrap());
        }
        all
    })
    .unwrap();
    assert!((1e-5..=1e-2).contains(&decoded.lr));
    assert!((0.981..=0.999).contains(&decoded.gamma));
    study.tell(ctx, 0.0.into()).unwrap();

    // The refusal bites: a caller-owned range on the derive-opened field.
    let mut ctx = study.ask().unwrap().unwrap();
    let _ = ctx
        .suggest_f64("lr", 1e-5..=1e-2, Scale::Log)
        .expect_err("a closed suggest on a derive-opened parameter must be refused");
    study.tell_failed(ctx, "refused as designed").unwrap();
}
