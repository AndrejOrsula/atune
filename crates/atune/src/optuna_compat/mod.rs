//! Optuna journal-file interop — a GUI with zero GUI code.
//!
//! The `optuna-compat` feature ([interoperate with
//! Optuna](https://andrejorsula.github.io/atune/latest/howto/optuna-interop/)) is a two-way bridge to
//! Optuna's **journal file**: the append-only op-code log that
//! [`optuna.storages.JournalStorage`](https://optuna.readthedocs.io) reads and
//! writes.
//!
//! - [`export_study`] is the **writer** half: it turns an atune study
//!   into an Optuna journal file, so an existing `optuna-dashboard` (or
//!   `optuna.load_study`, the whole Optuna viz stack) opens an atune study
//!   directly — the first real study is viewable without atune shipping a single
//!   line of dashboard code.
//! - The **reader** half is [the `import_journal`
//!   function](crate::optuna_compat::import_journal): it replays an Optuna
//!   journal op log into an atune [storage backend](crate::Storage) with the
//!   additive atomic-import capability, so a
//!   study produced by `optuna.optimize` (or `study.add_trial`) can be read,
//!   resumed and tuned by atune (`atune import`). Backends without that
//!  capability are rejected before mutation. It closes.
//!
//! ```no_run
//! use atune::optuna_compat;
//! use atune::study::Study;
//! # fn demo(study: &Study) -> Result<(), Box<dyn std::error::Error>> {
//! let mut file = std::fs::File::create("study.optuna.log")?;
//! optuna_compat::export_study(study, &mut file)?;
//! // $ optuna-dashboard study.optuna.log
//! # Ok(())
//! # }
//! ```
//!
//! The other writer — the RDB-sqlite writer `export_study_rdb` (`atune export
//! --optuna-rdb`) — ships behind the `optuna-rdb` feature (`= ["optuna-compat",
//! "sqlite"]`): it writes Optuna's *relational* on-disk form (the `sqlite:///…`
//! `RDBStorage` database) instead of the journal, mirrored from Optuna 5.0.0's
//! own schema. Its exact
//! mapping lives on the (feature-gated) `rdb` module.
//!
//! # The op log this writes
//!
//! One JSON object per line, `separators=(",", ":")`, exactly as Optuna's
//! `JournalFileBackend` frames it. The whole study is:
//!
//! 1. one `CREATE_STUDY` op (op code 0) carrying the study name and directions;
//! 2. `SET_STUDY_USER_ATTR` ops (op code 2) preserving user JSON plus provenance
//!    (the atune seed, resource unit, metric names and — if the study fans —
//!    its multi-seed protocol);
//! 3. one `CREATE_TRIAL` op (op code 4) per trial, in trial-number order,
//!    carrying its state, value(s), distributions, params, user attrs and
//!    intermediate values in a single "template trial" record (the same shape
//!    `optuna.study.Study.add_trial` writes).
//!
//! Writing each trial as one template `CREATE_TRIAL` — rather than a
//! `CREATE_TRIAL` + per-param `SET_TRIAL_PARAM` stream — is deliberate: Optuna's
//! `SET_TRIAL_PARAM` replay runs a *cross-trial* distribution-compatibility check
//! and silently drops a param whose distribution "disagrees" with an earlier
//! trial's. atune keeps a distribution **per trial** (a define-by-run space may
//! drift), so the template form preserves every trial's own recorded
//! distribution verbatim.
//!
//! # The exact mapping
//!
//! The guide's [what does not survive the round trip](https://andrejorsula.github.io/atune/latest/howto/optuna-interop/)
//! is the reader-facing summary; this is the table it is drawn from.
//!
//! **Distributions** (the `distribution_to_json` shape Optuna stores):
//!
//! | atune | Optuna |
//! |---|---|
//! | `Float { log, step }` | `FloatDistribution` (`log`/`step` preserved) |
//! | `Int { log, step }` | `IntDistribution` (`log`/`step` preserved) |
//! | `Cat` | `CategoricalDistribution` of the typed payloads; labels when two payloads are equal in Python |
//! | `Bool` | `CategoricalDistribution([false, true])` |
//!
//! **Trial states** — `Waiting→WAITING`, `Running→RUNNING`, `Complete→COMPLETE`,
//! `Pruned→PRUNED`, `Failed→FAIL`. atune's `Paused` has no Optuna equivalent and
//! maps to `RUNNING` (it carries partial results a dashboard should show). A
//! **pruned** trial's value is its last intermediate value — atune's
//! [`FrozenTrial::objective_value`](atune_core::trial::FrozenTrial::objective_value)
//! already applies that rule, which is also exactly what Optuna's `tell` does.
//!
//! **Intermediate values** are keyed by step. Optuna stores one float per step,
//! so a single-objective curve maps exactly; for a multi-objective study only the
//! first objective's curve is written to `intermediate_values` (Optuna has no
//! multi-objective intermediates), and nothing is lost that the aggregate value
//! does not already carry.
//!
//! **Timestamps** use UTC-aware journal strings ending in `+00:00`, with six
//! fractional digits. RDB stores naive UTC; Optuna 5 loads both as local naive
//! datetimes representing the original instant.
//!
//! **Directions** map straight across (`Minimize→MINIMIZE`, `Maximize→MAXIMIZE`),
//! single- or multi-objective.
//!
//! **Constraints** export as the system attr `constraints`, a list of floats.
//! Per-replicate constraints stay in their existing fan user-attr payloads.
//!
//! **User metadata and other typed side-tables share `user_attrs`.** User-owned JSON
//! is preserved under its original keys. atune records data Optuna's
//! model has no field for; the export flattens it into a trial's Optuna
//! `user_attrs` under `atune:`-prefixed keys:
//!
//! - the **multi-seed fan** — per-seed sub-results have no Optuna equivalent
//!   (the trial *value* is the [`atune_core::seed_protocol::Aggregate`] over the fan, and that is what
//!   Optuna sees). The per-seed tune replicates
//!   (and, once the re-evaluation stage has run, the held-out test replicates),
//!   each with its seed, value(s) and own intermediate curve, are flattened into
//!   `atune:tune_replicates` / `atune:test_replicates`;
//! - a **failed trial's error text** (Optuna's `FrozenTrial` has no error field)
//!   → `atune:error`;
//! - retry count, worker id, fork parent → `atune:retries` / `atune:worker` /
//!   `atune:parent_trial_id` when set.
//!
//! # What cannot round-trip losslessly (reported honestly)
//!
//! - **`Paused`** collapses to `RUNNING` (Optuna has no paused state).
//! - **Multi-objective intermediate values** keep only objective 0's curve.
//! - **A stepped distribution's `high`** may be adjusted differently by atune and
//!   by Optuna when the range is not an exact multiple of the step (each snaps to
//!   its own grid); grid-aligned ranges agree.
//! - **The per-seed fan** lands in `user_attrs`, not as first-class Optuna trials
//!   — Optuna has no multi-seed concept to receive it.

mod datetime;
mod export;
mod import;
mod json;
mod mapping;
#[cfg(feature = "optuna-rdb")]
mod rdb;

pub use export::{
    ExportTrial, export_reader, export_study, write_journal, write_journal_with_attrs,
};
#[cfg(feature = "optuna-rdb")]
use export::{study_user_attrs, trial_system_attrs, trial_user_attrs, validate_export_attrs};
pub use import::{
    DEFAULT_IMPORT_MAX_LINE_BYTES, DEFAULT_IMPORT_MAX_MODEL_ENTRIES, DEFAULT_IMPORT_MAX_OPERATIONS,
    DEFAULT_IMPORT_MAX_SOURCE_BYTES, ImportOptions, ImportReport, import_journal,
    import_journal_with_options,
};
pub use mapping::EXPORT_WORKER_ID;
#[cfg(feature = "optuna-rdb")]
pub use rdb::{export_reader_rdb, export_study_rdb};

#[cfg(test)]
mod tests {
    use super::{EXPORT_WORKER_ID, ExportTrial, write_journal, write_journal_with_attrs};
    use atune_core::UserAttrs;
    use atune_core::id::{StudyId, TrialId, TrialNumber};
    use atune_core::seed_protocol::{ReplicateFan, ReplicateResult};
    use atune_core::space::{Assignment, CatChoices, Distribution, ParamValue};
    use atune_core::study::{Direction, StudyConfig};
    use atune_core::trial::{FrozenTrial, TrialState};
    use serde_json::Value;
    use std::collections::BTreeMap;
    use std::io;

    fn trial(number: u64, id: u64) -> FrozenTrial {
        FrozenTrial::new(
            TrialId::new(id),
            TrialNumber::new(number),
            StudyId::new(0),
            1_609_459_200_000,
        )
    }

    fn lines(config: &StudyConfig, exports: &[ExportTrial<'_>]) -> Vec<Value> {
        let mut buf = Vec::new();
        write_journal(&mut buf, config, exports).unwrap();
        let text = String::from_utf8(buf).unwrap();
        text.lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect()
    }

    #[test]
    fn create_study_op_carries_name_and_directions() {
        let config = StudyConfig::new("demo")
            .with_seed(7)
            .with_directions([Direction::Maximize])
            .unwrap();
        let ops = lines(&config, &[]);
        // CREATE_STUDY + three provenance user attrs (no fan).
        assert_eq!(ops[0]["op_code"], 0);
        assert_eq!(ops[0]["study_name"], "demo");
        assert_eq!(ops[0]["directions"], serde_json::json!([2]));
        assert_eq!(ops[0]["worker_id"], EXPORT_WORKER_ID);
        // Provenance attrs each carry exactly one key (Optuna asserts this).
        for op in &ops[1..] {
            assert_eq!(op["op_code"], 2);
            assert_eq!(op["user_attr"].as_object().unwrap().len(), 1);
        }
        let seed = ops
            .iter()
            .find_map(|op| op["user_attr"].get("atune:seed"))
            .unwrap();
        assert_eq!(seed, "7");
    }

    #[test]
    fn complete_trial_maps_all_distribution_kinds() {
        let config = StudyConfig::new("s")
            .with_directions([Direction::Minimize])
            .unwrap();
        let mut params = Assignment::new();
        params.insert("lr", ParamValue::F64(0.001));
        params.insert("units", ParamValue::I64(128));
        params.insert("opt", ParamValue::Cat(1));
        params.insert("norm", ParamValue::Bool(true));

        let mut t = trial(0, 10);
        t.state = TrialState::Complete;
        t.params = params;
        t.distributions.insert(
            "lr".into(),
            Distribution::try_new_with_log_float(1e-5, 1e-1).unwrap(),
        );
        t.distributions.insert(
            "units".into(),
            Distribution::try_new_with_int(1, 512).unwrap(),
        );
        t.distributions.insert(
            "opt".into(),
            Distribution::new_with_categorical_choices(
                CatChoices::try_new(["adam", "sgd"]).unwrap(),
            ),
        );
        t.distributions.insert("norm".into(), Distribution::Bool);
        t.values = Some(vec![0.25]);
        t.finished_at_millis = Some(1_609_459_260_000);

        let ops = lines(&config, &[ExportTrial::new(&t, None)]);
        let create = ops.last().unwrap();
        assert_eq!(create["op_code"], 4);
        assert_eq!(create["state"], 1);
        assert_eq!(create["value"], 0.25);
        assert!(create["values"].is_null());
        assert_eq!(create["datetime_start"], "2021-01-01T00:00:00.000000+00:00");
        assert_eq!(
            create["datetime_complete"],
            "2021-01-01T00:01:00.000000+00:00"
        );

        // Params carry Optuna's internal (float) repr; distributions are JSON strings.
        assert_eq!(create["params"]["lr"], 0.001);
        assert_eq!(create["params"]["units"], 128.0);
        assert_eq!(create["params"]["opt"], 1.0); // index of "sgd"
        assert_eq!(create["params"]["norm"], 1.0); // true
        let opt_dist: Value =
            serde_json::from_str(create["distributions"]["opt"].as_str().unwrap()).unwrap();
        assert_eq!(opt_dist["name"], "CategoricalDistribution");
        assert_eq!(
            opt_dist["attributes"]["choices"],
            serde_json::json!(["adam", "sgd"])
        );
        let norm_dist: Value =
            serde_json::from_str(create["distributions"]["norm"].as_str().unwrap()).unwrap();
        assert_eq!(
            norm_dist["attributes"]["choices"],
            serde_json::json!([false, true])
        );
    }

    #[test]
    fn pruned_trial_takes_its_last_intermediate_as_value() {
        let config = StudyConfig::new("s")
            .with_directions([Direction::Maximize])
            .unwrap();
        let mut t = trial(0, 1);
        t.state = TrialState::Pruned;
        t.intermediates.push((10, vec![0.4]));
        t.intermediates.push((20, vec![0.6]));

        let create = lines(&config, &[ExportTrial::new(&t, None)]).pop().unwrap();
        assert_eq!(create["state"], 2);
        assert_eq!(create["value"], 0.6);
        assert_eq!(create["intermediate_values"]["10"], 0.4);
        assert_eq!(create["intermediate_values"]["20"], 0.6);
    }

    #[test]
    fn multi_objective_pruned_trial_keeps_all_objectives() {
        let config = StudyConfig::new("s")
            .with_directions([Direction::Minimize, Direction::Maximize])
            .unwrap();
        let mut t = trial(0, 1);
        t.state = TrialState::Pruned;
        t.values = Some(vec![0.25, 0.75]);
        t.intermediates.push((10, vec![0.2, 0.8]));

        let create = lines(&config, &[ExportTrial::new(&t, None)]).pop().unwrap();
        assert_eq!(create["state"], 2);
        assert_eq!(create["values"], serde_json::json!([0.25, 0.75]));
        assert!(create["value"].is_null());
    }

    #[test]
    fn nan_objective_exports_as_failed_trial_with_degradation_note() {
        let config = StudyConfig::new("s")
            .with_directions([Direction::Minimize])
            .unwrap();
        let mut t = trial(0, 1);
        t.state = TrialState::Complete;
        t.values = Some(vec![f64::NAN]);

        let create = lines(&config, &[ExportTrial::new(&t, None)]).pop().unwrap();
        assert_eq!(create["state"], 3);
        assert!(create["value"].is_null());
        assert_eq!(create["user_attrs"]["atune:original_state"], "complete");
        assert_eq!(create["user_attrs"]["atune:objective_not_finite"], true);
    }

    #[test]
    fn failed_trial_keeps_its_error_in_user_attrs() {
        let config = StudyConfig::new("s")
            .with_directions([Direction::Minimize])
            .unwrap();
        let mut t = trial(0, 3);
        t.state = TrialState::Failed;
        t.error = Some("child exited 1".into());

        let create = lines(&config, &[ExportTrial::new(&t, None)]).pop().unwrap();
        assert_eq!(create["state"], 3);
        assert!(create["value"].is_null());
        assert_eq!(create["user_attrs"]["atune:error"], "child exited 1");
    }

    #[test]
    fn multi_objective_trial_uses_values_not_value() {
        let config = StudyConfig::new("s")
            .with_directions([Direction::Minimize, Direction::Maximize])
            .unwrap();
        let mut t = trial(0, 5);
        t.state = TrialState::Complete;
        t.values = Some(vec![1.5, 2.5]);

        let create = lines(&config, &[ExportTrial::new(&t, None)]).pop().unwrap();
        assert!(create["value"].is_null());
        assert_eq!(create["values"], serde_json::json!([1.5, 2.5]));
    }

    #[test]
    fn fan_flattens_into_user_attrs() {
        let config = StudyConfig::new("s")
            .with_directions([Direction::Maximize])
            .unwrap();
        let mut t = trial(0, 9);
        t.state = TrialState::Complete;
        t.values = Some(vec![383.0]); // the aggregate the sampler ranks
        t.constraints = vec![0.5];

        let mut first = ReplicateResult::new(0, 111, vec![380.0]);
        first.constraints = vec![-1.0];
        let mut second = ReplicateResult::new(1, 222, vec![386.0]);
        second.constraints = vec![0.5];
        let mut fan = ReplicateFan::new_with_tune(vec![first, second]);
        fan.test = vec![ReplicateResult::new(0, 999, vec![370.0])];

        let create = lines(&config, &[ExportTrial::new(&t, Some(&fan))])
            .pop()
            .unwrap();
        // The trial value is the aggregate, not a per-seed value.
        assert_eq!(create["value"], 383.0);
        let tune = create["user_attrs"]["atune:tune_replicates"]
            .as_array()
            .unwrap();
        assert_eq!(tune.len(), 2);
        assert_eq!(tune[0]["seed"], "111");
        assert_eq!(tune[0]["values"], serde_json::json!([380.0]));
        assert_eq!(
            create["user_attrs"]["atune:test_replicates"][0]["seed"],
            "999"
        );
        assert_eq!(
            create["system_attrs"]["constraints"],
            serde_json::json!([0.5])
        );
        assert_eq!(
            tune[1]["constraints"],
            serde_json::json!([0.5]),
            "per-seed constraint evidence must remain in the exported fan"
        );
    }

    #[test]
    fn trials_receive_numbers_in_order() {
        let config = StudyConfig::new("s")
            .with_directions([Direction::Minimize])
            .unwrap();
        let a = trial(0, 100);
        let b = trial(1, 101);
        let ops = lines(
            &config,
            &[ExportTrial::new(&a, None), ExportTrial::new(&b, None)],
        );
        let creates: Vec<&Value> = ops.iter().filter(|op| op["op_code"] == 4).collect();
        assert_eq!(creates.len(), 2);
        assert_eq!(creates[0]["user_attrs"]["atune:trial_id"], "100");
        assert_eq!(creates[1]["user_attrs"]["atune:trial_id"], "101");
    }

    #[test]
    fn user_attrs_round_trip_through_journal_json_without_colliding_with_provenance() {
        let config = StudyConfig::new("s")
            .with_directions([Direction::Minimize])
            .unwrap();
        let mut study_attrs = UserAttrs::new();
        study_attrs.insert(
            "dataset".into(),
            serde_json::json!({"sha": "abc", "folds": [1, 2, 3]}),
        );
        let mut t = trial(0, 100);
        t.user_attrs.insert(
            "note".into(),
            serde_json::json!([true, null, 9_223_372_036_854_775_808_u64]),
        );

        let mut buf = Vec::new();
        write_journal_with_attrs(
            &mut buf,
            &config,
            &study_attrs,
            &[ExportTrial::new(&t, None)],
        )
        .unwrap();
        let ops = String::from_utf8(buf)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str::<Value>(line).unwrap())
            .collect::<Vec<_>>();

        let dataset = ops
            .iter()
            .find_map(|op| op["user_attr"].get("dataset"))
            .unwrap();
        assert_eq!(dataset, &study_attrs["dataset"]);
        assert_eq!(
            ops.last().unwrap()["user_attrs"]["note"],
            t.user_attrs["note"]
        );
        assert_eq!(ops.last().unwrap()["user_attrs"]["atune:trial_id"], "100");
    }

    #[test]
    fn export_rejects_user_attrs_in_the_reserved_atune_namespace() {
        let config = StudyConfig::new("s");
        let mut study_attrs = UserAttrs::new();
        study_attrs.insert("atune:seed".into(), serde_json::json!("spoofed"));

        let error = write_journal_with_attrs(Vec::new(), &config, &study_attrs, &[]).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::InvalidInput);

        let mut t = trial(0, 1);
        t.user_attrs
            .insert("atune:error".into(), serde_json::json!("spoofed"));
        let error = write_journal_with_attrs(
            Vec::new(),
            &config,
            &UserAttrs::new(),
            &[ExportTrial::new(&t, None)],
        )
        .unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::InvalidInput);
    }

    /// Trials crossing every branch of the export's state, value, param,
    /// choice and intermediate conversions, for a single- (`multi = false`)
    /// or two-objective study. Shared with the RDB export's pin.
    pub(super) fn conversion_fixture(multi: bool) -> (StudyConfig, Vec<FrozenTrial>) {
        let directions = if multi {
            vec![Direction::Minimize, Direction::Maximize]
        } else {
            vec![Direction::Maximize]
        };
        let config = StudyConfig::new("pin")
            .with_seed(11)
            .with_directions(directions)
            .unwrap();
        let objective = |single: f64| {
            if multi {
                vec![single, -single]
            } else {
                vec![single]
            }
        };
        let finished = |state: TrialState, number: u64| {
            let mut t = trial(number, 100 + number);
            t.state = state;
            t.finished_at_millis = Some(1_609_459_260_000 + number);
            t
        };

        // Complete: every distribution kind, typed choices, two dropped params
        // (no distribution; a kind the distribution disagrees with) and an
        // empty intermediate the export skips.
        let mut complete = finished(TrialState::Complete, 0);
        complete.params.insert("lr", ParamValue::F64(0.001));
        complete.params.insert("units", ParamValue::I64(128));
        complete.params.insert("width", ParamValue::Cat(1));
        complete.params.insert("norm", ParamValue::Bool(true));
        complete.params.insert("orphan", ParamValue::F64(0.5));
        complete.params.insert("mismatch", ParamValue::I64(3));
        complete.distributions = fixture_distributions();
        complete.values = Some(objective(0.25));
        complete.constraints = vec![0.5, -1.0];
        complete.intermediates = vec![(10, objective(0.8)), (15, Vec::new()), (20, objective(0.5))];

        // Pruned without values: the last intermediate is its value.
        let mut pruned = finished(TrialState::Pruned, 1);
        pruned.intermediates = vec![(5, objective(0.9)), (6, objective(0.7))];
        // Pruned with values: the values win.
        let mut pruned_values = finished(TrialState::Pruned, 2);
        pruned_values.values = Some(objective(0.6));
        pruned_values.intermediates = vec![(5, objective(0.65))];
        // NaN objectives degrade to FAIL, complete and pruned.
        let mut nan = finished(TrialState::Complete, 3);
        nan.values = Some(objective(f64::NAN));
        let mut nan_pruned = finished(TrialState::Pruned, 4);
        nan_pruned.intermediates = vec![(1, objective(f64::NAN))];
        // Failed, with its error.
        let mut failed = finished(TrialState::Failed, 5);
        failed.error = Some("boom".into());
        // Unfinished states; a paused trial exports as RUNNING.
        let mut running = trial(6, 106);
        running.state = TrialState::Running;
        running.intermediates = vec![(3, objective(f64::INFINITY))];
        let mut waiting = trial(7, 107);
        waiting.state = TrialState::Waiting;
        let mut paused = trial(8, 108);
        paused.state = TrialState::Paused;
        paused.intermediates = vec![(4, objective(f64::NEG_INFINITY))];
        // Non-finite objectives that stay COMPLETE.
        let mut infinite = finished(TrialState::Complete, 9);
        infinite.values = Some(vec![f64::INFINITY; config.directions().len()]);
        infinite.values.as_mut().unwrap()[0] = f64::NEG_INFINITY;
        // A complete trial with no values, and one carrying more values than
        // the study has objectives.
        let empty = finished(TrialState::Complete, 10);
        let mut wide = finished(TrialState::Complete, 11);
        wide.values = Some(vec![1.0, 2.0, 3.0]);
        // Created at the epoch, unfinished timestamp on a finished trial.
        let mut epoch =
            FrozenTrial::new(TrialId::new(112), TrialNumber::new(12), StudyId::new(0), 0);
        epoch.state = TrialState::Complete;
        epoch.values = Some(objective(1.0));

        let trials = vec![
            complete,
            pruned,
            pruned_values,
            nan,
            nan_pruned,
            failed,
            running,
            waiting,
            paused,
            infinite,
            empty,
            wide,
            epoch,
        ];
        (config, trials)
    }

    /// The complete fixture trial's distributions: every kind, typed choices,
    /// and one (`mismatch`) whose kind its param disagrees with.
    fn fixture_distributions() -> BTreeMap<String, Distribution> {
        use atune_core::space::CatChoiceValue;
        [
            (
                "lr",
                Distribution::try_new_with_log_float(1e-5, 1e-1).unwrap(),
            ),
            ("units", Distribution::try_new_with_int(1, 512).unwrap()),
            (
                "width",
                Distribution::new_with_categorical_choices(
                    CatChoices::try_new_with_typed_choices([
                        ("32", CatChoiceValue::I64(32)),
                        ("0.5", CatChoiceValue::F64(0.5)),
                        ("on", CatChoiceValue::Bool(true)),
                        ("s", CatChoiceValue::String("s".to_owned())),
                    ])
                    .unwrap(),
                ),
            ),
            ("norm", Distribution::Bool),
            (
                "mismatch",
                Distribution::try_new_with_float(0.0, 1.0).unwrap(),
            ),
        ]
        .into_iter()
        .map(|(name, dist)| (name.to_owned(), dist))
        .collect()
    }

    /// The journal export of [`conversion_fixture`], byte for byte.
    fn conversion_journal(multi: bool) -> String {
        let (config, trials) = conversion_fixture(multi);
        let exports: Vec<_> = trials.iter().map(|t| ExportTrial::new(t, None)).collect();
        let mut buf = Vec::new();
        write_journal(&mut buf, &config, &exports).unwrap();
        String::from_utf8(buf).unwrap()
    }

    #[test]
    fn single_objective_conversions_export_byte_for_byte() {
        assert_eq!(
            conversion_journal(false),
            concat!(
                r##"{"op_code":0,"worker_id":"atune-export","study_name":"pin","directions":[2]}"##,
                "\n",
                r##"{"op_code":2,"worker_id":"atune-export","study_id":0,"user_attr":{"atune:exported_by":"atune optuna-compat"}}"##,
                "\n",
                r##"{"op_code":2,"worker_id":"atune-export","study_id":0,"user_attr":{"atune:seed":"11"}}"##,
                "\n",
                r##"{"op_code":2,"worker_id":"atune-export","study_id":0,"user_attr":{"atune:resource_unit":"steps"}}"##,
                "\n",
                r##"{"op_code":4,"worker_id":"atune-export","study_id":0,"datetime_start":"2021-01-01T00:00:00.000000+00:00","state":1,"value":0.25,"values":null,"datetime_complete":"2021-01-01T00:01:00.000000+00:00","distributions":{"lr":"{\"name\":\"FloatDistribution\",\"attributes\":{\"low\":0.00001,\"high\":0.1,\"log\":true,\"step\":null}}","norm":"{\"name\":\"CategoricalDistribution\",\"attributes\":{\"choices\":[false,true]}}","units":"{\"name\":\"IntDistribution\",\"attributes\":{\"low\":1,\"high\":512,\"log\":false,\"step\":1}}","width":"{\"name\":\"CategoricalDistribution\",\"attributes\":{\"choices\":[32,0.5,true,\"s\"]}}"},"params":{"lr":0.001,"norm":1.0,"units":128.0,"width":1.0},"user_attrs":{"atune:trial_id":"100"},"system_attrs":{"constraints":[0.5,-1.0]},"intermediate_values":{"10":0.8,"20":0.5}}"##,
                "\n",
                r##"{"op_code":4,"worker_id":"atune-export","study_id":0,"datetime_start":"2021-01-01T00:00:00.000000+00:00","state":2,"value":0.7,"values":null,"datetime_complete":"2021-01-01T00:01:00.001000+00:00","distributions":{},"params":{},"user_attrs":{"atune:trial_id":"101"},"system_attrs":{},"intermediate_values":{"5":0.9,"6":0.7}}"##,
                "\n",
                r##"{"op_code":4,"worker_id":"atune-export","study_id":0,"datetime_start":"2021-01-01T00:00:00.000000+00:00","state":2,"value":0.6,"values":null,"datetime_complete":"2021-01-01T00:01:00.002000+00:00","distributions":{},"params":{},"user_attrs":{"atune:trial_id":"102"},"system_attrs":{},"intermediate_values":{"5":0.65}}"##,
                "\n",
                r##"{"op_code":4,"worker_id":"atune-export","study_id":0,"datetime_start":"2021-01-01T00:00:00.000000+00:00","state":3,"value":null,"values":null,"datetime_complete":"2021-01-01T00:01:00.003000+00:00","distributions":{},"params":{},"user_attrs":{"atune:trial_id":"103","atune:original_state":"complete","atune:objective_not_finite":true},"system_attrs":{},"intermediate_values":{}}"##,
                "\n",
                r##"{"op_code":4,"worker_id":"atune-export","study_id":0,"datetime_start":"2021-01-01T00:00:00.000000+00:00","state":3,"value":null,"values":null,"datetime_complete":"2021-01-01T00:01:00.004000+00:00","distributions":{},"params":{},"user_attrs":{"atune:trial_id":"104","atune:original_state":"pruned","atune:objective_not_finite":true},"system_attrs":{},"intermediate_values":{"1":NaN}}"##,
                "\n",
                r##"{"op_code":4,"worker_id":"atune-export","study_id":0,"datetime_start":"2021-01-01T00:00:00.000000+00:00","state":3,"value":null,"values":null,"datetime_complete":"2021-01-01T00:01:00.005000+00:00","distributions":{},"params":{},"user_attrs":{"atune:trial_id":"105","atune:error":"boom"},"system_attrs":{},"intermediate_values":{}}"##,
                "\n",
                r##"{"op_code":4,"worker_id":"atune-export","study_id":0,"datetime_start":"2021-01-01T00:00:00.000000+00:00","state":0,"value":null,"values":null,"distributions":{},"params":{},"user_attrs":{"atune:trial_id":"106"},"system_attrs":{},"intermediate_values":{"3":Infinity}}"##,
                "\n",
                r##"{"op_code":4,"worker_id":"atune-export","study_id":0,"datetime_start":"2021-01-01T00:00:00.000000+00:00","state":4,"value":null,"values":null,"distributions":{},"params":{},"user_attrs":{"atune:trial_id":"107"},"system_attrs":{},"intermediate_values":{}}"##,
                "\n",
                r##"{"op_code":4,"worker_id":"atune-export","study_id":0,"datetime_start":"2021-01-01T00:00:00.000000+00:00","state":0,"value":null,"values":null,"distributions":{},"params":{},"user_attrs":{"atune:trial_id":"108"},"system_attrs":{},"intermediate_values":{"4":-Infinity}}"##,
                "\n",
                r##"{"op_code":4,"worker_id":"atune-export","study_id":0,"datetime_start":"2021-01-01T00:00:00.000000+00:00","state":1,"value":-Infinity,"values":null,"datetime_complete":"2021-01-01T00:01:00.009000+00:00","distributions":{},"params":{},"user_attrs":{"atune:trial_id":"109"},"system_attrs":{},"intermediate_values":{}}"##,
                "\n",
                r##"{"op_code":4,"worker_id":"atune-export","study_id":0,"datetime_start":"2021-01-01T00:00:00.000000+00:00","state":1,"value":null,"values":null,"datetime_complete":"2021-01-01T00:01:00.010000+00:00","distributions":{},"params":{},"user_attrs":{"atune:trial_id":"110"},"system_attrs":{},"intermediate_values":{}}"##,
                "\n",
                r##"{"op_code":4,"worker_id":"atune-export","study_id":0,"datetime_start":"2021-01-01T00:00:00.000000+00:00","state":1,"value":null,"values":[1.0,2.0,3.0],"datetime_complete":"2021-01-01T00:01:00.011000+00:00","distributions":{},"params":{},"user_attrs":{"atune:trial_id":"111"},"system_attrs":{},"intermediate_values":{}}"##,
                "\n",
                r##"{"op_code":4,"worker_id":"atune-export","study_id":0,"datetime_start":"1970-01-01T00:00:00.000000+00:00","state":1,"value":1.0,"values":null,"distributions":{},"params":{},"user_attrs":{"atune:trial_id":"112"},"system_attrs":{},"intermediate_values":{}}"##,
                "\n",
            )
        );
    }

    #[test]
    fn multi_objective_conversions_export_byte_for_byte() {
        assert_eq!(
            conversion_journal(true),
            concat!(
                r##"{"op_code":0,"worker_id":"atune-export","study_name":"pin","directions":[1,2]}"##,
                "\n",
                r##"{"op_code":2,"worker_id":"atune-export","study_id":0,"user_attr":{"atune:exported_by":"atune optuna-compat"}}"##,
                "\n",
                r##"{"op_code":2,"worker_id":"atune-export","study_id":0,"user_attr":{"atune:seed":"11"}}"##,
                "\n",
                r##"{"op_code":2,"worker_id":"atune-export","study_id":0,"user_attr":{"atune:resource_unit":"steps"}}"##,
                "\n",
                r##"{"op_code":4,"worker_id":"atune-export","study_id":0,"datetime_start":"2021-01-01T00:00:00.000000+00:00","state":1,"value":null,"values":[0.25,-0.25],"datetime_complete":"2021-01-01T00:01:00.000000+00:00","distributions":{"lr":"{\"name\":\"FloatDistribution\",\"attributes\":{\"low\":0.00001,\"high\":0.1,\"log\":true,\"step\":null}}","norm":"{\"name\":\"CategoricalDistribution\",\"attributes\":{\"choices\":[false,true]}}","units":"{\"name\":\"IntDistribution\",\"attributes\":{\"low\":1,\"high\":512,\"log\":false,\"step\":1}}","width":"{\"name\":\"CategoricalDistribution\",\"attributes\":{\"choices\":[32,0.5,true,\"s\"]}}"},"params":{"lr":0.001,"norm":1.0,"units":128.0,"width":1.0},"user_attrs":{"atune:trial_id":"100"},"system_attrs":{"constraints":[0.5,-1.0]},"intermediate_values":{"10":0.8,"20":0.5}}"##,
                "\n",
                r##"{"op_code":4,"worker_id":"atune-export","study_id":0,"datetime_start":"2021-01-01T00:00:00.000000+00:00","state":2,"value":null,"values":[0.7,-0.7],"datetime_complete":"2021-01-01T00:01:00.001000+00:00","distributions":{},"params":{},"user_attrs":{"atune:trial_id":"101"},"system_attrs":{},"intermediate_values":{"5":0.9,"6":0.7}}"##,
                "\n",
                r##"{"op_code":4,"worker_id":"atune-export","study_id":0,"datetime_start":"2021-01-01T00:00:00.000000+00:00","state":2,"value":null,"values":[0.6,-0.6],"datetime_complete":"2021-01-01T00:01:00.002000+00:00","distributions":{},"params":{},"user_attrs":{"atune:trial_id":"102"},"system_attrs":{},"intermediate_values":{"5":0.65}}"##,
                "\n",
                r##"{"op_code":4,"worker_id":"atune-export","study_id":0,"datetime_start":"2021-01-01T00:00:00.000000+00:00","state":3,"value":null,"values":null,"datetime_complete":"2021-01-01T00:01:00.003000+00:00","distributions":{},"params":{},"user_attrs":{"atune:trial_id":"103","atune:original_state":"complete","atune:objective_not_finite":true},"system_attrs":{},"intermediate_values":{}}"##,
                "\n",
                r##"{"op_code":4,"worker_id":"atune-export","study_id":0,"datetime_start":"2021-01-01T00:00:00.000000+00:00","state":3,"value":null,"values":null,"datetime_complete":"2021-01-01T00:01:00.004000+00:00","distributions":{},"params":{},"user_attrs":{"atune:trial_id":"104","atune:original_state":"pruned","atune:objective_not_finite":true},"system_attrs":{},"intermediate_values":{"1":NaN}}"##,
                "\n",
                r##"{"op_code":4,"worker_id":"atune-export","study_id":0,"datetime_start":"2021-01-01T00:00:00.000000+00:00","state":3,"value":null,"values":null,"datetime_complete":"2021-01-01T00:01:00.005000+00:00","distributions":{},"params":{},"user_attrs":{"atune:trial_id":"105","atune:error":"boom"},"system_attrs":{},"intermediate_values":{}}"##,
                "\n",
                r##"{"op_code":4,"worker_id":"atune-export","study_id":0,"datetime_start":"2021-01-01T00:00:00.000000+00:00","state":0,"value":null,"values":null,"distributions":{},"params":{},"user_attrs":{"atune:trial_id":"106"},"system_attrs":{},"intermediate_values":{"3":Infinity}}"##,
                "\n",
                r##"{"op_code":4,"worker_id":"atune-export","study_id":0,"datetime_start":"2021-01-01T00:00:00.000000+00:00","state":4,"value":null,"values":null,"distributions":{},"params":{},"user_attrs":{"atune:trial_id":"107"},"system_attrs":{},"intermediate_values":{}}"##,
                "\n",
                r##"{"op_code":4,"worker_id":"atune-export","study_id":0,"datetime_start":"2021-01-01T00:00:00.000000+00:00","state":0,"value":null,"values":null,"distributions":{},"params":{},"user_attrs":{"atune:trial_id":"108"},"system_attrs":{},"intermediate_values":{"4":-Infinity}}"##,
                "\n",
                r##"{"op_code":4,"worker_id":"atune-export","study_id":0,"datetime_start":"2021-01-01T00:00:00.000000+00:00","state":1,"value":null,"values":[-Infinity,Infinity],"datetime_complete":"2021-01-01T00:01:00.009000+00:00","distributions":{},"params":{},"user_attrs":{"atune:trial_id":"109"},"system_attrs":{},"intermediate_values":{}}"##,
                "\n",
                r##"{"op_code":4,"worker_id":"atune-export","study_id":0,"datetime_start":"2021-01-01T00:00:00.000000+00:00","state":1,"value":null,"values":null,"datetime_complete":"2021-01-01T00:01:00.010000+00:00","distributions":{},"params":{},"user_attrs":{"atune:trial_id":"110"},"system_attrs":{},"intermediate_values":{}}"##,
                "\n",
                r##"{"op_code":4,"worker_id":"atune-export","study_id":0,"datetime_start":"2021-01-01T00:00:00.000000+00:00","state":1,"value":null,"values":[1.0,2.0,3.0],"datetime_complete":"2021-01-01T00:01:00.011000+00:00","distributions":{},"params":{},"user_attrs":{"atune:trial_id":"111"},"system_attrs":{},"intermediate_values":{}}"##,
                "\n",
                r##"{"op_code":4,"worker_id":"atune-export","study_id":0,"datetime_start":"1970-01-01T00:00:00.000000+00:00","state":1,"value":null,"values":[1.0,-1.0],"distributions":{},"params":{},"user_attrs":{"atune:trial_id":"112"},"system_attrs":{},"intermediate_values":{}}"##,
                "\n",
            )
        );
    }
}
