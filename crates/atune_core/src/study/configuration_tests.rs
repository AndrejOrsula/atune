#[cfg(test)]
#[allow(clippy::float_cmp, reason = "tests compare exact constants")]
mod tests {
    use crate::error::Error;
    use crate::seed_protocol::{Aggregate, SeedProtocol};
    use crate::space::{Distribution, ParamSpec, SpaceSchema};
    use crate::study::{Budget, Direction, ResourceUnit, StudyConfig};

    #[test]
    fn direction_spellings_are_stable() {
        for (direction, text) in [
            (Direction::Minimize, "minimize"),
            (Direction::Maximize, "maximize"),
        ] {
            assert_eq!(direction.as_str(), text);
            assert_eq!(direction.to_string(), text);
        }
    }

    #[test]
    fn direction_comparisons_are_nan_safe() {
        assert!(Direction::Minimize.is_better(1.0, 2.0));
        assert!(!Direction::Minimize.is_better(2.0, 1.0));
        assert!(
            !Direction::Minimize.is_better(1.0, 1.0),
            "ties are not better"
        );
        assert!(Direction::Maximize.is_better(2.0, 1.0));
        assert!(!Direction::Maximize.is_better(f64::NAN, 1.0));
        assert!(!Direction::Maximize.is_better(1.0, f64::NAN));
        assert_eq!(Direction::Minimize.worst_value(), f64::INFINITY);
        assert_eq!(Direction::Maximize.worst_value(), f64::NEG_INFINITY);
    }

    #[test]
    fn resource_units_carry_a_label() {
        assert_eq!(ResourceUnit::default(), ResourceUnit::Steps);
        assert_eq!(ResourceUnit::Steps.label(), "steps");
        assert_eq!(ResourceUnit::Walltime.label(), "walltime_ms");
        assert_eq!(ResourceUnit::Custom("epochs".into()).label(), "epochs");
    }

    #[test]
    fn budgets_are_unbounded_until_set() {
        assert!(Budget::default().is_unbounded());
        assert!(!Budget::default().is_exhausted(u64::MAX, u64::MAX, u64::MAX));

        let budget = Budget::new_with_trials(10)
            .with_fidelity_units(1_000)
            .with_deadline_millis(5_000);
        assert!(!budget.is_unbounded());
        assert!(!budget.is_exhausted(9, 999, 4_999));
        assert!(budget.is_exhausted(10, 0, 0), "trial limit");
        assert!(budget.is_exhausted(0, 1_000, 0), "fidelity limit");
        assert!(budget.is_exhausted(0, 0, 5_000), "deadline");
    }

    #[test]
    fn config_defaults_are_single_objective_minimizing() {
        let cfg = StudyConfig::new("s");
        assert_eq!(cfg.name(), "s");
        assert_eq!(cfg.directions(), [Direction::Minimize]);
        assert_eq!(cfg.seed(), 0);
        assert_eq!(cfg.space(), None);
        assert_eq!(cfg.resource_unit(), &ResourceUnit::Steps);
        assert_eq!(cfg.metric_names(), None);
        assert!(!cfg.is_multi_objective());
    }

    #[test]
    fn config_builder_validates() {
        let space = SpaceSchema::try_new([ParamSpec::try_new(
            "x",
            Distribution::try_new_with_float(0.0, 1.0).unwrap(),
        )
        .unwrap()])
        .unwrap();
        let cfg = StudyConfig::new("s")
            .with_seed(7)
            .with_space(space.clone())
            .with_resource_unit(ResourceUnit::Episodes)
            .with_directions([Direction::Minimize, Direction::Maximize])
            .unwrap()
            .with_metric_names(["loss", "reward"])
            .unwrap();
        assert_eq!(cfg.seed(), 7);
        assert_eq!(cfg.space(), Some(&space));
        assert!(cfg.is_multi_objective());
        assert_eq!(cfg.metric_names().unwrap().len(), 2);

        assert!(matches!(
            StudyConfig::new("s").with_directions([]),
            Err(Error::InvalidSpace(_))
        ));
        assert!(matches!(
            StudyConfig::new("s").with_metric_names(["a", "b"]),
            Err(Error::InvalidSpace(_))
        ));
    }

    #[test]
    fn config_serde_round_trips_and_validates() {
        let cfg = StudyConfig::new("s")
            .with_seed(3)
            .with_directions([Direction::Maximize])
            .unwrap();
        let json = serde_json::to_string(&cfg).unwrap();
        let back: StudyConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(back, cfg);

        let bad = r#"{"name":"s","directions":[],"seed":0,"resource_unit":"Steps","space":null,"metric_names":null}"#;
        serde_json::from_str::<StudyConfig>(bad)
            .expect_err("study config without objective directions is invalid");
    }

    /// A non-finite `MeanMinusStd` risk-aversion λ is rejected by `validate`, so
    /// every backend refuses it identically and it never reaches the wire as a
    /// JSON `null` (FIX B). A finite λ is unaffected.
    #[test]
    fn a_non_finite_risk_aversion_lambda_is_rejected() {
        let good = StudyConfig::new("s")
            .with_seed_protocol(SeedProtocol::new().with_aggregate(Aggregate::MeanMinusStd(0.5)));
        good.validate().expect("a finite λ is valid");

        for lambda in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let bad = StudyConfig::new("s").with_seed_protocol(
                SeedProtocol::new().with_aggregate(Aggregate::MeanMinusStd(lambda)),
            );
            assert!(
                matches!(bad.validate(), Err(Error::InvalidSpace(_))),
                "a non-finite λ ({lambda}) must be InvalidSpace"
            );
        }
    }

    /// Above the cap the tune and test replicate streams stop being disjoint,
    /// so a configuration could be *tested* on a seed it was *tuned* on — the
    /// one thing the two-stream split exists to prevent. Configuration is
    /// where that has to fail, because by sampling time the seed is already
    /// wrong and nothing downstream can tell.
    #[test]
    fn a_fan_wider_than_the_cap_is_rejected_before_it_can_alias_a_seed() {
        use crate::seed_protocol::MAX_FAN_WIDTH;

        let widest = StudyConfig::new("s").with_seed_protocol(
            SeedProtocol::new()
                .with_tune_seeds(MAX_FAN_WIDTH)
                .with_test_seeds(MAX_FAN_WIDTH),
        );
        widest.validate().expect("the cap itself is legal");

        for protocol in [
            SeedProtocol::new().with_tune_seeds(MAX_FAN_WIDTH + 1),
            SeedProtocol::new().with_test_seeds(MAX_FAN_WIDTH + 1),
            SeedProtocol::new().with_tune_seeds(u32::MAX),
        ] {
            let cfg = StudyConfig::new("s").with_seed_protocol(protocol);
            assert!(
                matches!(cfg.validate(), Err(Error::InvalidSpace(_))),
                "a fan of {}/{} must be rejected",
                protocol.tune_seeds(),
                protocol.test_seeds()
            );
        }
    }

    #[test]
    fn config_carries_the_default_seed_protocol() {
        let cfg = StudyConfig::new("s");
        assert_eq!(cfg.seed_protocol(), SeedProtocol::new());
        assert!(!cfg.seed_protocol().fans());
    }

    /// A non-default protocol round-trips through serde, and the default protocol
    /// serializes to *nothing* — so a fan-free study's bytes are unchanged and
    /// the saved journal bytes remain unchanged.
    #[test]
    fn seed_protocol_persists_and_the_default_is_omitted() {
        // The default protocol adds no `seed_protocol` key to the JSON.
        let plain = StudyConfig::new("s");
        let plain_json = serde_json::to_string(&plain).unwrap();
        assert!(
            !plain_json.contains("seed_protocol"),
            "the default protocol must not appear on disk: {plain_json}"
        );

        // A non-default protocol is written in full and read back verbatim.
        let protocol = SeedProtocol::new()
            .with_tune_seeds(3)
            .with_test_seeds(2)
            .with_aggregate(Aggregate::Iqm);
        let cfg = StudyConfig::new("s").with_seed_protocol(protocol);
        let json = serde_json::to_string(&cfg).unwrap();
        assert!(
            json.contains("seed_protocol"),
            "a non-default protocol must be serialized: {json}"
        );
        let back: StudyConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(back, cfg);
        assert_eq!(back.seed_protocol(), protocol);
    }

    /// A config written before the field existed (no `seed_protocol` key) reads
    /// back as the single-seed default — the fan-free behaviour.
    #[test]
    fn a_config_without_a_protocol_reads_as_single_seed() {
        let legacy = r#"{"name":"s","directions":["Minimize"],"seed":7,"space":null,"resource_unit":"Steps","metric_names":null}"#;
        let cfg: StudyConfig = serde_json::from_str(legacy).unwrap();
        assert_eq!(cfg.seed(), 7);
        assert_eq!(cfg.seed_protocol(), SeedProtocol::new());
        assert!(!cfg.seed_protocol().fans());
    }
}
