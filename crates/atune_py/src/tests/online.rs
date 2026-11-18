//! Python online-tuner parity and validation.

use atune_facade::online::{Mabc, OnlineTuner, PbtLite, Policy};
use atune_facade::study::Direction;
use pyo3::prelude::{Bound, PyAny, PyAnyMethods, Python};

use super::support;
use pyo3::types::PyBytes;

#[test]
fn online_tuners_match_rust_and_restore_the_next_choice() {
    crate::init_python();
    Python::attach(|py| {
        let module = support::run(
            py,
            c"online_parity",
            c"
import atune
clusters = {'learning_rate': [0.01, 0.02, 0.04], 'batch_size': [16.0, 32.0]}
returns = [1.0, -0.25, 0.75, 0.5, 1.25]
cases = [
    (atune.Mabc(window=4, exploration=0.75), 'maximize'),
    (atune.PbtLite(period=2, down=0.7, up=1.3), 'minimize'),
]
results = []
for policy, direction in cases:
    tuner = atune.OnlineTuner(clusters, direction=direction, seed=91,
                              policy=policy, flush_every=2)
    choices = []
    for value in returns:
        choices.append(list(tuner.suggest().items()))
        tuner.observe(value)
    snapshot = tuner.snapshot()
    restored = atune.OnlineTuner(clusters, policy=policy)
    restored.restore(snapshot)
    restored_state = (restored.rounds, restored.direction, restored.snapshot())
    results.append((choices, tuner.rounds, tuner.clusters, tuner.direction,
                    tuner.is_flush_boundary, snapshot, restored.suggest(), restored_state))
",
        );

        let returns = [1.0, -0.25, 0.75, 0.5, 1.25];
        let cluster_values = [
            ("learning_rate", vec![0.01, 0.02, 0.04]),
            ("batch_size", vec![16.0, 32.0]),
        ];
        let policies: [(Policy, Direction); 2] = [
            (
                Mabc::new_with_ucb(4).exploration(0.75).into(),
                Direction::Maximize,
            ),
            (
                PbtLite::new(2).factors(0.7, 1.3).into(),
                Direction::Minimize,
            ),
        ];
        let results = module.getattr("results").unwrap();
        for (case_index, (policy, direction)) in policies.into_iter().enumerate() {
            let rust = OnlineTuner::builder()
                .cluster(cluster_values[0].0, &cluster_values[0].1)
                .cluster(cluster_values[1].0, &cluster_values[1].1)
                .policy(policy)
                .direction(direction)
                .seed(91)
                .flush_every(2)
                .build()
                .unwrap();
            assert_case_matches(
                &results.get_item(case_index).unwrap(),
                rust,
                direction,
                &returns,
            );
        }
    });
}

/// Replays `returns` through `rust` and checks one Python case against it:
/// every round's choice bit for bit, the counters, and the progress, settings
/// and first choice of a default-built tuner restored from the case's
/// snapshot.
fn assert_case_matches(
    case: &Bound<'_, PyAny>,
    mut rust: OnlineTuner,
    direction: Direction,
    returns: &[f64],
) {
    let choices = case.get_item(0).unwrap();
    assert_eq!(choices.len().unwrap(), returns.len());
    for (round, round_return) in returns.iter().enumerate() {
        let expected = rust.suggest();
        let actual = choices
            .get_item(round)
            .unwrap()
            .extract::<Vec<(String, f64)>>()
            .unwrap();
        let expected: Vec<_> = expected
            .iter()
            .map(|(name, value)| (name.to_owned(), value))
            .collect();
        assert_eq!(actual.len(), expected.len());
        for ((actual_name, actual_value), (expected_name, expected_value)) in
            actual.iter().zip(&expected)
        {
            assert_eq!(actual_name, expected_name);
            assert_eq!(actual_value.to_bits(), expected_value.to_bits());
        }
        rust.observe(*round_return);
    }
    assert_eq!(
        case.get_item(1).unwrap().extract::<u64>().unwrap(),
        rust.rounds()
    );
    assert_eq!(
        case.get_item(2).unwrap().extract::<usize>().unwrap(),
        rust.clusters()
    );
    let py_direction = case.get_item(3).unwrap();
    assert_eq!(
        py_direction.extract::<String>().unwrap(),
        direction.as_str()
    );
    assert_eq!(
        case.get_item(4).unwrap().extract::<bool>().unwrap(),
        rust.is_flush_boundary()
    );
    // Restoring and snapshotting again round-trips every setting, the flush
    // interval and seed included, over the defaults the tuner was built with.
    let (rounds, restored_direction, resnapshot) = case
        .get_item(7)
        .unwrap()
        .extract::<(u64, String, Vec<u8>)>()
        .unwrap();
    assert_eq!(rounds, rust.rounds());
    assert_eq!(restored_direction, direction.as_str());
    assert_eq!(
        resnapshot,
        case.get_item(5).unwrap().extract::<Vec<u8>>().unwrap()
    );
    let expected = rust.suggest();
    let restored = case.get_item(6).unwrap();
    for (name, value) in &expected {
        assert_eq!(
            restored
                .get_item(name)
                .unwrap()
                .extract::<f64>()
                .unwrap()
                .to_bits(),
            value.to_bits()
        );
    }
    let snapshot = case.get_item(5).unwrap();
    assert!(snapshot.is_instance_of::<PyBytes>());
}

#[test]
fn online_tuner_invalid_inputs_raise_atune_error() {
    crate::init_python();
    Python::attach(|py| {
        support::run(
            py,
            c"online_validation",
            c"
import atune
def invalid(call, text):
    try:
        call()
    except atune.AtuneError as error:
        assert text in str(error), str(error)
    else:
        raise AssertionError('expected AtuneError')
invalid(lambda: atune.OnlineTuner({}), 'at least one cluster')
invalid(lambda: atune.OnlineTuner({'x': []}), 'needs at least one value')
invalid(lambda: atune.OnlineTuner({'x': [float('nan')]}), 'non-finite')
invalid(lambda: atune.OnlineTuner({'x': [1.0]}, policy=atune.Mabc(window=0)), 'window')
invalid(lambda: atune.OnlineTuner({'x': [1.0]}, policy=atune.PbtLite(period=0)), 'period')
invalid(lambda: atune.OnlineTuner({'x': [1.0]}, direction='typo'), 'unknown direction')
invalid(lambda: atune.OnlineTuner({'x': [1.0]}, policy=object()), 'policy must be')
invalid(lambda: atune.OnlineTuner({'x': [0.0]}, policy=atune.PbtLite(1)), 'starts at exactly 0.0')
",
        );
    });
}
