//! The storage-free in-run population controllers.

use pyo3::prelude::{Bound, PyAny, PyAnyMethods, Python};

use super::support;
use crate::dto;
use atune_facade::pb2::{Best, Ipbt, Round};
use atune_facade::space::{Assignment, SpaceSchema};
use std::ffi::CStr;

#[test]
fn population_bindings_validate_construction_and_restore() {
    crate::init_python();
    Python::attach(|py| {
        support::run(
            py,
            c"population_validation",
            c"
import atune
import atune.pb2
import json
space = {'x': {'kind': 'float', 'low': 0.01, 'high': 1.0, 'log': True},
         'k': {'kind': 'int', 'low': 2, 'high': 8, 'step': 2}}
def invalid(call, text):
    try:
        call()
    except atune.AtuneError as error:
        assert text in str(error), str(error)
    else:
        raise AssertionError('expected AtuneError')
invalid(lambda: atune.pb2.InRunPopulation(space, 1), 'members')
invalid(lambda: atune.pb2.InRunPopulation(space, 4, explore='typo'), 'explore=')
invalid(lambda: atune.pb2.InRunPopulation(space, 4, direction='typo'), 'direction')
invalid(lambda: atune.pb2.InRunPopulation(space, 4, quantile=0), 'quantile')
invalid(lambda: atune.pb2.InRunPopulation(space, 4, trust_region=0), 'trust_region')
invalid(lambda: atune.pb2.InRunPopulation({}, 4), 'axes')
invalid(lambda: atune.pb2.InRunPopulation({'b': {'kind': 'bool'}}, 4), 'Float or Int')
invalid(lambda: atune.pb2.InRunPopulation(space, 4, initial={4: {'x': 0.2, 'k': 4}}), 'member')
invalid(lambda: atune.pb2.InRunPopulation(space, 4, initial={0: {'x': 0.2}}), 'initial')
invalid(lambda: atune.pb2.InRunPopulation(space, 4, initial={0: {'x': 2, 'k': 4}}), 'outside')
invalid(lambda: atune.pb2.InRunPopulation(space, 4, initial={0: {'z': 0}}), 'unknown parameter')
invalid(lambda: atune.pb2.Ipbt(space, 0, 10, 1), 'members')
invalid(lambda: atune.pb2.Ipbt(space, 4, 0, 1), 'budget')
invalid(lambda: atune.pb2.Ipbt(space, 4, 10, 11), 'step')
invalid(lambda: atune.pb2.Ipbt(space, 4, 10, 1, oversample=0), 'oversample')
invalid(lambda: atune.pb2.Ipbt(space, 4, 10, 1, patience=0), 'patience')
invalid(lambda: atune.pb2.Ipbt({'b': {'kind': 'bool'}}, 4, 10, 1), 'Float or Int')
p = atune.pb2.InRunPopulation(space, 4, initial={0: {'x': 0.2, 'k': 4}})
assert p.params(0) == {'x': 0.2, 'k': 4}
assert p.members == 4 and p.observations == 0 and p.best() is None
assert p.lineage(0) == [{'progress': 0.0, 'params': p.params(0)}]
q = atune.pb2.Ipbt(space, 4, 10, 1)
assert q.members == 4 and q.slots == 8 and q.restarts == 0 and q.clock == 0
assert q.best() is None
invalid(q.decide, 'every active slot')
invalid(lambda: p.params(4), 'member')
invalid(lambda: p.lineage(4), 'member')
invalid(lambda: p.report(4, 0, 1), 'member')
invalid(lambda: p.report(0, float('nan'), 1), 'progress')
p.report(0, 2, 1)
invalid(lambda: p.report(0, 1, 1), 'progress')
invalid(lambda: q.params(8), 'slot')
invalid(lambda: q.report(8, 1), 'slot')
for controller, foreign in [(p, q), (q, p)]:
    before = controller.snapshot()
    assert isinstance(before, bytes)
    invalid(lambda: controller.restore(b'bad'), 'invalid StateBlob')
    invalid(lambda: controller.restore(foreign.snapshot()), 'expected')
    blob = json.loads(before)
    blob['version'] += 1
    invalid(lambda: controller.restore(json.dumps(blob).encode()), 'expected')
    blob = json.loads(before)
    blob['data'] = {}
    invalid(lambda: controller.restore(json.dumps(blob).encode()), 'deserialization')
    assert controller.snapshot() == before
    controller.restore(before)
    assert controller.snapshot() == before
invalid(lambda: atune.pb2.InRunPopulation(space, 4, seed=1).restore(p.snapshot()), 'seed')
invalid(lambda: atune.pb2.Ipbt(space, 4, 11, 1).restore(q.snapshot()), 'configuration')
# Every exposed builder option also accepts an explicit nondefault value.
atune.pb2.InRunPopulation(space, 4, direction='minimize', explore='perturb',
    quantile=0.5, ready_reports=1, resample_probability=0, candidates=8,
    start_fitness_input=False, max_observations=16, trust_region=None, seed=9)
atune.pb2.Ipbt(space, 4, 20, 2, direction='minimize', oversample=1,
    quantile=0.5, patience=2, slow_window=3, shrink=0.3, perturb=0.2,
    random_params_on_restart=0.25, random_weights_on_restart=0.25,
    step_multiplier=1.5, history=16, candidates=4, seed=9)
",
        );
    });
}

/// Assert Python scalars keep the Rust assignment's exact float bits/int values.
fn assert_population_params(params: &Bound<'_, PyAny>, expected: &Assignment) {
    use atune_facade::space::ParamValue;
    assert_eq!(params.len().unwrap(), expected.len());
    for (name, value) in expected {
        let actual = params.get_item(name).unwrap();
        match value {
            ParamValue::F64(value) => {
                assert_eq!(actual.extract::<f64>().unwrap().to_bits(), value.to_bits());
            }
            ParamValue::I64(value) => assert_eq!(actual.extract::<i64>().unwrap(), *value),
            _ => panic!("numeric test space expected"),
        }
    }
}

fn population_test_space() -> SpaceSchema {
    use atune_facade::space::{Distribution, ParamSpec, Scale, SpaceSchema};
    SpaceSchema::try_new(vec![
        ParamSpec::try_new(
            "x",
            Distribution::try_new_with_float_options(0.01, 1.0, Scale::Log, None).unwrap(),
        )
        .unwrap(),
        ParamSpec::try_new(
            "k",
            Distribution::try_new_with_int_options(2, 8, Scale::Linear, 2).unwrap(),
        )
        .unwrap(),
    ])
    .unwrap()
}

const INRUN_PYTHON_LOOP: &CStr = c"
import atune
import atune.pb2
space = {'x': {'kind': 'float', 'low': 0.01, 'high': 1.0, 'log': True},
         'k': {'kind': 'int', 'low': 2, 'high': 8, 'step': 2}}
traces = {}
for explore in ['pb2', 'perturb']:
    def new():
        return atune.pb2.InRunPopulation(space, 4, explore=explore, candidates=8, seed=19)
    p, resumed = new(), new()
    weights = [1.0, 2.0, 3.0, 4.0]
    trace = []
    exploit_count = 0
    for boundary in range(6):
        for member in range(4):
            p.report(member, boundary, member + boundary * 0.1, member != 0 or boundary != 3)
            resumed.report(member, boundary, member + boundary * 0.1, member != 0 or boundary != 3)
            if member == 1:
                # A snapshot includes staged reports, not just completed rounds.
                resumed = new()
                resumed.restore(p.snapshot())
        assert p.best() == 3
        actions = p.decide()
        assert actions == resumed.decide()
        for action in actions:
            assert action['recipient'] != action['donor']
            weights[action['recipient']] = weights[action['donor']]
            assert p.params(action['recipient']) == action['params']
            assert p.lineage(action['recipient'])[-1]['params'] == action['params']
        exploit_count += len(actions)
        params = [p.params(i) for i in range(4)]
        for i, values in enumerate(params):
            assert 0.01 <= values['x'] <= 1.0
            assert values['k'] in [2, 4, 6, 8] and type(values['k']) is int
            assert values == resumed.params(i)
            assert p.lineage(i) == resumed.lineage(i)
        assert p.snapshot() == resumed.snapshot()
        trace.append((actions, params, p.snapshot()))
    assert exploit_count > 0 and p.observations > 0
    traces[explore] = trace
";

#[test]
fn inrun_python_loop_matches_rust_and_snapshot_continuation() {
    use atune_facade::pb2::{Explore, Feasibility, InRunPopulation};
    crate::init_python();
    Python::attach(|py| {
        let module = support::run(py, c"inrun_python_parity", INRUN_PYTHON_LOOP);
        for (label, explore) in [("pb2", Explore::Pb2), ("perturb", Explore::Perturb)] {
            let mut rust = InRunPopulation::builder(population_test_space(), 4)
                .explore(explore)
                .candidates(8)
                .seed(19)
                .build()
                .unwrap();
            let trace = module.getattr("traces").unwrap().get_item(label).unwrap();
            for boundary in 0..6_u32 {
                for member in 0..4 {
                    rust.report(
                        member,
                        f64::from(boundary),
                        f64::from(u32::try_from(member).unwrap()) + f64::from(boundary) * 0.1,
                        Feasibility::from_feasible(member != 0 || boundary != 3),
                    )
                    .unwrap();
                }
                let actions = rust.decide().unwrap();
                let row = trace.get_item(boundary).unwrap();
                let actual_actions = row.get_item(0).unwrap();
                assert_eq!(actual_actions.len().unwrap(), actions.len());
                for (index, action) in actions.iter().enumerate() {
                    let actual = actual_actions.get_item(index).unwrap();
                    assert_eq!(
                        actual
                            .get_item("recipient")
                            .unwrap()
                            .extract::<usize>()
                            .unwrap(),
                        action.recipient
                    );
                    assert_eq!(
                        actual
                            .get_item("donor")
                            .unwrap()
                            .extract::<usize>()
                            .unwrap(),
                        action.donor
                    );
                    assert_population_params(&actual.get_item("params").unwrap(), &action.params);
                }
                for member in 0..4 {
                    assert_population_params(
                        &row.get_item(1).unwrap().get_item(member).unwrap(),
                        rust.params(member).unwrap(),
                    );
                }
                assert_eq!(
                    row.get_item(2).unwrap().extract::<Vec<u8>>().unwrap(),
                    serde_json::to_vec(&rust.snapshot().unwrap()).unwrap()
                );
            }
        }
    });
}

const IPBT_PYTHON_LOOP: &CStr = c"
import atune
import atune.pb2
space = {'x': {'kind': 'float', 'low': 0.01, 'high': 1.0, 'log': True},
         'k': {'kind': 'int', 'low': 2, 'high': 8, 'step': 2}}
def new():
    return atune.pb2.Ipbt(space, 4, 32.0, 1.0, patience=1, slow_window=2, seed=19)
p, resumed = new(), new()
active = set(range(p.slots))
weights = [float(i + 1) for i in range(p.slots)]
archives = {}
seen = set()
trace = []
while p.round() is not None:
    interval = p.round()
    assert interval == resumed.round()
    assert interval['slots'] == sorted(active)
    assert interval['step'] > 0
    for slot in interval['slots']:
        if interval['evaluate_start']:
            p.report_start(slot, float(slot))
            resumed.report_start(slot, float(slot))
        p.report(slot, float(slot))
        resumed.report(slot, float(slot))
        if slot == interval['slots'][0]:
            resumed = new()
            resumed.restore(p.snapshot())
    actions = p.decide()
    assert actions == resumed.decide()
    for action in actions:
        kind = action['kind']
        seen.add(kind)
        if kind == 'archive':
            assert action['slot'] in active
            archives[action['restart']] = weights[action['slot']]
        elif kind == 'copy':
            assert action['donor'] in active
            weights[action['recipient']] = weights[action['donor']]
            active.add(action['recipient'])
        elif kind == 'reinit':
            weights[action['slot']] = action['shrink'] * weights[action['slot']] + action['perturb'] * 100.0
            active.add(action['slot'])
        elif kind == 'retire':
            active.remove(action['slot'])
        else:
            raise AssertionError(kind)
    params = [p.params(i) for i in range(p.slots)]
    for i, values in enumerate(params):
        assert 0.01 <= values['x'] <= 1.0
        assert values['k'] in [2, 4, 6, 8] and type(values['k']) is int
        assert values == resumed.params(i)
    assert p.best() == resumed.best()
    assert p.clock == resumed.clock and p.restarts == resumed.restarts
    assert p.snapshot() == resumed.snapshot()
    trace.append((interval, actions, params, p.snapshot(), p.best()))
    assert len(trace) < 40
assert p.clock == 32.0 and p.restarts > 0
assert seen == {'copy', 'reinit', 'retire', 'archive'}
assert archives
if p.best()['kind'] == 'archived':
    assert p.best()['restart'] in archives
";

#[test]
fn ipbt_python_loop_applies_actions_matches_rust_and_restores() {
    crate::init_python();
    Python::attach(|py| {
        let module = support::run(py, c"ipbt_python_parity", IPBT_PYTHON_LOOP);
        let mut rust = Ipbt::builder(population_test_space(), 4, 32.0, 1.0)
            .patience(1)
            .slow_window(2)
            .seed(19)
            .build()
            .unwrap();
        compare_ipbt_trace(&module, &mut rust);
    });
}

fn compare_ipbt_trace(module: &Bound<'_, PyAny>, rust: &mut Ipbt) {
    let trace = module.getattr("trace").unwrap();
    let mut index = 0;
    while let Some(interval) = rust.round() {
        let row = trace.get_item(index).unwrap();
        compare_ipbt_round(&row, &interval, rust);
        index += 1;
    }
    assert_eq!(index, trace.len().unwrap());
}

fn compare_ipbt_round(row: &Bound<'_, PyAny>, interval: &Round, rust: &mut Ipbt) {
    use serde_json::json;
    let actual_interval = dto::json_from_py(&row.get_item(0).unwrap()).unwrap();
    assert_eq!(
        actual_interval,
        json!({"slots": interval.slots, "step": interval.step, "evaluate_start": interval.evaluate_start})
    );
    report_ipbt_interval(rust, interval);
    compare_ipbt_actions(row, rust);
    compare_ipbt_state(row, rust);
}

fn report_ipbt_interval(rust: &mut Ipbt, interval: &Round) {
    use atune_facade::pb2::Feasibility;
    for slot in interval.slots.iter().copied() {
        let fitness = f64::from(u32::try_from(slot).unwrap());
        if interval.evaluate_start {
            rust.report_start(slot, fitness).unwrap();
        }
        rust.report(slot, fitness, Feasibility::Feasible).unwrap();
    }
}

fn compare_ipbt_actions(row: &Bound<'_, PyAny>, rust: &mut Ipbt) {
    use atune_facade::pb2::Action;
    use serde_json::json;
    let actions = rust.decide().unwrap();
    let expected: Vec<_> = actions
        .into_iter()
        .map(|action| match action {
            Action::Copy { recipient, donor } => {
                json!({"kind": "copy", "recipient": recipient, "donor": donor})
            }
            Action::Reinit {
                slot,
                shrink,
                perturb,
            } => json!({"kind": "reinit", "slot": slot, "shrink": shrink, "perturb": perturb}),
            Action::Retire { slot } => json!({"kind": "retire", "slot": slot}),
            Action::Archive { slot, restart } => {
                json!({"kind": "archive", "slot": slot, "restart": restart})
            }
            _ => panic!("unsupported IPBT action in parity fixture: {action:?}"),
        })
        .collect();
    assert_eq!(
        dto::json_from_py(&row.get_item(1).unwrap()).unwrap(),
        json!(expected)
    );
}

fn compare_ipbt_state(row: &Bound<'_, PyAny>, rust: &Ipbt) {
    use serde_json::json;
    for slot in 0..rust.slots() {
        assert_population_params(
            &row.get_item(2).unwrap().get_item(slot).unwrap(),
            rust.params(slot).unwrap(),
        );
    }
    assert_eq!(
        row.get_item(3).unwrap().extract::<Vec<u8>>().unwrap(),
        serde_json::to_vec(&rust.snapshot().unwrap()).unwrap()
    );
    let expected_best = match rust.best().unwrap() {
        Best::Member { slot, fitness } => {
            json!({"kind": "member", "slot": slot, "fitness": fitness})
        }
        Best::Archived { restart, fitness } => {
            json!({"kind": "archived", "restart": restart, "fitness": fitness})
        }
        other => panic!("unsupported IPBT best checkpoint in parity fixture: {other:?}"),
    };
    assert_eq!(
        dto::json_from_py(&row.get_item(4).unwrap()).unwrap(),
        expected_best
    );
}
