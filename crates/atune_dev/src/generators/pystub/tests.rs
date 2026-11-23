use super::table::TypeTable;
use super::{Member, MemberKind, ModuleSurface, introspection, render};

#[test]
fn population_stub_types_live_constructors_and_methods() {
    let surfaces = introspection::introspect().unwrap();
    let table = TypeTable::load().unwrap();
    table.check_coverage(&surfaces).unwrap();
    let stub = render::render_module(&table, &surfaces, "atune.pb2").unwrap();
    assert!(stub.contains("class InRunPopulation:"), "{stub}");
    assert!(stub.contains("class Ipbt:"), "{stub}");
    assert!(!stub.contains("def __new__("), "{stub}");
    assert_eq!(stub.matches("def __init__(self, search_space:").count(), 2);
    assert!(stub.contains("trust_region: float | None = 0.2"), "{stub}");
    assert!(stub.contains("oversample: int = 2"), "{stub}");
    assert!(
        stub.contains("def report_start(self, slot: int, fitness: float) -> None:"),
        "{stub}"
    );
    assert_eq!(stub.matches("def snapshot(self) -> bytes:").count(), 2);
    assert_eq!(
        stub.matches("def restore(self, snapshot: bytes) -> None:")
            .count(),
        2
    );
    let init = render::render(&table, &surfaces).unwrap();
    assert!(init.contains("from . import pb2 as pb2"), "{init}");
}

#[test]
fn a_live_class_alias_is_rendered_as_an_assignment_to_the_canonical_class() {
    let surfaces = introspection::introspect().unwrap();
    let table = TypeTable::load().unwrap();
    table.check_coverage(&surfaces).unwrap();
    let stub = render::render(&table, &surfaces).unwrap();
    let alias = surfaces[0]
        .members
        .iter()
        .find(|member| member.name == "TrialPruned")
        .unwrap();

    assert!(matches!(
        &alias.kind,
        MemberKind::Alias { target } if target == "atune.Pruned"
    ));
    assert!(stub.contains("\nTrialPruned = Pruned\n"), "{stub}");
    assert!(!stub.contains("\nclass TrialPruned"), "{stub}");
}

/// Renders `module`'s stub and checks it declares `class` and a `def` for
/// each of `factories`.
fn stub_with_factories(module: &str, class: &str, factories: &[&str]) -> String {
    let surfaces = introspection::introspect().unwrap();
    let table = TypeTable::load().unwrap();
    table.check_coverage(&surfaces).unwrap();
    let stub = render::render_module(&table, &surfaces, module).unwrap();

    for factory in factories {
        assert!(
            stub.contains(&format!("def {factory}(")),
            "{factory}: {stub}"
        );
    }
    assert!(stub.contains(&format!("class {class}")), "{stub}");
    stub
}

#[test]
fn a_sampler_stub_contains_all_factory_signatures() {
    let stub = stub_with_factories(
        "atune.samplers",
        "Sampler",
        &[
            "Auto", "Carbs", "CmaEs", "Dehb", "GpEi", "Grid", "Nsga2", "Nsga3", "Qmc", "Random",
            "Tpe",
        ],
    );
    assert!(
        stub.contains("from collections.abc import Sequence"),
        "{stub}"
    );
    assert!(stub.contains("from typing import Any"), "{stub}");
    assert!(!stub.contains("Callable"), "{stub}");
    assert!(!stub.contains("datetime"), "{stub}");
}

#[test]
fn a_scheduler_stub_contains_all_factory_signatures() {
    let stub = stub_with_factories(
        "atune.schedulers",
        "Scheduler",
        &[
            "Asha",
            "FreezeThaw",
            "Hyperband",
            "Median",
            "Patient",
            "Pbt",
            "Percentile",
            "Wilcoxon",
        ],
    );
    assert!(
        stub.contains("from collections.abc import Sequence"),
        "{stub}"
    );
    assert!(!stub.contains("Callable"), "{stub}");
    assert!(!stub.contains("numpy"), "{stub}");
}

#[test]
fn a_package_stub_imports_typed_sibling_modules() {
    let surfaces = introspection::introspect().unwrap();
    let table = TypeTable::load().unwrap();
    table.check_coverage(&surfaces).unwrap();
    let stub = render::render(&table, &surfaces).unwrap();

    assert!(
        stub.contains("from . import samplers as samplers"),
        "{stub}"
    );
    assert!(
        stub.contains("from . import schedulers as schedulers"),
        "{stub}"
    );
    assert!(stub.contains("sampler: samplers.Sampler | None"), "{stub}");
    assert!(
        stub.contains("scheduler: schedulers.Scheduler | None"),
        "{stub}"
    );
    assert!(stub.contains("JSONValue: TypeAlias"), "{stub}");
    assert!(
        stub.contains("from typing import Any, Literal, TypeAlias, TypeVar"),
        "{stub}"
    );
}

#[test]
fn an_unknown_submodule_output_is_rejected() {
    let mut table = TypeTable::default();
    table.submodules.insert(
        "future".to_owned(),
        "crates/atune_py/python/atune/future.pyi".to_owned(),
    );
    let surfaces = vec![ModuleSurface {
        dotted: "atune",
        doc: None,
        members: vec![Member {
            name: "future".to_owned(),
            doc: None,
            live_type_identity: None,
            kind: MemberKind::Submodule,
        }],
    }];

    let error = table.check_coverage(&surfaces).unwrap_err();
    assert!(
        format!("{error}").contains("no known generated output"),
        "{error}"
    );
}

#[test]
fn inline_adapter_exports_and_parameters_fail_closed() {
    let surfaces = introspection::introspect().unwrap();
    let mut table = TypeTable::load().unwrap();
    table.check_coverage(&surfaces).unwrap();
    let dotted = "atune.optuna.to_optuna_study";
    table.symbols.get_mut(dotted).unwrap().params.clear();
    let error = table.check_coverage(&surfaces).unwrap_err();
    assert!(format!("{error}").contains("takes `study`"), "{error}");
    table.symbols.remove(dotted);
    let error = table.check_coverage(&surfaces).unwrap_err();
    assert!(format!("{error}").contains(dotted), "{error}");
}

#[test]
fn sibling_imports_drop_names_used_only_by_the_package_stub() {
    assert_eq!(
        render::filtered_import(
            "from collections.abc import Callable, Sequence",
            "Sequence[Any]"
        ),
        Some("from collections.abc import Sequence".to_owned())
    );
    assert_eq!(
        render::filtered_import("from typing import TypeAlias, TypeVar", "Sampler"),
        None
    );
}

#[test]
fn a_plain_label_on_a_rust_path_becomes_a_code_span() {
    assert_eq!(
        introspection::code_span_labels(
            "records it [pruned](atune_facade::trial::TrialState::Pruned) now"
        ),
        "records it [`pruned`](atune_facade::trial::TrialState::Pruned) now"
    );
}

#[test]
fn an_ordinary_link_and_an_existing_code_span_are_left_alone() {
    let text = "see [the guide](tutorial/install.md) and [`Study`](atune_facade::Study)";
    assert_eq!(
        introspection::code_span_labels(text),
        "see [the guide](tutorial/install.md) and [`Study`](atune_facade::Study)"
    );
}

#[test]
fn a_method_signature_drops_self_and_keeps_the_keyword_marker() {
    let (params, is_method, is_class_method) = introspection::parse_signature(
        "($self, name, low, high, *, log=False, step=None)",
        "probe",
    )
    .unwrap();
    assert!(is_method);
    assert!(!is_class_method);
    let rendered: Vec<String> = params
        .iter()
        .map(|param| match &param.default {
            Some(default) => format!(
                "{}{}={default}",
                param.name,
                if param.keyword_only { "*" } else { "" }
            ),
            None => param.name.clone(),
        })
        .collect();
    assert_eq!(
        rendered,
        ["name", "low", "high", "log*=False", "step*=None"]
    );
}

#[test]
fn positional_only_signature_marker_is_not_a_parameter() {
    let (params, is_method, is_class_method) =
        introspection::parse_signature("($self, value, /, *, label=None)", "probe").unwrap();

    assert!(is_method);
    assert!(!is_class_method);
    assert_eq!(params.len(), 2);
    assert_eq!(params[0].name, "value");
    assert_eq!(params[1].name, "label");
    assert!(params[1].keyword_only);
}

#[test]
fn a_function_signature_has_no_self() {
    let (params, is_method, is_class_method) =
        introspection::parse_signature("(*, seed=None, gamma=0.25)", "probe").unwrap();
    assert!(!is_method);
    assert!(!is_class_method);
    assert_eq!(params.len(), 2);
    assert!(params.iter().all(|param| param.keyword_only));
}

#[test]
fn an_empty_signature_yields_no_parameters() {
    let (params, is_method, is_class_method) =
        introspection::parse_signature("()", "probe").unwrap();
    assert!(!is_method);
    assert!(!is_class_method);
    assert!(params.is_empty());
}

#[test]
fn a_classmethod_signature_drops_cls_and_keeps_the_receiver_kind() {
    let (params, is_method, is_class_method) =
        introspection::parse_signature("($cls, snapshot, *, seed=0)", "probe").unwrap();
    assert!(is_method);
    assert!(is_class_method);
    let [snapshot, seed] = params.as_slice() else {
        panic!("expected two params, got: {params:?}");
    };
    assert_eq!(snapshot.name, "snapshot");
    assert!(seed.keyword_only);
}

#[test]
fn a_variadic_parameter_is_refused() {
    let error = introspection::parse_signature("($self, *args)", "probe").unwrap_err();
    assert!(format!("{error}").contains("variadic"), "{error}");
}

#[test]
fn a_comma_inside_a_string_default_does_not_split() {
    assert_eq!(
        introspection::split_top_level("a=\"x,y\", b"),
        ["a=\"x,y\"", " b"].map(str::to_owned)
    );
}

#[test]
fn immutable_tuple_defaults_are_literal_and_fail_closed() {
    introspection::literal("('complete',)", "callback").expect("tuple default is a literal");
    introspection::literal("()", "callback").expect("empty tuple default is a literal");
    introspection::literal("('complete', 'pruned')", "callback")
        .expect("tuple default is a literal");
    introspection::literal("('complete', callback())", "callback")
        .expect_err("call expression is not a literal");
    introspection::literal("(,)", "callback").expect_err("malformed tuple is refused");
    introspection::literal("('complete',,)", "callback").expect_err("malformed tuple is refused");
    introspection::literal("(1", "callback").expect_err("unterminated tuple is refused");
    introspection::literal("1)", "callback").expect_err("unopened tuple is refused");
}

#[test]
fn an_opaque_runtime_default_uses_the_stub_placeholder() {
    assert_eq!(
        introspection::literal("...", "online tuner").unwrap(),
        "..."
    );
}

#[test]
fn a_non_literal_default_is_refused() {
    let error = introspection::literal("<object at 0x7f>", "probe").unwrap_err();
    assert!(
        format!("{error}").contains("not a plain Python literal"),
        "{error}"
    );
    introspection::literal("-1.5", "probe").expect("negative float is a literal");
    introspection::literal("\"study\"", "probe").expect("string is a literal");
    introspection::literal("None", "probe").expect("None is a literal");
    introspection::literal("'unfinished", "probe").expect_err("unclosed string is refused");
}

#[test]
fn an_empty_string_default_is_rendered_with_its_quotes() {
    let (params, is_method, is_class_method) =
        introspection::parse_signature("(value='')", "atune.empty_default").unwrap();
    assert!(!is_method);
    assert!(!is_class_method);
    let mut table = TypeTable::default();
    table.symbols.insert(
        "atune.empty_default".to_owned(),
        super::table::SymbolTypes {
            returns: "None".to_owned(),
            params: [("value".to_owned(), "str".to_owned())].into(),
        },
    );
    let surfaces = [ModuleSurface {
        dotted: "atune",
        doc: None,
        members: vec![Member {
            name: "empty_default".to_owned(),
            doc: None,
            live_type_identity: None,
            kind: MemberKind::Callable {
                params,
                is_method,
                is_class_method,
            },
        }],
    }];

    let stub = render::render_module(&table, &surfaces, "atune").unwrap();

    assert!(
        stub.contains("def empty_default(value: str = '') -> None: ..."),
        "{stub}"
    );
}

#[test]
fn a_docstring_is_escaped_and_indented() {
    let block = render::docstring_block("First line.\n\nA \\ and a \"\"\" inside.", 4);
    assert_eq!(
        block,
        "    \"\"\"First line.\n\n    A \\\\ and a \\\"\\\"\\\" inside.\n    \"\"\"\n"
    );
}
