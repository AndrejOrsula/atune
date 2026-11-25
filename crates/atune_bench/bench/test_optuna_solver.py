"""Unit tests for the Optuna bridge's keyword and probe handling.

Only the argument handling is exercised; no kurobako study runs. The Python
`kurobako` package is replaced by an empty stand-in when it is not installed,
because the bridge imports it at module load but these paths never call it.
"""

import builtins
import importlib
import importlib.metadata
import importlib.util
import sys
import types

import pytest

pytest.importorskip("optuna", reason="optuna not installed; bridge tests unavailable")


@pytest.fixture(scope="module")
def bridge():
    stubbed = []
    if importlib.util.find_spec("kurobako") is None:
        for name in ("kurobako", "kurobako.solver", "kurobako.solver.optuna"):
            sys.modules[name] = types.ModuleType(name)
            stubbed.append(name)
        sys.modules["kurobako"].solver = sys.modules["kurobako.solver"]
        sys.modules["kurobako.solver"].optuna = sys.modules["kurobako.solver.optuna"]
        sys.modules["kurobako.solver.optuna"].OptunaSolverFactory = object
    try:
        yield importlib.import_module("optuna_solver")
    finally:
        sys.modules.pop("optuna_solver", None)
        for name in stubbed:
            sys.modules.pop(name, None)


def test_kwargs_must_be_a_json_object_without_seed(bridge):
    assert bridge._parse_kwargs('{"multivariate": true}') == {"multivariate": True}
    for text, message in [
        ("[1]", "JSON object"),
        ("{", "not JSON"),
        ('{"seed": 3}', "must not set `seed`"),
    ]:
        with pytest.raises(SystemExit, match=message):
            bridge._parse_kwargs(text)


def test_factory_spec_uses_real_optuna_and_kurobako_versions(bridge):
    try:
        kurobako_version = importlib.metadata.version("kurobako")
    except importlib.metadata.PackageNotFoundError:
        pytest.skip("kurobako not installed; version provenance unavailable")
    spec = bridge._build_factory("RandomSampler", {}).specification()
    assert spec.attrs["version"] == (
        f"optuna={importlib.metadata.version('optuna')}, "
        f"kurobako-py={kurobako_version}"
    )


def test_factory_import_preserves_existing_pkg_resources_module(bridge, monkeypatch):
    try:
        importlib.metadata.version("kurobako")
    except importlib.metadata.PackageNotFoundError:
        pytest.skip("kurobako not installed; import identity unavailable")

    import kurobako.solver

    original_module = importlib.import_module("kurobako.solver.optuna")
    pkg_resources = types.ModuleType("pkg_resources")
    pkg_resources.DistributionNotFound = importlib.metadata.PackageNotFoundError
    pkg_resources.get_distribution = importlib.metadata.distribution
    monkeypatch.setitem(sys.modules, "pkg_resources", pkg_resources)
    monkeypatch.delitem(sys.modules, "kurobako.solver.optuna")
    monkeypatch.delattr(kurobako.solver, "optuna", raising=False)

    factory_class = bridge._load_kurobako_factory()
    factory = factory_class(lambda seed: bridge.optuna.create_study())
    spec = factory.specification()

    assert sys.modules["pkg_resources"] is pkg_resources
    assert sys.modules["kurobako.solver.optuna"].OptunaSolverFactory is factory_class
    assert spec.attrs["version"] == (
        f"optuna={importlib.metadata.version('optuna')}, "
        f"kurobako-py={importlib.metadata.version('kurobako')}"
    )
    assert original_module is not sys.modules["kurobako.solver.optuna"]


def test_factory_import_cleans_temporary_module_after_import_error(bridge, monkeypatch):
    monkeypatch.delitem(sys.modules, "pkg_resources", raising=False)
    real_import = builtins.__import__

    def fail_kurobako_adapter(name, *args, **kwargs):
        if name == "kurobako.solver.optuna":
            raise RuntimeError("synthetic kurobako import failure")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fail_kurobako_adapter)
    with pytest.raises(RuntimeError, match="synthetic kurobako import failure"):
        bridge._load_kurobako_factory()
    assert "pkg_resources" not in sys.modules


@pytest.mark.parametrize(
    "sampler, kwargs",
    [
        ("TPESampler", {"multivariate": True}),
        ("TPESampler", {"multivariate": False}),
        ("QMCSampler", {"scramble": True}),
        ("QMCSampler", {"qmc_type": "halton"}),
    ],
)
def test_the_suite_counterparts_probe_clean(bridge, sampler, kwargs):
    bridge._probe(sampler, kwargs)


def test_a_bad_class_or_keyword_fails_the_probe(bridge):
    with pytest.raises(SystemExit, match="unknown Optuna sampler"):
        bridge._probe("NoSuchSampler", {})
    with pytest.raises(TypeError):
        bridge._probe("TPESampler", {"no_such_keyword": True})


@pytest.mark.parametrize(
    "sampler, modules",
    [
        ("GPSampler", ("torch", "scipy")),
        ("CmaEsSampler", ("cmaes",)),
        ("QMCSampler", ("scipy",)),
    ],
)
def test_the_probe_requires_run_time_packages(bridge, sampler, modules):
    available = all(importlib.util.find_spec(m) is not None for m in modules)
    if available:
        bridge._probe(sampler, {})
    else:
        with pytest.raises(ImportError):
            bridge._probe(sampler, {})


@pytest.mark.parametrize("sampler", ["QMCSampler", "GPSampler"])
def test_a_missing_run_time_package_fails_the_probe(bridge, monkeypatch, sampler):
    # QMCSampler constructs without SciPy and imports it on its first sample,
    # so only the probe's own import can catch the missing package.
    real = bridge.importlib.import_module

    def without_scipy(name, *args, **kwargs):
        if name == "scipy":
            raise ImportError("no scipy here")
        if name == "torch" and sampler == "GPSampler":
            return types.ModuleType("torch")
        return real(name, *args, **kwargs)

    monkeypatch.setattr(bridge.importlib, "import_module", without_scipy)
    with pytest.raises(ImportError, match="no scipy here"):
        bridge._probe(sampler, {})
