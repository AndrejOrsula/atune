"""A kurobako *solver* adapter for Optuna, used as the reference arm of atune's
benchmark suite.

kurobako ships its own Optuna solver recipe (`kurobako solver optuna`), but the
`kurobako` PyPI package that recipe embeds is from 2021 and calls Optuna's
private `Study._log_completed_trial(frozen_trial)`. That method gained two
required arguments in Optuna 4, so the bundled bridge dies on the first `tell`
against a current Optuna:

    TypeError: Study._log_completed_trial missing 2 required positional
    arguments: 'number' and 'params'

Everything *else* in the bundled bridge is public Optuna API (`study.ask`,
`study.tell`, `trial.suggest_*`) and is the reference translation of kurobako's
parameter domains — exactly the code the comparison should be running. So this
script keeps that bridge verbatim and neutralizes the single stale call, which
is a logging side effect and nothing more.

The point of the arm is a like-for-like comparison: the same kurobako harness,
the same problems, the same budget, and the same per-study random seed drive
both Optuna and atune's `atune-solver`, so a difference in the resulting curve
is a difference between the optimizers.

Usage (from a Python environment with `optuna`, `kurobako` and, for the CMA-ES
arm, `cmaes` installed):

    kurobako solver --name optuna-tpe command -- python3 crates/atune_bench/bench/optuna_solver.py --sampler TPESampler

`--sampler` takes the Optuna sampler class name (`TPESampler`,
`RandomSampler`, `QMCSampler`, `CmaEsSampler`, ...). `--sampler-kwargs` (alias
`--kwargs`) takes a JSON object forwarded to the sampler's constructor, e.g.
`--sampler-kwargs '{"multivariate": true}'`; the seed is always kurobako's.
`--probe` builds the sampler once and checks the packages it needs at run time
(`cmaes` for `CmaEsSampler`; `torch` and `scipy` for `GPSampler`), exiting
non-zero if anything is missing, so `run_suite.sh` can drop an unusable arm
before the run. `GPSampler` is not a default suite arm, because the reference
environment does not carry `torch`; `OPTIN_ARMS=1` adds it where it imports.
"""

import argparse
import importlib
import importlib.metadata
import json
import signal
import sys
import types

import optuna
from kurobako import solver


def _load_kurobako_factory():
    """Import kurobako's adapter with its removed pkg_resources metadata API.

    kurobako-py 0.2.1 imports only `DistributionNotFound` and `get_distribution`
    from pkg_resources. Supply those two names from the standard library for
    this import only; don't add setuptools just to read package versions.
    """
    pkg_resources = types.ModuleType("pkg_resources")
    pkg_resources.DistributionNotFound = importlib.metadata.PackageNotFoundError
    pkg_resources.get_distribution = importlib.metadata.distribution
    previous_pkg_resources = sys.modules.setdefault("pkg_resources", pkg_resources)
    try:
        from kurobako.solver.optuna import OptunaSolverFactory
    finally:
        if previous_pkg_resources is pkg_resources:
            del sys.modules["pkg_resources"]
    return OptunaSolverFactory


OptunaSolverFactory = _load_kurobako_factory()


def _silence_stale_logging_hook() -> None:
    """Neutralize `Study._log_completed_trial`, which kurobako-py calls with an
    Optuna 3 signature.

    The method only emits a log line about a finished trial; dropping it changes
    no optimization behaviour. Patching here (rather than forking the bridge)
    keeps the parameter translation and ask/tell flow byte-for-byte the ones
    Optuna's own benchmark tooling uses.
    """
    optuna.study.Study._log_completed_trial = lambda self, *args, **kwargs: None


# The packages a sampler imports lazily, on its first trial rather than at
# construction: a probe that only constructed it would pass and the run would
# then die in the middle of a study.
_RUNTIME_MODULES = {
    "CmaEsSampler": ("cmaes",),
    "GPSampler": ("torch", "scipy"),
    "QMCSampler": ("scipy",),
}


def _parse_kwargs(text: str) -> dict:
    """Decode `--sampler-kwargs`, which must be a JSON object without `seed`."""
    try:
        kwargs = json.loads(text)
    except json.JSONDecodeError as err:
        raise SystemExit(f"--sampler-kwargs is not JSON: {err}")
    if not isinstance(kwargs, dict):
        raise SystemExit("--sampler-kwargs must be a JSON object")
    if "seed" in kwargs:
        raise SystemExit(
            "--sampler-kwargs must not set `seed`: kurobako seeds each study"
        )
    return kwargs


def _sampler_class(sampler_name: str):
    try:
        return getattr(optuna.samplers, sampler_name)
    except AttributeError:
        raise SystemExit(f"unknown Optuna sampler `{sampler_name}`")


def _probe(sampler_name: str, sampler_kwargs: dict) -> None:
    """Construct the sampler once and import what it needs at run time."""
    sampler_cls = _sampler_class(sampler_name)
    for module in _RUNTIME_MODULES.get(sampler_name, ()):
        importlib.import_module(module)
    sampler_cls(seed=0, **sampler_kwargs)


def _build_factory(sampler_name: str, sampler_kwargs: dict) -> OptunaSolverFactory:
    """A factory that creates one seeded Optuna study per kurobako study.

    kurobako hands the factory the study's random seed, which becomes the
    sampler's seed: the arm is then as deterministic as Optuna itself is, and
    the repeats of a study differ only through the seed kurobako chose — the
    same contract `atune-solver` honours.
    """
    sampler_cls = _sampler_class(sampler_name)

    def create_study(seed: int) -> optuna.Study:
        return optuna.create_study(sampler=sampler_cls(seed=seed, **sampler_kwargs))

    return OptunaSolverFactory(create_study, name=f"optuna-{sampler_name}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sampler", default="TPESampler")
    parser.add_argument("--sampler-kwargs", "--kwargs", default="{}")
    parser.add_argument(
        "--probe",
        action="store_true",
        help="check that the sampler builds and its run-time packages import, then exit",
    )
    args = parser.parse_args()
    sampler_kwargs = _parse_kwargs(args.sampler_kwargs)
    if args.probe:
        _probe(args.sampler, sampler_kwargs)
        return

    # kurobako closes the solver's pipe as soon as a study ends, which lands on
    # whatever this process writes next as EPIPE. Python's default handler turns
    # that into a BrokenPipeError traceback on stderr for every study in the
    # suite; restoring the default SIGPIPE disposition makes the process exit
    # silently instead, so the run log holds only real diagnostics.
    signal.signal(signal.SIGPIPE, signal.SIG_DFL)

    # Optuna's per-trial chatter would otherwise interleave with the protocol's
    # own diagnostics on stderr for every one of the suite's tens of thousands
    # of trials.
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    _silence_stale_logging_hook()

    factory = _build_factory(args.sampler, sampler_kwargs)
    runner = solver.SolverRunner(factory)
    runner.run()


if __name__ == "__main__":
    sys.exit(main())
