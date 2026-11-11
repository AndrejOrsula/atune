"""Optuna's sampler classes, built as atune samplers.

Each class records Optuna's keywords and builds the matching
:mod:`atune.samplers` handle when a study is created. Rules:

* A keyword that means the same thing in both libraries is forwarded. A
  keyword you omit keeps atune's default, which for TPE matches Optuna 5's
  (multivariate, constant liar).
* ``seed=`` becomes the study seed (atune derives every sampler, pruner and
  objective seed from one study seed). Without one, the study draws a seed
  from the operating system, as an unseeded Optuna study is nondeterministic.
* A keyword atune cannot honor (``TPESampler(gamma=...)``, a custom
  crossover, ...) is never ignored: the study runs on real Optuna instead and
  warns once (see :func:`atune.optuna.set_fallback`). So do
  ``BruteForceSampler``, ``PartialFixedSampler`` and a custom subclass of
  :class:`BaseSampler`.
* Joint samplers (CMA-ES, GP, NSGA-II/III) model a fixed search space. As in
  Optuna, an in-memory study infers it from the first finished trial; pass
  ``create_study(search_space=...)`` to fix it up front.

An :mod:`atune.samplers` handle is also accepted wherever these classes are.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import atune as _atune

from . import _delegate
from ._compat import OptunaCompatMeta

# Optuna's own submodules (``optuna.storages.journal``, ``optuna.samplers.nsgaii``,
# ...) import through this name; see ``atune.optuna._OptunaSubmodules``.
__path__: list[str] = []

__all__ = [
    "BaseSampler",
    "BruteForceSampler",
    "CmaEsSampler",
    "GPSampler",
    "GridSampler",
    "NSGAIIISampler",
    "NSGAIISampler",
    "PartialFixedSampler",
    "QMCSampler",
    "RandomSampler",
    "TPESampler",
]


class BaseSampler(metaclass=OptunaCompatMeta):
    """Base class of the facade's samplers, with Optuna's sampler interface.

    atune's samplers run in Rust. A Python subclass that implements Optuna's
    methods (``infer_relative_search_space``, ``sample_relative``,
    ``sample_independent``) is a custom sampler: its study runs on real
    Optuna, which calls those methods (see :func:`atune.optuna.set_fallback`).
    """

    _seed: int | None = None
    _constraints_func: Callable[[Any], Sequence[float]] | None = None
    _joint = False
    _warn_independent = True

    def _needs(self, owner: str, keyword: str, hint: str) -> None:
        """Record that this configuration needs Optuna (the first reason wins)."""
        self.__dict__.setdefault("_needs_optuna", (f"{owner}({keyword}=...)", hint))

    def _build(self, n_objectives: int) -> Any:
        raise NotImplementedError(f"{type(self).__name__} has no atune sampler")

    def infer_relative_search_space(self, study: Any, trial: Any) -> dict[str, Any]:
        """Optuna's hook: the space for :meth:`sample_relative` (none by default)."""
        return {}

    def sample_relative(
        self, study: Any, trial: Any, search_space: dict[str, Any]
    ) -> dict[str, Any]:
        """Optuna's hook: jointly sampled parameters (none by default)."""
        return {}

    def sample_independent(
        self, study: Any, trial: Any, param_name: str, param_distribution: Any
    ) -> Any:
        """Optuna's hook: one parameter's value. A custom sampler must override it."""
        raise NotImplementedError(
            f"{type(self).__name__} must implement sample_independent"
        )

    def before_trial(self, study: Any, trial: Any) -> None:
        """Optuna's hook before each trial (nothing by default)."""

    def after_trial(
        self, study: Any, trial: Any, state: Any, values: Sequence[float] | None
    ) -> None:
        """Optuna's hook after each trial (nothing by default)."""

    def reseed_rng(self) -> None:
        """Optuna's hook for parallel workers (nothing by default)."""

    def __repr__(self) -> str:
        return f"{type(self).__name__}()"


class RandomSampler(BaseSampler):
    """Uniform random sampling (:func:`atune.samplers.Random`)."""

    def __init__(self, seed: int | None = None) -> None:
        self._seed = seed

    def _build(self, n_objectives: int) -> Any:
        return _atune.samplers.Random()


class TPESampler(BaseSampler):
    """Tree-structured Parzen estimator (:func:`atune.samplers.Tpe`).

    ``gamma`` and ``weights`` must be left unset: atune's ``gamma`` is a fixed
    fraction rather than Optuna's function. ``constraints_func`` is evaluated
    for each completed trial and recorded as the trial's constraints.
    """

    def __init__(
        self,
        *,
        consider_prior: bool | None = None,
        prior_weight: float | None = None,
        consider_magic_clip: bool | None = None,
        consider_endpoints: bool | None = None,
        n_startup_trials: int = 10,
        n_ei_candidates: int = 24,
        gamma: Callable[[int], int] | None = None,
        weights: Callable[[int], Any] | None = None,
        seed: int | None = None,
        multivariate: bool | None = None,
        group: bool = False,
        warn_independent_sampling: bool | None = None,
        constant_liar: bool = True,
        constraints_func: Callable[[Any], Sequence[float]] | None = None,
    ) -> None:
        for keyword, value in (
            ("consider_prior", consider_prior),
            ("consider_magic_clip", consider_magic_clip),
            ("consider_endpoints", consider_endpoints),
        ):
            if value is False:
                self._needs(
                    "TPESampler",
                    keyword,
                    "leave it at its default; atune's TPE always applies it",
                )
        if gamma is not None:
            self._needs(
                "TPESampler",
                "gamma",
                "pass atune.samplers.Tpe(gamma=<fraction>) as sampler",
            )
        if weights is not None:
            self._needs(
                "TPESampler",
                "weights",
                "leave it unset; atune's TPE uses its own weights",
            )
        if group:
            self._needs(
                "TPESampler",
                "group",
                "leave it unset; atune's TPE models the joint space",
            )
        self._seed = seed
        self._constraints_func = constraints_func
        self._options: dict[str, Any] = {
            "n_startup_trials": n_startup_trials,
            "n_ei_candidates": n_ei_candidates,
            "constant_liar": constant_liar,
            "constraints": constraints_func is not None,
        }
        if prior_weight is not None:
            self._options["prior_weight"] = prior_weight
        if multivariate is not None:
            self._options["multivariate"] = multivariate

    def _build(self, n_objectives: int) -> Any:
        return _atune.samplers.Tpe(**self._options)


class GridSampler(BaseSampler):
    """Exhaustive grid (:func:`atune.samplers.Grid`).

    atune visits the grid in a deterministic order derived from the search
    space; ``seed`` seeds the study rather than shuffling the grid.
    """

    def __init__(
        self, search_space: Mapping[str, Sequence[Any]], seed: int | None = None
    ) -> None:
        self._search_space = {
            name: list(values) for name, values in search_space.items()
        }
        self._seed = seed

    def _build(self, n_objectives: int) -> Any:
        return _atune.samplers.Grid(self._search_space)


class QMCSampler(BaseSampler):
    """Quasi-Monte Carlo (:func:`atune.samplers.Qmc`)."""

    def __init__(
        self,
        *,
        qmc_type: str = "sobol",
        scramble: bool = False,
        seed: int | None = None,
        independent_sampler: BaseSampler | None = None,
        warn_asynchronous_seeding: bool = True,
        warn_independent_sampling: bool = True,
    ) -> None:
        if independent_sampler is not None:
            self._needs(
                "QMCSampler",
                "independent_sampler",
                "leave it unset; atune's QMC samples every parameter",
            )
        self._seed = seed
        self._qmc_type = qmc_type
        self._scramble = scramble

    def _build(self, n_objectives: int) -> Any:
        # A scrambled sequence needs its own seed; reuse the study seed then.
        seed = self._resolved_seed if self._scramble else None
        return _atune.samplers.Qmc(
            qmc_type=self._qmc_type, scramble=self._scramble, seed=seed
        )

    _resolved_seed: int | None = None


class CmaEsSampler(BaseSampler):
    """CMA-ES (:func:`atune.samplers.CmaEs`); declare ``create_study(search_space=...)``."""

    _joint = True

    def __init__(
        self,
        *,
        x0: dict[str, Any] | None = None,
        sigma0: float | None = None,
        n_startup_trials: int = 1,
        independent_sampler: BaseSampler | None = None,
        warn_independent_sampling: bool = True,
        seed: int | None = None,
        consider_pruned_trials: bool = False,
        restart_strategy: str | None = None,
        popsize: int | None = None,
        inc_popsize: int = -1,
        use_separable_cma: bool = False,
        with_margin: bool = False,
        lr_adapt: bool = False,
        source_trials: list[Any] | None = None,
    ) -> None:
        unsupported = {
            "x0": x0 is not None,
            "n_startup_trials": n_startup_trials != 1,
            "independent_sampler": independent_sampler is not None,
            "consider_pruned_trials": consider_pruned_trials,
            "restart_strategy": restart_strategy is not None,
            "inc_popsize": inc_popsize != -1,
            "lr_adapt": lr_adapt,
        }
        for keyword, used in unsupported.items():
            if used:
                self._needs(
                    "CmaEsSampler",
                    keyword,
                    "leave it at its default; atune's CMA-ES has no such option",
                )
        self._seed = seed
        self._warn_independent = warn_independent_sampling
        from .trial import _native_frozen

        self._options: dict[str, Any] = {
            "sigma0": sigma0,
            "popsize": popsize,
            "use_separable_cma": use_separable_cma,
            "with_margin": with_margin,
            "source_trials": (
                None
                if source_trials is None
                else [_native_frozen(t) for t in source_trials]
            ),
        }

    def _build(self, n_objectives: int) -> Any:
        return _atune.samplers.CmaEs(**self._options)


def _check_ga(
    sampler: BaseSampler,
    owner: str,
    mutation: Any,
    crossover: Any,
    crossover_prob: float,
    strategies: dict[str, Any],
) -> None:
    if mutation is not None:
        sampler._needs(
            owner,
            "mutation",
            "leave it unset; atune uses polynomial mutation (atune.samplers.Nsga2(mutation_eta=...))",
        )
    if crossover is not None:
        sampler._needs(
            owner,
            "crossover",
            "leave it unset; atune uses SBX crossover (atune.samplers.Nsga2(crossover_eta=...))",
        )
    if crossover_prob != 0.9:
        sampler._needs(
            owner, "crossover_prob", "leave it at 0.9; atune always applies crossover"
        )
    for keyword, value in strategies.items():
        if value is not None:
            sampler._needs(
                owner,
                keyword,
                "leave it unset; atune's genetic samplers are not pluggable",
            )


class NSGAIISampler(BaseSampler):
    """NSGA-II (:func:`atune.samplers.Nsga2`); declare ``create_study(search_space=...)``."""

    _joint = True

    def __init__(
        self,
        *,
        population_size: int = 50,
        mutation: Any = None,
        mutation_prob: float | None = None,
        crossover: Any = None,
        crossover_prob: float = 0.9,
        swapping_prob: float = 0.5,
        seed: int | None = None,
        constraints_func: Callable[[Any], Sequence[float]] | None = None,
        elite_population_selection_strategy: Any = None,
        child_generation_strategy: Any = None,
        after_trial_strategy: Any = None,
    ) -> None:
        _check_ga(
            self,
            "NSGAIISampler",
            mutation,
            crossover,
            crossover_prob,
            {
                "elite_population_selection_strategy": elite_population_selection_strategy,
                "child_generation_strategy": child_generation_strategy,
                "after_trial_strategy": after_trial_strategy,
            },
        )
        self._seed = seed
        self._constraints_func = constraints_func
        self._options: dict[str, Any] = {
            "population_size": population_size,
            "mutation_prob": mutation_prob,
            "swapping_prob": swapping_prob,
        }

    def _build(self, n_objectives: int) -> Any:
        return _atune.samplers.Nsga2(**self._options)


class NSGAIIISampler(BaseSampler):
    """NSGA-III (:func:`atune.samplers.Nsga3`); declare ``create_study(search_space=...)``."""

    _joint = True

    def __init__(
        self,
        *,
        population_size: int = 50,
        mutation: Any = None,
        mutation_prob: float | None = None,
        crossover: Any = None,
        crossover_prob: float = 0.9,
        swapping_prob: float = 0.5,
        seed: int | None = None,
        constraints_func: Callable[[Any], Sequence[float]] | None = None,
        reference_points: Any = None,
        dividing_parameter: int = 3,
        elite_population_selection_strategy: Any = None,
        child_generation_strategy: Any = None,
        after_trial_strategy: Any = None,
    ) -> None:
        _check_ga(
            self,
            "NSGAIIISampler",
            mutation,
            crossover,
            crossover_prob,
            {
                "elite_population_selection_strategy": elite_population_selection_strategy,
                "child_generation_strategy": child_generation_strategy,
                "after_trial_strategy": after_trial_strategy,
            },
        )
        self._seed = seed
        self._constraints_func = constraints_func
        self._options: dict[str, Any] = {
            "population_size": population_size,
            "mutation_prob": mutation_prob,
            "swapping_prob": swapping_prob,
            "dividing_parameter": dividing_parameter,
            "reference_points": (
                None
                if reference_points is None
                else [[float(x) for x in point] for point in reference_points]
            ),
        }

    def _build(self, n_objectives: int) -> Any:
        return _atune.samplers.Nsga3(**self._options)


class GPSampler(BaseSampler):
    """Gaussian-process EI (:func:`atune.samplers.GpEi`); declare ``create_study(search_space=...)``."""

    _joint = True

    def __init__(
        self,
        *,
        seed: int | None = None,
        independent_sampler: BaseSampler | None = None,
        n_startup_trials: int = 10,
        deterministic_objective: bool = False,
        constraints_func: Callable[[Any], Sequence[float]] | None = None,
        warn_independent_sampling: bool = True,
    ) -> None:
        if independent_sampler is not None:
            self._needs(
                "GPSampler",
                "independent_sampler",
                "leave it unset; atune's GP samples every parameter",
            )
        if deterministic_objective:
            self._needs(
                "GPSampler",
                "deterministic_objective",
                "leave it False; atune's GP always models noise",
            )
        self._seed = seed
        self._warn_independent = warn_independent_sampling
        self._constraints_func = constraints_func
        self._n_startup_trials = n_startup_trials

    def _build(self, n_objectives: int) -> Any:
        return _atune.samplers.GpEi(
            n_startup_trials=self._n_startup_trials,
            constraints=self._constraints_func is not None,
            multi_objective=n_objectives > 1,
        )


class _OnlyOnOptuna(BaseSampler):
    """A sampler atune lacks: any arguments are kept for the Optuna fallback."""

    _alternative: str

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self._needs_optuna = (type(self).__name__, self._alternative)


class BruteForceSampler(_OnlyOnOptuna):
    """Runs on real Optuna (atune has no brute-force sampler); see GridSampler."""

    _alternative = "use GridSampler over an explicit search space"


class PartialFixedSampler(_OnlyOnOptuna):
    """Runs on real Optuna (atune has no partial-fixed sampler); see enqueue_trial."""

    _alternative = "enqueue the fixed values with Study.enqueue_trial"


def _build(sampler: Any, n_objectives: int, seed: int) -> Any:
    """Return the atune sampler handle for a facade sampler, handle or ``None``."""
    if sampler is None:
        return TPESampler()._build(n_objectives)
    if isinstance(sampler, _atune.samplers.Sampler):
        return sampler
    if not isinstance(sampler, BaseSampler):
        raise TypeError(
            f"sampler must be an atune.optuna sampler or an atune.samplers handle, got {sampler!r}"
        )
    if isinstance(sampler, QMCSampler):
        sampler._resolved_seed = seed if sampler._seed is None else sampler._seed
    return sampler._build(n_objectives)


__getattr__ = _delegate.forwarder("optuna.samplers")
