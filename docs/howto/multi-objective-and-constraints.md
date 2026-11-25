# Optimise several objectives, under constraints

When objectives conflict, a weighted sum fixes the trade-off in advance. A
multi-objective study returns the **Pareto front**: configurations not dominated
on every objective.

## Declare a vector objective

{{ code_block("multiobjective", section="study") }}

Set direction per objective. `Nsga2` uses non-dominated sorting and crowding
distance to preserve a spread-out front. Choose population size to fit the
budget: size 16 gives three generations in 48 trials; the default 50 would not
fill, leaving proposals effectively random.

## Read the front, not the best

`study.best_trial()` returns `None` for a multi-objective study. Read
`pareto_front()` in Rust or `best_trials` in Python. If every trial is on the
front, no configuration dominates another, so the study cannot distinguish
waste from trade-off.

## Make sure your objectives conflict

If objectives are strictly monotone transforms of each other with opposing
directions, every trial is non-dominated. Check that the front is smaller than
the study before interpreting its trade-offs.

## Constraints

A constraint must be satisfied, not traded off. If it is known from parameters,
encode it in the search space (for example, use a stepped distribution for
widths divisible by eight). If it is known only after evaluation, Rust calls
`TrialCtx::record_constraints(&[...])`. Values `≤ 0` pass; values `> 0` violate.
Constrained dominance ranks declared feasible trials first, then infeasible
trials by total violation; undeclared trials are not assumed feasible. A
multi-seed fan uses the componentwise worst replicate vector, requiring
feasibility on every seed.

`Nsga2` always ranks feasibility-first. Single-objective constrained TPE
(`Tpe::new().with_constraints(true)`) uses feasible trials when available,
otherwise the least-violating trials. Other samplers and default TPE model only
the objective; `best_trial()` still ranks feasibility-first.

In Python, `Trial.set_constraint(key, value)` records named finite float-castable
values. Duplicate keys warn and keep the first; declarations must share a key
set. Decimal keys sort numerically (lexical ties), then other keys lexically,
as in Optuna import. `Trial.constraints` is a dict copy;
`FrozenTrial.constraints` is the canonical vector (`None` means undeclared).
Use `atune.samplers.Tpe(constraints=True)` for constrained TPE. NSGA-II always
uses constraints; pass distribution dicts in `create_study(search_space=...)`
to enable its population proposals (otherwise it uses independent proposals).
The [migration example](https://github.com/AndrejOrsula/atune/blob/main/examples/python/migrate.py)
covers both samplers, named constraints, and objective directions.

Avoid encoding constraints as large objective penalties: this creates a
discontinuity and makes feasibility depend on the chosen penalty scale.

## Python and Rust differ here

`Study::hypervolume` and `nadir_point` are Rust-only; Python exposes the front.

## Next

- [Search spaces](../concepts/search-spaces.md) — expressing a constraint as a
  distribution.
- [Study and trial](../concepts/study-and-trial.md) — why `best_trial()` is an
  `Option`.
- [Samplers and schedulers](../concepts/samplers-and-schedulers.md) — where
  `Nsga2` sits among the samplers.
