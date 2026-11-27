# Optimise several objectives, under constraints

Use a multi-objective study when objectives conflict and you do not want to
fix their trade-off with a weighted sum. It returns the **Pareto front**:
configurations not dominated on every objective.

## Declare a vector objective

{{ code_block("multiobjective", section="study") }}

Set each objective's direction. `Nsga2` spreads the front with non-dominated
sorting and crowding distance. Match population to budget. Size 16 gives three
generations in 48 trials. The default size of 50 leaves proposals effectively
random.

<a id="read-the-front-not-the-best"></a>
## Inspect the Pareto front

`study.best_trial()` returns `None` for multi-objective studies. Use
`pareto_front()` in Rust or `best_trials` in Python. If every trial is on the
front, no configuration dominates another. The study cannot distinguish waste
from trade-off.

## Make sure your objectives conflict

Strictly monotone transforms of each other with opposing directions make every
trial non-dominated. Check that the front is smaller than the study before
interpreting trade-offs.

## Constraints

Constraints must pass, not trade off. Encode known constraints in the search
space (for example, widths divisible by eight). For evaluated constraints,
Rust calls `TrialCtx::record_constraints(&[...])`: values `≤ 0` pass and `> 0`
violate. Constrained dominance ranks declared feasible trials first, then
infeasible trials by total violation. Undeclared trials are not assumed
feasible. Multi-seed fans use the componentwise worst replicate vector, so
every seed must pass.

`Nsga2` always ranks feasibility-first. Constrained single-objective TPE
(`Tpe::new().with_constraints(true)`) uses feasible trials when available, or
the least-violating trials otherwise. Other samplers and default TPE model only
the objective. `best_trial()` still ranks feasibility-first.

In Python, `Trial.set_constraint(key, value)` records named finite
float-castable values. Duplicate keys warn and keep the first. Declarations
must share a key set. Decimal keys sort numerically (lexical ties), then other
keys lexically, as in Optuna import. `Trial.constraints` returns a dict copy.
`FrozenTrial.constraints` is the canonical vector (`None` means undeclared).
Use `atune.samplers.Tpe(constraints=True)` for constrained TPE. NSGA-II always
uses constraints. Pass distribution dicts to
`create_study(search_space=...)` for population proposals. Otherwise, NSGA-II
uses independent proposals. The
[migration example](https://github.com/AndrejOrsula/atune/blob/main/examples/python/migrate.py)
covers both samplers, named constraints, and objective directions.

Large objective penalties create discontinuities and make feasibility depend
on penalty scale.

## Python and Rust differ here

`Study::hypervolume` and `nadir_point` are Rust-only. Python exposes the front.

## Next

- [Search spaces](../concepts/search-spaces.md)
- [Study and trial](../concepts/study-and-trial.md)
- [Samplers and schedulers](../concepts/samplers-and-schedulers.md)
