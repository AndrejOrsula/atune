# Optimise several objectives, under constraints

**Goal: tune for two or more things that genuinely conflict, and get the set of
sensible trade-offs rather than one arbitrary compromise.**

Accuracy against latency. Quality against cost. Reward against energy. When
objectives conflict there is no single best configuration, and collapsing them into
one number — a weighted sum — decides the trade-off *before* you have seen it. A
multi-objective study defers that decision to you by returning the **Pareto
front**: every configuration that nothing else beats on all objectives at once.

## Declare a vector objective

{{ code_block("multiobjective", section="study") }}

The direction is per objective, so `Minimize` error alongside `Minimize` cost, or
maximise one and minimise the other. `Nsga2` does the ranking — non-dominated
sorting for who survives, crowding distance for keeping the front spread out
rather than clustered.

Set the population size deliberately. `Nsga2::with_population_size(16)` against a
48-trial budget gives three generations; the default of 50 would mean the
population never fills, so nothing is ever bred and the study degenerates into
random search wearing a genetic algorithm's name.

## Read the front, not the best

`study.best_trial()` returns `None` for a multi-objective study, on purpose:
there is no single best, and returning an arbitrary member of the front would be a
lie the type system can prevent. Use the front instead: `pareto_front()` in
Rust, the `best_trials` property in Python.

The front is what you present. Its *size* is also the first diagnostic: a front
holding every trial in the study means your objectives do not actually conflict.

## Make sure your objectives conflict

This is the trap, and it is easy to walk into with a plausible-looking objective.

If one objective is a strictly monotone function of the other, then no
configuration can dominate any other — every trial is non-dominated and the
"front" is the whole study. Measured on an earlier version of the example above,
where error was `1 / (1 + capacity)` against a cost equal to capacity: **48 of 48**
trials sat on the front, and the page would have shown a beautifully useless
result.

The fix is a dimension along which a configuration can be simply *worse* — wasteful
rather than merely expensive. Adding a learning rate, which affects error and costs
nothing, made waste dominable: the front is now 9 of 48. Before trusting a
multi-objective study, check that its front is a fraction of the trials rather than
all of them.

## Constraints

A constraint is different from an objective: you do not want to trade it off, you
want it respected. Two ways, and the choice depends on whether a violation is
knowable up front.

In a Rust objective, a post-evaluation constraint belongs in the canonical
constraint side-channel: call `TrialCtx::record_constraints(&[...])`. Values
`≤ 0` are satisfied and values `> 0` are violated. These values are typed trial
state, not another objective column, so constrained dominance puts declared
feasible trials first, ranks declared infeasible trials by total violation, and
does not treat an undeclared trial as proof of feasibility. A multi-seed fan
records one vector per replicate and carries the componentwise worst vector, so
feasibility must hold for every seed.

**If it is knowable from the parameters alone**, express it in the search space so
infeasible configurations are never proposed. A width that must be a multiple of
eight is a stepped distribution, not a penalty.

**If it is only knowable after evaluating**, report the violation as an objective
to be minimised toward zero, or fail the trial. A failed trial is recorded as
`Failed` and excluded from the front, which is usually what you want: a
configuration that violated a hard limit is not a trade-off, it is out.

Resist the third option — a large penalty added to another objective. It makes the
objective discontinuous exactly where the sampler most needs to model it, and it
turns "infeasible" into "very slightly worse than feasible" at whatever scale you
picked for the penalty.

The Python binding currently has no `Trial.record_constraints` declaration
method. It can read canonical values produced by another producer through
`FrozenTrial.constraints` (`None` means no declaration), but a Python objective
cannot currently write this side-channel. For Python, use a search-space
restriction, fail a trial for a hard post-evaluation limit, or model the
violation as another objective with the understanding that this is not the
canonical feasibility-first constraint semantics. Python declaration parity is a
separate product follow-up.

## What the parity gate does and does not cover here

{{ code_block("multiobjective", section="parity") }}

A multi-objective parity block prints `best.value.<metric>` per objective, sorted
by metric name, so this pair compares ten fields — more than any other. But it
compares them for **one** trial: the front's lowest-error member, ties broken by
trial number.

That is an honest limitation rather than a hidden one. The front's *shape* is not
compared, so a change that added or removed members while leaving the lowest-error
one alone would pass the gate. The trial it does compare is downstream of the
non-dominated sort and the crowding distance, so it is not a weak check — but if
you are changing NSGA-II's selection, this gate is not what will catch you.

## Python and Rust differ here

`Study::hypervolume` and `nadir_point` exist on the Rust `Study` and are **not
exposed in the Python binding**. The standard scalar summary of a multi-objective
run is therefore available in Rust only; from Python, present the front itself.

## Next

- [Search spaces](../concepts/search-spaces.md) — expressing a constraint as a
  distribution.
- [Study and trial](../concepts/study-and-trial.md) — why `best_trial()` is an
  `Option`.
- [Samplers and schedulers](../concepts/samplers-and-schedulers.md) — where
  `Nsga2` sits among the samplers.
