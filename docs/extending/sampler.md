# Write a sampler

A sampler answers one question — *what should the next trial try?* — and it is a
**public trait**, not an internal detail: everything a built-in sampler is given,
an out-of-tree sampler is given too. This page goes from nothing to a working,
registered sampler.

The worked example is a real one.
[`examples/rust/custom_sampler.rs`](https://github.com/AndrejOrsula/atune/blob/main/examples/rust/custom_sampler.rs)
implements stratified uniform search, registers it on a study, runs 64 trials
under it, and then *asserts* the property it was written for. It is executed on
every commit by `cargo dev run-examples`, so nothing on this page is a sketch. Run
it yourself with `cargo run -p atune --example custom_sampler`.

!!! note "One tab, not two — implementing the trait is a Rust exercise"
    The Python bindings hand out sampler **handles**: `atune.samplers.Tpe()`
    returns an opaque, frozen object wrapping an `Arc<dyn Sampler>` that was
    built in Rust, and there is no route from a Python class back to the trait.
    So a custom sampler is written in Rust and then *used* from either language.
    That is why this page's blocks have a single tab, and why
    `examples/parity.toml` records this example as unpaired rather than
    pretending a Python arm is coming.

## What the trait asks for

Nine methods, of which **four you must write** and five have defaults that are
already correct for a stateless sampler:

| Method | Required | What it does |
|---|---|---|
| `infer_relative_space` | yes | Names the joint space to sample in one shot. Usually the study's declared schema; a define-by-run study infers it from history, which is why it can fail. An empty schema is legal and means *sample everything independently*. |
| `sample_relative` | yes | Draws that whole space at once — the seam where a sampler models correlations between parameters. Must bind every parameter in the space and nothing else. |
| `sample_independent` | yes | Draws one parameter the relative space did not cover: the fallback for define-by-run code that suggests a name nobody has seen. |
| `reseed` | yes | Reseeds *auxiliary* randomness so two workers do not draw the same numbers. Per-trial seeds arrive through the trial instead, so for a stateless sampler the correct body is empty — and every built-in sampler's body is empty today, because nothing in the study loop calls it. Do not build a design that needs it. |
| `after_trial` | no | Called once a trial reaches a terminal state. Where a history-dependent sampler updates its model. An error here does not fail the trial. |
| `state` | no | The sampler's persistable state, or `None`. The framework writes it to storage so another process can pick the study up. |
| `snapshots_space` | no | Answers whether the sampler takes a one-time snapshot of the space at construction, as `Grid` does. The default `false` is correct unless yours enumerates a fixed set up front — a study that declares an [open search space](../concepts/search-spaces.md#open-search-spaces) refuses a snapshotting sampler at `create`, exactly as it refuses one whose `state()` is `Some` (a model in fixed-box coordinates cannot follow a growing bound). |
| `reads_constraints` | no | Answers whether the sampler reads `FrozenTrial::constraints` on the views it is asked with. Constraint values live in typed per-trial state rather than on the trial record, so a synced view carries none; returning `true` makes the study attach them to every completed and pruned trial, one state read per newly synced trial. The default `false` keeps the view raw. `after_trial` receives the finishing trial's constraints either way, which is how `Nsga2` gets them. |
| `restore_state` | no | Called **once**, before any sampling, when a study is created or resumed. |

The trait is object-safe and `Send + Sync`: a study holds one `Arc<dyn Sampler>`
and calls it from every worker thread. Any interior mutability therefore goes
behind a lock — and a sampler that needs none is a better sampler.

**What to import**, since the excerpts below begin after the example's own `use`
block. Against `atune_core` — the normal dependency for a plugin —
`atune_core::prelude::*` covers the trait and every type in its signatures, and
the two names it does not carry are `atune_core::seed::seed_for_name` (the
per-name mixing, deliberately one path segment away) and
`atune_core::study::Study`, which you need to *run* a study in a test of your
sampler. Against the facade, as the example does, `atune::prelude::*` carries
`Study`, `StudyView` and the built-ins, and `Assignment` and `TrialMeta` come
from `atune::{space, trial}`.

## The implementation

`Stratified` splits each parameter's support into `k` equal strata and sends
trial *n* into stratum *n* mod *k*, jittered inside it. Sixteen uniform draws can
easily leave a third of a range unvisited; sixteen draws in eight strata cannot.

{{ code_block("custom_sampler", section="sampler") }}

Three things in there are the trait's real requirements rather than this
sampler's taste, and getting any of them wrong produces a sampler that works and
is not reproducible:

1. **Derive determinism, never store it.** Each trial arrives with a
   `sampler_seed` that is already a pure function of `(study seed, trial number)`. Mixing it with the parameter *name* through `seed_for_name` — the
   derivation `Random` uses — makes a value depend on `(study seed, trial number, parameter name)` and on nothing else: not on the worker that ran the trial,
   not on the order the space is iterated in, not on which *other* parameters
   exist. **Those are the only two randomness inputs you get**: the trial's own
   seed and the parameter's name, plus the trial *number* as an index. The study
   view carries the directions, the declared space and the trials — not the study
   seed — so a draw that has to be correlated with *another* trial's draw can only
   get there by reading that trial's recorded value back out of the view, which
   costs you the stateless row of the table below. Know which you are building
   before you write it.
1. **Do not draw sequentially.** A sampler that pulls its values from one
   per-trial stream changes every parameter's value when the search space gains,
   loses or reorders a parameter, silently invalidating a study's history.
   Per-name derivation is what buys stability under a space edit.
1. **Sample the unit interval, not the parameter.** All the awkwardness — log
   scaling, step snapping, integer rounding, categorical labels — lives in
   `Distribution::from_unit`, so a sampler produces an `f64` in `[0, 1)` and lets
   the distribution do the rest. It is also why this sampler works unchanged for
   an int, a bool or a categorical parameter, without a single branch on kind.

## Registering it

One line. The builder takes an `Arc<dyn Sampler>`, and your type goes exactly
where `Tpe` or `Random` would — there is no registry to add to, no attribute to
apply, and nothing to rebuild inside atune:

{{ code_block("custom_sampler", section="register") }}

## Proving it

A sampler that runs is not a sampler that works. This one reads the stratum back
out of the **stored** parameters — `to_unit` is `from_unit`'s inverse — so the
check tests what the study recorded rather than what the sampler believes:

{{ code_block("custom_sampler", section="check") }}

That is the shape worth copying: state the property your sampler exists for, then
assert it from storage. Coverage, spacing, population invariants and "every
configuration exactly once" are all reachable this way, and none of them needs
access to atune's internals.

## Say which determinism grade you are

Every sampler in this repository states its own standing, and yours should too,
because a user cannot infer it from the outside:

| Grade | The promise | Yours if |
|---|---|---|
| **Stateless** | The assignment for trial *n* is a pure function of `(study seed, n, space)`. A 16-worker study evaluates exactly the configuration set a 1-worker study does. | You read only the trial's metadata and the space. `Stratified`, `Random`, `Grid` and `Qmc` are here. |
| **History-dependent** | Single worker, fixed seed: reproducible. Several workers: *replayable* — the recorded history explains every draw, but a rerun may differ because which trials had finished when you were asked is thread scheduling. | You read the study view. `Tpe`, `GpEi` and `Carbs` are here. |
| **Stateful** | The same as history-dependent, plus: a study torn down and resumed must reproduce, bit for bit, what a never-closed study would have sampled next. | You carry something that cannot be recomputed from history. `Dehb`, `Nsga2` and `Cmaes` are here. |

The boundary is not a formality — [Determinism](../concepts/determinism.md) is
the contract, and the difference between the first row and the other two is
whether a user may parallelise your sampler and still expect the same study.

## If you keep state

Do not keep it where the framework cannot see it. Return it from `state` as a
typed, versioned blob and take it back in `restore_state`; the framework persists
it under the study's sampler scope and hands it back on resume. The two must
round-trip **exactly**, and a blob whose version you no longer understand is an
error to report, not a struct to guess at.
Call `StateBlob::ensure_schema` before decoding: it refuses a blob from another
sampler, or at a version you do not migrate, as
[`Error::Incompatible`](../reference/errors.md#errorincompatible), the variant
every built-in restore uses for persisted state it cannot read.

That is the whole reason state is data here rather than object innards: a pickled
sampler cannot cross a process boundary, and a study that resumes with a
half-restored population is worse than one that refuses to resume.

## Where your sampler is allowed to live

For dependency and feature choices that keep a plugin usable in wasm builds, see
[Publish a plugin crate](publishing-a-plugin-crate.md).

## Errors, and what they mean to the loop

Sampling is fallible on purpose: an infallible draw would force implementations
to panic when a space is exhausted, and a panicking sampler takes the study down
with it. Return [`Error::Sampler`](../reference/errors.md#errorsampler) for a
failure to draw,
[`Error::SpaceExhausted`](../reference/errors.md#errorspaceexhausted) when an
exhaustive sampler has handed out every configuration — a normal end to a study,
not a fault — and
[`Error::InvalidSpace`](../reference/errors.md#errorinvalidspace) from your
*constructor* for a configuration that can never work, so it fails where the user
wrote it rather than inside a worker thread.

## Where to go next

| If you want to | Go to |
|---|---|
| Understand the seam before implementing it | [Samplers and schedulers](../concepts/samplers-and-schedulers.md) |
| Know exactly what determinism promises | [Determinism](../concepts/determinism.md) |
| Decide a running trial's *fate* instead of its parameters | [Write a scheduler](scheduler.md) |
| Ship it as a crate someone can depend on | [Publish a plugin crate](publishing-a-plugin-crate.md) |
| Read the trait, method by method | [Rust API](../api/rust.md) |
