# Write a sampler

A sampler chooses parameter values for each trial through the same public trait
used by built-ins. This page shows how to implement and register one.

The runnable example
[`examples/rust/custom_sampler.rs`](https://github.com/AndrejOrsula/atune/blob/main/examples/rust/custom_sampler.rs)
implements stratified uniform search, registers it, and checks its property over
64 trials. CI runs it with `cargo dev run-examples`; run it with
`cargo run -p atune --example custom_sampler`.

!!! note "One tab, not two — implementing the trait is a Rust exercise"
    The Python bindings expose sampler handles built in Rust, not a route from
    Python classes to the trait. Implement the sampler in Rust, then use it from
    either language; this example has no Python implementation.

## What the trait asks for

Nine methods, of which **four you must write** and five have defaults that are
already correct for a stateless sampler:

| Method | Required | What it does |
|---|---|---|
| `infer_relative_space` | yes | Names the joint space to sample in one shot. Usually the study's declared schema; a define-by-run study infers it from history, which is why it can fail. An empty schema is legal and means *sample everything independently*. |
| `sample_relative` | yes | Draws that whole space at once — the seam where a sampler models correlations between parameters. Must bind every parameter in the space and nothing else. |
| `sample_independent` | yes | Draws one parameter the relative space did not cover: the fallback for define-by-run code that suggests a name nobody has seen. |
| `reseed` | yes | Reseeds *auxiliary* randomness so two workers do not draw the same numbers. Per-trial seeds arrive through the trial instead, so for a stateless sampler the correct body is empty — and every built-in sampler's body is empty or only forwards to its inner samplers today, because nothing in the study loop calls it. Do not build a design that needs it. |
| `after_trial` | no | Called once a trial reaches a terminal state. Where a history-dependent sampler updates its model. An error here does not fail the trial. |
| `state` | no | The sampler's persistable state, or `None`. The framework writes it to storage so another process can pick the study up. |
| `snapshots_space` | no | Answers whether the sampler takes a one-time snapshot of the space at construction, as `Grid` does. The default `false` is correct unless yours enumerates a fixed set up front — a study that declares an [open search space](../concepts/search-spaces.md#open-search-spaces) refuses a snapshotting sampler at `create`, exactly as it refuses one whose `state()` is `Some` (a model in fixed-box coordinates cannot follow a growing bound). |
| `reads_constraints` | no | Answers whether the sampler reads `FrozenTrial::constraints` on the views it is asked with. Constraint values live in typed per-trial state rather than on the trial record, so a synced view carries none; returning `true` makes the study attach them to every completed and pruned trial, one state read per newly synced trial. The default `false` keeps the view raw. `after_trial` receives the finishing trial's constraints either way, which is how `Nsga2` gets them. |
| `restore_state` | no | Called **once**, before any sampling, when a study is created or resumed. |

The trait is object-safe and `Send + Sync`; a study calls one `Arc<dyn Sampler>`
from every worker. Protect interior mutability with a lock.

**What to import**, since the excerpts below begin after the example's own `use`
block. A plugin that implements the core seam imports its trait and signature
types from their owning modules, plus `atune_core::seed::seed_for_name` for
per-name mixing and `atune_core::study::Study` to run a study in a test. A
facade user imports `Study`, `StudyView` and built-ins from `atune`, and
`Assignment` and `TrialMeta` from `atune::{space, trial}`. The runnable example
shows the explicit imports while depending on the facade alone.

## The implementation

`Stratified` splits each parameter's support into `k` equal strata and sends
trial *n* into stratum *n* mod *k*, jittered inside it. Sixteen uniform draws can
easily leave a third of a range unvisited; sixteen draws in eight strata cannot.

{{ code_block("custom_sampler", section="sampler") }}

Keep these three rules for reproducible sampling:

1. **Derive determinism, never store it.** `sampler_seed` derives from the study
   seed and trial number. Mix it with the parameter name via `seed_for_name` so a
   draw is independent of worker, iteration order, and other parameters. To
   correlate across trials, read recorded values from the study view; that makes
   the sampler history-dependent.
1. **Do not draw sequentially.** A shared per-trial stream makes values change
   when parameters are added, removed, or reordered. Per-name derivation avoids
   that drift.
1. **Sample the unit interval, not the parameter.** Return an `f64` in `[0, 1)`;
   `Distribution::from_unit` handles scaling, snapping, rounding, and categories.

## Registering it

Pass your implementation as `Arc<dyn Sampler>` to the study builder:

{{ code_block("custom_sampler", section="register") }}

## Proving it

The example reads the stratum back from stored parameters (`to_unit` inverts
`from_unit`), checking the study's recorded result:

{{ code_block("custom_sampler", section="check") }}

Test the property your sampler promises using stored results; this needs no
access to atune internals.

## Say which determinism grade you are

Every sampler in this repository states its own standing, and yours should too,
because a user cannot infer it from the outside:

| Grade | The promise | Yours if |
|---|---|---|
| **Stateless** | The assignment for trial *n* is a pure function of `(study seed, n, space)`. A 16-worker study evaluates exactly the configuration set a 1-worker study does. | You read only the trial's metadata and the space. `Stratified`, `Random`, `Grid` and `Qmc` are here. |
| **History-dependent** | Single worker, fixed seed: reproducible. Several workers: *replayable* — the recorded history explains every draw, but a rerun may differ because which trials had finished when you were asked is thread scheduling. | You read the study view. `Tpe`, `GpEi` and `Carbs` are here. |
| **Stateful** | The same as history-dependent, plus: a study torn down and resumed must reproduce, bit for bit, what a never-closed study would have sampled next. | You carry something that cannot be recomputed from history. `Dehb`, `Nsga2`, `Nsga3` and `Cmaes` are here. |

See [Determinism](../concepts/determinism.md) for the full contract and how each
grade behaves under parallelism.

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

Persisted state is data so it can cross process boundaries; refuse incompatible
state rather than resuming with a partial model.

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
