# Studies and trials

A **study** is an optimization run and its durable history. A **trial** is one
evaluation of one configuration. Samplers propose trial parameters; schedulers
act on intermediate results; storage keeps the study and its trials.

This page is language-neutral, with Rust and Python spellings where useful.

## A study

A study specifies what to optimize, where to store results, how to propose
configurations and when to stop. Its defaults are:

| Setting | Default |
|---|---|
| Name and seed | Name supplied by you; seed `0` |
| Objective direction | One `Minimize` direction |
| Search space | No predeclared space |
| Metrics and resource unit | Unnamed metrics; resources counted in steps |
| Storage | In memory; data disappears when the process ends |
| Sampler and scheduler | `Random`; `NopScheduler` |
| Clock, budget and parallelism | System clock (`system` feature) or manual clock at 0; no budget; one worker |

Here is a study in each language:

{{ code_block("rastrigin", section="study") }}

A study lives in storage; a handle is one worker's connection to it. Multiple
handles can drive the same study through storage. Durable storage lets a later
process resume it; see [Resume and scale](../howto/resume-and-scale.md).
Directions are a list, so multiple objectives are supported. Ask for a Pareto
front instead of a single best trial; see
[Multi-objective and constraints](../howto/multi-objective-and-constraints.md).

## A trial

A trial records one evaluation, its parameters, results and lifecycle. Its
number and id serve different purposes:

| Identifier | Scope and guarantee | Use |
|---|---|---|
| Trial **number** | Contiguous from 0 within a study; assigned safely by storage | Ordering and deterministic seeding |
| Trial **id** | Storage-global, opaque, may have gaps | Addressing a stored trial |

Seeds use the number, not the id. A finished trial is exposed as an immutable
`FrozenTrial` with its state, parameters and distributions, objective and
intermediate values, timestamps, and applicable parent or per-seed results.
User attributes are JSON; keys under `atune:` are reserved for interoperability
metadata.

## The states a trial moves through

| State | Meaning |
|---|---|
| `Waiting` | Created; no worker has started it. |
| `Running` | A worker is evaluating it. |
| `Paused` | Suspended with a checkpoint reference; may resume. |
| `Complete` | Finished successfully. |
| `Pruned` | Stopped early by a scheduler. |
| `Failed` | Stopped by an error, recorded on the trial. |

`Complete`, `Pruned` and `Failed` are terminal. A losing worker race is
reported as a lost race, not as a storage error. Failover keeps the failed
trial's history and may enqueue a replacement with a new number. Durable
backends record state transitions; for the journal representation see
[transition records](../reference/journal-format.md#kind-transition).

- A pruned trial's value is its last intermediate value, unless imported or
  created with explicit values.
- A failed trial remains inspectable but is not used by samplers.
- A trial's number is never reused, even if it never started.

## The budget

A study can have three independent limits: maximum trial count, total resource
fidelity and wall-clock deadline. It stops asking for work when any limit binds.
The trial count is reserved atomically across handles and includes durable
records whose startup later fails. Fidelity is an ask-time signal based on
reported work, not an atomic reservation; in-flight trials can exceed it.
Deadlines use the study's configured clock.

`stop_handle()` (Python `study.stop()`) stops future asks from that handle; it is
not persisted. `target_value` stops a single-objective study when its feasible
best result reaches the target. Limits are checked when a trial is requested,
so running objectives finish unless they check the budget or stop flag.

## Reading a study back

| You want | Rust | Python |
|---|---|---|
| The best trial | `study.best_trial()?` | `study.best_trial` |
| Every trial | `study.view()?` and its filters | `study.trials` |
| Trials in a state | View filters | `study.get_trials(states=["complete"])` |
| Pareto front | `study.pareto_front()?` | `study.pareto_front()` or `study.best_trials` |
| Analysis table | View iterators | `study.trials_dataframe()` |

There is no single best trial for multiple objectives. Samplers use completed
and pruned trials, not failed ones.

## Where to go next

| If you want to | Go to |
|---|---|
| Run one, in order, from nothing | [Your first study](../tutorial/first-study.md) |
| Know what a parameter can be | [Search spaces](search-spaces.md) |
| Know who proposes and who prunes | [Samplers and schedulers](samplers-and-schedulers.md) |
| Keep a study past the process that made it | [Storage](storage.md) |
| Read a finished study from the shell | [Inspect a study](../howto/inspect-a-study.md) |
| See a trial's whole life as records on disk | [Journal format](../reference/journal-format.md#the-operations) |
| Look up an error a trial failed with | [Error reference](../reference/errors.md) |
