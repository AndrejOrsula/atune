# Write an objective or an executor

An `Objective` evaluates a trial. An executor is an `Objective` that delegates
evaluation elsewhere; atune's subprocess executor uses the same study loop, so it
inherits its parallelism, retries, budgets, and resume behavior.

## The objective seam

`Objective` has one method: given a trial context, return an `Outcome` — one value
per direction the study declared, so a single-objective study simply has one. It
is `Send + Sync`, because trials may run on several threads, and there is a
blanket implementation for any matching closure, which is how most objectives are
written — the `Ok(…into())` below is an `f64` becoming a one-value `Outcome`:

{{ code_block("rastrigin", section="study") }}

Two entry points take it. `optimize` is bound by a function trait so a closure
needs no type annotation; `optimize_with` takes `&dyn Objective` and is the one to
use for a hand-written implementation, a boxed trait object, or an objective
chosen at run time.

## What the context hands you

| Through the context | For |
|---|---|
| `suggest_*` | Asking for a parameter by name and distribution — the define-by-run path. Resolved through a five-step priority chain: replay, enqueued, single-valued, the sampler's joint draw, then an independent draw. |
| `suggest_declared`, `suggest_open_*` | The study-owned spellings: `suggest_declared` draws a parameter whose range the study already declared (no range restated at the call site), and `suggest_open_f64`/`suggest_open_int` declare a growing range in place ([open search spaces](../concepts/search-spaces.md#open-search-spaces)). On a parameter governed by an open policy, a caller-ranged `suggest_f64` is **refused** — one range, one home. |
| `report`, `should_stop` | Publishing an intermediate value at a `step`, and receiving the scheduler's decision back — or asking for it without reporting. |
| Seeds | The objective's own randomness, and one stream per replicate of a multi-seed fan. |
| Checkpoints | Reading the reference a forked or resumed trial inherited, and recording one for whatever inherits from this trial. A *reference*, never bytes. |
| Constraints | Recording constraint values alongside the objective, for a constrained study. |
| Budget and identity | The trial's number, its ids, and what remains of the study's budget. |

Conditional suggestions reuse a relative draw only when its distribution matches
exactly; otherwise the independent path samples by parameter name and distribution.
See [Search spaces](../concepts/search-spaces.md) for details. Use the context's
seeds for randomness so results remain reproducible.

## Errors are how you reach the other terminal states

An objective does not set a trial's state; the error it returns does.

| Return | The trial becomes |
|---|---|
| `Ok(outcome)` | complete, with those values |
| [`Error::TrialPruned`](../reference/errors.md#errortrialpruned) | pruned, keeping its last intermediate value |
| [`Error::TrialPaused`](../reference/errors.md#errortrialpaused) | paused, keeping its checkpoint reference |
| any other error | failed, with the message kept in the record |
| a Rust panic | is not caught around the objective. In a sequential run it unwinds through the driver; with threaded workers the worker join reports `Error::Storage`. It does not become a failed trial, which may remain `Running` until stale-lease failover. |

Lifecycle observers run after the event commits; a panic propagates without
rolling back that event. In Python, objective exceptions fail the trial.
Application-callback exceptions skip remaining callbacks for that trial, then
the run re-raises the first exception without changing the committed trial state.

The first two are **sentinels, not faults**: `report` returns them, and letting `?`
propagate is the idiomatic path rather than a shortcut — the study listing below
carries the `ctx.report(step, &values)?` call, applied to this curve:

{{ code_block("pruning", section="objective") }}

{{ code_block("pruning", section="study") }}

## The three ways to drive a trial

| Route | Use it when | What you take on |
|---|---|---|
| A closure or an `impl Objective` | The evaluation can happen in this process | Nothing. The loop does the rest. |
| The subprocess executor | The thing to evaluate is a program | A command template and a result convention |
| `ask` / `tell` by hand | The driver has to stay in charge — a submission script, a queue consumer, a notebook | Your own parallelism, retries and panic handling |

`optimize` is a convenience loop over `ask`/`tell`. The handshake retains budget
checks, storage-assigned trial numbers, derived sampler seeds, and batch-persisted
joint samples. A hand-written driver must provide its own parallelism, retries,
and panic boundary.

`tell` has three siblings — `tell_pruned`, `tell_failed` and `tell_paused` — which
are how a hand-rolled driver reaches the states an `Objective` reaches by returning
an error.

There is also a shell-level form of the same handshake: `atune ask` prints a
sampled value and `atune tell` records the result, with the study file as the only
thing between them.
[Tune any program](../howto/tune-any-program.md) is that story end to end, as a
transcript the test suite executes.

## The subprocess executor, and what it asks of a program

The shipped executor spawns a child per trial, feeds it the sampled parameters, and
reads a result back. It lives behind the `system` feature, because spawning a child
is operating-system code that `wasm32` does not have.

Substitution is **argv-level and shell-free**: the child receives an explicit
argument vector, with no shell expansion. Sampled values remain literal arguments.

The contract the child honours has two halves:

| Half | Contract |
|---|---|
| **Output** | The objective is the **last non-empty line** of standard output: a bare number, or JSON with a `value` or `values` field. A line beginning with `{` is parsed as JSON; malformed JSON returns an error instead of being treated as a number. The same line may carry a checkpoint reference and a step. |
| **Exit status** | `0` completes the trial with the parsed value; `42` (configurable) prunes it; anything else, or a fatal signal, fails it with stderr kept in the record. A `0` exit whose output carries no readable objective is a clean failure — a program that succeeded and printed garbage is a bug in the program, recorded as a failed trial, never a crash in the tuner. |

Each child receives its trial id, trial number and objective seed in the
environment. `ATUNE_STUDY` is set when the executor's study-driving `run` method
launches it; an executor used as a plain `Objective` has no study id to pass.
Keys in the reserved exported-parameter namespace are removed from the
inherited environment, and an extra variable in that namespace is dropped with
a `reserved_env_dropped` tracing warning.
Forked or resumed trials also receive a checkpoint reference. Optionally every
sampled parameter is exported for programs that read their configuration from
the environment. Variable names are on the
[environment reference](../reference/environment.md); the handshake is the
subject of [Tune any program](../howto/tune-any-program.md).

The executor does **not** sandbox the child. A subprocess trial runs with the same
privileges, environment and filesystem access as the process that launched it, and
the trust boundary is the one the user already accepted by naming the program.

## Writing your own executor

Implement `Objective` and submit or await work inside `evaluate`. Study parallelism
calls `evaluate` on several threads, so keep the implementation `Send + Sync` and
protect shared clients with a lock or pool.

Suggest parameters through the context; do not sample them yourself. Use
`ask`/`tell` only when atune cannot drive the external system through an objective.

## Where to go next

| If you want to | Go to |
|---|---|
| Tune a program from the shell instead | [Tune any program](../howto/tune-any-program.md) |
| Run each trial on a remote host through spacedeck | [Run trials through spacedeck](../howto/spacedeck-executor.md) |
| Report intermediates and have them acted on | [Prune and schedule](../howto/prune-and-schedule.md) |
| Write a resumable objective for a population | [Population-based training](../howto/population-based-training.md) |
| Understand what a trial is, and its states | [Studies and trials](../concepts/study-and-trial.md) |
| Keep the reproducibility promise in your objective | [Determinism](../concepts/determinism.md) |
| Read the trait, method by method | [Rust API](../api/rust.md) |
