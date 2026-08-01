# Search spaces

A **search space** is the set of configurations a study is allowed to consider:
one entry per parameter, each saying what values that parameter may take. It is
the most consequential thing you write. A sampler can only be as good as the
space it searches, and the two most common ways to get a bad result out of an
optimiser are a bound that excludes the answer and a scale that hides it.

This page is language-neutral: it names each concept and then how each language
spells it.

## The four kinds of parameter

There are exactly four, and they do not collapse into each other. A boolean is
not an integer that happens to be 0 or 1, and a category is not a small integer
— keeping them distinct is what lets a sampler treat each one correctly.

| Kind | What it holds | Rust | Python |
|---|---|---|---|
| Float | A real number in `[low, high]` | `suggest_f64(name, low..=high, scale)` | `suggest_float(name, low, high, log=…, step=…)` |
| Integer | A whole number in `[low, high]` | `suggest_int(name, low..=high, scale)` | `suggest_int(name, low, high, log=…, step=…)` |
| Categorical | One of a fixed, ordered list of labels | `suggest_cat(name, &choices)` | `suggest_categorical(name, choices)` |
| Boolean | `true` or `false` | `suggest_bool(name)` | `suggest_bool(name)` |

Here are three of them in one objective, taken from a real example — a float
width, an integer depth and a float learning rate:

{{ code_block("multiobjective", section="objective") }}

A categorical parameter stores the **index** of the chosen label, not the label
itself, and the labels live once in the space — so a trial's record does not carry
a copy of the vocabulary. What it does carry is the distribution it was drawn
from, and the recorded choice list is compared *element by element* against the
one you offer next time. Editing that list at all — renaming a label as much as
adding or removing one — is therefore a different parameter as far as an existing
study is concerned, and it is refused rather than reinterpreted.

## Scale

Every numeric parameter is drawn on one of two scales, and picking the wrong one
is the single most common way to waste a budget.

- **Linear** — uniform in the value. Correct for a width, a batch size, a
  number of layers.
- **Logarithmic** — uniform in the logarithm of the value. Correct for anything
  whose *ratio* matters rather than whose difference does: a learning rate, a
  regularisation coefficient, a discount's complement. On a linear scale, half
  of a range from `1e-5` to `1e-1` sits above `0.05`, and a learning-rate search
  spends half its budget there for no reason.

Rust names the scale explicitly (`Scale::Linear`, `Scale::Log`); Python takes
`log=True`. Two rules follow from what a logarithm is:

- **A logarithmic parameter needs a strictly positive lower bound.** Zero is not
  in the domain, and asking for it is rejected rather than clamped.
- **A parameter cannot be both logarithmic and stepped.** A grid in the value
  and a uniform draw in its logarithm describe different distributions, so
  combining them is refused.

## Steps, and where the top of a stepped range goes

A step turns a continuous range into a grid, anchored at `low`. There is one
behaviour worth knowing before it surprises you: **the upper bound is snapped
down onto the grid**. A float parameter over `0.0..=11.0` with step `3.0` holds
the points 0, 3, 6, 9 — and records its high as 9, not 11, because 11 is not a
point the parameter can take. Anything else would leave the space claiming a
value it can never produce.

## Two ways to write a space, and a third for configuration files

**Define-by-run** is the default and is what every example on this site uses.
There is no separate declaration: the first `suggest_*` call for a name *is* the
declaration. It creates that parameter's distribution, samples it, and records
both on the trial; a second call for the same name inside the same trial replays
the stored value rather than drawing again.

The consequence people like is that a space can depend on the trial. The
consequence people forget is that a space defined this way is only known
retrospectively — the study infers what the parameters were from what has been
suggested so far.

**A declared space** is the other way, and it is Rust-only today. A struct with
one field per parameter and a `#[derive(Space)]` on it produces the space, the
decoding from an assignment and the encoding back, with the bounds written as
[attributes](../reference/space-dsl.md#the-derivespace-attributes) next to the
fields they belong to. When a study is given a declared space up front, the
sampler works from the exact space rather than from an inference over history.

**A string form** exists for spaces that come from configuration rather than from
code — a TOML file, a command-line flag. One line of text per parameter, which is
what the CLI's [`--param`](../reference/cli.md#atune-run) flag and
[Tune any program](../howto/tune-any-program.md) take; its
[grammar](../reference/space-dsl.md#the-string-dsl) is generated from the parser
that implements it, so what is written down and what is accepted cannot drift
apart.

All three routes lower to the same distributions, and none of them is a second
implementation — which is what makes them interchangeable rather than merely
similar. A space is not a second-class citizen for having arrived as text, and the
choice between the three is about where the space is *written*: in the objective
that consumes it, in a type you already have, or in a file someone else edits.

## Conditional parameters

atune has no `enabled_if`. A parameter is not declared active only when another
parameter takes a particular value, and neither the derive attributes nor the
string form has a spelling for it.

What works instead is define-by-run: put the branch in the objective, and simply
do not call `suggest_*` for the arm you did not take. A trial that never
suggested `momentum` has no `momentum`, and the study accepts that a trial's
parameters are a subset of what other trials suggested. This is less expressive
than a declared conditional space — a sampler cannot reason about a branch it
only learns about after the fact — and it is the honest state of things today.

## What a trial's parameters actually are

The parameters of one trial are a map from name to typed value, and the map is
**always iterated in sorted name order**. That is not a formatting preference:
several things downstream — the printed parity block, the derived
per-parameter seeds, the on-disk record — would otherwise depend on the order a
hash map happened to produce, which is exactly the kind of dependency that makes
a "reproducible" run irreproducible. See [Determinism](determinism.md).

Each value carries its kind with it, so a boolean `true` is never confused with
the integer `1`, and a categorical index is never read as a number to do
arithmetic on.

## When a space is wrong

Every route into a space validates it, and the validation happens in the
distribution constructors rather than in any one route — which is why a space
written as text, as attributes or by `suggest_*` is held to exactly the same
standard. What is worth carrying in your head is that a space can be wrong in
three *distinguishable* ways, and which error you get says where to look:

- **The space itself is malformed** — a bound that cannot be satisfied, a name
  used twice, a scale that contradicts a bound. That is
  [`Error::InvalidSpace`](../reference/errors.md#errorinvalidspace), and its
  message names the parameter and what is wrong with it.
- **A value does not fit the space** it is checked against:
  [`Error::OutOfRange`](../reference/errors.md#erroroutofrange), naming the
  parameter. The space is fine; something handed it a value it cannot hold.
- **A parameter contradicts what the study already recorded** under that name:
  [`Error::Incompatible`](../reference/errors.md#errorincompatible). This is the
  one that catches an edited space run against an old study, and the reference
  says exactly which edits survive and which do not.

A fourth case never becomes an error at all: a malformed `#[space(...)]`
*attribute* is [a compile error](../reference/space-dsl.md#what-is-a-compile-error)
with a span, so the derive route rules out at build time what the other two can
only reject at run time.

## Where to go next

| If you want to | Go to |
|---|---|
| Write your first one | [Your first study](../tutorial/first-study.md) |
| See who draws from the space | [Samplers and schedulers](samplers-and-schedulers.md) |
| Give a space to a program from the shell | [Tune any program](../howto/tune-any-program.md) |
| Read the string form's grammar | [Search-space DSL](../reference/space-dsl.md#the-string-dsl) |
| Read the derive's attribute grammar | [`#[derive(Space)]` attributes](../reference/space-dsl.md#the-attribute-grammar) |
| Look up an error you hit | [Error reference](../reference/errors.md) |
