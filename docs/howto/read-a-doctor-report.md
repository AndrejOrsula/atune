# Read a doctor report

Run `atune doctor --study <path>` to find choices that may waste trials. It reads completed trials without changing the study.

## The findings

| Finding | Meaning | Action |
|---|---|---|
| Boundary pressure | Good trials cluster at a declared bound | Widen it, or declare it [open](../concepts/search-spaces.md#open-search-spaces) |
| Scale mismatch | A linear or logarithmic scale fits better | Change scale in a new study; history cannot transfer across the distribution change |
| Inert | A parameter has negligible PED-ANOVA importance | Fix it to a useful value and spend budget elsewhere |
| Interior | Good trials sit well inside the range | Optionally narrow the range |
| Growth stopped | An open bound stopped at a limit or safety brake | Review the named reason before changing the limit |
| Sampler mismatch | The configured sampler does not fit the realised study | Choose a sampler for the next run |
| Budget starved | Too few completed trials for the configured sampler | Run more trials or tune fewer parameters |

At least eight completed trials are required; `Inert` needs 32. A safety-braked open bound reports `Growth stopped`, avoiding conflicting boundary advice. Checks below these thresholds appear under *Not checked*.

## A worked example

```console
$ atune doctor --study demo.atj --sampler tpe
24 completed trial(s), 1 finding(s) that likely cost you budget:

! x
  x's upper bound (uniform(0, 100)) is crowded
  Fix: widen x's upper bound and re-run
  Try: x=uniform(0, 200)
```

The `Try:` value replaces `--param`. Widening starts a new study; transfer completed trials if you need to keep them.

## Reading it by script

Exit status is `0` with no findings and `3` when findings are reported (`2` means usage error; `1` means another failure):

```sh
atune doctor --study nightly.atj --sampler tpe
```

For structured output, use `--format json`. Each finding has `{parameter, message, fix, rule}`; `rule.kind` identifies the measurement and rule-specific fields hold its values. Unrun checks appear in `unchecked` as `{kind, reason}`. The shape is stable; prose may change.

```console
$ atune doctor --study demo.atj --sampler tpe --format json | jq '.findings[] | {parameter, kind: .rule.kind}'
{
  "parameter": "x",
  "kind": "BoundaryPressure"
}
```

Python's `study.diagnose(sampler="tpe")` returns the same data as a dict.

## Naming the sampler

The journal does not store the sampler. Pass `--sampler` to check for a mismatch or starved budget; without it, those checks are unchecked and the rest still run.

## No declared space required

It uses recorded trials and any persisted growth policy. It supports define-by-run and imported Optuna studies.

## What doctor does not do

Rust users can use `atune::transfer::seed_study` to carry completed trials into a new study.

## Where to go next

| To | Read |
|---|---|
| Look up doctor flags | [CLI reference](../reference/cli.md#atune-doctor) |
| Understand boundary findings | [Search spaces](../concepts/search-spaces.md#reading-a-boundary-finding) |
| Import a study from Optuna | [Optuna interop](optuna-interop.md) |
| Inspect all trials | [Inspect a study](inspect-a-study.md) |
| Add trials | [Resume and scale](resume-and-scale.md) |
