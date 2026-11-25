# Read a doctor report

Run `atune doctor --study <path>` to find search-space choices that may waste trials. It reads completed trials and does not change the study.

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

The doctor needs at least eight completed trials. Inert findings also require 32. A braked open bound reports `Growth stopped` instead of conflicting boundary-pressure advice. Below the thresholds, skipped checks appear under *Not checked*.

## A worked example

```console
$ atune doctor --study demo.atj --sampler tpe
24 completed trial(s), 1 finding(s) that likely cost you budget:

! x
  x's upper bound (uniform(0, 100)) is crowded
  Fix: widen x's upper bound and re-run
  Try: x=uniform(0, 200)
```

The `Try:` value is a suggested replacement you can pass back to `--param`. It is advice only; widening and rerunning starts a new study unless you transfer completed trials from the old one.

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

Sampler mismatch and budget-starved checks need the sampler, which is runtime configuration and is not stored in the journal. Pass `--sampler` when known; without it those checks are listed as unchecked. Other findings still run.

## No declared space required

The doctor uses recorded trials and any persisted growth policy. It also works on define-by-run studies and imported Optuna studies. Imported studies do not record a sampler, so sampler-specific checks remain unchecked.

## What doctor does not do

Findings are advice; nothing is applied automatically. Changing a parameter's scale starts new history for that parameter. Rust users can use `atune::transfer::seed_study` to carry completed trials into a new study.

## Where to go next

| To | Read |
|---|---|
| Look up doctor flags | [CLI reference](../reference/cli.md#atune-doctor) |
| Understand boundary findings | [Search spaces](../concepts/search-spaces.md#reading-a-boundary-finding) |
| Import a study from Optuna | [Optuna interop](optuna-interop.md) |
| Inspect all trials | [Inspect a study](inspect-a-study.md) |
| Add trials | [Resume and scale](resume-and-scale.md) |
