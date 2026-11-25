# Benchmarks

Committed benchmark artifacts, their limits, and how to read them. They do not
establish a general ranking.

The suite also writes a self-contained interactive page with inline charts and
no external assets. The deployed [interactive benchmark page](https://andrejorsula.github.io/atune/latest/bench/)
is the committed `crates/atune_bench/bench/benchmark.html`; a clone can open it
offline.

## What is measured, and what is not

The kurobako suite compares samplers on synthetic single-objective problems,
not multi-fidelity methods, RL workloads, or Python/CLI surfaces. See the
[benchmark README](https://github.com/AndrejOrsula/atune/blob/main/crates/atune_bench/bench/README.md)
for harness and reproduction details, and the [parity gate](../project/contributing.md#the-parity-gate)
for Python/Rust agreement.

Open-space growth and calibration are separate test-gated measurements, not
published results; their tests print the current numbers.

## The kurobako suite

These tables show committed artifacts, not a fresh run. Generated headers give
source and run provenance, but the historical run lacks a complete environment
record. It predates current defaults: `atune-tpe`, `atune-sobol`, `atune-gp`,
and `atune-cmaes` used univariate TPE, sorted-name Sobol, GP-EI random-candidate
search, and CMA-ES without Optuna initialization; the suite now runs these as
`-legacy` arms. The [crate benchmark README](https://github.com/AndrejOrsula/atune/blob/main/crates/atune_bench/bench/README.md#running-it)
documents reproduction and candidate review.

### Cross-problem aggregate

The aggregate uses normalized scores, tied mean ranks and seed-paired win
rates (calculation rules in the benchmark README). The interactive page also
reports per-problem seed-paired Wilcoxon signed-rank tests and promotes against
`kurobako-random` and `optuna-tpe` only if no problem loses at p < 0.05 and at
least half win.

<!-- BEGIN GENERATED BENCHMARK TABLE: cross-problem-aggregate -->
<!-- Source artifact: `crates/atune_bench/bench/summary.json` -->
<!-- Source SHA-256: a4e65cbd2ff7b4374d2cbc31c373be8ee6a86b80c42651c4e87735f70044ae56 -->
<!-- Artifact run: 2026-08-26 at an earlier source revision -->
<!-- Artifact provenance: {"duplicate_seed_studies":[],"problem_versions":["kurobako_problems=0.1.14"],"run":{"commit":null,"date":"2026-08-26"},"seeds":[20260725,20260726,20260727,20260728,20260729,20260730,20260731,20260732,20260733,20260734,20260735,20260736,20260737,20260738,20260739,20260740,20260741,20260742,20260743,20260744],"short_studies":0,"solver_versions":{"atune-auto":"atune_bench=0.1.0","atune-cmaes":"atune_bench=0.1.0","atune-gp":"atune_bench=0.1.0","atune-random":"atune_bench=0.1.0","atune-sobol":"atune_bench=0.1.0","atune-tpe":"atune_bench=0.1.0","kurobako-random":"kurobako_solvers=0.2.2","optuna-cmaes":"optuna=4.9.0, kurobako-py=0.2.1","optuna-qmc":"optuna=4.9.0, kurobako-py=0.2.1","optuna-random":"optuna=4.9.0, kurobako-py=0.2.1","optuna-tpe":"optuna=4.9.0, kurobako-py=0.2.1"},"studies_without_a_finite_value":0} -->
<!-- Environment provenance: {"arch":"unavailable","cpu_count":"unavailable","cpu_model":"unavailable","git_dirty":"unavailable","git_sha":"unavailable","kernel":"unavailable","kurobako_binary":"unavailable","os":"unavailable","packages":{"cmaes":"unavailable","kurobako":"unavailable","numpy":"unavailable","optuna":"unavailable","scipy":"unavailable"},"python":{"executable":"unavailable","version":"unavailable"},"rust_toolchain":"unavailable","schema":"unavailable","timestamp_utc":"unavailable"} -->

| Arm | normalized (0 = best) | mean rank | win rate vs `kurobako-random` | win rate vs `optuna-tpe` | note |
|---|---:|---:|---:|---:|---|
| `atune-gp` | 0.032 | 1.55 | 100% | 94% | |
| `atune-auto` | 0.076 | 1.95 | 100% | 89% | |
| `optuna-cmaes` | 0.236 | 4.64 | 90% | 63% | |
| `atune-tpe` | 0.250 | 4.50 | 93% | 59% | |
| `atune-cmaes` | 0.265 | 4.73 | 88% | 59% | |
| `optuna-tpe` | 0.267 | 4.73 | 90% | — | |
| `optuna-qmc` | 0.674 | 8.00 | 54% | 11% | |
| `atune-sobol` | 0.692 | 8.55 | 48% | 11% | deterministic (ignores the seed) |
| `kurobako-random` | 0.700 | 9.00 | — | 10% | |
| `optuna-random` | 0.729 | 9.09 | 45% | 8% | |
| `atune-random` | 0.730 | 9.27 | 49% | 8% | |
<!-- END GENERATED BENCHMARK TABLE: cross-problem-aggregate -->

Two problems are excluded from that aggregate, and both exclusions are
structural rather than chosen after seeing the result:

- `ln(sigopt/evalset/Ackley(dim=2))` — kurobako's `ln` wrapper evaluates the same
  objective at `ln x`, making this protocol coverage rather than a second
  landscape. Measured agreement: 214 of 220 (arm, seed) cells reached an
  identical final value.
- `sigopt/evalset/Sphere(dim=6, int=[0, 1, 2, 3, 4, 5])` — `atune-cmaes`
  declines spaces without a continuous axis; including this would average the
  other ten arms over a subset that one arm never ran.

### One problem in full

`sigopt/evalset/Ackley(dim=6)`, final best value, lower is better. Here
atune's TPE, CMA-ES and random arms lose to their Optuna counterparts.

<!-- BEGIN GENERATED BENCHMARK TABLE: ackley-dim-6 -->
<!-- Source artifact: `crates/atune_bench/bench/summary.json` -->
<!-- Source SHA-256: a4e65cbd2ff7b4374d2cbc31c373be8ee6a86b80c42651c4e87735f70044ae56 -->
<!-- Artifact run: 2026-08-26 at an earlier source revision -->
<!-- Artifact provenance: {"duplicate_seed_studies":[],"problem_versions":["kurobako_problems=0.1.14"],"run":{"commit":null,"date":"2026-08-26"},"seeds":[20260725,20260726,20260727,20260728,20260729,20260730,20260731,20260732,20260733,20260734,20260735,20260736,20260737,20260738,20260739,20260740,20260741,20260742,20260743,20260744],"short_studies":0,"solver_versions":{"atune-auto":"atune_bench=0.1.0","atune-cmaes":"atune_bench=0.1.0","atune-gp":"atune_bench=0.1.0","atune-random":"atune_bench=0.1.0","atune-sobol":"atune_bench=0.1.0","atune-tpe":"atune_bench=0.1.0","kurobako-random":"kurobako_solvers=0.2.2","optuna-cmaes":"optuna=4.9.0, kurobako-py=0.2.1","optuna-qmc":"optuna=4.9.0, kurobako-py=0.2.1","optuna-random":"optuna=4.9.0, kurobako-py=0.2.1","optuna-tpe":"optuna=4.9.0, kurobako-py=0.2.1"},"studies_without_a_finite_value":0} -->
<!-- Environment provenance: {"arch":"unavailable","cpu_count":"unavailable","cpu_model":"unavailable","git_dirty":"unavailable","git_sha":"unavailable","kernel":"unavailable","kurobako_binary":"unavailable","os":"unavailable","packages":{"cmaes":"unavailable","kurobako":"unavailable","numpy":"unavailable","optuna":"unavailable","scipy":"unavailable"},"python":{"executable":"unavailable","version":"unavailable"},"rust_toolchain":"unavailable","schema":"unavailable","timestamp_utc":"unavailable"} -->

| Arm | best (mean ± sd) | repeats | solver time / study |
|---|---:|---:|---:|
| `atune-auto` | 3.34236 ± 1.15 | 20 | 8122.0 ms |
| `atune-gp` | 3.34236 ± 1.15 | 20 | 7320.8 ms |
| `optuna-tpe` | 8.36072 ± 1.47 | 20 | 585.9 ms |
| `optuna-cmaes` | 8.95716 ± 1.73 | 20 | 118.5 ms |
| `atune-cmaes` | 8.96967 ± 1.14 | 20 | 3.7 ms |
| `atune-tpe` | 10.257 ± 1.93 | 20 | 39.5 ms |
| `optuna-random` | 13.9797 ± 1.55 | 20 | 55.9 ms |
| `atune-random` | 14.5717 ± 1.74 | 20 | 2.7 ms |
| `kurobako-random` | 15.2465 ± 1.51 | 20 | 0.0 ms |
| `atune-sobol` | 15.6586 ± 0 | 20 | 2.1 ms |
| `optuna-qmc` | 15.6586 ± 0 | 20 | 89.6 ms |
<!-- END GENERATED BENCHMARK TABLE: ackley-dim-6 -->

The other twelve per-problem tables are in the same artifact. Read these limits:

- **A `± 0` means unseeded, not reliable.** An unscrambled Sobol sequence
  ignores the seed, so those 20 repeats are one sample shown 20 times.
- **Solver time is reported, never ranked on.** The Optuna arms pay a Python
  round-trip per protocol message that the native arms do not, and the two
  Gaussian-process arms pay a model fit per suggestion.
- **The win-rate baseline is `kurobako-random`**, which shares no code with
  atune, rather than atune's own random arm.
- **Optuna's `GPSampler` is not an arm.** It needs `torch`, which the benchmark
  environment does not carry, so atune's GP arm has no direct counterpart here.

## The in-repo sampler oracle

A separate self-contained oracle runs in the ordinary test gate on standard
problems and three samplers. Its recorded values are also available in
[`oracle.json`](https://github.com/AndrejOrsula/atune/blob/main/crates/atune_bench/bench/oracle.json).

The [crate README](https://github.com/AndrejOrsula/atune/blob/main/crates/atune_bench/README.md#the-self-contained-oracle-runs-in-the-normal-test-gate)
documents the command. Cells are means over eight seeds; dispersion is not
reported.
Final gap to the known optimum, lower is better:

| Problem | `random` | `sobol` | `tpe` |
|---|---:|---:|---:|
| sphere, 2-D | 3.0121e-1 | 0.0000e0 | 5.9029e-4 |
| sphere, 5-D | 5.8348e0 | 0.0000e0 | 4.9250e-1 |
| shifted sphere, 2-D | 3.3623e-1 | 8.2421e-2 | 3.7727e-4 |
| shifted sphere, 5-D | 8.8523e0 | **9.3999e0** | 6.9139e-1 |
| Rastrigin, 2-D | 5.4198e0 | 0.0000e0 | 4.0237e-1 |
| Ackley, 2-D | 9.0886e0 | 0.0000e0 | 9.9977e-1 |
| Branin | 3.4350e-1 | 3.0654e-1 | 5.6728e-2 |

Sobol's `0.0000e0` cells reflect the fixture: four problems are centred at the
origin, and unscrambled Sobol evaluates the domain centre early, reaching the
optimum before search. Shifted variants move the optimum off that grid; Sobol
**loses to random search in 5-D** (bold above) and leads by 3.6962e-2 on Branin.
The crate's quality gate asserts Sobol ordering only where it holds.

The same command ends with a multi-fidelity block: budget 1440 fidelity units,
mean of 8 seeds, quality measured as the true value of the best configuration
re-evaluated at the full budget.

| Problem | `dehb` | `random` | `tpe` |
|---|---:|---:|---:|
| sphere 4-D, ladder \[1, 3, 9\] | 4.1093e-1 (400 evaluations) | 2.8038e0 (160) | 1.1051e-1 (160) |
| Rastrigin 3-D, ladder \[1, 3, 9\] | 3.7679e0 (400) | 1.4250e1 (160) | 2.2134e0 (160) |
| sphere 4-D, ladder \[1, 3, 9, 27\] | 1.1144e0 (252) | 6.5478e0 (54) | 7.5370e-1 (54) |

DEHB loses to full-budget TPE on all three surfaces, but evaluates two to five
times as many configurations at matched fidelity budget. These quality and
count results are descriptive, not a verdict.

## Where to go next

| If you want to | Go to |
|---|---|
| The reasoning behind the RL-oriented features | [RL evidence](rl-evidence.md) |
| Which tool has which capability, with citations | [Prior art](prior-art.md) |
| What atune does that is unusual | [Why atune](why-atune.md) |
| The samplers and schedulers themselves | [Catalog](../reference/catalog.md) |
| To run these gates yourself | [Contributing](../project/contributing.md) |
