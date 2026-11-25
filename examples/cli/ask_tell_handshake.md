## Let your own script drive the search

Use `ask` and `tell` when a script or scheduler must control execution. Call
`ask` once per parameter with the same study path, evaluate the trial, then pass
its objective to `tell`. This example uses `demo.atj` and the thermostat gains
`kp` and `ki`. The journal and `.session` sidecar preserve the handoff between
calls; no service stays running.

### Ask, work, tell

`ask` prints the value and nothing else, so a shell can capture it whole —
`kp=$(atune ask --study demo.atj kp 'uniform(0.05, 1.0)')`:

```console
$ atune ask --study demo.atj --seed 11 kp 'uniform(0.05, 1.0)'
0.3650201584099485

```

The first call creates the study and trial 0, then leaves it *running*. A second
`ask` for `ki` joins that trial, so the job can collect its parameters one at a
time:

```console
$ atune ask --study demo.atj ki 'loguniform(1e-4, 1e-1)'
0.00011756568922611931

```

The atomic, versioned `demo.atj.session` pointer identifies the storage, study,
trial, worker, owner epoch, and sampler. One worker needs no environment setup:

```console
$ atune trials --study demo.atj
    #  state      objective       params
    0  running    —               ki=0.00011756568922611931, kp=0.3650201584099485

```

Run the job with the sampled values, then report its measured objective:

```console
$ atune tell --study demo.atj 1.31
atune tell: trial#0 = 1.31

```

`tell` completes the trial and clears `demo.atj.session`; the journal remains
the durable study record, and the next `ask` starts a new trial.

### Without `--study`

Set `$ATUNE_JOURNAL` to use the same study without repeating `--study`. This
starts trial 1:

```console
$ ATUNE_JOURNAL=demo.atj atune ask kp 'uniform(0.05, 1.0)'
0.8369260734175626

```

```console
$ ATUNE_JOURNAL=demo.atj atune ask ki 'loguniform(1e-4, 1e-1)'
0.022329069579134688

```

By default, `ask` samples with `random`. Each draw depends only on the trial's
sampler seed, parameter name, and distribution; the sampler seed derives from
the study seed and trial number. The same trial therefore gets the same values
across machines and call order.

`--sampler tpe` rebuilds proposals from recorded trials on each `ask`. GP-EI
needs a declared search space; without one, it draws as `random` does. `tell`
runs sampler/scheduler terminal callbacks and durable finalization as the library
does. The standalone CLI supports samplers that persist no per-call state and has
no report-driven scheduler. Use `atune run` or the library for stateful samplers
or pruning. Standalone `ask --sampler cmaes` is refused; a child of
`atune run --sampler cmaes` can ask for undeclared parameters through independent
draws, without changing CMA-ES state.

### Several workers

`demo.atj.session` coordinates one worker at a time. For concurrent workers, use
`atune run --parallel …` or the library. If standalone `ask`s race, the later
claim is retired with "rerun to join it"; the rerun joins the first trial. Each
`atune run` child inherits a fenced handoff (`ATUNE_STUDY`, `ATUNE_TRIAL`,
`ATUNE_TRIAL_WORKER`, `ATUNE_TRIAL_EPOCH`, `ATUNE_SAMPLER`) that limits nested
`ask`/`tell` to that owner epoch. A numeric `ATUNE_TRIAL` alone is refused.

For this standalone second trial, the durable pointer is still the owner:

```console
$ atune tell --study demo.atj 0.98
atune tell: trial#1 = 0.98

```

`atune run` also exports `ATUNE_TRIAL_NUMBER` and `ATUNE_SEED`. A child that
wants sampled values from the environment rather than its argument list can ask
`run` for them with `--export-params`.

### When there is no trial to tell

A second `tell` has no current trial and is refused unless the command inherits
a complete owner handoff:

```console
$ atune tell --study demo.atj 0.5
? 2
atune: no current trial: run `atune ask` first or inherit its complete owner handoff

```

### Two trials, one study

The completed trials form an ordinary study, readable with the usual commands:

```console
$ atune trials --study demo.atj
    #  state      objective       params
    0  complete   1.31            ki=0.00011756568922611931, kp=0.3650201584099485
    1  complete   0.98            ki=0.022329069579134688, kp=0.8369260734175626

```

```console
$ atune best --study demo.atj
best trial #1: f = 0.98
  ki = 0.022329069579134688
  kp = 0.8369260734175626

```
