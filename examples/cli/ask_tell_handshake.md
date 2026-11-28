## Drive the search yourself with `ask` and `tell`

Use `atune ask` and `atune tell` when your own script runs the experiment: ask
for each parameter, run the experiment, then tell atune its score. Everything is
stored in the study file, so no atune process stays running between commands.

### Ask for parameters

`atune ask` prints only the value, so a script can capture it with
`kp=$(atune ask --study demo.atj kp 'uniform(0.05, 1.0)')`. The first call
creates the study `demo.atj` and starts trial 0:

```console
$ atune ask --study demo.atj --seed 11 kp 'uniform(0.05, 1.0)'
0.3650201584099485

```

The next `ask` adds a second parameter to the same trial:

```console
$ atune ask --study demo.atj ki 'loguniform(1e-4, 1e-1)'
0.00011756568922611931

```

Trial 0 now has both parameters and is running:

```console
$ atune trials --study demo.atj
    #  state      objective       params
    0  running    —               ki=0.00011756568922611931, kp=0.3650201584099485

```

### Report the score

Run the experiment with those values, then report its score:

```console
$ atune tell --study demo.atj 1.31
atune tell: trial#0 = 1.31

```

`tell` completes the trial. The next `ask` starts trial 1.

### Skip `--study`

Set `ATUNE_JOURNAL` to the study file instead of repeating `--study`:

```console
$ ATUNE_JOURNAL=demo.atj atune ask kp 'uniform(0.05, 1.0)'
0.8369260734175626

$ ATUNE_JOURNAL=demo.atj atune ask ki 'loguniform(1e-4, 1e-1)'
0.022329069579134688

$ atune tell --study demo.atj 0.98
atune tell: trial#1 = 0.98

```

A `tell` without a running trial is refused:

```console
$ atune tell --study demo.atj 0.5
? 2
atune: no current trial: run `atune ask` first or inherit its complete owner handoff

```

### Read the results

The trials form an ordinary study, so the usual commands read it:

```console
$ atune trials --study demo.atj
    #  state      objective       params
    0  complete   1.31            ki=0.00011756568922611931, kp=0.3650201584099485
    1  complete   0.98            ki=0.022329069579134688, kp=0.8369260734175626

$ atune best --study demo.atj
best trial #1: f = 0.98
  ki = 0.022329069579134688
  kp = 0.8369260734175626

```

### Good to know

- `ask` samples at random by default. A value depends only on the seed, the
  trial number, the parameter name and its range, not on the order of the
  calls. `--sampler tpe` proposes values from the finished trials. `cmaes`
  needs `atune run`.
- The pending trial is tracked in `demo.atj.session` next to the study, which
  supports one script at a time. For several workers, use
  `atune run --parallel` or the Rust or Python library.
- A program started by `atune run` can call `atune ask` itself to add parameters
  to its trial.
