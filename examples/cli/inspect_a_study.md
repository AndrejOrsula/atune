## Read a finished or running study

These commands read a study file and never change it, so they also work while
a study is still running. The examples use `thermostat.atj` from
[Tune any program](https://andrejorsula.github.io/atune/latest/howto/tune-any-program/).
To follow along from scratch, create it with the same command:

```console
$ atune run --study thermostat.atj --trials 12 --seed 7 --param 'kp=uniform(0.05, 1.0)' \
>   --param 'ki=loguniform(1e-4, 1e-1)' -- ./thermostat.sh --kp={kp} --ki={ki}
atune run: study `thermostat` (new), 12 trials on 1 worker(s), sampler tpe
atune run: done — 12 trial(s): 12 complete, 0 pruned, 0 failed
best trial #7: f = 2.293268
  ki = 0.004628114171275669
  kp = 0.27918163068368484

```

### The best trial

`atune best` prints the completed trial with the lowest score and its
parameters:

```console
$ atune best --study thermostat.atj
best trial #7: f = 2.293268
  ki = 0.004628114171275669
  kp = 0.27918163068368484

```

### Every trial

```console
$ atune trials --study thermostat.atj
    #  state      objective       params
    0  complete   3.322138        ki=0.0034819579592845363, kp=0.5012336925289743
    1  complete   13.394008       ki=0.03910130496895571, kp=0.25472370186113485
    2  complete   3.412599        ki=0.000714370374511827, kp=0.8407289772013433
    3  complete   5.522128        ki=0.038813217335227225, kp=0.7960007293930891
    4  complete   14.356134       ki=0.04616660919004419, kp=0.26247773763569154
    5  complete   3.313078        ki=0.00016890595699964924, kp=0.7223439826404747
    6  complete   5.059334        ki=0.023588706479886534, kp=0.6528072499791381
    7  complete   2.293268        ki=0.004628114171275669, kp=0.27918163068368484
    8  complete   2.77851         ki=0.0003839609809752733, kp=0.3840225049116744
    9  complete   2.61171         ki=0.001195683640589912, kp=0.35479434495689055
   10  complete   4.870135        ki=0.001386060955590071, kp=0.06649595162692327
   11  complete   2.657803        ki=0.005451768536171135, kp=0.3135919491616894

```

`#` is the trial number and `objective` is the score; a trial without a score
shows `—`. `state` is one of `waiting`, `running`, `paused`, `complete`,
`pruned` or `failed`. Trials 0 to 9 are TPE's random start; trials 10 and 11 are
its first model-based proposals.

### JSON for scripts

Add `--format json` for machine-readable output:

```console
$ atune best --study thermostat.atj --format json
{
  "error": null,
  "id": 7,
  "number": 7,
  "params": {
    "ki": 0.004628114171275669,
    "kp": 0.27918163068368484
  },
  "state": "complete",
  "value": 2.293268,
  "values": [
    2.293268
  ]
}

```

`value` is the score, and `values` lists one score per objective; `value` is
`null` when a study has several objectives. `error` holds the message of a
failed trial. `number` is the trial number within the study, while `id` is the
trial's key in the storage backend.

### Which parameter mattered

```console
$ atune importance --study thermostat.atj
parameter        importance
kp                 0.748405
ki                 0.251595

```

Each parameter gets its share of the variation in the score, and the shares sum
to one; `--raw` prints the scores before that normalization. With twelve trials
this is a rough guide: here the score depends mostly on `kp`.

### An HTML report

`atune report` writes a self-contained HTML page with charts of the study:

```console
$ atune report --study thermostat.atj --out report.html

```

Without `--out`, the report goes to standard output (`...` marks the omitted
rest of the page):

```console
$ atune report --study thermostat.atj
<!DOCTYPE html>
...

```

### Watch a running study

`atune top --study thermostat.atj` shows a live view that refreshes every
second; `--interval MS` changes the period.

`atune export` converts a study to an Optuna journal or SQLite database, and
`atune doctor` points out likely search-space problems with suggested fixes.
