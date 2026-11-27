## Read a study after the fact

Run `atune best --study thermostat.atj` to print the best completed trial and
its parameter values:

```console
$ atune best --study thermostat.atj
best trial #11: f = 1.277267
  ki = 0.006384897690004964
  kp = 0.17669643604604707

```

`best` returns the lowest objective among completed trials, excluding failed
and pruned trials. Atune reports if no trial completed or the best has no
objective.

### Every trial, not just the winner

```console
$ atune trials --study thermostat.atj
    #  state      objective       params
    0  complete   3.322138        ki=0.0034819579592845363, kp=0.5012336925289743
    1  complete   13.394008       ki=0.039101304968955725, kp=0.2547237018611348
    2  complete   3.412599        ki=0.000714370374511827, kp=0.8407289772013433
    3  complete   5.522128        ki=0.03881321733522724, kp=0.7960007293930891
    4  complete   14.356134       ki=0.04616660919004419, kp=0.26247773763569154
    5  complete   3.313078        ki=0.00016890595699964954, kp=0.7223439826404747
    6  complete   5.059334        ki=0.023588706479886545, kp=0.6528072499791381
    7  complete   2.293268        ki=0.004628114171275669, kp=0.27918163068368484
    8  complete   2.77851         ki=0.0003839609809752733, kp=0.3840225049116744
    9  complete   2.61171         ki=0.001195683640589912, kp=0.35479434495689055
   10  complete   3.840758        ki=0.0025578412844008956, kp=0.06082720787618445
   11  complete   1.277267        ki=0.006384897690004964, kp=0.17669643604604707

```

`#` is the stable trial number. `state` is `waiting`, `running`, `paused`,
`complete`, `pruned` or `failed`; a trial without an objective shows `—`.

Trials 0–9 are random startup trials; TPE proposes trials 10 and 11. Trial 11
has the lowest objective in this run.

<a id="for-a-script-not-a-screen"></a>

### JSON output

Add `--format json` for machine-readable output:

```console
$ atune best --study thermostat.atj --format json
{
  "error": null,
  "id": 11,
  "number": 11,
  "params": {
    "ki": 0.006384897690004964,
    "kp": 0.17669643604604707
  },
  "state": "complete",
  "value": 1.277267,
  "values": [
    1.277267
  ]
}

```

`values` contains one value per objective direction. `value` repeats the single
objective, or is `null` for multi-objective studies. `error` contains a failed
trial's message and is otherwise `null`.

Use `number` as the study's deterministic trial index. `id` identifies a trial
within its storage backend, is unique across studies there, and may have gaps.

<a id="which-knob-mattered"></a>

### Parameter importance

```console
$ atune importance --study thermostat.atj
parameter        importance
ki                 0.817735
kp                 0.182265

```

PED-ANOVA scores each parameter's share of objective variation and normalises
the scores to sum to one; `--raw` omits normalisation. Interpret them within this
study: twelve trials and narrow parameter ranges can hide effects. Here `ki` is
most important, consistent with poor results at trials 1 and 4.

<a id="a-report-you-can-send-to-someone"></a>

### HTML report

```console
$ atune report --study thermostat.atj --out report.html

```

`--out` writes a self-contained HTML file; omit it to write the report to stdout.
The `...` below marks omitted output in this checked example:

```console
$ atune report --study thermostat.atj
<!DOCTYPE html>
...

```

<a id="while-it-is-still-running"></a>

### Live view

Run `atune top --study thermostat.atj` for a read-only live view; it refreshes
every second. Set `--interval MS` to change the refresh period.

Use `atune export` to create an Optuna journal or SQLite database. `atune doctor`
reports likely search-space issues and gives paste-ready fixes; see *Read a doctor
report* for an example.
