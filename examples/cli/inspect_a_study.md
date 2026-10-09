## Read a study after the fact

A study is a file, and every command below only reads it. That has consequences
worth spelling out: you can inspect a run that finished last week, on a machine
that no longer exists, from a copy of the file; you can inspect one that is still
running, from another terminal, without slowing it down or risking it; and none of
it needs a server, a database or a browser.

The directory this page runs in contains one study, `thermostat.atj`. It is
exactly what the tuning page produced — twelve trials of a simulated thermostat,
searching two controller gains:

```console
$ atune best --study thermostat.atj
best trial #11: f = 1.277267
  ki = 0.006384897690004964
  kp = 0.17669643604604707

```

`best` answers the only question most runs are asked: what should I set? For a
minimising study it is the smallest objective among the *completed* trials —
failed and pruned trials are not candidates, and a study with no completed trial
says so instead of inventing one. A completed trial without an objective also
cannot be ranked.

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

The `#` column is the trial *number*, which is the study's own counter and the
thing determinism is stated in terms of: trial 7 of a study is trial 7 whatever
ran it. `state` is one of `waiting`, `running`, `paused`, `complete`, `pruned` or
`failed`, and a trial with no objective prints `—` in that column rather than a
misleading `0`.

Read across the table and the shape of this particular search shows up: the ten
random trials at the top cover the space, `ki` above `0.02` is uniformly bad
(trials 1 and 4, the two worst), and the last two — the ones TPE chose once it had
those ten to learn from — close in on the best corner of it.

### For a script, not a screen

Both commands take `--format json`, which prints the same facts with no column
alignment to parse:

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

`values` is always the list — one entry per direction the study was created with.
`value` is that single number again for the single-objective case that most
studies are, and `null` when there is more than one, because a trial on a
multi-objective front has no one value to report. `error` carries the message of a
failed trial and is `null` otherwise.

`id` and `number` are two different things and both are printed on purpose. The
number is the study's own counter, and it is the determinism key — the seeds of
trial *n* are derived from it. The id addresses the trial inside its storage
backend, is unique across every study in that storage, and may have gaps. They
happen to coincide here, in a journal holding one study; quote the number.

### Which knob mattered

```console
$ atune importance --study thermostat.atj
parameter        importance
ki                 0.817735
kp                 0.182265

```

The ranking is PED-ANOVA, computed from the study's own trials: it asks how much
of the variation in the objective each parameter accounts for, and normalises the
answers to sum to one. `--raw` prints them un-normalised.

Read it as a statement about *this* study, not about thermostats: twelve trials
is a small sample, and a parameter that was searched over a narrow range cannot
look important however much it matters. Here it is telling the truth — an
over-large `ki` wrecks the run, as trials 1 and 4 show — but that is confirmed by
looking at the table, not asserted by the number.

### A report you can send to someone

```console
$ atune report --study thermostat.atj --out report.html

```

That writes a single self-contained HTML file: no assets, no network, no
JavaScript, so it survives being emailed, committed or opened from a USB stick.
Omit `--out` and it goes to standard output instead, which is how it ends up in a
CI artefact. The `...` on the second line below is not output — it is how this
page, which is checked against the CLI's real output, says "and the rest of it":

<!-- The `...` elides the remaining 9 KB of the report: the inline stylesheet, the
     trial table and the SVG chart. What it stands for is "the renderer's output",
     which belongs to the renderer's own tests (crates/atune_cli/tests/report.rs)
     rather than to a page of prose — a byte-exact HTML golden here would fail on
     every CSS tweak while teaching a reader nothing. What this step does assert is
     what it is here to show: `atune report` with no `--out` writes the report to
     standard output, and what it writes is an HTML document. -->

```console
$ atune report --study thermostat.atj
<!DOCTYPE html>
...

```

### While it is still running

The one command that cannot be shown on a page is `atune top --study thermostat.atj`: a live view that takes over the terminal, re-reading the study
every second (`--interval MS` to change that) and redrawing. It is read-only like
everything else here, so it is safe to point at a study that four workers are
writing to.

To hand the study to Optuna's tooling instead — `optuna-dashboard`, or a Python
script that expects an Optuna study — `atune export` writes an Optuna journal file
or an RDB-sqlite database from the same file.

One more reader belongs to this set: `atune doctor` reads the same file and
reports findings that likely cost you budget — a crowded bound, a range on the
wrong scale — each with a paste-ready fix. The how-to *Read a doctor report*
walks through one.
