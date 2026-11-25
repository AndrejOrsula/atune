# Run trials through spacedeck

{{ api("atune::exec::SpacedeckExecutor") }} runs each objective on a host selected by spacedeck. The study, storage, and sampler remain in the driving process; only the objective runs remotely. The reverse topology, with remote `atune run` workers joining `atune serve`, is not supported.

## What one trial costs

Each trial starts one synchronous `spacedeck --json run --on <target>` process and waits for one host result. Parallel trials start separate processes; nothing stays warm between trials. Startup, host-capacity checks, and the round trip can dominate short objectives, so batch brief work into longer trials or use the [subprocess executor](../extending/objective-and-executor.md#the-subprocess-executor-and-what-it-asks-of-a-program).

## Set it up

The executor is in `atune::exec` behind the `system` feature. It needs a declared space, a non-empty spacedeck target without NUL bytes, and a {{ api("atune::exec::CommandTemplate") }}. Every command `{name}` must name a declared parameter.

Arguments are passed without a shell; sampled values arrive as literal arguments. The executor drives the ordinary optimize loop, so budgets, retries, parallelism, and resume work as usual.

spacedeck forwards only variables named by its `--env` flags. The executor sets trial identity and state variables, seed, optional checkpoint and restart variables, final-evaluation variables, and sampled parameters under `ATUNE_PARAM_`. Parameter names must therefore form valid environment variable names. See the [environment reference](../reference/environment.md).

### Which spacedeck binary

The executor uses `spacedeck` from `PATH`, unless `SPACEDECK_CLI` selects another executable. That variable is read when the executor is built; `SpacedeckExecutor::cli_path` overrides it.

### Timeouts

`SpacedeckExecutor::timeout` sets spacedeck's per-host `--timeout` in rounded-up milliseconds (a positive value below 1 ms becomes `1ms`). The local deadline is one minute longer; if spacedeck has not answered, the process is killed and the trial fails. No timeout, or zero, waits indefinitely. On Unix its process group is also killed; elsewhere only the spacedeck process is.

### Let spacedeck pick the host

`SpacedeckExecutor::pick` uses `spacedeck run --pick` to choose one host from the target set. Optional constraints from {{ api("atune::exec::SpacedeckPick") }} map to spacedeck flags:

| Builder method | Flag | Effect |
|---|---|---|
| `window(...)` | `--window` | Daily timezone and time window |
| `min_disk_avail(...)` | `--min-disk-avail` | Minimum free disk |
| `unattended_idle_hours(...)` | `--unattended-idle-hours` | Exclude recently active interactive sessions |
| `prefer(...)` | `--prefer` | Tie-break preference; see {{ api("atune::exec::SpacedeckPrefer") }} |

spacedeck ranks eligible hosts and reports placements. If none qualifies, the trial fails with `no_eligible_host`. `run` holds no slot, so concurrent trials may select the same host; reduce study parallelism when they must not share one.

## How a result becomes a trial state

The executor uses the payload exit code inside the envelope, not spacedeck's own exit code:

| Payload result | Trial state |
|---|---|
| `0` | Complete; objective comes from the last non-empty stdout line (number or JSON) |
| {{ api("atune::exec::PRUNE_EXIT_CODE", "`42`") }} | Pruned; this code is fixed for the executor |
| Other exit code | Failed, with remote stderr |
| No exit code or invalid/refused envelope | Failed, with spacedeck's error or status |

## What this page rests on

The executor accepts only `spacedeck/v1` JSON envelopes with exactly one host result; refusals fail the trial.

## Where to go next

| If you want to | Go to |
|---|---|
| Write the remote objective | [Subprocess contract](../extending/objective-and-executor.md#the-subprocess-executor-and-what-it-asks-of-a-program) |
| Share a study through storage | [Resume and scale](resume-and-scale.md) |
| Read trial environment variables | [Environment reference](../reference/environment.md) |
| Look up executor methods | {{ api("atune::exec::SpacedeckExecutor", "Rust API") }} |
