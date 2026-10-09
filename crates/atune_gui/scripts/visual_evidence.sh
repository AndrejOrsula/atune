#!/usr/bin/env bash
# Deterministic native + WebGL2 visual evidence for all atune_gui views.
#
# This is intentionally a shell harness rather than an application mode. The
# selectors are visual-only: native uses ATUNE_GUI_* environment variables and
# wasm uses the equivalent query string. No normal CLI or persisted GUI state is
# changed.

set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1

usage() {
    printf '%s\n' "usage: $0 [--iteration 1|2|3]"
}

iteration=1
while (($# > 0)); do
    case "$1" in
        --iteration)
            (($# >= 2)) || { usage >&2; exit 2; }
            iteration="$2"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            usage >&2
            exit 2
            ;;
    esac
done

[[ "$iteration" =~ ^[123]$ ]] || {
    printf 'iteration must be 1, 2, or 3\n' >&2
    exit 2
}

script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
crate_dir=$(cd "$script_dir/.." && pwd)
repo_root=$(cd "$crate_dir/../.." && pwd)
cd "$repo_root"
unset NO_COLOR LD_PRELOAD ATUNE_GUI_VISUAL_FIXTURE

failure_reason=
fail() {
    failure_reason="$*"
    printf 'visual evidence failed: %s\n' "$*" >&2
    exit 1
}

for tool in cargo rustc trunk Xvfb xdpyinfo curl google-chrome identify sha256sum python3 timeout rg setsid ps awk date; do
    command -v "$tool" >/dev/null || {
        printf 'missing required visual-harness tool: %s\n' "$tool" >&2
        exit 2
    }
done

manifest_is_complete() {
    local manifest_path="$1"
    local expected_head="$2"
    local expected_iteration="$3"
    python3 -B - "$script_dir" "$manifest_path" "$expected_head" "$expected_iteration" <<'PY'
import json
import sys
from pathlib import Path

script_dir, manifest_path, expected_head, expected_iteration = sys.argv[1:]
sys.path.insert(0, script_dir)
from cdp_capture import validate_manifest_metadata

try:
    with Path(manifest_path).open(encoding="utf-8") as source:
        manifest = json.load(source)
    validate_manifest_metadata(manifest, expected_head, int(expected_iteration))
except (OSError, ValueError) as error:
    raise SystemExit(f"invalid prior manifest {manifest_path}: {error}") from error
PY
}

head_commit=$(git rev-parse HEAD)
[[ "$head_commit" =~ ^[0-9a-f]{40}$ ]] || {
    printf 'invalid evidence path\n' >&2
    exit 2
}
visual_head_dir="$repo_root/target/visual/$head_commit"
[[ ! -L "$visual_head_dir" ]] || {
    printf 'visual HEAD path is a symlink: %s\n' "$visual_head_dir" >&2
    exit 2
}
mkdir -p "$visual_head_dir"
candidate_slot=
for slot in 1 2 3; do
    slot_dir="$visual_head_dir/iteration-$slot"
    [[ ! -L "$slot_dir" ]] || fail "iteration path is a symlink: $slot_dir"
    if [[ -e "$slot_dir" ]]; then
        [[ -d "$slot_dir" ]] || fail "iteration path is not a directory: $slot_dir"
        if (( slot < iteration )); then
            [[ ! -L "$slot_dir/manifest.json" ]] ||
                fail "prior iteration manifest is a symlink: $slot_dir/manifest.json"
            [[ -f "$slot_dir/manifest.json" ]] ||
                fail "prior iteration is reserved but incomplete: $slot_dir"
            if ! manifest_is_complete "$slot_dir/manifest.json" "$head_commit" "$slot"; then
                fail "prior iteration manifest is invalid or incomplete: $slot_dir/manifest.json"
            fi
        elif (( slot == iteration )); then
            fail "evidence path already exists; choose the next iteration: $slot_dir"
        else
            fail "attempt slots are strictly sequential; later slot exists: $slot_dir"
        fi
    elif (( slot < iteration )); then
        fail "iteration $iteration requires completed prior slot $slot"
    elif (( slot == iteration )); then
        candidate_slot="$slot"
    fi
done
[[ "$candidate_slot" == "$iteration" ]] ||
    fail "iteration $iteration is not the next available attempt slot"
evidence_dir="$visual_head_dir/iteration-$iteration"
# mkdir is the reservation. The kernel makes this check-and-create operation
# atomic, so concurrent harnesses cannot claim one iteration slot together.
mkdir "$evidence_dir" || fail "could not reserve iteration slot: $evidence_dir"
native_dir="$evidence_dir/native"
wasm_dir="$evidence_dir/wasm"
mkdir "$native_dir" "$wasm_dir" ||
    fail "could not initialize reserved evidence directories: $evidence_dir"
if [[ -n "$(git status --porcelain=v1)" ]]; then
    git_dirty=true
else
    git_dirty=false
fi
tracked_diff_sha256=$(git diff --binary HEAD -- . | sha256sum | awk '{print $1}')
source_files="$evidence_dir/source-files.sha256"
{
    git ls-files --cached --others --exclude-standard -- crates/atune_gui
    printf '%s\n' crates/atune_dev/env_public.toml
} | sort -u | while IFS= read -r file; do
    if [[ -f "$file" ]]; then
        sha256sum -- "$file"
    else
        printf 'MISSING  %s\n' "$file"
    fi
done >"$source_files"
source_tree_sha256=$(sha256sum "$source_files" | awk '{print $1}')
untracked_files="$evidence_dir/untracked-files.sha256"
git ls-files --others --exclude-standard -- . | sort -u | while IFS= read -r file; do
    if [[ -f "$file" ]]; then
        sha256sum -- "$file"
    else
        printf 'MISSING  %s\n' "$file"
    fi
done >"$untracked_files"
untracked_tree_sha256=$(sha256sum "$untracked_files" | awk '{print $1}')

recheck_source_hashes() {
    local recheck_source="$evidence_dir/source-files.recheck.sha256"
    local recheck_untracked="$evidence_dir/untracked-files.recheck.sha256"
    {
        git ls-files --cached --others --exclude-standard -- crates/atune_gui
        printf '%s\n' crates/atune_dev/env_public.toml
    } | sort -u | while IFS= read -r file; do
        if [[ -f "$file" ]]; then
            sha256sum -- "$file"
        else
            printf 'MISSING  %s\n' "$file"
        fi
    done >"$recheck_source"
    git ls-files --others --exclude-standard -- . | sort -u | while IFS= read -r file; do
        if [[ -f "$file" ]]; then
            sha256sum -- "$file"
        else
            printf 'MISSING  %s\n' "$file"
        fi
    done >"$recheck_untracked"
    current_tracked_diff_sha256=$(git diff --binary HEAD -- . | sha256sum | awk '{print $1}')
    current_source_tree_sha256=$(sha256sum "$recheck_source" | awk '{print $1}')
    current_untracked_tree_sha256=$(sha256sum "$recheck_untracked" | awk '{print $1}')
    if [[ "$current_tracked_diff_sha256" != "$tracked_diff_sha256" ||
        "$current_source_tree_sha256" != "$source_tree_sha256" ||
        "$current_untracked_tree_sha256" != "$untracked_tree_sha256" ]]; then
        rm -f -- "$recheck_source" "$recheck_untracked"
        failure_reason="source tree changed during visual capture"
        return 1
    fi
    rm -f -- "$recheck_source" "$recheck_untracked"
}
captures_tsv="$evidence_dir/captures.tsv"
printf 'backend\tslug\tstudy\ttrial\tparam\tpng\tcolors\tstdout\tstderr\tcdp_log\tdom\n' >"$captures_tsv"
edge_captures_tsv="$evidence_dir/edge-captures.tsv"
printf 'fixture\tview\tstudy\ttrial\tparam\tpng\tcolors\tstdout\tstderr\n' >"$edge_captures_tsv"

rustc_version=$(rustc --version)
cargo_version=$(cargo --version)
trunk_version=$(trunk --version)
chrome_version=$(google-chrome --version)
xvfb_version=$(dpkg-query -W -f='${Package} ${Version}\n' xvfb 2>/dev/null || true)
[[ -n "$xvfb_version" ]] || xvfb_version="$(command -v Xvfb) (package version unavailable)"
xdpyinfo_version=$(xdpyinfo -version 2>&1 | head -n1)
identify_version=$(identify --version | head -n1)

xvfb_pid=
xvfb_pgid=
xvfb_display=
xvfb_attempt=
xvfb_start=
xvfb_stdout=
xvfb_stderr=
xvfb_collision='server already running|SocketCreateListener|Cannot establish any listening sockets'
native_pid=
native_pgid=
native_start=
trunk_pid=
trunk_pgid=
trunk_start=
chrome_pid=
chrome_pgid=
chrome_start=
current_profile=
display_file=
failure_reason=
owned_pgid=
owned_start=

process_running() {
    local pid="$1"
    local state
    state=$(ps -o stat= -p "$pid" 2>/dev/null | tr -d '[:space:]' || true)
    [[ -n "$state" && "$state" != Z* ]]
}

process_group_running() {
    local pgid="$1"
    ps -eo pgid=,stat= 2>/dev/null |
        awk -v target="$pgid" '$1 == target && $2 !~ /^Z/ { found = 1 } END { exit !found }'
}

assert_owned_group() {
    local pid="$1"
    local label="$2"
    local pgid=
    local start=
    owned_pgid=
    owned_start=
    for _ in $(seq 1 20); do
        process_running "$pid" || break
        pgid=$(ps -o pgid= -p "$pid" 2>/dev/null | tr -d '[:space:]' || true)
        if [[ "$pgid" == "$pid" ]]; then
            # Capture the validated group while the launch leader is alive.
            # Cleanup must not rediscover it from a leader that may have exited.
            start=$(process_start_identity "$pid")
            if [[ -n "$start" ]]; then
                owned_pgid="$pgid"
                owned_start="$start"
                return 0
            fi
        fi
        sleep 0.1
    done
    printf 'visual launch: %s did not get an owned process group (pid=%s pgid=%s)\n' \
        "$label" "$pid" "${pgid:-unknown}" >&2
    return 1
}

process_start_identity() {
    local pid="$1"
    awk '{print $22}' "/proc/$pid/stat" 2>/dev/null || true
}

assert_owned_process() {
    local pid="$1"
    local stored_pgid="$2"
    local stored_start="$3"
    local label="$4"
    local live_pgid
    local live_start
    process_running "$pid" || {
        printf 'visual launch: %s leader is not running (pid=%s)\n' "$label" "$pid" >&2
        return 1
    }
    [[ "$stored_pgid" == "$pid" && -n "$stored_start" ]] || {
        printf 'visual launch: %s has invalid owned identity (pid=%s pgid=%s start=%s)\n' \
            "$label" "$pid" "$stored_pgid" "$stored_start" >&2
        return 1
    }
    live_pgid=$(ps -o pgid= -p "$pid" 2>/dev/null | tr -d '[:space:]' || true)
    live_start=$(process_start_identity "$pid")
    if [[ "$live_pgid" != "$stored_pgid" || "$live_start" != "$stored_start" ]]; then
        printf 'visual launch: %s identity changed (pid=%s stored=%s/%s live=%s/%s)\n' \
            "$label" "$pid" "$stored_pgid" "$stored_start" "$live_pgid" "$live_start" >&2
        return 1
    fi
    process_group_running "$stored_pgid" || {
        printf 'visual launch: %s owned process group is not running (pgid=%s)\n' "$label" "$stored_pgid" >&2
        return 1
    }
    return 0
}

verify_xvfb_ready() {
    local display="$1"
    local probe="$native_dir/xvfb.xdpyinfo"
    # Xorg may fail one local transport while retaining another usable one.
    # Only ownership plus the geometry probe proves readiness; these patterns
    # are fatal even when the launch leader has not exited yet.
    local fatal_startup_error='fatal|Cannot establish any listening sockets|no screens found'
    local deadline=$(( $(date +%s) + 10 ))
    for _ in $(seq 1 100); do
        if ! (( $(date +%s) < deadline )); then
            break
        fi
        assert_owned_process "$xvfb_pid" "$xvfb_pgid" "$xvfb_start" Xvfb || {
            printf 'visual launch: Xvfb lost ownership before display :%s was ready; see %s\n' \
                "$display" "$xvfb_stderr" >&2
            return 1
        }
        if rg -n -i "$fatal_startup_error" "$xvfb_stderr"; then
            printf 'visual launch: Xvfb reported a startup error for display :%s; see %s\n' \
                "$display" "$xvfb_stderr" >&2
            return 1
        fi
        if timeout --preserve-status --kill-after=1s 2s xdpyinfo -display ":$display" >"$probe" 2>&1; then
            assert_owned_process "$xvfb_pid" "$xvfb_pgid" "$xvfb_start" Xvfb || {
                printf 'visual launch: Xvfb exited after display :%s responded\n' "$display" >&2
                return 1
            }
            if ! rg -q '^[[:space:]]*dimensions:[[:space:]]*1280x800 pixels' "$probe"; then
                printf 'visual launch: display :%s has unexpected geometry; see %s\n' "$display" "$probe" >&2
                return 1
            fi
            if rg -n -i "$fatal_startup_error" "$xvfb_stderr"; then
                printf 'visual launch: Xvfb reported a display collision after probing :%s\n' "$display" >&2
                return 1
            fi
            return 0
        fi
        sleep 0.1
    done
    printf 'visual launch: Xvfb display :%s did not become owned and queryable; see %s and %s\n' \
        "$display" "$xvfb_stderr" "$probe" >&2
    return 1
}

terminate_owned() {
    local pid="$1"
    local stored_pgid="$2"
    local stored_start="$3"
    local label="$4"
    local seconds="${5:-5}"
    [[ -n "$pid" ]] || return 0
    if [[ -z "$stored_pgid" ]]; then
        printf 'visual cleanup: %s has no validated launch process group (pid=%s)\n' "$label" "$pid" >&2
        return 1
    fi
    if [[ -z "$stored_start" ]]; then
        printf 'visual cleanup: %s has no validated launch identity (pid=%s)\n' "$label" "$pid" >&2
        return 1
    fi
    # Every launch is required to have a private setsid group whose PGID equals
    # its leader PID. Never signal a group that was not validated at launch.
    if [[ "$stored_pgid" != "$pid" ]]; then
        printf 'visual cleanup: %s process group is not owned (pid=%s stored_pgid=%s)\n' \
            "$label" "$pid" "$stored_pgid" >&2
        return 1
    fi
    # A live leader changing groups indicates PID reuse or an unexpected
    # launcher. Refuse cleanup rather than risking a foreign process group.
    local live_pgid
    local live_start
    live_pgid=$(ps -o pgid= -p "$pid" 2>/dev/null | tr -d '[:space:]' || true)
    live_start=$(process_start_identity "$pid")
    if [[ -n "$live_pgid" && "$live_pgid" != "$stored_pgid" ]]; then
        printf 'visual cleanup: %s launch leader changed process group (pid=%s stored_pgid=%s live_pgid=%s)\n' \
            "$label" "$pid" "$stored_pgid" "$live_pgid" >&2
        return 1
    fi
    if [[ -n "$live_pgid" && "$live_start" != "$stored_start" ]]; then
        printf 'visual cleanup: %s launch leader identity changed (pid=%s stored_start=%s live_start=%s)\n' \
            "$label" "$pid" "$stored_start" "$live_start" >&2
        return 1
    fi
    # Never trust a stored PGID after its launch leader disappeared. A reused
    # PID/PGID could otherwise make cleanup signal an unrelated group. A live
    # surviving group is a hard failure with diagnostics; callers must not
    # continue while ownership is unproven.
    if ! process_running "$pid"; then
        if process_group_running "$stored_pgid"; then
            printf 'visual cleanup: %s leader exited while its process group still lives; refusing an unproven PGID\n' \
                "$label" >&2
            ps -eo pid,ppid,pgid,stat,cmd 2>/dev/null |
                awk -v target="$stored_pgid" 'NR == 1 || $3 == target' >&2 || true
            return 1
        fi
        wait "$pid" 2>/dev/null || true
        return 0
    fi
    if ! process_group_running "$stored_pgid"; then
        wait "$pid" 2>/dev/null || true
        return 0
    fi
    kill -TERM -- "-$stored_pgid" 2>/dev/null || true
    for _ in $(seq 1 "$((seconds * 10))"); do
        process_group_running "$stored_pgid" || break
        sleep 0.1
    done
    if process_group_running "$stored_pgid"; then
        printf 'visual cleanup: %s exceeded %ss; sending KILL\n' "$label" "$seconds" >&2
        kill -KILL -- "-$stored_pgid" 2>/dev/null || true
        for _ in $(seq 1 20); do
            process_group_running "$stored_pgid" || break
            sleep 0.1
        done
    fi
    wait "$pid" 2>/dev/null || true
    if process_group_running "$stored_pgid"; then
        printf 'visual cleanup: %s process group still lives after bounded termination\n' "$label" >&2
        ps -eo pid,ppid,pgid,stat,cmd 2>/dev/null |
            awk -v target="$stored_pgid" 'NR == 1 || $3 == target' >&2 || true
        return 1
    fi
    return 0
}

launch_xvfb() {
    local max_attempts=5
    local attempt
    for attempt in $(seq 1 "$max_attempts"); do
        xvfb_attempt="$attempt"
        xvfb_stdout="$native_dir/xvfb-attempt-$attempt.displayfd"
        xvfb_stderr="$native_dir/xvfb-attempt-$attempt.diagnostic"
        display_file="$xvfb_stdout"
        setsid --wait Xvfb -displayfd 1 -screen 0 1280x800x24 -nolisten tcp -ac >"$xvfb_stdout" 2>"$xvfb_stderr" &
        xvfb_pid=$!

        if assert_owned_group "$xvfb_pid" Xvfb; then
            xvfb_pgid="$owned_pgid"
            xvfb_start="$owned_start"
        elif process_running "$xvfb_pid"; then
            printf 'visual launch: refusing to retry a live Xvfb without validated ownership\n' >&2
            return 1
        else
            wait "$xvfb_pid" 2>/dev/null || true
            xvfb_pid=
        fi

        for _ in $(seq 1 100); do
            [[ -s "$display_file" ]] && break
            process_running "$xvfb_pid" || break
            sleep 0.1
        done

        if [[ -s "$display_file" ]]; then
            xvfb_display=$(head -n1 "$display_file")
            if [[ "$xvfb_display" =~ ^[0-9]+$ ]] &&
                [[ -n "$xvfb_pgid" ]] &&
                verify_xvfb_ready "$xvfb_display"; then
                display_file=
                return 0
            fi
        fi

        if ! rg -q -i "$xvfb_collision" "$xvfb_stderr"; then
            printf 'visual launch: Xvfb attempt %s failed without a retryable display collision; see %s\n' \
                "$attempt" "$xvfb_stderr" >&2
            return 1
        fi
        printf 'visual launch: Xvfb displayfd collision on attempt %s/%s\n' "$attempt" "$max_attempts" >&2
        if [[ -n "$xvfb_pgid" ]]; then
            terminate_owned "$xvfb_pid" "$xvfb_pgid" "$xvfb_start" Xvfb 5 || return 1
        else
            wait "$xvfb_pid" 2>/dev/null || true
        fi
        xvfb_pid=
        xvfb_pgid=
        xvfb_start=
        xvfb_display=
        display_file=
    done
    printf 'visual launch: exhausted %s displayfd attempts after Xvfb collisions\n' "$max_attempts" >&2
    return 1
}

bounded_remove() {
    local path="$1"
    [[ -e "$path" || -L "$path" ]] || return 0
    if ! timeout --preserve-status --kill-after=1s 5s rm -rf -- "$path"; then
        printf 'visual cleanup: could not remove %s within 5s\n' "$path" >&2
        return 1
    fi
}

cleanup() {
    local status=$?
    local cleanup_failures=
    if ! terminate_owned "${native_pid:-}" "${native_pgid:-}" "${native_start:-}" native 5; then
        cleanup_failures="${cleanup_failures:+$cleanup_failures, }native"
    fi
    if ! terminate_owned "${chrome_pid:-}" "${chrome_pgid:-}" "${chrome_start:-}" chrome 5; then
        cleanup_failures="${cleanup_failures:+$cleanup_failures, }chrome"
    fi
    if ! terminate_owned "${trunk_pid:-}" "${trunk_pgid:-}" "${trunk_start:-}" trunk 5; then
        cleanup_failures="${cleanup_failures:+$cleanup_failures, }trunk"
    fi
    if ! terminate_owned "${xvfb_pid:-}" "${xvfb_pgid:-}" "${xvfb_start:-}" Xvfb 5; then
        cleanup_failures="${cleanup_failures:+$cleanup_failures, }Xvfb"
    fi
    if ! bounded_remove "${current_profile:-}"; then
        cleanup_failures="${cleanup_failures:+$cleanup_failures, }Chrome profile"
    fi
    if [[ -n "$cleanup_failures" ]]; then
        printf 'visual cleanup failed: %s\n' "$cleanup_failures" >&2
        failure_reason="${failure_reason:-cleanup failed: $cleanup_failures}"
        [[ "$status" -ne 0 ]] || status=1
    fi
    if [[ "$status" -ne 0 ]]; then
        if ! write_failure_manifest "$status"; then
            printf 'visual cleanup: failed to publish failure manifest atomically\n' >&2
            status=1
        fi
    fi
    exit "$status"
}
trap cleanup EXIT INT TERM

write_failure_manifest() {
    local exit_status="$1"
    ATUNE_VISUAL_FAILURE="${failure_reason:-command exited with status $exit_status}" \
    ATUNE_VISUAL_SCRIPT_DIR="$script_dir" \
    ATUNE_VISUAL_GIT_DIRTY="$git_dirty" \
    ATUNE_VISUAL_TRACKED_DIFF="$tracked_diff_sha256" \
    ATUNE_VISUAL_SOURCE_TREE="$source_tree_sha256" \
    ATUNE_VISUAL_UNTRACKED_TREE="$untracked_tree_sha256" \
    ATUNE_VISUAL_RUSTC="$rustc_version" \
    ATUNE_VISUAL_CARGO="$cargo_version" \
    ATUNE_VISUAL_TRUNK="$trunk_version" \
    ATUNE_VISUAL_CHROME="$chrome_version" \
    ATUNE_VISUAL_XVFB="$xvfb_version" \
    ATUNE_VISUAL_XDPYINFO="$xdpyinfo_version" \
    ATUNE_VISUAL_IDENTIFY="$identify_version" \
    ATUNE_VISUAL_XVFB_DISPLAY="${xvfb_display:-}" \
    ATUNE_VISUAL_XVFB_ATTEMPT="${xvfb_attempt:-}" \
    ATUNE_VISUAL_XVFB_STDOUT="${xvfb_stdout#"$evidence_dir"/}" \
    ATUNE_VISUAL_XVFB_STDERR="${xvfb_stderr#"$evidence_dir"/}" \
    ATUNE_VISUAL_BROWSER_PORT="${browser_port:-}" \
    python3 -B - "$head_commit" "$iteration" "$evidence_dir/manifest.json" <<'PY'
import hashlib
import json
import os
import sys
from pathlib import Path

head, iteration, manifest_path = sys.argv[1:]
script_dir = Path(os.environ["ATUNE_VISUAL_SCRIPT_DIR"])
sys.path.insert(0, str(script_dir))
from cdp_capture import publish_json_manifest, with_python_runtime_identity
from visual_checks import scan_evidence

root = Path(manifest_path).parent
scan = scan_evidence(root)
manifest = with_python_runtime_identity({
    "status": "failed",
    "failure": os.environ["ATUNE_VISUAL_FAILURE"],
    "head": head,
    "iteration": int(iteration),
    "git_dirty": os.environ["ATUNE_VISUAL_GIT_DIRTY"] == "true",
    "tracked_diff_sha256": os.environ["ATUNE_VISUAL_TRACKED_DIFF"],
    "source_tree_sha256": os.environ["ATUNE_VISUAL_SOURCE_TREE"],
    "source_files": "source-files.sha256",
    "untracked_tree_sha256": os.environ["ATUNE_VISUAL_UNTRACKED_TREE"],
    "untracked_files": "untracked-files.sha256",
    "captures": [],
    "error_scans": scan["log_scans"],
    "console_errors": scan["console_errors"],
    "render_errors": scan["render_errors"],
    "stderr_clean": scan["stderr_clean"],
    "tool_versions": {
        "rustc": os.environ["ATUNE_VISUAL_RUSTC"],
        "cargo": os.environ["ATUNE_VISUAL_CARGO"],
        "trunk": os.environ["ATUNE_VISUAL_TRUNK"],
        "chrome": os.environ["ATUNE_VISUAL_CHROME"],
        "xvfb": os.environ["ATUNE_VISUAL_XVFB"],
        "xdpyinfo": os.environ["ATUNE_VISUAL_XDPYINFO"],
        "identify": os.environ["ATUNE_VISUAL_IDENTIFY"],
    },
})
if os.environ.get("ATUNE_VISUAL_XVFB_DISPLAY"):
    diagnostic_path = root / os.environ["ATUNE_VISUAL_XVFB_STDERR"]
    manifest["native_display"] = {
        "server": "Xvfb",
        "displayfd": int(os.environ["ATUNE_VISUAL_XVFB_DISPLAY"]),
        "allocation_attempt": int(os.environ["ATUNE_VISUAL_XVFB_ATTEMPT"]),
        "screen": "1280x800x24",
        "tcp": "disabled",
        "probe": "native/xvfb.xdpyinfo",
        "displayfd_output": os.environ["ATUNE_VISUAL_XVFB_STDOUT"],
        "allocator_diagnostics": os.environ["ATUNE_VISUAL_XVFB_STDERR"],
        "allocator_diagnostics_sha256": hashlib.sha256(
            diagnostic_path.read_bytes()
        ).hexdigest(),
    }
if os.environ.get("ATUNE_VISUAL_BROWSER_PORT"):
    manifest["browser_origin"] = f"http://127.0.0.1:{os.environ['ATUNE_VISUAL_BROWSER_PORT']}"
publish_json_manifest(Path(manifest_path), manifest)
PY
}

check_png() {
    local png="$1"
    [[ -s "$png" ]] || fail "missing screenshot $png"
    identify -format '%wx%h' "$png" >/dev/null || fail "cannot inspect $png"
    local png_metrics
    if ! png_metrics=$(python3 -B - "$script_dir" "$png" <<'PY'
import sys
from pathlib import Path

script_dir, png_path = sys.argv[1:]
sys.path.insert(0, script_dir)
from cdp_capture import EXPECTED_SCREENSHOT_SIZE, MIN_CONTENT_COLORS, inspect_png

try:
    dimensions, color_count = inspect_png(Path(png_path).read_bytes())
except (OSError, ValueError) as error:
    raise SystemExit(f"strict PNG validation failed: {error}") from error
if dimensions != EXPECTED_SCREENSHOT_SIZE:
    raise SystemExit(
        f"unexpected dimensions: {dimensions[0]}x{dimensions[1]} "
        f"(expected {EXPECTED_SCREENSHOT_SIZE[0]}x{EXPECTED_SCREENSHOT_SIZE[1]})"
    )
if color_count < MIN_CONTENT_COLORS:
    raise SystemExit(f"blank or unpainted screenshot: only {color_count} visible RGB colors")
print(f"{dimensions[0]}x{dimensions[1]}\t{color_count}")
PY
    ); then
        fail "$png failed strict compositor validation: $png_metrics"
    fi
    IFS=$'\t' read -r dimensions png_colors <<<"$png_metrics"
    [[ "$dimensions" == 1280x800 ]] || fail "$png has dimensions $dimensions, expected 1280x800"
    [[ "$png_colors" =~ ^[0-9]+$ ]] || fail "invalid strict color count for $png: $png_colors"
}

# Native capture. Xvfb is allocated through displayfd and never uses the
# caller's DISPLAY. TCP listening is disabled; this server is private to this
# process and is torn down by the EXIT trap.
unset DISPLAY WAYLAND_DISPLAY
export WINIT_UNIX_BACKEND=x11
launch_xvfb || fail "Xvfb allocation failed"
export DISPLAY=":$xvfb_display"

setsid --wait timeout --preserve-status --kill-after=5s 180s \
    cargo build -p atune_gui --bin atune_gui --features system --locked >"$native_dir/build.log" 2>&1 \
    || fail "native build failed or timed out; see $native_dir/build.log"
setsid --wait timeout --preserve-status --kill-after=5s 30s cargo metadata --no-deps --format-version 1 --locked \
    >"$evidence_dir/cargo-metadata.json" 2>"$native_dir/metadata.stderr" \
    || fail "cargo metadata failed or timed out; see $native_dir/metadata.stderr"
native_target_dir=$(python3 -B - "$evidence_dir/cargo-metadata.json" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as source:
    print(json.load(source)["target_directory"])
PY
) || fail "cargo metadata did not report a target directory"
native_bin="$native_target_dir/debug/atune_gui"
[[ -x "$native_bin" ]] || fail "native binary missing: $native_bin"

slugs=(history bands parallel importance pareto lineage slice growth findings)
studies=(0 0 0 0 1 0 0 2 0)
trials=(- 0 - - - - - - -)
params=(- - - - - - lr x -)
edge_fixtures=(running-only running-only policy-only policy-only)
edge_views=(slice growth slice growth)
edge_studies=(0 0 0 0)
edge_trials=(- - - -)
edge_params=(running running policy_only policy_only)

for index in "${!slugs[@]}"; do
    slug="${slugs[$index]}"
    study="${studies[$index]}"
    trial="${trials[$index]}"
    param="${params[$index]}"
    png="$native_dir/$slug.png"
    stdout="$native_dir/$slug.stdout"
    stderr="$native_dir/$slug.stderr"
    # Revalidate Xvfb immediately before every native client. This catches a
    # dead/reused leader or display collision between routes.
    verify_xvfb_ready "$xvfb_display" || fail "Xvfb ownership changed before native $slug"
    (
        export EFRAME_SCREENSHOT_TO="$png"
        # egui_glow emits version/vendor/renderer from the context it actually
        # paints with. The manifest consumes that diagnostic; a declared
        # backend label or an external display probe is not sufficient.
        export RUST_LOG=error,egui_glow=debug
        export ATUNE_GUI_VIEW="$slug"
        export ATUNE_GUI_STUDY="$study"
        if [[ "$trial" == - ]]; then unset ATUNE_GUI_TRIAL; else export ATUNE_GUI_TRIAL="$trial"; fi
        if [[ "$param" == - ]]; then unset ATUNE_GUI_PARAM; else export ATUNE_GUI_PARAM="$param"; fi
        exec setsid --wait timeout --preserve-status --kill-after=5s 45s "$native_bin"
    ) >"$stdout" 2>"$stderr" &
    native_pid=$!
    assert_owned_group "$native_pid" "native $slug" || fail "native $slug process group was not isolated"
    native_pgid="$owned_pgid"
    native_start="$owned_start"
    if ! wait "$native_pid"; then
        fail "native $slug failed or timed out; see $stdout and $stderr"
    fi
    terminate_owned "$native_pid" "$native_pgid" "$native_start" "native $slug" 5 \
        || fail "native $slug process group survived cleanup"
    native_pid=
    native_pgid=
    native_start=
    rg -q "^ATUNE_GUI_READY view=$slug study=$study trial=$trial param=$param frame=1$" "$stdout" "$stderr" \
        || fail "native $slug did not report a painted ready state; see $stdout and $stderr"
    check_png "$png"
    printf 'native\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t-\t-\n' \
        "$slug" "$study" "$trial" "$param" "$png" "$png_colors" "$stdout" "$stderr" >>"$captures_tsv"
done

# Native-only edge fixtures. The browser build intentionally remains the
# embedded-demo surface; these two in-memory studies are selected only by the
# visual capture environment and prove Slice/Growth's explicit no-data states
# for a running-only study and a policy-only study without changing normal
# startup or the nine-route browser matrix.
for index in "${!edge_views[@]}"; do
    fixture="${edge_fixtures[$index]}"
    slug="${edge_views[$index]}"
    study="${edge_studies[$index]}"
    trial="${edge_trials[$index]}"
    param="${edge_params[$index]}"
    edge_slug="edge-$fixture-$slug"
    png="$native_dir/$edge_slug.png"
    stdout="$native_dir/$edge_slug.stdout"
    stderr="$native_dir/$edge_slug.stderr"
    verify_xvfb_ready "$xvfb_display" || fail "Xvfb ownership changed before native $fixture/$slug"
    (
        export EFRAME_SCREENSHOT_TO="$png"
        export RUST_LOG=error,egui_glow=debug
        export ATUNE_GUI_VISUAL_FIXTURE="$fixture"
        export ATUNE_GUI_VIEW="$slug"
        export ATUNE_GUI_STUDY="$study"
        if [[ "$trial" == - ]]; then unset ATUNE_GUI_TRIAL; else export ATUNE_GUI_TRIAL="$trial"; fi
        if [[ "$param" == - ]]; then unset ATUNE_GUI_PARAM; else export ATUNE_GUI_PARAM="$param"; fi
        exec setsid --wait timeout --preserve-status --kill-after=5s 45s "$native_bin"
    ) >"$stdout" 2>"$stderr" &
    native_pid=$!
    assert_owned_group "$native_pid" "native $fixture/$slug" \
        || fail "native $fixture/$slug process group was not isolated"
    native_pgid="$owned_pgid"
    native_start="$owned_start"
    if ! wait "$native_pid"; then
        fail "native $fixture/$slug failed or timed out; see $stdout and $stderr"
    fi
    terminate_owned "$native_pid" "$native_pgid" "$native_start" "native $fixture/$slug" 5 \
        || fail "native $fixture/$slug process group survived cleanup"
    native_pid=
    native_pgid=
    native_start=
    rg -q "^ATUNE_GUI_READY view=$slug study=$study trial=$trial param=$param frame=1$" "$stdout" "$stderr" \
        || fail "native $fixture/$slug did not report a painted ready state; see $stdout and $stderr"
    check_png "$png"
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$fixture" "$slug" "$study" "$trial" "$param" "$png" "$png_colors" \
        "$stdout" "$stderr" >>"$edge_captures_tsv"
done

terminate_owned "$xvfb_pid" "$xvfb_pgid" "$xvfb_start" Xvfb 5 || fail "Xvfb process group survived cleanup"
xvfb_pid=
xvfb_pgid=
xvfb_start=

# Browser capture. The browser is headless and uses no DISPLAY. Each route gets
# a fresh profile so persisted egui/browser state cannot influence another view.
unset DISPLAY WAYLAND_DISPLAY WINIT_UNIX_BACKEND LD_PRELOAD
wasm_dist="$evidence_dir/trunk-dist"
trunk_log="$wasm_dir/trunk.log"
browser_port=$(python3 -B - <<'PY'
import socket

with socket.socket() as sock:
    sock.bind(("127.0.0.1", 0))
    print(sock.getsockname()[1])
PY
)
(
    cd "$crate_dir"
    exec setsid --wait trunk serve index.html --release --offline --locked \
        --no-autoreload --disable-address-lookup --address 127.0.0.1 \
        --port "$browser_port" --dist "$wasm_dist" --no-color
) >"$trunk_log" 2>&1 &
trunk_pid=$!
assert_owned_group "$trunk_pid" trunk || fail "trunk process group was not isolated"
trunk_pgid="$owned_pgid"
trunk_start="$owned_start"
trunk_ready_deadline=$(( $(date +%s) + 90 ))
for _ in $(seq 1 180); do
    if ! (( $(date +%s) < trunk_ready_deadline )); then
        break
    fi
    if timeout --preserve-status --kill-after=1s 6s \
        curl --noproxy '*' --connect-timeout 2 --max-time 5 --fail --silent \
        "http://127.0.0.1:$browser_port/" >/dev/null; then
        break
    fi
    process_running "$trunk_pid" || fail "trunk exited; see $trunk_log"
    sleep 0.5
done
timeout --preserve-status --kill-after=1s 6s curl --noproxy '*' --connect-timeout 2 --max-time 5 --fail --silent \
    "http://127.0.0.1:$browser_port/" >/dev/null || fail "trunk did not become ready; see $trunk_log"

for index in "${!slugs[@]}"; do
    slug="${slugs[$index]}"
    study="${studies[$index]}"
    trial="${trials[$index]}"
    param="${params[$index]}"
    png="$wasm_dir/$slug.png"
    cdp_log="$wasm_dir/$slug.cdp.log"
    dom="$wasm_dir/$slug.dom.html"
    profile="$evidence_dir/chrome-profile-$slug"
    current_profile="$profile"
    [[ ! -e "$profile" ]] || fail "browser profile already exists: $profile"
    mkdir -p "$profile"
    query="?view=$slug&study=$study"
    [[ "$trial" == - ]] || query+="&trial=$trial"
    [[ "$param" == - ]] || query+="&param=$param"
    cdp_port=$(python3 -B - <<'PY'
import socket

with socket.socket() as sock:
    sock.bind(("127.0.0.1", 0))
    print(sock.getsockname()[1])
PY
)
    # Chrome 150 headless needs the full SwiftShader-backed ANGLE driver for
    # compositor pixels; the fallback-only `swiftshader-webgl` mode creates a
    # WebGL2 context but leaves Page.captureScreenshot on the CSS background.
    # SwiftShader lowers renderer security guarantees, so this browser may load
    # only the repository-built page served from the literal loopback origin.
    # Chrome's browser, renderer, GPU, and network sandboxes remain enabled.
    # Empty disposable profiles need no desktop credential store. Avoid portal
    # requests to the caller's desktop session; never use a personal profile.
    setsid --wait google-chrome \
        --headless=new \
        --remote-debugging-port="$cdp_port" \
        --remote-debugging-address=127.0.0.1 \
        --user-data-dir="$profile" \
        --password-store=basic \
        --window-size=1280,800 \
        --force-device-scale-factor=1 \
        --hide-scrollbars \
        --no-first-run \
        --no-default-browser-check \
        --disable-background-networking \
        --disable-component-update \
        --disable-sync \
        --disable-extensions \
        --disable-component-extensions-with-background-pages \
        --no-proxy-server \
        --disable-quic \
        --metrics-recording-only \
        --run-all-compositor-stages-before-draw \
        --use-gl=angle \
        --use-angle=swiftshader \
        --enable-unsafe-swiftshader \
        >"$wasm_dir/$slug.chrome.stdout" 2>"$wasm_dir/$slug.chrome.stderr" &
    chrome_pid=$!
    assert_owned_group "$chrome_pid" "chrome $slug" || fail "chrome $slug process group was not isolated"
    chrome_pgid="$owned_pgid"
    chrome_start="$owned_start"
    timeout --preserve-status --kill-after=5s 45s python3 -B "$crate_dir/scripts/cdp_capture.py" \
        --cdp-port "$cdp_port" --url "http://127.0.0.1:$browser_port/$query" \
        --view "$slug" --study "$study" --trial "$trial" --param "$param" \
        --png "$png" --dom "$dom" \
        >"$cdp_log" 2>>"$wasm_dir/$slug.chrome.stderr" \
        || fail "wasm $slug browser capture failed; see $wasm_dir/$slug.chrome.stderr and $cdp_log"
    terminate_owned "$chrome_pid" "$chrome_pgid" "$chrome_start" chrome 5 \
        || fail "chrome $slug process group survived cleanup"
    chrome_pid=
    chrome_pgid=
    chrome_start=
    if ! bounded_remove "$profile"; then
        fail "could not remove Chrome profile $profile"
    fi
    current_profile=
    rg -q 'data-atune-ready="true"' "$dom" \
        || fail "wasm $slug did not report the ready state; see $dom and $wasm_dir/$slug.chrome.stderr"
    rg -q "data-atune-view=\"$slug\"" "$dom" || fail "wasm $slug selected the wrong view; see $dom"
    rg -q "data-atune-trial=\"$trial\"" "$dom" || fail "wasm $slug selected the wrong trial; see $dom"
    rg -q "data-atune-param=\"$param\"" "$dom" || fail "wasm $slug selected the wrong parameter; see $dom"
    console_count=$(python3 -B - "$dom" <<'PY'
import re
import sys

dom = open(sys.argv[1], encoding="utf-8").read()
match = re.search(r'id="atune-console-errors"[^>]*data-count="(\d+)"', dom)
print(match.group(1) if match else "missing")
PY
)
    [[ "$console_count" == 0 ]] \
        || fail "wasm $slug reported $console_count console errors; see $wasm_dir/$slug.dom.html"
    check_png "$png"
    printf 'wasm\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$slug" "$study" "$trial" "$param" "$png" "$png_colors" \
        "$wasm_dir/$slug.chrome.stdout" "$wasm_dir/$slug.chrome.stderr" "$cdp_log" "$dom" >>"$captures_tsv"
done

terminate_owned "$trunk_pid" "$trunk_pgid" "$trunk_start" trunk 5 || fail "trunk process group survived cleanup"
trunk_pid=
trunk_pgid=
trunk_start=
recheck_source_hashes || fail "source tree changed during visual capture"

(
    cd "$evidence_dir"
    find native wasm -type f -name '*.png' -print | sort | xargs sha256sum >SHA256SUMS
)

ATUNE_VISUAL_RUSTC="$rustc_version" \
ATUNE_VISUAL_CARGO="$cargo_version" \
ATUNE_VISUAL_TRUNK="$trunk_version" \
ATUNE_VISUAL_CHROME="$chrome_version" \
ATUNE_VISUAL_XVFB="$xvfb_version" \
ATUNE_VISUAL_XDPYINFO="$xdpyinfo_version" \
ATUNE_VISUAL_IDENTIFY="$identify_version" \
ATUNE_VISUAL_GIT_DIRTY="$git_dirty" \
ATUNE_VISUAL_TRACKED_DIFF="$tracked_diff_sha256" \
ATUNE_VISUAL_SOURCE_TREE="$source_tree_sha256" \
ATUNE_VISUAL_UNTRACKED_TREE="$untracked_tree_sha256" \
ATUNE_VISUAL_CURRENT_TRACKED_DIFF="$current_tracked_diff_sha256" \
ATUNE_VISUAL_CURRENT_SOURCE_TREE="$current_source_tree_sha256" \
ATUNE_VISUAL_CURRENT_UNTRACKED_TREE="$current_untracked_tree_sha256" \
ATUNE_VISUAL_SCRIPT_DIR="$script_dir" \
ATUNE_VISUAL_XVFB_DISPLAY="$xvfb_display" \
ATUNE_VISUAL_XVFB_ATTEMPT="$xvfb_attempt" \
ATUNE_VISUAL_XVFB_STDOUT="${xvfb_stdout#"$evidence_dir"/}" \
ATUNE_VISUAL_XVFB_STDERR="${xvfb_stderr#"$evidence_dir"/}" \
ATUNE_VISUAL_BROWSER_PORT="$browser_port" \
python3 -B -X faulthandler - "$head_commit" "$iteration" "$captures_tsv" "$edge_captures_tsv" "$evidence_dir/manifest.json" <<'PY' \
    >"$evidence_dir/manifest.stdout" 2>"$evidence_dir/manifest.stderr"
import hashlib
import json
import os
import re
import sys
from pathlib import Path

head, iteration, captures_path, edge_captures_path, manifest_path = sys.argv[1:]
root = Path(manifest_path).parent
script_dir = Path(os.environ["ATUNE_VISUAL_SCRIPT_DIR"])
sys.path.insert(0, str(script_dir))
from cdp_capture import (
    EXPECTED_SCREENSHOT_SIZE,
    inspect_png,
    publish_json_manifest,
    validate_capture_png_path,
    with_python_runtime_identity,
)
from visual_checks import (
    contentful_color_count,
    renderer_identity_from_browser_log,
    renderer_identity_from_native_logs,
    scan_evidence,
)

def relative(path):
    return str(Path(path).relative_to(root))

def ready_for_capture(backend, slug, study, trial, param, stdout, stderr, dom):
    if backend == "native":
        marker = f"ATUNE_GUI_READY view={slug} study={study} trial={trial} param={param} frame=1"
        return marker in (Path(stdout).read_text(encoding="utf-8") +
                          Path(stderr).read_text(encoding="utf-8"))
    document = Path(dom).read_text(encoding="utf-8")
    return (
        re.search(r'data-atune-ready=["\']true["\']', document) is not None
        and re.search(rf'data-atune-view=["\']{re.escape(slug)}["\']', document) is not None
        and re.search(rf'data-atune-study=["\']{study}["\']', document) is not None
        and re.search(rf'data-atune-trial=["\']{re.escape(trial)}["\']', document) is not None
        and re.search(rf'data-atune-param=["\']{re.escape(param)}["\']', document) is not None
    )

scan = scan_evidence(root)
if scan["render_errors"] or scan["console_errors"] or not scan["stderr_clean"]:
    raise SystemExit("visual logs contain errors; inspect manifest error_scans")

captures = []
seen_routes = set()
seen_png_paths = set()
renderer_identities = {"native": [], "wasm": []}
with open(captures_path, encoding="utf-8") as source:
    next(source)
    for row in source:
        (backend, slug, study, trial, param, png, colors, stdout, stderr,
         cdp_log, dom) = row.rstrip("\n").split("\t")
        png_path = Path(png)
        route = (
            backend,
            slug,
            int(study),
            None if trial == "-" else int(trial),
            None if param == "-" else param,
        )
        if route in seen_routes:
            raise SystemExit(f"duplicate capture route: {route}")
        seen_routes.add(route)
        try:
            png_key = validate_capture_png_path(root, backend, slug, png_path)
        except ValueError as error:
            raise SystemExit(str(error)) from error
        if png_key in seen_png_paths:
            raise SystemExit(f"duplicate PNG path: {png_key}")
        seen_png_paths.add(png_key)
        try:
            strict_dimensions, strict_color_count = inspect_png(png_path.read_bytes())
        except (OSError, ValueError) as error:
            raise SystemExit(f"strict PNG validation failed for {png_path}: {error}") from error
        if strict_dimensions != EXPECTED_SCREENSHOT_SIZE:
            raise SystemExit(
                f"unexpected dimensions for {png_path}: "
                f"{strict_dimensions[0]}x{strict_dimensions[1]}"
            )
        reported_color_count = int(colors)
        if reported_color_count != strict_color_count:
            raise SystemExit(
                f"TSV color count disagrees with strict decoder for {png_path}: "
                f"reported {reported_color_count}, decoded {strict_color_count}"
            )
        color_count = strict_color_count
        if not contentful_color_count(strict_color_count):
            raise SystemExit(f"blank or unpainted screenshot: {png_path}")
        ready = ready_for_capture(backend, slug, int(study), trial, param, stdout, stderr, dom) \
            and contentful_color_count(strict_color_count)
        if not ready:
            raise SystemExit(f"capture did not prove painted readiness: {backend}/{slug}")
        try:
            if backend == "native":
                renderer_identity = renderer_identity_from_native_logs(
                    Path(stdout).read_text(encoding="utf-8"),
                    Path(stderr).read_text(encoding="utf-8"),
                )
            else:
                renderer_identity = renderer_identity_from_browser_log(
                    Path(cdp_log).read_text(encoding="utf-8")
                )
        except (OSError, ValueError) as error:
            raise SystemExit(
                f"{backend} {slug} did not prove its application renderer identity: {error}"
            ) from error
        renderer_identities[backend].append(renderer_identity)
        capture_paths = [stdout, stderr]
        if cdp_log != "-":
            capture_paths.append(cdp_log)
        capture_scans = [
            scan_entry for scan_entry in scan["log_scans"]
            if scan_entry["path"] in {relative(path) for path in capture_paths}
        ]
        capture_render_errors = [
            {"path": entry["path"], **error}
            for entry in capture_scans
            for error in entry["errors"]
        ]
        capture_console_errors = [
            error for error in scan["console_errors"]
            if dom != "-" and error["path"] == relative(dom)
        ]
        stderr_scan = next(
            (entry for entry in capture_scans if entry["path"] == relative(stderr)),
            {"errors": []},
        )
        captures.append({
            "backend": backend,
            "slug": slug,
            "study": int(study),
            "trial": None if trial == "-" else int(trial),
            "parameter": None if param == "-" else param,
            "path": relative(png_path),
            "sha256": hashlib.sha256(png_path.read_bytes()).hexdigest(),
            "dimensions": {
                "width": strict_dimensions[0],
                "height": strict_dimensions[1],
            },
            "color_count": color_count,
            "ready": ready,
            "renderer_identity": renderer_identity,
            "console_errors": capture_console_errors,
            "render_errors": capture_render_errors,
            "stderr_clean": not stderr_scan["errors"],
            "stdout": relative(stdout),
            "stderr": relative(stderr),
            **({"cdp_log": relative(cdp_log)}
               if cdp_log != "-" else {}),
            **({"dom": relative(dom)} if dom != "-" else {}),
        })

edge_captures = []
edge_routes = set()
with open(edge_captures_path, encoding="utf-8") as source:
    next(source)
    for row in source:
        (fixture, slug, study, trial, param, png, colors, stdout, stderr) = \
            row.rstrip("\n").split("\t")
        route = (
            fixture,
            slug,
            int(study),
            None if trial == "-" else int(trial),
            None if param == "-" else param,
        )
        if route in edge_routes:
            raise SystemExit(f"duplicate edge capture route: {route}")
        edge_routes.add(route)
        png_path = Path(png)
        expected_png = root / "native" / f"edge-{fixture}-{slug}.png"
        if png_path.resolve(strict=False) != expected_png.resolve(strict=False):
            raise SystemExit(
                f"PNG path does not match edge route {fixture}/{slug}: "
                f"got {png_path.resolve(strict=False)}, expected {expected_png.resolve(strict=False)}"
            )
        if png_path.resolve(strict=False) in seen_png_paths:
            raise SystemExit(f"duplicate PNG path: {png_path.resolve(strict=False)}")
        seen_png_paths.add(png_path.resolve(strict=False))
        try:
            strict_dimensions, strict_color_count = inspect_png(png_path.read_bytes())
        except (OSError, ValueError) as error:
            raise SystemExit(f"strict PNG validation failed for {png_path}: {error}") from error
        if strict_dimensions != EXPECTED_SCREENSHOT_SIZE:
            raise SystemExit(
                f"unexpected dimensions for {png_path}: "
                f"{strict_dimensions[0]}x{strict_dimensions[1]}"
            )
        reported_color_count = int(colors)
        if reported_color_count != strict_color_count:
            raise SystemExit(
                f"TSV color count disagrees with strict decoder for {png_path}: "
                f"reported {reported_color_count}, decoded {strict_color_count}"
            )
        if not contentful_color_count(strict_color_count):
            raise SystemExit(f"blank or unpainted screenshot: {png_path}")
        ready = ready_for_capture(
            "native", slug, int(study), trial, param, stdout, stderr, "-"
        ) and contentful_color_count(strict_color_count)
        if not ready:
            raise SystemExit(f"edge capture did not prove painted readiness: {fixture}/{slug}")
        try:
            renderer_identity = renderer_identity_from_native_logs(
                Path(stdout).read_text(encoding="utf-8"),
                Path(stderr).read_text(encoding="utf-8"),
            )
        except (OSError, ValueError) as error:
            raise SystemExit(
                f"native edge {fixture}/{slug} did not prove its application renderer identity: {error}"
            ) from error
        renderer_identities["native"].append(renderer_identity)
        capture_paths = [stdout, stderr]
        capture_scans = [
            scan_entry for scan_entry in scan["log_scans"]
            if scan_entry["path"] in {relative(path) for path in capture_paths}
        ]
        capture_render_errors = [
            {"path": entry["path"], **error}
            for entry in capture_scans
            for error in entry["errors"]
        ]
        stderr_scan = next(
            (entry for entry in capture_scans if entry["path"] == relative(stderr)),
            {"errors": []},
        )
        edge_captures.append({
            "fixture": fixture,
            "backend": "native",
            "slug": slug,
            "study": int(study),
            "trial": None if trial == "-" else int(trial),
            "parameter": None if param == "-" else param,
            "path": relative(png_path),
            "sha256": hashlib.sha256(png_path.read_bytes()).hexdigest(),
            "dimensions": {
                "width": strict_dimensions[0],
                "height": strict_dimensions[1],
            },
            "color_count": strict_color_count,
            "ready": ready,
            "renderer_identity": renderer_identity,
            "console_errors": [],
            "render_errors": capture_render_errors,
            "stderr_clean": not stderr_scan["errors"],
            "stdout": relative(stdout),
            "stderr": relative(stderr),
        })

captures.sort(key=lambda item: (item["backend"], item["slug"]))
edge_captures.sort(key=lambda item: (item["fixture"], item["slug"]))
if len(captures) != 18:
    raise SystemExit(f"expected 18 captures, got {len(captures)}")
if len(edge_captures) != 4:
    raise SystemExit(f"expected 4 edge captures, got {len(edge_captures)}")
expected = {
    ("native", "history", 0, None, None),
    ("native", "bands", 0, 0, None),
    ("native", "parallel", 0, None, None),
    ("native", "importance", 0, None, None),
    ("native", "pareto", 1, None, None),
    ("native", "lineage", 0, None, None),
    ("native", "slice", 0, None, "lr"),
    ("native", "growth", 2, None, "x"),
    ("native", "findings", 0, None, None),
}
expected |= {
    ("wasm", slug, study, trial, parameter)
    for _, slug, study, trial, parameter in expected
}
actual = {(item["backend"], item["slug"], item["study"], item["trial"], item["parameter"])
         for item in captures}
if actual != expected:
    raise SystemExit(f"unexpected capture routes: {sorted(actual ^ expected)}")
expected_edges = {
    ("running-only", "slice", 0, None, "running"),
    ("running-only", "growth", 0, None, "running"),
    ("policy-only", "slice", 0, None, "policy_only"),
    ("policy-only", "growth", 0, None, "policy_only"),
}
actual_edges = {
    (item["fixture"], item["slug"], item["study"], item["trial"], item["parameter"])
    for item in edge_captures
}
if actual_edges != expected_edges:
    raise SystemExit(f"unexpected edge capture routes: {sorted(actual_edges ^ expected_edges)}")

def one_renderer_identity(backend):
    identities = renderer_identities[backend]
    if not identities:
        raise SystemExit(f"no {backend} application renderer identity was captured")
    serialized = {json.dumps(identity, sort_keys=True) for identity in identities}
    if len(serialized) != 1:
        raise SystemExit(f"{backend} application renderer identity changed between captures")
    return identities[0]

native_renderer_identity = one_renderer_identity("native")
wasm_renderer_identity = one_renderer_identity("wasm")

manifest = with_python_runtime_identity({
    "status": "passed",
    "head": head,
    "iteration": int(iteration),
    "git_dirty": os.environ["ATUNE_VISUAL_GIT_DIRTY"] == "true",
    "tracked_diff_sha256": os.environ["ATUNE_VISUAL_TRACKED_DIFF"],
    "source_tree_sha256": os.environ["ATUNE_VISUAL_SOURCE_TREE"],
    "source_files": "source-files.sha256",
    "untracked_tree_sha256": os.environ["ATUNE_VISUAL_UNTRACKED_TREE"],
    "untracked_files": "untracked-files.sha256",
    "source_hash_recheck": {
        "tracked_diff_sha256": os.environ["ATUNE_VISUAL_CURRENT_TRACKED_DIFF"],
        "source_tree_sha256": os.environ["ATUNE_VISUAL_CURRENT_SOURCE_TREE"],
        "untracked_tree_sha256": os.environ["ATUNE_VISUAL_CURRENT_UNTRACKED_TREE"],
        "matched_initial": (
            os.environ["ATUNE_VISUAL_CURRENT_TRACKED_DIFF"] == os.environ["ATUNE_VISUAL_TRACKED_DIFF"]
            and os.environ["ATUNE_VISUAL_CURRENT_SOURCE_TREE"] == os.environ["ATUNE_VISUAL_SOURCE_TREE"]
            and os.environ["ATUNE_VISUAL_CURRENT_UNTRACKED_TREE"] == os.environ["ATUNE_VISUAL_UNTRACKED_TREE"]
        ),
    },
    "native_display": {
        "server": "Xvfb",
        "displayfd": int(os.environ["ATUNE_VISUAL_XVFB_DISPLAY"]),
        "allocation_attempt": int(os.environ["ATUNE_VISUAL_XVFB_ATTEMPT"]),
        "collision_retries": int(os.environ["ATUNE_VISUAL_XVFB_ATTEMPT"]) - 1,
        "screen": "1280x800x24",
        "tcp": "disabled",
        "probe": "native/xvfb.xdpyinfo",
        "displayfd_output": os.environ["ATUNE_VISUAL_XVFB_STDOUT"],
        "allocator_diagnostics": os.environ["ATUNE_VISUAL_XVFB_STDERR"],
        "allocator_diagnostics_sha256": hashlib.sha256(
            (root / os.environ["ATUNE_VISUAL_XVFB_STDERR"]).read_bytes()
        ).hexdigest(),
    },
    "browser_origin": f"http://127.0.0.1:{os.environ['ATUNE_VISUAL_BROWSER_PORT']}",
    "wasm_server_log": "wasm/trunk.log",
    "viewport": {"width": 1280, "height": 800, "pixels_per_point": 1},
    "theme": "dark",
    "fonts": "eframe default_fonts",
    "animations": "disabled",
    "dithering": "disabled",
    "native_backend": "eframe Glow/OpenGL",
    "wasm_backend": "eframe Glow/WebGL2",
    "native_renderer_identity": native_renderer_identity,
    "wasm_renderer_identity": wasm_renderer_identity,
    "captures": captures,
    "edge_captures": edge_captures,
    "tool_versions": {
        "rustc": os.environ["ATUNE_VISUAL_RUSTC"],
        "cargo": os.environ["ATUNE_VISUAL_CARGO"],
        "trunk": os.environ["ATUNE_VISUAL_TRUNK"],
        "chrome": os.environ["ATUNE_VISUAL_CHROME"],
        "xvfb": os.environ["ATUNE_VISUAL_XVFB"],
        "xdpyinfo": os.environ["ATUNE_VISUAL_XDPYINFO"],
        "identify": os.environ["ATUNE_VISUAL_IDENTIFY"],
    },
    "error_scans": scan["log_scans"],
    "console_errors": scan["console_errors"],
    "render_errors": scan["render_errors"],
    "stderr_clean": scan["stderr_clean"],
})
publish_json_manifest(Path(manifest_path), manifest)
PY

png_count=$(find "$native_dir" "$wasm_dir" -type f -name '*.png' | wc -l)
expected_png_count=$((18 + ${#edge_views[@]}))
[[ "$png_count" -eq "$expected_png_count" ]] ||
    fail "expected $expected_png_count PNGs, found $png_count"
printf 'visual evidence passed: %s\n' "$evidence_dir"
