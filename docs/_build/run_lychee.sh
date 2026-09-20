#!/usr/bin/env bash
# Run the checked-in link-check scope with an already-installed Lychee binary.

set -euo pipefail

if [ "$#" -ne 1 ]; then
    echo "usage: $0 /absolute/path/to/lychee" >&2
    exit 2
fi

lychee="$1"
if [ ! -x "$lychee" ]; then
    echo "::error::Lychee binary is not executable: $lychee" >&2
    exit 1
fi
if [ ! -d site ]; then
    echo "::error::Lychee input directory is missing: site" >&2
    exit 1
fi

# lychee-action's default `failIfEmpty` rejects a glob that matches no files.
first_html="$(find site -type f -name '*.html' -print -quit)"
if [ -z "$first_html" ]; then
    echo "::error::Lychee input glob matched no HTML files: site/**/*.html" >&2
    exit 1
fi

test -n "${RUNNER_TEMP:-}"
test -d "$RUNNER_TEMP"
report_dir="$(mktemp -d "$RUNNER_TEMP/lychee-report.XXXXXXXX")"
case "$report_dir" in
    "$RUNNER_TEMP"/*) ;;
    *)
        echo "::error::Lychee report directory escaped RUNNER_TEMP: $report_dir" >&2
        exit 1
        ;;
esac
report="$report_dir/report.json"

set +e
"$lychee" \
    --offline \
    --no-progress \
    --exclude-path site/api/rust \
    --exclude-path site/404.html \
    --format json \
    --output "$report" \
    'site/**/*.html'
checker_status=$?
set -e
if [ "$checker_status" -ne 0 ]; then
    echo "::error::Lychee failed with exit $checker_status; report: $report" >&2
    if [ -s "$report" ]; then
        if ! python3 - "$report" <<'PY'
import json
import pathlib
import sys

report = pathlib.Path(sys.argv[1])
try:
    payload = json.loads(report.read_text(encoding="utf-8"))
except (OSError, UnicodeError, json.JSONDecodeError) as error:
    print(f"Lychee report could not be parsed: {error}", file=sys.stderr)
else:
    error_map = payload.get("error_map", {})
    shown = 0
    if isinstance(error_map, dict):
        for source, failures in error_map.items():
            if not isinstance(failures, list):
                continue
            for failure in failures[:20]:
                if shown >= 20:
                    break
                if not isinstance(failure, dict):
                    continue
                status = failure.get("status", {})
                detail = status.get("text", status) if isinstance(status, dict) else status
                print(
                    f"lychee_error source={source} url={failure.get('url')} status={detail}",
                    file=sys.stderr,
                )
                shown += 1
            if shown >= 20:
                break
PY
        then
            echo "Lychee report could not be parsed." >&2
        fi
    else
        echo "Lychee produced no JSON report." >&2
    fi
    exit "$checker_status"
fi

# Parse JSON, not text or shell evaluation. Lychee exits zero for a page with no
# links, but the old action's `failIfEmpty` rejected an empty check; retain that
# contract explicitly and fail closed on malformed or missing reports.
if ! python3 - "$report" <<'PY'
import json
import pathlib
import sys

report = pathlib.Path(sys.argv[1])
try:
    payload = json.loads(report.read_text(encoding="utf-8"))
except (OSError, UnicodeError, json.JSONDecodeError) as error:
    raise SystemExit(f"invalid Lychee JSON report {report}: {error}")

if not isinstance(payload, dict) or type(payload.get("total")) is not int:
    raise SystemExit(f"Lychee JSON report has no integer total: {report}")
if payload["total"] <= 0:
    raise SystemExit(f"Lychee found zero links; report: {report}")
print(f"lychee_links={payload['total']}")
PY
then
    echo "::error::Lychee report failed the nonempty-link check: $report" >&2
    exit 1
fi
