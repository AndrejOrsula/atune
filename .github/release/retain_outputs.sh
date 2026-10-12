#!/usr/bin/env bash
# Copies job outputs to a run-specific directory and records their SHA-256 hashes.
# directory, is copied beside the checkout and outside its cleanup, into
# $RUNNER_WORKSPACE/ci-outputs/<run>-<attempt>/<label>/, and its SHA-256 goes
# directory, so a maintainer copies files out on the runner itself.
#
# usage: retain_outputs.sh [--allow-missing] <label> <path>...
#
# Without --allow-missing, a missing path fails the step; with it, missing
# paths are listed and skipped, and retaining nothing is not an error.
set -euo pipefail

allow_missing=0
if [ "${1:-}" = "--allow-missing" ]; then
    allow_missing=1
    shift
fi
if [ "$#" -lt 2 ]; then
    echo "usage: retain_outputs.sh [--allow-missing] <label> <path>..." >&2
    exit 2
fi
label=$1
shift
case "$label" in
    "" | */* | .*) echo "error: label must be a plain name: $label" >&2; exit 2 ;;
esac
: "${RUNNER_WORKSPACE:?}" "${GITHUB_RUN_ID:?}" "${GITHUB_RUN_ATTEMPT:?}"

# macOS runners ship `shasum` rather than `sha256sum`.
digest() {
    if command -v sha256sum > /dev/null; then
        sha256sum "$1" | cut -d' ' -f1
    else
        shasum -a 256 "$1" | cut -d' ' -f1
    fi
}

out="$RUNNER_WORKSPACE/ci-outputs/$GITHUB_RUN_ID-$GITHUB_RUN_ATTEMPT/$label"
mkdir -p "$out"
lines=("Retained on ${RUNNER_NAME:-an unnamed runner} in $out:")
retained=0
for source in "$@"; do
    if [ ! -e "$source" ]; then
        if [ "$allow_missing" -eq 1 ]; then
            lines+=("(missing)  $source")
            continue
        fi
        echo "error: no output at $source" >&2
        exit 1
    fi
    target="$out/$(basename "$source")"
    if [ -e "$target" ]; then
        echo "error: refusing to overwrite $target" >&2
        exit 1
    fi
    cp -R "$source" "$target"
    # Hash the copy and the source file by file, so a short copy cannot pass.
    while IFS= read -r -d '' file; do
        relative=${file#"$out"/}
        copy_digest=$(digest "$file")
        source_file="$(dirname "$source")/$relative"
        if [ "$copy_digest" != "$(digest "$source_file")" ]; then
            echo "error: retained copy differs from $source_file" >&2
            exit 1
        fi
        lines+=("$copy_digest  $relative")
        retained=$((retained + 1))
    done < <(find "$target" -type f -print0 | sort -z)
done

if [ "$retained" -eq 0 ] && [ "$allow_missing" -eq 0 ]; then
    echo "error: no files to retain" >&2
    exit 1
fi
printf '%s\n' "${lines[@]}"
if [ -n "${GITHUB_STEP_SUMMARY:-}" ]; then
    {
        echo '```'
        printf '%s\n' "${lines[@]}"
        echo '```'
    } >> "$GITHUB_STEP_SUMMARY"
fi
