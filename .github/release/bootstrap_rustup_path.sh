#!/usr/bin/env bash
# Publish an existing Cargo rustup proxy before the pinned toolchain action.
#
# The action installs rustup when it cannot discover one on PATH. On a
# self-hosted runner, an existing non-writable Cargo directory makes that
# fallback fail. This bounded preflight only publishes an already executable
# proxy; it never creates, replaces, or changes permissions on a tool.

set -euo pipefail

: "${GITHUB_PATH:?GITHUB_PATH must be set}"

path_rustup="$(command -v rustup 2>/dev/null || true)"
if [[ -n "${path_rustup}" ]]; then
    if [[ -f "${path_rustup}" && -x "${path_rustup}" ]]; then
        printf 'rustup already selected on PATH: %s\n' "${path_rustup}"
        exit 0
    fi
    printf 'error: rustup selected on PATH is not an executable file: %s\n' "${path_rustup}" >&2
    exit 1
fi

cargo_bin="${CARGO_HOME:-${HOME:?HOME must be set}/.cargo}/bin"
candidate="${cargo_bin}/rustup"
if [[ -f "${candidate}" && -x "${candidate}" ]]; then
    printf '%s\n' "${cargo_bin}" >> "${GITHUB_PATH}"
    printf 'published existing rustup bin on GITHUB_PATH: %s\n' "${cargo_bin}"
    exit 0
fi

if [[ -e "${candidate}" || -L "${candidate}" ]]; then
    printf 'error: rustup proxy exists but is not executable: %s\n' "${candidate}" >&2
    exit 1
fi

printf 'rustup not found; leaving pinned action installation unchanged\n'
