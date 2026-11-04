#!/usr/bin/env bash
# Publish an existing Cargo rustup proxy before the pinned toolchain action.
#
# The action installs rustup when it cannot discover one on PATH. On a
# self-hosted runner, an existing non-writable Cargo directory makes that
# fallback fail. This bounded preflight publishes an already executable
# proxy; it never replaces or changes permissions on an existing tool.
#
# A runner whose shared Cargo proxy exists but is unusable (not
# executable for the runner account) gets a job-local rustup instead: fresh
# CARGO_HOME and RUSTUP_HOME under RUNNER_TEMP, installed with
# --no-modify-path so no shell profile changes, and published through
# GITHUB_ENV and GITHUB_PATH. The installer is a pinned rustup-init whose
# SHA-256 is checked before it runs, never a piped script; the pin is
# Linux X64 or ARM64, matching the runner. To move either pin,
# take the version from static.rust-lang.org/rustup/release-stable.toml and
# the digest from that version's rustup-init.sha256. The shared install
# stays untouched. Outside a
# runner (no RUNNER_TEMP) the unusable proxy is still an error. One runner kept
# RUNNER_TEMP between jobs, and a later job found a toolchain without rustc
# that rustup reported "unchanged", so the job-local homes start empty.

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
    if [[ -z "${RUNNER_TEMP:-}" ]]; then
        printf 'error: rustup proxy exists but is not executable: %s\n' "${candidate}" >&2
        exit 1
    fi
    : "${GITHUB_ENV:?GITHUB_ENV must be set}"
    printf '::warning::rustup proxy exists but is not executable: %s; using a job-local rustup\n' "${candidate}"
    export CARGO_HOME="${RUNNER_TEMP}/atune-cargo-home"
    export RUSTUP_HOME="${RUNNER_TEMP}/atune-rustup-home"
    rm -rf -- "${CARGO_HOME}" "${RUSTUP_HOME}"
    mkdir -p "${CARGO_HOME}" "${RUSTUP_HOME}"
    case "$(uname -s)-$(uname -m)" in
        Linux-x86_64)
            rustup_init_url=https://static.rust-lang.org/rustup/archive/1.29.2/x86_64-unknown-linux-gnu/rustup-init
            rustup_init_sha256=5be191e8c70a5007074254cb74d78dbfdd25cd5a61c27de7b8e5410122ec24f4
            ;;
        Linux-aarch64)
            rustup_init_url=https://static.rust-lang.org/rustup/archive/1.29.2/aarch64-unknown-linux-gnu/rustup-init
            rustup_init_sha256=a9c168dbea81a84671c6b7a5c1795cb0eb699020110d107ddfca427bd797e697
            ;;
        *)
            printf 'error: no pinned rustup-init for %s-%s\n' "$(uname -s)" "$(uname -m)" >&2
            exit 1
            ;;
    esac
    # rustup picks its role from the file name: keep `rustup-init`.
    rustup_init_dir="${RUNNER_TEMP}/atune-rustup-init"
    rm -rf -- "${rustup_init_dir}"
    mkdir -p "${rustup_init_dir}"
    rustup_init="${rustup_init_dir}/rustup-init"
    curl --proto '=https' --proto-redir '=https' --tlsv1.2 --retry 10 --retry-connrefused \
        --location --silent --show-error --fail --output "${rustup_init}" "${rustup_init_url}"
    printf '%s  %s\n' "${rustup_init_sha256}" "${rustup_init}" | sha256sum --check --strict
    chmod u+x -- "${rustup_init}"
    "${rustup_init}" --default-toolchain none --no-modify-path -y
    rm -rf -- "${rustup_init_dir}"
    local_rustup="${CARGO_HOME}/bin/rustup"
    if [[ ! -f "${local_rustup}" || ! -x "${local_rustup}" ]]; then
        printf 'error: job-local rustup install produced no executable: %s\n' "${local_rustup}" >&2
        exit 1
    fi
    printf 'CARGO_HOME=%s\nRUSTUP_HOME=%s\n' "${CARGO_HOME}" "${RUSTUP_HOME}" >> "${GITHUB_ENV}"
    printf '%s\n' "${CARGO_HOME}/bin" >> "${GITHUB_PATH}"
    printf 'published job-local rustup bin on GITHUB_PATH: %s\n' "${CARGO_HOME}/bin"
    exit 0
fi

printf 'rustup not found; leaving pinned action installation unchanged\n'
