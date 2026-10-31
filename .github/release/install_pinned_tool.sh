#!/usr/bin/env bash
# Installs one CI tool from its pinned upstream release archive instead of
# building it with `cargo install` on every run.
#
# usage: install_pinned_tool.sh <bin-dir> <tool> <version>
#
# The runners start each job without a tool cache (ARM64 runners in a fresh
# container, and no GitHub Actions caches are used), so `cargo install`
# rebuilt cargo-deny, cargo-audit, cargo-machete, cargo-llvm-cov and trunk
# from source in every run. Each one now comes from the tool's own GitHub
# release, one archive per runner architecture: RUNNER_ARCH X64 or ARM64.
# The table below fixes each archive's URL and SHA-256,
# so a version without a row, or an archive whose digest differs, fails the
# step before anything runs. The one binary is extracted into a fresh
# directory under RUNNER_TEMP, must print exactly the pinned version, and is
# then moved into <bin-dir>, which goes on GITHUB_PATH; nothing is written to
# the account's Cargo home, which on a persistent runner outlives the job. A
# caller that needs the tool in the same step also prepends <bin-dir> to its
# own PATH.
#
# Static musl builds wherever upstream publishes one: the GNU builds need a
# newer glibc than some runners carry (docs.yml's Lychee step met that on
# glibc 2.35). cargo-audit and cargo-machete publish no aarch64 musl
# build at these versions, so ARM64 takes their GNU build: cargo-audit's needs
# glibc 2.18, cargo-machete's glibc 2.39, which the ARM64 runner image
# (Ubuntu 24.04) has.
#
# To move a pin, change the workflow's version variable and the rows here
# together: take each URL from the release page and check its digest against
# upstream's published `.sha256` file where there is one (cargo-deny,
# cargo-machete, trunk) and against the digest GitHub's release API lists for
# the asset (cargo-llvm-cov, cargo-audit publish no checksum file).
set -euo pipefail

if [ "$#" -ne 3 ]; then
    echo "usage: install_pinned_tool.sh <bin-dir> <tool> <version>" >&2
    exit 2
fi
bin_dir=$1 tool=$2 version=$3
: "${RUNNER_TEMP:?RUNNER_TEMP must be set}" "${RUNNER_ARCH:?RUNNER_ARCH must be set}"
: "${GITHUB_PATH:?GITHUB_PATH must be set}"
case "$bin_dir" in
    "$RUNNER_TEMP"/*) ;;
    *) echo "error: bin directory must be under RUNNER_TEMP: $bin_dir" >&2; exit 2 ;;
esac

# One row per tool, version and runner architecture. `member` is the binary's
# path inside the archive.
case "$tool $version $RUNNER_ARCH" in
    "cargo-deny 0.20.2 X64")
        url=https://github.com/EmbarkStudios/cargo-deny/releases/download/0.20.2/cargo-deny-0.20.2-x86_64-unknown-linux-musl.tar.gz
        sha256=9f12ed4c49936e09b48bf862b595cde2fe64fcbd9d74dfacac6131ca824c8d5f
        member=cargo-deny-0.20.2-x86_64-unknown-linux-musl/cargo-deny ;;
    "cargo-deny 0.20.2 ARM64")
        url=https://github.com/EmbarkStudios/cargo-deny/releases/download/0.20.2/cargo-deny-0.20.2-aarch64-unknown-linux-musl.tar.gz
        sha256=995c82be0defc7a025cae49a2aa2644ce8245c9a3318fc4103907c6a285e8c7d
        member=cargo-deny-0.20.2-aarch64-unknown-linux-musl/cargo-deny ;;
    "cargo-audit 0.22.2 X64")
        url=https://github.com/rustsec/rustsec/releases/download/cargo-audit%2Fv0.22.2/cargo-audit-x86_64-unknown-linux-musl-v0.22.2.tgz
        sha256=7fb9497f8594b389e5fce5ef9b92db08432996895b2e0c5a0167a69ed445c428
        member=cargo-audit-x86_64-unknown-linux-musl-v0.22.2/cargo-audit ;;
    "cargo-audit 0.22.2 ARM64")
        url=https://github.com/rustsec/rustsec/releases/download/cargo-audit%2Fv0.22.2/cargo-audit-aarch64-unknown-linux-gnu-v0.22.2.tgz
        sha256=c6603814ddaa45e51263dafd31c0ac98808f688d26f7395804f9670b0fd599dd
        member=cargo-audit-aarch64-unknown-linux-gnu-v0.22.2/cargo-audit ;;
    "cargo-machete 0.9.2 X64")
        url=https://github.com/bnjbvr/cargo-machete/releases/download/v0.9.2/cargo-machete-v0.9.2-x86_64-unknown-linux-musl.tar.gz
        sha256=48200087f54c55aabcd4db4af1e25742b49846c02a1b1bfa134711945b35b2e9
        member=cargo-machete-v0.9.2-x86_64-unknown-linux-musl/cargo-machete ;;
    "cargo-machete 0.9.2 ARM64")
        url=https://github.com/bnjbvr/cargo-machete/releases/download/v0.9.2/cargo-machete-v0.9.2-aarch64-unknown-linux-gnu.tar.gz
        sha256=6f96c3e6026a5bdd241b6ae600c6fb86c9197c6e189a894f91371baa01fd10f5
        member=cargo-machete-v0.9.2-aarch64-unknown-linux-gnu/cargo-machete ;;
    "cargo-llvm-cov 0.9.1 X64")
        url=https://github.com/taiki-e/cargo-llvm-cov/releases/download/v0.9.1/cargo-llvm-cov-x86_64-unknown-linux-musl.tar.gz
        sha256=3fca950394a3c49457657c158b1619cec8dfd2647ae5b48746734c0ab969a522
        member=cargo-llvm-cov ;;
    "cargo-llvm-cov 0.9.1 ARM64")
        url=https://github.com/taiki-e/cargo-llvm-cov/releases/download/v0.9.1/cargo-llvm-cov-aarch64-unknown-linux-musl.tar.gz
        sha256=49c0085628392a8d727c4464d91ec417c613c5015f5197cd16d5c05aa3fb5ad1
        member=cargo-llvm-cov ;;
    "trunk 0.21.14 X64")
        url=https://github.com/trunk-rs/trunk/releases/download/v0.21.14/trunk-x86_64-unknown-linux-musl.tar.gz
        sha256=a67f4054b249fe9acc5fabc25de1aebf19783aca3ad6ff64bf34d7da44d0ea20
        member=trunk ;;
    "trunk 0.21.14 ARM64")
        url=https://github.com/trunk-rs/trunk/releases/download/v0.21.14/trunk-aarch64-unknown-linux-musl.tar.gz
        sha256=e8e2a2bb423ce6702ab9f4f02f8c9ae99d790f0301f7634e986b2dd8706019cc
        member=trunk ;;
    *)
        echo "error: no pinned archive for $tool $version on runner architecture $RUNNER_ARCH" >&2
        exit 1 ;;
esac

# What each binary prints for its version, invoked directly rather than
# through cargo: cargo-llvm-cov wants its subcommand name first.
case "$tool" in
    cargo-llvm-cov) version_args=(llvm-cov --version) expected="cargo-llvm-cov $version" ;;
    cargo-machete) version_args=(--version) expected="$version" ;;
    *) version_args=(--version) expected="$tool $version" ;;
esac

if [ -e "$bin_dir/$tool" ]; then
    echo "error: $bin_dir/$tool already exists" >&2
    exit 1
fi
work="$(mktemp -d "$RUNNER_TEMP/atune-$tool.XXXXXXXX")"
trap 'rm -rf -- "$work"' EXIT
archive="$work/archive.tar.gz"
curl --fail --silent --show-error --location --retry 3 --retry-delay 2 --retry-max-time 120 \
    --connect-timeout 15 --max-time 300 --proto '=https' --proto-redir '=https' --tlsv1.2 --output "$archive" "$url"
printf '%s  %s\n' "$sha256" "$archive" | sha256sum --check --strict
leading="${member//[!\/]/}"
tar --extract --gzip --no-same-owner --no-same-permissions \
    --strip-components="${#leading}" --file "$archive" --directory "$work" "$member"
binary="$work/${member##*/}"
if [ ! -f "$binary" ] || [ ! -x "$binary" ]; then
    echo "error: $member is not an executable file in the archive" >&2
    exit 1
fi
reported="$("$binary" "${version_args[@]}")"
if [ "$reported" != "$expected" ]; then
    echo "error: $tool reports '$reported', expected '$expected'" >&2
    exit 1
fi
mkdir -p "$bin_dir"
mv -- "$binary" "$bin_dir/$tool"
printf '%s\n' "$bin_dir" >> "$GITHUB_PATH"
printf 'installed %s %s (%s) from %s, archive sha256 %s\n' "$tool" "$version" "$RUNNER_ARCH" "$url" "$sha256"
