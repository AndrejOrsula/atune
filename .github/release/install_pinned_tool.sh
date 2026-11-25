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
    "cargo-deny 0.22.1 X64")
        url=https://github.com/EmbarkStudios/cargo-deny/releases/download/0.22.1/cargo-deny-0.22.1-x86_64-unknown-linux-musl.tar.gz
        sha256=13f7e825e9cb811c2f8de63f29b0f45851dfb53004029f0f2501af524728364d
        member=cargo-deny-0.22.1-x86_64-unknown-linux-musl/cargo-deny ;;
    "cargo-deny 0.22.1 ARM64")
        url=https://github.com/EmbarkStudios/cargo-deny/releases/download/0.22.1/cargo-deny-0.22.1-aarch64-unknown-linux-musl.tar.gz
        sha256=0bac0838a1653ce693e4602b8634d15ca179edd2198e438af9c35ab1c551d509
        member=cargo-deny-0.22.1-aarch64-unknown-linux-musl/cargo-deny ;;
    "cargo-audit 0.23.0 X64")
        url=https://github.com/rustsec/rustsec/releases/download/cargo-audit%2Fv0.23.0/cargo-audit-x86_64-unknown-linux-musl-v0.23.0.tgz
        sha256=4f01c74ed84b2dffd0b1d37012a62cdf2a92c96e25bdf8eec7fcc0d4d3eb7811
        member=cargo-audit-x86_64-unknown-linux-musl-v0.23.0/cargo-audit ;;
    "cargo-audit 0.23.0 ARM64")
        url=https://github.com/rustsec/rustsec/releases/download/cargo-audit%2Fv0.23.0/cargo-audit-aarch64-unknown-linux-gnu-v0.23.0.tgz
        sha256=00eff3158429b9629abe8748e971f29f99ee53d4cff54a25072cbb15167bdda8
        member=cargo-audit-aarch64-unknown-linux-gnu-v0.23.0/cargo-audit ;;
    "cargo-machete 0.10.1 X64")
        url=https://github.com/bnjbvr/cargo-machete/releases/download/v0.10.1/cargo-machete-v0.10.1-x86_64-unknown-linux-musl.tar.gz
        sha256=785d381985140ffa172246d82089adeb7f2eb9c774d961c48f77a4494023afb5
        member=cargo-machete-v0.10.1-x86_64-unknown-linux-musl/cargo-machete ;;
    "cargo-machete 0.10.1 ARM64")
        url=https://github.com/bnjbvr/cargo-machete/releases/download/v0.10.1/cargo-machete-v0.10.1-aarch64-unknown-linux-musl.tar.gz
        sha256=32271da65eee1b52af60aad7ed34c0466d05b58988fbaeadda510bcef5765282
        member=cargo-machete-v0.10.1-aarch64-unknown-linux-musl/cargo-machete ;;
    "cargo-llvm-cov 0.9.2 X64")
        url=https://github.com/taiki-e/cargo-llvm-cov/releases/download/v0.9.2/cargo-llvm-cov-x86_64-unknown-linux-musl.tar.gz
        sha256=8d863ab2df1fb53d4f41052b3fa4627ac003d00c46a6388ce037d17472c504ef
        member=cargo-llvm-cov ;;
    "cargo-llvm-cov 0.9.2 ARM64")
        url=https://github.com/taiki-e/cargo-llvm-cov/releases/download/v0.9.2/cargo-llvm-cov-aarch64-unknown-linux-musl.tar.gz
        sha256=dab1bfd1f25f7fcd3d6fc6abf9d71b40217a7a103e1da88c1a23111960aa4a40
        member=cargo-llvm-cov ;;
    "trunk 0.22.2 X64")
        url=https://github.com/trunk-rs/trunk/releases/download/v0.22.2/trunk-x86_64-unknown-linux-musl.tar.gz
        sha256=4a90216d93c553f3d8b7401fce0dee588e0fb1eb1c6a379ebac81fabe820f25b
        member=trunk ;;
    "trunk 0.22.2 ARM64")
        url=https://github.com/trunk-rs/trunk/releases/download/v0.22.2/trunk-aarch64-unknown-linux-musl.tar.gz
        sha256=3485963cc854763d098a9702b5c98834fa7bfed7240a457ef00a5612b403c9e1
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
