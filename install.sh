#!/bin/sh
# Install the `atune` command-line tool from a GitHub release.
#
#   curl -LsSf https://github.com/AndrejOrsula/atune/releases/latest/download/install.sh | sh
#
# The script downloads the prebuilt archive for this machine, checks its
# SHA-256 digest and copies the `atune` binary into the install directory.
#
# Environment:
#   ATUNE_VERSION      release to install, such as 0.2.0 (default: the latest)
#   ATUNE_INSTALL_DIR  directory for the binary (default: ~/.local/bin)
#
# Supported: Linux and macOS on x86_64 and aarch64. On Windows, use
# install.ps1 from the same release instead.

set -eu

REPO="AndrejOrsula/atune"
RELEASES="https://github.com/$REPO/releases"

say() {
    printf 'atune-install: %s\n' "$1" >&2
}

fail() {
    say "error: $1"
    exit 1
}

# Prints the Rust target triple of the release archive for this machine.
detect_target() {
    os=$(uname -s)
    arch=$(uname -m)
    case $os in
        Linux) os=unknown-linux-musl ;;
        Darwin) os=apple-darwin ;;
        MINGW* | MSYS* | CYGWIN* | Windows_NT)
            fail "on Windows, run in PowerShell: irm $RELEASES/latest/download/install.ps1 | iex"
            ;;
        *) fail "no prebuilt atune for $os; build it with: cargo install atune_cli" ;;
    esac
    case $arch in
        x86_64 | amd64) arch=x86_64 ;;
        aarch64 | arm64) arch=aarch64 ;;
        *) fail "no prebuilt atune for $arch; build it with: cargo install atune_cli" ;;
    esac
    # An x86_64 shell under Rosetta still gets the native Apple silicon build.
    if [ "$os-$arch" = apple-darwin-x86_64 ]; then
        if [ "$(sysctl -n hw.optional.arm64 2>/dev/null || true)" = 1 ]; then
            arch=aarch64
        fi
    fi
    printf '%s-%s\n' "$arch" "$os"
}

download() {
    if command -v curl >/dev/null 2>&1; then
        curl --proto '=https' --tlsv1.2 -fsSL "$1" -o "$2"
    elif command -v wget >/dev/null 2>&1; then
        wget --https-only -q -O "$2" "$1"
    else
        fail "curl or wget is required"
    fi
}

sha256() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$1" | cut -d ' ' -f 1
    elif command -v shasum >/dev/null 2>&1; then
        shasum -a 256 "$1" | cut -d ' ' -f 1
    else
        fail "sha256sum or shasum is required to verify the download"
    fi
}

main() {
    target=$(detect_target)
    name="atune-$target"
    if [ -n "${ATUNE_VERSION:-}" ]; then
        base="$RELEASES/download/v${ATUNE_VERSION#v}"
    else
        base="$RELEASES/latest/download"
    fi
    dir="${ATUNE_INSTALL_DIR:-${HOME:?set HOME or ATUNE_INSTALL_DIR}/.local/bin}"

    tmp=$(mktemp -d)
    trap 'rm -rf "$tmp"' EXIT
    trap 'exit 1' HUP INT TERM

    say "downloading $base/$name.tar.gz"
    for file in "$name.tar.gz" "$name.tar.gz.sha256"; do
        if ! download "$base/$file" "$tmp/$file"; then
            fail "download failed; check ATUNE_VERSION and $RELEASES"
        fi
    done
    expected=$(cut -d ' ' -f 1 <"$tmp/$name.tar.gz.sha256")
    actual=$(sha256 "$tmp/$name.tar.gz")
    if [ -z "$expected" ] || [ "$expected" != "$actual" ]; then
        fail "checksum mismatch for $name.tar.gz"
    fi

    tar -xzf "$tmp/$name.tar.gz" -C "$tmp"
    [ -f "$tmp/$name/atune" ] || fail "the archive does not contain $name/atune"

    mkdir -p "$dir"
    # Copy next to the destination, then rename, so a running atune is replaced
    # in one step.
    cp "$tmp/$name/atune" "$dir/.atune.$$"
    chmod 755 "$dir/.atune.$$"
    mv -f "$dir/.atune.$$" "$dir/atune"

    say "installed $("$dir/atune" --version) to $dir/atune"
    case ":${PATH:-}:" in
        *":$dir:"*) ;;
        *) say "add $dir to your PATH to run atune from anywhere" ;;
    esac
}

main "$@"
