#!/usr/bin/env bash
# Build an isolated AddressSanitizer CPython for diagnostics.
#
# This script never installs into the host Python, never sets LD_PRELOAD, and
# never removes an output tree.  The resulting interpreter is diagnostic-only;
# it is not a release artifact and its build is not lifecycle evidence.

set -euo pipefail
unset LD_PRELOAD PYTHONHOME PYTHONPATH ASAN_OPTIONS LSAN_OPTIONS UBSAN_OPTIONS ASAN_SYMBOLIZER_PATH
unset LD_LIBRARY_PATH DESTDIR MAKEFLAGS MFLAGS MAKEOVERRIDES MAKEFILES GNUMAKEFLAGS

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
readonly SCRIPT_DIR
SCRIPT_PATH="$SCRIPT_DIR/$(basename -- "${BASH_SOURCE[0]}")"
readonly SCRIPT_PATH

if [[ "${1:-}" == --__run-process-group ]]; then
    shift
    trap 'trap - TERM INT HUP; kill -KILL -- -$$ 2>/dev/null || true' TERM INT HUP
    set +e
    "$@"
    process_status=$?
    set -e
    exit "$process_status"
fi

readonly PYTHON_VERSION="3.10.12"
readonly SOURCE_ARCHIVE="Python-${PYTHON_VERSION}.tar.xz"
readonly SOURCE_URL_DEFAULT="https://www.python.org/ftp/python/${PYTHON_VERSION}/${SOURCE_ARCHIVE}"
readonly SOURCE_SHA256_DEFAULT="afb74bf19130e7a47d10312c8f5e784f24e0527981eab68e20546cfb865830b8"
readonly LLVM_MAJOR_DEFAULT="22"
readonly JOBS_DEFAULT="2"
readonly TIMEOUT_DEFAULT="1800"
readonly KILL_AFTER_DEFAULT="5"

output_root=
archive_path=
source_url="$SOURCE_URL_DEFAULT"
source_sha256="$SOURCE_SHA256_DEFAULT"
cc_command="${CC:-clang}"
cxx_command="${CXX:-clang++}"
jobs="$JOBS_DEFAULT"
step_timeout="$TIMEOUT_DEFAULT"
kill_after_seconds="$KILL_AFTER_DEFAULT"
skip_controls=0
disable_float_freelist=0
control_source="$SCRIPT_DIR/python_safety_probe.c"
expected_llvm_major="${ATUNE_EXPECTED_LLVM_MAJOR:-$LLVM_MAJOR_DEFAULT}"
rustc_command="${RUSTC:-}"
compiler_library_path=

usage() {
    cat <<'EOF'
Usage: build_python_safety_runtime.sh [options]

Build pinned CPython 3.10.12 with AddressSanitizer, shared libpython, a shared
Clang ASan runtime, and pymalloc disabled, into an isolated output tree.  An
absent --output creates a private mktemp tree.  An existing non-empty output
is rejected.

Options:
  --output DIR             isolated evidence/build root (default: mktemp)
  --archive FILE           local Python-3.10.12.tar.xz (otherwise download)
  --source-url URL         source URL when downloading (requires matching hash)
  --source-sha256 HASH     expected source archive SHA-256
  --cc PATH                Clang executable (default: $CC or clang)
  --cxx PATH               Clang++ executable (default: $CXX or clang++)
  --jobs N                 build jobs, only 1 or 2 (default: 2)
  --timeout-seconds N      timeout per configure/make/install/control step
  --kill-after-seconds N   grace before killing timed-out process groups (default: 5)
  --compiler-library-path DIR
                           private absolute Clang library directory
  --skip-controls          skip checked-in ASan leak/address controls (seams only)
  --disable-float-freelist define PyFloat_MAXFREELIST=0 in the diagnostic build
  --help                   show this help

The default compiler major is LLVM 22, matching nightly-2026-07-26.  Override
only for a separately reviewed toolchain with ATUNE_EXPECTED_LLVM_MAJOR.
Controls require .github/release/python_safety_probe.c beside this helper;
there is no fallback fixture.
EOF
}

die() {
    printf 'error: %s\n' "$*" >&2
    exit 2
}

need_command() {
    command -v "$1" >/dev/null 2>&1 || die "required command is unavailable: $1"
}

resolve_executable() {
    local candidate=$1
    local resolved
    if [[ "$candidate" == */* ]]; then
        [[ -x "$candidate" ]] || die "executable is unavailable: $candidate"
        resolved="$(cd -- "$(dirname -- "$candidate")" && pwd -P)/$(basename -- "$candidate")"
    else
        resolved=$(command -v -- "$candidate") || die "executable is unavailable: $candidate"
    fi
    [[ -x "$resolved" ]] || die "executable is not executable: $resolved"
    printf '%s\n' "$resolved"
}

parse_positive_integer() {
    [[ "$2" =~ ^[0-9]+$ ]] || die "$1 must be an integer: $2"
    ((10#$2 > 0)) || die "$1 must be positive: $2"
}

while (($#)); do
    case "$1" in
        --output)
            (($# >= 2)) || die "--output requires a value"
            output_root=$2
            shift 2
            ;;
        --archive)
            (($# >= 2)) || die "--archive requires a value"
            archive_path=$2
            shift 2
            ;;
        --source-url)
            (($# >= 2)) || die "--source-url requires a value"
            source_url=$2
            shift 2
            ;;
        --source-sha256)
            (($# >= 2)) || die "--source-sha256 requires a value"
            source_sha256=$2
            shift 2
            ;;
        --cc)
            (($# >= 2)) || die "--cc requires a value"
            cc_command=$2
            shift 2
            ;;
        --cxx)
            (($# >= 2)) || die "--cxx requires a value"
            cxx_command=$2
            shift 2
            ;;
        --jobs)
            (($# >= 2)) || die "--jobs requires a value"
            jobs=$2
            shift 2
            ;;
        --timeout-seconds)
            (($# >= 2)) || die "--timeout-seconds requires a value"
            step_timeout=$2
            shift 2
            ;;
        --kill-after-seconds)
            (($# >= 2)) || die "--kill-after-seconds requires a value"
            kill_after_seconds=$2
            shift 2
            ;;
        --compiler-library-path)
            (($# >= 2)) || die "--compiler-library-path requires a value"
            compiler_library_path=$2
            shift 2
            ;;
        --skip-controls)
            skip_controls=1
            shift
            ;;
        --disable-float-freelist)
            disable_float_freelist=1
            shift
            ;;
        --help|-h)
            usage
            exit 0
            ;;
        *)
            die "unknown option: $1"
            ;;
    esac
done

[[ "$source_sha256" =~ ^[[:xdigit:]]{64}$ ]] || die "source SHA-256 must be 64 hexadecimal characters"
parse_positive_integer jobs "$jobs"
parse_positive_integer timeout-seconds "$step_timeout"
parse_positive_integer kill-after-seconds "$kill_after_seconds"
[[ "$jobs" == 1 || "$jobs" == 2 ]] || die "--jobs must be 1 or 2"
((step_timeout <= 3600)) || die "--timeout-seconds must be at most 3600"
((kill_after_seconds <= 60)) || die "--kill-after-seconds must be at most 60"

float_freelist_state=default
float_freelist_define=none
if ((disable_float_freelist == 1)); then
    float_freelist_state=disabled
    float_freelist_define='-DPyFloat_MAXFREELIST=0'
fi

if [[ -n "$compiler_library_path" ]]; then
    [[ "$compiler_library_path" == /* ]] || die "--compiler-library-path must be absolute"
    [[ "$compiler_library_path" != *:* ]] || die "--compiler-library-path accepts one directory"
    [[ -d "$compiler_library_path" ]] || die "compiler library directory is unavailable: $compiler_library_path"
    compiler_library_path=$(cd -- "$compiler_library_path" && pwd -P)
fi

reject_symlink_components() {
    local requested=$1
    local absolute current component
    local -a components

    if [[ "$requested" == /* ]]; then
        absolute=$requested
    else
        absolute="$(pwd -P)/$requested"
    fi
    current=/
    IFS=/ read -r -a components <<<"${absolute#/}"
    for component in "${components[@]}"; do
        case "$component" in
            ""|.)
                continue
                ;;
            ..)
                if [[ "$current" != / ]]; then
                    current=${current%/*}
                    [[ -n "$current" ]] || current=/
                fi
                ;;
            *)
                if [[ "$current" == / ]]; then
                    current="/$component"
                else
                    current="$current/$component"
                fi
                [[ -L "$current" ]] || continue
                die "refusing symlink output component: $current"
                ;;
        esac
    done
}

need_command awk
need_command find
need_command grep
need_command make
need_command readlink
need_command sha256sum
need_command setsid
need_command tar
need_command timeout

if [[ -z "$output_root" ]]; then
    output_root=$(mktemp -d "${TMPDIR:-/tmp}/atune-python-asan.XXXXXXXX")
else
    output_candidate=$output_root
    while [[ "$output_candidate" != "/" && "$output_candidate" == */ ]]; do
        output_candidate=${output_candidate%/}
    done
    [[ -n "$output_candidate" ]] || die "output path is empty"
    [[ "$output_candidate" != "/" ]] || die "refusing filesystem root as output"
    reject_symlink_components "$output_candidate"
    if [[ -L "$output_candidate" ]]; then
        die "refusing symlink output: $output_root"
    fi
    if [[ -e "$output_candidate" && ! -d "$output_candidate" ]]; then
        die "output is not a directory: $output_root"
    fi
    mkdir -p -- "$output_candidate"
    if [[ -n "$(find "$output_candidate" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
        die "refusing non-empty output: $output_root"
    fi
    output_root=$output_candidate
fi
output_root=$(cd -- "$output_root" && pwd -P)
[[ "$output_root" != / ]] || die "refusing filesystem root as output"

source_root="$output_root/source"
build_root="$output_root/build"
prefix="$output_root/prefix"
logs_root="$output_root/logs"
controls_root="$output_root/controls"
metadata_path="$output_root/metadata.txt"
mkdir -p -- "$source_root" "$build_root" "$logs_root" "$controls_root"

stage=initial
write_metadata() {
    local status=$1
    {
        printf 'schema=1\n'
        printf 'status=%s\n' "$status"
        printf 'stage=%s\n' "$stage"
        printf 'python_version=%s\n' "$PYTHON_VERSION"
        printf 'source_url=%s\n' "$source_url"
        printf 'source_sha256_expected=%s\n' "$source_sha256"
        printf 'source_sha256_actual=%s\n' "${actual_source_sha256:-unresolved}"
        printf 'source_archive=%s\n' "$archive_path"
        printf 'output_root=%s\n' "$output_root"
        printf 'build_root=%s\n' "$build_root"
        printf 'prefix=%s\n' "$prefix"
        printf 'compiler=%s\n' "${cc_path:-unresolved}"
        printf 'compiler_sha256=%s\n' "${cc_sha256:-unresolved}"
        printf 'compiler_version_file=%s\n' "$logs_root/compiler.version"
        printf 'compiler_machine=%s\n' "${cc_machine:-unresolved}"
        printf 'compiler_resource_dir=%s\n' "${resource_dir:-unresolved}"
        printf 'asan_runtime=%s\n' "${asan_runtime:-unresolved}"
        printf 'asan_runtime_sha256=%s\n' "${asan_runtime_sha256:-unresolved}"
        printf 'asan_runtime_soname=%s\n' "${asan_runtime_soname:-unresolved}"
        printf 'asan_runtime_dir=%s\n' "${asan_runtime_dir:-unresolved}"
        printf 'asan_runtime_linkage=shared\n'
        printf 'cxx=%s\n' "${cxx_path:-unresolved}"
        printf 'cxx_sha256=%s\n' "${cxx_sha256:-unresolved}"
        printf 'rustc=%s\n' "${rustc_command:-unselected}"
        printf 'jobs=%s\n' "$jobs"
        printf 'timeout_seconds=%s\n' "$step_timeout"
        printf 'kill_after_seconds=%s\n' "$kill_after_seconds"
        printf 'compiler_library_path=%s\n' "${compiler_library_path:-unset}"
        printf 'ambient_library_path=cleared\n'
        printf 'configure_flags=--prefix=%s --enable-shared --without-pymalloc --with-ensurepip=no\n' "$prefix"
        printf 'cflags=%s\n' "${asan_cflags:-unresolved}"
        printf 'cxxflags=%s\n' "${asan_cxxflags:-unresolved}"
        printf 'ldflags=%s\n' "${asan_ldflags:-unresolved}"
        printf 'pymalloc=disabled\n'
        printf 'float_freelist=%s\n' "$float_freelist_state"
        printf 'float_freelist_define=%s\n' "$float_freelist_define"
        printf 'shared=enabled\n'
        printf 'controls=%s\n' "$([[ "$skip_controls" == 1 ]] && printf skipped || printf required)"
        printf 'control_source=%s\n' "$control_source"
        printf 'python_executable=%s\n' "${python_executable:-unresolved}"
        printf 'python_version_file=%s\n' "$logs_root/python.version"
        printf 'result=%s\n' "${result:-not-run}"
    } >"$metadata_path"
}

result=not-run
cc_path=
cxx_path=
cc_sha256=
cxx_sha256=
cc_machine=
resource_dir=
asan_runtime=
asan_runtime_sha256=
asan_runtime_soname=
asan_runtime_dir=
asan_cflags=
asan_cxxflags=
asan_ldflags=
python_executable=
compiler_env_args=(-u LD_LIBRARY_PATH)
if [[ -n "$compiler_library_path" ]]; then
    compiler_env_args+=("LD_LIBRARY_PATH=$compiler_library_path")
fi

run_bounded() {
    # The nested shell creates a non-leader before setsid so the command owns
    # its process group; its TERM trap escalates the entire group immediately.
    # shellcheck disable=SC2016
    timeout --kill-after "$kill_after_seconds" "$step_timeout" \
        "$BASH" -c '
            set +e
            setsid "$1" --__run-process-group "${@:2}" &
            child=$!
            trap '\''kill -KILL -- -$child 2>/dev/null || true'\'' TERM INT HUP
            wait "$child"
            status=$?
            trap - TERM INT HUP
            exit "$status"
    ' -- "$SCRIPT_PATH" "$@"
}

write_metadata started
on_exit() {
    local exit_code=$?
    if ((exit_code != 0)); then
        result="failed:${stage}"
        write_metadata failed
    fi
    exit "$exit_code"
}
trap on_exit EXIT

stage=compiler-resolution
cc_path=$(resolve_executable "$cc_command")
cxx_path=$(resolve_executable "$cxx_command")
cc_sha256=$(sha256sum "$cc_path" | awk '{print $1}')
cxx_sha256=$(sha256sum "$cxx_path" | awk '{print $1}')
if ! run_bounded env "${compiler_env_args[@]}" "$cc_path" --version >"$logs_root/compiler.version" 2>&1; then
    cat "$logs_root/compiler.version" >&2
    die "cannot query compiler version"
fi
if ! run_bounded env "${compiler_env_args[@]}" "$cxx_path" --version >"$logs_root/cxx.version" 2>&1; then
    cat "$logs_root/cxx.version" >&2
    die "cannot query C++ compiler version"
fi
if ! grep -Eiq "clang[[:space:]]+version[[:space:]]+${expected_llvm_major}([.]|[[:space:]]|$)" "$logs_root/compiler.version"; then
    die "compiler is not LLVM/Clang ${expected_llvm_major}: $cc_path"
fi
if ! grep -Eiq "clang[[:space:]]+version[[:space:]]+${expected_llvm_major}([.]|[[:space:]]|$)" "$logs_root/cxx.version"; then
    die "C++ compiler is not LLVM/Clang ${expected_llvm_major}: $cxx_path"
fi
if ! run_bounded env "${compiler_env_args[@]}" "$cc_path" -dumpmachine >"$logs_root/compiler.machine" 2>&1; then
    cat "$logs_root/compiler.machine" >&2
    die "cannot query compiler target"
fi
cc_machine=$(<"$logs_root/compiler.machine")
[[ -n "$cc_machine" ]] || die "compiler target query was empty"
if ! run_bounded env "${compiler_env_args[@]}" "$cc_path" -print-resource-dir \
    >"$logs_root/compiler.resource-dir" 2>&1; then
    cat "$logs_root/compiler.resource-dir" >&2
    die "cannot query Clang resource directory"
fi
resource_dir=$(<"$logs_root/compiler.resource-dir")
[[ -n "$resource_dir" ]] || die "Clang resource directory query was empty"
for runtime_basename in libclang_rt.asan.so libclang_rt.asan-x86_64.so; do
    runtime_query_log="$logs_root/compiler-${runtime_basename}.path"
    if ! run_bounded env "${compiler_env_args[@]}" "$cc_path" \
        -print-file-name="$runtime_basename" >"$runtime_query_log" 2>&1; then
        cat "$runtime_query_log" >&2
        die "cannot query Clang ASan runtime"
    fi
    runtime_name=$(<"$runtime_query_log")
    [[ -n "$runtime_name" ]] || die "Clang ASan runtime query was empty"
    if [[ "$runtime_name" == /* ]]; then
        asan_runtime=$runtime_name
    else
        for candidate in "$resource_dir/$runtime_name" "$resource_dir/lib/linux/$runtime_name" \
            "$resource_dir/lib/x86_64-unknown-linux-gnu/$runtime_name"; do
            if [[ -f "$candidate" ]]; then
                asan_runtime=$candidate
                break
            fi
        done
    fi
    [[ -n "$asan_runtime" && -f "$asan_runtime" ]] && break
done
[[ -n "$asan_runtime" && -f "$asan_runtime" ]] || die "Clang ASan runtime is unavailable"
asan_runtime=$(readlink -f -- "$asan_runtime")
asan_runtime_sha256=$(sha256sum "$asan_runtime" | awk '{print $1}')
asan_runtime_soname=$(basename -- "$asan_runtime")
asan_runtime_dir=$(dirname -- "$asan_runtime")

if [[ -n "$rustc_command" ]]; then
    if [[ "$rustc_command" == */* ]]; then
        rustc_command=$(resolve_executable "$rustc_command")
    fi
    if ! run_bounded env -u LD_LIBRARY_PATH "$rustc_command" --version --verbose >"$logs_root/rustc.version" 2>&1; then
        cat "$logs_root/rustc.version" >&2
        die "cannot query Rust compiler"
    fi
fi

asan_cflags='-O1 -g -fno-omit-frame-pointer -fsanitize=address'
asan_cxxflags="$asan_cflags"
if ((disable_float_freelist == 1)); then
    asan_cflags+=" $float_freelist_define"
    asan_cxxflags+=" $float_freelist_define"
fi
printf -v prefix_rpath_arg '%q' "$prefix/lib"
printf -v asan_rpath_arg '%q' "$asan_runtime_dir"
asan_ldflags="-fsanitize=address -shared-libasan -Wl,-rpath,${prefix_rpath_arg} -Wl,-rpath,${asan_rpath_arg}"

stage=source
if [[ -z "$archive_path" ]]; then
    need_command curl
    archive_path="$source_root/$SOURCE_ARCHIVE"
    printf 'downloading %s\n' "$source_url" >&2
    if ! run_bounded curl --fail --location --proto '=https' \
        --proto-redir '=https' --retry 3 --connect-timeout 15 --max-time "$step_timeout" \
        --output "$archive_path" "$source_url" >"$logs_root/download.log" 2>&1; then
        cat "$logs_root/download.log" >&2
        die "source download failed"
    fi
else
    [[ -f "$archive_path" ]] || die "source archive is unavailable: $archive_path"
    archive_path=$(readlink -f -- "$archive_path")
fi
archive_path=$(readlink -f -- "$archive_path")
actual_source_sha256=$(sha256sum "$archive_path" | awk '{print $1}')
printf '%s  %s\n' "$actual_source_sha256" "$archive_path" >"$logs_root/source.sha256"
[[ "$actual_source_sha256" == "$source_sha256" ]] || die "source SHA-256 mismatch: expected $source_sha256, got $actual_source_sha256"

if ! run_bounded tar --list --xz --file "$archive_path" >"$logs_root/source.list" 2>"$logs_root/source-list.log"; then
    cat "$logs_root/source-list.log" >&2
    die "source archive listing failed"
fi
if ! awk -v root="Python-${PYTHON_VERSION}" '
    {
        path = $0
        sub(/\r$/, "", path)
        if (path == root || index(path, root "/") == 1) {
            found = 1
        } else {
            bad = 1
        }
        if (path ~ /^\// || path ~ /(^|\/)\.\.(\/|$)/) {
            bad = 1
        }
    }
    END { exit (bad || !found) }
' "$logs_root/source.list"; then
    die "source archive has an unexpected or unsafe layout"
fi
if ! run_bounded tar --list --verbose --xz --file "$archive_path" \
    >"$logs_root/source.types.list" 2>"$logs_root/source-types.log"; then
    cat "$logs_root/source-types.log" >&2
    die "source archive type listing failed"
fi
if ! awk '
    {
        type = substr($0, 1, 1)
        count++
        if (type != "d" && type != "-") {
            bad = 1
        }
    }
    END { exit (bad || count == 0) }
' "$logs_root/source.types.list"; then
    die "source archive contains an unsupported member type"
fi
if ! run_bounded tar --extract --xz --no-same-owner --directory "$source_root" --file "$archive_path" \
    >"$logs_root/source-extract.log" 2>&1; then
    cat "$logs_root/source-extract.log" >&2
    die "source archive extraction failed"
fi
source_dir="$source_root/Python-${PYTHON_VERSION}"
source_root_real=$(readlink -f -- "$source_root") || die "cannot resolve source root"
source_dir_real=$(readlink -f -- "$source_dir") || die "cannot resolve extracted source directory"
[[ "$source_dir_real" == "$source_root_real/Python-${PYTHON_VERSION}" ]] \
    || die "extracted source directory escaped source root"
[[ -x "$source_dir/configure" ]] || die "source archive lacks configure: $source_dir"

stage=configure
pushd "$build_root" >/dev/null
if ! run_bounded env -u LD_PRELOAD -u PYTHONHOME -u PYTHONPATH -u DESTDIR \
    -u MAKEFLAGS -u MFLAGS -u MAKEOVERRIDES -u MAKEFILES -u GNUMAKEFLAGS \
    "${compiler_env_args[@]}" \
    CONFIG_SITE=/dev/null CC="$cc_path" CXX="$cxx_path" CFLAGS="$asan_cflags" \
    CXXFLAGS="$asan_cxxflags" LDFLAGS="$asan_ldflags" \
    "$source_dir/configure" --prefix="$prefix" --enable-shared --without-pymalloc \
    --with-ensurepip=no >"$logs_root/configure.log" 2>&1; then
    cat "$logs_root/configure.log" >&2
    popd >/dev/null
    die "CPython configure failed"
fi

stage=build
if ! run_bounded env -u LD_PRELOAD -u PYTHONHOME -u PYTHONPATH -u DESTDIR \
    -u MAKEFLAGS -u MFLAGS -u MAKEOVERRIDES -u MAKEFILES -u GNUMAKEFLAGS \
    "${compiler_env_args[@]}" \
    ASAN_OPTIONS=detect_leaks=0 CC="$cc_path" CXX="$cxx_path" \
    CFLAGS="$asan_cflags" CXXFLAGS="$asan_cxxflags" LDFLAGS="$asan_ldflags" \
    make -j"$jobs" >"$logs_root/make.log" 2>&1; then
    cat "$logs_root/make.log" >&2
    popd >/dev/null
    die "CPython build failed"
fi

stage=install
if ! run_bounded env -u LD_PRELOAD -u PYTHONHOME -u PYTHONPATH -u DESTDIR \
    -u MAKEFLAGS -u MFLAGS -u MAKEOVERRIDES -u MAKEFILES -u GNUMAKEFLAGS \
    "${compiler_env_args[@]}" \
    ASAN_OPTIONS=detect_leaks=0 CC="$cc_path" CXX="$cxx_path" \
    CFLAGS="$asan_cflags" CXXFLAGS="$asan_cxxflags" LDFLAGS="$asan_ldflags" \
    make install >"$logs_root/install.log" 2>&1; then
    cat "$logs_root/install.log" >&2
    popd >/dev/null
    die "CPython install failed"
fi
popd >/dev/null

stage=runtime-validation
python_executable="$prefix/bin/python3.10"
[[ -x "$python_executable" ]] || die "installed Python executable is missing: $python_executable"
[[ -f "$prefix/lib/libpython3.10.so.1.0" ]] || die "installed shared libpython is missing"
if ! command -v readelf >/dev/null 2>&1; then
    die "required command is unavailable: readelf"
fi
libpython_path="$prefix/lib/libpython3.10.so.1.0"
if ! run_bounded readelf -Ws "$python_executable" >"$logs_root/python.symbols.log" 2>"$logs_root/readelf.log"; then
    cat "$logs_root/readelf.log" >&2
    die "cannot inspect installed Python symbols"
fi
if ! run_bounded readelf -Ws "$libpython_path" >>"$logs_root/python.symbols.log" 2>>"$logs_root/readelf.log"; then
    cat "$logs_root/readelf.log" >&2
    die "cannot inspect installed libpython symbols"
fi
if ! grep -q '__asan_init' "$logs_root/python.symbols.log"; then
    cat "$logs_root/readelf.log" >&2
    die "installed Python lacks AddressSanitizer instrumentation"
fi
if ! run_bounded readelf -d "$python_executable" >"$logs_root/python.dynamic.log" 2>"$logs_root/python.dynamic.err"; then
    cat "$logs_root/python.dynamic.err" >&2
    die "cannot inspect installed Python dynamic dependencies"
fi
if ! run_bounded readelf -d "$libpython_path" >"$logs_root/libpython.dynamic.log" 2>"$logs_root/libpython.dynamic.err"; then
    cat "$logs_root/libpython.dynamic.err" >&2
    die "cannot inspect installed libpython dynamic dependencies"
fi
if ! grep -Fq "Shared library: [$asan_runtime_soname]" "$logs_root/python.dynamic.log" \
    && ! grep -Fq "Shared library: [$asan_runtime_soname]" "$logs_root/libpython.dynamic.log"; then
    die "installed Python lacks the selected shared ASan runtime dependency"
fi
if ! grep -Fq "$asan_runtime_dir" "$logs_root/python.dynamic.log" \
    && ! grep -Fq "$asan_runtime_dir" "$logs_root/libpython.dynamic.log"; then
    die "installed Python lacks an ASan runtime RPATH"
fi
if ! run_bounded env -u LD_PRELOAD -u LD_LIBRARY_PATH ldd "$python_executable" \
    >"$logs_root/python.ldd.log" 2>"$logs_root/python.ldd.err"; then
    cat "$logs_root/python.ldd.err" >&2
    die "cannot resolve installed Python shared libraries"
fi
if ! grep -Fq "$asan_runtime_soname => $asan_runtime" "$logs_root/python.ldd.log"; then
    cat "$logs_root/python.ldd.log" >&2
    die "installed Python did not resolve the selected shared ASan runtime"
fi
if ! run_bounded env -u LD_PRELOAD -u LD_LIBRARY_PATH -u PYTHONHOME -u PYTHONPATH \
    ASAN_OPTIONS=detect_leaks=0 "$python_executable" \
    -c 'import sys, sysconfig; print(sys.version); print(sys.executable); assert not sysconfig.get_config_var("WITH_PYMALLOC")' \
    >"$logs_root/python.version" 2>&1; then
    cat "$logs_root/python.version" >&2
    die "installed Python smoke check failed"
fi

if ((skip_controls == 0)); then
    stage=controls
    [[ -f "$control_source" ]] || die "shared ASan control source is unavailable: $control_source"
    control_binary="$controls_root/control"
    if ! run_bounded env -u LD_PRELOAD -u DESTDIR -u MAKEFLAGS -u MFLAGS -u MAKEOVERRIDES \
        -u MAKEFILES -u GNUMAKEFLAGS \
        "${compiler_env_args[@]}" \
        "$cc_path" -O1 -g -fno-omit-frame-pointer -fsanitize=address -shared-libasan -pthread \
        "-Wl,-rpath,$asan_runtime_dir" \
        -DATUNE_SAFETY_STANDALONE "$control_source" -o "$control_binary" \
        >"$logs_root/control-compile.log" 2>&1; then
        cat "$logs_root/control-compile.log" >&2
        die "ASan control compile failed"
    fi
    if ! run_bounded readelf -d "$control_binary" >"$logs_root/control.dynamic.log" \
        2>"$logs_root/control.dynamic.err"; then
        cat "$logs_root/control.dynamic.err" >&2
        die "cannot inspect ASan control dynamic dependencies"
    fi
    if ! grep -Fq "Shared library: [$asan_runtime_soname]" "$logs_root/control.dynamic.log" \
        || ! grep -Fq "$asan_runtime_dir" "$logs_root/control.dynamic.log"; then
        cat "$logs_root/control.dynamic.log" >&2
        die "ASan control does not use the selected shared runtime"
    fi
    run_control() {
        local name=$1
        local log="$logs_root/control-${name}.log"
        local status
        set +e
        run_bounded env -u LD_PRELOAD -u LD_LIBRARY_PATH -u ASAN_OPTIONS -u LSAN_OPTIONS \
            -u UBSAN_OPTIONS -u ASAN_SYMBOLIZER_PATH ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 \
            "$control_binary" "$name" >"$log" 2>&1
        status=$?
        set -e
        printf '%s\n' "$status" >"$logs_root/control-${name}.exit"
        if [[ "$name" == clean ]]; then
            ((status == 0)) || { cat "$log" >&2; die "clean ASan control failed"; }
            grep -Fxq 'clean control completed' "$log" \
                || { cat "$log" >&2; die "clean ASan control lacked its completion marker"; }
            if grep -Eq 'AddressSanitizer|LeakSanitizer|ERROR:' "$log"; then
                cat "$log" >&2
                die "clean ASan control emitted a sanitizer diagnostic"
            fi
        else
            ((status != 0)) || { cat "$log" >&2; die "$name ASan control did not fail"; }
            grep -Eq 'AddressSanitizer|LeakSanitizer' "$log" || { cat "$log" >&2; die "$name control lacked sanitizer report"; }
            if [[ "$name" == leak ]]; then
                grep -Eq '^SUMMARY: (AddressSanitizer|LeakSanitizer): 12345 byte\(s\) leaked in 1 allocation\(s\)\.$' "$log" \
                    || { cat "$log" >&2; die "leak control lacked its independent allocation count"; }
            else
                grep -Eq '^==[0-9]+==ERROR: AddressSanitizer: heap-use-after-free' "$log" \
                    || { cat "$log" >&2; die "invalid-access control lacked anchored UAF report"; }
            fi
        fi
    }
    run_control clean
    run_control leak
    run_control invalid-access
fi

stage=complete
result=success
write_metadata success
trap - EXIT
printf 'output_root=%s\npython=%s\nmetadata=%s\n' "$output_root" "$python_executable" "$metadata_path"
