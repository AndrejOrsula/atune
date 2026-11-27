"""Executable seam tests for the bounded CPython sanitizer-runtime builder."""

from __future__ import annotations

import hashlib
import os
import stat
import subprocess
import tarfile
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
BUILDER = ROOT / ".github/release/build_python_safety_runtime.sh"


def _executable(path: Path, body: str) -> Path:
    path.write_text(body, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def _archive(tmp_path: Path, *, include_symlink: bool = False) -> tuple[Path, str]:
    source = tmp_path / "source" / "Python-3.10.22"
    source.mkdir(parents=True)
    _executable(
        source / "configure",
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        ': "${FAKE_CONFIGURE_MARKER:?}"\n'
        ': > "$FAKE_CONFIGURE_MARKER"\n'
        'printf \'%s\\n\' "$@" > "$FAKE_CONFIGURE_ARGS"\n'
        'printf \'%s\\n\' "$CFLAGS" > "$FAKE_CONFIGURE_CFLAGS"\n'
        'printf \'%s\\n\' "$CXXFLAGS" > "$FAKE_CONFIGURE_CXXFLAGS"\n'
        'printf \'%s\\n\' "$LDFLAGS" > "$FAKE_CONFIGURE_LDFLAGS"\n'
        'printf \'%s\\n\' "${LD_LIBRARY_PATH-UNSET}" > "$FAKE_CONFIGURE_LIBRARY_PATH"\n',
    )
    archive = tmp_path / "Python-3.10.22.tar.xz"
    with tarfile.open(archive, mode="w:xz") as bundle:
        bundle.add(source, arcname="Python-3.10.22")
        if include_symlink:
            link = tarfile.TarInfo("Python-3.10.22/untrusted-link")
            link.type = tarfile.SYMTYPE
            link.linkname = "/tmp"
            bundle.addfile(link)
    return archive, hashlib.sha256(archive.read_bytes()).hexdigest()


# Clang 23 prints this when GCC 11 and GCC 12 are both installed but only GCC
# 11 has libstdc++ headers; keep stderr separate from compiler query values.
GCC_INSTALL_WARNING = (
    "clang: warning: future releases of the clang compiler will prefer GCC "
    "installations containing libstdc++ include directories; "
    "'/usr/lib/gcc/x86_64-linux-gnu/11' would be chosen over "
    "'/usr/lib/gcc/x86_64-linux-gnu/12' [-Wgcc-install-dir-libstdcxx]"
)


def _toolchain(
    tmp_path: Path, *, stderr_warning: bool = False
) -> tuple[Path, Path, dict[str, str]]:
    tools = tmp_path / "fake tools"
    tools.mkdir()
    resource = tmp_path / "llvm resource"
    runtime = resource / "lib" / "x86_64-unknown-linux-gnu" / "libclang_rt.asan.so"
    runtime.parent.mkdir(parents=True)
    runtime.write_bytes(b"fake LLVM 23 ASan runtime identity\n")
    compiler = _executable(
        tools / "clang",
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        + (f"printf '%s\\n' \"{GCC_INSTALL_WARNING}\" >&2\n" if stderr_warning else "")
        + 'case "${1:-}" in\n'
        "  --version) printf 'clang version 23.1.6 (seam test)\\n' ;;\n"
        "  -dumpmachine) printf 'x86_64-unknown-linux-gnu\\n' ;;\n"
        "  -print-resource-dir) printf '%s\\n' \"$FAKE_RESOURCE_DIR\" ;;\n"
        "  -print-file-name=*) printf '%s\\n' \"$FAKE_ASAN_RUNTIME\" ;;\n"
        "  *) exit 0 ;;\n"
        "esac\n",
    )
    cxx = _executable(
        tools / "clang++",
        compiler.read_text(encoding="utf-8"),
    )
    return (
        compiler,
        cxx,
        {
            "FAKE_RESOURCE_DIR": str(resource),
            "FAKE_ASAN_RUNTIME": str(runtime),
            "FAKE_ASAN_RUNTIME_DIR": str(runtime.parent),
        },
    )


def _build_tools(
    tmp_path: Path,
    *,
    valid_linkage: bool = True,
    ldd_mode: str = "valid",
    spawn_child: bool = False,
) -> tuple[Path, Path, dict[str, str]]:
    configure_marker = tmp_path / "configure marker"
    configure_args = tmp_path / "configure args"
    configure_cflags = tmp_path / "configure cflags"
    configure_cxxflags = tmp_path / "configure cxxflags"
    configure_ldflags = tmp_path / "configure ldflags"
    configure_library_path = tmp_path / "configure library path"
    make_cflags = tmp_path / "make cflags"
    make_cxxflags = tmp_path / "make cxxflags"
    make_ldflags = tmp_path / "make ldflags"
    install_cflags = tmp_path / "install cflags"
    install_cxxflags = tmp_path / "install cxxflags"
    install_ldflags = tmp_path / "install ldflags"
    make_env = tmp_path / "make env"
    child_pid = tmp_path / "child pid"
    fake_python = tmp_path / "fake-python"
    tools = tmp_path / "build tools"
    tools.mkdir()
    make = _executable(
        tools / "make",
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        'printf \'%s\\n\' "${DESTDIR-UNSET}" "${MAKEFLAGS-UNSET}" "${MFLAGS-UNSET}" "${MAKEOVERRIDES-UNSET}" "${MAKEFILES-UNSET}" "${GNUMAKEFLAGS-UNSET}" > "$FAKE_MAKE_ENV"\n'
        'if [[ "${FAKE_SPAWN_CHILD:-0}" == 1 && "${1:-}" != install ]]; then\n'
        "  (trap '' TERM INT; while :; do sleep 1; done) &\n"
        "  child=$!\n"
        '  printf \'%s\\n\' "$child" > "$FAKE_CHILD_PID"\n'
        '  wait "$child"\n'
        "fi\n"
        'if [[ "${1:-}" == install ]]; then\n'
        '  printf \'%s\\n\' "$CFLAGS" > "$FAKE_INSTALL_CFLAGS"\n'
        '  printf \'%s\\n\' "$CXXFLAGS" > "$FAKE_INSTALL_CXXFLAGS"\n'
        '  printf \'%s\\n\' "$LDFLAGS" > "$FAKE_INSTALL_LDFLAGS"\n'
        "  prefix=$(sed -n 's/^--prefix=//p' \"$FAKE_CONFIGURE_ARGS\")\n"
        '  mkdir -p "$prefix/bin" "$prefix/lib"\n'
        '  cp "$FAKE_PYTHON" "$prefix/bin/python3.10"\n'
        "  printf '%s\\n' fake-shared-libpython > \"$prefix/lib/libpython3.10.so.1.0\"\n"
        "else\n"
        '  printf \'%s\\n\' "$CFLAGS" > "$FAKE_MAKE_CFLAGS"\n'
        '  printf \'%s\\n\' "$CXXFLAGS" > "$FAKE_MAKE_CXXFLAGS"\n'
        '  printf \'%s\\n\' "$LDFLAGS" > "$FAKE_MAKE_LDFLAGS"\n'
        "  printf '%s\\n' '#!/usr/bin/env bash' 'exit 0' > \"$FAKE_PYTHON\"\n"
        '  chmod +x "$FAKE_PYTHON"\n'
        "fi\n",
    )
    _executable(
        tools / "readelf",
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        'if [[ "${FAKE_VALID_LINKAGE:-1}" == 1 ]]; then\n'
        "  printf '%s\\n' 'Shared library: [libclang_rt.asan.so]'\n"
        "  printf 'Library runpath: [%s]\\n' \"$FAKE_ASAN_RUNTIME_DIR\"\n"
        "fi\n"
        "printf '%s\\n' 'fake symbol __asan_init'\n",
    )
    _executable(
        tools / "ldd",
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        'case "${FAKE_LDD_MODE:-valid}" in\n'
        "  valid) printf 'libclang_rt.asan.so => %s (0x0000000000000000)\\n' \"$FAKE_ASAN_RUNTIME\" ;;\n"
        "  wrong) printf 'libclang_rt.asan.so => /wrong/runtime/libclang_rt.asan.so (0x0000000000000000)\\n' ;;\n"
        "  missing) : ;;\n"
        "  *) exit 2 ;;\n"
        "esac\n",
    )
    env = {
        "FAKE_CONFIGURE_MARKER": str(configure_marker),
        "FAKE_CONFIGURE_ARGS": str(configure_args),
        "FAKE_CONFIGURE_CFLAGS": str(configure_cflags),
        "FAKE_CONFIGURE_CXXFLAGS": str(configure_cxxflags),
        "FAKE_CONFIGURE_LDFLAGS": str(configure_ldflags),
        "FAKE_CONFIGURE_LIBRARY_PATH": str(configure_library_path),
        "FAKE_MAKE_CFLAGS": str(make_cflags),
        "FAKE_MAKE_CXXFLAGS": str(make_cxxflags),
        "FAKE_MAKE_LDFLAGS": str(make_ldflags),
        "FAKE_INSTALL_CFLAGS": str(install_cflags),
        "FAKE_INSTALL_CXXFLAGS": str(install_cxxflags),
        "FAKE_INSTALL_LDFLAGS": str(install_ldflags),
        "FAKE_MAKE_ENV": str(make_env),
        "FAKE_CHILD_PID": str(child_pid),
        "FAKE_PYTHON": str(fake_python),
        "FAKE_VALID_LINKAGE": "1" if valid_linkage else "0",
        "FAKE_LDD_MODE": ldd_mode,
        "FAKE_SPAWN_CHILD": "1" if spawn_child else "0",
        "PATH": os.pathsep.join((str(tools), os.environ.get("PATH", os.defpath))),
    }
    return make, configure_marker, env


def _environment(extra: dict[str, str]) -> dict[str, str]:
    environment = dict(os.environ)
    for name in (
        "LD_PRELOAD",
        "LD_LIBRARY_PATH",
        "PYTHONHOME",
        "PYTHONPATH",
        "DESTDIR",
        "MAKEFLAGS",
        "MFLAGS",
        "MAKEOVERRIDES",
        "MAKEFILES",
        "GNUMAKEFLAGS",
    ):
        environment.pop(name, None)
    environment.update(extra)
    return environment


def _run(
    tmp_path: Path,
    archive: Path,
    archive_sha256: str,
    compiler: Path,
    cxx: Path,
    tool_env: dict[str, str],
    *extra: str,
) -> subprocess.CompletedProcess[str]:
    output = tmp_path / "runtime output"
    return subprocess.run(
        [
            "/bin/bash",
            str(BUILDER),
            "--output",
            str(output),
            "--archive",
            str(archive),
            "--source-sha256",
            archive_sha256,
            "--cc",
            str(compiler),
            "--cxx",
            str(cxx),
            "--jobs",
            "2",
            "--timeout-seconds",
            "20",
            "--skip-controls",
            *extra,
        ],
        cwd=ROOT,
        env=_environment(tool_env),
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )


def test_builder_opt_in_disables_float_freelist_and_preserves_default(
    tmp_path: Path,
) -> None:
    help_result = subprocess.run(
        ["/bin/bash", str(BUILDER), "--help"],
        cwd=ROOT,
        env=_environment({}),
        capture_output=True,
        text=True,
        check=False,
        timeout=10,
    )
    assert help_result.returncode == 0, help_result.stderr
    assert "--disable-float-freelist" in help_result.stdout

    archive, archive_sha256 = _archive(tmp_path)
    compiler, cxx, compiler_env = _toolchain(tmp_path)
    _, _, build_env = _build_tools(tmp_path)
    result = _run(
        tmp_path,
        archive,
        archive_sha256,
        compiler,
        cxx,
        {**compiler_env, **build_env},
        "--disable-float-freelist",
    )

    assert result.returncode == 0, result.stdout + result.stderr
    output = tmp_path / "runtime output"
    metadata = dict(
        line.split("=", 1)
        for line in (output / "metadata.txt").read_text(encoding="utf-8").splitlines()
        if "=" in line
    )
    define = "-DPyFloat_MAXFREELIST=0"
    assert metadata["float_freelist"] == "disabled"
    assert metadata["float_freelist_define"] == define
    assert define in metadata["cflags"]
    assert define in metadata["cxxflags"]
    for name in (
        "FAKE_CONFIGURE_CFLAGS",
        "FAKE_CONFIGURE_CXXFLAGS",
        "FAKE_MAKE_CFLAGS",
        "FAKE_INSTALL_CFLAGS",
        "FAKE_MAKE_CXXFLAGS",
        "FAKE_INSTALL_CXXFLAGS",
    ):
        assert define in Path(build_env[name]).read_text(encoding="utf-8")

    default_root = tmp_path / "default"
    default_root.mkdir()
    _, _, default_build_env = _build_tools(default_root)
    default_result = _run(
        default_root,
        archive,
        archive_sha256,
        compiler,
        cxx,
        {**compiler_env, **default_build_env},
    )
    assert default_result.returncode == 0, default_result.stdout + default_result.stderr
    default_metadata = dict(
        line.split("=", 1)
        for line in (default_root / "runtime output" / "metadata.txt")
        .read_text(encoding="utf-8")
        .splitlines()
        if "=" in line
    )
    default_flags = "-O1 -g -fno-omit-frame-pointer -fsanitize=address"
    assert default_metadata["float_freelist"] == "default"
    assert default_metadata["float_freelist_define"] == "none"
    assert default_metadata["cflags"] == default_flags
    assert default_metadata["cxxflags"] == default_flags
    for name in (
        "FAKE_CONFIGURE_CFLAGS",
        "FAKE_CONFIGURE_CXXFLAGS",
        "FAKE_MAKE_CFLAGS",
        "FAKE_INSTALL_CFLAGS",
        "FAKE_MAKE_CXXFLAGS",
        "FAKE_INSTALL_CXXFLAGS",
    ):
        assert Path(default_build_env[name]).read_text(encoding="utf-8").strip() == (
            default_flags
        )


def test_builder_runs_isolated_fake_build_and_retains_identity_metadata(
    tmp_path: Path,
) -> None:
    archive, archive_sha256 = _archive(tmp_path)
    compiler, cxx, compiler_env = _toolchain(tmp_path)
    _, configure_marker, build_env = _build_tools(tmp_path)
    result = _run(
        tmp_path,
        archive,
        archive_sha256,
        compiler,
        cxx,
        {**compiler_env, **build_env},
    )

    assert result.returncode == 0, result.stdout + result.stderr
    output = tmp_path / "runtime output"
    metadata = dict(
        line.split("=", 1)
        for line in (output / "metadata.txt").read_text(encoding="utf-8").splitlines()
        if "=" in line
    )
    assert metadata["status"] == "success"
    assert metadata["python_version"] == "3.10.22"
    assert metadata["source_sha256_expected"] == archive_sha256
    assert metadata["compiler"] == str(compiler)
    assert metadata["asan_runtime"] == compiler_env["FAKE_ASAN_RUNTIME"]
    assert (
        metadata["asan_runtime_sha256"]
        == hashlib.sha256(Path(metadata["asan_runtime"]).read_bytes()).hexdigest()
    )
    assert metadata["jobs"] == "2"
    assert metadata["kill_after_seconds"] == "5"
    assert metadata["compiler_library_path"] == "unset"
    assert metadata["ambient_library_path"] == "cleared"
    assert metadata["pymalloc"] == "disabled"
    assert metadata["shared"] == "enabled"
    assert metadata["controls"] == "skipped"
    assert Path(metadata["python_executable"]).is_file()
    assert configure_marker.is_file()
    configure_args = Path(build_env["FAKE_CONFIGURE_ARGS"]).read_text(encoding="utf-8")
    assert "--enable-shared" in configure_args
    assert "--without-pymalloc" in configure_args
    assert "--with-ensurepip=no" in configure_args
    assert "-fsanitize=address" in Path(build_env["FAKE_CONFIGURE_CFLAGS"]).read_text(
        encoding="utf-8"
    )
    assert "-Wl,-rpath" in Path(build_env["FAKE_CONFIGURE_LDFLAGS"]).read_text(
        encoding="utf-8"
    )
    assert "-shared-libasan" in Path(build_env["FAKE_CONFIGURE_LDFLAGS"]).read_text(
        encoding="utf-8"
    )


def test_builder_keeps_compiler_warnings_out_of_queried_values(
    tmp_path: Path,
) -> None:
    archive, archive_sha256 = _archive(tmp_path)
    compiler, cxx, compiler_env = _toolchain(tmp_path, stderr_warning=True)
    _, configure_marker, build_env = _build_tools(tmp_path)
    result = _run(
        tmp_path,
        archive,
        archive_sha256,
        compiler,
        cxx,
        {**compiler_env, **build_env},
    )

    assert result.returncode == 0, result.stdout + result.stderr
    output = tmp_path / "runtime output"
    metadata = dict(
        line.split("=", 1)
        for line in (output / "metadata.txt").read_text(encoding="utf-8").splitlines()
        if "=" in line
    )
    assert metadata["status"] == "success"
    assert metadata["asan_runtime"] == compiler_env["FAKE_ASAN_RUNTIME"]
    logs = output / "logs"
    assert (logs / "compiler.resource-dir").read_text(encoding="utf-8") == compiler_env[
        "FAKE_RESOURCE_DIR"
    ] + "\n"
    assert "-Wgcc-install-dir-libstdcxx" in (
        logs / "compiler.resource-dir.err"
    ).read_text(encoding="utf-8")
    assert configure_marker.is_file()


def test_builder_rejects_a_multiline_compiler_query(tmp_path: Path) -> None:
    archive, archive_sha256 = _archive(tmp_path)
    compiler, cxx, compiler_env = _toolchain(tmp_path)
    compiler.write_text(
        compiler.read_text(encoding="utf-8").replace(
            "  -print-resource-dir) printf '%s\\n' \"$FAKE_RESOURCE_DIR\" ;;",
            "  -print-resource-dir) printf '%s\\n' extra \"$FAKE_RESOURCE_DIR\" ;;",
        ),
        encoding="utf-8",
    )
    _, configure_marker, build_env = _build_tools(tmp_path)
    result = _run(
        tmp_path,
        archive,
        archive_sha256,
        compiler,
        cxx,
        {**compiler_env, **build_env},
    )

    assert result.returncode != 0
    assert "Clang resource directory query was not one line" in result.stderr
    assert not configure_marker.exists()


def test_builder_rejects_missing_shared_asan_linkage(tmp_path: Path) -> None:
    archive, archive_sha256 = _archive(tmp_path)
    compiler, cxx, compiler_env = _toolchain(tmp_path)
    _, _, build_env = _build_tools(tmp_path, valid_linkage=False)
    result = _run(
        tmp_path,
        archive,
        archive_sha256,
        compiler,
        cxx,
        {**compiler_env, **build_env},
    )

    assert result.returncode != 0
    assert "selected shared ASan runtime dependency" in result.stderr
    metadata = dict(
        line.split("=", 1)
        for line in (tmp_path / "runtime output" / "metadata.txt")
        .read_text(encoding="utf-8")
        .splitlines()
        if "=" in line
    )
    assert metadata["status"] == "failed"
    assert metadata["stage"] == "runtime-validation"


def test_builder_uses_only_explicit_compiler_library_path(tmp_path: Path) -> None:
    archive, archive_sha256 = _archive(tmp_path)
    compiler, cxx, compiler_env = _toolchain(tmp_path)
    _, _, build_env = _build_tools(tmp_path)
    explicit_library_path = Path(compiler_env["FAKE_ASAN_RUNTIME_DIR"])
    result = _run(
        tmp_path,
        archive,
        archive_sha256,
        compiler,
        cxx,
        {
            **compiler_env,
            **build_env,
            "LD_LIBRARY_PATH": "/ambient/wrong/compiler/libraries",
        },
        "--compiler-library-path",
        str(explicit_library_path),
    )

    assert result.returncode == 0, result.stdout + result.stderr
    metadata = dict(
        line.split("=", 1)
        for line in (tmp_path / "runtime output" / "metadata.txt")
        .read_text(encoding="utf-8")
        .splitlines()
        if "=" in line
    )
    assert metadata["compiler_library_path"] == str(explicit_library_path)
    assert (tmp_path / "configure library path").read_text(
        encoding="utf-8"
    ).strip() == str(explicit_library_path)


@pytest.mark.parametrize("ldd_mode", ["wrong", "missing"])
def test_builder_rejects_wrong_or_missing_loaded_asan_runtime(
    tmp_path: Path, ldd_mode: str
) -> None:
    archive, archive_sha256 = _archive(tmp_path)
    compiler, cxx, compiler_env = _toolchain(tmp_path)
    _, _, build_env = _build_tools(tmp_path, ldd_mode=ldd_mode)
    result = _run(
        tmp_path,
        archive,
        archive_sha256,
        compiler,
        cxx,
        {**compiler_env, **build_env},
    )

    assert result.returncode != 0
    assert "did not resolve the selected shared ASan runtime" in result.stderr


def test_builder_rejects_output_symlink_before_following_target(tmp_path: Path) -> None:
    target = tmp_path / "target"
    target.mkdir()
    sentinel = target / "user-owned"
    sentinel.write_text("retain\n", encoding="utf-8")
    output = tmp_path / "output-link"
    output.symlink_to(target, target_is_directory=True)

    result = subprocess.run(
        ["/bin/bash", str(BUILDER), "--output", str(output)],
        cwd=ROOT,
        env=_environment({}),
        capture_output=True,
        text=True,
        check=False,
        timeout=10,
    )

    assert result.returncode != 0
    assert "symlink output" in result.stderr
    assert sentinel.read_text(encoding="utf-8") == "retain\n"
    assert not (target / "source").exists()


def test_builder_rejects_intermediate_output_symlink(tmp_path: Path) -> None:
    target = tmp_path / "real-parent"
    target.mkdir()
    parent_link = tmp_path / "parent-link"
    parent_link.symlink_to(target, target_is_directory=True)
    output = parent_link / "new-output"

    result = subprocess.run(
        ["/bin/bash", str(BUILDER), "--output", str(output)],
        cwd=ROOT,
        env=_environment({}),
        capture_output=True,
        text=True,
        check=False,
        timeout=10,
    )

    assert result.returncode != 0
    assert "symlink output component" in result.stderr
    assert not (target / "new-output").exists()


def test_builder_clears_make_install_escape_variables(tmp_path: Path) -> None:
    archive, archive_sha256 = _archive(tmp_path)
    compiler, cxx, compiler_env = _toolchain(tmp_path)
    _, _, build_env = _build_tools(tmp_path)
    escape = tmp_path / "escape"
    result = _run(
        tmp_path,
        archive,
        archive_sha256,
        compiler,
        cxx,
        {
            **compiler_env,
            **build_env,
            "DESTDIR": str(escape),
            "MAKEFLAGS": "-f attacker.mk",
            "MFLAGS": "-f attacker.mk",
            "MAKEOVERRIDES": "DESTDIR=/tmp/attacker",
            "MAKEFILES": "/tmp/attacker.mk",
            "GNUMAKEFLAGS": "-f attacker.mk",
        },
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert not escape.exists()
    assert (tmp_path / "make env").read_text(encoding="utf-8").splitlines() == [
        "UNSET",
        "UNSET",
        "UNSET",
        "UNSET",
        "UNSET",
        "UNSET",
    ]


def test_builder_kills_timed_out_make_process_group(tmp_path: Path) -> None:
    archive, archive_sha256 = _archive(tmp_path)
    compiler, cxx, compiler_env = _toolchain(tmp_path)
    _, _, build_env = _build_tools(tmp_path, spawn_child=True)
    result = _run(
        tmp_path,
        archive,
        archive_sha256,
        compiler,
        cxx,
        {**compiler_env, **build_env},
        "--timeout-seconds",
        "1",
        "--kill-after-seconds",
        "1",
    )

    assert result.returncode != 0
    child_pid = int((tmp_path / "child pid").read_text(encoding="utf-8"))
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        proc_stat = Path(f"/proc/{child_pid}/stat")
        if not proc_stat.exists():
            break
        fields = proc_stat.read_text(encoding="utf-8").split()
        if len(fields) >= 3 and fields[2] == "Z":
            break
        time.sleep(0.05)
    else:
        pytest.fail(f"timed-out child remains alive: {child_pid}")

    metadata = (tmp_path / "runtime output" / "metadata.txt").read_text(
        encoding="utf-8"
    )
    assert "status=failed" in metadata
    assert "stage=build" in metadata


def test_builder_refuses_nonempty_output_without_touching_it(tmp_path: Path) -> None:
    output = tmp_path / "existing output"
    output.mkdir()
    sentinel = output / "user-owned"
    sentinel.write_text("retain\n", encoding="utf-8")

    result = subprocess.run(
        ["/bin/bash", str(BUILDER), "--output", str(output)],
        cwd=ROOT,
        env=_environment({}),
        capture_output=True,
        text=True,
        check=False,
        timeout=10,
    )

    assert result.returncode != 0
    assert "non-empty output" in result.stderr
    assert sentinel.read_text(encoding="utf-8") == "retain\n"


def test_builder_rejects_non_llvm22_before_build(tmp_path: Path) -> None:
    archive, archive_sha256 = _archive(tmp_path)
    compiler, cxx, compiler_env = _toolchain(tmp_path)
    _, configure_marker, build_env = _build_tools(tmp_path)
    del compiler, cxx, compiler_env
    # A fake older Clang, not the host's `/usr/bin/clang`: the docs build also
    # runs on runner containers that have no system Clang, and there the
    # builder stopped earlier with "executable is unavailable".
    older = tmp_path / "older clang"
    older.mkdir()
    old_body = (
        "#!/usr/bin/env bash\n"
        'case "${1:-}" in\n'
        "  --version) printf 'clang version 18.1.3 (seam test)\\n' ;;\n"
        "  *) exit 0 ;;\n"
        "esac\n"
    )
    old_cc = _executable(older / "clang", old_body)
    old_cxx = _executable(older / "clang++", old_body)
    result = _run(
        tmp_path,
        archive,
        archive_sha256,
        old_cc,
        old_cxx,
        build_env,
    )

    assert result.returncode != 0
    assert "not LLVM/Clang 23" in result.stderr
    assert not configure_marker.exists()


def test_builder_rejects_mismatched_cxx_major_before_build(tmp_path: Path) -> None:
    archive, archive_sha256 = _archive(tmp_path)
    compiler, cxx, compiler_env = _toolchain(tmp_path)
    cxx.write_text(
        cxx.read_text(encoding="utf-8").replace(
            "clang version 23.1.6", "clang version 22.1.8"
        ),
        encoding="utf-8",
    )
    _, configure_marker, build_env = _build_tools(tmp_path)
    result = _run(
        tmp_path,
        archive,
        archive_sha256,
        compiler,
        cxx,
        {**compiler_env, **build_env},
    )

    assert result.returncode != 0
    assert "C++ compiler is not LLVM/Clang 23" in result.stderr
    output = tmp_path / "runtime output"
    cc_version = (output / "logs" / "compiler.version").read_text(encoding="utf-8")
    cxx_version = (output / "logs" / "cxx.version").read_text(encoding="utf-8")
    assert "clang version 23.1.6" in cc_version
    assert "clang version 22.1.8" in cxx_version
    assert not configure_marker.exists()
    assert not (output / "source" / "Python-3.10.22" / "configure").exists()
    metadata = dict(
        line.split("=", 1)
        for line in (output / "metadata.txt").read_text(encoding="utf-8").splitlines()
        if "=" in line
    )
    assert metadata["status"] == "failed"
    assert metadata["stage"] == "compiler-resolution"


def test_builder_rejects_archive_hash_mismatch_before_extract(tmp_path: Path) -> None:
    archive, _ = _archive(tmp_path)
    compiler, cxx, compiler_env = _toolchain(tmp_path)
    _, configure_marker, build_env = _build_tools(tmp_path)
    result = _run(
        tmp_path,
        archive,
        "0" * 64,
        compiler,
        cxx,
        {**compiler_env, **build_env},
    )

    assert result.returncode != 0
    assert "SHA-256 mismatch" in result.stderr
    assert not configure_marker.exists()
    metadata = (tmp_path / "runtime output" / "metadata.txt").read_text(
        encoding="utf-8"
    )
    assert "status=failed" in metadata
    assert "stage=source" in metadata


def test_builder_rejects_nonregular_archive_members_before_extract(
    tmp_path: Path,
) -> None:
    archive, archive_sha256 = _archive(tmp_path, include_symlink=True)
    compiler, cxx, compiler_env = _toolchain(tmp_path)
    _, configure_marker, build_env = _build_tools(tmp_path)
    result = _run(
        tmp_path,
        archive,
        archive_sha256,
        compiler,
        cxx,
        {**compiler_env, **build_env},
    )

    assert result.returncode != 0
    assert "unsupported member type" in result.stderr
    assert not configure_marker.exists()


@pytest.mark.parametrize("jobs", ["0", "3", "two"])
def test_builder_bounds_parallelism(tmp_path: Path, jobs: str) -> None:
    result = subprocess.run(
        ["/bin/bash", str(BUILDER), "--jobs", jobs],
        cwd=ROOT,
        env=_environment({}),
        capture_output=True,
        text=True,
        check=False,
        timeout=10,
    )

    assert result.returncode != 0
    assert "jobs" in result.stderr
