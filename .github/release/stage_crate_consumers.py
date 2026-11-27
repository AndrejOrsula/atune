"""Create and validate disposable consumers for staged Rust crate archives.

The generated projects live outside the source workspace.  Most are minimal
dependency-resolution probes.  The plugin consumer is stronger: it copies the
real unpublished sampler example unchanged and places the extracted
``atune_core`` package at the example manifest's existing relative path.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

PUBLISHED_CRATES = ("atune_core", "atune_derive", "atune", "atune_cli")
FEATURE_MODES = ("default", "no-default")
PLUGIN_PACKAGE = "atune_plugin_example"
PLUGIN_CONSUMER = "atune-plugin-example-packaged-core"


def one_package(packages: Path, name: str) -> Path:
    """Return the one extracted package directory for ``name``."""

    matches = sorted(path for path in packages.glob(f"{name}-*") if path.is_dir())
    if len(matches) != 1:
        raise ValueError(f"expected one extracted {name} package, got {len(matches)}")
    return matches[0].resolve()


def toml_string(value: str) -> str:
    """Encode a string using JSON's TOML-compatible quoted-string syntax."""

    return json.dumps(value, ensure_ascii=False)


def workspace_metadata(workspace: Path) -> dict[str, Any]:
    """Resolve the plugin's inherited package metadata through Cargo."""

    completed = subprocess.run(
        [
            "cargo",
            "metadata",
            "--locked",
            "--no-deps",
            "--format-version",
            "1",
        ],
        cwd=workspace,
        check=True,
        stdout=subprocess.PIPE,
        text=True,
    )
    metadata = json.loads(completed.stdout)
    matches = [
        package for package in metadata["packages"] if package["name"] == PLUGIN_PACKAGE
    ]
    if len(matches) != 1:
        raise ValueError(f"expected one {PLUGIN_PACKAGE} package, got {len(matches)}")
    return matches[0]


def lint_sections(workspace_manifest: Path) -> str:
    """Copy the two canonical workspace lint tables without re-encoding them."""

    text = workspace_manifest.read_text(encoding="utf-8")
    sections = []
    for name in ("rust", "clippy"):
        match = re.search(rf"(?ms)^\[workspace\.lints\.{name}\]\n.*?(?=^\[|\Z)", text)
        if match is None:
            raise ValueError(f"{workspace_manifest}: missing workspace.lints.{name}")
        sections.append(match.group(0).rstrip())
    return "\n\n".join(sections) + "\n"


def plugin_workspace_manifest(plugin: dict[str, Any], workspace_manifest: Path) -> str:
    """Build the minimal parent workspace needed by the unchanged plugin manifest."""

    required = (
        "version",
        "authors",
        "edition",
        "rust_version",
        "license",
        "repository",
    )
    missing = [name for name in required if plugin.get(name) in (None, [], "")]
    if missing:
        raise ValueError(f"{PLUGIN_PACKAGE} lacks inherited metadata: {missing}")
    authors = ", ".join(toml_string(author) for author in plugin["authors"])
    package = (
        "[workspace]\n"
        f'members = ["crates/{PLUGIN_PACKAGE}"]\n'
        'exclude = ["crates/atune_core"]\n'
        'resolver = "3"\n\n'
        "[workspace.package]\n"
        f'version = {toml_string(plugin["version"])}\n'
        f"authors = [{authors}]\n"
        f'edition = {toml_string(plugin["edition"])}\n'
        f'rust-version = {toml_string(plugin["rust_version"])}\n'
        f'license = {toml_string(plugin["license"])}\n'
        f'repository = {toml_string(plugin["repository"])}\n\n'
    )
    return package + lint_sections(workspace_manifest)


def create_consumers(
    consumers: Path,
    packages: Path,
    workspace: Path,
    plugin: dict[str, Any],
) -> None:
    """Create generic consumers and the real sampler-plugin consumer."""

    consumers.mkdir(parents=True, exist_ok=True)
    package_dirs = {name: one_package(packages, name) for name in PUBLISHED_CRATES}
    dependencies = {
        "atune_core": {"atune_core": package_dirs["atune_core"]},
        "atune_derive": {"atune_derive": package_dirs["atune_derive"]},
        "atune": {"atune": package_dirs["atune"]},
        "atune_cli": {"atune_cli": package_dirs["atune_cli"]},
    }
    patches = {
        "atune_core": {},
        "atune_derive": {},
        "atune": {
            "atune_core": package_dirs["atune_core"],
            "atune_derive": package_dirs["atune_derive"],
        },
        "atune_cli": {
            "atune": package_dirs["atune"],
            "atune_core": package_dirs["atune_core"],
            "atune_derive": package_dirs["atune_derive"],
        },
    }
    for name, direct in dependencies.items():
        for feature_mode in FEATURE_MODES:
            root = consumers / f"{name}-{feature_mode}"
            (root / "src").mkdir(parents=True)
            default_features = feature_mode == "default"
            dependency_lines = [
                f"{dependency} = {{ path = {toml_string(path.as_posix())}, "
                f"default-features = {str(default_features).lower()} }}"
                for dependency, path in direct.items()
            ]
            (root / "Cargo.toml").write_text(
                "[package]\n"
                f'name = "external_{name}_{feature_mode}"\n'
                'version = "0.1.0"\n'
                'edition = "2024"\n\n'
                "[dependencies]\n" + "\n".join(dependency_lines) + "\n",
                encoding="utf-8",
            )
            (root / "src/main.rs").write_text(
                f"use {name} as _;\nfn main() {{}}\n", encoding="utf-8"
            )
            if patches[name]:
                patch_lines = ["[patch.crates-io]"]
                patch_lines.extend(
                    f"{dependency} = {{ path = {toml_string(path.as_posix())} }}"
                    for dependency, path in patches[name].items()
                )
                (root / ".cargo").mkdir()
                (root / ".cargo/config.toml").write_text(
                    "\n".join(patch_lines) + "\n", encoding="utf-8"
                )

    plugin_root = consumers / PLUGIN_CONSUMER
    source_root = workspace / "crates" / PLUGIN_PACKAGE
    shutil.copytree(
        source_root,
        plugin_root / "crates" / PLUGIN_PACKAGE,
        ignore=shutil.ignore_patterns("target", ".git"),
    )
    shutil.copytree(package_dirs["atune_core"], plugin_root / "crates/atune_core")
    (plugin_root / "Cargo.toml").write_text(
        plugin_workspace_manifest(plugin, workspace / "Cargo.toml"),
        encoding="utf-8",
    )


def source_files(root: Path) -> list[Path]:
    """Return the deterministic plugin-source file set."""

    return sorted(
        path
        for path in root.rglob("*")
        if path.is_file()
        and not {"target", ".git"}.intersection(path.relative_to(root).parts)
    )


def source_tree_sha256(root: Path) -> tuple[str, int]:
    """Hash relative names and bytes for the copied plugin source tree."""

    digest = hashlib.sha256()
    files = source_files(root)
    for path in files:
        relative = path.relative_to(root).as_posix().encode("utf-8")
        contents = path.read_bytes()
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        digest.update(len(contents).to_bytes(8, "big"))
        digest.update(contents)
    return digest.hexdigest(), len(files)


def one_named(items: list[dict[str, Any]], name: str, kind: str) -> dict[str, Any]:
    """Return one metadata object with the requested package name."""

    matches = [item for item in items if item.get("name") == name]
    if len(matches) != 1:
        raise ValueError(f"expected one {kind} {name}, got {len(matches)}")
    return matches[0]


def validate_plugin_metadata(
    consumer: Path,
    source: Path,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    """Validate isolation and return compact provenance for release evidence."""

    packages = metadata.get("packages", [])
    plugin = one_named(packages, PLUGIN_PACKAGE, "metadata package")
    core = one_named(packages, "atune_core", "metadata package")
    expected_plugin_manifest = (
        consumer / "crates" / PLUGIN_PACKAGE / "Cargo.toml"
    ).resolve()
    expected_core_manifest = (consumer / "crates/atune_core/Cargo.toml").resolve()
    for package, expected in (
        (plugin, expected_plugin_manifest),
        (core, expected_core_manifest),
    ):
        if package.get("source") is not None:
            raise ValueError(f'{package["name"]} resolved from a registry')
        if Path(package["manifest_path"]).resolve() != expected:
            raise ValueError(
                f'{package["name"]} did not resolve from staged package bytes'
            )

    dependencies = plugin.get("dependencies", [])
    dependency = one_named(dependencies, "atune_core", "plugin dependency")
    if len(dependencies) != 1:
        raise ValueError(f"{PLUGIN_PACKAGE} must depend only on atune_core")
    if dependency.get("source") is not None:
        raise ValueError("plugin atune_core dependency resolved from a registry")
    if dependency.get("uses_default_features") is not False:
        raise ValueError("plugin atune_core dependency enables default features")
    if dependency.get("features") != []:
        raise ValueError("plugin atune_core dependency requests explicit features")
    if Path(dependency["path"]).resolve() != expected_core_manifest.parent:
        raise ValueError(
            "plugin atune_core dependency did not use staged package bytes"
        )

    resolve = metadata.get("resolve") or {}
    nodes = resolve.get("nodes", [])
    core_nodes = [node for node in nodes if node.get("id") == core.get("id")]
    if len(core_nodes) != 1:
        raise ValueError(
            f"expected one resolved atune_core node, got {len(core_nodes)}"
        )
    features = core_nodes[0].get("features")
    if features != []:
        raise ValueError(f"staged atune_core features are not empty: {features!r}")

    original_hash, original_files = source_tree_sha256(source)
    staged_hash, staged_files = source_tree_sha256(consumer / "crates" / PLUGIN_PACKAGE)
    if (staged_hash, staged_files) != (original_hash, original_files):
        raise ValueError("staged plugin source differs from the checked-in source")
    lockfile = consumer / "Cargo.lock"
    if not lockfile.is_file():
        raise ValueError("plugin consumer Cargo.lock is missing")
    return {
        "name": PLUGIN_CONSUMER,
        "package": PLUGIN_PACKAGE,
        "source": "checked-in plugin against extracted atune_core package",
        "source_tree_sha256": original_hash,
        "source_tree_hash_format": "sorted u64be-path-length, path, u64be-byte-length, bytes",
        "source_tree_files": original_files,
        "cargo_lock_sha256": hashlib.sha256(lockfile.read_bytes()).hexdigest(),
        "atune_core_default_features": False,
        "resolved_atune_core_features": features,
        "commands": [
            "cargo generate-lockfile",
            "cargo metadata --locked --format-version 1",
            f"cargo build --locked --package {PLUGIN_PACKAGE}",
            f"cargo test --locked --package {PLUGIN_PACKAGE}",
        ],
    }


def parse_args() -> argparse.Namespace:
    """Parse the release workflow's explicit subcommand."""

    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    create = subparsers.add_parser("create")
    create.add_argument("--consumers", type=Path, required=True)
    create.add_argument("--packages", type=Path, required=True)
    create.add_argument("--workspace", type=Path, required=True)
    validate = subparsers.add_parser("validate-plugin")
    validate.add_argument("--consumer", type=Path, required=True)
    validate.add_argument("--source", type=Path, required=True)
    validate.add_argument("--metadata", type=Path, required=True)
    validate.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    """Run consumer generation or plugin validation."""

    args = parse_args()
    if args.command == "create":
        workspace = args.workspace.resolve()
        create_consumers(
            args.consumers.resolve(),
            args.packages.resolve(),
            workspace,
            workspace_metadata(workspace),
        )
        return 0
    metadata = json.loads(args.metadata.read_text(encoding="utf-8"))
    evidence = validate_plugin_metadata(
        args.consumer.resolve(), args.source.resolve(), metadata
    )
    args.output.write_text(
        json.dumps(evidence, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
