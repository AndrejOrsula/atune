"""Verify an installed atune distribution against its wheel or sdist filename."""

import sys
from importlib.metadata import metadata
from pathlib import Path

import atune


def check(artifact: Path) -> None:
    name, version, *_ = artifact.name.removesuffix(".tar.gz").split("-", 2)
    dist = metadata("atune")
    installed = (dist.get("Name", "").lower(), dist["Version"], atune.__version__)
    if installed != (name, version, version):
        raise SystemExit(
            f"{artifact.name} disagrees with installed metadata "
            f"{dist['Name']} {dist['Version']} and extension {atune.__version__}"
        )
    print(f"{artifact.name} matches installed {name} {version}")


if __name__ == "__main__":
    check(Path(sys.argv[1]))
