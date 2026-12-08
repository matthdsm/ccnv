"""Verify release tag alignment and bundled GRCh38 gene provenance for CI releases."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import tomllib
from pathlib import Path
from typing import Final

_DEV_VERSION_RE: Final[re.Pattern[str]] = re.compile(r"(?:\ddev\d*$|-dev(?:$|\.))")


def verify_release(repo_root: Path | None = None) -> int:
    """Validate ``RELEASE_TAG``, ``pyproject.toml`` version, and bundled gene provenance."""
    root = repo_root if repo_root is not None else Path.cwd()
    if "RELEASE_TAG" not in os.environ:
        print("::error::RELEASE_TAG environment variable is not set", file=sys.stderr)
        return 1
    tag = os.environ["RELEASE_TAG"]

    pyproject_path = root / "pyproject.toml"
    with pyproject_path.open("rb") as fh:
        project_tbl = tomllib.load(fh).get("project")
    if not isinstance(project_tbl, dict) or not isinstance(
        project_tbl.get("version"), str
    ):
        print(
            "::error::pyproject.toml is missing a string [project].version",
            file=sys.stderr,
        )
        return 1
    version = project_tbl["version"]

    if _DEV_VERSION_RE.search(version):
        print(
            f"::error::Development version {version!r} cannot be published as a GitHub Release; "
            "run 'pixi run update-genes' and 'pixi run bump-version <X.Y.Z>' first",
            file=sys.stderr,
        )
        return 1
    if not tag or tag.removeprefix("v") != version:
        print(
            f"::error::Release tag {tag!r} does not match pyproject.toml project.version {version!r}",
            file=sys.stderr,
        )
        return 1

    gz_path = root / "src" / "ccnv" / "io" / "genes_hg38.tsv.gz"
    prov_path = root / "src" / "ccnv" / "io" / "genes_hg38_provenance.json"
    if not gz_path.is_file() or not prov_path.is_file():
        print(
            "::error::Missing bundled GRCh38 gene catalog or provenance report",
            file=sys.stderr,
        )
        return 1
    prov = json.loads(prov_path.read_text(encoding="utf-8"))
    if not isinstance(prov, dict):
        print(
            "::error::Bundled GRCh38 genes provenance report must be a JSON object",
            file=sys.stderr,
        )
        return 1
    actual_sha = hashlib.sha256(gz_path.read_bytes()).hexdigest()
    if actual_sha != prov.get("bundle_sha256"):
        print(
            "::error::Bundled GRCh38 genes SHA-256 does not match provenance report",
            file=sys.stderr,
        )
        return 1
    if prov.get("release_version") != version:
        print(
            f"::error::Bundled GRCh38 genes were not refreshed for release {version!r} "
            f"(found release_version={prov.get('release_version')!r}); "
            f"run 'pixi run update-genes' and 'pixi run bump-version {version}'",
            file=sys.stderr,
        )
        return 1
    return 0


def main() -> int:
    """Entry point resolving release artifacts relative to ``Path.cwd()``."""
    return verify_release(Path.cwd())


if __name__ == "__main__":
    raise SystemExit(main())
