"""Verify release manifest parity, schema envelopes, and bundled GRCh38 gene provenance."""

from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import sys
import tomllib
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Final

EXPECTED_SCHEMA_VERSION: Final[str] = "3.0.0"

_PEP_TO_SEMVER_TAG: Final[dict[str, str]] = {
    "a": "alpha",
    "b": "beta",
    "rc": "rc",
    "dev": "dev",
}
_APP_VERSION_RE: Final[re.Pattern[str]] = re.compile(
    r"^(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)"
    r"(?:(?P<pep_tag>a|b|rc|dev)(?P<pep_num>\d*)|-(?P<sem_tag>[0-9A-Za-z.-]+))?$"
)
_INIT_VERSION_RE: Final[re.Pattern[str]] = re.compile(
    r'(?m)^__version__\s*=\s*"([^"]*)"\s*$'
)
_CFF_VERSION_RE: Final[re.Pattern[str]] = re.compile(
    r'(?m)^version:\s*"?([^"\r\n]+?)"?\s*$'
)


def _error(message: str) -> int:
    print(f"::error::{message}", file=sys.stderr)
    return 1


def _parse_release_version(version: str) -> tuple[str, bool, bool] | None:
    """Normalize a PEP 440 or SemVer string into ``(cargo_version, is_dev, is_prerelease)``."""
    match = _APP_VERSION_RE.match(version.strip())
    if match is None:
        return None
    major = int(match.group("major"))
    minor = int(match.group("minor"))
    patch = int(match.group("patch"))
    pep_tag = match.group("pep_tag")
    pep_num = match.group("pep_num") or ""
    sem_tag = match.group("sem_tag")

    if sem_tag is not None:
        if any(not part for part in sem_tag.split(".")):
            return None
        is_dev = sem_tag == "dev" or sem_tag.startswith("dev.")
        return f"{major}.{minor}.{patch}-{sem_tag}", is_dev, True
    if pep_tag is not None:
        mapped = _PEP_TO_SEMVER_TAG[pep_tag]
        is_dev = pep_tag == "dev"
        suffix = f"{mapped}.{int(pep_num)}" if pep_num else mapped
        return f"{major}.{minor}.{patch}-{suffix}", is_dev, True
    return f"{major}.{minor}.{patch}", False, False


def _verify_manifests(
    root: Path,
    version: str,
    cargo_version: str,
    *,
    is_prerelease: bool,
) -> int:
    """Verify version alignment across Python, Rust, Galaxy, Citation, and Changelog files."""
    init_path = root / "src" / "ccnv" / "__init__.py"
    if not init_path.is_file():
        return _error(f"Missing {init_path.relative_to(root)}")
    init_match = _INIT_VERSION_RE.search(init_path.read_text(encoding="utf-8"))
    if init_match is None or init_match.group(1) != version:
        found = init_match.group(1) if init_match is not None else None
        return _error(
            f"src/ccnv/__init__.py __version__ {found!r} does not match {version!r}"
        )

    cargo_toml_path = root / "Cargo.toml"
    if not cargo_toml_path.is_file():
        return _error("Missing Cargo.toml")
    with cargo_toml_path.open("rb") as fh:
        cargo_pkg = tomllib.load(fh).get("package")
    cargo_found = cargo_pkg.get("version") if isinstance(cargo_pkg, dict) else None
    if cargo_found != cargo_version:
        return _error(
            f"Cargo.toml [package].version {cargo_found!r} does not match expected "
            f"Cargo SemVer {cargo_version!r} (for {version!r})"
        )

    cargo_lock_path = root / "Cargo.lock"
    if not cargo_lock_path.is_file():
        return _error("Missing Cargo.lock")
    with cargo_lock_path.open("rb") as fh:
        lock_packages = tomllib.load(fh).get("package")
    lock_ver: object = None
    if isinstance(lock_packages, list):
        for entry in lock_packages:
            if isinstance(entry, dict) and entry.get("name") == "ccnv-core":
                lock_ver = entry.get("version")
                break
    if lock_ver != cargo_version:
        return _error(
            f"Cargo.lock ccnv-core version {lock_ver!r} does not match expected "
            f"Cargo SemVer {cargo_version!r}"
        )

    macros_path = root / "galaxy" / "macros.xml"
    if not macros_path.is_file():
        return _error("Missing galaxy/macros.xml")
    try:
        macros_root = ET.parse(macros_path).getroot()
    except ET.ParseError as err:
        return _error(f"Failed to parse galaxy/macros.xml: {err}")
    tool_ver: str | None = None
    for tok in macros_root.findall("token"):
        if tok.get("name") == "@TOOL_VERSION@":
            tool_ver = (tok.text or "").strip()
            break
    if tool_ver != version:
        return _error(
            f"galaxy/macros.xml @TOOL_VERSION@ {tool_ver!r} does not match {version!r}"
        )

    changelog_path = root / "CHANGELOG.md"
    if not changelog_path.is_file():
        return _error("Missing CHANGELOG.md")
    changelog_text = changelog_path.read_text(encoding="utf-8")
    heading_re = re.compile(
        rf"(?m)^## \[{re.escape(version)}\](?:\s+-\s+\d{{4}}-\d{{2}}-\d{{2}})?\s*$"
    )
    if heading_re.search(changelog_text) is None:
        return _error(
            f"CHANGELOG.md is missing finalized release section '## [{version}]'"
        )

    if not is_prerelease:
        citation_path = root / "CITATION.cff"
        if not citation_path.is_file():
            return _error("Missing CITATION.cff for non-prerelease version")
        cff_match = _CFF_VERSION_RE.search(citation_path.read_text(encoding="utf-8"))
        if cff_match is None or cff_match.group(1) != version:
            found_cff = cff_match.group(1) if cff_match is not None else None
            return _error(
                f"CITATION.cff version {found_cff!r} does not match {version!r}"
            )

    return 0


def _verify_schema_envelopes(root: Path) -> int:
    """Verify ``SCHEMA_VERSION == '3.0.0'`` across SAMPLE, GC_TRACK, and REFERENCE envelopes."""
    metadata_path = root / "src" / "ccnv" / "models" / "metadata.py"
    if not metadata_path.is_file():
        return _error("Missing src/ccnv/models/metadata.py")
    try:
        tree = ast.parse(metadata_path.read_text(encoding="utf-8"))
    except SyntaxError as err:
        return _error(f"Failed to parse src/ccnv/models/metadata.py: {err}")

    schema_version: str | None = None
    supported_versions: set[str] | None = None
    classes: dict[str, ast.ClassDef] = {}
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            classes[node.name] = node
            continue
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            target_name, value_node = node.target.id, node.value
        elif (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
        ):
            target_name, value_node = node.targets[0].id, node.value
        else:
            continue

        if (
            target_name == "SCHEMA_VERSION"
            and isinstance(value_node, ast.Constant)
            and isinstance(value_node.value, str)
        ):
            schema_version = value_node.value
        elif (
            target_name == "SUPPORTED_SCHEMA_VERSIONS"
            and isinstance(value_node, ast.Call)
            and isinstance(value_node.func, ast.Name)
            and value_node.func.id == "frozenset"
            and len(value_node.args) == 1
            and isinstance(value_node.args[0], (ast.Set, ast.List, ast.Tuple))
        ):
            supported_versions = {
                elt.value
                for elt in value_node.args[0].elts
                if isinstance(elt, ast.Constant) and isinstance(elt.value, str)
            }

    if schema_version != EXPECTED_SCHEMA_VERSION:
        return _error(
            f"src/ccnv/models/metadata.py SCHEMA_VERSION {schema_version!r} != "
            f"{EXPECTED_SCHEMA_VERSION!r}"
        )
    if supported_versions is None or EXPECTED_SCHEMA_VERSION not in supported_versions:
        return _error(
            f"src/ccnv/models/metadata.py SUPPORTED_SCHEMA_VERSIONS "
            f"{supported_versions!r} must include {EXPECTED_SCHEMA_VERSION!r}"
        )

    artifact_cls = classes.get("ArtifactKind")
    if artifact_cls is None:
        return _error("src/ccnv/models/metadata.py is missing ArtifactKind")
    artifact_members = {
        stmt.targets[0].id
        for stmt in artifact_cls.body
        if isinstance(stmt, ast.Assign)
        and len(stmt.targets) == 1
        and isinstance(stmt.targets[0], ast.Name)
    }
    missing_kinds = sorted({"SAMPLE", "GC_TRACK", "REFERENCE"} - artifact_members)
    if missing_kinds:
        return _error(
            f"ArtifactKind is missing envelope member(s): {', '.join(missing_kinds)}"
        )

    for cls_name in ("SampleMetadata", "GcTrackMetadata", "ReferenceMetadata"):
        cls_node = classes.get(cls_name)
        if cls_node is None:
            return _error(f"src/ccnv/models/metadata.py is missing {cls_name}")
        envelope_ok = any(
            isinstance(stmt, ast.AnnAssign)
            and isinstance(stmt.target, ast.Name)
            and stmt.target.id == "schema_version"
            and (
                (isinstance(stmt.value, ast.Name) and stmt.value.id == "SCHEMA_VERSION")
                or (
                    isinstance(stmt.value, ast.Constant)
                    and stmt.value.value == EXPECTED_SCHEMA_VERSION
                )
            )
            for stmt in cls_node.body
        )
        if not envelope_ok:
            return _error(
                f"{cls_name}.schema_version must default to SCHEMA_VERSION "
                f"({EXPECTED_SCHEMA_VERSION!r})"
            )

    return 0


def verify_release(repo_root: Path | None = None) -> int:
    """Validate ``RELEASE_TAG``, manifest parity, Schema 3.0.0 envelopes, and gene provenance."""
    root = repo_root if repo_root is not None else Path.cwd()
    if "RELEASE_TAG" not in os.environ:
        return _error("RELEASE_TAG environment variable is not set")
    tag = os.environ["RELEASE_TAG"]

    pyproject_path = root / "pyproject.toml"
    with pyproject_path.open("rb") as fh:
        project_tbl = tomllib.load(fh).get("project")
    if not isinstance(project_tbl, dict) or not isinstance(
        project_tbl.get("version"), str
    ):
        return _error("pyproject.toml is missing a string [project].version")
    version = project_tbl["version"]

    parsed = _parse_release_version(version)
    if parsed is None:
        return _error(f"Invalid pyproject.toml project.version {version!r}")
    cargo_version, is_dev, is_prerelease = parsed

    if is_dev:
        return _error(
            f"Development version {version!r} cannot be published as a GitHub Release; "
            "run 'pixi run update-genes' and 'pixi run bump-version <X.Y.Z>' first"
        )
    if not tag or tag.removeprefix("v") != version:
        return _error(
            f"Release tag {tag!r} does not match pyproject.toml project.version {version!r}"
        )

    manifest_rc = _verify_manifests(
        root, version, cargo_version, is_prerelease=is_prerelease
    )
    if manifest_rc != 0:
        return manifest_rc

    schema_rc = _verify_schema_envelopes(root)
    if schema_rc != 0:
        return schema_rc

    gz_path = root / "src" / "ccnv" / "io" / "genes_hg38.tsv.gz"
    prov_path = root / "src" / "ccnv" / "io" / "genes_hg38_provenance.json"
    if not gz_path.is_file() or not prov_path.is_file():
        return _error("Missing bundled GRCh38 gene catalog or provenance report")
    prov = json.loads(prov_path.read_text(encoding="utf-8"))
    if not isinstance(prov, dict):
        return _error("Bundled GRCh38 genes provenance report must be a JSON object")
    actual_sha = hashlib.sha256(gz_path.read_bytes()).hexdigest()
    if actual_sha != prov.get("bundle_sha256"):
        return _error("Bundled GRCh38 genes SHA-256 does not match provenance report")
    if prov.get("release_version") != version:
        return _error(
            f"Bundled GRCh38 genes were not refreshed for release {version!r} "
            f"(found release_version={prov.get('release_version')!r}); "
            f"run 'pixi run update-genes' and 'pixi run bump-version {version}'"
        )
    return 0


def main() -> int:
    """Entry point resolving release artifacts relative to ``Path.cwd()``."""
    return verify_release(Path.cwd())


if __name__ == "__main__":
    raise SystemExit(main())
