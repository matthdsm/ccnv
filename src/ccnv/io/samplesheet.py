"""Cohort samplesheet validation and parsing."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Final, Literal

import yaml

from ccnv.models import ReferenceError, SamplesheetEntry

__all__ = ["load_samplesheet"]

_ALLOWED_KEYS: Final[frozenset[str]] = frozenset({"filepath", "sex", "ff"})
_MAX_SAMPLESHEET_BYTES: Final[int] = 32 * 1024 * 1024


def _load_yaml_no_aliases(content: str) -> object:
    """Parse YAML using C-accelerated loader when available while rejecting alias events."""
    loader_cls = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
    for event in yaml.parse(content, Loader=loader_cls):
        if isinstance(event, yaml.AliasEvent):
            raise yaml.YAMLError("YAML aliases are not allowed in samplesheets")
    return yaml.load(content, Loader=loader_cls)


def _validate_entry_dict(
    samplesheet_path: Path, idx: int, item: object
) -> tuple[str, Literal["M", "F"] | None, float | None]:
    """Validate one parsed samplesheet row without external schema dependencies."""
    if not isinstance(item, dict):
        raise ReferenceError(
            f"{samplesheet_path}: schema violation at entry {idx}: entry must be a mapping"
        )
    unknown = sorted(str(k) for k in item if k not in _ALLOWED_KEYS)
    if unknown:
        raise ReferenceError(
            f"{samplesheet_path}: schema violation at entry {idx}: "
            f"unexpected fields {', '.join(repr(k) for k in unknown)}"
        )
    raw_fp = item.get("filepath")
    if not isinstance(raw_fp, str) or not raw_fp:
        raise ReferenceError(
            f"{samplesheet_path}: schema violation at entry {idx}, field 'filepath': "
            "expected non-empty string"
        )

    raw_sex = item.get("sex")
    sex_val: Literal["M", "F"] | None
    if raw_sex is None:
        sex_val = None
    elif raw_sex == "M":
        sex_val = "M"
    elif raw_sex == "F":
        sex_val = "F"
    else:
        raise ReferenceError(
            f"{samplesheet_path}: schema violation at entry {idx}, field 'sex': "
            f"expected 'M', 'F', or null, got {raw_sex!r}"
        )

    raw_ff = item.get("ff")
    ff_val: float | None
    if raw_ff is None:
        ff_val = None
    elif isinstance(raw_ff, bool) or not isinstance(raw_ff, (int, float)):
        raise ReferenceError(
            f"{samplesheet_path}: schema violation at entry {idx}, field 'ff': "
            f"expected finite number in [0, 1], got {raw_ff!r}"
        )
    else:
        try:
            ff_num = float(raw_ff)
        except OverflowError as error:
            raise ReferenceError(
                f"{samplesheet_path}: schema violation at entry {idx}, field 'ff': "
                f"expected finite number in [0, 1], got {raw_ff!r}"
            ) from error
        if not math.isfinite(ff_num) or not (0.0 <= ff_num <= 1.0):
            raise ReferenceError(
                f"{samplesheet_path}: schema violation at entry {idx}, field 'ff': "
                f"expected finite number in [0, 1], got {raw_ff!r}"
            )
        ff_val = ff_num
    return raw_fp, sex_val, ff_val


def load_samplesheet(path: Path | str) -> tuple[SamplesheetEntry, ...]:
    """Load, validate, and parse a cohort samplesheet from YAML or JSON."""
    samplesheet_path = Path(path).expanduser()
    if not samplesheet_path.is_file():
        raise ReferenceError(f"samplesheet not found: {samplesheet_path}")

    try:
        file_size = samplesheet_path.stat().st_size
        if file_size > _MAX_SAMPLESHEET_BYTES:
            raise ReferenceError(
                f"{samplesheet_path}: samplesheet exceeds maximum size of "
                f"{_MAX_SAMPLESHEET_BYTES} bytes ({file_size} bytes)"
            )
        content = samplesheet_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as error:
        raise ReferenceError(
            f"{samplesheet_path}: cannot read samplesheet ({error})"
        ) from error

    try:
        if samplesheet_path.suffix.lower() == ".json":
            raw_data = json.loads(content)
        else:
            raw_data = _load_yaml_no_aliases(content)
    except (json.JSONDecodeError, yaml.YAMLError) as error:
        raise ReferenceError(
            f"{samplesheet_path}: failed to parse YAML/JSON ({error})"
        ) from error

    if not isinstance(raw_data, list) or len(raw_data) == 0:
        raise ReferenceError(
            f"{samplesheet_path}: schema violation at root: samplesheet must be a non-empty list"
        )

    samplesheet_dir = samplesheet_path.parent.resolve()
    seen_paths: set[Path] = set()
    entries: list[SamplesheetEntry] = []

    for idx, item in enumerate(raw_data):
        raw_fp, sex_val, ff_val = _validate_entry_dict(samplesheet_path, idx, item)
        entry_path = Path(raw_fp).expanduser()
        resolved_path = (
            entry_path.resolve()
            if entry_path.is_absolute()
            else (samplesheet_dir / entry_path).resolve()
        )

        if resolved_path in seen_paths:
            raise ReferenceError(
                f"{samplesheet_path}: duplicate sample path at entry "
                f"{idx}: {resolved_path}"
            )
        seen_paths.add(resolved_path)

        if not resolved_path.is_file():
            raise ReferenceError(f"{resolved_path}: sample file not found")

        entries.append(
            SamplesheetEntry(
                filepath=resolved_path,
                sex=sex_val,
                ff=ff_val,
            )
        )

    return tuple(entries)
