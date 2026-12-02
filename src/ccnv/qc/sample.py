"""Sample-level read counting, quality control summary assembly, run provenance, and atomic JSON writing."""

from __future__ import annotations

import hashlib
import importlib.resources
import json
import math
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, fields, is_dataclass
from datetime import UTC, datetime
from enum import Enum
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Final

import numpy as np

from ccnv.io.parquet import write_text_atomic
from ccnv.models.config import QCStage

if TYPE_CHECKING:
    import pyarrow as pa

    from ccnv.models.metadata import FragmentomicsMetadata

QC_COUNTERS: Final[tuple[str, ...]] = (
    "reads_seen",
    "reads_kept",
    "mate_dedup_skipped",
    "reads_filtered",
    "effective_reads_examined",
    "effective_reads_kept",
    "autosomal_reads_kept",
    "sex_reads_kept",
    "filter_unmapped",
    "filter_no_start",
    "filter_secondary",
    "filter_supplementary",
    "filter_duplicate",
    "filter_improper_pair",
    "filter_mapq",
)

__all__ = [
    "QC_COUNTERS",
    "build_extract_qc_payload",
    "build_run_metadata",
    "build_sample_qc",
    "compute_cohort_fingerprint",
    "compute_file_fingerprint",
    "compute_file_fingerprints",
    "compute_resource_fingerprint",
    "empty_qc",
    "resolve_run_metadata",
    "run_provenance_scope",
    "sanitize_qc_payload",
    "summarize_fragmentomics_qc",
    "write_qc_json",
]


def sanitize_qc_payload(value: object) -> object:
    """Recursively convert NumPy scalars, Enums, Paths, dataclasses, and non-finite floats to JSON-safe types."""
    if isinstance(value, Mapping):
        return {str(k): sanitize_qc_payload(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize_qc_payload(v) for v in value]
    if isinstance(value, Enum):
        return sanitize_qc_payload(value.value)
    if is_dataclass(value) and not isinstance(value, type):
        return {
            f.name: sanitize_qc_payload(getattr(value, f.name)) for f in fields(value)
        }
    if isinstance(value, float):
        return round(value, 6) if math.isfinite(value) else None
    if isinstance(value, np.floating):
        f = float(value)
        return round(f, 6) if math.isfinite(f) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    return value


@dataclass(frozen=True, slots=True)
class _RunScope:
    command: QCStage
    base_run: dict[str, object]
    started: float


_ACTIVE_RUN: ContextVar[_RunScope | None] = ContextVar("_ccnv_active_run", default=None)


def build_run_metadata(
    *,
    command: QCStage,
    parameters: Mapping[str, object],
    argv: Sequence[str] | None = None,
    loglevel: str | None = None,
    started_at: str | None = None,
    duration_s: float | None = None,
) -> dict[str, object]:
    """Build structured JSON run provenance metadata including tool, core, and schema versions."""
    from ccnv import __version__
    from ccnv._core import CORE_VERSION
    from ccnv.models.metadata import SCHEMA_VERSION

    payload: dict[str, object] = {
        "tool": "ccnv",
        "version": __version__,
        "core_version": CORE_VERSION,
        "schema_version": SCHEMA_VERSION,
        "command": command,
        "parameters": dict(parameters),
    }
    if argv is not None:
        payload["argv"] = [str(tok) for tok in argv]
    if loglevel is not None:
        payload["loglevel"] = str(loglevel)
    if started_at is not None:
        payload["started_at"] = started_at
    if duration_s is not None:
        payload["duration_s"] = round(float(duration_s), 6)
    return payload


@contextmanager
def run_provenance_scope(
    *,
    command: QCStage,
    parameters: Mapping[str, object],
    argv: Sequence[str],
    loglevel: str,
) -> Iterator[dict[str, object]]:
    """Bind active CLI run provenance so stages write complete metadata in a single atomic pass."""
    started_at = datetime.now(UTC).isoformat().replace("+00:00", "Z")
    base_run = build_run_metadata(
        command=command,
        parameters=parameters,
        argv=argv,
        loglevel=loglevel,
        started_at=started_at,
    )
    token = _ACTIVE_RUN.set(
        _RunScope(command=command, base_run=base_run, started=perf_counter())
    )
    try:
        yield base_run
    finally:
        _ACTIVE_RUN.reset(token)


def _measure_file(path: Path | str, *, checksum: bool) -> tuple[int, str | None]:
    target = Path(path)
    size_bytes = int(target.stat().st_size)
    if not checksum:
        return size_bytes, None
    with target.open("rb") as fh:
        digest = hashlib.file_digest(fh, "sha256").hexdigest()
    return size_bytes, digest


def compute_file_fingerprint(
    path: Path | str,
    *,
    checksum: bool = True,
    display_path: str | None = None,
) -> dict[str, object]:
    """Return path, byte size, and optional full-file SHA-256 hex digest for a file."""
    size_bytes, digest = _measure_file(path, checksum=checksum)
    return {
        "path": display_path if display_path is not None else str(Path(path)),
        "size_bytes": size_bytes,
        "sha256": digest,
    }


def compute_resource_fingerprint(
    package: str,
    resource: str,
    *,
    checksum: bool = True,
) -> dict[str, object]:
    """Return bundled resource identifier, byte size, and optional SHA-256 hex digest."""
    raw = importlib.resources.files(package).joinpath(resource).read_bytes()
    digest = hashlib.sha256(raw).hexdigest() if checksum else None
    return {
        "path": f"bundled:{resource}",
        "size_bytes": len(raw),
        "sha256": digest,
    }


def compute_file_fingerprints(
    files: Mapping[str, Path | str],
    *,
    checksum: bool = True,
    threads: int = 1,
) -> dict[str, dict[str, object]]:
    """Compute file fingerprints for a named mapping while preserving key order."""
    items = list(files.items())
    if not items:
        return {}
    if checksum and threads > 1 and len(items) > 1:
        with ThreadPoolExecutor(max_workers=min(threads, len(items))) as executor:
            results = list(
                executor.map(
                    lambda item: compute_file_fingerprint(item[1], checksum=True),
                    items,
                )
            )
        return {key: result for (key, _), result in zip(items, results, strict=True)}
    return {
        key: compute_file_fingerprint(path, checksum=checksum) for key, path in items
    }


def compute_cohort_fingerprint(
    paths: Sequence[Path | str],
    *,
    checksum: bool = True,
    threads: int = 1,
) -> dict[str, object]:
    """Compute order-invariant cohort file count, total byte size, and aggregate SHA-256."""
    if not paths:
        return {
            "count": 0,
            "total_size_bytes": 0,
            "sha256": hashlib.sha256(b"").hexdigest() if checksum else None,
        }
    if checksum and threads > 1 and len(paths) > 1:
        with ThreadPoolExecutor(max_workers=min(threads, len(paths))) as executor:
            measurements = list(
                executor.map(lambda p: _measure_file(p, checksum=True), paths)
            )
    else:
        measurements = [_measure_file(p, checksum=checksum) for p in paths]
    total_bytes = sum(size for size, _ in measurements)
    if not checksum:
        agg_digest: str | None = None
    else:
        digests = [digest for _, digest in measurements if digest is not None]
        agg_digest = hashlib.sha256(
            "\n".join(sorted(digests)).encode("ascii")
        ).hexdigest()
    return {
        "count": len(paths),
        "total_size_bytes": total_bytes,
        "sha256": agg_digest,
    }


def resolve_run_metadata(
    command: QCStage,
    config: object,
    *,
    exclude: Sequence[str] = (),
    inputs: Mapping[str, object] | None = None,
    outputs: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Return active CLI provenance with live duration, or fall back to dataclass config metadata."""
    active = _ACTIVE_RUN.get()
    if active is not None and active.command == command:
        payload: dict[str, object] = {
            **active.base_run,
            "duration_s": round(perf_counter() - active.started, 6),
        }
    else:
        if not is_dataclass(config) or isinstance(config, type):
            raise TypeError(
                f"expected a dataclass instance, got {type(config).__name__}"
            )
        excluded = set(exclude)
        params = {
            f.name: getattr(config, f.name)
            for f in fields(config)
            if f.name not in excluded
        }
        payload = build_run_metadata(
            command=command,
            parameters=params,
            started_at=datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        )
    if inputs is not None:
        payload["inputs"] = dict(inputs)
    if outputs is not None:
        payload["outputs"] = dict(outputs)
    return payload


def write_qc_json(path: Path | str, payload: Mapping[str, object]) -> Path:
    """Atomically write a sanitized QC mapping to a JSON file via sibling temp replacement."""
    sanitized = sanitize_qc_payload(dict(payload))
    return write_text_atomic(path, json.dumps(sanitized, indent=2) + "\n")


def summarize_fragmentomics_qc(
    frag_meta: FragmentomicsMetadata | None,
) -> dict[str, object] | None:
    """Summarize sample-level fragmentomics landmarks and pre-analytical warnings for QC JSON."""
    if frag_meta is None:
        return None
    return {
        "paired_end": frag_meta.paired_end,
        "total_paired_fragments": int(frag_meta.total_paired_fragments),
        "chromatosome_mode_bp": float(frag_meta.chromatosome_mode_bp),
        "core_shoulder_bp": float(frag_meta.core_shoulder_bp),
        "sizing_shift_bp": float(frag_meta.sizing_shift_bp),
        "self_referenced_peak_ratio": float(frag_meta.self_referenced_peak_ratio),
        "dinucleosome_fraction": float(frag_meta.dinucleosome_fraction),
        "high_mw_fraction": float(frag_meta.high_mw_fraction),
        "helical_10bp_amplitude": float(frag_meta.helical_10bp_amplitude),
        "motif_diversity_score": float(frag_meta.motif_diversity_score),
        "warnings": (
            ["WARN_HIGH_LEUKOCYTE_DNA"] if frag_meta.high_mw_fraction > 0.05 else []
        ),
    }


def build_extract_qc_payload(
    table: pa.Table,
    *,
    sample_name: str | None = None,
    run: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Construct structured QC metrics for an extract stage invocation."""
    from ccnv.models.metadata import SCHEMA_VERSION, SampleMetadata

    meta = SampleMetadata.from_table(table)
    payload: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "sample": sample_name or "SAMPLE",
        "bin_size": int(meta.bin_size),
        "paired_end": bool(meta.paired_end),
        "contigs": len(meta.contig_lengths),
        "num_bins": int(table.num_rows),
        "read_metrics": dict(meta.qc),
        "fragmentomics": summarize_fragmentomics_qc(meta.fragmentomics),
    }
    if run is not None:
        payload["run"] = dict(run)
    return payload


def empty_qc() -> dict[str, int]:
    """Return a complete QC counter map with deterministic key order."""
    return {name: 0 for name in QC_COUNTERS}


def build_sample_qc(
    counters: Mapping[str, int] | None = None,
    *,
    reads_seen: int | None = None,
    reads_kept: int | None = None,
    effective_reads_examined: int | None = None,
    effective_reads_kept: int | None = None,
) -> dict[str, int]:
    """Assemble deterministic sample QC counter dictionary with effective reads."""
    result = empty_qc()
    has_eff_examined = False
    has_eff_kept = False
    if counters is not None:
        has_eff_examined = (
            "effective_reads_examined" in counters
            and counters["effective_reads_examined"] is not None
        )
        has_eff_kept = (
            "effective_reads_kept" in counters
            and counters["effective_reads_kept"] is not None
        )
        for k, v in counters.items():
            if k in result and v is not None:
                result[k] = int(v)

    if reads_seen is not None:
        result["reads_seen"] = int(reads_seen)
    if reads_kept is not None:
        result["reads_kept"] = int(reads_kept)

    if effective_reads_examined is not None:
        result["effective_reads_examined"] = int(effective_reads_examined)
    elif not has_eff_examined:
        result["effective_reads_examined"] = result["reads_seen"]

    if effective_reads_kept is not None:
        result["effective_reads_kept"] = int(effective_reads_kept)
    elif not has_eff_kept:
        result["effective_reads_kept"] = result["reads_kept"]

    return result
