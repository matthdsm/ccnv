"""Sample-level read counting, quality control summary assembly, run provenance, and atomic JSON writing."""

from __future__ import annotations

import errno
import hashlib
import importlib.resources
import json
import math
import os
import stat
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, fields, is_dataclass
from datetime import UTC, datetime
from enum import Enum
from pathlib import Path
from time import perf_counter
from types import MappingProxyType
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
    "build_ref_gc_qc_payload",
    "build_run_metadata",
    "build_sample_qc",
    "compute_cohort_fingerprint",
    "compute_file_fingerprint",
    "compute_file_fingerprints",
    "compute_resource_fingerprint",
    "compute_stage_fingerprints",
    "empty_qc",
    "resolve_run_metadata",
    "run_provenance_scope",
    "sanitize_qc_payload",
    "start_run_timer",
    "summarize_fragmentomics_qc",
    "write_qc_json",
]


def sanitize_qc_payload(value: object, *, round_floats: bool = True) -> object:
    """Recursively convert NumPy scalars, Enums, Paths, dataclasses, and non-finite floats to JSON-safe types."""
    if isinstance(value, Mapping):
        return {
            str(k): sanitize_qc_payload(v, round_floats=round_floats)
            for k, v in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [sanitize_qc_payload(v, round_floats=round_floats) for v in value]
    if isinstance(value, Enum):
        return sanitize_qc_payload(value.value, round_floats=round_floats)
    if is_dataclass(value) and not isinstance(value, type):
        return {
            f.name: sanitize_qc_payload(
                getattr(value, f.name), round_floats=round_floats
            )
            for f in fields(value)
        }
    if isinstance(value, float):
        if not math.isfinite(value):
            return None
        return round(value, 6) if round_floats else value
    if isinstance(value, np.floating):
        f = float(value)
        if not math.isfinite(f):
            return None
        return round(f, 6) if round_floats else f
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    return value


def start_run_timer() -> tuple[str, float]:
    """Capture UTC ISO-8601 start timestamp and monotonic clock reading for run provenance."""
    return datetime.now(UTC).isoformat().replace("+00:00", "Z"), perf_counter()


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
    started_at, started = start_run_timer()
    base_run = build_run_metadata(
        command=command,
        parameters=parameters,
        argv=argv,
        loglevel=loglevel,
        started_at=started_at,
    )
    token = _ACTIVE_RUN.set(
        _RunScope(command=command, base_run=base_run, started=started)
    )
    try:
        yield base_run
    finally:
        _ACTIVE_RUN.reset(token)


_EMPTY_FILES: Final[Mapping[str, Path | str | None]] = MappingProxyType({})
_EMPTY_RESOURCES: Final[Mapping[str, tuple[str, str]]] = MappingProxyType({})


def _stat_file(path: Path | str) -> int:
    target = Path(path).expanduser()
    st = target.stat()
    if stat.S_ISDIR(st.st_mode):
        raise IsADirectoryError(errno.EISDIR, "Is a directory", str(target))
    if not stat.S_ISREG(st.st_mode):
        raise OSError(errno.EINVAL, "Not a regular file", str(target))
    return int(st.st_size)


def _hash_file(path: Path) -> tuple[int, str]:
    with path.open("rb") as fh:
        st = os.fstat(fh.fileno())
        if stat.S_ISDIR(st.st_mode):
            raise IsADirectoryError(errno.EISDIR, "Is a directory", str(path))
        if not stat.S_ISREG(st.st_mode):
            raise OSError(errno.EINVAL, "Not a regular file", str(path))
        digest = hashlib.file_digest(fh, "sha256").hexdigest()
    return int(st.st_size), digest


def _measure_paths(
    paths: Sequence[Path | str],
    *,
    checksum: bool,
    threads: int,
) -> tuple[list[int], list[str] | None]:
    if not paths:
        return [], ([] if checksum else None)
    sizes: list[int] = []
    resolved_keys: list[Path] = []
    unique_targets: list[Path] = []
    seen: set[Path] = set()
    for raw in paths:
        expanded = Path(raw).expanduser()
        sizes.append(_stat_file(expanded))
        resolved = expanded.resolve()
        resolved_keys.append(resolved)
        if resolved not in seen:
            seen.add(resolved)
            unique_targets.append(resolved)
    if not checksum:
        return sizes, None
    if threads > 1 and len(unique_targets) > 1:
        with ThreadPoolExecutor(
            max_workers=min(threads, len(unique_targets))
        ) as executor:
            hashed = list(executor.map(_hash_file, unique_targets))
    else:
        hashed = [_hash_file(target) for target in unique_targets]
    by_resolved = dict(zip(unique_targets, hashed, strict=True))
    return (
        [by_resolved[key][0] for key in resolved_keys],
        [by_resolved[key][1] for key in resolved_keys],
    )


def _file_entry(
    path: Path | str,
    size_bytes: int,
    digest: str | None,
    *,
    display_path: str | None = None,
) -> dict[str, object]:
    return {
        "path": display_path if display_path is not None else str(Path(path)),
        "size_bytes": size_bytes,
        "sha256": digest,
    }


def _format_cohort_fingerprint(
    sizes: Sequence[int],
    digests: Sequence[str] | None,
) -> dict[str, object]:
    agg_digest = (
        hashlib.sha256("\n".join(sorted(digests)).encode("ascii")).hexdigest()
        if digests is not None
        else None
    )
    return {
        "count": len(sizes),
        "total_size_bytes": sum(sizes),
        "sha256": agg_digest,
    }


def compute_file_fingerprint(
    path: Path | str,
    *,
    checksum: bool = True,
    display_path: str | None = None,
) -> dict[str, object]:
    """Return path, byte size, and optional full-file SHA-256 hex digest for a file."""
    sizes, digests = _measure_paths([path], checksum=checksum, threads=1)
    return _file_entry(
        path,
        sizes[0],
        digests[0] if digests is not None else None,
        display_path=display_path,
    )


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
    sizes, digests = _measure_paths(
        [path for _, path in items], checksum=checksum, threads=threads
    )
    return {
        key: _file_entry(
            path, sizes[idx], digests[idx] if digests is not None else None
        )
        for idx, (key, path) in enumerate(items)
    }


def compute_cohort_fingerprint(
    paths: Sequence[Path | str],
    *,
    checksum: bool = True,
    threads: int = 1,
) -> dict[str, object]:
    """Compute order-invariant cohort file count, total byte size, and aggregate SHA-256."""
    sizes, digests = _measure_paths(paths, checksum=checksum, threads=threads)
    return _format_cohort_fingerprint(sizes, digests)


def compute_stage_fingerprints(
    inputs: Mapping[str, Path | str | None],
    outputs: Mapping[str, Path | str | None] = _EMPTY_FILES,
    *,
    cohort_paths: Sequence[Path | str] = (),
    bundled_inputs: Mapping[str, tuple[str, str]] = _EMPTY_RESOURCES,
    checksum: bool = True,
    threads: int = 1,
) -> tuple[dict[str, object], dict[str, object]]:
    """Compute deduplicated input, cohort, bundled-resource, and output fingerprints in one pass."""
    in_items = [(role, path) for role, path in inputs.items() if path is not None]
    out_items = [(role, path) for role, path in outputs.items() if path is not None]
    all_paths: list[Path | str] = [
        *(path for _, path in in_items),
        *(path for _, path in out_items),
        *cohort_paths,
    ]
    sizes, digests = _measure_paths(all_paths, checksum=checksum, threads=threads)

    n_in = len(in_items)
    n_out = len(out_items)
    in_fp: dict[str, object] = {
        role: _file_entry(
            path, sizes[idx], digests[idx] if digests is not None else None
        )
        for idx, (role, path) in enumerate(in_items)
    }
    for role, (package, resource) in bundled_inputs.items():
        in_fp[role] = compute_resource_fingerprint(package, resource, checksum=checksum)
    if cohort_paths:
        cohort_start = n_in + n_out
        in_fp["cohort"] = _format_cohort_fingerprint(
            sizes[cohort_start:],
            digests[cohort_start:] if digests is not None else None,
        )
    out_fp: dict[str, object] = {
        role: _file_entry(
            path,
            sizes[n_in + idx],
            digests[n_in + idx] if digests is not None else None,
        )
        for idx, (role, path) in enumerate(out_items)
    }
    return in_fp, out_fp


def resolve_run_metadata(
    command: QCStage,
    config: object,
    *,
    exclude: Sequence[str] = (),
    inputs: Mapping[str, object] | None = None,
    outputs: Mapping[str, object] | None = None,
    started_at: str | None = None,
    started: float | None = None,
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
            started_at=(started_at if started_at is not None else start_run_timer()[0]),
            duration_s=(perf_counter() - started) if started is not None else None,
        )
    if inputs is not None:
        payload["inputs"] = dict(inputs)
    if outputs is not None:
        payload["outputs"] = dict(outputs)
    return payload


def write_qc_json(path: Path | str, payload: Mapping[str, object]) -> Path:
    """Atomically write a sanitized QC mapping to a JSON file via sibling temp replacement."""
    raw = dict(payload)
    raw_run = raw.get("run")
    raw_prenatal = raw.get("prenatal")
    sanitized = sanitize_qc_payload(raw)
    if (
        isinstance(sanitized, dict)
        and isinstance(raw_run, Mapping)
        and "parameters" in raw_run
        and isinstance(sanitized.get("run"), dict)
    ):
        sanitized["run"]["parameters"] = sanitize_qc_payload(
            raw_run["parameters"], round_floats=False
        )
    if (
        isinstance(sanitized, dict)
        and isinstance(raw_prenatal, Mapping)
        and isinstance(raw_prenatal.get("sca"), Mapping)
        and "priors" in raw_prenatal["sca"]
        and isinstance(sanitized.get("prenatal"), dict)
        and isinstance(sanitized["prenatal"].get("sca"), dict)
    ):
        sanitized["prenatal"]["sca"]["priors"] = sanitize_qc_payload(
            raw_prenatal["sca"]["priors"], round_floats=False
        )
    return write_text_atomic(path, json.dumps(sanitized, indent=2) + "\n")


def summarize_fragmentomics_qc(
    frag_meta: FragmentomicsMetadata | None,
) -> dict[str, object] | None:
    """Summarize sample-level fragmentomics landmarks and pre-analytical warnings for QC JSON."""
    if frag_meta is None:
        return None
    ultra_hmw = float(frag_meta.ultra_hmw_fraction)
    return {
        "paired_end": frag_meta.paired_end,
        "total_paired_fragments": int(frag_meta.total_paired_fragments),
        "chromatosome_mode_bp": float(frag_meta.chromatosome_mode_bp),
        "core_shoulder_bp": float(frag_meta.core_shoulder_bp),
        "sizing_shift_bp": float(frag_meta.sizing_shift_bp),
        "self_referenced_peak_ratio": float(frag_meta.self_referenced_peak_ratio),
        "dinucleosome_fraction": float(frag_meta.dinucleosome_fraction),
        "high_mw_fraction": float(frag_meta.high_mw_fraction),
        "ultra_hmw_fraction": ultra_hmw,
        "helical_10bp_amplitude": float(frag_meta.helical_10bp_amplitude),
        "motif_diversity_score": float(frag_meta.motif_diversity_score),
        "warnings": (["WARN_HIGH_LEUKOCYTE_DNA"] if ultra_hmw > 0.03 else []),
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


def build_ref_gc_qc_payload(
    table: pa.Table,
    *,
    run: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Construct structured QC metrics for a ``ccnv ref-gc`` stage invocation."""
    from ccnv.io.tracks import counts_to_gc_arrays
    from ccnv.models.exceptions import SchemaError
    from ccnv.models.metadata import SCHEMA_VERSION, GcTrackMetadata
    from ccnv.models.schemas import gc_track_bin_widths

    meta = GcTrackMetadata.from_table(table)
    expected_rows = meta.expected_num_bins
    if table.num_rows != expected_rows:
        raise SchemaError(
            f"GC track row count {table.num_rows} does not match expected grid size "
            f"{expected_rows} for bin_size={meta.bin_size}"
        )
    gc_bases = table.column("gc_bases").combine_chunks().to_numpy(zero_copy_only=False)
    valid_bases = (
        table.column("valid_bases").combine_chunks().to_numpy(zero_copy_only=False)
    )
    widths = gc_track_bin_widths(meta)

    gc_vals, n_mask, _ = counts_to_gc_arrays(gc_bases, valid_bases, None, widths)
    valid_bins = int(np.count_nonzero(~n_mask))
    masked_bins = int(table.num_rows) - valid_bins
    mean_gc = float(np.mean(gc_vals[~n_mask])) if valid_bins > 0 else None

    payload: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "bin_size": int(meta.bin_size),
        "contigs": len(meta.contig_lengths),
        "num_bins": int(table.num_rows),
        "valid_bins": valid_bins,
        "masked_bins": masked_bins,
        "mean_gc": mean_gc,
        "contig_lengths": {c: meta.contig_lengths[c] for c in meta.contig_order},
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


def _metric_int(
    mapping: Mapping[str, object],
    key: str,
    default: int = 0,
    *,
    fallback_key: str | None = None,
) -> int:
    val = mapping.get(key)
    if val is None and fallback_key is not None:
        val = mapping.get(fallback_key)
    if isinstance(val, (int, np.integer)) and not isinstance(val, bool):
        return int(val)
    if isinstance(val, (float, np.floating)):
        f_val = float(val)
        if math.isfinite(f_val):
            return int(f_val)
    return default


def _metric_float(
    mapping: Mapping[str, object],
    key: str,
    default: float = 0.0,
) -> float:
    val = mapping.get(key, default)
    if isinstance(val, (int, float, np.integer, np.floating)) and not isinstance(
        val, bool
    ):
        return float(val)
    return default
