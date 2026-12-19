"""Configuration objects for ccnv pipeline stages."""

from __future__ import annotations

import math
import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Final, Literal

from ccnv.models.domain import MAX_SCHEMA_COORD, SamplesheetEntry
from ccnv.models.exceptions import SchemaError

DEFAULT_BIN_SIZE: Final[int] = 5000
DEFAULT_MIN_MAPPABILITY: Final[float] = 0.5
_CGROUP_CPU_MAX: Final[Path] = Path("/sys/fs/cgroup/cpu.max")
_PROC_SELF_CGROUP: Final[Path] = Path("/proc/self/cgroup")


def available_cpu_count() -> int:
    """Return cgroup/affinity-bounded CPU budget (>= 1) across Python 3.12+."""
    cgroup_cap: int | None = None
    cg_paths: list[Path] = [_CGROUP_CPU_MAX]
    try:
        if _PROC_SELF_CGROUP.is_file():
            cg_mount = _CGROUP_CPU_MAX.parent
            cg_name = _CGROUP_CPU_MAX.name
            for line in _PROC_SELF_CGROUP.read_text(encoding="utf-8").splitlines():
                if line.startswith("0::"):
                    cur = cg_mount
                    for part in line[3:].strip().strip("/").split("/"):
                        if part and part not in {".", ".."}:
                            cur = cur / part
                            cg_paths.append(cur / cg_name)
                    break
    except OSError:
        pass

    for cg_file in cg_paths:
        try:
            if cg_file.is_file():
                parts = cg_file.read_text(encoding="utf-8").split()
                if len(parts) >= 2 and parts[0] != "max":
                    quota, period = int(parts[0]), int(parts[1])
                    if quota > 0 and period > 0:
                        cap = max(1, math.ceil(quota / period))
                        cgroup_cap = (
                            min(cgroup_cap, cap) if cgroup_cap is not None else cap
                        )
        except (OSError, ValueError):
            continue

    base: int | None = None
    proc_fn: Callable[[], int | None] | None = getattr(os, "process_cpu_count", None)
    if proc_fn is not None:
        try:
            n_proc = proc_fn()
            if isinstance(n_proc, int) and n_proc >= 1:
                base = n_proc
        except OSError:
            pass

    if base is None:
        aff_fn: Callable[[int], set[int]] | None = getattr(
            os, "sched_getaffinity", None
        )
        if aff_fn is not None:
            try:
                n_aff = len(aff_fn(0))
                if n_aff >= 1:
                    base = n_aff
            except OSError:
                pass

    if base is None:
        n_host = os.cpu_count()
        base = n_host if isinstance(n_host, int) and n_host >= 1 else 1

    return min(base, cgroup_cap) if cgroup_cap is not None else base


DEFAULT_THREADS: Final[int] = available_cpu_count()

_BOOL_FILTER_KEYS: Final[tuple[str, ...]] = (
    "exclude_unmapped",
    "exclude_secondary",
    "exclude_supplementary",
    "exclude_duplicates",
    "require_proper_pair",
)


def _require_pos_int(val: object, name: str) -> None:
    if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
        raise ValueError(f"{name} must be a positive integer")


def _require_nonneg_int(val: object, name: str) -> None:
    if isinstance(val, bool) or not isinstance(val, int) or val < 0:
        raise ValueError(f"{name} must be a non-negative integer")


def _require_bool(val: object, name: str) -> None:
    if not isinstance(val, bool):
        raise TypeError(f"{name} must be a boolean")


class AnalysisMode(StrEnum):
    """Allowed pipeline analysis modes."""

    germline = "germline"
    prenatal = "prenatal"


class SexBranch(StrEnum):
    """Allowed predict sex-branch values."""

    autosomal = "autosomal"
    female = "female"
    male = "male"


class CohortQcAction(StrEnum):
    """Policy for handling anomalous control samples detected before reference fitting."""

    exclude = "exclude"
    warn = "warn"
    fail = "fail"


@dataclass(frozen=True, slots=True)
class CohortQcThresholds:
    """Configurable thresholds for pre-reference cohort anomaly screening."""

    min_relative_depth: float = 0.10
    min_contig_median_reads: float = 10.0
    min_autosomal_dev: float | None = None
    autosomal_z_threshold: float | None = None
    prenatal_chrx_dev: float = 0.15
    prenatal_chrx_z_threshold: float = 4.5
    dispersion_min_ratio: float = 1.5
    dispersion_z_threshold: float = 4.5
    dispersion_min_mad: float = 0.05

    def __post_init__(self) -> None:
        """Validate numeric screening thresholds."""
        if not math.isfinite(self.min_relative_depth) or not (
            0.0 <= self.min_relative_depth < 1.0
        ):
            raise ValueError("min_relative_depth must be finite in [0, 1)")
        if (
            not math.isfinite(self.dispersion_min_ratio)
            or self.dispersion_min_ratio <= 1.0
        ):
            raise ValueError("dispersion_min_ratio must be finite and > 1")
        for name, val in (
            ("min_contig_median_reads", self.min_contig_median_reads),
            ("dispersion_min_mad", self.dispersion_min_mad),
        ):
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(f"{name} must be finite and >= 0")
        for name, opt_val in (
            ("min_autosomal_dev", self.min_autosomal_dev),
            ("autosomal_z_threshold", self.autosomal_z_threshold),
            ("prenatal_chrx_dev", self.prenatal_chrx_dev),
            ("prenatal_chrx_z_threshold", self.prenatal_chrx_z_threshold),
            ("dispersion_z_threshold", self.dispersion_z_threshold),
        ):
            if opt_val is not None and (not math.isfinite(opt_val) or opt_val <= 0.0):
                raise ValueError(f"{name} must be finite and > 0")


QCStage = Literal["extract", "reference", "ref-gc", "ref-qc", "predict"]

_QC_STAGE_SUFFIX: Final[dict[QCStage, str]] = {
    "extract": ".ccnv.extract_qc.json",
    "reference": ".ccnv.reference_qc.json",
    "ref-gc": ".ccnv.ref_gc_qc.json",
    "ref-qc": ".ccnv.ref_qc.json",
    "predict": ".ccnv.predict_qc.json",
}


def parquet_path(prefix: Path) -> Path:
    """Canonical sample or reference Parquet path for a CLI prefix."""

    return Path(f"{prefix}.ccnv")


def gc_track_path(prefix: Path) -> Path:
    """Canonical pre-parsed GC track Parquet path for a CLI prefix."""

    return Path(f"{prefix}.gc.ccnv")


def qc_json_path(prefix: Path | str, stage: QCStage) -> Path:
    """Canonical stage-tagged QC JSON path for a CLI prefix."""
    suffix = _QC_STAGE_SUFFIX.get(stage)
    if suffix is None:
        raise ValueError(f"unsupported QC stage: {stage!r}")
    return Path(f"{prefix}{suffix}")


@dataclass(frozen=True, slots=True)
class ReadFilters:
    """Explicit per-read inclusion rules applied during extract."""

    min_mapping_quality: int = 1
    exclude_unmapped: bool = True
    exclude_secondary: bool = True
    exclude_supplementary: bool = True
    exclude_duplicates: bool = True
    require_proper_pair: bool = True

    def __post_init__(self) -> None:
        """Validate filter thresholds and boolean flags."""
        _require_nonneg_int(self.min_mapping_quality, "min_mapping_quality")
        for key in _BOOL_FILTER_KEYS:
            if not isinstance(getattr(self, key), bool):
                raise TypeError(f"{key} must be a boolean")

    def to_dict(self) -> dict[str, int | bool]:
        """Serialize read filter configuration to a plain dictionary."""
        return {
            "min_mapping_quality": int(self.min_mapping_quality),
            "exclude_unmapped": bool(self.exclude_unmapped),
            "exclude_secondary": bool(self.exclude_secondary),
            "exclude_supplementary": bool(self.exclude_supplementary),
            "exclude_duplicates": bool(self.exclude_duplicates),
            "require_proper_pair": bool(self.require_proper_pair),
        }

    @classmethod
    def from_dict(
        cls, data: Mapping[str, object], *, strict: bool = False
    ) -> ReadFilters:
        """Parse read filters from metadata dictionary with optional strict validation."""
        if not isinstance(data, Mapping):
            if strict:
                raise SchemaError("filters must be an object")
            return cls()

        defaults = cls()
        raw_mq = data.get("min_mapping_quality")
        if isinstance(raw_mq, int) and not isinstance(raw_mq, bool) and raw_mq >= 0:
            min_mq = int(raw_mq)
        elif strict:
            raise SchemaError(
                "filters.min_mapping_quality must be a non-negative integer"
            )
        else:
            min_mq = defaults.min_mapping_quality

        bool_vals: dict[str, bool] = {}
        for key in _BOOL_FILTER_KEYS:
            if key not in data:
                bool_vals[key] = bool(getattr(defaults, key))
                continue
            raw_val = data[key]
            if isinstance(raw_val, bool):
                bool_vals[key] = raw_val
            elif strict:
                raise SchemaError(f"filters.{key} must be a boolean")
            else:
                bool_vals[key] = bool(getattr(defaults, key))

        return cls(
            min_mapping_quality=min_mq,
            exclude_unmapped=bool_vals["exclude_unmapped"],
            exclude_secondary=bool_vals["exclude_secondary"],
            exclude_supplementary=bool_vals["exclude_supplementary"],
            exclude_duplicates=bool_vals["exclude_duplicates"],
            require_proper_pair=bool_vals["require_proper_pair"],
        )


@dataclass(frozen=True, slots=True)
class ExtractConfig:
    """Validated runtime configuration for the ``ccnv extract`` stage."""

    alignment: Path
    prefix: Path
    bin_size: int = DEFAULT_BIN_SIZE
    fasta: Path | None = None
    filters: ReadFilters = ReadFilters()
    threads: int = 1
    all_contigs: bool = False
    checksum: bool = True

    def __post_init__(self) -> None:
        """Validate extraction configuration invariants."""
        _require_pos_int(self.bin_size, "bin_size")
        if self.bin_size > MAX_SCHEMA_COORD:
            raise ValueError(
                f"bin_size {self.bin_size} exceeds uint32 bounds ({MAX_SCHEMA_COORD})"
            )
        _require_pos_int(self.threads, "threads")
        _require_bool(self.checksum, "checksum")


@dataclass(frozen=True, slots=True)
class ReferenceConfig:
    """Validated runtime configuration for the ``ccnv reference`` stage."""

    prefix: Path = Path()
    samplesheet_path: Path | None = None
    entries: tuple[SamplesheetEntry, ...] = ()
    fasta: Path | None = None
    autosomal_contigs: tuple[str, ...] | None = None
    sex_contigs: tuple[str, ...] | None = None
    sex_signal_contig: str | None = None
    sex_cutoff: float | None = None
    pca_components: int | None = None
    max_batch_memory_mb: int = 256
    min_cohort_size: int = 10
    min_sex_group_size: int = 5
    bin_size: int | None = None
    all_contigs: bool = False
    qc_report: bool = True
    threads: int = 1
    mappability: Path | None = None
    gc: Path | None = None
    min_mappability: float = DEFAULT_MIN_MAPPABILITY
    mode: AnalysisMode | Literal["germline", "prenatal"] = AnalysisMode.germline
    prenatal_bin_size: int = 100000
    seed: int = 42
    checksum: bool = True
    cohort_qc_action: CohortQcAction | Literal["exclude", "warn", "fail"] = (
        CohortQcAction.exclude
    )
    cohort_qc_thresholds: CohortQcThresholds | None = None

    def __post_init__(self) -> None:
        """Validate reference configuration invariants."""
        _require_pos_int(self.threads, "threads")
        if self.pca_components is not None:
            _require_pos_int(self.pca_components, "pca_components")
        _require_pos_int(self.max_batch_memory_mb, "max_batch_memory_mb")
        _require_pos_int(self.min_cohort_size, "min_cohort_size")
        _require_pos_int(self.min_sex_group_size, "min_sex_group_size")
        if self.bin_size is not None:
            _require_pos_int(self.bin_size, "bin_size")
            if self.bin_size > MAX_SCHEMA_COORD:
                raise ValueError(
                    f"bin_size {self.bin_size} exceeds uint32 bounds ({MAX_SCHEMA_COORD})"
                )
        _require_pos_int(self.prenatal_bin_size, "prenatal_bin_size")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise TypeError("seed must be an integer")
        if not (0.0 <= self.min_mappability <= 1.0):
            raise ValueError("min_mappability must be between 0.0 and 1.0")
        if self.mode not in ("germline", "prenatal"):
            raise ValueError(
                f"mode must be 'germline' or 'prenatal', got {self.mode!r}"
            )
        _require_bool(self.checksum, "checksum")
        if self.cohort_qc_action not in ("exclude", "warn", "fail"):
            raise ValueError(
                "cohort_qc_action must be 'exclude', 'warn', or 'fail', "
                f"got {self.cohort_qc_action!r}"
            )
        if self.cohort_qc_thresholds is not None and not isinstance(
            self.cohort_qc_thresholds, CohortQcThresholds
        ):
            raise TypeError(
                "cohort_qc_thresholds must be a CohortQcThresholds instance or None"
            )


@dataclass(frozen=True, slots=True)
class ReferenceGCConfig:
    """Validated runtime configuration for the ``ccnv ref-gc`` stage."""

    fasta: Path
    prefix: Path | None = None
    bin_size: int = DEFAULT_BIN_SIZE
    all_contigs: bool = False
    threads: int = 1
    checksum: bool = True

    def __post_init__(self) -> None:
        """Validate GC track generation paths and runtime options."""
        if not isinstance(self.fasta, Path):
            object.__setattr__(self, "fasta", Path(self.fasta))
        if self.prefix is not None and not isinstance(self.prefix, Path):
            object.__setattr__(self, "prefix", Path(self.prefix))
        _require_pos_int(self.bin_size, "bin_size")
        if self.bin_size > MAX_SCHEMA_COORD:
            raise ValueError(
                f"bin_size {self.bin_size} exceeds uint32 bounds ({MAX_SCHEMA_COORD})"
            )
        _require_bool(self.all_contigs, "all_contigs")
        _require_pos_int(self.threads, "threads")
        _require_bool(self.checksum, "checksum")


@dataclass(frozen=True, slots=True)
class ReferenceQCConfig:
    """Validated runtime configuration for the ``ccnv ref-qc`` stage."""

    reference: Path
    prefix: Path | None = None
    checksum: bool = True

    def __post_init__(self) -> None:
        """Validate reference QC configuration paths."""
        if not isinstance(self.reference, Path):
            object.__setattr__(self, "reference", Path(self.reference))
        if self.prefix is not None and not isinstance(self.prefix, Path):
            object.__setattr__(self, "prefix", Path(self.prefix))
        _require_bool(self.checksum, "checksum")


@dataclass(frozen=True, slots=True)
class PredictConfig:
    """Validated runtime configuration for the ``ccnv predict`` stage."""

    sample: Path
    reference: Path
    prefix: Path
    sex: SexBranch | Literal["autosomal", "female", "male"] = SexBranch.autosomal
    penalty: float = 1.0
    z_threshold: float = 5.0
    ratio_threshold: float | None = None
    min_reference_bins: int = 3
    mask_repeats: int = 3
    max_blacklist_gap: int = 2_000_000
    plot: bool = True
    vcf: bool = True
    bins_vcf: bool = False
    cytobands: Path | None = None
    genes: Path | None = None
    mappability: Path | None = None
    gc: Path | None = None
    fasta: Path | None = None
    threads: int = 1
    min_mappability: float = DEFAULT_MIN_MAPPABILITY
    mode: AnalysisMode | Literal["germline", "prenatal"] = AnalysisMode.germline
    min_fetal_fraction_warning: float = 0.04
    twins: bool = False
    checksum: bool = True
    mosaic: bool = True
    min_mosaic_fraction: float = 0.15

    def __post_init__(self) -> None:
        """Validate prediction configuration invariants."""
        _require_pos_int(self.threads, "threads")
        _require_pos_int(self.min_reference_bins, "min_reference_bins")
        _require_pos_int(self.mask_repeats, "mask_repeats")
        _require_nonneg_int(self.max_blacklist_gap, "max_blacklist_gap")
        if not (0.0 <= self.min_mappability <= 1.0):
            raise ValueError("min_mappability must be between 0.0 and 1.0")
        if self.sex not in ("autosomal", "female", "male"):
            raise ValueError(
                f"sex must be 'autosomal', 'female', or 'male', got {self.sex!r}"
            )
        if self.mode not in ("germline", "prenatal"):
            raise ValueError(
                f"mode must be 'germline' or 'prenatal', got {self.mode!r}"
            )
        if not (0.0 <= self.min_fetal_fraction_warning <= 1.0):
            raise ValueError("min_fetal_fraction_warning must be between 0.0 and 1.0")
        _require_bool(self.twins, "twins")
        _require_bool(self.checksum, "checksum")
        _require_bool(self.mosaic, "mosaic")
        if (
            isinstance(self.min_mosaic_fraction, bool)
            or not isinstance(self.min_mosaic_fraction, (int, float))
            or not math.isfinite(float(self.min_mosaic_fraction))
            or not (0.05 <= float(self.min_mosaic_fraction) <= 0.85)
        ):
            raise ValueError(
                "min_mosaic_fraction must be a finite number between 0.05 and 0.85"
            )


__all__ = [
    "DEFAULT_BIN_SIZE",
    "DEFAULT_MIN_MAPPABILITY",
    "DEFAULT_THREADS",
    "AnalysisMode",
    "CohortQcAction",
    "CohortQcThresholds",
    "ExtractConfig",
    "PredictConfig",
    "QCStage",
    "ReadFilters",
    "ReferenceConfig",
    "ReferenceGCConfig",
    "ReferenceQCConfig",
    "SexBranch",
    "available_cpu_count",
    "gc_track_path",
    "parquet_path",
    "qc_json_path",
]
