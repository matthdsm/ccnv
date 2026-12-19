"""Typed metadata containers and JSON codec for ccnv sample, reference, and GC track artifacts."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from enum import StrEnum
from typing import Final

import pyarrow as pa

from ccnv.models.config import DEFAULT_BIN_SIZE, DEFAULT_MIN_MAPPABILITY, AnalysisMode
from ccnv.models.domain import MAX_SCHEMA_CONTIGS, MAX_SCHEMA_COORD
from ccnv.models.exceptions import SchemaError, SchemaVersionError
from ccnv.models.prenatal_meta import (
    PRENATAL_METADATA_KEY,
    PrenatalModelMetadata,
    _as_float,
    _as_int,
    _is_pos_int,
    _opt_float,
    _opt_int,
    _reject_json_constant,
    _req_bool,
    _req_float,
    _req_int,
    _req_int_list,
)

SCHEMA_VERSION: Final[str] = "3.0.0"
SUPPORTED_SCHEMA_VERSIONS: Final[frozenset[str]] = frozenset({"3.0.0"})
COORDINATE_SYSTEM: Final[str] = "0-based-half-open"
METADATA_PREFIX: Final[str] = "ccnv."

FRAGMENTOMICS_METADATA_KEY: Final[bytes] = b"ccnv.fragmentomics"


class ArtifactKind(StrEnum):
    """Discriminator for persisted ``.ccnv`` Parquet artifact tables."""

    SAMPLE = "sample"
    REFERENCE = "reference"
    GC_TRACK = "gc_track"


__all__ = [
    "COORDINATE_SYSTEM",
    "FRAGMENTOMICS_METADATA_KEY",
    "MAX_SCHEMA_CONTIGS",
    "MAX_SCHEMA_COORD",
    "METADATA_PREFIX",
    "PRENATAL_METADATA_KEY",
    "SCHEMA_VERSION",
    "SUPPORTED_SCHEMA_VERSIONS",
    "ArtifactKind",
    "FragmentomicsMetadata",
    "GcTrackMetadata",
    "PrenatalModelMetadata",
    "ReferenceMetadata",
    "SampleMetadata",
    "decode_metadata",
    "encode_metadata",
]


def _opt_str(data: Mapping[str, object], key: str) -> str | None:
    raw = data.get(key)
    return None if raw is None else str(raw)


def _as_str_tuple(raw: object, name: str) -> tuple[str, ...]:
    if not isinstance(raw, (list, tuple)) or any(not isinstance(x, str) for x in raw):
        raise TypeError(f"{name} must be a sequence of strings, got {raw!r}")
    return tuple(raw)


def _opt_str_tuple(data: Mapping[str, object], key: str) -> tuple[str, ...]:
    raw = data.get(key)
    return () if raw is None else _as_str_tuple(raw, key)


def _opt_nullable_str_tuple(
    data: Mapping[str, object], key: str
) -> tuple[str, ...] | None:
    raw = data.get(key)
    return None if raw is None else _as_str_tuple(raw, key)


def _opt_obj_dict(data: Mapping[str, object], key: str) -> dict[str, object]:
    raw = data.get(key)
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise TypeError(f"{key} must be a mapping, got {raw!r}")
    return {str(k): v for k, v in raw.items()}


def _opt_nullable_obj_dict(
    data: Mapping[str, object], key: str
) -> dict[str, object] | None:
    return None if data.get(key) is None else _opt_obj_dict(data, key)


def _schema_pos_int(val: object, name: str) -> None:
    if not _is_pos_int(val):
        raise SchemaError(f"{name} must be a positive integer, got {val!r}")


def _schema_nonneg_int(val: object, name: str) -> None:
    if not isinstance(val, int) or isinstance(val, bool) or val < 0:
        raise SchemaError(f"{name} must be a non-negative integer, got {val!r}")


def _validate_contig_lengths(contig_lengths: object) -> None:
    if not isinstance(contig_lengths, Mapping) or not contig_lengths:
        raise SchemaError("contig_lengths must be a non-empty object")
    if any(
        not isinstance(k, str) or not k or not _is_pos_int(v)
        for k, v in contig_lengths.items()
    ):
        raise SchemaError(
            "contig_lengths must map non-empty names to positive integers"
        )
    if len(contig_lengths) > MAX_SCHEMA_CONTIGS:
        raise SchemaError(
            f"contig count {len(contig_lengths)} exceeds int16 dictionary bounds ({MAX_SCHEMA_CONTIGS})"
        )
    for k, v in contig_lengths.items():
        if isinstance(v, int) and v > MAX_SCHEMA_COORD:
            raise SchemaError(
                f"contig {k!r} length {v} exceeds uint32 bounds ({MAX_SCHEMA_COORD})"
            )


def _schema_version_error(version: object) -> SchemaVersionError:
    base = f"unsupported schema version {version!r}; expected {SCHEMA_VERSION!r}"
    if version == "2.0.0":
        return SchemaVersionError(
            f"{base}. Schema 2.0.0 artifacts are incompatible with ccnv 2.0.0 "
            "(Schema 3.0.0); regenerate inputs from raw BAM/CRAM/FASTA via "
            "`ccnv extract`, `ccnv ref-gc`, and `ccnv reference`"
        )
    return SchemaVersionError(base)


def encode_metadata(values: Mapping[str, object]) -> dict[bytes, bytes]:
    """Encode namespaced metadata values as deterministic RFC-8259 JSON."""
    encoded: dict[bytes, bytes] = {}
    for key, value in values.items():
        try:
            payload = json.dumps(
                value, sort_keys=True, separators=(",", ":"), allow_nan=False
            ).encode()
        except (TypeError, ValueError) as error:
            raise SchemaError(f"invalid metadata value for {key!r}: {error}") from error
        encoded[f"{METADATA_PREFIX}{key}".encode()] = payload
    return encoded


def decode_metadata(metadata: Mapping[bytes, bytes] | None) -> dict[str, object]:
    """Decode ccnv metadata and reject malformed or non-finite JSON."""
    if metadata is None:
        return {}
    decoded: dict[str, object] = {}
    prefix = METADATA_PREFIX.encode()
    for raw_key, raw_value in metadata.items():
        if not raw_key.startswith(prefix):
            continue
        try:
            key = raw_key[len(prefix) :].decode("utf-8")
        except UnicodeDecodeError as error:
            raise SchemaError(f"invalid metadata key {raw_key!r}") from error
        try:
            decoded[key] = json.loads(raw_value, parse_constant=_reject_json_constant)
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as error:
            raise SchemaError(f"invalid metadata value for {key!r}") from error
    return decoded


@dataclass(frozen=True, slots=True)
class FragmentomicsMetadata:
    """Sample-level multi-modal fragmentomic metrics serialized under ccnv.fragmentomics."""

    paired_end: bool
    total_paired_fragments: int
    chromatosome_mode_bp: float
    core_shoulder_bp: float
    sizing_shift_bp: float
    self_referenced_peak_ratio: float
    dinucleosome_fraction: float
    high_mw_fraction: float
    helical_10bp_amplitude: float
    helical_10bp_phase: float
    motif_diversity_score: float
    hist_autosomal: list[int]
    hist_chry: list[int]
    hist_chrx: list[int]
    end_motif_counts: list[int]

    def __post_init__(self) -> None:
        """Validate fragmentomics vector dimensions."""
        for attr, expected in (
            ("hist_autosomal", 571),
            ("hist_chry", 571),
            ("hist_chrx", 571),
            ("end_motif_counts", 256),
        ):
            actual = len(getattr(self, attr))
            if actual != expected:
                raise ValueError(
                    f"{attr} must contain {expected} elements, got {actual}"
                )

    @property
    def ultra_hmw_fraction(self) -> float:
        """Fraction of paired autosomal fragments in the ultra-HMW (380, 600] bp tail."""
        return float(sum(self.hist_autosomal[351:])) / float(
            max(self.total_paired_fragments, 1)
        )

    def to_dict(self) -> dict[str, object]:
        """Convert fragmentomics metadata container to a JSON-serializable dictionary."""
        return {
            "paired_end": bool(self.paired_end),
            "total_paired_fragments": int(self.total_paired_fragments),
            "chromatosome_mode_bp": float(self.chromatosome_mode_bp),
            "core_shoulder_bp": float(self.core_shoulder_bp),
            "sizing_shift_bp": float(self.sizing_shift_bp),
            "self_referenced_peak_ratio": float(self.self_referenced_peak_ratio),
            "dinucleosome_fraction": float(self.dinucleosome_fraction),
            "high_mw_fraction": float(self.high_mw_fraction),
            "helical_10bp_amplitude": float(self.helical_10bp_amplitude),
            "helical_10bp_phase": float(self.helical_10bp_phase),
            "motif_diversity_score": float(self.motif_diversity_score),
            "hist_autosomal": [int(x) for x in self.hist_autosomal],
            "hist_chry": [int(x) for x in self.hist_chry],
            "hist_chrx": [int(x) for x in self.hist_chrx],
            "end_motif_counts": [int(x) for x in self.end_motif_counts],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> FragmentomicsMetadata:
        """Construct FragmentomicsMetadata from a decoded JSON dictionary."""
        return cls(
            paired_end=_req_bool(data, "paired_end"),
            total_paired_fragments=_req_int(data, "total_paired_fragments"),
            chromatosome_mode_bp=_req_float(data, "chromatosome_mode_bp"),
            core_shoulder_bp=_req_float(data, "core_shoulder_bp"),
            sizing_shift_bp=_req_float(data, "sizing_shift_bp"),
            self_referenced_peak_ratio=_req_float(data, "self_referenced_peak_ratio"),
            dinucleosome_fraction=_req_float(data, "dinucleosome_fraction"),
            high_mw_fraction=_req_float(data, "high_mw_fraction"),
            helical_10bp_amplitude=_req_float(data, "helical_10bp_amplitude"),
            helical_10bp_phase=_req_float(data, "helical_10bp_phase"),
            motif_diversity_score=_req_float(data, "motif_diversity_score"),
            hist_autosomal=_req_int_list(data, "hist_autosomal"),
            hist_chry=_req_int_list(data, "hist_chry"),
            hist_chrx=_req_int_list(data, "hist_chrx"),
            end_motif_counts=_req_int_list(data, "end_motif_counts"),
        )


def _check_envelope_invariants(
    schema_version: object, coordinate_system: object
) -> None:
    if (
        not isinstance(schema_version, str)
        or schema_version not in SUPPORTED_SCHEMA_VERSIONS
    ):
        raise _schema_version_error(schema_version)
    if not isinstance(coordinate_system, str) or coordinate_system != COORDINATE_SYSTEM:
        raise SchemaError(f"coordinates must be {COORDINATE_SYSTEM}")


def _parse_schema_version(data: Mapping[str, object]) -> str:
    version = data.get("schema_version", SCHEMA_VERSION)
    if not isinstance(version, str) or version not in SUPPORTED_SCHEMA_VERSIONS:
        raise _schema_version_error(version)
    return version


def _parse_coordinate_system(data: Mapping[str, object]) -> str:
    coord = data.get("coordinate_system", COORDINATE_SYSTEM)
    if not isinstance(coord, str) or coord != COORDINATE_SYSTEM:
        raise SchemaError(f"coordinates must be {COORDINATE_SYSTEM}")
    return coord


def _parse_contig_lengths(raw_lengths: object) -> dict[str, int]:
    _validate_contig_lengths(raw_lengths)
    if not isinstance(raw_lengths, Mapping):
        raise SchemaError("contig_lengths must be a non-empty object")
    return {
        k: int(v)
        for k, v in raw_lengths.items()
        if isinstance(k, str) and isinstance(v, int)
    }


def _validate_contig_order(
    contig_order: object, contig_lengths: Mapping[str, int]
) -> None:
    if not isinstance(contig_order, tuple) or any(
        not isinstance(c, str) or not c for c in contig_order
    ):
        raise SchemaError("contig_order must be a tuple of non-empty contig names")
    if len(contig_order) != len(contig_lengths) or set(contig_order) != set(
        contig_lengths.keys()
    ):
        raise SchemaError("contig_order does not match contig_lengths keys")


def _expected_grid_bins(
    contig_order: tuple[str, ...],
    contig_lengths: Mapping[str, int],
    bin_size: int,
) -> int:
    return sum((contig_lengths[c] + bin_size - 1) // bin_size for c in contig_order)


def _parse_grid_envelope(
    data: Mapping[str, object],
    *,
    require_contig_order: bool = False,
) -> tuple[str, str, dict[str, int], tuple[str, ...], int]:
    schema_version = _parse_schema_version(data)
    coordinate_system = _parse_coordinate_system(data)
    contig_lengths = _parse_contig_lengths(data.get("contig_lengths"))
    raw_order = data.get("contig_order")
    if raw_order is None:
        if require_contig_order:
            raise SchemaError("missing required contig_order metadata")
        contig_order = tuple(contig_lengths.keys())
    else:
        contig_order = _as_str_tuple(raw_order, "contig_order")
    return (
        schema_version,
        coordinate_system,
        contig_lengths,
        contig_order,
        _req_int(data, "bin_size"),
    )


@dataclass(frozen=True, slots=True)
class GcTrackMetadata:
    """Strongly-typed metadata container for Schema v3.0.0 pre-parsed GC track artifacts."""

    bin_size: int
    contig_lengths: dict[str, int]
    contig_order: tuple[str, ...]
    schema_version: str = SCHEMA_VERSION
    coordinate_system: str = COORDINATE_SYSTEM

    def __post_init__(self) -> None:
        """Validate GC track metadata invariants."""
        _check_envelope_invariants(self.schema_version, self.coordinate_system)
        _schema_pos_int(self.bin_size, "bin_size")
        if self.bin_size > MAX_SCHEMA_COORD:
            raise SchemaError(
                f"bin_size {self.bin_size} exceeds uint32 bounds ({MAX_SCHEMA_COORD})"
            )
        _validate_contig_lengths(self.contig_lengths)
        _validate_contig_order(self.contig_order, self.contig_lengths)

    @property
    def expected_num_bins(self) -> int:
        """Total row count implied by contig_order, contig_lengths, and bin_size."""
        return _expected_grid_bins(
            self.contig_order, self.contig_lengths, self.bin_size
        )

    def to_metadata(self) -> dict[str, object]:
        """Convert GC track metadata to a dictionary for Arrow table persistence."""
        return {
            "artifact_kind": ArtifactKind.GC_TRACK.value,
            "schema_version": self.schema_version,
            "coordinate_system": self.coordinate_system,
            "contig_lengths": dict(self.contig_lengths),
            "contig_order": list(self.contig_order),
            "bin_size": int(self.bin_size),
        }

    def build_arrow_metadata(self) -> dict[bytes, bytes]:
        """Build Arrow metadata mapping containing GC track metadata."""
        return encode_metadata(self.to_metadata())

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> GcTrackMetadata:
        """Construct GC track metadata from a decoded Arrow metadata dictionary."""
        try:
            (
                schema_version,
                coordinate_system,
                contig_lengths,
                contig_order,
                bin_size,
            ) = _parse_grid_envelope(data, require_contig_order=True)
            return cls(
                bin_size=bin_size,
                contig_lengths=contig_lengths,
                contig_order=contig_order,
                schema_version=schema_version,
                coordinate_system=coordinate_system,
            )
        except (SchemaError, SchemaVersionError):
            raise
        except (KeyError, TypeError, ValueError) as err:
            raise SchemaError(f"invalid GC track metadata: {err}") from err

    @classmethod
    def from_schema(cls, schema: pa.Schema) -> GcTrackMetadata:
        """Construct GC track metadata from an Arrow Schema."""
        return cls.from_dict(decode_metadata(schema.metadata))

    @classmethod
    def from_table(cls, table: pa.Table) -> GcTrackMetadata:
        """Construct GC track metadata from an Arrow Table."""
        return cls.from_schema(table.schema)


@dataclass(frozen=True, slots=True)
class SampleMetadata:
    """Strongly-typed metadata container for Schema v3.0.0 sample sketch artifacts."""

    bin_size: int
    contig_lengths: dict[str, int]
    contig_order: tuple[str, ...]
    qc: dict[str, object]
    filters: dict[str, object]
    schema_version: str = SCHEMA_VERSION
    coordinate_system: str = COORDINATE_SYSTEM
    fragmentomics: FragmentomicsMetadata | None = None

    def __post_init__(self) -> None:
        """Validate sample metadata invariants."""
        _check_envelope_invariants(self.schema_version, self.coordinate_system)
        _schema_pos_int(self.bin_size, "bin_size")
        _validate_contig_lengths(self.contig_lengths)
        _validate_contig_order(self.contig_order, self.contig_lengths)
        for attr in ("qc", "filters"):
            if not isinstance(getattr(self, attr), Mapping):
                raise SchemaError(f"{attr} must be a mapping")
        if self.fragmentomics is not None and not isinstance(
            self.fragmentomics, FragmentomicsMetadata
        ):
            raise SchemaError("fragmentomics must be a FragmentomicsMetadata instance")

    @property
    def paired_end(self) -> bool:
        """Whether paired-end fragments were detected during sample extraction."""
        return (
            self.fragmentomics.paired_end if self.fragmentomics is not None else False
        )

    @property
    def expected_num_bins(self) -> int:
        """Total row count implied by contig_order, contig_lengths, and bin_size."""
        return _expected_grid_bins(
            self.contig_order, self.contig_lengths, self.bin_size
        )

    def to_metadata(self) -> dict[str, object]:
        """Convert sample metadata to a dictionary for Arrow table persistence."""
        values: dict[str, object] = {
            "artifact_kind": ArtifactKind.SAMPLE.value,
            "schema_version": self.schema_version,
            "coordinate_system": self.coordinate_system,
            "contig_lengths": dict(self.contig_lengths),
            "contig_order": list(self.contig_order),
            "bin_size": int(self.bin_size),
            "qc": dict(self.qc),
            "filters": dict(self.filters),
        }
        if self.fragmentomics is not None:
            values["fragmentomics"] = self.fragmentomics.to_dict()
        return values

    def build_arrow_metadata(self) -> dict[bytes, bytes]:
        """Build Arrow metadata mapping containing sample metadata."""
        return encode_metadata(self.to_metadata())

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> SampleMetadata:
        """Construct sample metadata from a decoded Arrow metadata dictionary."""
        try:
            (
                schema_version,
                coordinate_system,
                contig_lengths,
                contig_order,
                bin_size,
            ) = _parse_grid_envelope(data)
            frag_obj = data.get("fragmentomics")
            frag_meta: FragmentomicsMetadata | None = None
            if frag_obj is not None:
                if not isinstance(frag_obj, Mapping):
                    raise SchemaError("ccnv.fragmentomics metadata must be an object")
                frag_meta = FragmentomicsMetadata.from_dict(frag_obj)

            return cls(
                bin_size=bin_size,
                contig_lengths=contig_lengths,
                contig_order=contig_order,
                qc=_opt_obj_dict(data, "qc"),
                filters=_opt_obj_dict(data, "filters"),
                schema_version=schema_version,
                coordinate_system=coordinate_system,
                fragmentomics=frag_meta,
            )
        except (SchemaError, SchemaVersionError):
            raise
        except (KeyError, TypeError, ValueError) as err:
            raise SchemaError(f"invalid sample metadata: {err}") from err

    @classmethod
    def from_schema(cls, schema: pa.Schema) -> SampleMetadata:
        """Construct sample metadata from an Arrow Schema."""
        return cls.from_dict(decode_metadata(schema.metadata))

    @classmethod
    def from_table(cls, table: pa.Table) -> SampleMetadata:
        """Construct sample metadata from an Arrow Table."""
        return cls.from_schema(table.schema)


_REF_TOP_KEYS: Final[frozenset[str]] = frozenset(
    {
        "contig_lengths",
        "schema_version",
        "coordinate_system",
        "prenatal",
    }
)


@dataclass(frozen=True, slots=True)
class ReferenceMetadata:
    """Strongly-typed metadata container for ccnv reference artifacts."""

    bin_size: int
    contig_lengths: dict[str, int]
    branches: tuple[str, ...]
    autosomal_contigs: tuple[str, ...] = ()
    sex_contigs: tuple[str, ...] = ()
    pca_components: int = 0
    mode: AnalysisMode = AnalysisMode.germline
    prenatal_bin_size: int | None = None
    sample_count: int = 0
    sex_signal_contig: str | None = None
    sex_cutoff: float | None = None
    sex_source: str | None = None
    sample_sexes: tuple[str, ...] | None = None
    sex_inference: dict[str, object] | None = None
    max_batch_memory_mb: int = 256
    flat: bool = False
    gc_corrected: bool = False
    mappability_corrected: bool = False
    fragmentomics_corrected: bool = False
    min_mappability: float = DEFAULT_MIN_MAPPABILITY
    branch_pca_ranks: dict[str, int] | None = None
    filters: dict[str, object] | None = None
    cohort_qc: dict[str, object] | None = None
    branch_sys_var_log2: dict[str, float] = field(default_factory=dict)
    repeat_mask_summary: dict[str, int] | None = None
    schema_version: str = SCHEMA_VERSION
    coordinate_system: str = COORDINATE_SYSTEM
    prenatal: PrenatalModelMetadata | None = None

    def __post_init__(self) -> None:
        """Validate reference metadata configuration and contig lengths."""
        _check_envelope_invariants(self.schema_version, self.coordinate_system)
        _schema_pos_int(self.bin_size, "bin_size")
        if self.prenatal_bin_size is not None:
            _schema_pos_int(self.prenatal_bin_size, "prenatal_bin_size")
        _schema_nonneg_int(self.pca_components, "pca_components")
        _schema_nonneg_int(self.sample_count, "sample_count")
        _schema_pos_int(self.max_batch_memory_mb, "max_batch_memory_mb")
        if self.branch_pca_ranks is not None:
            for b_name, b_rank in self.branch_pca_ranks.items():
                _schema_nonneg_int(b_rank, f"branch_pca_ranks[{b_name!r}]")
        if not isinstance(self.branch_sys_var_log2, Mapping):
            raise SchemaError("branch_sys_var_log2 must be a mapping")
        for b_name, sys_var in self.branch_sys_var_log2.items():
            if not isinstance(b_name, str) or not b_name:
                raise SchemaError("branch_sys_var_log2 keys must be non-empty strings")
            if (
                isinstance(sys_var, bool)
                or not isinstance(sys_var, (int, float))
                or not math.isfinite(float(sys_var))
                or float(sys_var) < 0.0
            ):
                raise SchemaError(
                    f"branch_sys_var_log2[{b_name!r}] must be a finite non-negative "
                    f"float, got {sys_var!r}"
                )
        if self.repeat_mask_summary is not None:
            if not isinstance(self.repeat_mask_summary, Mapping):
                raise SchemaError("repeat_mask_summary must be a mapping or None")
            for k_name, m_count in self.repeat_mask_summary.items():
                if not isinstance(k_name, str) or not k_name:
                    raise SchemaError(
                        "repeat_mask_summary keys must be non-empty strings"
                    )
                _schema_nonneg_int(m_count, f"repeat_mask_summary[{k_name!r}]")
        if not (0.0 <= self.min_mappability <= 1.0):
            raise SchemaError(
                f"min_mappability must be within [0.0, 1.0], got {self.min_mappability!r}"
            )
        if self.mode not in ("germline", "prenatal"):
            raise SchemaError(
                f"mode must be 'germline' or 'prenatal', got {self.mode!r}"
            )
        _validate_contig_lengths(self.contig_lengths)
        if (
            self.prenatal_bin_size is not None
            and self.prenatal is not None
            and self.prenatal_bin_size != self.prenatal.prenatal_bin_size
        ):
            raise SchemaError(
                f"prenatal_bin_size ({self.prenatal_bin_size}) must match "
                f"prenatal.prenatal_bin_size ({self.prenatal.prenatal_bin_size})"
            )

    def to_metadata(self) -> dict[str, object]:
        """Convert reference metadata to a dictionary for Arrow table persistence."""
        model: dict[str, object] = {}
        for f in fields(self):
            if f.name in _REF_TOP_KEYS:
                continue
            val = getattr(self, f.name)
            if (
                f.name in ("prenatal_bin_size", "cohort_qc", "repeat_mask_summary")
                and val is None
            ):
                continue
            if f.name == "mode":
                model[f.name] = str(val)
            elif f.name == "branch_sys_var_log2":
                model[f.name] = {str(k): float(v) for k, v in val.items()}
            elif f.name == "repeat_mask_summary":
                model[f.name] = {str(k): int(v) for k, v in val.items()}
            else:
                model[f.name] = list(val) if isinstance(val, tuple) else val
        values: dict[str, object] = {
            "model": model,
        }
        if self.prenatal is not None:
            values["prenatal"] = self.prenatal.to_dict()
        return values

    def build_arrow_metadata(self) -> dict[bytes, bytes]:
        """Build Arrow metadata mapping containing reference metadata."""
        return encode_metadata(
            {
                "artifact_kind": ArtifactKind.REFERENCE.value,
                "schema_version": self.schema_version,
                "coordinate_system": self.coordinate_system,
                "contig_lengths": dict(self.contig_lengths),
                **self.to_metadata(),
            }
        )

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> ReferenceMetadata:
        """Construct reference metadata from a decoded metadata dictionary."""
        try:
            schema_version = _parse_schema_version(data)
            coordinate_system = _parse_coordinate_system(data)
            model = _opt_obj_dict(data, "model")
            contig_lengths = _parse_contig_lengths(data.get("contig_lengths"))
            prenatal_obj = data.get("prenatal")
            if prenatal_obj is not None and not isinstance(prenatal_obj, Mapping):
                raise SchemaError("ccnv.prenatal metadata must be an object")
            prenatal_meta = (
                PrenatalModelMetadata.from_dict(prenatal_obj)
                if prenatal_obj is not None
                else None
            )
            raw_mode = model.get("mode", "germline")
            if not isinstance(raw_mode, str) or raw_mode not in (
                "germline",
                "prenatal",
            ):
                raise SchemaError(
                    f"model.mode must be 'germline' or 'prenatal', got {raw_mode!r}"
                )
            prenatal_bs = _opt_int(model, "prenatal_bin_size")
            if prenatal_bs is None and prenatal_meta is not None:
                prenatal_bs = prenatal_meta.prenatal_bin_size

            raw_ranks = model.get("branch_pca_ranks")
            branch_pca_ranks: dict[str, int] | None = None
            if raw_ranks is not None:
                if not isinstance(raw_ranks, Mapping) or any(
                    not isinstance(k, str) or not k for k in raw_ranks
                ):
                    raise TypeError("branch_pca_ranks must map non-empty names to ints")
                branch_pca_ranks = {
                    k: _as_int(v, "branch_pca_rank")
                    for k, v in raw_ranks.items()
                    if isinstance(k, str)
                }
            raw_sys_var = model.get("branch_sys_var_log2")
            branch_sys_var_log2: dict[str, float] = {}
            if raw_sys_var is not None:
                if not isinstance(raw_sys_var, Mapping) or any(
                    not isinstance(k, str) or not k for k in raw_sys_var
                ):
                    raise TypeError(
                        "branch_sys_var_log2 must map non-empty names to floats"
                    )
                branch_sys_var_log2 = {
                    k: _as_float(v, f"branch_sys_var_log2[{k!r}]", finite=True)
                    for k, v in raw_sys_var.items()
                    if isinstance(k, str)
                }

            raw_repeat_summary = model.get("repeat_mask_summary")
            repeat_mask_summary: dict[str, int] | None = None
            if raw_repeat_summary is not None:
                if not isinstance(raw_repeat_summary, Mapping) or any(
                    not isinstance(k, str) or not k for k in raw_repeat_summary
                ):
                    raise TypeError(
                        "repeat_mask_summary must map non-empty names to ints"
                    )
                repeat_mask_summary = {
                    k: _as_int(v, f"repeat_mask_summary[{k!r}]")
                    for k, v in raw_repeat_summary.items()
                    if isinstance(k, str)
                }
            return cls(
                bin_size=_req_int(model, "bin_size", DEFAULT_BIN_SIZE),
                contig_lengths=contig_lengths,
                branches=_opt_str_tuple(model, "branches"),
                autosomal_contigs=_opt_str_tuple(model, "autosomal_contigs"),
                sex_contigs=_opt_str_tuple(model, "sex_contigs"),
                pca_components=_req_int(model, "pca_components", 0),
                mode=AnalysisMode(raw_mode),
                prenatal_bin_size=prenatal_bs,
                sample_count=_req_int(model, "sample_count", 0),
                sex_signal_contig=_opt_str(model, "sex_signal_contig"),
                sex_cutoff=_opt_float(model, "sex_cutoff"),
                sex_source=_opt_str(model, "sex_source"),
                sample_sexes=_opt_nullable_str_tuple(model, "sample_sexes"),
                sex_inference=_opt_nullable_obj_dict(model, "sex_inference"),
                max_batch_memory_mb=_req_int(model, "max_batch_memory_mb", 256),
                flat=_req_bool(model, "flat", False),
                gc_corrected=_req_bool(model, "gc_corrected", False),
                mappability_corrected=_req_bool(model, "mappability_corrected", False),
                fragmentomics_corrected=_req_bool(
                    model, "fragmentomics_corrected", False
                ),
                min_mappability=_req_float(
                    model, "min_mappability", DEFAULT_MIN_MAPPABILITY
                ),
                branch_pca_ranks=branch_pca_ranks,
                filters=_opt_nullable_obj_dict(model, "filters"),
                cohort_qc=_opt_nullable_obj_dict(model, "cohort_qc"),
                branch_sys_var_log2=branch_sys_var_log2,
                repeat_mask_summary=repeat_mask_summary,
                schema_version=schema_version,
                coordinate_system=coordinate_system,
                prenatal=prenatal_meta,
            )
        except (SchemaError, SchemaVersionError):
            raise
        except (KeyError, TypeError, ValueError) as err:
            raise SchemaError(f"invalid reference metadata: {err}") from err

    @classmethod
    def from_schema(cls, schema: pa.Schema) -> ReferenceMetadata:
        """Construct reference metadata from an Arrow Schema."""
        return cls.from_dict(decode_metadata(schema.metadata))

    @classmethod
    def from_table(cls, table: pa.Table) -> ReferenceMetadata:
        """Construct reference metadata from an Arrow Table."""
        return cls.from_schema(table.schema)
