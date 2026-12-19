"""Vectorized Arrow schema, metadata, and coordinate-grid validation for ccnv."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Final, Literal, overload

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from numpy.typing import NDArray

from ccnv.models.config import ReadFilters
from ccnv.models.exceptions import SchemaError
from ccnv.models.metadata import (
    SCHEMA_VERSION,
    SUPPORTED_SCHEMA_VERSIONS,
    ArtifactKind,
    GcTrackMetadata,
    ReferenceMetadata,
    SampleMetadata,
    _schema_version_error,
    decode_metadata,
)
from ccnv.models.schemas import (
    BRANCH_AUTOSOMAL,
    BRANCH_FEMALE_SEX,
    BRANCH_MALE_SEX,
    BRANCH_PRENATAL_AUTOSOMAL,
    GC_TRACK_SCHEMA,
    KNOWN_REFERENCE_BRANCHES,
    NUM_GC_QUANTILES,
    NUM_MOTIF_GROUPS,
    NUM_PROTOTYPES_PER_BIN,
    SAMPLE_SCHEMA,
    build_reference_schema,
    canonical_dictionary_array,
    fixed_size_list_to_numpy,
    gc_track_bin_widths,
)

_GC_SLIDING_WINDOW_BP: Final[int] = 200

_COMMON_METADATA: Final[frozenset[str]] = frozenset(
    {
        "artifact_kind",
        "schema_version",
        "coordinate_system",
        "contig_lengths",
    }
)
_KIND_METADATA: Final[Mapping[ArtifactKind, frozenset[str]]] = {
    ArtifactKind.SAMPLE: frozenset(
        {
            "bin_size",
            "qc",
            "filters",
        }
    ),
    ArtifactKind.REFERENCE: frozenset(
        {
            "model",
        }
    ),
    ArtifactKind.GC_TRACK: frozenset(
        {
            "bin_size",
            "contig_order",
        }
    ),
}

__all__ = [
    "validate_gc_track_table",
    "validate_metadata",
    "validate_reference_table",
    "validate_sample_table",
    "validate_schema",
]


def _check_version_header(metadata: Mapping[str, object], kind: ArtifactKind) -> None:
    """Fail fast with SchemaVersionError or wrong artifact_kind before field checks."""
    if "schema_version" in metadata:
        version = metadata["schema_version"]
        if not isinstance(version, str) or version not in SUPPORTED_SCHEMA_VERSIONS:
            raise _schema_version_error(version)
    if "artifact_kind" in metadata and metadata["artifact_kind"] != kind.value:
        raise SchemaError(
            f"expected artifact_kind {kind.value!r}, got {metadata['artifact_kind']!r}"
        )


@overload
def validate_metadata(
    metadata: Mapping[str, object], kind: Literal[ArtifactKind.SAMPLE]
) -> SampleMetadata: ...


@overload
def validate_metadata(
    metadata: Mapping[str, object], kind: Literal[ArtifactKind.REFERENCE]
) -> ReferenceMetadata: ...


@overload
def validate_metadata(
    metadata: Mapping[str, object], kind: Literal[ArtifactKind.GC_TRACK]
) -> GcTrackMetadata: ...


@overload
def validate_metadata(
    metadata: Mapping[str, object], kind: ArtifactKind
) -> SampleMetadata | ReferenceMetadata | GcTrackMetadata: ...


def validate_metadata(
    metadata: Mapping[str, object], kind: ArtifactKind
) -> SampleMetadata | ReferenceMetadata | GcTrackMetadata:
    """Validate required envelope keys, coordinate invariants, and typed metadata."""
    _check_version_header(metadata, kind)
    required = _COMMON_METADATA | _KIND_METADATA[kind]
    missing = sorted(required - metadata.keys())
    if missing:
        raise SchemaError(f"missing {kind.value} metadata: {', '.join(missing)}")

    if kind is ArtifactKind.SAMPLE:
        filters = metadata["filters"]
        if not isinstance(filters, Mapping):
            raise SchemaError("filters must be an object")
        ReadFilters.from_dict(filters, strict=True)
        return SampleMetadata.from_dict(metadata)

    if kind is ArtifactKind.GC_TRACK:
        return GcTrackMetadata.from_dict(metadata)

    model = metadata.get("model")
    if not isinstance(model, Mapping):
        raise SchemaError("model must be an object")
    return ReferenceMetadata.from_dict(metadata)


def _expected_reference_schema(schema: pa.Schema) -> pa.Schema:
    """Resolve expected reference schema parameterized by pca_loadings list size."""
    if "pca_loadings" not in schema.names:
        raise SchemaError(f"reference fields do not match schema {SCHEMA_VERSION}")
    loadings_type = schema.field("pca_loadings").type
    if (
        not isinstance(loadings_type, pa.FixedSizeListType)
        or loadings_type.value_type != pa.float32()
    ):
        raise SchemaError(f"reference fields do not match schema {SCHEMA_VERSION}")
    return build_reference_schema(loadings_type.list_size)


def _validate_arrow_fields(
    schema: pa.Schema, expected: pa.Schema, kind: ArtifactKind
) -> None:
    """Verify exact field names, order, and Arrow types."""
    if len(schema) != len(expected) or schema.names != expected.names:
        raise SchemaError(f"{kind.value} fields do not match schema {SCHEMA_VERSION}")
    for actual_field, expected_field in zip(schema, expected, strict=True):
        if actual_field.type != expected_field.type:
            raise SchemaError(
                f"{kind.value} fields do not match schema {SCHEMA_VERSION}"
            )


def _validate_non_null_columns(table: pa.Table, expected: pa.Schema) -> None:
    """Reject null entries in non-nullable columns and inner nulls in fixed-size lists."""
    for idx, expected_field in enumerate(expected):
        col = table.column(idx)
        if not expected_field.nullable and col.null_count > 0:
            raise SchemaError(
                f"column {expected_field.name!r} contains unexpected null values"
            )
        if (
            isinstance(expected_field.type, pa.FixedSizeListType)
            and expected_field.type.list_size > 0
        ):
            non_null_rows = pc.drop_null(col) if col.null_count > 0 else col
            if pc.list_flatten(non_null_rows).null_count > 0:
                raise SchemaError(
                    f"column {expected_field.name!r} contains null list elements"
                )


def validate_schema(schema: pa.Schema, kind: ArtifactKind) -> None:
    """Validate Arrow fields and embedded file metadata."""
    metadata = decode_metadata(schema.metadata)
    _check_version_header(metadata, kind)
    if kind is ArtifactKind.SAMPLE:
        expected = SAMPLE_SCHEMA
    elif kind is ArtifactKind.GC_TRACK:
        expected = GC_TRACK_SCHEMA
    else:
        expected = _expected_reference_schema(schema)
    _validate_arrow_fields(schema, expected, kind)
    validate_metadata(metadata, kind)


def validate_gc_track_table(table: pa.Table) -> GcTrackMetadata:
    """Validate compact Schema v3.0.0 GC track table, metadata, and count bounds."""
    metadata = decode_metadata(table.schema.metadata)
    _check_version_header(metadata, ArtifactKind.GC_TRACK)
    _validate_arrow_fields(table.schema, GC_TRACK_SCHEMA, ArtifactKind.GC_TRACK)
    _validate_non_null_columns(table, GC_TRACK_SCHEMA)
    gc_meta = validate_metadata(metadata, ArtifactKind.GC_TRACK)

    expected_rows = gc_meta.expected_num_bins
    if table.num_rows != expected_rows:
        raise SchemaError(
            f"GC track row count {table.num_rows} is outside expected grid size "
            f"{expected_rows} for bin_size={gc_meta.bin_size}"
        )
    gc_bases = table.column("gc_bases").combine_chunks().to_numpy(zero_copy_only=False)
    valid_bases = (
        table.column("valid_bases").combine_chunks().to_numpy(zero_copy_only=False)
    )
    if bool(np.any(gc_bases > valid_bases)):
        raise SchemaError("GC track contains bins where gc_bases > valid_bases")
    bin_widths = gc_track_bin_widths(gc_meta)
    if bool(np.any(valid_bases > bin_widths)):
        raise SchemaError("GC track contains bins where valid_bases > bin width")
    gc_q_counts = fixed_size_list_to_numpy(
        table.column("gc_quantile_counts"), NUM_GC_QUANTILES, np.uint32
    )
    max_windows = np.maximum(
        bin_widths.astype(np.int64) - (_GC_SLIDING_WINDOW_BP - 1), 1
    ).astype(np.uint64)
    if bool(np.any(gc_q_counts.sum(axis=1, dtype=np.uint64) > max_windows)):
        raise SchemaError(
            "GC track contains bins where gc_quantile_counts total exceeds bin window count"
        )
    return gc_meta


def validate_sample_table(table: pa.Table) -> SampleMetadata:
    """Validate compact Schema v3.0.0 sample table and implicit coordinate grid."""
    metadata = decode_metadata(table.schema.metadata)
    _check_version_header(metadata, ArtifactKind.SAMPLE)
    _validate_arrow_fields(table.schema, SAMPLE_SCHEMA, ArtifactKind.SAMPLE)
    _validate_non_null_columns(table, SAMPLE_SCHEMA)
    sample_meta = validate_metadata(metadata, ArtifactKind.SAMPLE)

    expected_rows = sample_meta.expected_num_bins
    if table.num_rows != expected_rows:
        raise SchemaError(
            f"sample row count {table.num_rows} is outside expected grid size "
            f"{expected_rows} for bin_size={sample_meta.bin_size}"
        )
    if table.num_rows > 0:
        frag_gc = (
            table.column("frag_gc_sum").combine_chunks().to_numpy(zero_copy_only=False)
        )
        if not bool(np.all(np.isfinite(frag_gc))):
            raise SchemaError("sample contains non-finite values in 'frag_gc_sum'")
    motif_col = table.column("motif_groups")
    if table.num_rows > 0 and motif_col.null_count < table.num_rows:
        motif_arr = fixed_size_list_to_numpy(motif_col, NUM_MOTIF_GROUPS, np.uint32)
        endpoint_arr = (
            table.column("endpoint_count")
            .combine_chunks()
            .to_numpy(zero_copy_only=False)
            .astype(np.uint64, copy=False)
        )
        if bool(np.any(motif_arr.sum(axis=1, dtype=np.uint64) > endpoint_arr)):
            raise SchemaError(
                "sample contains bins where sum(motif_groups) exceeds endpoint_count"
            )
    return sample_meta


def _explicit_bin_size(
    metadata: Mapping[str, object], ref_meta: ReferenceMetadata
) -> int | None:
    model = metadata.get("model")
    if isinstance(model, Mapping) and model.get("bin_size") is not None:
        return ref_meta.bin_size
    return None


def _validate_reference_rows(
    table: pa.Table,
    metadata: Mapping[str, object],
    ref_meta: ReferenceMetadata,
) -> None:
    """Validate contiguous (branch, contig) runs, coordinate bounds, and bin spacing."""
    if table.num_rows == 0:
        raise SchemaError("reference table contains zero rows")

    bin_size = _explicit_bin_size(metadata, ref_meta)
    prenatal_bin_size = ref_meta.prenatal_bin_size

    branch_dict = canonical_dictionary_array(table.column("branch"), "branch")
    contig_dict = canonical_dictionary_array(table.column("contig"), "contig")
    b_vocab = [str(v) for v in branch_dict.dictionary.to_pylist()]
    c_vocab = [str(v) for v in contig_dict.dictionary.to_pylist()]

    b_codes = branch_dict.indices.to_numpy(zero_copy_only=False).astype(
        np.int32, copy=False
    )
    c_codes = contig_dict.indices.to_numpy(zero_copy_only=False).astype(
        np.int32, copy=False
    )
    starts = (
        table.column("start")
        .combine_chunks()
        .to_numpy(zero_copy_only=False)
        .astype(np.int64, copy=False)
    )
    ends = (
        table.column("end")
        .combine_chunks()
        .to_numpy(zero_copy_only=False)
        .astype(np.int64, copy=False)
    )

    target_size_by_bcode = np.zeros(len(b_vocab), dtype=np.int64)
    for b_code_raw in np.unique(b_codes):
        b_idx = int(b_code_raw)
        b_name = b_vocab[b_idx]
        if b_name not in KNOWN_REFERENCE_BRANCHES:
            raise SchemaError(
                f"unknown branch {b_name!r}; "
                f"expected one of {sorted(KNOWN_REFERENCE_BRANCHES)}"
            )
        if b_name == BRANCH_PRENATAL_AUTOSOMAL and prenatal_bin_size is None:
            raise SchemaError(
                "table contains 'prenatal_autosomal' branch but prenatal_bin_size "
                "is not specified in metadata"
            )
        ts = prenatal_bin_size if b_name == BRANCH_PRENATAL_AUTOSOMAL else bin_size
        target_size_by_bcode[b_idx] = ts if ts is not None else 0

    contig_len_by_code = np.zeros(len(c_vocab), dtype=np.int64)
    for c_code_raw in np.unique(c_codes):
        c_idx = int(c_code_raw)
        c_name = c_vocab[c_idx]
        c_len = ref_meta.contig_lengths.get(c_name)
        if c_len is None:
            raise SchemaError(f"undeclared contig {c_name!r}")
        contig_len_by_code[c_idx] = c_len

    branch_run_starts = np.concatenate(
        (np.array([0], dtype=np.int64), np.flatnonzero(b_codes[1:] != b_codes[:-1]) + 1)
    )
    if np.unique(b_codes[branch_run_starts]).size != branch_run_starts.size:
        raise SchemaError("reference branches must be stored in contiguous blocks")

    pair_codes = (b_codes.astype(np.int64) << 32) | (
        c_codes.astype(np.int64) & np.int64(0xFFFF_FFFF)
    )
    same_run = pair_codes[1:] == pair_codes[:-1]
    run_starts = np.concatenate(
        (np.array([0], dtype=np.int64), np.flatnonzero(~same_run) + 1)
    )
    if np.unique(pair_codes[run_starts]).size != run_starts.size:
        raise SchemaError(
            "non-contiguous or duplicate (branch, contig) runs in reference table"
        )

    row_contig_lens = contig_len_by_code[c_codes]
    bad_bounds = (starts < 0) | (ends <= starts) | (ends > row_contig_lens)
    if np.any(bad_bounds):
        idx = int(np.flatnonzero(bad_bounds)[0])
        c_name = c_vocab[int(c_codes[idx])]
        raise SchemaError(
            f"row {idx} interval [{int(starts[idx])}, {int(ends[idx])}) is outside "
            f"{c_name!r} length {int(row_contig_lens[idx])}"
        )

    adj_mismatch = same_run & (starts[1:] != ends[:-1])
    if np.any(adj_mismatch):
        idx = int(np.flatnonzero(adj_mismatch)[0]) + 1
        raise SchemaError(
            f"row {idx} start {int(starts[idx])} does not match previous bin end "
            f"{int(ends[idx - 1])} within (branch, contig) run"
        )

    row_ts = target_size_by_bcode[b_codes]
    has_ts = row_ts > 0
    if np.any(has_ts):
        widths = ends - starts
        is_final = ends == row_contig_lens
        safe_ts = np.where(has_ts, row_ts, 1)

        bad_nonfinal_w = has_ts & (~is_final) & (widths != row_ts)
        if np.any(bad_nonfinal_w):
            idx = int(np.flatnonzero(bad_nonfinal_w)[0])
            raise SchemaError(
                f"row {idx} bin width {int(widths[idx])} does not match {int(row_ts[idx])}"
            )

        bad_final_w = has_ts & is_final & ((widths <= 0) | (widths > row_ts))
        if np.any(bad_final_w):
            idx = int(np.flatnonzero(bad_final_w)[0])
            raise SchemaError(
                f"row {idx} final bin width {int(widths[idx])} outside expected "
                f"(0, {int(row_ts[idx])}]"
            )

        bad_align = has_ts & ((starts % safe_ts) != 0)
        if np.any(bad_align):
            idx = int(np.flatnonzero(bad_align)[0])
            raise SchemaError(
                f"row {idx} start coordinate {int(starts[idx])} is not a multiple "
                f"of expected bin size {int(row_ts[idx])}"
            )

    _validate_anchored_sex_proto_ids(table, b_codes, b_vocab)


def _validate_anchored_sex_proto_ids(
    table: pa.Table,
    b_codes: NDArray[np.int32],
    b_vocab: Sequence[str],
) -> None:
    """Verify unmasked sex-branch prototype IDs lie within autosomal prototype domain."""
    if BRANCH_AUTOSOMAL not in b_vocab:
        return
    sex_codes = [
        idx
        for idx, name in enumerate(b_vocab)
        if name in (BRANCH_FEMALE_SEX, BRANCH_MALE_SEX)
    ]
    if not sex_codes:
        return
    auto_code = b_vocab.index(BRANCH_AUTOSOMAL)
    masked = (
        table.column("masked")
        .combine_chunks()
        .to_numpy(zero_copy_only=False)
        .astype(np.bool_, copy=False)
    )
    auto_unmasked = (b_codes == auto_code) & (~masked)
    if not bool(np.any(auto_unmasked)):
        return
    sex_mask = b_codes == sex_codes[0]
    for code in sex_codes[1:]:
        sex_mask |= b_codes == code
    sex_unmasked = sex_mask & (~masked)
    if not bool(np.any(sex_unmasked)):
        return

    pids = fixed_size_list_to_numpy(
        table.column("proto_ids"), NUM_PROTOTYPES_PER_BIN, np.uint16
    )
    pweights = fixed_size_list_to_numpy(
        table.column("proto_weights"), NUM_PROTOTYPES_PER_BIN, np.float16
    )
    auto_pw = pweights[auto_unmasked]
    auto_active = auto_pw > np.float16(0.0)
    if not bool(np.any(auto_active)):
        return
    auto_max_pid = int(np.max(pids[auto_unmasked][auto_active]))
    sex_pids = pids[sex_unmasked]
    sex_active = pweights[sex_unmasked] > np.float16(0.0)
    bad_slots = sex_active & (sex_pids > auto_max_pid)
    bad_rows = np.any(bad_slots, axis=1)
    if bool(np.any(bad_rows)):
        bad_pos = int(np.flatnonzero(bad_rows)[0])
        row_idx = int(np.flatnonzero(sex_unmasked)[bad_pos])
        bad_pid = int(np.max(sex_pids[bad_pos][bad_slots[bad_pos]]))
        b_name = b_vocab[int(b_codes[row_idx])]
        raise SchemaError(
            f"row {row_idx} ({b_name!r}) proto_id {bad_pid} exceeds autosomal "
            f"prototype domain [0, {auto_max_pid}]"
        )


def validate_reference_table(
    table: pa.Table,
    *,
    check_rows: bool = True,
) -> ReferenceMetadata:
    """Validate Schema v3.0.0 reference table, metadata, and optional row intervals."""
    metadata = decode_metadata(table.schema.metadata)
    _check_version_header(metadata, ArtifactKind.REFERENCE)
    expected = _expected_reference_schema(table.schema)
    _validate_arrow_fields(table.schema, expected, ArtifactKind.REFERENCE)
    _validate_non_null_columns(table, expected)
    ref_meta = validate_metadata(metadata, ArtifactKind.REFERENCE)
    if table.num_rows > 0:
        mapq = (
            table.column("ref_mean_mapq")
            .combine_chunks()
            .to_numpy(zero_copy_only=False)
        )
        valid_mapq = (mapq == np.float32(-1.0)) | (
            np.isfinite(mapq) & (mapq >= np.float32(0.0)) & (mapq <= np.float32(255.0))
        )
        if not bool(np.all(valid_mapq)):
            idx = int(np.flatnonzero(~valid_mapq)[0])
            raise SchemaError(
                f"row {idx} ref_mean_mapq {float(mapq[idx])!r} must be -1.0 or "
                "finite within [0.0, 255.0]"
            )
    if check_rows:
        _validate_reference_rows(table, metadata, ref_meta)
    return ref_meta
