"""Arrow Parquet table reading, writing, and contract validation for ccnv."""

from __future__ import annotations

import os
import uuid
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from numpy.typing import NDArray

from ccnv.models import (
    NUM_FRAG_BANDS,
    NUM_MOTIF_GROUPS,
    ArtifactKind,
    GcTrackMetadata,
    ReferenceMetadata,
    SampleBuffers,
    SampleMetadata,
    SchemaError,
    canonical_dictionary_array,
    decode_metadata,
    validate_gc_track_table,
    validate_metadata,
    validate_reference_table,
    validate_sample_table,
    validate_schema,
)

__all__ = [
    "filter_reference_branches",
    "read_gc_track_parquet",
    "read_pruned_cohort_sample",
    "read_reference_parquet",
    "read_sample_buffers",
    "write_gc_track_parquet",
    "write_reference_parquet",
    "write_sample_parquet",
    "write_text_atomic",
]


@contextmanager
def _atomic_tmp_path(path: Path | str) -> Iterator[tuple[Path, Path]]:
    out_path = Path(path).expanduser()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(
        f".{out_path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
    )
    try:
        yield tmp_path, out_path
        os.replace(tmp_path, out_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def read_gc_track_parquet(path: Path | str) -> tuple[pa.Table, GcTrackMetadata]:
    """Read and validate a Schema v3.0.0 pre-parsed GC track Parquet artifact."""
    pf = pq.ParquetFile(Path(path).expanduser())
    validate_schema(pf.schema_arrow, ArtifactKind.GC_TRACK)
    table = pf.read()
    meta = validate_gc_track_table(table)
    return table, meta


def _write_zstd_parquet_atomic(
    table: pa.Table,
    path: Path | str,
    *,
    compression_level: int = 3,
) -> Path:
    with _atomic_tmp_path(path) as (tmp_path, out_path):
        pq.write_table(
            table,
            tmp_path,
            compression="zstd",
            compression_level=compression_level,
        )
    return out_path


def write_gc_track_parquet(
    table: pa.Table,
    path: Path | str,
    *,
    compression_level: int = 3,
) -> Path:
    """Validate GC track table contract and atomically persist as a zstd-compressed Parquet table."""
    validate_gc_track_table(table)
    return _write_zstd_parquet_atomic(table, path, compression_level=compression_level)


def read_sample_buffers(path: Path | str) -> SampleBuffers:
    """Read and validate a sample Parquet artifact directly into SampleBuffers."""
    pf = pq.ParquetFile(Path(path).expanduser())
    validate_schema(pf.schema_arrow, ArtifactKind.SAMPLE)
    return SampleBuffers.from_table(pf.read(), validate=True)


_PRUNED_COHORT_SAMPLE_COLS: tuple[str, str, str, str, str] = (
    "count",
    "paired_count",
    "frag_len_sum",
    "endpoint_count",
    "mapq_sum",
)

_NON_NULLABLE_SAMPLE_COLS: tuple[str, ...] = (
    "count",
    "paired_count",
    "frag_len_sum",
    "short_frag_count",
    "endpoint_count",
    "frag_gc_sum",
    "mapq_sum",
)


def _check_nullable_fixed_list_rg(
    col_meta: pq.ColumnChunkMetaData,
    n_rg: int,
    col_name: str,
    list_width: int,
) -> bool | None:
    stats = col_meta.statistics if col_meta.is_stats_set else None
    if stats is not None and stats.has_null_count:
        non_null_rows = (int(col_meta.num_values) - n_rg) // (list_width - 1)
        if int(stats.null_count) > n_rg - non_null_rows:
            raise SchemaError(f"column {col_name!r} contains null list elements")
        return int(stats.null_count) < int(col_meta.num_values)
    return None


def read_pruned_cohort_sample(
    path: Path | str,
) -> tuple[
    SampleMetadata,
    dict[str, object],
    NDArray[np.uint32],
    NDArray[np.uint32],
    NDArray[np.uint64],
    NDArray[np.uint32],
    NDArray[np.uint32],
    bool,
    bool,
]:
    """Validate a sample Parquet footer and return metadata, 5 scalar cohort columns, and band/motif presence flags."""
    resolved = Path(path).expanduser()
    pf = pq.ParquetFile(resolved)
    validate_schema(pf.schema_arrow, ArtifactKind.SAMPLE)
    raw_meta = decode_metadata(pf.schema_arrow.metadata)
    sample_meta = validate_metadata(raw_meta, ArtifactKind.SAMPLE)
    expected_rows = sample_meta.expected_num_bins
    if pf.metadata.num_rows != expected_rows:
        raise SchemaError(
            f"sample row count {pf.metadata.num_rows} is outside expected grid size "
            f"{expected_rows} for bin_size={sample_meta.bin_size}"
        )

    non_null_col_indices = [
        (col_name, pf.schema_arrow.get_field_index(col_name))
        for col_name in _NON_NULLABLE_SAMPLE_COLS
    ]
    bands_col_idx = pf.schema_arrow.get_field_index("frag_bands")
    motifs_col_idx = pf.schema_arrow.get_field_index("motif_groups")
    has_frag_bands = False
    has_motif_groups = False
    missing_non_null_cols: set[str] = set()
    missing_bands_rgs: list[int] = []
    missing_motifs_rgs: list[int] = []
    for rg_idx in range(pf.num_row_groups):
        rg_meta = pf.metadata.row_group(rg_idx)
        n_rg = int(rg_meta.num_rows)
        if n_rg <= 0:
            continue
        for col_name, ci in non_null_col_indices:
            c_meta = rg_meta.column(ci)
            c_stats = c_meta.statistics if c_meta.is_stats_set else None
            if c_stats is not None and c_stats.has_null_count:
                if c_stats.null_count > 0:
                    raise SchemaError(
                        f"column {col_name!r} contains unexpected null values"
                    )
            elif (
                col_name not in _PRUNED_COHORT_SAMPLE_COLS
                and pf.schema_arrow.field(ci).nullable
            ):
                missing_non_null_cols.add(col_name)
        bands_state = _check_nullable_fixed_list_rg(
            rg_meta.column(bands_col_idx), n_rg, "frag_bands", NUM_FRAG_BANDS
        )
        if bands_state is True:
            has_frag_bands = True
        elif bands_state is None:
            missing_bands_rgs.append(rg_idx)
        motifs_state = _check_nullable_fixed_list_rg(
            rg_meta.column(motifs_col_idx), n_rg, "motif_groups", NUM_MOTIF_GROUPS
        )
        if motifs_state is True:
            has_motif_groups = True
        elif motifs_state is None:
            missing_motifs_rgs.append(rg_idx)

    for col_name, missing_rgs in (
        ("frag_bands", missing_bands_rgs),
        ("motif_groups", missing_motifs_rgs),
    ):
        if not missing_rgs:
            continue
        col = pf.read_row_groups(missing_rgs, columns=[col_name]).column(0)
        non_null_rows = pc.drop_null(col) if col.null_count > 0 else col
        if pc.list_flatten(non_null_rows).null_count > 0:
            raise SchemaError(f"column {col_name!r} contains null list elements")
        if col.null_count < len(col):
            if col_name == "frag_bands":
                has_frag_bands = True
            else:
                has_motif_groups = True

    read_cols = [*_PRUNED_COHORT_SAMPLE_COLS, *sorted(missing_non_null_cols)]
    tbl = pf.read(columns=read_cols)
    if tbl.num_rows != expected_rows:
        raise SchemaError(
            f"sample row count {tbl.num_rows} is outside expected grid size "
            f"{expected_rows} for bin_size={sample_meta.bin_size}"
        )
    for col_name in read_cols:
        if tbl.column(col_name).null_count > 0:
            raise SchemaError(f"column {col_name!r} contains unexpected null values")

    return (
        sample_meta,
        raw_meta,
        np.asarray(
            tbl.column("count").combine_chunks().to_numpy(zero_copy_only=False),
            dtype=np.uint32,
        ),
        np.asarray(
            tbl.column("paired_count").combine_chunks().to_numpy(zero_copy_only=False),
            dtype=np.uint32,
        ),
        np.asarray(
            tbl.column("frag_len_sum").combine_chunks().to_numpy(zero_copy_only=False),
            dtype=np.uint64,
        ),
        np.asarray(
            tbl.column("endpoint_count")
            .combine_chunks()
            .to_numpy(zero_copy_only=False),
            dtype=np.uint32,
        ),
        np.asarray(
            tbl.column("mapq_sum").combine_chunks().to_numpy(zero_copy_only=False),
            dtype=np.uint32,
        ),
        has_frag_bands,
        has_motif_groups,
    )


def write_text_atomic(path: Path | str, content: str) -> Path:
    """Atomically write UTF-8 text via sibling temporary file replacement respecting umask."""
    with _atomic_tmp_path(path) as (tmp_path, out_path):
        tmp_path.write_text(content, encoding="utf-8", newline="\n")
    return out_path


def write_sample_parquet(
    table: pa.Table,
    path: Path | str,
    *,
    compression_level: int = 3,
) -> Path:
    """Validate sample table contract and atomically persist as a zstd-compressed Parquet table."""
    validate_sample_table(table)
    return _write_zstd_parquet_atomic(table, path, compression_level=compression_level)


def _decode_stat_str(val: object) -> str | None:
    if isinstance(val, str):
        return val
    if isinstance(val, bytes):
        try:
            return val.decode("utf-8")
        except UnicodeDecodeError:
            return None
    return None


def _select_matching_row_groups(
    pf: pq.ParquetFile,
    target_branches: set[str],
) -> tuple[list[int], bool]:
    """Identify row group indices matching target_branches via metadata or branch column."""
    matching: list[int] = []
    needs_post_filter = False
    branch_col_idx = pf.schema_arrow.get_field_index("branch")

    for rg_idx in range(pf.num_row_groups):
        rg_meta = pf.metadata.row_group(rg_idx)
        if rg_meta.num_rows == 0:
            continue
        col_meta = rg_meta.column(branch_col_idx)
        stats = col_meta.statistics if col_meta.is_stats_set else None
        if stats is not None and stats.has_min_max:
            b_min = _decode_stat_str(stats.min)
            b_max = _decode_stat_str(stats.max)
            if b_min is not None and b_max is not None:
                if b_min == b_max:
                    if b_min in target_branches:
                        matching.append(rg_idx)
                    continue
                if any(b_min <= target <= b_max for target in target_branches):
                    matching.append(rg_idx)
                    needs_post_filter = True
                continue

        rg_branch_col = pf.read_row_group(rg_idx, columns=["branch"]).column(0)
        unique_vals = {
            str(v) for v in pc.unique(rg_branch_col).to_pylist() if v is not None
        }
        if unique_vals & target_branches:
            matching.append(rg_idx)
            if not unique_vals.issubset(target_branches):
                needs_post_filter = True

    return matching, needs_post_filter


def _is_string_or_string_dict(dtype: pa.DataType) -> bool:
    if pa.types.is_string(dtype) or pa.types.is_large_string(dtype):
        return True
    if pa.types.is_dictionary(dtype) and isinstance(dtype, pa.DictionaryType):
        vt = dtype.value_type
        return bool(pa.types.is_string(vt) or pa.types.is_large_string(vt))
    return False


def filter_reference_branches(table: pa.Table, branches: Sequence[str]) -> pa.Table:
    """Filter an in-memory reference table to selected branches, preserving schema metadata."""
    orig_meta = table.schema.metadata
    mask = pc.is_in(
        table.column("branch"),
        pa.array(list(branches), type=pa.string()),
    )
    return table.filter(mask).replace_schema_metadata(orig_meta)


def read_reference_parquet(
    path: Path | str,
    *,
    branches: Sequence[str] | None = None,
    check_rows: bool = False,
) -> tuple[pa.Table, ReferenceMetadata]:
    """Read a reference Parquet table (optionally branch-pruned) and return (table, metadata)."""
    pf = pq.ParquetFile(Path(path).expanduser())
    validate_schema(pf.schema_arrow, ArtifactKind.REFERENCE)

    if branches is None:
        table = pf.read()
    else:
        target_set = set(branches)
        if not target_set or pf.num_row_groups == 0:
            table = pf.schema_arrow.empty_table()
        else:
            matching_rgs, needs_filter = _select_matching_row_groups(pf, target_set)
            if not matching_rgs:
                table = pf.schema_arrow.empty_table()
            else:
                table = pf.read_row_groups(matching_rgs)
                if needs_filter:
                    table = filter_reference_branches(table, tuple(target_set))

    meta = validate_reference_table(table, check_rows=check_rows)
    return table, meta


def write_reference_parquet(
    table: pa.Table,
    path: Path | str,
    *,
    compression_level: int = 3,
) -> Path:
    """Validate reference table contract and write one ZSTD Parquet row group per branch."""
    canon_branch: pa.DictionaryArray | None = None
    for col_name, idx_type in (("branch", pa.int8()), ("contig", pa.int16())):
        if col_name not in table.schema.names:
            continue
        col_idx = table.schema.get_field_index(col_name)
        col_field = table.schema.field(col_idx)
        if (
            _is_string_or_string_dict(col_field.type)
            and table.column(col_idx).null_count == 0
        ):
            canon = canonical_dictionary_array(
                table.column(col_idx), col_name, index_type=idx_type
            )
            table = table.set_column(
                col_idx,
                pa.field(
                    col_name,
                    pa.dictionary(idx_type, pa.string()),
                    nullable=False,
                ),
                canon,
            )
            if col_name == "branch":
                canon_branch = canon

    validate_reference_table(table, check_rows=True)
    writer_kwargs: dict[str, object] = {
        "compression": "zstd",
        "compression_level": compression_level,
        "use_dictionary": ["branch", "contig"],
        "column_encoding": {
            "start": "DELTA_BINARY_PACKED",
            "end": "DELTA_BINARY_PACKED",
        },
    }
    with _atomic_tmp_path(path) as (tmp_path, out_path):
        if table.num_rows == 0 or canon_branch is None:
            pq.write_table(table, tmp_path, **writer_kwargs)
        else:
            b_codes = canon_branch.indices.to_numpy(zero_copy_only=False)
            boundaries = (np.flatnonzero(b_codes[1:] != b_codes[:-1]) + 1).tolist()
            slice_starts = [0, *boundaries]
            slice_ends = [*boundaries, table.num_rows]
            with pq.ParquetWriter(tmp_path, table.schema, **writer_kwargs) as writer:
                for s_idx, e_idx in zip(slice_starts, slice_ends, strict=True):
                    branch_slice = table.slice(s_idx, e_idx - s_idx)
                    writer.write_table(
                        branch_slice, row_group_size=max(branch_slice.num_rows, 1)
                    )
    return out_path
