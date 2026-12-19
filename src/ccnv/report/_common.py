"""Shared coordinate sorting, contig chunking, Arrow table builders, and atomic BGZF writing."""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from operator import attrgetter
from pathlib import Path
from typing import Final, Literal

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from numpy.typing import NDArray

from ccnv._core import write_bgzf_indexed
from ccnv.models import BinResult, SegmentResult, iter_contig_runs, natural_sort_key

type BinResults = Sequence[BinResult]

STREAM_CHUNK_ROWS: Final[int] = 65_536
_INVALID_CONTIG_RE: Final[re.Pattern[str]] = re.compile(r"(?:^[#*]|[\s,><=;\x00])")
_BED_TEXT_TRANS: Final[dict[int, str]] = str.maketrans(
    {"\t": " ", "\r": " ", "\n": " "}
)

_GERMLINE_SEGMENT_FIELDS: Final[tuple[pa.Field, ...]] = (
    pa.field("contig", pa.string()),
    pa.field("start", pa.int64()),
    pa.field("end", pa.int64()),
    pa.field("ratio", pa.float64()),
    pa.field("zscore", pa.float64()),
    pa.field("weight", pa.float64()),
    pa.field("bin_count", pa.int64()),
    pa.field("call", pa.string()),
    pa.field("iscn", pa.string()),
    pa.field("mosaic_fraction", pa.float64()),
    pa.field("mosaic_ci_low", pa.float64()),
    pa.field("mosaic_ci_high", pa.float64()),
)
_GERMLINE_SEGMENT_SCHEMA: Final[pa.Schema] = pa.schema(_GERMLINE_SEGMENT_FIELDS)
_PRENATAL_SEGMENT_SCHEMA: Final[pa.Schema] = pa.schema(
    (
        *_GERMLINE_SEGMENT_FIELDS,
        pa.field("expected_ratio", pa.float64()),
        pa.field("implied_ff", pa.float64()),
        pa.field("discordant", pa.bool_()),
        pa.field("discordance_reason", pa.string()),
        pa.field("frag_short_ratio", pa.float64()),
        pa.field("frag_llr_size", pa.float64()),
        pa.field("origin_call", pa.string()),
    )
)
_GERMLINE_SEGMENT_GETTER: Final = attrgetter(*_GERMLINE_SEGMENT_SCHEMA.names)
_PRENATAL_SEGMENT_GETTER: Final = attrgetter(*_PRENATAL_SEGMENT_SCHEMA.names)


@dataclass(frozen=True, slots=True)
class ContigBinChunk:
    """Coordinate-sorted slice of bin evidence on a single contig."""

    contig: str
    starts: NDArray[np.int64]
    ends: NDArray[np.int64]
    ratios: NDArray[np.float64]
    zscores: NDArray[np.float64]
    weights: NDArray[np.float64]
    reference_sizes: NDArray[np.int64]
    masked: NDArray[np.bool_]
    branch: str | tuple[str, ...]


__all__ = [
    "STREAM_CHUNK_ROWS",
    "BinResults",
    "ContigBinChunk",
    "bin_chunk_to_table",
    "iter_contig_bin_chunks",
    "max_bin_end",
    "max_table_end",
    "ordered_contig_names",
    "partition_contig_runs",
    "resolve_natural_contig_bounds",
    "resolve_segments_table",
    "sanitize_bed_text",
    "segments_to_table",
    "sort_bin_result",
    "sort_bin_results",
    "sort_segments",
    "sort_segments_table",
    "validate_contig_name",
    "validate_threads",
    "write_bgzf_atomic",
]


def validate_contig_name(name: str) -> None:
    """Validate that a contig name is non-empty and safe for VCF/BED/Tabix records."""
    if not name or _INVALID_CONTIG_RE.search(name) is not None:
        raise ValueError(
            f"Invalid contig name {name!r}: must be non-empty, must not start with '#' or '*', "
            "and must be free of whitespace, NUL, and ',><=;'"
        )


def sanitize_bed_text(val: str) -> str:
    """Replace tabs and line breaks with single spaces for BED text fields."""
    return val.translate(_BED_TEXT_TRANS)


def validate_threads(threads: int) -> None:
    """Validate that threads is a positive integer."""
    if isinstance(threads, bool) or threads < 1:
        raise ValueError("threads must be a positive integer")


def write_bgzf_atomic(
    gz_path: Path,
    preset: Literal["bed", "vcf"],
    contig_names: Sequence[str],
    max_contig_len: int,
    chunks: Iterable[bytes],
    threads: int,
) -> Path:
    """Atomically write BGZF archive and its Tabix/CSI index via sibling temp files."""
    write_bgzf_indexed(
        str(gz_path),
        preset,
        list(contig_names),
        int(max_contig_len),
        chunks,
        threads,
    )
    return gz_path


def partition_contig_runs(contigs: Sequence[str]) -> list[tuple[str, int, int]]:
    """Identify contiguous ``(contig, start_idx, end_idx)`` runs in a contig sequence."""
    return iter_contig_runs(contigs)


def ordered_contig_names(
    contigs: Iterable[str],
    preferred_order: Sequence[str] = (),
) -> list[str]:
    """Order unique contig names preserving ``preferred_order`` then natural sort."""
    ordered = list(dict.fromkeys(preferred_order))
    seen = set(ordered)
    ordered.extend(sorted({c for c in contigs if c not in seen}, key=natural_sort_key))
    return ordered


def resolve_natural_contig_bounds(
    record_contigs: Iterable[str],
    record_max_end: int,
    contig_lengths: Mapping[str, int] | None,
) -> tuple[list[str], int]:
    """Resolve naturally ordered contig vocabulary and maximum end coordinate."""
    all_contigs = set(record_contigs)
    max_end = record_max_end
    if contig_lengths:
        all_contigs.update(contig_lengths.keys())
        max_end = max(max_end, max(contig_lengths.values(), default=0))
    return ordered_contig_names(all_contigs), max_end


def iter_contig_bin_chunks(
    bin_results: BinResults,
    contig_order: Sequence[str] = (),
    *,
    chunk_rows: int = STREAM_CHUNK_ROWS,
) -> Iterator[ContigBinChunk]:
    """Yield coordinate-sorted per-contig bin slices in exact ``contig_order``."""
    slices_by_contig: dict[str, list[tuple[BinResult, int, int]]] = {}
    for res in bin_results:
        for contig_name, lo, hi in partition_contig_runs(res.contigs):
            slices_by_contig.setdefault(contig_name, []).append((res, lo, hi))

    for contig_name in ordered_contig_names(slices_by_contig.keys(), contig_order):
        slices = slices_by_contig.get(contig_name)
        if not slices:
            continue
        if len(slices) == 1:
            res, lo, hi = slices[0]
            s_view = np.asarray(res.starts[lo:hi], dtype=np.int64)
            e_view = np.asarray(res.ends[lo:hi], dtype=np.int64)
            coords_sorted = s_view.size <= 1 or bool(
                np.all(
                    (s_view[1:] > s_view[:-1])
                    | ((s_view[1:] == s_view[:-1]) & (e_view[1:] >= e_view[:-1]))
                )
            )
            if coords_sorted:
                n_contig = hi - lo
                for offset in range(0, n_contig, chunk_rows):
                    stop = min(offset + chunk_rows, n_contig)
                    a = lo + offset
                    b = lo + stop
                    yield ContigBinChunk(
                        contig=contig_name,
                        starts=s_view[offset:stop],
                        ends=e_view[offset:stop],
                        ratios=np.asarray(res.ratios[a:b], dtype=np.float64),
                        zscores=np.asarray(res.zscores[a:b], dtype=np.float64),
                        weights=np.asarray(res.weights[a:b], dtype=np.float64),
                        reference_sizes=np.asarray(
                            res.reference_sizes[a:b], dtype=np.int64
                        ),
                        masked=np.asarray(res.masked[a:b], dtype=np.bool_),
                        branch=res.branch,
                    )
                continue

        s_cat = np.concatenate(
            [np.asarray(r.starts[lo:hi], dtype=np.int64) for r, lo, hi in slices]
        )
        e_cat = np.concatenate(
            [np.asarray(r.ends[lo:hi], dtype=np.int64) for r, lo, hi in slices]
        )
        r_cat = np.concatenate(
            [np.asarray(r.ratios[lo:hi], dtype=np.float64) for r, lo, hi in slices]
        )
        z_cat = np.concatenate(
            [np.asarray(r.zscores[lo:hi], dtype=np.float64) for r, lo, hi in slices]
        )
        w_cat = np.concatenate(
            [np.asarray(r.weights[lo:hi], dtype=np.float64) for r, lo, hi in slices]
        )
        ref_cat = np.concatenate(
            [
                np.asarray(r.reference_sizes[lo:hi], dtype=np.int64)
                for r, lo, hi in slices
            ]
        )
        m_cat = np.concatenate(
            [np.asarray(r.masked[lo:hi], dtype=np.bool_) for r, lo, hi in slices]
        )
        perm = np.lexsort((e_cat, s_cat))
        s_cat = s_cat[perm]
        e_cat = e_cat[perm]
        r_cat = r_cat[perm]
        z_cat = z_cat[perm]
        w_cat = w_cat[perm]
        ref_cat = ref_cat[perm]
        m_cat = m_cat[perm]

        if len({r.branch for r, _, _ in slices}) == 1:
            single_branch: str | None = slices[0][0].branch
            branch_list: list[str] = []
        else:
            single_branch = None
            raw_branches: list[str] = []
            for r, lo, hi in slices:
                raw_branches.extend([r.branch] * (hi - lo))
            branch_list = [raw_branches[int(i)] for i in perm.tolist()]

        for offset in range(0, s_cat.size, chunk_rows):
            stop = min(offset + chunk_rows, s_cat.size)
            chunk_branch: str | tuple[str, ...] = (
                single_branch
                if single_branch is not None
                else tuple(branch_list[offset:stop])
            )
            yield ContigBinChunk(
                contig=contig_name,
                starts=s_cat[offset:stop],
                ends=e_cat[offset:stop],
                ratios=r_cat[offset:stop],
                zscores=z_cat[offset:stop],
                weights=w_cat[offset:stop],
                reference_sizes=ref_cat[offset:stop],
                masked=m_cat[offset:stop],
                branch=chunk_branch,
            )


def _finite_f64_array(values: NDArray[np.float64]) -> pa.Array:
    arr = np.asarray(values, dtype=np.float64)
    return pa.array(arr, type=pa.float64(), mask=~np.isfinite(arr))


def _finite_opt_f64_array(values: Sequence[float | None]) -> pa.Array:
    return pa.array(
        [float(v) if v is not None and math.isfinite(v) else None for v in values],
        type=pa.float64(),
    )


def bin_chunk_to_table(chunk: ContigBinChunk) -> pa.Table:
    """Build a PyArrow Table from a ContigBinChunk with non-finite floats mapped to null."""
    arrays: list[pa.Array] = [
        pa.array(np.asarray(chunk.starts, dtype=np.int64), type=pa.int64()),
        pa.array(np.asarray(chunk.ends, dtype=np.int64), type=pa.int64()),
        _finite_f64_array(chunk.ratios),
        _finite_f64_array(chunk.zscores),
        _finite_f64_array(chunk.weights),
        pa.array(np.asarray(chunk.reference_sizes, dtype=np.int64), type=pa.int64()),
        pa.array(np.asarray(chunk.masked, dtype=np.bool_), type=pa.bool_()),
    ]
    fields: list[pa.Field] = [
        pa.field("start", pa.int64()),
        pa.field("end", pa.int64()),
        pa.field("ratio", pa.float64()),
        pa.field("zscore", pa.float64()),
        pa.field("weight", pa.float64()),
        pa.field("reference_size", pa.int64()),
        pa.field("masked", pa.bool_()),
    ]
    if not isinstance(chunk.branch, str):
        arrays.append(pa.array(chunk.branch, type=pa.string()))
        fields.append(pa.field("branch", pa.string()))
    return pa.Table.from_arrays(arrays, schema=pa.schema(fields))


def sort_bin_result(result: BinResult) -> BinResult:
    """Sort BinResult bins in natural chromosome order, preserving coords."""
    if len(result.contigs) <= 1:
        return result
    runs = partition_contig_runs(result.contigs)
    if len(runs) <= 1:
        return result
    unique_contigs = list(dict.fromkeys(name for name, _, _ in runs))
    sorted_contigs = sorted(unique_contigs, key=natural_sort_key)
    if len(runs) == len(unique_contigs) and unique_contigs == sorted_contigs:
        return result

    runs_by_contig: dict[str, list[tuple[int, int]]] = {}
    for name, lo, hi in runs:
        runs_by_contig.setdefault(name, []).append((lo, hi))

    idx_parts: list[NDArray[np.intp]] = []
    new_contigs: list[str] = []
    for name in sorted_contigs:
        contig_count = 0
        for lo, hi in runs_by_contig[name]:
            idx_parts.append(np.arange(lo, hi, dtype=np.intp))
            contig_count += hi - lo
        new_contigs.extend([name] * contig_count)

    idx = np.concatenate(idx_parts)
    return BinResult(
        branch=result.branch,
        contigs=tuple(new_contigs),
        starts=result.starts[idx],
        ends=result.ends[idx],
        ratios=result.ratios[idx],
        zscores=result.zscores[idx],
        weights=result.weights[idx],
        reference_sizes=result.reference_sizes[idx],
        masked=result.masked[idx],
        counts=result.counts[idx] if result.counts is not None else None,
        expected_counts=(
            result.expected_counts[idx] if result.expected_counts is not None else None
        ),
        background_counts=(
            result.background_counts[idx]
            if result.background_counts is not None
            else None
        ),
        baseline_log2_var=result.baseline_log2_var,
    )


def sort_bin_results(results: tuple[BinResult, ...]) -> tuple[BinResult, ...]:
    """Sort a collection of BinResult objects by natural chromosome order."""
    sorted_branches = tuple(sort_bin_result(res) for res in results)
    return tuple(
        sorted(
            sorted_branches,
            key=lambda res: (
                natural_sort_key(res.contigs[0]) if res.contigs else (),
                res.branch,
            ),
        )
    )


def sort_segments(segments: Iterable[SegmentResult]) -> tuple[SegmentResult, ...]:
    """Sort SegmentResult records naturally by chromosome and start position."""
    return tuple(
        sorted(
            segments,
            key=lambda s: (natural_sort_key(s.contig), s.start, s.end),
        )
    )


def segments_to_table(
    segments: Sequence[SegmentResult],
    *,
    is_prenatal: bool = False,
) -> pa.Table:
    """Unpack SegmentResult records once into a typed PyArrow Table with null non-finite floats."""
    schema = _PRENATAL_SEGMENT_SCHEMA if is_prenatal else _GERMLINE_SEGMENT_SCHEMA
    if not segments:
        return schema.empty_table()

    getter = _PRENATAL_SEGMENT_GETTER if is_prenatal else _GERMLINE_SEGMENT_GETTER
    cols = list(zip(*map(getter, segments), strict=True))
    arrays: list[pa.Array] = [
        pa.array(cols[0], type=pa.string()),
        pa.array(cols[1], type=pa.int64()),
        pa.array(cols[2], type=pa.int64()),
        _finite_opt_f64_array(cols[3]),
        _finite_opt_f64_array(cols[4]),
        _finite_opt_f64_array(cols[5]),
        pa.array(cols[6], type=pa.int64()),
        pa.array(cols[7], type=pa.string()),
        pa.array(cols[8], type=pa.string()),
        _finite_opt_f64_array(cols[9]),
        _finite_opt_f64_array(cols[10]),
        _finite_opt_f64_array(cols[11]),
    ]
    if is_prenatal:
        arrays.extend(
            [
                _finite_opt_f64_array(cols[12]),
                _finite_opt_f64_array(cols[13]),
                pa.array(cols[14], type=pa.bool_()),
                pa.array(cols[15], type=pa.string()),
                _finite_opt_f64_array(cols[16]),
                _finite_opt_f64_array(cols[17]),
                pa.array(cols[18], type=pa.string()),
            ]
        )
    return pa.Table.from_arrays(arrays, schema=schema)


def max_bin_end(results: Sequence[BinResult]) -> int:
    """Return the maximum bin end coordinate across a sequence of BinResult objects."""
    return max(
        (int(np.max(res.ends)) for res in results if res.ends.size > 0),
        default=0,
    )


def max_table_end(table: pa.Table) -> int:
    """Return the maximum integer ``end`` coordinate in a segment PyArrow Table."""
    if table.num_rows == 0:
        return 0
    end_max = pc.max(table.column("end")).as_py()
    return (
        int(end_max)
        if isinstance(end_max, int) and not isinstance(end_max, bool)
        else 0
    )


def sort_segments_table(
    table: pa.Table,
    contig_names: Sequence[str],
) -> pa.Table:
    """Sort a segment PyArrow Table by explicit contig rank, start, and end."""
    if table.num_rows <= 1:
        return table
    contig_rank = {c: idx for idx, c in enumerate(contig_names)}
    contigs = [str(c) for c in table.column("contig").to_pylist()]
    missing = [c for c in dict.fromkeys(contigs) if c not in contig_rank]
    if missing:
        base = len(contig_rank)
        for offset, c in enumerate(sorted(missing, key=natural_sort_key)):
            contig_rank[c] = base + offset

    ranks = np.fromiter(
        (contig_rank[c] for c in contigs), dtype=np.int32, count=len(contigs)
    )
    starts = table.column("start").combine_chunks().to_numpy(zero_copy_only=False)
    ends = table.column("end").combine_chunks().to_numpy(zero_copy_only=False)
    r_diff = ranks[1:] - ranks[:-1]
    s_diff = starts[1:] - starts[:-1]
    same_c = r_diff == 0
    already_sorted = (
        not bool(np.any(r_diff < 0))
        and not bool(np.any(same_c & (s_diff < 0)))
        and not bool(np.any(same_c & (s_diff == 0) & (ends[1:] < ends[:-1])))
    )
    if already_sorted:
        return table
    perm = np.lexsort((ends, starts, ranks))
    return table.take(pa.array(perm, type=pa.int64()))


def resolve_segments_table(
    segments: Sequence[SegmentResult],
    segments_table: pa.Table | None,
    *,
    calls_only: bool,
    is_prenatal: bool,
    sort_natural: bool = False,
) -> pa.Table:
    """Reuse or build a segment PyArrow Table with optional call filtering and sorting."""
    if segments_table is not None and (
        not is_prenatal or "expected_ratio" in segments_table.column_names
    ):
        call_col = segments_table.column("call")
        filtered = (
            segments_table.filter(pc.is_valid(call_col))
            if calls_only and call_col.null_count > 0
            else segments_table
        )
        if sort_natural and filtered.num_rows > 1:
            c_names = ordered_contig_names(
                dict.fromkeys(str(c) for c in filtered.column("contig").to_pylist())
            )
            return sort_segments_table(filtered, c_names)
        return filtered
    ordered: Iterable[SegmentResult] = (
        sort_segments(segments) if sort_natural else segments
    )
    items = [s for s in ordered if not calls_only or s.call is not None]
    return segments_to_table(items, is_prenatal=is_prenatal)


@dataclass(frozen=True, slots=True)
class _SegmentBatchCols:
    """Unpacked Python-list columns for a batch of segment or call records."""

    contigs: list[object]
    starts: list[object]
    ends: list[object]
    ratios: list[object]
    zscores: list[object]
    weights: list[object]
    bin_counts: list[object]
    calls: list[object]
    iscns: list[object]
    mosaic_fracs: list[object]
    mosaic_ci_lows: list[object]
    mosaic_ci_highs: list[object]
    exp_ratios: list[object]
    imp_ffs: list[object]
    discs: list[object]
    disc_reasons: list[object]
    frag_srs: list[object]
    frag_llrs: list[object]
    origins: list[object]


def _validate_segment_contigs(
    segments: Sequence[SegmentResult],
    segments_table: pa.Table | None,
) -> None:
    """Validate contig names across SegmentResult objects and optional Arrow table."""
    for seg in segments:
        validate_contig_name(seg.contig)
    if segments_table is not None and "contig" in segments_table.column_names:
        for raw_c in dict.fromkeys(segments_table.column("contig").to_pylist()):
            validate_contig_name(raw_c if isinstance(raw_c, str) else "")


def _unpack_segment_batch(
    batch: pa.Table,
    *,
    include_weights: bool,
    include_iscn: bool,
    is_prenatal: bool,
) -> _SegmentBatchCols:
    """Unpack a segment Arrow Table batch into aligned Python lists once."""
    n = batch.num_rows
    col_names = set(batch.column_names)
    none_col: list[object] = [None] * n
    if is_prenatal:
        exp_ratios = batch.column("expected_ratio").to_pylist()
        imp_ffs = batch.column("implied_ff").to_pylist()
        discs = batch.column("discordant").to_pylist()
        disc_reasons = batch.column("discordance_reason").to_pylist()
        frag_srs = batch.column("frag_short_ratio").to_pylist()
        frag_llrs = batch.column("frag_llr_size").to_pylist()
        origins = batch.column("origin_call").to_pylist()
    else:
        exp_ratios = imp_ffs = discs = disc_reasons = frag_srs = frag_llrs = origins = (
            none_col
        )
    return _SegmentBatchCols(
        contigs=batch.column("contig").to_pylist(),
        starts=batch.column("start").to_pylist(),
        ends=batch.column("end").to_pylist(),
        ratios=batch.column("ratio").to_pylist(),
        zscores=batch.column("zscore").to_pylist(),
        weights=batch.column("weight").to_pylist() if include_weights else none_col,
        bin_counts=(
            batch.column("bin_count").to_pylist() if include_weights else none_col
        ),
        calls=batch.column("call").to_pylist(),
        iscns=(
            batch.column("iscn").to_pylist()
            if include_iscn and "iscn" in col_names
            else none_col
        ),
        mosaic_fracs=(
            batch.column("mosaic_fraction").to_pylist()
            if "mosaic_fraction" in col_names
            else none_col
        ),
        mosaic_ci_lows=(
            batch.column("mosaic_ci_low").to_pylist()
            if "mosaic_ci_low" in col_names
            else none_col
        ),
        mosaic_ci_highs=(
            batch.column("mosaic_ci_high").to_pylist()
            if "mosaic_ci_high" in col_names
            else none_col
        ),
        exp_ratios=exp_ratios,
        imp_ffs=imp_ffs,
        discs=discs,
        disc_reasons=disc_reasons,
        frag_srs=frag_srs,
        frag_llrs=frag_llrs,
        origins=origins,
    )
