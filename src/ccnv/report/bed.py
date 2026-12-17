"""Formatted BED generation with single-pass Rust BGZF compression and Tabix/CSI indexing."""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator, Mapping, Sequence
from itertools import repeat
from pathlib import Path
from typing import Final

import pyarrow as pa

from ccnv.models import SegmentResult, natural_sort_key
from ccnv.report._common import (
    STREAM_CHUNK_ROWS,
    BinResults,
    ContigBinChunk,
    bin_chunk_to_table,
    iter_contig_bin_chunks,
    max_bin_end,
    max_table_end,
    resolve_natural_contig_bounds,
    resolve_segments_table,
    sanitize_bed_text,
    sort_bin_result,
    sort_bin_results,
    sort_segments,
    validate_contig_name,
    validate_threads,
    write_bgzf_atomic,
)

BED_CHUNK_ROWS: Final[int] = STREAM_CHUNK_ROWS

__all__ = [
    "BED_CHUNK_ROWS",
    "BINS_BED_HEADER",
    "CALLS_BED_HEADER",
    "PRENATAL_CALLS_BED_HEADER",
    "PRENATAL_SEGMENTS_BED_HEADER",
    "SEGMENTS_BED_HEADER",
    "BinResults",
    "ContigBinChunk",
    "iter_contig_bin_chunks",
    "natural_sort_key",
    "sort_bin_result",
    "sort_bin_results",
    "sort_segments",
    "write_bins_bed_streaming",
    "write_segments_bed_streaming",
]

BINS_BED_HEADER: Final[tuple[str, ...]] = (
    "#contig",
    "start",
    "end",
    "id",
    "ratio",
    "zscore",
    "weight",
    "reference_size",
    "masked",
    "branch",
)
SEGMENTS_BED_HEADER: Final[tuple[str, ...]] = (
    "#contig",
    "start",
    "end",
    "ratio",
    "zscore",
    "weight",
    "bin_count",
    "call",
    "mosaic_fraction",
    "mosaic_ci_low",
    "mosaic_ci_high",
)
CALLS_BED_HEADER: Final[tuple[str, ...]] = (
    "#contig",
    "start",
    "end",
    "ratio",
    "zscore",
    "type",
    "mosaic_fraction",
    "mosaic_ci_low",
    "mosaic_ci_high",
    "iscn",
)
PRENATAL_SEGMENTS_BED_HEADER: Final[tuple[str, ...]] = (
    "#contig",
    "start",
    "end",
    "ratio",
    "zscore",
    "weight",
    "bin_count",
    "call",
    "expected_ratio",
    "implied_ff",
    "discordant",
    "discordance_reason",
    "frag_short_ratio",
    "frag_llr_size",
    "origin_call",
    "mosaic_fraction",
    "mosaic_ci_low",
    "mosaic_ci_high",
)
PRENATAL_CALLS_BED_HEADER: Final[tuple[str, ...]] = (
    "#contig",
    "start",
    "end",
    "ratio",
    "zscore",
    "type",
    "expected_ratio",
    "implied_ff",
    "discordant",
    "discordance_reason",
    "frag_short_ratio",
    "frag_llr_size",
    "origin_call",
    "mosaic_fraction",
    "mosaic_ci_low",
    "mosaic_ci_high",
    "iscn",
)


def _fmt_bed_float(val: float | None, null_token: str, decimals: int = 6) -> str:
    if val is None or not math.isfinite(val):
        return null_token
    val_norm = 0.0 if abs(val) < 0.5 * (10.0**-decimals) else val
    return f"{val_norm:.{decimals}f}"


def _fmt_bed_text(val: str | None) -> str:
    return sanitize_bed_text(val) if val is not None else ""


def _fmt_bed_bool(val: bool | None) -> str:
    if val is None:
        return ""
    return "true" if val else "false"


def write_bins_bed_streaming(
    gz_path: Path,
    bin_results: BinResults,
    *,
    contig_lengths: Mapping[str, int] | None = None,
    threads: int = 1,
) -> Path:
    """Stream bin evidence in 65,536-row Arrow TSV slices to Rust BGZF+Tabix/CSI."""
    validate_threads(threads)
    record_max = max_bin_end(bin_results)
    contig_names, max_end = resolve_natural_contig_bounds(
        (c for res in bin_results for c in dict.fromkeys(res.contigs)),
        record_max,
        contig_lengths,
    )
    for contig_name in contig_names:
        validate_contig_name(contig_name)

    def _chunks() -> Iterator[bytes]:
        yield ("\t".join(BINS_BED_HEADER) + "\n").encode("utf-8")
        for chunk in iter_contig_bin_chunks(
            bin_results, contig_names, chunk_rows=BED_CHUNK_ROWS
        ):
            tbl = bin_chunk_to_table(chunk)
            c_str = chunk.contig
            starts = tbl.column("start").to_pylist()
            ends = tbl.column("end").to_pylist()
            ratios = tbl.column("ratio").to_pylist()
            zscores = tbl.column("zscore").to_pylist()
            weights = tbl.column("weight").to_pylist()
            ref_sizes = tbl.column("reference_size").to_pylist()
            masked_vals = tbl.column("masked").to_pylist()
            branches: Iterable[str] = (
                repeat(sanitize_bed_text(chunk.branch), tbl.num_rows)
                if isinstance(chunk.branch, str)
                else (
                    sanitize_bed_text(str(b)) for b in tbl.column("branch").to_pylist()
                )
            )
            lines = [
                f"{c_str}\t{s}\t{e}\t{c_str}:{s}-{e}\t"
                f"{_fmt_bed_float(r, '.')}\t{_fmt_bed_float(z, '.')}\t"
                f"{_fmt_bed_float(w, '.')}\t{rs}\t"
                f"{'true' if m else 'false'}\t{b}\n"
                for s, e, r, z, w, rs, m, b in zip(
                    starts,
                    ends,
                    ratios,
                    zscores,
                    weights,
                    ref_sizes,
                    masked_vals,
                    branches,
                    strict=True,
                )
            ]
            if lines:
                yield "".join(lines).encode("utf-8")

    return write_bgzf_atomic(
        gz_path,
        "bed",
        contig_names,
        max_end,
        _chunks(),
        threads,
    )


def _format_segment_bed_batch(
    batch: pa.Table,
    *,
    calls_only: bool,
    is_prenatal: bool,
) -> bytes:
    contigs = batch.column("contig").to_pylist()
    starts = batch.column("start").to_pylist()
    ends = batch.column("end").to_pylist()
    ratios = batch.column("ratio").to_pylist()
    zscores = batch.column("zscore").to_pylist()
    calls = batch.column("call").to_pylist()
    n = batch.num_rows
    weights = batch.column("weight").to_pylist() if not calls_only else [None] * n
    bin_counts = batch.column("bin_count").to_pylist() if not calls_only else [None] * n
    col_names = set(batch.column_names)
    iscns = (
        batch.column("iscn").to_pylist()
        if calls_only and "iscn" in col_names
        else [None] * n
    )
    mosaic_fracs = (
        batch.column("mosaic_fraction").to_pylist()
        if "mosaic_fraction" in col_names
        else [None] * n
    )
    mosaic_ci_lows = (
        batch.column("mosaic_ci_low").to_pylist()
        if "mosaic_ci_low" in col_names
        else [None] * n
    )
    mosaic_ci_highs = (
        batch.column("mosaic_ci_high").to_pylist()
        if "mosaic_ci_high" in col_names
        else [None] * n
    )
    if is_prenatal:
        exp_ratios = batch.column("expected_ratio").to_pylist()
        imp_ffs = batch.column("implied_ff").to_pylist()
        discs = batch.column("discordant").to_pylist()
        disc_reasons = batch.column("discordance_reason").to_pylist()
        frag_srs = batch.column("frag_short_ratio").to_pylist()
        frag_llrs = batch.column("frag_llr_size").to_pylist()
        origins = batch.column("origin_call").to_pylist()
    else:
        exp_ratios = imp_ffs = discs = disc_reasons = frag_srs = frag_llrs = origins = [
            None
        ] * n

    lines: list[str] = []
    for idx in range(n):
        fields: list[str] = [
            str(contigs[idx]),
            str(starts[idx]),
            str(ends[idx]),
            _fmt_bed_float(ratios[idx], ""),
            _fmt_bed_float(zscores[idx], ""),
        ]
        if calls_only:
            fields.append(_fmt_bed_text(calls[idx]))
        else:
            bc = bin_counts[idx]
            fields.extend(
                [
                    _fmt_bed_float(weights[idx], ""),
                    "" if bc is None else str(bc),
                    _fmt_bed_text(calls[idx]),
                ]
            )
        if is_prenatal:
            fields.extend(
                [
                    _fmt_bed_float(exp_ratios[idx], ""),
                    _fmt_bed_float(imp_ffs[idx], ""),
                    _fmt_bed_bool(discs[idx]),
                    _fmt_bed_text(disc_reasons[idx]),
                    _fmt_bed_float(frag_srs[idx], ""),
                    _fmt_bed_float(frag_llrs[idx], ""),
                    _fmt_bed_text(origins[idx]),
                ]
            )
        fields.extend(
            [
                _fmt_bed_float(mosaic_fracs[idx], "", 4),
                _fmt_bed_float(mosaic_ci_lows[idx], "", 4),
                _fmt_bed_float(mosaic_ci_highs[idx], "", 4),
            ]
        )
        if calls_only:
            fields.append(_fmt_bed_text(iscns[idx]))
        lines.append("\t".join(fields) + "\n")
    return "".join(lines).encode("utf-8")


def write_segments_bed_streaming(
    gz_path: Path,
    segments: Sequence[SegmentResult] = (),
    *,
    calls_only: bool = False,
    is_prenatal: bool = False,
    contig_lengths: Mapping[str, int] | None = None,
    threads: int = 1,
    segments_table: pa.Table | None = None,
) -> Path:
    """Stream segment or call records in 65,536-row Arrow TSV slices to Rust BGZF+Tabix/CSI."""
    validate_threads(threads)
    for seg in segments:
        validate_contig_name(seg.contig)
    if segments_table is not None and "contig" in segments_table.column_names:
        for raw_c in dict.fromkeys(segments_table.column("contig").to_pylist()):
            validate_contig_name(raw_c if isinstance(raw_c, str) else "")
    tbl = resolve_segments_table(
        segments,
        segments_table,
        calls_only=calls_only,
        is_prenatal=is_prenatal,
        sort_natural=True,
    )

    if calls_only:
        header = PRENATAL_CALLS_BED_HEADER if is_prenatal else CALLS_BED_HEADER
    else:
        header = PRENATAL_SEGMENTS_BED_HEADER if is_prenatal else SEGMENTS_BED_HEADER

    record_max = max_table_end(tbl)
    contig_names, max_end = resolve_natural_contig_bounds(
        dict.fromkeys(str(c) for c in tbl.column("contig").to_pylist()),
        record_max,
        contig_lengths,
    )
    for contig_name in contig_names:
        validate_contig_name(contig_name)

    def _chunks() -> Iterator[bytes]:
        yield ("\t".join(header) + "\n").encode("utf-8")
        for offset in range(0, tbl.num_rows, BED_CHUNK_ROWS):
            batch = tbl.slice(offset, BED_CHUNK_ROWS)
            if batch.num_rows > 0:
                yield _format_segment_bed_batch(
                    batch,
                    calls_only=calls_only,
                    is_prenatal=is_prenatal,
                )

    return write_bgzf_atomic(
        gz_path,
        "bed",
        contig_names,
        max_end,
        _chunks(),
        threads,
    )
