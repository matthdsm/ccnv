"""Genomic track readers for mappability, GC content, and cytobands."""

from __future__ import annotations

import functools
import gzip
import importlib.resources
import logging
import math
import zlib
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from types import MappingProxyType
from typing import Final, overload

import numpy as np
import pyarrow as pa
from numpy.typing import NDArray

from ccnv._core import (
    read_fasta_contigs_core,
    scan_bigwig_means,
    scan_fasta_gc_counts,
)
from ccnv.io.parquet import read_gc_track_parquet
from ccnv.models import (
    NUM_GC_QUANTILES,
    ContigLookup,
    CovariateError,
    Cytoband,
    ExtractError,
    ReferenceError,
    SchemaError,
    fixed_size_list_to_numpy,
    is_canonical_contig,
    iter_contig_runs,
    natural_sort_key,
    select_layout,
)

logger = logging.getLogger(__name__)

__all__ = [
    "BUNDLED_HG38_CYTOBANDS_RESOURCE",
    "counts_to_gc_arrays",
    "finalize_fasta_contigs",
    "load_cytobands_track",
    "load_default_cytobands_track",
    "load_gc_track",
    "load_mappability_track",
    "read_fasta_contigs",
    "validate_uncompressed_fasta",
]

BUNDLED_HG38_CYTOBANDS_RESOURCE: Final[str] = "cytoBand_hg38.gz"

_MAX_N_FRACTION: Final[float] = 0.5

_CCNV_SUFFIXES: Final[frozenset[str]] = frozenset({".ccnv"})
_FASTA_SUFFIXES: Final[frozenset[str]] = frozenset({".fa", ".fasta", ".fna"})
_BIGWIG_SUFFIXES: Final[frozenset[str]] = frozenset({".bw", ".bigwig"})
_BED_SUFFIXES: Final[frozenset[str]] = frozenset({".bed", ".bedgraph", ".tsv", ".txt"})
_GZ_SUFFIXES: Final[frozenset[str]] = frozenset({".gz", ".bgz", ".bgzf"})
_INT64_MIN: Final[int] = -(1 << 63)
_INT64_MAX: Final[int] = (1 << 63) - 1


def _is_ucsc_header_line(line: str) -> bool:
    """Return True if a stripped line is blank, a comment, or a UCSC track/browser directive."""
    return (
        not line
        or line[0] == "#"
        or line in ("track", "browser")
        or line.startswith(("track ", "track\t", "browser ", "browser\t"))
    )


def _has_gzip_magic(path: Path) -> bool:
    """Return True if an existing file starts with the 2-byte gzip header 0x1f8b."""
    try:
        with path.open("rb") as fh:
            return fh.read(2) == b"\x1f\x8b"
    except OSError:
        return False


def _ensure_uncompressed_file(
    path: Path | str,
    *,
    compressed_msg: str,
    missing_msg: str,
    compressed_exc: type[Exception] = CovariateError,
    missing_exc: type[Exception] | None = None,
) -> Path:
    """Verify ``path`` exists as an uncompressed regular file."""
    expanded = Path(path).expanduser()
    resolved = expanded.resolve()
    if (
        expanded.suffix.lower() in _GZ_SUFFIXES
        or resolved.suffix.lower() in _GZ_SUFFIXES
    ):
        raise compressed_exc(compressed_msg)
    if not expanded.is_file():
        raise (missing_exc or compressed_exc)(missing_msg.format(path=expanded))
    if _has_gzip_magic(expanded):
        raise compressed_exc(compressed_msg)
    return expanded


def _bin_weighted_mean(
    bin_starts: NDArray[np.int64],
    bin_ends: NDArray[np.int64],
    iv_starts: NDArray[np.int64],
    iv_ends: NDArray[np.int64],
    iv_values: NDArray[np.float64],
    *,
    full_bin_denominator: bool = False,
) -> NDArray[np.float64]:
    """Compute overlap-weighted mean track value for sorted non-overlapping bins."""
    n_bins = bin_starts.size
    default_val = 0.0 if full_bin_denominator else np.nan
    result = np.full(n_bins, default_val, dtype=np.float64)
    if n_bins == 0 or iv_starts.size == 0:
        return result

    valid = np.isfinite(iv_values) & (iv_ends > iv_starts)
    if not np.any(valid):
        return result
    iv_s = iv_starts[valid]
    iv_e = iv_ends[valid]
    iv_v = iv_values[valid]

    first_bin = np.searchsorted(bin_ends, iv_s, side="right")
    last_bin = np.searchsorted(bin_starts, iv_e, side="left")
    has_overlap = first_bin < last_bin
    if not np.any(has_overlap):
        return result

    iv_s = iv_s[has_overlap]
    iv_e = iv_e[has_overlap]
    iv_v = iv_v[has_overlap]
    first_bin = first_bin[has_overlap]
    last_bin = last_bin[has_overlap]

    weighted_sum = np.zeros(n_bins, dtype=np.float64)
    covered_len = np.zeros(n_bins, dtype=np.float64)

    single = (last_bin - first_bin) == 1
    if np.any(single):
        b_idx = first_bin[single]
        ov = np.minimum(iv_e[single], bin_ends[b_idx]) - np.maximum(
            iv_s[single], bin_starts[b_idx]
        )
        pos = ov > 0
        if np.any(pos):
            b_pos = b_idx[pos]
            w_pos = ov[pos].astype(np.float64)
            weighted_sum += np.bincount(
                b_pos, weights=w_pos * iv_v[single][pos], minlength=n_bins
            )
            covered_len += np.bincount(b_pos, weights=w_pos, minlength=n_bins)

    multi_indices = np.flatnonzero(~single)
    for idx in multi_indices:
        b0 = int(first_bin[idx])
        b1 = int(last_bin[idx])
        s = int(iv_s[idx])
        e = int(iv_e[idx])
        v = float(iv_v[idx])
        b_slice = slice(b0, b1)
        ov = np.minimum(e, bin_ends[b_slice]) - np.maximum(s, bin_starts[b_slice])
        pos = ov > 0
        if np.any(pos):
            w = ov[pos].astype(np.float64)
            weighted_sum[b_slice][pos] += w * v
            covered_len[b_slice][pos] += w

    has_cov = covered_len > 0
    if full_bin_denominator:
        bin_lengths = np.maximum(bin_ends - bin_starts, 1).astype(np.float64)
        result[has_cov] = weighted_sum[has_cov] / bin_lengths[has_cov]
    else:
        result[has_cov] = weighted_sum[has_cov] / covered_len[has_cov]
    return result


def _extract_contig_grid(
    contigs: Sequence[str],
    starts: NDArray[np.int64],
    ends: NDArray[np.int64],
) -> tuple[
    list[tuple[str, int]], int, list[tuple[slice, slice, NDArray[np.intp] | None]]
]:
    """Map caller bin arrays to `(contig, length)` specs and output slices."""
    n = starts.size
    if len(contigs) != n or ends.size != n:
        raise CovariateError("contig, start, and end arrays must have equal length")
    if n == 0:
        return [], 1, []

    runs = iter_contig_runs(contigs)
    seen_contigs: set[str] = set()
    for cname, _, _ in runs:
        if cname in seen_contigs:
            raise CovariateError(f"non-contiguous contig run on contig {cname}")
        seen_contigs.add(cname)

    for cname, s_idx, e_idx in runs:
        c_starts = starts[s_idx:e_idx]
        c_ends = ends[s_idx:e_idx]
        if bool(np.any(c_starts < 0)) or bool(np.any(c_ends <= c_starts)):
            raise CovariateError(
                f"non-positive or inverted bin coordinates on contig {cname}"
            )
        if c_starts.size >= 2 and bool(np.any(c_starts[1:] < c_ends[:-1])):
            raise CovariateError(
                f"unsorted or overlapping bin coordinates on contig {cname}"
            )

    bin_size = 0
    for _, s_idx, e_idx in runs:
        if e_idx - s_idx >= 2:
            bin_size = int(ends[s_idx] - starts[s_idx])
            break

    if bin_size <= 0:
        max_width = max(int(np.max(ends - starts)), 1)
        pos_starts = [int(s) for s in starts if int(s) > 0]
        if pos_starts:
            step = functools.reduce(math.gcd, pos_starts)
            if step < max_width:
                raise CovariateError(
                    f"non-uniform bin coordinates on contig {runs[0][0]} are unsupported"
                )
            bin_size = step
        else:
            bin_size = max_width

    specs: list[tuple[str, int]] = []
    placements: list[tuple[slice, slice, NDArray[np.intp] | None]] = []
    core_offset = 0
    for cname, s_idx, e_idx in runs:
        c_starts = starts[s_idx:e_idx]
        c_ends = ends[s_idx:e_idx]
        contig_len = int(c_ends[-1])
        n_core = (contig_len + bin_size - 1) // bin_size
        is_full_grid = (
            c_starts.size == n_core
            and int(c_starts[0]) == 0
            and (
                n_core == 1
                or (
                    bool(np.all(c_starts[1:] == c_ends[:-1]))
                    and bool(np.all(c_ends[:-1] - c_starts[:-1] == bin_size))
                )
            )
        )
        if is_full_grid:
            bin_idx = None
        elif bool(np.all(c_starts % bin_size == 0)) and bool(
            np.all(c_ends == np.minimum(c_starts + bin_size, contig_len))
        ):
            bin_idx = (c_starts // bin_size).astype(np.intp)
        else:
            raise CovariateError(
                f"non-uniform bin coordinates on contig {cname} are unsupported"
            )
        specs.append((cname, contig_len))
        placements.append(
            (slice(s_idx, e_idx), slice(core_offset, core_offset + n_core), bin_idx)
        )
        core_offset += n_core

    return specs, bin_size, placements


def _load_bigwig_intervals(
    path: Path,
    contigs: Sequence[str],
    starts: NDArray[np.int64],
    ends: NDArray[np.int64],
    *,
    label: str,
    full_bin_denominator: bool = False,
) -> NDArray[np.float64]:
    """Read per-bin overlap-weighted means from a BigWig file via `ccnv._core`."""
    resolved = _ensure_uncompressed_file(
        path,
        compressed_msg=(
            f"compressed BigWig {label} track {path} is not supported; decompress first"
        ),
        missing_msg=f"{label} file not found: {{path}}",
    )

    specs, bin_size, placements = _extract_contig_grid(contigs, starts, ends)
    core_vals = scan_bigwig_means(str(resolved), specs, bin_size, full_bin_denominator)
    if starts.size == 0:
        return np.empty(0, dtype=np.float64)

    if len(placements) == 1 and placements[0][2] is None:
        return core_vals.astype(np.float64)

    out = np.empty(starts.size, dtype=np.float64)
    for dst_slice, src_slice, bin_idx in placements:
        chunk = core_vals[src_slice]
        out[dst_slice] = chunk if bin_idx is None else chunk[bin_idx]
    return out


def load_mappability_track(
    path: Path,
    contigs: Sequence[str],
    starts: NDArray[np.int64],
    ends: NDArray[np.int64],
) -> NDArray[np.float64]:
    """Load per-bin mean mappability from a BigWig file."""
    values = _load_bigwig_intervals(
        path,
        contigs,
        starts,
        ends,
        label="mappability",
        full_bin_denominator=True,
    )
    if np.any(np.isinf(values)):
        raise CovariateError(f"mappability track {path} contains infinite values")
    finite_vals = values[np.isfinite(values)]
    if finite_vals.size > 0 and (
        bool(np.any(finite_vals < -1e-5)) or bool(np.any(finite_vals > 1.0 + 1e-5))
    ):
        raise CovariateError(
            f"mappability track {path} contains values outside [0.0, 1.0]: "
            f"min={float(np.min(finite_vals)):.6g}, max={float(np.max(finite_vals)):.6g}"
        )
    values = np.nan_to_num(values, nan=0.0)
    values = np.clip(values, 0.0, 1.0)
    logger.debug(
        "loaded mappability track %s: %d/%d finite bins",
        path,
        int(np.count_nonzero(np.isfinite(values))),
        values.size,
    )
    return values


@overload
def counts_to_gc_arrays(
    gc_bases: NDArray[np.unsignedinteger],
    valid_bases: NDArray[np.unsignedinteger],
    gc_quantile_counts: NDArray[np.unsignedinteger],
    bin_lengths: NDArray[np.integer],
) -> tuple[NDArray[np.float64], NDArray[np.bool_], NDArray[np.float32]]: ...


@overload
def counts_to_gc_arrays(
    gc_bases: NDArray[np.unsignedinteger],
    valid_bases: NDArray[np.unsignedinteger],
    gc_quantile_counts: None,
    bin_lengths: NDArray[np.integer],
) -> tuple[NDArray[np.float64], NDArray[np.bool_], None]: ...


def counts_to_gc_arrays(
    gc_bases: NDArray[np.unsignedinteger],
    valid_bases: NDArray[np.unsignedinteger],
    gc_quantile_counts: NDArray[np.unsignedinteger] | None,
    bin_lengths: NDArray[np.integer],
) -> tuple[NDArray[np.float64], NDArray[np.bool_], NDArray[np.float32] | None]:
    """Convert per-bin additive GC, valid-base, and optional quantile counts to (gc, n_mask, gc_quantiles)."""
    n_bins = int(gc_bases.size)
    if n_bins == 0:
        return (
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.bool_),
            (
                np.empty((0, NUM_GC_QUANTILES), dtype=np.float32)
                if gc_quantile_counts is not None
                else None
            ),
        )
    gb = np.asarray(gc_bases, dtype=np.float64)
    vb = np.asarray(valid_bases, dtype=np.float64)
    bl = np.maximum(np.asarray(bin_lengths, dtype=np.float64), 1.0)
    n_frac = np.maximum(bl - vb, 0.0) / bl
    has_valid = vb > 0.0
    gc_raw = np.full(n_bins, np.nan, dtype=np.float64)
    gc_raw[has_valid] = gb[has_valid] / vb[has_valid]
    n_mask: NDArray[np.bool_] = (~np.isfinite(gc_raw)) | (n_frac > _MAX_N_FRACTION)
    gc_raw[n_mask] = np.nan

    if gc_quantile_counts is None:
        return gc_raw, n_mask, None

    q_f64 = np.asarray(gc_quantile_counts, dtype=np.float64)
    q_total = np.sum(q_f64, axis=1, keepdims=True)
    gc_q = np.zeros((n_bins, NUM_GC_QUANTILES), dtype=np.float32)
    has_q = q_total[:, 0] > 0.0
    if np.any(has_q):
        gc_q[has_q] = (q_f64[has_q] / q_total[has_q]).astype(np.float32)
    return gc_raw, n_mask, gc_q


def _compute_fasta_gc(
    path: Path,
    contigs: Sequence[str],
    starts: NDArray[np.int64],
    ends: NDArray[np.int64],
) -> tuple[NDArray[np.float64], NDArray[np.bool_], NDArray[np.float32]]:
    """Compute per-bin GC fraction, >50% N-base mask, and 8-bin GC quantiles in one FASTA pass."""
    fasta = _ensure_uncompressed_file(
        path,
        compressed_msg=(
            f"compressed FASTA GC track {path} is not supported; "
            "decompress first or pass a BED.gz/BigWig track"
        ),
        missing_msg="FASTA not found: {path}",
    )

    specs, bin_size, placements = _extract_contig_grid(contigs, starts, ends)
    gb_core, vb_core, gqc_core = scan_fasta_gc_counts(str(fasta), specs, bin_size)

    if len(placements) == 1 and placements[0][2] is None:
        gb_out = gb_core
        vb_out = vb_core
        gqc_out = gqc_core
    else:
        gb_out = np.empty(starts.size, dtype=np.uint32)
        vb_out = np.empty(starts.size, dtype=np.uint32)
        gqc_out = np.empty((starts.size, NUM_GC_QUANTILES), dtype=np.uint32)
        for dst_slice, src_slice, bin_idx in placements:
            c_gb = gb_core[src_slice]
            c_vb = vb_core[src_slice]
            c_gqc = gqc_core[src_slice]
            gb_out[dst_slice] = c_gb if bin_idx is None else c_gb[bin_idx]
            vb_out[dst_slice] = c_vb if bin_idx is None else c_vb[bin_idx]
            gqc_out[dst_slice] = c_gqc if bin_idx is None else c_gqc[bin_idx]

    return counts_to_gc_arrays(gb_out, vb_out, gqc_out, ends - starts)


def _load_ccnv_gc(
    path: Path,
    contigs: Sequence[str],
    starts: NDArray[np.int64],
    ends: NDArray[np.int64],
) -> tuple[NDArray[np.float64], NDArray[np.bool_], NDArray[np.float32]]:
    """Load pre-parsed ccnv GC track Parquet with exact or integer-multiple coarsening."""
    resolved = path.expanduser()
    if not resolved.is_file():
        raise CovariateError(f"GC track file not found: {resolved}")

    specs, target_bin_size, placements = _extract_contig_grid(contigs, starts, ends)
    try:
        table, meta = read_gc_track_parquet(resolved)
    except (SchemaError, pa.ArrowException, OSError) as error:
        raise CovariateError(
            f"failed to read ccnv GC track {resolved}: {error}"
        ) from error

    if starts.size == 0:
        return counts_to_gc_arrays(
            np.empty(0, dtype=np.uint64),
            np.empty(0, dtype=np.uint64),
            np.empty((0, NUM_GC_QUANTILES), dtype=np.uint64),
            np.empty(0, dtype=np.int64),
        )

    lookup = ContigLookup.from_names(meta.contig_order)
    resolved_entries: list[tuple[str, int, str, slice, NDArray[np.intp] | None]] = []
    for (cname, req_len), (dst_slice, _, bin_idx) in zip(
        specs, placements, strict=True
    ):
        track_cname = lookup.resolve(cname)
        if track_cname is not None:
            resolved_entries.append((cname, req_len, track_cname, dst_slice, bin_idx))

    if not resolved_entries:
        raise CovariateError(f"GC track {resolved} contains none of the target contigs")

    single_bin_full_grid = all(
        dst_slice.stop - dst_slice.start == 1 and bin_idx is None
        for dst_slice, _, bin_idx in placements
    ) and all(
        req_len == meta.contig_lengths[track_cname]
        for _, req_len, track_cname, _, _ in resolved_entries
    )

    factor = 0
    if not single_bin_full_grid:
        if target_bin_size < meta.bin_size:
            raise CovariateError(
                f"cannot upsample GC track {resolved} from {meta.bin_size} bp to finer "
                f"{target_bin_size} bp; regenerate with --bin-size <= {target_bin_size} "
                "or pass the FASTA directly"
            )
        if target_bin_size % meta.bin_size != 0:
            raise CovariateError(
                f"target bin size {target_bin_size} bp is not an integer multiple of "
                f"GC track {resolved} bin size {meta.bin_size} bp; regenerate with a "
                "compatible --bin-size or pass the FASTA directly"
            )
        factor = target_bin_size // meta.bin_size

    src_gb = table.column("gc_bases").combine_chunks().to_numpy(zero_copy_only=False)
    src_vb = table.column("valid_bases").combine_chunks().to_numpy(zero_copy_only=False)
    src_gqc = fixed_size_list_to_numpy(
        table.column("gc_quantile_counts"), NUM_GC_QUANTILES, np.uint32
    )

    contig_offsets: dict[str, int] = {}
    offset = 0
    for c_name in meta.contig_order:
        contig_offsets[c_name] = offset
        offset += (meta.contig_lengths[c_name] + meta.bin_size - 1) // meta.bin_size

    out_gb = np.zeros(starts.size, dtype=np.uint64)
    out_vb = np.zeros(starts.size, dtype=np.uint64)
    out_gqc = np.zeros((starts.size, NUM_GC_QUANTILES), dtype=np.uint64)

    for cname, req_len, track_cname, dst_slice, bin_idx in resolved_entries:
        row_s = contig_offsets[track_cname]
        track_len = meta.contig_lengths[track_cname]
        if req_len > track_len or (
            req_len < track_len and req_len % meta.bin_size != 0
        ):
            raise CovariateError(
                f"GC track {resolved} contig {track_cname!r} length {track_len} "
                f"is incompatible with target contig {cname!r} length {req_len}"
            )
        n_src_needed = (req_len + meta.bin_size - 1) // meta.bin_size
        c_gb = src_gb[row_s : row_s + n_src_needed]
        c_vb = src_vb[row_s : row_s + n_src_needed]
        c_gqc = src_gqc[row_s : row_s + n_src_needed]
        if single_bin_full_grid:
            out_gb[dst_slice] = np.sum(c_gb, dtype=np.uint64)
            out_vb[dst_slice] = np.sum(c_vb, dtype=np.uint64)
            out_gqc[dst_slice] = np.sum(c_gqc, axis=0, dtype=np.uint64)
            continue
        if factor == 1:
            t_gb = c_gb
            t_vb = c_vb
            t_gqc = c_gqc
        else:
            r_idx = np.arange(0, n_src_needed, factor, dtype=np.int64)
            t_gb = np.add.reduceat(c_gb, r_idx, dtype=np.uint64)
            t_vb = np.add.reduceat(c_vb, r_idx, dtype=np.uint64)
            t_gqc = np.add.reduceat(c_gqc, r_idx, axis=0, dtype=np.uint64)
        out_gb[dst_slice] = t_gb if bin_idx is None else t_gb[bin_idx]
        out_vb[dst_slice] = t_vb if bin_idx is None else t_vb[bin_idx]
        out_gqc[dst_slice] = t_gqc if bin_idx is None else t_gqc[bin_idx]

    return counts_to_gc_arrays(out_gb, out_vb, out_gqc, ends - starts)


def _load_bed_gc(
    path: Path,
    contigs: Sequence[str],
    starts: NDArray[np.int64],
    ends: NDArray[np.int64],
) -> NDArray[np.float64]:
    """Stream overlap-weighted per-bin GC fractions from a 0-based half-open BED/bedGraph/TSV file."""
    resolved = path.expanduser()
    if not resolved.is_file():
        raise CovariateError(f"GC track file not found: {resolved}")

    specs, bin_size, placements = _extract_contig_grid(contigs, starts, ends)
    if starts.size == 0:
        return np.empty(0, dtype=np.float64)

    total_core = placements[-1][1].stop
    weighted_sum = np.zeros(total_core, dtype=np.float64)
    covered_len = np.zeros(total_core, dtype=np.float64)
    target_info = {
        cname: (src_slice.start, contig_len)
        for (cname, contig_len), (_, src_slice, _) in zip(
            specs, placements, strict=True
        )
    }
    lookup = ContigLookup.from_names(target_info.keys())
    chrom_cache: dict[str, tuple[int, int] | None] = {}
    matched_any = False
    checked_header = False
    bin_len_f = float(bin_size)
    is_gz = resolved.suffix.lower() in _GZ_SUFFIXES or _has_gzip_magic(resolved)
    open_fn = gzip.open if is_gz else open
    try:
        with open_fn(resolved, "rt", encoding="utf-8") as fh:
            for raw_line in fh:
                line = raw_line.strip()
                if _is_ucsc_header_line(line):
                    continue
                parts = line.split()
                if len(parts) < 4:
                    raise CovariateError(f"{resolved}: expected at least 4 columns")
                if not checked_header:
                    checked_header = True
                    if not parts[1].lstrip("-").isdigit():
                        continue
                try:
                    s_val = int(parts[1])
                    e_val = int(parts[2])
                    gc_val = float(parts[3])
                except ValueError as error:
                    raise CovariateError(
                        f"{resolved}: invalid numeric coordinate or GC value"
                    ) from error
                if not (
                    _INT64_MIN <= s_val <= _INT64_MAX
                    and _INT64_MIN <= e_val <= _INT64_MAX
                ):
                    raise CovariateError(
                        f"{resolved}: invalid numeric coordinate or GC value"
                    )
                raw_chrom = parts[0]
                if raw_chrom in chrom_cache:
                    info = chrom_cache[raw_chrom]
                else:
                    resolved_cname = lookup.resolve(raw_chrom)
                    info = (
                        target_info[resolved_cname]
                        if resolved_cname is not None
                        else None
                    )
                    chrom_cache[raw_chrom] = info
                if info is None:
                    continue
                matched_any = True
                if not math.isfinite(gc_val) or e_val <= s_val:
                    continue
                core_start, contig_len = info
                clamped_s = max(s_val, 0)
                clamped_e = min(e_val, contig_len)
                if clamped_e <= clamped_s:
                    continue
                b0 = clamped_s // bin_size
                b1 = (clamped_e - 1) // bin_size
                if b0 == b1:
                    ov = float(clamped_e - clamped_s)
                    idx = core_start + b0
                    weighted_sum[idx] += ov * gc_val
                    covered_len[idx] += ov
                else:
                    ov0 = float((b0 + 1) * bin_size - clamped_s)
                    i0 = core_start + b0
                    weighted_sum[i0] += ov0 * gc_val
                    covered_len[i0] += ov0
                    if b1 - b0 > 1:
                        mid = slice(i0 + 1, core_start + b1)
                        weighted_sum[mid] += bin_len_f * gc_val
                        covered_len[mid] += bin_len_f
                    ov1 = float(clamped_e - b1 * bin_size)
                    i1 = core_start + b1
                    weighted_sum[i1] += ov1 * gc_val
                    covered_len[i1] += ov1
    except (OSError, EOFError, zlib.error, UnicodeDecodeError) as error:
        raise CovariateError(f"failed to read GC track {resolved}: {error}") from error

    if not matched_any:
        raise CovariateError(f"GC track {resolved} contains none of the target contigs")

    core_vals = np.full(total_core, np.nan, dtype=np.float64)
    has_cov = covered_len > 0.0
    core_vals[has_cov] = weighted_sum[has_cov] / covered_len[has_cov]
    if len(placements) == 1 and placements[0][2] is None:
        return core_vals
    out = np.empty(starts.size, dtype=np.float64)
    for dst_slice, src_slice, bin_idx in placements:
        chunk = core_vals[src_slice]
        out[dst_slice] = chunk if bin_idx is None else chunk[bin_idx]
    return out


_GC_EXT_KINDS: Final[dict[str, str]] = {
    **dict.fromkeys(_CCNV_SUFFIXES, "ccnv"),
    **dict.fromkeys(_FASTA_SUFFIXES, "fasta"),
    **dict.fromkeys(_BIGWIG_SUFFIXES, "bigwig"),
    **dict.fromkeys(_BED_SUFFIXES, "bed"),
}
_UNSUPPORTED_GC_EXT_MSG: Final[str] = (
    "unsupported GC track extension for {path}; expected ccnv GC track "
    "(.gc.ccnv/.ccnv), BigWig (.bw/.bigWig), BED (.bed/.bed.gz), or FASTA (.fa/.fasta/.fna)"
)
_COMPRESSED_GC_ERRS: Final[dict[str, str]] = {
    "fasta": "compressed FASTA GC track {path} is not supported; decompress first or pass a BED.gz/BigWig track",
    "bigwig": "compressed BigWig GC track {path} is not supported; decompress first",
    "ccnv": "compressed ccnv GC track {path} is not supported; pass the uncompressed .gc.ccnv Parquet file directly",
}


def _classify_suffixes(sfx: list[str], path: Path) -> str | None:
    if not sfx or sfx[-1] == ".dat":
        return None
    if sfx[-1] in _GZ_SUFFIXES:
        inner = _GC_EXT_KINDS.get(sfx[-2] if len(sfx) >= 2 else "")
        if inner == "bed":
            return "bed"
        raise CovariateError(
            _COMPRESSED_GC_ERRS.get(inner or "", _UNSUPPORTED_GC_EXT_MSG).format(
                path=path
            )
        )
    if (kind := _GC_EXT_KINDS.get(sfx[-1])) is not None:
        return kind
    raise CovariateError(_UNSUPPORTED_GC_EXT_MSG.format(path=path))


def _classify_gc_source(path: Path) -> str:
    """Identify whether a GC track path is ccnv Parquet, FASTA, BigWig, or BED/TSV."""
    expanded = path.expanduser()
    exp_sfx = [s.lower() for s in expanded.suffixes]
    kind = _classify_suffixes(exp_sfx, path)
    if kind is None and expanded.is_symlink():
        kind = _classify_suffixes(
            [s.lower() for s in expanded.resolve().suffixes], path
        )
    if kind is not None:
        return kind
    if expanded.is_file():
        with expanded.open("rb") as fh:
            head = fh.read(4)
        if head == b"PAR1":
            return "ccnv"
        if head in (b"\x26\xfc\x8f\x88", b"\x88\x8f\xfc\x26"):
            return "bigwig"
        return "fasta" if head.startswith(b">") else "bed"
    if not exp_sfx:
        return "bed"
    raise CovariateError(_UNSUPPORTED_GC_EXT_MSG.format(path=path))


def load_gc_track(
    path: Path,
    contigs: Sequence[str],
    starts: NDArray[np.int64],
    ends: NDArray[np.int64],
) -> tuple[NDArray[np.float64], NDArray[np.bool_], NDArray[np.float32] | None]:
    """Load per-bin GC content in [0, 1], N-base mask, and optional 8-band GC quantiles."""
    kind = _classify_gc_source(path)
    gc_quantiles: NDArray[np.float32] | None = None
    if kind == "ccnv":
        gc, n_mask, gc_quantiles = _load_ccnv_gc(path, contigs, starts, ends)
    elif kind == "fasta":
        gc, n_mask, gc_quantiles = _compute_fasta_gc(path, contigs, starts, ends)
    elif kind == "bigwig":
        gc = _load_bigwig_intervals(path, contigs, starts, ends, label="GC")
        n_mask = ~np.isfinite(gc)
    else:
        gc = _load_bed_gc(path, contigs, starts, ends)
        n_mask = ~np.isfinite(gc)

    finite = np.isfinite(gc)
    if np.any(finite):
        fv = gc[finite]
        med = float(np.median(fv))
        if 1.0 < med <= 100.0 + 1e-5 and float(np.percentile(fv, 99)) <= 100.0 + 1e-5:
            fv = fv / 100.0
        fv = np.where((fv >= -1e-5) & (fv <= 1.0 + 1e-5), np.clip(fv, 0.0, 1.0), fv)
        gc[finite] = fv
        invalid_range = np.zeros(gc.shape, dtype=np.bool_)
        invalid_range[finite] = (fv < 0.0) | (fv > 1.0)
        gc[invalid_range] = np.nan
        n_mask |= invalid_range

    logger.debug(
        "loaded GC track %s (%s): %d/%d valid bins",
        path,
        kind,
        int(np.count_nonzero(np.isfinite(gc) & ~n_mask)),
        gc.size,
    )
    return gc, n_mask, gc_quantiles


def _parse_cytoband_lines(
    lines: Iterable[str],
    contig_lengths: Mapping[str, int] | None = None,
) -> tuple[Cytoband, ...]:
    """Parse UCSC cytoband lines, optionally clamping and aligning to target contigs."""
    lookup = (
        ContigLookup.from_names(contig_lengths.keys())
        if contig_lengths is not None
        else None
    )
    bands: list[Cytoband] = []
    for raw_line in lines:
        line = raw_line.strip()
        if _is_ucsc_header_line(line):
            continue
        fields = line.split("\t") if "\t" in line else line.split()
        if len(fields) < 4:
            continue
        if lookup is not None and contig_lengths is not None:
            canonical = lookup.resolve(fields[0])
            if canonical is None:
                continue
        else:
            canonical = fields[0]
        try:
            start = int(fields[1])
            end = int(fields[2])
        except ValueError:
            continue
        if contig_lengths is not None:
            max_len = contig_lengths[canonical]
            start = max(0, min(start, max_len))
            end = max(0, min(end, max_len))
        else:
            start = max(0, start)
        if end <= start:
            continue
        name = fields[3]
        stain = fields[4] if len(fields) >= 5 else "gneg"
        bands.append(
            Cytoband(
                contig=canonical,
                start=start,
                end=end,
                name=name,
                stain=stain,
            )
        )
    return tuple(
        sorted(bands, key=lambda b: (natural_sort_key(b.contig), b.start, b.end))
    )


def load_cytobands_track(
    path: Path, contig_lengths: Mapping[str, int]
) -> tuple[Cytoband, ...]:
    """Parse a UCSC cytoband BED/TSV file (.txt, .bed, or .gz) aligned to contigs."""
    resolved = Path(path).expanduser()
    if not resolved.is_file():
        raise CovariateError(f"cytobands file not found: {resolved}")

    is_gz = resolved.suffix.lower() in _GZ_SUFFIXES or _has_gzip_magic(resolved)
    open_fn = gzip.open if is_gz else open
    try:
        with open_fn(resolved, "rt", encoding="utf-8") as handle:
            return _parse_cytoband_lines(handle, contig_lengths)
    except (OSError, EOFError, UnicodeDecodeError, zlib.error) as error:
        raise CovariateError(f"failed to read cytobands {resolved}: {error}") from error


@functools.cache
def _load_bundled_hg38_cytobands() -> tuple[
    Mapping[str, tuple[Cytoband, ...]], Mapping[str, int], ContigLookup
]:
    """Load and index the bundled UCSC GRCh38 cytoband table once per process."""
    resource = importlib.resources.files("ccnv.io").joinpath(
        BUNDLED_HG38_CYTOBANDS_RESOURCE
    )
    try:
        with (
            resource.open("rb") as raw_stream,
            gzip.open(raw_stream, "rt", encoding="utf-8") as handle,
        ):
            parsed = _parse_cytoband_lines(handle)
    except (OSError, EOFError, UnicodeDecodeError, zlib.error) as error:
        raise CovariateError(
            f"failed to read bundled GRCh38 cytobands: {error}"
        ) from error

    if not parsed:
        raise CovariateError("bundled GRCh38 cytobands table is empty")

    grouped: dict[str, list[Cytoband]] = {}
    lengths: dict[str, int] = {}
    for band in parsed:
        grouped.setdefault(band.contig, []).append(band)
        prev_end = lengths.get(band.contig, 0)
        if band.end > prev_end:
            lengths[band.contig] = band.end

    by_contig = MappingProxyType(
        {contig: tuple(items) for contig, items in grouped.items()}
    )
    frozen_lengths = MappingProxyType(lengths)
    return by_contig, frozen_lengths, ContigLookup.from_names(frozen_lengths.keys())


def _matches_bundled_hg38_layout(
    contig_lengths: Mapping[str, int],
    hg38_lengths: Mapping[str, int],
    hg38_lookup: ContigLookup,
) -> bool:
    """Return True when >=1 canonical contig matches hg38 length and none conflict."""
    canonical_matches = 0
    for name, length in contig_lengths.items():
        if not is_canonical_contig(name):
            continue
        resolved = hg38_lookup.resolve(name)
        if (
            resolved is None
            or not is_canonical_contig(resolved)
            or length != hg38_lengths.get(resolved)
        ):
            return False
        canonical_matches += 1
    return canonical_matches > 0


def load_default_cytobands_track(
    contig_lengths: Mapping[str, int],
    *,
    target_contigs: Iterable[str] | None = None,
) -> tuple[Cytoband, ...] | None:
    """Return bundled GRCh38 cytobands when canonical contigs match hg38 lengths."""
    if isinstance(target_contigs, (str, bytes)):
        raise TypeError("target_contigs must be an iterable of contig names, not str")
    if not contig_lengths:
        return None

    by_contig, hg38_lengths, hg38_lookup = _load_bundled_hg38_cytobands()
    if not _matches_bundled_hg38_layout(contig_lengths, hg38_lengths, hg38_lookup):
        return None

    emit_names = (
        tuple(dict.fromkeys(target_contigs))
        if target_contigs is not None
        else tuple(contig_lengths.keys())
    )
    bands: list[Cytoband] = []
    for sample_contig in emit_names:
        sample_len = contig_lengths.get(sample_contig, 0)
        if sample_len <= 0:
            continue
        resolved = hg38_lookup.resolve(sample_contig)
        if resolved is None or hg38_lengths.get(resolved) != sample_len:
            continue
        for band in by_contig[resolved]:
            bands.append(
                band
                if band.contig == sample_contig
                else replace(band, contig=sample_contig)
            )

    return tuple(
        sorted(bands, key=lambda b: (natural_sort_key(b.contig), b.start, b.end))
    )


def validate_uncompressed_fasta(fasta_path: Path | str) -> Path:
    """Validate that ``fasta_path`` exists and is not gzip-compressed."""
    return _ensure_uncompressed_file(
        fasta_path,
        compressed_msg=(
            f"compressed FASTA {fasta_path} is not supported; decompress first"
        ),
        missing_msg="FASTA not found: {path}",
        missing_exc=ReferenceError,
    )


def finalize_fasta_contigs(
    pairs: Sequence[tuple[str, int]],
    fasta_label: Path | str,
    *,
    all_contigs: bool = False,
) -> dict[str, int]:
    """Validate raw FASTA ``(contig, length)`` pairs and select target layout."""
    if not pairs:
        raise ReferenceError(f"{fasta_label} declares no contigs")
    if any(length <= 0 for _, length in pairs):
        raise ReferenceError(f"{fasta_label} contains non-positive contig lengths")
    if len({name for name, _ in pairs}) != len(pairs):
        raise ReferenceError(f"{fasta_label} declares duplicate contig names")
    try:
        selected = select_layout(pairs, all_contigs=all_contigs)
    except ExtractError as error:
        raise CovariateError(f"{fasta_label}: {error}") from error
    if not selected:
        raise ReferenceError(
            f"{fasta_label} declares no canonical chromosomes; "
            "pass --all-contigs to include every contig"
        )
    return dict(selected)


def read_fasta_contigs(
    fasta_path: Path | str,
    *,
    all_contigs: bool = False,
) -> dict[str, int]:
    """Read contig names and lengths from a FASTA file and select canonical layout."""
    fasta = validate_uncompressed_fasta(fasta_path)
    try:
        pairs = read_fasta_contigs_core(str(fasta))
    except (CovariateError, OSError) as error:
        raise ReferenceError(f"failed to read FASTA {fasta}: {error}") from error
    return finalize_fasta_contigs(pairs, fasta, all_contigs=all_contigs)
