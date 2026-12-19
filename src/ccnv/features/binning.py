"""Pure numeric array binning and coordinate redistribution routines."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from ccnv.models.domain import ContigLookup, contig_run_slices
from ccnv.models.exceptions import InvalidInputError, PredictError
from ccnv.models.metadata import SampleMetadata
from ccnv.models.schemas import reconstruct_sample_grid

__all__ = [
    "align_grid_indices",
    "align_sample_to_grid_indices",
    "bin_intervals",
    "build_coordinate_grid",
    "compute_bin_exposure",
    "rebin_counts",
    "rebin_counts_matrix",
    "rebin_counts_squared_weights",
]


def _align_contig_runs(
    src_runs: Mapping[str, Sequence[tuple[int, int]]],
    s_s: NDArray[np.int64],
    s_e: NDArray[np.int64],
    dst_contigs: Sequence[str] | NDArray[np.str_],
    d_s: NDArray[np.int64],
    d_e: NDArray[np.int64],
    *,
    allow_alias: bool,
    strict_branch: str | None,
) -> NDArray[np.int64]:
    lookup = ContigLookup.from_names(src_runs.keys()) if allow_alias else None
    dst_c_arr = np.asarray(dst_contigs, dtype=object)
    out = np.full(d_s.size, -1, dtype=np.int64)

    for d_name in dict.fromkeys(str(x) for x in dst_c_arr):
        s_name = (
            d_name
            if d_name in src_runs
            else (lookup.resolve(d_name) if lookup is not None else None)
        )
        d_mask = dst_c_arr == d_name
        if s_name is None or s_name not in src_runs:
            if strict_branch is not None:
                raise PredictError(
                    f"sample is missing reference bins for branch {strict_branch!r} on contig {d_name!r}"
                )
            continue

        runs = src_runs[s_name]
        if len(runs) == 1:
            lo, hi = runs[0]
            sub_idx: NDArray[np.int64] | None = None
            sub_s = s_s[lo:hi]
            sub_e = s_e[lo:hi]
        else:
            lo = 0
            sub_idx = np.concatenate(
                [np.arange(r_lo, r_hi, dtype=np.int64) for r_lo, r_hi in runs]
            )
            order = np.argsort(s_s[sub_idx], kind="mergesort")
            sub_idx = sub_idx[order]
            sub_s = s_s[sub_idx]
            sub_e = s_e[sub_idx]

        if sub_s.size == 0:
            if strict_branch is not None:
                raise PredictError(
                    f"sample has zero bins on contig {d_name!r} for branch {strict_branch!r}"
                )
            continue

        r_s = d_s[d_mask]
        r_e = d_e[d_mask]
        rel = np.searchsorted(sub_s, r_s)
        clipped = np.minimum(rel, sub_s.size - 1)
        matched = (rel < sub_s.size) & (sub_s[clipped] == r_s) & (sub_e[clipped] == r_e)
        if strict_branch is not None and not np.all(matched):
            raise PredictError(
                f"sample bin coordinates do not match reference branch {strict_branch!r} on contig {d_name!r}"
            )
        mapped = lo + rel if sub_idx is None else sub_idx[clipped]
        out[d_mask] = np.where(matched, mapped, -1)
    return out


def align_grid_indices(
    src_contigs: Sequence[str] | NDArray[np.str_],
    src_starts: NDArray[np.integer],
    src_ends: NDArray[np.integer],
    dst_contigs: Sequence[str] | NDArray[np.str_],
    dst_starts: NDArray[np.integer],
    dst_ends: NDArray[np.integer],
    *,
    allow_alias: bool = True,
    strict_branch: str | None = None,
) -> NDArray[np.int64]:
    """Map destination ``(contig, start, end)`` bins to source row indices (``-1`` if absent)."""
    s_s = np.asarray(src_starts, dtype=np.int64)
    s_e = np.asarray(src_ends, dtype=np.int64)
    d_s = np.asarray(dst_starts, dtype=np.int64)
    d_e = np.asarray(dst_ends, dtype=np.int64)
    if d_s.size == 0:
        return np.empty(0, dtype=np.int64)
    return _align_contig_runs(
        contig_run_slices(src_contigs),
        s_s,
        s_e,
        dst_contigs,
        d_s,
        d_e,
        allow_alias=allow_alias,
        strict_branch=strict_branch,
    )


def align_sample_to_grid_indices(
    sample_meta: SampleMetadata,
    dst_contigs: Sequence[str] | NDArray[np.str_],
    dst_starts: NDArray[np.integer],
    dst_ends: NDArray[np.integer],
    *,
    allow_alias: bool = False,
    strict_branch: str | None = None,
) -> NDArray[np.int64]:
    """Map destination ``(contig, start, end)`` bins to ``SampleBuffers`` row indices."""
    d_s = np.asarray(dst_starts, dtype=np.int64)
    d_e = np.asarray(dst_ends, dtype=np.int64)
    if d_s.size == 0:
        return np.empty(0, dtype=np.int64)

    _, _, s_starts_u32, s_ends_u32 = reconstruct_sample_grid(sample_meta)
    s_s = s_starts_u32.astype(np.int64, copy=False)
    s_e = s_ends_u32.astype(np.int64, copy=False)

    contig_runs: dict[str, tuple[tuple[int, int], ...]] = {}
    offset = 0
    for c_name in sample_meta.contig_order:
        c_bins = (
            sample_meta.contig_lengths[c_name] + sample_meta.bin_size - 1
        ) // sample_meta.bin_size
        contig_runs[c_name] = ((offset, offset + c_bins),)
        offset += c_bins

    return _align_contig_runs(
        contig_runs,
        s_s,
        s_e,
        dst_contigs,
        d_s,
        d_e,
        allow_alias=allow_alias,
        strict_branch=strict_branch,
    )


def compute_bin_exposure(
    starts: NDArray[np.integer],
    ends: NDArray[np.integer],
    bin_size: int,
) -> NDArray[np.float32]:
    """Compute geometric bin-width exposure a_i = (end_i - start_i) / bin_size."""
    if not isinstance(bin_size, int) or isinstance(bin_size, bool) or bin_size <= 0:
        raise InvalidInputError("bin_size must be a positive integer")
    s_arr = np.asarray(starts, dtype=np.int64)
    e_arr = np.asarray(ends, dtype=np.int64)
    if s_arr.ndim != 1 or s_arr.shape != e_arr.shape:
        raise InvalidInputError("starts and ends must be aligned 1D arrays")
    widths = e_arr - s_arr
    if np.any(widths < 0):
        raise InvalidInputError("bin widths cannot be negative")
    return (widths.astype(np.float64) / float(bin_size)).astype(np.float32)


def bin_intervals(
    length: int, bin_size: int
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Return 0-based half-open bin edges, keeping a partial last bin."""
    if length <= 0:
        raise InvalidInputError("contig length must be positive")
    if bin_size <= 0:
        raise InvalidInputError("bin_size must be a positive integer")
    n_bins = (length + bin_size - 1) // bin_size
    starts = np.arange(n_bins, dtype=np.int64) * np.int64(bin_size)
    ends = np.minimum(starts + np.int64(bin_size), np.int64(length))
    return starts, ends


def build_coordinate_grid(
    contigs_dict: Mapping[str, int],
    bin_size: int,
) -> tuple[tuple[str, ...], NDArray[np.int64], NDArray[np.int64], dict[str, int]]:
    """Construct genomic bin coordinate grid across ordered contigs."""
    contigs: list[str] = []
    starts: list[NDArray[np.int64]] = []
    ends: list[NDArray[np.int64]] = []
    contig_lengths: dict[str, int] = {}
    for name, raw_len in contigs_dict.items():
        length = int(raw_len)
        c_s, c_e = bin_intervals(length, bin_size)
        contigs.extend([name] * c_s.size)
        starts.append(c_s)
        ends.append(c_e)
        contig_lengths[name] = length
    start_arr = np.concatenate(starts) if starts else np.empty(0, dtype=np.int64)
    end_arr = np.concatenate(ends) if ends else np.empty(0, dtype=np.int64)
    return tuple(contigs), start_arr, end_arr, contig_lengths


def rebin_counts(
    source_starts: NDArray[np.int64],
    source_ends: NDArray[np.int64],
    source_counts: NDArray[np.floating] | NDArray[np.integer],
    target_starts: NDArray[np.int64],
    target_ends: NDArray[np.int64],
    round_cumulative: bool = False,
) -> NDArray[np.float64]:
    """Redistribute 1D binned counts from source intervals to target intervals.

    Both intervals must partition the same contig length [0, L].
    Coarsening sums nested bins; refining splits counts uniformly by overlap length.
    When ``round_cumulative`` is True, cumulative interpolated knots are rounded
    before differencing so integer read totals are conserved exactly.
    """
    if target_starts.size == 0:
        return np.empty(0, dtype=np.float64)
    if source_starts.size == 0:
        return np.zeros(target_starts.size, dtype=np.float64)
    if source_ends[-1] != target_ends[-1]:
        raise InvalidInputError(
            f"contig length mismatch: source ends at {source_ends[-1]}, "
            f"target ends at {target_ends[-1]}"
        )
    src_arr = np.asarray(source_counts)
    if (
        source_starts.size == target_starts.size
        and np.array_equal(source_starts, target_starts)
        and np.array_equal(source_ends, target_ends)
        and (not round_cumulative or np.issubdtype(src_arr.dtype, np.integer))
    ):
        return np.asarray(src_arr, dtype=np.float64).copy()

    source_knots = np.concatenate(([source_starts[0]], source_ends))
    source_cum = np.concatenate(([0.0], np.cumsum(src_arr, dtype=np.float64)))
    target_knots = np.concatenate(([target_starts[0]], target_ends))
    target_cum = np.interp(target_knots, source_knots, source_cum)
    if round_cumulative:
        target_cum = np.rint(target_cum)
    target_counts = np.diff(target_cum)
    return np.maximum(target_counts, 0.0)


def rebin_counts_squared_weights(
    source_starts: NDArray[np.int64],
    source_ends: NDArray[np.int64],
    source_values: NDArray[np.floating] | NDArray[np.integer],
    target_starts: NDArray[np.int64],
    target_ends: NDArray[np.int64],
) -> NDArray[np.float64]:
    """Accumulate sum_i W_ji^2 * v_i for overlap weights W_ji = |I_j cap S_i| / |S_i|."""
    n_dst = target_starts.size
    n_src = source_starts.size
    if n_dst == 0:
        return np.empty(0, dtype=np.float64)
    if n_src == 0:
        return np.zeros(n_dst, dtype=np.float64)
    if source_ends[-1] != target_ends[-1]:
        raise InvalidInputError(
            f"contig length mismatch: source ends at {source_ends[-1]}, "
            f"target ends at {target_ends[-1]}"
        )
    vals = np.asarray(source_values, dtype=np.float64)
    if (
        n_src == n_dst
        and np.array_equal(source_starts, target_starts)
        and np.array_equal(source_ends, target_ends)
    ):
        return np.maximum(vals.copy(), 0.0)

    out = np.zeros(n_dst, dtype=np.float64)
    src_w = np.maximum(source_ends - source_starts, 0).astype(np.float64)
    i = 0
    for j in range(n_dst):
        d_lo = int(target_starts[j])
        d_hi = int(target_ends[j])
        while i < n_src and int(source_ends[i]) <= d_lo:
            i += 1
        acc = 0.0
        k = i
        while k < n_src and int(source_starts[k]) < d_hi:
            if src_w[k] > 0.0:
                ov = min(d_hi, int(source_ends[k])) - max(d_lo, int(source_starts[k]))
                if ov > 0:
                    w = float(ov) / float(src_w[k])
                    acc += w * w * float(vals[k])
            k += 1
        out[j] = max(acc, 0.0)
    return out


def rebin_counts_matrix(
    counts: NDArray[np.floating],
    contigs: Sequence[str],
    starts: NDArray[np.int64],
    ends: NDArray[np.int64],
    contig_lengths: Mapping[str, int],
    source_bin_size: int,
    target_bin_size: int,
    *,
    max_batch_memory_mb: int | None = None,
    scratch_dir: Path | None = None,
) -> tuple[
    NDArray[np.float64] | NDArray[np.float32],
    tuple[str, ...],
    NDArray[np.int64],
    NDArray[np.int64],
]:
    """Rescale a 2D binned count matrix across contigs to target_bin_size."""
    if target_bin_size <= 0:
        raise InvalidInputError("target_bin_size must be a positive integer")
    n_samples = int(counts.shape[1])
    runs_by_contig = contig_run_slices(contigs)
    contig_slices: dict[str, tuple[int, int]] = {}
    for c_name, runs in runs_by_contig.items():
        if len(runs) > 1:
            raise InvalidInputError(f"non-contiguous runs for contig {c_name!r}")
        contig_slices[c_name] = runs[0]

    is_nested = (
        source_bin_size > 0
        and target_bin_size > source_bin_size
        and (target_bin_size % source_bin_size == 0)
    )
    k = target_bin_size // source_bin_size if is_nested else 0
    new_c: list[str] = []
    new_s: list[NDArray[np.int64]] = []
    new_e: list[NDArray[np.int64]] = []
    contig_targets: list[tuple[str, NDArray[np.int64], NDArray[np.int64], int]] = []
    total_dst_bins = 0

    for c_name, c_len in contig_lengths.items():
        t_starts, t_ends = bin_intervals(int(c_len), target_bin_size)
        new_c.extend([c_name] * t_starts.size)
        new_s.append(t_starts)
        new_e.append(t_ends)
        contig_targets.append((c_name, t_starts, t_ends, total_dst_bins))
        total_dst_bins += int(t_starts.size)

    spill_f32 = max_batch_memory_mb is not None and counts.dtype == np.float32
    if spill_f32:
        from ccnv.models.buffers import alloc_f32_matrix, close_memmap

        out_counts: NDArray[np.float64] | NDArray[np.float32] = alloc_f32_matrix(
            total_dst_bins,
            n_samples,
            int(max_batch_memory_mb),
            scratch_dir=scratch_dir,
            order="F",
            zero_init=True,
        )
    else:
        out_counts = np.zeros((total_dst_bins, n_samples), dtype=np.float64)

    try:
        for c_name, t_starts, t_ends, dst_off in contig_targets:
            span = contig_slices.get(c_name)
            if span is None or t_starts.size == 0 or n_samples == 0:
                continue
            lo, hi = span
            src_s = starts[lo:hi]
            src_e = ends[lo:hi]
            is_part = (
                src_s.size > 0
                and src_s[0] == 0
                and src_e[-1] == t_ends[-1]
                and np.array_equal(src_s[1:], src_e[:-1])
            )
            if not is_part:
                c_len = contig_lengths[c_name]
                raise InvalidInputError(
                    f"source intervals on {c_name!r} do not partition [0, {c_len}]"
                )
            src_rows = max(int(src_s.size), 1)
            col_step = max(1, (64 * 1024 * 1024) // (src_rows * 8))
            nested_ok = is_nested and ((src_s.size + k - 1) // k == t_starts.size)
            cut = np.arange(0, src_s.size, k, dtype=np.int64) if nested_ok else None
            dst_end = dst_off + int(t_starts.size)
            for j0 in range(0, n_samples, col_step):
                j1 = min(n_samples, j0 + col_step)
                block = np.asarray(counts[lo:hi, j0:j1], dtype=np.float64)
                if cut is not None:
                    t_chunk = np.add.reduceat(block, cut, axis=0)
                else:
                    t_chunk = np.column_stack(
                        [
                            rebin_counts(src_s, src_e, block[:, j], t_starts, t_ends)
                            for j in range(block.shape[1])
                        ]
                    )
                out_counts[dst_off:dst_end, j0:j1] = (
                    t_chunk.astype(np.float32, copy=False) if spill_f32 else t_chunk
                )
    except BaseException:
        if spill_f32:
            close_memmap(out_counts)
        raise

    out_starts = np.concatenate(new_s) if new_s else np.empty(0, dtype=np.int64)
    out_ends = np.concatenate(new_e) if new_e else np.empty(0, dtype=np.int64)
    return out_counts, tuple(new_c), out_starts, out_ends
