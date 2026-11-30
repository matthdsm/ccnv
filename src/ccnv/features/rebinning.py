"""Vectorized sample sketch coarsening across nested and non-nested bin grids."""

from __future__ import annotations

import logging
from dataclasses import replace

import numpy as np
from numpy.typing import NDArray

from ccnv.features.binning import bin_intervals, rebin_counts
from ccnv.models import (
    BinCompatibilityError,
    InvalidInputError,
    SampleBuffers,
    SampleMetadata,
)

logger = logging.getLogger(__name__)

__all__ = [
    "rebin_sample_buffers",
]

type _MomentChannels = tuple[
    NDArray[np.uint64] | NDArray[np.float64],
    NDArray[np.uint64],
    NDArray[np.uint64],
    NDArray[np.uint64],
    NDArray[np.uint64] | None,
]


def _validate_rebin_target(meta: SampleMetadata, target_bin_size: int) -> None:
    if (
        not isinstance(target_bin_size, int)
        or isinstance(target_bin_size, bool)
        or target_bin_size <= 0
    ):
        raise InvalidInputError(
            f"target_bin_size must be a positive integer, got {target_bin_size!r}"
        )
    if target_bin_size < meta.bin_size:
        raise BinCompatibilityError(
            f"cannot upsample sample sketch from {meta.bin_size} bp "
            f"to finer {target_bin_size} bp"
        )


def _saturate_u32(arr: NDArray[np.uint64]) -> NDArray[np.uint32]:
    return np.minimum(arr, np.uint64(np.iinfo(np.uint32).max)).astype(np.uint32)


def _nested_reduceat_indices(meta: SampleMetadata, factor: int) -> NDArray[np.int64]:
    if not meta.contig_order:
        return np.empty(0, dtype=np.int64)
    parts: list[NDArray[np.int64]] = []
    off = 0
    for name in meta.contig_order:
        src_n = (meta.contig_lengths[name] + meta.bin_size - 1) // meta.bin_size
        parts.append(off + np.arange(0, src_n, factor, dtype=np.int64))
        off += src_n
    return np.concatenate(parts)


def _non_nested_count_coarsen(
    meta: SampleMetadata,
    count: NDArray[np.uint32] | NDArray[np.float64],
    target_bin_size: int,
) -> NDArray[np.uint64] | NDArray[np.float64]:
    is_float_count = bool(np.issubdtype(count.dtype, np.floating))
    if not meta.contig_order:
        return np.empty(0, dtype=np.float64 if is_float_count else np.uint64)
    dst_f_parts: list[NDArray[np.float64]] = []
    dst_u_parts: list[NDArray[np.uint64]] = []
    off = 0
    for name in meta.contig_order:
        length = meta.contig_lengths[name]
        src_n = (length + meta.bin_size - 1) // meta.bin_size
        dst_n = (length + target_bin_size - 1) // target_bin_size
        c_slice = count[off : off + src_n]
        off += src_n
        src_ends = np.minimum(
            np.arange(1, src_n + 1, dtype=np.int64) * meta.bin_size, length
        ).astype(np.float64)
        dst_ends = np.minimum(
            np.arange(1, dst_n + 1, dtype=np.int64) * target_bin_size, length
        ).astype(np.float64)
        knots_x = np.concatenate((np.array([0.0]), src_ends))
        knots_y = np.concatenate(
            (np.array([0.0]), np.cumsum(c_slice, dtype=np.float64))
        )
        interp_cum = np.interp(dst_ends, knots_x, knots_y)
        if is_float_count:
            dst_f_parts.append(
                np.maximum(0.0, np.diff(np.concatenate((np.array([0.0]), interp_cum))))
            )
        else:
            rounded_cum = np.rint(interp_cum).astype(np.int64)
            dst_u_parts.append(
                np.maximum(
                    0,
                    np.diff(
                        np.concatenate((np.array([0], dtype=np.int64), rounded_cum))
                    ),
                ).astype(np.uint64)
            )
    return (
        np.concatenate(dst_f_parts) if is_float_count else np.concatenate(dst_u_parts)
    )


def _coarsen_moment_channels(
    meta: SampleMetadata,
    count: NDArray[np.uint32] | NDArray[np.float64],
    paired_count: NDArray[np.uint32],
    frag_len_sum: NDArray[np.uint64],
    endpoint_count: NDArray[np.uint32],
    frag_bands: NDArray[np.uint32] | None,
    target_bin_size: int,
) -> _MomentChannels:
    """Coarsen the 5 Fisher moment channels preserving full uint64/float64 sums."""
    _validate_rebin_target(meta, target_bin_size)
    is_float_count = bool(np.issubdtype(count.dtype, np.floating))
    if target_bin_size == meta.bin_size:
        dst_same_count: NDArray[np.uint64] | NDArray[np.float64] = (
            np.asarray(count, dtype=np.float64)
            if is_float_count
            else count.astype(np.uint64, copy=False)
        )
        return (
            dst_same_count,
            paired_count.astype(np.uint64, copy=False),
            frag_len_sum.astype(np.uint64, copy=False),
            endpoint_count.astype(np.uint64, copy=False),
            frag_bands.astype(np.uint64, copy=False)
            if frag_bands is not None
            else None,
        )

    if target_bin_size % meta.bin_size == 0:
        r_idx = _nested_reduceat_indices(meta, target_bin_size // meta.bin_size)
        dst_nested_count: NDArray[np.uint64] | NDArray[np.float64] = (
            np.add.reduceat(np.asarray(count, dtype=np.float64), r_idx)
            if is_float_count
            else np.add.reduceat(np.asarray(count, dtype=np.uint64), r_idx)
        )
        dst_bands = (
            np.add.reduceat(frag_bands.astype(np.uint64, copy=False), r_idx, axis=0)
            if frag_bands is not None
            else None
        )
        return (
            dst_nested_count,
            np.add.reduceat(paired_count.astype(np.uint64, copy=False), r_idx),
            np.add.reduceat(frag_len_sum, r_idx).astype(np.uint64, copy=False),
            np.add.reduceat(endpoint_count.astype(np.uint64, copy=False), r_idx),
            dst_bands,
        )

    if meta.paired_end or np.any(paired_count > 0) or np.any(endpoint_count > 0):
        logger.warning(
            "Non-nested sample rebinning (%d bp -> %d bp) clears fragmentomic "
            "channels and ccnv.fragmentomics metadata.",
            meta.bin_size,
            target_bin_size,
        )
    dst_counts = _non_nested_count_coarsen(meta, count, target_bin_size)
    zeros = np.zeros(int(dst_counts.shape[0]), dtype=np.uint64)
    return (dst_counts, zeros, zeros, zeros, None)


def rebin_sample_buffers(bufs: SampleBuffers, target_bin_size: int) -> SampleBuffers:
    """Coarsen in-memory NumPy SampleBuffers without building a PyArrow Table."""
    meta = bufs.meta
    _validate_rebin_target(meta, target_bin_size)
    if target_bin_size == meta.bin_size:
        return bufs

    is_float_count = bool(np.issubdtype(bufs.count.dtype, np.floating))
    if target_bin_size % meta.bin_size == 0:
        r_idx = _nested_reduceat_indices(meta, target_bin_size // meta.bin_size)
        dst_bands = (
            _saturate_u32(
                np.add.reduceat(
                    bufs.frag_bands.astype(np.uint64, copy=False), r_idx, axis=0
                )
            )
            if bufs.frag_bands is not None
            else None
        )
        dst_count: NDArray[np.uint32] | NDArray[np.float64] = (
            np.add.reduceat(np.asarray(bufs.count, dtype=np.float64), r_idx)
            if is_float_count
            else _saturate_u32(
                np.add.reduceat(np.asarray(bufs.count, dtype=np.uint64), r_idx)
            )
        )
        dst_kappa: NDArray[np.float32] | None = None
        if bufs.kappa_frag is not None:
            c_f64 = np.asarray(bufs.count, dtype=np.float64)
            kf_f64 = np.asarray(bufs.kappa_frag, dtype=np.float64)
            c_pos = np.where(np.isfinite(c_f64) & (c_f64 > 0.0), c_f64, 0.0)
            kf_pos = np.where(np.isfinite(kf_f64) & (kf_f64 > 0.0), kf_f64, 1.0)
            num_k = np.add.reduceat(c_pos * kf_pos, r_idx)
            den_k = np.add.reduceat(c_pos, r_idx)
            dst_kappa = np.where(
                den_k > 0.0, num_k / np.maximum(den_k, 1e-12), 1.0
            ).astype(np.float32)
        return SampleBuffers(
            meta=replace(meta, bin_size=target_bin_size),
            count=dst_count,
            paired_count=_saturate_u32(
                np.add.reduceat(bufs.paired_count.astype(np.uint64, copy=False), r_idx)
            ),
            frag_len_sum=np.add.reduceat(bufs.frag_len_sum, r_idx).astype(
                np.uint64, copy=False
            ),
            short_frag_count=_saturate_u32(
                np.add.reduceat(
                    bufs.short_frag_count.astype(np.uint64, copy=False), r_idx
                )
            ),
            endpoint_count=_saturate_u32(
                np.add.reduceat(
                    bufs.endpoint_count.astype(np.uint64, copy=False), r_idx
                )
            ),
            frag_gc_sum=np.add.reduceat(
                bufs.frag_gc_sum.astype(np.float64), r_idx
            ).astype(np.float32),
            frag_bands=dst_bands,
            kappa_frag=dst_kappa,
        )

    if (
        meta.paired_end
        or np.any(bufs.paired_count > 0)
        or np.any(bufs.endpoint_count > 0)
    ):
        logger.warning(
            "Non-nested sample rebinning (%d bp -> %d bp) clears fragmentomic "
            "channels and ccnv.fragmentomics metadata.",
            meta.bin_size,
            target_bin_size,
        )
    raw_dst = _non_nested_count_coarsen(meta, bufs.count, target_bin_size)
    dst_counts: NDArray[np.uint32] | NDArray[np.float64] = (
        np.asarray(raw_dst, dtype=np.float64)
        if is_float_count
        else _saturate_u32(np.asarray(raw_dst, dtype=np.uint64))
    )
    n_dst = int(dst_counts.size)
    non_nested_kappa: NDArray[np.float32] | None = None
    if bufs.kappa_frag is not None and meta.contig_order:
        num_k_parts: list[NDArray[np.float64]] = []
        den_k_parts: list[NDArray[np.float64]] = []
        off = 0
        for name in meta.contig_order:
            length = meta.contig_lengths[name]
            src_n = (length + meta.bin_size - 1) // meta.bin_size
            c_slice = bufs.count[off : off + src_n]
            k_slice = bufs.kappa_frag[off : off + src_n]
            off += src_n
            s_src, e_src = bin_intervals(length, meta.bin_size)
            s_dst, e_dst = bin_intervals(length, target_bin_size)
            c_f = np.asarray(c_slice, dtype=np.float64)
            k_f = np.asarray(k_slice, dtype=np.float64)
            c_p = np.where(np.isfinite(c_f) & (c_f > 0.0), c_f, 0.0)
            k_p = np.where(np.isfinite(k_f) & (k_f > 0.0), k_f, 1.0)
            num_k_parts.append(rebin_counts(s_src, e_src, c_p * k_p, s_dst, e_dst))
            den_k_parts.append(rebin_counts(s_src, e_src, c_p, s_dst, e_dst))
        num_all = np.concatenate(num_k_parts)
        den_all = np.concatenate(den_k_parts)
        has_pos = (dst_counts > 0) & (den_all > 0.0)
        non_nested_kappa = np.where(
            has_pos, num_all / np.maximum(den_all, 1e-12), 1.0
        ).astype(np.float32)
    return SampleBuffers(
        meta=replace(meta, bin_size=target_bin_size, fragmentomics=None),
        count=dst_counts,
        paired_count=np.zeros(n_dst, dtype=np.uint32),
        frag_len_sum=np.zeros(n_dst, dtype=np.uint64),
        short_frag_count=np.zeros(n_dst, dtype=np.uint32),
        endpoint_count=np.zeros(n_dst, dtype=np.uint32),
        frag_gc_sum=np.zeros(n_dst, dtype=np.float32),
        frag_bands=None,
        kappa_frag=non_nested_kappa,
    )
