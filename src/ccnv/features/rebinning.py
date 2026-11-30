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
)

logger = logging.getLogger(__name__)

__all__ = [
    "rebin_sample_buffers",
]


def _validate_target_bin_size(target_bin_size: int) -> None:
    if (
        not isinstance(target_bin_size, int)
        or isinstance(target_bin_size, bool)
        or target_bin_size <= 0
    ):
        raise InvalidInputError(
            f"target_bin_size must be a positive integer, got {target_bin_size!r}"
        )


def _narrow_or_keep_u64(
    arr: NDArray[np.uint64], *, narrow_uint32: bool
) -> NDArray[np.uint32] | NDArray[np.uint64]:
    if not narrow_uint32:
        return arr
    return np.minimum(arr, np.uint64(np.iinfo(np.uint32).max)).astype(np.uint32)


def _rebin_sample_buffers_impl(
    bufs: SampleBuffers, target_bin_size: int, *, narrow_uint32: bool
) -> SampleBuffers:
    _validate_target_bin_size(target_bin_size)
    meta = bufs.meta
    if target_bin_size < meta.bin_size:
        raise BinCompatibilityError(
            f"cannot upsample sample sketch from {meta.bin_size} bp "
            f"to finer {target_bin_size} bp"
        )
    if target_bin_size == meta.bin_size:
        return bufs

    is_float_count = bool(np.issubdtype(bufs.count.dtype, np.floating))
    if target_bin_size % meta.bin_size == 0:
        factor = target_bin_size // meta.bin_size
        parts: list[NDArray[np.int64]] = []
        off = 0
        for name in meta.contig_order:
            src_n = (meta.contig_lengths[name] + meta.bin_size - 1) // meta.bin_size
            parts.append(off + np.arange(0, src_n, factor, dtype=np.int64))
            off += src_n
        r_idx = np.concatenate(parts)
        dst_bands = (
            _narrow_or_keep_u64(
                np.add.reduceat(
                    bufs.frag_bands.astype(np.uint64, copy=False), r_idx, axis=0
                ),
                narrow_uint32=narrow_uint32,
            )
            if bufs.frag_bands is not None
            else None
        )
        dst_count: NDArray[np.uint32] | NDArray[np.uint64] | NDArray[np.float64] = (
            np.add.reduceat(np.asarray(bufs.count, dtype=np.float64), r_idx)
            if is_float_count
            else _narrow_or_keep_u64(
                np.add.reduceat(np.asarray(bufs.count, dtype=np.uint64), r_idx),
                narrow_uint32=narrow_uint32,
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
            paired_count=_narrow_or_keep_u64(
                np.add.reduceat(bufs.paired_count.astype(np.uint64, copy=False), r_idx),
                narrow_uint32=narrow_uint32,
            ),
            frag_len_sum=np.add.reduceat(bufs.frag_len_sum, r_idx).astype(
                np.uint64, copy=False
            ),
            short_frag_count=_narrow_or_keep_u64(
                np.add.reduceat(
                    bufs.short_frag_count.astype(np.uint64, copy=False), r_idx
                ),
                narrow_uint32=narrow_uint32,
            ),
            endpoint_count=_narrow_or_keep_u64(
                np.add.reduceat(
                    bufs.endpoint_count.astype(np.uint64, copy=False), r_idx
                ),
                narrow_uint32=narrow_uint32,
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
    dst_parts: list[NDArray[np.uint32] | NDArray[np.uint64] | NDArray[np.float64]] = []
    num_k_parts: list[NDArray[np.float64]] = []
    den_k_parts: list[NDArray[np.float64]] = []
    off = 0
    for name in meta.contig_order:
        length = meta.contig_lengths[name]
        src_n = (length + meta.bin_size - 1) // meta.bin_size
        dst_n = (length + target_bin_size - 1) // target_bin_size
        c_slice = bufs.count[off : off + src_n]
        k_slice = (
            bufs.kappa_frag[off : off + src_n] if bufs.kappa_frag is not None else None
        )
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
            dst_c_f = np.maximum(
                0.0, np.diff(np.concatenate((np.array([0.0]), interp_cum)))
            )
            dst_parts.append(dst_c_f)
        else:
            rounded_cum = np.rint(interp_cum).astype(np.int64)
            dst_c = np.maximum(
                0,
                np.diff(np.concatenate((np.array([0], dtype=np.int64), rounded_cum))),
            ).astype(np.uint64)
            dst_parts.append(_narrow_or_keep_u64(dst_c, narrow_uint32=narrow_uint32))
        if k_slice is not None:
            s_src, e_src = bin_intervals(length, meta.bin_size)
            s_dst, e_dst = bin_intervals(length, target_bin_size)
            c_f = np.asarray(c_slice, dtype=np.float64)
            k_f = np.asarray(k_slice, dtype=np.float64)
            c_p = np.where(np.isfinite(c_f) & (c_f > 0.0), c_f, 0.0)
            k_p = np.where(np.isfinite(k_f) & (k_f > 0.0), k_f, 1.0)
            num_k_parts.append(rebin_counts(s_src, e_src, c_p * k_p, s_dst, e_dst))
            den_k_parts.append(rebin_counts(s_src, e_src, c_p, s_dst, e_dst))

    dst_counts: NDArray[np.uint32] | NDArray[np.uint64] | NDArray[np.float64] = (
        np.concatenate(dst_parts)
    )
    n_dst = int(dst_counts.size)
    non_nested_kappa: NDArray[np.float32] | None = None
    if bufs.kappa_frag is not None:
        num_all = np.concatenate(num_k_parts)
        den_all = np.concatenate(den_k_parts)
        has_pos = (dst_counts > 0) & (den_all > 0.0)
        non_nested_kappa = np.where(
            has_pos, num_all / np.maximum(den_all, 1e-12), 1.0
        ).astype(np.float32)
    int_dtype = np.uint32 if narrow_uint32 else np.uint64
    return SampleBuffers(
        meta=replace(meta, bin_size=target_bin_size, fragmentomics=None),
        count=dst_counts,
        paired_count=np.zeros(n_dst, dtype=int_dtype),
        frag_len_sum=np.zeros(n_dst, dtype=np.uint64),
        short_frag_count=np.zeros(n_dst, dtype=int_dtype),
        endpoint_count=np.zeros(n_dst, dtype=int_dtype),
        frag_gc_sum=np.zeros(n_dst, dtype=np.float32),
        frag_bands=None,
        kappa_frag=non_nested_kappa,
    )


def _rebin_sample_buffers_wide(
    bufs: SampleBuffers, target_bin_size: int
) -> SampleBuffers:
    """Coarsen SampleBuffers preserving full uint64 sums across integer channels."""
    return _rebin_sample_buffers_impl(bufs, target_bin_size, narrow_uint32=False)


def rebin_sample_buffers(bufs: SampleBuffers, target_bin_size: int) -> SampleBuffers:
    """Coarsen in-memory NumPy SampleBuffers without building a PyArrow Table."""
    return _rebin_sample_buffers_impl(bufs, target_bin_size, narrow_uint32=True)
