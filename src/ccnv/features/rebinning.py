"""Vectorized sample sketch coarsening across nested and non-nested bin grids."""

from __future__ import annotations

import logging
from dataclasses import replace
from typing import Final

import numpy as np
from numpy.typing import NDArray

from ccnv.features.binning import (
    bin_intervals,
    rebin_counts,
    rebin_counts_squared_weights,
)
from ccnv.models import (
    BinCompatibilityError,
    InvalidInputError,
    SampleBuffers,
    SampleMetadata,
)

logger = logging.getLogger(__name__)
_MAX_EFFECTIVE_MAPQ: Final[int] = 60

__all__ = [
    "rebin_sample_buffers",
]

type _MomentChannels = tuple[
    NDArray[np.uint64] | NDArray[np.float64],
    NDArray[np.uint64],
    NDArray[np.uint64],
    NDArray[np.uint64],
    NDArray[np.uint64] | None,
    NDArray[np.uint64] | None,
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
        s_src, e_src = bin_intervals(length, meta.bin_size)
        s_dst, e_dst = bin_intervals(length, target_bin_size)
        c_slice = count[off : off + s_src.size]
        off += s_src.size
        rebinned = rebin_counts(
            s_src,
            e_src,
            c_slice,
            s_dst,
            e_dst,
            round_cumulative=not is_float_count,
        )
        if is_float_count:
            dst_f_parts.append(rebinned)
        else:
            dst_u_parts.append(rebinned.astype(np.uint64))
    return (
        np.concatenate(dst_f_parts) if is_float_count else np.concatenate(dst_u_parts)
    )


def _non_nested_mapq_coarsen(
    meta: SampleMetadata,
    mapq_sum: NDArray[np.uint32],
    src_counts: NDArray[np.uint32] | NDArray[np.float64],
    dst_counts: NDArray[np.uint64] | NDArray[np.uint32] | NDArray[np.float64],
    target_bin_size: int,
) -> NDArray[np.uint64]:
    if not meta.contig_order:
        return np.empty(0, dtype=np.uint64)
    mapq_parts: list[NDArray[np.float64]] = []
    cnt_parts: list[NDArray[np.float64]] = []
    off = 0
    for name in meta.contig_order:
        length = meta.contig_lengths[name]
        s_src, e_src = bin_intervals(length, meta.bin_size)
        s_dst, e_dst = bin_intervals(length, target_bin_size)
        q_slice = mapq_sum[off : off + s_src.size]
        c_slice = src_counts[off : off + s_src.size]
        off += s_src.size
        mapq_parts.append(
            rebin_counts(s_src, e_src, q_slice, s_dst, e_dst, round_cumulative=False)
        )
        cnt_parts.append(
            rebin_counts(s_src, e_src, c_slice, s_dst, e_dst, round_cumulative=False)
        )
    raw_mapq_f = np.concatenate(mapq_parts)
    raw_cnt_f = np.concatenate(cnt_parts)
    mean_q = np.where(
        raw_cnt_f > 0.0,
        np.clip(
            raw_mapq_f / np.maximum(raw_cnt_f, 1e-12), 0.0, float(_MAX_EFFECTIVE_MAPQ)
        ),
        0.0,
    )
    dst_f = np.maximum(
        np.nan_to_num(
            np.asarray(dst_counts, dtype=np.float64),
            nan=0.0,
            posinf=float(np.iinfo(np.uint32).max),
            neginf=0.0,
        ),
        0.0,
    )
    max_f = dst_f * float(_MAX_EFFECTIVE_MAPQ)
    alloc = np.minimum(np.rint(mean_q * dst_f), np.floor(max_f))
    return np.maximum(alloc, 0.0).astype(np.uint64)


def _coarsen_moment_channels(
    meta: SampleMetadata,
    count: NDArray[np.uint32] | NDArray[np.float64],
    paired_count: NDArray[np.uint32],
    frag_len_sum: NDArray[np.uint64],
    endpoint_count: NDArray[np.uint32],
    frag_bands: NDArray[np.uint32] | None,
    target_bin_size: int,
    mapq_sum: NDArray[np.uint32] | None = None,
    motif_groups: NDArray[np.uint32] | None = None,
) -> _MomentChannels:
    """Coarsen moment, MAPQ, and motif channels preserving full uint64/float64 sums."""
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
            mapq_sum.astype(np.uint64, copy=False) if mapq_sum is not None else None,
            motif_groups.astype(np.uint64, copy=False)
            if motif_groups is not None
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
        dst_mapq = (
            np.add.reduceat(mapq_sum.astype(np.uint64, copy=False), r_idx)
            if mapq_sum is not None
            else None
        )
        dst_motifs = (
            np.add.reduceat(motif_groups.astype(np.uint64, copy=False), r_idx, axis=0)
            if motif_groups is not None
            else None
        )
        return (
            dst_nested_count,
            np.add.reduceat(paired_count.astype(np.uint64, copy=False), r_idx),
            np.add.reduceat(frag_len_sum, r_idx).astype(np.uint64, copy=False),
            np.add.reduceat(endpoint_count.astype(np.uint64, copy=False), r_idx),
            dst_bands,
            dst_mapq,
            dst_motifs,
        )

    if (
        meta.paired_end
        or np.any(paired_count > 0)
        or np.any(endpoint_count > 0)
        or motif_groups is not None
    ):
        logger.warning(
            "Non-nested sample rebinning (%d bp -> %d bp) clears fragmentomic "
            "channels and ccnv.fragmentomics metadata.",
            meta.bin_size,
            target_bin_size,
        )
    dst_counts = _non_nested_count_coarsen(meta, count, target_bin_size)
    dst_mapq = (
        _non_nested_mapq_coarsen(meta, mapq_sum, count, dst_counts, target_bin_size)
        if mapq_sum is not None
        else None
    )
    zeros = np.zeros(int(dst_counts.shape[0]), dtype=np.uint64)
    return (dst_counts, zeros, zeros, zeros, None, dst_mapq, None)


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
        dst_mapq = (
            _saturate_u32(
                np.add.reduceat(bufs.mapq_sum.astype(np.uint64, copy=False), r_idx)
            )
            if bufs.mapq_sum is not None
            else None
        )
        dst_motifs = (
            _saturate_u32(
                np.add.reduceat(
                    bufs.motif_groups.astype(np.uint64, copy=False), r_idx, axis=0
                )
            )
            if bufs.motif_groups is not None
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
        dst_mean_mapq: NDArray[np.float32] | None = None
        if bufs.mean_mapq is not None:
            c_f64 = np.asarray(bufs.count, dtype=np.float64)
            mm_f64 = np.asarray(bufs.mean_mapq, dtype=np.float64)
            valid_mm = (
                np.isfinite(c_f64)
                & (c_f64 > 0.0)
                & np.isfinite(mm_f64)
                & (mm_f64 >= 0.0)
            )
            w_mm = np.where(valid_mm, c_f64, 0.0)
            num_m = np.add.reduceat(np.where(valid_mm, w_mm * mm_f64, 0.0), r_idx)
            den_m = np.add.reduceat(w_mm, r_idx)
            dst_mean_mapq = np.where(
                den_m > 0.0, num_m / np.maximum(den_m, 1e-12), -1.0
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
            mapq_sum=dst_mapq,
            motif_groups=dst_motifs,
            kappa_frag=dst_kappa,
            mean_mapq=dst_mean_mapq,
        )

    if (
        meta.paired_end
        or np.any(bufs.paired_count > 0)
        or np.any(bufs.endpoint_count > 0)
        or bufs.motif_groups is not None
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
    non_nested_mapq = (
        _saturate_u32(
            _non_nested_mapq_coarsen(
                meta, bufs.mapq_sum, bufs.count, dst_counts, target_bin_size
            )
        )
        if bufs.mapq_sum is not None
        else None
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
            num_k_parts.append(
                rebin_counts_squared_weights(s_src, e_src, c_p * k_p, s_dst, e_dst)
            )
            den_k_parts.append(rebin_counts(s_src, e_src, c_p, s_dst, e_dst))
        num_all = np.concatenate(num_k_parts)
        den_all = np.concatenate(den_k_parts)
        has_pos = (dst_counts > 0) & (den_all > 0.0)
        non_nested_kappa = np.where(
            has_pos, num_all / np.maximum(den_all, 1e-12), 1.0
        ).astype(np.float32)
    non_nested_mean_mapq: NDArray[np.float32] | None = None
    if bufs.mean_mapq is not None and meta.contig_order:
        num_m_parts: list[NDArray[np.float64]] = []
        den_m_parts: list[NDArray[np.float64]] = []
        off = 0
        for name in meta.contig_order:
            length = meta.contig_lengths[name]
            src_n = (length + meta.bin_size - 1) // meta.bin_size
            c_slice = bufs.count[off : off + src_n]
            m_slice = bufs.mean_mapq[off : off + src_n]
            off += src_n
            s_src, e_src = bin_intervals(length, meta.bin_size)
            s_dst, e_dst = bin_intervals(length, target_bin_size)
            c_f = np.asarray(c_slice, dtype=np.float64)
            m_f = np.asarray(m_slice, dtype=np.float64)
            valid_m = np.isfinite(c_f) & (c_f > 0.0) & np.isfinite(m_f) & (m_f >= 0.0)
            w_m = np.where(valid_m, c_f, 0.0)
            num_m_parts.append(
                rebin_counts(
                    s_src, e_src, np.where(valid_m, w_m * m_f, 0.0), s_dst, e_dst
                )
            )
            den_m_parts.append(rebin_counts(s_src, e_src, w_m, s_dst, e_dst))
        num_m_all = np.concatenate(num_m_parts)
        den_m_all = np.concatenate(den_m_parts)
        non_nested_mean_mapq = np.where(
            den_m_all > 0.0, num_m_all / np.maximum(den_m_all, 1e-12), -1.0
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
        mapq_sum=non_nested_mapq,
        motif_groups=None,
        kappa_frag=non_nested_kappa,
        mean_mapq=non_nested_mean_mapq,
    )
