"""Internal Dirichlet-Multinomial raking, prefix-sum, and GC-stratified motif helpers."""

from __future__ import annotations

import math
from collections.abc import Collection, Sequence
from typing import Final, Literal

import numpy as np
import pyarrow as pa
import scipy.special
from numpy.typing import NDArray

from ccnv._core import FRAG_BAND_EDGES
from ccnv.features._prenatal_lod import _NON_AUTOSOME_CHRS
from ccnv.models import (
    NUM_FRAG_BANDS,
    NUM_MOTIF_GROUPS,
    SampleBuffers,
    SegmentResult,
    normalize_chr,
    reconstruct_sample_grid,
)
from ccnv.stats.fragmentomics import FRAG_MIN_LEN, FRAG_NUM_BINS, align_histogram

_F64 = NDArray[np.float64]
_OptF64 = _F64 | None
_DmSpec = tuple[_OptF64, _OptF64, _OptF64, _OptF64, float]
_BAND_OFFSETS: Final[NDArray[np.int64]] = (
    np.asarray(FRAG_BAND_EDGES, dtype=np.int64) - FRAG_MIN_LEN
)


class BandPrefixSums:
    """O(log U) width-parameterized cumulative channel prefix sum query engine."""

    __slots__ = ("_contig_data", "_num_channels")

    def __init__(
        self,
        sample_bands: NDArray[np.uint32] | NDArray[np.float64],
        bin_contigs: NDArray[np.int16],
        contig_names: Sequence[str],
        bin_starts: NDArray[np.int64],
        bin_ends: NDArray[np.int64],
        bin_usable: NDArray[np.bool_] | None = None,
    ) -> None:
        self._contig_data: dict[
            str, tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.float64]]
        ] = {}
        bands = np.asarray(sample_bands, dtype=np.float64)
        if bands.ndim != 2 or bands.shape[1] < 1:
            raise ValueError(f"sample_bands must be 2D, got {bands.shape}")
        self._num_channels = int(bands.shape[1])
        if bin_usable is not None:
            u_m = np.asarray(bin_usable, dtype=np.bool_)[:, None]
            bands = np.where(u_m, bands, 0.0)
        for c_idx, c_name in enumerate(contig_names):
            idx = np.flatnonzero(bin_contigs == c_idx)
            if idx.size == 0:
                continue
            cum_c = np.zeros((idx.size + 1, self._num_channels), dtype=np.float64)
            cum_c[1:] = np.cumsum(bands[idx], axis=0)
            self._contig_data[normalize_chr(c_name)] = (
                np.asarray(bin_starts[idx], dtype=np.int64),
                np.asarray(bin_ends[idx], dtype=np.int64),
                cum_c,
            )

    @classmethod
    def from_sample_table(
        cls,
        sample: SampleBuffers | pa.Table,
        bin_usable: NDArray[np.bool_] | None = None,
        *,
        channel: Literal["frag_bands", "motif_groups"] = "frag_bands",
    ) -> BandPrefixSums | None:
        """Construct BandPrefixSums engine for frag_bands or motif_groups."""
        if channel not in ("frag_bands", "motif_groups"):
            raise ValueError(f"unsupported channel: {channel!r}")
        bufs = SampleBuffers.coerce(sample)
        raw = bufs.frag_bands if channel == "frag_bands" else bufs.motif_groups
        if bufs.num_rows == 0 or raw is None:
            return None
        codes, names, starts_u32, ends_u32 = reconstruct_sample_grid(bufs.meta)
        return cls(
            raw,
            np.asarray(codes, dtype=np.int16),
            names,
            np.asarray(starts_u32, dtype=np.int64),
            np.asarray(ends_u32, dtype=np.int64),
            bin_usable,
        )

    def query(self, contig: str, start: int, end: int) -> NDArray[np.float64]:
        """Query cumulative channel count vector in [start, end) on contig in O(log U)."""
        data = self._contig_data.get(normalize_chr(contig))
        if data is None:
            return np.zeros(self._num_channels, dtype=np.float64)
        starts_c, ends_c, cum_c = data
        i_start = int(np.searchsorted(ends_c, start, side="right"))
        i_end = int(np.searchsorted(starts_c, end, side="left"))
        if i_start >= i_end:
            return np.zeros(self._num_channels, dtype=np.float64)
        return np.asarray(cum_c[i_end] - cum_c[i_start], dtype=np.float64)


def _dm_logpmf(k_vec: NDArray[np.float64], alpha_vec: NDArray[np.float64]) -> float:
    total_n = float(np.sum(k_vec))
    if total_n <= 0.0:
        return 0.0
    a_sum = float(np.sum(alpha_vec))
    gln = scipy.special.gammaln
    pos = k_vec > 0.0
    a_pos = np.maximum(alpha_vec[pos], 1e-12)
    diff = float(np.sum(gln(k_vec[pos] + a_pos) - gln(a_pos)))
    return float(gln(a_sum) - gln(total_n + a_sum) + diff)


def _norm_simplex(vec: Sequence[float] | NDArray[np.floating]) -> NDArray[np.float64]:
    raw = np.asarray(vec, dtype=np.float64).ravel()
    arr = np.where(np.isfinite(raw), np.maximum(raw, 0.0), 0.0)
    total = float(np.sum(arr))
    if total > 0.0:
        arr = arr / total
    arr = np.clip(arr, 1e-8, None)
    return arr / float(np.sum(arr))


def collapse_hist_to_24_bands(
    arr: NDArray[np.float64], *, sizing_shift_bp: float = 0.0
) -> NDArray[np.float64]:
    """Collapse a 571-bin [30, 600] bp length histogram into 24 piecewise-uniform bands."""
    if abs(sizing_shift_bp) >= 1e-6:
        arr = align_histogram(arr, -float(sizing_shift_bp))
    return np.add.reduceat(arr[: int(_BAND_OFFSETS[-1])], _BAND_OFFSETS[:-1])


def _raking_ratio(
    p_0: Sequence[float] | NDArray[np.floating] | None,
    pf: _F64,
    pm: _F64,
    f_bio: float,
) -> _OptF64:
    if p_0 is None:
        return None
    fb_c = float(np.clip(f_bio, 0.001, 0.60))
    return _norm_simplex(p_0) / np.maximum(fb_c * pf + (1.0 - fb_c) * pm, 1e-12)


def _rake_dm_simplex(pf: _F64, pm: _F64, p0_over: _OptF64, phi: float) -> _F64:
    phi_c = float(np.clip(phi, 0.0, 1.0))
    mix = np.maximum(phi_c * pf + (1.0 - phi_c) * pm, 1e-12)
    q = mix if p0_over is None else np.maximum(p0_over * mix, 1e-12)
    return q / float(np.sum(q))


def anchor_dm_simplex(
    p_0: Sequence[float] | NDArray[np.floating] | None,
    p_fetal: Sequence[float] | NDArray[np.floating],
    p_maternal: Sequence[float] | NDArray[np.floating],
    phi: float,
    f_bio: float,
) -> NDArray[np.float64]:
    """Anchor cohort fetal/maternal templates to sample baseline simplex via multiplicative raking."""
    pf, pm = _norm_simplex(p_fetal), _norm_simplex(p_maternal)
    return _rake_dm_simplex(pf, pm, _raking_ratio(p_0, pf, pm, f_bio), phi)


def anchored_dm_log_bf(
    k_counts: NDArray[np.floating],
    p_0: Sequence[float] | NDArray[np.floating] | None,
    p_fetal: Sequence[float] | NDArray[np.floating],
    p_maternal: Sequence[float] | NDArray[np.floating],
    *,
    phi_num: float,
    phi_den: float,
    f_bio: float,
    alpha: float,
    min_reads: float = 0.0,
) -> float | None:
    """Evaluate autosomal-anchored Dirichlet-Multinomial log-Bayes factor (phi_num vs phi_den)."""
    k = np.asarray(k_counts, dtype=np.float64).ravel()
    if not np.all(np.isfinite(k)):
        return None
    total = float(np.sum(k))
    if not math.isfinite(total) or total < max(float(min_reads), 1e-9):
        return None
    a_val = max(float(alpha), 1.0)
    pf, pm = _norm_simplex(p_fetal), _norm_simplex(p_maternal)
    p0_over = _raking_ratio(p_0, pf, pm, f_bio)
    return float(
        _dm_logpmf(k, a_val * _rake_dm_simplex(pf, pm, p0_over, phi_num))
        - _dm_logpmf(k, a_val * _rake_dm_simplex(pf, pm, p0_over, phi_den))
    )


def _to_simplex(
    density: Sequence[float] | NDArray[np.floating] | None,
    width: int,
    *,
    sizing_shift_bp: float = 0.0,
) -> NDArray[np.float64] | None:
    if density is None:
        return None
    p = np.asarray(density, dtype=np.float64).ravel()
    if width == NUM_FRAG_BANDS and p.size == FRAG_NUM_BINS:
        p = collapse_hist_to_24_bands(p, sizing_shift_bp=sizing_shift_bp)
    elif p.size != width:
        raise ValueError(f"density must have {width} items, got {p.size}")
    return _norm_simplex(p)


def _neutral_autosomal_marginal(
    prefix_sums: BandPrefixSums | None,
    segments: Sequence[SegmentResult],
    width: int,
    *,
    autosomal_contigs: Collection[str] | None = None,
    min_reads: float = 1_000.0,
) -> NDArray[np.float64] | None:
    if prefix_sums is None:
        return None
    acc = np.zeros(width, dtype=np.float64)
    for seg in segments:
        is_auto = (
            seg.contig in autosomal_contigs
            if autosomal_contigs is not None
            else normalize_chr(seg.contig) not in _NON_AUTOSOME_CHRS
        )
        if seg.call is None and is_auto:
            acc += prefix_sums.query(seg.contig, seg.start, seg.end)
    if float(np.sum(acc)) < min_reads:
        return None
    return _norm_simplex(acc)


def _neutral_autosomal_motif_gc_strata(
    motif_prefix_sums: BandPrefixSums | None,
    segments: Sequence[SegmentResult],
    bin_gc: NDArray[np.floating] | None,
    bufs: SampleBuffers | None,
    bin_usable: NDArray[np.bool_] | None,
    global_p0: _OptF64,
    *,
    autosomal_contigs: Collection[str] | None = None,
    n_strata: int = 5,
    min_reads: float = 1_000.0,
) -> tuple[NDArray[np.float64], tuple[_F64, ...], BandPrefixSums] | None:
    """Build GC-quintile neutral autosomal 8-motif baselines and segment GC prefix sums."""
    if (
        motif_prefix_sums is None
        or bin_gc is None
        or bufs is None
        or bufs.motif_groups is None
        or global_p0 is None
    ):
        return None
    gc_arr = np.asarray(bin_gc, dtype=np.float64).ravel()
    motifs = np.asarray(bufs.motif_groups, dtype=np.uint32)
    if gc_arr.size != motifs.shape[0] or motifs.shape[1] != NUM_MOTIF_GROUPS:
        return None
    codes, contig_names, starts_u32, ends_u32 = reconstruct_sample_grid(bufs.meta)
    bin_contigs = np.asarray(codes, dtype=np.int16)
    bin_starts = np.asarray(starts_u32, dtype=np.int64)
    bin_ends = np.asarray(ends_u32, dtype=np.int64)
    usable = (
        np.ones(gc_arr.size, dtype=np.bool_)
        if bin_usable is None
        else np.asarray(bin_usable, dtype=np.bool_).ravel()
    )
    if usable.size != gc_arr.size:
        return None

    neutral_mask = np.zeros(gc_arr.size, dtype=np.bool_)
    exact_runs: dict[str, tuple[int, int]] = {}
    norm_runs: dict[str, tuple[int, int]] = {}
    if bin_contigs.size > 0:
        changes = np.flatnonzero(bin_contigs[1:] != bin_contigs[:-1]) + 1
        run_starts = np.concatenate(([0], changes))
        run_ends = np.concatenate((changes, [bin_contigs.size]))
        for rs, re_idx in zip(run_starts.tolist(), run_ends.tolist(), strict=True):
            raw_name = contig_names[int(bin_contigs[rs])]
            exact_runs.setdefault(raw_name, (rs, re_idx))
            norm_runs.setdefault(normalize_chr(raw_name), (rs, re_idx))
    finite_usable = usable & np.isfinite(gc_arr)
    for seg in segments:
        norm_seg = normalize_chr(seg.contig)
        is_auto = (
            seg.contig in autosomal_contigs
            if autosomal_contigs is not None
            else norm_seg not in _NON_AUTOSOME_CHRS
        )
        if seg.call is not None or not is_auto:
            continue
        bounds = exact_runs.get(seg.contig)
        if bounds is None:
            bounds = norm_runs.get(norm_seg)
        if bounds is None:
            continue
        rs, re_idx = bounds
        lo = rs + int(np.searchsorted(bin_starts[rs:re_idx], seg.start, side="left"))
        hi = rs + int(np.searchsorted(bin_ends[rs:re_idx], seg.end, side="right"))
        if lo < hi:
            neutral_mask[lo:hi] |= finite_usable[lo:hi]
    n_neut = int(np.count_nonzero(neutral_mask))
    if n_neut < n_strata:
        return None
    gc_neut = gc_arr[neutral_mask]
    edges = np.quantile(gc_neut, np.linspace(0.0, 1.0, n_strata + 1))
    inner_edges = edges[1:-1]
    if inner_edges.size == 0 or float(np.ptp(edges)) < 1e-6:
        return None

    bin_ids = np.searchsorted(inner_edges, gc_neut, side="right")
    m_neut = motifs[neutral_mask].astype(np.float64)
    strata_list: list[_F64] = []
    for s_idx in range(n_strata):
        sel = bin_ids == s_idx
        if np.any(sel):
            acc = np.sum(m_neut[sel], axis=0)
            if float(np.sum(acc)) >= min_reads:
                strata_list.append(_norm_simplex(acc))
                continue
        strata_list.append(global_p0)

    gc_valid = usable & np.isfinite(gc_arr)
    gc_pairs = np.column_stack(
        (
            np.where(gc_valid, gc_arr, 0.0),
            np.where(gc_valid, 1.0, 0.0),
        )
    )
    gc_ps = BandPrefixSums(
        gc_pairs, bin_contigs, contig_names, bin_starts, bin_ends, gc_valid
    )
    return inner_edges, tuple(strata_list), gc_ps


class _DmEvidence:
    """Pre-normalized 24-band and 8-motif DM channels with cached baseline raking."""

    __slots__ = ("_channels",)

    def __init__(self, specs: Sequence[_DmSpec], f_bio: float = 0.05) -> None:
        built: list[tuple[_F64, _F64, _F64, _OptF64, float, float]] = []
        for k, p_f, p_m, p_0, alpha in specs:
            if k is None or p_f is None or p_m is None:
                continue
            if not np.all(np.isfinite(k)) or float(np.sum(k)) <= 0.0:
                continue
            pf, pm = _norm_simplex(p_f), _norm_simplex(p_m)
            r_ratio = _raking_ratio(p_0, pf, pm, f_bio)
            built.append(
                (k, pf, pm, r_ratio, max(float(alpha), 1.0), 0.5 if built else 1.0)
            )
        self._channels = tuple(built)

    def ll(self, phi: float) -> float:
        return sum(
            w * _dm_logpmf(k, alpha * _rake_dm_simplex(pf, pm, p0_over, phi))
            for k, pf, pm, p0_over, alpha, w in self._channels
        )
