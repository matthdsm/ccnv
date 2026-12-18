"""Weighted L2 PELT copy-number segmentation and multi-scale BLUE segment scoring.

The ``penalty`` is measured in weighted squared-error units. PELT minimizes
``sum(weighted squared error) + penalty * number of breakpoints``.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from time import perf_counter
from typing import Final

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import erfc

from ccnv._core import pelt_weighted_l2
from ccnv.models import BRANCH_AUTOSOMAL, AnalysisMode, CallType
from ccnv.models.domain import iter_contig_runs
from ccnv.models.exceptions import InvalidInputError
from ccnv.models.results import BinResult, SegmentResult
from ccnv.stats.mosaic import (
    _evaluate_integer_cn_bf,
    evaluate_germline_mosaic_nb_bf,
    mosaic_multiplicity_log_penalty,
)
from ccnv.stats.neighbors import (
    LN2_SQ,
    exact_poisson_log2_jensen_bias,
    exact_poisson_log_variance,
)

logger = logging.getLogger(__name__)

DEFAULT_MAX_BLACKLIST_GAP: Final[int] = 2_000_000
_MAX_BIN_WEIGHT: Final[float] = 1e12
_SIGMA_BASE_LOG2_SQ: Final[float] = 1e-8
_DEFAULT_DYADIC_SCALES: Final[tuple[int, ...]] = (1, 4, 16, 64, 256, 1024)
_DEFAULT_LOG2_SCALES: Final[NDArray[np.float64]] = np.log2(
    np.asarray(_DEFAULT_DYADIC_SCALES, dtype=np.float64)
)

__all__ = [
    "DEFAULT_MAX_BLACKLIST_GAP",
    "ContigSegmentationInput",
    "compute_autosomal_dyadic_kappas",
    "estimate_dyadic_inflation",
    "interpolate_dyadic_inflation",
    "segment_and_score_genome",
]


@dataclass(frozen=True, slots=True)
class ContigSegmentationInput:
    """Typed per-contig array inputs for genome segmentation and BLUE scoring."""

    starts: ArrayLike
    ends: ArrayLike
    ratios: ArrayLike
    weights: ArrayLike
    contig_length: int
    zscores: ArrayLike | None = None
    counts: ArrayLike | None = None
    expected: ArrayLike | None = None
    background_expected: ArrayLike | None = None
    baseline_ploidy: int = 2
    baseline_log2_var: float = 0.0
    poisson_pooled: bool = False
    sys_var_log2: float = 0.0

    def __post_init__(self) -> None:
        """Validate baseline ploidy, baseline variance, and arm systematic variance."""
        if isinstance(self.baseline_ploidy, bool) or self.baseline_ploidy not in (1, 2):
            raise InvalidInputError(
                f"baseline_ploidy must be 1 or 2, got {self.baseline_ploidy!r}"
            )
        if not math.isfinite(self.baseline_log2_var) or self.baseline_log2_var < 0.0:
            raise InvalidInputError("baseline_log2_var must be finite and non-negative")
        if not math.isfinite(self.sys_var_log2) or self.sys_var_log2 < 0.0:
            raise InvalidInputError("sys_var_log2 must be finite and non-negative")


@dataclass(frozen=True, slots=True)
class _PreScoredSegment:
    """Internal per-contig segment metrics prior to genome-wide BH-FDR adjustment."""

    contig: str
    start: int
    end: int
    ratio: float
    weight: float
    n_usable: int
    zscore: float
    baseline_ploidy: int
    cand_cn: int | None
    log_bf: float | None
    poisson_pooled: bool = False
    mosaic_bf: float | None = None
    mosaic_fraction: float | None = None
    mosaic_ci: tuple[float, float] | None = None


def estimate_dyadic_inflation(
    zscores: NDArray[np.float64],
    usable: NDArray[np.bool_],
    *,
    scales: Sequence[int] = _DEFAULT_DYADIC_SCALES,
    starts: NDArray[np.int64] | None = None,
    ends: NDArray[np.int64] | None = None,
    max_blacklist_gap: int = DEFAULT_MAX_BLACKLIST_GAP,
) -> NDArray[np.float64]:
    """Estimate scale-dependent variance inflation kappa(L) over unmasked runs."""
    if (
        (starts is None) != (ends is None)
        or isinstance(max_blacklist_gap, bool)
        or max_blacklist_gap < 0
    ):
        raise InvalidInputError("invalid dyadic coordinate or blacklist gap inputs")
    z = np.asarray(zscores, dtype=np.float64)
    u = np.asarray(usable, dtype=np.bool_)
    if z.ndim != 1 or u.ndim != 1 or z.shape != u.shape:
        raise InvalidInputError("zscores and usable must be matching 1D arrays")
    n_scales = len(scales)
    s_arr: NDArray[np.int64] | None = None
    e_arr: NDArray[np.int64] | None = None
    if starts is not None and ends is not None:
        s_arr = np.asarray(starts, dtype=np.int64)
        e_arr = np.asarray(ends, dtype=np.int64)
        if (
            s_arr.ndim != 1
            or e_arr.ndim != 1
            or s_arr.shape != z.shape
            or e_arr.shape != z.shape
        ):
            raise InvalidInputError(
                "starts and ends must be 1D arrays matching zscores"
            )
        if z.size > 0 and (
            bool(np.any(s_arr < 0))
            or bool(np.any(e_arr <= s_arr))
            or bool(np.any(s_arr[1:] < e_arr[:-1]))
        ):
            raise InvalidInputError(
                "starts and ends must be sorted non-overlapping 0-based half-open intervals"
            )
    if z.size == 0 or n_scales == 0:
        return np.ones(n_scales, dtype=np.float64)

    valid_mask = u & np.isfinite(z)
    if s_arr is not None and e_arr is not None:
        z_clip = np.clip(z, -3.5, 3.5)
        blocks = _split_blacklist_gaps(
            0,
            z.size,
            starts=s_arr,
            ends=e_arr,
            usable=valid_mask,
            max_gap=max_blacklist_gap,
        )
        arms = [
            z_clip[lo:hi][valid_mask[lo:hi]]
            for lo, hi in blocks
            if hi > lo and np.any(valid_mask[lo:hi])
        ]
        z_eval = np.concatenate(arms) if arms else np.empty(0, dtype=np.float64)
        run_lengths = np.array([a.size for a in arms], dtype=np.int64)
        run_starts = np.zeros_like(run_lengths)
        if len(arms) > 1:
            np.cumsum(run_lengths[:-1], out=run_starts[1:])
    else:
        z_eval = np.where(valid_mask, np.clip(z, -3.5, 3.5), 0.0)
        diff = np.diff(np.concatenate(([False], valid_mask, [False])).astype(np.int8))
        run_starts = np.flatnonzero(diff == 1)
        run_lengths = np.flatnonzero(diff == -1) - run_starts

    cumsum_z = _cumulative(z_eval)
    inflations = np.empty(n_scales, dtype=np.float64)
    prev_kappa = 1.0

    for s_idx, raw_scale in enumerate(scales):
        scale = int(raw_scale)
        if scale <= 0:
            raise InvalidInputError("dyadic scales must be positive integers")
        kappa_l = prev_kappa
        keep_runs = np.flatnonzero(run_lengths >= scale)
        if keep_runs.size > 0:
            b_starts = np.concatenate(
                [
                    np.arange(
                        int(run_starts[r_i]),
                        int(run_starts[r_i]) + int(run_lengths[r_i] // scale) * scale,
                        scale,
                        dtype=np.int64,
                    )
                    for r_i in keep_runs
                ]
            )
            if b_starts.size >= 5:
                block_vals = (
                    cumsum_z[b_starts + scale] - cumsum_z[b_starts]
                ) / math.sqrt(float(scale))
                kappa_l = max(prev_kappa, float(np.var(block_vals, ddof=1)))
        inflations[s_idx] = kappa_l
        prev_kappa = kappa_l

    return inflations


def interpolate_dyadic_inflation(
    n_bins: float,
    inflation_values: Sequence[float] | NDArray[np.float64],
    *,
    scales: Sequence[int] = _DEFAULT_DYADIC_SCALES,
) -> float:
    """Interpolate kappa(N) monotonically in log2 scale space."""
    infl_arr = np.asarray(inflation_values, dtype=np.float64)
    if infl_arr.size == 0:
        return 1.0
    n = max(1.0, float(n_bins))
    if n <= scales[0]:
        return max(1.0, float(infl_arr[0]))
    if n >= scales[-1]:
        return max(1.0, float(infl_arr[-1]))
    log_scales = (
        _DEFAULT_LOG2_SCALES
        if tuple(scales) == _DEFAULT_DYADIC_SCALES
        else np.log2(np.asarray(scales, dtype=np.float64))
    )
    val = float(np.interp(math.log2(n), log_scales, infl_arr))
    return max(1.0, val)


def _segment_bin_spans(
    start_array: NDArray[np.int64],
    end_array: NDArray[np.int64],
    ratio_array: NDArray[np.float64],
    weight_array: NDArray[np.float64],
    usable: NDArray[np.bool_],
    *,
    penalty: float | None,
    sensitivity: float,
    kappa_local: float,
    min_size: int,
    jump: int,
    max_blacklist_gap: int,
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Run euchromatic-block PELT and return ``(s_bins, e_bins)`` half-open bin index arrays."""
    if ratio_array.size == 0 or not np.any(usable):
        empty = np.empty(0, dtype=np.int64)
        return empty, empty

    blocks = _split_blacklist_gaps(
        0,
        int(ratio_array.size),
        starts=start_array,
        ends=end_array,
        usable=usable,
        max_gap=max_blacklist_gap,
    )

    s_bins: list[int] = []
    e_bins: list[int] = []
    for block_left, block_right in blocks:
        if block_right <= block_left:
            continue
        valid_in_block = np.flatnonzero(usable[block_left:block_right])
        if valid_in_block.size == 0:
            continue
        valid_global = block_left + valid_in_block
        c_signal = np.column_stack(
            (ratio_array[valid_global], weight_array[valid_global])
        )

        block_penalty = (
            penalty
            if penalty is not None
            else float(
                sensitivity
                * 2.0
                * max(kappa_local, 1.0)
                * math.log(max(int(valid_global.size), 3))
            )
        )

        compact_bps = _find_breakpoints(
            signal=c_signal,
            penalty=block_penalty,
            min_size=min_size,
            jump=jump,
        )

        cur_compact = 0
        for bp in compact_bps:
            if bp <= cur_compact:
                continue
            b_bounded = min(int(bp), int(valid_global.size))
            s_bins.append(int(valid_global[cur_compact]))
            e_bins.append(int(valid_global[b_bounded - 1]) + 1)
            cur_compact = b_bounded

    return np.asarray(s_bins, dtype=np.int64), np.asarray(e_bins, dtype=np.int64)


def _reduce_segment_means(
    ratios: NDArray[np.float64],
    weights: NDArray[np.float64],
    usable: NDArray[np.bool_],
    s_bins: NDArray[np.int64],
    e_bins: NDArray[np.int64],
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.int64],
    NDArray[np.float64],
]:
    """Compute clean weights and per-segment weight, usable-bin count, and weighted mean."""
    clean_w = np.where(usable, np.minimum(weights, _MAX_BIN_WEIGHT), 0.0)
    clean_r = np.where(usable, ratios, 0.0)
    cumsum_w = _cumulative(clean_w)
    cumsum_wr = _cumulative(clean_w * clean_r)
    cumsum_u = _cumulative(usable.astype(np.float64))
    seg_w = cumsum_w[e_bins] - cumsum_w[s_bins]
    seg_wr = cumsum_wr[e_bins] - cumsum_wr[s_bins]
    seg_u = np.rint(cumsum_u[e_bins] - cumsum_u[s_bins]).astype(np.int64)
    seg_means = np.where(seg_w > 0.0, seg_wr / np.maximum(seg_w, 1e-12), 0.0)
    return clean_w, seg_w, seg_u, seg_means


def compute_autosomal_dyadic_kappas(
    bins: Sequence[BinResult] | BinResult,
    *,
    max_blacklist_gap: int = DEFAULT_MAX_BLACKLIST_GAP,
) -> tuple[float, float]:
    """Return median ``(kappa_35mb, kappa_3mb)`` dyadic inflations across autosomal arms."""
    if (
        isinstance(max_blacklist_gap, bool)
        or not isinstance(max_blacklist_gap, int)
        or max_blacklist_gap < 0
    ):
        raise InvalidInputError("max_blacklist_gap must be a non-negative integer")
    bin_seq = (bins,) if isinstance(bins, BinResult) else tuple(bins)
    k35_vals: list[float] = []
    k3_vals: list[float] = []
    for br in bin_seq:
        if br.branch != BRANCH_AUTOSOMAL or br.starts.size == 0:
            continue
        widths = br.ends - br.starts
        pos_w = widths[widths > 0]
        bin_size = max(1, int(np.median(pos_w))) if pos_w.size > 0 else 5_000
        n_35mb = max(1.0, 35_000_000.0 / float(bin_size))
        n_3mb = max(1.0, 3_000_000.0 / float(bin_size))
        for _, run_start, run_end in iter_contig_runs(br.contigs):
            sl = slice(run_start, run_end)
            s_c = np.asarray(br.starts[sl], dtype=np.int64)
            e_c = np.asarray(br.ends[sl], dtype=np.int64)
            z_c = np.asarray(br.zscores[sl], dtype=np.float64)
            w_c = np.asarray(br.weights[sl], dtype=np.float64)
            u_c = (
                (~np.asarray(br.masked[sl], dtype=np.bool_))
                & np.isfinite(z_c)
                & np.isfinite(w_c)
                & (w_c > 0.0)
            )
            if int(np.count_nonzero(u_c)) < 5:
                continue
            blocks = _split_blacklist_gaps(
                0,
                run_end - run_start,
                starts=s_c,
                ends=e_c,
                usable=u_c,
                max_gap=max_blacklist_gap,
            )
            for lo, hi in blocks:
                u_arm = u_c[lo:hi]
                if int(np.count_nonzero(u_arm)) < 5:
                    continue
                infl = estimate_dyadic_inflation(
                    z_c[lo:hi],
                    u_arm,
                    starts=s_c[lo:hi],
                    ends=e_c[lo:hi],
                    max_blacklist_gap=max_blacklist_gap,
                )
                k35_vals.append(interpolate_dyadic_inflation(n_35mb, infl))
                k3_vals.append(interpolate_dyadic_inflation(n_3mb, infl))

    if not k35_vals:
        return 1.0, 1.0
    return max(1.0, float(np.median(k35_vals))), max(1.0, float(np.median(k3_vals)))


def _as_optional_1d_f64(
    val: ArrayLike | None,
    expected_len: int,
    name: str,
) -> NDArray[np.float64] | None:
    if val is None:
        return None
    arr = np.ravel(np.asarray(val, dtype=np.float64))
    if arr.size != expected_len:
        raise InvalidInputError(
            f"{name} length {arr.size} must match bin count {expected_len}"
        )
    return arr


def _usable_mask_from_arrays(
    ratios: NDArray[np.float64],
    weights: NDArray[np.float64],
    zscores: NDArray[np.float64] | None = None,
) -> NDArray[np.bool_]:
    """Return usable-bin mask from already-coerced float64 arrays."""
    u = np.isfinite(ratios) & np.isfinite(weights) & (weights > 0.0)
    return u if zscores is None else (u & np.isfinite(zscores))


def _usable_bin_mask(item: ContigSegmentationInput) -> NDArray[np.bool_]:
    """Return usable-bin mask shared by segmentation and genome-wide multiplicity counts."""
    return _usable_mask_from_arrays(
        np.ravel(np.asarray(item.ratios, dtype=np.float64)),
        np.ravel(np.asarray(item.weights, dtype=np.float64)),
        None
        if item.zscores is None
        else np.ravel(np.asarray(item.zscores, dtype=np.float64)),
    )


def _segment_and_prescore_contig(
    contig_name: str,
    item: ContigSegmentationInput,
    *,
    penalty: float | None,
    sensitivity: float,
    mode: AnalysisMode,
    min_size: int,
    jump: int,
    max_blacklist_gap: int,
    mosaic: bool = True,
    min_mosaic_fraction: float = 0.15,
) -> list[_PreScoredSegment]:
    """Validate, segment, and evaluate prefix-sum BLUE Z + CN Bayes factors on one contig."""
    c_starts, c_ends, c_ratios, c_weights = _validate_inputs(
        contig=contig_name,
        starts=item.starts,
        ends=item.ends,
        ratios=item.ratios,
        weights=item.weights,
        contig_length=int(item.contig_length),
        penalty=penalty,
        sensitivity=sensitivity,
        kappa_local=1.0,
        min_size=min_size,
        jump=jump,
        max_blacklist_gap=max_blacklist_gap,
    )
    n_bins = int(c_ratios.size)
    if n_bins == 0:
        return []

    c_z_raw = _as_optional_1d_f64(item.zscores, n_bins, "zscores")
    c_counts = _as_optional_1d_f64(item.counts, n_bins, "counts")
    c_exp = _as_optional_1d_f64(item.expected, n_bins, "expected")
    c_bg = _as_optional_1d_f64(item.background_expected, n_bins, "background_expected")

    u = _usable_mask_from_arrays(c_ratios, c_weights, c_z_raw)
    c_z = (
        np.where(u, c_ratios * np.sqrt(np.maximum(c_weights, 0.0)), 0.0)
        if c_z_raw is None
        else np.where(u, c_z_raw, 0.0)
    )

    if not np.any(u):
        return []

    kappa_local = float(
        estimate_dyadic_inflation(
            c_z,
            u,
            scales=(1,),
            starts=c_starts,
            ends=c_ends,
            max_blacklist_gap=max_blacklist_gap,
        )[0]
    )
    s_bins, e_bins = _segment_bin_spans(
        c_starts,
        c_ends,
        c_ratios,
        c_weights,
        u,
        penalty=penalty,
        sensitivity=sensitivity,
        kappa_local=kappa_local,
        min_size=min_size,
        jump=jump,
        max_blacklist_gap=max_blacklist_gap,
    )
    if s_bins.size == 0:
        return []

    clean_w, seg_w, seg_u, seg_ratios = _reduce_segment_means(
        c_ratios, c_weights, u, s_bins, e_bins
    )
    sys_var = float(item.sys_var_log2)
    z_for_infl = c_z
    if s_bins.size > 1:
        cz_cum = _cumulative(np.where(u, c_z, 0.0))
        seg_z_sum = cz_cum[e_bins] - cz_cum[s_bins]
        detrend_se = np.sqrt(1.0 / np.maximum(seg_w, 1e-12) + sys_var)
        sig_k = np.flatnonzero(
            (seg_u >= 2) & (seg_w > 1e-12) & (np.abs(seg_ratios) >= 5.0 * detrend_se)
        )
        if sig_k.size > 0:
            z_for_infl = c_z.copy()
            for k_idx in sig_k:
                sl = slice(int(s_bins[k_idx]), int(e_bins[k_idx]))
                shift = float(seg_z_sum[k_idx]) / float(seg_u[k_idx])
                z_for_infl[sl] = np.where(u[sl], z_for_infl[sl] - shift, 0.0)
    infl = estimate_dyadic_inflation(
        z_for_infl, u, starts=c_starts, ends=c_ends, max_blacklist_gap=max_blacklist_gap
    )

    cumsum_wz = _cumulative(np.sqrt(np.maximum(clean_w, 0.0)) * c_z)
    seg_wz = cumsum_wz[e_bins] - cumsum_wz[s_bins]

    has_counts = c_counts is not None and c_exp is not None
    seg_c, seg_e, seg_bg = (np.zeros(s_bins.size, dtype=np.float64) for _ in range(3))
    seg_w0 = seg_w
    if c_counts is not None and c_exp is not None:
        u_cnt = (
            u
            & np.isfinite(c_counts)
            & (c_counts >= 0.0)
            & np.isfinite(c_exp)
            & (c_exp >= 0.0)
        )
        cumsum_c = _cumulative(np.where(u_cnt, c_counts, 0.0))
        cumsum_e = _cumulative(np.where(u_cnt, c_exp, 0.0))
        seg_c = cumsum_c[e_bins] - cumsum_c[s_bins]
        seg_e = cumsum_e[e_bins] - cumsum_e[s_bins]
        if c_bg is not None:
            bg_pos = np.where(u_cnt & np.isfinite(c_bg), np.maximum(c_bg, 0.0), 0.0)
            cumsum_bg = _cumulative(bg_pos)
            seg_bg = cumsum_bg[e_bins] - cumsum_bg[s_bins]
        if item.poisson_pooled:
            w0_raw = LN2_SQ / np.maximum(exact_poisson_log_variance(c_exp), 1e-12)
            cumsum_w0 = _cumulative(np.where(u_cnt, w0_raw, 0.0))
            seg_w0 = cumsum_w0[e_bins] - cumsum_w0[s_bins]

    ploidy = int(item.baseline_ploidy)
    base_var = float(item.baseline_log2_var)
    use_cn_bf = mode == "germline" or ploidy == 1 or item.poisson_pooled
    out: list[_PreScoredSegment] = []
    for idx in range(s_bins.size):
        n_u = int(seg_u[idx])
        if n_u <= 0:
            continue
        s_i = int(s_bins[idx])
        e_i = int(e_bins[idx])
        w_tot = float(seg_w[idx])
        ratio_val = float(seg_ratios[idx])
        kappa_s = interpolate_dyadic_inflation(float(n_u), infl)
        c_s_val = float(seg_c[idx])
        lam_s_val = float(seg_e[idx])

        if item.poisson_pooled and has_counts and lam_s_val > 0.0:
            lam_1d = np.array([lam_s_val], dtype=np.float64)
            ratio_val = math.log2((c_s_val + 0.5) / (lam_s_val + 0.5)) - float(
                exact_poisson_log2_jensen_bias(lam_1d)[0]
            )
            v_inf = max(1.0, float(seg_w0[idx]) / max(w_tot, 1e-12))
            shot_var = (
                kappa_s * v_inf * float(exact_poisson_log_variance(lam_1d)[0]) / LN2_SQ
            )
            j_s = lam_s_val / (lam_s_val + 0.5)
            sigma_s_sq = max(shot_var + j_s * j_s * base_var, 1e-12)
            fetal_s = max(lam_s_val - float(seg_bg[idx]), 0.0)
            var_c = (
                kappa_s * v_inf * max(lam_s_val, 0.25)
                + (fetal_s * fetal_s) * LN2_SQ * base_var
            )
            z_blue = (c_s_val - lam_s_val) / math.sqrt(max(var_c, 1e-12))
            w_tot = 1.0 / sigma_s_sq
            kappa_bf = kappa_s * v_inf
        else:
            inv_omega = 1.0 / max(w_tot, 1e-12)
            sigma_s_sq = (
                max(kappa_s * inv_omega, inv_omega + sys_var)
                + base_var
                + _SIGMA_BASE_LOG2_SQ
            )
            z_blue = (
                (float(seg_wz[idx]) / max(w_tot, 1e-12)) / math.sqrt(sigma_s_sq)
                if w_tot > 1e-12
                else 0.0
            )
            kappa_bf = kappa_s

        cand_cn: int | None = None
        log_bf: float | None = None
        mos_bf: float | None = None
        mos_frac: float | None = None
        mos_ci: tuple[float, float] | None = None
        if use_cn_bf:
            cand_cn, log_bf = _evaluate_integer_cn_bf(
                seg_ratio=ratio_val,
                sigma_s_sq=sigma_s_sq,
                baseline_ploidy=ploidy,
                has_counts=has_counts,
                c_s=c_s_val,
                lam_s=lam_s_val,
                bg_s=float(seg_bg[idx]),
                kappa_s=kappa_bf,
            )
            if (
                mode == "germline"
                and mosaic
                and has_counts
                and lam_s_val > 0.0
                and not item.poisson_pooled
                and ratio_val != 0.0
            ):
                mos_bf, mos_frac, mos_ci = evaluate_germline_mosaic_nb_bf(
                    c_s=c_s_val,
                    lam_s=lam_s_val,
                    sigma_s_sq=sigma_s_sq,
                    kappa_s=kappa_bf,
                    baseline_ploidy=ploidy,
                    is_gain=(ratio_val > 0.0),
                    min_mosaic_fraction=min_mosaic_fraction,
                )

        out.append(
            _PreScoredSegment(
                contig=contig_name,
                start=int(c_starts[s_i]),
                end=int(c_ends[e_i - 1]),
                ratio=ratio_val,
                weight=w_tot,
                n_usable=n_u,
                zscore=z_blue,
                baseline_ploidy=ploidy,
                cand_cn=cand_cn,
                log_bf=log_bf,
                poisson_pooled=bool(item.poisson_pooled),
                mosaic_bf=mos_bf,
                mosaic_fraction=mos_frac,
                mosaic_ci=mos_ci,
            )
        )
    return out


def segment_and_score_genome(
    contigs: Mapping[str, ContigSegmentationInput],
    *,
    penalty: float | None = None,
    sensitivity: float = 1.0,
    mode: AnalysisMode = "germline",
    z_threshold: float = 5.0,
    ratio_threshold: float | None = None,
    min_size: int = 2,
    jump: int = 1,
    max_blacklist_gap: int = DEFAULT_MAX_BLACKLIST_GAP,
    threads: int = 1,
    mosaic: bool = True,
    min_mosaic_fraction: float = 0.15,
) -> tuple[SegmentResult, ...]:
    """Segment genome and score with multi-scale BLUE Z and integer/mosaic CN Bayes factors."""
    if not math.isfinite(z_threshold) or z_threshold < 0.0:
        raise InvalidInputError("z_threshold must be finite and non-negative")
    if ratio_threshold is not None and (
        not math.isfinite(ratio_threshold) or ratio_threshold < 0.0
    ):
        raise InvalidInputError("ratio_threshold must be finite and non-negative")
    if not isinstance(threads, int) or isinstance(threads, bool) or threads < 1:
        raise InvalidInputError("threads must be a positive integer")
    if penalty is None and (not math.isfinite(sensitivity) or sensitivity <= 0.0):
        raise InvalidInputError("sensitivity must be finite and positive")
    if (
        not math.isfinite(min_mosaic_fraction)
        or min_mosaic_fraction < 0.05
        or min_mosaic_fraction > 0.85
    ):
        raise InvalidInputError(
            "min_mosaic_fraction must be finite and within [0.05, 0.85]"
        )
    started = perf_counter()
    logger.debug(
        "segmenting and scoring %d contigs with PELT (mode=%s, z_thresh=%.1f, threads=%d)",
        len(contigs),
        mode,
        z_threshold,
        threads,
    )
    if not contigs:
        return ()

    def _run_one(name: str) -> list[_PreScoredSegment]:
        return _segment_and_prescore_contig(
            name,
            contigs[name],
            penalty=penalty,
            sensitivity=sensitivity,
            mode=mode,
            min_size=min_size,
            jump=jump,
            max_blacklist_gap=max_blacklist_gap,
            mosaic=mosaic,
            min_mosaic_fraction=min_mosaic_fraction,
        )

    pre_segments: list[_PreScoredSegment] = []
    if threads > 1 and len(contigs) > 1:
        with ThreadPoolExecutor(max_workers=min(threads, len(contigs))) as executor:
            for seg_batch in executor.map(_run_one, list(contigs.keys())):
                pre_segments.extend(seg_batch)
    else:
        for contig_name in contigs:
            pre_segments.extend(_run_one(contig_name))

    n_segs = len(pre_segments)
    if n_segs == 0:
        return ()

    z_arr = np.fromiter(
        (seg.zscore for seg in pre_segments), dtype=np.float64, count=n_segs
    )
    p_vals = np.clip(
        np.nan_to_num(
            erfc(np.abs(z_arr) / math.sqrt(2.0)),
            nan=1.0,
            posinf=1.0,
            neginf=0.0,
        ),
        0.0,
        1.0,
    )
    order = np.argsort(p_vals)
    ranks = np.arange(1, n_segs + 1, dtype=np.float64)
    bh = p_vals[order] * float(n_segs) / ranks
    cummin_bh = np.clip(np.minimum.accumulate(bh[::-1])[::-1], 0.0, 1.0)
    q_vals = np.empty(n_segs, dtype=np.float64)
    q_vals[order] = cummin_bh

    total_usable_bins = (
        sum(int(np.count_nonzero(_usable_bin_mask(item))) for item in contigs.values())
        if (mode == "germline" and mosaic and min_mosaic_fraction < 1.0)
        else 0
    )
    results: list[SegmentResult] = []
    for seg, q_raw in zip(pre_segments, q_vals, strict=True):
        q_val = float(q_raw)
        passes_thresh = (
            abs(seg.ratio) >= ratio_threshold
            if ratio_threshold is not None
            else abs(seg.zscore) >= z_threshold
        )
        loss_dir = seg.zscore < 0.0 and seg.ratio < 0.0
        gain_dir = seg.zscore > 0.0 and seg.ratio > 0.0
        call: CallType | None = None
        final_cn: int | None = None
        final_bf: float | None = None
        final_mos_frac: float | None = None
        final_mos_ci: tuple[float, float] | None = None
        if mode == "germline" or seg.baseline_ploidy == 1 or seg.poisson_pooled:
            neutral_cn = seg.baseline_ploidy
            bf = seg.log_bf
            k_cand = seg.cand_cn
            m_bf = seg.mosaic_bf
            concordant_loss = k_cand is not None and k_cand < neutral_cn and loss_dir
            concordant_gain = k_cand is not None and k_cand > neutral_cn and gain_dir
            int_ok = (
                passes_thresh
                and bf is not None
                and bf > 2.0
                and (concordant_loss or concordant_gain)
            )
            m_obs = abs((2.0 ** min(max(seg.ratio, -20.0), 20.0)) - 1.0) * float(
                neutral_cn
            )
            mos_ok = (
                mode == "germline"
                and mosaic
                and m_bf is not None
                and (
                    m_bf
                    - mosaic_multiplicity_log_penalty(total_usable_bins, seg.n_usable)
                )
                > 2.0
                and m_obs >= min_mosaic_fraction
                and abs(seg.zscore) >= z_threshold
                and passes_thresh
                and (loss_dir or gain_dir)
            )
            if int_ok and (
                not mos_ok or m_bf is None or (bf is not None and bf >= m_bf)
            ):
                call = "loss" if concordant_loss else "gain"
                final_cn = k_cand
                final_bf = bf
            elif mos_ok:
                call = "gain" if gain_dir else "loss"
                final_bf = m_bf
                final_mos_frac = seg.mosaic_fraction
                final_mos_ci = seg.mosaic_ci
            elif mode == "prenatal" and passes_thresh and loss_dir:
                call = "loss"
                final_bf = bf
            else:
                final_cn = neutral_cn
                final_bf = bf
        elif passes_thresh and (loss_dir or gain_dir):
            call = "loss" if loss_dir else "gain"

        results.append(
            SegmentResult(
                contig=seg.contig,
                start=seg.start,
                end=seg.end,
                ratio=seg.ratio,
                zscore=seg.zscore,
                weight=seg.weight,
                bin_count=seg.n_usable,
                call=call,
                copy_number=final_cn,
                log_bf=final_bf,
                q_value=q_val,
                mosaic_fraction=final_mos_frac,
                mosaic_ci=final_mos_ci,
                baseline_ploidy=seg.baseline_ploidy,
            )
        )

    elapsed = perf_counter() - started
    logger.debug(
        "segment and score finished: %d segments across %d contigs in %.3f s",
        len(results),
        len(contigs),
        elapsed,
    )
    return tuple(results)


def _cumulative(values: NDArray[np.float64]) -> NDArray[np.float64]:
    """Prefix cumulative sum with leading zero as contiguous float64 array."""
    out = np.empty(values.size + 1, dtype=np.float64)
    out[0] = 0.0
    np.cumsum(values, out=out[1:])
    return out


def _find_breakpoints(
    *,
    signal: NDArray[np.float64],
    penalty: float,
    min_size: int,
    jump: int,
) -> list[int]:
    """Detect change-point indices in a euchromatic block via compiled Rust PELT."""
    return pelt_weighted_l2(
        np.ascontiguousarray(signal, dtype=np.float64),
        float(penalty),
        int(min_size),
        int(jump),
    )


def _validate_inputs(
    *,
    contig: str,
    starts: ArrayLike,
    ends: ArrayLike,
    ratios: ArrayLike,
    weights: ArrayLike,
    contig_length: int,
    penalty: float | None,
    sensitivity: float,
    kappa_local: float,
    min_size: int,
    jump: int,
    max_blacklist_gap: int,
) -> tuple[
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    """Validate input interval coordinates, numerical arrays, and segmentation parameters."""
    if not contig or contig_length <= 0:
        raise InvalidInputError(
            "contig must not be empty"
            if not contig
            else "contig_length must be positive"
        )
    if penalty is not None:
        if not np.isfinite(penalty) or penalty <= 0.0:
            raise InvalidInputError("penalty must be finite and positive")
    elif (
        not math.isfinite(sensitivity)
        or sensitivity <= 0.0
        or not math.isfinite(kappa_local)
    ):
        raise InvalidInputError(
            "sensitivity must be finite and positive"
            if (not math.isfinite(sensitivity) or sensitivity <= 0.0)
            else "kappa_local must be finite"
        )
    if min_size < 1 or jump < 1 or max_blacklist_gap < 0:
        raise InvalidInputError("min_size, jump, and max_blacklist_gap must be valid")

    start_array = np.ravel(np.asarray(starts, dtype=np.int64))
    end_array = np.ravel(np.asarray(ends, dtype=np.int64))
    ratio_array = np.ravel(np.asarray(ratios, dtype=np.float64))
    weight_array = np.ravel(np.asarray(weights, dtype=np.float64))
    if not (
        start_array.size == end_array.size == ratio_array.size == weight_array.size
    ):
        raise InvalidInputError(
            "starts, ends, ratios, and weights must have equal lengths"
        )
    if start_array.size == 0:
        return start_array, end_array, ratio_array, weight_array
    if np.any(start_array < 0) or np.any(end_array <= start_array):
        raise InvalidInputError("bins must be non-empty 0-based half-open intervals")
    if np.any(end_array > contig_length) or np.any(start_array[1:] < end_array[:-1]):
        raise InvalidInputError(
            "bin end exceeds contig_length"
            if np.any(end_array > contig_length)
            else "bins must be sorted and non-overlapping"
        )
    if np.any(np.isfinite(weight_array) & (weight_array < 0.0)):
        raise InvalidInputError("weights must be non-negative")
    clamped_w = np.minimum(weight_array, _MAX_BIN_WEIGHT)
    weight_array = np.where(np.isfinite(weight_array), clamped_w, weight_array)
    return start_array, end_array, ratio_array, weight_array


def _split_blacklist_gaps(
    left: int,
    right: int,
    *,
    starts: NDArray[np.int64],
    ends: NDArray[np.int64],
    usable: NDArray[np.bool_],
    max_gap: int,
) -> list[tuple[int, int]]:
    """Partition interval range into contiguous euchromatic blocks split at large masked gaps."""
    splits: list[tuple[int, int]] = []
    cursor = left
    index = left
    while index < right:
        if usable[index]:
            if index > cursor and int(starts[index] - ends[index - 1]) > max_gap:
                splits.append((cursor, index))
                cursor = index
            index += 1
            continue
        gap_start = index
        while index < right and not usable[index]:
            index += 1
        gap_end = index
        prev_end = (
            int(ends[gap_start - 1]) if gap_start > cursor else int(starts[gap_start])
        )
        next_start = int(starts[gap_end]) if gap_end < right else int(ends[gap_end - 1])
        gap_bases = max(
            int(ends[gap_end - 1] - starts[gap_start]), next_start - prev_end
        )
        if gap_bases > max_gap:
            splits.append((cursor, gap_start))
            cursor = gap_end
    splits.append((cursor, right))
    return splits
