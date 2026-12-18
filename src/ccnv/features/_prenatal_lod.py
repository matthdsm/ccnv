"""Internal helpers for prenatal LoD_FF calculation and chaotic-genome malignancy guarding."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import replace
from typing import Final

import numpy as np
from numpy.typing import NDArray

from ccnv.models import (
    BRANCH_AUTOSOMAL,
    BinResult,
    PrenatalLoDMetrics,
    SegmentResult,
    normalize_chr,
)
from ccnv.stats.superblocks import partition_contiguous_superblocks

_NON_AUTOSOME_CHRS: Final[frozenset[str]] = frozenset({"X", "Y", "M", "MT"})
_CHAOS_MIN_AUTOSOMES: Final[int] = 3
_CHAOS_AUTOSOME_MIN_BP: Final[int] = 10_000_000
_CHAOS_TOTAL_MIN_BP: Final[int] = 100_000_000
_CHAOS_WARNING: Final[str] = "WARN_CHAOTIC_GENOME_SUSPECTED_MALIGNANCY"


def _eff_to_bio_ff(raw_eff: float, mu_f: float, mu_m: float) -> float:
    if raw_eff <= 0.0:
        return 0.0
    if raw_eff > 1.0:
        return float("inf")
    if abs(mu_f - mu_m) > 1e-9:
        return float((raw_eff * mu_m) / ((1.0 - raw_eff) * mu_f + raw_eff * mu_m))
    return float(raw_eff)


def _compute_prenatal_lod(
    sample_depth_per_mb: float,
    sys_var_per_mb: float,
    z_threshold: float,
    lod_scale: float,
    *,
    bins: Sequence[BinResult] | None = None,
    dyadic_kappas: tuple[float, float] = (1.0, 1.0),
    sys_var_log2_auto: float = 0.0,
    mu_f: float = 1.0,
    mu_m: float = 1.0,
) -> PrenatalLoDMetrics:
    """Evaluate sample-adaptive 99%-power 35 Mb and 3 Mb biological prenatal LoD_FF."""
    z_target = max(float(z_threshold), 0.1) + 2.3263479
    auto_bins = (
        tuple(br for br in bins if br.branch == BRANCH_AUTOSOMAL and br.starts.size > 0)
        if bins is not None
        else ()
    )
    se_pair: list[float | None] = [None, None]
    if auto_bins:
        k0, k1 = max(1.0, float(dyadic_kappas[0])), max(1.0, float(dyadic_kappas[1]))
        scales = ((35_000_000, k0), (3_000_000, k1))
        sys_v = max(0.0, float(sys_var_log2_auto))
        win_ses: tuple[list[NDArray[np.float64]], list[NDArray[np.float64]]] = ([], [])
        tot_omega, tot_bp = 0.0, 0.0
        for br in auto_bins:
            s_c = np.asarray(br.starts, dtype=np.int64)
            e_c = np.asarray(br.ends, dtype=np.int64)
            w_r = np.asarray(br.weights, dtype=np.float64)
            u_c = (
                (~np.asarray(br.masked, dtype=np.bool_)) & np.isfinite(w_r) & (w_r > 0)
            )
            if not bool(np.any(u_c)):
                continue
            w_c = np.where(u_c, w_r, 0.0)
            tot_omega += float(np.sum(w_c))
            tot_bp += float(np.sum(np.maximum(e_c[u_c] - s_c[u_c], 0)))
            pos_w = (e_c - s_c)[e_c > s_c]
            b_sz = max(1, int(np.median(pos_w))) if pos_w.size > 0 else 5_000
            c_arr = np.asarray(br.contigs)
            diff_c = (c_arr[1:] != c_arr[:-1]).astype(np.int64)
            c_ids = np.cumsum(np.concatenate(([0], diff_c)))
            cum_w = np.concatenate(([0.0], np.cumsum(w_c)))
            cum_u = np.concatenate(([0], np.cumsum(u_c.astype(np.int64))))
            for idx, (win_bp, kap) in enumerate(scales):
                bs, be = partition_contiguous_superblocks(
                    c_ids,
                    bin_size=b_sz,
                    block_bp=win_bp,
                    starts=s_c,
                    ends=e_c,
                    max_gap_bp=2_000_000,
                )
                n_w, om, u_n = be - bs, cum_w[be] - cum_w[bs], cum_u[be] - cum_u[bs]
                span_ok = (e_c[be - 1] - s_c[bs]) >= int(0.75 * win_bp)
                keep = (n_w > 0) & span_ok & (u_n >= 0.5 * n_w) & (om > 0.0)
                if bool(np.any(keep)):
                    om_k = om[keep]
                    se_k = np.sqrt(np.maximum(kap / om_k, 1.0 / om_k + sys_v) + 1e-8)
                    win_ses[idx].append(se_k)
        for idx, (win_bp, kap) in enumerate(scales):
            if win_ses[idx]:
                se_pair[idx] = float(np.median(np.concatenate(win_ses[idx])))
            elif tot_omega > 0.0 and tot_bp > 0.0:
                om_e = max((tot_omega / tot_bp) * float(win_bp), 1e-12)
                se_pair[idx] = math.sqrt(max(kap / om_e, 1.0 / om_e + sys_v) + 1e-8)

    if se_pair[0] is not None and se_pair[1] is not None:
        r35_v = 2.0 * (2.0 ** min(z_target * se_pair[0], 20.0) - 1.0)
        r3_v = 2.0 * (2.0 ** min(z_target * se_pair[1], 20.0) - 1.0)
        raw_35 = min(max(r35_v, 0.005), 0.999)
        raw_3 = min(max(r3_v, 0.005), 0.999)
    else:
        d_mb = max(float(sample_depth_per_mb), 1.0)
        v_sys = max(float(sys_var_per_mb), 0.0)
        r35_v = 2.0 * z_target * math.sqrt(1.0 / (d_mb * 35.0) + v_sys / 35.0)
        r3_v = 2.0 * z_target * math.sqrt(1.0 / (d_mb * 3.0) + v_sys / 3.0)
        raw_35 = min(max(r35_v, 0.005), 0.999)
        raw_3 = min(max(r3_v, raw_35), 0.999)
    lod_35 = min(_eff_to_bio_ff(raw_35, mu_f, mu_m) * lod_scale, 1.0)
    lod_3 = min(max(_eff_to_bio_ff(raw_3, mu_f, mu_m) * lod_scale, lod_35), 1.0)
    return PrenatalLoDMetrics(lod_ff_35mb=lod_35, lod_ff_3mb=lod_3)


def _apply_chaotic_genome_guard(
    segments: Sequence[SegmentResult],
) -> tuple[tuple[SegmentResult, ...], tuple[str, ...]]:
    auto_bp: dict[str, int] = {}
    for seg in segments:
        nc = normalize_chr(seg.contig)
        if seg.call is not None and nc not in _NON_AUTOSOME_CHRS:
            auto_bp[nc] = auto_bp.get(nc, 0) + max(0, int(seg.end - seg.start))
    qual = [bp for bp in auto_bp.values() if bp >= _CHAOS_AUTOSOME_MIN_BP]
    if len(qual) < _CHAOS_MIN_AUTOSOMES or sum(qual) < _CHAOS_TOTAL_MIN_BP:
        return tuple(segments), ()
    guarded = tuple(
        replace(s, origin_call="INDETERMINATE", mosaic_fraction=None, mosaic_ci=None)
        if s.origin_call is not None
        else s
        for s in segments
    )
    return guarded, (_CHAOS_WARNING,)
