"""Prenatal segment origin scoring, chaotic-genome guard, and adaptive LoD calculation."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import replace
from typing import Final, Literal

import numpy as np
import pyarrow as pa
import scipy.special
from numpy.typing import NDArray

from ccnv._core import FRAG_BAND_EDGES
from ccnv.features.fragmentomics import resolve_fisher_moment_weights
from ccnv.models import (
    BRANCH_AUTOSOMAL,
    NUM_FRAG_BANDS,
    NUM_MOTIF_GROUPS,
    BinResult,
    FetalFractionResult,
    PrenatalLoDMetrics,
    PrenatalModelMetadata,
    SampleBuffers,
    SCACall,
    SegmentResult,
    normalize_chr,
    reconstruct_sample_grid,
)
from ccnv.stats.fragmentomics import FRAG_MIN_LEN, FRAG_NUM_BINS, align_histogram
from ccnv.stats.mosaic import integrate_bounded_loglik_gl16
from ccnv.stats.superblocks import partition_contiguous_superblocks

__all__ = [
    "BandPrefixSums",
    "PrenatalLoDMetrics",
    "anchor_dm_simplex",
    "anchored_dm_log_bf",
    "annotate_prenatal_origin_and_lod",
    "annotate_sample_prenatal_segments",
    "classify_segment_origin_5state",
    "collapse_hist_to_24_bands",
]

_T4_LOG_NORM: Final[float] = float(
    scipy.special.gammaln(2.5)
    - scipy.special.gammaln(2.0)
    - 0.5 * math.log(4.0 * math.pi)
)
_F64 = NDArray[np.float64]
_OptF64 = _F64 | None
_DmSpec = tuple[_OptF64, _OptF64, _OptF64, _OptF64, float]
_LARGE_SPAN_BP: Final[int] = 10_000_000
_CHAOS_MIN_AUTOSOMES: Final[int] = 3
_CHAOS_AUTOSOME_MIN_BP: Final[int] = 10_000_000
_CHAOS_TOTAL_MIN_BP: Final[int] = 100_000_000
_CHAOS_WARNING: Final[str] = "WARN_CHAOTIC_GENOME_SUSPECTED_MALIGNANCY"
_MOSAIC_LO: Final[float] = 0.05
_MOSAIC_HI: Final[float] = 0.95
_LARGE_LOG_PRIORS: Final[dict[str, float]] = {
    "FETAL_CONSTITUTIONAL": math.log(0.45),
    "PLACENTAL_MOSAIC": math.log(0.45),
    "MATERNAL_UNINHERITED": math.log(0.0475),
    "MATERNAL_AND_FETAL_INHERITED": math.log(0.0475),
    "MATERNAL_MOSAIC": math.log(0.005),
}
_FOCAL_LOG_PRIORS: Final[dict[str, float]] = {
    "FETAL_CONSTITUTIONAL": math.log(0.15),
    "PLACENTAL_MOSAIC": math.log(0.10),
    "MATERNAL_UNINHERITED": math.log(0.35),
    "MATERNAL_AND_FETAL_INHERITED": math.log(0.35),
    "MATERNAL_MOSAIC": math.log(0.05),
}
_SHORT_FRAG_BAND_STOP: Final[int] = int(
    np.searchsorted(FRAG_BAND_EDGES, 150, side="right") - 1
)
_NON_AUTOSOME_CHRS: Final[frozenset[str]] = frozenset({"X", "Y", "M", "MT"})
_BAND_OFFSETS: Final[NDArray[np.int64]] = (
    np.asarray(FRAG_BAND_EDGES, dtype=np.int64) - FRAG_MIN_LEN
)


class BandPrefixSums:
    """O(log U) width-parameterized cumulative channel prefix sum query engine."""

    __slots__ = ("_contig_data", "_num_channels")

    def __init__(
        self,
        sample_bands: NDArray[np.uint32],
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


def _t4_ll(r_obs: float, r_exp: float, sigma_r: float, sigma_prop: float) -> float:
    s2 = 0.5 * max(sigma_r * sigma_r + sigma_prop * sigma_prop, 1e-8)
    z2 = ((r_obs - r_exp) ** 2) / (4.0 * s2)
    return float(_T4_LOG_NORM - 0.5 * math.log(s2) - 2.5 * math.log1p(z2))


def _clip_phi(num: float, den: float) -> float:
    return min(max(num / max(den, 1e-6), 1e-6), 1.0 - 1e-6)


def _fetal_share_phi(c_f: float, c_m: float, f_bio: float) -> float:
    cf_n = max(c_f, 0.0) * f_bio
    return _clip_phi(cf_n, max(c_m, 0.0) * (1.0 - f_bio) + cf_n)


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
    min_reads: float = 1_000.0,
) -> NDArray[np.float64] | None:
    if prefix_sums is None:
        return None
    acc = np.zeros(width, dtype=np.float64)
    for seg in segments:
        if seg.call is None and normalize_chr(seg.contig) not in _NON_AUTOSOME_CHRS:
            acc += prefix_sums.query(seg.contig, seg.start, seg.end)
    if float(np.sum(acc)) < min_reads:
        return None
    return _norm_simplex(acc)


def _coerce_counts(
    raw: NDArray[np.float64] | None, width: int, name: str
) -> NDArray[np.float64] | None:
    if raw is None:
        return None
    arr = np.asarray(raw, dtype=np.float64).ravel()
    if arr.size != width:
        raise ValueError(f"{name} must have {width} items, got {arr.size}")
    return arr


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


def _integrate_mosaic_state(
    m_low: float,
    m_high: float,
    delta_cn: float,
    depth_scale: float,
    f_bio: float,
    f_se: float,
    *,
    is_fetal: bool,
    r_obs: float,
    sigma_r: float,
    k_band_counts: NDArray[np.float64] | None = None,
    p_fetal_24: NDArray[np.float64] | None = None,
    p_maternal_24: NDArray[np.float64] | None = None,
    alpha_dm: float = 10_000.0,
    c_f0: float = 2.0,
    se_slope: float | None = None,
    dm: _DmEvidence | None = None,
) -> tuple[float, float, float]:
    """Integrate coupled Student-t4 depth + DM mosaic likelihood via adaptive GL16."""
    ev = (
        dm
        if dm is not None
        else _DmEvidence(
            ((k_band_counts, p_fetal_24, p_maternal_24, None, alpha_dm),), f_bio
        )
    )
    eff_slope = abs(delta_cn) * f_se if se_slope is None else se_slope
    denom = delta_cn * depth_scale
    m_raw = (r_obs - 1.0) / denom if abs(denom) > 1e-9 else 0.5 * (m_low + m_high)
    m_star = min(max(m_raw, m_low), m_high)
    sig_m = math.hypot(sigma_r, m_star * eff_slope) / max(abs(denom), 1e-6)
    delta = 2.0 * delta_cn

    def _eval_joint_ll(m_vals: NDArray[np.float64]) -> NDArray[np.float64]:
        out = np.empty(m_vals.size, dtype=np.float64)
        for idx, m in enumerate(m_vals):
            mf = float(m)
            if is_fetal:
                cf = max(c_f0 + delta * mf, 0.0)
                phi = _clip_phi(cf * f_bio, 2.0 * (1.0 - f_bio) + cf * f_bio)
            else:
                cm = max(2.0 + delta * mf, 0.0)
                phi = _clip_phi(c_f0 * f_bio, cm * (1.0 - f_bio) + c_f0 * f_bio)
            r_exp = 1.0 + denom * mf
            out[idx] = _t4_ll(r_obs, r_exp, sigma_r, mf * eff_slope) + ev.ll(phi)
        return out

    hw = max(8.0 * sig_m, 1e-6)
    return integrate_bounded_loglik_gl16(
        _eval_joint_ll, m_low, m_high, mode_hint=m_star, peak_half_width=hw
    )


def classify_segment_origin_5state(
    r_obs: float,
    k_band_counts: NDArray[np.float64] | None,
    p_fetal_24: Sequence[float] | NDArray[np.floating] | None,
    p_maternal_24: Sequence[float] | NDArray[np.floating] | None,
    p_plasma_0: Sequence[float] | NDArray[np.floating] | None,
    active_ff: float,
    active_ff_se: float,
    is_gain: bool,
    *,
    depth_ff: float | None = None,
    twin_min_ff: float | None = None,
    fetal_baseline_cn: int = 2,
    alpha_dm: float = 10_000.0,
    sigma_r: float = 0.005,
    span_bp: int | None = None,
    k_motif_counts: NDArray[np.float64] | None = None,
    p_fetal_motif_8: Sequence[float] | NDArray[np.floating] | None = None,
    p_maternal_motif_8: Sequence[float] | NDArray[np.floating] | None = None,
    p_plasma_motif_0: Sequence[float] | NDArray[np.floating] | None = None,
    alpha_dm_motif: float = 10_000.0,
) -> tuple[str, dict[str, float], float | None, tuple[float, float] | None]:
    """Classify segment biological origin across 5 coupled Student-t4 Depth + DM hypotheses."""
    if isinstance(fetal_baseline_cn, bool) or fetal_baseline_cn not in (1, 2):
        raise ValueError(f"fetal_baseline_cn must be 1 or 2, got {fetal_baseline_cn!r}")
    k_arr = _coerce_counts(k_band_counts, NUM_FRAG_BANDS, "k_band_counts")
    k_m8 = _coerce_counts(k_motif_counts, NUM_MOTIF_GROUPS, "k_motif_counts")
    f_bio = float(np.clip(active_ff, 0.001, 0.60))
    f_dep = float(np.clip(active_ff if depth_ff is None else depth_ff, 0.001, 0.60))

    pf24, pm24, p0_24 = (
        _to_simplex(x, NUM_FRAG_BANDS) for x in (p_fetal_24, p_maternal_24, p_plasma_0)
    )
    pf8, pm8, p0_8 = (
        _to_simplex(x, NUM_MOTIF_GROUPS)
        for x in (p_fetal_motif_8, p_maternal_motif_8, p_plasma_motif_0)
    )
    dm = _DmEvidence(
        ((k_arr, pf24, pm24, p0_24, alpha_dm), (k_m8, pf8, pm8, p0_8, alpha_dm_motif)),
        f_bio,
    )

    c_f0, delta = float(fetal_baseline_cn), (1.0 if is_gain else -1.0)
    delta_cn = 0.5 * delta
    f_dep_deriv = (f_dep * (1.0 - f_dep)) / max(f_bio * (1.0 - f_bio), 1e-6)
    f_se = math.hypot(max(float(active_ff_se) * f_dep_deriv, 0.001), 0.05 * f_dep)
    b0 = 2.0 * (1.0 - f_dep) + c_f0 * f_dep
    df_d, dm_d = 2.0 / (b0 * b0), c_f0 / (b0 * b0)

    cand_ffs: tuple[float, ...] = (f_bio,)
    if twin_min_ff is not None and twin_min_ff > 0.0:
        f_1 = float(np.clip(twin_min_ff, 1e-4, f_bio))
        cand_ffs = (f_bio, f_1, float(np.clip(f_bio - f_1, 1e-4, f_bio)))
    cand_lls: list[float] = []
    for f_aff in cand_ffs:
        cf_n = max(c_f0 * f_bio + delta * f_aff, 0.0)
        phi = _clip_phi(cf_n, 2.0 * (1.0 - f_bio) + cf_n)
        rel = f_aff / f_bio
        se_a = df_d * (f_se if f_aff == f_bio else math.hypot(f_se * rel, 0.04 * f_dep))
        r_e = 1.0 + (delta * f_dep * rel) / b0
        cand_lls.append(_t4_ll(r_obs, r_e, sigma_r, se_a) + dm.ll(phi))
    twin_occ = math.log(len(cand_ffs))
    ll_fc = float(scipy.special.logsumexp(cand_lls)) - twin_occ

    def _mos(
        scale: float, *, is_fetal: bool, se_slope: float
    ) -> tuple[float, float, float]:
        return _integrate_mosaic_state(
            _MOSAIC_LO,
            _MOSAIC_HI,
            delta_cn,
            scale,
            f_bio,
            f_se,
            is_fetal=is_fetal,
            r_obs=r_obs,
            sigma_r=sigma_r,
            c_f0=c_f0,
            se_slope=se_slope,
            dm=dm,
        )

    ll_cpm, m_cpm, v_cpm = _mos((2.0 / b0) * f_dep, is_fetal=True, se_slope=df_d * f_se)
    ll_cpm -= twin_occ

    phi_mu = _fetal_share_phi(c_f0, 2.0 + delta, f_bio)
    r_mu = 1.0 + (delta * (1.0 - f_dep)) / b0
    ll_mu = _t4_ll(r_obs, r_mu, sigma_r, dm_d * f_se) + dm.ll(phi_mu)

    se_mfi = (abs(2.0 - c_f0) / (b0 * b0)) * f_se
    phi_mfi = (
        f_bio
        if fetal_baseline_cn == 2
        else _fetal_share_phi(c_f0 + delta, 2.0 + delta, f_bio)
    )
    ll_mfi = _t4_ll(r_obs, 1.0 + delta / b0, sigma_r, se_mfi) + dm.ll(phi_mfi)

    ll_mm, m_mat, v_mat = _mos(
        (2.0 / b0) * (1.0 - f_dep), is_fetal=False, se_slope=dm_d * f_se
    )

    pri = (
        _FOCAL_LOG_PRIORS
        if (span_bp is not None and span_bp < _LARGE_SPAN_BP)
        else _LARGE_LOG_PRIORS
    )
    lj = {
        k: ll + pri[k]
        for k, ll in (
            ("FETAL_CONSTITUTIONAL", ll_fc),
            ("PLACENTAL_MOSAIC", ll_cpm),
            ("MATERNAL_UNINHERITED", ll_mu),
            ("MATERNAL_AND_FETAL_INHERITED", ll_mfi),
            ("MATERNAL_MOSAIC", ll_mm),
        )
    }
    max_lj = max(lj.values())
    unnorm = {k: math.exp(v - max_lj) for k, v in lj.items()}
    s_post = sum(unnorm.values())
    posteriors = {k: v / s_post for k, v in unnorm.items()}
    best = max(posteriors, key=lambda k: posteriors[k])
    call = "INDETERMINATE" if posteriors[best] < 0.80 else best

    mosaic_frac: float | None = None
    mosaic_ci: tuple[float, float] | None = None
    if call in ("PLACENTAL_MOSAIC", "MATERNAL_MOSAIC"):
        is_pm = call == "PLACENTAL_MOSAIC"
        m_hat = m_cpm if is_pm else m_mat
        se_m = math.sqrt(max(v_cpm if is_pm else v_mat, 1e-6))
        mosaic_frac = round(float(np.clip(m_hat, _MOSAIC_LO, _MOSAIC_HI)), 4)
        mosaic_ci = (
            round(float(max(_MOSAIC_LO, m_hat - 1.96 * se_m)), 4),
            round(float(min(_MOSAIC_HI, m_hat + 1.96 * se_m)), 4),
        )
    return call, posteriors, mosaic_frac, mosaic_ci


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


def annotate_prenatal_origin_and_lod(
    segments: Sequence[SegmentResult],
    *,
    prefix_sums: BandPrefixSums | None = None,
    p_fetal_density: Sequence[float] | NDArray[np.floating] | None = None,
    p_maternal_density: Sequence[float] | NDArray[np.floating] | None = None,
    mu_fetal_w: float = 1.0,
    mu_maternal_w: float = 1.0,
    active_ff: float = 0.0,
    active_ff_se: float = 0.01,
    sca_call: SCACall = "XX",
    sample_depth_per_mb: float = 10000.0,
    sys_var_per_mb: float = 0.0001,
    z_threshold: float = 5.0,
    twin_min_ff: float | None = None,
    twin_fetal_sexes: tuple[str, str] | None = None,
    sizing_shift_bp: float = 0.0,
    motif_prefix_sums: BandPrefixSums | None = None,
    p_fetal_motif_8: Sequence[float] | NDArray[np.floating] | None = None,
    p_maternal_motif_8: Sequence[float] | NDArray[np.floating] | None = None,
    alpha_dm_frag: float = 10_000.0,
    alpha_dm_motif: float = 10_000.0,
    bins: Sequence[BinResult] | None = None,
    dyadic_kappas: tuple[float, float] = (1.0, 1.0),
    sys_var_log2_auto: float = 0.0,
) -> tuple[tuple[SegmentResult, ...], PrenatalLoDMetrics, tuple[str, ...]]:
    """Annotate segments with stoichiometry, 5-state origin, LoD_FF, and chaos guard."""
    f_act = float(np.clip(active_ff, 0.0, 0.60))
    mu_f, mu_m = max(float(mu_fetal_w), 1e-4), max(float(mu_maternal_w), 1e-4)
    has_twin = twin_min_ff is not None and f_act > 0.0
    lod_scale = (
        max(f_act / max(float(twin_min_ff), 1e-4), 1.0)
        if has_twin and twin_min_ff is not None
        else 1.0
    )
    lod_metrics = _compute_prenatal_lod(
        sample_depth_per_mb,
        sys_var_per_mb,
        z_threshold,
        lod_scale,
        bins=bins,
        dyadic_kappas=dyadic_kappas,
        sys_var_log2_auto=sys_var_log2_auto,
        mu_f=mu_f,
        mu_m=mu_m,
    )

    f_bio_seg = float(np.clip(f_act, 0.001, 0.60))

    def _prep_pair(
        pf_raw: Sequence[float] | NDArray[np.floating] | None,
        pm_raw: Sequence[float] | NDArray[np.floating] | None,
        width: int,
        ps: BandPrefixSums | None,
        shift: float = 0.0,
    ) -> tuple[_OptF64, _OptF64, _OptF64]:
        pf_v = _to_simplex(pf_raw, width, sizing_shift_bp=shift)
        pm_v = _to_simplex(pm_raw, width, sizing_shift_bp=shift)
        if pf_v is None or pm_v is None:
            return None, None, None
        return pf_v, pm_v, _neutral_autosomal_marginal(ps, segments, width)

    pf24, pm24, p0_24 = _prep_pair(
        p_fetal_density,
        p_maternal_density,
        NUM_FRAG_BANDS,
        prefix_sums,
        sizing_shift_bp,
    )
    pf8, pm8, p0_8 = _prep_pair(
        p_fetal_motif_8, p_maternal_motif_8, NUM_MOTIF_GROUPS, motif_prefix_sums
    )
    af_eff, am_eff = max(float(alpha_dm_frag), 1.0), max(float(alpha_dm_motif), 1.0)

    f_eff = min(max((f_act * mu_f) / ((1.0 - f_act) * mu_m + f_act * mu_f), 0.0), 0.60)
    f_min_eff = (
        min(max(f_eff * (float(twin_min_ff) / max(f_act, 1e-6)), 0.0), f_eff)
        if has_twin and twin_min_ff is not None
        else f_eff
    )

    tot_x, tot_y = 0, 0
    called_x, called_y = {"gain": 0, "loss": 0}, {"gain": 0, "loss": 0}
    x_segs: dict[str, list[tuple[float, int]]] = {"gain": [], "loss": []}
    for s in segments:
        nc, bc = normalize_chr(s.contig), max(0, s.bin_count)
        if nc == "X":
            tot_x += bc
            if s.call in called_x:
                called_x[s.call] += bc
                if bc > 0:
                    x_segs[s.call].append((float(s.ratio), bc))
        elif nc == "Y":
            tot_y += bc
            if s.call in called_y:
                called_y[s.call] += bc

    x_base: dict[str, float] = {}
    for d_key, pairs in x_segs.items():
        if tot_x > 0 and called_x[d_key] >= 0.75 * tot_x and pairs:
            half_w, acc_w = 0.5 * called_x[d_key], 0
            for r_val, bc in sorted(pairs):
                acc_w += bc
                if acc_w >= half_w:
                    x_base[d_key] = r_val
                    break

    is_aneuploid = sca_call not in ("XX", "XY")
    is_mm = twin_fetal_sexes == ("M", "M")
    is_hemi_x = sca_call == "XY" and (twin_min_ff is None or is_mm)
    f_wx = f_eff if is_mm else f_min_eff
    hi_lim = max(2.5 * f_act, f_act + 0.15)
    xy_off = 0.0
    if is_hemi_x and "loss" in x_base:
        xl = x_base["loss"]
        eh = math.log2(max(1e-6, 1.0 - 0.5 * f_wx)) if f_wx > 0.0 else 0.0
        imp = _eff_to_bio_ff(
            2.0 * abs(2.0 ** min(20.0, max(-20.0, xl)) - 1.0), mu_f, mu_m
        )
        if abs(xl) >= 0.5 * abs(eh) and imp <= hi_lim:
            xy_off = xl

    annotated: list[SegmentResult] = []
    for seg in segments:
        nc = normalize_chr(seg.contig)
        is_y, is_gono, has_call = nc == "Y", nc in {"X", "Y"}, seg.call is not None
        expected_ratio: float | None = None
        implied_ff: float | None = None
        discordant, reason, conc_xy_x = False, None, False
        f_base_cn, ratio_rel, exp_rel, r_obs_rel = 2, seg.ratio, 0.0, 1.0

        if is_y:
            whole_y = (
                seg.call is not None
                and tot_y > 0
                and called_y.get(seg.call, 0) >= 0.75 * tot_y
            )
            y_bad = sca_call in ("XYY", "DISCORDANT_MIXED") or (
                sca_call in ("XX", "XO", "XXX") and has_call
            )
            if y_bad or whole_y:
                discordant, reason = True, "SCA_DISCORDANT"
        else:
            whole_x = False
            if nc == "X" and seg.call is not None and seg.call in x_base:
                rb = 2.0 ** min(20.0, max(-20.0, x_base[seg.call]))
                rs = 2.0 ** min(20.0, max(-20.0, seg.ratio))
                is_focal_x = seg.bin_count < 0.25 * tot_x and abs(rs - rb) > max(
                    1e-4, 0.25 * abs(1.0 - rb)
                )
                whole_x = not is_focal_x
            f_base_cn = 1 if (nc == "X" and is_hemi_x and not whole_x) else 2
            base_off = xy_off if f_base_cn == 1 else 0.0
            ratio_rel = seg.ratio - base_off
            x_loss_eff = f_wx if (whole_x and sca_call == "XY") else f_min_eff
            if f_min_eff <= 0.0 and x_loss_eff <= 0.0:
                exp_rel = 0.0
            elif f_base_cn == 1:
                b0_m = max(1e-6, 2.0 - f_min_eff)
                num_m = 2.0 if ratio_rel >= 0.0 else max(1e-6, 2.0 * (1.0 - f_min_eff))
                exp_rel = math.log2(num_m / b0_m)
            elif ratio_rel >= 0.0:
                exp_rel = math.log2(1.0 + 0.5 * f_min_eff)
            else:
                exp_rel = math.log2(max(1e-6, 1.0 - 0.5 * x_loss_eff))
            exp_val = base_off + exp_rel
            expected_ratio = float(exp_val)
            clamped_r = (
                0.0 if math.isnan(ratio_rel) else min(20.0, max(-20.0, ratio_rel))
            )
            r_obs_rel = 2.0**clamped_r
            dr = abs(r_obs_rel - 1.0)
            raw_imp = (2.0 * dr) / (1.0 + dr) if f_base_cn == 1 else 2.0 * dr
            raw_imp_bio = _eff_to_bio_ff(raw_imp, mu_f, mu_m)
            implied_ff = min(1.0, max(0.0, raw_imp_bio))
            if is_gono and is_aneuploid:
                discordant, reason = True, "SCA_DISCORDANT"
            elif whole_x:
                xy_ok = (
                    sca_call == "XY"
                    and seg.call == "loss"
                    and abs(seg.ratio) >= 0.5 * abs(exp_val)
                    and raw_imp_bio <= hi_lim
                )
                if xy_ok:
                    conc_xy_x = True
                else:
                    discordant, reason = True, "SCA_DISCORDANT"
            elif has_call and abs(ratio_rel) < 0.5 * abs(exp_rel):
                discordant, reason = True, "SUB_FETAL_RATIO"
            elif has_call and raw_imp_bio > hi_lim:
                discordant, reason = True, "SUPER_FETAL_RATIO"

        frag_sr: float | None = None
        frag_llr: float | None = None
        origin_call: str | None = None
        mos_f: float | None = None
        mos_ci: tuple[float, float] | None = None
        ps_f, ps_m = prefix_sums, motif_prefix_sums
        k_s = None if ps_f is None else ps_f.query(seg.contig, seg.start, seg.end)
        k_m = None if ps_m is None else ps_m.query(seg.contig, seg.start, seg.end)
        has_fk = k_s is not None and float(np.sum(k_s)) > 0.0
        has_mk = k_m is not None and float(np.sum(k_m)) > 0.0
        seg_gain = (
            (ratio_rel >= 0.0)
            if (not has_call or ratio_rel != seg.ratio)
            else (seg.call == "gain")
        )
        if has_fk and k_s is not None:
            frag_sr = float(np.sum(k_s[:_SHORT_FRAG_BAND_STOP]) / float(np.sum(k_s)))
            if not is_y and pf24 is not None and pm24 is not None:
                c_f0_s, delta_s = float(f_base_cn), (1.0 if seg_gain else -1.0)
                phi_fc = _fetal_share_phi(c_f0_s + delta_s, 2.0, f_bio_seg)
                phi_mu = _fetal_share_phi(c_f0_s, 2.0 + delta_s, f_bio_seg)
                frag_llr = anchored_dm_log_bf(
                    k_s,
                    p0_24,
                    pf24,
                    pm24,
                    phi_num=phi_fc,
                    phi_den=phi_mu,
                    f_bio=f_bio_seg,
                    alpha=af_eff,
                )

        can_origin = (
            (has_fk or has_mk)
            and has_call
            and not is_y
            and not conc_xy_x
            and reason != "SCA_DISCORDANT"
        )
        if can_origin:
            sig_l2 = (
                abs(seg.ratio / seg.zscore)
                if abs(seg.zscore) > 1e-6
                else 1.0 / math.sqrt(max(seg.weight, 1e-6))
            )
            use_f = has_fk and pf24 is not None
            origin_call, _, mos_f, mos_ci = classify_segment_origin_5state(
                r_obs_rel,
                k_s if use_f else None,
                pf24 if use_f else None,
                pm24 if use_f else None,
                p0_24 if use_f else None,
                f_act,
                active_ff_se,
                seg_gain,
                depth_ff=f_eff,
                twin_min_ff=twin_min_ff,
                fetal_baseline_cn=f_base_cn,
                alpha_dm=af_eff,
                sigma_r=max(math.log(2.0) * r_obs_rel * sig_l2, 0.002),
                span_bp=max(0, int(seg.end - seg.start)),
                k_motif_counts=k_m if has_mk else None,
                p_fetal_motif_8=pf8,
                p_maternal_motif_8=pm8,
                p_plasma_motif_0=p0_8,
                alpha_dm_motif=am_eff,
            )

        ploidy = seg.baseline_ploidy
        if nc == "X" and is_hemi_x and has_call and not conc_xy_x and f_base_cn == 1:
            if origin_call in ("FETAL_CONSTITUTIONAL", "PLACENTAL_MOSAIC"):
                ploidy = 1
            elif origin_call is not None and origin_call.startswith("MATERNAL_"):
                ploidy = 2

        annotated.append(
            replace(
                seg,
                expected_ratio=expected_ratio,
                implied_ff=implied_ff,
                discordant=discordant,
                discordance_reason=reason,
                frag_short_ratio=frag_sr,
                frag_llr_size=frag_llr,
                origin_call=origin_call,
                mosaic_fraction=mos_f,
                mosaic_ci=mos_ci,
                baseline_ploidy=ploidy,
            )
        )

    guarded, extra_warnings = _apply_chaotic_genome_guard(annotated)
    return guarded, lod_metrics, extra_warnings


def annotate_sample_prenatal_segments(
    segments: Sequence[SegmentResult],
    sample: SampleBuffers,
    *,
    bin_usable: NDArray[np.bool_] | None = None,
    prenatal_meta: PrenatalModelMetadata | None = None,
    prenatal_result: FetalFractionResult,
    z_threshold: float = 5.0,
    bins: Sequence[BinResult] | None = None,
    dyadic_kappas: tuple[float, float] = (1.0, 1.0),
    sys_var_log2_auto: float = 0.0,
) -> tuple[tuple[SegmentResult, ...], PrenatalLoDMetrics, tuple[str, ...]]:
    """Annotate sample segments with prenatal origin, adaptive LoD_FF, and chaos-guard warnings from band/motif prefix sums."""
    bufs = SampleBuffers.coerce(sample)
    ps_frag = BandPrefixSums.from_sample_table(bufs, bin_usable, channel="frag_bands")
    ps_motif = BandPrefixSums.from_sample_table(
        bufs, bin_usable, channel="motif_groups"
    )
    tot_mb = max(sum(bufs.meta.contig_lengths.values()) / 1e6, 1e-6)
    depth_per_mb = float(np.sum(bufs.count)) / tot_mb
    mu_f, mu_m = resolve_fisher_moment_weights(bufs, prenatal_meta)
    pr, pm = prenatal_result, prenatal_meta
    f_twin_min: float | None = None
    if pr.gestation == "twin":
        if (
            pr.fetal_sexes == ("F", "M")
            and pr.male_ff is not None
            and pr.female_ff is not None
        ):
            r_min = float(min(pr.male_ff, pr.female_ff))
            f_twin_min = (
                max(r_min, 1e-4) if r_min > 0.0 else min(0.01, 0.5 * pr.active_ff)
            )
        else:
            f_twin_min = 0.5 * float(pr.active_ff)
    fm = bufs.meta.fragmentomics
    shift_bp = 0.0 if fm is None else fm.sizing_shift_bp
    return annotate_prenatal_origin_and_lod(
        segments,
        prefix_sums=ps_frag,
        motif_prefix_sums=ps_motif,
        p_fetal_density=None if pm is None else pm.p_fetal_density,
        p_maternal_density=None if pm is None else pm.p_maternal_density,
        p_fetal_motif_8=None if pm is None else pm.p_fetal_motif_8,
        p_maternal_motif_8=None if pm is None else pm.p_maternal_motif_8,
        alpha_dm_frag=10_000.0 if pm is None else pm.alpha_dm_frag,
        alpha_dm_motif=10_000.0 if pm is None else pm.alpha_dm_motif,
        mu_fetal_w=mu_f,
        mu_maternal_w=mu_m,
        active_ff=pr.active_ff,
        active_ff_se=0.01 if pr.active_ff_se is None else pr.active_ff_se,
        sca_call=pr.sca.call,
        sample_depth_per_mb=depth_per_mb,
        z_threshold=z_threshold,
        twin_min_ff=f_twin_min,
        twin_fetal_sexes=pr.fetal_sexes,
        sizing_shift_bp=shift_bp,
        bins=bins,
        dyadic_kappas=dyadic_kappas,
        sys_var_log2_auto=sys_var_log2_auto,
    )
