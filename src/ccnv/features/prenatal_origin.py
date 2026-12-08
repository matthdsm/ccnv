"""Prenatal segment origin scoring and Limit-of-Detection calculation.

Implements the 5-State Self-Referenced (p0, pF) Coupled Depth and Dirichlet-Multinomial
origin engine, 16-node Gauss-Legendre mosaic quadrature, O(log U) 24-band prefix sums,
and analytical Limit-of-Detection (LoD) calculations.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Final

import numpy as np
import pyarrow as pa
import scipy.special
from numpy.typing import NDArray

from ccnv._core import FRAG_BAND_EDGES
from ccnv.features.fragmentomics import resolve_fisher_moment_weights
from ccnv.models import (
    NUM_FRAG_BANDS,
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

__all__ = [
    "BandPrefixSums",
    "PrenatalLoDMetrics",
    "annotate_prenatal_origin_and_lod",
    "annotate_sample_prenatal_segments",
    "classify_segment_origin_5state",
]

_QUAD_NODES_16: Final[tuple[NDArray[np.float64], NDArray[np.float64]]] = (
    np.polynomial.legendre.leggauss(16)
)
_STATE_LOG_PRIOR: Final[float] = math.log(0.20)
_SHORT_FRAG_BAND_STOP: Final[int] = int(
    np.searchsorted(FRAG_BAND_EDGES, 150, side="right") - 1
)


class BandPrefixSums:
    """O(log U) 24-band cumulative prefix sum query engine across genomic bins."""

    __slots__ = ("_contig_data",)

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

        bands_f64 = np.asarray(sample_bands, dtype=np.float64)
        if bin_usable is not None:
            usable_mask = np.asarray(bin_usable, dtype=np.bool_)
            bands_f64 = np.where(usable_mask[:, None], bands_f64, 0.0)

        for c_idx, c_name in enumerate(contig_names):
            norm_name = normalize_chr(c_name)
            idx = np.flatnonzero(bin_contigs == c_idx)
            if idx.size == 0:
                continue
            starts_c = np.asarray(bin_starts[idx], dtype=np.int64)
            ends_c = np.asarray(bin_ends[idx], dtype=np.int64)
            cum_c = np.zeros((idx.size + 1, NUM_FRAG_BANDS), dtype=np.float64)
            cum_c[1:] = np.cumsum(bands_f64[idx], axis=0)
            self._contig_data[norm_name] = (starts_c, ends_c, cum_c)

    @classmethod
    def from_sample_table(
        cls,
        sample: SampleBuffers | pa.Table,
        bin_usable: NDArray[np.bool_] | None = None,
    ) -> BandPrefixSums | None:
        """Construct BandPrefixSums engine from SampleBuffers or pa.Table."""
        bufs = SampleBuffers.coerce(sample)
        if bufs.num_rows == 0 or bufs.frag_bands is None:
            return None
        codes, names, starts_u32, ends_u32 = reconstruct_sample_grid(bufs.meta)
        return cls(
            sample_bands=bufs.frag_bands,
            bin_contigs=np.asarray(codes, dtype=np.int16),
            contig_names=names,
            bin_starts=np.asarray(starts_u32, dtype=np.int64),
            bin_ends=np.asarray(ends_u32, dtype=np.int64),
            bin_usable=bin_usable,
        )

    def query(self, contig: str, start: int, end: int) -> NDArray[np.float64]:
        """Query 24-band cumulative count vector in [start, end) on contig in O(log U)."""
        data = self._contig_data.get(normalize_chr(contig))
        if data is None:
            return np.zeros(NUM_FRAG_BANDS, dtype=np.float64)

        starts_c, ends_c, cum_c = data
        i_start = int(np.searchsorted(ends_c, start, side="right"))
        i_end = int(np.searchsorted(starts_c, end, side="left"))
        if i_start >= i_end:
            return np.zeros(NUM_FRAG_BANDS, dtype=np.float64)
        return np.asarray(cum_c[i_end] - cum_c[i_start], dtype=np.float64)


def _dirichlet_multinomial_logpmf(
    k_vec: NDArray[np.float64],
    alpha_vec: NDArray[np.float64],
) -> float:
    """Evaluate Dirichlet-Multinomial log PMF via gammaln."""
    total_n = float(np.sum(k_vec))
    if total_n <= 0.0:
        return 0.0
    alpha_sum = float(np.sum(alpha_vec))
    gammaln = scipy.special.gammaln
    pos = k_vec > 0
    k_pos = k_vec[pos]
    alpha_pos = np.maximum(alpha_vec[pos], 1e-12)
    return float(
        gammaln(alpha_sum)
        - gammaln(total_n + alpha_sum)
        + float(np.sum(gammaln(k_pos + alpha_pos) - gammaln(alpha_pos)))
    )


def _gaussian_depth_loglik(
    r_obs: float,
    r_exp: float,
    sigma_r: float,
    sigma_prop: float,
) -> float:
    """Evaluate Gaussian log-likelihood for observed vs expected depth ratio."""
    sig2 = max(sigma_r**2 + sigma_prop**2, 1e-8)
    return -0.5 * math.log(2.0 * math.pi * sig2) - 0.5 * ((r_obs - r_exp) ** 2) / sig2


def _to_24_band_density(
    density: Sequence[float] | NDArray[np.floating],
    *,
    sizing_shift_bp: float = 0.0,
) -> NDArray[np.float64]:
    """Convert a 24-band or 571-bin fragment length density into canonical 24 bands."""
    p_arr = np.asarray(density, dtype=np.float64).ravel()
    if p_arr.size == NUM_FRAG_BANDS:
        res = np.clip(p_arr, 1e-8, None)
        return res / float(np.sum(res))
    if p_arr.size != FRAG_NUM_BINS:
        raise ValueError(
            f"fragment density must contain {NUM_FRAG_BANDS} or {FRAG_NUM_BINS} "
            f"elements, got {p_arr.size}"
        )

    if abs(sizing_shift_bp) >= 1e-6:
        p_arr = align_histogram(p_arr, -float(sizing_shift_bp))
    offsets = np.asarray(FRAG_BAND_EDGES, dtype=np.int64) - FRAG_MIN_LEN
    p_24 = np.add.reduceat(p_arr[: int(offsets[-1])], offsets[:-1])
    p_24 = np.clip(p_24, 1e-8, None)
    return p_24 / float(np.sum(p_24))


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
    k_band_counts: NDArray[np.float64],
    p_fetal_24: NDArray[np.float64],
    p_maternal_24: NDArray[np.float64],
    alpha_dm: float,
    c_f0: float = 2.0,
    se_slope: float | None = None,
) -> tuple[float, float, float]:
    """Integrate coupled depth + DM mosaic likelihood over [m_low, m_high] via 16-node Gauss-Legendre quadrature."""
    nodes_x, weights_w = _QUAD_NODES_16
    eff_se_slope = abs(delta_cn) * f_se if se_slope is None else se_slope
    jacobian = max(abs(delta_cn) * depth_scale, 1e-6)
    denom = delta_cn * depth_scale
    m_star = (
        float(np.clip((r_obs - 1.0) / denom, m_low, m_high))
        if abs(denom) > 1e-9
        else 0.5 * (m_low + m_high)
    )
    r_star = 1.0 + denom * m_star
    sig_eff = math.hypot(sigma_r, m_star * eff_se_slope)
    z_boundary = abs(r_obs - r_star) / max(sig_eff, 1e-6)
    if z_boundary > 1.0:
        width = max(12.0 * (sig_eff / jacobian) / z_boundary, 1e-6)
    else:
        sig_hi = math.hypot(
            sigma_r,
            min(m_high, m_star + 6.0 * (sig_eff / jacobian)) * eff_se_slope,
        )
        width = 6.0 * (sig_hi / jacobian)

    delta = 2.0 * delta_cn

    def _eval_joint_ll(m_vals: NDArray[np.float64]) -> NDArray[np.float64]:
        out = np.empty(m_vals.size, dtype=np.float64)
        for idx, m in enumerate(m_vals):
            m_f = float(m)
            r_exp_m = 1.0 + delta_cn * m_f * depth_scale
            if is_fetal:
                c_f_m = max(c_f0 + delta * m_f, 0.0)
                phi_m = float(
                    np.clip(
                        (c_f_m * f_bio)
                        / max(2.0 * (1.0 - f_bio) + c_f_m * f_bio, 1e-6),
                        1e-6,
                        1.0 - 1e-6,
                    )
                )
            else:
                c_m_m = max(2.0 + delta * m_f, 0.0)
                phi_m = float(
                    np.clip(
                        (c_f0 * f_bio)
                        / max(c_m_m * (1.0 - f_bio) + c_f0 * f_bio, 1e-6),
                        1e-6,
                        1.0 - 1e-6,
                    )
                )
            p_m_st = phi_m * p_fetal_24 + (1.0 - phi_m) * p_maternal_24
            out[idx] = _gaussian_depth_loglik(
                r_obs, r_exp_m, sigma_r, m_f * eff_se_slope
            ) + _dirichlet_multinomial_logpmf(k_band_counts, alpha_dm * p_m_st)
        return out

    a = max(m_low, m_star - width)
    b = min(m_high, m_star + width)
    if float(np.sum(k_band_counts)) > 0.0:
        cand_m = np.unique(np.concatenate([np.linspace(m_low, m_high, 17), [m_star]]))
        ll_cand = _eval_joint_ll(cand_m)
        active = cand_m[ll_cand >= float(np.max(ll_cand)) - 25.0]
        if (
            not (active.size == 1 and abs(float(active[0]) - m_star) < 1e-9)
            and active.size >= 1
        ):
            step_h = (m_high - m_low) / 16.0
            a = max(m_low, float(np.min(active)) - step_h)
            b = min(m_high, float(np.max(active)) + step_h)
    if b <= a:
        a, b = m_low, m_high
    half_span = 0.5 * (b - a)
    m_nodes = half_span * nodes_x + 0.5 * (b + a)
    m_weights = half_span * weights_w
    ll_nodes = _eval_joint_ll(m_nodes)

    max_ll = float(np.max(ll_nodes))
    unnorm = np.exp(ll_nodes - max_ll)
    integral = float(np.sum(m_weights * unnorm))
    log_ev = (
        max_ll + math.log(max(integral, 1e-300)) - math.log(max(m_high - m_low, 1e-9))
    )
    m_hat = float(np.sum(m_weights * m_nodes * unnorm) / max(integral, 1e-300))
    var_m = float(
        np.sum(m_weights * np.square(m_nodes - m_hat) * unnorm) / max(integral, 1e-300)
    )
    return log_ev, m_hat, var_m


def classify_segment_origin_5state(
    r_obs: float,
    k_band_counts: NDArray[np.float64],
    p_fetal_24: Sequence[float] | NDArray[np.floating],
    p_maternal_24: Sequence[float] | NDArray[np.floating],
    p_plasma_0: Sequence[float] | NDArray[np.floating],
    active_ff: float,
    active_ff_se: float,
    is_gain: bool,
    *,
    depth_ff: float | None = None,
    twin_min_ff: float | None = None,
    fetal_baseline_cn: int = 2,
    alpha_dm: float = 10000.0,
    sigma_r: float = 0.005,
) -> tuple[str, dict[str, float], float | None, tuple[float, float] | None]:
    """Classify segment biological origin across 5 coupled Depth + DM hypotheses."""
    if isinstance(fetal_baseline_cn, bool) or fetal_baseline_cn not in (1, 2):
        raise ValueError(f"fetal_baseline_cn must be 1 or 2, got {fetal_baseline_cn!r}")
    k_arr = np.asarray(k_band_counts, dtype=np.float64).ravel()
    if k_arr.size != NUM_FRAG_BANDS:
        raise ValueError(
            f"k_band_counts must contain {NUM_FRAG_BANDS} elements, got {k_arr.size}"
        )
    pf_24 = _to_24_band_density(p_fetal_24)
    pm_24 = _to_24_band_density(p_maternal_24)
    p0_24 = _to_24_band_density(p_plasma_0)

    c_f0 = float(fetal_baseline_cn)
    delta = 1.0 if is_gain else -1.0
    delta_cn = 0.5 * delta
    f_bio = float(np.clip(active_ff, 0.001, 0.60))
    f_dep = float(np.clip(depth_ff if depth_ff is not None else active_ff, 0.001, 0.60))
    f_dep_deriv = (f_dep * (1.0 - f_dep)) / max(f_bio * (1.0 - f_bio), 1e-6)
    f_se = max(float(active_ff_se) * f_dep_deriv, 0.001)
    b0_dep = 2.0 * (1.0 - f_dep) + c_f0 * f_dep
    deriv_fetal = 2.0 / (b0_dep**2)
    deriv_mat = c_f0 / (b0_dep**2)

    cand_ffs: tuple[float, ...] = (f_bio,)
    if twin_min_ff is not None and twin_min_ff > 0.0:
        f_1 = float(np.clip(twin_min_ff, 1e-4, f_bio))
        f_2 = float(np.clip(f_bio - f_1, 1e-4, f_bio))
        cand_ffs = (f_bio, f_1, f_2)

    cand_lls: list[float] = []
    for f_aff in cand_ffs:
        f_aff_dep = f_dep * (f_aff / f_bio)
        r_exp_aff = 1.0 + (delta * f_aff_dep) / b0_dep
        c_f_num = max(c_f0 * f_bio + delta * f_aff, 0.0)
        phi_aff = float(
            np.clip(
                c_f_num / max(2.0 * (1.0 - f_bio) + c_f_num, 1e-6),
                1e-6,
                1.0 - 1e-6,
            )
        )
        p_aff = phi_aff * pf_24 + (1.0 - phi_aff) * pm_24
        se_aff = (
            deriv_fetal * f_se
            if f_aff == f_bio
            else deriv_fetal * math.hypot(f_se * (f_aff / f_bio), 0.04 * f_dep)
        )
        cand_lls.append(
            _gaussian_depth_loglik(r_obs, r_exp_aff, sigma_r, se_aff)
            + _dirichlet_multinomial_logpmf(k_arr, alpha_dm * p_aff)
        )
    twin_occ = math.log(len(cand_ffs))
    ll_fc = float(scipy.special.logsumexp(cand_lls)) - twin_occ

    ll_cpm, m_hat_cpm, var_cpm = _integrate_mosaic_state(
        0.05,
        0.95,
        delta_cn,
        (2.0 / b0_dep) * f_dep,
        f_bio,
        f_se,
        is_fetal=True,
        r_obs=r_obs,
        sigma_r=sigma_r,
        k_band_counts=k_arr,
        p_fetal_24=pf_24,
        p_maternal_24=pm_24,
        alpha_dm=alpha_dm,
        c_f0=c_f0,
        se_slope=deriv_fetal * f_se,
    )
    ll_cpm -= twin_occ

    r_exp_mu = 1.0 + (delta * (1.0 - f_dep)) / b0_dep
    phi_mu = float(
        np.clip(
            (c_f0 * f_bio) / max((2.0 + delta) * (1.0 - f_bio) + c_f0 * f_bio, 1e-6),
            1e-6,
            1.0 - 1e-6,
        )
    )
    p_mu = phi_mu * pf_24 + (1.0 - phi_mu) * pm_24
    ll_mu = _gaussian_depth_loglik(
        r_obs, r_exp_mu, sigma_r, deriv_mat * f_se
    ) + _dirichlet_multinomial_logpmf(k_arr, alpha_dm * p_mu)

    r_exp_mfi = 1.0 + delta / b0_dep
    se_mfi = (abs(2.0 - c_f0) / (b0_dep**2)) * f_se
    if fetal_baseline_cn == 2:
        p_mfi = p0_24
    else:
        c_f_mfi = max(c_f0 + delta, 0.0)
        phi_mfi = float(
            np.clip(
                (c_f_mfi * f_bio)
                / max((2.0 + delta) * (1.0 - f_bio) + c_f_mfi * f_bio, 1e-6),
                1e-6,
                1.0 - 1e-6,
            )
        )
        p_mfi = phi_mfi * pf_24 + (1.0 - phi_mfi) * pm_24
    ll_mfi = _gaussian_depth_loglik(
        r_obs, r_exp_mfi, sigma_r, se_mfi
    ) + _dirichlet_multinomial_logpmf(k_arr, alpha_dm * p_mfi)

    ll_mm, m_hat_mat, var_mat = _integrate_mosaic_state(
        0.01,
        0.95,
        delta_cn,
        (2.0 / b0_dep) * (1.0 - f_dep),
        f_bio,
        f_se,
        is_fetal=False,
        r_obs=r_obs,
        sigma_r=sigma_r,
        k_band_counts=k_arr,
        p_fetal_24=pf_24,
        p_maternal_24=pm_24,
        alpha_dm=alpha_dm,
        c_f0=c_f0,
        se_slope=deriv_mat * f_se,
    )

    log_joints: dict[str, float] = {
        "FETAL_CONSTITUTIONAL": ll_fc + _STATE_LOG_PRIOR,
        "PLACENTAL_MOSAIC": ll_cpm + _STATE_LOG_PRIOR,
        "MATERNAL_UNINHERITED": ll_mu + _STATE_LOG_PRIOR,
        "MATERNAL_AND_FETAL_INHERITED": ll_mfi + _STATE_LOG_PRIOR,
        "MATERNAL_MOSAIC": ll_mm + _STATE_LOG_PRIOR,
    }
    max_lj = max(log_joints.values())
    unnorm_post = {k: math.exp(v - max_lj) for k, v in log_joints.items()}
    sum_post = sum(unnorm_post.values())
    posteriors = {k: unnorm_post[k] / sum_post for k in unnorm_post}

    best_state = max(posteriors.keys(), key=lambda k: posteriors[k])
    call = "INDETERMINATE" if posteriors[best_state] < 0.80 else best_state

    mosaic_frac: float | None = None
    mosaic_ci: tuple[float, float] | None = None
    if call == "PLACENTAL_MOSAIC":
        mosaic_frac = round(float(np.clip(m_hat_cpm, 0.05, 0.95)), 4)
        se_cpm = math.sqrt(max(var_cpm, 1e-6))
        mosaic_ci = (
            round(float(max(0.0, m_hat_cpm - 1.96 * se_cpm)), 4),
            round(float(min(1.0, m_hat_cpm + 1.96 * se_cpm)), 4),
        )
    elif call == "MATERNAL_MOSAIC":
        mosaic_frac = round(float(np.clip(m_hat_mat, 0.01, 0.95)), 4)
        se_mat = math.sqrt(max(var_mat, 1e-6))
        mosaic_ci = (
            round(float(max(0.0, m_hat_mat - 1.96 * se_mat)), 4),
            round(float(min(1.0, m_hat_mat + 1.96 * se_mat)), 4),
        )

    return call, posteriors, mosaic_frac, mosaic_ci


@dataclass(frozen=True, slots=True)
class _OriginAnnotationContext:
    """Precomputed sample-level stoichiometry and fragmentomic state for segment annotation."""

    f_act: float
    f_eff: float
    f_min_eff: float
    f_whole_x_eff: float
    active_ff_se: float
    sca_call: SCACall
    is_aneuploid: bool
    is_hemi_x_context: bool
    xy_base_offset: float
    total_x_bins: int
    total_y_bins: int
    called_y_by_dir: Mapping[str, int]
    x_base_by_dir: Mapping[str, float]
    z_threshold: float
    twin_min_ff: float | None
    prefix_sums: BandPrefixSums | None
    p_f24: NDArray[np.float64]
    p_m24: NDArray[np.float64]
    p0_plasma: NDArray[np.float64]
    log_ratio_fm: NDArray[np.float64]
    mu_f: float
    mu_m: float


def _compute_prenatal_lod(
    sample_depth_per_mb: float,
    sys_var_per_mb: float,
    z_threshold: float,
    lod_scale: float,
) -> PrenatalLoDMetrics:
    """Evaluate analytical 35 Mb and 3 Mb prenatal fetal-fraction Limits of Detection."""
    z_target = max(float(z_threshold), 0.1) + 2.3263479
    d_mb = max(float(sample_depth_per_mb), 1.0)
    v_sys = max(float(sys_var_per_mb), 0.0)
    sig_35mb = math.sqrt(1.0 / (d_mb * 35.0) + v_sys / 35.0)
    sig_3mb = math.sqrt(1.0 / (d_mb * 3.0) + v_sys / 3.0)
    base_35mb = float(np.clip(2.0 * z_target * sig_35mb, 0.005, 0.49))
    base_3mb = float(np.clip(2.0 * z_target * sig_3mb, base_35mb + 0.001, 0.499))
    lod_ff_35mb = min(base_35mb * lod_scale, 1.0)
    lod_ff_3mb = min(max(base_3mb * lod_scale, lod_ff_35mb), 1.0)
    return PrenatalLoDMetrics(lod_ff_35mb=lod_ff_35mb, lod_ff_3mb=lod_ff_3mb)


def _build_fragment_densities(
    p_fetal_density: Sequence[float] | NDArray[np.floating] | None,
    p_maternal_density: Sequence[float] | NDArray[np.floating] | None,
    active_ff: float,
    sizing_shift_bp: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Build 24-band fetal, maternal, and baseline plasma densities (uniform when absent)."""
    if p_fetal_density is None or p_maternal_density is None:
        uniform_24 = np.full(NUM_FRAG_BANDS, 1.0 / NUM_FRAG_BANDS, dtype=np.float64)
        return uniform_24, uniform_24, uniform_24
    f_act = float(np.clip(active_ff, 0.0, 0.60))
    p_f24 = _to_24_band_density(p_fetal_density, sizing_shift_bp=sizing_shift_bp)
    p_m24 = _to_24_band_density(p_maternal_density, sizing_shift_bp=sizing_shift_bp)
    p0_plasma = f_act * p_f24 + (1.0 - f_act) * p_m24
    return p_f24, p_m24, p0_plasma


def _eff_to_bio_ff(raw_eff: float, mu_f: float, mu_m: float) -> float:
    """Map Fisher-weighted effective fetal fraction back to biological fetal fraction."""
    if raw_eff <= 0.0:
        return 0.0
    if raw_eff > 1.0:
        return float("inf")
    if abs(mu_f - mu_m) > 1e-9:
        return float((raw_eff * mu_m) / ((1.0 - raw_eff) * mu_f + raw_eff * mu_m))
    return float(raw_eff)


def _annotate_single_segment(
    seg: SegmentResult,
    ctx: _OriginAnnotationContext,
) -> SegmentResult:
    """Annotate a single segment with prenatal stoichiometry, discordance, and 5-state origin."""
    norm_contig = normalize_chr(seg.contig)
    is_y = norm_contig == "Y"
    is_gonosome = norm_contig in {"X", "Y"}
    has_call = seg.call is not None

    expected_ratio: float | None = None
    implied_ff: float | None = None
    discordant = False
    reason: str | None = None
    concordant_xy_whole_x = False
    fetal_baseline_cn = 2
    ratio_rel = seg.ratio
    exp_rel = 0.0
    r_obs_rel = 1.0

    if is_y:
        whole_y_call = (
            seg.call is not None
            and ctx.total_y_bins > 0
            and ctx.called_y_by_dir.get(seg.call, 0) >= 0.75 * ctx.total_y_bins
        )
        if (
            ctx.sca_call in ("XYY", "DISCORDANT_MIXED")
            or (ctx.sca_call in ("XX", "XO", "XXX") and has_call)
            or whole_y_call
        ):
            discordant = True
            reason = "SCA_DISCORDANT"
    else:
        whole_x_call = False
        if (
            norm_contig == "X"
            and seg.call is not None
            and seg.call in ctx.x_base_by_dir
        ):
            r_dir_base = 2.0 ** min(20.0, max(-20.0, ctx.x_base_by_dir[seg.call]))
            r_seg_clamped = 2.0 ** min(20.0, max(-20.0, seg.ratio))
            is_focal_x_dev = seg.bin_count < 0.25 * ctx.total_x_bins and abs(
                r_seg_clamped - r_dir_base
            ) > max(1e-4, 0.25 * abs(1.0 - r_dir_base))
            whole_x_call = not is_focal_x_dev
        fetal_baseline_cn = (
            1
            if (norm_contig == "X" and ctx.is_hemi_x_context and not whole_x_call)
            else 2
        )
        base_offset = ctx.xy_base_offset if fetal_baseline_cn == 1 else 0.0
        ratio_rel = seg.ratio - base_offset
        x_loss_eff = (
            ctx.f_whole_x_eff
            if (whole_x_call and ctx.sca_call == "XY")
            else ctx.f_min_eff
        )
        if ctx.f_min_eff <= 0.0 and x_loss_eff <= 0.0:
            exp_rel = 0.0
        elif fetal_baseline_cn == 1:
            b0_min = max(1e-6, 2.0 - ctx.f_min_eff)
            exp_rel = (
                math.log2(2.0 / b0_min)
                if ratio_rel >= 0.0
                else math.log2(max(1e-6, 2.0 * (1.0 - ctx.f_min_eff) / b0_min))
            )
        elif ratio_rel >= 0.0:
            exp_rel = math.log2(1.0 + 0.5 * ctx.f_min_eff)
        else:
            exp_rel = math.log2(max(1e-6, 1.0 - 0.5 * x_loss_eff))
        exp_val = base_offset + exp_rel
        expected_ratio = float(exp_val)

        clamped_rel = (
            min(20.0, max(-20.0, ratio_rel)) if not math.isnan(ratio_rel) else 0.0
        )
        r_obs_rel = 2.0**clamped_rel
        delta_r = abs(r_obs_rel - 1.0)
        raw_imp_eff = (
            (2.0 * delta_r) / (1.0 + delta_r)
            if fetal_baseline_cn == 1
            else 2.0 * delta_r
        )
        raw_imp_bio = _eff_to_bio_ff(raw_imp_eff, ctx.mu_f, ctx.mu_m)
        implied_ff = min(1.0, max(0.0, raw_imp_bio))

        if is_gonosome and ctx.is_aneuploid:
            discordant = True
            reason = "SCA_DISCORDANT"
        elif whole_x_call:
            if (
                ctx.sca_call == "XY"
                and seg.call == "loss"
                and abs(seg.ratio) >= 0.5 * abs(exp_val)
                and raw_imp_bio <= max(2.5 * ctx.f_act, ctx.f_act + 0.15)
            ):
                concordant_xy_whole_x = True
            else:
                discordant = True
                reason = "SCA_DISCORDANT"
        elif has_call and abs(ratio_rel) < 0.5 * abs(exp_rel):
            discordant = True
            reason = "SUB_FETAL_RATIO"
        elif has_call and raw_imp_bio > max(2.5 * ctx.f_act, ctx.f_act + 0.15):
            discordant = True
            reason = "SUPER_FETAL_RATIO"

    frag_short_ratio: float | None = None
    frag_llr_size: float | None = None
    origin_call: str | None = None
    mosaic_frac: float | None = None
    mosaic_ci: tuple[float, float] | None = None

    if ctx.prefix_sums is not None:
        k_s = ctx.prefix_sums.query(seg.contig, seg.start, seg.end)
        total_seg_k = float(np.sum(k_s))
        if total_seg_k > 0:
            frag_short_ratio = float(np.sum(k_s[:_SHORT_FRAG_BAND_STOP]) / total_seg_k)
            frag_llr_size = float(np.sum(k_s * ctx.log_ratio_fm))
            if (
                has_call
                and not is_y
                and not concordant_xy_whole_x
                and reason != "SCA_DISCORDANT"
            ):
                is_gain = (
                    ratio_rel >= 0.0 if ratio_rel != seg.ratio else seg.call == "gain"
                )
                sigma_log2r = (
                    abs(seg.ratio / seg.zscore)
                    if abs(seg.zscore) > 1e-6
                    else 1.0 / math.sqrt(max(seg.weight, 1e-6))
                )
                sigma_r = max(math.log(2.0) * r_obs_rel * sigma_log2r, 0.002)
                origin_call, _, mosaic_frac, mosaic_ci = classify_segment_origin_5state(
                    r_obs=r_obs_rel,
                    k_band_counts=k_s,
                    p_fetal_24=ctx.p_f24,
                    p_maternal_24=ctx.p_m24,
                    p_plasma_0=ctx.p0_plasma,
                    active_ff=ctx.f_act,
                    active_ff_se=ctx.active_ff_se,
                    is_gain=is_gain,
                    depth_ff=ctx.f_eff,
                    twin_min_ff=ctx.twin_min_ff,
                    fetal_baseline_cn=fetal_baseline_cn,
                    sigma_r=sigma_r,
                )

    return replace(
        seg,
        expected_ratio=expected_ratio,
        implied_ff=implied_ff,
        discordant=discordant,
        discordance_reason=reason,
        frag_short_ratio=frag_short_ratio,
        frag_llr_size=frag_llr_size,
        origin_call=origin_call,
        mosaic_fraction=mosaic_frac,
        mosaic_ci=mosaic_ci,
    )


def annotate_prenatal_origin_and_lod(
    segments: Sequence[SegmentResult],
    *,
    prefix_sums: BandPrefixSums | None = None,
    sample_bands: NDArray[np.uint32] | None = None,
    bin_usable: NDArray[np.bool_] | None = None,
    p_fetal_density: Sequence[float] | NDArray[np.floating] | None = None,
    p_maternal_density: Sequence[float] | NDArray[np.floating] | None = None,
    mu_fetal_w: float = 1.0,
    mu_maternal_w: float = 1.0,
    active_ff: float = 0.0,
    active_ff_se: float = 0.01,
    sca_call: SCACall = "XX",
    sample_depth_per_mb: float = 10000.0,
    sys_var_per_mb: float = 0.0001,
    z_threshold: float = 3.0,
    twin_min_ff: float | None = None,
    twin_fetal_sexes: tuple[str, str] | None = None,
    sizing_shift_bp: float = 0.0,
) -> tuple[tuple[SegmentResult, ...], PrenatalLoDMetrics]:
    """Annotate segments with expected ratio, implied FF, discordance, 5-state origin, and LoD."""
    f_act = float(np.clip(active_ff, 0.0, 0.60))
    lod_scale = (
        max(f_act / max(float(twin_min_ff), 1e-4), 1.0)
        if (twin_min_ff is not None and f_act > 0.0)
        else 1.0
    )
    lod_metrics = _compute_prenatal_lod(
        sample_depth_per_mb, sys_var_per_mb, z_threshold, lod_scale
    )
    p_f24, p_m24, p0_plasma = _build_fragment_densities(
        p_fetal_density, p_maternal_density, f_act, sizing_shift_bp
    )

    mu_f = max(float(mu_fetal_w), 1e-4)
    mu_m = max(float(mu_maternal_w), 1e-4)
    f_eff = float(
        np.clip((f_act * mu_f) / ((1.0 - f_act) * mu_m + f_act * mu_f), 0.0, 0.60)
    )
    f_min_eff = (
        float(np.clip(f_eff * (float(twin_min_ff) / max(f_act, 1e-6)), 0.0, f_eff))
        if (twin_min_ff is not None and f_act > 0.0)
        else f_eff
    )
    log_ratio_fm = np.log(np.maximum(p_f24, 1e-12)) - np.log(np.maximum(p_m24, 1e-12))

    total_x_bins = 0
    total_y_bins = 0
    called_x_by_dir: dict[str, int] = {"gain": 0, "loss": 0}
    called_y_by_dir: dict[str, int] = {"gain": 0, "loss": 0}
    x_segs_by_dir: dict[str, list[tuple[float, int]]] = {"gain": [], "loss": []}
    for s in segments:
        nc = normalize_chr(s.contig)
        bc = max(0, s.bin_count)
        if nc == "X":
            total_x_bins += bc
            if s.call in called_x_by_dir:
                called_x_by_dir[s.call] += bc
                if bc > 0:
                    x_segs_by_dir[s.call].append((float(s.ratio), bc))
        elif nc == "Y":
            total_y_bins += bc
            if s.call in called_y_by_dir:
                called_y_by_dir[s.call] += bc

    x_base_by_dir: dict[str, float] = {}
    for d_key, pairs in x_segs_by_dir.items():
        if total_x_bins > 0 and called_x_by_dir[d_key] >= 0.75 * total_x_bins and pairs:
            half_w = 0.5 * called_x_by_dir[d_key]
            acc_w = 0
            for r_val, bc in sorted(pairs):
                acc_w += bc
                if acc_w >= half_w:
                    x_base_by_dir[d_key] = r_val
                    break

    is_mm_twin = twin_fetal_sexes == ("M", "M")
    is_hemi_x_context = sca_call == "XY" and (twin_min_ff is None or is_mm_twin)
    f_whole_x_eff = f_eff if is_mm_twin else f_min_eff

    xy_base_offset = 0.0
    if is_hemi_x_context and "loss" in x_base_by_dir:
        xy_loss_base = x_base_by_dir["loss"]
        exp_xy_hemi = (
            math.log2(max(1e-6, 1.0 - 0.5 * f_whole_x_eff))
            if f_whole_x_eff > 0.0
            else 0.0
        )
        xy_clamped = min(20.0, max(-20.0, xy_loss_base))
        imp_xy = _eff_to_bio_ff(2.0 * abs(2.0**xy_clamped - 1.0), mu_f, mu_m)
        if abs(xy_loss_base) >= 0.5 * abs(exp_xy_hemi) and imp_xy <= max(
            2.5 * f_act, f_act + 0.15
        ):
            xy_base_offset = xy_loss_base

    ctx = _OriginAnnotationContext(
        f_act=f_act,
        f_eff=f_eff,
        f_min_eff=f_min_eff,
        f_whole_x_eff=f_whole_x_eff,
        active_ff_se=active_ff_se,
        sca_call=sca_call,
        is_aneuploid=sca_call not in ("XX", "XY"),
        is_hemi_x_context=is_hemi_x_context,
        xy_base_offset=xy_base_offset,
        total_x_bins=total_x_bins,
        total_y_bins=total_y_bins,
        called_y_by_dir=called_y_by_dir,
        x_base_by_dir=x_base_by_dir,
        z_threshold=z_threshold,
        twin_min_ff=twin_min_ff,
        prefix_sums=prefix_sums,
        p_f24=p_f24,
        p_m24=p_m24,
        p0_plasma=p0_plasma,
        log_ratio_fm=log_ratio_fm,
        mu_f=mu_f,
        mu_m=mu_m,
    )
    annotated = tuple(_annotate_single_segment(seg, ctx) for seg in segments)
    return annotated, lod_metrics


def annotate_sample_prenatal_segments(
    segments: Sequence[SegmentResult],
    sample: SampleBuffers,
    *,
    bin_usable: NDArray[np.bool_] | None = None,
    prenatal_meta: PrenatalModelMetadata | None = None,
    prenatal_result: FetalFractionResult,
    z_threshold: float = 3.0,
) -> tuple[tuple[SegmentResult, ...], PrenatalLoDMetrics | None]:
    """Annotate sample segments using prenatal model metadata and sample band prefix sums."""
    bufs = SampleBuffers.coerce(sample)
    prefix_sums = BandPrefixSums.from_sample_table(bufs, bin_usable=bin_usable)
    total_bp = sum(bufs.meta.contig_lengths.values())
    depth_per_mb = float(np.sum(bufs.count)) / max(total_bp / 1e6, 1e-6)
    mu_f, mu_m = resolve_fisher_moment_weights(bufs, prenatal_meta)
    f_twin_min: float | None = None
    if prenatal_result.gestation == "twin":
        if (
            prenatal_result.fetal_sexes == ("F", "M")
            and prenatal_result.male_ff is not None
            and prenatal_result.female_ff is not None
        ):
            raw_min = float(min(prenatal_result.male_ff, prenatal_result.female_ff))
            f_twin_min = (
                max(raw_min, 1e-4)
                if raw_min > 0.0
                else min(0.01, 0.5 * float(prenatal_result.active_ff))
            )
        else:
            f_twin_min = 0.5 * float(prenatal_result.active_ff)
    return annotate_prenatal_origin_and_lod(
        segments,
        prefix_sums=prefix_sums,
        sample_bands=bufs.frag_bands,
        bin_usable=bin_usable,
        p_fetal_density=(
            prenatal_meta.p_fetal_density if prenatal_meta is not None else None
        ),
        p_maternal_density=(
            prenatal_meta.p_maternal_density if prenatal_meta is not None else None
        ),
        mu_fetal_w=mu_f,
        mu_maternal_w=mu_m,
        active_ff=prenatal_result.active_ff,
        active_ff_se=(
            prenatal_result.active_ff_se
            if prenatal_result.active_ff_se is not None
            else 0.01
        ),
        sca_call=prenatal_result.sca.call,
        sample_depth_per_mb=depth_per_mb,
        z_threshold=z_threshold,
        twin_min_ff=f_twin_min,
        twin_fetal_sexes=prenatal_result.fetal_sexes,
        sizing_shift_bp=(
            bufs.meta.fragmentomics.sizing_shift_bp
            if bufs.meta.fragmentomics is not None
            else 0.0
        ),
    )
