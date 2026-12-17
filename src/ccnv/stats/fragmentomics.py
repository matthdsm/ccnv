"""Stateless mathematical and machine learning kernels for cfDNA fragmentomics."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np
import scipy.special
from numpy.typing import ArrayLike, NDArray
from scipy import ndimage, optimize, signal

from ccnv._core import FRAG_BAND_EDGES
from ccnv.models.exceptions import InvalidInputError
from ccnv.stats.regression import LogitEnsembleFit, fit_logit_linear_ensemble

__all__ = [
    "CANONICAL_CHROMATOSOME_BP",
    "FRAG_MAX_LEN",
    "FRAG_MIN_LEN",
    "FRAG_NUM_BINS",
    "FragmentomicLandmarks",
    "align_histogram",
    "build_fragmentomic_feature_vector",
    "compute_band_fisher_weights",
    "compute_band_weighted_sums",
    "compute_fragment_length_llr",
    "compute_helical_periodicity",
    "compute_motif_diversity_score",
    "deconvolve_fetal_maternal_densities",
    "estimate_dm_concentration_mom",
    "estimate_sample_landmarks",
    "evaluate_band_weighted_counts",
    "fit_autosomal_motif_densities_8",
    "fit_ff_fragmentomics_ensemble",
    "predict_ff_fragmentomics",
    "predict_ff_kl_deconvolution",
]

FRAG_MIN_LEN: Final[int] = 30
FRAG_MAX_LEN: Final[int] = 600
FRAG_NUM_BINS: Final[int] = 571
CANONICAL_CHROMATOSOME_BP: Final[float] = 166.0
_KL_SLICE_START: Final[int] = 85 - FRAG_MIN_LEN
_KL_SLICE_END: Final[int] = 220 - FRAG_MIN_LEN + 1
_EM_E_STEP_BATCH: Final[int] = 512
_NUM_MOTIF_GROUPS: Final[int] = 8

_TOP_MOTIF_INDICES: Final[tuple[int, int, int]] = (84, 82, 94)
_SUBNUC_PEAK_OFFSETS: Final[tuple[int, int, int, int]] = (
    112 - FRAG_MIN_LEN,
    122 - FRAG_MIN_LEN,
    133 - FRAG_MIN_LEN,
    143 - FRAG_MIN_LEN,
)


@dataclass(frozen=True, slots=True)
class FragmentomicLandmarks:
    """Pure scalar sample-level cfDNA fragmentomic landmarks and QC metrics."""

    paired_end: bool
    total_paired_fragments: int
    chromatosome_mode_bp: float
    core_shoulder_bp: float
    sizing_shift_bp: float
    self_referenced_peak_ratio: float
    dinucleosome_fraction: float
    high_mw_fraction: float
    helical_10bp_amplitude: float
    helical_10bp_phase: float
    motif_diversity_score: float
    fetal_motif_ratio: float


def compute_motif_diversity_score(motif_counts: ArrayLike) -> float:
    """Compute the normalized Shannon entropy (MDS) over 256 5' end motifs in [0, 1]."""
    counts = np.asarray(motif_counts, dtype=np.float64)
    total = float(np.sum(counts))
    if total <= 0.0:
        return 0.0

    p = counts / total
    nonzero = p > 0.0
    if not np.any(nonzero):
        return 0.0

    entropy = -float(np.sum(p[nonzero] * np.log(p[nonzero])))
    return float(np.clip(entropy / math.log(256.0), 0.0, 1.0))


def _compute_fetal_motif_ratio(motif_counts: NDArray[np.float64]) -> float:
    """Compute pooled frequency of top fetal-associated 5' 4-mer motifs (CCCA, CCAG, CCTG)."""
    if motif_counts.size <= max(_TOP_MOTIF_INDICES):
        return 0.0
    total = float(np.sum(motif_counts))
    if total <= 0.0:
        return 0.0
    return float(np.sum(motif_counts[list(_TOP_MOTIF_INDICES)]) / total)


def compute_helical_periodicity(hist: ArrayLike) -> tuple[float, float]:
    """Evaluate 10.4 bp helical cleavage periodicity via DFT in the sub-nucleosomal band."""
    h = np.asarray(hist, dtype=np.float64)
    idx_start = 80 - FRAG_MIN_LEN
    idx_end = 155 - FRAG_MIN_LEN
    if h.size < idx_end + 1:
        return 0.0, 0.0

    total = float(np.sum(h))
    if total <= 0.0:
        return 0.0, 0.0

    p = h / total
    sub_p = p[idx_start : idx_end + 1]

    detrended = signal.detrend(sub_p)
    lengths = np.arange(80, 156, dtype=np.float64)
    f_helix = 1.0 / 10.4

    fourier_comp = np.sum(detrended * np.exp(-2.0j * np.pi * f_helix * lengths))
    amp = float(np.abs(fourier_comp) * (2.0 / len(sub_p)))
    phase = float(np.angle(fourier_comp))
    return amp, phase


def align_histogram(hist: ArrayLike, shift_bp: float) -> NDArray[np.float64]:
    """Sub-pixel linear shift of a 1-bp histogram onto the canonical frame."""
    h = np.asarray(hist, dtype=np.float64).ravel()
    if abs(shift_bp) < 1e-6 or float(np.sum(h)) <= 0.0:
        return h.copy()

    n = h.size
    x = np.arange(n, dtype=np.float64)
    aligned = np.interp(x + shift_bp, x, h, left=0.0, right=0.0)

    total_orig = float(np.sum(h))
    total_new = float(np.sum(aligned))
    if total_new > 0.0 and total_orig > 0.0:
        aligned *= total_orig / total_new

    return aligned


def estimate_sample_landmarks(
    hist_autosomal: ArrayLike,
    end_motif_counts: ArrayLike,
    *,
    paired_end: bool = True,
) -> FragmentomicLandmarks:
    """Extract pure scalar structural landmarks, helical periodicity, and motif ratios."""
    auto = np.asarray(hist_autosomal, dtype=np.int64).ravel()
    motifs = np.asarray(end_motif_counts, dtype=np.float64).ravel()
    mds = compute_motif_diversity_score(motifs)
    fetal_motif = _compute_fetal_motif_ratio(motifs)

    total_paired = int(np.sum(auto))
    if not paired_end or total_paired == 0 or auto.size < FRAG_NUM_BINS:
        return FragmentomicLandmarks(
            paired_end=bool(paired_end),
            total_paired_fragments=total_paired,
            chromatosome_mode_bp=CANONICAL_CHROMATOSOME_BP,
            core_shoulder_bp=143.0,
            sizing_shift_bp=0.0,
            self_referenced_peak_ratio=0.0,
            dinucleosome_fraction=0.0,
            high_mw_fraction=0.0,
            helical_10bp_amplitude=0.0,
            helical_10bp_phase=0.0,
            motif_diversity_score=mds,
            fetal_motif_ratio=fetal_motif,
        )

    smoothed = ndimage.gaussian_filter1d(auto.astype(np.float64), sigma=2.0)

    idx_155 = 155 - FRAG_MIN_LEN
    idx_180 = 180 - FRAG_MIN_LEN
    local_argmax = int(np.argmax(smoothed[idx_155 : idx_180 + 1]))
    peak_idx = idx_155 + local_argmax

    if 0 < peak_idx < smoothed.size - 1:
        y0 = float(smoothed[peak_idx - 1])
        y1 = float(smoothed[peak_idx])
        y2 = float(smoothed[peak_idx + 1])
        denom = 2.0 * (y0 - 2.0 * y1 + y2)
        if denom < -1e-9:
            delta = (y0 - y2) / denom
            sub_bin = float(peak_idx) + float(np.clip(delta, -1.0, 1.0))
        else:
            sub_bin = float(peak_idx)
    else:
        sub_bin = float(peak_idx)

    chrom_mode = float(np.clip(FRAG_MIN_LEN + sub_bin, 155.0, 180.0))
    sizing_shift = float(chrom_mode - CANONICAL_CHROMATOSOME_BP)

    idx_135 = 135 - FRAG_MIN_LEN
    idx_150 = 150 - FRAG_MIN_LEN
    core_argmax = int(np.argmax(smoothed[idx_135 : idx_150 + 1]))
    core_shoulder = float(FRAG_MIN_LEN + idx_135 + core_argmax)

    aligned_auto = align_histogram(auto, sizing_shift)
    idx_160 = 160 - FRAG_MIN_LEN
    idx_175 = 175 - FRAG_MIN_LEN
    sum_core = float(np.sum(aligned_auto[idx_135 : idx_150 + 1]))
    sum_chrom = float(np.sum(aligned_auto[idx_160 : idx_175 + 1]))
    self_ref_ratio = float(sum_core / max(sum_chrom, 1.0))

    idx_250 = 250 - FRAG_MIN_LEN
    high_mw = float(np.sum(auto[idx_250:]) / max(total_paired, 1))

    idx_280 = 280 - FRAG_MIN_LEN
    idx_380 = 380 - FRAG_MIN_LEN
    dinucl = float(np.sum(auto[idx_280 : idx_380 + 1]) / max(total_paired, 1))

    helical_amp, helical_phase = compute_helical_periodicity(aligned_auto)

    return FragmentomicLandmarks(
        paired_end=True,
        total_paired_fragments=total_paired,
        chromatosome_mode_bp=chrom_mode,
        core_shoulder_bp=core_shoulder,
        sizing_shift_bp=sizing_shift,
        self_referenced_peak_ratio=self_ref_ratio,
        dinucleosome_fraction=dinucl,
        high_mw_fraction=high_mw,
        helical_10bp_amplitude=helical_amp,
        helical_10bp_phase=helical_phase,
        motif_diversity_score=mds,
        fetal_motif_ratio=fetal_motif,
    )


def deconvolve_fetal_maternal_densities(
    hist_autosomal_matrix: ArrayLike,
    hist_chry_matrix: ArrayLike,
    ff: ArrayLike,
    is_male: ArrayLike,
    *,
    smooth_sigma: float = 1.2,
    em_steps: int = 8,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Cohort EM deconvolution of pure fetal and maternal cfDNA fragment length densities."""
    lengths = np.arange(FRAG_MIN_LEN, FRAG_MAX_LEN + 1, dtype=np.float64)
    auto = np.asarray(hist_autosomal_matrix, dtype=np.float64)
    chry = np.asarray(hist_chry_matrix, dtype=np.float64)
    ff_arr = np.asarray(ff, dtype=np.float64).ravel()
    male_arr = np.asarray(is_male, dtype=np.bool_).ravel()
    female_arr = ~male_arr

    param_f = np.exp(-0.5 * ((lengths - 143.0) / 10.0) ** 2)
    param_f /= np.sum(param_f)
    param_m = np.exp(-0.5 * ((lengths - 166.0) / 12.0) ** 2)
    param_m /= np.sum(param_m)

    if auto.ndim != 2 or chry.ndim != 2 or auto.shape != chry.shape:
        raise InvalidInputError(
            "hist_autosomal_matrix and hist_chry_matrix must be 2D arrays of identical shape"
        )
    n_samples, n_bins = auto.shape
    if n_samples == 0:
        return param_f, param_m
    if n_bins != FRAG_NUM_BINS:
        raise InvalidInputError(
            f"histogram matrices must have {FRAG_NUM_BINS} columns, got {n_bins}"
        )
    if ff_arr.size != n_samples or male_arr.size != n_samples:
        raise InvalidInputError(
            f"ff and is_male lengths must match sample count {n_samples}"
        )

    n_reads = np.sum(auto, axis=1)
    eligible_males = male_arr & np.isfinite(ff_arr) & (ff_arr >= 0.08)
    if not np.any(eligible_males):
        eligible_males = male_arr & np.isfinite(ff_arr) & (ff_arr >= 0.02)

    h_y_fetal = np.zeros(FRAG_NUM_BINS, dtype=np.float64)
    has_y_anchor = False
    if np.any(eligible_males) and float(np.sum(chry[eligible_males])) > 0.0:
        h_male_y = np.sum(chry[eligible_males], axis=0)
        h_female_y = (
            np.sum(chry[female_arr], axis=0)
            if np.any(female_arr)
            else np.zeros(FRAG_NUM_BINS, dtype=np.float64)
        )
        sum_male_n = float(np.sum(n_reads[eligible_males]))
        sum_female_n = float(np.sum(n_reads[female_arr])) if np.any(female_arr) else 0.0
        bg_scale = sum_male_n / max(sum_female_n, 1.0) if sum_female_n > 0.0 else 0.0

        y_anchor_males = male_arr & (
            (np.isfinite(ff_arr) & (ff_arr >= 0.08)) | ~np.isfinite(ff_arr)
        )
        if np.any(y_anchor_males) and float(np.sum(chry[y_anchor_males])) > float(
            np.sum(chry[eligible_males])
        ):
            h_male_y = np.sum(chry[y_anchor_males], axis=0)
            sum_male_n = float(np.sum(n_reads[y_anchor_males]))
            bg_scale = (
                sum_male_n / max(sum_female_n, 1.0) if sum_female_n > 0.0 else 0.0
            )

        h_y_fetal = np.maximum(h_male_y - bg_scale * h_female_y, 0.0)
        s_male_y = ndimage.gaussian_filter1d(h_male_y, sigma=smooth_sigma)
        s_female_y = ndimage.gaussian_filter1d(h_female_y, sigma=smooth_sigma)
        h_f0 = np.maximum(s_male_y - bg_scale * s_female_y, 0.0)
        sum_f0 = float(np.sum(h_f0))
        if sum_f0 > 0.0:
            p_f = h_f0 / sum_f0
            has_y_anchor = float(np.sum(h_y_fetal)) > 100.0
        else:
            p_f = param_f.copy()
    else:
        p_f = param_f.copy()
    # Preserve smoothed chrY anchor so autosomal soft-EM refines without drowning chrY.
    p_y_anchor = p_f.copy()

    h_m0 = np.zeros(FRAG_NUM_BINS, dtype=np.float64)
    for i in np.flatnonzero(eligible_males):
        f_s = float(np.clip(ff_arr[i], 0.002, 0.55))
        n_s = float(n_reads[i])
        if n_s > 0.0:
            p_s = auto[i] / n_s
            h_m0 += n_s * np.maximum(p_s - f_s * p_f, 0.0)

    sum_m0 = float(np.sum(h_m0))
    p_m = (h_m0 / sum_m0) if sum_m0 > 0.0 else param_m.copy()

    f_curr = np.where(
        eligible_males,
        np.clip(np.where(np.isfinite(ff_arr), ff_arr, 0.05), 0.002, 0.55),
        0.05,
    )
    upd_idx = np.flatnonzero((~eligible_males) & (n_reads > 0.0))

    for _ in range(max(1, em_steps)):
        p_f_ff = 0.5 * (p_f + p_y_anchor) if has_y_anchor else p_f
        if upd_idx.size > 0:
            dp = p_f_ff - p_m
            ratio_lo = dp / np.maximum(p_m + 0.002 * dp, 1e-12)
            ratio_hi = dp / np.maximum(p_m + 0.55 * dp, 1e-12)
            for b0 in range(0, upd_idx.size, _EM_E_STEP_BATCH):
                b_idx = upd_idx[b0 : b0 + _EM_E_STEP_BATCH]
                h_batch = auto[b_idx]
                g_lo = h_batch @ ratio_lo
                g_hi = h_batch @ ratio_hi
                f_out = np.where(
                    g_lo <= 0.0,
                    0.002,
                    np.where(g_hi >= 0.0, 0.55, np.clip(f_curr[b_idx], 0.002, 0.55)),
                )
                interior = np.flatnonzero((g_lo > 0.0) & (g_hi < 0.0))
                if interior.size > 0:
                    h_int = h_batch[interior]
                    lo_v = np.full(interior.size, 0.002, dtype=np.float64)
                    hi_v = np.full(interior.size, 0.55, dtype=np.float64)
                    f_v = np.clip(f_out[interior], 0.003, 0.549)
                    for _ in range(14):
                        p_mix = np.maximum(
                            p_m[np.newaxis, :] + f_v[:, np.newaxis] * dp[np.newaxis, :],
                            1e-12,
                        )
                        rat = dp[np.newaxis, :] / p_mix
                        grad = np.sum(h_int * rat, axis=1)
                        hess = -np.sum(h_int * np.square(rat), axis=1)
                        lo_v = np.where(grad > 0.0, f_v, lo_v)
                        hi_v = np.where(grad < 0.0, f_v, hi_v)
                        mid_v = 0.5 * (lo_v + hi_v)
                        cand = np.where(
                            hess < -1e-12, f_v - grad / np.minimum(hess, -1e-12), mid_v
                        )
                        f_next = np.where((cand > lo_v) & (cand < hi_v), cand, mid_v)
                        if float(np.max(np.abs(f_next - f_v))) < 1e-6:
                            f_v = f_next
                            break
                        f_v = f_next
                    f_out[interior] = f_v
                f_curr[b_idx] = np.clip(f_out, 0.002, 0.55)

        all_mix = (
            f_curr[:, np.newaxis] * p_f[np.newaxis, :]
            + (1.0 - f_curr[:, np.newaxis]) * p_m[np.newaxis, :]
        )
        gamma_f = (f_curr[:, np.newaxis] * p_f[np.newaxis, :]) / np.maximum(
            all_mix, 1e-12
        )
        if has_y_anchor:
            auto_f_acc = np.sum(auto[eligible_males] * gamma_f[eligible_males], axis=0)
            anchor_mass = max(float(np.sum(h_y_fetal)), float(np.sum(auto_f_acc)))
            h_f_acc = auto_f_acc + anchor_mass * p_y_anchor
        else:
            h_f_acc = np.sum(auto * gamma_f, axis=0) + h_y_fetal
        h_m_acc = np.sum(auto * (1.0 - gamma_f), axis=0)

        sum_f_acc = float(np.sum(h_f_acc))
        if sum_f_acc > 0.0:
            p_f = np.maximum(h_f_acc, 0.0) / sum_f_acc
        sum_m_acc = float(np.sum(h_m_acc))
        if sum_m_acc > 0.0:
            p_m = np.maximum(h_m_acc, 0.0) / sum_m_acc

    p_f = np.maximum(ndimage.gaussian_filter1d(p_f, sigma=1.0), 0.0)
    sum_pf_final = float(np.sum(p_f))
    p_f = (p_f / sum_pf_final) if sum_pf_final > 0.0 else param_f

    p_m = np.maximum(ndimage.gaussian_filter1d(p_m, sigma=1.0), 0.0)
    sum_pm_final = float(np.sum(p_m))
    p_m = (p_m / sum_pm_final) if sum_pm_final > 0.0 else param_m

    return p_f, p_m


def predict_ff_kl_deconvolution(
    hist_sample: ArrayLike,
    p_fetal: ArrayLike,
    p_maternal: ArrayLike,
) -> tuple[float, float]:
    """Zero-parameter MLE of fetal fraction via KL deconvolution over [85, 220] bp."""
    h = np.asarray(hist_sample, dtype=np.float64).ravel()
    pf = np.asarray(p_fetal, dtype=np.float64).ravel()
    pm = np.asarray(p_maternal, dtype=np.float64).ravel()

    if h.size != FRAG_NUM_BINS or pf.size != FRAG_NUM_BINS or pm.size != FRAG_NUM_BINS:
        return 0.0, 0.05

    h_sub = np.maximum(h[_KL_SLICE_START:_KL_SLICE_END], 0.0)
    pf_sub = np.maximum(pf[_KL_SLICE_START:_KL_SLICE_END], 0.0)
    pm_sub = np.maximum(pm[_KL_SLICE_START:_KL_SLICE_END], 0.0)
    total_h = float(np.sum(h_sub))
    sum_pf = float(np.sum(pf_sub))
    sum_pm = float(np.sum(pm_sub))
    if total_h <= 0.0 or sum_pf <= 0.0 or sum_pm <= 0.0:
        return 0.0, 0.05

    p_sample = h_sub / total_h
    pf_norm = pf_sub / sum_pf
    pm_norm = pm_sub / sum_pm

    def _neg_ll(f: float) -> float:
        mix = f * pf_norm + (1.0 - f) * pm_norm
        return -float(np.sum(p_sample * np.log(np.maximum(mix, 1e-12))))

    res = optimize.minimize_scalar(_neg_ll, bounds=(0.002, 0.55), method="bounded")
    hat_f = float(np.clip(res.x, 0.002, 0.55))

    delta_p = pf_norm - pm_norm
    p_mix_hat = hat_f * pf_norm + (1.0 - hat_f) * pm_norm
    score_sq = (delta_p / np.maximum(p_mix_hat, 1e-12)) ** 2
    obs_info = float(np.sum(h_sub * score_sq))

    sigma_kl = float(1.0 / math.sqrt(obs_info)) if obs_info > 1e-9 else 0.05
    return hat_f, sigma_kl


def compute_fragment_length_llr(
    hist: ArrayLike,
    p_fetal: ArrayLike,
    p_maternal: ArrayLike,
    *,
    sizing_shift_bp: float = 0.0,
    baseline_ff: float | None = None,
    is_gain: bool = False,
) -> float:
    """Compute fragment length log-likelihood ratio over [50, 350] bp in nats.

    When ``baseline_ff`` is provided, evaluates the exact Kass-Raftery log-Bayes-factor
    between fetal-origin CNV mixture ``q_fetal`` and maternal-origin CNV mixture
    ``q_maternal``. Otherwise evaluates ``sum_L h_L * ln(p_F(L) / p_M(L))`` over
    ``[50, 350]`` bp.
    """
    h_raw = np.asarray(hist, dtype=np.float64).ravel()
    pf_raw = np.asarray(p_fetal, dtype=np.float64).ravel()
    pm_raw = np.asarray(p_maternal, dtype=np.float64).ravel()
    if (
        h_raw.size != FRAG_NUM_BINS
        or pf_raw.size != FRAG_NUM_BINS
        or pm_raw.size != FRAG_NUM_BINS
    ):
        raise InvalidInputError(
            f"hist, p_fetal, and p_maternal must have length {FRAG_NUM_BINS}"
        )

    aligned = align_histogram(h_raw, sizing_shift_bp)
    idx_lo = 50 - FRAG_MIN_LEN
    idx_hi = 350 - FRAG_MIN_LEN + 1
    h_sub = np.maximum(aligned[idx_lo:idx_hi], 0.0)
    total_h = float(np.sum(h_sub))
    if total_h <= 0.0:
        return 0.0

    pf_sub = np.maximum(pf_raw[idx_lo:idx_hi], 0.0)
    pm_sub = np.maximum(pm_raw[idx_lo:idx_hi], 0.0)
    sum_pf = float(np.sum(pf_sub))
    sum_pm = float(np.sum(pm_sub))
    if sum_pf <= 0.0 or sum_pm <= 0.0:
        return 0.0
    pf_norm = np.maximum(pf_sub / sum_pf, 1e-12)
    pf_norm /= np.sum(pf_norm)
    pm_norm = np.maximum(pm_sub / sum_pm, 1e-12)
    pm_norm /= np.sum(pm_norm)

    if baseline_ff is not None and math.isfinite(baseline_ff) and baseline_ff > 0.0:
        f0 = float(np.clip(baseline_ff, 0.005, 0.55))
        if is_gain:
            phi_fet = float(np.clip((1.5 * f0) / (1.0 + 0.5 * f0), 1e-6, 1.0 - 1e-6))
            phi_mat = float(np.clip(f0 / (1.0 + 0.5 * f0), 1e-6, 1.0 - 1e-6))
        else:
            denom_loss = max(1.0 - 0.5 * f0, 1e-6)
            phi_fet = float(np.clip((0.5 * f0) / denom_loss, 1e-6, 1.0 - 1e-6))
            phi_mat = float(np.clip(f0 / denom_loss, 1e-6, 1.0 - 1e-6))
        q1 = np.maximum(phi_fet * pf_norm + (1.0 - phi_fet) * pm_norm, 1e-12)
        q2 = np.maximum(phi_mat * pf_norm + (1.0 - phi_mat) * pm_norm, 1e-12)
    else:
        q1 = pf_norm
        q2 = pm_norm

    pos = h_sub > 0.0
    return float(np.sum(h_sub[pos] * (np.log(q1[pos]) - np.log(q2[pos]))))


def compute_band_fisher_weights(
    p_fetal_571: ArrayLike,
    p_maternal_571: ArrayLike,
    *,
    f0: float = 0.08,
) -> tuple[NDArray[np.float64], float, float]:
    """Derive Fisher-optimal read weights mapped to 24 discrete fragmentomic bands."""
    pf = np.asarray(p_fetal_571, dtype=np.float64).ravel()
    pm = np.asarray(p_maternal_571, dtype=np.float64).ravel()
    if pf.size != FRAG_NUM_BINS or pm.size != FRAG_NUM_BINS:
        raise InvalidInputError(
            f"p_fetal_571 and p_maternal_571 must have length {FRAG_NUM_BINS}"
        )

    offsets = np.asarray(FRAG_BAND_EDGES, dtype=np.int64) - FRAG_MIN_LEN
    end_idx = int(offsets[-1])
    band_starts = offsets[:-1]
    pf_24 = np.add.reduceat(pf[:end_idx], band_starts)
    pm_24 = np.add.reduceat(pm[:end_idx], band_starts)

    sum_pf = float(np.sum(pf_24))
    if sum_pf > 0.0:
        pf_24 = pf_24 / sum_pf
    sum_pm = float(np.sum(pm_24))
    if sum_pm > 0.0:
        pm_24 = pm_24 / sum_pm

    eff_f0 = float(np.clip(f0, 0.01, 0.40))
    p_mix = eff_f0 * pf_24 + (1.0 - eff_f0) * pm_24
    raw_weights = pf_24 / np.maximum(p_mix, 1e-12)

    low, high = 0.05, 20.0
    for _ in range(30):
        mid = 0.5 * (low + high)
        val = float(np.sum(pm_24 * np.clip(mid * raw_weights, 0.25, 3.0)))
        if val < 1.0:
            low = mid
        else:
            high = mid

    alpha = 0.5 * (low + high)
    w_24 = np.clip(alpha * raw_weights, 0.25, 3.0)

    mu_m_w = float(np.sum(pm_24 * w_24))
    mu_f_w = float(np.sum(pf_24 * w_24))
    return w_24, mu_f_w, mu_m_w


def compute_band_weighted_sums(
    count: NDArray[np.floating] | NDArray[np.integer],
    paired_count: NDArray[np.floating] | NDArray[np.integer],
    frag_bands: NDArray[np.floating] | NDArray[np.integer],
    w_24: NDArray[np.float64],
    w_sq_24: NDArray[np.float64],
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    """Compute Fisher-weighted count, paired sum, and Kish variance sums in one 24-band matmul pass."""
    bands_f64 = np.asarray(frag_bands, dtype=np.float64)
    raw_f64 = np.asarray(count, dtype=np.float64)
    paired_f64 = np.asarray(paired_count, dtype=np.float64)
    w_stack = np.column_stack(
        (np.asarray(w_24, dtype=np.float64), np.asarray(w_sq_24, dtype=np.float64))
    )
    moments = bands_f64 @ w_stack
    w_paired = np.asarray(moments[..., 0], dtype=np.float64)
    w_paired_sq = np.asarray(moments[..., 1], dtype=np.float64)
    raw_unpaired = np.maximum(raw_f64 - paired_f64, 0.0)
    w_counts = raw_unpaired + w_paired
    has_p = paired_f64 > 0.0
    w_tot_bin = np.where(has_p, w_counts, 0.0)
    w_sq_bin = np.where(has_p, raw_unpaired + w_paired_sq, 0.0)
    return w_counts, w_paired, w_tot_bin, w_sq_bin


def evaluate_band_weighted_counts(
    frag_bands: ArrayLike,
    raw_counts: ArrayLike,
    paired_counts: ArrayLike,
    band_weights_24: ArrayLike,
) -> tuple[NDArray[np.float64], NDArray[np.float32]]:
    """Evaluate Fisher-weighted coverage and compound-Poisson variance dispersion factor from 24 frag_bands."""
    w_24 = np.asarray(band_weights_24, dtype=np.float64)
    w_counts, _, w_tot_bin, w_sq_bin = compute_band_weighted_sums(
        np.asarray(raw_counts, dtype=np.float64),
        np.asarray(paired_counts, dtype=np.float64),
        np.asarray(frag_bands, dtype=np.float64),
        w_24,
        np.square(w_24),
    )
    has_reads = w_tot_bin > 0.0

    kappa = np.ones(w_counts.shape, dtype=np.float32)
    kappa[has_reads] = np.maximum(
        w_sq_bin[has_reads] / np.maximum(w_tot_bin[has_reads], 1e-12),
        1e-6,
    ).astype(np.float32)

    return w_counts, kappa


def build_fragmentomic_feature_vector(
    hist_autosomal: ArrayLike,
    motif_counts: ArrayLike,
    *,
    sizing_shift_bp: float = 0.0,
    helical_10bp_amp: float | None = None,
    motif_mds: float | None = None,
    fetal_motif_ratio: float | None = None,
    reference_maternal_571: ArrayLike | None = None,
) -> NDArray[np.float64]:
    """Extract a 35-dimensional shift-invariant feature vector for the FF_size ensemble."""
    aligned = align_histogram(hist_autosomal, sizing_shift_bp)
    total = float(np.sum(aligned))
    if total <= 0.0 or aligned.size < FRAG_NUM_BINS:
        return np.zeros(35, dtype=np.float64)

    motifs = np.asarray(motif_counts, dtype=np.float64).ravel()
    p = aligned / total

    idx_164, idx_168 = 164 - FRAG_MIN_LEN, 168 - FRAG_MIN_LEN
    ref_safe = max(float(np.mean(p[idx_164 : idx_168 + 1])), 1e-8)
    idx_85, idx_220 = 85 - FRAG_MIN_LEN, 220 - FRAG_MIN_LEN
    band_means = p[idx_85:idx_220].reshape(27, 5).mean(axis=1)
    sample_band_ratios = np.maximum(band_means, 1e-8) / ref_safe

    log_bands = np.log(sample_band_ratios)
    if reference_maternal_571 is not None:
        pm_raw = np.asarray(reference_maternal_571, dtype=np.float64).ravel()
        pm_sum = float(np.sum(pm_raw))
        if pm_raw.size == FRAG_NUM_BINS and pm_sum > 0.0:
            pm = pm_raw / pm_sum
            pm_ref = max(float(np.mean(pm[idx_164 : idx_168 + 1])), 1e-8)
            pm_ratios = (
                np.maximum(pm[idx_85:idx_220].reshape(27, 5).mean(axis=1), 1e-8)
                / pm_ref
            )
            log_bands = np.log(sample_band_ratios / np.maximum(pm_ratios, 1e-8))

    self_ref_ratio = float(
        np.sum(aligned[135 - FRAG_MIN_LEN : 150 - FRAG_MIN_LEN + 1])
        / max(float(np.sum(aligned[160 - FRAG_MIN_LEN : 175 - FRAG_MIN_LEN + 1])), 1.0)
    )
    out = np.empty(35, dtype=np.float64)
    out[0:27] = log_bands
    out[27] = self_ref_ratio
    out[28:32] = p[list(_SUBNUC_PEAK_OFFSETS)] / ref_safe
    out[32] = (
        float(helical_10bp_amp)
        if helical_10bp_amp is not None
        else compute_helical_periodicity(aligned)[0]
    )
    out[33] = (
        float(motif_mds)
        if motif_mds is not None
        else compute_motif_diversity_score(motifs)
    )
    out[34] = (
        float(fetal_motif_ratio)
        if fetal_motif_ratio is not None
        else _compute_fetal_motif_ratio(motifs)
    )
    return out


def fit_ff_fragmentomics_ensemble(
    features: ArrayLike,
    ff_targets: ArrayLike,
    *,
    seed: int = 42,
) -> LogitEnsembleFit:
    """Train a standardized convex logit-link RidgeCV + ElasticNetCV ensemble for FF_size."""
    x_arr = np.asarray(features, dtype=np.float64)
    if x_arr.ndim != 2 or x_arr.shape[0] < 5:
        n_rows = x_arr.shape[0] if x_arr.ndim >= 1 else 0
        raise InvalidInputError(
            f"fit_ff_fragmentomics_ensemble requires at least 5 samples, got {n_rows}"
        )

    fit = fit_logit_linear_ensemble(
        x_arr,
        ff_targets,
        standardize=True,
        l1_ratios=(0.1, 0.5, 0.9),
        ridge_alphas=np.logspace(-2, 4, 20),
        enet_alphas=np.logspace(-3, 2, 20),
        seed=seed,
        max_iter=2000,
    )
    if fit.oof_rmse < 0.015:
        return LogitEnsembleFit(
            weights=fit.weights,
            intercept=fit.intercept,
            feat_mean=fit.feat_mean,
            feat_std=fit.feat_std,
            oof_rmse=0.015,
        )
    return fit


def predict_ff_fragmentomics(
    hist_autosomal: ArrayLike,
    motif_counts: ArrayLike,
    *,
    paired_end: bool = True,
    sizing_shift_bp: float = 0.0,
    helical_10bp_amp: float | None = None,
    motif_mds: float | None = None,
    fetal_motif_ratio: float | None = None,
    p_fetal_density: ArrayLike | None = None,
    p_maternal_density: ArrayLike | None = None,
    ff_frag_weights: ArrayLike | None = None,
    ff_frag_bias: float = 0.0,
    ff_frag_feature_mean: ArrayLike | None = None,
    ff_frag_feature_scale: ArrayLike | None = None,
) -> float | None:
    """Predict fetal fraction from pure fragmentomic arrays via mode-aligned KL MLE + logit ensemble."""
    if not paired_end:
        return None

    raw_auto = np.asarray(hist_autosomal, dtype=np.float64).ravel()
    if raw_auto.size != FRAG_NUM_BINS or float(np.sum(raw_auto)) <= 0.0:
        return None

    aligned_auto = align_histogram(raw_auto, sizing_shift_bp)

    f_kl: float | None = None
    if p_fetal_density is not None and p_maternal_density is not None:
        pf = np.asarray(p_fetal_density, dtype=np.float64).ravel()
        pm = np.asarray(p_maternal_density, dtype=np.float64).ravel()
        if pf.size == FRAG_NUM_BINS and pm.size == FRAG_NUM_BINS:
            f_val, _ = predict_ff_kl_deconvolution(aligned_auto, pf, pm)
            f_kl = f_val

    f_ens: float | None = None
    if (
        ff_frag_weights is not None
        and ff_frag_feature_mean is not None
        and ff_frag_feature_scale is not None
    ):
        feat = build_fragmentomic_feature_vector(
            aligned_auto,
            motif_counts,
            sizing_shift_bp=0.0,
            helical_10bp_amp=helical_10bp_amp,
            motif_mds=motif_mds,
            fetal_motif_ratio=fetal_motif_ratio,
            reference_maternal_571=p_maternal_density,
        )
        mean = np.asarray(ff_frag_feature_mean, dtype=np.float64).ravel()
        scale = np.asarray(ff_frag_feature_scale, dtype=np.float64).ravel()
        weights = np.asarray(ff_frag_weights, dtype=np.float64).ravel()
        if (
            mean.size == feat.size
            and scale.size == feat.size
            and weights.size == feat.size
        ):
            safe_scale = np.where(np.abs(scale) < 1e-6, 1.0, scale)
            z = (feat - mean) / safe_scale
            u = float(np.dot(z, weights) + float(ff_frag_bias))
            f_ens = float(scipy.special.expit(u))

    if f_kl is not None and f_ens is not None:
        f_final = 0.5 * f_kl + 0.5 * f_ens
    elif f_kl is not None:
        f_final = f_kl
    elif f_ens is not None:
        f_final = f_ens
    else:
        return None

    return float(np.clip(f_final, 0.005, 0.50))


def _project_positive_simplex(
    vec: NDArray[np.float64], eps: float = 1e-4
) -> NDArray[np.float64]:
    """Project a vector onto the strictly positive probability simplex."""
    k = int(vec.size)
    shifted = vec - eps
    u = np.sort(shifted)[::-1]
    cssv = np.cumsum(u) - (1.0 - float(k) * eps)
    cond = u - cssv / np.arange(1, k + 1, dtype=np.float64) > 0.0
    rho = int(np.flatnonzero(cond)[-1]) if bool(np.any(cond)) else 0
    out = np.maximum(shifted - float(cssv[rho]) / float(rho + 1), 0.0) + eps
    return out / float(np.sum(out))


def fit_autosomal_motif_densities_8(
    motif_matrix_8: ArrayLike,
    ff_targets: ArrayLike,
    *,
    min_samples: int = 5,
) -> tuple[NDArray[np.float64] | None, NDArray[np.float64] | None]:
    """Fit constrained 8-channel fetal and maternal simplex motif densities from autosomal totals."""
    if (
        isinstance(min_samples, bool)
        or not isinstance(min_samples, int)
        or min_samples < 1
    ):
        raise InvalidInputError("min_samples must be a positive integer")
    mat = np.asarray(motif_matrix_8, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[1] != _NUM_MOTIF_GROUPS:
        raise InvalidInputError(
            f"motif_matrix_8 must have shape (N, {_NUM_MOTIF_GROUPS}), got {mat.shape}"
        )
    ff = np.asarray(ff_targets, dtype=np.float64).ravel()
    if ff.size != mat.shape[0]:
        raise InvalidInputError(
            f"ff_targets length {ff.size} must match motif_matrix_8 rows {mat.shape[0]}"
        )
    row_sums = np.sum(mat, axis=1)
    valid = (
        np.isfinite(ff)
        & (ff >= 0.0)
        & (ff <= 1.0)
        & np.all(np.isfinite(mat), axis=1)
        & np.all(mat >= 0.0, axis=1)
        & (row_sums > 0.0)
    )
    if int(np.count_nonzero(valid)) < min_samples:
        return None, None
    f_v = np.clip(ff[valid], 0.0, 0.85)
    if float(np.ptp(f_v)) < 1e-4:
        return None, None
    y_mat = mat[valid] / row_sums[valid, np.newaxis]
    x_mat = np.column_stack((1.0 - f_v, f_v))
    b_ols = np.asarray(np.linalg.lstsq(x_mat, y_mat, rcond=None)[0], dtype=np.float64)
    eps = 1e-4
    if bool(np.all(b_ols >= eps)):
        return b_ols[1] / float(np.sum(b_ols[1])), b_ols[0] / float(np.sum(b_ols[0]))

    gram, rhs = x_mat.T @ x_mat, x_mat.T @ y_mat
    g00, g01, g11 = float(gram[0, 0]), float(gram[0, 1]), float(gram[1, 1])
    r0, r1 = rhs[0], rhs[1]
    n_g = _NUM_MOTIF_GROUPS

    def _obj(t: NDArray[np.float64]) -> float:
        mm, mf = t[:n_g], t[n_g:]
        return float(
            0.5 * g00 * np.dot(mm, mm)
            + g01 * np.dot(mm, mf)
            + 0.5 * g11 * np.dot(mf, mf)
            - np.dot(r0, mm)
            - np.dot(r1, mf)
        )

    def _jac(t: NDArray[np.float64]) -> NDArray[np.float64]:
        mm, mf = t[:n_g], t[n_g:]
        return np.concatenate((g00 * mm + g01 * mf - r0, g01 * mm + g11 * mf - r1))

    x0 = np.concatenate(
        (
            _project_positive_simplex(b_ols[0], eps),
            _project_positive_simplex(b_ols[1], eps),
        )
    )
    res = optimize.minimize(
        _obj,
        x0,
        jac=_jac,
        method="SLSQP",
        bounds=[(eps, 1.0)] * (2 * n_g),
        constraints=(
            {"type": "eq", "fun": lambda t: float(np.sum(t[:n_g]) - 1.0)},
            {"type": "eq", "fun": lambda t: float(np.sum(t[n_g:]) - 1.0)},
        ),
        options={"ftol": 1e-12, "maxiter": 200},
    )
    sol = np.asarray(res.x, dtype=np.float64) if res.success else x0
    return _project_positive_simplex(sol[n_g:], eps), _project_positive_simplex(
        sol[:n_g], eps
    )


def estimate_dm_concentration_mom(
    sample_block_counts: Sequence[ArrayLike] | ArrayLike,
    sample_marginal_probs: Sequence[ArrayLike] | ArrayLike,
    *,
    min_alpha: float = 50.0,
    max_alpha: float = 50_000.0,
) -> float:
    """Estimate Dirichlet-Multinomial concentration via within-sample centered MoM."""
    lo_a, hi_a = float(min_alpha), float(max_alpha)
    if not (math.isfinite(lo_a) and math.isfinite(hi_a)) or lo_a <= 0.0 or hi_a < lo_a:
        raise InvalidInputError(
            f"min_alpha and max_alpha must satisfy 0 < min_alpha <= max_alpha, got ({min_alpha!r}, {max_alpha!r})"
        )
    if isinstance(sample_block_counts, np.ndarray) and sample_block_counts.ndim != 3:
        raise InvalidInputError(
            f"ndarray sample_block_counts must be 3D (S, B, C), got shape {sample_block_counts.shape}"
        )
    if (
        isinstance(sample_marginal_probs, np.ndarray)
        and sample_marginal_probs.ndim != 2
    ):
        raise InvalidInputError(
            f"ndarray sample_marginal_probs must be 2D (S, C), got shape {sample_marginal_probs.shape}"
        )
    blocks_list = list(sample_block_counts)
    probs_list = list(sample_marginal_probs)
    if len(blocks_list) != len(probs_list):
        raise InvalidInputError(
            f"sample_block_counts length {len(blocks_list)} must match sample_marginal_probs length {len(probs_list)}"
        )

    num_acc, den_acc = 0.0, 0.0
    for raw_k, raw_p in zip(blocks_list, probs_list, strict=True):
        k_mat = np.asarray(raw_k, dtype=np.float64)
        p_vec = np.asarray(raw_p, dtype=np.float64).ravel()
        if k_mat.ndim != 2 or p_vec.ndim != 1 or k_mat.shape[1] != p_vec.size:
            raise InvalidInputError(
                f"block counts shape {k_mat.shape} incompatible with marginal vector length {p_vec.size}"
            )
        if (
            k_mat.shape[0] < 2
            or p_vec.size < 2
            or not np.all(np.isfinite(p_vec))
            or np.any(p_vec < 0.0)
        ):
            continue
        p_sum = float(np.sum(p_vec))
        if p_sum <= 0.0:
            continue
        p_norm = p_vec / p_sum
        g_factor = 1.0 - float(np.sum(np.square(p_norm)))
        if g_factor <= 1e-12:
            continue
        row_ok = np.all(np.isfinite(k_mat), axis=1) & np.all(k_mat >= 0.0, axis=1)
        if not bool(np.any(row_ok)):
            continue
        k_clean = k_mat[row_ok]
        n_b = np.sum(k_clean, axis=1)
        pos_b = n_b >= 2.0
        if int(np.count_nonzero(pos_b)) < 2:
            continue
        k_use, n_use = k_clean[pos_b], n_b[pos_b]
        n_tot = float(np.sum(n_use))
        p_emp = np.sum(k_use, axis=0) / n_tot
        s_obs = float(
            np.sum(np.square(k_use - n_use[:, np.newaxis] * p_norm[np.newaxis, :]))
        )
        nn1 = n_use * (n_use - 1.0)
        if np.allclose(p_norm, p_emp, atol=1e-6, rtol=1e-4):
            w_b = n_use / n_tot
            n_mult = float(np.sum((1.0 - w_b) * n_use))
            n_over = float(
                np.sum((1.0 - 2.0 * w_b + float(np.sum(np.square(w_b)))) * nn1)
            )
        else:
            n_mult, n_over = n_tot, float(np.sum(nn1))
        if n_over > 0.0:
            num_acc += s_obs - g_factor * n_mult
            den_acc += g_factor * n_over

    if den_acc <= 1e-12 or num_acc <= 0.0:
        return hi_a
    rho_hat = num_acc / den_acc
    if not math.isfinite(rho_hat) or rho_hat <= 0.0:
        return hi_a
    if rho_hat >= 1.0:
        return lo_a
    return float(min(max((1.0 - rho_hat) / rho_hat, lo_a), hi_a))
