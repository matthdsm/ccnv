"""Training stages for prenatal FFY, autosomal FFA, forward FFX, and fragment-size models."""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Final

import numpy as np
import pyarrow as pa
import scipy.special
from numpy.typing import NDArray
from sklearn.model_selection import KFold

from ccnv.features.binning import compute_bin_exposure
from ccnv.features.cohort import Cohort, rebin_cohort
from ccnv.features.cohort_prenatal import (
    PrenatalDmCalibration,
    calibrate_prenatal_dm_from_samples,
    stream_single_end_motif_blocks,
)
from ccnv.features.covariates import mask_covariates
from ccnv.features.fragmentomics import (
    CohortFragmentomicsFit,
    extract_sample_fragmentomics,
    fit_cohort_fragmentomics_model,
)
from ccnv.features.prenatal_chrx import (
    SampleTrackOverrides,
    coarsen_covariates_to_100k,
    fit_100k_exogenous_expected,
)
from ccnv.features.prenatal_grid import (
    _ContigRoles,
    compute_100k_profiles,
    estimate_msy_bio_dispersion,
    fit_sample_gc_exponent,
    prepare_covariate_multipliers,
    resolve_contig_masks,
    shrink_msy_bin_yield,
)
from ccnv.models import (
    BRANCH_PRENATAL_AUTOSOMAL,
    BRANCH_PRENATAL_FFY,
    BranchFitArrays,
    PrenatalModelMetadata,
    ReferenceError,
    SampleBuffers,
    SamplesheetEntry,
    decode_metadata,
    normalize_chr,
)
from ccnv.stats.fragmentomics import compute_band_fisher_weights
from ccnv.stats.pca import pca_irlba_numpy, project_huber_pca_wave
from ccnv.stats.prenatal_math import (
    ForwardFFCalibration,
    PoissonFFYModel,
    compute_autosomal_density,
    estimate_shrunk_corr_4x4,
    evaluate_poisson_msy_ffy,
    fit_forward_ff_calibration,
    fit_forward_ffx_model,
    fit_msy_sex_mixture,
    fit_poisson_msy_ffy,
)
from ccnv.stats.regression import fit_logit_linear_ensemble

logger = logging.getLogger(__name__)
_MIN_FFA_OOF_R2: Final[float] = 0.25
_MIN_FFA_CAL_SLOPE: Final[float] = 0.25

__all__ = [
    "_AutoFfaFit",
    "_ChryFfyFit",
    "_FragSizeFit",
    "_assemble_prenatal_metadata",
    "_calibrate_standalone_dm",
    "_fit_auto_ffa_stage",
    "_fit_chry_ffy_stage",
    "_fit_frag_size_stage",
]


@dataclass(frozen=True, slots=True)
class _ChryFfyFit:
    """Outputs of the 5 kb chrY MSY sex-mixture and Poisson FFY training stage."""

    is_male_arr: NDArray[np.bool_]
    quarantined: NDArray[np.bool_]
    ff_targets: NDArray[np.float64]
    ffy_slope: float
    ffy_std: float
    yfrac_threshold: float
    poisson_model: PoissonFFYModel
    ffy_branch_fit: BranchFitArrays
    final_ffy: NDArray[np.float64] | None = None


@dataclass(frozen=True, slots=True)
class _AutoFfaFit:
    """Outputs of the 100 kb autosomal PCA/FFA and forward FFX training stage."""

    olm_weights: list[float]
    olm_bias: float
    ffa_std: float
    alpha_0: float
    alpha_1: float
    sigma_x_sys: float
    auto_branch_fit: BranchFitArrays
    ffa_oof_r2: float | None = None
    ffa_cal_intercept: float = 0.0
    ffa_cal_slope: float = 1.0
    ffa_cal_sigma: float = 0.02
    rx_100k: NDArray[np.float64] | None = None
    ffa_oof_resid: NDArray[np.float64] | None = None


@dataclass(frozen=True, slots=True)
class _FragSizeFit:
    """Outputs of the fragment-size deconvolution and Fisher band-weight stage."""

    frag_fit: CohortFragmentomicsFit | None
    band_fisher_weights: list[float] | None
    mu_fetal_w: float | None
    mu_maternal_w: float | None


def _build_cohort_5k_msy_exposure(
    counts_5k: NDArray[np.floating],
    grid_5k: tuple[Sequence[str], NDArray[np.int64], NDArray[np.int64], int],
    tracks: SampleTrackOverrides,
    min_mappability: float,
    auto_mask_5k: NDArray[np.bool_],
    chry_mask_5k: NDArray[np.bool_],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float32]]:
    """Compute 5 kb MSY counts, GC/autosomal-calibrated exposure matrix, and chrY mappability."""
    contigs_5k, starts_5k, ends_5k, bin_size_5k = grid_5k
    cohort_gc, cohort_mappability, eff_n_mask = (
        tracks.gc,
        tracks.mappability,
        tracks.n_mask,
    )
    n_samples = int(counts_5k.shape[1])
    uniq_raw, raw_inv = np.unique(
        np.asarray(contigs_5k, dtype=object), return_inverse=True
    )
    _, norm_inv = np.unique(
        [normalize_chr(str(c)) for c in uniq_raw], return_inverse=True
    )
    c_ids_5k = np.asarray(norm_inv[raw_inv], dtype=np.intp)
    c_ids_i32 = c_ids_5k.astype(np.int32)
    n_contigs_5k = int(c_ids_5k.max()) + 1 if c_ids_5k.size > 0 else 0
    exp_5k = compute_bin_exposure(starts_5k, ends_5k, bin_size_5k)
    if eff_n_mask is None and cohort_gc is not None:
        raw_gc_arr = np.asarray(cohort_gc, dtype=np.float64)
        if np.any(np.isfinite(raw_gc_arr) & (raw_gc_arr >= 0.0) & (raw_gc_arr <= 1.0)):
            eff_n_mask = ~np.isfinite(raw_gc_arr)
    gc_5k, map_5k = prepare_covariate_multipliers(
        cohort_gc, cohort_mappability, eff_n_mask, min_mappability, len(contigs_5k)
    )
    gc_5k_clipped = np.maximum(gc_5k, 1e-3)
    r_auto_5k = np.zeros(n_samples, dtype=np.float64)
    sample_gc_betas = np.ones(n_samples, dtype=np.float64)
    for idx in range(n_samples):
        col_i = counts_5k[:, idx].astype(np.float64)
        beta_i = fit_sample_gc_exponent(col_i, exp_5k, map_5k, gc_5k, auto_mask_5k)
        sample_gc_betas[idx] = beta_i
        gc_i = (
            np.power(gc_5k_clipped, beta_i).astype(np.float32)
            if beta_i != 1.0
            else gc_5k
        )
        r_auto_5k[idx] = compute_autosomal_density(
            col_i,
            c_ids_i32,
            exp_5k,
            map_5k,
            gc_i,
            auto_mask_5k,
            contig_inv=c_ids_5k,
            n_contigs=n_contigs_5k,
        )
    msy_counts = counts_5k[chry_mask_5k, :].astype(np.float64)
    map_y = map_5k[chry_mask_5k]
    gc_y_base = np.maximum(gc_5k[chry_mask_5k].astype(np.float64), 1e-3)
    msy_exposure = (
        (exp_5k[chry_mask_5k] * map_y).astype(np.float64)[:, np.newaxis]
        * np.power(gc_y_base[:, np.newaxis], sample_gc_betas[np.newaxis, :])
        * r_auto_5k[np.newaxis, :]
    )
    return msy_counts, msy_exposure, map_y


def _compute_ffy_std(
    final_ffy: NDArray[np.float64],
    male_ffy_se: NDArray[np.float64],
    labeled_ff: NDArray[np.float64],
    clean_m: NDArray[np.bool_],
) -> float:
    cal_m = clean_m & np.isfinite(labeled_ff)
    if int(np.count_nonzero(cal_m)) >= 2:
        return max(
            float(np.sqrt(np.mean(np.square(final_ffy[cal_m] - labeled_ff[cal_m])))),
            0.005,
        )
    if np.any(clean_m):
        return max(float(np.median(male_ffy_se[clean_m])), 0.005)
    return 0.01


def _fit_chry_ffy_stage(
    counts_5k: NDArray[np.floating],
    grid_5k: tuple[Sequence[str], NDArray[np.int64], NDArray[np.int64], int],
    tracks: SampleTrackOverrides,
    min_mappability: float,
    auto_mask_5k: NDArray[np.bool_],
    chry_mask_5k: NDArray[np.bool_],
    entries: Sequence[SamplesheetEntry],
    labeled_ff: NDArray[np.float64],
) -> _ChryFfyFit:
    """Fit 5 kb MSY sex mixture, palindrome-pruned Poisson FFY model, and prenatal_ffy branch."""
    c_5k, s_5k, e_5k, _ = grid_5k
    cohort_gc, cohort_mappability = tracks.gc, tracks.mappability
    n_samples = int(counts_5k.shape[1])
    n_chry_bins = int(np.count_nonzero(chry_mask_5k))
    if n_chry_bins == 0:
        raise ReferenceError(
            "prenatal_ffy branch requires at least one chrY / sex_signal_contig bin"
        )
    ffy_null_mean = np.zeros(n_chry_bins, dtype=np.float64)
    ffy_bio_disp = np.zeros(n_chry_bins, dtype=np.float32)

    if n_chry_bins > 0:
        msy_counts, msy_exposure, map_y = _build_cohort_5k_msy_exposure(
            counts_5k,
            grid_5k,
            tracks,
            min_mappability,
            auto_mask_5k,
            chry_mask_5k,
        )
        q25_rate = np.quantile(
            msy_counts / np.maximum(msy_exposure, 1e-6), 0.25, axis=1
        )
        mix_bins = (map_y >= 0.80) & (q25_rate <= 0.15)
        if not np.any(mix_bins):
            mix_bins = (
                (map_y >= 0.50)
                if np.any(map_y >= 0.50)
                else np.ones(n_chry_bins, np.bool_)
            )
        sex_mix = fit_msy_sex_mixture(
            np.sum(msy_counts[mix_bins], axis=0),
            np.sum(msy_exposure[mix_bins], axis=0),
            bic_delta_min=6.0,
        )
        sex_codes = np.array(
            [1 if e.sex == "M" else (0 if e.sex == "F" else -1) for e in entries]
        )
        is_male_arr = np.where(
            sex_codes >= 0, sex_codes == 1, sex_mix.bimodal & (sex_mix.p_male > 0.5)
        )
        unlabeled_sex = sex_codes < 0
        quarantined = (
            unlabeled_sex & (sex_mix.p_male > 0.02) & (sex_mix.p_male < 0.98)
            if sex_mix.bimodal
            else np.zeros(n_samples, dtype=np.bool_)
        )
        if sex_mix.bimodal:
            discordant = ((sex_codes == 0) & (sex_mix.p_male > 0.99)) | (
                (sex_codes == 1) & (sex_mix.p_male < 0.01)
            )
            if np.any(discordant):
                disc_idx = [int(i) for i in np.flatnonzero(discordant)]
                logger.warning(
                    "explicit samplesheet sex disagrees strongly with MSY mixture for %d sample(s) (indices=%s); honoring explicit labels",
                    len(disc_idx),
                    disc_idx[:10],
                )
        clean_f = (~is_male_arr) & (~quarantined)
        clean_m = is_male_arr & (~quarantined)
        clean_f = clean_f if np.any(clean_f) else ~is_male_arr
        clean_m = clean_m if np.any(clean_m) else is_male_arr

        poisson_model = fit_poisson_msy_ffy(
            msy_counts, msy_exposure, map_y, clean_f, clean_m, labeled_ff
        )
        final_ffy = np.zeros(n_samples, dtype=np.float64)
        male_ffy_se = np.zeros(n_samples, dtype=np.float64)
        male_indices = [int(idx) for idx in np.flatnonzero(is_male_arr)]
        for i_m in male_indices:
            final_ffy[i_m], male_ffy_se[i_m] = evaluate_poisson_msy_ffy(
                msy_counts[:, i_m], msy_exposure[:, i_m], poisson_model
            )

        ffy_std = _compute_ffy_std(final_ffy, male_ffy_se, labeled_ff, clean_m)
        clean_idx = poisson_model.clean_bin_indices
        ffy_slope = float(poisson_model.kappa_cal)
        if clean_idx.size > 0 and np.any(clean_m):
            m_cols = np.flatnonzero(clean_m)
            c_m_sum = np.sum(msy_counts[np.ix_(clean_idx, m_cols)], axis=1)
            e_m_sub = msy_exposure[np.ix_(clean_idx, m_cols)]
            e_bg_sum = poisson_model.lambda_bg * np.sum(e_m_sub, axis=1)
            f_m_pos = np.maximum(final_ffy[m_cols], 0.0)
            e_f1_sum = e_m_sub @ (0.5 * f_m_pos / max(ffy_slope, 1e-6))
            eta_raw = (np.maximum(c_m_sum - e_bg_sum, 0.0) + 3.0) / (e_f1_sum + 3.0)
            keep_m = ~((e_f1_sum >= 15.0) & ((eta_raw > 3.5) | (eta_raw < 0.15)))
            if np.any(keep_m) and not np.all(keep_m):
                pruned_idx = clean_idx[keep_m]
                refit = fit_poisson_msy_ffy(
                    msy_counts[pruned_idx],
                    msy_exposure[pruned_idx],
                    map_y[pruned_idx],
                    clean_f,
                    clean_m,
                    labeled_ff,
                )
                remapped_idx = pruned_idx[refit.clean_bin_indices]
                if remapped_idx.size > 0:
                    clean_idx = remapped_idx
                    poisson_model = PoissonFFYModel(
                        clean_idx,
                        refit.lambda_bg,
                        refit.kappa_cal,
                        refit.pooled_bg_rate,
                    )
                    ffy_slope = float(poisson_model.kappa_cal)
                    for i_m in male_indices:
                        final_ffy[i_m], male_ffy_se[i_m] = evaluate_poisson_msy_ffy(
                            msy_counts[:, i_m], msy_exposure[:, i_m], poisson_model
                        )
                    ffy_std = _compute_ffy_std(
                        final_ffy, male_ffy_se, labeled_ff, clean_m
                    )
                    c_m_sum = np.sum(msy_counts[np.ix_(clean_idx, m_cols)], axis=1)
                    e_m_sub = msy_exposure[np.ix_(clean_idx, m_cols)]
                    e_bg_sum = poisson_model.lambda_bg * np.sum(e_m_sub, axis=1)
                    f_m_pos = np.maximum(final_ffy[m_cols], 0.0)
                    e_f1_sum = e_m_sub @ (0.5 * f_m_pos / max(ffy_slope, 1e-6))
                    eta_raw = (np.maximum(c_m_sum - e_bg_sum, 0.0) + 3.0) / (
                        e_f1_sum + 3.0
                    )
            eta_norm = shrink_msy_bin_yield(c_m_sum, e_bg_sum, e_f1_sum, eta_raw)
            ffy_null_mean[clean_idx] = np.log2(np.clip(eta_norm, 0.1, 8.0))
        ffy_bio_disp = estimate_msy_bio_dispersion(
            msy_counts,
            msy_exposure,
            clean_idx,
            poisson_model.lambda_bg,
            ffy_null_mean,
            clean_m,
            final_ffy,
            ffy_slope,
        )

        informative_mask = np.zeros(n_chry_bins, dtype=np.bool_)
        informative_mask[clean_idx] = True
        ffy_weights = np.zeros(n_chry_bins, dtype=np.float64)
        ffy_weights[clean_idx] = poisson_model.lambda_bg

        msy_sums = np.sum(
            msy_counts[clean_idx] if clean_idx.size else msy_counts, axis=0
        )
        yfracs = msy_sums / np.maximum(np.sum(counts_5k, axis=0, dtype=np.float64), 1.0)
        y_f, y_m = yfracs[clean_f], yfracs[clean_m]
        if y_f.size and y_m.size:
            max_f, min_m = float(np.max(y_f)), float(np.min(y_m))
            std_f = float(np.std(y_f)) if y_f.size >= 2 else 0.0
            fem_hi = max(max_f * 2.5 + 2e-4, float(np.median(y_f)) + 6.0 * std_f + 2e-4)
            yfrac_threshold = (
                min(0.5 * (max_f + min_m), fem_hi)
                if max_f < min_m
                else 0.5 * float(np.median(y_f) + np.median(y_m))
            )
        elif y_f.size:
            yfrac_threshold = max(float(np.max(y_f)) * 2.0 + 1e-4, 0.002)
        else:
            yfrac_threshold = max(0.5 * float(np.min(y_m)), 1e-4) if y_m.size else 0.005
    else:
        informative_mask = np.zeros(0, dtype=np.bool_)
        ffy_weights = np.zeros(0, dtype=np.float64)
        ffy_slope, ffy_std, yfrac_threshold = 1.0, 0.01, 0.005
        final_ffy = np.zeros(n_samples, dtype=np.float64)
        is_male_arr = np.array([e.sex == "M" for e in entries], dtype=np.bool_)
        quarantined = np.zeros(n_samples, dtype=np.bool_)
        poisson_model = PoissonFFYModel(
            np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64), 1.0, 0.0
        )

    unlabeled_m = np.where(is_male_arr, np.maximum(0.0, final_ffy), np.nan)
    ff_targets = np.where(
        np.isfinite(labeled_ff),
        labeled_ff,
        np.where(quarantined, np.nan, unlabeled_m),
    )
    chry_idx = np.flatnonzero(chry_mask_5k)
    ffy_branch_fit = BranchFitArrays(
        branch=BRANCH_PRENATAL_FFY,
        contigs=tuple(c_5k[int(i)] for i in chry_idx),
        starts=s_5k[chry_idx],
        ends=e_5k[chry_idx],
        masked=~informative_mask,
        pca_mean=ffy_weights,
        null_mean=ffy_null_mean,
        bio_dispersion=ffy_bio_disp,
        gc=cohort_gc[chry_idx] if cohort_gc is not None else None,
        mappability=(
            cohort_mappability[chry_idx] if cohort_mappability is not None else None
        ),
        ref_mean_mapq=np.full(n_chry_bins, -1.0, dtype=np.float32),
    )
    return _ChryFfyFit(
        is_male_arr=is_male_arr,
        quarantined=quarantined,
        ff_targets=ff_targets,
        ffy_slope=ffy_slope,
        ffy_std=ffy_std,
        yfrac_threshold=yfrac_threshold,
        poisson_model=poisson_model,
        ffy_branch_fit=ffy_branch_fit,
        final_ffy=final_ffy,
    )


def _select_ffa_pca_components(
    x_pca: NDArray[np.float64],
    sub_center: NDArray[np.float64],
    scores_pca: NDArray[np.float64],
    max_k: int = 50,
) -> int:
    """Prune autosomal PCA components via SVHT bulk-noise or Gavish-Donoho threshold."""
    n_rows, n_cols = x_pca.shape
    k_avail = int(scores_pca.shape[1])
    if k_avail == 0 or n_rows < 2 or n_cols < 1:
        return 0
    sv = np.linalg.norm(scores_pca, axis=0)
    total_ss = float(np.sum(np.square(x_pca - sub_center)))
    r_rem = max(0, min(n_rows - 1, n_cols) - k_avail)
    if r_rem > 0:
        rem_ss = max(0.0, total_ss - float(np.sum(np.square(sv))))
        dof_rem = max(n_rows * n_cols - k_avail * (n_rows + n_cols - k_avail), 1)
        sigma_hat = math.sqrt(rem_ss / dof_rem)
        sv_thresh = sigma_hat * (math.sqrt(n_rows) + math.sqrt(n_cols))
    elif k_avail >= 3:
        beta = min(n_rows, n_cols) / max(n_rows, n_cols)
        omega = 0.56 * beta**3 - 0.95 * beta**2 + 1.82 * beta + 1.43
        sv_thresh = omega * float(np.median(sv))
    else:
        return min(max_k, k_avail)
    n_sig = int(np.count_nonzero(sv > max(sv_thresh, 1e-12)))
    return min(max_k, k_avail, max(n_sig, min(5, k_avail)))


def _project_scores_huber(
    x_rows: NDArray[np.float64],
    center: NDArray[np.float64],
    rot: NDArray[np.float64],
    *,
    threads: int = 1,
) -> NDArray[np.float64]:
    """Project centered 100 kb autosomal log2 profiles onto PCA axes using Huber regression."""
    centered = x_rows - center
    n_rows = int(x_rows.shape[0])
    k = int(rot.shape[1])
    if k == 0 or n_rows == 0:
        return np.zeros((n_rows, k), dtype=np.float64)
    if x_rows.shape[1] > k:
        rot_t = rot.T
        out = np.empty((n_rows, k), dtype=np.float64)
        if threads > 1 and n_rows >= 4:
            with ThreadPoolExecutor(max_workers=min(threads, n_rows)) as pool:
                for i, row in enumerate(
                    pool.map(
                        lambda c: project_huber_pca_wave(
                            c, rot_t, alpha=1e-4, clip=None
                        )[0],
                        centered,
                    )
                ):
                    out[i] = row
        else:
            for i in range(n_rows):
                out[i], _ = project_huber_pca_wave(
                    centered[i], rot_t, alpha=1e-4, clip=None
                )
        return out
    return centered @ rot


def _fit_ffa_pca_subspace(
    x_fit: NDArray[np.float64],
    n_feat: int,
    seed: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Fit and SVHT-prune autosomal PCA subspace returning (center, rotation)."""
    scores_fit, center, rot = pca_irlba_numpy(x_fit, n_components=n_feat, seed=seed)
    k_keep = _select_ffa_pca_components(x_fit, center, scores_fit, max_k=n_feat)
    return center, rot[:, :k_keep]


def _fit_scaled_pca_ensemble(
    s_train: NDArray[np.float64],
    y_train: NDArray[np.float64],
    *,
    seed: int,
    compute_oof: bool,
) -> tuple[NDArray[np.float64], float, float]:
    """Fit logit ensemble on globally scaled PC scores, preserving singular-value hierarchy."""
    s_mean = np.mean(s_train, axis=0)
    s_centered = s_train - s_mean
    s_global = max(float(np.sqrt(np.mean(np.var(s_centered, axis=0)))), 1e-12)
    ens_fit = fit_logit_linear_ensemble(
        s_centered / s_global,
        y_train,
        standardize=False,
        l1_ratios=(0.1, 0.5),
        seed=seed,
        compute_oof=compute_oof,
    )
    w_out = ens_fit.weights / s_global
    b_out = float(ens_fit.intercept - float(np.dot(s_mean / s_global, ens_fit.weights)))
    return w_out, b_out, float(ens_fit.oof_rmse)


def _fit_auto_ffa_stage(
    cohort_5k: Cohort,
    chry_fit: _ChryFfyFit,
    cohort_gc: NDArray[np.floating] | None,
    cohort_mappability: NDArray[np.floating] | None,
    cohort_n_mask: NDArray[np.bool_] | None,
    min_mappability: float,
    prenatal_bin_size: int,
    roles: _ContigRoles,
    seed: int,
    *,
    cohort_gc_q: NDArray[np.float32] | None = None,
    threads: int = 1,
) -> _AutoFfaFit:
    """Fit 100 kb autosomal PCA + logit-link FFA ensemble and forward FFX baseline."""
    n_samples = int(cohort_5k.counts.shape[1])
    c_5k, s_5k, e_5k = list(cohort_5k.contigs), cohort_5k.starts, cohort_5k.ends
    is_male_arr = chry_fit.is_male_arr
    quarantined = chry_fit.quarantined
    ff_targets = chry_fit.ff_targets

    cohort_100k = rebin_cohort(cohort_5k, prenatal_bin_size)
    c_100k = list(cohort_100k.contigs)
    s_100k, e_100k = cohort_100k.starts, cohort_100k.ends
    auto_m_100k, chrx_m_100k, _ = resolve_contig_masks(
        c_100k,
        autosomes=roles[0],
        sex_contigs=roles[1],
        sex_signal_contig=roles[2],
    )
    usable_100k, gc_100k, gc_q_100k, map_100k = coarsen_covariates_to_100k(
        c_100k,
        s_100k,
        e_100k,
        src_contigs=c_5k,
        src_starts=s_5k,
        src_ends=e_5k,
        gc=cohort_gc,
        gc_quantiles=cohort_gc_q,
        mappability=cohort_mappability,
        n_mask=cohort_n_mask,
        min_mappability=min_mappability,
    )
    if n_samples >= 2:
        all_zero = np.all(
            np.asarray(cohort_100k.counts, dtype=np.float64) == 0.0, axis=1
        )
        if np.any(all_zero) and np.any(usable_100k & ~all_zero):
            usable_100k = usable_100k & ~all_zero

    expected_100k, rx_100k = fit_100k_exogenous_expected(
        cohort_100k.counts,
        usable_100k,
        c_100k,
        gc_100k,
        gc_q_100k,
        map_100k,
        starts_100k=s_100k,
        ends_100k=e_100k,
        bin_size=prenatal_bin_size,
        min_mappability=min_mappability,
        autosomes=roles[0],
        sex_contigs=roles[1],
        sex_signal_contig=roles[2],
    )
    full_log2_100k, _ = compute_100k_profiles(
        cohort_100k.counts,
        c_100k,
        s_100k,
        e_100k,
        prenatal_bin_size,
        auto_m_100k,
        chrx_m_100k,
        usable_100k,
        expected_100k=expected_100k,
    )
    log2_ratios_100k = full_log2_100k[:, auto_m_100k]
    del full_log2_100k

    n_auto_100k = int(np.count_nonzero(auto_m_100k))
    clean_rows = (
        ~quarantined if np.any(~quarantined) else np.ones(n_samples, dtype=np.bool_)
    )
    finite_ratios = np.isfinite(log2_ratios_100k)
    clean_finite = finite_ratios[clean_rows]
    clean_counts = np.sum(clean_finite, axis=0)
    auto_masked = (clean_counts / max(1, clean_finite.shape[0])) < 0.99
    if np.all(auto_masked):
        auto_masked[:] = False

    clean_sums = np.sum(
        np.where(clean_finite, log2_ratios_100k[clean_rows], 0.0), axis=0
    )
    mean_features = np.divide(
        clean_sums,
        clean_counts,
        out=np.zeros(n_auto_100k, dtype=np.float64),
        where=clean_counts > 0,
    )
    x_autosomal = np.where(
        finite_ratios, log2_ratios_100k, mean_features[np.newaxis, :]
    )
    del log2_ratios_100k, finite_ratios

    unmasked_cols = ~auto_masked
    n_unmasked = int(np.count_nonzero(unmasked_cols))
    x_sub = x_autosomal[:, unmasked_cols]
    del x_autosomal
    pca_rows = (
        clean_rows
        if int(np.count_nonzero(clean_rows)) >= 2
        else np.ones(n_samples, dtype=np.bool_)
    )
    x_pca = x_sub[pca_rows]
    n_feat = min(50, max(1, int(np.count_nonzero(pca_rows)) - 1), max(1, n_unmasked))
    has_pca_var = n_unmasked > 0 and float(np.var(x_pca)) >= 1e-12
    pca_center = np.zeros(n_auto_100k, dtype=np.float64)
    sub_center: NDArray[np.float64] | None = None
    sub_rot = np.zeros((n_unmasked, n_feat), dtype=np.float64)
    pca_rotation = np.zeros((n_auto_100k, n_feat), dtype=np.float64)
    if has_pca_var:
        sub_center, sub_rot = _fit_ffa_pca_subspace(x_pca, n_feat, seed)
        pca_center[unmasked_cols] = sub_center
        pca_rotation = np.zeros((n_auto_100k, sub_rot.shape[1]), dtype=np.float64)
        pca_rotation[unmasked_cols, :] = sub_rot
    elif n_unmasked > 0:
        sub_center = np.mean(x_pca, axis=0)
        pca_center[unmasked_cols] = sub_center

    ffa_valid = (~quarantined) & np.isfinite(ff_targets)
    ffa_oof_r2: float = 0.0
    ffa_oof_resid: NDArray[np.float64] | None = None
    if int(np.count_nonzero(ffa_valid)) >= 3:
        v_idx = np.flatnonzero(ffa_valid)
        y_cv = np.clip(ff_targets[v_idx], 0.005, 0.85)
        run_outer_cv = has_pca_var and float(np.ptp(y_cv)) >= 1e-4
        s_valid = (
            _project_scores_huber(x_sub[v_idx], sub_center, sub_rot, threads=threads)
            if (has_pca_var and sub_center is not None)
            else np.zeros((v_idx.size, sub_rot.shape[1]), dtype=np.float64)
        )
        w_ens, b_ens, sigma_ffa = _fit_scaled_pca_ensemble(
            s_valid,
            ff_targets[v_idx],
            seed=seed,
            compute_oof=not run_outer_cv,
        )
        if run_outer_cv:
            oof_p = np.empty(v_idx.size, dtype=np.float64)
            kf = KFold(n_splits=min(5, v_idx.size), shuffle=True, random_state=seed)
            for tr_r, va_r in kf.split(v_idx):
                tr_a, va_a = v_idx[tr_r], v_idx[va_r]
                p_m = pca_rows.copy()
                p_m[va_a] = False
                if not np.any(p_m):
                    p_m[tr_a] = True
                f_k = min(n_feat, max(1, int(np.count_nonzero(p_m)) - 1), n_unmasked)
                fc, fr = _fit_ffa_pca_subspace(x_sub[p_m], f_k, seed)
                s_tr = _project_scores_huber(x_sub[tr_a], fc, fr, threads=threads)
                s_va = _project_scores_huber(x_sub[va_a], fc, fr, threads=threads)
                fw, fb, _ = _fit_scaled_pca_ensemble(
                    s_tr,
                    ff_targets[tr_a],
                    seed=seed,
                    compute_oof=False,
                )
                oof_p[va_r] = scipy.special.expit(s_va @ fw + fb)
            ss_res = float(np.sum(np.square(oof_p - y_cv)))
            ss_tot = float(np.sum(np.square(y_cv - float(np.mean(y_cv)))))
            sigma_ffa = max(float(np.sqrt(ss_res / max(int(v_idx.size), 1))), 0.005)
            ffa_oof_r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else 0.0
            ffa_cal = fit_forward_ff_calibration(oof_p, y_cv, min_sigma=0.005)
            if (
                not np.any(np.abs(w_ens) > 1e-12)
                or ffa_oof_r2 < _MIN_FFA_OOF_R2
                or ffa_cal.slope < _MIN_FFA_CAL_SLOPE
            ):
                ffa_cal = ForwardFFCalibration(
                    float(scipy.special.expit(b_ens)),
                    0.0,
                    max(ffa_cal.sigma, float(sigma_ffa)),
                )
            else:
                ffa_oof_resid = np.full(n_samples, np.nan, dtype=np.float64)
                ffa_oof_resid[v_idx] = oof_p - (
                    ffa_cal.intercept + ffa_cal.slope * y_cv
                )
        else:
            ffa_cal = ForwardFFCalibration(
                float(scipy.special.expit(b_ens)), 0.0, max(float(sigma_ffa), 0.005)
            )
    else:
        w_ens = np.zeros(sub_rot.shape[1], dtype=np.float64)
        mean_ff = float(np.mean(ff_targets[ffa_valid])) if np.any(ffa_valid) else 0.05
        b_ens = float(scipy.special.logit(float(np.clip(mean_ff, 0.005, 0.5))))
        sigma_ffa = 0.25
        ffa_cal = ForwardFFCalibration(float(scipy.special.expit(b_ens)), 0.0, 0.25)

    f_rx = np.where(is_male_arr, ff_targets, 0.0)
    alpha_0, raw_alpha_1, sigma_x_sys = fit_forward_ffx_model(
        rx_100k, f_rx, (~quarantined) & np.isfinite(rx_100k) & np.isfinite(f_rx)
    )
    alpha_1 = float(raw_alpha_1) if raw_alpha_1 < -1e-6 else -0.5

    auto_idx = np.flatnonzero(auto_m_100k)
    auto_branch_fit = BranchFitArrays(
        branch=BRANCH_PRENATAL_AUTOSOMAL,
        contigs=tuple(c_100k[int(i)] for i in auto_idx),
        starts=s_100k[auto_idx],
        ends=e_100k[auto_idx],
        masked=auto_masked,
        pca_mean=pca_center,
        pca_loadings=np.asarray(pca_rotation, dtype=np.float32),
        null_mean=mean_features,
        ref_mean_mapq=np.full(n_auto_100k, -1.0, dtype=np.float32),
    )
    return _AutoFfaFit(
        olm_weights=[float(x) for x in w_ens],
        olm_bias=float(b_ens),
        ffa_std=float(sigma_ffa),
        alpha_0=float(alpha_0),
        alpha_1=alpha_1,
        sigma_x_sys=float(sigma_x_sys),
        auto_branch_fit=auto_branch_fit,
        ffa_oof_r2=ffa_oof_r2,
        ffa_cal_intercept=ffa_cal.intercept,
        ffa_cal_slope=ffa_cal.slope,
        ffa_cal_sigma=ffa_cal.sigma,
        rx_100k=np.asarray(rx_100k, dtype=np.float64),
        ffa_oof_resid=ffa_oof_resid,
    )


def _fit_frag_size_stage(
    cohort_5k: Cohort,
    chry_fit: _ChryFfyFit,
    seed: int,
    *,
    sample_tables: Cohort | Sequence[SampleBuffers | pa.Table] | None = None,
) -> _FragSizeFit:
    """Deconvolve fetal/maternal fragment-size densities and fit FF_size + Fisher band weights."""
    raw_metas = (
        [
            t.meta.fragmentomics
            if isinstance(t, SampleBuffers)
            else extract_sample_fragmentomics(decode_metadata(t.schema.metadata))
            for t in sample_tables
        ]
        if isinstance(sample_tables, Sequence)
        else [extract_sample_fragmentomics(m) for m in cohort_5k.sample_metadata]
    )
    frag_fit = fit_cohort_fragmentomics_model(
        raw_metas,
        chry_fit.is_male_arr,
        chry_fit.ff_targets,
        quarantined=chry_fit.quarantined,
        seed=seed,
    )
    band_w_list = mu_f_val = mu_m_val = None
    if frag_fit is not None:
        bw, mf, mm = compute_band_fisher_weights(
            frag_fit.p_fetal_density, frag_fit.p_maternal_density, f0=0.08
        )
        band_w_list = [float(x) for x in bw]
        mu_f_val, mu_m_val = float(mf), float(mm)
    return _FragSizeFit(
        frag_fit=frag_fit,
        band_fisher_weights=band_w_list,
        mu_fetal_w=mu_f_val,
        mu_maternal_w=mu_m_val,
    )


def _calibrate_standalone_dm(
    cohort: Cohort,
    entries: Sequence[SamplesheetEntry],
    auto_mask: NDArray[np.bool_],
    tracks: SampleTrackOverrides,
    min_mappability: float,
    ff_targets: NDArray[np.float64],
    threads: int,
) -> PrenatalDmCalibration:
    """Calibrate within-sample DM concentrations and 8-motif densities for standalone calls."""
    n_samples = int(cohort.counts.shape[1])
    usable = mask_covariates(
        auto_mask,
        gc=tracks.gc,
        mappability=tracks.mappability,
        n_mask=tracks.n_mask,
        min_mappability=min_mappability,
    )
    if n_samples >= 2:
        nz = np.zeros(int(cohort.counts.shape[0]), dtype=np.bool_)
        for j in range(n_samples):
            nz |= cohort.counts[:, j] != 0.0
        if np.any(usable & nz):
            usable &= nz
    order = tuple(dict.fromkeys(cohort.contigs))
    if len(cohort.in_memory_tables) == n_samples:
        return calibrate_prenatal_dm_from_samples(
            cohort.in_memory_tables,
            contig_order=order,
            contig_lengths=cohort.contig_lengths,
            target_bin_size=cohort.bin_size,
            usable_mask=usable,
            ff_targets=ff_targets,
        )
    paths = (
        cohort.paths
        if len(cohort.paths) == n_samples and all(p.is_file() for p in cohort.paths)
        else tuple(e.filepath for e in entries)
    )
    if len(paths) == n_samples and all(p.is_file() for p in paths):
        return stream_single_end_motif_blocks(
            paths,
            contig_order=order,
            contig_lengths=cohort.contig_lengths,
            target_bin_size=cohort.bin_size,
            usable_mask=usable,
            ff_targets=ff_targets,
            threads=threads,
        )
    return PrenatalDmCalibration()


def _estimate_sca_residual_corr_4x4(
    chry_fit: _ChryFfyFit,
    auto_fit: _AutoFfaFit,
    frag_stage: _FragSizeFit,
    labeled_ff: NDArray[np.float64] | None,
    *,
    min_pairs: int = 30,
) -> list[list[float]] | None:
    """Assemble (delta_x, ffy, ffa, ff_size) residuals and estimate shrunk 4x4 correlation."""
    n_samples = int(chry_fit.is_male_arr.size)
    if n_samples < min_pairs:
        return None
    clean = ~chry_fit.quarantined
    resid = np.full((n_samples, 4), np.nan, dtype=np.float64)
    if auto_fit.rx_100k is not None and auto_fit.rx_100k.size == n_samples:
        abs_a1 = max(abs(float(auto_fit.alpha_1)), 1e-6)
        dx = 0.5 * (auto_fit.rx_100k - float(auto_fit.alpha_0)) / abs_a1
        exp_dx = np.where(chry_fit.is_male_arr, -0.5 * chry_fit.ff_targets, 0.0)
        ok_dx = clean & np.isfinite(dx) & np.isfinite(exp_dx)
        resid[ok_dx, 0] = dx[ok_dx] - exp_dx[ok_dx]
    if (
        labeled_ff is not None
        and labeled_ff.size == n_samples
        and chry_fit.final_ffy is not None
        and chry_fit.final_ffy.size == n_samples
    ):
        ok_y = clean & chry_fit.is_male_arr & np.isfinite(labeled_ff)
        resid[ok_y, 1] = chry_fit.final_ffy[ok_y] - labeled_ff[ok_y]
    if auto_fit.ffa_oof_resid is not None and auto_fit.ffa_oof_resid.size == n_samples:
        resid[:, 2] = auto_fit.ffa_oof_resid
    if (
        frag_stage.frag_fit is not None
        and frag_stage.frag_fit.oof_residuals is not None
        and frag_stage.frag_fit.oof_residuals.size == n_samples
    ):
        resid[:, 3] = frag_stage.frag_fit.oof_residuals
    return estimate_shrunk_corr_4x4(resid, clean_mask=clean, min_pairs=min_pairs)


def _assemble_prenatal_metadata(
    chry_fit: _ChryFfyFit,
    auto_fit: _AutoFfaFit,
    frag_stage: _FragSizeFit,
    dm: PrenatalDmCalibration,
    prenatal_bin_size: int,
    *,
    labeled_ff: NDArray[np.float64] | None = None,
) -> PrenatalModelMetadata:
    """Assemble ``PrenatalModelMetadata`` from the fitted training stages."""
    frag_fit = frag_stage.frag_fit
    q_list = [int(x) for x in np.flatnonzero(chry_fit.quarantined)] or None
    sca_corr = _estimate_sca_residual_corr_4x4(
        chry_fit, auto_fit, frag_stage, labeled_ff
    )
    return PrenatalModelMetadata(
        prenatal_bin_size=prenatal_bin_size,
        yfrac_threshold=float(chry_fit.yfrac_threshold),
        ffy_slope=float(chry_fit.ffy_slope),
        olm_weights=auto_fit.olm_weights,
        olm_bias=auto_fit.olm_bias,
        female_chrx_ratio_mean=auto_fit.alpha_0,
        female_chrx_ratio_std=auto_fit.sigma_x_sys,
        alpha_1=auto_fit.alpha_1,
        ffy_std=float(chry_fit.ffy_std),
        ffa_std=auto_fit.ffa_std,
        ffa_logit_mode=True,
        p_fetal_density=frag_fit.p_fetal_density if frag_fit else None,
        p_maternal_density=frag_fit.p_maternal_density if frag_fit else None,
        ff_frag_weights=frag_fit.ff_frag_weights if frag_fit else None,
        ff_frag_bias=frag_fit.ff_frag_bias if frag_fit else None,
        ff_frag_feature_mean=frag_fit.ff_frag_feature_mean if frag_fit else None,
        ff_frag_feature_scale=frag_fit.ff_frag_feature_scale if frag_fit else None,
        ff_size_std=float(frag_fit.ff_size_std) if frag_fit else 0.018,
        msy_bg_rate=float(chry_fit.poisson_model.pooled_bg_rate),
        clean_msy_bins=[int(x) for x in chry_fit.poisson_model.clean_bin_indices],
        quarantined_samples=q_list,
        band_fisher_weights=frag_stage.band_fisher_weights,
        mu_fetal_w=frag_stage.mu_fetal_w,
        mu_maternal_w=frag_stage.mu_maternal_w,
        ffa_oof_r2=auto_fit.ffa_oof_r2,
        alpha_dm_frag=float(dm.alpha_dm_frag),
        alpha_dm_motif=float(dm.alpha_dm_motif),
        p_fetal_motif_8=list(dm.p_fetal_motif_8) if dm.p_fetal_motif_8 else None,
        p_maternal_motif_8=(
            list(dm.p_maternal_motif_8) if dm.p_maternal_motif_8 else None
        ),
        ffa_cal_intercept=float(auto_fit.ffa_cal_intercept),
        ffa_cal_slope=float(auto_fit.ffa_cal_slope),
        ffa_cal_sigma=float(auto_fit.ffa_cal_sigma),
        ff_size_cal_intercept=(
            float(frag_fit.ff_size_cal_intercept) if frag_fit else 0.0
        ),
        ff_size_cal_slope=(float(frag_fit.ff_size_cal_slope) if frag_fit else 0.0),
        ff_size_cal_sigma=(float(frag_fit.ff_size_cal_sigma) if frag_fit else 0.08),
        sca_corr_4x4=sca_corr,
    )
