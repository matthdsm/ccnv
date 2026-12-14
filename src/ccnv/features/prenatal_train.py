"""Training stages for prenatal FFY, autosomal FFA, forward FFX, and fragment-size models."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pyarrow as pa
import scipy.special
from numpy.typing import NDArray
from sklearn.model_selection import KFold

from ccnv.features.cohort import Cohort, rebin_cohort
from ccnv.features.fragmentomics import (
    CohortFragmentomicsFit,
    extract_sample_fragmentomics,
    fit_cohort_fragmentomics_model,
)
from ccnv.features.prenatal_chrx import build_100k_chrx_usable_mask_from_cohort
from ccnv.features.prenatal_grid import (
    _build_cohort_5k_msy_exposure,
    _ContigRoles,
    _TrackOverrides,
    compute_100k_profiles,
    estimate_msy_bio_dispersion,
    resolve_contig_masks,
    shrink_msy_bin_yield,
)
from ccnv.models import (
    BRANCH_PRENATAL_AUTOSOMAL,
    BRANCH_PRENATAL_FFY,
    BranchFitArrays,
    SampleBuffers,
    SamplesheetEntry,
    decode_metadata,
)
from ccnv.stats.fragmentomics import compute_band_fisher_weights
from ccnv.stats.pca import pca_irlba_numpy
from ccnv.stats.prenatal_math import (
    PoissonFFYModel,
    evaluate_poisson_msy_ffy,
    fit_forward_ffx_model,
    fit_msy_sex_mixture,
    fit_poisson_msy_ffy,
)
from ccnv.stats.regression import fit_logit_linear_ensemble

__all__ = [
    "_AutoFfaFit",
    "_ChryFfyFit",
    "_FragSizeFit",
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


@dataclass(frozen=True, slots=True)
class _FragSizeFit:
    """Outputs of the fragment-size deconvolution and Fisher band-weight stage."""

    frag_fit: CohortFragmentomicsFit | None
    band_fisher_weights: list[float] | None
    mu_fetal_w: float | None
    mu_maternal_w: float | None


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
    tracks: _TrackOverrides,
    min_mappability: float,
    auto_mask_5k: NDArray[np.bool_],
    chry_mask_5k: NDArray[np.bool_],
    entries: Sequence[SamplesheetEntry],
    labeled_ff: NDArray[np.float64],
) -> _ChryFfyFit:
    """Fit 5 kb MSY sex mixture, palindrome-pruned Poisson FFY model, and prenatal_ffy branch."""
    c_5k, s_5k, e_5k, _ = grid_5k
    cohort_gc, cohort_mappability, _ = tracks
    n_samples = int(counts_5k.shape[1])
    n_chry_bins = int(np.count_nonzero(chry_mask_5k))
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
        quarantined = (
            (sex_mix.p_male > 0.02) & (sex_mix.p_male < 0.98)
            if sex_mix.bimodal
            else np.zeros(n_samples, dtype=np.bool_)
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
            yfrac_threshold = 0.5 * float(np.min(y_m)) if y_m.size else 0.005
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
        quarantined, np.nan, np.where(np.isfinite(labeled_ff), labeled_ff, unlabeled_m)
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
    )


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
    x_u_100k = build_100k_chrx_usable_mask_from_cohort(
        c_5k,
        s_5k,
        e_5k,
        cohort_gc,
        cohort_mappability,
        cohort_n_mask,
        c_100k,
        s_100k,
        e_100k,
        min_mappability=min_mappability,
    )
    full_log2_100k, chrx_ratios = compute_100k_profiles(
        cohort_100k.counts,
        c_100k,
        s_100k,
        e_100k,
        prenatal_bin_size,
        auto_m_100k,
        chrx_m_100k,
        x_u_100k,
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
    scores = np.zeros((n_samples, n_feat), dtype=np.float64)
    pca_rotation = np.zeros((n_auto_100k, n_feat), dtype=np.float64)
    if has_pca_var:
        _, sub_center, sub_rot = pca_irlba_numpy(x_pca, n_components=n_feat, seed=seed)
        scores = (x_sub - sub_center) @ sub_rot
        pca_center[unmasked_cols] = sub_center
        pca_rotation = np.zeros((n_auto_100k, sub_rot.shape[1]), dtype=np.float64)
        pca_rotation[unmasked_cols, :] = sub_rot
    elif n_unmasked > 0:
        pca_center[unmasked_cols] = np.mean(x_pca, axis=0)

    ffa_valid = (~quarantined) & np.isfinite(ff_targets)
    if int(np.count_nonzero(ffa_valid)) >= 3:
        v_idx = np.flatnonzero(ffa_valid)
        y_cv = np.clip(ff_targets[v_idx], 0.005, 0.85)
        run_outer_cv = has_pca_var and float(np.ptp(y_cv)) >= 1e-4
        ens_fit = fit_logit_linear_ensemble(
            scores[v_idx],
            ff_targets[v_idx],
            l1_ratios=(0.1, 0.5),
            seed=seed,
            compute_oof=not run_outer_cv,
        )
        w_ens, b_ens, sigma_ffa = ens_fit.weights, ens_fit.intercept, ens_fit.oof_rmse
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
                _, fc, fr = pca_irlba_numpy(x_sub[p_m], n_components=f_k, seed=seed)
                s_tr, s_va = (x_sub[tr_a] - fc) @ fr, (x_sub[va_a] - fc) @ fr
                ffit = fit_logit_linear_ensemble(
                    s_tr,
                    ff_targets[tr_a],
                    l1_ratios=(0.1, 0.5),
                    seed=seed,
                    compute_oof=False,
                )
                oof_p[va_r] = scipy.special.expit(s_va @ ffit.weights + ffit.intercept)
            sigma_ffa = max(float(np.sqrt(np.mean(np.square(oof_p - y_cv)))), 0.005)
    else:
        w_ens = np.zeros(scores.shape[1], dtype=np.float64)
        mean_ff = float(np.mean(ff_targets[ffa_valid])) if np.any(ffa_valid) else 0.05
        b_ens = float(scipy.special.logit(float(np.clip(mean_ff, 0.005, 0.5))))
        sigma_ffa = 0.25

    f_rx = np.where(is_male_arr, ff_targets, 0.0)
    alpha_0, raw_alpha_1, sigma_x_sys = fit_forward_ffx_model(
        chrx_ratios, f_rx, (~quarantined) & np.isfinite(chrx_ratios) & np.isfinite(f_rx)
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
    )
    return _AutoFfaFit(
        olm_weights=[float(x) for x in w_ens],
        olm_bias=float(b_ens),
        ffa_std=float(sigma_ffa),
        alpha_0=float(alpha_0),
        alpha_1=alpha_1,
        sigma_x_sys=float(sigma_x_sys),
        auto_branch_fit=auto_branch_fit,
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
