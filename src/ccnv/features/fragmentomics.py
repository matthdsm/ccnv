"""Feature transformation kernels for cell-free DNA fragmentomic signals."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Final

import numpy as np
import pyarrow as pa
import scipy.special
from numpy.typing import NDArray
from sklearn.model_selection import KFold

from ccnv.models import (
    FRAGMENTOMICS_METADATA_KEY,
    FragmentomicsMetadata,
    PredictError,
    PrenatalModelMetadata,
    ReferenceMetadata,
    SampleBuffers,
    SchemaError,
    decode_metadata,
)
from ccnv.stats.fragmentomics import (
    FRAG_NUM_BINS,
    align_histogram,
    build_fragmentomic_feature_vector,
    compute_band_fisher_weights,
    deconvolve_fetal_maternal_densities,
    evaluate_band_weighted_counts,
    fit_ff_fragmentomics_ensemble,
    predict_ff_fragmentomics,
)
from ccnv.stats.prenatal_math import (
    ForwardFFCalibration,
    fit_forward_ff_calibration,
)
from ccnv.stats.regression import fit_logit_linear_ensemble

_MIN_ENSEMBLE_SAMPLES: Final[int] = 30

__all__ = [
    "CohortFragmentomicsFit",
    "apply_prenatal_fisher_weighting",
    "extract_sample_fragmentomics",
    "fit_cohort_fragmentomics_model",
    "has_paired_fragmentomics",
    "resolve_fisher_moment_weights",
    "resolve_fragmentomics_compatibility",
]


@dataclass(frozen=True, slots=True)
class CohortFragmentomicsFit:
    """Fitted cohort fetal/maternal fragment densities and FF_size logit ensemble."""

    p_fetal_density: list[float]
    p_maternal_density: list[float]
    ff_frag_weights: list[float] | None
    ff_frag_bias: float | None
    ff_frag_feature_mean: list[float] | None
    ff_frag_feature_scale: list[float] | None
    ff_size_std: float
    ff_size_cal_intercept: float = 0.0
    ff_size_cal_slope: float = 1.0
    ff_size_cal_sigma: float = 0.08
    oof_residuals: NDArray[np.float64] | None = None


def extract_sample_fragmentomics(
    metadata: Mapping[str, object] | Mapping[bytes, bytes] | None,
) -> FragmentomicsMetadata | None:
    """Parse validated FragmentomicsMetadata from decoded or Arrow schema metadata."""
    if not metadata:
        return None
    if FRAGMENTOMICS_METADATA_KEY in metadata:
        raw_bytes = {
            k: v
            for k, v in metadata.items()
            if isinstance(k, bytes) and isinstance(v, bytes)
        }
        val: object = decode_metadata(raw_bytes).get("fragmentomics")
    else:
        val = metadata.get("fragmentomics")
    if val is None:
        return None
    if isinstance(val, FragmentomicsMetadata):
        return val
    if not isinstance(val, Mapping):
        raise SchemaError("ccnv.fragmentomics metadata must be a mapping")
    return FragmentomicsMetadata.from_dict({str(k): v for k, v in val.items()})


def _extract_35_features(
    metas: Sequence[FragmentomicsMetadata],
    auto_aligned: NDArray[np.float64],
    indices: NDArray[np.intp],
    p_maternal: NDArray[np.float64],
) -> NDArray[np.float64]:
    x_mat = np.zeros((int(indices.size), 35), dtype=np.float64)
    for row_i, sample_i in enumerate(indices):
        meta = metas[int(sample_i)]
        x_mat[row_i] = build_fragmentomic_feature_vector(
            auto_aligned[int(sample_i)],
            meta.end_motif_counts,
            sizing_shift_bp=0.0,
            helical_10bp_amp=meta.helical_10bp_amplitude,
            motif_mds=meta.motif_diversity_score,
            reference_maternal_571=p_maternal,
        )
    return x_mat


def fit_cohort_fragmentomics_model(
    frag_metas: Sequence[FragmentomicsMetadata | None],
    is_male_arr: NDArray[np.bool_],
    ff_targets: NDArray[np.floating],
    *,
    quarantined: NDArray[np.bool_] | None = None,
    seed: int = 42,
) -> CohortFragmentomicsFit | None:
    """Deconvolve cohort fragment length densities and fit FF_size regularized ensemble."""
    n_samples = len(frag_metas)
    if n_samples == 0:
        return None

    male_mask = np.asarray(is_male_arr, dtype=np.bool_)
    targets = np.asarray(ff_targets, dtype=np.float64)
    clean_mask = (
        ~np.asarray(quarantined, dtype=np.bool_)
        if quarantined is not None
        else np.ones(n_samples, dtype=np.bool_)
    )
    clean_idx = np.flatnonzero(clean_mask)
    if clean_idx.size == 0:
        return None

    clean_metas: list[FragmentomicsMetadata] = []
    for idx in clean_idx:
        meta = frag_metas[int(idx)]
        if meta is None or not meta.paired_end:
            return None
        clean_metas.append(meta)

    n_clean = len(clean_metas)
    auto_aligned = np.zeros((n_clean, FRAG_NUM_BINS), dtype=np.float64)
    chry_aligned = np.zeros((n_clean, FRAG_NUM_BINS), dtype=np.float64)
    for i, meta in enumerate(clean_metas):
        auto_aligned[i] = align_histogram(
            np.asarray(meta.hist_autosomal, dtype=np.float64),
            meta.sizing_shift_bp,
        )
        chry_aligned[i] = align_histogram(
            np.asarray(meta.hist_chry, dtype=np.float64),
            meta.sizing_shift_bp,
        )

    targets_clean = targets[clean_idx]
    male_clean = male_mask[clean_idx]
    p_fetal, p_maternal = deconvolve_fetal_maternal_densities(
        auto_aligned,
        chry_aligned,
        targets_clean,
        male_clean,
    )

    v_idx = np.flatnonzero(np.isfinite(targets_clean))
    p_fet_list = [float(x) for x in p_fetal]
    p_mat_list = [float(x) for x in p_maternal]
    if v_idx.size < _MIN_ENSEMBLE_SAMPLES:
        return CohortFragmentomicsFit(
            p_fetal_density=p_fet_list,
            p_maternal_density=p_mat_list,
            ff_frag_weights=None,
            ff_frag_bias=None,
            ff_frag_feature_mean=None,
            ff_frag_feature_scale=None,
            ff_size_std=0.018,
            ff_size_cal_intercept=0.0,
            ff_size_cal_slope=1.0,
            ff_size_cal_sigma=0.08,
        )

    x_finite = _extract_35_features(clean_metas, auto_aligned, v_idx, p_maternal)
    ens = fit_ff_fragmentomics_ensemble(
        x_finite,
        targets_clean[v_idx],
        seed=seed,
        compute_oof=False,
    )

    y_cv = np.clip(targets_clean[v_idx], 0.005, 0.85)
    oof_pred = np.empty(v_idx.size, dtype=np.float64)
    kf = KFold(n_splits=min(5, int(v_idx.size)), shuffle=True, random_state=seed)
    ridge_alphas = np.logspace(-2, 4, 20)
    enet_alphas = np.logspace(-3, 2, 20)
    for tr_r, va_r in kf.split(v_idx):
        tr_a, va_a = v_idx[tr_r], v_idx[va_r]
        deconv_mask = np.ones(n_clean, dtype=np.bool_)
        deconv_mask[va_a] = False
        pf_fold, pm_fold = deconvolve_fetal_maternal_densities(
            auto_aligned[deconv_mask],
            chry_aligned[deconv_mask],
            targets_clean[deconv_mask],
            male_clean[deconv_mask],
        )
        x_tr_fold = _extract_35_features(clean_metas, auto_aligned, tr_a, pm_fold)
        fold_ens = fit_logit_linear_ensemble(
            x_tr_fold,
            targets_clean[tr_a],
            standardize=True,
            l1_ratios=(0.1, 0.5, 0.9),
            ridge_alphas=ridge_alphas,
            enet_alphas=enet_alphas,
            seed=seed,
            max_iter=2000,
            compute_oof=False,
        )
        tr_fallback = float(np.mean(y_cv[tr_r]))
        for local_pos, sample_i in enumerate(va_a):
            meta = clean_metas[int(sample_i)]
            pred = predict_ff_fragmentomics(
                auto_aligned[int(sample_i)],
                meta.end_motif_counts,
                paired_end=True,
                sizing_shift_bp=0.0,
                helical_10bp_amp=meta.helical_10bp_amplitude,
                motif_mds=meta.motif_diversity_score,
                p_fetal_density=pf_fold,
                p_maternal_density=pm_fold,
                ff_frag_weights=fold_ens.weights,
                ff_frag_bias=fold_ens.intercept,
                ff_frag_feature_mean=fold_ens.feat_mean,
                ff_frag_feature_scale=fold_ens.feat_std,
            )
            oof_pred[va_r[local_pos]] = tr_fallback if pred is None else float(pred)

    ff_size_std = max(float(np.sqrt(np.mean(np.square(oof_pred - y_cv)))), 0.015)
    cal = fit_forward_ff_calibration(oof_pred, y_cv, min_sigma=0.005)
    oof_resid_full: NDArray[np.float64] | None = None
    if not np.any(np.abs(ens.weights) > 1e-12):
        cal = ForwardFFCalibration(
            float(np.clip(scipy.special.expit(ens.intercept), 0.005, 0.50)),
            0.0,
            cal.sigma,
        )
    elif cal.slope > 0.0:
        oof_resid_full = np.full(n_samples, np.nan, dtype=np.float64)
        oof_resid_full[clean_idx[v_idx]] = oof_pred - (cal.intercept + cal.slope * y_cv)
    return CohortFragmentomicsFit(
        p_fetal_density=p_fet_list,
        p_maternal_density=p_mat_list,
        ff_frag_weights=[float(x) for x in ens.weights],
        ff_frag_bias=float(ens.intercept),
        ff_frag_feature_mean=[float(x) for x in ens.feat_mean],
        ff_frag_feature_scale=[float(x) for x in ens.feat_std],
        ff_size_std=ff_size_std,
        ff_size_cal_intercept=cal.intercept,
        ff_size_cal_slope=cal.slope,
        ff_size_cal_sigma=cal.sigma,
        oof_residuals=oof_resid_full,
    )


def apply_prenatal_fisher_weighting(
    sample: SampleBuffers,
    prenatal_meta: PrenatalModelMetadata | None,
) -> SampleBuffers:
    """Evaluate 24-band Fisher-optimal weighted coverage and attach per-bin Kish factor."""
    bufs = SampleBuffers.coerce(sample)
    if (
        prenatal_meta is None
        or prenatal_meta.band_fisher_weights is None
        or bufs.num_rows == 0
        or bufs.frag_bands is None
        or not np.any(bufs.paired_count > 0)
    ):
        return bufs

    mean_mapq = bufs.mean_mapq
    if mean_mapq is None:
        mean_mapq = np.full(bufs.num_rows, -1.0, dtype=np.float32)
        if bufs.mapq_sum is not None:
            mq = np.asarray(bufs.mapq_sum, dtype=np.float64)
            if float(np.sum(np.where(np.isfinite(mq) & (mq > 0.0), mq, 0.0))) > 0.0:
                raw_cnt = np.asarray(bufs.count, dtype=np.float64)
                pos = (
                    np.isfinite(raw_cnt)
                    & (raw_cnt > 0.0)
                    & np.isfinite(mq)
                    & (mq >= 0.0)
                )
                mean_mapq = np.where(
                    pos, mq / np.where(pos, raw_cnt, 1.0), -1.0
                ).astype(np.float32)

    w_24 = np.asarray(prenatal_meta.band_fisher_weights, dtype=np.float64)
    w_counts, kappa = evaluate_band_weighted_counts(
        bufs.frag_bands, bufs.count, bufs.paired_count, w_24
    )
    return replace(bufs, count=w_counts, kappa_frag=kappa, mean_mapq=mean_mapq)


def resolve_fisher_moment_weights(
    sample: SampleBuffers,
    prenatal_meta: PrenatalModelMetadata | None,
) -> tuple[float, float]:
    """Resolve (mu_fetal_w, mu_maternal_w) matching apply_prenatal_fisher_weighting eligibility."""
    bufs = SampleBuffers.coerce(sample)
    if (
        prenatal_meta is None
        or prenatal_meta.band_fisher_weights is None
        or bufs.num_rows == 0
        or bufs.frag_bands is None
        or not np.any(bufs.paired_count > 0)
    ):
        return 1.0, 1.0
    if prenatal_meta.mu_fetal_w is not None and prenatal_meta.mu_maternal_w is not None:
        return (
            max(float(prenatal_meta.mu_fetal_w), 1e-6),
            max(float(prenatal_meta.mu_maternal_w), 1e-6),
        )
    p_fet = prenatal_meta.p_fetal_density
    p_mat = prenatal_meta.p_maternal_density
    if (
        p_fet is not None
        and p_mat is not None
        and len(p_fet) == FRAG_NUM_BINS == len(p_mat)
    ):
        _, mf, mm = compute_band_fisher_weights(p_fet, p_mat)
        return max(float(mf), 1e-6), max(float(mm), 1e-6)
    return 1.0, 1.0


def has_paired_fragmentomics(sample: SampleBuffers) -> bool:
    """Return whether a sample sketch carries paired-end fragmentomic observations."""
    bufs = SampleBuffers.coerce(sample)
    if bufs.meta.fragmentomics is not None:
        return bool(bufs.meta.fragmentomics.paired_end)
    return bufs.frag_bands is not None and (
        bool(np.any(bufs.paired_count > 0)) or bool(np.any(bufs.frag_bands > 0))
    )


def resolve_fragmentomics_compatibility(
    sample: SampleBuffers,
    reference: ReferenceMetadata | pa.Table,
) -> bool:
    """Validate sample vs reference fragmentomic correction settings."""
    bufs = SampleBuffers.coerce(sample)
    sample_has_frag = has_paired_fragmentomics(bufs)

    ref_meta = (
        reference
        if isinstance(reference, ReferenceMetadata)
        else ReferenceMetadata.from_table(reference)
    )
    if ref_meta.flat:
        return sample_has_frag
    if ref_meta.fragmentomics_corrected != sample_has_frag:
        raise PredictError(
            f"sample fragmentomics ({'paired-end' if sample_has_frag else 'single-end'}) "
            f"does not match cohort reference fragmentomics_corrected="
            f"{ref_meta.fragmentomics_corrected}; "
            "use matching library types or rebuild the reference"
        )
    return ref_meta.fragmentomics_corrected
