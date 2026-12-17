"""Prenatal model training, inference, and 4D ray SCA classification."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import replace
from typing import Final, Literal, overload

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import scipy.special
from numpy.typing import NDArray

from ccnv.features.binning import align_sample_to_grid_indices
from ccnv.features.cohort import Cohort, validate_cohort
from ccnv.features.cohort_prenatal import PrenatalDmCalibration
from ccnv.features.fragmentomics import resolve_fisher_moment_weights
from ccnv.features.normalization import (
    apply_lower_tail_deviance_floor,
    estimate_adjacent_dispersion_tau,
    shrink_kish_kappa,
)
from ccnv.features.prenatal_chrx import fit_100k_exogenous_expected
from ccnv.features.prenatal_grid import (
    PreparedMSYSample,
    SampleTrackOverrides,
    _project_100k_auto_features,
    coarsen_covariates_to_100k,
    col_f64,
    col_i64,
    compute_5k_msy_exposure,
    compute_100k_profiles,
    prepare_5k_msy_sample,
    resolve_chry_anchor_ff,
    resolve_contig_masks,
    sample_grid,
)
from ccnv.features.prenatal_origin import (
    _collapse_hist_to_24_bands,
    _dm_logpmf,
    _to_simplex,
)
from ccnv.features.prenatal_train import (
    _assemble_prenatal_metadata,
    _calibrate_standalone_dm,
    _fit_auto_ffa_stage,
    _fit_chry_ffy_stage,
    _fit_frag_size_stage,
)
from ccnv.features.rebinning import rebin_sample_buffers
from ccnv.features.sex import SexLabel, par_xtr_mask
from ccnv.models import (
    BRANCH_FEMALE_SEX,
    BRANCH_PRENATAL_AUTOSOMAL,
    BRANCH_PRENATAL_FFY,
    DEFAULT_MIN_MAPPABILITY,
    NUM_FRAG_BANDS,
    NUM_MOTIF_GROUPS,
    ActiveFFSource,
    BinResult,
    BranchFitArrays,
    FetalFractionResult,
    FetalSex,
    InvalidInputError,
    PredictError,
    PrenatalModelMetadata,
    SampleBuffers,
    SamplesheetEntry,
    SCAResult,
    decode_dictionary_contigs,
)
from ccnv.stats.fragmentomics import FRAG_NUM_BINS, predict_ff_fragmentomics
from ccnv.stats.neighbors import (
    LN2_SQ,
    exact_poisson_log2_jensen_bias,
    exact_poisson_log_variance,
)
from ccnv.stats.prenatal_math import (
    PoissonFFYModel,
    effective_ffa_sigma,
    evaluate_poisson_msy_ffy,
)
from ccnv.stats.prenatal_sca import (
    classify_sca_ray_4d,
    classify_twin_pregnancy,
    fuse_active_fetal_fraction_student_t4,
)

_REQUIRED_CHRY_REF_COLUMNS: Final[frozenset[str]] = frozenset(
    ("branch", "contig", "start", "end", "masked", "gc", "mappability", "pca_mean")
)
_REQUIRED_REF_COLUMNS: Final[frozenset[str]] = _REQUIRED_CHRY_REF_COLUMNS | frozenset(
    ("pca_loadings", "null_mean")
)
_BASE_SCA_PRIORS: Final[dict[str, float]] = dict.fromkeys(
    ("XX", "XY", "XO", "XXX", "XXY", "XYY"), 1e-6
)
_FEMALE_SCA_PRIORS: Final = _BASE_SCA_PRIORS | {
    "XX": 0.90,
    "XO": 0.0499985,
    "XXX": 0.0499985,
}
_MALE_SCA_PRIORS: Final = _BASE_SCA_PRIORS | {
    "XY": 0.90,
    "XXY": 0.0499985,
    "XYY": 0.0499985,
}

__all__ = ["fit_prenatal_models", "normalize_prenatal_chry", "predict_prenatal"]


def _check_ref_cols(table: pa.Table, required: frozenset[str]) -> None:
    missing = sorted(required - set(table.column_names))
    if missing:
        raise PredictError(
            f"reference table is missing required columns: {', '.join(missing)}"
        )


def _sca_channels(
    fetal_sex: FetalSex,
    ffy: float | None,
    ffy_se: float | None,
    chrx_ratio: float,
    meta: PrenatalModelMetadata,
    ff_size: float | None,
) -> tuple[float, float, float, float, float]:
    """Compute (delta_x, sigma_x, sigma_y, sigma_ffa, sigma_size) for 4D SCA and twin rays."""
    mu_xf = float(meta.female_chrx_ratio_mean)
    std_xf = max(float(meta.female_chrx_ratio_std), 1e-4)
    abs_a1 = max(abs(float(meta.alpha_1)), 1e-6)
    se_y = float(ffy_se) if (fetal_sex == "M" and ffy_se is not None) else 0.0
    has_alt = ff_size is not None or (fetal_sex == "M" and ffy is not None)
    return (
        float(0.5 * (float(chrx_ratio) - mu_xf) / abs_a1),
        max(0.5 * std_xf / abs_a1, 0.005),
        max(math.hypot(se_y, float(meta.ffy_std)), 0.005),
        effective_ffa_sigma(
            float(meta.ffa_std),
            meta.olm_weights,
            has_alt_ff=has_alt,
            ffa_oof_r2=meta.ffa_oof_r2,
        ),
        max(float(meta.ff_size_std), 0.005),
    )


def _evaluate_sca_and_active_ff(
    fetal_sex: FetalSex,
    ffy: float | None,
    ffy_se: float | None,
    ffx: float,
    ffa: float | None,
    chrx_ratio: float,
    meta: PrenatalModelMetadata,
    *,
    ff_size: float | None = None,
    chrx_dm_log_bf: float | None = None,
    channels: tuple[float, float, float, float, float] | None = None,
) -> tuple[SCAResult, float, float, ActiveFFSource]:
    """Evaluate 4D ray SCA classification and Student-t4 fused active FF."""
    delta_x, sigma_x, sigma_y, sigma_ffa, sigma_size = (
        channels
        if channels is not None
        else _sca_channels(fetal_sex, ffy, ffy_se, chrx_ratio, meta, ff_size)
    )
    f_y = float(ffy) if (fetal_sex == "M" and ffy is not None) else 0.0
    cls_res = classify_sca_ray_4d(
        delta_x=delta_x,
        sigma_x=sigma_x,
        ffy=float(ffy) if (fetal_sex == "M" and ffy is not None) else None,
        sigma_ffy=sigma_y,
        ffa=ffa,
        sigma_ffa=sigma_ffa,
        ff_size=ff_size,
        sigma_size=sigma_size,
        chrx_dm_log_bf=chrx_dm_log_bf,
        clinical_priors=_FEMALE_SCA_PRIORS if fetal_sex == "F" else _MALE_SCA_PRIORS,
    )
    mu_xf = float(meta.female_chrx_ratio_mean)
    std_xf = max(float(meta.female_chrx_ratio_std), 1e-4)
    sca = SCAResult(
        call=cls_res.call,
        is_aneuploid=cls_res.call not in ("XX", "XY"),
        confidence=float(np.clip(cls_res.posterior, 0.5, 1.0)),
        chrx_zscore=float((chrx_ratio - mu_xf) / std_xf),
        ff_delta=float(ffx - f_y) if fetal_sex == "M" else None,
    )
    return sca, cls_res.active_ff, cls_res.active_ff_se, cls_res.active_ff_source


def _resolve_msy(
    sample: SampleBuffers,
    rt: pa.Table,
    pm: PrenatalModelMetadata,
    prepared: PreparedMSYSample | None,
) -> PreparedMSYSample | None:
    req_clean = (
        None if pm.clean_msy_bins is None else tuple(int(x) for x in pm.clean_msy_bins)
    )
    if (
        prepared is not None
        and prepared.sample is sample
        and prepared.reference_table is rt
        and prepared.clean_msy_bins == req_clean
    ):
        return prepared
    ffy_ref = rt.filter(pc.equal(rt.column("branch"), BRANCH_PRENATAL_FFY))
    return (
        prepare_5k_msy_sample(sample, rt, ffy_ref, pm.clean_msy_bins)
        if ffy_ref.num_rows > 0
        else None
    )


def _prepare_prenatal_msy(
    sample: SampleBuffers,
    reference_table: pa.Table,
    prenatal_meta: PrenatalModelMetadata,
) -> PreparedMSYSample | None:
    """Prepare 5 kb MSY sample alignment once for shared prenatal inference and chrY normalization."""
    if not (_REQUIRED_CHRY_REF_COLUMNS <= set(reference_table.column_names)):
        return None
    return _resolve_msy(sample, reference_table, prenatal_meta, None)


def _opt_arr_eq(a: NDArray[np.generic] | None, b: NDArray[np.generic] | None) -> bool:
    if a is None or b is None:
        return a is b
    if np.issubdtype(a.dtype, np.floating) and np.issubdtype(b.dtype, np.floating):
        return bool(np.array_equal(a, b, equal_nan=True))
    return bool(np.array_equal(a, b))


def _ensure_msy_exposure(
    msy: PreparedMSYSample,
    reference_table: pa.Table,
    overrides: SampleTrackOverrides,
    min_mappability: float,
) -> tuple[NDArray[np.float64], int]:
    """Compute or reuse cached 5 kb diploid-equivalent MSY exposure on ``msy``."""
    min_map_f = float(min_mappability)
    cached_in = msy.exposure_inputs
    cache_valid = (
        msy.chry_exposure is not None
        and cached_in is not None
        and cached_in[0] == min_map_f
        and _opt_arr_eq(cached_in[1], overrides.gc)
        and _opt_arr_eq(cached_in[2], overrides.mappability)
        and _opt_arr_eq(cached_in[3], overrides.n_mask)
    )
    if not cache_valid or msy.chry_exposure is None:
        msy.chry_exposure, msy.n_auto_usable = compute_5k_msy_exposure(
            msy.sample,
            msy.sample_5k,
            reference_table,
            msy.ffy_ref,
            msy.ffy_bin_size,
            msy.ffy_align,
            msy.roles,
            overrides,
            min_mappability,
        )
        msy.exposure_inputs = (
            min_map_f,
            None if overrides.gc is None else overrides.gc.copy(),
            None if overrides.mappability is None else overrides.mappability.copy(),
            None if overrides.n_mask is None else overrides.n_mask.copy(),
        )
    return msy.chry_exposure, msy.n_auto_usable


def _dm_channel_log_bf(
    k_vec: NDArray[np.float64],
    p_fetal: NDArray[np.float64],
    p_maternal: NDArray[np.float64],
    phi_xo: float,
    phi_mat: float,
    alpha: float,
) -> float | None:
    if float(np.sum(k_vec)) < 50.0:
        return None
    a_val = max(float(alpha), 1.0)
    return float(
        _dm_logpmf(k_vec, a_val * (phi_xo * p_fetal + (1.0 - phi_xo) * p_maternal))
        - _dm_logpmf(k_vec, a_val * (phi_mat * p_fetal + (1.0 - phi_mat) * p_maternal))
    )


def _chrx_nonpar_usable_mask(
    bufs: SampleBuffers,
    rt: pa.Table,
    roles: tuple[tuple[str, ...] | None, tuple[str, ...] | None, str | None],
    overrides: SampleTrackOverrides,
    min_mappability: float,
) -> NDArray[np.bool_]:
    s_contigs, s_starts, s_ends = sample_grid(bufs.meta)
    _, chrx_m, _ = resolve_contig_masks(
        s_contigs, autosomes=roles[0], sex_contigs=roles[1], sex_signal_contig=roles[2]
    )
    if not np.any(chrx_m):
        return chrx_m
    c_arr = np.asarray(s_contigs, dtype=object)
    usable = np.zeros(bufs.num_rows, dtype=np.bool_)
    for cname in dict.fromkeys(c_arr[chrx_m].tolist()):
        on_c = chrx_m & (c_arr == cname)
        c_len = int(bufs.meta.contig_lengths.get(str(cname), int(np.max(s_ends[on_c]))))
        usable |= par_xtr_mask(on_c, s_starts, s_ends, c_len, contig_name=str(cname))
    fem_ref = rt.filter(pc.equal(rt.column("branch"), BRANCH_FEMALE_SEX))
    if fem_ref.num_rows > 0:
        align = align_sample_to_grid_indices(
            bufs.meta,
            decode_dictionary_contigs(fem_ref.column("contig")),
            col_i64(fem_ref, "start"),
            col_i64(fem_ref, "end"),
            allow_alias=True,
        )
        hit = align >= 0
        if np.any(hit):
            unmasked = ~np.asarray(
                fem_ref.column("masked").to_numpy(zero_copy_only=False), dtype=np.bool_
            )
            ref_ok = np.zeros(bufs.num_rows, dtype=np.bool_)
            ref_ok[align[hit & unmasked]] = True
            usable &= ref_ok
    if overrides.n_mask is not None and overrides.n_mask.size == bufs.num_rows:
        usable &= ~np.asarray(overrides.n_mask, dtype=np.bool_)
    if (
        overrides.mappability is not None
        and overrides.mappability.size == bufs.num_rows
    ):
        m_f64 = np.asarray(overrides.mappability, dtype=np.float64)
        usable &= np.isfinite(m_f64) & (m_f64 >= float(min_mappability))
    return usable


def _compute_chrx_dm_log_bf(
    bufs: SampleBuffers,
    rt: pa.Table,
    pm: PrenatalModelMetadata,
    roles: tuple[tuple[str, ...] | None, tuple[str, ...] | None, str | None],
    overrides: SampleTrackOverrides,
    min_mappability: float,
    ffa: float,
    ff_size: float | None,
) -> float | None:
    """Compute calibrated chrX DM log-BF comparing fetal 45,X vs matching-depth maternal 45,X."""
    has_size = ff_size is not None and math.isfinite(ff_size)
    auto_ests: list[float] = []
    auto_ses: list[float] = []
    if has_size and ff_size is not None:
        auto_ests.append(float(ff_size))
        auto_ses.append(max(float(pm.ff_size_std), 0.005))
    if math.isfinite(ffa):
        sig_ffa = effective_ffa_sigma(
            float(pm.ffa_std),
            pm.olm_weights,
            has_alt_ff=has_size,
            ffa_oof_r2=pm.ffa_oof_r2,
        )
        if not has_size or sig_ffa < 0.25:
            auto_ests.append(float(ffa))
            auto_ses.append(sig_ffa)
    f_auto, _ = fuse_active_fetal_fraction_student_t4(auto_ests, auto_ses)
    if not math.isfinite(f_auto) or f_auto < 0.005:
        return None
    f_auto = min(f_auto, 0.99)
    m_mat = min(1.0, f_auto / max(1.0 - f_auto, 1e-6))
    phi_xo = float(np.clip(f_auto / max(2.0 - f_auto, 1e-6), 1e-6, 1.0 - 1e-6))
    phi_mat = float(
        np.clip(
            (2.0 * f_auto) / max((2.0 - m_mat) * (1.0 - f_auto) + 2.0 * f_auto, 1e-6),
            1e-6,
            1.0 - 1e-6,
        )
    )
    frag_meta = bufs.meta.fragmentomics
    bands, motifs = bufs.frag_bands, bufs.motif_groups
    chrx_mask = (
        _chrx_nonpar_usable_mask(bufs, rt, roles, overrides, min_mappability)
        if (bands is not None or motifs is not None)
        else np.zeros(bufs.num_rows, dtype=np.bool_)
    )
    has_bins = bool(np.any(chrx_mask))

    dm_24: float | None = None
    if (
        pm.p_fetal_density is not None
        and pm.p_maternal_density is not None
        and len(pm.p_fetal_density) in (NUM_FRAG_BANDS, FRAG_NUM_BINS)
        and len(pm.p_maternal_density) in (NUM_FRAG_BANDS, FRAG_NUM_BINS)
    ):
        shift = float(frag_meta.sizing_shift_bp) if frag_meta is not None else 0.0
        p_f24 = _to_simplex(pm.p_fetal_density, NUM_FRAG_BANDS, sizing_shift_bp=shift)
        p_m24 = _to_simplex(
            pm.p_maternal_density, NUM_FRAG_BANDS, sizing_shift_bp=shift
        )
        k_24 = (
            np.sum(bands[chrx_mask], axis=0, dtype=np.float64)
            if (bands is not None and has_bins)
            else None
        )
        if (
            (k_24 is None or float(np.sum(k_24)) < 50.0)
            and frag_meta is not None
            and frag_meta.paired_end
        ):
            hx = np.asarray(frag_meta.hist_chrx, dtype=np.float64).ravel()
            k_24 = (
                _collapse_hist_to_24_bands(hx)
                if hx.size == FRAG_NUM_BINS
                else (hx if hx.size == NUM_FRAG_BANDS else None)
            )
        if (
            p_f24 is not None
            and p_m24 is not None
            and k_24 is not None
            and k_24.size == NUM_FRAG_BANDS
        ):
            dm_24 = _dm_channel_log_bf(
                k_24, p_f24, p_m24, phi_xo, phi_mat, pm.alpha_dm_frag
            )

    dm_8: float | None = None
    if (
        motifs is not None
        and has_bins
        and pm.p_fetal_motif_8 is not None
        and pm.p_maternal_motif_8 is not None
        and len(pm.p_fetal_motif_8) == NUM_MOTIF_GROUPS
        and len(pm.p_maternal_motif_8) == NUM_MOTIF_GROUPS
    ):
        k_8 = np.sum(motifs[chrx_mask], axis=0, dtype=np.float64)
        p_f8 = _to_simplex(pm.p_fetal_motif_8, NUM_MOTIF_GROUPS)
        p_m8 = _to_simplex(pm.p_maternal_motif_8, NUM_MOTIF_GROUPS)
        if k_8.size == NUM_MOTIF_GROUPS and p_f8 is not None and p_m8 is not None:
            dm_8 = _dm_channel_log_bf(
                k_8, p_f8, p_m8, phi_xo, phi_mat, pm.alpha_dm_motif
            )

    if dm_24 is not None and dm_8 is not None:
        return float(dm_24 + 0.5 * dm_8)
    return dm_24 if dm_24 is not None else dm_8


def _compute_effective_ff(
    active_ff: float, bufs: SampleBuffers, meta: PrenatalModelMetadata
) -> float:
    """Compute Fisher-weighted effective fetal fraction when paired-end band weights apply."""
    mu_f, mu_m = resolve_fisher_moment_weights(bufs, meta)
    if mu_f == 1.0 and mu_m == 1.0:
        return float(active_ff)
    f_val = float(np.clip(active_ff, 0.0, 1.0))
    denom = f_val * mu_f + (1.0 - f_val) * mu_m
    return float(f_val * mu_f / denom) if denom > 0.0 else float(active_ff)


@overload
def fit_prenatal_models(
    sample_tables: Cohort | Sequence[SampleBuffers | pa.Table],
    entries: Sequence[SamplesheetEntry],
    *,
    prenatal_bin_size: int = ...,
    cohort_gc: NDArray[np.floating] | None = ...,
    cohort_gc_q: NDArray[np.float32] | None = ...,
    cohort_mappability: NDArray[np.floating] | None = ...,
    cohort_n_mask: NDArray[np.bool_] | None = ...,
    min_mappability: float = ...,
    autosomes: Sequence[str] | None = ...,
    sex_contigs: Sequence[str] | None = ...,
    sex_signal_contig: str | None = ...,
    seed: int = ...,
    calibrate_dm: bool = ...,
    threads: int = ...,
    return_ff_targets: Literal[False] = False,
) -> tuple[
    PrenatalModelMetadata, tuple[BranchFitArrays, ...], tuple[SexLabel, ...]
]: ...


@overload
def fit_prenatal_models(
    sample_tables: Cohort | Sequence[SampleBuffers | pa.Table],
    entries: Sequence[SamplesheetEntry],
    *,
    prenatal_bin_size: int = ...,
    cohort_gc: NDArray[np.floating] | None = ...,
    cohort_gc_q: NDArray[np.float32] | None = ...,
    cohort_mappability: NDArray[np.floating] | None = ...,
    cohort_n_mask: NDArray[np.bool_] | None = ...,
    min_mappability: float = ...,
    autosomes: Sequence[str] | None = ...,
    sex_contigs: Sequence[str] | None = ...,
    sex_signal_contig: str | None = ...,
    seed: int = ...,
    calibrate_dm: bool = ...,
    threads: int = ...,
    return_ff_targets: Literal[True],
) -> tuple[
    PrenatalModelMetadata,
    tuple[BranchFitArrays, ...],
    tuple[SexLabel, ...],
    NDArray[np.float64],
]: ...


def fit_prenatal_models(
    sample_tables: Cohort | Sequence[SampleBuffers | pa.Table],
    entries: Sequence[SamplesheetEntry],
    *,
    prenatal_bin_size: int = 100_000,
    cohort_gc: NDArray[np.floating] | None = None,
    cohort_gc_q: NDArray[np.float32] | None = None,
    cohort_mappability: NDArray[np.floating] | None = None,
    cohort_n_mask: NDArray[np.bool_] | None = None,
    min_mappability: float = DEFAULT_MIN_MAPPABILITY,
    autosomes: Sequence[str] | None = None,
    sex_contigs: Sequence[str] | None = None,
    sex_signal_contig: str | None = None,
    seed: int = 42,
    calibrate_dm: bool = True,
    threads: int = 1,
    return_ff_targets: bool = False,
) -> (
    tuple[PrenatalModelMetadata, tuple[BranchFitArrays, ...], tuple[SexLabel, ...]]
    | tuple[
        PrenatalModelMetadata,
        tuple[BranchFitArrays, ...],
        tuple[SexLabel, ...],
        NDArray[np.float64],
    ]
):
    """Fit FFY, FFA, FFX, fragmentomic, and optional DM models across a prenatal cohort (optionally returning ff_targets)."""
    cohort_5k = (
        sample_tables
        if isinstance(sample_tables, Cohort)
        else (validate_cohort(sample_tables) if sample_tables else None)
    )
    if cohort_5k is None or int(cohort_5k.counts.shape[1]) == 0:
        raise InvalidInputError("sample_tables must contain at least one sample table")
    n_samples = int(cohort_5k.counts.shape[1])
    if len(entries) != n_samples:
        raise InvalidInputError(
            f"sample_tables ({n_samples}) != entries ({len(entries)})"
        )
    if prenatal_bin_size <= 0:
        raise InvalidInputError("prenatal_bin_size must be a positive integer")

    c_5k = list(cohort_5k.contigs)
    s_5k, e_5k, counts_5k = cohort_5k.starts, cohort_5k.ends, cohort_5k.counts
    roles = (
        tuple(autosomes) if autosomes is not None else None,
        tuple(sex_contigs) if sex_contigs is not None else None,
        sex_signal_contig,
    )
    auto_mask_5k, _, chry_mask_5k = resolve_contig_masks(
        c_5k, autosomes=roles[0], sex_contigs=roles[1], sex_signal_contig=roles[2]
    )
    labeled_ff = np.array(
        [
            float(e.ff) if (e.ff is not None and math.isfinite(e.ff)) else np.nan
            for e in entries
        ],
        dtype=np.float64,
    )
    tracks = SampleTrackOverrides(
        cohort_gc, cohort_gc_q, cohort_mappability, cohort_n_mask
    )
    chry_fit = _fit_chry_ffy_stage(
        counts_5k,
        (c_5k, s_5k, e_5k, cohort_5k.bin_size),
        tracks,
        min_mappability,
        auto_mask_5k,
        chry_mask_5k,
        entries,
        labeled_ff,
    )
    auto_fit = _fit_auto_ffa_stage(
        cohort_5k,
        chry_fit,
        cohort_gc,
        cohort_mappability,
        cohort_n_mask,
        min_mappability,
        prenatal_bin_size,
        roles,
        seed,
        cohort_gc_q=cohort_gc_q,
    )
    frag_stage = _fit_frag_size_stage(
        cohort_5k, chry_fit, seed, sample_tables=sample_tables
    )
    dm = (
        _calibrate_standalone_dm(
            cohort_5k,
            entries,
            auto_mask_5k,
            tracks,
            min_mappability,
            chry_fit.ff_targets,
            threads,
        )
        if calibrate_dm
        else PrenatalDmCalibration()
    )
    prenatal_meta = _assemble_prenatal_metadata(
        chry_fit, auto_fit, frag_stage, dm, prenatal_bin_size
    )
    sex_labels: tuple[SexLabel, ...] = tuple(
        "male" if m else "female" for m in chry_fit.is_male_arr.tolist()
    )
    branch_fits = (auto_fit.auto_branch_fit, chry_fit.ffy_branch_fit)
    if return_ff_targets:
        return prenatal_meta, branch_fits, sex_labels, chry_fit.ff_targets
    return prenatal_meta, branch_fits, sex_labels


def predict_prenatal(
    sample: SampleBuffers,
    reference_table: pa.Table,
    prenatal_meta: PrenatalModelMetadata,
    *,
    min_ff_warning: float = 0.04,
    sample_gc_override: NDArray[np.floating] | None = None,
    sample_gc_q_override: NDArray[np.float32] | None = None,
    sample_mappability_override: NDArray[np.floating] | None = None,
    sample_n_mask_override: NDArray[np.bool_] | None = None,
    min_mappability: float = DEFAULT_MIN_MAPPABILITY,
    twins: bool = False,
    prepared_msy: PreparedMSYSample | None = None,
) -> FetalFractionResult:
    """Predict fetal sex, FFY, FFA, FFX, FF_size, SCA/twin status, and active fetal fraction."""
    pm, rt = prenatal_meta, reference_table
    _check_ref_cols(rt, _REQUIRED_REF_COLUMNS)

    branch_col = rt.column("branch")
    auto_ref = rt.filter(pc.equal(branch_col, BRANCH_PRENATAL_AUTOSOMAL))
    if auto_ref.num_rows == 0:
        raise PredictError(
            f"reference table is missing '{BRANCH_PRENATAL_AUTOSOMAL}' branch"
        )
    msy = _resolve_msy(sample, rt, pm, prepared_msy)
    if msy is None:
        raise PredictError(f"reference table is missing '{BRANCH_PRENATAL_FFY}' branch")
    bufs, bufs_5k, roles = msy.sample, msy.sample_5k, msy.roles
    sample_chry_c, clean_idx = msy.sample_chry_counts, msy.clean_idx
    counts_5k = np.asarray(bufs_5k.count, dtype=np.float64)
    hit_y = msy.ffy_align >= 0
    chry_reads = float(
        np.sum(sample_chry_c[clean_idx] if clean_idx.size else sample_chry_c)
    )
    chry_score = chry_reads / max(float(np.sum(counts_5k)), 1.0)
    fetal_sex: FetalSex = "M" if chry_score >= pm.yfrac_threshold else "F"

    ffy: float | None = None
    ffy_se: float | None = None
    ovr = SampleTrackOverrides(
        sample_gc_override,
        sample_gc_q_override,
        sample_mappability_override,
        sample_n_mask_override,
    )
    if fetal_sex == "M" and np.any(hit_y):
        chry_exp, _ = _ensure_msy_exposure(msy, rt, ovr, min_mappability)
        ref_w = col_f64(msy.ffy_ref, "pca_mean")
        lam_bg = ref_w[clean_idx] if clean_idx.size else np.empty(0, dtype=np.float64)
        p_model = PoissonFFYModel(
            clean_idx, lam_bg, pm.ffy_slope, float(pm.msy_bg_rate or 0.0)
        )
        ffy_raw, ffy_se_val = evaluate_poisson_msy_ffy(sample_chry_c, chry_exp, p_model)
        ffy, ffy_se = max(0.0, float(ffy_raw)), float(ffy_se_val)

    p_bin = pm.prenatal_bin_size
    bufs_100k = (
        bufs if bufs.meta.bin_size == p_bin else rebin_sample_buffers(bufs, p_bin)
    )
    counts_100k = np.asarray(bufs_100k.count, dtype=np.float64)[:, None]
    g_100k = sample_grid(bufs_100k.meta)
    auto_m, chrx_m, _ = resolve_contig_masks(
        g_100k[0], autosomes=roles[0], sex_contigs=roles[1], sex_signal_contig=roles[2]
    )
    usable_100k, gc_100k, gc_q_100k, map_100k = coarsen_covariates_to_100k(
        *g_100k,
        reference_table=rt,
        sample_meta=bufs.meta,
        overrides=ovr,
        min_mappability=min_mappability,
        sex_contigs=roles[1],
        sex_signal_contig=roles[2],
    )
    expected_100k, rx_100k = fit_100k_exogenous_expected(
        counts_100k,
        usable_100k,
        g_100k[0],
        gc_100k,
        gc_q_100k,
        map_100k,
        starts_100k=g_100k[1],
        ends_100k=g_100k[2],
        bin_size=p_bin,
        min_mappability=min_mappability,
        autosomes=roles[0],
        sex_contigs=roles[1],
        sex_signal_contig=roles[2],
    )
    full_log2, chrx_arr = compute_100k_profiles(
        counts_100k,
        *g_100k,
        p_bin,
        auto_m,
        chrx_m,
        usable_100k,
        expected_100k=expected_100k,
    )
    chrx_ratio = (
        float(rx_100k[0])
        if rx_100k.size > 0 and math.isfinite(float(rx_100k[0]))
        else float(chrx_arr[0])
    )
    feat = _project_100k_auto_features(
        auto_ref, full_log2, *g_100k, len(pm.olm_weights)
    )
    raw_ffa = float(np.dot(feat, np.asarray(pm.olm_weights))) + pm.olm_bias
    ffa = (
        float(scipy.special.expit(raw_ffa))
        if pm.ffa_logit_mode
        else float(np.clip(raw_ffa, 0.0, 1.0))
    )
    ffx = float((chrx_ratio - pm.female_chrx_ratio_mean) / pm.alpha_1)
    frag_meta = bufs.meta.fragmentomics
    ff_size: float | None = None
    if frag_meta is not None:
        ff_size = predict_ff_fragmentomics(
            frag_meta.hist_autosomal,
            frag_meta.end_motif_counts,
            paired_end=frag_meta.paired_end,
            sizing_shift_bp=frag_meta.sizing_shift_bp,
            helical_10bp_amp=frag_meta.helical_10bp_amplitude,
            motif_mds=frag_meta.motif_diversity_score,
            p_fetal_density=pm.p_fetal_density,
            p_maternal_density=pm.p_maternal_density,
            ff_frag_weights=pm.ff_frag_weights,
            ff_frag_bias=pm.ff_frag_bias or 0.0,
            ff_frag_feature_mean=pm.ff_frag_feature_mean,
            ff_frag_feature_scale=pm.ff_frag_feature_scale,
        )
    chrx_dm_log_bf = _compute_chrx_dm_log_bf(
        bufs, rt, pm, roles, ovr, min_mappability, ffa, ff_size
    )

    ch = _sca_channels(fetal_sex, ffy, ffy_se, chrx_ratio, pm, ff_size)
    sca_res, active_ff, active_ff_se, active_ff_source = _evaluate_sca_and_active_ff(
        fetal_sex,
        ffy,
        ffy_se,
        ffx,
        ffa,
        chrx_ratio,
        pm,
        ff_size=ff_size,
        chrx_dm_log_bf=chrx_dm_log_bf,
        channels=ch,
    )
    delta_x_val, sigma_x_val, sigma_y_val, sigma_ffa_val, sigma_size_val = ch
    olm_norm = (
        float(np.linalg.norm(np.asarray(pm.olm_weights, dtype=np.float64)))
        if pm.olm_weights
        else 0.0
    )
    twin_cls = classify_twin_pregnancy(
        fetal_sex=fetal_sex,
        chry_score=chry_score,
        yfrac_threshold=pm.yfrac_threshold,
        ffy=ffy,
        sigma_ffy=sigma_y_val,
        delta_x=delta_x_val,
        sigma_x=sigma_x_val,
        ffa=ffa,
        sigma_ffa=sigma_ffa_val,
        ff_size=ff_size,
        sigma_size=sigma_size_val,
        active_ff=active_ff,
        active_ff_se=active_ff_se,
        active_ff_source=active_ff_source,
        twins=twins,
        olm_norm=olm_norm,
    )
    if twin_cls.gestation == "twin" and twin_cls.fetal_sexes == ("F", "M"):
        sca_2d, _, _, _ = _evaluate_sca_and_active_ff(
            "M",
            float(ffy or 0.0),
            ffy_se,
            ffx,
            None,
            chrx_ratio,
            pm,
            chrx_dm_log_bf=chrx_dm_log_bf,
        )
        sca_res = replace(
            sca_res,
            call=sca_2d.call,
            is_aneuploid=sca_2d.is_aneuploid,
            confidence=sca_2d.confidence,
        )
    low_ff_warning = bool(twin_cls.active_ff < min_ff_warning)
    warnings_list: list[str] = []
    if low_ff_warning:
        warnings_list.append(
            f"fetal fraction below warning threshold ({min_ff_warning:.2f})"
        )
    if sca_res.is_aneuploid:
        warnings_list.append(f"sex chromosome aneuploidy detected: {sca_res.call}")
    if not twins and twin_cls.twin.twin_probability > 0.80:
        warnings_list.append("suspected_twin_discordance")

    return FetalFractionResult(
        fetal_sex=fetal_sex,
        active_ff=twin_cls.active_ff,
        active_ff_source=twin_cls.active_ff_source,
        ffy=ffy,
        ffx=ffx,
        ffa=ffa,
        chrx_ratio=chrx_ratio,
        chry_score=chry_score,
        yfrac_threshold=pm.yfrac_threshold,
        sca=sca_res,
        ff_size=ff_size,
        low_ff_warning=low_ff_warning,
        warnings=tuple(warnings_list),
        active_ff_se=twin_cls.active_ff_se,
        effective_ff=_compute_effective_ff(twin_cls.active_ff, bufs, pm),
        gestation=twin_cls.gestation,
        fetal_sexes=twin_cls.fetal_sexes,
        male_ff=twin_cls.male_ff,
        female_ff=twin_cls.female_ff,
        twin_confidence=twin_cls.twin_confidence,
        twin=twin_cls.twin,
    )


def normalize_prenatal_chry(
    sample: SampleBuffers,
    reference_table: pa.Table,
    prenatal_meta: PrenatalModelMetadata,
    prenatal_result: FetalFractionResult,
    *,
    sample_gc_override: NDArray[np.floating] | None = None,
    sample_mappability_override: NDArray[np.floating] | None = None,
    sample_n_mask_override: NDArray[np.bool_] | None = None,
    min_mappability: float = DEFAULT_MIN_MAPPABILITY,
    prepared_msy: PreparedMSYSample | None = None,
) -> BinResult | None:
    """Normalize 5 kb clean MSY chrY bins against the FF-calibrated 1-copy Poisson baseline."""
    if prenatal_result.fetal_sex != "M":
        return None
    pm, rt = prenatal_meta, reference_table
    _check_ref_cols(rt, _REQUIRED_CHRY_REF_COLUMNS)

    msy = _resolve_msy(sample, rt, pm, prepared_msy)
    if msy is None or msy.ffy_ref.num_rows == 0 or not np.any(msy.ffy_align >= 0):
        return None
    ffy_ref, n_y, hit_y = msy.ffy_ref, msy.ffy_ref.num_rows, msy.ffy_align >= 0

    bufs_5k = msy.sample_5k
    sample_chry_c = msy.sample_chry_counts
    ovr = SampleTrackOverrides(
        sample_gc_override, None, sample_mappability_override, sample_n_mask_override
    )
    e_b, n_auto_usable = _ensure_msy_exposure(msy, rt, ovr, min_mappability)
    clean_mask = np.zeros(n_y, dtype=np.bool_)
    clean_mask[msy.clean_idx] = True

    usable = (
        clean_mask
        & ~msy.ref_ffy_masked
        & hit_y
        & np.isfinite(e_b)
        & (e_b > 0.0)
        & np.isfinite(sample_chry_c)
        & (sample_chry_c >= 0.0)
    )
    ratios, zscores = (np.full(n_y, np.nan, dtype=np.float64) for _ in range(2))
    weights, expected_out, bg_out = (np.zeros(n_y, dtype=np.float64) for _ in range(3))
    ref_sizes = np.zeros(n_y, dtype=np.int64)
    baseline_log2_var = 0.0

    u_idx = np.flatnonzero(usable)
    if u_idx.size > 0:
        c_u, u_sample_idx, e_u = sample_chry_c[u_idx], msy.ffy_align[u_idx], e_b[u_idx]
        eta_u = (
            np.exp2(
                np.where(
                    np.isfinite(nm := col_f64(ffy_ref, "null_mean")[u_idx]), nm, 0.0
                )
            )
            if "null_mean" in ffy_ref.column_names
            else np.ones(u_idx.size, dtype=np.float64)
        )
        kappa_cal = max(float(pm.ffy_slope), 1e-6)
        raw_bg_u = np.maximum(col_f64(ffy_ref, "pca_mean")[u_idx], 0.0)
        f_anchor, se_anchor = resolve_chry_anchor_ff(
            c_u, e_u, raw_bg_u, eta_u, kappa_cal, pm, prenatal_result
        )
        sigma_f = math.sqrt(
            se_anchor**2
            + (max(f_anchor, 0.02) * min(float(pm.ffy_std) / 0.10, 0.12)) ** 2
        )
        baseline_log2_var = (sigma_f / (max(f_anchor, 0.02) * math.log(2.0))) ** 2

        bg_counts_u = e_u * raw_bg_u
        lam_u = bg_counts_u + e_u * eta_u * (0.5 * f_anchor / kappa_cal)
        r_u = np.log2((c_u + 0.5) / (lam_u + 0.5)) - exact_poisson_log2_jensen_bias(
            lam_u
        )

        kap_sub = (
            np.asarray(bufs_5k.kappa_frag, dtype=np.float64)[u_sample_idx]
            if bufs_5k.kappa_frag is not None
            else None
        )
        kap_u = shrink_kish_kappa(c_u, kap_sub)
        shot_var_u = kap_u * exact_poisson_log_variance(lam_u) / LN2_SQ
        bd = (
            col_f64(ffy_ref, "bio_dispersion")[u_idx]
            if "bio_dispersion" in ffy_ref.column_names
            else np.zeros(u_idx.size, dtype=np.float64)
        )
        bio_var_u = np.where(np.isfinite(bd) & (bd > 0.0), bd, 0.0) / LN2_SQ
        sig0_sq_u = np.maximum(shot_var_u + bio_var_u, 1e-12)
        c_str = np.asarray(msy.ffy_contigs, dtype=str)[u_idx]
        tau_y = estimate_adjacent_dispersion_tau(
            u_idx, c_str, r_u, sig0_sq_u, tau_min=1.0, tau_max=2.5
        )
        sig_u = apply_lower_tail_deviance_floor(
            c_u, lam_u, r_u, kap_u, shot_var_u, bio_var_u, tau_y
        )
        ratios[u_idx], zscores[u_idx] = r_u, r_u / sig_u
        weights[u_idx], expected_out[u_idx] = 1.0 / np.square(sig_u), lam_u
        bg_out[u_idx] = bg_counts_u
        ref_sizes[u_idx] = max(n_auto_usable, int(u_idx.size))

    return BinResult(
        branch=BRANCH_PRENATAL_FFY,
        contigs=msy.ffy_contigs,
        starts=msy.ffy_starts,
        ends=msy.ffy_ends,
        ratios=ratios,
        zscores=zscores,
        weights=weights,
        reference_sizes=ref_sizes,
        masked=~usable,
        counts=sample_chry_c,
        expected_counts=expected_out,
        background_counts=bg_out,
        baseline_log2_var=baseline_log2_var,
    )
