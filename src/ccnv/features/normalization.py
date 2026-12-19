"""Zero-inclusive per-branch sample normalization, PCA projection, and variance synthesis."""

from __future__ import annotations

import logging
from dataclasses import dataclass, fields
from typing import Final, Literal, overload

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from numpy.typing import NDArray

from ccnv.features.binning import align_sample_to_grid_indices, compute_bin_exposure
from ccnv.features.covariates import (
    decode_opt_sentinel_track,
    fit_exogenous_expected_counts,
    mask_covariates,
    table_col_np,
)
from ccnv.models import (
    DEFAULT_MIN_MAPPABILITY,
    NUM_GC_QUANTILES,
    NUM_PROTOTYPES_PER_BIN,
    ArtifactKind,
    BinResult,
    CovariateError,
    PredictConfig,
    PredictError,
    ReferenceMetadata,
    SampleBuffers,
    SchemaError,
    decode_dictionary_contigs,
    fixed_size_list_to_numpy,
    validate_schema,
)
from ccnv.stats import (
    LN2_SQ,
    LOG_WAVE_CLIP,
    build_exogenous_covariate_basis,
    compute_external_kish_loco_inflation,
    compute_kish_loco_inflation,
    compute_loco_prototype_support,
    estimate_superblock_scales,
    evaluate_external_prototype_baseline,
    exact_compound_poisson_log2_jensen_bias,
    exact_poisson_log_variance,
    fit_poisson_covariate_trends,
    half_sample_mode,
    hsm_biweight_mode,
    mad_scale,
    partition_contiguous_superblocks,
    project_huber_pca_wave,
)
from ccnv.stats.gonosome import (
    _build_loco_group_layout,
    _evaluate_loco_with_layout,
    _LocoGroupLayout,
    compute_prototype_distance_variance_inflation,
    summarize_prototype_donors,
)
from ccnv.stats.regression import (
    ExogenousBasisParams,
    evaluate_poisson_covariate_trends,
)

logger = logging.getLogger(__name__)

_COARSE_MASK_BLOCK_BINS: Final[int] = 100
_COARSE_BLOCK_Z_THRESHOLD: Final[float] = 3.5
_TAU_MIN: Final[float] = 0.7
_TAU_MAX: Final[float] = 2.5
_BRANCH_2D_FIELDS: Final[frozenset[str]] = frozenset(
    ("gc_quantiles", "pca_loadings", "proto_ids", "proto_weights")
)

__all__ = [
    "AutosomalAnchorState",
    "BranchModel",
    "BranchNormalizationResult",
    "align_reference_unmasked_bins",
    "apply_lower_tail_deviance_floor",
    "build_branch_model_from_tables",
    "estimate_adjacent_dispersion_tau",
    "fit_exogenous_expected_counts",
    "normalize_branch",
    "normalize_sample_branch",
    "shrink_kish_kappa",
]


def shrink_kish_kappa(
    counts: NDArray[np.floating],
    kappa_frag: NDArray[np.floating] | None,
    *,
    eligible_mask: NDArray[np.bool_] | None = None,
) -> NDArray[np.float64]:
    """Shrink per-bin compound-Poisson variance dispersion factors toward the branch median at low counts."""
    counts_arr = np.asarray(counts, dtype=np.float64)
    n_bins = counts_arr.size
    if kappa_frag is None:
        return np.ones(n_bins, dtype=np.float64)
    kap_raw = np.asarray(kappa_frag, dtype=np.float64)
    if kap_raw.shape != (n_bins,):
        raise PredictError(f"kappa_frag shape {kap_raw.shape} != ({n_bins},)")
    kap_clean = np.where(np.isfinite(kap_raw) & (kap_raw > 0.0), kap_raw, 1.0)
    mask = (
        np.ones(n_bins, dtype=np.bool_)
        if eligible_mask is None
        else np.asarray(eligible_mask, dtype=np.bool_)
    )
    elig_kap = mask & np.isfinite(counts_arr) & (counts_arr >= 5.0)
    kap_ref = elig_kap if np.any(elig_kap) else mask
    kap_prior = float(np.median(kap_clean[kap_ref])) if np.any(kap_ref) else 1.0
    n_eff = np.where(np.isfinite(counts_arr), np.maximum(counts_arr, 0.0), 0.0)
    return (n_eff * kap_clean + 10.0 * kap_prior) / (n_eff + 10.0)


def estimate_adjacent_dispersion_tau(
    valid_indices: NDArray[np.integer],
    contigs: NDArray[np.str_],
    centered_ratios: NDArray[np.floating],
    sig0_sq: NDArray[np.floating],
    *,
    tau_min: float = _TAU_MIN,
    tau_max: float = _TAU_MAX,
) -> float:
    """Estimate sample overdispersion scale tau from adjacent same-contig bin differences."""
    if valid_indices.size < 5:
        return 1.0
    same_adj = (valid_indices[1:] == valid_indices[:-1] + 1) & (
        contigs[1:] == contigs[:-1]
    )
    if int(np.count_nonzero(same_adj)) < 4:
        return 1.0
    r_arr = np.asarray(centered_ratios, dtype=np.float64)
    v_arr = np.asarray(sig0_sq, dtype=np.float64)
    d_adj = (r_arr[1:][same_adj] - r_arr[:-1][same_adj]) / np.sqrt(
        np.maximum(v_arr[:-1][same_adj] + v_arr[1:][same_adj], 1e-12)
    )
    mad_d = mad_scale(d_adj)
    scale_d = mad_d if mad_d > 1e-8 else float(np.std(d_adj))
    if scale_d <= 1e-8:
        return 1.0
    return float(np.clip(scale_d, tau_min, tau_max))


@dataclass(frozen=True, slots=True)
class BranchModel:
    """In-memory reference model and aligned sample counts for one branch."""

    branch: str
    contigs: tuple[str, ...]
    starts: NDArray[np.int64]
    ends: NDArray[np.int64]
    counts: NDArray[np.float64]
    masked: NDArray[np.bool_]
    pca_mean: NDArray[np.float64]
    pca_loadings: NDArray[np.float32]
    proto_ids: NDArray[np.uint16]
    proto_weights: NDArray[np.float16]
    mean_distance: NDArray[np.float32]
    null_mean: NDArray[np.float64]
    bio_dispersion: NDArray[np.float64]
    gc: NDArray[np.floating] | None = None
    mappability: NDArray[np.floating] | None = None
    gc_quantiles: NDArray[np.float32] | None = None
    ref_frag_len: NDArray[np.float32] | None = None
    ref_ep_rate: NDArray[np.float32] | None = None
    bin_size: int | None = None
    is_flat: bool = False
    kappa_frag: NDArray[np.float32] | None = None
    mapq_sum: NDArray[np.uint32] | None = None
    sample_mean_mapq: NDArray[np.float32] | None = None
    ref_mean_mapq: NDArray[np.float32] | None = None

    def __post_init__(self) -> None:
        """Enforce Schema v3.0.0 full-length per-bin array invariants."""
        n_bins = len(self.contigs)
        for fld in fields(self):
            if fld.name in _BRANCH_2D_FIELDS:
                continue
            arr = getattr(self, fld.name)
            if isinstance(arr, np.ndarray) and arr.shape != (n_bins,):
                raise PredictError(
                    f"BranchModel.{fld.name} shape {arr.shape} != ({n_bins},)"
                )
        if self.gc_quantiles is not None and self.gc_quantiles.shape != (
            n_bins,
            NUM_GC_QUANTILES,
        ):
            raise PredictError(
                f"BranchModel.gc_quantiles shape {self.gc_quantiles.shape} != ({n_bins}, {NUM_GC_QUANTILES})"
            )
        if self.pca_loadings.ndim != 2 or self.pca_loadings.shape[1] != n_bins:
            raise PredictError(
                f"BranchModel.pca_loadings shape {self.pca_loadings.shape} must be 2D with width {n_bins}"
            )
        if (
            self.proto_ids.ndim != 2
            or self.proto_ids.shape[0] != n_bins
            or self.proto_weights.shape != self.proto_ids.shape
            or (n_bins > 0 and self.proto_ids.shape[1] < 1)
        ):
            raise PredictError(
                f"BranchModel prototype arrays {self.proto_ids.shape}/{self.proto_weights.shape} invalid for {n_bins} bins"
            )


@dataclass(frozen=True, slots=True)
class AutosomalAnchorState:
    """Compact fitted autosomal normalization state transferred to anchored sex branches."""

    basis_params: ExogenousBasisParams
    intercept_auto: float
    beta_auto: NDArray[np.float64]
    s_auto: float
    eta_scores_auto: NDArray[np.float64]
    proto_med_auto: NDArray[np.float64]
    proto_cnt_auto: NDArray[np.int64]
    b_mode_auto: float
    hsm_shift_auto: float
    tau_sample_auto: float


@dataclass(frozen=True, slots=True)
class BranchNormalizationResult:
    """Full per-bin output of zero-inclusive branch normalization."""

    counts: NDArray[np.float64]
    expected_counts: NDArray[np.float64]
    bio_dispersion: NDArray[np.float64]
    ratios: NDArray[np.float64]
    zscores: NDArray[np.float64]
    weights: NDArray[np.float64]
    usable: NDArray[np.bool_]
    reference_sizes: NDArray[np.int64]
    anchor: AutosomalAnchorState | None = None


def align_reference_unmasked_bins(
    sample: SampleBuffers, reference: pa.Table
) -> NDArray[np.bool_]:
    """Project unmasked reference table intervals onto the sample bin grid."""
    unmasked_sample = np.zeros(sample.num_rows, dtype=np.bool_)
    if reference.num_rows == 0:
        return unmasked_sample
    ref_c = decode_dictionary_contigs(reference.column("contig"))
    ref_s = table_col_np(reference, "start", np.int64)
    ref_e = table_col_np(reference, "end", np.int64)
    ref_unmasked = ~table_col_np(reference, "masked", np.bool_)
    s_idx = align_sample_to_grid_indices(sample.meta, ref_c, ref_s, ref_e)
    hit = (s_idx >= 0) & ref_unmasked
    if np.any(hit):
        unmasked_sample[s_idx[hit]] = True
    return unmasked_sample


def build_branch_model_from_tables(
    ref_table: pa.Table,
    branch: str,
    *,
    sample: SampleBuffers | None = None,
    ref_meta: ReferenceMetadata | None = None,
) -> BranchModel:
    """Construct a BranchModel from a Reference Parquet table and optional SampleBuffers."""
    try:
        validate_schema(ref_table.schema, ArtifactKind.REFERENCE)
        meta = ref_meta or ReferenceMetadata.from_schema(ref_table.schema)
        sub = ref_table.filter(pc.equal(ref_table.column("branch"), branch))
        if sub.num_rows == 0:
            raise PredictError(f"reference has no rows for branch {branch!r}")

        n_bins = sub.num_rows
        contigs = decode_dictionary_contigs(sub.column("contig"))
        starts = table_col_np(sub, "start", np.int64)
        ends = table_col_np(sub, "end", np.int64)
        masked = table_col_np(sub, "masked", np.bool_)
        pca_mean = table_col_np(sub, "pca_mean", np.float64)
        mean_distance = table_col_np(sub, "mean_distance", np.float32)
        null_mean = table_col_np(sub, "null_mean", np.float64)
        bio_dispersion = np.maximum(
            table_col_np(sub, "bio_dispersion", np.float64), 0.0
        )

        ld_col = sub.column("pca_loadings").combine_chunks()
        if not isinstance(ld_col.type, pa.FixedSizeListType):
            raise SchemaError(
                f"expected FixedSizeListType for 'pca_loadings', found {ld_col.type}"
            )
        list_rank = ld_col.type.list_size
        k_branch = (
            meta.branch_pca_ranks.get(branch, list_rank)
            if meta.branch_pca_ranks is not None
            else list_rank
        )
        k_eff = max(0, min(int(k_branch), list_rank))
        pca_loadings = (
            np.empty((0, n_bins), dtype=np.float32)
            if k_eff == 0 or list_rank == 0
            else np.ascontiguousarray(
                fixed_size_list_to_numpy(ld_col, list_rank, np.float32)[:, :k_eff].T,
                dtype=np.float32,
            )
        )
        proto_ids = fixed_size_list_to_numpy(
            sub.column("proto_ids"), NUM_PROTOTYPES_PER_BIN, np.uint16
        )
        proto_weights = fixed_size_list_to_numpy(
            sub.column("proto_weights"), NUM_PROTOTYPES_PER_BIN, np.float16
        )
        gc = decode_opt_sentinel_track(sub, "gc", np.float64)
        mappability = decode_opt_sentinel_track(sub, "mappability", np.float64)
        ref_frag_len = decode_opt_sentinel_track(sub, "ref_frag_len", np.float32)
        ref_ep_rate = decode_opt_sentinel_track(sub, "ref_ep_rate", np.float32)
        ref_mean_mapq = decode_opt_sentinel_track(sub, "ref_mean_mapq", np.float32)

        gc_q_col = sub.column("gc_quantiles").combine_chunks()
        gc_quantiles: NDArray[np.float32] | None = None
        if gc_q_col.null_count < n_bins:
            gc_q_raw = fixed_size_list_to_numpy(gc_q_col, NUM_GC_QUANTILES, np.float32)
            if np.any(np.isfinite(gc_q_raw) & (gc_q_raw >= 0.0)):
                gc_quantiles = gc_q_raw
    except SchemaError as err:
        raise PredictError(str(err)) from err

    if sample is not None:
        if not isinstance(sample, SampleBuffers):
            raise PredictError("sample must be a SampleBuffers instance")
        s_idx = align_sample_to_grid_indices(
            sample.meta, contigs, starts, ends, strict_branch=branch
        )
        counts = np.asarray(sample.count, dtype=np.float64)[s_idx]
        kappa_frag = sample.kappa_frag[s_idx] if sample.kappa_frag is not None else None
        mapq_sum = sample.mapq_sum[s_idx] if sample.mapq_sum is not None else None
        sample_mean_mapq = (
            sample.mean_mapq[s_idx] if sample.mean_mapq is not None else None
        )
    else:
        counts = np.zeros(starts.size, dtype=np.float64)
        kappa_frag = mapq_sum = sample_mean_mapq = None

    return BranchModel(
        branch,
        contigs,
        starts,
        ends,
        counts,
        masked,
        pca_mean,
        pca_loadings,
        proto_ids,
        proto_weights,
        mean_distance,
        null_mean,
        bio_dispersion,
        gc=gc,
        mappability=mappability,
        gc_quantiles=gc_quantiles,
        ref_frag_len=ref_frag_len,
        ref_ep_rate=ref_ep_rate,
        bin_size=meta.bin_size,
        is_flat=meta.flat,
        kappa_frag=kappa_frag,
        mapq_sum=mapq_sum,
        sample_mean_mapq=sample_mean_mapq,
        ref_mean_mapq=ref_mean_mapq,
    )


def _infer_bin_size(model: BranchModel) -> int:
    if model.bin_size is not None and model.bin_size > 0:
        return int(model.bin_size)
    spans = model.ends - model.starts
    return int(np.max(spans)) if spans.size > 0 else 5000


def _compute_mapq_precision_weights(
    counts: NDArray[np.float64],
    mapq_sum: NDArray[np.uint32] | None,
    ref_mean_mapq: NDArray[np.float32] | None,
    sample_mean_mapq: NDArray[np.float32] | None = None,
) -> NDArray[np.float64]:
    q_bar = np.full(int(counts.size), 60.0, dtype=np.float64)
    if ref_mean_mapq is not None:
        ref_q = np.asarray(ref_mean_mapq, dtype=np.float64)
        q_bar = np.where(np.isfinite(ref_q) & (ref_q >= 0.0), ref_q, q_bar)
    if sample_mean_mapq is not None:
        sq = np.asarray(sample_mean_mapq, dtype=np.float64)
        q_bar = np.where(np.isfinite(sq) & (sq >= 0.0), sq, q_bar)
    elif mapq_sum is not None:
        mq = np.asarray(mapq_sum, dtype=np.float64)
        if float(np.sum(np.where(np.isfinite(mq) & (mq > 0.0), mq, 0.0))) > 0.0:
            pos = np.isfinite(counts) & (counts > 0.0) & np.isfinite(mq) & (mq >= 0.0)
            q_bar = np.where(pos, mq / np.where(pos, counts, 1.0), q_bar)
    return np.square(np.clip(q_bar / 30.0, 0.25, 1.0))


@dataclass(frozen=True, slots=True)
class _ExpectedProjection:
    hat_lambda: NDArray[np.float64]
    usable: NDArray[np.bool_]
    design_u: NDArray[np.float64]
    basis_params: ExogenousBasisParams
    intercept: float
    beta: NDArray[np.float64]
    scale: float
    eta_scores: NDArray[np.float64]


def _project_expected_counts(
    counts: NDArray[np.float64],
    exposure: NDArray[np.floating],
    model: BranchModel,
    contig_ids: NDArray[np.int64],
    *,
    fit_mask: NDArray[np.bool_] | None = None,
    cached: tuple[NDArray[np.float64], ExogenousBasisParams] | None = None,
    gc_override: NDArray[np.floating] | None = None,
    gc_quantiles_override: NDArray[np.float32] | None = None,
    mappability_override: NDArray[np.floating] | None = None,
    n_mask_override: NDArray[np.bool_] | None = None,
    min_mappability: float = DEFAULT_MIN_MAPPABILITY,
    anchor: AutosomalAnchorState | None = None,
) -> _ExpectedProjection:
    """Fit or anchor-project exogenous Poisson trend, super-block scale, and PCA wave."""
    n_bins = int(counts.size)
    unmasked = ~np.asarray(model.masked, dtype=np.bool_)
    mu_full = np.asarray(model.pca_mean, dtype=np.float64)
    gc = model.gc if gc_override is None else gc_override
    gc_q = (
        gc_quantiles_override
        if (gc_override is not None or gc_quantiles_override is not None)
        else model.gc_quantiles
    )
    map_ = model.mappability if mappability_override is None else mappability_override
    cov_usable = mask_covariates(
        unmasked,
        gc=gc,
        mappability=map_,
        n_mask=n_mask_override,
        min_mappability=min_mappability,
    )
    active_cov = cov_usable & np.isfinite(counts) & (counts >= 0.0)
    eff_exp = np.asarray(exposure, dtype=np.float64) * np.where(
        mu_full > 0.0, mu_full, 1.0
    )
    u_idx = np.flatnonzero(unmasked)
    ld_raw = np.asarray(model.pca_loadings, dtype=np.float64)

    if anchor is not None:
        hat_lambda = np.zeros(n_bins, dtype=np.float64)
        design_sex = np.empty((0, anchor.basis_params.n_features), dtype=np.float64)
        if np.any(active_cov):
            design_sex = anchor.basis_params.transform(
                active_cov,
                gc=gc,
                gc_quantiles=gc_q,
                mappability=map_,
                ref_frag_len=model.ref_frag_len,
                ref_ep_rate=model.ref_ep_rate,
            )
            t_mu = evaluate_poisson_covariate_trends(
                eff_exp, active_cov, design_sex, anchor.intercept_auto, anchor.beta_auto
            )
            e0 = np.zeros(n_bins, dtype=np.float64)
            e0[active_cov] = np.maximum(anchor.s_auto * t_mu[active_cov], 1e-12)
            hat_lambda = e0.copy()
            k_common = min(int(ld_raw.shape[0]), int(anchor.eta_scores_auto.size))
            if k_common > 0 and u_idx.size > 0:
                v_u = np.where(
                    np.isfinite(ld_raw[:k_common, u_idx]), ld_raw[:k_common, u_idx], 0.0
                )
                act_in_u = active_cov[u_idx] & (e0[u_idx] > 0.0)
                ew = np.sqrt(e0[u_idx] + 0.5)
                wave = v_u.T @ anchor.eta_scores_auto[:k_common]
                eta_u = np.clip(
                    np.where(
                        act_in_u & (ew > 0.0), wave / np.where(ew > 0.0, ew, 1.0), 0.0
                    ),
                    -LOG_WAVE_CLIP,
                    LOG_WAVE_CLIP,
                )
                hat_lambda[u_idx] = np.where(
                    act_in_u, np.maximum(e0[u_idx] * np.exp(eta_u), 1e-12), 0.0
                )
        return _ExpectedProjection(
            hat_lambda,
            active_cov & np.isfinite(hat_lambda) & (hat_lambda > 0.0),
            design_sex,
            anchor.basis_params,
            anchor.intercept_auto,
            anchor.beta_auto,
            anchor.s_auto,
            anchor.eta_scores_auto,
        )

    if float(np.sum(counts[active_cov])) <= 0.0:
        raise PredictError(
            f"branch {model.branch!r} has zero sample coverage on usable bins"
        )
    bin_size = _infer_bin_size(model)
    if cached is not None:
        design_u, basis_params = cached
    else:
        design_u, basis_params = build_exogenous_covariate_basis(
            active_cov,
            bin_size=bin_size,
            gc=gc,
            gc_quantiles=gc_q,
            mappability=map_,
            ref_frag_len=model.ref_frag_len,
            ref_ep_rate=model.ref_ep_rate,
            return_params=True,
        )
    t_mu_2d, intercepts, coefs = fit_poisson_covariate_trends(
        counts,
        np.array([1.0], dtype=np.float64),
        eff_exp,
        active_cov,
        design_u,
        fit_mask=fit_mask,
        return_coefs=True,
    )
    t_mu = t_mu_2d[:, 0].astype(np.float64)
    fit_cov = (
        active_cov & np.asarray(fit_mask, dtype=np.bool_)
        if fit_mask is not None
        else active_cov
    )
    if float(np.sum(counts[fit_cov])) <= 0.0:
        fit_cov = active_cov
    s_test = float(
        estimate_superblock_scales(
            counts, contig_ids, usable=fit_cov, bin_size=bin_size, reference=t_mu
        )[0]
    )
    e0 = np.zeros(n_bins, dtype=np.float64)
    e0[active_cov] = np.maximum(s_test * t_mu[active_cov], 1e-12)
    hat_lambda = e0.copy()

    eta_scores = np.zeros(ld_raw.shape[0], dtype=np.float64)
    if ld_raw.shape[0] > 0 and u_idx.size > 0:
        v_u = ld_raw[:, u_idx]
        act_in_u = active_cov[u_idx] & (e0[u_idx] > 0.0)
        fit_in_u = fit_cov[u_idx] & (e0[u_idx] > 0.0)
        if int(np.count_nonzero(fit_in_u)) < 2:
            fit_in_u = act_in_u
        if int(np.count_nonzero(fit_in_u)) >= 2:
            fit_u = u_idx[fit_in_u]
            eta_scores, eta_u = project_huber_pca_wave(
                np.log((counts[fit_u] + 0.5) / (e0[fit_u] + 0.5)),
                v_u[:, fit_in_u],
                whitening_scale=np.sqrt(e0[fit_u] + 0.5),
                eval_loadings=v_u,
                eval_whitening_scale=np.sqrt(e0[u_idx] + 0.5),
                clip=LOG_WAVE_CLIP,
            )
            hat_lambda[u_idx] = np.where(
                act_in_u, np.maximum(e0[u_idx] * np.exp(eta_u), 1e-12), 0.0
            )
    return _ExpectedProjection(
        hat_lambda,
        active_cov & np.isfinite(hat_lambda) & (hat_lambda > 0.0),
        design_u,
        basis_params,
        float(intercepts[0]),
        np.asarray(coefs[:, 0], dtype=np.float64),
        s_test,
        eta_scores,
    )


def _calibrated_loco_baseline(
    q_u: NDArray[np.float64],
    donor_elig: NDArray[np.bool_],
    layout: _LocoGroupLayout,
) -> tuple[NDArray[np.float64], NDArray[np.int64], float]:
    """Evaluate LOCO prototype baseline and center its mode to 1.0 across donors."""
    q_masked = np.where(donor_elig, q_u, np.nan)
    baselines, sup_u = _evaluate_loco_with_layout(q_masked, layout)
    b_mode = 1.0
    b_pos = donor_elig & np.isfinite(baselines) & (baselines > 0.0)
    if q_u.size >= 20 and int(np.count_nonzero(b_pos)) >= 8:
        cand_mode = half_sample_mode(baselines[b_pos])
        if cand_mode > 0.0:
            b_mode = float(cand_mode)
            baselines = baselines / b_mode
    return baselines, sup_u, b_mode


def _evaluate_loco_scores(
    c_u: NDArray[np.float64],
    lam_u: NDArray[np.float64],
    b_cal: NDArray[np.float64],
    ok_u: NDArray[np.bool_],
    f_loco_u: NDArray[np.float64],
    kap_u: NDArray[np.float64],
    phi_u: NDArray[np.float64],
    w_mapq_u: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Evaluate effective expected counts, Jensen-debiased log2 ratios, and MAPQ-weighted variances."""
    eff_lam_v = lam_u[ok_u] * b_cal[ok_u]
    r_raw_v = np.log2(
        (c_u[ok_u] + 0.5) / (eff_lam_v + 0.5)
    ) - exact_compound_poisson_log2_jensen_bias(eff_lam_v, kap_u[ok_u])
    shot_var_v = (
        kap_u[ok_u] * exact_poisson_log_variance(eff_lam_v) / LN2_SQ
    ) / w_mapq_u[ok_u]
    sig0_sq_v = np.maximum((shot_var_v + phi_u[ok_u] / LN2_SQ) * f_loco_u[ok_u], 1e-12)
    return eff_lam_v, r_raw_v, sig0_sq_v


def apply_lower_tail_deviance_floor(
    counts: NDArray[np.float64],
    expected: NDArray[np.float64],
    ratios: NDArray[np.float64],
    kappa: NDArray[np.float64],
    shot_var: NDArray[np.float64],
    bio_var: NDArray[np.float64],
    tau: float,
) -> NDArray[np.float64]:
    """Apply lower-tail Poisson deviance inflation to shot noise while preserving bio variance."""
    bio_pos = np.maximum(bio_var, 0.0)
    shot_pos = np.maximum(shot_var, 0.0)
    sig_u = tau * np.sqrt(np.maximum(shot_pos + bio_pos, 1e-12))
    lower = (counts < expected) & (expected > 0.0)
    if np.any(lower):
        c_pos = np.maximum(counts, 1e-12)
        term = np.where(counts > 0.0, counts * np.log(c_pos / expected), 0.0)
        dev_sq = np.maximum(2.0 * (term - (counts - expected)), 1e-12)
        sig_dev = tau * np.sqrt(kappa) * np.abs(ratios) / np.sqrt(dev_sq)
        shot_sd = np.maximum(tau * np.sqrt(shot_pos), sig_dev)
        sig_lower = np.hypot(tau * np.sqrt(bio_pos), shot_sd)
        sig_u = np.where(lower, np.maximum(sig_u, sig_lower), sig_u)
    return np.maximum(sig_u, 1e-12)


def _empty_norm_result(
    counts_arr: NDArray[np.float64],
    bio_disp_full: NDArray[np.float64],
    reference_sizes: NDArray[np.int64],
) -> BranchNormalizationResult:
    n_bins = int(counts_arr.size)
    return BranchNormalizationResult(
        counts=counts_arr,
        expected_counts=np.zeros(n_bins, dtype=np.float64),
        bio_dispersion=bio_disp_full,
        ratios=np.full(n_bins, np.nan, dtype=np.float64),
        zscores=np.full(n_bins, np.nan, dtype=np.float64),
        weights=np.zeros(n_bins, dtype=np.float64),
        usable=np.zeros(n_bins, dtype=np.bool_),
        reference_sizes=reference_sizes,
    )


def normalize_sample_branch(
    counts: NDArray[np.float64],
    exposure: NDArray[np.float32],
    model: BranchModel,
    *,
    mask_repeats: int = 3,
    kappa_frag: NDArray[np.float32] | None = None,
    mapq_sum: NDArray[np.uint32] | None = None,
    sample_mean_mapq: NDArray[np.float32] | None = None,
    min_reference_bins: int = 1,
    gc_override: NDArray[np.floating] | None = None,
    gc_quantiles_override: NDArray[np.float32] | None = None,
    mappability_override: NDArray[np.floating] | None = None,
    n_mask_override: NDArray[np.bool_] | None = None,
    min_mappability: float = DEFAULT_MIN_MAPPABILITY,
    anchor: AutosomalAnchorState | None = None,
) -> BranchNormalizationResult:
    """Run zero-inclusive branch normalization, autosomal anchoring, MAPQ weighting, and variance synthesis."""
    counts_arr = np.asarray(counts, dtype=np.float64)
    exp_arr = np.asarray(exposure, dtype=np.float64)
    n_bins = len(model.contigs)
    if counts_arr.shape != (n_bins,) or exp_arr.shape != (n_bins,):
        raise PredictError(f"counts/exposure must match model bin count ({n_bins},)")

    unmasked = ~np.asarray(model.masked, dtype=np.bool_)
    null_mean_full = np.asarray(model.null_mean, dtype=np.float64)
    nm_safe_full = np.where(np.isfinite(null_mean_full), null_mean_full, 0.0)
    dist_full = np.asarray(model.mean_distance, dtype=np.float64)
    bio_disp_full = np.maximum(np.asarray(model.bio_dispersion, dtype=np.float64), 0.0)
    contig_str = np.asarray(model.contigs, dtype=str)
    _, contig_ids_full = np.unique(contig_str, return_inverse=True)

    eff_mapq = mapq_sum if mapq_sum is not None else model.mapq_sum
    use_model_mq = mapq_sum is None or mapq_sum is model.mapq_sum
    eff_sample_mq = (
        sample_mean_mapq
        if sample_mean_mapq is not None
        else (model.sample_mean_mapq if use_model_mq else None)
    )
    w_mapq_full = _compute_mapq_precision_weights(
        counts_arr, eff_mapq, model.ref_mean_mapq, eff_sample_mq
    )
    eff_kappa = kappa_frag if kappa_frag is not None else model.kappa_frag
    kappa_full = shrink_kish_kappa(counts_arr, eff_kappa, eligible_mask=unmasked)
    reference_sizes = np.zeros(n_bins, dtype=np.int64)
    u_idx = np.flatnonzero(unmasked)
    u_count = int(u_idx.size)
    if u_count == 0:
        return _empty_norm_result(
            counts_arr * w_mapq_full, bio_disp_full, reference_sizes
        )

    c_ids_u = contig_ids_full[u_idx]
    pids_u, pw_u = model.proto_ids[u_idx], model.proto_weights[u_idx]
    c_u, phi_u = counts_arr[u_idx], bio_disp_full[u_idx]
    kap_u, mu0_u = kappa_full[u_idx], nm_safe_full[u_idx]
    w_mapq_u = w_mapq_full[u_idx]
    g_d_u = compute_prototype_distance_variance_inflation(
        dist_full, unmasked, is_flat=model.is_flat
    )[u_idx]
    if model.is_flat:
        phi_eff_u, f_scale_u = phi_u, g_d_u
    else:
        pos_phi = phi_u[np.isfinite(phi_u) & (phi_u > 0.0)]
        phi_med = max(float(np.median(pos_phi)) if pos_phi.size > 0 else 1e-4, 1e-4)
        phi_eff_u = np.where(g_d_u > 1.0, np.maximum(phi_u, phi_med) * g_d_u, phi_u)
        f_scale_u = np.ones(u_count, dtype=np.float64)

    def _project(
        fit_mask: NDArray[np.bool_] | None = None,
        cached: tuple[NDArray[np.float64], ExogenousBasisParams] | None = None,
        ext_anchor: AutosomalAnchorState | None = None,
    ) -> _ExpectedProjection:
        return _project_expected_counts(
            counts_arr,
            exp_arr,
            model,
            contig_ids_full,
            fit_mask=fit_mask,
            cached=cached,
            gc_override=gc_override,
            gc_quantiles_override=gc_quantiles_override,
            mappability_override=mappability_override,
            n_mask_override=n_mask_override,
            min_mappability=min_mappability,
            anchor=ext_anchor,
        )

    proj = _project(ext_anchor=anchor)
    lam_u, pre_u = proj.hat_lambda[u_idx], proj.usable[u_idx]

    out_anchor: AutosomalAnchorState | None = None
    if anchor is not None:
        pos_med = anchor.proto_med_auto[
            np.isfinite(anchor.proto_med_auto)
            & (anchor.proto_med_auto > 0.0)
            & (anchor.proto_cnt_auto > 0)
        ]
        raw_b = evaluate_external_prototype_baseline(
            anchor.proto_med_auto,
            pids_u,
            pw_u,
            proto_cnt_auto=anchor.proto_cnt_auto,
            fallback_median=float(np.median(pos_med)) if pos_med.size > 0 else 1.0,
        )
        b_cal = raw_b / anchor.b_mode_auto if anchor.b_mode_auto > 0.0 else raw_b
        f_final, sup_u = compute_external_kish_loco_inflation(
            anchor.proto_cnt_auto, pids_u, pw_u, return_support=True
        )
    else:
        q_u = np.where(pre_u, (c_u + 0.5) / (lam_u + 0.5), np.nan)
        mask_block_len = (
            min(_COARSE_MASK_BLOCK_BINS, max(4, u_count // 16)) if u_count >= 16 else 1
        )
        coarse_starts, coarse_ends = partition_contiguous_superblocks(
            c_ids_u, block_bins=mask_block_len
        )
        donor_elig = pre_u.copy()
        layout = _build_loco_group_layout(c_ids_u, pids_u, pw_u)
        b_cal, sup_u, b_mode_auto = _calibrated_loco_baseline(q_u, donor_elig, layout)
        cached_basis = (proj.design_u, proj.basis_params)
        n_iters = max(1, mask_repeats)
        for it_idx in range(n_iters):
            ok_iter = (
                pre_u
                & (sup_u >= min_reference_bins)
                & np.isfinite(b_cal)
                & (b_cal > 0.0)
            )
            n_ok = int(np.count_nonzero(ok_iter))
            if n_ok == 0:
                break
            f_it = compute_kish_loco_inflation(
                c_ids_u, pids_u, pw_u, sup_u, eligible=donor_elig
            )
            _, r_raw_it, sig0_sq_it = _evaluate_loco_scores(
                c_u, lam_u, b_cal, ok_iter, f_it * f_scale_u, kap_u, phi_eff_u, w_mapq_u
            )
            z_u = np.zeros(u_count, dtype=np.float64)
            r_adj_it = r_raw_it - mu0_u[ok_iter]
            z_u[ok_iter] = (r_adj_it - half_sample_mode(r_adj_it)) / np.sqrt(sig0_sq_it)
            new_elig = pre_u.copy()
            n_blk = np.add.reduceat(ok_iter.astype(np.int64), coarse_starts)
            sum_z_blk = np.add.reduceat(z_u, coarse_starts)
            bad_blks = (n_blk > 0) & (
                np.abs(sum_z_blk) > _COARSE_BLOCK_Z_THRESHOLD * np.sqrt(n_blk)
            )
            for b_idx in np.flatnonzero(bad_blks):
                new_elig[coarse_starts[b_idx] : coarse_ends[b_idx]] = False
            n_new = int(np.count_nonzero(new_elig))
            logger.debug(
                "branch %s within-sample iteration %d/%d: %d eligible bins",
                model.branch,
                it_idx + 1,
                n_iters,
                n_new,
            )
            if n_new < max(min_reference_bins, 2) or np.array_equal(
                new_elig, donor_elig
            ):
                break
            cand_elig = new_elig & np.isfinite(q_u) & (q_u > 0.0)
            cand_sup, _ = compute_loco_prototype_support(
                c_ids_u, pids_u, pw_u, eligible=cand_elig
            )
            if int(np.count_nonzero(pre_u & (cand_sup >= min_reference_bins))) < n_ok:
                break
            donor_elig = new_elig
            donor_full = np.zeros(n_bins, dtype=np.bool_)
            donor_full[u_idx] = donor_elig
            proj = _project(fit_mask=donor_full, cached=cached_basis)
            lam_u, pre_u = proj.hat_lambda[u_idx], proj.usable[u_idx]
            q_u = np.where(pre_u, (c_u + 0.5) / (lam_u + 0.5), np.nan)
            b_cal, sup_u, b_mode_auto = _calibrated_loco_baseline(
                q_u, donor_elig, layout
            )
        f_final = compute_kish_loco_inflation(
            c_ids_u, pids_u, pw_u, sup_u, eligible=donor_elig
        )

    reference_sizes[u_idx] = sup_u
    valid_u = pre_u & (sup_u >= min_reference_bins) & np.isfinite(b_cal) & (b_cal > 0.0)
    if not np.any(valid_u):
        return _empty_norm_result(
            counts_arr * w_mapq_full, bio_disp_full, reference_sizes
        )
    eff_lam_v, r_raw_v, sig0_sq_v = _evaluate_loco_scores(
        c_u, lam_u, b_cal, valid_u, f_final * f_scale_u, kap_u, phi_eff_u, w_mapq_u
    )
    valid_global = u_idx[valid_u]
    nm_v = nm_safe_full[valid_global]
    r_adj_v = r_raw_v - nm_v
    if anchor is not None:
        hsm_shift, tau_sample = anchor.hsm_shift_auto, anchor.tau_sample_auto
    else:
        r_raw_u = np.zeros(u_count, dtype=np.float64)
        w0_u = np.zeros(u_count, dtype=np.float64)
        r_raw_u[valid_u], w0_u[valid_u] = r_adj_v, 1.0 / sig0_sq_v
        hsm_block_len = min(50, max(12, u_count // 48)) if u_count >= 24 else 1
        hsm_starts, _ = partition_contiguous_superblocks(
            c_ids_u, block_bins=hsm_block_len
        )
        w_blk = np.add.reduceat(w0_u, hsm_starts)
        r_w_blk = np.add.reduceat(w0_u * r_raw_u, hsm_starts)
        pos_blk = w_blk > 0.0
        hsm_shift = (
            hsm_biweight_mode(r_w_blk[pos_blk] / w_blk[pos_blk], w_blk[pos_blk])
            if np.any(pos_blk)
            else 0.0
        )
        tau_sample = estimate_adjacent_dispersion_tau(
            valid_global,
            contig_str[valid_global],
            r_adj_v - hsm_shift,
            sig0_sq_v,
            tau_min=_TAU_MIN,
            tau_max=_TAU_MAX,
        )
        proto_med_auto, proto_cnt_auto = summarize_prototype_donors(
            q_u, pids_u, eligible=donor_elig
        )
        out_anchor = AutosomalAnchorState(
            proj.basis_params,
            proj.intercept,
            proj.beta,
            proj.scale,
            proj.eta_scores,
            proto_med_auto,
            proto_cnt_auto,
            b_mode_auto,
            float(hsm_shift),
            float(tau_sample),
        )

    r_tilde_v = r_adj_v - hsm_shift
    expected_out = np.zeros(n_bins, dtype=np.float64)
    ratios = np.full(n_bins, np.nan, dtype=np.float64)
    zscores = np.full(n_bins, np.nan, dtype=np.float64)
    weights = np.zeros(n_bins, dtype=np.float64)
    usable_final = np.zeros(n_bins, dtype=np.bool_)
    usable_final[valid_global] = True
    exp_arg = np.clip(nm_v + hsm_shift, -20.0, 20.0)
    expected_out[valid_global] = eff_lam_v * np.exp2(exp_arg)
    ratios[valid_global] = r_tilde_v

    sig_v = tau_sample * np.sqrt(sig0_sq_v)
    zscores[valid_global] = r_tilde_v / sig_v
    weights[valid_global] = 1.0 / np.square(sig_v)
    logger.debug(
        "branch %s: %d usable bins, median shift=%.4f (tau=%.3f)",
        model.branch,
        int(valid_global.size),
        hsm_shift,
        tau_sample,
    )
    return BranchNormalizationResult(
        counts_arr * w_mapq_full,
        expected_out * w_mapq_full,
        bio_disp_full,
        ratios,
        zscores,
        weights,
        usable_final,
        reference_sizes,
        out_anchor,
    )


@overload
def normalize_branch(
    model: BranchModel,
    config: PredictConfig,
    *,
    gc_override: NDArray[np.floating] | None = None,
    gc_quantiles_override: NDArray[np.float32] | None = None,
    n_mask_override: NDArray[np.bool_] | None = None,
    mappability_override: NDArray[np.floating] | None = None,
    anchor: AutosomalAnchorState | None = None,
    return_anchor: Literal[False] = False,
) -> BinResult: ...


@overload
def normalize_branch(
    model: BranchModel,
    config: PredictConfig,
    *,
    gc_override: NDArray[np.floating] | None = None,
    gc_quantiles_override: NDArray[np.float32] | None = None,
    n_mask_override: NDArray[np.bool_] | None = None,
    mappability_override: NDArray[np.floating] | None = None,
    anchor: AutosomalAnchorState | None = None,
    return_anchor: Literal[True],
) -> tuple[BinResult, AutosomalAnchorState | None]: ...


def normalize_branch(
    model: BranchModel,
    config: PredictConfig,
    *,
    gc_override: NDArray[np.floating] | None = None,
    gc_quantiles_override: NDArray[np.float32] | None = None,
    n_mask_override: NDArray[np.bool_] | None = None,
    mappability_override: NDArray[np.floating] | None = None,
    anchor: AutosomalAnchorState | None = None,
    return_anchor: bool = False,
) -> BinResult | tuple[BinResult, AutosomalAnchorState | None]:
    """Normalize one branch according to PredictConfig and return BinResult (and optional anchor)."""
    logger.debug("normalizing branch %s (%d bins)", model.branch, model.counts.size)
    exposure = compute_bin_exposure(model.starts, model.ends, _infer_bin_size(model))
    try:
        norm = normalize_sample_branch(
            model.counts,
            exposure,
            model,
            mask_repeats=config.mask_repeats,
            min_reference_bins=config.min_reference_bins,
            gc_override=gc_override,
            gc_quantiles_override=gc_quantiles_override,
            mappability_override=mappability_override,
            n_mask_override=n_mask_override,
            min_mappability=config.min_mappability,
            anchor=anchor,
        )
    except CovariateError as err:
        raise PredictError(str(err)) from err

    bin_res = BinResult(
        branch=model.branch,
        contigs=model.contigs,
        starts=model.starts,
        ends=model.ends,
        ratios=norm.ratios,
        zscores=norm.zscores,
        weights=norm.weights,
        reference_sizes=norm.reference_sizes,
        masked=~norm.usable,
        counts=norm.counts,
        expected_counts=norm.expected_counts,
    )
    return (bin_res, norm.anchor) if return_anchor else bin_res
