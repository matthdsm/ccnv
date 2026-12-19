"""Unified autosomal-anchored CNV reference branch fitting for cohort and flat FASTA grids."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from ccnv.features.binning import compute_bin_exposure
from ccnv.features.cohort import (
    Cohort,
    alloc_cohort_counts,
    estimate_size_factors,
    mask_low_coverage_per_contig,
)
from ccnv.features.covariates import covariate_features, mask_covariates
from ccnv.features.sex import SexInference, SexLabel, par_xtr_mask
from ccnv.models import (
    BRANCH_AUTOSOMAL,
    BRANCH_FEMALE_SEX,
    BRANCH_MALE_SEX,
    NUM_PROTOTYPES_PER_BIN,
    BranchFitArrays,
    ReferenceConfig,
    ReferenceError,
    alloc_f32_matrix,
    close_memmap,
    normalize_chr,
)
from ccnv.stats import (
    LN2_SQ,
    WhitenedPCAResult,
    assign_bins_to_prototypes,
    build_exogenous_covariate_basis,
    build_whitened_subspace_features,
    calibrate_prototype_dispersion,
    exact_compound_poisson_log2_jensen_bias,
    exact_poisson_log_variance,
    fit_cross_projected_pca_loadings,
    fit_poisson_covariate_trends,
    fit_prototype_graph,
    fit_whitened_pca,
    mad_scale,
    partition_contiguous_superblocks,
    reconstruct_whitened_pca_expected,
    trimmed_row_variances,
)
from ccnv.stats.gonosome import summarize_prototype_donors
from ccnv.stats.regression import ExogenousBasisParams

logger = logging.getLogger(__name__)

_ARM_SYS_VAR_BLOCK_BP: int = 16_000_000
_ARM_SYS_VAR_MAX_GAP_BP: int = 2_000_000
_ARM_SYS_VAR_MIN_BINS: int = 20
_PRE_PCA_ROW_CHUNK: int = 16_384
_PRE_PCA_CHUNK_BYTES: int = 32 * 1024 * 1024


def _pre_pca_repeat_outlier_mask(
    counts: NDArray[np.floating],
    expected: NDArray[np.floating],
    usable: NDArray[np.bool_],
    *,
    kappa_frag: NDArray[np.floating] | None = None,
    trim_frac: float = 0.01,
    mad_mult: float = 8.0,
    phi_floor: float = 0.05,
) -> NDArray[np.bool_]:
    """Flag extreme hyper-variable repeat bins before whitened PCA."""
    n_bins, n_samples = counts.shape
    u_idx = np.flatnonzero(usable)
    u_count = int(u_idx.size)
    out = np.zeros(n_bins, dtype=np.bool_)
    if n_samples < 5 or u_count < 20:
        return out
    if kappa_frag is not None:
        kap_arr = np.asarray(kappa_frag, dtype=np.float64)
        kap_full = np.where(np.isfinite(kap_arr) & (kap_arr > 0.0), kap_arr, 1.0)
    else:
        kap_full = np.ones(n_bins, dtype=np.float64)
    row_chunk = max(
        256, min(_PRE_PCA_ROW_CHUNK, _PRE_PCA_CHUNK_BYTES // max(n_samples * 32, 1))
    )
    var_trim = np.zeros(u_count, dtype=np.float64)
    v_shot = np.zeros(u_count, dtype=np.float64)
    has_var = np.zeros(u_count, dtype=np.bool_)

    for c0 in range(0, u_count, row_chunk):
        c1 = min(u_count, c0 + row_chunk)
        rows = u_idx[c0:c1]
        c_sub = np.asarray(counts[rows], dtype=np.float64)
        e_sub = np.asarray(expected[rows], dtype=np.float64)
        kap_sub = kap_full[rows, np.newaxis]
        valid = np.isfinite(c_sub) & (c_sub >= 0.0) & np.isfinite(e_sub) & (e_sub > 0.0)
        e_safe = np.where(valid, e_sub, 1.0)
        c_safe = np.where(valid, c_sub, 0.0)
        j_mat = exact_compound_poisson_log2_jensen_bias(
            e_safe.ravel(), np.broadcast_to(kap_sub, e_safe.shape).ravel()
        ).reshape(e_safe.shape)
        r_mat = np.where(
            valid, np.log2((c_safe + 0.5) / (e_safe + 0.5)) - j_mat, np.nan
        )
        sv_mat = (
            kap_sub
            * exact_poisson_log_variance(e_safe.ravel()).reshape(e_safe.shape)
            / LN2_SQ
        )
        var_trim[c0:c1], has_var[c0:c1] = trimmed_row_variances(r_mat, valid, trim_frac)
        cnt_v = np.sum(valid, axis=1)
        v_shot[c0:c1] = np.divide(
            np.sum(np.where(valid, sv_mat, 0.0), axis=1),
            cnt_v,
            out=np.zeros(c1 - c0, dtype=np.float64),
            where=cnt_v > 0,
        )

    if not np.any(has_var):
        return out
    v_diff = var_trim[has_var] - v_shot[has_var]
    v_ex = np.maximum(0.0, v_diff)
    thresh = max(float(np.median(v_ex)) + mad_mult * mad_scale(v_diff), phi_floor)
    flagged_u = np.zeros(u_count, dtype=np.bool_)
    flagged_u[has_var] = v_ex > thresh
    n_flag = int(np.count_nonzero(flagged_u))
    if n_flag == 0 or (u_count - n_flag) < max(20, u_count // 2):
        return out
    out[u_idx[flagged_u]] = True
    return out


__all__ = [
    "CnvBranchFitResult",
    "fit_cnv_branches",
]


@dataclass(frozen=True, slots=True)
class CnvBranchFitResult:
    """Fitted autosomal and optional gonosome CNV branches with calibration summaries."""

    branches: tuple[BranchFitArrays, ...]
    branch_pca_ranks: dict[str, int]
    branch_sys_var_log2: dict[str, float]
    repeat_mask_summary: dict[str, int] | None


@dataclass(frozen=True, slots=True)
class _AutosomalBranchAnchor:
    """Autosomal calibration state transferred to anchored gonosome branches."""

    u_count_auto: int
    auto_usable: NDArray[np.bool_]
    auto_gc: NDArray[np.float64] | None
    auto_map: NDArray[np.float64] | None
    auto_frag_len: NDArray[np.float32] | None
    auto_ep_rate: NDArray[np.float32] | None
    centroids: NDArray[np.float32]
    valid_centroids: NDArray[np.bool_]
    sys_var_log2: float
    pca_rank: int
    singular_values: NDArray[np.float64]
    mp_sigma: float
    pca_scores: NDArray[np.float64]
    auto_mean_rate_u: NDArray[np.float32] | None = None
    size_factors: NDArray[np.float64] | None = None
    basis_params: ExogenousBasisParams | None = None
    intercepts: NDArray[np.float64] | None = None
    coefs: NDArray[np.float64] | None = None
    proto_med_auto: NDArray[np.float64] | None = None
    proto_cnt_auto: NDArray[np.int64] | None = None


@dataclass(frozen=True, slots=True)
class _BranchFitOutcome:
    """Single-branch fit arrays alongside arm systematic variance and masking stats."""

    fit: BranchFitArrays
    pca_rank: int
    sys_var_log2: float
    dispersion_masked: int
    anchor: _AutosomalBranchAnchor | None = None


def _has_arm_sys_var_blocks(
    c_codes: NDArray[np.int32],
    starts: NDArray[np.int64],
    ends: NDArray[np.int64],
    usable: NDArray[np.bool_],
) -> bool:
    """Return True when usable bins form at least one valid 16 Mb arm-variance block."""
    keep = np.flatnonzero(usable)
    if int(keep.size) < _ARM_SYS_VAR_MIN_BINS:
        return False
    widths = ends[keep] - starts[keep]
    pos_w = widths[widths > 0]
    bin_size = max(1, int(np.median(pos_w))) if pos_w.size > 0 else 5_000
    b_starts, b_ends = partition_contiguous_superblocks(
        c_codes[keep],
        bin_size=bin_size,
        block_bp=_ARM_SYS_VAR_BLOCK_BP,
        starts=starts[keep],
        ends=ends[keep],
        max_gap_bp=_ARM_SYS_VAR_MAX_GAP_BP,
    )
    return bool(np.any((b_ends - b_starts) >= _ARM_SYS_VAR_MIN_BINS))


def _branch_covariate_matrix(
    usable: NDArray[np.bool_],
    gc: NDArray[np.float64] | None,
    mappability: NDArray[np.float64] | None,
    frag_len: NDArray[np.float32] | None,
    ep_rate: NDArray[np.float32] | None,
    anchor: _AutosomalBranchAnchor | None,
) -> NDArray[np.float64] | None:
    """Standardize exogenous prototype covariates locally or against autosomal moments."""
    if anchor is None:
        return covariate_features(
            usable,
            gc=gc,
            mappability=mappability,
            ref_frag_len=frag_len,
            ref_ep_rate=ep_rate,
        )
    if anchor.u_count_auto < 2:
        return None
    comb_usable = np.concatenate((anchor.auto_usable, usable))
    is_auto = np.zeros(comb_usable.size, dtype=np.bool_)
    is_auto[: anchor.auto_usable.size] = True

    def _cat[T: np.floating](
        a: NDArray[T] | None, b: NDArray[T] | None
    ) -> NDArray[T] | None:
        return None if (a is None or b is None) else np.concatenate((a, b))

    cov_comb = covariate_features(
        comb_usable,
        gc=_cat(anchor.auto_gc, gc),
        mappability=_cat(anchor.auto_map, mappability),
        ref_frag_len=_cat(anchor.auto_frag_len, frag_len),
        ref_ep_rate=_cat(anchor.auto_ep_rate, ep_rate),
        fit_mask=is_auto,
    )
    return None if cov_comb is None else cov_comb[anchor.u_count_auto :]


def _build_anchored_profiles(
    pca_loadings: NDArray[np.float32],
    pca_mean: NDArray[np.float32],
    usable: NDArray[np.bool_],
    cov_mat: NDArray[np.float64] | None,
    anchor: _AutosomalBranchAnchor,
) -> NDArray[np.float32]:
    """Embed sex-branch bins into the autosomal prototype feature coordinate space."""
    profiles = build_whitened_subspace_features(
        pca_loadings,
        anchor.singular_values,
        anchor.mp_sigma,
        covariate_mat=cov_mat,
        ref_u_count=anchor.u_count_auto,
    )
    if (
        profiles.shape[1] == 0
        and anchor.centroids.shape[1] > 0
        and anchor.auto_mean_rate_u is not None
    ):
        comb_rate = np.concatenate((anchor.auto_mean_rate_u, pca_mean[usable]))
        rate_fit = np.zeros(comb_rate.size, dtype=np.bool_)
        rate_fit[: anchor.u_count_auto] = True
        comb_prof = build_whitened_subspace_features(
            np.empty((0, comb_rate.size), dtype=np.float32),
            np.empty(0, dtype=np.float64),
            0.0,
            fallback_rate=comb_rate,
            fit_mask=rate_fit,
        )
        return comb_prof[anchor.u_count_auto :]
    return profiles


def _evaluate_anchored_expected(
    exposure: NDArray[np.float32],
    usable: NDArray[np.bool_],
    design_usable: NDArray[np.float64],
    intercepts: NDArray[np.float64],
    coefs: NDArray[np.float64],
    size_factors: NDArray[np.float64],
    max_batch_memory_mb: int,
    scratch_dir: Path | None,
) -> NDArray[np.float32]:
    """Evaluate autosomal Poisson GLM trends scaled by autosomal size factors on sex bins."""
    n_bins, n_sub = int(exposure.shape[0]), int(size_factors.shape[0])
    expected = alloc_f32_matrix(
        n_bins,
        n_sub,
        max_batch_memory_mb,
        scratch_dir=scratch_dir,
        order="F",
        zero_init=True,
    )
    u_idx = np.flatnonzero(usable)
    if u_idx.size == 0 or n_sub == 0:
        return expected

    exp_u = np.asarray(exposure[u_idx], dtype=np.float64)
    n_features = int(design_usable.shape[1])
    sf_f32 = size_factors[np.newaxis, :].astype(np.float32)
    floor_f32 = np.float32(1e-30)
    for r0 in range(0, int(u_idx.size), 32_768):
        r1 = min(int(u_idx.size), r0 + 32_768)
        u_blk, exp_blk = u_idx[r0:r1], exp_u[r0:r1, np.newaxis]
        if n_features == 0:
            lin = np.clip(intercepts[np.newaxis, :], -20.0, 20.0)
            trends = np.maximum((exp_blk * np.exp(lin)).astype(np.float32), floor_f32)
            expected[u_blk, :] = np.maximum(trends * sf_f32, floor_f32)
            continue
        x_blk = design_usable[r0:r1]
        for s0 in range(0, n_sub, 128):
            s1 = min(n_sub, s0 + 128)
            lin = np.clip(
                intercepts[np.newaxis, s0:s1] + x_blk @ coefs[:, s0:s1], -20.0, 20.0
            )
            trends = np.maximum((exp_blk * np.exp(lin)).astype(np.float32), floor_f32)
            expected[u_blk, s0:s1] = np.maximum(trends * sf_f32[:, s0:s1], floor_f32)
    return expected


def _summarize_autosomal_donors(
    counts: NDArray[np.float32],
    recon_expected: NDArray[np.float32],
    surviving_rows: NDArray[np.intp],
    surviving_pids: NDArray[np.uint16],
    n_protos: int,
    max_batch_memory_mb: int,
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """Aggregate surviving autosomal prototype donor medians and counts in bounded RAM."""
    n_surv, n_samples = int(surviving_rows.size), int(counts.shape[1])
    proto_med = np.full((n_protos, n_samples), np.nan, dtype=np.float64)
    proto_cnt = np.zeros((n_protos, n_samples), dtype=np.int64)
    if n_surv == 0 or n_protos == 0 or n_samples == 0:
        return proto_med, proto_cnt

    budget = max(16, int(max_batch_memory_mb)) * 1024 * 1024
    batch_s = max(1, min(n_samples, budget // max(n_surv * 24, 1)))
    for s0 in range(0, n_samples, batch_s):
        s1 = min(n_samples, s0 + batch_s)
        c_blk = np.asarray(counts[:, s0:s1][surviving_rows], dtype=np.float64)
        lam_blk = np.asarray(recon_expected[:, s0:s1][surviving_rows], dtype=np.float64)
        valid = (
            np.isfinite(c_blk) & (c_blk >= 0.0) & np.isfinite(lam_blk) & (lam_blk > 0.0)
        )
        q_blk = np.where(valid, (c_blk + 0.5) / (lam_blk + 0.5), np.nan)
        if n_surv >= 20:
            for j in range(s1 - s0):
                v_col = valid[:, j]
                if int(np.count_nonzero(v_col)) >= 8:
                    q_med = float(np.median(q_blk[v_col, j]))
                    if q_med > 0.0:
                        q_blk[:, j] /= q_med
        med_b, cnt_b = summarize_prototype_donors(
            q_blk, surviving_pids, n_protos=n_protos
        )
        proto_med[:, s0:s1], proto_cnt[:, s0:s1] = med_b, cnt_b
    return proto_med, proto_cnt


def _extract_branch_counts(
    cohort: Cohort,
    selected: NDArray[np.bool_],
    sample_index: NDArray[np.integer],
    branch: str,
    max_batch_memory_mb: int,
    scratch_dir: Path,
) -> NDArray[np.float32]:
    """Slice branch-aligned sample counts with memmap spill protection and coverage check."""
    n_bins, n_sub = int(np.count_nonzero(selected)), int(sample_index.size)
    if n_sub == 0:
        raise ReferenceError(f"branch {branch!r} has no samples")
    full_samples = n_sub == cohort.counts.shape[1] and bool(
        np.array_equal(sample_index, np.arange(cohort.counts.shape[1]))
    )
    if bool(np.all(selected)) and full_samples:
        counts = (
            cohort.counts
            if cohort.counts.dtype == np.float32
            else np.asarray(cohort.counts, dtype=np.float32)
        )
    else:
        sel_idx = np.flatnonzero(selected)
        counts = alloc_cohort_counts(
            n_bins, n_sub, max_batch_memory_mb, scratch_dir=scratch_dir
        )
        for r0 in range(0, n_bins, 32_768):
            r1 = min(n_bins, r0 + 32_768)
            sub_rows = cohort.counts[sel_idx[r0:r1]]
            counts[r0:r1] = (
                sub_rows
                if full_samples
                else np.asarray(sub_rows[:, sample_index], dtype=np.float32)
            )

    col_totals = np.zeros(n_sub, dtype=np.float64)
    for r0 in range(0, n_bins, 32_768):
        col_totals += np.sum(
            counts[r0 : min(n_bins, r0 + 32_768)], axis=0, dtype=np.float64
        )
    if np.any(col_totals <= 0.0):
        if counts is not cohort.counts:
            close_memmap(counts)
        raise ReferenceError(f"branch {branch!r} has a zero-coverage sample")
    return counts


def _fit_branch(
    *,
    branch: str,
    cohort: Cohort,
    sample_index: NDArray[np.integer],
    contig_names: tuple[str, ...],
    config: ReferenceConfig,
    cohort_gc: NDArray[np.float64] | None = None,
    cohort_mappability: NDArray[np.float64] | None = None,
    cohort_n_mask: NDArray[np.bool_] | None = None,
    cohort_gc_quantiles: NDArray[np.float32] | None = None,
    anchor: _AutosomalBranchAnchor | None = None,
    capture_anchor: bool = False,
) -> _BranchFitOutcome:
    """Fit PCA, Prototype Graph, dispersion auto-masking, and arm variance for one branch."""
    selected = np.isin(cohort.contigs, contig_names)
    if not np.any(selected):
        raise ReferenceError(f"branch {branch!r} has no bins")
    n_bins = int(np.count_nonzero(selected))
    is_flat = config.fasta is not None
    scratch_dir = config.prefix.expanduser().parent

    contig_subset = tuple(
        str(c) for c in np.array(cohort.contigs, dtype=object)[selected]
    )
    uniq_c = list(dict.fromkeys(contig_subset))
    c_map = {name: idx for idx, name in enumerate(uniq_c)}
    c_codes = np.array([c_map[c] for c in contig_subset], dtype=np.int32)
    b_starts, b_ends = cohort.starts[selected], cohort.ends[selected]
    b_exp = compute_bin_exposure(b_starts, b_ends, cohort.bin_size)
    b_gc = cohort_gc[selected] if cohort_gc is not None else None
    b_gc_q = cohort_gc_quantiles[selected] if cohort_gc_quantiles is not None else None
    b_map = cohort_mappability[selected] if cohort_mappability is not None else None
    b_n = cohort_n_mask[selected] if cohort_n_mask is not None else None
    b_flen = cohort.ref_frag_len[selected] if cohort.ref_frag_len is not None else None
    b_ep = cohort.ref_ep_rate[selected] if cohort.ref_ep_rate is not None else None
    b_kap = (
        cohort.ref_kappa_frag[selected] if cohort.ref_kappa_frag is not None else None
    )
    b_mapq = (
        cohort.ref_mean_mapq[selected].astype(np.float32, copy=True)
        if (not is_flat and cohort.ref_mean_mapq is not None)
        else None
    )

    counts = (
        np.empty((n_bins, 0), dtype=np.float32)
        if is_flat
        else _extract_branch_counts(
            cohort,
            selected,
            sample_index,
            branch,
            config.max_batch_memory_mb,
            scratch_dir,
        )
    )
    expected: NDArray[np.float32] | None = None
    out_anchor: _AutosomalBranchAnchor | None = None
    dispersion_mask = np.zeros(n_bins, dtype=np.bool_)
    sys_var_log2 = 0.0

    try:
        base_usable = (
            np.ones(n_bins, dtype=np.bool_)
            if is_flat
            else mask_low_coverage_per_contig(counts, c_codes, b_exp)
        )
        if branch == BRANCH_MALE_SEX:
            for idx, cname in enumerate(uniq_c):
                on_c = c_codes == idx
                c_len = cohort.contig_lengths.get(cname, int(np.max(b_ends[on_c])))
                keep_c = par_xtr_mask(on_c, b_starts, b_ends, c_len, contig_name=cname)
                base_usable &= (~on_c) | keep_c
        usable = mask_covariates(
            base_usable,
            gc=b_gc,
            mappability=b_map,
            n_mask=b_n,
            min_mappability=config.min_mappability,
        )
        if not np.any(usable):
            raise ReferenceError(f"branch {branch!r} has no unmasked bins")

        u_idx = np.flatnonzero(usable)
        u_count = int(u_idx.size)
        logger.debug("branch %s: mask kept %d/%d bins", branch, u_count, n_bins)
        cov_mat = _branch_covariate_matrix(usable, b_gc, b_map, b_flen, b_ep, anchor)

        if is_flat:
            b_pca_mean = np.zeros(n_bins, dtype=np.float32)
            b_pca_mean[usable] = np.float32(0.5 if branch == BRANCH_MALE_SEX else 1.0)
            pca_loadings = np.empty((0, u_count), dtype=np.float32)
            b_null_mean = np.zeros(n_bins, dtype=np.float32)
            b_bio_disp = np.zeros(n_bins, dtype=np.float32)
            if anchor is None:
                profiles = build_whitened_subspace_features(
                    pca_loadings,
                    np.empty(0, dtype=np.float64),
                    0.0,
                    covariate_mat=cov_mat,
                )
                pids_u, pweights_u, mdist_u, centroids = fit_prototype_graph(
                    profiles,
                    max_prototypes=2048,
                    top_r=NUM_PROTOTYPES_PER_BIN,
                    threads=config.threads,
                    return_centroids=True,
                )
                if capture_anchor:
                    proto_cnt = np.bincount(
                        pids_u[:, 0].astype(np.intp), minlength=int(centroids.shape[0])
                    )
                    out_anchor = _AutosomalBranchAnchor(
                        u_count_auto=u_count,
                        auto_usable=usable.copy(),
                        auto_gc=b_gc,
                        auto_map=b_map,
                        auto_frag_len=b_flen,
                        auto_ep_rate=b_ep,
                        centroids=centroids,
                        valid_centroids=proto_cnt > 0,
                        sys_var_log2=0.0,
                        pca_rank=0,
                        singular_values=np.empty(0, dtype=np.float64),
                        mp_sigma=0.0,
                        pca_scores=np.empty((0, 0), dtype=np.float64),
                    )
            else:
                profiles = _build_anchored_profiles(
                    pca_loadings, b_pca_mean, usable, cov_mat, anchor
                )
                pids_u, pweights_u, mdist_u = assign_bins_to_prototypes(
                    profiles,
                    anchor.centroids,
                    top_r=NUM_PROTOTYPES_PER_BIN,
                    valid_centroids=anchor.valid_centroids,
                    threads=config.threads,
                )
        else:
            sf: NDArray[np.float64] | None = None
            basis_params: ExogenousBasisParams | None = None
            intercepts: NDArray[np.float64] | None = None
            coefs: NDArray[np.float64] | None = None
            centroids_c: NDArray[np.float32] | None = None
            if anchor is None:
                sf = estimate_size_factors(
                    counts, mask=usable, contigs=c_codes, starts=b_starts, ends=b_ends
                )
                design_u, basis_params = build_exogenous_covariate_basis(
                    usable,
                    bin_size=cohort.bin_size,
                    gc=b_gc,
                    gc_quantiles=b_gc_q,
                    mappability=b_map,
                    ref_frag_len=b_flen,
                    ref_ep_rate=b_ep,
                    return_params=True,
                )
                expected, intercepts, coefs = fit_poisson_covariate_trends(
                    counts,
                    sf,
                    b_exp,
                    usable,
                    design_u,
                    threads=config.threads,
                    max_batch_memory_mb=config.max_batch_memory_mb,
                    scratch_dir=scratch_dir,
                    return_coefs=True,
                )
                expected *= sf[np.newaxis, :].astype(np.float32)
                pre_mask = _pre_pca_repeat_outlier_mask(
                    counts, expected, usable, kappa_frag=b_kap
                )
                if np.any(pre_mask):
                    usable = usable & ~pre_mask
                    u_idx = np.flatnonzero(usable)
                    u_count = int(u_idx.size)
                    cov_mat = _branch_covariate_matrix(
                        usable, b_gc, b_map, b_flen, b_ep, anchor
                    )
                    logger.debug(
                        "branch %s: pre-PCA repeat mask excluded %d bins (%d remain)",
                        branch,
                        int(np.count_nonzero(pre_mask)),
                        u_count,
                    )
                pca_res = fit_whitened_pca(
                    counts,
                    expected,
                    usable,
                    max_components=config.pca_components,
                    threads=config.threads,
                )
                profiles = build_whitened_subspace_features(
                    pca_res.loadings,
                    pca_res.singular_values,
                    pca_res.mp_sigma,
                    covariate_mat=cov_mat,
                    fallback_rate=pca_res.mean_rate[usable],
                )
                pids_u, pweights_u, mdist_u, centroids_c = fit_prototype_graph(
                    profiles,
                    max_prototypes=2048,
                    top_r=NUM_PROTOTYPES_PER_BIN,
                    threads=config.threads,
                    return_centroids=True,
                )
                pca_rank = int(pca_res.loadings.shape[0])
                ext_med: NDArray[np.float64] | None = None
                ext_cnt: NDArray[np.int64] | None = None
            else:
                if (
                    anchor.basis_params is None
                    or anchor.intercepts is None
                    or anchor.coefs is None
                    or anchor.size_factors is None
                    or anchor.proto_med_auto is None
                    or anchor.proto_cnt_auto is None
                ):
                    raise ReferenceError(
                        "cohort sex-branch fitting requires a cohort autosomal anchor"
                    )
                design_sex = anchor.basis_params.transform(
                    usable,
                    gc=b_gc,
                    gc_quantiles=b_gc_q,
                    mappability=b_map,
                    ref_frag_len=b_flen,
                    ref_ep_rate=b_ep,
                )
                expected = _evaluate_anchored_expected(
                    b_exp,
                    usable,
                    design_sex,
                    anchor.intercepts[sample_index],
                    anchor.coefs[:, sample_index],
                    anchor.size_factors[sample_index],
                    config.max_batch_memory_mb,
                    scratch_dir,
                )
                auto_scores_sub = anchor.pca_scores[:, sample_index]
                sex_mean, sex_loadings = fit_cross_projected_pca_loadings(
                    counts, expected, usable, auto_scores_sub, threads=config.threads
                )
                profiles = _build_anchored_profiles(
                    sex_loadings, sex_mean, usable, cov_mat, anchor
                )
                pids_u, pweights_u, mdist_u = assign_bins_to_prototypes(
                    profiles,
                    anchor.centroids,
                    top_r=NUM_PROTOTYPES_PER_BIN,
                    valid_centroids=anchor.valid_centroids,
                    threads=config.threads,
                )
                pca_res = WhitenedPCAResult(
                    mean_rate=sex_mean,
                    loadings=sex_loadings,
                    singular_values=anchor.singular_values,
                    mp_sigma=anchor.mp_sigma,
                    scores=auto_scores_sub,
                )
                pca_rank = anchor.pca_rank
                ext_med = anchor.proto_med_auto[:, sample_index]
                ext_cnt = anchor.proto_cnt_auto[:, sample_index]

            b_pca_mean, pca_loadings = pca_res.mean_rate, pca_res.loadings
            recon_expected = reconstruct_whitened_pca_expected(
                expected, usable, pca_res, out=expected
            )
            b_null_mean, b_bio_disp, sys_var_log2, dispersion_mask = (
                calibrate_prototype_dispersion(
                    counts,
                    recon_expected,
                    c_codes,
                    usable,
                    pids_u,
                    pweights_u,
                    pca_rank=pca_rank,
                    starts=b_starts,
                    ends=b_ends,
                    kappa_frag=b_kap,
                    external_proto_med=ext_med,
                    external_proto_cnt=ext_cnt,
                    max_batch_memory_mb=config.max_batch_memory_mb,
                    scratch_dir=scratch_dir,
                    threads=config.threads,
                )
            )
            if anchor is None and capture_anchor and centroids_c is not None:
                surviving_u = ~dispersion_mask[u_idx]
                m_protos = int(centroids_c.shape[0])
                proto_cnt = np.bincount(
                    pids_u[surviving_u, 0].astype(np.intp), minlength=m_protos
                )
                proto_med_auto, proto_cnt_auto = _summarize_autosomal_donors(
                    counts,
                    recon_expected,
                    u_idx[surviving_u],
                    pids_u[surviving_u],
                    m_protos,
                    config.max_batch_memory_mb,
                )
                out_anchor = _AutosomalBranchAnchor(
                    u_count_auto=u_count,
                    auto_usable=usable.copy(),
                    auto_gc=b_gc,
                    auto_map=b_map,
                    auto_frag_len=b_flen,
                    auto_ep_rate=b_ep,
                    centroids=centroids_c,
                    valid_centroids=proto_cnt > 0,
                    sys_var_log2=float(sys_var_log2),
                    pca_rank=pca_rank,
                    singular_values=pca_res.singular_values,
                    mp_sigma=pca_res.mp_sigma,
                    pca_scores=pca_res.scores,
                    auto_mean_rate_u=pca_res.mean_rate[usable].copy(),
                    size_factors=sf,
                    basis_params=basis_params,
                    intercepts=intercepts,
                    coefs=coefs,
                    proto_med_auto=proto_med_auto,
                    proto_cnt_auto=proto_cnt_auto,
                )
    finally:
        close_memmap(expected)
        if not is_flat and counts is not cohort.counts:
            close_memmap(counts)

    n_disp_masked = int(np.count_nonzero(dispersion_mask))
    usable_final = usable & (~dispersion_mask)
    if not np.any(usable_final):
        raise ReferenceError(
            f"branch {branch!r} has no unmasked bins after dispersion auto-masking"
        )
    surviving_u = ~dispersion_mask[u_idx]
    final_idx = u_idx[surviving_u]

    if n_disp_masked > 0:
        b_pca_mean = b_pca_mean.copy()
        b_pca_mean[~usable_final] = np.float32(0.0)
        b_null_mean = b_null_mean.copy()
        b_null_mean[~usable_final] = np.float32(0.0)
        b_bio_disp = b_bio_disp.copy()
        b_bio_disp[~usable_final] = np.float32(0.0)
    if b_mapq is not None:
        b_mapq[~usable_final] = np.float32(-1.0)

    if (
        anchor is not None
        and not is_flat
        and (
            int(sample_index.size) < 3
            or not _has_arm_sys_var_blocks(c_codes, b_starts, b_ends, usable_final)
        )
    ):
        sys_var_log2 = anchor.sys_var_log2

    raw_rank = anchor.pca_rank if anchor is not None else int(pca_loadings.shape[0])
    full_ld: NDArray[np.float32] | None = None
    if raw_rank > 0:
        full_ld = np.zeros((n_bins, raw_rank), dtype=np.float32)
        full_ld[final_idx] = pca_loadings[:, surviving_u].T.astype(np.float32)

    full_pids = np.zeros((n_bins, NUM_PROTOTYPES_PER_BIN), dtype=np.uint16)
    full_pids[final_idx] = pids_u[surviving_u]
    full_pweights = np.zeros((n_bins, NUM_PROTOTYPES_PER_BIN), dtype=np.float16)
    full_pweights[final_idx] = pweights_u[surviving_u]
    b_mean_dist = np.zeros(n_bins, dtype=np.float32)
    b_mean_dist[final_idx] = mdist_u[surviving_u]

    fit = BranchFitArrays(
        branch=branch,
        contigs=contig_subset,
        starts=b_starts,
        ends=b_ends,
        masked=~usable_final,
        gc=b_gc,
        mappability=b_map,
        gc_quantiles=b_gc_q,
        ref_frag_len=b_flen,
        ref_ep_rate=b_ep,
        pca_mean=b_pca_mean,
        pca_loadings=full_ld,
        proto_ids=full_pids,
        proto_weights=full_pweights,
        mean_distance=b_mean_dist,
        null_mean=b_null_mean,
        bio_dispersion=b_bio_disp,
        ref_mean_mapq=b_mapq,
    )
    return _BranchFitOutcome(
        fit=fit,
        pca_rank=raw_rank,
        sys_var_log2=float(sys_var_log2),
        dispersion_masked=n_disp_masked,
        anchor=out_anchor,
    )


def fit_cnv_branches(
    cohort: Cohort,
    *,
    config: ReferenceConfig,
    is_flat: bool,
    autosomes: tuple[str, ...],
    sex_contigs: tuple[str, ...],
    signal: str | None,
    sexes: tuple[SexLabel, ...] | None,
    inference: SexInference | None,
    cohort_gc: NDArray[np.float64] | None,
    cohort_map: NDArray[np.float64] | None,
    cohort_n_mask: NDArray[np.bool_] | None,
    cohort_gc_q: NDArray[np.float32] | None,
) -> CnvBranchFitResult:
    """Fit autosomal first, then anchor optional female_sex and germline male_sex CNV branches."""
    n_samples = int(cohort.counts.shape[1])
    sex_specs: list[tuple[str, NDArray[np.integer], tuple[str, ...]]] = []
    female_contigs = tuple(
        c for c in sex_contigs if c != signal and normalize_chr(c) != "Y"
    )
    if is_flat and sex_contigs:
        empty_idx = np.empty(0, dtype=np.int64)
        if female_contigs:
            sex_specs.append((BRANCH_FEMALE_SEX, empty_idx, female_contigs))
        if config.mode != "prenatal":
            sex_specs.append((BRANCH_MALE_SEX, empty_idx, sex_contigs))
    elif not is_flat and sex_contigs and sexes is not None:
        labels = np.asarray(sexes)
        clean = (
            ~inference.quarantined_mask
            if (
                inference is not None
                and inference.quarantined_mask.shape == (n_samples,)
            )
            else np.ones(n_samples, dtype=np.bool_)
        )
        if (
            female_contigs
            and (female_indices := np.flatnonzero((labels == "female") & clean)).size
            >= config.min_sex_group_size
        ):
            sex_specs.append((BRANCH_FEMALE_SEX, female_indices, female_contigs))
        if (
            config.mode != "prenatal"
            and (male_indices := np.flatnonzero((labels == "male") & clean)).size
            >= config.min_sex_group_size
        ):
            sex_specs.append((BRANCH_MALE_SEX, male_indices, sex_contigs))

    outcomes: list[_BranchFitOutcome] = []
    auto_anchor: _AutosomalBranchAnchor | None = None
    for b_name, s_idx, c_names in [
        (BRANCH_AUTOSOMAL, np.arange(n_samples), autosomes),
        *sex_specs,
    ]:
        out = _fit_branch(
            branch=b_name,
            cohort=cohort,
            sample_index=s_idx,
            contig_names=c_names,
            config=config,
            cohort_gc=cohort_gc,
            cohort_mappability=cohort_map,
            cohort_n_mask=cohort_n_mask,
            cohort_gc_quantiles=cohort_gc_q,
            anchor=None if b_name == BRANCH_AUTOSOMAL else auto_anchor,
            capture_anchor=(b_name == BRANCH_AUTOSOMAL and bool(sex_specs)),
        )
        outcomes.append(out)
        if b_name == BRANCH_AUTOSOMAL:
            auto_anchor = out.anchor

    branch_pca_ranks = {out.fit.branch: out.pca_rank for out in outcomes}
    branch_sys_var_log2 = {out.fit.branch: out.sys_var_log2 for out in outcomes}
    repeat_mask_summary: dict[str, int] | None = None
    if not is_flat:
        repeat_mask_summary = {
            out.fit.branch: out.dispersion_masked for out in outcomes
        }
        repeat_mask_summary["total"] = sum(out.dispersion_masked for out in outcomes)

    return CnvBranchFitResult(
        branches=tuple(out.fit for out in outcomes),
        branch_pca_ranks=branch_pca_ranks,
        branch_sys_var_log2=branch_sys_var_log2,
        repeat_mask_summary=repeat_mask_summary,
    )
