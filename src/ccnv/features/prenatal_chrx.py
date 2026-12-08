"""Zero-inclusive Poisson covariate chrX normalization and 100 kb usable-mask coarsening."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Final

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from numpy.typing import NDArray

from ccnv.features.binning import (
    align_grid_indices,
    align_sample_to_grid_indices,
    compute_bin_exposure,
    rebin_counts,
)
from ccnv.features.covariates import (
    decode_opt_sentinel_track,
    mask_covariates,
    table_col_np,
)
from ccnv.features.prenatal_grid import (
    _EXCLUDED_PRENATAL_AUTOSOMES,
    _TrackOverrides,
    rebin_track_1d,
    resolve_ffy_bin_size,
)
from ccnv.features.rebinning import rebin_sample_buffers
from ccnv.models import (
    BRANCH_AUTOSOMAL,
    BRANCH_FEMALE_SEX,
    NUM_GC_QUANTILES,
    BranchFitArrays,
    ContigLookup,
    PrenatalModelMetadata,
    SampleBuffers,
    SampleMetadata,
    decode_dictionary_contigs,
    fixed_size_list_to_numpy,
    normalize_chr,
)
from ccnv.stats.regression import (
    build_exogenous_covariate_basis,
    fit_poisson_covariate_trends,
)
from ccnv.stats.superblocks import estimate_superblock_scales

__all__ = [
    "build_100k_chrx_usable_mask_from_cohort",
    "build_100k_chrx_usable_mask_from_ref",
    "calibrate_female_chrx_cov_mean",
    "coarsen_usable_mask_to_grid",
    "compute_covariate_chrx_ratio",
]

_CHRX_COV_COLS: Final[frozenset[str]] = frozenset(
    {
        "contig",
        "start",
        "end",
        "masked",
        "gc",
        "mappability",
        "gc_quantiles",
        "ref_frag_len",
        "ref_ep_rate",
        "pca_mean",
    }
)


def _compute_zero_inclusive_chrx_ratio(
    cts: NDArray[np.float64],
    ref_c: Sequence[str],
    ref_s: NDArray[np.int64],
    ref_e: NDArray[np.int64],
    ref_bin: int,
    ref_masked: NDArray[np.bool_],
    ref_gc: NDArray[np.float64] | None,
    ref_map: NDArray[np.float64] | None,
    ref_gc_q: NDArray[np.float32] | None,
    ref_flen: NDArray[np.float32] | None,
    ref_ep: NDArray[np.float32] | None,
    ref_pca_mean: NDArray[np.float64],
    hit: NDArray[np.bool_],
    *,
    min_mappability: float = 0.5,
) -> float | None:
    """Compute zero-inclusive Poisson covariate chrX/autosome rate ratio."""
    if ref_gc is None or not np.any(np.isfinite(ref_gc) & (ref_gc > 0.0)):
        return None
    norm_c = [normalize_chr(c) for c in ref_c]
    is_x = np.array([c == "X" for c in norm_c], dtype=np.bool_)
    is_auto = ~is_x & ~np.isin(norm_c, list(_EXCLUDED_PRENATAL_AUTOSOMES))
    cov_usable = mask_covariates(
        ~ref_masked, gc=ref_gc, mappability=ref_map, min_mappability=min_mappability
    )
    active_cov = cov_usable & hit & np.isfinite(cts) & (cts >= 0.0)
    fit_mask = active_cov & is_auto
    if (
        int(np.count_nonzero(fit_mask)) < 4
        or int(np.count_nonzero(active_cov & is_x)) < 2
        or float(np.sum(cts[fit_mask])) <= 0.0
    ):
        return None

    exp = compute_bin_exposure(ref_s, ref_e, ref_bin)
    eff_exp = exp.astype(np.float64) * np.where(
        np.isfinite(ref_pca_mean) & (ref_pca_mean > 0.0), ref_pca_mean, 1.0
    )
    design_u = build_exogenous_covariate_basis(
        active_cov,
        bin_size=ref_bin,
        gc=ref_gc,
        gc_quantiles=ref_gc_q,
        mappability=ref_map,
        ref_frag_len=ref_flen,
        ref_ep_rate=ref_ep,
    )
    _, c_ids = np.unique(norm_c, return_inverse=True)
    t_mu = fit_poisson_covariate_trends(
        cts,
        np.array([1.0], dtype=np.float64),
        eff_exp,
        active_cov,
        design_u,
        fit_mask=fit_mask,
    )[:, 0].astype(np.float64)
    s_test = float(
        estimate_superblock_scales(
            cts, c_ids, usable=fit_mask, bin_size=ref_bin, reference=t_mu
        )[0]
    )
    e0 = s_test * t_mu
    u_x = active_cov & is_x & np.isfinite(e0) & (e0 > 0.0)
    u_a = fit_mask & np.isfinite(e0) & (e0 > 0.0)
    if not np.any(u_x) or not np.any(u_a):
        return None
    sum_ex = float(np.sum(e0[u_x]))
    sum_ea = float(np.sum(e0[u_a]))
    sum_ca = float(np.sum(cts[u_a]))
    if sum_ex <= 0.0 or sum_ea <= 0.0 or sum_ca <= 0.0:
        return None
    sum_cx = float(np.sum(cts[u_x]))
    return float((sum_cx / sum_ex) / (sum_ca / sum_ea))


def compute_covariate_chrx_ratio(
    sample: SampleBuffers,
    reference_table: pa.Table,
    pm: PrenatalModelMetadata,
    *,
    overrides: _TrackOverrides = (None, None, None),
    min_mappability: float = 0.5,
) -> float | None:
    """Compute autosomal-anchored Poisson covariate-normalized chrX ratio mapped to reference scale."""
    if not _CHRX_COV_COLS.issubset(reference_table.column_names):
        return None
    b_col = reference_table.column("branch")
    auto_tbl = reference_table.filter(pc.equal(b_col, BRANCH_AUTOSOMAL))
    fem_tbl = reference_table.filter(pc.equal(b_col, BRANCH_FEMALE_SEX))
    if auto_tbl.num_rows == 0 or fem_tbl.num_rows == 0:
        return None
    comb = pa.concat_tables([auto_tbl, fem_tbl])
    ref_c = list(decode_dictionary_contigs(comb.column("contig")))
    ref_s = table_col_np(comb, "start", np.int64)
    ref_e = table_col_np(comb, "end", np.int64)
    ref_masked = table_col_np(comb, "masked", np.bool_)
    ref_pca_mean = table_col_np(comb, "pca_mean", np.float64)
    ref_gc = decode_opt_sentinel_track(comb, "gc", np.float64)
    ref_map = decode_opt_sentinel_track(comb, "mappability", np.float64)
    ref_flen = decode_opt_sentinel_track(comb, "ref_frag_len", np.float32)
    ref_ep = decode_opt_sentinel_track(comb, "ref_ep_rate", np.float32)

    gc_q_a = auto_tbl.column("gc_quantiles").combine_chunks()
    gc_q_f = fem_tbl.column("gc_quantiles").combine_chunks()
    ref_gc_q: NDArray[np.float32] | None = None
    if gc_q_a.null_count < auto_tbl.num_rows and gc_q_f.null_count < fem_tbl.num_rows:
        raw_q = fixed_size_list_to_numpy(
            comb.column("gc_quantiles").combine_chunks(), NUM_GC_QUANTILES, np.float32
        )
        if np.any(np.isfinite(raw_q) & (raw_q >= 0.0)):
            ref_gc_q = raw_q

    ref_bin = resolve_ffy_bin_size(reference_table, ref_s, ref_e, sample.meta.bin_size)
    bufs_ref = (
        sample
        if sample.meta.bin_size == ref_bin
        else rebin_sample_buffers(sample, ref_bin)
    )
    idx = align_sample_to_grid_indices(
        bufs_ref.meta, ref_c, ref_s, ref_e, allow_alias=True
    )
    hit = idx >= 0
    gc_ovr, map_ovr, nmask_ovr = (
        rebin_track_1d(ov, sample.meta, bufs_ref.meta) for ov in overrides
    )
    if gc_ovr is not None:
        ref_gc = (
            np.full(len(ref_c), np.nan, dtype=np.float64)
            if ref_gc is None
            else ref_gc.copy()
        )
        g_val = gc_ovr[idx[hit]].astype(np.float64)
        ref_gc[hit] = np.where(np.isnan(g_val) | (g_val >= 0.0), g_val, ref_gc[hit])
        ref_gc_q = None
    if map_ovr is not None:
        ref_map = (
            np.full(len(ref_c), np.nan, dtype=np.float64)
            if ref_map is None
            else ref_map.copy()
        )
        m_val = map_ovr[idx[hit]].astype(np.float64)
        ref_map[hit] = np.where(np.isnan(m_val) | (m_val >= 0.0), m_val, ref_map[hit])
    if nmask_ovr is not None:
        ref_masked = ref_masked.copy()
        n_val = nmask_ovr[idx[hit]]
        ref_masked[hit] |= np.isfinite(n_val) & (n_val >= 0.5)

    cts = np.zeros(len(ref_c), dtype=np.float64)
    cts[hit] = np.asarray(bufs_ref.count, dtype=np.float64)[idx[hit]]
    rx_cov = _compute_zero_inclusive_chrx_ratio(
        cts,
        ref_c,
        ref_s,
        ref_e,
        ref_bin,
        ref_masked,
        ref_gc,
        ref_map,
        ref_gc_q,
        ref_flen,
        ref_ep,
        ref_pca_mean,
        hit,
        min_mappability=min_mappability,
    )
    if rx_cov is None:
        return None
    base_cov = (
        pm.female_chrx_cov_mean
        if (pm.female_chrx_cov_mean is not None and pm.female_chrx_cov_mean > 0.0)
        else pm.female_chrx_ratio_mean
    )
    return float(
        pm.female_chrx_ratio_mean
        + (rx_cov / max(float(base_cov), 1e-6) - 1.0) * (-2.0 * float(pm.alpha_1))
    )


def calibrate_female_chrx_cov_mean(
    female_pooled_counts: NDArray[np.float64] | None,
    cohort_contigs: Sequence[str],
    cohort_starts: NDArray[np.int64],
    cohort_ends: NDArray[np.int64],
    bin_size: int,
    auto_fit: BranchFitArrays | None,
    fem_fit: BranchFitArrays | None,
    *,
    min_mappability: float = 0.5,
) -> float | None:
    """Calibrate expected female zero-inclusive covariate chrX/autosome ratio on pooled controls."""
    if (
        female_pooled_counts is None
        or auto_fit is None
        or fem_fit is None
        or auto_fit.num_rows == 0
        or fem_fit.num_rows == 0
    ):
        return None

    ref_c = (*auto_fit.contigs, *fem_fit.contigs)
    ref_s = np.concatenate(
        [
            np.asarray(auto_fit.starts, dtype=np.int64),
            np.asarray(fem_fit.starts, dtype=np.int64),
        ]
    )
    ref_e = np.concatenate(
        [
            np.asarray(auto_fit.ends, dtype=np.int64),
            np.asarray(fem_fit.ends, dtype=np.int64),
        ]
    )
    ref_masked = np.concatenate(
        [
            np.asarray(auto_fit.masked, dtype=np.bool_),
            np.asarray(fem_fit.masked, dtype=np.bool_),
        ]
    )
    idx = align_grid_indices(
        cohort_contigs,
        cohort_starts,
        cohort_ends,
        ref_c,
        ref_s,
        ref_e,
        allow_alias=True,
    )
    hit = idx >= 0
    cts = np.zeros(len(ref_c), dtype=np.float64)
    cts[hit] = np.asarray(female_pooled_counts, dtype=np.float64)[idx[hit]]

    ref_gc = (
        np.concatenate(
            [
                np.asarray(auto_fit.gc, dtype=np.float64),
                np.asarray(fem_fit.gc, dtype=np.float64),
            ]
        )
        if (auto_fit.gc is not None and fem_fit.gc is not None)
        else None
    )
    ref_map = (
        np.concatenate(
            [
                np.asarray(auto_fit.mappability, dtype=np.float64),
                np.asarray(fem_fit.mappability, dtype=np.float64),
            ]
        )
        if (auto_fit.mappability is not None and fem_fit.mappability is not None)
        else None
    )
    ref_gc_q = (
        np.concatenate(
            [
                np.asarray(auto_fit.gc_quantiles, dtype=np.float32),
                np.asarray(fem_fit.gc_quantiles, dtype=np.float32),
            ],
            axis=0,
        )
        if (auto_fit.gc_quantiles is not None and fem_fit.gc_quantiles is not None)
        else None
    )
    ref_flen = (
        np.concatenate(
            [
                np.asarray(auto_fit.ref_frag_len, dtype=np.float32),
                np.asarray(fem_fit.ref_frag_len, dtype=np.float32),
            ]
        )
        if (auto_fit.ref_frag_len is not None and fem_fit.ref_frag_len is not None)
        else None
    )
    ref_ep = (
        np.concatenate(
            [
                np.asarray(auto_fit.ref_ep_rate, dtype=np.float32),
                np.asarray(fem_fit.ref_ep_rate, dtype=np.float32),
            ]
        )
        if (auto_fit.ref_ep_rate is not None and fem_fit.ref_ep_rate is not None)
        else None
    )
    auto_pm = (
        np.asarray(auto_fit.pca_mean, dtype=np.float64)
        if auto_fit.pca_mean is not None
        else np.ones(auto_fit.num_rows, dtype=np.float64)
    )
    fem_pm = (
        np.asarray(fem_fit.pca_mean, dtype=np.float64)
        if fem_fit.pca_mean is not None
        else np.ones(fem_fit.num_rows, dtype=np.float64)
    )
    ref_pca_mean = np.concatenate([auto_pm, fem_pm])

    rx_cov = _compute_zero_inclusive_chrx_ratio(
        cts,
        ref_c,
        ref_s,
        ref_e,
        bin_size,
        ref_masked,
        ref_gc,
        ref_map,
        ref_gc_q,
        ref_flen,
        ref_ep,
        ref_pca_mean,
        hit,
        min_mappability=min_mappability,
    )
    if rx_cov is None or not math.isfinite(rx_cov) or rx_cov <= 0.0:
        return None
    return float(rx_cov)


def coarsen_usable_mask_to_grid(
    usable_src: NDArray[np.bool_],
    src_contigs: Sequence[str],
    src_starts: NDArray[np.int64],
    src_ends: NDArray[np.int64],
    dst_contigs: Sequence[str],
    dst_starts: NDArray[np.int64],
    dst_ends: NDArray[np.int64],
) -> NDArray[np.bool_]:
    """Coarsen a fine-grid boolean usable mask onto destination intervals using a 50 percent overlap threshold."""
    n_dst = len(dst_contigs)
    out = np.ones(n_dst, dtype=np.bool_)
    if n_dst == 0 or len(src_contigs) == 0:
        return out

    u_arr = np.asarray(usable_src, dtype=np.bool_)
    s_s_all = np.asarray(src_starts, dtype=np.int64)
    s_e_all = np.asarray(src_ends, dtype=np.int64)
    d_s_all = np.asarray(dst_starts, dtype=np.int64)
    d_e_all = np.asarray(dst_ends, dtype=np.int64)
    src_c_arr = np.asarray(src_contigs, dtype=object)
    dst_c_arr = np.asarray(dst_contigs, dtype=object)
    lookup = ContigLookup.from_names(dict.fromkeys(str(c) for c in src_c_arr))

    for d_name in dict.fromkeys(str(c) for c in dst_c_arr):
        s_name = d_name if d_name in lookup.exact else lookup.resolve(d_name)
        if s_name is None:
            continue
        s_idx = np.flatnonzero(src_c_arr == s_name)
        d_idx = np.flatnonzero(dst_c_arr == d_name)
        if s_idx.size == 0 or d_idx.size == 0:
            continue
        if s_idx.size > 1 and bool(np.any(s_s_all[s_idx[1:]] < s_s_all[s_idx[:-1]])):
            s_idx = s_idx[np.argsort(s_s_all[s_idx], kind="mergesort")]
        if d_idx.size > 1 and bool(np.any(d_s_all[d_idx[1:]] < d_s_all[d_idx[:-1]])):
            d_idx = d_idx[np.argsort(d_s_all[d_idx], kind="mergesort")]

        s_s, s_e = s_s_all[s_idx], s_e_all[s_idx]
        d_s, d_e = d_s_all[d_idx], d_e_all[d_idx]
        s_span = np.maximum(s_e - s_s, 0).astype(np.float64)
        u_bp = u_arr[s_idx].astype(np.float64) * s_span
        if (
            s_s[0] == d_s[0]
            and s_e[-1] == d_e[-1]
            and bool(np.array_equal(s_s[1:], s_e[:-1]))
        ):
            dst_usable = rebin_counts(s_s, s_e, u_bp, d_s, d_e)
            d_span = np.maximum(d_e - d_s, 1).astype(np.float64)
            out[d_idx] = (dst_usable / d_span) >= 0.5
        else:
            for k_pos, dst_row in enumerate(d_idx):
                ov = np.maximum(
                    0, np.minimum(s_e, d_e[k_pos]) - np.maximum(s_s, d_s[k_pos])
                ).astype(np.float64)
                cov_bp = float(np.sum(ov))
                if cov_bp > 0.0:
                    out[dst_row] = (
                        float(np.sum(ov * u_arr[s_idx].astype(np.float64))) / cov_bp
                    ) >= 0.5
    return out


def build_100k_chrx_usable_mask_from_cohort(
    c_5k: Sequence[str],
    s_5k: NDArray[np.int64],
    e_5k: NDArray[np.int64],
    cohort_gc: NDArray[np.floating] | None,
    cohort_mappability: NDArray[np.floating] | None,
    cohort_n_mask: NDArray[np.bool_] | None,
    c_100k: Sequence[str],
    s_100k: NDArray[np.int64],
    e_100k: NDArray[np.int64],
    *,
    min_mappability: float = 0.5,
) -> NDArray[np.bool_] | None:
    """Build a 100 kb usable mask from 5 kb cohort GC, mappability, and N-mask tracks."""
    if cohort_gc is None and cohort_mappability is None and cohort_n_mask is None:
        return None
    usable_5k = mask_covariates(
        np.ones(len(c_5k), dtype=np.bool_),
        gc=cohort_gc,
        mappability=cohort_mappability,
        n_mask=cohort_n_mask,
        min_mappability=min_mappability,
    )
    return coarsen_usable_mask_to_grid(
        usable_5k, c_5k, s_5k, e_5k, c_100k, s_100k, e_100k
    )


def build_100k_chrx_usable_mask_from_ref(
    reference_table: pa.Table,
    sample_meta: SampleMetadata,
    sample_5k_meta: SampleMetadata,
    c_100k: Sequence[str],
    s_100k: NDArray[np.int64],
    e_100k: NDArray[np.int64],
    *,
    n_mask_override: NDArray[np.bool_] | None = None,
    mappability_override: NDArray[np.floating] | None = None,
    min_mappability: float = 0.5,
) -> NDArray[np.bool_] | None:
    """Build a 100 kb usable mask from reference female_sex bins and optional CLI track overrides."""
    if "branch" not in reference_table.column_names:
        return None
    fem_tbl = reference_table.filter(
        pc.equal(reference_table.column("branch"), BRANCH_FEMALE_SEX)
    )
    if fem_tbl.num_rows == 0:
        return None
    fem_c = decode_dictionary_contigs(fem_tbl.column("contig"))
    fem_s = table_col_np(fem_tbl, "start", np.int64)
    fem_e = table_col_np(fem_tbl, "end", np.int64)
    usable = ~table_col_np(fem_tbl, "masked", np.bool_).copy()

    if n_mask_override is not None or mappability_override is not None:
        idx = align_sample_to_grid_indices(
            sample_5k_meta, fem_c, fem_s, fem_e, allow_alias=True
        )
        hit = idx >= 0
        if n_mask_override is not None and np.any(hit):
            n_ov = rebin_track_1d(
                np.asarray(n_mask_override, dtype=np.float64),
                sample_meta,
                sample_5k_meta,
            )
            if n_ov is not None:
                n_val = n_ov[idx[hit]]
                usable[hit] &= ~(np.isfinite(n_val) & (n_val >= 0.5))
        if mappability_override is not None and np.any(hit):
            map_ov = rebin_track_1d(mappability_override, sample_meta, sample_5k_meta)
            if map_ov is not None:
                m_val = map_ov[idx[hit]]
                covered = m_val >= 0.0
                usable[hit] &= np.where(
                    covered,
                    np.isfinite(m_val) & (m_val >= min_mappability),
                    np.where(np.isnan(m_val), False, True),
                )

    return coarsen_usable_mask_to_grid(
        usable, fem_c, fem_s, fem_e, c_100k, s_100k, e_100k
    )
