"""Grid alignment, covariate normalization, and 100 kb profile helpers for prenatal pipelines."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from numpy.typing import NDArray

from ccnv.features.binning import (
    align_grid_indices,
    align_sample_to_grid_indices,
    bin_intervals,
    compute_bin_exposure,
    rebin_counts,
)
from ccnv.features.covariates import mask_covariates
from ccnv.features.rebinning import rebin_sample_buffers
from ccnv.models import (
    BRANCH_AUTOSOMAL,
    BRANCH_FEMALE_SEX,
    NUM_GC_QUANTILES,
    FetalFractionResult,
    PredictError,
    PrenatalModelMetadata,
    SampleBuffers,
    SampleMetadata,
    SchemaError,
    decode_dictionary_contigs,
    decode_metadata,
    fixed_size_list_to_numpy,
    is_autosome_name,
    normalize_chr,
    reconstruct_sample_grid,
    unique_dictionary_contigs,
)
from ccnv.stats.neighbors import (
    exact_poisson_log2_jensen_bias,
    exact_poisson_log_variance,
    squeeze_var,
)
from ccnv.stats.pca import project_huber_pca_wave
from ccnv.stats.prenatal_math import (
    compute_autosomal_density,
    fuse_active_fetal_fraction_student_t4,
)
from ccnv.stats.regression import (
    build_exogenous_covariate_basis,
    fit_poisson_covariate_trends,
)
from ccnv.stats.superblocks import estimate_superblock_scales

__all__ = [
    "PreparedMSYSample",
    "col_f64",
    "col_i64",
    "compute_5k_msy_exposure",
    "compute_100k_profiles",
    "compute_covariate_chrx_ratio",
    "estimate_msy_bio_dispersion",
    "extract_ref_contig_roles",
    "fit_sample_gc_exponent",
    "prepare_5k_msy_sample",
    "prepare_covariate_multipliers",
    "rebin_track_1d",
    "resolve_5k_covariates",
    "resolve_chry_anchor_ff",
    "resolve_contig_masks",
    "resolve_ffy_bin_size",
    "sample_grid",
    "shrink_msy_bin_yield",
]

_EXCLUDED_PRENATAL_AUTOSOMES: Final[frozenset[str]] = frozenset(("13", "18", "21"))
_ContigRoles = tuple[tuple[str, ...] | None, tuple[str, ...] | None, str | None]
_TrackOverrides = tuple[
    NDArray[np.floating] | None,
    NDArray[np.floating] | None,
    NDArray[np.bool_] | None,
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


def col_f64(table: pa.Table, name: str) -> NDArray[np.float64]:
    """Extract a PyArrow table column as a float64 NumPy array."""
    return np.asarray(
        table.column(name).to_numpy(zero_copy_only=False), dtype=np.float64
    )


def col_i64(table: pa.Table, name: str) -> NDArray[np.int64]:
    """Extract a PyArrow table column as an int64 NumPy array."""
    return np.asarray(table.column(name).to_numpy(zero_copy_only=False), dtype=np.int64)


def sample_grid(
    meta: SampleMetadata,
) -> tuple[list[str], NDArray[np.int64], NDArray[np.int64]]:
    """Reconstruct ordered contig names and int64 interval coordinates from sample metadata."""
    codes, names, starts_u32, ends_u32 = reconstruct_sample_grid(meta)
    contigs = [names[int(c)] for c in codes]
    return contigs, starts_u32.astype(np.int64), ends_u32.astype(np.int64)


def resolve_contig_masks(
    contigs: Sequence[str],
    *,
    autosomes: Sequence[str] | None = None,
    sex_contigs: Sequence[str] | None = None,
    sex_signal_contig: str | None = None,
) -> tuple[NDArray[np.bool_], NDArray[np.bool_], NDArray[np.bool_]]:
    """Resolve boolean (autosomal, chrx, chry) bin masks honoring custom contig roles."""
    if not contigs:
        empty = np.empty(0, dtype=np.bool_)
        return empty, empty, empty
    raw_c = np.asarray(contigs, dtype=object)
    norm_c = np.array([normalize_chr(str(c)) for c in contigs], dtype=object)

    def _matches(names: Sequence[str]) -> NDArray[np.bool_]:
        norm_names = [normalize_chr(c) for c in names]
        return np.isin(raw_c, list(set(names))) | np.isin(norm_c, norm_names)

    chry = (
        _matches((sex_signal_contig,))
        if sex_signal_contig is not None
        else (norm_c == "Y")
    )
    in_sex = (
        _matches(sex_contigs) & ~chry
        if sex_contigs is not None
        else (norm_c == "X") & ~chry
    )
    chrx = (
        (in_sex & (norm_c == "X"))
        if (sex_contigs is not None and np.any(in_sex & (norm_c == "X")))
        else in_sex
    )
    auto_all = (
        _matches(autosomes)
        if autosomes is not None
        else np.array([is_autosome_name(str(nc)) for nc in norm_c], dtype=np.bool_)
    ) & ~(chry | chrx)
    filtered = auto_all & ~np.isin(norm_c, list(_EXCLUDED_PRENATAL_AUTOSOMES))
    return (filtered if np.any(filtered) else auto_all), chrx, chry


def prepare_covariate_multipliers(
    gc: NDArray[np.floating] | None,
    mappability: NDArray[np.floating] | None,
    n_mask: NDArray[np.bool_] | None,
    min_mappability: float,
    length: int,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Normalize GC around median 1.0 and threshold mappability/N-mask bins."""
    for label, arr in (("gc", gc), ("mappability", mappability), ("n_mask", n_mask)):
        if arr is not None and np.asarray(arr).shape != (length,):
            raise PredictError(f"{label} length {np.asarray(arr).size} != {length}")

    map_out = np.ones(length, dtype=np.float32)
    if mappability is not None:
        raw_m = np.asarray(mappability, dtype=np.float32)
        if np.any(np.isfinite(raw_m) & (raw_m >= 0.0)):
            keep_m = np.isfinite(raw_m) & (raw_m >= float(min_mappability))
            map_out = np.where(keep_m, raw_m, np.float32(0.0))
    if n_mask is not None:
        map_out = np.where(np.asarray(n_mask, dtype=np.bool_), np.float32(0.0), map_out)

    if gc is not None:
        raw_gc = np.asarray(gc, dtype=np.float64)
        in_range = np.isfinite(raw_gc) & (raw_gc >= 0.0) & (raw_gc <= 1.0)
        if np.any(in_range):
            map_out = np.where(
                np.isfinite(raw_gc) & (raw_gc < 0.0), np.float32(0.0), map_out
            )
        usable_gc = in_range & (map_out > 0.0)
        usable_gc = usable_gc if np.any(usable_gc) else in_range
        if np.any(usable_gc) and (med := float(np.median(raw_gc[usable_gc]))) > 0.0:
            gc_floor = np.maximum(raw_gc, 1e-4)
            return np.where(in_range, gc_floor / med, 1.0).astype(np.float32), map_out
    return np.ones(length, dtype=np.float32), map_out


def rebin_track_1d(
    values: NDArray[np.floating] | NDArray[np.bool_] | None,
    src_meta: SampleMetadata,
    dst_meta: SampleMetadata,
) -> NDArray[np.float32] | None:
    """Project a sample-grid covariate or mask array onto a rebinned sample grid."""
    if values is None:
        return None
    arr = np.asarray(values)
    if arr.shape != (src_meta.expected_num_bins,):
        raise PredictError(
            f"override track length {arr.size} != {src_meta.expected_num_bins}"
        )
    if src_meta.bin_size == dst_meta.bin_size:
        return arr.astype(np.float32, copy=False)

    is_b = arr.dtype == np.bool_
    val_f64 = np.where(np.isfinite(arr), arr.astype(np.float64), 0.0)
    valid = (
        np.ones(arr.size)
        if is_b
        else (np.isfinite(arr) & (val_f64 >= 0.0)).astype(float)
    )
    fill = 0.0 if is_b else -1.0
    parts: list[NDArray[np.float64]] = []
    pos = 0
    for cname in src_meta.contig_order:
        s_src, e_src = bin_intervals(src_meta.contig_lengths[cname], src_meta.bin_size)
        s_dst, e_dst = bin_intervals(src_meta.contig_lengths[cname], dst_meta.bin_size)
        w = (e_src - s_src).astype(np.float64)
        sl = slice(pos, pos + s_src.size)
        pos += s_src.size
        num = rebin_counts(s_src, e_src, val_f64[sl] * valid[sl] * w, s_dst, e_dst)
        den = rebin_counts(s_src, e_src, valid[sl] * w, s_dst, e_dst)
        parts.append(np.where(den > 0.0, num / np.maximum(den, 1e-9), fill))
    return (np.concatenate(parts) if parts else np.empty(0)).astype(np.float32)


def compute_100k_profiles(
    counts_matrix: NDArray[np.floating],
    contigs: Sequence[str],
    starts: NDArray[np.int64],
    ends: NDArray[np.int64],
    bin_size: int,
    auto_mask: NDArray[np.bool_],
    chrx_mask: NDArray[np.bool_],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compute coarse per-bin log2 ratio profiles and chrX dosage ratios."""
    n_bins, n_samples = counts_matrix.shape
    _, c_ids = np.unique([normalize_chr(str(c)) for c in contigs], return_inverse=True)
    c_ids_i32 = c_ids.astype(np.int32)
    exp = (
        compute_bin_exposure(starts, ends, max(1, bin_size))
        if n_bins
        else np.empty(0, np.float32)
    )
    ones = np.ones(n_bins, dtype=np.float32)
    full_log2 = np.full((n_samples, n_bins), np.nan, dtype=np.float64)
    chrx_ratios = np.ones(n_samples, dtype=np.float64)

    for i in range(n_samples):
        col = np.asarray(counts_matrix[:, i], dtype=np.float64)
        r_i = compute_autosomal_density(col, c_ids_i32, exp, ones, ones, auto_mask)
        denom = r_i * exp.astype(np.float64)
        pos = (denom > 0.0) & (col > 0.0)
        full_log2[i, pos] = np.log2(col[pos] / denom[pos])
        x_elig = chrx_mask & (denom > 0.0) & np.isfinite(col) & (col >= 0.0)
        if np.any(x_elig):
            lam_x = denom[x_elig]
            log2_x = np.log2((col[x_elig] + 0.5) / (lam_x + 0.5)) - (
                exact_poisson_log2_jensen_bias(lam_x)
            )
            chrx_ratios[i] = float(2.0 ** float(np.mean(log2_x)))
    return full_log2, chrx_ratios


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
    ref_s, ref_e = col_i64(comb, "start"), col_i64(comb, "end")
    ref_gc, ref_map = col_f64(comb, "gc"), col_f64(comb, "mappability")
    ref_flen, ref_ep = col_f64(comb, "ref_frag_len"), col_f64(comb, "ref_ep_rate")
    ref_pca_mean = col_f64(comb, "pca_mean")
    gc_q_a = auto_tbl.column("gc_quantiles").combine_chunks()
    gc_q_f = fem_tbl.column("gc_quantiles").combine_chunks()
    ref_gc_q = (
        fixed_size_list_to_numpy(
            comb.column("gc_quantiles").combine_chunks(), NUM_GC_QUANTILES, np.float32
        )
        if (
            gc_q_a.null_count < auto_tbl.num_rows
            and gc_q_f.null_count < fem_tbl.num_rows
        )
        else None
    )
    ref_masked = np.asarray(comb.column("masked").to_numpy(zero_copy_only=False), bool)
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
        ref_gc = ref_gc.copy()
        ref_gc[hit] = gc_ovr[idx[hit]].astype(np.float64)
        ref_gc_q = None
    if map_ovr is not None:
        ref_map = ref_map.copy()
        ref_map[hit] = map_ovr[idx[hit]].astype(np.float64)
    if nmask_ovr is not None:
        ref_masked = ref_masked.copy()
        ref_masked[hit] |= nmask_ovr[idx[hit]] >= 0.5
    if not np.any(np.isfinite(ref_gc) & (ref_gc > 0.0)):
        return None
    norm_c = [normalize_chr(c) for c in ref_c]
    is_x = np.array([c == "X" for c in norm_c], dtype=np.bool_)
    is_auto = ~is_x & ~np.isin(norm_c, list(_EXCLUDED_PRENATAL_AUTOSOMES))
    cov_usable = mask_covariates(
        ~ref_masked, gc=ref_gc, mappability=ref_map, min_mappability=min_mappability
    )
    cts = np.zeros(len(ref_c), dtype=np.float64)
    cts[hit] = np.asarray(bufs_ref.count, dtype=np.float64)[idx[hit]]
    active_cov = cov_usable & hit & np.isfinite(cts) & (cts >= 0.0)
    fit_mask = active_cov & is_auto
    if (
        int(np.count_nonzero(fit_mask)) < 4
        or int(np.count_nonzero(active_cov & is_x)) < 2
    ):
        return None
    exp = compute_bin_exposure(ref_s, ref_e, ref_bin)
    eff_exp = exp.astype(np.float64) * np.where(ref_pca_mean > 0.0, ref_pca_mean, 1.0)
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
    u_x = active_cov & is_x & (e0 > 0.0) & (cts > 0.0)
    u_a = fit_mask & (e0 > 0.0) & (cts > 0.0)
    if not np.any(u_x) or not np.any(u_a):
        return None
    rx_cov = float(np.median(cts[u_x] / e0[u_x]) / np.median(cts[u_a] / e0[u_a]))
    return float(
        pm.female_chrx_ratio_mean + (rx_cov - 1.0) * (-2.0 * float(pm.alpha_1))
    )


def extract_ref_contig_roles(
    reference_table: pa.Table, ffy_ref: pa.Table
) -> tuple[tuple[str, ...] | None, tuple[str, ...] | None, str | None]:
    """Read optional custom contig roles from reference metadata or prenatal_ffy branch."""
    model = decode_metadata(reference_table.schema.metadata).get("model")
    autosomes = sex_contigs = None
    sig_contig: str | None = None
    if isinstance(model, dict):
        if isinstance(raw_a := model.get("autosomal_contigs"), list) and raw_a:
            autosomes = tuple(str(c) for c in raw_a)
        if isinstance(raw_s := model.get("sex_contigs"), list) and raw_s:
            sex_contigs = tuple(str(c) for c in raw_s)
        if isinstance(raw_sig := model.get("sex_signal_contig"), str) and raw_sig:
            sig_contig = raw_sig
    if sig_contig is None and ffy_ref.num_rows > 0:
        ffy_c = unique_dictionary_contigs(ffy_ref.column("contig"))
        if len(ffy_c) == 1:
            sig_contig = ffy_c[0]
    return autosomes, sex_contigs, sig_contig


def resolve_5k_covariates(
    bufs: SampleBuffers,
    bufs_5k: SampleBuffers,
    auto_5k: pa.Table | None,
    ffy_ref: pa.Table,
    ffy_align: NDArray[np.int64],
    gc_override: NDArray[np.floating] | None,
    map_override: NDArray[np.floating] | None,
    n_mask_override: NDArray[np.bool_] | None,
    min_mappability: float,
) -> tuple[
    NDArray[np.float32], NDArray[np.float32], NDArray[np.float64], NDArray[np.float64]
]:
    """Resolve 5 kb autosomal and MSY GC/mappability multipliers honoring CLI overrides."""
    n_5k = bufs_5k.num_rows
    gc_ovr = rebin_track_1d(gc_override, bufs.meta, bufs_5k.meta)
    map_ovr = rebin_track_1d(map_override, bufs.meta, bufs_5k.meta)
    nmask_ovr = rebin_track_1d(n_mask_override, bufs.meta, bufs_5k.meta)
    nmask_b = (nmask_ovr >= 0.5) if nmask_ovr is not None else None

    ref_gc = np.full(n_5k, np.nan, dtype=np.float32)
    ref_map = np.ones(n_5k, dtype=np.float32)
    if gc_ovr is None or map_ovr is None:
        ref_tables = [auto_5k, ffy_ref] if auto_5k is not None else [ffy_ref]
        for tbl in ref_tables:
            align = (
                ffy_align
                if tbl is ffy_ref
                else align_sample_to_grid_indices(
                    bufs_5k.meta,
                    decode_dictionary_contigs(tbl.column("contig")),
                    col_i64(tbl, "start"),
                    col_i64(tbl, "end"),
                    allow_alias=True,
                )
            )
            hit = align >= 0
            if np.any(hit):
                col_g, col_m = col_f64(tbl, "gc"), col_f64(tbl, "mappability")
                if np.any(np.isfinite(col_g) & (col_g >= 0.0)):
                    ref_gc[align[hit]] = col_g[hit].astype(np.float32)
                if np.any(np.isfinite(col_m) & (col_m >= 0.0)):
                    ref_map[align[hit]] = col_m[hit].astype(np.float32)

    gc_5k, map_5k = prepare_covariate_multipliers(
        gc_ovr if gc_ovr is not None else ref_gc,
        map_ovr if map_ovr is not None else ref_map,
        nmask_b,
        min_mappability,
        n_5k,
    )
    hit_y = ffy_align >= 0
    ffy_gc, ffy_map = np.ones(ffy_ref.num_rows), np.zeros(ffy_ref.num_rows)
    ffy_gc[hit_y] = gc_5k[ffy_align[hit_y]].astype(np.float64)
    ffy_map[hit_y] = map_5k[ffy_align[hit_y]].astype(np.float64)
    return gc_5k, map_5k, ffy_gc, ffy_map


def fit_sample_gc_exponent(
    counts: NDArray[np.floating],
    exposure: NDArray[np.floating],
    mappability: NDArray[np.floating],
    gc_mult: NDArray[np.floating],
    auto_mask: NDArray[np.bool_],
) -> float:
    """Fit sample-specific Poisson MLE GC exponent across usable autosomal 5 kb bins."""
    c_arr = np.asarray(counts, dtype=np.float64)
    base_exp = np.asarray(exposure, dtype=np.float64) * np.asarray(
        mappability, dtype=np.float64
    )
    g_arr = np.asarray(gc_mult, dtype=np.float64)
    ok = (
        auto_mask
        & np.isfinite(c_arr)
        & (c_arr >= 0.0)
        & np.isfinite(base_exp)
        & (base_exp > 0.0)
        & np.isfinite(g_arr)
        & (g_arr > 0.0)
    )
    c_v, base_v = c_arr[ok], base_exp[ok]
    total_c = float(np.sum(c_v)) if int(np.count_nonzero(ok)) >= 16 else 0.0
    if total_c <= 0.0:
        return 1.0
    x = np.log(g_arr[ok])
    x_mean = float(np.average(x, weights=base_v))
    dx = x - x_mean
    if float(np.average(dx * dx, weights=base_v)) <= 1e-6:
        return 1.0
    target_cx = float(np.sum(c_v * dx))
    gamma = 0.0
    for _ in range(12):
        w_g = base_v * np.exp(np.clip(gamma * dx, -20.0, 20.0))
        sw = float(np.sum(w_g))
        if sw <= 0.0:
            break
        mu_x = float(np.sum(w_g * dx) / sw)
        var_x = float(np.sum(w_g * np.square(dx - mu_x)) / sw)
        if var_x <= 1e-12:
            break
        step = float(
            np.clip((target_cx - total_c * mu_x) / (total_c * var_x), -1.0, 1.0)
        )
        gamma_next = float(np.clip(gamma + step, -3.0, 3.0))
        if abs(gamma_next - gamma) < 1e-7:
            gamma = gamma_next
            break
        gamma = gamma_next
    return gamma


def compute_5k_msy_exposure(
    bufs: SampleBuffers,
    bufs_5k: SampleBuffers,
    reference_table: pa.Table,
    ffy_ref: pa.Table,
    ffy_bin: int,
    ffy_align: NDArray[np.int64],
    roles: _ContigRoles,
    overrides: _TrackOverrides,
    min_mappability: float,
) -> tuple[NDArray[np.float64], int]:
    """Compute per-bin 5 kb diploid-equivalent MSY exposure and usable autosomal bin count."""
    auto_cand = reference_table.filter(
        pc.equal(reference_table.column("branch"), BRANCH_AUTOSOMAL)
    )
    gc_5k, map_5k, ffy_gc, ffy_map = resolve_5k_covariates(
        bufs,
        bufs_5k,
        auto_cand if auto_cand.num_rows > 0 else None,
        ffy_ref,
        ffy_align,
        *overrides,
        min_mappability,
    )
    sample_c, sample_s, sample_e = sample_grid(bufs_5k.meta)
    auto_mask_5k, _, _ = resolve_contig_masks(
        sample_c, autosomes=roles[0], sex_contigs=roles[1], sex_signal_contig=roles[2]
    )
    counts_5k = np.asarray(bufs_5k.count, dtype=np.float64)
    exp_5k = compute_bin_exposure(sample_s, sample_e, ffy_bin)
    beta_gc = fit_sample_gc_exponent(counts_5k, exp_5k, map_5k, gc_5k, auto_mask_5k)
    if beta_gc != 1.0:
        gc_5k = np.power(np.maximum(gc_5k, 1e-3), beta_gc).astype(np.float32)
        ffy_gc = np.where(
            ffy_align >= 0, np.power(np.maximum(ffy_gc, 1e-3), beta_gc), 1.0
        )
    _, c_ids_5k = np.unique([normalize_chr(c) for c in sample_c], return_inverse=True)
    r_auto_5k = compute_autosomal_density(
        counts_5k,
        c_ids_5k.astype(np.int32),
        exp_5k,
        map_5k,
        gc_5k,
        auto_mask_5k,
    )
    n_auto_usable = int(
        np.count_nonzero(auto_mask_5k & (exp_5k > 0.0) & (map_5k > 0.0))
    )
    spans = (col_i64(ffy_ref, "end") - col_i64(ffy_ref, "start")).astype(np.float64)
    return (
        r_auto_5k * (spans / max(float(ffy_bin), 1.0)) * ffy_map * ffy_gc,
        n_auto_usable,
    )


def resolve_ffy_bin_size(
    reference_table: pa.Table,
    ffy_ref_s: NDArray[np.int64],
    ffy_ref_e: NDArray[np.int64],
    fallback: int,
) -> int:
    """Resolve 5 kb reference bin size from metadata or interval spans."""
    model = decode_metadata(reference_table.schema.metadata).get("model")
    if (
        isinstance(model, dict)
        and isinstance(bs := model.get("bin_size"), int)
        and bs > 0
    ):
        return bs
    if ffy_ref_e.size > 0:
        return max(1, int(np.max(ffy_ref_e - ffy_ref_s)))
    return max(1, fallback)


@dataclass(slots=True)
class PreparedMSYSample:
    """Aligned 5 kb sample buffers, prenatal_ffy coordinates, and cached MSY exposure."""

    sample: SampleBuffers
    sample_5k: SampleBuffers
    ffy_bin_size: int
    ffy_contigs: tuple[str, ...]
    ffy_starts: NDArray[np.int64]
    ffy_ends: NDArray[np.int64]
    ffy_align: NDArray[np.int64]
    sample_chry_counts: NDArray[np.float64]
    ref_ffy_masked: NDArray[np.bool_]
    clean_idx: NDArray[np.int64]
    ffy_ref: pa.Table
    reference_table: pa.Table
    roles: tuple[tuple[str, ...] | None, tuple[str, ...] | None, str | None]
    clean_msy_bins: tuple[int, ...] | None = None
    chry_exposure: NDArray[np.float64] | None = None
    n_auto_usable: int = 0
    exposure_inputs: (
        tuple[
            float,
            NDArray[np.floating] | None,
            NDArray[np.floating] | None,
            NDArray[np.bool_] | None,
        ]
        | None
    ) = None


def prepare_5k_msy_sample(
    sample: SampleBuffers,
    reference_table: pa.Table,
    ffy_ref: pa.Table,
    clean_msy_bins: Sequence[int] | None,
) -> PreparedMSYSample:
    """Coerce and rebin sample to 5 kb prenatal_ffy grid and resolve clean MSY indices."""
    bufs = SampleBuffers.coerce(sample, validate=True)
    ffy_ref_c = decode_dictionary_contigs(ffy_ref.column("contig"))
    ffy_ref_s, ffy_ref_e = col_i64(ffy_ref, "start"), col_i64(ffy_ref, "end")
    ffy_bin = resolve_ffy_bin_size(
        reference_table, ffy_ref_s, ffy_ref_e, bufs.meta.bin_size
    )
    bufs_5k = (
        bufs if bufs.meta.bin_size == ffy_bin else rebin_sample_buffers(bufs, ffy_bin)
    )
    ffy_align = align_sample_to_grid_indices(
        bufs_5k.meta, ffy_ref_c, ffy_ref_s, ffy_ref_e, allow_alias=True
    )
    sample_chry_c = np.zeros(ffy_ref.num_rows, dtype=np.float64)
    hit_y = ffy_align >= 0
    sample_chry_c[hit_y] = np.asarray(bufs_5k.count, dtype=np.float64)[ffy_align[hit_y]]
    ref_ffy_masked = np.asarray(
        ffy_ref.column("masked").to_numpy(zero_copy_only=False), dtype=np.bool_
    )
    raw_clean = (
        np.asarray(clean_msy_bins, dtype=np.int64)
        if clean_msy_bins is not None
        else np.flatnonzero(~ref_ffy_masked).astype(np.int64)
    )
    clean_idx = raw_clean[(raw_clean >= 0) & (raw_clean < ffy_ref.num_rows)]
    return PreparedMSYSample(
        sample=bufs,
        sample_5k=bufs_5k,
        ffy_bin_size=ffy_bin,
        ffy_contigs=ffy_ref_c,
        ffy_starts=ffy_ref_s,
        ffy_ends=ffy_ref_e,
        ffy_align=ffy_align,
        sample_chry_counts=sample_chry_c,
        ref_ffy_masked=ref_ffy_masked,
        clean_idx=clean_idx,
        ffy_ref=ffy_ref,
        reference_table=reference_table,
        roles=extract_ref_contig_roles(reference_table, ffy_ref),
        clean_msy_bins=(
            None if clean_msy_bins is None else tuple(int(x) for x in clean_msy_bins)
        ),
    )


def resolve_chry_anchor_ff(
    c_u: NDArray[np.float64],
    e_u: NDArray[np.float64],
    lam_bg_u: NDArray[np.float64],
    eta_u: NDArray[np.float64],
    kappa_cal: float,
    pm: PrenatalModelMetadata,
    prenatal_result: FetalFractionResult,
) -> tuple[float, float]:
    """Resolve LOCO-guarded 1-copy fetal fraction and uncertainty for chrY baseline."""
    denom_tot = max(float(np.sum(e_u * eta_u)), 1e-6)
    se_ffy_obs = max(
        0.005, math.sqrt(max(float(np.sum(c_u)), 1.0)) * 2.0 * kappa_cal / denom_tot
    )
    is_fm_twin = (
        prenatal_result.fetal_sexes == ("F", "M")
        and prenatal_result.male_ff is not None
    )
    if is_fm_twin and prenatal_result.male_ff is not None:
        f_base = max(
            min(float(prenatal_result.male_ff), float(prenatal_result.active_ff)),
            1e-4,
        )
        se_base = max(math.hypot(se_ffy_obs, float(pm.ffy_std)), 0.005)
    else:
        f_base = max(float(prenatal_result.active_ff), 1e-4)
        se_base = float(
            prenatal_result.active_ff_se
            if prenatal_result.active_ff_se is not None
            else max(pm.ffy_std, 0.008)
        )
    if prenatal_result.sca.call != "XY" or prenatal_result.ffy is None:
        return f_base, se_base

    if is_fm_twin:
        f_off = (
            max(float(prenatal_result.ffx), 1e-4)
            if math.isfinite(prenatal_result.ffx) and prenatal_result.ffx > 0.015
            else f_base
        )
        se_off = max(2.0 * float(pm.female_chrx_ratio_std), 0.015)
    else:
        off_ests = [float(prenatal_result.ffa), float(prenatal_result.ffx)]
        off_ses = [
            max(float(pm.ffa_std), 0.01),
            max(2.0 * float(pm.female_chrx_ratio_std), 0.015),
        ]
        if prenatal_result.ff_size is not None and math.isfinite(
            prenatal_result.ff_size
        ):
            off_ests.append(float(prenatal_result.ff_size))
            off_ses.append(max(float(pm.ff_size_std), 0.01))
        f_off, se_off = fuse_active_fetal_fraction_student_t4(off_ests, off_ses)

    ffy_val = float(prenatal_result.ffy)

    if c_u.size >= 32 and f_off > 0.015:
        n_blk, trim = c_u.size // 16, (c_u.size // 16) * 16
        c_blk = np.sum(c_u[:trim].reshape(n_blk, 16), axis=1)
        bg_blk = np.sum((e_u[:trim] * lam_bg_u[:trim]).reshape(n_blk, 16), axis=1)
        ee_blk = np.maximum(
            np.sum((e_u[:trim] * eta_u[:trim]).reshape(n_blk, 16), axis=1), 1e-6
        )
        f_blk = 2.0 * kappa_cal * np.maximum(0.0, (c_blk - bg_blk) / ee_blk)
        se_blk = float(
            np.median(2.0 * kappa_cal * np.sqrt(np.maximum(c_blk, 1.0)) / ee_blk)
        )
        med_blk = float(np.median(f_blk))
        lo_vals, hi_vals = f_blk[f_blk <= med_blk], f_blk[f_blk >= med_blk]
        if lo_vals.size >= 2 and hi_vals.size >= 2:
            f_lo, f_hi = float(np.median(lo_vals)), float(np.median(hi_vals))
            if (f_hi - f_lo) > max(3.5 * se_blk, 0.35 * max(f_lo, 0.03)):
                f_intact = (
                    f_hi
                    if f_lo < 0.015 or abs(f_hi - f_off) < abs(f_lo - f_off)
                    else f_lo
                )
                return max(f_intact, 1e-4), max(1.5 * se_ffy_obs, 0.008)

    if not is_fm_twin:
        sigma_diff = math.sqrt(se_ffy_obs**2 + float(pm.ffy_std) ** 2 + se_off**2)
        if se_off <= 0.06 and abs(ffy_val - f_off) > 1.8 * sigma_diff:
            return max(f_off, 1e-4), se_off
    return f_base, se_base


def shrink_msy_bin_yield(
    c_m_sum: NDArray[np.floating],
    e_bg_sum: NDArray[np.floating],
    e_f1_sum: NDArray[np.floating],
    eta_raw: NDArray[np.floating],
) -> NDArray[np.float64]:
    """Shrink per-bin MSY relative yield toward 1-copy baseline outside significant windows."""
    c_arr = np.asarray(c_m_sum, dtype=np.float64)
    exp_m_tot = np.asarray(e_bg_sum, dtype=np.float64) + np.asarray(
        e_f1_sum, dtype=np.float64
    )
    eta_arr = np.asarray(eta_raw, dtype=np.float64)
    if c_arr.size == 0:
        return np.empty(0, dtype=np.float64)
    k_win = np.ones(min(3, c_arr.size), dtype=np.float64)
    c_win = np.convolve(c_arr, k_win, mode="same")
    e_win = np.convolve(exp_m_tot, k_win, mode="same")
    sig_shift = np.abs(c_win - e_win) > 3.5 * np.sqrt(np.maximum(e_win, 1.0))
    base_eta = float(np.median(eta_arr[~sig_shift])) if np.any(~sig_shift) else 1.0
    eta_shrunk = np.where(sig_shift, eta_arr, base_eta)
    eta_mean = float(np.mean(eta_shrunk)) if eta_shrunk.size > 0 else 1.0
    return eta_shrunk / max(eta_mean, 1e-6)


def estimate_msy_bio_dispersion(
    msy_counts: NDArray[np.floating],
    msy_exposure: NDArray[np.floating],
    clean_idx: NDArray[np.int64],
    lambda_bg: NDArray[np.floating],
    ffy_null_mean: NDArray[np.floating],
    male_mask: NDArray[np.bool_],
    male_ff: NDArray[np.floating],
    kappa_cal: float,
) -> NDArray[np.float32]:
    """Estimate Empirical Bayes moderated natural-log^2 MSY biological overdispersion."""
    n_chry_bins = int(msy_counts.shape[0])
    out = np.zeros(n_chry_bins, dtype=np.float32)
    f_arr = np.asarray(male_ff, dtype=np.float64)
    valid_m = (
        np.asarray(male_mask, dtype=np.bool_) & np.isfinite(f_arr) & (f_arr >= 0.02)
    )
    m_cols = np.flatnonzero(valid_m)
    n_clean = int(clean_idx.size)
    n_males = int(m_cols.size)
    if n_chry_bins == 0 or n_clean == 0 or n_males < 3:
        return out

    def _sub_clean(mat: NDArray[np.floating], floor: float) -> NDArray[np.float64]:
        raw = np.asarray(mat[np.ix_(clean_idx, m_cols)], dtype=np.float64)
        return np.maximum(np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0), floor)

    c_sub, e_sub = _sub_clean(msy_counts, 0.0), _sub_clean(msy_exposure, 1e-9)
    lam_bg = np.maximum(np.asarray(lambda_bg, dtype=np.float64), 0.0)
    nm_clean = np.asarray(ffy_null_mean, dtype=np.float64)[clean_idx]
    eta_vec = np.exp2(np.where(np.isfinite(nm_clean), nm_clean, 0.0))
    f_m = f_arr[m_cols]
    lam_bm = np.maximum(
        e_sub
        * (
            lam_bg[:, None]
            + eta_vec[:, None] * (0.5 * f_m[None, :] / max(float(kappa_cal), 1e-6))
        ),
        1e-9,
    )
    j_bias = exact_poisson_log2_jensen_bias(lam_bm.ravel()).reshape(lam_bm.shape)
    r_bm = np.log((c_sub + 0.5) / (lam_bm + 0.5)) - j_bias * math.log(2.0)
    shot_mat = exact_poisson_log_variance(lam_bm.ravel()).reshape(lam_bm.shape)
    shot_sd = np.sqrt(np.maximum(shot_mat, 1e-6))

    row_med = np.median(r_bm, axis=1, keepdims=True)
    z_bm = (r_bm - row_med) / shot_sd
    mad_z = 1.4826 * np.median(np.abs(z_bm), axis=1, keepdims=True)
    scale_z = np.maximum(1.0, mad_z)
    lim_z = 3.5 * scale_z
    r_wins = row_med + np.clip(z_bm, -lim_z, lim_z) * shot_sd

    keep_cell = np.ones((n_clean, n_males), dtype=np.bool_)
    if n_clean >= 16 and n_males >= 4:
        starts = np.arange(0, n_clean, 16)
        lens = np.minimum(16, n_clean - starts)
        blk_sum = np.add.reduceat(z_bm / scale_z, starts, axis=0)
        bad_blk = np.abs(blk_sum) > 4.0 * np.sqrt(lens[:, None])
        bad_blk &= np.sum(bad_blk, axis=1, keepdims=True) < 0.35 * n_males
        if np.any(bad_blk):
            keep_cell = ~np.repeat(bad_blk, lens, axis=0)

    n_eff = np.maximum(np.sum(keep_cell, axis=1), 1)
    r_clean = np.where(keep_cell, r_wins, 0.0)
    row_mean = np.sum(r_clean, axis=1, keepdims=True) / n_eff[:, None]
    sq_dev = np.where(keep_cell, np.square(r_wins - row_mean), 0.0)
    obs_var = np.sum(sq_dev, axis=1) / np.maximum(n_eff - 1.0, 1.0)
    mean_shot = np.sum(np.where(keep_cell, shot_mat, 0.0), axis=1) / n_eff

    df = float(n_males - 1)
    chi2_med = (1.0 - 2.0 / (9.0 * df)) ** 3
    excess = obs_var - mean_shot
    med_raw, mean_excess = float(np.median(excess)), float(np.mean(excess))
    med_debiased = float(np.median(obs_var / chi2_med - mean_shot))
    se_mean = float(
        math.sqrt(2.0 / df) * np.mean(mean_shot) / math.sqrt(max(n_clean, 1))
    )
    phi_0 = (
        max(0.0, min(med_debiased, mean_excess))
        if mean_excess > 2.0 * se_mean
        else max(0.0, med_raw)
    )
    s0_sq = np.maximum(mean_shot + phi_0, 1e-12)
    if n_clean >= 2:
        scaled = obs_var / s0_sq
        floor_w = np.where(np.mean(lam_bm, axis=1) < 8.0, 0.45, 1e-4)
        _, d0_hat, _ = squeeze_var(np.maximum(scaled, floor_w), df=df)
        w_post = (d0_hat + df * scaled) / (d0_hat + df)
        disp = np.maximum(0.0, s0_sq * w_post - mean_shot)
    else:
        disp = np.maximum(0.0, obs_var - mean_shot)
    disp[~np.isfinite(disp)] = 0.0
    out[clean_idx] = disp.astype(np.float32)
    return out


def _build_cohort_5k_msy_exposure(
    counts_5k: NDArray[np.floating],
    grid_5k: tuple[Sequence[str], NDArray[np.int64], NDArray[np.int64], int],
    tracks: _TrackOverrides,
    min_mappability: float,
    auto_mask_5k: NDArray[np.bool_],
    chry_mask_5k: NDArray[np.bool_],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float32]]:
    """Compute 5 kb MSY counts, GC/autosomal-calibrated exposure matrix, and chrY mappability."""
    contigs_5k, starts_5k, ends_5k, bin_size_5k = grid_5k
    cohort_gc, cohort_mappability, eff_n_mask = tracks
    n_samples = int(counts_5k.shape[1])
    _, c_ids_5k = np.unique([normalize_chr(c) for c in contigs_5k], return_inverse=True)
    c_ids_i32 = c_ids_5k.astype(np.int32)
    exp_5k = compute_bin_exposure(starts_5k, ends_5k, bin_size_5k)
    if eff_n_mask is None and cohort_gc is not None:
        raw_gc_arr = np.asarray(cohort_gc, dtype=np.float64)
        if np.any(np.isfinite(raw_gc_arr) & (raw_gc_arr >= 0.0) & (raw_gc_arr <= 1.0)):
            eff_n_mask = ~np.isfinite(raw_gc_arr)
    gc_5k, map_5k = prepare_covariate_multipliers(
        cohort_gc, cohort_mappability, eff_n_mask, min_mappability, len(contigs_5k)
    )
    r_auto_5k = np.zeros(n_samples, dtype=np.float64)
    sample_gc_betas = np.ones(n_samples, dtype=np.float64)
    for idx in range(n_samples):
        col_i = counts_5k[:, idx].astype(np.float64)
        beta_i = fit_sample_gc_exponent(col_i, exp_5k, map_5k, gc_5k, auto_mask_5k)
        sample_gc_betas[idx] = beta_i
        gc_i = (
            np.power(np.maximum(gc_5k, 1e-3), beta_i).astype(np.float32)
            if beta_i != 1.0
            else gc_5k
        )
        r_auto_5k[idx] = compute_autosomal_density(
            col_i, c_ids_i32, exp_5k, map_5k, gc_i, auto_mask_5k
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


def _project_100k_auto_features(
    auto_ref: pa.Table,
    full_log2: NDArray[np.float64],
    c_100k: Sequence[str],
    s_100k: NDArray[np.int64],
    e_100k: NDArray[np.int64],
    n_olm: int,
) -> NDArray[np.float64]:
    """Align 100 kb sample log2 ratios onto prenatal_autosomal and project Huber PCA scores."""
    ref_null_mean = col_f64(auto_ref, "null_mean")
    ref_pca_center = col_f64(auto_ref, "pca_mean")
    ld_col = auto_ref.column("pca_loadings").combine_chunks()
    if not isinstance(ld_col.type, pa.FixedSizeListType):
        raise SchemaError(
            f"expected FixedSizeListType for 'pca_loadings', found {ld_col.type}"
        )
    ref_rot = np.zeros((auto_ref.num_rows, n_olm), dtype=np.float64)
    if ld_col.type.list_size > 0 and auto_ref.num_rows > 0 and n_olm > 0:
        full_ld = fixed_size_list_to_numpy(ld_col, ld_col.type.list_size, np.float32)
        k_copy = min(n_olm, ld_col.type.list_size)
        ref_rot[:, :k_copy] = np.nan_to_num(
            full_ld[:, :k_copy].astype(np.float64), nan=0.0
        )
    ref_auto_c = decode_dictionary_contigs(auto_ref.column("contig"))
    aligned = align_grid_indices(
        c_100k,
        s_100k,
        e_100k,
        ref_auto_c,
        col_i64(auto_ref, "start"),
        col_i64(auto_ref, "end"),
        allow_alias=True,
    )
    log2_ratios = np.where(aligned >= 0, full_log2[0, np.maximum(aligned, 0)], np.nan)
    centered = (
        np.where(np.isnan(log2_ratios), ref_null_mean, log2_ratios) - ref_pca_center
    )
    ref_masked = np.asarray(
        auto_ref.column("masked").to_numpy(zero_copy_only=False), bool
    )
    usable_pca = (~ref_masked) & np.isfinite(centered)
    if n_olm > 0 and int(np.count_nonzero(usable_pca)) > n_olm:
        feat, _ = project_huber_pca_wave(
            centered[usable_pca], ref_rot[usable_pca].T, alpha=1e-4, clip=None
        )
        return feat
    if n_olm > 0 and np.any(usable_pca):
        return centered[usable_pca] @ ref_rot[usable_pca]
    return np.zeros(n_olm, dtype=np.float64)
