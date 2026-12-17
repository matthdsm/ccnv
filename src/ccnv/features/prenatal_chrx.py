"""Unified 100 kb exogenous covariate coarsening, usable-mask projection, and GLM helpers."""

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
    compute_bin_exposure,
    rebin_counts,
)
from ccnv.features.covariates import (
    decode_opt_sentinel_track,
    fit_exogenous_expected_counts,
    mask_covariates,
    table_col_np,
)
from ccnv.models import (
    BRANCH_AUTOSOMAL,
    BRANCH_FEMALE_SEX,
    BRANCH_MALE_SEX,
    DEFAULT_MIN_MAPPABILITY,
    NUM_GC_QUANTILES,
    ContigLookup,
    PredictError,
    SampleMetadata,
    decode_dictionary_contigs,
    fixed_size_list_to_numpy,
    is_autosome_name,
    normalize_chr,
    reconstruct_sample_grid,
)

__all__ = [
    "SampleTrackOverrides",
    "coarsen_covariates_to_100k",
    "fit_100k_exogenous_expected",
    "rebin_track_1d",
    "resolve_contig_masks",
    "sample_grid",
]

_EXCLUDED_PRENATAL_AUTOSOMES: Final[frozenset[str]] = frozenset(("13", "18", "21"))
_Grid = tuple[Sequence[str], NDArray[np.int64], NDArray[np.int64]]


@dataclass(frozen=True, slots=True)
class SampleTrackOverrides:
    """Optional sample-grid CLI track overrides for prenatal covariate normalization."""

    gc: NDArray[np.floating] | None = None
    gc_quantiles: NDArray[np.float32] | None = None
    mappability: NDArray[np.floating] | None = None
    n_mask: NDArray[np.bool_] | None = None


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
    uniq_c, inv = np.unique(np.asarray(contigs, dtype=object), return_inverse=True)
    norm_u = np.array([normalize_chr(str(c)) for c in uniq_c], dtype=object)

    def _matches(names: Sequence[str]) -> NDArray[np.bool_]:
        norm_names = [normalize_chr(c) for c in names]
        return np.isin(uniq_c, list(set(names))) | np.isin(norm_u, norm_names)

    chry_u = (
        _matches((sex_signal_contig,))
        if sex_signal_contig is not None
        else (norm_u == "Y")
    )
    in_sex_u = (
        _matches(sex_contigs) & ~chry_u
        if sex_contigs is not None
        else (norm_u == "X") & ~chry_u
    )
    chrx_u = (
        (in_sex_u & (norm_u == "X"))
        if (sex_contigs is not None and np.any(in_sex_u & (norm_u == "X")))
        else in_sex_u
    )
    auto_all_u = (
        _matches(autosomes)
        if autosomes is not None
        else np.array([is_autosome_name(str(nc)) for nc in norm_u], dtype=np.bool_)
    ) & ~(chry_u | chrx_u)
    filtered_u = auto_all_u & ~np.isin(norm_u, list(_EXCLUDED_PRENATAL_AUTOSOMES))
    auto_u = filtered_u if np.any(filtered_u) else auto_all_u
    return auto_u[inv], chrx_u[inv], chry_u[inv]


def _coarsen_weighted(
    src: _Grid,
    dst: _Grid,
    values: NDArray[np.floating],
    valid: NDArray[np.bool_],
    *,
    fill: float = math.nan,
) -> NDArray[np.float64]:
    """Exposure-weighted 1D or 2D coarsening from source intervals onto destination intervals."""
    src_contigs, src_starts, src_ends = src
    dst_contigs, dst_starts, dst_ends = dst
    arr = np.asarray(values, dtype=np.float64)
    is_1d = arr.ndim == 1
    v2d = arr[:, None] if is_1d else arr
    n_dst, k_cols = len(dst_contigs), int(v2d.shape[1])
    out = np.full((n_dst, k_cols), fill, dtype=np.float64)
    if n_dst == 0 or len(src_contigs) == 0:
        return out[:, 0] if is_1d else out

    w_valid = np.asarray(valid, dtype=np.bool_)
    v_clean = np.where(w_valid[:, None] & np.isfinite(v2d), v2d, 0.0)
    src_c_arr = np.asarray(src_contigs, dtype=object)
    dst_c_arr = np.asarray(dst_contigs, dtype=object)
    s_s_all = np.asarray(src_starts, dtype=np.int64)
    s_e_all = np.asarray(src_ends, dtype=np.int64)
    d_s_all = np.asarray(dst_starts, dtype=np.int64)
    d_e_all = np.asarray(dst_ends, dtype=np.int64)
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
        w_f = w_valid[s_idx].astype(np.float64)
        w_bp = np.maximum(s_e - s_s, 0).astype(np.float64) * w_f
        if (
            s_s[0] == d_s[0]
            and s_e[-1] == d_e[-1]
            and bool(np.array_equal(s_s[1:], s_e[:-1]))
        ):
            den = rebin_counts(s_s, s_e, w_bp, d_s, d_e)
            pos = den > 0.0
            if np.any(pos):
                for j in range(k_cols):
                    num = rebin_counts(s_s, s_e, v_clean[s_idx, j] * w_bp, d_s, d_e)
                    out[d_idx[pos], j] = num[pos] / den[pos]
        else:
            for k_pos, dst_row in enumerate(d_idx):
                lo = int(np.searchsorted(s_e, d_s[k_pos], side="right"))
                hi = int(np.searchsorted(s_s, d_e[k_pos], side="left"))
                if lo >= hi:
                    continue
                ov_len = np.maximum(
                    0,
                    np.minimum(s_e[lo:hi], d_e[k_pos])
                    - np.maximum(s_s[lo:hi], d_s[k_pos]),
                ).astype(np.float64)
                ov = ov_len * w_f[lo:hi]
                den_k = float(np.sum(ov))
                if den_k > 0.0:
                    out[dst_row] = (ov @ v_clean[s_idx[lo:hi]]) / den_k
    return out[:, 0] if is_1d else out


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
        np.ones(arr.size, dtype=np.bool_)
        if is_b
        else (np.isfinite(arr) & (val_f64 >= 0.0))
    )
    return _coarsen_weighted(
        sample_grid(src_meta),
        sample_grid(dst_meta),
        val_f64,
        valid,
        fill=0.0 if is_b else -1.0,
    ).astype(np.float32)


def _coarsen_1d_track(
    vals: NDArray[np.floating] | None, src: _Grid, dst: _Grid, label: str
) -> NDArray[np.float64] | None:
    if vals is None:
        return None
    arr = np.asarray(vals, dtype=np.float64)
    if arr.shape != (len(src[0]),):
        raise PredictError(f"{label} length {arr.size} != {len(src[0])}")
    valid = np.isfinite(arr) & (arr >= 0.0)
    if not np.any(valid):
        return None
    out = _coarsen_weighted(src, dst, arr, valid, fill=math.nan)
    return out if np.any(np.isfinite(out)) else None


def _coarsen_gc_quantiles(
    gc_q: NDArray[np.floating] | None, src: _Grid, dst: _Grid
) -> NDArray[np.float32] | None:
    if gc_q is None:
        return None
    q_arr = np.asarray(gc_q, dtype=np.float64)
    if q_arr.shape != (len(src[0]), NUM_GC_QUANTILES):
        raise PredictError(
            f"gc_quantiles shape {q_arr.shape} != ({len(src[0])}, {NUM_GC_QUANTILES})"
        )
    valid = np.all(np.isfinite(q_arr) & (q_arr >= 0.0), axis=1) & (
        np.sum(q_arr, axis=1) > 0.0
    )
    if not np.any(valid):
        return None
    out = _coarsen_weighted(src, dst, q_arr, valid, fill=math.nan)
    row_ok = np.all(np.isfinite(out), axis=1)
    row_sum = np.sum(np.where(row_ok[:, None], out, 0.0), axis=1)
    pos = row_ok & (row_sum > 0.0)
    if not np.any(pos):
        return None
    out[pos] /= row_sum[pos, None]
    out[~pos] = math.nan
    return out.astype(np.float32)


def _coarsen_mask(
    mask: NDArray[np.bool_], src: _Grid, dst: _Grid, *, fill: float = 1.0
) -> NDArray[np.float64]:
    return _coarsen_weighted(
        src,
        dst,
        mask.astype(np.float64),
        np.ones(len(src[0]), dtype=np.bool_),
        fill=fill,
    )


def _extract_ref_5k_covariates(
    reference_table: pa.Table | None,
    sex_contigs: Sequence[str] | None,
    sex_signal_contig: str | None,
) -> (
    tuple[
        _Grid,
        NDArray[np.bool_],
        NDArray[np.float64] | None,
        NDArray[np.float32] | None,
        NDArray[np.float64] | None,
    ]
    | None
):
    if reference_table is None or "branch" not in reference_table.column_names:
        return None
    b_col = reference_table.column("branch")
    auto_tbl = reference_table.filter(pc.equal(b_col, BRANCH_AUTOSOMAL))
    fem_tbl = reference_table.filter(pc.equal(b_col, BRANCH_FEMALE_SEX))
    sex_tbl: pa.Table | None = fem_tbl if fem_tbl.num_rows > 0 else None
    if sex_tbl is None:
        male_tbl = reference_table.filter(pc.equal(b_col, BRANCH_MALE_SEX))
        if male_tbl.num_rows > 0:
            _, x_m, _ = resolve_contig_masks(
                decode_dictionary_contigs(male_tbl.column("contig")),
                sex_contigs=sex_contigs,
                sex_signal_contig=sex_signal_contig,
            )
            if np.any(x_m):
                sex_tbl = male_tbl.filter(pa.array(x_m))
    parts = [t for t in (auto_tbl, sex_tbl) if t is not None and t.num_rows > 0]
    if not parts:
        return None
    comb = pa.concat_tables(parts) if len(parts) > 1 else parts[0]
    ref_grid: _Grid = (
        decode_dictionary_contigs(comb.column("contig")),
        table_col_np(comb, "start", np.int64),
        table_col_np(comb, "end", np.int64),
    )
    ref_gc = (
        decode_opt_sentinel_track(comb, "gc", np.float64)
        if "gc" in comb.column_names
        else None
    )
    ref_map = (
        decode_opt_sentinel_track(comb, "mappability", np.float64)
        if "mappability" in comb.column_names
        else None
    )
    ref_gc_q: NDArray[np.float32] | None = None
    if "gc_quantiles" in comb.column_names:
        q_col = comb.column("gc_quantiles").combine_chunks()
        if q_col.null_count < comb.num_rows:
            ref_gc_q = fixed_size_list_to_numpy(q_col, NUM_GC_QUANTILES, np.float32)
    return ref_grid, ~table_col_np(comb, "masked", np.bool_), ref_gc, ref_gc_q, ref_map


def coarsen_covariates_to_100k(
    dst_contigs: Sequence[str],
    dst_starts: NDArray[np.int64],
    dst_ends: NDArray[np.int64],
    *,
    src_contigs: Sequence[str] | None = None,
    src_starts: NDArray[np.int64] | None = None,
    src_ends: NDArray[np.int64] | None = None,
    gc: NDArray[np.floating] | None = None,
    gc_quantiles: NDArray[np.floating] | None = None,
    mappability: NDArray[np.floating] | None = None,
    n_mask: NDArray[np.bool_] | None = None,
    reference_table: pa.Table | None = None,
    sample_meta: SampleMetadata | None = None,
    overrides: SampleTrackOverrides | None = None,
    min_mappability: float = DEFAULT_MIN_MAPPABILITY,
    sex_contigs: Sequence[str] | None = None,
    sex_signal_contig: str | None = None,
) -> tuple[
    NDArray[np.bool_],
    NDArray[np.float64] | None,
    NDArray[np.float32] | None,
    NDArray[np.float64] | None,
]:
    """Coarsen 1D GC/mappability and 2D 8-band gc_quantiles to 100 kb via exposure weighting."""
    n_dst = len(dst_contigs)
    usable_100k = np.ones(n_dst, dtype=np.bool_)
    if n_dst == 0:
        return usable_100k, None, None, None
    dst: _Grid = (dst_contigs, dst_starts, dst_ends)

    if src_contigs is not None and src_starts is not None and src_ends is not None:
        src: _Grid = (src_contigs, src_starts, src_ends)
        gc_100k = _coarsen_1d_track(gc, src, dst, "gc")
        gc_q_100k = _coarsen_gc_quantiles(gc_quantiles, src, dst)
        map_100k = _coarsen_1d_track(mappability, src, dst, "mappability")
        if gc_100k is not None or map_100k is not None or n_mask is not None:
            u_src = mask_covariates(
                np.ones(len(src_contigs), dtype=np.bool_),
                gc=gc if gc_100k is not None else None,
                mappability=mappability if map_100k is not None else None,
                n_mask=n_mask,
                min_mappability=min_mappability,
            )
            usable_100k &= _coarsen_mask(u_src, src, dst, fill=1.0) >= 0.5
        return usable_100k, gc_100k, gc_q_100k, map_100k

    ovr = overrides if overrides is not None else SampleTrackOverrides()
    ref_cov = _extract_ref_5k_covariates(
        reference_table, sex_contigs, sex_signal_contig
    )
    if ref_cov is not None:
        ref_grid, ref_usable, ref_gc, ref_gc_q, ref_map = ref_cov
        usable_100k &= _coarsen_mask(ref_usable, ref_grid, dst, fill=1.0) >= 0.5
    else:
        ref_grid = ((), np.empty(0, np.int64), np.empty(0, np.int64))
        ref_gc = ref_gc_q = ref_map = None

    has_ovr = any(
        x is not None for x in (ovr.gc, ovr.gc_quantiles, ovr.mappability, ovr.n_mask)
    )
    ovr_grid: _Grid = ((), np.empty(0, np.int64), np.empty(0, np.int64))
    if has_ovr:
        if sample_meta is None:
            raise PredictError(
                "sample_meta is required when track overrides are supplied"
            )
        ovr_grid = sample_grid(sample_meta)

    if ovr.gc is not None:
        gc_100k = _coarsen_1d_track(ovr.gc, ovr_grid, dst, "gc")
        gc_q_100k = _coarsen_gc_quantiles(ovr.gc_quantiles, ovr_grid, dst)
        if gc_100k is not None:
            g_arr = np.asarray(ovr.gc, dtype=np.float64)
            g_ok = np.isfinite(g_arr) & (g_arr >= 0.0) & (g_arr <= 1.0)
            usable_100k &= _coarsen_mask(g_ok, ovr_grid, dst, fill=1.0) >= 0.5
    else:
        gc_100k = _coarsen_1d_track(ref_gc, ref_grid, dst, "gc")
        gc_q_100k = (
            _coarsen_gc_quantiles(ovr.gc_quantiles, ovr_grid, dst)
            if ovr.gc_quantiles is not None
            else _coarsen_gc_quantiles(ref_gc_q, ref_grid, dst)
        )

    if ovr.mappability is not None:
        map_100k = _coarsen_1d_track(ovr.mappability, ovr_grid, dst, "mappability")
        m_arr = np.asarray(ovr.mappability, dtype=np.float64)
        m_keep = np.where(
            np.isfinite(m_arr) & (m_arr >= 0.0),
            m_arr >= float(min_mappability),
            ~np.isnan(m_arr),
        )
        usable_100k &= _coarsen_mask(m_keep, ovr_grid, dst, fill=1.0) >= 0.5
    else:
        map_100k = _coarsen_1d_track(ref_map, ref_grid, dst, "mappability")

    if ovr.n_mask is not None:
        n_arr = np.asarray(ovr.n_mask, dtype=np.bool_)
        if n_arr.shape != (len(ovr_grid[0]),):
            raise PredictError(f"n_mask length {n_arr.size} != {len(ovr_grid[0])}")
        usable_100k &= _coarsen_mask(n_arr, ovr_grid, dst, fill=0.0) < 0.5
    return usable_100k, gc_100k, gc_q_100k, map_100k


def fit_100k_exogenous_expected(
    counts_100k: NDArray[np.floating],
    usable_100k: NDArray[np.bool_],
    contig_names_100k: Sequence[str],
    gc_100k: NDArray[np.floating] | None,
    gc_q_100k: NDArray[np.floating] | None,
    map_100k: NDArray[np.floating] | None,
    *,
    starts_100k: NDArray[np.int64] | None = None,
    ends_100k: NDArray[np.int64] | None = None,
    bin_size: int = 100_000,
    min_mappability: float = DEFAULT_MIN_MAPPABILITY,
    autosomes: Sequence[str] | None = None,
    sex_contigs: Sequence[str] | None = None,
    sex_signal_contig: str | None = None,
    threads: int = 1,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Fit unified 100 kb exogenous Poisson GLM excluding chr13/18/21 and return (expected_100k, rx_100k)."""
    c_arr = np.asarray(counts_100k, dtype=np.float64)
    is_1d = c_arr.ndim == 1
    c_2d = c_arr[:, None] if is_1d else c_arr
    n_bins, n_samples = c_2d.shape
    u_arr = np.asarray(usable_100k, dtype=np.bool_)
    if len(contig_names_100k) != n_bins or u_arr.shape != (n_bins,):
        raise PredictError(
            f"100 kb inputs misaligned: counts={n_bins}, contigs={len(contig_names_100k)}, usable={u_arr.shape}"
        )
    if n_bins == 0 or n_samples == 0:
        return np.zeros_like(c_arr, dtype=np.float64), np.ones(
            n_samples, dtype=np.float64
        )

    exposure_100k = (
        compute_bin_exposure(starts_100k, ends_100k, max(1, bin_size)).astype(
            np.float64
        )
        if (starts_100k is not None and ends_100k is not None)
        else np.ones(n_bins, dtype=np.float64)
    )
    auto_excl_t13_18_21, chrx_mask, chry_mask = resolve_contig_masks(
        contig_names_100k,
        autosomes=autosomes,
        sex_contigs=sex_contigs,
        sex_signal_contig=sex_signal_contig,
    )
    norm_c = [normalize_chr(str(c)) for c in contig_names_100k]
    is_t13_18_21 = np.isin(norm_c, list(_EXCLUDED_PRENATAL_AUTOSOMES))
    auto_all_mask = auto_excl_t13_18_21 | (is_t13_18_21 & ~chrx_mask & ~chry_mask)
    usable_glm = u_arr & (auto_all_mask | chrx_mask)

    eff_gc = gc_100k
    eff_gc_q = gc_q_100k
    eff_map = map_100k
    has_x = bool(np.any(usable_glm & chrx_mask))
    has_a = bool(np.any(usable_glm & auto_excl_t13_18_21))
    if eff_gc is not None:
        g_arr = np.asarray(eff_gc, dtype=np.float64)
        g_ok = np.isfinite(g_arr) & (g_arr >= 0.0) & (g_arr <= 1.0)
        if (has_a and not np.any(usable_glm & auto_excl_t13_18_21 & g_ok)) or (
            has_x and not np.any(usable_glm & chrx_mask & g_ok)
        ):
            eff_gc = None
            eff_gc_q = None
    if eff_map is not None:
        m_arr = np.asarray(eff_map, dtype=np.float64)
        m_ok = np.isfinite(m_arr) & (m_arr >= float(min_mappability))
        if (has_a and not np.any(usable_glm & auto_excl_t13_18_21 & m_ok)) or (
            has_x and not np.any(usable_glm & chrx_mask & m_ok)
        ):
            eff_map = None

    _, c_ids = np.unique(norm_c, return_inverse=True)
    expected, active_cov, _ = fit_exogenous_expected_counts(
        c_arr,
        exposure_100k,
        usable_glm,
        c_ids.astype(np.int32),
        bin_size=max(1, bin_size),
        gc=eff_gc,
        gc_quantiles=eff_gc_q,
        mappability=eff_map,
        min_mappability=min_mappability,
        fit_mask=auto_excl_t13_18_21,
        threads=threads,
    )
    expected_2d = expected[:, None] if is_1d else expected
    rx_100k = np.ones(n_samples, dtype=np.float64)
    u_x = active_cov & chrx_mask
    u_a = active_cov & auto_excl_t13_18_21
    for i in range(n_samples):
        c_i = c_2d[:, i]
        e_i = expected_2d[:, i]
        valid_i = np.isfinite(e_i) & (e_i > 0.0) & np.isfinite(c_i) & (c_i >= 0.0)
        ux_i = u_x & valid_i
        ua_i = u_a & valid_i
        if np.any(ux_i) and np.any(ua_i):
            sum_ex = float(np.sum(e_i[ux_i]))
            sum_ea = float(np.sum(e_i[ua_i]))
            sum_ca = float(np.sum(c_i[ua_i]))
            if sum_ex > 0.0 and sum_ea > 0.0 and sum_ca > 0.0:
                rx_100k[i] = float(
                    (float(np.sum(c_i[ux_i])) / sum_ex) / (sum_ca / sum_ea)
                )
    return expected, rx_100k
