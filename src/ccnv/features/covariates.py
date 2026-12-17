"""Genomic covariate masking and standardized exogenous feature extraction."""

from __future__ import annotations

import math

import numpy as np
import pyarrow as pa
from numpy.typing import NDArray

from ccnv.models import (
    DEFAULT_MIN_MAPPABILITY,
    CovariateError,
)
from ccnv.stats import (
    build_exogenous_covariate_basis as _build_exogenous_covariate_basis,
)
from ccnv.stats import (
    estimate_superblock_scales,
    standardize_column,
)
from ccnv.stats import (
    fit_poisson_covariate_trends as _fit_poisson_covariate_trends,
)

__all__ = [
    "covariate_features",
    "decode_opt_sentinel_track",
    "fit_exogenous_expected_counts",
    "mask_covariates",
    "table_col_np",
    "validate_min_mappability",
]


def table_col_np[ScalarT: np.generic](
    table: pa.Table, name: str, dtype: type[ScalarT]
) -> NDArray[ScalarT]:
    """Extract a PyArrow table column as a contiguous NumPy array of ``dtype``."""
    return np.asarray(
        table.column(name).combine_chunks().to_numpy(zero_copy_only=False), dtype=dtype
    )


def decode_opt_sentinel_track[ScalarT: np.floating](
    table: pa.Table, name: str, dtype: type[ScalarT]
) -> NDArray[ScalarT] | None:
    """Decode a negative-sentinel PyArrow float column into a ``NaN``-masked array or ``None``."""
    raw = table_col_np(table, name, dtype)
    valid = np.isfinite(raw) & (raw >= 0.0)
    return (
        np.where(valid, raw, np.nan).astype(dtype, copy=False)
        if np.any(valid)
        else None
    )


def validate_min_mappability(min_mappability: float) -> None:
    """Reject non-finite or out-of-range mappability thresholds."""
    if (
        isinstance(min_mappability, bool)
        or not math.isfinite(min_mappability)
        or min_mappability < 0.0
        or min_mappability > 1.0
    ):
        raise CovariateError("min_mappability must be a finite number in [0, 1]")


def mask_covariates(
    usable: NDArray[np.bool_],
    *,
    gc: NDArray[np.floating] | None = None,
    mappability: NDArray[np.floating] | None = None,
    n_mask: NDArray[np.bool_] | None = None,
    min_mappability: float = DEFAULT_MIN_MAPPABILITY,
) -> NDArray[np.bool_]:
    """Filter usable bins by mappability threshold, valid GC, and N-base mask."""
    validate_min_mappability(min_mappability)
    out = np.asarray(usable, dtype=np.bool_).copy()
    if mappability is not None:
        map_arr = np.asarray(mappability, dtype=np.float64)
        if np.any(np.isfinite(map_arr)):
            out &= np.isfinite(map_arr) & (map_arr >= min_mappability)
    if gc is not None:
        gc_arr = np.asarray(gc, dtype=np.float64)
        if np.any(np.isfinite(gc_arr)) or n_mask is not None:
            out &= np.isfinite(gc_arr) & (gc_arr >= 0.0) & (gc_arr <= 1.0)
    if n_mask is not None:
        out &= ~np.asarray(n_mask, dtype=np.bool_)
    return out


def covariate_features(
    usable: NDArray[np.bool_],
    gc: NDArray[np.floating] | None = None,
    mappability: NDArray[np.floating] | None = None,
    ref_frag_len: NDArray[np.floating] | None = None,
    ref_ep_rate: NDArray[np.floating] | None = None,
    *,
    fit_mask: NDArray[np.bool_] | None = None,
) -> NDArray[np.float64] | None:
    """Return standardized exogenous feature matrix for unmasked bins."""
    mask = np.asarray(usable, dtype=np.bool_)
    if int(np.count_nonzero(mask)) == 0:
        return None

    fit_sub: NDArray[np.bool_] | None = None
    if fit_mask is not None:
        fm = np.asarray(fit_mask, dtype=np.bool_)
        if fm.shape != mask.shape:
            raise CovariateError("fit_mask must match usable mask shape")
        fit_in_u = fm[mask]
        if int(np.count_nonzero(fit_in_u)) >= 2:
            fit_sub = fit_in_u

    features: list[NDArray[np.float64]] = []
    for arr in (gc, mappability, ref_frag_len, ref_ep_rate):
        if arr is None:
            continue
        sub = np.asarray(arr, dtype=np.float64)[mask]
        if fit_sub is None:
            z_col = standardize_column(sub)
        else:
            ref_vals = sub[fit_sub]
            if not np.all(np.isfinite(ref_vals)):
                z_col = None
            else:
                mean = float(np.mean(ref_vals))
                std = float(np.sqrt(np.mean(np.square(ref_vals - mean))))
                filled = np.where(np.isfinite(sub), sub, mean)
                z_col = (
                    (filled - mean) / std if math.isfinite(std) and std > 1e-6 else None
                )
        if z_col is not None:
            features.append(z_col)

    if not features:
        return None
    return np.column_stack(features)


def fit_exogenous_expected_counts(
    counts: NDArray[np.floating] | NDArray[np.integer],
    exposure: NDArray[np.floating],
    usable: NDArray[np.bool_],
    contig_ids: NDArray[np.integer],
    *,
    bin_size: int,
    gc: NDArray[np.floating] | None = None,
    gc_quantiles: NDArray[np.floating] | None = None,
    mappability: NDArray[np.floating] | None = None,
    n_mask: NDArray[np.bool_] | None = None,
    ref_frag_len: NDArray[np.floating] | None = None,
    ref_ep_rate: NDArray[np.floating] | None = None,
    min_mappability: float = DEFAULT_MIN_MAPPABILITY,
    fit_mask: NDArray[np.bool_] | None = None,
    size_factors: NDArray[np.floating] | None = None,
    threads: int = 1,
) -> tuple[NDArray[np.float64], NDArray[np.bool_], NDArray[np.float64]]:
    """Fit exogenous Poisson covariate trends and 1 Mb super-block expected counts."""
    counts_arr = np.asarray(counts, dtype=np.float64)
    is_1d = counts_arr.ndim == 1
    counts_2d = counts_arr[:, np.newaxis] if is_1d else counts_arr
    n_bins, n_samples = counts_2d.shape
    exp_arr = np.asarray(exposure, dtype=np.float64)
    cov_usable = mask_covariates(
        usable,
        gc=gc,
        mappability=mappability,
        n_mask=n_mask,
        min_mappability=min_mappability,
    )
    active_cov = (
        cov_usable & np.all(np.isfinite(counts_2d) & (counts_2d >= 0.0), axis=1)
        if n_samples > 0
        else cov_usable
    )
    fit_cov = (
        active_cov & np.asarray(fit_mask, dtype=np.bool_)
        if fit_mask is not None
        else active_cov
    )
    if not np.any(fit_cov) or (
        n_samples > 0 and float(np.sum(counts_2d[fit_cov])) <= 0.0
    ):
        fit_cov = active_cov

    design_u = _build_exogenous_covariate_basis(
        active_cov,
        bin_size=bin_size,
        gc=gc,
        gc_quantiles=gc_quantiles,
        mappability=mappability,
        ref_frag_len=ref_frag_len,
        ref_ep_rate=ref_ep_rate,
        fit_mask=fit_cov if fit_mask is not None else None,
    )
    if n_samples == 0 or not np.any(active_cov):
        empty_exp = (
            np.zeros(n_bins, dtype=np.float64)
            if is_1d
            else np.zeros((n_bins, n_samples), dtype=np.float64)
        )
        return empty_exp, active_cov, np.ones(n_samples, dtype=np.float64)

    if n_samples == 1:
        t_mu = _fit_poisson_covariate_trends(
            counts_2d[:, 0],
            np.ones(1, dtype=np.float64),
            exp_arr,
            active_cov,
            design_u,
            fit_mask=fit_cov,
            threads=threads,
        )[:, 0].astype(np.float64)
        scales = estimate_superblock_scales(
            counts_2d[:, 0],
            contig_ids,
            usable=fit_cov,
            bin_size=bin_size,
            reference=t_mu,
        )
        e0 = np.zeros(n_bins, dtype=np.float64)
        e0[active_cov] = np.maximum(float(scales[0]) * t_mu[active_cov], 1e-12)
        return (e0 if is_1d else e0[:, np.newaxis]), active_cov, scales

    sf_in = (
        np.asarray(size_factors, dtype=np.float64)
        if size_factors is not None
        else estimate_superblock_scales(
            counts_2d, contig_ids, usable=fit_cov, bin_size=bin_size
        )
    )
    t_mu_2d = _fit_poisson_covariate_trends(
        counts_2d,
        sf_in,
        exp_arr,
        active_cov,
        design_u,
        fit_mask=fit_cov,
        threads=threads,
    ).astype(np.float64)
    expected_2d = np.zeros((n_bins, n_samples), dtype=np.float64)
    expected_2d[active_cov] = np.maximum(
        t_mu_2d[active_cov] * sf_in[np.newaxis, :], 1e-12
    )
    return expected_2d, active_cov, sf_in
