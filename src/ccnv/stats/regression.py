"""Exogenous log-link Poisson covariate regression, logit ensembles, and robust location estimators."""

from __future__ import annotations

import math
import sys
import warnings
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal, overload

import numpy as np
import scipy.special
from numpy.typing import ArrayLike, NDArray
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import ElasticNetCV, PoissonRegressor, RidgeCV
from sklearn.model_selection import KFold
from sklearn.preprocessing import SplineTransformer

from ccnv._core import GC_QUANTILE_EDGES
from ccnv.models.buffers import alloc_f32_matrix, close_memmap
from ccnv.models.exceptions import InvalidInputError

_MIN_VARIANCE_STD: Final[float] = 1e-6
_MIN_DISTINCT_VALUES: Final[int] = 5
_DISTINCT_CHUNK_SIZE: Final[int] = 65_536
_GC_QUANTILE_MIN_BIN_SIZE: Final[int] = 25_000
_GC_QUANTILE_NUM_BANDS: Final[int] = len(GC_QUANTILE_EDGES) - 1
_GC_BAND_MIDPOINTS: Final[tuple[float, ...]] = tuple(
    0.5 * (float(GC_QUANTILE_EDGES[i]) + float(GC_QUANTILE_EDGES[i + 1]))
    for i in range(_GC_QUANTILE_NUM_BANDS)
)
_POISSON_ALPHA: Final[float] = 1e-4
_POISSON_MAX_ITER: Final[int] = 100
_POISSON_PRECAP_Z: Final[float] = 6.0
_POISSON_WINSOR_Z: Final[float] = 3.5
_POISSON_WINSOR_PASSES: Final[int] = 2
_POISSON_EXP_CLIP: Final[float] = 20.0
_GEMM_ROW_CHUNK: Final[int] = 65_536
_GEMM_SAMPLE_BATCH: Final[int] = 128

__all__ = [
    "ExogenousBasisParams",
    "LogitEnsembleFit",
    "build_exogenous_covariate_basis",
    "evaluate_poisson_covariate_trends",
    "fit_logit_linear_ensemble",
    "fit_poisson_covariate_trends",
    "half_sample_mode",
    "hsm_biweight_mode",
    "mad_scale",
    "standardize_column",
]


@dataclass(frozen=True, slots=True)
class LogitEnsembleFit:
    """Fitted K-fold logit-link convex RidgeCV + ElasticNetCV ensemble."""

    weights: NDArray[np.float64]
    intercept: float
    feat_mean: NDArray[np.float64]
    feat_std: NDArray[np.float64]
    oof_rmse: float


def _count_distinct_up_to(
    arr: NDArray[np.floating],
    limit: int,
) -> int:
    """Count distinct finite values in arr up to limit via O(1) probe + chunk scan."""
    if limit <= 0:
        return 0
    flat = np.asarray(arr, dtype=np.float64).ravel()
    if flat.size == 0 or not np.all(np.isfinite(flat)):
        return 0

    step = max(1, flat.size // 64)
    seen: set[float] = set()
    for val in flat[::step]:
        seen.add(float(val))
        if len(seen) >= limit:
            return limit
    if step == 1:
        return len(seen)

    for start in range(0, flat.size, _DISTINCT_CHUNK_SIZE):
        chunk = flat[start : start + _DISTINCT_CHUNK_SIZE]
        unseen = np.ones(chunk.shape[0], dtype=np.bool_)
        for known in seen:
            unseen &= chunk != known
        while np.any(unseen):
            first_new = float(chunk[int(np.argmax(unseen))])
            seen.add(first_new)
            if len(seen) >= limit:
                return limit
            unseen &= chunk != first_new
    return len(seen)


def _require_pos_int(val: object, name: str) -> None:
    if not isinstance(val, int) or isinstance(val, bool) or val <= 0:
        raise InvalidInputError(f"{name} must be a positive integer")


def _fit_mean_std(arr: NDArray[np.float64]) -> tuple[float, float] | None:
    if arr.size < 2 or not np.all(np.isfinite(arr)):
        return None
    m = float(np.mean(arr))
    s = float(np.sqrt(np.mean(np.square(arr - m))))
    return (m, s) if math.isfinite(s) and s > _MIN_VARIANCE_STD else None


def standardize_column(arr: NDArray[np.float64]) -> NDArray[np.float64] | None:
    """Center and scale a 1D float64 vector when population std exceeds threshold."""
    st = _fit_mean_std(arr)
    return None if st is None else (arr - st[0]) / st[1]


def mad_scale(values: ArrayLike) -> float:
    """Compute Gaussian-consistent Median Absolute Deviation (1.4826 * MAD)."""
    arr = np.asarray(values, dtype=np.float64)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return 0.0
    med = float(np.median(finite))
    return 1.4826 * float(np.median(np.abs(finite - med)))


def _flag_excess_variance_outliers(
    var_trim: NDArray[np.float64],
    v_shot: NDArray[np.float64],
    eval_mask: NDArray[np.bool_],
    *,
    f_loco: NDArray[np.float64] | None = None,
    mad_mult: float,
    phi_floor: float,
) -> NDArray[np.bool_]:
    """Flag bins whose trimmed excess variance exceeds median + mad_mult * MAD and phi_floor."""
    if not bool(np.any(eval_mask)):
        return np.zeros(var_trim.shape[0], dtype=np.bool_)
    scaled = var_trim / np.maximum(f_loco, 1e-12) if f_loco is not None else var_trim
    v_diff = np.where(eval_mask, scaled - v_shot, 0.0)
    v_ex = np.maximum(0.0, v_diff)
    thresh = max(
        float(np.median(v_ex[eval_mask])) + mad_mult * mad_scale(v_diff[eval_mask]),
        phi_floor,
    )
    return eval_mask & (v_ex > thresh)


def half_sample_mode(values: ArrayLike) -> float:
    """Compute Robertson-Cryer O(N log N) iterative Half-Sample Mode."""
    arr = np.asarray(values, dtype=np.float64)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return 0.0
    s = np.sort(finite)
    while s.size > 3:
        n = int(s.size)
        half = (n + 1) // 2
        widths = s[half - 1 :] - s[: n - half + 1]
        min_w = float(np.min(widths))
        ties = np.flatnonzero(widths <= min_w + 1e-15)
        best = int(ties[ties.size // 2])
        s = s[best : best + half]
    if s.size == 1:
        return float(s[0])
    if s.size == 2:
        return 0.5 * float(s[0] + s[1])
    d0 = float(s[1] - s[0])
    d1 = float(s[2] - s[1])
    if d0 < d1:
        return 0.5 * float(s[0] + s[1])
    if d1 < d0:
        return 0.5 * float(s[1] + s[2])
    return float(s[1])


def hsm_biweight_mode(
    values: ArrayLike,
    weights: ArrayLike | None = None,
) -> float:
    """Refine Half-Sample Mode with 2-step precision-weighted Tukey biweight."""
    vals = np.asarray(values, dtype=np.float64)
    if weights is not None:
        w_arr = np.asarray(weights, dtype=np.float64)
        if w_arr.shape != vals.shape:
            raise InvalidInputError(
                f"weights shape {w_arr.shape} must match values shape {vals.shape}"
            )
        valid = np.isfinite(vals) & np.isfinite(w_arr) & (w_arr > 0.0)
        vals = vals[valid]
        base_w: NDArray[np.float64] | None = w_arr[valid]
    else:
        vals = vals[np.isfinite(vals)]
        base_w = None

    if vals.size == 0:
        return 0.0
    m = half_sample_mode(vals)
    if vals.size < 6:
        return m
    mad = 1.4826 * float(np.median(np.abs(vals - m)))
    if mad <= 1e-8:
        return m
    c = 3.5 * mad
    eff_w = np.ones_like(vals) if base_w is None else base_w
    for _ in range(2):
        u = (vals - m) / c
        inlier = np.abs(u) < 1.0
        if not np.any(inlier):
            return m
        w = np.where(inlier, eff_w * np.square(1.0 - np.square(u)), 0.0)
        w_sum = float(np.sum(w))
        if w_sum <= 0.0:
            return m
        m = float(np.sum(w * vals)) / w_sum
    return m


def _fit_convex_logit_pair(
    x_mat: NDArray[np.float64],
    u_vec: NDArray[np.float64],
    ridge_alphas: NDArray[np.float64],
    l1_ratios: Sequence[float],
    enet_alphas: NDArray[np.float64] | None,
    seed: int,
    max_iter: int,
) -> tuple[NDArray[np.float64], float]:
    """Fit one 50/50 RidgeCV + ElasticNetCV linear pair in logit space."""
    cv_folds = min(5, max(2, int(x_mat.shape[0])))
    ridge = RidgeCV(alphas=ridge_alphas)
    enet = ElasticNetCV(
        l1_ratio=list(l1_ratios),
        alphas=100 if enet_alphas is None else enet_alphas,
        cv=cv_folds,
        random_state=seed,
        max_iter=max_iter,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", (ConvergenceWarning, UserWarning))
        ridge.fit(x_mat, u_vec)
        enet.fit(x_mat, u_vec)
    w_ens = 0.5 * (
        np.asarray(ridge.coef_, dtype=np.float64)
        + np.asarray(enet.coef_, dtype=np.float64)
    )
    return w_ens, 0.5 * (float(ridge.intercept_) + float(enet.intercept_))


def fit_logit_linear_ensemble(
    X: ArrayLike,
    y: ArrayLike,
    *,
    standardize: bool = False,
    l1_ratios: Sequence[float] = (0.1, 0.5),
    ridge_alphas: ArrayLike | None = None,
    enet_alphas: ArrayLike | None = None,
    seed: int = 42,
    max_iter: int = 3000,
    compute_oof: bool = True,
) -> LogitEnsembleFit:
    """Fit a K-fold OOF convex logit-link RidgeCV + ElasticNetCV ensemble."""
    x_arr = np.asarray(X, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64).ravel()
    if x_arr.ndim != 2:
        raise InvalidInputError("X must be a 2D feature matrix")
    n_samples, n_features = x_arr.shape
    if y_arr.size != n_samples:
        raise InvalidInputError(
            f"y length {y_arr.size} must match X row count {n_samples}"
        )

    valid_x = (
        np.all(np.isfinite(x_arr), axis=1)
        if n_features > 0
        else np.ones(n_samples, dtype=np.bool_)
    )
    valid = valid_x & np.isfinite(y_arr)
    x_stat = x_arr[valid] if np.any(valid) else x_arr[valid_x]
    if standardize and x_stat.shape[0] > 0 and n_features > 0:
        feat_mean = np.mean(x_stat, axis=0)
        feat_std = np.std(x_stat, axis=0)
        feat_std = np.where(feat_std < _MIN_VARIANCE_STD, 1.0, feat_std)
    else:
        feat_mean = np.zeros(n_features, dtype=np.float64)
        feat_std = np.ones(n_features, dtype=np.float64)

    n_valid = int(np.count_nonzero(valid))
    x_sub = x_arr[valid]
    y_clip = np.clip(y_arr[valid], 0.005, 0.85) if n_valid > 0 else np.empty(0)
    if n_valid < 3 or n_features == 0 or float(np.ptp(y_clip)) < 1e-4:
        base_y = 0.10 if n_valid == 0 else float(np.clip(np.mean(y_clip), 0.005, 0.85))
        return LogitEnsembleFit(
            np.zeros(n_features, dtype=np.float64),
            float(scipy.special.logit(base_y)),
            feat_mean,
            feat_std,
            0.25,
        )

    r_alphas = (
        np.logspace(-2, 4, 40)
        if ridge_alphas is None
        else np.asarray(ridge_alphas, dtype=np.float64)
    )
    e_alphas = (
        None if enet_alphas is None else np.asarray(enet_alphas, dtype=np.float64)
    )
    u = np.asarray(scipy.special.logit(y_clip), dtype=np.float64)
    z_full = (x_sub - feat_mean) / feat_std if standardize else x_sub
    weights, intercept = _fit_convex_logit_pair(
        z_full, u, r_alphas, l1_ratios, e_alphas, seed, max_iter
    )
    if not compute_oof:
        return LogitEnsembleFit(weights, intercept, feat_mean, feat_std, 0.0)

    cv_outer = min(5, n_valid)
    oof_u = np.empty(n_valid, dtype=np.float64)
    kfold = KFold(n_splits=cv_outer, shuffle=True, random_state=seed)
    for tr_idx, va_idx in kfold.split(x_sub):
        u_tr = u[tr_idx]
        if tr_idx.size < 2 or float(np.ptp(u_tr)) < 1e-6:
            oof_u[va_idx] = float(np.mean(u_tr)) if tr_idx.size > 0 else intercept
            continue
        if standardize:
            f_mean = np.mean(x_sub[tr_idx], axis=0)
            f_std = np.where(
                (raw_s := np.std(x_sub[tr_idx], axis=0)) < _MIN_VARIANCE_STD, 1.0, raw_s
            )
            x_tr, x_va = (
                (x_sub[tr_idx] - f_mean) / f_std,
                (x_sub[va_idx] - f_mean) / f_std,
            )
        else:
            x_tr, x_va = x_sub[tr_idx], x_sub[va_idx]
        w_fold, b_fold = _fit_convex_logit_pair(
            x_tr, u_tr, r_alphas, l1_ratios, e_alphas, seed, max_iter
        )
        oof_u[va_idx] = x_va @ w_fold + b_fold

    oof_pred = np.asarray(scipy.special.expit(oof_u), dtype=np.float64)
    oof_rmse = max(float(np.sqrt(np.mean(np.square(oof_pred - y_clip)))), 0.005)
    return LogitEnsembleFit(weights, intercept, feat_mean, feat_std, oof_rmse)


@dataclass(frozen=True, slots=True)
class _SplineTerm:
    """Fitted clamped quantile B-spline transformer, moments, and optional GC interaction."""

    track: Literal["gc", "mappability", "ref_frag_len", "ref_ep_rate"]
    spline: SplineTransformer
    cols: tuple[tuple[int, float, float], ...]
    z_stats: tuple[float, float]
    inter_stats: tuple[float, float] | None = None


def _fit_spline_term(
    track: Literal["gc", "mappability", "ref_frag_len", "ref_ep_rate"],
    arr: NDArray[np.floating] | None,
    fit_sel: NDArray[np.bool_],
    degree: int,
    n_knots: int,
    z_gc_fit: NDArray[np.float64] | None = None,
) -> tuple[_SplineTerm, NDArray[np.float64]] | None:
    if arr is None:
        return None
    sub = np.asarray(arr[fit_sel], dtype=np.float64)
    if _count_distinct_up_to(sub, _MIN_DISTINCT_VALUES) < _MIN_DISTINCT_VALUES:
        return None
    z_st = _fit_mean_std(sub)
    if z_st is None:
        return None
    sp = SplineTransformer(
        n_knots=n_knots,
        degree=degree,
        knots="quantile",
        extrapolation="constant",
        include_bias=False,
    )
    mat = np.asarray(sp.fit_transform(sub.reshape(-1, 1)), dtype=np.float64)
    kept = tuple(
        (j, st[0], st[1])
        for j in range(mat.shape[1])
        if (st := _fit_mean_std(mat[:, j])) is not None
    )
    if not kept:
        return None
    z_vec = (sub - z_st[0]) / z_st[1]
    inter = _fit_mean_std(z_gc_fit * z_vec) if z_gc_fit is not None else None
    return _SplineTerm(track, sp, kept, z_st, inter), z_vec


def _validate_exog_tracks(
    usable: NDArray[np.bool_],
    gc: NDArray[np.floating] | None,
    gc_quantiles: NDArray[np.floating] | None,
    mappability: NDArray[np.floating] | None,
    ref_frag_len: NDArray[np.floating] | None,
    ref_ep_rate: NDArray[np.floating] | None,
) -> tuple[
    NDArray[np.bool_],
    dict[str, NDArray[np.floating] | None],
    NDArray[np.floating] | None,
]:
    mask = np.asarray(usable, dtype=np.bool_)
    if mask.ndim != 1:
        raise InvalidInputError("usable must be a 1D boolean mask")
    n_bins = mask.shape[0]
    tracks: dict[str, NDArray[np.floating] | None] = {}
    for name, raw in (
        ("gc", gc),
        ("mappability", mappability),
        ("ref_frag_len", ref_frag_len),
        ("ref_ep_rate", ref_ep_rate),
    ):
        arr = None if raw is None else np.asarray(raw)
        if arr is not None and (arr.ndim != 1 or arr.shape[0] != n_bins):
            raise InvalidInputError(f"{name} must be 1D of length {n_bins}")
        tracks[name] = arr
    q_arr = None if gc_quantiles is None else np.asarray(gc_quantiles)
    if q_arr is not None and q_arr.shape != (n_bins, _GC_QUANTILE_NUM_BANDS):
        raise InvalidInputError(
            f"gc_quantiles must have shape ({n_bins}, {_GC_QUANTILE_NUM_BANDS})"
        )
    return mask, tracks, q_arr


@dataclass(frozen=True, slots=True)
class ExogenousBasisParams:
    """Compact fitted spline knots and standardization moments for O(U_sex) basis evaluation."""

    bin_size: int
    n_features: int
    gc_q: tuple[tuple[int, float, float], ...] = ()
    gc_z_stats: tuple[float, float] | None = None
    gc_z_from_quantiles: bool = False
    terms: tuple[_SplineTerm, ...] = ()

    def _transform_validated(
        self,
        mask: NDArray[np.bool_],
        tracks: dict[str, NDArray[np.floating] | None],
        q_arr: NDArray[np.floating] | None,
    ) -> NDArray[np.float64]:
        n_u = int(np.count_nonzero(mask))
        if n_u == 0 or self.n_features == 0:
            return np.empty((n_u, self.n_features), dtype=np.float64)
        z0 = np.zeros(n_u, dtype=np.float64)
        cols: list[NDArray[np.float64]] = []
        z_gc: NDArray[np.float64] | None = None
        if self.gc_q:
            q_sub = (
                np.asarray(q_arr[mask], dtype=np.float64) if q_arr is not None else None
            )
            q_ok = q_sub is not None and bool(np.all(np.isfinite(q_sub)))
            cols.extend(
                (q_sub[:, j] - m) / s if (q_sub is not None and q_ok) else z0.copy()
                for j, m, s in self.gc_q
            )
            if self.gc_z_stats is not None:
                gm, gs = self.gc_z_stats
                if self.gc_z_from_quantiles and q_sub is not None and q_ok:
                    z_gc = (q_sub @ np.asarray(_GC_BAND_MIDPOINTS) - gm) / gs
                elif not self.gc_z_from_quantiles and tracks["gc"] is not None:
                    rg = np.asarray(tracks["gc"][mask], dtype=np.float64)
                    z_gc = (np.where(np.isfinite(rg), rg, gm) - gm) / gs
        for t in self.terms:
            src = tracks[t.track]
            if src is None:
                n_pad = len(t.cols) + (1 if t.inter_stats else 0)
                cols.extend(z0.copy() for _ in range(n_pad))
                continue
            vals = np.asarray(src[mask], dtype=np.float64)
            if not np.all(np.isfinite(vals)):
                vals = np.where(np.isfinite(vals), vals, t.z_stats[0])
            mat = np.asarray(t.spline.transform(vals.reshape(-1, 1)), dtype=np.float64)
            cols.extend((mat[:, j] - m) / s for j, m, s in t.cols)
            zv = (vals - t.z_stats[0]) / t.z_stats[1]
            if t.track == "gc":
                z_gc = zv
            elif t.inter_stats is not None:
                im, istd = t.inter_stats
                cols.append((z_gc * zv - im) / istd if z_gc is not None else z0.copy())
        return (
            np.ascontiguousarray(np.column_stack(cols), dtype=np.float64)
            if cols
            else np.empty((n_u, 0), dtype=np.float64)
        )

    def transform(
        self,
        usable: NDArray[np.bool_],
        *,
        gc: NDArray[np.floating] | None = None,
        gc_quantiles: NDArray[np.floating] | None = None,
        mappability: NDArray[np.floating] | None = None,
        ref_frag_len: NDArray[np.floating] | None = None,
        ref_ep_rate: NDArray[np.floating] | None = None,
    ) -> NDArray[np.float64]:
        """Evaluate fitted exogenous covariate basis on usable bins without refitting."""
        mask, tracks, q_arr = _validate_exog_tracks(
            usable, gc, gc_quantiles, mappability, ref_frag_len, ref_ep_rate
        )
        return self._transform_validated(mask, tracks, q_arr)


@overload
def build_exogenous_covariate_basis(
    usable: NDArray[np.bool_],
    *,
    bin_size: int,
    gc: NDArray[np.floating] | None = None,
    gc_quantiles: NDArray[np.floating] | None = None,
    mappability: NDArray[np.floating] | None = None,
    ref_frag_len: NDArray[np.floating] | None = None,
    ref_ep_rate: NDArray[np.floating] | None = None,
    fit_mask: NDArray[np.bool_] | None = None,
    return_params: Literal[False] = False,
) -> NDArray[np.float64]: ...


@overload
def build_exogenous_covariate_basis(
    usable: NDArray[np.bool_],
    *,
    bin_size: int,
    gc: NDArray[np.floating] | None = None,
    gc_quantiles: NDArray[np.floating] | None = None,
    mappability: NDArray[np.floating] | None = None,
    ref_frag_len: NDArray[np.floating] | None = None,
    ref_ep_rate: NDArray[np.floating] | None = None,
    fit_mask: NDArray[np.bool_] | None = None,
    return_params: Literal[True],
) -> tuple[NDArray[np.float64], ExogenousBasisParams]: ...


def build_exogenous_covariate_basis(
    usable: NDArray[np.bool_],
    *,
    bin_size: int,
    gc: NDArray[np.floating] | None = None,
    gc_quantiles: NDArray[np.floating] | None = None,
    mappability: NDArray[np.floating] | None = None,
    ref_frag_len: NDArray[np.floating] | None = None,
    ref_ep_rate: NDArray[np.floating] | None = None,
    fit_mask: NDArray[np.bool_] | None = None,
    return_params: bool = False,
) -> NDArray[np.float64] | tuple[NDArray[np.float64], ExogenousBasisParams]:
    """Build standardized exogenous covariate design matrix (U_u, K) on usable bins."""
    _require_pos_int(bin_size, "bin_size")
    mask, tracks, q_arr = _validate_exog_tracks(
        usable, gc, gc_quantiles, mappability, ref_frag_len, ref_ep_rate
    )
    if fit_mask is not None:
        fm = np.asarray(fit_mask, dtype=np.bool_)
        if fm.ndim != 1 or fm.shape[0] != mask.shape[0]:
            raise InvalidInputError(
                f"fit_mask must match usable length {mask.shape[0]}"
            )
        fit_sel = mask & fm
    else:
        fit_sel = mask

    n_u = int(np.count_nonzero(mask))
    if (
        n_u < _MIN_DISTINCT_VALUES
        or int(np.count_nonzero(fit_sel)) < _MIN_DISTINCT_VALUES
    ):
        empty_p = ExogenousBasisParams(bin_size=bin_size, n_features=0)
        empty_m = np.empty((n_u, 0), dtype=np.float64)
        return (empty_m, empty_p) if return_params else empty_m

    gc_q: tuple[tuple[int, float, float], ...] = ()
    gc_z_stats: tuple[float, float] | None = None
    gc_z_from_q = False
    z_gc_fit: NDArray[np.float64] | None = None
    terms: list[_SplineTerm] = []

    if q_arr is not None and bin_size >= _GC_QUANTILE_MIN_BIN_SIZE:
        q_fit = np.asarray(q_arr[fit_sel], dtype=np.float64)
        if bool(np.all(np.isfinite(q_fit))) and bool(np.all(np.isfinite(q_arr[mask]))):
            gc_q = tuple(
                (j, st[0], st[1])
                for j in range(_GC_QUANTILE_NUM_BANDS - 1)
                if (st := _fit_mean_std(q_fit[:, j])) is not None
            )
            if gc_q:
                if tracks["gc"] is not None:
                    g_sub = np.asarray(tracks["gc"][fit_sel], dtype=np.float64)
                    gc_z_stats = _fit_mean_std(g_sub)
                    if gc_z_stats is not None:
                        z_gc_fit = (g_sub - gc_z_stats[0]) / gc_z_stats[1]
                if z_gc_fit is None:
                    q_mid = q_fit @ np.asarray(_GC_BAND_MIDPOINTS, dtype=np.float64)
                    gc_z_stats = _fit_mean_std(q_mid)
                    if gc_z_stats is not None:
                        gc_z_from_q = True
                        z_gc_fit = (q_mid - gc_z_stats[0]) / gc_z_stats[1]

    if not gc_q:
        gc_fit = _fit_spline_term("gc", tracks["gc"], fit_sel, 3, 5)
        if gc_fit is not None:
            terms.append(gc_fit[0])
            z_gc_fit = gc_fit[1]

    specs: tuple[
        tuple[Literal["mappability", "ref_frag_len", "ref_ep_rate"], int, int, bool],
        ...,
    ] = (
        ("mappability", 2, 4, True),
        ("ref_frag_len", 3, 4, True),
        ("ref_ep_rate", 3, 4, False),
    )
    for t_name, deg, nk, want_inter in specs:
        res = _fit_spline_term(
            t_name, tracks[t_name], fit_sel, deg, nk, z_gc_fit if want_inter else None
        )
        if res is not None:
            terms.append(res[0])

    n_feat = len(gc_q) + sum(
        len(t.cols) + (1 if t.inter_stats is not None else 0) for t in terms
    )
    params = ExogenousBasisParams(
        bin_size, n_feat, gc_q, gc_z_stats, gc_z_from_q, tuple(terms)
    )
    design = params._transform_validated(mask, tracks, q_arr)
    return (design, params) if return_params else design


def _poisson_deviance_residuals(
    counts: NDArray[np.float64],
    mu: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Compute signed unit Poisson deviance residuals with exact 0 * log(0) == 0."""
    mu_safe = np.maximum(mu, 1e-12)
    c_safe = np.maximum(counts, 1e-12)
    half_dev = np.where(
        counts > 0.0,
        counts * np.log(c_safe / mu_safe) - (counts - mu_safe),
        mu_safe,
    )
    return np.sign(counts - mu_safe) * np.sqrt(2.0 * np.maximum(half_dev, 0.0))


def _winsorize_poisson_counts(
    counts: NDArray[np.float64],
    mu: NDArray[np.float64],
    z_threshold: float = _POISSON_WINSOR_Z,
    *,
    upper_only: bool = False,
) -> tuple[NDArray[np.float64], NDArray[np.float64] | None, bool]:
    """Clip outlier counts and compute inverse-square deviance damping weights."""
    dev = _poisson_deviance_residuals(counts, mu)
    tau = z_threshold * max(1.0, mad_scale(dev))

    hi = dev > tau
    lo = (dev < -tau) if not upper_only else np.zeros_like(hi)
    outliers = hi | lo
    if not np.any(outliers):
        return counts, None, False

    clipped = counts.copy()
    if np.any(hi):
        m_hi = np.maximum(mu[hi], 1e-12)
        delta_hi = 0.5 * (tau * tau) / m_hi
        u_hi = 1.0 + tau / np.sqrt(m_hi) + (tau * tau) / (3.0 * m_hi)
        for _ in range(3):
            u_hi = u_hi - (u_hi * np.log(u_hi) - u_hi + 1.0 - delta_hi) / np.log(u_hi)
        clipped[hi] = m_hi * u_hi

    if np.any(lo):
        m_lo = mu[lo]
        delta_lo = 0.5 * (tau * tau) / m_lo
        u_lo = np.maximum(1e-6, np.square(1.0 - 0.5 * tau / np.sqrt(m_lo)))
        for _ in range(4):
            step = (u_lo * np.log(u_lo) - u_lo + 1.0 - delta_lo) / np.log(u_lo)
            u_lo = np.clip(u_lo - step, 1e-9, 1.0 - 1e-9)
        clipped[lo] = m_lo * u_lo

    abs_dev = np.abs(dev)
    w_scale = np.ones(counts.shape[0], dtype=np.float64)
    w_scale[outliers] = np.square(tau / np.maximum(abs_dev[outliers], tau))
    return clipped, w_scale, True


def _fit_single_sample_poisson(
    c_fit: NDArray[np.float64],
    sf_val: float,
    exp_fit: NDArray[np.float64],
    x_fit: NDArray[np.float64],
    *,
    suppress_warnings: bool = True,
) -> tuple[float, NDArray[np.float64]]:
    """Fit zero-inclusive offset-equivalent Poisson GLM with outlier Winsorization."""
    if not np.all(np.isfinite(c_fit)) or np.any(c_fit < 0.0):
        raise InvalidInputError("counts must be finite and non-negative on usable bins")

    n_features = x_fit.shape[1]
    zero_coef = np.zeros(n_features, dtype=np.float64)
    w_fit = sf_val * exp_fit
    w_sum = float(np.sum(w_fit))
    c_total = float(np.sum(c_fit))
    if c_total <= 0.0 or w_sum <= 0.0:
        return -_POISSON_EXP_CLIP, zero_coef

    y_raw = c_fit / w_fit
    q95 = float(np.quantile(y_raw, 0.95))
    if q95 > 0.0:
        keep = y_raw <= q95
        r0 = float(np.sum(c_fit[keep]) / np.sum(w_fit[keep]))
    else:
        r0 = c_total / w_sum
    c_prev, w_scale0, _ = _winsorize_poisson_counts(
        c_fit, w_fit * max(r0, 1e-12), _POISSON_PRECAP_Z, upper_only=True
    )
    w_eff = w_fit * w_scale0 if w_scale0 is not None else w_fit

    if n_features == 0:
        rate = max(float(np.sum((c_prev / w_fit) * w_eff) / np.sum(w_eff)), 1e-12)
        for _ in range(_POISSON_WINSOR_PASSES):
            c_next, w_scale, changed = _winsorize_poisson_counts(
                c_fit, w_fit * rate, _POISSON_WINSOR_Z
            )
            w_step = w_fit * w_scale if w_scale is not None else w_fit
            rate = max(float(np.sum((c_next / w_fit) * w_step) / np.sum(w_step)), 1e-12)
            if not changed or np.allclose(c_next, c_prev, rtol=1e-4, atol=1e-4):
                break
            c_prev = c_next
        return (
            float(np.clip(math.log(rate), -_POISSON_EXP_CLIP, _POISSON_EXP_CLIP)),
            zero_coef,
        )

    warn_ctx = warnings.catch_warnings() if suppress_warnings else nullcontext()
    with warn_ctx:
        if suppress_warnings:
            warnings.simplefilter("ignore", ConvergenceWarning)
        reg = PoissonRegressor(
            alpha=_POISSON_ALPHA,
            max_iter=_POISSON_MAX_ITER,
            warm_start=True,
        )
        reg.fit(x_fit, c_prev / w_fit, sample_weight=w_eff)
        for _ in range(_POISSON_WINSOR_PASSES):
            lin = np.clip(
                float(reg.intercept_) + x_fit @ reg.coef_,
                -_POISSON_EXP_CLIP,
                _POISSON_EXP_CLIP,
            )
            mu_fit = w_fit * np.exp(lin)
            c_next, w_scale, changed = _winsorize_poisson_counts(
                c_fit, mu_fit, _POISSON_WINSOR_Z
            )
            if not changed or np.allclose(c_next, c_prev, rtol=1e-4, atol=1e-4):
                break
            c_prev = c_next
            w_refit = w_fit * w_scale if w_scale is not None else w_fit
            reg.fit(x_fit, c_next / w_fit, sample_weight=w_refit)

    coef = np.asarray(reg.coef_, dtype=np.float64)
    intercept = float(reg.intercept_)
    if not math.isfinite(intercept) or not np.all(np.isfinite(coef)):
        fb = math.log(max(c_total / w_sum, 1e-12))
        return float(np.clip(fb, -_POISSON_EXP_CLIP, _POISSON_EXP_CLIP)), zero_coef
    return float(np.clip(intercept, -_POISSON_EXP_CLIP, _POISSON_EXP_CLIP)), coef


def evaluate_poisson_covariate_trends(
    exposure: NDArray[np.floating],
    usable: NDArray[np.bool_],
    design_usable: NDArray[np.floating],
    intercept: float,
    coef: NDArray[np.floating],
) -> NDArray[np.float64]:
    """Evaluate a fitted single-sample log-link Poisson covariate trend on usable bins."""
    exp_arr = np.asarray(exposure, dtype=np.float64)
    mask = np.asarray(usable, dtype=np.bool_)
    if exp_arr.ndim != 1 or mask.ndim != 1 or exp_arr.shape != mask.shape:
        raise InvalidInputError(
            "exposure and usable must be 1D arrays of matching length"
        )
    u_idx = np.flatnonzero(mask)
    design = np.ascontiguousarray(design_usable, dtype=np.float64)
    coef_arr = np.asarray(coef, dtype=np.float64).ravel()
    if design.ndim != 2 or design.shape != (u_idx.size, coef_arr.size):
        raise InvalidInputError(
            f"design_usable shape {design.shape} must match ({u_idx.size}, {coef_arr.size})"
        )
    out = np.zeros(exp_arr.shape[0], dtype=np.float64)
    if u_idx.size == 0:
        return out
    exp_u = exp_arr[u_idx]
    if not np.all(np.isfinite(exp_u)) or np.any(exp_u <= 0.0):
        raise InvalidInputError("exposure must be finite and positive on usable bins")
    lin = (
        np.full(u_idx.size, float(intercept), dtype=np.float64)
        if coef_arr.size == 0
        else float(intercept) + design @ coef_arr
    )
    np.clip(lin, -_POISSON_EXP_CLIP, _POISSON_EXP_CLIP, out=lin)
    out[u_idx] = np.maximum(exp_u * np.exp(lin), 1e-30)
    return out


@overload
def fit_poisson_covariate_trends(
    counts: NDArray[np.floating] | NDArray[np.integer],
    size_factors: NDArray[np.floating],
    exposure: NDArray[np.floating],
    usable: NDArray[np.bool_],
    design_usable: NDArray[np.floating],
    *,
    fit_mask: NDArray[np.bool_] | None = None,
    max_fit_bins: int = 65_536,
    threads: int = 1,
    max_batch_memory_mb: int | None = None,
    scratch_dir: Path | None = None,
    return_coefs: Literal[False] = False,
) -> NDArray[np.float32]: ...


@overload
def fit_poisson_covariate_trends(
    counts: NDArray[np.floating] | NDArray[np.integer],
    size_factors: NDArray[np.floating],
    exposure: NDArray[np.floating],
    usable: NDArray[np.bool_],
    design_usable: NDArray[np.floating],
    *,
    fit_mask: NDArray[np.bool_] | None = None,
    max_fit_bins: int = 65_536,
    threads: int = 1,
    max_batch_memory_mb: int | None = None,
    scratch_dir: Path | None = None,
    return_coefs: Literal[True],
) -> tuple[NDArray[np.float32], NDArray[np.float64], NDArray[np.float64]]: ...


def fit_poisson_covariate_trends(
    counts: NDArray[np.floating] | NDArray[np.integer],
    size_factors: NDArray[np.floating],
    exposure: NDArray[np.floating],
    usable: NDArray[np.bool_],
    design_usable: NDArray[np.floating],
    *,
    fit_mask: NDArray[np.bool_] | None = None,
    max_fit_bins: int = 65_536,
    threads: int = 1,
    max_batch_memory_mb: int | None = None,
    scratch_dir: Path | None = None,
    return_coefs: bool = False,
) -> (
    NDArray[np.float32]
    | tuple[NDArray[np.float32], NDArray[np.float64], NDArray[np.float64]]
):
    """Fit strided zero-inclusive log-link Poisson trends and evaluate full genome via BLAS."""
    _require_pos_int(max_fit_bins, "max_fit_bins")
    _require_pos_int(threads, "threads")
    counts_arr = counts if isinstance(counts, np.ndarray) else np.asarray(counts)
    if counts_arr.ndim not in (1, 2):
        raise InvalidInputError("counts must be a 1D or 2D array")
    counts_2d = counts_arr[:, np.newaxis] if counts_arr.ndim == 1 else counts_arr
    n_bins, n_samples = counts_2d.shape
    mask = np.asarray(usable, dtype=np.bool_)
    if mask.ndim != 1 or mask.shape[0] != n_bins:
        raise InvalidInputError("usable must be a 1D boolean mask aligned with counts")
    n_usable = int(np.count_nonzero(mask))
    exp_arr = np.asarray(exposure, dtype=np.float64)
    if exp_arr.ndim != 1 or exp_arr.shape[0] != n_bins:
        raise InvalidInputError("exposure must be a 1D array aligned with counts")
    sf_arr = np.asarray(size_factors, dtype=np.float64).reshape(-1)
    if sf_arr.shape != (n_samples,):
        raise InvalidInputError("size_factors must be 1D aligned with sample count")
    if n_samples > 0 and (not np.all(np.isfinite(sf_arr)) or np.any(sf_arr <= 0.0)):
        raise InvalidInputError("size_factors must be finite and positive")
    design = np.ascontiguousarray(design_usable, dtype=np.float64)
    if design.ndim != 2 or design.shape[0] != n_usable:
        raise InvalidInputError(f"design_usable must have shape ({n_usable}, K)")
    if design.size > 0 and not np.all(np.isfinite(design)):
        raise InvalidInputError("design_usable must contain only finite values")

    trends = (
        np.zeros((n_bins, n_samples), dtype=np.float32)
        if max_batch_memory_mb is None
        else alloc_f32_matrix(
            n_bins,
            n_samples,
            max_batch_memory_mb,
            scratch_dir=scratch_dir,
            order="F",
            zero_init=True,
        )
    )
    if n_usable == 0 or n_samples == 0:
        if return_coefs:
            return (
                trends,
                np.zeros(n_samples, dtype=np.float64),
                np.zeros((design.shape[1], n_samples), dtype=np.float64),
            )
        return trends

    try:
        usable_idx = np.flatnonzero(mask)
        exp_usable = exp_arr[usable_idx]
        if not np.all(np.isfinite(exp_usable)) or np.any(exp_usable <= 0.0):
            raise InvalidInputError(
                "exposure must be finite and positive on usable bins"
            )
        if fit_mask is not None:
            fm = np.asarray(fit_mask, dtype=np.bool_)
            if fm.ndim != 1 or fm.shape[0] != n_bins:
                raise InvalidInputError(
                    "fit_mask must be a 1D boolean mask aligned with counts"
                )
            cand_rel = np.flatnonzero(fm[usable_idx])
            if cand_rel.size == 0:
                cand_rel = np.arange(n_usable, dtype=np.int64)
        else:
            cand_rel = np.arange(n_usable, dtype=np.int64)

        n_fit = min(int(cand_rel.size), max_fit_bins)
        fit_rel_idx = cand_rel[
            np.linspace(0, int(cand_rel.size) - 1, n_fit, dtype=np.int64)
        ]
        fit_abs_idx, exp_fit = usable_idx[fit_rel_idx], exp_usable[fit_rel_idx]
        x_fit = np.ascontiguousarray(design[fit_rel_idx], dtype=np.float64)
        n_features = x_fit.shape[1]
        workers = min(threads, n_samples)
        worker_suppress = workers > 1 and bool(
            getattr(sys.flags, "context_aware_warnings", 0)
        )

        def _fit_idx(s_idx: int) -> tuple[float, NDArray[np.float64]]:
            return _fit_single_sample_poisson(
                np.asarray(counts_2d[fit_abs_idx, s_idx], dtype=np.float64),
                float(sf_arr[s_idx]),
                exp_fit,
                x_fit,
                suppress_warnings=worker_suppress,
            )

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            if workers <= 1:
                fitted = [_fit_idx(s_idx) for s_idx in range(n_samples)]
            else:
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    fitted = list(pool.map(_fit_idx, range(n_samples)))

        intercepts = np.array([pair[0] for pair in fitted], dtype=np.float64)
        coefs = (
            np.zeros((0, n_samples), dtype=np.float64)
            if n_features == 0
            else np.column_stack([pair[1] for pair in fitted])
        )
        for r0 in range(0, n_usable, _GEMM_ROW_CHUNK):
            r1 = min(n_usable, r0 + _GEMM_ROW_CHUNK)
            exp_block, u_block = exp_usable[r0:r1, np.newaxis], usable_idx[r0:r1]
            if n_features == 0:
                block = exp_block * np.exp(intercepts)[np.newaxis, :]
                trends[u_block, :] = np.maximum(
                    block.astype(np.float32), np.float32(1e-30)
                )
                continue
            x_block = design[r0:r1]
            for s0 in range(0, n_samples, _GEMM_SAMPLE_BATCH):
                s1 = min(n_samples, s0 + _GEMM_SAMPLE_BATCH)
                lin = intercepts[np.newaxis, s0:s1] + x_block @ coefs[:, s0:s1]
                np.clip(lin, -_POISSON_EXP_CLIP, _POISSON_EXP_CLIP, out=lin)
                np.exp(lin, out=lin)
                lin *= exp_block
                trends[u_block, s0:s1] = np.maximum(
                    lin.astype(np.float32), np.float32(1e-30)
                )
        return (trends, intercepts, coefs) if return_coefs else trends
    except BaseException:
        close_memmap(trends)
        raise
