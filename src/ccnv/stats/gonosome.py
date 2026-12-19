"""External prototype assignment, repeat dispersion masking, and arm-level variance kernels."""

from __future__ import annotations

import functools
import math
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import Final, Literal, overload

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import KDTree
from scipy.stats import binom, norm

from ccnv.models.exceptions import InvalidInputError
from ccnv.stats.regression import _flag_excess_variance_outliers, mad_scale
from ccnv.stats.superblocks import partition_contiguous_superblocks

_TRIM_ROW_CHUNK_MAX: Final[int] = 32_768
_TRIM_CHUNK_BYTES: Final[int] = 32 * 1024 * 1024
_TRIM_Z_PTS, _TRIM_Z_W = np.polynomial.legendre.leggauss(128)
_TRIM_Z_PTS = 8.0 * _TRIM_Z_PTS
_TRIM_Z_W = 8.0 * _TRIM_Z_W
_TRIM_PHI_Z = norm.pdf(_TRIM_Z_PTS)
_TRIM_CDF_Z = norm.cdf(_TRIM_Z_PTS)


@functools.lru_cache(maxsize=512)
def _trimmed_normal_var_factor(m: int, k_trim: int) -> float:
    """Exact consistency factor E[Var_ddof1(X_(k+1:m-k))] for i.i.d. N(0, 1) order statistics."""
    if k_trim <= 0 or m < 5 or (m - 2 * k_trim) < 2:
        return 1.0
    mt = m - 2 * k_trim
    p_mid = binom.cdf(m - 1 - k_trim, m - 1, _TRIM_CDF_Z) - binom.cdf(
        k_trim - 1, m - 1, _TRIM_CDF_Z
    )
    e_x2_avg = (m / mt) * float(
        np.sum(_TRIM_Z_W * np.square(_TRIM_Z_PTS) * _TRIM_PHI_Z * p_mid)
    )
    alpha = k_trim / float(m)
    z_a = float(norm.ppf(1.0 - alpha))
    v_trunc = 1.0 - 2.0 * z_a * float(norm.pdf(z_a)) / (1.0 - 2.0 * alpha)
    v_wins = (1.0 - 2.0 * alpha) * v_trunc + 2.0 * alpha * (z_a * z_a)
    var_bar = v_wins / (m * (1.0 - 2.0 * alpha) ** 2)
    return max((mt / (mt - 1.0)) * (e_x2_avg - var_bar), 1e-6)


__all__ = [
    "assign_bins_to_prototypes",
    "compute_external_kish_loco_inflation",
    "compute_prototype_distance_variance_inflation",
    "detect_dispersion_outlier_bins",
    "estimate_branch_arm_sys_var",
    "evaluate_external_prototype_baseline",
    "summarize_prototype_donors",
    "trimmed_row_variances",
]


def trimmed_row_variances(
    r_chunk: NDArray[np.floating],
    fin_mask: NDArray[np.bool_],
    trim_frac: float = 0.01,
    *,
    active_mask: NDArray[np.bool_] | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Compute consistency-debiased symmetric trimmed variance per row."""
    n_rows, n_cols = r_chunk.shape
    out_var = np.zeros(n_rows, dtype=np.float64)
    has_var = np.zeros(n_rows, dtype=np.bool_)
    if n_rows == 0 or n_cols < 2:
        return out_var, has_var
    m_mask = np.ones(n_rows, dtype=np.bool_) if active_mask is None else active_mask
    if not bool(np.any(m_mask)):
        return out_var, has_var
    k_trim = (
        min(max(1, int(trim_frac * n_cols)), (n_cols - 3) // 2)
        if (n_cols >= 5 and trim_frac > 0.0)
        else 0
    )
    all_fin = np.all(fin_mask, axis=1) & m_mask
    if bool(np.any(all_fin)):
        s_full = np.sort(r_chunk[all_fin], axis=1)
        trimmed = s_full[:, k_trim : n_cols - k_trim] if k_trim > 0 else s_full
        out_var[all_fin] = np.var(trimmed, axis=1, ddof=1) / _trimmed_normal_var_factor(
            n_cols, k_trim
        )
        has_var[all_fin] = True
    for local_i in np.flatnonzero(m_mask & (~all_fin)):
        fin = r_chunk[local_i, fin_mask[local_i]]
        m_cnt = int(fin.size)
        if m_cnt < 2:
            continue
        kt = (
            min(max(1, int(trim_frac * m_cnt)), (m_cnt - 3) // 2)
            if (m_cnt >= 5 and trim_frac > 0.0)
            else 0
        )
        fin_s = np.sort(fin)
        seg = fin_s[kt : m_cnt - kt] if kt > 0 else fin_s
        out_var[local_i] = float(np.var(seg, ddof=1)) / _trimmed_normal_var_factor(
            m_cnt, kt
        )
        has_var[local_i] = True
    return out_var, has_var


def _resolve_prototype_weights(
    pids: NDArray[np.intp],
    pw: NDArray[np.float64],
    valid_proto: NDArray[np.bool_],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.bool_]]:
    """Resolve pooled prototype weights across unique prototype IDs and active support mask."""
    u_count, r_cols = pids.shape
    eff_w = np.where(valid_proto & (pw > 0.0), pw, 0.0)
    first_occ = np.ones((u_count, r_cols), dtype=np.bool_)
    for col_j in range(1, r_cols):
        for prev_j in range(col_j):
            same = pids[:, col_j] == pids[:, prev_j]
            first_occ[:, col_j] &= ~same
            active_dup = same & first_occ[:, prev_j]
            eff_w[:, prev_j] += np.where(active_dup, eff_w[:, col_j], 0.0)
        eff_w[:, col_j] = np.where(first_occ[:, col_j], eff_w[:, col_j], 0.0)
    w_sum = np.sum(eff_w, axis=1)
    fallback_proto = valid_proto & first_occ
    need_unif = (w_sum <= 0.0) & np.any(fallback_proto, axis=1)
    if np.any(need_unif):
        eff_w = np.where(
            need_unif[:, np.newaxis], np.where(fallback_proto, 1.0, 0.0), eff_w
        )
        w_sum = np.sum(eff_w, axis=1)
    return eff_w, w_sum, eff_w > 0.0


def assign_bins_to_prototypes(
    profiles: NDArray[np.floating],
    centroids: NDArray[np.floating],
    *,
    top_r: int = 4,
    valid_centroids: NDArray[np.bool_] | None = None,
    threads: int = 1,
) -> tuple[NDArray[np.uint16], NDArray[np.float16], NDArray[np.float32]]:
    """Assign bins to nearest eligible prototype centroids with inverse-distance weights."""
    if isinstance(top_r, bool) or not isinstance(top_r, int) or top_r < 1:
        raise InvalidInputError("top_r must be a positive integer")
    if isinstance(threads, bool) or not isinstance(threads, int) or threads < 1:
        raise InvalidInputError("threads must be a positive integer")

    feats = np.asarray(profiles, dtype=np.float32)
    if feats.ndim == 1:
        feats = feats[:, np.newaxis]
    if feats.ndim != 2:
        raise InvalidInputError("profiles must be a 1D or 2D array")

    centers = np.asarray(centroids, dtype=np.float32)
    if centers.ndim == 1:
        centers = centers[:, np.newaxis]
    if centers.ndim != 2:
        raise InvalidInputError("centroids must be a 1D or 2D array")

    u_count, n_dim = feats.shape
    m_total, c_dim = centers.shape
    if u_count == 0:
        return (
            np.zeros((0, top_r), dtype=np.uint16),
            np.zeros((0, top_r), dtype=np.float16),
            np.empty(0, dtype=np.float32),
        )

    if valid_centroids is not None:
        vc = np.asarray(valid_centroids, dtype=np.bool_)
        if vc.ndim != 1 or vc.shape[0] != m_total:
            raise InvalidInputError(
                f"valid_centroids must be a 1D boolean mask of length {m_total}"
            )
        valid_idx = np.flatnonzero(vc)
        if valid_idx.size == 0:
            raise InvalidInputError(
                "valid_centroids must contain at least one eligible centroid"
            )
    else:
        valid_idx = np.arange(m_total, dtype=np.int64)

    if n_dim == 0 or c_dim == 0 or m_total == 0:
        first_id = int(valid_idx[0]) if valid_idx.size > 0 else 0
        proto_ids = np.zeros((u_count, top_r), dtype=np.uint16)
        proto_ids[:, 0] = np.uint16(first_id)
        proto_weights = np.zeros((u_count, top_r), dtype=np.float16)
        proto_weights[:, 0] = np.float16(1.0)
        return proto_ids, proto_weights, np.zeros(u_count, dtype=np.float32)

    if n_dim != c_dim:
        raise InvalidInputError(
            f"profiles dimension {n_dim} does not match centroids dimension {c_dim}"
        )

    active_centers = centers[valid_idx] if valid_idx.size < m_total else centers
    k_query = min(top_r, int(active_centers.shape[0]))
    tree = KDTree(active_centers)
    raw_dists, raw_ids = tree.query(feats, k=k_query, p=2, workers=int(threads))
    dists = np.asarray(raw_dists, dtype=np.float64).reshape(u_count, k_query)
    local_ids = np.asarray(raw_ids, dtype=np.intp).reshape(u_count, k_query)
    ids = valid_idx[local_ids].astype(np.uint16)

    inv_d = 1.0 / (dists + 1e-6)
    norm_w = inv_d / np.sum(inv_d, axis=1, keepdims=True)
    w_f16 = norm_w.astype(np.float16)
    w_f32 = w_f16.astype(np.float32)
    w_sum = np.maximum(np.sum(w_f32, axis=1, keepdims=True), 1e-12)
    w_f16 = (w_f32 / w_sum).astype(np.float16)

    proto_ids = np.zeros((u_count, top_r), dtype=np.uint16)
    proto_ids[:, :k_query] = ids
    proto_weights = np.zeros((u_count, top_r), dtype=np.float16)
    proto_weights[:, :k_query] = w_f16
    mean_distance = np.mean(dists, axis=1).astype(np.float32)
    return proto_ids, proto_weights, mean_distance


def summarize_prototype_donors(
    values: NDArray[np.floating],
    proto_ids: NDArray[np.uint16],
    *,
    n_protos: int | None = None,
    eligible: NDArray[np.bool_] | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """Aggregate per-prototype donor medians and counts across 1D or 2D bin ratio values."""
    vals = np.asarray(values, dtype=np.float64)
    if vals.ndim not in (1, 2):
        raise InvalidInputError("values must be a 1D or 2D array")
    u_count = int(vals.shape[0])

    pids = np.asarray(proto_ids, dtype=np.intp)
    if pids.ndim == 2:
        if pids.shape[0] != u_count:
            raise InvalidInputError(
                f"proto_ids row count {pids.shape[0]} does not match values length {u_count}"
            )
        prim = pids[:, 0] if pids.shape[1] > 0 else np.zeros(u_count, dtype=np.intp)
    elif pids.ndim == 1:
        if pids.shape[0] != u_count:
            raise InvalidInputError(
                f"proto_ids length {pids.shape[0]} does not match values length {u_count}"
            )
        prim = pids
    else:
        raise InvalidInputError("proto_ids must be a 1D or 2D array")

    m_protos = (
        int(n_protos)
        if n_protos is not None
        else (int(np.max(pids)) + 1 if pids.size > 0 else 0)
    )
    if m_protos < 0:
        raise InvalidInputError("n_protos must be non-negative")

    if eligible is not None:
        elig_rows = np.asarray(eligible, dtype=np.bool_)
        if elig_rows.ndim != 1 or elig_rows.shape[0] != u_count:
            raise InvalidInputError(
                "eligible must be a 1D boolean mask matching values"
            )
    else:
        elig_rows = np.ones(u_count, dtype=np.bool_)

    if vals.ndim == 1:
        med_1d = np.full(m_protos, np.nan, dtype=np.float64)
        cnt_1d = np.zeros(m_protos, dtype=np.int64)
        if u_count == 0 or m_protos == 0:
            return med_1d, cnt_1d
        keep = (
            elig_rows
            & np.isfinite(vals)
            & (vals > 0.0)
            & (prim >= 0)
            & (prim < m_protos)
        )
        if not np.any(keep):
            return med_1d, cnt_1d
        p_k = prim[keep]
        v_k = vals[keep]
        order = np.argsort(p_k, kind="mergesort")
        s_p = p_k[order]
        s_v = v_k[order]
        p_range = np.arange(m_protos, dtype=np.intp)
        starts = np.searchsorted(s_p, p_range, side="left")
        ends = np.searchsorted(s_p, p_range, side="right")
        cnt_1d = (ends - starts).astype(np.int64)
        for m in range(m_protos):
            lo, hi = int(starts[m]), int(ends[m])
            if hi > lo:
                med_1d[m] = float(np.median(s_v[lo:hi]))
        return med_1d, cnt_1d

    n_samples = int(vals.shape[1])
    med_2d = np.full((m_protos, n_samples), np.nan, dtype=np.float64)
    cnt_2d = np.zeros((m_protos, n_samples), dtype=np.int64)
    if u_count == 0 or m_protos == 0 or n_samples == 0:
        return med_2d, cnt_2d
    keep_rows = elig_rows & (prim >= 0) & (prim < m_protos)
    if not np.any(keep_rows):
        return med_2d, cnt_2d
    k_idx = np.flatnonzero(keep_rows)
    p_k = prim[k_idx]
    order = np.argsort(p_k, kind="mergesort")
    s_p = p_k[order]
    s_rows = k_idx[order]
    p_range = np.arange(m_protos, dtype=np.intp)
    starts = np.searchsorted(s_p, p_range, side="left")
    ends = np.searchsorted(s_p, p_range, side="right")
    for m in range(m_protos):
        lo, hi = int(starts[m]), int(ends[m])
        if hi <= lo:
            continue
        sub = vals[s_rows[lo:hi]]
        valid_sub = np.isfinite(sub) & (sub > 0.0)
        if bool(np.all(valid_sub)):
            med_2d[m] = np.median(sub, axis=0)
            cnt_2d[m] = hi - lo
        else:
            cnt_2d[m] = np.sum(valid_sub, axis=0, dtype=np.int64)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                med_2d[m] = np.nanmedian(np.where(valid_sub, sub, np.nan), axis=0)
    return med_2d, cnt_2d


def _validate_external_proto_ids(
    pids: NDArray[np.intp],
    pw: NDArray[np.float64],
    n_protos: int,
) -> tuple[NDArray[np.bool_], NDArray[np.intp]]:
    active = np.isfinite(pw) & (pw > 0.0)
    in_domain = (pids >= 0) & (pids < n_protos)
    if bool(np.any(active & (~in_domain))):
        raise InvalidInputError(
            f"target_proto_ids out of range for {n_protos} external prototypes"
        )
    return in_domain, np.where(in_domain, pids, 0)


def evaluate_external_prototype_baseline(
    proto_med_auto: NDArray[np.floating],
    target_proto_ids: NDArray[np.uint16],
    target_proto_weights: NDArray[np.floating],
    *,
    proto_cnt_auto: NDArray[np.integer] | None = None,
    fallback_median: float | None = None,
) -> NDArray[np.float64]:
    """Evaluate weighted target-bin baselines from external autosomal prototype medians."""
    p_med = np.asarray(proto_med_auto, dtype=np.float64).ravel()
    pids = np.asarray(target_proto_ids, dtype=np.intp)
    pw = np.asarray(target_proto_weights, dtype=np.float64)
    if pids.ndim != 2 or pw.ndim != 2 or pids.shape != pw.shape:
        raise InvalidInputError(
            "target_proto_ids and target_proto_weights must be 2D arrays of matching shape"
        )
    u_count = int(pids.shape[0])
    if u_count == 0:
        return np.empty(0, dtype=np.float64)
    if pids.size == 0 or p_med.size == 0:
        fill = (
            float(fallback_median)
            if fallback_median is not None
            and math.isfinite(fallback_median)
            and fallback_median > 0.0
            else np.nan
        )
        return np.full(u_count, fill, dtype=np.float64)
    in_domain, safe_pids = _validate_external_proto_ids(pids, pw, p_med.size)
    p_est = np.where(in_domain, p_med[safe_pids], np.nan)
    valid_proto = in_domain & np.isfinite(p_est) & (p_est > 0.0)
    if proto_cnt_auto is not None:
        p_cnt = np.asarray(proto_cnt_auto, dtype=np.int64).ravel()
        if p_cnt.size != p_med.size:
            raise InvalidInputError(
                f"proto_cnt_auto length {p_cnt.size} must match proto_med_auto length {p_med.size}"
            )
        valid_proto &= p_cnt[safe_pids] > 0

    eff_w, w_sum, _ = _resolve_prototype_weights(pids, pw, valid_proto)
    has_est = w_sum > 0.0
    fallback = (
        float(fallback_median)
        if fallback_median is not None
        and math.isfinite(fallback_median)
        and fallback_median > 0.0
        else np.nan
    )
    return np.where(
        has_est,
        np.sum(eff_w * np.where(valid_proto, p_est, 0.0), axis=1)
        / np.where(has_est, w_sum, 1.0),
        fallback,
    )


@overload
def compute_external_kish_loco_inflation(
    proto_cnt_auto: NDArray[np.integer],
    target_proto_ids: NDArray[np.uint16],
    target_proto_weights: NDArray[np.floating],
    *,
    return_support: Literal[False] = False,
) -> NDArray[np.float64]: ...


@overload
def compute_external_kish_loco_inflation(
    proto_cnt_auto: NDArray[np.integer],
    target_proto_ids: NDArray[np.uint16],
    target_proto_weights: NDArray[np.floating],
    *,
    return_support: Literal[True],
) -> tuple[NDArray[np.float64], NDArray[np.int64]]: ...


def compute_external_kish_loco_inflation(
    proto_cnt_auto: NDArray[np.integer],
    target_proto_ids: NDArray[np.uint16],
    target_proto_weights: NDArray[np.floating],
    *,
    return_support: bool = False,
) -> NDArray[np.float64] | tuple[NDArray[np.float64], NDArray[np.int64]]:
    """Compute Kish finite-donor variance inflation 1 + pi / (2 * K_eff) from external prototype counts."""
    p_cnt_arr = np.asarray(proto_cnt_auto, dtype=np.int64).ravel()
    pids = np.asarray(target_proto_ids, dtype=np.intp)
    pw = np.asarray(target_proto_weights, dtype=np.float64)
    if pids.ndim != 2 or pw.ndim != 2 or pids.shape != pw.shape:
        raise InvalidInputError(
            "target_proto_ids and target_proto_weights must be 2D arrays of matching shape"
        )
    u_count = int(pids.shape[0])
    if u_count == 0:
        empty_f = np.empty(0, dtype=np.float64)
        return (empty_f, np.empty(0, dtype=np.int64)) if return_support else empty_f
    if pids.size == 0 or p_cnt_arr.size == 0:
        f_def = np.full(u_count, 1.0 + 0.5 * np.pi, dtype=np.float64)
        return (f_def, np.zeros(u_count, dtype=np.int64)) if return_support else f_def
    in_domain, safe_pids = _validate_external_proto_ids(pids, pw, p_cnt_arr.size)
    p_cnt = np.where(in_domain, np.maximum(p_cnt_arr[safe_pids], 0), 0)
    eff_w, w_sum, used_mask = _resolve_prototype_weights(pids, pw, p_cnt > 0)
    has_est = w_sum > 0.0
    support = np.sum(np.where(used_mask, p_cnt, 0), axis=1, dtype=np.int64)
    total_donors = int(np.sum(np.maximum(p_cnt_arr, 0)))
    if np.any(~has_est) and total_donors > 0:
        support = np.where(has_est, support, total_donors)

    w_norm = eff_w / np.where(has_est, w_sum, 1.0)[:, np.newaxis]
    inv_keff = np.where(
        has_est,
        np.sum(
            np.where(used_mask, np.square(w_norm) / np.maximum(p_cnt, 1), 0.0), axis=1
        ),
        1.0 / np.maximum(support.astype(np.float64), 1.0),
    )
    f_loco = 1.0 + 0.5 * np.pi * inv_keff
    return (f_loco, support) if return_support else f_loco


def compute_prototype_distance_variance_inflation(
    mean_distance: NDArray[np.floating],
    unmasked: NDArray[np.bool_],
    *,
    is_flat: bool = False,
) -> NDArray[np.float64]:
    """Compute per-bin prototype-distance variance inflation factor ``g_d >= 1.0``.

    On flat FASTA references (``is_flat=True``), scales unmasked bins above the
    positive median distance ``d_med`` by ``clip(d / d_med, 1.0, 20.0)``.
    On empirical cohort references (``is_flat=False``), leaves typical bins at ``1.0``
    and inflates upper-tail outliers beyond ``d_cut = d_med + 3 * mad_scale`` by
    ``min((d / d_cut)^2, 25.0)``. Returns all ones when no finite positive unmasked
    distance exists or when cohort MAD scale collapses.
    """
    d = np.asarray(mean_distance, dtype=np.float64)
    u = np.asarray(unmasked, dtype=np.bool_)
    if d.ndim != 1 or u.ndim != 1 or d.shape != u.shape:
        raise InvalidInputError(
            "mean_distance and unmasked must be 1D arrays of matching length"
        )
    pos_d = d[u & np.isfinite(d) & (d > 0.0)]
    if pos_d.size == 0:
        return np.ones(d.shape[0], dtype=np.float64)
    d_med = float(np.median(pos_d))
    if is_flat:
        d_safe = np.where(np.isfinite(d) & (d > 0.0), d, d_med)
        return np.where(u, np.clip(d_safe / d_med, 1.0, 20.0), 1.0)
    s_d = mad_scale(pos_d)
    if s_d <= 1e-9:
        return np.ones(d.shape[0], dtype=np.float64)
    d_cut = d_med + 3.0 * s_d
    tail = u & np.isfinite(d) & (d > d_cut)
    scaled = np.minimum(np.where(tail, d, d_cut) / d_cut, 5.0)
    return np.where(tail, np.square(scaled), 1.0)


def detect_dispersion_outlier_bins(
    r_store: NDArray[np.floating],
    f_loco: NDArray[np.floating],
    v_shot: NDArray[np.floating],
    usable: NDArray[np.bool_],
    *,
    trim_frac: float = 0.01,
    phi_floor: float = 0.01,
    mad_mult: float = 6.0,
) -> NDArray[np.bool_]:
    """Flag repeat/polymorphic extreme-dispersion bins via 1%-trimmed LOCO excess variance.

    Excess variance ``v_ex`` and ``phi_floor`` are in ``log2^2`` variance units
    (default ``phi_floor = 0.01``, corresponding to ``0.10 log2`` SD or ~6.9%
    natural-log depth CV), converting to natural-log ``bio_dispersion`` via
    ``phi_nat = phi_log2 * LN2_SQ`` where ``LN2_SQ = (ln 2)^2``.
    """
    if r_store.ndim != 2:
        raise InvalidInputError("r_store must be a 2D array of shape (U, N)")
    u_count, n_samples = r_store.shape
    f_arr = np.asarray(f_loco, dtype=np.float64)
    v_shot_arr = np.asarray(v_shot, dtype=np.float64)
    u_mask = np.asarray(usable, dtype=np.bool_)
    if (
        f_arr.shape != (u_count,)
        or v_shot_arr.shape != (u_count,)
        or u_mask.shape != (u_count,)
    ):
        raise InvalidInputError(
            f"f_loco, v_shot, and usable must have shape ({u_count},)"
        )
    if not (0.0 <= trim_frac < 0.5) or not math.isfinite(trim_frac):
        raise InvalidInputError("trim_frac must be finite in [0.0, 0.5)")
    if not math.isfinite(phi_floor) or phi_floor < 0.0:
        raise InvalidInputError("phi_floor must be finite and non-negative")
    if not math.isfinite(mad_mult) or mad_mult < 0.0:
        raise InvalidInputError("mad_mult must be finite and non-negative")

    if u_count == 0 or n_samples < 3 or not bool(np.any(u_mask)):
        return np.zeros(u_count, dtype=np.bool_)

    row_chunk = max(
        256, min(_TRIM_ROW_CHUNK_MAX, _TRIM_CHUNK_BYTES // max(n_samples * 8, 1))
    )
    var_trim = np.zeros(u_count, dtype=np.float64)
    has_var = np.zeros(u_count, dtype=np.bool_)

    for c0 in range(0, u_count, row_chunk):
        c1 = min(u_count, c0 + row_chunk)
        m_chunk = u_mask[c0:c1]
        if not bool(np.any(m_chunk)):
            continue
        r_chunk = np.asarray(r_store[c0:c1], dtype=np.float64)
        var_trim[c0:c1], has_var[c0:c1] = trimmed_row_variances(
            r_chunk, np.isfinite(r_chunk), trim_frac, active_mask=m_chunk
        )

    eval_mask = u_mask & has_var
    return _flag_excess_variance_outliers(
        var_trim,
        v_shot_arr,
        eval_mask,
        f_loco=f_arr,
        mad_mult=mad_mult,
        phi_floor=phi_floor,
    )


def estimate_branch_arm_sys_var(
    r_store: NDArray[np.floating],
    null_mean: NDArray[np.floating],
    inv_var_weights: NDArray[np.floating],
    contigs: NDArray[np.integer],
    starts: NDArray[np.integer],
    ends: NDArray[np.integer],
    usable: NDArray[np.bool_],
    pca_rank: int,
    *,
    block_bp: int = 16_000_000,
    max_gap_bp: int = 2_000_000,
    min_block_bins: int = 20,
) -> float:
    """Estimate scalar per-branch arm-scale systematic log2 variance across 16 Mb blocks."""
    if r_store.ndim != 2:
        raise InvalidInputError("r_store must be a 2D array of shape (U, N)")
    u_count, n_samples = r_store.shape
    if isinstance(pca_rank, bool) or not isinstance(pca_rank, int) or pca_rank < 0:
        raise InvalidInputError("pca_rank must be a non-negative integer")
    if (
        isinstance(min_block_bins, bool)
        or not isinstance(min_block_bins, int)
        or min_block_bins < 1
    ):
        raise InvalidInputError("min_block_bins must be a positive integer")

    nm_arr = np.asarray(null_mean, dtype=np.float64)
    c_arr = np.asarray(contigs, dtype=np.int64)
    s_arr = np.asarray(starts, dtype=np.int64)
    e_arr = np.asarray(ends, dtype=np.int64)
    u_mask = np.asarray(usable, dtype=np.bool_)
    if (
        nm_arr.shape != (u_count,)
        or c_arr.shape != (u_count,)
        or s_arr.shape != (u_count,)
        or e_arr.shape != (u_count,)
        or u_mask.shape != (u_count,)
    ):
        raise InvalidInputError(
            f"null_mean, contigs, starts, ends, and usable must have shape ({u_count},)"
        )
    if inv_var_weights.ndim == 2:
        if inv_var_weights.shape != (u_count, n_samples):
            raise InvalidInputError(
                f"2D inv_var_weights shape {inv_var_weights.shape} must match ({u_count}, {n_samples})"
            )
    elif inv_var_weights.ndim == 1:
        if inv_var_weights.shape != (u_count,):
            raise InvalidInputError(
                f"1D inv_var_weights shape {inv_var_weights.shape} must match ({u_count},)"
            )
    else:
        raise InvalidInputError("inv_var_weights must be a 1D or 2D array")

    if n_samples < 3 or u_count == 0:
        return 0.0
    keep_idx = np.flatnonzero(u_mask)
    if int(keep_idx.size) < min_block_bins:
        return 0.0

    c_keep = c_arr[keep_idx]
    s_keep = s_arr[keep_idx]
    e_keep = e_arr[keep_idx]
    widths = e_keep - s_keep
    pos_w = widths[widths > 0]
    bin_size = max(1, int(np.median(pos_w))) if pos_w.size > 0 else 5_000

    b_starts, b_ends = partition_contiguous_superblocks(
        c_keep,
        bin_size=bin_size,
        block_bp=block_bp,
        starts=s_keep,
        ends=e_keep,
        max_gap_bp=max_gap_bp,
    )
    block_excess: list[float] = []
    w_is_2d = inv_var_weights.ndim == 2

    for b0_raw, b1_raw in zip(b_starts, b_ends, strict=True):
        b0, b1 = int(b0_raw), int(b1_raw)
        if (b1 - b0) < min_block_bins:
            continue
        rows = keep_idx[b0:b1]
        r_blk = np.asarray(r_store[rows], dtype=np.float64) - nm_arr[rows, np.newaxis]
        w_blk = (
            np.asarray(inv_var_weights[rows], dtype=np.float64)
            if w_is_2d
            else np.asarray(inv_var_weights[rows], dtype=np.float64)[:, np.newaxis]
        )
        valid = np.isfinite(r_blk) & np.isfinite(w_blk) & (w_blk > 0.0)
        w_clean = np.where(valid, w_blk, 0.0)
        omega_s = np.sum(w_clean, axis=0)
        s_ok = omega_s > 0.0
        n_ok = int(np.count_nonzero(s_ok))
        if n_ok < 3:
            continue
        num_s = np.sum(w_clean * np.where(valid, r_blk, 0.0), axis=0)
        block_means = num_s[s_ok] / omega_s[s_ok]
        df_factor = min(float(n_ok) / float(max(1, n_ok - 1 - pca_rank)), 2.0)
        obs_var = (mad_scale(block_means) ** 2) * df_factor
        mean_inv_omega = float(np.mean(1.0 / omega_s[s_ok]))
        block_excess.append(max(0.0, obs_var - mean_inv_omega))

    if not block_excess:
        return 0.0
    val = float(np.median(np.asarray(block_excess, dtype=np.float64)))
    return val if math.isfinite(val) and val > 0.0 else 0.0


@dataclass(frozen=True, slots=True)
class _LocoGroupLayout:
    """Precomputed sample-invariant prototype/contig sort layout for O(U) LOCO evaluation."""

    u_count: int
    n_contigs: int
    n_protos: int
    c_compact: NDArray[np.intp]
    pids: NDArray[np.intp]
    pw: NDArray[np.float64]
    global_order: NDArray[np.intp]
    sorted_prim: NDArray[np.intp]
    sorted_c: NDArray[np.intp]
    p_starts: NDArray[np.intp]
    p_ends: NDArray[np.intp]
    proto_runs: tuple[tuple[tuple[int, int, int], ...], ...]


def _build_loco_group_layout(
    contig_ids: NDArray[np.integer],
    proto_ids: NDArray[np.uint16],
    proto_weights: NDArray[np.floating],
) -> _LocoGroupLayout:
    cids = np.asarray(contig_ids, dtype=np.int64)
    pids = np.asarray(proto_ids, dtype=np.intp)
    pw = np.asarray(proto_weights, dtype=np.float64)
    u_count = int(cids.size)
    if u_count == 0 or pids.size == 0:
        empty_i = np.empty(0, dtype=np.intp)
        return _LocoGroupLayout(
            u_count=u_count,
            n_contigs=0,
            n_protos=0,
            c_compact=empty_i,
            pids=pids,
            pw=pw,
            global_order=empty_i,
            sorted_prim=empty_i,
            sorted_c=empty_i,
            p_starts=empty_i,
            p_ends=empty_i,
            proto_runs=(),
        )
    _, c_compact_raw = np.unique(cids, return_inverse=True)
    c_compact = np.asarray(c_compact_raw, dtype=np.intp)
    n_contigs = int(np.max(c_compact)) + 1
    n_protos = int(np.max(pids)) + 1
    prim = pids[:, 0]
    global_order = np.asarray(np.lexsort((c_compact, prim)), dtype=np.intp)
    sorted_prim = prim[global_order]
    sorted_c = c_compact[global_order]
    proto_range = np.arange(n_protos, dtype=np.intp)
    p_starts = np.searchsorted(sorted_prim, proto_range, side="left")
    p_ends = np.searchsorted(sorted_prim, proto_range, side="right")

    runs_all: list[tuple[tuple[int, int, int], ...]] = []
    for m in range(n_protos):
        lo, hi = int(p_starts[m]), int(p_ends[m])
        if hi <= lo:
            runs_all.append(())
            continue
        c_m = sorted_c[lo:hi]
        if n_contigs == 1 or c_m[0] == c_m[-1]:
            runs_all.append(((0, hi - lo, int(c_m[0])),))
            continue
        cuts = (np.flatnonzero(c_m[1:] != c_m[:-1]) + 1).tolist()
        runs_all.append(
            tuple(
                (r_lo, r_hi, int(c_m[r_lo]))
                for r_lo, r_hi in zip([0, *cuts], [*cuts, hi - lo], strict=True)
            )
        )
    return _LocoGroupLayout(
        u_count=u_count,
        n_contigs=n_contigs,
        n_protos=n_protos,
        c_compact=c_compact,
        pids=pids,
        pw=pw,
        global_order=global_order,
        sorted_prim=sorted_prim,
        sorted_c=sorted_c,
        p_starts=p_starts,
        p_ends=p_ends,
        proto_runs=tuple(runs_all),
    )


def _evaluate_loco_with_layout(
    vals: NDArray[np.float64],
    layout: _LocoGroupLayout,
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    u_count = layout.u_count
    if u_count == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.int64)
    elig = np.isfinite(vals) & (vals > 0.0)
    if not np.any(elig) or layout.pids.size == 0:
        return np.full(u_count, np.nan, dtype=np.float64), np.zeros(
            u_count, dtype=np.int64
        )

    n_contigs, n_protos = layout.n_contigs, layout.n_protos
    c_compact, pids, pw = layout.c_compact, layout.pids, layout.pw
    all_elig = bool(np.all(elig))
    if all_elig:
        s_c = layout.sorted_c
        s_v = vals[layout.global_order]
        p_starts, p_ends = layout.p_starts, layout.p_ends
        e_c, e_v = c_compact, vals
    else:
        keep_ord = elig[layout.global_order]
        s_prim = layout.sorted_prim[keep_ord]
        s_c = layout.sorted_c[keep_ord]
        s_v = vals[layout.global_order[keep_ord]]
        proto_range = np.arange(n_protos, dtype=np.intp)
        p_starts = np.searchsorted(s_prim, proto_range, side="left")
        p_ends = np.searchsorted(s_prim, proto_range, side="right")
        e_c, e_v = c_compact[elig], vals[elig]

    full_med = np.full(n_protos, np.nan, dtype=np.float64)
    full_cnt = (p_ends - p_starts).astype(np.int64)
    for m in range(n_protos):
        lo, hi = int(p_starts[m]), int(p_ends[m])
        if hi > lo:
            full_med[m] = float(np.median(s_v[lo:hi]))

    loco_med = np.broadcast_to(full_med[:, np.newaxis], (n_protos, n_contigs)).copy()
    loco_cnt = np.broadcast_to(full_cnt[:, np.newaxis], (n_protos, n_contigs)).copy()

    for m in range(n_protos):
        lo, hi = int(p_starts[m]), int(p_ends[m])
        if hi <= lo:
            continue
        if n_contigs == 1:
            if hi - lo == 1:
                loco_med[m, 0] = np.nan
                loco_cnt[m, 0] = 0
            continue
        v_m = s_v[lo:hi]
        if all_elig:
            runs_m = layout.proto_runs[m]
            if len(runs_m) == 1:
                ck_only = runs_m[0][2]
                loco_med[m, ck_only] = np.nan
                loco_cnt[m, ck_only] = 0
                continue
            for r_lo, r_hi, ck in runs_m:
                off_v = np.concatenate((v_m[:r_lo], v_m[r_hi:]))
                loco_med[m, ck] = float(np.median(off_v))
                loco_cnt[m, ck] = int(off_v.size)
        else:
            c_m = s_c[lo:hi]
            if c_m[0] == c_m[-1]:
                ck_only = int(c_m[0])
                loco_med[m, ck_only] = np.nan
                loco_cnt[m, ck_only] = 0
                continue
            cuts = (np.flatnonzero(c_m[1:] != c_m[:-1]) + 1).tolist()
            for r_lo, r_hi in zip([0, *cuts], [*cuts, int(v_m.size)], strict=True):
                ck = int(c_m[r_lo])
                off_v = np.concatenate((v_m[:r_lo], v_m[r_hi:]))
                loco_med[m, ck] = float(np.median(off_v))
                loco_cnt[m, ck] = int(off_v.size)

    p_est = loco_med[pids, c_compact[:, np.newaxis]]
    p_cnt = loco_cnt[pids, c_compact[:, np.newaxis]]
    valid_proto = np.isfinite(p_est) & (p_est > 0.0) & (p_cnt > 0)
    eff_w, w_sum, used_mask = _resolve_prototype_weights(pids, pw, valid_proto)
    has_est = w_sum > 0.0
    baselines = np.where(
        has_est,
        np.sum(eff_w * np.where(valid_proto, p_est, 0.0), axis=1)
        / np.where(has_est, w_sum, 1.0),
        np.nan,
    )
    support = np.sum(np.where(used_mask, p_cnt, 0), axis=1, dtype=np.int64)

    missing_rows = np.flatnonzero(~has_est)
    if missing_rows.size > 0:
        lso_rows: list[int] = []
        if n_contigs > 1:
            for ck in np.unique(c_compact[missing_rows]):
                ck_int = int(ck)
                ck_rows = missing_rows[c_compact[missing_rows] == ck_int]
                off_elig = e_v[e_c != ck_int]
                if off_elig.size > 0:
                    baselines[ck_rows] = float(np.median(off_elig))
                    support[ck_rows] = int(off_elig.size)
                else:
                    lso_rows.extend(int(r) for r in ck_rows)
        else:
            lso_rows = [int(r) for r in missing_rows]

        if lso_rows and e_v.size >= 2:
            sv = np.sort(e_v)
            e_len = int(sv.size)
            full_e_med = float(np.median(sv))
            m_len = e_len - 1
            for r_i in lso_rows:
                if not elig[r_i]:
                    baselines[r_i] = full_e_med
                    support[r_i] = e_len
                else:
                    pos = int(np.searchsorted(sv, vals[r_i], side="left"))
                    if m_len % 2 == 1:
                        q = m_len // 2
                        baselines[r_i] = float(sv[q if q < pos else q + 1])
                    else:
                        q0, q1 = m_len // 2 - 1, m_len // 2
                        i0 = q0 if q0 < pos else q0 + 1
                        i1 = q1 if q1 < pos else q1 + 1
                        baselines[r_i] = 0.5 * float(sv[i0] + sv[i1])
                    support[r_i] = m_len
        elif lso_rows and e_v.size == 1:
            baselines[lso_rows] = float(e_v[0])
            support[lso_rows] = 1

    return baselines, support


def _validate_external_proto_inputs(
    external_proto_med: NDArray[np.floating] | None,
    external_proto_cnt: NDArray[np.integer] | None,
    n_samples: int,
) -> tuple[NDArray[np.float64] | None, NDArray[np.int64] | None]:
    if (external_proto_med is None) != (external_proto_cnt is None):
        raise InvalidInputError(
            "external_proto_med and external_proto_cnt must both be provided or omitted"
        )
    if external_proto_med is None or external_proto_cnt is None:
        return None, None
    ext_med = np.asarray(external_proto_med, dtype=np.float64)
    ext_cnt = np.asarray(external_proto_cnt, dtype=np.int64)
    if ext_med.ndim != 2 or ext_med.shape[1] != n_samples:
        raise InvalidInputError(
            f"external_proto_med must have shape (M, {n_samples}), got {ext_med.shape}"
        )
    if ext_cnt.shape not in ((ext_med.shape[0],), (ext_med.shape[0], n_samples)):
        raise InvalidInputError(
            f"external_proto_cnt shape {ext_cnt.shape} incompatible with {ext_med.shape}"
        )
    return ext_med, ext_cnt


def _eval_external_sample_baseline(
    ext_med: NDArray[np.float64],
    ext_cnt: NDArray[np.int64],
    s_idx: int,
    pids_u: NDArray[np.uint16],
    pw_u: NDArray[np.floating],
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    cnt_s = ext_cnt[:, s_idx] if ext_cnt.ndim == 2 else ext_cnt
    med_s = ext_med[:, s_idx]
    fin_m = med_s[np.isfinite(med_s) & (med_s > 0.0)]
    fb_m = float(np.median(fin_m)) if fin_m.size > 0 else None
    base_s = evaluate_external_prototype_baseline(
        med_s, pids_u, pw_u, proto_cnt_auto=cnt_s, fallback_median=fb_m
    )
    _, sup_s = compute_external_kish_loco_inflation(
        cnt_s, pids_u, pw_u, return_support=True
    )
    return base_s, sup_s


def _compute_moderated_arm_sys_var(
    r_store: NDArray[np.float32],
    lam_store: NDArray[np.float32],
    mean_u: NDArray[np.float64],
    disp_u: NDArray[np.float64],
    kap_u: NDArray[np.float64],
    f_loco: NDArray[np.float64],
    c_ids_u: NDArray[np.int64],
    starts_u: NDArray[np.int64],
    ends_u: NDArray[np.int64],
    surviving: NDArray[np.bool_],
    *,
    pca_rank: int,
    max_blacklist_gap: int,
    row_chunk: int,
    ln2_sq: float,
    shot_var_fn: Callable[[NDArray[np.float64]], NDArray[np.float64]],
) -> float:
    u_count = int(r_store.shape[0])
    for c0 in range(0, u_count, row_chunk):
        c1 = min(u_count, c0 + row_chunk)
        lam_c = np.asarray(lam_store[c0:c1], dtype=np.float64)
        fin_l = np.isfinite(lam_c) & (lam_c > 0.0)
        shot_c = np.zeros_like(lam_c)
        if bool(np.any(fin_l)):
            raw_v = shot_var_fn(lam_c[fin_l])
            shot_c[fin_l] = np.asarray(raw_v, dtype=np.float64) / ln2_sq
        tot_var_c = (
            kap_u[c0:c1, np.newaxis] * shot_c + (disp_u[c0:c1, np.newaxis] / ln2_sq)
        ) * f_loco[c0:c1, np.newaxis]
        lam_store[c0:c1] = np.where(
            fin_l, 1.0 / np.maximum(tot_var_c, 1e-12), 0.0
        ).astype(np.float32)
    return estimate_branch_arm_sys_var(
        r_store,
        np.where(surviving, mean_u, 0.0),
        lam_store,
        c_ids_u,
        starts_u,
        ends_u,
        surviving,
        pca_rank=max(0, int(pca_rank)),
        max_gap_bp=max_blacklist_gap,
    )
