"""Prototype Graph fitting, LOCO evaluation, and Empirical Bayes dispersion moderation."""

from __future__ import annotations

import logging
import math
import tempfile
import warnings
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from typing import Final, Literal, overload

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import brentq
from scipy.special import digamma, polygamma
from scipy.stats import poisson
from sklearn.cluster import MiniBatchKMeans
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

from ccnv.models.buffers import close_memmap
from ccnv.models.exceptions import InvalidInputError
from ccnv.stats.gonosome import (
    _build_loco_group_layout,
    _compute_moderated_arm_sys_var,
    _eval_external_sample_baseline,
    _evaluate_loco_with_layout,
    _resolve_prototype_weights,
    _validate_external_proto_inputs,
    assign_bins_to_prototypes,
    compute_external_kish_loco_inflation,
    detect_dispersion_outlier_bins,
)

logger = logging.getLogger(__name__)

LN2_SQ: Final[float] = float(np.log(2.0) ** 2)
_DISPERSION_ROW_CHUNK: Final[int] = 32_768
_WINSOR_DISPERSION_SIGMA: Final[float] = 3.5

__all__ = [
    "LN2_SQ",
    "build_whitened_subspace_features",
    "calibrate_prototype_dispersion",
    "compute_kish_loco_inflation",
    "compute_loco_prototype_support",
    "evaluate_loco_prototype_baseline",
    "exact_compound_poisson_log2_jensen_bias",
    "exact_poisson_log2_jensen_bias",
    "exact_poisson_log_variance",
    "fit_prototype_graph",
    "squeeze_var",
]


def _build_poisson_log_table() -> tuple[
    NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]
]:
    """Precompute exact mean bias and variance of ln(Poisson(lambda) + 0.5)."""
    knots = np.geomspace(1e-3, 250.0, 160)
    log_knots = np.log(knots)
    jensen_log2 = np.empty_like(knots)
    variances = np.empty_like(knots)
    inv_ln2 = 1.0 / float(np.log(2.0))
    for idx, lam in enumerate(knots):
        k_max = max(32, int(lam + 10.0 * np.sqrt(lam) + 20.0))
        k = np.arange(k_max + 1, dtype=np.float64)
        pmf = poisson.pmf(k, lam)
        vals = np.log(k + 0.5)
        mu = float(np.sum(pmf * vals))
        jensen_log2[idx] = (mu - float(np.log(lam + 0.5))) * inv_ln2
        variances[idx] = float(np.sum(pmf * np.square(vals - mu)))
    return log_knots, jensen_log2, variances


_POISSON_LOG_KNOTS, _POISSON_JENSEN_LOG2, _POISSON_LOG_VARS = _build_poisson_log_table()


def exact_poisson_log2_jensen_bias(lam: NDArray[np.floating]) -> NDArray[np.float64]:
    """Evaluate E_{C~Pois(lam)}[log2((C + 0.5) / (lam + 0.5))] in log2 units."""
    l_clamped = np.maximum(np.asarray(lam, dtype=np.float64), 1e-3)
    out = np.interp(np.log(l_clamped), _POISSON_LOG_KNOTS, _POISSON_JENSEN_LOG2)
    hi = l_clamped > 250.0
    if np.any(hi):
        lh = l_clamped[hi] + 0.5
        out[hi] = -l_clamped[hi] / (2.0 * float(np.log(2.0)) * np.square(lh))
    return out


def exact_compound_poisson_log2_jensen_bias(
    lam: NDArray[np.floating],
    kappa: NDArray[np.floating] | float = 1.0,
) -> NDArray[np.float64]:
    """Evaluate compound-Poisson Jensen bias kappa * J_2(lam) clamped to the C >= 0 floor."""
    l_arr = np.maximum(np.asarray(lam, dtype=np.float64), 1e-3)
    j_pois = exact_poisson_log2_jensen_bias(l_arr)
    kap_arr = np.broadcast_to(np.asarray(kappa, dtype=np.float64), l_arr.shape)
    kap_safe = np.where(np.isfinite(kap_arr) & (kap_arr > 0.0), kap_arr, 1.0)
    floor = np.log2(0.5 / (l_arr + 0.5))
    return np.where(kap_safe == 1.0, j_pois, np.maximum(kap_safe * j_pois, floor))


def exact_poisson_log_variance(lam: NDArray[np.floating]) -> NDArray[np.float64]:
    """Evaluate exact discrete Poisson shot variance of ln(C + 0.5) in natural-log^2 units."""
    l_clamped = np.maximum(np.asarray(lam, dtype=np.float64), 1e-3)
    out = np.interp(np.log(l_clamped), _POISSON_LOG_KNOTS, _POISSON_LOG_VARS)
    hi = l_clamped > 250.0
    if np.any(hi):
        lh = l_clamped[hi] + 0.5
        out[hi] = (1.0 / lh) + (1.0 / np.square(lh))
    return out


def build_whitened_subspace_features(
    pca_loadings: NDArray[np.floating],
    singular_values: NDArray[np.floating],
    mp_sigma: float,
    *,
    covariate_mat: NDArray[np.floating] | None = None,
    fallback_rate: NDArray[np.floating] | None = None,
    ref_u_count: int | None = None,
    fit_mask: NDArray[np.bool_] | None = None,
) -> NDArray[np.float32]:
    """Build signal-weighted PC + standardized covariate coordinates on usable bins."""
    if ref_u_count is not None and (
        isinstance(ref_u_count, bool)
        or not isinstance(ref_u_count, int)
        or ref_u_count <= 0
    ):
        raise InvalidInputError("ref_u_count must be None or a positive integer")
    loadings = np.asarray(pca_loadings, dtype=np.float64)
    s_vals = np.asarray(singular_values, dtype=np.float64)
    blocks: list[NDArray[np.float64]] = []
    u_count = 0

    if loadings.ndim == 2 and loadings.shape[1] > 0:
        u_count = int(loadings.shape[1])
        scale_u = float(ref_u_count if ref_u_count is not None else u_count)
        if loadings.shape[0] > 0 and s_vals.size == loadings.shape[0]:
            s1_sq = max(float(s_vals[0]) ** 2, 1e-12)
            excess = np.maximum(0.0, np.square(s_vals) - float(mp_sigma) ** 2)
            weights = np.sqrt(excess / s1_sq) * np.sqrt(scale_u)
            keep = weights > 1e-12
            if np.any(keep):
                blocks.append(loadings[keep].T * weights[np.newaxis, keep])

    if covariate_mat is not None:
        cov = np.asarray(covariate_mat, dtype=np.float64)
        if cov.ndim == 1:
            cov = cov[:, np.newaxis]
        if cov.shape[0] > 0:
            u_count = int(cov.shape[0])
        if cov.size > 0 and (ref_u_count is not None or not np.allclose(cov, 0.0)):
            blocks.append(cov)

    if not blocks and fallback_rate is not None:
        rate = np.asarray(fallback_rate, dtype=np.float64)
        u_count = int(rate.size)
        pos = np.isfinite(rate) & (rate > 0.0)
        if fit_mask is not None:
            fm = np.asarray(fit_mask, dtype=np.bool_)
            if fm.ndim != 1 or fm.shape[0] != u_count:
                raise InvalidInputError(
                    f"fit_mask must be a 1D boolean mask of length {u_count}"
                )
            stat_mask = pos & fm if int(np.count_nonzero(pos & fm)) >= 2 else pos
        else:
            stat_mask = pos
        if np.count_nonzero(stat_mask) >= 2:
            log_r = np.zeros(u_count, dtype=np.float64)
            log_r[pos] = np.log(rate[pos])
            sd = float(np.std(log_r[stat_mask]))
            if sd > 1e-6:
                blocks.append(
                    ((log_r - float(np.mean(log_r[stat_mask]))) / sd)[:, np.newaxis]
                )

    if not blocks:
        return np.empty((u_count, 0), dtype=np.float32)
    return np.hstack(blocks).astype(np.float32)


@overload
def fit_prototype_graph(
    features: NDArray[np.floating],
    *,
    max_prototypes: int = 2048,
    top_r: int = 4,
    threads: int = 1,
    return_centroids: Literal[False] = False,
) -> tuple[NDArray[np.uint16], NDArray[np.float16], NDArray[np.float32]]: ...


@overload
def fit_prototype_graph(
    features: NDArray[np.floating],
    *,
    max_prototypes: int = 2048,
    top_r: int = 4,
    threads: int = 1,
    return_centroids: Literal[True],
) -> tuple[
    NDArray[np.uint16],
    NDArray[np.float16],
    NDArray[np.float32],
    NDArray[np.float32],
]: ...


def fit_prototype_graph(
    features: NDArray[np.floating],
    *,
    max_prototypes: int = 2048,
    top_r: int = 4,
    threads: int = 1,
    return_centroids: bool = False,
) -> (
    tuple[NDArray[np.uint16], NDArray[np.float16], NDArray[np.float32]]
    | tuple[
        NDArray[np.uint16],
        NDArray[np.float16],
        NDArray[np.float32],
        NDArray[np.float32],
    ]
):
    """Cluster signal-space features into M <= max_prototypes prototypes and query top_r."""
    if max_prototypes < 1 or max_prototypes > 65535:
        raise InvalidInputError("max_prototypes must be in [1, 65535]")
    if top_r < 1:
        raise InvalidInputError("top_r must be a positive integer")
    if isinstance(threads, bool) or not isinstance(threads, int) or threads < 1:
        raise InvalidInputError("threads must be a positive integer")

    feats = np.asarray(features, dtype=np.float32)
    if feats.ndim == 1:
        feats = feats[:, np.newaxis]
    if feats.ndim != 2:
        raise InvalidInputError("features must be a 1D or 2D array")

    u_count, n_dim = feats.shape
    if u_count == 0:
        out_empty = (
            np.zeros((0, top_r), dtype=np.uint16),
            np.zeros((0, top_r), dtype=np.float16),
            np.empty(0, dtype=np.float32),
        )
        return (
            (*out_empty, np.empty((0, n_dim), dtype=np.float32))
            if return_centroids
            else out_empty
        )

    if n_dim == 0:
        proto_ids = np.zeros((u_count, top_r), dtype=np.uint16)
        proto_weights = np.zeros((u_count, top_r), dtype=np.float16)
        proto_weights[:, 0] = np.float16(1.0)
        out_zero = (proto_ids, proto_weights, np.zeros(u_count, dtype=np.float32))
        return (
            (*out_zero, np.empty((1, 0), dtype=np.float32))
            if return_centroids
            else out_zero
        )

    scaled_cap = max(8, u_count // 64) if u_count >= 8 else u_count
    m_count = min(max_prototypes, u_count, max(1, scaled_cap))
    logger.debug(
        "fitting prototype graph: %d usable bins -> %d prototypes (top_r=%d)",
        u_count,
        m_count,
        min(top_r, m_count),
    )

    with warnings.catch_warnings(), threadpool_limits(limits=max(1, int(threads))):
        warnings.simplefilter("ignore", category=ConvergenceWarning)
        kmeans = MiniBatchKMeans(
            n_clusters=m_count,
            random_state=0,
            batch_size=min(8192, max(256, u_count)),
            n_init=3,
        )
        kmeans.fit(feats)

    centers = np.asarray(kmeans.cluster_centers_, dtype=np.float32)
    proto_ids, proto_weights, mean_distance = assign_bins_to_prototypes(
        feats, centers, top_r=top_r, threads=threads
    )
    if return_centroids:
        return proto_ids, proto_weights, mean_distance, centers
    return proto_ids, proto_weights, mean_distance


def compute_loco_prototype_support(
    contig_ids: NDArray[np.integer],
    proto_ids: NDArray[np.uint16],
    proto_weights: NDArray[np.floating],
    *,
    eligible: NDArray[np.bool_] | None = None,
) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
    """Compute O(U) LOCO prototype donor support counts and inverse effective sample sizes."""
    u_count = int(contig_ids.size)
    if u_count == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
    if proto_ids.size == 0:
        return np.zeros(u_count, dtype=np.int64), np.ones(u_count, dtype=np.float64)

    elig = (
        np.ones(u_count, dtype=np.bool_)
        if eligible is None
        else np.asarray(eligible, dtype=np.bool_)
    )
    e_total = int(np.count_nonzero(elig))
    if e_total == 0:
        return np.zeros(u_count, dtype=np.int64), np.ones(u_count, dtype=np.float64)

    _, c_compact = np.unique(
        np.asarray(contig_ids, dtype=np.int64), return_inverse=True
    )
    pids = np.asarray(proto_ids, dtype=np.intp)
    pw = np.asarray(proto_weights, dtype=np.float64)
    n_contigs = int(np.max(c_compact)) + 1
    n_protos = int(np.max(pids)) + 1

    e_prim = pids[elig, 0]
    e_c = c_compact[elig]
    full_cnt = np.bincount(e_prim, minlength=n_protos)
    c_elig_cnt = np.bincount(e_c, minlength=n_contigs)
    if n_contigs > 1:
        pc_cnt = np.zeros((n_protos, n_contigs), dtype=np.int64)
        np.add.at(pc_cnt, (e_prim, e_c), 1)
        loco_cnt = full_cnt[:, np.newaxis] - pc_cnt
    else:
        loco_cnt = np.where(full_cnt == 1, 0, full_cnt)[:, np.newaxis]

    p_cnt = loco_cnt[pids, c_compact[:, np.newaxis]]
    eff_w, w_sum, used_mask = _resolve_prototype_weights(pids, pw, p_cnt > 0)
    has_est = w_sum > 0.0
    support = np.sum(np.where(used_mask, p_cnt, 0), axis=1, dtype=np.int64)

    if np.any(~has_est):
        off_cnt = (
            e_total - c_elig_cnt[c_compact]
            if n_contigs > 1
            else np.zeros(u_count, dtype=np.int64)
        )
        lso_cnt = (
            np.ones(u_count, dtype=np.int64)
            if e_total == 1
            else (e_total - elig.astype(np.int64))
        )
        fallback_sup = np.where(off_cnt > 0, off_cnt, lso_cnt)
        support = np.where(has_est, support, fallback_sup)

    w_norm = eff_w / np.where(has_est, w_sum, 1.0)[:, np.newaxis]
    inv_keff = np.where(
        has_est,
        np.sum(
            np.where(used_mask, np.square(w_norm) / np.maximum(p_cnt, 1), 0.0), axis=1
        ),
        1.0 / np.maximum(support.astype(np.float64), 1.0),
    )
    return support, inv_keff


def evaluate_loco_prototype_baseline(
    values: NDArray[np.floating],
    contig_ids: NDArray[np.integer],
    proto_ids: NDArray[np.uint16],
    proto_weights: NDArray[np.floating],
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """Evaluate O(U) leave-one-contig-out prototype baselines and bin support counts."""
    vals = np.asarray(values, dtype=np.float64)
    if vals.size == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.int64)
    layout = _build_loco_group_layout(contig_ids, proto_ids, proto_weights)
    return _evaluate_loco_with_layout(vals, layout)


_ORIG_EVALUATE_LOCO = evaluate_loco_prototype_baseline


def compute_kish_loco_inflation(
    contig_ids: NDArray[np.integer],
    proto_ids: NDArray[np.uint16],
    proto_weights: NDArray[np.floating],
    support: NDArray[np.integer],
    *,
    eligible: NDArray[np.bool_] | None = None,
) -> NDArray[np.float64]:
    """Compute Kish LOCO prototype median variance factor 1 + pi / (2 * K_eff)."""
    u_count = int(contig_ids.size)
    if u_count == 0:
        return np.empty(0, dtype=np.float64)
    if proto_ids.size == 0:
        return 1.0 + 0.5 * np.pi / np.maximum(
            np.asarray(support, dtype=np.float64), 1.0
        )
    sup_calc, inv_keff = compute_loco_prototype_support(
        contig_ids, proto_ids, proto_weights, eligible=eligible
    )
    if np.all(sup_calc == 0):
        return 1.0 + 0.5 * np.pi / np.maximum(
            np.asarray(support, dtype=np.float64), 1.0
        )
    return 1.0 + 0.5 * np.pi * inv_keff


def _winsorized_anscombe_mean_and_var(
    r_chunk: NDArray[np.float64],
    mean_lam: NDArray[np.float64],
    ddof: float,
    *,
    kappa: NDArray[np.float64] | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Winsorize log2 ratios in skewness-free Anscombe space and compute mean and variance."""
    n_rows, n_samples = r_chunk.shape
    if n_samples == 0:
        return np.zeros(n_rows, dtype=np.float64), np.zeros(n_rows, dtype=np.float64)

    lam_mat = np.maximum(
        mean_lam[:, np.newaxis] if mean_lam.ndim == 1 else mean_lam, 1e-6
    )
    root_lam = np.sqrt(lam_mat + 0.375)
    kap_col = (
        np.ones((n_rows, 1), dtype=np.float64)
        if kappa is None
        else np.maximum(np.asarray(kappa, dtype=np.float64).ravel(), 1e-6)[
            :, np.newaxis
        ]
    )
    kap_mat = np.broadcast_to(kap_col, lam_mat.shape)
    j_mat = exact_compound_poisson_log2_jensen_bias(
        lam_mat.ravel(), kap_mat.ravel()
    ).reshape(lam_mat.shape)
    finite_mask = np.isfinite(r_chunk)
    all_finite = bool(np.all(finite_mask))
    exp_arg = np.clip(np.where(finite_mask, r_chunk + j_mat, 0.0), -20.0, 20.0)
    c_p375 = np.maximum(0.375, (lam_mat + 0.5) * np.exp2(exp_arg) - 0.125)
    a_mat = np.where(finite_mask, 2.0 * (np.sqrt(c_p375) - root_lam), np.nan)

    if all_finite:
        med_a = np.median(a_mat, axis=1, keepdims=True)
        mad_a = 1.4826 * np.median(np.abs(a_mat - med_a), axis=1, keepdims=True)
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            med_a = np.nan_to_num(np.nanmedian(a_mat, axis=1, keepdims=True), nan=0.0)
            mad_a = np.nan_to_num(
                1.4826 * np.nanmedian(np.abs(a_mat - med_a), axis=1, keepdims=True),
                nan=1.0,
            )

    shot_v_lam = exact_poisson_log_variance(lam_mat.ravel()).reshape(lam_mat.shape)
    anscombe_var = kap_col * np.square(lam_mat + 0.5) / (lam_mat + 0.375) * shot_v_lam
    shot_sd_a = np.maximum(
        0.5 * np.sqrt(kap_col), np.sqrt(np.maximum(anscombe_var, 0.0))
    )
    scale_a = np.maximum(shot_sd_a, mad_a)
    a_win = np.clip(
        np.where(finite_mask, a_mat, med_a),
        med_a - _WINSOR_DISPERSION_SIGMA * scale_a,
        med_a + _WINSOR_DISPERSION_SIGMA * scale_a,
    )
    c_win_p5 = np.square(np.maximum(0.0, root_lam + 0.5 * a_win)) + 0.125
    r_mapped = np.log2(c_win_p5 / (lam_mat + 0.5)) - j_mat

    if all_finite:
        r_win = np.where(a_win != a_mat, r_mapped, r_chunk)
        mean_out = np.mean(r_win, axis=1)
        if n_samples <= 1:
            return mean_out, np.zeros(n_rows, dtype=np.float64)
        sse = np.sum(np.square(r_win - mean_out[:, np.newaxis]), axis=1)
        return mean_out, sse / max(1.0, float(n_samples) - ddof)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        r_win = np.where(
            finite_mask, np.where(a_win != a_mat, r_mapped, r_chunk), np.nan
        )
        cnt = np.sum(finite_mask, axis=1)
        mean_out = np.where(
            cnt > 0, np.nan_to_num(np.nanmean(r_win, axis=1), nan=0.0), 0.0
        )
        sse = np.nansum(np.square(r_win - mean_out[:, np.newaxis]), axis=1)
        var_out = np.where(
            cnt > 1, sse / np.maximum(1.0, cnt.astype(np.float64) - ddof), 0.0
        )
    return mean_out, var_out


def calibrate_prototype_dispersion(
    counts: NDArray[np.floating],
    recon_expected: NDArray[np.floating],
    contigs: NDArray[np.integer],
    usable: NDArray[np.bool_],
    proto_ids: NDArray[np.uint16],
    proto_weights: NDArray[np.floating],
    *,
    pca_rank: int = 0,
    starts: NDArray[np.integer] | None = None,
    ends: NDArray[np.integer] | None = None,
    max_blacklist_gap: int = 2_000_000,
    kappa_frag: NDArray[np.floating] | None = None,
    external_proto_med: NDArray[np.floating] | None = None,
    external_proto_cnt: NDArray[np.integer] | None = None,
    max_batch_memory_mb: int = 256,
    scratch_dir: Path | None = None,
    threads: int = 1,
) -> tuple[NDArray[np.float32], NDArray[np.float32], float, NDArray[np.bool_]]:
    """Run 3-step dispersion auto-masking, Smyth EB moderation, and arm-variance calibration."""
    if isinstance(threads, bool) or not isinstance(threads, int) or threads < 1:
        raise InvalidInputError("threads must be a positive integer")
    counts_arr = counts if isinstance(counts, np.ndarray) else np.asarray(counts)
    exp_arr = (
        recon_expected
        if isinstance(recon_expected, np.ndarray)
        else np.asarray(recon_expected)
    )
    if counts_arr.ndim != 2 or exp_arr.ndim != 2 or counts_arr.shape != exp_arr.shape:
        raise InvalidInputError(
            "counts and recon_expected must be 2D arrays of matching shape"
        )

    n_bins, n_samples = counts_arr.shape
    mask = np.asarray(usable, dtype=np.bool_)
    if mask.ndim != 1 or mask.shape[0] != n_bins:
        raise InvalidInputError("usable must be a 1D boolean mask aligned with counts")

    contigs_arr = np.asarray(contigs, dtype=np.int64)
    if contigs_arr.ndim != 1 or contigs_arr.shape[0] != n_bins:
        raise InvalidInputError(
            "contigs must be a 1D integer array aligned with counts"
        )
    if (starts is None) != (ends is None):
        raise InvalidInputError("starts and ends must both be provided or both omitted")
    starts_arr = np.asarray(starts, dtype=np.int64) if starts is not None else None
    ends_arr = np.asarray(ends, dtype=np.int64) if ends is not None else None
    if (
        starts_arr is not None
        and ends_arr is not None
        and (starts_arr.shape != (n_bins,) or ends_arr.shape != (n_bins,))
    ):
        raise InvalidInputError("starts and ends must be 1D arrays aligned with counts")

    ext_med, ext_cnt = _validate_external_proto_inputs(
        external_proto_med, external_proto_cnt, n_samples
    )

    null_mean = np.zeros(n_bins, dtype=np.float32)
    bio_disp = np.zeros(n_bins, dtype=np.float32)
    dispersion_mask = np.zeros(n_bins, dtype=np.bool_)
    u_idx = np.flatnonzero(mask)
    u_count = int(u_idx.size)
    if (
        proto_ids.ndim != 2
        or proto_weights.ndim != 2
        or proto_ids.shape != proto_weights.shape
        or proto_ids.shape[0] != u_count
    ):
        raise InvalidInputError(
            f"proto_ids and proto_weights must be 2D arrays with matching shape ({u_count}, top_r)"
        )
    if u_count == 0 or n_samples == 0:
        return null_mean, bio_disp, 0.0, dispersion_mask

    c_ids_u = contigs_arr[u_idx]
    pids_u = proto_ids
    pw_u = proto_weights
    if kappa_frag is not None:
        kap_arr = np.asarray(kappa_frag, dtype=np.float64)
        if kap_arr.ndim != 1 or kap_arr.shape[0] != n_bins:
            raise InvalidInputError(
                "kappa_frag must be a 1D float array aligned with counts"
            )
        kap_u = np.where(
            np.isfinite(kap_arr[u_idx]) & (kap_arr[u_idx] > 0.0),
            kap_arr[u_idx],
            1.0,
        )
    else:
        kap_u = np.ones(u_count, dtype=np.float64)

    loco_layout = (
        _build_loco_group_layout(c_ids_u, pids_u, pw_u)
        if (ext_med is None and evaluate_loco_prototype_baseline is _ORIG_EVALUATE_LOCO)
        else None
    )

    def _populate_ratios(
        r_store: NDArray[np.float32], lam_store: NDArray[np.float32]
    ) -> tuple[
        NDArray[np.int64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.int32],
    ]:
        use_fast_loco = (
            loco_layout is not None
            and evaluate_loco_prototype_baseline is _ORIG_EVALUATE_LOCO
        )

        def _run_sample_range(
            bounds: tuple[int, int],
        ) -> tuple[
            NDArray[np.int64],
            NDArray[np.float64],
            NDArray[np.float64],
            NDArray[np.int32],
        ]:
            s_lo, s_hi = bounds
            w_last_sup = np.zeros(u_count, dtype=np.int64)
            w_shot_sum = np.zeros(u_count, dtype=np.float64)
            w_lam_sum = np.zeros(u_count, dtype=np.float64)
            w_shot_cnt = np.zeros(u_count, dtype=np.int32)
            for s_idx in range(s_lo, s_hi):
                c_s = np.asarray(counts_arr[u_idx, s_idx], dtype=np.float64)
                lam_s = np.asarray(exp_arr[u_idx, s_idx], dtype=np.float64)
                valid_in = (
                    np.isfinite(c_s) & (c_s >= 0.0) & np.isfinite(lam_s) & (lam_s > 0.0)
                )
                if ext_med is not None and ext_cnt is not None:
                    base_s, sup_s = _eval_external_sample_baseline(
                        ext_med, ext_cnt, s_idx, pids_u, pw_u
                    )
                else:
                    q_s = np.where(valid_in, (c_s + 0.5) / (lam_s + 0.5), np.nan)
                    if use_fast_loco and loco_layout is not None:
                        base_s, sup_s = _evaluate_loco_with_layout(q_s, loco_layout)
                    else:
                        base_s, sup_s = evaluate_loco_prototype_baseline(
                            q_s, c_ids_u, pids_u, pw_u
                        )
                    b_pos = (
                        valid_in & np.isfinite(base_s) & (base_s > 0.0) & (sup_s > 0)
                    )
                    if u_count >= 20 and int(np.count_nonzero(b_pos)) >= 8:
                        b_med = float(np.median(base_s[b_pos]))
                        if b_med > 0.0:
                            base_s = base_s / b_med
                np.maximum(w_last_sup, sup_s, out=w_last_sup)
                ok = valid_in & np.isfinite(base_s) & (base_s > 0.0) & (sup_s > 0)
                eff_lam = np.where(ok, lam_s * base_s, 1.0)
                r_col = np.full(u_count, np.nan, dtype=np.float32)
                r_unbiased = np.log2(
                    (c_s[ok] + 0.5) / (eff_lam[ok] + 0.5)
                ) - exact_compound_poisson_log2_jensen_bias(eff_lam[ok], kap_u[ok])
                r_col[ok] = r_unbiased.astype(np.float32)
                r_store[:, s_idx] = r_col
                lam_col = np.full(u_count, np.nan, dtype=np.float32)
                lam_col[ok] = eff_lam[ok].astype(np.float32)
                lam_store[:, s_idx] = lam_col
                w_shot_sum[ok] += (
                    kap_u[ok] * exact_poisson_log_variance(eff_lam[ok]) / LN2_SQ
                )
                w_lam_sum[ok] += eff_lam[ok]
                w_shot_cnt[ok] += 1
            return w_last_sup, w_shot_sum, w_lam_sum, w_shot_cnt

        workers = min(threads, n_samples)
        if workers <= 1:
            results = [_run_sample_range((0, n_samples))]
        else:
            sample_chunks = [
                (w * n_samples // workers, (w + 1) * n_samples // workers)
                for w in range(workers)
            ]
            with ThreadPoolExecutor(max_workers=workers) as pool:
                results = list(pool.map(_run_sample_range, sample_chunks))
        out_sup = np.zeros(u_count, dtype=np.int64)
        out_shot = np.zeros(u_count, dtype=np.float64)
        out_lam = np.zeros(u_count, dtype=np.float64)
        out_cnt = np.zeros(u_count, dtype=np.int32)
        for w_sup, w_shot, w_lam, w_cnt in results:
            np.maximum(out_sup, w_sup, out=out_sup)
            out_shot += w_shot
            out_lam += w_lam
            out_cnt += w_cnt
        return out_sup, out_shot, out_lam, out_cnt

    d_eb = float(max(1, n_samples - 1 - max(0, pca_rank)))
    ddof = float(n_samples) - d_eb if n_samples > 1 else 1.0
    mean_u = np.zeros(u_count, dtype=np.float64)
    obs_var_u = np.zeros(u_count, dtype=np.float64)
    row_chunk = max(
        256,
        min(
            _DISPERSION_ROW_CHUNK,
            max(1, max_batch_memory_mb) * 1024 * 1024 // max(1, n_samples * 80),
        ),
    )
    sys_var_log2 = 0.0

    with ExitStack() as stack:
        r_store: NDArray[np.float32] | None = None
        lam_store: NDArray[np.float32] | None = None
        try:
            if u_count * n_samples * 2 * 4 <= max(0, max_batch_memory_mb) * 1024 * 1024:
                r_store = np.empty((u_count, n_samples), dtype=np.float32, order="F")
                lam_store = np.empty((u_count, n_samples), dtype=np.float32, order="F")
            else:
                if scratch_dir is not None:
                    scratch_dir.mkdir(parents=True, exist_ok=True)
                tmp_dir = stack.enter_context(
                    tempfile.TemporaryDirectory(prefix=".ccnv_disp_", dir=scratch_dir)
                )
                r_store = np.memmap(
                    Path(tmp_dir) / "loco_ratios.f32",
                    dtype=np.float32,
                    mode="w+",
                    shape=(u_count, n_samples),
                    order="F",
                )
                lam_store = np.memmap(
                    Path(tmp_dir) / "loco_lams.f32",
                    dtype=np.float32,
                    mode="w+",
                    shape=(u_count, n_samples),
                    order="F",
                )
            last_sup, shot_sum, lam_sum, shot_cnt = _populate_ratios(r_store, lam_store)
            if isinstance(r_store, np.memmap):
                r_store.flush()
            if isinstance(lam_store, np.memmap):
                lam_store.flush()

            has_support = (shot_cnt > 0) & (last_sup > 0)
            v_shot = np.where(shot_cnt > 0, shot_sum / np.maximum(shot_cnt, 1), 0.0)
            if ext_cnt is not None:
                cnt_ref = (
                    np.rint(np.mean(ext_cnt, axis=1)).astype(np.int64)
                    if ext_cnt.ndim == 2
                    else ext_cnt
                )
                f_loco = compute_external_kish_loco_inflation(cnt_ref, pids_u, pw_u)
            else:
                f_loco = compute_kish_loco_inflation(c_ids_u, pids_u, pw_u, last_sup)

            # Step 1: pre-EB 1%-trimmed excess-variance outlier auto-masking.
            disp_mask_u = (
                detect_dispersion_outlier_bins(r_store, f_loco, v_shot, has_support)
                if n_samples >= 3 and bool(np.any(has_support))
                else np.zeros(u_count, dtype=np.bool_)
            )
            dispersion_mask[u_idx] = disp_mask_u
            surviving = has_support & (~disp_mask_u)

            # Step 2: Anscombe winsorized mean/variance + Smyth EB squeeze_var on surviving bins.
            mean_lam_u = np.where(shot_cnt > 0, lam_sum / np.maximum(shot_cnt, 1), 1.0)
            for c0 in range(0, u_count, row_chunk):
                c1 = min(u_count, c0 + row_chunk)
                lam_chunk = np.asarray(lam_store[c0:c1], dtype=np.float64)
                lam_chunk = np.where(
                    np.isfinite(lam_chunk), lam_chunk, mean_lam_u[c0:c1, np.newaxis]
                )
                m_c, v_c = _winsorized_anscombe_mean_and_var(
                    np.asarray(r_store[c0:c1], dtype=np.float64),
                    lam_chunk,
                    ddof=ddof,
                    kappa=kap_u[c0:c1],
                )
                mean_u[c0:c1] = m_c
                obs_var_u[c0:c1] = v_c

            null_mean[u_idx] = np.where(surviving, mean_u, 0.0).astype(np.float32)
            disp_u = np.zeros(u_count, dtype=np.float64)
            if n_samples > 1 and bool(np.any(surviving)):
                v_tot = obs_var_u / f_loco
                phi_0 = max(
                    0.0,
                    float(np.median(LN2_SQ * (v_tot[surviving] - v_shot[surviving]))),
                )
                s0_sq = np.maximum(v_shot[surviving] + phi_0 / LN2_SQ, 1e-12)
                if int(np.count_nonzero(surviving)) >= 2:
                    w_post, _, _ = squeeze_var(v_tot[surviving] / s0_sq, df=d_eb)
                    disp_u[surviving] = LN2_SQ * np.maximum(
                        0.0, s0_sq * w_post - v_shot[surviving]
                    )
                else:
                    disp_u[surviving] = LN2_SQ * np.maximum(
                        0.0, v_tot[surviving] - v_shot[surviving]
                    )
                disp_u[~np.isfinite(disp_u) | (disp_u <= 1e-16)] = 0.0
                bio_disp[u_idx] = disp_u.astype(np.float32)

            # Step 3: per-branch arm-scale systematic variance using moderated shot+bio weights.
            if (
                starts_arr is not None
                and ends_arr is not None
                and n_samples >= 3
                and bool(np.any(surviving))
            ):
                sys_var_log2 = _compute_moderated_arm_sys_var(
                    r_store,
                    lam_store,
                    mean_u,
                    disp_u,
                    kap_u,
                    f_loco,
                    c_ids_u,
                    starts_arr[u_idx],
                    ends_arr[u_idx],
                    surviving,
                    pca_rank=pca_rank,
                    max_blacklist_gap=max_blacklist_gap,
                    row_chunk=row_chunk,
                    ln2_sq=LN2_SQ,
                    shot_var_fn=exact_poisson_log_variance,
                )
        finally:
            close_memmap(r_store)
            close_memmap(lam_store)

    logger.debug(
        "null models computed for %d/%d usable bins (%d dispersion-masked, sys_var=%.3e) across %d samples",
        int(np.count_nonzero(surviving)),
        u_count,
        int(np.count_nonzero(disp_mask_u)),
        sys_var_log2,
        n_samples,
    )
    return null_mean, bio_disp, sys_var_log2, dispersion_mask


def squeeze_var(
    var: NDArray[np.floating],
    df: float,
) -> tuple[NDArray[np.float64], float, float]:
    """Empirical Bayes variance moderation matching Smyth (2004) / limma::squeezeVar."""
    if not math.isfinite(df) or df <= 0.0:
        raise InvalidInputError("df must be finite and positive")
    var_arr = np.asarray(var, dtype=np.float64)
    valid = np.isfinite(var_arr) & (var_arr > 1e-16)
    if np.count_nonzero(valid) < 2:
        return var_arr.copy(), 1e6, 0.0

    v = var_arr[valid]
    z = np.log(v) - float(digamma(df / 2.0)) + np.log(df / 2.0)

    mean_z = float(np.mean(z))
    var_z = float(np.var(z, ddof=1))
    excess_var = var_z - float(polygamma(1, df / 2.0))

    if excess_var <= 1e-7:
        d0_hat = 1e6
        s0_sq_hat = float(np.exp(mean_z + digamma(d0_hat / 2.0) - np.log(d0_hat / 2.0)))
    else:

        def func(d0: float) -> float:
            return float(polygamma(1, d0 / 2.0)) - excess_var

        d0_hat = float(brentq(func, 1e-8, 1e8))
        s0_sq_hat = float(np.exp(mean_z + digamma(d0_hat / 2.0) - np.log(d0_hat / 2.0)))

    nonneg = np.isfinite(var_arr) & (var_arr >= 0.0)
    var_post = var_arr.copy()
    var_post[nonneg] = (d0_hat * s0_sq_hat + df * var_arr[nonneg]) / (d0_hat + df)
    return var_post, d0_hat, s0_sq_hat
