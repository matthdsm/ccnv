"""Adaptive 16-node Gauss-Legendre marginalization and germline mosaic NB Bayes factors."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Final

import numpy as np
from numpy.typing import NDArray

from ccnv.models.exceptions import InvalidInputError
from ccnv.stats.neighbors import LN2_SQ

_GL16_X, _GL16_W = np.polynomial.legendre.leggauss(16)
QUAD_NODES_16: Final[NDArray[np.float64]] = np.asarray(_GL16_X, dtype=np.float64)
"""Read-only 16-node Gauss-Legendre quadrature abscissae on ``[-1, 1]``."""
QUAD_WEIGHTS_16: Final[NDArray[np.float64]] = np.asarray(_GL16_W, dtype=np.float64)
"""Read-only 16-node Gauss-Legendre quadrature weights on ``[-1, 1]``."""
QUAD_NODES_16.setflags(write=False)
QUAD_WEIGHTS_16.setflags(write=False)

_DIPLOID_FALLBACK_LOG2: Final[dict[int, float]] = {
    0: -4.5,
    1: -1.0,
    3: math.log2(1.5),
    4: 1.0,
}
_HAPLOID_FALLBACK_LOG2: Final[dict[int, float]] = {
    0: -4.5,
    2: 1.0,
    3: math.log2(3.0),
    4: 2.0,
}

__all__ = [
    "QUAD_NODES_16",
    "QUAD_WEIGHTS_16",
    "evaluate_germline_mosaic_nb_bf",
    "integrate_bounded_loglik_gl16",
    "integrate_bounded_loglik_gl16_summary",
    "mosaic_multiplicity_log_penalty",
]


def _nb_loglik_ratio(
    c_eff: float,
    lam_eff: float,
    mu: NDArray[np.float64],
    nb_alpha: float,
) -> NDArray[np.float64]:
    """Evaluate NB/Poisson log-likelihood ratio ``ln L(mu) - ln L(lam_eff)`` vectorized."""
    mu_safe = np.maximum(mu, 1e-12 * lam_eff)
    if nb_alpha <= 1e-12:
        term_c = c_eff * np.log(mu_safe / lam_eff) if c_eff > 0.0 else 0.0
        return np.asarray(term_c - (mu_safe - lam_eff), dtype=np.float64)
    r_nb = 1.0 / nb_alpha
    log_r_ratio = np.log1p((lam_eff - mu_safe) / (mu_safe + r_nb))
    term_c = c_eff * (np.log(mu_safe / lam_eff) + log_r_ratio) if c_eff > 0.0 else 0.0
    return np.asarray(term_c + r_nb * log_r_ratio, dtype=np.float64)


def _evaluate_integer_cn_bf(
    *,
    seg_ratio: float,
    sigma_s_sq: float,
    baseline_ploidy: int,
    has_counts: bool,
    c_s: float,
    lam_s: float,
    bg_s: float = 0.0,
    kappa_s: float = 1.0,
) -> tuple[int, float]:
    """Compute best integer CN candidate and log-Bayes-factor strictly from one likelihood."""
    alt_states = (0, 1, 3, 4) if baseline_ploidy == 2 else (0, 2, 3, 4)
    best_alt_k = baseline_ploidy
    best_raw_diff = -math.inf

    if has_counts and lam_s > 0.0:
        k_eff = max(1.0, float(kappa_s))
        c_eff = c_s / k_eff
        lam_eff = lam_s / k_eff
        bg_eff = bg_s / k_eff
        nb_alpha = max(0.0, LN2_SQ * sigma_s_sq - k_eff / lam_s)
        bg_clean = min(max(0.0, bg_eff), 0.99 * lam_eff)
        fetal_lam = max(lam_eff - bg_clean, 0.0)
        mu_vals = np.array(
            [
                max(
                    1e-12 * lam_eff,
                    max(bg_clean, 0.01 * lam_eff)
                    if k == 0
                    else bg_clean + (float(k) / float(baseline_ploidy)) * fetal_lam,
                )
                for k in alt_states
            ],
            dtype=np.float64,
        )
        ll_diffs = _nb_loglik_ratio(c_eff, lam_eff, mu_vals, nb_alpha)
        best_idx = int(np.argmax(ll_diffs))
        best_raw_diff = float(ll_diffs[best_idx])
        best_alt_k = alt_states[best_idx]
    else:
        fallback_table = (
            _DIPLOID_FALLBACK_LOG2 if baseline_ploidy == 2 else _HAPLOID_FALLBACK_LOG2
        )
        denom = max(2.0 * sigma_s_sq, 1e-12)
        for k in alt_states:
            mu_log2_k = fallback_table[k]
            ll_diff = (seg_ratio * seg_ratio - (seg_ratio - mu_log2_k) ** 2) / denom
            if ll_diff > best_raw_diff:
                best_raw_diff = ll_diff
                best_alt_k = k

    if best_raw_diff > 0.0:
        return best_alt_k, float(best_raw_diff)
    return baseline_ploidy, 0.0


def _gl16_posterior_quantiles(
    nodes: NDArray[np.float64],
    w_unnorm: NDArray[np.float64],
    integral: float,
    lo: float,
    hi: float,
    *,
    q_lo: float = 0.025,
    q_hi: float = 0.975,
) -> tuple[float, float]:
    """Interpolate exact equal-tailed posterior quantiles from normalized GL16 masses."""
    p = w_unnorm / integral
    cdf = np.cumsum(p) - 0.5 * p
    nodes_ext = np.empty(nodes.size + 2, dtype=np.float64)
    cdf_ext = np.empty(cdf.size + 2, dtype=np.float64)
    nodes_ext[0], nodes_ext[1:-1], nodes_ext[-1] = lo, nodes, hi
    cdf_ext[0], cdf_ext[1:-1], cdf_ext[-1] = 0.0, np.clip(cdf, 0.0, 1.0), 1.0
    ci_lo, ci_hi = np.interp([q_lo, q_hi], cdf_ext, nodes_ext)
    lo_out = float(min(max(ci_lo, lo), hi))
    hi_out = float(min(max(ci_hi, lo_out), hi))
    return lo_out, hi_out


def integrate_bounded_loglik_gl16_summary(
    eval_loglik: Callable[[NDArray[np.float64]], NDArray[np.float64]],
    lo: float,
    hi: float,
    *,
    mode_hint: float | None = None,
    peak_half_width: float | None = None,
) -> tuple[float, float, float, float, float]:
    """Marginalize a bounded log-likelihood over ``[lo, hi]`` via adaptive GL16.

    Returns ``(log_evidence, post_mean, post_var, ci_lo, ci_hi)`` using exact
    cumulative quadrature weights for the 95% equal-tailed credible interval.
    """
    lo_f = float(lo)
    hi_f = float(hi)
    if not (math.isfinite(lo_f) and math.isfinite(hi_f)) or hi_f <= lo_f:
        raise InvalidInputError(
            f"integration bounds must be finite with hi > lo, got [{lo!r}, {hi!r}]"
        )
    if mode_hint is not None and not math.isfinite(float(mode_hint)):
        raise InvalidInputError(f"mode_hint must be finite, got {mode_hint!r}")
    if peak_half_width is not None and (
        not math.isfinite(float(peak_half_width)) or float(peak_half_width) < 0.0
    ):
        raise InvalidInputError(
            f"peak_half_width must be finite and non-negative, got {peak_half_width!r}"
        )

    span = hi_f - lo_f
    tol = 1e-12 * span
    cuts: list[float] = [lo_f]
    if (
        mode_hint is not None
        and peak_half_width is not None
        and float(peak_half_width) > 0.0
    ):
        center = min(max(float(mode_hint), lo_f), hi_f)
        hw = float(peak_half_width)
        left_cut = max(lo_f, center - hw)
        right_cut = min(hi_f, center + hw)
        if left_cut > lo_f + tol:
            cuts.append(left_cut)
        if right_cut < hi_f - tol and right_cut > cuts[-1] + tol:
            cuts.append(right_cut)
    cuts.append(hi_f)

    n_sub = len(cuts) - 1
    nodes = np.empty(n_sub * 16, dtype=np.float64)
    weights = np.empty(n_sub * 16, dtype=np.float64)
    for idx in range(n_sub):
        a = cuts[idx]
        b = cuts[idx + 1]
        half = 0.5 * (b - a)
        mid = 0.5 * (a + b)
        sl = slice(idx * 16, (idx + 1) * 16)
        nodes[sl] = mid + half * QUAD_NODES_16
        weights[sl] = half * QUAD_WEIGHTS_16

    ll = np.asarray(eval_loglik(nodes), dtype=np.float64).ravel()
    if ll.size != nodes.size:
        raise InvalidInputError(
            f"eval_loglik returned {ll.size} values for {nodes.size} quadrature nodes"
        )

    valid = np.isfinite(ll)
    if not bool(np.any(valid)):
        mid_f = 0.5 * (lo_f + hi_f)
        return -math.inf, mid_f, 0.0, lo_f, hi_f

    max_ll = float(np.max(ll[valid]))
    unnorm = np.where(valid, np.exp(np.clip(ll - max_ll, -700.0, 0.0)), 0.0)
    w_unnorm = weights * unnorm
    integral = float(np.sum(w_unnorm))
    if not math.isfinite(integral) or integral <= 0.0:
        mid_f = 0.5 * (lo_f + hi_f)
        return -math.inf, mid_f, 0.0, lo_f, hi_f

    log_evidence = max_ll + math.log(integral) - math.log(span)
    post_mean = float(np.sum(w_unnorm * nodes) / integral)
    post_mean = min(max(post_mean, lo_f), hi_f)
    post_var = max(
        0.0, float(np.sum(w_unnorm * np.square(nodes - post_mean)) / integral)
    )
    ci_lo, ci_hi = _gl16_posterior_quantiles(nodes, w_unnorm, integral, lo_f, hi_f)
    return float(log_evidence), float(post_mean), float(post_var), ci_lo, ci_hi


def integrate_bounded_loglik_gl16(
    eval_loglik: Callable[[NDArray[np.float64]], NDArray[np.float64]],
    lo: float,
    hi: float,
    *,
    mode_hint: float | None = None,
    peak_half_width: float | None = None,
) -> tuple[float, float, float]:
    """Marginalize a bounded log-likelihood over ``[lo, hi]`` with uniform prior via adaptive GL16.

    Partitions ``[lo, hi]`` around ``mode_hint +/- peak_half_width`` into at most three
    contiguous sub-intervals and applies 16-node Gauss-Legendre quadrature on each non-empty
    sub-interval, returning ``(log_evidence, post_mean, post_var)``.
    """
    log_evidence, post_mean, post_var, _, _ = integrate_bounded_loglik_gl16_summary(
        eval_loglik,
        lo,
        hi,
        mode_hint=mode_hint,
        peak_half_width=peak_half_width,
    )
    return log_evidence, post_mean, post_var


def evaluate_germline_mosaic_nb_bf(
    *,
    c_s: float,
    lam_s: float,
    sigma_s_sq: float,
    kappa_s: float,
    baseline_ploidy: int,
    is_gain: bool,
    min_mosaic_fraction: float = 0.15,
    max_mosaic_fraction: float = 0.90,
    prior_log_odds: float = math.log(0.05),
) -> tuple[float, float, tuple[float, float]]:
    """Evaluate continuous single-copy germline mosaic Negative Binomial Bayes factor.

    Integrates ``mu(m) = lam_eff * max(0.01, 1 +/- m / baseline_ploidy)`` over
    ``m in [min_mosaic_fraction, max_mosaic_fraction]`` using adaptive 3-interval
    16-node Gauss-Legendre quadrature and unfloored ``sigma_s_sq`` overdispersion.
    Returns ``(penalized_log_bf, post_mean, (ci_lo, ci_hi))``.
    """
    if isinstance(baseline_ploidy, bool) or baseline_ploidy not in (1, 2):
        raise InvalidInputError(
            f"baseline_ploidy must be 1 or 2, got {baseline_ploidy!r}"
        )
    c_val = float(c_s)
    lam_val = float(lam_s)
    sig_sq = float(sigma_s_sq)
    kap_val = float(kappa_s)
    m_lo = float(min_mosaic_fraction)
    m_hi = float(max_mosaic_fraction)
    prior_lo = float(prior_log_odds)
    if not math.isfinite(c_val) or c_val < 0.0:
        raise InvalidInputError("c_s must be finite and non-negative")
    if not math.isfinite(lam_val) or lam_val <= 0.0:
        raise InvalidInputError("lam_s must be finite and positive")
    if not math.isfinite(sig_sq) or sig_sq < 0.0:
        raise InvalidInputError("sigma_s_sq must be finite and non-negative")
    if not math.isfinite(kap_val) or kap_val <= 0.0:
        raise InvalidInputError("kappa_s must be finite and positive")
    if not (math.isfinite(m_lo) and math.isfinite(m_hi)) or not (
        0.0 < m_lo < m_hi <= 1.0
    ):
        raise InvalidInputError(
            f"mosaic bounds must satisfy 0 < min < max <= 1, got [{m_lo!r}, {m_hi!r}]"
        )
    if not math.isfinite(prior_lo):
        raise InvalidInputError("prior_log_odds must be finite")

    k_eff = max(1.0, kap_val)
    c_eff = c_val / k_eff
    lam_eff = lam_val / k_eff
    nb_alpha = max(0.0, LN2_SQ * sig_sq - k_eff / lam_val)

    step = 1.0 / float(baseline_ploidy)
    sign = 1.0 if is_gain else -1.0
    r_obs = c_val / lam_val
    m_raw = (r_obs - 1.0) / step if is_gain else (1.0 - r_obs) / step
    m_star = min(max(m_raw, m_lo), m_hi)

    r_star = max(0.01, 1.0 + sign * m_star * step)
    sig_m = math.sqrt(max(r_star / lam_eff + nb_alpha * r_star * r_star, 1e-12)) / step

    def _eval_ll(m_nodes: NDArray[np.float64]) -> NDArray[np.float64]:
        mu_m = lam_eff * np.maximum(0.01, 1.0 + sign * m_nodes * step)
        return _nb_loglik_ratio(c_eff, lam_eff, mu_m, nb_alpha)

    log_bf_raw, post_mean, _, ci_lo_raw, ci_hi_raw = (
        integrate_bounded_loglik_gl16_summary(
            _eval_ll,
            m_lo,
            m_hi,
            mode_hint=m_star,
            peak_half_width=max(8.0 * sig_m, 1e-6),
        )
    )
    penalized_log_bf = log_bf_raw + prior_lo
    ci_lo = round(min(max(ci_lo_raw, m_lo), m_hi), 4)
    ci_hi = round(min(max(ci_hi_raw, ci_lo), m_hi), 4)
    return float(penalized_log_bf), float(post_mean), (ci_lo, ci_hi)


def mosaic_multiplicity_log_penalty(
    total_usable_bins: int,
    n_usable: int,
) -> float:
    """Compute genome-wide locus-discovery multiplicity log-penalty for a mosaic segment.

    Returns ``ln(max(total_usable_bins / max(n_usable, 1), 1.0))`` in nats, scaling
    the neutral-vs-mosaic discovery barrier with effective genome-wide search count
    without biasing within-locus integer-vs-mosaic state competition.
    """
    return math.log(max(float(total_usable_bins) / float(max(n_usable, 1)), 1.0))
