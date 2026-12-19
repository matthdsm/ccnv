"""Affine 4D SCA ray classifier, Student-t4 FF fusion, and GL16 twin stoichiometry."""

from __future__ import annotations

import math
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np
import scipy.linalg
import scipy.special
import scipy.stats
from numpy.typing import NDArray

from ccnv.models.results import (
    ActiveFFSource,
    FetalSex,
    GestationType,
    SCACall,
    TwinResult,
    TwinSexPair,
)
from ccnv.stats.mosaic import integrate_bounded_loglik_gl16

__all__ = [
    "DEFAULT_SCA_ANEUPLOID_PRIOR",
    "SCA_ANEUPLOID_PRIOR_ENV",
    "SCARayClassification",
    "TwinClassification",
    "classify_sca_ray_4d",
    "classify_twin_pregnancy",
    "fuse_active_fetal_fraction_student_t4",
    "fuse_indirect_fetal_fraction",
    "prepare_indirect_ff_channels",
    "resolve_sca_priors",
]

DEFAULT_SCA_ANEUPLOID_PRIOR: Final[float] = 0.002
SCA_ANEUPLOID_PRIOR_ENV: Final[str] = "CCNV_SCA_ANEUPLOID_PRIOR"
_SCA_STATE_PRIOR_ENVS: Final[dict[SCACall, str]] = {
    "XO": "CCNV_SCA_PRIOR_XO",
    "XXX": "CCNV_SCA_PRIOR_XXX",
    "XXY": "CCNV_SCA_PRIOR_XXY",
    "XYY": "CCNV_SCA_PRIOR_XYY",
}
_OPPOSITE_SEX_SCA_PRIOR: Final[float] = 1e-6
_MIN_SCA_PRIOR: Final[float] = 1e-12
_MAX_TOTAL_FF: Final[float] = 0.60


def _parse_prior_env(name: str, raw: str, *, upper: float) -> float:
    try:
        val = float(raw.strip())
    except ValueError as err:
        raise ValueError(
            f"environment variable {name} must be a finite float in [{_MIN_SCA_PRIOR:g}, {upper}), got {raw!r}"
        ) from err
    if not math.isfinite(val) or not (_MIN_SCA_PRIOR <= val < upper):
        raise ValueError(
            f"environment variable {name} must be a finite float in [{_MIN_SCA_PRIOR:g}, {upper}), got {raw!r}"
        )
    return val


def resolve_sca_priors(
    fetal_sex: FetalSex,
    *,
    env: Mapping[str, str] | None = None,
) -> dict[SCACall, float]:
    """Resolve sex-conditioned SCA prior probabilities from environment variables.

    All four per-state override variables are validated when set and non-empty so
    malformed values fail fast on every sample. Same-sex overrides apply to the
    active sex states while opposite-sex states remain at the fixed floor.
    """
    if fetal_sex not in ("F", "M"):
        raise ValueError(f"fetal_sex must be 'F' or 'M', got {fetal_sex!r}")
    src = os.environ if env is None else env
    raw_base = src.get(SCA_ANEUPLOID_PRIOR_ENV)
    base_prior = (
        _parse_prior_env(SCA_ANEUPLOID_PRIOR_ENV, raw_base, upper=0.49)
        if raw_base is not None and raw_base.strip() != ""
        else DEFAULT_SCA_ANEUPLOID_PRIOR
    )
    euploid: SCACall = "XX" if fetal_sex == "F" else "XY"
    same_sex_aneuploid: tuple[SCACall, ...] = (
        ("XO", "XXX") if fetal_sex == "F" else ("XXY", "XYY")
    )
    priors: dict[SCACall, float] = dict.fromkeys(
        _SCA_RAY_DIRECTIONS, _OPPOSITE_SEX_SCA_PRIOR
    )
    for state, env_name in _SCA_STATE_PRIOR_ENVS.items():
        raw_state = src.get(env_name)
        parsed = (
            _parse_prior_env(env_name, raw_state, upper=0.99)
            if raw_state is not None and raw_state.strip() != ""
            else None
        )
        if state in same_sex_aneuploid:
            priors[state] = base_prior if parsed is None else parsed
    other_sum = sum(v for k, v in priors.items() if k != euploid)
    euploid_mass = 1.0 - other_sum
    if euploid_mass <= 1e-3:
        raise ValueError(
            f"resolved SCA priors leave insufficient euploid probability for {euploid} "
            f"({euploid_mass:.6g}); reduce {SCA_ANEUPLOID_PRIOR_ENV} or per-state overrides"
        )
    priors[euploid] = euploid_mass
    return priors


_SCA_RAY_DIRECTIONS: Final[dict[SCACall, tuple[float, float, float, float]]] = {
    "XX": (0.0, 0.0, 1.0, 1.0),
    "XY": (-0.5, 1.0, 1.0, 1.0),
    "XO": (-0.5, 0.0, 1.0, 1.0),
    "XXX": (0.5, 0.0, 1.0, 1.0),
    "XXY": (0.0, 1.0, 1.0, 1.0),
    "XYY": (-0.5, 2.0, 1.0, 1.0),
}
_SCA_DEFAULT_PRIORS: Final[dict[SCACall, float]] = {
    "XX": 0.4960,
    "XY": 0.4960,
    "XO": 0.0020,
    "XXX": 0.0020,
    "XXY": 0.0020,
    "XYY": 0.0020,
}
_XO_FETAL_COND_PRIOR_LOG_ODDS: Final[float] = math.log(0.80 / 0.20)
_FM_DIZYGOTIC_PRIOR: Final[float] = 1.0 / 150.0
_FM_PRIOR_LOG_ODDS: Final[float] = math.log(
    _FM_DIZYGOTIC_PRIOR / (1.0 - _FM_DIZYGOTIC_PRIOR)
)
_FM_U_MIN: Final[float] = 0.15
_FM_U_MAX: Final[float] = 0.85


@dataclass(frozen=True, slots=True)
class SCARayClassification:
    """4D erfc ray-marginalized Sex Chromosome Aneuploidy classification and fused FF."""

    call: SCACall
    posterior: float
    mahalanobis_d2: float
    posteriors: dict[SCACall, float]
    active_ff: float
    active_ff_source: ActiveFFSource
    active_ff_se: float = 0.05


@dataclass(frozen=True, slots=True)
class TwinClassification:
    """Two-fetus stoichiometry classification and reconciled fetal fraction estimates."""

    twin: TwinResult
    gestation: GestationType
    fetal_sexes: tuple[FetalSex, FetalSex] | None
    male_ff: float | None
    female_ff: float | None
    twin_confidence: float | None
    active_ff: float
    active_ff_se: float
    active_ff_source: ActiveFFSource


def _join_ff_sources(
    sources: Sequence[ActiveFFSource],
    fallback: ActiveFFSource = "FFA",
) -> ActiveFFSource:
    if len(sources) > 1:
        return "FUSED"
    return sources[0] if sources else fallback


def prepare_indirect_ff_channels(
    ffa: float | None,
    sigma_ffa: float,
    ffa_cal: tuple[float, float],
    ff_size: float | None,
    sigma_size: float,
    size_cal: tuple[float, float],
    *,
    ffa_raw_se: float | None = None,
    size_raw_se: float | None = None,
) -> tuple[
    list[tuple[float, float, float, float]],
    list[tuple[float, float]],
    list[ActiveFFSource],
    list[ActiveFFSource],
]:
    """Assemble active affine indirect FF channels and OOF-RMSE shrinkage predictions."""
    active_channels: list[tuple[float, float, float, float]] = []
    active_raw: list[tuple[float, float]] = []
    active_names: list[ActiveFFSource] = []
    raw_all: list[tuple[float, float]] = []
    raw_names: list[ActiveFFSource] = []
    specs: tuple[
        tuple[ActiveFFSource, float | None, float, tuple[float, float], float | None],
        ...,
    ] = (
        ("FFA", ffa, sigma_ffa, ffa_cal, ffa_raw_se),
        ("FF_SIZE", ff_size, sigma_size, size_cal, size_raw_se),
    )
    for src, val, sig, (a_raw, b_raw), raw_se in specs:
        if val is None or not math.isfinite(val):
            continue
        y_val = float(val)
        sig_ok = math.isfinite(sig) and float(sig) > 1e-9
        sig_val = max(float(sig), 1e-4) if sig_ok else math.nan
        se_raw = (
            float(raw_se)
            if (raw_se is not None and math.isfinite(raw_se) and raw_se > 1e-9)
            else sig_val
        )
        raw_all.append((y_val, se_raw))
        raw_names.append(src)
        a_val, b_val = float(a_raw), float(b_raw)
        if sig_ok and math.isfinite(a_val) and math.isfinite(b_val) and b_val > 1e-6:
            active_channels.append((y_val, a_val, b_val, sig_val))
            active_raw.append((y_val, se_raw))
            active_names.append(src)
    raw_shrink = active_raw if active_channels else raw_all
    return active_channels, raw_shrink, active_names, raw_names


def _log_normal_interval_prob(z_lo: float, z_hi: float) -> float:
    """Evaluate log(Phi(z_hi) - Phi(z_lo)) without float64 tail cancellation."""
    if z_hi <= z_lo:
        return -700.0
    if z_lo < 0.0 < z_hi:
        prob = 0.5 * float(
            scipy.special.erf(z_hi / math.sqrt(2.0))
            - scipy.special.erf(z_lo / math.sqrt(2.0))
        )
        return math.log(max(prob, 1e-300))
    a, b = (-z_hi, -z_lo) if z_lo >= 0.0 else (z_lo, z_hi)
    log_b = float(scipy.special.log_ndtr(b))
    log_a = float(scipy.special.log_ndtr(a))
    diff = log_a - log_b
    if diff < -40.0:
        return log_b
    return log_b + math.log(max(-math.expm1(min(diff, -1e-16)), 1e-300))


def fuse_active_fetal_fraction_student_t4(
    estimates: Sequence[float],
    standard_errors: Sequence[float],
    *,
    intercepts: Sequence[float] | None = None,
    slopes: Sequence[float] | None = None,
    df: float = 4.0,
    max_iter: int = 25,
    tol: float = 1e-4,
) -> tuple[float, float]:
    """Fuse multi-modal fetal fraction channels via affine Student-t4 IRLS."""
    est_seq = list(estimates)
    se_seq = list(standard_errors)
    n_in = len(est_seq)
    if len(se_seq) != n_in:
        raise ValueError("estimates and standard_errors must have equal length")
    int_seq = [0.0] * n_in if intercepts is None else list(intercepts)
    slope_seq = [1.0] * n_in if slopes is None else list(slopes)
    if len(int_seq) != n_in or len(slope_seq) != n_in:
        raise ValueError(
            "intercepts and slopes must match estimates length when provided"
        )

    valid = [
        (float(y), float(a), float(b), float(se))
        for y, a, b, se in zip(est_seq, int_seq, slope_seq, se_seq, strict=True)
        if math.isfinite(y)
        and math.isfinite(a)
        and math.isfinite(b)
        and b > 1e-6
        and math.isfinite(se)
        and se > 1e-9
    ]
    if not valid:
        return 0.0, 0.05

    y_arr = np.array([p[0] for p in valid], dtype=np.float64)
    a_arr = np.array([p[1] for p in valid], dtype=np.float64)
    b_arr = np.array([p[2] for p in valid], dtype=np.float64)
    se_arr = np.array([p[3] for p in valid], dtype=np.float64)
    nu = max(float(df), 1.0)
    nu_eff = (nu - 2.0) if nu > 2.0 else nu
    inv_var = 1.0 / np.square(se_arr)
    b_sq = np.square(b_arr)
    inv_var_b2 = inv_var * b_sq
    denom_init = float(np.sum(inv_var_b2))
    if denom_init <= 1e-12:
        return 0.0, 0.05

    current_f = float(
        np.clip(
            float(np.sum(inv_var * b_arr * (y_arr - a_arr))) / denom_init,
            0.0,
            0.60,
        )
    )
    for _ in range(max(1, max_iter)):
        r = y_arr - (a_arr + b_arr * current_f)
        w = inv_var / (1.0 + np.square(r / se_arr) / nu_eff)
        denom = float(np.sum(w * b_sq))
        if denom <= 1e-12:
            break
        next_f = float(
            np.clip(float(np.sum(w * b_arr * (y_arr - a_arr))) / denom, 0.0, 0.60)
        )
        if abs(next_f - current_f) < tol:
            current_f = next_f
            break
        current_f = next_f

    r_final = y_arr - (a_arr + b_arr * current_f)
    z2_nu = np.square(r_final / se_arr) / nu_eff
    w_final = inv_var / (1.0 + z2_nu)
    info_w = float(np.sum(w_final * b_sq))
    safe_info_w = max(info_w, 1e-12)
    k = len(valid)
    chi2_red = (
        float(np.sum(w_final * np.square(r_final))) / float(k - 1) if k > 1 else 1.0
    )
    var_birge = max(1.0, chi2_red) / safe_info_w
    obs_info_norm = float(np.sum(inv_var_b2 * (1.0 - z2_nu) / np.square(1.0 + z2_nu)))
    var_curv = 1.0 / max(obs_info_norm, 0.25 * safe_info_w)
    return float(current_f), float(math.sqrt(max(var_birge, var_curv, 1e-8)))


def fuse_indirect_fetal_fraction(
    channels: Sequence[tuple[float, float, float, float]],
    raw_shrink_preds: Sequence[tuple[float, float]] = (),
    *,
    info_floor: float = 156.25,
    df: float = 4.0,
) -> tuple[float, float]:
    """Fuse indirect affine FF channels with a smooth diffuse precision floor."""
    floor_val = max(float(info_floor), 1e-12)
    se_floor = 1.0 / math.sqrt(floor_val)

    valid_raw = [
        (float(np.clip(y_raw, 0.0, 0.60)), max(float(se_raw), 0.005))
        for y_raw, se_raw in raw_shrink_preds
        if math.isfinite(y_raw) and math.isfinite(se_raw) and se_raw > 1e-9
    ]
    if valid_raw:
        w_raw = [1.0 / (s * s) for _, s in valid_raw]
        sum_w = sum(w_raw)
        y_shrink = (
            sum(w * y for (y, _), w in zip(valid_raw, w_raw, strict=True)) / sum_w
        )
        se_shrink = 1.0 / math.sqrt(sum_w)
    else:
        y_shrink = 0.0
        se_shrink = se_floor

    active = [
        (float(y), float(a), float(b), float(se))
        for y, a, b, se in channels
        if math.isfinite(y)
        and math.isfinite(a)
        and math.isfinite(b)
        and b > 1e-6
        and math.isfinite(se)
        and se > 1e-9
    ]
    if not active or sum((b / se) ** 2 for _, _, b, se in active) <= 1e-12:
        return float(y_shrink), float(max(se_shrink, se_floor))

    f_mle, se_mle = fuse_active_fetal_fraction_student_t4(
        [c[0] for c in active],
        [c[3] for c in active],
        intercepts=[c[1] for c in active],
        slopes=[c[2] for c in active],
        df=df,
    )
    info_mle = 1.0 / max(se_mle * se_mle, 1e-8)
    if info_mle >= floor_val:
        return float(f_mle), float(se_mle)
    lam = info_mle / floor_val
    f_blend = float(np.clip(lam * f_mle + (1.0 - lam) * y_shrink, 0.0, 0.60))
    se_out = math.sqrt(lam / floor_val + (1.0 - lam) * max(se_shrink, se_floor) ** 2)
    return f_blend, float(se_out)


def _ray_log_marginal_1d(
    y_tilde: NDArray[np.float64],
    inv_var: NDArray[np.float64],
    log_det_sigma: float,
    d_k: NDArray[np.float64],
    *,
    f_max: float = 0.60,
) -> tuple[float, float]:
    """Evaluate exact 1D Gaussian ray log-marginal likelihood and bounded Mahalanobis d^2."""
    dim = int(y_tilde.size)
    y_norm_sq = float(np.sum(inv_var * np.square(y_tilde)))
    raw_vk = float(np.sum(inv_var * np.square(d_k)))
    if raw_vk <= 1e-18:
        d2_line = y_norm_sq
        d2_bounded = y_norm_sq
        log_integral = 0.0
    else:
        mk = float(np.sum(inv_var * d_k * y_tilde) / raw_vk)
        d2_line = max(0.0, y_norm_sq - raw_vk * (mk**2))
        f_star = min(max(mk, 0.0), f_max)
        d2_bounded = d2_line + raw_vk * ((mk - f_star) ** 2)
        sqrt_vk = math.sqrt(raw_vk)
        log_integral = (
            0.5 * (math.log(2.0 * math.pi) - math.log(raw_vk))
            - math.log(f_max)
            + _log_normal_interval_prob(-sqrt_vk * mk, sqrt_vk * (f_max - mk))
        )
    log_lik = (
        -0.5 * dim * math.log(2.0 * math.pi)
        - 0.5 * log_det_sigma
        - 0.5 * d2_line
        + log_integral
    )
    return float(log_lik), float(d2_bounded)


def _build_sca_whitener(
    sig: NDArray[np.float64],
    indices: list[int],
    corr_4x4: Sequence[Sequence[float]] | NDArray[np.floating] | None,
) -> tuple[Callable[[NDArray[np.float64]], NDArray[np.float64]], float]:
    """Return a vector whitening transform and log|Sigma| for active SCA channels."""
    if corr_4x4 is None or len(indices) < 2:
        return (
            lambda v: v / sig,
            float(np.sum(np.log(np.square(sig)))),
        )
    c_mat = np.asarray(corr_4x4, dtype=np.float64)
    if c_mat.shape != (4, 4) or not np.all(np.isfinite(c_mat)):
        raise ValueError("corr_4x4 must be a finite 4x4 correlation matrix")
    c_sym = 0.5 * (c_mat + c_mat.T)
    np.fill_diagonal(c_sym, 1.0)
    try:
        np.linalg.cholesky(c_sym)
    except np.linalg.LinAlgError as err:
        raise ValueError("corr_4x4 must be strictly positive definite") from err
    r_act = c_sym[np.ix_(indices, indices)]
    sigma_mat = np.outer(sig, sig) * r_act
    chol = np.linalg.cholesky(sigma_mat)
    log_det = 2.0 * float(np.sum(np.log(np.diag(chol))))
    return (
        lambda v: np.asarray(
            scipy.linalg.solve_triangular(chol, v, lower=True), dtype=np.float64
        ),
        log_det,
    )


def classify_sca_ray_4d(
    delta_x: float,
    sigma_x: float,
    ffy: float | None,
    sigma_ffy: float,
    ffa: float | None,
    sigma_ffa: float,
    ff_size: float | None = None,
    sigma_size: float = 0.018,
    *,
    ffa_cal: tuple[float, float] = (0.0, 1.0),
    size_cal: tuple[float, float] = (0.0, 1.0),
    ffa_raw_se: float | None = None,
    size_raw_se: float | None = None,
    chrx_dm_log_bf: float | None = None,
    clinical_priors: Mapping[str, float] | None = None,
    corr_4x4: Sequence[Sequence[float]] | NDArray[np.floating] | None = None,
) -> SCARayClassification:
    """Classify Sex Chromosome Aneuploidies via affine 4D erfc ray marginalization."""
    a_ffa, b_ffa = float(ffa_cal[0]), float(ffa_cal[1])
    a_size, b_size = float(size_cal[0]), float(size_cal[1])
    _, raw_shrink_preds, indirect_names, raw_names = prepare_indirect_ff_channels(
        ffa,
        sigma_ffa,
        ffa_cal,
        ff_size,
        sigma_size,
        size_cal,
        ffa_raw_se=ffa_raw_se,
        size_raw_se=size_raw_se,
    )
    ffa_active = "FFA" in indirect_names
    size_active = "FF_SIZE" in indirect_names
    has_sample_auto = bool(indirect_names)

    sig_x = max(float(sigma_x), 1e-4)
    sig_y = max(float(sigma_ffy), 1e-4)
    sig_a = max(float(sigma_ffa), 1e-4)
    sig_s = max(float(sigma_size), 1e-4)

    cands: list[tuple[int, float | None, float, float, float]] = [
        (0, delta_x, sig_x, 0.0, 1.0),
        (1, ffy, sig_y, 0.0, 1.0),
        (2, ffa if ffa_active else None, sig_a, a_ffa, b_ffa),
        (3, ff_size if size_active else None, sig_s, a_size, b_size),
    ]
    active = [
        (idx, float(val), se, intercept, slope)
        for idx, val, se, intercept, slope in cands
        if val is not None and math.isfinite(val) and math.isfinite(se) and se > 1e-9
    ]
    if not active:
        empty_post: dict[SCACall, float] = dict.fromkeys(_SCA_RAY_DIRECTIONS, 0.0)
        empty_post["DISCORDANT_MIXED"] = 1.0
        return SCARayClassification(
            call="DISCORDANT_MIXED",
            posterior=1.0,
            mahalanobis_d2=0.0,
            posteriors=empty_post,
            active_ff=0.0,
            active_ff_source="FFA",
            active_ff_se=0.05,
        )

    indices = [a[0] for a in active]
    y_tilde = np.array([a[1] - a[3] for a in active], dtype=np.float64)
    sig = np.array([a[2] for a in active], dtype=np.float64)
    slopes_act = np.array([a[4] for a in active], dtype=np.float64)
    dim = len(indices)

    whiten, log_det_sigma = _build_sca_whitener(sig, indices, corr_4x4)
    y_white = whiten(y_tilde)
    ones_dim = np.ones(dim, dtype=np.float64)

    log_joints: dict[SCACall, float] = {}
    d2_dict: dict[SCACall, float] = {}
    for k, direction in _SCA_RAY_DIRECTIONS.items():
        d_k = np.array([direction[i] for i in indices], dtype=np.float64) * slopes_act
        log_lik, d2_bounded = _ray_log_marginal_1d(
            y_white, ones_dim, log_det_sigma, whiten(d_k), f_max=0.60
        )
        d2_dict[k] = d2_bounded
        prior_val = (
            float(clinical_priors.get(k, 1e-9))
            if clinical_priors is not None
            else _SCA_DEFAULT_PRIORS[k]
        )
        log_joints[k] = log_lik + math.log(max(prior_val, _MIN_SCA_PRIOR))

    max_log = max(log_joints.values())
    unnorm = {k: math.exp(v - max_log) for k, v in log_joints.items()}
    sum_unnorm = sum(unnorm.values())
    posteriors: dict[SCACall, float] = {k: unnorm[k] / sum_unnorm for k in unnorm}

    best_k = max(posteriors, key=lambda k: posteriors[k])
    best_d2 = float(d2_dict[best_k])

    eff_dim = dim
    if 1 in indices and ffy == 0.0 and _SCA_RAY_DIRECTIONS[best_k][1] == 0.0:
        eff_dim -= 1
    deg_f = max(eff_dim - 1, 1)
    chi2_crit = float(scipy.stats.chi2.ppf(0.999, df=deg_f))
    off_ray = best_d2 > chi2_crit

    call: SCACall
    if off_ray:
        call = "DISCORDANT_MIXED"
        p_mixed = float(min(1.0, scipy.stats.chi2.cdf(best_d2, df=deg_f)))
        scale_rem = 1.0 - p_mixed
        for ray_k in list(posteriors.keys()):
            posteriors[ray_k] *= scale_rem
        posteriors["DISCORDANT_MIXED"] = p_mixed
    elif (
        best_k == "XO"
        and has_sample_auto
        and chrx_dm_log_bf is not None
        and math.isfinite(float(chrx_dm_log_bf))
    ):
        p_xo_total = posteriors["XO"]
        p_fetal_cond = float(
            scipy.special.expit(float(chrx_dm_log_bf) + _XO_FETAL_COND_PRIOR_LOG_ODDS)
        )
        posteriors["XO"] = p_xo_total * p_fetal_cond
        posteriors["DISCORDANT_MIXED"] = p_xo_total * (1.0 - p_fetal_cond)
        call = "XO" if p_fetal_cond >= 0.50 else "DISCORDANT_MIXED"
    else:
        call = best_k
        posteriors["DISCORDANT_MIXED"] = 0.0

    ref_dir = (
        _SCA_RAY_DIRECTIONS["XX"]
        if call == "DISCORDANT_MIXED"
        else _SCA_RAY_DIRECTIONS[call]
    )

    channel_names: tuple[ActiveFFSource, ...] = ("FFX", "FFY", "FFA", "FF_SIZE")
    oriented_channels: list[tuple[float, float, float, float]] = []
    source_names: list[ActiveFFSource] = []
    has_direct = False
    for idx, y_i, se_i, c_i, b_i in active:
        d_eff = ref_dir[idx] * b_i
        if abs(d_eff) <= 1e-6:
            continue
        sgn = math.copysign(1.0, d_eff)
        oriented_channels.append((sgn * y_i, sgn * c_i, abs(d_eff), se_i))
        src_name = channel_names[idx]
        source_names.append(src_name)
        if idx in (0, 1):
            has_direct = True

    if has_direct:
        act_ff, act_se = fuse_active_fetal_fraction_student_t4(
            [c[0] for c in oriented_channels],
            [c[3] for c in oriented_channels],
            intercepts=[c[1] for c in oriented_channels],
            slopes=[c[2] for c in oriented_channels],
        )
        act_source: ActiveFFSource = _join_ff_sources(source_names)
    else:
        act_ff, act_se = fuse_indirect_fetal_fraction(
            oriented_channels, raw_shrink_preds
        )
        act_source = _join_ff_sources(source_names or raw_names)

    return SCARayClassification(
        call=call,
        posterior=float(posteriors[call]),
        mahalanobis_d2=best_d2,
        posteriors=posteriors,
        active_ff=act_ff,
        active_ff_source=act_source,
        active_ff_se=act_se,
    )


def _truncated_normal_lower_mean(mu: float, sigma: float, lower: float) -> float:
    """Compute E[X | X >= lower] for X ~ N(mu, sigma^2) without tail overflow."""
    if sigma <= 1e-9:
        return max(mu, lower)
    alpha = (lower - mu) / sigma
    if alpha > 6.0:
        inv_mills = alpha + 1.0 / alpha - 2.0 / (alpha * alpha * alpha)
    else:
        log_phi = -0.5 * (alpha * alpha + math.log(2.0 * math.pi))
        log_sf = float(scipy.special.log_ndtr(-alpha))
        inv_mills = math.exp(log_phi - log_sf)
    return max(lower, mu + sigma * inv_mills)


def classify_twin_pregnancy(
    fetal_sex: FetalSex,
    chry_score: float,
    yfrac_threshold: float,
    ffy: float | None,
    sigma_ffy: float,
    delta_x: float,
    sigma_x: float,
    ffa: float | None,
    sigma_ffa: float,
    ff_size: float | None,
    sigma_size: float,
    active_ff: float,
    active_ff_se: float,
    active_ff_source: ActiveFFSource,
    *,
    twins: bool = False,
    ffa_cal: tuple[float, float] = (0.0, 1.0),
    size_cal: tuple[float, float] = (0.0, 1.0),
    ffa_raw_se: float | None = None,
    size_raw_se: float | None = None,
) -> TwinClassification:
    """Classify twin gestation and fetal sex pair (FF, FM, MM) via GL16 stoichiometry."""
    auto_channels, raw_shrink, auto_srcs, _ = prepare_indirect_ff_channels(
        ffa,
        sigma_ffa,
        ffa_cal,
        ff_size,
        sigma_size,
        size_cal,
        ffa_raw_se=ffa_raw_se,
        size_raw_se=size_raw_se,
    )
    has_sample_auto = bool(auto_channels)
    if has_sample_auto or (fetal_sex == "F" and raw_shrink):
        f_auto, raw_sigma_auto = fuse_indirect_fetal_fraction(auto_channels, raw_shrink)
        sigma_auto = max(float(raw_sigma_auto), 0.005)
    else:
        f_auto = max(0.0, float(active_ff))
        sigma_auto = max(float(active_ff_se), 0.005)

    out_act_ff = float(active_ff)
    out_se = float(active_ff_se)
    out_src: ActiveFFSource = active_ff_source
    is_twin = bool(twins)

    if fetal_sex == "F":
        sig_y = max(float(sigma_ffy), 0.005)
        sig_x = max(float(sigma_x), 0.005)
        sig_a = sigma_auto if has_sample_auto else max(sigma_auto, 0.02)
        f_tot = f_auto if has_sample_auto else max(out_act_ff, 0.04)
        sig_tot = math.hypot(sig_y, sig_a)
        y_ratio = (
            float(np.clip(float(chry_score) / float(yfrac_threshold), 0.0, 1.0))
            if float(yfrac_threshold) > 0.0
            else 0.0
        )
        hat_fy_ub = 2.0 * sig_y * y_ratio
        y_margin = max(0.0, float(yfrac_threshold) - float(chry_score)) / max(
            0.25 * float(yfrac_threshold), 1e-6
        )
        p_y_male = 0.50 * math.exp(-y_margin)

        def _male_frac_lp(ratio: float) -> float:
            fm = ratio * f_tot
            return float(
                scipy.stats.norm.logpdf(
                    max(0.0, fm - hat_fy_ub), loc=0.0, scale=sig_tot
                )
                + scipy.stats.norm.logpdf(
                    float(delta_x) + 0.5 * fm,
                    loc=0.0,
                    scale=math.hypot(sig_x, 0.5 * ratio * sig_a),
                )
            )

        lp_ff = math.log(max(1.0 - p_y_male, 1e-12)) + _male_frac_lp(0.0)
        lp_mm = math.log(max(0.45 * p_y_male, 1e-12)) + _male_frac_lp(1.0)
        fm_ratios = (0.15, 0.30, 0.50, 0.70, 0.85)
        raw_fm_w = np.array(
            [
                0.75 * scipy.stats.norm.pdf(r, loc=0.50, scale=0.12) + 0.25 / 0.70
                for r in fm_ratios
            ],
            dtype=np.float64,
        )
        raw_fm_w /= float(np.sum(raw_fm_w))
        lp_fm = math.log(max(0.55 * p_y_male, 1e-12)) + float(
            scipy.special.logsumexp(
                [
                    math.log(max(float(w_r), 1e-12)) + _male_frac_lp(r)
                    for r, w_r in zip(fm_ratios, raw_fm_w, strict=True)
                ]
            )
        )
        lps = np.array([lp_ff, lp_fm, lp_mm], dtype=np.float64)
        p_ff = float(
            np.clip(math.exp(lp_ff - float(scipy.special.logsumexp(lps))), 0.50, 0.9999)
        )
        rem = 1.0 - p_ff
        fm_share = float(scipy.special.expit(lp_fm - lp_mm))
        posteriors: dict[TwinSexPair, float] = {
            "FF": p_ff,
            "FM": rem * fm_share,
            "MM": rem * (1.0 - fm_share),
        }
        twin_prob = 1.0 if is_twin else 1e-4
        conf = p_ff
        call: TwinSexPair = "FF"
        sexes: tuple[FetalSex, FetalSex] = ("F", "F")
        m_ff, f_ff = 0.0, out_act_ff
        has_sex_split = True
    else:
        has_ffy = ffy is not None and math.isfinite(ffy)
        sig_x = max(float(sigma_x), 0.005)
        has_x_male = (not has_ffy) and (float(delta_x) < -1.5 * sig_x)
        has_male_meas = bool(has_ffy or has_x_male)
        if has_ffy and ffy is not None:
            hat_fy = max(0.0, float(ffy))
            sig_y = max(float(sigma_ffy), 0.005)
        elif has_x_male:
            hat_fy = max(0.0, -2.0 * float(delta_x))
            sig_y = 2.0 * sig_x
        else:
            hat_fy = out_act_ff
            sig_y = max(float(sigma_ffy), 0.005)
        if auto_channels:
            f_lik_raw, se_lik_raw = fuse_active_fetal_fraction_student_t4(
                [c[0] for c in auto_channels],
                [c[3] for c in auto_channels],
                intercepts=[c[1] for c in auto_channels],
                slopes=[c[2] for c in auto_channels],
            )
            f_lik = max(0.0, float(f_lik_raw))
            sig_lik = max(float(se_lik_raw), 0.005)
        else:
            f_lik = f_auto
            sig_lik = sigma_auto
        z_x_fm = (float(delta_x) + 0.5 * hat_fy) / math.hypot(sig_x, 0.5 * sig_y)
        x_concordant = bool(
            abs(z_x_fm) <= 3.5 and float(delta_x) <= -0.15 * hat_fy + 2.0 * sig_x
        )

        if auto_channels:
            ys = np.array([c[0] for c in auto_channels], dtype=np.float64)[:, None]
            a_s = np.array([c[1] for c in auto_channels], dtype=np.float64)[:, None]
            b_s = np.array([c[2] for c in auto_channels], dtype=np.float64)[:, None]
            d_s = np.array([c[3] * c[3] for c in auto_channels], dtype=np.float64)[
                :, None
            ]
            b_over_d = b_s / d_s
            q_s = float(np.sum(b_s * b_over_d))
            log_d_sum = float(np.sum(np.log(d_s)))
            const_2pi = len(auto_channels) * math.log(2.0 * math.pi)

            def _eval_forward_ll(u_nodes: NDArray[np.float64]) -> NDArray[np.float64]:
                f_tot_u = hat_fy / u_nodes
                var_ftot_u = np.square(sig_y / u_nodes)
                resid = ys - (a_s + b_s * f_tot_u[None, :])
                shared_term = (
                    var_ftot_u
                    * np.square(np.sum(b_over_d * resid, axis=0))
                    / (1.0 + var_ftot_u * q_s)
                )
                quad = np.sum(np.square(resid) / d_s, axis=0) - shared_term
                logdet = log_d_sum + np.log1p(var_ftot_u * q_s)
                return -0.5 * (const_2pi + logdet + quad)

            ll_mm = float(_eval_forward_ll(np.array([1.0], dtype=np.float64))[0])
            u_star = min(max(hat_fy / max(f_lik, 1e-6), _FM_U_MIN), _FM_U_MAX)
            raw_sig_u = math.sqrt(sig_y * sig_y + (u_star * sig_lik) ** 2) / max(
                f_lik, 1e-6
            )
            sig_u = min(raw_sig_u, _FM_U_MAX - _FM_U_MIN)
            ll_fm, _, _ = integrate_bounded_loglik_gl16(
                _eval_forward_ll,
                _FM_U_MIN,
                _FM_U_MAX,
                mode_hint=u_star,
                peak_half_width=max(8.0 * sig_u, 1e-3),
            )
        else:
            ll_mm, ll_fm = 0.0, 0.0

        d_ll = ll_fm - ll_mm
        if has_male_meas and (is_twin or x_concordant):
            if not has_sample_auto:
                p_fm_cond = 0.49
            else:
                p_fm_cond = float(scipy.special.expit(d_ll))
        elif not has_male_meas:
            p_fm_cond = 0.49
        else:
            p_fm_cond = 0.0
        p_ff = 1e-4
        posteriors = {
            "FF": p_ff,
            "FM": (1.0 - p_ff) * p_fm_cond,
            "MM": (1.0 - p_ff) * (1.0 - p_fm_cond),
        }
        call = "FM" if p_fm_cond > 0.50 else "MM"
        sexes = ("F", "M") if call == "FM" else ("M", "M")

        p_fm_auto = (
            float(scipy.special.expit(d_ll + _FM_PRIOR_LOG_ODDS))
            if (
                has_sample_auto
                and has_male_meas
                and x_concordant
                and _FM_U_MIN * f_lik <= hat_fy < f_lik
            )
            else 0.0
        )
        twin_prob = 1.0 if is_twin else float(np.clip(p_fm_auto, 1e-4, 0.999))
        has_sex_split = has_male_meas

        if call == "FM":
            m_ff = min(hat_fy, _MAX_TOTAL_FF)
            if is_twin:
                out_act_ff = float(
                    np.clip(
                        _truncated_normal_lower_mean(f_auto, sigma_auto, m_ff),
                        m_ff,
                        _MAX_TOTAL_FF,
                    )
                )
                out_se = sigma_auto
                out_src = _join_ff_sources(auto_srcs, fallback=active_ff_source)
            f_ff = max(0.0, (out_act_ff if is_twin else max(f_auto, f_lik)) - m_ff)
            conf = (
                float(np.clip(posteriors["FM"], 0.50, 0.999))
                if is_twin
                else float(posteriors["FM"])
            )
        else:
            m_ff, f_ff = out_act_ff, 0.0
            conf = (
                float(np.clip(posteriors["MM"], 0.50, 0.999))
                if is_twin
                else float(posteriors["MM"])
            )

    twin_res = TwinResult(
        call=call,
        fetal_sexes=sexes,
        is_twin=is_twin,
        twin_probability=twin_prob,
        confidence=conf,
        posteriors=posteriors,
        male_ff=m_ff,
        female_ff=f_ff,
    )
    return TwinClassification(
        twin=twin_res,
        gestation="twin" if is_twin else "singleton",
        fetal_sexes=sexes if is_twin else None,
        male_ff=m_ff if (is_twin and has_sex_split) else None,
        female_ff=f_ff if (is_twin and has_sex_split) else None,
        twin_confidence=conf if is_twin else None,
        active_ff=out_act_ff,
        active_ff_se=out_se,
        active_ff_source=out_src,
    )
