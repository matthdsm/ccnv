"""Normalized 4D SCA ray classifier, Student-t4 FF fusion, and GL16 twin stoichiometry."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np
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
    "SCARayClassification",
    "TwinClassification",
    "classify_sca_ray_4d",
    "classify_twin_pregnancy",
    "fuse_active_fetal_fraction_student_t4",
]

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
    df: float = 4.0,
    max_iter: int = 25,
    tol: float = 1e-4,
) -> tuple[float, float]:
    """Fuse multi-modal fetal fraction estimates via Student-t4 IRLS."""
    valid_pairs = [
        (float(est), float(se))
        for est, se in zip(estimates, standard_errors, strict=True)
        if est is not None and math.isfinite(est) and math.isfinite(se) and se > 1e-9
    ]
    if not valid_pairs:
        return 0.0, 0.05
    if len(valid_pairs) == 1:
        est, se = valid_pairs[0]
        return max(0.0, est), se

    est_arr = np.array([p[0] for p in valid_pairs], dtype=np.float64)
    se_arr = np.array([p[1] for p in valid_pairs], dtype=np.float64)
    nu = max(float(df), 1.0)
    inv_var = 1.0 / np.square(se_arr)

    current_f = float(np.sum(inv_var * est_arr) / np.sum(inv_var))

    for _ in range(max(1, max_iter)):
        r = est_arr - current_f
        w = inv_var / (1.0 + np.square(r / se_arr) / nu)
        sum_w = float(np.sum(w))
        if sum_w <= 1e-12:
            break
        next_f = float(np.sum(w * est_arr) / sum_w)
        if abs(next_f - current_f) < tol:
            current_f = next_f
            break
        current_f = next_f

    r_final = est_arr - current_f
    z2_nu = np.square(r_final / se_arr) / nu
    w_final = inv_var / (1.0 + z2_nu)
    sum_w_final = float(np.sum(w_final))
    se_w = 1.0 / math.sqrt(max(sum_w_final, 1e-12))
    chi2_w = float(np.sum(w_final * np.square(r_final)))
    birge = max(1.0, math.sqrt(chi2_w / max(len(valid_pairs) - 1, 1)))
    se_birge = birge * se_w
    obs_info = ((nu + 1.0) / nu) * float(
        np.sum(inv_var * (1.0 - z2_nu) / np.square(1.0 + z2_nu))
    )
    se_curv = 1.0 / math.sqrt(obs_info) if obs_info > 0.25 * sum_w_final else se_birge
    final_se = max(se_birge, se_curv)
    return max(0.0, current_f), max(final_se, 1e-4)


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
    chrx_dm_log_bf: float | None = None,
    clinical_priors: Mapping[str, float] | None = None,
) -> SCARayClassification:
    """Classify Sex Chromosome Aneuploidies via normalized 4D erfc ray marginalization."""
    cands: list[tuple[int, float | None, float]] = [
        (0, delta_x, max(float(sigma_x), 1e-4)),
        (1, ffy, max(float(sigma_ffy), 1e-4)),
        (2, ffa, max(float(sigma_ffa), 1e-4)),
        (3, ff_size, max(float(sigma_size), 1e-4)),
    ]
    active = [
        (idx, float(val), se)
        for idx, val, se in cands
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
    y = np.array([a[1] for a in active], dtype=np.float64)
    sig = np.array([a[2] for a in active], dtype=np.float64)
    dim = len(indices)

    inv_var = 1.0 / np.square(sig)
    log_det_sigma = float(np.sum(np.log(np.square(sig))))
    y_norm_sq = float(np.sum(inv_var * np.square(y)))

    log_joints: dict[SCACall, float] = {}
    d2_dict: dict[SCACall, float] = {}
    f_max = 0.60
    log_f_max = math.log(f_max)

    for k, direction in _SCA_RAY_DIRECTIONS.items():
        ak = np.array([direction[i] for i in indices], dtype=np.float64)
        raw_vk = float(np.sum(inv_var * np.square(ak)))
        if raw_vk <= 1e-18:
            d2_line = y_norm_sq
            d2_dict[k] = y_norm_sq
            log_integral = 0.0
        else:
            mk = float(np.sum(inv_var * ak * y) / raw_vk)
            d2_line = max(0.0, y_norm_sq - raw_vk * (mk**2))
            f_star = min(max(mk, 0.0), f_max)
            d2_dict[k] = d2_line + raw_vk * ((mk - f_star) ** 2)
            sqrt_vk = math.sqrt(raw_vk)
            z_lo = -sqrt_vk * mk
            z_hi = sqrt_vk * (f_max - mk)
            log_integral = (
                0.5 * (math.log(2.0 * math.pi) - math.log(raw_vk))
                - log_f_max
                + _log_normal_interval_prob(z_lo, z_hi)
            )
        log_lik = (
            -0.5 * dim * math.log(2.0 * math.pi)
            - 0.5 * log_det_sigma
            - 0.5 * d2_line
            + log_integral
        )
        prior_val = (
            float(clinical_priors.get(k, 1e-9))
            if clinical_priors is not None
            else _SCA_DEFAULT_PRIORS[k]
        )
        log_joints[k] = log_lik + math.log(max(prior_val, 1e-12))

    max_log = max(log_joints.values())
    unnorm = {k: math.exp(v - max_log) for k, v in log_joints.items()}
    sum_unnorm = sum(unnorm.values())
    posteriors: dict[SCACall, float] = {k: unnorm[k] / sum_unnorm for k in unnorm}

    best_k = max(posteriors, key=lambda k: posteriors[k])
    best_d2 = float(d2_dict[best_k])

    eff_dim = dim
    if (
        1 in indices
        and ffy is not None
        and float(ffy) == 0.0
        and _SCA_RAY_DIRECTIONS[best_k][1] == 0.0
    ):
        eff_dim -= 1
    deg_f = max(eff_dim - 1, 1)
    chi2_crit = float(scipy.stats.chi2.ppf(0.999, df=deg_f))
    off_ray = best_d2 > chi2_crit

    call: SCACall
    if off_ray:
        call = "DISCORDANT_MIXED"
        p_mixed = float(np.clip(scipy.stats.chi2.cdf(best_d2, df=deg_f), 0.51, 1.0))
        scale_rem = 1.0 - p_mixed
        for ray_k in list(posteriors.keys()):
            posteriors[ray_k] *= scale_rem
        posteriors["DISCORDANT_MIXED"] = p_mixed
    elif (
        best_k == "XO"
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

    ref_dir = _SCA_RAY_DIRECTIONS[best_k]
    ff_cands: list[float] = []
    se_cands: list[float] = []
    source_names: list[ActiveFFSource] = []

    if call != "DISCORDANT_MIXED":
        if ref_dir[1] > 0.0 and ffy is not None and math.isfinite(ffy):
            ff_cands.append(max(0.0, float(ffy) / ref_dir[1]))
            se_cands.append(max(float(sigma_ffy), 1e-4) / ref_dir[1])
            source_names.append("FFY")
        if abs(ref_dir[0]) > 1e-6 and math.isfinite(delta_x):
            ff_cands.append(max(0.0, float(delta_x) / ref_dir[0]))
            se_cands.append(max(float(sigma_x), 1e-4) / abs(ref_dir[0]))
            source_names.append("FFX")
    if ffa is not None and math.isfinite(ffa):
        ff_cands.append(max(0.0, float(ffa)))
        se_cands.append(max(float(sigma_ffa), 1e-4))
        source_names.append("FFA")
    if ff_size is not None and math.isfinite(ff_size):
        ff_cands.append(max(0.0, float(ff_size)))
        se_cands.append(max(float(sigma_size), 1e-4))
        source_names.append("FF_SIZE")

    act_ff, act_se = fuse_active_fetal_fraction_student_t4(ff_cands, se_cands)
    act_source: ActiveFFSource = (
        "FUSED"
        if len(source_names) > 1
        else (source_names[0] if source_names else "FFA")
    )

    return SCARayClassification(
        call=call,
        posterior=float(posteriors[call]),
        mahalanobis_d2=best_d2,
        posteriors=posteriors,
        active_ff=act_ff,
        active_ff_source=act_source,
        active_ff_se=act_se,
    )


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
    olm_norm: float = 1.0,
) -> TwinClassification:
    """Classify twin gestation and fetal sex pair (FF, FM, MM) via GL16 stoichiometry."""
    has_size = ff_size is not None and math.isfinite(ff_size)
    has_ffa = ffa is not None and math.isfinite(ffa)
    has_sample_auto = bool(has_size or (has_ffa and olm_norm >= 0.10))
    auto_ests: list[float] = []
    auto_ses: list[float] = []
    auto_srcs: list[ActiveFFSource] = []
    if (
        has_ffa
        and ffa is not None
        and (olm_norm >= 0.10 or (fetal_sex == "F" and not has_size))
    ):
        auto_ests.append(max(0.0, float(ffa)))
        auto_ses.append(max(float(sigma_ffa), 1e-4))
        auto_srcs.append("FFA")
    if has_size and ff_size is not None:
        auto_ests.append(max(0.0, float(ff_size)))
        auto_ses.append(max(float(sigma_size), 1e-4))
        auto_srcs.append("FF_SIZE")
    if auto_ests:
        f_auto, raw_sigma_auto = fuse_active_fetal_fraction_student_t4(
            auto_ests, auto_ses
        )
    else:
        f_auto = max(0.0, float(active_ff))
        raw_sigma_auto = max(float(active_ff_se), 0.005)
    sigma_auto = max(float(raw_sigma_auto), 0.005)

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
        sig_tot = math.hypot(sig_y, sigma_auto)
        z_x_fm = (float(delta_x) + 0.5 * hat_fy) / math.hypot(sig_x, 0.5 * sig_y)
        x_concordant = bool(
            abs(z_x_fm) <= 3.5 and float(delta_x) <= -0.15 * hat_fy + 2.0 * sig_x
        )

        ll_mm = float(scipy.stats.norm.logpdf(hat_fy - f_auto, loc=0.0, scale=sig_tot))

        def _eval_fm_ll(u_nodes: NDArray[np.float64]) -> NDArray[np.float64]:
            var_u = sig_y * sig_y + np.square(u_nodes) * (sigma_auto * sigma_auto)
            resid_u = hat_fy - u_nodes * f_auto
            return np.asarray(
                -0.5 * (np.log(2.0 * math.pi * var_u) + np.square(resid_u) / var_u),
                dtype=np.float64,
            )

        u_star = min(max(hat_fy / max(f_auto, 1e-6), _FM_U_MIN), _FM_U_MAX)
        sig_u = math.sqrt(sig_y * sig_y + (u_star * sigma_auto) ** 2) / max(
            f_auto, 1e-6
        )
        ll_fm, _, _ = integrate_bounded_loglik_gl16(
            _eval_fm_ll,
            _FM_U_MIN,
            _FM_U_MAX,
            mode_hint=u_star,
            peak_half_width=max(8.0 * sig_u, 1e-3),
        )

        if has_male_meas and (is_twin or x_concordant):
            p_fm_cond = float(
                scipy.special.expit(ll_fm - ll_mm + math.log(0.55 / 0.45))
            )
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
        call = "FM" if p_fm_cond >= 0.50 else "MM"
        sexes = ("F", "M") if call == "FM" else ("M", "M")

        p_fm_auto = (
            float(scipy.special.expit(ll_fm - ll_mm + _FM_PRIOR_LOG_ODDS))
            if (
                has_male_meas and x_concordant and _FM_U_MIN * f_auto <= hat_fy < f_auto
            )
            else 0.0
        )
        twin_prob = 1.0 if is_twin else float(np.clip(p_fm_auto, 1e-4, 0.999))
        has_sex_split = has_male_meas

        if call == "FM":
            if is_twin:
                out_act_ff = max(f_auto, hat_fy + 0.02)
                out_se = sigma_auto
                out_src = (
                    "FUSED"
                    if len(auto_srcs) > 1
                    else (auto_srcs[0] if auto_srcs else active_ff_source)
                )
            m_ff = hat_fy
            f_ff = max(0.0, (out_act_ff if is_twin else f_auto) - hat_fy)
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
