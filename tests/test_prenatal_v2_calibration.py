"""Deterministic synthetic v2.0.0 prenatal calibration & clinical safety suite."""

from __future__ import annotations

import math
import unittest
from dataclasses import replace
from pathlib import Path
from typing import Literal

import numpy as np
from helpers import make_prenatal_metadata, make_sample_table
from numpy.typing import NDArray
from scipy.stats import norm

from ccnv._core import FRAG_BAND_EDGES
from ccnv.features.cohort_prenatal import calibrate_prenatal_dm_from_samples
from ccnv.features.fragmentomics import fit_cohort_fragmentomics_model
from ccnv.features.prenatal import fit_prenatal_models, predict_prenatal
from ccnv.features.prenatal_origin import (
    BandPrefixSums,
    annotate_prenatal_origin_and_lod,
    annotate_sample_prenatal_segments,
    classify_segment_origin_5state,
)
from ccnv.models import (
    BRANCH_AUTOSOMAL,
    BRANCH_FEMALE_SEX,
    NUM_MOTIF_GROUPS,
    BinResult,
    BranchFitArrays,
    FetalFractionResult,
    FragmentomicsMetadata,
    SampleBuffers,
    SampleMetadata,
    SamplesheetEntry,
    SCAResult,
    SegmentResult,
    assemble_reference_table,
)
from ccnv.stats.fragmentomics import (
    FRAG_MAX_LEN,
    FRAG_MIN_LEN,
    FRAG_NUM_BINS,
    align_histogram,
    estimate_dm_concentration_mom,
    predict_ff_fragmentomics,
)
from ccnv.stats.prenatal_sca import classify_sca_ray_4d, classify_twin_pregnancy

_SEED = 42


def _canonical_571_densities() -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    x = np.arange(FRAG_MIN_LEN, FRAG_MAX_LEN + 1, dtype=np.float64)
    p_f = norm.pdf(x, loc=143.0, scale=10.0)
    p_f[x < 155] *= 1.0 + 0.12 * np.cos(2.0 * np.pi * (x[x < 155] - 143.0) / 10.4)
    p_f = np.maximum(p_f, 1e-12)
    p_m = np.maximum(norm.pdf(x, loc=166.0, scale=12.0), 1e-12)
    return p_f / float(np.sum(p_f)), p_m / float(np.sum(p_m))


def _to_24(p_571: NDArray[np.float64]) -> NDArray[np.float64]:
    edges = np.asarray(FRAG_BAND_EDGES, dtype=np.int64) - FRAG_MIN_LEN
    p_24 = np.clip(np.add.reduceat(p_571[: int(edges[-1])], edges[:-1]), 1e-8, None)
    return p_24.astype(np.float64) / float(np.sum(p_24))


def _motifs_8() -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    mf = np.array([0.34, 0.14, 0.10, 0.16, 0.06, 0.06, 0.07, 0.07], dtype=np.float64)
    mm = np.array([0.08, 0.12, 0.12, 0.06, 0.17, 0.15, 0.15, 0.15], dtype=np.float64)
    return mf / float(np.sum(mf)), mm / float(np.sum(mm))


def _mix(
    n: float, phi: float, pf: NDArray[np.float64], pm: NDArray[np.float64]
) -> NDArray[np.uint32]:
    return np.round(n * (phi * pf + (1.0 - phi) * pm)).astype(np.uint32)


def _seg(
    c: str,
    s: int,
    e: int,
    r: float,
    z: float,
    call: Literal["gain", "loss"] | None,
    w: float = 500.0,
    n: int = 400,
) -> SegmentResult:
    return SegmentResult(c, s, e, r, z, w, n, call)


def _grid(clens: dict[str, int], b: int) -> tuple[list[str], list[int], list[int]]:
    cs: list[str] = []
    ss: list[int] = []
    es: list[int] = []
    for cname, clen in clens.items():
        s = np.arange(0, clen, b, dtype=np.int64)
        cs.extend([cname] * s.size)
        ss.extend(s.tolist())
        es.extend((s + b).tolist())
    return cs, ss, es


def _branch(
    name: str,
    c_arr: NDArray[np.object_],
    s_arr: NDArray[np.int64],
    e_arr: NDArray[np.int64],
    mask: NDArray[np.bool_],
    *,
    pm_val: float = 1.0,
    gc: NDArray[np.float32] | None = None,
    mapp: NDArray[np.float32] | None = None,
    gc_q: NDArray[np.float32] | None = None,
) -> BranchFitArrays:
    n = int(np.count_nonzero(mask))
    return BranchFitArrays(
        name,
        tuple(c_arr[mask].tolist()),
        s_arr[mask],
        e_arr[mask],
        np.zeros(n, dtype=np.bool_),
        pca_mean=np.full(n, pm_val, dtype=np.float64),
        gc=None if gc is None else gc[mask],
        mappability=None if mapp is None else mapp[mask],
        gc_quantiles=None if gc_q is None else gc_q[mask],
    )


def _bufs(
    clens: dict[str, int],
    bin_size: int,
    counts: NDArray[np.uint32],
    *,
    paired: bool = True,
    bands: NDArray[np.uint32] | None = None,
    motifs: NDArray[np.uint32] | None = None,
) -> SampleBuffers:
    n = counts.size
    z32 = np.zeros(n, dtype=np.uint32)
    meta = SampleMetadata(
        bin_size=bin_size,
        contig_lengths=clens,
        contig_order=tuple(clens),
        qc={"effective_reads_kept": int(np.sum(counts))},
        filters={"min_mapping_quality": 1},
    )
    return SampleBuffers(
        meta,
        counts,
        counts if paired else z32,
        np.zeros(n, dtype=np.uint64),
        z32,
        counts,
        np.zeros(n, dtype=np.float32),
        frag_bands=bands,
        motif_groups=motifs,
    )


def _frag_meta(
    hist_auto: NDArray[np.int64],
    *,
    hist_y: NDArray[np.int64] | None = None,
    end_motifs: NDArray[np.int64] | None = None,
    shift: float = 0.0,
    amp: float = 0.05,
) -> FragmentomicsMetadata:
    total = max(int(np.sum(hist_auto)), 1)
    mots = (
        [int(x) for x in end_motifs]
        if end_motifs is not None
        else [400] * 64 + [200] * 192
    )
    pm = np.asarray(mots, dtype=np.float64)
    pm /= max(float(np.sum(pm)), 1.0)
    nz = pm > 0.0
    mds = float(-np.sum(pm[nz] * np.log(pm[nz])) / math.log(256.0))
    return FragmentomicsMetadata(
        True,
        total,
        166.0 + shift,
        143.0 + shift,
        shift,
        0.50,
        float(np.sum(hist_auto[250:351])) / float(total),
        float(np.sum(hist_auto[221:])) / float(total),
        amp,
        0.0,
        mds,
        [int(x) for x in hist_auto],
        [int(x) for x in hist_y] if hist_y is not None else [0] * FRAG_NUM_BINS,
        [0] * FRAG_NUM_BINS,
        mots,
    )


def _sample_frag(
    rng: np.random.Generator,
    ff: float,
    male: bool,
    pf: NDArray[np.float64],
    pm: NDArray[np.float64],
    sd: float = 0.030,
) -> FragmentomicsMetadata:
    shift = float(rng.uniform(-2.0, 2.0))
    f_eff = float(np.clip(ff + rng.normal(0.0, sd), 0.01, 0.45))
    p_mix = np.maximum(align_histogram(f_eff * pf + (1.0 - f_eff) * pm, -shift), 1e-12)
    h_auto = rng.multinomial(60_000, p_mix / float(np.sum(p_mix))).astype(np.int64)
    if male:
        py = np.maximum(align_histogram(pf, -shift), 1e-12)
        h_y = rng.multinomial(
            max(round(6000.0 * ff), 300), py / float(np.sum(py))
        ).astype(np.int64)
    else:
        h_y = np.zeros(FRAG_NUM_BINS, dtype=np.int64)
    mp = np.ones(256, dtype=np.float64)
    mp[:16] += 1.6 * f_eff
    mp[16:48] += 0.4 * f_eff
    mots = rng.multinomial(40_000, mp / float(np.sum(mp))).astype(np.int64)
    amp = float(np.clip(0.03 + 0.25 * f_eff, 0.01, 0.25))
    return _frag_meta(h_auto, hist_y=h_y, end_motifs=mots, shift=shift, amp=amp)


class TestPrenatalFragmentomicsAndAdvisoryTwins(unittest.TestCase):
    """Verify nested-CV FF_size calibration and advisory twin guards."""

    def test_nested_cv_ff_size_std_matches_holdout_rmse_within_10_percent(self) -> None:
        rng = np.random.default_rng(_SEED)
        pf0, pm0 = _canonical_571_densities()
        x = np.arange(FRAG_MIN_LEN, FRAG_MAX_LEN + 1, dtype=np.float64)
        tail = ((x >= 80.0) & (x <= 230.0)).astype(np.float64) * 5e-4
        pf = (pf0 + 1.5 * tail) / float(np.sum(pf0 + 1.5 * tail))
        pm = (pm0 + tail) / float(np.sum(pm0 + tail))
        ff_tr = rng.permutation(np.linspace(0.05, 0.25, 100))
        is_m = np.arange(100) % 2 == 0
        metas = [
            _sample_frag(rng, float(ff_tr[i]), bool(is_m[i]), pf, pm)
            for i in range(100)
        ]
        fit = fit_cohort_fragmentomics_model(metas, is_m, ff_tr, seed=_SEED)
        if fit is None or fit.ff_frag_weights is None:
            self.fail("expected fitted CohortFragmentomicsFit")

        ff_va = rng.uniform(0.05, 0.25, size=200)
        preds = np.empty(200, dtype=np.float64)
        for i in range(200):
            m = _sample_frag(rng, float(ff_va[i]), True, pf, pm)
            pred = predict_ff_fragmentomics(
                m.hist_autosomal,
                m.end_motif_counts,
                paired_end=True,
                sizing_shift_bp=m.sizing_shift_bp,
                helical_10bp_amp=m.helical_10bp_amplitude,
                motif_mds=m.motif_diversity_score,
                p_fetal_density=fit.p_fetal_density,
                p_maternal_density=fit.p_maternal_density,
                ff_frag_weights=fit.ff_frag_weights,
                ff_frag_bias=fit.ff_frag_bias or 0.0,
                ff_frag_feature_mean=fit.ff_frag_feature_mean,
                ff_frag_feature_scale=fit.ff_frag_feature_scale,
            )
            if pred is None:
                self.fail("expected non-None FF_size prediction")
            preds[i] = float(pred)

        rmse = float(np.sqrt(np.mean(np.square(preds - ff_va))))
        res_cal = preds - (fit.ff_size_cal_intercept + fit.ff_size_cal_slope * ff_va)
        ho_sig = float(np.sqrt(np.mean(np.square(res_cal))))
        self.assertGreater(rmse, 0.015)
        self.assertGreater(fit.ff_size_cal_slope, 0.5)
        self.assertLessEqual(abs(fit.ff_size_std - rmse) / rmse, 0.10)
        self.assertLessEqual(abs(fit.ff_size_cal_sigma - ho_sig) / ho_sig, 0.10)

    def test_advisory_twins_guard_against_ff_size_outliers_and_high_ff_singletons(
        self,
    ) -> None:
        c_out = classify_twin_pregnancy(
            "M",
            0.015,
            0.004,
            0.10,
            0.008,
            -0.05,
            0.008,
            0.10,
            0.025,
            0.35,
            0.020,
            0.10,
            0.006,
            "FUSED",
            twins=False,
        )
        self.assertEqual((c_out.gestation, c_out.twin.is_twin), ("singleton", False))
        self.assertAlmostEqual(c_out.active_ff, 0.10, places=6)
        self.assertGreater(c_out.twin.female_ff, 0.0)
        self.assertIsNone(c_out.female_ff)

        c_hi = classify_twin_pregnancy(
            "M",
            0.04,
            0.004,
            0.25,
            0.008,
            -0.125,
            0.008,
            0.25,
            0.018,
            0.25,
            0.018,
            0.25,
            0.006,
            "FUSED",
            twins=False,
        )
        self.assertEqual((c_hi.gestation, c_hi.twin.is_twin), ("singleton", False))
        self.assertLess(c_hi.twin.twin_probability, 0.05)
        self.assertAlmostEqual(c_hi.active_ff, 0.25, places=6)


class TestPrenatalFfaFfxAndScaCalibration(unittest.TestCase):
    """Verify 100 kb exogenous FFA/FFX, 4D SCA ray normalization, and 45,X DM split."""

    def test_unified_100k_exogenous_glm_recovers_ffa_ffx_and_override_parity(
        self,
    ) -> None:
        rng = np.random.default_rng(_SEED)
        bsize = 5_000
        clens = {
            "chr1": 4_000_000,
            "chr21": 1_000_000,
            "chrX": 1_000_000,
            "chrY": 300_000,
        }
        cs, ss, es = _grid(clens, bsize)
        c_arr = np.asarray(cs, dtype=object)
        s_a, e_a = np.asarray(ss, np.int64), np.asarray(es, np.int64)
        is_c1, is_c21, is_x, is_y = (
            c_arr == "chr1",
            c_arr == "chr21",
            c_arr == "chrX",
            c_arr == "chrY",
        )
        gc5 = rng.uniform(0.34, 0.54, size=len(cs)).astype(np.float32)
        map5 = np.full(len(cs), 0.95, dtype=np.float32)
        gw = np.exp(
            -0.5 * ((np.linspace(0.25, 0.65, 8)[None, :] - gc5[:, None]) / 0.12) ** 2
        )
        gcq5 = (gw / np.sum(gw, axis=1, keepdims=True)).astype(np.float32)

        wave = np.where(
            (np.arange(int(np.count_nonzero(is_c1))) // 20) % 2 == 0, 1.0, -1.0
        )
        ff_m = rng.permutation(np.linspace(0.04, 0.24, 20))
        tables, entries = [], []
        for idx in range(28):
            male = idx < 20
            ff = float(ff_m[idx]) if male else 0.0
            base = 400.0 * np.exp(
                float(rng.uniform(-0.8, 0.8)) * (gc5.astype(np.float64) - 0.44)
            )
            lam = base.copy()
            lam[is_c1] *= 1.0 + 0.40 * ff * wave
            lam[is_x] *= (1.0 - 0.5 * ff) if male else 1.0
            lam[is_y] = base[is_y] * ((0.002 + 0.5 * ff) if male else 0.002)
            cnt = rng.poisson(np.maximum(lam, 0.1)).astype(np.uint32)
            tables.append(
                make_sample_table(
                    cnt,
                    contigs=cs,
                    starts=ss,
                    ends=es,
                    contig_lengths=clens,
                    bin_size=bsize,
                )
            )
            entries.append(SamplesheetEntry(filepath=Path(f"s_{idx:02d}.ccnv")))

        meta, (auto_fit, ffy_fit), _ = fit_prenatal_models(
            tables,
            entries,
            prenatal_bin_size=100_000,
            cohort_gc=gc5,
            cohort_gc_q=gcq5,
            cohort_mappability=map5,
            seed=_SEED,
        )
        rot = auto_fit.pca_loadings[~auto_fit.masked].astype(np.float64)
        np.testing.assert_allclose(rot.T @ rot, np.eye(rot.shape[1]), atol=1e-4)
        self.assertGreater(float(meta.ffa_oof_r2 or 0.0), 0.50)
        self.assertGreater(meta.ffa_cal_slope, 0.25)
        self.assertGreaterEqual(meta.ffa_cal_sigma, 0.005)

        ref_tbl = assemble_reference_table(
            [
                _branch(
                    BRANCH_AUTOSOMAL,
                    c_arr,
                    s_a,
                    e_a,
                    is_c1 | is_c21,
                    gc=gc5,
                    mapp=map5,
                    gc_q=gcq5,
                ),
                _branch(
                    BRANCH_FEMALE_SEX,
                    c_arr,
                    s_a,
                    e_a,
                    is_x,
                    gc=gc5,
                    mapp=map5,
                    gc_q=gcq5,
                ),
                auto_fit,
                ffy_fit,
            ]
        )
        preds = [
            predict_prenatal(SampleBuffers.from_table(tables[i]), ref_tbl, meta)
            for i in range(20)
        ]
        self.assertGreater(float(np.corrcoef(ff_m, [r.ffa for r in preds])[0, 1]), 0.75)
        self.assertLess(
            float(np.mean(np.abs(np.asarray([r.ffx for r in preds]) - ff_m))), 0.025
        )

        probe = SampleBuffers.from_table(tables[10])
        r0 = predict_prenatal(probe, ref_tbl, meta)
        r1 = predict_prenatal(
            probe,
            ref_tbl,
            meta,
            sample_gc_override=gc5,
            sample_gc_q_override=gcq5,
            sample_mappability_override=map5,
        )
        self.assertAlmostEqual(r0.ffa, r1.ffa, places=5)
        self.assertAlmostEqual(r0.ffx, r1.ffx, places=5)

        t21_c = np.asarray(probe.count, dtype=np.uint32).copy()
        t21_c[is_c21] = np.round(t21_c[is_c21] * 1.15).astype(np.uint32)
        self.assertAlmostEqual(
            predict_prenatal(replace(probe, count=t21_c), ref_tbl, meta).ffx,
            r0.ffx,
            delta=1e-3,
        )

    def test_sca_4d_ray_densities_integrate_to_unity_and_xo_dm_split_pe_and_se(
        self,
    ) -> None:
        unif = dict.fromkeys(("XX", "XY", "XO", "XXX", "XXY", "XYY"), 1.0 / 6.0)
        sig = 0.15
        gx, gy = np.linspace(-1.05, 1.05, 71), np.linspace(-0.75, 2.05, 91)
        area = float(gx[1] - gx[0]) * float(gy[1] - gy[0])
        lnorm = -math.log(2.0 * math.pi * sig * sig)
        ints = dict.fromkeys(unif, 0.0)
        for x in gx:
            for y in gy:
                res = classify_sca_ray_4d(
                    float(x), sig, float(y), sig, None, 1.0, clinical_priors=unif
                )
                p_xx = res.posteriors["XX"]
                if p_xx <= 1e-300:
                    continue
                ls = (
                    lnorm
                    - 0.5 * ((float(x) / sig) ** 2 + (float(y) / sig) ** 2)
                    - math.log(p_xx)
                )
                for k in ints:
                    if res.posteriors[k] > 0.0:
                        ints[k] += math.exp(ls + math.log(res.posteriors[k])) * area
        for k, val in ints.items():
            self.assertAlmostEqual(val, 1.0, delta=1e-3, msg=f"ray {k}={val}")

        pf, pm = _canonical_571_densities()
        pf24, pm24 = _to_24(pf), _to_24(pm)
        mf8, mm8 = _motifs_8()
        clens = {"chr1": 400_000, "chr2": 400_000, "chrX": 400_000, "chrY": 200_000}
        cs, ss, es = _grid(clens, 5_000)
        c_arr = np.asarray(cs, dtype=object)
        s_a, e_a = np.asarray(ss, np.int64), np.asarray(es, np.int64)
        is_x, is_y = c_arr == "chrX", c_arr == "chrY"
        auto_100k = BranchFitArrays(
            "prenatal_autosomal",
            ("chr1",) * 4 + ("chr2",) * 4,
            np.tile(np.arange(0, 400_000, 100_000, dtype=np.int64), 2),
            np.tile(np.arange(100_000, 500_000, 100_000, dtype=np.int64), 2),
            np.zeros(8, dtype=np.bool_),
            pca_mean=np.zeros(8, dtype=np.float64),
            pca_loadings=np.zeros((8, 1), dtype=np.float32),
        )
        ref_tbl = assemble_reference_table(
            [
                _branch(BRANCH_AUTOSOMAL, c_arr, s_a, e_a, ~(is_x | is_y)),
                _branch(BRANCH_FEMALE_SEX, c_arr, s_a, e_a, is_x),
                auto_100k,
                _branch("prenatal_ffy", c_arr, s_a, e_a, is_y, pm_val=0.001),
            ]
        )

        for ff in (0.05, 0.25):
            pmeta = replace(
                make_prenatal_metadata(
                    olm_weights=[0.5],
                    olm_bias=math.log(ff / (1.0 - ff)),
                    female_chrx_ratio_std=0.005,
                ),
                ffa_std=0.010,
                ffy_std=0.008,
                ffa_oof_r2=0.85,
                p_fetal_density=[float(x) for x in pf],
                p_maternal_density=[float(x) for x in pm],
                p_fetal_motif_8=[float(x) for x in mf8],
                p_maternal_motif_8=[float(x) for x in mm8],
                alpha_dm_frag=8_000.0,
                alpha_dm_motif=35_000.0,
            )
            phi_xo = ff / (2.0 - ff)
            m_mat = min(1.0, ff / max(1.0 - ff, 1e-6))
            phi_mat = (2.0 * ff) / ((2.0 - m_mat) * (1.0 - ff) + 2.0 * ff)
            cnt = np.full(len(cs), 2000, dtype=np.uint32)
            cnt[is_x], cnt[is_y] = round(2000.0 * (1.0 - 0.5 * ff)), 1
            for paired in (True, False):
                for phi_x, exp_call in ((phi_xo, "XO"), (phi_mat, "DISCORDANT_MIXED")):
                    bands = None
                    if paired:
                        bands = np.tile(_mix(2000.0, ff, pf24, pm24), (len(cs), 1))
                        bands[is_x] = _mix(2000.0, phi_x, pf24, pm24)
                    mots = np.tile(_mix(2000.0, ff, mf8, mm8), (len(cs), 1))
                    mots[is_x] = _mix(2000.0, phi_x, mf8, mm8)
                    bufs = _bufs(
                        clens, 5_000, cnt, paired=paired, bands=bands, motifs=mots
                    )
                    self.assertEqual(
                        predict_prenatal(bufs, ref_tbl, pmeta).sca.call,
                        exp_call,
                        f"ff={ff}, paired={paired}",
                    )


class TestPrenatalOriginDmAndLodCalibration(unittest.TestCase):
    """Verify DM MoM, 5-state origin, baseline_ploidy, chaos guard, and adaptive LoD."""

    def test_within_sample_dm_mom_avoids_inter_sample_ff_and_shift_collapse(
        self,
    ) -> None:
        rng = np.random.default_rng(_SEED)
        pf, pm = _canonical_571_densities()
        mf8, mm8 = _motifs_8()
        bsize, clens = 500_000, {"chr1": 30_000_000, "chr2": 30_000_000}
        ff_t = np.linspace(0.04, 0.24, 10)
        samples: list[SampleBuffers] = []
        for ff, shift in zip(ff_t, np.linspace(-5.0, 5.0, 10), strict=True):
            pmix = np.maximum(
                align_histogram(ff * pf + (1.0 - ff) * pm, -float(shift)), 1e-12
            )
            bands = rng.multinomial(2_000, _to_24(pmix), size=120).astype(np.uint32)
            mots = rng.multinomial(2_000, ff * mf8 + (1.0 - ff) * mm8, size=120).astype(
                np.uint32
            )
            samples.append(
                _bufs(
                    clens,
                    bsize,
                    np.sum(bands, axis=1, dtype=np.uint32),
                    bands=bands,
                    motifs=mots,
                )
            )
        cal = calibrate_prenatal_dm_from_samples(
            samples,
            contig_order=("chr1", "chr2"),
            contig_lengths=clens,
            target_bin_size=bsize,
            ff_targets=ff_t,
        )
        self.assertGreater(cal.alpha_dm_frag, 2_000.0)
        self.assertGreater(cal.alpha_dm_motif, 2_000.0)
        if cal.p_fetal_motif_8 is None or cal.p_maternal_motif_8 is None:
            self.fail("expected calibrated 8-motif simplexes")
        self.assertEqual(len(cal.p_fetal_motif_8), NUM_MOTIF_GROUPS)
        self.assertAlmostEqual(sum(cal.p_fetal_motif_8), 1.0, places=5)
        self.assertAlmostEqual(sum(cal.p_maternal_motif_8), 1.0, places=5)

        blocks = [
            rng.multinomial(40_000, _to_24(pf if k % 2 == 0 else pm), size=6).astype(
                np.float64
            )
            for k in range(8)
        ]
        margs = [np.sum(b, axis=0) / float(np.sum(b)) for b in blocks]
        self.assertGreater(estimate_dm_concentration_mom(blocks, margs), 2_000.0)

    def test_super_fetal_trisomy_gl16_maternal_mosaic_del_and_se_motif_origin(
        self,
    ) -> None:
        pf, pm = _canonical_571_densities()
        pf24, pm24 = _to_24(pf), _to_24(pm)
        mf8, mm8 = _motifs_8()

        ff = 0.075
        p0 = ff * pf24 + (1.0 - ff) * pm24
        k_t21 = _mix(80_000.0, (1.5 * ff) / (1.0 + 0.5 * ff), pf24, pm24).astype(
            np.float64
        )
        c_t21, post_t21, _, _ = classify_segment_origin_5state(
            1.06,
            k_t21,
            pf24,
            pm24,
            p0,
            ff,
            0.008,
            True,
            sigma_r=0.008,
            alpha_dm=5_000.0,
            span_bp=35_000_000,
        )
        self.assertEqual(c_t21, "FETAL_CONSTITUTIONAL")
        self.assertLess(post_t21["MATERNAL_MOSAIC"], 0.05)

        m_nar, r_nar = 0.37, 1.0 + 0.5 * 0.37 * ff
        k_nar = _mix(40_000.0, ((1.0 + 0.5 * m_nar) * ff) / r_nar, pf24, pm24).astype(
            np.float64
        )
        c_nar, _, m_hat, _ = classify_segment_origin_5state(
            r_nar,
            k_nar,
            pf24,
            pm24,
            p0,
            ff,
            0.004,
            True,
            sigma_r=0.0004,
            alpha_dm=5_000.0,
            span_bp=35_000_000,
        )
        self.assertEqual(c_nar, "PLACENTAL_MOSAIC")
        self.assertAlmostEqual(float(m_hat or 0.0), m_nar, delta=0.02)

        f_d, m_m = 0.10, 0.25
        r_d = 1.0 - 0.5 * m_m * (1.0 - f_d)
        k_d = _mix(60_000.0, f_d / r_d, pf24, pm24).astype(np.float64)
        c_d, _, m_hd, _ = classify_segment_origin_5state(
            r_d,
            k_d,
            pf24,
            pm24,
            f_d * pf24 + (1.0 - f_d) * pm24,
            f_d,
            0.008,
            False,
            sigma_r=0.006,
            alpha_dm=5_000.0,
            span_bp=5_000_000,
        )
        self.assertEqual(c_d, "MATERNAL_MOSAIC")
        self.assertAlmostEqual(float(m_hd or 0.0), m_m, delta=0.05)

        ff_se = 0.12
        mgrid = np.tile(_mix(5_000.0, ff_se, mf8, mm8), (20, 1))
        mgrid[0:5] = _mix(5_000.0, (1.5 * ff_se) / (1.0 + 0.5 * ff_se), mf8, mm8)
        mgrid[10:15] = _mix(7_000.0, ff_se / (1.5 - 0.5 * ff_se), mf8, mm8)
        se_s = _bufs(
            {"chr1": 10_000_000, "chr2": 10_000_000},
            1_000_000,
            np.sum(mgrid, axis=1, dtype=np.uint32),
            paired=False,
            bands=None,
            motifs=mgrid,
        )
        self.assertIsNone(BandPrefixSums.from_sample_table(se_s, channel="frag_bands"))
        self.assertIsNotNone(
            BandPrefixSums.from_sample_table(se_s, channel="motif_groups")
        )
        pm_se = replace(
            make_prenatal_metadata(olm_weights=[], olm_bias=0.0),
            p_fetal_motif_8=[float(x) for x in mf8],
            p_maternal_motif_8=[float(x) for x in mm8],
            alpha_dm_motif=5_000.0,
        )
        pr_se = FetalFractionResult(
            "F",
            ff_se,
            "FFA",
            None,
            0.0,
            ff_se,
            1.0,
            0.0005,
            0.005,
            SCAResult("XX", False, 0.99, 0.0),
            active_ff_se=0.008,
        )
        segs_se = (
            _seg(
                "chr1",
                0,
                5_000_000,
                math.log2(1.0 + 0.5 * ff_se),
                8.0,
                "gain",
                200.0,
                5,
            ),
            _seg(
                "chr2",
                0,
                5_000_000,
                math.log2(1.0 + 0.5 * (1.0 - ff_se)),
                35.0,
                "gain",
                200.0,
                5,
            ),
        )
        ann_se, _, warn_se = annotate_sample_prenatal_segments(
            segs_se, se_s, prenatal_meta=pm_se, prenatal_result=pr_se
        )
        self.assertEqual(warn_se, ())
        self.assertEqual(ann_se[0].origin_call, "FETAL_CONSTITUTIONAL")
        self.assertEqual(ann_se[1].origin_call, "MATERNAL_UNINHERITED")

    def test_focal_chrx_baseline_ploidy_and_chaotic_genome_malignancy_guard(
        self,
    ) -> None:
        pf, pm = _canonical_571_densities()
        pf24, pm24 = _to_24(pf), _to_24(pm)
        ff, r_hemi = 0.16, math.log2(1.0 - 0.08)
        b_h = _mix(3_000.0, ff / (2.0 - ff), pf24, pm24)
        b_f = _mix(4_000.0, 0.0, pf24, pm24)
        b_m = _mix(4_000.0, ff, pf24, pm24)
        ps_x = BandPrefixSums(
            np.vstack([b_h, b_f, b_m, b_h]),
            np.zeros(4, dtype=np.int16),
            ("chrX",),
            np.array([0, 30_000_000, 32_000_000, 34_000_000], dtype=np.int64),
            np.array([30_000_000, 32_000_000, 34_000_000, 150_000_000], dtype=np.int64),
        )
        segs_x = (
            _seg("chrX", 0, 30_000_000, r_hemi, -12.0, "loss", 500.0, 6000),
            _seg(
                "chrX",
                30_000_000,
                32_000_000,
                math.log2(1.0 - ff),
                -15.0,
                "loss",
                800.0,
                400,
            ),
            _seg(
                "chrX",
                32_000_000,
                34_000_000,
                math.log2(0.50),
                -40.0,
                "loss",
                800.0,
                400,
            ),
            _seg("chrX", 34_000_000, 150_000_000, r_hemi, -25.0, "loss", 1000.0, 23200),
        )
        ann_x, _, _ = annotate_prenatal_origin_and_lod(
            segs_x,
            prefix_sums=ps_x,
            p_fetal_density=pf24,
            p_maternal_density=pm24,
            active_ff=ff,
            active_ff_se=0.01,
            sca_call="XY",
        )
        self.assertEqual(
            (ann_x[1].origin_call, ann_x[1].baseline_ploidy),
            ("FETAL_CONSTITUTIONAL", 1),
        )
        self.assertEqual(
            (ann_x[2].origin_call, ann_x[2].baseline_ploidy),
            ("MATERNAL_UNINHERITED", 2),
        )
        self.assertEqual((ann_x[0].origin_call, ann_x[0].baseline_ploidy), (None, 2))

        b_fc, b_bg = _mix(5_000.0, 0.14, pf24, pm24), _mix(5_000.0, 0.10, pf24, pm24)
        ps_c = BandPrefixSums(
            np.vstack([b_fc, b_fc, b_fc, b_bg, b_bg, b_bg]),
            np.arange(6, dtype=np.int16),
            ("chr1", "chr2", "chr3", "chr4", "chrX", "chrY"),
            np.zeros(6, dtype=np.int64),
            np.array(
                [
                    40_000_000,
                    40_000_000,
                    30_000_000,
                    20_000_000,
                    20_000_000,
                    10_000_000,
                ],
                dtype=np.int64,
            ),
        )
        c_segs = (
            _seg("chr1", 0, 40_000_000, math.log2(1.50), 25.0, "gain", 500.0, 8000),
            _seg("chr2", 0, 40_000_000, math.log2(1.05), 10.0, "gain", 500.0, 8000),
            _seg("chr3", 0, 30_000_000, math.log2(0.95), -9.0, "loss", 400.0, 6000),
            _seg("chr4", 0, 20_000_000, 0.0, 0.2, None, 400.0, 4000),
            _seg("chrX", 0, 20_000_000, -0.08, -6.0, "loss", 400.0, 4000),
            _seg("chrY", 0, 10_000_000, 0.0, 0.1, None, 200.0, 2000),
        )
        ann_c, _, warn_c = annotate_prenatal_origin_and_lod(
            c_segs,
            prefix_sums=ps_c,
            p_fetal_density=pf24,
            p_maternal_density=pm24,
            active_ff=0.10,
            active_ff_se=0.01,
            sca_call="XO",
        )
        self.assertIn("WARN_CHAOTIC_GENOME_SUSPECTED_MALIGNANCY", warn_c)
        for i in (0, 1, 2):
            self.assertEqual(
                (ann_c[i].origin_call, ann_c[i].mosaic_fraction, ann_c[i].mosaic_ci),
                ("INDETERMINATE", None, None),
            )
        for i in (3, 4, 5):
            self.assertIsNone(ann_c[i].origin_call)

        ps_n = BandPrefixSums(
            np.vstack([b_fc, b_m, b_m]),
            np.arange(3, dtype=np.int16),
            ("chr21", "chr1", "chr2"),
            np.zeros(3, dtype=np.int64),
            np.array([45_000_000, 500_000, 500_000], dtype=np.int64),
        )
        n_segs = (
            _seg("chr21", 0, 45_000_000, math.log2(1.05), 11.0, "gain", 600.0, 9000),
            _seg("chr1", 0, 500_000, math.log2(1.45), 20.0, "gain", 100.0, 100),
            _seg("chr2", 0, 500_000, math.log2(1.45), 20.0, "gain", 100.0, 100),
        )
        ann_n, _, warn_n = annotate_prenatal_origin_and_lod(
            n_segs,
            prefix_sums=ps_n,
            p_fetal_density=pf24,
            p_maternal_density=pm24,
            active_ff=0.10,
            active_ff_se=0.01,
            sca_call="XX",
        )
        self.assertEqual((warn_n, ann_n[0].origin_call), ((), "FETAL_CONSTITUTIONAL"))

    def test_adaptive_99pct_lod_scales_with_noise_fisher_mu_f_and_post_inversion_twin(
        self,
    ) -> None:
        n_bins = 800
        starts = np.arange(n_bins, dtype=np.int64) * 50_000
        z = np.zeros(n_bins, dtype=np.float64)

        def _bins(w: float) -> tuple[BinResult, ...]:
            return (
                BinResult(
                    BRANCH_AUTOSOMAL,
                    ("chr1",) * n_bins,
                    starts,
                    starts + 50_000,
                    z,
                    z,
                    np.full(n_bins, w, dtype=np.float64),
                    np.full(n_bins, 20, dtype=np.int64),
                    np.zeros(n_bins, dtype=np.bool_),
                ),
            )

        _, l_c, _ = annotate_prenatal_origin_and_lod(
            (),
            active_ff=0.18,
            bins=_bins(120.0),
            dyadic_kappas=(1.0, 1.0),
            sys_var_log2_auto=0.0,
        )
        _, l_n, _ = annotate_prenatal_origin_and_lod(
            (),
            active_ff=0.18,
            bins=_bins(30.0),
            dyadic_kappas=(2.0, 1.8),
            sys_var_log2_auto=2e-5,
        )
        self.assertGreater(l_n.lod_ff_35mb, l_c.lod_ff_35mb)
        self.assertGreater(l_n.lod_ff_3mb, l_c.lod_ff_3mb)
        self.assertGreaterEqual(l_c.lod_ff_3mb, l_c.lod_ff_35mb)
        self.assertGreaterEqual(l_n.lod_ff_3mb, l_n.lod_ff_35mb)

        _, l_f, _ = annotate_prenatal_origin_and_lod(
            (), active_ff=0.18, mu_fetal_w=2.2, mu_maternal_w=0.8, bins=_bins(120.0)
        )
        self.assertLess(l_f.lod_ff_35mb, l_c.lod_ff_35mb)
        self.assertLess(l_f.lod_ff_3mb, l_c.lod_ff_3mb)

        _, l_t, _ = annotate_prenatal_origin_and_lod(
            (),
            active_ff=0.18,
            twin_min_ff=0.06,
            mu_fetal_w=2.2,
            mu_maternal_w=0.8,
            bins=_bins(120.0),
        )
        self.assertAlmostEqual(
            l_t.lod_ff_35mb, min(1.0, l_f.lod_ff_35mb * 3.0), places=6
        )
        self.assertAlmostEqual(l_t.lod_ff_3mb, min(1.0, l_f.lod_ff_3mb * 3.0), places=6)

    def test_affine_sca_sign_orientation_and_precision_floor(self) -> None:
        ca, cs = (0.08, 0.17), (0.04, 0.55)
        for row in (
            ("XY", 0.24, 0.015, -0.12, 0.01, 0.24, 0.008, 0.11, 0.03, 0.172, 0.022),
            ("XX", 0.030, 0.004, 0.0, 0.01, 0.0, 0.005, 0.085, 0.03, 0.0565, 0.02),
            ("XX", 0.18, 0.015, 0.0, 0.01, None, 0.005, 0.11, 0.03, 0.140, 0.022),
            ("XYY", 0.12, 0.01, -0.06, 0.01, 0.24, 0.01, None, 0.02, 0.106, 0.02),
            ("XO", 0.12, 0.01, -0.06, 0.008, 0.0, 0.004, 0.10, 0.025, 0.106, 0.02),
        ):
            res = classify_sca_ray_4d(*row[3:], ffa_cal=ca, size_cal=cs)
            self.assertEqual(res.call, row[0])
            self.assertAlmostEqual(res.active_ff, row[1], delta=row[2])
        se_w = classify_sca_ray_4d(
            0.0, 0.01, 0.0, 0.005, 0.095, 0.025, None, ffa_cal=(0.08, 0.15)
        )
        se_z = classify_sca_ray_4d(
            0.0, 0.01, 0.0, 0.005, 0.09, 0.025, None, ffa_cal=(0.09, 0.0)
        )
        self.assertEqual((se_w.call, se_w.active_ff_source), ("XX", "FFA"))
        self.assertAlmostEqual(se_w.active_ff_se, 0.08, places=5)
        self.assertTrue(0.095 < se_w.active_ff < 0.10)
        self.assertEqual((se_z.call, se_z.active_ff_source), ("XX", "FFA"))
        self.assertAlmostEqual(se_z.active_ff, 0.09, places=5)
        self.assertAlmostEqual(se_z.active_ff_se, 0.08, places=5)
        fm = classify_twin_pregnancy(
            fetal_sex="M",
            chry_score=2e-4,
            yfrac_threshold=4e-5,
            ffy=0.10,
            sigma_ffy=0.005,
            delta_x=-0.05,
            sigma_x=0.008,
            ffa=0.13,
            sigma_ffa=0.025,
            ff_size=0.13,
            sigma_size=0.02,
            active_ff=0.10,
            active_ff_se=0.005,
            active_ff_source="FUSED",
            twins=True,
            ffa_cal=(0.08, 0.25),
            size_cal=(0.02, 0.55),
        )
        self.assertEqual(fm.twin.call, "FM")
        self.assertAlmostEqual(fm.female_ff or 0.0, 0.10, delta=0.02)


if __name__ == "__main__":
    unittest.main()
