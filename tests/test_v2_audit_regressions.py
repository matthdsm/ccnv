"""Targeted regression tests for Phase 7B audit fixes (Blockers #1-#2, Majors #2-#3, C1)."""

from __future__ import annotations

import math
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
from helpers import (
    make_branch_model,
    make_prenatal_metadata,
    make_sample_buffers,
)

from ccnv.features.fragmentomics import apply_prenatal_fisher_weighting
from ccnv.features.normalization import normalize_sample_branch
from ccnv.features.prenatal import predict_prenatal
from ccnv.models import (
    BRANCH_AUTOSOMAL,
    BRANCH_FEMALE_SEX,
    NUM_FRAG_BANDS,
    BranchFitArrays,
    ReferenceConfig,
    assemble_reference_table,
)
from ccnv.stats.gonosome import detect_dispersion_outlier_bins
from ccnv.stats.segmentation import ContigSegmentationInput, segment_and_score_genome


class TestV2AuditRegressions(unittest.TestCase):
    """Verify Blocker #1-#2, Major #2-#3, and small-cohort C1 audit fixes."""

    def test_prenatal_fisher_preserves_unweighted_mapq(self) -> None:
        n_bins = 20
        clens = {"chr1": 50_000, "chr2": 50_000}
        contigs = ("chr1",) * 10 + ("chr2",) * 10
        bands = np.zeros((n_bins, NUM_FRAG_BANDS), dtype=np.uint32)
        bands[:10, 5] = 100
        bands[10:, 15] = 100
        counts = np.full(n_bins, 100, dtype=np.uint32)
        pm = replace(
            make_prenatal_metadata(),
            band_fisher_weights=[2.5] * 10 + [0.25] * 14,
            mu_fetal_w=2.5,
            mu_maternal_w=0.25,
        )

        # Case A: uniform MAPQ=60 across short (w=2.5) and long (w=0.25) bins -> w_mapq=1.0.
        bufs_q60 = make_sample_buffers(
            clens,
            5_000,
            counts,
            frag_bands=bands,
            paired_counts=counts,
            mapq_sums=counts * np.uint32(60),
        )
        w_q60 = apply_prenatal_fisher_weighting(bufs_q60, pm)
        if w_q60.mean_mapq is None:
            self.fail("expected unweighted mean_mapq attached before Fisher scaling")
        np.testing.assert_allclose(w_q60.mean_mapq, 60.0, atol=1e-5)

        w_cnt = np.asarray(w_q60.count, dtype=np.float64)
        exp_ones = np.ones(n_bins, dtype=np.float32)
        bm = make_branch_model(
            contigs,
            w_cnt,
            branch=BRANCH_AUTOSOMAL,
            bin_size=5_000,
            pca_mean=w_cnt,
            bio_dispersion=0.0,
            ref_mean_mapq=np.full(n_bins, 60.0, dtype=np.float32),
        )
        res_q60 = normalize_sample_branch(
            w_cnt,
            exp_ones,
            bm,
            kappa_frag=w_q60.kappa_frag,
            mapq_sum=w_q60.mapq_sum,
            sample_mean_mapq=w_q60.mean_mapq,
            min_reference_bins=1,
        )
        np.testing.assert_allclose(res_q60.counts, w_cnt, rtol=1e-6)

        # Case B: MAPQ=10 on w=0.25 bins stays w_mapq=(10/30)^2, never promoted to 1.0.
        mq_mixed = np.concatenate(
            [np.full(10, 6_000, np.uint32), np.full(10, 1_000, np.uint32)]
        )
        w_q10 = apply_prenatal_fisher_weighting(
            replace(bufs_q60, mapq_sum=mq_mixed), pm
        )
        if w_q10.mean_mapq is None:
            self.fail("expected unweighted mean_mapq on mixed MAPQ sample")
        np.testing.assert_allclose(w_q10.mean_mapq[:10], 60.0, atol=1e-5)
        np.testing.assert_allclose(w_q10.mean_mapq[10:], 10.0, atol=1e-5)
        res_q10 = normalize_sample_branch(
            np.asarray(w_q10.count, dtype=np.float64),
            exp_ones,
            bm,
            kappa_frag=w_q10.kappa_frag,
            mapq_sum=w_q10.mapq_sum,
            sample_mean_mapq=w_q10.mean_mapq,
            min_reference_bins=1,
        )
        np.testing.assert_allclose(
            res_q10.counts[10:] / np.asarray(w_q10.count[10:], np.float64),
            (10.0 / 30.0) ** 2,
            rtol=1e-5,
        )

    def test_germline_integer_cnv_preserved_when_mosaic_fails_mos_ok(self) -> None:
        n_bins = 100
        starts = np.arange(n_bins, dtype=np.int64) * 5_000
        ends = starts + 5_000
        ratios = np.zeros(n_bins, dtype=np.float64)
        counts = np.full(n_bins, 100.0, dtype=np.float64)
        expected = np.full(n_bins, 100.0, dtype=np.float64)
        # 30-bin event at r=log2(1.30) (~0.3785): mosaic BF exceeds CN=3 BF (>2.0).
        ratios[30:60] = math.log2(1.30)
        counts[30:60] = 130.0

        # Trigger 1: ratio_threshold=0.25 + z_threshold=8.0 (int_ok=True, mos_ok=False).
        inp_t1 = ContigSegmentationInput(
            starts,
            ends,
            ratios,
            np.full(n_bins, 12.0),
            n_bins * 5_000,
            counts=counts,
            expected=expected,
        )
        segs_t1 = segment_and_score_genome(
            {"chr1": inp_t1},
            penalty=0.5,
            z_threshold=8.0,
            ratio_threshold=0.25,
            mosaic=True,
            min_mosaic_fraction=0.15,
        )
        ev_t1 = [s for s in segs_t1 if s.start <= 150_000 and s.end >= 300_000]
        self.assertEqual([(s.call, s.copy_number) for s in ev_t1], [("gain", 3)])

        # Trigger 2: high min_mosaic_fraction=0.70 (m_obs~0.60 < 0.70 -> mos_ok=False).
        inp_t2 = replace(inp_t1, weights=np.full(n_bins, 160.0))
        segs_t2 = segment_and_score_genome(
            {"chr1": inp_t2},
            penalty=0.5,
            z_threshold=5.0,
            mosaic=True,
            min_mosaic_fraction=0.70,
        )
        ev_t2 = [s for s in segs_t2 if s.start <= 150_000 and s.end >= 300_000]
        self.assertEqual([(s.call, s.copy_number) for s in ev_t2], [("gain", 3)])

    def test_reference_config_rejects_zero_min_sex_group_size(self) -> None:
        with self.assertRaises(ValueError):
            ReferenceConfig(prefix=Path("ref"), min_sex_group_size=0)
        cfg = ReferenceConfig(prefix=Path("ref"), min_sex_group_size=1)
        self.assertEqual(cfg.min_sex_group_size, 1)

    def test_predict_prenatal_forwards_low_conf_twin_fields_without_ffy(self) -> None:
        clens = {"chr1": 200_000, "chrX": 200_000, "chrY": 50_000}
        b = 5_000
        s40 = np.arange(0, 200_000, b, dtype=np.int64)
        e40 = s40 + b
        z40, o40 = np.zeros(40, dtype=np.bool_), np.ones(40, dtype=np.float64)
        auto_fit = BranchFitArrays(
            BRANCH_AUTOSOMAL, ("chr1",) * 40, s40, e40, z40, pca_mean=o40
        )
        fem_fit = BranchFitArrays(
            BRANCH_FEMALE_SEX, ("chrX",) * 40, s40, e40, z40, pca_mean=o40
        )
        p_auto = BranchFitArrays(
            "prenatal_autosomal",
            ("chr1", "chr1"),
            np.array([0, 100_000], dtype=np.int64),
            np.array([100_000, 200_000], dtype=np.int64),
            np.zeros(2, dtype=np.bool_),
            pca_mean=np.zeros(2, dtype=np.float64),
            pca_loadings=np.zeros((2, 1), dtype=np.float32),
        )
        # Non-overlapping chrY coordinate on prenatal_ffy forces hit_y=False -> ffy=None.
        p_ffy = BranchFitArrays(
            "prenatal_ffy",
            ("chrY",),
            np.array([500_000], dtype=np.int64),
            np.array([505_000], dtype=np.int64),
            np.zeros(1, dtype=np.bool_),
            pca_mean=np.zeros(1, dtype=np.float64),
        )
        ref_tbl = assemble_reference_table([auto_fit, fem_fit, p_auto, p_ffy])
        pm = replace(
            make_prenatal_metadata(
                olm_weights=[0.5],
                olm_bias=math.log(0.14 / 0.86),
                female_chrx_ratio_std=0.005,
            ),
            yfrac_threshold=0.0,
            ffa_std=0.015,
            ffa_cal_sigma=0.015,
            ffa_oof_r2=0.80,
            ffy_std=0.010,
            clean_msy_bins=[],
        )
        counts = np.concatenate(
            [
                np.full(40, 1_000, dtype=np.uint32),
                np.full(40, 945, dtype=np.uint32),
                np.full(10, 40, dtype=np.uint32),
            ]
        )
        res = predict_prenatal(
            make_sample_buffers(clens, b, counts), ref_tbl, pm, twins=True
        )
        self.assertEqual(
            (res.ffy, res.fetal_sex, res.gestation, res.fetal_sexes),
            (None, "M", "twin", ("M", "M")),
        )
        if res.twin is None:
            self.fail("expected TwinResult")
        self.assertLess(res.twin.confidence, 0.55)
        self.assertIsNotNone(res.male_ff)
        self.assertEqual(res.female_ff, 0.0)
        self.assertAlmostEqual(res.twin_confidence or 0.0, res.twin.confidence)

    def test_dispersion_outliers_protect_small_cohort_rare_cn0(self) -> None:
        rng = np.random.default_rng(77)
        n_bins = 200
        r_store = rng.normal(0.0, 0.08, size=(n_bins, 6))
        r_store[:20, 0] = -5.0  # rare single-sample CN=0 carrier inside core locus
        r_store[20:40, :] = rng.normal(0.0, 1.2, size=(20, 6))  # polymorphic LCR
        outliers = detect_dispersion_outlier_bins(
            r_store,
            np.ones(n_bins, dtype=np.float64),
            np.full(n_bins, 0.006, dtype=np.float64),
            np.ones(n_bins, dtype=np.bool_),
        )
        self.assertEqual(int(np.count_nonzero(outliers[:20])), 0)
        self.assertEqual(int(np.count_nonzero(outliers[20:40])), 20)


if __name__ == "__main__":
    unittest.main()
