"""Regression tests for MM twin/mosaic chrY calling, haploid CN 4+, weight clamping, and BH-FDR."""

from __future__ import annotations

import math
import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np
from helpers import make_bin_result, segment_contig

import ccnv.stats.segmentation as seg_mod
from ccnv.models import BRANCH_AUTOSOMAL, InvalidInputError
from ccnv.stats import (
    QUAD_NODES_16,
    QUAD_WEIGHTS_16,
    compute_autosomal_dyadic_kappas,
    evaluate_germline_mosaic_nb_bf,
    integrate_bounded_loglik_gl16,
)
from ccnv.stats.mosaic import mosaic_multiplicity_log_penalty
from ccnv.stats.segmentation import (
    ContigSegmentationInput,
    _evaluate_integer_cn_bf,
    _PreScoredSegment,
    _usable_mask_from_arrays,
    estimate_dyadic_inflation,
    segment_and_score_genome,
)


class TestHaploidFourPlusAndTwinMosaicCalling(unittest.TestCase):
    def test_haploid_cn_four_plus_amplification_calls_cn_4(self) -> None:
        starts = np.arange(20, dtype=np.int64) * 5000
        ends = starts + 5000

        # 5-copy haploid amplicon (Log2R ~ +2.32): must report CN=4 (4+), not CN=3
        amp_counts = ContigSegmentationInput(
            starts=starts,
            ends=ends,
            ratios=np.full(20, math.log2(5.0)),
            weights=np.full(20, 40.0),
            contig_length=100_000,
            counts=np.full(20, 100.0),
            expected=np.full(20, 20.0),
            baseline_ploidy=1,
        )
        segs_amp = segment_and_score_genome({"chrY": amp_counts}, penalty=50.0)
        self.assertEqual(len(segs_amp), 1)
        self.assertEqual((segs_amp[0].call, segs_amp[0].copy_number), ("gain", 4))

        # Count-free Gaussian log2 fallback on haploid 4+ amplification
        cn_fb, bf_fb = _evaluate_integer_cn_bf(
            seg_ratio=2.35,
            sigma_s_sq=0.01,
            baseline_ploidy=1,
            has_counts=False,
            c_s=0.0,
            lam_s=0.0,
        )
        self.assertEqual(cn_fb, 4)
        self.assertGreater(bf_fb, 10.0)

        # Exact 3-copy haploid gain still reports CN=3
        trip_counts = replace(
            amp_counts,
            ratios=np.full(20, math.log2(3.0)),
            counts=np.full(20, 60.0),
        )
        segs_trip = segment_and_score_genome({"chrX": trip_counts}, penalty=50.0)
        self.assertEqual((segs_trip[0].call, segs_trip[0].copy_number), ("gain", 3))

    def test_mm_twin_background_aware_cn_bf_states(self) -> None:
        n_bins = 100
        starts = np.arange(n_bins, dtype=np.int64) * 5000
        ends = starts + 5000
        bg = np.full(n_bins, 0.4, dtype=np.float64)
        exp_2copy = np.full(n_bins, 20.4, dtype=np.float64)  # 0.4 bg + 20.0 (2 twins)

        # Single-twin deletion: 1 Y copy remains -> 0.4 + 10.0 = 10.4 reads/bin
        c_1del = np.full(n_bins, 10.4, dtype=np.float64)
        inp_1del = ContigSegmentationInput(
            starts=starts,
            ends=ends,
            ratios=np.log2((c_1del + 0.5) / (exp_2copy + 0.5)),
            weights=np.full(n_bins, 15.0),
            contig_length=n_bins * 5000,
            counts=c_1del,
            expected=exp_2copy,
            background_expected=bg,
            baseline_ploidy=2,
            poisson_pooled=True,
        )
        segs_1del = segment_and_score_genome(
            {"chrY": inp_1del}, penalty=50.0, mode="prenatal"
        )
        self.assertEqual(len(segs_1del), 1)
        self.assertEqual((segs_1del[0].call, segs_1del[0].copy_number), ("loss", 1))

        # Both-twin deletion: 0 Y copies remain -> 0.4 bg reads/bin
        inp_0del = replace(
            inp_1del,
            ratios=np.full(n_bins, -4.5),
            counts=bg.copy(),
        )
        segs_0del = segment_and_score_genome(
            {"chrY": inp_0del}, penalty=50.0, mode="prenatal"
        )
        self.assertEqual((segs_0del[0].call, segs_0del[0].copy_number), ("loss", 0))

        # Single-twin duplication: 3 Y copies total -> 0.4 + 30.0 = 30.4 reads/bin
        c_3dup = np.full(n_bins, 30.4, dtype=np.float64)
        inp_3dup = replace(
            inp_1del,
            ratios=np.log2((c_3dup + 0.5) / (exp_2copy + 0.5)),
            counts=c_3dup,
        )
        segs_3dup = segment_and_score_genome(
            {"chrY": inp_3dup}, penalty=50.0, mode="prenatal"
        )
        self.assertEqual((segs_3dup[0].call, segs_3dup[0].copy_number), ("gain", 3))

        # 4+ copies: 0.4 + 44.0 = 44.4 reads/bin
        c_4amp = np.full(n_bins, 44.4, dtype=np.float64)
        inp_4amp = replace(
            inp_1del,
            ratios=np.log2((c_4amp + 0.5) / (exp_2copy + 0.5)),
            counts=c_4amp,
        )
        segs_4amp = segment_and_score_genome(
            {"chrY": inp_4amp}, penalty=50.0, mode="prenatal"
        )
        self.assertEqual((segs_4amp[0].call, segs_4amp[0].copy_number), ("gain", 4))

    def test_singleton_prenatal_50pct_mosaic_chry_loss_is_not_suppressed(self) -> None:
        n_bins = 100
        starts = np.arange(n_bins, dtype=np.int64) * 5000
        ends = starts + 5000
        bg = np.full(n_bins, 0.2, dtype=np.float64)
        exp_1copy = np.full(n_bins, 20.2, dtype=np.float64)
        c_mosaic = np.full(n_bins, 10.2, dtype=np.float64)  # 50% mosaic fetal MSY loss

        inp_mosaic = ContigSegmentationInput(
            starts=starts,
            ends=ends,
            ratios=np.log2((c_mosaic + 0.5) / (exp_1copy + 0.5)),
            weights=np.full(n_bins, 15.0),
            contig_length=n_bins * 5000,
            counts=c_mosaic,
            expected=exp_1copy,
            background_expected=bg,
            baseline_ploidy=1,
            poisson_pooled=True,
        )
        segs_prenatal = segment_and_score_genome(
            {"chrY": inp_mosaic}, penalty=50.0, mode="prenatal"
        )
        self.assertEqual(len(segs_prenatal), 1)
        self.assertLess(segs_prenatal[0].zscore, -10.0)
        self.assertLess(segs_prenatal[0].q_value, 1e-10)
        self.assertEqual(segs_prenatal[0].call, "loss")
        self.assertIsNone(segs_prenatal[0].copy_number)


class TestWeightClampingAndBhFdrNanResilience(unittest.TestCase):
    def test_extreme_finite_weights_do_not_overflow_prefix_sums_or_poison_fdr(
        self,
    ) -> None:
        starts = np.arange(10, dtype=np.int64) * 5000
        ends = starts + 5000

        extreme_contig = ContigSegmentationInput(
            starts=starts,
            ends=ends,
            ratios=np.full(10, 0.01, dtype=np.float64),
            weights=np.full(10, 1e308, dtype=np.float64),
            contig_length=50_000,
        )
        cnv_contig = ContigSegmentationInput(
            starts=starts,
            ends=ends,
            ratios=np.full(10, math.log2(1.5), dtype=np.float64),
            weights=np.full(10, 200.0, dtype=np.float64),
            contig_length=50_000,
            counts=np.full(10, 30.0, dtype=np.float64),
            expected=np.full(10, 20.0, dtype=np.float64),
            baseline_ploidy=2,
        )

        segs_c1 = segment_contig(
            contig="chr1",
            starts=starts,
            ends=ends,
            ratios=np.full(10, 0.25, dtype=np.float64),
            weights=np.full(10, 1e308, dtype=np.float64),
            contig_length=50_000,
            penalty=50.0,
        )
        self.assertEqual(len(segs_c1), 1)
        self.assertAlmostEqual(segs_c1[0].ratio, 0.25, places=6)
        self.assertTrue(math.isfinite(segs_c1[0].weight))
        self.assertLessEqual(segs_c1[0].weight, 10.0 * 1e12)

        scored = segment_and_score_genome(
            {"chr1": extreme_contig, "chr2": cnv_contig}, penalty=50.0
        )
        by_contig = {s.contig: s for s in scored}
        for s in scored:
            self.assertTrue(math.isfinite(s.ratio))
            self.assertTrue(math.isfinite(s.zscore))
            self.assertTrue(math.isfinite(s.q_value))
        self.assertEqual(
            (by_contig["chr2"].call, by_contig["chr2"].copy_number), ("gain", 3)
        )
        self.assertLess(by_contig["chr2"].q_value, 0.01)

    def test_nan_zscore_segment_is_sanitized_without_poisoning_other_segments(
        self,
    ) -> None:
        starts = np.arange(4, dtype=np.int64) * 5000
        dummy = ContigSegmentationInput(
            starts=starts,
            ends=starts + 5000,
            ratios=np.zeros(4),
            weights=np.ones(4),
            contig_length=20_000,
        )
        nan_seg = _PreScoredSegment(
            contig="chr1",
            start=0,
            end=20_000,
            ratio=0.0,
            weight=1.0,
            n_usable=4,
            zscore=math.nan,
            baseline_ploidy=2,
            cand_cn=2,
            log_bf=0.0,
        )
        real_seg = _PreScoredSegment(
            contig="chr2",
            start=0,
            end=20_000,
            ratio=0.585,
            weight=200.0,
            n_usable=4,
            zscore=8.0,
            baseline_ploidy=2,
            cand_cn=3,
            log_bf=25.0,
        )
        with patch.object(
            seg_mod,
            "_segment_and_prescore_contig",
            side_effect=[([nan_seg], 4), ([real_seg], 4)],
        ):
            scored = segment_and_score_genome({"chr1": dummy, "chr2": dummy})

        by_contig = {s.contig: s for s in scored}
        self.assertEqual(by_contig["chr1"].q_value, 1.0)
        self.assertIsNone(by_contig["chr1"].call)
        self.assertLess(by_contig["chr2"].q_value, 1e-10)
        self.assertEqual(
            (by_contig["chr2"].call, by_contig["chr2"].copy_number), ("gain", 3)
        )


class TestMosaicQuadratureAndPhase3Segmentation(unittest.TestCase):
    def test_gl16_constants_readonly_and_adaptive_quadrature_matches_dense_grid(
        self,
    ) -> None:
        self.assertEqual(QUAD_NODES_16.shape, (16,))
        self.assertEqual(QUAD_WEIGHTS_16.shape, (16,))
        self.assertFalse(QUAD_NODES_16.flags["WRITEABLE"])
        self.assertFalse(QUAD_WEIGHTS_16.flags["WRITEABLE"])
        self.assertAlmostEqual(float(np.sum(QUAD_WEIGHTS_16)), 2.0, places=12)

        mu_true, sig_true = 0.28, 0.004

        def _eval_ll(m: np.ndarray) -> np.ndarray:
            return -0.5 * np.square((m - mu_true) / sig_true)

        log_ev, post_mean, post_var = integrate_bounded_loglik_gl16(
            _eval_ll,
            0.15,
            0.90,
            mode_hint=mu_true,
            peak_half_width=8.0 * sig_true,
        )
        expected_ev = math.log(math.sqrt(2.0 * math.pi) * sig_true / 0.75)
        self.assertAlmostEqual(log_ev, expected_ev, delta=1e-3)
        self.assertAlmostEqual(post_mean, mu_true, places=5)
        self.assertAlmostEqual(post_var, sig_true * sig_true, places=6)

        log_ev_tight, mean_tight, var_tight = integrate_bounded_loglik_gl16(
            _eval_ll,
            0.15,
            0.90,
            mode_hint=mu_true,
            peak_half_width=5.0 * sig_true,
        )
        self.assertAlmostEqual(log_ev_tight, expected_ev, delta=1e-5)
        self.assertAlmostEqual(mean_tight, mu_true, places=6)
        self.assertAlmostEqual(var_tight, sig_true * sig_true, places=8)

        with self.assertRaises(InvalidInputError):
            integrate_bounded_loglik_gl16(_eval_ll, 0.5, 0.5)
        with self.assertRaises(InvalidInputError):
            integrate_bounded_loglik_gl16(_eval_ll, 0.1, 0.9, mode_hint=math.nan)
        with self.assertRaises(InvalidInputError):
            integrate_bounded_loglik_gl16(_eval_ll, 0.1, 0.9, peak_half_width=-1.0)

    def test_evaluate_germline_mosaic_nb_bf_diploid_haploid_and_bounds(self) -> None:
        bf_g, mean_g, (lo_g, hi_g) = evaluate_germline_mosaic_nb_bf(
            c_s=22_500.0,
            lam_s=20_000.0,
            sigma_s_sq=1.0 / (math.log(2.0) ** 2 * 20_000.0),
            kappa_s=1.0,
            baseline_ploidy=2,
            is_gain=True,
        )
        self.assertGreater(bf_g, 20.0)
        self.assertAlmostEqual(mean_g, 0.25, delta=0.01)
        self.assertGreaterEqual(lo_g, 0.15)
        self.assertLessEqual(hi_g, 0.90)
        self.assertLess(lo_g, mean_g)
        self.assertLess(mean_g, hi_g)

        bf_h, mean_h, (lo_h, hi_h) = evaluate_germline_mosaic_nb_bf(
            c_s=3_000.0,
            lam_s=10_000.0,
            sigma_s_sq=1.0 / (math.log(2.0) ** 2 * 10_000.0),
            kappa_s=1.0,
            baseline_ploidy=1,
            is_gain=False,
        )
        self.assertGreater(bf_h, 100.0)
        self.assertAlmostEqual(mean_h, 0.70, delta=0.01)
        self.assertLess(lo_h, mean_h)
        self.assertLess(mean_h, hi_h)

        bf_lo_prior, _, _ = evaluate_germline_mosaic_nb_bf(
            c_s=22_500.0,
            lam_s=20_000.0,
            sigma_s_sq=1.0 / (math.log(2.0) ** 2 * 20_000.0),
            kappa_s=1.0,
            baseline_ploidy=2,
            is_gain=True,
            prior_log_odds=math.log(0.01),
        )
        self.assertAlmostEqual(
            bf_g - bf_lo_prior, math.log(0.05) - math.log(0.01), places=6
        )

        with self.assertRaises(InvalidInputError):
            evaluate_germline_mosaic_nb_bf(
                c_s=100.0,
                lam_s=100.0,
                sigma_s_sq=0.01,
                kappa_s=1.0,
                baseline_ploidy=3,
                is_gain=True,
            )

    def test_sys_var_log2_envelope_dyadic_clip_and_removed_qval_gate(self) -> None:
        z_alt = np.tile(np.array([-3.2, 3.2], dtype=np.float64), 32)
        infl = estimate_dyadic_inflation(z_alt, np.ones(z_alt.size, dtype=bool))
        self.assertGreater(float(infl[0]), 9.0)

        n = 200
        starts = np.arange(n, dtype=np.int64) * 50_000
        ends = starts + 50_000
        inp_no_sys = ContigSegmentationInput(
            starts=starts,
            ends=ends,
            ratios=np.full(n, 0.03, dtype=np.float64),
            weights=np.full(n, 1000.0, dtype=np.float64),
            contig_length=n * 50_000,
            counts=np.full(n, 2000.0 * 2.0**0.03),
            expected=np.full(n, 2000.0),
            sys_var_log2=0.0,
        )
        inp_with_sys = ContigSegmentationInput(
            starts=starts,
            ends=ends,
            ratios=np.full(n, 0.03, dtype=np.float64),
            weights=np.full(n, 1000.0, dtype=np.float64),
            contig_length=n * 50_000,
            counts=np.full(n, 2000.0 * 2.0**0.03),
            expected=np.full(n, 2000.0),
            sys_var_log2=1e-4,
        )
        seg_no = segment_and_score_genome({"chr1": inp_no_sys}, penalty=500.0)[0]
        seg_hi = segment_and_score_genome({"chr1": inp_with_sys}, penalty=500.0)[0]
        self.assertGreater(abs(seg_no.zscore), abs(seg_hi.zscore) * 3.0)
        self.assertAlmostEqual(
            abs(seg_hi.zscore),
            0.03 / math.sqrt(1.0 / 200_000.0 + 1e-4 + 1e-8),
            delta=0.15,
        )

        dummy = ContigSegmentationInput(
            starts=np.array([0, 5000], dtype=np.int64),
            ends=np.array([5000, 10000], dtype=np.int64),
            ratios=np.zeros(2),
            weights=np.ones(2),
            contig_length=10_000,
        )
        pre_many = [
            _PreScoredSegment(
                "chr1", i * 100, (i + 1) * 100, 0.0, 10.0, 2, 0.0, 2, 2, 0.0
            )
            for i in range(400)
        ]
        pre_hit = _PreScoredSegment(
            "chr2", 0, 10_000, 0.585, 100.0, 10, 3.1, 2, 3, 15.0
        )
        with patch.object(
            seg_mod,
            "_segment_and_prescore_contig",
            side_effect=[(pre_many, 2), ([pre_hit], 2)],
        ):
            scored = segment_and_score_genome(
                {"chr1": dummy, "chr2": dummy}, z_threshold=3.0
            )
        hit = next(s for s in scored if s.contig == "chr2")
        self.assertGreater(hit.q_value, 0.05)
        self.assertEqual((hit.call, hit.copy_number), ("gain", 3))

        rng = np.random.default_rng(42)
        n_b = 400
        st_b = np.arange(n_b, dtype=np.int64) * 100_000
        z_wave = rng.normal(0.0, 0.8, size=n_b) + 0.6 * np.sin(
            2.0 * np.pi * np.arange(n_b) / 64.0
        )
        b_auto = make_bin_result(
            BRANCH_AUTOSOMAL,
            ("chr1",) * n_b,
            st_b,
            st_b + 100_000,
            z_wave * 0.05,
            z_wave,
        )
        k35, k3 = compute_autosomal_dyadic_kappas((b_auto,))
        self.assertGreaterEqual(k35, k3)
        self.assertGreater(k35, 1.5)
        self.assertEqual(compute_autosomal_dyadic_kappas(()), (1.0, 1.0))

    def test_decoupled_mosaic_multiplicity_and_usable_mask_parity(self) -> None:
        starts = np.arange(6, dtype=np.int64) * 50_000
        ends = starts + 50_000
        inp_mixed = ContigSegmentationInput(
            starts=starts,
            ends=ends,
            ratios=np.array([0.0, np.nan, 0.0, 0.0, 0.0, np.inf], dtype=np.float64),
            weights=np.array([10.0, 10.0, 0.0, 10.0, 10.0, 10.0], dtype=np.float64),
            contig_length=300_000,
            zscores=np.array([0.0, 0.0, 0.0, np.nan, 0.0, 0.0], dtype=np.float64),
        )
        np.testing.assert_array_equal(
            _usable_mask_from_arrays(
                np.asarray(inp_mixed.ratios, dtype=np.float64),
                np.asarray(inp_mixed.weights, dtype=np.float64),
                np.asarray(inp_mixed.zscores, dtype=np.float64),
            ),
            [True, False, False, False, True, False],
        )

        # Focal 2-bin candidate with m_bf=8.0 passes in a 20-bin genome, fails in 50,000-bin genome.
        focal_seg = _PreScoredSegment(
            contig="chr1",
            start=0,
            end=100_000,
            ratio=math.log2(1.10),
            weight=2_000.0,
            n_usable=2,
            zscore=5.2,
            baseline_ploidy=2,
            cand_cn=2,
            log_bf=0.0,
            mosaic_bf=8.0,
            mosaic_fraction=0.20,
            mosaic_ci=(0.15, 0.28),
        )
        small_bg = ContigSegmentationInput(
            starts=np.arange(18, dtype=np.int64) * 50_000,
            ends=(np.arange(18, dtype=np.int64) + 1) * 50_000,
            ratios=np.zeros(18, dtype=np.float64),
            weights=np.ones(18, dtype=np.float64),
            contig_length=900_000,
        )
        small_c1 = ContigSegmentationInput(
            starts=np.array([0, 50_000], dtype=np.int64),
            ends=np.array([50_000, 100_000], dtype=np.int64),
            ratios=np.zeros(2, dtype=np.float64),
            weights=np.ones(2, dtype=np.float64),
            contig_length=100_000,
        )
        with patch.object(
            seg_mod,
            "_segment_and_prescore_contig",
            side_effect=[([focal_seg], 2), ([], 18)],
        ):
            scored_small = segment_and_score_genome(
                {"chr1": small_c1, "chr2": small_bg}, mode="germline"
            )
        self.assertEqual(scored_small[0].call, "gain")
        self.assertIsNone(scored_small[0].copy_number)
        self.assertAlmostEqual(float(scored_small[0].log_bf or 0.0), 8.0, places=6)

        large_bg = ContigSegmentationInput(
            starts=np.arange(49_998, dtype=np.int64) * 50_000,
            ends=(np.arange(49_998, dtype=np.int64) + 1) * 50_000,
            ratios=np.zeros(49_998, dtype=np.float64),
            weights=np.ones(49_998, dtype=np.float64),
            contig_length=49_998 * 50_000,
        )
        with patch.object(
            seg_mod,
            "_segment_and_prescore_contig",
            side_effect=[([focal_seg], 2), ([], 49_998)],
        ):
            scored_large = segment_and_score_genome(
                {"chr1": small_c1, "chr2": large_bg}, mode="germline"
            )
        self.assertIsNone(scored_large[0].call)
        self.assertEqual(scored_large[0].copy_number, 2)

        self.assertAlmostEqual(
            mosaic_multiplicity_log_penalty(50_000, 2), math.log(25_000.0), places=9
        )
        arb_seg = _PreScoredSegment(
            contig="chr1",
            start=0,
            end=100_000,
            ratio=math.log2(1.275),
            weight=1_000.0,
            n_usable=2,
            zscore=6.8,
            baseline_ploidy=2,
            cand_cn=3,
            log_bf=10.0,
            mosaic_bf=16.0,
            mosaic_fraction=0.55,
            mosaic_ci=(0.42, 0.68),
        )
        with patch.object(
            seg_mod,
            "_segment_and_prescore_contig",
            side_effect=[([arb_seg], 2), ([], 49_998)],
        ):
            scored_arb = segment_and_score_genome(
                {"chr1": small_c1, "chr2": large_bg}, mode="germline"
            )
        self.assertEqual(scored_arb[0].call, "gain")
        self.assertIsNone(scored_arb[0].copy_number)
        self.assertAlmostEqual(float(scored_arb[0].log_bf or 0.0), 16.0, places=6)
        self.assertAlmostEqual(
            float(scored_arb[0].mosaic_fraction or 0.0), 0.55, places=6
        )


if __name__ == "__main__":
    unittest.main()
