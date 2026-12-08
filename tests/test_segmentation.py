"""Regression tests for MM twin/mosaic chrY calling, haploid CN 4+, weight clamping, and BH-FDR."""

from __future__ import annotations

import math
import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np
from helpers import segment_contig

import ccnv.stats.segmentation as seg_mod
from ccnv.stats.segmentation import (
    ContigSegmentationInput,
    _evaluate_integer_cn_bf,
    _PreScoredSegment,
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
            side_effect=[[nan_seg], [real_seg]],
        ):
            scored = segment_and_score_genome({"chr1": dummy, "chr2": dummy})

        by_contig = {s.contig: s for s in scored}
        self.assertEqual(by_contig["chr1"].q_value, 1.0)
        self.assertIsNone(by_contig["chr1"].call)
        self.assertLess(by_contig["chr2"].q_value, 1e-10)
        self.assertEqual(
            (by_contig["chr2"].call, by_contig["chr2"].copy_number), ("gain", 3)
        )


if __name__ == "__main__":
    unittest.main()
