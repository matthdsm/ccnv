"""Regression tests for ultra-low expected-count CN Bayes factors and tiny NB dispersion stability."""

from __future__ import annotations

import unittest

import numpy as np

from ccnv.stats.neighbors import LN2_SQ
from ccnv.stats.segmentation import (
    ContigSegmentationInput,
    _evaluate_integer_cn_bf,
    segment_and_score_genome,
)


class TestSegmentationEdgeCases(unittest.TestCase):
    """Verify Findings #7 integer copy-number Bayes factor invariants."""

    def test_integer_cn_bf_ultra_low_lam_eff_calls_gain_instead_of_cn0(self) -> None:
        n_bins = 10
        starts = np.arange(n_bins, dtype=np.int64) * 5_000
        ends = starts + 5_000
        segs = segment_and_score_genome(
            {
                "chr1": ContigSegmentationInput(
                    starts=starts,
                    ends=ends,
                    ratios=np.full(n_bins, 6.0, dtype=np.float64),
                    weights=np.full(n_bins, 2.77, dtype=np.float64),
                    contig_length=n_bins * 5_000,
                    zscores=np.full(n_bins, 10.0, dtype=np.float64),
                    counts=np.full(n_bins, 5.0, dtype=np.float64),
                    expected=np.full(n_bins, 0.00004, dtype=np.float64),
                )
            },
            mode="germline",
            z_threshold=3.0,
        )
        self.assertEqual(len(segs), 1)
        self.assertEqual(segs[0].call, "gain")
        self.assertGreaterEqual(segs[0].copy_number or 0, 3)

    def test_integer_cn_bf_tiny_nb_alpha_matches_poisson_limit(self) -> None:
        lam_s = 100.0
        c_s = 200.0
        sigma_pois_sq = (1.0 / lam_s) / LN2_SQ
        sigma_tiny_nb_sq = (1.0 / lam_s + 1.05e-12) / LN2_SQ

        cn_pois, bf_pois = _evaluate_integer_cn_bf(
            seg_ratio=1.0,
            sigma_s_sq=sigma_pois_sq,
            baseline_ploidy=2,
            has_counts=True,
            c_s=c_s,
            lam_s=lam_s,
        )
        cn_nb, bf_nb = _evaluate_integer_cn_bf(
            seg_ratio=1.0,
            sigma_s_sq=sigma_tiny_nb_sq,
            baseline_ploidy=2,
            has_counts=True,
            c_s=c_s,
            lam_s=lam_s,
        )
        self.assertEqual(cn_pois, 4)
        self.assertEqual(cn_nb, 4)
        self.assertLess(abs(bf_nb - bf_pois), 1e-6)


if __name__ == "__main__":
    unittest.main()
