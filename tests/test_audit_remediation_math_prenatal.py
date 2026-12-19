"""Regression tests for audit remediation in segmentation, rebinning, and prenatal modules."""

from __future__ import annotations

import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np
from helpers import make_sample_buffers

from ccnv.features._prenatal_origin_dm import (
    BandPrefixSums,
    _neutral_autosomal_motif_gc_strata,
)
from ccnv.features.prenatal_chrx import _coarsen_weighted
from ccnv.features.prenatal_grid import prepare_covariate_multipliers
from ccnv.features.prenatal_train import _fit_chry_ffy_stage
from ccnv.features.rebinning import rebin_sample_buffers
from ccnv.models import (
    PrenatalModelMetadata,
    ReferenceError,
    SegmentResult,
)
from ccnv.stats.segmentation import (
    ContigSegmentationInput,
    _segment_and_prescore_contig,
)


class TestAuditRemediationMathPrenatal(unittest.TestCase):
    def test_segment_and_prescore_contig_empty_spans_returns_pair(self) -> None:
        item = ContigSegmentationInput(
            starts=np.array([0, 5000], dtype=np.int64),
            ends=np.array([5000, 10000], dtype=np.int64),
            ratios=np.array([0.0, 0.0], dtype=np.float64),
            weights=np.array([1.0, 1.0], dtype=np.float64),
            contig_length=10_000,
            zscores=np.array([0.0, 0.0], dtype=np.float64),
            baseline_ploidy=2,
            sys_var_log2=0.0,
        )
        empty = np.empty(0, dtype=np.int64)
        with patch(
            "ccnv.stats.segmentation._segment_bin_spans", return_value=(empty, empty)
        ):
            segs, n_usable = _segment_and_prescore_contig(
                "chr1",
                item,
                penalty=1.0,
                sensitivity=0.1,
                mode="germline",
                min_size=1,
                jump=1,
                max_blacklist_gap=2_000_000,
            )
        self.assertEqual(segs, [])
        self.assertEqual(n_usable, 0)

    def test_rebin_sample_buffers_preserves_weighted_mean_mapq(self) -> None:
        # Nested 5 kb -> 10 kb
        src = replace(
            make_sample_buffers(
                {"chr1": 20000},
                bin_size=5000,
                counts=np.array([10.0, 30.0, 20.0, 0.0], dtype=np.float64),
                mapq_sums=[100, 1500, 400, 0],
            ),
            mean_mapq=np.array([10.0, 50.0, 20.0, -1.0], dtype=np.float32),
        )
        nested = rebin_sample_buffers(src, 10000)
        assert nested.mean_mapq is not None
        self.assertAlmostEqual(float(nested.mean_mapq[0]), 40.0, places=5)
        self.assertAlmostEqual(float(nested.mean_mapq[1]), 20.0, places=5)

        # Non-nested 5 kb -> 7.5 kb
        non_nested = rebin_sample_buffers(src, 7500)
        assert non_nested.mean_mapq is not None
        self.assertTrue(np.all(np.isfinite(non_nested.mean_mapq)))
        self.assertGreater(float(non_nested.mean_mapq[0]), 10.0)

    def test_motif_gc_strata_matches_contig_aliases(self) -> None:
        # Sample uses "1", segment uses "chr1"
        n_bins = 10
        motifs = np.full((n_bins, 8), 200, dtype=np.uint32)
        bufs = make_sample_buffers(
            {"1": n_bins * 5000},
            bin_size=5000,
            counts=np.full(n_bins, 100, dtype=np.uint32),
            motif_groups=motifs,
        )
        ps = BandPrefixSums.from_sample_table(bufs, channel="motif_groups")
        assert ps is not None
        seg = SegmentResult(
            contig="chr1",
            start=0,
            end=n_bins * 5000,
            ratio=0.0,
            zscore=0.0,
            weight=1.0,
            bin_count=n_bins,
            call=None,
        )
        bin_gc = np.linspace(0.30, 0.60, n_bins, dtype=np.float64)
        global_p0 = np.full(8, 0.125, dtype=np.float64)
        res = _neutral_autosomal_motif_gc_strata(
            ps,
            (seg,),
            bin_gc,
            bufs,
            None,
            global_p0,
            n_strata=5,
            min_reads=100.0,
        )
        self.assertIsNotNone(res)

    def test_motif_gc_strata_prefers_exact_contig_over_alias(self) -> None:
        # Both "1" and "chr1" exist; "1" is called (excluded), "chr1" is neutral with distinct motifs.
        n_per = 10
        m_one = np.tile(
            np.array([1000, 0, 0, 0, 0, 0, 0, 0], dtype=np.uint32), (n_per, 1)
        )
        m_chr1 = np.tile(
            np.array([0, 0, 0, 0, 0, 0, 0, 1000], dtype=np.uint32), (n_per, 1)
        )
        motifs = np.vstack([m_one, m_chr1])
        bufs = make_sample_buffers(
            {"1": n_per * 5000, "chr1": n_per * 5000},
            bin_size=5000,
            counts=np.full(2 * n_per, 100, dtype=np.uint32),
            motif_groups=motifs,
        )
        ps = BandPrefixSums.from_sample_table(bufs, channel="motif_groups")
        assert ps is not None
        seg_called = SegmentResult(
            contig="1",
            start=0,
            end=n_per * 5000,
            ratio=0.5,
            zscore=5.0,
            weight=1.0,
            bin_count=n_per,
            call="gain",
        )
        seg_neutral = SegmentResult(
            contig="chr1",
            start=0,
            end=n_per * 5000,
            ratio=0.0,
            zscore=0.0,
            weight=1.0,
            bin_count=n_per,
            call=None,
        )
        bin_gc = np.tile(np.linspace(0.30, 0.60, n_per, dtype=np.float64), 2)
        global_p0 = np.full(8, 0.125, dtype=np.float64)
        res = _neutral_autosomal_motif_gc_strata(
            ps,
            (seg_called, seg_neutral),
            bin_gc,
            bufs,
            None,
            global_p0,
            n_strata=5,
            min_reads=100.0,
        )
        self.assertIsNotNone(res)
        assert res is not None
        _, strata_p, _ = res
        # Exact "chr1" puts all mass in motif channel 7, none in channel 0 ("1").
        self.assertGreater(float(strata_p[0][7]), float(strata_p[0][0]))
        self.assertGreater(float(np.mean([p[7] for p in strata_p])), 0.99)
        self.assertLess(float(np.mean([p[0] for p in strata_p])), 0.01)

    def test_coarsen_weighted_handles_non_contiguous_destination_gaps(self) -> None:
        # Source contiguous [0,10), [10,20), [20,30); destination skips [10,20)
        src = (
            ("chrX", "chrX", "chrX"),
            np.array([0, 10, 20], dtype=np.int64),
            np.array([10, 20, 30], dtype=np.int64),
        )
        dst = (
            ("chrX", "chrX"),
            np.array([0, 20], dtype=np.int64),
            np.array([10, 30], dtype=np.int64),
        )
        vals = np.array([[1.0], [100.0], [5.0]], dtype=np.float64)
        valid = np.array([True, True, True], dtype=np.bool_)
        out = _coarsen_weighted(src, dst, vals, valid)
        self.assertAlmostEqual(float(out[0, 0]), 1.0, places=12)
        self.assertAlmostEqual(float(out[1, 0]), 5.0, places=12)

    def test_prepare_covariate_multipliers_masks_nan_gc_bins(self) -> None:
        gc = np.array([0.40, 0.50, np.nan, -1.0], dtype=np.float64)
        _, map_out = prepare_covariate_multipliers(
            gc=gc, mappability=None, n_mask=None, min_mappability=0.5, length=4
        )
        self.assertGreater(float(map_out[0]), 0.0)
        self.assertGreater(float(map_out[1]), 0.0)
        self.assertEqual(float(map_out[2]), 0.0)
        self.assertEqual(float(map_out[3]), 0.0)

    def test_prenatal_metadata_validation_and_empty_chry_rejection(self) -> None:
        base_kwargs = {
            "prenatal_bin_size": 100_000,
            "yfrac_threshold": 0.005,
            "ffy_slope": 1.0,
            "olm_weights": [0.1, 0.1],
            "olm_bias": 0.0,
            "female_chrx_ratio_mean": 1.0,
            "female_chrx_ratio_std": 0.01,
        }
        with self.assertRaisesRegex(ValueError, "ffy_slope"):
            PrenatalModelMetadata(**{**base_kwargs, "ffy_slope": 0.0})
        with self.assertRaisesRegex(ValueError, "yfrac_threshold"):
            PrenatalModelMetadata(**{**base_kwargs, "yfrac_threshold": -0.01})
        with self.assertRaisesRegex(ValueError, "band_fisher_weights"):
            PrenatalModelMetadata(**{**base_kwargs, "band_fisher_weights": [1.0] * 3})
        with self.assertRaisesRegex(ValueError, "p_fetal_density"):
            PrenatalModelMetadata(**{**base_kwargs, "p_fetal_density": [1.0] * 10})

        with self.assertRaisesRegex(ReferenceError, "prenatal_ffy"):
            _fit_chry_ffy_stage(
                counts_5k=np.ones((4, 2), dtype=np.float32),
                grid_5k=(
                    ("chr1", "chr1", "chr1", "chr1"),
                    np.array([0, 5000, 10000, 15000], dtype=np.int64),
                    np.array([5000, 10000, 15000, 20000], dtype=np.int64),
                    np.array([0, 0, 0, 0], dtype=np.int32),
                ),
                tracks=type(
                    "T", (), {"gc": None, "mappability": None, "n_mask": None}
                )(),
                min_mappability=0.5,
                auto_mask_5k=np.ones(4, dtype=np.bool_),
                chry_mask_5k=np.zeros(4, dtype=np.bool_),
                entries=(),
                labeled_ff=np.array([np.nan, np.nan]),
            )


if __name__ == "__main__":
    unittest.main()
