"""Calibration tests for germline repeat masking, prototype-distance variance, and mosaic multiplicity."""

from __future__ import annotations

import inspect
import math
import unittest
import warnings
from dataclasses import replace

import numpy as np
from helpers import make_branch_model

from ccnv.features.binning import compute_bin_exposure
from ccnv.features.normalization import normalize_sample_branch
from ccnv.models import BRANCH_AUTOSOMAL, InvalidInputError
from ccnv.stats.gonosome import (
    compute_prototype_distance_variance_inflation,
    detect_dispersion_outlier_bins,
)
from ccnv.stats.mosaic import (
    evaluate_germline_mosaic_nb_bf,
    mosaic_multiplicity_log_penalty,
)
from ccnv.stats.neighbors import LN2_SQ
from ccnv.stats.segmentation import (
    ContigSegmentationInput,
    segment_and_score_genome,
)


def _neutral_background_contigs(
    n_total_bins: int,
    *,
    bin_size: int,
    w_bin: float,
    lam_bin: float,
    n_contigs: int = 25,
) -> dict[str, ContigSegmentationInput]:
    """Partition neutral background bins across multiple contigs for realistic PELT speed."""
    out: dict[str, ContigSegmentationInput] = {}
    base, rem = divmod(n_total_bins, n_contigs)
    for idx in range(n_contigs):
        n_c = base + (1 if idx < rem else 0)
        starts = np.arange(n_c, dtype=np.int64) * bin_size
        out[f"chr_bg_{idx + 1}"] = ContigSegmentationInput(
            starts=starts,
            ends=starts + bin_size,
            ratios=np.zeros(n_c, dtype=np.float64),
            weights=np.full(n_c, w_bin, dtype=np.float64),
            contig_length=n_c * bin_size,
            counts=np.full(n_c, lam_bin, dtype=np.float64),
            expected=np.full(n_c, lam_bin, dtype=np.float64),
        )
    return out


class TestMosaicMultiplicityAndArbitration(unittest.TestCase):
    def test_mosaic_multiplicity_log_penalty_values_and_clamps(self) -> None:
        self.assertAlmostEqual(
            mosaic_multiplicity_log_penalty(50_000, 2), math.log(25_000.0), places=12
        )
        self.assertAlmostEqual(
            mosaic_multiplicity_log_penalty(50_000, 500), math.log(100.0), places=12
        )
        self.assertEqual(mosaic_multiplicity_log_penalty(100, 100), 0.0)
        self.assertEqual(mosaic_multiplicity_log_penalty(50, 100), 0.0)
        self.assertEqual(mosaic_multiplicity_log_penalty(0, 0), 0.0)
        self.assertAlmostEqual(
            mosaic_multiplicity_log_penalty(100, 0), math.log(100.0), places=12
        )
        self.assertGreater(
            mosaic_multiplicity_log_penalty(50_000, 2),
            mosaic_multiplicity_log_penalty(50_000, 200),
        )

    def test_two_bin_focal_z51_mosaic_rejected_in_50k_genome_while_megabase_15pct_passes(
        self,
    ) -> None:
        n_c1 = 40
        n_bg = 49_960
        bin_size = 50_000
        s1 = np.arange(n_c1, dtype=np.int64) * bin_size
        e1 = s1 + bin_size

        lam_bin = 1_500.0
        c_bin = 1_650.0
        w_bin = LN2_SQ * lam_bin
        r_ev = math.log2(c_bin / lam_bin)

        ratios_1 = np.zeros(n_c1, dtype=np.float64)
        counts_1 = np.full(n_c1, lam_bin, dtype=np.float64)
        expected_1 = np.full(n_c1, lam_bin, dtype=np.float64)
        ratios_1[20:22] = r_ev
        counts_1[20:22] = c_bin
        weights_1 = np.full(n_c1, w_bin, dtype=np.float64)

        m_bf_raw, _, _ = evaluate_germline_mosaic_nb_bf(
            c_s=2.0 * c_bin,
            lam_s=2.0 * lam_bin,
            sigma_s_sq=1.0 / (2.0 * w_bin),
            kappa_s=1.0,
            baseline_ploidy=2,
            is_gain=True,
        )
        self.assertGreater(m_bf_raw, 2.0)
        self.assertLessEqual(m_bf_raw - mosaic_multiplicity_log_penalty(50_000, 2), 2.0)

        c1_inp = ContigSegmentationInput(
            starts=s1,
            ends=e1,
            ratios=ratios_1,
            weights=weights_1,
            contig_length=n_c1 * bin_size,
            counts=counts_1,
            expected=expected_1,
        )
        bg_contigs = _neutral_background_contigs(
            n_bg, bin_size=bin_size, w_bin=w_bin, lam_bin=lam_bin
        )
        segs_50k = segment_and_score_genome(
            {"chr1": c1_inp, **bg_contigs},
            penalty=2.0,
            mode="germline",
            z_threshold=5.0,
        )
        ev_focal = [
            s for s in segs_50k if s.contig == "chr1" and s.start == 20 * bin_size
        ]
        self.assertEqual(len(ev_focal), 1)
        self.assertGreaterEqual(abs(ev_focal[0].zscore), 5.0)
        self.assertIsNone(ev_focal[0].call)

        # In contrast, a 20 Mb (400-bin) 15% mosaic in the same 50,000-bin genome passes at 1.5x.
        n_mb = 600
        s_mb = np.arange(n_mb, dtype=np.int64) * bin_size
        lam_15x = 500.0
        w_15x = LN2_SQ * lam_15x
        ratios_mb = np.zeros(n_mb, dtype=np.float64)
        counts_mb = np.full(n_mb, lam_15x, dtype=np.float64)
        expected_mb = np.full(n_mb, lam_15x, dtype=np.float64)
        ratios_mb[100:500] = math.log2(1.075)
        counts_mb[100:500] = lam_15x * 1.075
        mb_inp = ContigSegmentationInput(
            starts=s_mb,
            ends=s_mb + bin_size,
            ratios=ratios_mb,
            weights=np.full(n_mb, w_15x, dtype=np.float64),
            contig_length=n_mb * bin_size,
            counts=counts_mb,
            expected=expected_mb,
        )
        bg2_contigs = _neutral_background_contigs(
            50_000 - n_mb, bin_size=bin_size, w_bin=w_15x, lam_bin=lam_15x
        )
        segs_mb = segment_and_score_genome(
            {"chr1": mb_inp, **bg2_contigs},
            penalty=10.0,
            mode="germline",
            z_threshold=5.0,
        )
        mb_calls = [s for s in segs_mb if s.contig == "chr1" and s.call == "gain"]
        self.assertEqual(len(mb_calls), 1)
        self.assertIsNone(mb_calls[0].copy_number)
        self.assertAlmostEqual(
            float(mb_calls[0].mosaic_fraction or 0.0), 0.15, delta=0.015
        )

    def test_55pct_focal_mosaic_beats_cn3_under_decoupled_arbitration_while_true_cn3_stays_integer(
        self,
    ) -> None:
        n_c1 = 40
        n_bg = 49_960
        bin_size = 50_000
        s1 = np.arange(n_c1, dtype=np.int64) * bin_size

        # 2-bin focal 55% mosaic at lam_bin=300 (lam_s=600, c_s=765):
        # bf_int(CN=3) ~ 10.18, m_bf ~ 15.8, penalty = ln(25000) = 10.13.
        # Crucially: (m_bf - penalty) ~ 5.7 < bf_int ~ 10.18 < m_bf ~ 15.8.
        lam_bin = 300.0
        w_bin = LN2_SQ * lam_bin
        c_mos = lam_bin * 1.275
        r_mos = math.log2(1.275)

        ratios_m = np.zeros(n_c1, dtype=np.float64)
        counts_m = np.full(n_c1, lam_bin, dtype=np.float64)
        ratios_m[18:20] = r_mos
        counts_m[18:20] = c_mos

        bg_contigs = _neutral_background_contigs(
            n_bg, bin_size=bin_size, w_bin=w_bin, lam_bin=lam_bin
        )
        mos_inp = ContigSegmentationInput(
            starts=s1,
            ends=s1 + bin_size,
            ratios=ratios_m,
            weights=np.full(n_c1, w_bin, dtype=np.float64),
            contig_length=n_c1 * bin_size,
            counts=counts_m,
            expected=np.full(n_c1, lam_bin, dtype=np.float64),
        )
        segs_mos = segment_and_score_genome(
            {"chr1": mos_inp, **bg_contigs},
            penalty=2.0,
            mode="germline",
            z_threshold=5.0,
        )
        mos_hits = [s for s in segs_mos if s.contig == "chr1" and s.call == "gain"]
        self.assertEqual(len(mos_hits), 1)
        self.assertIsNone(mos_hits[0].copy_number)
        self.assertAlmostEqual(
            float(mos_hits[0].mosaic_fraction or 0.0), 0.55, delta=0.05
        )
        self.assertGreater(float(mos_hits[0].log_bf or 0.0), 12.0)

        ratios_int = np.zeros(n_c1, dtype=np.float64)
        counts_int = np.full(n_c1, lam_bin, dtype=np.float64)
        ratios_int[18:20] = math.log2(1.50)
        counts_int[18:20] = lam_bin * 1.50
        int_inp = replace(mos_inp, ratios=ratios_int, counts=counts_int)
        segs_int = segment_and_score_genome(
            {"chr1": int_inp, **bg_contigs},
            penalty=2.0,
            mode="germline",
            z_threshold=5.0,
        )
        int_hits = [s for s in segs_int if s.contig == "chr1" and s.call == "gain"]
        self.assertEqual(len(int_hits), 1)
        self.assertEqual(int_hits[0].copy_number, 3)


class TestDispersionFloorAndPrototypeDistanceInflation(unittest.TestCase):
    def test_detect_dispersion_outlier_bins_default_phi_floor_is_001_log2_sq(
        self,
    ) -> None:
        sig = inspect.signature(detect_dispersion_outlier_bins)
        self.assertEqual(sig.parameters["phi_floor"].default, 0.01)

        rng = np.random.default_rng(1234)
        n_bins, n_samples = 150, 60
        v_shot = np.full(n_bins, 0.002, dtype=np.float64)
        f_loco = np.ones(n_bins, dtype=np.float64)
        usable = np.ones(n_bins, dtype=np.bool_)

        # Clean euchromatic bins: excess log2^2 var ~ 0.0005.
        r_store = rng.normal(0.0, math.sqrt(0.0025), size=(n_bins, n_samples)).astype(
            np.float32
        )
        # Polymorphic/repeat bins with trimmed excess log2^2 var ~ 0.025 (in (0.01, 0.04)).
        r_store[10:16, :] = rng.normal(
            0.0, math.sqrt(0.035), size=(6, n_samples)
        ).astype(np.float32)
        # Single-sample rare CN=0 deletion (1%-trimmed away -> preserved).
        r_store[40:43, 0] = -4.5

        masked_default = detect_dispersion_outlier_bins(r_store, f_loco, v_shot, usable)
        masked_legacy = detect_dispersion_outlier_bins(
            r_store, f_loco, v_shot, usable, phi_floor=0.04
        )
        self.assertTrue(bool(np.all(masked_default[10:16])))
        self.assertFalse(bool(np.any(masked_legacy[10:16])))
        self.assertFalse(bool(np.any(masked_default[40:43])))
        clean = np.ones(n_bins, dtype=np.bool_)
        clean[10:16] = False
        self.assertFalse(bool(np.any(masked_default[clean])))

    def test_compute_prototype_distance_variance_inflation_guards_and_caps(
        self,
    ) -> None:
        u5 = np.ones(5, dtype=np.bool_)
        for arr, mask in (
            (np.zeros(5, dtype=np.float32), u5),
            (np.full(5, -1.0, dtype=np.float64), u5),
            (np.array([np.nan, np.inf, -np.inf, 0.0, np.nan]), u5),
            (np.array([0.1, 0.2, 0.3, 0.4, 5.0]), np.zeros(5, dtype=np.bool_)),
            (np.empty(0, dtype=np.float32), np.empty(0, dtype=np.bool_)),
        ):
            for flat_flag in (False, True):
                out = compute_prototype_distance_variance_inflation(
                    arr, mask, is_flat=flat_flag
                )
                self.assertEqual(out.dtype, np.float64)
                np.testing.assert_array_equal(out, np.ones(arr.shape[0]))

        const_d = np.array([0.5, 0.5, 0.5, 0.5, 5.0], dtype=np.float64)
        np.testing.assert_array_equal(
            compute_prototype_distance_variance_inflation(const_d, u5, is_flat=False),
            np.ones(5, dtype=np.float64),
        )

        base = np.linspace(0.8, 1.2, 41, dtype=np.float64)
        d_emp = np.concatenate([base, np.array([3.0, 50.0, np.nan, np.inf, 100.0])])
        u_emp = np.ones(d_emp.size, dtype=np.bool_)
        u_emp[-1] = False
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            g_emp = compute_prototype_distance_variance_inflation(
                d_emp, u_emp, is_flat=False
            )
        self.assertEqual(caught, [])
        np.testing.assert_array_equal(g_emp[:41], 1.0)
        self.assertGreater(float(g_emp[41]), 1.0)
        self.assertLess(float(g_emp[41]), 25.0)
        self.assertEqual(float(g_emp[42]), 25.0)
        self.assertEqual(float(g_emp[43]), 1.0)
        self.assertEqual(float(g_emp[44]), 1.0)
        self.assertEqual(float(g_emp[45]), 1.0)

        d_flat = np.array([0.05, 0.1, 0.1, 0.5, 5.0, np.nan, 10.0], dtype=np.float64)
        u_flat = np.array([True, True, True, True, True, True, False], dtype=np.bool_)
        g_flat = compute_prototype_distance_variance_inflation(
            d_flat, u_flat, is_flat=True
        )
        np.testing.assert_allclose(
            g_flat, [1.0, 1.0, 1.0, 5.0, 20.0, 1.0, 1.0], rtol=1e-12
        )

        with self.assertRaises(InvalidInputError):
            compute_prototype_distance_variance_inflation(
                np.ones(4), np.ones(5, dtype=np.bool_)
            )

    def test_cohort_bio_only_distance_inflation_preserves_01x_cn0_and_inflates_high_depth(
        self,
    ) -> None:
        n_per = 100
        n_bins = 2 * n_per
        bin_size = 5_000
        contigs = ("chr1",) * n_per + ("chr2",) * n_per
        starts = np.tile(np.arange(n_per, dtype=np.int64) * bin_size, 2)
        ends = starts + bin_size
        exposure = compute_bin_exposure(starts, ends, bin_size)

        # Smooth distance spread with 20 extreme upper-tail bins on chr1[40:60] (g_d == 25.0).
        mean_dist = np.linspace(0.9, 1.1, n_bins, dtype=np.float32)
        mean_dist[40:60] = np.float32(50.0)
        g_d = compute_prototype_distance_variance_inflation(
            mean_dist, np.ones(n_bins, dtype=np.bool_), is_flat=False
        )
        np.testing.assert_allclose(g_d[40:60], 25.0, rtol=1e-12)
        np.testing.assert_allclose(g_d[:40], 1.0, rtol=1e-12)

        # High depth (30x, lam=10_000): bio_dispersion dominates -> tail weight drops ~25x.
        counts_hi = np.full(n_bins, 10_000.0, dtype=np.float64)
        bm_hi = make_branch_model(
            contigs,
            counts_hi,
            branch=BRANCH_AUTOSOMAL,
            bin_size=bin_size,
            starts=starts,
            ends=ends,
            pca_mean=1.0,
            mean_distance=mean_dist,
            bio_dispersion=0.002,
        )
        res_hi = normalize_sample_branch(counts_hi, exposure, bm_hi, mask_repeats=1)
        w_normal = float(np.median(res_hi.weights[:35]))
        w_tail = float(np.median(res_hi.weights[40:60]))
        self.assertLess(w_tail / w_normal, 0.08)

        # Zero bio_dispersion on a tail bin still gets phi_med >= 1e-4 floor inflation.
        bm_zero_phi = replace(bm_hi, bio_dispersion=np.zeros(n_bins, dtype=np.float64))
        res_zp = normalize_sample_branch(
            counts_hi, exposure, bm_zero_phi, mask_repeats=1
        )
        self.assertLess(
            float(np.median(res_zp.weights[40:60])),
            0.25 * float(np.median(res_zp.weights[:35])),
        )

        # Ultra-low-pass (0.1x, lam=3.33): Poisson shot noise dominates -> CN=0 deletion still called!
        counts_01x = np.full(n_bins, 3.33, dtype=np.float64)
        counts_01x[40:60] = 0.0
        bm_01x_tail = make_branch_model(
            contigs,
            counts_01x,
            branch=BRANCH_AUTOSOMAL,
            bin_size=bin_size,
            starts=starts,
            ends=ends,
            pca_mean=1.0,
            mean_distance=mean_dist,
            bio_dispersion=0.0005,
        )
        bm_01x_unit = replace(
            bm_01x_tail, mean_distance=np.ones(n_bins, dtype=np.float32)
        )
        res_tail = normalize_sample_branch(
            counts_01x, exposure, bm_01x_tail, mask_repeats=1
        )
        res_unit = normalize_sample_branch(
            counts_01x, exposure, bm_01x_unit, mask_repeats=1
        )
        # Shot noise stays unscaled, so 0.1x tail weights remain > 90% of uninflated weights.
        self.assertGreater(
            float(np.median(res_tail.weights[40:60])),
            0.90 * float(np.median(res_unit.weights[40:60])),
        )
        segs_01x = segment_and_score_genome(
            {
                "chr1": ContigSegmentationInput(
                    starts=starts[:n_per],
                    ends=ends[:n_per],
                    ratios=res_tail.ratios[:n_per],
                    weights=res_tail.weights[:n_per],
                    contig_length=n_per * bin_size,
                    zscores=res_tail.zscores[:n_per],
                    counts=res_tail.counts[:n_per],
                    expected=res_tail.expected_counts[:n_per],
                ),
                "chr2": ContigSegmentationInput(
                    starts=starts[n_per:],
                    ends=ends[n_per:],
                    ratios=res_tail.ratios[n_per:],
                    weights=res_tail.weights[n_per:],
                    contig_length=n_per * bin_size,
                    zscores=res_tail.zscores[n_per:],
                    counts=res_tail.counts[n_per:],
                    expected=res_tail.expected_counts[n_per:],
                ),
            },
            penalty=5.0,
            mode="germline",
        )
        cn0_hits = [
            s
            for s in segs_01x
            if s.contig == "chr1"
            and s.call == "loss"
            and s.copy_number == 0
            and s.start <= 40 * bin_size
            and s.end >= 60 * bin_size
        ]
        self.assertEqual(len(cn0_hits), 1)

    def test_is_flat_pre_zscore_parity_keeps_zscores_and_weights_consistent(
        self,
    ) -> None:
        n_per = 40
        n_bins = 2 * n_per
        bin_size = 5_000
        contigs = ("chr1",) * n_per + ("chr2",) * n_per
        starts = np.tile(np.arange(n_per, dtype=np.int64) * bin_size, 2)
        ends = starts + bin_size
        exposure = compute_bin_exposure(starts, ends, bin_size)

        # >50% bins at 0.1 (so d_med = 0.1), subset at 0.5 (g_d = 5.0), subset at 5.0 (g_d = 20.0), one NaN.
        mean_dist = np.full(n_bins, 0.1, dtype=np.float32)
        mean_dist[10:20] = np.float32(0.5)
        mean_dist[20:25] = np.float32(5.0)
        mean_dist[5] = np.float32(np.nan)

        counts = np.full(n_bins, 200.0, dtype=np.float64)
        counts[12] = 260.0
        counts[22] = 260.0

        flat_model = make_branch_model(
            contigs=contigs,
            starts=starts,
            ends=ends,
            counts=counts,
            branch=BRANCH_AUTOSOMAL,
            proto_ids=np.zeros((n_bins, 4), dtype=np.uint16),
            mean_distance=mean_dist,
            bio_dispersion=0.0,
            bin_size=bin_size,
            is_flat=True,
        )
        res = normalize_sample_branch(counts, exposure, flat_model, mask_repeats=1)
        u = res.usable
        self.assertTrue(bool(np.all(u)))

        np.testing.assert_allclose(
            res.zscores[u],
            res.ratios[u] * np.sqrt(res.weights[u]),
            rtol=1e-12,
        )
        w_base = float(res.weights[0])
        self.assertAlmostEqual(float(res.weights[5]) / w_base, 1.0, places=5)
        self.assertAlmostEqual(float(res.weights[10]) / w_base, 1.0 / 5.0, places=5)
        self.assertAlmostEqual(float(res.weights[20]) / w_base, 1.0 / 20.0, places=5)
        self.assertAlmostEqual(
            float(res.zscores[22] / res.zscores[12]),
            math.sqrt(5.0 / 20.0),
            places=3,
        )

        self.assertIsNotNone(res.anchor)
        n_x = 12
        sx_dist = np.array([0.1] * 8 + [0.5, 0.5, 5.0, 5.0], dtype=np.float32)
        sx_counts = np.full(n_x, 200.0, dtype=np.float64)
        sx_model = make_branch_model(
            contigs=("chrX",) * n_x,
            starts=np.arange(n_x, dtype=np.int64) * bin_size,
            ends=(np.arange(n_x, dtype=np.int64) + 1) * bin_size,
            counts=sx_counts,
            branch="female_sex",
            proto_ids=np.zeros((n_x, 4), dtype=np.uint16),
            mean_distance=sx_dist,
            bio_dispersion=0.0,
            bin_size=bin_size,
            is_flat=True,
        )
        res_x = normalize_sample_branch(
            sx_counts, np.ones(n_x, dtype=np.float32), sx_model, anchor=res.anchor
        )
        ux = res_x.usable
        np.testing.assert_allclose(
            res_x.zscores[ux],
            res_x.ratios[ux] * np.sqrt(res_x.weights[ux]),
            rtol=1e-12,
        )
        self.assertAlmostEqual(
            float(res_x.weights[8] / res_x.weights[0]), 1.0 / 5.0, places=5
        )
        self.assertAlmostEqual(
            float(res_x.weights[10] / res_x.weights[0]), 1.0 / 20.0, places=5
        )

    def test_gl16_mosaic_ci_is_asymmetric_near_boundary(self) -> None:
        from ccnv.stats.mosaic import evaluate_germline_mosaic_nb_bf

        _, m_hat, (ci_lo, ci_hi) = evaluate_germline_mosaic_nb_bf(
            c_s=215.0,
            lam_s=200.0,
            sigma_s_sq=1.0 / (LN2_SQ * 200.0),
            kappa_s=1.0,
            baseline_ploidy=2,
            is_gain=True,
            min_mosaic_fraction=0.15,
            max_mosaic_fraction=0.90,
        )
        self.assertGreaterEqual(ci_lo, 0.15)
        self.assertLessEqual(ci_hi, 0.90)
        self.assertLess(m_hat - ci_lo, ci_hi - m_hat)

    def test_focal_high_amplitude_mosaic_beats_integer_without_discovery_penalty_veto(
        self,
    ) -> None:
        # Construct a 2-bin event in a large genome where:
        # bf_int > 2.0 (int_ok=True), m_bf > bf_int, and m_bf - penalty <= 2.0.
        n_c1 = 40
        n_bg = 200_000
        bin_size = 50_000
        s1 = np.arange(n_c1, dtype=np.int64) * bin_size
        lam_bin = 300.0
        w_bin = LN2_SQ * lam_bin
        ratios_m = np.zeros(n_c1, dtype=np.float64)
        counts_m = np.full(n_c1, lam_bin, dtype=np.float64)
        ratios_m[18:20] = math.log2(1.275)
        counts_m[18:20] = lam_bin * 1.275
        bg_contigs = _neutral_background_contigs(
            n_bg, bin_size=bin_size, w_bin=w_bin, lam_bin=lam_bin
        )
        mos_inp = ContigSegmentationInput(
            starts=s1,
            ends=s1 + bin_size,
            ratios=ratios_m,
            weights=np.full(n_c1, w_bin, dtype=np.float64),
            contig_length=n_c1 * bin_size,
            counts=counts_m,
            expected=np.full(n_c1, lam_bin, dtype=np.float64),
        )
        segs = segment_and_score_genome(
            {"chr1": mos_inp, **bg_contigs},
            penalty=2.0,
            mode="germline",
            z_threshold=5.0,
        )
        hits = [s for s in segs if s.contig == "chr1" and s.call == "gain"]
        self.assertEqual(len(hits), 1)
        self.assertIsNone(hits[0].copy_number)
        self.assertIsNotNone(hits[0].mosaic_fraction)


if __name__ == "__main__":
    unittest.main()
