"""Tests for prenatal sex-chromosome centromere-split SCA concordance and 46,XY stoichiometry."""

from __future__ import annotations

import itertools
import math
import unittest

import numpy as np
from test_prenatal_origin import _build_24band_densities

from ccnv.features.prenatal_grid import estimate_msy_bio_dispersion
from ccnv.features.prenatal_origin import (
    BandPrefixSums,
    annotate_prenatal_origin_and_lod,
    classify_segment_origin_5state,
)
from ccnv.models import NUM_FRAG_BANDS, SegmentResult


class TestPrenatalSexChromosomeOriginAndConcordance(unittest.TestCase):
    def setUp(self) -> None:
        self.p_f, self.p_m = _build_24band_densities()

    def test_centromere_split_grch38_whole_chrx_loss_in_xx_flagged_sca_discordant(
        self,
    ) -> None:
        ff = 0.12
        r_loss = math.log2(1.0 - 0.5 * ff)
        xp = SegmentResult("chrX", 0, 58_500_000, r_loss, -18.0, 400.0, 11_700, "loss")
        xq = SegmentResult(
            "chrX", 61_600_000, 156_040_895, r_loss, -24.0, 650.0, 18_889, "loss"
        )
        bands = np.tile(
            np.round(40.0 * (0.5 * ff * self.p_f + (1.0 - ff) * self.p_m)).astype(
                np.uint32
            ),
            (2, 1),
        )
        ps = BandPrefixSums(
            bands,
            np.zeros(2, dtype=np.int16),
            ("chrX",),
            np.array([0, 61_600_000], dtype=np.int64),
            np.array([58_500_000, 156_040_895], dtype=np.int64),
        )
        ann, _ = annotate_prenatal_origin_and_lod(
            (xp, xq),
            prefix_sums=ps,
            p_fetal_density=self.p_f,
            p_maternal_density=self.p_m,
            active_ff=ff,
            sca_call="XX",
        )
        for seg in ann:
            self.assertTrue(seg.discordant)
            self.assertEqual(seg.discordance_reason, "SCA_DISCORDANT")
            self.assertIsNone(seg.origin_call)

    def test_centromere_split_chry_whole_call_flagged_sca_discordant(self) -> None:
        yp = SegmentResult("chrY", 2_700_000, 10_000_000, 0.95, 7.0, 30.0, 600, "gain")
        yq = SegmentResult("chrY", 13_000_000, 28_000_000, 0.95, 9.0, 45.0, 900, "gain")
        ann, _ = annotate_prenatal_origin_and_lod(
            (yp, yq), active_ff=0.12, sca_call="XY"
        )
        for seg in ann:
            self.assertTrue(seg.discordant)
            self.assertEqual(seg.discordance_reason, "SCA_DISCORDANT")
            self.assertIsNone(seg.origin_call)

    def test_centromere_split_grch38_intact_chrx_in_xy_concordant_and_skips_origin(
        self,
    ) -> None:
        ff = 0.12
        r_hemi = math.log2(1.0 - 0.5 * ff)
        xp = SegmentResult("chrX", 0, 58_500_000, r_hemi, -18.0, 400.0, 11_700, "loss")
        xq = SegmentResult(
            "chrX", 61_600_000, 156_040_895, r_hemi, -24.0, 650.0, 18_889, "loss"
        )
        phi_x = ff / (2.0 - ff)
        bands = np.tile(
            np.round(400.0 * (phi_x * self.p_f + (1.0 - phi_x) * self.p_m)).astype(
                np.uint32
            ),
            (2, 1),
        )
        ps = BandPrefixSums(
            bands,
            np.zeros(2, dtype=np.int16),
            ("chrX",),
            np.array([0, 61_600_000], dtype=np.int64),
            np.array([58_500_000, 156_040_895], dtype=np.int64),
        )
        ann_ok, _ = annotate_prenatal_origin_and_lod(
            (xp, xq),
            prefix_sums=ps,
            p_fetal_density=self.p_f,
            p_maternal_density=self.p_m,
            active_ff=ff,
            sca_call="XY",
        )
        for seg in ann_ok:
            self.assertFalse(seg.discordant)
            self.assertIsNone(seg.discordance_reason)
            self.assertIsNone(seg.origin_call)

        xp_gain = SegmentResult(
            "chrX", 0, 58_500_000, abs(r_hemi), 18.0, 400.0, 11_700, "gain"
        )
        xq_gain = SegmentResult(
            "chrX", 61_600_000, 156_040_895, abs(r_hemi), 24.0, 650.0, 18_889, "gain"
        )
        ann_gain, _ = annotate_prenatal_origin_and_lod(
            (xp_gain, xq_gain),
            prefix_sums=ps,
            p_fetal_density=self.p_f,
            p_maternal_density=self.p_m,
            active_ff=ff,
            sca_call="XY",
        )
        for seg in ann_gain:
            self.assertTrue(seg.discordant)
            self.assertEqual(seg.discordance_reason, "SCA_DISCORDANT")
            self.assertIsNone(seg.origin_call)

    def test_hemizygous_xy_focal_dmd_deletion_and_mecp2_duplication_stoichiometry(
        self,
    ) -> None:
        ff = 0.15
        phi_base = ff / (2.0 - ff)
        b_base = np.round(
            15.0 * (phi_base * self.p_f + (1.0 - phi_base) * self.p_m)
        ).astype(np.uint32)
        bands = np.tile(b_base, (2800, 1))
        # 1 Mb DMD CN=0 deletion at 0.3x WGS (~15 reads / 5 kb bin -> ~3000 reads): 100% maternal
        bands[:200] = np.round(15.0 * self.p_m).astype(np.uint32)
        # 1 Mb MECP2 CN=2 duplication: phi = 2f / (2(1-f) + 2f) = f
        bands[200:400] = np.round(
            15.0 * (ff * self.p_f + (1.0 - ff) * self.p_m)
        ).astype(np.uint32)

        starts = np.arange(2800, dtype=np.int64) * 5000
        ps = BandPrefixSums(
            bands, np.zeros(2800, dtype=np.int16), ("chrX",), starts, starts + 5000
        )

        r_dmd = 2.0 * (1.0 - ff) / (2.0 - ff)
        r_mecp2 = 2.0 / (2.0 - ff)
        seg_dmd = SegmentResult(
            "chrX", 0, 1_000_000, math.log2(r_dmd), -4.8, 1200.0, 200, "loss"
        )
        seg_mecp2 = SegmentResult(
            "chrX", 1_000_000, 2_000_000, math.log2(r_mecp2), 4.8, 1200.0, 200, "gain"
        )
        seg_rest = SegmentResult(
            "chrX", 2_000_000, 14_000_000, 0.0, 0.0, 14_000.0, 2400, None
        )

        ann, _ = annotate_prenatal_origin_and_lod(
            (seg_dmd, seg_mecp2, seg_rest),
            prefix_sums=ps,
            p_fetal_density=self.p_f,
            p_maternal_density=self.p_m,
            active_ff=ff,
            active_ff_se=0.01,
            sca_call="XY",
        )
        self.assertAlmostEqual(ann[0].expected_ratio or 0.0, math.log2(r_dmd), places=6)
        self.assertAlmostEqual(ann[0].implied_ff or 0.0, ff, places=4)
        self.assertFalse(ann[0].discordant)
        self.assertEqual(ann[0].origin_call, "FETAL_CONSTITUTIONAL")

        self.assertAlmostEqual(
            ann[1].expected_ratio or 0.0, math.log2(r_mecp2), places=6
        )
        self.assertAlmostEqual(ann[1].implied_ff or 0.0, ff, places=4)
        self.assertFalse(ann[1].discordant)
        self.assertEqual(ann[1].origin_call, "FETAL_CONSTITUTIONAL")

        # Also verify uncentered diploid-ratio DMD input (1 - ff) resolves FETAL_CONSTITUTIONAL
        seg_dmd_uncentered = SegmentResult(
            "chrX", 0, 1_000_000, math.log2(1.0 - ff), -7.5, 1200.0, 200, "loss"
        )
        ann_unc, _ = annotate_prenatal_origin_and_lod(
            (seg_dmd_uncentered, seg_rest),
            prefix_sums=ps,
            p_fetal_density=self.p_f,
            p_maternal_density=self.p_m,
            active_ff=ff,
            active_ff_se=0.01,
            sca_call="XY",
        )
        self.assertEqual(ann_unc[0].origin_call, "FETAL_CONSTITUTIONAL")

    def test_focal_deletion_inside_xy_whole_chrx_loss_reaches_origin_with_baseline_1(
        self,
    ) -> None:
        ff = 0.12
        r_hemi = math.log2(1.0 - 0.5 * ff)
        r_dmd = math.log2(1.0 - ff)
        xp_left = SegmentResult(
            "chrX", 0, 25_000_000, r_hemi, -12.0, 200.0, 5_000, "loss"
        )
        seg_dmd = SegmentResult(
            "chrX", 25_000_000, 27_000_000, r_dmd, -9.0, 600.0, 400, "loss"
        )
        xp_right = SegmentResult(
            "chrX", 27_000_000, 58_500_000, r_hemi, -14.0, 240.0, 6_300, "loss"
        )
        xq = SegmentResult(
            "chrX", 61_600_000, 156_040_895, r_hemi, -24.0, 650.0, 18_889, "loss"
        )
        phi_x = ff / (2.0 - ff)
        b_hemi = np.round(300.0 * (phi_x * self.p_f + (1.0 - phi_x) * self.p_m)).astype(
            np.uint32
        )
        b_dmd = np.round(3000.0 * self.p_m).astype(np.uint32)
        bands = np.vstack([b_hemi, b_dmd, b_hemi, b_hemi])
        ps = BandPrefixSums(
            bands,
            np.zeros(4, dtype=np.int16),
            ("chrX",),
            np.array([0, 25_000_000, 27_000_000, 61_600_000], dtype=np.int64),
            np.array([25_000_000, 27_000_000, 58_500_000, 156_040_895], dtype=np.int64),
        )
        ann, _ = annotate_prenatal_origin_and_lod(
            (xp_left, seg_dmd, xp_right, xq),
            prefix_sums=ps,
            p_fetal_density=self.p_f,
            p_maternal_density=self.p_m,
            active_ff=ff,
            active_ff_se=0.01,
            sca_call="XY",
        )
        for base_seg in (ann[0], ann[2], ann[3]):
            self.assertFalse(base_seg.discordant)
            self.assertIsNone(base_seg.discordance_reason)
            self.assertIsNone(base_seg.origin_call)
        self.assertFalse(ann[1].discordant)
        self.assertIsNone(ann[1].discordance_reason)
        self.assertAlmostEqual(ann[1].expected_ratio or 0.0, r_dmd, places=5)
        self.assertAlmostEqual(ann[1].implied_ff or 0.0, ff, places=4)
        self.assertEqual(ann[1].origin_call, "FETAL_CONSTITUTIONAL")

    def test_low_1pct_ff_focal_deletion_inside_xy_whole_chrx_loss_reaches_origin(
        self,
    ) -> None:
        ff = 0.01
        r_hemi = math.log2(1.0 - 0.5 * ff)
        r_dmd = math.log2(1.0 - ff)
        xp_left = SegmentResult(
            "chrX", 0, 25_000_000, r_hemi, -6.0, 4000.0, 5_000, "loss"
        )
        seg_dmd = SegmentResult(
            "chrX", 25_000_000, 27_000_000, r_dmd, -7.0, 8000.0, 400, "loss"
        )
        xp_right = SegmentResult(
            "chrX", 27_000_000, 58_500_000, r_hemi, -7.0, 5000.0, 6_300, "loss"
        )
        xq = SegmentResult(
            "chrX", 61_600_000, 156_040_895, r_hemi, -12.0, 12_000.0, 18_889, "loss"
        )
        phi_x = ff / (2.0 - ff)
        b_hemi = np.round(300.0 * (phi_x * self.p_f + (1.0 - phi_x) * self.p_m)).astype(
            np.uint32
        )
        b_dmd = np.round(5000.0 * self.p_m).astype(np.uint32)
        ps = BandPrefixSums(
            np.vstack([b_hemi, b_dmd, b_hemi, b_hemi]),
            np.zeros(4, dtype=np.int16),
            ("chrX",),
            np.array([0, 25_000_000, 27_000_000, 61_600_000], dtype=np.int64),
            np.array([25_000_000, 27_000_000, 58_500_000, 156_040_895], dtype=np.int64),
        )
        from unittest.mock import patch

        import ccnv.features.prenatal_origin as po_mod

        seen_kwargs: list[dict[str, object]] = []
        orig_fn = po_mod.classify_segment_origin_5state

        def _spy_origin(*args: object, **kwargs: object) -> object:
            seen_kwargs.append(dict(kwargs))
            return orig_fn(*args, **kwargs)

        with patch.object(
            po_mod, "classify_segment_origin_5state", side_effect=_spy_origin
        ):
            ann, _ = annotate_prenatal_origin_and_lod(
                (xp_left, seg_dmd, xp_right, xq),
                prefix_sums=ps,
                p_fetal_density=self.p_f,
                p_maternal_density=self.p_m,
                active_ff=ff,
                active_ff_se=0.002,
                sca_call="XY",
            )
        self.assertEqual(len(seen_kwargs), 1)
        self.assertEqual(seen_kwargs[0]["fetal_baseline_cn"], 1)
        for base_seg in (ann[0], ann[2], ann[3]):
            self.assertFalse(base_seg.discordant)
            self.assertIsNone(base_seg.discordance_reason)
            self.assertIsNone(base_seg.origin_call)
        self.assertFalse(ann[1].discordant)
        self.assertAlmostEqual(ann[1].expected_ratio or 0.0, r_dmd, places=6)
        self.assertAlmostEqual(ann[1].implied_ff or 0.0, ff, places=4)
        self.assertIsNotNone(ann[1].origin_call)

    def test_classify_segment_origin_5state_validates_fetal_baseline_cn(self) -> None:
        k = np.ones(NUM_FRAG_BANDS, dtype=np.float64) * 10.0
        bad_values: tuple[int, ...] = (0, 3, True)
        for bad_cn in bad_values:
            with self.assertRaises(ValueError):
                classify_segment_origin_5state(
                    r_obs=0.92,
                    k_band_counts=k,
                    p_fetal_24=self.p_f,
                    p_maternal_24=self.p_m,
                    p_plasma_0=0.12 * self.p_f + 0.88 * self.p_m,
                    active_ff=0.12,
                    active_ff_se=0.01,
                    is_gain=False,
                    fetal_baseline_cn=bad_cn,
                )

    def test_implied_ff_clamps_extreme_ratios_caps_at_one_and_eliminates_fisher_jump(
        self,
    ) -> None:
        bands = np.tile(np.round(200.0 * self.p_m).astype(np.uint32), (3, 1))
        ps = BandPrefixSums(
            bands,
            np.zeros(3, dtype=np.int16),
            ("chr1",),
            np.array([0, 1_000_000, 2_000_000], dtype=np.int64),
            np.array([1_000_000, 2_000_000, 3_000_000], dtype=np.int64),
        )
        seg_pos_huge = SegmentResult(
            "chr1", 0, 1_000_000, 1500.0, 25.0, 400.0, 200, "gain"
        )
        seg_neg_huge = SegmentResult(
            "chr1", 1_000_000, 2_000_000, -1500.0, -25.0, 400.0, 200, "loss"
        )
        seg_mat_amp = SegmentResult(
            "chr1", 2_000_000, 3_000_000, 1.0, 18.0, 400.0, 200, "gain"
        )
        ann_ext, _ = annotate_prenatal_origin_and_lod(
            (seg_pos_huge, seg_neg_huge, seg_mat_amp),
            prefix_sums=ps,
            p_fetal_density=self.p_f,
            p_maternal_density=self.p_m,
            active_ff=0.45,
            sca_call="XX",
        )
        for seg in ann_ext:
            self.assertAlmostEqual(seg.implied_ff or 0.0, 1.0, places=6)
            self.assertTrue(seg.discordant)
            self.assertEqual(seg.discordance_reason, "SUPER_FETAL_RATIO")

        # Verify smooth monotonic Fisher-weighted transition across 0.9999 up to 1.0 cap
        eff_grid = (0.9980, 0.9995, 0.99985, 0.99995, 1.0000, 1.2500)
        segs_grid = tuple(
            SegmentResult(
                "chr1",
                idx * 10_000,
                (idx + 1) * 10_000,
                math.log2(1.0 + 0.5 * eff),
                8.0,
                100.0,
                2,
                "gain",
            )
            for idx, eff in enumerate(eff_grid)
        )
        ann_grid, _ = annotate_prenatal_origin_and_lod(
            segs_grid,
            mu_fetal_w=2.0,
            mu_maternal_w=0.8,
            active_ff=0.10,
            sca_call="XX",
        )
        imp_vals = [float(s.implied_ff or 0.0) for s in ann_grid]
        for prev, curr in itertools.pairwise(imp_vals):
            self.assertLessEqual(prev, curr + 1e-12)
        self.assertLess(abs(imp_vals[3] - imp_vals[2]), 0.002)
        self.assertAlmostEqual(imp_vals[-2], 1.0, places=6)
        self.assertAlmostEqual(imp_vals[-1], 1.0, places=6)


class TestMsyBioDispersionCalibration(unittest.TestCase):
    def test_pure_poisson_low_pass_null_has_zero_phantom_dispersion(self) -> None:
        rng = np.random.default_rng(42)
        clean_idx = np.arange(800, dtype=np.int64)
        lam_bg = np.full(800, 0.001, dtype=np.float64)
        nm = np.zeros(800, dtype=np.float64)
        m_mask = np.ones(6, dtype=np.bool_)
        for e_val in (7.5, 12.5):
            for ffs in (np.full(6, 0.10), np.linspace(0.05, 0.18, 6)):
                exp_mat = np.full((800, 6), e_val, dtype=np.float64)
                counts = rng.poisson(exp_mat * (0.001 + 0.5 * ffs[None, :]))
                disp = estimate_msy_bio_dispersion(
                    counts, exp_mat, clean_idx, lam_bg, nm, m_mask, ffs, 1.0
                )
                self.assertEqual(float(np.median(disp)), 0.0)
                self.assertLess(float(np.percentile(disp, 95)), 0.005)

    def test_heterogeneous_yield_recovers_bio_dispersion_across_low_and_high_bins(
        self,
    ) -> None:
        rng = np.random.default_rng(42)
        ffs = np.linspace(0.10, 0.22, 10)
        e_het = np.vstack([np.full((400, 10), 25.0), np.full((400, 10), 60.0)])
        nm_het = np.concatenate([np.full(400, math.log2(0.81)), np.full(400, 1.0)])
        eta_het = np.exp2(nm_het)
        noise = np.exp(rng.normal(0.0, math.sqrt(0.04), (800, 10)) - 0.02)
        counts = rng.poisson(
            e_het * (0.001 + eta_het[:, None] * 0.5 * ffs[None, :] * noise)
        )
        disp = estimate_msy_bio_dispersion(
            counts,
            e_het,
            np.arange(800, dtype=np.int64),
            np.full(800, 0.001),
            nm_het,
            np.ones(10, dtype=np.bool_),
            ffs,
            1.0,
        )
        low_med = float(np.median(disp[:400]))
        high_med = float(np.median(disp[400:]))
        self.assertGreater(low_med, 0.02)
        self.assertLess(low_med, 0.055)
        self.assertGreater(high_med, 0.02)
        self.assertLess(high_med, 0.055)

    def test_polymorphic_gr_gr_deletion_carrier_does_not_inflate_locus_dispersion(
        self,
    ) -> None:
        rng = np.random.default_rng(42)
        ffs = np.linspace(0.10, 0.22, 10)
        exp_mat = np.full((800, 10), 60.0, dtype=np.float64)
        noise = np.exp(rng.normal(0.0, math.sqrt(0.01), (800, 10)) - 0.005)
        counts = rng.poisson(exp_mat * (0.001 + 0.5 * ffs[None, :] * noise))
        counts_del = counts.copy()
        counts_del[:32, -1] = rng.poisson(60.0 * 0.001, 32)
        disp_del = estimate_msy_bio_dispersion(
            counts_del,
            exp_mat,
            np.arange(800, dtype=np.int64),
            np.full(800, 0.001),
            np.zeros(800),
            np.ones(10, dtype=np.bool_),
            ffs,
            1.0,
        )
        self.assertLess(float(np.median(disp_del[:32])), 0.025)


if __name__ == "__main__":
    unittest.main()
