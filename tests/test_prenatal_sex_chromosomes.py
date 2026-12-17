"""Tests for prenatal sex-chromosome centromere-split SCA concordance and 46,XY stoichiometry."""

from __future__ import annotations

import itertools
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pyarrow as pa
from helpers import make_reference_table, make_sample_table, metadata_for
from numpy.typing import NDArray
from test_prenatal_origin import _build_24band_densities

from ccnv.features.binning import bin_intervals, build_coordinate_grid
from ccnv.features.cohort import load_and_assemble_cohort
from ccnv.features.prenatal import predict_prenatal
from ccnv.features.prenatal_chrx import fit_100k_exogenous_expected
from ccnv.features.prenatal_grid import (
    SampleTrackOverrides,
    coarsen_covariates_to_100k,
    compute_100k_profiles,
    estimate_msy_bio_dispersion,
)
from ccnv.features.prenatal_origin import (
    BandPrefixSums,
    annotate_prenatal_origin_and_lod,
    classify_segment_origin_5state,
)
from ccnv.features.rebinning import rebin_sample_buffers
from ccnv.io.parquet import write_sample_parquet
from ccnv.models import (
    BRANCH_AUTOSOMAL,
    BRANCH_FEMALE_SEX,
    BRANCH_PRENATAL_AUTOSOMAL,
    BRANCH_PRENATAL_FFY,
    NUM_FRAG_BANDS,
    PRENATAL_METADATA_KEY,
    ArtifactKind,
    PrenatalModelMetadata,
    ReferenceConfig,
    ReferenceMetadata,
    SampleBuffers,
    SamplesheetEntry,
    SegmentResult,
)
from ccnv.reference import build_reference_table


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
        ann, _, _ = annotate_prenatal_origin_and_lod(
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
        ann, _, _ = annotate_prenatal_origin_and_lod(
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
        ann_ok, _, _ = annotate_prenatal_origin_and_lod(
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
        ann_gain, _, _ = annotate_prenatal_origin_and_lod(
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

        ann, _, _ = annotate_prenatal_origin_and_lod(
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
        ann_unc, _, _ = annotate_prenatal_origin_and_lod(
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
        ann, _, _ = annotate_prenatal_origin_and_lod(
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
            ann, _, _ = annotate_prenatal_origin_and_lod(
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
        ann_ext, _, _ = annotate_prenatal_origin_and_lod(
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
        ann_grid, _, _ = annotate_prenatal_origin_and_lod(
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


def _build_chrx_prenatal_ref(
    *,
    contig_lengths: dict[str, int],
    bin_size: int = 5_000,
    prenatal_bin_size: int = 100_000,
    with_gc: bool = True,
    with_map: bool = True,
    female_chrx_ratio_mean: float = 1.0,
) -> tuple[
    pa.Table,
    PrenatalModelMetadata,
    dict[str, NDArray[np.float64]],
    dict[str, NDArray[np.float64]],
]:
    rng = np.random.default_rng(123)
    gc_by_c: dict[str, NDArray[np.float64]] = {}
    map_by_c: dict[str, NDArray[np.float64]] = {}
    for cname, clen in contig_lengths.items():
        s_arr, _ = bin_intervals(clen, bin_size)
        gc_by_c[cname] = rng.uniform(0.36, 0.56, size=s_arr.size)
        map_by_c[cname] = rng.uniform(0.88, 1.00, size=s_arr.size)

    rows_b: list[str] = []
    rows_c: list[str] = []
    rows_s: list[int] = []
    rows_e: list[int] = []
    rows_gc: list[float] = []
    rows_map: list[float] = []
    rows_pca_mean: list[float] = []

    def _append_branch(
        bname: str, cnames: tuple[str, ...], step: int, pmean: float
    ) -> None:
        for cn in cnames:
            s_arr, e_arr = bin_intervals(contig_lengths[cn], step)
            for idx in range(s_arr.size):
                rows_b.append(bname)
                rows_c.append(cn)
                rows_s.append(int(s_arr[idx]))
                rows_e.append(int(e_arr[idx]))
                if step == bin_size:
                    rows_gc.append(float(gc_by_c[cn][idx]) if with_gc else -1.0)
                    rows_map.append(float(map_by_c[cn][idx]) if with_map else -1.0)
                else:
                    rows_gc.append(-1.0)
                    rows_map.append(-1.0)
                rows_pca_mean.append(pmean)

    _append_branch(BRANCH_AUTOSOMAL, ("chr1", "chr2"), bin_size, 1.0)
    _append_branch(BRANCH_FEMALE_SEX, ("chrX",), bin_size, 1.0)
    _append_branch(BRANCH_PRENATAL_AUTOSOMAL, ("chr1", "chr2"), prenatal_bin_size, 0.0)
    _append_branch(BRANCH_PRENATAL_FFY, ("chrY",), bin_size, 0.001)

    n_chry = bin_intervals(contig_lengths["chrY"], bin_size)[0].size
    pm_kwargs: dict[str, object] = {
        "prenatal_bin_size": prenatal_bin_size,
        "yfrac_threshold": 0.002,
        "ffy_slope": 1.0,
        "olm_weights": [0.0],
        "olm_bias": -1.386294,
        "ffa_logit_mode": True,
        "female_chrx_ratio_mean": female_chrx_ratio_mean,
        "female_chrx_ratio_std": 0.015,
        "alpha_1": -0.5,
        "ffy_std": 0.02,
        "ffa_std": 0.25,
        "msy_bg_rate": 0.001,
        "clean_msy_bins": list(range(n_chry)),
    }
    pm = PrenatalModelMetadata.from_dict(pm_kwargs)
    branches_list = [
        BRANCH_AUTOSOMAL,
        BRANCH_FEMALE_SEX,
        BRANCH_PRENATAL_AUTOSOMAL,
        BRANCH_PRENATAL_FFY,
    ]
    metadata = metadata_for(
        ArtifactKind.REFERENCE,
        contig_lengths=contig_lengths,
        values={
            "model": {
                "branches": branches_list,
                "bin_size": bin_size,
                "mode": "prenatal",
                "prenatal_bin_size": prenatal_bin_size,
                "sex_signal_contig": "chrY",
                "sex_cutoff": 0.002,
            }
        },
    )
    metadata[PRENATAL_METADATA_KEY] = pm.encode()
    n_rows = len(rows_b)
    ref_tbl = make_reference_table(
        branches=rows_b,
        contigs=rows_c,
        starts=rows_s,
        ends=rows_e,
        contig_lengths=contig_lengths,
        gc=rows_gc,
        mappability=rows_map,
        pca_mean=rows_pca_mean,
        pca_loadings=[[0.0]] * n_rows,
        mean_distance=[1.0] * n_rows,
        null_mean=[0.0] * n_rows,
        bio_dispersion=[0.01] * n_rows,
        metadata=metadata,
    )
    return ref_tbl, pm, gc_by_c, map_by_c


def _simulate_chrx_sample(
    contig_lengths: dict[str, int],
    gc_by_c: dict[str, NDArray[np.float64]],
    map_by_c: dict[str, NDArray[np.float64]],
    *,
    bin_size: int = 5_000,
    auto_depth: float = 1.0,
    chrx_mult: float = 1.0,
    chry_mult: float = 0.0,
    seed: int = 1,
) -> SampleBuffers:
    rng = np.random.default_rng(seed)
    c_list: list[str] = []
    s_list: list[int] = []
    e_list: list[int] = []
    cnt_list: list[int] = []
    for cname, clen in contig_lengths.items():
        s_arr, e_arr = bin_intervals(clen, bin_size)
        gc_wave = np.exp(0.9 * (gc_by_c[cname] - 0.45))
        mult = chrx_mult if cname == "chrX" else (chry_mult if cname == "chrY" else 1.0)
        lam = auto_depth * mult * map_by_c[cname] * gc_wave
        draws = rng.poisson(np.maximum(lam, 0.0)).astype(np.uint32)
        c_list.extend([cname] * s_arr.size)
        s_list.extend(s_arr.tolist())
        e_list.extend(e_arr.tolist())
        cnt_list.extend(draws.tolist())
    return SampleBuffers.from_table(
        make_sample_table(
            cnt_list,
            contigs=c_list,
            starts=s_list,
            ends=e_list,
            contig_lengths=contig_lengths,
            bin_size=bin_size,
        )
    )


class TestPrenatalChrxNormalization(unittest.TestCase):
    """Regression tests for zero-inclusive covariate chrX ratio and 100 kb N-gap invariance."""

    def test_compute_covariate_chrx_ratio_low_depth_xy_not_zero_truncated(
        self,
    ) -> None:
        contig_lengths = {
            "chr1": 6_000_000,
            "chr2": 6_000_000,
            "chrX": 6_000_000,
            "chrY": 1_000_000,
        }
        ref_tbl, pm, gc_by_c, map_by_c = _build_chrx_prenatal_ref(
            contig_lengths=contig_lengths,
        )
        true_ff = 0.20
        ffx_vals: list[float] = []
        xy_calls = 0
        for idx in range(20):
            sample = _simulate_chrx_sample(
                contig_lengths,
                gc_by_c,
                map_by_c,
                auto_depth=1.0,
                chrx_mult=1.0 - 0.5 * true_ff,
                chry_mult=0.5 * true_ff,
                seed=500 + idx,
            )
            res = predict_prenatal(sample, ref_tbl, pm)
            ffx_vals.append(float(res.ffx))
            if res.sca.call == "XY":
                xy_calls += 1

        mean_ffx = float(np.mean(ffx_vals))
        self.assertGreaterEqual(mean_ffx, 0.15)
        self.assertLessEqual(mean_ffx, 0.25)
        self.assertGreaterEqual(xy_calls, 18)

    def test_compute_covariate_chrx_ratio_biological_offset_xx_no_double_count(
        self,
    ) -> None:
        contig_lengths = {
            "chr1": 2_000_000,
            "chr2": 2_000_000,
            "chrX": 2_000_000,
            "chrY": 500_000,
        }
        bio_x = 0.94
        _, _, gc_by_c, map_by_c = _build_chrx_prenatal_ref(
            contig_lengths=contig_lengths,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            fasta_path = root / "ref.fa"
            rng_seq = np.random.default_rng(77)
            with fasta_path.open("w", encoding="utf-8") as fh:
                for cname, clen in contig_lengths.items():
                    fh.write(f">{cname}\n")
                    s_arr, e_arr = bin_intervals(clen, 5_000)
                    chunks: list[str] = []
                    for idx, gc_frac in enumerate(gc_by_c[cname]):
                        width = int(e_arr[idx] - s_arr[idx])
                        n_gc = round(float(gc_frac) * width)
                        bases = np.array(
                            ["G"] * n_gc + ["A"] * (width - n_gc), dtype="<U1"
                        )
                        rng_seq.shuffle(bases)
                        chunks.append("".join(bases.tolist()))
                    fh.write("".join(chunks) + "\n")

            entries: list[SamplesheetEntry] = []
            for idx in range(10):
                is_male = idx >= 5
                ff = 0.16 if is_male else 0.0
                sample = _simulate_chrx_sample(
                    contig_lengths,
                    gc_by_c,
                    {c: np.ones_like(v) for c, v in map_by_c.items()},
                    auto_depth=60.0,
                    chrx_mult=bio_x * (1.0 - 0.5 * ff),
                    chry_mult=(0.5 * ff) if is_male else 0.001,
                    seed=800 + idx,
                )
                spath = root / f"cohort_{idx}.ccnv"
                write_sample_parquet(sample.to_table(), spath)
                entries.append(
                    SamplesheetEntry(
                        filepath=spath,
                        sex="M" if is_male else "F",
                        ff=ff if is_male else None,
                    )
                )

            cohort = load_and_assemble_cohort(tuple(entries), target_bin_size=5_000)
            ref_tbl = build_reference_table(
                cohort,
                ReferenceConfig(
                    entries=tuple(entries),
                    prefix=root / "prenatal_ref",
                    bin_size=5_000,
                    prenatal_bin_size=100_000,
                    mode="prenatal",
                    gc=fasta_path,
                ),
            )
            ref_meta = ReferenceMetadata.from_schema(ref_tbl.schema)
            pm = ref_meta.prenatal
            if pm is None:
                self.fail("expected prenatal metadata on prenatal reference")
            self.assertFalse(hasattr(pm, "female_chrx_cov_mean"))

            xx_test = _simulate_chrx_sample(
                contig_lengths,
                gc_by_c,
                {c: np.ones_like(v) for c, v in map_by_c.items()},
                auto_depth=250.0,
                chrx_mult=bio_x,
                chry_mult=0.0005,
                seed=999,
            )
            xx_100k = rebin_sample_buffers(xx_test, 100_000)
            c100, s100, e100, _ = build_coordinate_grid(contig_lengths, 100_000)
            u100, gc100, gcq100, map100 = coarsen_covariates_to_100k(
                c100,
                s100,
                e100,
                reference_table=ref_tbl,
                sample_meta=xx_test.meta,
            )
            _, rx_100k = fit_100k_exogenous_expected(
                xx_100k.count.astype(np.float64)[:, np.newaxis],
                u100,
                c100,
                gc100,
                gcq100,
                map100,
                starts_100k=s100,
                ends_100k=e100,
            )
            self.assertLess(abs(float(rx_100k[0]) - pm.female_chrx_ratio_mean), 0.015)
            res_xx = predict_prenatal(xx_test, ref_tbl, pm)
            self.assertLess(abs(res_xx.ffx), 0.03)
            self.assertEqual(res_xx.sca.call, "XX")

            # T13/T18/T21 exclusion: spiking chr21 by 1.5x leaves rx_100k invariant
            t21_contigs = ["chr1"] * 10 + ["chr21"] * 10 + ["chrX"] * 10
            t21_starts = np.tile(np.arange(10, dtype=np.int64) * 100_000, 3)
            t21_ends = t21_starts + 100_000
            u_t21 = np.ones(30, dtype=np.bool_)
            gc_t21 = np.linspace(0.38, 0.56, 30, dtype=np.float64)
            c_base = np.full((30, 1), 1000.0, dtype=np.float64)
            c_t21 = c_base.copy()
            c_t21[10:20, 0] *= 1.5
            _, rx_eup = fit_100k_exogenous_expected(
                c_base,
                u_t21,
                t21_contigs,
                gc_t21,
                None,
                None,
                starts_100k=t21_starts,
                ends_100k=t21_ends,
            )
            _, rx_t21 = fit_100k_exogenous_expected(
                c_t21,
                u_t21,
                t21_contigs,
                gc_t21,
                None,
                None,
                starts_100k=t21_starts,
                ends_100k=t21_ends,
            )
            self.assertAlmostEqual(float(rx_eup[0]), float(rx_t21[0]), places=6)

    def test_fit_100k_exogenous_gc_only_reference_ignores_negative_map_sentinel(
        self,
    ) -> None:
        contig_lengths = {
            "chr1": 1_000_000,
            "chr2": 1_000_000,
            "chrX": 1_000_000,
            "chrY": 500_000,
        }
        ref_tbl, _, gc_by_c, map_by_c = _build_chrx_prenatal_ref(
            contig_lengths=contig_lengths,
            with_gc=True,
            with_map=False,
        )
        sample = _simulate_chrx_sample(
            contig_lengths,
            gc_by_c,
            {c: np.ones_like(v) for c, v in map_by_c.items()},
            auto_depth=40.0,
            chrx_mult=1.0,
            chry_mult=0.0,
            seed=321,
        )
        sample_100k = rebin_sample_buffers(sample, 100_000)
        c100, s100, e100, _ = build_coordinate_grid(contig_lengths, 100_000)
        u_no, gc_no, gcq_no, map_no = coarsen_covariates_to_100k(
            c100, s100, e100, reference_table=ref_tbl, sample_meta=sample.meta
        )
        exp_no, rx_no = fit_100k_exogenous_expected(
            sample_100k.count.astype(np.float64)[:, np.newaxis],
            u_no,
            c100,
            gc_no,
            gcq_no,
            map_no,
            starts_100k=s100,
            ends_100k=e100,
        )
        self.assertTrue(bool(np.all(np.isfinite(exp_no))))
        self.assertTrue(math.isfinite(float(rx_no[0])))

        map_ovr = np.concatenate([map_by_c[c] for c in contig_lengths])
        gc_q_ovr = np.full((map_ovr.size, 8), 0.125, dtype=np.float32)
        u_ov, gc_ov, gcq_ov, map_ov = coarsen_covariates_to_100k(
            c100,
            s100,
            e100,
            reference_table=ref_tbl,
            sample_meta=sample.meta,
            overrides=SampleTrackOverrides(mappability=map_ovr, gc_quantiles=gc_q_ovr),
        )
        self.assertIsNotNone(gcq_ov)
        exp_ov, rx_ov = fit_100k_exogenous_expected(
            sample_100k.count.astype(np.float64)[:, np.newaxis],
            u_ov,
            c100,
            gc_ov,
            gcq_ov,
            map_ov,
            starts_100k=s100,
            ends_100k=e100,
        )
        self.assertTrue(bool(np.all(np.isfinite(exp_ov))))
        self.assertTrue(math.isfinite(float(rx_ov[0])))

    def test_compute_100k_profiles_chrx_depth_invariant_across_ngaps(self) -> None:
        rng = np.random.default_rng(42)
        n_auto = 10_000
        n_x = 1_560
        contigs = ["chr1"] * n_auto + ["chrX"] * n_x
        starts = np.concatenate(
            [
                np.arange(n_auto, dtype=np.int64) * 100_000,
                np.arange(n_x, dtype=np.int64) * 100_000,
            ]
        )
        ends = starts + 100_000
        auto_mask = np.array([c == "chr1" for c in contigs], dtype=np.bool_)
        chrx_mask = ~auto_mask

        counts_mat = np.column_stack(
            [
                rng.poisson(6.0, size=n_auto + n_x).astype(np.float64),
                rng.poisson(600.0, size=n_auto + n_x).astype(np.float64),
            ]
        )
        ngap_rows = slice(n_auto + 100, n_auto + 147)
        counts_mat[ngap_rows, :] = 0.0

        _, chrx_ratios = compute_100k_profiles(
            counts_mat,
            contigs,
            starts,
            ends,
            100_000,
            auto_mask,
            chrx_mask,
        )
        self.assertLess(abs(float(chrx_ratios[0]) - float(chrx_ratios[1])), 0.02)

        contig_lengths = {
            "chr1": 10_000_000,
            "chr2": 10_000_000,
            "chrX": 20_000_000,
            "chrY": 500_000,
        }
        ref_no_gc, pm, _, _ = _build_chrx_prenatal_ref(
            contig_lengths=contig_lengths,
            with_gc=False,
            with_map=False,
        )
        n_bins_5k = sum(
            bin_intervals(clen, 5_000)[0].size for clen in contig_lengths.values()
        )
        x_offset = (
            bin_intervals(contig_lengths["chr1"], 5_000)[0].size
            + bin_intervals(contig_lengths["chr2"], 5_000)[0].size
        )
        n_mask_5k = np.zeros(n_bins_5k, dtype=np.bool_)
        n_mask_5k[x_offset + 200 : x_offset + 320] = True

        def _make_ngap_sample(reads_per_5k: float, seed: int) -> SampleBuffers:
            rng_s = np.random.default_rng(seed)
            c_list: list[str] = []
            s_list: list[int] = []
            e_list: list[int] = []
            cnts: list[int] = []
            for cname, clen in contig_lengths.items():
                s_a, e_a = bin_intervals(clen, 5_000)
                c_list.extend([cname] * s_a.size)
                s_list.extend(s_a.tolist())
                e_list.extend(e_a.tolist())
                draws = (
                    np.zeros(s_a.size, dtype=np.uint32)
                    if cname == "chrY"
                    else rng_s.poisson(reads_per_5k, size=s_a.size).astype(np.uint32)
                )
                cnts.extend(draws.tolist())
            cnt_arr = np.asarray(cnts, dtype=np.uint32)
            cnt_arr[n_mask_5k] = 0
            return SampleBuffers.from_table(
                make_sample_table(
                    cnt_arr.tolist(),
                    contigs=c_list,
                    starts=s_list,
                    ends=e_list,
                    contig_lengths=contig_lengths,
                    bin_size=5_000,
                )
            )

        res_low = predict_prenatal(
            _make_ngap_sample(0.3, seed=101),
            ref_no_gc,
            pm,
            sample_n_mask_override=n_mask_5k,
        )
        res_high = predict_prenatal(
            _make_ngap_sample(30.0, seed=102),
            ref_no_gc,
            pm,
            sample_n_mask_override=n_mask_5k,
        )
        self.assertLess(abs(res_low.chrx_ratio - res_high.chrx_ratio), 0.02)


if __name__ == "__main__":
    unittest.main()
