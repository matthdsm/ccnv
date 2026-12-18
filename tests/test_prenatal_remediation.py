"""Regression tests for MSY pruning refit, degenerate FFA anchor sigma, missing densities, and FM/MM twins."""

from __future__ import annotations

import math
import unittest
from pathlib import Path

import numpy as np
import scipy.special
from helpers import (
    make_reference_table,
    make_sample_buffers,
    make_sample_table,
    metadata_for,
)
from numpy.typing import NDArray
from test_prenatal_origin import _build_24band_densities

from ccnv._core import FRAG_BAND_EDGES
from ccnv.features.binning import bin_intervals
from ccnv.features.prenatal import fit_prenatal_models, predict_prenatal
from ccnv.features.prenatal_chrx import SampleTrackOverrides, compute_chrx_dm_log_bf
from ccnv.features.prenatal_grid import resolve_chry_anchor_ff
from ccnv.features.prenatal_origin import (
    BandPrefixSums,
    anchor_dm_simplex,
    annotate_prenatal_origin_and_lod,
)
from ccnv.models import (
    BRANCH_AUTOSOMAL,
    BRANCH_FEMALE_SEX,
    BRANCH_PRENATAL_AUTOSOMAL,
    BRANCH_PRENATAL_FFY,
    NUM_FRAG_BANDS,
    PRENATAL_METADATA_KEY,
    ArtifactKind,
    BranchFitArrays,
    FetalFractionResult,
    FragmentomicsMetadata,
    PrenatalModelMetadata,
    ReferenceMetadata,
    SampleBuffers,
    SamplesheetEntry,
    SCAResult,
    SegmentResult,
    assemble_reference_table,
)
from ccnv.stats.fragmentomics import FRAG_MIN_LEN, FRAG_NUM_BINS
from ccnv.stats.prenatal_sca import (
    classify_sca_ray_4d,
    classify_twin_pregnancy,
    fuse_indirect_fetal_fraction,
)


def _build_msy_sample(
    contig_lengths: dict[str, int],
    *,
    bin_size: int = 5_000,
    diploid_depth: float = 240.0,
    is_male: bool,
    ff: float,
    ampliconic_bins: int = 5,
    ampliconic_copies: float = 8.0,
    seed: int,
) -> SampleBuffers:
    rng = np.random.default_rng(seed)
    c_list: list[str] = []
    s_list: list[int] = []
    e_list: list[int] = []
    cnt_list: list[int] = []
    for cname, clen in contig_lengths.items():
        s_arr, e_arr = bin_intervals(clen, bin_size)
        if cname == "chrY":
            if is_male:
                yield_vec = np.ones(s_arr.size, dtype=np.float64)
                yield_vec[-ampliconic_bins:] = ampliconic_copies
                lam = diploid_depth * (0.0005 + 0.5 * ff * yield_vec)
            else:
                lam = np.full(s_arr.size, diploid_depth * 0.0005, dtype=np.float64)
        elif cname == "chrX":
            mult = (1.0 - 0.5 * ff) if is_male else 1.0
            lam = np.full(s_arr.size, diploid_depth * mult, dtype=np.float64)
        else:
            lam = np.full(s_arr.size, diploid_depth, dtype=np.float64)
        draws = rng.poisson(lam).astype(np.uint32)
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


class TestPrenatalRemediation(unittest.TestCase):
    """Verify Findings #3, #5, and #6 clinical statistical fixes."""

    def test_msy_palindrome_pruning_refits_kappa_cal_and_null_mean(self) -> None:
        contig_lengths = {
            "chr1": 1_000_000,
            "chr2": 1_000_000,
            "chrX": 1_000_000,
            "chrY": 250_000,
        }
        male_ffs = (0.10, 0.12, 0.14, 0.16, 0.18, 0.20, 0.22, 0.24)
        samples: list[SampleBuffers] = []
        entries: list[SamplesheetEntry] = []
        for idx in range(8):
            samples.append(
                _build_msy_sample(contig_lengths, is_male=False, ff=0.0, seed=100 + idx)
            )
            entries.append(SamplesheetEntry(Path(f"f_{idx}.ccnv"), sex="F"))
        for idx, ff_val in enumerate(male_ffs):
            samples.append(
                _build_msy_sample(
                    contig_lengths, is_male=True, ff=ff_val, seed=200 + idx
                )
            )
            entries.append(SamplesheetEntry(Path(f"m_{idx}.ccnv"), sex="M", ff=ff_val))

        pm, prenatal_fits, _ = fit_prenatal_models(
            samples,
            entries,
            prenatal_bin_size=100_000,
            seed=42,
        )
        self.assertGreaterEqual(pm.ffy_slope, 0.90)
        self.assertLessEqual(pm.ffy_slope, 1.10)

        ffy_fit = next(f for f in prenatal_fits if f.branch == BRANCH_PRENATAL_FFY)
        surviving = ~np.asarray(ffy_fit.masked, dtype=np.bool_)
        self.assertEqual(int(np.count_nonzero(surviving)), 45)
        if ffy_fit.null_mean is None:
            self.fail("expected non-None ffy_fit.null_mean")
        self.assertLess(
            float(np.max(np.abs(np.asarray(ffy_fit.null_mean)[surviving]))), 0.10
        )

        auto_s1, auto_e1 = bin_intervals(contig_lengths["chr1"], 5_000)
        auto_s2, auto_e2 = bin_intervals(contig_lengths["chr2"], 5_000)
        fem_sx, fem_ex = bin_intervals(contig_lengths["chrX"], 5_000)
        auto_fit = BranchFitArrays(
            branch=BRANCH_AUTOSOMAL,
            contigs=(*(["chr1"] * auto_s1.size), *(["chr2"] * auto_s2.size)),
            starts=np.concatenate([auto_s1, auto_s2]),
            ends=np.concatenate([auto_e1, auto_e2]),
            masked=np.zeros(auto_s1.size + auto_s2.size, dtype=np.bool_),
            pca_mean=np.ones(auto_s1.size + auto_s2.size, dtype=np.float64),
        )
        fem_fit = BranchFitArrays(
            branch=BRANCH_FEMALE_SEX,
            contigs=tuple(["chrX"] * fem_sx.size),
            starts=fem_sx,
            ends=fem_ex,
            masked=np.zeros(fem_sx.size, dtype=np.bool_),
            pca_mean=np.ones(fem_sx.size, dtype=np.float64),
        )
        all_fits = [auto_fit, fem_fit, *prenatal_fits]
        ref_meta = ReferenceMetadata(
            bin_size=5_000,
            contig_lengths=contig_lengths,
            branches=tuple(b.branch for b in all_fits),
            mode="prenatal",
            prenatal_bin_size=100_000,
            sex_signal_contig="chrY",
            sex_cutoff=pm.yfrac_threshold,
            prenatal=pm,
        )
        ref_tbl = assemble_reference_table(
            all_fits,
            contig_order=tuple(contig_lengths.keys()),
            metadata=ref_meta.build_arrow_metadata(),
        )
        test_male = _build_msy_sample(contig_lengths, is_male=True, ff=0.20, seed=999)
        pred = predict_prenatal(test_male, ref_tbl, pm)
        if pred.ffy is None:
            self.fail("expected non-None predicted FFY")
        self.assertGreaterEqual(pred.ffy, 0.18)
        self.assertLessEqual(pred.ffy, 0.22)

    def test_resolve_chry_anchor_ff_uses_affine_calibration_and_zero_slope_guard(
        self,
    ) -> None:
        pm_zero = PrenatalModelMetadata(
            prenatal_bin_size=100_000,
            yfrac_threshold=0.002,
            ffy_slope=1.0,
            olm_weights=[0.0, 0.0],
            olm_bias=-2.442347,
            ffa_logit_mode=True,
            female_chrx_ratio_mean=1.0,
            female_chrx_ratio_std=0.015,
            alpha_1=-0.5,
            ffy_std=0.015,
            ffa_std=0.02,
        )
        self.assertEqual(pm_zero.ffa_cal_slope, 0.0)
        prenatal_res = FetalFractionResult(
            fetal_sex="M",
            active_ff=0.20,
            active_ff_source="FUSED",
            ffy=0.20,
            ffx=0.20,
            ffa=0.08,
            chrx_ratio=0.90,
            chry_score=0.01,
            yfrac_threshold=0.002,
            sca=SCAResult(
                call="XY", is_aneuploid=False, confidence=0.99, chrx_zscore=-6.6
            ),
            active_ff_se=0.012,
        )
        c_u = np.full(64, 20.0, dtype=np.float64)
        e_u = np.full(64, 200.0, dtype=np.float64)
        lam_bg_u = np.zeros(64, dtype=np.float64)
        eta_u = np.ones(64, dtype=np.float64)

        f_anchor, _ = resolve_chry_anchor_ff(
            c_u, e_u, lam_bg_u, eta_u, 1.0, pm_zero, prenatal_res
        )
        self.assertGreaterEqual(f_anchor, 0.18)
        self.assertLessEqual(f_anchor, 0.22)

        # Affine forward calibration maps shrunk ffa=0.14 (a=0.04, b=0.5) & ff_size=0.19
        # (a=0.03, b=0.8) to true f=0.20 even when FFY is depleted (partial chrY deletion).
        pm_cal = PrenatalModelMetadata(
            prenatal_bin_size=100_000,
            yfrac_threshold=0.002,
            ffy_slope=1.0,
            olm_weights=[0.4, 0.2],
            olm_bias=-1.8,
            ffa_logit_mode=True,
            female_chrx_ratio_mean=1.0,
            female_chrx_ratio_std=0.01,
            alpha_1=-0.5,
            ffy_std=0.01,
            ffa_std=0.02,
            ffa_cal_intercept=0.04,
            ffa_cal_slope=0.5,
            ffa_cal_sigma=0.006,
            ff_size_cal_intercept=0.03,
            ff_size_cal_slope=0.8,
            ff_size_cal_sigma=0.008,
        )
        res_y_del = FetalFractionResult(
            fetal_sex="M",
            active_ff=0.11,
            active_ff_source="FUSED",
            ffy=0.10,
            ffx=0.20,
            ffa=0.14,
            ff_size=0.19,
            chrx_ratio=0.90,
            chry_score=0.005,
            yfrac_threshold=0.002,
            sca=SCAResult(
                call="XY", is_aneuploid=False, confidence=0.99, chrx_zscore=-10.0
            ),
            active_ff_se=0.01,
        )
        f_cal, se_cal = resolve_chry_anchor_ff(
            c_u, e_u, lam_bg_u, eta_u, 1.0, pm_cal, res_y_del
        )
        self.assertAlmostEqual(f_cal, 0.20, delta=0.01)
        self.assertLess(se_cal, 0.015)

    def test_missing_fragment_densities_disables_dm_and_preserves_t21_fetal_call(
        self,
    ) -> None:
        n_bins = 7_000
        band_profile = np.array([0] * 9 + [80, 140, 80] + [1] * 12, dtype=np.uint32)
        sample_bands = np.tile(band_profile, (n_bins, 1))
        starts = np.arange(n_bins, dtype=np.int64) * 5_000
        ps = BandPrefixSums(
            sample_bands,
            np.zeros(n_bins, dtype=np.int16),
            ("chr21",),
            starts,
            starts + 5_000,
        )
        seg_t21 = SegmentResult(
            "chr21",
            0,
            n_bins * 5_000,
            math.log2(1.05),
            9.5,
            2500.0,
            n_bins,
            "gain",
        )
        ann, _, _ = annotate_prenatal_origin_and_lod(
            (seg_t21,),
            prefix_sums=ps,
            p_fetal_density=None,
            p_maternal_density=None,
            active_ff=0.10,
            active_ff_se=0.008,
            sca_call="XX",
        )
        self.assertTrue(
            ann[0].frag_llr_size is None or abs(ann[0].frag_llr_size) < 1e-6
        )
        self.assertNotEqual(ann[0].origin_call, "MATERNAL_MOSAIC")
        self.assertIn(ann[0].origin_call, ("FETAL_CONSTITUTIONAL", "INDETERMINATE"))

    def test_asymmetric_fm_twin_always_uses_2d_sca_and_avoids_false_xx_or_xxy(
        self,
    ) -> None:
        contig_lengths = {
            "chr1": 1_000_000,
            "chr2": 1_000_000,
            "chrX": 1_000_000,
            "chrY": 300_000,
        }
        f_tot = 0.14
        f_m = 0.035
        pm = PrenatalModelMetadata(
            prenatal_bin_size=100_000,
            yfrac_threshold=0.0005,
            ffy_slope=1.0,
            olm_weights=[1.0],
            olm_bias=float(scipy.special.logit(f_tot)),
            ffa_logit_mode=True,
            female_chrx_ratio_mean=1.0,
            female_chrx_ratio_std=0.006,
            alpha_1=-0.5,
            ffy_std=0.045,
            ffa_std=0.008,
            msy_bg_rate=0.0,
            clean_msy_bins=list(range(60)),
        )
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
                    "bin_size": 5_000,
                    "mode": "prenatal",
                    "prenatal_bin_size": 100_000,
                    "sex_signal_contig": "chrY",
                    "sex_cutoff": 0.0005,
                }
            },
        )
        metadata[PRENATAL_METADATA_KEY] = pm.encode()

        rows: list[tuple[str, str, int, int, float, list[float]]] = []
        for cn in ("chr1", "chr2"):
            s_a, e_a = bin_intervals(contig_lengths[cn], 5_000)
            rows.extend(
                (BRANCH_AUTOSOMAL, cn, int(s), int(e), 1.0, [0.0])
                for s, e in zip(s_a, e_a, strict=True)
            )
        sx, ex = bin_intervals(contig_lengths["chrX"], 5_000)
        rows.extend(
            (BRANCH_FEMALE_SEX, "chrX", int(s), int(e), 1.0, [0.0])
            for s, e in zip(sx, ex, strict=True)
        )
        for cn in ("chr1", "chr2"):
            sp, ep = bin_intervals(contig_lengths[cn], 100_000)
            rows.extend(
                (BRANCH_PRENATAL_AUTOSOMAL, cn, int(s), int(e), 0.0, [0.0])
                for s, e in zip(sp, ep, strict=True)
            )
        sy, ey = bin_intervals(contig_lengths["chrY"], 5_000)
        rows.extend(
            (BRANCH_PRENATAL_FFY, "chrY", int(s), int(e), 0.0, [0.0])
            for s, e in zip(sy, ey, strict=True)
        )

        b_col, c_col, s_col, e_col, pm_col, ld_col = (
            list(col) for col in zip(*rows, strict=True)
        )
        n_rows = len(rows)
        ref_tbl = make_reference_table(
            branches=b_col,
            contigs=c_col,
            starts=s_col,
            ends=e_col,
            contig_lengths=contig_lengths,
            pca_mean=pm_col,
            pca_loadings=ld_col,
            mean_distance=[1.0] * n_rows,
            null_mean=[0.0] * n_rows,
            bio_dispersion=[0.01] * n_rows,
            metadata=metadata,
        )

        c_s: list[str] = []
        s_s: list[int] = []
        e_s: list[int] = []
        cnt_s: list[int] = []
        base_d = 10_000.0
        for cname, clen in contig_lengths.items():
            s_arr, e_arr = bin_intervals(clen, 5_000)
            val = (
                round(base_d * 0.5 * f_m)
                if cname == "chrY"
                else (
                    round(base_d * (1.0 - 0.5 * f_m))
                    if cname == "chrX"
                    else round(base_d)
                )
            )
            c_s.extend([cname] * s_arr.size)
            s_s.extend(s_arr.tolist())
            e_s.extend(e_arr.tolist())
            cnt_s.extend([val] * s_arr.size)
        sample = SampleBuffers.from_table(
            make_sample_table(
                cnt_s,
                contigs=c_s,
                starts=s_s,
                ends=e_s,
                contig_lengths=contig_lengths,
                bin_size=5_000,
            )
        )

        res = predict_prenatal(sample, ref_tbl, pm, twins=True)
        if res.twin is None:
            self.fail("expected twin result")
        self.assertEqual(res.twin.call, "FM")
        self.assertEqual(res.sca.call, "XY")
        self.assertFalse(res.sca.is_aneuploid)

    def test_mm_twin_focal_chrx_dmd_deletion_uses_hemizygous_baseline(self) -> None:
        p_f, p_m = _build_24band_densities()
        ff_tot = 0.20
        ff_min = 0.10
        r_hemi = math.log2(1.0 - 0.5 * ff_tot)
        phi_hemi = ff_tot / (2.0 - ff_tot)
        b_hemi: NDArray[np.uint32] = np.round(
            600.0 * (phi_hemi * p_f + (1.0 - phi_hemi) * p_m)
        ).astype(np.uint32)

        xp_left = SegmentResult(
            "chrX", 0, 31_000_000, r_hemi, -16.0, 400.0, 6_200, "loss"
        )
        xp_right = SegmentResult(
            "chrX", 33_000_000, 58_500_000, r_hemi, -14.0, 350.0, 5_100, "loss"
        )
        xq = SegmentResult(
            "chrX", 61_600_000, 156_040_895, r_hemi, -28.0, 900.0, 18_889, "loss"
        )

        seg_mat_dmd = SegmentResult(
            "chrX",
            31_000_000,
            33_000_000,
            math.log2(0.50),
            -40.0,
            800.0,
            400,
            "loss",
        )
        b_mat_dmd = np.round(3000.0 * (ff_tot * p_f + (1.0 - ff_tot) * p_m)).astype(
            np.uint32
        )
        ps_mat = BandPrefixSums(
            np.vstack([b_hemi, b_mat_dmd, b_hemi, b_hemi]),
            np.zeros(4, dtype=np.int16),
            ("chrX",),
            np.array([0, 31_000_000, 33_000_000, 61_600_000], dtype=np.int64),
            np.array([31_000_000, 33_000_000, 58_500_000, 156_040_895], dtype=np.int64),
        )
        ann_mat, _, _ = annotate_prenatal_origin_and_lod(
            (xp_left, seg_mat_dmd, xp_right, xq),
            prefix_sums=ps_mat,
            p_fetal_density=p_f,
            p_maternal_density=p_m,
            active_ff=ff_tot,
            active_ff_se=0.01,
            sca_call="XY",
            twin_min_ff=ff_min,
            twin_fetal_sexes=("M", "M"),
        )
        self.assertEqual(ann_mat[1].origin_call, "MATERNAL_UNINHERITED")

        seg_fetal_dmd = SegmentResult(
            "chrX",
            31_000_000,
            33_000_000,
            math.log2(0.80),
            -12.0,
            800.0,
            400,
            "loss",
        )
        b_fetal_dmd = np.round(3000.0 * p_m).astype(np.uint32)
        ps_fetal = BandPrefixSums(
            np.vstack([b_hemi, b_fetal_dmd, b_hemi, b_hemi]),
            np.zeros(4, dtype=np.int16),
            ("chrX",),
            np.array([0, 31_000_000, 33_000_000, 61_600_000], dtype=np.int64),
            np.array([31_000_000, 33_000_000, 58_500_000, 156_040_895], dtype=np.int64),
        )
        ann_fetal, _, _ = annotate_prenatal_origin_and_lod(
            (xp_left, seg_fetal_dmd, xp_right, xq),
            prefix_sums=ps_fetal,
            p_fetal_density=p_f,
            p_maternal_density=p_m,
            active_ff=ff_tot,
            active_ff_se=0.01,
            sca_call="XY",
            twin_min_ff=ff_min,
            twin_fetal_sexes=("M", "M"),
        )
        self.assertEqual(ann_fetal[1].origin_call, "FETAL_CONSTITUTIONAL")
        self.assertAlmostEqual(ann_fetal[1].implied_ff or 0.0, ff_tot, places=3)
        self.assertFalse(ann_fetal[1].discordant)
        for whole_seg in (ann_fetal[0], ann_fetal[2], ann_fetal[3]):
            self.assertFalse(whole_seg.discordant)
            self.assertAlmostEqual(whole_seg.expected_ratio or 0.0, r_hemi, places=6)

    def test_compute_chrx_dm_log_bf_anchored_5kb_and_100kb_grids(self) -> None:
        p_f24, p_m24 = _build_24band_densities()
        p_f8 = np.array([0.24, 0.18, 0.14, 0.12, 0.10, 0.08, 0.08, 0.06], np.float64)
        p_m8 = np.array([0.08, 0.10, 0.12, 0.12, 0.14, 0.14, 0.15, 0.15], np.float64)
        f_auto = 0.12
        m_mat = f_auto / (1.0 - f_auto)
        phi_xo = f_auto / (2.0 - f_auto)
        phi_mat = (2.0 * f_auto) / ((2.0 - m_mat) * (1.0 - f_auto) + 2.0 * f_auto)

        # Long-shifted sample baseline (L1 > 0.15 away from cohort baseline)
        p0_cohort = f_auto * p_f24 + (1.0 - f_auto) * p_m24
        band_idx = np.arange(NUM_FRAG_BANDS, dtype=np.float64)
        long_tilt = np.exp(0.18 * (band_idx - 12.0))
        p0_long = p0_cohort * long_tilt
        p0_long /= float(np.sum(p0_long))
        self.assertGreater(float(np.sum(np.abs(p0_long - p0_cohort))), 0.15)
        p0_m8 = np.array([0.06, 0.09, 0.11, 0.13, 0.14, 0.15, 0.16, 0.16], np.float64)

        contig_lengths = {"chr1": 200_000, "chrX": 200_000}
        s1, e1 = bin_intervals(200_000, 5_000)
        sx, ex = bin_intervals(200_000, 5_000)
        n_a, n_x = s1.size, sx.size
        c_list = ["chr1"] * n_a + ["chrX"] * n_x
        s_list = s1.tolist() + sx.tolist()
        e_list = e1.tolist() + ex.tolist()

        pm = PrenatalModelMetadata(
            prenatal_bin_size=100_000,
            yfrac_threshold=0.005,
            ffy_slope=1.0,
            olm_weights=[0.2],
            olm_bias=-2.0,
            female_chrx_ratio_mean=1.0,
            female_chrx_ratio_std=0.01,
            p_fetal_density=p_f24.tolist(),
            p_maternal_density=p_m24.tolist(),
            p_fetal_motif_8=p_f8.tolist(),
            p_maternal_motif_8=p_m8.tolist(),
            alpha_dm_frag=10_000.0,
            alpha_dm_motif=5_000.0,
        )

        ref_5k = make_reference_table(
            branches=[BRANCH_AUTOSOMAL] * n_a + [BRANCH_FEMALE_SEX] * n_x,
            contigs=c_list,
            starts=s_list,
            ends=e_list,
            contig_lengths=contig_lengths,
            pca_mean=[1.0] * (n_a + n_x),
            pca_loadings=[[0.0]] * (n_a + n_x),
            mean_distance=[1.0] * (n_a + n_x),
            null_mean=[0.0] * (n_a + n_x),
            bio_dispersion=[0.01] * (n_a + n_x),
            model={
                "branches": [BRANCH_AUTOSOMAL, BRANCH_FEMALE_SEX],
                "bin_size": 5_000,
            },
        )
        # 100 kb reference (BRANCH_PRENATAL_AUTOSOMAL only -> tests 5 kb->100 kb containment)
        s100, e100 = bin_intervals(200_000, 100_000)
        ref_100k = make_reference_table(
            branches=[BRANCH_PRENATAL_AUTOSOMAL] * s100.size,
            contigs=["chr1"] * s100.size,
            starts=s100.tolist(),
            ends=e100.tolist(),
            contig_lengths=contig_lengths,
            pca_mean=[0.0] * s100.size,
            pca_loadings=[[0.0]] * s100.size,
            mean_distance=[1.0] * s100.size,
            null_mean=[0.0] * s100.size,
            bio_dispersion=[0.01] * s100.size,
            model={"branches": [BRANCH_PRENATAL_AUTOSOMAL], "bin_size": 100_000},
        )

        def _bands_to_hist571(probs_24: NDArray[np.float64], total: float) -> list[int]:
            hist = np.zeros(FRAG_NUM_BINS, dtype=np.int64)
            band_starts = (
                np.asarray(FRAG_BAND_EDGES[:-1], dtype=np.int64) - FRAG_MIN_LEN
            )
            hist[band_starts] = np.round(total * probs_24).astype(np.int64)
            return hist.tolist()

        def _make_bufs(phi_x: float, *, with_bands: bool = True) -> SampleBuffers:
            q_x24 = anchor_dm_simplex(p0_long, p_f24, p_m24, phi_x, f_auto)
            q_x8 = anchor_dm_simplex(p0_m8, p_f8, p_m8, phi_x, f_auto)
            b_auto = np.round(1_500.0 * p0_long).astype(np.uint32)
            b_x = np.round(1_500.0 * q_x24).astype(np.uint32)
            m_auto = np.round(1_500.0 * p0_m8).astype(np.uint32)
            m_x = np.round(1_500.0 * q_x8).astype(np.uint32)
            bands = (
                np.vstack([np.tile(b_auto, (n_a, 1)), np.tile(b_x, (n_x, 1))])
                if with_bands
                else None
            )
            motifs = (
                np.vstack([np.tile(m_auto, (n_a, 1)), np.tile(m_x, (n_x, 1))])
                if with_bands
                else None
            )
            fmeta: FragmentomicsMetadata | None = None
            if not with_bands:
                fmeta = FragmentomicsMetadata(
                    paired_end=True,
                    total_paired_fragments=60_000,
                    chromatosome_mode_bp=166.0,
                    core_shoulder_bp=143.0,
                    sizing_shift_bp=0.0,
                    self_referenced_peak_ratio=0.35,
                    dinucleosome_fraction=0.05,
                    high_mw_fraction=0.01,
                    helical_10bp_amplitude=0.04,
                    helical_10bp_phase=1.0,
                    motif_diversity_score=0.90,
                    hist_autosomal=_bands_to_hist571(p0_long, 60_000.0),
                    hist_chry=[0] * FRAG_NUM_BINS,
                    hist_chrx=_bands_to_hist571(q_x24, 60_000.0),
                    end_motif_counts=[100] * 256,
                )
            return make_sample_buffers(
                contig_lengths,
                5_000,
                [1_500] * (n_a + n_x),
                frag_bands=bands,
                motif_groups=motifs,
                fragmentomics=fmeta,
            )

        roles = (None, None, None)
        ovr = SampleTrackOverrides()
        bufs_xo = _make_bufs(phi_xo)
        bufs_mat = _make_bufs(phi_mat)
        for ref_tbl in (ref_5k, ref_100k):
            bf_xo = compute_chrx_dm_log_bf(
                bufs_xo, ref_tbl, pm, roles, ovr, 0.5, f_auto=f_auto
            )
            bf_mat = compute_chrx_dm_log_bf(
                bufs_mat, ref_tbl, pm, roles, ovr, 0.5, f_auto=f_auto
            )
            if bf_xo is None or bf_mat is None:
                self.fail("expected finite chrX DM log-BF")
            self.assertGreater(bf_xo, 5.0)
            self.assertLess(bf_mat, -5.0)

        # Fallback to hist_autosomal / hist_chrx when per-bin frag_bands is None
        bf_hist_xo = compute_chrx_dm_log_bf(
            _make_bufs(phi_xo, with_bands=False),
            ref_100k,
            pm,
            roles,
            ovr,
            0.5,
            f_auto=f_auto,
        )
        if bf_hist_xo is None:
            self.fail("expected histogram fallback chrX DM log-BF")
        self.assertGreater(bf_hist_xo, 5.0)

        self.assertIsNone(
            compute_chrx_dm_log_bf(bufs_xo, ref_5k, pm, roles, ovr, 0.5, f_auto=0.002)
        )

    def test_collapsed_zero_slope_channel_never_hijacks_y_shrink_or_se(self) -> None:
        # Active weak FFA + collapsed b=0 FF_size with tiny sigma_eps=0.005, huge raw_se=0.35
        res_with_dead = classify_sca_ray_4d(
            delta_x=0.0,
            sigma_x=0.01,
            ffy=None,
            sigma_ffy=0.005,
            ffa=0.12,
            sigma_ffa=0.03,
            ff_size=0.45,
            sigma_size=0.005,
            ffa_cal=(0.08, 0.25),
            size_cal=(0.45, 0.0),
            ffa_raw_se=0.04,
            size_raw_se=0.35,
        )
        res_without_dead = classify_sca_ray_4d(
            delta_x=0.0,
            sigma_x=0.01,
            ffy=None,
            sigma_ffy=0.005,
            ffa=0.12,
            sigma_ffa=0.03,
            ff_size=None,
            sigma_size=0.005,
            ffa_cal=(0.08, 0.25),
            size_cal=(0.45, 0.0),
            ffa_raw_se=0.04,
            size_raw_se=0.35,
        )
        self.assertEqual(res_with_dead.call, "XX")
        self.assertEqual(res_with_dead.active_ff_source, "FFA")
        self.assertAlmostEqual(
            res_with_dead.active_ff, res_without_dead.active_ff, places=8
        )
        self.assertAlmostEqual(
            res_with_dead.active_ff_se, res_without_dead.active_ff_se, places=8
        )
        self.assertTrue(0.12 < res_with_dead.active_ff < 0.16)

        # Dual-zero-slope fallback weights raw channels by OOF RMSE, not sigma_eps
        res_dual_dead = classify_sca_ray_4d(
            delta_x=0.0,
            sigma_x=0.01,
            ffy=None,
            sigma_ffy=0.005,
            ffa=0.10,
            sigma_ffa=0.03,
            ff_size=0.45,
            sigma_size=0.005,
            ffa_cal=(0.10, 0.0),
            size_cal=(0.45, 0.0),
            ffa_raw_se=0.03,
            size_raw_se=0.35,
        )
        self.assertEqual(res_dual_dead.call, "XX")
        self.assertLess(res_dual_dead.active_ff, 0.11)

        # Smooth SE continuity at b -> 0 when se_shrink > se_floor (0.08)
        _, se_zero = fuse_indirect_fetal_fraction([], [(0.10, 0.25)])
        _, se_tiny = fuse_indirect_fetal_fraction(
            [(0.10, 0.09, 1e-4, 0.03)], [(0.10, 0.25)]
        )
        self.assertAlmostEqual(se_zero, 0.25, places=6)
        self.assertAlmostEqual(se_tiny, 0.25, delta=1e-4)

        # Twin GL16 uses unshrunk (f_mle, se_mle) on weak-slope FFA instead of tightening to 0.08
        weak_twin = classify_twin_pregnancy(
            fetal_sex="M",
            chry_score=2e-4,
            yfrac_threshold=4e-5,
            ffy=0.08,
            sigma_ffy=0.005,
            delta_x=-0.04,
            sigma_x=0.008,
            ffa=0.135,
            sigma_ffa=0.03,
            ff_size=None,
            sigma_size=0.02,
            active_ff=0.08,
            active_ff_se=0.005,
            active_ff_source="FFY",
            twins=False,
            ffa_cal=(0.08, 0.25),
            ffa_raw_se=0.04,
        )
        self.assertLess(weak_twin.twin.twin_probability, 0.50)

    def test_focal_male_xy_chrx_gain_between_xy_off_and_zero_matches_frag_llr_and_origin(
        self,
    ) -> None:
        p_f, p_m = _build_24band_densities()
        ff = 0.20
        r_hemi = math.log2(1.0 - 0.5 * ff)
        r_focal_gain = (
            -0.005
        )  # xy_off (-0.152) < seg.ratio (-0.005) < 0 -> seg.call="loss", ratio_rel > 0
        self.assertTrue(r_hemi < r_focal_gain < 0.0)

        xp_left = SegmentResult(
            "chrX", 0, 31_000_000, r_hemi, -12.0, 2000.0, 6200, "loss"
        )
        seg_gain = SegmentResult(
            "chrX", 31_000_000, 33_000_000, r_focal_gain, -0.5, 400.0, 400, "loss"
        )
        xp_right = SegmentResult(
            "chrX", 33_000_000, 58_500_000, r_hemi, -12.0, 2000.0, 5100, "loss"
        )
        xq = SegmentResult(
            "chrX", 61_600_000, 156_040_895, r_hemi, -15.0, 3000.0, 18000, "loss"
        )
        auto_seg = SegmentResult("chr1", 0, 50_000_000, 0.0, 0.0, 5000.0, 10000, None)

        phi_hemi = ff / (2.0 - ff)
        b_auto = np.round(5000.0 * (ff * p_f + (1.0 - ff) * p_m)).astype(np.uint32)
        b_hemi = np.round(3000.0 * (phi_hemi * p_f + (1.0 - phi_hemi) * p_m)).astype(
            np.uint32
        )
        # Fetal focal chrX gain (CN 1 -> 2): fetal fraction on locus rises from phi_hemi to ff
        b_fetal_gain = np.round(8000.0 * (ff * p_f + (1.0 - ff) * p_m)).astype(
            np.uint32
        )
        ps = BandPrefixSums(
            np.vstack([b_auto, b_hemi, b_fetal_gain, b_hemi, b_hemi]),
            np.array([0, 1, 1, 1, 1], dtype=np.int16),
            ("chr1", "chrX"),
            np.array([0, 0, 31_000_000, 33_000_000, 61_600_000], dtype=np.int64),
            np.array(
                [50_000_000, 31_000_000, 33_000_000, 58_500_000, 156_040_895],
                dtype=np.int64,
            ),
        )
        ann, _, _ = annotate_prenatal_origin_and_lod(
            (auto_seg, xp_left, seg_gain, xp_right, xq),
            prefix_sums=ps,
            p_fetal_density=p_f,
            p_maternal_density=p_m,
            active_ff=ff,
            active_ff_se=0.01,
            sca_call="XY",
        )
        focal = ann[2]
        self.assertIsNotNone(focal.frag_llr_size)
        self.assertGreater(focal.frag_llr_size or 0.0, 0.0)
        self.assertEqual(focal.origin_call, "FETAL_CONSTITUTIONAL")
        self.assertEqual(focal.baseline_ploidy, 1)

    def test_resolve_chry_anchor_ff_empty_off_channel_guard_and_fm_se_ffx(self) -> None:
        pm = PrenatalModelMetadata(
            prenatal_bin_size=100_000,
            yfrac_threshold=0.005,
            ffy_slope=1.0,
            ffy_std=0.01,
            olm_weights=[0.0],
            olm_bias=0.10,
            ffa_cal_intercept=0.10,
            ffa_cal_slope=0.0,
            ffa_cal_sigma=0.005,
            ff_size_cal_intercept=0.10,
            ff_size_cal_slope=0.0,
            ff_size_cal_sigma=0.005,
            female_chrx_ratio_mean=1.0,
            female_chrx_ratio_std=0.012,
            alpha_1=-0.40,
        )
        n_bins = 48
        e_u = np.full(n_bins, 200.0, dtype=np.float64)
        lam_bg_u = np.zeros(n_bins, dtype=np.float64)
        eta_u = np.ones(n_bins, dtype=np.float64)
        c_u = np.full(n_bins, 200.0 * 0.5 * 0.14, dtype=np.float64)
        pr_empty = FetalFractionResult(
            fetal_sex="M",
            active_ff=0.14,
            active_ff_source="FFY",
            ffy=0.14,
            ffx=math.nan,
            ffa=0.10,
            chrx_ratio=math.nan,
            chry_score=0.01,
            yfrac_threshold=0.005,
            sca=SCAResult("XY", False, 0.99, 0.0, None),
            ff_size=None,
            active_ff_se=0.01,
        )
        f_anchor, se_anchor = resolve_chry_anchor_ff(
            c_u, e_u, lam_bg_u, eta_u, 1.0, pm, pr_empty
        )
        self.assertAlmostEqual(f_anchor, 0.14, places=6)
        self.assertAlmostEqual(se_anchor, 0.01, places=6)

    def test_twin_forward_likelihood_prevents_weak_slope_mm_flip_and_guards_edge_inputs(
        self,
    ) -> None:
        from ccnv.features.prenatal_chrx import _ref_branch_unmasked_mask
        from ccnv.features.prenatal_origin import anchored_dm_log_bf
        from ccnv.stats.prenatal_math import fit_forward_ff_calibration

        for slope in (0.0, 1e-5, 0.05, 0.15, 0.5, 1.0):
            res_mm = classify_twin_pregnancy(
                fetal_sex="M",
                chry_score=2e-4,
                yfrac_threshold=4e-5,
                ffy=0.10,
                sigma_ffy=0.008,
                delta_x=-0.05,
                sigma_x=0.008,
                ffa=0.08 + slope * 0.10,
                sigma_ffa=0.02,
                ff_size=None,
                sigma_size=0.02,
                active_ff=0.10,
                active_ff_se=0.008,
                active_ff_source="FFY",
                twins=True,
                ffa_cal=(0.08, slope),
            )
            self.assertEqual(res_mm.twin.call, "MM", msg=f"slope={slope}")
            self.assertEqual(res_mm.fetal_sexes, ("M", "M"))
            self.assertEqual(res_mm.female_ff, 0.0)

        below_mm = classify_twin_pregnancy(
            fetal_sex="M",
            chry_score=2e-4,
            yfrac_threshold=4e-5,
            ffy=0.20,
            sigma_ffy=0.008,
            delta_x=-0.10,
            sigma_x=0.008,
            ffa=0.08,
            sigma_ffa=0.02,
            ff_size=None,
            sigma_size=0.02,
            active_ff=0.20,
            active_ff_se=0.008,
            active_ff_source="FFY",
            twins=True,
            ffa_cal=(0.08, 0.15),
        )
        self.assertEqual(below_mm.twin.call, "MM")

        self.assertAlmostEqual(
            fit_forward_ff_calibration([], [], min_sigma=0.40).sigma, 0.40, places=6
        )
        self.assertAlmostEqual(
            fit_forward_ff_calibration([0.1], [0.1], min_sigma=0.40).sigma,
            0.40,
            places=6,
        )
        p_f, p_m = _build_24band_densities()
        k_nan = np.full(24, 100.0, dtype=np.float64)
        k_nan[0] = math.nan
        self.assertIsNone(
            anchored_dm_log_bf(
                k_nan, p_m, p_f, p_m, phi_num=0.1, phi_den=0.2, f_bio=0.1, alpha=100.0
            )
        )

        # Coarse 20 kb sample bin over four 5 kb ref bins: 1st unmasked, 3 masked -> masked (<50%)
        ref_fine = make_reference_table(
            branches=[BRANCH_AUTOSOMAL] * 4,
            contigs=["chr1"] * 4,
            starts=[0, 5_000, 10_000, 15_000],
            ends=[5_000, 10_000, 15_000, 20_000],
            contig_lengths={"chr1": 20_000},
            masked=[False, True, True, True],
            pca_mean=[1.0] * 4,
            pca_loadings=[[0.0]] * 4,
            mean_distance=[1.0] * 4,
            null_mean=[0.0] * 4,
            bio_dispersion=[0.01] * 4,
        )
        s_grid = (
            ["chr1"],
            np.array([0], dtype=np.int64),
            np.array([20_000], dtype=np.int64),
        )
        ref_ok, any_hit = _ref_branch_unmasked_mask(
            s_grid, ref_fine, np.array([True], dtype=np.bool_)
        )
        self.assertTrue(any_hit)
        self.assertFalse(bool(ref_ok[0]))


if __name__ == "__main__":
    unittest.main()
