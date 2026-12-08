"""Regression tests for MSY pruning refit, degenerate FFA anchor sigma, missing densities, and FM/MM twins."""

from __future__ import annotations

import math
import unittest
from pathlib import Path

import numpy as np
import scipy.special
from helpers import make_reference_table, make_sample_table, metadata_for
from numpy.typing import NDArray
from test_prenatal_origin import _build_24band_densities

from ccnv.features.binning import bin_intervals
from ccnv.features.prenatal import fit_prenatal_models, predict_prenatal
from ccnv.features.prenatal_grid import resolve_chry_anchor_ff
from ccnv.features.prenatal_origin import (
    BandPrefixSums,
    annotate_prenatal_origin_and_lod,
)
from ccnv.models import (
    BRANCH_AUTOSOMAL,
    BRANCH_FEMALE_SEX,
    BRANCH_PRENATAL_AUTOSOMAL,
    BRANCH_PRENATAL_FFY,
    PRENATAL_METADATA_KEY,
    ArtifactKind,
    BranchFitArrays,
    FetalFractionResult,
    PrenatalModelMetadata,
    ReferenceMetadata,
    SampleBuffers,
    SamplesheetEntry,
    SCAResult,
    SegmentResult,
    assemble_reference_table,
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

    def test_resolve_chry_anchor_ff_uses_effective_ffa_sigma_when_olm_weights_zero(
        self,
    ) -> None:
        pm = PrenatalModelMetadata(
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
            c_u, e_u, lam_bg_u, eta_u, 1.0, pm, prenatal_res
        )
        self.assertGreaterEqual(f_anchor, 0.18)
        self.assertLessEqual(f_anchor, 0.22)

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
        ann, _ = annotate_prenatal_origin_and_lod(
            (seg_t21,),
            prefix_sums=ps,
            sample_bands=sample_bands,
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
        ann_mat, _ = annotate_prenatal_origin_and_lod(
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
        ann_fetal, _ = annotate_prenatal_origin_and_lod(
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


if __name__ == "__main__":
    unittest.main()
