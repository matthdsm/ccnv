"""Regression tests for joint twin covariance, chrX fallbacks, and branch-aware origin marginals."""

from __future__ import annotations

import math
import unittest
from unittest.mock import patch

import numpy as np
from helpers import make_reference_table, make_sample_buffers
from test_prenatal_origin import _build_24band_densities

from ccnv._core import FRAG_BAND_EDGES
from ccnv.features.prenatal import _evaluate_sca_and_active_ff, predict_prenatal
from ccnv.features.prenatal_chrx import (
    SampleTrackOverrides,
    compute_chrx_dm_log_bf,
    fit_100k_exogenous_expected,
)
from ccnv.features.prenatal_origin import (
    BandPrefixSums,
    annotate_prenatal_origin_and_lod,
)
from ccnv.models import (
    BRANCH_AUTOSOMAL,
    BRANCH_FEMALE_SEX,
    BinResult,
    FragmentomicsMetadata,
    PrenatalModelMetadata,
    SegmentResult,
)
from ccnv.stats.fragmentomics import FRAG_MIN_LEN, FRAG_NUM_BINS
from ccnv.stats.prenatal_sca import (
    classify_twin_pregnancy,
    fuse_indirect_fetal_fraction,
)


def _to_hist571(probs_24: np.ndarray, total: float) -> list[int]:
    hist = np.zeros(FRAG_NUM_BINS, dtype=np.int64)
    starts = np.asarray(FRAG_BAND_EDGES[:-1], dtype=np.int64) - FRAG_MIN_LEN
    hist[starts] = np.rint(total * probs_24).astype(np.int64)
    return hist.tolist()


class TestPrenatalOriginTwinsEdgeCases(unittest.TestCase):
    """Verify joint twin likelihood, indirect guards, chrX fallbacks, and twin size BF."""

    def test_twin_joint_covariance_avoids_double_counting_shared_ffy_error(
        self,
    ) -> None:
        res_joint = classify_twin_pregnancy(
            fetal_sex="M",
            chry_score=2e-4,
            yfrac_threshold=4e-5,
            ffy=0.10,
            sigma_ffy=0.01,
            delta_x=-0.05,
            sigma_x=0.01,
            ffa=0.139,
            sigma_ffa=0.009,
            ff_size=0.139,
            sigma_size=0.009,
            active_ff=0.10,
            active_ff_se=0.01,
            active_ff_source="FFY",
            twins=False,
        )
        self.assertLess(res_joint.twin.twin_probability, 0.35)

        res_sign = classify_twin_pregnancy(
            fetal_sex="M",
            chry_score=2e-4,
            yfrac_threshold=4e-5,
            ffy=0.08,
            sigma_ffy=0.01,
            delta_x=-0.04,
            sigma_x=0.01,
            ffa=0.10,
            sigma_ffa=0.009,
            ff_size=0.10,
            sigma_size=0.009,
            active_ff=0.08,
            active_ff_se=0.01,
            active_ff_source="FFY",
            twins=True,
        )
        self.assertEqual(res_sign.twin.call, "MM")

    def test_fuse_indirect_falls_back_to_raw_shrinkage_when_info_underflows(
        self,
    ) -> None:
        f_low, se_low = fuse_indirect_fetal_fraction(
            [(0.12, 0.0, 1.1e-6, 2.0)],
            raw_shrink_preds=[(0.12, 2.0)],
        )
        self.assertAlmostEqual(f_low, 0.12, places=6)
        self.assertAlmostEqual(se_low, 2.0, places=6)

    def test_chrx_exposure_fallback_preserves_mappability_filtering(self) -> None:
        counts_100k = np.array([100.0, 100.0, 100.0, 100.0, 100.0, 10.0, 80.0])
        usable_100k = np.ones(7, dtype=np.bool_)
        contigs_100k = ["chr1", "chr1", "chr1", "chr1", "chr1", "chrX", "chrX"]
        gc_100k = np.array([0.40, 0.45, 0.50, 0.55, 0.60, math.nan, math.nan])
        map_100k = np.array([0.9, 0.9, 0.9, 0.9, 0.9, 0.2, 0.9])
        exp_fb, rx_fb = fit_100k_exogenous_expected(
            counts_100k,
            usable_100k,
            contigs_100k,
            gc_100k,
            None,
            map_100k,
            min_mappability=0.5,
        )
        self.assertEqual(float(exp_fb[5]), 0.0)
        self.assertGreater(float(exp_fb[6]), 0.0)
        self.assertAlmostEqual(float(rx_fb[0]), 0.8, places=2)

    def test_compute_chrx_dm_does_not_replace_masked_bands_with_unmasked_hist(
        self,
    ) -> None:
        p_f24, p_m24 = _build_24band_densities()
        pm = PrenatalModelMetadata(
            prenatal_bin_size=100_000,
            yfrac_threshold=0.005,
            ffy_slope=1.0,
            olm_weights=[0.1],
            olm_bias=-2.2,
            female_chrx_ratio_mean=1.0,
            female_chrx_ratio_std=0.01,
            p_fetal_density=_to_hist571(p_f24, 10_000.0),
            p_maternal_density=_to_hist571(p_m24, 10_000.0),
            alpha_dm_frag=500.0,
        )
        ref_x = make_reference_table(
            branches=[BRANCH_AUTOSOMAL, BRANCH_FEMALE_SEX],
            contigs=["chr1", "chrX"],
            starts=[0, 0],
            ends=[100_000, 100_000],
            contig_lengths={"chr1": 100_000, "chrX": 100_000},
            masked=[False, False],
            pca_mean=[1.0, 1.0],
            pca_loadings=[[0.0], [0.0]],
            mean_distance=[1.0, 1.0],
            null_mean=[0.0, 0.0],
            bio_dispersion=[0.01, 0.01],
        )
        bands_low = np.zeros((2, 24), dtype=np.uint32)
        bands_low[0] = np.rint(5_000.0 * p_m24).astype(np.uint32)
        bands_low[1, 0] = 20
        fmeta_low = FragmentomicsMetadata(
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
            hist_autosomal=_to_hist571(p_m24, 50_000.0),
            hist_chry=[0] * FRAG_NUM_BINS,
            hist_chrx=_to_hist571(p_f24, 10_000.0),
            end_motif_counts=[100] * 256,
        )
        bufs_low = make_sample_buffers(
            {"chr1": 100_000, "chrX": 100_000},
            100_000,
            [5_000, 20],
            frag_bands=bands_low,
            fragmentomics=fmeta_low,
        )
        bf_low = compute_chrx_dm_log_bf(
            bufs_low,
            ref_x,
            pm,
            (["chr1"], ["chrX"], None),
            SampleTrackOverrides(),
            0.5,
            f_auto=0.10,
        )
        self.assertIsNone(bf_low)

    def test_neutral_autosomal_marginal_excludes_custom_sex_branch_contigs(
        self,
    ) -> None:
        p_f24, p_m24 = _build_24band_densities()
        ps_custom = BandPrefixSums(
            np.vstack([np.rint(5_000.0 * p_f24), np.rint(5_000.0 * p_m24)]),
            np.array([0, 1], dtype=np.int16),
            ("X_alt", "chr21"),
            np.array([0, 0], dtype=np.int64),
            np.array([10_000_000, 10_000_000], dtype=np.int64),
        )
        segs_custom = [
            SegmentResult("X_alt", 0, 10_000_000, 0.0, 0.0, 10.0, 10, None),
            SegmentResult("chr21", 0, 10_000_000, 0.07, 6.0, 10.0, 10, "gain"),
        ]
        female_only_bin = BinResult(
            branch=BRANCH_FEMALE_SEX,
            contigs=("X_alt",),
            starts=np.array([0], dtype=np.int64),
            ends=np.array([10_000_000], dtype=np.int64),
            ratios=np.array([0.0], dtype=np.float64),
            zscores=np.array([0.0], dtype=np.float64),
            weights=np.array([10.0], dtype=np.float64),
            reference_sizes=np.array([5], dtype=np.int64),
            masked=np.array([False], dtype=np.bool_),
        )
        ann_unanchored, _, _ = annotate_prenatal_origin_and_lod(
            segs_custom,
            prefix_sums=ps_custom,
            p_fetal_density=p_f24,
            p_maternal_density=p_m24,
            active_ff=0.10,
            active_ff_se=0.01,
            sca_call="XX",
            alpha_dm_frag=500.0,
            bins=(female_only_bin,),
        )
        ann_from_name, _, _ = annotate_prenatal_origin_and_lod(
            segs_custom,
            prefix_sums=ps_custom,
            p_fetal_density=p_f24,
            p_maternal_density=p_m24,
            active_ff=0.10,
            active_ff_se=0.01,
            sca_call="XX",
            alpha_dm_frag=500.0,
            bins=None,
        )
        self.assertIsNotNone(ann_unanchored[1].frag_llr_size)
        self.assertIsNotNone(ann_from_name[1].frag_llr_size)
        self.assertNotAlmostEqual(
            float(ann_unanchored[1].frag_llr_size or 0.0),
            float(ann_from_name[1].frag_llr_size or 0.0),
            places=2,
        )

    def test_twin_frag_llr_size_marginalizes_single_twin_candidates(self) -> None:
        p_f24, p_m24 = _build_24band_densities()
        f_tot, f_low_twin = 0.22, 0.01
        phi_single = (2.0 * f_tot + f_low_twin) / (2.0 + f_low_twin)
        p_single = phi_single * p_f24 + (1.0 - phi_single) * p_m24
        ps_twin = BandPrefixSums(
            np.vstack(
                [
                    np.rint(50_000.0 * (f_tot * p_f24 + (1.0 - f_tot) * p_m24)),
                    np.rint(50_000.0 * p_single),
                ]
            ),
            np.array([0, 1], dtype=np.int16),
            ("chr1", "chr21"),
            np.array([0, 0], dtype=np.int64),
            np.array([20_000_000, 20_000_000], dtype=np.int64),
        )
        segs_twin = [
            SegmentResult("chr1", 0, 20_000_000, 0.0, 0.0, 20.0, 20, None),
            SegmentResult("chr21", 0, 20_000_000, 0.01, 5.5, 20.0, 20, "gain"),
        ]
        ann_twin, _, _ = annotate_prenatal_origin_and_lod(
            segs_twin,
            prefix_sums=ps_twin,
            p_fetal_density=p_f24,
            p_maternal_density=p_m24,
            active_ff=f_tot,
            active_ff_se=0.01,
            sca_call="XY",
            twin_min_ff=f_low_twin,
            alpha_dm_frag=5_000.0,
        )
        self.assertGreater(float(ann_twin[1].frag_llr_size or 0.0), 0.0)

    def test_mixed_sex_twin_sca_rerun_preserves_missing_ffy_as_none(self) -> None:
        ref_no_y = make_reference_table(
            branches=[
                BRANCH_AUTOSOMAL,
                BRANCH_FEMALE_SEX,
                "prenatal_autosomal",
                "prenatal_ffy",
            ],
            contigs=["chr1", "chrX", "chr1", "chrY"],
            starts=[0, 0, 0, 0],
            ends=[100_000, 100_000, 100_000, 100_000],
            contig_lengths={"chr1": 100_000, "chrX": 100_000, "chrY": 100_000},
            masked=[False, False, False, False],
            pca_mean=[1.0, 1.0, 1.0, 0.0],
            pca_loadings=[[0.0], [0.0], [0.0], [0.0]],
            mean_distance=[1.0, 1.0, 1.0, 1.0],
            null_mean=[0.0, 0.0, 0.0, 0.0],
            bio_dispersion=[0.01, 0.01, 0.01, 0.01],
            model={
                "branches": [
                    BRANCH_AUTOSOMAL,
                    BRANCH_FEMALE_SEX,
                    "prenatal_autosomal",
                    "prenatal_ffy",
                ],
                "bin_size": 100_000,
                "mode": "prenatal",
                "prenatal_bin_size": 100_000,
                "autosomal_contigs": ["chr1"],
                "sex_contigs": ["chrX", "chrY"],
                "sex_signal_contig": "chrY",
            },
        )
        pm_no_y = PrenatalModelMetadata(
            prenatal_bin_size=100_000,
            yfrac_threshold=0.0,
            ffy_slope=1.0,
            olm_weights=[0.1],
            olm_bias=-1.4,
            ffa_logit_mode=True,
            female_chrx_ratio_mean=1.0,
            female_chrx_ratio_std=0.01,
            alpha_1=-0.5,
            ffa_cal_intercept=0.0,
            ffa_cal_slope=1.0,
            ffa_cal_sigma=0.015,
        )
        meta_bytes = dict(ref_no_y.schema.metadata or {})
        meta_bytes[b"ccnv.prenatal"] = pm_no_y.encode()
        ref_no_y = ref_no_y.replace_schema_metadata(meta_bytes)
        smp_no_y = make_sample_buffers(
            {"chr1": 100_000, "chrX": 100_000},
            100_000,
            [1000, 960],
        )
        with patch(
            "ccnv.features.prenatal._evaluate_sca_and_active_ff",
            wraps=_evaluate_sca_and_active_ff,
        ) as mock_eval:
            res_no_y = predict_prenatal(smp_no_y, ref_no_y, pm_no_y, twins=True)
        self.assertEqual(res_no_y.fetal_sexes, ("F", "M"))
        self.assertGreaterEqual(mock_eval.call_count, 2)
        self.assertIsNone(mock_eval.call_args_list[-1].args[1])


if __name__ == "__main__":
    unittest.main()
