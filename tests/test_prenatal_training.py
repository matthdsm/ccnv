"""Unit tests for prenatal training 6x CV reduction, clean-row PCA, and 5 kb vectorization."""

from __future__ import annotations

import math
import unittest
import warnings
from pathlib import Path
from unittest.mock import patch

import numpy as np
import scipy.special
from helpers import make_reference_table, make_sample_buffers

import ccnv.features.prenatal_train as prenatal_train_mod
import ccnv.stats.regression as reg_mod
from ccnv.features.binning import bin_intervals, build_coordinate_grid
from ccnv.features.cohort import validate_cohort
from ccnv.features.fragmentomics import fit_cohort_fragmentomics_model
from ccnv.features.prenatal import fit_prenatal_models
from ccnv.features.prenatal_chrx import (
    coarsen_covariates_to_100k,
    fit_100k_exogenous_expected,
)
from ccnv.features.prenatal_grid import resolve_contig_masks
from ccnv.features.prenatal_train import _ChryFfyFit, _fit_auto_ffa_stage
from ccnv.models import (
    BRANCH_AUTOSOMAL,
    BRANCH_PRENATAL_AUTOSOMAL,
    BRANCH_PRENATAL_FFY,
    BranchFitArrays,
    FragmentomicsMetadata,
    InvalidInputError,
    SampleBuffers,
    SamplesheetEntry,
)
from ccnv.stats.fragmentomics import FRAG_MIN_LEN, FRAG_NUM_BINS
from ccnv.stats.prenatal_math import PoissonFFYModel, compute_autosomal_density
from ccnv.stats.regression import LogitEnsembleFit


def _make_prenatal_sample(
    contig_lengths: dict[str, int],
    *,
    bin_size: int = 5_000,
    is_male: bool,
    ff: float,
    chry_counts_override: tuple[int, ...] | None = None,
    auto_outlier_scale: float = 1.0,
    seed: int,
) -> SampleBuffers:
    rng = np.random.default_rng(seed)
    contigs, starts, _, _ = build_coordinate_grid(contig_lengths, bin_size)
    c_arr = np.asarray(contigs, dtype=str)
    n_bins = int(starts.size)
    grid_pos = np.linspace(0.0, 2.0 * np.pi, n_bins)
    wave = 1.0 + (0.8 * ff - 0.08) * np.sin(grid_pos)
    lam = np.full(n_bins, 40.0, dtype=np.float64) * wave
    if auto_outlier_scale != 1.0:
        lam[c_arr == "chr1"] *= auto_outlier_scale
    if is_male:
        lam[c_arr == "chrX"] = 40.0 * (1.0 - 0.5 * ff)
    else:
        lam[c_arr == "chrX"] = 40.0
    counts = rng.poisson(np.maximum(lam, 0.05)).astype(np.uint32)
    chry_idx = np.flatnonzero(c_arr == "chrY")
    if chry_counts_override is not None:
        counts[chry_idx] = np.asarray(chry_counts_override, dtype=np.uint32)
    elif is_male:
        male_tot = max(8, round(120.0 * (0.008 + 0.5 * ff)))
        base_y, rem_y = divmod(male_tot, int(chry_idx.size))
        y_vals = np.full(chry_idx.size, base_y, dtype=np.uint32)
        y_vals[:rem_y] += 1
        counts[chry_idx] = y_vals
    else:
        y_vals = np.zeros(chry_idx.size, dtype=np.uint32)
        y_vals[0] = np.uint32(1)
        counts[chry_idx] = y_vals
    return make_sample_buffers(
        contig_lengths,
        bin_size,
        counts,
        fragmentomics=None,
    )


class TestPrenatalTraining(unittest.TestCase):
    def test_fit_prenatal_models_skips_nested_inner_oof_and_excludes_quarantined_from_pca(
        self,
    ) -> None:
        contig_lengths = {
            "chr1": 1_000_000,
            "chr2": 1_000_000,
            "chr3": 1_000_000,
            "chrX": 1_000_000,
            "chrY": 15_000,
        }
        clean_samples: list[SampleBuffers] = []
        clean_entries: list[SamplesheetEntry] = []

        for idx in range(6):
            clean_samples.append(
                _make_prenatal_sample(
                    contig_lengths, is_male=False, ff=0.0, seed=100 + idx
                )
            )
            clean_entries.append(
                SamplesheetEntry(filepath=Path(f"f_{idx}.ccnv"), sex="F")
            )
        male_ffs = (0.13, 0.15, 0.17, 0.19, 0.21)
        for idx, ff_val in enumerate(male_ffs):
            clean_samples.append(
                _make_prenatal_sample(
                    contig_lengths, is_male=True, ff=ff_val, seed=200 + idx
                )
            )
            clean_entries.append(
                SamplesheetEntry(filepath=Path(f"m_{idx}.ccnv"), sex="M", ff=ff_val)
            )

        quarantined_outlier = _make_prenatal_sample(
            contig_lengths,
            is_male=False,
            ff=0.0,
            chry_counts_override=(2, 1, 1),
            auto_outlier_scale=6.0,
            seed=999,
        )
        quarantined_entry = SamplesheetEntry(
            filepath=Path("q_0.ccnv"), sex="F", ff=0.15
        )

        samples_12 = [quarantined_outlier, *clean_samples]
        entries_12 = [quarantined_entry, *clean_entries]

        with patch.object(
            reg_mod,
            "_fit_convex_logit_pair",
            wraps=reg_mod._fit_convex_logit_pair,
        ) as spy_pair:
            pm_12, fits_12, _ = fit_prenatal_models(
                samples_12,
                entries_12,
                prenatal_bin_size=100_000,
                seed=42,
            )
            call_count_12 = spy_pair.call_count

        self.assertIn(0, pm_12.quarantined_samples or [])
        self.assertLessEqual(call_count_12, 6)
        self.assertGreaterEqual(call_count_12, 2)

        pm_11, fits_11, _ = fit_prenatal_models(
            clean_samples,
            clean_entries,
            prenatal_bin_size=100_000,
            seed=42,
        )
        self.assertEqual(pm_11.quarantined_samples or [], [])

        auto_12 = next(f for f in fits_12 if f.branch == BRANCH_PRENATAL_AUTOSOMAL)
        auto_11 = next(f for f in fits_11 if f.branch == BRANCH_PRENATAL_AUTOSOMAL)
        if auto_12.pca_mean is None or auto_11.pca_mean is None:
            self.fail("expected non-None pca_mean on prenatal_autosomal")
        if auto_12.pca_loadings is None or auto_11.pca_loadings is None:
            self.fail("expected non-None pca_loadings on prenatal_autosomal")
        np.testing.assert_allclose(auto_12.pca_mean, auto_11.pca_mean, atol=1e-6)
        np.testing.assert_allclose(
            auto_12.pca_loadings, auto_11.pca_loadings, atol=1e-6
        )
        # Orthonormal pca_rotation (R.T @ R == I_K) and -1.0 ref_mean_mapq sentinel
        rot = np.asarray(auto_11.pca_loadings, dtype=np.float64)
        usable_cols = ~auto_11.masked
        if rot.shape[1] > 0:
            gram = rot[usable_cols].T @ rot[usable_cols]
            np.testing.assert_allclose(gram, np.eye(rot.shape[1]), atol=1e-5)
        self.assertIsNotNone(pm_11.ffa_oof_r2)
        if pm_11.ffa_oof_r2 is not None:
            self.assertTrue(np.isfinite(pm_11.ffa_oof_r2))
        for br_fit in fits_11:
            if br_fit.branch in (BRANCH_PRENATAL_AUTOSOMAL, BRANCH_PRENATAL_FFY):
                tbl = br_fit.to_table()
                np.testing.assert_allclose(
                    tbl.column("ref_mean_mapq").to_numpy(zero_copy_only=False),
                    -1.0,
                    atol=1e-6,
                )

    def test_fit_cohort_fragmentomics_nested_cv_35_features_and_se_skip(self) -> None:
        rng = np.random.default_rng(42)
        lengths = np.arange(
            FRAG_MIN_LEN, FRAG_MIN_LEN + FRAG_NUM_BINS, dtype=np.float64
        )
        p_f = np.exp(-0.5 * ((lengths - 143.0) / 10.0) ** 2)
        p_f /= np.sum(p_f)
        p_m = np.exp(-0.5 * ((lengths - 166.0) / 12.0) ** 2)
        p_m /= np.sum(p_m)

        # Single-end cohort returns None
        se_meta = FragmentomicsMetadata(
            paired_end=False,
            total_paired_fragments=0,
            chromatosome_mode_bp=166.0,
            core_shoulder_bp=143.0,
            sizing_shift_bp=0.0,
            self_referenced_peak_ratio=0.0,
            dinucleosome_fraction=0.0,
            high_mw_fraction=0.0,
            helical_10bp_amplitude=0.0,
            helical_10bp_phase=0.0,
            motif_diversity_score=0.9,
            hist_autosomal=[0] * FRAG_NUM_BINS,
            hist_chry=[0] * FRAG_NUM_BINS,
            hist_chrx=[0] * FRAG_NUM_BINS,
            end_motif_counts=[100] * 256,
        )
        self.assertIsNone(
            fit_cohort_fragmentomics_model(
                [se_meta] * 6,
                np.array([True] * 3 + [False] * 3, dtype=bool),
                np.array([0.08, 0.12, 0.16, np.nan, np.nan, np.nan]),
            )
        )

        # Paired-end cohort fits 35-feature ensemble inside nested 5-fold outer CV
        pe_metas: list[FragmentomicsMetadata] = []
        ff_vals = rng.permutation(np.linspace(0.05, 0.25, 15))
        for i, ff in enumerate(ff_vals):
            mix = ff * p_f + (1.0 - ff) * p_m
            h_auto = rng.multinomial(60_000, mix).tolist()
            h_y = rng.multinomial(500, p_f).tolist() if i >= 3 else [0] * FRAG_NUM_BINS
            pe_metas.append(
                FragmentomicsMetadata(
                    paired_end=True,
                    total_paired_fragments=60_000,
                    chromatosome_mode_bp=166.0,
                    core_shoulder_bp=143.0,
                    sizing_shift_bp=0.0,
                    self_referenced_peak_ratio=0.35 + 0.4 * ff,
                    dinucleosome_fraction=0.05,
                    high_mw_fraction=0.01,
                    helical_10bp_amplitude=0.04,
                    helical_10bp_phase=1.0,
                    motif_diversity_score=0.90,
                    hist_autosomal=h_auto,
                    hist_chry=h_y,
                    hist_chrx=[0] * FRAG_NUM_BINS,
                    end_motif_counts=[100] * 256,
                )
            )
        is_male = np.array([i >= 3 for i in range(15)], dtype=bool)
        fit = fit_cohort_fragmentomics_model(pe_metas, is_male, ff_vals)
        if fit is None or fit.ff_frag_weights is None:
            self.fail("expected fitted paired-end CohortFragmentomicsFit")
        self.assertEqual(len(fit.ff_frag_weights), 35)
        self.assertEqual(len(fit.ff_frag_feature_mean or []), 35)
        self.assertEqual(len(fit.ff_frag_feature_scale or []), 35)
        self.assertGreater(fit.ff_size_std, 0.0)
        self.assertLess(fit.ff_size_std, 0.05)

    def test_compute_autosomal_density_precomputed_contig_inv_skips_zero_usable_contigs_and_keeps_floor(
        self,
    ) -> None:
        contigs = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2], dtype=np.int64)
        contig_inv = contigs.astype(np.intp)
        counts = np.array(
            [100.0, 120.0, 110.0, 500.0, 500.0, 500.0, 200.0, 220.0, 210.0],
            dtype=np.float64,
        )
        exposure = np.ones(9, dtype=np.float64)
        mappability = np.array(
            [1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float64
        )
        gc_trend = np.ones(9, dtype=np.float64)
        auto_mask = np.ones(9, dtype=np.bool_)

        expected = compute_autosomal_density(
            counts, contigs, exposure, mappability, gc_trend, auto_mask
        )
        with_inv_and_n = compute_autosomal_density(
            counts,
            contigs,
            exposure,
            mappability,
            gc_trend,
            auto_mask,
            contig_inv=contig_inv,
            n_contigs=3,
        )
        with_inv_inferred = compute_autosomal_density(
            counts,
            contigs,
            exposure,
            mappability,
            gc_trend,
            auto_mask,
            contig_inv=contig_inv,
        )
        self.assertTrue(np.isfinite(with_inv_and_n))
        self.assertAlmostEqual(with_inv_and_n, expected, places=12)
        self.assertAlmostEqual(with_inv_inferred, expected, places=12)

        zero_counts = np.zeros(9, dtype=np.float64)
        self.assertEqual(
            compute_autosomal_density(
                zero_counts,
                contigs,
                exposure,
                mappability,
                gc_trend,
                auto_mask,
                contig_inv=contig_inv,
                n_contigs=3,
            ),
            0.001,
        )
        all_masked = np.zeros(9, dtype=np.bool_)
        self.assertEqual(
            compute_autosomal_density(
                counts,
                contigs,
                exposure,
                mappability,
                gc_trend,
                all_masked,
                contig_inv=contig_inv,
                n_contigs=3,
            ),
            0.001,
        )

        with self.assertRaises(InvalidInputError):
            compute_autosomal_density(
                counts,
                contigs,
                exposure,
                mappability,
                gc_trend,
                auto_mask,
                contig_inv=contig_inv[:5],
            )

    def test_resolve_contig_masks_unique_vectorization_preserves_roles(self) -> None:
        contigs = ["chr1"] * 50 + ["chr13"] * 20 + ["chrX"] * 30 + ["chrY"] * 15
        auto_m, chrx_m, chry_m = resolve_contig_masks(contigs)
        self.assertEqual(int(np.count_nonzero(auto_m)), 50)
        self.assertEqual(int(np.count_nonzero(chrx_m)), 30)
        self.assertEqual(int(np.count_nonzero(chry_m)), 15)

    def test_fit_prenatal_models_zero_count_autosomal_gap_emits_no_runtime_warning(
        self,
    ) -> None:
        contig_lengths = {
            "chr1": 1_000_000,
            "chr2": 1_000_000,
            "chrX": 1_000_000,
            "chrY": 15_000,
        }
        samples: list[SampleBuffers] = []
        entries: list[SamplesheetEntry] = []
        for idx in range(6):
            is_male = idx >= 3
            sample = _make_prenatal_sample(
                contig_lengths,
                is_male=is_male,
                ff=0.14 if is_male else 0.0,
                seed=300 + idx,
            )
            sample.count[:20] = 0
            samples.append(sample)
            entries.append(
                SamplesheetEntry(
                    filepath=Path(f"gap_{idx}.ccnv"),
                    sex="M" if is_male else "F",
                )
            )

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", RuntimeWarning)
            _, fits, _ = fit_prenatal_models(
                samples,
                entries,
                prenatal_bin_size=100_000,
                seed=42,
            )

        runtime_warnings = [
            str(w.message) for w in caught if issubclass(w.category, RuntimeWarning)
        ]
        self.assertEqual(runtime_warnings, [])
        auto_fit = next(f for f in fits if f.branch == BRANCH_PRENATAL_AUTOSOMAL)
        self.assertTrue(bool(auto_fit.masked[0]))
        if auto_fit.null_mean is None:
            self.fail("expected non-None null_mean on prenatal_autosomal")
        self.assertEqual(float(auto_fit.null_mean[0]), 0.0)
        self.assertTrue(bool(np.all(np.isfinite(auto_fit.null_mean))))

    def test_fit_auto_ffa_stage_all_three_branches_and_zero_weight_guard(self) -> None:
        contig_lengths = {
            "chr1": 1_000_000,
            "chr2": 1_000_000,
            "chr3": 1_000_000,
            "chrX": 1_000_000,
            "chrY": 15_000,
        }
        male_ffs = (0.06, 0.09, 0.12, 0.15, 0.18, 0.21, 0.24)
        samples: list[SampleBuffers] = []
        for idx in range(4):
            samples.append(
                _make_prenatal_sample(
                    contig_lengths, is_male=False, ff=0.0, seed=400 + idx
                )
            )
        for idx, ff_val in enumerate(male_ffs):
            samples.append(
                _make_prenatal_sample(
                    contig_lengths, is_male=True, ff=ff_val, seed=500 + idx
                )
            )
        cohort_5k = validate_cohort(samples)
        n_samples = len(samples)
        dummy_ffy_branch = BranchFitArrays(
            branch=BRANCH_PRENATAL_FFY,
            contigs=("chrY",),
            starts=np.array([0], dtype=np.int64),
            ends=np.array([5_000], dtype=np.int64),
            masked=np.array([False], dtype=np.bool_),
            pca_mean=np.array([0.0], dtype=np.float64),
        )
        dummy_model = PoissonFFYModel(
            np.array([0], dtype=np.int64), np.array([0.0], dtype=np.float64), 1.0, 0.0
        )

        def _make_chry_fit(
            ff_targets: np.ndarray,
        ) -> _ChryFfyFit:
            is_male = np.isfinite(ff_targets)
            return _ChryFfyFit(
                is_male_arr=is_male,
                quarantined=np.zeros(n_samples, dtype=np.bool_),
                ff_targets=ff_targets,
                ffy_slope=1.0,
                ffy_std=0.01,
                yfrac_threshold=0.005,
                poisson_model=dummy_model,
                ffy_branch_fit=dummy_ffy_branch,
            )

        roles = (None, None, None)

        # Branch 1a: >= 3 labeled targets + outer CV with real signal
        ff_b1 = np.array([np.nan] * 4 + list(male_ffs), dtype=np.float64)
        fit_b1 = _fit_auto_ffa_stage(
            cohort_5k, _make_chry_fit(ff_b1), None, None, None, 0.5, 100_000, roles, 42
        )
        self.assertTrue(math.isfinite(fit_b1.ffa_cal_intercept))
        self.assertGreater(fit_b1.ffa_cal_slope, 0.0)
        self.assertGreaterEqual(fit_b1.ffa_cal_sigma, 0.005)

        # Branch 1b: outer CV runs, but final ensemble weights are all zero -> slope forced to 0.0
        def _zero_weight_fit(
            x: np.ndarray,
            y: np.ndarray,
            **kwargs: object,
        ) -> LogitEnsembleFit:
            n_cols = int(np.asarray(x).shape[1])
            return LogitEnsembleFit(
                weights=np.zeros(n_cols, dtype=np.float64),
                intercept=float(scipy.special.logit(0.15)),
                feat_mean=np.zeros(n_cols, dtype=np.float64),
                feat_std=np.ones(n_cols, dtype=np.float64),
                oof_rmse=0.04,
            )

        with patch.object(
            prenatal_train_mod,
            "fit_logit_linear_ensemble",
            side_effect=_zero_weight_fit,
        ):
            fit_zero_w = _fit_auto_ffa_stage(
                cohort_5k,
                _make_chry_fit(ff_b1),
                None,
                None,
                None,
                0.5,
                100_000,
                roles,
                42,
            )
        self.assertEqual(fit_zero_w.ffa_cal_slope, 0.0)
        self.assertAlmostEqual(
            fit_zero_w.ffa_cal_intercept,
            float(scipy.special.expit(fit_zero_w.olm_bias)),
            places=6,
        )
        self.assertGreaterEqual(fit_zero_w.ffa_cal_sigma, 0.005)

        # Branch 2: >= 3 labeled targets, but constant targets (run_outer_cv is False)
        ff_b2 = np.array([np.nan] * 4 + [0.12] * len(male_ffs), dtype=np.float64)
        fit_b2 = _fit_auto_ffa_stage(
            cohort_5k, _make_chry_fit(ff_b2), None, None, None, 0.5, 100_000, roles, 42
        )
        self.assertEqual(fit_b2.ffa_cal_slope, 0.0)
        self.assertAlmostEqual(
            fit_b2.ffa_cal_intercept,
            float(scipy.special.expit(fit_b2.olm_bias)),
            places=6,
        )
        self.assertAlmostEqual(
            fit_b2.ffa_cal_sigma, max(float(fit_b2.ffa_std), 0.005), places=6
        )

        # Branch 3: < 3 labeled targets
        ff_b3 = np.full(n_samples, np.nan, dtype=np.float64)
        ff_b3[-2:] = (0.10, 0.14)
        fit_b3 = _fit_auto_ffa_stage(
            cohort_5k, _make_chry_fit(ff_b3), None, None, None, 0.5, 100_000, roles, 42
        )
        self.assertEqual(fit_b3.ffa_cal_slope, 0.0)
        self.assertEqual(fit_b3.ffa_cal_sigma, 0.25)
        self.assertTrue(all(abs(w) <= 1e-12 for w in fit_b3.olm_weights))
        self.assertAlmostEqual(
            fit_b3.ffa_cal_intercept,
            float(scipy.special.expit(fit_b3.olm_bias)),
            places=6,
        )

    def test_fit_100k_exogenous_preserves_autosomal_glm_when_female_sex_absent(
        self,
    ) -> None:
        contig_lengths = {
            "chr1": 1_500_000,
            "chr2": 1_500_000,
            "chrX": 1_000_000,
        }
        # Build a 5 kb reference table with BRANCH_AUTOSOMAL only (no BRANCH_FEMALE_SEX)
        ref_branches: list[str] = []
        ref_contigs: list[str] = []
        ref_starts: list[int] = []
        ref_ends: list[int] = []
        ref_gc: list[float] = []
        ref_map: list[float] = []
        for cn in ("chr1", "chr2"):
            s_a, e_a = bin_intervals(contig_lengths[cn], 5_000)
            gc_wave = np.linspace(0.32, 0.62, s_a.size, dtype=np.float64)
            ref_branches.extend([BRANCH_AUTOSOMAL] * s_a.size)
            ref_contigs.extend([cn] * s_a.size)
            ref_starts.extend(s_a.tolist())
            ref_ends.extend(e_a.tolist())
            ref_gc.extend(gc_wave.tolist())
            ref_map.extend([0.95] * s_a.size)
        n_ref = len(ref_branches)
        ref_tbl = make_reference_table(
            branches=ref_branches,
            contigs=ref_contigs,
            starts=ref_starts,
            ends=ref_ends,
            contig_lengths=contig_lengths,
            gc=ref_gc,
            mappability=ref_map,
            pca_mean=[1.0] * n_ref,
            pca_loadings=[[0.0]] * n_ref,
            mean_distance=[1.0] * n_ref,
            null_mean=[0.0] * n_ref,
            bio_dispersion=[0.01] * n_ref,
            model={
                "branches": [BRANCH_AUTOSOMAL],
                "bin_size": 5_000,
                "mode": "prenatal",
            },
        )

        c100, s100, e100, _ = build_coordinate_grid(contig_lengths, 100_000)
        u100, gc100, gcq100, map100 = coarsen_covariates_to_100k(
            c100, s100, e100, reference_table=ref_tbl
        )
        self.assertIsNotNone(gc100)
        self.assertIsNotNone(map100)
        if gc100 is None or map100 is None:
            self.fail("expected autosomal GC and mappability tracks")
        c100_arr = np.asarray(c100, dtype=str)
        auto_m = (c100_arr == "chr1") | (c100_arr == "chr2")
        chrx_m = c100_arr == "chrX"
        self.assertTrue(bool(np.all(np.isfinite(gc100[auto_m]))))
        self.assertTrue(bool(np.all(np.isnan(gc100[chrx_m]))))

        # Strong GC-dependent autosomal counts; chrX at 0.95x mean autosomal count
        counts_100k = np.zeros(len(c100), dtype=np.float64)
        auto_counts = 1_000.0 * np.exp(3.0 * (gc100[auto_m] - 0.47))
        counts_100k[auto_m] = auto_counts
        counts_100k[chrx_m] = 0.95 * float(np.mean(auto_counts))

        exp_100k, rx_100k = fit_100k_exogenous_expected(
            counts_100k,
            u100,
            c100,
            gc100,
            gcq100,
            map100,
            starts_100k=s100,
            ends_100k=e100,
        )
        corr = float(np.corrcoef(counts_100k[auto_m], exp_100k[auto_m])[0, 1])
        self.assertGreater(corr, 0.98)
        self.assertTrue(bool(np.all(np.isfinite(exp_100k[chrx_m]))))
        self.assertTrue(bool(np.all(exp_100k[chrx_m] > 0.0)))
        self.assertAlmostEqual(float(rx_100k[0]), 0.95, delta=0.02)


if __name__ == "__main__":
    unittest.main()
