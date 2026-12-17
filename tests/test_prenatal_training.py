"""Unit tests for prenatal training 6x CV reduction, clean-row PCA, and 5 kb vectorization."""

from __future__ import annotations

import unittest
import warnings
from pathlib import Path
from unittest.mock import patch

import numpy as np
from helpers import make_sample_buffers

import ccnv.stats.regression as reg_mod
from ccnv.features.binning import build_coordinate_grid
from ccnv.features.fragmentomics import fit_cohort_fragmentomics_model
from ccnv.features.prenatal import fit_prenatal_models
from ccnv.features.prenatal_grid import resolve_contig_masks
from ccnv.models import (
    BRANCH_PRENATAL_AUTOSOMAL,
    BRANCH_PRENATAL_FFY,
    FragmentomicsMetadata,
    InvalidInputError,
    SampleBuffers,
    SamplesheetEntry,
)
from ccnv.stats.fragmentomics import FRAG_MIN_LEN, FRAG_NUM_BINS
from ccnv.stats.prenatal_math import compute_autosomal_density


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


if __name__ == "__main__":
    unittest.main()
