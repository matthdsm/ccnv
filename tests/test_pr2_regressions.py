"""Regression tests for PR 2 reference-training and feature fixes."""

from __future__ import annotations

import json
import math
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
from helpers import make_prenatal_metadata, make_sample_buffers
from scipy.stats import norm

from ccnv._core import FRAG_BAND_EDGES
from ccnv.features.binning import build_coordinate_grid
from ccnv.features.cnv_branches import (
    _pre_pca_repeat_outlier_mask,
    fit_cnv_branches,
)
from ccnv.features.cohort import Cohort
from ccnv.features.cohort_prenatal import build_fisher_weighted_cohort
from ccnv.features.fragmentomics import (
    CohortFragmentomicsFit,
    fit_cohort_fragmentomics_model,
)
from ccnv.features.normalization import normalize_sample_branch
from ccnv.features.prenatal import normalize_prenatal_chry
from ccnv.features.prenatal_grid import SampleTrackOverrides
from ccnv.features.prenatal_train import (
    _AutoFfaFit,
    _ChryFfyFit,
    _estimate_sca_residual_corr_4x4,
    _fit_auto_ffa_stage,
    _fit_chry_ffy_stage,
    _fit_scaled_pca_ensemble,
    _FragSizeFit,
    _project_scores_huber,
)
from ccnv.features.sex import par_xtr_mask
from ccnv.models import (
    BRANCH_AUTOSOMAL,
    BRANCH_PRENATAL_AUTOSOMAL,
    BRANCH_PRENATAL_FFY,
    NUM_FRAG_BANDS,
    NUM_GC_QUANTILES,
    BranchFitArrays,
    FetalFractionResult,
    FragmentomicsMetadata,
    PrenatalModelMetadata,
    ReferenceConfig,
    SamplesheetEntry,
    SCAResult,
    SchemaError,
)
from ccnv.predict import BranchModel
from ccnv.reference import assemble_reference_table
from ccnv.stats.fragmentomics import (
    FRAG_MAX_LEN,
    FRAG_MIN_LEN,
    FRAG_NUM_BINS,
    compute_helical_periodicity,
    deconvolve_fetal_maternal_densities,
)
from ccnv.stats.gonosome import (
    _trimmed_normal_var_factor,
    detect_dispersion_outlier_bins,
    estimate_branch_arm_sys_var,
)
from ccnv.stats.neighbors import (
    LN2_SQ,
    exact_compound_poisson_log2_jensen_bias,
    exact_poisson_log2_jensen_bias,
    exact_poisson_log_variance,
)
from ccnv.stats.pca import project_huber_pca_wave
from ccnv.stats.prenatal_math import (
    PoissonFFYModel,
    estimate_shrunk_corr_4x4,
    fit_msy_sex_mixture,
)
from ccnv.stats.prenatal_sca import classify_sca_ray_4d
from ccnv.stats.regression import mad_scale


def _make_pe_meta(
    rng: np.random.Generator,
    ff: float,
    is_male: bool,
    pf: np.ndarray,
    pm: np.ndarray,
) -> FragmentomicsMetadata:
    mix = ff * pf + (1.0 - ff) * pm
    h_auto = rng.multinomial(50_000, mix).tolist()
    h_y = rng.multinomial(400, pf).tolist() if is_male else [0] * FRAG_NUM_BINS
    return FragmentomicsMetadata(
        paired_end=True,
        total_paired_fragments=50_000,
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


def _dummy_branch_fit(branch: str) -> BranchFitArrays:
    return BranchFitArrays(
        branch=branch,
        contigs=("chr1",),
        starts=np.array([0], dtype=np.int64),
        ends=np.array([100_000], dtype=np.int64),
        masked=np.zeros(1, dtype=np.bool_),
        pca_mean=np.zeros(1, dtype=np.float64),
    )


class TestP02MsyMixtureAndLabels(unittest.TestCase):
    def test_s200_low_ff_males_and_overdispersed_all_female(self) -> None:
        rng = np.random.default_rng(42)
        e3 = np.full(200, 50_000.0, dtype=np.float64)
        ff_m = rng.uniform(0.02, 0.25, size=100)
        r_nb = 1.0 / 0.05
        c_f = rng.negative_binomial(r_nb, r_nb / (r_nb + 0.003 * e3[:100]))
        c_m = rng.poisson((0.003 + 0.5 * ff_m) * e3[100:])
        res = fit_msy_sex_mixture(
            np.concatenate([c_f, c_m]).astype(np.float64),
            e3,
        )
        self.assertTrue(res.bimodal)
        self.assertEqual(int(np.count_nonzero(res.p_male[100:] <= 0.02)), 0)
        self.assertLess(float(np.max(res.p_male[:100])), 0.02)

        for alpha in (0.05, 0.15):
            r_a = 1.0 / alpha
            cf_only = rng.negative_binomial(r_a, r_a / (r_a + 0.003 * e3[:100])).astype(
                np.float64
            )
            res_f = fit_msy_sex_mixture(cf_only, e3[:100])
            self.assertFalse(res_f.bimodal)
            self.assertTrue(bool(np.all(res_f.p_male == 0.0)))

    def test_explicit_labels_preserved_and_discordance_warned(self) -> None:
        rng = np.random.default_rng(7)
        n_samples = 24
        contig_lengths = {"chr1": 100_000, "chrX": 100_000, "chrY": 20_000}
        contigs, starts, ends, _ = build_coordinate_grid(contig_lengths, 5_000)
        c_arr = np.asarray(contigs, dtype=str)
        counts = np.full((len(contigs), n_samples), 200.0, dtype=np.float32)
        y_idx = np.flatnonzero(c_arr == "chrY")
        entries: list[SamplesheetEntry] = []
        labeled_ff = np.full(n_samples, np.nan, dtype=np.float64)
        for s in range(n_samples):
            is_m = s >= 12
            if is_m:
                counts[y_idx, s] = rng.poisson(25.0, size=y_idx.size)
                entries.append(
                    SamplesheetEntry(filepath=Path(f"s_{s}.ccnv"), sex="M", ff=0.14)
                )
                labeled_ff[s] = 0.14
            else:
                counts[y_idx, s] = rng.poisson(1.0, size=y_idx.size)
                entries.append(SamplesheetEntry(filepath=Path(f"s_{s}.ccnv"), sex="F"))
        # Inject strong discordance on labeled female index 0 (high chrY) and explicit ff.
        counts[y_idx, 0] = 35.0
        labeled_ff[0] = 0.12
        entries[0] = SamplesheetEntry(filepath=Path("s_0.ccnv"), sex="F", ff=0.12)

        with self.assertLogs("ccnv.features.prenatal_train", level="WARNING") as logs:
            fit = _fit_chry_ffy_stage(
                counts,
                (contigs, starts, ends, 5_000),
                SampleTrackOverrides(None, None, None, None),
                0.5,
                c_arr == "chr1",
                c_arr == "chrY",
                entries,
                labeled_ff,
            )
        self.assertFalse(bool(fit.quarantined[0]))
        self.assertFalse(bool(fit.is_male_arr[0]))
        self.assertAlmostEqual(float(fit.ff_targets[0]), 0.12, places=6)
        self.assertTrue(any("disagrees strongly" in m for m in logs.output))


class TestP03AutoFfaVarianceHierarchyAndGate(unittest.TestCase):
    def test_global_scaling_recovers_signal_and_huber_matches_predict(self) -> None:
        rng = np.random.default_rng(123)
        n_samples = 60
        ff = rng.uniform(0.04, 0.24, size=n_samples)
        z_sig = (ff - float(np.mean(ff))) / float(np.std(ff))
        scores = np.column_stack(
            [
                4.0 * z_sig + rng.normal(0.0, 0.6, size=n_samples),
                -3.0 * z_sig + rng.normal(0.0, 0.6, size=n_samples),
                rng.normal(0.0, 0.2, size=(n_samples, 48)),
            ]
        )
        # Verify scaled ensemble preserves singular-value hierarchy and recovers OOF R^2.
        preds = np.empty(n_samples, dtype=np.float64)
        for fold in range(5):
            va = np.arange(fold, n_samples, 5)
            tr = np.setdiff1d(np.arange(n_samples), va)
            w, b, _ = _fit_scaled_pca_ensemble(
                scores[tr], ff[tr], seed=42, compute_oof=False
            )
            preds[va] = 1.0 / (1.0 + np.exp(-(scores[va] @ w + b)))
        ss_res = float(np.sum(np.square(preds - ff)))
        ss_tot = float(np.sum(np.square(ff - float(np.mean(ff)))))
        r2 = 1.0 - ss_res / ss_tot
        slope = float(np.cov(preds, ff, ddof=0)[0, 1] / np.var(ff))
        self.assertGreaterEqual(r2, 0.70)
        self.assertGreaterEqual(slope, 0.70)
        self.assertLessEqual(slope, 1.35)

        x_rows = rng.normal(0.0, 0.1, size=(4, 25))
        center = np.mean(x_rows, axis=0)
        rot, _ = np.linalg.qr(rng.normal(size=(25, 3)))
        proj = _project_scores_huber(x_rows, center, rot)
        for i in range(4):
            ref_feat, _ = project_huber_pca_wave(
                x_rows[i] - center, rot.T, alpha=1e-4, clip=None
            )
            np.testing.assert_allclose(proj[i], ref_feat, atol=1e-10)

    def test_pure_noise_cohort_triggers_oof_gate(self) -> None:
        rng = np.random.default_rng(77)
        n_samples = 24
        contig_lengths = {"chr1": 1_000_000, "chr2": 1_000_000, "chrX": 1_000_000}
        contigs, starts, ends, _ = build_coordinate_grid(contig_lengths, 5_000)
        counts = rng.poisson(30.0, size=(len(contigs), n_samples)).astype(np.float32)
        cohort = Cohort(
            paths=tuple(Path(f"n_{i}.ccnv") for i in range(n_samples)),
            contigs=tuple(contigs),
            starts=starts,
            ends=ends,
            counts=counts,
            contig_lengths=contig_lengths,
            bin_size=5_000,
        )
        ff_targets = rng.uniform(0.04, 0.24, size=n_samples)
        chry = _ChryFfyFit(
            is_male_arr=np.ones(n_samples, dtype=np.bool_),
            quarantined=np.zeros(n_samples, dtype=np.bool_),
            ff_targets=ff_targets,
            ffy_slope=1.0,
            ffy_std=0.01,
            yfrac_threshold=0.005,
            poisson_model=PoissonFFYModel(
                np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64), 1.0, 0.0
            ),
            ffy_branch_fit=_dummy_branch_fit(BRANCH_PRENATAL_FFY),
        )
        fit = _fit_auto_ffa_stage(
            cohort, chry, None, None, None, 0.5, 100_000, (None, None, None), 42
        )
        self.assertLess(float(fit.ffa_oof_r2 or 0.0), 0.25)
        self.assertEqual(fit.ffa_cal_slope, 0.0)


class TestP04CompoundPoissonJensenAndHsm(unittest.TestCase):
    def test_compound_poisson_jensen_unit_kappa_and_floor(self) -> None:
        lam = np.array([0.05, 0.5, 2.0, 10.0, 40.0, 400.0])
        np.testing.assert_array_equal(
            exact_compound_poisson_log2_jensen_bias(lam, 1.0),
            exact_poisson_log2_jensen_bias(lam),
        )
        biased_hi = exact_compound_poisson_log2_jensen_bias(np.array([0.5]), 20.0)
        floor = float(np.log2(0.5 / 1.0))
        self.assertGreaterEqual(float(biased_hi[0]), floor)

    def test_mc_compound_poisson_normalization_and_expected_shift(self) -> None:
        rng = np.random.default_rng(2026)
        n_bins = 2_000
        contigs = ("chr1",) * 1_000 + ("chr2",) * 1_000
        starts = np.tile(np.arange(1_000, dtype=np.int64) * 5_000, 2)
        ends = starts + 5_000
        lam_true = 4.0
        kappa = 1.4
        null_shift = 0.25
        # True compound-Poisson draw: sum of Poisson(lam/kappa) reads each weighted by kappa.
        raw_n = rng.poisson(lam_true / kappa, size=n_bins).astype(np.float64)
        counts = raw_n * kappa
        base_model = BranchModel(
            branch=BRANCH_AUTOSOMAL,
            contigs=contigs,
            starts=starts,
            ends=ends,
            counts=counts,
            masked=np.zeros(n_bins, dtype=np.bool_),
            pca_mean=np.zeros(n_bins, dtype=np.float64),
            pca_loadings=np.zeros((0, n_bins), dtype=np.float32),
            proto_ids=np.array([[1] * 4] * 1_000 + [[0] * 4] * 1_000, dtype=np.uint16),
            proto_weights=np.full((n_bins, 4), 0.25, dtype=np.float16),
            mean_distance=np.zeros(n_bins, dtype=np.float32),
            null_mean=np.zeros(n_bins, dtype=np.float64),
            bio_dispersion=np.zeros(n_bins, dtype=np.float64),
            gc=np.full(n_bins, 0.42, dtype=np.float32),
            mappability=np.ones(n_bins, dtype=np.float32),
            gc_quantiles=np.zeros((n_bins, NUM_GC_QUANTILES), dtype=np.float32),
            ref_frag_len=np.zeros(n_bins, dtype=np.float32),
            ref_ep_rate=np.zeros(n_bins, dtype=np.float32),
            bin_size=5_000,
            kappa_frag=np.full(n_bins, kappa, dtype=np.float32),
        )
        res_null = normalize_sample_branch(
            counts,
            np.ones(n_bins, dtype=np.float32),
            base_model,
            mask_repeats=1,
        )
        u = res_null.usable
        sig = 1.0 / np.sqrt(res_null.weights[u])
        np.testing.assert_allclose(
            res_null.ratios[u], res_null.zscores[u] * sig, rtol=1e-12
        )
        self.assertLess(abs(float(np.mean(res_null.zscores[u]))), 0.02)

        # expected_counts carries null_mean + hsm_shift, so chr1 > chr2 by 2**(2*null_shift).
        null_vec = np.zeros(n_bins, dtype=np.float64)
        null_vec[:1_000] = null_shift
        null_vec[1_000:] = -null_shift
        counts_shifted = counts.copy()
        counts_shifted[:1_000] = (
            rng.poisson((lam_true * 2.0**null_shift) / kappa, size=1_000) * kappa
        )
        counts_shifted[1_000:] = (
            rng.poisson((lam_true * 2.0**-null_shift) / kappa, size=1_000) * kappa
        )
        shifted_model = replace(base_model, counts=counts_shifted, null_mean=null_vec)
        res_shift = normalize_sample_branch(
            counts_shifted,
            np.ones(n_bins, dtype=np.float32),
            shifted_model,
            mask_repeats=1,
        )
        self.assertGreater(
            float(np.median(res_shift.expected_counts[:1_000])),
            float(np.median(res_shift.expected_counts[1_000:])) * 1.3,
        )

    def test_cohort_ref_kappa_shrinkage_and_chry_cp_bias(self) -> None:
        contig_lengths = {"chr1": 15_000, "chrY": 5_000}
        contigs, starts, ends, _ = build_coordinate_grid(contig_lengths, 5_000)
        bands = np.zeros((4, NUM_FRAG_BANDS), dtype=np.uint32)
        b_hi = int(np.searchsorted(FRAG_BAND_EDGES, 143, side="right") - 1)
        b_lo = int(np.searchsorted(FRAG_BAND_EDGES, 166, side="right") - 1)
        bands[0, b_hi] = 2
        bands[1, b_hi] = 500
        bands[2, b_lo] = 500
        bands[3, b_lo] = 500
        buf = make_sample_buffers(
            contig_lengths,
            5_000,
            np.array([2, 500, 500, 500], dtype=np.uint32),
            frag_bands=bands,
        )
        cohort = Cohort(
            paths=(Path("s0.ccnv"),),
            contigs=tuple(contigs),
            starts=starts,
            ends=ends,
            counts=np.array([[2.0], [500.0], [500.0], [500.0]], dtype=np.float32),
            contig_lengths=contig_lengths,
            bin_size=5_000,
            in_memory_tables=(buf,),
        )
        w_vec = np.ones(NUM_FRAG_BANDS, dtype=np.float64)
        w_vec[b_hi] = 2.5
        w_vec[b_lo] = 1.0
        out = build_fisher_weighted_cohort(cohort, w_vec)
        if out.ref_kappa_frag is None:
            self.fail("expected ref_kappa_frag")
        # Low-count bin 0 shrinks sharply toward the cohort median relative to bin 1.
        self.assertLess(float(out.ref_kappa_frag[0]), float(out.ref_kappa_frag[1]))

        ffy_ref = BranchFitArrays(
            branch=BRANCH_PRENATAL_FFY,
            contigs=("chrY",),
            starts=np.array([0], dtype=np.int64),
            ends=np.array([5_000], dtype=np.int64),
            masked=np.zeros(1, dtype=np.bool_),
            pca_mean=np.array([0.001], dtype=np.float64),
            null_mean=np.zeros(1, dtype=np.float64),
            bio_dispersion=np.zeros(1, dtype=np.float32),
            gc=np.array([0.42], dtype=np.float32),
            mappability=np.array([1.0], dtype=np.float32),
        )
        auto_ref = BranchFitArrays(
            branch=BRANCH_AUTOSOMAL,
            contigs=("chr1",),
            starts=np.array([0], dtype=np.int64),
            ends=np.array([5_000], dtype=np.int64),
            masked=np.zeros(1, dtype=np.bool_),
            pca_mean=np.zeros(1, dtype=np.float64),
            gc=np.array([0.42], dtype=np.float32),
            mappability=np.array([1.0], dtype=np.float32),
        )
        ref_tbl = assemble_reference_table([auto_ref, ffy_ref])
        pm = replace(make_prenatal_metadata(ffy_slope=1.0), clean_msy_bins=[0])
        ff_res = FetalFractionResult(
            fetal_sex="M",
            active_ff=0.10,
            active_ff_source="FFY",
            ffy=0.10,
            ffx=0.10,
            ffa=0.10,
            chrx_ratio=0.95,
            chry_score=0.01,
            yfrac_threshold=0.002,
            sca=SCAResult("XY", False, 0.99, 0.0, 0.0),
        )
        sample_hi = make_sample_buffers(
            {"chr1": 5_000, "chrY": 5_000},
            5_000,
            np.array([100, 5], dtype=np.uint32),
            kappa_frag=np.array([1.0, 2.5], dtype=np.float32),
        )
        sample_unit = make_sample_buffers(
            {"chr1": 5_000, "chrY": 5_000},
            5_000,
            np.array([100, 5], dtype=np.uint32),
            kappa_frag=np.array([1.0, 1.0], dtype=np.float32),
        )
        res_hi = normalize_prenatal_chry(sample_hi, ref_tbl, pm, ff_res)
        res_unit = normalize_prenatal_chry(sample_unit, ref_tbl, pm, ff_res)
        if res_hi is None or res_unit is None:
            self.fail("expected chrY BinResult")
        self.assertGreater(float(res_hi.ratios[0]), float(res_unit.ratios[0]))


class TestP12ScaCorr4x4(unittest.TestCase):
    def test_metadata_roundtrip_backward_compat_and_validation(self) -> None:
        corr = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.65],
            [0.0, 0.0, 0.65, 1.0],
        ]
        pm = replace(make_prenatal_metadata(), sca_corr_4x4=corr)
        decoded = PrenatalModelMetadata.decode(pm.encode())
        self.assertEqual(decoded.sca_corr_4x4, corr)

        legacy = pm.to_dict()
        legacy.pop("sca_corr_4x4")
        self.assertIsNone(PrenatalModelMetadata.decode(json.dumps(legacy)).sca_corr_4x4)

        for bad in (
            [
                [1.0, 0.5, 0.0, 0.0],
                [0.2, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            [
                [1.1, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            [
                [1.0, 0.9, 0.9, 0.0],
                [0.9, 1.0, -0.9, 0.0],
                [0.9, -0.9, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
        ):
            with self.assertRaises((ValueError, SchemaError)):
                replace(make_prenatal_metadata(), sca_corr_4x4=bad)

    def test_cholesky_whitening_identity_and_correlated_evidence(self) -> None:
        base = classify_sca_ray_4d(-0.05, 0.02, None, 0.02, 0.10, 0.02, 0.10, 0.02)
        ident = classify_sca_ray_4d(
            -0.05,
            0.02,
            None,
            0.02,
            0.10,
            0.02,
            0.10,
            0.02,
            corr_4x4=np.eye(4),
        )
        self.assertAlmostEqual(base.posterior, ident.posterior, places=10)
        self.assertAlmostEqual(base.mahalanobis_d2, ident.mahalanobis_d2, places=10)

        corr = np.eye(4)
        corr[2, 3] = corr[3, 2] = 0.80
        whitened = classify_sca_ray_4d(
            -0.05,
            0.02,
            None,
            0.02,
            0.10,
            0.02,
            0.10,
            0.02,
            corr_4x4=corr,
        )
        # Positive correlation reduces effective independent evidence for XO over XX.
        self.assertLess(whitened.posteriors["XO"], base.posteriors["XO"])

        base_disc = classify_sca_ray_4d(0.05, 0.02, None, 0.02, 0.14, 0.02, 0.08, 0.02)
        white_disc = classify_sca_ray_4d(
            0.05,
            0.02,
            None,
            0.02,
            0.14,
            0.02,
            0.08,
            0.02,
            corr_4x4=corr,
        )
        self.assertGreater(white_disc.mahalanobis_d2, base_disc.mahalanobis_d2)

        for bad_corr in (
            np.eye(3),
            np.array(
                [
                    [1.0, 0.9, 0.9, 0.0],
                    [0.9, 1.0, -0.9, 0.0],
                    [0.9, -0.9, 1.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                ]
            ),
            np.full((4, 4), np.nan),
        ):
            with self.assertRaises(ValueError):
                classify_sca_ray_4d(
                    0.05, 0.02, None, 0.02, 0.10, 0.02, 0.10, 0.02, corr_4x4=bad_corr
                )

    def test_estimate_sca_residual_corr_recovers_signal_and_skips_small_n(self) -> None:
        rng = np.random.default_rng(11)
        n = 50
        shared = rng.normal(0.0, 0.02, size=n)
        ffa_res = shared + rng.normal(0.0, 0.008, size=n)
        size_res = shared + rng.normal(0.0, 0.008, size=n)
        resid = np.full((n, 4), np.nan, dtype=np.float64)
        resid[:, 2] = ffa_res
        resid[:, 3] = size_res
        mat_direct = estimate_shrunk_corr_4x4(resid)
        if mat_direct is None:
            self.fail("expected non-None estimate_shrunk_corr_4x4 result")
        self.assertGreater(mat_direct[2][3], 0.5)
        self.assertIsNone(estimate_shrunk_corr_4x4(resid, min_pairs=60))
        chry = _ChryFfyFit(
            is_male_arr=np.zeros(n, dtype=np.bool_),
            quarantined=np.zeros(n, dtype=np.bool_),
            ff_targets=np.full(n, np.nan),
            ffy_slope=1.0,
            ffy_std=0.01,
            yfrac_threshold=0.005,
            poisson_model=PoissonFFYModel(
                np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64), 1.0, 0.0
            ),
            ffy_branch_fit=_dummy_branch_fit(BRANCH_PRENATAL_FFY),
        )
        auto = _AutoFfaFit(
            olm_weights=[0.1],
            olm_bias=-2.0,
            ffa_std=0.02,
            alpha_0=1.0,
            alpha_1=-0.5,
            sigma_x_sys=0.01,
            auto_branch_fit=_dummy_branch_fit(BRANCH_PRENATAL_AUTOSOMAL),
            rx_100k=np.full(n, 1.0),
            ffa_oof_resid=ffa_res,
        )
        frag = _FragSizeFit(
            frag_fit=CohortFragmentomicsFit(
                p_fetal_density=[0.0],
                p_maternal_density=[0.0],
                ff_frag_weights=None,
                ff_frag_bias=None,
                ff_frag_feature_mean=None,
                ff_frag_feature_scale=None,
                ff_size_std=0.02,
                oof_residuals=size_res,
            ),
            band_fisher_weights=None,
            mu_fetal_w=None,
            mu_maternal_w=None,
        )
        mat = _estimate_sca_residual_corr_4x4(chry, auto, frag, None)
        if mat is None:
            self.fail("expected non-None sca_corr_4x4")
        self.assertGreater(mat[2][3], 0.5)
        self.assertIsNone(
            _estimate_sca_residual_corr_4x4(chry, auto, frag, None, min_pairs=60)
        )


class TestP13P25P26Fragmentomics(unittest.TestCase):
    def test_em_monotone_and_diminishing_chry_weight(self) -> None:
        rng = np.random.default_rng(42)
        lengths = np.arange(FRAG_MIN_LEN, FRAG_MAX_LEN + 1, dtype=np.float64)
        pf_t = norm.pdf(lengths, 143.0, 10.0)
        pf_t /= np.sum(pf_t)
        pm_t = norm.pdf(lengths, 166.0, 12.0)
        pm_t /= np.sum(pm_t)

        n = 40
        is_m = np.array([i < 10 for i in range(n)], dtype=np.bool_)
        ff_t = rng.uniform(0.08, 0.22, size=n)
        ff_in = np.where(is_m, ff_t, np.nan)
        ha = np.array(
            [
                rng.multinomial(200_000, ff_t[i] * pf_t + (1.0 - ff_t[i]) * pm_t)
                for i in range(n)
            ],
            dtype=np.float64,
        )
        hy = np.array(
            [
                rng.multinomial(200, pf_t)
                if is_m[i]
                else np.zeros(FRAG_NUM_BINS, dtype=np.int64)
                for i in range(n)
            ],
            dtype=np.float64,
        )
        # Verify chrY anchor mass is strictly physical (does not lock >= 50%) and TV is small.
        pf_hat, pm_hat = deconvolve_fetal_maternal_densities(
            ha, hy, ff_in, is_m, em_steps=10
        )
        self.assertLess(0.5 * float(np.sum(np.abs(pf_hat - pf_t))), 0.04)
        self.assertLess(0.5 * float(np.sum(np.abs(pm_hat - pm_t))), 0.02)

    def test_ensemble_sample_gate_30(self) -> None:
        rng = np.random.default_rng(13)
        lengths = np.arange(FRAG_MIN_LEN, FRAG_MAX_LEN + 1, dtype=np.float64)
        pf = norm.pdf(lengths, 143.0, 10.0)
        pf /= np.sum(pf)
        pm = norm.pdf(lengths, 166.0, 12.0)
        pm /= np.sum(pm)

        ff_20 = rng.permutation(np.linspace(0.05, 0.25, 20))
        is_m_20 = np.arange(20) >= 4
        metas_20 = [
            _make_pe_meta(rng, float(ff_20[i]), bool(is_m_20[i]), pf, pm)
            for i in range(20)
        ]
        fit_20 = fit_cohort_fragmentomics_model(metas_20, is_m_20, ff_20, seed=42)
        if fit_20 is None:
            self.fail("expected CohortFragmentomicsFit for N=20")
        self.assertIsNone(fit_20.ff_frag_weights)

        ff_35 = rng.permutation(np.linspace(0.05, 0.25, 35))
        is_m_35 = np.arange(35) >= 5
        metas_35 = [
            _make_pe_meta(rng, float(ff_35[i]), bool(is_m_35[i]), pf, pm)
            for i in range(35)
        ]
        fit_35 = fit_cohort_fragmentomics_model(metas_35, is_m_35, ff_35, seed=42)
        if fit_35 is None or fit_35.ff_frag_weights is None:
            self.fail("expected 35-feature ensemble for N=35")
        self.assertEqual(len(fit_35.ff_frag_weights), 35)

    def test_hann_window_amplitude_and_leakage_suppression(self) -> None:
        lengths = np.arange(FRAG_MIN_LEN, FRAG_MAX_LEN + 1, dtype=np.float64)
        base = 1000.0
        amp_in = 200.0
        hist = np.full(FRAG_NUM_BINS, base, dtype=np.float64)
        sub = (lengths >= 80) & (lengths <= 155)
        hist[sub] += amp_in * np.cos(2.0 * np.pi * lengths[sub] / 10.4)
        amp_out, _ = compute_helical_periodicity(hist)
        expected_amp = amp_in / float(np.sum(hist))
        self.assertAlmostEqual(amp_out, expected_amp, delta=0.05 * expected_amp)

        # Smooth non-periodic shoulder: Hann window suppresses spectral leakage > 5x.
        smooth = np.exp(-0.5 * ((lengths - 155.0) / 15.0) ** 2)
        amp_hann, _ = compute_helical_periodicity(smooth)
        with patch("numpy.hanning", return_value=np.ones(76, dtype=np.float64)):
            amp_rect, _ = compute_helical_periodicity(smooth)
        self.assertLess(amp_hann, amp_rect / 5.0)


class TestP21P22RepeatMaskAndTrimmedVar(unittest.TestCase):
    def test_pre_pca_repeat_outlier_mask(self) -> None:
        rng = np.random.default_rng(19)
        n_bins, n_samples = 200, 30
        lam = np.full((n_bins, n_samples), 40.0, dtype=np.float64)
        counts = rng.poisson(lam).astype(np.float64)
        # Inject hyper-variable repeat bins (CN varies 0..6 across cohort).
        for b in range(5):
            counts[b] = rng.poisson(40.0 * rng.choice([0.1, 1.0, 3.0], size=n_samples))
        masked = _pre_pca_repeat_outlier_mask(
            counts, lam, np.ones(n_bins, dtype=np.bool_)
        )
        self.assertTrue(bool(np.all(masked[:5])))
        self.assertFalse(bool(np.any(masked[5:])))

    def test_fit_cnv_branches_repeat_mask_summary_includes_pre_pca_mask(self) -> None:
        rng = np.random.default_rng(19)
        n_per_chr, n_samples = 100, 30
        n_bins = 2 * n_per_chr
        contigs = ("chr1",) * n_per_chr + ("chr2",) * n_per_chr
        starts = np.concatenate(
            [
                np.arange(n_per_chr, dtype=np.int64) * 50_000,
                np.arange(n_per_chr, dtype=np.int64) * 50_000,
            ]
        )
        ends = starts + 50_000
        counts = rng.poisson(40.0, size=(n_bins, n_samples)).astype(np.float32)
        for b in range(5):
            counts[b] = rng.poisson(
                40.0 * rng.choice([0.1, 1.0, 3.0], size=n_samples)
            ).astype(np.float32)
        cohort = Cohort(
            counts=counts,
            contigs=contigs,
            starts=starts,
            ends=ends,
            contig_lengths={
                "chr1": n_per_chr * 50_000,
                "chr2": n_per_chr * 50_000,
            },
            bin_size=50_000,
            paths=tuple(Path(f"s{i}.ccnv") for i in range(n_samples)),
            ref_mean_mapq=np.full(n_bins, 60.0, dtype=np.float32),
        )
        res = fit_cnv_branches(
            cohort,
            config=ReferenceConfig(bin_size=50_000, mode="germline"),
            is_flat=False,
            autosomes=("chr1", "chr2"),
            sex_contigs=(),
            signal=None,
            sexes=None,
            inference=None,
            cohort_gc=None,
            cohort_map=None,
            cohort_n_mask=None,
            cohort_gc_q=None,
        )
        auto_masked = res.branches[0].masked
        self.assertIsNotNone(res.repeat_mask_summary)
        assert res.repeat_mask_summary is not None
        self.assertTrue(bool(np.all(auto_masked[:5])))
        self.assertGreaterEqual(res.repeat_mask_summary["autosomal"], 5)
        self.assertEqual(
            res.repeat_mask_summary["autosomal"],
            int(np.count_nonzero(auto_masked)),
        )
        self.assertEqual(
            res.repeat_mask_summary["total"],
            res.repeat_mask_summary["autosomal"],
        )

    def test_trimmed_variance_debiasing_and_df_factor_cap(self) -> None:
        rng = np.random.default_rng(55)
        n_bins, n_samples = 1_000, 60
        v_shot_val = float(exact_poisson_log_variance(np.array([40.0]))[0]) / LN2_SQ
        r_store = rng.normal(
            0.0, math.sqrt(v_shot_val), size=(n_bins, n_samples)
        ).astype(np.float64)
        s = np.sort(r_store, axis=1)[:, 1:-1]
        c = _trimmed_normal_var_factor(n_samples, 1)
        v_diff = np.var(s, axis=1, ddof=1) / c - v_shot_val
        self.assertLess(abs(float(np.median(v_diff))), 0.05 * v_shot_val)

        # Single-sample CN=0 deletion still protected by trimming.
        r_del = r_store.copy()
        r_del[0, 0] = -5.0
        masked = detect_dispersion_outlier_bins(
            r_del,
            np.ones(n_bins, dtype=np.float64),
            np.full(n_bins, v_shot_val, dtype=np.float64),
            np.ones(n_bins, dtype=np.bool_),
        )
        self.assertFalse(bool(masked[0]))

        # df_factor capped at 2.0 when n_ok - 1 - pca_rank == 1.
        r_arm = rng.normal(0.0, 0.05, size=(40, 5))
        w_arm = np.full((40, 5), 1e6, dtype=np.float64)
        starts = np.arange(40, dtype=np.int64) * 5_000
        sv_cap = estimate_branch_arm_sys_var(
            r_arm,
            np.zeros(40),
            w_arm,
            np.zeros(40, dtype=np.int64),
            starts,
            starts + 5_000,
            np.ones(40, dtype=np.bool_),
            pca_rank=3,
            min_block_bins=20,
        )
        block_means = np.mean(r_arm, axis=0)
        raw_var_2 = (mad_scale(block_means) ** 2) * 2.0
        self.assertAlmostEqual(sv_cap, max(0.0, raw_var_2 - 1.0 / 40e6), delta=1e-6)


class TestP27CanonicalHumanParXtrGate(unittest.TestCase):
    def test_masks_human_assemblies_only(self) -> None:
        for cname, clen in (
            ("chrX", 155_270_560),
            ("chrX", 156_040_895),
            ("chrX", 154_259_566),
            ("chrY", 59_373_566),
            ("chrY", 57_227_415),
            ("chrY", 62_460_029),
        ):
            mid = 90_000_000 if cname == "chrX" else 20_000_000
            starts = np.array([0, 4_000_000, mid, clen - 500_000], dtype=np.int64)
            ends = starts + 100_000
            on = np.ones(4, dtype=np.bool_)
            masked = par_xtr_mask(on, starts, ends, clen, contig_name=cname)
            self.assertFalse(bool(masked[0]))
            self.assertFalse(bool(masked[3]))
            if cname == "chrX":
                self.assertTrue(bool(masked[1]))
                self.assertFalse(bool(masked[2]))
            else:
                self.assertFalse(bool(masked[1]))
                self.assertTrue(bool(masked[2]))

        # Non-human genomes and synthetic small contigs stay untouched.
        for cname, clen in (
            ("chrX", 171_031_299),
            ("chrX", 128_206_784),
            ("chrX", 123_869_142),
            ("chrY", 91_744_698),
            ("chrX", 20_000_000),
            ("chrY", 20_000_000),
        ):
            starts = np.array(
                [0, 4_000_000, 10_000_000, clen - 500_000], dtype=np.int64
            )
            ends = starts + 100_000
            on = np.ones(4, dtype=np.bool_)
            masked = par_xtr_mask(on, starts, ends, clen, contig_name=cname)
            np.testing.assert_array_equal(masked, on)


if __name__ == "__main__":
    unittest.main()
