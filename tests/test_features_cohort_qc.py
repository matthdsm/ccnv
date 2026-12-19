"""Unit tests for pre-reference cohort anomaly screening checks."""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from numpy.typing import NDArray

from ccnv.features.binning import build_coordinate_grid, compute_bin_exposure
from ccnv.features.cohort import (
    Cohort,
    mask_low_coverage_per_contig,
    subset_cohort,
)
from ccnv.features.cohort_qc import (
    _build_gc_strata,
    _compute_sample_dispersions,
    _dispersion_chunk_rows,
    resolve_cohort_qc_thresholds,
    screen_cohort_samples,
)
from ccnv.features.sex import infer_germline_sex_2d
from ccnv.models import (
    AnalysisMode,
    CohortQcAction,
    CohortQcThresholds,
    InvalidInputError,
    ReferenceError,
)
from ccnv.qc.reference import _evaluate_cohort_screening


def _make_synthetic_cohort(
    n_female: int = 8,
    n_male: int = 8,
    *,
    seed: int = 123,
    bin_size: int = 500_000,
    base_depth: float = 400.0,
    include_gc: bool = False,
) -> tuple[Cohort, NDArray[np.bool_], NDArray[np.float64] | None]:
    """Generate a clean diploid human-like cohort with optional GC-rich chr19."""
    rng = np.random.default_rng(seed)
    contig_lengths = {
        "chr1": 20_000_000,
        "chr2": 20_000_000,
        "chr18": 15_000_000,
        "chr19": 15_000_000,
        "chr21": 15_000_000,
        "chrX": 30_000_000,
        "chrY": 20_000_000,
    }
    contigs, starts, ends, lengths = build_coordinate_grid(contig_lengths, bin_size)
    n_bins = starts.size
    n_samples = n_female + n_male
    c_arr = np.asarray(contigs, dtype=object)

    gc_arr: NDArray[np.float64] | None = None
    if include_gc:
        gc_arr = np.full(n_bins, 0.40, dtype=np.float64)
        gc_arr[c_arr == "chr1"] = np.linspace(0.35, 0.50, int(np.sum(c_arr == "chr1")))
        gc_arr[c_arr == "chr2"] = np.linspace(0.36, 0.48, int(np.sum(c_arr == "chr2")))
        gc_arr[c_arr == "chr18"] = np.linspace(
            0.35, 0.45, int(np.sum(c_arr == "chr18"))
        )
        gc_arr[c_arr == "chr19"] = np.linspace(
            0.50, 0.62, int(np.sum(c_arr == "chr19"))
        )
        gc_arr[c_arr == "chr21"] = np.linspace(
            0.38, 0.46, int(np.sum(c_arr == "chr21"))
        )

    counts = np.zeros((n_bins, n_samples), dtype=np.float32)
    is_x = c_arr == "chrX"
    is_y = c_arr == "chrY"
    for j in range(n_samples):
        is_male = j >= n_female
        scale = float(rng.uniform(0.85, 1.15))
        lam = np.full(n_bins, base_depth * scale, dtype=np.float64)
        if gc_arr is not None:
            # Give samples varying realistic GC slopes (-1.2 to +1.2 around GC=0.42).
            slope = float(rng.uniform(-1.0, 1.0))
            lam *= np.exp(slope * (gc_arr - 0.42))
        if is_male:
            lam[is_x] *= 0.5
            lam[is_y] *= 0.5
        else:
            lam[is_y] = 0.2
        counts[:, j] = rng.poisson(np.maximum(lam, 0.1)).astype(np.float32)

    paths = tuple(Path(f"ctrl_{j:03d}.ccnv") for j in range(n_samples))
    cohort = Cohort(
        counts=counts,
        contigs=contigs,
        starts=starts,
        ends=ends,
        contig_lengths=lengths,
        bin_size=bin_size,
        paths=paths,
    )
    _, c_ids = np.unique(np.asarray(contigs, dtype=str), return_inverse=True)
    exp = compute_bin_exposure(starts, ends, bin_size)
    usable = mask_low_coverage_per_contig(counts, c_ids.astype(np.int32), exp)
    return cohort, usable, gc_arr


class TestCohortQcScreening(unittest.TestCase):
    """Unit tests for all four pre-reference cohort anomaly screening checks."""

    def test_clean_germline_cohort_with_gc_slope_has_zero_flags(self) -> None:
        cohort, usable, gc_arr = _make_synthetic_cohort(
            n_female=10, n_male=10, seed=11, include_gc=True
        )
        # Inject a strong GC tilt on sample 0 that shifts raw chr19 by ~-18%.
        assert gc_arr is not None
        cohort.counts[:, 0] = (
            cohort.counts[:, 0].astype(np.float64) * np.exp(-1.5 * (gc_arr - 0.42))
        ).astype(np.float32)

        res = screen_cohort_samples(
            cohort,
            usable=usable,
            autosomes=("chr1", "chr2", "chr18", "chr19", "chr21"),
            sex_contigs=("chrX", "chrY"),
            signal_contig="chrY",
            mode=AnalysisMode.germline,
            action=CohortQcAction.exclude,
            cohort_gc=gc_arr,
        )
        self.assertEqual(res.flagged_count, 0, msg=res.format_warning_lines())
        self.assertEqual(res.excluded_count, 0)
        self.assertEqual(res.retained_sample_count, 20)

    def test_flags_low_depth_empty_autosome_aneuploidy_sex_and_dispersion(self) -> None:
        cohort, usable, gc_arr = _make_synthetic_cohort(
            n_female=10, n_male=10, seed=21, include_gc=True
        )
        c_arr = np.asarray(cohort.contigs, dtype=object)

        # 0: Failed low-depth library with empty chr21.
        cohort.counts[:, 0] = np.floor(cohort.counts[:, 0] * 0.01)
        cohort.counts[c_arr == "chr21", 0] = 0.0

        # 1: Constitutional T21 (+50% on chr21).
        cohort.counts[c_arr == "chr21", 1] *= 1.50

        # 2: Complex tumor-like aneuploidy (chr18 +45%, chr21 +90%, chr2 -30%).
        cohort.counts[c_arr == "chr18", 2] *= 1.45
        cohort.counts[c_arr == "chr21", 2] *= 1.90
        cohort.counts[c_arr == "chr2", 2] *= 0.70

        # 10 (male): 47,XXY sex anomaly (chrX doubled to diploid).
        cohort.counts[c_arr == "chrX", 10] *= 2.0

        # 11 (male): 47,XYY sex anomaly (chrY doubled).
        cohort.counts[c_arr == "chrY", 11] *= 2.0

        # 3: High-dispersion noisy library (alternating +60% / -60%, zero net chr shift).
        auto_idx = np.flatnonzero(
            np.isin(c_arr, ("chr1", "chr2", "chr18", "chr19", "chr21"))
        )
        factors = np.where(np.arange(auto_idx.size) % 2 == 0, 1.65, 0.35)
        cohort.counts[auto_idx, 3] = (
            cohort.counts[auto_idx, 3].astype(np.float64) * factors
        ).astype(np.float32)

        res = screen_cohort_samples(
            cohort,
            usable=usable,
            autosomes=("chr1", "chr2", "chr18", "chr19", "chr21"),
            sex_contigs=("chrX", "chrY"),
            signal_contig="chrY",
            mode=AnalysisMode.germline,
            action=CohortQcAction.exclude,
            cohort_gc=gc_arr,
        )
        by_idx = {s.index: s for s in res.flagged_samples}
        self.assertEqual(set(by_idx.keys()), {0, 1, 2, 3, 10, 11})
        self.assertIn("low_depth", by_idx[0].reasons)
        self.assertIn("empty_autosome", by_idx[0].reasons)
        self.assertIn("autosomal_imbalance", by_idx[1].reasons)
        self.assertIn("chr21", by_idx[1].metrics["abnormal_contigs"])
        self.assertIn("autosomal_imbalance", by_idx[2].reasons)
        self.assertIn("high_dispersion", by_idx[3].reasons)
        self.assertIn("sex_anomaly", by_idx[10].reasons)
        self.assertIn("sex_anomaly", by_idx[11].reasons)
        self.assertEqual(res.excluded_count, 6)
        self.assertEqual(res.retained_sample_count, 14)

        # Verify Parquet summary is strictly anonymous (no filenames or paths).
        pq_summary = res.to_parquet_summary()
        pq_text = json.dumps(pq_summary)
        self.assertNotIn("ctrl_", pq_text)
        self.assertNotIn(".ccnv", pq_text)
        self.assertEqual(pq_summary["flagged_indices"], [0, 1, 2, 3, 10, 11])

        # Verify warning formatting includes basenames and reasons.
        lines = res.format_warning_lines(max_samples=3)
        self.assertTrue(any("ctrl_000.ccnv" in line for line in lines))
        self.assertTrue(any("more flagged sample" in line for line in lines))

    def test_prenatal_mode_flags_fetal_trisomy_and_maternal_xo_not_male_fetus(
        self,
    ) -> None:
        # Simulate a maternal cfDNA cohort: diploid maternal chrX with small male-fetus shift (-4%).
        cohort, usable, gc_arr = _make_synthetic_cohort(
            n_female=20, n_male=0, seed=31, base_depth=2000.0, include_gc=True
        )
        c_arr = np.asarray(cohort.contigs, dtype=object)
        # Half carry male fetuses: -4% chrX shift, ~5% FF on chrY (must NOT be flagged).
        for j in range(10, 20):
            cohort.counts[c_arr == "chrX", j] *= 0.96
            cohort.counts[c_arr == "chrY", j] = 20.0

        # Sample 1: Fetal T21 at ~8% FF -> +4% shift on chr21.
        cohort.counts[c_arr == "chr21", 1] *= 1.04

        # Sample 2: Maternal 45,X -> -50% shift on chrX.
        cohort.counts[c_arr == "chrX", 2] *= 0.50

        res = screen_cohort_samples(
            cohort,
            usable=usable,
            autosomes=("chr1", "chr2", "chr18", "chr19", "chr21"),
            sex_contigs=("chrX", "chrY"),
            signal_contig="chrY",
            mode=AnalysisMode.prenatal,
            action=CohortQcAction.exclude,
            cohort_gc=gc_arr,
        )
        by_idx = {s.index: s for s in res.flagged_samples}
        self.assertEqual(set(by_idx.keys()), {1, 2})
        self.assertIn("autosomal_imbalance", by_idx[1].reasons)
        self.assertIn("sex_anomaly", by_idx[2].reasons)

    def test_single_contig_and_empty_cohort_and_threshold_validation(self) -> None:
        cohort, usable, _ = _make_synthetic_cohort(n_female=5, n_male=0, seed=41)
        # Single autosome skips Check 2 cleanly.
        res = screen_cohort_samples(
            cohort,
            usable=usable,
            autosomes=("chr1",),
            sex_contigs=(),
            signal_contig=None,
            mode=AnalysisMode.germline,
        )
        self.assertEqual(res.flagged_count, 0)

        # Empty cohort returns empty result.
        empty_cohort = Cohort(
            counts=np.empty((cohort.counts.shape[0], 0), dtype=np.float32),
            contigs=cohort.contigs,
            starts=cohort.starts,
            ends=cohort.ends,
            contig_lengths=cohort.contig_lengths,
            bin_size=cohort.bin_size,
            paths=(),
        )
        empty_res = screen_cohort_samples(
            empty_cohort,
            usable=usable,
            autosomes=("chr1", "chr2"),
            sex_contigs=(),
            signal_contig=None,
        )
        self.assertEqual(empty_res.input_sample_count, 0)
        self.assertEqual(empty_res.flagged_count, 0)

        # Invalid usable length raises InvalidInputError.
        with self.assertRaises(InvalidInputError):
            screen_cohort_samples(
                cohort,
                usable=usable[:-1],
                autosomes=("chr1", "chr2"),
                sex_contigs=(),
                signal_contig=None,
            )

        # Threshold validation and mode resolution.
        g_cfg, g_dev, g_z = resolve_cohort_qc_thresholds("germline")
        p_cfg, p_dev, p_z = resolve_cohort_qc_thresholds("prenatal")
        self.assertGreater(g_dev, p_dev)
        self.assertLess(g_z, p_z)
        self.assertEqual(g_cfg.min_relative_depth, p_cfg.min_relative_depth)
        with self.assertRaises(ValueError):
            CohortQcThresholds(min_relative_depth=1.0)
        with self.assertRaises(ValueError):
            CohortQcThresholds(min_autosomal_dev=0.0)
        with self.assertRaises(ValueError):
            CohortQcThresholds(dispersion_min_ratio=0.5)

    def test_build_gc_strata_merges_adjacent_sparse_strata(self) -> None:
        # Skewed values with ties producing sparse strata followed by dense strata.
        gc_vals = np.concatenate(
            [
                np.array([0.10, 0.11, 0.12]),  # sparse tail
                np.array([0.20, 0.21, 0.22, 0.23]),  # adjacent sparse tail
                np.full(25, 0.40),  # dense stratum
                np.full(25, 0.55),  # dense stratum
                np.array([np.nan, np.inf]),
            ]
        )
        res = _build_gc_strata(gc_vals)
        self.assertIsNotNone(res)
        assert res is not None
        strata, n_strata = res
        self.assertGreaterEqual(n_strata, 2)
        self.assertTrue(np.all(strata[-2:] == -1))
        for b in range(n_strata):
            self.assertGreaterEqual(int(np.count_nonzero(strata == b)), 10)

        # Two adjacent sparse bins (<10 each) with two dense bins merge cleanly without self-merge.
        gc_adj = np.concatenate(
            [
                np.full(6, 0.10),
                np.full(6, 0.20),
                np.full(6, 0.30),
                np.full(40, 0.45),
                np.full(42, 0.60),
            ]
        )
        res_adj = _build_gc_strata(gc_adj)
        self.assertIsNotNone(res_adj)
        assert res_adj is not None
        strata_adj, n_adj = res_adj
        self.assertGreaterEqual(n_adj, 2)
        for b in range(n_adj):
            self.assertGreaterEqual(int(np.count_nonzero(strata_adj == b)), 10)

        # Small continuous cohort (45 bins) adapts target stratum count cleanly.
        res_small = _build_gc_strata(np.linspace(0.30, 0.65, 45))
        self.assertIsNotNone(res_small)
        assert res_small is not None
        strata_s, n_s = res_small
        self.assertEqual(n_s, 4)
        for b in range(n_s):
            self.assertGreaterEqual(int(np.count_nonzero(strata_s == b)), 10)

        # Fewer than 2 distinct valid strata falls back to None.
        degenerate = np.concatenate([np.linspace(0.1, 0.2, 8), np.full(25, 0.50)])
        self.assertIsNone(_build_gc_strata(degenerate))

    def test_screen_uses_sample_mask_instead_of_subset_copy_for_sex_check(self) -> None:
        cohort, usable, _ = _make_synthetic_cohort(n_female=6, n_male=6, seed=61)
        cohort.counts[:, 0] = 0.0  # Triggers Check 1 -> sex check masks sample 0.
        with patch(
            "ccnv.features.cohort_qc.infer_germline_sex_2d",
            wraps=infer_germline_sex_2d,
        ) as spy_sex:
            res = screen_cohort_samples(
                cohort,
                usable=usable,
                autosomes=("chr1", "chr2", "chr18", "chr19", "chr21"),
                sex_contigs=("chrX", "chrY"),
                signal_contig="chrY",
                mode=AnalysisMode.germline,
            )
        self.assertEqual(res.flagged_count, 1)
        self.assertEqual(spy_sex.call_count, 1)
        s_mask = spy_sex.call_args.kwargs.get("sample_mask")
        self.assertIsNotNone(s_mask)
        assert s_mask is not None
        self.assertFalse(bool(s_mask[0]))
        self.assertTrue(bool(np.all(s_mask[1:])))

    def test_loco_gc_does_not_absorb_disjoint_chromosome_trisomy(self) -> None:
        # Two autosomes with disjoint constant GC: chr1=0.30, chr21=0.55 (20 bins each).
        contig_lengths = {"chr1": 2_000_000, "chr21": 2_000_000}
        bin_size = 100_000
        contigs, starts, ends, lengths = build_coordinate_grid(contig_lengths, bin_size)
        c_arr = np.asarray(contigs, dtype=str)
        n_bins = starts.size
        gc_arr = np.where(c_arr == "chr1", 0.30, 0.55).astype(np.float64)
        counts = np.full((n_bins, 10), 200.0, dtype=np.float32)
        counts[c_arr == "chr21", 0] = 300.0  # +50% on chr21.
        cohort = Cohort(
            counts=counts,
            contigs=contigs,
            starts=starts,
            ends=ends,
            contig_lengths=lengths,
            bin_size=bin_size,
            paths=tuple(Path(f"d_{j}.ccnv") for j in range(10)),
        )
        res = screen_cohort_samples(
            cohort,
            usable=np.ones(n_bins, dtype=np.bool_),
            autosomes=("chr1", "chr21"),
            sex_contigs=(),
            signal_contig=None,
            mode=AnalysisMode.germline,
            cohort_gc=gc_arr,
        )
        self.assertEqual([s.index for s in res.flagged_samples], [0])
        self.assertIn("autosomal_imbalance", res.flagged_samples[0].reasons)
        self.assertIn("chr21", res.flagged_samples[0].metrics["abnormal_contigs"])

    def test_loco_gc_budget_exceeded_falls_back_to_uncorrected_without_self_masking(
        self,
    ) -> None:
        # 22 autosomes x 10 shared GC strata x 600 samples exceeds 1 MiB LOCO budget
        # (22 * 10 * 600 * 8 = 1.056 MiB > 1 MiB), so GC detrending falls back cleanly
        # to uncorrected fractions rather than self-fitting global GC counts.
        contig_lengths = {f"chr{i}": 1_000_000 for i in range(1, 23)}
        bin_size = 100_000
        contigs, starts, ends, lengths = build_coordinate_grid(contig_lengths, bin_size)
        c_arr = np.asarray(contigs, dtype=str)
        n_bins = starts.size
        gc_arr = np.tile(np.linspace(0.32, 0.58, 10), 22).astype(np.float64)
        counts = np.full((n_bins, 600), 100.0, dtype=np.float32)
        counts[c_arr == "chr21", 0] = 150.0  # +50% on chr21.
        cohort = Cohort(
            counts=counts,
            contigs=contigs,
            starts=starts,
            ends=ends,
            contig_lengths=lengths,
            bin_size=bin_size,
            paths=tuple(Path(f"b_{j}.ccnv") for j in range(600)),
        )
        res = screen_cohort_samples(
            cohort,
            usable=np.ones(n_bins, dtype=np.bool_),
            autosomes=tuple(contig_lengths.keys()),
            sex_contigs=(),
            signal_contig=None,
            mode=AnalysisMode.germline,
            cohort_gc=gc_arr,
            max_batch_memory_mb=1,
        )
        self.assertEqual([s.index for s in res.flagged_samples], [0])
        self.assertIn("autosomal_imbalance", res.flagged_samples[0].reasons)
        self.assertIn("chr21", res.flagged_samples[0].metrics["abnormal_contigs"])

    def test_dispersion_masked_noncontiguous_rows_and_small_budget(self) -> None:
        # Verify chunk sizing honors tight memory budgets (< 64 rows when needed).
        self.assertEqual(_dispersion_chunk_rows(5000, 4, 1), 10)
        self.assertEqual(_dispersion_chunk_rows(5000, 4, 256), 2684)

        cohort, usable, _ = _make_synthetic_cohort(n_female=10, n_male=0, seed=171)
        # Mask every 5th bin to force non-contiguous auto_idx gathers and add 2 low-depth cols.
        usable_masked = usable.copy()
        usable_masked[::5] = False
        cohort.counts[:, 0] = 0.0
        cohort.counts[:, 1] = 0.0
        c_arr = np.asarray(cohort.contigs, dtype=str)
        auto_idx = np.flatnonzero(
            np.isin(c_arr, ("chr1", "chr2", "chr18", "chr19", "chr21")) & usable_masked
        )
        _, inv = np.unique(c_arr[auto_idx], return_inverse=True)
        base_mask = np.array([j >= 2 for j in range(10)], dtype=np.bool_)
        rel_depth = np.where(base_mask, 1.0, 0.0)

        mad_big, ok_big = _compute_sample_dispersions(
            cohort.counts,
            auto_idx,
            inv.astype(np.intp),
            cohort.starts,
            cohort.ends,
            rel_depth,
            base_mask,
            max_batch_memory_mb=256,
        )
        with patch("ccnv.features.cohort_qc._dispersion_chunk_rows", return_value=7):
            mad_tiny, ok_tiny = _compute_sample_dispersions(
                cohort.counts,
                auto_idx,
                inv.astype(np.intp),
                cohort.starts,
                cohort.ends,
                rel_depth,
                base_mask,
                max_batch_memory_mb=1,
            )
        self.assertTrue(ok_big)
        self.assertTrue(ok_tiny)
        self.assertTrue(
            np.allclose(mad_big[base_mask], mad_tiny[base_mask], atol=1e-12)
        )

    def test_prenatal_maternal_x_check_uses_baseline_min_not_min_sex_group_size(
        self,
    ) -> None:
        cohort, usable, gc_arr = _make_synthetic_cohort(
            n_female=12, n_male=0, seed=131, base_depth=2000.0, include_gc=True
        )
        c_arr = np.asarray(cohort.contigs, dtype=str)
        cohort.counts[c_arr == "chrX", 2] *= 0.50  # Maternal 45,X.
        res = screen_cohort_samples(
            cohort,
            usable=usable,
            autosomes=("chr1", "chr2", "chr18", "chr19", "chr21"),
            sex_contigs=("chrX", "chrY"),
            signal_contig="chrY",
            mode=AnalysisMode.prenatal,
            min_sex_group_size=13,  # > 12 controls; must NOT skip maternal chrX check.
            cohort_gc=gc_arr,
        )
        self.assertEqual([s.index for s in res.flagged_samples], [2])
        self.assertIn("sex_anomaly", res.flagged_samples[0].reasons)

    def test_zero_baseline_contig_skipped_without_flagging_clean_controls(self) -> None:
        contig_lengths = {"chr1": 2_000_000, "chr2": 2_000_000}
        bin_size = 100_000
        contigs, starts, ends, lengths = build_coordinate_grid(contig_lengths, bin_size)
        c_arr = np.asarray(contigs, dtype=str)
        n_bins = starts.size
        counts = np.zeros((n_bins, 10), dtype=np.float32)
        counts[c_arr == "chr1", :] = 50.0  # 1,000 reads per sample on chr1.
        counts[c_arr == "chr2", 6:] = 1.0  # 6/10 have 0 reads -> median 0 on chr2.
        cohort = Cohort(
            counts=counts,
            contigs=contigs,
            starts=starts,
            ends=ends,
            contig_lengths=lengths,
            bin_size=bin_size,
            paths=tuple(Path(f"z_{j}.ccnv") for j in range(10)),
        )
        res2 = screen_cohort_samples(
            cohort,
            usable=np.ones(n_bins, dtype=np.bool_),
            autosomes=("chr1", "chr2"),
            sex_contigs=(),
            signal_contig=None,
            mode=AnalysisMode.germline,
        )
        self.assertEqual(res2.flagged_count, 0)

        # With a third populated contig chr3, dead chr2 is skipped while chr3 T21 is caught.
        contig_lengths3 = {"chr1": 2_000_000, "chr2": 2_000_000, "chr3": 2_000_000}
        c3, s3, e3, l3 = build_coordinate_grid(contig_lengths3, bin_size)
        ca3 = np.asarray(c3, dtype=str)
        cnt3 = np.zeros((s3.size, 10), dtype=np.float32)
        cnt3[ca3 == "chr1", :] = 50.0
        cnt3[ca3 == "chr2", 6:] = 1.0
        cnt3[ca3 == "chr3", :] = 50.0
        cnt3[ca3 == "chr3", 0] = 75.0
        cohort3 = Cohort(
            counts=cnt3,
            contigs=c3,
            starts=s3,
            ends=e3,
            contig_lengths=l3,
            bin_size=bin_size,
            paths=tuple(Path(f"z3_{j}.ccnv") for j in range(10)),
        )
        res3 = screen_cohort_samples(
            cohort3,
            usable=np.ones(s3.size, dtype=np.bool_),
            autosomes=("chr1", "chr2", "chr3"),
            sex_contigs=(),
            signal_contig=None,
            mode=AnalysisMode.germline,
            max_batch_memory_mb=1,
        )
        self.assertEqual([s.index for s in res3.flagged_samples], [0])
        self.assertIn("chr3", res3.flagged_samples[0].metrics["abnormal_contigs"])
        self.assertNotIn("chr2", res3.flagged_samples[0].metrics["abnormal_contigs"])

    def test_evaluate_cohort_screening_severity_isolated_from_branch_qc(self) -> None:
        self.assertEqual(_evaluate_cohort_screening(None, None), (None, 0, None))
        _, sev_warn_flag, msg_warn = _evaluate_cohort_screening(
            {
                "action": "warn",
                "flagged_count": 2,
                "excluded_count": 0,
                "input_sample_count": 10,
            },
            None,
        )
        self.assertEqual(sev_warn_flag, 1)
        self.assertIsNotNone(msg_warn)
        _, sev_warn_clean, msg_clean = _evaluate_cohort_screening(
            {
                "action": "warn",
                "flagged_count": 0,
                "excluded_count": 0,
                "input_sample_count": 10,
            },
            None,
        )
        self.assertEqual(sev_warn_clean, 0)
        self.assertIsNone(msg_clean)
        # Exactly 20.0% excluded stays severity 0; > 20% escalates to severity 1.
        _, sev_eq20, msg_eq20 = _evaluate_cohort_screening(
            {
                "action": "exclude",
                "flagged_count": 2,
                "excluded_count": 2,
                "input_sample_count": 10,
            },
            None,
        )
        self.assertEqual(sev_eq20, 0)
        self.assertIsNone(msg_eq20)
        _, sev_gt20, msg_gt20 = _evaluate_cohort_screening(
            {
                "action": "exclude",
                "flagged_count": 3,
                "excluded_count": 3,
                "input_sample_count": 13,
            },
            None,
        )
        self.assertEqual(sev_gt20, 1)
        self.assertIsNotNone(msg_gt20)

    def test_subset_cohort_preserves_and_validates(self) -> None:
        cohort, _, _ = _make_synthetic_cohort(n_female=4, n_male=4, seed=51)
        all_true = np.ones(8, dtype=np.bool_)
        self.assertIs(subset_cohort(cohort, all_true), cohort)

        keep = np.array([True, False, True, True, True, True, True, False])
        sub = subset_cohort(cohort, keep)
        self.assertEqual(sub.counts.shape[1], 6)
        self.assertEqual(len(sub.paths), 6)
        self.assertEqual(sub.paths[1].name, "ctrl_002.ccnv")

        with self.assertRaises(ReferenceError):
            subset_cohort(cohort, np.zeros(8, dtype=np.bool_))
        with self.assertRaises(InvalidInputError):
            subset_cohort(cohort, np.ones(3, dtype=np.bool_))


if __name__ == "__main__":
    unittest.main()
