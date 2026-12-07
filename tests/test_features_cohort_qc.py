"""Unit and integration tests for pre-reference cohort anomaly screening."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import yaml
from helpers import make_sample_table
from numpy.typing import NDArray
from typer.testing import CliRunner

from ccnv.cli import app
from ccnv.features.binning import build_coordinate_grid, compute_bin_exposure
from ccnv.features.cohort import (
    Cohort,
    mask_low_coverage_per_contig,
    subset_cohort,
    validate_cohort,
)
from ccnv.features.cohort_qc import (
    _build_gc_strata,
    resolve_cohort_qc_thresholds,
    screen_cohort_samples,
)
from ccnv.io.parquet import read_reference_parquet, write_sample_parquet
from ccnv.models import (
    BRANCH_AUTOSOMAL,
    BRANCH_FEMALE_SEX,
    BRANCH_MALE_SEX,
    BRANCH_PRENATAL_AUTOSOMAL,
    BRANCH_PRENATAL_FFY,
    COORDINATE_SYSTEM,
    NUM_FRAG_BANDS,
    SCHEMA_VERSION,
    AnalysisMode,
    CohortQcAction,
    CohortQcThresholds,
    InvalidInputError,
    ReferenceConfig,
    ReferenceError,
    ReferenceMetadata,
    SampleBuffers,
    SampleMetadata,
    SamplesheetEntry,
)
from ccnv.qc.reference import run_reference_qc_on_table
from ccnv.reference import build_reference_table
from ccnv.reference import run as run_reference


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

    def test_screen_forwards_scratch_dir_when_subsetting_for_sex_check(self) -> None:
        cohort, usable, _ = _make_synthetic_cohort(n_female=6, n_male=6, seed=61)
        cohort.counts[:, 0] = 0.0  # Triggers Check 1 -> sex check subsets cohort.
        sentinel_dir = Path("/tmp/ccnv_sentinel_scratch")
        with patch(
            "ccnv.features.cohort_qc.subset_cohort", wraps=subset_cohort
        ) as spy_subset:
            res = screen_cohort_samples(
                cohort,
                usable=usable,
                autosomes=("chr1", "chr2", "chr18", "chr19", "chr21"),
                sex_contigs=("chrX", "chrY"),
                signal_contig="chrY",
                mode=AnalysisMode.germline,
                scratch_dir=sentinel_dir,
            )
        self.assertEqual(res.flagged_count, 1)
        self.assertEqual(spy_subset.call_count, 1)
        self.assertEqual(spy_subset.call_args.kwargs.get("scratch_dir"), sentinel_dir)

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


class TestReferenceCohortQcIntegration(unittest.TestCase):
    """End-to-end integration tests for --cohort-qc-action exclude|warn|fail and privacy."""

    def _write_cohort_dir(
        self, root: Path, *, n_clean: int = 12, n_bad: int = 2
    ) -> tuple[Path, list[Path]]:
        rng = np.random.default_rng(77)
        contig_lengths = {
            "chr1": 5_000_000,
            "chr2": 5_000_000,
            "chr21": 5_000_000,
            "chrX": 15_000_000,
            "chrY": 15_000_000,
        }
        bin_size = 500_000
        contigs, starts, ends, _ = build_coordinate_grid(contig_lengths, bin_size)
        c_arr = np.asarray(contigs, dtype=object)

        paths: list[Path] = []
        for idx in range(n_clean + n_bad):
            is_male = (idx % 2) == 1
            lam = np.full(c_arr.size, 300.0, dtype=np.float64)
            if is_male:
                lam[c_arr == "chrX"] = 150.0
                lam[c_arr == "chrY"] = 150.0
            else:
                lam[c_arr == "chrY"] = 0.2
            if idx >= n_clean:
                # Inject obvious T21 anomaly.
                lam[c_arr == "chr21"] *= 1.55
            counts = rng.poisson(lam).astype(np.uint32)
            name = (
                f"bad_t21_{idx}.ccnv"
                if idx >= n_clean
                else f"clean_ctrl_{idx:02d}.ccnv"
            )
            p = root / name
            tbl = make_sample_table(
                counts,
                contigs=contigs,
                starts=starts,
                ends=ends,
                contig_lengths=contig_lengths,
                bin_size=bin_size,
            )
            write_sample_parquet(tbl, p)
            paths.append(p)

        sheet = root / "samplesheet.yaml"
        sheet.write_text(
            yaml.safe_dump([{"filepath": str(p)} for p in paths]),
            encoding="utf-8",
        )
        return sheet, paths

    def test_exclude_warn_fail_policies_and_privacy_boundary(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            sheet, _ = self._write_cohort_dir(root, n_clean=12, n_bad=2)

            # 1. Default action='exclude': excludes the 2 T21 samples, writes clean 12-sample ref.
            prefix_excl = root / "ref_excl"
            ref_path = run_reference(
                ReferenceConfig(
                    prefix=prefix_excl,
                    samplesheet_path=sheet,
                    bin_size=500_000,
                    min_cohort_size=10,
                    min_sex_group_size=4,
                    cohort_qc_action=CohortQcAction.exclude,
                    threads=1,
                )
            )
            ref_table, ref_meta = read_reference_parquet(ref_path)
            self.assertEqual(ref_meta.sample_count, 12)
            self.assertIsNotNone(ref_meta.cohort_qc)
            assert ref_meta.cohort_qc is not None
            self.assertEqual(ref_meta.cohort_qc["input_sample_count"], 14)
            self.assertEqual(ref_meta.cohort_qc["retained_sample_count"], 12)
            self.assertEqual(ref_meta.cohort_qc["excluded_count"], 2)
            self.assertEqual(ref_meta.cohort_qc["flagged_indices"], [12, 13])

            # Parquet metadata must NEVER leak sample basenames or filesystem paths.
            raw_meta_text = json.dumps(
                {
                    k.decode(): v.decode()
                    for k, v in (ref_table.schema.metadata or {}).items()
                }
            )
            self.assertNotIn("bad_t21_", raw_meta_text)
            self.assertNotIn("clean_ctrl_", raw_meta_text)
            self.assertNotIn(tmpdir, raw_meta_text)

            # Reference QC JSON MUST contain basename details in cohort.screening.flagged_samples.
            qc_path = root / "ref_excl.ccnv.reference_qc.json"
            qc_data = json.loads(qc_path.read_text(encoding="utf-8"))
            screening = qc_data["cohort"]["screening"]
            self.assertEqual(screening["excluded_count"], 2)
            flagged_names = [s["sample"] for s in screening["flagged_samples"]]
            self.assertEqual(flagged_names, ["bad_t21_12.ccnv", "bad_t21_13.ccnv"])
            self.assertEqual(
                qc_data["run"]["parameters"]["cohort_qc_action"], "exclude"
            )

            # 2. Action='warn': keeps all 14 samples and escalates QC verdict to WARN.
            prefix_warn = root / "ref_warn"
            run_reference(
                ReferenceConfig(
                    prefix=prefix_warn,
                    samplesheet_path=sheet,
                    bin_size=500_000,
                    min_cohort_size=10,
                    min_sex_group_size=4,
                    cohort_qc_action=CohortQcAction.warn,
                    threads=1,
                )
            )
            qc_warn = json.loads(
                (root / "ref_warn.ccnv.reference_qc.json").read_text(encoding="utf-8")
            )
            self.assertEqual(qc_warn["cohort"]["sample_count"], 14)
            self.assertEqual(qc_warn["cohort"]["screening"]["excluded_count"], 0)
            self.assertEqual(qc_warn["cohort"]["screening"]["flagged_count"], 2)
            self.assertGreaterEqual(qc_warn["worst_severity"], 1)
            self.assertTrue(
                any(
                    "retained under --cohort-qc-action warn" in m
                    for m in qc_warn["messages"]
                )
            )

            # 3. Action='fail': aborts before writing .ccnv.
            prefix_fail = root / "ref_fail"
            with self.assertRaises(ReferenceError) as ctx:
                run_reference(
                    ReferenceConfig(
                        prefix=prefix_fail,
                        samplesheet_path=sheet,
                        bin_size=500_000,
                        min_cohort_size=10,
                        min_sex_group_size=4,
                        cohort_qc_action=CohortQcAction.fail,
                        threads=1,
                    )
                )
            self.assertIn("bad_t21_12.ccnv", str(ctx.exception))
            self.assertFalse((root / "ref_fail.ccnv").exists())

            # 4. Exclude dropping below min_cohort_size fails cleanly.
            with self.assertRaises(ReferenceError):
                run_reference(
                    ReferenceConfig(
                        prefix=root / "ref_too_small",
                        samplesheet_path=sheet,
                        bin_size=500_000,
                        min_cohort_size=13,
                        min_sex_group_size=4,
                        cohort_qc_action=CohortQcAction.exclude,
                        threads=1,
                    )
                )

    def test_high_exclusion_fraction_escalates_ref_qc_to_warn_and_cli_option(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            # 3 bad out of 13 = 23.1% (> 20% threshold) -> WARN escalation.
            sheet, _ = self._write_cohort_dir(root, n_clean=10, n_bad=3)
            runner = CliRunner()
            prefix = root / "cli_ref"
            res = runner.invoke(
                app,
                [
                    "reference",
                    "-s",
                    str(sheet),
                    "--prefix",
                    str(prefix),
                    "--bin-size",
                    "500000",
                    "--min-cohort-size",
                    "10",
                    "--min-sex-group-size",
                    "4",
                    "--cohort-qc-action",
                    "exclude",
                    "--threads",
                    "1",
                ],
            )
            self.assertEqual(res.exit_code, 0, msg=res.output)
            qc_data = json.loads(
                (root / "cli_ref.ccnv.reference_qc.json").read_text(encoding="utf-8")
            )
            self.assertGreaterEqual(qc_data["worst_severity"], 1)
            self.assertTrue(
                any("screening excluded 3/13 samples" in m for m in qc_data["messages"])
            )

            # Standalone ref-qc (no sample names) still reads anonymous cohort_qc and warns.
            ref_table, _ = read_reference_parquet(root / "cli_ref.ccnv")
            standalone_qc = run_reference_qc_on_table(
                ref_table, write_json=False, emit_stderr=False, stage="ref-qc"
            )
            self.assertGreaterEqual(standalone_qc.worst_severity, 1)
            self.assertNotIn(
                "flagged_samples", standalone_qc.data["cohort"]["screening"]
            )
            self.assertEqual(
                standalone_qc.data["cohort"]["screening"]["flagged_indices"],
                [10, 11, 12],
            )

            # Legacy ReferenceMetadata without cohort_qc still parses cleanly.
            legacy_meta = ReferenceMetadata(
                bin_size=500_000,
                contig_lengths={"chr1": 1_000_000},
                branches=(BRANCH_AUTOSOMAL,),
            )
            self.assertNotIn("cohort_qc", legacy_meta.to_metadata()["model"])
            roundtrip = ReferenceMetadata.from_dict(
                {
                    "schema_version": legacy_meta.schema_version,
                    "coordinate_system": legacy_meta.coordinate_system,
                    "contig_lengths": legacy_meta.contig_lengths,
                    **legacy_meta.to_metadata(),
                }
            )
            self.assertIsNone(roundtrip.cohort_qc)

    def test_build_reference_table_excludes_sex_anomaly_from_autosomal_branch(
        self,
    ) -> None:
        cohort, _, _ = _make_synthetic_cohort(n_female=6, n_male=6, seed=91)
        c_arr = np.asarray(cohort.contigs, dtype=object)
        # Sample 6 (male) has XXY (diploid chrX) — must be excluded from ALL branches.
        cohort.counts[c_arr == "chrX", 6] *= 2.0
        table = build_reference_table(
            cohort,
            ReferenceConfig(
                prefix=Path("mem_ref"),
                min_cohort_size=10,
                min_sex_group_size=4,
                cohort_qc_action=CohortQcAction.exclude,
            ),
        )
        meta = ReferenceMetadata.from_table(table)
        self.assertEqual(meta.sample_count, 11)
        assert meta.cohort_qc is not None
        self.assertEqual(meta.cohort_qc["flagged_indices"], [6])
        self.assertEqual(meta.cohort_qc["reason_counts"], {"sex_anomaly": 1})

    def test_build_reference_table_prenatal_excludes_fetal_t21_and_maternal_xo(
        self,
    ) -> None:
        rng = np.random.default_rng(109)
        contig_lengths = {
            "chr1": 200_000,
            "chr2": 200_000,
            "chr21": 200_000,
            "chrX": 200_000,
            "chrY": 100_000,
        }
        bin_size = 5000
        contigs, _, _, _ = build_coordinate_grid(contig_lengths, bin_size)
        c_arr = np.asarray(contigs, dtype=object)
        n_bins = c_arr.size

        tables = []
        entries: list[SamplesheetEntry] = []
        # 7 female-fetus + 7 male-fetus clean controls, plus 2 defective controls (idx 14, 15).
        for idx in range(16):
            is_male = (7 <= idx < 14) or (idx == 14)
            ff = 0.08 + 0.01 * (idx % 5)
            base = np.full(n_bins, 240.0, dtype=np.float64)
            if is_male:
                base[c_arr == "chrX"] *= 1.0 - 0.5 * ff
                base[c_arr == "chrY"] = 240.0 * (0.5 * ff)
            else:
                base[c_arr == "chrY"] = 0.2
            if idx == 14:
                # Defective control: fetal T21 (+5.0% shift on chr21).
                base[c_arr == "chr21"] *= 1.05
            elif idx == 15:
                # Defective control: maternal 45,X (0.50x on chrX).
                base[c_arr == "chrX"] *= 0.50

            counts = np.maximum(
                np.round(base + rng.normal(0.0, 0.3, size=n_bins)), 0
            ).astype(np.uint32)
            bands = np.zeros((n_bins, NUM_FRAG_BANDS), dtype=np.uint32)
            short_c = (counts // 4).astype(np.uint32)
            bands[:, 4] = short_c
            bands[:, 10] = counts - short_c
            meta = SampleMetadata(
                schema_version=SCHEMA_VERSION,
                coordinate_system=COORDINATE_SYSTEM,
                bin_size=bin_size,
                contig_order=tuple(contig_lengths.keys()),
                contig_lengths=contig_lengths,
                filters={"min_mapping_quality": 1},
                qc={
                    "effective_reads_examined": 100_000,
                    "effective_reads_kept": 100_000,
                },
            )
            bufs = SampleBuffers(
                meta=meta,
                count=counts,
                paired_count=counts.copy(),
                frag_len_sum=(counts.astype(np.uint64) * 165),
                short_frag_count=short_c,
                endpoint_count=counts.copy(),
                frag_gc_sum=np.full(n_bins, 0.42, dtype=np.float32) * counts,
                frag_bands=bands,
            )
            tables.append(bufs.to_table())
            entries.append(
                SamplesheetEntry(
                    filepath=Path(f"prenatal_{idx:02d}.ccnv"),
                    sex="M" if is_male else "F",
                    ff=ff,
                )
            )

        cohort = validate_cohort(tuple(tables))
        table = build_reference_table(
            cohort,
            ReferenceConfig(
                entries=tuple(entries),
                prefix=Path("mem_prenatal_ref"),
                mode=AnalysisMode.prenatal,
                prenatal_bin_size=100_000,
                min_cohort_size=10,
                min_sex_group_size=5,
                cohort_qc_action=CohortQcAction.exclude,
            ),
        )
        meta = ReferenceMetadata.from_table(table)
        self.assertEqual(meta.sample_count, 14)
        self.assertIsNotNone(meta.prenatal)
        self.assertIsNotNone(meta.cohort_qc)
        assert meta.cohort_qc is not None
        self.assertEqual(meta.cohort_qc["input_sample_count"], 16)
        self.assertEqual(meta.cohort_qc["retained_sample_count"], 14)
        self.assertEqual(meta.cohort_qc["excluded_count"], 2)
        self.assertEqual(meta.cohort_qc["flagged_indices"], [14, 15])
        self.assertEqual(
            meta.cohort_qc["reason_counts"],
            {"autosomal_imbalance": 1, "sex_anomaly": 1},
        )
        self.assertEqual(
            set(meta.branches),
            {
                BRANCH_AUTOSOMAL,
                BRANCH_FEMALE_SEX,
                BRANCH_MALE_SEX,
                BRANCH_PRENATAL_AUTOSOMAL,
                BRANCH_PRENATAL_FFY,
            },
        )


if __name__ == "__main__":
    unittest.main()
