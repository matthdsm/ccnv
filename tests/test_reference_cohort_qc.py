"""End-to-end integration tests for pre-reference cohort anomaly screening."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml
from helpers import make_sample_table
from numpy.typing import NDArray
from test_features_cohort_qc import _make_synthetic_cohort
from typer.testing import CliRunner

from ccnv.cli import app
from ccnv.features.binning import build_coordinate_grid
from ccnv.features.cohort import (
    load_and_assemble_cohort,
    subset_cohort,
    validate_cohort,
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


def _make_paired_buffers(
    contig_lengths: dict[str, int],
    bin_size: int,
    counts: NDArray[np.uint32],
    *,
    frag_len: int = 165,
    ep_mult: int = 1,
    bands: NDArray[np.uint32] | None = None,
) -> SampleBuffers:
    n_bins = counts.size
    short_c = (counts // 4).astype(np.uint32)
    meta = SampleMetadata(
        schema_version=SCHEMA_VERSION,
        coordinate_system=COORDINATE_SYSTEM,
        bin_size=bin_size,
        contig_order=tuple(contig_lengths.keys()),
        contig_lengths=contig_lengths,
        filters={"min_mapping_quality": 1},
        qc={"effective_reads_examined": 100_000, "effective_reads_kept": 100_000},
    )
    return SampleBuffers(
        meta=meta,
        count=counts,
        paired_count=counts.copy(),
        frag_len_sum=(counts.astype(np.uint64) * frag_len),
        short_frag_count=short_c,
        endpoint_count=(counts * ep_mult).astype(np.uint32),
        frag_gc_sum=np.full(n_bins, 0.42, dtype=np.float32) * counts,
        frag_bands=(
            bands
            if bands is not None
            else np.zeros((n_bins, NUM_FRAG_BANDS), dtype=np.uint32)
        ),
    )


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

            raw_meta_text = json.dumps(
                {
                    k.decode(): v.decode()
                    for k, v in (ref_table.schema.metadata or {}).items()
                }
            )
            self.assertNotIn("bad_t21_", raw_meta_text)
            self.assertNotIn("clean_ctrl_", raw_meta_text)
            self.assertNotIn(tmpdir, raw_meta_text)

            qc_path = root / "ref_excl.ccnv.reference_qc.json"
            qc_data = json.loads(qc_path.read_text(encoding="utf-8"))
            screening = qc_data["cohort"]["screening"]
            self.assertEqual(screening["excluded_count"], 2)
            flagged_names = [s["sample"] for s in screening["flagged_samples"]]
            self.assertEqual(flagged_names, ["bad_t21_12.ccnv", "bad_t21_13.ccnv"])
            self.assertEqual(
                qc_data["run"]["parameters"]["cohort_qc_action"], "exclude"
            )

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
                base[c_arr == "chr21"] *= 1.05
            elif idx == 15:
                base[c_arr == "chrX"] *= 0.50

            counts = np.maximum(
                np.round(base + rng.normal(0.0, 0.3, size=n_bins)), 0
            ).astype(np.uint32)
            bands = np.zeros((n_bins, NUM_FRAG_BANDS), dtype=np.uint32)
            short_c = (counts // 4).astype(np.uint32)
            bands[:, 4] = short_c
            bands[:, 10] = counts - short_c
            bufs = _make_paired_buffers(contig_lengths, bin_size, counts, bands=bands)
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

    def test_disk_backed_paired_end_subset_recomputes_frag_covariates_and_provenance(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            contig_lengths = {"chr1": 1_000_000, "chr2": 1_000_000, "chr21": 1_000_000}
            bin_size = 100_000
            contigs, _, _, _ = build_coordinate_grid(contig_lengths, bin_size)
            c_arr = np.asarray(contigs, dtype=str)
            n_bins = c_arr.size

            entries: list[SamplesheetEntry] = []
            for idx in range(12):
                is_bad = idx >= 10
                counts = np.full(n_bins, 200, dtype=np.uint32)
                if is_bad:
                    counts[c_arr == "chr21"] = 320
                bufs = _make_paired_buffers(
                    contig_lengths,
                    bin_size,
                    counts,
                    frag_len=320 if is_bad else 165,
                    ep_mult=2 if is_bad else 1,
                )
                p = root / f"pe_{idx:02d}.ccnv"
                write_sample_parquet(bufs.to_table(), p)
                entries.append(SamplesheetEntry(filepath=p))

            loaded = load_and_assemble_cohort(
                entries, target_bin_size=bin_size, threads=2
            )
            self.assertEqual(loaded.in_memory_tables, ())
            self.assertIsNotNone(loaded.ref_frag_len)
            assert loaded.ref_frag_len is not None
            self.assertGreater(float(np.mean(loaded.ref_frag_len)), 180.0)

            keep = np.array([i < 10 for i in range(12)], dtype=np.bool_)
            sub = subset_cohort(loaded, keep, threads=2)
            self.assertIsNotNone(sub.ref_frag_len)
            self.assertIsNotNone(sub.ref_ep_rate)
            assert sub.ref_frag_len is not None and sub.ref_ep_rate is not None
            self.assertTrue(np.allclose(sub.ref_frag_len, 165.0, atol=1e-4))
            self.assertTrue(np.allclose(sub.ref_ep_rate, 1.0, atol=1e-4))

            sheet = root / "pe_sheet.yaml"
            sheet.write_text(
                yaml.safe_dump([{"filepath": str(e.filepath)} for e in entries]),
                encoding="utf-8",
            )
            custom_thr = CohortQcThresholds(min_autosomal_dev=0.08)
            run_reference(
                ReferenceConfig(
                    prefix=root / "pe_ref",
                    samplesheet_path=sheet,
                    bin_size=bin_size,
                    min_cohort_size=8,
                    cohort_qc_thresholds=custom_thr,
                    threads=1,
                )
            )
            qc_data = json.loads(
                (root / "pe_ref.ccnv.reference_qc.json").read_text(encoding="utf-8")
            )
            self.assertEqual(
                qc_data["run"]["parameters"]["cohort_qc_thresholds"][
                    "min_autosomal_dev"
                ],
                0.08,
            )


if __name__ == "__main__":
    unittest.main()
