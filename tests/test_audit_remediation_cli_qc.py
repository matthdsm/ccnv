"""Regression tests for audit remediation in CLI, config, stage runners, and predict QC."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from test_cli import _write_sample, _write_samplesheet
from test_qc import _make_predict_sample_table
from typer.testing import CliRunner

from ccnv.cli import app
from ccnv.models import (
    MAX_SCHEMA_COORD,
    BinResult,
    ExtractConfig,
    PredictConfig,
    ReferenceConfig,
    ReferenceError,
    SamplesheetEntry,
)
from ccnv.predict import run as run_predict
from ccnv.qc.predict import build_predict_qc_payload
from ccnv.reference import _validate_config as validate_reference_config
from ccnv.reference import run as run_reference
from ccnv.report import write_outputs


class TestAuditRemediationCliQc(unittest.TestCase):
    def test_tilde_prefix_expands_consistently_in_write_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            fake_home = Path(tmpdir) / "home"
            fake_home.mkdir()
            bins = (
                BinResult(
                    branch="autosomal",
                    contigs=("chr1",),
                    starts=np.array([0], dtype=np.int64),
                    ends=np.array([5000], dtype=np.int64),
                    ratios=np.array([0.0], dtype=np.float64),
                    zscores=np.array([0.0], dtype=np.float64),
                    weights=np.array([1.0], dtype=np.float64),
                    reference_sizes=np.array([10], dtype=np.int64),
                    masked=np.array([False], dtype=np.bool_),
                ),
            )
            with patch.dict(os.environ, {"HOME": str(fake_home)}):
                out = write_outputs(
                    prefix=Path("~/out/s1"),
                    bins=bins,
                    segments=(),
                    contig_lengths={"chr1": 5000},
                    plot=True,
                    vcf=True,
                )
            expected_dir = fake_home / "out"
            self.assertEqual(out.bins_bed.parent, expected_dir)
            self.assertEqual(out.segments_bed.parent, expected_dir)
            self.assertEqual(out.calls_bed.parent, expected_dir)
            assert out.plot_html is not None
            self.assertEqual(out.plot_html.parent, expected_dir)
            self.assertTrue(out.bins_bed.is_file())
            self.assertTrue(out.plot_html.is_file())

    def test_cli_reference_bin_size_defaults_none_for_cohort_and_5000_for_fasta(
        self,
    ) -> None:
        runner = CliRunner()
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            sample = _write_sample(root / "s1.ccnv")
            sheet = _write_samplesheet(root / "samples.yaml", [sample])
            fasta = root / "ref.fa"
            fasta.write_text(">chr1\n" + "ACGT" * 2500 + "\n", encoding="utf-8")

            with patch("ccnv.reference.run") as run_mock:
                res_cohort = runner.invoke(
                    app,
                    ["reference", "-s", str(sheet), "--prefix", str(root / "rc")],
                )
            self.assertEqual(res_cohort.exit_code, 0, res_cohort.output)
            self.assertIsNone(run_mock.call_args.args[0].bin_size)

            with patch("ccnv.reference.run") as run_mock:
                res_fasta = runner.invoke(
                    app,
                    ["reference", "--fasta", str(fasta), "--prefix", str(root / "rf")],
                )
            self.assertEqual(res_fasta.exit_code, 0, res_fasta.output)
            self.assertEqual(run_mock.call_args.args[0].bin_size, 5000)

            # Real CLI run captures resolved bin_size in QC JSON provenance.
            import json

            fa_prefix = root / "rf_real"
            res_fasta_real = runner.invoke(
                app,
                ["reference", "--fasta", str(fasta), "--prefix", str(fa_prefix)],
            )
            self.assertEqual(res_fasta_real.exit_code, 0, res_fasta_real.output)
            fa_qc = json.loads(
                (root / "rf_real.ccnv.reference_qc.json").read_text(encoding="utf-8")
            )
            self.assertEqual(fa_qc["run"]["parameters"]["bin_size"], 5000)

            cohort_prefix = root / "rc_real"
            s_a = _write_sample(root / "sa.ccnv")
            s_b = _write_sample(root / "sb.ccnv")
            s_c = _write_sample(root / "sc.ccnv")
            sheet3 = root / "sheet3.yaml"
            sheet3.write_text(
                "".join(f"- filepath: {p}\n" for p in (s_a, s_b, s_c)),
                encoding="utf-8",
            )
            res_cohort_real = runner.invoke(
                app,
                [
                    "reference",
                    "-s",
                    str(sheet3),
                    "--min-cohort-size",
                    "3",
                    "--prefix",
                    str(cohort_prefix),
                ],
            )
            self.assertEqual(res_cohort_real.exit_code, 0, res_cohort_real.output)
            cohort_qc = json.loads(
                (root / "rc_real.ccnv.reference_qc.json").read_text(encoding="utf-8")
            )
            self.assertIsNone(cohort_qc["run"]["parameters"]["bin_size"])

    def test_config_and_cli_enforce_uint32_bin_size_and_pos_mask_repeats(self) -> None:
        too_big = MAX_SCHEMA_COORD + 1
        with self.assertRaises(ValueError):
            ExtractConfig(alignment=Path("a.bam"), prefix=Path("out"), bin_size=too_big)
        with self.assertRaises(ValueError):
            ReferenceConfig(prefix=Path("out"), bin_size=too_big)
        with self.assertRaises(ValueError):
            PredictConfig(
                sample=Path("s.ccnv"),
                reference=Path("r.ccnv"),
                prefix=Path("out"),
                mask_repeats=0,
            )

        runner = CliRunner()
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            bam = root / "a.bam"
            bam.write_bytes(b"")
            res = runner.invoke(app, ["extract", str(bam), "--bin-size", str(too_big)])
            self.assertNotEqual(res.exit_code, 0)

    def test_predict_qc_lambda_gc_is_none_when_all_bins_masked_or_nonfinite(
        self,
    ) -> None:
        table = _make_predict_sample_table()
        all_masked = (
            BinResult(
                branch="autosomal",
                contigs=("chr1",),
                starts=np.array([0], dtype=np.int64),
                ends=np.array([5000], dtype=np.int64),
                ratios=np.array([np.nan], dtype=np.float64),
                zscores=np.array([np.nan], dtype=np.float64),
                weights=np.array([0.0], dtype=np.float64),
                reference_sizes=np.array([0], dtype=np.int64),
                masked=np.array([True], dtype=np.bool_),
            ),
        )
        payload = build_predict_qc_payload(
            "germline", table, (), bin_results=all_masked
        )
        self.assertIsNone(payload["read_metrics"]["lambda_gc"])

        nonfinite_z = (
            BinResult(
                branch="autosomal",
                contigs=("chr1",),
                starts=np.array([0], dtype=np.int64),
                ends=np.array([5000], dtype=np.int64),
                ratios=np.array([0.0], dtype=np.float64),
                zscores=np.array([np.nan], dtype=np.float64),
                weights=np.array([1.0], dtype=np.float64),
                reference_sizes=np.array([10], dtype=np.int64),
                masked=np.array([False], dtype=np.bool_),
            ),
        )
        payload2 = build_predict_qc_payload(
            "germline", table, (), bin_results=nonfinite_z
        )
        self.assertIsNone(payload2["read_metrics"]["lambda_gc"])

    def test_predict_warns_on_conflicting_flag_pairs(self) -> None:
        cases = (
            (
                PredictConfig(
                    sample=Path("s.ccnv"),
                    reference=Path("r.ccnv"),
                    prefix=Path("out"),
                    mode="prenatal",
                    sex="male",
                ),
                "--sex is ignored",
            ),
            (
                PredictConfig(
                    sample=Path("s.ccnv"),
                    reference=Path("r.ccnv"),
                    prefix=Path("out"),
                    mode="germline",
                    twins=True,
                ),
                "--twins is ignored",
            ),
            (
                PredictConfig(
                    sample=Path("s.ccnv"),
                    reference=Path("r.ccnv"),
                    prefix=Path("out"),
                    vcf=False,
                    bins_vcf=True,
                ),
                "--bins-vcf is ignored",
            ),
        )
        for cfg, needle in cases:
            with (
                patch("ccnv.predict.load_inputs", side_effect=RuntimeError("stop")),
                self.assertLogs("ccnv.predict", level="WARNING") as cm,
                self.assertRaisesRegex(RuntimeError, "stop"),
            ):
                run_predict(cfg)
            self.assertTrue(any(needle in line for line in cm.output))

    def test_reference_validate_config_rejects_overlap_and_duplicate_entries(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            s1 = Path(tmpdir) / "s1.ccnv"
            s1.write_bytes(b"")
            with self.assertRaisesRegex(ReferenceError, "not both"):
                validate_reference_config(
                    ReferenceConfig(
                        prefix=Path(tmpdir) / "ref",
                        samplesheet_path=Path(tmpdir) / "samples.yaml",
                        entries=(SamplesheetEntry(filepath=s1),),
                    )
                )
            with self.assertRaisesRegex(ReferenceError, "duplicate"):
                validate_reference_config(
                    ReferenceConfig(
                        prefix=Path(tmpdir) / "ref",
                        entries=(
                            SamplesheetEntry(filepath=s1),
                            SamplesheetEntry(filepath=s1),
                        ),
                    )
                )

    def test_reference_run_does_not_write_parquet_when_input_fingerprint_fails(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            sample = _write_sample(root / "s1.ccnv")
            prefix = root / "ref"
            ref_tbl = _make_predict_sample_table()
            with (
                patch("ccnv.reference._load_cohort"),
                patch("ccnv.reference.build_reference_table", return_value=ref_tbl),
                patch(
                    "ccnv.reference.compute_stage_fingerprints",
                    side_effect=OSError("nfs timeout"),
                ),
                self.assertRaisesRegex(ReferenceError, "nfs timeout"),
            ):
                run_reference(
                    ReferenceConfig(
                        prefix=prefix,
                        entries=(SamplesheetEntry(filepath=sample),),
                        qc_report=True,
                    )
                )
            self.assertFalse((root / "ref.ccnv").exists())

    def test_metric_int_handles_large_int_without_overflow(self) -> None:
        from ccnv.qc.sample import _metric_int

        huge = 10**309
        self.assertEqual(_metric_int({"n": huge}, "n"), huge)
        self.assertEqual(_metric_int({"n": float("nan")}, "n", default=7), 7)
        self.assertEqual(_metric_int({"n": float("inf")}, "n", default=7), 7)
        self.assertEqual(_metric_int({"n": True}, "n", default=7), 7)
        self.assertEqual(_metric_int({"n": 12.9}, "n"), 12)
        self.assertEqual(
            _metric_int({"old": 5}, "new", default=0, fallback_key="old"), 5
        )

    def test_run_reference_evaluates_qc_once_and_writes_provenance(self) -> None:
        import json

        from ccnv.qc.reference import run_reference_qc_on_table as real_qc

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            fasta = root / "ref.fa"
            fasta.write_text(">chr1\n" + "ACGT" * 2500 + "\n", encoding="utf-8")
            prefix = root / "flat_ref"
            with patch(
                "ccnv.reference.run_reference_qc_on_table", wraps=real_qc
            ) as mock_qc:
                run_reference(
                    ReferenceConfig(
                        fasta=fasta,
                        bin_size=5000,
                        prefix=prefix,
                        qc_report=True,
                    )
                )
            self.assertEqual(mock_qc.call_count, 1)
            qc_json = json.loads(
                (root / "flat_ref.ccnv.reference_qc.json").read_text(encoding="utf-8")
            )
            self.assertIn("reference_parquet", qc_json["run"]["outputs"])


if __name__ == "__main__":
    unittest.main()
