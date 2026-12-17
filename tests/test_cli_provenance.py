"""Contract and integration tests for stage-tagged QC JSON filenames and run provenance."""

from __future__ import annotations

import ast
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from collections.abc import Callable
from pathlib import Path
from typing import get_args
from unittest.mock import patch

import pysam
import typer.main
import yaml
from typer.testing import CliRunner

import ccnv
from ccnv._core import CORE_VERSION
from ccnv.cli import app
from ccnv.extract import run as run_extract
from ccnv.models import (
    SCHEMA_VERSION,
    ExtractConfig,
    PredictConfig,
    QCStage,
    ReferenceConfig,
    ReferenceGCConfig,
    ReferenceQCConfig,
    qc_json_path,
)
from ccnv.qc import resolve_run_metadata, write_qc_json

_CONTIGS = (("chr1", 1000), ("chr2", 1000))
_BIN_SIZE = 100


def _write_bam(path: Path, read_count: int = 12) -> Path:
    header = {
        "HD": {"VN": "1.6", "SO": "coordinate"},
        "SQ": [{"SN": name, "LN": length} for name, length in _CONTIGS],
    }
    with pysam.AlignmentFile(path, "wb", header=header) as handle:
        for ref_id, (_, length) in enumerate(_CONTIGS):
            step = max(1, (length - 60) // max(read_count, 1))
            for i in range(read_count):
                read = pysam.AlignedSegment()
                read.query_name = f"r_{ref_id}_{i}"
                read.query_sequence = "A" * 50
                read.flag = 0
                read.reference_id = ref_id
                read.reference_start = min(i * step, length - 50)
                read.mapping_quality = 60
                read.cigar = ((0, 50),)
                read.query_qualities = pysam.qualitystring_to_array("I" * 50)
                handle.write(read)
    pysam.index(str(path))
    return path


def _expected_fp(path: Path, *, checksum: bool = True) -> dict[str, object]:
    raw = path.read_bytes()
    return {
        "path": str(path),
        "size_bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest() if checksum else None,
    }


def _exposed_param_names(command_name: str) -> set[str]:
    group = typer.main.get_command(app)
    cmd = group.commands[command_name]
    return {
        param.name
        for param in cmd.params
        if param.expose_value and param.name is not None
    }


class TestCliProvenanceContracts(unittest.TestCase):
    """Enforce structured run provenance and dynamic parameter capture across all CLI stages."""

    def test_every_registered_cli_command_wires_run_context_and_qc_suffix(self) -> None:
        cli_path = Path(__file__).resolve().parents[1] / "src" / "ccnv" / "cli.py"
        tree = ast.parse(cli_path.read_text(encoding="utf-8"), filename=str(cli_path))
        funcs = {
            node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)
        }

        group = typer.main.get_command(app)
        self.assertGreaterEqual(len(group.commands), 4)
        self.assertEqual(set(group.commands.keys()), set(get_args(QCStage)))
        for cmd_name, cmd in group.commands.items():
            with self.subTest(command=cmd_name):
                callback = getattr(cmd, "callback", None)
                self.assertIsNotNone(callback)
                fn_node = funcs[callback.__name__]
                arg_names = [arg.arg for arg in fn_node.args.args]
                self.assertIn(
                    "ctx",
                    arg_names,
                    f"CLI command {cmd_name!r} must accept ctx: typer.Context",
                )
                calls = {
                    node.func.id
                    for node in ast.walk(fn_node)
                    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                }
                self.assertIn(
                    "_cli_run_context",
                    calls,
                    f"CLI command {cmd_name!r} must run inside _cli_run_context",
                )

    def test_qc_json_path_mapping_and_invalid_stage(self) -> None:
        self.assertEqual(
            qc_json_path(Path("dir/sample"), "extract"),
            Path("dir/sample.ccnv.extract_qc.json"),
        )
        self.assertEqual(
            qc_json_path(Path("dir/ref"), "reference"),
            Path("dir/ref.ccnv.reference_qc.json"),
        )
        self.assertEqual(
            qc_json_path(Path("dir/ref"), "ref-gc"),
            Path("dir/ref.ccnv.ref_gc_qc.json"),
        )
        self.assertEqual(
            qc_json_path(Path("dir/ref"), "ref-qc"),
            Path("dir/ref.ccnv.ref_qc.json"),
        )
        self.assertEqual(
            qc_json_path(Path("dir/sample"), "predict"),
            Path("dir/sample.ccnv.predict_qc.json"),
        )
        for stage in get_args(QCStage):
            qc_path = qc_json_path(Path("sample"), stage)
            self.assertTrue(qc_path.name.startswith("sample.ccnv."))
            self.assertTrue(qc_path.name.endswith("_qc.json"))
        invalid_stage: object = "unknown"
        with self.assertRaises(ValueError):
            qc_json_path(Path("sample"), invalid_stage)

    def test_every_cli_command_exposes_checksum_option_defaulting_true(self) -> None:
        group = typer.main.get_command(app)
        for cmd_name, cmd in group.commands.items():
            with self.subTest(command=cmd_name):
                checksum_param = next(
                    (param for param in cmd.params if param.name == "checksum"),
                    None,
                )
                self.assertIsNotNone(
                    checksum_param,
                    f"CLI command {cmd_name!r} must expose --checksum/--no-checksum",
                )
                assert checksum_param is not None
                self.assertIs(checksum_param.default, True)
                self.assertEqual(checksum_param.opts, ["--checksum"])
                self.assertEqual(checksum_param.secondary_opts, ["--no-checksum"])

    def test_stage_configs_checksum_default_and_validation(self) -> None:
        bad_checksum: object = "yes"
        factories: list[
            tuple[
                str,
                Callable[
                    ...,
                    ExtractConfig
                    | ReferenceConfig
                    | ReferenceGCConfig
                    | ReferenceQCConfig
                    | PredictConfig,
                ],
                dict[str, object],
            ]
        ] = [
            (
                "ExtractConfig",
                ExtractConfig,
                {"alignment": Path("in.bam"), "prefix": Path("out")},
            ),
            ("ReferenceConfig", ReferenceConfig, {"prefix": Path("ref")}),
            (
                "ReferenceGCConfig",
                ReferenceGCConfig,
                {"fasta": Path("genome.fa")},
            ),
            (
                "ReferenceQCConfig",
                ReferenceQCConfig,
                {"reference": Path("ref.ccnv")},
            ),
            (
                "PredictConfig",
                PredictConfig,
                {
                    "sample": Path("sample.ccnv"),
                    "reference": Path("ref.ccnv"),
                    "prefix": Path("out"),
                },
            ),
        ]
        for name, factory, kwargs in factories:
            with self.subTest(config=name):
                default_cfg = factory(**kwargs)
                self.assertIs(default_cfg.checksum, True)

                disabled_cfg = factory(**kwargs, checksum=False)
                self.assertIs(disabled_cfg.checksum, False)

                with self.assertRaises(TypeError):
                    factory(**kwargs, checksum=bad_checksum)

    def _assert_run_block(
        self,
        payload: dict[str, object],
        *,
        command: str,
        expected_loglevel: str = "WARNING",
    ) -> dict[str, object]:
        self.assertEqual(payload.get("schema_version"), SCHEMA_VERSION)
        run = payload.get("run")
        self.assertIsInstance(run, dict)
        assert isinstance(run, dict)
        self.assertNotIn("logs", run)
        self.assertEqual(run["tool"], "ccnv")
        self.assertEqual(run["version"], ccnv.__version__)
        self.assertEqual(run["core_version"], CORE_VERSION)
        self.assertEqual(run["schema_version"], SCHEMA_VERSION)
        self.assertEqual(run["command"], command)
        self.assertEqual(run["loglevel"], expected_loglevel)
        self.assertIsInstance(run["started_at"], str)
        self.assertTrue(str(run["started_at"]).endswith("Z"))
        self.assertIsInstance(run["duration_s"], (int, float))
        self.assertGreaterEqual(float(run["duration_s"]), 0.0)
        argv = run["argv"]
        self.assertIsInstance(argv, list)
        assert isinstance(argv, list)
        self.assertGreaterEqual(len(argv), 2)
        self.assertEqual(argv[0], "ccnv")
        self.assertEqual(argv[1], command)

        params = run["parameters"]
        self.assertIsInstance(params, dict)
        assert isinstance(params, dict)
        self.assertEqual(set(params.keys()), _exposed_param_names(command))
        return run

    def test_all_stages_capture_full_parameters_and_default_prefixes_do_not_collide(
        self,
    ) -> None:
        runner = CliRunner()
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            sample_paths: list[Path] = []
            for idx in range(4):
                bam = _write_bam(root / f"sample_{idx}.bam", read_count=10 + idx)
                args = ["extract", str(bam), "--bin-size", str(_BIN_SIZE)]
                if idx > 0:
                    args.extend(["--prefix", str(root / f"sample_{idx}")])
                res = runner.invoke(app, args)
                self.assertEqual(res.exit_code, 0, res.output)
                sample_paths.append(root / f"sample_{idx}.ccnv")

            extract_qc_path = root / "sample_0.ccnv.extract_qc.json"
            self.assertTrue(extract_qc_path.is_file())
            extract_qc = json.loads(extract_qc_path.read_text(encoding="utf-8"))
            extract_run = self._assert_run_block(extract_qc, command="extract")
            self.assertEqual(extract_run["parameters"]["bin_size"], _BIN_SIZE)
            self.assertEqual(extract_run["parameters"]["min_mapq"], 1)
            self.assertEqual(
                extract_run["parameters"]["prefix"], str(root / "sample_0")
            )
            self.assertEqual(extract_qc["bin_size"], _BIN_SIZE)
            self.assertIn("read_metrics", extract_qc)
            self.assertIn("fragmentomics", extract_qc)
            bam_0 = root / "sample_0.bam"
            self.assertEqual(extract_run["inputs"], {"alignment": _expected_fp(bam_0)})
            self.assertEqual(
                extract_run["outputs"],
                {"sample_parquet": _expected_fp(sample_paths[0])},
            )

            sheet = root / "samplesheet.yaml"
            sheet.write_text(
                yaml.safe_dump([{"filepath": str(p)} for p in sample_paths]),
                encoding="utf-8",
            )
            ref_prefix = root / "cohort_ref"
            ref_res = runner.invoke(
                app,
                [
                    "reference",
                    "-s",
                    str(sheet),
                    "--prefix",
                    str(ref_prefix),
                    "--bin-size",
                    str(_BIN_SIZE),
                    "--min-cohort-size",
                    "4",
                    "--threads",
                    "1",
                ],
            )
            self.assertEqual(ref_res.exit_code, 0, ref_res.output)
            ref_qc_path = root / "cohort_ref.ccnv.reference_qc.json"
            self.assertTrue(ref_qc_path.is_file())
            ref_qc = json.loads(ref_qc_path.read_text(encoding="utf-8"))
            ref_run = self._assert_run_block(ref_qc, command="reference")
            self.assertEqual(ref_run["parameters"]["min_cohort_size"], 4)
            self.assertEqual(ref_run["parameters"]["qc_report"], True)
            expected_cohort_sha = hashlib.sha256(
                "\n".join(
                    sorted(
                        hashlib.sha256(p.read_bytes()).hexdigest() for p in sample_paths
                    )
                ).encode("ascii")
            ).hexdigest()
            self.assertEqual(
                ref_run["inputs"],
                {
                    "samplesheet": _expected_fp(sheet),
                    "cohort": {
                        "count": 4,
                        "total_size_bytes": sum(p.stat().st_size for p in sample_paths),
                        "sha256": expected_cohort_sha,
                    },
                },
            )
            self.assertEqual(
                ref_run["outputs"],
                {"reference_parquet": _expected_fp(root / "cohort_ref.ccnv")},
            )

            audit_res = runner.invoke(app, ["ref-qc", str(root / "cohort_ref.ccnv")])
            self.assertEqual(audit_res.exit_code, 0, audit_res.output)
            audit_qc_path = root / "cohort_ref.ccnv.ref_qc.json"
            self.assertTrue(audit_qc_path.is_file())
            audit_qc = json.loads(audit_qc_path.read_text(encoding="utf-8"))
            audit_run = self._assert_run_block(audit_qc, command="ref-qc")
            self.assertEqual(
                audit_run["inputs"],
                {"reference": _expected_fp(root / "cohort_ref.ccnv")},
            )
            self.assertEqual(audit_run["outputs"], {})
            # Reference QC and ref-qc outputs coexist cleanly on the same prefix.
            self.assertTrue(ref_qc_path.is_file())

            fa_path = root / "genome.fa"
            fa_path.write_text(
                ">chr1\n" + ("GCAT" * 250) + "\n>chr2\n" + ("CGTA" * 250) + "\n",
                encoding="utf-8",
            )
            ref_gc_res = runner.invoke(
                app, ["ref-gc", str(fa_path), "--bin-size", str(_BIN_SIZE)]
            )
            self.assertEqual(ref_gc_res.exit_code, 0, ref_gc_res.output)
            ref_gc_qc_path = root / "genome.ccnv.ref_gc_qc.json"
            self.assertTrue(ref_gc_qc_path.is_file())
            ref_gc_qc = json.loads(ref_gc_qc_path.read_text(encoding="utf-8"))
            ref_gc_run = self._assert_run_block(ref_gc_qc, command="ref-gc")
            self.assertEqual(ref_gc_run["parameters"]["bin_size"], _BIN_SIZE)
            self.assertEqual(ref_gc_run["parameters"]["prefix"], str(root / "genome"))
            self.assertEqual(ref_gc_run["inputs"], {"fasta": _expected_fp(fa_path)})
            self.assertEqual(
                ref_gc_run["outputs"],
                {"gc_track": _expected_fp(root / "genome.gc.ccnv")},
            )

            # Omit --prefix on predict to verify non-collision with extract QC JSON.
            pred_res = runner.invoke(
                app,
                [
                    "predict",
                    str(sample_paths[0]),
                    str(root / "cohort_ref.ccnv"),
                    "--no-plot",
                    "--no-vcf",
                    "--threads",
                    "1",
                ],
            )
            self.assertEqual(pred_res.exit_code, 0, pred_res.output)
            pred_qc_path = root / "sample_0.ccnv.predict_qc.json"
            self.assertTrue(pred_qc_path.is_file())
            self.assertTrue(extract_qc_path.is_file())
            pred_qc = json.loads(pred_qc_path.read_text(encoding="utf-8"))
            pred_run = self._assert_run_block(pred_qc, command="predict")
            self.assertEqual(pred_run["parameters"]["plot"], False)
            self.assertEqual(pred_run["parameters"]["vcf"], False)
            self.assertEqual(pred_run["parameters"]["penalty"], 1.0)
            self.assertIs(pred_run["parameters"]["mosaic"], True)
            self.assertEqual(pred_run["parameters"]["min_mosaic_fraction"], 0.15)
            self.assertEqual(pred_run["parameters"]["prefix"], str(root / "sample_0"))
            self.assertEqual(
                pred_run["inputs"],
                {
                    "sample": _expected_fp(sample_paths[0]),
                    "reference": _expected_fp(root / "cohort_ref.ccnv"),
                },
            )
            self.assertEqual(
                pred_run["outputs"],
                {
                    "bins_bed": _expected_fp(root / "sample_0_bins.bed.gz"),
                    "segments_bed": _expected_fp(root / "sample_0_segments.bed.gz"),
                    "calls_bed": _expected_fp(root / "sample_0_calls.bed.gz"),
                },
            )

    def test_subprocess_captures_exact_argv_and_debug_startup_log(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            bam = _write_bam(root / "sub.bam", read_count=6)
            cmd = [
                sys.executable,
                "-m",
                "ccnv.cli",
                "extract",
                str(bam),
                "--bin-size",
                str(_BIN_SIZE),
                "--loglevel",
                "DEBUG",
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("tool=ccnv", proc.stderr)
            self.assertIn(f"version={ccnv.__version__}", proc.stderr)
            self.assertIn(f"core_version={CORE_VERSION}", proc.stderr)
            self.assertIn(f"schema_version={SCHEMA_VERSION}", proc.stderr)
            self.assertIn("parameters=", proc.stderr)

            qc_path = root / "sub.ccnv.extract_qc.json"
            payload = json.loads(qc_path.read_text(encoding="utf-8"))
            run = self._assert_run_block(
                payload, command="extract", expected_loglevel="DEBUG"
            )
            self.assertEqual(
                run["argv"],
                [
                    "ccnv",
                    "extract",
                    str(bam),
                    "--bin-size",
                    str(_BIN_SIZE),
                    "--loglevel",
                    "DEBUG",
                ],
            )

            # Default WARNING loglevel keeps stderr quiet on success.
            quiet_prefix = root / "quiet"
            quiet_proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "ccnv.cli",
                    "extract",
                    str(bam),
                    "--prefix",
                    str(quiet_prefix),
                    "--bin-size",
                    str(_BIN_SIZE),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(quiet_proc.returncode, 0, quiet_proc.stderr)
            self.assertEqual(quiet_proc.stderr.strip(), "")

    def test_no_qc_written_on_failure_or_no_qc_report(self) -> None:
        runner = CliRunner()
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            bad_bam = root / "bad.bam"
            bad_bam.write_bytes(b"not a valid bam")
            fail_res = runner.invoke(
                app,
                ["extract", str(bad_bam), "--prefix", str(root / "bad_out")],
            )
            self.assertNotEqual(fail_res.exit_code, 0)
            self.assertFalse((root / "bad_out.ccnv.extract_qc.json").exists())

            fasta = root / "tiny.fa"
            fasta.write_text(">chr1\n" + ("ACGT" * 250) + "\n", encoding="utf-8")
            ref_res = runner.invoke(
                app,
                [
                    "reference",
                    "--fasta",
                    str(fasta),
                    "--prefix",
                    str(root / "flat_ref"),
                    "--bin-size",
                    str(_BIN_SIZE),
                    "--no-qc-report",
                ],
            )
            self.assertEqual(ref_res.exit_code, 0, ref_res.output)
            self.assertTrue((root / "flat_ref.ccnv").is_file())
            self.assertFalse((root / "flat_ref.ccnv.reference_qc.json").exists())

            bad_fa = root / "empty.fa"
            bad_fa.write_text("", encoding="utf-8")
            ref_gc_fail = runner.invoke(
                app,
                ["ref-gc", str(bad_fa), "--prefix", str(root / "bad_gc")],
            )
            self.assertNotEqual(ref_gc_fail.exit_code, 0)
            self.assertFalse((root / "bad_gc.gc.ccnv").exists())
            self.assertFalse((root / "bad_gc.ccnv.ref_gc_qc.json").exists())

    def test_python_api_single_write_and_predict_output_failure_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            bam = _write_bam(root / "api.bam", read_count=6)
            prefix = root / "api_out"
            run_extract(ExtractConfig(alignment=bam, prefix=prefix, bin_size=_BIN_SIZE))
            qc_path = root / "api_out.ccnv.extract_qc.json"
            self.assertTrue(qc_path.is_file())
            payload = json.loads(qc_path.read_text(encoding="utf-8"))
            self.assertEqual(payload["schema_version"], SCHEMA_VERSION)
            self.assertEqual(payload["run"]["tool"], "ccnv")
            self.assertEqual(payload["run"]["core_version"], CORE_VERSION)
            self.assertEqual(payload["run"]["command"], "extract")
            self.assertEqual(payload["run"]["parameters"]["bin_size"], _BIN_SIZE)
            self.assertTrue(str(payload["run"]["started_at"]).endswith("Z"))

            with self.assertRaises(TypeError):
                resolve_run_metadata("extract", {"not": "dataclass"})

            # CLI extract writes QC JSON in a single atomic pass (no read-modify-write).
            cli_prefix = root / "single_pass"
            with patch("ccnv.extract.write_qc_json", wraps=write_qc_json) as spy:
                res = CliRunner().invoke(
                    app,
                    [
                        "extract",
                        str(bam),
                        "--prefix",
                        str(cli_prefix),
                        "--bin-size",
                        str(_BIN_SIZE),
                    ],
                )
                self.assertEqual(res.exit_code, 0, res.output)
                self.assertEqual(spy.call_count, 1)

            # Failure while writing predict deliverables must not leave predict QC JSON behind.
            fasta = root / "tiny.fa"
            fasta.write_text(
                ">chr1\n" + ("ACGT" * 250) + "\n>chr2\n" + ("TGCA" * 250) + "\n",
                encoding="utf-8",
            )
            ref_prefix = root / "flat_ref"
            ref_res = CliRunner().invoke(
                app,
                [
                    "reference",
                    "--fasta",
                    str(fasta),
                    "--prefix",
                    str(ref_prefix),
                    "--bin-size",
                    str(_BIN_SIZE),
                ],
            )
            self.assertEqual(ref_res.exit_code, 0, ref_res.output)

            fail_pred_prefix = root / "pred_fail"
            with patch("ccnv.predict.write_outputs", side_effect=OSError("disk full")):
                pred_res = CliRunner().invoke(
                    app,
                    [
                        "predict",
                        str(root / "api_out.ccnv"),
                        str(root / "flat_ref.ccnv"),
                        "--prefix",
                        str(fail_pred_prefix),
                        "--no-plot",
                        "--no-vcf",
                    ],
                )
            self.assertEqual(pred_res.exit_code, 1)
            self.assertFalse((root / "pred_fail.ccnv.predict_qc.json").exists())

    def test_python_api_captures_entry_start_time_and_cli_preserves_scope_start_time(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            bam = _write_bam(root / "timing.bam", read_count=6)
            api_prefix = root / "api_timing"
            with patch(
                "ccnv.extract.start_run_timer",
                return_value=("2026-01-01T00:00:00Z", 10.0),
            ):
                run_extract(
                    ExtractConfig(alignment=bam, prefix=api_prefix, bin_size=_BIN_SIZE)
                )
            api_qc = json.loads(
                (root / "api_timing.ccnv.extract_qc.json").read_text(encoding="utf-8")
            )
            self.assertEqual(api_qc["run"]["started_at"], "2026-01-01T00:00:00Z")
            self.assertIsInstance(api_qc["run"]["duration_s"], float)
            self.assertGreaterEqual(api_qc["run"]["duration_s"], 0.0)

            # Active CLI scope preserves its own started_at instead of extract's entry timestamp.
            cli_prefix = root / "cli_timing"
            with (
                patch(
                    "ccnv.qc.sample.start_run_timer",
                    return_value=("2026-02-02T00:00:00Z", 20.0),
                ),
                patch(
                    "ccnv.extract.start_run_timer",
                    return_value=("2099-01-01T00:00:00Z", 30.0),
                ),
            ):
                res = CliRunner().invoke(
                    app,
                    [
                        "extract",
                        str(bam),
                        "--prefix",
                        str(cli_prefix),
                        "--bin-size",
                        str(_BIN_SIZE),
                    ],
                )
            self.assertEqual(res.exit_code, 0, res.output)
            cli_qc = json.loads(
                (root / "cli_timing.ccnv.extract_qc.json").read_text(encoding="utf-8")
            )
            self.assertEqual(cli_qc["run"]["started_at"], "2026-02-02T00:00:00Z")

    def test_write_qc_json_preserves_parameter_float_precision_while_rounding_metrics(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            out = root / "precision.json"
            write_qc_json(
                out,
                {
                    "metric": 1.123456789,
                    "run": {
                        "duration_s": 0.123456789,
                        "parameters": {
                            "penalty": 1e-7,
                            "ratio_threshold": 0.00000025,
                            "non_finite": float("nan"),
                        },
                    },
                },
            )
            loaded = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(loaded["metric"], 1.123457)
            self.assertEqual(loaded["run"]["duration_s"], 0.123457)
            self.assertEqual(loaded["run"]["parameters"]["penalty"], 1e-7)
            self.assertEqual(loaded["run"]["parameters"]["ratio_threshold"], 2.5e-7)
            self.assertIsNone(loaded["run"]["parameters"]["non_finite"])


if __name__ == "__main__":
    unittest.main()
