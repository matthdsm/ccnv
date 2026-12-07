"""Unit and integration tests for SHA-256 input/output provenance checksums."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pysam
import yaml
from helpers import make_reference_table, write_synthetic_sample
from typer.testing import CliRunner

from ccnv.cli import app
from ccnv.extract import run as run_extract
from ccnv.io.genes import BUNDLED_HG38_GENES_RESOURCE
from ccnv.io.parquet import write_reference_parquet
from ccnv.io.tracks import BUNDLED_HG38_CYTOBANDS_RESOURCE
from ccnv.models import ExtractConfig, ReferenceQCConfig
from ccnv.qc import (
    compute_cohort_fingerprint,
    compute_file_fingerprint,
    compute_file_fingerprints,
    compute_resource_fingerprint,
    compute_stage_fingerprints,
    resolve_run_metadata,
)
from ccnv.ref_qc import run_reference_qc

_CONTIGS = (("chr1", 1000), ("chr2", 1000))
_BIN_SIZE = 100


def _write_bam(path: Path, read_count: int = 8) -> Path:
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


def _read_run(qc_path: Path) -> dict[str, object]:
    return json.loads(qc_path.read_text(encoding="utf-8"))["run"]


class TestProvenanceChecksums(unittest.TestCase):
    """Unit and end-to-end tests for SHA-256 file, resource, and cohort fingerprints."""

    def _invoke_run(
        self, runner: CliRunner, qc_path: Path, args: list[str]
    ) -> dict[str, object]:
        res = runner.invoke(app, args)
        self.assertEqual(res.exit_code, 0, res.output)
        return _read_run(qc_path)

    def test_file_fingerprint_symlink_and_no_checksum(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            first = root / "ref_v1.ccnv"
            second = root / "ref_v2.ccnv"
            data_one = b"alpha-reference-bytes"
            data_two = b"beta-reference-bytes-longer"
            first.write_bytes(data_one)
            second.write_bytes(data_two)

            link = root / "latest_ref.ccnv"
            link.symlink_to(first)

            fp_one = compute_file_fingerprint(link, checksum=True)
            self.assertEqual(
                fp_one,
                {
                    "path": str(link),
                    "size_bytes": len(data_one),
                    "sha256": hashlib.sha256(data_one).hexdigest(),
                },
            )

            link.unlink()
            link.symlink_to(second)
            fp_two = compute_file_fingerprint(link, checksum=True)
            self.assertNotEqual(fp_two["sha256"], fp_one["sha256"])
            self.assertEqual(fp_two["size_bytes"], len(data_two))

            with patch("hashlib.file_digest") as digest_spy:
                fp_no_sum = compute_file_fingerprint(link, checksum=False)
            self.assertEqual(digest_spy.call_count, 0)
            self.assertEqual(
                fp_no_sum,
                {
                    "path": str(link),
                    "size_bytes": len(data_two),
                    "sha256": None,
                },
            )

            with self.assertRaises(FileNotFoundError):
                compute_file_fingerprint(root / "missing.ccnv", checksum=True)
            for chk in (True, False):
                with self.assertRaises(IsADirectoryError):
                    compute_file_fingerprint(root, checksum=chk)

            with patch.dict(os.environ, {"HOME": str(root)}):
                tilde_fp = compute_file_fingerprint(Path("~/latest_ref.ccnv"))
            self.assertEqual(
                tilde_fp,
                {
                    "path": "~/latest_ref.ccnv",
                    "size_bytes": len(data_two),
                    "sha256": hashlib.sha256(data_two).hexdigest(),
                },
            )

    def test_deduplication_and_stage_fingerprints_tilde_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            fasta = root / "ref.fa"
            fasta.write_text(
                ">chr1\n" + ("ACGT" * 250) + "\n>chr2\n" + ("TGCA" * 250) + "\n",
                encoding="utf-8",
            )
            link_fasta = root / "gc_alias.fa"
            link_fasta.symlink_to(fasta)
            out_file = root / "out.bin"
            out_file.write_bytes(b"output-bytes")

            with patch("hashlib.file_digest", wraps=hashlib.file_digest) as digest_spy:
                dup_fps = compute_file_fingerprints(
                    {"fasta": fasta, "gc": fasta}, checksum=True, threads=2
                )
            self.assertEqual(digest_spy.call_count, 1)
            self.assertEqual(dup_fps["fasta"]["sha256"], dup_fps["gc"]["sha256"])

            with patch("hashlib.file_digest", wraps=hashlib.file_digest) as digest_spy:
                stage_in, stage_out = compute_stage_fingerprints(
                    {"fasta": fasta, "gc": link_fasta, "skipped": None},
                    {"out": out_file, "missing_opt": None},
                    cohort_paths=[fasta, link_fasta],
                    checksum=True,
                    threads=2,
                )
            self.assertEqual(digest_spy.call_count, 2)
            self.assertEqual(set(stage_in.keys()), {"fasta", "gc", "cohort"})
            self.assertEqual(stage_in["gc"], _expected_fp(link_fasta))
            self.assertEqual(stage_out, {"out": _expected_fp(out_file)})

            _write_bam(root / "api.bam", read_count=6)
            with patch.dict(os.environ, {"HOME": str(root)}):
                run_extract(
                    ExtractConfig(
                        alignment=Path("~/api.bam"),
                        fasta=Path("~/ref.fa"),
                        prefix=Path("~/api_tilde"),
                        bin_size=_BIN_SIZE,
                    )
                )
            api_run = _read_run(root / "api_tilde.ccnv.extract_qc.json")
            self.assertEqual(
                api_run["inputs"],
                {
                    "alignment": {
                        **_expected_fp(root / "api.bam"),
                        "path": "~/api.bam",
                    },
                    "fasta": {**_expected_fp(fasta), "path": "~/ref.fa"},
                },
            )
            self.assertEqual(
                api_run["outputs"],
                {
                    "sample_parquet": {
                        **_expected_fp(root / "api_tilde.ccnv"),
                        "path": "~/api_tilde.ccnv",
                    }
                },
            )

    def test_cohort_fingerprint_order_invariance_and_sensitivity(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            file_a = root / "a.ccnv"
            file_b = root / "b.ccnv"
            bytes_a = b"sample-a-payload"
            bytes_b = b"sample-b-payload-extra"
            file_a.write_bytes(bytes_a)
            file_b.write_bytes(bytes_b)

            sha_a = hashlib.sha256(bytes_a).hexdigest()
            sha_b = hashlib.sha256(bytes_b).hexdigest()
            expected_digest = hashlib.sha256(
                "\n".join(sorted([sha_a, sha_b])).encode("ascii")
            ).hexdigest()

            fp_ab = compute_cohort_fingerprint([file_a, file_b], threads=2)
            fp_ba = compute_cohort_fingerprint([file_b, file_a], threads=1)
            self.assertEqual(fp_ab, fp_ba)
            self.assertEqual(
                fp_ab,
                {
                    "count": 2,
                    "total_size_bytes": len(bytes_a) + len(bytes_b),
                    "sha256": expected_digest,
                },
            )

            fp_dup = compute_cohort_fingerprint([file_a, file_a, file_b], threads=1)
            self.assertNotEqual(fp_dup["sha256"], fp_ab["sha256"])
            self.assertEqual(fp_dup["count"], 3)

            file_b.write_bytes(b"sample-b-payload-extrB")
            fp_mut = compute_cohort_fingerprint([file_a, file_b], threads=2)
            self.assertNotEqual(fp_mut["sha256"], fp_ab["sha256"])

            with patch("hashlib.file_digest") as digest_spy:
                fp_no_sum = compute_cohort_fingerprint(
                    [file_a, file_b], checksum=False, threads=2
                )
            self.assertEqual(digest_spy.call_count, 0)
            self.assertEqual(
                fp_no_sum,
                {
                    "count": 2,
                    "total_size_bytes": len(bytes_a) + len(b"sample-b-payload-extrB"),
                    "sha256": None,
                },
            )

    def test_bundled_resource_fingerprint(self) -> None:
        for resource_name in (
            BUNDLED_HG38_CYTOBANDS_RESOURCE,
            BUNDLED_HG38_GENES_RESOURCE,
        ):
            fp = compute_resource_fingerprint("ccnv.io", resource_name)
            self.assertEqual(fp["path"], f"bundled:{resource_name}")
            self.assertIsInstance(fp["size_bytes"], int)
            assert isinstance(fp["size_bytes"], int)
            self.assertGreater(fp["size_bytes"], 0)
            self.assertIsInstance(fp["sha256"], str)
            assert isinstance(fp["sha256"], str)
            self.assertEqual(len(fp["sha256"]), 64)
            int(fp["sha256"], 16)

            fp_no_sum = compute_resource_fingerprint(
                "ccnv.io", resource_name, checksum=False
            )
            self.assertEqual(fp_no_sum["path"], f"bundled:{resource_name}")
            self.assertEqual(fp_no_sum["size_bytes"], fp["size_bytes"])
            self.assertIsNone(fp_no_sum["sha256"])

    def test_file_fingerprints_map_and_resolve_run_metadata_io(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            one = root / "one.bin"
            two = root / "two.bin"
            one.write_bytes(b"111")
            two.write_bytes(b"2222")

            fps = compute_file_fingerprints(
                {"first": one, "second": two}, checksum=True, threads=2
            )
            self.assertEqual(list(fps.keys()), ["first", "second"])
            self.assertEqual(fps["first"]["size_bytes"], 3)
            self.assertEqual(
                fps["second"]["sha256"], hashlib.sha256(b"2222").hexdigest()
            )

            meta = resolve_run_metadata(
                "extract",
                ExtractConfig(alignment=one, prefix=root / "out"),
                inputs={"alignment": fps["first"]},
                outputs={"sample": fps["second"]},
            )
            self.assertEqual(meta["inputs"], {"alignment": fps["first"]})
            self.assertEqual(meta["outputs"], {"sample": fps["second"]})

    def test_flat_fasta_reference_and_optional_artifacts(self) -> None:
        runner = CliRunner()
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            fasta = root / "tiny.fa"
            fasta.write_text(
                ">chr1\n" + ("ACGT" * 250) + "\n>chr2\n" + ("TGCA" * 250) + "\n",
                encoding="utf-8",
            )
            bam = _write_bam(root / "sample.bam", read_count=8)
            ext_run = self._invoke_run(
                runner,
                root / "ext.ccnv.extract_qc.json",
                [
                    "extract",
                    str(bam),
                    "--fasta",
                    str(fasta),
                    "--prefix",
                    str(root / "ext"),
                    "--bin-size",
                    str(_BIN_SIZE),
                ],
            )
            self.assertEqual(
                ext_run["inputs"],
                {"alignment": _expected_fp(bam), "fasta": _expected_fp(fasta)},
            )

            ref_run = self._invoke_run(
                runner,
                root / "flat_ref.ccnv.reference_qc.json",
                [
                    "reference",
                    "--fasta",
                    str(fasta),
                    "--gc",
                    str(fasta),
                    "--prefix",
                    str(root / "flat_ref"),
                    "--bin-size",
                    str(_BIN_SIZE),
                ],
            )
            self.assertEqual(
                ref_run["inputs"],
                {"fasta": _expected_fp(fasta), "gc": _expected_fp(fasta)},
            )
            self.assertNotIn("cohort", ref_run["inputs"])
            self.assertEqual(
                ref_run["outputs"],
                {"reference_parquet": _expected_fp(root / "flat_ref.ccnv")},
            )

            cyto_bed = root / "cyto.bed"
            cyto_bed.write_text(
                "chr1\t0\t500\tp1\tgneg\nchr1\t500\t1000\tq1\tgpos50\n",
                encoding="utf-8",
            )
            genes_bed = root / "genes.bed"
            genes_bed.write_text("chr1\t100\t400\tGENE1\t+\n", encoding="utf-8")

            pred_run = self._invoke_run(
                runner,
                root / "pred_vcf.ccnv.predict_qc.json",
                [
                    "predict",
                    str(root / "ext.ccnv"),
                    str(root / "flat_ref.ccnv"),
                    "--prefix",
                    str(root / "pred_vcf"),
                    "--fasta",
                    str(fasta),
                    "--gc",
                    str(fasta),
                    "--cytobands",
                    str(cyto_bed),
                    "--genes",
                    str(genes_bed),
                    "--vcf",
                    "--bins-vcf",
                    "--plot",
                    "--threads",
                    "1",
                ],
            )
            self.assertEqual(
                pred_run["inputs"],
                {
                    "sample": _expected_fp(root / "ext.ccnv"),
                    "reference": _expected_fp(root / "flat_ref.ccnv"),
                    "gc": _expected_fp(fasta),
                    "cytobands": _expected_fp(cyto_bed),
                    "genes": _expected_fp(genes_bed),
                },
            )
            self.assertNotIn("fasta", pred_run["inputs"])

            bam_pred_run = self._invoke_run(
                runner,
                root / "pred_bam.ccnv.predict_qc.json",
                [
                    "predict",
                    str(bam),
                    str(root / "flat_ref.ccnv"),
                    "--prefix",
                    str(root / "pred_bam"),
                    "--fasta",
                    str(fasta),
                    "--no-plot",
                    "--no-vcf",
                    "--threads",
                    "1",
                ],
            )
            self.assertEqual(
                bam_pred_run["inputs"],
                {
                    "sample": _expected_fp(bam),
                    "reference": _expected_fp(root / "flat_ref.ccnv"),
                    "fasta": _expected_fp(fasta),
                },
            )
            self.assertEqual(
                pred_run["outputs"],
                {
                    role: _expected_fp(root / f"pred_vcf_{suffix}")
                    for role, suffix in (
                        ("bins_bed", "bins.bed.gz"),
                        ("segments_bed", "segments.bed.gz"),
                        ("calls_bed", "calls.bed.gz"),
                        ("bins_vcf", "bins.vcf.gz"),
                        ("segments_vcf", "segments.vcf.gz"),
                        ("calls_vcf", "calls.vcf.gz"),
                        ("plot_html", "plot.html"),
                    )
                },
            )

    def test_predict_hg38_bundled_tracks_included_only_under_plot(self) -> None:
        runner = CliRunner()
        chr21_len, bin_size = 46_709_983, 1_000_000
        starts = np.arange(47, dtype=np.int64) * bin_size
        ends = np.minimum(starts + bin_size, chr21_len)
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            sample_path = write_synthetic_sample(
                root / "hg38_chr21.ccnv",
                np.full(47, 100, dtype=np.uint32),
                contigs=["chr21"] * 47,
                starts=starts,
                ends=ends,
                contig_lengths={"chr21": chr21_len},
                bin_size=bin_size,
            )
            ref_path = root / "hg38_ref.ccnv"
            write_reference_parquet(
                make_reference_table(
                    branches=["autosomal"] * 47,
                    contigs=["chr21"] * 47,
                    starts=starts,
                    ends=ends,
                    contig_lengths={"chr21": chr21_len},
                    pca_mean=np.ones(47),
                    bio_dispersion=np.full(47, 0.01),
                    model={
                        "branches": ["autosomal"],
                        "bin_size": bin_size,
                        "flat": True,
                        "autosomal_contigs": ["chr21"],
                        "sex_contigs": [],
                    },
                ),
                ref_path,
            )

            plot_run = self._invoke_run(
                runner,
                root / "with_plot.ccnv.predict_qc.json",
                [
                    "predict",
                    str(sample_path),
                    str(ref_path),
                    "--prefix",
                    str(root / "with_plot"),
                    "--plot",
                    "--no-vcf",
                    "--threads",
                    "1",
                ],
            )
            self.assertEqual(
                plot_run["inputs"]["cytobands"],
                compute_resource_fingerprint(
                    "ccnv.io", BUNDLED_HG38_CYTOBANDS_RESOURCE
                ),
            )
            self.assertEqual(
                plot_run["inputs"]["genes"],
                compute_resource_fingerprint("ccnv.io", BUNDLED_HG38_GENES_RESOURCE),
            )
            self.assertEqual(
                plot_run["outputs"]["plot_html"],
                _expected_fp(root / "with_plot_plot.html"),
            )

            dummy_track = root / "ignored.bed"
            dummy_track.write_text("chr21\t0\t1000\tband\n", encoding="utf-8")
            no_plot_run = self._invoke_run(
                runner,
                root / "no_plot.ccnv.predict_qc.json",
                [
                    "predict",
                    str(sample_path),
                    str(ref_path),
                    "--prefix",
                    str(root / "no_plot"),
                    "--no-plot",
                    "--no-vcf",
                    "--cytobands",
                    str(dummy_track),
                    "--genes",
                    str(dummy_track),
                    "--threads",
                    "1",
                ],
            )
            self.assertEqual(
                set(no_plot_run["inputs"].keys()), {"sample", "reference", "cytobands"}
            )
            self.assertEqual(
                no_plot_run["inputs"]["cytobands"], _expected_fp(dummy_track)
            )
            self.assertEqual(
                set(no_plot_run["outputs"].keys()),
                {"bins_bed", "segments_bed", "calls_bed"},
            )

    def test_no_checksum_flag_and_ref_qc_tilde_display_path(self) -> None:
        runner = CliRunner()
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            sample_paths: list[Path] = []
            with patch("hashlib.file_digest") as digest_spy:
                for idx in range(2):
                    bam = _write_bam(root / f"nc_{idx}.bam", read_count=6 + idx)
                    self._invoke_run(
                        runner,
                        root / f"nc_{idx}.ccnv.extract_qc.json",
                        [
                            "extract",
                            str(bam),
                            "--prefix",
                            str(root / f"nc_{idx}"),
                            "--bin-size",
                            str(_BIN_SIZE),
                            "--no-checksum",
                        ],
                    )
                    sample_paths.append(root / f"nc_{idx}.ccnv")

                ext_run = _read_run(root / "nc_0.ccnv.extract_qc.json")
                self.assertIs(ext_run["parameters"]["checksum"], False)
                self.assertEqual(
                    ext_run["inputs"],
                    {"alignment": _expected_fp(root / "nc_0.bam", checksum=False)},
                )
                self.assertEqual(
                    ext_run["outputs"],
                    {"sample_parquet": _expected_fp(sample_paths[0], checksum=False)},
                )

                sheet = root / "nc_sheet.yaml"
                sheet.write_text(
                    yaml.safe_dump([{"filepath": str(p)} for p in sample_paths]),
                    encoding="utf-8",
                )
                ref_run = self._invoke_run(
                    runner,
                    root / "nc_ref.ccnv.reference_qc.json",
                    [
                        "reference",
                        "-s",
                        str(sheet),
                        "--prefix",
                        str(root / "nc_ref"),
                        "--bin-size",
                        str(_BIN_SIZE),
                        "--min-cohort-size",
                        "2",
                        "--threads",
                        "1",
                        "--no-checksum",
                    ],
                )
                self.assertIs(ref_run["parameters"]["checksum"], False)
                self.assertEqual(
                    ref_run["inputs"],
                    {
                        "samplesheet": _expected_fp(sheet, checksum=False),
                        "cohort": {
                            "count": 2,
                            "total_size_bytes": sum(
                                p.stat().st_size for p in sample_paths
                            ),
                            "sha256": None,
                        },
                    },
                )
                self.assertEqual(
                    ref_run["outputs"],
                    {
                        "reference_parquet": _expected_fp(
                            root / "nc_ref.ccnv", checksum=False
                        )
                    },
                )

                audit_run = self._invoke_run(
                    runner,
                    root / "nc_ref.ccnv.ref_qc.json",
                    ["ref-qc", str(root / "nc_ref.ccnv"), "--no-checksum"],
                )
                self.assertIs(audit_run["parameters"]["checksum"], False)
                self.assertEqual(
                    audit_run["inputs"],
                    {"reference": _expected_fp(root / "nc_ref.ccnv", checksum=False)},
                )
                self.assertEqual(audit_run["outputs"], {})

                nc_fa = root / "nc_genome.fa"
                nc_fa.write_text(
                    ">chr1\n" + ("ACGT" * 250) + "\n>chr2\n" + ("GGCC" * 250) + "\n",
                    encoding="utf-8",
                )
                ref_gc_run = self._invoke_run(
                    runner,
                    root / "nc_gc.ccnv.ref_gc_qc.json",
                    [
                        "ref-gc",
                        str(nc_fa),
                        "--prefix",
                        str(root / "nc_gc"),
                        "--bin-size",
                        str(_BIN_SIZE),
                        "--no-checksum",
                    ],
                )
                self.assertIs(ref_gc_run["parameters"]["checksum"], False)
                self.assertEqual(
                    ref_gc_run["inputs"],
                    {"fasta": _expected_fp(nc_fa, checksum=False)},
                )
                self.assertEqual(
                    ref_gc_run["outputs"],
                    {"gc_track": _expected_fp(root / "nc_gc.gc.ccnv", checksum=False)},
                )

                pred_run = self._invoke_run(
                    runner,
                    root / "nc_pred.ccnv.predict_qc.json",
                    [
                        "predict",
                        str(sample_paths[0]),
                        str(root / "nc_ref.ccnv"),
                        "--prefix",
                        str(root / "nc_pred"),
                        "--no-plot",
                        "--no-vcf",
                        "--threads",
                        "1",
                        "--no-checksum",
                    ],
                )
                self.assertIs(pred_run["parameters"]["checksum"], False)
                self.assertEqual(
                    pred_run["inputs"],
                    {
                        "sample": _expected_fp(sample_paths[0], checksum=False),
                        "reference": _expected_fp(root / "nc_ref.ccnv", checksum=False),
                    },
                )
                self.assertEqual(
                    pred_run["outputs"],
                    {
                        role: _expected_fp(root / f"nc_pred_{sfx}", checksum=False)
                        for role, sfx in (
                            ("bins_bed", "bins.bed.gz"),
                            ("segments_bed", "segments.bed.gz"),
                            ("calls_bed", "calls.bed.gz"),
                        )
                    },
                )
            self.assertEqual(digest_spy.call_count, 0)

            with patch.dict(os.environ, {"HOME": str(root)}):
                out = run_reference_qc(
                    ReferenceQCConfig(
                        reference=Path("~/nc_ref.ccnv"),
                        prefix=root / "tilde_audit",
                    )
                )
            assert out.json_path is not None
            tilde_run = _read_run(out.json_path)
            self.assertEqual(
                tilde_run["inputs"]["reference"],
                {**_expected_fp(root / "nc_ref.ccnv"), "path": "~/nc_ref.ccnv"},
            )

            sym_dir = root / "sym_dir"
            sym_dir.mkdir()
            sym_ref = sym_dir / "linked_ref.ccnv"
            sym_ref.symlink_to(root / "nc_ref.ccnv")
            sym_run = self._invoke_run(
                runner,
                sym_dir / "linked_ref.ccnv.ref_qc.json",
                ["ref-qc", str(sym_ref)],
            )
            self.assertEqual(
                sym_run["inputs"],
                {
                    "reference": {
                        **_expected_fp(root / "nc_ref.ccnv"),
                        "path": str(sym_ref),
                    }
                },
            )
            self.assertEqual(sym_run["outputs"], {})


if __name__ == "__main__":
    unittest.main()
