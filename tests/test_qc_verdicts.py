"""Unit tests for reference QC verdict escalation on empty or zero-usable references."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pyarrow.parquet as pq
from helpers import make_prenatal_metadata, make_reference_table, metadata_for

import ccnv.models as M
from ccnv.qc.reference import ReferenceQCError, run_reference_qc_on_table
from ccnv.ref_qc import run_reference_qc


class TestReferenceQCVerdictEscalation(unittest.TestCase):
    def test_ref_qc_fails_on_empty_or_zero_usable_prenatal_reference(self) -> None:
        meta = metadata_for(
            M.ArtifactKind.REFERENCE,
            contig_lengths={"chr1": 10_000},
            values={
                "model": {
                    "bin_size": 5_000,
                    "branches": [M.BRANCH_AUTOSOMAL],
                    "pca_components": 1,
                    "sample_count": 2,
                },
            },
        )
        empty_tbl = M.build_reference_schema(1).with_metadata(meta).empty_table()
        empty_out = run_reference_qc_on_table(
            empty_tbl, write_json=False, emit_stderr=False
        )
        self.assertEqual(empty_out.overall_verdict, "FAIL")
        self.assertEqual(empty_out.worst_severity, 2)
        self.assertIn(
            "reference is missing required autosomal branch",
            " ".join(str(m) for m in empty_out.data.get("messages", [])),
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            empty_path = Path(tmpdir) / "empty_ref.ccnv"
            pq.write_table(empty_tbl, empty_path)
            with self.assertRaises(ReferenceQCError):
                run_reference_qc(M.ReferenceQCConfig(reference=empty_path))

        prenatal_meta = make_prenatal_metadata().to_dict()
        base_model: dict[str, object] = {
            "bin_size": 5_000,
            "prenatal_bin_size": 100_000,
            "mode": "prenatal",
            "branches": [
                M.BRANCH_AUTOSOMAL,
                M.BRANCH_PRENATAL_AUTOSOMAL,
                M.BRANCH_PRENATAL_FFY,
            ],
            "autosomal_contigs": ["chr1"],
            "sex_contigs": ["chrY"],
            "sex_source": "prenatal_model",
            "pca_components": 1,
            "sample_count": 2,
            "flat": False,
        }

        def _make_prenatal_ref(
            *,
            mask_prenatal_auto: bool = False,
            include_ffy: bool = True,
            mask_ffy: bool = False,
            include_prenatal_meta: bool = True,
        ) -> M.ReferenceQCOutputs:
            branches = [M.BRANCH_AUTOSOMAL] * 4 + [M.BRANCH_PRENATAL_AUTOSOMAL] * 2
            contigs = ["chr1"] * 4 + ["chr1"] * 2
            starts = [0, 5_000, 10_000, 15_000, 0, 100_000]
            ends = [5_000, 10_000, 15_000, 20_000, 100_000, 200_000]
            masked = [False] * 4 + [mask_prenatal_auto] * 2
            if include_ffy:
                branches.extend([M.BRANCH_PRENATAL_FFY] * 2)
                contigs.extend(["chrY"] * 2)
                starts.extend([0, 5_000])
                ends.extend([5_000, 10_000])
                masked.extend([mask_ffy] * 2)
            n = len(branches)
            tbl = make_reference_table(
                branches=branches,
                contigs=contigs,
                starts=starts,
                ends=ends,
                contig_lengths={"chr1": 200_000, "chrY": 100_000},
                masked=masked,
                pca_mean=[1.0] * n,
                pca_loadings=[[0.1]] * n,
                mean_distance=[0.5] * n,
                null_mean=[0.0] * n,
                bio_dispersion=[0.01] * n,
                sample_count=2,
                model=base_model,
                extra_metadata=(
                    {"prenatal": prenatal_meta} if include_prenatal_meta else None
                ),
            )
            return run_reference_qc_on_table(tbl, write_json=False, emit_stderr=False)

        self.assertEqual(_make_prenatal_ref().overall_verdict, "PASS")
        self.assertEqual(
            _make_prenatal_ref(mask_prenatal_auto=True).overall_verdict, "FAIL"
        )
        self.assertEqual(_make_prenatal_ref(include_ffy=False).overall_verdict, "FAIL")
        self.assertEqual(_make_prenatal_ref(mask_ffy=True).overall_verdict, "FAIL")
        self.assertEqual(
            _make_prenatal_ref(include_prenatal_meta=False).overall_verdict, "FAIL"
        )


if __name__ == "__main__":
    unittest.main()
