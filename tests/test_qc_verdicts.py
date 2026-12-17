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

    def test_anchored_sex_branch_support_sys_var_thresholds_and_repeat_summary(
        self,
    ) -> None:
        from ccnv.qc.reference import compute_branch_qc

        n_auto = 20
        branches = (
            [M.BRANCH_AUTOSOMAL] * n_auto
            + [M.BRANCH_FEMALE_SEX] * 2
            + [M.BRANCH_MALE_SEX] * 4
        )
        contigs = (
            ["chr1"] * 10 + ["chr2"] * 10 + ["chrX"] * 2 + ["chrX"] * 2 + ["chrY"] * 2
        )
        starts = (
            [i * 5_000 for i in range(10)] * 2 + [0, 5_000] + [0, 5_000] + [0, 5_000]
        )
        ends = [s + 5_000 for s in starts]
        pids = (
            [[0, 0, 0, 0]] * 10 + [[1, 1, 1, 1]] * 10 + [[0, 1, 0, 0], [1, 0, 0, 0]] * 3
        )
        pweights = [[1.0, 0.0, 0.0, 0.0]] * 20 + [[0.6, 0.4, 0.0, 0.0]] * 6
        n = len(branches)

        def _build_germline(
            sys_var: float, repeat_summary: dict[str, int] | None = None
        ) -> M.ReferenceQCOutputs:
            model: dict[str, object] = {
                "bin_size": 5_000,
                "mode": "germline",
                "branches": [
                    M.BRANCH_AUTOSOMAL,
                    M.BRANCH_FEMALE_SEX,
                    M.BRANCH_MALE_SEX,
                ],
                "autosomal_contigs": ["chr1", "chr2"],
                "sex_contigs": ["chrX", "chrY"],
                "sex_signal_contig": "chrY",
                "pca_components": 1,
                "sample_count": 6,
                "branch_sys_var_log2": {M.BRANCH_AUTOSOMAL: sys_var},
            }
            if repeat_summary is not None:
                model["repeat_mask_summary"] = repeat_summary
            tbl = make_reference_table(
                branches=branches,
                contigs=contigs,
                starts=starts,
                ends=ends,
                contig_lengths={
                    "chr1": 50_000,
                    "chr2": 50_000,
                    "chrX": 10_000,
                    "chrY": 10_000,
                },
                pca_loadings=[[0.1]] * n,
                proto_ids=pids,
                proto_weights=pweights,
                mean_distance=[0.5] * n,
                sample_count=6,
                model=model,
            )
            fem_qc = compute_branch_qc(tbl, M.BRANCH_FEMALE_SEX, "chrY", 150)
            male_qc = compute_branch_qc(tbl, M.BRANCH_MALE_SEX, "chrY", 150)
            if fem_qc is None or male_qc is None:
                self.fail("expected non-None sex branch QC dicts")
            self.assertEqual(fem_qc["verdict"], "PASS")
            self.assertEqual(fem_qc["n_low_refs"], 0)
            self.assertEqual(male_qc["verdict"], "PASS")
            self.assertEqual(male_qc["n_low_refs"], 0)
            return run_reference_qc_on_table(tbl, write_json=False, emit_stderr=False)

        ok_out = _build_germline(3e-4, {"autosomal": 7, "total": 7})
        self.assertEqual(ok_out.overall_verdict, "PASS")
        self.assertEqual(ok_out.data["branch_sys_var_log2"], {M.BRANCH_AUTOSOMAL: 3e-4})
        self.assertEqual(
            ok_out.data["repeat_mask_summary"], {"autosomal": 7, "total": 7}
        )

        warn_out = _build_germline(5e-4)
        self.assertEqual(warn_out.overall_verdict, "WARN")
        self.assertIn(
            "branch_sys_var_log2",
            " ".join(str(m) for m in warn_out.data.get("messages", [])),
        )

        # Prenatal mode escalates at the stricter 4e-5 threshold.
        p_meta = make_prenatal_metadata().to_dict()
        for sys_v, expected_v in ((3e-5, "PASS"), (5e-5, "WARN")):
            p_tbl = make_reference_table(
                branches=[
                    M.BRANCH_AUTOSOMAL,
                    M.BRANCH_AUTOSOMAL,
                    M.BRANCH_PRENATAL_AUTOSOMAL,
                    M.BRANCH_PRENATAL_FFY,
                ],
                contigs=["chr1", "chr1", "chr1", "chrY"],
                starts=[0, 5_000, 0, 0],
                ends=[5_000, 10_000, 100_000, 5_000],
                contig_lengths={"chr1": 100_000, "chrY": 5_000},
                pca_loadings=[[0.1]] * 4,
                mean_distance=[0.5] * 4,
                sample_count=4,
                model={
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
                    "sample_count": 4,
                    "branch_sys_var_log2": {M.BRANCH_AUTOSOMAL: sys_v},
                },
                extra_metadata={"prenatal": p_meta},
            )
            p_out = run_reference_qc_on_table(
                p_tbl, write_json=False, emit_stderr=False
            )
            self.assertEqual(p_out.overall_verdict, expected_v)


if __name__ == "__main__":
    unittest.main()
