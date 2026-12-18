"""Regression tests for germline prediction sex-branch and prenatal-reference guards."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
from helpers import make_reference_table, make_sample_table, metadata_for

from ccnv.io.parquet import write_reference_parquet, write_sample_parquet
from ccnv.models import (
    BRANCH_AUTOSOMAL,
    BRANCH_FEMALE_SEX,
    BRANCH_MALE_SEX,
    BRANCH_PRENATAL_AUTOSOMAL,
    BRANCH_PRENATAL_FFY,
    NUM_FRAG_BANDS,
    PRENATAL_METADATA_KEY,
    ArtifactKind,
    PredictError,
    PrenatalModelMetadata,
)
from ccnv.predict import load_inputs


def _germline_sex_reference_table() -> pa.Table:
    contig_lengths = {"chr1": 200_000, "chrX": 200_000, "chrY": 200_000}
    rows = [
        (BRANCH_AUTOSOMAL, "chr1", 0, 100_000),
        (BRANCH_AUTOSOMAL, "chr1", 100_000, 200_000),
        (BRANCH_FEMALE_SEX, "chrX", 0, 100_000),
        (BRANCH_FEMALE_SEX, "chrX", 100_000, 200_000),
        (BRANCH_MALE_SEX, "chrX", 0, 100_000),
        (BRANCH_MALE_SEX, "chrX", 100_000, 200_000),
        (BRANCH_MALE_SEX, "chrY", 0, 100_000),
        (BRANCH_MALE_SEX, "chrY", 100_000, 200_000),
    ]
    branches, contigs, starts, ends = (list(col) for col in zip(*rows, strict=True))
    n_rows = len(rows)
    return make_reference_table(
        branches=branches,
        contigs=contigs,
        starts=starts,
        ends=ends,
        contig_lengths=contig_lengths,
        pca_mean=[0.5] * n_rows,
        pca_loadings=[[0.0]] * n_rows,
        mean_distance=[1.0] * n_rows,
        null_mean=[0.0] * n_rows,
        bio_dispersion=[0.01] * n_rows,
        model={
            "branches": [BRANCH_AUTOSOMAL, BRANCH_FEMALE_SEX, BRANCH_MALE_SEX],
            "bin_size": 100_000,
            "mode": "germline",
            "sex_signal_contig": "chrY",
            "sex_cutoff": 0.005,
        },
    )


def _fisher_weighted_prenatal_reference_table() -> pa.Table:
    contig_lengths = {"chr1": 200_000, "chrX": 200_000, "chrY": 200_000}
    prenatal_meta = PrenatalModelMetadata(
        prenatal_bin_size=100_000,
        yfrac_threshold=0.005,
        ffy_slope=1.0,
        olm_weights=[0.1],
        olm_bias=-2.2,
        ffa_logit_mode=True,
        female_chrx_ratio_mean=1.0,
        female_chrx_ratio_std=0.01,
        band_fisher_weights=[1.0] * NUM_FRAG_BANDS,
    )
    branches_list = [
        BRANCH_AUTOSOMAL,
        BRANCH_FEMALE_SEX,
        BRANCH_PRENATAL_AUTOSOMAL,
        BRANCH_PRENATAL_FFY,
    ]
    metadata = metadata_for(
        ArtifactKind.REFERENCE,
        contig_lengths=contig_lengths,
        values={
            "model": {
                "branches": branches_list,
                "bin_size": 100_000,
                "mode": "prenatal",
                "prenatal_bin_size": 100_000,
                "sex_signal_contig": "chrY",
                "sex_cutoff": 0.005,
            },
        },
    )
    metadata[PRENATAL_METADATA_KEY] = prenatal_meta.encode()
    rows = [
        (BRANCH_AUTOSOMAL, "chr1", 0, 100_000),
        (BRANCH_AUTOSOMAL, "chr1", 100_000, 200_000),
        (BRANCH_FEMALE_SEX, "chrX", 0, 100_000),
        (BRANCH_FEMALE_SEX, "chrX", 100_000, 200_000),
        (BRANCH_PRENATAL_AUTOSOMAL, "chr1", 0, 100_000),
        (BRANCH_PRENATAL_AUTOSOMAL, "chr1", 100_000, 200_000),
        (BRANCH_PRENATAL_FFY, "chrY", 0, 100_000),
        (BRANCH_PRENATAL_FFY, "chrY", 100_000, 200_000),
    ]
    branches, contigs, starts, ends = (list(col) for col in zip(*rows, strict=True))
    n_rows = len(rows)
    return make_reference_table(
        branches=branches,
        contigs=contigs,
        starts=starts,
        ends=ends,
        contig_lengths=contig_lengths,
        pca_mean=[0.5] * n_rows,
        pca_loadings=[[0.0]] * n_rows,
        mean_distance=[1.0] * n_rows,
        null_mean=[0.0] * n_rows,
        bio_dispersion=[0.01] * n_rows,
        metadata=metadata,
    )


class TestPredictGuards(unittest.TestCase):
    """Verify missing sex-signal branch skipping and cross-mode reference rejection."""

    def test_germline_predict_missing_chry_skips_sex_branch_instead_of_calling_female(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            sample_path = root / "sample_no_chry.ccnv"
            ref_path = root / "germline_ref.ccnv"
            sample_tbl = make_sample_table(
                [100, 100, 50, 50],
                contigs=["chr1", "chr1", "chrX", "chrX"],
                starts=[0, 100_000, 0, 100_000],
                ends=[100_000, 200_000, 100_000, 200_000],
                contig_lengths={"chr1": 200_000, "chrX": 200_000},
                bin_size=100_000,
            )
            write_sample_parquet(sample_tbl, sample_path)
            write_reference_parquet(_germline_sex_reference_table(), ref_path)

            inputs = load_inputs(
                sample_path, ref_path, mode="germline", sex="autosomal"
            )
            self.assertIsNone(inputs.sex)
            self.assertEqual(inputs.branches, (BRANCH_AUTOSOMAL,))

    def test_germline_predict_rejects_fisher_weighted_prenatal_reference(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            sample_path = root / "sample.ccnv"
            ref_path = root / "prenatal_fisher_ref.ccnv"
            sample_tbl = make_sample_table(
                [100, 100, 100, 100, 5, 5],
                contigs=["chr1", "chr1", "chrX", "chrX", "chrY", "chrY"],
                starts=[0, 100_000, 0, 100_000, 0, 100_000],
                ends=[100_000, 200_000, 100_000, 200_000, 100_000, 200_000],
                contig_lengths={"chr1": 200_000, "chrX": 200_000, "chrY": 200_000},
                bin_size=100_000,
            )
            write_sample_parquet(sample_tbl, sample_path)
            write_reference_parquet(
                _fisher_weighted_prenatal_reference_table(), ref_path
            )

            with self.assertRaisesRegex(
                PredictError,
                "cannot run --mode germline against a 'prenatal' reference",
            ):
                load_inputs(sample_path, ref_path, mode="germline")

    def test_load_inputs_rejects_mode_mismatch_before_bam_extraction(self) -> None:
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            bam_path = root / "sample.bam"
            bam_path.write_bytes(b"")
            ref_path = root / "prenatal_ref.ccnv"
            write_reference_parquet(
                _fisher_weighted_prenatal_reference_table(), ref_path
            )
            with (
                patch(
                    "ccnv.predict.extract_for_predict",
                    side_effect=AssertionError("extract_for_predict must not run"),
                ),
                self.assertRaisesRegex(
                    PredictError,
                    "cannot run --mode germline against a 'prenatal' reference",
                ),
            ):
                load_inputs(bam_path, ref_path, mode="germline")

    def test_preload_sample_track_overrides_loads_chrx_when_prenatal_ref_lacks_female_sex(
        self,
    ) -> None:
        from unittest.mock import patch

        import numpy as np
        from helpers import make_sample_buffers

        from ccnv.predict import _preload_sample_track_overrides

        sample = make_sample_buffers(
            {"chr1": 200_000, "chrX": 200_000, "chrY": 200_000},
            100_000,
            [100, 100, 100, 100, 5, 5],
        )
        ref_tbl = _fisher_weighted_prenatal_reference_table()
        seen_contigs: list[str] = []

        def _fake_map(
            _path: Path, contigs: list[str], _s: object, _e: object
        ) -> np.ndarray:
            seen_contigs.extend(contigs)
            return np.full(len(contigs), 0.95, dtype=np.float64)

        with patch("ccnv.predict.load_mappability_track", side_effect=_fake_map):
            _, _, _, s_map = _preload_sample_track_overrides(
                sample,
                ref_tbl,
                (BRANCH_AUTOSOMAL,),
                gc_path=None,
                mappability_path=Path("dummy.bw"),
                mode="prenatal",
                extra_contigs=("chrX", "chrY"),
            )
        self.assertIn("chrX", seen_contigs)
        if s_map is None:
            self.fail("expected mappability override array")
        self.assertTrue(bool(np.allclose(s_map[2:4], 0.95)))


if __name__ == "__main__":
    unittest.main()
