"""Regression tests for Commit 7 I/O and models audit remediation."""

from __future__ import annotations

import gzip
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from helpers import (
    make_reference_table,
    make_sample_table,
    write_synthetic_reference,
)

from ccnv.io import samplesheet as samplesheet_io
from ccnv.io.genes import load_genes_track
from ccnv.io.parquet import read_pruned_cohort_sample, read_sample_buffers
from ccnv.io.samplesheet import load_samplesheet
from ccnv.io.tracks import load_cytobands_track, load_gc_track
from ccnv.models import (
    BRANCH_AUTOSOMAL,
    BRANCH_FEMALE_SEX,
    NUM_FRAG_BANDS,
    NUM_MOTIF_GROUPS,
    NUM_PROTOTYPES_PER_BIN,
    CovariateError,
    GeneInterval,
    ReferenceError,
    SchemaError,
    decode_metadata,
    validate_reference_table,
    validate_sample_table,
)


def _sample_table_with_overrides(base: pa.Table, **col_overrides: pa.Array) -> pa.Table:
    tbl = base
    for name, arr in col_overrides.items():
        idx = tbl.schema.get_field_index(name)
        field = tbl.schema.field(idx)
        if arr.null_count > 0:
            field = field.with_nullable(True)
        tbl = tbl.set_column(idx, field, arr)
    return tbl


class TestParquetFallbackAndFastFail(unittest.TestCase):
    def test_read_pruned_cohort_sample_no_stats_valid_and_detects_presence(
        self,
    ) -> None:
        base = make_sample_table([10, 20], contig_lengths={"chr1": 200}, bin_size=100)
        bands_arr = pa.FixedSizeListArray.from_arrays(
            pa.array([1] * (2 * NUM_FRAG_BANDS), type=pa.uint32()), NUM_FRAG_BANDS
        )
        motifs_arr = pa.FixedSizeListArray.from_arrays(
            pa.array([2] * (2 * NUM_MOTIF_GROUPS), type=pa.uint32()), NUM_MOTIF_GROUPS
        )
        tbl = _sample_table_with_overrides(
            base, frag_bands=bands_arr, motif_groups=motifs_arr
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir) / "no_stats.ccnv"
            pq.write_table(tbl, p, write_statistics=False)
            (
                _,
                _,
                counts,
                _,
                _,
                _,
                _,
                has_bands,
                has_motifs,
            ) = read_pruned_cohort_sample(p)
        self.assertEqual(counts.tolist(), [10, 20])
        self.assertTrue(has_bands)
        self.assertTrue(has_motifs)

    def test_read_pruned_cohort_sample_no_stats_rejects_scalar_nulls(self) -> None:
        base = make_sample_table([10, 20], contig_lengths={"chr1": 200}, bin_size=100)
        for col_name, bad_arr in (
            ("short_frag_count", pa.array([0, None], type=pa.uint32())),
            ("frag_gc_sum", pa.array([0.5, None], type=pa.float32())),
        ):
            tbl = _sample_table_with_overrides(base, **{col_name: bad_arr})
            with tempfile.TemporaryDirectory() as tmpdir:
                p = Path(tmpdir) / f"null_{col_name}.ccnv"
                pq.write_table(tbl, p, write_statistics=False)
                with (
                    self.subTest(col=col_name),
                    self.assertRaisesRegex(SchemaError, col_name),
                ):
                    read_pruned_cohort_sample(p)

    def test_read_pruned_cohort_sample_no_stats_rejects_inner_list_nulls(self) -> None:
        base = make_sample_table([10, 20], contig_lengths={"chr1": 200}, bin_size=100)
        bad_bands_vals: list[int | None] = [1] * (2 * NUM_FRAG_BANDS)
        bad_bands_vals[0] = None
        bad_motifs_vals: list[int | None] = [1] * (2 * NUM_MOTIF_GROUPS)
        bad_motifs_vals[0] = None
        for col_name, bad_arr in (
            (
                "frag_bands",
                pa.FixedSizeListArray.from_arrays(
                    pa.array(bad_bands_vals, type=pa.uint32()), NUM_FRAG_BANDS
                ),
            ),
            (
                "motif_groups",
                pa.FixedSizeListArray.from_arrays(
                    pa.array(bad_motifs_vals, type=pa.uint32()), NUM_MOTIF_GROUPS
                ),
            ),
        ):
            tbl = _sample_table_with_overrides(base, **{col_name: bad_arr})
            with tempfile.TemporaryDirectory() as tmpdir:
                p = Path(tmpdir) / f"inner_null_{col_name}.ccnv"
                pq.write_table(tbl, p, write_statistics=False)
                with (
                    self.subTest(col=col_name),
                    self.assertRaisesRegex(SchemaError, "null list elements"),
                ):
                    read_pruned_cohort_sample(p)

    def test_read_sample_buffers_fails_fast_before_reading_columns(self) -> None:
        ref_tbl = make_reference_table(
            branches=[BRANCH_AUTOSOMAL],
            contigs=["chr1"],
            starts=[0],
            ends=[100],
            contig_lengths={"chr1": 100},
            pca_loadings=[[0.1]],
            model={
                "bin_size": 100,
                "branches": [BRANCH_AUTOSOMAL],
                "pca_components": 1,
                "nearest_bins": 1,
                "min_cohort_size": 1,
                "min_sex_group_size": 1,
                "mode": "germline",
            },
            sample_count=1,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            ref_path = Path(tmpdir) / "ref.ccnv"
            write_synthetic_reference(ref_path, ref_tbl)
            with (
                patch.object(
                    pq.ParquetFile,
                    "read",
                    side_effect=AssertionError("must not read body"),
                ),
                self.assertRaises(SchemaError),
            ):
                read_sample_buffers(ref_path)


class TestSamplesheetHardening(unittest.TestCase):
    def test_rejects_non_utf8_bytes_as_reference_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir) / "bad.yaml"
            p.write_bytes(b"\xff\xfe\x00\x01")
            with self.assertRaisesRegex(ReferenceError, "cannot read samplesheet"):
                load_samplesheet(p)

    def test_rejects_oversized_samplesheet(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir) / "big.yaml"
            p.write_text("- filepath: a.ccnv\n" * 10, encoding="utf-8")
            with (
                patch.object(samplesheet_io, "_MAX_SAMPLESHEET_BYTES", 32),
                self.assertRaisesRegex(ReferenceError, "maximum size"),
            ):
                load_samplesheet(p)

    def test_rejects_yaml_alias_bomb(self) -> None:
        bomb = "a: &a [x, x]\nb: &b [*a, *a]\nc: &c [*b, *b]\n- filepath: *c\n"
        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir) / "bomb.yaml"
            p.write_text(bomb, encoding="utf-8")
            with self.assertRaisesRegex(ReferenceError, "aliases are not allowed"):
                load_samplesheet(p)


class TestBedGcAndCytobandsAndGenes(unittest.TestCase):
    def test_streaming_bed_gc_handles_spans_partial_sparse_clamping_and_headers(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            bed = Path(tmpdir) / "gc.bed"
            bed.write_text(
                "chrom\tstart\tend\tgc\n"
                "track name=gc description=demo\n"
                "browser position chr1:1-250\n"
                "chr1\t-20\t50\t0.2\n"
                "chr1\t50\t220\t0.6\n"
                "chr1\t220\t300\t0.8\n"
                "chr1\t0\t10\tnan\n"
                "chr1\t10\t10\t0.9\n"
                "track1\t0\t100\t0.5\n"
                "browser1\t0\t100\t0.7\n",
                encoding="utf-8",
            )
            # Sparse caller bins on chr1 (skipping bin [100, 200)) plus contigs named track1/browser1
            contigs = ["chr1", "chr1", "track1", "browser1"]
            starts = np.array([0, 200, 0, 0], dtype=np.int64)
            ends = np.array([100, 250, 100, 100], dtype=np.int64)
            gc, n_mask, gc_q = load_gc_track(bed, contigs, starts, ends)

        self.assertIsNone(gc_q)
        self.assertFalse(bool(np.any(n_mask)))
        # chr1 [0, 100): [0, 50) @ 0.2 + [50, 100) @ 0.6 -> 0.4
        # chr1 [200, 250): [200, 220) @ 0.6 + [220, 250) @ 0.8 -> 0.72
        np.testing.assert_allclose(gc, [0.4, 0.72, 0.5, 0.7], atol=1e-6)

    def test_streaming_bed_gc_rejects_int64_overflow(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            bed = Path(tmpdir) / "overflow.bed"
            bed.write_text(f"chr1\t0\t{1 << 64}\t0.4\n", encoding="utf-8")
            with self.assertRaisesRegex(CovariateError, "invalid numeric"):
                load_gc_track(
                    bed,
                    ["chr1"],
                    np.array([0], dtype=np.int64),
                    np.array([100], dtype=np.int64),
                )

    def test_load_gc_track_percentage_scaling_resists_outlier_and_rejects_bad_range(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            pct_bed = Path(tmpdir) / "pct_outlier.bed"
            lines = [f"chr1\t{i * 100}\t{(i + 1) * 100}\t42.0\n" for i in range(100)]
            lines.append("chr1\t10000\t10100\t150.0\n")
            pct_bed.write_text("".join(lines), encoding="utf-8")
            n_bins = 101
            starts = np.arange(n_bins, dtype=np.int64) * 100
            ends = starts + 100
            gc, n_mask, _ = load_gc_track(pct_bed, ["chr1"] * n_bins, starts, ends)
            np.testing.assert_allclose(gc[:100], 0.42, atol=1e-6)
            self.assertFalse(bool(np.any(n_mask[:100])))
            self.assertTrue(bool(np.isnan(gc[100])))
            self.assertTrue(bool(n_mask[100]))

            bad_bed = Path(tmpdir) / "bad_range.bed"
            bad_bed.write_text(
                "chr1\t0\t100\t200.0\nchr1\t100\t200\t300.0\n", encoding="utf-8"
            )
            gc_bad, mask_bad, _ = load_gc_track(
                bad_bed,
                ["chr1", "chr1"],
                np.array([0, 100], dtype=np.int64),
                np.array([100, 200], dtype=np.int64),
            )
            self.assertTrue(bool(np.all(np.isnan(gc_bad))))
            self.assertTrue(bool(np.all(mask_bad)))

    def test_load_cytobands_bgz_bgzf_magic_and_track_contigs(self) -> None:
        payload = (
            b"track name=cyto\n"
            b"browser position chr1:1-1000\n"
            b"track1\t0\t500\tp11\tgneg\n"
            b"browser1\t0\t500\tq11\tgpos50\n"
        )
        gz_bytes = gzip.compress(payload)
        lengths = {"track1": 500, "browser1": 500}
        with tempfile.TemporaryDirectory() as tmpdir:
            for fname in ("bands.bgz", "bands.bgzf", "bands.txt"):
                p = Path(tmpdir) / fname
                p.write_bytes(gz_bytes)
                bands = load_cytobands_track(p, lengths)
                with self.subTest(fname=fname):
                    self.assertEqual([b.contig for b in bands], ["browser1", "track1"])

    def test_load_genes_track_gtf_gff_attribute_isolation_and_ucsc_contigs(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            gtf = Path(tmpdir) / "eq_in_val.gtf"
            gtf.write_text(
                'chr17\tHAVANA\tgene\t101\t200\t.\t-\t.\tgene_id "G1"; gene_name "BRCA1"; note "Name=BOGUS";\n',
                encoding="utf-8",
            )
            gff = Path(tmpdir) / "quote_in_val.gff3"
            gff.write_text(
                '##gff-version 3\nchr17\tRefSeq\tgene\t101\t200\t.\t+\t.\tID=gene-1;Name=TP53;description=protein "alpha"\n',
                encoding="utf-8",
            )
            bed = Path(tmpdir) / "ucsc_contigs.bed"
            bed.write_text(
                "track name=genes\n"
                "browser position track1:1-500\n"
                "track1\t10\t50\tGENE_T\n"
                "browser_chr\t20\t60\tGENE_B\n",
                encoding="utf-8",
            )
            self.assertEqual(
                load_genes_track(gtf, {"chr17": 500}),
                (GeneInterval("chr17", 100, 200, "BRCA1", "-"),),
            )
            self.assertEqual(
                load_genes_track(gff, {"chr17": 500}),
                (GeneInterval("chr17", 100, 200, "TP53", "+"),),
            )
            self.assertEqual(
                load_genes_track(bed, {"track1": 500, "browser_chr": 500}),
                (
                    GeneInterval("browser_chr", 20, 60, "GENE_B", "."),
                    GeneInterval("track1", 10, 50, "GENE_T", "."),
                ),
            )


class TestModelsValidationAndMetadata(unittest.TestCase):
    def test_validate_sample_table_rejects_nonfinite_frag_gc_sum(self) -> None:
        base = make_sample_table([10, 20], contig_lengths={"chr1": 200}, bin_size=100)
        for bad_val in (float("nan"), float("inf")):
            tbl = _sample_table_with_overrides(
                base, frag_gc_sum=pa.array([0.5, bad_val], type=pa.float32())
            )
            with (
                self.subTest(bad_val=bad_val),
                self.assertRaisesRegex(SchemaError, "frag_gc_sum"),
            ):
                validate_sample_table(tbl)

    def test_validate_reference_table_ignores_zero_weight_sex_proto_ids(self) -> None:
        def _make_ref(sex_pw: list[float], sex_pid: list[int]) -> pa.Table:
            base = make_reference_table(
                branches=[BRANCH_AUTOSOMAL, BRANCH_FEMALE_SEX],
                contigs=["chr1", "chrX"],
                starts=[0, 0],
                ends=[100, 100],
                contig_lengths={"chr1": 100, "chrX": 100},
                pca_loadings=[[0.1], [0.2]],
                model={
                    "bin_size": 100,
                    "branches": [BRANCH_AUTOSOMAL, BRANCH_FEMALE_SEX],
                    "pca_components": 1,
                    "nearest_bins": 1,
                    "min_cohort_size": 1,
                    "min_sex_group_size": 1,
                    "mode": "germline",
                },
                sample_count=1,
            )
            auto_pids = [0] * NUM_PROTOTYPES_PER_BIN
            auto_pw = [1.0, *([0.0] * (NUM_PROTOTYPES_PER_BIN - 1))]
            pids_col = pa.FixedSizeListArray.from_arrays(
                pa.array([*auto_pids, *sex_pid], type=pa.uint16()),
                NUM_PROTOTYPES_PER_BIN,
            )
            pw_col = pa.FixedSizeListArray.from_arrays(
                pa.array([*auto_pw, *sex_pw], type=pa.float16()),
                NUM_PROTOTYPES_PER_BIN,
            )
            return base.set_column(
                base.schema.get_field_index("proto_ids"),
                base.schema.field("proto_ids"),
                pids_col,
            ).set_column(
                base.schema.get_field_index("proto_weights"),
                base.schema.field("proto_weights"),
                pw_col,
            )

        pad_pids = [0, 99, 0, 0]
        # Zero-weight padding slot with proto_id=99 is allowed.
        validate_reference_table(_make_ref([1.0, 0.0, 0.0, 0.0], pad_pids))
        # Active slot with proto_id=99 is rejected with the active bad_pid.
        with self.assertRaisesRegex(SchemaError, r"proto_id 99 exceeds"):
            validate_reference_table(_make_ref([0.5, 0.5, 0.0, 0.0], pad_pids))

    def test_decode_metadata_rejects_malformed_utf8_key_with_schema_error(self) -> None:
        with self.assertRaisesRegex(SchemaError, "invalid metadata key"):
            decode_metadata({b"ccnv.\xff": b"1"})
