"""Tests for streaming BGZF GC BED tracks and centralized uncompressed file validation."""

from __future__ import annotations

import gzip
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from helpers import make_reference_table, make_sample_buffers, make_sample_table

import ccnv.io.tracks as tracks_mod
from ccnv.features.rebinning import _coarsen_moment_channels, rebin_sample_buffers
from ccnv.io.alignments import scan_alignment_bins, validate_alignment_inputs
from ccnv.io.parquet import (
    read_gc_track_parquet,
    read_pruned_cohort_sample,
    read_reference_parquet,
    read_sample_buffers,
    write_sample_parquet,
)
from ccnv.io.tracks import (
    load_gc_track,
    load_mappability_track,
    read_fasta_contigs,
)
from ccnv.models import (
    COORDINATE_SYSTEM,
    GC_TRACK_SCHEMA,
    NUM_FRAG_BANDS,
    NUM_GC_QUANTILES,
    NUM_MOTIF_GROUPS,
    SAMPLE_SCHEMA,
    AlignmentError,
    CovariateError,
    ReferenceError,
    SchemaError,
    SchemaVersionError,
    encode_metadata,
)


class TestTrackStreamingAndUncompressedValidation(unittest.TestCase):
    def test_bed_bgz_gc_track_streams_without_eager_read_bytes_or_decompress(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            bgz_path = Path(tmpdir) / "gc_track.bed.bgz"
            # Multi-member gzip stream (mimicking multi-block BGZF)
            part1 = gzip.compress(b"# comment\nchr1\t0\t5000\t0.42\n")
            part2 = gzip.compress(b"chr1\t5000\t10000\t0.51\n")
            bgz_path.write_bytes(part1 + part2)

            starts = np.array([0, 5000], dtype=np.int64)
            ends = np.array([5000, 10000], dtype=np.int64)

            with (
                patch.object(
                    Path,
                    "read_bytes",
                    side_effect=AssertionError("must not call Path.read_bytes on .bgz"),
                ),
                patch.object(
                    gzip,
                    "decompress",
                    side_effect=AssertionError("must not call gzip.decompress on .bgz"),
                ),
            ):
                gc, n_mask, gc_q = load_gc_track(
                    bgz_path, ["chr1", "chr1"], starts, ends
                )

            np.testing.assert_allclose(gc, [0.42, 0.51], rtol=1e-6)
            np.testing.assert_array_equal(n_mask, [False, False])
            self.assertIsNone(gc_q)

    def test_centralized_uncompressed_validation_across_tracks_and_alignments(
        self,
    ) -> None:
        self.assertTrue(
            hasattr(tracks_mod, "_ensure_uncompressed_file"),
            "expected centralized _ensure_uncompressed_file helper in ccnv.io.tracks",
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            gz_bytes = gzip.compress(b">chr1\nACGTACGT\n")

            fa_gz = root / "ref.fa.gz"
            fa_gz.write_bytes(gz_bytes)
            fa_disguised = root / "disguised.fa"
            fa_disguised.write_bytes(gz_bytes)
            bw_disguised = root / "disguised.bw"
            bw_disguised.write_bytes(gz_bytes)
            cram_dummy = root / "sample.cram"
            cram_dummy.write_bytes(b"CRAM")

            starts = np.array([0], dtype=np.int64)
            ends = np.array([5000], dtype=np.int64)

            with self.assertRaises(CovariateError):
                load_mappability_track(bw_disguised, ["chr1"], starts, ends)
            with self.assertRaises(CovariateError):
                load_mappability_track(root / "missing.bw", ["chr1"], starts, ends)

            with self.assertRaises(CovariateError):
                load_gc_track(fa_gz, ["chr1"], starts, ends)
            with self.assertRaises(CovariateError):
                load_gc_track(fa_disguised, ["chr1"], starts, ends)
            with self.assertRaises(CovariateError):
                load_gc_track(root / "missing.fa", ["chr1"], starts, ends)

            with self.assertRaises(CovariateError):
                read_fasta_contigs(fa_gz)
            with self.assertRaises(CovariateError):
                read_fasta_contigs(fa_disguised)
            with self.assertRaises(ReferenceError):
                read_fasta_contigs(root / "missing_ref.fa")

            with self.assertRaises(AlignmentError):
                validate_alignment_inputs(cram_dummy, fa_gz)
            with self.assertRaises(AlignmentError):
                validate_alignment_inputs(cram_dummy, fa_disguised)
            with self.assertRaises(AlignmentError):
                validate_alignment_inputs(cram_dummy, root / "missing_cram_ref.fa")


class TestSchemaV3ParquetAndRebinning(unittest.TestCase):
    def test_read_pruned_cohort_sample_9_tuple_and_footer_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            motifs = np.array(
                [[2, 1, 0, 0, 1, 0, 1, 1], [0, 0, 2, 1, 0, 0, 0, 1]], dtype=np.uint32
            )
            full_path = root / "full.ccnv"
            write_sample_parquet(
                make_sample_table(
                    [10, 5],
                    contig_lengths={"chr1": 10_000},
                    bin_size=5_000,
                    fragment_lengths=[[150, 166], [140]],
                    endpoint_counts=[8, 5],
                    mapq_sums=[540, 200],
                    motif_groups=motifs,
                ),
                full_path,
            )
            (
                smeta,
                raw_meta,
                count,
                paired,
                flen_sum,
                ep,
                mapq_sum,
                has_bands,
                has_motifs,
            ) = read_pruned_cohort_sample(full_path)
            self.assertEqual(smeta.bin_size, 5_000)
            self.assertEqual(raw_meta["schema_version"], "3.0.0")
            np.testing.assert_array_equal(count, [10, 5])
            np.testing.assert_array_equal(paired, [2, 1])
            np.testing.assert_array_equal(flen_sum, [316, 140])
            np.testing.assert_array_equal(ep, [8, 5])
            self.assertEqual(mapq_sum.dtype, np.uint32)
            np.testing.assert_array_equal(mapq_sum, [540, 200])
            self.assertTrue(has_bands)
            self.assertTrue(has_motifs)

            bare_path = root / "bare.ccnv"
            write_sample_parquet(
                make_sample_table(
                    [3, 4], contig_lengths={"chr1": 10_000}, bin_size=5_000
                ),
                bare_path,
            )
            _, _, _, _, _, _, bare_mapq, bare_bands, bare_motifs = (
                read_pruned_cohort_sample(bare_path)
            )
            np.testing.assert_array_equal(bare_mapq, [0, 0])
            self.assertFalse(bare_bands)
            self.assertFalse(bare_motifs)

            # Corrupt Parquet with null mapq_sum and inner-null motif_groups rejected.
            base_tbl = make_sample_table(
                [3, 4], contig_lengths={"chr1": 10_000}, bin_size=5_000
            )
            null_mapq_schema = pa.schema(
                [
                    pa.field(
                        f.name, f.type, nullable=(f.name == "mapq_sum" or f.nullable)
                    )
                    for f in SAMPLE_SCHEMA
                ],
                metadata=base_tbl.schema.metadata,
            )
            null_mapq_path = root / "null_mapq.ccnv"
            pq.write_table(
                pa.table(
                    {
                        **{
                            n: base_tbl.column(n)
                            for n in SAMPLE_SCHEMA.names
                            if n != "mapq_sum"
                        },
                        "mapq_sum": pa.array([60, None], type=pa.uint32()),
                    },
                    schema=null_mapq_schema,
                ),
                null_mapq_path,
            )
            with self.assertRaises(SchemaError):
                read_pruned_cohort_sample(null_mapq_path)

            inner_null_motif_path = root / "inner_null_motif.ccnv"
            bad_motifs = pa.array(
                [
                    [1, None, *([0] * (NUM_MOTIF_GROUPS - 2))],
                    [0] * NUM_MOTIF_GROUPS,
                ],
                type=pa.list_(pa.uint32(), NUM_MOTIF_GROUPS),
            )
            pq.write_table(
                base_tbl.set_column(8, "motif_groups", bad_motifs),
                inner_null_motif_path,
            )
            with self.assertRaises(SchemaError):
                read_pruned_cohort_sample(inner_null_motif_path)

    def test_schema_v2_parquet_files_raise_unwrapped_schema_version_error(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            base_v2 = {
                "schema_version": "2.0.0",
                "coordinate_system": COORDINATE_SYSTEM,
            }
            s_path = root / "v2_sample.ccnv"
            pq.write_table(
                pa.table(
                    {"count": pa.array([1], pa.uint32())},
                    metadata=encode_metadata(
                        {
                            "artifact_kind": "sample",
                            **base_v2,
                            "contig_lengths": {"chr1": 5_000},
                            "contig_order": ["chr1"],
                            "bin_size": 5_000,
                            "qc": {},
                            "filters": {},
                        }
                    ),
                ),
                s_path,
            )
            for fn in (read_sample_buffers, read_pruned_cohort_sample):
                with self.assertRaises(SchemaVersionError) as ctx:
                    fn(s_path)
                self.assertNotIsInstance(ctx.exception, SchemaError)

            r_path = root / "v2_ref.ccnv"
            ref_tbl = make_reference_table(
                branches=["autosomal"],
                contigs=["chr1"],
                starts=[0],
                ends=[5_000],
                contig_lengths={"chr1": 5_000},
                pca_loadings=[[0.1]],
                metadata=encode_metadata(
                    {
                        "artifact_kind": "reference",
                        **base_v2,
                        "contig_lengths": {"chr1": 5_000},
                        "model": {"bin_size": 5_000, "branches": ["autosomal"]},
                    }
                ),
            )
            pq.write_table(ref_tbl, r_path)
            with self.assertRaises(SchemaVersionError) as r_ctx:
                read_reference_parquet(r_path)
            self.assertNotIsInstance(r_ctx.exception, SchemaError)

            g_path = root / "v2.gc.ccnv"
            g_meta = encode_metadata(
                {
                    "artifact_kind": "gc_track",
                    **base_v2,
                    "contig_lengths": {"chr1": 5_000},
                    "contig_order": ["chr1"],
                    "bin_size": 5_000,
                }
            )
            pq.write_table(
                pa.table(
                    {
                        "gc_bases": pa.array([2500], pa.uint32()),
                        "valid_bases": pa.array([5000], pa.uint32()),
                        "gc_quantile_counts": pa.FixedSizeListArray.from_arrays(
                            pa.array([0] * NUM_GC_QUANTILES, pa.uint32()),
                            NUM_GC_QUANTILES,
                        ),
                    },
                    schema=GC_TRACK_SCHEMA.with_metadata(g_meta),
                ),
                g_path,
            )
            with self.assertRaises(SchemaVersionError) as g_ctx:
                read_gc_track_parquet(g_path)
            self.assertNotIsInstance(g_ctx.exception, SchemaError)

    def test_rebinning_mapq_and_motif_groups_nested_and_non_nested(self) -> None:
        motifs = np.array(
            [
                [1, 2, 0, 0, 1, 0, 0, 0],
                [0, 1, 3, 0, 0, 1, 0, 0],
                [2, 0, 0, 1, 0, 0, 2, 1],
            ],
            dtype=np.uint32,
        )
        bands = np.ones((3, NUM_FRAG_BANDS), dtype=np.uint32)
        bufs = make_sample_buffers(
            {"chr1": 15_000},
            5_000,
            [10, 10, 10],
            frag_bands=bands,
            endpoint_counts=[4, 5, 6],
            mapq_sums=[600, 200, 400],
            motif_groups=motifs,
        )

        # Nested coarsening (5000 -> 10000): additive sum of mapq_sum and motif_groups.
        nested = rebin_sample_buffers(bufs, 10_000)
        np.testing.assert_array_equal(nested.count, [20, 10])
        np.testing.assert_array_equal(nested.mapq_sum, [800, 400])
        if nested.motif_groups is None:
            self.fail("expected nested motif_groups to be preserved")
        np.testing.assert_array_equal(
            nested.motif_groups,
            np.array(
                [[1, 3, 3, 0, 1, 1, 0, 0], [2, 0, 0, 1, 0, 0, 2, 1]],
                dtype=np.uint32,
            ),
        )

        # Saturating uint32 overflow on nested mapq_sum coarsening.
        sat_bufs = make_sample_buffers(
            {"chr1": 10_000},
            5_000,
            [1, 1],
            mapq_sums=[3_000_000_000, 3_000_000_000],
        )
        sat_rebinned = rebin_sample_buffers(sat_bufs, 10_000)
        np.testing.assert_array_equal(sat_rebinned.mapq_sum, [np.iinfo(np.uint32).max])

        # Non-nested coarsening (5000 -> 7500): proportional mapq_sum, motif_groups=None.
        nn = rebin_sample_buffers(bufs, 7_500)
        np.testing.assert_array_equal(nn.count, [15, 15])
        if nn.mapq_sum is None:
            self.fail("expected non-nested mapq_sum to be interpolated")
        self.assertEqual(nn.mapq_sum.dtype, np.uint32)
        np.testing.assert_array_equal(nn.mapq_sum, [700, 500])
        self.assertIsNone(nn.motif_groups)
        self.assertIsNone(nn.frag_bands)

        # Non-nested mapq_sum clamps to [0, 60 * dst_counts].
        over_bufs = make_sample_buffers(
            {"chr1": 15_000},
            5_000,
            [10, 10, 10],
            mapq_sums=[1_000, 1_000, 1_000],
        )
        clamped = rebin_sample_buffers(over_bufs, 7_500)
        np.testing.assert_array_equal(clamped.mapq_sum, [900, 900])

        # _coarsen_moment_channels preserves mapq_sum & motif_groups nested and clamps non-nested.
        c_n, _, _, _, _, mq_n, mg_n = _coarsen_moment_channels(
            bufs.meta,
            bufs.count,
            bufs.paired_count,
            bufs.frag_len_sum,
            bufs.endpoint_count,
            bufs.frag_bands,
            10_000,
            mapq_sum=bufs.mapq_sum,
            motif_groups=bufs.motif_groups,
        )
        np.testing.assert_array_equal(c_n, [20, 10])
        np.testing.assert_array_equal(mq_n, [800, 400])
        if mg_n is None:
            self.fail(
                "expected non-None nested motif_groups from _coarsen_moment_channels"
            )
        np.testing.assert_array_equal(mg_n.sum(axis=0), motifs.sum(axis=0))

        c_nn, _, _, _, b_nn, mq_nn, mg_nn = _coarsen_moment_channels(
            bufs.meta,
            bufs.count,
            bufs.paired_count,
            bufs.frag_len_sum,
            bufs.endpoint_count,
            bufs.frag_bands,
            7_500,
            mapq_sum=bufs.mapq_sum,
            motif_groups=bufs.motif_groups,
        )
        np.testing.assert_array_equal(c_nn, [15, 15])
        self.assertIsNone(b_nn)
        np.testing.assert_array_equal(mq_nn, [700, 500])
        self.assertIsNone(mg_nn)

    def test_scan_alignment_bins_forwards_collect_motifs_kwarg(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            bam = Path(tmpdir) / "s.bam"
            bam.write_bytes(b"bam")
            with patch("ccnv.io.alignments._scan_alignment_bins_core") as spy:
                scan_alignment_bins(bam, [("chr1", 5_000)], 5_000, collect_motifs=False)
            self.assertFalse(spy.call_args.kwargs["collect_motifs"])

    def test_non_nested_rebinning_uses_squared_overlap_weights_for_kappa(self) -> None:
        from ccnv.features.binning import bin_intervals, rebin_counts_squared_weights
        from ccnv.models import SampleBuffers, SampleMetadata

        length = 21_000
        s_src, e_src = bin_intervals(length, 7_000)
        s_dst, e_dst = bin_intervals(length, 10_000)
        src_counts = np.array([100.0, 200.0, 300.0], dtype=np.float64)
        src_kappa = np.array([2.0, 3.0, 1.5], dtype=np.float64)

        w_sq = rebin_counts_squared_weights(
            s_src, e_src, src_counts * src_kappa, s_dst, e_dst
        )
        # Manual sum_i W_ji^2 * c_i * k_i for 7kb -> 10kb over [0, 21kb].
        expected_w_sq = np.zeros(s_dst.size, dtype=np.float64)
        for j in range(s_dst.size):
            for i in range(s_src.size):
                ov = max(
                    0,
                    min(int(e_dst[j]), int(e_src[i]))
                    - max(int(s_dst[j]), int(s_src[i])),
                )
                w = ov / float(e_src[i] - s_src[i])
                expected_w_sq[j] += w * w * src_counts[i] * src_kappa[i]
        np.testing.assert_allclose(w_sq, expected_w_sq, rtol=1e-12)

        meta = SampleMetadata(
            bin_size=7_000,
            contig_lengths={"chr1": length},
            contig_order=("chr1",),
            qc={},
            filters={},
        )
        bufs = SampleBuffers(
            meta=meta,
            count=src_counts.astype(np.uint32),
            paired_count=np.zeros(3, dtype=np.uint32),
            frag_len_sum=np.zeros(3, dtype=np.uint64),
            short_frag_count=np.zeros(3, dtype=np.uint32),
            endpoint_count=np.zeros(3, dtype=np.uint32),
            frag_gc_sum=np.zeros(3, dtype=np.float32),
            mapq_sum=np.array([500, 12000, 15000], dtype=np.uint32),
            kappa_frag=src_kappa.astype(np.float32),
        )
        rebinned = rebin_sample_buffers(bufs, 10_000)
        assert rebinned.kappa_frag is not None
        assert rebinned.mapq_sum is not None
        # Check mapq_sum stays bounded by 60 * count everywhere.
        self.assertTrue(bool(np.all(rebinned.mapq_sum <= 60 * rebinned.count)))
        # Rebinned kappa must strictly be less than naive linear-weight kappa on split bins.
        from ccnv.features.binning import rebin_counts

        den = rebin_counts(s_src, e_src, src_counts, s_dst, e_dst)
        lin_num = rebin_counts(s_src, e_src, src_counts * src_kappa, s_dst, e_dst)
        np.testing.assert_allclose(rebinned.kappa_frag, w_sq / den, rtol=1e-5)
        self.assertLess(float(rebinned.kappa_frag[0]), float(lin_num[0] / den[0]))


if __name__ == "__main__":
    unittest.main()
