"""Tests for streaming BGZF GC BED tracks and centralized uncompressed file validation."""

from __future__ import annotations

import gzip
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import ccnv.io.tracks as tracks_mod
from ccnv.io.alignments import validate_alignment_inputs
from ccnv.io.tracks import (
    load_gc_track,
    load_mappability_track,
    read_fasta_contigs,
)
from ccnv.models import AlignmentError, CovariateError, ReferenceError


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


if __name__ == "__main__":
    unittest.main()
