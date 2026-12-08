"""Tests for single-pass unindexed ``ccnv ref-gc`` FASTA streaming and error parity."""

from __future__ import annotations

import gzip
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from helpers import write_tiny_fasta

import ccnv._core as core_mod
import ccnv.ref_gc as ref_gc_mod
from ccnv.io.tracks import load_gc_track
from ccnv.models import (
    CovariateError,
    GcTrackMetadata,
    ReferenceError,
    ReferenceGCConfig,
)
from ccnv.ref_gc import build_gc_track_table, run_reference_gc


def _grid_arrays(
    contigs: dict[str, int], bin_size: int
) -> tuple[list[str], np.ndarray, np.ndarray]:
    names: list[str] = []
    starts: list[int] = []
    ends: list[int] = []
    for cname, clen in contigs.items():
        for s in range(0, clen, bin_size):
            names.append(cname)
            starts.append(s)
            ends.append(min(s + bin_size, clen))
    return names, np.array(starts, dtype=np.int64), np.array(ends, dtype=np.int64)


class TestRefGcSinglePassStreaming(unittest.TestCase):
    """Verify single-pass unindexed ``ref-gc`` matches ``.fai``-indexed FASTAs bit-for-bit."""

    def _streaming_sequences(self) -> dict[str, str]:
        return {
            # 620 bp => 500 bp full bin + 120 bp (<200 bp) partial final bin with >=50% valid bases.
            "chr1": ("GC" * 250) + ("GGCC" * 20) + ("N" * 40),
            # 1000 bp => non-canonical contig placed between canonical chromosomes.
            "chrUn_decoy": ("GCAT" * 200) + ("CCGG" * 50),
            # 580 bp => 500 bp full bin + 80 bp (<200 bp) partial final bin with >50% N bases.
            "chr2": ("ATGC" * 125) + ("N" * 50) + ("GC" * 15),
            # 750 bp => 500 bp full bin + 250 bp (>=200 bp) partial final bin.
            "chr3": ("CCCCGGGG" * 62 + "ATGC") + ("ATATGCGC" * 31 + "GG"),
            # 1000 bp => exact multiple of 500 bp (no partial trailing bin).
            "chrX": ("ACGT" * 125) + ("GGCC" * 125),
            # 90 bp => single-bin contig shorter than 200 bp sliding GC window.
            "chrY": ("GGCC" * 20) + ("AT" * 5),
        }

    def test_unindexed_single_pass_matches_fai_indexed_bit_for_bit(self) -> None:
        self.assertTrue(
            hasattr(core_mod, "scan_fasta_gc_unindexed"),
            "ccnv._core.scan_fasta_gc_unindexed must be exposed",
        )
        scan_unindexed = core_mod.scan_fasta_gc_unindexed
        seqs = self._streaming_sequences()
        canonical_lens = {k: len(v) for k, v in seqs.items() if k != "chrUn_decoy"}

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            fa_idx = write_tiny_fasta(root / "indexed.fa", seqs, index=True)
            fa_unidx = write_tiny_fasta(root / "unindexed.fa", seqs, index=False)
            fa_dotted = write_tiny_fasta(root / "genome.v1.fa", seqs, index=False)
            # Decoy sibling that `.with_suffix(".fai")` would mistakenly match.
            (root / "genome.v1.fai").write_text("bogus\tindex\n", encoding="utf-8")

            for bin_size in (500, 50):
                for all_contigs in (False, True):
                    tbl_idx = build_gc_track_table(
                        fa_idx,
                        bin_size=bin_size,
                        all_contigs=all_contigs,
                        threads=2,
                    )
                    for cand_fa in (fa_unidx, fa_dotted):
                        with (
                            patch(
                                "ccnv.io.tracks.read_fasta_contigs_core",
                                side_effect=AssertionError(
                                    "unindexed ref-gc must not pre-scan FASTA contigs"
                                ),
                            ),
                            patch.object(
                                ref_gc_mod,
                                "scan_fasta_gc_counts",
                                side_effect=AssertionError(
                                    "unindexed ref-gc must not run second-pass scan_fasta_gc_counts"
                                ),
                            ),
                            patch.object(
                                ref_gc_mod,
                                "scan_fasta_gc_unindexed",
                                wraps=scan_unindexed,
                            ) as unidx_spy,
                        ):
                            tbl_unidx = build_gc_track_table(
                                cand_fa,
                                bin_size=bin_size,
                                all_contigs=all_contigs,
                                threads=2,
                            )
                        self.assertEqual(unidx_spy.call_count, 1)
                        self.assertEqual(tbl_unidx, tbl_idx)

            out_dotted = run_reference_gc(
                ReferenceGCConfig(fasta=fa_dotted, bin_size=500, checksum=True)
            )
            self.assertEqual(out_dotted.gc_track, root / "genome.v1.gc.ccnv")
            meta_dotted = GcTrackMetadata.from_table(
                build_gc_track_table(fa_dotted, bin_size=500)
            )
            self.assertEqual(meta_dotted.contig_lengths, canonical_lens)

            c_names, c_starts, c_ends = _grid_arrays(canonical_lens, 500)
            gc_tr, mask_tr, q_tr = load_gc_track(
                out_dotted.gc_track, c_names, c_starts, c_ends
            )
            gc_fa, mask_fa, q_fa = load_gc_track(fa_idx, c_names, c_starts, c_ends)
            np.testing.assert_array_equal(mask_tr, mask_fa)
            np.testing.assert_array_equal(gc_tr, gc_fa)
            self.assertIsNotNone(q_tr)
            self.assertIsNotNone(q_fa)
            if q_tr is not None and q_fa is not None:
                np.testing.assert_array_equal(q_tr, q_fa)

    def test_unindexed_error_parity_with_fai_indexed_fasta(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)

            # 1. Missing FASTA (including dotted filename without .fai).
            for missing in (root / "missing.fa", root / "genome.v1.fa"):
                with self.assertRaisesRegex(ReferenceError, "FASTA not found"):
                    build_gc_track_table(missing, bin_size=500)

            # 2. Compressed FASTA (by .gz suffix and by gzip magic bytes).
            gz_fa = root / "genome.v1.fa.gz"
            gz_payload = gzip.compress(b">chr1\nACGTACGT\n")
            gz_fa.write_bytes(gz_payload)
            with self.assertRaisesRegex(CovariateError, "compressed FASTA"):
                build_gc_track_table(gz_fa, bin_size=500)

            disguised_gz = root / "disguised.v1.fa"
            disguised_gz.write_bytes(gz_payload)
            with self.assertRaisesRegex(CovariateError, "compressed FASTA"):
                build_gc_track_table(disguised_gz, bin_size=500)

            # 3. Empty FASTA -> ReferenceError matching empty .fai.
            empty_unidx = root / "empty.v1.fa"
            empty_unidx.write_text("", encoding="utf-8")
            empty_idx = root / "empty_idx.fa"
            empty_idx.write_text("", encoding="utf-8")
            (root / "empty_idx.fa.fai").write_text("", encoding="utf-8")
            for empty_fa in (empty_unidx, empty_idx):
                with self.assertRaisesRegex(ReferenceError, "declares no contigs"):
                    build_gc_track_table(empty_fa, bin_size=500)

            # 4. Zero-length contig (leading and trailing) -> ReferenceError matching .fai.
            zero_lead = root / "zero_lead.v1.fa"
            zero_lead.write_text(">chr1\n>chr2\nACGTACGT\n", encoding="utf-8")
            zero_tail = root / "zero_tail.v1.fa"
            zero_tail.write_text(">chr1\nACGTACGT\n>chr2\n", encoding="utf-8")
            zero_idx = root / "zero_idx.fa"
            zero_idx.write_text(">chr1\n>chr2\nACGTACGT\n", encoding="utf-8")
            (root / "zero_idx.fa.fai").write_text(
                "chr1\t0\t6\t8\t9\nchr2\t8\t12\t8\t9\n", encoding="utf-8"
            )
            for zero_fa in (zero_lead, zero_tail, zero_idx):
                with self.assertRaisesRegex(
                    ReferenceError, "non-positive contig lengths"
                ):
                    build_gc_track_table(zero_fa, bin_size=500)

            # 5. Duplicate contig names -> ReferenceError matching .fai.
            dup_unidx = root / "dup.v1.fa"
            dup_unidx.write_text(">chr1\nACGTACGT\n>chr1\nGGGGCCCC\n", encoding="utf-8")
            dup_idx = root / "dup_idx.fa"
            dup_idx.write_text(">chr1\nACGTACGT\n>chr1\nGGGGCCCC\n", encoding="utf-8")
            (root / "dup_idx.fa.fai").write_text(
                "chr1\t8\t6\t8\t9\nchr1\t8\t21\t8\t9\n", encoding="utf-8"
            )
            for dup_fa in (dup_unidx, dup_idx):
                with self.assertRaisesRegex(ReferenceError, "duplicate contig names"):
                    build_gc_track_table(dup_fa, bin_size=500)

            # 6. Non-canonical-only FASTA without --all-contigs -> ReferenceError matching .fai.
            decoy_unidx = write_tiny_fasta(
                root / "decoy.v1.fa", {"chrUn_decoy": "ACGT" * 50}, index=False
            )
            decoy_idx = write_tiny_fasta(
                root / "decoy_idx.fa", {"chrUn_decoy": "ACGT" * 50}, index=True
            )
            for decoy_fa in (decoy_unidx, decoy_idx):
                with self.assertRaisesRegex(ReferenceError, "no canonical chromosomes"):
                    build_gc_track_table(decoy_fa, bin_size=500, all_contigs=False)


if __name__ == "__main__":
    unittest.main()
