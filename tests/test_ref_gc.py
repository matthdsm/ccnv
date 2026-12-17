"""Unit, contract, and end-to-end tests for ``ccnv ref-gc`` pre-parsed GC tracks."""

from __future__ import annotations

import gzip
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from helpers import write_synthetic_sample, write_tiny_fasta
from typer.testing import CliRunner

import ccnv
from ccnv._core import read_fasta_contigs_core, scan_fasta_gc_counts
from ccnv.cli import app
from ccnv.io.parquet import (
    read_gc_track_parquet,
    read_reference_parquet,
    write_gc_track_parquet,
)
from ccnv.io.tracks import load_gc_track
from ccnv.models import (
    GC_TRACK_SCHEMA,
    MAX_SCHEMA_COORD,
    NUM_GC_QUANTILES,
    ArtifactKind,
    CovariateError,
    GcTrackMetadata,
    PredictConfig,
    ReferenceConfig,
    ReferenceError,
    ReferenceGCConfig,
    SchemaError,
    SchemaVersionError,
    fixed_size_list_to_numpy,
    validate_gc_track_table,
    validate_metadata,
    validate_schema,
)
from ccnv.predict import run as run_predict
from ccnv.qc.sample import build_ref_gc_qc_payload
from ccnv.ref_gc import build_gc_track_table, run_reference_gc
from ccnv.reference import run as run_reference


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


def _build_synthetic_gc_cohort(
    root: Path,
    *,
    contig_lens: dict[str, int],
    seq_block_size: int,
    sample_bin_size: int,
    fasta_name: str,
    seed: int,
    n_samples: int = 5,
    poisson_lam: float = 120.0,
) -> tuple[Path, Path, list[Path], list[str], np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    alphabet = np.array(list("ACGT"))
    seqs: dict[str, str] = {}
    for cname, clen in contig_lens.items():
        chunks: list[str] = []
        for b in range(clen // seq_block_size):
            p_gc = 0.25 + 0.02 * (b % 18)
            probs = [(1.0 - p_gc) / 2, p_gc / 2, p_gc / 2, (1.0 - p_gc) / 2]
            chunks.append("".join(rng.choice(alphabet, size=seq_block_size, p=probs)))
        seqs[cname] = "".join(chunks)

    fasta = write_tiny_fasta(root / fasta_name, seqs, index=True)
    s_names, s_starts, s_ends = _grid_arrays(contig_lens, sample_bin_size)
    samples: list[Path] = []
    for idx in range(n_samples):
        counts = rng.poisson(lam=poisson_lam, size=s_starts.size).astype(np.uint32)
        samples.append(
            write_synthetic_sample(
                root / f"sample_{seed}_{idx}.ccnv",
                counts,
                contigs=s_names,
                starts=s_starts,
                ends=s_ends,
                contig_lengths=contig_lens,
                bin_size=sample_bin_size,
            )
        )
    sheet = root / f"cohort_{seed}.yaml"
    sheet.write_text(
        yaml.safe_dump([{"filepath": str(p)} for p in samples]),
        encoding="utf-8",
    )
    return fasta, sheet, samples, s_names, s_starts, s_ends


class TestRefGcTrack(unittest.TestCase):
    """Verify ``ccnv ref-gc`` generation, Schema v3.0.0 contract, coarsening, and parity."""

    def _sample_sequences(self) -> dict[str, str]:
        return {
            "chr1": (
                ("GC" * 250)
                + ("AT" * 250)
                + ("G" * 200 + "A" * 300)
                + ("N" * 300 + "G" * 200)
                + ("N" * 250 + "C" * 250)
                + ("acgt" * 60 + "GCGC" * 20 + "T" * 30)
            ),
            "chr2": (
                ("CCCCGGGG" * 62 + "ATGC")
                + ("NNNNNNNN" * 62 + "NNNN")
                + ("ATATATAT" * 62 + "GCGC")
                + ("gcat" * 50)
            ),
            "chrUn_decoy": "GCAT" * 250,
        }

    def test_ref_gc_matches_fasta_bit_for_bit_unindexed_and_indexed(self) -> None:
        seqs = self._sample_sequences()
        canonical_lens = {"chr1": len(seqs["chr1"]), "chr2": len(seqs["chr2"])}
        all_lens = {k: len(v) for k, v in seqs.items()}
        contigs, starts, ends = _grid_arrays(canonical_lens, 500)

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            fa_unidx = write_tiny_fasta(root / "unidx.fa", seqs, index=False)
            fa_idx = write_tiny_fasta(root / "idx.fa", seqs, index=True)

            gc_fa, mask_fa, q_fa = load_gc_track(fa_unidx, contigs, starts, ends)

            out_unidx = run_reference_gc(
                ReferenceGCConfig(
                    fasta=fa_unidx,
                    prefix=root / "unidx_out",
                    bin_size=500,
                    threads=1,
                )
            )
            self.assertEqual(out_unidx.gc_track, root / "unidx_out.gc.ccnv")
            self.assertEqual(out_unidx.qc_json, root / "unidx_out.ccnv.ref_gc_qc.json")
            self.assertTrue(out_unidx.gc_track.is_file())
            self.assertTrue(out_unidx.qc_json.is_file())

            gc_t1, mask_t1, q_t1 = load_gc_track(
                out_unidx.gc_track, contigs, starts, ends
            )
            np.testing.assert_array_equal(mask_t1, mask_fa)
            np.testing.assert_array_equal(gc_t1, gc_fa)
            assert q_t1 is not None and q_fa is not None
            np.testing.assert_array_equal(q_t1, q_fa)

            # Verify finite mean_gc on mixed valid + masked bins in QC JSON.
            qc_mixed = json.loads(out_unidx.qc_json.read_text(encoding="utf-8"))
            self.assertEqual(qc_mixed["valid_bins"], int(np.count_nonzero(~mask_t1)))
            self.assertEqual(qc_mixed["masked_bins"], int(np.count_nonzero(mask_t1)))
            self.assertGreater(qc_mixed["masked_bins"], 0)
            self.assertAlmostEqual(
                float(qc_mixed["mean_gc"]),
                float(np.mean(gc_t1[~mask_t1])),
                places=5,
            )

            # Python API default prefix=None writes sibling <stem>.gc.ccnv + QC JSON.
            out_default = run_reference_gc(
                ReferenceGCConfig(fasta=fa_unidx, bin_size=500, checksum=False)
            )
            self.assertEqual(out_default.gc_track, root / "unidx.gc.ccnv")
            self.assertEqual(out_default.qc_json, root / "unidx.ccnv.ref_gc_qc.json")
            self.assertTrue(out_default.gc_track.is_file())
            self.assertTrue(out_default.qc_json.is_file())

            # Config path coercion and parameter validation.
            coerced = ReferenceGCConfig(
                fasta=str(fa_unidx),
                prefix=str(root / "coerced"),
            )
            self.assertIsInstance(coerced.fasta, Path)
            self.assertIsInstance(coerced.prefix, Path)
            for bad_kwargs in (
                {"bin_size": 0},
                {"bin_size": MAX_SCHEMA_COORD + 1},
                {"threads": 0},
            ):
                with self.assertRaises(ValueError):
                    ReferenceGCConfig(fasta=fa_unidx, **bad_kwargs)
            for bad_bool_kwargs in ({"all_contigs": 1}, {"checksum": "yes"}):
                with self.assertRaises(TypeError):
                    ReferenceGCConfig(fasta=fa_unidx, **bad_bool_kwargs)

            for bad_bs in (0, -10, True, MAX_SCHEMA_COORD + 1):
                with self.assertRaises(CovariateError):
                    build_gc_track_table(fa_unidx, bin_size=bad_bs)
            for bad_t in (0, -1, True):
                with self.assertRaises(CovariateError):
                    build_gc_track_table(fa_unidx, bin_size=500, threads=bad_t)

            # Indexed sequential vs parallel produces bit-identical GC track tables.
            tbl_seq = build_gc_track_table(fa_idx, bin_size=500, threads=1)
            tbl_par = build_gc_track_table(fa_idx, bin_size=500, threads=4)
            self.assertEqual(tbl_seq, tbl_par)
            meta_canon = GcTrackMetadata.from_table(tbl_par)
            self.assertEqual(meta_canon.contig_order, ("chr1", "chr2"))
            self.assertEqual(meta_canon.contig_lengths, canonical_lens)

            # --all-contigs retains non-canonical contigs as well.
            tbl_all = build_gc_track_table(
                fa_idx, bin_size=500, all_contigs=True, threads=4
            )
            meta_all = GcTrackMetadata.from_table(tbl_all)
            self.assertEqual(meta_all.contig_order, ("chr1", "chr2", "chrUn_decoy"))
            self.assertEqual(meta_all.contig_lengths, all_lens)

            # Verify N-fraction boundary: 300/500 N is masked; 250/500 N (exact 0.5) is unmasked.
            self.assertTrue(bool(mask_t1[3]))
            self.assertTrue(np.isnan(gc_t1[3]))
            self.assertFalse(bool(mask_t1[4]))
            self.assertAlmostEqual(float(gc_t1[4]), 1.0, places=6)

    def test_coarsening_aliases_subsets_and_error_handling(self) -> None:
        seqs = self._sample_sequences()
        canonical_lens = {"chr1": len(seqs["chr1"]), "chr2": len(seqs["chr2"])}
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            fasta = write_tiny_fasta(root / "genome.fa", seqs, index=True)
            out = run_reference_gc(
                ReferenceGCConfig(
                    fasta=fasta,
                    prefix=root / "genome",
                    bin_size=500,
                    threads=2,
                )
            )
            track = out.gc_track
            raw_tbl, raw_meta = read_gc_track_parquet(track)
            raw_gqc = fixed_size_list_to_numpy(
                raw_tbl.column("gc_quantile_counts"), NUM_GC_QUANTILES, np.uint32
            )

            # Integer-multiple coarsening (500 -> 1000 and 500 -> 1500) matches FASTA GC/N-mask
            # and manually aggregated 500 bp quantile count proportions.
            for target_bs in (1000, 1500):
                c_names, c_starts, c_ends = _grid_arrays(canonical_lens, target_bs)
                gc_fa, mask_fa, _ = load_gc_track(fasta, c_names, c_starts, c_ends)
                gc_tr, mask_tr, q_tr = load_gc_track(track, c_names, c_starts, c_ends)
                np.testing.assert_array_equal(mask_tr, mask_fa)
                np.testing.assert_allclose(gc_tr, gc_fa, equal_nan=True, atol=1e-12)
                assert q_tr is not None
                self.assertEqual(q_tr.shape, (c_starts.size, NUM_GC_QUANTILES))
                self.assertTrue(bool(np.all(np.isfinite(q_tr))))

                factor = target_bs // raw_meta.bin_size
                expected_q_rows: list[np.ndarray] = []
                offset = 0
                for cname in raw_meta.contig_order:
                    n_src = (
                        raw_meta.contig_lengths[cname] + raw_meta.bin_size - 1
                    ) // raw_meta.bin_size
                    c_q = raw_gqc[offset : offset + n_src].astype(np.float64)
                    offset += n_src
                    for i in range(0, n_src, factor):
                        bucket = c_q[i : i + factor].sum(axis=0)
                        total = float(bucket.sum())
                        expected_q_rows.append(
                            (bucket / total).astype(np.float32)
                            if total > 0.0
                            else np.zeros(NUM_GC_QUANTILES, dtype=np.float32)
                        )
                expected_q = np.vstack(expected_q_rows)
                np.testing.assert_allclose(q_tr, expected_q, atol=1e-6)
                valid_rows = ~mask_tr
                np.testing.assert_allclose(q_tr[valid_rows].sum(axis=1), 1.0, atol=1e-5)

            # Permuted and single-contig queries exercise contig_offsets lookup in _load_ccnv_gc.
            for query_lens in (
                {"chr2": canonical_lens["chr2"], "chr1": canonical_lens["chr1"]},
                {"chr2": canonical_lens["chr2"]},
            ):
                for query_bs in (500, 1000):
                    p_names, p_starts, p_ends = _grid_arrays(query_lens, query_bs)
                    gc_p_tr, mask_p_tr, q_p_tr = load_gc_track(
                        track, p_names, p_starts, p_ends
                    )
                    gc_p_fa, mask_p_fa, q_p_fa = load_gc_track(
                        fasta, p_names, p_starts, p_ends
                    )
                    np.testing.assert_array_equal(mask_p_tr, mask_p_fa)
                    np.testing.assert_allclose(
                        gc_p_tr, gc_p_fa, equal_nan=True, atol=1e-12
                    )
                    if query_bs == 500:
                        assert q_p_tr is not None and q_p_fa is not None
                        np.testing.assert_array_equal(q_p_tr, q_p_fa)

            # Single-bin-per-contig full-contig grids (short contig < bin_size and coarsened).
            short_fa = write_tiny_fasta(
                root / "short.fa", {"chr1": ("GC" * 1000) + ("AT" * 500)}, index=True
            )
            short_gc = run_reference_gc(
                ReferenceGCConfig(
                    fasta=short_fa,
                    prefix=root / "short_5k",
                    bin_size=5000,
                    checksum=False,
                )
            ).gc_track
            gc_s_tr, mask_s_tr, q_s_tr = load_gc_track(
                short_gc,
                ["chr1"],
                np.array([0], dtype=np.int64),
                np.array([3000], dtype=np.int64),
            )
            gc_s_fa, mask_s_fa, q_s_fa = load_gc_track(
                short_fa,
                ["chr1"],
                np.array([0], dtype=np.int64),
                np.array([3000], dtype=np.int64),
            )
            np.testing.assert_array_equal(mask_s_tr, mask_s_fa)
            np.testing.assert_array_equal(gc_s_tr, gc_s_fa)
            assert q_s_tr is not None and q_s_fa is not None
            np.testing.assert_array_equal(q_s_tr, q_s_fa)

            coarse_single_fa = write_tiny_fasta(
                root / "coarse_single.fa",
                {
                    "chr1": ("GCGCAT" * 2000),
                    "chr2": ("ATATGC" * 1000) + ("GC" * 1000),
                },
                index=True,
            )
            coarse_single_gc = run_reference_gc(
                ReferenceGCConfig(
                    fasta=coarse_single_fa,
                    prefix=root / "coarse_single_5k",
                    bin_size=5000,
                    checksum=False,
                )
            ).gc_track
            cs_names = ["chr1", "chr2"]
            cs_starts = np.array([0, 0], dtype=np.int64)
            cs_ends = np.array([12_000, 8_000], dtype=np.int64)
            gc_cs_tr, mask_cs_tr, _ = load_gc_track(
                coarse_single_gc, cs_names, cs_starts, cs_ends
            )
            gc_cs_fa, mask_cs_fa, _ = load_gc_track(
                coarse_single_fa, cs_names, cs_starts, cs_ends
            )
            np.testing.assert_array_equal(mask_cs_tr, mask_cs_fa)
            np.testing.assert_allclose(gc_cs_tr, gc_cs_fa, equal_nan=True, atol=1e-12)

            # Partial-contig single-bin queries violating bin_size alignment are still rejected.
            for bad_end in (3000, 7500):
                with self.assertRaises(CovariateError):
                    load_gc_track(
                        coarse_single_gc,
                        ["chr1"],
                        np.array([0], dtype=np.int64),
                        np.array([bad_end], dtype=np.int64),
                    )

            # Coarsening (factor > 1) combined with a subset query (bin_idx is not None).
            sub_c = ["chr1", "chr1", "chr2"]
            sub_s = np.array([1000, 2000, 1000], dtype=np.int64)
            sub_e = np.array([2000, 2850, 1700], dtype=np.int64)
            gc_sub_tr, mask_sub_tr, _ = load_gc_track(track, sub_c, sub_s, sub_e)
            gc_sub_fa, mask_sub_fa, _ = load_gc_track(fasta, sub_c, sub_s, sub_e)
            np.testing.assert_array_equal(mask_sub_tr, mask_sub_fa)
            np.testing.assert_allclose(gc_sub_tr, gc_sub_fa, equal_nan=True, atol=1e-12)

            # UCSC/plain alias resolution + missing contig masking + subset query.
            alias_contigs = ["1", "1", "chrMissing"]
            alias_starts = np.array([500, 1000, 0], dtype=np.int64)
            alias_ends = np.array([1000, 1500, 500], dtype=np.int64)
            gc_al, mask_al, _ = load_gc_track(
                track, alias_contigs, alias_starts, alias_ends
            )
            gc_fa_al, mask_fa_al, _ = load_gc_track(
                fasta, alias_contigs, alias_starts, alias_ends
            )
            np.testing.assert_array_equal(mask_al, mask_fa_al)
            np.testing.assert_array_equal(gc_al, gc_fa_al)
            self.assertTrue(bool(mask_al[2]))
            self.assertTrue(np.isnan(gc_al[2]))

            # Empty query succeeds cleanly.
            gc_empty, mask_empty, q_empty = load_gc_track(
                track,
                [],
                np.empty(0, dtype=np.int64),
                np.empty(0, dtype=np.int64),
            )
            self.assertEqual(gc_empty.size, 0)
            self.assertEqual(mask_empty.size, 0)
            assert q_empty is not None
            self.assertEqual(q_empty.shape, (0, NUM_GC_QUANTILES))

            # Upsampling (500 -> 250) rejected.
            u_c, u_s, u_e = _grid_arrays(canonical_lens, 250)
            with self.assertRaises(CovariateError):
                load_gc_track(track, u_c, u_s, u_e)

            # Non-nested coarsening (500 -> 750) rejected.
            nn_c, nn_s, nn_e = _grid_arrays(canonical_lens, 750)
            with self.assertRaises(CovariateError):
                load_gc_track(track, nn_c, nn_s, nn_e)

            # Mismatched / overflowing contig length rejected.
            with self.assertRaises(CovariateError):
                load_gc_track(
                    track,
                    ["chr1"] * 7,
                    np.arange(7, dtype=np.int64) * 500,
                    np.arange(1, 8, dtype=np.int64) * 500,
                )

            # Non-aligned trailing partial slice shorter than track contig rejected.
            with self.assertRaises(CovariateError):
                load_gc_track(
                    track,
                    ["chr1", "chr1"],
                    np.array([0, 500], dtype=np.int64),
                    np.array([500, 750], dtype=np.int64),
                )

            # Zero matched contigs rejected.
            with self.assertRaises(CovariateError):
                load_gc_track(
                    track,
                    ["chr99"],
                    np.array([0], dtype=np.int64),
                    np.array([500], dtype=np.int64),
                )

            # Compressed .gc.ccnv.gz rejected.
            gz_track = root / "genome.gc.ccnv.gz"
            gz_track.write_bytes(gzip.compress(track.read_bytes()))
            c_names, c_starts, c_ends = _grid_arrays(canonical_lens, 500)
            with self.assertRaises(CovariateError):
                load_gc_track(gz_track, c_names, c_starts, c_ends)

            # Passing a sample .ccnv Parquet to --gc fails fast at footer schema check.
            sample_ccnv = write_synthetic_sample(
                root / "sample.ccnv",
                np.ones(c_starts.size, dtype=np.uint32),
                contigs=c_names,
                starts=c_starts,
                ends=c_ends,
                contig_lengths=canonical_lens,
                bin_size=500,
            )
            with (
                patch.object(
                    pq.ParquetFile,
                    "read",
                    side_effect=AssertionError(
                        "ParquetFile.read must not run on bad footer"
                    ),
                ),
                self.assertRaises(CovariateError),
            ):
                load_gc_track(sample_ccnv, c_names, c_starts, c_ends)

            # Missing .gc.ccnv file rejected.
            with self.assertRaises(CovariateError):
                load_gc_track(root / "missing.gc.ccnv", c_names, c_starts, c_ends)

    def test_gc_track_schema_and_validation_invariants(self) -> None:
        meta = GcTrackMetadata(
            bin_size=500,
            contig_lengths={"chr1": 750},
            contig_order=("chr1",),
        )
        self.assertEqual(meta.expected_num_bins, 2)
        schema = GC_TRACK_SCHEMA.with_metadata(meta.build_arrow_metadata())
        validate_schema(schema, ArtifactKind.GC_TRACK)
        parsed = validate_metadata(meta.to_metadata(), ArtifactKind.GC_TRACK)
        self.assertEqual(parsed, meta)

        valid_table = pa.table(
            {
                "gc_bases": pa.array([200, 100], type=pa.uint32()),
                "valid_bases": pa.array([500, 250], type=pa.uint32()),
                "gc_quantile_counts": pa.FixedSizeListArray.from_arrays(
                    pa.array([0] * (2 * NUM_GC_QUANTILES), type=pa.uint32()),
                    NUM_GC_QUANTILES,
                ),
            },
            schema=schema,
        )
        self.assertEqual(validate_gc_track_table(valid_table), meta)

        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "valid.gc.ccnv"
            write_gc_track_parquet(valid_table, out_path)
            loaded, loaded_meta = read_gc_track_parquet(out_path)
            self.assertEqual(loaded_meta, meta)
            self.assertEqual(loaded.num_rows, 2)

        # gc_bases > valid_bases rejected.
        bad_gc = pa.table(
            {
                "gc_bases": pa.array([200, 300], type=pa.uint32()),
                "valid_bases": pa.array([500, 250], type=pa.uint32()),
                "gc_quantile_counts": pa.FixedSizeListArray.from_arrays(
                    pa.array([0] * (2 * NUM_GC_QUANTILES), type=pa.uint32()),
                    NUM_GC_QUANTILES,
                ),
            },
            schema=schema,
        )
        with self.assertRaises(SchemaError):
            validate_gc_track_table(bad_gc)

        # valid_bases > partial final bin width (250) rejected.
        bad_width = pa.table(
            {
                "gc_bases": pa.array([200, 100], type=pa.uint32()),
                "valid_bases": pa.array([500, 300], type=pa.uint32()),
                "gc_quantile_counts": pa.FixedSizeListArray.from_arrays(
                    pa.array([0] * (2 * NUM_GC_QUANTILES), type=pa.uint32()),
                    NUM_GC_QUANTILES,
                ),
            },
            schema=schema,
        )
        with self.assertRaises(SchemaError):
            validate_gc_track_table(bad_width)

        # gc_quantile_counts total must not exceed max bin-local 200 bp windows
        # (301 for 500 bp bin, 51 for 250 bp partial bin), summing in uint64.
        def _q_table(
            q_flat: list[int],
            *,
            gb: list[int],
            vb: list[int],
            tbl_schema: pa.Schema,
        ) -> pa.Table:
            return pa.table(
                {
                    "gc_bases": pa.array(gb, type=pa.uint32()),
                    "valid_bases": pa.array(vb, type=pa.uint32()),
                    "gc_quantile_counts": pa.FixedSizeListArray.from_arrays(
                        pa.array(q_flat, type=pa.uint32()), NUM_GC_QUANTILES
                    ),
                },
                schema=tbl_schema,
            )

        zeros = [0] * NUM_GC_QUANTILES
        for bad_q in (
            [302, *zeros[1:], *zeros],
            [*zeros, 52, *zeros[1:]],
            [MAX_SCHEMA_COORD, *zeros[1:], *zeros],
            [2_000_000_000, 2_000_000_000, 2_000_000_000, *zeros[3:], *zeros],
        ):
            with self.assertRaises(SchemaError):
                validate_gc_track_table(
                    _q_table(bad_q, gb=[200, 100], vb=[500, 250], tbl_schema=schema)
                )

        # Exact max bin-local window counts (301, 51) and short (<200 bp) bin max (1) pass.
        validate_gc_track_table(
            _q_table(
                [301, *zeros[1:], 51, *zeros[1:]],
                gb=[200, 100],
                vb=[500, 250],
                tbl_schema=schema,
            )
        )
        short_schema = GC_TRACK_SCHEMA.with_metadata(
            GcTrackMetadata(
                bin_size=500, contig_lengths={"chr1": 100}, contig_order=("chr1",)
            ).build_arrow_metadata()
        )
        validate_gc_track_table(
            _q_table([1, *zeros[1:]], gb=[50], vb=[100], tbl_schema=short_schema)
        )
        with self.assertRaises(SchemaError):
            validate_gc_track_table(
                _q_table([2, *zeros[1:]], gb=[50], vb=[100], tbl_schema=short_schema)
            )

        # Wrong row count rejected by both table validator and standalone QC builder.
        with self.assertRaises(SchemaError):
            validate_gc_track_table(valid_table.slice(0, 1))
        with self.assertRaises(SchemaError):
            build_ref_gc_qc_payload(valid_table.slice(0, 1))

        # Standalone QC payload preserves explicit non-alphabetical contig_order.
        ordered_meta = GcTrackMetadata(
            bin_size=500,
            contig_lengths={"chr2": 500, "chr1": 500},
            contig_order=("chr2", "chr1"),
        )
        ordered_tbl = pa.table(
            {
                "gc_bases": pa.array([250, 200], type=pa.uint32()),
                "valid_bases": pa.array([500, 500], type=pa.uint32()),
                "gc_quantile_counts": pa.FixedSizeListArray.from_arrays(
                    pa.array([0] * (2 * NUM_GC_QUANTILES), type=pa.uint32()),
                    NUM_GC_QUANTILES,
                ),
            },
            schema=GC_TRACK_SCHEMA.with_metadata(ordered_meta.build_arrow_metadata()),
        )
        ordered_qc = build_ref_gc_qc_payload(ordered_tbl)
        ordered_lengths = ordered_qc["contig_lengths"]
        assert isinstance(ordered_lengths, dict)
        self.assertEqual(list(ordered_lengths.keys()), ["chr2", "chr1"])

        # Null column entries and inner nulls in gc_quantile_counts rejected.
        null_col_schema = pa.schema(
            [
                pa.field("gc_bases", pa.uint32(), nullable=True),
                pa.field("valid_bases", pa.uint32(), nullable=False),
                pa.field(
                    "gc_quantile_counts",
                    pa.list_(pa.uint32(), NUM_GC_QUANTILES),
                    nullable=False,
                ),
            ],
            metadata=meta.build_arrow_metadata(),
        )
        null_col_tbl = pa.table(
            {
                "gc_bases": pa.array([200, None], type=pa.uint32()),
                "valid_bases": pa.array([500, 250], type=pa.uint32()),
                "gc_quantile_counts": pa.FixedSizeListArray.from_arrays(
                    pa.array([0] * (2 * NUM_GC_QUANTILES), type=pa.uint32()),
                    NUM_GC_QUANTILES,
                ),
            },
            schema=null_col_schema,
        )
        with self.assertRaises(SchemaError):
            validate_gc_track_table(null_col_tbl)

        inner_null_tbl = pa.table(
            {
                "gc_bases": pa.array([200, 100], type=pa.uint32()),
                "valid_bases": pa.array([500, 250], type=pa.uint32()),
                "gc_quantile_counts": pa.FixedSizeListArray.from_arrays(
                    pa.array(
                        [None] + [0] * (2 * NUM_GC_QUANTILES - 1), type=pa.uint32()
                    ),
                    NUM_GC_QUANTILES,
                ),
            },
            schema=schema,
        )
        with self.assertRaises(SchemaError):
            validate_gc_track_table(inner_null_tbl)

        # Missing contig_order and unsupported schema_version rejected.
        missing_order_meta = dict(meta.to_metadata())
        missing_order_meta.pop("contig_order")
        with self.assertRaises(SchemaError):
            validate_metadata(missing_order_meta, ArtifactKind.GC_TRACK)
        with self.assertRaises(SchemaError):
            GcTrackMetadata.from_dict(missing_order_meta)

        for old_ver in ("1.0.0", "2.0.0"):
            old_ver_meta = dict(meta.to_metadata())
            old_ver_meta["schema_version"] = old_ver
            with self.assertRaises(SchemaVersionError):
                validate_metadata(old_ver_meta, ArtifactKind.GC_TRACK)

        # bin_size exceeding uint32 bounds rejected with SchemaError (not OverflowError).
        with self.assertRaises(SchemaError):
            GcTrackMetadata(
                bin_size=MAX_SCHEMA_COORD + 1,
                contig_lengths={"chr1": 750},
                contig_order=("chr1",),
            )

    def test_compressed_fasta_all_n_qc_and_symlink_staged_fai(self) -> None:
        seqs = self._sample_sequences()
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            # Compressed FASTA rejected by build_gc_track_table / ref-gc.
            fa_gz = root / "genome.fa.gz"
            fa_gz.write_bytes(gzip.compress(b">chr1\nACGT\n"))
            with self.assertRaises(CovariateError):
                build_gc_track_table(fa_gz, bin_size=500)

            # All-N FASTA produces valid_bins == 0 and mean_gc is None in QC JSON.
            all_n_fa = write_tiny_fasta(root / "all_n.fa", {"chr1": "N" * 1000})
            out_n = run_reference_gc(
                ReferenceGCConfig(
                    fasta=all_n_fa,
                    prefix=root / "all_n",
                    bin_size=500,
                    checksum=False,
                )
            )
            qc_n = json.loads(out_n.qc_json.read_text(encoding="utf-8"))
            self.assertEqual(qc_n["num_bins"], 2)
            self.assertEqual(qc_n["valid_bins"], 0)
            self.assertEqual(qc_n["masked_bins"], 2)
            self.assertIsNone(qc_n["mean_gc"])

            # OSError during QC report persistence is wrapped into ReferenceError.
            with (
                patch("ccnv.ref_gc.write_qc_json", side_effect=OSError("disk full")),
                self.assertRaises(ReferenceError),
            ):
                run_reference_gc(
                    ReferenceGCConfig(
                        fasta=all_n_fa,
                        prefix=root / "fail_qc",
                        bin_size=500,
                        checksum=False,
                    )
                )

            # Symlink-staged FASTA + sibling .fai passes unresolved symlink path to Rust core.
            src_dir = root / "src"
            idx_dir = root / "idx"
            work_dir = root / "work"
            src_dir.mkdir()
            idx_dir.mkdir()
            work_dir.mkdir()
            src_fa = write_tiny_fasta(src_dir / "real.fa", seqs, index=True)
            moved_fai = idx_dir / "real.fa.fai"
            Path(f"{src_fa}.fai").rename(moved_fai)
            staged_fa = work_dir / "staged.fa"
            staged_fai = work_dir / "staged.fa.fai"
            staged_fa.symlink_to(src_fa)
            staged_fai.symlink_to(moved_fai)
            with (
                patch(
                    "ccnv.io.tracks.read_fasta_contigs_core",
                    wraps=read_fasta_contigs_core,
                ) as contigs_spy,
                patch(
                    "ccnv.ref_gc.scan_fasta_gc_counts",
                    wraps=scan_fasta_gc_counts,
                ) as scan_spy,
            ):
                tbl_staged = build_gc_track_table(staged_fa, bin_size=500, threads=2)
            contigs_spy.assert_called_once_with(str(staged_fa))
            self.assertEqual(scan_spy.call_args.args[0], str(staged_fa))
            tbl_unidx = build_gc_track_table(src_fa, bin_size=500, threads=1)
            self.assertEqual(tbl_staged, tbl_unidx)

    def test_coarsened_25kb_gc_quantiles_and_reference_ccnv_rejection(self) -> None:
        contig_lens = {"chr1": 150_000, "chr2": 150_000}
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            fasta, sheet, samples, s_names, s_starts, s_ends = (
                _build_synthetic_gc_cohort(
                    root,
                    contig_lens=contig_lens,
                    seq_block_size=5000,
                    sample_bin_size=25_000,
                    fasta_name="coarse.fa",
                    seed=19,
                    poisson_lam=300.0,
                )
            )
            gc_5k = run_reference_gc(
                ReferenceGCConfig(
                    fasta=fasta,
                    prefix=root / "coarse_5k",
                    bin_size=5000,
                    threads=2,
                    checksum=False,
                )
            ).gc_track

            ref_25k = run_reference(
                ReferenceConfig(
                    prefix=root / "ref_25k",
                    samplesheet_path=sheet,
                    bin_size=25_000,
                    min_cohort_size=5,
                    gc=gc_5k,
                    qc_report=False,
                    threads=1,
                )
            )
            ref_tbl, ref_meta = read_reference_parquet(ref_25k)
            self.assertTrue(ref_meta.gc_corrected)
            gc_fa_25k, mask_fa_25k, _ = load_gc_track(fasta, s_names, s_starts, s_ends)
            ref_gc = (
                ref_tbl.column("gc").combine_chunks().to_numpy(zero_copy_only=False)
            )
            ref_masked = (
                ref_tbl.column("masked").combine_chunks().to_numpy(zero_copy_only=False)
            )
            self.assertEqual(ref_tbl.column("gc_quantiles").null_count, 0)
            ref_q = fixed_size_list_to_numpy(
                ref_tbl.column("gc_quantiles"), NUM_GC_QUANTILES, np.float32
            )
            self.assertEqual(ref_q.shape, (s_starts.size, NUM_GC_QUANTILES))
            self.assertTrue(bool(np.all(np.isfinite(ref_q))))
            np.testing.assert_allclose(ref_gc, gc_fa_25k, equal_nan=True, atol=1e-6)
            self.assertFalse(bool(np.any(mask_fa_25k)))
            unmasked = ~ref_masked
            self.assertGreater(int(np.count_nonzero(unmasked)), 0)
            np.testing.assert_allclose(ref_q[unmasked].sum(axis=1), 1.0, atol=1e-5)

            pred_25k = run_predict(
                PredictConfig(
                    sample=samples[0],
                    reference=ref_25k,
                    prefix=root / "pred_25k",
                    gc=gc_5k,
                    plot=False,
                    vcf=False,
                    threads=1,
                )
            )
            self.assertEqual(len(pred_25k.bins), 1)
            bin_res = pred_25k.bins[0]
            self.assertEqual(bin_res.ratios.size, s_starts.size)
            pred_unmasked = ~bin_res.masked
            self.assertGreater(int(np.count_nonzero(pred_unmasked)), 0)
            self.assertTrue(bool(np.all(np.isfinite(bin_res.ratios[pred_unmasked]))))
            self.assertTrue(bool(np.all(np.isfinite(bin_res.zscores[pred_unmasked]))))

            # Passing a reference .ccnv to --gc fails fast with CovariateError.
            with self.assertRaises(CovariateError):
                load_gc_track(ref_25k, s_names, s_starts, s_ends)

    def test_cli_reference_and_predict_end_to_end_parity(self) -> None:
        contig_lens = {"chr1": 10_000, "chr2": 10_000}
        runner = CliRunner()
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            fasta, sheet, samples, _, _, _ = _build_synthetic_gc_cohort(
                root,
                contig_lens=contig_lens,
                seq_block_size=500,
                sample_bin_size=500,
                fasta_name="hg_mini.fa",
                seed=7,
                poisson_lam=120.0,
            )

            # Run CLI with default prefix and verify QC JSON + SHA-256 fingerprints.
            res = runner.invoke(
                app,
                ["ref-gc", str(fasta), "--bin-size", "500", "--threads", "2"],
            )
            self.assertEqual(res.exit_code, 0, res.output)
            gc_track = root / "hg_mini.gc.ccnv"
            qc_path = root / "hg_mini.ccnv.ref_gc_qc.json"
            self.assertTrue(gc_track.is_file())
            self.assertTrue(qc_path.is_file())

            qc_data = json.loads(qc_path.read_text(encoding="utf-8"))
            self.assertEqual(qc_data["schema_version"], "3.0.0")
            self.assertEqual(qc_data["bin_size"], 500)
            self.assertEqual(qc_data["contigs"], 2)
            self.assertEqual(qc_data["num_bins"], 40)
            self.assertEqual(qc_data["valid_bins"], 40)
            self.assertEqual(qc_data["masked_bins"], 0)
            self.assertTrue(np.isfinite(float(qc_data["mean_gc"])))
            self.assertEqual(qc_data["run"]["command"], "ref-gc")
            self.assertEqual(
                qc_data["run"]["inputs"]["fasta"]["sha256"],
                hashlib.sha256(fasta.read_bytes()).hexdigest(),
            )
            self.assertEqual(
                qc_data["run"]["outputs"]["gc_track"]["sha256"],
                hashlib.sha256(gc_track.read_bytes()).hexdigest(),
            )

            # Run CLI with --all-contigs to confirm non-canonical contigs are retained.
            decoy_fa = write_tiny_fasta(
                root / "with_decoy.fa",
                {"chr1": "ACGT" * 250, "chrUn_decoy": "GGCC" * 250},
                index=True,
            )
            res_all = runner.invoke(
                app,
                [
                    "ref-gc",
                    str(decoy_fa),
                    "--prefix",
                    str(root / "all_gc"),
                    "--bin-size",
                    "500",
                    "--all-contigs",
                    "--no-checksum",
                ],
            )
            self.assertEqual(res_all.exit_code, 0, res_all.output)
            _, all_meta = read_gc_track_parquet(root / "all_gc.gc.ccnv")
            self.assertEqual(all_meta.contig_order, ("chr1", "chrUn_decoy"))

            # Run CLI with --no-checksum and explicit --prefix.
            res_nocheck = runner.invoke(
                app,
                [
                    "ref-gc",
                    str(fasta),
                    "--prefix",
                    str(root / "custom_gc"),
                    "--bin-size",
                    "500",
                    "--no-checksum",
                ],
            )
            self.assertEqual(res_nocheck.exit_code, 0, res_nocheck.output)
            qc_nc = json.loads(
                (root / "custom_gc.ccnv.ref_gc_qc.json").read_text(encoding="utf-8")
            )
            self.assertIsNone(qc_nc["run"]["inputs"]["fasta"]["sha256"])
            self.assertIsNone(qc_nc["run"]["outputs"]["gc_track"]["sha256"])

            # Compare reference + predict with FASTA vs .gc.ccnv.
            ref_fa = run_reference(
                ReferenceConfig(
                    prefix=root / "ref_fa",
                    samplesheet_path=sheet,
                    bin_size=500,
                    min_cohort_size=5,
                    gc=fasta,
                    qc_report=False,
                    threads=1,
                )
            )
            ref_gc_path = run_reference(
                ReferenceConfig(
                    prefix=root / "ref_gc",
                    samplesheet_path=sheet,
                    bin_size=500,
                    min_cohort_size=5,
                    gc=gc_track,
                    qc_report=False,
                    threads=1,
                )
            )

            pred_fa = run_predict(
                PredictConfig(
                    sample=samples[0],
                    reference=ref_fa,
                    prefix=root / "pred_fa",
                    gc=fasta,
                    plot=False,
                    vcf=False,
                    threads=1,
                )
            )
            pred_gc = run_predict(
                PredictConfig(
                    sample=samples[0],
                    reference=ref_gc_path,
                    prefix=root / "pred_gc",
                    gc=gc_track,
                    plot=False,
                    vcf=False,
                    threads=1,
                )
            )
            self.assertEqual(len(pred_fa.bins), len(pred_gc.bins))
            for b_fa, b_gc in zip(pred_fa.bins, pred_gc.bins, strict=True):
                np.testing.assert_array_equal(b_fa.masked, b_gc.masked)
                np.testing.assert_array_equal(b_fa.ratios, b_gc.ratios)
                np.testing.assert_array_equal(b_fa.zscores, b_gc.zscores)

    def test_lazy_package_export_run_reference_gc(self) -> None:
        self.assertIs(ccnv.run_reference_gc, run_reference_gc)


if __name__ == "__main__":
    unittest.main()
