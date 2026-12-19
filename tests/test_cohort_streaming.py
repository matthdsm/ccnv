"""Unit tests for Parquet column pruning in cohort streaming, subsetting, and band sums."""

from __future__ import annotations

import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from helpers import make_sample_buffers, make_sample_table

import ccnv.stats as stats_mod
from ccnv.features.binning import build_coordinate_grid
from ccnv.features.cohort import (
    Cohort,
    build_fisher_weighted_cohort,
    load_and_assemble_cohort,
    subset_cohort,
    validate_cohort,
)
from ccnv.io.parquet import write_sample_parquet
from ccnv.models import (
    COORDINATE_SYSTEM,
    NUM_FRAG_BANDS,
    SAMPLE_SCHEMA,
    SCHEMA_VERSION,
    ArtifactKind,
    FragmentomicsMetadata,
    ReadFilters,
    ReferenceError,
    SamplesheetEntry,
    encode_metadata,
)


def _dummy_frag_meta() -> FragmentomicsMetadata:
    hist = [0] * 571
    hist[136] = 100
    motifs = [1] * 256
    return FragmentomicsMetadata(
        paired_end=True,
        total_paired_fragments=100,
        chromatosome_mode_bp=166.0,
        core_shoulder_bp=146.0,
        sizing_shift_bp=0.0,
        self_referenced_peak_ratio=0.22,
        dinucleosome_fraction=0.08,
        high_mw_fraction=0.02,
        helical_10bp_amplitude=0.05,
        helical_10bp_phase=0.10,
        motif_diversity_score=0.98,
        hist_autosomal=hist,
        hist_chry=[0] * 571,
        hist_chrx=[0] * 571,
        end_motif_counts=motifs,
    )


class TestCohortStreaming(unittest.TestCase):
    def test_load_cohort_prunes_frag_bands_preserves_paired_detection_and_validates_nulls(
        self,
    ) -> None:
        contig_lengths = {"chr1": 25_000, "chr2": 20_000}
        bin_size = 5_000
        contigs, starts, ends, _ = build_coordinate_grid(contig_lengths, bin_size)
        n_bins = int(starts.size)

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            bands = np.zeros((n_bins, NUM_FRAG_BANDS), dtype=np.uint32)
            bands[:, 8] = 10
            bands[:, 13] = 30
            counts_a = np.full(n_bins, 45, dtype=np.uint32)
            counts_b = np.full(n_bins, 50, dtype=np.uint32)

            buf_a = make_sample_buffers(
                contig_lengths,
                bin_size,
                counts_a,
                frag_bands=bands,
                endpoint_counts=np.full(n_bins, 12, dtype=np.uint32),
                fragmentomics=_dummy_frag_meta(),
            )
            tbl_a = buf_a.to_table()
            path_a = root / "pe_with_meta.ccnv"
            write_sample_parquet(tbl_a, path_a)

            flens_b = [[125] * 10 + [166] * 30 for _ in range(n_bins)]
            tbl_b = make_sample_table(
                counts_b,
                contigs=contigs,
                starts=starts,
                ends=ends,
                contig_lengths=contig_lengths,
                bin_size=bin_size,
                fragment_lengths=flens_b,
                endpoint_counts=np.full(n_bins, 14, dtype=np.uint32),
            )
            path_b = root / "pe_no_meta_nostats.ccnv"
            pq.write_table(tbl_b, path_b, write_statistics=False)

            entries = [
                SamplesheetEntry(filepath=path_a),
                SamplesheetEntry(filepath=path_b),
            ]

            read_columns_seen: list[list[str] | None] = []
            orig_pf_read = pq.ParquetFile.read

            def spy_pf_read(
                pf_self: pq.ParquetFile,
                columns: list[str] | None = None,
                **kwargs: object,
            ) -> pa.Table:
                read_columns_seen.append(list(columns) if columns is not None else None)
                return orig_pf_read(pf_self, columns=columns, **kwargs)

            with (
                patch.object(
                    pq.ParquetFile, "read", autospec=True, side_effect=spy_pf_read
                ),
                patch(
                    "pyarrow.parquet.read_table",
                    side_effect=AssertionError(
                        "load_and_assemble_cohort must not call full pq.read_table"
                    ),
                ),
            ):
                cohort_5k = load_and_assemble_cohort(
                    entries, target_bin_size=5_000, threads=2
                )
                cohort_10k = load_and_assemble_cohort(
                    entries, target_bin_size=10_000, threads=2
                )
                cohort_7k = load_and_assemble_cohort(
                    entries, target_bin_size=7_000, threads=1
                )

            self.assertEqual(len(read_columns_seen), 6)
            for cols in read_columns_seen:
                self.assertIsNotNone(cols)
                if cols is not None:
                    self.assertNotIn("frag_bands", cols)
                    self.assertNotIn("short_frag_count", cols)
                    self.assertNotIn("frag_gc_sum", cols)

            expected_5k = validate_cohort([tbl_a, tbl_b], target_bin_size=5_000)
            np.testing.assert_allclose(cohort_5k.counts, expected_5k.counts)
            self.assertIsNotNone(cohort_5k.ref_frag_len)
            self.assertIsNotNone(cohort_5k.ref_ep_rate)
            if (
                cohort_5k.ref_frag_len is not None
                and expected_5k.ref_frag_len is not None
            ):
                np.testing.assert_allclose(
                    cohort_5k.ref_frag_len, expected_5k.ref_frag_len
                )

            expected_10k = validate_cohort([tbl_a, tbl_b], target_bin_size=10_000)
            np.testing.assert_allclose(cohort_10k.counts, expected_10k.counts)
            self.assertIn("fragmentomics", cohort_10k.sample_metadata[0])
            self.assertIsNotNone(cohort_10k.ref_frag_len)
            if (
                cohort_10k.ref_frag_len is not None
                and expected_10k.ref_frag_len is not None
            ):
                np.testing.assert_allclose(
                    cohort_10k.ref_frag_len, expected_10k.ref_frag_len
                )

            expected_7k = validate_cohort([tbl_a, tbl_b], target_bin_size=7_000)
            np.testing.assert_allclose(cohort_7k.counts, expected_7k.counts)
            self.assertNotIn("fragmentomics", cohort_7k.sample_metadata[0])
            self.assertIsNone(cohort_7k.ref_frag_len)
            self.assertIsNone(cohort_7k.ref_ep_rate)

            nullable_schema = pa.schema(
                [
                    pa.field("count", pa.uint32(), nullable=True),
                    *[SAMPLE_SCHEMA.field(i) for i in range(1, len(SAMPLE_SCHEMA))],
                ],
                metadata=tbl_b.schema.metadata,
            )
            bad_null_tbl = pa.table(
                {
                    "count": pa.array(
                        [10, None, *[10] * (n_bins - 2)], type=pa.uint32()
                    ),
                    **{
                        name: tbl_b.column(name)
                        for name in SAMPLE_SCHEMA.names
                        if name != "count"
                    },
                },
                schema=nullable_schema,
            )
            bad_null_path = root / "bad_null_count.ccnv"
            pq.write_table(bad_null_tbl, bad_null_path, write_statistics=False)
            with self.assertRaises(ReferenceError):
                load_and_assemble_cohort([SamplesheetEntry(filepath=bad_null_path)])

            bad_schema_path = root / "bad_schema.ccnv"
            pq.write_table(
                pa.table(
                    {"wrong_col": pa.array([1, 2, 3], type=pa.uint32())},
                    metadata=encode_metadata(
                        {
                            "artifact_kind": ArtifactKind.SAMPLE.value,
                            "schema_version": SCHEMA_VERSION,
                            "coordinate_system": COORDINATE_SYSTEM,
                            "contig_lengths": contig_lengths,
                            "contig_order": list(contig_lengths),
                            "bin_size": bin_size,
                            "qc": {},
                            "filters": asdict(ReadFilters()),
                        }
                    ),
                ),
                bad_schema_path,
            )
            with self.assertRaises(ReferenceError):
                load_and_assemble_cohort([SamplesheetEntry(filepath=bad_schema_path)])

            bad_rows_path = root / "bad_rows.ccnv"
            pq.write_table(tbl_b.slice(0, n_bins - 1), bad_rows_path)
            with self.assertRaises(ReferenceError):
                load_and_assemble_cohort([SamplesheetEntry(filepath=bad_rows_path)])

    def test_subset_cohort_synthetic_paths_does_not_crash_and_clears_stale_kappa(
        self,
    ) -> None:
        contig_lengths = {"chr1": 20_000}
        bin_size = 5_000
        contigs, starts, ends, lengths = build_coordinate_grid(contig_lengths, bin_size)
        n_bins = int(starts.size)
        cohort = Cohort(
            counts=np.ones((n_bins, 3), dtype=np.float32, order="F"),
            contigs=contigs,
            starts=starts,
            ends=ends,
            contig_lengths=lengths,
            bin_size=bin_size,
            paths=(Path("s1.ccnv"), Path("s2.ccnv"), Path("s3.ccnv")),
            ref_frag_len=np.full(n_bins, 166.0, dtype=np.float32),
            ref_ep_rate=np.full(n_bins, 0.12, dtype=np.float32),
            ref_kappa_frag=np.full(n_bins, 1.25, dtype=np.float32),
        )
        keep = np.array([True, False, True], dtype=np.bool_)

        sub_no_recomp = subset_cohort(cohort, keep, recompute_frag_covariates=False)
        self.assertEqual(sub_no_recomp.counts.shape, (n_bins, 2))
        self.assertIsNone(sub_no_recomp.ref_kappa_frag)

        sub_default = subset_cohort(cohort, keep, recompute_frag_covariates=True)
        self.assertEqual(sub_default.counts.shape, (n_bins, 2))
        self.assertIsNone(sub_default.ref_kappa_frag)

    def test_compute_band_weighted_sums_deduplicates_eval_and_fisher_cohort(
        self,
    ) -> None:
        rng = np.random.default_rng(91)
        n_bins = 16
        bands = rng.integers(0, 8, size=(n_bins, NUM_FRAG_BANDS), dtype=np.uint32)
        paired = np.sum(bands, axis=1, dtype=np.uint32)
        paired[0] = np.uint32(0)
        bands[0, :] = np.uint32(0)
        counts = paired + np.uint32(3)
        w_24 = np.linspace(2.2, 0.4, NUM_FRAG_BANDS, dtype=np.float64)
        w_sq_24 = np.square(w_24)

        w_counts, w_paired, w_tot_bin, w_sq_bin = stats_mod.compute_band_weighted_sums(
            counts, paired, bands, w_24, w_sq_24
        )
        eval_w, eval_kappa = stats_mod.evaluate_band_weighted_counts(
            bands, counts, paired, w_24
        )
        np.testing.assert_allclose(w_counts, eval_w, rtol=1e-12, atol=1e-12)
        self.assertEqual(float(w_tot_bin[0]), 0.0)
        self.assertEqual(float(w_sq_bin[0]), 0.0)
        self.assertEqual(float(eval_kappa[0]), 1.0)

        w_counts_f, w_paired_f, _, _ = stats_mod.compute_band_weighted_sums(
            counts.astype(np.float64),
            paired.astype(np.float64),
            bands.astype(np.float64),
            w_24,
            w_sq_24,
        )
        np.testing.assert_allclose(w_counts_f, w_counts, rtol=1e-12)
        np.testing.assert_allclose(w_paired_f, w_paired, rtol=1e-12)

        buf = make_sample_buffers(
            {"chr1": n_bins * 1_000},
            1_000,
            counts,
            frag_bands=bands,
            paired_counts=paired,
            endpoint_counts=np.full(n_bins, 4, dtype=np.uint32),
        )
        cohort = validate_cohort([buf])
        fw = build_fisher_weighted_cohort(cohort, w_24)
        np.testing.assert_allclose(
            fw.counts[:, 0], w_counts.astype(np.float32), rtol=1e-6
        )
        if fw.ref_kappa_frag is not None:
            from ccnv.features.normalization import shrink_kish_kappa

            has_paired = (w_counts > 0.0) & (w_paired > 0.0)
            shrunk_kappa = shrink_kish_kappa(
                np.where(has_paired, w_counts, 0.0),
                eval_kappa.astype(np.float64),
                eligible_mask=has_paired,
            )
            expected_kappa = np.where(has_paired, shrunk_kappa, 1.0).astype(np.float32)
            np.testing.assert_allclose(fw.ref_kappa_frag, expected_kappa, rtol=1e-6)


if __name__ == "__main__":
    unittest.main()
