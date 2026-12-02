from __future__ import annotations

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pysam
from helpers import make_reference_table, make_sample_table
from numpy.typing import NDArray
from typer.testing import CliRunner

import ccnv.io.samplesheet as samplesheet_mod
from ccnv.cli import app
from ccnv.features.cohort import (
    cohort_from_fasta,
    load_and_assemble_cohort,
    mask_low_coverage_per_contig,
    validate_cohort,
)
from ccnv.features.sex import infer_sample_sexes
from ccnv.io.parquet import write_sample_parquet
from ccnv.io.samplesheet import load_samplesheet
from ccnv.io.tracks import read_fasta_contigs
from ccnv.models import (
    BRANCH_AUTOSOMAL,
    BRANCH_FEMALE_SEX,
    BRANCH_MALE_SEX,
    COORDINATE_SYSTEM,
    SCHEMA_VERSION,
    PredictConfig,
    ReferenceConfig,
    ReferenceError,
    ReferenceMetadata,
    SampleBuffers,
    SampleMetadata,
    SamplesheetEntry,
    SchemaError,
    decode_metadata,
    parquet_path,
    validate_reference_table,
)
from ccnv.predict import run as predict
from ccnv.reference import build_reference_table, run
from ccnv.stats.pca import fit_whitened_pca


def _sample_table(
    counts: list[int],
    *,
    contigs: list[str] | None = None,
    starts: list[int] | None = None,
    ends: list[int] | None = None,
    contig_lengths: dict[str, int] | None = None,
    bin_size: int = 100,
) -> pa.Table:
    return make_sample_table(
        counts,
        contigs=contigs,
        starts=starts,
        ends=ends,
        contig_lengths=contig_lengths,
        bin_size=bin_size,
    )


def _write_sample(directory: Path, name: str, table: pa.Table) -> Path:
    path = directory / name
    pq.write_table(table, path)
    return path


def _make_sample_buffers(
    contig_lengths: dict[str, int],
    bin_size: int,
    counts: NDArray[np.uint32],
) -> SampleBuffers:
    n = int(counts.size)
    z_u32 = np.zeros(n, dtype=np.uint32)
    total = int(np.sum(counts))
    meta = SampleMetadata(
        schema_version=SCHEMA_VERSION,
        coordinate_system=COORDINATE_SYSTEM,
        bin_size=bin_size,
        contig_order=tuple(contig_lengths.keys()),
        contig_lengths=contig_lengths,
        filters={"min_mapping_quality": 1},
        qc={
            "effective_reads_examined": total,
            "effective_reads_kept": total,
        },
        fragmentomics=None,
    )
    return SampleBuffers(
        meta=meta,
        count=counts,
        paired_count=z_u32,
        frag_len_sum=np.zeros(n, dtype=np.uint64),
        short_frag_count=z_u32,
        endpoint_count=z_u32,
        frag_gc_sum=np.zeros(n, dtype=np.float32),
        frag_bands=None,
    )


def _write_tiny_fasta(path: Path, records: tuple[tuple[str, int], ...]) -> Path:
    with path.open("w", encoding="ascii") as handle:
        for name, length in records:
            handle.write(f">{name}\n{'A' * length}\n")
    pysam.faidx(str(path))
    return path


class TestReferenceSchemaRejection(unittest.TestCase):
    def test_load_cohort_rejects_sample_schema_violations(self) -> None:
        table = pa.table(
            {
                "contig": ["chr1"],
                "start": pa.array([0], type=pa.int64()),
                "end": pa.array([10], type=pa.int64()),
                "count": pa.array([1], type=pa.uint64()),
            }
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            path = _write_sample(Path(tmpdir), "bad.ccnv", table)
            with self.assertRaisesRegex(
                ReferenceError, "artifact_kind|fields do not match"
            ):
                load_and_assemble_cohort((SamplesheetEntry(filepath=path),))

    def test_validate_table_rejects_duplicate_branch_bins(self) -> None:
        table = make_reference_table(
            branches=[BRANCH_AUTOSOMAL, BRANCH_AUTOSOMAL],
            contigs=["chr1", "chr1"],
            starts=[0, 0],
            ends=[10, 10],
            contig_lengths={"chr1": 10},
            pca_loadings=[[0.1], [0.1]],
        )
        with self.assertRaisesRegex(
            SchemaError,
            "does not match previous bin end|duplicates|strictly monotonic|non-overlapping|contiguous",
        ):
            validate_reference_table(table)


class TestMaskingAndPca(unittest.TestCase):
    def test_mask_drops_empty_and_low_coverage_bins(self) -> None:
        counts = np.array(
            [
                [100.0, 100.0, 100.0],
                [0.0, 0.0, 0.0],
                [1.0, 1.0, 1.0],
            ],
            dtype=np.float32,
        )
        mask = mask_low_coverage_per_contig(
            counts,
            np.zeros(3, dtype=np.int16),
            np.ones(3, dtype=np.float32),
        )
        np.testing.assert_array_equal(mask, [True, False, False])

    def test_pca_is_deterministic_and_matches_unmasked_bins(self) -> None:
        rng = np.random.default_rng(0)
        expected = np.full((12, 6), 100.0, dtype=np.float32)
        u = rng.normal(0.0, 0.25, size=(12, 2))
        v = rng.normal(0.0, 1.0, size=(2, 6))
        counts = rng.poisson(expected.astype(np.float64) * np.exp(u @ v)).astype(
            np.float32
        )
        usable = np.ones(12, dtype=bool)
        first = fit_whitened_pca(counts, expected, usable, max_components=3)
        second = fit_whitened_pca(counts, expected, usable, max_components=3)
        np.testing.assert_allclose(first.mean_rate, second.mean_rate)
        np.testing.assert_allclose(first.loadings, second.loadings)
        np.testing.assert_allclose(first.singular_values, second.singular_values)
        self.assertEqual(first.mean_rate.shape, (12,))
        self.assertGreaterEqual(first.loadings.shape[0], 1)
        self.assertLessEqual(first.loadings.shape[0], 3)
        self.assertEqual(first.loadings.shape[1], 12)

    def test_defect6_pca_components_none_dynamic_svht_vs_explicit_five_cap(
        self,
    ) -> None:
        contig_lengths = {"chr1": 500_000, "chr2": 500_000}
        bin_size = 5000
        n_bins = 200
        n_samples = 30
        rng = np.random.default_rng(606)

        u_raw, _ = np.linalg.qr(rng.standard_normal((n_bins, 7)))
        v_raw, _ = np.linalg.qr(rng.standard_normal((n_samples, 7)))
        log_waves = u_raw @ np.diag([14.0, 13.0, 12.0, 11.0, 10.0, 9.0, 8.5]) @ v_raw.T
        rates = 600.0 * np.exp(0.15 * log_waves)

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            entries: list[SamplesheetEntry] = []
            for j in range(n_samples):
                c_arr = rng.poisson(rates[:, j]).astype(np.uint32)
                meta = SampleMetadata(
                    bin_size=bin_size,
                    contig_lengths=contig_lengths,
                    contig_order=("chr1", "chr2"),
                    qc={"effective_reads_kept": 80_000},
                    filters={"min_mapping_quality": 1},
                )
                z_u32 = np.zeros(n_bins, dtype=np.uint32)
                bufs = SampleBuffers(
                    meta=meta,
                    count=c_arr,
                    paired_count=z_u32,
                    frag_len_sum=np.zeros(n_bins, dtype=np.uint64),
                    short_frag_count=z_u32,
                    endpoint_count=z_u32,
                    frag_gc_sum=np.zeros(n_bins, dtype=np.float32),
                    frag_bands=None,
                )
                sp = root / f"rk_{j}.ccnv"
                write_sample_parquet(bufs.to_table(), sp)
                entries.append(SamplesheetEntry(filepath=sp))

            dyn_prefix = root / "ref_dyn"
            run(
                ReferenceConfig(
                    entries=tuple(entries),
                    prefix=dyn_prefix,
                    bin_size=bin_size,
                    pca_components=None,
                    qc_report=False,
                )
            )
            dyn_schema = pq.read_schema(parquet_path(dyn_prefix))
            self.assertGreaterEqual(dyn_schema.field("pca_loadings").type.list_size, 6)

            cap_prefix = root / "ref_cap5"
            run(
                ReferenceConfig(
                    entries=tuple(entries),
                    prefix=cap_prefix,
                    bin_size=bin_size,
                    pca_components=5,
                    qc_report=False,
                )
            )
            cap_schema = pq.read_schema(parquet_path(cap_prefix))
            self.assertEqual(cap_schema.field("pca_loadings").type.list_size, 5)


class TestSexInference(unittest.TestCase):
    def test_infers_male_as_higher_signal_fraction(self) -> None:
        fractions = np.array([0.001, 0.0012, 0.0009, 0.02, 0.021, 0.019])
        result = infer_sample_sexes(fractions, min_group_size=2)
        self.assertTrue(result.passed)
        self.assertEqual(
            result.labels,
            ("female", "female", "female", "male", "male", "male"),
        )
        self.assertIsNotNone(result.cutoff)
        self.assertGreater(result.cutoff or 0.0, 0.0012)
        self.assertLess(result.cutoff or 1.0, 0.019)

    def test_rejects_overlapping_fractions(self) -> None:
        fractions = np.linspace(0.01, 0.012, 8)
        result = infer_sample_sexes(fractions, min_group_size=3)
        self.assertFalse(result.passed)
        self.assertIsNone(result.labels)

    def test_cutoff_fraction_classifies_male_above_threshold(self) -> None:
        fractions = np.array([0.001, 0.002, 0.02, 0.021])
        result = infer_sample_sexes(fractions, min_group_size=2, cutoff=0.01)
        self.assertTrue(result.passed)
        self.assertEqual(result.labels, ("female", "female", "male", "male"))
        self.assertEqual(result.cutoff, 0.01)
        self.assertEqual(result.reason, "cutoff")

    def test_defaults_select_human_sex_contigs_and_chrY_signal(self) -> None:
        females = [[40, 40, 2, 1], [38, 42, 1, 3], [41, 39, 3, 2]]
        males = [[40, 40, 20, 18], [39, 41, 18, 22], [42, 38, 22, 19]]
        contigs = ["chr1", "chr1", "chrY", "chrY"]
        starts = [0, 100, 0, 100]
        ends = [100, 200, 100, 200]
        lengths = {"chr1": 200, "chrY": 200}
        tables = [
            _sample_table(
                counts,
                contigs=contigs,
                starts=starts,
                ends=ends,
                contig_lengths=lengths,
            )
            for counts in females + males
        ]
        cohort = validate_cohort(tuple(tables))
        table = build_reference_table(
            cohort,
            ReferenceConfig(
                entries=tuple(
                    SamplesheetEntry(filepath=Path(f"{index}.ccnv"))
                    for index in range(6)
                ),
                prefix=Path("unused"),
                pca_components=2,
                min_cohort_size=4,
                min_sex_group_size=3,
            ),
        )
        validate_reference_table(table)
        branches = set(table.column("branch").to_pylist())
        self.assertEqual(
            branches,
            {BRANCH_AUTOSOMAL, BRANCH_MALE_SEX},
        )
        model = decode_metadata(table.schema.metadata)["model"]
        if not isinstance(model, dict):
            self.fail("expected model metadata dict")
        self.assertEqual(model["sex_source"], "inferred")
        self.assertEqual(model["autosomal_contigs"], ["chr1"])
        self.assertEqual(model["sex_contigs"], ["chrY"])
        self.assertEqual(model["sex_signal_contig"], "chrY")

    def test_defaults_prefer_chrY_signal_and_include_chrX(self) -> None:
        females = [[40, 2, 1], [38, 1, 3], [41, 3, 2]]
        males = [[40, 20, 18], [39, 18, 22], [42, 22, 19]]
        tables = [
            _sample_table(
                counts,
                contigs=["chr1", "chrX", "chrY"],
                starts=[0, 0, 0],
                ends=[100, 100, 100],
                contig_lengths={"chr1": 100, "chrX": 100, "chrY": 100},
            )
            for counts in females + males
        ]
        table = build_reference_table(
            validate_cohort(tuple(tables)),
            ReferenceConfig(
                entries=tuple(
                    SamplesheetEntry(filepath=Path(f"{index}.ccnv"))
                    for index in range(6)
                ),
                prefix=Path("unused"),
                pca_components=2,
                min_cohort_size=4,
                min_sex_group_size=3,
            ),
        )
        model = decode_metadata(table.schema.metadata)["model"]
        if not isinstance(model, dict):
            self.fail("expected model metadata dict")
        self.assertEqual(model["autosomal_contigs"], ["chr1"])
        self.assertEqual(model["sex_contigs"], ["chrX", "chrY"])
        self.assertEqual(model["sex_signal_contig"], "chrY")

    def test_defaults_select_unprefixed_x_and_y(self) -> None:
        females = [[40, 20, 1], [38, 21, 2]]
        males = [[40, 10, 18], [42, 11, 19]]
        tables = [
            _sample_table(
                counts,
                contigs=["1", "X", "Y"],
                starts=[0, 0, 0],
                ends=[100, 100, 100],
                contig_lengths={"1": 100, "X": 100, "Y": 100},
            )
            for counts in females + males
        ]
        table = build_reference_table(
            validate_cohort(tuple(tables)),
            ReferenceConfig(
                entries=tuple(
                    SamplesheetEntry(filepath=Path(f"{index}.ccnv"))
                    for index in range(4)
                ),
                prefix=Path("unused"),
                pca_components=2,
                min_cohort_size=4,
                min_sex_group_size=2,
            ),
        )
        model = decode_metadata(table.schema.metadata)["model"]
        if not isinstance(model, dict):
            self.fail("expected model metadata dict")
        self.assertEqual(model["autosomal_contigs"], ["1"])
        self.assertEqual(model["sex_contigs"], ["X", "Y"])
        self.assertEqual(model["sex_signal_contig"], "Y")

    def test_defaults_skip_missing_human_sex_names(self) -> None:
        tables = [
            _sample_table(
                [40, 40],
                contigs=["chr1", "scaffold"],
                starts=[0, 0],
                ends=[100, 100],
                contig_lengths={"chr1": 100, "scaffold": 100},
            )
            for _ in range(4)
        ]
        table = build_reference_table(
            validate_cohort(tuple(tables)),
            ReferenceConfig(
                entries=tuple(
                    SamplesheetEntry(filepath=Path(f"{index}.ccnv"))
                    for index in range(4)
                ),
                prefix=Path("unused"),
                pca_components=2,
                min_cohort_size=4,
            ),
        )
        model = decode_metadata(table.schema.metadata)["model"]
        if not isinstance(model, dict):
            self.fail("expected model metadata dict")
        self.assertEqual(model["autosomal_contigs"], ["chr1", "scaffold"])
        self.assertEqual(model["sex_contigs"], [])
        self.assertIsNone(model["sex_signal_contig"])
        self.assertEqual(set(table.column("branch").to_pylist()), {BRANCH_AUTOSOMAL})

    def test_unknown_sex_contig_is_rejected(self) -> None:
        tables = [
            _sample_table(
                [40, 40],
                contigs=["chr1", "chrY"],
                starts=[0, 0],
                ends=[100, 100],
                contig_lengths={"chr1": 100, "chrY": 100},
            )
            for _ in range(4)
        ]
        cohort = validate_cohort(tuple(tables))
        config = ReferenceConfig(
            entries=tuple(
                SamplesheetEntry(filepath=Path(f"{index}.ccnv")) for index in range(4)
            ),
            prefix=Path("unused"),
            sex_contigs=("chrZ",),
            pca_components=2,
            min_cohort_size=4,
        )
        with self.assertRaisesRegex(ReferenceError, "unknown sex contig"):
            build_reference_table(cohort, config)

    def test_unknown_sex_signal_contig_is_rejected(self) -> None:
        tables = [
            _sample_table(
                [40, 40],
                contigs=["chr1", "chrY"],
                starts=[0, 0],
                ends=[100, 100],
                contig_lengths={"chr1": 100, "chrY": 100},
            )
            for _ in range(4)
        ]
        config = ReferenceConfig(
            entries=tuple(
                SamplesheetEntry(filepath=Path(f"{index}.ccnv")) for index in range(4)
            ),
            prefix=Path("unused"),
            sex_signal_contig="chrZ",
            pca_components=2,
            min_cohort_size=4,
        )
        with self.assertRaisesRegex(ReferenceError, "unknown sex-signal contig"):
            build_reference_table(validate_cohort(tuple(tables)), config)

    def test_cutoff_rejects_values_outside_unit_interval(self) -> None:
        fractions = np.array([0.001, 0.02, 0.021, 0.022])
        with self.assertRaisesRegex(ReferenceError, r"\[0, 1\]"):
            infer_sample_sexes(fractions, min_group_size=2, cutoff=1.5)
        with self.assertRaisesRegex(ReferenceError, r"\[0, 1\]"):
            infer_sample_sexes(fractions, min_group_size=2, cutoff=float("nan"))

    def test_cutoff_builds_sex_branches_without_gap_detection(self) -> None:
        counts = [[50, 1], [50, 2], [50, 3], [50, 20], [50, 21], [50, 22]]
        tables = [
            _sample_table(
                values,
                contigs=["chr1", "chrY"],
                starts=[0, 0],
                ends=[100, 100],
                contig_lengths={"chr1": 100, "chrY": 100},
            )
            for values in counts
        ]
        table = build_reference_table(
            validate_cohort(tuple(tables)),
            ReferenceConfig(
                entries=tuple(
                    SamplesheetEntry(filepath=Path(f"{index}.ccnv"))
                    for index in range(6)
                ),
                prefix=Path("unused"),
                sex_cutoff=0.1,
                pca_components=2,
                min_cohort_size=4,
                min_sex_group_size=3,
            ),
        )
        model = decode_metadata(table.schema.metadata)["model"]
        if not isinstance(model, dict):
            self.fail("expected model metadata dict")
        self.assertEqual(model["sex_cutoff"], 0.1)
        self.assertEqual(
            model["sample_sexes"],
            ["female", "female", "female", "male", "male", "male"],
        )

    def test_inferred_sex_is_deterministic(self) -> None:
        female_counts = [[50, 50, 1, 2] for _ in range(3)]
        male_counts = [[50, 50, 20, 18] for _ in range(3)]
        female_counts[1] = [48, 52, 2, 1]
        female_counts[2] = [51, 49, 1, 3]
        male_counts[1] = [47, 53, 22, 16]
        male_counts[2] = [52, 48, 18, 21]
        contigs = ["chr1", "chr1", "chrY", "chrY"]
        starts = [0, 100, 0, 100]
        ends = [100, 200, 100, 200]
        lengths = {"chr1": 200, "chrY": 200}
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            paths = [
                _write_sample(
                    root,
                    f"{index}.ccnv",
                    _sample_table(
                        counts,
                        contigs=contigs,
                        starts=starts,
                        ends=ends,
                        contig_lengths=lengths,
                    ),
                )
                for index, counts in enumerate(female_counts + male_counts)
            ]
            config = ReferenceConfig(
                entries=tuple(SamplesheetEntry(filepath=p) for p in paths),
                prefix=root / "ref",
                sex_contigs=("chrY",),
                sex_signal_contig="chrY",
                pca_components=2,
                min_cohort_size=4,
                min_sex_group_size=3,
            )
            run(config)
            run(replace(config, prefix=root / "ref2"))
            first = pq.read_table(root / "ref.ccnv")
            second = pq.read_table(root / "ref2.ccnv")
            validate_reference_table(first)
            self.assertEqual(
                decode_metadata(first.schema.metadata)["model"],
                decode_metadata(second.schema.metadata)["model"],
            )
            self.assertEqual(first.to_pydict(), second.to_pydict())
            model = decode_metadata(first.schema.metadata)["model"]
            if not isinstance(model, dict):
                self.fail("expected model metadata dict")
            self.assertEqual(model["sex_source"], "inferred")
            self.assertEqual(
                model["sample_sexes"],
                ["female", "female", "female", "male", "male", "male"],
            )

    def test_reference_table_schema_and_varying_cohort_sizes(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            contigs = ["chr1", "chr1", "chr2", "chr2"]
            starts = [0, 100, 0, 100]
            ends = [100, 200, 100, 200]
            lengths = {"chr1": 200, "chr2": 200}

            for cohort_size in (4, 7):
                paths = []
                for i in range(cohort_size):
                    counts = [10 + i, 12 - i % 3, 15 + i % 2, 9 + i]
                    table = _sample_table(
                        counts,
                        contigs=contigs,
                        starts=starts,
                        ends=ends,
                        contig_lengths=lengths,
                    )
                    p = _write_sample(root, f"sample_{cohort_size}_{i}.ccnv", table)
                    paths.append(p)

                ref_prefix = root / f"ref_{cohort_size}"
                config = ReferenceConfig(
                    entries=tuple(SamplesheetEntry(filepath=p) for p in paths),
                    prefix=ref_prefix,
                    pca_components=2,
                    min_cohort_size=4,
                )
                run(config)
                ref_path = root / f"ref_{cohort_size}.ccnv"
                table = pq.read_table(ref_path)
                validate_reference_table(table)
                self.assertIn("proto_ids", table.column_names)
                self.assertIn("proto_weights", table.column_names)
                self.assertIn("mean_distance", table.column_names)
                self.assertIn("null_mean", table.column_names)
                self.assertIn("bio_dispersion", table.column_names)
                self.assertNotIn("nearest_ref_indices", table.column_names)
                self.assertNotIn("null_std", table.column_names)
                self.assertEqual(len(table.column("null_mean")), 4)
                self.assertEqual(len(table.column("bio_dispersion")), 4)

    def test_explicit_samplesheet_sexes_without_chry_and_zero_row_prenatal_ffy_rejected(
        self,
    ) -> None:
        rng = np.random.default_rng(7)
        lengths = {"chr1": 100_000, "chr2": 100_000, "chrX": 100_000}
        tables: list[pa.Table] = []
        entries: list[SamplesheetEntry] = []
        for idx in range(8):
            is_male = idx >= 4
            counts = np.concatenate(
                [
                    rng.poisson(100, size=20).astype(np.uint32),
                    rng.poisson(100, size=20).astype(np.uint32),
                    rng.poisson(50 if is_male else 100, size=20).astype(np.uint32),
                ]
            )
            tables.append(_make_sample_buffers(lengths, 5000, counts).to_table())
            entries.append(
                SamplesheetEntry(
                    filepath=Path(f"nx_{idx}.ccnv"), sex="M" if is_male else "F"
                )
            )

        cohort = validate_cohort(tuple(tables))
        ref_tbl = build_reference_table(
            cohort,
            ReferenceConfig(
                entries=tuple(entries),
                prefix=Path("unused"),
                min_cohort_size=4,
                min_sex_group_size=3,
            ),
        )
        branches = set(ref_tbl.column("branch").to_pylist())
        self.assertEqual(
            branches, {BRANCH_AUTOSOMAL, BRANCH_FEMALE_SEX, BRANCH_MALE_SEX}
        )
        meta = ReferenceMetadata.from_table(ref_tbl)
        self.assertEqual(meta.sex_source, "samplesheet")

        with self.assertRaisesRegex(ReferenceError, "prenatal_ffy"):
            build_reference_table(
                cohort,
                ReferenceConfig(
                    entries=tuple(entries),
                    prefix=Path("unused_prenatal"),
                    mode="prenatal",
                    prenatal_bin_size=50_000,
                    min_cohort_size=4,
                    min_sex_group_size=3,
                ),
            )

    def test_y_only_sex_contig_zero_and_background_female_reads_skip_female_branch(
        self,
    ) -> None:
        contigs = ["chr1", "chr1", "chrY", "chrY"]
        starts = [0, 100, 0, 100]
        ends = [100, 200, 100, 200]
        lengths = {"chr1": 200, "chrY": 200}
        male_profiles = [[50, 50, 22, 20], [48, 52, 20, 24], [52, 48, 24, 19]]
        female_cases = (
            [[50, 50, 0, 0], [49, 51, 0, 0], [51, 49, 0, 0]],
            [[50, 50, 2, 0], [49, 51, 1, 1], [51, 49, 0, 2]],
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            for case_idx, fem_profiles in enumerate(female_cases):
                paths = [
                    _write_sample(
                        root,
                        f"yonly_{case_idx}_{i}.ccnv",
                        _sample_table(
                            c,
                            contigs=contigs,
                            starts=starts,
                            ends=ends,
                            contig_lengths=lengths,
                        ),
                    )
                    for i, c in enumerate(fem_profiles + male_profiles)
                ]
                out_prefix = root / f"ref_yonly_{case_idx}"
                ref_path = run(
                    ReferenceConfig(
                        entries=tuple(SamplesheetEntry(filepath=p) for p in paths),
                        prefix=out_prefix,
                        sex_contigs=("chrY",),
                        sex_signal_contig="chrY",
                        pca_components=2,
                        min_cohort_size=4,
                        min_sex_group_size=3,
                    )
                )
                tbl = pq.read_table(ref_path)
                validate_reference_table(tbl)
                meta = ReferenceMetadata.from_table(tbl)
                self.assertEqual(meta.branches, (BRANCH_AUTOSOMAL, BRANCH_MALE_SEX))
                self.assertEqual(
                    set(tbl.column("branch").to_pylist()),
                    {BRANCH_AUTOSOMAL, BRANCH_MALE_SEX},
                )

    def test_run_reference_scratch_routing_readonly_samplesheet_and_thread_forwarding(
        self,
    ) -> None:
        import json
        from unittest.mock import patch

        import ccnv.reference as ref_mod

        rng = np.random.default_rng(19)
        lengths = {"chr1": 60_000_000, "chr2": 60_000_000}
        bin_size = 5000
        n_bins = 24_000
        n_samples = 12
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            sheet_dir = root / "ro_sheet"
            sheet_dir.mkdir()
            sample_dir = root / "samples"
            sample_dir.mkdir()
            ro_tmp = root / "ro_tmp"
            ro_tmp.mkdir()

            sheet_items: list[dict[str, str]] = []
            for idx in range(n_samples):
                counts = rng.poisson(40, size=n_bins).astype(np.uint32)
                sp = sample_dir / f"s_{idx:02d}.ccnv"
                write_sample_parquet(
                    _make_sample_buffers(lengths, bin_size, counts).to_table(), sp
                )
                sheet_items.append({"filepath": str(sp)})
            sheet_path = sheet_dir / "samplesheet.json"
            sheet_path.write_text(json.dumps(sheet_items), encoding="utf-8")
            ro_tmp.chmod(0o555)
            sheet_dir.chmod(0o555)
            try:
                seen_threads: list[object] = []
                seen_out_same: list[bool] = []
                real_fit_pg = ref_mod.fit_prototype_graph
                real_recon = ref_mod.reconstruct_whitened_pca_expected

                def _spy_pg(
                    features: np.ndarray, **kwargs: object
                ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
                    seen_threads.append(kwargs.get("threads"))
                    return real_fit_pg(features, **kwargs)

                def _spy_recon(
                    expected: np.ndarray,
                    usable: np.ndarray,
                    pca_result: object,
                    **kwargs: object,
                ) -> np.ndarray:
                    seen_out_same.append(kwargs.get("out") is expected)
                    return real_recon(expected, usable, pca_result, **kwargs)

                out_prefix = root / "nested_out" / "sub" / "ref"
                with (
                    patch.object(tempfile, "tempdir", str(ro_tmp)),
                    patch.object(ref_mod, "fit_prototype_graph", side_effect=_spy_pg),
                    patch.object(
                        ref_mod,
                        "reconstruct_whitened_pca_expected",
                        side_effect=_spy_recon,
                    ),
                ):
                    ref_path = run(
                        ReferenceConfig(
                            samplesheet_path=sheet_path,
                            prefix=out_prefix,
                            bin_size=bin_size,
                            max_batch_memory_mb=1,
                            min_cohort_size=10,
                            threads=2,
                            qc_report=False,
                        )
                    )
                self.assertTrue(ref_path.is_file())
                self.assertEqual(seen_threads, [2])
                self.assertEqual(seen_out_same, [True])
                self.assertEqual(list(out_prefix.parent.glob("*.mmap")), [])
                self.assertEqual(list(out_prefix.parent.glob(".ccnv_disp_*")), [])
            finally:
                ro_tmp.chmod(0o755)
                sheet_dir.chmod(0o755)

    def test_fit_branch_handles_contig_indices_above_int16_max(self) -> None:
        from ccnv.reference import _fit_branch

        n_contigs = 32_769
        names = tuple(f"scaf_{i}" for i in range(n_contigs))
        cohort = cohort_from_fasta(dict.fromkeys(names, 5000), 5000)
        fit = _fit_branch(
            branch=BRANCH_AUTOSOMAL,
            cohort=cohort,
            sample_index=np.empty(0, dtype=np.int64),
            contig_names=names,
            config=ReferenceConfig(
                prefix=Path("unused"), fasta=Path("dummy.fa"), bin_size=5000
            ),
        )
        self.assertEqual(fit.num_rows, n_contigs)


class TestFlatFastaReference(unittest.TestCase):
    def test_fasta_builds_uniform_bins_and_includes_sex_as_autosomal(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            fasta = _write_tiny_fasta(
                Path(tmpdir) / "genome.fa",
                (("chr1", 250), ("chr2", 150), ("chrX", 100)),
            )
            contigs_dict = read_fasta_contigs(fasta)
            cohort = cohort_from_fasta(contigs_dict, 100)

            self.assertEqual(cohort.bin_size, 100)
            self.assertEqual(
                cohort.contigs, ("chr1", "chr1", "chr1", "chr2", "chr2", "chrX")
            )
            np.testing.assert_array_equal(cohort.starts, [0, 100, 200, 0, 100, 0])
            np.testing.assert_array_equal(cohort.ends, [100, 200, 250, 100, 150, 100])
            self.assertEqual(cohort.counts.shape, (6, 0))

            prefix = Path(tmpdir) / "ref"
            run(
                ReferenceConfig(
                    prefix=prefix,
                    fasta=fasta,
                    bin_size=100,
                    pca_components=1,
                    min_cohort_size=2,
                )
            )
            table = pq.read_table(parquet_path(prefix))
            validate_reference_table(table)
            model = decode_metadata(table.schema.metadata)["model"]
            if not isinstance(model, dict):
                self.fail("expected model metadata dict")
            self.assertTrue(model["flat"])
            self.assertEqual(model["branches"], [BRANCH_AUTOSOMAL])
            self.assertEqual(model["autosomal_contigs"], ["chr1", "chr2", "chrX"])
            self.assertEqual(model["sex_contigs"], [])
            self.assertEqual(
                set(table.column("contig").to_pylist()), {"chr1", "chr2", "chrX"}
            )
            self.assertFalse(any(table.column("masked").to_pylist()))
            self.assertTrue((Path(tmpdir) / "ref.ccnv.reference_qc.json").is_file())

    def test_flat_reference_lets_predict_run_without_control_samples(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            fasta = _write_tiny_fasta(
                root / "genome.fa",
                (("chr1", 250), ("chr2", 150)),
            )
            reference_prefix = root / "ref"
            run(
                ReferenceConfig(
                    prefix=reference_prefix,
                    fasta=fasta,
                    bin_size=100,
                    pca_components=1,
                    min_cohort_size=2,
                    qc_report=False,
                )
            )
            self.assertFalse((root / "ref.ccnv.reference_qc.json").is_file())
            sample = _sample_table(
                [200, 200, 50, 100, 50],
                contigs=["chr1", "chr1", "chr1", "chr2", "chr2"],
                starts=[0, 100, 200, 0, 100],
                ends=[100, 200, 250, 100, 150],
                contig_lengths={"chr1": 250, "chr2": 150},
                bin_size=100,
            )
            sample_path = _write_sample(root, "sample.ccnv", sample)
            outputs = predict(
                PredictConfig(
                    sample=sample_path,
                    reference=parquet_path(reference_prefix),
                    prefix=root / "prediction",
                    plot=False,
                    min_reference_bins=1,
                )
            )
            self.assertTrue(outputs.bins_bed.is_file())
            self.assertTrue(outputs.segments_bed.is_file())
            self.assertEqual(len(outputs.bins), 1)
            self.assertGreater(len(outputs.bins[0].contigs), 0)
            self.assertGreater(int(np.count_nonzero(~outputs.bins[0].masked)), 0)

    def test_cli_builds_flat_reference_from_fasta(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            fasta = _write_tiny_fasta(
                Path(tmpdir) / "genome.fa", (("chr1", 200), ("chr2", 200))
            )
            prefix = Path(tmpdir) / "ref"
            result = CliRunner().invoke(
                app,
                [
                    "reference",
                    "--fasta",
                    str(fasta),
                    "--prefix",
                    str(prefix),
                    "--bin-size",
                    "100",
                    "--min-cohort-size",
                    "2",
                    "--pca-components",
                    "1",
                ],
            )
            self.assertEqual(result.exit_code, 0, result.output)
            table = pq.read_table(parquet_path(prefix))
            model = decode_metadata(table.schema.metadata)["model"]
            if not isinstance(model, dict):
                self.fail("expected model metadata dict")
            self.assertTrue(model["flat"])
            self.assertEqual(table.num_rows, 4)

    def test_samples_and_fasta_together_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            fasta = _write_tiny_fasta(Path(tmpdir) / "genome.fa", (("chr1", 100),))
            with self.assertRaisesRegex(ReferenceError, "not both"):
                run(
                    ReferenceConfig(
                        entries=(SamplesheetEntry(filepath=Path("sample.ccnv")),),
                        prefix=Path(tmpdir) / "ref",
                        fasta=fasta,
                        bin_size=100,
                    )
                )

    def test_neither_samples_nor_fasta_is_rejected(self) -> None:
        with self.assertRaisesRegex(
            ReferenceError, "sample Parquet entries or a FASTA"
        ):
            run(ReferenceConfig(prefix=Path("ref")))

    def test_prenatal_mode_rejects_fasta(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            fasta = _write_tiny_fasta(Path(tmpdir) / "genome.fa", (("chr1", 100),))
            with self.assertRaisesRegex(
                ReferenceError,
                "Flat FASTA references are only supported in --mode germline; "
                "--mode prenatal requires a cohort --samplesheet.",
            ):
                run(
                    ReferenceConfig(
                        prefix=Path(tmpdir) / "ref",
                        fasta=fasta,
                        bin_size=100,
                        mode="prenatal",
                    )
                )

    def test_samplesheet_rejects_bool_ff_without_jsonschema(self) -> None:
        self.assertFalse(hasattr(samplesheet_mod, "jsonschema"))
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            write_sample_parquet(_sample_table([10, 12]), root / "s1.ccnv")
            bad = (
                "[]",
                '{"filepath": "s1.ccnv"}',
                '[{"filepath": "s1.ccnv", "x": 1}]',
                '[{"filepath": ""}]',
                '[{"filepath": "s1.ccnv", "sex": "X"}]',
                '[{"filepath": "s1.ccnv", "ff": -0.1}]',
                '[{"filepath": "s1.ccnv", "ff": 1.2}]',
                '[{"filepath": "s1.ccnv", "ff": true}]',
                '[{"filepath": "s1.ccnv", "ff": false}]',
            )
            for idx, payload in enumerate(bad):
                (root / f"bad_{idx}.json").write_text(payload, encoding="utf-8")
                with self.assertRaises(ReferenceError):
                    load_samplesheet(root / f"bad_{idx}.json")


if __name__ == "__main__":
    unittest.main()
