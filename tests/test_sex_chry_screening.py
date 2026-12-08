"""Regression tests for GRCh38 chrY usable-mask sex screening and missing-signal handling."""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np
from helpers import make_sample_table
from numpy.typing import NDArray

from ccnv.features.binning import compute_bin_exposure
from ccnv.features.cohort import Cohort
from ccnv.features.sex import (
    SexLabel,
    infer_germline_sex_2d,
    infer_single_sample_sex,
)
from ccnv.models import (
    BRANCH_AUTOSOMAL,
    BRANCH_FEMALE_SEX,
    BRANCH_MALE_SEX,
    ReferenceMetadata,
    SampleBuffers,
)


def _build_sex_cohort(
    *,
    contig_lengths: dict[str, int],
    bin_size: int,
    usable_y_interval: tuple[int, int],
    n_female: int = 10,
    n_male: int = 10,
    diploid_depth: float = 200.0,
    seed: int = 42,
) -> tuple[Cohort, NDArray[np.bool_], tuple[SexLabel, ...]]:
    rng = np.random.default_rng(seed)
    contigs_list: list[str] = []
    starts_list: list[int] = []
    ends_list: list[int] = []
    for cname, clen in contig_lengths.items():
        for start in range(0, clen, bin_size):
            contigs_list.append(cname)
            starts_list.append(start)
            ends_list.append(min(start + bin_size, clen))

    contigs_arr = np.asarray(contigs_list, dtype=object)
    starts_arr = np.asarray(starts_list, dtype=np.int64)
    ends_arr = np.asarray(ends_list, dtype=np.int64)
    n_bins = starts_arr.size
    n_samples = n_female + n_male

    is_auto = contigs_arr == "chr1"
    is_x = contigs_arr == "chrX"
    is_y = contigs_arr == "chrY"
    y_lo, y_hi = usable_y_interval
    is_y_usable = is_y & (starts_arr >= y_lo) & (ends_arr <= y_hi)

    usable = np.ones(n_bins, dtype=np.bool_)
    usable[is_y & ~is_y_usable] = False

    exposure = compute_bin_exposure(starts_arr, ends_arr, bin_size).astype(np.float64)
    labels: tuple[SexLabel, ...] = (
        *("female" for _ in range(n_female)),
        *("male" for _ in range(n_male)),
    )
    counts = np.zeros((n_bins, n_samples), dtype=np.float32)
    for idx, sex in enumerate(labels):
        scale = rng.uniform(0.9, 1.1)
        mu = np.zeros(n_bins, dtype=np.float64)
        mu[is_auto] = diploid_depth * scale * exposure[is_auto]
        mu[is_x] = (
            diploid_depth * scale * (1.0 if sex == "female" else 0.5) * exposure[is_x]
        )
        if sex == "male":
            mu[is_y_usable] = 0.5 * diploid_depth * scale * exposure[is_y_usable]
        counts[:, idx] = rng.poisson(mu).astype(np.float32)

    cohort = Cohort(
        counts=counts,
        contigs=tuple(contigs_list),
        starts=starts_arr,
        ends=ends_arr,
        contig_lengths=contig_lengths,
        bin_size=bin_size,
        paths=tuple(Path(f"sample_{i}.ccnv") for i in range(n_samples)),
    )
    return cohort, usable, labels


class TestSexChryScreening(unittest.TestCase):
    """Verify GRCh38 sparse usable MSY screening and missing sex-signal handling."""

    def test_grch38_chry_18pct_usable_msy_does_not_quarantine_males(self) -> None:
        contig_lengths = {
            "chr1": 60_000_000,
            "chrX": 156_040_895,
            "chrY": 57_227_415,
        }
        cohort, usable, expected_labels = _build_sex_cohort(
            contig_lengths=contig_lengths,
            bin_size=50_000,
            usable_y_interval=(14_000_000, 23_000_000),
        )

        labeled = infer_germline_sex_2d(
            cohort,
            usable,
            explicit_labels=expected_labels,
            min_group_size=3,
        )
        self.assertTrue(labeled.passed)
        self.assertEqual(labeled.labels, expected_labels)
        self.assertEqual(int(np.count_nonzero(labeled.quarantined_mask)), 0)

        unlabeled = infer_germline_sex_2d(
            cohort,
            usable,
            explicit_labels=None,
            min_group_size=3,
        )
        self.assertTrue(unlabeled.passed)
        self.assertEqual(unlabeled.reason, "separated_2d")
        self.assertEqual(unlabeled.labels, expected_labels)
        self.assertEqual(int(np.count_nonzero(unlabeled.quarantined_mask)), 0)
        self.assertIsNotNone(unlabeled.cutoff)

        male_sample = SampleBuffers.from_table(
            make_sample_table(
                cohort.counts[:, -1].astype(np.uint32).tolist(),
                contigs=list(cohort.contigs),
                starts=cohort.starts.tolist(),
                ends=cohort.ends.tolist(),
                contig_lengths=contig_lengths,
                bin_size=cohort.bin_size,
            )
        )
        ref_meta = ReferenceMetadata(
            bin_size=cohort.bin_size,
            contig_lengths=contig_lengths,
            branches=(BRANCH_AUTOSOMAL, BRANCH_FEMALE_SEX, BRANCH_MALE_SEX),
            sex_signal_contig="chrY",
            sex_cutoff=unlabeled.cutoff,
        )
        inferred_single = infer_single_sample_sex(
            male_sample,
            ref_meta,
            sex=None,
            unmasked_sample_bins=usable,
        )
        self.assertEqual(inferred_single, "male")

    def test_small_synthetic_chry_below_2mb_still_uses_5pct_floor(self) -> None:
        contig_lengths = {
            "chr1": 400_000,
            "chrX": 400_000,
            "chrY": 200_000,
        }
        cohort, usable, expected_labels = _build_sex_cohort(
            contig_lengths=contig_lengths,
            bin_size=10_000,
            usable_y_interval=(40_000, 60_000),
        )

        unlabeled = infer_germline_sex_2d(
            cohort,
            usable,
            explicit_labels=None,
            min_group_size=3,
        )
        self.assertTrue(unlabeled.passed)
        self.assertEqual(unlabeled.reason, "separated_2d")
        self.assertEqual(unlabeled.labels, expected_labels)
        self.assertEqual(int(np.count_nonzero(unlabeled.quarantined_mask)), 0)

    def test_infer_single_sample_sex_returns_none_when_signal_contig_absent(
        self,
    ) -> None:
        sample_lens = {"chr1": 200_000, "chrX": 200_000}
        sample = SampleBuffers.from_table(
            make_sample_table(
                [120, 110, 60, 55],
                contigs=["chr1", "chr1", "chrX", "chrX"],
                starts=[0, 100_000, 0, 100_000],
                ends=[100_000, 200_000, 100_000, 200_000],
                contig_lengths=sample_lens,
                bin_size=100_000,
            )
        )
        ref_meta = ReferenceMetadata(
            bin_size=100_000,
            contig_lengths={"chr1": 200_000, "chrX": 200_000, "chrY": 200_000},
            branches=(BRANCH_AUTOSOMAL, BRANCH_FEMALE_SEX, BRANCH_MALE_SEX),
            sex_signal_contig="chrY",
            sex_cutoff=0.005,
        )
        with self.assertLogs("ccnv.features.sex", level="WARNING") as logs:
            inferred = infer_single_sample_sex(sample, ref_meta, sex=None)
        self.assertIsNone(inferred)
        self.assertTrue(any("chrY" in line for line in logs.output))


if __name__ == "__main__":
    unittest.main()
