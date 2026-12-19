"""Regression tests for Commit 6 performance and memory optimizations."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from helpers import make_reference_table

import ccnv.models as M
import ccnv.qc.reference as qc_ref
from ccnv.features.cohort import Cohort
from ccnv.predict import PredictionInput, _normalize_branches_once
from ccnv.reference import build_reference_table


class TestAuditRemediationPerf(unittest.TestCase):
    def test_run_reference_qc_computes_auto_donors_once_and_matches_signal_contig(
        self,
    ) -> None:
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
        masked = [False] * (n_auto + 2) + [False, False, False, True]
        n = len(branches)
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
            masked=masked,
            sample_count=6,
            model={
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
            },
        )
        orig_donor_counts = qc_ref._autosomal_prototype_donor_counts
        with patch.object(
            qc_ref,
            "_autosomal_prototype_donor_counts",
            wraps=orig_donor_counts,
        ) as spy_donors:
            out = qc_ref.run_reference_qc_on_table(
                tbl, write_json=False, emit_stderr=False
            )
        self.assertEqual(spy_donors.call_count, 1)
        branches_data = out.data["branches"]
        assert isinstance(branches_data, dict)
        male_data = branches_data[M.BRANCH_MALE_SEX]
        assert isinstance(male_data, dict)
        sig = male_data["signal_contig_metrics"]
        assert isinstance(sig, dict)
        self.assertEqual(sig["n_bins"], 2)
        self.assertEqual(sig["n_valid"], 1)
        self.assertEqual(sig["n_usable"], 1)
        self.assertAlmostEqual(float(sig["unmasked_pct"]), 50.0)
        self.assertAlmostEqual(float(sig["usable_pct"]), 100.0)

    def test_build_reference_table_unions_fasta_n_mask_unless_same_source(
        self,
    ) -> None:
        n_bins = 20
        n_samples = 5
        counts = np.full((n_bins, n_samples), 100.0, dtype=np.float32)
        contigs = tuple(["chr1"] * 10 + ["chr2"] * 10)
        starts = np.asarray([i * 5_000 for i in range(10)] * 2, dtype=np.int64)
        ends = starts + 5_000
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            gc_ccnv = root / "ref.gc.ccnv"
            fasta = root / "ref.fa"
            for p in (gc_ccnv, fasta):
                p.write_text("", encoding="utf-8")
            cohort = Cohort(
                counts=counts,
                contigs=contigs,
                starts=starts,
                ends=ends,
                contig_lengths={"chr1": 50_000, "chr2": 50_000},
                bin_size=5_000,
                paths=tuple(root / f"s{i}.ccnv" for i in range(n_samples)),
            )

            def _fake_gc_same(_path: Path, *_args: object):
                gc = np.full(n_bins, 0.42, dtype=np.float64)
                n_mask = np.zeros(n_bins, dtype=np.bool_)
                gc_q = np.full((n_bins, M.NUM_GC_QUANTILES), 0.125, dtype=np.float32)
                return gc, n_mask, gc_q

            with patch(
                "ccnv.reference.load_gc_track", side_effect=_fake_gc_same
            ) as mock_same:
                build_reference_table(
                    cohort,
                    M.ReferenceConfig(
                        prefix=root / "out_same",
                        bin_size=5_000,
                        min_cohort_size=5,
                        gc=fasta,
                        fasta=fasta,
                        qc_report=False,
                    ),
                )
            self.assertEqual([c.args[0] for c in mock_same.call_args_list], [fasta])

            def _fake_gc_distinct(path: Path, *_args: object):
                gc = np.full(n_bins, 0.42, dtype=np.float64)
                n_mask = np.zeros(n_bins, dtype=np.bool_)
                if path == fasta:
                    n_mask[0] = True
                    return gc, n_mask, None
                gc_q = np.full((n_bins, M.NUM_GC_QUANTILES), 0.125, dtype=np.float32)
                return gc, n_mask, gc_q

            with patch(
                "ccnv.reference.load_gc_track", side_effect=_fake_gc_distinct
            ) as mock_distinct:
                tbl = build_reference_table(
                    cohort,
                    M.ReferenceConfig(
                        prefix=root / "out_distinct",
                        bin_size=5_000,
                        min_cohort_size=5,
                        gc=gc_ccnv,
                        fasta=fasta,
                        qc_report=False,
                    ),
                )
            self.assertEqual(
                [c.args[0] for c in mock_distinct.call_args_list], [gc_ccnv, fasta]
            )
            self.assertTrue(bool(tbl.column("masked").to_pylist()[0]))

    def test_normalize_branches_once_builds_and_releases_one_model_at_a_time(
        self,
    ) -> None:
        import gc
        import weakref

        live_models: list[weakref.ref[object]] = []
        peak_live = 0

        class _DummyModel:
            def __init__(self, branch: str) -> None:
                self.branch = branch

        def _fake_build(_inputs: object, branch: str) -> _DummyModel:
            gc.collect()
            model = _DummyModel(branch)
            live_models.append(weakref.ref(model))
            return model

        def _fake_normalize(
            model: _DummyModel,
            _config: object,
            *,
            return_anchor: bool = False,
            **_kwargs: object,
        ):
            nonlocal peak_live
            gc.collect()
            alive = sum(1 for r in live_models if r() is not None)
            peak_live = max(peak_live, alive)
            res = M.BinResult(
                branch=model.branch,
                contigs=("chr1",),
                starts=np.asarray([0], dtype=np.int64),
                ends=np.asarray([100], dtype=np.int64),
                ratios=np.asarray([0.0], dtype=np.float64),
                zscores=np.asarray([0.0], dtype=np.float64),
                weights=np.asarray([1.0], dtype=np.float64),
                reference_sizes=np.asarray([1], dtype=np.int64),
                masked=np.asarray([False], dtype=np.bool_),
                counts=np.asarray([10.0], dtype=np.float64),
                expected_counts=np.asarray([10.0], dtype=np.float64),
            )
            return (res, None) if return_anchor else res

        tbl = make_reference_table(
            branches=[M.BRANCH_AUTOSOMAL, M.BRANCH_FEMALE_SEX],
            contigs=["chr1", "chrX"],
            starts=[0, 0],
            ends=[100, 100],
            contig_lengths={"chr1": 100, "chrX": 100},
            pca_loadings=[[0.0], [0.0]],
        )
        dummy_inputs = PredictionInput(
            sample=M.SampleBuffers(
                meta=M.SampleMetadata(
                    bin_size=100,
                    contig_order=("chr1", "chrX"),
                    contig_lengths={"chr1": 100, "chrX": 100},
                    qc={"paired_end": False},
                    filters={"min_mapq": 1, "require_proper_pair": False},
                ),
                count=np.asarray([10, 10], dtype=np.uint32),
                paired_count=np.asarray([0, 0], dtype=np.uint32),
                frag_len_sum=np.asarray([0, 0], dtype=np.uint64),
                short_frag_count=np.asarray([0, 0], dtype=np.uint32),
                endpoint_count=np.asarray([10, 10], dtype=np.uint32),
                mapq_sum=np.asarray([600, 600], dtype=np.uint32),
                frag_gc_sum=np.asarray([4.0, 4.0], dtype=np.float32),
            ),
            reference=tbl,
            contig_lengths={"chr1": 100, "chrX": 100},
            sex="female",
            branches=[M.BRANCH_FEMALE_SEX, M.BRANCH_AUTOSOMAL],
        )
        cfg = M.PredictConfig(
            sample=Path("s.ccnv"), reference=Path("r.ccnv"), prefix=Path("out")
        )
        with (
            patch("ccnv.predict.build_branch_model", new=_fake_build),
            patch("ccnv.predict.normalize_branch", new=_fake_normalize),
        ):
            results = _normalize_branches_once(dummy_inputs, cfg)
        self.assertEqual(
            [r.branch for r in results], [M.BRANCH_FEMALE_SEX, M.BRANCH_AUTOSOMAL]
        )
        self.assertEqual(peak_live, 1)


if __name__ == "__main__":
    unittest.main()
