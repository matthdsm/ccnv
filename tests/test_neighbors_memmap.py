"""Unit tests for dispersion memmap layout, exception handle cleanup, and multithreaded parity."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import TracebackType
from unittest.mock import patch

import numpy as np
from numpy.typing import NDArray

import ccnv.models as models_mod
import ccnv.stats.neighbors as neighbors_mod
from ccnv.stats.neighbors import (
    build_whitened_subspace_features,
    calibrate_prototype_dispersion,
    fit_prototype_graph,
)
from ccnv.stats.pca import fit_whitened_pca, reconstruct_whitened_pca_expected


def _build_dispersion_fixture(
    *,
    n_contigs: int = 4,
    bins_per_contig: int = 60,
    n_samples: int = 16,
    seed: int = 123,
) -> tuple[
    NDArray[np.float32],
    NDArray[np.float32],
    NDArray[np.int64],
    NDArray[np.bool_],
    NDArray[np.uint16],
    NDArray[np.float16],
    int,
    NDArray[np.float32],
]:
    rng = np.random.default_rng(seed)
    n_bins = n_contigs * bins_per_contig
    contigs = np.repeat(np.arange(n_contigs, dtype=np.int64), bins_per_contig)
    usable = np.ones(n_bins, dtype=np.bool_)
    usable[::23] = False
    u_count = int(np.count_nonzero(usable))

    grid = np.linspace(0.0, 3.0 * np.pi, n_bins)
    base_rate = 45.0 * np.exp(0.25 * np.sin(grid))
    sf = rng.uniform(0.85, 1.20, size=n_samples)
    expected_in = np.asfortranarray(
        (base_rate[:, np.newaxis] * sf[np.newaxis, :]).astype(np.float32)
    )
    wave = np.outer(np.cos(grid), rng.normal(0.0, 0.18, size=n_samples))
    bio_noise = rng.normal(0.0, 0.06, size=(n_bins, n_samples))
    lam_true = np.maximum(
        expected_in.astype(np.float64) * np.exp(wave + bio_noise), 0.2
    )
    counts = np.asfortranarray(rng.poisson(lam_true).astype(np.float32))

    pca_res = fit_whitened_pca(counts, expected_in, usable, max_components=4)
    cov = np.column_stack((np.sin(grid[usable]), np.cos(grid[usable]))).astype(
        np.float64
    )
    cov = (cov - np.mean(cov, axis=0)) / np.std(cov, axis=0)
    feats = build_whitened_subspace_features(
        pca_res.loadings,
        pca_res.singular_values,
        pca_res.mp_sigma,
        covariate_mat=cov,
        fallback_rate=pca_res.mean_rate[usable],
    )
    self_check = int(feats.shape[0])
    if self_check != u_count:
        raise AssertionError(f"Expected {u_count} usable rows, got {self_check}")
    proto_ids, proto_weights, _ = fit_prototype_graph(feats, max_prototypes=32, top_r=4)
    recon = np.asfortranarray(
        reconstruct_whitened_pca_expected(expected_in.copy(order="F"), usable, pca_res)
    )
    kappa = rng.uniform(0.95, 1.35, size=n_bins).astype(np.float32)
    return (
        counts,
        recon,
        contigs,
        usable,
        proto_ids,
        proto_weights,
        int(pca_res.loadings.shape[0]),
        kappa,
    )


class TestNeighborsMemmap(unittest.TestCase):
    def test_calibrate_prototype_dispersion_uses_fortran_memmap_and_closes_on_exception(
        self,
    ) -> None:
        (
            counts,
            recon,
            contigs,
            usable,
            proto_ids,
            proto_weights,
            pca_rank,
            kappa,
        ) = _build_dispersion_fixture(
            n_contigs=2, bins_per_contig=20, n_samples=6, seed=77
        )

        created_memmaps: list[np.memmap] = []
        closed_before_tmpdir_exit: list[bool] = []
        orig_memmap = np.memmap
        orig_tmpdir_exit = tempfile.TemporaryDirectory.__exit__
        orig_loco = neighbors_mod.evaluate_loco_prototype_baseline
        calls = 0

        def tracking_memmap(*args: object, **kwargs: object) -> np.memmap:
            mm = orig_memmap(*args, **kwargs)
            created_memmaps.append(mm)
            return mm

        def failing_loco(
            values: NDArray[np.floating],
            contig_ids: NDArray[np.integer],
            p_ids: NDArray[np.uint16],
            p_weights: NDArray[np.floating],
        ) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
            nonlocal calls
            calls += 1
            if calls == 2:
                raise RuntimeError("injected loco failure")
            return orig_loco(values, contig_ids, p_ids, p_weights)

        with tempfile.TemporaryDirectory() as outer_tmp:
            scratch = Path(outer_tmp) / "scratch"

            def spy_tmpdir_exit(
                td_self: tempfile.TemporaryDirectory[str],
                exc_type: type[BaseException] | None,
                exc_val: BaseException | None,
                exc_tb: TracebackType | None,
            ) -> None:
                if Path(td_self.name).parent == scratch:
                    closed_before_tmpdir_exit.extend(
                        bool(mm._mmap.closed) for mm in created_memmaps
                    )
                orig_tmpdir_exit(td_self, exc_type, exc_val, exc_tb)

            with (
                patch("ccnv.stats.neighbors.np.memmap", side_effect=tracking_memmap),
                patch.object(
                    tempfile.TemporaryDirectory,
                    "__exit__",
                    autospec=True,
                    side_effect=spy_tmpdir_exit,
                ),
                patch.object(
                    neighbors_mod,
                    "evaluate_loco_prototype_baseline",
                    side_effect=failing_loco,
                ),
                self.assertRaisesRegex(RuntimeError, "injected loco failure"),
            ):
                calibrate_prototype_dispersion(
                    counts,
                    recon,
                    contigs,
                    usable,
                    proto_ids,
                    proto_weights,
                    pca_rank=pca_rank,
                    kappa_frag=kappa,
                    max_batch_memory_mb=0,
                    scratch_dir=scratch,
                )

            self.assertEqual(len(created_memmaps), 2)
            for mm in created_memmaps:
                self.assertTrue(mm.flags.f_contiguous)
                self.assertTrue(bool(np.isfortran(mm)))
                self.assertTrue(bool(mm._mmap.closed))
            self.assertEqual(closed_before_tmpdir_exit, [True, True])
            self.assertEqual(list(scratch.glob(".ccnv_disp_*")), [])

    def test_calibrate_prototype_dispersion_multithreaded_matches_single_thread_deterministically(
        self,
    ) -> None:
        (
            counts,
            recon,
            contigs,
            usable,
            proto_ids,
            proto_weights,
            pca_rank,
            kappa,
        ) = _build_dispersion_fixture(
            n_contigs=4, bins_per_contig=60, n_samples=16, seed=2026
        )
        counts_mod = counts.copy(order="F")
        counts_mod[5, 3] = np.nan
        counts_mod[17, 11] = 0.0

        with tempfile.TemporaryDirectory() as tmpdir:
            scratch = Path(tmpdir)
            null_1, disp_1, _, _ = calibrate_prototype_dispersion(
                counts_mod,
                recon,
                contigs,
                usable,
                proto_ids,
                proto_weights,
                pca_rank=pca_rank,
                kappa_frag=kappa,
                max_batch_memory_mb=0,
                scratch_dir=scratch,
                threads=1,
            )
            null_4, disp_4, _, _ = calibrate_prototype_dispersion(
                counts_mod,
                recon,
                contigs,
                usable,
                proto_ids,
                proto_weights,
                pca_rank=pca_rank,
                kappa_frag=kappa,
                max_batch_memory_mb=0,
                scratch_dir=scratch,
                threads=4,
            )
            null_ram, disp_ram, _, _ = calibrate_prototype_dispersion(
                counts_mod,
                recon,
                contigs,
                usable,
                proto_ids,
                proto_weights,
                pca_rank=pca_rank,
                kappa_frag=kappa,
                max_batch_memory_mb=256,
                threads=4,
            )

        np.testing.assert_allclose(null_1, null_4, atol=1e-6, rtol=0.0)
        np.testing.assert_allclose(disp_1, disp_4, atol=1e-6, rtol=0.0)
        np.testing.assert_allclose(null_1, null_ram, atol=1e-6, rtol=0.0)
        np.testing.assert_allclose(disp_1, disp_ram, atol=1e-6, rtol=0.0)

    def test_alloc_f32_matrix_and_close_memmap_close_mmap_and_file_handle(self) -> None:
        alloc_fn = models_mod.alloc_f32_matrix
        close_fn = models_mod.close_memmap
        opened_handles: list[object] = []
        orig_tmpfile = tempfile.TemporaryFile

        def spy_tmpfile(*args: object, **kwargs: object) -> object:
            fh = orig_tmpfile(*args, **kwargs)
            opened_handles.append(fh)
            return fh

        with tempfile.TemporaryDirectory() as tmpdir:
            with patch("tempfile.TemporaryFile", side_effect=spy_tmpfile):
                arr = alloc_fn(
                    32,
                    4,
                    0,
                    scratch_dir=Path(tmpdir),
                    order="F",
                    zero_init=True,
                )
            self.assertIsInstance(arr, np.memmap)
            self.assertTrue(arr.flags.f_contiguous)
            np.testing.assert_array_equal(arr, 0.0)
            self.assertEqual(len(opened_handles), 1)
            fh = opened_handles[0]
            self.assertFalse(bool(getattr(fh, "closed", True)))
            close_fn(arr)
            self.assertTrue(bool(arr._mmap.closed))
            self.assertTrue(bool(getattr(fh, "closed", False)))
            close_fn(arr)


if __name__ == "__main__":
    unittest.main()
