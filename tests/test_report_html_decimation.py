"""Unit tests for HTML report M4 bin decimation and infinite Z-score preservation."""

from __future__ import annotations

import base64
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np
from helpers import extract_plot_payload, make_bin_result

from ccnv.report.html import decimate_bins_m4, render_genome_plot


class TestReportHtmlDecimation(unittest.TestCase):
    def test_decimate_bins_m4_preserves_infinite_zscores_without_overflow_warning(
        self,
    ) -> None:
        n_bins = 1_000
        starts = np.arange(n_bins, dtype=np.int64) * 5_000
        ends = starts + 5_000
        x = 0.5 * (starts.astype(np.float64) + ends.astype(np.float64))
        y = (0.25 * np.sin(np.arange(n_bins, dtype=np.float64) * 0.7)).astype(
            np.float32
        )
        pos_inf_idx = 333
        neg_inf_idx = 667
        nan_idx = 500
        y[pos_inf_idx] = np.float32(0.0)
        y[neg_inf_idx] = np.float32(0.0)

        z = np.zeros(n_bins, dtype=np.float32)
        z[pos_inf_idx] = np.float32(np.inf)
        z[neg_inf_idx] = np.float32(-np.inf)
        z[nan_idx] = np.float32(np.nan)

        with warnings.catch_warnings(record=True) as dec_warnings:
            warnings.simplefilter("always")
            keep = decimate_bins_m4(x, y, z, max_points=100, z_preserve=3.0)

        self.assertEqual(dec_warnings, [])
        self.assertEqual(keep.dtype, np.int32)
        self.assertLessEqual(keep.size, 100)
        self.assertTrue(bool(np.all(keep[1:] > keep[:-1])))
        self.assertIn(pos_inf_idx, keep.tolist())
        self.assertIn(neg_inf_idx, keep.tolist())

        x_small = np.arange(9, dtype=np.float64)
        y_small = np.array(
            [-1.0, 0.0, 1.0, -1.0, 0.0, 0.0, 1.0, -1.0, 1.0], dtype=np.float32
        )
        z_small = np.zeros(9, dtype=np.float32)
        z_small[4] = np.float32(5.0)
        z_small[5] = np.float32(-np.inf)
        keep_small = decimate_bins_m4(
            x_small, y_small, z_small, max_points=8, z_preserve=3.0
        )
        self.assertIn(5, keep_small.tolist())

        z_f64 = np.zeros(n_bins, dtype=np.float64)
        z_f64[pos_inf_idx] = np.inf
        z_f64[neg_inf_idx] = -np.inf
        z_f64[nan_idx] = np.nan
        bins = (
            make_bin_result(
                "autosomal",
                ("chr1",) * n_bins,
                starts,
                ends,
                y.astype(np.float64),
                z_f64,
            ),
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            html_path = Path(tmpdir) / "inf_z_plot.html"
            with warnings.catch_warnings(record=True) as plot_warnings:
                warnings.simplefilter("always")
                render_genome_plot(
                    html_path,
                    bins,
                    (),
                    {"chr1": int(ends[-1])},
                    max_plot_bins=100,
                    z_threshold=3.0,
                )
            payload = extract_plot_payload(html_path.read_text(encoding="utf-8"))

        self.assertEqual(
            [str(w.message) for w in plot_warnings],
            [],
        )
        bins_payload = payload["bins"]
        if not isinstance(bins_payload, dict):
            self.fail("Expected bins dict in HTML payload")
        kept_starts = np.frombuffer(
            base64.b64decode(str(bins_payload["s"])), dtype="<u4"
        ).tolist()
        kept_z = np.frombuffer(
            base64.b64decode(str(bins_payload["z"])), dtype="<f4"
        ).tolist()
        start_to_z = dict(zip(kept_starts, kept_z, strict=True))
        self.assertIn(int(starts[pos_inf_idx]), start_to_z)
        self.assertIn(int(starts[neg_inf_idx]), start_to_z)
        self.assertEqual(start_to_z[int(starts[pos_inf_idx])], 1e6)
        self.assertEqual(start_to_z[int(starts[neg_inf_idx])], -1e6)


if __name__ == "__main__":
    unittest.main()
