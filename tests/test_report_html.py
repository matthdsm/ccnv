"""Unit tests for ccnv.report.html interactive Plotly genome viewer."""

from __future__ import annotations

import base64
import gzip
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
from helpers import (
    extract_plot_payload as _extract_payload,
)
from helpers import (
    make_bin_result,
    make_reference_table,
    run_viewer_in_node,
    write_synthetic_reference,
    write_synthetic_sample,
)

from ccnv.io.tracks import load_cytobands_track
from ccnv.models import (
    BRANCH_AUTOSOMAL,
    BRANCH_FEMALE_SEX,
    BRANCH_MALE_SEX,
    Cytoband,
    PredictConfig,
    PredictError,
)
from ccnv.models.results import (
    FetalFractionResult,
    SCAResult,
    SegmentResult,
    TwinResult,
)
from ccnv.predict import run as run_predict
from ccnv.report import (
    PLOTLY_BUNDLE_RESOURCE,
    PLOTLY_VERSION,
    decimate_bins_m4,
)
from ccnv.report.html import (
    encode_b64,
    render_genome_plot,
)


class TestHtmlReport(unittest.TestCase):
    def test_encode_b64(self) -> None:
        arr = np.array([1, 2, 3], dtype="<i4")
        encoded = encode_b64(arr)
        decoded = np.frombuffer(base64.b64decode(encoded), dtype="<i4")
        np.testing.assert_array_equal(arr, decoded)

    def test_render_genome_plot(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            html_path = Path(tmpdir) / "test_plot.html"
            bins = (
                make_bin_result(
                    "autosomal",
                    ("chr1", "chr1"),
                    [0, 100],
                    [100, 200],
                    [0.0, 0.5],
                    [0.0, 3.2],
                    ref_size=10,
                ),
            )
            segs = (SegmentResult("chr1", 0, 200, 0.25, 1.6, 1.0, 2, "gain"),)
            contig_lengths = {"chr1": 1000}
            render_genome_plot(
                html_path,
                bins,
                segs,
                contig_lengths,
                sample_name="TEST_SAMPLE",
            )
            self.assertTrue(html_path.is_file())
            content = html_path.read_text(encoding="utf-8")
            self.assertIn("TEST_SAMPLE", content)
            self.assertIn('id="plotly-bundle-gz"', content)
            self.assertNotIn("cdn.plot.ly", content)
            self.assertEqual(
                PLOTLY_BUNDLE_RESOURCE, f"plotly-gl2d-{PLOTLY_VERSION}.min.js.gz"
            )
            payload = _extract_payload(content)
            self.assertEqual(payload["sample"], "TEST_SAMPLE")
            self.assertEqual(payload["contigs"], ["chr1"])
            self.assertEqual(payload["r_thresh"], 0.0)
            self.assertEqual(payload["segment_calls"], ["gain"])

    def test_render_genome_plot_html_and_binary_payload(self) -> None:
        contig_lengths = {"chr1": 100_000, "chr2": 80_000, "chr3": 60_000}
        bins = (
            make_bin_result(
                "autosomal",
                ("chr1", "chr1", "chr2", "chr3"),
                [0, 50_000, 0, 0],
                [50_000, 100_000, 80_000, 60_000],
                [3.5, 0.0, -0.6, 0.1],
                [3.0, 0.0, -3.5, 0.5],
                ref_size=10,
                masked=[False, True, False, False],
            ),
        )
        segments = (
            SegmentResult("chr1", 0, 50_000, 3.5, 3.0, 1.0, 1, "gain"),
            SegmentResult("chr2", 0, 80_000, -0.6, -3.5, 1.0, 1, "loss"),
            SegmentResult("chr3", 0, 60_000, 0.1, 0.5, 1.0, 1, None),
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            html_path = Path(tmpdir) / "test_plot.html"
            render_genome_plot(
                html_path,
                bins,
                segments,
                contig_lengths,
                z_threshold=3.0,
                ratio_threshold=0.25,
                sample_name="sample_alpha",
            )
            self.assertTrue(html_path.is_file())
            content = html_path.read_text(encoding="utf-8")

        for token in (
            'id="plotly-bundle-gz"',
            'id="coord-input"',
            'id="z-input"',
            'id="r-input"',
            'id="ymin-input"',
            'id="ymax-input"',
            'id="y-reset-btn"',
            "Plotly.newPlot",
            "scattergl",
            "const DEFAULT_Y_MIN = -2.5;",
            "const DEFAULT_Y_MAX = 2.5;",
            "fixedrange: true",
        ):
            self.assertIn(token, content)
        self.assertNotIn("cdn.plot.ly", content)

        payload = _extract_payload(content)
        self.assertEqual(payload["sample"], "sample_alpha")
        self.assertEqual(payload["contigs"], ["chr1", "chr2", "chr3"])
        self.assertEqual(payload["lengths"], [100_000, 80_000, 60_000])
        self.assertEqual(payload["z_thresh"], 3.0)
        self.assertEqual(payload["r_thresh"], 0.25)
        self.assertEqual(payload["n_bins"], 3)

        bins_dict = payload["bins"]
        if not isinstance(bins_dict, dict):
            self.fail("Expected payload['bins'] to be a dict")
        c_arr = np.frombuffer(base64.b64decode(bins_dict["c"]), dtype="<u2")
        s_arr = np.frombuffer(base64.b64decode(bins_dict["s"]), dtype="<i4")
        e_arr = np.frombuffer(base64.b64decode(bins_dict["e"]), dtype="<i4")
        r_arr = np.frombuffer(base64.b64decode(bins_dict["r"]), dtype="<f4")
        z_arr = np.frombuffer(base64.b64decode(bins_dict["z"]), dtype="<f4")
        np.testing.assert_array_equal(c_arr, [0, 1, 2])
        np.testing.assert_array_equal(s_arr, [0, 0, 0])
        np.testing.assert_array_equal(e_arr, [50_000, 80_000, 60_000])
        np.testing.assert_allclose(r_arr, [3.5, -0.6, 0.1], rtol=1e-5)
        np.testing.assert_allclose(z_arr, [3.0, -3.5, 0.5], rtol=1e-5)

        self.assertEqual(
            payload["segments"],
            [
                [0, 0, 50_000, 3.5, 3.0, 1],
                [1, 0, 80_000, -0.6, -3.5, 1],
                [2, 0, 60_000, 0.1, 0.5, 1],
            ],
        )
        self.assertEqual(payload["segment_calls"], ["gain", "loss", None])
        self.assertEqual(payload["cytobands"], [])

    def test_cytobands_parsing_and_plot_embedding(self) -> None:
        contig_lengths = {"1": 100_000, "chr2": 80_000}
        cyto_lines = (
            "#chrom\tchromStart\tchromEnd\tname\tgieStain\n"
            "chr1\t0\t40000\tp36.33\tgneg\n"
            "chr1\t40000\t120000\tp36.32\tacen\n"
            "2\t0\t80000\tq11.1\tgpos75\n"
            "chrUn_1\t0\t1000\tp1\tgneg\n"
        )
        bins = (
            make_bin_result(
                "autosomal", ("1", "chr2"), [0, 0], [100_000, 80_000], 0.0, 0.0
            ),
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            cyto_gz = root / "cytoBand.txt.gz"
            with gzip.open(cyto_gz, "wt", encoding="utf-8") as handle:
                handle.write(cyto_lines)

            parsed = load_cytobands_track(cyto_gz, contig_lengths)
            self.assertEqual(len(parsed), 3)
            self.assertEqual(
                (parsed[0].contig, parsed[0].start, parsed[0].end), ("1", 0, 40_000)
            )
            self.assertEqual(
                (parsed[1].contig, parsed[1].start, parsed[1].end, parsed[1].stain),
                ("1", 40_000, 100_000, "acen"),
            )
            self.assertEqual((parsed[2].contig, parsed[2].name), ("chr2", "q11.1"))

            html_path = root / "cyto_plot.html"
            render_genome_plot(html_path, bins, (), contig_lengths, cytobands=parsed)
            payload = _extract_payload(html_path.read_text(encoding="utf-8"))

        self.assertEqual(payload["r_thresh"], 0.0)
        self.assertEqual(
            payload["cytobands"],
            [
                [0, 0, 40_000, "p36.33", "gneg"],
                [0, 40_000, 100_000, "p36.32", "acen"],
                [1, 0, 80_000, "q11.1", "gpos75"],
            ],
        )

    def test_render_genome_plot_with_prenatal_badge_and_discordant_traces(self) -> None:
        contig_lengths = {"chr1": 200_000}
        bins = (make_bin_result("autosomal", ("chr1",), [0], [200_000], 0.0, 0.0),)
        segments = (
            SegmentResult(
                "chr1",
                0,
                200_000,
                0.01,
                3.5,
                1.0,
                1,
                "gain",
                expected_ratio=0.084,
                implied_ff=0.014,
                discordant=True,
                discordance_reason="SUB_FETAL_RATIO",
            ),
        )
        sca = SCAResult("XY", False, 0.98, -0.2)
        prenatal = FetalFractionResult(
            "M",
            0.10,
            "FFY",
            0.10,
            0.095,
            0.102,
            0.95,
            0.005,
            0.004,
            sca,
            effective_ff=0.14,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            html_path = Path(tmpdir) / "prenatal_plot.html"
            render_genome_plot(
                html_path, bins, segments, contig_lengths, prenatal_result=prenatal
            )
            content = html_path.read_text(encoding="utf-8")

        for token in ('id="prenatal-badge"', "Segments (Discordant)", "#9333ea"):
            self.assertIn(token, content)
        payload = _extract_payload(content)
        self.assertEqual(
            (payload["r_thresh"], payload["segment_calls"]), (0.0, ["gain"])
        )
        prenatal_dict = payload["prenatal"]
        if not isinstance(prenatal_dict, dict):
            self.fail("Expected payload['prenatal'] to be a dict")
        self.assertEqual(
            (
                prenatal_dict["fetal_sex"],
                prenatal_dict["active_ff"],
                prenatal_dict["effective_ff"],
            ),
            ("M", 0.10, 0.14),
        )
        seg_rows = payload["segments"]
        if not isinstance(seg_rows, list):
            self.fail("Expected payload['segments'] to be a list")
        self.assertEqual(
            (len(seg_rows[0]), seg_rows[0][6], seg_rows[0][9]),
            (13, True, "SUB_FETAL_RATIO"),
        )
        self.assertEqual(prenatal_dict["gestation"], "singleton")
        self.assertIsNone(prenatal_dict["fetal_sexes"])
        self.assertIsNone(prenatal_dict["twin"])

    def test_render_genome_plot_with_prenatal_twin_metadata_and_banner(self) -> None:
        contig_lengths = {"chr1": 200_000}
        bins = (make_bin_result("autosomal", ("chr1",), [0], [200_000], 0.0, 0.0),)
        sca = SCAResult("XY", False, 0.99, -6.5)
        twin = TwinResult(
            call="FM",
            fetal_sexes=("F", "M"),
            is_twin=True,
            twin_probability=0.92,
            confidence=0.9718,
            posteriors={"FF": 0.0001, "FM": 0.9718, "MM": 0.0281},
            male_ff=0.143,
            female_ff=0.075,
        )
        prenatal = FetalFractionResult(
            "M",
            0.218,
            "FF_SIZE",
            0.143,
            0.15,
            0.101,
            0.81,
            0.00023,
            0.000043,
            sca,
            twin=twin,
            gestation="twin",
            fetal_sexes=("F", "M"),
            male_ff=0.143,
            female_ff=0.075,
            twin_confidence=0.9718,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            html_path = Path(tmpdir) / "twin_plot.html"
            render_genome_plot(
                html_path, bins, (), contig_lengths, prenatal_result=prenatal
            )
            content = html_path.read_text(encoding="utf-8")

        node_out = run_viewer_in_node(self, content)
        self.assertEqual(node_out["badgeDisplay"], "inline-flex")
        badge_html = str(node_out["badgeHtml"])
        self.assertIn("Twins (F/M)", badge_html)
        self.assertIn("<strong>Twin FF (M/F):</strong> 14.3% / 7.5%", badge_html)
        payload = _extract_payload(content)
        p_dict = payload["prenatal"]
        if not isinstance(p_dict, dict):
            self.fail("Expected payload['prenatal'] to be a dict")
        self.assertEqual(p_dict["gestation"], "twin")
        self.assertEqual(p_dict["fetal_sexes"], ["F", "M"])
        self.assertEqual(p_dict["male_ff"], 0.143)
        self.assertEqual(p_dict["female_ff"], 0.075)
        self.assertEqual(p_dict["twin_confidence"], 0.9718)
        self.assertEqual(
            p_dict["twin"],
            {
                "call": "FM",
                "fetal_sexes": ["F", "M"],
                "is_twin": True,
                "twin_probability": 0.92,
                "confidence": 0.9718,
                "posteriors": {"FF": 0.0001, "FM": 0.9718, "MM": 0.0281},
                "male_ff": 0.143,
                "female_ff": 0.075,
            },
        )

    def test_render_genome_plot_natural_chrom_sort_order(self) -> None:
        contig_lengths = {c: 50_000 for c in ("chr10", "chr2", "chr1", "chrY", "chrX")}
        bins = (
            make_bin_result(
                "autosomal",
                ("chr10", "chr2", "chr1", "chrY", "chrX"),
                [0] * 5,
                [50_000] * 5,
                0.0,
                0.0,
            ),
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            html_path = Path(tmpdir) / "natural_plot.html"
            render_genome_plot(html_path, bins, (), contig_lengths)
            payload = _extract_payload(html_path.read_text(encoding="utf-8"))

        self.assertEqual(payload["contigs"], ["chr1", "chr2", "chr10", "chrX", "chrY"])

    def test_m4_decimation_caps_500k_bins_while_preserving_outlier_zscores(
        self,
    ) -> None:
        rng = np.random.default_rng(7)
        x = np.arange(500_000, dtype=np.float32) * 1_000.0
        y = rng.normal(0.0, 0.2, size=500_000).astype(np.float32)
        y[10_000:15_000] = np.nan
        z = (y / 0.2).astype(np.float32)
        y[123_456] = 1.3
        z[123_456] = 6.5
        keep = decimate_bins_m4(x, y, z, max_points=48_000, z_preserve=3.0)
        self.assertEqual(keep.dtype, np.int32)
        self.assertGreaterEqual(keep.size, 45_000)
        self.assertLessEqual(keep.size, 48_000)
        self.assertIn(123_456, set(keep.tolist()))
        self.assertTrue(bool(np.all(keep[1:] > keep[:-1])))

        f32 = np.float32
        small = decimate_bins_m4(
            np.arange(100.0), np.zeros(100, f32), np.full(100, 5.0, f32)
        )
        np.testing.assert_array_equal(small, np.arange(100, dtype=np.int32))

        n_big = 600_000
        y_big = np.sin(np.linspace(0.0, 20.0, n_big, dtype=f32))
        y_big[[111_111, 444_444]] = [-9.5, 9.5]
        capped = decimate_bins_m4(
            np.arange(n_big, dtype=np.float64) * 5_000.0,
            y_big,
            np.full(n_big, 4.5, f32),
        )
        self.assertEqual(capped.dtype, np.int32)
        self.assertLessEqual(capped.size, 48_000)
        self.assertTrue(bool(np.all(capped[1:] > capped[:-1])))
        self.assertTrue({111_111, 444_444}.issubset(set(capped.tolist())))

    def test_500k_bin_genome_plot_decimates_uses_typed_buffers_lazy_hover_and_debounce(
        self,
    ) -> None:
        n = 500_000
        rng = np.random.default_rng(11)
        starts = np.arange(n, dtype=np.int64) * 100
        ratios = rng.normal(0.0, 0.15, size=n).astype(np.float64)
        zscores = rng.normal(0.0, 0.8, size=n).astype(np.float64)
        ratios[250_000] = 0.95
        zscores[250_000] = 7.2
        bins = (
            make_bin_result(
                "autosomal", ("chr1",) * n, starts, starts + 100, ratios, zscores
            ),
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            html_path = Path(tmpdir) / "big_plot.html"
            render_genome_plot(html_path, bins, (), {"chr1": n * 100})
            content = html_path.read_text(encoding="utf-8")

        payload = _extract_payload(content)
        n_serialized = payload["n_bins"]
        if not isinstance(n_serialized, int):
            self.fail("Expected payload['n_bins'] to be an int")
        self.assertLessEqual(n_serialized, 55_000)
        bins_dict = payload["bins"]
        if not isinstance(bins_dict, dict):
            self.fail("Expected payload['bins'] to be a dict")
        s_arr = np.frombuffer(base64.b64decode(bins_dict["s"]), dtype="<u4")
        self.assertIn(250_000 * 100, set(s_arr.tolist()))
        for token in ("Uint32Array", "Float32Array", "plotly_hover", "100"):
            self.assertIn(token, content)
        self.assertNotIn("const binHover = new Array", content)

    def test_html_effective_ff_and_xss_escaping(self) -> None:
        bins = (make_bin_result("autosomal", ("chr1",), [0], [50_000], 0.12, 4.0),)
        seg = replace(
            SegmentResult("chr1", 0, 50_000, 0.12, 4.0, 1.0, 1, "gain"),
            expected_ratio=0.08,
            implied_ff=0.18,
            discordant=True,
            discordance_reason="<script>alert(1)</script>",
            frag_short_ratio=0.25,
            frag_llr_size=1.8,
            origin_call="<script>evil()</script>",
        )
        sca = SCAResult("XY", False, 0.99, 0.0)
        prenatal = FetalFractionResult(
            "M", 0.1, "FFY", 0.1, 0.1, 0.1, 0.95, 0.01, 0.004, sca, effective_ff=0.18
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            html_path = Path(tmpdir) / "xss_plot.html"
            render_genome_plot(
                html_path, bins, (seg,), {"chr1": 50_000}, prenatal_result=prenatal
            )
            html = html_path.read_text(encoding="utf-8")

        for forbidden in ("<script>alert(1)</script>", "<script>evil()</script>"):
            self.assertNotIn(forbidden, html)
        for required in (
            "D.prenatal.effective_ff ?? D.prenatal.active_ff",
            "escHtml(originCall)",
            'escHtml(discReason || "YES")',
        ):
            self.assertIn(required, html)

        payload = _extract_payload(html)
        self.assertEqual(payload["segment_calls"], ["gain"])
        p_dict = payload["prenatal"]
        if not isinstance(p_dict, dict):
            self.fail("Expected prenatal payload dict")
        self.assertEqual(p_dict["effective_ff"], 0.18)

    def test_html_sanitizes_non_finite_floats(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            html_path = Path(tmpdir) / "test_plot.html"
            bins = (
                make_bin_result(
                    BRANCH_AUTOSOMAL,
                    ("chr1", "chr1"),
                    [0, 5000],
                    [5000, 10_000],
                    [0.0, 0.02],
                    [0.0, 0.2],
                ),
            )
            ff_res = FetalFractionResult(
                "F",
                float("nan"),
                "FFA",
                None,
                float("inf"),
                0.08,
                1.0,
                0.0,
                0.001,
                SCAResult("XX", False, 0.99, 0.0),
                low_ff_warning=True,
                ff_size=float("-inf"),
            )
            render_genome_plot(
                html_path, bins, (), {"chr1": 10_000}, prenatal_result=ff_res
            )
            parsed = _extract_payload(html_path.read_text(encoding="utf-8"))
            prenatal_out = parsed["prenatal"]
            if not isinstance(prenatal_out, dict):
                self.fail("Expected prenatal payload dict")
            self.assertIsNone(prenatal_out["active_ff"])
            self.assertIsNone(prenatal_out["ffx"])
            self.assertIsNone(prenatal_out["ff_size"])

    def test_segment_traces_render_on_scattergl_top_layer_above_bin_dots(self) -> None:
        bins = (
            make_bin_result(
                "autosomal",
                ("chr1", "chr1", "chr1"),
                [0, 50_000, 100_000],
                [50_000, 100_000, 150_000],
                [0.0, 0.55, -0.55],
                [0.1, 4.2, -4.2],
            ),
        )
        disc_seg = replace(
            SegmentResult("chr1", 100_000, 150_000, 0.25, 3.8, 1.0, 1, "gain"),
            discordant=True,
            discordance_reason="SUPER_FETAL_RATIO",
        )
        segments = (
            SegmentResult("chr1", 0, 50_000, 0.0, 0.1, 1.0, 1, None),
            SegmentResult("chr1", 50_000, 100_000, 0.55, 4.2, 1.0, 1, "gain"),
            SegmentResult("chr1", 50_000, 100_000, -0.55, -4.2, 1.0, 1, "loss"),
            disc_seg,
        )
        prenatal = FetalFractionResult(
            "M",
            0.10,
            "FFY",
            0.10,
            0.10,
            0.10,
            0.95,
            0.01,
            0.004,
            SCAResult("XY", False, 0.99, 0.0),
            effective_ff=0.10,
        )
        cytobands = (Cytoband("chr1", 0, 150_000, "p11.1", "gneg"),)

        with tempfile.TemporaryDirectory() as tmpdir:
            html_path = Path(tmpdir) / "layer_order_plot.html"
            render_genome_plot(
                html_path,
                bins,
                segments,
                {"chr1": 150_000},
                cytobands=cytobands,
                z_threshold=3.0,
                ratio_threshold=0.2,
                prenatal_result=prenatal,
            )
            html = html_path.read_text(encoding="utf-8")

        expected_order = [
            "Bins (Neutral)",
            "Bins (Gain)",
            "Bins (Loss)",
            "Segments (Neutral)",
            "Segments (Gain)",
            "Segments (Loss)",
            "Segments (Discordant)",
        ]
        node_out = run_viewer_in_node(
            self, html, actions=[{"kind": "set_z", "value": "4.0"}]
        )
        recorded_calls = node_out["calls"]
        if not isinstance(recorded_calls, list):
            self.fail("Expected recorded_calls list")
        self.assertEqual(len(recorded_calls), 2)
        for call_entry in recorded_calls:
            call_traces = call_entry["traces"]
            xy_traces = [t for t in call_traces if t["yaxis"] == "y"]
            self.assertEqual([t["name"] for t in xy_traces], expected_order)
            for trace in xy_traces:
                self.assertEqual(trace["type"], "scattergl")
                self.assertFalse(trace["hasClip"])
            cyto_traces = [t for t in call_traces if t["yaxis"] == "y2"]
            self.assertEqual(len(cyto_traces), 1)
        for trace in recorded_calls[0]["traces"][:7]:
            self.assertGreater(trace["nPts"], 0)

    def test_cytobands_do_not_leak_unmodeled_contigs_unless_empty(self) -> None:
        contig_lengths = {"chr1": 100_000, "chrX": 80_000, "chrY": 50_000}
        bins = (
            make_bin_result(
                "autosomal",
                ("chr1", "chrX"),
                [0, 0],
                [100_000, 80_000],
                0.0,
                0.0,
            ),
        )
        cytobands = (
            Cytoband("chr1", 0, 100_000, "p11", "gneg"),
            Cytoband("chrX", 0, 80_000, "p11", "gpos50"),
            Cytoband("chrY", 0, 50_000, "q11", "gpos100"),
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            female_html = root / "female_plot.html"
            render_genome_plot(
                female_html, bins, (), contig_lengths, cytobands=cytobands
            )
            female_payload = _extract_payload(female_html.read_text(encoding="utf-8"))
            self.assertEqual(female_payload["contigs"], ["chr1", "chrX"])
            cyto_rows = female_payload["cytobands"]
            if not isinstance(cyto_rows, list):
                self.fail("Expected list of cytoband rows")
            self.assertEqual(len(cyto_rows), 2)

            empty_html = root / "cyto_only_plot.html"
            render_genome_plot(empty_html, (), (), contig_lengths, cytobands=cytobands)
            empty_payload = _extract_payload(empty_html.read_text(encoding="utf-8"))
            self.assertEqual(empty_payload["contigs"], ["chr1", "chrX", "chrY"])

    def test_predict_run_auto_applies_hg38_cytobands_and_respects_override(
        self,
    ) -> None:
        bin_size = 5_000_000
        contig_lengths = {
            "chr21": 46_709_983,
            "chr22": 50_818_468,
            "chrX": 156_040_895,
            "chrY": 57_227_415,
        }
        s_contigs: list[str] = []
        s_starts: list[int] = []
        s_ends: list[int] = []
        for c_name, c_len in contig_lengths.items():
            for st in range(0, c_len, bin_size):
                s_contigs.append(c_name)
                s_starts.append(st)
                s_ends.append(min(st + bin_size, c_len))

        ref_branches: list[str] = []
        ref_contigs: list[str] = []
        ref_starts: list[int] = []
        ref_ends: list[int] = []
        ref_pids: list[list[int]] = []
        ref_pweights: list[list[float]] = []

        n_c21 = sum(1 for c in s_contigs if c == "chr21")
        for c_name, st, en in zip(s_contigs, s_starts, s_ends, strict=True):
            if c_name in {"chr21", "chr22"}:
                ref_branches.append(BRANCH_AUTOSOMAL)
                pids = (
                    [n_c21, n_c21 + 1, n_c21 + 2, n_c21 + 3]
                    if c_name == "chr21"
                    else [0, 1, 2, 3]
                )
            elif c_name == "chrX":
                ref_branches.append(BRANCH_FEMALE_SEX)
                pids = [0, 1, 2, 3]
            else:
                ref_branches.append(BRANCH_MALE_SEX)
                pids = [0, 1, 2, 3]
            ref_contigs.append(c_name)
            ref_starts.append(st)
            ref_ends.append(en)
            ref_pids.append(pids)
            ref_pweights.append([0.25, 0.25, 0.25, 0.25])

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            sample_counts = [0 if c == "chrY" else 200 for c in s_contigs]
            sample_path = write_synthetic_sample(
                root / "sample.ccnv",
                sample_counts,
                contigs=s_contigs,
                starts=s_starts,
                ends=s_ends,
                contig_lengths=contig_lengths,
                bin_size=bin_size,
            )
            ref_table = make_reference_table(
                branches=ref_branches,
                contigs=ref_contigs,
                starts=ref_starts,
                ends=ref_ends,
                contig_lengths=contig_lengths,
                proto_ids=ref_pids,
                proto_weights=ref_pweights,
                model={
                    "bin_size": bin_size,
                    "branches": [
                        BRANCH_AUTOSOMAL,
                        BRANCH_FEMALE_SEX,
                        BRANCH_MALE_SEX,
                    ],
                },
            )
            ref_path = write_synthetic_reference(root / "ref.ccnv", ref_table)

            auto_out = run_predict(
                PredictConfig(
                    sample=sample_path,
                    reference=ref_path,
                    prefix=root / "auto_hg38",
                    sex="female",
                    vcf=False,
                    plot=True,
                )
            )
            if auto_out.plot_html is None:
                self.fail("expected HTML plot output")
            auto_payload = _extract_payload(
                auto_out.plot_html.read_text(encoding="utf-8")
            )
            self.assertEqual(auto_payload["contigs"], ["chr21", "chr22", "chrX"])
            auto_cyto = auto_payload["cytobands"]
            if not isinstance(auto_cyto, list):
                self.fail("expected cytobands list")
            self.assertEqual(len(auto_cyto), 14 + 16 + 40)

            custom_cyto_path = root / "custom_cyto.txt"
            custom_cyto_path.write_text(
                "chr21\t0\t10000000\tp11.1\tgneg\nchrY\t0\t10000000\tq11.1\tgpos100\n",
                encoding="utf-8",
            )
            ovr_out = run_predict(
                PredictConfig(
                    sample=sample_path,
                    reference=ref_path,
                    prefix=root / "ovr_hg38",
                    sex="female",
                    cytobands=custom_cyto_path,
                    vcf=False,
                    plot=True,
                )
            )
            if ovr_out.plot_html is None:
                self.fail("expected HTML plot output")
            ovr_payload = _extract_payload(
                ovr_out.plot_html.read_text(encoding="utf-8")
            )
            self.assertEqual(ovr_payload["contigs"], ["chr21", "chr22", "chrX"])
            self.assertEqual(
                ovr_payload["cytobands"], [[0, 0, 10_000_000, "p11.1", "gneg"]]
            )

    def test_float64_chrx_midpoints_contigmap_and_bounds(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            chrx_html = root / "chrx_f64.html"
            bins = make_bin_result(
                "autosomal",
                ("chr1", "chrX", "chrX", "chrX", "X"),
                [0, 0, 100, 200, 0],
                [2_880_000_000, 100, 200, 300, 50_000],
                [0.0, 0.0, 0.4, -0.4, 0.0],
                [0.0, 0.1, 3.5, -3.5, 0.0],
            )
            c_lens = {"chr1": 2_880_000_000, "chrX": 1_000, "X": 50_000}
            render_genome_plot(chrx_html, (bins,), (), c_lens)
            html = chrx_html.read_text(encoding="utf-8")
            self.assertIn("new Float64Array(N)", html)
            node_out = run_viewer_in_node(self, html, search="X")
            c0 = node_out["calls"][0]["traces"]
            self.assertEqual(c0[0]["xCtor"], "Float64Array")
            self.assertEqual(
                (c0[0]["xVals"][1], c0[1]["xVals"], c0[2]["xVals"]),
                (2_880_000_050.0, [2_880_000_150.0], [2_880_000_250.0]),
            )
            self.assertEqual(
                [r["xaxis.range"] for r in node_out["relayouts"]],
                [[2_880_001_000, 2_880_051_000]],
            )
            for bad in ({"chr1": 4_294_967_296}, {f"c{i}": 100 for i in range(32_769)}):
                with self.assertRaises(PredictError):
                    render_genome_plot(root / "bad.html", (), (), bad)

    def test_segment_precision_inf_zscore_and_nan_qval(self) -> None:
        bins = (make_bin_result("autosomal", ("chr1",), [0], [400_000], 0.0, 0.0),)
        segs = (
            replace(
                SegmentResult("chr1", 0, 100_000, 0.1234564, 2.99996, 1.0, 10, None),
                q_value=0.01,
            ),
            replace(
                SegmentResult(
                    "chr1", 100_000, 200_000, 0.85, float("inf"), 1.0, 10, "gain"
                ),
                q_value=0.0,
            ),
            replace(
                SegmentResult(
                    "chr1", 200_000, 300_000, -0.85, float("-inf"), 1.0, 10, "loss"
                ),
                q_value=0.0,
            ),
            replace(
                SegmentResult(
                    "chr1", 300_000, 400_000, 0.02, float("nan"), 1.0, 10, None
                ),
                q_value=float("nan"),
            ),
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            html_path = Path(tmpdir) / "precision_plot.html"
            render_genome_plot(
                html_path, bins, segs, {"chr1": 400_000}, z_threshold=3.0
            )
            html = html_path.read_text(encoding="utf-8")

        payload = _extract_payload(html)
        rows = payload["segments"]
        if not isinstance(rows, list):
            self.fail("Expected segment rows list")
        self.assertEqual(rows[0][3], 0.123456)
        self.assertEqual(rows[0][4], 2.99996)
        self.assertGreaterEqual(float(rows[1][4]), 1e9)
        self.assertLessEqual(float(rows[2][4]), -1e9)
        self.assertIsNone(rows[3][4])
        self.assertEqual(payload["segment_qvals"], [0.01, 0.0, 0.0, None])

        # Raising z_threshold to 50.0 preserves +/-inf called segments rather than collapsing them to z=0
        vm_out = run_viewer_in_node(
            self, html, actions=[{"kind": "set_z", "value": "50.0"}]
        )
        self.assertEqual(vm_out["rowSegIndices"], [1, 2])

    def test_sync_newplot_rejection_layout_fallback_and_ticktext_escaping(self) -> None:
        evil_contig = 'chr1<a xlink:href="javascript:alert(1)">x</a>'
        bins = (make_bin_result("autosomal", (evil_contig,), [0], [50_000], 0.4, 4.0),)
        segs = (SegmentResult(evil_contig, 0, 50_000, 0.4, 4.0, 1.0, 10, "gain"),)
        with tempfile.TemporaryDirectory() as tmpdir:
            html_path = Path(tmpdir) / "sync_err_plot.html"
            render_genome_plot(html_path, bins, segs, {evil_contig: 50_000})
            html = html_path.read_text(encoding="utf-8")

        ok_out = run_viewer_in_node(self, html)
        self.assertEqual(
            ok_out["calls"][0]["xaxisTitle"],
            "chr1&lt;a xlink:href=&quot;javascript:alert(1)&quot;&gt;x&lt;/a&gt; Position (Mb)",
        )
        self.assertTrue(all(str(t).endswith(" Mb") for t in ok_out["tickText"]))

        # Multi-contig layout also escapes contig names in chromosome tickText
        with tempfile.TemporaryDirectory() as tmpdir:
            multi_html_path = Path(tmpdir) / "multi_xss_plot.html"
            m_bins = (
                make_bin_result(
                    "autosomal",
                    (evil_contig, "chr2"),
                    [0, 0],
                    [50_000, 50_000],
                    [0.4, 0.0],
                    [4.0, 0.0],
                ),
            )
            render_genome_plot(
                multi_html_path, m_bins, (), {evil_contig: 50_000, "chr2": 50_000}
            )
            multi_out = run_viewer_in_node(
                self, multi_html_path.read_text(encoding="utf-8")
            )
        self.assertEqual(
            multi_out["tickText"],
            [
                "chr1&lt;a xlink:href=&quot;javascript:alert(1)&quot;&gt;x&lt;/a&gt;",
                "chr2",
            ],
        )

        for mode_err in ("reject", "throw"):
            with self.subTest(mode_err=mode_err):
                err_out = run_viewer_in_node(
                    self,
                    html,
                    newplot_behavior=mode_err,
                    actions=[{"kind": "set_z", "value": "2.0"}],
                )
                self.assertEqual(err_out["unhandled"], [])
                self.assertIn("Failed to initialize", str(err_out["plotHtml"]))
                self.assertNotIn("<script>", str(err_out["plotHtml"]))

        react_err = run_viewer_in_node(
            self,
            html,
            react_behavior="reject",
            actions=[
                {"kind": "set_z", "value": "2.0"},
                {"kind": "set_z", "value": "1.5"},
                {"kind": "click_id", "id": "ab-toggle-btn"},
            ],
        )
        self.assertEqual(react_err["unhandled"], [])
        self.assertIn("Failed to initialize", str(react_err["plotHtml"]))
        self.assertEqual([c["kind"] for c in react_err["calls"]], ["newPlot", "react"])
        self.assertEqual(react_err["resizeCalls"], 0)

    def test_cytoband_search_single_chrom_scoping_and_span_queries(self) -> None:
        contig_lengths = {"chr1": 5_000_000, "chr17": 35_000_000}
        bins = (
            make_bin_result(
                "autosomal", ("chr1", "chr17"), [0, 0], [5_000_000, 35_000_000]
            ),
        )
        cytobands = (
            Cytoband("chr1", 100_000, 300_000, "p11.2", "gneg"),
            Cytoband("chr17", 12_000_000, 18_000_000, "p12", "gpos50"),
            Cytoband("chr17", 18_000_000, 21_000_000, "p11.2", "gneg"),
            Cytoband("chr17", 21_000_000, 25_000_000, "p11.1", "acen"),
            Cytoband("chr17", 25_000_000, 30_000_000, "q11.2", "gpos25"),
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            html_path = Path(tmpdir) / "cyto_search_plot.html"
            render_genome_plot(html_path, bins, (), contig_lengths, cytobands=cytobands)
            html = html_path.read_text(encoding="utf-8")

        vm_out = run_viewer_in_node(
            self,
            html,
            actions=[
                {"kind": "search", "query": "p11.2"},
                {"kind": "search", "query": "17p12-p11.2"},
                {"kind": "search", "query": "chr17p11.2-q11.2"},
                {"kind": "search", "query": "17p12-1p11.2"},
            ],
        )
        # chr1 offset = 0, chr17 offset = 5_000_000
        self.assertEqual(
            [r["xaxis.range"] for r in vm_out["relayouts"]],
            [
                [100_000, 300_000],
                [17_000_000, 26_000_000],
                [23_000_000, 35_000_000],
            ],
        )
        self.assertEqual(vm_out["errText"], "Region not found")


if __name__ == "__main__":
    unittest.main()
