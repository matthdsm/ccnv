"""Unit tests for interactive HTML genome viewer palette, Y-axis, Mb ticks, and cytobands."""

from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from importlib.resources import files
from pathlib import Path

from helpers import make_bin_result, require_node_binary, run_viewer_in_node

from ccnv.models import Cytoband
from ccnv.models.results import SegmentResult
from ccnv.report.html import render_genome_plot
from ccnv.report.iscn import resolve_cytoband_bounds


class TestHtmlReportViewport(unittest.TestCase):
    def test_gain_blue_loss_red_palette_and_configurable_y_axis_reclamping(
        self,
    ) -> None:
        contig_lengths = {"chr1": 10_000_000, "chr2": 10_000_000}
        bins = (
            make_bin_result(
                "autosomal",
                ("chr1", "chr1", "chr2"),
                [0, 5_000_000, 0],
                [5_000_000, 10_000_000, 10_000_000],
                [3.6, 0.0, -4.2],
                [5.0, 0.0, -5.0],
            ),
        )
        segs = (
            SegmentResult("chr1", 0, 5_000_000, 3.6, 5.0, 1.0, 10, "gain"),
            SegmentResult("chr2", 0, 10_000_000, -4.2, -5.0, 1.0, 10, "loss"),
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            html_path = Path(tmpdir) / "palette_ylim_plot.html"
            render_genome_plot(html_path, bins, segs, contig_lengths, z_threshold=3.0)
            html = html_path.read_text(encoding="utf-8")

        self.assertIn("background:#1d4ed8", html)
        self.assertIn("background:#c43c39", html)
        self.assertIn("background: #dbeafe;", html)
        self.assertIn("background: #ffe4e6;", html)

        out = run_viewer_in_node(
            self,
            html,
            actions=[
                {"kind": "set_ymin", "value": "5.0"},  # inverted (> 2.5) ignored
                {"kind": "set_ymin", "value": "-5.0"},
                {"kind": "set_ymax", "value": "4.5"},
                {"kind": "reset_y"},
            ],
        )
        self.assertEqual(out["unhandled"], [])
        calls = out["calls"]
        self.assertEqual(len(calls), 4)  # newPlot + ymin(-5) + ymax(4.5) + reset_y
        init_traces = {t["name"]: t for t in calls[0]["traces"]}
        self.assertEqual(init_traces["Bins (Gain)"]["markerColor"], "#2563eb")
        self.assertEqual(init_traces["Bins (Loss)"]["markerColor"], "#e11d48")
        self.assertEqual(init_traces["Segments (Gain)"]["lineColor"], "#1d4ed8")
        self.assertEqual(init_traces["Segments (Loss)"]["lineColor"], "#c43c39")
        # Default Y range [-2.5, 2.5] clamps extreme +3.6 and -4.2 values
        self.assertEqual(calls[0]["yaxisRange"], [-2.5, 2.5])
        self.assertEqual(calls[0]["bgShapeYRefs"], ["y domain"])
        self.assertAlmostEqual(init_traces["Bins (Gain)"]["yVals"][0], 2.5, places=4)
        self.assertAlmostEqual(init_traces["Bins (Loss)"]["yVals"][0], -2.5, places=4)
        self.assertIn(
            "(0.00-5.00 Mb; 10 bins)", init_traces["Segments (Gain)"]["textVals"][0]
        )
        # Widening Y to [-5.0, 4.5] reveals true unclamped bin and segment values
        wide_traces = {t["name"]: t for t in calls[2]["traces"]}
        self.assertEqual(calls[2]["yaxisRange"], [-5.0, 4.5])
        self.assertAlmostEqual(wide_traces["Bins (Gain)"]["yVals"][0], 3.6, places=4)
        self.assertAlmostEqual(wide_traces["Bins (Loss)"]["yVals"][0], -4.2, places=4)
        self.assertAlmostEqual(
            wide_traces["Segments (Loss)"]["yVals"][0], -4.2, places=4
        )
        # Reset Y restores [-2.5, 2.5] and re-clamps
        self.assertEqual(calls[3]["yaxisRange"], [-2.5, 2.5])
        self.assertEqual(str(out["yMinValue"]), "-2.5")
        self.assertEqual(str(out["yMaxValue"]), "2.5")

    def test_clickable_cytobands_reactive_coord_input_and_megabase_xaxis(self) -> None:
        contig_lengths = {"chr1": 10_000_000, "chr17": 40_000_000}
        bins = (
            make_bin_result(
                "autosomal", ("chr1", "chr17"), [0, 0], [10_000_000, 40_000_000]
            ),
        )
        cytobands = (
            Cytoband("chr1", 0, 5_000_000, "p36.3", "gneg"),
            Cytoband("chr1", 5_000_000, 10_000_000, "q21.1", "gpos50"),
            Cytoband("chr17", 0, 20_000_000, "p13.1", "gpos75"),
            Cytoband("chr17", 20_000_000, 40_000_000, "q21.3", "gneg"),
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            html_path = Path(tmpdir) / "interactive_vp_plot.html"
            render_genome_plot(html_path, bins, (), contig_lengths, cytobands=cytobands)
            html = html_path.read_text(encoding="utf-8")

        # 1. Hover + click off-center inside chr17p13.1 (offset 10M + [0, 20M]):
        #    10% pad = 2M -> clamped to [0, 22M] on chr17 -> global [10M, 32M]
        click_out = run_viewer_in_node(
            self,
            html,
            actions=[
                {"kind": "band_hover", "gx": 13_000_000},
                {"kind": "band_drag", "gx": 13_000_000, "dx": 25},
                {"kind": "band_click", "gx": 13_000_000},
            ],
        )
        self.assertEqual(click_out["unhandled"], [])
        self.assertIn("cyto-hover", str(click_out["plotClassName"]))
        self.assertIn("chr17p13.1", str(click_out["tooltipHtml"]))
        self.assertIn("0.00-20.00 Mb", str(click_out["tooltipHtml"]))
        # Drag was ignored, click zoomed once with 10% right padding and 0-clamped left
        self.assertEqual(len(click_out["relayouts"]), 1)
        r0 = click_out["relayouts"][0]
        self.assertEqual(r0["xaxis.range"], [10_000_000, 32_000_000])
        self.assertEqual(r0["xaxis.title.text"], "chr17 Position (Mb)")
        self.assertEqual(r0["xaxis.tickangle"], 0)
        self.assertTrue(all(str(t).endswith(" Mb") for t in r0["xaxis.ticktext"]))
        self.assertEqual(click_out["coordInputValue"], "chr17:0-22,000,000")

        # 2. Panning across contigs updates reactive search input (unless focused),
        #    restores contig names, and cross-contig search round-trips cleanly
        pan_out = run_viewer_in_node(
            self,
            html,
            actions=[
                {"kind": "band_click", "gx": 7_500_000},
                {"kind": "focus_id", "id": "coord-input"},
                {"kind": "relayout_ev", "ev": {"xaxis.range": [6_000_000, 14_000_000]}},
            ],
        )
        # While focused, reactive relayout does not overwrite the cytoband-zoomed value
        self.assertEqual(pan_out["coordInputValue"], "chr1:4,500,000-10,000,000")
        # Multi-contig pan switched X-axis back to chromosome names centered on visible slices
        self.assertEqual(
            pan_out["relayouts"][-1]["xaxis.title.text"],
            "Chromosome / Genomic Position",
        )
        self.assertEqual(pan_out["relayouts"][-1]["xaxis.ticktext"], ["chr1", "chr17"])
        self.assertEqual(
            pan_out["relayouts"][-1]["xaxis.tickvals"], [8_000_000, 12_000_000]
        )

        # Unfocused pan updates exact-bp cross-contig coord, which round-trips on search
        rt_out = run_viewer_in_node(
            self,
            html,
            actions=[
                {"kind": "relayout_ev", "ev": {"xaxis.range": [6_000_000, 14_000_000]}},
                {"kind": "search", "query": "chr1:6,000,000-chr17:4,000,000"},
            ],
        )
        self.assertEqual(rt_out["errText"], "")
        self.assertEqual(rt_out["coordInputValue"], "chr1:6,000,000-chr17:4,000,000")
        self.assertEqual(
            rt_out["relayouts"][-1]["xaxis.range"], [6_000_000, 14_000_000]
        )

        # Whole Genome reset clears reactive coord-input back to ""
        reset_out = run_viewer_in_node(
            self,
            html,
            actions=[
                {"kind": "search", "query": "chr17:1m-5m"},
                {"kind": "reset"},
            ],
        )
        self.assertEqual(reset_out["coordInputValue"], "")

    def test_aberrations_panel_draggable_upper_border_resize(self) -> None:
        contig_lengths = {"chr1": 10_000_000}
        bins = (make_bin_result("autosomal", ("chr1",), [0], [5_000_000], 0.8, 6.0),)
        segs = (SegmentResult("chr1", 0, 5_000_000, 0.8, 6.0, 1.0, 10, "gain"),)
        with tempfile.TemporaryDirectory() as tmpdir:
            html_path = Path(tmpdir) / "drag_resize_plot.html"
            render_genome_plot(html_path, bins, segs, contig_lengths, z_threshold=3.0)
            html = html_path.read_text(encoding="utf-8")

        dragged = run_viewer_in_node(
            self,
            html,
            actions=[
                {
                    "kind": "drag_ab_resize",
                    "startHeight": 240,
                    "startY": 500,
                    "endY": 350,
                }
            ],
        )
        self.assertEqual(dragged["unhandled"], [])
        self.assertEqual(dragged["panelHeight"], "390px")
        self.assertGreaterEqual(int(dragged["resizeCalls"]), 1)

        # Collapsing clears inline height; re-expanding restores the dragged height
        collapsed = run_viewer_in_node(
            self,
            html,
            actions=[
                {
                    "kind": "drag_ab_resize",
                    "startHeight": 240,
                    "startY": 500,
                    "endY": 350,
                },
                {"kind": "click_id", "id": "ab-toggle-btn"},
            ],
        )
        self.assertEqual(collapsed["panelHeight"], "")
        reexpanded = run_viewer_in_node(
            self,
            html,
            actions=[
                {
                    "kind": "drag_ab_resize",
                    "startHeight": 240,
                    "startY": 500,
                    "endY": 350,
                },
                {"kind": "click_id", "id": "ab-toggle-btn"},
                {"kind": "click_id", "id": "ab-toggle-btn"},
            ],
        )
        self.assertEqual(reexpanded["panelHeight"], "390px")

        # Window blur mid-drag cleans up body.ab-resizing cleanly
        blurred = run_viewer_in_node(
            self,
            html,
            actions=[
                {
                    "kind": "drag_ab_resize",
                    "startHeight": 240,
                    "startY": 500,
                    "endY": 350,
                    "endWithBlur": True,
                }
            ],
        )
        self.assertNotIn("ab-resizing", str(blurred["bodyClassName"]))

    def test_viewer_edge_case_regressions(self) -> None:
        contig_lengths = {"chr1": 10_000_000, "chrX": 20_000_000}
        bins = (
            make_bin_result(
                "autosomal",
                ("chr1", "chrX"),
                [0, 0],
                [10_000_000, 20_000_000],
                [0.8, 0.0],
                [5.0, 0.0],
            ),
        )
        segs = (SegmentResult("chr1", 0, 5_000_000, 0.8, 5.0, 1.0, 10, "gain"),)
        cytobands = (
            Cytoband("chr1", 0, 5_000_000, "p36.3", "gneg"),
            Cytoband("chrX", 0, 10_000_000, "chrXp22.33", "gneg"),
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            html_path = Path(tmpdir) / "edge_cases.html"
            render_genome_plot(
                html_path,
                bins,
                segs,
                contig_lengths,
                cytobands=cytobands,
                z_threshold=3.0,
            )
            html = html_path.read_text(encoding="utf-8")

        # 1. Modebar clicks/hovers over yaxis2 must NOT zoom or open cytoband tooltip
        mb_out = run_viewer_in_node(
            self,
            html,
            actions=[
                {"kind": "band_hover", "gx": 15_000_000, "modebar": True},
                {"kind": "band_click", "gx": 15_000_000, "modebar": True},
            ],
        )
        self.assertEqual(mb_out["relayouts"], [])
        self.assertEqual(mb_out["tooltipDisplay"], "")

        # 2. Prefixed cytoband hover does NOT double the contig prefix
        pref_out = run_viewer_in_node(
            self, html, actions=[{"kind": "band_hover", "gx": 15_000_000}]
        )
        self.assertIn("chrXp22.33", str(pref_out["tooltipHtml"]))
        self.assertNotIn("chrXchrX", str(pref_out["tooltipHtml"]))

        # 3. Clicking aberrations table row after plot init error does NOT crash
        err_out = run_viewer_in_node(
            self,
            html,
            newplot_behavior="reject",
            actions=[{"kind": "click_row", "segIdx": 0, "targetKind": "region_btn"}],
        )
        self.assertEqual(err_out["unhandled"], [])
        self.assertEqual(err_out["relayouts"], [])

        # 4. Out-of-bounds single-contig & ambiguous European locale inputs show "Region not found"
        for bad_q in (
            "chr1:15m-20m",
            "chr1:12m",
            "chr1:100.000-500.000",
            "chr1:1,5m-4,5m",
            "chr1:100\u202f500",
        ):
            bad_out = run_viewer_in_node(self, html, search=bad_q)
            self.assertEqual(bad_out["errText"], "Region not found", msg=bad_q)
            self.assertEqual(bad_out["relayouts"], [], msg=bad_q)

        # 5. Submitting search blurs coord-input, space before ':' works, and one-sided
        #    relayout updates mock axis so subsequent Y edits preserve the panned viewport
        blur_pan = run_viewer_in_node(
            self,
            html,
            actions=[
                {"kind": "focus_id", "id": "coord-input"},
                {"kind": "search", "query": "chr1 : 1m-5m"},
                {"kind": "relayout_ev", "ev": {"xaxis.range[0]": 2_000_000}},
                {"kind": "set_ymax", "value": "4.0"},
            ],
        )
        self.assertEqual(blur_pan["errText"], "")
        self.assertEqual(blur_pan["coordInputValue"], "chr1:2,000,000-5,000,000")
        self.assertEqual(blur_pan["calls"][-1]["yaxisRange"], [-2.5, 4.0])

        # 6. Falsy xRange[1]===0 does NOT trigger full-genome relayout (tested before autorange);
        #    Autoscale preserves Plotly's computed autorange instead of forcing [0, totalLen]
        zero_only = run_viewer_in_node(
            self,
            html,
            actions=[
                {"kind": "search", "query": "chr1:1m-5m"},
                {"kind": "relayout_ev", "ev": {"xaxis.range": [-500_000, 0]}},
            ],
        )
        self.assertEqual(len(zero_only["relayouts"]), 2)
        self.assertNotIn("xaxis.range", zero_only["relayouts"][-1])

        autoscale_out = run_viewer_in_node(
            self,
            html,
            actions=[
                {"kind": "search", "query": "chr1:1m-5m"},
                {
                    "kind": "relayout_ev",
                    "ev": {"xaxis.autorange": True},
                    "autorangeRange": [500_000, 9_500_000],
                },
            ],
        )
        self.assertEqual(autoscale_out["coordInputValue"], "chr1:500,000-9,500,000")

        # 7. Inverted Y-axis marks input-invalid (matching CSS rule) and is ignored
        self.assertIn("input.input-invalid", html)
        bad_y = run_viewer_in_node(
            self,
            html,
            actions=[{"kind": "set_ymin", "value": "5.0"}],
        )
        self.assertIn("input-invalid", str(bad_y["yMinClassName"]))
        self.assertEqual(len(bad_y["calls"]), 1)

        # 8. Cross-contig sub-bp rounding stays valid and round-trips on Go
        cross_sub = run_viewer_in_node(
            self,
            html,
            actions=[
                {"kind": "search", "query": "chr1:9999.9999kb-chrX:0.0001kb"},
            ],
        )
        self.assertEqual(cross_sub["errText"], "")
        rt_q = str(cross_sub["coordInputValue"])
        self.assertEqual(rt_q, "chr1:9,999,999-chrX:1")
        cross_rt = run_viewer_in_node(self, html, search=rt_q)
        self.assertEqual(cross_rt["errText"], "")
        self.assertEqual(len(cross_rt["relayouts"]), 1)

        # 9. Keyboard resizing on #ab-resize-handle adjusts panel height & reserves toolbar
        kb_resize = run_viewer_in_node(
            self,
            html,
            actions=[
                {"kind": "keydown_id", "id": "ab-resize-handle", "key": "ArrowUp"},
                {"kind": "keydown_id", "id": "ab-resize-handle", "key": "ArrowDown"},
                {"kind": "keydown_id", "id": "ab-resize-handle", "key": "ArrowUp"},
            ],
        )
        self.assertEqual(kb_resize["panelHeight"], "530px")
        self.assertGreaterEqual(int(kb_resize["resizeCalls"]), 3)
        max_drag = run_viewer_in_node(
            self,
            html,
            actions=[
                {
                    "kind": "drag_ab_resize",
                    "startHeight": 240,
                    "startY": 900,
                    "endY": 0,
                }
            ],
        )
        # 900 - 200 (min plot) - 48 (toolbar) = 652px (< 85vh = 765px)
        self.assertEqual(max_drag["panelHeight"], "652px")

        # 10. Overlapping custom cytobands still hit-test outer band on hover/click
        ov_bands = (
            Cytoband("chr1", 0, 10_000_000, "outer", "gneg"),
            Cytoband("chr1", 2_000_000, 3_000_000, "inner1", "gpos50"),
            Cytoband("chr1", 4_000_000, 5_000_000, "inner2", "gpos75"),
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            ov_path = Path(tmpdir) / "overlap_cyto.html"
            render_genome_plot(
                ov_path, bins, (), {"chr1": 10_000_000}, cytobands=ov_bands
            )
            ov_html = ov_path.read_text(encoding="utf-8")
        ov_out = run_viewer_in_node(
            self,
            ov_html,
            actions=[
                {"kind": "band_hover", "gx": 8_000_000},
                {"kind": "band_click", "gx": 8_000_000},
            ],
        )
        self.assertIn("chr1outer", str(ov_out["tooltipHtml"]))

    def test_find_cyto_span_range_rejects_bare_chr_prefix(self) -> None:
        contig_lengths = {"chr1": 10_000_000, "chr2": 10_000_000}
        bins = (
            make_bin_result(
                "autosomal", ("chr1", "chr2"), [0, 0], [10_000_000, 10_000_000]
            ),
        )
        cytobands = (
            Cytoband("chr1", 0, 5_000_000, "p36.3", "gneg"),
            Cytoband("chr1", 5_000_000, 10_000_000, "q21.1", "gpos50"),
            Cytoband("chr2", 0, 10_000_000, "p11.2", "gneg"),
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            html_path = Path(tmpdir) / "bare_chr_search.html"
            render_genome_plot(html_path, bins, (), contig_lengths, cytobands=cytobands)
            html = html_path.read_text(encoding="utf-8")

        for query in ("chr", "CHR", "Chr", "chr:", "chr-"):
            out = run_viewer_in_node(self, html, search=query)
            self.assertEqual(out["errText"], "Region not found", msg=query)
            self.assertEqual(out["relayouts"], [], msg=query)

        valid_out = run_viewer_in_node(self, html, search="chr1p36.3")
        self.assertEqual(valid_out["errText"], "")
        self.assertEqual(valid_out["relayouts"][0]["xaxis.range"], [0, 5_000_000])

    def test_resolve_cyto_info_matches_python_tie_breaking_on_shared_end(self) -> None:
        node_bin = require_node_binary(self)
        viewport_js = (
            files("ccnv.report")
            .joinpath("templates", "viewport_controls.js")
            .read_text(encoding="utf-8")
        )
        band_sets = (
            (
                Cytoband("chr1", 0, 10_000_000, "q21", "gneg"),
                Cytoband("chr1", 0, 4_000_000, "q21.1", "gneg"),
                Cytoband("chr1", 5_000_000, 10_000_000, "q21.3", "gpos50"),
                Cytoband("chr1", 6_000_000, 8_000_000, "q21.2", "gpos25"),
            ),
            (
                Cytoband("chr1", 5_000_000, 10_000_000, "q21.3", "gpos50"),
                Cytoband("chr1", 0, 10_000_000, "q21", "gneg"),
                Cytoband("chr1", 0, 4_000_000, "q21.1", "gneg"),
            ),
        )
        probe = (
            viewport_js
            + """
const cases = JSON.parse(require("fs").readFileSync(0, "utf8"));
const out = cases.map(({ bands, s, e }) => {
  const arr = bands.map(([bs, be, name]) => {
    const stripped = stripBandPrefix(name, "1");
    return { ci: 0, s: bs, e: be, name, stripped, shortLow: stripped.toLowerCase() };
  });
  return resolveCytoInfo(new Map([[0, arr]]), ["1"], 0, s, e);
});
process.stdout.write(JSON.stringify(out));
"""
        )
        js_cases = [
            {
                "bands": [[b.start, b.end, b.name] for b in bset],
                "s": 0,
                "e": 10_000_000,
            }
            for bset in band_sets
        ]
        proc = subprocess.run(
            [node_bin, "-e", probe],
            input=json.dumps(js_cases),
            text=True,
            capture_output=True,
            check=True,
        )
        js_results = json.loads(proc.stdout)
        for bset, js_res in zip(band_sets, js_results, strict=True):
            py_bounds = resolve_cytoband_bounds("chr1", 0, 10_000_000, {"chr1": bset})
            self.assertEqual(py_bounds, ("q21.1", "q21.3"))
            self.assertEqual((js_res["first"], js_res["last"]), py_bounds)
            self.assertEqual(js_res["span"], "1q21.1-q21.3")

        bins = (make_bin_result("autosomal", ("chr1",), [0], [10_000_000], 0.8, 5.0),)
        segs = (SegmentResult("chr1", 0, 10_000_000, 0.8, 5.0, 1.0, 20, "gain"),)
        with tempfile.TemporaryDirectory() as tmpdir:
            html_path = Path(tmpdir) / "cyto_tiebreak.html"
            render_genome_plot(
                html_path,
                bins,
                segs,
                {"chr1": 10_000_000},
                cytobands=band_sets[0],
                genome_build="GRCh38",
                z_threshold=3.0,
            )
            html = html_path.read_text(encoding="utf-8")

        out = run_viewer_in_node(
            self,
            html,
            actions=[
                {"kind": "set_z", "value": "2.5"},
                {"kind": "click_id", "id": "ab-export-btn"},
            ],
        )
        self.assertIn("1q21.1-q21.3", str(out["tbodyHtml"]))
        self.assertIn("seq[GRCh38] 1q21.1q21.3(1_10000000)x2~3", str(out["tsvText"]))


if __name__ == "__main__":
    unittest.main()
