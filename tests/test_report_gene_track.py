"""Unit, Node VM, Plotly schema, and CLI integration tests for the HTML gene track."""

from __future__ import annotations

import base64
import json
import re
import subprocess
import tempfile
import unittest
from dataclasses import replace
from importlib.resources import files
from pathlib import Path

import numpy as np
from helpers import (
    extract_plot_payload,
    make_bin_result,
    make_reference_table,
    require_node_binary,
    run_viewer_in_node,
    write_synthetic_reference,
    write_synthetic_sample,
)
from typer.testing import CliRunner

from ccnv.cli import app
from ccnv.models import Cytoband, GeneInterval, PredictError
from ccnv.models.domain import MAX_SCHEMA_COORD
from ccnv.models.results import (
    FetalFractionResult,
    SCAResult,
    SegmentResult,
)
from ccnv.report.html import _load_plotly_gz_b64, render_genome_plot


class TestGeneTrackPayloadAndValidation(unittest.TestCase):
    def test_columnar_gene_payload_bounds_and_fallback_contigs(self) -> None:
        genes = (
            GeneInterval("chr17", 43_044_294, 43_125_483, "BRCA1\tISO1", "-"),
            GeneInterval("chr22", 19_756_702, 19_771_116, "TBX1", "+"),
            GeneInterval("chrUn", 0, 500, "UNMAPPED", "+"),
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            html_path = Path(tmpdir) / "genes_only_plot.html"
            render_genome_plot(
                html_path,
                bins=(),
                segments=(),
                contig_lengths={"chr17": 83_257_441, "chr22": 50_818_468},
                genes=genes,
            )
            payload = extract_plot_payload(html_path.read_text(encoding="utf-8"))

        self.assertEqual(payload["contigs"], ["chr17", "chr22"])
        g_payload = payload["genes"]
        if not isinstance(g_payload, dict):
            self.fail("Expected genes dict payload")
        self.assertEqual(g_payload["n"], 2)
        self.assertEqual(g_payload["st"], "-+")
        self.assertEqual(g_payload["names"], "BRCA1 ISO1\nTBX1")
        c_vals = np.frombuffer(
            base64.b64decode(str(g_payload["c"])), dtype="<u2"
        ).tolist()
        s_vals = np.frombuffer(
            base64.b64decode(str(g_payload["s"])), dtype="<u4"
        ).tolist()
        e_vals = np.frombuffer(
            base64.b64decode(str(g_payload["e"])), dtype="<u4"
        ).tolist()
        self.assertEqual(c_vals, [0, 1])
        self.assertEqual(s_vals, [43_044_294, 19_756_702])
        self.assertEqual(e_vals, [43_125_483, 19_771_116])

        with tempfile.TemporaryDirectory() as tmpdir:
            bad_path = Path(tmpdir) / "bad_plot.html"
            with self.assertRaisesRegex(PredictError, "exceed uint32 bounds"):
                render_genome_plot(
                    bad_path,
                    bins=(),
                    segments=(),
                    contig_lengths={"chr1": 100_000},
                    genes=(
                        GeneInterval("chr1", 0, MAX_SCHEMA_COORD + 1, "OVERFLOW", "+"),
                    ),
                )

    def test_vendored_plotly_validates_gene_bar_and_text_traces_on_yaxis3(self) -> None:
        node_bin = require_node_binary(self, require_web_streams=True)
        b64_text = _load_plotly_gz_b64()
        probe = """
const fs = require("fs"), vm = require("vm");
const b64 = fs.readFileSync(0, "utf8");
(async () => {
  const bytes = Uint8Array.from(Buffer.from(b64, "base64"));
  const src = await new Response(
    new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"))
  ).text();
  const mkNode = () => ({ style: {}, sheet: { insertRule() {}, cssRules: [] }, setAttribute() { return this; }, getAttribute: () => null, appendChild(c) { return c; }, removeChild(c) { return c; }, insertBefore(c) { return c; }, getContext: () => null, addEventListener() {}, childNodes: [], children: [], href: "file:///plot.html" });
  const ctx = { Array, ArrayBuffer, Boolean, DataView, Date, Error, EvalError, Float32Array, Float64Array, Function, Int8Array, Int16Array, Int32Array, JSON, Map, Math, Number, Object, Promise, RangeError, ReferenceError, RegExp, Set, String, Symbol, SyntaxError, TypeError, URIError, Uint8Array, Uint8ClampedArray, Uint16Array, Uint32Array, WeakMap, WeakSet, Intl, URL, Blob, clearTimeout, setTimeout, parseFloat, parseInt, isFinite, isNaN, encodeURI, encodeURIComponent, decodeURI, decodeURIComponent, navigator: { userAgent: "Mozilla/5.0" }, location: { href: "file:///plot.html", protocol: "file:", host: "" }, getComputedStyle: () => ({ getPropertyValue: () => "" }), requestAnimationFrame: fn => setTimeout(fn, 0), cancelAnimationFrame: id => clearTimeout(id) };
  for (const k of ["Element", "HTMLElement", "SVGElement", "Node", "NodeList", "HTMLCollection", "DocumentFragment", "CSSStyleDeclaration", "Event", "CustomEvent", "MouseEvent", "UIEvent", "XMLSerializer", "DOMParser", "Image", "HTMLCanvasElement", "WebGLRenderingContext"]) ctx[k] = class {};
  ctx.document = { location: ctx.location, createElement: () => mkNode(), createElementNS: () => mkNode(), createTextNode: () => mkNode(), documentElement: mkNode(), head: mkNode(), body: mkNode(), querySelector: () => null, querySelectorAll: () => [], getElementById: () => null, addEventListener() {} };
  ctx.window = ctx; ctx.self = ctx; ctx.globalThis = ctx;
  vm.createContext(ctx); vm.runInContext(src, ctx);
  const issues = ctx.window.Plotly.validate(
    [
      { type: "scattergl", mode: "markers", x: [10], y: [0.1] },
      { type: "scatter", mode: "markers", yaxis: "y2", x: [10], y: [0.5] },
      { type: "scattergl", mode: "lines+markers", yaxis: "y3", x: [10, 20, 30, null], y: [0.72, 0.72, 0.72, null], text: ["<b>BRCA2</b> (strand +)<br>chr13:10-30", "<b>BRCA2</b> (strand +)<br>chr13:10-30", "<b>BRCA2</b> (strand +)<br>chr13:10-30", ""], hoverinfo: "text", line: { color: "#334155", width: 3.5 }, marker: { color: "#334155", size: 3.5, opacity: 0.85 }, showlegend: false },
      { type: "scatter", mode: "text", yaxis: "y3", x: [20], y: [0.735], text: ["BRCA2 \\u25b8"], textposition: "top center", textfont: { size: 10, color: ["#1e293b"] }, cliponaxis: true, hoverinfo: "skip", showlegend: false }
    ],
    {
      xaxis: { anchor: "y3", range: [0, 100] },
      yaxis: { domain: [0.25, 0.91] },
      yaxis2: { domain: [0.93, 1] },
      yaxis3: { domain: [0, 0.22], range: [0, 1], fixedrange: true, showticklabels: false }
    }
  );
  process.stdout.write(JSON.stringify(issues || []));
})();
"""
        proc = subprocess.run(
            [node_bin, "-e", probe],
            input=b64_text,
            text=True,
            capture_output=True,
            check=True,
        )
        self.assertEqual(json.loads(proc.stdout), [])


class TestGeneTrackInteractiveViewer(unittest.TestCase):
    def test_subplot_domains_staggered_lanes_live_cnv_colors_and_zoom_labels(
        self,
    ) -> None:
        # Total genome = 290 Mb (> 250 Mb initial whole-genome view -> 0 gene labels initially!)
        contig_lengths = {
            "chr1": 210_000_000,
            "chr17": 60_000_000,
            "chrX": 10_000_000,
            "chrY": 10_000_000,
        }
        bins = (
            make_bin_result(
                "autosomal",
                ("chr1", "chr17", "chr17", "chrY"),
                [0, 15_000_000, 43_000_000, 500_000],
                [500_000, 15_500_000, 43_200_000, 700_000],
                [0.0, 0.65, -0.8, 0.0],
                [0.0, 4.2, -5.0, 0.0],
            ),
        )
        segs = (
            replace(
                SegmentResult(
                    "chr17", 15_000_000, 15_500_000, 0.65, 4.2, 1.0, 10, "gain"
                ),
                copy_number=3,
                q_value=1e-4,
            ),
            replace(
                SegmentResult(
                    "chr17", 43_000_000, 43_200_000, -0.8, -5.0, 1.0, 10, "loss"
                ),
                copy_number=1,
                q_value=1e-5,
            ),
            replace(
                SegmentResult("chrX", 0, 10_000_000, 0.02, 0.2, 1.0, 20, None),
                discordant=True,
                discordance_reason="SCA_DISCORDANT",
            ),
        )
        cyto = (Cytoband("chr17", 0, 60_000_000, "p12", "gneg"),)
        genes = (
            GeneInterval("chr17", 15_229_778, 15_265_357, "PMP22", "-"),
            # Overlapping neighbor on chr17 forcing lane stagger
            GeneInterval("chr17", 15_240_000, 15_280_000, "TEKT3", "+"),
            GeneInterval("chr17", 30_000_000, 30_050_000, "NKX2-1", "+"),
            GeneInterval("chr17", 43_044_294, 43_125_483, "BRCA1", "-"),
            GeneInterval("chrX", 600_000, 660_000, "SHOX", "+"),
            GeneInterval("chrY", 600_000, 660_000, "SHOX", "+"),
        )
        prenatal = FetalFractionResult(
            fetal_sex="M",
            ffy=0.10,
            ffx=0.10,
            ffa=0.10,
            active_ff=0.10,
            active_ff_source="FUSED",
            chrx_ratio=1.0,
            chry_score=0.05,
            yfrac_threshold=0.005,
            sca=SCAResult(
                call="XXY",
                confidence=0.99,
                is_aneuploid=True,
                chrx_zscore=0.2,
                ff_delta=0.10,
            ),
            warnings=(),
            low_ff_warning=False,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            html_path = Path(tmpdir) / "prenatal_genes_plot.html"
            render_genome_plot(
                html_path,
                bins,
                segs,
                contig_lengths,
                cytobands=cyto,
                genes=genes,
                z_threshold=3.0,
                prenatal_result=prenatal,
            )
            html = html_path.read_text(encoding="utf-8")

        out = run_viewer_in_node(
            self,
            html,
            actions=[
                # Wide pan (> 250 Mb -> > 250 Mb) triggers ZERO restyles!
                {
                    "kind": "relayout_ev",
                    "ev": {"xaxis.range": [5_000_000, 275_000_000]},
                },
                # Single-chromosome search (chr1 = 210 Mb <= 250 Mb) triggers label packing immediately!
                {"kind": "search", "query": "chr1"},
                # Gene search for BRCA1 zooms into <= 250 Mb and populates labels via restyle!
                {"kind": "search", "query": "brca1"},
                # Hyphenated gene symbol search
                {"kind": "search", "query": "NKX2-1"},
                # PAR1 bare SHOX resolves to chrX (offset 270_000_000), chrY:SHOX resolves to chrY (offset 280_000_000)
                {"kind": "search", "query": "SHOX"},
                {"kind": "search", "query": "chrY:SHOX"},
                # Tightening |Z| >= 6.0 turns Gain & Loss segments neutral, recoloring gene traces via Plotly.react!
                {"kind": "set_z", "value": "6.0"},
                # Reset to Whole Genome (290 Mb > 250 Mb) clears labels!
                {"kind": "reset"},
            ],
        )
        self.assertEqual(out["unhandled"], [])
        self.assertEqual(out["errText"], "")

        calls = out["calls"]
        if not isinstance(calls, list):
            self.fail("Expected calls list")
        init_call = calls[0]
        self.assertEqual(
            init_call["layout"],
            {
                "xaxisAnchor": "y",
                "yaxisDomain": [0.36, 0.91],
                "yaxis2Domain": [0.93, 1],
                "yaxis3Domain": [0, 0.22],
            },
        )
        init_traces = {t["name"]: t for t in init_call["traces"]}
        # 2 neutral genes (NKX2-1 on chr17, SHOX on chrY) -> 2 * 4 = 8 pts
        self.assertEqual(init_traces["Genes (Neutral)"]["nPts"], 8)
        # 2 gain genes (PMP22, TEKT3) -> 2 * 4 = 8 pts, staggered across lanes 0.72 and 0.50
        self.assertEqual(init_traces["Genes (Gain)"]["nPts"], 8)
        self.assertEqual(
            init_traces["Genes (Gain)"]["yVals"],
            [0.72, 0.72, 0.72, None, 0.50, 0.50, 0.50, None],
        )
        # Hover text uses ONLY Plotly-supported SVG text tags (<b>, <br>), never raw <strong>!
        tag_re = re.compile(r"</?([a-zA-Z0-9]+)\b[^>]*>")
        allowed_plotly_tags = {
            "b",
            "i",
            "em",
            "sup",
            "sub",
            "s",
            "u",
            "br",
            "span",
            "a",
        }
        for trace_key in (
            "Genes (Neutral)",
            "Genes (Gain)",
            "Genes (Loss)",
            "Genes (Discordant)",
        ):
            for hover_txt in init_traces[trace_key]["textVals"] or []:
                if not hover_txt:
                    continue
                found_tags = {m.group(1).lower() for m in tag_re.finditer(hover_txt)}
                self.assertTrue(found_tags.issubset(allowed_plotly_tags))
                self.assertIn("<b>", hover_txt)
        # 1 loss gene (BRCA1) -> 4 pts
        self.assertEqual(init_traces["Genes (Loss)"]["nPts"], 4)
        # 1 discordant gene (SHOX on chrX) -> 4 pts
        self.assertEqual(init_traces["Genes (Discordant)"]["nPts"], 4)
        # Initial 290 Mb > 250 Mb -> 0 labels!
        self.assertEqual(init_traces["Gene Labels"]["nPts"], 0)

        # Check relayouts from chr1 + 4 gene searches + reset
        relayouts = out["relayouts"]
        if not isinstance(relayouts, list):
            self.fail("Expected relayouts list")
        self.assertEqual(len(relayouts), 6)
        self.assertEqual(relayouts[0]["xaxis.range"], [0, 210_000_000])
        # BRCA1 on chr17 (offset 210_000_000)
        self.assertEqual(relayouts[1]["xaxis.range"], [252_944_294, 253_225_483])
        # NKX2-1 on chr17 (offset 210_000_000)
        self.assertEqual(relayouts[2]["xaxis.range"], [239_900_000, 240_150_000])
        # Bare SHOX -> chrX (offset 270_000_000)
        self.assertEqual(relayouts[3]["xaxis.range"], [270_500_000, 270_760_000])
        # chrY:SHOX -> chrY (offset 280_000_000)
        self.assertEqual(relayouts[4]["xaxis.range"], [280_500_000, 280_760_000])
        # Reset -> [0, 290_000_000]
        self.assertEqual(relayouts[5]["xaxis.range"], [0, 290_000_000])

        # Restyles: 0 on initial wide pan, then chr1 + 4 zoomed searches + 1 reset = 6 restyles!
        restyles = out["restyles"]
        if not isinstance(restyles, list):
            self.fail("Expected restyles list")
        self.assertEqual(len(restyles), 6)
        self.assertEqual(restyles[1]["upd"]["text"], [["\u25c2 BRCA1"]])
        self.assertEqual(restyles[1]["upd"]["textfont.color"], [["#be123c"]])
        self.assertEqual(restyles[1]["upd"]["y"], [[0.735]])
        self.assertEqual(restyles[2]["upd"]["text"], [["NKX2-1 \u25b8"]])
        self.assertEqual(restyles[3]["upd"]["text"], [["SHOX \u25b8"]])
        self.assertEqual(restyles[3]["upd"]["textfont.color"], [["#7e22ce"]])
        # Verify updated Gain=blue / Loss=red gene trace colors and Mb span in hover text
        self.assertEqual(init_traces["Genes (Gain)"]["lineColor"], "#1d4ed8")
        self.assertEqual(init_traces["Genes (Loss)"]["lineColor"], "#c43c39")
        self.assertIn("Mb)", str(init_traces["Genes (Loss)"]["textVals"][0]))
        # Reset clears labels back to []
        self.assertEqual(restyles[5]["upd"]["text"], [[]])

        # After |Z| >= 6.0 react call: all segments fail tightened threshold, moving all 6 genes to Neutral!
        react_traces = {t["name"]: t for t in calls[1]["traces"]}
        self.assertEqual(react_traces["Genes (Gain)"]["nPts"], 0)
        self.assertEqual(react_traces["Genes (Loss)"]["nPts"], 0)
        self.assertEqual(react_traces["Genes (Discordant)"]["nPts"], 0)
        self.assertEqual(react_traces["Genes (Neutral)"]["nPts"], 24)

    def test_genes_without_cytobands_uses_yaxis2_and_aberrations_table_tsv_and_xss_safety(
        self,
    ) -> None:
        contig_lengths = {"chr1": 10_000_000}
        bins = (make_bin_result("autosomal", ("chr1",), [0], [2_000_000], 0.7, 5.0),)
        segs = (
            replace(
                SegmentResult("chr1", 100_000, 900_000, 0.7, 5.0, 1.0, 16, "gain"),
                copy_number=3,
                q_value=1e-4,
            ),
            replace(
                SegmentResult(
                    "chr1", 2_000_000, 2_500_000, -0.7, -4.5, 1.0, 10, "loss"
                ),
                copy_number=1,
                q_value=1e-4,
            ),
        )
        genes = (
            GeneInterval("chr1", 120_000, 180_000, "G1", "+"),
            GeneInterval("chr1", 200_000, 260_000, "G2", "+"),
            GeneInterval("chr1", 300_000, 360_000, "G3", "-"),
            GeneInterval("chr1", 400_000, 460_000, "G4", "+"),
            GeneInterval("chr1", 500_000, 560_000, "=EVIL<svg>", "-"),
            GeneInterval("chr1", 600_000, 660_000, "G6", "."),
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            html_path = Path(tmpdir) / "no_cyto_genes_plot.html"
            render_genome_plot(html_path, bins, segs, contig_lengths, genes=genes)
            html = html_path.read_text(encoding="utf-8")

        out = run_viewer_in_node(
            self,
            html,
            actions=[
                # Sort by genes ascending: 6-gene row first, 0-gene missing row ALWAYS last!
                {"kind": "sort", "key": "genes", "targetKind": "button"},
                {"kind": "click_id", "id": "ab-export-btn"},
            ],
        )
        self.assertEqual(out["unhandled"], [])
        self.assertEqual(
            out["calls"][0]["layout"],
            {
                "xaxisAnchor": "y",
                "yaxisDomain": [0.36, 1],
                "yaxis2Domain": [0, 0.22],
                "yaxis3Domain": None,
            },
        )
        # Missing-last sort order on Genes column: seg 0 (6 genes) before seg 1 (0 genes)
        self.assertEqual(out["rowSegIndices"], [0, 1])
        self.assertIn("G1, G2, G3, G4 (+2)", str(out["tbodyHtml"]))
        # XSS escaped in title tooltip and table HTML
        self.assertNotIn("<svg>", str(out["tbodyHtml"]))
        self.assertIn("&lt;svg&gt;", str(out["tbodyHtml"]))

        # TSV export contains gene_count + formula-sanitized genes column
        tsv_lines = str(out["tsvText"]).strip().splitlines()
        self.assertEqual(
            tsv_lines[0].split("\t")[:6],
            ["contig", "start", "end", "size_bp", "gene_count", "genes"],
        )
        row0_cols = tsv_lines[1].split("\t")
        self.assertEqual(row0_cols[4], "6")
        self.assertEqual(row0_cols[5], "G1,G2,G3,G4,=EVIL<svg>,G6")
        row1_cols = tsv_lines[2].split("\t")
        self.assertEqual(row1_cols[4], "0")
        self.assertEqual(row1_cols[5], "")

        # Degraded no-DecompressionStream mode still populates Genes column synchronously!
        degraded = run_viewer_in_node(
            self, html, mode="async", disable_decompression_stream=True
        )
        self.assertIn("G1, G2, G3, G4 (+2)", str(degraded["tbodyHtml"]))

    def test_four_lane_vertical_headroom_and_hover_tag_whitelist(self) -> None:
        contig_lengths = {"chr6": 12_000_000}
        bins = (
            make_bin_result(
                "autosomal", ("chr6",), [10_000_000], [11_000_000], 0.0, 0.0
            ),
        )
        segs = (SegmentResult("chr6", 10_000_000, 11_000_000, 0.0, 0.0, 1.0, 10, None),)
        # 2 same-lane genes 2 Mb apart (fit at 925 px drawable width, collide at 225 px drawable width!)
        # plus 4 overlapping genes at 10.4 Mb forcing all 4 lanes [0.72, 0.50, 0.28, 0.06]
        genes = (
            GeneInterval("chr6", 1_000_000, 1_040_000, "FOXC1", "+"),
            GeneInterval("chr6", 3_000_000, 3_040_000, "GMDS", "-"),
            GeneInterval("chr6", 10_400_000, 10_450_000, "TFAP2A", "-"),
            GeneInterval("chr6", 10_405_000, 10_455_000, "GCNT2", "+"),
            GeneInterval("chr6", 10_410_000, 10_460_000, "MAK", "-"),
            GeneInterval("chr6", 10_415_000, 10_465_000, "SYCP2L", "+"),
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            html_path = Path(tmpdir) / "chr6_lanes_plot.html"
            render_genome_plot(
                html_path,
                bins,
                segs,
                contig_lengths,
                cytobands=(Cytoband("chr6", 0, 12_000_000, "p24.2", "gneg"),),
                genes=genes,
            )
            html = html_path.read_text(encoding="utf-8")

        out = run_viewer_in_node(
            self,
            html,
            actions=[
                # Narrow container to 300 px (drawable x = 225 px) + autosize relayout repacks same-lane labels!
                {"kind": "set_plot_width", "width": 300, "height": 340},
                {"kind": "relayout_ev", "ev": {"autosize": True}},
                # Ultra-compact 160 px height (drawable y3 = 136 * 0.22 = 29.92 px) omits clipped/bar-colliding labels!
                {"kind": "set_plot_width", "width": 1000, "height": 160},
                {"kind": "relayout_ev", "ev": {"autosize": True}},
            ],
        )
        self.assertEqual(out["unhandled"], [])
        init_call = out["calls"][0]
        y3_dom = init_call["layout"]["yaxis3Domain"]
        self.assertEqual(y3_dom, [0, 0.22])
        traces = {t["name"]: t for t in init_call["traces"]}

        # Neutral trace has 6 genes * 4 entries (3 coords + null separator) -> 18 non-empty hover strings (>16, check via 4-gene slice or check non-nulls)
        # Since 6 * 4 = 24 > 16, snap() omits textVals > 16; verify hover tags on Gain/Loss traces in previous test and check all 6 labels here!
        lbl_trace = traces["Gene Labels"]
        self.assertEqual(
            lbl_trace["textVals"],
            [
                "FOXC1 \u25b8",
                "\u25c2 GMDS",
                "\u25c2 TFAP2A",
                "GCNT2 \u25b8",
                "\u25c2 MAK",
                "SYCP2L \u25b8",
            ],
        )
        lbl_ys = lbl_trace["yVals"] or []
        bar_ys = [0.72, 0.50, 0.28, 0.06]
        self.assertEqual(lbl_ys[2:], [y + 0.015 for y in bar_ys])

        # Subtract top + bottom plot margins (12 + 12 = 24 px when genes are active) from 340 px container
        h_genes = (340.0 - 24.0) * (y3_dom[1] - y3_dom[0])
        prev_bar_bot = -1.0
        for bar_y, lbl_y in zip(bar_ys, lbl_ys[2:], strict=True):
            bar_center = (1.0 - bar_y) * h_genes
            bar_top = bar_center - 1.75
            bar_bot = bar_center + 1.75
            # Plotly R() for mode="text", textposition="top center", size=10: baseline=-2.5px, cap=-10.5px
            baseline_px = (1.0 - lbl_y) * h_genes - 2.5
            cap_top_px = (1.0 - lbl_y) * h_genes - 10.5
            self.assertGreaterEqual(cap_top_px, 2.0)
            self.assertLessEqual(baseline_px, bar_top - 1.0)
            self.assertGreater(cap_top_px, prev_bar_bot)
            self.assertLess(bar_bot, h_genes)
            prev_bar_bot = bar_bot

        # Verify autosize relayouts invalidated the cache even with unchanged [0, 12_000_000] range!
        restyles = out["restyles"]
        if not isinstance(restyles, list):
            self.fail("Expected restyles list")
        self.assertEqual(len(restyles), 2)
        # At width=300 px (drawable x=225 px) and height=340 px (drawable y3=60.06 px):
        # FOXC1 and GMDS (both Lane 0, 37.5 px apart < ~55 px label width) collide so GMDS is pruned, while all 4 lanes at 10.4 Mb fit!
        narrow_labels = set(restyles[0]["upd"]["text"][0])
        self.assertIn("FOXC1 \u25b8", narrow_labels)
        self.assertNotIn("\u25c2 GMDS", narrow_labels)
        for sym in ("\u25c2 TFAP2A", "GCNT2 \u25b8", "\u25c2 MAK", "SYCP2L \u25b8"):
            self.assertIn(sym, narrow_labels)
        # At 200 px height (29.26 px drawable y3), overlapping/clipped labels are cleanly omitted
        self.assertEqual(restyles[1]["upd"]["text"], [[]])

    def test_cli_predict_custom_genes_flag_and_no_plot_warning(self) -> None:
        runner = CliRunner()
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            sample_path = write_synthetic_sample(
                root / "s.ccnv",
                [100, 100, 200, 200],
                contigs=["chr1"] * 4,
                bin_size=5_000,
            )
            ref_path = write_synthetic_reference(
                root / "ref.ccnv",
                make_reference_table(
                    branches=["autosomal"] * 4,
                    contigs=["chr1"] * 4,
                    starts=[0, 5_000, 10_000, 15_000],
                    ends=[5_000, 10_000, 15_000, 20_000],
                    contig_lengths={"chr1": 20_000},
                ),
            )
            gtf_path = root / "custom.gtf"
            gtf_path.write_text(
                'chr1\tsrc\tgene\t10001\t19500\t.\t+\t.\tgene_id "G_DUP"; gene_name "MYCN_LIKE";\n',
                encoding="utf-8",
            )
            out_prefix = root / "pred_out"
            res = runner.invoke(
                app,
                [
                    "predict",
                    str(sample_path),
                    str(ref_path),
                    "--prefix",
                    str(out_prefix),
                    "--genes",
                    str(gtf_path),
                    "--no-vcf",
                ],
            )
            self.assertEqual(res.exit_code, 0, msg=res.output)
            payload = extract_plot_payload(
                Path(f"{out_prefix}_plot.html").read_text(encoding="utf-8")
            )
            genes_obj = payload["genes"]
            if not isinstance(genes_obj, dict):
                self.fail("Expected genes payload dict")
            self.assertEqual(genes_obj["n"], 1)
            self.assertEqual(genes_obj["names"], "MYCN_LIKE")

            res_no_plot = runner.invoke(
                app,
                [
                    "predict",
                    str(sample_path),
                    str(ref_path),
                    "--prefix",
                    str(root / "no_plot_out"),
                    "--no-plot",
                    "--genes",
                    str(gtf_path),
                    "--no-vcf",
                ],
            )
            self.assertEqual(res_no_plot.exit_code, 0, msg=res_no_plot.output)
            self.assertIn(
                "--genes is ignored when --no-plot is set", res_no_plot.output
            )

    def test_compute_gene_labels_handles_50k_genes_quickly_with_identical_placement(
        self,
    ) -> None:
        node_bin = require_node_binary(self)
        gene_js = (
            files("ccnv.report")
            .joinpath("templates", "gene_track.js")
            .read_text(encoding="utf-8")
        )
        probe = (
            gene_js
            + """
const { performance } = require("perf_hooks");
const nContigs = 20, contigLen = 150000000;
const contigs = Array.from({ length: nContigs }, (_, i) => `chr${i + 1}`);
const lengths = Array.from({ length: nContigs }, () => contigLen);
const offsets = new Float64Array(nContigs);
for (let i = 1; i < nContigs; i++) offsets[i] = offsets[i - 1] + lengths[i - 1];
const contigMap = new Map();
contigs.forEach((c, i) => { contigMap.set(c, i); contigMap.set(String(i + 1), i); });

const nGenes = 50000;
const gC = new Uint16Array(nGenes + 2);
const gS = new Uint32Array(nGenes + 2);
const gE = new Uint32Array(nGenes + 2);
const names = new Array(nGenes + 2);
const strands = new Array(nGenes + 2);
let seed = 1337;
const nextRand = () => { seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 4294967296; };

for (let i = 0; i < nGenes; i++) {
  const ci = Math.floor((i * nContigs) / nGenes);
  const base = Math.floor(nextRand() * (contigLen - 120000));
  const span = 5000 + Math.floor(nextRand() * 95000);
  gC[i] = ci;
  gS[i] = base;
  gE[i] = base + span;
  names[i] = `GENE_${i}`;
  strands[i] = (i % 3 === 0) ? "+" : ((i % 3 === 1) ? "-" : ".");
}
gC[nGenes] = 0; gS[nGenes] = contigLen - 30000; gE[nGenes] = contigLen + 90000;
names[nGenes] = "OVERHANG_CHR1"; strands[nGenes] = "+";
gC[nGenes + 1] = 0; gS[nGenes + 1] = contigLen + 15000; gE[nGenes + 1] = contigLen + 45000;
names[nGenes + 1] = "OOB_CHR1"; strands[nGenes + 1] = "-";

const enc = arr => Buffer.from(arr.buffer, arr.byteOffset, arr.byteLength).toString("base64");
const b64 = (s, T) => {
  const buf = Buffer.from(s, "base64");
  return new T(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength));
};
const D = {
  contigs, lengths,
  genes: { n: nGenes + 2, c: enc(gC), s: enc(gS), e: enc(gE), st: strands.join(""), names: names.join("\\n") }
};
const track = initGeneTrack({
  D, b64, offsets, escHtml: s => String(s),
  stripChr: s => String(s).toLowerCase().replace(/^chr/, ""),
  contigMap, fmtInt: n => String(n), fmtSpanMb: (s, e) => `${((e - s) / 1e6).toFixed(2)} Mb`
});
const activeSegs = new Map([
  [3, [
    { s: 21000000, e: 23500000, activeCall: "gain", isDisc: false },
    { s: 26000000, e: 28000000, activeCall: "loss", isDisc: false },
    { s: 29000000, e: 29800000, activeCall: null, isDisc: true }
  ]]
]);
const plotEl = { clientWidth: 1000, clientHeight: 500, _fullLayout: { xaxis: { _length: 925 }, yaxis3: { _length: 95 } } };
const restyles = [];
global.Plotly = { restyle(_el, upd) { restyles.push(upd); return Promise.resolve(); } };

const winStart = offsets[3] + 20000000, winEnd = winStart + 10000000;
track.buildGeneTraces(activeSegs, [0, offsets[nContigs - 1] + contigLen], "y3", plotEl);
track.computeGeneLabels([winStart + 1000, winEnd + 1000], 925, 95);
const t0 = performance.now();
const directLbl = track.computeGeneLabels([winStart, winEnd], 925, 95);
const elapsedMs = performance.now() - t0;
track.syncGeneLabelsForRange(plotEl, [winStart, winEnd], 4);
const placed = restyles[0];

const LANE_Y = [0.72, 0.50, 0.28, 0.06];
const LABEL_COLOR = { neutral: "#1e293b", gain: "#1d4ed8", loss: "#be123c", disc: "#7e22ce" };
const byC = new Map();
for (let i = 0; i < nGenes + 2; i++) {
  const ci = gC[i], cLen = lengths[ci];
  const s = Math.max(0, Math.min(cLen, gS[i])), e = Math.max(0, Math.min(cLen, gE[i]));
  if (e <= s) continue;
  if (!byC.has(ci)) byC.set(ci, []);
  byC.get(ci).push({ ci, s, e, name: names[i], st: strands[i] });
}
const allOracle = [];
for (let ci = 0; ci < nContigs; ci++) {
  const arr = byC.get(ci) || [];
  arr.sort((a, b) => (a.s - b.s) || (a.e - b.e) || a.name.localeCompare(b.name));
  const laneEnds = [-Infinity, -Infinity, -Infinity, -Infinity];
  for (const item of arr) {
    let lane = -1;
    for (let l = 0; l < 4; l++) { if (item.s >= laneEnds[l]) { lane = l; break; } }
    if (lane < 0) { lane = 0; for (let l = 1; l < 4; l++) if (laneEnds[l] < laneEnds[lane]) lane = l; }
    laneEnds[lane] = item.e + Math.max(50000, Math.round((item.e - item.s) * 0.2));
    let state = "neutral", bestOv = 0;
    for (const seg of (activeSegs.get(ci) || [])) {
      if (seg.s >= item.e) break;
      if (seg.e <= item.s) continue;
      if (seg.isDisc) { state = "disc"; break; }
      const ov = Math.min(item.e, seg.e) - Math.max(item.s, seg.s);
      if (ov > bestOv) { bestOv = ov; state = seg.activeCall; }
    }
    const dispLabel = item.st === "+" ? `${item.name} \u25b8` : (item.st === "-" ? `\u25c2 ${item.name}` : item.name);
    allOracle.push({
      ci, s: item.s, e: item.e, x0: offsets[ci] + item.s, x1: offsets[ci] + item.e,
      xMid: offsets[ci] + 0.5 * (item.s + item.e), lane, y: LANE_Y[lane],
      dispLabel, rawLabelLen: item.name.length + (item.st === "." ? 0 : 2), state
    });
  }
}
const oracleCompute = (xLo, xHi, wPx, hPx) => {
  const pxPerBp = wPx / (xHi - xLo);
  const vis = allOracle.filter(g => g.x1 >= xLo && g.x0 <= xHi);
  const res = [[], [], [], []], acc = [];
  const tryP = g => {
    const lblY = g.y + 0.015, basePx = (1 - lblY) * hPx - 2.5, capTopPx = (1 - lblY) * hPx - 10.5;
    if (capTopPx < 0.5 || basePx > (1 - g.y) * hPx - 1.75) return;
    const halfW = (((g.rawLabelLen * 6.5) + 10) * 0.5) / pxPerBp;
    const cMin = Math.max(xLo, offsets[g.ci]), cMax = Math.min(xHi, offsets[g.ci] + lengths[g.ci]);
    const cx = (cMax - cMin) <= 2 * halfW ? 0.5 * (cMin + cMax) : Math.max(cMin + halfW, Math.min(cMax - halfW, g.xMid));
    const a0 = cx - halfW, a1 = cx + halfW;
    for (let u = 0; u < g.lane; u++) {
      const uCenter = (1 - LANE_Y[u]) * hPx;
      if (capTopPx < uCenter + 1.75 && basePx > uCenter - 1.75) {
        if (vis.some(ug => ug.lane === u && ug.x1 >= a0 && ug.x0 <= a1)) return;
      }
    }
    if (res[g.lane].some(sl => a0 < sl[1] && a1 > sl[0])) return;
    res[g.lane].push([a0, a1]);
    acc.push({ g, cx });
  };
  vis.forEach(g => { if (g.state !== "neutral") tryP(g); });
  vis.forEach(g => { if (g.state === "neutral") tryP(g); });
  acc.sort((a, b) => a.cx - b.cx);
  return {
    x: acc.map(a => a.cx), y: acc.map(a => a.g.y + 0.015),
    text: acc.map(a => a.g.dispLabel), colors: acc.map(a => LABEL_COLOR[a.g.state] || LABEL_COLOR.neutral),
    nonOverlapping: res.every(slots => {
      const s = [...slots].sort((a, b) => a[0] - b[0]);
      return s.every((iv, idx) => idx === 0 || s[idx - 1][1] <= iv[0]);
    })
  };
};
const expected = oracleCompute(winStart, winEnd, 925, 95);

restyles.length = 0;
track.syncGeneLabelsForRange(plotEl, [offsets[1] + 5000, offsets[1] + 100000], 4);
const chr2Labels = restyles[0].text[0];

process.stdout.write(JSON.stringify({
  elapsedMs,
  labelCount: directLbl.text.length,
  sameX: JSON.stringify(directLbl.x) === JSON.stringify(expected.x) && JSON.stringify(placed.x[0]) === JSON.stringify(expected.x),
  sameY: JSON.stringify(directLbl.y) === JSON.stringify(expected.y),
  sameText: JSON.stringify(directLbl.text) === JSON.stringify(expected.text) && JSON.stringify(placed.text[0]) === JSON.stringify(expected.text),
  sameColors: JSON.stringify(directLbl.colors) === JSON.stringify(expected.colors),
  nonOverlapping: expected.nonOverlapping,
  chr2HasChr1Leak: chr2Labels.some(t => t.includes("OVERHANG_CHR1") || t.includes("OOB_CHR1")),
  chr2SegLeak: track.resolveSegmentGenes(1, 0, 100000).some(n => n === "OVERHANG_CHR1" || n === "OOB_CHR1")
}));
"""
        )
        proc = subprocess.run(
            [node_bin, "-e", probe], text=True, capture_output=True, check=True
        )
        res = json.loads(proc.stdout)
        self.assertLess(float(res["elapsedMs"]), 50.0)
        self.assertGreater(int(res["labelCount"]), 10)
        self.assertTrue(bool(res["nonOverlapping"]))
        self.assertFalse(bool(res["chr2HasChr1Leak"]))
        self.assertFalse(bool(res["chr2SegLeak"]))
        self.assertTrue(bool(res["sameText"]))
        self.assertTrue(bool(res["sameX"]))
        self.assertTrue(bool(res["sameY"]))
        self.assertTrue(bool(res["sameColors"]))

    def test_relayout_coalesces_gene_label_restyles_via_raf_and_cancels_on_viewport_jump(
        self,
    ) -> None:
        node_bin = require_node_binary(self)
        contig_lengths = {"chr1": 20_000_000}
        bins = (make_bin_result("autosomal", ("chr1",), [0], [20_000_000], 0.0, 0.0),)
        genes = (
            GeneInterval("chr1", 1_000_000, 1_050_000, "GENE_A", "+"),
            GeneInterval("chr1", 8_000_000, 8_050_000, "GENE_B", "+"),
            GeneInterval("chr1", 15_000_000, 15_050_000, "GENE_C", "-"),
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            html_path = Path(tmpdir) / "raf_coalesce_plot.html"
            render_genome_plot(html_path, bins, (), contig_lengths, genes=genes)
            html = html_path.read_text(encoding="utf-8")

        payload_match = re.search(
            r'<script id="ccnv-data"[^>]*>(.*?)</script>', html, re.DOTALL
        )
        script_matches = re.findall(r"<script>(.*?)</script>", html, re.DOTALL)
        if payload_match is None or not script_matches:
            self.fail("Missing viewer scripts in HTML")

        probe = """
const fs = require("fs"), vm = require("vm");
const input = JSON.parse(fs.readFileSync(0, "utf8"));
const mkEl = id => ({
  id, value: "", textContent: "", innerHTML: "", className: "", style: {}, disabled: false,
  clientWidth: 1000, clientHeight: 500, listeners: {}, plotListeners: {},
  classList: { toggle() {}, add() {}, remove() {}, contains: () => false },
  addEventListener(ev, fn) { (this.listeners[ev] ||= []).push(fn); },
  on(ev, fn) { (this.plotListeners[ev] ||= []).push(fn); },
  blur() {}, setAttribute() {}, getAttribute: () => null, querySelector: () => null, querySelectorAll: () => []
});
const els = new Map();
for (const id of ["ccnv-data", "plot", "coord-input", "z-input", "r-input", "ymin-input", "ymax-input", "y-reset-btn", "search-form", "reset-btn", "search-err", "bin-tooltip", "ab-thead", "ab-tbody", "aberrations-panel", "ab-toggle-btn", "ab-export-btn", "ab-resize-handle", "ab-filter-all", "ab-filter-gain", "ab-filter-loss", "ab-filter-disc", "ab-custom-badge"]) {
  els.set(id, mkEl(id));
}
els.get("ccnv-data").textContent = input.payload;
const restyles = [], rafQueue = new Map();
let nextRafId = 0, cancelledIds = [];
const syncFl = el => {
  const rng = el.layout?.xaxis?.range || [0, 20000000];
  el._fullLayout = { xaxis: { range: [...rng], _offset: 55, _length: 925 }, yaxis2: { _offset: 380, _length: 95 } };
};
const ctx = {
  Buffer, Uint8Array, Uint16Array, Uint32Array, Int8Array, Float32Array, Float64Array,
  Math, Number, String, Boolean, Array, Map, Set, Object, JSON, RegExp, Promise, Error,
  parseFloat, parseInt, isNaN, isFinite, innerHeight: 900,
  atob: s => Buffer.from(s, "base64").toString("binary"),
  setTimeout: fn => { fn(); return 1; }, clearTimeout: () => {},
  addEventListener() {}, removeEventListener() {},
  requestAnimationFrame: fn => { const id = nextRafId++; rafQueue.set(id, fn); return id; },
  cancelAnimationFrame: id => { cancelledIds.push(id); rafQueue.delete(id); },
  Plotly: {
    newPlot(el, _tr, lay) { el.layout = lay; syncFl(el); return Promise.resolve(el); },
    react(el, _tr, lay) { el.layout = lay; syncFl(el); return Promise.resolve(el); },
    relayout(el, upd) { if (upd["xaxis.range"]) { el.layout.xaxis.range = upd["xaxis.range"]; syncFl(el); } return Promise.resolve(el); },
    restyle(_el, upd) { restyles.push(upd); return Promise.resolve(_el); },
    Plots: { resize() { return Promise.resolve(); } }
  },
  document: { activeElement: null, getElementById: id => els.get(id) || null, querySelector: () => null, createElement: () => mkEl(""), body: mkEl("body"), head: { appendChild: x => x } }
};
ctx.window = ctx; ctx.globalThis = ctx;
vm.createContext(ctx); vm.runInContext(input.script, ctx);
(async () => {
  await Promise.resolve(); await Promise.resolve();
  const pEl = els.get("plot");
  const fireRelayout = rng => {
    pEl.layout.xaxis.range = rng; syncFl(pEl);
    for (const fn of pEl.plotListeners.plotly_relayout || []) fn({ "xaxis.range": rng });
  };
  fireRelayout([0, 3000000]);
  fireRelayout([3000000, 6000000]);
  fireRelayout([6000000, 10000000]);
  fireRelayout([13000000, 17000000]);
  const restylesBeforeFlush = restyles.length;
  const queuedCount = rafQueue.size;
  for (const [id, fn] of [...rafQueue.entries()]) { rafQueue.delete(id); fn(16); }
  const restylesAfterFlush = restyles.length;
  const flushedLabels = restyles[0]?.text?.[0] || [];

  restyles.length = 0;
  fireRelayout([13000000, 18000000]);
  els.get("coord-input").value = "chr1:0-3000000";
  for (const fn of els.get("search-form").listeners.submit || []) fn({});
  const queuedAfterJump = rafQueue.size;
  for (const [id, fn] of [...rafQueue.entries()]) { rafQueue.delete(id); fn(32); }
  const afterJumpLabels = restyles[restyles.length - 1]?.text?.[0] || [];

  fireRelayout([13000000, 18000000]);
  for (const fn of els.get("ab-toggle-btn").listeners.click || []) fn({});
  const queuedAfterResize = rafQueue.size;
  await Promise.resolve();

  fireRelayout([13000000, 18000000]);
  els.get("z-input").value = "4.0";
  for (const fn of els.get("z-input").listeners.input || []) fn({});
  const queuedAfterReact = rafQueue.size;

  process.stdout.write(JSON.stringify({
    restylesBeforeFlush, queuedCount, restylesAfterFlush, flushedLabels,
    queuedAfterJump, afterJumpLabels, queuedAfterResize, queuedAfterReact, cancelCount: cancelledIds.length
  }));
})();
"""
        proc = subprocess.run(
            [node_bin, "-e", probe],
            input=json.dumps(
                {"payload": payload_match.group(1), "script": script_matches[-1]}
            ),
            text=True,
            capture_output=True,
            check=True,
        )
        res = json.loads(proc.stdout)
        self.assertEqual(res["restylesBeforeFlush"], 0)
        self.assertEqual(res["queuedCount"], 1)
        self.assertEqual(res["restylesAfterFlush"], 1)
        self.assertEqual(res["flushedLabels"], ["\u25c2 GENE_C"])
        self.assertEqual(res["queuedAfterJump"], 0)
        self.assertEqual(res["afterJumpLabels"], ["GENE_A \u25b8"])
        self.assertEqual(res["queuedAfterResize"], 0)
        self.assertEqual(res["queuedAfterReact"], 0)
        self.assertGreaterEqual(int(res["cancelCount"]), 3)


if __name__ == "__main__":
    unittest.main()
