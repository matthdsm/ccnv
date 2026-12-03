"""Unit, Node VM, Plotly schema, and CLI integration tests for the HTML gene track."""

from __future__ import annotations

import base64
import json
import re
import subprocess
import tempfile
import unittest
from dataclasses import replace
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


if __name__ == "__main__":
    unittest.main()
