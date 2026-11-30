"""Unit and Node integration tests for the interactive HTML aberrations table."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
import unittest
from dataclasses import replace
from html.parser import HTMLParser
from pathlib import Path

from helpers import make_bin_result

from ccnv.models import Cytoband
from ccnv.models.results import (
    FetalFractionResult,
    SCAResult,
    SegmentResult,
)
from ccnv.report.html import render_genome_plot


class _IdCollector(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.ids: list[str] = []

    def handle_starttag(self, _tag: str, attrs: list[tuple[str, str | None]]) -> None:
        for key, val in attrs:
            if key == "id" and val:
                self.ids.append(val)


def _extract_payload(html: str) -> dict[str, object]:
    match = re.search(
        r'<script id="ccnv-data" type="application/json">(.*?)</script>',
        html,
        re.DOTALL,
    )
    if match is None:
        raise AssertionError("ccnv-data JSON payload not found in HTML")
    loaded = json.loads(match.group(1))
    if not isinstance(loaded, dict):
        raise TypeError("ccnv-data JSON payload is not an object")
    return loaded


def _run_table_harness_in_node(
    html: str,
    *,
    actions: list[dict[str, object]] | None = None,
) -> dict[str, object] | None:
    node_bin = shutil.which("node")
    if node_bin is None:
        return None
    payload_match = re.search(
        r'<script id="ccnv-data" type="application/json">(.*?)</script>',
        html,
        re.DOTALL,
    )
    script_matches = re.findall(r"<script>(.*?)</script>", html, re.DOTALL)
    if payload_match is None or not script_matches:
        raise AssertionError("Expected ccnv-data and main script in HTML")
    collector = _IdCollector()
    collector.feed(html)

    harness = """
const fs = require("fs"), vm = require("vm");
const input = JSON.parse(fs.readFileSync(0, "utf8"));
const elements = new Map();
const downloads = [];
let resizeCalls = 0;

const mkEl = (id, textContent = "") => ({
  id, value: "", textContent, innerHTML: "", className: "", style: {},
  disabled: false, attrs: {}, listeners: {}, dataset: {},
  layout: { xaxis: { range: [0, 1] } },
  addEventListener(ev, fn) { (this.listeners[ev] ||= []).push(fn); },
  setAttribute(k, v) { this.attrs[k] = String(v); },
  getAttribute(k) { return Object.prototype.hasOwnProperty.call(this.attrs, k) ? this.attrs[k] : null; },
  click() {
    if (this.download) downloads.push({ download: this.download, href: this.href });
    for (const fn of this.listeners.click || []) fn({});
  },
  remove() {},
  on() {},
});

for (const id of input.ids) elements.set(id, mkEl(id));
if (elements.has("ccnv-data")) elements.get("ccnv-data").textContent = input.payload;
const panel = elements.get("aberrations-panel");
if (panel) panel.className = "ab-panel";

const relayouts = [];
let lastBlobText = "";

class MockBlob {
  constructor(parts, opts) {
    this.textVal = parts.map(p => String(p)).join("");
    this.type = opts && opts.type ? opts.type : "";
    lastBlobText = this.textVal;
  }
}

const ctx = {
  Buffer, Uint8Array, Uint16Array, Uint32Array, Int8Array, Float32Array, Float64Array,
  Math, Number, String, Boolean, Array, Map, Set, Object, JSON, RegExp,
  parseFloat, parseInt, isNaN, isFinite,
  Blob: MockBlob,
  URL: {
    createObjectURL: () => "blob:ccnv-tsv",
    revokeObjectURL: () => {},
  },
  atob: s => Buffer.from(s, "base64").toString("binary"),
  setTimeout: fn => { fn(); return 1; },
  clearTimeout: () => {},
  document: {
    getElementById: id => elements.get(id) || null,
    createElement: tag => {
      const el = mkEl("");
      el.tagName = String(tag).toUpperCase();
      return el;
    },
    body: { appendChild: el => el, removeChild: el => el },
    head: { appendChild: el => el },
  },
  Plotly: {
    newPlot(el, _tr, lay) { el.layout = lay; return { then: f => f && f() }; },
    react() {},
    relayout(_el, upd) { relayouts.push(upd); },
    Plots: { resize() { resizeCalls += 1; } },
  },
};
ctx.window = ctx;
vm.runInNewContext(input.script, ctx);

for (const act of input.actions || []) {
  if (act.kind === "set_z") {
    elements.get("z-input").value = String(act.value);
    for (const fn of elements.get("z-input").listeners.input || []) fn({});
  } else if (act.kind === "set_r") {
    elements.get("r-input").value = String(act.value);
    for (const fn of elements.get("r-input").listeners.input || []) fn({});
  } else if (act.kind === "click_id") {
    const el = elements.get(act.id);
    if (el) for (const fn of el.listeners.click || []) fn({});
  } else if (act.kind === "sort") {
    const thead = elements.get("ab-thead");
    for (const fn of thead.listeners.click || []) {
      fn({ target: { dataset: { sort: act.key } } });
    }
  } else if (act.kind === "click_row") {
    const tbody = elements.get("ab-tbody");
    for (const fn of tbody.listeners.click || []) {
      fn({ target: { dataset: { segIdx: String(act.segIdx) } } });
    }
  }
}

const rowIds = [];
const tbodyHtml = elements.has("ab-tbody") ? elements.get("ab-tbody").innerHTML : "";
const rowRe = /<tr[^>]*data-seg-idx="(\\d+)"[^>]*>/g;
let m;
while ((m = rowRe.exec(tbodyHtml)) !== null) rowIds.push(Number(m[1]));

process.stdout.write(JSON.stringify({
  panelClass: panel ? panel.className : "",
  toggleText: elements.has("ab-toggle-btn") ? elements.get("ab-toggle-btn").textContent : "",
  toggleExpanded: elements.has("ab-toggle-btn") ? elements.get("ab-toggle-btn").getAttribute("aria-expanded") : null,
  customBadgeDisplay: elements.has("ab-custom-badge") ? (elements.get("ab-custom-badge").style.display || "") : "",
  exportDisabled: elements.has("ab-export-btn") ? Boolean(elements.get("ab-export-btn").disabled) : null,
  theadHtml: elements.has("ab-thead") ? elements.get("ab-thead").innerHTML : "",
  tbodyHtml,
  rowSegIndices: rowIds,
  filterAllText: elements.has("ab-filter-all") ? elements.get("ab-filter-all").textContent : "",
  filterGainText: elements.has("ab-filter-gain") ? elements.get("ab-filter-gain").textContent : "",
  filterLossText: elements.has("ab-filter-loss") ? elements.get("ab-filter-loss").textContent : "",
  filterDiscDisplay: elements.has("ab-filter-disc") ? (elements.get("ab-filter-disc").style.display || "") : "",
  filterDiscText: elements.has("ab-filter-disc") ? elements.get("ab-filter-disc").textContent : "",
  relayouts,
  resizeCalls,
  downloads,
  tsvText: lastBlobText,
}));
"""
    proc = subprocess.run(
        [node_bin, "-e", harness],
        input=json.dumps(
            {
                "ids": collector.ids,
                "payload": payload_match.group(1),
                "script": script_matches[-1],
                "actions": actions or [],
            }
        ),
        text=True,
        capture_output=True,
        check=True,
    )
    loaded = json.loads(proc.stdout)
    if not isinstance(loaded, dict):
        raise TypeError("Expected JSON object from Node table harness")
    return loaded


class TestHtmlAberrationsTable(unittest.TestCase):
    def test_zero_calls_auto_collapses_panel_and_disables_export(self) -> None:
        bins = (
            make_bin_result(
                "autosomal", ("chr1", "chr1"), [0, 50_000], [50_000, 100_000], 0.0, 0.2
            ),
        )
        segs = (
            replace(
                SegmentResult("chr1", 0, 100_000, 0.01, 0.2, 1.0, 2, None),
                copy_number=2,
                q_value=float("nan"),
            ),
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            html_path = Path(tmpdir) / "empty_calls_plot.html"
            render_genome_plot(html_path, bins, segs, {"chr1": 100_000})
            html = html_path.read_text(encoding="utf-8")

        payload = _extract_payload(html)
        self.assertEqual(payload["segment_cns"], [2])
        self.assertEqual(payload["segment_qvals"], [1.0])
        self.assertNotIn("segment_mosaic_fracs", payload)

        out = _run_table_harness_in_node(html)
        if out is None:
            self.assertIn('id="aberrations-panel"', html)
            return
        self.assertIn("collapsed", str(out["panelClass"]))
        self.assertEqual(out["toggleExpanded"], "false")
        self.assertIn("Aberrations (0)", str(out["toggleText"]))
        self.assertTrue(out["exportDisabled"])
        self.assertEqual(out["rowSegIndices"], [])
        self.assertNotIn("Cytoband", str(out["theadHtml"]))

    def test_germline_table_cytoband_spans_sorting_zoom_toggle_and_tsv_export(
        self,
    ) -> None:
        contig_lengths = {"chr1": 2_000_000, "chr17": 5_000_000}
        bins = (
            make_bin_result(
                "autosomal",
                ("chr1", "chr17"),
                [0, 0],
                [2_000_000, 5_000_000],
                [0.0, 0.58],
                [0.1, 6.4],
            ),
        )
        segs = (
            replace(
                SegmentResult("chr1", 0, 500_000, 0.02, 0.3, 1.0, 100, None),
                copy_number=2,
                q_value=0.85,
            ),
            replace(
                SegmentResult("chr1", 600_000, 800_000, -0.95, -5.2, 1.0, 40, "loss"),
                copy_number=1,
                q_value=0.0012,
            ),
            replace(
                SegmentResult(
                    "chr17", 1_000_000, 3_000_000, 1.12, 9.8, 1.0, 400, "gain"
                ),
                copy_number=4,
                q_value=1.2e-7,
            ),
        )
        cytobands = (
            Cytoband("chr1", 0, 1_000_000, "p36.33", "gneg"),
            Cytoband("chr17", 500_000, 1_800_000, "p12", "gpos50"),
            Cytoband("chr17", 1_800_000, 3_500_000, "p11.2", "gneg"),
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            html_path = Path(tmpdir) / "germline_table_plot.html"
            render_genome_plot(
                html_path,
                bins,
                segs,
                contig_lengths,
                cytobands=cytobands,
                sample_name="GERM_01",
            )
            html = html_path.read_text(encoding="utf-8")

        payload = _extract_payload(html)
        self.assertEqual(payload["segment_cns"], [2, 1, 4])

        out = _run_table_harness_in_node(
            html,
            actions=[
                {"kind": "sort", "key": "size"},
                {"kind": "sort", "key": "size"},
                {"kind": "click_row", "segIdx": 2},
                {"kind": "click_id", "id": "ab-export-btn"},
                {"kind": "click_id", "id": "ab-toggle-btn"},
            ],
        )
        if out is None:
            return
        self.assertIn("collapsed", str(out["panelClass"]))
        self.assertEqual(out["resizeCalls"], 1)
        self.assertEqual(out["customBadgeDisplay"], "none")
        self.assertFalse(out["exportDisabled"])
        self.assertEqual(out["filterAllText"], "All (2)")
        self.assertEqual(out["filterGainText"], "Gain (1)")
        self.assertEqual(out["filterLossText"], "Loss (1)")
        self.assertEqual(out["filterDiscDisplay"], "none")
        self.assertIn("Cytoband", str(out["theadHtml"]))
        tbody = str(out["tbodyHtml"])
        self.assertIn("1p36.33", tbody)
        self.assertIn("17p12-p11.2", tbody)
        self.assertIn("4+", tbody)
        self.assertEqual(out["rowSegIndices"], [2, 1])
        # Segment 2 on chr17 [1_000_000, 3_000_000] (span 2 Mb -> pad 1 Mb -> [0, 4_000_000] + chr1 offset 2_000_000)
        self.assertEqual(out["relayouts"], [{"xaxis.range": [2_000_000, 6_000_000]}])
        self.assertEqual(
            out["downloads"],
            [{"download": "GERM_01_aberrations.tsv", "href": "blob:ccnv-tsv"}],
        )
        tsv_lines = str(out["tsvText"]).strip().splitlines()
        self.assertEqual(len(tsv_lines), 3)
        self.assertIn("cytoband", tsv_lines[0])
        self.assertTrue(
            tsv_lines[1].startswith(
                "chr17\t1000000\t3000000\t2000000\t17p12-p11.2\tgain\t4+"
            )
        )

    def test_threshold_coupling_cn_safeguard_prenatal_columns_filters_and_xss(
        self,
    ) -> None:
        bins = (
            make_bin_result(
                "autosomal",
                ("chr1", "chr1"),
                [0, 100_000],
                [100_000, 200_000],
                0.0,
                0.0,
            ),
        )
        segs = (
            replace(
                SegmentResult("chr1", 0, 100_000, 0.18, 2.4, 1.0, 20, None),
                copy_number=2,
                q_value=0.12,
            ),
            replace(
                SegmentResult("chr1", 100_000, 200_000, -0.35, -4.8, 1.0, 2, "loss"),
                copy_number=1,
                q_value=0.0004,
                expected_ratio=-0.09,
                implied_ff=0.38,
                discordant=True,
                discordance_reason="SUPER_FETAL_<script>alert(1)</script>",
                origin_call="PLACENTAL_MOSAIC<img src=x>",
                mosaic_fraction=0.425,
            ),
        )
        cytobands = (Cytoband("chr1", 0, 200_000, "q21<b>evil</b>", "gpos25"),)
        prenatal = FetalFractionResult(
            "F",
            0.12,
            "FFA",
            None,
            0.12,
            0.12,
            1.0,
            0.0,
            0.004,
            SCAResult("XX", False, 0.99, 0.0),
            effective_ff=0.12,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            html_path = Path(tmpdir) / "prenatal_table_plot.html"
            render_genome_plot(
                html_path,
                bins,
                segs,
                {"chr1": 500_000},
                cytobands=cytobands,
                z_threshold=3.0,
                prenatal_result=prenatal,
            )
            html = html_path.read_text(encoding="utf-8")

        payload = _extract_payload(html)
        self.assertEqual(payload["segment_mosaic_fracs"], [None, 0.425])

        initial = _run_table_harness_in_node(html)
        if initial is None:
            return
        self.assertNotIn("collapsed", str(initial["panelClass"]))
        self.assertEqual(initial["rowSegIndices"], [1])
        self.assertEqual(initial["filterDiscText"], "Discordant (1)")
        tbody0 = str(initial["tbodyHtml"])
        self.assertNotIn("<script>alert(1)</script>", tbody0)
        self.assertNotIn("<img src=x>", tbody0)
        self.assertNotIn("<b>evil</b>", tbody0)
        self.assertIn("42.5%", tbody0)
        self.assertIn("38.0%", tbody0)

        lowered = _run_table_harness_in_node(
            html,
            actions=[
                {"kind": "set_z", "value": 2.0},
                {"kind": "click_id", "id": "ab-filter-gain"},
            ],
        )
        if lowered is None:
            return
        self.assertEqual(lowered["customBadgeDisplay"], "inline-flex")
        self.assertEqual(lowered["filterAllText"], "All (2)")
        self.assertEqual(lowered["rowSegIndices"], [0])
        # Promoted neutral segment 0 must display em-dash '—' rather than stale CN=2
        self.assertIn('<td class="ab-cn">\u2014</td>', str(lowered["tbodyHtml"]))
        self.assertNotIn('<td class="ab-cn">2</td>', str(lowered["tbodyHtml"]))
