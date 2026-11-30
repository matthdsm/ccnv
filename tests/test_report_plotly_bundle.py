"""Unit and Node integration tests for the vendored gzipped Plotly HTML bundle."""

from __future__ import annotations

import base64
import gzip
import json
import re
import shutil
import subprocess
import tempfile
import unittest
from html.parser import HTMLParser
from pathlib import Path

from helpers import make_bin_result

from ccnv.models import Cytoband
from ccnv.models.results import SegmentResult
from ccnv.report import PLOTLY_BUNDLE_RESOURCE, PLOTLY_VERSION
from ccnv.report.html import _load_plotly_gz_b64, render_genome_plot


class _ExternalUrlCollector(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.external_refs: list[tuple[str, str, str]] = []
        self.ids: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        for key, val in attrs:
            if key == "id" and val:
                self.ids.append(val)
            if key in {"src", "href", "data", "action"} and val is not None:
                stripped = val.strip().lower()
                if stripped.startswith(("http://", "https://", "//")):
                    self.external_refs.append((tag, key, val))


def _extract_bundle_b64(html: str) -> str:
    match = re.search(
        r'<script id="plotly-bundle-gz" type="application/octet-stream">(.*?)</script>',
        html,
        re.DOTALL,
    )
    if match is None:
        raise AssertionError("plotly-bundle-gz script tag not found in HTML")
    return match.group(1).strip()


def _run_async_viewer_in_node(
    html: str,
    *,
    bundle_override_b64: str | None = None,
    disable_decompression_stream: bool = False,
) -> dict[str, object] | None:
    node_bin = shutil.which("node")
    if node_bin is None:
        return None
    payload_match = re.search(
        r'<script id="ccnv-data" type="application/json">(.*?)</script>',
        html,
        re.DOTALL,
    )
    bundle_b64 = (
        bundle_override_b64
        if bundle_override_b64 is not None
        else _extract_bundle_b64(html)
    )
    script_matches = re.findall(r"<script>(.*?)</script>", html, re.DOTALL)
    if payload_match is None or not script_matches:
        raise AssertionError("Expected ccnv-data and main script in HTML")
    collector = _ExternalUrlCollector()
    collector.feed(html)

    harness = """
const fs = require("fs"), vm = require("vm");
const input = JSON.parse(fs.readFileSync(0, "utf8"));
const unhandled = [];
process.on("unhandledRejection", err => unhandled.push(String(err)));

const elements = new Map();
const appendedScripts = [];
const mkEl = (id, textContent = "") => ({
  id, value: "", textContent, innerHTML: "", className: "", style: {},
  removed: false,
  layout: { xaxis: { range: [0, 1] } }, listeners: {},
  addEventListener(ev, fn) { (this.listeners[ev] ||= []).push(fn); },
  on() {},
  remove() { this.removed = true; this.textContent = ""; elements.delete(this.id); },
});
for (const id of input.ids) elements.set(id, mkEl(id));
if (elements.has("ccnv-data")) elements.get("ccnv-data").textContent = input.payload;
if (elements.has("plotly-bundle-gz")) elements.get("plotly-bundle-gz").textContent = input.bundleB64;
const bundleRef = elements.get("plotly-bundle-gz");

const calls = [], relayouts = [];
const ctx = {
  Buffer, Uint8Array, Uint16Array, Uint32Array, Int8Array, Float32Array, Float64Array,
  Math, Number, String, Boolean, Array, Map, Object, JSON, Promise, Error,
  parseFloat, isNaN, Blob, Response,
  DecompressionStream: input.disableDS ? undefined : DecompressionStream,
  atob: s => Buffer.from(s, "base64").toString("binary"),
  setTimeout: fn => { fn(); return 1; }, clearTimeout: () => {},
  __recordCall: (kind, payload) => {
    if (kind === "relayout") relayouts.push(payload);
    else calls.push({ kind, nTraces: payload.length });
  },
  document: {
    getElementById: id => elements.get(id) || null,
    createElement: tag => {
      const el = mkEl("");
      el.tagName = String(tag).toUpperCase();
      return el;
    },
    head: {
      appendChild: el => {
        appendedScripts.push(el.tagName);
        if (el.tagName === "SCRIPT" && el.textContent) {
          vm.runInContext(el.textContent, ctx);
        }
        return el;
      },
    },
  },
};
ctx.window = ctx;
ctx.globalThis = ctx;
vm.createContext(ctx);
vm.runInContext(input.script, ctx);

(async () => {
  await new Promise(r => setImmediate(r));
  await new Promise(r => setTimeout(r, 30));
  if (calls.length > 0) {
    elements.get("z-input").value = "4.5";
    for (const fn of elements.get("z-input").listeners.input || []) fn();
    elements.get("coord-input").value = "chr1:0-50kb";
    for (const fn of elements.get("search-form").listeners.submit || []) fn();
    for (const fn of elements.get("reset-btn").listeners.click || []) fn();
  }
  const plotEl = elements.get("plot");
  process.stdout.write(JSON.stringify({
    calls,
    relayouts,
    appendedScripts,
    bundleRemoved: bundleRef ? Boolean(bundleRef.removed || bundleRef.textContent === "") : false,
    plotHtml: plotEl ? plotEl.innerHTML : "",
    unhandled,
  }));
})();
"""
    proc = subprocess.run(
        [node_bin, "-e", harness],
        input=json.dumps(
            {
                "ids": collector.ids,
                "payload": payload_match.group(1),
                "bundleB64": bundle_b64,
                "script": script_matches[-1],
                "disableDS": disable_decompression_stream,
            }
        ),
        text=True,
        capture_output=True,
        check=True,
    )
    loaded = json.loads(proc.stdout)
    if not isinstance(loaded, dict):
        raise TypeError("Expected JSON object from Node async harness")
    return loaded


class TestVendoredPlotlyBundle(unittest.TestCase):
    def test_rendered_html_contains_zero_external_network_references(self) -> None:
        bins = (
            make_bin_result(
                "autosomal", ("chr1", "chr1"), [0, 50_000], [50_000, 100_000], 0.0, 0.0
            ),
        )
        segs = (SegmentResult("chr1", 0, 100_000, 0.0, 0.0, 1.0, 2, None),)
        cyto = (Cytoband("chr1", 0, 100_000, "p11.1", "gneg"),)
        with tempfile.TemporaryDirectory() as tmpdir:
            html_path = Path(tmpdir) / "offline_plot.html"
            render_genome_plot(html_path, bins, segs, {"chr1": 100_000}, cytobands=cyto)
            html = html_path.read_text(encoding="utf-8")

        collector = _ExternalUrlCollector()
        collector.feed(html)
        self.assertEqual(collector.external_refs, [])
        self.assertNotIn("cdn.plot.ly", html)
        self.assertIn("plotly-bundle-gz", collector.ids)
        self.assertEqual(
            PLOTLY_BUNDLE_RESOURCE, f"plotly-gl2d-{PLOTLY_VERSION}.min.js.gz"
        )

    def test_embedded_plotly_bundle_caches_decompresses_and_validates_traces(
        self,
    ) -> None:
        self.assertIs(_load_plotly_gz_b64(), _load_plotly_gz_b64())
        bins = (make_bin_result("autosomal", ("chr1",), [0], [50_000], 0.1, 0.5),)
        with tempfile.TemporaryDirectory() as tmpdir:
            html_path = Path(tmpdir) / "bundle_plot.html"
            render_genome_plot(html_path, bins, (), {"chr1": 50_000})
            b64_text = _extract_bundle_b64(html_path.read_text(encoding="utf-8"))

        self.assertEqual(b64_text, _load_plotly_gz_b64())
        js_source = gzip.decompress(base64.b64decode(b64_text)).decode("utf-8")
        self.assertTrue(
            js_source.startswith(
                f"/*!\n * plotly.js (gl2d - minified) v{PLOTLY_VERSION}\n"
                " * Copyright 2012-2024, Plotly, Inc."
            )
        )
        self.assertIn("Permission is hereby granted, free of charge", js_source)

        node_bin = shutil.which("node")
        if node_bin is None:
            return
        probe = """
const fs = require("fs");
const b64 = fs.readFileSync(0, "utf8");
(async () => {
  const bytes = Uint8Array.from(Buffer.from(b64, "base64"));
  const src = await new Response(
    new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"))
  ).text();
  for (const k of [
    "Element","HTMLElement","SVGElement","Node","NodeList","HTMLCollection",
    "DocumentFragment","CSSStyleDeclaration","Event","CustomEvent","MouseEvent",
    "UIEvent","XMLSerializer","DOMParser","Image","HTMLCanvasElement","WebGLRenderingContext"
  ]) {
    if (!globalThis[k]) globalThis[k] = class {};
  }
  globalThis.getComputedStyle = () => ({ getPropertyValue: () => "" });
  globalThis.window = globalThis;
  globalThis.self = globalThis;
  globalThis.location = { href: "file:///plot.html", protocol: "file:", host: "" };
  const mkNode = () => ({
    style: {}, sheet: { insertRule() {}, cssRules: [] },
    setAttribute() { return this; }, getAttribute: () => null,
    appendChild(c) { return c; }, removeChild(c) { return c; }, insertBefore(c) { return c; },
    getContext: () => null, addEventListener() {},
    childNodes: [], children: [], href: "file:///plot.html",
  });
  globalThis.document = {
    location: globalThis.location,
    createElement: () => mkNode(), createElementNS: () => mkNode(),
    createTextNode: () => mkNode(), documentElement: mkNode(),
    head: mkNode(), body: mkNode(), querySelector: () => null,
    querySelectorAll: () => [], getElementById: () => null, addEventListener() {},
  };
  const m = { exports: {} };
  (new Function("module", "exports", src))(m, m.exports);
  const P = m.exports;
  const used = P.validate([
    { type: "scattergl", mode: "markers", x: [1, 2], y: [0.1, -0.2] },
    { type: "scatter", mode: "markers", yaxis: "y2", x: [1], y: [0.5] }
  ], { yaxis: { domain: [0, 0.9] }, yaxis2: { domain: [0.92, 1] }, shapes: [{ type: "rect", x0: 0, x1: 1, y0: 0, y1: 1 }] });
  const unused3d = P.validate([{ type: "scatter3d", x: [1], y: [1], z: [1] }], {});
  process.stdout.write(JSON.stringify({
    version: P.version,
    usedIssues: used || [],
    unused3dCount: (unused3d || []).length,
  }));
})();
"""
        proc = subprocess.run(
            [node_bin, "-e", probe],
            input=b64_text,
            text=True,
            capture_output=True,
            check=True,
        )
        info = json.loads(proc.stdout)
        self.assertEqual(info["version"], PLOTLY_VERSION)
        self.assertEqual(info["usedIssues"], [])
        self.assertGreater(info["unused3dCount"], 0)

    def test_decompression_stream_bootstrap_mounts_plot_and_frees_dom(self) -> None:
        bins = (
            make_bin_result(
                "autosomal", ("chr1", "chr1"), [0, 50_000], [50_000, 100_000], 0.2, 3.5
            ),
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            html_path = Path(tmpdir) / "async_plot.html"
            render_genome_plot(html_path, bins, (), {"chr1": 100_000})
            html = html_path.read_text(encoding="utf-8")

        stub_js = (
            b"window.Plotly = {"
            b"newPlot(el, tr, lay) { el.layout = lay; __recordCall('newPlot', tr); return Promise.resolve(el); },"
            b"react(_el, tr) { __recordCall('react', tr); },"
            b"relayout(_el, upd) { __recordCall('relayout', upd); }"
            b"};"
        )
        stub_gz_b64 = base64.b64encode(
            gzip.compress(stub_js, compresslevel=9, mtime=0)
        ).decode("ascii")
        out = _run_async_viewer_in_node(html, bundle_override_b64=stub_gz_b64)
        if out is None:
            return
        self.assertEqual(out["unhandled"], [])
        self.assertTrue(out["bundleRemoved"])
        self.assertEqual(out["appendedScripts"], ["SCRIPT"])
        self.assertEqual(
            out["calls"],
            [{"kind": "newPlot", "nTraces": 7}, {"kind": "react", "nTraces": 7}],
        )
        self.assertEqual(
            out["relayouts"],
            [{"xaxis.range": [0, 50_000]}, {"xaxis.range": [0, 100_000]}],
        )

    def test_bootstrap_renders_escaped_error_when_decompression_unavailable_or_corrupt(
        self,
    ) -> None:
        bins = (make_bin_result("autosomal", ("chr1",), [0], [50_000], 0.0, 0.0),)
        with tempfile.TemporaryDirectory() as tmpdir:
            html_path = Path(tmpdir) / "err_plot.html"
            render_genome_plot(html_path, bins, (), {"chr1": 50_000})
            html = html_path.read_text(encoding="utf-8")

        no_ds = _run_async_viewer_in_node(html, disable_decompression_stream=True)
        if no_ds is not None:
            self.assertEqual(no_ds["unhandled"], [])
            self.assertEqual(no_ds["calls"], [])
            self.assertIn("DecompressionStream", str(no_ds["plotHtml"]))

        corrupt_b64 = base64.b64encode(b"corrupt-not-gzip").decode("ascii")
        bad_gz = _run_async_viewer_in_node(html, bundle_override_b64=corrupt_b64)
        if bad_gz is not None:
            self.assertEqual(bad_gz["unhandled"], [])
            self.assertEqual(bad_gz["calls"], [])
            self.assertIn("Failed to initialize", str(bad_gz["plotHtml"]))

        evil_js = b'throw new Error("<img src=x onerror=alert(1)>");'
        evil_b64 = base64.b64encode(
            gzip.compress(evil_js, compresslevel=9, mtime=0)
        ).decode("ascii")
        xss_out = _run_async_viewer_in_node(html, bundle_override_b64=evil_b64)
        if xss_out is not None:
            self.assertEqual(xss_out["unhandled"], [])
            self.assertNotIn("<img", str(xss_out["plotHtml"]))
            self.assertIn(
                "&lt;img src=x onerror=alert(1)&gt;", str(xss_out["plotHtml"])
            )
