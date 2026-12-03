"""Unit and Node integration tests for the vendored gzipped Plotly HTML bundle."""

from __future__ import annotations

import base64
import gzip
import importlib.resources
import json
import logging
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from helpers import (
    HtmlViewerCollector,
    extract_plotly_bundle_b64,
    make_bin_result,
    require_node_binary,
    run_viewer_in_node,
)

from ccnv.models import Cytoband
from ccnv.models.results import SegmentResult
from ccnv.report import PLOTLY_BUNDLE_RESOURCE, PLOTLY_VERSION
from ccnv.report.html import _load_plotly_gz_b64, render_genome_plot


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

        collector = HtmlViewerCollector()
        collector.feed(html)
        self.assertEqual(collector.external_refs, [])
        self.assertNotIn("cdn.plot.ly", html)
        self.assertIn("plotly-bundle-gz", collector.ids)
        self.assertEqual(
            PLOTLY_BUNDLE_RESOURCE, f"plotly-gl2d-{PLOTLY_VERSION}.min.js.gz"
        )

    def test_require_node_binary_skips_when_node_or_web_streams_missing(self) -> None:
        with (
            patch(
                "viewer_harness._probe_node_capabilities", return_value=(None, False)
            ),
            self.assertRaises(unittest.SkipTest),
        ):
            require_node_binary(self)
        with patch(
            "viewer_harness._probe_node_capabilities",
            return_value=("/usr/bin/node", False),
        ):
            self.assertEqual(
                require_node_binary(self, require_web_streams=False), "/usr/bin/node"
            )
            with self.assertRaises(unittest.SkipTest):
                require_node_binary(self, require_web_streams=True)

    def test_embedded_plotly_bundle_caches_and_preserves_license_header(self) -> None:
        self.assertIs(_load_plotly_gz_b64(), _load_plotly_gz_b64())
        bins = (make_bin_result("autosomal", ("chr1",), [0], [50_000], 0.1, 0.5),)
        with tempfile.TemporaryDirectory() as tmpdir:
            html_path = Path(tmpdir) / "bundle_plot.html"
            render_genome_plot(html_path, bins, (), {"chr1": 50_000})
            b64_text = extract_plotly_bundle_b64(html_path.read_text(encoding="utf-8"))

        self.assertEqual(b64_text, _load_plotly_gz_b64())
        js_source = gzip.decompress(base64.b64decode(b64_text)).decode("utf-8")
        self.assertTrue(
            js_source.startswith(
                f"/*!\n * plotly.js (gl2d - minified) v{PLOTLY_VERSION}\n"
                " * Copyright 2012-2024, Plotly, Inc."
            )
        )
        self.assertIn("Permission is hereby granted, free of charge", js_source)

    def test_embedded_plotly_bundle_umd_browser_global_and_trace_validation(
        self,
    ) -> None:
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
  const mkNode = () => ({
    style: {}, sheet: { insertRule() {}, cssRules: [] },
    setAttribute() { return this; }, getAttribute: () => null,
    appendChild(c) { return c; }, removeChild(c) { return c; }, insertBefore(c) { return c; },
    getContext: () => null, addEventListener() {},
    childNodes: [], children: [], href: "file:///plot.html"
  });
  const ctx = {
    Array, ArrayBuffer, Boolean, DataView, Date, Error, EvalError, Float32Array, Float64Array,
    Function, Int8Array, Int16Array, Int32Array, JSON, Map, Math, Number, Object, Promise,
    RangeError, ReferenceError, RegExp, Set, String, Symbol, SyntaxError, TypeError, URIError,
    Uint8Array, Uint8ClampedArray, Uint16Array, Uint32Array, WeakMap, WeakSet,
    Intl, URL, Blob, clearTimeout, setTimeout, parseFloat, parseInt, isFinite, isNaN,
    encodeURI, encodeURIComponent, decodeURI, decodeURIComponent,
    navigator: { userAgent: "Mozilla/5.0" },
    location: { href: "file:///plot.html", protocol: "file:", host: "" },
    getComputedStyle: () => ({ getPropertyValue: () => "" }),
    requestAnimationFrame: fn => setTimeout(fn, 0),
    cancelAnimationFrame: id => clearTimeout(id)
  };
  for (const k of [
    "Element", "HTMLElement", "SVGElement", "Node", "NodeList", "HTMLCollection",
    "DocumentFragment", "CSSStyleDeclaration", "Event", "CustomEvent", "MouseEvent",
    "UIEvent", "XMLSerializer", "DOMParser", "Image", "HTMLCanvasElement", "WebGLRenderingContext"
  ]) ctx[k] = class {};
  ctx.document = {
    location: ctx.location, createElement: () => mkNode(), createElementNS: () => mkNode(),
    createTextNode: () => mkNode(), documentElement: mkNode(), head: mkNode(), body: mkNode(),
    querySelector: () => null, querySelectorAll: () => [], getElementById: () => null, addEventListener() {}
  };
  ctx.window = ctx;
  ctx.self = ctx;
  ctx.globalThis = ctx;
  vm.createContext(ctx);
  vm.runInContext(src, ctx);
  const P = ctx.window.Plotly;
  const used = P.validate(
    [
      { type: "scattergl", mode: "markers", x: [1, 2], y: [0.1, -0.2] },
      { type: "scatter", mode: "markers", yaxis: "y2", x: [1], y: [0.5] }
    ],
    { yaxis: { domain: [0, 0.9] }, yaxis2: { domain: [0.92, 1] }, shapes: [{ type: "rect", x0: 0, x1: 1, y0: 0, y1: 1 }] }
  );
  const unused3d = P.validate([{ type: "scatter3d", x: [1], y: [1], z: [1] }], {});
  process.stdout.write(JSON.stringify({
    hasModule: typeof ctx.module !== "undefined",
    version: P ? P.version : null,
    usedIssues: used || [],
    unused3dCount: (unused3d || []).length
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
        self.assertFalse(info["hasModule"])
        self.assertEqual(info["version"], PLOTLY_VERSION)
        self.assertEqual(info["usedIssues"], [])
        self.assertGreater(info["unused3dCount"], 0)

    def test_decompression_stream_bootstrap_mounts_plot_frees_dom_and_reads_live_inputs(
        self,
    ) -> None:
        bins = (
            make_bin_result(
                "autosomal",
                ("chr1", "chr1"),
                [0, 50_000],
                [50_000, 100_000],
                [0.2, 0.25],
                [2.2, 3.5],
            ),
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            html_path = Path(tmpdir) / "async_plot.html"
            render_genome_plot(html_path, bins, (), {"chr1": 100_000}, z_threshold=3.0)
            html = html_path.read_text(encoding="utf-8")

        stub_js = (
            b"window.Plotly = {"
            b"newPlot(el, tr, lay) { el.layout = lay; __recordCall('newPlot', tr); return Promise.resolve(el); },"
            b"react(_el, tr) { __recordCall('react', tr); return Promise.resolve(_el); },"
            b"relayout(_el, upd) { __recordCall('relayout', upd); return Promise.resolve(_el); }"
            b"};"
        )
        stub_gz_b64 = base64.b64encode(
            gzip.compress(stub_js, compresslevel=9, mtime=0)
        ).decode("ascii")
        out = run_viewer_in_node(
            self,
            html,
            mode="async",
            bundle_override_b64=stub_gz_b64,
            pre_mount_z="2.0",
            actions=[
                {"kind": "set_z", "value": "4.5"},
                {"kind": "search", "query": "chr1:0-50kb"},
                {"kind": "reset"},
            ],
        )
        self.assertEqual(out["unhandled"], [])
        self.assertTrue(out["bundleRemoved"])
        self.assertEqual(out["appendedScripts"], ["SCRIPT"])
        self.assertEqual(out["removedScripts"], ["SCRIPT"])
        calls = out["calls"]
        if not isinstance(calls, list):
            self.fail("expected calls list")
        self.assertEqual(len(calls), 2)
        # Pre-mount z=2.0 should classify both z=2.2 and z=3.5 bins as Gain on initial newPlot
        self.assertEqual(calls[0]["traces"][1]["nPts"], 2)
        self.assertEqual(calls[1]["traces"][1]["nPts"], 0)
        self.assertEqual(
            [r["xaxis.range"] for r in out["relayouts"]],
            [[0, 50_000], [0, 100_000]],
        )

    def test_bootstrap_renders_escaped_error_on_unavailable_corrupt_or_rejected_newplot(
        self,
    ) -> None:
        bins = (make_bin_result("autosomal", ("chr1",), [0], [50_000], 0.0, 0.0),)
        with tempfile.TemporaryDirectory() as tmpdir:
            html_path = Path(tmpdir) / "err_plot.html"
            render_genome_plot(html_path, bins, (), {"chr1": 50_000})
            html = html_path.read_text(encoding="utf-8")

        no_ds = run_viewer_in_node(
            self, html, mode="async", disable_decompression_stream=True
        )
        self.assertEqual(no_ds["unhandled"], [])
        self.assertEqual(no_ds["calls"], [])
        self.assertIn("DecompressionStream", str(no_ds["plotHtml"]))

        corrupt_b64 = base64.b64encode(b"corrupt-not-gzip").decode("ascii")
        bad_gz = run_viewer_in_node(
            self, html, mode="async", bundle_override_b64=corrupt_b64
        )
        self.assertEqual(bad_gz["unhandled"], [])
        self.assertEqual(bad_gz["calls"], [])
        self.assertIn("Failed to initialize", str(bad_gz["plotHtml"]))

        reject_js = b'window.Plotly = { newPlot() { return Promise.reject(new Error("WebGL <svg onload=alert(1)>")); } };'
        reject_b64 = base64.b64encode(
            gzip.compress(reject_js, compresslevel=9, mtime=0)
        ).decode("ascii")
        rej_out = run_viewer_in_node(
            self, html, mode="async", bundle_override_b64=reject_b64
        )
        self.assertEqual(rej_out["unhandled"], [])
        self.assertNotIn("<svg", str(rej_out["plotHtml"]))
        self.assertIn("&lt;svg onload=alert(1)&gt;", str(rej_out["plotHtml"]))

    def test_decomposed_template_assets_line_bounds_and_no_eager_stat(self) -> None:
        templates_dir = importlib.resources.files("ccnv.report").joinpath("templates")
        shell_txt = templates_dir.joinpath("genome_plot.html.j2").read_text(
            encoding="utf-8"
        )
        self.assertLess(len(shell_txt.splitlines()), 100)
        for expr in (
            "{{ styles_css | safe }}",
            "{{ plotly_gz_b64 | safe }}",
            "{{ payload_json | safe }}",
            "{{ viewer_js | safe }}",
        ):
            self.assertIn(expr, shell_txt)

        for asset_name in (
            "genome_plot.css",
            "gene_track.js",
            "viewport_controls.js",
            "genome_plot_viewer.js",
            "aberrations_table.js",
        ):
            asset_res = templates_dir.joinpath(asset_name)
            self.assertTrue(asset_res.is_file(), f"Missing template asset {asset_name}")
            lines = asset_res.read_text(encoding="utf-8").splitlines()
            self.assertLess(len(lines), 600)

        node_bin = require_node_binary(self)
        for js_name in (
            "gene_track.js",
            "viewport_controls.js",
            "genome_plot_viewer.js",
            "aberrations_table.js",
        ):
            js_src = templates_dir.joinpath(js_name).read_text(encoding="utf-8")
            with tempfile.NamedTemporaryFile("w", suffix=".js", encoding="utf-8") as fh:
                fh.write(js_src)
                fh.flush()
                subprocess.run([node_bin, "--check", fh.name], check=True)

        bins = (make_bin_result("autosomal", ("chr1",), [0], [10_000], 0.0, 0.0),)
        html_logger = logging.getLogger("ccnv.report.html")
        prev_level = html_logger.level
        orig_stat = Path.stat
        html_logger.setLevel(logging.INFO)
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                out_path = Path(tmpdir) / "no_stat_plot.html"

                def _guarded_stat(p: Path, *, follow_symlinks: bool = True) -> object:
                    if p == out_path:
                        raise AssertionError("unexpected out_path.stat")
                    return orig_stat(p, follow_symlinks=follow_symlinks)

                with patch.object(
                    Path, "stat", autospec=True, side_effect=_guarded_stat
                ):
                    render_genome_plot(out_path, bins, (), {"chr1": 10_000})
                self.assertTrue(out_path.is_file())
        finally:
            html_logger.setLevel(prev_level)

    def test_degraded_no_decompression_stream_keeps_table_thresholds_live_and_harness_invariants(
        self,
    ) -> None:
        from dataclasses import replace

        from ccnv.models.results import SegmentResult

        bins = (make_bin_result("autosomal", ("chr1",), [0], [100_000], 0.6, 2.5),)
        segs = (
            replace(
                SegmentResult("chr1", 0, 100_000, 0.6, 2.5, 1.0, 20, None),
                copy_number=2,
                q_value=0.01,
            ),
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            html_path = Path(tmpdir) / "degraded_plot.html"
            render_genome_plot(
                html_path, bins, segs, {"chr1": 100_000}, z_threshold=3.0
            )
            html = html_path.read_text(encoding="utf-8")

        # Unsupported DecompressionStream: plot-only zoom controls disabled, threshold inputs still update table!
        no_ds = run_viewer_in_node(
            self,
            html,
            mode="async",
            disable_decompression_stream=True,
            actions=[{"kind": "set_z", "value": "2.0"}],
        )
        self.assertIn("DecompressionStream", str(no_ds["plotHtml"]))
        self.assertEqual(no_ds["rowSegIndices"], [0])
        for ctrl_id in (
            "coord-input",
            "go-btn",
            "reset-btn",
            "ymin-input",
            "ymax-input",
            "y-reset-btn",
        ):
            self.assertIn(ctrl_id, no_ds["disabledIds"])
        self.assertNotIn("z-input", no_ds["disabledIds"])
        self.assertNotIn("r-input", no_ds["disabledIds"])

        # Sync mode without Response/DecompressionStream globals succeeds without ReferenceError
        sync_no_ws = run_viewer_in_node(
            self,
            html,
            mode="sync",
            omit_sync_web_streams=True,
            actions=[{"kind": "handled_reject"}],
        )
        self.assertEqual(sync_no_ws["unhandled"], [])

        # Unhandled rejection is captured after macrotask turn before stdout serialization
        sync_unhandled = run_viewer_in_node(
            self,
            html,
            mode="sync",
            actions=[{"kind": "unhandled_reject"}],
        )
        self.assertEqual(len(sync_unhandled["unhandled"]), 1)
        self.assertIn(
            "synthetic unhandled rejection", str(sync_unhandled["unhandled"][0])
        )


if __name__ == "__main__":
    unittest.main()
