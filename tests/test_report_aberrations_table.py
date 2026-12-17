"""Unit and Node integration tests for the interactive HTML aberrations table."""

from __future__ import annotations

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from helpers import extract_plot_payload, make_bin_result, run_viewer_in_node

from ccnv.models import Cytoband
from ccnv.models.results import (
    FetalFractionResult,
    SCAResult,
    SegmentResult,
)
from ccnv.report.html import render_genome_plot


class TestHtmlAberrationsTable(unittest.TestCase):
    def test_zero_calls_auto_collapses_then_auto_expands_before_plotly_react(
        self,
    ) -> None:
        bins = (
            make_bin_result(
                "autosomal", ("chr1", "chr1"), [0, 50_000], [50_000, 100_000], 0.3, 2.2
            ),
        )
        segs = (
            replace(
                SegmentResult("chr1", 0, 50_000, 0.01, 0.2, 1.0, 10, None),
                copy_number=2,
                q_value=float("nan"),
            ),
            replace(
                SegmentResult("chr1", 50_000, 100_000, 0.35, 2.4, 1.0, 10, None),
                copy_number=2,
                q_value=0.01,
            ),
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            html_path = Path(tmpdir) / "empty_calls_plot.html"
            render_genome_plot(
                html_path, bins, segs, {"chr1": 100_000}, z_threshold=3.0
            )
            html = html_path.read_text(encoding="utf-8")

        payload = extract_plot_payload(html)
        self.assertEqual(payload["segment_cns"], [2, 2])
        self.assertEqual(payload["segment_qvals"], [None, 0.01])
        self.assertEqual(payload["segment_mosaic_fracs"], [None, None])

        out0 = run_viewer_in_node(self, html)
        self.assertIn("collapsed", str(out0["panelClass"]))
        self.assertEqual(out0["toggleExpanded"], "false")
        self.assertIn("Aberrations (0)", str(out0["toggleText"]))
        self.assertTrue(out0["exportDisabled"])
        self.assertEqual(out0["rowSegIndices"], [])
        self.assertEqual(out0["resizeCalls"], 0)
        self.assertNotIn("Cytoband", str(out0["theadHtml"]))

        expanded = run_viewer_in_node(
            self,
            html,
            actions=[
                {"kind": "set_z", "value": 2.0},
                {"kind": "click_id", "id": "ab-toggle-btn"},
                {"kind": "set_r", "value": 0.05},
            ],
        )
        calls = expanded["calls"]
        if not isinstance(calls, list):
            self.fail("expected calls list")
        # On 0 -> >0 auto-expand, panel must expand and resize BEFORE Plotly.react
        self.assertEqual(calls[1]["panelClassAtCall"], "ab-panel")
        self.assertEqual(calls[1]["resizeCallsAtCall"], 1)
        # After manual user collapse (resize #2), editing r-input respects abUserToggled
        self.assertEqual(expanded["resizeCalls"], 2)
        self.assertIn("collapsed", str(expanded["panelClass"]))
        self.assertEqual(expanded["rowSegIndices"], [1])

    def test_germline_table_cytoband_spans_text_delegation_inplace_active_and_tsv(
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
                q_value=0.0,
            ),
        )
        cytobands = (
            Cytoband("chr1", 0, 1_000_000, "p36.33", "gneg"),
            Cytoband("chr17", 500_000, 1_800_000, "chr17p12", "gpos50"),
            Cytoband("chr17", 1_800_000, 3_500_000, "P11.2", "gneg"),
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

        before_click = run_viewer_in_node(
            self,
            html,
            actions=[
                {"kind": "sort", "key": "size", "targetKind": "text"},
                {"kind": "sort", "key": "size", "targetKind": "text"},
            ],
        )
        renders_before = before_click["tbodyRenderCount"]

        out = run_viewer_in_node(
            self,
            html,
            actions=[
                {"kind": "sort", "key": "size", "targetKind": "text"},
                {"kind": "sort", "key": "size", "targetKind": "text"},
                {"kind": "click_row", "segIdx": 2, "targetKind": "text"},
                {"kind": "click_row", "segIdx": 1, "targetKind": "span"},
                {"kind": "click_id", "id": "ab-export-btn"},
                {"kind": "click_id", "id": "ab-toggle-btn"},
            ],
        )
        self.assertIn("collapsed", str(out["panelClass"]))
        self.assertEqual(out["resizeCalls"], 1)
        self.assertEqual(out["tbodyRenderCount"], renders_before)
        self.assertEqual(out["activeRowSegIndices"], [1])
        self.assertEqual(out["revokeDelays"], [1000])
        self.assertEqual(out["customBadgeDisplay"], "none")
        self.assertFalse(out["exportDisabled"])
        self.assertEqual(out["filterAllText"], "All (2)")
        self.assertEqual(out["filterGainText"], "Gain (1)")
        self.assertEqual(out["filterLossText"], "Loss (1)")
        self.assertEqual(out["filterDiscDisplay"], "none")
        tbody = str(out["tbodyHtml"])
        self.assertIn("1p36.33", tbody)
        self.assertIn("17p12-P11.2", tbody)
        self.assertIn("&lt;1e-300", tbody)
        self.assertIn("4+", tbody)
        self.assertEqual(out["rowSegIndices"], [2, 1])
        self.assertEqual(
            [r["xaxis.range"] for r in out["relayouts"]],
            [
                [2_000_000, 6_000_000],
                [350_000, 1_050_000],
            ],
        )
        self.assertEqual(out["coordInputValue"], "chr1:350,000-1,050,000")
        self.assertEqual(
            out["downloads"],
            [{"download": "GERM_01_aberrations.tsv", "href": "blob:ccnv-tsv"}],
        )
        tsv_lines = str(out["tsvText"]).strip().splitlines()
        self.assertEqual(len(tsv_lines), 3)
        tsv_hdr = tsv_lines[0].split("\t")
        self.assertIn("cytoband", tsv_hdr)
        self.assertIn("iscn", tsv_hdr)
        self.assertEqual(tsv_hdr[tsv_hdr.index("copy_number") + 1], "mosaic_fraction")
        self.assertTrue(
            tsv_lines[1].startswith(
                "chr17\t1000000\t3000000\t2000000\t17p12-P11.2\tseq 17p12P11.2(1000001_3000000)x4\tgain\t4+\t"
            )
        )

    def test_threshold_monotonicity_and_fdr_promotion_gate(self) -> None:
        bins = (make_bin_result("autosomal", ("chr1",), [0], [400_000], 0.0, 0.0),)
        segs = (
            # Seg 0: failed germline BF at default z=3.0 (origCall=None, z=3.2, q=0.01)
            replace(
                SegmentResult("chr1", 0, 100_000, 0.25, 3.2, 1.0, 20, None),
                copy_number=2,
                q_value=0.01,
            ),
            # Seg 1: noisy uncalled segment failing FDR (origCall=None, z=2.5, q=0.42)
            replace(
                SegmentResult("chr1", 100_000, 200_000, 0.22, 2.5, 1.0, 5, None),
                copy_number=2,
                q_value=0.42,
            ),
            # Seg 2: NaN q_value uncalled segment (origCall=None, z=2.6, q=NaN)
            replace(
                SegmentResult("chr1", 200_000, 300_000, 0.22, 2.6, 1.0, 5, None),
                copy_number=2,
                q_value=float("nan"),
            ),
            # Seg 3: genuine sub-threshold candidate passing FDR (origCall=None, z=2.5, q=0.02)
            replace(
                SegmentResult("chr1", 300_000, 400_000, 0.22, 2.5, 1.0, 30, None),
                copy_number=2,
                q_value=0.02,
            ),
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            html_path = Path(tmpdir) / "monotonic_plot.html"
            render_genome_plot(
                html_path, bins, segs, {"chr1": 400_000}, z_threshold=3.0
            )
            html = html_path.read_text(encoding="utf-8")

        # Tightening z to 3.1 or r to 0.1 must NEVER promote origCall === null segments
        tightened = run_viewer_in_node(
            self, html, actions=[{"kind": "set_z", "value": 3.1}]
        )
        self.assertEqual(tightened["rowSegIndices"], [])
        tightened_r = run_viewer_in_node(
            self, html, actions=[{"kind": "set_r", "value": 0.1}]
        )
        self.assertEqual(tightened_r["rowSegIndices"], [])

        # Relaxing z to 2.0 promotes all candidates passing |z| >= 2.0 (q <= 0.05 gate removed)
        relaxed = run_viewer_in_node(
            self, html, actions=[{"kind": "set_z", "value": 2.0}]
        )
        self.assertEqual(relaxed["rowSegIndices"], [0, 1, 2, 3])

    def test_prenatal_discordant_plot_and_table_sync_and_tsv_fragmentomics(
        self,
    ) -> None:
        bins = (
            make_bin_result(
                "autosomal",
                ("chr1", "chrX"),
                [0, 0],
                [200_000, 200_000],
                [0.0, 0.0],
                [0.0, 0.0],
            ),
        )
        segs = (
            replace(
                SegmentResult("chr1", 0, 100_000, 0.18, 2.4, 1.0, 20, None),
                copy_number=2,
                q_value=0.012,
            ),
            replace(
                SegmentResult("chr1", 100_000, 200_000, -0.35, -4.8, 1.0, 2, "loss"),
                copy_number=1,
                q_value=0.0004,
                expected_ratio=-0.09,
                implied_ff=0.38,
                discordant=True,
                discordance_reason="SUPER_FETAL_<script>alert(1)</script>",
                frag_short_ratio=0.1825,
                frag_llr_size=-2.75,
                origin_call="PLACENTAL_MOSAIC<img src=x>",
                mosaic_fraction=0.425,
            ),
            # SCA_DISCORDANT segment with origCall=None (e.g. 47,XXY chrX)
            replace(
                SegmentResult("chrX", 0, 200_000, 0.01, 0.2, 1.0, 40, None),
                copy_number=2,
                q_value=0.80,
                expected_ratio=-0.09,
                implied_ff=0.0,
                discordant=True,
                discordance_reason="SCA_DISCORDANT",
            ),
        )
        cytobands = (
            Cytoband("chr1", 0, 200_000, "q21<b>evil</b>", "gpos25"),
            Cytoband("chrX", 0, 200_000, "xp22.33", "gneg"),
        )
        prenatal = FetalFractionResult(
            "M",
            0.12,
            "FFY",
            0.12,
            0.0,
            0.12,
            1.0,
            0.005,
            0.004,
            SCAResult("XXY", True, 0.99, 0.0),
            effective_ff=0.12,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            html_path = Path(tmpdir) / "prenatal_table_plot.html"
            render_genome_plot(
                html_path,
                bins,
                segs,
                {"chr1": 500_000, "chrX": 500_000},
                cytobands=cytobands,
                z_threshold=3.0,
                prenatal_result=prenatal,
            )
            html = html_path.read_text(encoding="utf-8")

        payload = extract_plot_payload(html)
        self.assertEqual(payload["segment_mosaic_fracs"], [None, 0.425, None])

        initial = run_viewer_in_node(
            self, html, actions=[{"kind": "click_id", "id": "ab-export-btn"}]
        )
        self.assertNotIn("collapsed", str(initial["panelClass"]))
        # Both Seg 1 (loss + disc) and Seg 2 (SCA_DISCORDANT) appear in plot AND table (2 segments * 3 pts = 6)
        self.assertEqual(initial["rowSegIndices"], [1, 2])
        self.assertEqual(initial["filterDiscText"], "Discordant (2)")
        self.assertEqual(initial["calls"][0]["traces"][6]["nPts"], 6)
        tbody0 = str(initial["tbodyHtml"])
        self.assertNotIn("<script>alert(1)</script>", tbody0)
        self.assertNotIn("<img src=x>", tbody0)
        self.assertNotIn("<b>evil</b>", tbody0)
        self.assertIn("Xp22.33", tbody0)
        self.assertIn("42.5%", tbody0)
        self.assertIn("38.0%", tbody0)
        tsv_lines = str(initial["tsvText"]).strip().splitlines()
        self.assertTrue(tsv_lines[0].endswith("\tfrag_short_ratio\tfrag_llr_size"))
        self.assertTrue(tsv_lines[1].endswith("\t0.1825\t-2.750"))

        # Raising threshold to z=6.0 demotes BOTH discordant segments out of plot AND table
        raised = run_viewer_in_node(
            self, html, actions=[{"kind": "set_z", "value": 6.0}]
        )
        self.assertEqual(raised["filterDiscText"], "Discordant (0)")
        self.assertEqual(raised["rowSegIndices"], [])
        self.assertEqual(raised["calls"][1]["traces"][6]["nPts"], 0)

        # Lowering threshold to z=2.0 promotes Seg 0 (with CN masked to em-dash) while keeping Discordant (2) synced
        lowered = run_viewer_in_node(
            self,
            html,
            actions=[
                {"kind": "set_z", "value": 2.0},
                {"kind": "click_id", "id": "ab-filter-gain"},
            ],
        )
        self.assertEqual(lowered["customBadgeDisplay"], "inline-flex")
        self.assertEqual(lowered["filterAllText"], "All (3)")
        self.assertEqual(lowered["filterDiscText"], "Discordant (2)")
        self.assertEqual(lowered["calls"][1]["traces"][6]["nPts"], 6)
        self.assertEqual(lowered["rowSegIndices"], [0])
        self.assertIn('<td class="ab-cn">\u2014</td>', str(lowered["tbodyHtml"]))
        self.assertNotIn('<td class="ab-cn">2</td>', str(lowered["tbodyHtml"]))

    def test_numeric_cyto_sort_and_missing_values_sort_last_in_both_directions(
        self,
    ) -> None:
        contig_lengths = {"chr1": 100_000, "chr2": 100_000, "chr10": 100_000}
        bins = (
            make_bin_result(
                "autosomal",
                ("chr1", "chr2", "chr10"),
                [0, 0, 0],
                [100_000, 100_000, 100_000],
            ),
        )
        segs = (
            # Seg 0 on chr1: promoted candidate when lowered -> missing CN, missing qval? No, give called w/ NaN qval & None CN
            replace(
                SegmentResult("chr1", 0, 50_000, -1.5, -5.0, 1.0, 10, "loss"),
                copy_number=None,
                q_value=float("nan"),
                implied_ff=None,
                discordant=False,
                origin_call=None,
            ),
            # Seg 1 on chr2: CN=0, q=0.01, implied_ff=0.05, origin=FETAL_CONSTITUTIONAL, discordant=True
            replace(
                SegmentResult("chr2", 0, 50_000, -2.0, -8.0, 1.0, 10, "loss"),
                copy_number=0,
                q_value=0.01,
                implied_ff=0.05,
                discordant=True,
                discordance_reason="SUB_FETAL_RATIO",
                origin_call="FETAL_CONSTITUTIONAL",
            ),
            # Seg 2 on chr10: CN=3, q=0.001, implied_ff=0.25, origin=PLACENTAL_MOSAIC, discordant=False
            replace(
                SegmentResult("chr10", 0, 50_000, 0.6, 6.0, 1.0, 10, "gain"),
                copy_number=3,
                q_value=0.001,
                implied_ff=0.25,
                discordant=False,
                origin_call="PLACENTAL_MOSAIC",
            ),
        )
        cytobands = (
            Cytoband("chr1", 0, 50_000, "10A", "gneg"),
            Cytoband("chr2", 0, 50_000, "p11.2", "gneg"),
            Cytoband("chr10", 0, 50_000, "p11.2", "gneg"),
        )
        prenatal = FetalFractionResult(
            "F",
            0.10,
            "FFA",
            None,
            0.10,
            0.10,
            1.0,
            0.0,
            0.004,
            SCAResult("XX", False, 0.99, 0.0),
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            html_path = Path(tmpdir) / "sort_plot.html"
            render_genome_plot(
                html_path,
                bins,
                segs,
                contig_lengths,
                cytobands=cytobands,
                prenatal_result=prenatal,
            )
            html = html_path.read_text(encoding="utf-8")

        cyto_asc = run_viewer_in_node(
            self, html, actions=[{"kind": "sort", "key": "cyto"}]
        )
        self.assertIn("110A", str(cyto_asc["tbodyHtml"]))
        # Natural contig+numeric cyto sort: chr1 (0), chr2 (1), chr10 (2) — NOT chr10 before chr2!
        self.assertEqual(cyto_asc["rowSegIndices"], [0, 1, 2])

        for col_key, expected_asc, expected_desc in (
            ("cn", [1, 2, 0], [2, 1, 0]),
            ("qval", [2, 1, 0], [1, 2, 0]),
            ("implied_ff", [1, 2, 0], [2, 1, 0]),
            ("origin", [1, 2, 0], [2, 1, 0]),
            ("discordance", [1, 0, 2], [1, 0, 2]),
        ):
            with self.subTest(col=col_key):
                asc_out = run_viewer_in_node(
                    self, html, actions=[{"kind": "sort", "key": col_key}]
                )
                desc_out = run_viewer_in_node(
                    self,
                    html,
                    actions=[
                        {"kind": "sort", "key": col_key},
                        {"kind": "sort", "key": col_key},
                    ],
                )
                self.assertEqual(asc_out["rowSegIndices"], expected_asc)
                self.assertEqual(desc_out["rowSegIndices"], expected_desc)

    def test_qval_exact_gate_signed_inf_zscores_formula_tsv_keyboard_and_auto_collapse(
        self,
    ) -> None:
        contig_lengths = {"=scaffold-1": 200_000, "chr17": 200_000}
        cytobands = (
            Cytoband("=scaffold-1", 0, 100_000, "p11.2", "gneg"),
            Cytoband("chr17", 0, 100_000, "p12", "gneg"),
            Cytoband("chr17", 100_000, 200_000, "p11.2", "gpos25"),
        )
        bins = (
            make_bin_result(
                "autosomal",
                ("=scaffold-1", "chr17"),
                [0, 0],
                [100_000, 200_000],
                0.5,
                4.0,
            ),
        )
        segs = (
            # q_value=0.05000004 (> 0.05) must NOT round to 0.05 or promote on custom thresholds
            replace(
                SegmentResult("=scaffold-1", 0, 50_000, 0.45, 2.6, 1.0, 10, None),
                copy_number=2,
                q_value=0.05000004,
            ),
            # +inf Z-score gain on formula-prefixed/hyphenated contig
            replace(
                SegmentResult(
                    "=scaffold-1", 50_000, 100_000, 0.8, float("inf"), 1.0, 10, "gain"
                ),
                copy_number=3,
                q_value=1e-12,
            ),
            # -inf Z-score loss
            replace(
                SegmentResult(
                    "chr17", 0, 150_000, -0.9, float("-inf"), 1.0, 20, "loss"
                ),
                copy_number=1,
                q_value=1e-15,
            ),
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            html_path = Path(tmpdir) / "inf_qval_plot.html"
            render_genome_plot(
                html_path,
                bins,
                segs,
                contig_lengths,
                cytobands=cytobands,
                z_threshold=3.0,
            )
            html = html_path.read_text(encoding="utf-8")

        # Short-window CSS media rule keeps expanded panel reachable
        self.assertIn("@media (max-height:", html)
        self.assertIn("overflow-y: auto", html)

        payload = extract_plot_payload(html)
        self.assertGreater(payload["segment_qvals"][0], 0.05)
        self.assertNotEqual(payload["segments"][1][4], 1e9)
        self.assertNotEqual(payload["segments"][2][4], -1e9)

        # Relaxing zT to 2.0 promotes segment 0 without q <= 0.05 gating
        relaxed = run_viewer_in_node(
            self, html, actions=[{"kind": "set_z", "value": "2.0"}]
        )
        self.assertEqual(relaxed["rowSegIndices"], [0, 1, 2])

        # Raising zT above 1e9 (e.g. 1e12) still keeps +/-Inf Z-score calls!
        huge_z = run_viewer_in_node(
            self,
            html,
            actions=[
                {"kind": "set_z", "value": "1e12"},
                {"kind": "click_id", "id": "ab-export-btn"},
            ],
        )
        self.assertEqual(huge_z["rowSegIndices"], [1, 2])
        self.assertNotIn("1000000000", str(huge_z["tbodyHtml"]))
        self.assertIn("+Inf", str(huge_z["tbodyHtml"]))
        self.assertIn("-Inf", str(huge_z["tbodyHtml"]))
        tsv_lines = str(huge_z["tsvText"]).strip().splitlines()
        self.assertEqual(len(tsv_lines), 3)
        # Contig starting with '=' is spreadsheet-escaped with leading "'", while numeric fields stay numeric
        row1_cols = tsv_lines[1].split("\t")
        row2_cols = tsv_lines[2].split("\t")
        self.assertEqual(row1_cols[0], "'=scaffold-1")
        self.assertEqual(row1_cols[8], "")
        self.assertEqual(row1_cols[10], "Inf")
        self.assertEqual(row2_cols[9], "-0.900000")
        self.assertEqual(row2_cols[10], "-Inf")

        # Tightening rT above 1.0 leaves 0 calls and auto-collapses panel when not manually toggled
        auto_collapsed = run_viewer_in_node(
            self, html, actions=[{"kind": "set_r", "value": "2.0"}]
        )
        self.assertEqual(auto_collapsed["rowSegIndices"], [])
        self.assertEqual(auto_collapsed["panelClass"], "ab-panel collapsed")
        self.assertEqual(auto_collapsed["toggleExpanded"], "false")

        # Keyboard sort button sets aria-sort and preserves focus on sort button
        kb_sort = run_viewer_in_node(
            self,
            html,
            actions=[
                {"kind": "sort", "key": "zscore", "targetKind": "button"},
                {"kind": "sort", "key": "zscore", "targetKind": "button"},
            ],
        )
        self.assertEqual(kb_sort["focusedSortBtn"], "zscore")
        self.assertEqual(kb_sort["thAriaSorts"]["zscore"], "descending")
        self.assertEqual(kb_sort["thAriaSorts"]["region"], "none")
        self.assertEqual(kb_sort["rowSegIndices"], [1, 2])

        # Keyboard Region button zooms once without double-firing
        kb_zoom = run_viewer_in_node(
            self,
            html,
            actions=[{"kind": "click_row", "segIdx": 2, "targetKind": "region_btn"}],
        )
        self.assertEqual(len(kb_zoom["relayouts"]), 1)
        self.assertEqual(kb_zoom["activeRowSegIndices"], [2])

        # Single cytoband with hyphenated contig name ('=scaffold-1p11.2') matches before '-' split, while '17p12-p11.2' still resolves span
        single_band = run_viewer_in_node(self, html, search="=scaffold-1p11.2")
        self.assertEqual(single_band["errText"], "")
        self.assertEqual(
            [r["xaxis.range"] for r in single_band["relayouts"]], [[0, 100_000]]
        )
        span_band = run_viewer_in_node(self, html, search="17p12-p11.2")
        self.assertEqual(span_band["errText"], "")
        self.assertEqual(
            [r["xaxis.range"] for r in span_band["relayouts"]], [[200_000, 400_000]]
        )

        # Pre-mount manual collapse during async bundle decode is preserved when startup threshold replay runs
        pre_collapsed = run_viewer_in_node(
            self,
            html,
            mode="async",
            pre_mount_z="2.0",
            pre_mount_actions=[{"kind": "click_id", "id": "ab-toggle-btn"}],
        )
        self.assertEqual(pre_collapsed["panelClass"], "ab-panel collapsed")
        self.assertEqual(pre_collapsed["toggleExpanded"], "false")

    def test_germline_mosaic_cn_formatting_sorting_and_tsv_export(self) -> None:
        contig_lengths = {"chr1": 400_000, "chrX": 200_000}
        bins = (
            make_bin_result(
                "autosomal", ("chr1", "chrX"), [0, 0], [400_000, 200_000], 0.0, 0.0
            ),
        )
        segs = (
            replace(
                SegmentResult("chr1", 0, 100_000, -0.95, -8.0, 1.0, 20, "loss"),
                copy_number=1,
            ),
            replace(
                SegmentResult("chr1", 100_000, 200_000, -0.22, -5.5, 1.0, 20, "loss"),
                copy_number=None,
                mosaic_fraction=0.30,
                mosaic_ci=(0.24, 0.36),
            ),
            replace(
                SegmentResult("chr1", 200_000, 300_000, 0.14, 5.2, 1.0, 20, "gain"),
                copy_number=None,
                mosaic_fraction=0.20,
                mosaic_ci=(0.16, 0.25),
            ),
            replace(
                SegmentResult("chr1", 300_000, 400_000, 0.58, 9.0, 1.0, 20, "gain"),
                copy_number=3,
            ),
            replace(
                SegmentResult("chrX", 0, 200_000, -0.45, -6.0, 1.0, 40, "loss"),
                copy_number=None,
                baseline_ploidy=1,
                mosaic_fraction=0.25,
                mosaic_ci=(0.18, 0.32),
            ),
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            html_path = Path(tmpdir) / "germline_mosaic.html"
            render_genome_plot(
                html_path, bins, segs, contig_lengths, sample_name="GMOS_01"
            )
            html = html_path.read_text(encoding="utf-8")

        payload = extract_plot_payload(html)
        self.assertEqual(payload["segment_mosaic_fracs"], [None, 0.3, 0.2, None, 0.25])
        out_asc = run_viewer_in_node(
            self,
            html,
            actions=[
                {"kind": "sort", "key": "cn"},
                {"kind": "click_id", "id": "ab-export-btn"},
            ],
        )
        tbody = str(out_asc["tbodyHtml"])
        self.assertIn("mos (30.0%)", tbody)
        self.assertIn("mos (20.0%)", tbody)
        self.assertIn("mos (25.0%)", tbody)
        self.assertEqual(out_asc["rowSegIndices"], [4, 0, 1, 2, 3])
        tsv_lines = str(out_asc["tsvText"]).strip().splitlines()
        hdr = tsv_lines[0].split("\t")
        cn_i = hdr.index("copy_number")
        self.assertEqual(hdr[cn_i + 1], "mosaic_fraction")
        self.assertEqual(
            tsv_lines[1].split("\t")[cn_i : cn_i + 2], ["mos (25.0%)", "0.2500"]
        )
        self.assertEqual(tsv_lines[2].split("\t")[cn_i : cn_i + 2], ["1", ""])
        self.assertEqual(
            tsv_lines[4].split("\t")[cn_i : cn_i + 2], ["mos (20.0%)", "0.2000"]
        )


if __name__ == "__main__":
    unittest.main()
