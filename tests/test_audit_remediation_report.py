"""Regression tests for Commit 8 report hardening and gene-track optimization."""

from __future__ import annotations

import gzip
import json
import math
import subprocess
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import pyarrow as pa
import pysam
from helpers import (
    extract_plot_payload,
    make_bin_result,
    require_node_binary,
    run_viewer_in_node,
)

from ccnv.models import (
    BRANCH_MALE_SEX,
    BRANCH_PRENATAL_FFY,
    Cytoband,
    FetalFractionResult,
    SCAResult,
    SegmentResult,
)
from ccnv.report import (
    build_vcf_header,
    render_genome_plot,
    resolve_segment_ploidies,
    write_bins_bed_streaming,
    write_bins_vcf,
    write_outputs,
    write_segments_bed_streaming,
    write_segments_vcf,
)
from ccnv.report._common import validate_contig_name


def _make_prenatal(
    *,
    fetal_sex: str = "M",
    active_ff: float = 0.12,
    gestation: str = "singleton",
    fetal_sexes: tuple[str, ...] | None = None,
    sca_call: str = "XY",
) -> FetalFractionResult:
    return FetalFractionResult(
        fetal_sex=fetal_sex,
        active_ff=active_ff,
        active_ff_source="FFY",
        ffy=active_ff,
        ffx=0.0,
        ffa=active_ff,
        chrx_ratio=0.95,
        chry_score=0.005,
        yfrac_threshold=0.004,
        sca=SCAResult(sca_call, False, 0.99, 0.0),
        gestation=gestation,
        fetal_sexes=fetal_sexes,
        effective_ff=active_ff if math.isfinite(active_ff) else None,
    )


class TestReportHardening(unittest.TestCase):
    def test_contig_validation_rejects_leading_hash_star_and_nul(self) -> None:
        for ok in ("chr1", "scaffold_1.2", "1#mid", "a*b"):
            with self.subTest(ok=ok):
                validate_contig_name(ok)

        hdr_b = build_vcf_header({"chr1": 1_000}, "S1", "bins")
        hdr_s = build_vcf_header({"chr1": 1_000}, "S1", "segments")
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            for bad in ("#chr1", "*chr1", "chr1\x00x"):
                b_in = (make_bin_result("autosomal", (bad,), [0], [100]),)
                s_in = (SegmentResult(bad, 0, 100, 0.4, 3.5, 1.0, 1, "gain"),)
                with self.subTest(bad=bad):
                    with self.assertRaises(ValueError):
                        validate_contig_name(bad)
                    with self.assertRaises(ValueError):
                        build_vcf_header({bad: 1_000}, "S1", "segments")
                    with self.assertRaises(ValueError):
                        write_bins_vcf(root / "b.vcf.gz", hdr_b, b_in, "S1")
                    with self.assertRaises(ValueError):
                        write_segments_vcf(root / "s.vcf.gz", hdr_s, s_in, "S1")
                    with self.assertRaises(ValueError):
                        write_bins_bed_streaming(root / "b.bed.gz", b_in)
                    with self.assertRaises(ValueError):
                        write_segments_bed_streaming(root / "s.bed.gz", s_in)

    def test_vcf_header_fetal_fraction_handles_nonfinite_and_negative_zero(
        self,
    ) -> None:
        for bad_ff in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(bad_ff=bad_ff):
                hdr = build_vcf_header(
                    {"chr1": 1_000},
                    "S1",
                    "segments",
                    prenatal_result=_make_prenatal(active_ff=bad_ff),
                )
                self.assertIn("##fetalFraction=.", hdr)

        hdr_neg_zero = build_vcf_header(
            {"chr1": 1_000},
            "S1",
            "segments",
            prenatal_result=_make_prenatal(active_ff=-0.0),
        )
        self.assertIn("##fetalFraction=0.0000", hdr_neg_zero)

    def test_vcf_writers_emit_dot_for_empty_branch_and_validate_sample_and_coords(
        self,
    ) -> None:
        hdr_b = build_vcf_header({"chr1": 1_000}, "S1", "bins")
        hdr_s = build_vcf_header({"chr1": 1_000}, "S1", "segments")
        ok_bin = (make_bin_result("", ("chr1",), [0], [500], 0.1, 1.2),)
        ok_seg = (SegmentResult("chr1", 0, 500, 0.5, 4.0, 1.0, 1, "gain"),)

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            empty_branch_vcf = root / "empty_branch.vcf.gz"
            write_bins_vcf(
                empty_branch_vcf,
                hdr_b,
                ok_bin,
                "S1",
                contig_lengths={"chr1": 1_000},
            )
            with gzip.open(empty_branch_vcf, "rt", encoding="utf-8") as handle:
                rec_line = next(
                    line for line in handle.read().splitlines() if line[:1] != "#"
                )
            self.assertIn("BRANCH=.", rec_line.split("\t")[7])
            with pysam.VariantFile(str(empty_branch_vcf)) as vf:
                records = list(vf)
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0].info["BRANCH"], ".")

            for bad_name in ("", "   ", "S\t1", "S\n1", "S\r1", "S\x001"):
                with self.subTest(bad_name=bad_name):
                    with self.assertRaisesRegex(ValueError, "sample_name"):
                        build_vcf_header({"chr1": 1_000}, bad_name, "segments")
                    with self.assertRaisesRegex(ValueError, "sample_name"):
                        write_bins_vcf(root / "bad_b.vcf.gz", hdr_b, ok_bin, bad_name)
                    with self.assertRaisesRegex(ValueError, "sample_name"):
                        write_segments_vcf(
                            root / "bad_s.vcf.gz", hdr_s, ok_seg, bad_name
                        )

            for start, end in ((-1, 100), (100, 100), (200, 100)):
                with self.subTest(start=start, end=end):
                    bad_bin_out = root / f"bad_bin_{start}_{end}.vcf.gz"
                    with self.assertRaises(ValueError):
                        write_bins_vcf(
                            bad_bin_out,
                            hdr_b,
                            (make_bin_result("autosomal", ("chr1",), [start], [end]),),
                            "S1",
                        )
                    self.assertFalse(bad_bin_out.exists())

                    bad_seg_out = root / f"bad_seg_{start}_{end}.vcf.gz"
                    with self.assertRaises(ValueError):
                        write_segments_vcf(
                            bad_seg_out,
                            hdr_s,
                            (
                                SegmentResult(
                                    "chr1", start, end, 0.5, 4.0, 1.0, 1, "gain"
                                ),
                            ),
                            "S1",
                        )
                    self.assertFalse(bad_seg_out.exists())

                    bad_tbl = pa.table(
                        {
                            "contig": pa.array(["chr1"], type=pa.string()),
                            "start": pa.array([start], type=pa.int64()),
                            "end": pa.array([end], type=pa.int64()),
                            "ratio": pa.array([0.5], type=pa.float64()),
                            "zscore": pa.array([4.0], type=pa.float64()),
                            "weight": pa.array([1.0], type=pa.float64()),
                            "bin_count": pa.array([1], type=pa.int64()),
                            "call": pa.array(["gain"], type=pa.string()),
                        }
                    )
                    bad_tbl_out = root / f"bad_tbl_{start}_{end}.vcf.gz"
                    with self.assertRaises(ValueError):
                        write_segments_vcf(
                            bad_tbl_out,
                            hdr_s,
                            (),
                            "S1",
                            segments_table=bad_tbl,
                        )
                    self.assertFalse(bad_tbl_out.exists())

    def test_resolve_segment_ploidies_and_outputs_html_iscn_parity(self) -> None:
        male_bins = (
            make_bin_result(BRANCH_MALE_SEX, ("chrX",), [0], [10_000_000], -0.8, -6.0),
        )
        male_seg = SegmentResult("chrX", 0, 10_000_000, -0.8, -6.0, 1.0, 10, "loss")
        self.assertEqual(resolve_segment_ploidies((male_seg,), male_bins), (1,))

        prenatal_xy = _make_prenatal(
            fetal_sex="M", active_ff=0.12, gestation="singleton", sca_call="XY"
        )
        xy_bins = (
            make_bin_result("autosomal", ("chrX",), [0], [10_000_000], 0.0, 0.0),
            make_bin_result(
                BRANCH_PRENATAL_FFY, ("chrY",), [0], [10_000_000], 0.0, 0.0
            ),
        )
        xy_segs = (
            replace(
                SegmentResult("chrX", 0, 5_000_000, -0.2, -5.0, 1.0, 10, "loss"),
                origin_call="FETAL_CONSTITUTIONAL",
            ),
            replace(
                SegmentResult(
                    "chrX", 5_000_000, 10_000_000, -0.2, -5.0, 1.0, 10, "loss"
                ),
                origin_call="MATERNAL_UNINHERITED",
            ),
            replace(
                SegmentResult("chrX", 0, 5_000_000, -0.2, -5.0, 1.0, 10, "loss"),
                discordant=True,
                discordance_reason="SCA_DISCORDANT",
            ),
            SegmentResult("chrY", 0, 10_000_000, -0.5, -5.0, 1.0, 10, "loss"),
        )
        self.assertEqual(
            resolve_segment_ploidies(xy_segs, xy_bins, prenatal_xy),
            (1, 2, 2, 1),
        )

        mm_twin = _make_prenatal(
            fetal_sex="M",
            active_ff=0.12,
            gestation="twin",
            fetal_sexes=("M", "M"),
            sca_call="XY",
        )
        self.assertEqual(
            resolve_segment_ploidies((xy_segs[3],), xy_bins, mm_twin),
            (2,),
        )

        cyto_xy = (
            Cytoband("chrX", 0, 10_000_000, "p22.33", "gneg"),
            Cytoband("chrY", 0, 10_000_000, "q11.22", "gpos50"),
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            out_male = write_outputs(
                root / "male",
                male_bins,
                (male_seg,),
                {"chrX": 10_000_000},
                plot=True,
                vcf=True,
                cytobands=cyto_xy,
                genome_build="GRCh38",
            )
            direct_male_html = root / "male_direct.html"
            render_genome_plot(
                direct_male_html,
                male_bins,
                (male_seg,),
                {"chrX": 10_000_000},
                cytobands=cyto_xy,
                genome_build="GRCh38",
            )
            expected_male_iscn = "seq[GRCh38] Xp22.33(1_10000000)x0~1"
            with gzip.open(out_male.calls_bed, "rt", encoding="utf-8") as handle:
                self.assertEqual(
                    handle.read().splitlines()[1].split("\t")[-1], expected_male_iscn
                )
            if out_male.calls_vcf is None or out_male.plot_html is None:
                self.fail("Expected calls_vcf and plot_html")
            with gzip.open(out_male.calls_vcf, "rt", encoding="utf-8") as handle:
                self.assertIn(
                    "ISCN=seq[GRCh38]%20Xp22.33(1_10000000)x0~1", handle.read()
                )
            self.assertEqual(
                extract_plot_payload(out_male.plot_html.read_text(encoding="utf-8"))[
                    "segment_iscns"
                ],
                [expected_male_iscn],
            )
            self.assertEqual(
                extract_plot_payload(direct_male_html.read_text(encoding="utf-8"))[
                    "segment_iscns"
                ],
                [expected_male_iscn],
            )

            out_xy = write_outputs(
                root / "xy",
                xy_bins,
                (xy_segs[0],),
                {"chrX": 10_000_000, "chrY": 10_000_000},
                plot=True,
                vcf=True,
                cytobands=cyto_xy,
                prenatal_result=prenatal_xy,
                mode="prenatal",
                genome_build="GRCh38",
            )
            expected_xy_iscn = "seq[GRCh38] Xp22.33(1_5000000)x0~1"
            with gzip.open(out_xy.calls_bed, "rt", encoding="utf-8") as handle:
                self.assertEqual(
                    handle.read().splitlines()[1].split("\t")[-1], expected_xy_iscn
                )
            if out_xy.calls_vcf is None or out_xy.plot_html is None:
                self.fail("Expected prenatal calls_vcf and plot_html")
            with gzip.open(out_xy.calls_vcf, "rt", encoding="utf-8") as handle:
                self.assertIn(
                    "ISCN=seq[GRCh38]%20Xp22.33(1_5000000)x0~1", handle.read()
                )
            self.assertEqual(
                extract_plot_payload(out_xy.plot_html.read_text(encoding="utf-8"))[
                    "segment_iscns"
                ],
                [expected_xy_iscn],
            )

    def test_aberrations_table_gates_mosaic_fraction_on_call_match(self) -> None:
        contig_lengths = {"chr1": 400_000}
        bins = (
            make_bin_result(
                "autosomal",
                ("chr1", "chr1"),
                [0, 200_000],
                [200_000, 400_000],
                [0.25, 0.30],
                [2.5, 4.5],
            ),
        )
        segs = (
            replace(
                SegmentResult("chr1", 0, 200_000, 0.25, 2.5, 1.0, 20, None),
                copy_number=None,
                mosaic_fraction=0.35,
                origin_call="PLACENTAL_MOSAIC",
            ),
            replace(
                SegmentResult("chr1", 200_000, 400_000, 0.30, 4.5, 1.0, 20, "gain"),
                copy_number=None,
                mosaic_fraction=0.35,
                origin_call="PLACENTAL_MOSAIC",
            ),
        )
        cytobands = (
            Cytoband("chr1", 0, 200_000, "p36.33", "gneg"),
            Cytoband("chr1", 200_000, 400_000, "p36.32", "gpos25"),
        )
        prenatal = _make_prenatal(fetal_sex="F", active_ff=0.12, sca_call="XX")
        with tempfile.TemporaryDirectory() as tmpdir:
            html_path = Path(tmpdir) / "mosaic_gate.html"
            render_genome_plot(
                html_path,
                bins,
                segs,
                contig_lengths,
                cytobands=cytobands,
                z_threshold=3.0,
                prenatal_result=prenatal,
                genome_build="GRCh38",
            )
            html = html_path.read_text(encoding="utf-8")

        out = run_viewer_in_node(
            self,
            html,
            actions=[
                {"kind": "set_z", "value": "2.0"},
                {"kind": "click_id", "id": "ab-export-btn"},
            ],
        )
        self.assertEqual(out["rowSegIndices"], [0, 1])
        tbody = str(out["tbodyHtml"])
        rows = tbody.split("</tr>")
        row0 = rows[0]
        row1 = rows[1]

        self.assertIn('<td class="ab-cn">\u2014</td>', row0)
        self.assertIn("seq[GRCh38] 1p36.33(1_200000)x2~3", row0)
        self.assertNotIn("x3[0.35]", row0)
        self.assertNotIn("PLACENTAL_MOSAIC (35.0%)", row0)

        self.assertIn('<td class="ab-cn">mos (35.0%)</td>', row1)
        self.assertIn("seq[GRCh38] 1p36.32(200001_400000)x3[0.35]", row1)
        self.assertIn("PLACENTAL_MOSAIC (35.0%)", row1)

        tsv_lines = str(out["tsvText"]).strip().splitlines()
        hdr = tsv_lines[0].split("\t")
        mos_i = hdr.index("mosaic_fraction")
        self.assertEqual(tsv_lines[1].split("\t")[mos_i], "")
        self.assertEqual(tsv_lines[2].split("\t")[mos_i], "0.3500")

    def test_gene_track_binary_search_parity_and_trace_caching(self) -> None:
        node_bin = require_node_binary(self)
        gene_js_path = (
            Path(__file__).resolve().parents[1]
            / "src"
            / "ccnv"
            / "report"
            / "templates"
            / "gene_track.js"
        )
        gene_js = gene_js_path.read_text(encoding="utf-8")
        script = f"""
{gene_js}
const contigs = ["chr1", "chr2"];
const lengths = [10000000, 10000000];
const offsets = new Float64Array([0, 10000000]);
const contigMap = new Map([["chr1", 0], ["1", 0], ["chr2", 1], ["2", 1]]);

const genes = [];
for (let i = 0; i < 40; i++) {{
  const s = i * 200000;
  genes.push({{ ci: 0, s, e: s + 120000, st: "+", name: `G1_${{i}}` }});
}}
for (let i = 0; i < 20; i++) {{
  const s = i * 300000;
  genes.push({{ ci: 1, s, e: s + 100000, st: "-", name: `G2_${{i}}` }});
}}
const n = genes.length;
const gC = new Uint16Array(n);
const gS = new Uint32Array(n);
const gE = new Uint32Array(n);
const strands = [];
const names = [];
for (let i = 0; i < n; i++) {{
  gC[i] = genes[i].ci;
  gS[i] = genes[i].s;
  gE[i] = genes[i].e;
  strands.push(genes[i].st);
  names.push(genes[i].name);
}}
const enc = arr => Buffer.from(arr.buffer, arr.byteOffset, arr.byteLength).toString("base64");
const b64 = (s, T) => {{
  const buf = Buffer.from(s, "base64");
  return new T(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength));
}};
const D = {{
  contigs,
  lengths,
  genes: {{ n, c: enc(gC), s: enc(gS), e: enc(gE), st: strands.join(""), names: names.join("\\n") }}
}};
const track = initGeneTrack({{
  D, b64, offsets,
  escHtml: s => String(s),
  stripChr: s => String(s).toLowerCase().replace(/^chr/, ""),
  contigMap,
  fmtInt: v => String(v),
  fmtSpanMb: (s, e) => `${{((e - s) / 1e6).toFixed(2)}} Mb`
}});
const plotEl = {{ clientWidth: 1000, clientHeight: 500, _fullLayout: {{ xaxis: {{ _length: 925 }}, yaxis3: {{ _length: 95 }}, yaxis2: {{ _length: 95 }} }} }};

// Include a wide early segment spanning past shorter nested segments to stress prefixMaxEnd binary search
const segs1 = new Map([
  [0, [
    {{ s: 250000, e: 350000, activeCall: "gain", isDisc: false }},
    {{ s: 100000, e: 2500000, activeCall: "loss", isDisc: false }},
    {{ s: 1200000, e: 1250000, activeCall: "gain", isDisc: false }},
    {{ s: 1800000, e: 1850000, activeCall: null, isDisc: true }},
    {{ s: 4000000, e: 4500000, activeCall: "gain", isDisc: false }}
  ]],
  [1, [
    {{ s: 500000, e: 1600000, activeCall: "gain", isDisc: false }}
  ]]
]);
const segs1Equiv = new Map([
  [1, [{{ s: 500000, e: 1600000, activeCall: "gain", isDisc: false }}]],
  [0, [
    {{ s: 4000000, e: 4500000, activeCall: "gain", isDisc: false }},
    {{ s: 1800000, e: 1850000, activeCall: null, isDisc: true }},
    {{ s: 1200000, e: 1250000, activeCall: "gain", isDisc: false }},
    {{ s: 250000, e: 350000, activeCall: "gain", isDisc: false }},
    {{ s: 100000, e: 2500000, activeCall: "loss", isDisc: false }}
  ]]
]);
const segs2 = new Map([
  [0, [{{ s: 100000, e: 600000, activeCall: "gain", isDisc: false }}]]
]);

const t1 = track.buildGeneTraces(segs1, [0, 20000000], "y3", plotEl);
const t2 = track.buildGeneTraces(segs1Equiv, [0, 1000000], "y3", plotEl);
const t3 = track.buildGeneTraces(segs2, [0, 20000000], "y3", plotEl);
const t4 = track.buildGeneTraces(segs2, [0, 20000000], "y2", plotEl);

const oracle = {{ neutral: 0, gain: 0, loss: 0, disc: 0 }};
for (const g of genes) {{
  let st = "neutral", bestOv = 0;
  for (const seg of (segs1.get(g.ci) || [])) {{
    if (seg.e <= g.s || seg.s >= g.e) continue;
    if (seg.isDisc) {{ st = "disc"; break; }}
    const ov = Math.min(g.e, seg.e) - Math.max(g.s, seg.s);
    if (ov > bestOv) {{ bestOv = ov; st = seg.activeCall; }}
  }}
  oracle[st]++;
}}
const counts = {{
  neutral: t1[0].x.length / 4,
  gain: t1[1].x.length / 4,
  loss: t1[2].x.length / 4,
  disc: t1[3].x.length / 4
}};
const cacheHitSameRefs = [0, 1, 2, 3].every(k => t2[k].x === t1[k].x && t2[k].y === t1[k].y && t2[k].text === t1[k].text);
const labelUpdated = t2[4].x.length !== t1[4].x.length;
const invalidatesOnSeg = t3[0].x !== t1[0].x;
const invalidatesOnAxis = t4[0].x !== t3[0].x && t4[0].yaxis === "y2";
console.log(JSON.stringify({{ oracle, counts, cacheHitSameRefs, labelUpdated, invalidatesOnSeg, invalidatesOnAxis }}));
"""
        proc = subprocess.run(
            [node_bin, "-e", script],
            check=True,
            capture_output=True,
            text=True,
        )
        res = json.loads(proc.stdout)
        self.assertEqual(res["counts"], res["oracle"])
        self.assertTrue(res["cacheHitSameRefs"])
        self.assertTrue(res["labelUpdated"])
        self.assertTrue(res["invalidatesOnSeg"])
        self.assertTrue(res["invalidatesOnAxis"])


if __name__ == "__main__":
    unittest.main()
