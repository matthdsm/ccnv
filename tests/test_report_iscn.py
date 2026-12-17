"""Unit and integration tests for ISCN 2020/2024 copy-number notation outputs."""

from __future__ import annotations

import gzip
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from helpers import make_bin_result, run_viewer_in_node

from ccnv.models import Cytoband, FetalFractionResult, SCAResult, SegmentResult
from ccnv.report import (
    CALLS_BED_HEADER,
    PRENATAL_CALLS_BED_HEADER,
    annotate_segments_iscn,
    build_vcf_header,
    format_iscn_notation,
    infer_contig_ploidies,
    render_genome_plot,
    resolve_cytoband_bounds,
    write_outputs,
    write_segments_vcf,
)


class TestIscnNotation(unittest.TestCase):
    def test_format_iscn_notation_variants(self) -> None:
        bands_by_contig = {
            "chr17": (
                Cytoband("chr17", 10_000_000, 15_000_000, "p12", "gpos50"),
                Cytoband("chr17", 15_000_000, 20_000_000, "p11.2", "gneg"),
                Cytoband("chr17", 40_000_000, 43_000_000, "q21.2", "gneg"),
                Cytoband("chr17", 43_000_000, 46_000_000, "q21.31", "gpos25"),
            ),
            "chrX": (Cytoband("chrX", 0, 2_000_000, "chrXp22.33", "gneg"),),
        }
        # Single band with GRCh38 build and integer CN=1
        self.assertEqual(
            format_iscn_notation(
                "chr17",
                11_000_000,
                14_000_000,
                "loss",
                bands_by_contig,
                copy_number=1,
                genome_build="GRCh38",
            ),
            "seq[GRCh38] 17p12(11000001_14000000)x1",
        )
        # Multi-band span omits hyphen between start and end band; CN=3
        self.assertEqual(
            format_iscn_notation(
                "chr17",
                14_000_000,
                17_000_000,
                "gain",
                bands_by_contig,
                copy_number=3,
                genome_build="GRCh38",
            ),
            "seq[GRCh38] 17p12p11.2(14000001_17000000)x3",
        )
        # Homozygous deletion CN=0
        self.assertEqual(
            format_iscn_notation(
                "chr17",
                41_000_000,
                45_000_000,
                "loss",
                bands_by_contig,
                copy_number=0,
                genome_build="GRCh38",
            ),
            "seq[GRCh38] 17q21.2q21.31(41000001_45000000)x0",
        )
        # Haploid male chrX gain CN=2 with redundant chrX prefix stripped from band name
        self.assertEqual(
            format_iscn_notation(
                "chrX",
                500_000,
                1_500_000,
                "gain",
                bands_by_contig,
                copy_number=2,
                genome_build="GRCh38",
            ),
            "seq[GRCh38] Xp22.33(500001_1500000)x2",
        )
        # Custom cytobands without known assembly omit [GRCh38]
        self.assertEqual(
            format_iscn_notation(
                "chr17",
                14_000_000,
                17_000_000,
                "gain",
                bands_by_contig,
                copy_number=4,
                genome_build=None,
            ),
            "seq 17p12p11.2(14000001_17000000)x4",
        )
        # Prenatal mosaic fraction bracket notation
        self.assertEqual(
            format_iscn_notation(
                "chr17",
                14_000_000,
                17_000_000,
                "gain",
                bands_by_contig,
                mosaic_fraction=0.35,
                genome_build="GRCh38",
            ),
            "seq[GRCh38] 17p12p11.2(14000001_17000000)x3[0.35]",
        )
        self.assertEqual(
            format_iscn_notation(
                "chr17",
                41_000_000,
                45_000_000,
                "loss",
                bands_by_contig,
                mosaic_fraction=0.25,
                genome_build="GRCh38",
            ),
            "seq[GRCh38] 17q21.2q21.31(41000001_45000000)x1[0.25]",
        )
        # Non-integer copy number without mosaic fraction -> x2~3 / x1~2
        self.assertEqual(
            format_iscn_notation(
                "chr17",
                14_000_000,
                17_000_000,
                "gain",
                bands_by_contig,
                genome_build="GRCh38",
            ),
            "seq[GRCh38] 17p12p11.2(14000001_17000000)x2~3",
        )
        self.assertEqual(
            format_iscn_notation(
                "chr17",
                41_000_000,
                45_000_000,
                "loss",
                bands_by_contig,
                genome_build="GRCh38",
            ),
            "seq[GRCh38] 17q21.2q21.31(41000001_45000000)x1~2",
        )
        # Neutral call or unmapped contig returns None
        self.assertIsNone(
            format_iscn_notation("chr17", 14_000_000, 17_000_000, None, bands_by_contig)
        )
        self.assertIsNone(
            format_iscn_notation(
                "chr99", 0, 1_000_000, "gain", bands_by_contig, copy_number=3
            )
        )
        # Unsorted bands, whitespace-padded/blank names, and lowercase chrx/chry normalize cleanly
        unsorted = {
            "chrx": (
                Cytoband("chrx", 2_000_000, 4_000_000, " q21 ", "gpos25"),
                Cytoband("chrx", 0, 2_000_000, "   ", "gneg"),
                Cytoband("chrx", 0, 2_000_000, " chrXp22.33 ", "gneg"),
            ),
        }
        self.assertEqual(
            resolve_cytoband_bounds("chrx", 500_000, 1_500_000, unsorted),
            ("p22.33", "p22.33"),
        )
        self.assertEqual(
            format_iscn_notation(
                "chrx",
                500_000,
                3_000_000,
                "loss",
                unsorted,
                baseline_ploidy=1,
                genome_build="GRCh38",
            ),
            "seq[GRCh38] Xp22.33q21(500001_3000000)x0~1",
        )
        # Haploid mosaic loss/gain and boundary mosaic fractions avoid [0.00] / [1.00]
        self.assertEqual(
            format_iscn_notation(
                "chrX",
                500_000,
                1_500_000,
                "loss",
                bands_by_contig,
                mosaic_fraction=0.35,
                baseline_ploidy=1,
                genome_build="GRCh38",
            ),
            "seq[GRCh38] Xp22.33(500001_1500000)x0[0.35]",
        )
        self.assertEqual(
            format_iscn_notation(
                "chr17",
                14_000_000,
                17_000_000,
                "gain",
                bands_by_contig,
                mosaic_fraction=0.004,
                genome_build="GRCh38",
            ),
            "seq[GRCh38] 17p12p11.2(14000001_17000000)x2~3",
        )
        self.assertEqual(
            format_iscn_notation(
                "chr17",
                14_000_000,
                17_000_000,
                "gain",
                bands_by_contig,
                mosaic_fraction=0.996,
                genome_build="GRCh38",
            ),
            "seq[GRCh38] 17p12p11.2(14000001_17000000)x2~3",
        )

    def test_vcf_iscn_escaping_and_declared_header_guard(self) -> None:
        contig_lengths = {"chr17": 20_000_000}
        seg = replace(
            SegmentResult("chr17", 1_000_000, 2_000_000, 0.8, 6.0, 1.0, 10, "gain"),
            copy_number=3,
            iscn="seq 17p12;a=b,c%\x0b\x0c(1000001_2000000)x3",
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            declared_vcf = Path(tmpdir) / "declared.vcf.gz"
            declared_hdr = build_vcf_header(
                contig_lengths, "S1", "segments", include_iscn=True
            )
            write_segments_vcf(
                declared_vcf,
                declared_hdr,
                (seg,),
                "S1",
                calls_only=True,
                contig_lengths=contig_lengths,
            )
            with gzip.open(declared_vcf, "rt", encoding="utf-8") as handle:
                lines = [l for l in handle.read().splitlines() if not l.startswith("#")]
            self.assertEqual(len(lines), 1)
            self.assertIn(
                ";ISCN=seq%2017p12%3Ba%3Db%2Cc%25%0B%0C(1000001_2000000)x3",
                lines[0].split("\t")[7],
            )
            # Without include_iscn=True in header, write_segments_vcf must NOT emit undeclared INFO/ISCN
            undeclared_vcf = Path(tmpdir) / "undeclared.vcf.gz"
            undeclared_hdr = build_vcf_header(contig_lengths, "S1", "segments")
            write_segments_vcf(
                undeclared_vcf,
                undeclared_hdr,
                (seg,),
                "S1",
                calls_only=True,
                contig_lengths=contig_lengths,
            )
            with gzip.open(undeclared_vcf, "rt", encoding="utf-8") as handle:
                self.assertNotIn(";ISCN=", handle.read())

    def test_haploid_sex_chromosomes_in_python_and_live_html_viewer(self) -> None:
        contig_lengths = {"chrX": 10_000_000, "chrY": 10_000_000}
        cytobands = (
            Cytoband("chrX", 0, 5_000_000, "p22.33", "gneg"),
            Cytoband("chrY", 0, 5_000_000, "q11.22", "gpos50"),
        )
        # Prenatal singleton XY: chrY haploid loss (copy_number=None) -> x0~1, fetal chrX mosaic -> x0[0.35], maternal chrX -> x1[0.35]
        prenatal_bins = (
            make_bin_result("female_sex", ("chrX",), [0], [5_000_000], [-0.1], [-4.0]),
            make_bin_result(
                "prenatal_ffy", ("chrY",), [0], [5_000_000], [-0.5], [-4.5]
            ),
        )
        prenatal_xy = FetalFractionResult(
            fetal_sex="M",
            active_ff=0.10,
            active_ff_source="FFY",
            ffy=0.10,
            ffx=0.10,
            ffa=0.10,
            chrx_ratio=0.95,
            chry_score=0.10,
            yfrac_threshold=0.005,
            sca=SCAResult(
                call="XY", confidence=0.99, is_aneuploid=False, chrx_zscore=-5.0
            ),
        )
        ploidies_xy = infer_contig_ploidies(prenatal_bins, prenatal_xy)
        self.assertEqual(ploidies_xy, {"chrX": 1, "chrY": 1})
        p_segs = (
            replace(
                SegmentResult(
                    "chrY", 1_000_000, 3_000_000, -0.5, -4.5, 1.0, 10, "loss"
                ),
                copy_number=None,
                q_value=1e-4,
            ),
            replace(
                SegmentResult("chrX", 500_000, 1_500_000, -0.1, -4.0, 1.0, 10, "loss"),
                copy_number=None,
                q_value=1e-4,
                origin_call="PLACENTAL_MOSAIC",
                mosaic_fraction=0.35,
            ),
            replace(
                SegmentResult(
                    "chrX", 2_000_000, 3_000_000, -0.2, -4.0, 1.0, 10, "loss"
                ),
                copy_number=None,
                q_value=1e-4,
                origin_call="MATERNAL_MOSAIC",
                mosaic_fraction=0.35,
            ),
        )
        p_ann = annotate_segments_iscn(
            p_segs, cytobands, genome_build="GRCh38", contig_ploidy=ploidies_xy
        )
        self.assertEqual(p_ann[0].iscn, "seq[GRCh38] Yq11.22(1000001_3000000)x0~1")
        self.assertEqual(p_ann[1].iscn, "seq[GRCh38] Xp22.33(500001_1500000)x0[0.35]")
        self.assertEqual(p_ann[2].iscn, "seq[GRCh38] Xp22.33(2000001_3000000)x1[0.35]")

        # Germline male_sex chrX neutral segment promoted via live |Z| lowering -> x0~1 in HTML viewer
        male_bins = (
            make_bin_result("male_sex", ("chrX",), [0], [5_000_000], [-0.4], [-2.5]),
        )
        male_segs = (
            replace(
                SegmentResult("chrX", 1_000_000, 3_000_000, -0.4, -2.5, 1.0, 10, None),
                copy_number=1,
                q_value=0.01,
            ),
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            html_path = Path(tmpdir) / "male_haploid.html"
            render_genome_plot(
                html_path,
                male_bins,
                male_segs,
                contig_lengths,
                cytobands=cytobands,
                z_threshold=3.0,
                genome_build="GRCh38",
            )
            out = run_viewer_in_node(
                self,
                html_path.read_text(encoding="utf-8"),
                actions=[{"kind": "set_z", "value": "2.0"}],
            )
            self.assertIn(
                "seq[GRCh38] Xp22.33(1000001_3000000)x0~1", str(out["tbodyHtml"])
            )

    def test_calls_bed_and_vcf_emit_iscn_while_segments_remain_unchanged(self) -> None:
        contig_lengths = {"chr17": 50_000_000}
        bins = (
            make_bin_result(
                "autosomal",
                ("chr17", "chr17", "chr17"),
                [14_000_000, 20_000_000, 41_000_000],
                [17_000_000, 40_000_000, 45_000_000],
                [0.6, 0.0, -3.2],
                [6.0, 0.0, -8.0],
            ),
        )
        segs = (
            replace(
                SegmentResult(
                    "chr17", 14_000_000, 17_000_000, 0.6, 6.0, 1.0, 10, "gain"
                ),
                copy_number=3,
                q_value=1e-6,
            ),
            replace(
                SegmentResult("chr17", 20_000_000, 40_000_000, 0.0, 0.0, 1.0, 20, None),
                copy_number=2,
                q_value=0.9,
            ),
            replace(
                SegmentResult(
                    "chr17", 41_000_000, 45_000_000, -3.2, -8.0, 1.0, 10, "loss"
                ),
                copy_number=0,
                q_value=1e-8,
            ),
        )
        cytobands = (
            Cytoband("chr17", 10_000_000, 15_000_000, "p12", "gpos50"),
            Cytoband("chr17", 15_000_000, 20_000_000, "p11.2", "gneg"),
            Cytoband("chr17", 40_000_000, 43_000_000, "q21.2", "gneg"),
            Cytoband("chr17", 43_000_000, 46_000_000, "q21.31", "gpos25"),
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            prefix = Path(tmpdir) / "germline_iscn"
            outputs = write_outputs(
                prefix=prefix,
                bins=bins,
                segments=segs,
                contig_lengths=contig_lengths,
                plot=False,
                vcf=True,
                cytobands=cytobands,
                genome_build="GRCh38",
            )
            with gzip.open(outputs.calls_bed, "rt", encoding="utf-8") as handle:
                call_lines = handle.read().splitlines()
            self.assertEqual(tuple(call_lines[0].split("\t")), CALLS_BED_HEADER)
            self.assertEqual(
                call_lines[1].split("\t")[-1],
                "seq[GRCh38] 17p12p11.2(14000001_17000000)x3",
            )
            self.assertEqual(
                call_lines[2].split("\t")[-1],
                "seq[GRCh38] 17q21.2q21.31(41000001_45000000)x0",
            )
            with gzip.open(outputs.segments_bed, "rt", encoding="utf-8") as handle:
                seg_header = handle.readline().strip().split("\t")
            self.assertNotIn("iscn", seg_header)

            assert outputs.calls_vcf is not None
            assert outputs.segments_vcf is not None
            with gzip.open(outputs.calls_vcf, "rt", encoding="utf-8") as handle:
                calls_vcf_lines = handle.read().splitlines()
            self.assertTrue(
                any(line.startswith("##INFO=<ID=ISCN,") for line in calls_vcf_lines)
            )
            vcf_records = [l for l in calls_vcf_lines if not l.startswith("#")]
            self.assertEqual(len(vcf_records), 2)
            self.assertIn(
                ";ISCN=seq[GRCh38]%2017p12p11.2(14000001_17000000)x3",
                vcf_records[0].split("\t")[7],
            )
            self.assertIn(
                ";ISCN=seq[GRCh38]%2017q21.2q21.31(41000001_45000000)x0",
                vcf_records[1].split("\t")[7],
            )
            with gzip.open(outputs.segments_vcf, "rt", encoding="utf-8") as handle:
                seg_vcf_text = handle.read()
            self.assertNotIn("ID=ISCN", seg_vcf_text)
            self.assertNotIn(";ISCN=", seg_vcf_text)

    def test_prenatal_calls_bed_and_html_table_iscn_with_live_threshold_parity(
        self,
    ) -> None:
        contig_lengths = {"chr17": 50_000_000}
        bins = (
            make_bin_result(
                "autosomal",
                ("chr17", "chr17", "chr17"),
                [14_000_000, 25_000_000, 41_000_000],
                [17_000_000, 28_000_000, 45_000_000],
                [0.12, 0.08, -0.15],
                [4.5, 2.4, -5.0],
            ),
        )
        segs = (
            replace(
                SegmentResult(
                    "chr17", 14_000_000, 17_000_000, 0.12, 4.5, 1.0, 10, "gain"
                ),
                q_value=1e-4,
                origin_call="PLACENTAL_MOSAIC",
                mosaic_fraction=0.35,
            ),
            # Neutral at z>=3.0, promoted when user lowers |Z|>=2.0 in HTML viewer
            replace(
                SegmentResult(
                    "chr17", 25_000_000, 28_000_000, 0.08, 2.4, 1.0, 10, None
                ),
                q_value=0.01,
            ),
            replace(
                SegmentResult(
                    "chr17", 41_000_000, 45_000_000, -0.15, -5.0, 1.0, 10, "loss"
                ),
                q_value=1e-5,
                origin_call="FETAL_CONSTITUTIONAL",
            ),
        )
        cytobands = (
            Cytoband("chr17", 10_000_000, 15_000_000, "p12", "gpos50"),
            Cytoband("chr17", 15_000_000, 20_000_000, "p11.2", "gneg"),
            Cytoband("chr17", 24_000_000, 30_000_000, "q11.2", "gpos25"),
            Cytoband("chr17", 40_000_000, 46_000_000, "q21.2", "gneg"),
        )
        prenatal = FetalFractionResult(
            fetal_sex="F",
            active_ff=0.10,
            active_ff_source="FUSED",
            ffy=None,
            ffx=0.10,
            ffa=0.10,
            chrx_ratio=1.0,
            chry_score=0.0,
            yfrac_threshold=0.005,
            sca=SCAResult(
                call="XX", confidence=0.99, is_aneuploid=False, chrx_zscore=0.0
            ),
        )
        annotated = annotate_segments_iscn(segs, cytobands, genome_build="GRCh38")
        self.assertEqual(
            annotated[0].iscn, "seq[GRCh38] 17p12p11.2(14000001_17000000)x3[0.35]"
        )
        self.assertIsNone(annotated[1].iscn)
        self.assertEqual(
            annotated[2].iscn, "seq[GRCh38] 17q21.2(41000001_45000000)x1~2"
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            prefix = Path(tmpdir) / "prenatal_iscn"
            outputs = write_outputs(
                prefix=prefix,
                bins=bins,
                segments=segs,
                contig_lengths=contig_lengths,
                plot=True,
                vcf=False,
                cytobands=cytobands,
                z_threshold=3.0,
                prenatal_result=prenatal,
                mode="prenatal",
                genome_build="GRCh38",
            )
            with gzip.open(outputs.calls_bed, "rt", encoding="utf-8") as handle:
                p_lines = handle.read().splitlines()
            self.assertEqual(tuple(p_lines[0].split("\t")), PRENATAL_CALLS_BED_HEADER)
            self.assertEqual(
                p_lines[1].split("\t")[-1],
                "seq[GRCh38] 17p12p11.2(14000001_17000000)x3[0.35]",
            )
            self.assertEqual(
                p_lines[2].split("\t")[-1],
                "seq[GRCh38] 17q21.2(41000001_45000000)x1~2",
            )
            assert outputs.plot_html is not None
            html = outputs.plot_html.read_text(encoding="utf-8")

        out = run_viewer_in_node(
            self,
            html,
            actions=[
                {"kind": "set_z", "value": "2.0"},
                {"kind": "sort", "key": "iscn", "targetKind": "button"},
                {"kind": "click_id", "id": "ab-export-btn"},
            ],
        )
        self.assertEqual(out["unhandled"], [])
        tbody = str(out["tbodyHtml"])
        self.assertIn("seq[GRCh38] 17p12p11.2(14000001_17000000)x3[0.35]", tbody)
        # Promoted neutral segment gets live ISCN x2~3 notation
        self.assertIn("seq[GRCh38] 17q11.2(25000001_28000000)x2~3", tbody)
        self.assertIn("seq[GRCh38] 17q21.2(41000001_45000000)x1~2", tbody)
        tsv_lines = str(out["tsvText"]).strip().splitlines()
        hdr = tsv_lines[0].split("\t")
        self.assertIn("iscn", hdr)
        iscn_idx = hdr.index("iscn")
        tsv_iscns = {line.split("\t")[iscn_idx] for line in tsv_lines[1:]}
        self.assertEqual(
            tsv_iscns,
            {
                "seq[GRCh38] 17p12p11.2(14000001_17000000)x3[0.35]",
                "seq[GRCh38] 17q11.2(25000001_28000000)x2~3",
                "seq[GRCh38] 17q21.2(41000001_45000000)x1~2",
            },
        )

        # Standalone render_genome_plot without cytobands omits ISCN column
        with tempfile.TemporaryDirectory() as tmpdir:
            no_cyto_html = Path(tmpdir) / "no_cyto.html"
            render_genome_plot(no_cyto_html, bins, segs, contig_lengths)
            no_cyto_out = run_viewer_in_node(
                self, no_cyto_html.read_text(encoding="utf-8")
            )
            self.assertNotIn('data-sort="iscn"', str(no_cyto_out["theadHtml"]))

    def test_mosaic_with_integer_cn_boundary_parity_and_whole_x_xy_baseline(
        self,
    ) -> None:
        # 1. Mosaic fraction preserved even when integer copy_number is also set
        bands = {
            "chr17": (Cytoband("chr17", 0, 5_000_000, "p12", "gpos50"),),
            "chrX": (
                Cytoband("chrX", 0, 50_000_000, "p22.33", "gneg"),
                Cytoband("chrX", 50_000_000, 150_000_000, "q28", "gpos25"),
            ),
        }
        self.assertEqual(
            format_iscn_notation(
                "chr17",
                1_000_000,
                2_000_000,
                "gain",
                bands,
                copy_number=3,
                mosaic_fraction=0.35,
                genome_build="GRCh38",
            ),
            "seq[GRCh38] 17p12(1000001_2000000)x3[0.35]",
        )
        # 2. Boundary mosaic_fraction in [0.99495, 0.995) and [0.00495, 0.005)
        #    matches 4-decimal HTML payload rounding in Python and JS
        self.assertEqual(
            format_iscn_notation(
                "chr17",
                1_000_000,
                2_000_000,
                "gain",
                bands,
                mosaic_fraction=0.99496,
                genome_build="GRCh38",
            ),
            "seq[GRCh38] 17p12(1000001_2000000)x2~3",
        )
        self.assertEqual(
            format_iscn_notation(
                "chr17",
                1_000_000,
                2_000_000,
                "gain",
                bands,
                mosaic_fraction=0.00496,
                genome_build="GRCh38",
            ),
            "seq[GRCh38] 17p12(1000001_2000000)x3[0.01]",
        )
        # Midpoint value 0.125 rounds half-up identically in Python and JS (x3[0.13])
        self.assertEqual(
            format_iscn_notation(
                "chr17",
                1_000_000,
                2_000_000,
                "gain",
                bands,
                mosaic_fraction=0.125,
                genome_build="GRCh38",
            ),
            "seq[GRCh38] 17p12(1000001_2000000)x3[0.13]",
        )

        # 3. Prenatal singleton XY: concordant whole-X loss uses diploid baseline 2 (x1~2),
        #    focal X loss uses haploid baseline 1 (x0~1), and SCA_DISCORDANT custom-threshold
        #    HTML evaluation keeps diploid baseline 2 via segment_ploidies
        bins_xy = (
            make_bin_result(
                "female_sex", ("chrX",), [0], [150_000_000], [-0.08], [-4.5]
            ),
        )
        prenatal_xy = FetalFractionResult(
            "M",
            0.12,
            "FFY",
            0.12,
            0.12,
            0.12,
            0.94,
            0.01,
            0.005,
            SCAResult("XY", False, 0.99, -2.0),
        )
        seg_whole_x = replace(
            SegmentResult("chrX", 0, 120_000_000, -0.08, -4.5, 1.0, 800, "loss"),
            copy_number=None,
            q_value=1e-6,
            discordant=False,
            origin_call=None,
        )
        # Smaller 200-bin concordant whole-X segment at the same ratio (<25% of chrX bins)
        # must also receive diploid baseline 2 (matching prenatal_origin.py)
        seg_whole_x_small = replace(
            SegmentResult(
                "chrX", 120_000_000, 150_000_000, -0.08, -4.0, 1.0, 200, "loss"
            ),
            copy_number=None,
            q_value=1e-5,
            discordant=False,
            origin_call=None,
        )
        seg_focal_x = replace(
            SegmentResult("chrX", 0, 5_000_000, -0.18, -5.0, 1.0, 20, "loss"),
            copy_number=None,
            q_value=1e-6,
            discordant=False,
            origin_call="FETAL_CONSTITUTIONAL",
        )
        seg_sca_x = replace(
            SegmentResult("chrX", 10_000_000, 20_000_000, -0.15, -4.2, 1.0, 30, "loss"),
            copy_number=None,
            q_value=1e-5,
            discordant=True,
            discordance_reason="SCA_DISCORDANT",
            origin_call=None,
        )
        # Midpoint mosaic_fraction=0.125 verifies Python/JS half-up parity under custom thresholds
        seg_mid_mosaic = replace(
            SegmentResult("chrX", 20_000_000, 30_000_000, 0.08, 3.8, 1.0, 25, "gain"),
            copy_number=None,
            q_value=1e-5,
            discordant=False,
            origin_call="MATERNAL_MOSAIC",
            mosaic_fraction=0.125,
        )
        cyto_x = (
            Cytoband("chrX", 0, 50_000_000, "p22.33", "gneg"),
            Cytoband("chrX", 50_000_000, 150_000_000, "q28", "gpos25"),
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            html_path = Path(tmpdir) / "xy_whole_focal.html"
            render_genome_plot(
                html_path,
                bins_xy,
                (
                    seg_whole_x,
                    seg_whole_x_small,
                    seg_focal_x,
                    seg_sca_x,
                    seg_mid_mosaic,
                ),
                {"chrX": 150_000_000},
                cytobands=cyto_x,
                z_threshold=3.0,
                prenatal_result=prenatal_xy,
                genome_build="GRCh38",
            )
            html = html_path.read_text(encoding="utf-8")

        out = run_viewer_in_node(
            self,
            html,
            actions=[{"kind": "set_z", "value": "2.0"}],
        )
        tbody = str(out["tbodyHtml"])
        # Both 800-bin and 200-bin concordant whole-X XY losses -> diploid x1~2
        self.assertIn("seq[GRCh38] Xp22.33q28(1_120000000)x1~2", tbody)
        self.assertIn("seq[GRCh38] Xq28(120000001_150000000)x1~2", tbody)
        # Focal XY loss -> haploid x0~1
        self.assertIn("seq[GRCh38] Xp22.33(1_5000000)x0~1", tbody)
        # SCA_DISCORDANT under custom thresholds -> diploid x1~2
        self.assertIn("seq[GRCh38] Xp22.33(10000001_20000000)x1~2", tbody)
        # Midpoint mosaic_fraction=0.125 under custom thresholds -> half-up x3[0.13]
        self.assertIn("seq[GRCh38] Xp22.33(20000001_30000000)x3[0.13]", tbody)

    def test_chry_sca_discordant_and_mm_twin_and_germline_mosaic_ploidies(self) -> None:
        cytobands = (
            Cytoband("chrX", 0, 10_000_000, "p22.33", "gneg"),
            Cytoband("chrY", 0, 10_000_000, "q11.22", "gpos50"),
        )
        seg_y_loss = replace(
            SegmentResult("chrY", 0, 10_000_000, -0.5, -4.5, 1.0, 200, "loss"),
            copy_number=None,
            baseline_ploidy=1,
            discordant=True,
            discordance_reason="SCA_DISCORDANT",
        )
        seg_y_gain = replace(
            SegmentResult("chrY", 0, 10_000_000, 0.4, 5.2, 1.0, 200, "gain"),
            copy_number=None,
            baseline_ploidy=1,
            discordant=True,
            discordance_reason="SCA_DISCORDANT",
        )
        ann = annotate_segments_iscn(
            (seg_y_loss, seg_y_gain),
            cytobands,
            genome_build="GRCh38",
        )
        self.assertEqual(ann[0].iscn, "seq[GRCh38] Yq11.22(1_10000000)x0~1")
        self.assertEqual(ann[1].iscn, "seq[GRCh38] Yq11.22(1_10000000)x1~2")

        # MM twin: chrX gets haploid fetal baseline 1 while chrY stays diploid 2
        mm_bins = (
            make_bin_result("female_sex", ("chrX",), [0], [10_000_000], [-0.1], [-3.0]),
            make_bin_result("prenatal_ffy", ("chrY",), [0], [10_000_000], [0.0], [0.0]),
        )
        mm_prenatal = FetalFractionResult(
            "M",
            0.16,
            "FFY",
            0.16,
            0.16,
            0.16,
            0.92,
            0.01,
            0.004,
            SCAResult("XY", False, 0.99, -4.0),
            gestation="twin",
            fetal_sexes=("M", "M"),
        )
        self.assertEqual(
            infer_contig_ploidies(mm_bins, mm_prenatal), {"chrX": 1, "chrY": 2}
        )

        # Authoritative baseline_ploidy drives germline diploid & haploid mosaic ISCN directly
        mos_segs = (
            replace(
                SegmentResult("chrX", 0, 5_000_000, 0.14, 5.5, 1.0, 100, "gain"),
                copy_number=None,
                baseline_ploidy=2,
                mosaic_fraction=0.20,
            ),
            replace(
                SegmentResult("chrY", 0, 5_000_000, -1.9, -8.0, 1.0, 100, "loss"),
                copy_number=None,
                baseline_ploidy=1,
                mosaic_fraction=0.75,
            ),
        )
        ann_mos = annotate_segments_iscn(mos_segs, cytobands, genome_build="GRCh38")
        self.assertEqual(ann_mos[0].iscn, "seq[GRCh38] Xp22.33(1_5000000)x3[0.20]")
        self.assertEqual(ann_mos[1].iscn, "seq[GRCh38] Yq11.22(1_5000000)x0[0.75]")


if __name__ == "__main__":
    unittest.main()
