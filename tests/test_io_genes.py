"""Unit tests for bundled GRCh38 clinical genes and custom BED/GTF/GFF3 gene track loading."""

from __future__ import annotations

import gzip
import hashlib
import importlib.resources
import json
import tempfile
import unittest
from pathlib import Path

from ccnv.io.genes import load_default_genes_track, load_genes_track
from ccnv.io.tracks import _load_bundled_hg38_cytobands
from ccnv.models import CovariateError, GeneInterval, PredictConfig


class TestGeneIntervalAndConfig(unittest.TestCase):
    def test_gene_interval_defaults_and_predict_config_genes_field(self) -> None:
        gene = GeneInterval(
            contig="chr17", start=43_044_294, end=43_125_483, name="BRCA1"
        )
        self.assertEqual(gene.strand, ".")
        stranded = GeneInterval(
            contig="chr17", start=43_044_294, end=43_125_483, name="BRCA1", strand="-"
        )
        self.assertEqual(stranded.strand, "-")

        cfg = PredictConfig(
            sample=Path("s.ccnv"),
            reference=Path("r.ccnv"),
            prefix=Path("out"),
        )
        self.assertIsNone(cfg.genes)
        cfg_with_genes = PredictConfig(
            sample=Path("s.ccnv"),
            reference=Path("r.ccnv"),
            prefix=Path("out"),
            genes=Path("custom_genes.gtf.gz"),
        )
        self.assertEqual(cfg_with_genes.genes, Path("custom_genes.gtf.gz"))


class TestCustomGeneTrackLoader(unittest.TestCase):
    def test_load_bed4_bed6_and_tsv_header_with_clamping_and_deduplication(
        self,
    ) -> None:
        contig_lengths = {"chr1": 100_000, "chrX": 3_000_000, "chrY": 3_000_000}
        content = (
            "# comment line\n"
            "track name=genes\n"
            "browser position chr1:1-1000\n"
            "chrom\tstart\tend\tsymbol\tscore\tstrand\n"
            "1\t1000\t5000\tGENE_A\t0\t+\n"
            "chr1\t800\t6000\tGENE_A\t0\t+\n"
            "chr1\t95000\t120000\tGENE_TAIL\t-\n"
            "chr1\t20000\t25000\tGENE_NOSTRAND\n"
            "X\t624343\t659411\tSHOX\t0\t+\n"
            "Y\t624343\t659411\tSHOX\t0\t+\n"
            "chrM\t100\t500\tMT-ND1\t0\t+\n"
            "chr1\t5000\t5000\tEMPTY\t0\t+\n"
            "chr1\t150000\t160000\tPAST_END\t0\t+"
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            bed_path = Path(tmpdir) / "genes.bed"
            bed_path.write_text(content + "\n", encoding="utf-8")
            genes = load_genes_track(bed_path, contig_lengths)

            gz_path = Path(tmpdir) / "genes.bed.gz"
            gz_path.write_bytes(gzip.compress(content.encode("utf-8"), mtime=0))
            genes_gz = load_genes_track(gz_path, contig_lengths)

        self.assertEqual(genes, genes_gz)
        self.assertEqual(
            genes,
            (
                GeneInterval("chr1", 800, 6_000, "GENE_A", "+"),
                GeneInterval("chr1", 20_000, 25_000, "GENE_NOSTRAND", "."),
                GeneInterval("chr1", 95_000, 100_000, "GENE_TAIL", "-"),
                GeneInterval("chrX", 624_343, 659_411, "SHOX", "+"),
                GeneInterval("chrY", 624_343, 659_411, "SHOX", "+"),
            ),
        )

    def test_load_gtf_and_gff3_converts_1based_closed_to_0based_half_open(self) -> None:
        contig_lengths = {"chr17": 83_257_441, "chr22": 50_818_468}
        gtf_text = (
            "##description: test GTF\n"
            '17\tHAVANA\tgene\t43044295\t43125483\t.\t-\t.\tgene_id "ENSG00000012048.23"; gene_type "protein_coding"; gene_name "BRCA1";\n'
            '17\tHAVANA\texon\t43044295\t43045802\t.\t-\t.\tgene_id "ENSG00000012048.23"; gene_name "BRCA1";\n'
            'chr22\tHAVANA\tgene\t19756703\t19771116\t.\t+\t.\tgene_id "ENSG00000184058.13"; gene_name "TBX1";'
        )
        gff3_text = (
            "##gff-version 3\n"
            "chr17\tRefSeq\tgene\t43044295\t43125483\t.\t-\t.\tID=gene-BRCA1;Name=BRCA1;gbkey=Gene\n"
            "chr22\tRefSeq\tgene\t19756703\t19771116\t.\t+\t.\tID=gene:TBX1;gene_name=TBX1%20;biotype=protein_coding"
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            gtf_gz = Path(tmpdir) / "annot.gtf.gz"
            gtf_gz.write_bytes(gzip.compress(gtf_text.encode("utf-8"), mtime=0))
            gff3_path = Path(tmpdir) / "annot.gff3"
            gff3_path.write_text(gff3_text + "\n", encoding="utf-8")

            from_gtf = load_genes_track(gtf_gz, contig_lengths)
            from_gff3 = load_genes_track(gff3_path, contig_lengths)

        expected = (
            GeneInterval("chr17", 43_044_294, 43_125_483, "BRCA1", "-"),
            GeneInterval("chr22", 19_756_702, 19_771_116, "TBX1", "+"),
        )
        self.assertEqual(from_gtf, expected)
        self.assertEqual(from_gff3, expected)

    def test_gff3_mixed_gene_ncrna_gene_and_pseudogene_features_all_retained(
        self,
    ) -> None:
        contig_lengths = {"chrX": 156_040_895, "chr16": 90_338_345}
        mixed_gff3 = (
            "##gff-version 3\n"
            "chrX\tEnsembl\tncRNA_gene\t73820651\t73852753\t.\t-\t.\tID=gene:ENSG00000229807;Name=XIST\n"
            "chrX\tEnsembl\tlnc_RNA\t73820651\t73852753\t.\t-\t.\tID=transcript:ENST00000429829;Parent=gene:ENSG00000229807;Name=XIST-201\n"
            "chrX\tEnsembl\tgene\t31119222\t33339609\t.\t-\t.\tID=gene:ENSG00000198947;Name=DMD\n"
            "chr16\tEnsembl\tpseudogene\t215000\t225000\t.\t+\t.\tID=gene:ENSG00000200000;Name=HBZP1\n"
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            gff3_path = Path(tmpdir) / "ensembl_mixed.gff3"
            gff3_path.write_text(mixed_gff3, encoding="utf-8")
            sniff_path = Path(tmpdir) / "headerless_ncrna.txt"
            sniff_path.write_text(
                "\n".join(mixed_gff3.splitlines()[1:]) + "\n", encoding="utf-8"
            )
            parsed_gff3 = load_genes_track(gff3_path, contig_lengths)
            parsed_sniff = load_genes_track(sniff_path, contig_lengths)

        expected = (
            GeneInterval("chr16", 214_999, 225_000, "HBZP1", "+"),
            GeneInterval("chrX", 31_119_221, 33_339_609, "DMD", "-"),
            GeneInterval("chrX", 73_820_650, 73_852_753, "XIST", "-"),
        )
        self.assertEqual(parsed_gff3, expected)
        self.assertEqual(parsed_sniff, expected)

    def test_gtf_without_explicit_gene_rows_aggregates_transcript_or_exon_spans(
        self,
    ) -> None:
        contig_lengths = {"chr17": 83_257_441}
        exon_only_gtf = (
            'chr17\tucsc\texon\t15234467\t15235000\t.\t-\t.\tgene_id "PMP22"; transcript_id "NM_000304"; gene_name "PMP22";\n'
            'chr17\tucsc\texon\t15269000\t15270095\t.\t-\t.\tgene_id "PMP22"; transcript_id "NM_000304"; gene_name "PMP22";'
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir) / "refseq_exons.gtf"
            p.write_text(exon_only_gtf + "\n", encoding="utf-8")
            genes = load_genes_track(p, contig_lengths)

        self.assertEqual(
            genes,
            (GeneInterval("chr17", 15_234_466, 15_270_095, "PMP22", "-"),),
        )

    def test_missing_or_corrupt_gene_track_raises_covariate_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            missing = Path(tmpdir) / "missing.bed"
            with self.assertRaisesRegex(CovariateError, "not found"):
                load_genes_track(missing, {"chr1": 100_000})

            corrupt_gz = Path(tmpdir) / "corrupt.gtf.gz"
            corrupt_gz.write_bytes(b"\x1f\x8bcorrupt")
            with self.assertRaisesRegex(CovariateError, "failed to read genes"):
                load_genes_track(corrupt_gz, {"chr1": 100_000})

    def test_gtf_merges_exon_only_genes_without_phantom_refseq_transcript_names(
        self,
    ) -> None:
        contig_lengths = {"chr17": 83_257_441}
        rows = [
            "chr17\tRefSeq\tmRNA\t43044295\t43125364\t.\t-\t.\tID=rna-NM_007294.4;Parent=gene-BRCA1;Name=NM_007294.4;gene=BRCA1;gbkey=mRNA",
            "chr17\tRefSeq\tCDS\t43045678\t43124096\t.\t-\t0\tID=cds-NP_009225.1;Parent=rna-NM_007294.4;Name=NP_009225.1;gene=BRCA1;gbkey=CDS",
            "chr17\tRefSeq\tgene\t43044295\t43125483\t.\t-\t.\tID=gene-BRCA1;Name=BRCA1;gene=BRCA1;gbkey=Gene",
            "chrUn\tRefSeq\tgene\t100\t900\t.\t+\t.\tID=gene-LOC1;Name=LOC1;gene=LOC1",
            "chr17\tRefSeq\texon\t7668421\t7669690\t.\t-\t.\tID=exon-NM_000546.6-1;Name=NM_000546.6;gene=TP53",
            "chr17\tRefSeq\texon\t7687377\t7687490\t.\t-\t.\tID=exon-NM_000546.6-2;Name=NM_000546.6;gene=TP53",
        ]
        expected = (
            GeneInterval("chr17", 7_668_420, 7_687_490, "TP53", "-"),
            GeneInterval("chr17", 43_044_294, 43_125_483, "BRCA1", "-"),
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            gff_fwd = root / "refseq_fwd.gff3"
            gff_fwd.write_text("\n".join(rows) + "\n", encoding="utf-8")
            sym_dat = root / "staged_genes.dat"
            sym_dat.symlink_to(gff_fwd)
            gff_rev = root / "refseq_rev.gff3"
            gff_rev.write_text("\n".join(reversed(rows)) + "\n", encoding="utf-8")

            parsed_fwd = load_genes_track(gff_fwd, contig_lengths)
            parsed_sym = load_genes_track(sym_dat, contig_lengths)
            parsed_rev = load_genes_track(gff_rev, contig_lengths)

        self.assertEqual({g.name for g in parsed_fwd}, {"BRCA1", "TP53"})
        self.assertEqual(parsed_fwd, expected)
        self.assertEqual(parsed_sym, expected)
        self.assertEqual(parsed_rev, expected)

    def test_refseq_gff3_starting_with_region_on_dat_file_sniffs_as_gff(self) -> None:
        contig_lengths = {"chr17": 83_257_441}
        dat_text = (
            "# RefSeq header without gff-version pragma\n"
            "chr1\tRefSeq\tregion\t1\t248956422\t.\t+\t.\tID=chr1:1..248956422;gbkey=Src;genome=chromosome\n"
            "chr2\tRefSeq\tregion\t1\t242193529\t.\t+\t.\tID=chr2:1..242193529;gbkey=Src;genome=chromosome\n"
            "chr17\tRefSeq\tregion\t1\t83257441\t.\t+\t.\tID=chr17:1..83257441;gbkey=Src;genome=chromosome\n"
            "chr17\tRefSeq\tgene\t43044295\t43125483\t.\t-\t.\tID=gene-BRCA1;Name=BRCA1;gene=BRCA1\n"
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            dat_path = Path(tmpdir) / "genes.dat"
            dat_path.write_text(dat_text, encoding="utf-8")
            genes = load_genes_track(dat_path, contig_lengths)

        self.assertEqual(
            genes,
            (GeneInterval("chr17", 43_044_294, 43_125_483, "BRCA1", "-"),),
        )


class TestBundledHg38ClinicalGenes(unittest.TestCase):
    def test_bundled_hg38_genes_match_provenance_and_auto_detect_hg38_layouts(
        self,
    ) -> None:
        gz_res = importlib.resources.files("ccnv.io").joinpath("genes_hg38.tsv.gz")
        prov_res = importlib.resources.files("ccnv.io").joinpath(
            "genes_hg38_provenance.json"
        )
        self.assertTrue(gz_res.is_file())
        self.assertTrue(prov_res.is_file())

        raw_gz = gz_res.read_bytes()
        prov = json.loads(prov_res.read_text(encoding="utf-8"))
        self.assertEqual(hashlib.sha256(raw_gz).hexdigest(), prov["bundle_sha256"])
        self.assertEqual(len(raw_gz), prov["bundle_gzip_bytes"])
        self.assertGreaterEqual(int(prov["gene_count"]), 4_000)
        self.assertLessEqual(int(prov["gene_count"]), 7_000)

        _, hg38_lengths, _ = _load_bundled_hg38_cytobands()
        canonical_hg38 = {
            k: v
            for k, v in hg38_lengths.items()
            if k in {*(f"chr{i}" for i in range(1, 23)), "chrX", "chrY"}
        }
        genes = load_default_genes_track(canonical_hg38)
        if genes is None:
            self.fail("Expected bundled GRCh38 genes to load on canonical hg38 lengths")
        self.assertEqual(len(genes), int(prov["gene_count"]))

        symbols_by_contig: dict[str, set[str]] = {}
        for g in genes:
            symbols_by_contig.setdefault(g.contig, set()).add(g.name)
            self.assertGreaterEqual(g.start, 0)
            self.assertGreater(g.end, g.start)
            self.assertLessEqual(g.end, canonical_hg38[g.contig])
            self.assertIn(g.strand, {"+", "-", "."})

        # Key clinical CNV benchmark genes across autosomes, chrX, PAR1, and chrY MSY
        self.assertIn("PMP22", symbols_by_contig["chr17"])
        self.assertIn("BRCA1", symbols_by_contig["chr17"])
        self.assertIn("TBX1", symbols_by_contig["chr22"])
        self.assertIn("DMD", symbols_by_contig["chrX"])
        self.assertIn("SHOX", symbols_by_contig["chrX"])
        self.assertIn("SRY", symbols_by_contig["chrY"])

        # Plain NCBI contig aliases ("17", "X", "Y")
        plain_subset = {
            "17": canonical_hg38["chr17"],
            "X": canonical_hg38["chrX"],
            "Y": canonical_hg38["chrY"],
        }
        plain_genes = load_default_genes_track(plain_subset, target_contigs=("17", "Y"))
        if plain_genes is None:
            self.fail("Expected bundled genes on plain NCBI hg38 contig names")
        self.assertTrue(all(g.contig in {"17", "Y"} for g in plain_genes))
        self.assertTrue(
            any(g.contig == "17" and g.name == "BRCA1" for g in plain_genes)
        )
        self.assertTrue(any(g.contig == "Y" and g.name == "SRY" for g in plain_genes))

        # Non-hg38 contig length returns None
        self.assertIsNone(load_default_genes_track({"chr17": 81_195_210}))
        self.assertIsNone(load_default_genes_track({}))
        with self.assertRaises(TypeError):
            load_default_genes_track(canonical_hg38, target_contigs="chr17")


if __name__ == "__main__":
    unittest.main()
