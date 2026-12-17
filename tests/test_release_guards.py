"""Regression tests for release-script upstream source guards and Mermaid schema bumping."""

from __future__ import annotations

import importlib.util
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType

from ccnv.models import SCHEMA_VERSION


def _load_script_module(name: str, script_path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, script_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"failed to load module spec from {script_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _write_valid_gene_sources(dest_dir: Path) -> dict[str, Path]:
    dest_dir.mkdir(parents=True, exist_ok=True)
    hgnc = dest_dir / "hgnc.tsv"
    hgnc.write_text(
        "hgnc_id\tsymbol\tstatus\tlocus_group\tprev_symbol\tlocation\n"
        "HGNC:1100\tBRCA1\tApproved\tprotein-coding gene\t\t17q21.31\n"
        "HGNC:9118\tPMP22\tApproved\tprotein-coding gene\t\t17p12\n",
        encoding="utf-8",
    )
    dosage = dest_dir / "dosage.tsv"
    dosage.write_text(
        "#ClinGen Gene Curation\n"
        "#Gene Symbol\tHGNC ID\tHaploinsufficiency Score\tTriplosensitivity Score\tGenomic Location\n"
        "PMP22\tHGNC:9118\t3\t3\tchr17:15229779-15265357\n",
        encoding="utf-8",
    )
    validity = dest_dir / "validity.csv"
    validity.write_text(
        '"GENE SYMBOL","GENE ID (HGNC)","CLASSIFICATION"\n'
        '"BRCA1","HGNC:1100","Definitive"\n',
        encoding="utf-8",
    )
    gencc = dest_dir / "gencc.tsv"
    gencc.write_text(
        "gene_curie\tgene_symbol\tclassification_title\nHGNC:1100\tBRCA1\tDefinitive\n",
        encoding="utf-8",
    )
    select = dest_dir / "select.txt"
    select.write_text(
        "0\tNM_007294.4\tchr17\t-\t43044294\t43125483\t43045677\t43124096\t23\t0,\t1,\t0\tBRCA1\n",
        encoding="utf-8",
    )
    curated = dest_dir / "curated.txt"
    curated.write_text(
        "0\tNM_000304.4\tchr17\t-\t15229778\t15265357\t15232000\t15264000\t5\t0,\t1,\t0\tPMP22\n",
        encoding="utf-8",
    )
    return {
        "hgnc_complete": hgnc,
        "clingen_dosage": dosage,
        "clingen_validity": validity,
        "gencc_submissions": gencc,
        "ucsc_refseq_select": select,
        "ucsc_refseq_curated": curated,
    }


class TestReleaseScriptGuards(unittest.TestCase):
    repo_root: Path
    bump_mod: ModuleType
    genes_mod: ModuleType

    @classmethod
    def setUpClass(cls) -> None:
        cls.repo_root = Path(__file__).resolve().parent.parent
        cls.bump_mod = _load_script_module(
            "ccnv_bump_guard_test", cls.repo_root / "scripts" / "bump.py"
        )
        cls.genes_mod = _load_script_module(
            "ccnv_genes_guard_test", cls.repo_root / "scripts" / "update_genes.py"
        )

    def test_update_bundled_genes_fails_when_clingen_dosage_header_breaks(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            cyto_dst = root / "src" / "ccnv" / "io" / "cytoBand_hg38.gz"
            cyto_dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(
                self.repo_root / "src" / "ccnv" / "io" / "cytoBand_hg38.gz", cyto_dst
            )
            vis_md = (
                root
                / "docs"
                / "src"
                / "content"
                / "docs"
                / "outputs"
                / "visualization.md"
            )
            vis_md.parent.mkdir(parents=True, exist_ok=True)
            vis_md.write_text("# Visualization\n", encoding="utf-8")

            sources = _write_valid_gene_sources(root / "_sources")
            html_error = root / "_sources" / "error.html"
            html_error.write_text(
                "<html>\n<body>503 Service Unavailable</body>\n</html>\n",
                encoding="utf-8",
            )

            for source_id in (
                "clingen_dosage",
                "clingen_validity",
                "gencc_submissions",
                "hgnc_complete",
                "ucsc_refseq_select",
                "ucsc_refseq_curated",
            ):
                broken_overrides = dict(sources, **{source_id: html_error})
                with (
                    self.subTest(source_id=source_id),
                    self.assertRaisesRegex(ValueError, source_id),
                ):
                    self.genes_mod.update_bundled_genes(
                        root,
                        updated_date="2026-12-07",
                        source_overrides=broken_overrides,
                        min_expected_genes=1,
                    )

    def test_bump_schema_updates_mermaid_diagrams(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            meta_dst = root / "src" / "ccnv" / "models" / "metadata.py"
            meta_dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(
                self.repo_root / "src" / "ccnv" / "models" / "metadata.py", meta_dst
            )
            s_maj, s_min, _ = (int(x) for x in SCHEMA_VERSION.split("."))
            expected_minor = f"{s_maj}.{s_min + 1}.0"
            mmd_path = root / "docs" / "src" / "diagrams" / "pipeline.mmd"
            mmd_path.parent.mkdir(parents=True, exist_ok=True)
            mmd_path.write_text(
                f'flowchart LR\n  gc["GC Track (Schema {SCHEMA_VERSION} Parquet)"]\n',
                encoding="utf-8",
            )

            new_ver, touched = self.bump_mod.bump_schema(root, "minor")
            self.assertEqual(new_ver, expected_minor)
            self.assertIn(mmd_path, touched)
            updated_mmd = mmd_path.read_text(encoding="utf-8")
            self.assertIn(f"Schema {expected_minor}", updated_mmd)
            self.assertNotIn(f"Schema {SCHEMA_VERSION}", updated_mmd)


if __name__ == "__main__":
    unittest.main()
