"""Contract tests for CITATION.cff metadata and scripts/bump.py release synchronization."""

from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType

import test_release_tasks as release_tests
import yaml


def _load_script_module(repo_root: Path, rel_path: str, mod_name: str) -> ModuleType:
    path = repo_root / rel_path
    spec = importlib.util.spec_from_file_location(mod_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"failed to load script module {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    spec.loader.exec_module(module)
    return module


class TestCitationCff(unittest.TestCase):
    repo_root: Path
    bump_mod: ModuleType
    genes_mod: ModuleType

    @classmethod
    def setUpClass(cls) -> None:
        cls.repo_root = Path(__file__).resolve().parent.parent
        cls.bump_mod = _load_script_module(
            cls.repo_root, "scripts/bump.py", "_ccnv_citation_bump"
        )
        cls.genes_mod = _load_script_module(
            cls.repo_root, "scripts/update_genes.py", "_ccnv_citation_genes"
        )

    def test_citation_cff_is_valid_cff_1_2_0(self) -> None:
        """Verify CITATION.cff conforms to CFF 1.2.0 with verified author, ORCID, DOI, and references."""
        cff_path = self.repo_root / "CITATION.cff"
        self.assertTrue(cff_path.is_file(), "Missing root CITATION.cff")
        data = yaml.safe_load(cff_path.read_text(encoding="utf-8"))
        self.assertIsInstance(data, dict)
        self.assertEqual(data["cff-version"], "1.2.0")
        self.assertEqual(data["title"], "ccnv")
        self.assertEqual(data["type"], "software")
        self.assertEqual(data["license"], "AGPL-3.0-or-later")
        self.assertEqual(data["doi"], "10.5281/zenodo.24390872")
        self.assertEqual(data["repository-code"], "https://github.com/matthdsm/ccnv")
        self.assertEqual(data["url"], "https://matthdsm.github.io/ccnv/")
        self.assertEqual(data["version"], "1.2.0")
        self.assertEqual(str(data["date-released"]), "2026-11-30")

        authors = data["authors"]
        self.assertEqual(len(authors), 1)
        author = authors[0]
        self.assertEqual(author["given-names"], "Matthias")
        self.assertEqual(author["family-names"], "De Smet")
        self.assertEqual(author["affiliation"], "Ghent University")
        self.assertEqual(author["orcid"], "https://orcid.org/0000-0003-2555-3114")
        self.assertNotIn("email", author)

        ref_dois = {ref.get("doi") for ref in data.get("references", [])}
        self.assertIn("10.1093/nar/gkt992", ref_dois)
        self.assertIn("10.1093/nar/gky1263", ref_dois)

    def test_bump_version_syncs_citation_cff_on_release_and_preserves_on_dev(
        self,
    ) -> None:
        """Verify dev version bumps preserve CITATION.cff while non-dev releases update version and date-released."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            release_tests._snapshot_repo_text_tree(self.repo_root, root)
            cff_path = root / "CITATION.cff"
            self.assertTrue(cff_path.is_file())
            before = yaml.safe_load(cff_path.read_text(encoding="utf-8"))

            _, dev_changed = self.bump_mod.bump_version(
                root, "1.3.0dev", release_date="2026-12-02"
            )
            self.assertNotIn(cff_path, dev_changed)
            after_dev = yaml.safe_load(cff_path.read_text(encoding="utf-8"))
            self.assertEqual(after_dev["version"], before["version"])
            self.assertEqual(
                str(after_dev["date-released"]), str(before["date-released"])
            )

            release_tests._ensure_unreleased_entry(
                root / "CHANGELOG.md", "Release sync check."
            )
            src_overrides = release_tests._stage_synthetic_gene_sources(
                root / "_gene_sources"
            )
            self.genes_mod.update_bundled_genes(
                root,
                updated_date="2026-12-15",
                source_overrides=src_overrides,
                min_expected_genes=3,
            )
            _, rel_changed = self.bump_mod.bump_version(
                root, "1.3.0", release_date="2026-12-15"
            )
            self.assertIn(cff_path, rel_changed)
            after_rel = yaml.safe_load(cff_path.read_text(encoding="utf-8"))
            self.assertEqual(after_rel["version"], "1.3.0")
            self.assertEqual(str(after_rel["date-released"]), "2026-12-15")
            self.assertEqual(after_rel["doi"], "10.5281/zenodo.24390872")
