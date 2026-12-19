"""Unit and integration tests for Pixi bump-version and bump-schema maintenance tasks."""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import tomllib
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import ModuleType

import yaml

import ccnv.io as ccnv_io
import ccnv.io.parquet as ccnv_parquet
import ccnv.report.html as ccnv_html
from ccnv.models.metadata import SCHEMA_VERSION
from ccnv.qc.sample import write_qc_json
from ccnv.report.html import render_genome_plot


def _load_bump_module(repo_root: Path) -> ModuleType:
    script_path = repo_root / "scripts" / "bump.py"
    spec = importlib.util.spec_from_file_location("ccnv_bump_script", script_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"failed to load module spec from {script_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _load_update_genes_module(repo_root: Path) -> ModuleType:
    script_path = repo_root / "scripts" / "update_genes.py"
    spec = importlib.util.spec_from_file_location(
        "ccnv_update_genes_script", script_path
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"failed to load module spec from {script_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _stage_synthetic_gene_sources(dest_dir: Path) -> dict[str, Path]:
    dest_dir.mkdir(parents=True, exist_ok=True)
    hgnc = dest_dir / "hgnc.tsv"
    hgnc.write_text(
        "hgnc_id\tsymbol\tstatus\tlocus_group\tprev_symbol\tlocation\n"
        "HGNC:1100\tBRCA1\tApproved\tprotein-coding gene\t\t17q21.31\n"
        "HGNC:9118\tPMP22\tApproved\tprotein-coding gene\t\t17p12\n"
        "HGNC:10853\tSHOX\tApproved\tprotein-coding gene\t\tXp22.33 and Yp11.2\n"
        "HGNC:11387\tSRY\tApproved\tprotein-coding gene\t\tYp11.2\n",
        encoding="utf-8",
    )
    dosage = dest_dir / "dosage.tsv"
    dosage.write_text(
        "#ClinGen Gene Curation\n"
        "#Gene Symbol\tHGNC ID\tHaploinsufficiency Score\tTriplosensitivity Score\tGenomic Location\n"
        "PMP22\tHGNC:9118\t3\t3\tchr17:15229779-15265357\n"
        "SHOX\tHGNC:10853\t3\t3\tchrX:624344-659411\n",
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
        "0\tNM_007294.4\tchr17\t-\t43044294\t43125483\t43045677\t43124096\t23\t0,\t1,\t0\tBRCA1\n"
        "0\tNM_000304.4\tchr17\t-\t15229778\t15265357\t15232000\t15264000\t5\t0,\t1,\t0\tPMP22\n"
        "0\tNM_003140.3\tchrY\t-\t2786854\t2787682\t2786900\t2787600\t1\t0,\t1,\t0\tSRY\n",
        encoding="utf-8",
    )
    curated = dest_dir / "curated.txt"
    curated.write_text(
        "0\tNM_000451.4\tchrY\t+\t624343\t659411\t625000\t658000\t6\t0,\t1,\t0\tSHOX\n"
        "0\tNM_000451.4\tchrX\t+\t624343\t659411\t625000\t658000\t6\t0,\t1,\t0\tSHOX\n",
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


def _snapshot_repo_text_tree(repo_root: Path, dest_root: Path) -> None:
    rel_files = (
        "pyproject.toml",
        "Cargo.toml",
        "Cargo.lock",
        "README.md",
        "AGENTS.md",
        "CHANGELOG.md",
        "CITATION.cff",
        "LICENSE.md",
        "src/ccnv/io/cytoBand_hg38.gz",
        "src/ccnv/io/genes_hg38.tsv.gz",
        "src/ccnv/io/genes_hg38_provenance.json",
    )
    for rel in rel_files:
        src = repo_root / rel
        if src.is_file():
            dst = dest_root / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)

    galaxy_dir = repo_root / "galaxy"
    if galaxy_dir.is_dir():
        for xml_path in sorted(galaxy_dir.glob("*.xml")):
            dst = dest_root / "galaxy" / xml_path.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(xml_path, dst)

    skipped_dirs = {
        "__pycache__",
        "superpowers",
        "designs",
        "node_modules",
        "dist",
        ".astro",
    }
    for folder in ("src", "docs", "tests", ".agents/skills"):
        base = repo_root / folder
        if not base.is_dir():
            continue
        for root_dir, dirnames, filenames in os.walk(base):
            dirnames[:] = sorted(d for d in dirnames if d not in skipped_dirs)
            root_p = Path(root_dir)
            for fname in sorted(filenames):
                if fname == "test_release_tasks.py" or not fname.endswith(
                    (".py", ".md", ".mmd")
                ):
                    continue
                path = root_p / fname
                rel_path = path.relative_to(repo_root)
                dst = dest_root / rel_path
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, dst)


def _ensure_unreleased_entry(changelog_path: Path, note_line: str) -> None:
    text = changelog_path.read_text(encoding="utf-8")
    if "## [Unreleased]" not in text:
        text = text.rstrip() + "\n\n## [Unreleased]\n"
    updated = re.sub(
        r"(?m)^## \[Unreleased\]\s*$",
        f"## [Unreleased]\n\n### Changed\n\n- {note_line}",
        text,
        count=1,
    )
    changelog_path.write_text(updated, encoding="utf-8")


class TestReleaseAndSchemaPixiTasks(unittest.TestCase):
    repo_root: Path
    bump_mod: ModuleType
    genes_mod: ModuleType

    @classmethod
    def setUpClass(cls) -> None:
        cls.repo_root = Path(__file__).resolve().parent.parent
        cls.bump_mod = _load_bump_module(cls.repo_root)
        cls.genes_mod = _load_update_genes_module(cls.repo_root)

    def test_pixi_tasks_registered_and_dry_run_resolves(self) -> None:
        pyproject = tomllib.loads(
            (self.repo_root / "pyproject.toml").read_text(encoding="utf-8")
        )
        tasks = pyproject["tool"]["pixi"]["tasks"]
        self.assertEqual(tasks["bump-version"], "python scripts/bump.py version")
        self.assertEqual(tasks["bump-schema"], "python scripts/bump.py schema")
        self.assertEqual(tasks["update-genes"], "python scripts/update_genes.py")

        pixi_bin = shutil.which("pixi")
        if pixi_bin is not None:
            for cmd, expected in (
                (
                    [pixi_bin, "run", "--no-config", "-n", "bump-version", "0.2.0"],
                    "python scripts/bump.py version 0.2.0",
                ),
                (
                    [pixi_bin, "run", "--no-config", "-n", "bump-schema", "3.0.0"],
                    "python scripts/bump.py schema 3.0.0",
                ),
                (
                    [pixi_bin, "run", "--no-config", "-n", "update-genes"],
                    "python scripts/update_genes.py",
                ),
            ):
                proc = subprocess.run(
                    cmd, cwd=self.repo_root, capture_output=True, text=True, check=False
                )
                self.assertEqual(proc.returncode, 0, msg=proc.stderr)
                self.assertIn(expected, proc.stderr + proc.stdout)

    def test_bump_version_lifecycle_across_pre1_dev_and_stable_release(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _snapshot_repo_text_tree(self.repo_root, root)
            idx_md = root / "docs/src/content/docs/index.md"
            idx_orig = idx_md.read_text(encoding="utf-8")
            fm_end = idx_orig.index("\n---\n") + len("\n---\n")
            idx_md.write_text(
                idx_orig[:fm_end]
                + "\n:::note\n"
                + "`ccnv` is in active pre-1.0 alpha development (`0.90.0`). "
                + "CLI interfaces, data models, and schemas may evolve before the initial stable release.\n"
                + ":::\n"
                + idx_orig[fm_end:],
                encoding="utf-8",
            )
            src_overrides = _stage_synthetic_gene_sources(root / "_gene_sources")
            self.genes_mod.update_bundled_genes(
                root,
                updated_date="2026-11-18",
                source_overrides=src_overrides,
                min_expected_genes=3,
            )
            init_prov = json.loads(
                (root / "src/ccnv/io/genes_hg38_provenance.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(init_prov["gene_count"], 5)
            self.assertEqual(init_prov["unique_gene_symbols"], 4)
            self.assertEqual(init_prov["contig_counts"]["chrX"], 1)
            self.assertEqual(init_prov["contig_counts"]["chrY"], 2)
            _ensure_unreleased_entry(root / "CHANGELOG.md", "Prepared 0.91.0 release.")

            out = io.StringIO()
            with redirect_stdout(out):
                rc = self.bump_mod.main(
                    ["--root", str(root), "version", "v0.91.0", "--date", "2026-11-18"]
                )
            self.assertEqual(rc, 0)
            self.assertIn("Bumped application version to 0.91.0", out.getvalue())

            pyproject = tomllib.loads(
                (root / "pyproject.toml").read_text(encoding="utf-8")
            )
            cargo_toml = tomllib.loads(
                (root / "Cargo.toml").read_text(encoding="utf-8")
            )
            cargo_lock = tomllib.loads(
                (root / "Cargo.lock").read_text(encoding="utf-8")
            )
            self.assertEqual(pyproject["project"]["version"], "0.91.0")
            self.assertEqual(cargo_toml["package"]["version"], "0.91.0")
            ccnv_core_pkgs = [
                p for p in cargo_lock["package"] if p["name"] == "ccnv-core"
            ]
            self.assertEqual(len(ccnv_core_pkgs), 1)
            self.assertEqual(ccnv_core_pkgs[0]["version"], "0.91.0")

            init_py = (root / "src" / "ccnv" / "__init__.py").read_text(
                encoding="utf-8"
            )
            self.assertIn('__version__ = "0.91.0"', init_py)
            macros_091 = (root / "galaxy" / "macros.xml").read_text(encoding="utf-8")
            self.assertIn('<token name="@TOOL_VERSION@">0.91.0</token>', macros_091)
            self.assertIn(
                "active pre-1.0 alpha development (`0.91.0`)",
                idx_md.read_text(encoding="utf-8"),
            )

            cl_091 = (root / "CHANGELOG.md").read_text(encoding="utf-8")
            self.assertIn("## [Unreleased]\n\n## [0.91.0] - 2026-11-18\n", cl_091)
            self.assertIn(
                "[Unreleased]: https://github.com/matthdsm/ccnv/compare/v0.91.0...HEAD",
                cl_091,
            )

            err_buf = io.StringIO()
            with redirect_stderr(err_buf):
                dup_rc = self.bump_mod.main(
                    ["--root", str(root), "version", "0.91.0", "--date", "2026-11-18"]
                )
            self.assertEqual(dup_rc, 1)
            self.assertIn("already contains release section", err_buf.getvalue())

            empty_err = io.StringIO()
            with redirect_stderr(empty_err):
                empty_rc = self.bump_mod.main(
                    ["--root", str(root), "version", "0.91.1", "--date", "2026-11-19"]
                )
            self.assertEqual(empty_rc, 1)
            self.assertIn("no entries to finalize", empty_err.getvalue())

            ver_dev, _ = self.bump_mod.bump_version(root, "0.92.0dev")
            self.assertEqual(ver_dev, "0.92.0dev")
            cargo_dev = tomllib.loads((root / "Cargo.toml").read_text(encoding="utf-8"))
            self.assertEqual(cargo_dev["package"]["version"], "0.92.0-dev")
            macros_dev = (root / "galaxy" / "macros.xml").read_text(encoding="utf-8")
            self.assertIn('<token name="@TOOL_VERSION@">0.92.0dev</token>', macros_dev)
            self.assertNotIn(
                "## [0.92.0dev]", (root / "CHANGELOG.md").read_text(encoding="utf-8")
            )

            _ensure_unreleased_entry(root / "CHANGELOG.md", "Stabilized 99.0.0 API.")
            # Cutting a new release without running update-genes since 0.91.0 must fail!
            with self.assertRaisesRegex(
                ValueError, "already consumed by release '0.91.0'"
            ):
                self.bump_mod.bump_version(root, "99.0.0", release_date="2026-12-01")

            # Stale updated_date (>14 days before release_date) must also fail!
            self.genes_mod.update_bundled_genes(
                root,
                updated_date="2026-10-01",
                source_overrides=src_overrides,
                min_expected_genes=3,
            )
            with self.assertRaisesRegex(ValueError, "stale relative to release date"):
                self.bump_mod.bump_version(root, "99.0.0", release_date="2026-12-01")

            # Refreshing bundled genes for the release date succeeds and stamps release_version
            self.genes_mod.update_bundled_genes(
                root,
                updated_date="2026-12-01",
                source_overrides=src_overrides,
                min_expected_genes=3,
            )
            ver_stable, _ = self.bump_mod.bump_version(
                root, "99.0.0", release_date="2026-12-01"
            )
            self.assertEqual(ver_stable, "99.0.0")
            prov_after = json.loads(
                (root / "src/ccnv/io/genes_hg38_provenance.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(prov_after["release_version"], "99.0.0")
            vis_stamped = (
                root / "docs/src/content/docs/outputs/visualization.md"
            ).read_text(encoding="utf-8")
            self.assertIn("## 1. What Is Visualized", vis_stamped)
            self.assertIn("## 4. Bundled Gene Track Provenance", vis_stamped)
            self.assertIn(
                "| **Stamped Release Version** | `99.0.0` |",
                vis_stamped,
            )
            for doc_rel in (
                "README.md",
                "CHANGELOG.md",
                "docs/src/content/docs/index.md",
            ):
                txt = (root / doc_rel).read_text(encoding="utf-8")
                self.assertNotIn("active pre-1.0 alpha development", txt)
                self.assertNotIn("\n\n\n", txt)
            macros_stable = (root / "galaxy" / "macros.xml").read_text(encoding="utf-8")
            self.assertIn('<token name="@TOOL_VERSION@">99.0.0</token>', macros_stable)

            cl_stable = (root / "CHANGELOG.md").read_text(encoding="utf-8")
            self.assertIn("## [99.0.0] - 2026-12-01\n\n### Changed", cl_stable)
            self.assertIn(
                "[Unreleased]: https://github.com/matthdsm/ccnv/compare/v99.0.0...HEAD",
                cl_stable,
            )
            self.assertIn(
                "[99.0.0]: https://github.com/matthdsm/ccnv/compare/v0.91.0...v99.0.0",
                cl_stable,
            )

    def test_bump_schema_updates_models_docs_and_tests_preserving_semver_url_and_history(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _snapshot_repo_text_tree(self.repo_root, root)
            orig_schema = SCHEMA_VERSION
            s_maj, s_min, _ = (int(x) for x in orig_schema.split("."))

            _ensure_unreleased_entry(
                root / "CHANGELOG.md",
                f"Historical release using schema (`{orig_schema}`).",
            )
            src_overrides = _stage_synthetic_gene_sources(root / "_gene_sources")
            self.genes_mod.update_bundled_genes(
                root,
                updated_date="2026-11-18",
                source_overrides=src_overrides,
                min_expected_genes=3,
            )
            init_prov = json.loads(
                (root / "src/ccnv/io/genes_hg38_provenance.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(init_prov["gene_count"], 5)
            self.assertEqual(init_prov["unique_gene_symbols"], 4)
            self.assertEqual(init_prov["contig_counts"]["chrX"], 1)
            self.assertEqual(init_prov["contig_counts"]["chrY"], 2)
            self.bump_mod.bump_version(root, "0.91.0", release_date="2026-11-18")
            _ensure_unreleased_entry(
                root / "CHANGELOG.md",
                f"Evolved `.ccnv` schema (`{orig_schema}`).",
            )

            expected_minor = f"{s_maj}.{s_min + 1}.0"
            new_v1, _ = self.bump_mod.bump_schema(root, "minor")
            self.assertEqual(new_v1, expected_minor)
            meta_minor = (root / "src" / "ccnv" / "models" / "metadata.py").read_text(
                encoding="utf-8"
            )
            self.assertIn(
                f'SCHEMA_VERSION: Final[str] = "{expected_minor}"', meta_minor
            )
            self.assertIn(
                f'SUPPORTED_SCHEMA_VERSIONS: Final[frozenset[str]] = frozenset({{"{expected_minor}"}})',
                meta_minor,
            )

            self.bump_mod.bump_schema(root, "97.1.0")
            expected_patch = "97.1.1"
            new_v2, _ = self.bump_mod.bump_schema(root, "patch", keep_previous=True)
            self.assertEqual(new_v2, expected_patch)
            meta_patch = (root / "src" / "ccnv" / "models" / "metadata.py").read_text(
                encoding="utf-8"
            )
            self.assertIn(
                'SUPPORTED_SCHEMA_VERSIONS: Final[frozenset[str]] = frozenset({"97.1.0", "97.1.1"})',
                meta_patch,
            )
            self.assertIn(
                'SUPPORTED_SCHEMA_VERSIONS = {"97.1.0", "97.1.1"}',
                (root / "src" / "ccnv" / "models" / "README.md").read_text(
                    encoding="utf-8"
                ),
            )

            target_major = "98.0.0"
            out = io.StringIO()
            with redirect_stdout(out):
                rc = self.bump_mod.main(["--root", str(root), "schema", "major"])
            self.assertEqual(rc, 0)
            self.assertIn(
                f"Bumped Parquet schema version to {target_major}", out.getvalue()
            )

            cl_final = (root / "CHANGELOG.md").read_text(encoding="utf-8")
            self.assertIn("https://semver.org/spec/v2.0.0.html", cl_final)
            self.assertIn(f"Evolved `.ccnv` schema (`{target_major}`).", cl_final)
            self.assertIn(
                f"Historical release using schema (`{orig_schema}`).",
                cl_final,
            )

            for check_rel in (
                "AGENTS.md",
                ".agents/skills/ccnv-architecture/SKILL.md",
                ".agents/skills/ccnv-architecture/references/storage-and-modules.md",
                "docs/src/content/docs/outputs/index.md",
                "docs/src/content/docs/methodology.md",
                "docs/src/content/docs/pipeline.md",
                "src/README.md",
                "src/ccnv/README.md",
                "src/ccnv/io/README.md",
                "src/ccnv/models/README.md",
                "src/ccnv/models/metadata.py",
                "tests/test_schemas.py",
                "tests/test_features_cohort.py",
                "tests/test_pipeline.py",
            ):
                content = (root / check_rel).read_text(encoding="utf-8")
                self.assertNotIn(
                    orig_schema, content, msg=f"stale {orig_schema} in {check_rel}"
                )
                self.assertNotIn(
                    expected_patch,
                    content,
                    msg=f"stale {expected_patch} in {check_rel}",
                )
                self.assertIn(
                    target_major, content, msg=f"missing {target_major} in {check_rel}"
                )

            err = io.StringIO()
            with redirect_stderr(err):
                same_rc = self.bump_mod.main(
                    ["--root", str(root), "schema", target_major]
                )
            self.assertEqual(same_rc, 1)
            self.assertIn(f"already {target_major}", err.getvalue())

    def test_bump_tasks_preserve_0644_permissions_and_update_galaxy_xml(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _snapshot_repo_text_tree(self.repo_root, root)
            tracked_targets = (
                root / "pyproject.toml",
                root / "Cargo.toml",
                root / "src" / "ccnv" / "__init__.py",
                root / "galaxy" / "macros.xml",
                root / "galaxy" / "ccnv_reference.xml",
                root / "CHANGELOG.md",
                root / "src" / "ccnv" / "models" / "metadata.py",
            )
            for target in tracked_targets:
                os.chmod(target, 0o644)

            _ensure_unreleased_entry(root / "CHANGELOG.md", "Permission test entry.")
            src_overrides = _stage_synthetic_gene_sources(root / "_gene_sources")
            self.genes_mod.update_bundled_genes(
                root,
                updated_date="2026-11-29",
                source_overrides=src_overrides,
                min_expected_genes=3,
            )
            os.chmod(root / "src/ccnv/io/genes_hg38_provenance.json", 0o644)
            os.chmod(root / "docs/src/content/docs/outputs/visualization.md", 0o644)
            os.chmod(root / "CHANGELOG.md", 0o644)

            old_umask = os.umask(0o022)
            try:
                _, ver_changed = self.bump_mod.bump_version(
                    root, "0.95.0", release_date="2026-11-29"
                )
                self.assertGreaterEqual(len(ver_changed), 5)
                for path in ver_changed:
                    self.assertEqual(
                        stat.S_IMODE(path.stat().st_mode),
                        0o644,
                        msg=f"bump_version clobbered mode on {path}",
                    )

                new_schema, schema_changed = self.bump_mod.bump_schema(root, "3.1.0")
                self.assertEqual(new_schema, "3.1.0")
                galaxy_ref = root / "galaxy" / "ccnv_reference.xml"
                self.assertIn(galaxy_ref, schema_changed)
                galaxy_ref_text = galaxy_ref.read_text(encoding="utf-8")
                self.assertIn("Schema v3.1.0", galaxy_ref_text)
                self.assertNotIn(f"Schema v{SCHEMA_VERSION}", galaxy_ref_text)
                for path in schema_changed:
                    self.assertEqual(
                        stat.S_IMODE(path.stat().st_mode),
                        0o644,
                        msg=f"bump_schema clobbered mode on {path}",
                    )
            finally:
                os.umask(old_umask)

    def test_write_text_atomic_and_write_qc_json_preserve_0644_under_umask_022(
        self,
    ) -> None:
        self.assertTrue(hasattr(ccnv_parquet, "write_text_atomic"))
        self.assertTrue(hasattr(ccnv_io, "write_text_atomic"))
        self.assertFalse(hasattr(ccnv_html, "_write_text_atomic"))
        writer = ccnv_io.write_text_atomic

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            plot_path = root / "sample_plot.html"
            old_umask = os.umask(0o022)
            try:
                txt_path = writer(root / "nested" / "report.txt", "hello world\n")
                qc_path = write_qc_json(
                    root / "sample_qc.json",
                    {"reads_seen": 42, "non_finite": float("nan")},
                )
                render_genome_plot(
                    plot_path,
                    bins=(),
                    segments=(),
                    contig_lengths={"chr1": 1000},
                )
            finally:
                os.umask(old_umask)

            self.assertEqual(stat.S_IMODE(txt_path.stat().st_mode), 0o644)
            self.assertEqual(txt_path.read_text(encoding="utf-8"), "hello world\n")
            self.assertEqual(stat.S_IMODE(qc_path.stat().st_mode), 0o644)
            self.assertEqual(stat.S_IMODE(plot_path.stat().st_mode), 0o644)
            self.assertEqual(
                json.loads(qc_path.read_text(encoding="utf-8")),
                {"reads_seen": 42, "non_finite": None},
            )
            self.assertEqual(list(root.rglob("*.tmp")), [])

    def test_ci_release_tag_env_vars_and_prerelease_stable_gating(self) -> None:
        ci_path = self.repo_root / ".github" / "workflows" / "ci.yml"
        ci_data = yaml.safe_load(ci_path.read_text(encoding="utf-8"))
        jobs = ci_data["jobs"]

        for job_name, job_cfg in jobs.items():
            for step in job_cfg.get("steps", []):
                run_block = step.get("run")
                if isinstance(run_block, str):
                    self.assertNotIn(
                        "github.event.release",
                        run_block,
                        msg=f"Inline release event interpolation in {job_name} step {step.get('name')!r}",
                    )

        docker_steps = jobs["docker"]["steps"]
        tag_steps = [s for s in docker_steps if s.get("id") == "tags"]
        self.assertEqual(len(tag_steps), 1)
        tag_step = tag_steps[0]
        tag_env = tag_step.get("env", {})
        self.assertIn("REPO_NAME", tag_env)
        self.assertIn("RELEASE_TAG", tag_env)
        self.assertIn("IS_PRERELEASE", tag_env)

        release_steps = jobs["publish-release"]["steps"]
        upload_steps = [
            s for s in release_steps if s.get("name") == "Attach artifacts to release"
        ]
        self.assertEqual(len(upload_steps), 1)
        self.assertIn("RELEASE_TAG", upload_steps[0].get("env", {}))
        self.assertIn("GH_REPO", upload_steps[0].get("env", {}))

        bash_bin = shutil.which("bash")
        if bash_bin is None:
            self.fail("bash is required to validate CI tag script")

        tag_script = str(tag_step["run"])
        with tempfile.TemporaryDirectory() as tmpdir:
            for case_name, env_vars, expected_tags in (
                (
                    "stable_release",
                    {
                        "GITHUB_EVENT_NAME": "release",
                        "EVENT_NAME": "release",
                        "GITHUB_SHA": "deadbeef",
                        "REPO_NAME": "Matthdsm/CCNV",
                        "RELEASE_TAG": "v1.2.0",
                        "IS_PRERELEASE": "false",
                    },
                    "tags=ghcr.io/matthdsm/ccnv:deadbeef,ghcr.io/matthdsm/ccnv:1.2.0,ghcr.io/matthdsm/ccnv:stable",
                ),
                (
                    "prerelease_rc",
                    {
                        "GITHUB_EVENT_NAME": "release",
                        "EVENT_NAME": "release",
                        "GITHUB_SHA": "deadbeef",
                        "REPO_NAME": "Matthdsm/CCNV",
                        "RELEASE_TAG": "v1.2.0-rc.1",
                        "IS_PRERELEASE": "true",
                    },
                    "tags=ghcr.io/matthdsm/ccnv:deadbeef,ghcr.io/matthdsm/ccnv:1.2.0-rc.1",
                ),
                (
                    "push_master",
                    {
                        "GITHUB_EVENT_NAME": "push",
                        "EVENT_NAME": "push",
                        "GITHUB_SHA": "cafebabe",
                        "REPO_NAME": "Matthdsm/CCNV",
                        "RELEASE_TAG": "",
                        "IS_PRERELEASE": "",
                    },
                    "tags=ghcr.io/matthdsm/ccnv:cafebabe,ghcr.io/matthdsm/ccnv:latest",
                ),
            ):
                out_file = Path(tmpdir) / f"{case_name}.out"
                out_file.write_text("", encoding="utf-8")
                proc = subprocess.run(
                    [bash_bin, "-eu", "-c", tag_script],
                    env={
                        "PATH": "/usr/bin:/bin",
                        "GITHUB_OUTPUT": str(out_file),
                        **env_vars,
                    },
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(proc.returncode, 0, msg=proc.stderr)
                self.assertEqual(
                    out_file.read_text(encoding="utf-8").strip(), expected_tags
                )

            dev_proc = subprocess.run(
                [bash_bin, "-eu", "-c", tag_script],
                env={
                    "PATH": "/usr/bin:/bin",
                    "GITHUB_OUTPUT": str(Path(tmpdir) / "dev.out"),
                    "GITHUB_EVENT_NAME": "release",
                    "EVENT_NAME": "release",
                    "GITHUB_SHA": "deadbeef",
                    "REPO_NAME": "matthdsm/ccnv",
                    "RELEASE_TAG": "v0.92.0dev",
                    "IS_PRERELEASE": "true",
                },
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(dev_proc.returncode, 0)
            self.assertIn("Development version", dev_proc.stderr)

            for job_name in ("wheel", "docker"):
                job_steps = jobs[job_name]["steps"]
                verify_step = next(
                    s
                    for s in job_steps
                    if s.get("name") == "Verify release tag and bundled gene provenance"
                )
                self.assertIn(
                    "python3 scripts/verify_release.py", str(verify_step["run"])
                )
                self.assertIn("RELEASE_TAG", verify_step.get("env", {}))
            docker_verify = next(
                s
                for s in jobs["docker"]["steps"]
                if s.get("name") == "Verify release tag and bundled gene provenance"
            )
            self.assertEqual(docker_verify.get("if"), "github.event_name == 'release'")

            verify_script = self.repo_root / "scripts" / "verify_release.py"
            self.assertTrue(verify_script.is_file())
            work = Path(tmpdir) / "wheel_check"
            (work / "src" / "ccnv" / "io").mkdir(parents=True)
            gz_bytes = b"synthetic-gz"
            gz_sha = hashlib.sha256(gz_bytes).hexdigest()
            (work / "src" / "ccnv" / "io" / "genes_hg38.tsv.gz").write_bytes(gz_bytes)
            (work / "pyproject.toml").write_text(
                '[project]\nversion = "0.92.0dev"\n', encoding="utf-8"
            )
            (work / "src" / "ccnv" / "io" / "genes_hg38_provenance.json").write_text(
                json.dumps({"bundle_sha256": gz_sha, "release_version": None}),
                encoding="utf-8",
            )
            dev_py = subprocess.run(
                [sys.executable, str(verify_script)],
                cwd=work,
                env={**os.environ, "RELEASE_TAG": "v0.92.0dev"},
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(dev_py.returncode, 1)
            self.assertIn("Development version", dev_py.stderr)

            (work / "pyproject.toml").write_text(
                '[project]\nversion = "1.2.0rc1"\n', encoding="utf-8"
            )
            (work / "src" / "ccnv" / "__init__.py").write_text(
                '__version__ = "1.2.0rc1"\n', encoding="utf-8"
            )
            (work / "Cargo.toml").write_text(
                '[package]\nname = "ccnv-core"\nversion = "1.2.0-rc.1"\n',
                encoding="utf-8",
            )
            (work / "Cargo.lock").write_text(
                '[[package]]\nname = "ccnv-core"\nversion = "1.2.0-rc.1"\n',
                encoding="utf-8",
            )
            (work / "galaxy").mkdir(exist_ok=True)
            (work / "galaxy" / "macros.xml").write_text(
                '<macros><token name="@TOOL_VERSION@">1.2.0rc1</token></macros>\n',
                encoding="utf-8",
            )
            (work / "CHANGELOG.md").write_text(
                "# Changelog\n\n## [1.2.0rc1] - 2026-12-17\n- RC.\n", encoding="utf-8"
            )
            (work / "src" / "ccnv" / "models").mkdir(parents=True, exist_ok=True)
            shutil.copy2(
                self.repo_root / "src" / "ccnv" / "models" / "metadata.py",
                work / "src" / "ccnv" / "models" / "metadata.py",
            )
            (work / "src" / "ccnv" / "io" / "genes_hg38_provenance.json").write_text(
                json.dumps({"bundle_sha256": gz_sha, "release_version": "1.2.0rc1"}),
                encoding="utf-8",
            )
            ok_py = subprocess.run(
                [sys.executable, str(verify_script)],
                cwd=work,
                env={**os.environ, "RELEASE_TAG": "v1.2.0rc1"},
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(ok_py.returncode, 0, msg=ok_py.stderr)

    def test_dockerfile_strips_rust_llvm_toolchain_and_enables_nonroot_read(
        self,
    ) -> None:
        dockerfile = (self.repo_root / "Dockerfile").read_text(encoding="utf-8")
        for pattern in (
            "librustc_driver*",
            "libLLVM*",
            "bin/maturin*",
            "libexec/gcc",
            "*-conda-linux-gnu-*",
            "chmod -R a+rX",
            "USER ubuntu",
        ):
            self.assertIn(pattern, dockerfile)

    def test_samplesheet_overflow_cgroup_cpu_max_and_blas_thread_limits(self) -> None:
        from unittest.mock import patch

        import ccnv.models.config as cfg_mod
        import ccnv.stats.neighbors as nb_mod
        import ccnv.stats.pca as pca_mod
        from ccnv.io.samplesheet import load_samplesheet
        from ccnv.models import ReferenceError

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / "a.ccnv").write_bytes(b"PAR1")
            ss = root / "sheet.json"
            ss.write_text(f'[{{"filepath": "a.ccnv", "ff": {"1" + "0" * 400}}}]')
            with self.assertRaisesRegex(ReferenceError, "field 'ff'"):
                load_samplesheet(ss)

            cg = root / "cpu.max"
            for content, aff_n, expected in (
                ("200000 100000\n", 64, 2),
                ("50000 100000\n", 64, 1),
                ("800000 100000\n", 3, 3),
                ("max 100000\n", 6, 6),
            ):
                cg.write_text(content, encoding="utf-8")
                with (
                    patch.object(cfg_mod.os, "process_cpu_count", None, create=True),
                    patch.object(
                        cfg_mod.os,
                        "sched_getaffinity",
                        lambda _pid, n=aff_n: set(range(n)),
                        create=True,
                    ),
                    patch.object(cfg_mod, "_CGROUP_CPU_MAX", cg, create=True),
                ):
                    self.assertEqual(cfg_mod.available_cpu_count(), expected)

            cg_root = root / "cgroup_tree"
            (cg_root / "jobs" / "build").mkdir(parents=True)
            proc_cg = root / "proc_self_cgroup"
            proc_cg.write_text("0::/jobs/build\n", encoding="utf-8")
            (cg_root / "jobs" / "cpu.max").write_text(
                "400000 100000\n", encoding="utf-8"
            )
            (cg_root / "jobs" / "build" / "cpu.max").write_text(
                "200000 100000\n", encoding="utf-8"
            )

            def _raise_perm() -> int:
                raise PermissionError("EPERM")

            with (
                patch.object(cfg_mod.os, "process_cpu_count", _raise_perm, create=True),
                patch.object(
                    cfg_mod.os,
                    "sched_getaffinity",
                    lambda _pid: set(range(8)),
                    create=True,
                ),
                patch.object(
                    cfg_mod, "_CGROUP_CPU_MAX", cg_root / "cpu.max", create=True
                ),
                patch.object(cfg_mod, "_PROC_SELF_CGROUP", proc_cg, create=True),
            ):
                self.assertEqual(cfg_mod.available_cpu_count(), 2)
                (cg_root / "jobs" / "cpu.max").write_text(
                    "100000 100000\n", encoding="utf-8"
                )
                self.assertEqual(cfg_mod.available_cpu_count(), 1)

        import numpy as np
        import threadpoolctl

        limits_seen: list[int | dict[str, int] | str | None] = []
        real_limits = threadpoolctl.threadpool_limits

        def _spy_limits(
            limits: int | dict[str, int] | str | None = None,
        ) -> threadpoolctl.threadpool_limits:
            limits_seen.append(limits)
            return real_limits(limits=limits)

        feats = np.arange(60, dtype=np.float32).reshape(20, 3)
        with patch.object(
            nb_mod, "threadpool_limits", side_effect=_spy_limits, create=True
        ):
            nb_mod.fit_prototype_graph(feats, max_prototypes=4, top_r=2, threads=3)
        self.assertIn(3, limits_seen)

        limits_seen.clear()
        active_limits: list[int | dict[str, int] | str | None] = []
        matmul_limits: list[tuple[int | dict[str, int] | str | None, ...]] = []

        class _ScopeSpy:
            def __init__(
                self, limits: int | dict[str, int] | str | None = None
            ) -> None:
                self._lim = limits
                self._ctx = real_limits(limits=limits)

            def __enter__(self) -> object:
                limits_seen.append(self._lim)
                active_limits.append(self._lim)
                return self._ctx.__enter__()

            def __exit__(self, *exc: object) -> None:
                try:
                    self._ctx.__exit__(*exc)
                finally:
                    active_limits.pop()

        class _TrackedMat(np.ndarray):
            def __matmul__(self, other: object) -> np.ndarray:
                matmul_limits.append(tuple(active_limits))
                return np.matmul(np.asarray(self), np.asarray(other))

        orig_chunk = pca_mod._fit_chunk_mean_and_whitened
        orig_from_mu = pca_mod._whitened_centered_from_mu
        rng = np.random.default_rng(11)
        signal = np.outer(np.linspace(-1.0, 1.0, 20), np.array([2, -2, 2, -2, 1, -1]))
        exp_pca = np.full((20, 6), 80.0, dtype=np.float32)
        cnts = np.clip(
            80.0 + 35.0 * signal + rng.normal(0.0, 1.0, (20, 6)), 5.0, None
        ).astype(np.float32)
        with (
            patch.object(pca_mod, "threadpool_limits", side_effect=_ScopeSpy),
            patch.object(
                pca_mod,
                "_fit_chunk_mean_and_whitened",
                side_effect=lambda c, e: (
                    orig_chunk(c, e)[0],
                    orig_chunk(c, e)[1].view(_TrackedMat),
                ),
            ),
            patch.object(
                pca_mod,
                "_whitened_centered_from_mu",
                side_effect=lambda c, e, m: orig_from_mu(c, e, m).view(_TrackedMat),
            ),
        ):
            res_pca = pca_mod.fit_whitened_pca(
                cnts, exp_pca, np.ones(20, dtype=np.bool_), threads=2
            )
        self.assertGreaterEqual(res_pca.loadings.shape[0], 1)
        self.assertGreaterEqual(len(matmul_limits), 2)
        self.assertTrue(
            all(2 in lims for lims in matmul_limits),
            f"Expected Gram and loading @ products to run under limit 2, got {matmul_limits}",
        )

        backing = np.array([[10.0], [20.0], [30.0]], dtype=np.float32)
        zero_pca = pca_mod.WhitenedPCAResult(
            mean_rate=np.array([0.0, 1.0], dtype=np.float32),
            loadings=np.empty((0, 1), dtype=np.float32),
            singular_values=np.empty(0, dtype=np.float64),
            mp_sigma=0.0,
            scores=np.empty((0, 1), dtype=np.float64),
        )
        out_view = backing[1:]
        shifted_out = pca_mod.reconstruct_whitened_pca_expected(
            backing[:2],
            np.array([False, True]),
            zero_pca,
            out=out_view,
        )
        self.assertIs(shifted_out, out_view)
        np.testing.assert_allclose(
            shifted_out, np.array([[0.0], [20.0]], dtype=np.float32)
        )
        inplace_buf = np.array([[10.0], [20.0]], dtype=np.float32)
        inplace_res = pca_mod.reconstruct_whitened_pca_expected(
            inplace_buf, np.array([False, True]), zero_pca, out=inplace_buf
        )
        self.assertIs(inplace_res, inplace_buf)
        np.testing.assert_allclose(
            inplace_res, np.array([[0.0], [20.0]], dtype=np.float32)
        )


if __name__ == "__main__":
    unittest.main()
