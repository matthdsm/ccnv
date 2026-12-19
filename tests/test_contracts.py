"""Contract tests for packaging, repository cleanliness, exports, and test suite layout."""

from __future__ import annotations

import ast
import gzip
import hashlib
import importlib.resources
import io
import json
import os
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import tokenize
import tomllib
import unittest
from pathlib import Path

import helpers
import yaml

import ccnv._core as core_mod
import ccnv.features as features_mod
import ccnv.features.fragmentomics as ff_mod
import ccnv.models as models_mod
import ccnv.predict as pred_mod
import ccnv.report as report_mod
import ccnv.report.html as html_mod
from ccnv import stats
from ccnv._core import FRAG_BAND_EDGES, GC_QUANTILE_EDGES
from ccnv.io.tracks import _load_bundled_hg38_cytobands
from ccnv.models import PrenatalModelMetadata, is_canonical_contig
from ccnv.qc.sample import QC_COUNTERS


class TestPackagingContracts(unittest.TestCase):
    def setUp(self) -> None:
        self.repo_root = Path(__file__).resolve().parent.parent

    def test_dockerfile_copies_rust_crates_and_strips_build_artifacts(self) -> None:
        dockerfile = (self.repo_root / "Dockerfile").read_text(encoding="utf-8")
        pyproject = tomllib.loads(
            (self.repo_root / "pyproject.toml").read_text(encoding="utf-8")
        )
        self.assertIn("Cargo.toml", dockerfile)
        self.assertIn("Cargo.lock", dockerfile)
        self.assertIn("crates", dockerfile)
        self.assertRegex(
            dockerfile, r"(?m)^FROM ghcr\.io/prefix-dev/pixi:\d+\.\d+\.\d+ AS build$"
        )
        self.assertIn("FROM ubuntu:26.04 AS production", dockerfile)
        self.assertIn("rm -rf", dockerfile)
        self.assertIn("rustlib", dockerfile)
        self.assertIn(
            "binutils",
            pyproject["tool"]["pixi"]["target"]["linux"]["dependencies"],
        )
        for pattern in (
            "librustc_driver*",
            "libLLVM*",
            "bin/maturin*",
            "libexec/gcc",
            "chmod -R a+rX",
            "USER ubuntu",
        ):
            self.assertIn(pattern, dockerfile)

        proj_deps = pyproject["project"]["dependencies"]
        opt_dev_deps = pyproject["project"]["optional-dependencies"]["dev"]
        pixi_deps = pyproject["tool"]["pixi"]["dependencies"]
        dev_deps = pyproject["tool"]["pixi"]["feature"]["dev"]["dependencies"]
        linux64_deps = (
            pyproject["tool"]["pixi"]
            .get("target", {})
            .get("linux-64", {})
            .get("dependencies", {})
        )
        self.assertFalse(any(dep.startswith("jsonschema") for dep in proj_deps))
        self.assertNotIn("jsonschema", pixi_deps)
        for forbidden_dep in (
            "polars",
            "polars-runtime-compat",
            "samtools",
            "python-build",
        ):
            self.assertFalse(any(dep.startswith(forbidden_dep) for dep in proj_deps))
            self.assertFalse(any(dep.startswith(forbidden_dep) for dep in opt_dev_deps))
            self.assertNotIn(forbidden_dep, pixi_deps)
            self.assertNotIn(forbidden_dep, dev_deps)
            self.assertNotIn(forbidden_dep, linux64_deps)
        root_tasks = set(pyproject["tool"]["pixi"]["tasks"])
        docs_tasks = set(pyproject["tool"]["pixi"]["feature"]["docs"]["tasks"])
        self.assertEqual(root_tasks & docs_tasks, set())
        self.assertTrue({"docs-install", "docs-build", "docs-serve"} <= docs_tasks)

        proj_urls = pyproject["project"].get("urls", {})
        for url_key in (
            "Homepage",
            "Documentation",
            "Repository",
            "Issues",
            "Changelog",
        ):
            self.assertIn(url_key, proj_urls)
            self.assertTrue(str(proj_urls[url_key]).startswith("https://"))

    def test_ci_preserves_action_versions_and_expands_multiarch_matrix(self) -> None:
        ci = (self.repo_root / ".github/workflows/ci.yml").read_text(encoding="utf-8")
        self.assertIn("actions/checkout@v7", ci)
        self.assertIn("actions/setup-python@v7", ci)
        self.assertIn("PyO3/maturin-action@v1", ci)
        self.assertIn("actions/upload-artifact@v7", ci)
        self.assertIn("actions/download-artifact@v8", ci)
        self.assertIn("pypa/gh-action-pypi-publish@release/v1", ci)
        self.assertIn("docker/build-push-action@v7.4.0", ci)
        self.assertIn("9936258fee697aff89b3fed6ca1f80a382ef694e", ci)
        self.assertIn("docker/setup-qemu-action@v4", ci)
        self.assertIn("docker/setup-buildx-action@v4", ci)
        self.assertIn("docker/login-action@v4", ci)

        self.assertIn("aarch64", ci)
        self.assertIn("macos", ci)
        self.assertIn("ubuntu-24.04-arm", ci)
        self.assertIn("command: build", ci)
        self.assertIn("command: sdist", ci)
        self.assertIn("2_28", ci)
        self.assertIn("pixi run cargo test --no-default-features", ci)
        self.assertIn("pixi run cargo clippy --no-default-features -- -D warnings", ci)
        self.assertNotIn("docs-build", ci)

        ci_yaml = yaml.safe_load(ci)
        ci_on = ci_yaml.get("on", ci_yaml.get(True))
        expected_ci_ignores = {
            "docs/**",
            "README.md",
            "CHANGELOG.md",
            "AGENTS.md",
            ".agents/**",
            "scripts/render_metro_diagrams.py",
            ".github/workflows/docs.yml",
        }
        for trigger in ("push", "pull_request"):
            self.assertTrue(
                expected_ci_ignores <= set(ci_on[trigger].get("paths-ignore", []))
            )
        self.assertNotIn("paths", ci_on["release"])
        self.assertNotIn("paths-ignore", ci_on["release"])
        checks_pixi = [
            step
            for step in ci_yaml["jobs"]["checks"].get("steps", [])
            if str(step.get("uses", "")).startswith("prefix-dev/setup-pixi@")
        ]
        self.assertEqual(len(checks_pixi), 1)
        self.assertEqual(checks_pixi[0]["with"]["environments"], "default")
        for job_name in ("wheel", "docker"):
            verify_steps = [
                step
                for step in ci_yaml["jobs"][job_name].get("steps", [])
                if step.get("name") == "Verify release tag and bundled gene provenance"
            ]
            self.assertEqual(len(verify_steps), 1)
            self.assertIn(
                "python3 scripts/verify_release.py", str(verify_steps[0].get("run"))
            )
            self.assertIn("RELEASE_TAG", verify_steps[0].get("env", {}))
        for job_cfg in ci_yaml["jobs"].values():
            for step in job_cfg.get("steps", []):
                run_cmd = step.get("run")
                if isinstance(run_cmd, str):
                    self.assertNotIn("github.event.release", run_cmd)
        self.assertIn('IS_PRERELEASE}" != "true"', ci)

        self.assertEqual(ci_yaml["jobs"]["wheel"]["permissions"], {"contents": "read"})
        release_job = ci_yaml["jobs"]["publish-release"]
        self.assertEqual(release_job["needs"], "wheel")
        self.assertEqual(release_job["permissions"], {"contents": "write"})

        pypi_job = ci_yaml["jobs"]["publish-pypi"]
        self.assertEqual(pypi_job["needs"], "wheel")
        self.assertIn("!github.event.release.prerelease", str(pypi_job["if"]))
        self.assertEqual(pypi_job["environment"]["name"], "pypi")
        self.assertEqual(pypi_job["permissions"]["id-token"], "write")

        wheel_steps = [
            step.get("name", "") for step in ci_yaml["jobs"]["wheel"]["steps"]
        ]
        self.assertLess(
            wheel_steps.index("Build sdist"),
            wheel_steps.index("Build wheel"),
        )

        for doc_rel in ("README.md", "docs/src/content/docs/index.md"):
            doc_txt = (self.repo_root / doc_rel).read_text(encoding="utf-8")
            self.assertIn("https://img.shields.io/pypi/v/ccnv.svg", doc_txt)
            self.assertIn("https://zenodo.org/badge/github/1340649924.svg", doc_txt)
            self.assertIn("https://doi.org/10.5281/zenodo.24390872", doc_txt)
            self.assertIn("PyPI (pip / uv)", doc_txt)
            self.assertIn("pip install ccnv", doc_txt)
            self.assertIn("uv tool install ccnv", doc_txt)

        docs_wf = (self.repo_root / ".github/workflows/docs.yml").read_text(
            encoding="utf-8"
        )
        self.assertIn("actions/checkout@v7", docs_wf)
        self.assertIn("actions/cache@v6", docs_wf)
        self.assertIn("actions/upload-pages-artifact@v5", docs_wf)
        self.assertIn("actions/deploy-pages@v5", docs_wf)
        self.assertIn("path: docs/dist", docs_wf)
        self.assertNotIn("path: site", docs_wf)
        self.assertIn("pixi run -e docs docs-build", docs_wf)
        self.assertIn(
            "pixi run -e docs python -m unittest tests/test_docs_markdown.py tests/test_starlight_docs_plugins.py tests/test_api_docs_contracts.py",
            docs_wf,
        )

        docs_yaml = yaml.safe_load(docs_wf)
        docs_on = docs_yaml.get("on", docs_yaml.get(True))
        expected_docs_paths = {
            "docs/**",
            "scripts/render_metro_diagrams.py",
            ".github/workflows/docs.yml",
        }
        for trigger in ("push", "pull_request"):
            docs_paths = set(docs_on[trigger].get("paths", []))
            self.assertTrue(expected_docs_paths <= docs_paths)
            self.assertNotIn("CHANGELOG.md", docs_paths)
            self.assertNotIn("src/**", docs_paths)
        self.assertIn("workflow_dispatch", docs_on)

    def test_tracked_files_readable_and_obsolete_schemas_removed(self) -> None:
        from ccnv.io.parquet import write_text_atomic

        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir)
            prev_umask = os.umask(0o022)
            try:
                p_pub = out_dir / "public_qc.json"
                write_text_atomic(p_pub, "{}\n")
                mode_pub = stat.S_IMODE(p_pub.stat().st_mode)
                self.assertEqual(mode_pub, 0o644)
                os.umask(0o077)
                p_priv = out_dir / "private_qc.json"
                write_text_atomic(p_priv, "{}\n")
                self.assertEqual(stat.S_IMODE(p_priv.stat().st_mode), 0o600)
            finally:
                os.umask(prev_umask)
        qc_readme = (self.repo_root / "src/ccnv/qc/README.md").read_text(
            encoding="utf-8"
        )
        self.assertIn("15-counter", qc_readme)
        for legacy_key in ("header_mapped", "header_unmapped", "header_no_coordinate"):
            self.assertNotIn(legacy_key, qc_readme)
        self.assertFalse(
            (self.repo_root / "src/ccnv/io/samplesheet.schema.json").exists()
        )
        self.assertFalse(
            (
                self.repo_root / "tests/fixtures/benchmark/synthetic/statistics.json"
            ).exists()
        )
        for sym in ("MAX_SCHEMA_CONTIGS", "MAX_SCHEMA_COORD", "available_cpu_count"):
            self.assertIn(sym, models_mod.__all__)
            self.assertIsNotNone(getattr(models_mod, sym, None))
        self.assertEqual(len(QC_COUNTERS), 15)
        for legacy_key in ("header_mapped", "header_unmapped", "header_no_coordinate"):
            self.assertNotIn(legacy_key, QC_COUNTERS)

    def test_bundled_hg38_cytobands_resource_packaged_inside_ccnv_io(self) -> None:
        resource = importlib.resources.files("ccnv.io").joinpath("cytoBand_hg38.gz")
        self.assertTrue(resource.is_file())
        self.assertEqual(len(resource.read_bytes()), 12_118)
        self.assertFalse((self.repo_root / "cytoBand_hg38.gz").exists())
        by_contig, hg38_lengths, _ = _load_bundled_hg38_cytobands()
        self.assertEqual(len(by_contig), 711)
        self.assertEqual(sum(len(v) for v in by_contig.values()), 1_549)
        self.assertEqual(sum(1 for c in hg38_lengths if is_canonical_contig(c)), 24)

        genes_res = importlib.resources.files("ccnv.io").joinpath("genes_hg38.tsv.gz")
        prov_res = importlib.resources.files("ccnv.io").joinpath(
            "genes_hg38_provenance.json"
        )
        self.assertTrue(genes_res.is_file())
        self.assertTrue(prov_res.is_file())
        prov = json.loads(prov_res.read_text(encoding="utf-8"))
        self.assertEqual(
            hashlib.sha256(genes_res.read_bytes()).hexdigest(),
            prov["bundle_sha256"],
        )
        vis_doc = (
            self.repo_root
            / "docs"
            / "src"
            / "content"
            / "docs"
            / "outputs"
            / "visualization.md"
        ).read_text(encoding="utf-8")
        self.assertIn("## 4. Bundled Gene Track Provenance", vis_doc)
        self.assertIn(str(prov["bundle_sha256"]), vis_doc)
        self.assertFalse(
            (
                self.repo_root
                / "docs"
                / "src"
                / "content"
                / "docs"
                / "visualization.md"
            ).exists()
        )
        self.assertFalse((self.repo_root / "docs" / "gene_provenance.md").exists())
        self.assertFalse((self.repo_root / "zensical.toml").exists())
        self.assertFalse((self.repo_root / "docs" / "api.md").exists())

        git_bin = shutil.which("git")
        if git_bin is not None and (self.repo_root / ".git").exists():
            for tracked_rel in (
                "src/ccnv/io/cytoBand_hg38.gz",
                "src/ccnv/io/genes_hg38.tsv.gz",
                "src/ccnv/io/genes_hg38_provenance.json",
                "src/ccnv/report/templates/gene_track.js",
                "docs/package.json",
                "docs/package-lock.json",
                "docs/astro.config.mjs",
                "docs/src/content/docs/outputs/index.md",
                "docs/src/content/docs/outputs/qc-reports.md",
                "docs/src/content/docs/outputs/visualization.md",
            ):
                proc = subprocess.run(
                    [git_bin, "check-ignore", "--no-index", "-q", tracked_rel],
                    cwd=self.repo_root,
                    check=False,
                )
                self.assertEqual(proc.returncode, 1, msg=tracked_rel)
            for ignored_rel in (
                "docs/dist/ignore-probe",
                "docs/node_modules/ignore-probe",
                "docs/.astro/ignore-probe",
            ):
                proc = subprocess.run(
                    [git_bin, "check-ignore", "--no-index", "-q", ignored_rel],
                    cwd=self.repo_root,
                    check=False,
                )
                self.assertEqual(proc.returncode, 0, msg=ignored_rel)

    def test_bundled_plotly_gz_resource_packaged_inside_ccnv_report(self) -> None:
        for mod in (report_mod, html_mod):
            self.assertNotIn("PLOTLY_CDN_URL", mod.__all__)
            self.assertFalse(hasattr(mod, "PLOTLY_CDN_URL"))
            self.assertIn("PLOTLY_VERSION", mod.__all__)
            self.assertIn("PLOTLY_BUNDLE_RESOURCE", mod.__all__)
        self.assertNotIn("infer_segment_ploidies", report_mod.__all__)
        self.assertEqual(report_mod.PLOTLY_VERSION, "2.35.2")
        self.assertEqual(
            report_mod.PLOTLY_BUNDLE_RESOURCE, "plotly-gl2d-2.35.2.min.js.gz"
        )
        resource = importlib.resources.files("ccnv.report").joinpath(
            report_mod.PLOTLY_BUNDLE_RESOURCE
        )
        self.assertTrue(resource.is_file())
        raw_gz = resource.read_bytes()
        self.assertEqual(len(raw_gz), 633_533)
        self.assertEqual(
            hashlib.sha256(raw_gz).hexdigest(),
            "4f607ada986c8a6655d14ac5344c917b14418650ce7713e97338ffbb0f6ac9ea",
        )
        js_text = gzip.decompress(raw_gz).decode("utf-8")
        self.assertTrue(
            js_text.startswith(
                "/*!\n * plotly.js (gl2d - minified) v2.35.2\n"
                " * Copyright 2012-2024, Plotly, Inc."
            )
        )
        self.assertIn("Permission is hereby granted, free of charge", js_text)
        git_bin = shutil.which("git")
        if git_bin is not None and (self.repo_root / ".git").exists():
            proc = subprocess.run(
                [
                    git_bin,
                    "check-ignore",
                    "-q",
                    "src/ccnv/report/plotly-gl2d-2.35.2.min.js.gz",
                ],
                cwd=self.repo_root,
                check=False,
            )
            self.assertEqual(proc.returncode, 1)

    def test_sdist_manifest_includes_runtime_assets_and_excludes_repo_bloat(
        self,
    ) -> None:
        maturin_bin = Path(sys.executable).with_name("maturin")
        if not maturin_bin.is_file():
            self.skipTest(f"maturin binary not found next to {sys.executable}")

        with tempfile.TemporaryDirectory() as tmpdir:
            proc = subprocess.run(
                [str(maturin_bin), "sdist", "--out", tmpdir],
                cwd=self.repo_root,
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                self.fail(
                    f"maturin sdist failed (exit {proc.returncode}):\n"
                    f"{proc.stdout}\n{proc.stderr}"
                )
            tarballs = list(Path(tmpdir).glob("*.tar.gz"))
            self.assertEqual(len(tarballs), 1)
            with tarfile.open(tarballs[0], "r:gz") as tf:
                rel_members = {
                    name.split("/", 1)[1] for name in tf.getnames() if "/" in name
                }

        for required_rel in (
            "src/ccnv/report/plotly-gl2d-2.35.2.min.js.gz",
            "src/ccnv/report/templates/genome_plot.html.j2",
            "src/ccnv/report/templates/genome_plot.css",
            "src/ccnv/report/templates/gene_track.js",
            "src/ccnv/report/templates/aberrations_table.js",
            "src/ccnv/report/templates/genome_plot_viewer.js",
            "src/ccnv/io/cytoBand_hg38.gz",
            "src/ccnv/io/genes_hg38.tsv.gz",
            "src/ccnv/io/genes_hg38_provenance.json",
        ):
            self.assertIn(required_rel, rel_members)

        for forbidden_prefix in ("tests/", "docs/", "galaxy/"):
            leaked = sorted(m for m in rel_members if m.startswith(forbidden_prefix))
            self.assertEqual(
                leaked,
                [],
                f"sdist leaked excluded directory {forbidden_prefix!r}: {leaked}",
            )
        for forbidden_file in ("pixi.lock", "src/ccnv/report/README.md"):
            self.assertNotIn(forbidden_file, rel_members)


class TestRepositoryCodebaseContracts(unittest.TestCase):
    def setUp(self) -> None:
        self.repo_root = Path(__file__).resolve().parent.parent

    def test_repository_line_count_invariants(self) -> None:
        skipped_dirs = {
            ".pixi",
            "target",
            "site",
            ".git",
            ".pytest_cache",
            "dist",
            "build",
            ".ruff_cache",
            ".cache",
            "__pycache__",
            ".venv",
            "node_modules",
            ".astro",
        }
        checked_suffixes = {".py", ".rs", ".j2", ".js", ".mjs", ".ts", ".css"}
        long_files: list[tuple[str, int]] = []

        for root, dirnames, filenames in os.walk(self.repo_root):
            dirnames[:] = sorted(d for d in dirnames if d not in skipped_dirs)
            root_path = Path(root)
            for filename in sorted(filenames):
                file_path = root_path / filename
                if file_path.suffix not in checked_suffixes or not file_path.is_file():
                    continue
                line_count = len(file_path.read_text(encoding="utf-8").splitlines())
                if line_count >= 1_000:
                    long_files.append(
                        (file_path.relative_to(self.repo_root).as_posix(), line_count)
                    )

        self.assertEqual(
            long_files,
            [],
            f"The following files exceed the 1,000-line boundary: {long_files}",
        )

    def test_ast_cleanliness_zero_any_type_ignore_bare_assert(self) -> None:
        any_violations: list[tuple[str, int]] = []
        cast_violations: list[tuple[str, int]] = []
        assert_violations: list[tuple[str, int]] = []
        type_ignore_violations: list[tuple[str, int, str]] = []

        ast_skip_dirs = {"__pycache__", "node_modules", "dist", ".astro"}
        py_targets: list[Path] = []
        for base_dir in ("src", "scripts", "docs"):
            for root_dir, dirnames, filenames in os.walk(self.repo_root / base_dir):
                dirnames[:] = sorted(d for d in dirnames if d not in ast_skip_dirs)
                for fname in sorted(filenames):
                    if fname.endswith(".py"):
                        py_targets.append(Path(root_dir) / fname)

        for py_path in py_targets:
            rel_path = str(py_path.relative_to(self.repo_root))
            text = py_path.read_text(encoding="utf-8")
            for idx, line in enumerate(text.splitlines(), start=1):
                if "# type: ignore" in line:
                    type_ignore_violations.append((rel_path, idx, line.strip()))

            tree = ast.parse(text, filename=str(py_path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Assert):
                    assert_violations.append((rel_path, node.lineno))
                elif isinstance(node, ast.ImportFrom) and node.module == "typing":
                    for alias in node.names:
                        if alias.name == "Any":
                            any_violations.append((rel_path, node.lineno))
                        elif alias.name == "cast":
                            cast_violations.append((rel_path, node.lineno))

        self.assertEqual(
            any_violations,
            [],
            f"Found forbidden typing.Any imports in src/: {any_violations}",
        )
        self.assertEqual(
            cast_violations,
            [],
            f"Found forbidden typing.cast imports in src/: {cast_violations}",
        )
        self.assertEqual(
            assert_violations,
            [],
            f"Found forbidden bare assert statements in src/: {assert_violations}",
        )
        self.assertEqual(
            type_ignore_violations,
            [],
            f"Found forbidden # type: ignore comments in src/: {type_ignore_violations}",
        )

    def test_zero_pysam_or_pybigwig_imports_in_src_ccnv(self) -> None:
        forbidden_imports: list[tuple[str, int, str]] = []

        for py_path in (self.repo_root / "src" / "ccnv").glob("**/*.py"):
            rel_path = str(py_path.relative_to(self.repo_root))
            tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    if (
                        "pysam" in mod
                        or "pyBigWig" in mod
                        or "pybigwig" in mod.lower()
                        or mod in {"ruptures", "polars"}
                        or mod.startswith(("ruptures.", "polars."))
                    ):
                        forbidden_imports.append((rel_path, node.lineno, mod))
                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name in {
                            "pysam",
                            "pyBigWig",
                            "pybigwig",
                            "ruptures",
                            "polars",
                        } or alias.name.startswith(("ruptures.", "polars.")):
                            forbidden_imports.append(
                                (rel_path, node.lineno, alias.name)
                            )

        self.assertEqual(
            forbidden_imports,
            [],
            f"Found forbidden pysam/pyBigWig/ruptures/polars imports in src/ccnv/: {forbidden_imports}",
        )

    def test_test_suite_organization_invariants(self) -> None:
        tests_dir = self.repo_root / "tests"
        forbidden_prefixes = ("test_wave", "test_round", "test_phase", "test_defect")
        bad_filenames: list[str] = []
        top_level_tests: list[tuple[str, int, str]] = []
        any_violations: list[tuple[str, int]] = []
        cast_violations: list[tuple[str, int]] = []
        type_ignore_violations: list[tuple[str, int, str]] = []

        for py_path in sorted(tests_dir.glob("**/*.py")):
            rel_path = str(py_path.relative_to(self.repo_root))
            if py_path.name.startswith(forbidden_prefixes):
                bad_filenames.append(rel_path)

            text = py_path.read_text(encoding="utf-8")
            for tok in tokenize.generate_tokens(io.StringIO(text).readline):
                if tok.type == tokenize.COMMENT and "type: ignore" in tok.string:
                    type_ignore_violations.append(
                        (rel_path, tok.start[0], tok.string.strip())
                    )

            tree = ast.parse(text, filename=str(py_path))
            if py_path.name.startswith("test_"):
                for stmt in tree.body:
                    if isinstance(
                        stmt, (ast.FunctionDef, ast.AsyncFunctionDef)
                    ) and stmt.name.startswith("test_"):
                        top_level_tests.append((rel_path, stmt.lineno, stmt.name))

            typing_aliases: set[str] = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name == "typing":
                            typing_aliases.add(alias.asname or "typing")
                        elif alias.name == "polars" or alias.name.startswith("polars."):
                            self.fail(
                                f"Found forbidden polars import in {rel_path}:{node.lineno}"
                            )
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    if mod == "polars" or mod.startswith("polars."):
                        self.fail(
                            f"Found forbidden polars import in {rel_path}:{node.lineno}"
                        )
                    if node.module == "typing":
                        for alias in node.names:
                            if alias.name == "Any":
                                any_violations.append((rel_path, node.lineno))
                            elif alias.name == "cast":
                                cast_violations.append((rel_path, node.lineno))

            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Attribute)
                    and isinstance(node.value, ast.Name)
                    and node.value.id in typing_aliases
                ):
                    if node.attr == "Any":
                        any_violations.append((rel_path, node.lineno))
                    elif node.attr == "cast":
                        cast_violations.append((rel_path, node.lineno))

        self.assertEqual(
            any_violations,
            [],
            f"Found forbidden typing.Any in tests/: {any_violations}",
        )
        self.assertEqual(
            cast_violations,
            [],
            f"Found forbidden typing.cast in tests/: {cast_violations}",
        )
        self.assertEqual(
            type_ignore_violations,
            [],
            f"Found forbidden # type: ignore comments in tests/: {type_ignore_violations}",
        )
        self.assertEqual(
            bad_filenames,
            [],
            f"Found forbidden temporal/defect test filenames in tests/: {bad_filenames}",
        )
        self.assertEqual(
            top_level_tests,
            [],
            f"Found top-level test functions outside unittest.TestCase: {top_level_tests}",
        )


class TestStatsPackageExports(unittest.TestCase):
    def test_all_symbols_exported(self) -> None:
        expected_symbols = [
            "CANONICAL_CHROMATOSOME_BP",
            "DEFAULT_MAX_BLACKLIST_GAP",
            "FRAG_MAX_LEN",
            "FRAG_MIN_LEN",
            "FRAG_NUM_BINS",
            "LN2_SQ",
            "LOG_WAVE_CLIP",
            "QUAD_NODES_16",
            "QUAD_WEIGHTS_16",
            "ContigSegmentationInput",
            "ForwardFFCalibration",
            "FragmentomicLandmarks",
            "LogitEnsembleFit",
            "MSYSexModel",
            "PoissonFFYModel",
            "SCARayClassification",
            "TwinClassification",
            "WhitenedPCAResult",
            "align_histogram",
            "assign_bins_to_prototypes",
            "build_exogenous_covariate_basis",
            "build_fragmentomic_feature_vector",
            "build_whitened_subspace_features",
            "calibrate_prototype_dispersion",
            "classify_sca_ray_4d",
            "classify_twin_pregnancy",
            "compute_autosomal_density",
            "compute_autosomal_dyadic_kappas",
            "compute_band_fisher_weights",
            "compute_band_weighted_sums",
            "compute_external_kish_loco_inflation",
            "compute_helical_periodicity",
            "compute_kish_loco_inflation",
            "compute_loco_prototype_support",
            "compute_motif_diversity_score",
            "compute_prototype_distance_variance_inflation",
            "deconvolve_fetal_maternal_densities",
            "detect_dispersion_outlier_bins",
            "estimate_branch_arm_sys_var",
            "estimate_dm_concentration_mom",
            "estimate_dyadic_inflation",
            "estimate_sample_landmarks",
            "estimate_shrunk_corr_4x4",
            "estimate_superblock_scales",
            "evaluate_band_weighted_counts",
            "evaluate_external_prototype_baseline",
            "evaluate_germline_mosaic_nb_bf",
            "evaluate_loco_prototype_baseline",
            "evaluate_poisson_msy_ffy",
            "exact_compound_poisson_log2_jensen_bias",
            "exact_poisson_log2_jensen_bias",
            "exact_poisson_log_variance",
            "fit_autosomal_motif_densities_8",
            "fit_cross_projected_pca_loadings",
            "fit_ff_fragmentomics_ensemble",
            "fit_forward_ff_calibration",
            "fit_forward_ffx_model",
            "fit_logit_linear_ensemble",
            "fit_msy_sex_mixture",
            "fit_poisson_covariate_trends",
            "fit_poisson_msy_ffy",
            "fit_prototype_graph",
            "fit_whitened_pca",
            "fuse_active_fetal_fraction_student_t4",
            "fuse_indirect_fetal_fraction",
            "half_sample_mode",
            "hsm_biweight_mode",
            "integrate_bounded_loglik_gl16",
            "interpolate_dyadic_inflation",
            "mad_scale",
            "mosaic_multiplicity_log_penalty",
            "partition_contiguous_superblocks",
            "pca_irlba_numpy",
            "predict_ff_fragmentomics",
            "predict_ff_kl_deconvolution",
            "prepare_indirect_ff_channels",
            "project_huber_pca_wave",
            "reconstruct_whitened_pca_expected",
            "segment_and_score_genome",
            "squeeze_var",
            "standardize_column",
            "trimmed_row_variances",
        ]
        self.assertEqual(stats.__all__, expected_symbols)
        for symbol in expected_symbols:
            self.assertTrue(hasattr(stats, symbol), f"Symbol {symbol} missing in stats")
        self.assertFalse(hasattr(stats, "WeightedL2Cost"))
        self.assertFalse(hasattr(stats, "encode_kmer_4"))
        self.assertFalse(hasattr(stats, "segment_contig"))
        self.assertTrue(hasattr(helpers, "WeightedL2Cost"))
        self.assertTrue(hasattr(helpers, "encode_kmer_4"))
        self.assertTrue(hasattr(helpers, "segment_contig"))

    def test_exported_constants_match_v2_spec(self) -> None:
        expected_frag_edges = (
            30,
            50,
            70,
            80,
            90,
            100,
            110,
            120,
            130,
            140,
            150,
            160,
            170,
            180,
            190,
            200,
            210,
            220,
            230,
            240,
            250,
            300,
            350,
            400,
            601,
        )
        expected_gc_edges = (0.0, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.65, 1.0)
        self.assertEqual(FRAG_BAND_EDGES, expected_frag_edges)
        self.assertEqual(len(FRAG_BAND_EDGES), 25)
        self.assertEqual(GC_QUANTILE_EDGES, expected_gc_edges)
        self.assertEqual(len(GC_QUANTILE_EDGES), 9)
        self.assertFalse(hasattr(core_mod, "ScanAlignmentResult"))
        self.assertFalse(hasattr(core_mod, "ScanQcCounts"))
        stub_path = Path(__file__).resolve().parents[1] / "src" / "ccnv" / "_core.pyi"
        stub_tree = ast.parse(stub_path.read_text(encoding="utf-8"))
        stub_all: list[str] = []
        for node in stub_tree.body:
            if (
                isinstance(node, ast.Assign)
                and any(
                    isinstance(t, ast.Name) and t.id == "__all__" for t in node.targets
                )
                and isinstance(node.value, (ast.List, ast.Tuple))
            ):
                stub_all = [
                    elt.value
                    for elt in node.value.elts
                    if isinstance(elt, ast.Constant) and isinstance(elt.value, str)
                ]
        self.assertNotIn("ScanAlignmentResult", stub_all)
        self.assertNotIn("ScanQcCounts", stub_all)

    def test_legacy_align_reference_deleted_and_prenatal_metadata_contract(
        self,
    ) -> None:
        self.assertFalse(hasattr(ff_mod, "align_reference_to_weighted_sample"))
        self.assertFalse(hasattr(pred_mod, "align_reference_to_weighted_sample"))
        self.assertNotIn("calibrate_female_chrx_cov_mean", features_mod.__all__)
        self.assertNotIn("compute_covariate_chrx_ratio", features_mod.__all__)

        meta = PrenatalModelMetadata(
            prenatal_bin_size=100_000,
            yfrac_threshold=0.005,
            ffy_slope=1.0,
            olm_weights=[0.05] * 10,
            olm_bias=0.0,
            female_chrx_ratio_mean=1.0,
            female_chrx_ratio_std=0.01,
            band_fisher_weights=[1.1] * 24,
            mu_fetal_w=1.25,
            mu_maternal_w=1.0,
        )

        d = meta.to_dict()
        bw_raw = d["band_fisher_weights"]
        if not isinstance(bw_raw, list):
            self.fail("expected list for band_fisher_weights")
        self.assertEqual(len(bw_raw), 24)
        self.assertAlmostEqual(float(meta.mu_fetal_w or 0.0), 1.25)
        self.assertAlmostEqual(float(meta.mu_maternal_w or 0.0), 1.0)

        reloaded = PrenatalModelMetadata.from_dict(d)
        if reloaded.band_fisher_weights is None:
            self.fail("expected non-None band_fisher_weights")
        self.assertEqual(len(reloaded.band_fisher_weights), 24)
        self.assertAlmostEqual(float(reloaded.mu_fetal_w or 0.0), 1.25)
        self.assertAlmostEqual(float(reloaded.mu_maternal_w or 0.0), 1.0)


if __name__ == "__main__":
    unittest.main()
