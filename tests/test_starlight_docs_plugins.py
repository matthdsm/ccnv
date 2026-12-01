"""Regression unit tests for Starlight remark/rehype plugins, Markdown validators, and API contracts."""

from __future__ import annotations

import ast
import importlib.util
import inspect
import json
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import test_api_docs_contracts as api_contracts
import test_docs_markdown as docs_md


def _find_node_binary(repo_root: Path) -> str | None:
    pixi_node = repo_root / ".pixi" / "envs" / "docs" / "bin" / "node"
    if pixi_node.is_file():
        return str(pixi_node)
    return shutil.which("node")


class TestStarlightDocsPlugins(unittest.TestCase):
    repo_root: Path

    @classmethod
    def setUpClass(cls) -> None:
        cls.repo_root = Path(__file__).resolve().parent.parent

    def _new_md_suite(self, root: Path) -> docs_md.TestDocsMarkdown:
        suite = docs_md.TestDocsMarkdown("test_links_and_urls")
        suite.repo_root = root
        suite.starlight_md_files = []
        suite.github_md_files = []
        suite.tracked_md_files = []
        return suite

    def _new_api_suite(self, root: Path) -> api_contracts.TestApiDocsContracts:
        suite = api_contracts.TestApiDocsContracts(
            "test_public_api_docstrings_and_core_stub_sync"
        )
        suite.repo_root = root
        return suite

    def test_unbraced_superscript_scoped_to_math_only(self) -> None:
        """Verify prose tokens like x^* pass while math spans $x^*$ and \\(x^*\\) fail."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            prose_md = root / "prose.md"
            prose_md.write_text(
                "Plain prose token x^* and tag v1-2.\n", encoding="utf-8"
            )
            math_dollar_md = root / "dollar.md"
            math_dollar_md.write_text("Inline math $x^*$ fails.\n", encoding="utf-8")
            math_paren_md = root / "paren.md"
            math_paren_md.write_text(
                "Arithmatex \\(x^\\top\\) fails.\n", encoding="utf-8"
            )

            suite = self._new_md_suite(root)
            suite.tracked_md_files = [prose_md]
            suite.test_shared_latex_syntax_and_balance()

            suite.tracked_md_files = [math_dollar_md]
            with self.assertRaises(AssertionError):
                suite.test_shared_latex_syntax_and_balance()

            suite.tracked_md_files = [math_paren_md]
            with self.assertRaises(AssertionError):
                suite.test_shared_latex_syntax_and_balance()

    def test_links_allow_titles_queries_footnotes_and_reference_definitions(
        self,
    ) -> None:
        """Verify titles, queries, nested index routes, footnotes, and reference definitions resolve cleanly."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            sl_dir = root / "docs" / "src" / "content" / "docs"
            (sl_dir / "guides").mkdir(parents=True)
            (sl_dir / "cli.md").write_text("---\ntitle: CLI\n---\n", encoding="utf-8")
            (sl_dir / "guides" / "index.md").write_text(
                "---\ntitle: Guides\n---\n", encoding="utf-8"
            )
            page = sl_dir / "index.md"
            page.write_text(
                "---\ntitle: Home\n---\n\n"
                '[CLI](cli.md "CLI reference")\n'
                "[Paren](cli.md (CLI reference))\n"
                "[Full](cli.md?view=full#predict)\n"
                "[Route](/ccnv/cli/?view=full#part#detail)\n"
                "[NestedIndex](/ccnv/guides/)\n"
                "[Ref][cli-ref][^1]\n\n"
                '[cli-ref]: ./cli.md?tab=1#predict "Reference title"\n'
                "[^1]: Straver et al., 2014.\n",
                encoding="utf-8",
            )

            suite = self._new_md_suite(root)
            suite.starlight_md_files = [
                page,
                sl_dir / "cli.md",
                sl_dir / "guides" / "index.md",
            ]
            suite.tracked_md_files = list(suite.starlight_md_files)
            suite.test_links_and_urls()

            broken = sl_dir / "broken.md"
            broken.write_text(
                '---\ntitle: Broken\n---\n\n[Missing](missing.md "Missing doc")\n',
                encoding="utf-8",
            )
            suite.starlight_md_files = [broken]
            suite.tracked_md_files = [broken]
            with self.assertRaises(AssertionError):
                suite.test_links_and_urls()

    def test_starlight_headings_allow_inline_code_dollars_and_nested_slugs(
        self,
    ) -> None:
        """Verify heading inline code `$HOME` and registered nested/index slugs pass while heading math fails."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            docs_dir = root / "docs"
            sl_dir = docs_dir / "src" / "content" / "docs"
            (sl_dir / "guides").mkdir(parents=True)
            (docs_dir / "src" / "rehype-accessible-mermaid.mjs").write_text(
                "export function rehypeAccessibleMermaid() {}\n", encoding="utf-8"
            )
            (docs_dir / "src" / "remark-internal-md-links.mjs").write_text(
                "export function remarkInternalMdLinks() {}\n", encoding="utf-8"
            )
            extra_stems = [f"extra_{idx}" for idx in range(3)]
            files = [sl_dir / f"{stem}.md" for stem in extra_stems]
            for extra in files:
                extra.write_text("---\ntitle: Extra\n---\n\nText.\n", encoding="utf-8")

            sidebar_items = ", ".join(
                f'{{ slug: "{s}" }}'
                for s in ["", "guides", "guides/usage", *extra_stems]
            )
            (docs_dir / "astro.config.mjs").write_text(
                f"export default {{ remarkInternalMdLinks: true, rehypeAccessibleMermaid: true, sidebar: [{sidebar_items}] }};\n",
                encoding="utf-8",
            )

            idx_md = sl_dir / "index.md"
            idx_md.write_text(
                "---\ntitle: Overview\n---\n\n## Shell Variables (`$HOME`)\n\nBody.\n",
                encoding="utf-8",
            )
            guides_idx_md = sl_dir / "guides" / "index.md"
            guides_idx_md.write_text(
                "---\ntitle: Guides\n---\n\nBody.\n", encoding="utf-8"
            )
            nested_md = sl_dir / "guides" / "usage.md"
            nested_md.write_text(
                "---\ntitle: Usage\n---\n\n## Nested Guide\n\nBody.\n",
                encoding="utf-8",
            )

            suite = self._new_md_suite(root)
            suite.starlight_md_files = [idx_md, guides_idx_md, nested_md, *files]
            suite.test_starlight_docs_rendering()

            unreg_md = sl_dir / "guides" / "unregistered.md"
            unreg_md.write_text(
                "---\ntitle: Unregistered\n---\n\nBody.\n", encoding="utf-8"
            )
            suite.starlight_md_files = [
                idx_md,
                guides_idx_md,
                nested_md,
                unreg_md,
                *files,
            ]
            with self.assertRaises(AssertionError):
                suite.test_starlight_docs_rendering()
            unreg_md.unlink()

            idx_md.write_text(
                "---\ntitle: Overview\n---\n\n## Ratio ($x$)\n\nBody.\n",
                encoding="utf-8",
            )
            suite.starlight_md_files = [idx_md, guides_idx_md, nested_md, *files]
            with self.assertRaises(AssertionError):
                suite.test_starlight_docs_rendering()

    def test_param_tokens_enforce_default_presence_parity(self) -> None:
        """Verify _param_tokens and _runtime_param_tokens distinguish required vs optional parameters."""

        def sample_runtime(
            signal: object,
            penalty: float,
            min_size: int = 2,
            jump: int = 1,
            *,
            strict: bool = True,
            label: str,
        ) -> list[int]:
            _ = (signal, penalty, min_size, jump, strict, label)
            return []

        matching_stub = ast.parse(
            "def sample_runtime(signal, penalty, min_size=2, jump=1, *, strict=True, label): ...\n"
        ).body[0]
        drifted_stub = ast.parse(
            "def sample_runtime(signal, penalty, min_size, jump=1, *, strict=True, label): ...\n"
        ).body[0]
        drifted_kw_stub = ast.parse(
            "def sample_runtime(signal, penalty, min_size=2, jump=1, *, strict, label): ...\n"
        ).body[0]
        if (
            not isinstance(matching_stub, ast.FunctionDef)
            or not isinstance(drifted_stub, ast.FunctionDef)
            or not isinstance(drifted_kw_stub, ast.FunctionDef)
        ):
            self.fail("Expected ast.FunctionDef nodes")

        rt_toks = api_contracts._runtime_param_tokens(inspect.signature(sample_runtime))
        self.assertEqual(api_contracts._param_tokens(matching_stub), rt_toks)
        self.assertNotEqual(api_contracts._param_tokens(drifted_stub), rt_toks)
        self.assertNotEqual(api_contracts._param_tokens(drifted_kw_stub), rt_toks)

    def test_public_class_method_property_and_double_backtick_docstrings(self) -> None:
        """Verify public method/property docstrings and multi-backtick code masking in hazard checks."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            pkg = root / "src" / "ccnv"
            pkg.mkdir(parents=True)
            real_stub = (self.repo_root / "src" / "ccnv" / "_core.pyi").read_text(
                encoding="utf-8"
            )
            (pkg / "_core.pyi").write_text(real_stub, encoding="utf-8")
            mod_file = pkg / "sample_mod.py"
            mod_file.write_text(
                '"""Module docstring."""\n\n'
                "class PublicBox:\n"
                '    """Documented class."""\n\n'
                "    def missing_method(self) -> int:\n"
                "        return 1\n",
                encoding="utf-8",
            )

            suite = self._new_api_suite(root)
            with self.assertRaisesRegex(AssertionError, "PublicBox.missing_method"):
                suite.test_public_api_docstrings_and_core_stub_sync()

            mod_file.write_text(
                '"""Module docstring."""\n\n'
                "class PublicBox:\n"
                '    """Documented class."""\n\n'
                "    @property\n"
                "    def missing_prop(self) -> int:\n"
                "        return 1\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(AssertionError, "PublicBox.missing_prop"):
                suite.test_public_api_docstrings_and_core_stub_sync()

            mod_file.write_text(
                '"""Module docstring."""\n\n'
                "class PublicBox:\n"
                '    """Write <prefix>_qc.json output."""\n',
                encoding="utf-8",
            )
            with self.assertRaisesRegex(AssertionError, "PublicBox"):
                suite.test_public_api_docstrings_and_core_stub_sync()

            mod_file.write_text(
                '"""Module docstring."""\n\n'
                "class PublicBox:\n"
                '    """Write ``<prefix>_qc.json`` and ``$HOME`` output."""\n\n'
                "    @property\n"
                "    def documented_prop(self) -> int:\n"
                '        """Documented property."""\n'
                "        return 1\n\n"
                "    def _private_helper(self) -> int:\n"
                "        return 2\n",
                encoding="utf-8",
            )
            suite.test_public_api_docstrings_and_core_stub_sync()

    def test_bump_schema_updates_pyi_docstrings(self) -> None:
        """Verify bump_schema rewrites Schema version references inside .pyi type stubs."""
        bump_path = self.repo_root / "scripts" / "bump.py"
        spec = importlib.util.spec_from_file_location("ccnv_bump_test", bump_path)
        if spec is None or spec.loader is None:
            self.fail("Unable to load scripts/bump.py")
        bump_mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = bump_mod
        try:
            spec.loader.exec_module(bump_mod)
        finally:
            sys.modules.pop(spec.name, None)

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            meta_dir = root / "src" / "ccnv" / "models"
            meta_dir.mkdir(parents=True)
            (meta_dir / "metadata.py").write_text(
                'SCHEMA_VERSION: Final[str] = "2.0.0"\n'
                'SUPPORTED_SCHEMA_VERSIONS: Final[frozenset[str]] = frozenset({"2.0.0"})\n',
                encoding="utf-8",
            )
            stub = root / "src" / "ccnv" / "_core.pyi"
            stub.write_text(
                '"""Type stubs for Schema v2.0.0 binary helpers."""\n',
                encoding="utf-8",
            )
            bump_mod.bump_schema(root, "3.0.0")
            self.assertIn("Schema v3.0.0", stub.read_text(encoding="utf-8"))

    def test_remark_and_rehype_plugins_via_node(self) -> None:
        """Execute remarkInternalMdLinks and rehypeAccessibleMermaid in Node across flat and nested trees."""
        node_bin = _find_node_binary(self.repo_root)
        if node_bin is None or not (self.repo_root / "docs" / "node_modules").is_dir():
            self.skipTest("Node.js and docs/node_modules required for JS plugin test")

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_docs = Path(tmpdir) / "docs"
            (tmp_docs / "guides").mkdir(parents=True)
            for rel in (
                "index.md",
                "cli.md",
                "guides/index.md",
                "guides/usage.md",
                "guides/other.md",
            ):
                (tmp_docs / rel).write_text("---\ntitle: T\n---\n", encoding="utf-8")
            (Path(tmpdir) / "outside.md").write_text("# Outside\n", encoding="utf-8")

            script = f"""
import {{ remarkInternalMdLinks }} from "./src/remark-internal-md-links.mjs";
import {{ rehypeAccessibleMermaid }} from "./src/rehype-accessible-mermaid.mjs";

const docsRoot = {json.dumps(str(tmp_docs))};
const plugin = remarkInternalMdLinks({{ docsRoot }});

const rootTree = {{
  type: "root",
  children: [
    {{ type: "link", url: "cli.md#predict", children: [] }},
    {{ type: "link", url: "cli.md#part#detail", children: [] }},
    {{ type: "link", url: "./cli.md?view=full#predict", children: [] }},
    {{ type: "definition", identifier: "cli", url: "cli.md?mode=1#opts" }},
    {{ type: "link", url: "index.md?x=1#top", children: [] }},
    {{ type: "link", url: "guides/index.md#intro", children: [] }},
    {{ type: "link", url: "unknown.md#sec", children: [] }},
  ],
}};
plugin(rootTree, {{ path: docsRoot + "/index.md" }});

const nestedTree = {{
  type: "root",
  children: [
    {{ type: "link", url: "../cli.md#predict", children: [] }},
    {{ type: "link", url: "other.md?v=2#sec", children: [] }},
    {{ type: "link", url: "./index.md", children: [] }},
    {{ type: "link", url: "../../outside.md", children: [] }},
  ],
}};
plugin(nestedTree, {{ path: docsRoot + "/guides/usage.md" }});

const hastTree = {{
  type: "root",
  children: [
    {{ type: "raw", value: '<pre class="mermaid">flowchart LR\\nA-->B</pre>' }},
    {{
      type: "element",
      tagName: "h2",
      properties: {{}},
      children: [{{ type: "text", value: "1.2 Pipeline Call DAG" }}],
    }},
    {{ type: "raw", value: '<pre class="mermaid">flowchart LR\\nC-->D</pre>' }},
    {{ type: "raw", value: '<pre class="mermaid">flowchart TB\\nE-->F</pre>' }},
  ],
}};
rehypeAccessibleMermaid()(hastTree);

console.log(JSON.stringify({{
  rootUrls: rootTree.children.map(n => n.url),
  nestedUrls: nestedTree.children.map(n => n.url),
  raw0: hastTree.children[0].value,
  raw2: hastTree.children[2].value,
  raw3: hastTree.children[3].value,
}}));
"""
            proc = subprocess.run(
                [node_bin, "--input-type=module", "-e", script],
                cwd=self.repo_root / "docs",
                capture_output=True,
                text=True,
                check=True,
            )
            payload = json.loads(proc.stdout.strip())
            self.assertEqual(
                payload["rootUrls"],
                [
                    "/ccnv/cli/#predict",
                    "/ccnv/cli/#part#detail",
                    "/ccnv/cli/?view=full#predict",
                    "/ccnv/cli/?mode=1#opts",
                    "/ccnv/?x=1#top",
                    "/ccnv/guides/#intro",
                    "unknown.md#sec",
                ],
            )
            self.assertEqual(
                payload["nestedUrls"],
                [
                    "/ccnv/cli/#predict",
                    "/ccnv/guides/other/?v=2#sec",
                    "/ccnv/guides/",
                    "../../outside.md",
                ],
            )
            self.assertIn(
                'tabindex="0" role="region" aria-label="Mermaid diagram 1"',
                payload["raw0"],
            )
            self.assertIn(
                'tabindex="0" role="region" aria-label="Mermaid diagram: 1.2 Pipeline Call DAG"',
                payload["raw2"],
            )
            self.assertIn(
                'tabindex="0" role="region" aria-label="Mermaid diagram: 1.2 Pipeline Call DAG (2)"',
                payload["raw3"],
            )

    def test_starlight_config_and_built_dist_contracts(self) -> None:
        """Verify Starlight LLM, OG card, link-validator, and built dist output contracts."""
        pkg = json.loads(
            (self.repo_root / "docs" / "package.json").read_text(encoding="utf-8")
        )
        deps = pkg.get("dependencies", {})
        for required_dep in (
            "astro-og-canvas",
            "sharp",
            "starlight-links-validator",
            "starlight-llms-txt",
            "starlight-pydocs",
        ):
            self.assertIn(required_dep, deps)
        self.assertNotIn("starlight-page-actions", deps)

        astro_cfg = (self.repo_root / "docs" / "astro.config.mjs").read_text(
            encoding="utf-8"
        )
        for required_token in (
            "starlightLinksValidator(",
            "starlightLlmsTxt(",
            "rawContent: true",
            'Head: "./src/components/Head.astro"',
            "https://matthdsm.github.io/ccnv/api/ccnv/llms.txt",
            "https://numpy.org/doc/stable/objects.inv",
            "https://docs.scipy.org/doc/scipy/objects.inv",
            "https://arrow.apache.org/docs/objects.inv",
            "https://docs.pola.rs/api/python/stable/objects.inv",
            "collapsed: true",
        ):
            self.assertIn(required_token, astro_cfg)
        self.assertNotIn("starlightPageActions", astro_cfg)

        self.assertFalse((self.repo_root / "docs" / "src" / "og-pages.ts").exists())
        self.assertTrue(
            (self.repo_root / "docs" / "src" / "pages" / "[...slug].md.ts").is_file()
        )
        self.assertTrue(
            (
                self.repo_root / "docs" / "src" / "pages" / "og" / "[...route].png.ts"
            ).is_file()
        )
        self.assertTrue(
            (self.repo_root / "docs" / "src" / "components" / "Head.astro").is_file()
        )

        dist = self.repo_root / "docs" / "dist"
        if not (dist / "index.html").is_file():
            return

        llms_txt = (dist / "llms.txt").read_text(encoding="utf-8")
        llms_small = (dist / "llms-small.txt").read_text(encoding="utf-8")
        llms_full = (dist / "llms-full.txt").read_text(encoding="utf-8")
        api_llms = (dist / "api" / "ccnv" / "llms.txt").read_text(encoding="utf-8")
        self.assertIn("https://matthdsm.github.io/ccnv/api/ccnv/llms.txt", llms_txt)
        self.assertGreater(len(api_llms), 1000)
        self.assertLess(len(llms_small), len(llms_full))
        self.assertIn(r"\frac{", llms_full)
        self.assertIn("```mermaid\n", llms_full)
        self.assertNotIn("[Section titled", llms_full)

        index_md = (dist / "index.md").read_text(encoding="utf-8")
        self.assertTrue(index_md.startswith("# ccnv\n"))

        html_files = sorted(dist.rglob("*.html"))
        self.assertGreaterEqual(len(html_files), 56)
        for html_path in html_files:
            rel = html_path.relative_to(dist)
            html = html_path.read_text(encoding="utf-8")
            og_urls = re.findall(r'<meta property="og:image" content="([^"]+)"', html)
            self.assertEqual(len(og_urls), 1, f"{rel} missing unique og:image")
            og_rel = og_urls[0].removeprefix("https://matthdsm.github.io/ccnv/")
            og_file = dist / og_rel
            self.assertTrue(og_file.is_file(), f"{rel} -> missing {og_rel}")
            self.assertEqual(og_file.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")

            alt_hrefs = re.findall(
                r'<link rel="alternate" type="text/markdown" href="([^"]+)"', html
            )
            if rel.as_posix() == "404.html":
                self.assertEqual(alt_hrefs, [])
            else:
                self.assertEqual(
                    len(alt_hrefs), 1, f"{rel} must emit exactly 1 markdown alternate"
                )
                md_file = dist / alt_hrefs[0].removeprefix("/ccnv/")
                self.assertTrue(md_file.is_file(), f"{rel} -> missing {alt_hrefs[0]}")
