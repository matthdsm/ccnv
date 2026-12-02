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

    def test_starlight_code_tabs_directive_validation(self) -> None:
        """Verify :::code-tabs directives with attributes pass while prose inside code-tabs or unknown directives fail."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            docs_dir = root / "docs"
            sl_dir = docs_dir / "src" / "content" / "docs"
            sl_dir.mkdir(parents=True)
            (docs_dir / "src" / "rehype-accessible-mermaid.mjs").write_text(
                "export function rehypeAccessibleMermaid() {}\n", encoding="utf-8"
            )
            (docs_dir / "src" / "remark-internal-md-links.mjs").write_text(
                "export function remarkInternalMdLinks() {}\n", encoding="utf-8"
            )
            extra_stems = [f"extra_{idx}" for idx in range(5)]
            extra_files = [sl_dir / f"{stem}.md" for stem in extra_stems]
            for extra in extra_files:
                extra.write_text("---\ntitle: Extra\n---\n\nText.\n", encoding="utf-8")
            sidebar = ", ".join(f'{{ slug: "{s}" }}' for s in ["", *extra_stems])
            (docs_dir / "astro.config.mjs").write_text(
                f"export default {{ remarkInternalMdLinks: true, rehypeAccessibleMermaid: true, sidebar: [{sidebar}] }};\n",
                encoding="utf-8",
            )
            idx_md = sl_dir / "index.md"
            idx_md.write_text(
                "---\ntitle: Overview\n---\n\n"
                ':::code-tabs{sync="install"}\n'
                '```console label="PyPI"\n$ pip install ccnv\n```\n'
                '```console label="Bioconda"\n$ conda install ccnv\n```\n'
                ":::\n",
                encoding="utf-8",
            )
            suite = self._new_md_suite(root)
            suite.starlight_md_files = [idx_md, *extra_files]
            suite.test_starlight_docs_rendering()

            idx_md.write_text(
                "---\ntitle: Overview\n---\n\n"
                ':::code-tabs{sync="install"}\n'
                "Stray paragraph inside code-tabs.\n\n"
                '```console label="PyPI"\n$ pip install ccnv\n```\n'
                ":::\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(AssertionError, "code-tabs"):
                suite.test_starlight_docs_rendering()

            idx_md.write_text(
                "---\ntitle: Overview\n---\n\n:::bogus\nUnknown directive.\n:::\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(
                AssertionError, "unsupported Starlight directive"
            ):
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
        ellipsis_stub = ast.parse(
            "def sample_runtime(signal, penalty, min_size=..., jump=1, *, strict=..., label): ...\n"
        ).body[0]
        wrong_val_stub = ast.parse(
            "def sample_runtime(signal, penalty, min_size=99, jump=1, *, strict=True, label): ...\n"
        ).body[0]
        drifted_stub = ast.parse(
            "def sample_runtime(signal, penalty, min_size, jump=1, *, strict=True, label): ...\n"
        ).body[0]
        drifted_kw_stub = ast.parse(
            "def sample_runtime(signal, penalty, min_size=2, jump=1, *, strict, label): ...\n"
        ).body[0]
        if not all(
            isinstance(n, ast.FunctionDef)
            for n in (
                matching_stub,
                ellipsis_stub,
                wrong_val_stub,
                drifted_stub,
                drifted_kw_stub,
            )
        ):
            self.fail("Expected ast.FunctionDef nodes")

        rt_toks = api_contracts._runtime_param_tokens(inspect.signature(sample_runtime))
        self.assertTrue(
            api_contracts._signatures_match(
                api_contracts._param_tokens(matching_stub), rt_toks
            )
        )
        self.assertTrue(
            api_contracts._signatures_match(
                api_contracts._param_tokens(ellipsis_stub), rt_toks
            )
        )
        self.assertFalse(
            api_contracts._signatures_match(
                api_contracts._param_tokens(wrong_val_stub), rt_toks
            )
        )
        self.assertFalse(
            api_contracts._signatures_match(
                api_contracts._param_tokens(drifted_stub), rt_toks
            )
        )
        self.assertFalse(
            api_contracts._signatures_match(
                api_contracts._param_tokens(drifted_kw_stub), rt_toks
            )
        )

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
            old_ver = "1.9.0"
            new_ver = "3.1.0"
            meta_dir = root / "src" / "ccnv" / "models"
            meta_dir.mkdir(parents=True)
            (meta_dir / "metadata.py").write_text(
                f'SCHEMA_VERSION: Final[str] = "{old_ver}"\n'
                f'SUPPORTED_SCHEMA_VERSIONS: Final[frozenset[str]] = frozenset({{"{old_ver}"}})\n',
                encoding="utf-8",
            )
            stub = root / "src" / "ccnv" / "_core.pyi"
            stub.write_text(
                f'"""Type stubs for Schema v{old_ver} binary helpers."""\n',
                encoding="utf-8",
            )
            kept_doc = (
                root
                / "docs"
                / "src"
                / "content"
                / "docs"
                / "guides"
                / "dist"
                / "index.md"
            )
            kept_doc.parent.mkdir(parents=True)
            kept_doc.write_text(f"Schema version `{old_ver}`.\n", encoding="utf-8")
            pruned_doc = root / "docs" / "dist" / "generated.md"
            pruned_doc.parent.mkdir(parents=True)
            pruned_doc.write_text(f"Schema version `{old_ver}`.\n", encoding="utf-8")

            bump_mod.bump_schema(root, new_ver)
            self.assertIn(f"Schema v{new_ver}", stub.read_text(encoding="utf-8"))
            self.assertIn(
                f"Schema version `{new_ver}`", kept_doc.read_text(encoding="utf-8")
            )
            self.assertIn(
                f"Schema version `{old_ver}`", pruned_doc.read_text(encoding="utf-8")
            )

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
            (tmp_docs / "guides" / "custom.md").write_text(
                "---\ntitle: Custom\nslug: guides/getting-started\n---\n",
                encoding="utf-8",
            )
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
    {{ type: "link", url: "guides/custom.md#setup", children: [] }},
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
      children: [{{ type: "text", value: "Flow" }}],
    }},
    {{ type: "raw", value: '<pre class="mermaid">flowchart LR\\nC-->D</pre>' }},
    {{ type: "raw", value: '<pre class="mermaid">flowchart TB\\nE-->F</pre>' }},
    {{
      type: "element",
      tagName: "h2",
      properties: {{}},
      children: [{{ type: "text", value: "Flow (2)" }}],
    }},
    {{ type: "raw", value: '<pre class="mermaid">flowchart TB\\nG-->H</pre>' }},
    {{
      type: "element",
      tagName: "h2",
      properties: {{}},
      children: [{{ type: "text", value: "Literal $$ Heading" }}],
    }},
    {{ type: "raw", value: '<pre class="mermaid">flowchart TB\\nI-->J</pre>' }},
  ],
}};
rehypeAccessibleMermaid()(hastTree);

console.log(JSON.stringify({{
  rootUrls: rootTree.children.map(n => n.url),
  nestedUrls: nestedTree.children.map(n => n.url),
  raw0: hastTree.children[0].value,
  raw2: hastTree.children[2].value,
  raw3: hastTree.children[3].value,
  raw5: hastTree.children[5].value,
  raw7: hastTree.children[7].value,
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
                    "/ccnv/guides/getting-started/#setup",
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
                'tabindex="0" role="region" aria-label="Mermaid diagram: Flow"',
                payload["raw2"],
            )
            self.assertIn(
                'tabindex="0" role="region" aria-label="Mermaid diagram: Flow (2)"',
                payload["raw3"],
            )
            self.assertIn(
                'tabindex="0" role="region" aria-label="Mermaid diagram: Flow (2) (2)"',
                payload["raw5"],
            )
            self.assertIn(
                'tabindex="0" role="region" aria-label="Mermaid diagram: Literal $$ Heading"',
                payload["raw7"],
            )

    def test_tilde_fences_nested_parens_frontmatter_slug_and_published_links(
        self,
    ) -> None:
        """Verify tilde fences, nested-paren destinations, frontmatter slugs, and Starlight relative link bounds."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / "README.md").write_text("# Root Readme\n", encoding="utf-8")
            docs_dir = root / "docs"
            sl_dir = docs_dir / "src" / "content" / "docs"
            (sl_dir / "guides").mkdir(parents=True)
            (docs_dir / "src" / "rehype-accessible-mermaid.mjs").write_text(
                "export function rehypeAccessibleMermaid() {}\n", encoding="utf-8"
            )
            (docs_dir / "src" / "remark-internal-md-links.mjs").write_text(
                "export function remarkInternalMdLinks() {}\n", encoding="utf-8"
            )
            extra_stems = ["extra_2", "extra_3", "extra_4"]
            extra_files = [sl_dir / f"{s}.md" for s in extra_stems]
            for extra_md in extra_files:
                extra_md.write_text(
                    "---\ntitle: Extra\n---\n\nBody.\n", encoding="utf-8"
                )
            sidebar = ", ".join(
                f'{{ slug: "{s}" }}'
                for s in ["", "guides/getting-started", "extra_1", *extra_stems]
            )
            (docs_dir / "astro.config.mjs").write_text(
                f"export default {{ remarkInternalMdLinks: true, rehypeAccessibleMermaid: true, sidebar: [{sidebar}] }};\n",
                encoding="utf-8",
            )
            idx_md = sl_dir / "index.md"
            idx_md.write_text(
                "---\ntitle: Home\n---\n\n"
                "~~~markdown\n# Example H1 Inside Tilde Fence\n~~~\n\n"
                "[Custom](/ccnv/guides/getting-started/)\n"
                "[NestedParens](present(a(b)).md)\n",
                encoding="utf-8",
            )
            custom_md = sl_dir / "guides" / "usage.md"
            custom_md.write_text(
                "---\ntitle: Usage\nslug: guides/getting-started\n---\n\nBody.\n",
                encoding="utf-8",
            )
            paren_md = sl_dir / "present(a(b)).md"
            paren_md.write_text(
                "---\ntitle: Paren\nslug: extra_1\n---\n\nBody.\n", encoding="utf-8"
            )

            suite = self._new_md_suite(root)
            suite.starlight_md_files = [idx_md, custom_md, paren_md, *extra_files]
            suite.github_md_files = [root / "README.md"]
            suite.tracked_md_files = [*suite.starlight_md_files, *suite.github_md_files]
            suite.test_starlight_docs_rendering()
            suite.test_links_and_urls()

            bad_paren = sl_dir / "bad_paren.md"
            bad_paren.write_text(
                "---\ntitle: Bad\n---\n\n[Missing](missing(a(b)).md)\n",
                encoding="utf-8",
            )
            suite.starlight_md_files = [bad_paren]
            suite.tracked_md_files = [bad_paren]
            with self.assertRaises(AssertionError):
                suite.test_links_and_urls()

            escaped_rel = sl_dir / "escaped.md"
            escaped_rel.write_text(
                "---\ntitle: Escaped\n---\n\n[RootReadme](../../../../README.md)\n",
                encoding="utf-8",
            )
            suite.starlight_md_files = [escaped_rel]
            suite.tracked_md_files = [escaped_rel]
            with self.assertRaises(AssertionError):
                suite.test_links_and_urls()

            obsolete_slug = sl_dir / "obsolete.md"
            obsolete_slug.write_text(
                "---\ntitle: Obsolete\n---\n\n[Old](/ccnv/guides/usage/)\n",
                encoding="utf-8",
            )
            suite.starlight_md_files = [custom_md, obsolete_slug]
            suite.tracked_md_files = [custom_md, obsolete_slug]
            with self.assertRaises(AssertionError):
                suite.test_links_and_urls()

    def test_dag_call_graph_receiver_nested_fn_zero_step_and_cycle_guards(
        self,
    ) -> None:
        """Verify AST call-graph checks reject uncalled nested defs, receiver mismatch, 0-step edges, and cycles."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            pkg = root / "src" / "ccnv"
            pkg.mkdir(parents=True)
            (pkg / "__init__.py").write_text('"""Root."""\n', encoding="utf-8")
            (pkg / "_core.pyi").write_text('"""Stub."""\n', encoding="utf-8")
            (pkg / "left.py").write_text(
                '"""Left."""\ndef run() -> None:\n    """No-op."""\n', encoding="utf-8"
            )
            (pkg / "right.py").write_text(
                '"""Right."""\ndef run() -> None:\n    """No-op."""\n',
                encoding="utf-8",
            )
            (pkg / "flow.py").write_text(
                '"""Flow."""\n'
                "from ccnv import right\n\n"
                "def target() -> None:\n"
                '    """Target."""\n\n'
                "def start_uncalled() -> None:\n"
                '    """Defines uncalled local helper."""\n'
                "    def local_helper() -> None:\n"
                "        target()\n"
                "    right.run()\n\n"
                "def start_called() -> None:\n"
                '    """Calls local helper."""\n'
                "    def local_helper() -> None:\n"
                "        target()\n"
                "    local_helper()\n\n"
                "def ping() -> None:\n"
                '    """Ping."""\n'
                "    pong()\n\n"
                "def pong() -> None:\n"
                '    """Pong."""\n'
                "    ping()\n",
                encoding="utf-8",
            )
            arch_dir = root / "docs" / "src" / "content" / "docs"
            arch_dir.mkdir(parents=True)
            arch_path = arch_dir / "architecture.md"

            def write_arch(dag_12: str, tier_extra: str = "") -> None:
                arch_path.write_text(
                    "---\ntitle: Arch\n---\n\n"
                    "### 1.1 Tier\n\n"
                    f'```mermaid\nflowchart TB\n    A["ccnv.flow"] --> B["ccnv.right"]\n{tier_extra}```\n\n'
                    f"### 1.2 E2E\n\n```mermaid\nflowchart LR\n{dag_12}```\n\n"
                    '### 1.3 Ext\n\n```mermaid\nflowchart LR\n    S["flow.start_called"] --> T["flow.target"]\n```\n\n'
                    '### 1.4 Ref\n\n```mermaid\nflowchart LR\n    P["flow.ping"] --> Q["flow.pong"]\n```\n\n'
                    '### 1.5 Prd\n\n```mermaid\nflowchart LR\n    U["flow.start_uncalled"] --> R["right.run"]\n```\n',
                    encoding="utf-8",
                )

            suite = self._new_api_suite(root)
            write_arch('    S["flow.start_called"] --> T["flow.target"]\n')
            suite.test_api_doc_mermaid_dags_match_codebase_call_graph()

            write_arch('    S["flow.start_uncalled"] --> T["flow.target"]\n')
            with self.assertRaisesRegex(AssertionError, "no path in codebase AST"):
                suite.test_api_doc_mermaid_dags_match_codebase_call_graph()

            write_arch('    S["flow.start_uncalled"] --> L["left.run"]\n')
            with self.assertRaisesRegex(AssertionError, "no path in codebase AST"):
                suite.test_api_doc_mermaid_dags_match_codebase_call_graph()

            write_arch('    S["run"] --> L["left.run"]\n')
            with self.assertRaisesRegex(AssertionError, "no path in codebase AST"):
                suite.test_api_doc_mermaid_dags_match_codebase_call_graph()

            write_arch('    P["flow.ping"] --> Q["flow.pong"]\n    Q --> P\n')
            with self.assertRaisesRegex(AssertionError, "directed cycle"):
                suite.test_api_doc_mermaid_dags_match_codebase_call_graph()

            write_arch(
                '    S["flow.start_called"] --> T["flow.target"]\n',
                tier_extra="    A --> GHOST\n",
            )
            with self.assertRaisesRegex(AssertionError, "undeclared node"):
                suite.test_api_doc_mermaid_dags_match_codebase_call_graph()

    def test_starlight_config_and_built_dist_contracts(self) -> None:
        """Verify Starlight LLM, OG card, link-validator, and built dist output contracts."""
        pkg = json.loads(
            (self.repo_root / "docs" / "package.json").read_text(encoding="utf-8")
        )
        deps = pkg.get("dependencies", {})
        for required_dep in (
            "astro-og-canvas",
            "sharp",
            "starlight-codeblocks",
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
            "codeblocks(",
            "linksValidatorExclude",
            ".scb-deco",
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
        self.assertLess(
            astro_cfg.index("codeblocks("),
            astro_cfg.index("starlightPydocs("),
            "codeblocks() must be registered before starlightPydocs()",
        )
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
        self.assertNotIn("scb-deco", llms_full)
        self.assertNotIn("Copy commands", llms_full)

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

    def test_mermaid_fit_to_screen_and_lightbox_contract(self) -> None:
        """Verify Mermaid diagrams fit the container without horizontal scroll and load the fullscreen lightbox."""
        astro_cfg = (self.repo_root / "docs" / "astro.config.mjs").read_text(
            encoding="utf-8"
        )
        self.assertIn("useMaxWidth: true", astro_cfg)
        self.assertNotIn("useMaxWidth: false", astro_cfg)

        css = (self.repo_root / "docs" / "src" / "styles" / "custom.css").read_text(
            encoding="utf-8"
        )
        mermaid_rule = re.search(
            r"\.sl-markdown-content\s+pre\.mermaid\s*\{([^}]+)\}", css
        )
        self.assertIsNotNone(mermaid_rule)
        assert mermaid_rule is not None
        self.assertNotIn("overflow-x: auto", mermaid_rule.group(1))

        svg_rule = re.search(
            r"\.sl-markdown-content\s+pre\.mermaid\s+svg\s*\{([^}]+)\}", css
        )
        self.assertIsNotNone(svg_rule)
        assert svg_rule is not None
        self.assertIn("max-width: 100%", svg_rule.group(1))
        self.assertNotIn("max-width: none", svg_rule.group(1))
        self.assertIn(".mermaid-lightbox", css)

        lightbox_script = (
            self.repo_root / "docs" / "src" / "scripts" / "mermaid-lightbox.ts"
        )
        self.assertTrue(lightbox_script.is_file())
        lightbox_src = lightbox_script.read_text(encoding="utf-8")
        self.assertNotIn('removeAttribute("id")', lightbox_src)
        self.assertIn("rewriteClonedSvgIds", lightbox_src)
        self.assertIn('querySelectorAll("style")', lightbox_src)
        head_astro = (
            self.repo_root / "docs" / "src" / "components" / "Head.astro"
        ).read_text(encoding="utf-8")
        self.assertIn("mermaid-lightbox.ts", head_astro)

    def test_outputs_section_consolidates_outputs_and_multiqc_note(self) -> None:
        """Verify Outputs is the sole home for output specs/visualization and documents MultiQC compatibility."""
        astro_cfg = (self.repo_root / "docs" / "astro.config.mjs").read_text(
            encoding="utf-8"
        )
        for required_slug in (
            'slug: "outputs"',
            'slug: "outputs/qc-reports"',
            'slug: "outputs/visualization"',
        ):
            self.assertIn(required_slug, astro_cfg)
        self.assertNotIn('slug: "visualization"', astro_cfg)

        docs_root = self.repo_root / "docs" / "src" / "content" / "docs"
        self.assertFalse((docs_root / "visualization.md").exists())
        for non_output_page in ("cli.md", "pipeline.md"):
            page_txt = (docs_root / non_output_page).read_text(encoding="utf-8")
            self.assertNotIn(
                "```json title=",
                page_txt,
                f"Duplicated JSON output schema found in {non_output_page}",
            )

        qc_doc = (docs_root / "outputs" / "qc-reports.md").read_text(encoding="utf-8")
        self.assertIn("MultiQC", qc_doc)
        for schema_title in (
            'title="run_provenance.json"',
            'title="<prefix>.ccnv.extract_qc.json"',
            'title="<prefix>.ccnv.reference_qc.json"',
            'title="<prefix>.ccnv.predict_qc.json"',
        ):
            self.assertIn(schema_title, qc_doc)

    def test_nf_metro_diagrams_contract(self) -> None:
        """Verify nf-metro docs integration, .mmd source coverage, README static SVG, and built animated SVGs."""
        pyproject = (self.repo_root / "pyproject.toml").read_text(encoding="utf-8")
        self.assertIn("nf-metro", pyproject)
        self.assertIn("docs-diagrams =", pyproject)
        self.assertIn('depends-on = ["docs-install", "docs-diagrams"]', pyproject)

        gitignore = (self.repo_root / ".gitignore").read_text(encoding="utf-8")
        self.assertIn("docs/public/diagrams/", gitignore)

        render_script = self.repo_root / "scripts" / "render_metro_diagrams.py"
        self.assertTrue(render_script.is_file())

        diagrams_dir = self.repo_root / "docs" / "src" / "diagrams"
        mmd_stems = {p.stem for p in diagrams_dir.glob("*.mmd")}
        self.assertIn("readme-pipeline", mmd_stems)
        site_mmd_stems = mmd_stems - {"readme-pipeline"}
        self.assertEqual(len(site_mmd_stems), 10)

        readme_svg = self.repo_root / "docs" / "assets" / "readme-pipeline.svg"
        self.assertTrue(readme_svg.is_file())
        readme_svg_text = readme_svg.read_text(encoding="utf-8")
        self.assertIn("<svg", readme_svg_text)
        self.assertIn("@keyframes", readme_svg_text)
        self.assertIn("prefers-color-scheme: dark", readme_svg_text)
        readme_md = (self.repo_root / "README.md").read_text(encoding="utf-8")
        self.assertIn("docs/assets/readme-pipeline.svg", readme_md)

        docs_root = self.repo_root / "docs" / "src" / "content" / "docs"
        referenced_stems: set[str] = set()
        for md_path in sorted(docs_root.rglob("*.md")):
            text = md_path.read_text(encoding="utf-8")
            for match in re.finditer(r"/ccnv/diagrams/([A-Za-z0-9_-]+)\.svg", text):
                referenced_stems.add(match.group(1))
        self.assertEqual(
            referenced_stems,
            site_mmd_stems,
            "Every non-README .mmd source must be referenced once+ by Starlight docs with no orphans",
        )

        css = (self.repo_root / "docs" / "src" / "styles" / "custom.css").read_text(
            encoding="utf-8"
        )
        self.assertIn('img[src*="/diagrams/"]', css)
        self.assertIn("color-scheme: light", css)
        self.assertIn("color-scheme: dark", css)
        lightbox_src = (
            self.repo_root / "docs" / "src" / "scripts" / "mermaid-lightbox.ts"
        ).read_text(encoding="utf-8")
        self.assertIn("METRO_IMG_SELECTOR", lightbox_src)
        self.assertIn("openMetroImage", lightbox_src)

        dist_diagrams = self.repo_root / "docs" / "dist" / "diagrams"
        if not (self.repo_root / "docs" / "dist" / "index.html").is_file():
            return
        for stem in sorted(referenced_stems):
            svg_path = dist_diagrams / f"{stem}.svg"
            self.assertTrue(svg_path.is_file(), f"Missing built diagram {svg_path}")
            svg_text = svg_path.read_text(encoding="utf-8")
            self.assertIn("<svg", svg_text)
            self.assertIn("@keyframes", svg_text)
            self.assertIn("prefers-color-scheme: dark", svg_text)
