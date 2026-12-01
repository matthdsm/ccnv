import ast
import inspect
import itertools
import re
import tempfile
import unittest
from pathlib import Path

import yaml

import ccnv._core as core_mod

_SKIPPED_TIER_TOKENS: frozenset[str] = frozenset(
    {"Typer commands", "lazy aliases", "Rust PyO3: noodles + bigtools"}
)
_LAZY_ROOT_ALIASES: dict[str, str] = {
    "run_extract": "extract.run",
    "run_reference": "reference.run",
    "run_reference_qc": "ref_qc.run_reference_qc",
    "run_predict": "predict.run",
}
_STARLIGHT_ADMONITION_TYPES: frozenset[str] = frozenset(
    {"note", "tip", "caution", "danger"}
)


def _is_overload(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    for dec in fn.decorator_list:
        if isinstance(dec, ast.Name) and dec.id == "overload":
            return True
        if isinstance(dec, ast.Attribute) and dec.attr == "overload":
            return True
    return False


def _param_tokens(
    fn: ast.FunctionDef | ast.AsyncFunctionDef, *, is_method: bool = False
) -> tuple[str, ...]:
    posonly = list(fn.args.posonlyargs)
    regular = list(fn.args.args)
    if is_method and regular and regular[0].arg in {"self", "cls"}:
        regular = regular[1:]
    elif is_method and posonly and posonly[0].arg in {"self", "cls"}:
        posonly = posonly[1:]
    parts = [arg.arg for arg in posonly]
    if posonly:
        parts.append("/")
    parts.extend(arg.arg for arg in regular)
    if fn.args.vararg is not None:
        parts.append(f"*{fn.args.vararg.arg}")
    elif fn.args.kwonlyargs:
        parts.append("*")
    parts.extend(arg.arg for arg in fn.args.kwonlyargs)
    if fn.args.kwarg is not None:
        parts.append(f"**{fn.args.kwarg.arg}")
    return tuple(parts)


def _runtime_param_tokens(sig: inspect.Signature) -> tuple[str, ...]:
    posonly: list[str] = []
    regular: list[str] = []
    vararg: str | None = None
    kwonly: list[str] = []
    kwarg: str | None = None
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.POSITIONAL_ONLY:
            posonly.append(param.name)
        elif param.kind == inspect.Parameter.POSITIONAL_OR_KEYWORD:
            regular.append(param.name)
        elif param.kind == inspect.Parameter.VAR_POSITIONAL:
            vararg = f"*{param.name}"
        elif param.kind == inspect.Parameter.KEYWORD_ONLY:
            kwonly.append(param.name)
        elif param.kind == inspect.Parameter.VAR_KEYWORD:
            kwarg = f"**{param.name}"
    parts = list(posonly)
    if posonly:
        parts.append("/")
    parts.extend(regular)
    if vararg is not None:
        parts.append(vararg)
    elif kwonly:
        parts.append("*")
    parts.extend(kwonly)
    if kwarg is not None:
        parts.append(kwarg)
    return tuple(parts)


class TestDocsMarkdown(unittest.TestCase):
    repo_root: Path
    starlight_md_files: list[Path]
    github_md_files: list[Path]
    tracked_md_files: list[Path]

    @classmethod
    def setUpClass(cls) -> None:
        cls.repo_root = Path(__file__).resolve().parent.parent
        starlight_dir = cls.repo_root / "docs" / "src" / "content" / "docs"
        cls.starlight_md_files = (
            sorted(starlight_dir.rglob("*.md")) if starlight_dir.is_dir() else []
        )
        root_md = [
            cls.repo_root / "AGENTS.md",
            cls.repo_root / "CHANGELOG.md",
            cls.repo_root / "LICENSE.md",
            cls.repo_root / "README.md",
        ]
        sub_md = sorted(
            p
            for base in (cls.repo_root / "src", cls.repo_root / "tests")
            for p in base.rglob("*.md")
            if "__pycache__" not in p.parts
        )
        cls.github_md_files = [p for p in root_md if p.exists()] + sub_md
        cls.tracked_md_files = cls.starlight_md_files + cls.github_md_files

    @staticmethod
    def _split_frontmatter(
        content: str,
    ) -> tuple[dict[str, object] | None, str]:
        """Parse leading YAML frontmatter and return (frontmatter_dict, line-offset-preserving body)."""
        match = re.match(r"\A---\n(.*?)\n---\n", content, flags=re.DOTALL)
        if match is None:
            return None, content
        loaded = yaml.safe_load(match.group(1))
        fm = loaded if isinstance(loaded, dict) else None
        pad = "\n" * match.group(0).count("\n")
        return fm, pad + content[match.end() :]

    @staticmethod
    def _mask_fenced_code(content: str) -> str:
        """Replace fenced code blocks with line-preserving newlines."""
        return re.sub(
            r"(?m)^([ \t]*`{3,})[^\n]*\n.*?\n[ \t]*\1[ \t]*$",
            lambda m: "\n" * m.group(0).count("\n"),
            content,
            flags=re.DOTALL,
        )

    @classmethod
    def _mask_non_math_code(cls, content: str) -> str:
        """Mask fenced code blocks and non-math inline code spans while preserving $`...`$ and line offsets."""
        masked = cls._mask_fenced_code(content)
        return re.sub(
            r"(?<!\$)(`+)([^`\n]+?)\1(?!\$)",
            lambda m: " " * len(m.group(0)),
            masked,
        )

    @staticmethod
    def _iter_inline_math(masked_content: str) -> list[tuple[int, str, str]]:
        """Return (lineno, raw_span, inner_math) for $`...`$ and $...$ inline math spans outside block math."""
        no_block = re.sub(
            r"\$\$.*?\$\$",
            lambda m: "\n" * m.group(0).count("\n"),
            masked_content,
            flags=re.DOTALL,
        )
        spans: list[tuple[int, str, str]] = []
        pattern = re.compile(r"\$`([^`\n]+)`\$|(?<!\\)\$(?!\$|`)([^\n$]+?)(?<!\\|`)\$")
        for m in pattern.finditer(no_block):
            lineno = no_block[: m.start()].count("\n") + 1
            inner = m.group(1) if m.group(1) is not None else m.group(2)
            spans.append((lineno, m.group(0), inner))
        return spans

    def test_markdown_tables_and_cell_pipes(self) -> None:
        """Verify all tables have consistent column counts and no unescaped bare pipes in math cells."""
        errors: list[str] = []
        for file_path in self.tracked_md_files:
            lines = file_path.read_text(encoding="utf-8").splitlines()
            in_table = False
            expected_cols: int | None = None
            for idx, line in enumerate(lines, 1):
                stripped = line.strip()
                if stripped.startswith("|") and stripped.endswith("|"):
                    cells = [c.strip() for c in re.split(r"(?<!\\)\|", stripped)[1:-1]]
                    if not in_table:
                        in_table = True
                        expected_cols = len(cells)
                    elif len(cells) != expected_cols:
                        errors.append(
                            f"{file_path.relative_to(self.repo_root)}:{idx} "
                            f"column mismatch: expected {expected_cols}, got {len(cells)}"
                        )
                    for math in re.findall(r"\$`?([^`$\n]+)`?\$", stripped):
                        if re.search(r"(?<!\\)\|", math):
                            errors.append(
                                f"{file_path.relative_to(self.repo_root)}:{idx} "
                                f"unescaped pipe in math: ${math}$"
                            )
                else:
                    in_table = False
                    expected_cols = None
        self.assertEqual(
            errors, [], "Markdown table issues found:\n" + "\n".join(errors)
        )

    def test_mermaid_no_empty_lines(self) -> None:
        """Verify Mermaid code blocks contain no blank lines."""
        errors: list[str] = []
        for file_path in self.tracked_md_files:
            lines = file_path.read_text(encoding="utf-8").splitlines()
            in_mermaid = False
            for idx, line in enumerate(lines, 1):
                stripped = line.strip()
                if stripped.startswith("```mermaid"):
                    in_mermaid = True
                elif in_mermaid and stripped.startswith("```"):
                    in_mermaid = False
                elif in_mermaid and stripped == "":
                    errors.append(
                        f"{file_path.relative_to(self.repo_root)}:{idx} empty line in mermaid block"
                    )
        self.assertEqual(
            errors, [], "Mermaid syntax issues found:\n" + "\n".join(errors)
        )

    def test_shared_latex_syntax_and_balance(self) -> None:
        """Verify TeX macro validity, brace/delimiter balance, and display block placement across all files."""
        errors: list[str] = []
        for file_path in self.tracked_md_files:
            rel = file_path.relative_to(self.repo_root)
            _, content = self._split_frontmatter(file_path.read_text(encoding="utf-8"))
            stripped = self._mask_non_math_code(content)

            for m in re.finditer(r"\\operatorname\*?\{", stripped):
                lineno = stripped[: m.start()].count("\n") + 1
                errors.append(
                    f"{rel}:{lineno} disallowed \\operatorname macro; use \\mathrm or \\text"
                )
            for m in re.finditer(r"(?m)^[ \t]*\$\$(.+?)\$\$[ \t]*$", stripped):
                lineno = stripped[: m.start()].count("\n") + 1
                errors.append(
                    f"{rel}:{lineno} single-line display math block; place $$ on separate lines"
                )
            for m in re.finditer(r"(?m)^[ \t]+\$\$[ \t]*$", stripped):
                lineno = stripped[: m.start()].count("\n") + 1
                errors.append(
                    f"{rel}:{lineno} indented $$ delimiter; place $$ at column 0"
                )

            all_exprs: list[tuple[int, str]] = []
            for m in re.finditer(r"\$\$(.*?)\$\$", stripped, flags=re.DOTALL):
                lineno = stripped[: m.start()].count("\n") + 1
                all_exprs.append((lineno, m.group(1)))
            for m in re.finditer(r"\\\[(.*?)\\\]", stripped, flags=re.DOTALL):
                lineno = stripped[: m.start()].count("\n") + 1
                all_exprs.append((lineno, m.group(1)))
            for m in re.finditer(r"\\\((.*?)\\\)", stripped):
                lineno = stripped[: m.start()].count("\n") + 1
                all_exprs.append((lineno, m.group(1)))
            for lineno, raw, inner in self._iter_inline_math(stripped):
                if inner.startswith(" ") or inner.endswith(" "):
                    errors.append(f"{rel}:{lineno} space-padded inline math: '{raw}'")
                all_exprs.append((lineno, inner))

            for lineno, expr in all_exprs:
                for m in re.finditer(r"\^(\*|\\top|\w+-\d+)", expr):
                    errors.append(
                        f"{rel}:{lineno} unbraced superscript '^{m.group(1)}'; wrap in {{...}}"
                    )
                if "%" in expr:
                    errors.append(
                        f"{rel}:{lineno} '%' in math triggers TeX comment hazard; move outside math"
                    )
                if re.search(r"(?<!\\)[<>]", expr):
                    errors.append(
                        f"{rel}:{lineno} bare '<' or '>' in math; use \\lt or \\gt"
                    )
                clean_braces = re.sub(r"\\[{}]", "", expr)
                depth = 0
                for ch in clean_braces:
                    if ch == "{":
                        depth += 1
                    elif ch == "}":
                        depth -= 1
                    if depth < 0:
                        break
                if depth != 0:
                    errors.append(f"{rel}:{lineno} unbalanced TeX braces in: {expr!r}")
                n_left = len(re.findall(r"\\left(?![a-zA-Z])", expr))
                n_right = len(re.findall(r"\\right(?![a-zA-Z])", expr))
                if n_left != n_right:
                    errors.append(
                        f"{rel}:{lineno} mismatched \\left ({n_left}) vs \\right ({n_right})"
                    )
                if len(re.findall(r"\\lbrace(?![a-zA-Z])", expr)) != len(
                    re.findall(r"\\rbrace(?![a-zA-Z])", expr)
                ):
                    errors.append(f"{rel}:{lineno} mismatched \\lbrace vs \\rbrace")
                if re.findall(r"\\begin\{([^}]+)\}", expr) != re.findall(
                    r"\\end\{([^}]+)\}", expr
                ):
                    errors.append(f"{rel}:{lineno} mismatched \\begin / \\end")

        self.assertEqual(
            errors, [], "Shared LaTeX syntax/balance issues:\n" + "\n".join(errors)
        )

    def test_starlight_docs_rendering(self) -> None:
        """Enforce Astro Starlight (frontmatter + :::note + remark-math/KaTeX) compatibility on docs/src/content/docs/**/*.md."""
        self.assertFalse((self.repo_root / "zensical.toml").exists())
        self.assertFalse((self.repo_root / "docs" / "api.md").exists())
        self.assertFalse(
            (self.repo_root / "docs" / "javascripts" / "mathjax.js").exists()
        )
        self.assertGreaterEqual(len(self.starlight_md_files), 6)

        docs_dir = self.repo_root / "docs"
        ignored_doc_dirs = {
            "src",
            "public",
            "superpowers",
            "designs",
            "node_modules",
            "dist",
            ".astro",
        }
        stray_docs: list[str] = []
        for entry in sorted(docs_dir.iterdir()):
            if entry.is_dir() and entry.name in ignored_doc_dirs:
                continue
            if entry.is_file() and entry.suffix == ".md":
                stray_docs.append(entry.relative_to(self.repo_root).as_posix())
            elif entry.is_dir():
                for sub_md in sorted(entry.rglob("*.md")):
                    stray_docs.append(sub_md.relative_to(self.repo_root).as_posix())
        self.assertEqual(
            stray_docs,
            [],
            f"Found stray Markdown files outside docs/src/content/docs/: {stray_docs}",
        )

        astro_cfg = (docs_dir / "astro.config.mjs").read_text(encoding="utf-8")
        remark_links = (docs_dir / "src" / "remark-internal-md-links.mjs").read_text(
            encoding="utf-8"
        )
        sidebar_slugs = set(re.findall(r'slug:\s*"([^"]*)"', astro_cfg))
        known_link_slugs = set(
            re.findall(
                r'"([A-Za-z0-9_-]+)"',
                remark_links.split("new Set([", 1)[1].split("]);", 1)[0],
            )
        )

        errors: list[str] = []
        smart_dollar_re = re.compile(
            r"(?<!\\)\$(?!\s)(?:\\.|[^\\$\x02\x03\n])+?(?<!\s)\$"
        )
        starlight_root = docs_dir / "src" / "content" / "docs"
        for file_path in self.starlight_md_files:
            rel = file_path.relative_to(self.repo_root)
            raw_content = file_path.read_text(encoding="utf-8")
            fm, body = self._split_frontmatter(raw_content)
            if fm is None:
                errors.append(f"{rel}:1 missing valid YAML frontmatter block")
            else:
                title = fm.get("title")
                if not isinstance(title, str) or not title.strip():
                    errors.append(
                        f"{rel}:1 frontmatter must define non-empty string 'title'"
                    )
                desc = fm.get("description")
                if desc is not None and not isinstance(desc, str):
                    errors.append(f"{rel}:1 frontmatter 'description' must be a string")

            stem_rel = file_path.relative_to(starlight_root).with_suffix("").as_posix()
            expected_slug = "" if stem_rel == "index" else stem_rel
            if expected_slug not in sidebar_slugs:
                errors.append(
                    f"{rel}: slug {expected_slug!r} missing from sidebar in docs/astro.config.mjs"
                )
            if stem_rel not in known_link_slugs:
                errors.append(
                    f"{rel}: stem {stem_rel!r} missing from KNOWN_PROSE_SLUGS in docs/src/remark-internal-md-links.mjs"
                )

            no_fences = self._mask_fenced_code(body)
            for m in re.finditer(r"(?m)^# [^\n]+", no_fences):
                lineno = no_fences[: m.start()].count("\n") + 1
                errors.append(
                    f"{rel}:{lineno} duplicate '# ' H1 heading; Starlight renders frontmatter title as H1"
                )
            for m in re.finditer(r"(?m)^#{2,6} [^\n]*\$[^\n]*$", no_fences):
                lineno = no_fences[: m.start()].count("\n") + 1
                errors.append(
                    f"{rel}:{lineno} LaTeX '$' in Starlight heading duplicates MathML text in TOC; use plain text or inline code"
                )
            for m in re.finditer(
                r"(?m)^[ \t]*>[ \t]*\[!(?:NOTE|TIP|IMPORTANT|WARNING|CAUTION)\]",
                no_fences,
            ):
                lineno = no_fences[: m.start()].count("\n") + 1
                errors.append(
                    f"{rel}:{lineno} GitHub alert syntax in Starlight docs; use ':::note' / ':::caution'"
                )
            for m in re.finditer(r"(?m)^[ \t]*(?:!!!|\?\?\?)[ \t]+\w+", no_fences):
                lineno = no_fences[: m.start()].count("\n") + 1
                errors.append(
                    f"{rel}:{lineno} legacy Zensical admonition in Starlight docs; use ':::note' / ':::caution'"
                )

            lines = no_fences.splitlines()
            in_admonition = False
            open_line = 0
            for idx, line in enumerate(lines, 1):
                stripped_line = line.strip()
                if stripped_line.startswith(":::"):
                    rest = stripped_line[3:].strip()
                    if not in_admonition:
                        if not rest:
                            errors.append(
                                f"{rel}:{idx} unexpected closing ':::' without open directive"
                            )
                        else:
                            kind = rest.split("[", 1)[0].strip()
                            if kind not in _STARLIGHT_ADMONITION_TYPES:
                                errors.append(
                                    f"{rel}:{idx} unsupported Starlight directive ':::{kind}' "
                                    f"(allowed: {sorted(_STARLIGHT_ADMONITION_TYPES)})"
                                )
                            if idx > 1 and lines[idx - 2].strip() != "":
                                errors.append(
                                    f"{rel}:{idx} missing blank line before ':::{kind}' directive"
                                )
                            in_admonition = True
                            open_line = idx
                    else:
                        if rest:
                            errors.append(
                                f"{rel}:{idx} nested or unclosed Starlight directive ':::{rest}' (opened at line {open_line})"
                            )
                        if idx < len(lines) and lines[idx].strip() != "":
                            errors.append(
                                f"{rel}:{idx} missing blank line after closing ':::'"
                            )
                        in_admonition = False
            if in_admonition:
                errors.append(f"{rel}:{open_line} unclosed Starlight ':::' directive")

            masked = self._mask_non_math_code(body)
            for m in re.finditer(r"\$`[^`\n]+`\$", masked):
                lineno = masked[: m.start()].count("\n") + 1
                errors.append(
                    f"{rel}:{lineno} GitHub $`...`$ syntax breaks remark-math; use $...$"
                )

            for m in re.finditer(r"\$\$(.*?)\$\$", masked, flags=re.DOTALL):
                inner = m.group(1)
                lineno = masked[: m.start()].count("\n") + 1
                if r"\begin{cases}" in inner and r"\\\\" in inner:
                    errors.append(
                        f"{rel}:{lineno} quad-backslash \\\\\\\\ in \\begin{{cases}}; use single \\\\ in KaTeX"
                    )

            code_sentinel = re.sub(
                r"(`+)([^`\n]+?)\1",
                lambda m: "\x02" + ("c" * (len(m.group(0)) - 2)) + "\x03",
                no_fences,
            )
            no_blocks = re.sub(
                r"\$\$.*?\$\$",
                lambda m: "\n" * m.group(0).count("\n"),
                code_sentinel,
                flags=re.DOTALL,
            )
            after_inline = smart_dollar_re.sub(
                lambda m: " " * len(m.group(0)), no_blocks
            )
            for m in re.finditer(r"(?<!\\)\$", after_inline):
                lineno = after_inline[: m.start()].count("\n") + 1
                errors.append(
                    f"{rel}:{lineno} unparsed stray '$' under remark-math / KaTeX"
                )

        self.assertEqual(
            errors, [], "Starlight docs rendering issues found:\n" + "\n".join(errors)
        )

    def test_github_markdown_rendering(self) -> None:
        """Enforce GitHub Flavored Markdown (cmark-gfm) compatibility on all non-docs/ Markdown files."""
        errors: list[str] = []
        for file_path in self.github_md_files:
            rel = file_path.relative_to(self.repo_root)
            content = file_path.read_text(encoding="utf-8")
            no_fences = self._mask_fenced_code(content)

            for m in re.finditer(r"(?m)^[ \t]*(?:!!!|\?\?\?)[ \t]+\w+", no_fences):
                lineno = no_fences[: m.start()].count("\n") + 1
                errors.append(
                    f"{rel}:{lineno} Zensical admonition in GitHub Markdown; use '> [!NOTE]' alert"
                )
            for m in re.finditer(r"(?m)^[ \t]*:::[A-Za-z]+", no_fences):
                lineno = no_fences[: m.start()].count("\n") + 1
                errors.append(
                    f"{rel}:{lineno} Starlight ::: directive in GitHub Markdown; use '> [!NOTE]' alert"
                )

            masked = self._mask_non_math_code(content)

            for m in re.finditer(r"\$\$(.*?)\$\$", masked, flags=re.DOTALL):
                inner = m.group(1)
                lineno = masked[: m.start()].count("\n") + 1
                if r"\{" in inner or r"\}" in inner:
                    errors.append(
                        f"{rel}:{lineno} \\{{ or \\}} in GFM display math; use \\lbrace or \\rbrace"
                    )
                if r"\;" in inner:
                    errors.append(
                        f"{rel}:{lineno} \\; in GFM display math; use \\quad or comma"
                    )
                if "^{*}" in inner:
                    errors.append(
                        f"{rel}:{lineno} ^{{*}} in GFM display math; use ^{{\\ast}}"
                    )
                if r"\begin{cases}" in inner and re.search(r"(?<!\\)\\\\(?!\\)", inner):
                    errors.append(
                        f"{rel}:{lineno} single \\\\ in GFM \\begin{{cases}}; use \\\\\\\\"
                    )

            no_block = re.sub(
                r"\$\$.*?\$\$",
                lambda m: "\n" * m.group(0).count("\n"),
                masked,
                flags=re.DOTALL,
            )
            no_backtick_math = re.sub(
                r"\$`[^`\n]+`\$",
                lambda m: " " * len(m.group(0)),
                no_block,
            )
            for m in re.finditer(
                r"(.?)(?<!\\)\$(?!\$|`)([^\n$]+?)(?<!\\|`)\$(.?)", no_backtick_math
            ):
                lineno = no_backtick_math[: m.start()].count("\n") + 1
                pre, inner, post = m.group(1), m.group(2), m.group(3)
                if pre in ("-", "–", "(") or post in ("-", "–", ")"):
                    adj = pre if pre in ("-", "–", "(") else post
                    errors.append(
                        f"{rel}:{lineno} bare $...$ adjacent to '{adj}' ({m.group(0)!r}); use $`...`$ in GitHub Markdown"
                    )
                elif any(ch in inner for ch in ("{", "}", "_", "*")):
                    errors.append(
                        f"{rel}:{lineno} bare ${inner}$ contains braces/underscores/asterisks; use $`...`$ in GitHub Markdown"
                    )

        self.assertEqual(
            errors, [], "GitHub Markdown rendering issues found:\n" + "\n".join(errors)
        )

    def test_links_and_urls(self) -> None:
        """Verify no local file:/// URLs, no bracketed pseudo-links, and all internal/relative links resolve."""
        errors: list[str] = []
        starlight_root = self.repo_root / "docs" / "src" / "content" / "docs"
        src_root = self.repo_root / "src"
        link_re = re.compile(r"\[(?:`[^`\n]+`|[^\]\n])+\]\(([^)\n]+)\)")

        for file_path in self.tracked_md_files:
            rel = file_path.relative_to(self.repo_root)
            _, content = self._split_frontmatter(file_path.read_text(encoding="utf-8"))
            lines = content.splitlines()
            for idx, line in enumerate(lines, 1):
                if re.search(r"(?<!`)(?:\[[^\]]*\]\()?(file:///[^\s\)`]+)", line):
                    errors.append(f"{rel}:{idx} contains local file:/// URL")
                line_no_double_ticks = re.sub(r"``.+?``", "", line)
                if re.search(r"`\[src/ccnv/[^\]]+\]`", line_no_double_ticks):
                    errors.append(
                        f"{rel}:{idx} contains unlinked pseudo-link `[src/ccnv/...]`; use a relative Markdown link"
                    )

            no_fences = self._mask_fenced_code(content)
            for idx, raw_line in enumerate(no_fences.splitlines(), 1):
                # Mask standalone code spans that are not link labels `[`...`](...)`
                masked_line = re.sub(
                    r"(?<!\[)`[^`\n]*`(?!\]\()",
                    lambda m: " " * len(m.group(0)),
                    raw_line,
                )
                for link in link_re.findall(masked_line):
                    if link.startswith(("#", "http://", "https://", "mailto:")):
                        continue
                    target = link.split("#", 1)[0]
                    if not target:
                        continue
                    if target.startswith("/ccnv/"):
                        if file_path not in self.starlight_md_files:
                            errors.append(
                                f"{rel}:{idx} site-root '/ccnv/...' link outside Starlight docs: {link!r}"
                            )
                            continue
                        sub_route = target.removeprefix("/ccnv/").strip("/")
                        if sub_route == "":
                            continue
                        if sub_route.startswith("api/"):
                            mod_rel = sub_route.removeprefix("api/")
                            py_cand = src_root / f"{mod_rel}.py"
                            pyi_cand = src_root / f"{mod_rel}.pyi"
                            pkg_cand = src_root / mod_rel / "__init__.py"
                            if not (
                                py_cand.is_file()
                                or pyi_cand.is_file()
                                or pkg_cand.is_file()
                            ):
                                errors.append(
                                    f"{rel}:{idx} broken Starlight API route {link!r} (no module under src/{mod_rel})"
                                )
                        elif not (starlight_root / f"{sub_route}.md").is_file():
                            errors.append(
                                f"{rel}:{idx} broken Starlight route {link!r} (missing {sub_route}.md)"
                            )
                        continue
                    target_path = (file_path.parent / target).resolve()
                    if not target_path.exists():
                        errors.append(
                            f"{rel}:{idx} broken link '{link}' target not found"
                        )

        self.assertEqual(
            errors, [], "Markdown link/URL issues found:\n" + "\n".join(errors)
        )

    def test_unbraced_superscript_scoped_to_math_only(self) -> None:
        """Verify prose tokens like x^* do not fail while math spans $x^*$ and \\(x^*\\) are flagged."""
        with tempfile.TemporaryDirectory() as tmpdir:
            prose_md = Path(tmpdir) / "prose.md"
            prose_md.write_text(
                "Plain prose token x^* and tag v1-2.\n", encoding="utf-8"
            )
            math_dollar_md = Path(tmpdir) / "dollar.md"
            math_dollar_md.write_text("Inline math $x^*$ fails.\n", encoding="utf-8")
            math_paren_md = Path(tmpdir) / "paren.md"
            math_paren_md.write_text(
                "Arithmatex \\(x^\\top\\) fails.\n", encoding="utf-8"
            )

            orig_files = self.tracked_md_files
            orig_root = self.repo_root
            try:
                self.repo_root = Path(tmpdir)
                self.tracked_md_files = [prose_md]
                self.test_shared_latex_syntax_and_balance()

                self.tracked_md_files = [math_dollar_md]
                with self.assertRaises(AssertionError):
                    self.test_shared_latex_syntax_and_balance()

                self.tracked_md_files = [math_paren_md]
                with self.assertRaises(AssertionError):
                    self.test_shared_latex_syntax_and_balance()
            finally:
                self.tracked_md_files = orig_files
                self.repo_root = orig_root

    def test_no_stale_v1_schema_or_solver_claims_in_published_docs(self) -> None:
        """Verify no obsolete v1 schema names, removed functions, or legacy solver claims exist."""
        stale_tokens = (
            "list<uint16>",
            "nearest_ref_indices",
            "align_reference_to_weighted_sample",
            "pysam.AlignmentFile",
            "MATERNAL_SOMATIC",
            "write_calls_vcf",
        )
        for path in self.tracked_md_files:
            if path.name == "CHANGELOG.md":
                continue
            text = path.read_text(encoding="utf-8")
            for token in stale_tokens:
                self.assertNotIn(
                    token,
                    text,
                    f"Stale v1 token {token!r} found in {path.relative_to(self.repo_root)}",
                )

    def test_public_api_docstrings_and_core_stub_sync(self) -> None:
        """Verify 100% module/public symbol docstrings for starlight-pydocs and ccnv._core <-> _core.pyi parity."""
        core_stub = self.repo_root / "src" / "ccnv" / "_core.pyi"
        self.assertTrue(core_stub.is_file(), "src/ccnv/_core.pyi must exist")
        source_paths = sorted((self.repo_root / "src" / "ccnv").rglob("*.py")) + [
            core_stub
        ]

        missing_docs: list[str] = []
        docstring_hazards: list[str] = []
        for src_path in source_paths:
            rel = src_path.relative_to(self.repo_root).as_posix()
            tree = ast.parse(
                src_path.read_text(encoding="utf-8"), filename=str(src_path)
            )
            mod_doc = ast.get_docstring(tree)
            if not mod_doc or not mod_doc.strip():
                missing_docs.append(f"{rel}:<module>")
            else:
                no_code = re.sub(r"`[^`]*`", "", mod_doc)
                if "$" in no_code or re.search(r"<[A-Za-z][^>]*>", no_code):
                    docstring_hazards.append(f"{rel}:<module>")

            body = tree.body
            for idx, node in enumerate(body):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if _is_overload(node) or node.name.startswith("_"):
                        continue
                    fn_doc = ast.get_docstring(node)
                    if not fn_doc or not fn_doc.strip():
                        missing_docs.append(f"{rel}:{node.name}")
                    else:
                        no_code = re.sub(r"`[^`]*`", "", fn_doc)
                        if "$" in no_code or re.search(r"<[A-Za-z][^>]*>", no_code):
                            docstring_hazards.append(f"{rel}:{node.name}")
                elif isinstance(node, ast.ClassDef):
                    if node.name.startswith("_"):
                        continue
                    cls_doc = ast.get_docstring(node)
                    if not cls_doc or not cls_doc.strip():
                        missing_docs.append(f"{rel}:{node.name}")
                    else:
                        no_code = re.sub(r"`[^`]*`", "", cls_doc)
                        if "$" in no_code or re.search(r"<[A-Za-z][^>]*>", no_code):
                            docstring_hazards.append(f"{rel}:{node.name}")
                elif (
                    src_path == core_stub
                    and isinstance(node, ast.AnnAssign)
                    and isinstance(node.target, ast.Name)
                    and not node.target.id.startswith("_")
                ):
                    next_stmt = body[idx + 1] if idx + 1 < len(body) else None
                    has_attr_doc = (
                        isinstance(next_stmt, ast.Expr)
                        and isinstance(next_stmt.value, ast.Constant)
                        and isinstance(next_stmt.value.value, str)
                        and bool(next_stmt.value.value.strip())
                    )
                    if not has_attr_doc:
                        missing_docs.append(f"{rel}:{node.target.id}")

        self.assertEqual(
            missing_docs,
            [],
            f"Undocumented modules or public symbols for starlight-pydocs: {missing_docs}",
        )
        self.assertEqual(
            docstring_hazards,
            [],
            f"Unescaped '$' or raw '<tag>' in docstrings: {docstring_hazards}",
        )

        stub_tree = ast.parse(
            core_stub.read_text(encoding="utf-8"), filename=str(core_stub)
        )
        stub_all: list[str] = []
        stub_sigs: dict[str, tuple[str, ...]] = {}
        for node in stub_tree.body:
            if (
                isinstance(node, ast.Assign)
                and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id == "__all__"
                and isinstance(node.value, (ast.List, ast.Tuple))
            ):
                stub_all = [
                    elt.value
                    for elt in node.value.elts
                    if isinstance(elt, ast.Constant) and isinstance(elt.value, str)
                ]
            elif isinstance(node, ast.FunctionDef) and not _is_overload(node):
                stub_sigs[node.name] = _param_tokens(node, is_method=False)

        runtime_all = list(getattr(core_mod, "__all__", ()))
        self.assertEqual(
            set(stub_all),
            set(runtime_all),
            "src/ccnv/_core.pyi __all__ drifted from compiled ccnv._core.__all__",
        )
        for name in runtime_all:
            obj = getattr(core_mod, name)
            if callable(obj):
                self.assertIn(
                    name, stub_sigs, f"Callable {name!r} missing from _core.pyi"
                )
                self.assertEqual(
                    stub_sigs[name],
                    _runtime_param_tokens(inspect.signature(obj)),
                    f"Signature drift between ccnv._core.{name} and src/ccnv/_core.pyi",
                )

    def test_api_doc_mermaid_dags_match_codebase_call_graph(self) -> None:
        """Verify Mermaid tier and pipeline DAGs in architecture.md match actual codebase modules and calls."""
        arch_path = (
            self.repo_root / "docs" / "src" / "content" / "docs" / "architecture.md"
        )
        self.assertTrue(arch_path.is_file(), f"{arch_path} must exist")
        arch_text = arch_path.read_text(encoding="utf-8")

        prose_without_fences = re.sub(r"```.*?```", "", arch_text, flags=re.DOTALL)
        for cited_path in re.findall(
            r"`((?:src|crates)/[A-Za-z0-9_./-]+)`", prose_without_fences
        ):
            self.assertTrue(
                (self.repo_root / cited_path).exists(),
                f"Cited source path in architecture.md does not exist: {cited_path}",
            )

        mermaid_blocks = re.findall(
            r"```mermaid\nflowchart\b[^\n]*\n(.*?)```", arch_text, flags=re.DOTALL
        )
        self.assertGreaterEqual(
            len(mermaid_blocks),
            5,
            "architecture.md must contain all 5 architecture and pipeline Mermaid DAGs",
        )

        src_root = self.repo_root / "src" / "ccnv"
        existing_modules: set[str] = set()
        for path in src_root.rglob("*.py"):
            rel_mod = (
                path.relative_to(self.repo_root / "src").with_suffix("").as_posix()
            )
            dot_mod = rel_mod.replace("/", ".")
            existing_modules.add(dot_mod.removesuffix(".__init__"))
            existing_modules.add(dot_mod)
        existing_modules.add("ccnv._core")

        tier_block = mermaid_blocks[0]
        for label in re.findall(r'\["([^"]+)"\]', tier_block):
            head = label.split("(", 1)[0].strip()
            if head.startswith("ccnv.") and head not in existing_modules:
                self.fail(f"Tier DAG references missing package/module {head!r}")
            paren_match = re.search(r"\(([^)]+)\)", label)
            if not paren_match:
                continue
            paren_text = paren_match.group(1).strip()
            if paren_text in _SKIPPED_TIER_TOKENS:
                continue
            base_pkg = head if head.startswith("ccnv.") else "ccnv"
            for mod_name in (item.strip() for item in paren_text.split(",")):
                target = f"{base_pkg}.{mod_name}"
                self.assertIn(
                    target,
                    existing_modules,
                    f"Tier DAG references non-existent module {target!r}",
                )

        calls_by_qual: dict[str, set[str]] = {}
        short_to_quals: dict[str, set[str]] = {}
        source_paths = sorted(src_root.rglob("*.py")) + [src_root / "_core.pyi"]
        for src_path in source_paths:
            mod = (
                src_path.relative_to(self.repo_root / "src")
                .with_suffix("")
                .as_posix()
                .replace("/", ".")
                .removesuffix(".__init__")
            )
            tree = ast.parse(
                src_path.read_text(encoding="utf-8"), filename=str(src_path)
            )
            alias_map: dict[str, str] = {}
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module:
                    for imported in node.names:
                        if imported.asname:
                            alias_map[imported.asname] = (
                                f"{node.module}.{imported.name}"
                            )

            for node in tree.body:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    qual = f"{mod}.{node.name}"
                    for key in (
                        node.name,
                        f"{src_path.stem}.{node.name}",
                        qual,
                        qual.removeprefix("ccnv."),
                    ):
                        short_to_quals.setdefault(key, set()).add(qual)
                    called: set[str] = set()
                    for sub in ast.walk(node):
                        if isinstance(sub, ast.Call):
                            if isinstance(sub.func, ast.Name):
                                name = sub.func.id
                                called.add(
                                    _LAZY_ROOT_ALIASES.get(
                                        name, alias_map.get(name, name)
                                    )
                                )
                            elif isinstance(sub.func, ast.Attribute):
                                called.add(sub.func.attr)
                    calls_by_qual[qual] = called
                elif isinstance(node, ast.ClassDef):
                    for member in node.body:
                        if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            qual = f"{mod}.{node.name}.{member.name}"
                            for key in (
                                member.name,
                                f"{node.name}.{member.name}",
                                qual,
                                qual.removeprefix("ccnv."),
                            ):
                                short_to_quals.setdefault(key, set()).add(qual)
                            called = set()
                            for sub in ast.walk(member):
                                if isinstance(sub, ast.Call):
                                    if isinstance(sub.func, ast.Name):
                                        name = sub.func.id
                                        called.add(
                                            _LAZY_ROOT_ALIASES.get(
                                                name, alias_map.get(name, name)
                                            )
                                        )
                                    elif isinstance(sub.func, ast.Attribute):
                                        called.add(sub.func.attr)
                            calls_by_qual[qual] = called

        def is_reachable(src_label: str, dst_label: str) -> bool:
            srcs: set[str] = set()
            for part in (p.strip() for p in src_label.split("/")):
                srcs.update(short_to_quals.get(part, set()))
            dsts: set[str] = set()
            for part in (p.strip() for p in dst_label.split("/")):
                dsts.update(short_to_quals.get(part, set()))
            if not srcs or not dsts:
                return False
            visited = set(srcs)
            stack = list(srcs)
            while stack:
                current = stack.pop()
                if current in dsts:
                    return True
                for callee_tok in calls_by_qual.get(current, ()):
                    for next_qual in short_to_quals.get(callee_tok, ()):
                        if next_qual not in visited:
                            visited.add(next_qual)
                            stack.append(next_qual)
            return False

        for dag_idx, dag_block in enumerate(mermaid_blocks[1:], start=2):
            node_labels: dict[str, str] = {}
            for raw_line in dag_block.splitlines():
                stripped = raw_line.strip()
                if stripped.startswith("subgraph "):
                    continue
                for node_id, node_label in re.findall(
                    r'([A-Za-z0-9_]+)\["([^"]+)"\]', stripped
                ):
                    node_labels[node_id] = node_label
                    for part in (p.strip() for p in node_label.split("/")):
                        self.assertIn(
                            part,
                            short_to_quals,
                            f"DAG 1.{dag_idx} node {node_id}[{node_label!r}] unresolved in codebase AST",
                        )

            for raw_line in dag_block.splitlines():
                stripped = raw_line.strip()
                if "-->" not in stripped:
                    continue
                chain_ids: list[str] = []
                for segment in stripped.split("-->"):
                    id_match = re.match(r"^\s*([A-Za-z0-9_]+)", segment)
                    self.assertIsNotNone(
                        id_match,
                        f"Malformed Mermaid edge in DAG 1.{dag_idx}: {stripped}",
                    )
                    if id_match is not None:
                        chain_ids.append(id_match.group(1))
                for src_id, dst_id in itertools.pairwise(chain_ids):
                    src_label = node_labels[src_id]
                    dst_label = node_labels[dst_id]
                    self.assertTrue(
                        is_reachable(src_label, dst_label),
                        f"DAG 1.{dag_idx} edge {src_label!r} --> {dst_label!r} has no path in codebase AST",
                    )
