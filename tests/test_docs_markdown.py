import re
import unittest
from pathlib import Path

import yaml

_STARLIGHT_ADMONITION_TYPES: frozenset[str] = frozenset(
    {"note", "tip", "caution", "danger", "code-tabs"}
)
_LINK_DEST_WITH_TITLE_RE = re.compile(
    r'^(\S+?)(?:\s+(?:"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|\([^)\n]*\)))?$'
)
_MAX_CHANGELOG_BULLET_CHARS = 300
_MAX_CHANGELOG_BULLET_SENTENCES = 2
_MD_INLINE_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_MD_CODE_SPAN_RE = re.compile(r"`[^`]*`")
_SENTENCE_END_RE = re.compile(r"(?<!\be\.g)(?<!\bi\.e)(?<!\bvs)[.!?](?=\s|$)")


def _extract_link_destination(raw_target: str) -> str:
    """Extract Markdown link destination URL, stripping any optional CommonMark title."""
    stripped = raw_target.strip()
    if stripped.startswith("<") and ">" in stripped:
        return stripped[1 : stripped.index(">")]
    match = _LINK_DEST_WITH_TITLE_RE.match(stripped)
    return match.group(1) if match is not None else stripped


def _extract_inline_link_targets(line: str) -> list[str]:
    """Extract raw `(target)` payloads from inline `[label](target)` links with balanced parentheses."""
    targets: list[str] = []
    n = len(line)
    i = 0
    while i < n:
        if line[i] == "\\":
            i += 2
            continue
        if line[i] != "[":
            i += 1
            continue
        j = i + 1
        found_label_end = False
        while j < n:
            if line[j] == "\\":
                j += 2
                continue
            if line[j] == "`":
                tick_start = j
                while j < n and line[j] == "`":
                    j += 1
                ticks = line[tick_start:j]
                end_ticks = line.find(ticks, j)
                if end_ticks == -1:
                    break
                j = end_ticks + len(ticks)
                continue
            if line[j] == "[":
                break
            if line[j] == "]":
                found_label_end = True
                break
            j += 1
        if not found_label_end or j + 1 >= n or line[j + 1] != "(":
            i += 1
            continue

        k = j + 2
        start = k
        while k < n and line[k] in " \t":
            k += 1
        closed = False
        if k < n and line[k] == "<":
            k += 1
            while k < n and line[k] != ">":
                k += 2 if line[k] == "\\" else 1
            if k < n and line[k] == ">":
                k += 1
                while k < n and line[k] != ")":
                    if line[k] in ('"', "'"):
                        q = line[k]
                        k += 1
                        while k < n and line[k] != q:
                            k += 2 if line[k] == "\\" else 1
                    k += 1
                if k < n and line[k] == ")":
                    closed = True
        else:
            depth = 0
            while k < n:
                ch = line[k]
                if ch == "\\":
                    k += 2
                    continue
                if (
                    depth == 0
                    and ch in ('"', "'")
                    and k > start
                    and line[k - 1] in " \t"
                ):
                    q = ch
                    k += 1
                    while k < n and line[k] != q:
                        k += 2 if line[k] == "\\" else 1
                    k += 1
                    continue
                if ch == "(":
                    depth += 1
                elif ch == ")":
                    if depth == 0:
                        closed = True
                        break
                    depth -= 1
                k += 1
        if closed:
            targets.append(line[start:k])
            i = k + 1
        else:
            i = j + 2
    return targets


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
        skills_dir = cls.repo_root / ".agents" / "skills"
        skill_md = sorted(skills_dir.rglob("*.md")) if skills_dir.is_dir() else []
        cls.github_md_files = [p for p in root_md if p.exists()] + sub_md + skill_md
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
        """Replace backtick- and tilde-fenced code blocks with line-preserving newlines."""
        return re.sub(
            r"(?m)^[ \t]{0,3}(`{3,}|~{3,})[^\n]*\n.*?\n[ \t]{0,3}\1[ \t]*$",
            lambda m: "\n" * m.group(0).count("\n"),
            content,
            flags=re.DOTALL,
        )

    @staticmethod
    def _effective_starlight_slug(
        file_path: Path, starlight_root: Path, fm: dict[str, object] | None
    ) -> str:
        """Return published Starlight slug, honoring frontmatter `slug` when set."""
        if fm is not None and isinstance(fm.get("slug"), str):
            clean = str(fm["slug"]).strip().strip("/")
            return "" if clean == "index" else clean.removesuffix("/index")
        stem_rel = file_path.relative_to(starlight_root).with_suffix("").as_posix()
        return "" if stem_rel == "index" else stem_rel.removesuffix("/index")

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
        self.assertTrue((docs_dir / "src" / "rehype-accessible-mermaid.mjs").is_file())
        self.assertIn("rehypeAccessibleMermaid", astro_cfg)
        self.assertTrue((docs_dir / "src" / "remark-internal-md-links.mjs").is_file())
        self.assertIn("remarkInternalMdLinks", astro_cfg)
        sidebar_slugs = set(re.findall(r'slug:\s*"([^"]*)"', astro_cfg))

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
                slug_val = fm.get("slug")
                if slug_val is not None and not isinstance(slug_val, str):
                    errors.append(f"{rel}:1 frontmatter 'slug' must be a string")

            expected_slug = self._effective_starlight_slug(
                file_path, starlight_root, fm
            )
            if expected_slug not in sidebar_slugs:
                errors.append(
                    f"{rel}: slug {expected_slug!r} missing from sidebar in docs/astro.config.mjs"
                )

            no_fences = self._mask_fenced_code(body)
            code_sentinel = re.sub(
                r"(`+)([^`\n]+?)\1",
                lambda m: "\x02" + ("c" * (len(m.group(0)) - 2)) + "\x03",
                no_fences,
            )
            for m in re.finditer(r"(?m)^# [^\n]+", no_fences):
                lineno = no_fences[: m.start()].count("\n") + 1
                errors.append(
                    f"{rel}:{lineno} duplicate '# ' H1 heading; Starlight renders frontmatter title as H1"
                )
            for m in re.finditer(r"(?m)^#{2,6} [^\n]*(?<!\\)\$[^\n]*$", code_sentinel):
                lineno = code_sentinel[: m.start()].count("\n") + 1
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
            active_directive: str | None = None
            open_line = 0
            for idx, line in enumerate(lines, 1):
                stripped_line = line.strip()
                if stripped_line.startswith(":::"):
                    rest = stripped_line[3:].strip()
                    if active_directive is None:
                        if not rest:
                            errors.append(
                                f"{rel}:{idx} unexpected closing ':::' without open directive"
                            )
                        else:
                            kind = re.split(r"[\[{]", rest, maxsplit=1)[0].strip()
                            if kind not in _STARLIGHT_ADMONITION_TYPES:
                                errors.append(
                                    f"{rel}:{idx} unsupported Starlight directive ':::{kind}' "
                                    f"(allowed: {sorted(_STARLIGHT_ADMONITION_TYPES)})"
                                )
                            if idx > 1 and lines[idx - 2].strip() != "":
                                errors.append(
                                    f"{rel}:{idx} missing blank line before ':::{kind}' directive"
                                )
                            active_directive = kind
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
                        active_directive = None
                elif active_directive == "code-tabs" and stripped_line:
                    errors.append(
                        f"{rel}:{idx} prose inside ':::code-tabs' directive fails starlight-codeblocks build"
                    )
            if active_directive is not None:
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
        astro_cfg_path = self.repo_root / "docs" / "astro.config.mjs"
        astro_cfg_text = (
            astro_cfg_path.read_text(encoding="utf-8")
            if astro_cfg_path.is_file()
            else ""
        )
        llms_routes = (
            frozenset({"llms.txt", "llms-full.txt", "llms-small.txt"})
            if "starlightLlmsTxt(" in astro_cfg_text
            else frozenset()
        )
        resolved_starlight_root = starlight_root.resolve()
        resolved_public_root = (self.repo_root / "docs" / "public").resolve()
        published_starlight_slugs: set[str] = set()
        for sl_file in self.starlight_md_files:
            sl_fm, _ = self._split_frontmatter(sl_file.read_text(encoding="utf-8"))
            published_starlight_slugs.add(
                self._effective_starlight_slug(sl_file, starlight_root, sl_fm)
            )
        def_re = re.compile(r"^\s{0,3}\[(?!\^)(?:`[^`\n]+`|[^\]\n])+\]:\s*(.+)$")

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
                # Mask standalone code spans that are not link labels `[`...`](...)` or `[`...`]: ...`
                masked_line = re.sub(
                    r"(?<!\[)`[^`\n]*`(?!\](?:\(|:))",
                    lambda m: " " * len(m.group(0)),
                    raw_line,
                )
                raw_targets = _extract_inline_link_targets(masked_line)
                def_match = def_re.match(masked_line)
                if def_match is not None:
                    raw_targets.append(def_match.group(1))
                for link in raw_targets:
                    dest = _extract_link_destination(link)
                    if dest.startswith(("#", "http://", "https://", "mailto:")):
                        continue
                    target = dest.split("#", 1)[0].split("?", 1)[0]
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
                            if mod_rel.endswith("/llms.txt"):
                                mod_rel = mod_rel.removesuffix("/llms.txt")
                            elif mod_rel.endswith(".md"):
                                mod_rel = mod_rel.removesuffix(".md")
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
                        elif sub_route.startswith("diagrams/") and sub_route.endswith(
                            ".svg"
                        ):
                            diagram_stem = Path(sub_route).stem
                            mmd_cand = (
                                self.repo_root
                                / "docs"
                                / "src"
                                / "diagrams"
                                / f"{diagram_stem}.mmd"
                            )
                            if not mmd_cand.is_file():
                                errors.append(
                                    f"{rel}:{idx} broken Starlight diagram route {link!r} (missing docs/src/diagrams/{diagram_stem}.mmd)"
                                )
                        elif (
                            sub_route not in llms_routes
                            and sub_route not in published_starlight_slugs
                        ):
                            errors.append(
                                f"{rel}:{idx} broken Starlight route {link!r} (unpublished slug {sub_route!r})"
                            )
                        continue
                    target_path = (file_path.parent / target).resolve()
                    if file_path in self.starlight_md_files:
                        is_published_doc = (
                            target_path.is_file()
                            and target_path.suffix == ".md"
                            and target_path.is_relative_to(resolved_starlight_root)
                        )
                        is_public_asset = (
                            target_path.is_file()
                            and target_path.is_relative_to(resolved_public_root)
                        )
                        if not (is_published_doc or is_public_asset):
                            errors.append(
                                f"{rel}:{idx} broken or unpublished Starlight relative link '{link}'"
                            )
                    elif not target_path.exists():
                        errors.append(
                            f"{rel}:{idx} broken link '{link}' target not found"
                        )

        self.assertEqual(
            errors, [], "Markdown link/URL issues found:\n" + "\n".join(errors)
        )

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

    def test_changelog_entries_are_concise(self) -> None:
        """Verify CHANGELOG.md bullets stay concise (<= 2 sentences and <= 300 visible chars)."""
        changelog = self.repo_root / "CHANGELOG.md"
        failures: list[str] = []
        for lineno, line in enumerate(
            changelog.read_text(encoding="utf-8").splitlines(), start=1
        ):
            stripped = line.lstrip()
            if not stripped.startswith("- "):
                continue
            body = stripped[2:].strip()
            visible = _MD_INLINE_LINK_RE.sub(r"\1", body)
            if len(visible) > _MAX_CHANGELOG_BULLET_CHARS:
                failures.append(
                    f"CHANGELOG.md:{lineno} has {len(visible)} visible chars "
                    f"(max {_MAX_CHANGELOG_BULLET_CHARS})"
                )
            prose = _MD_CODE_SPAN_RE.sub("", visible)
            sentences = _SENTENCE_END_RE.findall(prose)
            if len(sentences) > _MAX_CHANGELOG_BULLET_SENTENCES:
                failures.append(
                    f"CHANGELOG.md:{lineno} has {len(sentences)} sentences "
                    f"(max {_MAX_CHANGELOG_BULLET_SENTENCES})"
                )
        self.assertEqual(
            failures,
            [],
            "CHANGELOG.md bullets must stay concise (1-2 short sentences):\n"
            + "\n".join(failures),
        )

    def test_workspace_skills_frontmatter_and_agents_index(self) -> None:
        """Verify workspace skill frontmatter and bidirectional parity with AGENTS.md."""
        skills_dir = self.repo_root / ".agents" / "skills"
        skill_files = sorted(skills_dir.glob("*/SKILL.md"))
        self.assertGreaterEqual(len(skill_files), 1)
        errors: list[str] = []
        name_re = re.compile(r"^[a-z0-9-]+$")
        disk_skills: set[str] = set()
        for skill_file in skill_files:
            rel = skill_file.relative_to(self.repo_root)
            raw = skill_file.read_text(encoding="utf-8")
            fm_match = re.match(r"\A---\n(.*?)\n---\n", raw, flags=re.DOTALL)
            if fm_match is None:
                errors.append(f"{rel}: missing valid YAML frontmatter")
                continue
            if len(fm_match.group(0)) > 1024:
                errors.append(
                    f"{rel}: frontmatter is {len(fm_match.group(0))} chars (max 1024)"
                )
            loaded = yaml.safe_load(fm_match.group(1))
            if not isinstance(loaded, dict):
                errors.append(f"{rel}: frontmatter must be a YAML mapping")
                continue
            name = loaded.get("name")
            if not isinstance(name, str) or not name_re.match(name):
                errors.append(f"{rel}: invalid skill name {name!r}")
            elif name != skill_file.parent.name:
                errors.append(
                    f"{rel}: skill name {name!r} does not match directory {skill_file.parent.name!r}"
                )
            else:
                disk_skills.add(name)
            desc = loaded.get("description")
            if not isinstance(desc, str) or not desc.strip().startswith("Use when"):
                errors.append(
                    f"{rel}: description must be a non-empty string starting with 'Use when'"
                )

        agents_text = (self.repo_root / "AGENTS.md").read_text(encoding="utf-8")
        section_match = re.search(
            r"(?ms)^## Workspace Skills[^\n]*\n(.*?)(?=^## |\Z)", agents_text
        )
        if section_match is None:
            errors.append("AGENTS.md: missing '## Workspace Skills' section")
        else:
            indexed_skills = set(
                re.findall(r"(?m)^\|\s*`([a-z0-9-]+)`\s*\|", section_match.group(1))
            )
            missing_from_agents = sorted(disk_skills - indexed_skills)
            missing_from_disk = sorted(indexed_skills - disk_skills)
            if missing_from_agents:
                errors.append(
                    f"AGENTS.md missing workspace skills: {missing_from_agents}"
                )
            if missing_from_disk:
                errors.append(
                    f"AGENTS.md lists nonexistent workspace skills: {missing_from_disk}"
                )

        self.assertEqual(
            errors, [], "Workspace skill validation errors:\n" + "\n".join(errors)
        )
