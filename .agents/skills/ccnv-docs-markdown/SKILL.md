---
name: ccnv-docs-markdown
description: Use when editing or creating Markdown files in ccnv (docs/src/content/docs, README.md, AGENTS.md, CHANGELOG.md), Python or _core.pyi API docstrings, architecture.md Mermaid call-graph DAGs, or nf-metro diagrams.
---

# ccnv Docs, Markdown, and API Sync

Enforces dual-target Markdown/LaTeX contracts checked by `tests/test_docs_markdown.py`, API docstring/DAG parity checked by `tests/test_api_docs_contracts.py`, and Starlight builds via `pixi run -e docs docs-build`.

**Violating the letter of these rules fails CI.**

## Shared Rules (All `.md` Files)

- No hard-wrapped lines; keep each paragraph and list item on one logical line.
- Separate block elements (headings, tables, blockquotes, admonitions, fenced code, lists, `$$`) from prose with blank lines.
- Mermaid blocks: no blank lines inside; quote node labels containing parentheses or brackets.
- Tables: consistent column counts; escape pipes inside math (`\|` or `\vert`, never bare `|`).
- LaTeX: no leading/trailing spaces inside delimiters (`$x$`, not `$ x $`); brace compound superscripts (`^{\ast}`, `^{\top}`); use `\mathrm{...}` or `\text{...}` (never `\operatorname`); use `\lt`/`\gt` (never bare `<`/`>`); never put `%` inside `$...$` or `$$...$$` (write `10%`, `$\le 5$%` in Starlight, or ``$`\le 5`$%`` in GFM).
- Display math: place `$$` on its own lines at column 0 (never inline `$$expr$$` or indented inside lists).
- Links: valid repo-relative links only; no `file:///` URLs, absolute local paths, or unlinked `` `[src/ccnv/...]` `` pseudo-links.

## Target-Specific Rules

| Rule | Starlight (`docs/src/content/docs/**/*.md`) | GFM (`README.md`, `AGENTS.md`, `CHANGELOG.md`, `LICENSE.md`, `src/**/README.md`, `tests/**/README.md`, `.agents/skills/**/*.md`) |
| --- | --- | --- |
| Frontmatter / H1 | Valid YAML `title` (+ optional `description`/`slug`); no `# ` H1 in body; add slug to `docs/astro.config.mjs` `sidebar`. | Standard Markdown headings. |
| Inline math | Always `$...$`; never `` $`...`$ `` (`remark-math` breaks); never put `$` in headings. | Use `` $`...`$ `` when touching `-`, `–`, `(`, `)` or containing `{`, `}`, `_`, `*`. |
| Display math | Standard `$$...$$`; single `\\` row breaks in `\begin{cases}` (never `\\\\`). | Use `$$...$$` (avoid ```` ```math ```` workaround); `\lbrace`/`\rbrace`, `^{\ast}`, `\quad`, and `\\\\` in `\begin{cases}`. |
| Callouts | `:::note`, `:::tip`, `:::caution`, `:::danger`, `:::code-tabs` (no prose inside `code-tabs`, no nesting, blank lines outside). | GitHub alerts (`> [!NOTE]`, `> [!WARNING]`, etc.); never `:::` or `!!!`. |

## API Docstrings, Call Graphs, and Changelog

- **API & DAG sync**: Any add/remove/move/rename under `src/ccnv/` or `crates/ccnv-core/`, or signature/contract/call-edge change, requires updating Python docstrings (`src/ccnv/_core.pyi` for Rust) and the 5 Mermaid call-graph DAGs in `docs/src/content/docs/architecture.md` in the same PR (`starlight-pydocs`/Griffe extracts `/ccnv/api/ccnv/...`).
- **`CHANGELOG.md`**: Every PR (except Dependabot) must add concise user-facing bullets: 1–2 short sentences, max 300 visible chars, what + why only. No helper names, test filenames, or low-level constants.
- **Pixi docs tasks**: `docs-diagrams` (renders `docs/src/diagrams/*.mmd` via `nf-metro`; pass `--readme` to `scripts/render_metro_diagrams.py` for `docs/assets/readme-pipeline.svg`), `docs-build` (diagrams + `docs-install` + `docs/dist/`), `docs-serve` (hot reload).

## Verification

Run before finishing (do not defer to CI):

```bash
pixi run pytest -q tests/test_docs_markdown.py tests/test_starlight_docs_plugins.py tests/test_api_docs_contracts.py
pixi run -e docs docs-build
```

## Rationalizations to Reject

| Excuse | Reality |
| --- | --- |
| "I'll skip `docs-build` locally and let CI check it" | Broken KaTeX, orphan sidebar slugs, and `code-tabs` errors fail CI after push. Run it locally. |
| "I'll use `10\%` inside `$...$` or `w^*` / `\{0,1\}`" | `%` comments out closing TeX delimiters; GFM unescapes `\\`, `\{`, `\}`, and `^*`. Use `10%` outside math, `\lbrace`/`\rbrace`, `^{\ast}`, `\quad`, `\\\\`. |
| "I'll wrap GFM display math in ```` ```math ```` to skip escaping" | Masks contract checks; use `$$...$$` with repo GFM rules so both renderers match. |
| "I'll skip `src/**/README.md` or prose doc updates" | Stale symbols drift from `architecture.md` and API docs. Update in the same PR. |

## Red Flags — STOP

- Putting `%` inside `$...$` or `$$...$$`
- Bare `<`, `>`, or unescaped `|` inside table math
- `` $`...`$ `` or `# ` H1 inside `docs/src/content/docs/`
- Single `\\` or `\{`/`\}`/`^{*}`/`\;` in GFM `$$...$$`
- Skipping `docs-build` or `test_docs_markdown.py` under time pressure
