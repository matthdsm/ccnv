"""Render and validate nf-metro animated SVG diagrams for the ccnv docs site and README."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DIAGRAMS_SRC_DIR = REPO_ROOT / "docs" / "src" / "diagrams"
DOCS_PUBLIC_DIAGRAMS_DIR = REPO_ROOT / "docs" / "public" / "diagrams"
README_DIAGRAM_STEM = "readme-pipeline"
README_OUTPUT_SVG = REPO_ROOT / "docs" / "assets" / "readme-pipeline.svg"


def _build_manifest_jobs(
    sources: list[Path],
    *,
    include_readme: bool,
) -> list[dict[str, object]]:
    jobs: list[dict[str, object]] = []
    for src in sources:
        is_readme = src.stem == README_DIAGRAM_STEM
        if is_readme and not include_readme:
            continue
        output = (
            README_OUTPUT_SVG
            if is_readme
            else DOCS_PUBLIC_DIAGRAMS_DIR / f"{src.stem}.svg"
        )
        jobs.append(
            {
                "input": str(src),
                "output": str(output),
                "theme": "transparent",
                "responsive": True,
                "embed_font": True,
                "validate": True,
                "layout_options": {
                    "animate": True,
                    "fold_threshold": 7,
                    "diamond_style": "symmetric",
                    "line_order": "definition",
                    "center_ports": True,
                },
            }
        )
    return jobs


def _ensure_trailing_newline(svg_path: Path) -> None:
    text = svg_path.read_text(encoding="utf-8")
    if not text.endswith("\n"):
        svg_path.write_text(text + "\n", encoding="utf-8")


def _run_nf_metro(args: list[str]) -> None:
    nf_metro_bin = Path(sys.executable).parent / "nf-metro"
    cmd = [str(nf_metro_bin) if nf_metro_bin.is_file() else "nf-metro", *args]
    result = subprocess.run(
        cmd, check=False, cwd=REPO_ROOT, capture_output=True, text=True
    )
    if result.returncode != 0:
        if result.stdout:
            print(result.stdout, file=sys.stderr)
        if result.stderr:
            print(result.stderr, file=sys.stderr)
        raise SystemExit(result.returncode)


def render_diagrams(
    *, include_readme: bool = False, check_geometry: bool = True
) -> list[Path]:
    """Validate and render metro-map .mmd files to animated responsive SVGs."""
    sources = sorted(DIAGRAMS_SRC_DIR.glob("*.mmd"))
    if not sources:
        raise SystemExit(f"No .mmd diagram sources found in {DIAGRAMS_SRC_DIR}")

    jobs = _build_manifest_jobs(sources, include_readme=include_readme)
    if not jobs:
        raise SystemExit("No diagram render jobs selected")

    # Always syntax-validate every source (including readme-pipeline.mmd).
    for src in sources:
        _run_nf_metro(["validate", str(src)])

    # Prune stale site SVGs when rebuilding docs/public/diagrams/.
    outputs = [Path(str(job["output"])) for job in jobs]
    public_dir = DOCS_PUBLIC_DIAGRAMS_DIR.resolve()
    expected_public = {
        path.resolve() for path in outputs if path.resolve().parent == public_dir
    }
    if DOCS_PUBLIC_DIAGRAMS_DIR.is_dir():
        for existing in DOCS_PUBLIC_DIAGRAMS_DIR.glob("*.svg"):
            if existing.resolve() not in expected_public:
                existing.unlink()

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".json", encoding="utf-8", delete=False
    ) as manifest_file:
        json.dump(jobs, manifest_file, indent=2)
        manifest_path = Path(manifest_file.name)

    try:
        _run_nf_metro(["render-many", str(manifest_path)])
    finally:
        manifest_path.unlink(missing_ok=True)

    for svg_path in outputs:
        _ensure_trailing_newline(svg_path)
        if check_geometry:
            _run_nf_metro(["validate-svg", "--geometry", str(svg_path)])

    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render and validate nf-metro animated SVG diagrams for ccnv."
    )
    parser.add_argument(
        "--readme",
        action="store_true",
        help="Also regenerate the committed static README SVG (docs/assets/readme-pipeline.svg).",
    )
    parser.add_argument(
        "--skip-geometry",
        action="store_true",
        help="Skip post-render validate-svg --geometry verification.",
    )
    args = parser.parse_args()
    outputs = render_diagrams(
        include_readme=args.readme,
        check_geometry=not args.skip_geometry,
    )
    print(f"Rendered and validated {len(outputs)} metro map SVGs.")


if __name__ == "__main__":
    main()
