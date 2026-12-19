---
name: ccnv-release-and-ci
description: Use when preparing a ccnv release, bumping package or Parquet schema versions, refreshing bundled GRCh38 clinical gene curations, publishing Galaxy wrappers, or editing .github/workflows/ci.yml, .github/workflows/docs.yml, or Dockerfile.
---

# ccnv Releases, CI, and Docker

Reference runbook for version/schema bumps, bundled clinical gene refreshes, Galaxy Tool Shed publishing, GitHub Actions CI/CD, and container builds.

## Release & Maintenance Pixi Tasks

Run these in order before a release:

| Task | Purpose & Files Touched |
| --- | --- |
| `pixi run update-genes [--date YYYY-MM-DD]` | **Mandatory before release.** Fetches open-license clinical gene curations (ClinGen + GenCC + HGNC + NCBI RefSeq Select/Curated), regenerates `src/ccnv/io/genes_hg38.tsv.gz` and `src/ccnv/io/genes_hg38_provenance.json`, and updates Section 4 of `docs/src/content/docs/outputs/visualization.md`. |
| `pixi run bump-version <version> [--date YYYY-MM-DD] [--allow-empty]` | Verifies/stamps gene provenance, bumps version in `pyproject.toml`, `src/ccnv/__init__.py`, `Cargo.toml`, `Cargo.lock`, `galaxy/macros.xml`, `CITATION.cff` (non-dev only: `version`, `date-released`), pre-1.0 alpha banners (`README.md`, `CHANGELOG.md`, `docs/src/content/docs/index.md`), and finalizes `CHANGELOG.md`. |
| `pixi run bump-schema <version\|major\|minor\|patch> [--keep-previous]` | Bumps Parquet `SCHEMA_VERSION` and `SUPPORTED_SCHEMA_VERSIONS` in `src/ccnv/models/metadata.py`, docstrings, Markdown docs (including `AGENTS.md` and `.agents/skills/`), and contract tests. `--keep-previous` retains existing versions in `SUPPORTED_SCHEMA_VERSIONS` instead of replacing with `[new_ver]`. |
| `pixi run -e galaxy bump-galaxy` | Publishes updated Galaxy wrappers (`galaxy/`) to the Main Tool Shed via `planemo shed_update`. |
| `pixi run docker-build` | Builds local `linux/amd64` Docker image (`ghcr.io/matthdsm/ccnv:dev`). |

## GitHub Actions CI/CD (`.github/workflows/ci.yml`, `.github/workflows/docs.yml`)

- **Always keep GitHub Actions on latest versions**; never revert to older action tags.
- **`checks`** (`contents: read`, `pull-requests: read`): runs in `ci.yml` on `push` (`master`) and `pull_request` ignoring docs-only paths (`docs/**`, `README.md`, `CHANGELOG.md`, `AGENTS.md`, `.agents/**`, `LICENSE.md`, `CITATION.cff`, `scripts/render_metro_diagrams.py`, `.github/workflows/docs.yml`) and unfiltered on `release`; installs only the `default` Pixi env and runs `lint`, `cargo test --no-default-features`, `cargo clippy --no-default-features -- -D warnings`, `test`, and `hooks`, plus PR `CHANGELOG.md` gate (except `dependabot[bot]`). No `docs-build`.
- **`docs.yml`** (`build`, `deploy`): runs on `push` (`master`/`main`) and `pull_request` only for `docs/**`, `scripts/render_metro_diagrams.py`, and `.github/workflows/docs.yml` (plus `workflow_dispatch`); builds via `pixi run -e docs docs-build`, runs docs contract unittests (`tests/test_docs_markdown.py`, `tests/test_starlight_docs_plugins.py`, `tests/test_api_docs_contracts.py`), and deploys GitHub Pages on `master`/`main` for `push` or `workflow_dispatch`.
- **`docker`** (`contents: read`, `packages: write`): runs on `master` push (`<sha>`, `latest`) and published releases (`<sha>`, `<version>`, plus `stable` on non-prereleases). On releases, runs `python3 scripts/verify_release.py` and rejects development version tags (`*dev*`).
- **`wheel`** (`contents: read`): runs on published releases; verifies via `python3 scripts/verify_release.py`; builds multi-platform `abi3` wheels (`manylinux_2_28` on `ubuntu-latest` `x86_64` and `ubuntu-24.04-arm` `aarch64`, plus `macos-latest` `aarch64-apple-darwin`) and `sdist` via `PyO3/maturin-action@v1`.
- **`publish-release`** (`contents: write`): attaches wheel + `sdist` artifacts to the GitHub Release via `gh release upload --clobber`.
- **`publish-pypi`** (`id-token: write`, `environment: pypi`): publishes non-prerelease wheels + `sdist` with PEP 740 attestations to PyPI (`https://pypi.org/project/ccnv/`) via `pypa/gh-action-pypi-publish@release/v1`.

## Docker Image Invariants

- Published at `ghcr.io/<owner>/<repo>` (currently `ghcr.io/matthdsm/ccnv`), multi-platform manifest `linux/amd64` + `linux/arm64`.
- `build` stage compiles the Rust extension; runtime stage installs the `prod` Pixi environment via `pixi install --locked` and strips `rustlib` and build artifacts.
- Slim runtime image must not contain `rustc`, `pysam`, `pybigwig`, or `ruptures`.
- `ENTRYPOINT` is `/app/entrypoint.sh` (activates the `prod` Pixi env); default `CMD ["ccnv"]`.

## Verification

```bash
pixi run pytest -q tests/test_release_tasks.py
pixi run docker-build
```

## Common Mistakes

- Running `bump-version` before `update-genes` (gene provenance validation fails).
- Tagging a `*dev*` version as a GitHub Release (`docker` and `wheel` reject dev tags via `scripts/verify_release.py`).
- Reverting GitHub Action tags to older versions.
- Leaking `rustc`, `pysam`, `pybigwig`, or `ruptures` into the runtime `prod` Docker image.
