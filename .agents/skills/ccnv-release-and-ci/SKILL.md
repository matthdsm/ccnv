---
name: ccnv-release-and-ci
description: Use when preparing a ccnv release, bumping package or Parquet schema versions, refreshing bundled GRCh38 clinical gene curations, publishing Galaxy wrappers, or editing .github/workflows/ci.yml or Dockerfile.
---

# ccnv Releases, CI, and Docker

Reference runbook for version/schema bumps, bundled clinical gene refreshes, Galaxy Tool Shed publishing, GitHub Actions CI/CD, and container builds.

## Release & Maintenance Pixi Tasks

Run these in order before a release:

| Task | Purpose & Files Touched |
| --- | --- |
| `pixi run update-genes [--date YYYY-MM-DD]` | **Mandatory before release.** Fetches open-license clinical gene curations (ClinGen + GenCC + HGNC + NCBI RefSeq Select/Curated), regenerates `src/ccnv/io/genes_hg38.tsv.gz` and `src/ccnv/io/genes_hg38_provenance.json`, and updates Section 4 of `docs/src/content/docs/outputs/visualization.md`. |
| `pixi run bump-version <version> [--date YYYY-MM-DD] [--allow-empty]` | Verifies/stamps gene provenance, bumps version in `pyproject.toml`, `src/ccnv/__init__.py`, `Cargo.toml`, `Cargo.lock`, `galaxy/macros.xml`, `CITATION.cff` (non-dev only: `version`, `date-released`), pre-1.0 alpha banners (`README.md`, `CHANGELOG.md`, `docs/src/content/docs/index.md`), and finalizes `CHANGELOG.md`. |
| `pixi run bump-schema <version\|major\|minor\|patch> [--keep-previous]` | Bumps Parquet `SCHEMA_VERSION` and `SUPPORTED_SCHEMA_VERSIONS` in `src/ccnv/models/metadata.py`, docstrings, Markdown docs (including `AGENTS.md` and `.agents/skills/`), and contract tests. |
| `pixi run -e galaxy bump-galaxy` | Publishes updated Galaxy wrappers (`galaxy/`) to the Main Tool Shed via `planemo shed_update`. |
| `pixi run docker-build` | Builds local `linux/amd64` Docker image (`ghcr.io/matthdsm/ccnv:dev`). |

## GitHub Actions CI/CD (`.github/workflows/ci.yml`)

- **Always keep GitHub Actions on latest versions**; never revert to older action tags.
- **Every push and PR runs**: `lint`, `cargo test --no-default-features`, `cargo clippy --no-default-features -- -D warnings`, `docs-build`, `test`, and `hooks`.
- **PR gate**: all PRs (except Dependabot) must modify `CHANGELOG.md`.
- **Push to `master`**: builds Docker image and pushes to GHCR tagged commit SHA + `latest`.
- **Published GitHub Release**:
  - Builds PyPI-compliant multi-platform `abi3` wheels (`manylinux_2_28` on `ubuntu-latest` `x86_64` and `ubuntu-24.04-arm` `aarch64`, plus `macos-latest` `aarch64-apple-darwin`) and `sdist` via `PyO3/maturin-action@v1` under read-only `wheel` permissions (`contents: read`).
  - Attaches artifacts to the release in `publish-release` (`contents: write`).
  - Publishes non-prerelease wheels + `sdist` with PEP 740 attestations to PyPI (`https://pypi.org/project/ccnv/`) via OIDC Trusted Publishing (`publish-pypi`, env `pypi`, `pypa/gh-action-pypi-publish@release/v1`).
  - Pushes GHCR image tagged commit SHA, version (release tag minus leading `v`), and `stable` (non-prereleases only).

## Docker Image Invariants

- Published at `ghcr.io/<owner>/<repo>` (currently `ghcr.io/matthdsm/ccnv`), multi-platform manifest `linux/amd64` + `linux/arm64`.
- `build` stage compiles the Rust extension; runtime stage installs the `prod` Pixi environment via `pixi install --locked` and strips `rustlib` and build artifacts.
- Slim runtime image must not contain `rustc`, `pysam`, `pybigwig`, or `ruptures`.
- `ENTRYPOINT` is `/app/entrypoint.sh` (activates the `prod` Pixi env); default `CMD ["ccnv"]`.
