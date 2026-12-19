# `ccnv` Agent Guidelines

Project instructions and high-level architecture for agents working on `ccnv`. Detailed specifications live in on-demand workspace skills under `.agents/skills/` (listed below).

## Project Overview

`ccnv` is an independent Python bioinformatics toolkit for Copy Number Variation (CNV) analysis in WGS at any coverage, building on within-sample reference normalization (Straver et al., 2014; Raman et al., 2019).

### Core Stack

- **Language:** Python 3.12+
- **Compiled Extensions:** Rust PyO3 (`abi3-py312`) extension (`crates/ccnv-core`, `ccnv._core`) wrapping `noodles` (BAM/CRAM/FASTA/BGZF/Tabix/CSI) + `bigtools` (BigWig), plus weighted L2 PELT segmentation (`pelt_weighted_l2`).
- **CLI Framework:** Typer.
- **Data Science:** NumPy, SciPy, Scikit-learn, PyArrow (`ruptures>=1.1.10` is a `dev`-only segmentation parity oracle).
- **Serialization & Templating:** PyYAML (direct typed Python schema validation), Jinja2.
- **Environment & Dependencies:** [Pixi](https://pixi.sh). `default` includes `dev`; `prod` has runtime deps only (used in Docker); `docs` is an isolated Astro Starlight env (Node.js + Griffe + `nf-metro`); `galaxy` is an isolated `planemo` env.
- **Linting & Testing:** Prek, Ruff, Pytest (`unittest` style tests).

## Architecture Summary

### Pipeline Stages

Five organism-agnostic stages (no fixed human chromosome layout):

1. **`extract`**: Stream BAM/CRAM via Rust `ccnv._core`, bin 9 coordinate-free channels + fragmentomics metadata into Schema `3.0.0` sample Parquet and `<prefix>.ccnv.extract_qc.json`.
2. **`ref-gc`**: Pre-parse uncompressed reference FASTA into reusable Schema `3.0.0` GC track Parquet (`<prefix>.gc.ccnv`) and `<prefix>.ccnv.ref_gc_qc.json`.
3. **`reference`**: Screen cohort anomalies, normalize depth (1 Mb DESeq2) and GC/mappability/fragmentomic covariates, fit SVHT PCA, Prototype Graph, Smyth EB + arm variance, and anchored sex branches (`--mode germline | prenatal`).
4. **`ref-qc`**: Audit reference Parquet and emit `<prefix>.ccnv.ref_qc.json` with `PASS`, `WARN`, or `FAIL` verdict.
5. **`predict`**: Autosomal-anchored normalization, MAPQ and prototype variance weighting, Rust PELT variance-inflated BIC segmentation, BLUE Z-scores, constitutional integer + germline mosaic calling, BED/VCFv4.2/offline Plotly HTML reports, and `<prefix>.ccnv.predict_qc.json`.

### Module Layout

- `src/ccnv/`: `cli.py`, `extract.py`, `reference.py`, `ref_gc.py`, `ref_qc.py`, `predict.py`.
- `src/ccnv/models/`: Domain types, buffers, configs, results, schemas, metadata, prenatal metadata codec, validation, exceptions.
- `src/ccnv/io/`: Alignments, external/bundled GRCh38 tracks, genes, samplesheets, versioned Parquet.
- `src/ccnv/stats/`: Pure math/ML kernels (PCA, Prototype Graph, gonosome, mosaic, segmentation, super-blocks, regression, prenatal math/SCA, fragmentomics).
- `src/ccnv/features/`: Transforms, binning/rebinning, cohort alignment/QC, CNV branch fitting, covariates, normalization, sex, prenatal pipelines.
- `src/ccnv/qc/`: Sample, reference, and prediction QC metrics plus SHA-256 provenance fingerprinting.
- `src/ccnv/report/`: Bgzipped/tabix BED, VCFv4.2, ISCN 2020/2024 notation, offline Plotly HTML viewer.
- `crates/ccnv-core/`: Rust extension (`ccnv._core`).

### Storage Invariants

- Schema `3.0.0` (clean break from `2.0.0`); all internal and BED coordinates are 0-based half-open.
- Alignment-header contig names, order, lengths, and partial final bins are authoritative; readers reject incompatible versions, layouts, or bounds.

## Development Workflow

- **Core Pixi Tasks:** `pixi run lint` (Ruff lint), `pixi run format` (Ruff format), `pixi run test` (Pytest), `pixi run hooks` (`prek`). Prefer `pixi run <command>` whenever a Pixi task exists.
- **Code Style:** Follow Ruff config in `pyproject.toml`; run import sorting before commit; use maximal type annotations.
- **PRs & Changelog:** All changes go through PRs. Record every PR (except Dependabot) in `CHANGELOG.md` using 1–2 concise user-facing sentences (max 300 visible chars, enforced by `tests/test_docs_markdown.py`).
- **Testing Tiers:**
  - Contract tests: `tests/test_contracts.py`, `tests/test_cli_provenance.py`, `tests/test_docs_markdown.py`, `tests/test_starlight_docs_plugins.py`, `tests/test_api_docs_contracts.py`, `tests/test_galaxy.py`.
  - Functional tests: high computational coverage (`ruptures` parity oracle vs `ccnv._core.pelt_weighted_l2`).
  - Pipeline tests: BAM + CRAM E2E coverage in `tests/test_pipeline.py`.

## Always-On Rules

- Keep GitHub Actions on latest versions; never revert to older versions.
- Make surgical bug fixes paired with a matching test case.
- Synchronize `AGENTS.md`, relevant skills, `README.md`, Python/`.pyi` docstrings, and `docs/src/content/docs/` (including `architecture.md` Mermaid DAGs) when changing modules, symbols, signatures, call graphs, CLI flags, or workflows.

## Workspace Skills (Load on Demand)

Activate the matching skill before working in its area:

| Skill | When to Activate |
| --- | --- |
| `ccnv-architecture` | Pipeline stage internals, Rust `ccnv._core` bindings, module boundaries, or Schema `3.0.0` Parquet contracts. |
| `ccnv-prenatal` | `--mode prenatal`, fetal fraction estimators, SCA/`--twins`, fragmentomics/motifs, origin calling, or prenatal `ref-qc`. |
| `ccnv-docs-markdown` | Editing Markdown (`docs/src/content/docs/`, `README.md`, `AGENTS.md`, `CHANGELOG.md`), API docstrings, Mermaid DAGs, or `nf-metro` diagrams. |
| `ccnv-cli-provenance` | Adding/modifying `src/ccnv/cli.py` subcommands/flags, stage QC JSON provenance, SHA-256 checksums, or `galaxy/` wrappers. |
| `ccnv-release-and-ci` | Releases, `update-genes`, `bump-version`, `bump-schema`, Galaxy publishing, `.github/workflows/ci.yml`, or `Dockerfile`. |
