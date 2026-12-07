# `ccnv` Agent Guidelines

Project instructions + architecture context for agents working on `ccnv`.

## Project Overview

`ccnv` = independent Python bioinformatics toolkit for Copy Number Variation (CNV) analysis in WGS at any coverage, building on within-sample reference normalization (Straver et al., 2014; Raman et al., 2019).

### Core Stack

- **Language:** Python 3.12+
- **Compiled Extensions:** Rust PyO3 (`abi3-py312`) extension (`crates/ccnv-core`, `ccnv._core`) wrapping `noodles` (BAM/CRAM/FASTA/BGZF/Tabix/CSI) + `bigtools` (BigWig), plus weighted L2 PELT segmentation (`pelt_weighted_l2`)
- **CLI Framework:** Typer
- **Data Science:** NumPy, SciPy, Polars, Scikit-learn, PyArrow (`ruptures>=1.1.10` = `dev`-only optional dep, segmentation parity test oracle only)
- **Serialization & Validation:** PyYAML (direct typed Python schema validation)
- **Templating:** Jinja2
- **Environment & Dependency Management:** [Pixi](https://pixi.sh). `default` env has `dev` feature; `prod` has runtime deps only (no test/lint tools), installed in Docker image; `docs` = isolated env with Node.js + Griffe for Astro Starlight site (`docs/`).
- **Linting:** Prek & Ruff
- **Testing:** Pytest (`unittest` style tests)

## Architectural Context

### Pipeline Stages

1. **Extract:** Stream BAM/CRAM once per contig via Rust `ccnv._core` scanner (`noodles-bam`, `noodles-cram`), filter reads, bin paired-end proper pairs by fragment midpoint (`TLEN > 0`) or single-end reads by 0-based `reference_start`, write canonical sample Parquet + deterministic QC metadata + stage-tagged extract QC JSON (`<prefix>.ccnv.extract_qc.json`). Populates per-bin `count`, `paired_count`, `frag_len_sum`, `short_frag_count` ($`[80, 150]\text{ bp}`$), `endpoint_count`, `frag_gc_sum`, 24 fixed-edge piecewise-uniform (20 bp, 10 bp, 50 bp, 201 bp) fragment length bands `frag_bands`, plus `ccnv.fragmentomics` metadata (size landmarks, 571-bin length histograms, 256-element 5' 4-mer motif counts). Canonical chromosomes only (1-22, X, Y in UCSC or plain spelling) unless `--all-contigs`; skip mitochondrial, ALT, decoy, random, unplaced, EBV contigs. `-t/--threads` = CPU budget for parallel tile streaming/decompression; single-threaded streams sequentially without index, multi-threaded partitions contigs into 50 Mb tiles via `.bai`/`.csi`/`.crai` indexes. Output follows header order. Sample QC tracks effective reads examined, kept, filtered strictly on binned target contigs.
2. **Ref-GC:** Pre-parse uncompressed reference FASTA once via `ccnv._core.scan_fasta_gc_counts` (`.fai`-indexed contigs parallel across `-t/--threads` via `rayon`, else sequential without `.fai`) into compact Schema `2.0.0` zstd Parquet GC track (`<prefix>.gc.ccnv`, `ArtifactKind.GC_TRACK`) storing coordinate-free additive per-bin counts (`gc_bases`, `valid_bases`, `gc_quantile_counts[8]`) + `<prefix>.ccnv.ref_gc_qc.json`. Canonical chromosomes only unless `--all-contigs`. Passing `.gc.ccnv` to `--gc` in `reference` or `predict` shares exact `tracks.counts_to_gc_arrays` converter with direct FASTA scanning; supports exact bin-size loads + integer-multiple coarsening (`target_bin_size % track.bin_size == 0`) via `np.add.reduceat`.
3. **Reference:** Ingest cohort via root-list YAML/JSON samplesheet (`-s/--samplesheet`) or build flat uniform-depth model from reference FASTA (`--fasta`). Validate sample layouts (reject mixed paired-end/single-end cohorts), rebin sample buffers to target bin size (default 5000 bp) when contig lengths match (vectorized NumPy `reduceat` fast-path preserving channels on integer-multiple coarsening, or cumulative knot interpolation on `count` only while zeroing fragmentomic channels + dropping `ccnv.fragmentomics` on non-nested grids), run pre-reference 4-check cohort anomaly screening (`cohort_qc.screen_cohort_samples`: low-depth/empty-autosome, GC-detrended autosomal imbalance, unified sex quarantine, streaming adjacent-bin dispersion noise; `--cohort-qc-action exclude|warn|fail`, default `exclude`; anonymous `ccnv.model.cohort_qc` summary in Parquet + basename details in `reference_qc.json`), normalize depth via DESeq2 median-of-ratios size factors over 1 Mb super-blocks, optionally load GC (`--gc`) + mappability BigWig (`--mappability`) via `noodles`/`bigtools` to mask low-mappability/high-N bins (`--min-mappability`, default 0.5) and remove per-sample multiplicative GC/mappability/fragmentomic bias via zero-inclusive `PoissonRegressor` (200 bp GC quantiles on grids $`\ge 25{,}000\text{ bp}`$, else quantile B-splines), fit deterministic PCA with Gavish-Donoho SVHT rank selection on variance-whitened residuals, build global signal-space Prototype Graph ($`M \le 2{,}048`$) querying $`k=4`$ nearest prototypes with soft inverse-distance weights + LOCO donor eval, compute Smyth Empirical Bayes moderated biological overdispersion (`squeeze_var`, `bio_dispersion`), write reference Parquet + reference QC (`<prefix>.ccnv.reference_qc.json`, skipped on `--no-qc-report`). Supports `--mode germline | prenatal` (default `germline`). In `--mode prenatal`: fit 5 kb `chrY` `FFY` (closed-form Poisson MSY MLE), coarsen 5 kb counts in memory to 100 kb (`--prenatal-binsize`, default 100000 bp) for `FFA` (unscaled PCA + convex logit-link `RidgeCV`/`ElasticNetCV` ensemble) + forward-calibrated $`R_X`$ baseline regression, deconvolve fetal/maternal fragment length densities ($`\hat{p}_F(L)`$, $`\hat{p}_M(L)`$), apply reference-side 24-band Fisher read weighting $`w^{\ast}_{0.08}`$, fit 36-feature standardized logit-link `FF_size` ensemble, partition `female_sex` (diploid `XX` baseline) + `male_sex` branches via prenatal sex classification, persist `prenatal_autosomal` (100 kb) + `prenatal_ffy` (5 kb) branches + `ccnv.prenatal` scalar metadata.
4. **Ref-QC:** Audit reference Parquet, emit `<prefix>.ccnv.ref_qc.json` + stderr usability verdict (`PASS`, `WARN`, `FAIL`), plus prenatal summary block for prenatal references.
5. **Predict:** Project + normalize sample from `.bam`, `.cram` (with `--fasta`), or `.ccnv` Parquet (stream alignments directly or rebin counts in memory to reference coordinates), scale depth via 1 Mb super-blocks, apply stored or overridden (`--gc`, `--mappability`, `--min-mappability`) GC/mappability/fragmentomic normalization before robust `HuberRegressor` PCA projection, build within-sample references via weighted prototype medians, synthesize depth-decomposed Empirical Bayes inverse-variance precision weights, pre-split contigs at masked gaps $`\gt 2\text{ Mb}`$ into euchromatic arm blocks, segment via compiled Rust PELT `ccnv._core.pelt_weighted_l2` with mBIC penalty, score via multi-scale BLUE Z-scores, call gain/loss via discrete integer copy-number Bayes factors ($`CN \in \lbrace 0, 1, 2, 3, 4+\rbrace`$) resolving homozygous deletions ($`CN=0`$) down to $`0.1\times`$ coverage, write single-pass bgzipped/indexed bin/segment/call BED (trailing ISCN 2020/2024 notation in `_calls.bed.gz`), optional VCFv4.2 (`--vcf`, adding `INFO/ISCN` to `_calls.vcf.gz`, opt-in `--bins-vcf`), self-contained offline Plotly HTML (`_plot.html`, bundled `plotly-gl2d-2.35.2.min.js.gz`, bundled GRCh38 cytobands auto-loaded when canonical lengths match `hg38` or via `--cytobands` even under `--no-plot`, bundled GRCh38 ClinGen + GenCC genes auto-loaded on `hg38` or via `--genes`, synced collapsible aberrations table with ISCN + `<sample>_aberrations.tsv` export), and prediction QC (`<prefix>.ccnv.predict_qc.json`). Supports `--mode germline | prenatal` (default `germline`) with strict reference mode validation + `--twins` for known twins. In prenatal mode: normalize `chrX` against diploid `XX` (`female_sex`) branch; evaluate `FFY`, `FFX`, `FFA` (degenerate $`\lVert \mathbf{w}_{\text{olm}} \rVert_2`$ variance scaling via `effective_ffa_sigma`), `FF_size`; classify sex chromosome aneuploidies (`XX`, `XY`, `XO`, `XXX`, `XXY`, `XYY`, `DISCORDANT_MIXED`) via 4D erfc ray-marginalized Gaussian mixture alongside 2-fetus twin stoichiometry (`FF`, `FM`, `MM`, `twin_probability`, `male_ff`, `female_ff`) via `classify_twin_pregnancy` (preserving both `sca` + `twin` in `<prefix>.ccnv.predict_qc.json`); pick Student-$`t_4`$ IRLS precision-fused `active_ff`; normalize male-fetus (`fetal_sex == "M"`) 5 kb clean MSY `chrY` from `prenatal_ffy` against FF-calibrated MSY Poisson baseline via `normalize_prenatal_chry` (scaling to `male_ff` in `FM` twins, diploid $`CN_0 = 2`$ in `MM` twins, haploid $`CN_0 = 1`$ else) for segmentation, BED/VCF, HTML plotting (omit `chrY` when `fetal_sex == "F"`); annotate segments with expected ratios, implied fetal fractions, discordance status/reasons (`SCA_DISCORDANT`, `SUB_FETAL_RATIO`, `SUPER_FETAL_RATIO`), short fragment ratio (`frag_short_ratio`), fragment length LLR (`frag_llr_size`), biological origin (`origin_call`) via 5-state coupled depth + Dirichlet-Multinomial engine (`FETAL_CONSTITUTIONAL`, `PLACENTAL_MOSAIC`, `MATERNAL_UNINHERITED`, `MATERNAL_AND_FETAL_INHERITED`, `MATERNAL_MOSAIC`, `INDETERMINATE` if max posterior $`\lt 0.80`$, calibrated to single-fetus + concordant-twin FF when `gestation == "twin"`); highlight discordant segments in HTML viewer; log prenatal/fragmentomic metrics + warnings in `<prefix>.ccnv.predict_qc.json`. Every stage QC JSON embeds `"run"` provenance (`tool`, `version`, `core_version`, `schema_version`, `command`, `argv`, `loglevel`, `parameters` including defaults + `checksum`, `started_at`, `duration_s`, `inputs`, `outputs`) with role-keyed `{path, size_bytes, sha256}` fingerprints (`sha256: null` when `--no-checksum`), order-invariant `inputs.cohort` (`{count, total_size_bytes, sha256}`) on cohort `reference` runs, `"bundled:..."` entries for auto-loaded GRCh38 cytobands (always on GRCh38) + genes (under `--plot`) in `predict`, and primary deliverables in `outputs` (excluding QC JSON + `.tbi`/`.csi` sidecars).

No fixed human chromosome layout; organism-agnostic.

### Module Structure

- `src/ccnv/cli.py`: `ccnv` Typer CLI + subcommands (`extract`, `reference`, `ref-gc`, `ref-qc`, `predict`).
- `src/ccnv/extract.py`: Extract orchestrator, parallel tile streaming via `ccnv._core`, effective read stats.
- `src/ccnv/reference.py`: Cohort + flat FASTA reference orchestrator (germline + prenatal).
- `src/ccnv/ref_gc.py`: Reference FASTA pre-parser into reusable Schema `2.0.0` GC track Parquet (`<prefix>.gc.ccnv`) + QC JSON.
- `src/ccnv/ref_qc.py`: Reference Parquet auditor + usability verdicts.
- `src/ccnv/predict.py`: Single-sample prediction, prototype normalization, Rust PELT segmentation, BLUE scoring, Bayes calling, reporting.
- `src/ccnv/models/`: Domain types, dataclasses, sample/branch array buffers, schemas, configs, metadata serializers, exceptions (`domain`, `buffers`, `config`, `results`, `schemas`, `metadata`, `validation`, `exceptions`).
- `src/ccnv/io/`: I/O for alignments, external tracks (GC, mappability, cytobands, clinical genes; bundled GRCh38 `cytoBand_hg38.gz`, `genes_hg38.tsv.gz`, `genes_hg38_provenance.json`), samplesheets, versioned Parquet (`alignments`, `tracks`, `genes`, `samplesheet`, `parquet`).
- `src/ccnv/stats/`: Pure math/ML kernels: Gavish-Donoho SVHT PCA, Prototype Graph, Smyth Empirical Bayes variance shrinkage, 1 Mb super-block scaling, weighted segmentation costs + multi-scale BLUE scoring, Poisson/B-spline regression, prenatal estimators, fragmentomics (`pca`, `neighbors`, `segmentation`, `superblocks`, `regression`, `prenatal_math`, `fragmentomics`).
- `src/ccnv/features/`: In-memory transforms, binning, cohort alignment/rebinning, pre-reference cohort anomaly screening, 1 Mb DESeq2 depth scaling, Poisson covariate correction, prenatal ref/inference, sex inference, fragmentomics (`binning`, `rebinning`, `cohort`, `cohort_qc`, `covariates`, `normalization`, `sex`, `prenatal`, `prenatal_grid`, `prenatal_origin`, `fragmentomics`).
- `src/ccnv/qc/`: QC metrics, SHA-256 provenance fingerprinting, verification, JSON serialization for samples/references/predictions (`sample`, `reference`, `predict`).
- `src/ccnv/report/`: Genomic outputs: bgzipped/tabix BED, VCFv4.2, ISCN 2020/2024 notation, offline Plotly HTML viewer (`bed`, `vcf`, `iscn`, `html`, `plotly-gl2d-2.35.2.min.js.gz`, `templates/genome_plot.html.j2`, `templates/genome_plot.css`, `templates/gene_track.js`, `templates/aberrations_table.js`, `templates/viewport_controls.js`, `templates/genome_plot_viewer.js`).
- `crates/ccnv-core/`: Rust extension (`ccnv._core`) wrapping `noodles` + `bigtools` for BAM/CRAM streaming, FASTA GC quantile scanning, BigWig overlap aggregation, single-pass BGZF/tabix/CSI writing, weighted L2 PELT (`pelt_weighted_l2`).

### Storage and Coordinate Contracts

- Schema `2.0.0`; all internal + BED coordinates 0-based half-open.
- Sample rows: 7 coordinate-free per-bin columns (`count`, `paired_count`, `frag_len_sum`, `short_frag_count`, `endpoint_count`, `frag_gc_sum`, `frag_bands`), coords reconstructed from `ccnv.contig_order`, `ccnv.contig_lengths`, `ccnv.bin_size`; metadata has `ccnv.qc` effective read metrics on target contigs + `ccnv.fragmentomics` (dropped only after non-nested in-memory rebinning).
- GC track rows (`<prefix>.gc.ccnv`, `ArtifactKind.GC_TRACK`): 3 coordinate-free additive count columns (`gc_bases`, `valid_bases`, `gc_quantile_counts[8]`) on implicit grid from `ccnv.contig_order`, `ccnv.contig_lengths`, `ccnv.bin_size`.
- Reference rows: 17 columns (`branch`, `contig`, `start`, `end`, `masked`, `gc`, `mappability`, `gc_quantiles`, `ref_frag_len`, `ref_ep_rate`, `pca_mean`, `pca_loadings`, `proto_ids`, `proto_weights`, `mean_distance`, `null_mean`, `bio_dispersion`). Branches: CNV (`autosomal`, `female_sex`, `male_sex`) + prenatal (`prenatal_autosomal` 100 kb, `prenatal_ffy` 5 kb `chrY`), scalar prenatal hyperparameters in `ccnv.prenatal`.
- Alignment-header contig names, order, lengths, partial final bins authoritative. Readers reject incompatible versions, layouts, bounds.

## Development Workflow

### CI Publish

GitHub Actions (`.github/workflows/ci.yml`) runs lint, tests, hooks on every push + PR. PRs (except Dependabot) must change `CHANGELOG.md`. After checks pass:

- Push to `master`: build Docker image, push to GHCR tagged commit SHA + `latest`.
- Published GitHub Release: build PyPI-compliant multi-platform `abi3` wheels (`manylinux_2_28` on `ubuntu-latest` `x86_64` + `ubuntu-24.04-arm` `aarch64`, `macos-latest` `aarch64-apple-darwin`) + `sdist` via `PyO3/maturin-action@v1` under read-only `wheel` perms (`contents: read`), attach to release in `publish-release` (`contents: write`), publish non-prerelease wheels + `sdist` with PEP 740 attestations to PyPI (`https://pypi.org/project/ccnv/`) via OIDC Trusted Publishing (`publish-pypi`, env `pypi`, `pypa/gh-action-pypi-publish@release/v1`), push GHCR image tagged commit SHA, version (release tag minus leading `v`), + `stable` (non-prereleases).

Images live at `ghcr.io/<owner>/<repo>` (currently `ghcr.io/matthdsm/ccnv`), multi-platform manifest `linux/amd64` + `linux/arm64`. Dockerfile compiles Rust extension in `build` stage, installs `prod` Pixi env via `pixi install --locked` (stripping `rustlib` etc.) — runtime image slim, no `rustc`, `pysam`, `pybigwig`, `ruptures`. `ENTRYPOINT` = `/app/entrypoint.sh` (activates `prod` Pixi env), default `CMD ["ccnv"]`.

### Pixi Tasks

Use `pixi run` for standard dev tasks:

- `pixi run lint`: Ruff lint.
- `pixi run format`: Ruff format.
- `pixi run test`: Run tests.
- `pixi run hooks`: Run pre-commit hooks (`prek`).
- `pixi run docker-build`: Build local `linux/amd64` Docker image (`ghcr.io/matthdsm/ccnv:dev`).
- `pixi run docs-diagrams`: Validate + render `docs/src/diagrams/*.mmd` metro-maps to animated transparent SVGs in `docs/public/diagrams/` via `nf-metro` (`pixi run -e docs docs-diagrams`; pass `--readme` to `scripts/render_metro_diagrams.py` for committed `docs/assets/readme-pipeline.svg`).
- `pixi run docs-build`: Render diagrams (`docs-diagrams`), install locked npm deps (`docs-install`), build static docs (`docs/dist/`) in `docs` env with Astro Starlight, `starlight-codeblocks`, `starlight-pydocs` (`pixi run -e docs docs-build`).
- `pixi run docs-serve`: Render diagrams + serve docs locally with hot reload in `docs` env (`pixi run -e docs docs-serve`).
- `pixi run update-genes [--date YYYY-MM-DD]`: Fetch open-license clinical gene curations (ClinGen + GenCC + HGNC + NCBI RefSeq Select/Curated), regenerate `src/ccnv/io/genes_hg38.tsv.gz` + `src/ccnv/io/genes_hg38_provenance.json`, update Section 4 of `docs/src/content/docs/outputs/visualization.md` (mandatory before release).
- `pixi run bump-version <version> [--date YYYY-MM-DD] [--allow-empty]`: Verify/stamp gene provenance, bump version in `pyproject.toml`, `src/ccnv/__init__.py`, `Cargo.toml`, `Cargo.lock`, `galaxy/macros.xml`, `CITATION.cff` (non-dev only: `version`, `date-released`), pre-1.0 alpha banners (`README.md`, `CHANGELOG.md`, `docs/src/content/docs/index.md`), finalize `CHANGELOG.md`.
- `pixi run bump-schema <version|major|minor|patch> [--keep-previous]`: Bump Parquet `SCHEMA_VERSION` + `SUPPORTED_SCHEMA_VERSIONS` in `src/ccnv/models/metadata.py`, docstrings, Markdown docs, contract tests.

### Code Style

- Follow Ruff config in `pyproject.toml`.
- **Import Sorting:** Ruff handles; run before commit.
- **Typing:** Maximal type annotations.

### Code Changes and Versioning

- **Code Changes:** All changes via PR. Record every PR in `CHANGELOG.md` per [Keep a Changelog](https://keepachangelog.com/en/1.1.0/#how). Bullets concise + user-facing: 1–2 short sentences (max 300 visible chars, enforced by `tests/test_docs_markdown.py`), what + why only, no walls of text or internal dumps (helper names, test filenames, low-level constants).
- **API Docstring & Call-Graph Synchronization:** Per-module API pages (`/ccnv/api/ccnv/...`) extracted statically from Python docstrings + `src/ccnv/_core.pyi` via `starlight-pydocs` (Griffe). Any relevant change under `src/ccnv/` or `crates/ccnv-core/` (add/remove/move/rename modules, public classes/functions/methods/properties/`ccnv._core` bindings, signature/contract changes, cross-module call-graph edges) must update docstrings (`src/ccnv/_core.pyi` for Rust) + `docs/src/content/docs/architecture.md` (5 Mermaid call-graph DAGs) in same PR.
- **Run Provenance & Future CLI Parameter Capture:** Every CLI subcommand in `src/ccnv/cli.py` must take `ctx: typer.Context`, run inside `_cli_run_context(...)`, expose `--checksum / --no-checksum` (default `True`, wrapped in `galaxy/` via `checksum_param`), record `"inputs"` + `"outputs"` via `compute_stage_fingerprints`, have stage mapping in `QCStage` / `qc_json_path` (`src/ccnv/models/config.py`) so all resolved params (including defaults + future options) auto-capture in `"run.parameters"` of `<prefix>.ccnv.<stage>_qc.json` and pass `tests/test_cli_provenance.py` + `tests/test_provenance_checksums.py`.
- **Versioning:** SemVer releases via `pixi run bump-version <version>` (syncs `pyproject.toml`, `src/ccnv/__init__.py`, `Cargo.toml`, `Cargo.lock`, `galaxy/macros.xml`, `CHANGELOG.md`) and `pixi run bump-schema <version|major|minor|patch>` for Parquet schema changes.

### Testing Guidelines

- **Contract Tests:** On storage/processing/module/callable/signature/call-graph changes, update `tests/` contract tests (`tests/test_contracts.py`, `tests/test_cli_provenance.py`, `tests/test_docs_markdown.py`, `tests/test_starlight_docs_plugins.py`, `tests/test_api_docs_contracts.py` — enforces 100% module/public docstring coverage, `ccnv._core` stub signature parity, AST Mermaid DAG parity with `docs/src/content/docs/architecture.md`).
- **Functional Tests:** High computational coverage (`ruptures` kept in `dev` optional deps strictly as segmentation parity oracle vs `ccnv._core.pelt_weighted_l2`).
- **Pipeline Tests:** Keep BAM + CRAM E2E coverage in `tests/test_pipeline.py`.

## Agent Specific Instructions

- **Environment Awareness:** Prefer `pixi run <command>` when pixi task exists.
- **GitHub Actions:** Keep GitHub Actions on latest versions; never revert to older versions.
- **Surgical Updates:** Small, targeted bug fixes + matching test case.
- **Documentation:** Update this file, `README.md`, Python/`.pyi` docstrings, and `docs/src/content/docs/` on module/symbol/signature/call-graph/architecture/CLI/workflow changes. Prose pages need YAML frontmatter, `docs/astro.config.mjs` `sidebar` entry, and pass `pixi run docs-build`, `tests/test_docs_markdown.py`, `tests/test_starlight_docs_plugins.py`, `tests/test_api_docs_contracts.py`.
- **Markdown Formatting & Dual-Target Rendering Rules:** Two renderers enforced by `tests/test_docs_markdown.py`:
  - **Shared Rules (All `.md` Files):**
    - No hard-wrapped lines; rely on soft-wrap. Keep paragraphs + list items on single logical line.
    - No unnecessary newlines, redundant blank lines, or empty lines in Mermaid blocks. Quote node labels with special chars (parentheses, brackets).
    - Escape all pipes in Markdown tables, including inside LaTeX math (`\|` or `\vert`, not bare `|`).
    - Standard MathJax/KaTeX syntax: no leading/trailing spaces in delimiters (`$x$`, not `$ x $`), brace compound superscripts (`^{\ast}`, `^{\top}`), use `\mathrm{...}` or `\text{...}` for multi-letter operators (no `\operatorname`).
    - No `%` inside LaTeX math (`$...$`, `$$...$$`); `%` comments out closing delimiters. Keep `%` outside math (`50%`, ``$`\le 5`$%``).
    - Use `\lt` and `\gt` instead of bare `<` and `>` in LaTeX math (prevents HTML tag collision).
    - Place display math `$$` on own lines at col 0 (never inline `$$expr$$`, never indented in lists); separate block elements (headings, tables, blockquotes, admonitions, code blocks, lists, `$$` blocks) from prose with blank lines.
    - Valid repo-relative links only; no absolute local paths, `file:///` URLs, or unlinked `` `[src/ccnv/...]` `` pseudo-links.
  - **Astro Starlight Site Markdown (`docs/src/content/docs/**/*.md`):**
    - Render cleanly under Astro Starlight (`remark-math` + `rehype-katex` + `astro-mermaid`), valid YAML frontmatter (`title`, optional `description`), no duplicate `# ` H1 in body.
    - Standard `$...$` for inline math; never GitHub backtick-dollar (`` $`...`$ ``) in `docs/src/content/docs/` (`remark-math` needs `$...$`).
    - In `$$...$$` `\begin{cases}`, single row breaks `\\` (never `\\\\`).
    - Use Starlight directives (`:::note`, `:::tip`, `:::caution`, `:::danger`, `starlight-codeblocks` `:::code-tabs`, closed `:::`, blank-line separated), not GitHub alerts (`> [!NOTE]`) or legacy `!!!` admonitions.
  - **GitHub Flavored Markdown (`README.md`, `AGENTS.md`, `CHANGELOG.md`, `LICENSE.md`, `src/**/README.md`, `tests/**/README.md`):**
    - Render cleanly on GitHub (`cmark-gfm` + MathJax).
    - Use GitHub backtick-dollar (`` $`...`$ ``) when inline math touches hyphens, en-dashes, parentheses (e.g. ``inverse-$`\chi^2`$``, ``$`(P+2)`$-dimensional``) or contains `{`, `}`, `_`, `*` that trigger CommonMark emphasis (`<em>`).
    - In `$$...$$` display math: `\lbrace`/`\rbrace` (not `\\{`/`\\}`), `^{\ast}` (not `^{*}`), `\quad` (not `\;`), `\\\\` in `\begin{cases}` so CommonMark unescaping keeps TeX tokens.
    - Use GitHub alerts (`> [!NOTE]`, `> [!WARNING]`, etc.), not Starlight `:::` directives.
