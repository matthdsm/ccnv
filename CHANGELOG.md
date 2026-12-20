# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [2.0.0] - 2026-12-19

### Added

- **MAPQ Precision Weighting & 8-Channel Cleavage Motifs**: Extended sample Parquet files with `mapq_sum` and `motif_groups` and references with `ref_mean_mapq`, enabling continuous MAPQ weighting and single-end 5' cleavage motif origin calling.
- **Default-On Germline Continuous Mosaic Calling**: Added `--mosaic/--no-mosaic` and `--min-mosaic-fraction` (default `0.15`) to `ccnv predict`, reporting mosaic fractions and CDF credible intervals in BED, VCF (`INFO/MOSAIC_FRAC`, `INFO/MOSAIC_CI`), ISCN, HTML, and `predict_qc.json`.
- **Repeat Auto-Masking, Tail Dispersion & Arm Variance**: Added pre-PCA/pre-EB polymorphic-repeat masking (`repeat_mask_summary`), prototype-distance variance inflation, and 16 Mb arm systematic variance (`branch_sys_var_log2`) calibrated in `ccnv reference` and audited by `ccnv ref-qc`.
- **Malignancy Guard, Adaptive `LoD_FF` & Configurable SCA Priors**: Added chaotic-genome detection (`WARN_CHAOTIC_GENOME_SUSPECTED_MALIGNANCY`), 99%-power `35 Mb`/`3 Mb` `LoD_FF`, and env-configurable SCA priors (`CCNV_SCA_ANEUPLOID_PRIOR`, `CCNV_SCA_PRIOR_*`) recorded in `predict_qc.json`.

### Changed

- **Breaking Parquet Schema `3.0.0` Upgrade**: Bumped `SCHEMA_VERSION` from `2.0.0` to `3.0.0` (9 sample and 18 reference columns) with actionable regeneration errors for legacy `2.0.0` sample, GC track, and reference artifacts.
- **Autosomal-Anchored Gonosome Modeling & PAR/XTR Masking**: Anchored `female_sex` and `male_sex` references to diploid autosomes with build-gated `PAR1`/`PAR2`/`XTR` masking and female-ceiling `chrY` routing so whole-chromosome and mosaic sex aneuploidies stay unbiased.
- **Prenatal Fetal Fraction Calibration & Fusion**: Unified `100 kb` `FFA`/`FFX` Huber-gated GLMs, switched `FF_size` directly to the 35-feature ensemble with OOF forward calibrations, and fused active FF via variance-matched Student-t4 IRLS with a diffuse indirect precision floor.
- **Prenatal SCA, Twin & Anchored Origin Models**: Added 4x4 whitened affine SCA rays with vote-safe `chrX` `45,X` splitting, made `--no-twins` advisory-only (`"suspected_twin_discordance"`), and anchored origin calling to neutral autosomes with smooth `10 Mb` priors and GC motif raking.
- **Prenatal Branch Cleanup, Lysis QC & Call Gating**: Omitted `male_sex` from prenatal references, enforced symmetric `--mode` checks, gated `WARN_HIGH_LEUKOCYTE_DNA` on `(380, 600] bp` `ultra_hmw_fraction > 0.03`, removed `q <= 0.05` gating, and decoupled mosaic discovery from arbitration.

### Fixed

- **Reference Training & Rebinning Stability**: Fixed MSY mixture overdispersion (Negative Binomial), compound-Poisson Jensen bias and mode baselines, unified fragmentomic EM and Hann periodicity, trimmed-variance debiasing, empty `100 kb` slices, and rebinned dispersion/MAPQ scaling.
- **Prediction Segmentation, Twin & Origin Edge Cases**: Restored exact multi-bin PELT optimality, capped out-of-range twin FF with FM co-twin SCA ambiguity warnings, fixed boundary-peaked mosaic CDF integrals, honored `--gc` in motif raking, and added unscaled `LoD_FF` fallbacks.
- **CLI, CRAM/FASTA, Track Parser & Report Hardening**: Fixed ~ path expansion, reference native bin-size default, multi-ref CRAM slices, short FASTA tails, strict BED/GTF/YAML/Parquet parsing, rebinned MAPQ scaling, mosaic/chrX edge cases, and BED/VCF/ISCN/HTML escaping.

### Performance

- **CRAM Streaming, Cohort Memory & HTML Gene Track Scaling**: Skipped redundant R2 CRAM decoding, fixed cohort chunk sizing and memmap cleanup, eliminated multi-gigabyte sex-branch copies, and added binary-search gene filtering for faster HTML zooming.

## [1.4.0] - 2026-12-10

> [!NOTE]
> **Known limitations in versions `< 2.0.0` (resolved in `2.0.0` / Schema `3.0.0`):**
> - **Germline mosaicism & off-target control**: Releases before `2.0.0` call only discrete integer CNVs, gate on post-PELT `q <= 0.05`, and lack MAPQ weights, repeat masking, distance inflation, and arm systematic variance.
> - **Sex-chromosome anchoring**: Independent sex-branch fitting without diploid autosomal anchoring and PAR1/PAR2/XTR masking can bias whole-chromosome sex aneuploidies (`45,X`, `47,XXX`, `47,XXY`, `47,XYY`) and germline `chrY` routing.
> - **Prenatal FF, SCA & twins**: Uncalibrated `FFA`/`FF_size`, fixed `f_kl`/`f_ens` blending, and non-forward twin tests can shrink female `active_ff`, miscall `FM`/`MM` twins, trigger false `DISCORDANT_MIXED` alerts, mutate singletons, or fail `ref-qc` on `male_sex`.
> - **Prenatal origin & lysis QC**: Unanchored DM templates let fragment-sizing shifts invert fetal vs. maternal origins, single-end libraries lack cleavage-motif origin calling, malignancy guarding and adaptive `LoD_FF` are absent, and lysis warnings fire on `<= 380 bp` dinucleosomes.

### Added

- **Pre-Reference Cohort Anomaly Screening (`--cohort-qc-action`)**: Automatically screens `ccnv reference` control cohorts for low-depth/empty-contig, GC-detrended autosomal aneuploidy, sex-chromosome, and high-dispersion outliers before fitting, defaulting to `exclude` with `warn`/`fail` policies.
- **Pre-Parsed GC Track Subcommand (`ccnv ref-gc`)**: Pre-parse a FASTA once into a compact `.gc.ccnv` Parquet track with parallel `.fai` scanning, reusable across `reference` and `predict` `--gc` runs at native or integer-multiple bin sizes.

### Changed

- **Higher Default Segment Z-Score Threshold (`--z-threshold 5.0`)**: Raised the default `ccnv predict` segment calling cutoff from `3.0` to `5.0` across the CLI, Python API, and Galaxy wrapper to suppress false-positive off-target calls while preserving clinical sensitivity.
- **Leaner Runtime Dependencies & Galaxy `ref-gc` Wrapper**: Replaced `polars` with `pyarrow` and streaming NumPy/Python I/O for BED/VCF reports and BED GC tracks, and added a Galaxy ToolShed wrapper for `ccnv ref-gc`.

### Fixed

- **GRCh38 `chrY` Sex Screening & Germline Predict Guards**: Prevented false male quarantine on masked GRCh38 `chrY` cohorts during sex inference, warned on unresolved single-sample sex, and rejected Fisher-weighted prenatal references in germline `predict` mode.
- **Prenatal `chrX`, Twin & Segment Calling Accuracy**: Decoupled covariate `chrX` baselines from biological offsets, stabilized unlabeled `FFA`/`FF_size` training and `MM` twin `chrX` origin calls, and fixed zero-expectation homdel Bayes factors and unindexed FASTA `ref-gc` scans.
- **BED/VCF Escaping, RefSeq GFF3 Parsing & Release Hardening**: Escaped special characters and extreme floats in BED/VCF/ISCN outputs, fixed RefSeq GFF3 gene parsing and `ref-qc` verdicts, and hardened Rust BGZF/PELT bounds, non-root Docker builds, and CI release checks.

### Performance

- **1,000-Sample Reference Scaling & Fast HTML Panning**: Streamed cohort loading, memmap prototype calibration, and parallel covariate/ensemble fitting for large references, and accelerated `<prefix>_plot.html` gene-track panning with binary search and `requestAnimationFrame` coalescing.

## [1.3.0] - 2026-12-03

### Added

- **ISCN 2020/2024 Call Notations**: Added standardized ISCN copy-number strings to outputs.
- **Citation Metadata & Citing Guides**: Added CFF 1.2.0 `CITATION.cff` (synced automatically on releases via `pixi run bump-version`) alongside Citation sections with BibTeX and Zenodo DOI in `README.md` and the documentation site.
- **Structured Run Provenance & `extract` QC JSON**: Every stage QC JSON now embeds a `"run"` block recording tool/core/schema versions, resolved parameters (including defaults), and timing. Added QC JSON output to `ccnv extract` and its Galaxy wrapper.
- **SHA-256 Input/Output Fingerprints**: Added streaming SHA-256 input and output fingerprints inside every stage QC JSON `"run"` block. Exposed `--checksum / --no-checksum` across all CLI commands and Galaxy tools.

### Changed

- **HTML Report Palette & Interactive Navigation**: Switched HTML viewer Gain/Loss colors to blue/red, added interactive Y-axis range controls and zoom-adaptive megabase X-axis ticks, made cytobands clickable to zoom, and synced the search bar live with the current viewport.
- **Animated `nf-metro` Pipeline Diagrams**: Replaced documentation workflow flowcharts with animated, transparent-theme `nf-metro` SVG metro maps built automatically during `docs-build`, plus a pre-rendered SVG overview in `README.md`.
- **Unified Outputs & Visualization Docs Section**: Consolidated all Parquet, BED, VCFv4.2, MultiQC-compatible QC JSON, and HTML visualization docs under the dedicated `Outputs` section, removing duplicate output descriptions from CLI and pipeline pages.
- **Interactive Code Blocks & Fit-to-Screen Mermaid Diagrams**: Coupled `starlight-codeblocks` with `starlight-pydocs` (API hover cards, code tabs, fill-in placeholders, and expandable schemas) and fit Mermaid diagrams to screen width with a fullscreen click-to-expand overlay.
- **Stage-Tagged QC JSON Filenames**: Renamed QC JSON outputs across the CLI and Galaxy wrappers to `<prefix>.ccnv.<stage>_qc.json` (`extract`, `reference`, `ref_qc`, `predict`) so outputs self-identify without prefix collisions.
- **Astro Starlight Documentation Site (#32)**: Migrated documentation from Zensical to Astro Starlight with static API reference pages, build-time link validation, `llms.txt` indexes, and a `docs` Pixi environment.
- **Galaxy ToolShed Compliance**: Updated Galaxy tool definitions for ToolShed publishing and added an isolated `galaxy` Pixi environment with `planemo`.

## [1.2.0] - 2026-11-30

### Added

- **Interactive Clinical Gene Track & `--genes` Override**: Added a synchronized gene track, gene search, and gene summaries to `<prefix>_plot.html` and `<sample>_aberrations.tsv`. Bundled an open-license GRCh38 ClinGen/GenCC gene catalog with `--genes` overrides and `pixi run update-genes`.
- **Interactive HTML Aberrations Table**: Added a collapsible aberrations table in `<prefix>_plot.html` synchronized with live `|Z|` and `|Log2R|` thresholds. Includes filtering, sorting, click-to-zoom, cytoband spans, prenatal columns, and TSV export.
- **PyPI Trusted Publishing & Install Docs**: Added multi-platform `abi3` wheel builds (`linux` x86_64/arm64, `macos` arm64) and OIDC PyPI publishing to CI releases. Added `pip` and `uv` installation instructions alongside PyPI and Zenodo badges.

### Changed

- **Self-Contained Offline HTML Viewer**: Bundled gzipped `plotly-gl2d` directly inside `<prefix>_plot.html` so genome reports render fully offline without external CDN requests.
- **GRCh38 Alternate Contig & Docs Clarity**: Added warnings recommending consistent `GRCh38_no_alt` alignment and cautioning against `--all-contigs` on scaffolded human builds. Simplified documentation language across guides.
- **Lower Memory & I/O Overhead**: Reduced peak memory during reference fitting, rebinning, and Rust BAM/CRAM tile scanning via in-place buffer reuse, Parquet column pruning, and streaming track reads.
- **Dependency & API Cleanup**: Replaced `jsonschema` with direct typed samplesheet validation and moved test-only segmentation and k-mer helpers out of the public runtime API.

### Fixed

- **Prenatal `chrY` Calling & FDR Stability**: Fixed concordant male twin (`MM`) diploid `chrY` calling, added haploid `4+` calls, capped implied fetal fraction at 100%, and guarded BH-FDR against extreme weights and `NaN` p-values.
- **HTML Viewer, VCF & Galaxy Edge Cases**: Fixed aberrations-panel resizing, WebGL error reporting, custom threshold synchronization, cytoband search, VCF header sanitization, `.fai` span checks, Galaxy option quoting, and methodology citations.
- **Prenatal Call Gating & Hemizygous `chrX` Modeling**: Restricted prenatal discordance and origin annotations to called segments, fixed centromere-split and focal `46,XY` `chrX` stoichiometry, and added Empirical Bayes overdispersion on 5 kb `chrY`.
- **Reference Memmaps & Sex-Contig Guards**: Routed reference scratch memmaps to the output prefix directory, skipped spurious `female_sex` branches on Y-only configs, and guarded sex inference against `NaN`/`Inf` inputs.
- **Schema Bounds & Compressed Track Validation**: Enforced schema v2.0.0 contig/coordinate limits upfront and rejected gzip-compressed FASTA/BigWig inputs and unsupported `.wig` files with clear errors.
- **Dyadic Wave Scaling & High-Precision Plot Coordinates**: Fixed repeat-gap compaction in dyadic inflation estimates, switched HTML genome X coordinates to `Float64Array`, and capped M4 trace decimation strictly to `max_points`.
- **Container CPU Budgets, Galaxy Indexes & File Permissions**: Added cgroup-aware default thread detection, fixed Galaxy `.csi`/`.bai` index detection and release CI tags, slimmed the Docker image, and preserved process `umask` on atomic writes.

## [1.1.0] - 2026-11-23

### Added

- **Bioconda Distribution & Install Guides**: Added Bioconda badges and `conda`, `mamba`, and `pixi global` installation instructions alongside expanded Docker, source, and Galaxy setup guides.

### Changed

- **Native Rust PELT Segmentation**: Replaced runtime `ruptures` segmentation with a compiled Rust weighted L2 PELT kernel (`ccnv._core.pelt_weighted_l2`), keeping `ruptures` as a dev-only test dependency.

## [1.0.0] - 2026-11-20

### Added

- **Four-Stage CLI & Python API**: Organism-agnostic WGS copy-number analysis (`extract`, `reference`, `ref-qc`, `predict`) across any sequencing depth for both germline (`--mode germline`) and prenatal cfDNA (`--mode prenatal`) workflows.
- **Compiled Rust Genomic I/O (`ccnv._core`)**: Parallel indexed BAM/CRAM tile streaming, FASTA GC scanning, BigWig covariate aggregation, and multi-threaded BGZF/tabix/CSI output built on `noodles` and `bigtools`.
- **Privacy-Safe Parquet Storage & Rebinning**: Schema v2.0.0 Zstandard Parquet format storing coordinate-free bin counts, fragmentomic channels, and reference models with in-memory rebinning and no patient IDs or internal paths.
- **Within-Sample Reference Normalization**: Cohort (`--samplesheet`) and flat FASTA (`--fasta`) reference building with sex inference, 1 Mb depth scaling, Poisson covariate correction, SVHT PCA denoising, Prototype Graph baselines, and Empirical Bayes dispersion shrinkage.
- **Segmentation & Copy-Number Calling**: Arm-split mBIC PELT segmentation, multi-scale dyadic BLUE Z-scores, and integer Bayes factor calling (`CN` 0 to 4+) resolving homozygous deletions down to 0.1x coverage.
- **Prenatal cfDNA Analysis**: Multi-estimator fetal fraction fusion (`FFY`, `FFA`, `FFX`, `FF_size`), singleton SCA and twin stoichiometry classification, male 5 kb `chrY` calling, and 5-state fetal/placental/maternal segment origin classification.
- **Reports, Visualization & QC**: Indexed BED tracks, optional VCFv4.2 calls, interactive Plotly WebGL HTML genome plots with cytoband ideograms, and structured JSON QC reports with `ref-qc` usability verdicts.
- **Galaxy Suite, Docs & Packaging**: Four-tool IUC-compatible Galaxy suite, full documentation site, multi-platform Python wheels, and multi-architecture GHCR Docker images.

[Unreleased]: https://github.com/matthdsm/ccnv/compare/v2.0.0...HEAD
[2.0.0]: https://github.com/matthdsm/ccnv/compare/v1.4.0...v2.0.0
[1.4.0]: https://github.com/matthdsm/ccnv/compare/v1.3.0...v1.4.0
[1.3.0]: https://github.com/matthdsm/ccnv/compare/v1.2.0...v1.3.0
[1.2.0]: https://github.com/matthdsm/ccnv/compare/v1.1.0...v1.2.0
[1.1.0]: https://github.com/matthdsm/ccnv/compare/v1.0.0...v1.1.0
[1.0.0]: https://github.com/matthdsm/ccnv/releases/tag/v1.0.0
