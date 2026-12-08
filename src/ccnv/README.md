# `ccnv`

## Overview

The `ccnv` package implements an organism-agnostic bioinformatics framework for copy-number variation (CNV) detection in whole-genome sequencing (WGS) data of any coverage across germline and cell-free DNA prenatal (NIPT) workflows. Building on published within-sample reference normalization methodology (Straver et al., 2014; Raman et al., 2019), the package spans compiled Rust tile streaming (`ccnv._core`), 24-band fragmentomics extraction, 1 Mb super-block DESeq2 median-of-ratios depth scaling, zero-inclusive `PoissonRegressor` covariate bias correction, variance-whitened Gavish-Donoho SVHT PCA, Prototype Graph ($`M \le 2{,}048`$) off-contig reference modeling, Smyth Empirical Bayes biological overdispersion modeling, pre-split euchromatic change-point segmentation via the compiled Rust PELT kernel `ccnv._core.pelt_weighted_l2`, multi-scale BLUE Z-score aggregation, discrete integer copy-number Bayes factor calling, and single-pass tabix-indexed/HTML reporting.

```mermaid
flowchart TD
    subgraph Ingestion["Alignment & Layout Ingestion"]
        A["BAM / CRAM Alignment"] --> B["ccnv.extract: run_extract & extract_sample_table via ccnv._core"]
        B --> C["ccnv.models.schemas: SAMPLE_SCHEMA Parquet (.ccnv)"]
    end
    subgraph ReferenceModeling["Cohort & Reference Modeling"]
        C --> D["ccnv.features.cohort & cohort_qc: load_and_assemble_cohort & screen_cohort_samples"]
        D --> E["ccnv.stats.regression: fit_poisson_covariate_trends"]
        E --> F["ccnv.stats.pca: fit_whitened_pca (Whitened SVHT PCA)"]
        F --> G["ccnv.stats.neighbors: fit_prototype_graph (M <= 2,048)"]
        G --> H["ccnv.stats.neighbors: calibrate_prototype_dispersion & squeeze_var"]
        H --> I["ccnv.models.schemas: REFERENCE_SCHEMA Parquet (.ccnv)"]
    end
    subgraph Inference["Sample Inference & Segmentation"]
        A -.-> J["ccnv.predict: extract_for_predict, normalize_branch & normalize_prenatal_chry"]
        I --> J
        C --> J
        J --> K["ccnv.stats.segmentation: Pre-Split Euchromatic Segmentation (Compiled Rust PELT + mBIC)"]
        K --> L["ccnv.stats.segmentation: Multi-Scale BLUE Scoring & Integer CN Bayes Factor Calling"]
    end
    subgraph Reporting["Artifact Generation"]
        L --> M["ccnv.report: write_outputs (BED.gz / VCF.gz / Tabix via ccnv._core)"]
        L --> N["ccnv.report.html: render_genome_plot (_plot.html) & ccnv.qc.predict: write_predict_qc_json"]
    end
```

### Algorithmic Foundations

#### 1. Binned Read Counting, 24-Band Fragmentomics, and Coordinate Contracts

Alignments are processed contig-by-contig with high-performance tile streaming using the compiled Rust `ccnv._core` scanner (`noodles-bam` and `noodles-cram`). Reads failing quality criteria (unmapped, missing reference start, secondary, supplementary, duplicate, improper pair on paired reads when `--require-proper-pair` is active, or below `--min-mapq`) are excluded. Target contigs are partitioned into 0-based half-open intervals $`[s_i, e_i)`$ of width $`w`$ (default $`5{,}000\text{ bp}`$), truncating the terminal bin to contig length $`L`$. Properly paired upstream templates (`TLEN > 0`) are binned at their fragment midpoint (`start + TLEN // 2`) across seven channels (`count: uint32`, `paired_count: uint32`, `frag_len_sum: uint64`, `short_frag_count: uint32` for $`[80, 150]\text{ bp}`$ inserts, `endpoint_count: uint32`, `frag_gc_sum: float32`, and 24 fixed-edge piecewise-uniform variable-width fragment length bands `frag_bands` covering 20 bp, 10 bp, 50 bp, and 201 bp spans) alongside sample-level $`5'`$ 4-mer motifs and 1-bp length histograms (`ccnv.fragmentomics`), while single-end reads bin by 0-based `reference_start`. Contained integer-multiple coarsening uses a vectorized NumPy `np.add.reduceat` fast path aggregating all channels, whereas non-nested rebinning uses cumulative count knot interpolation over `float64` counts (clearing fragmentomic channels and `ccnv.fragmentomics` metadata).

#### 2. 1 Mb Super-Block DESeq2 Scaling & Zero-Inclusive PoissonRegressor Covariate Normalization

Bins with zero A/C/G/T/U bases, ambiguous base fraction $`N \gt 0.5`$, non-finite GC outside $`[0, 1]`$, or mappability below $`\tau_{\text{map}}`$ (default $`0.5`$) are masked. Cohort samples are normalized using DESeq2 median-of-ratios size factors (Anders & Huber, 2010) over 1 Mb super-blocks ($`G \approx 3{,}000`$), providing a 50% breakdown point against whole-chromosome aneuploidies. Over usable bins, a genomic covariate basis is constructed from 7 of the 8 $`200\text{ bp}`$ GC quantile columns (replacing mean-GC splines when available and $`w \ge 25{,}000\text{ bp}`$) or 5-knot cubic mean-GC B-splines (for default $`5\text{ kb}`$ bins), quadratic 4-knot mappability splines, cubic 4-knot cohort fragmentomic splines, and GC interaction terms. Multiplicative per-sample depth trends are fitted via zero-inclusive `PoissonRegressor` ($`\alpha = 10^{-4}`$, linear predictor clipped to $`[-20, 20]`$) using two-stage Poisson deviance winsorization and inverse-square damping weights.

#### 3. Whitened Gavish-Donoho SVHT PCA and Prototype Graph Modeling

Bins with total normalized cohort depth $`\le 5`$% of the positive median contig coverage are masked before centered SVD/Gram eigendecomposition on variance-whitened residuals, with subspace rank $`P`$ chosen via Gavish-Donoho Optimal Singular Value Hard Thresholding (SVHT). Usable bins are embedded into standardized signal subspace coordinates and clustered into $`M = \min(2048, U, \max(8, \lfloor U / 64 \rfloor))`$ global prototypes via `MiniBatchKMeans`. Each bin is mapped to $`k=4`$ nearest prototypes with soft inverse-distance weights while leaving out same-contig donors during baseline evaluation. Empirical null means and depth-decomposed biological overdispersions (separating exact discrete Poisson shot noise from technical dispersion) are moderated via Smyth (2004) Empirical Bayes shrinkage (`squeeze_var`, `bio_dispersion`).

#### 4. Reference-Side 24-Band Fisher Weighting & Robust Huber Projection

In `--mode prenatal` with paired-end fragmentomics and deconvolved reference densities, reference-side 24-band Fisher read weights $`w^{\ast}_{0.08}(L) \in [0.25, 3.0]`$ and compound-Poisson variance dispersion factors $`\kappa_{\text{CP}} = \sum w_j^2 / \sum w_j`$ are applied during reference construction, avoiding test-time baseline distortions. Sample counts are projected onto reference PCA loadings via regularized `HuberRegressor` ($`\epsilon = 1.35, \alpha = 10^{-4}`$) with $`(e_{0,i} + 0.5)^{-1/2}`$ unwhitening and $`\pm 4.0`$ wave clamping. Within-sample baselines are evaluated against $`k=4`$ nearest prototypes using LOCO donor exclusion, masking coarse outlier blocks with $`\vert Z_{\text{block}} \vert \gt 3.5`$, and synthesizing depth-decomposed Empirical Bayes precision weights.

#### 5. Pre-Split Euchromatic Pelt Segmentation, Multi-Scale BLUE Scoring & 5-State Origin Engine

Contigs are pre-split at masked gaps $`\gt 2\text{ Mb}`$ into contiguous euchromatic arm blocks before change-point detection via the compiled Rust PELT kernel `ccnv._core.pelt_weighted_l2` using mean-shifted $`O(1)`$ prefix-sum weighted L2 costs with modified BIC (mBIC) penalty. Segments are scored using working-independence Gauss-Markov Best Linear Unbiased Estimator (BLUE) Z-scores adjusted for step-detrended multi-scale variance inflation. Germline and `prenatal_ffy` calls evaluate discrete integer copy-number Bayes factors ($`\ln \mathrm{BF}_{CN \ne CN_0} \gt 2.0`$) over $`CN \in \lbrace 0, 1, 2, 3, 4+\rbrace`$ ($`CN_0 = 2`$ on diploid and concordant `MM` twin MSY branches, or $`CN_0 = 1`$ on haploid sex branches), detecting homozygous deletions ($`CN=0`$) down to $`0.1\times`$ sequencing depth. In `--mode prenatal`, `predict_prenatal` evaluates `FFY`, `FFA`, `FFX`, `FF_size`, 4D erfc ray-marginalized SCA calls, 2-fetus twin pregnancy stoichiometry (`FF`/`FM`/`MM`, `classify_twin_pregnancy`), Student-$`t_4`$ IRLS fused `active_ff`, and Fisher-weighted `effective_ff`, `normalize_prenatal_chry` normalizes male-fetus (`fetal_sex == "M"`) 5 kb clean MSY `chrY` bins from `prenatal_ffy` against an FF-calibrated MSY Poisson baseline for segmentation, BED/VCF reporting, and HTML plotting (omitting `chrY` when `fetal_sex == "F"`), and `annotate_sample_prenatal_segments` annotates segment discordance and classifies biological origin via a 5-state coupled depth + Dirichlet-Multinomial origin engine (`FETAL_CONSTITUTIONAL`, `PLACENTAL_MOSAIC`, `MATERNAL_UNINHERITED`, `MATERNAL_AND_FETAL_INHERITED`, `MATERNAL_MOSAIC`, with `INDETERMINATE` when max posterior $`\lt 0.80`$, shift-aligning 571-bin reference densities to `sizing_shift_bp` and normalizing mosaic priors uniformly over `[m_low, m_high]`).

## Interface

### Subpackages & Contracts

- `features`: [features/README.md](./features/README.md) - Binning, dynamic rebinning, pre-reference cohort anomaly screening, 1 Mb super-block DESeq2 cohort normalization, covariate masking, sex inference, fragmentomics feature transforms, and prenatal inference workflows.
- `io`: [io/README.md](./io/README.md) - High-performance tile streaming via `ccnv._core`, external track ingestion (FASTA, BigWig, BED/WIG/TSV, custom and bundled GRCh38 cytobands), samplesheet validation, and versioned Parquet I/O.
- `models`: [models/README.md](./models/README.md) - Domain types, configuration containers, result dataclasses, zero-copy `SampleBuffers` and `BranchFitArrays`, Arrow `2.0.0` schemas, metadata models, validation routines, and exceptions.
- `qc`: [qc/README.md](./qc/README.md) - Sample read accounting, reference usability auditing (`PASS`/`WARN`/`FAIL`), and atomic JSON QC payload writers.
- `report`: [report/README.md](./report/README.md) - Single-pass atomic bgzipped/tabix BED and VCFv4.2 serializers via `ccnv._core` and self-contained offline Plotly HTML genome viewer (`plotly-gl2d-2.35.2.min.js.gz`) with a collapsible aberrations table and TSV export.
- `stats`: [stats/README.md](./stats/README.md) - Stateless numerical kernels for SVHT PCA, Prototype Graph search, `squeeze_var`, Poisson and Huber regression, Rust PELT dispatch, BLUE scoring, Bayes factor calling, prenatal estimators, and fragmentomics math.
- `crates/ccnv-core`: Rust extension wrapping `noodles` and `bigtools` for BAM/CRAM scanning, FASTA GC quantile calculation, single-pass BGZF/tabix/CSI writing, and compiled weighted L2 PELT segmentation (`pelt_weighted_l2`).

### Package Symbols

- [`__init__.py`](./__init__.py): Top-level public API exporting `run_extract`, `run_reference_gc`, `run_reference`, `run_reference_qc`, `run_predict`, configuration dataclasses (`ExtractConfig`, `ReferenceGCConfig`, `ReferenceConfig`, `ReferenceQCConfig`, `PredictConfig`, `ReadFilters`), stage exceptions (`AlignmentError`, `ExtractError`, `ReferenceError`, `ReferenceQCError`, `PredictError`), and `__version__`.
- [`cli.py:app`](./cli.py): Typer CLI application hosting `extract`, `ref-gc`, `reference`, `ref-qc`, and `predict`.
- [`extract.py:run`](./extract.py) (`run_extract`): Streams BAM/CRAM alignments across contigs, accumulates 7-channel counts and fragmentomics, and writes sample `.ccnv` Parquet plus `<prefix>.ccnv.extract_qc.json`.
- [`ref_gc.py:run_reference_gc`](./ref_gc.py) (`build_gc_track_table`, `run`): Pre-parses a reference FASTA once into a Schema `2.0.0` `.gc.ccnv` GC track Parquet table plus `<prefix>.ccnv.ref_gc_qc.json`.
- [`reference.py:run`](./reference.py) (`run_reference`): Builds cohort or flat FASTA germline and prenatal reference `.ccnv` Parquet tables and writes `<prefix>.ccnv.reference_qc.json`.
- [`ref_qc.py:run_reference_qc`](./ref_qc.py): Audits reference `.ccnv` Parquet tables, prints usability verdicts to `stderr`, and writes `<prefix>.ccnv.ref_qc.json`.
- [`predict.py:run`](./predict.py) (`run_predict`): Executes single-sample normalization, PCA projection, compiled Rust PELT segmentation, BLUE scoring, Bayes factor calling, prenatal/fragmentomic annotation, BED/VCF/HTML reporting, and `<prefix>.ccnv.predict_qc.json` serialization.

## Invariants

- [`models/validation.py:validate_sample_table`](./models/validation.py), [`validate_gc_track_table`](./models/validation.py), [`validate_reference_table`](./models/validation.py), & [`validate_schema`](./models/validation.py): Persisted tables must conform to `SAMPLE_SCHEMA`, `GC_TRACK_SCHEMA`, or `REFERENCE_SCHEMA` under `SCHEMA_VERSION = "2.0.0"` (`SUPPORTED_SCHEMA_VERSIONS = {"2.0.0"}`) with `0-based-half-open` coordinates.
- [`models/validation.py:validate_metadata`](./models/validation.py): Metadata requires non-empty `contig_lengths` mapping contig names to positive integers with $`0 \le \text{start} \lt \text{end} \le \text{length}`$.
- [`features/cohort.py:validate_cohort`](./features/cohort.py): Cohort samples must share identical contig order, contig lengths, bin intervals, and homogeneous sequencing pairing (all paired-end or all single-end).
- [`features/covariates.py:validate_min_mappability`](./features/covariates.py): Minimum mappability must be a finite float in $`[0.0, 1.0]`$.
- [`stats/neighbors.py:fit_prototype_graph`](./stats/neighbors.py): Builds global signal-space Prototype Graph clusters ($`M \le 2{,}048`$), while [`evaluate_loco_prototype_baseline`](./stats/neighbors.py) and [`compute_loco_prototype_support`](./stats/neighbors.py) enforce leave-one-contig-out (LOCO) donor exclusion so same-contig donor bins are never used.
- [`stats/segmentation.py:segment_and_score_genome`](./stats/segmentation.py): Bins must be sorted and non-overlapping ($`\text{start}_{i+1} \ge \text{end}_i`$) with finite positive penalty and $`\text{jump} \ge 1`$.
- [`features/normalization.py:normalize_branch`](./features/normalization.py): Requires at least `min_reference_bins` surviving prototype references per bin.

## Side Effects

- [`extract.py`](./extract.py) & [`io/alignments.py`](./io/alignments.py): Stream BAM/CRAM handles via compiled Rust `ccnv._core`.
- [`features/cohort.py:load_and_assemble_cohort`](./features/cohort.py) & [`io/parquet.py`](./io/parquet.py): Spawn worker threads during parallel cohort streaming (spilling to temporary `np.memmap` files above `max_batch_memory_mb`) and write Zstandard-compressed Parquet files.
- [`extract.py`](./extract.py), [`ref_gc.py`](./ref_gc.py), [`reference.py`](./reference.py), [`ref_qc.py`](./ref_qc.py), & [`predict.py`](./predict.py): Atomically write stage-tagged `<prefix>.ccnv.<stage>_qc.json` payloads with embedded `"run"` provenance via [`qc/sample.py:write_qc_json`](./qc/sample.py) and emit reference QC usability verdicts to `sys.stderr`.
- [`report/__init__.py:write_outputs`](./report/__init__.py) & [`report/html.py:render_genome_plot`](./report/html.py): Atomically write single-pass bgzipped/tabix-indexed BED and VCF deliverables via `ccnv._core` and standalone HTML viewer `<prefix>_plot.html`.

## Verification

- Run: `pixi run test`
