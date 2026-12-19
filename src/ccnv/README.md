# `ccnv`

## Overview

The `ccnv` package implements an organism-agnostic bioinformatics framework for copy-number variation (CNV) detection in whole-genome sequencing (WGS) data of any coverage across germline and cell-free DNA prenatal (NIPT) workflows. Building on published within-sample reference normalization methodology (Straver et al., 2014; Raman et al., 2019), the package spans compiled Rust tile streaming (`ccnv._core`), 24-band fragmentomics and 8-channel 5' dinucleotide motif extraction, capped MAPQ precision weighting, 1 Mb super-block DESeq2 median-of-ratios depth scaling, zero-inclusive `PoissonRegressor` covariate bias correction, variance-whitened Gavish-Donoho SVHT and cross-projected PCA, autosomal-anchored Prototype Graph ($`M \le 2{,}048`$) off-contig reference modeling, pre-PCA and pre-EB repeat auto-masking, Smyth Empirical Bayes biological overdispersion and 16 Mb arm-scale systematic variance calibration, pre-split euchromatic change-point segmentation via the compiled Rust PELT kernel `ccnv._core.pelt_weighted_l2`, multi-scale BLUE Z-score aggregation, discrete integer and continuous germline mosaic Bayes factor calling, and single-pass tabix-indexed/HTML reporting.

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
        A -.-> J["ccnv.predict: extract_for_predict & normalize_branch / ccnv.features.prenatal: normalize_prenatal_chry"]
        I --> J
        C --> J
        J --> K["ccnv.stats.segmentation: Pre-Split Euchromatic Segmentation (Compiled Rust PELT + Var-Inflated BIC)"]
        K --> L["ccnv.stats.segmentation: Multi-Scale BLUE Scoring, Integer CN & Continuous Mosaic Bayes Factor Calling"]
    end
    subgraph Reporting["Artifact Generation"]
        L --> M["ccnv.report: write_outputs (BED.gz / VCF.gz / Tabix via ccnv._core)"]
        L --> N["ccnv.report.html: render_genome_plot (_plot.html) & ccnv.qc.predict: write_predict_qc_json"]
    end
```

### Algorithmic Foundations

#### 1. Binned Read Counting, 24-Band Fragmentomics, Cleavage Motifs, and Coordinate Contracts

Alignments are processed contig-by-contig with high-performance tile streaming using the compiled Rust `ccnv._core` scanner (`noodles-bam` and `noodles-cram`). Reads failing quality criteria (unmapped, missing reference start, secondary, supplementary, duplicate, improper pair on paired reads unless `--allow-improper-pairs` is set via `ReadFilters.require_proper_pair`, or below `--min-mapq`) are excluded. Target contigs are partitioned into 0-based half-open intervals $`[s_i, e_i)`$ of width $`w`$ (default $`5{,}000\text{ bp}`$), truncating the terminal bin to contig length $`L`$. Properly paired upstream templates (`TLEN > 0`) are binned at their fragment midpoint (`start + TLEN // 2`) across nine channels (`count: uint32`, `paired_count: uint32`, `frag_len_sum: uint64`, `short_frag_count: uint32` for $`[80, 150]\text{ bp}`$ inserts, `endpoint_count: uint32`, `frag_gc_sum: float32`, 24 fixed-edge piecewise-uniform fragment length bands `frag_bands`, capped primary-template `mapq_sum: uint32`, and 8-channel 5' dinucleotide cleavage `motif_groups`) alongside sample-level $`5'`$ 4-mer motifs and 1-bp length histograms (`ccnv.fragmentomics`, exposing `(380, 600] bp` `ultra_hmw_fraction`), while single-end reads bin by 0-based `reference_start` and record `motif_groups` at exact 5' cleavage bins. Contained integer-multiple coarsening uses a vectorized NumPy `np.add.reduceat` fast path aggregating all channels, whereas non-nested rebinning uses cumulative count knot interpolation preserving `count`, `mapq_sum`, `mean_mapq`, and re-aggregated `kappa_frag` (clearing fragmentomic channels and `ccnv.fragmentomics` metadata).

#### 2. 1 Mb Super-Block DESeq2 Scaling & Zero-Inclusive PoissonRegressor Covariate Normalization

Bins with zero A/C/G/T/U bases, ambiguous base fraction $`N \gt 0.5`$, non-finite GC outside $`[0, 1]`$, or mappability below $`\tau_{\text{map}}`$ (default $`0.5`$) are masked. Cohort samples are normalized using DESeq2 median-of-ratios size factors (Anders & Huber, 2010) over 1 Mb super-blocks ($`G \approx 3{,}000`$), providing a 50% breakdown point against whole-chromosome aneuploidies. Over usable bins, a genomic covariate basis is constructed from 7 of the 8 $`200\text{ bp}`$ GC quantile columns (replacing mean-GC splines when available and $`w \ge 25{,}000\text{ bp}`$) or 5-knot cubic mean-GC B-splines (for default $`5\text{ kb}`$ bins), quadratic 4-knot mappability splines, cubic 4-knot cohort fragmentomic splines, and GC interaction terms. Multiplicative per-sample depth trends are fitted via zero-inclusive `PoissonRegressor` ($`\alpha = 10^{-4}`$, linear predictor clipped to $`[-20, 20]`$) using two-stage Poisson deviance winsorization and inverse-square damping weights.

#### 3. Whitened Gavish-Donoho SVHT PCA, Prototype Graph, and Autosomal-Anchored Gonosomes

Bins with total normalized cohort depth $`\le 5`$% of the positive median contig coverage are masked before centered SVD/Gram eigendecomposition on variance-whitened residuals, with subspace rank $`P`$ chosen via Gavish-Donoho Optimal Singular Value Hard Thresholding (SVHT). Usable autosomal bins are embedded into standardized signal subspace coordinates and clustered into $`M = \min(2048, U, \max(8, \lfloor U / 64 \rfloor))`$ global prototypes via `MiniBatchKMeans`. Each bin is mapped to $`k=4`$ nearest prototypes with soft inverse-distance weights while leaving out same-contig donors during baseline evaluation. A pre-PCA repeat outlier mask (`mad_mult = 8.0`, `phi_floor = 0.05` $`\log_2^2`$) and a 3-step dispersion pass—1%-trimmed pre-EB excess-variance repeat auto-masking (`phi_floor = 0.01` $`\log_2^2`$, both summed in `repeat_mask_summary`), Smyth (2004) Empirical Bayes shrinkage (`squeeze_var`, `bio_dispersion`), and 16 Mb arm-scale systematic variance estimation (`branch_sys_var_log2`)—calibrate branch noise baselines. Sex branches (`female_sex`, and germline `male_sex` with human-scale `PAR1`/`PAR2`/`XTR` masked; `male_sex` omitted in `--mode prenatal`) are then anchored directly to diploid autosomal GLM trends, cross-projected PCA scores, and surviving autosomal prototype centroids (`cnv_branches.fit_cnv_branches`).

#### 4. Reference-Side 24-Band Fisher Weighting, Within-Sample DM Calibration & Robust Huber Projection

In `--mode prenatal`, `cohort_prenatal` calibrates within-sample 10 Mb control Dirichlet-Multinomial concentrations (`alpha_dm_frag`, `alpha_dm_motif`) and autosomal 8-motif densities (`p_fetal_motif_8`, `p_maternal_motif_8`) alongside reference-side 24-band Fisher read weights $`w^{\ast}_{0.08}(L) \in [0.25, 3.0]`$ and compound-Poisson variance dispersion factors $`\kappa_{\text{CP}} = \sum w_j^2 / \sum w_j`$ on paired-end cohorts. Sample counts are normalized autosomal-first via regularized `HuberRegressor` ($`\epsilon = 1.35, \alpha = 10^{-4}`$) with $`(e_{0,i} + 0.5)^{-1/2}`$ unwhitening, producing a compact `AutosomalAnchorState` for $`O(U_{\text{sex}})`$ gonosome projection. Within-sample baselines apply continuous MAPQ precision weighting $`w_{\text{mapq},i} \in [0.0625, 1.0]`$, prototype-distance tail variance inflation (beyond median plus 3 MAD), mask coarse outlier blocks with $`\vert Z_{\text{block}} \vert \gt 3.5`$, and synthesize depth-decomposed Empirical Bayes precision weights.

#### 5. Pre-Split Euchromatic PELT Segmentation, Multi-Scale BLUE Scoring, Germline Mosaicism & 5-State Origin Engine

Contigs are pre-split at masked gaps $`\gt 2\text{ Mb}`$ into contiguous euchromatic arm blocks before change-point detection via the compiled Rust PELT kernel `ccnv._core.pelt_weighted_l2` using mean-shifted $`O(1)`$ prefix-sum weighted L2 costs with variance-inflated additive BIC penalty. Segments are scored using working-independence Gauss-Markov Best Linear Unbiased Estimator (BLUE) Z-scores combining step-detrended dyadic autocorrelation and `branch_sys_var_log2` without post-PELT `q <= 0.05` call gating. Germline and `prenatal_ffy` calls evaluate discrete integer copy-number Bayes factors ($`\ln \mathrm{BF}_{CN \ne CN_0} \gt 2.0`$) over $`CN \in \lbrace 0, 1, 2, 3, 4+\rbrace`$ alongside default-on continuous germline mosaic NB Bayes factors (`--mosaic`, `--min-mosaic-fraction 0.15`, GL16 quadrature, decoupling genome-wide discovery multiplicity from within-locus arbitration), targeting homozygous deletions ($`CN=0`$) down to shallow coverage and sub-clonal mosaicism down to a configurable 15% floor (subject to event span, depth, and arm-scale systematic variance). In `--mode prenatal`, `predict_prenatal` evaluates `FFY`, unified `100 kb` `FFA`/`FFX`, `f_ens`-primary 35-feature nested-CV `FF_size` with OOF linear Gaussian forward calibrations (`ffa_cal_*`, `ff_size_cal_*`), sign-oriented affine 4D Gaussian SCA rays (Cholesky-whitened via `sca_corr_4x4` when available) with lazy vote-safe autosomal-anchored `chrX` DM `45,X` splitting, advisory-only affine GL16 twin classification (`--twins`), variance-matched affine Student-$`t_4`$ IRLS (with continuous curvature guard) + diffuse precision-floor fused `active_ff`, and Fisher-weighted `effective_ff`; `normalize_prenatal_chry` normalizes male-fetus (`fetal_sex == "M"`) 5 kb clean MSY `chrY` bins; and `annotate_sample_prenatal_segments` computes sample-adaptive 99%-power `LoD_FF`, updates authoritative `SegmentResult.baseline_ploidy`, runs the 5-state coupled Student-$`t_4`$ depth + multiplicatively anchored dual 24-band/8-motif DM origin engine with span-conditioned priors, and enforces the chaotic-genome malignancy circuit breaker (`WARN_CHAOTIC_GENOME_SUSPECTED_MALIGNANCY`).

## Interface

### Subpackages & Contracts

- `features`: [features/README.md](./features/README.md) - Binning, dynamic rebinning, pre-reference cohort anomaly screening, 1 Mb super-block DESeq2 cohort normalization, covariate masking, sex inference, fragmentomics feature transforms, and prenatal inference workflows.
- `io`: [io/README.md](./io/README.md) - High-performance tile streaming via `ccnv._core`, external track ingestion (`.gc.ccnv`, FASTA, BigWig, BED/bedGraph/TSV, custom and bundled GRCh38 cytobands, and BED/TSV/GTF/GFF3 or bundled GRCh38 clinical gene tracks), samplesheet validation, and versioned Parquet I/O.
- `models`: [models/README.md](./models/README.md) - Domain types, configuration containers, result dataclasses, zero-copy `SampleBuffers` and `BranchFitArrays`, Arrow `3.0.0` schemas, metadata and prenatal metadata models, validation routines, and exceptions.
- `qc`: [qc/README.md](./qc/README.md) - Sample read accounting, ultra-HMW lysis QC, reference usability auditing (`PASS`/`WARN`/`FAIL`), and atomic JSON QC payload writers.
- `report`: [report/README.md](./report/README.md) - Single-pass atomic bgzipped/tabix BED and VCFv4.2 serializers via `ccnv._core` (with mosaic fractions/CIs and ISCN) and self-contained offline Plotly HTML genome viewer (`plotly-gl2d-2.35.2.min.js.gz` plus `templates/` HTML/CSS/JS assets) with a collapsible aberrations table and TSV export.
- `stats`: [stats/README.md](./stats/README.md) - Stateless numerical kernels for SVHT/cross-projected PCA, Prototype Graph search, `squeeze_var`, gonosome anchoring/repeat masking/arm variance, continuous mosaic NB Bayes factors and GL16 quadrature, Poisson and Huber regression, Rust PELT dispatch, BLUE scoring, prenatal estimators and 4D SCA/twin rays, and fragmentomics math.
- `crates/ccnv-core`: Rust extension wrapping `noodles` and `bigtools` for BAM/CRAM scanning (including symmetric 5' cleavage/8-group dinucleotide motifs in `alignments/motif.rs` and capped `mapq_sum`), FASTA GC quantile calculation, single-pass BGZF/tabix/CSI writing, and compiled weighted L2 PELT segmentation (`pelt_weighted_l2`).

### Package Symbols

- [`__init__.py`](./__init__.py): Top-level public API exporting `run_extract`, `run_reference_gc`, `run_reference`, `run_reference_qc`, `run_predict`, configuration dataclasses (`ExtractConfig`, `ReferenceGCConfig`, `ReferenceConfig`, `ReferenceQCConfig`, `PredictConfig`, `ReadFilters`), stage exceptions (`AlignmentError`, `ExtractError`, `ReferenceError`, `ReferenceQCError`, `PredictError`), and `__version__`.
- [`cli.py:app`](./cli.py) (`LogLevel`, `configure_logging`): Typer CLI application hosting `extract`, `ref-gc`, `reference`, `ref-qc`, and `predict`.
- [`extract.py:run`](./extract.py) (`run_extract`, `extract_sample_table`, `extract_for_predict`): Streams BAM/CRAM alignments across contigs, accumulates 9-channel counts, MAPQ sums, cleavage motifs, and fragmentomics, and writes sample `.ccnv` Parquet plus `<prefix>.ccnv.extract_qc.json`.
- [`ref_gc.py:run_reference_gc`](./ref_gc.py) (`build_gc_track_table`, `run`): Pre-parses a reference FASTA once into a Schema `3.0.0` `.gc.ccnv` GC track Parquet table plus `<prefix>.ccnv.ref_gc_qc.json`.
- [`reference.py:run`](./reference.py) (`run_reference`, `build_reference_table`, `DEFAULT_SEX_CONTIGS`, `DEFAULT_SEX_SIGNAL_CONTIGS`): Builds cohort or flat FASTA germline and prenatal reference `.ccnv` Parquet tables and writes `<prefix>.ccnv.reference_qc.json`.
- [`ref_qc.py:run_reference_qc`](./ref_qc.py) (`ReferenceQCError`): Audits reference `.ccnv` Parquet tables, prints usability verdicts to `stderr`, and writes `<prefix>.ccnv.ref_qc.json`.
- [`predict.py:run`](./predict.py) (`run_predict`, `PredictionInput`, `load_inputs`, `build_branch_model`, `segment_and_call`; also re-exporting `BranchModel`, `BranchNormalizationResult`, `SampleBuffers`, `extract_for_predict`, `normalize_branch`, `normalize_sample_branch`): Executes single-sample autosomal-anchored normalization, PCA projection, compiled Rust PELT segmentation, BLUE scoring, integer and continuous mosaic Bayes factor calling, prenatal/fragmentomic annotation, BED/VCF/HTML reporting, and `<prefix>.ccnv.predict_qc.json` serialization.

## Invariants

- [`models/validation.py:validate_sample_table`](./models/validation.py), [`validate_gc_track_table`](./models/validation.py), [`validate_reference_table`](./models/validation.py), & [`validate_schema`](./models/validation.py): Persisted tables must conform to `SAMPLE_SCHEMA` (9 columns), `GC_TRACK_SCHEMA` (3 columns), or `REFERENCE_SCHEMA` (18 columns) under `SCHEMA_VERSION = "3.0.0"` (`SUPPORTED_SCHEMA_VERSIONS = {"3.0.0"}`) with `0-based-half-open` coordinates.
- [`models/validation.py:validate_metadata`](./models/validation.py): Metadata requires non-empty `contig_lengths` mapping contig names to positive integers with $`0 \le \text{start} \lt \text{end} \le \text{length}`$.
- [`features/cohort.py:validate_cohort`](./features/cohort.py): Cohort samples must share identical contig order, contig lengths, bin intervals, and homogeneous sequencing pairing (all paired-end or all single-end).
- [`features/covariates.py:validate_min_mappability`](./features/covariates.py): Minimum mappability must be a finite float in $`[0.0, 1.0]`$.
- [`stats/neighbors.py:fit_prototype_graph`](./stats/neighbors.py): Builds global signal-space Prototype Graph clusters ($`M \le 2{,}048`$), while [`evaluate_loco_prototype_baseline`](./stats/neighbors.py) and [`compute_loco_prototype_support`](./stats/neighbors.py) enforce leave-one-contig-out (LOCO) donor exclusion so same-contig donor bins are never used.
- [`stats/segmentation.py:segment_and_score_genome`](./stats/segmentation.py): Bins must be sorted and non-overlapping ($`\text{start}_{i+1} \ge \text{end}_i`$) with finite positive penalty or sensitivity and $`\text{jump} \ge 1`$.
- [`features/normalization.py:normalize_branch`](./features/normalization.py): Masks bins with fewer than `min_reference_bins` surviving off-contig prototype donor bins (returning an all-masked `BinResult` if no unmasked bins remain, rather than raising).

## Side Effects

- [`extract.py`](./extract.py) & [`io/alignments.py`](./io/alignments.py): Stream BAM/CRAM handles via compiled Rust `ccnv._core`.
- [`features/cohort.py:load_and_assemble_cohort`](./features/cohort.py) & [`io/parquet.py`](./io/parquet.py): Spawn worker threads during parallel cohort streaming (spilling to temporary `np.memmap` files above `max_batch_memory_mb`) and write Zstandard-compressed Parquet files.
- [`extract.py`](./extract.py), [`ref_gc.py`](./ref_gc.py), [`reference.py`](./reference.py), [`ref_qc.py`](./ref_qc.py), & [`predict.py`](./predict.py): Atomically write stage-tagged `<prefix>.ccnv.<stage>_qc.json` payloads with embedded `"run"` provenance via [`qc/sample.py:write_qc_json`](./qc/sample.py) and emit reference QC usability verdicts to `sys.stderr`.
- [`report/__init__.py:write_outputs`](./report/__init__.py) & [`report/html.py:render_genome_plot`](./report/html.py): Atomically write single-pass bgzipped/tabix-indexed BED and VCF deliverables via `ccnv._core` and standalone HTML viewer `<prefix>_plot.html`.

## Verification

- Run: `pixi run test`
