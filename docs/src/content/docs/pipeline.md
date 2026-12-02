---
title: Pipeline Architecture
description: Data flow, coordinate contracts, and pipeline stages for ccnv
---

`ccnv` runs copy-number variation (CNV) analysis across four stages: [`extract`](#1-extract) (bins alignments into sample Parquet sketches), [`reference`](#2-reference) (builds cohort or flat FASTA reference models), [`ref-qc`](#3-ref-qc) (audits reference quality), and [`predict`](#4-predict) (normalizes coverage against prototype graphs, segments with compiled Rust PELT change-point solvers, and calls copy-number aberrations).

```mermaid
flowchart LR
    A["BAM / CRAM Alignment"] -->|ccnv extract| B["Sample Parquet (<sample>.ccnv)"]
    A -.->|ccnv predict| G["Prediction Artifacts (BED.gz, VCF.gz, QC.json, HTML)"]
    C["Control BAMs / CRAMs"] -->|ccnv extract| D["Control Parquets (<ctrl>.ccnv)"]
    D -->|ccnv reference| E["Reference Parquet (<reference>.ccnv)"]
    D -->|ccnv reference| H["Reference QC (<reference>.ccnv.reference_qc.json / ref_qc.json)"]
    F["Reference FASTA"] -.->|"ccnv reference (flat)"| E
    E -->|ccnv ref-qc| H
    B -->|ccnv predict| G
    E -->|ccnv predict| G
```

## Coordinate & Storage Contracts

- **0-Based Half-Open Coordinates**: All internal bins, segments, and BED outputs use `[start, end)` intervals. VCFv4.2 outputs use 1-based coordinates per the VCF specification.
- **Header-Authoritative Layouts**: Contig names, ordering, and exact lengths come directly from the BAM/CRAM or FASTA header without assuming a 24-chromosome human karyotype.
- **Canonical Filtering**: By default, `ccnv` keeps canonical chromosomes (`1` to `22`, `X`, `Y`) and skips mitochondrial, decoy, random, unplaced, ALT, and EBV contigs. Pass `--all-contigs` to include every header contig.
- **Schema `2.0.0` Parquet Artifacts**: Sample and reference `.ccnv` files are Zstandard-compressed Apache Arrow Parquet tables validated against schema version `2.0.0` before computation.
- **Stage-Tagged QC & SHA-256 Run Provenance**: Every stage writes `<prefix>.ccnv.<stage>_qc.json` embedding `"run"` provenance (versions, resolved CLI parameters, timing, and role-keyed `inputs` and primary `outputs` with byte sizes and SHA-256 checksums, unless `--no-checksum` writes `"sha256": null`). Cohort `reference` runs add an order-invariant aggregate `"cohort"` digest, and GRCh38 `--plot` `predict` runs record `"bundled:cytoBand_hg38.gz"` and `"bundled:genes_hg38.tsv.gz"` when bundled tracks are auto-loaded; QC JSON files and `.tbi`/`.csi` index sidecars are excluded from `outputs`.

<details>
<summary>Shared QC JSON <code>run</code> provenance schema (<code>inputs</code>, <code>cohort</code>, and <code>outputs</code>)</summary>

```json
{
  "tool": "<string>",
  "version": "<string>",
  "core_version": "<string>",
  "schema_version": "<string>",
  "command": "<string>",
  "parameters": {
    "<param_name>": "<string | int | float | bool | list | null>"
  },
  "argv": ["<string>"],
  "loglevel": "<string>",
  "started_at": "<string>",
  "duration_s": "<float>",
  "inputs": {
    "<role>": {
      "path": "<string>",
      "size_bytes": "<int>",
      "sha256": "<string | null>"
    },
    "cohort": {
      "count": "<int>",
      "total_size_bytes": "<int>",
      "sha256": "<string | null>"
    }
  },
  "outputs": {
    "<role>": {
      "path": "<string>",
      "size_bytes": "<int>",
      "sha256": "<string | null>"
    }
  }
}
```

</details>

:::caution
**Human GRCh38 Alternate (`*_alt`) Contigs & Reference Consistency**: Prefer `GRCh38_no_alt_analysis_set` (or a consistent ALT-aware mapper across all control and test samples) for human WGS and cfDNA CNV analysis. Aligning without ALT-awareness against a full GRCh38 build containing `*_alt` scaffolds assigns `MAPQ = 0` across shared sequences in polymorphic loci (`chr6` MHC, `chr19` KIR, `chr17q21.31`), causing depth dropouts under `--min-mapq 1`, whereas `bwa-postalt.js` zeroes primary-contig `MAPQ` on divergent haplotypes while flagging `*_alt` records as supplementary (`0x800`). Because `no_alt` and full GRCh38 builds share identical canonical chromosome lengths, never mix `no_alt` and `*_alt`-containing alignments between `ccnv reference` and `ccnv predict` (or pair an ALT-aligned sample with a `--fasta` flat reference), as `MAPQ = 0` troughs produce false-positive deletion calls. Do not pass `--all-contigs` to rescue `*_alt` reads: it bins `*_alt` and decoy scaffolds as independent chromosomes rather than projecting them onto canonical coordinates, distorting super-block scaling, PCA, and off-chromosome prototype matching.
:::

## 1. `extract`

`ccnv extract` streams alignments per contig through the compiled Rust `ccnv._core` scanner (`noodles-bam` and `noodles-cram`), applies deterministic read filters, and writes `<prefix>.ccnv` alongside `<prefix>.ccnv.extract_qc.json` (read counters, fragmentomics summary, and `"run"` provenance recording `alignment` / optional `fasta` inputs and `sample_parquet` output fingerprints). Paired-end proper pairs are binned by fragment midpoint (`TLEN > 0`), whereas single-end and deduplicated `TLEN == 0` reads are binned by 0-based `reference_start`.

Each bin stores `count`, `paired_count`, `frag_len_sum`, `short_frag_count` ($[80, 150]\text{ bp}$), `endpoint_count`, `frag_gc_sum`, and 24 fixed-edge variable-width (`20 bp`, `10 bp`, `50 bp`, and `201 bp`) fragment length bands `frag_bands`. Sample-level `ccnv.fragmentomics` metadata records insert-size landmarks, a 571-bin fragment length histogram, and 256-element 5' 4-mer end-motif counts, while `effective_reads_examined`, `effective_reads_kept`, `autosomal_reads_kept`, and `sex_reads_kept` track counts across binned target contigs.

```mermaid
flowchart TD
    InAlign["BAM or CRAM alignment"] --> CheckMode{"Single-threaded or Multi-threaded?"}
    CheckMode -- "threads == 1" --> SeqStream["Sequential scan (no index required)"]
    CheckMode -- "threads > 1" --> CheckIdx{"Index (.bai/.csi/.crai) present?"}
    CheckIdx -- No --> RaiseErr["Raise AlignmentError with actionable message"]
    CheckIdx -- Yes --> ParStream["Partition contigs into 50 Mb tiles & parallel scan"]
    InAlign --> CheckCRAM{"Is CRAM?"}
    CheckCRAM -- Yes --> CheckFai["Require indexed FASTA (--fasta)"]
    CheckFai --> CheckMode
    CheckCRAM -- No --> CheckMode
    SeqStream --> ParseHeader["Read header contigs & lengths"]
    ParStream --> ParseHeader
    ParseHeader --> LayoutFilter["Select canonical contigs (unless --all-contigs)"]
    LayoutFilter --> Stream["Stream reads via Rust ccnv._core"]
    Stream --> Filter["Filter reads & increment QC counters"]
    Filter --> Binning["Vectorized dyad midpoint & 24-band fragmentomic binning"]
    Binning --> WriteParquet["Write <prefix>.ccnv & <prefix>.ccnv.extract_qc.json"]
```

- **Read Filter Precedence**: Reads are checked in order: `filter_unmapped`, `filter_no_start`, `filter_secondary`, `filter_supplementary`, `filter_duplicate`, `filter_improper_pair`, `filter_mapq`. The first failing check increments its QC counter and drops the read.
- **Thread Budget**: `-t/--threads` splits CPU cores across contig streaming and decompression tasks. Single-threaded extraction streams sequentially without requiring an index; multi-threaded extraction partitions contigs into bin-aligned $50\text{ Mb}$ tiles scheduled across worker threads using `.bai`/`.csi`/`.crai` indexes.
- **Schema**: Coordinate-free per-bin columns `count: uint32`, `paired_count: uint32`, `frag_len_sum: uint64`, `short_frag_count: uint32`, `endpoint_count: uint32`, `frag_gc_sum: float32`, and `frag_bands: list<uint32>[24]`, with bin coordinates reconstructed from `ccnv.contig_order`, `ccnv.contig_lengths`, and `ccnv.bin_size`, alongside JSON-encoded `ccnv.*` metadata (`ccnv.artifact_kind`, `ccnv.schema_version`, `ccnv.coordinate_system`, `ccnv.qc`, `ccnv.filters`, `ccnv.fragmentomics`).

## 2. `reference`

`ccnv reference` builds an autosomal and optional sex-chromosome background model from a cohort samplesheet (`--samplesheet`) or a flat uniform-depth baseline from a FASTA file (`--fasta`). Cohort control samples must share one library layout (all paired-end or all single-end); mixed cohorts fail validation. Both `--mode germline` (default) and `--mode prenatal` are supported.

In `--mode prenatal`, the reference builder adds four maternal cfDNA models:

- **Male `chrY` Estimator (`FFY`)**: Fits a Poisson Y-chromosome fetal fraction model across $5\text{ kb}$ `chrY` bins (`prenatal_ffy` branch).
- **Autosomal & `chrX` Estimators (`FFA`, `FFX`)**: Coarsens autosomal and `chrX` counts in memory to `100 kb` (`--prenatal-binsize`), trains a regularized logit-link `RidgeCV`/`ElasticNetCV` ensemble for `FFA`, and fits forward-calibrated $R_X$ baseline regression for `FFX` (`prenatal_autosomal` branch).
- **Fragment-Size Densities & Weighting**: Estimates fetal and maternal fragment length densities $\hat{p}_F(L)$ and $\hat{p}_M(L)$, computes reference-side 24-band Fisher read weights $w^{\ast}_{0.08}$, and fits a 36-feature standardized logit-link `FF_size` ensemble.
- **Persisted Branches & Metadata**: Writes `prenatal_autosomal` and `prenatal_ffy` branches alongside scalar hyperparameters in `ccnv.prenatal`.

```mermaid
flowchart TD
    InputArg["Input: --samplesheet or --fasta"] --> ModeDecision{"Single FASTA provided?"}
    ModeDecision -- Yes --> FlatMode["Flat Mode: uniform depth + FASTA GC & N-masking"]
    ModeDecision -- No --> CohortMode["Cohort Mode: load & validate sample Parquets from samplesheet"]
    CohortMode --> RebinCheck["Rebin in memory via vectorized NumPy reduceat or cumulative knots"]
    FlatMode --> CovTrack["Load optional --gc & --mappability tracks via noodles/bigtools"]
    RebinCheck --> CovTrack
    CovTrack --> DepthNorm["1 Mb super-block DESeq2 size factors, per-contig coverage masking & 200 bp PoissonRegressor GC correction"]
    DepthNorm --> SexInference["Infer sex from non-PAR dosage or prenatal MSY Poisson EM"]
    SexInference --> BranchPartition["Build autosomal, female_sex, and male_sex branches"]
    BranchPartition --> FitPCA["Fit Gavish-Donoho SVHT PCA & subtract systemic bias"]
    FitPCA --> FitPrototypes["Build compact Prototype Graph (M <= 2,048) & query k=4 nearest prototypes"]
    FitPrototypes --> FitNull["Pool variance (Empirical Bayes squeeze_var) for null_mean & bio_dispersion"]
    FitNull --> PrenatalCheck{"--mode prenatal?"}
    PrenatalCheck -- Yes --> FitPrenatal["Fit Poisson MSY FFY, coarsened 100 kb FFA, forward RX, & 24-band Fisher weighting"]
    PrenatalCheck -- No --> WriteRef["Write <prefix>.ccnv (REFERENCE_SCHEMA 2.0.0)"]
    FitPrenatal --> WriteRef
    WriteRef --> WriteQC["Write <prefix>.ccnv.reference_qc.json (unless --no-qc-report)"]
```

- **In-Memory Rebinning**: Control samples extracted at a finer resolution are coarsened to `--bin-size` when contig lengths match; upsampling finer than the sample bin size raises `BinCompatibilityError`. Integer-multiple coarsening uses a vectorized `np.add.reduceat` path across all 7 channels, whereas non-nested grids redistribute `count` via mass-conserving cumulative knot interpolation, zero fragmentomic channels, and strip `ccnv.fragmentomics` metadata.
- **Covariate Masking & Bias Removal**: Optional `--mappability` BigWig and `--gc` tracks mask bins with mappability below `--min-mappability` (default `0.5`) or $\gt 50$% `N` bases. Library depth is scaled using DESeq2 median-of-ratios size factors over $1\text{ Mb}$ super-blocks, and multiplicative bias is removed via `PoissonRegressor` over $200\text{ bp}$ GC quantile histograms, mappability B-splines, and cohort fragmentomic covariates.
- **Between- & Within-Sample Modeling**: Automated PCA rank selection (Gavish & Donoho, 2014) on variance-scaled residuals chooses the rank $P$, separating repeatable cohort batch patterns from random counting noise. Each unmasked bin maps to $k=4$ nearest off-chromosome prototypes from an $M \le 2{,}048$ MiniBatch K-Means Prototype Graph with inverse-distance weights, and cross-bin variance pooling (Empirical Bayes shrinkage, `squeeze_var`; Smyth, 2004) sets per-bin `null_mean` and depth-decomposed `bio_dispersion`.
- **Schema & QC Provenance**: 17 columns `branch`, `contig`, `start`, `end`, `masked`, `gc`, `mappability`, `gc_quantiles: fixed_size_list<float32, 8>`, `ref_frag_len`, `ref_ep_rate`, `pca_mean`, `pca_loadings`, `proto_ids: fixed_size_list<uint16, 4>`, `proto_weights: fixed_size_list<float16, 4>`, `mean_distance`, `null_mean`, and `bio_dispersion`. Branches include `autosomal`, `female_sex`, `male_sex`, `prenatal_autosomal`, and `prenatal_ffy`. When `--qc-report` is enabled, `<prefix>.ccnv.reference_qc.json` records branch metrics alongside `"run"` fingerprints for `samplesheet` and aggregate `cohort` (or `fasta`), optional `gc`/`mappability` tracks, and `reference_parquet`.

## 3. `ref-qc`

Evaluates reference usability from dimension-normalized prototype distance distributions (`mean_distance` divided by $\sqrt{\max(P + C, 1)}$), masked bin fractions, and sex-signal contig coverage, writing `<prefix>.ccnv.ref_qc.json` (with `"run.inputs.reference"` and `"run.outputs": {}`) and emitting a summary verdict (`PASS`, `WARN`, `FAIL`) to `stderr`.

- **Autosomal / Female Branches**: `FAIL` if no unmasked bins exist or `std_of_means > 10.0`; `WARN` if `std_of_means > 2.0`, outlier bins exceed `1.0%`, or low-prototype bins (`p_low > 0.005`) exceed `0.5%`.
- **Male Branch**: Evaluates `mean_of_means > 10.0` (`FAIL`) or `mean_of_means > 2.0` (`WARN`) instead of `std_of_means` to allow bimodal `chrX`/`chrY` distance distributions, alongside `n_unmasked == 0` (`FAIL`), outlier and low-prototype warnings (`p_low > 0.005`), and sex-signal contig checks (`FAIL` if unmasked `chrY` bins `< 5%`, usable unmasked `chrY` bins `< 20%` — including `0%` — or normalized mean distance `> 100.0`; `WARN` if usable unmasked bins `< 50%` or normalized mean distance `> 5.0`).
- **Prenatal Summary**: For `--mode prenatal` references, audits and records `usable_autosomal_bins`, `informative_ffy_bins`, `yfrac_threshold`, and `female_chrx_ratio_std`.
- **Flat FASTA Reference**: Escalates verdict to at least `WARN` noting that empirical cohort noise models and sex branches are absent.

## 4. `predict`

`ccnv predict` accepts `.bam`, `.cram` (with `--fasta`), or `.parquet`/`.ccnv` sample inputs and supports `--mode germline | prenatal` (default `germline`) plus optional `--twins` for known twin pregnancies. It projects the sample onto the reference model, normalizes coverage against within-sample off-chromosome prototypes, segments each contig with compiled Rust PELT change-point detection, scores segments with precision-weighted Z-scores, and calls integer copy-number events ($CN \in \{0, 1, 2, 3, 4+\}$).

### Prenatal Analysis Workflow (`--mode prenatal`)

- **Fetal Fraction Estimation & Fusion**: Evaluates `FFY`, `FFX`, `FFA` (with adjusted uncertainty scaling via `effective_ffa_sigma`), and `FF_size`, then combines concordant estimators into `active_ff` via heavy-tailed ($t_4$) precision-weighted regression.
- **Sex Chromosomes & Twins**: Normalizes `chrX` against the diploid `XX` (`female_sex`) reference branch, classifies singleton sex-chromosome aneuploidies (`XX`, `XY`, `XO`, `XXX`, `XXY`, `XYY`, `DISCORDANT_MIXED`) via a joint 4-channel sex-chromosome classifier, and evaluates 2-fetus twin sex composition (`FF`, `FM`, `MM`, `twin_probability`, `male_ff`, `female_ff`) via `classify_twin_pregnancy` (recording both `sca` and `twin` in `<prefix>.ccnv.predict_qc.json`).
- **Male-Fetus `chrY` Normalization**: Normalizes male-fetus (`fetal_sex == "M"`) $5\text{ kb}$ clean MSY `chrY` bins from `prenatal_ffy` against an FF-calibrated 1-copy Poisson baseline via `normalize_prenatal_chry`, anchoring to `male_ff` bounded by `active_ff` (or intact $80\text{ kb}$ MSY blocks when sub-blocks diverge) in `("F", "M")` twins and omitting `chrY` when `fetal_sex == "F"`.
- **Discordance & Origin Classification**: Annotates segments with expected ratios, implied fetal fractions, and discordance flags (`SCA_DISCORDANT`, `SUB_FETAL_RATIO`, `SUPER_FETAL_RATIO`), then calls biological origin (`FETAL_CONSTITUTIONAL`, `PLACENTAL_MOSAIC`, `MATERNAL_UNINHERITED`, `MATERNAL_AND_FETAL_INHERITED`, `MATERNAL_MOSAIC`, or `INDETERMINATE` when max posterior $\lt 0.80$, calibrated to single-fetus and expected twin fetal fractions when `gestation == "twin"`) using a 5-state joint depth and fragment-length origin classifier.

```mermaid
flowchart TD
    InSample["Sample (.bam, .cram, .ccnv)"] --> LoadCompat["Validate schema 2.0.0 & contig compatibility"]
    InRef["Reference Parquet (<reference>.ccnv)"] --> LoadCompat
    LoadCompat --> RebinCheck["Stream or rebin sample counts in memory"]
    RebinCheck --> BranchSelect["Select autosomal and sex branches (XX + male-fetus 5 kb chrY in prenatal mode)"]
    BranchSelect --> ProjectPCA["Scale depth via 1 Mb super-blocks, fit PoissonRegressor covariate trend & project onto PCA basis via HuberRegressor"]
    ProjectPCA --> MatchPrototypes["Compute log2 ratio against weighted median of k=4 nearest prototypes"]
    MatchPrototypes --> IterativeMask["Mask coarse outlier blocks & synthesize depth-decomposed Empirical Bayes precision weights"]
    IterativeMask --> SegEngine["Pre-split euchromatic arm blocks & segment with compiled Rust PELT + mBIC"]
    SegEngine --> CallEvents["Aggregate precision-weighted segment Z-scores & evaluate integer CN Bayes factors"]
    CallEvents --> PrenatalAnnot["4-channel SCA, active_ff fusion & 5-state origin classifier (if --mode prenatal)"]
    PrenatalAnnot --> Outputs["Write bgzipped/tabix BED & VCFv4.2 + .ccnv.predict_qc.json + interactive HTML plot via Rust ccnv._core"]
```

### Precision Weighting, Segmentation & Calling

- **Outlier-Resistant Projection & Prototype Baseline**: Counts project onto reference PCA loadings via outlier-resistant regression (`HuberRegressor`, $\epsilon = 1.35$, $\alpha = 10^{-4}$) so CNV-carrying chromosomes never pull the diploid baseline, then normalize against the $k=4$ nearest off-chromosome prototypes.
- **Empirical Bayes Precision Weights**: Usable bins receive inverse-variance precision weights combining Poisson counting noise (`exact_poisson_log_variance`), paired-fragment clustering dispersion $\tilde{\kappa}_{\text{frag}, i}$, and depth-decomposed biological variance $\tilde{\phi}_i$ (full derivations in [Mathematical Methodology](methodology.md)).
- **Euchromatic Arm Splitting & PELT Segmentation**: Contigs split at masked gaps $\gt 2\text{ Mb}$ into contiguous arm blocks before optimization with the compiled Rust PELT kernel `ccnv._core.pelt_weighted_l2` using modified BIC (mBIC) penalty $\beta_c = \gamma \cdot 2 \hat{\kappa}_c \ln(\max(U_{\text{block}}, 3))$.
- **Segment Z-Scores & Integer CN Calling**: Segments receive precision-weighted Z-scores adjusted for neighboring-bin correlation ($\hat{\kappa}_c(L)$). Germline and `prenatal_ffy` calling evaluate integer copy-state log-Bayes factors $\ln \mathrm{BF}_{CN \ne CN_0} \gt 2.0$ over $CN \in \{0, 1, 2, 3, 4+\}$ ($CN_0 = 2$ on diploid and concordant `MM` twin MSY branches, or $CN_0 = 1$ on haploid sex branches), resolving homozygous deletions ($CN=0$) down to $0.1\times$ depth (diploid autosomal/`chrX` prenatal branches skip integer CN Bayes factors).
- **Prenatal Calling & Origin Alignment**: In `--mode prenatal`, the joint 4-channel SCA classifier calls sex-chromosome karyotypes, `classify_twin_pregnancy` evaluates `FF`/`FM`/`MM` twin sex pairs, heavy-tailed ($t_4$) precision weighting fuses concordant estimators into `active_ff`, `resolve_chry_anchor_ff` anchors male-fetus $5\text{ kb}$ clean MSY `chrY` bins to an FF-calibrated Poisson baseline (`CN_0 = 2` in `MM` twins, `CN_0 = 1` otherwise), and the 5-state joint depth and fragment-length classifier assigns biological origin after aligning 571-bin reference densities by sample `sizing_shift_bp`.

### Outputs

- **BED & VCF Deliverables**: Single-pass Rust `ccnv._core` writers (`noodles-bgzf`, `noodles-tabix`, `noodles-csi`) emit natural-sorted, bgzip-compressed, `.tbi`/`.csi`-indexed `.bed.gz` and `.vcf.gz` files (`_bins`, `_segments`, `_calls`).
- **Prenatal Segment Columns & VCF Tags**: In prenatal mode (including `prenatal_ffy` `chrY` records when `fetal_sex == "M"`), `_segments.bed.gz` and `_calls.bed.gz` append `expected_ratio`, `implied_ff`, `discordant`, `discordance_reason`, `frag_short_ratio`, `frag_llr_size`, and `origin_call`. Both `_segments.vcf.gz` and `_calls.vcf.gz` add `INFO` tags (`DISCORDANT`, `DISC_REASON`, `FRAG_SHORT_R`, `FRAG_LLR`, `ORIGIN`, `MOSAIC_FRAC`), `FORMAT` fields (`EXP_LOG2R`, `IMPLIED_FF`), and header metadata (`##fetalSex`, `##fetalFraction`, `##scaCall`).
- **Quality Control Report (`<prefix>.ccnv.predict_qc.json`)**: Records sample `sex`, effective read accounting and $\lambda_{\text{GC}}$, `cnv_summary`, paired-end `fragmentomics` metrics (`WARN_HIGH_LEUKOCYTE_DNA` when `high_mw_fraction > 0.05`), `prenatal` diagnostics (`sca`, `twin`, fused fetal fractions, `origin_summary`, and analytical LODs when `--mode prenatal`), and `"run"` provenance (`inputs` including `"bundled:..."` entries when GRCh38 tracks are auto-loaded under `--plot`, and primary `outputs`).
- **Interactive Genome Profile (`<prefix>_plot.html`)**: Self-contained offline Plotly WebGL genome viewer with auto-loaded GRCh38 cytobands (or `--cytobands` override), auto-loaded GRCh38 clinical genes (or `--genes` BED/GTF/GFF3 override; see [Bundled Gene Track Provenance](visualization.md#4-bundled-gene-track-provenance)), synchronized collapsible aberrations table and `<sample>_aberrations.tsv` export, and, in prenatal mode, `FF (Y/A/X/Size)` and `Twin FF (M/F)` status banner, male-fetus `chrY` track (omitted when `fetal_sex == "F"`), fetal fraction reference lines, origin tooltips/columns, and `#9333ea` discordant overlays (see [Visualization Overview](visualization.md)).

<details>
<summary><code>predict_qc.json</code> output schema</summary>

```json
{
  "schema_version": "<string>",
  "mode": "<string>",
  "sample": "<string>",
  "sex": "<string | null>",
  "read_metrics": {
    "effective_reads_examined": "<int>",
    "effective_reads_kept": "<int>",
    "autosomal_reads_kept": "<int>",
    "sex_reads_kept": "<int>",
    "filter_drops": {
      "unmapped": "<int>",
      "mapq": "<int>",
      "duplicate": "<int>",
      "secondary": "<int>",
      "supplementary": "<int>",
      "improper_pair": "<int>",
      "no_start": "<int>"
    },
    "total_bins": "<int>",
    "usable_bins": "<int>",
    "masked_bins": "<int>",
    "mean_bin_count": "<float>",
    "median_bin_count": "<float>",
    "lambda_gc": "<float | null>"
  },
  "cnv_summary": {
    "total_segments": "<int>",
    "gain_calls": "<int>",
    "loss_calls": "<int>",
    "discordant_segments": "<int>"
  },
  "fragmentomics": {
    "paired_end": "<bool>",
    "total_paired_fragments": "<int>",
    "chromatosome_mode_bp": "<float>",
    "core_shoulder_bp": "<float>",
    "sizing_shift_bp": "<float>",
    "self_referenced_peak_ratio": "<float>",
    "dinucleosome_fraction": "<float>",
    "high_mw_fraction": "<float>",
    "helical_10bp_amplitude": "<float>",
    "motif_diversity_score": "<float>",
    "warnings": ["<string>"]
  },
  "prenatal": {
    "fetal_sex": "<string>",
    "gestation": "<string>",
    "fetal_sexes": ["<string>"],
    "male_ff": "<float | null>",
    "female_ff": "<float | null>",
    "twin_confidence": "<float | null>",
    "active_ff": "<float>",
    "effective_ff": "<float>",
    "active_ff_se": "<float | null>",
    "active_ff_source": "<string>",
    "ffy": "<float | null>",
    "ffx": "<float | null>",
    "ffa": "<float | null>",
    "ff_size": "<float | null>",
    "chrx_ratio": "<float | null>",
    "chry_score": "<float | null>",
    "yfrac_threshold": "<float | null>",
    "sca": {
      "call": "<string>",
      "is_aneuploid": "<bool>",
      "confidence": "<float>",
      "chrx_zscore": "<float | null>",
      "ff_delta": "<float | null>"
    },
    "twin": {
      "call": "<string>",
      "fetal_sexes": ["<string>"],
      "is_twin": "<bool>",
      "twin_probability": "<float>",
      "confidence": "<float>",
      "posteriors": {
        "FF": "<float>",
        "FM": "<float>",
        "MM": "<float>"
      },
      "male_ff": "<float | null>",
      "female_ff": "<float | null>"
    },
    "low_ff_warning": "<bool>",
    "warnings": ["<string>"],
    "origin_summary": {
      "<origin_call>": "<int>"
    },
    "lod_ff_35mb": "<float | null>",
    "lod_ff_3mb": "<float | null>"
  },
  "run": {
    "tool": "<string>",
    "version": "<string>",
    "core_version": "<string>",
    "schema_version": "<string>",
    "command": "<string>",
    "parameters": {
      "<param_name>": "<string | int | float | bool | list | null>"
    },
    "argv": ["<string>"],
    "loglevel": "<string>",
    "started_at": "<string>",
    "duration_s": "<float>",
    "inputs": {
      "sample": {
        "path": "<string>",
        "size_bytes": "<int>",
        "sha256": "<string | null>"
      },
      "reference": {
        "path": "<string>",
        "size_bytes": "<int>",
        "sha256": "<string | null>"
      },
      "fasta": {
        "path": "<string>",
        "size_bytes": "<int>",
        "sha256": "<string | null>"
      },
      "gc": {
        "path": "<string>",
        "size_bytes": "<int>",
        "sha256": "<string | null>"
      },
      "mappability": {
        "path": "<string>",
        "size_bytes": "<int>",
        "sha256": "<string | null>"
      },
      "cytobands": {
        "path": "<string>",
        "size_bytes": "<int>",
        "sha256": "<string | null>"
      },
      "genes": {
        "path": "<string>",
        "size_bytes": "<int>",
        "sha256": "<string | null>"
      }
    },
    "outputs": {
      "bins_bed": {
        "path": "<string>",
        "size_bytes": "<int>",
        "sha256": "<string | null>"
      },
      "segments_bed": {
        "path": "<string>",
        "size_bytes": "<int>",
        "sha256": "<string | null>"
      },
      "calls_bed": {
        "path": "<string>",
        "size_bytes": "<int>",
        "sha256": "<string | null>"
      },
      "bins_vcf": {
        "path": "<string>",
        "size_bytes": "<int>",
        "sha256": "<string | null>"
      },
      "segments_vcf": {
        "path": "<string>",
        "size_bytes": "<int>",
        "sha256": "<string | null>"
      },
      "calls_vcf": {
        "path": "<string>",
        "size_bytes": "<int>",
        "sha256": "<string | null>"
      },
      "plot_html": {
        "path": "<string>",
        "size_bytes": "<int>",
        "sha256": "<string | null>"
      }
    }
  }
}
```

</details>
