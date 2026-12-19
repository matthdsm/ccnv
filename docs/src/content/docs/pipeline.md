---
title: Pipeline Architecture
description: Data flow, coordinate contracts, and pipeline stages for ccnv
---

`ccnv` runs copy-number variation (CNV) analysis across four core stages plus optional GC track preparation: [`extract`](#1-extract) (bins alignments into `.ccnv` sample files), `ref-gc` (pre-computes a reusable `.gc.ccnv` GC track from a reference FASTA; see [CLI Reference](cli.md#ref-gc)), [`reference`](#2-reference) (builds cohort or flat FASTA reference models), [`ref-qc`](#3-ref-qc) (audits reference quality), and [`predict`](#4-predict) (normalizes coverage, segments chromosomes, and calls copy-number events). See [Outputs](outputs/index.md) for file formats and reports, and [Mathematical Methodology](methodology.md) for statistical models.

![ccnv end-to-end pipeline metro map](/ccnv/diagrams/pipeline-overview.svg)

## Coordinate & Storage Formats

- **0-Based Half-Open Coordinates**: All bins and segments use `[start, end)` intervals.
- **Header-Authoritative Layouts**: Contig names, ordering, and exact lengths come directly from the BAM/CRAM or FASTA header without assuming a fixed human karyotype.
- **Canonical Filtering**: By default, `ccnv` keeps canonical chromosomes (positive integer chromosomes `>= 1` plus `X` and `Y`, with or without a `chr` prefix) and skips mitochondrial, decoy, random, unplaced, ALT, and EBV contigs. Pass `--all-contigs` to include every contig in the header.
- **Schema Validation**: Sample, reference, and GC track `.ccnv` files are validated against schema version `3.0.0` before running. Older Schema files fail with instructions to regenerate them (see [Parquet Artifacts](outputs/index.md#parquet-artifacts-prefixccnv) and [QC Reports & MultiQC](outputs/qc-reports.md)).

:::caution
**Human GRCh38 Alternate (`*_alt`) Contigs & Reference Consistency**: Prefer `GRCh38_no_alt_analysis_set` (or a consistent ALT-aware alignment workflow across all reference and test samples) for human WGS and cfDNA CNV analysis. Aligning without ALT-awareness against a build containing `*_alt` scaffolds creates `MAPQ = 0` depth dropouts in polymorphic regions (`chr6` MHC, `chr19` KIR, `chr17q21.31`). Because `no_alt` and full GRCh38 builds share identical canonical chromosome lengths, never mix `no_alt` and `*_alt` alignments between `ccnv reference` and `ccnv predict` (or pair an ALT-aligned sample with a `--fasta` flat reference), as those dropouts cause false-positive deletions. Do not pass `--all-contigs` to recover `*_alt` reads: it bins scaffolds as separate chromosomes rather than merging them onto canonical chromosomes.
:::

## 1. `extract`

`ccnv extract` reads a BAM or CRAM alignment, filters reads, bins paired-end fragments and single-end reads across contigs, and writes per-bin read counts, mapping-quality summaries, and fragment profiles to a `.ccnv` sample file alongside an extract QC report (see [Sample Parquet](outputs/index.md#sample-parquet-extract) and [`extract` QC](outputs/qc-reports.md#extract)).

![ccnv extract stage metro map](/ccnv/diagrams/pipeline-extract.svg)

- **Read Filtering Order**: Reads are checked in sequence for unmapped status, missing alignment coordinates, secondary alignments, supplementary alignments, duplicates, improper pairs, and minimum mapping quality. The first failed check drops the read and increments its QC counter.
- **Parallelism & Indexes**: Multi-threaded extraction splits contigs into `50 Mb` tiles across worker threads and requires an existing BAM/CRAM index.

## 2. `reference`

`ccnv reference` builds an autosomal and optional sex-chromosome reference model from control `.ccnv` files listed in a YAML/JSON samplesheet (`--samplesheet`), or a flat uniform-depth baseline from a FASTA file (`--fasta`). All control samples in a cohort must share the same library layout (all paired-end or all single-end). Both `--mode germline` (default) and `--mode prenatal` are supported (see [Reference Parquet](outputs/index.md#reference-parquet-reference) and [`reference` QC](outputs/qc-reports.md#reference--ref-qc)).

![ccnv reference stage metro map](/ccnv/diagrams/pipeline-reference.svg)

- **Pre-Reference Control Screening**: Before model fitting, control libraries are screened across four checks: low depth or empty autosomes, whole-chromosome autosomal imbalance, sex-chromosome anomalies, and excessive bin-to-bin noise. Flagged controls are handled according to `--cohort-qc-action` (`exclude` by default, `warn`, or `fail`) and summarized in the reference QC report.
- **In-Memory Rebinning**: Samples extracted at a finer bin size are coarsened in memory to `--bin-size` whenever contig lengths match; upsampling finer than a sample's extracted bin size is rejected. Integer-multiple coarsening preserves all fragmentomic channels, while non-nested grids preserve read counts, mapping-quality summaries, and re-aggregated fragment-dispersion (`kappa_frag`) only.
- **Masking, Normalization, & Reference Matching**: Optional `--mappability` and `--gc` tracks mask low-mappability (`< --min-mappability`, default `0.5`) and gap-heavy (`> 50%` `N`) bins. Library depths are scaled across megabase blocks, GC, mappability, and fragment biases are removed, cohort batch waves are modeled automatically, and each bin is matched to co-varying reference clusters on other chromosomes. Unstable repeat bins are auto-masked across two passes—pre-PCA extreme-outlier masking (`mad_mult = 8.0`, `phi_floor = 0.05 log2^2`) and pre-EB LOCO dispersion masking (`mad_mult = 6.0`, `phi_floor = 0.01 log2^2`)—both tallied in `repeat_mask_summary`, per-bin and arm-level noise baselines are calibrated, and sex-chromosome branches (`female_sex` plus germline `male_sex` with pseudoautosomal regions masked; `male_sex` is omitted in prenatal mode) are anchored strictly to diploid autosomes so sex-chromosome aneuploidies stay unbiased.
- **Prenatal Reference Models (`--mode prenatal`)**: Builds `autosomal`, optional `female_sex`, `prenatal_autosomal` (default `100 kb` via `--prenatal-binsize`), and `prenatal_ffy` (default `5 kb` `chrY` via `--bin-size`), omitting the unused `male_sex` CNV branch. Adds a `chrY` fetal fraction model (default `5 kb`), autosomal and `chrX` fetal fraction models (default `100 kb`), `f_ens`-primary 35-feature `FF_size` (with 1D KL fallback when `< 30` non-quarantined controls have finite FF targets), linear Gaussian out-of-fold forward FF calibrations (`ffa_cal_*`, `ff_size_cal_*`), paired-end fragment-size and read-weighting calibration, and end-motif profiles supporting both paired-end and single-end cohorts (see [Mathematical Methodology](methodology.md)).

## 3. `ref-qc`

`ccnv ref-qc` audits an existing reference `.ccnv` file for usable bin coverage, reference-cluster support across branches, systematic arm-level variance, and sex-chromosome coverage, writing a structured report and printing a `PASS`, `WARN`, or `FAIL` verdict to `stderr` (see [`ref-qc` QC](outputs/qc-reports.md#reference--ref-qc) for exact thresholds and fields).

- **Branch Quality & Reference Support**: Flags branches with no unmasked bins (`FAIL`), elevated reference distance spread or outlier rates (`WARN`/`FAIL`), or sparse off-chromosome reference support (`WARN`).
- **Male `chrY` & Systematic Variance Checks**: Audits germline `male_sex` `chrY` usable coverage and reference quality (`WARN`/`FAIL`), rejects invalid systematic variance values (`FAIL`), and warns when autosomal arm-level systematic variance exceeds germline or prenatal limits.
- **Prenatal, Flat FASTA, & Screening Checks**: Verifies prenatal model completeness (`FAIL` if missing or empty), serializes `ffa_cal_*` and `ff_size_cal_*` forward calibration metrics, warns if a prenatal reference configures `chrX` without a `female_sex` branch or if both indirect FF slopes are zero, escalates flat `--fasta` references to `WARN` (no empirical cohort noise model or sex branches), and warns when flagged controls are kept (`--cohort-qc-action warn`) or more than `20%` of controls are excluded.

## 4. `predict`

`ccnv predict` accepts BAM, CRAM (with `--fasta`), or `.ccnv` sample inputs and supports `--mode germline` (default) and `--mode prenatal` (enforcing strict symmetric `mode == ref_meta.mode` matching), default-on germline sub-clonal mosaic calling (`--mosaic`, `--min-mosaic-fraction 0.15`), and opt-in `--twins` for known twin pregnancies. See [Outputs](outputs/index.md), [`predict` QC](outputs/qc-reports.md#predict), and [Visualization](outputs/visualization.md) for all generated files.

![ccnv predict stage metro map](/ccnv/diagrams/pipeline-predict.svg)

### Normalization, Segmentation, & Calling

- **Autosomal-First Projection & Sex Anchoring**: Autosomes are normalized first using outlier-resistant regression against cohort batch waves and off-chromosome reference bins, and sex chromosomes are projected directly from the autosomal baseline (with germline sex inferred from `chrY` when `--sex autosomal`) so large CNVs or sex-chromosome aneuploidies cannot pull the baseline.
- **Quality-Weighted Segmentation**: Bins are weighted by mapping quality, counting noise, calibrated reference dispersion, and prototype-distance tail variance inflation (biological-only on empirical cohorts beyond `median + 3 MAD`, preserving low-pass `CN = 0` deletion sensitivity, and pre-`zscore` total variance on flat FASTA references). Chromosomes are split across large masked gaps (`> 2 Mb` by default) before change-point segmentation.
- **Germline Integer & Mosaic Calling**: Segments are scored against local autocorrelation and arm-level systematic variance. Germline mode calls constitutional integer copy numbers (`0`, `1`, `2`, `3`, `4+`) alongside default-on continuous sub-clonal mosaic calls (`--min-mosaic-fraction 0.15`), decoupling segment-scale genome-wide mosaic discovery multiplicity from within-locus arbitration (comparing constitutional integer Bayes factors against locus-level mosaic log posterior odds, which carry a `20:1` integer prior preference) so focal noise spikes are suppressed while targeting homozygous deletions down to shallow coverage and sub-clonal mosaic events down to a configurable `15%` cellular-fraction floor (subject to event span, depth, and arm-scale systematic variance).

### Prenatal Analysis Workflow (`--mode prenatal`)

- **Fetal Fraction & Sex Classification**: Combines Y-chromosome, autosomal, X-chromosome, and `f_ens`-primary fragment-size estimators via sign-oriented affine Student-$t_4$ IRLS (with a smooth diffuse precision floor on indirect-only samples), normalizes `chrX` against the female reference branch, classifies sex-chromosome aneuploidies (`XX`, `XY`, `XO`, `XXX`, `XXY`, `XYY`, or discordant/mixed, distinguishing fetal from maternal `45,X` using autosomal-anchored fragmentomic and motif profiles), and evaluates `chrY` on `prenatal_ffy` (default `5 kb`) when a male fetus is detected.
- **Twin Handling**: Under `--no-twins` (default), singleton calling is left unchanged and an advisory `suspected_twin_discordance` warning is emitted if opposite-sex twins are suspected. Passing `--twins` enables twin-aware affine fetal fraction and sex-pair (`FF`, `FM`, `MM`) handling.
- **Origin Classification, Malignancy Guard, & Detection Limits**: Assigns called aberrations to fetal constitutional, placental mosaic, maternal uninherited, maternal-and-fetal inherited, maternal mosaic, or indeterminate origin using depth plus multiplicatively autosomal-anchored fragment-length and cleavage-motif Dirichlet-Multinomial evidence (reporting anchored `frag_llr_size` across paired-end libraries and supporting single-end motifs), flags chaotic multi-chromosome profiles as suspected maternal malignancy (`INDETERMINATE` origin), and reports sample-specific `35 Mb` (aneuploidy) and `3 Mb` (sub-chromosomal) fetal-fraction limits of detection (see [Mathematical Methodology](methodology.md)).
