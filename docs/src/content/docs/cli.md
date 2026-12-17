---
title: CLI Reference
description: Command-line options, defaults, input requirements, and exit codes
---

`ccnv` provides five subcommands: `extract`, `reference`, `ref-gc`, `ref-qc`, and `predict`. Commands accept `--prefix` and append canonical suffixes automatically; omit file extensions in `--prefix`.

Every command accepts `-h`/`--help`, `-v`/`--version`, `--checksum / --no-checksum` (default `--checksum`), and `--loglevel` (`DEBUG`, `INFO`, `WARNING`, `ERROR`, `CRITICAL`; default `WARNING`; `--loglevel DEBUG` also logs version metadata and resolved parameters to `stderr`). See [Pipeline Architecture](pipeline.md) for stage algorithms and [Outputs](outputs/index.md) (including [QC Reports & MultiQC](outputs/qc-reports.md) and [Visualization](outputs/visualization.md)) for all generated files and schemas.

## `extract`

Stream a BAM or CRAM alignment per contig through the compiled Rust `ccnv._core` scanner, binning paired-end proper pairs by fragment midpoint (`TLEN > 0`) and single-end reads by 0-based `reference_start`. Single-threaded extraction streams sequentially without an index; multi-threaded tile extraction requires an existing `.bai`/`.csi`/`.crai` index. See [Sample Parquet](outputs/index.md#sample-parquet-extract) and [`extract` QC](outputs/qc-reports.md#extract) for generated files.

```console placeholder="ALIGNMENT,PREFIX"
ccnv extract ALIGNMENT [--prefix PREFIX] [options]
```

| Flag / Argument | Default | Description |
| --- | --- | --- |
| `ALIGNMENT` | required | Input BAM or CRAM file. CRAM requires `--fasta`. |
| `--prefix` | alignment path without last suffix | Output path prefix; default drops only the last suffix (`Path.with_suffix("")`), preserving the parent directory (see [Outputs](outputs/index.md#output-files-by-stage)). |
| `--bin-size` | `5000` | Bin width in bases. Final contig bins may be shorter. |
| `--fasta` | unset | Reference FASTA (required for CRAM). |
| `--min-mapq` | `1` | Minimum mapping quality to retain. |
| `--keep-duplicates` | off | Retain SAM duplicate reads (`0x400`). |
| `--keep-secondary` | off | Retain secondary alignments (`0x100`). |
| `--keep-supplementary` | off | Retain supplementary alignments (`0x800`). |
| `--allow-improper-pairs` | off | Retain paired reads not flagged as proper pairs. |
| `--all-contigs` | off | Bin all header contigs instead of canonical chromosomes (positive integer contigs `>= 1` plus `X` and `Y`) only. |
| `-t`, `--threads` | CPU count | Total CPU budget for parallel tile streaming and decompression. |
| `--checksum / --no-checksum` | `--checksum` | Compute SHA-256 digests in the stage QC JSON (`--no-checksum` writes `"sha256": null`). |
| `--loglevel` | `WARNING` | Logging verbosity. |

By default, only canonical chromosomes (any positive integer contig `>= 1` plus `X` and `Y`, with or without `chr` prefix, case-insensitive) are binned; mitochondrial, decoy, random, unplaced, ALT, and EBV contigs are skipped. Pass `--all-contigs` for assemblies with non-numeric chromosome names or custom scaffolds.

:::caution
**Human GRCh38 `*_alt` Scaffolds & `--all-contigs`**: Do not pass `--all-contigs` on human assemblies containing `*_alt`, decoy, or unplaced scaffolds: it bins each scaffold as a separate chromosome rather than summing counts onto canonical chromosomes. For GRCh38 CNV calling, prefer `GRCh38_no_alt_analysis_set` (or a consistent ALT-aware pipeline across all cohort and test samples), and never mix `no_alt` and `*_alt`-containing alignments between `ccnv reference` and `ccnv predict` or pair an ALT-aligned sample with a `--fasta` flat reference.
:::

![ccnv extract command flow metro map](/ccnv/diagrams/cli-extract.svg)

## `reference`

Build a reference model from a cohort of control sample `.ccnv` files described by a root-list YAML/JSON samplesheet, or a flat uniform-depth model from a single FASTA file when no control cohort is available. See [Reference Parquet](outputs/index.md#reference-parquet-reference) and [`reference` QC](outputs/qc-reports.md#reference--ref-qc) for generated files.

```console placeholder="SAMPLESHEET.yaml,GENOME.fa,PREFIX"
ccnv reference --samplesheet SAMPLESHEET.yaml --prefix PREFIX [options]
ccnv reference --fasta GENOME.fa --prefix PREFIX [--bin-size N]
```

| Flag / Argument | Default | Description |
| --- | --- | --- |
| `-s`, `--samplesheet` | unset | Cohort samplesheet (`.yaml`, `.yml`, or `.json`) in root-list format listing sample Parquets with optional `sex` and `ff` overrides. Mutually exclusive with `--fasta`. |
| `--fasta` | unset | Reference FASTA for building a flat uniform-depth reference model without a cohort (germline mode only). Mutually exclusive with `--samplesheet`. |
| `--mode` | `germline` | Reference model mode: `germline` (autosomal-anchored CNV branches with pre-EB repeat masking and arm systematic variance) or `prenatal` (fits CNV branches plus Poisson MSY `FFY`, unified `100 kb` exogenous GLM for orthonormal-PCA `FFA` and `FFX`, `[85, 220] bp` fetal/maternal fragment densities, reference-side 24-band Fisher weighting $w^{\ast}_{0.08}$, 35-feature shift-invariant nested-CV `FF_size`, and within-sample 10 Mb DM + 8-motif calibration). |
| `--prenatal-binsize` | `100000` | Target bin size in bases (must be `>= --bin-size`) for coarsening autosomal and `chrX` counts in memory for prenatal `FFA` and `FFX` models. |
| `--prefix` | required | Output path prefix (see [Outputs](outputs/index.md#output-files-by-stage)). |
| `--bin-size` | `5000` | Target bin size in bases. Cohort samples with different bin sizes are rebinned in memory if contig lengths match. |
| `--all-contigs` | off | Include all FASTA contigs when building a flat reference. |
| `--autosomal-contig` | all non-sex contigs | Autosomal contig name (repeatable). |
| `--sex-contig` | `X,Y,chrX,chrY` | Sex contig name (repeatable). Intersected with sample contigs in cohort mode; cleared into `autosomal` in flat `--fasta` mode unless explicitly passed. |
| `--sex-signal-contig` | `chrY` | Contig coverage fraction used to infer male vs. female samples (falls back to `Y`). |
| `--sex-cutoff` | inferred | Coverage fraction threshold in `[0, 1]` on `--sex-signal-contig` above which samples are classified as male. |
| `--pca-components` | unset | Optional maximum number of principal components per branch (when omitted, Gavish-Donoho SVHT selects rank up to `min(60, max(5, n_samples // 5))`, bounded by `min(n_samples - 2, u_count - 1)`). |
| `--max-batch-memory-mb` | `256` | Memory cap (MiB) before cohort count matrices spill to temporary memory-mapped files. |
| `--min-cohort-size` | `10` | Minimum control samples required for the autosomal branch. |
| `--min-sex-group-size` | `5` | Minimum samples per sex required to build a sex-specific branch. |
| `--mappability` | unset | Mappability BigWig track (`.bw`/`.bigWig`) for masking and per-sample bias normalization. |
| `--gc` | unset (or FASTA in flat mode) | GC content track (`.gc.ccnv`/`.ccnv`, `.bw`/`.bigWig`, `.bed`/`.bed.gz`, `.bedgraph`/`.bedgraph.gz`, `.tsv`/`.txt`, or `.fa`/`.fasta`/`.fna`). Automatically derived from the input FASTA in flat reference mode when omitted. |
| `--min-mappability` | `0.5` | Minimum bin mappability in `[0, 1]` required to keep a bin unmasked when `--mappability` is provided. |
| `--qc-report / --no-qc-report` | `--qc-report` | Write the reference QC JSON report and print a QC summary to `stderr`. |
| `--cohort-qc-action` | `exclude` | Policy for anomalous control samples flagged before reference fitting (`exclude`, `warn`, or `fail`). |
| `-t`, `--threads` | CPU count | CPU budget for parallel sample loading and reference modeling. |
| `--checksum / --no-checksum` | `--checksum` | Compute SHA-256 digests in the stage QC JSON (`--no-checksum` writes `"sha256": null`). |
| `--loglevel` | `WARNING` | Logging verbosity. |

![ccnv reference command flow metro map](/ccnv/diagrams/cli-reference.svg)

## `ref-gc`

Pre-parse an uncompressed reference FASTA once into a compact, fast-loading `ccnv`-native GC track Parquet (`<prefix>.gc.ccnv`) storing additive per-bin GC base counts, valid base counts, and 8-band 200 bp GC quantile counts. Pass `<prefix>.gc.ccnv` to `--gc` in `ccnv reference` or `ccnv predict` to avoid re-scanning the FASTA across multiple references; tracks coarsen with exact mean GC and N-mask to any integer-multiple bin size (e.g., `5 kb` to `25 kb`, `50 kb`, or `100 kb`). See [GC Track Parquet](outputs/index.md#gc-track-parquet-ref-gc) and [`ref-gc` QC](outputs/qc-reports.md#ref-gc) for generated files.

```console placeholder="FASTA,PREFIX"
ccnv ref-gc FASTA [--prefix PREFIX] [--bin-size 5000] [options]
```

| Flag / Argument | Default | Description |
| --- | --- | --- |
| `FASTA` | required | Uncompressed reference FASTA (`.fa`/`.fasta`/`.fna`). An accompanying `.fai` index enables parallel per-contig scanning with `--threads > 1`. |
| `--prefix` | FASTA path without last suffix | Output path prefix (default drops only the last suffix via `Path.with_suffix("")`, preserving the parent directory); writes `PREFIX.gc.ccnv` and `PREFIX.ccnv.ref_gc_qc.json`. |
| `--bin-size` | `5000` | Base bin width in bases (compatible with exact matches and any integer-multiple coarser bin size). |
| `--all-contigs` | off | Scan every FASTA contig instead of canonical chromosomes (positive integer contigs `>= 1` plus `X` and `Y`) only. |
| `-t`, `--threads` | CPU count | Worker threads for parallel per-contig scanning when a `.fai` index is present. |
| `--checksum / --no-checksum` | `--checksum` | Compute SHA-256 digests in the stage QC JSON (`--no-checksum` writes `"sha256": null`). |
| `--loglevel` | `WARNING` | Logging verbosity. |

## `ref-qc`

Check reference quality metrics and branch usability verdicts (`PASS`, `WARN`, `FAIL`) on an existing reference `.ccnv` file, printing a summary verdict to `stderr`. See [`ref-qc` QC](outputs/qc-reports.md#reference--ref-qc) for the report schema.

```console placeholder="REFERENCE,PREFIX"
ccnv ref-qc REFERENCE [--prefix PREFIX] [options]
```

| Flag / Argument | Default | Description |
| --- | --- | --- |
| `REFERENCE` | required | Existing reference `.ccnv` file. |
| `--prefix` | reference path without last suffix | Output path prefix; default drops only the last suffix (`Path.with_suffix("")`), preserving the parent directory (see [Outputs](outputs/index.md#output-files-by-stage)). |
| `--checksum / --no-checksum` | `--checksum` | Compute a SHA-256 digest for `REFERENCE` in the stage QC JSON (`--no-checksum` writes `"sha256": null`). |
| `--loglevel` | `WARNING` | Logging verbosity. |

## `predict`

Normalize a sample against a reference model (anchoring `female_sex`/`male_sex` to diploid autosomes with continuous MAPQ precision weighting), segment with compiled Rust PELT change-point detection and a modified BIC penalty, score segments with arm-variance- and autocorrelation-adjusted BLUE Z-scores, and call constitutional integer copy-number events ($CN \in \{0, 1, 2, 3, 4+\}$) alongside default-on germline continuous mosaic calls (`--mosaic`, `--min-mosaic-fraction 0.15`). See [Outputs](outputs/index.md), [`predict` QC](outputs/qc-reports.md#predict), and [Visualization](outputs/visualization.md) for all generated files and schemas.

```console placeholder="SAMPLE,REFERENCE,PREFIX"
ccnv predict SAMPLE REFERENCE [--prefix PREFIX] [options]
```

| Flag / Argument | Default | Description |
| --- | --- | --- |
| `SAMPLE` | required | Input BAM, CRAM (requires `--fasta`), or sample `.ccnv` Parquet file. |
| `REFERENCE` | required | Reference `.ccnv` file from `reference`. |
| `--mode` | `germline` | Prediction mode: `germline` (standard diploid/haploid CNV and default-on continuous mosaic analysis) or `prenatal` (joint CNV, heavy-tailed ($t_4$) precision-weighted fetal fraction fusion, reference-side 24-band Fisher read weighting, normalized diagonal 4D SCA classification with vote-safe `chrX` DM `45,X` splitting, advisory 2-fetus `FF`/`FM`/`MM` twin stoichiometry, male-fetus $5\text{ kb}$ `chrY` MSY normalization, sample-adaptive 99%-power `LoD_FF`, coupled Student-$t_4$ + dual 24-band/8-motif DM 5-state origin calling, and chaotic-genome malignancy guarding). |
| `--twins / --no-twins` | `--no-twins` | Declare a known twin pregnancy in `prenatal` mode (`--twins` enables twin gestation stoichiometry and active-FF handling; `--no-twins` keeps singleton state unmodified and emits an advisory `"suspected_twin_discordance"` warning when opposite-sex twin posterior exceeds `0.80`). |
| `-o`, `--prefix` | sample path without last suffix | Output path prefix; default drops only the last suffix (`Path.with_suffix("")`), preserving the parent directory (see [Outputs](outputs/index.md#output-files-by-stage)). |
| `-t`, `--threads` | CPU count | Total CPU budget for alignment streaming, projection, and segmentation. |
| `--sex` | `autosomal` | Branch selection: `autosomal` (infers sex via female-ceiling `chrY` routing when sex branches exist), `female`, or `male`. (In `prenatal` mode, `chrX` always normalizes against the diploid `XX` female branch, and $5\text{ kb}$ `chrY` normalizes via `prenatal_ffy` when `fetal_sex == "M"` and is omitted when `fetal_sex == "F"`). |
| `--penalty` | `1.0` | Finite positive (`> 0`) breakpoint penalty multiplier $\gamma$ for mBIC segmentation over euchromatic arm blocks. |
| `--z-threshold` | `5.0` | Finite positive (`> 0`) absolute precision-weighted segment Z-score threshold for calling gains and losses. |
| `--ratio-threshold` | unset | Finite positive (`> 0`) absolute $\log_2$ ratio call threshold. Replaces `--z-threshold` for discrete integer and prenatal calls, while germline continuous mosaic calls still enforce $\vert Z \vert \ge$ `--z-threshold` in addition to $\vert \text{ratio} \vert \ge$ `--ratio-threshold`. |
| `--mosaic / --no-mosaic` | `--mosaic` | Enable or disable continuous single-copy germline mosaic NB Bayes-factor calling (no effect in `--mode prenatal`). |
| `--min-mosaic-fraction` | `0.15` | Minimum single-copy germline mosaic cell fraction in `[0.05, 0.85]` required for continuous mosaic calls when `--mosaic` is enabled. |
| `--min-reference-bins` | `3` | Minimum within-sample reference prototypes required to normalize a target bin. |
| `--mask-repeats` | `3` | Outlier-masking iterations during within-sample normalization. |
| `--max-blacklist-gap` | `2000000` | Maximum masked gap (bp) bridged within a single segment. |
| `--mappability` | reference track | Optional mappability BigWig override (`.bw`/`.bigWig`) for prediction normalization. |
| `--gc` | reference track | Optional GC content track override (`.gc.ccnv`/`.ccnv`, `.bw`/`.bigWig`, `.bed`/`.bed.gz`, `.bedgraph`/`.bedgraph.gz`, `.tsv`/`.txt`, or `.fa`/`.fasta`/`.fna`). |
| `--min-mappability` | `0.5` | Minimum bin mappability in `[0, 1]` required to keep a bin unmasked. |
| `--fasta` | unset | Reference FASTA (required when `SAMPLE` is CRAM). |
| `--plot / --no-plot` | `--plot` | Enable or disable the interactive HTML genome viewer ([Visualization](outputs/visualization.md)). |
| `--cytobands` | bundled GRCh38 when matched | Cytoband BED/TSV file (`.txt`, `.bed`, or `.gz`) used for ISCN call notations (`_calls.bed.gz`, `_calls.vcf.gz`, aberrations table) and plot ideograms, overriding bundled GRCh38 cytobands even when `--no-plot` is set. |
| `--genes` | bundled GRCh38 clinical when matched | Gene annotation file in BED4+/TSV (0-based half-open) or GTF/GFF3 (`gene` rows, 1-based closed converted to 0-based half-open), plain or `.gz`/`.bgz`, overriding bundled GRCh38 clinical genes ([Bundled Gene Track Provenance](outputs/visualization.md#4-bundled-gene-track-provenance); ignored with a warning when `--no-plot` is set). |
| `--vcf / --no-vcf` | `--vcf` | Enable or disable VCFv4.2 segment and call deliverables ([VCFv4.2 Deliverables](outputs/index.md#vcfv42-deliverables-predict)). |
| `--bins-vcf / --no-bins-vcf` | `--no-bins-vcf` | Opt-in per-bin VCFv4.2 generation (takes effect only when `--vcf` is enabled). |
| `--checksum / --no-checksum` | `--checksum` | Compute SHA-256 digests in the stage QC JSON (`--no-checksum` writes `"sha256": null`). |
| `--loglevel` | `WARNING` | Logging verbosity. |

![ccnv predict command flow metro map](/ccnv/diagrams/cli-predict.svg)

## Exit Codes

| Exit Code | Meaning |
| --- | --- |
| `0` | Command completed without error (including `ccnv ref-qc` when the reference usability verdict is `WARN` or `FAIL`). |
| `1` | Pipeline or runtime error catching `(CcnvError, ValueError, OSError)` — covering `ExtractError`, `AlignmentError`, `CovariateError`, `ReferenceError`, `InvalidInputError`, `ReferenceQCError`, `PredictError`, `BinCompatibilityError`, `SchemaError`, and `SchemaVersionError` — such as missing/incompatible inputs, schema validation failures, or mixed single-end/paired-end cohorts. |
| `2` | Command-line usage or argument validation error (such as missing required options or mutually exclusive `--samplesheet` and `--fasta` flags). |
