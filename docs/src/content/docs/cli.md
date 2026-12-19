---
title: CLI Reference
description: Command-line options, defaults, input requirements, and exit codes
---

`ccnv` provides five subcommands: `extract`, `reference`, `ref-gc`, `ref-qc`, and `predict`. Each command accepts `--prefix` and appends canonical output suffixes automatically.

Every subcommand accepts `-h`/`--help`, `-v`/`--version`, `--checksum / --no-checksum` (default `--checksum`), and `--loglevel` (`DEBUG`, `INFO`, `WARNING`, `ERROR`, `CRITICAL`; default `WARNING`; `--loglevel DEBUG` also prints version metadata and resolved options to `stderr`). See [Pipeline Architecture](pipeline.md) and [Methodology](methodology.md) for algorithm details, and [Outputs](outputs/index.md) ([QC Reports & MultiQC](outputs/qc-reports.md), [Visualization](outputs/visualization.md)) for generated files.

## `extract`

Extract binned read counts and fragment summaries from a BAM or CRAM alignment into a compact `.ccnv` sample file. Multi-threaded extraction requires an existing bam/cram index. See [Sample Parquet](outputs/index.md#sample-parquet-extract) and [`extract` QC](outputs/qc-reports.md#extract) for generated files.

```console placeholder="ALIGNMENT,PREFIX"
ccnv extract ALIGNMENT [--prefix PREFIX] [options]
```

| Flag / Argument | Default | Description |
| --- | --- | --- |
| `ALIGNMENT` | required | Input BAM or CRAM file. CRAM requires `--fasta`. |
| `--prefix` | input path without last extension | Output path prefix (keeps the input directory; e.g., `/data/sample.bam` becomes `/data/sample`; see [Outputs](outputs/index.md#output-files-by-stage)). |
| `--bin-size` | `5000` | Bin width in base pairs. |
| `--fasta` | unset | Reference FASTA file (required for CRAM inputs). |
| `--min-mapq` | `1` | Minimum mapping quality required to retain a read. |
| `--keep-duplicates` | off | Retain PCR and optical duplicate reads. |
| `--keep-secondary` | off | Retain secondary alignments. |
| `--keep-supplementary` | off | Retain supplementary alignments. |
| `--allow-improper-pairs` | off | Retain paired reads not marked as proper pairs. |
| `--all-contigs` | off | Bin every contig in the alignment header instead of canonical chromosomes only. |
| `-t`, `--threads` | CPU count | Number of worker threads for parallel alignment reading and decompression. |
| `--checksum / --no-checksum` | `--checksum` | Compute SHA-256 digests in the stage QC JSON (`--no-checksum` writes `null`). |
| `--loglevel` | `WARNING` | Logging verbosity. |

By default, only canonical chromosomes (positive integer chromosomes `>= 1` plus `X` and `Y`, with or without a `chr` prefix) are binned; mitochondrial, decoy, random, unplaced, ALT, and EBV contigs are skipped. Pass `--all-contigs` for non-numeric chromosome naming schemes or custom scaffolds (see [Coordinate & Storage Formats](pipeline.md#coordinate--storage-formats) for GRCh38 alternate-contig guidance).

![ccnv extract command flow metro map](/ccnv/diagrams/cli-extract.svg)

## `reference`

Build a reference model either from a cohort of control sample `.ccnv` files listed in a YAML/JSON samplesheet, or as a flat uniform-depth reference from a single FASTA file when no control cohort is available. See [Reference Parquet](outputs/index.md#reference-parquet-reference) and [`reference` QC](outputs/qc-reports.md#reference--ref-qc) for generated files.

```console placeholder="SAMPLESHEET.yaml,GENOME.fa,PREFIX"
ccnv reference --samplesheet SAMPLESHEET.yaml --prefix PREFIX [options]
ccnv reference --fasta GENOME.fa --prefix PREFIX [--bin-size N]
```

| Flag / Argument | Default | Description |
| --- | --- | --- |
| `-s`, `--samplesheet` | unset | Cohort samplesheet (`.yaml`, `.yml`, or `.json`) listing control `.ccnv` paths with optional `sex` and `ff` columns. Mutually exclusive with `--fasta`. |
| `--fasta` | unset | Reference FASTA for building a cohort-free flat uniform-depth reference (germline mode only). Mutually exclusive with `--samplesheet`. |
| `--mode` | `germline` | Reference mode: `germline` for standard constitutional and mosaic CNV calling (`autosomal`, `female_sex`, `male_sex`), or `prenatal` for cell-free DNA NIPS (builds `autosomal`, optional `female_sex`, `prenatal_autosomal`, and `prenatal_ffy`—omitting `male_sex`—with out-of-fold forward FF calibration, SCA, twin, and origin models; see [Methodology](methodology.md)). |
| `--prenatal-binsize` | `100000` | Bin size in base pairs (must be `>= --bin-size`) used for prenatal genome-wide fetal fraction models. |
| `--prefix` | required | Output path prefix (see [Outputs](outputs/index.md#output-files-by-stage)). |
| `--bin-size` | `cohort native` (`5000` for `--fasta`) | Target bin width in base pairs. Samples extracted at another bin size are rebinned in memory if contig lengths match. |
| `--all-contigs` | off | Include every FASTA contig when building a flat `--fasta` reference. |
| `--autosomal-contig` | all non-sex contigs | Autosomal contig name (repeatable). |
| `--sex-contig` | `X,Y,chrX,chrY` | Sex chromosome contig name (repeatable). Intersected with sample contigs in cohort mode; omitted in flat `--fasta` mode unless explicitly passed. |
| `--sex-signal-contig` | `chrY` | Contig whose relative coverage separates male and female samples (falls back to `Y`). |
| `--sex-cutoff` | inferred | Coverage fraction cutoff in `[0, 1]` on `--sex-signal-contig` above which a sample is classified as male. |
| `--pca-components` | auto | Maximum number of principal components per branch (selected automatically via Gavish-Donoho SVHT capped by cohort size when omitted). |
| `--max-batch-memory-mb` | `256` | Memory limit in MiB before large cohort matrices spill to temporary disk files. |
| `--min-cohort-size` | `10` | Minimum control samples required to build the autosomal reference. |
| `--min-sex-group-size` | `5` | Minimum control samples per sex required to build a sex-specific branch. |
| `--mappability` | unset | Mappability BigWig track (`.bw`/`.bigWig`) used to mask low-mappability regions and adjust coverage bias. |
| `--gc` | unset (FASTA in flat mode) | GC content track (`.gc.ccnv`/`.ccnv`, `.bw`/`.bigWig`, `.bed`/`.bedgraph`/`.tsv`/`.txt` (plain or `.gz`/`.bgz`/`.bgzf`), or `.fa`/`.fasta`/`.fna`). Derived automatically from `--fasta` in flat mode when omitted. |
| `--min-mappability` | `0.5` | Minimum bin mappability in `[0, 1]` required to keep a bin unmasked when `--mappability` is provided. |
| `--qc-report / --no-qc-report` | `--qc-report` | Write the reference QC JSON report and print a summary to `stderr`. |
| `--cohort-qc-action` | `exclude` | Action for anomalous control samples flagged before reference fitting: `exclude` (drop them), `warn` (keep and warn), or `fail` (abort). |
| `-t`, `--threads` | CPU count | Number of worker threads for sample loading and reference building. |
| `--checksum / --no-checksum` | `--checksum` | Compute SHA-256 digests in the stage QC JSON (`--no-checksum` writes `null`). |
| `--loglevel` | `WARNING` | Logging verbosity. |

![ccnv reference command flow metro map](/ccnv/diagrams/cli-reference.svg)

:::tip
**Library-Kit & Tissue Matching**: Build reference cohorts from controls processed with the same tissue source and library-preparation kit as test samples. Normalizing one tissue or kit (for example, invasive biopsy WGS) against a reference built from another tissue or kit (such as blood WGS) can leave multi-megabase pericentromeric batch shifts (`~0.11–0.13 log2`) that are indistinguishable from `~16–19%` somatic mosaicism in single-sample read depth alone (see [Methodological Assumptions](methodology.md#112-methodological-assumptions--known-statistical-limitations)).
:::

## `ref-gc`

Pre-compute a reusable GC content track (`<prefix>.gc.ccnv`) from an uncompressed reference FASTA once, then pass it to `--gc` in `ccnv reference` or `ccnv predict` to avoid re-scanning the FASTA across runs. A track built at a fine bin size (such as `5 kb`) works directly at that size and at any integer multiple (such as `25 kb`, `50 kb`, or `100 kb`). See [GC Track Parquet](outputs/index.md#gc-track-parquet-ref-gc) and [`ref-gc` QC](outputs/qc-reports.md#ref-gc) for generated files.

```console placeholder="FASTA,PREFIX"
ccnv ref-gc FASTA [--prefix PREFIX] [--bin-size 5000] [options]
```

| Flag / Argument | Default | Description |
| --- | --- | --- |
| `FASTA` | required | Uncompressed reference FASTA (`.fa`/`.fasta`/`.fna`). A `.fai` index enables parallel per-contig scanning with `-t > 1`. |
| `--prefix` | input path without last extension | Output path prefix (keeps the input directory); writes `PREFIX.gc.ccnv` and `PREFIX.ccnv.ref_gc_qc.json`. |
| `--bin-size` | `5000` | Base bin width in base pairs (reusable at exact and integer-multiple bin sizes). |
| `--all-contigs` | off | Scan every FASTA contig instead of canonical chromosomes only. |
| `-t`, `--threads` | CPU count | Worker threads for parallel per-contig scanning when a `.fai` index is present. |
| `--checksum / --no-checksum` | `--checksum` | Compute SHA-256 digests in the stage QC JSON (`--no-checksum` writes `null`). |
| `--loglevel` | `WARNING` | Logging verbosity. |

## `ref-qc`

Audit an existing reference `.ccnv` file, write its QC report JSON, and print a usability verdict (`PASS`, `WARN`, or `FAIL`) to `stderr`. See [`ref-qc` QC](outputs/qc-reports.md#reference--ref-qc) for the report schema.

```console placeholder="REFERENCE,PREFIX"
ccnv ref-qc REFERENCE [--prefix PREFIX] [options]
```

| Flag / Argument | Default | Description |
| --- | --- | --- |
| `REFERENCE` | required | Existing reference `.ccnv` file. |
| `--prefix` | input path without last extension | Output path prefix (keeps the input directory; see [Outputs](outputs/index.md#output-files-by-stage)). |
| `--checksum / --no-checksum` | `--checksum` | Compute a SHA-256 digest for `REFERENCE` in the stage QC JSON (`--no-checksum` writes `null`). |
| `--loglevel` | `WARNING` | Logging verbosity. |

## `predict`

Normalize a sample against a reference model, segment the genome into copy-number regions, and write BED, VCF, QC JSON, and interactive HTML deliverables. In `germline` mode, `predict` calls constitutional integer copy numbers (`0`, `1`, `2`, `3`, `4+`) alongside default-on sub-clonal mosaic calls (`--mosaic`, `--min-mosaic-fraction 0.15`). See [Methodology](methodology.md) for statistical details and [Outputs](outputs/index.md), [`predict` QC](outputs/qc-reports.md#predict), and [Visualization](outputs/visualization.md) for generated files.

```console placeholder="SAMPLE,REFERENCE,PREFIX"
ccnv predict SAMPLE REFERENCE [--prefix PREFIX] [options]
```

| Flag / Argument | Default | Description |
| --- | --- | --- |
| `SAMPLE` | required | Input BAM, CRAM (requires `--fasta`), or sample `.ccnv` file. |
| `REFERENCE` | required | Reference `.ccnv` file built with `ccnv reference`. |
| `--mode` | `germline` | Prediction mode: `germline` for constitutional and mosaic CNV calling, or `prenatal` for NIPS cfDNA analysis (estimates fetal fraction, fetal sex, sex chromosome aneuploidies, twin warnings, maternal vs. fetal/placental origin, and sample-specific detection limits). Strictly requires `mode == reference.mode` in both directions. |
| `--twins / --no-twins` | `--no-twins` | Declare a known twin pregnancy in `prenatal` mode. With `--no-twins` (default), singleton calling is preserved and an advisory `suspected_twin_discordance` warning is emitted if opposite-sex twins are suspected. |
| `-o`, `--prefix` | input path without last extension | Output path prefix (keeps the input directory; see [Outputs](outputs/index.md#output-files-by-stage)). |
| `-t`, `--threads` | CPU count | Number of worker threads for alignment reading, normalization, and output generation. |
| `--sex` | `autosomal` | Sex branch for X/Y normalization: `autosomal` (auto-detects sex from the reference sex-signal contig, default `chrY`/`Y`, when sex branches exist), `female`, or `male`. In `prenatal` mode, `chrX` always uses the female branch and `chrY` is evaluated when a male fetus is detected. |
| `--penalty` | `1.0` | Positive (`> 0`) segmentation penalty multiplier; higher values produce fewer, longer segments. |
| `--z-threshold` | `5.0` | Positive (`> 0`) absolute segment Z-score cutoff for calling gains and losses. |
| `--ratio-threshold` | unset | Positive (`> 0`) absolute $\log_2$-ratio call cutoff. Replaces `--z-threshold` for discrete integer and prenatal calls; germline mosaic calls still require both `--z-threshold` and `--ratio-threshold`. |
| `--mosaic / --no-mosaic` | `--mosaic` | Enable or disable sub-clonal germline mosaic CNV calling (`--no-mosaic` restricts germline output to integer copy numbers; ignored in `prenatal` mode). |
| `--min-mosaic-fraction` | `0.15` | Minimum cellular mosaic fraction in `[0.05, 0.85]` required for germline mosaic calls when `--mosaic` is enabled. |
| `--min-reference-bins` | `3` | Minimum reference bins required to normalize a target bin. |
| `--mask-repeats` | `3` | Outlier-masking iterations during sample normalization. |
| `--max-blacklist-gap` | `2000000` | Maximum masked gap in base pairs bridged within a single segment. |
| `--mappability` | reference track | Optional mappability BigWig override (`.bw`/`.bigWig`) for prediction normalization. |
| `--gc` | reference track | Optional GC content track override (`.gc.ccnv`/`.ccnv`, `.bw`/`.bigWig`, `.bed`/`.bedgraph`/`.tsv`/`.txt` (plain or `.gz`/`.bgz`/`.bgzf`), or `.fa`/`.fasta`/`.fna`). |
| `--min-mappability` | `0.5` | Minimum bin mappability in `[0, 1]` required to keep a bin unmasked. |
| `--fasta` | unset | Reference FASTA file (required when `SAMPLE` is CRAM). |
| `--plot / --no-plot` | `--plot` | Enable or disable the interactive HTML genome viewer ([Visualization](outputs/visualization.md)). |
| `--cytobands` | bundled GRCh38 when matched | Custom cytoband file (`.txt`, `.bed`, or `.gz`) for ISCN call notations (`_calls.bed.gz`, `_calls.vcf.gz`, aberrations table) and plot ideograms; overrides bundled GRCh38 cytobands even when `--no-plot` is set. |
| `--genes` | bundled GRCh38 clinical when matched | Custom gene track (`.bed`, `.tsv`, `.gtf`, `.gff`, `.gff3`, plain or `.gz`/`.bgz`) to display in the HTML plot, overriding bundled GRCh38 clinical genes ([Bundled Gene Track Provenance](outputs/visualization.md#4-bundled-gene-track-provenance); ignored with a warning when `--no-plot` is set). |
| `--vcf / --no-vcf` | `--vcf` | Enable or disable VCFv4.2 segment and call outputs ([VCFv4.2 Deliverables](outputs/index.md#vcfv42-deliverables-predict)). |
| `--bins-vcf / --no-bins-vcf` | `--no-bins-vcf` | Also write a per-bin VCFv4.2 file (only applies when `--vcf` is enabled). |
| `--checksum / --no-checksum` | `--checksum` | Compute SHA-256 digests in the stage QC JSON (`--no-checksum` writes `null`). |
| `--loglevel` | `WARNING` | Logging verbosity. |

![ccnv predict command flow metro map](/ccnv/diagrams/cli-predict.svg)

## Exit Codes

| Exit Code | Meaning |
| --- | --- |
| `0` | Command completed without error (including `ccnv ref-qc` when the reference usability verdict is `WARN` or `FAIL`). |
| `1` | Pipeline or runtime error, such as missing samplesheet entries or alignment indexes, incompatible bin sizes or contigs, outdated schema versions, invalid tracks, or mixed single-end and paired-end cohorts. |
| `2` | Command-line usage or option validation error (such as non-existent CLI input paths, missing required options, or passing both `--samplesheet` and `--fasta`). |
