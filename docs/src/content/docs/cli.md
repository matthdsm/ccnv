---
title: CLI Reference
description: Command-line options, defaults, input requirements, outputs, and exit codes
---

`ccnv` provides four subcommands: `extract`, `reference`, `ref-qc`, and `predict`. Commands accept `--prefix` and append canonical suffixes automatically; omit file extensions in `--prefix`.

Every command accepts `-h`/`--help`, `-v`/`--version`, `--checksum / --no-checksum` (default `--checksum`), and `--loglevel` (`DEBUG`, `INFO`, `WARNING`, `ERROR`, `CRITICAL`; default `WARNING`). Each stage writes a self-identifying JSON QC report (`<prefix>.ccnv.extract_qc.json`, `<prefix>.ccnv.reference_qc.json`, `<prefix>.ccnv.ref_qc.json`, or `<prefix>.ccnv.predict_qc.json`) containing an embedded `"run"` provenance block with tool/Rust/schema versions, resolved parameters (including defaults), execution timing, and role-keyed input/output file sizes and SHA-256 digests (`--no-checksum` skips hashing and writes `"sha256": null`); `--loglevel DEBUG` also logs version metadata and resolved parameters to `stderr`. See [Pipeline Architecture](pipeline.md) for stage details.

<details>
<summary>Shared <code>run</code> provenance schema across stage QC JSON reports</summary>

```json
{
  "tool": "ccnv",
  "version": "<ccnv-version>",
  "core_version": "<core-version>",
  "schema_version": "<schema-version>",
  "command": "reference",
  "parameters": {
    "samplesheet": "cohort.yaml",
    "prefix": "reference",
    "bin_size": 5000,
    "checksum": true
  },
  "argv": ["ccnv", "reference", "-s", "cohort.yaml", "--prefix", "reference"],
  "loglevel": "WARNING",
  "started_at": "2026-12-02T08:00:00Z",
  "duration_s": 14.230412,
  "inputs": {
    "samplesheet": {
      "path": "cohort.yaml",
      "size_bytes": 1024,
      "sha256": "<64-char-hex-or-null>"
    },
    "cohort": {
      "count": 24,
      "total_size_bytes": 100663296,
      "sha256": "<order-invariant-64-char-hex-or-null>"
    }
  },
  "outputs": {
    "reference_parquet": {
      "path": "reference.ccnv",
      "size_bytes": 25165824,
      "sha256": "<64-char-hex-or-null>"
    }
  }
}
```

</details>

## `extract`

Stream a BAM or CRAM alignment into binned sample Parquet sketches (`<prefix>.ccnv`) and `<prefix>.ccnv.extract_qc.json` using the compiled Rust `ccnv._core` scanner, binning paired-end proper pairs by dyad midpoint (`TLEN > 0`) and single-end reads by 0-based `reference_start`. Populates per-bin `count`, `paired_count`, `frag_len_sum`, `short_frag_count`, `endpoint_count`, `frag_gc_sum`, and 24 fixed-edge variable-width (`20 bp`, `10 bp`, `50 bp`, and `201 bp`) fragment length bands `frag_bands` along with `ccnv.qc` and `ccnv.fragmentomics` Parquet metadata. Single-threaded extraction streams sequentially without an index; multi-threaded tile extraction requires an existing `.bai`/`.csi`/`.crai` index.

```console
ccnv extract ALIGNMENT [--prefix PREFIX] [options]
```

| Flag / Argument | Default | Description |
| --- | --- | --- |
| `ALIGNMENT` | required | Input BAM or CRAM file. CRAM requires `--fasta`. |
| `--prefix` | alignment stem | Output prefix. Writes `<prefix>.ccnv` and `<prefix>.ccnv.extract_qc.json`. |
| `--bin-size` | `5000` | Bin width in bases. Final contig bins may be shorter. |
| `--fasta` | unset | Reference FASTA (required for CRAM). |
| `--min-mapq` | `1` | Minimum mapping quality to retain. |
| `--keep-duplicates` | off | Retain SAM duplicate reads (`0x400`). |
| `--keep-secondary` | off | Retain secondary alignments (`0x100`). |
| `--keep-supplementary` | off | Retain supplementary alignments (`0x800`). |
| `--allow-improper-pairs` | off | Retain paired reads not flagged as proper pairs. |
| `--all-contigs` | off | Bin all header contigs instead of canonical chromosomes (`1-22`, `X`, `Y`) only. |
| `-t`, `--threads` | CPU count | Total CPU budget for parallel tile streaming and decompression. |
| `--checksum / --no-checksum` | `--checksum` | Compute SHA-256 digests for input and output files in `<prefix>.ccnv.extract_qc.json` (`--no-checksum` writes `"sha256": null`). |
| `--loglevel` | `WARNING` | Logging verbosity. |

By default, only canonical chromosomes (`1` to `22`, `X`, `Y`, with or without `chr` prefix, case-insensitive) are binned; mitochondrial, decoy, random, unplaced, ALT, and EBV contigs are skipped. Pass `--all-contigs` for non-human or custom assemblies.

:::caution
**Human GRCh38 `*_alt` Scaffolds & `--all-contigs`**: Do not pass `--all-contigs` on human assemblies containing `*_alt`, decoy, or unplaced scaffolds: it bins each scaffold as a separate chromosome rather than summing counts onto canonical chromosomes. For GRCh38 CNV calling, prefer `GRCh38_no_alt_analysis_set` (or a consistent ALT-aware pipeline across all cohort and test samples), and never mix `no_alt` and `*_alt`-containing alignments between `ccnv reference` and `ccnv predict` or pair an ALT-aligned sample with a `--fasta` flat reference.
:::

```mermaid
flowchart LR
    A["BAM / CRAM Alignment"] --> B["Index & Header Parsing"]
    B --> C["Contig Filtering"]
    C --> D["Parallel Tile Streaming (ccnv._core)"]
    D --> E["Flag & MAPQ Filtering"]
    E --> F["Dyad Midpoint & 24-Band Binning"]
    F --> G["<prefix>.ccnv (Schema 2.0.0) & <prefix>.ccnv.extract_qc.json"]
```

<details>
<summary>Example <code>extract_qc.json</code> output structure</summary>

```json
{
  "schema_version": "<schema-version>",
  "sample": "sample",
  "bin_size": 5000,
  "paired_end": true,
  "contigs": 24,
  "num_bins": 606196,
  "read_metrics": {
    "reads_seen": 12000000,
    "reads_kept": 11500000,
    "mate_dedup_skipped": 5750000,
    "reads_filtered": 500000,
    "effective_reads_examined": 12000000,
    "effective_reads_kept": 11500000,
    "autosomal_reads_kept": 11000000,
    "sex_reads_kept": 500000,
    "filter_unmapped": 100000,
    "filter_no_start": 0,
    "filter_secondary": 25000,
    "filter_supplementary": 15000,
    "filter_duplicate": 210000,
    "filter_improper_pair": 50000,
    "filter_mapq": 100000
  },
  "fragmentomics": {
    "paired_end": true,
    "total_paired_fragments": 5750000,
    "chromatosome_mode_bp": 167.0,
    "core_shoulder_bp": 145.0,
    "sizing_shift_bp": 0.0,
    "self_referenced_peak_ratio": 1.42,
    "dinucleosome_fraction": 0.12,
    "high_mw_fraction": 0.01,
    "helical_10bp_amplitude": 0.04,
    "motif_diversity_score": 0.96,
    "warnings": []
  },
  "run": {
    "tool": "ccnv",
    "version": "<ccnv-version>",
    "core_version": "<core-version>",
    "schema_version": "<schema-version>",
    "command": "extract",
    "parameters": {
      "alignment": "sample.bam",
      "prefix": "sample",
      "bin_size": 5000,
      "checksum": true
    },
    "argv": ["ccnv", "extract", "sample.bam", "--prefix", "sample"],
    "loglevel": "WARNING",
    "started_at": "2026-12-02T08:00:00Z",
    "duration_s": 8.4123,
    "inputs": {
      "alignment": {
        "path": "sample.bam",
        "size_bytes": 104857600,
        "sha256": "<64-char-hex-or-null>"
      }
    },
    "outputs": {
      "sample_parquet": {
        "path": "sample.ccnv",
        "size_bytes": 4194304,
        "sha256": "<64-char-hex-or-null>"
      }
    }
  }
}
```

</details>

## `reference`

Build a reference model from a cohort of control sample `.ccnv` files described by a root-list YAML/JSON samplesheet, or a flat uniform-depth model from a single FASTA file when no control cohort is available.

```console
ccnv reference --samplesheet SAMPLESHEET.yaml --prefix PREFIX [options]
ccnv reference --fasta GENOME.fa --prefix PREFIX [--bin-size N]
```

| Flag / Argument | Default | Description |
| --- | --- | --- |
| `-s`, `--samplesheet` | unset | Cohort samplesheet (`.yaml`, `.yml`, or `.json`) in root-list format listing sample Parquets with optional `sex` and `ff` overrides. Mutually exclusive with `--fasta`. |
| `--fasta` | unset | Reference FASTA for building a flat uniform-depth reference model without a cohort (germline mode only). Mutually exclusive with `--samplesheet`. |
| `--mode` | `germline` | Reference model mode: `germline` (standard CNV models) or `prenatal` (fits CNV branches plus Poisson MSY `FFY`, 100 kb logit-ensemble `FFA`, forward $R_X$, fetal/maternal fragment length densities, reference-side 24-band Fisher weighting $w^{\ast}_{0.08}$, and 36-feature logit-ensemble `FF_size`). |
| `--prenatal-binsize` | `100000` | Target bin size in bases for coarsening autosomal and `chrX` counts in memory for prenatal `FFA` and `FFX` models. |
| `--prefix` | required | Output prefix. Writes `<prefix>.ccnv` and `<prefix>.ccnv.reference_qc.json`. |
| `--bin-size` | `5000` | Target bin size in bases. Cohort samples with different bin sizes are rebinned in memory if contig lengths match. |
| `--all-contigs` | off | Include all FASTA contigs when building a flat reference. |
| `--autosomal-contig` | all non-sex contigs | Autosomal contig name (repeatable). |
| `--sex-contig` | `X,Y,chrX,chrY` | Sex contig name (repeatable). Intersected with sample contigs in cohort mode; cleared into `autosomal` in flat `--fasta` mode unless explicitly passed. |
| `--sex-signal-contig` | `chrY` | Contig coverage fraction used to infer male vs. female samples (falls back to `Y`). |
| `--sex-cutoff` | inferred | Coverage fraction threshold on `--sex-signal-contig` above which samples are classified as male. |
| `--pca-components` | unset | Optional maximum number of principal components per branch (when omitted, optimal rank up to `60` is selected dynamically via Gavish-Donoho SVHT). |
| `--max-batch-memory-mb` | `256` | Memory cap (MiB) before cohort count matrices spill to temporary memory-mapped files. |
| `--min-cohort-size` | `10` | Minimum control samples required for the autosomal branch. |
| `--min-sex-group-size` | `5` | Minimum samples per sex required to build a sex-specific branch. |
| `--mappability` | unset | Mappability BigWig track (`.bw`/`.bigWig`) for masking and per-sample bias normalization. |
| `--gc` | unset (or FASTA in flat mode) | GC content track (`.bw`/`.bigWig`, `.bed`/`.bed.gz`, `.bedgraph`/`.bedgraph.gz`, `.tsv`/`.txt`, or `.fa`/`.fasta`/`.fna`). Automatically derived from the input FASTA in flat reference mode when omitted. |
| `--min-mappability` | `0.5` | Minimum bin mappability in `[0, 1]` required to keep a bin unmasked when `--mappability` is provided. |
| `--qc-report / --no-qc-report` | `--qc-report` | Write `<prefix>.ccnv.reference_qc.json` and print a QC summary to `stderr`. |
| `-t`, `--threads` | CPU count | CPU budget for parallel sample loading and reference modeling. |
| `--checksum / --no-checksum` | `--checksum` | Compute SHA-256 digests for input tracks, cohort samples, and `<prefix>.ccnv` in `<prefix>.ccnv.reference_qc.json` (`--no-checksum` writes `"sha256": null`). |
| `--loglevel` | `WARNING` | Logging verbosity. |

```mermaid
flowchart LR
    A["Samplesheet (.yaml/.json) or FASTA"] --> B["Validation & In-Memory Rebinning"]
    B --> C["DESeq2 Depth Scaling & Poisson Covariate Normalization"]
    C --> D["Sex Inference & Branching"]
    D --> E["Gavish-Donoho PCA Decomposition"]
    E --> F["Prototype Graph & Empirical Bayes Nulls"]
    F --> G["<prefix>.ccnv & <prefix>.ccnv.reference_qc.json"]
```

<details>
<summary>Example <code>reference_qc.json</code> output structure</summary>

```json
{
  "schema_version": "<schema-version>",
  "overall_verdict": "PASS",
  "worst_severity": 0,
  "messages": [],
  "parameters": {
    "bin_size": 5000,
    "mode": "germline",
    "prenatal_bin_size": 100000,
    "pca_components": 6,
    "min_ref_bins": 150,
    "flat": false,
    "autosomal_contigs": ["chr1", "chr2"],
    "sex_contigs": ["chrX", "chrY"],
    "sex_signal_contig": "chrY",
    "sex_cutoff": 0.005,
    "sex_source": "inferred",
    "gc_corrected": true,
    "mappability_corrected": true,
    "fragmentomics_corrected": true,
    "min_mappability": 0.5
  },
  "cohort": {
    "sample_count": 24,
    "sample_sexes": ["female", "male"],
    "sex_inference": {
      "passed": true,
      "cutoff": 0.005,
      "fractions": [0.0001, 0.0092],
      "reason": "ok",
      "quarantined_indices": []
    }
  },
  "branches": {
    "autosomal": {
      "n_bins": 574000,
      "n_valid": 540000,
      "n_masked": 34000,
      "mask_pct": 5.923345,
      "mean_of_means": 0.92,
      "std_of_means": 0.34,
      "n_mean_outlier": 120,
      "outlier_pct": 0.022222,
      "n_low_refs": 0,
      "signal_contig_metrics": null,
      "verdict": "PASS",
      "message": ""
    }
  },
  "reference_path": "reference.ccnv",
  "run": {
    "tool": "ccnv",
    "version": "<ccnv-version>",
    "core_version": "<core-version>",
    "schema_version": "<schema-version>",
    "command": "reference",
    "parameters": {
      "samplesheet": "cohort.yaml",
      "prefix": "reference",
      "bin_size": 5000,
      "checksum": true
    },
    "argv": ["ccnv", "reference", "-s", "cohort.yaml", "--prefix", "reference"],
    "loglevel": "WARNING",
    "started_at": "2026-12-02T08:00:00Z",
    "duration_s": 14.230412,
    "inputs": {
      "samplesheet": {
        "path": "cohort.yaml",
        "size_bytes": 1024,
        "sha256": "<64-char-hex-or-null>"
      },
      "gc": {
        "path": "genome.fa",
        "size_bytes": 3100000000,
        "sha256": "<64-char-hex-or-null>"
      },
      "mappability": {
        "path": "mappability.bw",
        "size_bytes": 524288000,
        "sha256": "<64-char-hex-or-null>"
      },
      "cohort": {
        "count": 24,
        "total_size_bytes": 100663296,
        "sha256": "<order-invariant-64-char-hex-or-null>"
      }
    },
    "outputs": {
      "reference_parquet": {
        "path": "reference.ccnv",
        "size_bytes": 25165824,
        "sha256": "<64-char-hex-or-null>"
      }
    }
  }
}
```

</details>

## `ref-qc`

Check reference quality metrics and branch usability verdicts (`PASS`, `WARN`, `FAIL`) on an existing reference `.ccnv` file, writing `<prefix>.ccnv.ref_qc.json` (including a `prenatal` summary block for prenatal references) and printing a summary verdict to `stderr`.

```console
ccnv ref-qc REFERENCE [--prefix PREFIX] [options]
```

| Flag / Argument | Default | Description |
| --- | --- | --- |
| `REFERENCE` | required | Existing reference `.ccnv` file. |
| `--prefix` | reference stem | Output prefix. Writes `<prefix>.ccnv.ref_qc.json`. |
| `--checksum / --no-checksum` | `--checksum` | Compute a SHA-256 digest for `REFERENCE` in `<prefix>.ccnv.ref_qc.json` (`--no-checksum` writes `"sha256": null`). |
| `--loglevel` | `WARNING` | Logging verbosity. |

`<prefix>.ccnv.ref_qc.json` uses the same branch/verdict structure as `reference_qc.json` (plus `"prenatal"` when auditing a prenatal reference), with `"run.inputs"` containing `"reference"` and `"run.outputs": {}`.

## `predict`

Normalize a sample against a reference model, segment with compiled Rust PELT change-point detection and a modified BIC penalty, score segments with precision-weighted Z-scores adjusted for neighboring-bin correlation, and call integer copy-number events via Bayes factors ($CN \in \{0, 1, 2, 3, 4+\}$).

```console
ccnv predict SAMPLE REFERENCE [--prefix PREFIX] [options]
```

| Flag / Argument | Default | Description |
| --- | --- | --- |
| `SAMPLE` | required | Input BAM, CRAM (requires `--fasta`), or sample `.ccnv` Parquet file. |
| `REFERENCE` | required | Reference `.ccnv` file from `reference`. |
| `--mode` | `germline` | Prediction mode: `germline` (standard diploid CNV analysis) or `prenatal` (joint CNV, heavy-tailed ($t_4$) precision-weighted fetal fraction fusion, reference-side 24-band Fisher read weighting, joint 4-channel SCA classification, 2-fetus `FF`/`FM`/`MM` twin sex-pair classification, male-fetus $5\text{ kb}$ `chrY` MSY normalization, ratio-based segment discordance, and 5-state joint depth/fragment-length origin calling). |
| `--twins / --no-twins` | `--no-twins` | Declare a known twin pregnancy in `prenatal` mode (`--twins` forces twin mode, while `--no-twins` runs default automatic detection evaluating twin sex composition `FF`/`FM`/`MM` alongside `sca`). |
| `-o`, `--prefix` | sample stem | Output path prefix. |
| `-t`, `--threads` | CPU count | Total CPU budget for alignment streaming, projection, and segmentation. |
| `--sex` | `autosomal` | Branch selection: `autosomal` (infers sex when sex branches exist), `female`, or `male`. (In `prenatal` mode, `chrX` always normalizes against the diploid `XX` female branch, and $5\text{ kb}$ `chrY` normalizes via `prenatal_ffy` when `fetal_sex == "M"` and is omitted when `fetal_sex == "F"`). |
| `--penalty` | `1.0` | Breakpoint penalty multiplier $\gamma$ for mBIC segmentation over euchromatic arm blocks. |
| `--z-threshold` | `3.0` | Absolute precision-weighted segment Z-score threshold for calling gains and losses. |
| `--ratio-threshold` | unset | Absolute $\log_2$ ratio call threshold (overrides `--z-threshold` when set). |
| `--min-reference-bins` | `3` | Minimum within-sample reference prototypes required to normalize a target bin. |
| `--mask-repeats` | `3` | Outlier-masking iterations during within-sample normalization. |
| `--max-blacklist-gap` | `2000000` | Maximum masked gap (bp) bridged within a single segment. |
| `--mappability` | reference track | Optional mappability BigWig override (`.bw`/`.bigWig`) for prediction normalization. |
| `--gc` | reference track | Optional GC content track override (`.bw`/`.bigWig`, `.bed`/`.bed.gz`, `.bedgraph`/`.bedgraph.gz`, `.tsv`/`.txt`, or `.fa`/`.fasta`/`.fna`). |
| `--min-mappability` | `0.5` | Minimum bin mappability in `[0, 1]` required to keep a bin unmasked. |
| `--fasta` | unset | Reference FASTA (required when `SAMPLE` is CRAM). |
| `--plot / --no-plot` | `--plot` | Write self-contained offline genome-wide `<prefix>_plot.html`. |
| `--cytobands` | bundled GRCh38 when matched | Cytoband BED/TSV file (`.txt`, `.bed`, or `.gz`) rendered above the genome plot, overriding bundled GRCh38 cytobands auto-loaded when canonical contig lengths match `hg38` (ignored with a warning when `--no-plot` is set). |
| `--genes` | bundled GRCh38 clinical when matched | Gene annotation file in BED4+/TSV (0-based half-open) or GTF/GFF3 (`gene` rows, 1-based closed converted to 0-based half-open), plain or `.gz`/`.bgz`, rendered in the bottom `Genes` track and Aberrations table of `<prefix>_plot.html` and overriding bundled GRCh38 clinical genes ([Bundled Gene Track Provenance](visualization.md#4-bundled-gene-track-provenance); ignored with a warning when `--no-plot` is set). |
| `--vcf / --no-vcf` | `--vcf` | Write bgzipped and tabix-indexed VCFv4.2 segment and call files. |
| `--bins-vcf / --no-bins-vcf` | `--no-bins-vcf` | Opt-in generation of large per-bin VCFv4.2 file (`<prefix>_bins.vcf.gz`; takes effect only when `--vcf` is enabled). |
| `--checksum / --no-checksum` | `--checksum` | Compute SHA-256 digests for inputs (including auto-loaded bundled GRCh38 tracks when plotting) and primary deliverables in `<prefix>.ccnv.predict_qc.json` (`--no-checksum` writes `"sha256": null`). |
| `--loglevel` | `WARNING` | Logging verbosity. |

Prediction outputs:

- `<prefix>_bins.bed.gz` (`.tbi` or `.csi`) and optional `<prefix>_bins.vcf.gz` (`.tbi` or `.csi`): Per-bin $\log_2$ ratio, z-score, precision weight, reference bin count, mask status, and branch (`.csi` index emitted automatically when any contig exceeds $512\text{ Mb}$; includes `prenatal_ffy` $5\text{ kb}$ `chrY` bins in `prenatal` mode when `fetal_sex == "M"`, omitted when `fetal_sex == "F"`).
- `<prefix>_segments.bed.gz` (`.tbi` or `.csi`) and `<prefix>_segments.vcf.gz` (`.tbi` or `.csi`): Segmented intervals with weighted mean $\log_2$ ratio, segment Z-score, weight, bin count, and call (including male-fetus `chrY` segments when `fetal_sex == "M"`). In `prenatal` mode, BED tables append `expected_ratio`, `implied_ff`, `discordant`, `discordance_reason`, `frag_short_ratio`, `frag_llr_size`, and `origin_call`, and VCF files add `INFO` tags (`DISCORDANT`, `DISC_REASON`, `FRAG_SHORT_R`, `FRAG_LLR`, `ORIGIN`, `MOSAIC_FRAC`), `FORMAT` fields (`EXP_LOG2R`, `IMPLIED_FF`), and header metadata (`##fetalSex`, `##fetalFraction`, `##scaCall`).
- `<prefix>_calls.bed.gz` (`.tbi` or `.csi`) and `<prefix>_calls.vcf.gz` (`.tbi` or `.csi`): Called `gain` and `loss` segments only (encoded as `<DUP>` and `<DEL>` in VCFv4.2, including prenatal columns and tags in `prenatal` mode).
- `<prefix>.ccnv.predict_qc.json`: Structured QC report covering predicted sample `sex`, effective read accounting and $\lambda_{\text{GC}}$, `cnv_summary`, paired-end `fragmentomics` metrics (`WARN_HIGH_LEUKOCYTE_DNA` when `high_mw_fraction > 0.05`), `prenatal` diagnostics (`null` in germline mode; fetal fraction estimators, `sca`, `twin`, `origin_summary`, and analytical LODs in prenatal mode), and `"run"` provenance (`inputs` including `"bundled:..."` entries when GRCh38 cytobands/genes are auto-loaded under `--plot`, and `outputs` listing generated deliverables while excluding QC JSON and `.tbi`/`.csi` index sidecars).
- `<prefix>_plot.html`: Self-contained offline Plotly WebGL genome-wide copy-number profile (embedding bundled `plotly-gl2d-2.35.2.min.js.gz` with zero external CDN requests) featuring pan/zoom, coordinate/cytoband/gene-symbol search, configurable Z-score and $\log_2$ ratio threshold color-coding, cytoband ideogram track (auto-populated from bundled GRCh38 cytobands when canonical contig lengths match `hg38`, or overridden via `--cytobands`), synchronized bottom clinical `Genes` track (auto-populated from bundled GRCh38 ClinGen + GenCC clinical genes or overridden via `--genes`, with zoom-adaptive gene symbol labels at $\le 250\text{ Mb}$), collapsible bottom aberrations table (with `Genes` column, sortable headers, filter pills, click-row locus zoom, and offline `<sample>_aberrations.tsv` export), and, in `prenatal` mode, prenatal status banner (`FF (Y/A/X/Size)`, displaying the resolved twin sex pair such as `Twins (F/M)` when `gestation == "twin"` and per-sex `Twin FF (M/F)` when both `male_ff` and `female_ff` are available), male-fetus `chrY` profile when `fetal_sex == "M"` (omitted when `fetal_sex == "F"`), fetal fraction reference lines, fragmentomic origin hover and table columns, and high-contrast purple `#9333ea` discordant segment overlays. See [Visualization Overview](visualization.md) (including [Bundled Gene Track Provenance](visualization.md#4-bundled-gene-track-provenance)) for track details and provenance.

<details>
<summary>Example <code>predict_qc.json</code> output structure</summary>

```json
{
  "schema_version": "<schema-version>",
  "mode": "prenatal",
  "sample": "sample",
  "sex": "male",
  "read_metrics": {
    "effective_reads_examined": 12000000,
    "effective_reads_kept": 11500000,
    "autosomal_reads_kept": 11000000,
    "sex_reads_kept": 500000,
    "filter_drops": {
      "unmapped": 100000,
      "mapq": 100000,
      "duplicate": 210000,
      "secondary": 25000,
      "supplementary": 15000,
      "improper_pair": 50000,
      "no_start": 0
    },
    "total_bins": 574000,
    "usable_bins": 540000,
    "masked_bins": 34000,
    "mean_bin_count": 20.034843,
    "median_bin_count": 19.0,
    "lambda_gc": 1.021
  },
  "cnv_summary": {
    "total_segments": 48,
    "gain_calls": 1,
    "loss_calls": 0,
    "discordant_segments": 0
  },
  "fragmentomics": {
    "paired_end": true,
    "total_paired_fragments": 5750000,
    "chromatosome_mode_bp": 167.0,
    "core_shoulder_bp": 145.0,
    "sizing_shift_bp": 0.0,
    "self_referenced_peak_ratio": 1.42,
    "dinucleosome_fraction": 0.12,
    "high_mw_fraction": 0.01,
    "helical_10bp_amplitude": 0.04,
    "motif_diversity_score": 0.96,
    "warnings": []
  },
  "prenatal": {
    "fetal_sex": "M",
    "gestation": "singleton",
    "fetal_sexes": null,
    "male_ff": null,
    "female_ff": null,
    "twin_confidence": null,
    "active_ff": 0.095,
    "effective_ff": 0.095,
    "active_ff_se": 0.008,
    "active_ff_source": "FUSED",
    "ffy": 0.094,
    "ffx": 0.091,
    "ffa": 0.098,
    "ff_size": 0.096,
    "chrx_ratio": 0.9545,
    "chry_score": 0.0041,
    "yfrac_threshold": 0.0012,
    "sca": {
      "call": "XY",
      "is_aneuploid": false,
      "confidence": 0.999,
      "chrx_zscore": -4.2,
      "ff_delta": 0.003
    },
    "twin": {
      "call": "MM",
      "fetal_sexes": ["M", "M"],
      "is_twin": false,
      "twin_probability": 0.01,
      "confidence": 0.99,
      "posteriors": {
        "FF": 0.0001,
        "FM": 0.0099,
        "MM": 0.99
      },
      "male_ff": 0.095,
      "female_ff": 0.0
    },
    "low_ff_warning": false,
    "warnings": [],
    "origin_summary": {
      "FETAL_CONSTITUTIONAL": 1
    },
    "lod_ff_35mb": 0.025,
    "lod_ff_3mb": 0.065
  },
  "run": {
    "tool": "ccnv",
    "version": "<ccnv-version>",
    "core_version": "<core-version>",
    "schema_version": "<schema-version>",
    "command": "predict",
    "parameters": {
      "sample": "sample.ccnv",
      "reference": "reference.ccnv",
      "prefix": "results/sample",
      "checksum": true
    },
    "argv": ["ccnv", "predict", "sample.ccnv", "reference.ccnv", "--prefix", "results/sample"],
    "loglevel": "WARNING",
    "started_at": "2026-12-02T08:00:00Z",
    "duration_s": 5.125,
    "inputs": {
      "sample": {
        "path": "sample.ccnv",
        "size_bytes": 4194304,
        "sha256": "<64-char-hex-or-null>"
      },
      "reference": {
        "path": "reference.ccnv",
        "size_bytes": 25165824,
        "sha256": "<64-char-hex-or-null>"
      },
      "cytobands": {
        "path": "bundled:cytoBand_hg38.gz",
        "size_bytes": 32768,
        "sha256": "<64-char-hex-or-null>"
      },
      "genes": {
        "path": "bundled:genes_hg38.tsv.gz",
        "size_bytes": 131072,
        "sha256": "<64-char-hex-or-null>"
      }
    },
    "outputs": {
      "bins_bed": {
        "path": "results/sample_bins.bed.gz",
        "size_bytes": 8388608,
        "sha256": "<64-char-hex-or-null>"
      },
      "segments_bed": {
        "path": "results/sample_segments.bed.gz",
        "size_bytes": 4096,
        "sha256": "<64-char-hex-or-null>"
      },
      "calls_bed": {
        "path": "results/sample_calls.bed.gz",
        "size_bytes": 512,
        "sha256": "<64-char-hex-or-null>"
      },
      "segments_vcf": {
        "path": "results/sample_segments.vcf.gz",
        "size_bytes": 4096,
        "sha256": "<64-char-hex-or-null>"
      },
      "calls_vcf": {
        "path": "results/sample_calls.vcf.gz",
        "size_bytes": 512,
        "sha256": "<64-char-hex-or-null>"
      },
      "plot_html": {
        "path": "results/sample_plot.html",
        "size_bytes": 2097152,
        "sha256": "<64-char-hex-or-null>"
      }
    }
  }
}
```

</details>

```mermaid
flowchart LR
    A["Sample (.bam/.cram/.ccnv) & Reference .ccnv"] --> B["In-Memory Streaming & Prenatal Model Selection"]
    B --> C["Branch Selection & Poisson Covariate Correction"]
    C --> D["Outlier-Resistant HuberRegressor PCA Projection"]
    D --> E["Prototype Graph Within-Sample Normalization & EB Weights"]
    E --> F["Euchromatic Arm Segmentation (PELT + mBIC)"]
    F --> G["Precision-Weighted Z-Scores & Integer CN Calling"]
    G --> H["BED.gz, VCF.gz, QC.json & HTML via ccnv._core"]
```

## Galaxy Tool Suite

An IUC-compatible Galaxy tool suite under `galaxy/` (`galaxy/.shed.yml`, `galaxy/macros.xml`, `galaxy/ccnv_extract.xml`, `galaxy/ccnv_reference.xml`, `galaxy/ccnv_ref_qc.xml`, and `galaxy/ccnv_predict.xml`) wraps every CLI subcommand and flag (including `checksum_param` for `--checksum / --no-checksum`, enabled by default) for Galaxy workflows and ToolShed deployment (`suite_ccnv`).

- **Extensionless `.dat` symlink staging**: Galaxy mounts history datasets with `.dat` paths while `ccnv` inspects file extensions and sidecar indexes, so each wrapper symlinks inputs to canonical names inside the job working directory (`input.bam`/`.bai`, `input.cram`/`.crai`, `reference.fa` plus cached `.fai` when present, `.ccnv` Parquets, `.bw`/`.fa`/`.bed` covariate tracks, and `gzip -t`-detected `cytobands.bed` or `cytobands.bed.gz`). For `ccnv extract` and `ccnv predict`, `--threads` uses `${GALAXY_SLOTS:-1}` when an alignment index is attached and falls back to `CCNV_THREADS=1` when index metadata is absent.
- **Automated `samplesheet.json` generation**: `ccnv_reference.xml` accepts a control `.ccnv` collection (`cohort_collection`), per-sample annotated entries with optional `sex` (`F`/`M`) and `ff` overrides (`cohort_annotated`), or a single germline FASTA (`flat_fasta`), generating a schema-validated `samplesheet.json` inside cohort runs.
- **Galaxy output datatype mapping**: `ccnv_extract.xml`, `ccnv_reference.xml`, `ccnv_ref_qc.xml`, and `ccnv_predict.xml` expose stage-tagged `<prefix>.ccnv.<stage>_qc.json` reports as `format="json"`, and `ccnv_predict.xml` decompresses `<prefix>_bins.bed.gz`, `<prefix>_segments.bed.gz`, and `<prefix>_calls.bed.gz` via `gzip -dc` into plain `format="bed"` datasets for downstream Galaxy tools while emitting `<prefix>_segments.vcf.gz`, `<prefix>_calls.vcf.gz`, and opt-in `<prefix>_bins.vcf.gz` as `format="vcf_bgzip"` and `<prefix>_plot.html` as `format="html"` with conditional `<filter>` guards matching `--vcf`, `--bins-vcf`, and `--plot`.

## Exit Codes

| Exit Code | Meaning |
| --- | --- |
| `0` | Command completed without error (including `ccnv ref-qc` when the reference usability verdict is `WARN` or `FAIL`). |
| `1` | Pipeline domain error (`ExtractError`, `ReferenceError`, `ReferenceQCError`, or `PredictError`), such as missing/incompatible inputs, schema validation failures, or mixed single-end/paired-end cohorts. |
| `2` | Command-line usage or argument validation error (such as missing required options or mutually exclusive `--samplesheet` and `--fasta` flags). |
