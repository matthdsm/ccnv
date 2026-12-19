---
title: Outputs Overview
description: Canonical reference for ccnv Parquet, BED, VCFv4.2, MultiQC-compatible QC JSON, and interactive HTML outputs
---

This section is the single canonical reference for every file produced by `ccnv` across all five pipeline stages (`extract`, `reference`, `ref-gc`, `ref-qc`, and `predict`), including [QC Reports & MultiQC](qc-reports.md) and the [Interactive HTML Genome Viewer](visualization.md).

Commands accept `--prefix` and append canonical suffixes automatically; omit file extensions in `--prefix`.

## Output Files by Stage

| Stage | Artifact | Controlling Flag | Description |
| :--- | :--- | :--- | :--- |
| `extract` | `<prefix>.ccnv` | always | Zstandard-compressed Schema `3.0.0` sample Parquet with 9 binned count, MAPQ, fragmentomic, and 5' motif channels plus header metadata. |
| `extract` | `<prefix>.ccnv.extract_qc.json` | always | MultiQC-compatible stage QC report with read filter counters, fragmentomics, and `"run"` provenance ([QC Reports](qc-reports.md#extract)). |
| `reference` | `<prefix>.ccnv` | always | Zstandard-compressed Schema `3.0.0` reference Parquet with 18-column autosomal-anchored branch models, PCA loadings, reference clusters, and optional prenatal models. |
| `reference` | `<prefix>.ccnv.reference_qc.json` | `--qc-report` (default) | MultiQC-compatible reference audit report with branch verdicts and `"run"` provenance; disable with `--no-qc-report` ([QC Reports](qc-reports.md#reference--ref-qc)). |
| `ref-gc` | `<prefix>.gc.ccnv` | always | Zstandard-compressed Schema `3.0.0` pre-parsed GC track Parquet storing additive per-bin GC, valid-base, and 200 bp quantile counts for fast `--gc` loading. |
| `ref-gc` | `<prefix>.ccnv.ref_gc_qc.json` | always | MultiQC-compatible GC track preparation report with bin counts, mean GC, and `"run"` provenance ([QC Reports](qc-reports.md#ref-gc)). |
| `ref-qc` | `<prefix>.ccnv.ref_qc.json` | always | MultiQC-compatible standalone reference usability audit (`PASS`, `WARN`, `FAIL`) and `"run"` provenance ([QC Reports](qc-reports.md#reference--ref-qc)). |
| `predict` | `<prefix>_bins.bed.gz` (+ `.tbi`/`.csi`) | always | Per-bin normalized $\log_2$ ratios, Z-scores, precision weights, reference counts, mask status, and branch. |
| `predict` | `<prefix>_segments.bed.gz` (+ `.tbi`/`.csi`) | always | Segmented intervals with weighted $\log_2$ ratios, Z-scores, weights, bin counts, calls, and prenatal annotations. |
| `predict` | `<prefix>_calls.bed.gz` (+ `.tbi`/`.csi`) | always | Called `gain` and `loss` segments only (plus prenatal annotations when `--mode prenatal`). |
| `predict` | `<prefix>_segments.vcf.gz` (+ `.tbi`/`.csi`) | `--vcf` (default) | VCFv4.2 structural variant records for all segments; disable with `--no-vcf`. |
| `predict` | `<prefix>_calls.vcf.gz` (+ `.tbi`/`.csi`) | `--vcf` (default) | VCFv4.2 `<DUP>` and `<DEL>` records for called aberrations only; disable with `--no-vcf`. |
| `predict` | `<prefix>_bins.vcf.gz` (+ `.tbi`/`.csi`) | `--bins-vcf` (opt-in) | Per-bin VCFv4.2 records (only emitted when both `--vcf` and `--bins-vcf` are enabled). |
| `predict` | `<prefix>.ccnv.predict_qc.json` | always | MultiQC-compatible prediction QC report covering read accounting, CNV counts, fragmentomics, prenatal diagnostics, and `"run"` provenance ([QC Reports](qc-reports.md#predict)). |
| `predict` | `<prefix>_plot.html` | `--plot` (default) | Self-contained offline Plotly WebGL genome viewer with cytobands, clinical genes, aberrations table, and `<sample>_aberrations.tsv` export; disable with `--no-plot` ([Visualization](visualization.md)). |

## Coordinates, Sorting & Indexing

- **0-Based Half-Open Coordinates**: All internal bins, `.ccnv` Parquet tables, and BED deliverables use 0-based half-open `[start, end)` intervals. VCFv4.2 deliverables use 1-based closed coordinates per the VCFv4.2 specification.
- **Natural Contig Ordering**: Output records in BED, VCF, and HTML reports follow natural contig sort order (`chr1`–`chr22`, `chrX`, `chrY`, or organism-specific header contigs). Sample `.ccnv` Parquet files preserve exact alignment header contig order and partial final bin bounds.
- **Single-Pass BGZF & Automatic `.tbi` / `.csi` Indexing**: BED and VCF files are written in a single streaming pass via the compiled Rust [`ccnv._core`](https://github.com/matthdsm/ccnv/blob/master/crates/ccnv-core/src/bgzf_index.rs) writer (`noodles-bgzf`, `noodles-tabix`, `noodles-csi`). Standard Tabix (`.tbi`) indexes are emitted by default, switching automatically to `.csi` whenever any contig exceeds `512 Mbp` ($2^{29} = 536{,}870{,}912\text{ bp}$).

## Parquet Artifacts (`<prefix>.ccnv`)

Sample, reference, and pre-parsed GC track `.ccnv` files are Zstandard-compressed Apache Arrow Parquet tables adhering to Schema `3.0.0`, validated before computation without persisting internal filesystem paths or clinical patient identifiers.

### Sample Parquet (`extract`)

Sample tables store 9 coordinate-free per-bin columns; bin intervals `[start, end)` are reconstructed deterministically from `ccnv.contig_order`, `ccnv.contig_lengths`, and `ccnv.bin_size` metadata.

| Column | Arrow Type | Description |
| :--- | :--- | :--- |
| `count` | `uint32` | Total retained reads (or paired-end fragment midpoints) in the bin. |
| `paired_count` | `uint32` | Proper paired-end fragments with `TLEN` in $[30, 600]\text{ bp}$ contributing to fragmentomic sums. |
| `frag_len_sum` | `uint64` | Sum of fragment insert lengths (bp) across paired fragments in the bin. |
| `short_frag_count` | `uint32` | Paired fragments with insert length in $[80, 150]\text{ bp}$. |
| `endpoint_count` | `uint32` | Strand-aware 5' cleavage endpoint count falling inside the bin (covering both mates of kept proper pairs as well as single-end reads). |
| `frag_gc_sum` | `float32` | Sum of read GC fractions across all retained reads in the bin (paired primary templates and single-end reads). |
| `frag_bands` | `fixed_size_list<uint32, 24>` (nullable) | Counts across 24 fixed-edge variable-width (`20 bp`, `10 bp`, `50 bp`, `201 bp`) fragment length bands (null on single-end libraries). |
| `mapq_sum` | `uint32` | Sum of normalized primary-template mapping qualities (`MAPQ == 255` mapped to `60`, else capped at `60`) for continuous MAPQ precision weighting. |
| `motif_groups` | `fixed_size_list<uint32, 8>` (nullable) | Per-bin 8-channel 5' dinucleotide cleavage counts (`CC**`, `CA**`, `CT**`, `CG**`, `AA**/AT**`, `AC**/AG**`, `G***`, `T***`) recorded at exact 5' cleavage bins on both paired-end and single-end reads. |

JSON-encoded Parquet schema metadata records `ccnv.artifact_kind` (`"sample"`), `ccnv.schema_version` (schema version `3.0.0`), `ccnv.coordinate_system`, `ccnv.contig_order`, `ccnv.contig_lengths`, `ccnv.bin_size`, `ccnv.filters`, `ccnv.qc` (target-contig effective read accounting), and `ccnv.fragmentomics` (insert-size landmarks, 571-bin `[30, 600] bp` fragment length histograms yielding zero-storage `(380, 600] bp` `ultra_hmw_fraction`, and 256-element 5' 4-mer end-motif counts; dropped only after non-nested in-memory rebinning).

### Reference Parquet (`reference`)

Reference tables store 18 columns partitioned by `branch` (`autosomal`, `female_sex`, and `male_sex` in `--mode germline`; `autosomal`, optional `female_sex`, `prenatal_autosomal` at default `100 kb`, and `prenatal_ffy` at default `5 kb` `chrY`—omitting `male_sex`—in `--mode prenatal`). Top-level JSON-encoded Parquet schema metadata records `ccnv.artifact_kind` (`"reference"`), `ccnv.schema_version`, `ccnv.coordinate_system`, and `ccnv.contig_lengths`, alongside model hyperparameters in `ccnv.model` (including optional anonymous `cohort_qc` screening summaries, per-branch arm systematic variance `branch_sys_var_log2`, and pre-PCA and pre-EB repeat auto-mask tallies `repeat_mask_summary`) and prenatal model hyperparameters under `ccnv.prenatal` metadata (35-feature `ff_frag_*`, `ffa_oof_r2`, linear Gaussian OOF forward calibrations `ffa_cal_intercept`/`ffa_cal_slope`/`ffa_cal_sigma` and `ff_size_cal_intercept`/`ff_size_cal_slope`/`ff_size_cal_sigma`, `sca_corr_4x4`, `alpha_dm_frag`, `alpha_dm_motif`, `p_fetal_motif_8`, `p_maternal_motif_8`).

| Column | Arrow Type | Description |
| :--- | :--- | :--- |
| `branch` | `dictionary<values=string, indices=int8>` (non-nullable) | Model branch name (`autosomal`, `female_sex`, germline `male_sex`, `prenatal_autosomal`, `prenatal_ffy`). |
| `contig` | `dictionary<values=string, indices=int16>` (non-nullable) | Contig name matching the alignment/FASTA header. |
| `start`, `end` | `uint32` | 0-based half-open bin interval `[start, end)`. |
| `masked` | `bool` | Whether the bin is excluded due to high `N` content, low mappability, coverage filters, `PAR1`/`PAR2`/`XTR` masking on `male_sex`, pre-PCA/pre-EB repeat auto-masking, or prenatal branch usability filtering (`prenatal_autosomal` finite-ratio and `prenatal_ffy` clean-MSY masks). |
| `gc`, `mappability` | `float32` | Reference GC fraction and mean mappability score for the bin (`-1.0` sentinel when missing or non-finite). |
| `gc_quantiles` | `fixed_size_list<float32, 8>` (nullable) | 8-quantile `200 bp` sub-bin GC profile for coarse-grid Poisson bias correction. |
| `ref_frag_len`, `ref_ep_rate` | `float32` | Cohort reference mean fragment length and endpoint rate covariates (`-1.0` sentinel when missing or non-finite). |
| `pca_mean`, `pca_loadings` | `float32`, `fixed_size_list<float32, pca_rank>` (nullable when `pca_rank == 0`) | Cohort variance-whitened PCA baseline mean and SVHT principal component loadings (cross-projected onto autosomal scores for `female_sex`/`male_sex`). |
| `proto_ids`, `proto_weights` | `fixed_size_list<uint16, 4>`, `fixed_size_list<float16, 4>` | $k=4$ nearest off-chromosome reference cluster indices (indexing `autosomal` clusters on `female_sex`/`male_sex`) and normalized inverse-distance weights. |
| `mean_distance` | `float32` | Mean weighted distance to assigned reference clusters (used by `ref-qc` and prediction-time prototype-distance tail variance inflation). |
| `null_mean`, `bio_dispersion` | `float32` | Empirical Bayes ([`squeeze_var`](https://github.com/matthdsm/ccnv/blob/master/src/ccnv/stats/neighbors.py)) null log-ratio offset and depth-decomposed biological dispersion. |
| `ref_mean_mapq` | `float32` | Post-QC cohort-pooled mean capped MAPQ (`-1.0` sentinel on masked bins, flat FASTA references, zero-MAPQ inputs, and prenatal summary branches). |

### GC Track Parquet (`ref-gc`)

Pre-parsed GC tracks (`<prefix>.gc.ccnv`) store 3 coordinate-free per-bin additive count columns on an implicit grid reconstructed from `ccnv.contig_order`, `ccnv.contig_lengths`, and `ccnv.bin_size` metadata (`ccnv.artifact_kind = "gc_track"`). Because counts are additive, a single track loads directly at its base resolution (matching direct FASTA scanning bit-for-bit) or coarsens via `reduceat` to any integer-multiple bin size with exact mean GC and N-mask without re-reading the FASTA (coarsened 200 bp quantile histograms aggregate bin-local windows and omit windows crossing interior source-bin boundaries; generate a track at the target `--bin-size` if exact coarse-grid cross-boundary quantiles are required).

| Column | Arrow Type | Description |
| :--- | :--- | :--- |
| `gc_bases` | `uint32` | Number of `G` and `C` bases in the bin. |
| `valid_bases` | `uint32` | Number of unambiguous (`A`, `C`, `G`, `T`, `U`) bases in the bin (determines high-`N` masking where `N` fraction $\gt 0.5$). |
| `gc_quantile_counts` | `fixed_size_list<uint32, 8>` | Counts of valid `200 bp` sliding windows falling in each of the 8 GC quantile bands. |

## BED Deliverables (`predict`)

All BED outputs are bgzipped, tab-delimited, 0-based half-open, and indexed with `.tbi` or `.csi`. In `--mode prenatal`, male-fetus (`fetal_sex == "M"`) `5 kb` clean MSY `chrY` records from `prenatal_ffy` are included alongside autosomal and `chrX` records, and omitted when `fetal_sex == "F"`.

### `<prefix>_bins.bed.gz`

| Column | Description |
| :--- | :--- |
| `#contig`, `start`, `end` | 0-based half-open bin coordinates. |
| `id` | Stable bin identifier. |
| `ratio` | Within-sample normalized $\log_2$ copy-number ratio. |
| `zscore` | Per-bin standardized Z-score. |
| `weight` | Depth-decomposed Empirical Bayes inverse-variance precision weight. |
| `reference_size` | Number of off-chromosome reference bins (across matched reference clusters) used to normalize the bin. |
| `masked` | Boolean mask flag (`true` / `false`). |
| `branch` | Reference branch applied to the bin (`autosomal`, `female_sex`, `male_sex`, or `prenatal_ffy`). |

### `<prefix>_segments.bed.gz` & `<prefix>_calls.bed.gz`

| Column | Files | Description |
| :--- | :--- | :--- |
| `#contig`, `start`, `end` | `_segments`, `_calls` | 0-based half-open segment coordinates (never bridging gaps $\gt$ `--max-blacklist-gap`). |
| `ratio` | `_segments`, `_calls` | Precision-weighted mean segment $\log_2$ ratio. |
| `zscore` | `_segments`, `_calls` | Autocorrelation-adjusted multi-scale BLUE segment Z-score. |
| `weight`, `bin_count` | `_segments` | Sum of bin precision weights and unmasked bin count in the segment. |
| `call` / `type` | `_segments` (`call`), `_calls` (`type`) | Segment event call (`gain`, `loss`, or empty string `""` for neutral segments in `_segments`; `gain` or `loss` only in `_calls`). |
| `expected_ratio`, `implied_ff` | prenatal only | Expected fetal $\log_2$ ratio shift at `active_ff` and implied fetal fraction for the segment. |
| `discordant`, `discordance_reason` | prenatal only | Boolean discordance flag and trigger (`SCA_DISCORDANT`, `SUB_FETAL_RATIO`, or `SUPER_FETAL_RATIO`). |
| `frag_short_ratio`, `frag_llr_size` | prenatal only | Segment short-fragment ratio ($[30, 150)\text{ bp}$, i.e., $\lt 150\text{ bp}$; empty when 24-band profiles are unavailable) and autosomal-anchored 24-band fetal-vs-maternal DM log-Bayes factor (empty on `chrY` or when 24-band profiles are unavailable). |
| `origin_call` | prenatal only | 5-state biological origin (`FETAL_CONSTITUTIONAL`, `PLACENTAL_MOSAIC`, `MATERNAL_UNINHERITED`, `MATERNAL_AND_FETAL_INHERITED`, `MATERNAL_MOSAIC`, or `INDETERMINATE`). |
| `mosaic_fraction`, `mosaic_ci_low`, `mosaic_ci_high` | `_segments`, `_calls` (germline & prenatal) | Posterior mean mosaic cell fraction and 95% credible interval bounds (4 decimal places when mosaic, empty otherwise; `11`/`10` columns in germline and `18`/`17` columns in prenatal `_segments`/`_calls`). |
| `iscn` | `_calls` | Trailing ISCN 2020/2024 copy-number notation (e.g., `seq[GRCh38] 17p12p11.2(14000001_17000000)x3`, mosaic `x3[0.35]`, or non-integer `x2~3`/`x1~2`; empty when no cytobands match). |

## VCFv4.2 Deliverables (`predict`)

Generated by default (`--vcf`; disable with `--no-vcf`). `_segments.vcf.gz` contains all segments, `_calls.vcf.gz` contains called gains (`<DUP>`) and losses (`<DEL>`) only, and opt-in `_bins.vcf.gz` (`--bins-vcf`) emits per-bin `<CNV>` records.

| Field / Header | Scope | Type | Description |
| :--- | :--- | :--- | :--- |
| `ALT` (`<DUP>`, `<DEL>`, `<CNV>`) | `_bins` (`<CNV>`), `_calls` (`<DUP>`, `<DEL>`), `_segments` (all three) | Symbolic ALT | Duplication (`gain`), deletion (`loss`), or neutral/bin copy-number record. |
| `FILTER` (`PASS`, `.`, `MASKED`) | all VCFs | Filter | `PASS` for unmasked bins and called segments; `.` for neutral segments in `_segments.vcf.gz`; `MASKED` for masked bins in `_bins.vcf.gz`. |
| `INFO/END`, `INFO/SVTYPE` | all VCFs | `Integer`, `String` | 1-based inclusive end coordinate and structural variant type (`DUP`, `DEL`, `CNV`). |
| `INFO/BRANCH` | `_bins` | `String` | Model branch assigned to the bin. |
| `INFO/IMPRECISE` | `_segments`, `_calls` | `Flag` | Marks bin-resolution imprecise CNV breakpoints. |
| `INFO/MOSAIC_FRAC`, `INFO/MOSAIC_CI` | `_segments`, `_calls` (germline & prenatal) | `Float` (`1`, `2`) | Posterior mean mosaic fraction (4 decimals) and 95% credible interval `[low, high]` (`Number=2`, emitted when finite). |
| `INFO/ISCN` | `_calls` | `String` | ISCN 2020/2024 copy-number notation when cytobands match (spaces percent-encoded as `%20` per VCFv4.2). |
| `FORMAT/LOG2R`, `FORMAT/ZSCORE`, `FORMAT/WEIGHT` | all VCFs | `Float` | Normalized $\log_2$ ratio, Z-score, and precision weight. |
| `FORMAT/REF_SIZE` | `_bins` | `Integer` | Number of within-sample reference bins used to normalize the bin. |
| `FORMAT/BINS` | `_segments`, `_calls` | `Integer` | Number of unmasked bins spanning the segment. |
| `##fetalSex`, `##fetalFraction`, `##scaCall` | prenatal `_segments`, `_calls` | Header meta | Sample-level inferred fetal sex, `active_ff`, and SCA classification. |
| `INFO/DISCORDANT`, `INFO/DISC_REASON` | prenatal `_segments`, `_calls` | `Flag`, `String` | Prenatal dosage discordance flag and reason code. |
| `INFO/FRAG_SHORT_R`, `INFO/FRAG_LLR` | prenatal `_segments`, `_calls` | `Float` | Segment short-fragment fraction (omitted when 24-band profiles are unavailable) and autosomal-anchored 24-band fetal-vs-maternal DM log-Bayes factor (omitted on `chrY` or when unavailable). |
| `INFO/ORIGIN` | prenatal `_segments`, `_calls` | `String` | 5-state biological origin classification (`FETAL_CONSTITUTIONAL`, `PLACENTAL_MOSAIC`, `MATERNAL_UNINHERITED`, `MATERNAL_AND_FETAL_INHERITED`, `MATERNAL_MOSAIC`, or `INDETERMINATE`). |
| `FORMAT/EXP_LOG2R`, `FORMAT/IMPLIED_FF` | prenatal `_segments`, `_calls` | `Float` | Expected fetal $\log_2$ ratio and implied fetal fraction. |

## Related Output Guides

- [QC Reports & MultiQC](qc-reports.md): MultiQC-compatible stage QC JSON schemas, verdict rules, and SHA-256 `"run"` provenance.
- [Visualization](visualization.md): Self-contained offline HTML genome viewer (`<prefix>_plot.html`), interactive controls, `<sample>_aberrations.tsv` export, color legends, and bundled GRCh38 gene track provenance.
