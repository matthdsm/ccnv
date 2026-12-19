# ccnv Module Structure and Storage Contracts

## Module Structure

- `src/ccnv/cli.py`: `ccnv` Typer CLI + subcommands (`extract`, `reference`, `ref-gc`, `ref-qc`, `predict`).
- `src/ccnv/extract.py`: Extract orchestrator, parallel tile streaming via `ccnv._core`, effective read stats.
- `src/ccnv/reference.py`: Cohort + flat FASTA reference orchestrator (germline + prenatal).
- `src/ccnv/ref_gc.py`: Reference FASTA pre-parser into reusable Schema `3.0.0` GC track Parquet (`<prefix>.gc.ccnv`) + QC JSON.
- `src/ccnv/ref_qc.py`: Reference Parquet auditor + usability verdicts.
- `src/ccnv/predict.py`: Single-sample prediction, autosomal-anchored prototype normalization, Rust PELT segmentation, BLUE scoring, integer + continuous mosaic Bayes calling, reporting.
- `src/ccnv/models/`: Domain types, dataclasses, sample/branch array buffers, schemas, configs, metadata serializers, prenatal metadata codecs, exceptions (`domain`, `buffers`, `config`, `results`, `schemas`, `metadata`, `prenatal_meta`, `validation`, `exceptions`).
- `src/ccnv/io/`: I/O for alignments, external tracks (GC, mappability, cytobands, clinical genes; bundled GRCh38 `cytoBand_hg38.gz`, `genes_hg38.tsv.gz`, `genes_hg38_provenance.json`), samplesheets, versioned Parquet (`alignments`, `tracks`, `genes`, `samplesheet`, `parquet`).
- `src/ccnv/stats/`: Pure math/ML kernels: Gavish-Donoho SVHT + cross-projected PCA, Prototype Graph, Smyth Empirical Bayes variance shrinkage, gonosome anchoring + repeat masking + arm variance (`gonosome`), continuous mosaic NB Bayes factors + GL16 quadrature (`mosaic`), 1 Mb/10 Mb super-block scaling, weighted segmentation costs + multi-scale BLUE scoring + dyadic kappas, Poisson/B-spline regression, prenatal estimators + Cholesky-whitenable 4D SCA/twin rays (`prenatal_math`, `prenatal_sca`), fragmentomics (`pca`, `neighbors`, `gonosome`, `mosaic`, `segmentation`, `superblocks`, `regression`, `prenatal_math`, `prenatal_sca`, `fragmentomics`).
- `src/ccnv/features/`: In-memory transforms, binning, rebinning, cohort alignment/subsetting, prenatal Fisher/DM streaming (`cohort_prenatal`), pre-reference cohort anomaly screening, autosomal-anchored CNV branch fitting (`cnv_branches`), 1 Mb DESeq2 depth scaling, Poisson covariate correction, prenatal ref/inference/origin, sex inference + PAR/XTR masking, fragmentomics (`binning`, `rebinning`, `cohort`, `cohort_prenatal`, `cohort_qc`, `cnv_branches`, `covariates`, `normalization`, `sex`, `prenatal`, `prenatal_chrx`, `prenatal_grid`, `prenatal_origin`, `_prenatal_lod`, `_prenatal_origin_dm`, `prenatal_train`, `fragmentomics`).
- `src/ccnv/qc/`: QC metrics, SHA-256 provenance fingerprinting, verification, JSON serialization for samples/references/predictions (`sample`, `reference`, `predict`).
- `src/ccnv/report/`: Genomic outputs: bgzipped/tabix BED, VCFv4.2, ISCN 2020/2024 notation, offline Plotly HTML viewer (`bed`, `vcf`, `iscn`, `html`, `_common`, `plotly-gl2d-2.35.2.min.js.gz`, `templates/genome_plot.html.j2`, `templates/genome_plot.css`, `templates/gene_track.js`, `templates/aberrations_table.js`, `templates/viewport_controls.js`, `templates/genome_plot_viewer.js`).
- `crates/ccnv-core/`: Rust extension (`ccnv._core`) wrapping `noodles` + `bigtools` for BAM/CRAM streaming (symmetric 5' cleavage/8-group dinucleotide motifs in `alignments/motif.rs`, capped `mapq_sum`), FASTA GC quantile scanning, BigWig overlap aggregation, single-pass BGZF/tabix/CSI writing, weighted L2 PELT (`pelt_weighted_l2`).

## Storage and Coordinate Contracts

- **Schema `3.0.0`** (clean break from `2.0.0`); all internal + BED coordinates are 0-based half-open.
- **Sample rows (9 coordinate-free per-bin columns)**: `count`, `paired_count`, `frag_len_sum`, `short_frag_count`, `endpoint_count`, `frag_gc_sum`, `frag_bands`, `mapq_sum`, `motif_groups`. Coordinates are reconstructed from `ccnv.contig_order`, `ccnv.contig_lengths`, and `ccnv.bin_size`. Metadata contains `ccnv.qc` (effective read metrics on target contigs) and `ccnv.fragmentomics` (with zero-storage `ultra_hmw_fraction`, dropped only after non-nested in-memory rebinning).
- **GC track rows (`<prefix>.gc.ccnv`, `ArtifactKind.GC_TRACK`, 3 coordinate-free additive count columns)**: `gc_bases`, `valid_bases`, `gc_quantile_counts[8]` on implicit grid from `ccnv.contig_order`, `ccnv.contig_lengths`, and `ccnv.bin_size`.
- **Reference rows (18 columns)**: `branch`, `contig`, `start`, `end`, `masked`, `gc`, `mappability`, `gc_quantiles`, `ref_frag_len`, `ref_ep_rate`, `pca_mean`, `pca_loadings`, `proto_ids`, `proto_weights`, `mean_distance`, `null_mean`, `bio_dispersion`, `ref_mean_mapq`.
- **Reference branches**: CNV (`autosomal`, `female_sex`, germline `male_sex` with sex `proto_ids` indexing `autosomal` prototypes; `male_sex` omitted in `--mode prenatal`) + prenatal (`prenatal_autosomal` 100 kb, `prenatal_ffy` 5 kb `chrY`).
- **Reference metadata scalars**: `branch_sys_var_log2` and `repeat_mask_summary` in `ccnv.model`; prenatal hyperparameters (`ffa_oof_r2`, `ffa_cal_*`, `ff_size_cal_*`, `sca_corr_4x4`, `alpha_dm_frag`, `alpha_dm_motif`, `p_fetal_motif_8`, `p_maternal_motif_8`, 35-feature `ff_frag_*`) in `ccnv.prenatal`.
- **Contig authority**: alignment-header contig names, order, lengths, and partial final bins are authoritative. Readers reject incompatible versions, layouts, and bounds.
