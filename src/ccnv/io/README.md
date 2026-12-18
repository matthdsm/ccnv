# `ccnv.io`

## Overview

The `ccnv.io` package manages external format ingestion, genomic track loading, samplesheet validation, and versioned Apache Arrow/Parquet (`3.0.0`) persistence for `ccnv`. It streams single-end and paired-end templates from BAM and CRAM alignments via the compiled Rust `ccnv._core` scanner, extracts GC, mappability, cytoband, and clinical gene tracks from `.gc.ccnv`, FASTA, BigWig, tabular/GTF/GFF3 files, and bundled GRCh38 `cytoBand_hg38.gz` and `genes_hg38.tsv.gz`, validates YAML/JSON root-list samplesheets directly in Python, and reads/writes Zstandard-compressed `.ccnv` Parquet tables and umask-preserving atomic text files.

## Interface

- [`alignments.py:alignment_format`](./alignments.py) & [`validate_alignment_inputs`](./alignments.py): Map `.bam` / `.cram` file suffixes to lowercase `"bam"` or `"cram"` and validate alignment paths and CRAM reference FASTA preconditions.
- [`alignments.py:read_alignment_header`](./alignments.py): Extracts `(contig_names, contig_lengths)` tuples from an alignment header via `ccnv._core`.
- [`alignments.py:scan_alignment_bins`](./alignments.py) (re-exporting `ScanAlignmentResult` from `ccnv.models`): Stream filtered 1D read starts or full paired-end/single-end fragmentomic channels (fragment midpoints, clamped insert lengths, 24-band distributions, strand-aware 5' endpoints, GC fractions, capped primary-template `mapq_sum`, optional 8-channel 5' dinucleotide `motif_groups` controlled via `collect_motifs`, $`5'`$ 4-mer motifs, and 1-bp histograms) across contigs into a typed `ScanAlignmentResult` mapping.
- [`parquet.py:write_sample_parquet`](./parquet.py), [`read_sample_buffers`](./parquet.py), & [`read_pruned_cohort_sample`](./parquet.py): Persist and validate 9-column coordinate-free `SAMPLE_SCHEMA` `.ccnv` Parquet files (`count`, `paired_count`, `frag_len_sum`, `short_frag_count`, `endpoint_count`, `frag_gc_sum`, `frag_bands`, `mapq_sum`, `motif_groups`, plus `ccnv.*` metadata) and decode zero-copy `SampleBuffers` or 9-tuple pruned cohort streams.
- [`parquet.py:write_gc_track_parquet`](./parquet.py) & [`read_gc_track_parquet`](./parquet.py): Persist and validate 3-column coordinate-free `GC_TRACK_SCHEMA` `.gc.ccnv` Parquet files (`gc_bases`, `valid_bases`, `gc_quantile_counts`, plus `ccnv.*` metadata).
- [`parquet.py:write_reference_parquet`](./parquet.py), [`read_reference_parquet`](./parquet.py), [`filter_reference_branches`](./parquet.py), & [`write_text_atomic`](./parquet.py): Persist, validate, and branch-filter 18-column multi-branch `REFERENCE_SCHEMA` `.ccnv` Parquet files (including `ref_mean_mapq`) with per-branch row groups and preserved Arrow schema metadata, plus write UTF-8 text files atomically via sibling temporary files respecting process `umask`.
- [`samplesheet.py:load_samplesheet`](./samplesheet.py): Parses root-list YAML/JSON samplesheets and validates entries (`filepath`, optional `sex` in `{"F", "M"}`, optional non-boolean finite `ff` in `[0.0, 1.0]`).
- [`tracks.py:read_fasta_contigs`](./tracks.py), [`validate_uncompressed_fasta`](./tracks.py), & [`finalize_fasta_contigs`](./tracks.py): Validate uncompressed FASTA inputs and read ordered `dict[str, int]` contig lengths from indexed (`.fai`) or unindexed streaming FASTA files via `ccnv._core` (filtering canonical chromosomes unless `all_contigs=True`).
- [`tracks.py:load_gc_track`](./tracks.py) & [`counts_to_gc_arrays`](./tracks.py): Load per-bin GC proportions, high-N masks, and 200 bp GC quantiles from pre-parsed `.gc.ccnv` Parquet tracks (exact or integer-multiple `reduceat` coarsening) and FASTA (`ccnv._core.scan_fasta_gc_counts`) via the shared `counts_to_gc_arrays` converter, while BigWig (`bigtools`) and tabular BED/bedGraph/TSV tracks return overlap-weighted mean GC and a non-finite mask with `gc_quantiles=None`.
- [`tracks.py:load_mappability_track`](./tracks.py): Loads per-bin mappability scores from BigWig tracks via `bigtools` in `ccnv._core` (validating finite values lie in `[0.0, 1.0]`).
- [`tracks.py:load_cytobands_track`](./tracks.py) & [`load_default_cytobands_track`](./tracks.py): Load UCSC cytoband intervals and Giemsa stain labels from `.txt`/`.bed`/`.tsv` (plain or `.gz`) files or auto-resolve bundled GRCh38 `cytoBand_hg38.gz` (`BUNDLED_HG38_CYTOBANDS_RESOURCE`) when canonical contig lengths match `hg38`.
- [`genes.py:load_genes_track`](./genes.py) & [`load_default_genes_track`](./genes.py): Load gene intervals (`GeneInterval`) from BED4+/TSV or GTF/GFF3 files (plain or `.gz`/`.bgz`) or auto-resolve bundled GRCh38 clinical genes (`genes_hg38.tsv.gz`, `BUNDLED_HG38_GENES_RESOURCE`, tracked by `genes_hg38_provenance.json`) when canonical contig lengths match `hg38`.

## Invariants

- [`alignments.py:validate_alignment_inputs`](./alignments.py) & [`scan_alignment_bins`](./alignments.py): CRAM alignments require an existing reference FASTA file; non-positive `bin_size`, `threads`, or contig lengths and negative `se_fragment_length` raise `AlignmentError`.
- [`parquet.py:read_sample_buffers`](./parquet.py), [`read_gc_track_parquet`](./parquet.py), & [`read_reference_parquet`](./parquet.py): Enforce `SCHEMA_VERSION = "3.0.0"` (`SUPPORTED_SCHEMA_VERSIONS = {"3.0.0"}`) and `0-based-half-open` coordinates.
- [`samplesheet.py:load_samplesheet`](./samplesheet.py): Rejects empty lists, duplicate resolved sample paths, non-existent sample files, and schema violations with `ReferenceError`.
- [`tracks.py:load_gc_track`](./tracks.py) & [`load_mappability_track`](./tracks.py): Finite unmasked track proportions must lie within $`[0.0, 1.0]`$; uncovered GC bins receive `NaN` and uncovered mappability bins default to `0.0` for downstream masking.
- [`tracks.py:load_cytobands_track`](./tracks.py) & [`load_default_cytobands_track`](./tracks.py): Missing, truncated, or deflate-corrupted cytoband files raise `CovariateError`; `load_default_cytobands_track` rejects bare `str`/`bytes` `target_contigs` with `TypeError` and returns `None` unless at least one canonical chromosome matches exact GRCh38 base-pair length with zero conflicting canonical chromosomes.

## Side Effects

- [`parquet.py:write_sample_parquet`](./parquet.py), [`write_gc_track_parquet`](./parquet.py), & [`write_reference_parquet`](./parquet.py): Create parent directories and atomically write Zstandard-compressed Parquet files via sibling temporary files.

## Verification

- Run: `pixi run test`
