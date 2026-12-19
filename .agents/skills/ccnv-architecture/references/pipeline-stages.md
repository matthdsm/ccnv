# ccnv Pipeline Stages Specification

Detailed behavior for all five `ccnv` stages (germline and shared core). For `--mode prenatal` extensions, see **ccnv-prenatal**.

## 1. Extract

- Stream BAM/CRAM once per contig via Rust `ccnv._core` scanner (`noodles-bam`, `noodles-cram`).
- Filter reads; bin paired-end proper pairs by fragment midpoint (`TLEN > 0`) or single-end reads by 0-based `reference_start`.
- Write canonical Schema `3.0.0` sample Parquet + deterministic QC metadata + `<prefix>.ccnv.extract_qc.json`.
- Populate 9 coordinate-free per-bin columns: `count`, `paired_count`, `frag_len_sum`, `short_frag_count` ($`[80, 150]\text{ bp}`$), `endpoint_count`, `frag_gc_sum`, 24 fixed-edge piecewise-uniform fragment length bands `frag_bands`, capped primary-template MAPQ sum `mapq_sum` (`MAPQ=255 -> 60`, capped at `60`), and 8-channel 5' dinucleotide cleavage `motif_groups` (both mates + single-end reads at exact 5' cleavage bins, controlled via `collect_motifs`).
- Metadata `ccnv.fragmentomics`: size landmarks, `ultra_hmw_fraction` over `(380, 600] bp` gating `WARN_HIGH_LEUKOCYTE_DNA` at `> 0.03`, 571-bin length histograms, and 256-element 5' 4-mer motif counts.
- Canonical chromosomes only (numbered autosomes >= 1 plus X and Y, in UCSC or plain spelling) unless `--all-contigs`; skip mitochondrial, ALT, decoy, random, unplaced, and EBV contigs.
- `-t/--threads`: CPU budget for parallel tile streaming/decompression. Single-threaded streams sequentially without index; multi-threaded partitions contigs into 50 Mb tiles via `.bai`/`.csi`/`.crai` indexes.
- Output follows header order. Sample QC tracks effective reads examined, kept, and filtered strictly on binned target contigs.

## 2. Ref-GC

- Pre-parse uncompressed reference FASTA once via `ccnv._core.scan_fasta_gc_counts` (`.fai`-indexed contigs parallel across `-t/--threads` via `rayon`) or `ccnv._core.scan_fasta_gc_unindexed` (unindexed sequential scan without `.fai`).
- Write compact Schema `3.0.0` zstd Parquet GC track (`<prefix>.gc.ccnv`, `ArtifactKind.GC_TRACK`) storing coordinate-free additive per-bin counts (`gc_bases`, `valid_bases`, `gc_quantile_counts[8]`) + `<prefix>.ccnv.ref_gc_qc.json`.
- Canonical chromosomes only unless `--all-contigs`.
- Passing `.gc.ccnv` to `--gc` in `reference` or `predict` shares the exact `tracks.counts_to_gc_arrays` converter with direct FASTA scanning; supports exact bin-size loads and integer-multiple coarsening (`target_bin_size % track.bin_size == 0`) via `np.add.reduceat`.

## 3. Reference

- Ingest cohort via root-list YAML/JSON samplesheet (`-s/--samplesheet`) or build a flat uniform-depth model from reference FASTA (`--fasta`).
- Validate sample layouts (reject mixed paired-end/single-end cohorts).
- Rebin sample buffers to target bin size (cohort native size by default, or 5000 bp for `--fasta`) when contig lengths match: vectorized NumPy `reduceat` fast-path preserving all channels on integer-multiple coarsening, or cumulative knot interpolation preserving `count` + `mapq_sum` while zeroing fragmentomic channels and dropping `ccnv.fragmentomics` on non-nested grids.
- Run pre-reference 4-check cohort anomaly screening (`cohort_qc.screen_cohort_samples`):
  1. low-depth/empty-autosome
  2. GC-detrended autosomal imbalance
  3. unified sex quarantine
  4. streaming adjacent-bin dispersion noise
  - Controlled via `--cohort-qc-action exclude|warn|fail` (default `exclude`); writes anonymous `ccnv.model.cohort_qc` summary in Parquet + basename details in `reference_qc.json`.
- Normalize depth via DESeq2 median-of-ratios size factors over 1 Mb super-blocks.
- Optionally load GC (`--gc`) + mappability BigWig (`--mappability`) via `noodles`/`bigtools` to mask low-mappability/high-N bins (`--min-mappability`, default `0.5`) and remove per-sample multiplicative GC/mappability/fragmentomic bias via zero-inclusive `PoissonRegressor` (200 bp GC quantiles on grids $`\ge 25{,}000\text{ bp}`$, else quantile B-splines).
- Run pre-PCA extreme repeat masking (`mad_mult = 8.0`, `phi_floor = 0.05` $`\log_2^2`$), then fit deterministic PCA with Gavish-Donoho SVHT rank selection on variance-whitened residuals.
- Build global signal-space Prototype Graph ($`M \le 2{,}048`$) querying $`k=4`$ nearest prototypes with soft inverse-distance weights + LOCO donor evaluation.
- Run 3-step `calibrate_prototype_dispersion`:
  1. 1%-trimmed pre-EB repeat auto-masking at `phi_floor = 0.01` $`\log_2^2`$ (summed with pre-PCA masked bins in `repeat_mask_summary`)
  2. Smyth EB `squeeze_var` `bio_dispersion`
  3. 16 Mb arm-scale systematic variance `branch_sys_var_log2`
- Anchor `female_sex` and germline `male_sex` (`PAR1`/`PAR2`/`XTR` masked on human-scale `male_sex`, female-ceiling germline `sex_cutoff`; `male_sex` omitted in `--mode prenatal`) to diploid `autosomal` GLM/PCA/prototypes via `cnv_branches.fit_cnv_branches`.
- Populate cohort `ref_mean_mapq` and write Schema `3.0.0` reference Parquet + `<prefix>.ccnv.reference_qc.json` (skipped on `--no-qc-report`).
- Supports `--mode germline | prenatal` (default `germline`).

## 4. Ref-QC

- Audit reference Parquet: evaluate anchored `female_sex` and germline `male_sex` prototype donors against `autosomal`, audit `branch_sys_var_log2` thresholds, and serialize `branch_sys_var_log2` and `repeat_mask_summary` (plus prenatal fields; see **ccnv-prenatal**).
- Emit `<prefix>.ccnv.ref_qc.json` + stderr usability verdict (`PASS`, `WARN`, `FAIL`).

## 5. Predict

- Project and normalize sample from `.bam` or `.cram` (with `--fasta` for `.cram`; collecting bands and motifs in prenatal mode), or `.ccnv` Parquet (stream alignments directly or rebin counts in memory to reference coordinates).
- Scale depth via 1 Mb super-blocks; apply stored or overridden (`--gc`, `--mappability`, `--min-mappability`) GC/mappability/fragmentomic normalization before robust `HuberRegressor` PCA projection.
- Normalize `autosomal` first to produce compact `AutosomalAnchorState` for $`O(U_{\text{sex}})`$ anchored `female_sex`/`male_sex` projection.
- Apply continuous MAPQ precision weights $`w_{\text{mapq},i} \in [0.0625, 1.0]`$.
- Apply prototype-distance tail variance inflation (`compute_prototype_distance_variance_inflation`): biological-only beyond `median + 3 MAD` on empirical cohorts; pre-`zscore` total variance on flat FASTA.
- Synthesize depth-decomposed EB inverse-variance precision weights.
- Pre-split contigs at masked gaps $`\gt 2\text{ Mb}`$ into euchromatic arm blocks.
- Segment via compiled Rust PELT `ccnv._core.pelt_weighted_l2` with variance-inflated additive BIC penalty.
- Score via multi-scale BLUE Z-scores incorporating `branch_sys_var_log2` (no `q <= 0.05` call gating).
- **Constitutional integer CNV calls**: $`CN \in \lbrace 0, 1, 2, 3, 4+ \rbrace`$ (haploid `0, 2, 3, 4+` on `male_sex`/`chrY`).
- **Germline continuous mosaic calls** (default-on): `--mosaic/--no-mosaic`, `--min-mosaic-fraction 0.15`, `copy_number = None` with `mosaic_fraction` + 95% `mosaic_ci`, decoupling genome-wide discovery multiplicity $`-\ln(\max(U / \max(n_u, 1), 1))`$ from within-locus `bf >= m_bf` arbitration (retaining the 20:1 integer prior).
- **Outputs**:
  - Single-pass bgzipped/indexed bin/segment/call BED (always written, no toggle flag; 4-decimal `mosaic_fraction`/`mosaic_ci_low`/`mosaic_ci_high` across germline + prenatal, trailing ISCN 2020/2024 notation in `_calls.bed.gz`).
  - Default-on VCFv4.2 (`--vcf/--no-vcf` writing `_segments.vcf.gz` and `_calls.vcf.gz` with `INFO/MOSAIC_FRAC` and `INFO/MOSAIC_CI`, plus `INFO/ISCN` in `_calls.vcf.gz`; opt-in `--bins-vcf`).
  - Self-contained offline Plotly HTML (`_plot.html`, controlled by `--plot/--no-plot`, bundled `plotly-gl2d-2.35.2.min.js.gz`), bundled GRCh38 cytobands auto-loaded when canonical lengths match `hg38` or via `--cytobands` even under `--no-plot` (for ISCN notation), bundled GRCh38 ClinGen + GenCC genes auto-loaded on `hg38` or via `--genes` only when `--plot` is enabled (skipped under `--no-plot`), synced collapsible aberrations table with mosaic CN formatting, ISCN, and `<sample>_aberrations.tsv` export.
  - Prediction QC (`<prefix>.ccnv.predict_qc.json`, including `cnv_summary.mosaic_calls`).
- Supports `--mode germline | prenatal` (default `germline`) with strict symmetric `mode == ref_meta.mode` validation + opt-in `--twins` (see **ccnv-prenatal**).
