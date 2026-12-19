---
title: Architecture & Call Graphs
description: Module dependency tiers and stage-level AST call-graph DAGs
---

The `ccnv` codebase forms a strict directed acyclic graph (DAG) across package tiers, CLI entry points, stage orchestrators, statistical kernels, I/O readers/writers, and the compiled Rust ([`ccnv._core`](https://github.com/matthdsm/ccnv/blob/master/crates/ccnv-core/src/lib.rs)) extension. For per-module class, function, and type signatures extracted statically from [`src/ccnv`](https://github.com/matthdsm/ccnv/tree/master/src/ccnv), see [API Reference](/ccnv/api/ccnv/); for stage descriptions, CLI flags, and derivations, see [Pipeline Architecture](pipeline.md), [CLI Reference](cli.md), and [Mathematical Methodology](methodology.md).

:::note
Top-level aliases ([`ccnv.run_extract`](https://github.com/matthdsm/ccnv/blob/master/src/ccnv/__init__.py), [`ccnv.run_reference`](https://github.com/matthdsm/ccnv/blob/master/src/ccnv/__init__.py), [`ccnv.run_reference_gc`](https://github.com/matthdsm/ccnv/blob/master/src/ccnv/__init__.py), [`ccnv.run_reference_qc`](https://github.com/matthdsm/ccnv/blob/master/src/ccnv/__init__.py), [`ccnv.run_predict`](https://github.com/matthdsm/ccnv/blob/master/src/ccnv/__init__.py)) are loaded lazily via [`__getattr__`](https://github.com/matthdsm/ccnv/blob/master/src/ccnv/__init__.py) so CLI startup and lightweight metadata checks avoid importing NumPy, SciPy, scikit-learn, and PyArrow until an execution stage begins. All five Mermaid diagrams below are contract-tested against the live [`src/ccnv`](https://github.com/matthdsm/ccnv/tree/master/src/ccnv) AST ([`tests/test_api_docs_contracts.py`](https://github.com/matthdsm/ccnv/blob/master/tests/test_api_docs_contracts.py)).
:::

## 1. Architecture & Call-Graph DAGs

The `ccnv` codebase forms a strict directed acyclic graph (DAG) with zero top-level circular imports across package layers and pipeline stages (only a function-scoped `from ccnv import __version__` lookup inside [`src/ccnv/qc/sample.py`](https://github.com/matthdsm/ccnv/blob/master/src/ccnv/qc/sample.py) reads package metadata lazily). The five diagrams below trace primary package flow edges (omitting shared/transitive utility edges to `ccnv.models`, `ccnv.io`, `ccnv._core`, and `ccnv.qc` from `ccnv.cli` in Section 1.1) down to stage-specific function call graphs.

### 1.1 Package & Module Tier DAG

```mermaid
flowchart TB
    CLI["ccnv.cli (Typer commands)"] --> ORCH["Stage Orchestrators (extract, reference, ref_gc, ref_qc, predict)"]
    PKG["ccnv.__init__ (lazy aliases)"] --> ORCH
    ORCH --> FEAT["ccnv.features (binning, rebinning, covariates, cohort, cohort_prenatal, cohort_qc, cnv_branches, normalization, sex, prenatal, prenatal_chrx, prenatal_grid, prenatal_origin, _prenatal_lod, _prenatal_origin_dm, prenatal_train, fragmentomics)"]
    ORCH --> STATS
    ORCH --> QC["ccnv.qc (sample, reference, predict)"]
    ORCH --> REP["ccnv.report (bed, vcf, iscn, html, _common)"]
    FEAT --> STATS["ccnv.stats (superblocks, regression, pca, neighbors, gonosome, mosaic, segmentation, prenatal_math, prenatal_sca, fragmentomics)"]
    FEAT --> IO["ccnv.io (alignments, tracks, genes, samplesheet, parquet)"]
    QC --> STATS
    QC --> IO
    QC --> MOD["ccnv.models (config, domain, buffers, metadata, prenatal_meta, results, schemas, validation, exceptions)"]
    QC --> CORE
    REP --> IO
    REP --> MOD
    REP --> CORE
    STATS --> MOD
    STATS --> CORE
    IO --> CORE["ccnv._core (Rust PyO3: noodles + bigtools)"]
    IO --> MOD
```

### 1.2 End-to-End Pipeline Call DAG

```mermaid
flowchart LR
    subgraph CLI["CLI Entry Points"]
        C_EXT["cli.extract"]
        C_REF["cli.reference"]
        C_RGC["cli.ref_gc"]
        C_RQC["cli.ref_qc"]
        C_PRD["cli.predict"]
    end
    subgraph ORCH["Pipeline Orchestrators"]
        O_EXT["extract.run"]
        O_REF["reference.run"]
        O_RGC["ref_gc.run_reference_gc"]
        O_RQC["ref_qc.run_reference_qc"]
        O_PRD["predict.run"]
    end
    subgraph EXT_IO["Extract & Schema"]
        EX_TBL["extract.extract_sample_table"]
        PQ_WS["parquet.write_sample_parquet"]
        GC_TBL["ref_gc.build_gc_track_table"]
        PQ_WG["parquet.write_gc_track_parquet"]
    end
    subgraph REF_BLD["Reference Fitting"]
        RF_BLD["reference.build_reference_table"]
        PQ_WR["parquet.write_reference_parquet"]
        Q_REF["qc.reference.run_reference_qc_on_table"]
    end
    subgraph PRD_FLOW["Predict, Call & Report"]
        PR_IN["predict.load_inputs"]
        PR_SEG["predict.segment_and_call"]
        R_OUT["report.write_outputs"]
        Q_PRD["qc.predict.write_predict_qc_json"]
    end
    C_EXT --> O_EXT --> EX_TBL
    O_EXT --> PQ_WS
    C_RGC --> O_RGC --> GC_TBL
    O_RGC --> PQ_WG
    C_REF --> O_REF --> RF_BLD
    O_REF --> PQ_WR
    O_REF --> Q_REF
    C_RQC --> O_RQC --> Q_REF
    C_PRD --> O_PRD --> PR_IN
    O_PRD --> PR_SEG
    O_PRD --> R_OUT
    O_PRD --> Q_PRD
    PQ_WS -. "sample .ccnv Parquet" .-> PR_IN
    PQ_WS -. "cohort .ccnv Parquet" .-> O_REF
    PQ_WG -. "GC track .gc.ccnv Parquet" .-> O_REF
    PQ_WG -. "GC track .gc.ccnv Parquet" .-> O_PRD
    PQ_WR -. "reference .ccnv Parquet" .-> O_RQC
    PQ_WR -. "reference .ccnv Parquet" .-> PR_IN
```

### 1.3 Extraction, Track Ingestion & Parquet I/O Call DAG

```mermaid
flowchart LR
    R_EXT["extract.run"] --> EX_TBL["extract.extract_sample_table"]
    R_EXT --> PQ_WS["parquet.write_sample_parquet"]
    R_EXT --> QC_EX["qc.sample.build_extract_qc_payload / qc.sample.write_qc_json"]
    R_EXT --> QC_FP["qc.sample.compute_stage_fingerprints / qc.sample.resolve_run_metadata"]
    EX_TBL --> AL_VAL["alignments.validate_alignment_inputs"]
    AL_VAL --> TR_UNC["tracks._ensure_uncompressed_file"]
    EX_TBL --> AL_HDR["alignments.read_alignment_header"]
    EX_TBL --> AL_SCN["alignments.scan_alignment_bins"]
    EX_TBL --> EX_SB["_scan_to_buffers"]
    R_EXP["extract.extract_for_predict"] --> AL_SCN
    R_EXP --> EX_SB
    AL_HDR --> C_HDR["_core.read_alignment_header"]
    AL_SCN --> C_BIN["_core.scan_alignment_bins"]
    EX_SB --> FG_ST["stats.fragmentomics.estimate_sample_landmarks"]
    EX_SB --> QC_SMP["qc.sample.build_sample_qc"]
    EX_TBL --> SB_TO["SampleBuffers.to_table"]
    SB_TO --> SM_META["SampleMetadata.build_arrow_metadata"]
    TR_MAP["tracks.load_mappability_track"] --> C_BW["_core.scan_bigwig_means"]
    TR_GC["tracks.load_gc_track"] --> C_FGC["_core.scan_fasta_gc_counts"]
    TR_GC --> C_BW
    TR_GC --> PQ_RG["parquet.read_gc_track_parquet"]
    TR_VFA["tracks.validate_uncompressed_fasta"] --> TR_UNC
    TR_FC["tracks.read_fasta_contigs"] --> TR_VFA
    TR_FC --> TR_FIN["tracks.finalize_fasta_contigs"]
    TR_FC --> C_FC["_core.read_fasta_contigs_core"]
    R_RGC["ref_gc.run_reference_gc"] --> GC_TBL["ref_gc.build_gc_track_table"]
    R_RGC --> PQ_WG["parquet.write_gc_track_parquet"]
    R_RGC --> QC_GC["qc.sample.build_ref_gc_qc_payload / qc.sample.write_qc_json"]
    R_RGC --> QC_FP
    GC_TBL --> TR_FC
    GC_TBL --> TR_VFA
    GC_TBL --> C_FGC
    GC_TBL --> C_FGCU["_core.scan_fasta_gc_unindexed"]
```

### 1.4 Reference Construction, Prenatal Fitting & Ref-QC Call DAG

```mermaid
flowchart LR
    R_REF["reference.run"] --> SS["samplesheet.load_samplesheet"]
    R_REF --> LC["_load_cohort"]
    LC --> CH_ASM["cohort.load_and_assemble_cohort"]
    LC --> CH_FA["cohort.cohort_from_fasta"]
    CH_ASM --> PQ_PRUNE["parquet.read_pruned_cohort_sample"]
    CH_ASM --> REB_MOM["rebinning._coarsen_moment_channels"]
    CH_ASM --> BF_ALLOC["buffers.alloc_f32_matrix"]
    R_REF --> B_REF["reference.build_reference_table"]
    B_REF --> TR_LOAD["tracks.load_gc_track / tracks.load_mappability_track"]
    B_REF --> R_CR["_resolve_contig_roles"]
    B_REF --> CQC["cohort_qc.screen_cohort_samples"]
    B_REF --> CH_SUB["cohort.subset_cohort"]
    B_REF --> R_SEX["_resolve_sexes"]
    R_SEX --> SEX_INF["sex.infer_germline_sex_2d"]
    B_REF --> PR_FIT["prenatal.fit_prenatal_models"]
    B_REF --> CH_FW["cohort_prenatal.build_fisher_weighted_cohort"]
    B_REF --> CH_DM["cohort_prenatal.stream_single_end_motif_blocks / cohort_prenatal.calibrate_prenatal_dm_from_samples"]
    CH_FW --> REB_MOM
    CH_FW --> BF_ALLOC
    CH_FW --> BF_CLOSE["buffers.close_memmap"]
    CH_FW --> ST_BWS["stats.fragmentomics.compute_band_weighted_sums / stats.fragmentomics.estimate_dm_concentration_mom / stats.fragmentomics.fit_autosomal_motif_densities_8"]
    CH_DM --> ST_BWS
    PR_FIT --> PR_TRN["prenatal_train._fit_chry_ffy_stage / prenatal_train._fit_auto_ffa_stage / prenatal_train._fit_frag_size_stage"]
    PR_TRN --> PR_MSY["prenatal_math.fit_msy_sex_mixture"]
    PR_TRN --> FG_FIT["features.fragmentomics.fit_cohort_fragmentomics_model"]
    PR_TRN --> PG_100["prenatal_grid.compute_100k_profiles"]
    PR_TRN --> PX_FIT["prenatal_chrx.coarsen_covariates_to_100k / prenatal_chrx.fit_100k_exogenous_expected"]
    PR_TRN --> PG_MSY["prenatal_grid.shrink_msy_bin_yield / prenatal_grid.estimate_msy_bio_dispersion"]
    PR_TRN --> PM_FFY["prenatal_math.fit_poisson_msy_ffy / prenatal_math.fit_forward_ffx_model"]
    PR_TRN --> PM_CAL["prenatal_math.fit_forward_ff_calibration"]
    FG_FIT --> PM_CAL
    PR_TRN --> REG_LOG["regression.fit_logit_linear_ensemble"]
    B_REF --> FIT_BR["cnv_branches.fit_cnv_branches"]
    FIT_BR --> BR_FIT["cnv_branches._fit_branch"]
    BR_FIT --> BF_ALLOC
    BR_FIT --> BF_CLOSE
    BR_FIT --> SB_EST["superblocks.estimate_superblock_scales"]
    BR_FIT --> REG_POI["regression.fit_poisson_covariate_trends"]
    REG_POI --> BF_ALLOC
    REG_POI --> BF_CLOSE
    BR_FIT --> PCA_FIT["pca.fit_whitened_pca / pca.fit_cross_projected_pca_loadings"]
    BR_FIT --> NBR_FIT["neighbors.fit_prototype_graph / neighbors.calibrate_prototype_dispersion"]
    BR_FIT --> GON_ASN["gonosome.assign_bins_to_prototypes"]
    NBR_FIT --> GON_DISP["gonosome.detect_dispersion_outlier_bins / gonosome.estimate_branch_arm_sys_var"]
    NBR_FIT --> BF_CLOSE
    B_REF --> BF_ASM["buffers.assemble_reference_table"]
    R_REF --> PQ_WR["parquet.write_reference_parquet"]
    R_REF --> QC_R["qc.reference.run_reference_qc_on_table"]
    R_REF --> QC_FIN["qc.reference.finalize_reference_qc_outputs"]
    R_REF --> QC_FP["qc.sample.compute_stage_fingerprints / qc.sample.resolve_run_metadata"]
    R_RQC["ref_qc.run_reference_qc"] --> PQ_RR["parquet.read_reference_parquet"]
    R_RQC --> QC_R
    R_RQC --> QC_FP
    QC_R --> QC_FIN
    QC_FIN --> QC_RW["qc.reference.write_reference_qc_json / qc.sample.write_qc_json"]
```

### 1.5 Single-Sample Prediction, Segmentation, Prenatal Origin & Reporting Call DAG

```mermaid
flowchart LR
    R_PRD["predict.run"] --> L_IN["predict.load_inputs"]
    L_IN --> PQ_RR["parquet.read_reference_parquet"]
    L_IN --> PQ_RS["parquet.read_sample_buffers"]
    L_IN --> EX_FP["extract.extract_for_predict"]
    L_IN --> REB_SB["rebinning.rebin_sample_buffers"]
    R_PRD --> PR_INF["prenatal.predict_prenatal"]
    PR_INF --> PM_SCA["prenatal_sca.classify_sca_ray_4d / prenatal_sca.classify_twin_pregnancy / prenatal_sca.fuse_indirect_fetal_fraction / prenatal_sca.prepare_indirect_ff_channels"]
    PR_INF --> PM_FUSE["prenatal_sca.fuse_active_fetal_fraction_student_t4"]
    PR_INF --> PM_EFF["prenatal_math.evaluate_poisson_msy_ffy"]
    PR_INF --> FG_KL["stats.fragmentomics.predict_ff_kl_deconvolution / stats.fragmentomics.predict_ff_fragmentomics"]
    PR_INF --> PG_5K["prenatal_grid.prepare_5k_msy_sample / prenatal_grid.compute_5k_msy_exposure"]
    PR_INF --> PX_INF["prenatal_chrx.coarsen_covariates_to_100k / prenatal_chrx.fit_100k_exogenous_expected / prenatal_chrx.compute_chrx_dm_log_bf"]
    PX_INF --> PO_ANC["_prenatal_origin_dm.anchored_dm_log_bf"]
    R_PRD --> N_ONCE["_normalize_branches_once"]
    N_ONCE --> B_BM["predict.build_branch_model"]
    B_BM --> N_BM["normalization.build_branch_model_from_tables"]
    N_ONCE --> N_BR["normalization.normalize_branch"]
    N_BR --> N_SBR["normalization.normalize_sample_branch"]
    N_SBR --> SB_EST["superblocks.estimate_superblock_scales"]
    N_SBR --> REG_POI["regression.fit_poisson_covariate_trends"]
    N_SBR --> PCA_HUB["pca.project_huber_pca_wave"]
    N_SBR --> GON_EXT["gonosome.evaluate_external_prototype_baseline / gonosome.compute_prototype_distance_variance_inflation"]
    R_PRD --> PR_CHRY["prenatal.normalize_prenatal_chry"]
    PR_CHRY --> PG_5K
    PR_CHRY --> PG_ANCH["prenatal_grid.resolve_chry_anchor_ff"]
    PG_ANCH --> PM_FUSE
    PR_CHRY --> N_DEV["prenatal.apply_lower_tail_deviance_floor"]
    R_PRD --> S_C["predict.segment_and_call"]
    S_C --> R_PCR["_common.partition_contig_runs"]
    R_PCR --> DOM_RUN["domain.iter_contig_runs"]
    S_C --> SEG_GEN["segmentation.segment_and_score_genome"]
    SEG_GEN --> SEG_PRE["_segment_and_prescore_contig"]
    SEG_GEN --> MOS_BF["mosaic.evaluate_germline_mosaic_nb_bf / mosaic.mosaic_multiplicity_log_penalty"]
    SEG_PRE --> SEG_BP["_find_breakpoints"]
    SEG_BP --> C_PELT["_core.pelt_weighted_l2"]
    R_PRD --> SEG_KAP["segmentation.compute_autosomal_dyadic_kappas"]
    R_PRD --> PO_ANN["prenatal_origin.annotate_sample_prenatal_segments"]
    PO_ANN --> PO_LOD["prenatal_origin.annotate_prenatal_origin_and_lod"]
    PO_ANN --> PO_DM["BandPrefixSums.from_sample_table / _prenatal_origin_dm._neutral_autosomal_marginal / _prenatal_origin_dm._neutral_autosomal_motif_gc_strata"]
    PO_LOD --> PO_5S["prenatal_origin.classify_segment_origin_5state"]
    PO_LOD --> PO_LOD_MOD["_prenatal_lod._compute_prenatal_lod / _prenatal_lod._apply_chaotic_genome_guard"]
    PO_LOD --> PO_ANC
    PO_5S --> MOS_GL["mosaic.integrate_bounded_loglik_gl16_summary"]
    R_PRD --> TR_CYTO["tracks.load_cytobands_track / tracks.load_default_cytobands_track"]
    R_PRD --> TR_GENE["genes.load_genes_track / genes.load_default_genes_track"]
    R_PRD --> R_OUT["report.write_outputs"]
    R_OUT --> R_ISCN["iscn.annotate_segments_iscn / iscn.resolve_segment_ploidies / iscn.infer_contig_ploidies"]
    R_OUT --> R_BED["bed.write_bins_bed_streaming / bed.write_segments_bed_streaming"]
    R_OUT --> R_VCF["vcf.write_bins_vcf / vcf.write_segments_vcf"]
    R_OUT --> R_HTML["html.render_genome_plot"]
    R_HTML --> R_ISCN
    R_HTML --> HTML_VA["html._load_viewer_assets"]
    R_HTML --> HTML_GZ["html._load_plotly_gz_b64"]
    R_HTML --> PQ_WT["parquet.write_text_atomic"]
    R_BED --> C_BGZF["_core.write_bgzf_indexed"]
    R_VCF --> C_BGZF
    R_PRD --> QC_P["qc.predict.build_predict_qc_payload / qc.predict.write_predict_qc_json"]
    R_PRD --> QC_FP["qc.sample.compute_stage_fingerprints / qc.sample.resolve_run_metadata"]
    QC_P --> PQ_WT
```
