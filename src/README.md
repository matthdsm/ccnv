# `src`

## Overview

The `src` directory hosts the top-level Python namespace and implementation packages for the `ccnv` toolkit. Source modules under this root enforce 0-based half-open coordinate contracts, versioned Apache Arrow/Parquet (`3.0.0`) storage specifications, and deterministic bioinformatic pipelines.

## Subdirectories & Boundaries

- `ccnv`: [ccnv/README.md](./ccnv/README.md) - Core bioinformatics pipeline implementation covering compiled Rust tile streaming (with capped MAPQ and 8-channel 5' cleavage motifs) and weighted L2 PELT segmentation (`ccnv._core`), cell-free DNA 24-band fragmentomics extraction, 1 Mb super-block DESeq2 median-of-ratios depth normalization, zero-inclusive `PoissonRegressor` covariate bias correction, whitened Gavish-Donoho SVHT + cross-projected PCA, autosomal-anchored Prototype Graph ($`M \le 2{,}048`$) reference modeling, pre-PCA and pre-EB trimmed repeat auto-masking, Smyth Empirical Bayes variance moderation, arm-scale systematic variance calibration, reference QC auditing, germline (integer + default-on continuous mosaic) and prenatal NIPT inference, calibrated Rust PELT change-point segmentation with variance-inflated additive BIC, multi-scale BLUE scoring, and single-pass tabix-indexed/HTML reporting.
