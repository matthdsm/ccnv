---
name: ccnv-architecture
description: Use when implementing, debugging, or refactoring ccnv pipeline stages (extract, ref-gc, reference, ref-qc, predict), Rust ccnv._core bindings, module boundaries, or Schema 3.0.0 Parquet storage contracts.
---

# ccnv Architecture and Pipeline Reference

`ccnv` is an organism-agnostic Python 3.12+ and Rust PyO3 (`ccnv._core`) toolkit for WGS CNV analysis using within-sample reference normalization (Straver et al., 2014; Raman et al., 2019).

## Pipeline Quick Reference

| Stage | Primary Entry | Input -> Output | Core Role |
| --- | --- | --- | --- |
| `extract` | `src/ccnv/extract.py` | BAM/CRAM -> `.ccnv` + `extract_qc.json` | Stream reads via Rust `ccnv._core`, bin 9 coordinate-free channels + fragmentomics metadata. |
| `ref-gc` | `src/ccnv/ref_gc.py` | FASTA -> `.gc.ccnv` + `ref_gc_qc.json` | Pre-parse GC counts (`gc_bases`, `valid_bases`, `gc_quantile_counts[8]`) for reuse/coarsening. |
| `reference` | `src/ccnv/reference.py` | Samplesheet or FASTA -> ref `.ccnv` + `reference_qc.json` | Cohort anomaly screening, 1 Mb DESeq2 scaling, GC/map/frag GLM, SVHT PCA, Prototype Graph, EB + arm variance, anchored sex branches. |
| `ref-qc` | `src/ccnv/ref_qc.py` | Ref `.ccnv` -> `ref_qc.json` + stderr verdict | Audit anchored sex donors, `branch_sys_var_log2`, repeat mask summary, prenatal stats (`PASS`/`WARN`/`FAIL`). |
| `predict` | `src/ccnv/predict.py` | BAM/CRAM/`.ccnv` + ref -> BED/VCF/HTML + `predict_qc.json` | Autosomal-anchored normalization, MAPQ & prototype variance weights, Rust PELT BIC, BLUE Z-scores, integer + mosaic calling. |

## Core Invariants

- **Schema `3.0.0`** (clean break from `2.0.0`); all internal and BED coordinates are 0-based half-open.
- Alignment-header contig names, order, lengths, and partial final bins are authoritative; readers reject incompatible versions, layouts, or bounds.
- No fixed human chromosome layout; canonical chromosomes (numbered autosomes >= 1 plus X and Y, in UCSC or plain spelling) selected unless `--all-contigs`.

## Detailed References

- Full stage algorithms, flags, thresholds, and reporting formats: [references/pipeline-stages.md](./references/pipeline-stages.md)
- Complete module layout and Schema `3.0.0` column/branch/metadata contracts: [references/storage-and-modules.md](./references/storage-and-modules.md)

## Related Skills

- Prenatal mode (`--mode prenatal`), fetal fraction, SCA/twins, and origin classification: **ccnv-prenatal**
- CLI provenance JSON, SHA-256 checksums, and Galaxy flag parity: **ccnv-cli-provenance**
- Markdown/LaTeX rules, API docstrings, and `architecture.md` call-graph DAGs: **ccnv-docs-markdown**

## Verification

```bash
pixi run pytest -q tests/test_contracts.py tests/test_schemas.py tests/test_pipeline.py
```

## Common Mistakes

- Hardcoding human chromosome layouts instead of using alignment-header contigs.
- Ignoring alignment-header contig authority (order, lengths, partial final bins).
- Mixing paired-end and single-end samples inside one reference cohort.
- Preserving stale `ccnv.fragmentomics` metadata after non-nested in-memory rebinning.
