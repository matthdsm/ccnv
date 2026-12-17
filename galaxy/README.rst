ccnv Galaxy Tool Suite
======================

``ccnv`` provides organism-agnostic Copy Number Variation (CNV) detection in whole-genome sequencing (WGS) data at any coverage across constitutional germline and maternal plasma prenatal cell-free DNA (cfDNA / NIPT) modes, building on within-sample reference normalization (Straver et al., 2014; Raman et al., 2019).

Included Tools
--------------

- ``ccnv_extract``: Stream indexed or unindexed BAM/CRAM alignments into compact Zstandard-compressed Apache Arrow/Parquet sample sketches (``.ccnv``) with cfDNA fragmentomic profiles.
- ``ccnv_ref_gc``: Pre-parse an uncompressed reference FASTA once into a reusable Zstandard-compressed Apache Arrow/Parquet GC track (``.gc.ccnv``) for fast ``--gc`` loading and integer-multiple coarsening.
- ``ccnv_reference``: Build germline or prenatal ``.ccnv`` reference models from a control sample cohort or a flat reference FASTA.
- ``ccnv_ref_qc``: Audit an existing ``.ccnv`` reference model and emit structured ``PASS`` / ``WARN`` / ``FAIL`` usability verdicts.
- ``ccnv_predict``: Normalize, segment via compiled Rust weighted-L2 PELT, score with multi-scale BLUE Z-scores, and emit BED, VCFv4.2, QC JSON, and self-contained offline Plotly WebGL HTML genome reports.

Dependencies & Containers
-------------------------

Runtime dependencies are resolved automatically via Bioconda (``bioconda::ccnv``) or OCI/Docker containers (``ghcr.io/matthdsm/ccnv``). No legacy ``tool_dependencies.xml`` installation is required.

Documentation & Source
----------------------

- Documentation: https://matthdsm.github.io/ccnv/
- Source Repository: https://github.com/matthdsm/ccnv
- License: GNU Affero General Public License v3 or later (``AGPL-3.0-or-later``)
