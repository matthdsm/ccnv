# Comprehensive Copy Number Variation

[![PyPI Version](https://img.shields.io/pypi/v/ccnv.svg)](https://pypi.org/project/ccnv/) [![Bioconda Version](https://img.shields.io/conda/vn/bioconda/ccnv.svg)](https://anaconda.org/bioconda/ccnv) [![Galaxy Toolshed - Tool Version](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Ftoolshed.g2.bx.psu.edu%2Fapi%2Fga4gh%2Ftrs%2Fv2%2Ftools%2Fmatthdsm~ccnv_predict~ccnv_predict%2Fversions&query=%24%5B-1%3A%5D.id&label=galaxytoolshed&prefix=v&color=007ec6)](https://toolshed.g2.bx.psu.edu/repositories/aa0380be26a4eb0a) ![bio.tools](https://img.shields.io/badge/bio.tools-ccnv-green?logo=Setuptools&color=green&link=https%3A%2F%2Fbio.tools%2Fccnv)
 [![nf-core modules](https://img.shields.io/badge/nf--core-modules-green?logo=nf-core&logoColor=green)](https://nf-co.re/modules/) [![DOI](https://zenodo.org/badge/github/1340649924.svg)](https://doi.org/10.5281/zenodo.24390872)

`ccnv` is a Python 3.12+ toolkit for copy-number variation (CNV) detection in whole-genome sequencing (WGS) data at any coverage, building on within-sample reference normalization (Straver et al., *Nucleic Acids Research*, 2014; Raman et al., *Nucleic Acids Research*, 2019).

Visit the [documentation site](https://matthdsm.github.io/ccnv/) for detailed guides:

- [Pipeline Architecture](https://matthdsm.github.io/ccnv/pipeline/): 5-stage execution model and coordinate contracts.
- [Architecture & Call Graphs](https://matthdsm.github.io/ccnv/architecture/): Package tier hierarchy and stage-level call-graph DAGs.
- [CLI Reference](https://matthdsm.github.io/ccnv/cli/): Flag specification, defaults, inputs, and exit codes.
- [Outputs & Visualization](https://matthdsm.github.io/ccnv/outputs/): Canonical reference for Parquet, BED, VCFv4.2, MultiQC-compatible QC JSON reports, interactive HTML genome viewer, and bundled gene track provenance.
- [API Reference](https://matthdsm.github.io/ccnv/api/ccnv/): Module-by-module Python and compiled Rust API reference.
- [Mathematical Methodology](https://matthdsm.github.io/ccnv/methodology/): Statistical models, assumptions, and citations.

## Installation

### PyPI (pip / uv)

Pre-compiled `manylinux_2_28` (`x86_64`, `aarch64`) and `macOS` (`arm64`) wheels are published to PyPI:

```console
pip install ccnv
# or isolated CLI installation via uv:
uv tool install ccnv
ccnv --help
```

### Bioconda

```console
conda install -c conda-forge -c bioconda ccnv
# or using mamba / pixi global:
mamba install -c conda-forge -c bioconda ccnv
pixi global install -c conda-forge -c bioconda ccnv
ccnv --help
```

### pip (from source)

```console
python -m pip install .
ccnv --help
```

### Pixi (from source)

```console
pixi install
pixi run ccnv --help
```

### Docker

Multi-platform container images (`linux/amd64` and `linux/arm64`) are published to GHCR:

```console
docker pull ghcr.io/matthdsm/ccnv:latest
docker run --rm ghcr.io/matthdsm/ccnv:latest ccnv --help
```

### Galaxy

IUC-compatible Galaxy wrappers and ToolShed suite metadata live under [the `galaxy/` directory](https://github.com/matthdsm/ccnv/tree/master/galaxy) and are available for install in the [Galaxy ToolShed](https://toolshed.g2.bx.psu.edu/repositories/aa0380be26a4eb0a). See [Outputs](https://matthdsm.github.io/ccnv/outputs/) for output file specifications.

### Nextflow

Nextflow [modules](https://nf-co.re/modules) and a reference building [subworkflow](https://nf-co.re/subworkflows/bam_create_pon_ccnv/) are available under the `nf-core` umbrella.

---

## Quickstart

- Extract BAM or CRAM alignments into binned sample Parquet (.ccnv)

```console 
ccnv extract sample.bam --prefix sample --bin-size 5000
```

- Pre-parse a reference FASTA once into a fast-loading GC track (`.gc.ccnv`) reusable across multiple references

```console
ccnv ref-gc genome.fa --prefix genome --bin-size 5000
```

- Build a germline or prenatal (`--mode prenatal`) reference model from a cohort samplesheet, or build a flat uniform-depth germline reference from a FASTA

```console
# cohort (add --mode prenatal for cell-free DNA NIPT)
ccnv reference -s cohort.yaml --prefix reference --bin-size 5000 --gc genome.gc.ccnv --mappability mappability.bw

# fasta (flat uniform-depth germline reference)
ccnv reference --fasta genome.fa --prefix reference --bin-size 5000 --mappability mappability.bw
```

- Audit reference quality control metrics

```console
ccnv ref-qc reference.ccnv
```

- Predict copy-number gains and losses from `.ccnv`, `.bam`, or `.cram` (pass `--fasta` for CRAM; add `--mode prenatal` for NIPT)

```console
# from extracted sample .ccnv or .bam (add --mode prenatal for NIPT)
ccnv predict sample.ccnv reference.ccnv --prefix results/sample

# directly from .cram (requires --fasta)
ccnv predict sample.cram reference.ccnv --prefix results/sample --fasta genome.fa
```

See the [Outputs documentation](https://matthdsm.github.io/ccnv/outputs/) for full specifications of Parquet, BED, VCFv4.2, MultiQC-compatible QC JSON reports, and the self-contained offline HTML genome viewer.

---

## How It Works

WGS read depth fluctuates across chromosomes even in diploid samples: GC-rich and AT-rich regions amplify unevenly, repetitive regions lose uniquely mapped reads, and each library carries its own fragment-length, DNA extraction, and sequencing batch effects. Comparing a test sample only against a static control average leaves sample-specific "genomic waves" behind whenever a new library differs slightly from the training panel.

`ccnv` solves this with two complementary normalization steps. First, **between-sample modeling** removes library-level GC, mappability, fragment-size, and cohort batch trends learned from normal controls. Second, **within-sample normalization** groups genomic windows that co-vary across controls into prototype sets on *other* chromosomes. Each window in a test sample is then scored against its matched off-chromosome prototypes in that same sample, canceling sample-specific technical waves while preventing a gain or loss on one chromosome from biasing its own baseline.

![ccnv pipeline overview metro map](docs/assets/readme-pipeline.svg)

### Pipeline Stages

1. **`ccnv extract` — Alignment Streaming & Fragment Profiling**: Reads a `BAM` or `CRAM` file into a compact Schema `3.0.0` `.ccnv` Parquet file storing per-bin read counts, fragmentomic profiles, capped MAPQ sums, and 8-channel 5' dinucleotide cleavage motifs alongside `<prefix>.ccnv.extract_qc.json`.
2. **`ccnv ref-gc` — Fast Reusable GC Track Preparation**: Pre-parses a reference `FASTA` once (in parallel when a `.fai` index is present) into a compact `.gc.ccnv` Parquet file storing additive per-bin GC, valid-base, and 200 bp quantile counts alongside `<prefix>.ccnv.ref_gc_qc.json`, avoiding repeated FASTA scans across multiple `reference` or `predict` runs at native or integer-multiple bin sizes.
3. **`ccnv reference` — Cohort Modeling & Baseline Construction**: Builds a reusable Schema `3.0.0` `.ccnv` reference from control `.ccnv` files listed in a YAML or JSON samplesheet. Before fitting branches, it screens controls across four checks (low-depth/empty autosomes, GC-detrended whole-chromosome autosomal imbalance, sex-chromosome anomalies, and streaming adjacent-bin dispersion noise) and handles flagged libraries via `--cohort-qc-action` (`exclude` default, `warn`, or `fail`). It then scales library depths across `1 Mb` blocks using median ratios, masks gap-heavy (`N`-rich), low-mappability, and high-dispersion repeat bins, and regresses out GC, mappability, and fragment-length biases without dropping zero-count bins. It fits `autosomal` first (capturing batch waves via PCA, linking bins to off-chromosome prototypes, moderating biological dispersion, and estimating arm-scale systematic variance), then anchors `female_sex` and `male_sex` (`PAR1`/`PAR2`/`XTR` masked) strictly to diploid autosomes so sex-chromosome aneuploidies remain unbiased. In `--mode prenatal`, it fits unified `100 kb` `FFA`/`FFX`, nested-CV 35-feature `FF_size`, Fisher band weights, and within-sample 10 Mb fragmentomic/motif Dirichlet-Multinomial calibration across paired-end and single-end cohorts. Without a control cohort, `--fasta` builds a sequence-only flat germline reference, and reference diagnostics plus run provenance are written to `<prefix>.ccnv.reference_qc.json` unless `--no-qc-report` is set.
4. **`ccnv ref-qc` — Reference Usability Audit**: Audits a reference `.ccnv` model before use by checking unmasked bin counts, prototype donor support across branches (evaluating anchored sex branches against autosomal donors), arm-scale systematic variance, male `chrY` coverage, and prenatal calibration metrics. It writes structured diagnostics and run provenance to `<prefix>.ccnv.ref_qc.json` and logs a `PASS`, `WARN`, or `FAIL` verdict (`--fasta` references report `WARN` because empirical cohort noise estimates are missing).
5. **`ccnv predict` — Projection, Segmentation & Event Calling**: Normalizes a test sample (`.ccnv`, `BAM`, or `CRAM`) using outlier-resistant regression onto the reference PCA waves and autosomal-anchored gonosome projection so large CNVs, trisomies, or sex-chromosome aneuploidies cannot pull the baseline, then applies continuous MAPQ precision weighting and off-chromosome prototype baselines. Chromosomes are split across large unmappable gaps (`> 2 Mb` by default), segmented via linear-time PELT change-point detection, and scored with autocorrelation- and arm-variance-calibrated BLUE Z-scores alongside discrete integer copy-number (`CN = 0, 1, 2, 3, 4+`) and default-on germline continuous mosaic (`--mosaic`, `--min-mosaic-fraction 0.15`) Bayes factors. In `--mode prenatal`, it runs normalized 4D SCA calling with vote-safe `chrX` fragmentomic/motif `45,X` splitting, advisory twin detection (`--twins`), sample-adaptive 99%-power `LoD_FF`, coupled Student-t4 and Dirichlet-Multinomial 5-state origin calling, and a chaotic-genome malignancy guard. Outputs include bgzipped/indexed `BED` and `VCF` files with mosaic fractions/CIs and ISCN notation, `<prefix>.ccnv.predict_qc.json`, and a self-contained offline HTML genome plot (`<prefix>_plot.html`) with a collapsible aberrations table and TSV export.

## Development & Verification

```console
pixi run format      # Format code with Ruff
pixi run lint        # Lint code with Ruff
pixi run test        # Run unit & contract test suite
pixi run hooks       # Run pre-commit hooks with Prek
pixi run docs-build  # Build documentation site with Astro Starlight
pixi run docs-serve  # Serve documentation site locally
```

All changes must be submitted via pull request and recorded in [CHANGELOG.md](CHANGELOG.md).

---

## Citation

If you use `ccnv` in your research, please cite the software archive on Zenodo ([10.5281/zenodo.24390872](https://doi.org/10.5281/zenodo.24390872)) or use GitHub's **Cite this repository** button powered by [CITATION.cff](CITATION.cff):

> De Smet, M. (2026). *ccnv: Copy-number analysis for whole-genome sequencing*. Zenodo. https://doi.org/10.5281/zenodo.24390872

```bibtex
@software{desmet_ccnv,
  author       = {De Smet, Matthias},
  title        = {ccnv: Copy-number analysis for whole-genome sequencing},
  year         = {2026},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.24390872},
  url          = {https://github.com/matthdsm/ccnv}
}
```

`ccnv` builds on published within-sample reference normalization methodology; please also consider citing:

- Straver, R., Sistermans, E. A., Holstege, H., Visser, A., Oudejans, C. B. M., & Reinders, M. J. T. (2014). WISECONDOR: detection of fetal aberrations from shallow sequencing maternal plasma based on a within-sample comparison scheme. *Nucleic Acids Research*, 42(5), e31. https://doi.org/10.1093/nar/gkt992
- Raman, L., Dheedene, A., De Smet, M., Van Dorpe, J., & Menten, B. (2019). WisecondorX: improved copy number detection for routine shallow whole-genome sequencing. *Nucleic Acids Research*, 47(4), 1605–1614. https://doi.org/10.1093/nar/gky1263

---

## License

Licensed under the GNU Affero General Public License v3 or later (AGPL-3.0-or-later). See [LICENSE.md](LICENSE.md).
