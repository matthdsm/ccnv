# Comprehensive Copy Number Variation

[![PyPI Version](https://img.shields.io/pypi/v/ccnv.svg)](https://pypi.org/project/ccnv/) [![Bioconda Version](https://img.shields.io/conda/vn/bioconda/ccnv.svg)](https://anaconda.org/bioconda/ccnv) [![Galaxy Toolshed - Tool Version](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Ftoolshed.g2.bx.psu.edu%2Fapi%2Fga4gh%2Ftrs%2Fv2%2Ftools%2Fmatthdsm~ccnv_predict~ccnv_predict%2Fversions&query=%24%5B-1%3A%5D.id&label=galaxytoolshed&prefix=v&color=007ec6)](https://toolshed.g2.bx.psu.edu/repositories/aa0380be26a4eb0a) ![bio.tools](https://img.shields.io/badge/bio.tools-ccnv-green?logo=Setuptools&color=green&link=https%3A%2F%2Fbio.tools%2Fccnv)
 [![nf-core modules](https://img.shields.io/badge/nf--core-modules-green?logo=nf-core&logoColor=green)](https://nf-co.re/modules/) [![DOI](https://zenodo.org/badge/github/1340649924.svg)](https://doi.org/10.5281/zenodo.24390872)

`ccnv` is a Python 3.12+ toolkit for copy-number variation (CNV) detection in whole-genome sequencing (WGS) data at any coverage, building on within-sample reference normalization (Straver et al., *Nucleic Acids Research*, 2014; Raman et al., *Nucleic Acids Research*, 2019).

Visit the [documentation site](https://matthdsm.github.io/ccnv/) for detailed guides:

- [Pipeline Architecture](https://matthdsm.github.io/ccnv/pipeline/): 5-stage execution model and coordinate contracts.
- [Architecture & Call Graphs](https://matthdsm.github.io/ccnv/architecture/): Package tier hierarchy and stage-level call-graph DAGs.
- [CLI Reference](https://matthdsm.github.io/ccnv/cli/): Flag specification, defaults, inputs, and exit codes.
- [Outputs & Visualization](https://matthdsm.github.io/ccnv/outputs/): Canonical reference for Parquet, BED, VCFv4.2, MultiQC-compatible QC JSON reports, interactive HTML genome viewer, and bundled gene track provenance.
- [API Reference](https://matthdsm.github.io/ccnv/api/ccnv/): Module-by-module API reference.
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

- Extract a BAM or CRAM alignment into a binned `.ccnv` sample file

```console
ccnv extract sample.bam --prefix sample --bin-size 5000
```

- Pre-compute a reusable GC content track (`.gc.ccnv`) once from a reference FASTA

```console
ccnv ref-gc genome.fa --prefix genome --bin-size 5000
```

- Build a germline or prenatal (`--mode prenatal`) reference model from a cohort samplesheet, or a flat uniform-depth germline reference from a FASTA

```console
# cohort (add --mode prenatal for cell-free DNA NIPS)
ccnv reference -s cohort.yaml --prefix reference --bin-size 5000 --gc genome.gc.ccnv --mappability mappability.bw

# fasta (flat uniform-depth germline reference)
ccnv reference --fasta genome.fa --prefix reference --bin-size 5000 --mappability mappability.bw
```

- Audit reference quality and usability verdicts

```console
ccnv ref-qc reference.ccnv
```

- Call copy-number gains, losses, and mosaic events from `.ccnv`, `.bam`, or `.cram` (pass `--fasta` for CRAM; add `--mode prenatal` for NIPS)

```console
# from extracted sample .ccnv or .bam (add --mode prenatal for NIPS)
ccnv predict sample.ccnv reference.ccnv --prefix results/sample

# directly from .cram (requires --fasta)
ccnv predict sample.cram reference.ccnv --prefix results/sample --fasta genome.fa
```

See the [CLI Reference](https://matthdsm.github.io/ccnv/cli/) for all options and defaults, and the [Outputs documentation](https://matthdsm.github.io/ccnv/outputs/) for Parquet, BED, VCFv4.2, QC JSON, and interactive HTML viewer details.

---

## How It Works

WGS read depth fluctuates across chromosomes even in diploid samples: GC-rich and AT-rich regions amplify unevenly, repetitive regions lose uniquely mapped reads, and each library carries its own fragment-length, DNA extraction, and sequencing batch effects. Comparing a test sample only against a static control average leaves sample-specific "genomic waves" behind whenever a new library differs slightly from the training panel.

`ccnv` solves this with two complementary normalization steps. First, **between-sample modeling** removes library-level GC, mappability, fragment-size, and cohort batch trends learned from normal controls. Second, **within-sample normalization** groups genomic windows that co-vary across controls into reference clusters on *other* chromosomes. Each window in a test sample is then scored against its matched off-chromosome windows in that same sample, canceling sample-specific technical waves while preventing a gain or loss on one chromosome from biasing its own baseline.

![ccnv pipeline overview metro map](docs/assets/readme-pipeline.svg)

### Pipeline Stages

1. **`ccnv extract` — Alignment Binning & Fragment Summaries**: Reads a BAM or CRAM alignment (using an index when running multi-threaded) into a compact `.ccnv` sample file containing binned read counts, mapping-quality summaries, and fragment profiles alongside `<prefix>.ccnv.extract_qc.json`.
2. **`ccnv ref-gc` — Reusable GC Track Preparation**: Pre-computes a compact `.gc.ccnv` GC content track once from an uncompressed reference FASTA (with `<prefix>.ccnv.ref_gc_qc.json`), reusable across `reference` and `predict` runs at its native bin size or any integer multiple (such as `5 kb` to `25 kb`, `50 kb`, or `100 kb`).
3. **`ccnv reference` — Reference Model Construction**: Builds a germline or prenatal reference `.ccnv` model from control `.ccnv` files listed in a YAML or JSON samplesheet. Anomalous controls are screened before fitting (`--cohort-qc-action exclude|warn|fail`), depth and GC/mappability/fragment biases are normalized, unstable repeat bins are masked, and sex-chromosome models are anchored to diploid autosomes so sex-chromosome aneuploidies stay unbiased. In `--mode prenatal`, it also calibrates fetal fraction, sex-chromosome aneuploidy, twin, and origin models. Without a control cohort, `--fasta` builds a flat uniform-depth germline reference, and reference diagnostics are written to `<prefix>.ccnv.reference_qc.json` unless `--no-qc-report` is set.
4. **`ccnv ref-qc` — Reference Usability Audit**: Audits an existing reference `.ccnv` file for usable bin coverage, branch reference support, systematic variance, male `chrY` coverage, and prenatal calibration metrics, writing `<prefix>.ccnv.ref_qc.json` and printing a `PASS`, `WARN`, or `FAIL` verdict (`--fasta` references report `WARN` because empirical cohort noise estimates are absent).
5. **`ccnv predict` — Normalization, Segmentation & Event Calling**: Normalizes a test sample (`.ccnv`, BAM, or CRAM) against a reference model, segments chromosomes across large unmappable gaps, and calls constitutional integer copy numbers (`0`, `1`, `2`, `3`, `4+`) alongside default-on germline sub-clonal mosaic calls (`--mosaic`, `--min-mosaic-fraction 0.15`). In `--mode prenatal`, it estimates fetal fraction and fetal sex, detects sex-chromosome aneuploidies, emits advisory twin warnings (`--no-twins`) or twin-aware estimates (`--twins`), classifies maternal vs. fetal/placental origin with a chaotic-genome malignancy guard, and reports sample-specific detection limits. Outputs include bgzipped/indexed BED and VCFv4.2 files with mosaic fractions and ISCN notation, `<prefix>.ccnv.predict_qc.json`, and a self-contained offline HTML genome plot (`<prefix>_plot.html`) with an aberrations table and TSV export. See [Methodology](https://matthdsm.github.io/ccnv/methodology/) for statistical details.

## Development & Verification

```console
pixi run format      # Format code with Ruff
pixi run lint        # Lint code with Ruff
pixi run test        # Run unit & contract test suite
pixi run hooks       # Run pre-commit hooks with Prek
pixi run -e docs docs-build  # Build documentation site with Astro Starlight
pixi run -e docs docs-serve  # Serve documentation site locally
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
