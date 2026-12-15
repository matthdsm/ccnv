---
title: ccnv
description: Copy-number analysis for whole-genome sequencing
---

[![PyPI Version](https://img.shields.io/pypi/v/ccnv.svg)](https://pypi.org/project/ccnv/) [![Bioconda Version](https://img.shields.io/conda/vn/bioconda/ccnv.svg)](https://anaconda.org/bioconda/ccnv) [![Galaxy Toolshed - Tool Version](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Ftoolshed.g2.bx.psu.edu%2Fapi%2Fga4gh%2Ftrs%2Fv2%2Ftools%2Fmatthdsm~ccnv_predict~ccnv_predict%2Fversions&query=%24%5B-1%3A%5D.id&label=galaxytoolshed&prefix=v&color=007ec6)](https://toolshed.g2.bx.psu.edu/repositories/aa0380be26a4eb0a) ![bio.tools](https://img.shields.io/badge/bio.tools-ccnv-green?logo=Setuptools&color=green&link=https%3A%2F%2Fbio.tools%2Fccnv) [![nf-core modules](https://img.shields.io/badge/nf--core-modules-green?logo=nf-core&logoColor=green)](https://nf-co.re/modules/) [![DOI](https://zenodo.org/badge/github/1340649924.svg)](https://doi.org/10.5281/zenodo.24390872)

`ccnv` is an independent Python 3.12+ bioinformatics toolkit for copy-number variation (CNV) detection in whole-genome sequencing (WGS) data at any coverage, building on published within-sample reference normalization methodology (Straver et al., *Nucleic Acids Research*, 2014; Raman et al., *Nucleic Acids Research*, 2019).

---

## Installation

Pre-compiled `manylinux_2_28` (`x86_64`, `aarch64`) and `macOS` (`arm64`) wheels are available on PyPI, alongside Bioconda packages, multi-platform GHCR Docker images (`linux/amd64`, `linux/arm64`), and source builds:

:::code-tabs{sync="install"}

```console label="PyPI (pip / uv)"
pip install ccnv
# or isolated CLI installation via uv:
uv tool install ccnv
ccnv --help
```

```console label="Bioconda"
conda install -c conda-forge -c bioconda ccnv
# or using mamba / pixi global:
mamba install -c conda-forge -c bioconda ccnv
pixi global install -c conda-forge -c bioconda ccnv
ccnv --help
```

```console label="Docker"
docker pull ghcr.io/matthdsm/ccnv:latest
docker run --rm ghcr.io/matthdsm/ccnv:latest ccnv --help
```

```console label="Source (pip)"
python -m pip install .
ccnv --help
```

```console label="Source (Pixi)"
pixi install
pixi run ccnv --help
```

:::

### Galaxy

IUC-compatible Galaxy wrappers and ToolShed suite metadata live under [the `galaxy/` directory](https://github.com/matthdsm/ccnv/tree/master/galaxy) and are available for install in the [Galaxy ToolShed](https://toolshed.g2.bx.psu.edu/repositories/aa0380be26a4eb0a). See [Outputs](outputs/index.md) for output file specifications.

### Nextflow

Nextflow [modules](https://nf-co.re/modules) and a reference building [subworkflow](https://nf-co.re/subworkflows/bam_create_pon_ccnv/) are available under the `nf-core` umbrella.

---

## Quickstart

:::code-tabs{sync="workflow"}

```console label="Germline" placeholder="sample.bam,cohort.yaml,genome.fa,mappability.bw"
# 1. Extract BAM or CRAM alignments into binned sample Parquet (.ccnv)
ccnv extract sample.bam --prefix sample --bin-size 5000

# 2. Build a germline reference model from a cohort samplesheet
ccnv reference -s cohort.yaml --prefix reference --bin-size 5000 --gc genome.fa --mappability mappability.bw

# 3. Audit reference quality control metrics
ccnv ref-qc reference.ccnv

# 4. Predict copy-number gains and losses from .ccnv, .bam, or .cram (with --fasta)
ccnv predict sample.ccnv reference.ccnv --prefix results/sample
```

```console label="Prenatal cfDNA" placeholder="sample.bam,cohort.yaml"
# 1. Extract BAM or CRAM alignments into binned sample Parquet (.ccnv)
ccnv extract sample.bam --prefix sample --bin-size 5000

# 2. Build a unified prenatal reference from a maternal cfDNA cohort samplesheet
ccnv reference -s cohort.yaml --mode prenatal --prefix prenatal_ref --bin-size 5000

# 3. Audit reference quality control metrics
ccnv ref-qc prenatal_ref.ccnv

# 4. Run prenatal prediction with fetal fraction estimation and sex chromosome analysis
ccnv predict sample.ccnv prenatal_ref.ccnv --mode prenatal --prefix results/sample_prenatal
```

```console label="FASTA-only" placeholder="sample.bam,genome.fa,mappability.bw"
# 1. Extract BAM or CRAM alignments into binned sample Parquet (.ccnv)
ccnv extract sample.bam --prefix sample --bin-size 5000

# 2. Build a flat uniform-depth germline reference from a FASTA
ccnv reference --fasta genome.fa --prefix reference --bin-size 5000 --mappability mappability.bw

# 3. Predict copy-number gains and losses against the flat reference
ccnv predict sample.ccnv reference.ccnv --prefix results/sample
```

```python label="Python API"
from pathlib import Path

from ccnv import ExtractConfig, PredictConfig, run_extract, run_predict

run_extract(
    ExtractConfig(alignment=Path("sample.bam"), prefix=Path("sample"), bin_size=5000)
)
run_predict(
    PredictConfig(
        sample=Path("sample.ccnv"),
        reference=Path("reference.ccnv"),
        prefix=Path("results/sample"),
    )
)
```

:::

---

## Documentation Sections

- [Pipeline Architecture](pipeline.md): Data flow, coordinate contracts, and pipeline stages.
- [CLI Reference](cli.md): Command-line options, defaults, input requirements, and exit codes.
- [Outputs & Visualization](outputs/index.md): Canonical reference for Parquet, BED, VCFv4.2, MultiQC-compatible QC JSON reports, interactive HTML genome viewer, and bundled gene track provenance.
- [Architecture & Call Graphs](architecture.md): Module dependency tiers and AST-verified pipeline call-graph DAGs.
- [API Reference](/ccnv/api/ccnv/): Module-by-module Python and compiled Rust API reference.
- [Mathematical Methodology](methodology.md): Statistical models, assumptions, model selections, and constant provenance.
- **Machine-Readable LLM Indexes**: [Site `llms.txt`](/ccnv/llms.txt), [Full Prose `llms-full.txt`](/ccnv/llms-full.txt), and [API `llms.txt`](/ccnv/api/ccnv/llms.txt) (every page also exposes a raw `.md` twin).

---

## Citation

If you use `ccnv` in your research, please cite the software archive on Zenodo ([10.5281/zenodo.24390872](https://doi.org/10.5281/zenodo.24390872)) or export citation metadata directly from GitHub's **Cite this repository** button (`CITATION.cff`):

:::code-tabs{sync="citation"}
```bibtex label="BibTeX"
@software{desmet_ccnv,
  author       = {De Smet, Matthias},
  title        = {ccnv: Copy-number analysis for whole-genome sequencing},
  year         = {2026},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.24390872},
  url          = {https://github.com/matthdsm/ccnv}
}
```

```text label="Plain text"
De Smet, M. (2026). ccnv: Copy-number analysis for whole-genome sequencing. Zenodo. https://doi.org/10.5281/zenodo.24390872
```
:::

`ccnv` builds on published within-sample reference normalization methodology; please also consider citing:

- Straver, R., Sistermans, E. A., Holstege, H., Visser, A., Oudejans, C. B. M., & Reinders, M. J. T. (2014). WISECONDOR: detection of fetal aberrations from shallow sequencing maternal plasma based on a within-sample comparison scheme. *Nucleic Acids Research*, 42(5), e31. https://doi.org/10.1093/nar/gkt992
- Raman, L., Dheedene, A., De Smet, M., Van Dorpe, J., & Menten, B. (2019). WisecondorX: improved copy number detection for routine shallow whole-genome sequencing. *Nucleic Acids Research*, 47(4), 1605–1614. https://doi.org/10.1093/nar/gky1263
