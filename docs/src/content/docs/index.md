---
title: ccnv
description: Copy-number analysis for whole-genome sequencing
---

[![PyPI Version](https://img.shields.io/pypi/v/ccnv.svg)](https://pypi.org/project/ccnv/) [![install with bioconda](https://img.shields.io/badge/install%20with-bioconda-brightgreen.svg?style=flat)](https://bioconda.github.io/recipes/ccnv/README.html) [![Bioconda Version](https://img.shields.io/conda/vn/bioconda/ccnv.svg)](https://anaconda.org/bioconda/ccnv) [![DOI](https://zenodo.org/badge/github/1340649924.svg)](https://doi.org/10.5281/zenodo.24390872)

`ccnv` is an independent Python 3.12+ bioinformatics toolkit for copy-number variation (CNV) detection in whole-genome sequencing (WGS) data at any coverage, building on published within-sample reference normalization methodology (Straver et al., *Nucleic Acids Research*, 2014; Raman et al., *Nucleic Acids Research*, 2019).

---

## How It Works

Whole-genome sequencing read depth fluctuates across chromosomes for reasons unrelated to true copy-number changes: GC-rich and AT-rich regions amplify unevenly, repetitive sequences lose uniquely mapped reads, and individual libraries differ in fragment length, DNA extraction, and flowcell batch effects. Comparing a test sample only against a static external cohort average leaves sample-specific "genomic waves" behind whenever a new library behaves slightly differently from the controls.

`ccnv` addresses this with two complementary normalization layers. First, **between-sample modeling** removes systematic GC, mappability, fragment-size, and cohort-wide batch trends learned from normal controls. Second, **within-sample reference normalization** groups genomic windows that co-vary across the control cohort into reference prototypes located on *other* chromosomes. When scoring a new sample, each window is compared against its matched off-chromosome prototypes inside that same sample, canceling out sample-specific technical variation while ensuring a gain or loss on one chromosome never distorts its own baseline.

```mermaid
flowchart LR
    subgraph S1["1. Extract"]
        BAM["BAM / CRAM Alignment"] --> C["Sample Parquet (.ccnv)"]
    end
    subgraph S2["2. Reference"]
        SS["Samplesheet / FASTA"] --> REF["Reference Parquet (.ccnv)"]
        GC["GC / Mappability Tracks"] --> REF
        REF --> QC["Reference QC (.json)"]
    end
    subgraph S3["3. Ref-QC"]
        REF --> AUDIT["Quality Audit (PASS / WARN / FAIL)"]
    end
    subgraph S4["4. Predict"]
        C --> P["Segment & Call"]
        BAM -.-> P
        REF --> P
        P --> PQC["Predict QC (.json)"]
        P --> BED["BED Tables (.bed.gz)"]
        P --> VCF["VCFv4.2 (.vcf.gz)"]
        P --> HTML["Plotly Viewer (.html)"]
    end
```

### Pipeline Stages

1. **`ccnv extract` — Alignment Streaming & Fragment Profiling**: Streams a `BAM` or `CRAM` alignment once in parallel genomic tiles when indexed, or sequentially on one thread without an index, filtering out unmapped, secondary, supplementary, duplicate, and low-MAPQ reads. Paired-end proper pairs are binned by fragment midpoint so reads spanning window boundaries are never double-counted, whereas single-end reads are binned by 5' start coordinate (`5 kb` windows by default). Paired-end runs also record per-window fragment length bands, short-fragment counts, fragment GC, and sample-wide insert-size and end-motif summaries in a compact `.ccnv` Parquet file alongside `<prefix>.ccnv.extract_qc.json` with read accounting, fragmentomics, and structured run provenance. Contig names and lengths come directly from the alignment header, so `ccnv` works with any reference assembly or organism and coarsens finer `.ccnv` files automatically in memory when window sizes differ.
2. **`ccnv reference` — Cohort Modeling & Baseline Construction**: Builds a reusable reference `.ccnv` model from normal control `.ccnv` files listed in a YAML or JSON samplesheet. It scales library depths using genome-wide median ratios (preventing an unexpected trisomy in a control sample from skewing total depth), masks gap-heavy (`N`-rich) and low-mappability windows from optional `FASTA` and BigWig tracks, and removes sample-specific GC, mappability, and fragment-length biases. It infers biological sex from X/Y dosage (quarantining sex-chromosome outliers) to fit separate `autosomal`, `female_sex`, and `male_sex` branches, captures recurring cohort batch patterns via PCA, links each window to matching off-chromosome prototypes, and separates random low-coverage counting noise from repeatable biological variability across sequencing depths. When no control cohort is available, `--fasta` builds a sequence-based germline baseline directly from a reference `FASTA`, writing reference diagnostics and run provenance to `<prefix>.ccnv.reference_qc.json` unless `--no-qc-report` is set.
3. **`ccnv ref-qc` — Reference Usability Audit**: Checks an existing reference `.ccnv` file before routine use by auditing unmasked window counts, prototype match quality across branches, and male Y-chromosome coverage. Writes diagnostics and run provenance to `<prefix>.ccnv.ref_qc.json` and emits a `PASS`, `WARN`, or `FAIL` verdict (`--fasta` references report `WARN` because empirical cohort noise estimates are absent).
4. **`ccnv predict` — Projection, Segmentation & Event Calling**: Projects a test sample (`.ccnv`, `BAM`, or `CRAM`) onto the reference model using outlier-resistant regression so large CNVs or whole-chromosome aneuploidies cannot pull the baseline toward the aberration. It then computes per-window `log2` copy-number ratios and precision weights against off-chromosome prototypes while iteratively masking extreme regions. Chromosomes split across large unmappable gaps such as centromeres (`> 2 Mb` by default) so segments never bridge across chromosome arms, partition into contiguous segments via change-point detection, and score with precision-weighted segment Z-scores and integer copy-number likelihoods (`CN = 0, 1, 2, 3, 4+`), resolving focal homozygous deletions (`CN = 0`) down to `0.1x` coverage as well as calls in standard `30x+` WGS. Outputs include bgzipped/indexed bin, segment, and call `BED` and `VCF` files, `<prefix>.ccnv.predict_qc.json`, and a self-contained offline WebGL genome viewer (`<prefix>_plot.html`, with a collapsible aberrations table and TSV export; see [Visualization Overview](visualization.md)).

:::caution
**Human GRCh38 `*_alt` Contigs & Reference Consistency**: Prefer `GRCh38_no_alt_analysis_set` (or a consistent ALT-aware mapper across all control and test samples) for human WGS and cfDNA CNV calling. Never mix `no_alt` and `*_alt`-containing alignments between `ccnv reference` and `ccnv predict` (or pair an ALT-aligned sample with a `--fasta` flat reference), as `MAPQ = 0` dropouts across polymorphic `*_alt` loci (`chr6` MHC, `chr19` KIR, `chr17q21.31`) cause false-positive deletion calls. Do not pass `--all-contigs` on full GRCh38: it bins `*_alt` and decoy scaffolds as independent chromosomes rather than projecting them onto canonical coordinates.
:::

### Analysis Modes

- **Germline Mode (`--mode germline`, default)**: Profiles constitutional, clinical, or research WGS samples where copy-number changes affect the full sample. Selects the matching female (`XX`) or male (`XY`) sex-chromosome branch automatically (unless overridden with `--sex`) so both autosomes and sex chromosomes normalize and call against their expected ploidy.
- **Prenatal cfDNA Mode (`--mode prenatal`)**: Built for non-invasive prenatal testing (NIPT) from maternal plasma cell-free DNA, where placental/fetal DNA typically makes up only ~4–20% of sequenced fragments in a maternal background, proportionally dampening the `log2` ratio shift of fetal gains and losses. `ccnv` combines four independent fetal fraction estimators (`FFY` on male `chrY`, `FFA` across autosomes, `FFX` on `chrX`, and `FF_size` from fragment lengths) and up-weights fetal-enriched short fragments. It screens for singleton sex-chromosome aneuploidies (`XX`, `XY`, `XO`, `XXX`, `XXY`, `XYY`) alongside 2-fetus twin sex composition (`FF`, `FM`, `MM`) via `--twins` or automatic detection, normalizes `chrX` against the diploid `XX` baseline, and normalizes male-fetus (`fetal_sex == "M"`) `5 kb` `chrY` windows against an FF-calibrated MSY baseline on `prenatal_ffy` (omitting `chrY` when `fetal_sex == "F"`). Finally, it checks whether each segment's depth shift matches the sample's fetal fraction and couples coverage depth with fragment sizes to separate fetal constitutional CNVs, confined placental mosaicism, inherited CNVs, and maternal CNVs.

---

## Documentation Sections

- [Pipeline Architecture](pipeline.md): Data flow, coordinate contracts, and pipeline stages.
- [CLI Reference](cli.md): Command-line options, defaults, input requirements, outputs, and exit codes.
- [Visualization Overview](visualization.md): Self-contained offline HTML genome viewer tracks, clinical gene annotations and bundled catalog provenance, aberrations table, TSV export, controls, and color legends.
- [Architecture & Call Graphs](architecture.md): Module dependency tiers and AST-verified pipeline call-graph DAGs.
- [API Reference](/ccnv/api/ccnv/): Module-by-module Python and compiled Rust API reference.
- [Mathematical Methodology](methodology.md): Statistical models, assumptions, model selections, and constant provenance.
- **Machine-Readable LLM Indexes**: [Site `llms.txt`](/ccnv/llms.txt), [Full Prose `llms-full.txt`](/ccnv/llms-full.txt), and [API `llms.txt`](/ccnv/api/ccnv/llms.txt) (every page also exposes a raw `.md` twin).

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

IUC-compatible Galaxy wrappers (`ccnv_extract`, `ccnv_reference`, `ccnv_ref_qc`, `ccnv_predict`) and ToolShed suite metadata live under `galaxy/`. See the [CLI Reference](cli.md#galaxy-tool-suite) for dataset staging and workflow output details.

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
