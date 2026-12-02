---
title: Mathematical Methodology
description: Statistical models, assumptions, model selections, and constant provenance
---

`ccnv` turns whole-genome sequencing alignments into normalized copy-number calls and prenatal annotations using explicit statistical models, calibrated numerical solvers, and documented constants.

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


## Provenance Taxonomy

Every constant, threshold, and hyperparameter in `ccnv` belongs to one of four provenance tiers:

- **Tier 1 (Statistical & Mathematical Theory)**: Derived from probability distributions, asymptotic efficiency, or numerical analysis (e.g., Gaussian quantiles, Bessel's correction, Huber M-estimation efficiency, Student-$t_4$ IRLS forecast fusion, and `erfc` Gaussian mixture ray marginalization).
- **Tier 2 (Published Literature & Reference Methodology)**: Adopted from peer-reviewed bioinformatics methods, including within-sample reference normalization (Straver et al., 2014; Raman et al., 2019a), DESeq2 median-of-ratios (Anders & Huber, 2010; Love et al., 2014), SeqFF (Kim et al., 2015), PREFACE (Raman et al., 2019b), limma Empirical Bayes (Smyth, 2004), Gavish-Donoho SVHT (Gavish & Donoho, 2014), Stouffer precision pooling (Stouffer et al., 1949; Whitlock, 2005), and calibrated PELT segmentation (Killick et al., 2012; Zhang & Siegmund, 2007).
- **Tier 3 (Genomic Biology & Assembly Coordinates)**: Grounded in human cytogenetics, chromosome structure, or reference assembly coordinates (e.g., pseudoautosomal boundaries, heterochromatic satellite blocks, centromeric gaps, and fetal-maternal cell-free DNA stoichiometry).
- **Tier 4 (Empirical Engineering & Numerical Guardrails)**: Tuned for floating-point stability, solver convergence, memory limits, or outlier clamping across any whole-genome sequencing depth.

```mermaid
flowchart TD
    S1["1. Spatial Discretization, 24-Band Fragmentomics & Mass-Conserving Rebinning"] --> S2["2. 1 Mb Super-Block DESeq2 Depth Scaling & PoissonRegressor Covariate Correction"]
    S2 --> S3["3. Cohort Sex Inference (Non-PAR Dosage & MSY Poisson EM)"]
    S3 --> S4["4. Whitened Gavish-Donoho SVHT PCA & Robust HuberRegressor Projection"]
    S4 --> S5["5. Prototype Graph (M <= 2,048) & Smyth Empirical Bayes squeeze_var Nulls"]
    S5 --> S6["6. Vectorized 2D Prototype Normalization & Depth-Decomposed Precision Weighting"]
    S6 --> S7["7. Pre-Split Euchromatic Pelt + mBIC Segmentation & Dyadic BLUE Integer CN Bayes Factor Calling"]
    S3 --> S8["8. Prenatal Reference: Poisson MSY FFY, Coarsened Logit FFA, Forward RX & Reference-Side 24-Band Fisher Weighting"]
    S8 --> S9["9. Prenatal Inference: 4D Ray-Marginalized SCA, Student-t4 active_ff, Male-Fetus 5 kb chrY & 5-State Origin Engine"]
    S7 --> S9
```

---

## 1. Alignment Filtering, Coordinate Geometry, and Mass-Conserving Rebinning

### 1.1 Binning Geometry and Rebinning Methods

To measure sequencing depth across the genome, `ccnv` divides each chromosome into contiguous, non-overlapping bins of fixed width $w$. For a contig of length $L \in \mathbb{Z}_{\gt 0}$ and bin width $w \in \mathbb{Z}_{\gt 0}$ (`src/ccnv/features/binning.py:bin_intervals`), this produces $N = \lceil L / w \rceil = \lfloor (L + w - 1) / w \rfloor$ zero-based half-open intervals $[s_i, e_i)$ for $i \in \lbrace 0, \dots, N - 1 \rbrace$:

$$
s_i = i \cdot w, \quad e_i = \min((i + 1) w, L)
$$

The terminal bin is truncated to the contig end $L$ so no genomic coordinate extends past the reference sequence. Alignment extraction (`ccnv._core:scan_alignment_bins`, `src/ccnv/extract.py`) streams records once per target contig through compiled Rust `noodles` readers and handles paired-end and single-end reads differently:

- **Properly paired and deduplicated templates (`TLEN > 0`, `TLEN == 0`)**: Counting both mates of a DNA pair would count each molecule twice. `ccnv` skips reads with negative template length (`TLEN < 0`) and skips second-in-pair reads when both mates are mapped with `TLEN == 0` (`!is_mate_unmapped && is_last_segment && !is_first_segment`). Each valid pair (`TLEN > 0`) is placed at its fragment midpoint (nucleosome dyad) $p = \min(L - 1, \text{start} + \lfloor \text{TLEN} / 2 \rfloor)$ in bin $i = \lfloor p / w \rfloor$. In one $O(R)$ pass, `ccnv` fills seven per-bin channels: total fragments (`count: uint32`), paired fragments (`paired_count: uint32`), summed insert lengths (`frag_len_sum: uint64`), short fragments spanning $[80, 150]\text{ bp}$ (`short_frag_count: uint32`), cleavage endpoints at $\text{start}$ and $\min(L - 1, \text{start} + \text{TLEN} - 1)$ (`endpoint_count: uint32`), fragment GC sum (`frag_gc_sum: float32`), and 24 variable-width fragment-length bands covering $[30, 601)\text{ bp}$ in 20 bp, 10 bp, 50 bp, and 201 bp steps (`frag_bands: list<uint32>[24]`). It also records sample-wide $5'$ 4-mer end motifs and 1-bp insert length histograms (`ccnv.fragmentomics`). Kept paired reads with `TLEN == 0` fall back to single-read binning (`count`, `endpoint_count`, `frag_gc_sum`, and $5'$ 4-mers without `TLEN`-based fragmentomic channels). Note that per-bin `short_frag_count` spans $[80, 150]\text{ bp}$, whereas prenatal segment `frag_short_ratio` sums the first 10 bands of `frag_bands` covering $[30, 150)\text{ bp}$.
- **Single-end alignments**: Single-end reads have no insert length, so `ccnv._core:scan_alignment_bins` places each read at its 0-based leftmost coordinate $p = \text{start}_0 \in [0, L)$ (or adds a $5'$ shift when `se_fragment_length > 0`). It fills `count`, `endpoint_count`, `frag_gc_sum`, and $5'$ 4-mer motifs while leaving `paired_count` and `frag_bands` empty (`paired_end = False`).

Samples extracted at one bin width (such as $5\text{ kb}$) often need to be coarsened to match a larger reference grid (such as $100\text{ kb}$ for prenatal autosomal models). Given source intervals $\lbrace [s_i^{\text{src}}, e_i^{\text{src}}) \rbrace_{i=0}^{N-1}$ with counts $\mathbf{c}^{\text{src}} \in \mathbb{R}_{\ge 0}^N$ and target intervals $\lbrace [s_j^{\text{tgt}}, e_j^{\text{tgt}}) \rbrace_{j=0}^{M-1}$ over the same contig length $L = e_{N-1}^{\text{src}} = e_{M-1}^{\text{tgt}}$, proportional interval overlap keeps total read counts unchanged:

$$
c_j^{\text{tgt}} = \sum_{i=0}^{N-1} w_{ij} c_i^{\text{src}}, \quad w_{ij} = \frac{\max\left(0, \min(e_i^{\text{src}}, e_j^{\text{tgt}}) - \max(s_i^{\text{src}}, s_j^{\text{tgt}})\right)}{e_i^{\text{src}} - s_i^{\text{src}}}
$$

`ccnv` uses two rebinning paths in `src/ccnv/features/rebinning.py:rebin_sample_buffers` and `src/ccnv/features/binning.py:rebin_counts`:

1. **Exact Integer-Multiple Coarsening (e.g., $5\text{ kb} \to 100\text{ kb}$)**: When $w_{\text{target}} \gt w_{\text{source}}$ and $w_{\text{target}} \equiv 0 \pmod{w_{\text{source}}}$, each target bin holds an exact integer block of source bins. `rebin_sample_buffers` sums `SampleBuffers` slices directly with `np.add.reduceat` across contig boundaries, keeping all 7 channels (`count`, `paired_count`, `frag_len_sum`, `short_frag_count`, `endpoint_count`, `frag_gc_sum`, and element-wise summed `frag_bands`) without building temporary DataFrames.
2. **General Non-Nested Interval Rebinning**: When target boundaries cut across source bins, `rebin_sample_buffers` and `src/ccnv/features/binning.py:rebin_counts` construct the piecewise-linear cumulative read curve $F^{\text{src}}(x) = \sum_{j: e_j \le x} c_j + c_k \frac{x - s_k}{e_k - s_k}$ at source knots $\mathbf{x}^{\text{src}} = (s_0^{\text{src}}, e_0^{\text{src}}, \dots, e_{N-1}^{\text{src}})$. They evaluate $F^{\text{src}}$ at target knots $\mathbf{x}^{\text{tgt}}$ with `np.interp` and take non-negative first differences `np.maximum(np.diff(F), 0.0)` in $O(N + M)$ time. Upsampling a sample to a finer bin width raises `BinCompatibilityError`. Because splitting bins loses individual fragment lengths and endpoints, non-nested sample rebinning zeroes fragmentomic channels, clears `ccnv.fragmentomics` metadata, and warns when fragmentomic data was present.

General interval count redistribution (`rebin_counts`, `rebin_counts_matrix`) retains fractional `float64` read sums ($\sum_m c_m^{\text{tgt}} = \sum_j c_j^{\text{src}}$). Canonical `.ccnv` Parquet files and raw `SampleBuffers` store `count` as `uint32` (`SAMPLE_SCHEMA 2.0.0`), while Fisher-weighted sample buffers promote `count` to `float64`.

### 1.2 Statistical Assumptions & Failure Modes

- **Uniform Intra-Bin Read Density**: Linear interpolation of $F^{\text{src}}(x)$ assumes reads fall uniformly inside each source bin $[s_i^{\text{src}}, e_i^{\text{src}})$. This holds exactly for nested integer multiples ($5\text{ kb} \to 100\text{ kb}$) and introduces mild boundary smoothing only on non-nested grids.
- **Point-Mass Template Placement**: Placing paired-end fragments at their dyad midpoint (and single-end reads at `start` or a $5'$-shifted offset) prevents one molecule from spanning and inflating two neighboring bins.
- **Matching Reference Assembly**: Rebinning requires equal contig lengths ($e_{N-1}^{\text{src}} = e_{M-1}^{\text{tgt}} = L$). Mismatched intervals or contig layouts raise `InvalidInputError`, `BinCompatibilityError`, `PredictError`, or `ReferenceError`.

### 1.3 Model & Function Selection Rationale

- **Cumulative Knot Interpolation vs. Overlap Matrix**: On human `chr1` at $5\text{ kb}$ ($N \approx 50{,}000$ bins), a dense overlap matrix $\mathbf{W}$ would hold $2.5 \times 10^9$ floats ($\approx 20\text{ GB}$ RAM). Cumulative knot interpolation (`np.cumsum` + `np.interp` + `np.diff`) produces identical results in $\lt 1\text{ MB}$ and $O(N + M)$ time while conserving total read mass.
- **In-Memory `float64` Conservation**: Keeping fractional `float64` counts during in-memory rebinning prevents integer rounding drift prior to normalization.

### 1.4 Constants & Hyperparameters

- `DEFAULT_BIN_SIZE = 5000` (`src/ccnv/models/config.py`): Default $5\text{ kb}$ bin width (**Tier 2** / **Tier 4**). Balances bin-level Poisson shot noise against breakpoint resolution across WGS depths, and coarsens in memory to $100\text{ kb}$ (`prenatal_bin_size = 100000`) for prenatal autosomal and `chrX` models.
- `min_mapping_quality = 1`, `require_proper_pair = True` (`src/ccnv/models/config.py:ReadFilters`): Default minimum Phred MAPQ and paired-end proper-pair gate (**Tier 2**). Drops multi-mapping reads ($\text{MAPQ} = 0$) and discordant chimeric pairs.

---

## 2. Depth Normalization, Low-Coverage Masking, and Covariate Bias Correction

### 2.1 Normalization and Bias Correction Methods

#### 2.1.1 1 Mb Super-Block DESeq2 Compositional Depth Scaling

Raw bin counts $\mathbf{C} \in \mathbb{R}_{\ge 0}^{N \times S}$ across $N$ bins (of nominal width $w$) and $S$ cohort samples cannot be compared directly until sequencing depth is scaled (`src/ccnv/features/cohort.py:estimate_size_factors`, `src/ccnv/stats/superblocks.py:estimate_superblock_scales`). Dividing by total genome-wide read counts fails whenever a sample carries a large aneuploidy: extra reads from trisomy 21, for example, inflate the total-read denominator and push normal diploid chromosomes downward (a 0% breakdown point; Aitchison, 1982; Robinson & Oshlack, 2010).

To keep scaling immune to aneuploid chromosomes, `ccnv` v2 groups unmasked bins into contiguous $1\text{ Mb}$ ($\max(1{,}000{,}000, 10 w)$) super-blocks ($G \approx 3{,}000$ across the human genome). Block read sums $B_{g,s}$ (`np.add.reduceat`) are compared against the cohort arithmetic mean $\bar{B}_g = \mathrm{mean}_s(B_{g,s})$ (a zero-safe variant of the DESeq2 geometric mean reference). Taking the median ratio across positive blocks yields the DESeq2 size factor (Anders & Huber, 2010; Love et al., 2014):

$$
s_s = \mathrm{median}_{g: \bar{B}_g \gt 0}\left(\frac{B_{g,s}}{\bar{B}_g}\right)
$$

Size factors are centered to unit median ($\mathrm{median}(s_s) = 1.0$) while preserving median library depth. During single-sample prediction (`src/ccnv/features/normalization.py:normalize_sample_branch`), test counts are scaled across positive $1\text{ Mb}$ blocks against the fitted baseline expectation $\hat{t}_{0,i}$ (`estimate_superblock_scales`):

$$
s_{\text{test}} = \mathrm{median}_{g: \sum_{i \in g} C_i \gt 0,\, \sum_{i \in g} \hat{t}_{0,i} \gt 0}\left(\frac{\sum_{i \in g} C_i}{\sum_{i \in g} \hat{t}_{0,i}}\right)
$$

Cohort-level low-coverage masking (`src/ccnv/features/cohort.py:mask_low_coverage_per_contig`) evaluates normalized depth per chromosome rather than genome-wide. Within each contig $c$, bins with $T_i / a_i \le 0.05 \cdot \mathrm{median}_{j \in c: T_j \gt 0}(T_j / a_j)$ are masked, so naturally low-copy contigs such as germline male `chrY` or cell-free prenatal `chrY` are never dropped by autosomal coverage thresholds.

#### 2.1.2 Covariate Masking

Assembly gaps (`N` bases) and repetitive regions with poor aligner uniqueness cannot measure copy number reliably. Given GC content $\mathbf{g} \in [0, 1]^N$, ambiguous base flag $\mathbf{n}_{\text{mask}} \in \lbrace \text{true}, \text{false} \rbrace^N$, and mappability $\mathbf{m} \in [0, 1]^N$ (`src/ccnv/io/tracks.py`, `src/ccnv/features/covariates.py:mask_covariates`), a bin $b$ is masked if any of three conditions holds:

1. FASTA GC extraction (`src/ccnv/io/tracks.py:load_gc_track`) finds zero A/C/G/T/U bases or an ambiguous (`N`) fraction exceeding $\tau_N = 0.5$:

$$
\frac{n_{\text{total}}(b) - \left(n_{\text{GC}}(b) + n_{\text{AT}}(b)\right)}{n_{\text{total}}(b)} \gt 0.5
$$

2. Its mappability score is non-finite or below $\tau_{\text{map}}$ (`min_mappability`, default $0.5$): $m_b \lt \tau_{\text{map}}$.
3. Its GC proportion is non-finite or outside $[0, 1]$. Percentage-scaled tracks in $(1, 100]$ with median $\gt 1.0$ are automatically divided by $100.0$ when loaded.

#### 2.1.3 Zero-Inclusive `PoissonRegressor` Covariate Bias Correction

PCR amplification, library capture, and local mappability bend read depth smoothly across bins in a sample-specific way. `ccnv` fits a log-link Poisson generalized linear model (`sklearn.linear_model.PoissonRegressor(alpha=1e-4, max_iter=100)`) for each sample to model and divide out these systematic biases (`src/ccnv/stats/regression.py:build_exogenous_covariate_basis`, `fit_poisson_covariate_trends`). Each covariate track enters the design matrix only if it has $\ge 5$ distinct finite usable values and population SD $\gt 10^{-6}$:

- **GC basis**: On coarse bins ($w \ge 25{,}000\text{ bp}$, `_GC_QUANTILE_MIN_BIN_SIZE = 25_000`), a single mean GC value hides sharp local GC spikes inside a large window. When finite $200\text{ bp}$ GC quantile histograms $\mathbf{Q} \in \mathbb{R}^{N \times 8}$ from FASTA scanning (`ccnv._core:scan_fasta_gc_quantiles`) are present, standardized columns of the first 7 bands ($\mathbf{Q}_{:, 0:7}$, omitting the redundant 8th simplex column) replace mean-GC splines. On finer grids such as $w = 5{,}000\text{ bp}$ ($w \lt 25{,}000\text{ bp}$), 5-knot cubic quantile B-splines (`degree=3, n_knots=5, include_bias=False`) on mean bin GC $\mathbf{g}$ are used instead.
- **Mappability, fragmentomic, and interaction bases**: Standardized quadratic 4-knot mappability B-splines (`degree=2, n_knots=4`), cubic 4-knot pooled cohort mean `ref_frag_len` and `ref_ep_rate` B-splines (`degree=3, n_knots=4`), and product interactions $z_{\text{GC}} \cdot z_{\text{map}}$ and $z_{\text{GC}} \cdot z_{\text{len}}$ are stacked column-wise into the covariate matrix $\mathbf{X}_{\text{cov}} \in \mathbb{R}^{U \times K}$.

Each sample is fitted on a deterministic strided subset of up to $65{,}536$ usable bins **including zero-count bins**. Targets use rate $y_i = C_{i,s} / w_{i,s}$ with `sample_weight` $= w_{i,s} \cdot \gamma_{i,s}$, where $w_{i,s} = s_s a_i$ during cohort training or $a_i \cdot (\mu_i \text{ if } \mu_i \gt 0 \text{ else } 1)$ at single-sample prediction. Starting from an initial rate $r_0$ anchored below the $95$th quantile of raw rates, true CNVs and extreme spikes are stopped from pulling the bias curve: upper outliers are pre-capped at signed Poisson deviance $\tau_0 = 6.0 \max(1.0, \hat{\sigma}_{\text{MAD}}(d))$, followed by up to 2 passes of two-sided deviance Winsorization at $\tau = 3.5 \max(1.0, \hat{\sigma}_{\text{MAD}}(d))$ (solving $u \ln u - u + 1 = \tau^2/(2\mu)$ via Newton–Raphson) and inverse-square damping weights $\gamma_{i,s} = (\tau / |d_i|)^2$:

$$
\min_{\beta_0, \boldsymbol{\beta}} \sum_{i} \gamma_{i,s} \left(w_{i,s} \exp(\beta_0 + \mathbf{x}_i^{\top}\boldsymbol{\beta}) - \tilde{C}_{i,s} (\beta_0 + \mathbf{x}_i^{\top}\boldsymbol{\beta})\right) + \frac{\alpha}{2} \Vert\boldsymbol{\beta}\Vert_2^2
$$

Linear predictors are clipped to $[-20.0, 20.0]$ before exponentiation via batched BLAS `gemm`. This yields `float32` multiplicative expectations $\hat{t}_{i,s} = \max\left(w_{i,s} \exp\left(\mathrm{clip}(\hat{\beta}_0 + \mathbf{x}_i^{\top}\hat{\boldsymbol{\beta}}, -20, 20)\right), 10^{-30}\right)$ without any `[0.20, 5.0]` clamp.

### 2.2 Statistical Assumptions & Failure Modes

- **50% Breakdown Bound**: Median-of-ratios scaling assumes at least half of unmasked $1\text{ Mb}$ super-blocks are copy-neutral, keeping size factors stable even with whole-chromosome aneuploidies (Anders & Huber, 2010; Robinson & Oshlack, 2010).
- **Per-Contig Coverage Independence**: Checking low-coverage dropouts per chromosome protects naturally low-depth contigs such as haploid `chrY` in germline males or cell-free `chrY` in maternal plasma.
- **Poisson Dispersion for Zero Counts**: Log-link Poisson regression handles zero-count bins directly without arbitrary pseudocount offsets, remaining stable down to $0.1\times$ sequencing depth.

### 2.3 Model & Function Selection Rationale

- **DESeq2 Super-Blocks vs. Single-Bin Ratios**: Summing into $1\text{ Mb}$ blocks prevents sparse single-bin zeros at low sequencing depth from destabilizing ratio medians while preserving high aneuploidy resistance.
- **`PoissonRegressor` vs. Gaussian WLS**: The log-link Poisson GLM guarantees strictly positive expected counts $\hat{t}_i \gt 0$ across all bins and matches discrete sequencing count variance.

### 2.4 Constants & Hyperparameters

- `_MAX_N_FRACTION = 0.5` (`src/ccnv/io/tracks.py`): Maximum ambiguous base fraction (**Tier 3** / **Tier 4**). Masks assembly gap bins where $\gt 50$% of bases are `N`.
- `DEFAULT_MIN_MAPPABILITY = 0.5` (`src/ccnv/models/config.py`): Default mappability threshold (**Tier 2** / **Tier 3**). Requires at least 50% uniquely mappable $k$-mers per bin.
- `_MASK_FRACTION = 0.05` (`src/ccnv/features/cohort.py`): Low-coverage cutoff at 5% of positive median contig coverage (**Tier 2** / **Tier 4**).
- `_GC_QUANTILE_MIN_BIN_SIZE = 25_000`, `_POISSON_ALPHA = 1e-4`, `_POISSON_MAX_ITER = 100`, `_POISSON_PRECAP_Z = 6.0`, `_POISSON_WINSOR_Z = 3.5`, `_POISSON_EXP_CLIP = 20.0` (`src/ccnv/stats/regression.py`): Bin-width switch for $200\text{ bp}$ GC quantiles, L2 penalty (**Tier 1**), IRLS iteration cap, two-stage deviance Winsorization cutoffs, and exponential predictor safety clip (**Tier 4**).

---

## 3. Cohort Sex Inference: 2D Non-PAR Dosage & MSY Poisson EM

### 3.1 Sex Classification Methods

#### Germline Mode: 2D Non-PAR/XTR Mappable Dosage Separation (`src/ccnv/features/sex.py:infer_germline_sex_2d`)

Pseudoautosomal regions (PAR1, PAR2) and X-transposed regions (XTR) on `chrX` and `chrY` share sequence homology, so reads cross-map between them and blur sex-chromosome dosage. Excluding these homology regions (`par_xtr_mask`) isolates clean normalized dosages relative to autosomal depth: females cluster near $(d_X \approx 2.0, d_Y \approx 0.0)$ and males near $(d_X \approx 1.0, d_Y \approx 1.0)$. A $4.5\sigma$ MAD ellipse quarantines sex-chromosome aneuploidies (`XO`, `XXY`, `XXX`, `XYY`) so they do not skew sex-branch reference fitting. When samplesheet sex labels are given, the cutoff is calibrated on non-quarantined controls and stored for prediction.

#### Prenatal Mode: MSY Poisson EM Mixture (`src/ccnv/stats/prenatal_math.py:fit_msy_sex_mixture`)

Maternal plasma carries mostly maternal DNA plus a smaller fetal fraction ($f \in [0.02, 0.30]$). A male fetus sheds `chrY` fragments into plasma, whereas a female fetus yields only trace misaligned background reads on `chrY`. Prior to sex labeling, `fit_prenatal_models` selects bins in the male-specific region of the Y chromosome (MSY) with `mappability >= 0.80` whose 25th-percentile sample rate satisfies $q_{0.25}(C_{b,\cdot}/E_{b,\cdot}) \le 0.15$ (falling back to `mappability >= 0.50` or all `chrY` bins if empty). A 2-component depth-aware Poisson mixture model is fitted via expectation-maximization (up to 50 iterations, tolerance $10^{-6}$, with a final E-step recomputing `p_male` and log-likelihood $\ell_2$ at the final M-step parameters). Declaring bimodal separation requires $\Delta\mathrm{BIC}_{2 \text{ vs } 1} \gt 6.0$, $\hat{\delta}_{\text{male}} \gt 0.01$, and $0.05 \le \hat{\pi}_{\text{male}} \le 0.95$; ambiguous samples inside $p_{\text{male}} \in (0.02, 0.98)$ are quarantined.

---

## 4. Between-Sample Latent Bias Removal: Whitened SVHT PCA & HuberRegressor Projection

### 4.1 Latent Wave Removal Methods

#### 4.1.1 Variance-Whitened SVHT PCA

Even after correcting GC and mappability, sequencing cohorts retain recurring genome-wide depth patterns ("genomic waves", Diskin et al., 2008) driven by replication timing, chromatin state, and library preparation. Principal component analysis (PCA) across control samples captures these shared waves so they can be removed from new test samples (`src/ccnv/stats/pca.py:fit_whitened_pca`).

First, `fit_whitened_pca` estimates an outlier-clipped capture rate $\mu_i \in [10^{-4}, 10^4]$ per usable bin across two $3\sigma$-inlier passes relative to $E_{0,i,s} = s_s \hat{t}_{i,s} \mu_i$ (`pca_mean`). Raw log-ratios in sparse low-count bins fluctuate widely from Poisson shot noise and would hijack PCA unless equalized to uniform noise variance. Multiplying log-ratios by $\sqrt{s_s \hat{t}_{i,s} \mu_i + 0.5}$ stabilizes variance across depths before clipping twice to $\pm 3.0$ around the row mean (`_WINSOR_Z_CLIP = 3.0`) and centering:

$$
Z_{i,s}^{\text{raw}} = \ln\left(\frac{C_{i,s} + 0.5}{s_s \hat{t}_{i,s} \mu_i + 0.5}\right) \sqrt{s_s \hat{t}_{i,s} \mu_i + 0.5}
$$

When $S \le U$, symmetric eigendecomposition (`scipy.linalg.eigh`) decomposes the chunk-accumulated $S \times S$ sample Gram matrix $\mathbf{G}_{\text{sym}} = \frac{1}{2}(\tilde{\mathbf{Z}}^{\top}\tilde{\mathbf{Z}} + \tilde{\mathbf{Z}}\tilde{\mathbf{Z}}^{\top})$ (matching singular values $s_k = \sqrt{\lambda_k}$); when $S \gt U$, thin SVD decomposes $\tilde{\mathbf{Z}}$ directly. Row centering removes one degree of freedom, leaving effective rank $S_{\text{eff}} = \max(0, S - 1)$. To separate genuine technical waves from random Poisson noise without hand-tuning, Gavish-Donoho optimal singular value hard thresholding (SVHT; Gavish & Donoho, 2014) sets the threshold $\tau_{\text{SVHT}}$ for unknown noise variance, with deterministic sign orientation (`svd_flip`):

$$
\beta = \frac{\min(S_{\text{eff}}, U)}{\max(S_{\text{eff}}, U)}, \qquad \omega(\beta) = 0.56\beta^3 - 0.95\beta^2 + 1.82\beta + 1.43, \qquad \tau_{\text{SVHT}} = \omega(\beta)\mathrm{median}_{k}(s_k)
$$

$$
P = \mathrm{clip}\left(\vert \lbrace k : s_k \gt \max(\tau_{\text{SVHT}}, 10^{-12}) \rbrace \vert, \quad 0, \quad \min(P_{\max}(S), S - 2, U - 1)\right)
$$

By default, $P_{\max}(S) = \min(60, \max(5, \lfloor S / 5 \rfloor))$ unless overridden via `--pca-components`.

#### 4.1.2 Single-Sample Robust PCA Projection via `HuberRegressor`

When projecting a new sample onto reference wave loadings, real CNVs (such as a trisomy or large deletion) create extreme residuals. Ordinary least-squares regression would pull the technical wave toward those CNVs and partially erase them. Instead, `project_huber_pca_wave` (`src/ccnv/stats/pca.py`, invoked by `src/ccnv/features/normalization.py:normalize_sample_branch`) projects whitened log residuals $y_{\text{fit}, i} = \ln\left(\frac{C_i + 0.5}{e_{0,i} + 0.5}\right)\sqrt{e_{0,i} + 0.5}$ (where $e_{0,i} = s_{\text{test}} \hat{t}_i \mu_i$) onto reference loadings $\mathbf{V}_P$ (filtering eigenvalues $\gt 10^{-8}\max(\lambda_{\max}, 1)$) using L2-regularized Huber M-estimation (`HuberRegressor(fit_intercept=False, alpha=1e-4, epsilon=1.35, max_iter=200)`), which down-weights CNV outliers. Reconstructing across unmasked bins divides back by $\sqrt{e_{0,i} + 0.5}$ and clamps the log-wave at `LOG_WAVE_CLIP = 4.0`:

$$
\hat{\lambda}_i = e_{0,i} \exp\left(\mathrm{clip}\left(\frac{\mathbf{V}_{P, i}^{\top} \hat{\mathbf{c}}}{\sqrt{e_{0,i} + 0.5}}, \; -4.0, \; 4.0\right)\right) \gt 0
$$

---

## 5. Prototype Graph (`M <= 2,048`) & Depth-Decomposed Empirical Bayes Null Modeling

### 5.1 Prototype Graph and Overdispersion Methods

#### 5.1.1 Prototype Graph Construction

Within-sample reference normalization (Straver et al., 2014; Raman et al., 2019a) compares each genomic bin against reference bins on *other* chromosomes that share matching coverage behavior. Comparing every bin to all $\sim 500{,}000$ bins in a genome would consume excessive memory and time, so `ccnv` compresses reference bins into at most $2{,}048$ representative clusters called prototypes (`src/ccnv/stats/neighbors.py:build_whitened_subspace_features`, `fit_prototype_graph`).

Each usable bin is embedded into standardized signal-subspace coordinates by scaling its unit-norm PCA loading $\mathbf{V}_{P, p}$ by $\sqrt{U} \sqrt{\max(0, s_p^2 - \hat{\sigma}_{\text{MP}}^2)/\max(s_1^2, 10^{-12})}$ (or $\ln \mu_i$ when $P = 0$) and appending standardized `gc`, `mappability`, and (when present) `ref_frag_len` and `ref_ep_rate`. `sklearn.cluster.MiniBatchKMeans(n_clusters=M, random_state=0, batch_size=min(8192, max(256, U)))` partitions usable bins into $M = \min(2048, U, \max(8, \lfloor U / 64 \rfloor))$ prototypes. `scipy.spatial.KDTree` links each bin $i$ to its $k=4$ nearest global prototypes $\lbrace \pi_{i,1}, \dots, \pi_{i,4} \rbrace$ with normalized inverse-distance weights:

$$
w_{i,r} = \frac{(d_{i,r} + 10^{-6})^{-1}}{\sum_{m=1}^4 (d_{i,m} + 10^{-6})^{-1}}
$$

During baseline evaluation (`evaluate_loco_prototype_baseline` and `compute_loco_prototype_support`), strict leave-one-contig-out (LOCO) donor exclusion is enforced. For any bin on contig $c$, each prototype's ratio comes solely from prototype members on other contigs $c' \ne c$ (falling back to global off-contig median or leave-self-out median on single-contig inputs), ensuring an aneuploid chromosome never normalizes against itself.

#### 5.1.2 Depth-Decomposed Empirical Bayes Biological Overdispersion

Bin-to-bin read variation comes from two sources: random Poisson counting error ("shot noise", which decreases at higher sequencing coverage) and residual biological/technical scatter ("biological overdispersion", which persists at any depth). Separating these two terms allows a reference trained on one coverage depth to calibrate variance accurately on samples sequenced deeper or shallower.

Across all $S$ cohort samples, `calibrate_prototype_dispersion` computes LOCO prototype baselines $b_{i,s}$ (`(c+0.5)/(lam+0.5)` medians calibrated per sample to unit median) and exact Jensen-debiased $\log_2$ residuals (`exact_poisson_log2_jensen_bias` $J_{\log_2}(\lambda_{\text{eff},i,s})$):

$$
R_{i,s} = \log_2\left(\frac{C_{i,s} + 0.5}{\hat{\lambda}_{i,s} b_{i,s} + 0.5}\right) - J_{\log_2}(\hat{\lambda}_{i,s} b_{i,s})
$$

Total cohort variance is estimated in variance-stabilizing Anscombe $3/8$ space (`_winsorized_anscombe_mean_and_var` at $\pm 3.5 \max(\hat{\sigma}_{\text{shot}, i, s}^{(A)}, \hat{\sigma}_{\text{MAD}})$ using persisted per-(bin, sample) expected depths $\lambda_{\text{eff}, i, s} = \hat{\lambda}_{i,s} b_{i,s}$, where $\hat{\sigma}_{\text{shot}, i, s}^{(A)} = \sqrt{\max(0.25 \kappa_{\text{frag}, i}, \; \kappa_{\text{frag}, i} \frac{(\lambda_{\text{eff}, i, s} + 0.5)^2}{\lambda_{\text{eff}, i, s} + 0.375} V_{\ln}(\lambda_{\text{eff}, i, s}))}$ prevents ultra-low-depth zero-count bins from collapsing MAD scales, with degrees of freedom $d_{\text{EB}} = \max(1, S - 1 - P)$), converted back to $\log_2$ ratios prior to SSE accumulation, and divided by the Kish LOCO prototype variance inflation factor $F_{\text{LOCO}, i} = 1 + \frac{\pi}{2 K_{\text{eff}, i}}$ to give $v_{\text{tot}, i} = \widehat{\mathrm{Var}}_s^{\text{win}}(R_{i,s}) / F_{\text{LOCO}, i}$. Shot-noise variance averages the exact discrete Poisson log-variance table `exact_poisson_log_variance` ($V_{\ln}(\lambda) = \mathrm{Var}(\ln(\mathrm{Pois}(\lambda) + 0.5))$) over all $(i, s)$ expected counts $\hat{\lambda}_{i,s} b_{i,s}$, scaled by the compound-Poisson dispersion factor $\kappa_{\text{frag}, i}$:

$$
v_{\text{shot}, i} = \frac{\kappa_{\text{frag}, i}}{(\ln 2)^2} \frac{1}{S}\sum_{s=1}^S V_{\ln}(\hat{\lambda}_{i,s} b_{i,s}), \qquad \phi_0 = \max\left(0, \; (\ln 2)^2 \mathrm{median}_{i \in \mathcal{V}}(v_{\text{tot}, i} - v_{\text{shot}, i})\right)
$$

Setting total prior variance $s_{0,i}^2 = \max(v_{\text{shot}, i} + \phi_0 / (\ln 2)^2, 10^{-12})$, Smyth's Empirical Bayes shrinkage (`squeeze_var`, Smyth, 2004) pulls the dimensionless variance ratios $v_{\text{tot}, i} / s_{0,i}^2$ ($\mathrm{df} = d_{\text{EB}}$) toward the cohort prior into posterior ratios $w_{\text{post}, i}$, storing biological overdispersion in natural-$\log^2$ units (`REFERENCE_SCHEMA 2.0.0`, column `bio_dispersion`):

$$
\tilde{\phi}_i = (\ln 2)^2 \max\left(0, \; s_{0,i}^2 w_{\text{post}, i} - v_{\text{shot}, i}\right)
$$

---

## 6. Iterative Within-Sample Normalization & Precision Weighting

### 6.1 Single-Sample Normalization and Variance Weighting

During single-sample prediction (`src/ccnv/features/normalization.py:normalize_sample_branch`), per-bin prototype baselines $\hat{b}_i$ are evaluated via LOCO weighted medians across $k = 4$ nearest off-contig prototypes. Whenever at least $20$ unmasked bins and $8$ calibrated donors are available, these baselines are recentered using the Half-Sample Mode (HSM). Next, up to `mask_repeats` ($3$) outlier-masking passes partition unmasked bins into contiguous blocks of size $\min(100, \max(4, \lfloor U / 16 \rfloor))$ (for $U \ge 16$), exclude any block with standardized sum $\vert Z_{\text{block}} \vert \gt 3.5$, and refit the sample's `HuberRegressor` (`alpha = 1e-4`, `epsilon = 1.35`) PCA wave solely across surviving neutral blocks. Finally, raw LOCO $\log_2$ ratios undergo HSM biweight recentering $\hat{\Delta}_{\text{HSM}}$ over blocks of size $\min(50, \max(12, \lfloor U / 48 \rfloor))$, yielding centered ratios $\tilde{r}_i = r_{i,\text{raw}} - \hat{\Delta}_{\text{HSM}}$ and effective expected counts $\hat{\lambda}_{\text{eff}, i} = \hat{\lambda}_i \hat{b}_i \cdot 2^{\hat{\Delta}_{\text{HSM}}}$.

To give deep, low-variance bins stronger influence during breakpoint detection, `ccnv` estimates per-bin test variance $\sigma_{i,\text{test}}^2$. This combines shrunk compound-Poisson fragment dispersion $\tilde{\kappa}_{\text{CP}, i} = \frac{C_i \kappa_{\text{frag}, i} + 10 \kappa_{\text{prior}}}{C_i + 10}$ (`shrink_kish_kappa`, where weighted bin $\kappa_{\text{frag}, i} = \frac{\sum_{j \in i} w_j^2}{\sum_{j \in i} w_j} \gt 0$), exact discrete Poisson log-variance $\mathrm{Var}_{\text{Pois}}(\ln(C_i + 0.5))$, reference biological overdispersion $\tilde{\phi}_i$, Kish LOCO median variance inflation $(1 + \frac{\pi}{2 K_{\text{eff}, i}})$, and adjacent-pair MAD variance scaling $\hat{\tau}_{\text{sample}} \in [0.7, 2.5]$ (`estimate_adjacent_dispersion_tau`):

$$
\sigma_{i,\text{test}}^2 = \hat{\tau}_{\text{sample}}^2 \left[ \frac{\tilde{\kappa}_{\text{CP}, i} \mathrm{Var}_{\text{Pois}}(\ln(C_i + 0.5)) + \tilde{\phi}_i}{(\ln 2)^2} \right] \left(1 + \frac{\pi}{2 K_{\text{eff}, i}}\right)
$$

Bin Z-scores subtract the reference-calibrated bin offset $\mu_{0, i}$ (`null_mean`) via $Z_i = (\tilde{r}_i - \mu_{0, i}) / \sigma_{i,\text{test}}$. Inverse-variance precision weights equal $p_i = \sigma_{i,\text{test}}^{-2}$ for cohort references; flat FASTA references further scale weights by prototype-distance quality factors $\mathrm{clip}(d_{\text{med}} / \max(d_i, d_{\text{med}} / 20), 0.05, 20.0)$.

---

## 7. Pre-Split Euchromatic Pelt Segmentation, Dyadic BLUE Scoring, and Integer CN Bayes Factors

### 7.1 Segmentation, Scoring, and Calling Methods

#### 7.1.1 Calibrated Pelt Change-Point Optimization with mBIC Penalty

Centromeres and large heterochromatic blocks span megabases of unmappable sequence, so true CNVs should never bridge across them. `ccnv` splits each chromosome at masked gaps $\gt 2\text{ Mb}$ into independent euchromatic arm blocks before searching for breakpoints. Within each arm block, the compiled Rust PELT kernel `ccnv._core.pelt_weighted_l2` (`crates/ccnv-core/src/pelt.rs`, called by `src/ccnv/stats/segmentation.py:_find_breakpoints` with `min_size=2`, `jump=1`) finds exact optimal change-points minimizing precision-weighted squared error. It runs in linear expected time using mean-shifted $O(1)$ prefix sums with Neumaier compensated summation and exact pruning under a modified BIC (mBIC) penalty (Zhang & Siegmund, 2007; Killick et al., 2012):

$$
\beta_c = \gamma \cdot 2 \max(\hat{\kappa}_c, 1) \ln(\max(U_{\text{block}}, 3))
$$

Here $\hat{\kappa}_c$ is the contig-level 1-bin variance inflation from `estimate_dyadic_inflation(..., scales=(1,))`, and $\gamma$ is the penalty multiplier (`--penalty`, default `1.0`).

#### 7.1.2 Post-Pelt Step-Detrended Dyadic Multi-Scale BLUE Segment Scoring

Even after PCA wave removal, neighboring bins often exhibit weak positive correlation along chromosomes. Ignoring that spatial autocorrelation underestimates variance across long segments, inflating Z-scores by $\sqrt{N_S}$ and triggering false-positive calls.

To measure true multi-scale background correlation, `ccnv` first subtracts the segment mean from bin Z-scores inside any segment with $n_k \ge 2$ and $|\sum_{i \in S_k} Z_i| \ge 5.0 \sqrt{n_k}$ so true CNVs do not inflate null noise. Next, monotonic dyadic variance inflation $\hat{\kappa}_c(L)$ is measured on Winsorized $[-2.5, 2.5]$ residuals across window sizes $L \in \{1, 4, 16, 64, 256, 1024\}$ and log-interpolated to segment span $N_S$. For standard inverse-variance segments (`poisson_pooled = False`), the Gauss-Markov Best Linear Unbiased Estimator (BLUE) Z-score and segment variance add shared baseline calibration variance $\sigma_{\text{base}, \log_2}^2$:

$$
\sigma_S^2 = \frac{\hat{\kappa}_c(N_S)}{\sum_{i \in S} p_i} + \sigma_{\text{base}, \log_2}^2, \qquad Z_{\text{BLUE}}(S) = \frac{\sum_{i \in S} \sqrt{p_i} \tilde{Z}_i}{\sigma_S \sum_{i \in S} p_i}
$$

When raw counts and baseline expectations are pooled (`poisson_pooled = True`, used for prenatal male-fetus $5\text{ kb}$ `chrY`), segment ratios $R_S$ and variance inflation $V_{\text{inf}} = \max(1, \frac{\sum_{i \in S} w_{0,i}}{\sum_{i \in S} p_i})$ use exact discrete Poisson moments over summed counts $C_S$, neutral expected counts $\hat{\lambda}_S$, and maternal background $E_{\text{bg}, S}$, yielding Jacobian-propagated $\sigma_S^2$ and count-space $Z_{\text{BLUE}}$:

$$
\sigma_S^2 = \frac{\hat{\kappa}_c(N_S) V_{\text{inf}} \mathrm{Var}_{\text{Pois}}(\ln(C_S + 0.5))}{(\ln 2)^2} + \left(\frac{\hat{\lambda}_S}{\hat{\lambda}_S + 0.5}\right)^2 \sigma_{\text{base}, \log_2}^2
$$

$$
Z_{\text{BLUE}}(S) = \frac{C_S - \hat{\lambda}_S}{\sqrt{\hat{\kappa}_c(N_S) V_{\text{inf}} \max(\hat{\lambda}_S, 0.25) + \left((\hat{\lambda}_S - E_{\text{bg}, S})\ln 2\right)^2 \sigma_{\text{base}, \log_2}^2}}
$$

#### 7.1.3 Discrete Integer Copy-Number Bayes Factors

A large Z-score confirms a shift from baseline, but calling discrete germline CNVs also tests how strongly the segment's total read count favors an altered integer copy number over diploid neutrality. Discrete integer Bayes factors run whenever `mode == "germline"` or `baseline_ploidy == 1` (diploid `prenatal` autosomal segments pass instead to the 5-state prenatal origin engine in Section 9.4). Calling an event requires $|Z_{\text{BLUE}}| \ge z_{\text{threshold}}$, BH-FDR $q \le 0.05$, and log-Bayes factor $\ln \mathrm{BF}_{CN \ne CN_0} \gt 2.0$ across diploid alternatives $CN \in \{0, 1, 3, 4\}$ ($CN_0 = 2$) or haploid male alternatives $CN \in \{0, 2, 3\}$ ($CN_0 = 1$ on `male_sex` and prenatal male-fetus `prenatal_ffy`).

Given observed counts $C_S$, expected neutral baseline $\hat{\lambda}_S$, maternal background $E_{\text{bg}, S}$, and floored segment variance $\sigma_{\text{eval}}^2 = \max(\sigma_S^2, 10^{-4})$, compound-Poisson clustering scales down effective independent counts by $K_{\text{eff}} = \max(1, \kappa_S)$ (where $\kappa_S = \hat{\kappa}_c(N_S) V_{\text{inf}}$ for pooled counts and $\kappa_S = \hat{\kappa}_c(N_S)$ otherwise), giving $(C_{\text{eff}}, \hat{\lambda}_{\text{eff}}, E_{\text{bg, eff}}) = (C_S, \hat{\lambda}_S, E_{\text{bg}, S}) / K_{\text{eff}}$. Cluster-adjusted overdispersion $\alpha_S = \max(0, (\ln 2)^2 \sigma_{\text{eval}}^2 - K_{\text{eff}} \hat{\lambda}_S^{-1})$ defines the Negative-Binomial likelihood ratio (which reduces smoothly to Poisson when $\alpha_S \le 10^{-12}$, and falls back to Gaussian $\log_2$-ratios only when raw counts are absent):

$$
\ln \mathrm{BF}_{CN} = \ln P_{\text{NB}}\left(C_{\text{eff}} \mid \mu_{\text{eff}, CN}, \alpha_S\right) - \ln P_{\text{NB}}\left(C_{\text{eff}} \mid \hat{\lambda}_{\text{eff}}, \alpha_S\right), \qquad \mu_{\text{eff}, CN} = \frac{\mu_{CN}}{K_{\text{eff}}}
$$

For diploid and zero-background haploid segments, expected state counts are $\mu_{CN} = \max(10^{-3}, \frac{CN}{CN_0}\hat{\lambda}_S)$, with homozygous deletions ($CN=0$) evaluated at $0.01 \hat{\lambda}_S$ background expectation. When maternal background $E_{\text{bg}, S} \gt 0$ exists on haploid male `chrY`, $\mu_0 = \max(E_{\text{bg}, S}, 0.01 \hat{\lambda}_S)$ and $\mu_k = E_{\text{bg}, S} + k(\hat{\lambda}_S - E_{\text{bg}, S})$. Using one discrete count likelihood avoids double-counting evidence between $C_S$ and $R_S$ and resolves homozygous deletions ($CN=0$) down to $0.1\times$ depth.

---

## 8. Prenatal Multi-Resolution Fetal Fraction & Reference-Side 24-Band Fisher Weighting

In `--mode prenatal`, `fit_msy_sex_mixture` separates male-fetus from female-fetus controls (recomputing final posteriors from converged M-step mixture parameters and setting `yfrac_threshold` above female controls), then calibrates four independent fetal fraction estimators and deconvolves fetal and maternal fragment-size distributions.

### 8.1 Closed-Form Poisson MSY `FFY` with Autosomal Exposure Calibration

Because a pregnant mother carries no `chrY` sequence of her own, cell-free `chrY` depth relative to autosomal depth directly measures fetal fraction $f$ in male pregnancies once spurious mapping background and per-sample GC bias are accounted for. For each $5\text{ kb}$ bin $b$ on `chrY`, normalized GC multipliers $g_b = \max(\text{gc}_b, 10^{-4}) / \mathrm{median}(\text{gc})$ preserve valid zero-GC intervals (`gc >= 0`). Neutral autosomal-scaled diploid exposure $e_b = r_{\text{auto}, 5\text{k}} a_b m_b g_b^{\hat{\beta}_{\text{GC}}}$ uses a sample-specific autosomal GC exponent $\hat{\beta}_{\text{GC}} \in [-3, 3]$ fit by zero-inclusive (`c >= 0`) 12-step damped 1D Newton-Raphson Poisson profile MLE (`fit_sample_gc_exponent`).

Clean male-specific Y (MSY) bins must satisfy $\text{mappability} \ge 0.80$ and Empirical Bayes female background $\lambda_{\text{bg}, b} \le 0.05$; extreme ampliconic arrays ($\eta_b = 2^{\text{null\_mean}_b} \gt 3.5$ or non-finite male yield) are masked during `prenatal_ffy` fitting. Female background $\lambda_{\text{bg}, b} = (\hat{\lambda}_{\text{bg, prior}} + \sum_{s \in F} C_{b,s}) / (1.0 + \sum_{s \in F} e_{b,s})$ shrinks toward the pooled female baseline $\hat{\lambda}_{\text{bg, prior}} = \max(\sum_{s \in F, b} C_{b,s} / \max(\sum_{s \in F, b} e_{b,s}, 1.0), 10^{-4})$. Origin-constrained inverted regression $\kappa_{\text{cal}} = (\sum_s f_{\text{target}, s}^2) / (\sum_s \hat{f}_{\text{raw}, s} f_{\text{target}, s})$ calibrates `ffy_slope` without errors-in-variables attenuation (`fit_poisson_msy_ffy`). Over clean MSY bins, male fetal fraction and its analytical standard error follow closed-form Poisson MLE:

$$
\hat{f}_{\text{FFY}} = \kappa_{\text{cal}} \frac{2\left(\sum_{b \in \text{MSY}} C_b - \sum_{b \in \text{MSY}} e_b \lambda_{\text{bg}, b}\right)}{\sum_{b \in \text{MSY}} e_b}, \qquad \sigma_{\text{FFY}} = \kappa_{\text{cal}} \frac{2\sqrt{\max\left(\sum_{b \in \text{MSY}} C_b, 1\right)}}{\sum_{b \in \text{MSY}} e_b}
$$

### 8.2 Forward-Calibrated `chrX` Dosage Regression (`FFX`) & Nested-CV `FFA` Error

A male fetus has one fewer `chrX` copy than the mother, reducing maternal plasma `chrX` dosage in proportion to fetal fraction $f$. Using covariate-normalized non-PAR `chrX` ratio-of-sums $R_X$ (`compute_covariate_chrx_ratio`, falling back to zero-inclusive Haldane $+0.5$ Jensen-debiased $100\text{ kb}$ ratios from `compute_100k_profiles` when covariates are absent), `fit_forward_ffx_model` regresses $R_X$ against `XX` ($f=0$) and `XY` ($f=\hat{f}_{\text{FFY}}$) controls. This yields intercept $\hat{\alpha}_0$ and slope $\hat{\alpha}_1$, giving $\hat{f}_{\text{FFX}} = 2(\hat{\alpha}_0 - R_X)/\hat{\alpha}_1$ when $\hat{\alpha}_1 \lt 0$.

For female pregnancies (where `chrY` and `chrX` provide no fetal-fraction signal), autosomal `FFA` predicts fetal fraction from genome-wide read-depth distribution shifts across $100\text{ kb}$ bins (Kim et al., 2015; Raman et al., 2019b). `FFA` trains convex logit-link `RidgeCV`/`ElasticNetCV` weights on the full cohort while measuring out-of-fold error $\sigma_{\text{FFA}}$ strictly via nested 5-fold `KFold` cross-validation refitting `pca_irlba_numpy` inside each fold (`fit_prenatal_models`).

### 8.3 Reference-Side 24-Band Fisher Read Weighting & `FF_size` Ensemble

Placental cell-free DNA fragments are shorter on average ($\sim 143\text{ bp}$) than maternal cell-free DNA ($\sim 167\text{ bp}$) and show distinct $10.4\text{ bp}$ nucleosomal periodicity (Lo et al., 2010; Straver et al., 2016). Up-weighting shorter fragment bands increases the effective fetal fraction for CNV calling, and fragment-size profiles also predict fetal fraction directly (`FF_size`).

Maternal fragment density $\hat{p}_M(L)$ is estimated from female controls (or autosomal profiles), and `deconvolve_fetal_maternal_densities` isolates pure fetal density $\hat{p}_F(L)$: empirical `chrY` fetal spectra subtract autosomal-scaled female Y-background ($\sum_{\text{male}} N_{\text{auto}} / \max(\sum_{\text{female}} N_{\text{auto}}, 1)$), incorporate unlabeled male controls (`~isfinite(ff)`) when Y signal exceeds background (`y_anchor_males`), initialize $\hat{p}_F^{(0)} = 0.5(\hat{p}_{F,\text{auto}} + \hat{p}_{Y,\text{anchor}})$ when Y anchor counts exceed $100$, and apply equal-mass `chrY` M-step stabilization across eligible males. Reference-side Fisher read weights are collapsed onto the $24$ variable-width fragment bands ($[30, 600]\text{ bp}$), clipped to $[0.25, 3.0]$, and normalized by scalar bisection `alpha_star` ($\sum_{b=1}^{24} p_{M, b} w_b^{\ast} = 1$) so neutral maternal depth stays unchanged (`compute_band_fisher_weights`):

$$
w_b^{\ast} = \mathrm{clip}\left(\alpha^{\ast} \frac{p_{F, b}}{f_0 p_{F, b} + (1 - f_0) p_{M, b}}, \quad 0.25, \quad 3.0\right)
$$

Under Fisher read weighting, true fetal fraction $f$ maps cleanly via first moments $\mu_F = \sum_b p_{F,b} w_b^{\ast}$ and $\mu_M = \sum_b p_{M,b} w_b^{\ast} = 1$:

$$
f_{\text{eff}}^{(w)}(f) = \frac{f \mu_F}{(1 - f)\mu_M + f \mu_F}
$$

Separately, a 36-feature standardized logit-link ensemble (`RidgeCV`/`ElasticNetCV`) predicts `FF_size` from size-aligned 24-band fractions, short-fragment ratio ($[80, 150]\text{ bp}$), $5'$-end motif summary, and regularized empirical log-likelihood ratio ($x_{28}$, with raw fragment count floored at `1.0`).

---

## 9. Prenatal Single-Sample Inference: 4D Ray-Marginalized SCA, Student-`t4` Fusion, Twin Stoichiometry, Male-Fetus `chrY` Normalization & 5-State Origin Engine

### 9.1 4D erfc Ray-Marginalized SCA Classifier

Each sex chromosome karyotype (`XX`, `XY`, `XO`, `XXX`, `XXY`, `XYY`) traces a straight ray $\mathbf{y} = \mathbf{a}_k f$ in $(\Delta_X, f_Y)$ space as fetal fraction $f$ rises, while autosomal `FFA` and `FF_size` anchor $f$ independently of sex chromosomes (Mazloom et al., 2013; Bianchi et al., 2015). `classify_sca_ray_4d` computes closed-form `erfc` Gaussian mixture ray marginals across observed entries of $(\Delta_X^{\text{trimmed}}, \hat{f}_{\text{FFY}}, \hat{f}_{\text{FFA}}, \hat{f}_{\text{size}})$ paired with clinical priors (`_FEMALE_SCA_PRIORS` when `fetal_sex == "F"`, `_MALE_SCA_PRIORS` when `fetal_sex == "M"`) and a `chrX` fragment-origin log-likelihood gate (`chrx_llr_fetal`).

Female-fetus samples pass `ffy=None` so absent/background Y counts drop the Y axis rather than pulling estimates toward zero (`_evaluate_sca_and_active_ff`). Each ray marginal adds the 1D Euclidean Hausdorff arc-length Jacobian $+\ln \max(\lVert \mathbf{a}_k \rVert_2, 10^{-12})$. When an explicit zero boundary `ffy == 0.0` meets a zero-Y ray ($a_{k, Y} = 0$), the $\chi^2_{0.999}$ compatibility check lowers effective degrees of freedom by 1, flagging conflicting measurements as `DISCORDANT_MIXED`.

### 9.2 Precision-Weighted Student-`t4` IRLS Active FF Fusion & 2-Fetus Twin Stoichiometry (`classify_twin_pregnancy`)

Combining independent fetal fraction estimates narrows uncertainty, but a fetal aneuploidy or batch shift can pull one estimator off course. Heavy-tailed Student-$t_4$ IRLS fusion down-weights an outlying estimator so concordant channels set the final fetal fraction.

Concordant estimators fuse into $(\hat{f}_{\text{active}}, \sigma_{f_{\text{active}}})$ over up to `max_iter = 25` IRLS steps under a Student-$t_4$ likelihood (observation variance floor $10^{-4}$, output standard-error floor $0.005$). Final uncertainty is set conservatively to $\max(\sigma_{\text{Birge}}, \sigma_{\text{curv}})$, where the Birge ratio scales dispersion $\sigma_{\text{Birge}} = \max(1, \sqrt{\chi_w^2 / \max(n - 1, 1)}) \sigma_w$ and observed Student-$t_4$ Fisher curvature $\mathcal{I}_{\text{obs}} = \sum_i \sigma_i^{-2} (1 - r_i^2/\nu) / (1 + r_i^2/\nu)^2$ sets $\sigma_{\text{curv}} = \mathcal{I}_{\text{obs}}^{-1/2}$ whenever $\mathcal{I}_{\text{obs}} \gt 0.25 \sum_i w_i$. If autosomal `FFA` weights are heavily shrunk ($\lVert \mathbf{w}_{\text{olm}} \rVert_2 \lt 0.10$) and an independent fetal-fraction channel ($\hat{f}_{\text{size}}$ or male $\hat{f}_{\text{FFY}}$) exists, `effective_ffa_sigma` inflates $\sigma_{\text{FFA}}$ to $\max(\sigma_{\text{FFA}}, 0.25\sqrt{0.10 / \max(\lVert \mathbf{w}_{\text{olm}} \rVert_2, 0.01)}, 0.005)$ so intercept-dominated `FFA` predictions do not skew fusion.

In twin gestations, `FFA` and `FF_size` measure total fetal fraction $F_{\text{total}} = f_1 + f_2$, while `chrY` and `chrX` reflect only male fetuses. Alongside singleton SCA calling, `classify_twin_pregnancy` evaluates 2-fetus twin sex pairs `FF` ($f_Y = 0$, $\Delta_X \approx 0$), `FM` ($f_Y = f_M \approx \frac{1}{2} F_{\text{total}}$, $\Delta_X \approx -\frac{1}{2} f_M$), and `MM` ($f_Y = f_{M,1} + f_{M,2} = F_{\text{total}}$, $\Delta_X \approx 0$). On the male-positive branch under autosomal/size support $F_{\text{auto}}$, opposite-sex `FM` mixes a midpoint Gaussian (75% weight, SD $\sqrt{\sigma_Y^2 + (0.5\sigma_{\text{auto}})^2 + (0.12 F_{\text{auto}})^2}$) and an exchange-symmetric uniform $[0.15 F_{\text{auto}}, 0.85 F_{\text{auto}}]$ component (25% weight, width $0.70 F_{\text{auto}}$) against concordant `MM` ($\mathcal{N}(F_{\text{auto}}, \sigma_Y^2 + \sigma_{\text{auto}}^2)$). It uses $55/45$ `FM`/`MM` priors under `--twins` and $25/75$ priors in automatic detection (requiring `p_fm > 0.80`, `chrX` concordance, and $0.25 F_{\text{auto}} \le \hat{f}_{\text{FFY}} \lt F_{\text{auto}}$). On the female-fetus (`fetal_sex == "F"`) branch, `classify_twin_pregnancy` evaluates a unified Gaussian Y-upper-bound plus `chrX` log-likelihood across `FF` ($r=0$), discrete weighted `FM` grid $(0.15, 0.30, 0.50, 0.70, 0.85)$, and `MM` ($r=1$), apportioning residual male-carrying posterior mass via $\mathrm{expit}(\ell_{\text{FM}} - \ell_{\text{MM}})$. When resolved as `("F", "M")` twin with `DISCORDANT_MIXED` 4D SCA call, SCA re-evaluates in 2D $(\Delta_X, \hat{f}_{\text{FFY}})$ under `_MALE_SCA_PRIORS`, while `active_ff` tracks $F_{\text{total}} = f_M + f_F$ with `male_ff = hat_ffy` and `female_ff = F_total - male_ff`.

### 9.3 Male-Fetus 5 kb `chrY` Normalization (`normalize_prenatal_chry`)

Because maternal plasma carries zero constitutional `chrY` copies, normalizing a male-fetus sample against a fixed-FF `male_sex` prototype branch would shift $\log_2 R$ away from zero whenever sample fetal fraction differs from the cohort average. Female-fetus (`fetal_sex == "F"`, separated via `yfrac_threshold`) plasma carries only spurious background reads and omits `chrY` (`normalize_prenatal_chry` returns `None`).

Over `clean_msy_bins` intersected with unmasked `prenatal_ffy` rows, `predict.run` computes autosomal-scaled diploid exposure $e_b = r_{\text{auto}, 5\text{k}} a_b m_b g_b^{\hat{\beta}_{\text{GC}}} \gt 0$ and Empirical Bayes per-bin MSY relative yield $\eta_b = 2^{\text{null\_mean}_b}$. To prevent `FFY` from canceling out `47,XYY` or large MSY deletions/duplications (`del(Y)`, `idic(Y)`), `resolve_chry_anchor_ff` anchors 1-copy MSY depth $f$ to `male_ff` in `FM` twins (bounded by `active_ff`) and switches to intact $80\text{ kb}$ MSY blocks or off-`chrY` fusion whenever `FFY` diverges. When Fisher band weights (`kappa_frag`) are active, background scaling uses $s_{\text{bg}} = \frac{\mu_M}{(1 - f_{\text{tot}})\mu_M + f_{\text{tot}}\mu_F}$ and $f \to f_{\text{eff}}^{(w)}$ ($f_{\text{tot}} = \text{active\_ff}$ in `FM` twins, $f$ otherwise); unweighted samples use $s_{\text{bg}} = 1$:

$$
\hat{\lambda}_b = e_b \left(s_{\text{bg}} \max(\lambda_{\text{bg}, b}, 0) + \eta_b \frac{f}{2 \kappa_{\text{cal}}}\right)
$$

Per-bin $\log_2$ ratios apply exact discrete Poisson Jensen bias correction (`exact_poisson_log2_jensen_bias`), while pooled PELT segments evaluate pooled segment ratios $R_S$ in Section 7.1.2 so `47,XYY` centers near $\log_2 R \approx +1.0$ (flagged `SCA_DISCORDANT`) and focal MSY deletions shift strongly negative even at shallow depths:

$$
r_b = \log_2\left(\frac{C_b + 0.5}{\hat{\lambda}_b + 0.5}\right) - \mathrm{bias}_{\text{Jensen}}(\hat{\lambda}_b)
$$

Per-bin variance combines shot noise $\sigma_{\text{shot, base}, b}^2 = \tilde{\kappa}_{\text{CP}, b} \mathrm{Var}_{\text{Pois}}(\ln(C_b + 0.5)) / (\ln 2)^2$ (with shrunk compound-Poisson dispersion $\tilde{\kappa}_{\text{CP}, b} \gt 0$), `prenatal_ffy` Empirical Bayes biological overdispersion (`bio_dispersion`), adjacent-bin MAD dispersion guard $\hat{\tau}_Y \in [1.0, 2.5]$, and lower-tail Poisson deviance inflation (`apply_lower_tail_deviance_floor`), flooring shot-noise SD $\sigma_{\text{shot}, b} = \max(\hat{\tau}_Y \sigma_{\text{shot, base}, b}, \; \hat{\tau}_Y \sqrt{\tilde{\kappa}_{\text{CP}, b}} |r_b| / \sqrt{D_{\text{Pois}}(C_b; \hat{\lambda}_b)})$ when $C_b \lt \hat{\lambda}_b$ before adding biological overdispersion independently in quadrature $\sigma_{0, b} = \sqrt{(\hat{\tau}_Y \sigma_{\text{bio}, b})^2 + \sigma_{\text{shot}, b}^2}$ (variance floored at $10^{-12}$) for PELT breakpoint detection. Segment BLUE scoring then propagates baseline calibration uncertainty $\sigma_{\text{base}, \log_2}^2 = (\sigma_f / (\max(f, 0.02)\ln 2))^2$ alongside step-detrended dyadic inflation and haploid ($CN_0 = 1$) cluster-adjusted Negative-Binomial Bayes factor calling ($\ln \mathrm{BF}_{CN \ne 1} \gt 2.0$).

### 9.4 5-State Self-Referenced Coupled Depth + Dirichlet-Multinomial Origin Engine

In NIPT, a copy-number shift on an autosome or `chrX` may come from a fetal constitutional variant, confined placental mosaicism, or a maternal copy-number variant. Because fetal/placental fragments are shorter than maternal fragments, combining read-depth stoichiometry with the segment's 24-band fragment length spectrum separates five biological origins (`classify_segment_origin_5state`).

For each autosomal or `chrX` segment, 16-node Gauss-Legendre quadrature couples continuous copy-number depth (using the exact Möbius derivative $\frac{df_{\text{dep}}}{df_{\text{bio}}} = \frac{f_{\text{dep}}(1 - f_{\text{dep}})}{\max(f_{\text{bio}}(1 - f_{\text{bio}}), 10^{-6})}$ to propagate Fisher-weighted depth uncertainty) with 24-band Dirichlet-Multinomial fragment length likelihoods (`align_histogram(p_ref, -sizing_shift_bp)` collapsed to 24 bands):

1. `FETAL_CONSTITUTIONAL`: Pure fetal heterozygous gain/loss ($CN_{\text{fet}} \in \{1, 3\}$, maternal $CN_{\text{mat}} = 2$), evaluated via normalized discrete marginalization $\mathrm{logsumexp}(\ell_{F_k}) - \ln K$ across both concordant-twin $F_{\text{total}}$ and single-fetus candidate fractions when `twin_min_ff` is set in twin pregnancies.
2. `PLACENTAL_MOSAIC`: Confined placental mosaicism ($0 \lt f_{\text{mosaic}} \lt f_{\text{active}}$), scanning its peak over a 17-point joint depth + Dirichlet-Multinomial grid (`_integrate_mosaic_state` when segment band counts exceed zero) and integrating uniformly over $[m_{\text{low}}, m_{\text{high}}]$ with normalized log-prior $-\ln(m_{\text{high}} - m_{\text{low}})$ in `mosaic_ff` space (plus shared twin occupancy penalty $-\ln K$ matching `FETAL_CONSTITUTIONAL`).
3. `MATERNAL_UNINHERITED`: Maternal constitutional gain/loss not transmitted to the fetus ($CN_{\text{mat}} \in \{1, 3\}$, $CN_{\text{fet}} = 2$).
4. `MATERNAL_AND_FETAL_INHERITED`: Shared maternal and fetal constitutional alteration ($CN_{\text{mat}} = CN_{\text{fet}} \in \{1, 3\}$).
5. `MATERNAL_MOSAIC`: Maternal somatic or clonal mosaicism ($0 \lt m_{\text{mat}} \lt 1$) integrated identically via the 17-point joint depth + Dirichlet-Multinomial peak scan with normalized uniform log-prior $-\ln(m_{\text{high}} - m_{\text{low}})$.

Segments whose maximum posterior probability is below $0.80$ are called `INDETERMINATE`, while neutral segments and gonosomal `SCA_DISCORDANT` or concordant whole-`chrX` `46,XY` hemizygous segments keep `None`. Euploid whole-gonosome `SCA_DISCORDANT` annotation sums direction-matched called bins across centromere-split arms (`called_x_by_dir[call] >= 0.75 * total_x_bins` on `chrX`, treating concordant whole-`chrX` hemizygous losses in `46,XY` as non-discordant, and `called_y_by_dir[call] >= 0.75 * total_y_bins` on `chrY`, while focal `46,XY` `chrX` calls evaluate self-centered hemizygous stoichiometry $B_0 = 2 - f$ via `fetal_baseline_cn = 1`). Twin analytical limits of detection (`lod_ff_35mb`, `lod_ff_3mb`) are scaled and capped to `[0.0, 1.0]` before saving to `<prefix>.ccnv.predict_qc.json`.

---

## 10. Reference Quality Control (`ref-qc`) Statistical Thresholds

`src/ccnv/qc/reference.py` audits reference branches over unmasked valid prototypes $\mathcal{V}$, normalizing prototype `mean_distance` by $\sqrt{\max(P + C, 1)}$ before checking distance spread, low-prototype rates (`p_low`), usable `chrY` bin fractions, and prenatal model summaries.

Verdict escalation follows strict severity order $\texttt{PASS} (0) \lt \texttt{WARN} (1) \lt \texttt{FAIL} (2)$:

- **Autosomal & Female Sex Branches**: `FAIL` if $\vert\mathcal{V}\vert = 0$ or $\sigma_{\bar{d}} \gt 10.0$; `WARN` if $\sigma_{\bar{d}} \gt 2.0$, outlier bins exceed $1.0$%, or low-prototype bins exceed $p_{\text{low}} \gt 0.005$.
- **Male Sex Branch**: `FAIL` if $\vert\mathcal{V}\vert = 0$, $\mu_{\bar{d}} \gt 10.0$, usable `chrY` bins $\lt 20.0$% (including $0$%), or `chrY` $\mu_{\bar{d}} \gt 100.0$; `WARN` if $\mu_{\bar{d}} \gt 2.0$, $p_{\text{out}} \gt 1.0$%, $p_{\text{low}} \gt 0.005$, usable `chrY` bins $\lt 50.0$%, or `chrY` $\mu_{\bar{d}} \gt 5.0$.
- **Prenatal Reference Summary**: Records `usable_autosomal_bins` (`prenatal_autosomal`), `informative_ffy_bins` (`prenatal_ffy`), `yfrac_threshold`, and `female_chrx_ratio_std` under the top-level `prenatal` QC key.
- **Flat FASTA Reference**: Sets overall verdict to at least `WARN` because empirical cohort noise models and sex branches are absent.

---

## 11. Master Registry of Constants & Methodological Scope

### 11.1 Master Registry of Constants & Hyperparameters

| Constant / Parameter | Value | Source Location | Tier | Mathematical / Biological Rationale |
| :--- | :--- | :--- | :--- | :--- |
| `DEFAULT_BIN_SIZE` | `5000` bp | `src/ccnv/models/config.py` | Tier 2 / Tier 4 | Default WGS bin width balancing Poisson count noise vs. spatial resolution |
| `prenatal_bin_size` | `100000` bp | `src/ccnv/models/config.py` | Tier 2 | 20x coarsened resolution for `FFA` and `FFX` |
| `min_mapping_quality` | `1` | `src/ccnv/models/config.py` | Tier 2 | Excludes multi-mapping reads ($\text{MAPQ}=0$) |
| `DEFAULT_MIN_MAPPABILITY` | `0.5` | `src/ccnv/models/config.py` | Tier 2 / Tier 3 | Requires $\ge 50$% uniquely mappable $k$-mers per bin |
| `_MAX_N_FRACTION` | `0.5` | `src/ccnv/io/tracks.py` | Tier 3 / Tier 4 | Masks bins with $\gt 50$% ambiguous reference bases (`N`) |
| `_MASK_FRACTION` | `0.05` | `src/ccnv/features/cohort.py` | Tier 2 / Tier 4 | Masks bins with $\le 5$% of positive median contig coverage |
| `_GC_QUANTILE_MIN_BIN_SIZE` | `25,000` bp | `src/ccnv/stats/regression.py` | Tier 2 / Tier 4 | Switches bin regression from B-spline to 200 bp GC quantile + interaction basis |
| `PoissonRegressor` `alpha` | `1e-4` | `src/ccnv/stats/regression.py` | Tier 1 | L2 penalty for zero-inclusive log-link Poisson covariate regression |
| `_POISSON_PRECAP_Z` / `_POISSON_WINSOR_Z` | `6.0` / `3.5` (2 passes) | `src/ccnv/stats/regression.py` | Tier 1 / Tier 4 | Two-stage Anscombe and deviance residual winsorization bounds in GLM fitting |
| `HuberRegressor` `epsilon` / `alpha` | `1.35` / `1e-4` | `src/ccnv/stats/pca.py` | Tier 1 | 95% Gaussian asymptotic efficiency with mild L2 regularization |
| `LOG_WAVE_CLIP` | `4.0` | `src/ccnv/stats/pca.py` | Tier 4 | Caps projected natural-log PCA technical wave ($\exp(\pm 4)$) |
| `_POISSON_EXP_CLIP` | `[-20.0, 20.0]` | `src/ccnv/stats/regression.py` | Tier 4 | Natural-log linear predictor clamp in `PoissonRegressor` without ratio bounds |
| `min_cohort_size` | `10` | `src/ccnv/models/config.py` | Tier 2 / Tier 4 | Minimum control samples required to fit reference PCA and prototype graphs |
| `min_sex_group_size` | `5` | `src/ccnv/models/config.py` | Tier 2 / Tier 4 | Minimum samples per sex required to build `female_sex` / `male_sex` branches |
| SVHT coefficients | `(0.56, -0.95, 1.82, 1.43)` | `src/ccnv/stats/pca.py` | Tier 2 | Gavish-Donoho optimal singular value hard threshold polynomial |
| `pca_components` | `None` (cap `60`) | `src/ccnv/models/config.py` | Tier 2 / Tier 4 | Optional hard cap on principal components per branch (dynamic SVHT when `None`) |
| `NUM_PROTOTYPES_PER_BIN` ($k$) | `4` | `src/ccnv/models/schemas.py` | Tier 2 / Tier 4 | Nearest off-contig global prototypes stored per bin in Prototype Graph |
| `prototype_count` ($M$) | `min(2048, U, max(8, U // 64))` | `src/ccnv/stats/neighbors.py` | Tier 4 | MiniBatch K-Means prototype count bounding reference graph memory |
| `squeeze_var` `d0` bounds | `[1e-8, 1e8]`, cap `1e6` | `src/ccnv/stats/neighbors.py` | Tier 4 | Root-finding bounds for Smyth Empirical Bayes log-variance shrinkage |
| `_TAU_MIN` / `_TAU_MAX` | `[0.7, 2.5]` (`[1.0, 2.5]` `chrY`) | `src/ccnv/features/normalization.py` | Tier 4 | Empirical adjacent-pair MAD variance scaling bounds |
| Flat-FASTA distance weight clamp | `[0.05, 20.0]` | `src/ccnv/features/normalization.py` | Tier 4 | Clamps flat-FASTA inverse-distance weights to bounded dynamic range |
| `penalty` ($\gamma$) | `1.0` | `src/ccnv/models/config.py` | Tier 2 / Tier 4 | Breakpoint penalty multiplier for mBIC in `ccnv._core.pelt_weighted_l2` |
| `DEFAULT_MAX_BLACKLIST_GAP` | `2,000,000` bp | `src/ccnv/stats/segmentation.py` | Tier 3 | Splits segments across unmapped centromeres and heterochromatic gaps $\gt 2\text{ Mb}$ |
| `z_threshold` | `3.0` | `src/ccnv/models/config.py` | Tier 1 / Tier 2 | Default segment calling threshold ($\vert Z_{\text{BLUE}} \vert \ge 3.0$) |
| `ln_bf_threshold` | `2.0` | `src/ccnv/stats/segmentation.py` | Tier 1 | Discrete integer copy-number Bayes factor threshold ($\ln \mathrm{BF} \gt 2.0$, variance floor `1e-4`) |
| MSY mappability / bg gates | `>= 0.80` / `<= 0.05` | `src/ccnv/stats/prenatal_math.py` | Tier 3 / Tier 4 | Clean male-specific `chrY` bin selection criteria |
| `effective_ffa_sigma` threshold | `0.10` (`norm < 0.10`) | `src/ccnv/stats/prenatal_math.py` | Tier 2 | Inflates `FFA` sigma when L2 norm of `olm_weights` collapses |
| `classify_twin_pregnancy` auto `FM` gate | `0.80` (`[0.15, 0.85]` uniform) | `src/ccnv/stats/prenatal_math.py` | Tier 2 | Minimum auto-detection `FM` twin posterior paired with exchange-symmetric `[0.15, 0.85]` prior mix, `chrX` concordance, and `FFY` ratio check |
| `FRAG_MIN_LEN` / `FRAG_MAX_LEN` | `30` / `600` bp | `src/ccnv/stats/fragmentomics.py` | Tier 2 / Tier 3 | Physical cell-free DNA insert size bounds (571 1 bp bins, 24 variable bands) |
| Fisher weight clip & $f_0$ | `[0.25, 3.0]`, $f_0 = 0.08$ | `src/ccnv/stats/fragmentomics.py` | Tier 1 / Tier 4 | Depth-conserving fragment length score weight bounds (`sum p_M * w* = 1`) |
| `origin_posterior_threshold` / `whole_x_call`, `whole_y_call` | `0.80` / `0.75` | `src/ccnv/features/prenatal_origin.py` | Tier 1 | Posterior gate for 5-state origin call and whole-gonosome (`chrX`/`chrY`) imbalance threshold |
| `min_fetal_fraction_warning` | `0.04` | `src/ccnv/models/config.py` | Tier 2 / Tier 3 | Clinical 4% lower limit of fetal fraction warning threshold |

### 11.2 Methodological Assumptions & Known Statistical Limitations

1. **Exchangeable Residual Assumption in Empirical Bayes Variance Shrinkage**: `squeeze_var` treats unmasked bins as independent variance draws given $s_0^2$, ignoring short-range spatial correlation when estimating prior degrees of freedom $d_0$; post-segmentation dyadic $\hat{\kappa}_c(N_S)$ compensates at segment scale.
2. **Working-Independence PELT Cost**: `ccnv._core.pelt_weighted_l2` minimizes bin-wise weighted squared error rather than an autoregressive covariance model, relying on post-PELT step-detrended dyadic BLUE inflation $\hat{\kappa}_c(N_S)$ to control segment false positives under local waves.
3. **Poisson Dispersion in Covariate GLMs**: `PoissonRegressor` fits a multiplicative log-link mean while winsorizing deviance residuals under Poisson dispersion rather than estimating separate Negative-Binomial shape parameters per bin.
4. **Twin vs. Placental Mosaic Identifiability**: In discordant twins carrying subchromosomal events at unequal fractions $f_1 \ne f_2$, depth alone cannot separate low-fraction fetal trisomy from confined placental mosaicism (`PLACENTAL_MOSAIC`), making fragment-length separation via `frag_llr_size` dependent on sufficient fragment count and accurate `sizing_shift_bp` calibration.
5. **Single-End Read Resolution**: Samples extracted from single-end alignments lack insert sizes ($L$) and paired dyads, disabling fragmentomic dispersion weighting ($\tilde{\kappa}_{\text{CP}} = 1$), `FF_size`, Fisher read weighting, and 24-band fragment-length likelihoods in prenatal origin calling.
6. **Non-Nested Rebinning Channel Loss**: Converting between incompatible bin widths (such as $100\text{ kb} \to 120\text{ kb}$) redistributes `count` by linear cumulative interpolation while zeroing fragmentomic channels and dropping `ccnv.fragmentomics` metadata, disabling size-based prenatal inference until re-extracted from BAM/CRAM.
7. **Control-Cohort Calibration Scope**: Within-sample LOCO normalization and prenatal `FFY`/`FFX`/`FF_size` models learn biases present in the control panel (`min_cohort_size >= 10`); batch-specific shear shifts outside trained quantiles rely on test-time `HuberRegressor` PCA wave projection and `sizing_shift_bp` alignment.

---

## 12. Complete Academic & Library Reference Bibliography

### 12.1 Peer-Reviewed Scientific References

1. **Aitchison, J. (1982).** The statistical analysis of compositional data. *Journal of the Royal Statistical Society: Series B (Methodological)*, 44(2), 139–160. https://doi.org/10.1111/j.2517-6161.1982.tb01195.x
2. **Aitken, A. C. (1935).** IV. On Least Squares and Linear Combinations of Observations. *Proceedings of the Royal Society of Edinburgh*, 55, 42–48. https://doi.org/10.1017/S0370164600014346
3. **Anders, S., & Huber, W. (2010).** Differential expression analysis for sequence count data. *Genome Biology*, 11(10), R106. https://doi.org/10.1186/gb-2010-11-10-r106
4. **Anscombe, F. J. (1948).** The transformation of Poisson, binomial and negative-binomial data. *Biometrika*, 35(3/4), 246–254. https://doi.org/10.1093/biomet/35.3-4.246
5. **Bates, J. M., & Granger, C. W. J. (1969).** The combination of forecasts. *Operational Research Quarterly*, 20(4), 451–468. https://doi.org/10.1057/jors.1969.103
6. **Benjamini, Y., & Speed, T. P. (2012).** Summarizing and correcting the GC content bias in high-throughput sequencing. *Nucleic Acids Research*, 40(10), e72. https://doi.org/10.1093/nar/gks001
7. **Bentley, J. L. (1975).** Multidimensional binary search trees used for associative searching. *Communications of the ACM*, 18(9), 509–517. https://doi.org/10.1145/361002.361007
8. **Beyer, K., Goldstein, J., Ramakrishnan, R., & Shaft, U. (1999).** When is "nearest neighbor" meaningful? In *Database Theory: ICDT'99* (pp. 217–235). Springer. https://doi.org/10.1007/3-540-49257-7_15
9. **Bianchi, D. W., Parsa, S., Bhatt, S., Halks-Miller, M., Kurtzman, K., Sehnert, A. J., & Swanson, A. (2015).** Fetal sex chromosome testing by maternal plasma DNA sequencing: clinical laboratory experience and biology. *Obstetrics & Gynecology*, 125(2), 375–382. https://doi.org/10.1097/AOG.0000000000000637
10. **Candès, E. J., Li, X., Ma, Y., & Wright, J. (2011).** Robust principal component analysis? *Journal of the ACM*, 58(3), Article 11. https://doi.org/10.1145/1970392.1970395
11. **de Boor, C. (1978).** *A Practical Guide to Splines*. Springer-Verlag. https://doi.org/10.1007/978-1-4612-6333-3
12. **Diskin, S. J., Li, M., Hou, C., Yang, S., Glessner, J., Hakonarson, H., Bucan, M., Maris, J. M., & Wang, K. (2008).** Adjustment of genomic waves in signal intensities from whole-genome SNP genotyping platforms. *Nucleic Acids Research*, 36(19), e126. https://doi.org/10.1093/nar/gkn556
13. **Gavish, M., & Donoho, D. L. (2014).** The optimal hard threshold for singular values is $4/\sqrt{3}$. *IEEE Transactions on Information Theory*, 60(8), 5040–5053. https://doi.org/10.1109/TIT.2014.2323359
14. **Golub, G. H., Heath, M., & Wahba, G. (1979).** Generalized cross-validation as a method for choosing a good ridge parameter. *Technometrics*, 21(2), 215–223. https://doi.org/10.1080/00401706.1979.10489751
15. **Hastie, T., & Tibshirani, R. (1990).** *Generalized Additive Models*. Chapman & Hall/CRC. https://doi.org/10.1201/9780203743829
16. **Huber, P. J. (1964).** Robust estimation of a location parameter. *The Annals of Mathematical Statistics*, 35(1), 73–101. https://doi.org/10.1214/aoms/1177703732
17. **Huber, P. J. (1981).** *Robust Statistics*. John Wiley & Sons. https://doi.org/10.1002/0471725250
18. **Hudecova, I., Sahota, D., Heung, M. M., Jin, Y., Lee, W. S., Leung, T. Y., Lo, Y. M. D., & Chiu, R. W. (2014).** Maternal plasma fetal DNA fractions in pregnancies with low and high risks for fetal chromosomal aneuploidies. *PLOS ONE*, 9(2), e88484. https://doi.org/10.1371/journal.pone.0088484
19. **Killick, R., Fearnhead, P., & Eckley, I. A. (2012).** Optimal detection of changepoints with a linear computational cost. *Journal of the American Statistical Association*, 107(500), 1590–1598. https://doi.org/10.1080/01621459.2012.737745
20. **Kim, S. K., Hannum, G., Geis, J., Tynan, J., Hogg, G., Zhao, C., Jensen, T. J., & Ehrich, M. (2015).** Determination of fetal DNA fraction from the plasma of pregnant women using sequence read counts. *Prenatal Diagnosis*, 35(8), 810–815. https://doi.org/10.1002/pd.4615
21. **Lipták, T. (1958).** On the combination of independent tests. *Magyar Tudományos Akadémia Matematikai Kutató Intézetének Közleményei*, 3, 171–197.
22. **Lo, Y. M. D., Chan, K. C. A., Sun, H., Chen, E. Z., Jiang, P., Lun, F. M. F., Zheng, Y. W., Leung, T. Y., Lau, T. K., Cantor, C. R., & Chiu, R. W. (2010).** Maternal plasma DNA sequencing reveals genome-wide genetic and mutational profiles of the fetus. *Science Translational Medicine*, 2(61), 61ra91. https://doi.org/10.1126/scitranslmed.3001720
23. **Love, M. I., Huber, W., & Anders, S. (2014).** Moderated estimation of fold change and dispersion for RNA-seq data with DESeq2. *Genome Biology*, 15(12), 550. https://doi.org/10.1186/s13059-014-0550-8
24. **Maneewongvatana, S., & Mount, D. M. (1999).** Analysis of approximate nearest neighbor searching with clustered point sets. *Data Structures, Near Neighbor Searches, and Methodology: Fifth and Sixth DIMACS Implementation Challenges*, 59, 105–123.
25. **Marchenko, V. A., & Pastur, L. A. (1967).** Distribution of eigenvalues for some sets of random matrices. *Mathematics of the USSR-Sbornik*, 1(4), 457–483. https://doi.org/10.1070/SM1967v001n04ABEH001994
26. **Mazloom, A. R., Džakula, Ž., Oeth, P., Wang, H., Jensen, T., Tynan, J., McCullough, R., Saldivar, J. S., Ehrich, M., van den Boom, D., Bombard, A., & Deciu, C. (2013).** Noninvasive prenatal detection of sex chromosomal aneuploidies by sequencing circulating cell-free DNA from maternal plasma. *Prenatal Diagnosis*, 33(6), 591–597. https://doi.org/10.1002/pd.4127
27. **Nilsen, G., Liestøl, K., Van Loo, P., Vollan, H. K. M., Eide, M. B., Rueda, O. M., Chin, S. F., Russell, R., Baumbusch, L. O., Caldas, C., Børresen-Dale, A. L., & Lingjærde, O. C. (2012).** Copynumber: efficient algorithms for single- and multi-track copy number segmentation. *BMC Genomics*, 13, 591. https://doi.org/10.1186/1471-2164-13-591
28. **Olshen, A. B., Venkatraman, E. S., Lucito, R., & Wigler, M. (2004).** Circular binary segmentation for the analysis of array-based DNA copy number data. *Biostatistics*, 5(4), 557–572. https://doi.org/10.1093/biostatistics/kxh008
29. **Owen, A. B. (2007).** A robust hybrid of lasso and ridge with the elastic net. *The Annals of Applied Statistics*, 1(1), 18–44. https://doi.org/10.1214/07-AOAS104
30. **Raman, L., Dheedene, A., De Smet, M., Van Dorpe, J., & Menten, B. (2019a).** WisecondorX: improved copy number detection for routine shallow whole-genome sequencing. *Nucleic Acids Research*, 47(4), 1605–1614. https://doi.org/10.1093/nar/gky1263
31. **Raman, L., Baetens, M., De Smet, M., Dheedene, A., Van Dorpe, J., & Menten, B. (2019b).** PREFACE: in silico pipeline for accurate cell-free fetal DNA fraction prediction. *Prenatal Diagnosis*, 39(10), 925–933. https://doi.org/10.1002/pd.5508
32. **Rice, J. (1984).** Bandwidth choice for nonparametric regression. *The Annals of Statistics*, 12(4), 1215–1230. https://doi.org/10.1214/aos/1176346788
33. **Robinson, M. D., & Oshlack, A. (2010).** A scaling normalization method for differential expression analysis of RNA-seq data. *Genome Biology*, 11(3), R25. https://doi.org/10.1186/gb-2010-11-3-r25
34. **Rosset, S., Zhu, J., & Hastie, T. (2004).** Boosting as a regularized path to a maximum margin classifier. *Journal of Machine Learning Research*, 5, 941–973.
35. **Skaletsky, H., Kuroda-Kawaguchi, T., Minx, P. J., Cordum, H. S., Hillier, L., Brown, L. G., Repping, S., Pyntikova, T., Ali, J., Bieri, T., Chinwalla, A., Delehaunty, A., Delehaunty, K., Du, H., Fewell, G., Fulton, L., Fulton, R., Graves, T., Kuo, D. E., ... Page, D. C. (2003).** The male-specific region of the human Y chromosome is a mosaic of discrete sequence classes. *Nature*, 423(6942), 825–837. https://doi.org/10.1038/nature01722
36. **Smyth, G. K. (2004).** Linear models and empirical Bayes methods for assessing differential expression in microarray experiments. *Statistical Applications in Genetics and Molecular Biology*, 3(1), Article 3. https://doi.org/10.2202/1544-6115.1027
37. **Stouffer, S. A., Suchman, E. A., DeVinney, L. C., Star, S. A., & Williams, R. M. Jr. (1949).** *The American Soldier: Adjustment During Army Life* (Vol. 1). Princeton University Press.
38. **Straver, R., Sistermans, E. A., Holstege, H., Visser, A., Oudejans, C. B. M., & Reinders, M. J. T. (2014).** WISECONDOR: detection of fetal aberrations from shallow sequencing maternal plasma based on a within-sample comparison scheme. *Nucleic Acids Research*, 42(5), e31. https://doi.org/10.1093/nar/gkt992
39. **Straver, R., Oudejans, C. B., Sistermans, E. A., & Reinders, M. J. (2016).** Calculating the fetal fraction for noninvasive prenatal testing based on genome-wide nucleosome profiles. *Prenatal Diagnosis*, 36(7), 614–621. https://doi.org/10.1002/pd.4816
40. **Truong, C., Oudre, L., & Vayatis, N. (2020).** Selective review of offline change point detection methods. *Signal Processing*, 167, 107299. https://doi.org/10.1016/j.sigpro.2019.107299
41. **Whitlock, M. C. (2005).** Combining probability from independent tests: the weighted Z-method is superior to Fisher's approach. *Journal of Evolutionary Biology*, 18(5), 1368–1373. https://doi.org/10.1111/j.1420-9101.2005.00917.x
42. **Wood, S. N. (2017).** *Generalized Additive Models: An Introduction with R* (2nd ed.). Chapman and Hall/CRC. https://doi.org/10.1201/9781315370279
43. **Zhang, N. R., & Siegmund, D. O. (2007).** A modified Bayes information criterion with applications to the analysis of comparative genomic hybridization data. *Biometrics*, 63(1), 22–32. https://doi.org/10.1111/j.1541-0420.2006.00662.x
44. **Zou, H., & Hastie, T. (2005).** Regularization and variable selection via the elastic net. *Journal of the Royal Statistical Society: Series B (Statistical Methodology)*, 67(2), 301–320. https://doi.org/10.1111/j.1467-9868.2005.00503.x

### 12.2 Python Library & Algorithmic Documentation

- **Polars DataFrames & Expressions**: [Polars Official Documentation](https://docs.pola.rs/), covering [`read_csv`](https://docs.pola.rs/api/python/stable/reference/api/polars.read_csv.html), [`DataFrame.with_columns`](https://docs.pola.rs/api/python/stable/reference/dataframe/api/polars.DataFrame.with_columns.html), and [`DataFrame.write_csv`](https://docs.pola.rs/api/python/stable/reference/dataframe/api/polars.DataFrame.write_csv.html).
- **SciPy Linear Algebra, Spatial, Signal, & Image Kernels**: [`scipy.linalg.svd`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.svd.html), [`scipy.linalg.eigh`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.eigh.html), [`scipy.spatial.KDTree`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.KDTree.html) (multi-threaded spatial nearest neighbor queries), [`scipy.ndimage.gaussian_filter1d`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.gaussian_filter1d.html), and [`scipy.signal.detrend`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.detrend.html).
- **SciPy Special, Optimization, & Statistical Functions**: [`scipy.special.digamma`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.digamma.html), [`scipy.special.polygamma`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.polygamma.html), [`scipy.special.gammaln`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.gammaln.html), [`scipy.special.erf`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.erf.html), [`scipy.special.erfc`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.erfc.html), [`scipy.special.log_ndtr`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.log_ndtr.html), [`scipy.special.logit`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.logit.html), [`scipy.special.expit`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.expit.html), [`scipy.optimize.brentq`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.brentq.html), [`scipy.optimize.minimize_scalar`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.minimize_scalar.html), [`scipy.stats.poisson`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.poisson.html), and [`scipy.stats.chi2`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.chi2.html).
- **Scikit-Learn Estimators & Model Selection**: [`sklearn.linear_model.HuberRegressor`](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.HuberRegressor.html), [`sklearn.linear_model.PoissonRegressor`](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.PoissonRegressor.html), [`sklearn.linear_model.ElasticNetCV`](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.ElasticNetCV.html), [`sklearn.linear_model.RidgeCV`](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.RidgeCV.html), [`sklearn.preprocessing.SplineTransformer`](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.SplineTransformer.html), [`sklearn.decomposition.PCA`](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html), [`sklearn.cluster.MiniBatchKMeans`](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.MiniBatchKMeans.html), [`sklearn.model_selection.KFold`](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.KFold.html), and [`sklearn.utils.extmath.svd_flip`](https://scikit-learn.org/stable/modules/generated/sklearn.utils.extmath.svd_flip.html).
- **Compiled Rust Core (`ccnv._core`)**: [`PyO3`](https://pyo3.rs/) native bindings wrapping [`noodles`](https://docs.rs/noodles) (BAM/CRAM/FASTA/BGZF/Tabix/CSI), [`bigtools`](https://docs.rs/bigtools) (BigWig), and the weighted-L2 PELT solver [`ccnv._core.pelt_weighted_l2`](/ccnv/api/ccnv/_core/#ccnv._core.pelt_weighted_l2) (parity-checked against `ruptures` in `dev` tests).
