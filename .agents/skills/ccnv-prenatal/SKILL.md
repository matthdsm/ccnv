---
name: ccnv-prenatal
description: Use when working on ccnv --mode prenatal, fetal fraction estimation (FFY, FFX, FFA, FF_size), sex chromosome aneuploidy (SCA) or --twins calling, fragmentomics or 5' cleavage motifs, maternal/fetal/placental origin classification, or prenatal reference QC.
---

# ccnv Prenatal Mode Reference

`--mode prenatal` extends the `reference`, `ref-qc`, and `predict` stages with fetal fraction estimation, sex chromosome aneuploidy (SCA) and twin stoichiometry calling, male `chrY` MSY normalization, and 5-state maternal/fetal/placental origin classification.

## Hard Invariants

- Strict symmetric `mode == ref_meta.mode` validation between reference and prediction.
- `male_sex` CNV branch is omitted in `--mode prenatal`; `chrX` is normalized against the diploid `XX` (`female_sex`) branch.
- `--no-twins` (default) emits advisory `"suspected_twin_discordance"` without mutating singleton state; twin stoichiometry runs only with opt-in `--twins`.
- Collect 24-band fragment length counts and 8-channel 5' dinucleotide cleavage motifs during `predict` streaming in prenatal mode.

## Prenatal Subsystem Map

| Subsystem | Key Modules | Role |
| --- | --- | --- |
| Metadata & Schema | `src/ccnv/models/prenatal_meta.py` | `ccnv.prenatal` codec (`ffa_*`, `ff_size_*`, `alpha_dm_*`, `p_*_motif_8`, `ff_frag_*`). |
| Training & Grid | `src/ccnv/features/{cohort_prenatal,prenatal_grid,prenatal_train,prenatal_chrx}.py` | 5 kb `chrY` `FFY`, 100 kb `FFA`/`FFX`, EM fragment deconvolution, Fisher weighting, 35-feature `FF_size`, DM calibration. |
| Math & SCA | `src/ccnv/stats/{prenatal_math,prenatal_sca}.py` | Fetal fraction estimators, Student-$`t_4`$ IRLS fusion, Cholesky-whitenable 4D Gaussian SCA rays, affine 16-node GL twins. |
| Inference & Origin | `src/ccnv/features/{prenatal,prenatal_origin,_prenatal_lod,_prenatal_origin_dm}.py` | `active_ff`, `chrY` MSY normalization, `LoD_FF`, 5-state origin calling, chaotic-genome guard. |

## Detailed Reference

- Full formulas, calibration fields, thresholds, SCA/twin rules, and origin classification states: [references/prenatal-spec.md](./references/prenatal-spec.md)

## Related Skills

- Core pipeline stages, module layout, and Schema `3.0.0` storage contracts: **ccnv-architecture**
- CLI provenance JSON and Galaxy flag parity: **ccnv-cli-provenance**

## Verification

```bash
pixi run pytest -q tests/test_prenatal*.py
```

## Common Mistakes

- Mutating singleton calling state when `--no-twins` emits advisory `"suspected_twin_discordance"`.
- Omitting strict symmetric `mode == ref_meta.mode` validation between reference and prediction.
- Emitting or expecting a `male_sex` CNV branch in `--mode prenatal`.
- Skipping 24-band fragment length or 8-motif collection during prenatal `predict` streaming.
