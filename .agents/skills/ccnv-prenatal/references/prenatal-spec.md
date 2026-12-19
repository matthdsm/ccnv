# ccnv Prenatal Mode Specification

Complete reference for `--mode prenatal` across `reference`, `ref-qc`, `predict`, and persisted metadata.

## 1. Reference Training (`--mode prenatal`)

- **Branches persisted**: `autosomal` + `female_sex` (`male_sex` omitted), plus `prenatal_autosomal` (100 kb; `--prenatal-binsize`, default `100000` bp) and `prenatal_ffy` (5 kb `chrY`).
- **`FFY` (5 kb)**: fit closed-form Poisson MSY MLE on 5 kb `chrY`.
- **Unified 100 kb GLM**: coarsen 5 kb counts in memory to 100 kb (`--prenatal-binsize`, default `100000` bp) for a unified exogenous GLM (`chr13/18/21`-excluded; autosomal-domain covariate check when `female_sex` is absent).
- **`FFA` and `FFX`**: GLM feeds SVHT-pruned, globally scaled (preserving singular-value hierarchy) Huber-projected `FFA` (`ffa_oof_r2` + OOF linear Gaussian forward calibration `ffa_cal_*`, gated off when `ffa_oof_r2 < 0.25` or `ffa_cal_slope < 0.25`) and calibrated `FFX` (`female_chrx_ratio_mean`, `alpha_1`, `female_chrx_ratio_std`).
- **Fragment length deconvolution**: deconvolve 571-bin `[30, 600] bp` fetal/maternal fragment length densities ($`\hat{p}_F(L)`$, $`\hat{p}_M(L)`$) via unified Dirichlet-penalized multinomial EM using physical `chrY` fetal read mass; retain `[85, 220] bp` `predict_ff_kl_deconvolution` strictly as small-cohort fallback (`sigma = 0.08`, $`N \lt 30`$).
- **Fisher weighting & Dirichlet-Multinomial (DM) calibration**: apply reference-side 24-band Fisher read weighting $`w^{\ast}_{0.08}`$ (with cohort-level `shrink_kish_kappa` on `ref_kappa`) while calibrating within-sample 10 Mb control DM concentrations (`alpha_dm_frag`, `alpha_dm_motif`) and autosomal 8-motif densities (`p_fetal_motif_8`, `p_maternal_motif_8`) across paired-end and single-end cohorts.
- **`FF_size`**: fit `f_ens`-primary 35-feature shift-invariant nested-CV ensemble with OOF forward calibration (`ff_size_cal_*`) when $`N \ge 30`$ clean finite-FF samples are available.
- **Sex anchoring & explicit labels**: anchor `female_sex` branch to `autosomal`; omit `male_sex`. Auto-quarantine in the NB + continuous-FF MSY mixture applies only to unlabeled samples (`sex=None`); strong label-vs-MSY discordance emits a warning without overriding explicit labels or `labeled_ff`.
- **`ccnv.prenatal` metadata scalars**: `ffa_oof_r2`, `ffa_cal_*`, `ff_size_cal_*`, optional shrunk PD `sca_corr_4x4` (estimated when `N_clean >= 30`), `alpha_dm_frag`, `alpha_dm_motif`, `p_fetal_motif_8`, `p_maternal_motif_8`, and 35-feature `ff_frag_*`.

## 2. `ref-qc` Prenatal Checks

- Serialize `ff_size_std`, `ffa_oof_r2`, `ffa_cal_*`, `ff_size_cal_*`, `alpha_dm_frag`, and `alpha_dm_motif` (in addition to `branch_sys_var_log2` and `repeat_mask_summary`).
- Warn when prenatal `sex_contigs` includes `chrX` without `female_sex`.
- Warn when both indirect FF calibration slopes are zero.

## 3. Prediction (`--mode prenatal`)

- **Mode & sample setup**: enforce strict symmetric `mode == ref_meta.mode`; collect fragment length bands and 5' cleavage motifs during alignment streaming; normalize `chrX` against the diploid `XX` (`female_sex`) branch.
- **Estimator evaluation**: evaluate `FFY`, unified 100 kb `FFX` + `FFA`, and `f_ens`-primary 35-feature `FF_size` (`f_kl` fallback `sigma = 0.08`) under OOF linear Gaussian forward calibrations `(a, b, sigma_eps)`.
- **SCA classification**: classify `XX`, `XY`, `XO`, `XXX`, `XXY`, `XYY`, `DISCORDANT_MIXED` via sign-oriented affine 4D Gaussian rays with optional Cholesky whitening from `sca_corr_4x4` and vote-safe post-selection autosomal-anchored DM `chrX` `45,X` split (`compute_chrx_dm_log_bf`). Priors default to `0.002` screening prevalence per same-sex aneuploidy (`1e-6` opposite-sex floor) and are configurable via `CCNV_SCA_ANEUPLOID_PRIOR` and per-state overrides `CCNV_SCA_PRIOR_{XO,XXX,XXY,XYY}` (all four per-state vars are validated when set, same-sex overrides apply to the active sex states, and opposite-sex states stay at the `1e-6` floor); resolved values are recorded at full finite float precision under `prenatal.sca.priors` in `predict_qc.json`.
- **Twins (`--twins` / `--no-twins`)**: opt-in `--twins` evaluates affine 16-node Gauss-Legendre (GL) twin stoichiometry (`FF`, `FM`, `MM`) using continuous conditional FM probability `expit(d_ll)` (with missing-measurement fallbacks, distinct from the separate `1/150` singleton-advisory prior log-odds), capped `sig_u <= 0.70`, and truncated-normal FM total-FF floor `E[F_tot | F_tot >= hat_fy]`; FM twins calling `XXY` or `DISCORDANT_MIXED` emit advisory warning `"fm_twin_cotwin_sca_ambiguity"`. When `--no-twins`, emits advisory `"suspected_twin_discordance"` without mutating singleton state.
- **Fetal fraction fusion (`active_ff`)**: fuse via variance-matched (`nu_eff = nu - 2`) affine Student-$`t_4`$ IRLS with continuous curvature guard (`1 / max(obs_info_norm, 0.25 * safe_info_w)`) and smooth diffuse precision floor ($`I_{\text{floor}} = 1 / 0.08^2`$, `fuse_indirect_fetal_fraction`) on indirect-only samples.
- **Male `chrY` normalization**: normalize male-fetus (`fetal_sex == "M"`) 5 kb clean MSY `chrY` from `prenatal_ffy` against unweighted FF-calibrated MSY Poisson baseline (`normalize_prenatal_chry`).
- **Segment annotations**:
  - Sample-adaptive 99%-power `LoD_FF` (`35 Mb`/`3 Mb` autosomal precision windows + dyadic kappas + `branch_sys_var_log2`; unscaled `v_sys` fallback when autosomal windows are absent).
  - Authoritative `SegmentResult.baseline_ploidy`.
- **5-state origin classification**: coupled Student-$`t_4`$ depth + multiplicatively autosomal-anchored dual 24-band/8-motif DM origin (`anchor_dm_simplex`, `anchored_dm_log_bf`, anchored `frag_llr_size`) using smooth logistic `log10(span_bp)` priors across `10 Mb`, predict-time GC-quintile stratified 8-motif raking (`bin_gc`), and cumulative-integral GL16 posterior-CDF credible intervals.
  - States: `FETAL_CONSTITUTIONAL`, `PLACENTAL_MOSAIC`, `MATERNAL_UNINHERITED`, `MATERNAL_AND_FETAL_INHERITED`, `MATERNAL_MOSAIC`, plus `INDETERMINATE`.
- **Malignancy guard**: emit `WARN_CHAOTIC_GENOME_SUSPECTED_MALIGNANCY` on chaotic genomes.
- **Mosaic output formatting**: 4-decimal `mosaic_fraction`/`mosaic_ci_low`/`mosaic_ci_high` in BED across germline and prenatal; `INFO/MOSAIC_FRAC` and `INFO/MOSAIC_CI` in VCFv4.2.
