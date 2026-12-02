# `ccnv.qc`

## Overview

The `ccnv.qc` package implements sample read accounting, structured `"run"` provenance metadata, reference model usability auditing (`PASS`, `WARN`, `FAIL`), and atomic stage-tagged JSON payload writing (`<prefix>.ccnv.{extract_qc,reference_qc,ref_qc,predict_qc}.json`). It records deterministic read filtering counters on target contigs, evaluates reference branch neighbor distance dispersion and usable `chrY` fractions (plus prenatal `prenatal_autosomal`/`prenatal_ffy` model summaries), and compiles single-sample extract and prediction payloads covering read metrics, CNV call counts, fragmentomic pre-analytical metrics, prenatal findings, and resolved CLI/API parameters.

## Interface

- [`sample.py:QC_COUNTERS`](./sample.py), [`empty_qc`](./sample.py), [`build_sample_qc`](./sample.py), [`sanitize_qc_payload`](./sample.py), [`build_run_metadata`](./sample.py), [`run_provenance_scope`](./sample.py), [`resolve_run_metadata`](./sample.py), [`summarize_fragmentomics_qc`](./sample.py), [`build_extract_qc_payload`](./sample.py), & [`write_qc_json`](./sample.py): Deterministic 15-counter read/filter map builders (`reads_seen`, `reads_kept`, `mate_dedup_skipped`, `reads_filtered`, `effective_reads_examined`, `effective_reads_kept`, `autosomal_reads_kept`, `sex_reads_kept`, and `filter_*` drop reasons), recursive NumPy/Enum/Path/dataclass/float JSON sanitizers, scoped single-pass `"run"` provenance resolvers, extract QC payload builders, and atomic sibling-temp JSON writers.
- [`reference.py:DEFAULT_MIN_REF_BINS`](./reference.py) (`150`), [`OUTLIER_N_SIGMA`](./reference.py) (`3.0`), [`CHRY_MIN_UNMASKED_PCT_FAIL`](./reference.py) (`5.0`), [`CHRY_MIN_USABLE_PCT_WARN`](./reference.py) (`50.0`), [`CHRY_MIN_USABLE_PCT_FAIL`](./reference.py) (`20.0`), [`CHRY_MEAN_DIST_WARN`](./reference.py) (`5.0`), & [`CHRY_MEAN_DIST_FAIL`](./reference.py) (`100.0`): Reference quality threshold constants alongside `VERDICT_SEVERITY` and `SEVERITY_TO_VERDICT`.
- [`reference.py:compute_branch_qc`](./reference.py) & [`compute_signal_contig_metrics`](./reference.py): Compute unmasked usable bin counts, dimension-normalized prototype distances, $`3\sigma`$ outlier bin percentages, low-prototype rates (`p_low`), and sex-signal contig (`chrY`) metrics (`unmasked_pct` over total bins and `usable_pct` over unmasked bins) per reference branch.
- [`reference.py:evaluate_autosomal_or_female_verdict`](./reference.py) & [`evaluate_male_verdict`](./reference.py): Escalate branch usability verdicts across `PASS < WARN < FAIL` based on `std_of_means` (`autosomal`/`female_sex`), `mean_of_means` and `chrY` coverage (`male_sex`, including `< 5%` unmasked `chrY` or `< 20%` / `0%` usable unmasked `chrY -> FAIL`), $`3\sigma`$ outlier rates (`> 1.0%`), and low-prototype rates (`p_low > 0.005`).
- [`reference.py:run_reference_qc_on_table`](./reference.py) & [`write_reference_qc_json`](./reference.py): Audit an in-memory reference Arrow table via `ReferenceMetadata.from_table` (including `prenatal` metadata/branch summaries and flat-FASTA `WARN` escalation), optionally write `<prefix>.ccnv.reference_qc.json` or `<prefix>.ccnv.ref_qc.json` atomically, and emit human-readable verdict summaries to `stderr`.
- [`predict.py:build_predict_qc_payload`](./predict.py) & [`write_predict_qc_json`](./predict.py): Construct and atomically persist prediction QC JSON (`schema_version`, `mode`, `sample`, `sex`, `read_metrics` with `lambda_gc`, `cnv_summary`, `fragmentomics` with `"WARN_HIGH_LEUKOCYTE_DNA"` when `high_mw_fraction > 0.05`, and `prenatal` including `active_ff`, `effective_ff`, `active_ff_se`, `origin_summary`, and analytical limit-of-detection thresholds `lod_ff_35mb` and `lod_ff_3mb`, which report singleton-bounded `[0.005, 0.49]` / `[lod_ff_35mb + 0.001, 0.499]` thresholds multiplied by the uncapped twin factor $`F_{\text{total}} / f_{\min}`$ when `gestation == "twin"`).

## Invariants

- [`sample.py:sanitize_qc_payload`](./sample.py): Replaces non-finite floats (`NaN`, `Inf`) with `None` and rounds finite floats to 6 decimal places for deterministic JSON output.
- [`sample.py:build_sample_qc`](./sample.py) & [`predict.py:build_predict_qc_payload`](./predict.py): Fall back from `effective_reads_examined`/`effective_reads_kept` to `reads_seen`/`reads_kept` strictly when the effective key is absent or `None`, preserving explicit `0` counts on zero-read target contigs.
- [`reference.py:run_reference_qc_on_table`](./reference.py): Enforces monotonic severity escalation (`PASS (0) < WARN (1) < FAIL (2)`) across audited branches and escalates flat FASTA references (`flat == True`) to at least `WARN`.
- [`predict.py:build_predict_qc_payload`](./predict.py): Populates `prenatal` strictly when `mode == "prenatal"` and `prenatal_result` is provided, and `fragmentomics` whenever sample metadata contains `ccnv.fragmentomics`.

## Side Effects

- [`sample.py:write_qc_json`](./sample.py), [`reference.py:write_reference_qc_json`](./reference.py), & [`predict.py:write_predict_qc_json`](./predict.py): Create parent directories, write temporary sibling `.tmp` files, and atomically replace `<prefix>.ccnv.<stage>_qc.json` via `os.replace`.
- [`reference.py:run_reference_qc_on_table`](./reference.py): Writes `<prefix>.ccnv.reference_qc.json` or `<prefix>.ccnv.ref_qc.json` when `prefix` is supplied with `write_json=True` and prints formatted reference QC verdicts to `sys.stderr` when `emit_stderr=True`.

## Verification

- Run: `pixi run test`
