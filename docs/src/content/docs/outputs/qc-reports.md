---
title: QC Reports & MultiQC
description: MultiQC-compatible stage QC JSON reports, run provenance, SHA-256 checksums, and full schemas
---

Every `ccnv` subcommand writes a self-identifying, stage-tagged JSON quality control and provenance report: `<prefix>.ccnv.extract_qc.json`, `<prefix>.ccnv.reference_qc.json` (disable with `--no-qc-report`), `<prefix>.ccnv.ref_gc_qc.json`, `<prefix>.ccnv.ref_qc.json`, or `<prefix>.ccnv.predict_qc.json`. Running with `--loglevel DEBUG` also prints version metadata and resolved parameters to `stderr`.

:::tip
**MultiQC Compatibility**: All stage-tagged `ccnv` QC JSON reports (`*.ccnv.extract_qc.json`, `*.ccnv.reference_qc.json`, `*.ccnv.ref_gc_qc.json`, `*.ccnv.ref_qc.json`, and `*.ccnv.predict_qc.json`) are compatible with MultiQC. Self-identifying filenames prevent collisions on shared sample prefixes and allow MultiQC to automatically discover and aggregate read accounting, fragmentomics, reference verdicts, fetal fraction metrics, and CNV summaries across runs.
:::

## Shared `"run"` Provenance & SHA-256 Fingerprints

Every stage QC JSON report embeds a `"run"` provenance object recording tool, Rust core ([`ccnv._core`](https://github.com/matthdsm/ccnv/blob/master/crates/ccnv-core/src/lib.rs)), and Parquet schema versions, every resolved CLI parameter (including defaults), invocation `argv`, logging verbosity, UTC start timestamp, elapsed wall-clock duration, and role-keyed input/output file fingerprints (`path`, `size_bytes`, `sha256`).

- **Disabling Checksums (`--no-checksum`)**: Preserves `path` and `size_bytes` while writing `"sha256": null` across all input and output entries.
- **Cohort Digest (`reference`)**: Cohort runs add an order-invariant aggregate `"cohort"` fingerprint (`count`, `total_size_bytes`, `sha256`) computed across all samplesheet entries.
- **Bundled Track Provenance (`predict`)**: Auto-loaded GRCh38 tracks appear as `"bundled:cytoBand_hg38.gz"` (always on GRCh38, including `--no-plot`, for ISCN call annotations) and `"bundled:genes_hg38.tsv.gz"` (under `--plot`) in `"run.inputs"`.
- **Primary Deliverables Only**: `"run.outputs"` records primary stage artifacts and excludes the QC JSON report itself as well as `.tbi`/`.csi` index sidecars.

```json title="run_provenance.json" expandable={16}
{
  "tool": "<string>",
  "version": "<string>",
  "core_version": "<string>",
  "schema_version": "<string>",
  "command": "<string>",
  "parameters": {
    "<param_name>": "<string | int | float | bool | list | null>"
  },
  "argv": ["<string>"],
  "loglevel": "<string>",
  "started_at": "<string>",
  "duration_s": "<float>",
  "inputs": {
    "<role>": {
      "path": "<string>",
      "size_bytes": "<int>",
      "sha256": "<string | null>"
    },
    "cohort": {
      "count": "<int>",
      "total_size_bytes": "<int>",
      "sha256": "<string | null>"
    }
  },
  "outputs": {
    "<role>": {
      "path": "<string>",
      "size_bytes": "<int>",
      "sha256": "<string | null>"
    }
  }
}
```

## `extract`

Written to `<prefix>.ccnv.extract_qc.json`. Summarizes target-contig read filter accounting, paired-end fragmentomics landmarks over `[30, 600] bp` (emitting `"WARN_HIGH_LEUKOCYTE_DNA"` strictly when `(380, 600] bp` `ultra_hmw_fraction > 0.03`, keeping `high_mw_fraction` descriptive so physiological `[280, 380] bp` dinucleosomes do not trigger false alarms), and `"run"` fingerprints for `alignment`, optional `fasta`, and `sample_parquet`.

```json title="<prefix>.ccnv.extract_qc.json" expandable={16}
{
  "schema_version": "<string>",
  "sample": "<string>",
  "bin_size": "<int>",
  "paired_end": "<bool>",
  "contigs": "<int>",
  "num_bins": "<int>",
  "read_metrics": {
    "reads_seen": "<int>",
    "reads_kept": "<int>",
    "mate_dedup_skipped": "<int>",
    "reads_filtered": "<int>",
    "effective_reads_examined": "<int>",
    "effective_reads_kept": "<int>",
    "autosomal_reads_kept": "<int>",
    "sex_reads_kept": "<int>",
    "filter_unmapped": "<int>",
    "filter_no_start": "<int>",
    "filter_secondary": "<int>",
    "filter_supplementary": "<int>",
    "filter_duplicate": "<int>",
    "filter_improper_pair": "<int>",
    "filter_mapq": "<int>"
  },
  "fragmentomics": {
    "paired_end": "<bool>",
    "total_paired_fragments": "<int>",
    "chromatosome_mode_bp": "<float>",
    "core_shoulder_bp": "<float>",
    "sizing_shift_bp": "<float>",
    "self_referenced_peak_ratio": "<float>",
    "dinucleosome_fraction": "<float>",
    "high_mw_fraction": "<float>",
    "ultra_hmw_fraction": "<float>",
    "helical_10bp_amplitude": "<float>",
    "motif_diversity_score": "<float>",
    "warnings": ["<string>"]
  },
  "run": {
    "tool": "<string>",
    "version": "<string>",
    "core_version": "<string>",
    "schema_version": "<string>",
    "command": "<string>",
    "parameters": {
      "<param_name>": "<string | int | float | bool | list | null>"
    },
    "argv": ["<string>"],
    "loglevel": "<string>",
    "started_at": "<string>",
    "duration_s": "<float>",
    "inputs": {
      "alignment": {
        "path": "<string>",
        "size_bytes": "<int>",
        "sha256": "<string | null>"
      },
      "fasta": {
        "path": "<string>",
        "size_bytes": "<int>",
        "sha256": "<string | null>"
      }
    },
    "outputs": {
      "sample_parquet": {
        "path": "<string>",
        "size_bytes": "<int>",
        "sha256": "<string | null>"
      }
    }
  }
}
```

## `ref-gc`

Written to `<prefix>.ccnv.ref_gc_qc.json`. Summarizes pre-parsed GC track bin counts, high-`N` masked bin count, mean unmasked GC fraction, contig lengths, and `"run"` fingerprints for `fasta` and `gc_track`.

```json title="<prefix>.ccnv.ref_gc_qc.json" expandable={16}
{
  "schema_version": "<string>",
  "bin_size": "<int>",
  "contigs": "<int>",
  "num_bins": "<int>",
  "valid_bins": "<int>",
  "masked_bins": "<int>",
  "mean_gc": "<float | null>",
  "contig_lengths": {
    "<contig>": "<int>"
  },
  "run": {
    "tool": "<string>",
    "version": "<string>",
    "core_version": "<string>",
    "schema_version": "<string>",
    "command": "ref-gc",
    "parameters": {
      "<param_name>": "<string | int | float | bool | list | null>"
    },
    "argv": ["<string>"],
    "loglevel": "<string>",
    "started_at": "<string>",
    "duration_s": "<float>",
    "inputs": {
      "fasta": {
        "path": "<string>",
        "size_bytes": "<int>",
        "sha256": "<string | null>"
      }
    },
    "outputs": {
      "gc_track": {
        "path": "<string>",
        "size_bytes": "<int>",
        "sha256": "<string | null>"
      }
    }
  }
}
```

## `reference` & `ref-qc`

Written to `<prefix>.ccnv.reference_qc.json` (during `ccnv reference`, unless `--no-qc-report` is set) and `<prefix>.ccnv.ref_qc.json` (during `ccnv ref-qc`). Both share the same schema covering overall usability verdict (`PASS`, `WARN`, `FAIL`), cohort sex inference diagnostics (`parameters.sex_source` is `"none"`, `"inferred"`, `"samplesheet"`, or `"prenatal_model"`, and `null` only if unset; `cohort.sample_sexes` and `cohort.sex_inference` are `null` on flat `--fasta` references or when sex metadata is absent), an optional pre-reference anomaly screening block (`cohort.screening`, omitted for flat `--fasta` references and older reference files without `ccnv.model.cohort_qc` metadata; includes basename-hydrated `flagged_samples` during `ccnv reference` and anonymous `flagged_indices` only during standalone `ccnv ref-qc`), per-branch reference-cluster distance summaries (evaluating anchored `female_sex` and germline `male_sex` cluster donor support against `autosomal` donors, with `male_sex` omitted in `--mode prenatal`; when a branch is 100% masked or has zero valid distances, `branches.<branch>` omits `mean_of_means`, `std_of_means`, `n_mean_outlier`, `outlier_pct`, `n_low_refs`, and `signal_contig_metrics`), per-branch arm-scale systematic variance (`branch_sys_var_log2`, reported per branch; non-finite or negative values on any branch trigger `FAIL`, while `autosomal` exceeding `4e-4` in germline mode or `4e-5` in prenatal mode triggers `WARN`), pre-PCA and pre-EB repeat auto-mask tallies (`repeat_mask_summary`, `null` on flat `--fasta` references or when absent), and an optional `"prenatal"` block for `--mode prenatal` references (including `ffa_cal_*` and `ff_size_cal_*` linear Gaussian OOF forward calibration parameters—with `ff_size_cal_*` falling back to fixed `(0.0, 1.0, 0.08)` when `< 30` non-quarantined paired-end controls have finite FF targets, or `(0.0, 0.0, 0.08)` when paired fragmentomics models are absent—emitting `WARN` when `sex_contigs` includes `chrX` without a `female_sex` branch or when both `ffa_cal_slope` and `ff_size_cal_slope` are `<= 1e-6`).

For `ccnv ref-qc`, `"run.inputs"` contains only `"reference"` and `"run.outputs"` is `{}`; for `ccnv reference`, `"run.inputs"` records `samplesheet` and aggregate `cohort` (or `fasta`) plus optional `gc`/`mappability` tracks, and `"run.outputs"` records `reference_parquet`.

```json title="<prefix>.ccnv.reference_qc.json" expandable={16}
{
  "schema_version": "<string>",
  "overall_verdict": "<string>",
  "worst_severity": "<int>",
  "messages": ["<string>"],
  "parameters": {
    "bin_size": "<int>",
    "mode": "<string>",
    "prenatal_bin_size": "<int | null>",
    "pca_components": "<int>",
    "min_ref_bins": "<int>",
    "flat": "<bool>",
    "autosomal_contigs": ["<string>"],
    "sex_contigs": ["<string>"],
    "sex_signal_contig": "<string | null>",
    "sex_cutoff": "<float | null>",
    "sex_source": "<none | inferred | samplesheet | prenatal_model | null>",
    "gc_corrected": "<bool>",
    "mappability_corrected": "<bool>",
    "fragmentomics_corrected": "<bool>",
    "min_mappability": "<float>"
  },
  "cohort": {
    "sample_count": "<int>",
    "sample_sexes": ["<string>"],
    "sex_inference": {
      "passed": "<bool>",
      "cutoff": "<float | null>",
      "fractions": ["<float>"],
      "reason": "<string>",
      "quarantined_indices": ["<int>"]
    },
    "screening": {
      "action": "<exclude | warn | fail>",
      "input_sample_count": "<int>",
      "retained_sample_count": "<int>",
      "flagged_count": "<int>",
      "excluded_count": "<int>",
      "flagged_indices": ["<int>"],
      "reason_counts": {
        "<reason>": "<int>"
      },
      "flagged_reasons": {
        "<index>": ["<string>"]
      },
      "flagged_metrics": {
        "<index>": "<object>"
      },
      "flagged_samples": [
        {
          "index": "<int>",
          "sample": "<string>",
          "reasons": ["<string>"],
          "metrics": "<object>",
          "excluded": "<bool>"
        }
      ]
    }
  },
  "branches": {
    "<branch>": {
      "n_bins": "<int>",
      "n_valid": "<int>",
      "n_masked": "<int>",
      "mask_pct": "<float>",
      "mean_of_means": "<float>",
      "std_of_means": "<float>",
      "n_mean_outlier": "<int>",
      "outlier_pct": "<float>",
      "n_low_refs": "<int>",
      "signal_contig_metrics": "<object | null>",
      "verdict": "<string>",
      "message": "<string>"
    }
  },
  "branch_sys_var_log2": {
    "<branch>": "<float>"
  },
  "repeat_mask_summary": {
    "<branch_or_total>": "<int>"
  },
  "prenatal": {
    "usable_autosomal_bins": "<int>",
    "informative_ffy_bins": "<int>",
    "yfrac_threshold": "<float>",
    "female_chrx_ratio_std": "<float>",
    "ff_size_std": "<float>",
    "ffa_oof_r2": "<float | null>",
    "ffa_cal_intercept": "<float>",
    "ffa_cal_slope": "<float>",
    "ffa_cal_sigma": "<float>",
    "ff_size_cal_intercept": "<float>",
    "ff_size_cal_slope": "<float>",
    "ff_size_cal_sigma": "<float>",
    "alpha_dm_frag": "<float>",
    "alpha_dm_motif": "<float>"
  },
  "reference_path": "<string>",
  "run": {
    "tool": "<string>",
    "version": "<string>",
    "core_version": "<string>",
    "schema_version": "<string>",
    "command": "<string>",
    "parameters": {
      "<param_name>": "<string | int | float | bool | list | null>"
    },
    "argv": ["<string>"],
    "loglevel": "<string>",
    "started_at": "<string>",
    "duration_s": "<float>",
    "inputs": {
      "samplesheet": {
        "path": "<string>",
        "size_bytes": "<int>",
        "sha256": "<string | null>"
      },
      "fasta": {
        "path": "<string>",
        "size_bytes": "<int>",
        "sha256": "<string | null>"
      },
      "gc": {
        "path": "<string>",
        "size_bytes": "<int>",
        "sha256": "<string | null>"
      },
      "mappability": {
        "path": "<string>",
        "size_bytes": "<int>",
        "sha256": "<string | null>"
      },
      "cohort": {
        "count": "<int>",
        "total_size_bytes": "<int>",
        "sha256": "<string | null>"
      }
    },
    "outputs": {
      "reference_parquet": {
        "path": "<string>",
        "size_bytes": "<int>",
        "sha256": "<string | null>"
      }
    }
  }
}
```

## `predict`

Written to `<prefix>.ccnv.predict_qc.json`. Records inferred sample `sex`, effective read accounting and $\lambda_{\text{GC}}$, `cnv_summary` (including `mosaic_calls`), paired-end `fragmentomics` diagnostics over `[30, 600] bp` (`null` when fragmentomics metadata is absent; emitting `"WARN_HIGH_LEUKOCYTE_DNA"` strictly when `(380, 600] bp` `ultra_hmw_fraction > 0.03`), `prenatal` diagnostics (`null` in germline mode; fused fetal fraction estimators, `fetal_sexes` (`null` on singletons), `sca`, `twin` (`null` when twin classification is absent), `warnings` surfacing `"fetal fraction below warning threshold (<min_ff_warning>)"` (default `0.04`), `"sex chromosome aneuploidy detected: <SCA>"`, `"suspected_twin_discordance"`, `"fm_twin_cotwin_sca_ambiguity"`, and `"WARN_CHAOTIC_GENOME_SUSPECTED_MALIGNANCY"`, `origin_summary`, and known-breakpoint, median-window, trisomy-side 99%-power `lod_ff_35mb`/`lod_ff_3mb`), and `"run"` provenance across all inputs and primary deliverables (`run.inputs.fasta` is recorded only for `.bam`/`.cram` inputs).

```json title="<prefix>.ccnv.predict_qc.json" expandable={18}
{
  "schema_version": "<string>",
  "mode": "<string>",
  "sample": "<string>",
  "sex": "<string | null>",
  "read_metrics": {
    "effective_reads_examined": "<int>",
    "effective_reads_kept": "<int>",
    "autosomal_reads_kept": "<int>",
    "sex_reads_kept": "<int>",
    "filter_drops": {
      "unmapped": "<int>",
      "mapq": "<int>",
      "duplicate": "<int>",
      "secondary": "<int>",
      "supplementary": "<int>",
      "improper_pair": "<int>",
      "no_start": "<int>"
    },
    "total_bins": "<int>",
    "usable_bins": "<int>",
    "masked_bins": "<int>",
    "mean_bin_count": "<float>",
    "median_bin_count": "<float>",
    "lambda_gc": "<float | null>"
  },
  "cnv_summary": {
    "total_segments": "<int>",
    "gain_calls": "<int>",
    "loss_calls": "<int>",
    "mosaic_calls": "<int>",
    "discordant_segments": "<int>"
  },
  "fragmentomics": {
    "paired_end": "<bool>",
    "total_paired_fragments": "<int>",
    "chromatosome_mode_bp": "<float>",
    "core_shoulder_bp": "<float>",
    "sizing_shift_bp": "<float>",
    "self_referenced_peak_ratio": "<float>",
    "dinucleosome_fraction": "<float>",
    "high_mw_fraction": "<float>",
    "ultra_hmw_fraction": "<float>",
    "helical_10bp_amplitude": "<float>",
    "motif_diversity_score": "<float>",
    "warnings": ["<string>"]
  },
  "prenatal": {
    "fetal_sex": "<string>",
    "gestation": "<string>",
    "fetal_sexes": ["<string>"],
    "male_ff": "<float | null>",
    "female_ff": "<float | null>",
    "twin_confidence": "<float | null>",
    "active_ff": "<float>",
    "effective_ff": "<float>",
    "active_ff_se": "<float | null>",
    "active_ff_source": "<string>",
    "ffy": "<float | null>",
    "ffx": "<float>",
    "ffa": "<float>",
    "ff_size": "<float | null>",
    "chrx_ratio": "<float>",
    "chry_score": "<float>",
    "yfrac_threshold": "<float>",
    "sca": {
      "call": "<string>",
      "is_aneuploid": "<bool>",
      "confidence": "<float>",
      "chrx_zscore": "<float>",
      "ff_delta": "<float | null>",
      "priors": {
        "<sca_class>": "<float>"
      }
    },
    "twin": {
      "call": "<string>",
      "fetal_sexes": ["<string>"],
      "is_twin": "<bool>",
      "twin_probability": "<float>",
      "confidence": "<float>",
      "posteriors": {
        "FF": "<float>",
        "FM": "<float>",
        "MM": "<float>"
      },
      "male_ff": "<float>",
      "female_ff": "<float>"
    },
    "low_ff_warning": "<bool>",
    "warnings": ["<string>"],
    "origin_summary": {
      "<origin_call>": "<int>"
    },
    "lod_ff_35mb": "<float | null>",
    "lod_ff_3mb": "<float | null>"
  },
  "run": {
    "tool": "<string>",
    "version": "<string>",
    "core_version": "<string>",
    "schema_version": "<string>",
    "command": "<string>",
    "parameters": {
      "<param_name>": "<string | int | float | bool | list | null>"
    },
    "argv": ["<string>"],
    "loglevel": "<string>",
    "started_at": "<string>",
    "duration_s": "<float>",
    "inputs": {
      "sample": {
        "path": "<string>",
        "size_bytes": "<int>",
        "sha256": "<string | null>"
      },
      "reference": {
        "path": "<string>",
        "size_bytes": "<int>",
        "sha256": "<string | null>"
      },
      "fasta": {
        "path": "<string>",
        "size_bytes": "<int>",
        "sha256": "<string | null>"
      },
      "gc": {
        "path": "<string>",
        "size_bytes": "<int>",
        "sha256": "<string | null>"
      },
      "mappability": {
        "path": "<string>",
        "size_bytes": "<int>",
        "sha256": "<string | null>"
      },
      "cytobands": {
        "path": "<string>",
        "size_bytes": "<int>",
        "sha256": "<string | null>"
      },
      "genes": {
        "path": "<string>",
        "size_bytes": "<int>",
        "sha256": "<string | null>"
      }
    },
    "outputs": {
      "bins_bed": {
        "path": "<string>",
        "size_bytes": "<int>",
        "sha256": "<string | null>"
      },
      "segments_bed": {
        "path": "<string>",
        "size_bytes": "<int>",
        "sha256": "<string | null>"
      },
      "calls_bed": {
        "path": "<string>",
        "size_bytes": "<int>",
        "sha256": "<string | null>"
      },
      "bins_vcf": {
        "path": "<string>",
        "size_bytes": "<int>",
        "sha256": "<string | null>"
      },
      "segments_vcf": {
        "path": "<string>",
        "size_bytes": "<int>",
        "sha256": "<string | null>"
      },
      "calls_vcf": {
        "path": "<string>",
        "size_bytes": "<int>",
        "sha256": "<string | null>"
      },
      "plot_html": {
        "path": "<string>",
        "size_bytes": "<int>",
        "sha256": "<string | null>"
      }
    }
  }
}
```
