"""Cohort validation and vectorized Schema v3.0.0 reference construction."""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Final

import numpy as np
import pyarrow as pa
from numpy.typing import NDArray

from ccnv.features.binning import compute_bin_exposure
from ccnv.features.cnv_branches import fit_cnv_branches
from ccnv.features.cohort import (
    Cohort,
    build_fisher_weighted_cohort,
    cohort_from_fasta,
    load_and_assemble_cohort,
    mask_low_coverage_per_contig,
    subset_cohort,
)
from ccnv.features.cohort_prenatal import (
    PrenatalDmCalibration,
    calibrate_prenatal_dm_from_samples,
    stream_single_end_motif_blocks,
)
from ccnv.features.cohort_qc import CohortScreeningResult, screen_cohort_samples
from ccnv.features.covariates import (
    mask_covariates,
    validate_min_mappability,
)
from ccnv.features.prenatal import fit_prenatal_models
from ccnv.features.sex import (
    SexInference,
    SexLabel,
    infer_germline_sex_2d,
    resolve_flat_sex_cutoff,
)
from ccnv.io.parquet import write_reference_parquet
from ccnv.io.samplesheet import load_samplesheet
from ccnv.io.tracks import (
    load_gc_track,
    load_mappability_track,
    read_fasta_contigs,
)
from ccnv.models import (
    AnalysisMode,
    BranchFitArrays,
    CohortQcAction,
    CovariateError,
    InvalidInputError,
    PrenatalModelMetadata,
    ReferenceConfig,
    ReferenceError,
    ReferenceMetadata,
    ReferenceQCError,
    SamplesheetEntry,
    SchemaError,
    assemble_reference_table,
    parquet_path,
)
from ccnv.qc.reference import run_reference_qc_on_table
from ccnv.qc.sample import (
    compute_stage_fingerprints,
    resolve_run_metadata,
    start_run_timer,
)

DEFAULT_SEX_CONTIGS: Final[tuple[str, ...]] = ("X", "Y", "chrX", "chrY")
DEFAULT_SEX_SIGNAL_CONTIGS: Final[tuple[str, ...]] = ("chrY", "Y")

logger = logging.getLogger(__name__)

__all__ = [
    "DEFAULT_SEX_CONTIGS",
    "DEFAULT_SEX_SIGNAL_CONTIGS",
    "ReferenceError",
    "build_reference_table",
    "run",
    "run_reference",
]


def _load_cohort(config: ReferenceConfig) -> Cohort:
    """Load a cohort matrix from a samplesheet/entries or build a flat FASTA grid."""
    if config.fasta is not None:
        if config.bin_size is None or config.bin_size <= 0:
            raise ReferenceError(
                "bin_size must be a positive integer when using a FASTA"
            )
        try:
            contigs = read_fasta_contigs(config.fasta, all_contigs=config.all_contigs)
        except CovariateError as err:
            raise ReferenceError(str(err)) from err
        return cohort_from_fasta(contigs, config.bin_size)
    return load_and_assemble_cohort(
        config.entries,
        target_bin_size=config.bin_size,
        threads=config.threads,
        max_batch_memory_mb=config.max_batch_memory_mb,
        scratch_dir=config.prefix.expanduser().parent,
    )


def run(config: ReferenceConfig) -> Path:
    """Validate a cohort and write a versioned Schema v3.0.0 reference Parquet file."""
    started_at, started = start_run_timer()
    _validate_config(config)
    prefix = config.prefix.expanduser()
    if config.samplesheet_path is not None:
        config = replace(config, entries=load_samplesheet(config.samplesheet_path))
    table = build_reference_table(_load_cohort(config), config)
    path = parquet_path(prefix)
    inputs_fp: dict[str, object] = {}
    if config.qc_report:
        try:
            inputs_fp, _ = compute_stage_fingerprints(
                {
                    "samplesheet": config.samplesheet_path,
                    "fasta": config.fasta,
                    "gc": config.gc,
                    "mappability": config.mappability,
                },
                cohort_paths=[entry.filepath for entry in config.entries],
                checksum=config.checksum,
                threads=config.threads,
            )
            run_reference_qc_on_table(
                table,
                prefix=prefix,
                reference_path=path,
                write_json=False,
                emit_stderr=False,
                stage="reference",
                cohort_sample_names=(
                    [entry.filepath.name for entry in config.entries]
                    if config.entries
                    else None
                ),
            )
        except (ReferenceQCError, OSError) as err:
            raise ReferenceError(str(err)) from err
    logger.debug("writing reference parquet %s (%d rows)", path, table.num_rows)
    try:
        written = write_reference_parquet(table, path)
        size_kb = written.stat().st_size / 1024
    except (SchemaError, OSError, pa.ArrowException) as err:
        raise ReferenceError(
            f"failed to write reference parquet {path}: {err}"
        ) from err
    logger.debug(
        "wrote reference parquet %s (%.1f KB, %d rows)",
        path,
        size_kb,
        table.num_rows,
    )
    if config.qc_report:
        try:
            _, outputs_fp = compute_stage_fingerprints(
                {},
                {"reference_parquet": path},
                checksum=config.checksum,
                threads=config.threads,
            )
            run_reference_qc_on_table(
                table,
                prefix=prefix,
                reference_path=path,
                write_json=True,
                emit_stderr=True,
                stage="reference",
                cohort_sample_names=(
                    [entry.filepath.name for entry in config.entries]
                    if config.entries
                    else None
                ),
                run=resolve_run_metadata(
                    "reference",
                    config,
                    exclude=("entries",),
                    inputs=inputs_fp,
                    outputs=outputs_fp,
                    started_at=started_at,
                    started=started,
                ),
            )
        except (ReferenceQCError, OSError) as err:
            raise ReferenceError(str(err)) from err
    return path


def _compute_cohort_usable(
    cohort: Cohort,
    *,
    cohort_gc: NDArray[np.float64] | None,
    cohort_map: NDArray[np.float64] | None,
    cohort_n_mask: NDArray[np.bool_] | None,
    min_mappability: float,
) -> NDArray[np.bool_]:
    _, cohort_c_ids = np.unique(
        np.asarray(cohort.contigs, dtype=str), return_inverse=True
    )
    cohort_exp = compute_bin_exposure(cohort.starts, cohort.ends, cohort.bin_size)
    return mask_covariates(
        mask_low_coverage_per_contig(
            cohort.counts, cohort_c_ids.astype(np.int32), cohort_exp
        ),
        gc=cohort_gc,
        mappability=cohort_map,
        n_mask=cohort_n_mask,
        min_mappability=min_mappability,
    )


def _apply_cohort_screening(
    cohort: Cohort,
    config: ReferenceConfig,
    *,
    autosomes: tuple[str, ...],
    sex_contigs: tuple[str, ...],
    signal: str | None,
    cohort_gc: NDArray[np.float64] | None,
    cohort_map: NDArray[np.float64] | None,
    cohort_n_mask: NDArray[np.bool_] | None,
) -> tuple[Cohort, ReferenceConfig, CohortScreeningResult, NDArray[np.bool_]]:
    """Screen cohort controls, enforce exclude/warn/fail policy, and refresh usability mask."""
    n_samples = int(cohort.counts.shape[1])
    scratch_dir = config.prefix.expanduser().parent
    cohort_usable = _compute_cohort_usable(
        cohort,
        cohort_gc=cohort_gc,
        cohort_map=cohort_map,
        cohort_n_mask=cohort_n_mask,
        min_mappability=config.min_mappability,
    )
    explicit_sexes: tuple[SexLabel | None, ...] | None = (
        tuple(
            "male" if e.sex == "M" else ("female" if e.sex == "F" else None)
            for e in config.entries
        )
        if config.entries and len(config.entries) == n_samples
        else None
    )
    screening = screen_cohort_samples(
        cohort,
        usable=cohort_usable,
        autosomes=autosomes,
        sex_contigs=sex_contigs,
        signal_contig=signal,
        mode=config.mode,
        action=config.cohort_qc_action,
        min_sex_group_size=config.min_sex_group_size,
        sex_cutoff=config.sex_cutoff,
        explicit_sexes=explicit_sexes,
        cohort_gc=cohort_gc,
        thresholds=config.cohort_qc_thresholds,
        max_batch_memory_mb=config.max_batch_memory_mb,
        scratch_dir=scratch_dir,
    )
    if screening.flagged_count > 0:
        warn_lines = screening.format_warning_lines()
        for line in warn_lines:
            logger.warning("%s", line)
        if screening.action == CohortQcAction.fail:
            raise ReferenceError("\n".join(warn_lines))
        if screening.action == CohortQcAction.exclude:
            if screening.retained_sample_count < config.min_cohort_size:
                raise ReferenceError(
                    f"cohort anomaly screening excluded "
                    f"{screening.excluded_count}/{screening.input_sample_count} "
                    f"sample(s), leaving {screening.retained_sample_count} < "
                    f"min_cohort_size ({config.min_cohort_size}); inspect flagged "
                    "samples or pass --cohort-qc-action warn"
                )
            keep_mask = ~screening.excluded_mask
            cohort = subset_cohort(
                cohort,
                keep_mask,
                max_batch_memory_mb=config.max_batch_memory_mb,
                scratch_dir=scratch_dir,
                threads=config.threads,
                recompute_frag_covariates=(config.mode != "prenatal"),
            )
            if config.entries and len(config.entries) == screening.input_sample_count:
                config = replace(
                    config,
                    entries=tuple(
                        e
                        for e, keep in zip(config.entries, keep_mask, strict=True)
                        if bool(keep)
                    ),
                )
            cohort_usable = _compute_cohort_usable(
                cohort,
                cohort_gc=cohort_gc,
                cohort_map=cohort_map,
                cohort_n_mask=cohort_n_mask,
                min_mappability=config.min_mappability,
            )
    return cohort, config, screening, cohort_usable


def build_reference_table(
    cohort: Cohort,
    config: ReferenceConfig,
) -> pa.Table:
    """Screen cohort controls and fit autosomal, sex, and optional prenatal branches into one Schema v3.0.0 table."""
    is_flat = config.fasta is not None
    if is_flat and config.mode == "prenatal":
        raise ReferenceError(
            "Flat FASTA references are only supported in --mode germline; "
            "--mode prenatal requires a cohort --samplesheet."
        )
    n_samples = int(cohort.counts.shape[1])
    if not is_flat and n_samples < config.min_cohort_size:
        raise ReferenceError(
            f"provide at least {config.min_cohort_size} samples to build a reference"
        )
    try:
        validate_min_mappability(config.min_mappability)
    except CovariateError as err:
        raise ReferenceError(str(err)) from err

    cohort_gc: NDArray[np.float64] | None = None
    cohort_n_mask: NDArray[np.bool_] | None = None
    cohort_map: NDArray[np.float64] | None = None
    cohort_gc_q: NDArray[np.float32] | None = None
    try:
        gc_src = config.gc if config.gc is not None else config.fasta
        if gc_src is not None:
            cohort_gc, cohort_n_mask, cohort_gc_q = load_gc_track(
                gc_src, cohort.contigs, cohort.starts, cohort.ends
            )
            if (
                config.gc is not None
                and config.fasta is not None
                and cohort_gc_q is None
            ):
                _, fasta_n_mask, _ = load_gc_track(
                    config.fasta, cohort.contigs, cohort.starts, cohort.ends
                )
                cohort_n_mask = cohort_n_mask | fasta_n_mask
        if config.mappability is not None:
            cohort_map = load_mappability_track(
                config.mappability, cohort.contigs, cohort.starts, cohort.ends
            )
    except CovariateError as err:
        raise ReferenceError(str(err)) from err

    autosomes, sex_contigs = _resolve_contig_roles(cohort, config)
    signal = _resolve_sex_signal(cohort, config)

    screening: CohortScreeningResult | None = None
    prenatal_meta: PrenatalModelMetadata | None = None
    prenatal_branch_fits: tuple[BranchFitArrays, ...] = ()
    prenatal_entries: tuple[SamplesheetEntry, ...] = ()
    prenatal_ff_targets: NDArray[np.float64] | None = None
    cohort_usable: NDArray[np.bool_] | None = None

    if is_flat:
        sexes: tuple[SexLabel, ...] | None = None
        sex_source = "none"
        inference: SexInference | None = None
    else:
        cohort, config, screening, cohort_usable = _apply_cohort_screening(
            cohort,
            config,
            autosomes=autosomes,
            sex_contigs=sex_contigs,
            signal=signal,
            cohort_gc=cohort_gc,
            cohort_map=cohort_map,
            cohort_n_mask=cohort_n_mask,
        )
        n_samples = int(cohort.counts.shape[1])
        if config.mode == "prenatal":
            if config.prenatal_bin_size < 1:
                raise ReferenceError("prenatal_bin_size must be a positive integer")
            if config.prenatal_bin_size < cohort.bin_size:
                raise ReferenceError(
                    f"prenatal_bin_size ({config.prenatal_bin_size}) must be >= "
                    f"cohort bin_size ({cohort.bin_size})"
                )
            prenatal_entries = config.entries or tuple(
                SamplesheetEntry(filepath=Path(f"sample_{i}.ccnv"))
                for i in range(n_samples)
            )
            try:
                (
                    prenatal_meta,
                    prenatal_branch_fits,
                    sexes_tup,
                    prenatal_ff_targets,
                ) = fit_prenatal_models(
                    cohort,
                    prenatal_entries,
                    prenatal_bin_size=config.prenatal_bin_size,
                    cohort_gc=cohort_gc,
                    cohort_gc_q=cohort_gc_q,
                    cohort_mappability=cohort_map,
                    cohort_n_mask=cohort_n_mask,
                    min_mappability=config.min_mappability,
                    autosomes=autosomes,
                    sex_contigs=sex_contigs,
                    sex_signal_contig=signal,
                    seed=config.seed,
                    calibrate_dm=False,
                    threads=config.threads,
                    return_ff_targets=True,
                )
            except (InvalidInputError, ValueError) as err:
                raise ReferenceError(str(err)) from err
            sexes = sexes_tup
            sex_source = "prenatal_model"
            quarantined = np.zeros(len(sexes_tup), dtype=np.bool_)
            if prenatal_meta.quarantined_samples is not None:
                quarantined[prenatal_meta.quarantined_samples] = True
            inference = SexInference(
                labels=sexes,
                cutoff=float(prenatal_meta.yfrac_threshold),
                fractions=(),
                passed=True,
                reason="prenatal_model",
                quarantined_mask=quarantined,
            )
        else:
            sexes, sex_source, inference = _resolve_sexes(
                cohort, config, sex_contigs, signal, cohort_usable
            )

    bin_size = cohort.bin_size
    contig_lengths = dict(cohort.contig_lengths)
    first_filters: dict[str, object] | None = None
    if cohort.sample_metadata:
        raw_f = cohort.sample_metadata[0].get("filters")
        if isinstance(raw_f, Mapping):
            first_filters = {str(k): v for k, v in raw_f.items()}

    if config.mode == "prenatal" and prenatal_meta is not None:
        auto_set = set(autosomes)
        auto_mask = np.fromiter(
            (c in auto_set for c in cohort.contigs),
            dtype=np.bool_,
            count=len(cohort.contigs),
        )
        dm_usable = (
            cohort_usable & auto_mask if cohort_usable is not None else auto_mask
        )
        ff_targets = (
            prenatal_ff_targets
            if prenatal_ff_targets is not None
            else np.full(n_samples, np.nan, dtype=np.float64)
        )
        dm_cal: PrenatalDmCalibration | None = None
        if prenatal_meta.band_fisher_weights is not None:
            cnv_cohort, dm_cal = build_fisher_weighted_cohort(
                cohort,
                prenatal_meta.band_fisher_weights,
                max_batch_memory_mb=config.max_batch_memory_mb,
                threads=config.threads,
                scratch_dir=config.prefix.expanduser().parent,
                ff_targets=ff_targets,
                usable_mask=dm_usable,
                return_dm_calibration=True,
            )
        else:
            cnv_cohort = cohort
            contig_order = tuple(dict.fromkeys(cohort.contigs))
            if len(cohort.in_memory_tables) == n_samples:
                dm_cal = calibrate_prenatal_dm_from_samples(
                    cohort.in_memory_tables,
                    contig_order=contig_order,
                    contig_lengths=cohort.contig_lengths,
                    target_bin_size=cohort.bin_size,
                    usable_mask=dm_usable,
                    ff_targets=ff_targets,
                )
            else:
                dm_entries = _resolve_dm_disk_entries(cohort, prenatal_entries)
                if dm_entries is not None:
                    dm_cal = stream_single_end_motif_blocks(
                        dm_entries,
                        contig_order=contig_order,
                        contig_lengths=cohort.contig_lengths,
                        target_bin_size=cohort.bin_size,
                        usable_mask=dm_usable,
                        ff_targets=ff_targets,
                        threads=config.threads,
                    )
        if dm_cal is not None:
            prenatal_meta = replace(
                prenatal_meta,
                alpha_dm_frag=float(dm_cal.alpha_dm_frag),
                alpha_dm_motif=float(dm_cal.alpha_dm_motif),
                p_fetal_motif_8=(
                    list(dm_cal.p_fetal_motif_8)
                    if dm_cal.p_fetal_motif_8 is not None
                    else None
                ),
                p_maternal_motif_8=(
                    list(dm_cal.p_maternal_motif_8)
                    if dm_cal.p_maternal_motif_8 is not None
                    else None
                ),
            )
    else:
        cnv_cohort = cohort
    del cohort

    frag_corrected = (cnv_cohort.ref_frag_len is not None) or (
        cnv_cohort.ref_ep_rate is not None
    )
    cnv_fit = fit_cnv_branches(
        cnv_cohort,
        config=config,
        is_flat=is_flat,
        autosomes=autosomes,
        sex_contigs=sex_contigs,
        signal=signal,
        sexes=sexes,
        inference=inference,
        cohort_gc=cohort_gc,
        cohort_map=cohort_map,
        cohort_n_mask=cohort_n_mask,
        cohort_gc_q=cohort_gc_q,
    )
    branch_fits = list(cnv_fit.branches)
    del cnv_cohort

    if config.mode == "prenatal":
        if not prenatal_branch_fits:
            raise ReferenceError("prenatal branch models were not initialized")
        for fit in prenatal_branch_fits:
            if fit.num_rows == 0:
                raise ReferenceError(
                    f"prenatal reference branch {fit.branch!r} produced 0 bins "
                    "(prenatal mode requires both autosomal and chrY/MSY contigs)"
                )
            branch_fits.append(fit)

    p_max = max((b.pca_rank for b in branch_fits), default=0)
    built_branches = tuple(b.branch for b in branch_fits)
    branch_pca_ranks = dict(cnv_fit.branch_pca_ranks)
    for b in branch_fits:
        branch_pca_ranks.setdefault(b.branch, b.pca_rank)

    if is_flat:
        resolved_sex_cutoff = resolve_flat_sex_cutoff(
            sex_contigs, signal, explicit_cutoff=config.sex_cutoff
        )
    elif config.sex_cutoff is not None:
        resolved_sex_cutoff = config.sex_cutoff
    elif inference is not None and inference.passed:
        resolved_sex_cutoff = inference.cutoff
    else:
        resolved_sex_cutoff = None
    ref_meta = ReferenceMetadata(
        bin_size=bin_size,
        contig_lengths=contig_lengths,
        branches=built_branches,
        autosomal_contigs=autosomes,
        sex_contigs=sex_contigs,
        pca_components=(
            config.pca_components if config.pca_components is not None else p_max
        ),
        mode=AnalysisMode(config.mode),
        prenatal_bin_size=(
            config.prenatal_bin_size if config.mode == "prenatal" else None
        ),
        sample_count=n_samples,
        sex_signal_contig=signal,
        sex_cutoff=resolved_sex_cutoff,
        sex_source=sex_source,
        sample_sexes=sexes,
        sex_inference=(
            {
                "passed": inference.passed,
                "cutoff": inference.cutoff,
                "fractions": list(inference.fractions),
                "reason": inference.reason,
                "quarantined_indices": [
                    int(i) for i in np.flatnonzero(inference.quarantined_mask)
                ],
            }
            if inference is not None
            else None
        ),
        max_batch_memory_mb=config.max_batch_memory_mb,
        flat=is_flat,
        gc_corrected=(config.gc is not None) or is_flat,
        mappability_corrected=config.mappability is not None,
        fragmentomics_corrected=frag_corrected,
        min_mappability=config.min_mappability,
        branch_pca_ranks=branch_pca_ranks,
        filters=first_filters,
        cohort_qc=(screening.to_parquet_summary() if screening is not None else None),
        branch_sys_var_log2=dict(cnv_fit.branch_sys_var_log2),
        repeat_mask_summary=cnv_fit.repeat_mask_summary,
        prenatal=prenatal_meta if config.mode == "prenatal" else None,
    )
    return assemble_reference_table(
        branch_fits,
        contig_order=tuple(contig_lengths.keys()),
        metadata=ref_meta.build_arrow_metadata(),
    )


def _resolve_dm_disk_entries(
    cohort: Cohort, entries: Sequence[SamplesheetEntry]
) -> tuple[SamplesheetEntry, ...] | None:
    """Resolve readable disk sample entries aligned to cohort columns."""
    n_samples = int(cohort.counts.shape[1])
    if len(cohort.paths) == n_samples and all(p.is_file() for p in cohort.paths):
        return tuple(
            SamplesheetEntry(filepath=p, sex=e.sex, ff=e.ff)
            for p, e in zip(cohort.paths, entries, strict=True)
        )
    if len(entries) == n_samples and all(e.filepath.is_file() for e in entries):
        return tuple(entries)
    return None


def _validate_config(config: ReferenceConfig) -> None:
    """Validate reference build configuration parameters and input paths."""
    if config.mode == "prenatal":
        if config.fasta is not None:
            raise ReferenceError(
                "Flat FASTA references are only supported in --mode germline; "
                "--mode prenatal requires a cohort --samplesheet."
            )
        if config.prenatal_bin_size < 1:
            raise ReferenceError("prenatal_bin_size must be a positive integer")
        if config.bin_size is not None and config.prenatal_bin_size < config.bin_size:
            raise ReferenceError(
                f"prenatal_bin_size ({config.prenatal_bin_size}) must be >= "
                f"bin_size ({config.bin_size})"
            )
    if config.samplesheet_path is not None and config.entries:
        raise ReferenceError("provide either samplesheet_path or entries, not both")
    if config.entries:
        seen_paths: set[Path] = set()
        for entry in config.entries:
            resolved_entry = entry.filepath.expanduser().resolve()
            if resolved_entry in seen_paths:
                raise ReferenceError(f"duplicate sample entry path: {entry.filepath}")
            seen_paths.add(resolved_entry)
    has_samples, has_fasta = (
        bool(config.entries or config.samplesheet_path),
        config.fasta is not None,
    )
    if not has_samples and not has_fasta:
        raise ReferenceError(
            "provide sample Parquet entries or a FASTA to build a flat reference"
        )
    if has_samples and has_fasta:
        raise ReferenceError(
            "provide either sample Parquet entries or a FASTA, not both"
        )
    if config.all_contigs and not has_fasta:
        logger.warning(
            "--all-contigs applies only to --fasta flat references; cohort contigs follow sample headers"
        )
    if has_fasta and (config.bin_size is None or config.bin_size <= 0):
        raise ReferenceError("bin_size must be a positive integer when using a FASTA")
    if config.pca_components is not None and config.pca_components < 1:
        raise ReferenceError("pca_components must be a positive integer")
    for val, name in [
        (config.min_cohort_size, "min_cohort_size"),
        (config.min_sex_group_size, "min_sex_group_size"),
    ]:
        if val < 1:
            raise ReferenceError(f"{name} must be a positive integer")
    if config.max_batch_memory_mb < 1:
        raise ReferenceError("max_batch_memory_mb must be a positive integer")
    try:
        validate_min_mappability(config.min_mappability)
    except CovariateError as err:
        raise ReferenceError(str(err)) from err
    if config.sex_cutoff is not None and (
        not math.isfinite(config.sex_cutoff) or not (0.0 <= config.sex_cutoff <= 1.0)
    ):
        raise ReferenceError("sex_cutoff must be a finite number in [0, 1]")


def _resolve_contig_roles(
    cohort: Cohort, config: ReferenceConfig
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Partition cohort contigs into autosomal and sex-chromosome sets."""
    ordered, avail = tuple(dict.fromkeys(cohort.contigs)), set(cohort.contigs)
    is_flat = config.fasta is not None
    if config.sex_contigs is None:
        sex_contigs = (
            () if is_flat else tuple(n for n in DEFAULT_SEX_CONTIGS if n in avail)
        )
    else:
        sex_contigs = tuple(dict.fromkeys(config.sex_contigs))
        if any(n not in avail for n in sex_contigs):
            unknown = ", ".join(n for n in sex_contigs if n not in avail)
            raise ReferenceError(f"unknown sex contig(s): {unknown}")

    autosomes = (
        tuple(n for n in ordered if n not in set(sex_contigs))
        if config.autosomal_contigs is None
        else tuple(dict.fromkeys(config.autosomal_contigs))
    )
    if any(n not in avail for n in autosomes):
        unknown_auto = ", ".join(n for n in autosomes if n not in avail)
        raise ReferenceError(f"unknown autosomal contig(s): {unknown_auto}")
    if set(autosomes) & set(sex_contigs):
        overlap = ", ".join(sorted(set(autosomes) & set(sex_contigs)))
        raise ReferenceError(
            f"autosomal and sex contig sets must be disjoint: {overlap}"
        )
    if not autosomes:
        raise ReferenceError("reference requires at least one autosomal contig")
    return autosomes, sex_contigs


def _resolve_sexes(
    cohort: Cohort,
    config: ReferenceConfig,
    sex_contigs: tuple[str, ...],
    signal: str | None,
    usable: NDArray[np.bool_],
) -> tuple[tuple[SexLabel, ...] | None, str, SexInference | None]:
    """Resolve sample sex assignments, 2D outlier quarantine, and signal cutoff."""
    if not sex_contigs:
        return None, "none", None
    explicit: tuple[SexLabel | None, ...] | None = (
        tuple(
            "male" if e.sex == "M" else ("female" if e.sex == "F" else None)
            for e in config.entries
        )
        if config.entries and len(config.entries) == cohort.counts.shape[1]
        else None
    )
    all_labeled = explicit is not None and all(x is not None for x in explicit)
    if signal is None:
        if all_labeled and explicit is not None:
            lbls_only: tuple[SexLabel, ...] = tuple(
                "male" if x == "male" else "female" for x in explicit
            )
            return lbls_only, "samplesheet", None
        return None, "none", None
    inference = infer_germline_sex_2d(
        cohort,
        usable,
        min_group_size=config.min_sex_group_size,
        signal_contig=signal,
        cutoff=config.sex_cutoff,
        explicit_labels=explicit,
    )
    if all_labeled and explicit is not None:
        lbls: tuple[SexLabel, ...] = tuple(
            "male" if x == "male" else "female" for x in explicit
        )
        return lbls, "samplesheet", inference
    if not inference.passed or inference.labels is None:
        return None, "none", inference
    return inference.labels, "inferred", inference


def _resolve_sex_signal(cohort: Cohort, config: ReferenceConfig) -> str | None:
    """Identify the sex-signal contig available in the cohort."""
    avail, req = set(cohort.contigs), config.sex_signal_contig
    if req is None:
        return next((n for n in DEFAULT_SEX_SIGNAL_CONTIGS if n in avail), None)
    if req not in avail:
        raise ReferenceError(f"unknown sex-signal contig {req!r}")
    return req


run_reference: Final = run
