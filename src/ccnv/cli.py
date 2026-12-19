"""Thin command-line interface for ccnv pipeline stages."""

import json
import logging
import math
import sys
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from enum import StrEnum
from pathlib import Path
from time import perf_counter
from typing import Annotated, NoReturn

import typer
import typer.core
import typer.main

from ccnv import __version__
from ccnv.models.config import (
    DEFAULT_BIN_SIZE,
    DEFAULT_MIN_MAPPABILITY,
    DEFAULT_THREADS,
    MAX_SCHEMA_COORD,
    AnalysisMode,
    CohortQcAction,
    ExtractConfig,
    PredictConfig,
    QCStage,
    ReadFilters,
    ReferenceConfig,
    ReferenceGCConfig,
    ReferenceQCConfig,
    SexBranch,
)
from ccnv.models.exceptions import CcnvError


def _version_callback(ctx: typer.Context, value: bool) -> None:
    """Print application version and exit eagerly before argument validation."""
    if not value or ctx.resilient_parsing:
        return
    typer.echo(f"ccnv {__version__}")
    raise typer.Exit()


def _build_version_option() -> typer.CallbackParam:
    """Compile an eager -v/--version option via Typer's public Option API."""
    probe = typer.Typer()

    @probe.command()
    def _probe(
        version: Annotated[
            bool,
            typer.Option(
                "-v",
                "--version",
                callback=_version_callback,
                is_eager=True,
                help="Show version and exit",
            ),
        ] = False,
    ) -> None:
        pass

    option = typer.main.get_command(probe).params[0]
    option.expose_value = False
    return option


_VERSION_OPTION = _build_version_option()


class _VersionCommand(typer.core.TyperCommand):
    """Typer command injecting eager -v/--version handling."""

    def get_params(self, ctx: typer.Context) -> list[typer.CallbackParam]:
        return [*super().get_params(ctx), _VERSION_OPTION]


class _VersionGroup(typer.core.TyperGroup):
    """Typer group injecting eager -v/--version handling."""

    def get_params(self, ctx: typer.Context) -> list[typer.CallbackParam]:
        return [*super().get_params(ctx), _VERSION_OPTION]


app = typer.Typer(
    name="ccnv",
    cls=_VersionGroup,
    no_args_is_help=True,
    context_settings={"help_option_names": ["-h", "--help"]},
)

cli_logger = logging.getLogger("ccnv.cli")


class LogLevel(StrEnum):
    """Python logging levels accepted by ``--loglevel``."""

    debug = "DEBUG"
    info = "INFO"
    warning = "WARNING"
    error = "ERROR"
    critical = "CRITICAL"


def configure_logging(level: LogLevel) -> None:
    """Send ``ccnv`` logs to stderr at the requested level."""

    logger = logging.getLogger("ccnv")
    logger.setLevel(level.value)
    logger.propagate = False
    handler = next(
        (item for item in logger.handlers if item.name == "ccnv"),
        None,
    )
    if handler is None:
        handler = logging.StreamHandler(sys.stderr)
        handler.name = "ccnv"
        handler.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
        logger.addHandler(handler)
    elif isinstance(handler, logging.StreamHandler):
        handler.stream = sys.stderr
    handler.setLevel(level.value)


LogLevelOption = Annotated[
    LogLevel,
    typer.Option(
        "--loglevel",
        case_sensitive=False,
        help="Logging verbosity for pipeline steps",
    ),
]

ChecksumOption = Annotated[
    bool,
    typer.Option(
        "--checksum/--no-checksum",
        help="Compute SHA-256 checksums for input and output files in QC JSON",
    ),
]

ModeOption = Annotated[
    AnalysisMode,
    typer.Option(
        "--mode",
        case_sensitive=False,
        help="Analysis mode: germline constitutional CNV or prenatal NIPS cfDNA",
    ),
]

MappabilityOption = Annotated[
    Path | None,
    typer.Option(
        "--mappability",
        exists=True,
        file_okay=True,
        dir_okay=False,
        readable=True,
        help=(
            "Mappability BigWig (.bw/.bigWig) track for covariate normalization "
            "(k-mer length should roughly match average sequencing read length)"
        ),
    ),
]

GcOption = Annotated[
    Path | None,
    typer.Option(
        "--gc",
        exists=True,
        file_okay=True,
        dir_okay=False,
        readable=True,
        help=(
            "GC content track (.gc.ccnv/.ccnv, .bw/.bigWig, "
            ".bed/.bedgraph/.tsv/.txt (plain or .gz/.bgz/.bgzf), or "
            ".fa/.fasta/.fna)"
        ),
    ),
]


def _require_positive_float(value: float | None) -> float | None:
    if value is not None and (not math.isfinite(value) or value <= 0.0):
        raise typer.BadParameter("must be a finite positive number (> 0)")
    return value


def _require_finite_unit_float(value: float | None) -> float | None:
    if value is not None and (not math.isfinite(value) or value < 0.0 or value > 1.0):
        raise typer.BadParameter("must be a finite number in [0, 1]")
    return value


def _require_mosaic_fraction(value: float) -> float:
    if not math.isfinite(value) or value < 0.05 or value > 0.85:
        raise typer.BadParameter("must be a finite number in [0.05, 0.85]")
    return value


MinMappabilityOption = Annotated[
    float,
    typer.Option(
        "--min-mappability",
        min=0.0,
        max=1.0,
        callback=_require_finite_unit_float,
        help="Minimum bin mappability in [0, 1] required to stay unmasked",
    ),
]

FastaOption = Annotated[
    Path | None,
    typer.Option(
        exists=True,
        file_okay=True,
        dir_okay=False,
        readable=True,
        help="Reference FASTA required for CRAM inputs",
    ),
]


@app.command(cls=_VersionCommand)
def extract(
    ctx: typer.Context,
    alignment: Annotated[
        Path,
        typer.Argument(
            exists=True,
            file_okay=True,
            dir_okay=False,
            readable=True,
            help=(
                "BAM or CRAM input; single-threaded extraction streams without an "
                "index, while --threads > 1 requires a .bai, .csi, or .crai index"
            ),
        ),
    ],
    prefix: Annotated[
        Path | None,
        typer.Option(
            help="Output path prefix; writes PREFIX.ccnv and PREFIX.ccnv.extract_qc.json"
        ),
    ] = None,
    bin_size: Annotated[
        int, typer.Option(min=1, max=MAX_SCHEMA_COORD, help="Target bin size in bases")
    ] = DEFAULT_BIN_SIZE,
    fasta: FastaOption = None,
    min_mapq: Annotated[
        int,
        typer.Option("--min-mapq", min=0, help="Minimum mapping quality to keep"),
    ] = 1,
    keep_duplicates: Annotated[
        bool, typer.Option("--keep-duplicates", help="Keep SAM duplicate reads")
    ] = False,
    keep_secondary: Annotated[
        bool, typer.Option("--keep-secondary", help="Keep secondary alignments")
    ] = False,
    keep_supplementary: Annotated[
        bool,
        typer.Option("--keep-supplementary", help="Keep supplementary alignments"),
    ] = False,
    allow_improper_pairs: Annotated[
        bool,
        typer.Option(
            "--allow-improper-pairs",
            help="Keep paired reads that are not proper pairs",
        ),
    ] = False,
    all_contigs: Annotated[
        bool,
        typer.Option(
            "--all-contigs",
            help="Bin every header contig instead of canonical chromosomes only",
        ),
    ] = False,
    threads: Annotated[
        int,
        typer.Option(
            "-t",
            "--threads",
            min=1,
            help=(
                "CPU budget for parallel 50 Mb tile streaming and BAM/CRAM "
                "decompression (requires alignment index when > 1)"
            ),
        ),
    ] = DEFAULT_THREADS,
    checksum: ChecksumOption = True,
    loglevel: LogLevelOption = LogLevel.warning,
) -> None:
    """Extract binned counts from one alignment into canonical sample Parquet."""

    resolved_prefix = prefix if prefix is not None else alignment.with_suffix("")
    with _cli_run_context(
        ctx,
        command="extract",
        prefix=resolved_prefix,
        loglevel=loglevel,
    ):
        config = ExtractConfig(
            alignment,
            resolved_prefix,
            bin_size,
            fasta=fasta,
            filters=ReadFilters(
                min_mapping_quality=min_mapq,
                exclude_duplicates=not keep_duplicates,
                exclude_secondary=not keep_secondary,
                exclude_supplementary=not keep_supplementary,
                require_proper_pair=not allow_improper_pairs,
            ),
            threads=threads,
            all_contigs=all_contigs,
            checksum=checksum,
        )
        from ccnv.extract import run as run_extract

        run_extract(config)


@app.command(cls=_VersionCommand)
def reference(
    ctx: typer.Context,
    prefix: Annotated[
        Path,
        typer.Option(
            help="Output path prefix; writes PREFIX.ccnv and PREFIX.ccnv.reference_qc.json"
        ),
    ],
    samplesheet: Annotated[
        Path | None,
        typer.Option(
            "-s",
            "--samplesheet",
            exists=True,
            file_okay=True,
            dir_okay=False,
            readable=True,
            help="Root-list samplesheet (.yaml, .yml, or .json) describing the cohort",
        ),
    ] = None,
    fasta: Annotated[
        Path | None,
        typer.Option(
            "--fasta",
            exists=True,
            file_okay=True,
            dir_okay=False,
            readable=True,
            help="Reference FASTA for flat reference building",
        ),
    ] = None,
    mode: ModeOption = AnalysisMode.germline,
    prenatal_binsize: Annotated[
        int,
        typer.Option(
            "--prenatal-binsize",
            min=1,
            help="Bin size in bases for prenatal models (default: 100000)",
        ),
    ] = 100_000,
    bin_size: Annotated[
        int | None,
        typer.Option(
            min=1,
            max=MAX_SCHEMA_COORD,
            help="Target bin size in bases (default: cohort native size, or 5000 for --fasta)",
        ),
    ] = None,
    all_contigs: Annotated[
        bool,
        typer.Option(
            "--all-contigs",
            help="Include every FASTA contig in a flat reference",
        ),
    ] = False,
    autosomal_contig: Annotated[
        list[str] | None,
        typer.Option(
            "--autosomal-contig",
            help="Autosomal contig name; repeat as needed",
        ),
    ] = None,
    sex_contig: Annotated[
        list[str] | None,
        typer.Option("--sex-contig", help="Sex contig name; repeat as needed"),
    ] = None,
    sex_signal_contig: Annotated[
        str | None,
        typer.Option(help="Contig used for inferred sex; higher fraction is male"),
    ] = None,
    sex_cutoff: Annotated[
        float | None,
        typer.Option(
            "--sex-cutoff",
            min=0.0,
            max=1.0,
            callback=_require_finite_unit_float,
            help="Signal-contig coverage fraction cutoff; samples above it are male",
        ),
    ] = None,
    pca_components: Annotated[
        int | None,
        typer.Option(
            min=1,
            help="Maximum PCA components per branch (defaults to dynamic SVHT rank)",
        ),
    ] = None,
    max_batch_memory_mb: Annotated[
        int,
        typer.Option(min=1, help="Maximum memory in MiB for distance batches"),
    ] = 256,
    min_cohort_size: Annotated[
        int,
        typer.Option(
            min=1,
            help="Minimum samples required for the autosomal branch",
        ),
    ] = 10,
    min_sex_group_size: Annotated[
        int, typer.Option(min=1, help="Minimum samples per sex for a sex-contig branch")
    ] = 5,
    qc_report: Annotated[
        bool,
        typer.Option(
            "--qc-report/--no-qc-report",
            help="Generate reference quality control report",
        ),
    ] = True,
    cohort_qc_action: Annotated[
        CohortQcAction,
        typer.Option(
            "--cohort-qc-action",
            help=(
                "Policy for anomalous control samples flagged before reference "
                "fitting (exclude, warn, or fail)"
            ),
        ),
    ] = CohortQcAction.exclude,
    mappability: MappabilityOption = None,
    gc: GcOption = None,
    min_mappability: MinMappabilityOption = DEFAULT_MIN_MAPPABILITY,
    threads: Annotated[
        int,
        typer.Option(
            "-t",
            "--threads",
            min=1,
            help="CPU budget for parallel loading and reference modeling",
        ),
    ] = DEFAULT_THREADS,
    checksum: ChecksumOption = True,
    loglevel: LogLevelOption = LogLevel.warning,
) -> None:
    """Build a reference model from control samples or a flat FASTA layout."""

    if samplesheet is None and fasta is None:
        _fail(ValueError("provide exactly one of --samplesheet or --fasta"), 2)
    if samplesheet is not None and fasta is not None:
        _fail(ValueError("provide either --samplesheet or --fasta, not both"), 2)

    effective_bin_size = (
        DEFAULT_BIN_SIZE if (bin_size is None and fasta is not None) else bin_size
    )
    with _cli_run_context(
        ctx,
        command="reference",
        prefix=prefix,
        loglevel=loglevel,
        param_overrides={"bin_size": effective_bin_size},
    ):
        from ccnv.reference import run as run_reference

        run_reference(
            ReferenceConfig(
                all_contigs=all_contigs,
                autosomal_contigs=(
                    tuple(autosomal_contig) if autosomal_contig else None
                ),
                bin_size=effective_bin_size,
                checksum=checksum,
                cohort_qc_action=cohort_qc_action,
                fasta=fasta,
                gc=gc,
                mappability=mappability,
                max_batch_memory_mb=max_batch_memory_mb,
                min_cohort_size=min_cohort_size,
                min_mappability=min_mappability,
                min_sex_group_size=min_sex_group_size,
                mode=mode,
                pca_components=pca_components,
                prefix=prefix,
                prenatal_bin_size=prenatal_binsize,
                qc_report=qc_report,
                samplesheet_path=samplesheet,
                sex_contigs=(tuple(sex_contig) if sex_contig is not None else None),
                sex_cutoff=sex_cutoff,
                sex_signal_contig=sex_signal_contig,
                threads=threads,
            )
        )


@app.command(name="ref-gc", cls=_VersionCommand)
def ref_gc(
    ctx: typer.Context,
    fasta: Annotated[
        Path,
        typer.Argument(
            exists=True,
            file_okay=True,
            dir_okay=False,
            readable=True,
            help="Uncompressed reference FASTA (.fa/.fasta/.fna; optional .fai enables parallel scanning)",
        ),
    ],
    prefix: Annotated[
        Path | None,
        typer.Option(
            help=(
                "Output path prefix; writes PREFIX.gc.ccnv and PREFIX.ccnv.ref_gc_qc.json "
                "(defaults to FASTA path without suffix)"
            ),
        ),
    ] = None,
    bin_size: Annotated[
        int,
        typer.Option(
            min=1,
            max=MAX_SCHEMA_COORD,
            help="Base bin size in bases (coarsenable to integer multiples)",
        ),
    ] = DEFAULT_BIN_SIZE,
    all_contigs: Annotated[
        bool,
        typer.Option(
            "--all-contigs",
            help="Scan every FASTA contig instead of canonical chromosomes only",
        ),
    ] = False,
    threads: Annotated[
        int,
        typer.Option(
            "-t",
            "--threads",
            min=1,
            help="Worker threads for parallel per-contig scanning when a .fai index is present",
        ),
    ] = DEFAULT_THREADS,
    checksum: ChecksumOption = True,
    loglevel: LogLevelOption = LogLevel.warning,
) -> None:
    """Pre-parse a reference FASTA into a fast-loading ccnv GC track Parquet file."""

    resolved_prefix = prefix if prefix is not None else fasta.with_suffix("")
    with _cli_run_context(
        ctx,
        command="ref-gc",
        prefix=resolved_prefix,
        loglevel=loglevel,
    ):
        from ccnv.ref_gc import run_reference_gc

        run_reference_gc(
            ReferenceGCConfig(
                fasta=fasta,
                prefix=resolved_prefix,
                bin_size=bin_size,
                all_contigs=all_contigs,
                threads=threads,
                checksum=checksum,
            )
        )


@app.command(name="ref-qc", cls=_VersionCommand)
def ref_qc(
    ctx: typer.Context,
    reference: Annotated[
        Path,
        typer.Argument(
            exists=True,
            file_okay=True,
            dir_okay=False,
            readable=True,
            help="Reference Parquet file (.ccnv)",
        ),
    ],
    prefix: Annotated[
        Path | None,
        typer.Option(
            help=(
                "Prefix for report output; writes PREFIX.ccnv.ref_qc.json (defaults to "
                "reference path without suffix)"
            ),
        ),
    ] = None,
    checksum: ChecksumOption = True,
    loglevel: LogLevelOption = LogLevel.warning,
) -> None:
    """Analyze an existing reference model and evaluate quality control metrics."""

    resolved_prefix = prefix if prefix is not None else reference.with_suffix("")
    with _cli_run_context(
        ctx,
        command="ref-qc",
        prefix=resolved_prefix,
        loglevel=loglevel,
    ):
        from ccnv.ref_qc import run_reference_qc

        run_reference_qc(
            ReferenceQCConfig(reference=reference, prefix=prefix, checksum=checksum)
        )


@app.command(cls=_VersionCommand)
def predict(
    ctx: typer.Context,
    sample: Annotated[
        Path,
        typer.Argument(
            exists=True,
            file_okay=True,
            dir_okay=False,
            readable=True,
            help="BAM, CRAM, or sample Parquet input",
        ),
    ],
    reference: Annotated[
        Path,
        typer.Argument(
            exists=True,
            file_okay=True,
            dir_okay=False,
            readable=True,
            help="Reference Parquet input",
        ),
    ],
    prefix: Annotated[
        Path | None,
        typer.Option(
            "--prefix",
            "-o",
            help="Output path prefix for BED, VCF, and HTML deliverables",
        ),
    ] = None,
    sex: Annotated[
        SexBranch,
        typer.Option(help="Sex branch used for gonosome models"),
    ] = SexBranch.autosomal,
    penalty: Annotated[
        float,
        typer.Option(
            callback=_require_positive_float,
            help="Breakpoint penalty multiplier (gamma) for variance-inflated BIC segmentation",
        ),
    ] = 1.0,
    z_threshold: Annotated[
        float,
        typer.Option(
            "--z-threshold",
            callback=_require_positive_float,
            help="Absolute segment z call cutoff",
        ),
    ] = 5.0,
    ratio_threshold: Annotated[
        float | None,
        typer.Option(
            "--ratio-threshold",
            callback=_require_positive_float,
            help="Absolute log2-ratio call cutoff; overrides z-score calling",
        ),
    ] = None,
    min_reference_bins: Annotated[
        int,
        typer.Option(
            "--min-reference-bins",
            min=1,
            help="Minimum within-sample reference bins",
        ),
    ] = 3,
    mask_repeats: Annotated[
        int,
        typer.Option(
            "--mask-repeats",
            min=1,
            help="Within-sample masking iterations",
        ),
    ] = 3,
    max_blacklist_gap: Annotated[
        int,
        typer.Option(
            "--max-blacklist-gap",
            min=0,
            help="Maximum masked gap bridged during segmentation",
        ),
    ] = 2_000_000,
    mosaic: Annotated[
        bool,
        typer.Option(
            "--mosaic/--no-mosaic",
            help=(
                "Enable germline sub-clonal mosaic CNV calling (--no-mosaic "
                "restricts germline calling to discrete integer copy numbers)"
            ),
        ),
    ] = True,
    min_mosaic_fraction: Annotated[
        float,
        typer.Option(
            "--min-mosaic-fraction",
            min=0.05,
            max=0.85,
            callback=_require_mosaic_fraction,
            help="Minimum cellular mosaic fraction in [0.05, 0.85] for germline mosaic calling",
        ),
    ] = 0.15,
    plot: Annotated[
        bool,
        typer.Option("--plot/--no-plot", help="Write an interactive genome HTML plot"),
    ] = True,
    cytobands: Annotated[
        Path | None,
        typer.Option(
            "--cytobands",
            exists=True,
            file_okay=True,
            dir_okay=False,
            readable=True,
            help=(
                "Cytoband BED/TSV file (.txt/.bed/.gz) for ISCN call notations and "
                "plot ideograms (overrides bundled GRCh38 cytobands)"
            ),
        ),
    ] = None,
    genes: Annotated[
        Path | None,
        typer.Option(
            "--genes",
            exists=True,
            file_okay=True,
            dir_okay=False,
            readable=True,
            help=(
                "Gene track file (.bed/.tsv/.gtf/.gff/.gff3, plain or .gz/.bgz) "
                "to visualize in the HTML plot (overrides bundled GRCh38 clinical genes)"
            ),
        ),
    ] = None,
    vcf: Annotated[
        bool,
        typer.Option(
            "--vcf/--no-vcf",
            help="Write VCFv4.2 outputs for segments and calls (use --bins-vcf for per-bin VCF)",
        ),
    ] = True,
    bins_vcf: Annotated[
        bool,
        typer.Option(
            "--bins-vcf/--no-bins-vcf",
            help="Write bin-level VCFv4.2 output when --vcf is enabled",
        ),
    ] = False,
    threads: Annotated[
        int,
        typer.Option(
            "--threads",
            "-t",
            min=1,
            help="Worker threads for direct BAM/CRAM streaming and deliverable generation",
        ),
    ] = DEFAULT_THREADS,
    fasta: FastaOption = None,
    mappability: MappabilityOption = None,
    gc: GcOption = None,
    min_mappability: MinMappabilityOption = DEFAULT_MIN_MAPPABILITY,
    mode: ModeOption = AnalysisMode.germline,
    twins: Annotated[
        bool,
        typer.Option(
            "--twins/--no-twins",
            help=(
                "Declare a known twin pregnancy in prenatal mode (--no-twins "
                "preserves singleton calling and emits an advisory warning on "
                "suspected opposite-sex twins)"
            ),
        ),
    ] = False,
    checksum: ChecksumOption = True,
    loglevel: LogLevelOption = LogLevel.warning,
) -> None:
    """Predict copy-number events for one sample."""

    resolved_prefix = prefix if prefix is not None else sample.with_suffix("")
    with _cli_run_context(
        ctx,
        command="predict",
        prefix=resolved_prefix,
        loglevel=loglevel,
    ):
        from ccnv.predict import run as run_predict

        run_predict(
            PredictConfig(
                sample=sample,
                reference=reference,
                prefix=resolved_prefix,
                sex=sex,
                penalty=penalty,
                z_threshold=z_threshold,
                ratio_threshold=ratio_threshold,
                min_reference_bins=min_reference_bins,
                mask_repeats=mask_repeats,
                max_blacklist_gap=max_blacklist_gap,
                mosaic=mosaic,
                min_mosaic_fraction=min_mosaic_fraction,
                plot=plot,
                vcf=vcf,
                bins_vcf=bins_vcf,
                cytobands=cytobands,
                genes=genes,
                mappability=mappability,
                gc=gc,
                fasta=fasta,
                min_mappability=min_mappability,
                mode=mode,
                twins=twins,
                threads=threads,
                checksum=checksum,
            )
        )


def _resolve_cli_argv(command: QCStage) -> list[str]:
    if len(sys.argv) >= 2 and sys.argv[1] == command:
        return ["ccnv", *sys.argv[1:]]
    return ["ccnv", command]


@contextmanager
def _cli_run_context(
    ctx: typer.Context,
    *,
    command: QCStage,
    prefix: Path,
    loglevel: LogLevel,
    param_overrides: Mapping[str, object] | None = None,
) -> Iterator[None]:
    configure_logging(loglevel)
    started = perf_counter()
    params: dict[str, object] = dict(ctx.params)
    if param_overrides:
        params.update(param_overrides)
    if "prefix" in params:
        params["prefix"] = prefix
    try:
        from ccnv.qc.sample import run_provenance_scope, sanitize_qc_payload

        with run_provenance_scope(
            command=command,
            parameters=params,
            argv=_resolve_cli_argv(command),
            loglevel=loglevel.value,
        ) as base_run:
            if cli_logger.isEnabledFor(logging.DEBUG):
                cli_logger.debug(
                    "starting %s: tool=%s version=%s core_version=%s schema_version=%s parameters=%s",
                    command,
                    base_run["tool"],
                    base_run["version"],
                    base_run["core_version"],
                    base_run["schema_version"],
                    json.dumps(
                        sanitize_qc_payload(params, round_floats=False), sort_keys=True
                    ),
                )
            yield
            cli_logger.debug(
                "%s completed in %.3f s", command, perf_counter() - started
            )
    except (CcnvError, ValueError, OSError) as error:
        _fail(error, 1)


def _fail(error: BaseException, code: int) -> NoReturn:
    """Print error message to stderr and terminate CLI with given exit code."""
    typer.secho(str(error), err=True, fg="red")
    raise typer.Exit(code=code) from error


if __name__ == "__main__":
    app()
