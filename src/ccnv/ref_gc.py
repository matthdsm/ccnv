"""Pre-parse a reference FASTA into a reusable Schema v2.0.0 GC track Parquet artifact."""

from __future__ import annotations

import logging
from pathlib import Path

import pyarrow as pa

from ccnv._core import scan_fasta_gc_counts
from ccnv.io.parquet import write_gc_track_parquet
from ccnv.io.tracks import read_fasta_contigs
from ccnv.models import (
    DEFAULT_BIN_SIZE,
    GC_TRACK_SCHEMA,
    MAX_SCHEMA_COORD,
    NUM_GC_QUANTILES,
    CovariateError,
    GcTrackMetadata,
    ReferenceError,
    ReferenceGCConfig,
    ReferenceGCOutputs,
    SchemaError,
    gc_track_path,
    qc_json_path,
)
from ccnv.qc.sample import (
    build_ref_gc_qc_payload,
    compute_stage_fingerprints,
    resolve_run_metadata,
    start_run_timer,
    write_qc_json,
)

logger = logging.getLogger(__name__)

__all__ = [
    "build_gc_track_table",
    "run",
    "run_reference_gc",
]


def build_gc_track_table(
    fasta: Path | str,
    *,
    bin_size: int = DEFAULT_BIN_SIZE,
    all_contigs: bool = False,
    threads: int = 1,
) -> pa.Table:
    """Scan a FASTA file once and assemble a Schema v2.0.0 GC track Arrow table."""
    if isinstance(bin_size, bool) or not isinstance(bin_size, int) or bin_size <= 0:
        raise CovariateError("bin_size must be a positive integer")
    if bin_size > MAX_SCHEMA_COORD:
        raise CovariateError(
            f"bin_size {bin_size} exceeds uint32 bounds ({MAX_SCHEMA_COORD})"
        )
    if isinstance(threads, bool) or not isinstance(threads, int) or threads <= 0:
        raise CovariateError("threads must be a positive integer")

    fasta_path = Path(fasta).expanduser()
    contigs = read_fasta_contigs(fasta_path, all_contigs=all_contigs)
    meta = GcTrackMetadata(
        bin_size=bin_size,
        contig_lengths=contigs,
        contig_order=tuple(contigs.keys()),
    )
    gc_bases, valid_bases, gc_quantile_counts = scan_fasta_gc_counts(
        str(fasta_path),
        list(contigs.items()),
        bin_size,
        threads,
    )
    schema = GC_TRACK_SCHEMA.with_metadata(meta.build_arrow_metadata())
    q_flat = pa.array(gc_quantile_counts.ravel(), type=pa.uint32())
    return pa.table(
        {
            "gc_bases": pa.array(gc_bases, type=pa.uint32()),
            "valid_bases": pa.array(valid_bases, type=pa.uint32()),
            "gc_quantile_counts": pa.FixedSizeListArray.from_arrays(
                q_flat, NUM_GC_QUANTILES
            ),
        },
        schema=schema,
    )


def run_reference_gc(config: ReferenceGCConfig) -> ReferenceGCOutputs:
    """Pre-parse a reference FASTA into ``<prefix>.gc.ccnv`` and stage-tagged QC JSON."""
    started_at, started = start_run_timer()
    out_prefix = (
        config.prefix
        if config.prefix is not None
        else config.fasta.expanduser().with_suffix("")
    )
    table = build_gc_track_table(
        config.fasta,
        bin_size=config.bin_size,
        all_contigs=config.all_contigs,
        threads=config.threads,
    )
    target_path = gc_track_path(out_prefix)
    logger.debug("writing GC track parquet %s (%d rows)", target_path, table.num_rows)
    try:
        written_track = write_gc_track_parquet(table, target_path)
    except (SchemaError, OSError, pa.ArrowException) as error:
        raise ReferenceError(
            f"failed to write GC track parquet {target_path}: {error}"
        ) from error

    qc_path = qc_json_path(out_prefix, "ref-gc")
    try:
        inputs_fp, outputs_fp = compute_stage_fingerprints(
            {"fasta": config.fasta},
            {"gc_track": written_track},
            checksum=config.checksum,
            threads=config.threads,
        )
        qc_payload = build_ref_gc_qc_payload(
            table,
            run=resolve_run_metadata(
                "ref-gc",
                config,
                inputs=inputs_fp,
                outputs=outputs_fp,
                started_at=started_at,
                started=started,
            ),
        )
        written_qc = write_qc_json(qc_path, qc_payload)
    except OSError as error:
        raise ReferenceError(
            f"failed to write ref-gc QC report {qc_path}: {error}"
        ) from error
    logger.debug("wrote GC track %s and QC %s", written_track, written_qc)
    return ReferenceGCOutputs(gc_track=written_track, qc_json=written_qc)


run = run_reference_gc
