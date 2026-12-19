"""Quality control orchestrator for reference models."""

from __future__ import annotations

import pyarrow as pa

from ccnv.io.parquet import read_reference_parquet
from ccnv.models import (
    ReferenceQCConfig,
    ReferenceQCError,
    ReferenceQCOutputs,
    SchemaError,
)
from ccnv.qc.reference import run_reference_qc_on_table
from ccnv.qc.sample import (
    compute_stage_fingerprints,
    resolve_run_metadata,
    start_run_timer,
)

__all__ = ["ReferenceQCError", "run_reference_qc"]


def run_reference_qc(config: ReferenceQCConfig) -> ReferenceQCOutputs:
    """Audit a reference Parquet file, print a summary to stderr, and write ``<prefix>.ccnv.ref_qc.json``."""
    started_at, started = start_run_timer()
    expanded_ref = config.reference.expanduser()
    ref_path = expanded_ref.resolve()
    out_prefix = (
        config.prefix if config.prefix is not None else expanded_ref.with_suffix("")
    )

    if not ref_path.is_file():
        raise ReferenceQCError(f"reference file not found: {ref_path}")

    try:
        table, _ = read_reference_parquet(ref_path, check_rows=True)
    except (OSError, pa.ArrowInvalid, pa.ArrowException, SchemaError) as error:
        raise ReferenceQCError(f"failed to read {ref_path}: {error}") from error

    try:
        inputs_fp, outputs_fp = compute_stage_fingerprints(
            {"reference": config.reference},
            checksum=config.checksum,
            threads=1,
        )
        return run_reference_qc_on_table(
            table,
            prefix=out_prefix,
            reference_path=ref_path,
            write_json=True,
            emit_stderr=True,
            stage="ref-qc",
            run=resolve_run_metadata(
                "ref-qc",
                config,
                inputs=inputs_fp,
                outputs=outputs_fp,
                started_at=started_at,
                started=started,
            ),
        )
    except OSError as error:
        raise ReferenceQCError(
            f"failed to write QC report for {out_prefix}: {error}"
        ) from error
