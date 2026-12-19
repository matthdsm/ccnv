"""Downstream deliverables and visualization for ccnv."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path

import pyarrow.compute as pc

from ccnv.models import (
    AnalysisMode,
    BinResult,
    Cytoband,
    FetalFractionResult,
    GeneInterval,
    PredictionOutputs,
    SegmentResult,
    natural_sort_key,
)
from ccnv.report._common import (
    bin_chunk_to_table,
    max_table_end,
    resolve_segments_table,
    segments_to_table,
    sort_segments_table,
    validate_contig_name,
)
from ccnv.report.bed import (
    BINS_BED_HEADER,
    CALLS_BED_HEADER,
    PRENATAL_CALLS_BED_HEADER,
    PRENATAL_SEGMENTS_BED_HEADER,
    SEGMENTS_BED_HEADER,
    BinResults,
    sort_bin_result,
    sort_bin_results,
    sort_segments,
    write_bins_bed_streaming,
    write_segments_bed_streaming,
)
from ccnv.report.html import (
    DEFAULT_MAX_PLOT_BINS,
    PLOTLY_BUNDLE_RESOURCE,
    PLOTLY_VERSION,
    decimate_bins_m4,
    encode_b64,
    render_genome_plot,
)
from ccnv.report.iscn import (
    annotate_segments_iscn,
    format_iscn_notation,
    infer_contig_ploidies,
    resolve_cytoband_bounds,
    resolve_segment_ploidies,
)
from ccnv.report.vcf import (
    _validate_vcf_sample_name,
    build_vcf_header,
    write_bins_vcf,
    write_segments_vcf,
    write_vcf_streaming,
)

logger = logging.getLogger(__name__)

__all__ = [
    "BINS_BED_HEADER",
    "CALLS_BED_HEADER",
    "DEFAULT_MAX_PLOT_BINS",
    "PLOTLY_BUNDLE_RESOURCE",
    "PLOTLY_VERSION",
    "PRENATAL_CALLS_BED_HEADER",
    "PRENATAL_SEGMENTS_BED_HEADER",
    "SEGMENTS_BED_HEADER",
    "BinResults",
    "PredictionOutputs",
    "annotate_segments_iscn",
    "bin_chunk_to_table",
    "build_vcf_header",
    "decimate_bins_m4",
    "encode_b64",
    "format_iscn_notation",
    "infer_contig_ploidies",
    "max_table_end",
    "natural_sort_key",
    "render_genome_plot",
    "resolve_cytoband_bounds",
    "resolve_segment_ploidies",
    "resolve_segments_table",
    "segments_to_table",
    "sort_bin_result",
    "sort_bin_results",
    "sort_segments",
    "sort_segments_table",
    "write_bins_bed_streaming",
    "write_bins_vcf",
    "write_outputs",
    "write_segments_bed_streaming",
    "write_segments_vcf",
    "write_vcf_streaming",
]


def write_outputs(
    prefix: Path,
    bins: tuple[BinResult, ...],
    segments: tuple[SegmentResult, ...],
    contig_lengths: dict[str, int],
    plot: bool,
    vcf: bool = True,
    *,
    bins_vcf: bool = False,
    threads: int = 1,
    cytobands: Sequence[Cytoband] | None = None,
    genes: Sequence[GeneInterval] | None = None,
    z_threshold: float = 5.0,
    ratio_threshold: float | None = None,
    prenatal_result: FetalFractionResult | None = None,
    mode: AnalysisMode = "germline",
    qc_json_path: Path | None = None,
    genome_build: str | None = None,
) -> PredictionOutputs:
    """Write compressed BED evidence, optional VCFs, and an interactive HTML plot."""
    prefix = prefix.expanduser()
    sample_name = prefix.name if prefix.name else "SAMPLE"
    if vcf:
        _validate_vcf_sample_name(sample_name)
    for contig_name in contig_lengths:
        validate_contig_name(contig_name)
    for bin_res in bins:
        for contig_name in dict.fromkeys(bin_res.contigs):
            validate_contig_name(contig_name)
    for seg in segments:
        validate_contig_name(seg.contig)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    bins = sort_bin_results(bins)
    segments = sort_segments(segments)
    is_prenatal = mode == "prenatal"
    if cytobands is not None:
        segment_ploidies = resolve_segment_ploidies(
            segments,
            bins,
            prenatal_result if is_prenatal else None,
        )
        segments = annotate_segments_iscn(
            segments,
            cytobands,
            genome_build=genome_build,
            segment_ploidies=segment_ploidies,
        )
    bins_bed = Path(f"{prefix}_bins.bed.gz")
    segments_bed = Path(f"{prefix}_segments.bed.gz")
    calls_bed = Path(f"{prefix}_calls.bed.gz")
    plot_path = Path(f"{prefix}_plot.html") if plot else None
    total_bins = sum(b.starts.size for b in bins)

    seg_tbl = segments_to_table(segments, is_prenatal=is_prenatal)
    call_col = seg_tbl.column("call")
    calls_tbl = (
        seg_tbl.filter(pc.is_valid(call_col)) if call_col.null_count > 0 else seg_tbl
    )

    logger.debug(
        "writing prediction outputs to prefix %s "
        "(%d bins, %d segments, %d calls, mode=%s, threads=%d)",
        prefix,
        total_bins,
        len(segments),
        calls_tbl.num_rows,
        mode,
        threads,
    )
    write_bins_bed_streaming(
        bins_bed, bins, contig_lengths=contig_lengths, threads=threads
    )
    write_segments_bed_streaming(
        segments_bed,
        calls_only=False,
        is_prenatal=is_prenatal,
        contig_lengths=contig_lengths,
        threads=threads,
        segments_table=seg_tbl,
    )
    write_segments_bed_streaming(
        calls_bed,
        calls_only=True,
        is_prenatal=is_prenatal,
        contig_lengths=contig_lengths,
        threads=threads,
        segments_table=calls_tbl,
    )

    bins_vcf_path: Path | None = None
    segments_vcf_path: Path | None = None
    calls_vcf_path: Path | None = None
    if vcf:
        if bins_vcf:
            bins_vcf_path = Path(f"{prefix}_bins.vcf.gz")
            write_bins_vcf(
                bins_vcf_path,
                build_vcf_header(
                    contig_lengths,
                    sample_name,
                    "bins",
                    extra_contigs=(c for r in bins for c in dict.fromkeys(r.contigs)),
                ),
                bins,
                sample_name,
                contig_lengths=contig_lengths,
                threads=threads,
            )
        seg_header_vcf = build_vcf_header(
            contig_lengths,
            sample_name,
            "segments",
            extra_contigs=(s.contig for s in segments),
            prenatal_result=prenatal_result if is_prenatal else None,
            is_prenatal=is_prenatal,
        )
        calls_header_vcf = build_vcf_header(
            contig_lengths,
            sample_name,
            "segments",
            extra_contigs=(s.contig for s in segments),
            prenatal_result=prenatal_result if is_prenatal else None,
            include_iscn=True,
            is_prenatal=is_prenatal,
        )
        segments_vcf_path = Path(f"{prefix}_segments.vcf.gz")
        calls_vcf_path = Path(f"{prefix}_calls.vcf.gz")
        write_segments_vcf(
            segments_vcf_path,
            seg_header_vcf,
            segments,
            sample_name,
            is_prenatal=is_prenatal,
            contig_lengths=contig_lengths,
            threads=threads,
            segments_table=seg_tbl,
        )
        write_segments_vcf(
            calls_vcf_path,
            calls_header_vcf,
            (),
            sample_name,
            calls_only=True,
            is_prenatal=is_prenatal,
            contig_lengths=contig_lengths,
            threads=threads,
            segments_table=calls_tbl,
        )

    logger.debug(
        "wrote %s, %s, %s",
        bins_bed.name,
        segments_bed.name,
        calls_bed.name,
    )
    if plot_path is not None:
        render_genome_plot(
            plot_path,
            bins,
            segments,
            contig_lengths,
            cytobands=cytobands,
            genes=genes,
            z_threshold=0.0 if ratio_threshold is not None else z_threshold,
            ratio_threshold=ratio_threshold,
            sample_name=sample_name,
            prenatal_result=prenatal_result if is_prenatal else None,
            genome_build=genome_build,
        )
    return PredictionOutputs(
        bins_bed=bins_bed,
        segments_bed=segments_bed,
        calls_bed=calls_bed,
        plot_html=plot_path,
        bins_vcf=bins_vcf_path,
        segments_vcf=segments_vcf_path,
        calls_vcf=calls_vcf_path,
        bins=bins,
        segments=segments,
        qc_json_path=qc_json_path,
        prenatal_result=prenatal_result,
    )
