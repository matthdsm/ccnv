"""Structural variant VCFv4.2 streaming writer via Rust BGZF and Tabix/CSI indexing."""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Iterator, Mapping, Sequence
from itertools import repeat
from pathlib import Path
from typing import Final, Literal

import numpy as np
import pyarrow as pa

from ccnv.models import (
    BinResult,
    FetalFractionResult,
    SegmentResult,
    natural_sort_key,
)
from ccnv.report._common import (
    STREAM_CHUNK_ROWS,
    bin_chunk_to_table,
    iter_contig_bin_chunks,
    max_bin_end,
    max_table_end,
    resolve_segments_table,
    sort_segments_table,
    validate_contig_name,
    validate_threads,
    write_bgzf_atomic,
)

VCF_CHUNK_ROWS: Final[int] = STREAM_CHUNK_ROWS
_CONTIG_HEADER_RE: Final[re.Pattern[str]] = re.compile(
    r"^##contig=<ID=([^,>]+)(?:,.*?length=(\d+))?.*>$"
)

__all__ = [
    "VCF_CHUNK_ROWS",
    "build_vcf_header",
    "escape_vcf_info_str",
    "write_bins_vcf",
    "write_segments_vcf",
    "write_vcf_streaming",
]


_VCF_INFO_ESCAPES: Final[tuple[tuple[str, str], ...]] = (
    ("%", "%25"),
    (" ", "%20"),
    ("\t", "%09"),
    ("\r", "%0D"),
    ("\n", "%0A"),
    ("\x0b", "%0B"),
    ("\x0c", "%0C"),
    (";", "%3B"),
    ("=", "%3D"),
    (",", "%2C"),
)


def escape_vcf_info_str(val: str) -> str:
    """Percent-encode reserved VCFv4.2 INFO delimiters and whitespace."""
    escaped = val
    for raw, encoded in _VCF_INFO_ESCAPES:
        if raw in escaped:
            escaped = escaped.replace(raw, encoded)
    return escaped


def _fmt_vcf_float(v: float | None, decimals: int = 6) -> str:
    """Format a finite float in fixed-point notation without scientific notation or '-0'."""
    if v is None or not math.isfinite(v):
        return "."
    v_norm = 0.0 if abs(v) < 0.5 * (10.0**-decimals) else v
    s = f"{v_norm:.{decimals}f}".rstrip("0")
    return f"{s}0" if s.endswith(".") else s


def _fmt_vcf_fixed4(v: float) -> str:
    """Format a finite float to exactly four decimal places without negative zero."""
    v_norm = 0.0 if abs(v) < 0.5e-4 else v
    return f"{v_norm:.4f}"


def _extract_header_contigs(header_lines: Sequence[str]) -> tuple[list[str], int]:
    names: list[str] = []
    max_len = 0
    for line in header_lines:
        match = _CONTIG_HEADER_RE.match(line)
        if match is not None:
            names.append(match.group(1))
            len_token = match.group(2)
            if len_token is not None:
                max_len = max(max_len, int(len_token))
    return names, max_len


def _merge_vcf_contig_bounds(
    header_lines: Sequence[str],
    record_contigs: Iterable[str],
    record_max_end: int,
    contig_lengths: Mapping[str, int] | None,
) -> tuple[list[str], int]:
    hdr_contigs, max_len = _extract_header_contigs(header_lines)
    max_len = max(max_len, record_max_end)
    seen_contigs: dict[str, None] = dict.fromkeys(hdr_contigs)
    extra_contigs = set(record_contigs)
    if contig_lengths:
        extra_contigs.update(contig_lengths.keys())
        max_len = max(max_len, max(contig_lengths.values(), default=0))
    for contig_name in sorted(extra_contigs, key=natural_sort_key):
        seen_contigs.setdefault(contig_name, None)
    merged = list(seen_contigs.keys())
    for contig_name in merged:
        validate_contig_name(contig_name)
    return merged, max_len


def _validate_vcf_sample_name(sample_name: str) -> None:
    """Validate that a VCF sample name is non-empty and free of tab, newline, or NUL characters."""
    if (
        not sample_name
        or not sample_name.strip()
        or any(ch in sample_name for ch in ("\t", "\r", "\n", "\x00", "\v", "\f"))
    ):
        raise ValueError(
            "sample_name must be non-empty and must not contain tabs, newlines, or NUL characters"
        )


def build_vcf_header(
    contig_lengths: Mapping[str, int],
    sample_name: str,
    record_type: Literal["bins", "segments"],
    extra_contigs: Iterable[str] = (),
    prenatal_result: FetalFractionResult | None = None,
    *,
    include_iscn: bool = False,
    is_prenatal: bool = False,
) -> tuple[str, ...]:
    """Construct VCFv4.2 header lines with validated contigs, INFO, and FORMAT fields."""
    _validate_vcf_sample_name(sample_name)

    lines: list[str] = [
        "##fileformat=VCFv4.2",
        '##FILTER=<ID=PASS,Description="All filters passed">',
        "##source=ccnv_predict",
    ]
    all_contigs = set(contig_lengths.keys()) | set(extra_contigs)
    for contig in sorted(all_contigs, key=natural_sort_key):
        validate_contig_name(contig)
        length = contig_lengths.get(contig)
        if length is not None:
            lines.append(f"##contig=<ID={contig},length={length}>")
        else:
            lines.append(f"##contig=<ID={contig}>")

    lines.extend(
        [
            '##INFO=<ID=END,Number=1,Type=Integer,Description="End coordinate of structural variant">',
            '##INFO=<ID=SVTYPE,Number=1,Type=String,Description="Type of structural variant">',
            '##FORMAT=<ID=LOG2R,Number=1,Type=Float,Description="Log2 copy ratio against within-sample reference">',
            '##FORMAT=<ID=ZSCORE,Number=1,Type=Float,Description="Z-score relative to reference cohort null model">',
            '##FORMAT=<ID=WEIGHT,Number=1,Type=Float,Description="Precision weight for segmentation">',
        ]
    )

    if record_type == "bins":
        lines.extend(
            [
                '##ALT=<ID=CNV,Description="Copy number variation">',
                '##INFO=<ID=BRANCH,Number=1,Type=String,Description="Model branch">',
                '##FILTER=<ID=MASKED,Description="Bin masked due to low coverage or quality filters">',
                '##FORMAT=<ID=REF_SIZE,Number=1,Type=Integer,Description="Number of within-sample reference bins used">',
            ]
        )
    else:
        lines.extend(
            [
                '##ALT=<ID=DUP,Description="Duplication / copy number gain">',
                '##ALT=<ID=DEL,Description="Deletion / copy number loss">',
                '##ALT=<ID=CNV,Description="Copy number variation">',
                '##INFO=<ID=IMPRECISE,Number=0,Type=Flag,Description="Imprecise structural variation">',
                '##INFO=<ID=MOSAIC_FRAC,Number=1,Type=Float,Description="Estimated mosaic fraction for mosaic CNV calls">',
                '##INFO=<ID=MOSAIC_CI,Number=2,Type=Float,Description="95% credible interval (low,high) for estimated mosaic fraction">',
                '##FORMAT=<ID=BINS,Number=1,Type=Integer,Description="Number of bins in segment">',
            ]
        )
        if include_iscn:
            lines.append(
                '##INFO=<ID=ISCN,Number=1,Type=String,Description="ISCN 2020/2024 copy-number notation (spaces percent-encoded per VCFv4.2)">'
            )
        if prenatal_result is not None:
            ff_val = prenatal_result.active_ff
            ff_str = (
                _fmt_vcf_fixed4(ff_val)
                if ff_val is not None and math.isfinite(ff_val)
                else "."
            )
            lines.extend(
                [
                    f"##fetalSex={prenatal_result.fetal_sex}",
                    f"##fetalFraction={ff_str}",
                    f"##scaCall={prenatal_result.sca.call}",
                ]
            )
        if is_prenatal or prenatal_result is not None:
            lines.extend(
                [
                    (
                        "##INFO=<ID=DISCORDANT,Number=0,Type=Flag,"
                        'Description="Segment ratio is discordant with fetal '
                        'fraction or karyotype">'
                    ),
                    '##INFO=<ID=DISC_REASON,Number=1,Type=String,Description="Reason for discordance flag">',
                    '##FORMAT=<ID=EXP_LOG2R,Number=1,Type=Float,Description="Expected log2 ratio based on active fetal fraction">',
                    '##FORMAT=<ID=IMPLIED_FF,Number=1,Type=Float,Description="Implied fetal fraction based on segment ratio">',
                    '##INFO=<ID=FRAG_SHORT_R,Number=1,Type=Float,Description="Fraction of short cell-free DNA fragments < 150 bp">',
                    '##INFO=<ID=FRAG_LLR,Number=1,Type=Float,Description="Fragment length log-likelihood ratio for fetal vs maternal origin">',
                    (
                        "##INFO=<ID=ORIGIN,Number=1,Type=String,"
                        'Description="Fragmentomic origin call: FETAL_CONSTITUTIONAL, '
                        "PLACENTAL_MOSAIC, MATERNAL_UNINHERITED, "
                        'MATERNAL_AND_FETAL_INHERITED, MATERNAL_MOSAIC, or INDETERMINATE">'
                    ),
                ]
            )

    lines.append(
        f"#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t{sample_name}"
    )
    return tuple(lines)


def write_vcf_streaming(
    gz_path: Path,
    header_lines: Sequence[str],
    body_chunks: Iterable[bytes],
    contig_names: Sequence[str],
    max_contig_len: int,
    *,
    threads: int = 1,
) -> Path:
    """Stream VCFv4.2 header and UTF-8 body byte chunks into Rust BGZF+Tabix/CSI."""
    validate_threads(threads)
    if isinstance(max_contig_len, bool) or max_contig_len < 0:
        raise ValueError("max_contig_len must be a non-negative integer")
    for contig_name in contig_names:
        validate_contig_name(contig_name)

    def _chunks() -> Iterator[bytes]:
        if header_lines:
            header_text = "\n".join(line.rstrip("\r\n") for line in header_lines) + "\n"
            yield header_text.encode("utf-8")
        yield from body_chunks

    return write_bgzf_atomic(
        gz_path,
        "vcf",
        contig_names,
        max_contig_len,
        _chunks(),
        threads,
    )


def write_bins_vcf(
    gz_path: Path,
    header: Sequence[str],
    results: Sequence[BinResult],
    sample_name: str,
    *,
    contig_lengths: Mapping[str, int] | None = None,
    threads: int = 1,
) -> Path:
    """Write bin-level copy ratios to a compressed, indexed VCFv4.2 in 65,536-row chunks."""
    _validate_vcf_sample_name(sample_name)
    record_max = max_bin_end(results)
    contig_names, max_len = _merge_vcf_contig_bounds(
        header,
        (c for res in results for c in dict.fromkeys(res.contigs)),
        record_max,
        contig_lengths,
    )

    def _body_chunks() -> Iterator[bytes]:
        fmt_str = "LOG2R:ZSCORE:WEIGHT:REF_SIZE"
        for chunk in iter_contig_bin_chunks(
            results, contig_names, chunk_rows=VCF_CHUNK_ROWS
        ):
            bad_coords = (chunk.starts < 0) | (chunk.ends <= chunk.starts)
            if bool(np.any(bad_coords)):
                bad_i = int(np.flatnonzero(bad_coords)[0])
                raise ValueError(
                    f"Invalid VCF bin coordinates [{int(chunk.starts[bad_i])}, "
                    f"{int(chunk.ends[bad_i])}) on contig {chunk.contig!r}: "
                    "require 0 <= start < end"
                )
            tbl = bin_chunk_to_table(chunk)
            c_str = chunk.contig
            starts = tbl.column("start").to_pylist()
            ends = tbl.column("end").to_pylist()
            ratios = tbl.column("ratio").to_pylist()
            zscores = tbl.column("zscore").to_pylist()
            weights = tbl.column("weight").to_pylist()
            ref_sizes = tbl.column("reference_size").to_pylist()
            masked_vals = tbl.column("masked").to_pylist()
            branches: Iterable[str] = (
                repeat(escape_vcf_info_str(chunk.branch) or ".", tbl.num_rows)
                if isinstance(chunk.branch, str)
                else (
                    escape_vcf_info_str(str(b)) or "."
                    for b in tbl.column("branch").to_pylist()
                )
            )
            lines = [
                f"{c_str}\t{int(s) + 1}\t{c_str}:{s}-{e}\tN\t<CNV>\t.\t"
                f"{'MASKED' if m else 'PASS'}\t"
                f"END={e};SVTYPE=CNV;BRANCH={b}\t"
                f"{fmt_str}\t"
                f"{_fmt_vcf_float(r)}:{_fmt_vcf_float(z)}:{_fmt_vcf_float(w)}:{rs}\n"
                for s, e, r, z, w, rs, m, b in zip(
                    starts,
                    ends,
                    ratios,
                    zscores,
                    weights,
                    ref_sizes,
                    masked_vals,
                    branches,
                    strict=True,
                )
            ]
            if lines:
                yield "".join(lines).encode("utf-8")

    return write_vcf_streaming(
        gz_path,
        header,
        _body_chunks(),
        contig_names,
        max_len,
        threads=threads,
    )


def _format_segment_vcf_batch(
    batch: pa.Table,
    *,
    is_prenatal: bool,
    include_iscn: bool,
) -> bytes:
    contigs = batch.column("contig").to_pylist()
    starts = batch.column("start").to_pylist()
    ends = batch.column("end").to_pylist()
    ratios = batch.column("ratio").to_pylist()
    zscores = batch.column("zscore").to_pylist()
    weights = batch.column("weight").to_pylist()
    bin_counts = batch.column("bin_count").to_pylist()
    calls = batch.column("call").to_pylist()
    n = batch.num_rows
    col_names = set(batch.column_names)
    iscns = (
        batch.column("iscn").to_pylist()
        if include_iscn and "iscn" in col_names
        else [None] * n
    )
    mosaic_fracs = (
        batch.column("mosaic_fraction").to_pylist()
        if "mosaic_fraction" in col_names
        else [None] * n
    )
    mosaic_ci_lows = (
        batch.column("mosaic_ci_low").to_pylist()
        if "mosaic_ci_low" in col_names
        else [None] * n
    )
    mosaic_ci_highs = (
        batch.column("mosaic_ci_high").to_pylist()
        if "mosaic_ci_high" in col_names
        else [None] * n
    )
    if is_prenatal:
        exp_ratios = batch.column("expected_ratio").to_pylist()
        imp_ffs = batch.column("implied_ff").to_pylist()
        discs = batch.column("discordant").to_pylist()
        disc_reasons = batch.column("discordance_reason").to_pylist()
        frag_srs = batch.column("frag_short_ratio").to_pylist()
        frag_llrs = batch.column("frag_llr_size").to_pylist()
        origins = batch.column("origin_call").to_pylist()
        fmt_str = "LOG2R:ZSCORE:WEIGHT:BINS:EXP_LOG2R:IMPLIED_FF"
    else:
        exp_ratios = imp_ffs = discs = disc_reasons = frag_srs = frag_llrs = origins = [
            None
        ] * n
        fmt_str = "LOG2R:ZSCORE:WEIGHT:BINS"

    lines: list[str] = []
    for idx in range(n):
        s_val = starts[idx]
        e_val = ends[idx]
        if s_val is None or e_val is None or int(s_val) < 0 or int(e_val) <= int(s_val):
            raise ValueError(
                f"Invalid VCF segment coordinates [{s_val}, {e_val}) on contig "
                f"{contigs[idx]!r}: require 0 <= start < end"
            )
        call = calls[idx]
        if call == "gain":
            svtype, alt, flt = "DUP", "<DUP>", "PASS"
        elif call == "loss":
            svtype, alt, flt = "DEL", "<DEL>", "PASS"
        else:
            svtype, alt, flt = "CNV", "<CNV>", "."

        info_tokens: list[str] = [f"END={int(e_val)}", f"SVTYPE={svtype}", "IMPRECISE"]
        mfrac = mosaic_fracs[idx]
        if mfrac is not None and math.isfinite(mfrac):
            info_tokens.append(f"MOSAIC_FRAC={_fmt_vcf_fixed4(mfrac)}")
        mci_lo = mosaic_ci_lows[idx]
        mci_hi = mosaic_ci_highs[idx]
        if (
            mci_lo is not None
            and mci_hi is not None
            and math.isfinite(mci_lo)
            and math.isfinite(mci_hi)
        ):
            info_tokens.append(
                f"MOSAIC_CI={_fmt_vcf_fixed4(mci_lo)},{_fmt_vcf_fixed4(mci_hi)}"
            )
        iscn_val = iscns[idx]
        if include_iscn and isinstance(iscn_val, str) and iscn_val:
            info_tokens.append(f"ISCN={escape_vcf_info_str(iscn_val)}")
        if is_prenatal:
            if discs[idx]:
                info_tokens.append("DISCORDANT")
                dr = disc_reasons[idx]
                if isinstance(dr, str) and dr:
                    info_tokens.append(f"DISC_REASON={escape_vcf_info_str(dr)}")
            fsr = frag_srs[idx]
            if fsr is not None and math.isfinite(fsr):
                info_tokens.append(f"FRAG_SHORT_R={_fmt_vcf_float(fsr, 6)}")
            fllr = frag_llrs[idx]
            if fllr is not None and math.isfinite(fllr):
                info_tokens.append(f"FRAG_LLR={_fmt_vcf_float(fllr, 6)}")
            orig = origins[idx]
            if isinstance(orig, str) and orig:
                info_tokens.append(f"ORIGIN={escape_vcf_info_str(orig)}")

        bc = bin_counts[idx]
        bc_str = "." if bc is None else str(bc)
        if is_prenatal:
            sample_str = (
                f"{_fmt_vcf_float(ratios[idx])}:{_fmt_vcf_float(zscores[idx])}:"
                f"{_fmt_vcf_float(weights[idx])}:{bc_str}:"
                f"{_fmt_vcf_float(exp_ratios[idx])}:{_fmt_vcf_float(imp_ffs[idx])}"
            )
        else:
            sample_str = (
                f"{_fmt_vcf_float(ratios[idx])}:{_fmt_vcf_float(zscores[idx])}:"
                f"{_fmt_vcf_float(weights[idx])}:{bc_str}"
            )

        lines.append(
            f"{contigs[idx]}\t{int(s_val) + 1}\t.\tN\t{alt}\t.\t{flt}\t"
            f"{';'.join(info_tokens)}\t{fmt_str}\t{sample_str}\n"
        )
    return "".join(lines).encode("utf-8")


def write_segments_vcf(
    gz_path: Path,
    header: Sequence[str],
    results: Sequence[SegmentResult] = (),
    sample_name: str = "SAMPLE",
    *,
    calls_only: bool = False,
    is_prenatal: bool = False,
    contig_lengths: Mapping[str, int] | None = None,
    threads: int = 1,
    segments_table: pa.Table | None = None,
) -> Path:
    """Write segment-level calls and metrics to a compressed, indexed VCFv4.2."""
    _validate_vcf_sample_name(sample_name)
    for seg in results:
        validate_contig_name(seg.contig)
    if segments_table is not None and "contig" in segments_table.column_names:
        for raw_c in dict.fromkeys(segments_table.column("contig").to_pylist()):
            validate_contig_name(raw_c if isinstance(raw_c, str) else "")

    tbl_in = resolve_segments_table(
        results,
        segments_table,
        calls_only=calls_only,
        is_prenatal=is_prenatal,
        sort_natural=False,
    )

    record_max = max_table_end(tbl_in)
    contig_names, max_len = _merge_vcf_contig_bounds(
        header,
        dict.fromkeys(str(c) for c in tbl_in.column("contig").to_pylist()),
        record_max,
        contig_lengths,
    )
    sorted_tbl = sort_segments_table(tbl_in, contig_names)
    include_iscn = (
        calls_only
        and any(line.startswith("##INFO=<ID=ISCN,") for line in header)
        and "iscn" in sorted_tbl.column_names
    )

    def _body_chunks() -> Iterator[bytes]:
        for offset in range(0, sorted_tbl.num_rows, VCF_CHUNK_ROWS):
            batch = sorted_tbl.slice(offset, VCF_CHUNK_ROWS)
            if batch.num_rows > 0:
                yield _format_segment_vcf_batch(
                    batch,
                    is_prenatal=is_prenatal,
                    include_iscn=include_iscn,
                )

    return write_vcf_streaming(
        gz_path,
        header,
        _body_chunks(),
        contig_names,
        max_len,
        threads=threads,
    )
