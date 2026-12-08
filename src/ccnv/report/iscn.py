"""ISCN 2020/2024 copy-number notation formatting for called CNV segments."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import replace

from ccnv.models import (
    BRANCH_MALE_SEX,
    BRANCH_PRENATAL_FFY,
    BinResult,
    CallType,
    Cytoband,
    FetalFractionResult,
    SegmentResult,
    normalize_chr,
)

__all__ = [
    "annotate_segments_iscn",
    "format_iscn_notation",
    "infer_contig_ploidies",
    "infer_segment_ploidies",
    "resolve_cytoband_bounds",
]


def _strip_band_contig_prefix(band_name: str, chrom: str) -> str:
    """Strip an optional leading contig prefix before the band arm/region token."""
    cleaned = band_name.strip()
    if not cleaned or not chrom:
        return cleaned
    lower = cleaned.lower()
    chrom_lower = chrom.lower()
    for prefix in (f"chr{chrom_lower}", chrom_lower):
        if lower.startswith(prefix) and len(cleaned) > len(prefix):
            rest = cleaned[len(prefix) :]
            if rest[0].isalpha():
                return rest
    return cleaned


def resolve_cytoband_bounds(
    contig: str,
    start: int,
    end: int,
    bands_by_contig: Mapping[str, Sequence[Cytoband]],
) -> tuple[str, str] | None:
    """Resolve the stripped first and last overlapping cytoband names for an interval."""
    bands = bands_by_contig.get(contig)
    if not bands or end <= start:
        return None
    first: Cytoband | None = None
    last: Cytoband | None = None
    for band in bands:
        if band.start >= end or band.end <= start or not band.name.strip():
            continue
        if first is None or (band.start, band.end) < (first.start, first.end):
            first = band
        if last is None or (band.end, band.start) > (last.end, last.start):
            last = band
    if first is None or last is None:
        return None
    chrom = normalize_chr(contig)
    first_name = _strip_band_contig_prefix(first.name, chrom)
    last_name = _strip_band_contig_prefix(last.name, chrom)
    if not first_name or not last_name:
        return None
    return first_name, last_name


def infer_contig_ploidies(
    bins: Sequence[BinResult],
    prenatal_result: FetalFractionResult | None = None,
) -> dict[str, int]:
    """Infer baseline copy-number ploidy per contig from normalized bin branches."""
    is_mm_twin = (
        prenatal_result is not None
        and prenatal_result.gestation == "twin"
        and prenatal_result.fetal_sexes == ("M", "M")
    )
    is_singleton_xy = (
        prenatal_result is not None
        and prenatal_result.gestation == "singleton"
        and prenatal_result.sca.call == "XY"
    )
    ploidies: dict[str, int] = {}
    for result in bins:
        is_ffy = result.branch == BRANCH_PRENATAL_FFY
        branch_ploidy = (
            2
            if (is_ffy and is_mm_twin)
            else (1 if (result.branch == BRANCH_MALE_SEX or is_ffy) else 2)
        )
        for contig in dict.fromkeys(result.contigs):
            if is_singleton_xy and normalize_chr(contig) == "X":
                ploidies[contig] = 1
            else:
                ploidies[contig] = branch_ploidy
    return ploidies


def infer_segment_ploidies(
    bins: Sequence[BinResult],
    segments: Sequence[SegmentResult],
    prenatal_result: FetalFractionResult | None = None,
) -> tuple[int, ...]:
    """Infer per-segment ISCN baseline ploidy, keeping concordant whole-X XY losses diploid."""
    if not segments:
        return ()
    contig_ploidy = infer_contig_ploidies(bins, prenatal_result)
    is_singleton_xy = (
        prenatal_result is not None
        and prenatal_result.gestation == "singleton"
        and prenatal_result.sca.call == "XY"
    )
    male_branch_contigs = {
        contig
        for result in bins
        if result.branch == BRANCH_MALE_SEX
        for contig in dict.fromkeys(result.contigs)
    }
    prenatal_xy_x_contigs = (
        {
            seg.contig
            for seg in segments
            if normalize_chr(seg.contig) == "X"
            and seg.contig not in male_branch_contigs
        }
        if is_singleton_xy
        else set()
    )
    total_x_bins = (
        sum(
            max(0, seg.bin_count)
            for seg in segments
            if seg.contig in prenatal_xy_x_contigs
        )
        if prenatal_xy_x_contigs
        else 0
    )
    x_loss_pairs = (
        [
            (seg.ratio, max(0, seg.bin_count))
            for seg in segments
            if seg.contig in prenatal_xy_x_contigs
            and seg.call == "loss"
            and math.isfinite(seg.ratio)
        ]
        if prenatal_xy_x_contigs
        else []
    )
    called_x_loss_bins = sum(bc for _, bc in x_loss_pairs)
    r_x_loss_base: float | None = None
    if total_x_bins > 0 and called_x_loss_bins >= 0.75 * total_x_bins and x_loss_pairs:
        half_w = 0.5 * called_x_loss_bins
        acc_w = 0
        for r_val, bc in sorted(x_loss_pairs):
            acc_w += bc
            if acc_w >= half_w:
                r_x_loss_base = 2.0 ** min(20.0, max(-20.0, r_val))
                break
    result_ploidies: list[int] = []
    for seg in segments:
        is_y = normalize_chr(seg.contig) == "Y"
        is_maternal_or_sca = (seg.origin_call or "").startswith(
            "MATERNAL_"
        ) or seg.discordance_reason == "SCA_DISCORDANT"
        is_concordant_xy_whole_x = False
        if (
            seg.contig in prenatal_xy_x_contigs
            and seg.call == "loss"
            and not seg.discordant
            and seg.origin_call is None
            and r_x_loss_base is not None
            and math.isfinite(seg.ratio)
        ):
            r_seg_clamped = 2.0 ** min(20.0, max(-20.0, seg.ratio))
            is_focal_x_dev = seg.bin_count < 0.25 * total_x_bins and abs(
                r_seg_clamped - r_x_loss_base
            ) > max(1e-4, 0.25 * abs(1.0 - r_x_loss_base))
            is_concordant_xy_whole_x = not is_focal_x_dev
        if (is_maternal_or_sca and not is_y) or is_concordant_xy_whole_x:
            result_ploidies.append(2)
        else:
            result_ploidies.append(contig_ploidy.get(seg.contig, 1 if is_y else 2))
    return tuple(result_ploidies)


def format_iscn_notation(
    contig: str,
    start: int,
    end: int,
    call: CallType | None,
    bands_by_contig: Mapping[str, Sequence[Cytoband]],
    *,
    copy_number: int | None = None,
    mosaic_fraction: float | None = None,
    genome_build: str | None = None,
    baseline_ploidy: int = 2,
) -> str | None:
    """Format a called CNV interval in ISCN 2020/2024 copy-number notation."""
    if call not in ("gain", "loss") or end <= start:
        return None
    bounds = resolve_cytoband_bounds(contig, start, end, bands_by_contig)
    if bounds is None:
        return None
    first_band, last_band = bounds
    chrom = normalize_chr(contig)
    band_span = (
        f"{chrom}{first_band}"
        if first_band.lower() == last_band.lower()
        else f"{chrom}{first_band}{last_band}"
    )
    prefix = f"seq[{genome_build}] " if genome_build else "seq "
    coords = f"({start + 1}_{end})"
    ploidy = max(1, int(baseline_ploidy))
    rounded_mosaic = (
        round(float(mosaic_fraction), 4)
        if mosaic_fraction is not None and math.isfinite(mosaic_fraction)
        else None
    )
    if rounded_mosaic is not None and 0.005 <= rounded_mosaic < 0.995:
        base_cn = (
            max(0, int(copy_number))
            if copy_number is not None
            else (ploidy + 1 if call == "gain" else max(0, ploidy - 1))
        )
        mosaic_pct = (round(rounded_mosaic * 10_000) + 50) // 100
        suffix = f"x{base_cn}[{mosaic_pct / 100:.2f}]"
    elif copy_number is not None:
        cn_val = max(0, int(copy_number))
        suffix = f"x{cn_val}"
    else:
        suffix = (
            f"x{ploidy}~{ploidy + 1}"
            if call == "gain"
            else f"x{max(0, ploidy - 1)}~{ploidy}"
        )
    return f"{prefix}{band_span}{coords}{suffix}"


def annotate_segments_iscn(
    segments: Sequence[SegmentResult],
    cytobands: Sequence[Cytoband] | None,
    *,
    genome_build: str | None = None,
    contig_ploidy: Mapping[str, int] | None = None,
    segment_ploidies: Sequence[int] | None = None,
) -> tuple[SegmentResult, ...]:
    """Return segments with ISCN 2020/2024 strings populated on called intervals."""
    if not segments:
        return ()
    if segment_ploidies is not None and len(segment_ploidies) != len(segments):
        raise ValueError("segment_ploidies must match the length of segments")
    if not cytobands or not any(
        seg.iscn is None and seg.call in ("gain", "loss") for seg in segments
    ):
        return tuple(segments)

    grouped: dict[str, list[Cytoband]] = {}
    for band in cytobands:
        grouped.setdefault(band.contig, []).append(band)
    bands_by_contig: dict[str, tuple[Cytoband, ...]] = {
        contig: tuple(sorted(items, key=lambda b: (b.start, b.end)))
        for contig, items in grouped.items()
    }

    annotated: list[SegmentResult] = []
    for idx, seg in enumerate(segments):
        if seg.iscn is not None or seg.call not in ("gain", "loss"):
            annotated.append(seg)
            continue
        if segment_ploidies is not None:
            base_ploidy = int(segment_ploidies[idx])
        else:
            is_y = normalize_chr(seg.contig) == "Y"
            is_maternal_or_sca = (seg.origin_call or "").startswith(
                "MATERNAL_"
            ) or seg.discordance_reason == "SCA_DISCORDANT"
            default_ploidy = 1 if is_y else 2
            base_ploidy = (
                2
                if (is_maternal_or_sca and not is_y)
                else (
                    contig_ploidy.get(seg.contig, default_ploidy)
                    if contig_ploidy
                    else default_ploidy
                )
            )
        iscn = format_iscn_notation(
            seg.contig,
            seg.start,
            seg.end,
            seg.call,
            bands_by_contig,
            copy_number=seg.copy_number,
            mosaic_fraction=seg.mosaic_fraction,
            genome_build=genome_build,
            baseline_ploidy=base_ploidy,
        )
        annotated.append(replace(seg, iscn=iscn) if iscn is not None else seg)
    return tuple(annotated)
