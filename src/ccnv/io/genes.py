"""Gene track readers for BED/TSV, GTF/GFF3, and bundled GRCh38 clinical genes."""

from __future__ import annotations

import functools
import gzip
import importlib.resources
import itertools
import re
import urllib.parse
import zlib
from collections.abc import Iterable, Mapping
from dataclasses import replace
from pathlib import Path
from types import MappingProxyType
from typing import Final, Literal

from ccnv.io.tracks import (
    _GZ_SUFFIXES,
    _has_gzip_magic,
    _load_bundled_hg38_cytobands,
    _matches_bundled_hg38_layout,
)
from ccnv.models import (
    ContigLookup,
    CovariateError,
    GeneInterval,
    natural_sort_key,
)

__all__ = [
    "BUNDLED_HG38_GENES_PROVENANCE_RESOURCE",
    "BUNDLED_HG38_GENES_RESOURCE",
    "load_default_genes_track",
    "load_genes_track",
]

BUNDLED_HG38_GENES_RESOURCE: Final[str] = "genes_hg38.tsv.gz"
BUNDLED_HG38_GENES_PROVENANCE_RESOURCE: Final[str] = "genes_hg38_provenance.json"

_GTF_GFF_SUFFIXES: Final[frozenset[str]] = frozenset({".gtf", ".gff", ".gff3"})
_GENE_FEATURES: Final[frozenset[str]] = frozenset(
    {"gene", "protein_coding_gene", "ncrna_gene", "pseudogene"}
)
_SUBGENE_FEATURES: Final[frozenset[str]] = frozenset(
    {"transcript", "mrna", "exon", "cds"}
)
_GTF_ATTR_RE: Final[re.Pattern[str]] = re.compile(r'([A-Za-z0-9_]+)\s+"([^"]*)"')
_WS_CTRL_RE: Final[re.Pattern[str]] = re.compile(r"[\t\r\n]+")

Strand = Literal["+", "-", "."]


def _normalize_strand(raw: str) -> Strand:
    s = raw.strip()
    if s == "+":
        return "+"
    if s == "-":
        return "-"
    return "."


def _clean_gene_name(raw: str) -> str:
    return _WS_CTRL_RE.sub(" ", raw).strip()


def _extract_gtf_gff_gene_name(
    attrs_raw: str,
    *,
    keys: tuple[str, ...] = ("gene_name", "Name", "gene_symbol", "gene"),
    allow_id_fallback: bool = True,
) -> str:
    gff_kv: dict[str, str] = {}
    gtf_kv: dict[str, str] = {}
    for m in _GTF_ATTR_RE.finditer(attrs_raw):
        gtf_kv.setdefault(m.group(1), m.group(2))
    if not gtf_kv or "=" in attrs_raw:
        for chunk in attrs_raw.split(";"):
            part = chunk.strip()
            if "=" not in part:
                continue
            k, v = part.split("=", 1)
            key = k.strip()
            val = urllib.parse.unquote(v.strip().strip('"'))
            if key:
                gff_kv.setdefault(key, val)

    for key in keys:
        cand = gff_kv.get(key) or gtf_kv.get(key)
        if cand:
            cleaned = _clean_gene_name(cand)
            if cleaned:
                return cleaned

    if not allow_id_fallback:
        return ""
    fallback = gff_kv.get("ID") or gtf_kv.get("gene_id") or ""
    if fallback.startswith(("gene:", "gene-")):
        fallback = fallback[5:]
    return _clean_gene_name(fallback)


def _finalize_gene_intervals(
    candidates: Iterable[tuple[str, int, int, str, Strand]],
    contig_lengths: Mapping[str, int] | None = None,
) -> tuple[GeneInterval, ...]:
    lookup = (
        ContigLookup.from_names(contig_lengths.keys())
        if contig_lengths is not None
        else None
    )
    best: dict[tuple[str, str], GeneInterval] = {}
    for raw_contig, raw_start, raw_end, raw_name, strand in candidates:
        name = _clean_gene_name(raw_name)
        if not name:
            continue
        if lookup is not None and contig_lengths is not None:
            canonical = lookup.resolve(raw_contig)
            if canonical is None:
                continue
            max_len = contig_lengths[canonical]
            start = max(0, min(raw_start, max_len))
            end = max(0, min(raw_end, max_len))
        else:
            canonical = raw_contig
            start = max(0, raw_start)
            end = raw_end
        if end <= start:
            continue
        key = (canonical, name)
        prev = best.get(key)
        span = end - start
        if (
            prev is None
            or span > (prev.end - prev.start)
            or (span == (prev.end - prev.start) and start < prev.start)
        ):
            best[key] = GeneInterval(
                contig=canonical,
                start=start,
                end=end,
                name=name,
                strand=strand,
            )
    return tuple(
        sorted(
            best.values(),
            key=lambda g: (natural_sort_key(g.contig), g.start, g.end, g.name),
        )
    )


def _parse_bed_gene_lines(
    lines: Iterable[str],
    contig_lengths: Mapping[str, int] | None = None,
) -> tuple[GeneInterval, ...]:
    candidates: list[tuple[str, int, int, str, Strand]] = []
    for raw_line in lines:
        line = raw_line.strip()
        if not line or line.startswith(("#", "track", "browser")):
            continue
        fields = line.split("\t") if "\t" in line else line.split()
        if len(fields) < 4:
            continue
        try:
            start = int(fields[1])
            end = int(fields[2])
        except ValueError:
            continue
        strand: Strand = "."
        if len(fields) >= 6 and fields[5].strip() in {"+", "-", "."}:
            strand = _normalize_strand(fields[5])
        elif len(fields) >= 5 and fields[4].strip() in {"+", "-", "."}:
            strand = _normalize_strand(fields[4])
        candidates.append((fields[0].strip(), start, end, fields[3], strand))
    return _finalize_gene_intervals(candidates, contig_lengths)


def _record_sub_bound(
    bounds: dict[tuple[str, str], tuple[int, int, Strand]],
    key: tuple[str, str],
    start: int,
    end: int,
    strand: Strand,
) -> None:
    prev = bounds.get(key)
    if prev is None:
        bounds[key] = (start, end, strand)
    else:
        bounds[key] = (
            min(prev[0], start),
            max(prev[1], end),
            prev[2] if prev[2] != "." else strand,
        )


def _parse_gtf_gff_gene_lines(
    lines: Iterable[str],
    contig_lengths: Mapping[str, int] | None = None,
) -> tuple[GeneInterval, ...]:
    gene_candidates: list[tuple[str, int, int, str, Strand]] = []
    sub_bounds_named: dict[tuple[str, str], tuple[int, int, Strand]] = {}
    sub_bounds_fallback: dict[tuple[str, str], tuple[int, int, Strand]] = {}
    for raw_line in lines:
        stripped = raw_line.strip()
        if not stripped:
            continue
        if stripped.startswith("##FASTA"):
            break
        if stripped.startswith("#"):
            continue
        fields = raw_line.rstrip("\r\n").split("\t")
        if len(fields) < 9:
            continue
        feature = fields[2].strip().lower()
        is_gene = feature in _GENE_FEATURES
        if not is_gene and feature not in _SUBGENE_FEATURES:
            continue
        try:
            start_1b = int(fields[3])
            end_1b = int(fields[4])
        except ValueError:
            continue
        start = start_1b - 1
        end = end_1b
        if end <= start:
            continue
        contig = fields[0].strip()
        strand = _normalize_strand(fields[6])
        if is_gene:
            name = _extract_gtf_gff_gene_name(fields[8])
            if name:
                gene_candidates.append((contig, start, end, name, strand))
        else:
            named = _extract_gtf_gff_gene_name(
                fields[8],
                keys=("gene_name", "gene_symbol", "gene"),
                allow_id_fallback=False,
            )
            if named:
                _record_sub_bound(sub_bounds_named, (contig, named), start, end, strand)
            else:
                fb_name = _extract_gtf_gff_gene_name(fields[8], allow_id_fallback=True)
                if fb_name:
                    _record_sub_bound(
                        sub_bounds_fallback, (contig, fb_name), start, end, strand
                    )

    if sub_bounds_named:
        lookup = (
            ContigLookup.from_names(contig_lengths.keys())
            if contig_lengths is not None
            else None
        )
        seen = {
            ((lookup.resolve(c) or c) if lookup is not None else c, n)
            for c, _, _, n, _ in gene_candidates
        }
        for (contig, name), (s, e, st) in sub_bounds_named.items():
            key = (
                (lookup.resolve(contig) or contig) if lookup is not None else contig,
                name,
            )
            if key not in seen:
                gene_candidates.append((contig, s, e, name, st))

    if gene_candidates:
        return _finalize_gene_intervals(gene_candidates, contig_lengths)
    fallback_candidates = [
        (contig, s, e, name, st)
        for (contig, name), (s, e, st) in sub_bounds_fallback.items()
    ]
    return _finalize_gene_intervals(fallback_candidates, contig_lengths)


def _has_gtf_gff_suffix(suffixes: list[str]) -> bool:
    if suffixes and suffixes[-1] in _GZ_SUFFIXES:
        suffixes = suffixes[:-1]
    return bool(suffixes and suffixes[-1] in _GTF_GFF_SUFFIXES)


def _is_gtf_or_gff_path(path: Path) -> bool:
    if _has_gtf_gff_suffix([s.lower() for s in path.suffixes]):
        return True
    if path.is_symlink():
        return _has_gtf_gff_suffix([s.lower() for s in path.resolve().suffixes])
    return False


def _looks_like_gtf_gff_line(line: str) -> bool:
    fields = line.rstrip("\r\n").split("\t")
    if len(fields) != 9:
        return False
    if fields[6].strip() not in {"+", "-", ".", "?"}:
        return False
    return "=" in fields[8] or '"' in fields[8]


def _looks_like_bed_line(line: str) -> bool:
    fields = line.split("\t") if "\t" in line else line.split()
    if not (4 <= len(fields) <= 8):
        return False
    try:
        int(fields[1])
        int(fields[2])
    except ValueError:
        return False
    return True


def load_genes_track(
    path: Path, contig_lengths: Mapping[str, int]
) -> tuple[GeneInterval, ...]:
    """Parse a BED4+/TSV or GTF/GFF3 gene file (plain or gzipped) aligned to contigs."""
    resolved = Path(path).expanduser()
    if not resolved.is_file():
        raise CovariateError(f"genes file not found: {resolved}")

    is_gz = resolved.suffix.lower() in _GZ_SUFFIXES or _has_gzip_magic(resolved)
    is_gtf = _is_gtf_or_gff_path(resolved)
    open_fn = gzip.open if is_gz else open
    try:
        with open_fn(resolved, "rt", encoding="utf-8") as handle:
            if is_gtf:
                return _parse_gtf_gff_gene_lines(handle, contig_lengths)
            buffered: list[str] = []
            sniff_gtf = False
            non_comment = 0
            for line in handle:
                buffered.append(line)
                stripped = line.strip()
                if not stripped or stripped.startswith(("#", "track", "browser")):
                    if stripped.startswith("##gff-version"):
                        sniff_gtf = True
                        break
                    continue
                if _looks_like_gtf_gff_line(line):
                    sniff_gtf = True
                    break
                if _looks_like_bed_line(stripped):
                    break
                non_comment += 1
                if non_comment >= 100:
                    break
            combined = itertools.chain(buffered, handle)
            if sniff_gtf:
                return _parse_gtf_gff_gene_lines(combined, contig_lengths)
            return _parse_bed_gene_lines(combined, contig_lengths)
    except (OSError, EOFError, UnicodeDecodeError, zlib.error) as error:
        raise CovariateError(f"failed to read genes {resolved}: {error}") from error


@functools.cache
def _load_bundled_hg38_genes() -> Mapping[str, tuple[GeneInterval, ...]]:
    """Load and index the bundled GRCh38 clinical gene table once per process."""
    resource = importlib.resources.files("ccnv.io").joinpath(
        BUNDLED_HG38_GENES_RESOURCE
    )
    try:
        with (
            resource.open("rb") as raw_stream,
            gzip.open(raw_stream, "rt", encoding="utf-8") as handle,
        ):
            parsed = _parse_bed_gene_lines(handle)
    except (OSError, EOFError, UnicodeDecodeError, zlib.error) as error:
        raise CovariateError(f"failed to read bundled GRCh38 genes: {error}") from error

    if not parsed:
        raise CovariateError("bundled GRCh38 genes table is empty")

    grouped: dict[str, list[GeneInterval]] = {}
    for gene in parsed:
        grouped.setdefault(gene.contig, []).append(gene)
    return MappingProxyType({contig: tuple(items) for contig, items in grouped.items()})


def load_default_genes_track(
    contig_lengths: Mapping[str, int],
    *,
    target_contigs: Iterable[str] | None = None,
) -> tuple[GeneInterval, ...] | None:
    """Return bundled GRCh38 clinical genes when canonical contigs match hg38 lengths."""
    if isinstance(target_contigs, (str, bytes)):
        raise TypeError("target_contigs must be an iterable of contig names, not str")
    if not contig_lengths:
        return None

    _, hg38_lengths, hg38_lookup = _load_bundled_hg38_cytobands()
    if not _matches_bundled_hg38_layout(contig_lengths, hg38_lengths, hg38_lookup):
        return None

    by_contig = _load_bundled_hg38_genes()
    emit_names = (
        tuple(dict.fromkeys(target_contigs))
        if target_contigs is not None
        else tuple(contig_lengths.keys())
    )
    genes: list[GeneInterval] = []
    for sample_contig in emit_names:
        sample_len = contig_lengths.get(sample_contig, 0)
        if sample_len <= 0:
            continue
        resolved = hg38_lookup.resolve(sample_contig)
        if resolved is None or hg38_lengths.get(resolved) != sample_len:
            continue
        for gene in by_contig.get(resolved, ()):
            genes.append(
                gene
                if gene.contig == sample_contig
                else replace(gene, contig=sample_contig)
            )

    return tuple(
        sorted(
            genes,
            key=lambda g: (natural_sort_key(g.contig), g.start, g.end, g.name),
        )
    )
