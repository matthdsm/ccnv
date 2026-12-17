"""Fetch open-license clinical gene curations and rebuild bundled GRCh38 genes + provenance."""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import gzip
import hashlib
import io
import json
import os
import re
import stat
import sys
import urllib.request
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

PROVENANCE_SCHEMA_VERSION: Final[str] = "1.0.0"
BUNDLE_REL_PATH: Final[str] = "src/ccnv/io/genes_hg38.tsv.gz"
PROVENANCE_JSON_REL_PATH: Final[str] = "src/ccnv/io/genes_hg38_provenance.json"
PROVENANCE_DOC_REL_PATH: Final[str] = "docs/src/content/docs/outputs/visualization.md"
CYTOBAND_REL_PATH: Final[str] = "src/ccnv/io/cytoBand_hg38.gz"
_PROVENANCE_SECTION_RE: Final[re.Pattern[str]] = re.compile(
    r"(?ms)^## 4\. Bundled Gene Track Provenance\n.*?(?=^## |\Z)"
)

_CANONICAL_CONTIGS: Final[tuple[str, ...]] = (
    *(f"chr{i}" for i in range(1, 23)),
    "chrX",
    "chrY",
)
_CANONICAL_SET: Final[frozenset[str]] = frozenset(_CANONICAL_CONTIGS)

_CLINGEN_HI_TS_SCORES: Final[frozenset[str]] = frozenset({"1", "2", "3", "30"})
_CLINGEN_VALIDITY_CLASSES: Final[frozenset[str]] = frozenset(
    {"definitive", "strong", "moderate", "limited"}
)
_GENCC_SUPPORTIVE_CLASSES: Final[frozenset[str]] = frozenset(
    {"definitive", "strong", "moderate", "limited", "supportive"}
)
_LOC_RE: Final[re.Pattern[str]] = re.compile(
    r"^(chr(?:[1-9]|1\d|2[0-2]|X|Y)):(\d+)-(\d+)$"
)


@dataclass(frozen=True, slots=True)
class SourceSpec:
    """Metadata describing an upstream open-license genomic dataset."""

    source_id: str
    name: str
    url: str
    license_id: str


DEFAULT_SOURCES: Final[tuple[SourceSpec, ...]] = (
    SourceSpec(
        source_id="clingen_dosage",
        name="ClinGen Dosage Sensitivity Gene Curation List (GRCh38)",
        url="https://ftp.clinicalgenome.org/ClinGen_gene_curation_list_GRCh38.tsv",
        license_id="CC0-1.0",
    ),
    SourceSpec(
        source_id="clingen_validity",
        name="ClinGen Gene-Disease Validity Curations",
        url="https://search.clinicalgenome.org/kb/gene-validity/download",
        license_id="CC0-1.0",
    ),
    SourceSpec(
        source_id="gencc_submissions",
        name="Gene Curation Coalition (GenCC) Curated Submissions",
        url="https://search.thegencc.org/download/action/submissions-export-tsv",
        license_id="CC0-1.0",
    ),
    SourceSpec(
        source_id="hgnc_complete",
        name="HGNC Complete Approved Human Gene Nomenclature Set",
        url="https://storage.googleapis.com/public-download-files/hgnc/tsv/tsv/hgnc_complete_set.txt",
        license_id="CC0-1.0",
    ),
    SourceSpec(
        source_id="ucsc_refseq_select",
        name="UCSC GRCh38 NCBI RefSeq Select / MANE Select Transcripts",
        url="https://hgdownload.soe.ucsc.edu/goldenPath/hg38/database/ncbiRefSeqSelect.txt.gz",
        license_id="Public Domain",
    ),
    SourceSpec(
        source_id="ucsc_refseq_curated",
        name="UCSC GRCh38 NCBI RefSeq Curated Transcripts",
        url="https://hgdownload.soe.ucsc.edu/goldenPath/hg38/database/ncbiRefSeqCurated.txt.gz",
        license_id="Public Domain",
    ),
)


@dataclass(frozen=True, slots=True)
class FetchedSource:
    """Raw payload and HTTP/file provenance for one upstream dataset."""

    spec: SourceSpec
    raw_bytes: bytes
    sha256: str
    last_modified: str | None


def _natural_contig_rank(contig: str) -> int:
    return _CANONICAL_CONTIGS.index(contig)


def _write_bytes_atomic(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    existing_mode: int | None = None
    try:
        existing_mode = stat.S_IMODE(path.stat().st_mode)
    except FileNotFoundError:
        existing_mode = None
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        tmp.write_bytes(payload)
        if existing_mode is not None:
            os.chmod(tmp, existing_mode)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _write_text_atomic(path: Path, text: str) -> None:
    _write_bytes_atomic(path, text.encode("utf-8"))


def _fetch_source(
    spec: SourceSpec, override_path: Path | None = None, timeout_sec: int = 120
) -> FetchedSource:
    if override_path is not None:
        raw = override_path.read_bytes()
        return FetchedSource(
            spec=spec,
            raw_bytes=raw,
            sha256=hashlib.sha256(raw).hexdigest(),
            last_modified=None,
        )
    req = urllib.request.Request(
        spec.url,
        headers={
            "User-Agent": "ccnv-update-genes/1.0 (+https://github.com/matthdsm/ccnv)"
        },
    )
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        raw = resp.read()
        last_mod = resp.headers.get("Last-Modified")
    return FetchedSource(
        spec=spec,
        raw_bytes=raw,
        sha256=hashlib.sha256(raw).hexdigest(),
        last_modified=last_mod,
    )


def _decode_source_text(raw: bytes) -> str:
    if raw[:2] == b"\x1f\x8b":
        return gzip.decompress(raw).decode("utf-8")
    return raw.decode("utf-8")


def _load_hg38_canonical_lengths(repo_root: Path) -> dict[str, int]:
    cyto_path = repo_root / CYTOBAND_REL_PATH
    if not cyto_path.is_file():
        raise FileNotFoundError(f"bundled GRCh38 cytoband file missing: {cyto_path}")
    lengths: dict[str, int] = {}
    with gzip.open(cyto_path, "rt", encoding="utf-8") as fh:
        for line in fh:
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) >= 3 and parts[0] in _CANONICAL_SET:
                end_pos = int(parts[2])
                if end_pos > lengths.get(parts[0], 0):
                    lengths[parts[0]] = end_pos
    if len(lengths) != len(_CANONICAL_CONTIGS):
        raise ValueError(
            f"expected 24 canonical GRCh38 contigs in {cyto_path}, got {len(lengths)}"
        )
    return lengths


def _parse_hgnc(
    text: str,
) -> tuple[dict[str, str], dict[str, str], set[str], int]:
    """Return (hgnc_id_to_symbol, alias_or_symbol_to_symbol, msy_symbols, row_count)."""
    reader = csv.DictReader(io.StringIO(text), delimiter="\t")
    id_to_sym: dict[str, str] = {}
    sym_lookup: dict[str, str] = {}
    prev_lookup: dict[str, str] = {}
    msy_symbols: set[str] = set()
    rows = 0
    for row in reader:
        rows += 1
        if row.get("status") != "Approved":
            continue
        if row.get("locus_group") != "protein-coding gene":
            continue
        hgnc_id = (row.get("hgnc_id") or "").strip()
        symbol = (row.get("symbol") or "").strip()
        if not symbol:
            continue
        if hgnc_id:
            id_to_sym[hgnc_id.upper()] = symbol
            if hgnc_id.isdigit():
                id_to_sym[f"HGNC:{hgnc_id}"] = symbol
        sym_lookup[symbol.upper()] = symbol
        for prev in (row.get("prev_symbol") or "").strip('"').split("|"):
            p_clean = prev.strip()
            if p_clean:
                prev_lookup.setdefault(p_clean.upper(), symbol)
        loc = (row.get("location") or "").strip()
        if loc.startswith(("Yp", "Yq")) and " and " not in loc.lower():
            msy_symbols.add(symbol)
    for k, v in prev_lookup.items():
        sym_lookup.setdefault(k, v)
    return id_to_sym, sym_lookup, msy_symbols, rows


def _resolve_protein_coding_symbol(
    raw_hgnc_id: str,
    raw_symbol: str,
    id_to_sym: Mapping[str, str],
    sym_lookup: Mapping[str, str],
) -> str | None:
    hid = raw_hgnc_id.strip().upper()
    if hid:
        if hid.isdigit():
            hid = f"HGNC:{hid}"
        matched = id_to_sym.get(hid)
        if matched is not None:
            return matched
    sym = raw_symbol.strip().upper()
    return sym_lookup.get(sym) if sym else None


def _parse_clingen_dosage(
    text: str,
    id_to_sym: Mapping[str, str],
    sym_lookup: Mapping[str, str],
) -> tuple[set[str], dict[str, tuple[str, int, int]], int]:
    curated: set[str] = set()
    fallback_coords: dict[str, tuple[str, int, int]] = {}
    header: list[str] | None = None
    rows = 0
    for raw_line in text.splitlines():
        if not raw_line.strip():
            continue
        if raw_line.startswith("#"):
            if raw_line.startswith("#Gene Symbol\t"):
                header = [c.lstrip("#").strip() for c in raw_line.split("\t")]
            continue
        if header is None:
            continue
        rows += 1
        fields = raw_line.split("\t")
        rec = {
            header[i]: fields[i].strip() if i < len(fields) else ""
            for i in range(len(header))
        }
        sym = _resolve_protein_coding_symbol(
            rec.get("HGNC ID", ""),
            rec.get("Gene Symbol", ""),
            id_to_sym,
            sym_lookup,
        )
        if sym is None:
            continue
        loc_m = _LOC_RE.match(rec.get("Genomic Location", ""))
        if loc_m is not None:
            s_1b = int(loc_m.group(2))
            e_1b = int(loc_m.group(3))
            if e_1b >= s_1b >= 1:
                fallback_coords.setdefault(sym, (loc_m.group(1), s_1b - 1, e_1b))
        hi = rec.get("Haploinsufficiency Score", "")
        ts = rec.get("Triplosensitivity Score", "")
        if hi in _CLINGEN_HI_TS_SCORES or ts in _CLINGEN_HI_TS_SCORES:
            curated.add(sym)
    return curated, fallback_coords, rows


def _parse_clingen_validity(
    text: str,
    id_to_sym: Mapping[str, str],
    sym_lookup: Mapping[str, str],
) -> tuple[set[str], int]:
    lines = [
        ln
        for ln in text.splitlines()
        if ln.strip() and not set(ln.strip()) <= {'"', "+", "-", ","}
    ]
    header_idx = 0
    for idx, ln in enumerate(lines):
        if "GENE SYMBOL" in ln.upper() and "CLASSIFICATION" in ln.upper():
            header_idx = idx
            break
    curated: set[str] = set()
    rows = 0
    reader = csv.DictReader(lines[header_idx:])
    for row in reader:
        rows += 1
        cls_val = (row.get("CLASSIFICATION") or "").strip().lower()
        if cls_val not in _CLINGEN_VALIDITY_CLASSES:
            continue
        sym = _resolve_protein_coding_symbol(
            row.get("GENE ID (HGNC)") or "",
            row.get("GENE SYMBOL") or "",
            id_to_sym,
            sym_lookup,
        )
        if sym is not None:
            curated.add(sym)
    return curated, rows


def _parse_gencc(
    text: str,
    id_to_sym: Mapping[str, str],
    sym_lookup: Mapping[str, str],
) -> tuple[set[str], int]:
    curated: set[str] = set()
    rows = 0
    reader = csv.DictReader(io.StringIO(text), delimiter="\t")
    for row in reader:
        rows += 1
        cls_title = (row.get("classification_title") or "").strip().lower()
        if cls_title not in _GENCC_SUPPORTIVE_CLASSES:
            continue
        sym = _resolve_protein_coding_symbol(
            row.get("gene_curie") or "",
            row.get("gene_symbol") or "",
            id_to_sym,
            sym_lookup,
        )
        if sym is not None:
            curated.add(sym)
    return curated, rows


def _parse_ucsc_genepred(
    text: str,
    contig_lengths: Mapping[str, int],
    sym_lookup: Mapping[str, str],
    *,
    coding_only: bool,
) -> tuple[dict[str, dict[str, tuple[int, int, str]]], int]:
    """Map approved symbol -> {contig: (start, end, strand)} taking longest canonical span."""
    coords: dict[str, dict[str, tuple[int, int, str]]] = {}
    rows = 0
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        rows += 1
        parts = line.split("\t")
        if len(parts) < 13:
            continue
        tx_name = parts[1].strip()
        if coding_only and not tx_name.startswith("NM_"):
            continue
        chrom = parts[2].strip()
        if chrom not in contig_lengths:
            continue
        strand = parts[3].strip()
        if strand not in {"+", "-"}:
            strand = "."
        raw_sym = parts[12].strip()
        sym = sym_lookup.get(raw_sym.upper())
        if sym is None:
            continue
        max_len = contig_lengths[chrom]
        start = max(0, min(int(parts[4]), max_len))
        end = max(0, min(int(parts[5]), max_len))
        if end <= start:
            continue
        by_chr = coords.setdefault(sym, {})
        prev = by_chr.get(chrom)
        if prev is None or (end - start) > (prev[1] - prev[0]):
            by_chr[chrom] = (start, end, strand)
    return coords, rows


def render_gene_provenance_markdown(prov: Mapping[str, object]) -> str:
    """Render Section 4 (Bundled Gene Track Provenance) for docs/src/content/docs/outputs/visualization.md."""
    rel_ver = prov.get("release_version")
    rel_disp = (
        f"`{rel_ver}`" if isinstance(rel_ver, str) and rel_ver else "`Unreleased`"
    )
    cat_raw = prov.get("category_counts")
    cat = cat_raw if isinstance(cat_raw, Mapping) else {}
    sources_raw = prov.get("sources")
    sources = sources_raw if isinstance(sources_raw, Sequence) else ()

    lines = [
        "## 4. Bundled Gene Track Provenance",
        "",
        f"This section documents the upstream open-license curations, cryptographic digests, and filtering criteria backing the bundled GRCh38 clinical gene annotation track ([`{BUNDLE_REL_PATH}`](https://github.com/matthdsm/ccnv/blob/master/{BUNDLE_REL_PATH})) rendered inside `<prefix>_plot.html` (overridable via `--genes` in [CLI Reference](../cli.md)).",
        "",
        ":::note",
        "Refreshing this catalog via `pixi run update-genes` is a mandatory release gate enforced by `pixi run bump-version` and the GitHub Actions release pipeline.",
        ":::",
        "",
        "### 4.1 Bundle Summary",
        "",
        "| Field | Value |",
        "| :--- | :--- |",
        f"| **Genome Build** | `{prov.get('genome_build', 'GRCh38')}` |",
        f"| **Updated Date (UTC)** | `{prov.get('updated_date', '')}` |",
        f"| **Stamped Release Version** | {rel_disp} |",
        f"| **License** | `{prov.get('license', 'CC0-1.0 / Public Domain')}` |",
        f"| **Bundle Resource** | [`{prov.get('bundle_resource', BUNDLE_REL_PATH)}`](https://github.com/matthdsm/ccnv/blob/master/{prov.get('bundle_resource', BUNDLE_REL_PATH)}) |",
        f"| **Bundle Gzip Size** | `{prov.get('bundle_gzip_bytes', 0)}` bytes |",
        f"| **Bundle SHA-256** | `{prov.get('bundle_sha256', '')}` |",
        f"| **Total Gene Intervals** | `{prov.get('gene_count', 0)}` |",
        f"| **Unique HGNC Gene Symbols** | `{prov.get('unique_gene_symbols', 0)}` |",
        "",
        "### 4.2 Curation & Coordinate Inclusion Criteria",
        "",
        "- **Approved Protein-Coding Vocabulary**: Symbols and `HGNC` identifiers are normalized against the approved HGNC `protein-coding gene` nomenclature set, excluding pseudogenes, non-coding RNAs, and withdrawn symbols.",
        f"- **ClinGen Dosage Sensitivity (`{cat.get('clingen_dosage', 0)}` genes)**: Genes with haploinsufficiency or triplosensitivity evidence scores in `1` (Little), `2` (Emerging), `3` (Sufficient), or `30` (Autosomal Recessive).",
        f"- **ClinGen Gene-Disease Validity (`{cat.get('clingen_validity', 0)}` genes)**: Genes carrying `Definitive`, `Strong`, `Moderate`, or `Limited` gene-disease validity classifications (excluding `Disputed`, `Refuted`, and `No Known Disease Relationship`).",
        f"- **Gene Curation Coalition / GenCC (`{cat.get('gencc', 0)}` genes)**: Genes carrying `Definitive`, `Strong`, `Moderate`, `Limited`, or `Supportive` classifications across member clinical curation panels.",
        f"- **Male-Specific `chrY` MSY Protein-Coding Genes (`{cat.get('chry_msy_protein_coding', 0)}` genes)**: Approved `Yp`/`Yq` protein-coding genes ensuring complete microdeletion locus coverage (`SRY`, `AZFa`/`AZFb`/`AZFc`) in germline male and male-fetus prenatal profiles.",
        "- **GRCh38 Coordinate Mapping**: Primary 0-based half-open gene spans are resolved from UCSC `ncbiRefSeqSelect` (MANE Select / RefSeq Select canonical transcripts) on `chr1`–`chr22`, `chrX`, and `chrY` (retaining both `chrX` and `chrY` pseudoautosomal `PAR1`/`PAR2` homologs), with fallback to longest curated `NM_` transcripts in `ncbiRefSeqCurated` and ClinGen GRCh38 coordinates.",
        "",
        "### 4.3 Upstream Data Sources",
        "",
        "| Source | License | Records Parsed | Bytes | Last-Modified | SHA-256 |",
        "| :--- | :--- | ---: | ---: | :--- | :--- |",
    ]
    for item in sources:
        if not isinstance(item, Mapping):
            continue
        name = str(item.get("name", ""))
        url = str(item.get("url", ""))
        lic = str(item.get("license", ""))
        recs = int(str(item.get("records_parsed", 0)))
        n_bytes = int(str(item.get("bytes", 0)))
        last_mod = str(item.get("last_modified") or "N/A")
        sha = str(item.get("sha256", ""))
        lines.append(
            f"| [{name}]({url}) | `{lic}` | {recs:,} | {n_bytes:,} | `{last_mod}` | `{sha}` |"
        )

    lines.append("")
    return "\n".join(lines)


def upsert_visualization_gene_provenance(
    vis_text: str, prov: Mapping[str, object]
) -> str:
    """Replace or append Section 4 (Bundled Gene Track Provenance) in visualization.md."""
    section_md = render_gene_provenance_markdown(prov)
    updated, count = _PROVENANCE_SECTION_RE.subn(
        lambda _: section_md, vis_text, count=1
    )
    if count == 1:
        return updated
    trimmed = vis_text.rstrip("\n")
    return f"{trimmed}\n\n---\n\n{section_md}"


def update_bundled_genes(
    repo_root: Path,
    *,
    updated_date: str | None = None,
    source_overrides: Mapping[str, Path] | None = None,
    min_expected_genes: int = 4_000,
) -> dict[str, object]:
    """Fetch upstream curations, build genes_hg38.tsv.gz, and write provenance artifacts."""
    resolved_date = (
        dt.datetime.now(dt.UTC).date().isoformat()
        if updated_date is None
        else updated_date.strip()
    )
    dt.date.fromisoformat(resolved_date)

    hg38_lengths = _load_hg38_canonical_lengths(repo_root)
    overrides = source_overrides or {}
    fetched: dict[str, FetchedSource] = {}
    for spec in DEFAULT_SOURCES:
        fetched[spec.source_id] = _fetch_source(spec, overrides.get(spec.source_id))

    id_to_sym, sym_lookup, msy_syms, n_hgnc = _parse_hgnc(
        _decode_source_text(fetched["hgnc_complete"].raw_bytes)
    )
    cg_dosage, cg_coords, n_dosage = _parse_clingen_dosage(
        _decode_source_text(fetched["clingen_dosage"].raw_bytes), id_to_sym, sym_lookup
    )
    cg_valid, n_valid = _parse_clingen_validity(
        _decode_source_text(fetched["clingen_validity"].raw_bytes),
        id_to_sym,
        sym_lookup,
    )
    gencc_syms, n_gencc = _parse_gencc(
        _decode_source_text(fetched["gencc_submissions"].raw_bytes),
        id_to_sym,
        sym_lookup,
    )
    select_coords, n_select = _parse_ucsc_genepred(
        _decode_source_text(fetched["ucsc_refseq_select"].raw_bytes),
        hg38_lengths,
        sym_lookup,
        coding_only=False,
    )
    curated_coords, n_curated = _parse_ucsc_genepred(
        _decode_source_text(fetched["ucsc_refseq_curated"].raw_bytes),
        hg38_lengths,
        sym_lookup,
        coding_only=True,
    )

    source_guards: tuple[tuple[str, int, bool], ...] = (
        ("hgnc_complete", n_hgnc, len(id_to_sym) > 0 and len(sym_lookup) > 0),
        ("clingen_dosage", n_dosage, len(cg_dosage) > 0),
        ("clingen_validity", n_valid, len(cg_valid) > 0),
        ("gencc_submissions", n_gencc, len(gencc_syms) > 0),
        ("ucsc_refseq_select", n_select, len(select_coords) > 0),
        ("ucsc_refseq_curated", n_curated, len(curated_coords) > 0),
    )
    for source_id, row_count, non_empty in source_guards:
        if row_count <= 0 or not non_empty:
            raise ValueError(
                f"upstream source '{source_id}' yielded zero valid curated records "
                f"(rows_parsed={row_count})"
            )

    target_symbols = cg_dosage | cg_valid | gencc_syms | msy_syms
    records: list[tuple[str, int, int, str, str]] = []
    mapped_symbols: set[str] = set()
    for sym in sorted(target_symbols):
        chr_map: dict[str, tuple[int, int, str]] = {}
        if sym in select_coords:
            chr_map.update(select_coords[sym])
        if sym in curated_coords:
            curated_map = curated_coords[sym]
            if not chr_map:
                chr_map.update(curated_map)
            elif "chrX" in chr_map or "chrY" in chr_map:
                for par_chr in ("chrX", "chrY"):
                    if par_chr in curated_map:
                        chr_map.setdefault(par_chr, curated_map[par_chr])
        if not chr_map and sym in cg_coords:
            c_chr, c_s, c_e = cg_coords[sym]
            max_l = hg38_lengths.get(c_chr, 0)
            s_cl = max(0, min(c_s, max_l))
            e_cl = max(0, min(c_e, max_l))
            if e_cl > s_cl:
                chr_map[c_chr] = (s_cl, e_cl, ".")
        for chrom, (s_pos, e_pos, strand) in chr_map.items():
            records.append((chrom, s_pos, e_pos, sym, strand))
            mapped_symbols.add(sym)

    records.sort(key=lambda r: (_natural_contig_rank(r[0]), r[1], r[2], r[3]))
    if len(records) < min_expected_genes:
        raise ValueError(
            f"resolved only {len(records)} clinical GRCh38 gene intervals "
            f"(minimum required: {min_expected_genes})"
        )

    tsv_lines = [
        "# ccnv bundled GRCh38 clinical & dosage-sensitive protein-coding genes",
        f"# updated_date: {resolved_date}",
        "# license: CC0-1.0 / Public Domain (ClinGen + GenCC + HGNC + NCBI RefSeq Select/Curated)",
        "# columns: contig\tstart\tend\tname\tstrand (0-based half-open)",
    ]
    for chrom, s_pos, e_pos, sym, strand in records:
        tsv_lines.append(f"{chrom}\t{s_pos}\t{e_pos}\t{sym}\t{strand}")
    tsv_bytes = ("\n".join(tsv_lines) + "\n").encode("utf-8")
    gz_bytes = gzip.compress(tsv_bytes, compresslevel=9, mtime=0)
    bundle_sha256 = hashlib.sha256(gz_bytes).hexdigest()

    contig_counts = {c: 0 for c in _CANONICAL_CONTIGS}
    for chrom, _, _, _, _ in records:
        contig_counts[chrom] += 1

    parsed_counts = {
        "clingen_dosage": n_dosage,
        "clingen_validity": n_valid,
        "gencc_submissions": n_gencc,
        "hgnc_complete": n_hgnc,
        "ucsc_refseq_select": n_select,
        "ucsc_refseq_curated": n_curated,
    }
    sources_meta = [
        {
            "id": spec.source_id,
            "name": spec.name,
            "url": spec.url,
            "license": spec.license_id,
            "sha256": fetched[spec.source_id].sha256,
            "bytes": len(fetched[spec.source_id].raw_bytes),
            "last_modified": fetched[spec.source_id].last_modified,
            "records_parsed": parsed_counts[spec.source_id],
        }
        for spec in DEFAULT_SOURCES
    ]
    provenance: dict[str, object] = {
        "schema_version": PROVENANCE_SCHEMA_VERSION,
        "updated_date": resolved_date,
        "release_version": None,
        "genome_build": "GRCh38",
        "license": "CC0-1.0 / Public Domain",
        "bundle_resource": BUNDLE_REL_PATH,
        "bundle_sha256": bundle_sha256,
        "bundle_gzip_bytes": len(gz_bytes),
        "gene_count": len(records),
        "unique_gene_symbols": len(mapped_symbols),
        "category_counts": {
            "clingen_dosage": len(cg_dosage & mapped_symbols),
            "clingen_validity": len(cg_valid & mapped_symbols),
            "gencc": len(gencc_syms & mapped_symbols),
            "chry_msy_protein_coding": len(msy_syms & mapped_symbols),
        },
        "contig_counts": contig_counts,
        "sources": sources_meta,
    }

    _write_bytes_atomic(repo_root / BUNDLE_REL_PATH, gz_bytes)
    _write_text_atomic(
        repo_root / PROVENANCE_JSON_REL_PATH,
        json.dumps(provenance, indent=2) + "\n",
    )
    doc_path = repo_root / PROVENANCE_DOC_REL_PATH
    if doc_path.is_file():
        _write_text_atomic(
            doc_path,
            upsert_visualization_gene_provenance(
                doc_path.read_text(encoding="utf-8"), provenance
            ),
        )
    else:
        _write_text_atomic(doc_path, render_gene_provenance_markdown(provenance))
    return provenance


def build_parser() -> argparse.ArgumentParser:
    """Construct CLI parser for the update-genes maintenance command."""
    parser = argparse.ArgumentParser(
        prog="update_genes.py",
        description="Update bundled GRCh38 clinical genes and provenance reports.",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Repository root directory.",
    )
    parser.add_argument(
        "--date",
        default=None,
        help="Override updated_date in YYYY-MM-DD format (defaults to UTC today).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run bundled GRCh38 gene update and return POSIX exit code."""
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    repo_root = Path(args.root).resolve()
    try:
        prov = update_bundled_genes(repo_root, updated_date=args.date)
        sys.stdout.write(
            f"Updated {BUNDLE_REL_PATH} ({prov['gene_count']} intervals across "
            f"{prov['unique_gene_symbols']} HGNC genes, {prov['bundle_gzip_bytes']} bytes, "
            f"sha256={str(prov['bundle_sha256'])[:12]}...)\n"
        )
        return 0
    except (OSError, ValueError) as err:
        sys.stderr.write(f"error: {err}\n")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
