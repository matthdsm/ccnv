"""Interactive Plotly WebGL HTML generator with M4 min/max bin decimation."""

from __future__ import annotations

import base64
import functools
import json
import logging
from collections.abc import Sequence
from importlib.resources import files
from pathlib import Path
from typing import Final

import jinja2
import numpy as np
import pyarrow as pa
from numpy.typing import NDArray

from ccnv.io import write_text_atomic
from ccnv.models import (
    BinResult,
    Cytoband,
    FetalFractionResult,
    GeneInterval,
    PredictError,
    SegmentResult,
    natural_sort_key,
)
from ccnv.models.schemas import MAX_SCHEMA_CONTIGS, MAX_SCHEMA_COORD
from ccnv.report.iscn import (
    annotate_segments_iscn,
    infer_contig_ploidies,
    resolve_segment_ploidies,
)

logger = logging.getLogger(__name__)

PLOTLY_VERSION: Final[str] = "2.35.2"
PLOTLY_BUNDLE_RESOURCE: Final[str] = f"plotly-gl2d-{PLOTLY_VERSION}.min.js.gz"
DEFAULT_MAX_PLOT_BINS: Final[int] = 48_000
_JINJA_ENV: Final[jinja2.Environment] = jinja2.Environment(
    autoescape=True,
    keep_trailing_newline=True,
)

__all__ = [
    "DEFAULT_MAX_PLOT_BINS",
    "PLOTLY_BUNDLE_RESOURCE",
    "PLOTLY_VERSION",
    "decimate_bins_m4",
    "encode_b64",
    "render_genome_plot",
]


def encode_b64(array: NDArray[np.generic]) -> str:
    """Encode a contiguous NumPy array as a base64 ASCII string."""
    return base64.b64encode(np.ascontiguousarray(array).tobytes()).decode("ascii")


@functools.lru_cache(maxsize=1)
def _get_template() -> jinja2.Template:
    """Load and compile the genome plot Jinja2 template once per process."""
    res = files("ccnv.report").joinpath("templates", "genome_plot.html.j2")
    return _JINJA_ENV.from_string(res.read_text(encoding="utf-8"))


@functools.lru_cache(maxsize=1)
def _load_viewer_assets() -> tuple[str, str]:
    """Load static CSS and combined viewer JS assets once per process."""
    templates_dir = files("ccnv.report").joinpath("templates")
    styles_css = templates_dir.joinpath("genome_plot.css").read_text(encoding="utf-8")
    gene_js = templates_dir.joinpath("gene_track.js").read_text(encoding="utf-8")
    table_js = templates_dir.joinpath("aberrations_table.js").read_text(
        encoding="utf-8"
    )
    viewport_js = templates_dir.joinpath("viewport_controls.js").read_text(
        encoding="utf-8"
    )
    viewer_js = templates_dir.joinpath("genome_plot_viewer.js").read_text(
        encoding="utf-8"
    )
    combined_js = f'(() => {{\n"use strict";\n{viewport_js}\n{gene_js}\n{table_js}\n{viewer_js}\n}})();\n'
    return styles_css, combined_js


@functools.lru_cache(maxsize=1)
def _load_plotly_gz_b64() -> str:
    """Load the bundled gzipped Plotly JS archive as base64 once per process."""
    raw_gz = files("ccnv.report").joinpath(PLOTLY_BUNDLE_RESOURCE).read_bytes()
    return base64.b64encode(raw_gz).decode("ascii")


def _first_per_bucket(
    hit_indices: NDArray[np.intp], bucket_num: NDArray[np.intp]
) -> NDArray[np.intp]:
    hit_buckets = bucket_num[hit_indices]
    first_mask = np.empty(hit_buckets.size, dtype=np.bool_)
    first_mask[0] = True
    first_mask[1:] = hit_buckets[1:] != hit_buckets[:-1]
    return hit_indices[first_mask]


def decimate_bins_m4(
    x: NDArray[np.floating],
    y: NDArray[np.float32],
    z: NDArray[np.float32],
    *,
    max_points: int = DEFAULT_MAX_PLOT_BINS,
    z_preserve: float = 3.0,
) -> NDArray[np.int32]:
    """Select sorted unique M4 (first, argmin, argmax, last) + |z|-outlier indices."""
    x_arr = np.asarray(x)
    y_arr = np.asarray(y)
    z_arr = np.asarray(z)
    if x_arr.ndim != 1 or y_arr.shape != x_arr.shape or z_arr.shape != x_arr.shape:
        raise ValueError("x, y, and z must be 1D arrays of identical length")
    if isinstance(max_points, bool) or max_points < 1:
        raise ValueError("max_points must be a positive integer")
    if not np.isfinite(z_preserve) or z_preserve < 0.0:
        raise ValueError("z_preserve must be a non-negative finite float")

    finite_x = np.flatnonzero(np.isfinite(x_arr))
    if finite_x.size == 0:
        return np.empty(0, dtype=np.int32)
    if finite_x.size <= max_points:
        return finite_x.astype(np.int32)

    fx = x_arr[finite_x].astype(np.float64, copy=False)
    fy = y_arr[finite_x]
    if bool(np.all(fx[1:] >= fx[:-1])):
        order = finite_x
        sx = fx
        sy = fy
    else:
        perm = np.argsort(fx, kind="stable")
        order = finite_x[perm]
        sx = fx[perm]
        sy = fy[perm]

    y_finite = np.isfinite(sy)
    y_min_in = np.where(y_finite, sy, np.inf)
    y_max_in = np.where(y_finite, sy, -np.inf)

    if max_points < 4:
        anchors: list[int] = []
        if bool(np.any(y_finite)):
            anchors.extend(
                (
                    int(order[int(np.argmin(y_min_in))]),
                    int(order[int(np.argmax(y_max_in))]),
                )
            )
        anchors.extend((int(order[0]), int(order[-1])))
        dedup = list(dict.fromkeys(anchors))[:max_points]
        return np.array(sorted(dedup), dtype=np.int32)

    def _bucket_spans(
        xs: NDArray[np.float64], n_b: int
    ) -> tuple[NDArray[np.intp], NDArray[np.intp], NDArray[np.intp]]:
        x_lo = float(xs[0])
        x_hi = float(xs[-1])
        if x_hi <= x_lo:
            return (
                np.array([0], dtype=np.intp),
                np.array([xs.size - 1], dtype=np.intp),
                np.zeros(xs.size, dtype=np.intp),
            )
        scale = n_b / (x_hi - x_lo)
        b_idx = np.clip(np.floor((xs - x_lo) * scale).astype(np.int64), 0, n_b - 1)
        change = np.empty(b_idx.size, dtype=np.bool_)
        change[0] = True
        change[1:] = b_idx[1:] != b_idx[:-1]
        st = np.flatnonzero(change)
        en = np.empty_like(st)
        en[:-1] = st[1:] - 1
        en[-1] = xs.size - 1
        return st, en, np.cumsum(change) - 1

    sz = z_arr[order]
    outlier_local = np.flatnonzero(
        (np.isfinite(sz) & (np.abs(sz) >= z_preserve)) | np.isinf(sz)
    )
    outlier_reserve = min(int(outlier_local.size), max_points // 2)
    m4_budget = max(4, max_points - outlier_reserve)
    n_buckets = max(1, m4_budget // 4)
    starts, ends, bucket_num = _bucket_spans(sx, n_buckets)

    b_min = np.minimum.reduceat(y_min_in, starts)
    argmin_local = _first_per_bucket(
        np.flatnonzero(y_min_in == b_min[bucket_num]), bucket_num
    )
    b_max = np.maximum.reduceat(y_max_in, starts)
    argmax_local = _first_per_bucket(
        np.flatnonzero(y_max_in == b_max[bucket_num]), bucket_num
    )
    m4_picks = np.unique(
        np.concatenate(
            (order[starts], order[argmin_local], order[argmax_local], order[ends])
        )
    )
    if outlier_local.size == 0:
        return m4_picks.astype(np.int32)

    rem_local = outlier_local[~np.isin(order[outlier_local], m4_picks)]
    rem_budget = max_points - int(m4_picks.size)
    if rem_budget <= 0 or rem_local.size == 0:
        return m4_picks.astype(np.int32)
    if rem_local.size <= rem_budget:
        return np.union1d(m4_picks, order[rem_local]).astype(np.int32)
    if rem_budget == 1:
        top_z = int(rem_local[int(np.argmax(np.abs(sz[rem_local])))])
        return np.union1d(m4_picks, np.array([order[top_z]], dtype=order.dtype)).astype(
            np.int32
        )

    rem_buckets = max(1, rem_budget // 2)
    o_starts, _, o_bucket_num = _bucket_spans(sx[rem_local], rem_buckets)
    o_ymin = y_min_in[rem_local]
    o_ymax = y_max_in[rem_local]
    ob_min = np.minimum.reduceat(o_ymin, o_starts)
    ob_max = np.maximum.reduceat(o_ymax, o_starts)
    o_argmin = _first_per_bucket(
        np.flatnonzero(o_ymin == ob_min[o_bucket_num]), o_bucket_num
    )
    o_argmax = _first_per_bucket(
        np.flatnonzero(o_ymax == ob_max[o_bucket_num]), o_bucket_num
    )
    picked_outliers = np.unique(
        np.concatenate((order[rem_local[o_argmin]], order[rem_local[o_argmax]]))
    )
    return np.union1d(m4_picks, picked_outliers).astype(np.int32)


def _map_contigs_to_indices(
    contigs: tuple[str, ...], contig_to_idx: dict[str, int]
) -> NDArray[np.int32]:
    if not contigs:
        return np.empty(0, dtype=np.int32)
    dict_arr = pa.array(contigs, type=pa.string()).dictionary_encode()
    dict_vals = dict_arr.dictionary.to_pylist()
    lut = np.array([contig_to_idx.get(c, -1) for c in dict_vals], dtype=np.int32)
    indices_np = dict_arr.indices.to_numpy(zero_copy_only=False)
    return lut[indices_np]


def _finite_or_none(val: float | None, ndigits: int | None = None) -> float | None:
    if val is None:
        return None
    f_val = float(val)
    if not np.isfinite(f_val):
        return None
    return round(f_val, ndigits) if ndigits is not None else f_val


def _finite_or_zero(val: float | None) -> float:
    if val is None:
        return 0.0
    f_val = float(val)
    return f_val if np.isfinite(f_val) else 0.0


def _resolve_plot_contigs(
    bins: tuple[BinResult, ...],
    segments: tuple[SegmentResult, ...],
    parsed_bands: tuple[Cytoband, ...],
    parsed_genes: tuple[GeneInterval, ...],
    contig_lengths: dict[str, int],
) -> tuple[tuple[str, ...], dict[str, int]]:
    """Validate contig bounds and return naturally ordered contigs and index map."""
    raw_contigs: dict[str, None] = {}
    for result in bins:
        for contig in dict.fromkeys(result.contigs):
            raw_contigs[contig] = None
    for item in segments:
        raw_contigs[item.contig] = None
    if not raw_contigs:
        for band in parsed_bands:
            raw_contigs[band.contig] = None
    if not raw_contigs:
        for gene in parsed_genes:
            raw_contigs[gene.contig] = None

    if len(contig_lengths) > MAX_SCHEMA_CONTIGS:
        raise PredictError(
            f"contig count {len(contig_lengths)} exceeds maximum supported {MAX_SCHEMA_CONTIGS}"
        )
    for c_name, c_len in contig_lengths.items():
        if c_len > MAX_SCHEMA_COORD:
            raise PredictError(
                f"contig {c_name!r} length {c_len} exceeds uint32 bound {MAX_SCHEMA_COORD}"
            )

    ordered = tuple(
        sorted(
            (c for c in raw_contigs if c in contig_lengths and contig_lengths[c] > 0),
            key=natural_sort_key,
        )
    )
    return ordered, {c: i for i, c in enumerate(ordered)}


def _build_bin_buffers(
    bins: tuple[BinResult, ...],
    ordered: tuple[str, ...],
    contig_to_idx: dict[str, int],
    contig_lengths: dict[str, int],
    *,
    max_plot_bins: int,
    z_threshold: float,
) -> tuple[dict[str, str], int, int]:
    """Pack valid bins into M4-decimated base64 typed arrays."""
    bin_c_list: list[NDArray[np.uint16]] = []
    bin_s_list: list[NDArray[np.uint32]] = []
    bin_e_list: list[NDArray[np.uint32]] = []
    bin_r_list: list[NDArray[np.float32]] = []
    bin_z_list: list[NDArray[np.float32]] = []

    for result in bins:
        mapped_c = _map_contigs_to_indices(result.contigs, contig_to_idx)
        valid = ~result.masked & np.isfinite(result.ratios) & (mapped_c >= 0)
        if not np.any(valid):
            continue
        valid_idx = np.flatnonzero(valid)
        s_valid = result.starts[valid_idx]
        e_valid = result.ends[valid_idx]
        if (
            bool(np.any(s_valid < 0))
            or bool(np.any(e_valid < 0))
            or bool(np.any(s_valid > MAX_SCHEMA_COORD))
            or bool(np.any(e_valid > MAX_SCHEMA_COORD))
        ):
            raise PredictError(
                f"bin coordinates exceed uint32 plot bounds [0, {MAX_SCHEMA_COORD}]"
            )
        bin_c_list.append(mapped_c[valid_idx].astype("<u2"))
        bin_s_list.append(s_valid.astype("<u4"))
        bin_e_list.append(e_valid.astype("<u4"))
        bin_r_list.append(result.ratios[valid_idx].astype("<f4"))
        z_clean = np.nan_to_num(
            result.zscores[valid_idx], nan=0.0, posinf=1e6, neginf=-1e6
        ).astype("<f4")
        bin_z_list.append(z_clean)

    if bin_c_list:
        c_arr = np.concatenate(bin_c_list)
        s_arr = np.concatenate(bin_s_list)
        e_arr = np.concatenate(bin_e_list)
        r_arr = np.concatenate(bin_r_list)
        z_arr = np.concatenate(bin_z_list)
    else:
        c_arr = np.empty(0, dtype="<u2")
        s_arr = np.empty(0, dtype="<u4")
        e_arr = np.empty(0, dtype="<u4")
        r_arr = np.empty(0, dtype="<f4")
        z_arr = np.empty(0, dtype="<f4")

    total_valid_bins = int(c_arr.size)
    if total_valid_bins > max_plot_bins and ordered:
        lengths_f64 = np.array([contig_lengths[c] for c in ordered], dtype=np.float64)
        offsets_f64 = np.zeros(len(ordered), dtype=np.float64)
        if len(ordered) > 1:
            offsets_f64[1:] = np.cumsum(lengths_f64[:-1])
        x_f64 = offsets_f64[c_arr] + 0.5 * (
            s_arr.astype(np.float64) + e_arr.astype(np.float64)
        )
        z_keep = min(3.0, float(z_threshold)) if z_threshold > 0.0 else 3.0
        keep = decimate_bins_m4(
            x_f64, r_arr, z_arr, max_points=max_plot_bins, z_preserve=z_keep
        )
        c_arr = c_arr[keep].astype("<u2", copy=False)
        s_arr = s_arr[keep].astype("<u4", copy=False)
        e_arr = e_arr[keep].astype("<u4", copy=False)
        r_arr = r_arr[keep].astype("<f4", copy=False)
        z_arr = z_arr[keep].astype("<f4", copy=False)

    return (
        {
            "c": encode_b64(c_arr),
            "s": encode_b64(s_arr),
            "e": encode_b64(e_arr),
            "r": encode_b64(r_arr),
            "z": encode_b64(z_arr),
        },
        int(c_arr.size),
        total_valid_bins,
    )


def _build_segment_payload(
    segments: tuple[SegmentResult, ...],
    all_segment_ploidies: Sequence[int],
    contig_to_idx: dict[str, int],
    *,
    is_prenatal: bool,
) -> tuple[dict[str, object], int]:
    """Serialize segment rows and per-segment annotation arrays for the viewer payload."""
    seg_rows: list[list[object]] = []
    segment_calls: list[str | None] = []
    segment_cns: list[int | None] = []
    segment_qvals: list[float | None] = []
    segment_iscns: list[str | None] = []
    segment_ploidies: list[int] = []
    segment_mosaic_fracs: list[float | None] = []
    for s, seg_ploidy in zip(segments, all_segment_ploidies, strict=True):
        if s.contig not in contig_to_idx or not np.isfinite(s.ratio):
            continue
        if (
            s.start < 0
            or s.end < 0
            or s.start > MAX_SCHEMA_COORD
            or s.end > MAX_SCHEMA_COORD
        ):
            raise PredictError(
                f"segment coordinates [{s.start}, {s.end}) exceed uint32 bounds [0, {MAX_SCHEMA_COORD}]"
            )
        zf = float(s.zscore)
        z_json: float | str | None = (
            round(zf, 6)
            if np.isfinite(zf)
            else (None if np.isnan(zf) else ("+Inf" if zf > 0.0 else "-Inf"))
        )
        row: list[object] = [
            contig_to_idx[s.contig],
            int(s.start),
            int(s.end),
            round(float(s.ratio), 6),
            z_json,
            int(s.bin_count),
        ]
        if is_prenatal:
            row.extend(
                [
                    bool(s.discordant),
                    _finite_or_none(s.implied_ff, 4),
                    _finite_or_none(s.expected_ratio, 5),
                    s.discordance_reason,
                    _finite_or_none(s.frag_short_ratio, 4),
                    _finite_or_none(s.frag_llr_size, 3),
                    s.origin_call,
                ]
            )
        seg_rows.append(row)
        segment_calls.append(s.call)
        segment_cns.append(int(s.copy_number) if s.copy_number is not None else None)
        qv = float(s.q_value)
        segment_qvals.append(None if np.isnan(qv) else float(min(1.0, max(0.0, qv))))
        segment_iscns.append(s.iscn)
        segment_ploidies.append(int(seg_ploidy))
        segment_mosaic_fracs.append(_finite_or_none(s.mosaic_fraction, 4))

    return (
        {
            "segments": seg_rows,
            "segment_calls": segment_calls,
            "segment_cns": segment_cns,
            "segment_qvals": segment_qvals,
            "segment_iscns": segment_iscns,
            "segment_ploidies": segment_ploidies,
            "segment_mosaic_fracs": segment_mosaic_fracs,
        },
        len(seg_rows),
    )


def _build_gene_payload(
    parsed_genes: tuple[GeneInterval, ...],
    contig_to_idx: dict[str, int],
) -> tuple[dict[str, object], int]:
    """Pack gene intervals into base64 typed arrays and newline-delimited labels."""
    gene_c_vals: list[int] = []
    gene_s_vals: list[int] = []
    gene_e_vals: list[int] = []
    gene_strands: list[str] = []
    gene_names: list[str] = []
    for g in parsed_genes:
        if g.contig not in contig_to_idx or g.end <= g.start:
            continue
        if (
            g.start < 0
            or g.end < 0
            or g.start > MAX_SCHEMA_COORD
            or g.end > MAX_SCHEMA_COORD
        ):
            raise PredictError(
                f"gene coordinates [{g.start}, {g.end}) exceed uint32 bounds [0, {MAX_SCHEMA_COORD}]"
            )
        clean_name = " ".join(str(g.name).splitlines()).replace("\t", " ").strip()
        if not clean_name:
            continue
        gene_c_vals.append(contig_to_idx[g.contig])
        gene_s_vals.append(int(g.start))
        gene_e_vals.append(int(g.end))
        gene_strands.append(g.strand if g.strand in {"+", "-"} else ".")
        gene_names.append(clean_name)

    gene_c_arr = np.asarray(gene_c_vals, dtype="<u2")
    gene_s_arr = np.asarray(gene_s_vals, dtype="<u4")
    gene_e_arr = np.asarray(gene_e_vals, dtype="<u4")
    n_genes = int(gene_c_arr.size)
    return (
        {
            "n": n_genes,
            "c": encode_b64(gene_c_arr),
            "s": encode_b64(gene_s_arr),
            "e": encode_b64(gene_e_arr),
            "st": "".join(gene_strands),
            "names": "\n".join(gene_names),
        },
        n_genes,
    )


def _build_prenatal_payload(prenatal_result: FetalFractionResult) -> dict[str, object]:
    """Serialize fetal fraction, twin, and SCA summaries for the viewer payload."""
    raw_eff_ff = (
        prenatal_result.effective_ff
        if prenatal_result.effective_ff is not None
        else prenatal_result.active_ff
    )
    twin_payload: dict[str, object] | None = None
    if prenatal_result.twin is not None:
        twin_payload = {
            "call": prenatal_result.twin.call,
            "fetal_sexes": list(prenatal_result.twin.fetal_sexes),
            "is_twin": bool(prenatal_result.twin.is_twin),
            "twin_probability": _finite_or_none(prenatal_result.twin.twin_probability),
            "confidence": _finite_or_none(prenatal_result.twin.confidence),
            "posteriors": {
                str(k): _finite_or_zero(v)
                for k, v in prenatal_result.twin.posteriors.items()
            },
            "male_ff": _finite_or_none(prenatal_result.twin.male_ff),
            "female_ff": _finite_or_none(prenatal_result.twin.female_ff),
        }
    return {
        "fetal_sex": prenatal_result.fetal_sex,
        "gestation": prenatal_result.gestation,
        "fetal_sexes": (
            list(prenatal_result.fetal_sexes)
            if prenatal_result.fetal_sexes is not None
            else None
        ),
        "male_ff": _finite_or_none(prenatal_result.male_ff),
        "female_ff": _finite_or_none(prenatal_result.female_ff),
        "twin_confidence": _finite_or_none(prenatal_result.twin_confidence),
        "twin": twin_payload,
        "active_ff": _finite_or_none(prenatal_result.active_ff),
        "effective_ff": _finite_or_none(raw_eff_ff, 6),
        "active_ff_source": prenatal_result.active_ff_source,
        "ffy": _finite_or_none(prenatal_result.ffy),
        "ffx": _finite_or_none(prenatal_result.ffx),
        "ffa": _finite_or_none(prenatal_result.ffa),
        "ff_size": _finite_or_none(prenatal_result.ff_size),
        "sca_call": prenatal_result.sca.call,
        "is_aneuploid": bool(prenatal_result.sca.is_aneuploid),
        "low_ff_warning": bool(prenatal_result.low_ff_warning),
        "warnings": list(prenatal_result.warnings),
    }


def render_genome_plot(
    path: Path,
    bins: tuple[BinResult, ...],
    segments: tuple[SegmentResult, ...],
    contig_lengths: dict[str, int],
    *,
    cytobands: Sequence[Cytoband] | None = None,
    genes: Sequence[GeneInterval] | None = None,
    z_threshold: float = 5.0,
    ratio_threshold: float | None = None,
    sample_name: str | None = None,
    prenatal_result: FetalFractionResult | None = None,
    max_plot_bins: int = DEFAULT_MAX_PLOT_BINS,
    genome_build: str | None = None,
) -> None:
    """Write an interactive Plotly WebGL HTML viewer with M4-decimated typed buffers."""
    parsed_bands: tuple[Cytoband, ...] = (
        tuple(cytobands) if cytobands is not None else ()
    )
    parsed_genes: tuple[GeneInterval, ...] = tuple(genes) if genes is not None else ()
    contig_ploidy_map = infer_contig_ploidies(bins, prenatal_result)
    all_segment_ploidies = resolve_segment_ploidies(
        segments,
        bins,
        prenatal_result,
        contig_ploidy_map=contig_ploidy_map,
    )
    if parsed_bands and segments:
        segments = annotate_segments_iscn(
            segments,
            parsed_bands,
            genome_build=genome_build,
            segment_ploidies=all_segment_ploidies,
        )

    ordered, contig_to_idx = _resolve_plot_contigs(
        bins, segments, parsed_bands, parsed_genes, contig_lengths
    )
    bins_payload, n_bins, total_valid_bins = _build_bin_buffers(
        bins,
        ordered,
        contig_to_idx,
        contig_lengths,
        max_plot_bins=max_plot_bins,
        z_threshold=z_threshold,
    )
    segment_payload, n_segments = _build_segment_payload(
        segments,
        all_segment_ploidies,
        contig_to_idx,
        is_prenatal=prenatal_result is not None,
    )
    band_rows = [
        [contig_to_idx[b.contig], int(b.start), int(b.end), b.name, b.stain]
        for b in parsed_bands
        if b.contig in contig_to_idx
    ]
    gene_payload, n_genes = _build_gene_payload(parsed_genes, contig_to_idx)

    title = sample_name or path.stem.removesuffix("_plot")
    payload: dict[str, object] = {
        "sample": title,
        "contigs": list(ordered),
        "lengths": [int(contig_lengths[c]) for c in ordered],
        "contig_ploidy": [int(contig_ploidy_map.get(c, 2)) for c in ordered],
        "z_thresh": _finite_or_zero(z_threshold),
        "r_thresh": _finite_or_zero(ratio_threshold),
        "n_bins": n_bins,
        "total_bins": total_valid_bins,
        "bins": bins_payload,
        **segment_payload,
        "genome_build": genome_build,
        "cytobands": band_rows,
        "genes": gene_payload,
    }
    if prenatal_result is not None:
        payload["prenatal"] = _build_prenatal_payload(prenatal_result)
    payload_json = (
        json.dumps(payload, separators=(",", ":"), allow_nan=False)
        .replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
    )
    styles_css, viewer_js = _load_viewer_assets()
    html = _get_template().render(
        title=title,
        styles_css=styles_css,
        plotly_gz_b64=_load_plotly_gz_b64(),
        payload_json=payload_json,
        viewer_js=viewer_js,
    )
    write_text_atomic(path, html)
    if logger.isEnabledFor(logging.DEBUG):
        logger.debug(
            "wrote interactive genome HTML plot %s "
            "(%.1f KB, %d/%d bins, %d segments, %d cytobands, %d genes)",
            path,
            path.stat().st_size / 1024,
            n_bins,
            total_valid_bins,
            n_segments,
            len(band_rows),
            n_genes,
        )
