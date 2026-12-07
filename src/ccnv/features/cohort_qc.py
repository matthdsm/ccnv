"""Pre-reference cohort anomaly screening for germline and prenatal control pools."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal

import numpy as np
from numpy.typing import NDArray

from ccnv.features.binning import compute_bin_exposure
from ccnv.features.cohort import Cohort, subset_cohort
from ccnv.features.sex import (
    SexLabel,
    _sum_counts_by_sample,
    infer_germline_sex_2d,
    par_xtr_mask,
)
from ccnv.models import (
    AnalysisMode,
    CohortQcAction,
    CohortQcThresholds,
    InvalidInputError,
    normalize_chr,
)
from ccnv.stats import mad_scale

DEFAULT_GERMLINE_AUTOSOMAL_DEV: Final[float] = 0.12
DEFAULT_GERMLINE_AUTOSOMAL_Z: Final[float] = 4.5
DEFAULT_PRENATAL_AUTOSOMAL_DEV: Final[float] = 0.025
DEFAULT_PRENATAL_AUTOSOMAL_Z: Final[float] = 5.0

_MIN_BASELINE_SAMPLES: Final[int] = 5
_MIN_GC_BINS: Final[int] = 20
_MIN_GC_STRATUM_BINS: Final[int] = 10
_NUM_GC_STRATA: Final[int] = 10
_MIN_ADJACENT_PAIRS: Final[int] = 20
_DISPERSION_CHUNK_ROWS: Final[int] = 4096
_SQRT2: Final[float] = math.sqrt(2.0)

__all__ = [
    "DEFAULT_GERMLINE_AUTOSOMAL_DEV",
    "DEFAULT_GERMLINE_AUTOSOMAL_Z",
    "DEFAULT_PRENATAL_AUTOSOMAL_DEV",
    "DEFAULT_PRENATAL_AUTOSOMAL_Z",
    "CohortScreeningResult",
    "FlaggedSample",
    "resolve_cohort_qc_thresholds",
    "screen_cohort_samples",
]


@dataclass(frozen=True, slots=True)
class FlaggedSample:
    """Per-sample anomaly screening record with machine-readable reason codes."""

    index: int
    sample: str
    reasons: tuple[str, ...]
    metrics: dict[str, object]
    excluded: bool


@dataclass(frozen=True, slots=True)
class CohortScreeningResult:
    """Cohort-wide anomaly screening verdict, masks, and privacy-scoped summaries."""

    action: CohortQcAction
    input_sample_count: int
    retained_sample_count: int
    flagged_mask: NDArray[np.bool_]
    excluded_mask: NDArray[np.bool_]
    flagged_samples: tuple[FlaggedSample, ...]
    reason_counts: dict[str, int]

    @property
    def flagged_count(self) -> int:
        """Total number of samples flagged by one or more anomaly checks."""
        return len(self.flagged_samples)

    @property
    def excluded_count(self) -> int:
        """Total number of samples excluded from downstream reference fitting."""
        return int(np.count_nonzero(self.excluded_mask))

    def to_parquet_summary(self) -> dict[str, object]:
        """Return an anonymous path- and filename-free summary for Parquet metadata."""
        return {
            "action": str(self.action),
            "input_sample_count": int(self.input_sample_count),
            "retained_sample_count": int(self.retained_sample_count),
            "flagged_count": self.flagged_count,
            "excluded_count": self.excluded_count,
            "flagged_indices": [int(s.index) for s in self.flagged_samples],
            "reason_counts": dict(self.reason_counts),
            "flagged_reasons": {
                str(s.index): list(s.reasons) for s in self.flagged_samples
            },
            "flagged_metrics": {
                str(s.index): dict(s.metrics) for s in self.flagged_samples
            },
        }

    def format_warning_lines(self, max_samples: int = 20) -> tuple[str, ...]:
        """Format concise human-readable warning lines for flagged samples."""
        if not self.flagged_samples:
            return ()
        reason_str = ", ".join(
            f"{k}={v}" for k, v in sorted(self.reason_counts.items())
        )
        lines: list[str] = [
            (
                f"cohort QC flagged {self.flagged_count}/{self.input_sample_count} sample(s) "
                f"(action={self.action}, excluded={self.excluded_count}): {reason_str}"
            )
        ]
        for item in self.flagged_samples[:max_samples]:
            reasons = ",".join(item.reasons)
            detail = _format_metric_snippet(item.metrics)
            suffix = f" ({detail})" if detail else ""
            lines.append(f"  - [{item.index}] {item.sample}: {reasons}{suffix}")
        remaining = self.flagged_count - max_samples
        if remaining > 0:
            lines.append(
                f"  ... and {remaining} more flagged sample(s); inspect reference QC JSON"
            )
        return tuple(lines)


def _format_metric_snippet(metrics: dict[str, object]) -> str:
    parts: list[str] = []
    rel_d = metrics.get("relative_depth")
    if isinstance(rel_d, (int, float)) and rel_d < 0.25:
        parts.append(f"rel_depth={rel_d:.3f}")
    empty_c = metrics.get("empty_contigs")
    if isinstance(empty_c, list) and empty_c:
        shown = ",".join(str(c) for c in empty_c[:4])
        extra = f"+{len(empty_c) - 4}" if len(empty_c) > 4 else ""
        parts.append(f"empty={shown}{extra}")
    abn_c = metrics.get("abnormal_contigs")
    if isinstance(abn_c, dict) and abn_c:
        items = list(abn_c.items())[:4]
        abn_str = ",".join(
            f"{k}={v['ratio']:.2f}x"
            for k, v in items
            if isinstance(v, dict) and isinstance(v.get("ratio"), (int, float))
        )
        extra = f"+{len(abn_c) - 4}" if len(abn_c) > 4 else ""
        if abn_str:
            parts.append(f"{abn_str}{extra}")
    disp_r = metrics.get("dispersion_ratio")
    if isinstance(disp_r, (int, float)):
        parts.append(f"disp={disp_r:.2f}x")
    if metrics.get("sex_quarantined"):
        parts.append("sex_outlier")
    return "; ".join(parts)


def resolve_cohort_qc_thresholds(
    mode: AnalysisMode | Literal["germline", "prenatal"],
    overrides: CohortQcThresholds | None = None,
) -> tuple[CohortQcThresholds, float, float]:
    """Resolve mode-aware screening thresholds as ``(config, min_autosomal_dev, autosomal_z_threshold)``."""
    cfg = overrides if overrides is not None else CohortQcThresholds()
    is_prenatal = str(mode) == "prenatal"
    min_auto_dev = (
        cfg.min_autosomal_dev
        if cfg.min_autosomal_dev is not None
        else (
            DEFAULT_PRENATAL_AUTOSOMAL_DEV
            if is_prenatal
            else DEFAULT_GERMLINE_AUTOSOMAL_DEV
        )
    )
    auto_z_thr = (
        cfg.autosomal_z_threshold
        if cfg.autosomal_z_threshold is not None
        else (
            DEFAULT_PRENATAL_AUTOSOMAL_Z
            if is_prenatal
            else DEFAULT_GERMLINE_AUTOSOMAL_Z
        )
    )
    return cfg, min_auto_dev, auto_z_thr


def _build_gc_strata(
    gc_vals: NDArray[np.float64],
) -> tuple[NDArray[np.intp], int] | None:
    """Partition finite GC values into equal-count strata merged to >= 10 bins each."""
    finite = np.isfinite(gc_vals)
    n_finite = int(np.count_nonzero(finite))
    if n_finite < _MIN_GC_BINS:
        return None
    f_vals = gc_vals[finite]
    n_target = min(_NUM_GC_STRATA, n_finite // _MIN_GC_STRATUM_BINS)
    edges = np.unique(np.quantile(f_vals, np.linspace(0.0, 1.0, n_target + 1)))
    if edges.size < 3:
        return None
    raw_ids = np.full(gc_vals.size, -1, dtype=np.intp)
    raw_ids[finite] = np.searchsorted(edges[1:-1], f_vals, side="left")
    n_raw = int(edges.size - 1)

    counts = np.bincount(raw_ids[finite], minlength=n_raw)
    groups: list[list[int]] = [[b] for b in range(n_raw)]
    g_counts: list[int] = [int(counts[b]) for b in range(n_raw)]
    while len(g_counts) > 1 and min(g_counts) < _MIN_GC_STRATUM_BINS:
        idx = int(np.argmin(g_counts))
        if idx == 0:
            nbr = 1
        elif idx == len(g_counts) - 1:
            nbr = idx - 1
        else:
            nbr = idx - 1 if g_counts[idx - 1] <= g_counts[idx + 1] else idx + 1
        lo, hi = (idx, nbr) if idx < nbr else (nbr, idx)
        groups[lo].extend(groups[hi])
        g_counts[lo] += g_counts[hi]
        del groups[hi]
        del g_counts[hi]

    if len(groups) < 2:
        return None
    lut = np.empty(n_raw, dtype=np.intp)
    for new_id, members in enumerate(groups):
        for old_id in members:
            lut[old_id] = new_id
    compact = np.full(gc_vals.size, -1, dtype=np.intp)
    compact[finite] = lut[raw_ids[finite]]
    return compact, len(groups)


@dataclass(frozen=True, slots=True)
class _GcStratumSummary:
    strata_ids: NDArray[np.intp]
    counts: NDArray[np.float64]
    exposure: NDArray[np.float64]
    bins: NDArray[np.int64]
    gc_mean: NDArray[np.float64]
    contig_exposure: NDArray[np.float64]
    contig_bins: NDArray[np.int64]
    contig_counts: NDArray[np.float64]


def _dispersion_chunk_rows(n_base: int, itemsize: int, max_batch_memory_mb: int) -> int:
    """Size dispersion chunks to fit gather, float64 block, and median workspace within budget."""
    budget_bytes = max(1, max_batch_memory_mb) * 1024 * 1024
    bytes_per_row = max(n_base * (itemsize + 16), 1)
    return max(1, min(_DISPERSION_CHUNK_ROWS, budget_bytes // bytes_per_row))


def _accumulate_autosomal_summaries(
    counts: NDArray[np.float32] | NDArray[np.float64],
    auto_idx: NDArray[np.intp],
    auto_contig_codes: NDArray[np.intp],
    n_auto_contigs: int,
    exposure_auto: NDArray[np.float64],
    gc_auto: NDArray[np.float64] | None,
    gc_strata: tuple[NDArray[np.intp], int] | None,
    *,
    max_batch_memory_mb: int = 256,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    _GcStratumSummary | None,
]:
    """Accumulate per-contig, total autosomal, and optional LOCO GC-stratum counts in one pass."""
    n_samples = int(counts.shape[1])
    n_auto = int(auto_idx.size)
    contig_sums = np.zeros((n_auto_contigs, n_samples), dtype=np.float64)
    strata_ids: NDArray[np.intp] | None = None
    n_strata = 0
    stratum_counts: NDArray[np.float64] | None = None
    contig_stratum_counts: NDArray[np.float64] | None = None
    if gc_strata is not None:
        cand_ids, cand_n = gc_strata
        loco_budget = min(64, max(1, max_batch_memory_mb // 4)) * 1024 * 1024
        if n_auto_contigs * cand_n * n_samples * 8 <= loco_budget:
            strata_ids, n_strata = cand_ids, cand_n
            stratum_counts = np.zeros((n_strata, n_samples), dtype=np.float64)
            contig_stratum_counts = np.zeros(
                (n_auto_contigs, n_strata, n_samples), dtype=np.float64
            )

    acc_budget = min(32, max(1, max_batch_memory_mb // 4)) * 1024 * 1024
    step = max(1, acc_budget // max(n_samples * (int(counts.dtype.itemsize) + 8), 1))
    for r0 in range(0, n_auto, step):
        r1 = min(r0 + step, n_auto)
        idx_chunk = auto_idx[r0:r1]
        if int(idx_chunk[-1] - idx_chunk[0]) == idx_chunk.size - 1:
            row_slice = counts[int(idx_chunk[0]) : int(idx_chunk[-1]) + 1]
        else:
            row_slice = counts[idx_chunk]
        block = np.asarray(row_slice, dtype=np.float64)
        c_chunk = auto_contig_codes[r0:r1]
        u_c = np.unique(c_chunk)
        if u_c.size == 1:
            ci = int(u_c[0])
            contig_sums[ci] += np.sum(block, axis=0, dtype=np.float64)
            if (
                strata_ids is not None
                and stratum_counts is not None
                and contig_stratum_counts is not None
            ):
                s_chunk = strata_ids[r0:r1]
                for b in range(n_strata):
                    in_b = s_chunk == b
                    if np.any(in_b):
                        s_sum = np.sum(block[in_b], axis=0, dtype=np.float64)
                        stratum_counts[b] += s_sum
                        contig_stratum_counts[ci, b] += s_sum
        else:
            s_chunk_m = strata_ids[r0:r1] if strata_ids is not None else None
            for c_val in u_c:
                ci = int(c_val)
                in_c = c_chunk == ci
                contig_sums[ci] += np.sum(block[in_c], axis=0, dtype=np.float64)
                if (
                    s_chunk_m is not None
                    and stratum_counts is not None
                    and contig_stratum_counts is not None
                ):
                    for b in range(n_strata):
                        in_cb = in_c & (s_chunk_m == b)
                        if np.any(in_cb):
                            s_sum = np.sum(block[in_cb], axis=0, dtype=np.float64)
                            stratum_counts[b] += s_sum
                            contig_stratum_counts[ci, b] += s_sum

    auto_totals = np.sum(contig_sums, axis=0)
    if (
        strata_ids is None
        or stratum_counts is None
        or contig_stratum_counts is None
        or gc_auto is None
    ):
        return contig_sums, auto_totals, None

    valid_s = strata_ids >= 0
    stratum_bins = np.bincount(strata_ids[valid_s], minlength=n_strata).astype(np.int64)
    stratum_exp = np.bincount(
        strata_ids[valid_s], weights=exposure_auto[valid_s], minlength=n_strata
    ).astype(np.float64)
    stratum_gc_mean = (
        np.bincount(strata_ids[valid_s], weights=gc_auto[valid_s], minlength=n_strata)
        / np.maximum(stratum_bins, 1)
    ).astype(np.float64)
    contig_stratum_exp = np.zeros((n_auto_contigs, n_strata), dtype=np.float64)
    np.add.at(
        contig_stratum_exp,
        (auto_contig_codes[valid_s], strata_ids[valid_s]),
        exposure_auto[valid_s],
    )
    contig_stratum_bins = np.zeros((n_auto_contigs, n_strata), dtype=np.int64)
    np.add.at(
        contig_stratum_bins,
        (auto_contig_codes[valid_s], strata_ids[valid_s]),
        1,
    )
    return (
        contig_sums,
        auto_totals,
        _GcStratumSummary(
            strata_ids=strata_ids,
            counts=stratum_counts,
            exposure=stratum_exp,
            bins=stratum_bins,
            gc_mean=stratum_gc_mean,
            contig_exposure=contig_stratum_exp,
            contig_bins=contig_stratum_bins,
            contig_counts=contig_stratum_counts,
        ),
    )


def _compute_autosomal_rel_ratios(
    contig_sums: NDArray[np.float64],
    contig_has_baseline: NDArray[np.bool_],
    base_mask: NDArray[np.bool_],
    gc_summary: _GcStratumSummary | None,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.bool_],
    tuple[NDArray[np.intp], NDArray[np.float64]] | None,
]:
    """Compute LOCO GC-detrended (or fraction fallback) per-autosome relative ratios."""
    n_contigs, n_samples = contig_sums.shape
    if gc_summary is not None:
        n_strata = int(gc_summary.counts.shape[0])
        stratum_rates = gc_summary.counts / np.maximum(
            gc_summary.exposure[:, np.newaxis], 1e-12
        )
        med_stratum_rate = np.median(stratum_rates[:, base_mask], axis=1)
        pos_global = med_stratum_rate > 0.0
        if int(np.count_nonzero(pos_global)) >= 2:
            expected = np.zeros((n_contigs, n_samples), dtype=np.float64)
            loco_supported = 0
            for c in np.flatnonzero(contig_has_baseline):
                ci = int(c)
                other_bins = gc_summary.bins - gc_summary.contig_bins[ci]
                other_exp = gc_summary.exposure - gc_summary.contig_exposure[ci]
                other_counts = gc_summary.counts - gc_summary.contig_counts[ci]
                valid_other = (other_bins >= _MIN_GC_STRATUM_BINS) & (other_exp > 0.0)
                if int(np.count_nonzero(valid_other)) >= 2:
                    other_rates = np.where(
                        valid_other[:, np.newaxis],
                        other_counts / np.maximum(other_exp[:, np.newaxis], 1e-12),
                        0.0,
                    )
                    other_med = np.median(other_rates[:, base_mask], axis=1)
                    pos_other = valid_other & (other_med > 0.0)
                else:
                    other_rates = np.zeros((n_strata, n_samples), dtype=np.float64)
                    other_med = np.zeros(n_strata, dtype=np.float64)
                    pos_other = np.zeros(n_strata, dtype=np.bool_)

                if int(np.count_nonzero(pos_other)) >= 2:
                    loco_supported += 1
                    other_ry = np.where(
                        pos_other[:, np.newaxis],
                        other_rates / np.maximum(other_med[:, np.newaxis], 1e-12),
                        1.0,
                    )
                    other_med_y = np.median(other_ry[pos_other], axis=0)
                    gc_factor_c = np.where(
                        pos_other[:, np.newaxis],
                        other_ry / np.maximum(other_med_y[np.newaxis, :], 1e-12),
                        1.0,
                    )
                    missing = (
                        pos_global
                        & (~pos_other)
                        & (gc_summary.contig_exposure[ci] > 0.0)
                    )
                    if np.any(missing):
                        x_obs = gc_summary.gc_mean[pos_other]
                        if float(np.ptp(x_obs)) >= 0.02:
                            x_mean = float(np.mean(x_obs))
                            xc = x_obs - x_mean
                            denom = float(xc @ xc)
                            if denom > 0.0:
                                y_obs = np.log(
                                    np.clip(gc_factor_c[pos_other], 0.1, 10.0)
                                )
                                slope = (xc @ y_obs) / denom
                                intercept = np.mean(y_obs, axis=0) - slope * x_mean
                                pred_log = (
                                    gc_summary.gc_mean[missing, np.newaxis]
                                    * slope[np.newaxis, :]
                                    + intercept[np.newaxis, :]
                                )
                                gc_factor_c[missing] = np.exp(
                                    np.clip(pred_log, -2.0, 2.0)
                                )
                    expected[ci] = (
                        gc_summary.contig_exposure[ci, pos_global]
                        * med_stratum_rate[pos_global]
                    ) @ gc_factor_c[pos_global]
                else:
                    expected[ci] = float(
                        np.sum(
                            gc_summary.contig_exposure[ci, pos_global]
                            * med_stratum_rate[pos_global]
                        )
                    )

            if loco_supported > 0:
                raw_r = np.where(
                    expected > 0.0, contig_sums / np.maximum(expected, 1e-12), 0.0
                )
                sample_med_r = np.median(raw_r[contig_has_baseline], axis=0)
                norm_r = raw_r / np.maximum(sample_med_r[np.newaxis, :], 1e-12)
                contig_med = np.median(norm_r[:, base_mask], axis=1)
                valid_c = contig_has_baseline & (contig_med > 0.0)
                rel_ratios = np.where(
                    valid_c[:, np.newaxis],
                    norm_r / np.maximum(contig_med[:, np.newaxis], 1e-12),
                    1.0,
                )
                rel_yield = np.where(
                    pos_global[:, np.newaxis],
                    stratum_rates / np.maximum(med_stratum_rate[:, np.newaxis], 1e-12),
                    1.0,
                )
                sample_med_y = np.median(rel_yield[pos_global], axis=0)
                global_gc_factor = rel_yield / np.maximum(
                    sample_med_y[np.newaxis, :], 1e-12
                )
                return rel_ratios, valid_c, (gc_summary.strata_ids, global_gc_factor)

    active_totals = np.sum(contig_sums[contig_has_baseline], axis=0)
    fracs = contig_sums / np.maximum(active_totals[np.newaxis, :], 1e-12)
    contig_med = np.median(fracs[:, base_mask], axis=1)
    valid_c = contig_has_baseline & (contig_med > 0.0)
    rel_ratios = np.where(
        valid_c[:, np.newaxis],
        fracs / np.maximum(contig_med[:, np.newaxis], 1e-12),
        1.0,
    )
    return rel_ratios, valid_c, None


def _compute_sample_dispersions(
    counts: NDArray[np.float32] | NDArray[np.float64],
    auto_idx: NDArray[np.intp],
    auto_contig_codes: NDArray[np.intp],
    starts: NDArray[np.int64],
    ends: NDArray[np.int64],
    rel_depth: NDArray[np.float64],
    base_mask: NDArray[np.bool_],
    gc_model: tuple[NDArray[np.intp], NDArray[np.float64]] | None = None,
    *,
    max_batch_memory_mb: int = 256,
) -> tuple[NDArray[np.float64], bool]:
    """Compute streaming adjacent-bin log2-ratio MAD per baseline sample."""
    n_samples = int(counts.shape[1])
    sample_mad = np.full(n_samples, np.nan, dtype=np.float64)
    n_auto = int(auto_idx.size)
    if n_auto < 2 or int(np.count_nonzero(base_mask)) < _MIN_BASELINE_SAMPLES:
        return sample_mad, False

    s_auto = starts[auto_idx]
    e_auto = ends[auto_idx]
    adj_ok = (auto_contig_codes[:-1] == auto_contig_codes[1:]) & (
        s_auto[1:] == e_auto[:-1]
    )
    if int(np.count_nonzero(adj_ok)) < _MIN_ADJACENT_PAIRS:
        return sample_mad, False

    base_idx = np.flatnonzero(base_mask)
    base_depth = np.maximum(rel_depth[base_idx], 1e-12)
    chunk_rows = _dispersion_chunk_rows(
        int(base_idx.size), int(counts.dtype.itemsize), max_batch_memory_mb
    )
    med_bin = np.zeros(n_auto, dtype=np.float64)
    for r0 in range(0, n_auto, chunk_rows):
        r1 = min(r0 + chunk_rows, n_auto)
        idx_chunk = auto_idx[r0:r1]
        if int(idx_chunk[-1] - idx_chunk[0]) == idx_chunk.size - 1:
            block = np.asarray(
                counts[int(idx_chunk[0]) : int(idx_chunk[-1]) + 1, base_idx],
                dtype=np.float64,
            )
        else:
            block = np.asarray(counts[np.ix_(idx_chunk, base_idx)], dtype=np.float64)
        block /= base_depth[np.newaxis, :]
        med_bin[r0:r1] = np.median(block, axis=1, overwrite_input=True)

    gc_factor: NDArray[np.float64] | None = None
    safe_strata: NDArray[np.intp] | None = None
    has_strata: NDArray[np.bool_] | None = None
    if gc_model is not None:
        strata_ids, gc_factor = gc_model
        has_strata = strata_ids >= 0
        safe_strata = np.maximum(strata_ids, 0)

    for j in base_idx:
        ji = int(j)
        col = np.asarray(counts[:, ji][auto_idx], dtype=np.float64)
        exp_col = med_bin * float(rel_depth[ji])
        if gc_factor is not None and safe_strata is not None and has_strata is not None:
            exp_col = exp_col * np.where(has_strata, gc_factor[safe_strata, ji], 1.0)
        lr = np.log2((col + 1.0) / (exp_col + 1.0))
        diffs = np.diff(lr)[adj_ok]
        sample_mad[ji] = float(mad_scale(diffs) / _SQRT2)
    return sample_mad, True


def _screen_sex_anomalies(
    cohort: Cohort,
    c_arr: NDArray[np.str_],
    usable: NDArray[np.bool_],
    exposure_all: NDArray[np.float64],
    auto_totals: NDArray[np.float64],
    auto_exp: float,
    base_mask: NDArray[np.bool_],
    *,
    mode: AnalysisMode | Literal["germline", "prenatal"],
    sex_contigs: tuple[str, ...],
    signal_contig: str | None,
    min_sex_group_size: int,
    sex_cutoff: float | None,
    explicit_sexes: Sequence[SexLabel | None] | None,
    thresholds: CohortQcThresholds,
    max_batch_memory_mb: int = 256,
    scratch_dir: Path | None = None,
) -> NDArray[np.bool_]:
    """Identify sex-chromosome karyotype outliers across germline or prenatal cohorts."""
    n_samples = int(cohort.counts.shape[1])
    sex_flagged = np.zeros(n_samples, dtype=np.bool_)
    n_base = int(np.count_nonzero(base_mask))
    if not sex_contigs:
        return sex_flagged

    if str(mode) == "germline":
        if signal_contig is None or n_base < max(2, min_sex_group_size):
            return sex_flagged
        all_base = bool(np.all(base_mask))
        base_idx = np.flatnonzero(base_mask)
        sub_cohort = (
            cohort
            if all_base
            else subset_cohort(
                cohort,
                base_mask,
                max_batch_memory_mb=max_batch_memory_mb,
                scratch_dir=scratch_dir,
                recompute_frag_covariates=False,
            )
        )
        sub_explicit = (
            None
            if explicit_sexes is None
            else (
                explicit_sexes
                if all_base
                else tuple(explicit_sexes[int(i)] for i in base_idx)
            )
        )
        sex_inf = infer_germline_sex_2d(
            sub_cohort,
            usable,
            min_group_size=min_sex_group_size,
            signal_contig=signal_contig,
            cutoff=sex_cutoff,
            explicit_labels=sub_explicit,
        )
        if sex_inf.quarantined_mask.size == base_idx.size:
            sex_flagged[base_idx[sex_inf.quarantined_mask]] = True
        return sex_flagged

    x_names = tuple(c for c in sex_contigs if normalize_chr(c) == "X")
    if not x_names or auto_exp <= 0.0 or n_base < _MIN_BASELINE_SAMPLES:
        return sex_flagged
    x_clean = np.zeros(c_arr.size, dtype=np.bool_)
    for xn in x_names:
        x_len = cohort.contig_lengths.get(xn, 0)
        x_clean |= par_xtr_mask(
            c_arr == xn, cohort.starts, cohort.ends, x_len, contig_name=xn
        )
    x_mask = x_clean & usable if np.any(x_clean & usable) else x_clean
    if not np.any(x_mask):
        return sex_flagged
    x_exp = float(np.sum(exposure_all[x_mask]))
    if x_exp <= 0.0:
        return sex_flagged
    x_counts = _sum_counts_by_sample(cohort.counts, x_mask)
    rate_auto = auto_totals / auto_exp
    d_x = np.where(
        rate_auto > 0.0, (x_counts / x_exp) / np.maximum(rate_auto, 1e-12), 0.0
    )
    med_dx = float(np.median(d_x[base_mask]))
    if med_dx <= 0.0:
        return sex_flagged
    rel_x = d_x / med_dx
    sigma_x = max(float(mad_scale(rel_x[base_mask])), 1e-4)
    z_x = (rel_x - 1.0) / sigma_x
    return (
        base_mask
        & (np.abs(rel_x - 1.0) >= thresholds.prenatal_chrx_dev)
        & (np.abs(z_x) >= thresholds.prenatal_chrx_z_threshold)
    )


def _assemble_screening_result(
    *,
    action: CohortQcAction,
    paths: tuple[Path, ...],
    n_samples: int,
    rel_depth: NDArray[np.float64],
    low_depth_mask: NDArray[np.bool_],
    empty_contigs_per_sample: Sequence[Sequence[str]],
    abnormal_contigs_per_sample: Sequence[dict[str, dict[str, float]]],
    sex_flagged: NDArray[np.bool_],
    disp_flagged: NDArray[np.bool_],
    sample_mad: NDArray[np.float64],
    disp_ratio_arr: NDArray[np.float64],
    disp_z_arr: NDArray[np.float64],
) -> CohortScreeningResult:
    """Assemble per-sample anomaly records, reason tallies, and exclusion masks."""
    flagged_mask = np.zeros(n_samples, dtype=np.bool_)
    reason_counter: Counter[str] = Counter()
    flagged_list: list[FlaggedSample] = []
    will_exclude = action == CohortQcAction.exclude
    for j in range(n_samples):
        reasons: list[str] = []
        metrics: dict[str, object] = {"relative_depth": round(float(rel_depth[j]), 4)}
        if bool(low_depth_mask[j]):
            reasons.append("low_depth")
        if empty_contigs_per_sample[j]:
            reasons.append("empty_autosome")
            metrics["empty_contigs"] = list(empty_contigs_per_sample[j])
        if abnormal_contigs_per_sample[j]:
            reasons.append("autosomal_imbalance")
            metrics["abnormal_contigs"] = dict(abnormal_contigs_per_sample[j])
        if bool(sex_flagged[j]):
            reasons.append("sex_anomaly")
            metrics["sex_quarantined"] = True
        if bool(disp_flagged[j]):
            reasons.append("high_dispersion")
            metrics["dispersion_mad"] = round(float(sample_mad[j]), 4)
            metrics["dispersion_ratio"] = round(float(disp_ratio_arr[j]), 3)
            metrics["dispersion_z"] = round(float(disp_z_arr[j]), 2)
        if reasons:
            flagged_mask[j] = True
            for r in reasons:
                reason_counter[r] += 1
            sample_name = paths[j].name if j < len(paths) else f"sample_{j}"
            flagged_list.append(
                FlaggedSample(
                    index=j,
                    sample=sample_name,
                    reasons=tuple(reasons),
                    metrics=metrics,
                    excluded=will_exclude,
                )
            )

    excluded_mask = (
        flagged_mask.copy() if will_exclude else np.zeros(n_samples, dtype=np.bool_)
    )
    retained = int(n_samples - np.count_nonzero(excluded_mask))
    return CohortScreeningResult(
        action=action,
        input_sample_count=n_samples,
        retained_sample_count=retained,
        flagged_mask=flagged_mask,
        excluded_mask=excluded_mask,
        flagged_samples=tuple(flagged_list),
        reason_counts=dict(sorted(reason_counter.items())),
    )


def screen_cohort_samples(
    cohort: Cohort,
    *,
    usable: NDArray[np.bool_],
    autosomes: tuple[str, ...],
    sex_contigs: tuple[str, ...],
    signal_contig: str | None,
    mode: AnalysisMode | Literal["germline", "prenatal"] = AnalysisMode.germline,
    action: CohortQcAction
    | Literal["exclude", "warn", "fail"] = CohortQcAction.exclude,
    min_sex_group_size: int = 5,
    sex_cutoff: float | None = None,
    explicit_sexes: Sequence[SexLabel | None] | None = None,
    cohort_gc: NDArray[np.float64] | None = None,
    thresholds: CohortQcThresholds | None = None,
    max_batch_memory_mb: int = 256,
    scratch_dir: Path | None = None,
) -> CohortScreeningResult:
    """Screen control samples for depth, autosomal, sex, and dispersion anomalies."""
    resolved_action = CohortQcAction(action)
    thr, min_auto_dev, auto_z_thr = resolve_cohort_qc_thresholds(mode, thresholds)
    n_bins, n_samples = cohort.counts.shape
    usable_arr = np.asarray(usable, dtype=np.bool_)
    if n_samples > 0 and n_bins > 0 and usable_arr.shape != (n_bins,):
        raise InvalidInputError("usable length must match cohort bin count")

    c_arr = np.asarray(cohort.contigs, dtype=str)
    if n_samples > 0 and n_bins > 0 and autosomes:
        auto_raw = np.isin(c_arr, autosomes)
        auto_usable = (
            auto_raw & usable_arr if np.any(auto_raw & usable_arr) else auto_raw
        )
        auto_idx = np.flatnonzero(auto_usable)
    else:
        auto_idx = np.empty(0, dtype=np.intp)

    if auto_idx.size == 0:
        empty_mask = np.zeros(n_samples, dtype=np.bool_)
        return CohortScreeningResult(
            action=resolved_action,
            input_sample_count=n_samples,
            retained_sample_count=n_samples,
            flagged_mask=empty_mask,
            excluded_mask=empty_mask.copy(),
            flagged_samples=(),
            reason_counts={},
        )

    uniq_c, first_idx, inv = np.unique(
        c_arr[auto_idx], return_index=True, return_inverse=True
    )
    order = np.argsort(first_idx)
    auto_contig_names = tuple(str(uniq_c[int(k)]) for k in order)
    inv_order = np.empty_like(order)
    inv_order[order] = np.arange(order.size)
    auto_contig_codes = inv_order[inv].astype(np.intp, copy=False)
    n_auto_contigs = len(auto_contig_names)
    exposure_all = compute_bin_exposure(
        cohort.starts, cohort.ends, cohort.bin_size
    ).astype(np.float64)
    exposure_auto = exposure_all[auto_idx]
    auto_exp_total = float(np.sum(exposure_auto))
    gc_auto = (
        np.asarray(cohort_gc[auto_idx], dtype=np.float64)
        if cohort_gc is not None
        else None
    )
    gc_strata = (
        _build_gc_strata(gc_auto)
        if (gc_auto is not None and n_auto_contigs >= 2)
        else None
    )

    contig_sums, auto_totals, gc_summary = _accumulate_autosomal_summaries(
        cohort.counts,
        auto_idx,
        auto_contig_codes,
        n_auto_contigs,
        exposure_auto,
        gc_auto,
        gc_strata,
        max_batch_memory_mb=max_batch_memory_mb,
    )

    # Check 1: cohort-relative low depth and empty autosomal contigs
    pos = auto_totals > 0.0
    med_total = float(np.median(auto_totals[pos])) if np.any(pos) else 0.0
    rel_depth = auto_totals / max(med_total, 1.0)
    low_depth_mask = (~pos) | (rel_depth < thr.min_relative_depth)
    base_mask = ~low_depth_mask
    n_base = int(np.count_nonzero(base_mask))

    empty_contigs_per_sample: list[list[str]] = [[] for _ in range(n_samples)]
    median_ref = base_mask if n_base > 0 else np.ones(n_samples, dtype=np.bool_)
    contig_med_reads = np.median(contig_sums[:, median_ref], axis=1)
    for c_code, c_name in enumerate(auto_contig_names):
        if float(contig_med_reads[c_code]) >= thr.min_contig_median_reads:
            for j in np.flatnonzero(contig_sums[c_code] <= 0.0):
                empty_contigs_per_sample[int(j)].append(c_name)

    # Check 2: LOCO GC-detrended whole-chromosome autosomal imbalance
    abnormal_contigs_per_sample: list[dict[str, dict[str, float]]] = [
        {} for _ in range(n_samples)
    ]
    gc_model: tuple[NDArray[np.intp], NDArray[np.float64]] | None = None
    contig_has_baseline = (
        contig_med_reads > 0.0
        if n_base > 0
        else np.zeros(n_auto_contigs, dtype=np.bool_)
    )
    if (
        int(np.count_nonzero(contig_has_baseline)) >= 2
        and n_base >= _MIN_BASELINE_SAMPLES
    ):
        rel_ratios, valid_c, gc_model = _compute_autosomal_rel_ratios(
            contig_sums, contig_has_baseline, base_mask, gc_summary
        )
        for c_code, c_name in enumerate(auto_contig_names):
            if not bool(valid_c[c_code]):
                continue
            c_rel = rel_ratios[c_code]
            sigma_c = max(float(mad_scale(c_rel[base_mask])), 1e-4)
            z_c = (c_rel - 1.0) / sigma_c
            abn = (
                base_mask
                & (np.abs(c_rel - 1.0) >= min_auto_dev)
                & (np.abs(z_c) >= auto_z_thr)
            )
            for j in np.flatnonzero(abn):
                abnormal_contigs_per_sample[int(j)][c_name] = {
                    "ratio": round(float(c_rel[j]), 4),
                    "z_mad": round(float(z_c[j]), 2),
                }

    # Check 3: unified sex-chromosome anomaly quarantine
    sex_flagged = _screen_sex_anomalies(
        cohort,
        c_arr,
        usable_arr,
        exposure_all,
        auto_totals,
        auto_exp_total,
        base_mask,
        mode=mode,
        sex_contigs=sex_contigs,
        signal_contig=signal_contig,
        min_sex_group_size=min_sex_group_size,
        sex_cutoff=sex_cutoff,
        explicit_sexes=explicit_sexes,
        thresholds=thr,
        max_batch_memory_mb=max_batch_memory_mb,
        scratch_dir=scratch_dir,
    )

    # Check 4: streaming per-sample adjacent-bin dispersion outlier
    sample_mad, disp_ok = _compute_sample_dispersions(
        cohort.counts,
        auto_idx,
        auto_contig_codes,
        cohort.starts,
        cohort.ends,
        rel_depth,
        base_mask,
        gc_model=gc_model,
        max_batch_memory_mb=max_batch_memory_mb,
    )
    disp_flagged = np.zeros(n_samples, dtype=np.bool_)
    disp_ratio_arr = np.full(n_samples, np.nan, dtype=np.float64)
    disp_z_arr = np.full(n_samples, np.nan, dtype=np.float64)
    if disp_ok:
        valid_mads = sample_mad[base_mask]
        med_mad = float(np.median(valid_mads))
        sigma_mad = max(float(mad_scale(valid_mads)), 1e-4)
        disp_ratio_arr = sample_mad / max(med_mad, 1e-6)
        disp_z_arr = (sample_mad - med_mad) / sigma_mad
        disp_flagged = (
            base_mask
            & np.isfinite(sample_mad)
            & (sample_mad >= thr.dispersion_min_mad)
            & (disp_ratio_arr >= thr.dispersion_min_ratio)
            & (disp_z_arr >= thr.dispersion_z_threshold)
        )

    return _assemble_screening_result(
        action=resolved_action,
        paths=cohort.paths,
        n_samples=n_samples,
        rel_depth=rel_depth,
        low_depth_mask=low_depth_mask,
        empty_contigs_per_sample=empty_contigs_per_sample,
        abnormal_contigs_per_sample=abnormal_contigs_per_sample,
        sex_flagged=sex_flagged,
        disp_flagged=disp_flagged,
        sample_mad=sample_mad,
        disp_ratio_arr=disp_ratio_arr,
        disp_z_arr=disp_z_arr,
    )
