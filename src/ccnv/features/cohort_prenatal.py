"""Prenatal Fisher fragment-band weighting and within-sample DM cohort calibration."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal, overload

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from numpy.typing import NDArray

from ccnv._core import FRAG_BAND_EDGES
from ccnv.features.binning import build_coordinate_grid
from ccnv.features.covariates import table_col_np
from ccnv.features.normalization import shrink_kish_kappa
from ccnv.features.rebinning import _coarsen_moment_channels, _nested_reduceat_indices
from ccnv.models import (
    NUM_FRAG_BANDS,
    NUM_MOTIF_GROUPS,
    ReferenceError,
    SampleBuffers,
    SampleMetadata,
    SamplesheetEntry,
    SchemaError,
    close_memmap,
    fixed_size_list_to_numpy,
    is_autosome_name,
    normalize_chr,
)
from ccnv.stats import (
    compute_band_weighted_sums,
    estimate_dm_concentration_mom,
    fit_autosomal_motif_densities_8,
    partition_contiguous_superblocks,
)

if TYPE_CHECKING:
    from ccnv.features.cohort import Cohort

_FRAG_BAND_MIDPOINTS: Final[NDArray[np.float64]] = 0.5 * (
    np.asarray(FRAG_BAND_EDGES[:-1], dtype=np.float64)
    + np.asarray(FRAG_BAND_EDGES[1:], dtype=np.float64)
    - 1.0
)
_DM_BLOCK_BP: Final[int] = 10_000_000
_DM_MAX_GAP_BP: Final[int] = 2_000_000
_DEFAULT_ALPHA_DM: Final[float] = 10_000.0
_NON_AUTOSOME_FALLBACK: Final[frozenset[str]] = frozenset(("X", "Y", "M", "MT"))

__all__ = [
    "PrenatalDmCalibration",
    "build_fisher_weighted_cohort",
    "calibrate_prenatal_dm_from_samples",
    "stream_single_end_motif_blocks",
]

type _FisherMoments = tuple[
    NDArray[np.float32],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]


@dataclass(frozen=True, slots=True)
class PrenatalDmCalibration:
    """Control-cohort within-sample Dirichlet-Multinomial dispersion and 8-motif densities."""

    alpha_dm_frag: float = _DEFAULT_ALPHA_DM
    alpha_dm_motif: float = _DEFAULT_ALPHA_DM
    p_fetal_motif_8: tuple[float, ...] | None = None
    p_maternal_motif_8: tuple[float, ...] | None = None


@dataclass(frozen=True, slots=True)
class _DmBlockPlan:
    """Precomputed 10 Mb autosomal super-block indices for within-sample DM calibration."""

    u_idx: NDArray[np.int64]
    b_starts: NDArray[np.int64]


@dataclass(frozen=True, slots=True)
class _SampleDmSummary:
    """Compact per-sample 10 Mb block sums and autosomal marginals for DM MoM and motif regression."""

    frag_blocks: NDArray[np.float64] | None = None
    frag_marginal: NDArray[np.float64] | None = None
    motif_blocks: NDArray[np.float64] | None = None
    motif_marginal: NDArray[np.float64] | None = None
    motif_total_8: NDArray[np.float64] | None = None


def _build_dm_block_plan(
    contigs: Sequence[str],
    starts: NDArray[np.int64],
    ends: NDArray[np.int64],
    bin_size: int,
    usable_mask: NDArray[np.bool_] | None,
) -> _DmBlockPlan:
    n_bins = len(contigs)
    empty = np.empty(0, dtype=np.int64)
    if n_bins == 0:
        return _DmBlockPlan(u_idx=empty, b_starts=empty)

    is_auto = np.array([is_autosome_name(str(c)) for c in contigs], dtype=np.bool_)
    if not np.any(is_auto):
        is_auto = np.array(
            [
                normalize_chr(str(c)).upper() not in _NON_AUTOSOME_FALLBACK
                for c in contigs
            ],
            dtype=np.bool_,
        )
    if usable_mask is not None:
        u_arr = np.asarray(usable_mask, dtype=np.bool_)
        if u_arr.shape != (n_bins,):
            raise ReferenceError(
                f"usable_mask length {u_arr.size} does not match cohort bins ({n_bins})"
            )
        auto_usable = is_auto & u_arr
    else:
        auto_usable = is_auto

    u_idx = np.flatnonzero(auto_usable).astype(np.int64, copy=False)
    if u_idx.size == 0:
        return _DmBlockPlan(u_idx=empty, b_starts=empty)

    _, c_inv = np.unique(
        np.asarray([contigs[int(i)] for i in u_idx], dtype=object),
        return_inverse=True,
    )
    b_starts, _ = partition_contiguous_superblocks(
        c_inv.astype(np.int64),
        bin_size=bin_size,
        block_bp=_DM_BLOCK_BP,
        min_blocks=2,
        starts=starts[u_idx],
        ends=ends[u_idx],
        max_gap_bp=_DM_MAX_GAP_BP,
    )
    return _DmBlockPlan(u_idx=u_idx, b_starts=b_starts)


def _summarize_sample_dm(
    frag_bands: NDArray[np.uint32] | NDArray[np.uint64] | None,
    motif_groups: NDArray[np.uint32] | NDArray[np.uint64] | None,
    plan: _DmBlockPlan,
) -> _SampleDmSummary:
    if plan.u_idx.size == 0:
        return _SampleDmSummary()

    frag_blocks: NDArray[np.float64] | None = None
    frag_marginal: NDArray[np.float64] | None = None
    if frag_bands is not None and plan.b_starts.size > 0:
        fb_u = np.asarray(frag_bands[plan.u_idx], dtype=np.float64)
        fb_blk = np.add.reduceat(fb_u, plan.b_starts, axis=0)
        fb_tot = np.sum(fb_blk, axis=0)
        fb_sum = float(np.sum(fb_tot))
        if fb_sum > 0.0:
            frag_blocks = fb_blk
            frag_marginal = fb_tot / fb_sum

    motif_blocks: NDArray[np.float64] | None = None
    motif_marginal: NDArray[np.float64] | None = None
    motif_total_8: NDArray[np.float64] | None = None
    if motif_groups is not None:
        mg_u = np.asarray(motif_groups[plan.u_idx], dtype=np.float64)
        if plan.b_starts.size > 0:
            mg_blk = np.add.reduceat(mg_u, plan.b_starts, axis=0)
            mg_tot = np.sum(mg_blk, axis=0)
        else:
            mg_blk = None
            mg_tot = np.sum(mg_u, axis=0)
        mg_sum = float(np.sum(mg_tot))
        if mg_sum > 0.0:
            motif_total_8 = mg_tot
            if mg_blk is not None:
                motif_blocks = mg_blk
                motif_marginal = mg_tot / mg_sum

    return _SampleDmSummary(
        frag_blocks=frag_blocks,
        frag_marginal=frag_marginal,
        motif_blocks=motif_blocks,
        motif_marginal=motif_marginal,
        motif_total_8=motif_total_8,
    )


def _finalize_dm_calibration(
    summaries: Sequence[_SampleDmSummary],
    ff_targets: NDArray[np.float64] | None,
) -> PrenatalDmCalibration:
    n_samples = len(summaries)
    if n_samples == 0:
        return PrenatalDmCalibration()

    ff_arr: NDArray[np.float64] | None = None
    if ff_targets is not None:
        ff_arr = np.asarray(ff_targets, dtype=np.float64).ravel()
        if ff_arr.size != n_samples:
            raise ReferenceError(
                f"ff_targets length {ff_arr.size} does not match sample count ({n_samples})"
            )

    frag_blocks = [
        s.frag_blocks
        for s in summaries
        if s.frag_blocks is not None and s.frag_marginal is not None
    ]
    frag_marginals = [
        s.frag_marginal
        for s in summaries
        if s.frag_blocks is not None and s.frag_marginal is not None
    ]
    alpha_frag = (
        estimate_dm_concentration_mom(frag_blocks, frag_marginals)
        if frag_blocks
        else _DEFAULT_ALPHA_DM
    )

    motif_blocks = [
        s.motif_blocks
        for s in summaries
        if s.motif_blocks is not None and s.motif_marginal is not None
    ]
    motif_marginals = [
        s.motif_marginal
        for s in summaries
        if s.motif_blocks is not None and s.motif_marginal is not None
    ]
    alpha_motif = (
        estimate_dm_concentration_mom(motif_blocks, motif_marginals)
        if motif_blocks
        else _DEFAULT_ALPHA_DM
    )

    p_fetal_8: tuple[float, ...] | None = None
    p_maternal_8: tuple[float, ...] | None = None
    if ff_arr is not None and any(s.motif_total_8 is not None for s in summaries):
        motif_mat = np.zeros((n_samples, NUM_MOTIF_GROUPS), dtype=np.float64)
        for idx, summary in enumerate(summaries):
            if summary.motif_total_8 is not None:
                motif_mat[idx] = summary.motif_total_8
        pf_8, pm_8 = fit_autosomal_motif_densities_8(motif_mat, ff_arr)
        if pf_8 is not None and pm_8 is not None:
            p_fetal_8 = tuple(float(x) for x in pf_8)
            p_maternal_8 = tuple(float(x) for x in pm_8)

    return PrenatalDmCalibration(
        alpha_dm_frag=float(alpha_frag),
        alpha_dm_motif=float(alpha_motif),
        p_fetal_motif_8=p_fetal_8,
        p_maternal_motif_8=p_maternal_8,
    )


def _coarsen_dm_channels(
    meta: SampleMetadata,
    frag_bands: NDArray[np.uint32] | None,
    motif_groups: NDArray[np.uint32] | None,
    target_bin_size: int,
) -> tuple[
    NDArray[np.uint32] | NDArray[np.uint64] | None,
    NDArray[np.uint32] | NDArray[np.uint64] | None,
]:
    if meta.bin_size == target_bin_size:
        return frag_bands, motif_groups
    if target_bin_size > meta.bin_size and target_bin_size % meta.bin_size == 0:
        r_idx = _nested_reduceat_indices(meta, target_bin_size // meta.bin_size)
        dst_bands = (
            np.add.reduceat(frag_bands.astype(np.uint64, copy=False), r_idx, axis=0)
            if frag_bands is not None
            else None
        )
        dst_motifs = (
            np.add.reduceat(motif_groups.astype(np.uint64, copy=False), r_idx, axis=0)
            if motif_groups is not None
            else None
        )
        return dst_bands, dst_motifs
    return None, None


def _weighted_channel_moments(
    raw_cnt: NDArray[np.uint32] | NDArray[np.uint64] | NDArray[np.float64],
    paired_arr: NDArray[np.uint32] | NDArray[np.uint64] | NDArray[np.float64],
    ep_arr: NDArray[np.uint32] | NDArray[np.uint64] | NDArray[np.float64],
    bands_arr: NDArray[np.uint32] | NDArray[np.uint64] | None,
    w_24: NDArray[np.float64],
    w_sq_24: NDArray[np.float64],
    w_mid_24: NDArray[np.float64],
    *,
    frag_len_sum: NDArray[np.uint64] | NDArray[np.float64] | None = None,
) -> _FisherMoments:
    n_rows = int(raw_cnt.shape[0])
    zeros = np.zeros(n_rows, dtype=np.float64)
    if n_rows == 0 or bands_arr is None or not np.any(paired_arr > 0):
        w_counts = np.asarray(raw_cnt, dtype=np.float64)
        w_flen = (
            zeros
            if frag_len_sum is None
            else np.asarray(frag_len_sum, dtype=np.float64)
        )
        return (
            w_counts.astype(np.float32),
            np.asarray(paired_arr, dtype=np.float64),
            w_flen,
            np.asarray(ep_arr, dtype=np.float64),
            zeros,
            zeros,
        )
    bands_f64 = np.asarray(bands_arr, dtype=np.float64)
    raw_f64 = np.asarray(raw_cnt, dtype=np.float64)
    w_counts, w_paired, w_tot_bin, w_sq_bin = compute_band_weighted_sums(
        raw_f64, paired_arr, bands_f64, w_24, w_sq_24
    )
    w_flen = bands_f64 @ w_mid_24
    ep_scale = np.where(raw_f64 > 0.0, w_counts / np.maximum(raw_f64, 1.0), 1.0)
    w_ep = np.asarray(ep_arr, dtype=np.float64) * ep_scale
    return (
        w_counts.astype(np.float32),
        w_paired,
        w_flen,
        w_ep,
        w_tot_bin,
        w_sq_bin,
    )


def _weighted_sample_with_dm(
    bufs: SampleBuffers,
    target_bin_size: int,
    w_24: NDArray[np.float64],
    w_sq_24: NDArray[np.float64],
    w_mid_24: NDArray[np.float64],
    dm_plan: _DmBlockPlan | None,
) -> tuple[_FisherMoments, _SampleDmSummary | None]:
    if bufs.meta.bin_size == target_bin_size:
        cnt, paired, flen, ep, bands, motifs = (
            bufs.count,
            bufs.paired_count,
            bufs.frag_len_sum,
            bufs.endpoint_count,
            bufs.frag_bands,
            bufs.motif_groups,
        )
    else:
        cnt, paired, flen, ep, bands, _, motifs = _coarsen_moment_channels(
            bufs.meta,
            bufs.count,
            bufs.paired_count,
            bufs.frag_len_sum,
            bufs.endpoint_count,
            bufs.frag_bands,
            target_bin_size,
            motif_groups=bufs.motif_groups if dm_plan is not None else None,
        )
    moments = _weighted_channel_moments(
        cnt, paired, ep, bands, w_24, w_sq_24, w_mid_24, frag_len_sum=flen
    )
    dm_summary = (
        _summarize_sample_dm(bands, motifs, dm_plan) if dm_plan is not None else None
    )
    return moments, dm_summary


def _weighted_sample_summary(
    bufs: SampleBuffers,
    target_bin_size: int,
    w_24: NDArray[np.float64],
    w_sq_24: NDArray[np.float64],
    w_mid_24: NDArray[np.float64],
) -> _FisherMoments:
    return _weighted_sample_with_dm(
        bufs, target_bin_size, w_24, w_sq_24, w_mid_24, None
    )[0]


def _read_pruned_fisher_with_dm(
    path: Path,
    target_bin_size: int,
    expected_bins: int,
    cohort_contig_lengths: Mapping[str, int],
    w_24: NDArray[np.float64],
    w_sq_24: NDArray[np.float64],
    w_mid_24: NDArray[np.float64],
    dm_plan: _DmBlockPlan | None,
) -> tuple[_FisherMoments, _SampleDmSummary | None]:
    cols = [
        "count",
        "paired_count",
        "frag_len_sum",
        "endpoint_count",
        "frag_bands",
    ]
    if dm_plan is not None:
        cols.append("motif_groups")
    try:
        tbl = pq.read_table(path, columns=cols)
        meta = SampleMetadata.from_table(tbl)
        if tbl.num_rows != meta.expected_num_bins:
            raise SchemaError(
                f"sample row count {tbl.num_rows} does not match expected {meta.expected_num_bins}"
            )
    except (FileNotFoundError, OSError, pa.ArrowInvalid, pa.ArrowException) as err:
        raise ReferenceError(f"{path}: cannot read sample Parquet ({err})") from err
    except SchemaError as err:
        raise ReferenceError(f"{path}: {err}") from err

    if meta.contig_lengths != cohort_contig_lengths:
        raise ReferenceError(f"{path}: contig_lengths do not match the cohort")

    raw_cnt: NDArray[np.uint32] | NDArray[np.float64] = (
        table_col_np(tbl, "count", np.uint32)
        if tbl.schema.field("count").type == pa.uint32()
        else table_col_np(tbl, "count", np.float64)
    )
    paired_u32 = table_col_np(tbl, "paired_count", np.uint32)
    flen_u64 = table_col_np(tbl, "frag_len_sum", np.uint64)
    ep_u32 = table_col_np(tbl, "endpoint_count", np.uint32)
    raw_bands = tbl.column("frag_bands")
    bands_u32 = (
        None
        if raw_bands.null_count == tbl.num_rows
        else fixed_size_list_to_numpy(raw_bands, NUM_FRAG_BANDS, np.uint32)
    )
    motifs_u32: NDArray[np.uint32] | None = None
    if dm_plan is not None:
        raw_motifs = tbl.column("motif_groups")
        if raw_motifs.null_count < tbl.num_rows:
            motifs_u32 = fixed_size_list_to_numpy(
                raw_motifs, NUM_MOTIF_GROUPS, np.uint32
            )

    if meta.bin_size == target_bin_size:
        cnt, paired, flen, ep, bands, motifs = (
            raw_cnt,
            paired_u32,
            flen_u64,
            ep_u32,
            bands_u32,
            motifs_u32,
        )
    else:
        cnt, paired, flen, ep, bands, _, motifs = _coarsen_moment_channels(
            meta,
            raw_cnt,
            paired_u32,
            flen_u64,
            ep_u32,
            bands_u32,
            target_bin_size,
            motif_groups=motifs_u32,
        )
    if int(cnt.shape[0]) != expected_bins:
        raise ReferenceError(f"{path}: bin coordinates do not match the cohort")
    moments = _weighted_channel_moments(
        cnt, paired, ep, bands, w_24, w_sq_24, w_mid_24, frag_len_sum=flen
    )
    dm_summary = (
        _summarize_sample_dm(bands, motifs, dm_plan) if dm_plan is not None else None
    )
    return moments, dm_summary


def _read_pruned_fisher_summary(
    path: Path,
    target_bin_size: int,
    expected_bins: int,
    cohort_contig_lengths: Mapping[str, int],
    w_24: NDArray[np.float64],
    w_sq_24: NDArray[np.float64],
    w_mid_24: NDArray[np.float64],
) -> _FisherMoments:
    return _read_pruned_fisher_with_dm(
        path,
        target_bin_size,
        expected_bins,
        cohort_contig_lengths,
        w_24,
        w_sq_24,
        w_mid_24,
        None,
    )[0]


@overload
def build_fisher_weighted_cohort(
    cohort: Cohort,
    band_weights_24: Sequence[float] | NDArray[np.floating] | None,
    *,
    max_batch_memory_mb: int = 256,
    threads: int = 1,
    scratch_dir: Path | None = None,
    ff_targets: NDArray[np.float64] | None = None,
    usable_mask: NDArray[np.bool_] | None = None,
    return_dm_calibration: Literal[False] = False,
) -> Cohort: ...


@overload
def build_fisher_weighted_cohort(
    cohort: Cohort,
    band_weights_24: Sequence[float] | NDArray[np.floating] | None,
    *,
    max_batch_memory_mb: int = 256,
    threads: int = 1,
    scratch_dir: Path | None = None,
    ff_targets: NDArray[np.float64] | None = None,
    usable_mask: NDArray[np.bool_] | None = None,
    return_dm_calibration: Literal[True],
) -> tuple[Cohort, PrenatalDmCalibration]: ...


def build_fisher_weighted_cohort(
    cohort: Cohort,
    band_weights_24: Sequence[float] | NDArray[np.floating] | None,
    *,
    max_batch_memory_mb: int = 256,
    threads: int = 1,
    scratch_dir: Path | None = None,
    ff_targets: NDArray[np.float64] | None = None,
    usable_mask: NDArray[np.bool_] | None = None,
    return_dm_calibration: bool = False,
) -> Cohort | tuple[Cohort, PrenatalDmCalibration]:
    """Return a Fisher-weighted Cohort and optional control-cohort DM calibration."""
    from ccnv.features.cohort import _finalize_frag_covariates, alloc_cohort_counts

    if band_weights_24 is None:
        return (cohort, PrenatalDmCalibration()) if return_dm_calibration else cohort
    w_24 = np.asarray(band_weights_24, dtype=np.float64)
    if (
        w_24.ndim != 1
        or w_24.size != NUM_FRAG_BANDS
        or not np.all(np.isfinite(w_24) & (w_24 >= 0.0))
    ):
        raise ReferenceError(
            f"band_weights_24 must contain {NUM_FRAG_BANDS} finite non-negative weights"
        )

    n_bins, n_samples = cohort.counts.shape
    if n_bins == 0 or n_samples == 0:
        return (cohort, PrenatalDmCalibration()) if return_dm_calibration else cohort

    if return_dm_calibration and ff_targets is not None:
        ff_check = np.asarray(ff_targets, dtype=np.float64).ravel()
        if ff_check.size != n_samples:
            raise ReferenceError(
                f"ff_targets length {ff_check.size} does not match sample count ({n_samples})"
            )

    has_inmem = len(cohort.in_memory_tables) == n_samples
    has_paths = len(cohort.paths) == n_samples and all(
        p.is_file() for p in cohort.paths
    )
    if not has_inmem and not has_paths:
        raise ReferenceError(
            "cannot apply Fisher fragment weighting: cohort lacks in-memory sample buffers and readable sample paths"
        )

    dm_plan = (
        _build_dm_block_plan(
            cohort.contigs, cohort.starts, cohort.ends, cohort.bin_size, usable_mask
        )
        if return_dm_calibration
        else None
    )
    w_sq_24 = np.square(w_24)
    w_mid_24 = w_24 * _FRAG_BAND_MIDPOINTS
    weighted = alloc_cohort_counts(
        n_bins, n_samples, max_batch_memory_mb, scratch_dir=scratch_dir
    )
    try:
        sum_count = np.zeros(n_bins, dtype=np.float64)
        sum_paired = np.zeros(n_bins, dtype=np.float64)
        sum_flen = np.zeros(n_bins, dtype=np.float64)
        sum_ep = np.zeros(n_bins, dtype=np.float64)
        sum_w_tot = np.zeros(n_bins, dtype=np.float64)
        sum_w_sq = np.zeros(n_bins, dtype=np.float64)
        dm_summaries: list[_SampleDmSummary] = (
            [_SampleDmSummary()] * n_samples if return_dm_calibration else []
        )

        def _accumulate(
            idx: int,
            moments: _FisherMoments,
            dm_summary: _SampleDmSummary | None,
        ) -> None:
            nonlocal sum_count, sum_paired, sum_flen, sum_ep, sum_w_tot, sum_w_sq
            col, w_p, w_fl, w_e, w_tot_b, w_sq_b = moments
            weighted[:, idx] = col
            sum_count += col
            sum_paired += w_p
            sum_flen += w_fl
            sum_ep += w_e
            sum_w_tot += w_tot_b
            sum_w_sq += w_sq_b
            if return_dm_calibration and dm_summary is not None:
                dm_summaries[idx] = dm_summary

        if has_inmem:
            for idx, bufs in enumerate(cohort.in_memory_tables):
                moments, dm_s = _weighted_sample_with_dm(
                    bufs, cohort.bin_size, w_24, w_sq_24, w_mid_24, dm_plan
                )
                _accumulate(idx, moments, dm_s)
        else:

            def _load_col(
                idx: int,
            ) -> tuple[int, _FisherMoments, _SampleDmSummary | None]:
                moments, dm_s = _read_pruned_fisher_with_dm(
                    cohort.paths[idx],
                    cohort.bin_size,
                    n_bins,
                    cohort.contig_lengths,
                    w_24,
                    w_sq_24,
                    w_mid_24,
                    dm_plan,
                )
                return idx, moments, dm_s

            workers = max(1, min(threads, n_samples))
            if workers == 1:
                for idx in range(n_samples):
                    _accumulate(*_load_col(idx))
            else:
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    for loaded_idx, moments, dm_s in pool.map(
                        _load_col, range(n_samples)
                    ):
                        _accumulate(loaded_idx, moments, dm_s)

        has_frag_covs = (
            (cohort.ref_frag_len is not None)
            or (cohort.ref_ep_rate is not None)
            or bool(np.any(sum_paired > 0.0))
        )
        ref_frag_len, ref_ep_rate = _finalize_frag_covariates(
            sum_count, sum_paired, sum_flen, sum_ep, is_paired=has_frag_covs
        )
        has_paired = (sum_w_tot > 0.0) & (sum_paired > 0.0)
        raw_kappa = np.ones(n_bins, dtype=np.float64)
        raw_kappa[has_paired] = np.maximum(
            sum_w_sq[has_paired] / np.maximum(sum_w_tot[has_paired], 1e-12),
            1e-6,
        )
        shrunk_kappa = shrink_kish_kappa(sum_w_tot, raw_kappa, eligible_mask=has_paired)
        ref_kappa = np.where(has_paired, shrunk_kappa, 1.0).astype(np.float32)
        out_cohort = replace(
            cohort,
            counts=weighted,
            ref_frag_len=ref_frag_len,
            ref_ep_rate=ref_ep_rate,
            ref_kappa_frag=ref_kappa,
            ref_mean_mapq=cohort.ref_mean_mapq,
        )
        if return_dm_calibration:
            return out_cohort, _finalize_dm_calibration(dm_summaries, ff_targets)
        return out_cohort
    except BaseException:
        close_memmap(weighted)
        raise


def _read_dm_summary_from_path(
    path: Path,
    target_bin_size: int,
    expected_bins: int,
    target_lengths: Mapping[str, int],
    plan: _DmBlockPlan,
) -> _SampleDmSummary:
    try:
        tbl = pq.read_table(path, columns=["frag_bands", "motif_groups"])
        meta = SampleMetadata.from_table(tbl)
        if tbl.num_rows != meta.expected_num_bins:
            raise SchemaError(
                f"sample row count {tbl.num_rows} does not match expected {meta.expected_num_bins}"
            )
    except (FileNotFoundError, OSError, pa.ArrowInvalid, pa.ArrowException) as err:
        raise ReferenceError(f"{path}: cannot read sample Parquet ({err})") from err
    except SchemaError as err:
        raise ReferenceError(f"{path}: {err}") from err

    if meta.contig_lengths != target_lengths:
        raise ReferenceError(f"{path}: contig_lengths do not match the cohort")

    raw_bands = tbl.column("frag_bands")
    bands_u32 = (
        None
        if raw_bands.null_count == tbl.num_rows
        else fixed_size_list_to_numpy(raw_bands, NUM_FRAG_BANDS, np.uint32)
    )
    raw_motifs = tbl.column("motif_groups")
    motifs_u32 = (
        None
        if raw_motifs.null_count == tbl.num_rows
        else fixed_size_list_to_numpy(raw_motifs, NUM_MOTIF_GROUPS, np.uint32)
    )
    bands, motifs = _coarsen_dm_channels(meta, bands_u32, motifs_u32, target_bin_size)
    if (bands is not None and int(bands.shape[0]) != expected_bins) or (
        motifs is not None and int(motifs.shape[0]) != expected_bins
    ):
        raise ReferenceError(f"{path}: bin coordinates do not match the cohort")
    return _summarize_sample_dm(bands, motifs, plan)


def stream_single_end_motif_blocks(
    entries: Sequence[SamplesheetEntry | Path],
    *,
    contig_order: Sequence[str],
    contig_lengths: Mapping[str, int],
    target_bin_size: int,
    usable_mask: NDArray[np.bool_] | None = None,
    ff_targets: NDArray[np.float64] | None = None,
    threads: int = 1,
) -> PrenatalDmCalibration:
    """Stream per-sample 10 Mb motif and optional fragment-band blocks from disk for DM calibration."""
    if not entries or not contig_order:
        return PrenatalDmCalibration()
    ordered_lengths = {str(c): int(contig_lengths[c]) for c in contig_order}
    contigs, starts, ends, target_lengths = build_coordinate_grid(
        ordered_lengths, target_bin_size
    )
    expected_bins = int(starts.size)
    if expected_bins == 0:
        return PrenatalDmCalibration()
    if ff_targets is not None:
        ff_check = np.asarray(ff_targets, dtype=np.float64).ravel()
        if ff_check.size != len(entries):
            raise ReferenceError(
                f"ff_targets length {ff_check.size} does not match sample count ({len(entries)})"
            )

    plan = _build_dm_block_plan(contigs, starts, ends, target_bin_size, usable_mask)
    if plan.u_idx.size == 0:
        return PrenatalDmCalibration()

    paths = [
        e.filepath if isinstance(e, SamplesheetEntry) else Path(e) for e in entries
    ]

    def _load(path: Path) -> _SampleDmSummary:
        return _read_dm_summary_from_path(
            path, target_bin_size, expected_bins, target_lengths, plan
        )

    workers = max(1, min(threads, len(paths)))
    if workers == 1:
        summaries = [_load(p) for p in paths]
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            summaries = list(pool.map(_load, paths))
    return _finalize_dm_calibration(summaries, ff_targets)


def calibrate_prenatal_dm_from_samples(
    samples: Sequence[SampleBuffers],
    *,
    contig_order: Sequence[str],
    contig_lengths: Mapping[str, int],
    target_bin_size: int,
    usable_mask: NDArray[np.bool_] | None = None,
    ff_targets: NDArray[np.float64] | None = None,
) -> PrenatalDmCalibration:
    """Calibrate within-sample 10 Mb DM dispersion and 8-motif densities from in-memory samples."""
    if not samples or not contig_order:
        return PrenatalDmCalibration()
    ordered_lengths = {str(c): int(contig_lengths[c]) for c in contig_order}
    contigs, starts, ends, _ = build_coordinate_grid(ordered_lengths, target_bin_size)
    expected_bins = int(starts.size)
    if expected_bins == 0:
        return PrenatalDmCalibration()
    if ff_targets is not None:
        ff_check = np.asarray(ff_targets, dtype=np.float64).ravel()
        if ff_check.size != len(samples):
            raise ReferenceError(
                f"ff_targets length {ff_check.size} does not match sample count ({len(samples)})"
            )

    plan = _build_dm_block_plan(contigs, starts, ends, target_bin_size, usable_mask)
    if plan.u_idx.size == 0:
        return PrenatalDmCalibration()

    summaries: list[_SampleDmSummary] = []
    for raw_sample in samples:
        bufs = SampleBuffers.coerce(raw_sample)
        bands, motifs = _coarsen_dm_channels(
            bufs.meta, bufs.frag_bands, bufs.motif_groups, target_bin_size
        )
        if (bands is not None and int(bands.shape[0]) != expected_bins) or (
            motifs is not None and int(motifs.shape[0]) != expected_bins
        ):
            raise ReferenceError("sample bin coordinates do not match the cohort")
        summaries.append(_summarize_sample_dm(bands, motifs, plan))
    return _finalize_dm_calibration(summaries, ff_targets)
