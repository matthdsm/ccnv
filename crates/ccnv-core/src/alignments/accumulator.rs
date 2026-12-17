use std::ops::{Index, IndexMut};

use super::motif::NUM_MOTIF_GROUPS;
use crate::normalize_chr_name;

pub(super) const NUM_FRAG_BANDS: usize = 24;
pub(super) const HIST_LEN: usize = 571;
pub(super) const FRAG_MIN: i32 = 30;
pub(super) const FRAG_MAX: i32 = 600;
const TILE_TARGET_BP: usize = 50_000_000;

pub(super) struct LazyHist<const N: usize>(Option<Box<[u64; N]>>);

impl<const N: usize> Default for LazyHist<N> {
    #[inline]
    fn default() -> Self {
        Self(None)
    }
}

impl<const N: usize> LazyHist<N> {
    #[cfg(test)]
    pub(super) fn is_allocated(&self) -> bool {
        self.0.is_some()
    }

    #[inline]
    pub(super) fn merge_from(&mut self, other: &Self) {
        if let Some(src) = &other.0 {
            let dst = self.0.get_or_insert_with(|| Box::new([0u64; N]));
            for (d, &s) in dst.iter_mut().zip(src.iter()) {
                *d += s;
            }
        }
    }

    #[inline]
    pub(super) fn into_boxed(self) -> Box<[u64; N]> {
        self.0.unwrap_or_else(|| Box::new([0u64; N]))
    }
}

impl<const N: usize> Index<usize> for LazyHist<N> {
    type Output = u64;

    #[inline]
    fn index(&self, index: usize) -> &Self::Output {
        const ZERO: u64 = 0;
        match &self.0 {
            Some(arr) => &arr[index],
            None => {
                assert!(index < N, "histogram index {index} out of bounds for {N}");
                &ZERO
            }
        }
    }
}

impl<const N: usize> IndexMut<usize> for LazyHist<N> {
    #[inline]
    fn index_mut(&mut self, index: usize) -> &mut Self::Output {
        &mut self.0.get_or_insert_with(|| Box::new([0u64; N]))[index]
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum ContigRole {
    Autosomal,
    ChrX,
    ChrY,
    Other,
}

#[derive(Clone)]
pub(super) struct TargetContig {
    pub(super) header_ref_id: usize,
    pub(super) length: usize,
    pub(super) bin_offset: usize,
    pub(super) role: ContigRole,
}

#[derive(Clone, Copy)]
pub(super) struct FilterSpec {
    pub(super) min_mapq: u8,
    pub(super) require_proper_pair: bool,
    pub(super) exclude_duplicates: bool,
    pub(super) exclude_secondary: bool,
    pub(super) exclude_supplementary: bool,
    pub(super) exclude_unmapped: bool,
    pub(super) collect_bands: bool,
    pub(super) collect_motifs: bool,
    pub(super) se_fragment_length: usize,
}

#[derive(Default, Clone)]
pub(super) struct QcCounters {
    pub(super) reads_seen: u64,
    pub(super) reads_kept: u64,
    pub(super) mate_dedup_skipped: u64,
    pub(super) reads_filtered: u64,
    pub(super) autosomal_reads_kept: u64,
    pub(super) sex_reads_kept: u64,
    pub(super) filter_unmapped: u64,
    pub(super) filter_no_start: u64,
    pub(super) filter_secondary: u64,
    pub(super) filter_supplementary: u64,
    pub(super) filter_duplicate: u64,
    pub(super) filter_improper_pair: u64,
    pub(super) filter_mapq: u64,
}

impl QcCounters {
    pub(super) fn merge(&mut self, other: &Self) {
        self.reads_seen += other.reads_seen;
        self.reads_kept += other.reads_kept;
        self.mate_dedup_skipped += other.mate_dedup_skipped;
        self.reads_filtered += other.reads_filtered;
        self.autosomal_reads_kept += other.autosomal_reads_kept;
        self.sex_reads_kept += other.sex_reads_kept;
        self.filter_unmapped += other.filter_unmapped;
        self.filter_no_start += other.filter_no_start;
        self.filter_secondary += other.filter_secondary;
        self.filter_supplementary += other.filter_supplementary;
        self.filter_duplicate += other.filter_duplicate;
        self.filter_improper_pair += other.filter_improper_pair;
        self.filter_mapq += other.filter_mapq;
    }
}

pub(super) struct MidpointOverflow {
    pub(super) global_bin: usize,
    pub(super) paired_in_range: bool,
    pub(super) tlen: u64,
    pub(super) is_short: bool,
    pub(super) band_idx: u8,
    pub(super) gc_frac: f64,
    pub(super) mapq: u8,
}

#[derive(Clone, Copy)]
pub(super) struct TileSpec {
    pub(super) tile_idx: usize,
    pub(super) target_idx: usize,
    pub(super) tile_start: usize,
    pub(super) tile_end: usize,
    pub(super) local_bin_start: usize,
    pub(super) local_n_bins: usize,
}

pub(super) struct TileBinSlices<'a> {
    count: &'a mut [u32],
    paired_count: &'a mut [u32],
    frag_len_sum: &'a mut [u64],
    short_frag_count: &'a mut [u32],
    endpoint_count: &'a mut [u32],
    mapq_sum: &'a mut [u32],
    frag_gc_sum_f64: &'a mut [f64],
    frag_bands: &'a mut [u32],
    motif_groups: &'a mut [u32],
}

struct TileOverflowBatch {
    tile_idx: usize,
    midpoint_overflows: Vec<MidpointOverflow>,
    endpoint_overflows: Vec<usize>,
    motif_overflows: Vec<(usize, u8)>,
}

pub(super) struct TileScalarSummary {
    tile_idx: usize,
    midpoint_overflows: Vec<MidpointOverflow>,
    endpoint_overflows: Vec<usize>,
    motif_overflows: Vec<(usize, u8)>,
    hist_autosomal: LazyHist<HIST_LEN>,
    hist_chrx: LazyHist<HIST_LEN>,
    hist_chry: LazyHist<HIST_LEN>,
    motif_counts: LazyHist<256>,
    paired_end: bool,
    qc: QcCounters,
}

#[derive(Default)]
pub(super) struct WorkerSummary {
    hist_autosomal: LazyHist<HIST_LEN>,
    hist_chrx: LazyHist<HIST_LEN>,
    hist_chry: LazyHist<HIST_LEN>,
    motif_counts: LazyHist<256>,
    paired_end: bool,
    qc: QcCounters,
    overflows: Vec<TileOverflowBatch>,
}

impl WorkerSummary {
    pub(super) fn absorb(&mut self, tile: TileScalarSummary) {
        self.hist_autosomal.merge_from(&tile.hist_autosomal);
        self.hist_chrx.merge_from(&tile.hist_chrx);
        self.hist_chry.merge_from(&tile.hist_chry);
        self.motif_counts.merge_from(&tile.motif_counts);
        self.paired_end |= tile.paired_end;
        self.qc.merge(&tile.qc);
        if !tile.midpoint_overflows.is_empty()
            || !tile.endpoint_overflows.is_empty()
            || !tile.motif_overflows.is_empty()
        {
            self.overflows.push(TileOverflowBatch {
                tile_idx: tile.tile_idx,
                midpoint_overflows: tile.midpoint_overflows,
                endpoint_overflows: tile.endpoint_overflows,
                motif_overflows: tile.motif_overflows,
            });
        }
    }

    pub(super) fn merge(&mut self, mut other: Self) {
        self.hist_autosomal.merge_from(&other.hist_autosomal);
        self.hist_chrx.merge_from(&other.hist_chrx);
        self.hist_chry.merge_from(&other.hist_chry);
        self.motif_counts.merge_from(&other.motif_counts);
        self.paired_end |= other.paired_end;
        self.qc.merge(&other.qc);
        self.overflows.append(&mut other.overflows);
    }
}

pub(super) struct PreallocatedGenomeBins {
    count: Vec<u32>,
    paired_count: Vec<u32>,
    frag_len_sum: Vec<u64>,
    short_frag_count: Vec<u32>,
    endpoint_count: Vec<u32>,
    mapq_sum: Vec<u32>,
    frag_gc_sum_f64: Vec<f64>,
    frag_bands: Vec<u32>,
    motif_groups: Vec<u32>,
    collect_bands: bool,
    collect_motifs: bool,
}

fn checked_bin_alloc_sizes(
    n_bins: usize,
    collect_bands: bool,
    collect_motifs: bool,
) -> Result<(usize, usize), String> {
    let max_bytes = isize::MAX as usize;
    n_bins
        .checked_mul(std::mem::size_of::<f64>())
        .filter(|&bytes| bytes <= max_bytes)
        .ok_or_else(|| "bin buffer size overflow".to_owned())?;
    let bands_len = if collect_bands {
        let len = n_bins
            .checked_mul(NUM_FRAG_BANDS)
            .ok_or_else(|| "fragment band buffer size overflow".to_owned())?;
        len.checked_mul(std::mem::size_of::<u32>())
            .filter(|&bytes| bytes <= max_bytes)
            .ok_or_else(|| "fragment band buffer size overflow".to_owned())?;
        len
    } else {
        0
    };
    let motifs_len = if collect_motifs {
        let len = n_bins
            .checked_mul(NUM_MOTIF_GROUPS)
            .ok_or_else(|| "motif group buffer size overflow".to_owned())?;
        len.checked_mul(std::mem::size_of::<u32>())
            .filter(|&bytes| bytes <= max_bytes)
            .ok_or_else(|| "motif group buffer size overflow".to_owned())?;
        len
    } else {
        0
    };
    Ok((bands_len, motifs_len))
}

impl PreallocatedGenomeBins {
    pub(super) fn new(
        total_bins: usize,
        collect_bands: bool,
        collect_motifs: bool,
    ) -> Result<Self, String> {
        let (bands_len, motifs_len) =
            checked_bin_alloc_sizes(total_bins, collect_bands, collect_motifs)?;
        Ok(Self {
            count: vec![0u32; total_bins],
            paired_count: vec![0u32; total_bins],
            frag_len_sum: vec![0u64; total_bins],
            short_frag_count: vec![0u32; total_bins],
            endpoint_count: vec![0u32; total_bins],
            mapq_sum: vec![0u32; total_bins],
            frag_gc_sum_f64: vec![0.0f64; total_bins],
            frag_bands: if collect_bands {
                vec![0u32; bands_len]
            } else {
                Vec::new()
            },
            motif_groups: if collect_motifs {
                vec![0u32; motifs_len]
            } else {
                Vec::new()
            },
            collect_bands,
            collect_motifs,
        })
    }

    pub(super) fn split_lpt_jobs<'a>(
        &'a mut self,
        lpt_tiles: &[TileSpec],
    ) -> Vec<(TileSpec, TileBinSlices<'a>)> {
        let mut order: Vec<(usize, TileSpec)> = lpt_tiles.iter().copied().enumerate().collect();
        order.sort_by_key(|(_, t)| (t.local_bin_start, t.tile_idx));

        let mut rem_count = self.count.as_mut_slice();
        let mut rem_paired = self.paired_count.as_mut_slice();
        let mut rem_len_sum = self.frag_len_sum.as_mut_slice();
        let mut rem_short = self.short_frag_count.as_mut_slice();
        let mut rem_endpoint = self.endpoint_count.as_mut_slice();
        let mut rem_mapq = self.mapq_sum.as_mut_slice();
        let mut rem_gc = self.frag_gc_sum_f64.as_mut_slice();
        let mut rem_bands = self.frag_bands.as_mut_slice();
        let mut rem_motifs = self.motif_groups.as_mut_slice();
        let mut cursor = 0usize;

        let mut indexed_jobs: Vec<(usize, (TileSpec, TileBinSlices<'a>))> =
            Vec::with_capacity(order.len());
        for (lpt_pos, tile) in order {
            let skip = tile
                .local_bin_start
                .checked_sub(cursor)
                .expect("disjoint tiles");
            if skip > 0 {
                (_, rem_count) = rem_count.split_at_mut(skip);
                (_, rem_paired) = rem_paired.split_at_mut(skip);
                (_, rem_len_sum) = rem_len_sum.split_at_mut(skip);
                (_, rem_short) = rem_short.split_at_mut(skip);
                (_, rem_endpoint) = rem_endpoint.split_at_mut(skip);
                (_, rem_mapq) = rem_mapq.split_at_mut(skip);
                (_, rem_gc) = rem_gc.split_at_mut(skip);
                if self.collect_bands {
                    (_, rem_bands) = rem_bands.split_at_mut(skip * NUM_FRAG_BANDS);
                }
                if self.collect_motifs {
                    (_, rem_motifs) = rem_motifs.split_at_mut(skip * NUM_MOTIF_GROUPS);
                }
            }
            let n = tile.local_n_bins;
            let (s_count, next_count) = rem_count.split_at_mut(n);
            let (s_paired, next_paired) = rem_paired.split_at_mut(n);
            let (s_len_sum, next_len_sum) = rem_len_sum.split_at_mut(n);
            let (s_short, next_short) = rem_short.split_at_mut(n);
            let (s_endpoint, next_endpoint) = rem_endpoint.split_at_mut(n);
            let (s_mapq, next_mapq) = rem_mapq.split_at_mut(n);
            let (s_gc, next_gc) = rem_gc.split_at_mut(n);
            let s_bands = if self.collect_bands {
                let (sb, next_bands) = rem_bands.split_at_mut(n * NUM_FRAG_BANDS);
                rem_bands = next_bands;
                sb
            } else {
                &mut [][..]
            };
            let s_motifs = if self.collect_motifs {
                let (sm, next_motifs) = rem_motifs.split_at_mut(n * NUM_MOTIF_GROUPS);
                rem_motifs = next_motifs;
                sm
            } else {
                &mut [][..]
            };
            rem_count = next_count;
            rem_paired = next_paired;
            rem_len_sum = next_len_sum;
            rem_short = next_short;
            rem_endpoint = next_endpoint;
            rem_mapq = next_mapq;
            rem_gc = next_gc;
            cursor = tile.local_bin_start + n;

            indexed_jobs.push((
                lpt_pos,
                (
                    tile,
                    TileBinSlices {
                        count: s_count,
                        paired_count: s_paired,
                        frag_len_sum: s_len_sum,
                        short_frag_count: s_short,
                        endpoint_count: s_endpoint,
                        mapq_sum: s_mapq,
                        frag_gc_sum_f64: s_gc,
                        frag_bands: s_bands,
                        motif_groups: s_motifs,
                    },
                ),
            ));
        }
        indexed_jobs.sort_by_key(|(lpt_pos, _)| *lpt_pos);
        indexed_jobs.into_iter().map(|(_, job)| job).collect()
    }

    pub(super) fn finalize(mut self, mut summary: WorkerSummary) -> GlobalScanOutput {
        summary.overflows.sort_by_key(|b| b.tile_idx);
        for batch in summary.overflows {
            for ov in batch.midpoint_overflows {
                self.count[ov.global_bin] += 1;
                self.mapq_sum[ov.global_bin] =
                    self.mapq_sum[ov.global_bin].saturating_add(u32::from(ov.mapq));
                self.frag_gc_sum_f64[ov.global_bin] += ov.gc_frac;
                if ov.paired_in_range {
                    self.paired_count[ov.global_bin] += 1;
                    self.frag_len_sum[ov.global_bin] += ov.tlen;
                    if ov.is_short {
                        self.short_frag_count[ov.global_bin] += 1;
                    }
                    if self.collect_bands {
                        self.frag_bands
                            [ov.global_bin * NUM_FRAG_BANDS + usize::from(ov.band_idx)] += 1;
                    }
                }
            }
            for ep_bin in batch.endpoint_overflows {
                self.endpoint_count[ep_bin] += 1;
            }
            if self.collect_motifs {
                for (motif_bin, group) in batch.motif_overflows {
                    self.motif_groups[motif_bin * NUM_MOTIF_GROUPS + usize::from(group)] += 1;
                }
            }
        }
        let frag_gc_sum = self.frag_gc_sum_f64.into_iter().map(|v| v as f32).collect();
        GlobalScanOutput {
            count: self.count,
            paired_count: self.paired_count,
            frag_len_sum: self.frag_len_sum,
            short_frag_count: self.short_frag_count,
            endpoint_count: self.endpoint_count,
            mapq_sum: self.mapq_sum,
            frag_gc_sum,
            frag_bands: if self.collect_bands {
                Some(self.frag_bands)
            } else {
                None
            },
            motif_groups: if self.collect_motifs {
                Some(self.motif_groups)
            } else {
                None
            },
            hist_autosomal: summary.hist_autosomal.into_boxed(),
            hist_chrx: summary.hist_chrx.into_boxed(),
            hist_chry: summary.hist_chry.into_boxed(),
            motif_counts: summary.motif_counts.into_boxed(),
            paired_end: summary.paired_end,
            qc: summary.qc,
        }
    }
}

pub(super) struct TileAccumulator {
    pub(super) tile_idx: usize,
    pub(super) global_bin_start: usize,
    pub(super) count: Vec<u32>,
    pub(super) paired_count: Vec<u32>,
    pub(super) frag_len_sum: Vec<u64>,
    pub(super) short_frag_count: Vec<u32>,
    pub(super) endpoint_count: Vec<u32>,
    pub(super) mapq_sum: Vec<u32>,
    pub(super) frag_gc_sum: Vec<f64>,
    pub(super) frag_bands: Vec<u32>,
    pub(super) motif_groups: Vec<u32>,
    pub(super) midpoint_overflows: Vec<MidpointOverflow>,
    pub(super) endpoint_overflows: Vec<usize>,
    pub(super) motif_overflows: Vec<(usize, u8)>,
    pub(super) hist_autosomal: LazyHist<HIST_LEN>,
    pub(super) hist_chrx: LazyHist<HIST_LEN>,
    pub(super) hist_chry: LazyHist<HIST_LEN>,
    pub(super) motif_counts: LazyHist<256>,
    pub(super) paired_end: bool,
    pub(super) qc: QcCounters,
}

impl TileAccumulator {
    pub(super) fn new(
        tile_idx: usize,
        global_bin_start: usize,
        n_bins: usize,
        collect_bands: bool,
        collect_motifs: bool,
    ) -> Result<Self, String> {
        global_bin_start
            .checked_add(n_bins)
            .ok_or_else(|| "tile bin range overflow".to_owned())?;
        let (bands_len, motifs_len) =
            checked_bin_alloc_sizes(n_bins, collect_bands, collect_motifs)?;
        Ok(Self {
            tile_idx,
            global_bin_start,
            count: vec![0u32; n_bins],
            paired_count: vec![0u32; n_bins],
            frag_len_sum: vec![0u64; n_bins],
            short_frag_count: vec![0u32; n_bins],
            endpoint_count: vec![0u32; n_bins],
            mapq_sum: vec![0u32; n_bins],
            frag_gc_sum: vec![0.0f64; n_bins],
            frag_bands: if collect_bands {
                vec![0u32; bands_len]
            } else {
                Vec::new()
            },
            motif_groups: if collect_motifs {
                vec![0u32; motifs_len]
            } else {
                Vec::new()
            },
            midpoint_overflows: Vec::new(),
            endpoint_overflows: Vec::new(),
            motif_overflows: Vec::new(),
            hist_autosomal: LazyHist::default(),
            hist_chrx: LazyHist::default(),
            hist_chry: LazyHist::default(),
            motif_counts: LazyHist::default(),
            paired_end: false,
            qc: QcCounters::default(),
        })
    }

    pub(super) fn flush_bins_into(self, dst: &mut TileBinSlices<'_>) -> TileScalarSummary {
        dst.count.copy_from_slice(&self.count);
        dst.paired_count.copy_from_slice(&self.paired_count);
        dst.frag_len_sum.copy_from_slice(&self.frag_len_sum);
        dst.short_frag_count.copy_from_slice(&self.short_frag_count);
        dst.endpoint_count.copy_from_slice(&self.endpoint_count);
        dst.mapq_sum.copy_from_slice(&self.mapq_sum);
        dst.frag_gc_sum_f64.copy_from_slice(&self.frag_gc_sum);
        if !dst.frag_bands.is_empty() {
            dst.frag_bands.copy_from_slice(&self.frag_bands);
        }
        if !dst.motif_groups.is_empty() {
            dst.motif_groups.copy_from_slice(&self.motif_groups);
        }
        TileScalarSummary {
            tile_idx: self.tile_idx,
            midpoint_overflows: self.midpoint_overflows,
            endpoint_overflows: self.endpoint_overflows,
            motif_overflows: self.motif_overflows,
            hist_autosomal: self.hist_autosomal,
            hist_chrx: self.hist_chrx,
            hist_chry: self.hist_chry,
            motif_counts: self.motif_counts,
            paired_end: self.paired_end,
            qc: self.qc,
        }
    }

    #[cfg(test)]
    pub(super) fn flush_into(self, dst: &mut TileBinSlices<'_>, worker: &mut WorkerSummary) {
        let scalar = self.flush_bins_into(dst);
        worker.absorb(scalar);
    }

    pub(super) fn into_global_output(
        mut self,
        collect_bands: bool,
        collect_motifs: bool,
    ) -> GlobalScanOutput {
        for ov in self.midpoint_overflows {
            self.count[ov.global_bin] += 1;
            self.mapq_sum[ov.global_bin] =
                self.mapq_sum[ov.global_bin].saturating_add(u32::from(ov.mapq));
            self.frag_gc_sum[ov.global_bin] += ov.gc_frac;
            if ov.paired_in_range {
                self.paired_count[ov.global_bin] += 1;
                self.frag_len_sum[ov.global_bin] += ov.tlen;
                if ov.is_short {
                    self.short_frag_count[ov.global_bin] += 1;
                }
                if collect_bands {
                    self.frag_bands[ov.global_bin * NUM_FRAG_BANDS + usize::from(ov.band_idx)] += 1;
                }
            }
        }
        for ep_bin in self.endpoint_overflows {
            self.endpoint_count[ep_bin] += 1;
        }
        if collect_motifs {
            for (motif_bin, group) in self.motif_overflows {
                self.motif_groups[motif_bin * NUM_MOTIF_GROUPS + usize::from(group)] += 1;
            }
        }
        let frag_gc_sum = self.frag_gc_sum.into_iter().map(|v| v as f32).collect();
        GlobalScanOutput {
            count: self.count,
            paired_count: self.paired_count,
            frag_len_sum: self.frag_len_sum,
            short_frag_count: self.short_frag_count,
            endpoint_count: self.endpoint_count,
            mapq_sum: self.mapq_sum,
            frag_gc_sum,
            frag_bands: if collect_bands {
                Some(self.frag_bands)
            } else {
                None
            },
            motif_groups: if collect_motifs {
                Some(self.motif_groups)
            } else {
                None
            },
            hist_autosomal: self.hist_autosomal.into_boxed(),
            hist_chrx: self.hist_chrx.into_boxed(),
            hist_chry: self.hist_chry.into_boxed(),
            motif_counts: self.motif_counts.into_boxed(),
            paired_end: self.paired_end,
            qc: self.qc,
        }
    }

    #[inline]
    pub(super) fn add_endpoint(&mut self, global_bin: usize) {
        let end_bin = self.global_bin_start + self.endpoint_count.len();
        if global_bin >= self.global_bin_start && global_bin < end_bin {
            self.endpoint_count[global_bin - self.global_bin_start] += 1;
        } else {
            self.endpoint_overflows.push(global_bin);
        }
    }

    #[inline]
    pub(super) fn add_motif(&mut self, global_bin: usize, group: u8) {
        debug_assert!(usize::from(group) < NUM_MOTIF_GROUPS);
        let end_bin = self.global_bin_start + self.count.len();
        if global_bin >= self.global_bin_start && global_bin < end_bin {
            let local = global_bin - self.global_bin_start;
            self.motif_groups[local * NUM_MOTIF_GROUPS + usize::from(group)] += 1;
        } else {
            self.motif_overflows.push((global_bin, group));
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn add_midpoint(
        &mut self,
        global_bin: usize,
        paired_in_range: bool,
        tlen: u64,
        is_short: bool,
        band_idx: u8,
        gc_frac: f64,
        mapq: u8,
        collect_bands: bool,
    ) {
        let end_bin = self.global_bin_start + self.count.len();
        if global_bin >= self.global_bin_start && global_bin < end_bin {
            let local = global_bin - self.global_bin_start;
            self.count[local] += 1;
            self.mapq_sum[local] = self.mapq_sum[local].saturating_add(u32::from(mapq));
            self.frag_gc_sum[local] += gc_frac;
            if paired_in_range {
                self.paired_count[local] += 1;
                self.frag_len_sum[local] += tlen;
                if is_short {
                    self.short_frag_count[local] += 1;
                }
                if collect_bands {
                    self.frag_bands[local * NUM_FRAG_BANDS + usize::from(band_idx)] += 1;
                }
            }
        } else {
            self.midpoint_overflows.push(MidpointOverflow {
                global_bin,
                paired_in_range,
                tlen,
                is_short,
                band_idx,
                gc_frac,
                mapq,
            });
        }
    }
}

pub(super) struct GlobalScanOutput {
    pub(super) count: Vec<u32>,
    pub(super) paired_count: Vec<u32>,
    pub(super) frag_len_sum: Vec<u64>,
    pub(super) short_frag_count: Vec<u32>,
    pub(super) endpoint_count: Vec<u32>,
    pub(super) mapq_sum: Vec<u32>,
    pub(super) frag_gc_sum: Vec<f32>,
    pub(super) frag_bands: Option<Vec<u32>>,
    pub(super) motif_groups: Option<Vec<u32>>,
    pub(super) hist_autosomal: Box<[u64; HIST_LEN]>,
    pub(super) hist_chrx: Box<[u64; HIST_LEN]>,
    pub(super) hist_chry: Box<[u64; HIST_LEN]>,
    pub(super) motif_counts: Box<[u64; 256]>,
    pub(super) paired_end: bool,
    pub(super) qc: QcCounters,
}

pub(super) fn classify_contig_role(name: &str) -> ContigRole {
    let norm = normalize_chr_name(name);
    if norm == "X" {
        ContigRole::ChrX
    } else if norm == "Y" {
        ContigRole::ChrY
    } else if !norm.is_empty()
        && norm.bytes().all(|b| b.is_ascii_digit())
        && norm.parse::<u64>().is_ok_and(|n| n >= 1)
    {
        ContigRole::Autosomal
    } else {
        ContigRole::Other
    }
}

pub(super) fn build_lpt_tiles(targets: &[TargetContig], bin_size: usize) -> Vec<TileSpec> {
    let bins_per_tile = TILE_TARGET_BP.div_ceil(bin_size).max(1);
    let tile_bp = bins_per_tile.saturating_mul(bin_size);
    let mut tiles = Vec::new();
    let mut tile_idx = 0usize;
    for (target_idx, target) in targets.iter().enumerate() {
        let mut t_start = 0usize;
        let mut local_bin = 0usize;
        while t_start < target.length {
            let t_end = t_start.saturating_add(tile_bp).min(target.length);
            let n_bins = (t_end - t_start).div_ceil(bin_size);
            tiles.push(TileSpec {
                tile_idx,
                target_idx,
                tile_start: t_start,
                tile_end: t_end,
                local_bin_start: target.bin_offset + local_bin,
                local_n_bins: n_bins,
            });
            tile_idx += 1;
            t_start = t_end;
            local_bin += n_bins;
        }
    }
    tiles.sort_by(|a, b| {
        let len_a = a.tile_end - a.tile_start;
        let len_b = b.tile_end - b.tile_start;
        len_b.cmp(&len_a).then_with(|| a.tile_idx.cmp(&b.tile_idx))
    });
    tiles
}

#[cfg(test)]
pub(super) fn reduce_tile_accumulators(
    mut tiles: Vec<TileAccumulator>,
    total_bins: usize,
    collect_bands: bool,
    collect_motifs: bool,
) -> GlobalScanOutput {
    if tiles.len() == 1 && tiles[0].global_bin_start == 0 && tiles[0].count.len() == total_bins {
        return tiles
            .pop()
            .unwrap()
            .into_global_output(collect_bands, collect_motifs);
    }
    tiles.sort_by_key(|t| t.tile_idx);
    let specs: Vec<TileSpec> = tiles
        .iter()
        .map(|t| TileSpec {
            tile_idx: t.tile_idx,
            target_idx: 0,
            tile_start: 0,
            tile_end: 0,
            local_bin_start: t.global_bin_start,
            local_n_bins: t.count.len(),
        })
        .collect();
    let mut genome =
        PreallocatedGenomeBins::new(total_bins, collect_bands, collect_motifs).unwrap();
    let mut summary = WorkerSummary::default();
    for (acc, (_, mut slices)) in tiles.into_iter().zip(genome.split_lpt_jobs(&specs)) {
        acc.flush_into(&mut slices, &mut summary);
    }
    genome.finalize(summary)
}

#[cfg(test)]
mod tests {
    use super::{
        ContigRole, NUM_MOTIF_GROUPS, PreallocatedGenomeBins, TargetContig, TileAccumulator,
        WorkerSummary, build_lpt_tiles,
    };

    #[test]
    fn lazy_histograms_defer_box_allocation_until_first_hit() {
        let mut acc = TileAccumulator::new(0, 0, 4, false, false).unwrap();
        assert!(!acc.hist_autosomal.is_allocated());
        assert!(!acc.hist_chrx.is_allocated());
        assert!(!acc.hist_chry.is_allocated());
        assert!(!acc.motif_counts.is_allocated());
        assert_eq!(acc.hist_autosomal[0], 0);
        assert!(!acc.hist_autosomal.is_allocated());

        acc.hist_autosomal[12] += 3;
        acc.motif_counts[85] += 2;

        assert!(acc.hist_autosomal.is_allocated());
        assert!(acc.motif_counts.is_allocated());
        assert!(!acc.hist_chrx.is_allocated());
        assert!(!acc.hist_chry.is_allocated());
        assert_eq!(acc.hist_autosomal[12], 3);
        assert_eq!(acc.motif_counts[85], 2);
    }

    #[test]
    fn preallocated_slices_and_worker_fold_preserve_overflows_and_empty_scaffolds() {
        let targets = vec![
            TargetContig {
                header_ref_id: 0,
                length: 55_000_000,
                bin_offset: 0,
                role: ContigRole::Autosomal,
            },
            TargetContig {
                header_ref_id: 1,
                length: 5_000,
                bin_offset: 11_000,
                role: ContigRole::Other,
            },
        ];
        let total_bins = 11_001;
        let tiles = build_lpt_tiles(&targets, 5_000);
        assert_eq!(tiles.len(), 3);

        let mut genome = PreallocatedGenomeBins::new(total_bins, true, true).unwrap();
        let jobs = genome.split_lpt_jobs(&tiles);
        let mut w_a = WorkerSummary::default();
        let mut w_b = WorkerSummary::default();

        for (idx, (t, mut slices)) in jobs.into_iter().enumerate() {
            let mut acc =
                TileAccumulator::new(t.tile_idx, t.local_bin_start, t.local_n_bins, true, true)
                    .unwrap();
            if t.tile_idx == 0 {
                acc.add_endpoint(9_999);
                acc.add_motif(9_999, 0);
                acc.add_endpoint(10_000);
                acc.add_motif(10_000, 3);
                acc.add_midpoint(10_000, true, 140, true, 9, 0.5, 42, true);
                acc.hist_autosomal[110] += 1;
                acc.motif_counts[7] += 1;
                acc.paired_end = true;
                acc.qc.reads_kept += 1;
            } else if t.tile_idx == 1 {
                acc.add_endpoint(10_000);
                acc.add_motif(10_000, 3);
                acc.add_motif(10_000, 7);
                acc.add_midpoint(10_000, true, 180, false, 13, 0.25, 60, true);
                acc.hist_autosomal[150] += 1;
                acc.qc.reads_kept += 1;
            }
            let dst = if idx % 2 == 0 { &mut w_a } else { &mut w_b };
            acc.flush_into(&mut slices, dst);
        }

        w_a.merge(w_b);
        let out = genome.finalize(w_a);
        assert_eq!(out.count[10_000], 2);
        assert_eq!(out.paired_count[10_000], 2);
        assert_eq!(out.frag_len_sum[10_000], 320);
        assert_eq!(out.short_frag_count[10_000], 1);
        assert_eq!(out.endpoint_count[9_999], 1);
        assert_eq!(out.endpoint_count[10_000], 2);
        assert_eq!(out.mapq_sum[10_000], 102);
        assert!((out.frag_gc_sum[10_000] - 0.75).abs() < 1e-6);
        let bands = out.frag_bands.as_ref().expect("bands enabled");
        assert_eq!(bands[10_000 * 24 + 9], 1);
        assert_eq!(bands[10_000 * 24 + 13], 1);
        let motifs = out.motif_groups.as_ref().expect("motifs enabled");
        assert_eq!(motifs[9_999 * NUM_MOTIF_GROUPS], 1);
        assert_eq!(motifs[10_000 * NUM_MOTIF_GROUPS + 3], 2);
        assert_eq!(motifs[10_000 * NUM_MOTIF_GROUPS + 7], 1);
        assert_eq!(out.hist_autosomal[110], 1);
        assert_eq!(out.hist_autosomal[150], 1);
        assert_eq!(out.motif_counts[7], 1);
        assert!(out.paired_end);
        assert_eq!(out.qc.reads_kept, 2);
    }

    #[test]
    fn mapq_sum_uses_saturating_addition_and_optional_motif_groups() {
        let mut acc = TileAccumulator::new(0, 0, 2, false, false).unwrap();
        acc.mapq_sum[0] = u32::MAX - 10;
        acc.add_midpoint(0, false, 0, false, 0, 0.5, 60, false);
        acc.mapq_sum[1] = u32::MAX - 5;
        let mut overflow_tile = TileAccumulator::new(1, 0, 1, false, false).unwrap();
        overflow_tile.add_midpoint(1, false, 0, false, 0, 0.5, 60, false);
        let out_single = acc.into_global_output(false, false);
        assert_eq!(out_single.mapq_sum[0], u32::MAX);
        assert!(out_single.motif_groups.is_none());

        let mut genome = PreallocatedGenomeBins::new(2, false, false).unwrap();
        genome.mapq_sum[1] = u32::MAX - 5;
        let mut summary = WorkerSummary::default();
        let mut dummy_slices_bins = PreallocatedGenomeBins::new(1, false, false).unwrap();
        let spec = super::TileSpec {
            tile_idx: 1,
            target_idx: 0,
            tile_start: 0,
            tile_end: 0,
            local_bin_start: 0,
            local_n_bins: 1,
        };
        let mut jobs = dummy_slices_bins.split_lpt_jobs(&[spec]);
        overflow_tile.flush_into(&mut jobs[0].1, &mut summary);
        let out_multi = genome.finalize(summary);
        assert_eq!(out_multi.mapq_sum[1], u32::MAX);
        assert!(out_multi.motif_groups.is_none());
    }

    #[test]
    fn checked_constructors_return_err_on_bin_and_band_overflow() {
        assert!(PreallocatedGenomeBins::new(usize::MAX, false, false).is_err());
        assert!(PreallocatedGenomeBins::new(usize::MAX / 8, true, false).is_err());
        assert!(PreallocatedGenomeBins::new(usize::MAX / 4, false, true).is_err());
        assert!(TileAccumulator::new(0, usize::MAX, 1, false, false).is_err());
        assert!(TileAccumulator::new(0, 0, usize::MAX / 8, true, false).is_err());
        assert!(TileAccumulator::new(0, 0, usize::MAX / 4, false, true).is_err());
    }
}
