use noodles::bam;
use noodles::cram;
use noodles::sam;
use noodles::sam::alignment::record::Cigar as CigarTrait;
use noodles::sam::alignment::record::Flags;
use noodles::sam::alignment::record::cigar::op::Kind as CigarKind;

use super::accumulator::{
    ContigRole, FRAG_MAX, FRAG_MIN, FilterSpec, HIST_LEN, NUM_FRAG_BANDS, QcCounters, TargetContig,
    TileAccumulator,
};
use super::motif::{MOTIF_DINUC_LUT, extract_motif};
use crate::FRAG_BAND_EDGES_ARR;

const BAND_LUT: [u8; HIST_LEN] = build_band_lut();
const BAM_NIBBLE_GC_LUT: [(u8, u8); 256] = build_bam_nibble_gc_lut();
const ASCII_GC_LUT: [(u8, u8); 256] = build_ascii_gc_lut();
const ASCII_BASE2_LUT: [u8; 256] = build_ascii_base2_lut();
const BAM_NIBBLE_BASE2_LUT: [u8; 16] = build_bam_nibble_base2_lut();

const fn build_band_lut() -> [u8; HIST_LEN] {
    let mut lut = [0u8; HIST_LEN];
    let mut i = 0;
    while i < HIST_LEN {
        let len = (i as i32) + FRAG_MIN;
        let mut b = 0usize;
        while b < NUM_FRAG_BANDS {
            if len >= FRAG_BAND_EDGES_ARR[b] && len < FRAG_BAND_EDGES_ARR[b + 1] {
                lut[i] = b as u8;
                break;
            }
            b += 1;
        }
        i += 1;
    }
    lut
}

const fn nibble_gc_valid(nib: u8) -> (u8, u8) {
    match nib {
        1 | 8 => (0, 1),
        2 | 4 => (1, 1),
        _ => (0, 0),
    }
}

const fn build_bam_nibble_gc_lut() -> [(u8, u8); 256] {
    let mut lut = [(0u8, 0u8); 256];
    let mut byte = 0usize;
    while byte < 256 {
        let (gc_hi, val_hi) = nibble_gc_valid((byte >> 4) as u8);
        let (gc_lo, val_lo) = nibble_gc_valid((byte & 0x0f) as u8);
        lut[byte] = (gc_hi + gc_lo, val_hi + val_lo);
        byte += 1;
    }
    lut
}

const fn build_ascii_gc_lut() -> [(u8, u8); 256] {
    let mut lut = [(0u8, 0u8); 256];
    let mut b = 0usize;
    while b < 256 {
        lut[b] = match b as u8 {
            b'G' | b'g' | b'C' | b'c' => (1, 1),
            b'A' | b'a' | b'T' | b't' | b'U' | b'u' => (0, 1),
            _ => (0, 0),
        };
        b += 1;
    }
    lut
}

const fn build_ascii_base2_lut() -> [u8; 256] {
    let mut lut = [0xffu8; 256];
    lut[b'A' as usize] = 0;
    lut[b'a' as usize] = 0;
    lut[b'C' as usize] = 1;
    lut[b'c' as usize] = 1;
    lut[b'G' as usize] = 2;
    lut[b'g' as usize] = 2;
    lut[b'T' as usize] = 3;
    lut[b't' as usize] = 3;
    lut
}

const fn build_bam_nibble_base2_lut() -> [u8; 16] {
    let mut lut = [0xffu8; 16];
    lut[1] = 0;
    lut[2] = 1;
    lut[4] = 2;
    lut[8] = 3;
    lut
}

pub(super) trait SeqAccess {
    fn len(&self) -> usize;
    fn base2_at(&self, idx: usize) -> u8;
    fn gc_and_valid_counts(&self) -> (u32, u32);
}

pub(super) struct PackedNibbles<'a>(bam::record::Sequence<'a>);

impl SeqAccess for PackedNibbles<'_> {
    #[inline(always)]
    fn len(&self) -> usize {
        self.0.len()
    }

    #[inline(always)]
    fn base2_at(&self, idx: usize) -> u8 {
        let byte = self.0.as_ref()[idx >> 1];
        let nib = if idx & 1 == 0 { byte >> 4 } else { byte & 0x0f };
        BAM_NIBBLE_BASE2_LUT[usize::from(nib)]
    }

    #[inline(always)]
    fn gc_and_valid_counts(&self) -> (u32, u32) {
        let packed = self.0.as_ref();
        let len = self.0.len();
        let full_bytes = len >> 1;
        let mut gc_total = 0u32;
        let mut valid_total = 0u32;
        for &byte in &packed[..full_bytes] {
            let (gc, val) = BAM_NIBBLE_GC_LUT[usize::from(byte)];
            gc_total += u32::from(gc);
            valid_total += u32::from(val);
        }
        if len & 1 == 1 {
            let (gc, val) = nibble_gc_valid(packed[full_bytes] >> 4);
            gc_total += u32::from(gc);
            valid_total += u32::from(val);
        }
        (gc_total, valid_total)
    }
}

pub(super) struct CramSeq {
    len: usize,
    gc_total: u32,
    valid_total: u32,
    first4: [u8; 4],
    last4: [u8; 4],
}

impl CramSeq {
    #[inline(always)]
    fn from_ascii_iter(bytes: impl Iterator<Item = u8>) -> Self {
        let mut len = 0usize;
        let mut gc_total = 0u32;
        let mut valid_total = 0u32;
        let mut first4 = [0xffu8; 4];
        let mut last4 = [0xffu8; 4];
        for ch in bytes {
            let (gc, val) = ASCII_GC_LUT[usize::from(ch)];
            gc_total += u32::from(gc);
            valid_total += u32::from(val);
            let b2 = ASCII_BASE2_LUT[usize::from(ch)];
            if len < 4 {
                first4[len] = b2;
            }
            last4[0] = last4[1];
            last4[1] = last4[2];
            last4[2] = last4[3];
            last4[3] = b2;
            len += 1;
        }
        Self {
            len,
            gc_total,
            valid_total,
            first4,
            last4,
        }
    }

    #[inline(always)]
    fn from_cram_record(record: &cram::Record<'_>) -> Self {
        Self::from_ascii_iter(sam::alignment::Record::sequence(record).iter())
    }

    #[inline(always)]
    fn motif_only_from_ascii_iter(
        mut bytes: impl Iterator<Item = u8>,
        is_reverse: bool,
    ) -> Option<u8> {
        if !is_reverse {
            let b0 = ASCII_BASE2_LUT[usize::from(bytes.next()?)];
            let b1 = ASCII_BASE2_LUT[usize::from(bytes.next()?)];
            let b2 = ASCII_BASE2_LUT[usize::from(bytes.next()?)];
            let b3 = ASCII_BASE2_LUT[usize::from(bytes.next()?)];
            if (b0 | b1 | b2 | b3) & 0x80 != 0 {
                return None;
            }
            Some((b0 << 6) | (b1 << 4) | (b2 << 2) | b3)
        } else {
            let mut len = 0usize;
            let mut last4 = [0xffu8; 4];
            for ch in bytes {
                last4[0] = last4[1];
                last4[1] = last4[2];
                last4[2] = last4[3];
                last4[3] = ASCII_BASE2_LUT[usize::from(ch)];
                len += 1;
            }
            if len < 4 {
                return None;
            }
            let (b0, b1, b2, b3) = (last4[3], last4[2], last4[1], last4[0]);
            if (b0 | b1 | b2 | b3) & 0x80 != 0 {
                return None;
            }
            Some(((b0 << 6) | (b1 << 4) | (b2 << 2) | b3) ^ 0xff)
        }
    }
}

impl SeqAccess for CramSeq {
    #[inline(always)]
    fn len(&self) -> usize {
        self.len
    }

    #[inline(always)]
    fn base2_at(&self, idx: usize) -> u8 {
        if idx < 4 && idx < self.len {
            self.first4[idx]
        } else if self.len >= 4 && idx >= self.len - 4 && idx < self.len {
            self.last4[4 - (self.len - idx)]
        } else {
            0xff
        }
    }

    #[inline(always)]
    fn gc_and_valid_counts(&self) -> (u32, u32) {
        (self.gc_total, self.valid_total)
    }
}

#[cfg(test)]
pub(super) struct AsciiBases<'a>(pub(super) &'a [u8]);

#[cfg(test)]
impl SeqAccess for AsciiBases<'_> {
    #[inline(always)]
    fn len(&self) -> usize {
        self.0.len()
    }

    #[inline(always)]
    fn base2_at(&self, idx: usize) -> u8 {
        ASCII_BASE2_LUT[usize::from(self.0[idx])]
    }

    #[inline(always)]
    fn gc_and_valid_counts(&self) -> (u32, u32) {
        let mut gc_total = 0u32;
        let mut valid_total = 0u32;
        for &ch in self.0 {
            let (gc, val) = ASCII_GC_LUT[usize::from(ch)];
            gc_total += u32::from(gc);
            valid_total += u32::from(val);
        }
        (gc_total, valid_total)
    }
}

pub(super) trait AlignmentRecord {
    type Seq<'a>: SeqAccess
    where
        Self: 'a;

    fn alignment_start_0(&self) -> Result<Option<usize>, String>;
    fn flags(&self) -> Result<Flags, String>;
    fn mapq(&self) -> Result<u8, String>;
    fn template_length(&self) -> Result<i32, String>;
    fn cigar_summary(&self) -> Result<(usize, bool, bool), String>;
    fn seq(&self) -> Self::Seq<'_>;

    #[inline(always)]
    fn motif_only(
        &self,
        is_reverse: bool,
        first_cigar_match: bool,
        last_cigar_match: bool,
    ) -> Option<u8> {
        let valid_end = if is_reverse {
            last_cigar_match
        } else {
            first_cigar_match
        };
        if !valid_end {
            return None;
        }
        extract_motif(&self.seq(), is_reverse, first_cigar_match, last_cigar_match)
    }
}

impl AlignmentRecord for bam::Record {
    type Seq<'a> = PackedNibbles<'a>;

    #[inline(always)]
    fn alignment_start_0(&self) -> Result<Option<usize>, String> {
        self.alignment_start()
            .transpose()
            .map_err(|e| format!("invalid BAM alignment start: {e}"))
            .map(|opt| opt.map(|pos| usize::from(pos) - 1))
    }

    #[inline(always)]
    fn flags(&self) -> Result<Flags, String> {
        Ok(bam::Record::flags(self))
    }

    #[inline(always)]
    fn mapq(&self) -> Result<u8, String> {
        Ok(self.mapping_quality().map_or(255, u8::from))
    }

    #[inline(always)]
    fn template_length(&self) -> Result<i32, String> {
        Ok(bam::Record::template_length(self))
    }

    #[inline(always)]
    fn cigar_summary(&self) -> Result<(usize, bool, bool), String> {
        cigar_info(&self.cigar())
    }

    #[inline(always)]
    fn seq(&self) -> Self::Seq<'_> {
        PackedNibbles(self.sequence())
    }
}

impl AlignmentRecord for cram::Record<'_> {
    type Seq<'a>
        = CramSeq
    where
        Self: 'a;

    #[inline(always)]
    fn alignment_start_0(&self) -> Result<Option<usize>, String> {
        sam::alignment::Record::alignment_start(self)
            .transpose()
            .map_err(|e| format!("invalid CRAM alignment start: {e}"))
            .map(|opt| opt.map(|pos| usize::from(pos) - 1))
    }

    #[inline(always)]
    fn flags(&self) -> Result<Flags, String> {
        sam::alignment::Record::flags(self).map_err(|e| format!("invalid CRAM flags: {e}"))
    }

    #[inline(always)]
    fn mapq(&self) -> Result<u8, String> {
        sam::alignment::Record::mapping_quality(self)
            .transpose()
            .map_err(|e| format!("invalid CRAM mapping quality: {e}"))
            .map(|opt| opt.map_or(255, u8::from))
    }

    #[inline(always)]
    fn template_length(&self) -> Result<i32, String> {
        sam::alignment::Record::template_length(self)
            .map_err(|e| format!("invalid CRAM template length: {e}"))
    }

    #[inline(always)]
    fn cigar_summary(&self) -> Result<(usize, bool, bool), String> {
        cigar_info(sam::alignment::Record::cigar(self).as_ref())
    }

    #[inline(always)]
    fn seq(&self) -> Self::Seq<'_> {
        CramSeq::from_cram_record(self)
    }

    #[inline(always)]
    fn motif_only(
        &self,
        is_reverse: bool,
        first_cigar_match: bool,
        last_cigar_match: bool,
    ) -> Option<u8> {
        let valid_end = if is_reverse {
            last_cigar_match
        } else {
            first_cigar_match
        };
        if !valid_end {
            return None;
        }
        CramSeq::motif_only_from_ascii_iter(sam::alignment::Record::sequence(self).iter(), is_reverse)
    }
}

#[cfg(test)]
impl AlignmentRecord for sam::alignment::RecordBuf {
    type Seq<'a> = AsciiBases<'a>;

    #[inline(always)]
    fn alignment_start_0(&self) -> Result<Option<usize>, String> {
        Ok(self.alignment_start().map(|pos| usize::from(pos) - 1))
    }

    #[inline(always)]
    fn flags(&self) -> Result<Flags, String> {
        Ok(sam::alignment::RecordBuf::flags(self))
    }

    #[inline(always)]
    fn mapq(&self) -> Result<u8, String> {
        Ok(self.mapping_quality().map_or(255, u8::from))
    }

    #[inline(always)]
    fn template_length(&self) -> Result<i32, String> {
        Ok(sam::alignment::RecordBuf::template_length(self))
    }

    #[inline(always)]
    fn cigar_summary(&self) -> Result<(usize, bool, bool), String> {
        cigar_info(self.cigar())
    }

    #[inline(always)]
    fn seq(&self) -> Self::Seq<'_> {
        AsciiBases(self.sequence().as_ref())
    }
}

#[inline(always)]
fn gc_fraction<S: SeqAccess>(seq: &S) -> f64 {
    if seq.len() == 0 {
        return 0.0;
    }
    let (gc_total, valid_total) = seq.gc_and_valid_counts();
    if valid_total > 0 {
        f64::from(gc_total) / f64::from(valid_total)
    } else {
        0.0
    }
}

#[inline]
fn is_match_kind(kind: CigarKind) -> bool {
    matches!(
        kind,
        CigarKind::Match | CigarKind::SequenceMatch | CigarKind::SequenceMismatch
    )
}

#[inline]
fn check_filters(
    flags: Flags,
    start_0: Option<usize>,
    mapq: u8,
    contig_len: usize,
    filters: FilterSpec,
    qc: &mut QcCounters,
) -> Option<usize> {
    qc.reads_seen += 1;
    let reject_counter = if filters.exclude_unmapped && flags.is_unmapped() {
        &mut qc.filter_unmapped
    } else if start_0.is_none() {
        &mut qc.filter_no_start
    } else if filters.exclude_secondary && flags.is_secondary() {
        &mut qc.filter_secondary
    } else if filters.exclude_supplementary && flags.is_supplementary() {
        &mut qc.filter_supplementary
    } else if filters.exclude_duplicates && flags.is_duplicate() {
        &mut qc.filter_duplicate
    } else if filters.require_proper_pair && flags.is_segmented() && !flags.is_properly_segmented()
    {
        &mut qc.filter_improper_pair
    } else if mapq < filters.min_mapq {
        &mut qc.filter_mapq
    } else if start_0.is_some_and(|s0| s0 >= contig_len) {
        &mut qc.filter_no_start
    } else {
        return start_0;
    };
    *reject_counter += 1;
    qc.reads_filtered += 1;
    None
}

#[inline]
fn cigar_info<C: CigarTrait + ?Sized>(cigar: &C) -> Result<(usize, bool, bool), String> {
    let mut ref_span = 0usize;
    let mut first_match = false;
    let mut last_match = false;
    let mut seen_any = false;
    for op_res in cigar.iter() {
        let op = op_res.map_err(|e| format!("invalid CIGAR op: {e}"))?;
        let is_m = is_match_kind(op.kind());
        if !seen_any {
            first_match = is_m;
            seen_any = true;
        }
        last_match = is_m;
        if op.kind().consumes_reference() {
            ref_span += op.len();
        }
    }
    Ok((ref_span, first_match, last_match))
}

#[inline(always)]
pub(super) fn process_record<R: AlignmentRecord>(
    record: &R,
    target: &TargetContig,
    bin_size: usize,
    filters: FilterSpec,
    tile_bounds: Option<(usize, usize)>,
    acc: &mut TileAccumulator<'_>,
) -> Result<(), String> {
    let start_opt = record.alignment_start_0()?;
    if let Some((t_start, t_end)) = tile_bounds {
        match start_opt {
            Some(s0) if s0 >= t_start && (s0 < t_end || t_end == target.length) => {}
            None if t_start == 0 => {}
            _ => return Ok(()),
        }
    }

    let flags = record.flags()?;
    let mapq = record.mapq()?;
    let Some(start_0) = check_filters(flags, start_opt, mapq, target.length, filters, &mut acc.qc)
    else {
        return Ok(());
    };

    let tlen = record.template_length()?;
    let (ref_span, first_m, last_m) = record.cigar_summary()?;
    let is_rev = flags.is_reverse_complemented();
    let max_coord = target.length - 1;
    let five_prime = (if !is_rev {
        start_0
    } else {
        start_0.saturating_add(ref_span.max(1) - 1)
    })
    .min(max_coord);
    let five_prime_bin = target.bin_offset + (five_prime / bin_size);
    acc.add_endpoint(five_prime_bin);

    let is_dup_mate = if flags.is_segmented() {
        acc.paired_end = true;
        tlen < 0
            || (tlen == 0
                && !flags.is_mate_unmapped()
                && flags.is_last_segment()
                && !flags.is_first_segment())
    } else {
        false
    };
    if is_dup_mate {
        if let Some(m) = record.motif_only(is_rev, first_m, last_m) {
            acc.motif_counts[usize::from(m)] += 1;
            if filters.collect_motifs {
                acc.add_motif(five_prime_bin, MOTIF_DINUC_LUT[(m >> 4) as usize]);
            }
        }
        acc.qc.mate_dedup_skipped += 1;
        return Ok(());
    }

    let seq = record.seq();
    if let Some(m) = extract_motif(&seq, is_rev, first_m, last_m) {
        acc.motif_counts[usize::from(m)] += 1;
        if filters.collect_motifs {
            acc.add_motif(five_prime_bin, MOTIF_DINUC_LUT[(m >> 4) as usize]);
        }
    }

    acc.qc.reads_kept += 1;
    match target.role {
        ContigRole::Autosomal => acc.qc.autosomal_reads_kept += 1,
        ContigRole::ChrX | ContigRole::ChrY => acc.qc.sex_reads_kept += 1,
        ContigRole::Other => {}
    }

    let gc_frac = gc_fraction(&seq);
    let eff_mapq = if mapq == 255 { 60 } else { mapq.min(60) };

    if flags.is_segmented() && tlen > 0 {
        let tlen_usize = tlen as usize;
        let p = start_0.saturating_add(tlen_usize / 2).min(max_coord);

        let in_range = (FRAG_MIN..=FRAG_MAX).contains(&tlen);
        let mut band_idx = 0u8;
        let mut is_short = false;
        if in_range {
            let hist_idx = (tlen - FRAG_MIN) as usize;
            band_idx = BAND_LUT[hist_idx];
            is_short = (80..=150).contains(&tlen);
            match target.role {
                ContigRole::Autosomal => acc.hist_autosomal[hist_idx] += 1,
                ContigRole::ChrX => acc.hist_chrx[hist_idx] += 1,
                ContigRole::ChrY => acc.hist_chry[hist_idx] += 1,
                ContigRole::Other => {}
            }
        }

        acc.add_midpoint(
            target.bin_offset + (p / bin_size),
            in_range,
            if in_range { tlen as u64 } else { 0 },
            is_short,
            band_idx,
            gc_frac,
            eff_mapq,
            filters.collect_bands,
        );
    } else {
        let span = if ref_span > 0 {
            ref_span
        } else {
            seq.len().max(1)
        };
        let read_end = start_0.saturating_add(span);
        let p = if filters.se_fragment_length == 0 {
            start_0.min(max_coord)
        } else if !is_rev {
            start_0
                .saturating_add(filters.se_fragment_length / 2)
                .min(max_coord)
        } else {
            read_end
                .saturating_sub(1)
                .saturating_sub(filters.se_fragment_length / 2)
                .min(max_coord)
        };

        acc.add_midpoint(
            target.bin_offset + (p / bin_size),
            false,
            0,
            false,
            0,
            gc_frac,
            eff_mapq,
            filters.collect_bands,
        );
    }

    Ok(())
}

#[cfg(test)]
#[path = "record_tests.rs"]
mod tests;
