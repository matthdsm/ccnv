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
mod tests {
    use std::num::NonZeroUsize;

    use noodles::bam;
    use noodles::core::Position;
    use noodles::sam;
    use noodles::sam::alignment::io::Write as SamAlignmentWrite;
    use noodles::sam::alignment::record::cigar::Op;
    use noodles::sam::alignment::record::cigar::op::Kind as CigarKind;
    use noodles::sam::alignment::record::{Flags, MappingQuality};
    use noodles::sam::alignment::record_buf::{Cigar, Sequence};
    use noodles::sam::header::record::value::Map;
    use noodles::sam::header::record::value::map::ReferenceSequence;

    use super::process_record;
    use crate::alignments::accumulator::{
        ContigRole, FilterSpec, PreallocatedGenomeBins, TargetContig, TileAccumulator, TileSpec,
        WorkerSummary,
    };
    use crate::alignments::motif::{MOTIF_DINUC_LUT, NUM_MOTIF_GROUPS, extract_motif};

    fn make_record(
        flags: Flags,
        start_1: Option<usize>,
        mapq: u8,
        tlen: i32,
        ops: &[(CigarKind, usize)],
        seq: &[u8],
    ) -> sam::alignment::RecordBuf {
        let cigar: Cigar = ops
            .iter()
            .map(|&(k, len)| Op::new(k, len))
            .collect::<Vec<_>>()
            .into_iter()
            .collect();
        let mut builder = sam::alignment::RecordBuf::builder()
            .set_flags(flags)
            .set_reference_sequence_id(0)
            .set_template_length(tlen)
            .set_cigar(cigar)
            .set_sequence(Sequence::from(seq.to_vec()));
        if let Some(pos) = start_1 {
            builder = builder.set_alignment_start(Position::try_from(pos).unwrap());
        }
        if let Some(mq) = MappingQuality::new(mapq) {
            builder = builder.set_mapping_quality(mq);
        }
        builder.build()
    }

    fn test_target() -> TargetContig {
        TargetContig {
            header_ref_id: 0,
            length: 1000,
            bin_offset: 0,
            role: ContigRole::Autosomal,
        }
    }

    fn test_filters(
        min_mapq: u8,
        require_proper_pair: bool,
        collect_bands: bool,
        collect_motifs: bool,
        se_fragment_length: usize,
    ) -> FilterSpec {
        FilterSpec {
            min_mapq,
            require_proper_pair,
            exclude_duplicates: true,
            exclude_secondary: true,
            exclude_supplementary: true,
            exclude_unmapped: true,
            collect_bands,
            collect_motifs,
            se_fragment_length,
        }
    }

    #[test]
    fn bam_nibble_and_ascii_record_paths_match_identically() {
        let len_1000 = NonZeroUsize::try_from(1000).unwrap();
        let header = sam::Header::builder()
            .add_reference_sequence("chr1", Map::<ReferenceSequence>::new(len_1000))
            .build();
        let proper_fwd = Flags::SEGMENTED | Flags::PROPERLY_SEGMENTED | Flags::FIRST_SEGMENT;
        let proper_rev = Flags::SEGMENTED
            | Flags::PROPERLY_SEGMENTED
            | Flags::LAST_SEGMENT
            | Flags::REVERSE_COMPLEMENTED;

        let m9 = [(CigarKind::Match, 9)];
        let m4 = [(CigarKind::Match, 4)];
        let sc_m = [(CigarKind::SoftClip, 2), (CigarKind::Match, 6)];
        let records = vec![
            make_record(proper_fwd, Some(10), 60, 140, &m9, b"CCGGATNCA"),
            make_record(proper_rev, Some(141), 60, -140, &m9, b"TGNATCCGG"),
            make_record(proper_fwd, Some(220), 30, 185, &sc_m, b"AACCGGTT"),
            make_record(
                Flags::empty(),
                Some(410),
                40,
                0,
                &[(CigarKind::Match, 7)],
                b"ACGTACG",
            ),
            make_record(
                Flags::REVERSE_COMPLEMENTED,
                Some(520),
                40,
                0,
                &[(CigarKind::Match, 8)],
                b"TTGCACGT",
            ),
            make_record(Flags::UNMAPPED, None, 0, 0, &[], b"ACGT"),
            make_record(Flags::SECONDARY, Some(50), 60, 0, &m4, b"ACGT"),
            make_record(Flags::DUPLICATE, Some(60), 60, 0, &m4, b"ACGT"),
            make_record(Flags::empty(), Some(70), 5, 0, &m4, b"ACGT"),
        ];

        let mut bam_bytes = Vec::new();
        {
            let mut writer = bam::io::Writer::new(&mut bam_bytes);
            writer.write_header(&header).unwrap();
            for rec in &records {
                writer.write_alignment_record(&header, rec).unwrap();
            }
            writer.try_finish().unwrap();
        }

        let target = test_target();
        let filters = test_filters(10, true, true, true, 120);

        let mut genome_bam = PreallocatedGenomeBins::new(10, true, true).unwrap();
        let mut reader = bam::io::Reader::new(bam_bytes.as_slice());
        reader.read_header().unwrap();
        let mut bam_rec = bam::Record::default();
        let mut summary_bam = WorkerSummary::default();
        {
            let mut acc_bam = TileAccumulator::new(0, 0, genome_bam.as_full_slices());
            while reader.read_record(&mut bam_rec).unwrap() != 0 {
                process_record(
                    &bam_rec,
                    &target,
                    100,
                    filters,
                    Some((0, 600)),
                    &mut acc_bam,
                )
                .unwrap();
            }
            summary_bam.absorb(acc_bam.into_scalar_summary());
        }

        let mut genome_ascii = PreallocatedGenomeBins::new(10, true, true).unwrap();
        let mut summary_ascii = WorkerSummary::default();
        {
            let mut acc_ascii = TileAccumulator::new(0, 0, genome_ascii.as_full_slices());
            for rec in &records {
                process_record(rec, &target, 100, filters, Some((0, 600)), &mut acc_ascii)
                    .unwrap();
            }
            summary_ascii.absorb(acc_ascii.into_scalar_summary());
        }

        for raw_seq in [
            &b""[..],
            &b"G"[..],
            &b"ACG"[..],
            &b"ACGT"[..],
            &b"ACGTA"[..],
            &b"CCGGATNCA"[..],
            &b"TGNATCCGG"[..],
        ] {
            let cseq = super::CramSeq::from_ascii_iter(raw_seq.iter().copied());
            let aseq = super::AsciiBases(raw_seq);
            assert_eq!(super::gc_fraction(&cseq), super::gc_fraction(&aseq));
            for is_rev in [false, true] {
                assert_eq!(
                    extract_motif(&cseq, is_rev, true, true),
                    extract_motif(&aseq, is_rev, true, true)
                );
            }
        }

        let out_bam = genome_bam.finalize(summary_bam);
        let out_ascii = genome_ascii.finalize(summary_ascii);

        assert_eq!(out_bam.count, out_ascii.count);
        assert_eq!(out_bam.paired_count, out_ascii.paired_count);
        assert_eq!(out_bam.frag_len_sum, out_ascii.frag_len_sum);
        assert_eq!(out_bam.short_frag_count, out_ascii.short_frag_count);
        assert_eq!(out_bam.endpoint_count, out_ascii.endpoint_count);
        assert_eq!(out_bam.mapq_sum, out_ascii.mapq_sum);
        assert_eq!(out_bam.frag_gc_sum, out_ascii.frag_gc_sum);
        assert_eq!(out_bam.frag_bands, out_ascii.frag_bands);
        assert_eq!(out_bam.motif_groups, out_ascii.motif_groups);
        assert_eq!(out_bam.hist_autosomal, out_ascii.hist_autosomal);
        assert_eq!(out_bam.motif_counts, out_ascii.motif_counts);
        assert_eq!(out_bam.paired_end, out_ascii.paired_end);

        let motifs = out_bam.motif_groups.as_ref().expect("motifs enabled");
        for bin in 0..10 {
            let bin_motif_sum: u32 = motifs[bin * NUM_MOTIF_GROUPS..(bin + 1) * NUM_MOTIF_GROUPS]
                .iter()
                .sum();
            assert!(bin_motif_sum <= out_bam.endpoint_count[bin]);
        }
        let mut group_from_global = [0u64; NUM_MOTIF_GROUPS];
        for (m, &cnt) in out_bam.motif_counts.iter().enumerate() {
            group_from_global[usize::from(MOTIF_DINUC_LUT[m >> 4])] += cnt;
        }
        for (g, &expected_cnt) in group_from_global.iter().enumerate() {
            let group_from_bins: u64 = (0..10)
                .map(|bin| u64::from(motifs[bin * NUM_MOTIF_GROUPS + g]))
                .sum();
            assert_eq!(group_from_bins, expected_cnt);
        }
        assert_eq!(
            (
                out_bam.qc.reads_seen,
                out_bam.qc.reads_kept,
                out_bam.qc.mate_dedup_skipped,
                out_bam.qc.reads_filtered
            ),
            (9, 4, 1, 4)
        );
        assert_eq!(
            (
                out_bam.qc.reads_kept,
                out_bam.qc.reads_filtered,
                out_bam.qc.mate_dedup_skipped
            ),
            (
                out_ascii.qc.reads_kept,
                out_ascii.qc.reads_filtered,
                out_ascii.qc.mate_dedup_skipped
            )
        );
    }

    #[test]
    fn improper_pair_motif_gating_is_symmetric_and_saturates_large_tlen() {
        let target = test_target();
        let improper_fwd = Flags::SEGMENTED | Flags::FIRST_SEGMENT;
        let improper_rev = Flags::SEGMENTED | Flags::LAST_SEGMENT | Flags::REVERSE_COMPLEMENTED;
        let m8 = [(CigarKind::Match, 8)];
        let r_fwd = make_record(improper_fwd, Some(100), 60, i32::MAX, &m8, b"CCCCAAAA");
        let r_rev = make_record(improper_rev, Some(200), 60, -140, &m8, b"TTTTGGGG");

        let filters = test_filters(1, false, false, true, 0);
        let mut genome = PreallocatedGenomeBins::new(10, false, true).unwrap();
        let mut summary = WorkerSummary::default();
        {
            let mut acc = TileAccumulator::new(0, 0, genome.as_full_slices());
            process_record(&r_fwd, &target, 100, filters, None, &mut acc).unwrap();
            process_record(&r_rev, &target, 100, filters, None, &mut acc).unwrap();
            summary.absorb(acc.into_scalar_summary());
        }
        let out = genome.finalize(summary);

        // Both CCCC (0b01_01_01_01 = 85) on forward and revcomp(GGGG) = CCCC (85) on reverse
        // must be counted symmetrically when require_proper_pair is false.
        assert_eq!(out.motif_counts[85], 2);
        // Large i32::MAX tlen clamps midpoint to last bin without overflow; 5' endpoints stay at each mate's cleavage bin.
        assert_eq!(out.count[9], 1);
        assert_eq!(out.mapq_sum[9], 60);
        assert_eq!(out.endpoint_count[0], 1);
        assert_eq!(out.endpoint_count[2], 1);
        assert_eq!(out.endpoint_count[9], 0);
        let motifs = out.motif_groups.as_ref().expect("motifs enabled");
        assert_eq!(motifs[0], 1);
        assert_eq!(motifs[2 * NUM_MOTIF_GROUPS], 1);
    }

    #[test]
    fn tlen_zero_pairs_under_improper_pair_keep_first_mate_only() {
        let target = test_target();
        let m8 = [(CigarKind::Match, 8)];
        let r1 = make_record(
            Flags::SEGMENTED | Flags::FIRST_SEGMENT,
            Some(101),
            60,
            0,
            &m8,
            b"ACGTACGT",
        );
        let r2 = make_record(
            Flags::SEGMENTED | Flags::LAST_SEGMENT,
            Some(201),
            60,
            0,
            &m8,
            b"TGCATGCA",
        );
        let r3 = make_record(
            Flags::SEGMENTED | Flags::LAST_SEGMENT | Flags::MATE_UNMAPPED,
            Some(301),
            60,
            0,
            &m8,
            b"GGGGCCCC",
        );
        let filters = test_filters(1, false, true, false, 0);
        let mut genome = PreallocatedGenomeBins::new(10, true, false).unwrap();
        let mut summary = WorkerSummary::default();
        {
            let mut acc = TileAccumulator::new(0, 0, genome.as_full_slices());
            process_record(&r1, &target, 100, filters, None, &mut acc).unwrap();
            process_record(&r2, &target, 100, filters, None, &mut acc).unwrap();
            process_record(&r3, &target, 100, filters, None, &mut acc).unwrap();
            summary.absorb(acc.into_scalar_summary());
        }
        let out = genome.finalize(summary);

        assert_eq!(out.qc.reads_kept, 2);
        assert_eq!(out.qc.mate_dedup_skipped, 1);
        assert_eq!(out.count[1], 1);
        assert_eq!(out.count[2], 0);
        assert_eq!(out.count[3], 1);
        assert_eq!(out.mapq_sum[1], 60);
        assert_eq!(out.mapq_sum[2], 0);
        assert_eq!(out.mapq_sum[3], 60);
        assert!(out.motif_groups.is_none());
    }

    #[test]
    fn mapq_normalization_handles_missing_255_cap_60_and_midpoint_overflow() {
        let target = test_target();
        let m8 = [(CigarKind::Match, 8)];
        let proper_fwd = Flags::SEGMENTED | Flags::PROPERLY_SEGMENTED | Flags::FIRST_SEGMENT;
        let filters = test_filters(0, false, false, false, 0);
        let recs = [
            make_record(Flags::empty(), Some(10), 255, 0, &m8, b"ACGTACGT"),
            make_record(Flags::empty(), Some(20), 120, 0, &m8, b"ACGTACGT"),
            make_record(Flags::empty(), Some(30), 25, 0, &m8, b"ACGTACGT"),
            make_record(Flags::empty(), Some(40), 0, 0, &m8, b"ACGTACGT"),
            // Midpoint crosses from tile 0 ([0, 500)) into tile 1 bin 5 (start_0=450, tlen=200 => p=550).
            make_record(proper_fwd, Some(451), 255, 200, &m8, b"ACGTACGT"),
        ];
        let mut genome = PreallocatedGenomeBins::new(10, false, false).unwrap();
        let specs = [
            TileSpec {
                tile_idx: 0,
                target_idx: 0,
                tile_start: 0,
                tile_end: 500,
                local_bin_start: 0,
                local_n_bins: 5,
            },
            TileSpec {
                tile_idx: 1,
                target_idx: 0,
                tile_start: 500,
                tile_end: 1000,
                local_bin_start: 5,
                local_n_bins: 5,
            },
        ];
        let mut summary = WorkerSummary::default();
        for (t, slices) in genome.split_lpt_jobs(&specs) {
            let mut acc = TileAccumulator::new(t.tile_idx, t.local_bin_start, slices);
            for rec in &recs {
                process_record(
                    rec,
                    &target,
                    100,
                    filters,
                    Some((t.tile_start, t.tile_end)),
                    &mut acc,
                )
                .unwrap();
            }
            summary.absorb(acc.into_scalar_summary());
        }
        let out = genome.finalize(summary);
        assert_eq!(out.count[0], 4);
        assert_eq!(out.mapq_sum[0], 60 + 60 + 25);
        assert_eq!(out.count[5], 1);
        assert_eq!(out.mapq_sum[5], 60);
    }

    #[test]
    fn out_of_range_alignment_start_matches_between_single_and_multi_thread_tiles() {
        let target = test_target();
        let filters = test_filters(1, false, false, false, 0);
        // 1-based start 1001 => 0-based start_0 == 1000 == target.length (out of bounds).
        let oob = make_record(
            Flags::empty(),
            Some(1001),
            60,
            0,
            &[(CigarKind::Match, 8)],
            b"ACGTACGT",
        );

        let mut genome_seq = PreallocatedGenomeBins::new(10, false, false).unwrap();
        let mut acc_seq = TileAccumulator::new(0, 0, genome_seq.as_full_slices());
        process_record(&oob, &target, 100, filters, None, &mut acc_seq).unwrap();

        let mut genome_single = PreallocatedGenomeBins::new(10, false, false).unwrap();
        let mut acc_single_tile = TileAccumulator::new(0, 0, genome_single.as_full_slices());
        process_record(
            &oob,
            &target,
            100,
            filters,
            Some((0, target.length)),
            &mut acc_single_tile,
        )
        .unwrap();

        let mut genome_multi = PreallocatedGenomeBins::new(10, false, false).unwrap();
        let specs = [
            TileSpec {
                tile_idx: 0,
                target_idx: 0,
                tile_start: 0,
                tile_end: 500,
                local_bin_start: 0,
                local_n_bins: 5,
            },
            TileSpec {
                tile_idx: 1,
                target_idx: 0,
                tile_start: 500,
                tile_end: target.length,
                local_bin_start: 5,
                local_n_bins: 5,
            },
        ];
        let mut summary_multi = WorkerSummary::default();
        for (t, slices) in genome_multi.split_lpt_jobs(&specs) {
            let mut acc_tile = TileAccumulator::new(t.tile_idx, t.local_bin_start, slices);
            process_record(
                &oob,
                &target,
                100,
                filters,
                Some((t.tile_start, t.tile_end)),
                &mut acc_tile,
            )
            .unwrap();
            summary_multi.absorb(acc_tile.into_scalar_summary());
        }
        let out_multi = genome_multi.finalize(summary_multi);

        assert_eq!(acc_seq.qc.reads_seen, 1);
        assert_eq!(acc_seq.qc.filter_no_start, 1);
        assert_eq!(acc_seq.qc.reads_filtered, 1);
        assert_eq!(acc_single_tile.qc.reads_seen, acc_seq.qc.reads_seen);
        assert_eq!(
            acc_single_tile.qc.filter_no_start,
            acc_seq.qc.filter_no_start
        );
        assert_eq!(acc_single_tile.qc.reads_filtered, acc_seq.qc.reads_filtered);
        assert_eq!(out_multi.qc.reads_seen, acc_seq.qc.reads_seen);
        assert_eq!(out_multi.qc.filter_no_start, acc_seq.qc.filter_no_start);
        assert_eq!(out_multi.qc.reads_filtered, acc_seq.qc.reads_filtered);
    }

    #[test]
    fn cram_motif_only_matches_full_scan_and_clipped_dup_mate_skips_seq_decode() {
        for raw_seq in [
            &b""[..],
            &b"A"[..],
            &b"ACG"[..],
            &b"ACGT"[..],
            &b"CCGGATNCA"[..],
            &b"TGNATCCGG"[..],
            &b"ACGTNNNN"[..],
            &b"NNNNACGT"[..],
        ] {
            let full = super::CramSeq::from_ascii_iter(raw_seq.iter().copied());
            for is_rev in [false, true] {
                assert_eq!(
                    super::CramSeq::motif_only_from_ascii_iter(raw_seq.iter().copied(), is_rev),
                    extract_motif(&full, is_rev, true, true),
                    "mismatch for seq={:?} is_rev={is_rev}",
                    String::from_utf8_lossy(raw_seq)
                );
            }
        }

        struct PanicOnSeq<'a>(&'a sam::alignment::RecordBuf);
        impl super::AlignmentRecord for PanicOnSeq<'_> {
            type Seq<'a>
                = super::AsciiBases<'a>
            where
                Self: 'a;
            fn alignment_start_0(&self) -> Result<Option<usize>, String> {
                self.0.alignment_start_0()
            }
            fn flags(&self) -> Result<Flags, String> {
                Ok(self.0.flags())
            }
            fn mapq(&self) -> Result<u8, String> {
                self.0.mapq()
            }
            fn template_length(&self) -> Result<i32, String> {
                Ok(self.0.template_length())
            }
            fn cigar_summary(&self) -> Result<(usize, bool, bool), String> {
                self.0.cigar_summary()
            }
            fn seq(&self) -> Self::Seq<'_> {
                panic!("seq() must not be decoded for a clipped dup mate")
            }
        }

        let target = test_target();
        let filters = test_filters(1, false, false, true, 0);
        let clipped_r2 = make_record(
            Flags::SEGMENTED | Flags::LAST_SEGMENT | Flags::REVERSE_COMPLEMENTED,
            Some(100),
            60,
            -140,
            &[(CigarKind::Match, 6), (CigarKind::SoftClip, 2)],
            b"ACGTACGT",
        );
        let wrapped = PanicOnSeq(&clipped_r2);
        let mut genome = PreallocatedGenomeBins::new(10, false, true).unwrap();
        let mut acc = TileAccumulator::new(0, 0, genome.as_full_slices());
        process_record(&wrapped, &target, 100, filters, None, &mut acc).unwrap();
        let mut summary = WorkerSummary::default();
        summary.absorb(acc.into_scalar_summary());
        let out = genome.finalize(summary);
        assert_eq!(out.qc.mate_dedup_skipped, 1);
        assert_eq!(out.qc.reads_kept, 0);
        assert_eq!(out.endpoint_count[1], 1);
        assert!(out.motif_counts.iter().all(|&c| c == 0));
    }
}
