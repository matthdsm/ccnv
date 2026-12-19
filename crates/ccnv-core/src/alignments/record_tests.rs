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
