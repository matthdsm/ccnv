use super::record::SeqAccess;

pub(crate) const NUM_MOTIF_GROUPS: usize = 8;

/// Lookup table mapping 4-bit 5' dinucleotide index `(m >> 4)` (`A=0, C=1, G=2, T=3`)
/// to the 8 symmetric cleavage-motif groups:
/// `0: CC`, `1: CA`, `2: CT`, `3: CG`, `4: AA/AT`, `5: AC/AG`, `6: G*`, `7: T*`.
pub(crate) const MOTIF_DINUC_LUT: [u8; 16] = [
    4, // AA
    5, // AC
    5, // AG
    4, // AT
    1, // CA
    0, // CC
    3, // CG
    2, // CT
    6, // GA
    6, // GC
    6, // GG
    6, // GT
    7, // TA
    7, // TC
    7, // TG
    7, // TT
];

#[inline(always)]
pub(super) fn extract_motif<S: SeqAccess>(
    seq: &S,
    is_reverse: bool,
    first_cigar_match: bool,
    last_cigar_match: bool,
) -> Option<u8> {
    let n = seq.len();
    let valid_end = if is_reverse {
        last_cigar_match
    } else {
        first_cigar_match
    };
    if n < 4 || !valid_end {
        return None;
    }
    let (b0, b1, b2, b3) = if !is_reverse {
        (
            seq.base2_at(0),
            seq.base2_at(1),
            seq.base2_at(2),
            seq.base2_at(3),
        )
    } else {
        (
            seq.base2_at(n - 1),
            seq.base2_at(n - 2),
            seq.base2_at(n - 3),
            seq.base2_at(n - 4),
        )
    };
    if (b0 | b1 | b2 | b3) & 0x80 != 0 {
        return None;
    }
    let packed = (b0 << 6) | (b1 << 4) | (b2 << 2) | b3;
    Some(if is_reverse { packed ^ 0xff } else { packed })
}

#[cfg(test)]
mod tests {
    use super::{MOTIF_DINUC_LUT, NUM_MOTIF_GROUPS, extract_motif};
    use crate::alignments::record::AsciiBases;

    fn revcomp_base(b: u8) -> u8 {
        match b {
            b'A' => b'T',
            b'C' => b'G',
            b'G' => b'C',
            b'T' => b'A',
            _ => unreachable!("unexpected base"),
        }
    }

    #[test]
    fn motif_dinuc_lut_partitions_all_16_dinucleotides_for_forward_and_reverse_strands() {
        let expected: [([u8; 2], u8); 16] = [
            (*b"CC", 0),
            (*b"CA", 1),
            (*b"CT", 2),
            (*b"CG", 3),
            (*b"AA", 4),
            (*b"AT", 4),
            (*b"AC", 5),
            (*b"AG", 5),
            (*b"GA", 6),
            (*b"GC", 6),
            (*b"GG", 6),
            (*b"GT", 6),
            (*b"TA", 7),
            (*b"TC", 7),
            (*b"TG", 7),
            (*b"TT", 7),
        ];

        assert!(
            MOTIF_DINUC_LUT
                .iter()
                .all(|&g| usize::from(g) < NUM_MOTIF_GROUPS)
        );

        let mut seen_groups = [0usize; NUM_MOTIF_GROUPS];
        for (dinuc, expected_group) in expected {
            // Forward read: 5' cleavage end is at index 0..4 (`<dinuc>AC`).
            let fwd_seq = [dinuc[0], dinuc[1], b'A', b'C', b'T', b'G'];
            let fwd_motif =
                extract_motif(&AsciiBases(&fwd_seq), false, true, false).expect("forward motif");
            let fwd_group = MOTIF_DINUC_LUT[usize::from(fwd_motif >> 4)];
            assert_eq!(fwd_group, expected_group, "forward dinuc {dinuc:?}");

            // Reverse read: 5' cleavage end is revcomp of trailing 4 bases (`GT<rc(dinuc[1])><rc(dinuc[0])>`).
            let rev_seq = [
                b'C',
                b'A',
                b'G',
                b'T',
                revcomp_base(dinuc[1]),
                revcomp_base(dinuc[0]),
            ];
            let rev_motif =
                extract_motif(&AsciiBases(&rev_seq), true, false, true).expect("reverse motif");
            assert_eq!(rev_motif, fwd_motif, "revcomp symmetry for {dinuc:?}");
            let rev_group = MOTIF_DINUC_LUT[usize::from(rev_motif >> 4)];
            assert_eq!(rev_group, expected_group, "reverse dinuc {dinuc:?}");

            seen_groups[usize::from(expected_group)] += 1;
        }
        assert_eq!(seen_groups, [1, 1, 1, 1, 2, 2, 4, 4]);
    }

    #[test]
    fn extract_motif_rejects_short_clipped_or_ambiguous_ends() {
        assert_eq!(extract_motif(&AsciiBases(b"ACG"), false, true, true), None);
        assert_eq!(
            extract_motif(&AsciiBases(b"ACGT"), false, false, true),
            None
        );
        assert_eq!(extract_motif(&AsciiBases(b"ACGT"), true, true, false), None);
        assert_eq!(extract_motif(&AsciiBases(b"ANCT"), false, true, true), None);
        assert_eq!(extract_motif(&AsciiBases(b"ACNT"), true, true, true), None);
    }
}
