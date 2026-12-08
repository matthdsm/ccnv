mod bigwig;
mod fasta;
mod fasta_unindexed;

pub(crate) use self::bigwig::scan_bigwig_means;
pub(crate) use self::fasta::{read_fasta_contigs_core, scan_fasta_gc_counts};
pub(crate) use self::fasta_unindexed::scan_fasta_gc_unindexed;

pub(super) const NUM_GC_QUANTILES: usize = 8;

pub(super) fn checked_contig_bins(
    contig_len: u64,
    bin_size: u64,
    elements_per_bin: usize,
) -> Result<(usize, usize), String> {
    let n_bins = usize::try_from(contig_len.div_ceil(bin_size))
        .map_err(|_| "bin count overflow".to_owned())?;
    let total_elems = n_bins
        .checked_mul(elements_per_bin)
        .ok_or_else(|| "bin buffer size overflow".to_owned())?;
    Ok((n_bins, total_elems))
}

pub(super) fn validate_contig_specs(
    contigs: Vec<(String, isize)>,
    bin_size: u64,
    elements_per_bin: usize,
) -> Result<(Vec<(String, usize)>, usize), String> {
    let mut checked = Vec::with_capacity(contigs.len());
    let mut total_bins = 0usize;
    for (cname, clen) in contigs {
        if clen <= 0 {
            return Err(format!("contig {cname} length must be positive"));
        }
        let clen_usize = clen as usize;
        let (n_bins, _) = checked_contig_bins(clen_usize as u64, bin_size, elements_per_bin)?;
        total_bins = total_bins
            .checked_add(n_bins)
            .ok_or_else(|| "total bin count overflow".to_owned())?;
        checked.push((cname, clen_usize));
    }
    total_bins
        .checked_mul(elements_per_bin)
        .ok_or_else(|| "bin buffer size overflow".to_owned())?;
    Ok((checked, total_bins))
}

#[cfg(test)]
mod tests {
    use super::{NUM_GC_QUANTILES, validate_contig_specs};

    #[test]
    fn validate_contig_specs_rejects_non_positive_and_overflow() {
        let err_neg = validate_contig_specs(vec![("chr1".to_owned(), 0)], 10, 1).unwrap_err();
        assert!(err_neg.contains("length must be positive"));

        let huge = isize::MAX;
        let err_mul = validate_contig_specs(vec![("chr1".to_owned(), huge)], 1, NUM_GC_QUANTILES)
            .unwrap_err();
        assert!(err_mul.contains("overflow"), "unexpected error: {err_mul}");

        let max_single = (usize::MAX / NUM_GC_QUANTILES) as isize;
        let err_agg_mul = validate_contig_specs(
            vec![("chr1".to_owned(), max_single), ("chr2".to_owned(), 1)],
            1,
            NUM_GC_QUANTILES,
        )
        .unwrap_err();
        assert!(
            err_agg_mul.contains("buffer size overflow"),
            "unexpected error: {err_agg_mul}"
        );

        let half = (usize::MAX / 2) as isize;
        let err_agg_add = validate_contig_specs(
            vec![
                ("chr1".to_owned(), half),
                ("chr2".to_owned(), half),
                ("chr3".to_owned(), 2),
            ],
            1,
            1,
        )
        .unwrap_err();
        assert!(
            err_agg_add.contains("total bin count overflow"),
            "unexpected error: {err_agg_add}"
        );
    }
}
