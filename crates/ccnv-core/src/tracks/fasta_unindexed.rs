use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

use numpy::{PyArray1, PyArray2, PyArrayMethods};
use pyo3::prelude::*;

use crate::covariate_error;

use super::NUM_GC_QUANTILES;
use super::fasta::{
    BinGcWindowState, FASTA_BASE_LUT, FASTA_WINDOW_BYTES, FastaEvent, SLIDING_GC_WINDOW_BP,
    stream_fasta_reader,
};

type UnindexedFastaGcOutput = (Vec<(String, usize)>, Vec<u32>, Vec<u32>, Vec<u32>, usize);

struct StreamingContigState {
    name: String,
    pos: u64,
    bin_pos: u32,
    win: BinGcWindowState,
}

impl StreamingContigState {
    fn new(name: String) -> Self {
        Self {
            name,
            pos: 0,
            bin_pos: 0,
            win: BinGcWindowState::new(),
        }
    }
}

fn push_streaming_bin(
    win: &mut BinGcWindowState,
    bin_pos: &mut u32,
    total_bins: &mut usize,
    gc_bases: &mut Vec<u32>,
    valid_bases: &mut Vec<u32>,
    gc_quantile_counts: &mut Vec<u32>,
) -> Result<(), String> {
    let next_bins = total_bins
        .checked_add(1)
        .ok_or_else(|| "total bin count overflow".to_owned())?;
    next_bins
        .checked_mul(NUM_GC_QUANTILES)
        .ok_or_else(|| "bin buffer size overflow".to_owned())?;
    *total_bins = next_bins;
    gc_bases.push(win.bin_gc);
    valid_bases.push(win.bin_valid);
    gc_quantile_counts.extend_from_slice(&win.win_counts);
    win.reset();
    *bin_pos = 0;
    Ok(())
}

fn finish_streaming_contig(
    mut st: StreamingContigState,
    full_eff_win: usize,
    contigs: &mut Vec<(String, usize)>,
    total_bins: &mut usize,
    gc_bases: &mut Vec<u32>,
    valid_bases: &mut Vec<u32>,
    gc_quantile_counts: &mut Vec<u32>,
) -> Result<(), String> {
    let clen = usize::try_from(st.pos).map_err(|_| "contig length overflow".to_owned())?;
    if st.bin_pos > 0 {
        st.win.flush_short_trailing_window(full_eff_win);
        push_streaming_bin(
            &mut st.win,
            &mut st.bin_pos,
            total_bins,
            gc_bases,
            valid_bases,
            gc_quantile_counts,
        )?;
    }
    contigs.push((st.name, clen));
    Ok(())
}

pub(super) fn scan_unindexed_all_contigs_reader<R: BufRead>(
    reader: &mut R,
    path: &Path,
    bin_size: u32,
) -> Result<UnindexedFastaGcOutput, String> {
    let full_eff_win = (bin_size as usize).clamp(1, SLIDING_GC_WINDOW_BP);
    let mut contigs: Vec<(String, usize)> = Vec::new();
    let mut gc_bases: Vec<u32> = Vec::new();
    let mut valid_bases: Vec<u32> = Vec::new();
    let mut gc_quantile_counts: Vec<u32> = Vec::new();
    let mut total_bins = 0usize;
    let mut cur: Option<StreamingContigState> = None;

    stream_fasta_reader(reader, path, |event| {
        match event {
            FastaEvent::Header(name) => {
                if let Some(prev) = cur.take() {
                    finish_streaming_contig(
                        prev,
                        full_eff_win,
                        &mut contigs,
                        &mut total_bins,
                        &mut gc_bases,
                        &mut valid_bases,
                        &mut gc_quantile_counts,
                    )?;
                }
                cur = Some(StreamingContigState::new(name.to_owned()));
            }
            FastaEvent::Bases(bytes) => {
                if let Some(st) = cur.as_mut() {
                    for &byte in bytes {
                        let code = FASTA_BASE_LUT[usize::from(byte)];
                        if code == 0 {
                            continue;
                        }
                        st.win.observe_base(code, full_eff_win);
                        st.pos += 1;
                        st.bin_pos += 1;
                        if st.bin_pos == bin_size {
                            push_streaming_bin(
                                &mut st.win,
                                &mut st.bin_pos,
                                &mut total_bins,
                                &mut gc_bases,
                                &mut valid_bases,
                                &mut gc_quantile_counts,
                            )?;
                        }
                    }
                }
            }
        }
        Ok(())
    })?;

    if let Some(last) = cur.take() {
        finish_streaming_contig(
            last,
            full_eff_win,
            &mut contigs,
            &mut total_bins,
            &mut gc_bases,
            &mut valid_bases,
            &mut gc_quantile_counts,
        )?;
    }

    Ok((
        contigs,
        gc_bases,
        valid_bases,
        gc_quantile_counts,
        total_bins,
    ))
}

#[pyfunction]
#[pyo3(signature = (fasta_path, bin_size))]
#[allow(clippy::type_complexity)]
pub(crate) fn scan_fasta_gc_unindexed<'py>(
    py: Python<'py>,
    fasta_path: &str,
    bin_size: isize,
) -> PyResult<(
    Vec<(String, usize)>,
    Bound<'py, PyArray1<u32>>,
    Bound<'py, PyArray1<u32>>,
    Bound<'py, PyArray2<u32>>,
)> {
    if bin_size <= 0 {
        return Err(covariate_error("bin_size must be a positive integer"));
    }
    let bsize_u32 = u32::try_from(bin_size).map_err(|_| {
        covariate_error(format!(
            "bin_size must be at most {} (got {bin_size})",
            u32::MAX
        ))
    })?;
    let p = PathBuf::from(fasta_path);

    let (pairs, gc_vec, vb_vec, gq_vec, total_bins) = py
        .detach(|| -> Result<UnindexedFastaGcOutput, String> {
            if !p.is_file() {
                return Err(format!("FASTA not found: {}", p.display()));
            }
            let file = File::open(&p)
                .map_err(|e| format!("failed to open FASTA {}: {e}", p.display()))?;
            let mut reader = BufReader::with_capacity(FASTA_WINDOW_BYTES, file);
            scan_unindexed_all_contigs_reader(&mut reader, &p, bsize_u32)
        })
        .map_err(covariate_error)?;

    let gc_arr = PyArray1::from_vec(py, gc_vec);
    let vb_arr = PyArray1::from_vec(py, vb_vec);
    let gq_arr = PyArray1::from_vec(py, gq_vec).reshape([total_bins, NUM_GC_QUANTILES])?;
    Ok((pairs, gc_arr, vb_arr, gq_arr))
}

#[cfg(test)]
mod tests {
    use std::io::{BufReader, Cursor};
    use std::path::Path;

    use super::{NUM_GC_QUANTILES, scan_unindexed_all_contigs_reader};

    #[test]
    fn single_pass_unindexed_preserves_empty_contigs_and_short_trailing_bins() {
        let mut raw = Vec::new();
        raw.extend_from_slice(b">chrEmpty\n>chr1 desc\n");
        raw.extend_from_slice(&b"GA".repeat(250));
        raw.extend_from_slice(b"\n");
        raw.extend_from_slice(&b"GGCC".repeat(25));
        raw.extend_from_slice(b"\n>chrTailZero\n");

        for cap in [3, 17, 4096] {
            let mut rdr = BufReader::with_capacity(cap, Cursor::new(&raw[..]));
            let (pairs, gb, vb, gqc, n_bins) =
                scan_unindexed_all_contigs_reader(&mut rdr, Path::new("stream.fa"), 500).unwrap();
            assert_eq!(
                pairs,
                vec![
                    ("chrEmpty".to_owned(), 0),
                    ("chr1".to_owned(), 600),
                    ("chrTailZero".to_owned(), 0),
                ]
            );
            assert_eq!(n_bins, 2);
            assert_eq!(gb, vec![250, 100]);
            assert_eq!(vb, vec![500, 100]);
            // Bin 0 (500 bp of alternating GC => 0.50 => quantile 5) emits 301 windows.
            assert_eq!(gqc[5], 301);
            // Bin 1 (100 bp < 200 bp of 100% GC => quantile 7) flushes 1 trailing window.
            assert_eq!(gqc[NUM_GC_QUANTILES + 7], 1);
        }
    }
}
