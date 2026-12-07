mod bigwig;

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use noodles::fasta;
use numpy::{PyArray1, PyArray2, PyArrayMethods};
use pyo3::prelude::*;
use rayon::prelude::*;

pub(crate) use self::bigwig::scan_bigwig_means;
use crate::{ContigLookup, covariate_error, normalize_chr_name};

const NUM_GC_QUANTILES: usize = 8;
const FASTA_WINDOW_BYTES: usize = 16 * 1024 * 1024;
const PARALLEL_FASTA_WINDOW_BYTES: usize = 2 * 1024 * 1024;
const SLIDING_GC_WINDOW_BP: usize = 200;
const _: () = assert!(crate::GC_QUANTILE_EDGES_ARR.len() == NUM_GC_QUANTILES + 1);

const FASTA_BASE_LUT: [u8; 256] = build_fasta_base_lut();

const fn build_fasta_base_lut() -> [u8; 256] {
    // 0: whitespace / newline (ignored in sequence coordinates)
    // 1: G/C (valid=1, gc=1)
    // 2: A/T/U (valid=1, gc=0)
    // 3: N / IUPAC ambiguity (valid=0, gc=0, advances coordinate)
    let mut lut = [3u8; 256];
    lut[b'\n' as usize] = 0;
    lut[b'\r' as usize] = 0;
    lut[b' ' as usize] = 0;
    lut[b'\t' as usize] = 0;
    lut[b'G' as usize] = 1;
    lut[b'g' as usize] = 1;
    lut[b'C' as usize] = 1;
    lut[b'c' as usize] = 1;
    lut[b'A' as usize] = 2;
    lut[b'a' as usize] = 2;
    lut[b'T' as usize] = 2;
    lut[b't' as usize] = 2;
    lut[b'U' as usize] = 2;
    lut[b'u' as usize] = 2;
    lut
}

#[inline]
fn gc_quantile_bin(gc: f64) -> usize {
    for q in 0..(NUM_GC_QUANTILES - 1) {
        if gc < crate::GC_QUANTILE_EDGES_ARR[q + 1] {
            return q;
        }
    }
    NUM_GC_QUANTILES - 1
}

struct ContigBinScanner {
    contig_len: u64,
    max_pos: u64,
    bin_size: u64,
    n_bins: usize,
    pos: u64,
    stopped: bool,
    cur_bin: usize,
    cur_bin_end: u64,
    cur_eff_win: usize,
    bin_gc: u64,
    bin_valid: u64,
    ring_gc: [u8; SLIDING_GC_WINDOW_BP],
    ring_valid: [u8; SLIDING_GC_WINDOW_BP],
    ring_idx: usize,
    ring_filled: usize,
    win_gc: u16,
    win_valid: u16,
    win_counts: [u64; NUM_GC_QUANTILES],
    gc_bases: Vec<u32>,
    valid_bases: Vec<u32>,
    gc_quantile_counts: Vec<u32>,
}

impl ContigBinScanner {
    fn new(contig_len: u64, bin_size: u64) -> Self {
        Self::with_max_pos(contig_len, contig_len, bin_size)
    }

    fn with_max_pos(contig_len: u64, max_pos: u64, bin_size: u64) -> Self {
        let n_bins = contig_len.div_ceil(bin_size) as usize;
        let first_end = bin_size.min(contig_len);
        let first_eff_win = (first_end as usize).clamp(1, SLIDING_GC_WINDOW_BP);
        Self {
            contig_len,
            max_pos: max_pos.min(contig_len),
            bin_size,
            n_bins,
            pos: 0,
            stopped: false,
            cur_bin: 0,
            cur_bin_end: first_end,
            cur_eff_win: first_eff_win,
            bin_gc: 0,
            bin_valid: 0,
            ring_gc: [0u8; SLIDING_GC_WINDOW_BP],
            ring_valid: [0u8; SLIDING_GC_WINDOW_BP],
            ring_idx: 0,
            ring_filled: 0,
            win_gc: 0,
            win_valid: 0,
            win_counts: [0u64; NUM_GC_QUANTILES],
            gc_bases: vec![0u32; n_bins],
            valid_bases: vec![0u32; n_bins],
            gc_quantile_counts: vec![0u32; n_bins * NUM_GC_QUANTILES],
        }
    }

    #[inline]
    fn is_stopped(&self) -> bool {
        self.stopped
    }

    #[inline]
    fn flush_current_bin(&mut self) {
        if self.cur_bin >= self.n_bins {
            return;
        }
        self.gc_bases[self.cur_bin] = u32::try_from(self.bin_gc).unwrap_or(u32::MAX);
        self.valid_bases[self.cur_bin] = u32::try_from(self.bin_valid).unwrap_or(u32::MAX);
        let base = self.cur_bin * NUM_GC_QUANTILES;
        for q in 0..NUM_GC_QUANTILES {
            self.gc_quantile_counts[base + q] =
                u32::try_from(self.win_counts[q]).unwrap_or(u32::MAX);
        }

        self.cur_bin += 1;
        if self.cur_bin < self.n_bins {
            let next_start = (self.cur_bin as u64) * self.bin_size;
            self.cur_bin_end = (next_start + self.bin_size).min(self.contig_len);
            self.cur_eff_win =
                ((self.cur_bin_end - next_start) as usize).clamp(1, SLIDING_GC_WINDOW_BP);
            self.bin_gc = 0;
            self.bin_valid = 0;
            self.ring_idx = 0;
            self.ring_filled = 0;
            self.win_gc = 0;
            self.win_valid = 0;
            self.win_counts = [0u64; NUM_GC_QUANTILES];
        }
    }

    fn feed_bytes(&mut self, buf: &[u8]) {
        for &byte in buf {
            if self.pos >= self.max_pos || byte == b'>' {
                self.stopped = true;
                break;
            }
            let code = FASTA_BASE_LUT[usize::from(byte)];
            if code == 0 {
                continue;
            }
            let is_gc = u8::from(code == 1);
            let is_val = u8::from(code == 1 || code == 2);

            self.bin_gc += u64::from(is_gc);
            self.bin_valid += u64::from(is_val);

            let eff_w = self.cur_eff_win;
            if self.ring_filled == eff_w {
                self.win_gc -= u16::from(self.ring_gc[self.ring_idx]);
                self.win_valid -= u16::from(self.ring_valid[self.ring_idx]);
            } else {
                self.ring_filled += 1;
            }
            self.ring_gc[self.ring_idx] = is_gc;
            self.ring_valid[self.ring_idx] = is_val;
            self.win_gc += u16::from(is_gc);
            self.win_valid += u16::from(is_val);
            self.ring_idx += 1;
            if self.ring_idx == eff_w {
                self.ring_idx = 0;
            }

            if self.ring_filled == eff_w && usize::from(self.win_valid) * 2 >= eff_w {
                let g = f64::from(self.win_gc) / f64::from(self.win_valid);
                self.win_counts[gc_quantile_bin(g)] += 1;
            }

            self.pos += 1;
            if self.pos == self.cur_bin_end {
                self.flush_current_bin();
            }
        }
    }

    fn finish(mut self) -> ContigGcCountArrays {
        if self.cur_bin < self.n_bins && self.pos > (self.cur_bin as u64) * self.bin_size {
            self.flush_current_bin();
        }
        (self.gc_bases, self.valid_bases, self.gc_quantile_counts)
    }
}

enum FastaEvent<'a> {
    Header(&'a str),
    Bases(&'a [u8]),
}

fn stream_fasta_reader<R, F>(reader: &mut R, path: &Path, mut on_event: F) -> Result<(), String>
where
    R: BufRead,
    F: FnMut(FastaEvent<'_>),
{
    let mut at_line_start = true;
    let mut in_header = false;
    let mut done_name = false;
    let mut name_buf: Vec<u8> = Vec::with_capacity(64);

    loop {
        let buf = reader
            .fill_buf()
            .map_err(|e| format!("FASTA read error in {}: {e}", path.display()))?;
        if buf.is_empty() {
            break;
        }
        let n = buf.len();
        let mut i = 0usize;
        while i < n {
            if in_header {
                let nl = buf[i..].iter().position(|&b| b == b'\n');
                let seg_end = nl.map_or(n, |rel| i + rel);
                if !done_name {
                    let seg = if name_buf.is_empty() {
                        buf[i..seg_end].trim_ascii_start()
                    } else {
                        &buf[i..seg_end]
                    };
                    if let Some(ws) = seg.iter().position(u8::is_ascii_whitespace) {
                        name_buf.extend_from_slice(&seg[..ws]);
                        done_name = true;
                    } else {
                        name_buf.extend_from_slice(seg);
                    }
                }
                if nl.is_some() {
                    on_event(FastaEvent::Header(&String::from_utf8_lossy(&name_buf)));
                    in_header = false;
                    at_line_start = true;
                    i = seg_end + 1;
                } else {
                    i = n;
                }
            } else if at_line_start && buf[i] == b'>' {
                name_buf.clear();
                in_header = true;
                done_name = false;
                at_line_start = false;
                i += 1;
            } else {
                let mut search = i + 1;
                let split = loop {
                    match buf[search..].iter().position(|&b| b == b'>') {
                        Some(rel) if buf[search + rel - 1] == b'\n' => break search + rel,
                        Some(rel) => search += rel + 1,
                        None => break n,
                    }
                };
                on_event(FastaEvent::Bases(&buf[i..split]));
                at_line_start = buf[split - 1] == b'\n';
                i = split;
            }
        }
        reader.consume(n);
    }

    if in_header {
        on_event(FastaEvent::Header(&String::from_utf8_lossy(&name_buf)));
    }
    Ok(())
}

fn scan_fasta_contigs_streaming(path: &Path) -> Result<Vec<(String, usize)>, String> {
    let file =
        File::open(path).map_err(|e| format!("failed to open FASTA {}: {e}", path.display()))?;
    let mut reader = BufReader::with_capacity(FASTA_WINDOW_BYTES, file);
    let mut contigs: Vec<(String, usize)> = Vec::new();
    let mut cur: Option<(String, u64)> = None;

    stream_fasta_reader(&mut reader, path, |event| match event {
        FastaEvent::Header(name) => {
            if let Some((prev_name, prev_len)) = cur.take() {
                contigs.push((prev_name, prev_len as usize));
            }
            cur = Some((name.to_owned(), 0));
        }
        FastaEvent::Bases(bytes) => {
            if let Some((_, ref mut len)) = cur {
                for &b in bytes {
                    if FASTA_BASE_LUT[usize::from(b)] != 0 {
                        *len += 1;
                    }
                }
            }
        }
    })?;

    if let Some((last_name, last_len)) = cur {
        contigs.push((last_name, last_len as usize));
    }
    Ok(contigs)
}

type ContigGcCountArrays = (Vec<u32>, Vec<u32>, Vec<u32>);
type FastaGcCountsResult = (Vec<u32>, Vec<u32>, Vec<u32>, usize);

fn append_contig_gc_counts(
    gc_all: &mut Vec<u32>,
    vb_all: &mut Vec<u32>,
    gq_all: &mut Vec<u32>,
    nb: usize,
    arrays: Option<ContigGcCountArrays>,
) {
    if let Some((gc, vb, gq)) = arrays {
        gc_all.extend_from_slice(&gc);
        vb_all.extend_from_slice(&vb);
        gq_all.extend_from_slice(&gq);
    } else {
        gc_all.resize(gc_all.len() + nb, 0u32);
        vb_all.resize(vb_all.len() + nb, 0u32);
        gq_all.resize(gq_all.len() + nb * NUM_GC_QUANTILES, 0u32);
    }
}

fn counts_to_float_gc(
    contigs: &[(String, usize)],
    bin_size: u64,
    gc_bases: &[u32],
    valid_bases: &[u32],
    gc_q_counts: &[u32],
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let total_bins = gc_bases.len();
    let mut gc_mean = vec![f32::NAN; total_bins];
    let mut n_frac = vec![1.0f32; total_bins];
    let mut gc_quantiles = vec![0.0f32; total_bins * NUM_GC_QUANTILES];

    let mut idx = 0usize;
    for (_, clen) in contigs {
        let contig_len = *clen as u64;
        let nb = contig_len.div_ceil(bin_size) as usize;
        for b in 0..nb {
            let b_start = (b as u64) * bin_size;
            let b_end = (b_start + bin_size).min(contig_len);
            let b_len = b_end.saturating_sub(b_start).max(1);
            let gb = u64::from(gc_bases[idx]);
            let vb = u64::from(valid_bases[idx]);
            let n_count = b_len.saturating_sub(vb);
            n_frac[idx] = (n_count as f64 / b_len as f64) as f32;
            gc_mean[idx] = if vb > 0 {
                (gb as f64 / vb as f64) as f32
            } else {
                f32::NAN
            };

            let base = idx * NUM_GC_QUANTILES;
            let total_wins: u64 = (0..NUM_GC_QUANTILES)
                .map(|q| u64::from(gc_q_counts[base + q]))
                .sum();
            if total_wins > 0 {
                let denom = total_wins as f64;
                for q in 0..NUM_GC_QUANTILES {
                    gc_quantiles[base + q] = (u64::from(gc_q_counts[base + q]) as f64 / denom) as f32;
                }
            }
            idx += 1;
        }
    }
    (gc_mean, n_frac, gc_quantiles)
}

fn scan_indexed_fasta_contig(
    file: &mut File,
    fai_rec: &fasta::fai::Record,
    target_len: u64,
    bin_size: u64,
    chunk_buf: &mut [u8],
) -> Result<ContigGcCountArrays, String> {
    let seq_len = fai_rec.length().min(target_len);
    let line_bases = fai_rec.line_base_count().get();
    let line_width = fai_rec.line_width().get();
    if line_width < line_bases {
        return Err("invalid FASTA .fai record line dimensions".to_owned());
    }

    let mut scanner = ContigBinScanner::with_max_pos(target_len, seq_len, bin_size);
    if seq_len == 0 {
        return Ok(scanner.finish());
    }

    let full_lines = seq_len / line_bases;
    let rem_bases = seq_len % line_bases;
    let total_file_bytes = full_lines
        .checked_mul(line_width)
        .and_then(|v| v.checked_add(rem_bases))
        .ok_or_else(|| "FASTA .fai byte span overflow".to_owned())?;

    file.seek(SeekFrom::Start(fai_rec.position()))
        .map_err(|e| format!("FASTA seek error: {e}"))?;

    let mut remaining = total_file_bytes;
    while remaining > 0 && !scanner.is_stopped() {
        let to_read = (remaining as usize).min(chunk_buf.len());
        let n = file
            .read(&mut chunk_buf[..to_read])
            .map_err(|e| format!("FASTA read error: {e}"))?;
        if n == 0 {
            break;
        }
        scanner.feed_bytes(&chunk_buf[..n]);
        remaining -= n as u64;
    }

    Ok(scanner.finish())
}

fn scan_unindexed_fasta_reader<R: BufRead>(
    reader: &mut R,
    path: &Path,
    contigs: &[(String, usize)],
    bin_size: u64,
) -> Result<FastaGcCountsResult, String> {
    let mut by_exact: HashMap<String, Vec<(usize, u8)>> = HashMap::with_capacity(contigs.len() * 2);
    let mut by_lower: HashMap<String, Vec<usize>> = HashMap::with_capacity(contigs.len());
    let mut per_target_nbins: Vec<usize> = Vec::with_capacity(contigs.len());
    let mut total_bins = 0usize;

    for (t_idx, (cname, clen)) in contigs.iter().enumerate() {
        let n_bins = (*clen as u64).div_ceil(bin_size) as usize;
        per_target_nbins.push(n_bins);
        total_bins += n_bins;

        let stripped = normalize_chr_name(cname);
        for (key, rank) in [
            (cname.clone(), 0u8),
            (stripped.to_owned(), 1),
            (format!("chr{stripped}"), 2),
        ] {
            by_exact.entry(key).or_default().push((t_idx, rank));
        }
        by_lower
            .entry(stripped.to_ascii_lowercase())
            .or_default()
            .push(t_idx);
    }

    let mut best_rank: Vec<Option<u8>> = vec![None; contigs.len()];
    let mut results: Vec<Option<ContigGcCountArrays>> = vec![None; contigs.len()];
    let mut active_scanners: Vec<(usize, ContigBinScanner)> = Vec::new();

    let finalize_active = |scanners: &mut Vec<(usize, ContigBinScanner)>,
                           out: &mut [Option<ContigGcCountArrays>]| {
        for (t_idx, sc) in scanners.drain(..) {
            out[t_idx] = Some(sc.finish());
        }
    };

    stream_fasta_reader(reader, path, |event| match event {
        FastaEvent::Header(fa_name) => {
            finalize_active(&mut active_scanners, &mut results);
            let mut try_activate = |t_idx: usize, rank: u8| {
                if best_rank[t_idx].is_none_or(|prev| rank < prev) {
                    best_rank[t_idx] = Some(rank);
                    active_scanners.push((
                        t_idx,
                        ContigBinScanner::new(contigs[t_idx].1 as u64, bin_size),
                    ));
                }
            };
            if let Some(candidates) = by_exact.get(fa_name) {
                for &(t_idx, rank) in candidates {
                    try_activate(t_idx, rank);
                }
            }
            let norm_lower = normalize_chr_name(fa_name).to_ascii_lowercase();
            if let Some(candidates) = by_lower.get(&norm_lower) {
                for &t_idx in candidates {
                    try_activate(t_idx, 3);
                }
            }
        }
        FastaEvent::Bases(bytes) => {
            for (_, sc) in &mut active_scanners {
                sc.feed_bytes(bytes);
            }
        }
    })?;
    finalize_active(&mut active_scanners, &mut results);

    if !contigs.is_empty() && best_rank.iter().all(Option::is_none) {
        return Err(format!(
            "FASTA {} contains none of the target contigs",
            path.display()
        ));
    }

    let mut gc_all = Vec::with_capacity(total_bins);
    let mut vb_all = Vec::with_capacity(total_bins);
    let mut gq_all = Vec::with_capacity(total_bins * NUM_GC_QUANTILES);
    for (t_idx, res_opt) in results.into_iter().enumerate() {
        append_contig_gc_counts(
            &mut gc_all,
            &mut vb_all,
            &mut gq_all,
            per_target_nbins[t_idx],
            res_opt,
        );
    }
    Ok((gc_all, vb_all, gq_all, total_bins))
}

fn scan_unindexed_fasta(
    path: &Path,
    contigs: &[(String, usize)],
    bin_size: u64,
) -> Result<FastaGcCountsResult, String> {
    let file =
        File::open(path).map_err(|e| format!("failed to open FASTA {}: {e}", path.display()))?;
    let mut reader = BufReader::with_capacity(FASTA_WINDOW_BYTES, file);
    scan_unindexed_fasta_reader(&mut reader, path, contigs, bin_size)
}

fn scan_fasta_counts_impl(
    p: &Path,
    checked_contigs: &[(String, usize)],
    bsize_u64: u64,
    threads: usize,
) -> Result<FastaGcCountsResult, String> {
    if !p.is_file() {
        return Err(format!("FASTA not found: {}", p.display()));
    }
    let fai_path = PathBuf::from(format!("{}.fai", p.display()));
    if !fai_path.is_file() {
        return scan_unindexed_fasta(p, checked_contigs, bsize_u64);
    }

    let fai = fasta::fai::fs::read(&fai_path)
        .map_err(|e| format!("failed to read FASTA index {}: {e}", fai_path.display()))?;
    let fai_records = fai.as_ref();
    let fa_names: Vec<String> = fai_records
        .iter()
        .map(|r| String::from_utf8_lossy(r.name()).into_owned())
        .collect();
    let lookup = ContigLookup::new(&fa_names);

    let mut total_bins = 0usize;
    let mut matched: Vec<Option<usize>> = Vec::with_capacity(checked_contigs.len());
    let mut matched_count = 0usize;
    for (cname, clen) in checked_contigs {
        total_bins += (*clen as u64).div_ceil(bsize_u64) as usize;
        let idx = lookup.resolve(cname);
        if idx.is_some() {
            matched_count += 1;
        }
        matched.push(idx);
    }

    if matched_count == 0 && !checked_contigs.is_empty() {
        return Err(format!(
            "FASTA {} contains none of the target contigs",
            p.display()
        ));
    }

    let per_contig: Vec<Option<ContigGcCountArrays>> = if threads > 1 && matched_count > 1 {
        let workers = threads.min(matched_count);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .map_err(|e| format!("failed to build rayon thread pool: {e}"))?;
        pool.install(|| {
            checked_contigs
                .par_iter()
                .zip(matched.par_iter())
                .map_init(
                    || None::<(File, Vec<u8>)>,
                    |state, ((_, clen), fa_opt)| {
                        let Some(&fa_idx) = fa_opt.as_ref() else {
                            return Ok(None);
                        };
                        let (file, chunk_buf) = match state {
                            Some(pair) => pair,
                            None => state.insert((
                                File::open(p).map_err(|e| {
                                    format!("failed to open FASTA {}: {e}", p.display())
                                })?,
                                vec![0u8; PARALLEL_FASTA_WINDOW_BYTES],
                            )),
                        };
                        scan_indexed_fasta_contig(
                            file,
                            &fai_records[fa_idx],
                            *clen as u64,
                            bsize_u64,
                            chunk_buf,
                        )
                        .map(Some)
                    },
                )
                .collect::<Result<Vec<_>, String>>()
        })?
    } else {
        let mut file =
            File::open(p).map_err(|e| format!("failed to open FASTA {}: {e}", p.display()))?;
        let mut chunk_buf = vec![0u8; FASTA_WINDOW_BYTES];
        let mut out = Vec::with_capacity(checked_contigs.len());
        for ((_, clen), fa_opt) in checked_contigs.iter().zip(matched.iter()) {
            let arrays = if let Some(&fa_idx) = fa_opt.as_ref() {
                Some(scan_indexed_fasta_contig(
                    &mut file,
                    &fai_records[fa_idx],
                    *clen as u64,
                    bsize_u64,
                    &mut chunk_buf,
                )?)
            } else {
                None
            };
            out.push(arrays);
        }
        out
    };

    let mut gc_all = Vec::with_capacity(total_bins);
    let mut vb_all = Vec::with_capacity(total_bins);
    let mut gq_all = Vec::with_capacity(total_bins * NUM_GC_QUANTILES);
    for ((_, clen), arrays) in checked_contigs.iter().zip(per_contig.into_iter()) {
        let nb = (*clen as u64).div_ceil(bsize_u64) as usize;
        append_contig_gc_counts(&mut gc_all, &mut vb_all, &mut gq_all, nb, arrays);
    }
    Ok((gc_all, vb_all, gq_all, total_bins))
}

fn validate_contig_specs(contigs: Vec<(String, isize)>) -> Result<Vec<(String, usize)>, String> {
    let mut checked = Vec::with_capacity(contigs.len());
    for (cname, clen) in contigs {
        if clen <= 0 {
            return Err(format!("contig {cname} length must be positive"));
        }
        checked.push((cname, clen as usize));
    }
    Ok(checked)
}

#[pyfunction]
pub(crate) fn read_fasta_contigs_core(
    py: Python<'_>,
    fasta_path: &str,
) -> PyResult<Vec<(String, usize)>> {
    let p = PathBuf::from(fasta_path);
    let res = py.detach(|| -> Result<Vec<(String, usize)>, String> {
        if !p.is_file() {
            return Err(format!("FASTA not found: {}", p.display()));
        }
        let fai_path = PathBuf::from(format!("{}.fai", p.display()));
        if fai_path.is_file() {
            let fai = fasta::fai::fs::read(&fai_path)
                .map_err(|e| format!("failed to read FASTA index {}: {e}", fai_path.display()))?;
            Ok(fai
                .as_ref()
                .iter()
                .map(|r| {
                    (
                        String::from_utf8_lossy(r.name()).into_owned(),
                        r.length() as usize,
                    )
                })
                .collect())
        } else {
            scan_fasta_contigs_streaming(&p)
        }
    });
    res.map_err(covariate_error)
}

#[pyfunction]
#[pyo3(signature = (fasta_path, contigs, bin_size, threads=1))]
#[allow(clippy::type_complexity)]
pub(crate) fn scan_fasta_gc_counts<'py>(
    py: Python<'py>,
    fasta_path: &str,
    contigs: Vec<(String, isize)>,
    bin_size: isize,
    threads: usize,
) -> PyResult<(
    Bound<'py, PyArray1<u32>>,
    Bound<'py, PyArray1<u32>>,
    Bound<'py, PyArray2<u32>>,
)> {
    if bin_size <= 0 {
        return Err(covariate_error("bin_size must be a positive integer"));
    }
    if threads == 0 {
        return Err(covariate_error("threads must be a positive integer"));
    }
    let p = PathBuf::from(fasta_path);
    let bsize_u64 = bin_size as u64;

    let (gc_vec, vb_vec, gq_vec, total_bins) = py
        .detach(|| -> Result<FastaGcCountsResult, String> {
            let checked = validate_contig_specs(contigs)?;
            scan_fasta_counts_impl(&p, &checked, bsize_u64, threads)
        })
        .map_err(covariate_error)?;

    let gc_arr = PyArray1::from_vec(py, gc_vec);
    let vb_arr = PyArray1::from_vec(py, vb_vec);
    let gq_arr = PyArray1::from_vec(py, gq_vec).reshape([total_bins, NUM_GC_QUANTILES])?;
    Ok((gc_arr, vb_arr, gq_arr))
}

#[pyfunction]
#[allow(clippy::type_complexity)]
pub(crate) fn scan_fasta_gc_quantiles<'py>(
    py: Python<'py>,
    fasta_path: &str,
    contigs: Vec<(String, isize)>,
    bin_size: isize,
) -> PyResult<(
    Bound<'py, PyArray1<f32>>,
    Bound<'py, PyArray1<f32>>,
    Bound<'py, PyArray2<f32>>,
)> {
    if bin_size <= 0 {
        return Err(covariate_error("bin_size must be a positive integer"));
    }
    let p = PathBuf::from(fasta_path);
    let bsize_u64 = bin_size as u64;

    let (gc_vec, nf_vec, gq_vec, total_bins) = py
        .detach(|| -> Result<(Vec<f32>, Vec<f32>, Vec<f32>, usize), String> {
            let checked = validate_contig_specs(contigs)?;
            let (gb, vb, gqc, total_bins) = scan_fasta_counts_impl(&p, &checked, bsize_u64, 1)?;
            let (gc_mean, n_frac, gc_q) = counts_to_float_gc(&checked, bsize_u64, &gb, &vb, &gqc);
            Ok((gc_mean, n_frac, gc_q, total_bins))
        })
        .map_err(covariate_error)?;

    let gc_arr = PyArray1::from_vec(py, gc_vec);
    let nf_arr = PyArray1::from_vec(py, nf_vec);
    let gq_arr = PyArray1::from_vec(py, gq_vec).reshape([total_bins, NUM_GC_QUANTILES])?;
    Ok((gc_arr, nf_arr, gq_arr))
}

#[cfg(test)]
mod tests {
    use std::io::{BufReader, Cursor, Write};
    use std::path::Path;

    use super::{
        NUM_GC_QUANTILES, counts_to_float_gc, scan_fasta_counts_impl, scan_unindexed_fasta,
        scan_unindexed_fasta_reader,
    };

    #[test]
    fn unindexed_fasta_chunk_boundaries_missing_and_precedence() {
        let fasta = b">chr1 alias_first >with_arrow\r\nAAAATTTT\r\n>chr3 exact_first\nGGGGAAAA\n>CHR2 case_alias\nAAAA\n>unplaced\nCCCC\n>1 exact_overrides_alias\nGGGG\nCCCC\n>3 alias_must_not_override_exact\nTTTTTTTT\n>chr2 prefixed_overrides_case_alias\nGGCC\n>CHR2 duplicate_alias_ignored\nTTTT";
        let targets = vec![
            ("1".to_owned(), 8),
            ("2".to_owned(), 4),
            ("chr3".to_owned(), 8),
            ("chrMissing".to_owned(), 8),
        ];
        let dummy_path = Path::new("synthetic.fa");

        let mut full_reader = BufReader::with_capacity(4096, Cursor::new(&fasta[..]));
        let (exp_gb, exp_vb, exp_gqc, total_bins) =
            scan_unindexed_fasta_reader(&mut full_reader, dummy_path, &targets, 4).unwrap();
        let (exp_gc, exp_nf, exp_gq) = counts_to_float_gc(&targets, 4, &exp_gb, &exp_vb, &exp_gqc);
        assert_eq!(total_bins, 7);
        assert_eq!(&exp_gb, &[4, 4, 4, 4, 0, 0, 0]);
        assert_eq!(&exp_vb, &[4, 4, 4, 4, 4, 0, 0]);
        assert_eq!(&exp_gc[..5], &[1.0, 1.0, 1.0, 1.0, 0.0]);
        assert!(exp_gc[5].is_nan() && exp_gc[6].is_nan());
        assert_eq!(&exp_nf, &[0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0]);
        assert_eq!(exp_gq[7], 1.0);
        assert_eq!(
            &exp_gq[5 * NUM_GC_QUANTILES..],
            &[0.0; 2 * NUM_GC_QUANTILES]
        );

        for cap in [1, 2, 3, 5, 7, 13, 29] {
            let mut tiny = BufReader::with_capacity(cap, Cursor::new(&fasta[..]));
            let (gb, vb, gqc, nb) =
                scan_unindexed_fasta_reader(&mut tiny, dummy_path, &targets, 4).unwrap();
            assert_eq!(nb, total_bins);
            assert_eq!(gb, exp_gb);
            assert_eq!(vb, exp_vb);
            assert_eq!(gqc, exp_gqc);
        }

        let tmp = std::env::temp_dir().join(format!("ccnv_test_{}.fa", std::process::id()));
        std::fs::File::create(&tmp)
            .unwrap()
            .write_all(fasta)
            .unwrap();
        let (file_gb, file_vb, file_gqc, _) = scan_unindexed_fasta(&tmp, &targets, 4).unwrap();
        assert_eq!(file_gb, exp_gb);
        assert_eq!(file_vb, exp_vb);
        assert_eq!(file_gqc, exp_gqc);

        let unmatched = vec![("chrZ".to_owned(), 10)];
        let err = scan_unindexed_fasta(&tmp, &unmatched, 4).unwrap_err();
        assert_eq!(
            err,
            format!(
                "FASTA {} contains none of the target contigs",
                tmp.display()
            )
        );
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn indexed_parallel_scan_matches_sequential_scan() {
        let fasta = b">chr1\nGGGGAAAA\nCCCCTTTT\n>chr2\nACGTNNAC\nGGCC\n>chr3\nNNNNNNNN\n";
        let tmp = std::env::temp_dir().join(format!("ccnv_par_fai_{}.fa", std::process::id()));
        let fai = std::path::PathBuf::from(format!("{}.fai", tmp.display()));
        std::fs::File::create(&tmp)
            .unwrap()
            .write_all(fasta)
            .unwrap();
        // Offsets: ">chr1\n" = 6; "GGGGAAAA\nCCCCTTTT\n" = 18 -> 24; ">chr2\n" = 6 -> 30; "ACGTNNAC\nGGCC\n" = 14 -> 44; ">chr3\n" = 6 -> 50
        std::fs::File::create(&fai)
            .unwrap()
            .write_all(b"chr1\t16\t6\t8\t9\nchr2\t12\t30\t8\t9\nchr3\t8\t50\t8\t9\n")
            .unwrap();

        let targets = vec![
            ("chr1".to_owned(), 16),
            ("chrMissing".to_owned(), 8),
            ("chr2".to_owned(), 12),
            ("chr3".to_owned(), 8),
        ];
        let seq = scan_fasta_counts_impl(&tmp, &targets, 8, 1).unwrap();
        let par = scan_fasta_counts_impl(&tmp, &targets, 8, 4).unwrap();
        let _ = std::fs::remove_file(&tmp);
        let _ = std::fs::remove_file(&fai);

        assert_eq!(seq, par);
        assert_eq!(seq.0, vec![4, 4, 0, 3, 4, 0]);
        assert_eq!(seq.1, vec![8, 8, 0, 6, 4, 0]);
    }

    #[test]
    fn indexed_scanner_stops_at_seq_len_and_header_marker_and_quantile_edges() {
        use std::num::NonZeroU64;

        use noodles::fasta::fai;

        use super::{gc_quantile_bin, scan_indexed_fasta_contig};

        assert_eq!(gc_quantile_bin(0.0), 0);
        assert_eq!(gc_quantile_bin(0.299), 0);
        assert_eq!(gc_quantile_bin(0.30), 1);
        assert_eq!(gc_quantile_bin(0.50), 5);
        assert_eq!(gc_quantile_bin(0.65), 7);
        assert_eq!(gc_quantile_bin(1.0), 7);

        // Stale .fai claims 8 bases at offset 6, but >chr2 appears after 4 G bases.
        let raw = b">chr1\nGGGG\n>chr2\nTTTT\n";
        let tmp = std::env::temp_dir().join(format!("ccnv_stale_fai_{}.fa", std::process::id()));
        std::fs::File::create(&tmp).unwrap().write_all(raw).unwrap();
        let mut f = std::fs::File::open(&tmp).unwrap();
        let stale_rec = fai::Record::new(
            "chr1",
            8,
            6,
            NonZeroU64::try_from(4).unwrap(),
            NonZeroU64::try_from(5).unwrap(),
        );
        let mut buf = vec![0u8; 64];
        let (gb, vb, gqc) = scan_indexed_fasta_contig(&mut f, &stale_rec, 8, 4, &mut buf).unwrap();
        let _ = std::fs::remove_file(&tmp);

        let (gc, nf, _) = counts_to_float_gc(&[("chr1".to_owned(), 8)], 4, &gb, &vb, &gqc);
        // Bin 0 sees 4 G bases (gc=1.0, nf=0.0); '>' stops before bin 1 so bin 1 stays untouched (NAN, nf=1.0).
        assert_eq!(gb, vec![4, 0]);
        assert_eq!(vb, vec![4, 0]);
        assert_eq!(gc[0], 1.0);
        assert!(gc[1].is_nan());
        assert_eq!(nf, vec![0.0, 1.0]);
    }

    #[test]
    fn indexed_scanner_rejects_fai_byte_span_overflow() {
        use std::num::NonZeroU64;

        use noodles::fasta::fai;

        use super::scan_indexed_fasta_contig;

        let tmp = std::env::temp_dir().join(format!("ccnv_overflow_fai_{}.fa", std::process::id()));
        std::fs::File::create(&tmp)
            .unwrap()
            .write_all(b">chr1\nGGGGCCCC\n")
            .unwrap();
        let mut f = std::fs::File::open(&tmp).unwrap();
        let mut buf = vec![0u8; 64];

        let mul_overflow_rec = fai::Record::new(
            "chr1",
            8,
            6,
            NonZeroU64::try_from(4).unwrap(),
            NonZeroU64::try_from(u64::MAX).unwrap(),
        );
        let err_mul = scan_indexed_fasta_contig(&mut f, &mul_overflow_rec, 8, 4, &mut buf)
            .expect_err("expected checked_mul overflow error");
        assert!(err_mul.contains("overflow"), "unexpected error: {err_mul}");

        let add_overflow_rec = fai::Record::new(
            "chr1",
            5,
            6,
            NonZeroU64::try_from(4).unwrap(),
            NonZeroU64::try_from(u64::MAX).unwrap(),
        );
        let err_add = scan_indexed_fasta_contig(&mut f, &add_overflow_rec, 5, 4, &mut buf)
            .expect_err("expected checked_add overflow error");
        assert!(err_add.contains("overflow"), "unexpected error: {err_add}");

        let _ = std::fs::remove_file(&tmp);
    }
}
