use std::path::PathBuf;

use bigtools::BigWigRead;
use numpy::PyArray1;
use pyo3::prelude::*;

use crate::{ContigLookup, covariate_error};

use super::validate_contig_specs;

fn accumulate_interval(
    iv_start: u32,
    iv_end: u32,
    raw_value: f32,
    target_len: u64,
    bin_size: u64,
    weighted_sum: &mut [f64],
    covered_len: &mut [f64],
) {
    let val = f64::from(raw_value);
    if !val.is_finite() || iv_end <= iv_start || weighted_sum.is_empty() {
        return;
    }
    let iv_s = u64::from(iv_start);
    let iv_e = u64::from(iv_end).min(target_len);
    if iv_e <= iv_s {
        return;
    }
    let first_b = (iv_s / bin_size) as usize;
    let last_b = ((iv_e - 1) / bin_size) as usize;
    for b in first_b..=last_b.min(weighted_sum.len() - 1) {
        let b_start = (b as u64) * bin_size;
        let b_end = (b_start + bin_size).min(target_len);
        let ov_s = iv_s.max(b_start);
        let ov_e = iv_e.min(b_end);
        if ov_e > ov_s {
            let w = (ov_e - ov_s) as f64;
            weighted_sum[b] += w * val;
            covered_len[b] += w;
        }
    }
}

fn finalize_bin_means(
    weighted_sum: &[f64],
    covered_len: &[f64],
    target_len: u64,
    bin_size: u64,
    full_bin_denominator: bool,
    out_slice: &mut [f32],
) {
    for b in 0..weighted_sum.len() {
        if covered_len[b] > 0.0 {
            let denom = if full_bin_denominator {
                let b_start = (b as u64) * bin_size;
                let b_end = (b_start + bin_size).min(target_len);
                (b_end - b_start).max(1) as f64
            } else {
                covered_len[b]
            };
            out_slice[b] = (weighted_sum[b] / denom) as f32;
        }
    }
}

#[pyfunction]
#[pyo3(signature = (bw_path, contigs, bin_size, full_bin_denominator=false))]
pub(crate) fn scan_bigwig_means<'py>(
    py: Python<'py>,
    bw_path: &str,
    contigs: Vec<(String, isize)>,
    bin_size: isize,
    full_bin_denominator: bool,
) -> PyResult<Bound<'py, PyArray1<f32>>> {
    if bin_size <= 0 {
        return Err(covariate_error("bin_size must be a positive integer"));
    }
    let p = PathBuf::from(bw_path);
    let bsize_u64 = bin_size as u64;

    let out = py
        .detach(|| -> Result<Vec<f32>, String> {
            let (checked, total_bins) = validate_contig_specs(contigs, bsize_u64, 1)?;
            if !p.is_file() {
                return Err(format!("BigWig file not found: {}", p.display()));
            }
            if checked.is_empty() {
                return Ok(Vec::new());
            }
            let mut bw = BigWigRead::open_file(&p)
                .map_err(|e| format!("failed to open BigWig {}: {e}", p.display()))?;
            let chroms: Vec<(String, u32)> = bw
                .chroms()
                .iter()
                .map(|c| (c.name.clone(), c.length))
                .collect();
            let lookup = ContigLookup::new(chroms.iter().map(|(n, _)| n));

            let default_val = if full_bin_denominator {
                0.0f32
            } else {
                f32::NAN
            };

            let mut out_vals = vec![default_val; total_bins];
            let mut matched_any = false;
            let mut bin_offset = 0usize;

            for (cname, clen) in &checked {
                let target_len = *clen as u64;
                let n_bins = target_len.div_ceil(bsize_u64) as usize;
                if let Some(bw_idx) = lookup.resolve(cname) {
                    matched_any = true;
                    let (ref bw_contig, bw_len) = chroms[bw_idx];
                    let query_end = (target_len.min(u64::from(bw_len))) as u32;
                    if query_end > 0 {
                        let mut weighted_sum = vec![0.0f64; n_bins];
                        let mut covered_len = vec![0.0f64; n_bins];
                        let iter = bw.get_interval(bw_contig, 0, query_end).map_err(|e| {
                            format!(
                                "BigWig interval error on {bw_contig} in {}: {e}",
                                p.display()
                            )
                        })?;
                        for iv_res in iter {
                            let iv = iv_res.map_err(|e| {
                                format!("BigWig decode error in {}: {e}", p.display())
                            })?;
                            accumulate_interval(
                                iv.start,
                                iv.end,
                                iv.value,
                                target_len,
                                bsize_u64,
                                &mut weighted_sum,
                                &mut covered_len,
                            );
                        }

                        finalize_bin_means(
                            &weighted_sum,
                            &covered_len,
                            target_len,
                            bsize_u64,
                            full_bin_denominator,
                            &mut out_vals[bin_offset..bin_offset + n_bins],
                        );
                    }
                }
                bin_offset += n_bins;
            }

            if !matched_any {
                return Err(format!(
                    "BigWig {} contains none of the target contigs",
                    p.display()
                ));
            }
            Ok(out_vals)
        })
        .map_err(covariate_error)?;

    Ok(PyArray1::from_vec(py, out))
}

#[cfg(test)]
mod tests {
    use super::{accumulate_interval, finalize_bin_means};

    #[test]
    fn bigwig_accumulation_skips_nonfinite_and_clips_target_len() {
        let mut ws = vec![0.0f64; 2];
        let mut cov = vec![0.0f64; 2];
        accumulate_interval(0, 50, f32::NAN, 120, 100, &mut ws, &mut cov);
        accumulate_interval(0, 50, f32::INFINITY, 120, 100, &mut ws, &mut cov);
        accumulate_interval(50, 50, 1.0, 120, 100, &mut ws, &mut cov);
        accumulate_interval(80, 200, 0.5, 120, 100, &mut ws, &mut cov);

        let mut out_cov = vec![f32::NAN; 2];
        finalize_bin_means(&ws, &cov, 120, 100, false, &mut out_cov);
        assert!((out_cov[0] - 0.5).abs() < 1e-6);
        assert!((out_cov[1] - 0.5).abs() < 1e-6);

        let mut out_full = vec![0.0f32; 2];
        finalize_bin_means(&ws, &cov, 120, 100, true, &mut out_full);
        assert!((out_full[0] - 0.1).abs() < 1e-6);
        assert!((out_full[1] - 0.5).abs() < 1e-6);
    }

    #[test]
    fn bigwig_empty_buffers_are_noop() {
        let mut ws = Vec::new();
        let mut cov = Vec::new();
        accumulate_interval(0, 100, 1.0, 100, 100, &mut ws, &mut cov);
        let mut out = Vec::new();
        finalize_bin_means(&ws, &cov, 100, 100, false, &mut out);
        assert!(out.is_empty());
    }
}
