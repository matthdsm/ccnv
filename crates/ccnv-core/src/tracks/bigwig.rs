use std::path::PathBuf;

use bigtools::BigWigRead;
use numpy::PyArray1;
use pyo3::prelude::*;

use crate::{ContigLookup, covariate_error};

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
            if !p.is_file() {
                return Err(format!("BigWig file not found: {}", p.display()));
            }
            let mut bw = BigWigRead::open_file(&p)
                .map_err(|e| format!("failed to open BigWig {}: {e}", p.display()))?;
            let chroms: Vec<(String, u32)> = bw
                .chroms()
                .iter()
                .map(|c| (c.name.clone(), c.length))
                .collect();
            let bw_names: Vec<String> = chroms.iter().map(|(n, _)| n.clone()).collect();
            let lookup = ContigLookup::new(&bw_names);

            let default_val = if full_bin_denominator {
                0.0f32
            } else {
                f32::NAN
            };
            let mut total_bins = 0usize;
            for (cname, clen) in &contigs {
                if *clen <= 0 {
                    return Err(format!("contig {cname} length must be positive"));
                }
                total_bins += (*clen as u64).div_ceil(bsize_u64) as usize;
            }
            if contigs.is_empty() {
                return Ok(Vec::new());
            }

            let mut out_vals = vec![default_val; total_bins];
            let mut matched_any = false;
            let mut bin_offset = 0usize;

            for (cname, clen) in &contigs {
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
                            let val = f64::from(iv.value);
                            if !val.is_finite() || iv.end <= iv.start {
                                continue;
                            }
                            let iv_s = u64::from(iv.start);
                            let iv_e = u64::from(iv.end).min(target_len);
                            if iv_e <= iv_s {
                                continue;
                            }
                            let first_b = (iv_s / bsize_u64) as usize;
                            let last_b = ((iv_e - 1) / bsize_u64) as usize;
                            for b in first_b..=last_b.min(n_bins - 1) {
                                let b_start = (b as u64) * bsize_u64;
                                let b_end = (b_start + bsize_u64).min(target_len);
                                let ov_s = iv_s.max(b_start);
                                let ov_e = iv_e.min(b_end);
                                if ov_e > ov_s {
                                    let w = (ov_e - ov_s) as f64;
                                    weighted_sum[b] += w * val;
                                    covered_len[b] += w;
                                }
                            }
                        }

                        for b in 0..n_bins {
                            if covered_len[b] > 0.0 {
                                let denom = if full_bin_denominator {
                                    let b_start = (b as u64) * bsize_u64;
                                    let b_end = (b_start + bsize_u64).min(target_len);
                                    (b_end - b_start).max(1) as f64
                                } else {
                                    covered_len[b]
                                };
                                out_vals[bin_offset + b] = (weighted_sum[b] / denom) as f32;
                            }
                        }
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
