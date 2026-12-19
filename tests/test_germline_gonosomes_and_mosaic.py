"""Synthetic calibration and titration tests for germline gonosomes, mosaicism, and MAPQ."""

from __future__ import annotations

import gzip
import json
import math
import re
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pysam
from helpers import (
    make_branch_model,
    make_sample_buffers,
    run_viewer_in_node,
    write_synthetic_sample,
)
from numpy.typing import NDArray

from ccnv.features.normalization import normalize_branch
from ccnv.features.rebinning import rebin_sample_buffers
from ccnv.models import (
    BRANCH_AUTOSOMAL,
    PredictConfig,
    ReferenceConfig,
    SamplesheetEntry,
    SegmentResult,
)
from ccnv.predict import run as run_predict
from ccnv.reference import run as build_reference
from ccnv.report import CALLS_BED_HEADER, SEGMENTS_BED_HEADER
from ccnv.stats.gonosome import detect_dispersion_outlier_bins

_AUTO_LENGTHS: dict[str, int] = {
    "chr1": 20_000_000,
    "chr2": 40_000_000,
    "chr3": 40_000_000,
}
_FULL_LENGTHS: dict[str, int] = {
    **_AUTO_LENGTHS,
    "chrX": 20_000_000,
    "chrY": 15_000_000,
}
_BIN_50K: int = 50_000


def _build_grid(
    contig_lengths: dict[str, int], bin_size: int
) -> tuple[list[str], list[int], list[int]]:
    contigs: list[str] = []
    starts: list[int] = []
    ends: list[int] = []
    for cname, clen in contig_lengths.items():
        for st in range(0, clen, bin_size):
            contigs.append(cname)
            starts.append(st)
            ends.append(min(st + bin_size, clen))
    return contigs, starts, ends


def _sample_rates(
    contigs: list[str],
    starts: list[int],
    ends: list[int],
    contig_lengths: dict[str, int],
    *,
    base_rate: float,
    bin_profile: NDArray[np.float64],
    chrx_nonpar: float = 1.0,
    chrx_par: float = 1.0,
    chry_mult: float = 0.0004,
    wave_amp: float = 0.0,
    wave_phase: float = 0.0,
    event: tuple[str, int, int, float] | None = None,
) -> NDArray[np.float64]:
    rates = np.full(len(contigs), base_rate, dtype=np.float64) * bin_profile
    c_arr = np.asarray(contigs)
    s_arr = np.asarray(starts, dtype=np.int64)
    e_arr = np.asarray(ends, dtype=np.int64)

    if wave_amp != 0.0:
        for idx_c, cname in enumerate(("chr1", "chr2", "chr3")):
            if cname not in contig_lengths:
                continue
            mc = c_arr == cname
            pos = 0.5 * (s_arr[mc] + e_arr[mc]) / float(contig_lengths[cname])
            rates[mc] *= 1.0 + wave_amp * np.cos(
                2.0 * np.pi * pos + wave_phase + 0.9 * idx_c
            )

    if "chrX" in contig_lengths:
        x_len = contig_lengths["chrX"]
        is_x = c_arr == "chrX"
        is_par = is_x & ((s_arr < 3_000_000) | (e_arr > x_len - 1_000_000))
        rates[is_par] *= chrx_par
        rates[is_x & ~is_par] *= chrx_nonpar

    if "chrY" in contig_lengths:
        rates[c_arr == "chrY"] *= chry_mult

    if event is not None:
        ev_c, ev_s, ev_e, ev_m = event
        rates[(c_arr == ev_c) & (s_arr >= ev_s) & (e_arr <= ev_e)] *= ev_m

    return np.maximum(rates, 0.0)


def _write_sample(
    path: Path,
    rates: NDArray[np.float64],
    contigs: list[str],
    starts: list[int],
    ends: list[int],
    contig_lengths: dict[str, int],
    bin_size: int,
    rng: np.random.Generator,
    *,
    deterministic: bool = False,
    mapq: int = 60,
) -> Path:
    counts = (
        np.rint(rates).astype(np.uint32)
        if deterministic
        else rng.poisson(rates).astype(np.uint32)
    )
    mapq_sums = (counts.astype(np.uint64) * np.uint64(mapq)).astype(np.uint32)
    return write_synthetic_sample(
        path,
        counts,
        contigs=contigs,
        starts=starts,
        ends=ends,
        contig_lengths=contig_lengths,
        bin_size=bin_size,
        mapq_sums=mapq_sums,
    )


def _build_cohort(
    root: Path,
    *,
    contig_lengths: dict[str, int],
    bin_size: int,
    n_female: int,
    n_male: int,
    base_rate: float,
    arm_wave_rms: float,
    rng: np.random.Generator,
) -> tuple[Path, list[str], list[int], list[int], NDArray[np.float64]]:
    contigs, starts, ends = _build_grid(contig_lengths, bin_size)
    bin_profile = np.clip(rng.lognormal(0.0, 0.08, size=len(contigs)), 0.65, 1.45)

    entries: list[SamplesheetEntry] = []
    for idx in range(n_female + n_male):
        is_male = idx >= n_female
        rates = _sample_rates(
            contigs,
            starts,
            ends,
            contig_lengths,
            base_rate=base_rate * float(rng.uniform(0.85, 1.15)),
            bin_profile=bin_profile,
            chrx_nonpar=0.5 if is_male else 1.0,
            chrx_par=1.0,
            chry_mult=0.5 if is_male else 0.0004,
            wave_amp=float(rng.normal(0.0, arm_wave_rms * math.sqrt(2.0))),
            wave_phase=float(rng.uniform(0.0, 2.0 * math.pi)),
        )
        sp = _write_sample(
            root / f"ctrl_{idx:02d}.ccnv",
            rates,
            contigs,
            starts,
            ends,
            contig_lengths,
            bin_size,
            rng,
        )
        entries.append(SamplesheetEntry(filepath=sp))

    sex_contigs = tuple(c for c in ("chrX", "chrY") if c in contig_lengths)
    ref_path = build_reference(
        ReferenceConfig(
            entries=tuple(entries),
            prefix=root / "cohort_ref",
            bin_size=bin_size,
            sex_contigs=sex_contigs,
            sex_signal_contig="chrY" if "chrY" in sex_contigs else None,
            min_cohort_size=n_female + n_male,
            min_sex_group_size=max(1, min(n_female, n_male)),
            seed=42,
        )
    )
    return ref_path, contigs, starts, ends, bin_profile


def _covered_bp(segs: tuple[SegmentResult, ...], contig: str, call: str) -> int:
    return sum(s.end - s.start for s in segs if s.contig == contig and s.call == call)


class TestGermlineGonosomePloidyInvariance(unittest.TestCase):
    def test_anchored_cohort_recovers_sca_karyotypes_without_par_or_chry_artifacts(
        self,
    ) -> None:
        rng = np.random.default_rng(42)
        self.enterContext(patch("ccnv.features.sex._HUMAN_CHRX_LENGTHS", (20_000_000,)))
        self.enterContext(patch("ccnv.features.sex._HUMAN_CHRY_LENGTHS", (15_000_000,)))
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            ref_path, contigs, starts, ends, prof = _build_cohort(
                root,
                contig_lengths=_FULL_LENGTHS,
                bin_size=_BIN_50K,
                n_female=8,
                n_male=8,
                base_rate=500.0,
                arm_wave_rms=0.0045,
                rng=rng,
            )
            cases = (
                ("45X", "female", 0.5, 0.5, 0.0004, "chrX", "loss", 1, "chrY"),
                ("47XXX", "female", 1.5, 1.5, 0.0004, "chrX", "gain", 3, "chrY"),
                ("47XXY", "male", 1.0, 1.5, 0.5, "chrX", "gain", 2, "chrY"),
                ("47XYY", "male", 0.5, 1.5, 1.0, "chrY", "gain", 2, "chrX"),
            )
            for (
                lbl,
                exp_sex,
                x_np,
                x_par,
                y_m,
                tgt_c,
                exp_call,
                exp_cn,
                quiet_c,
            ) in cases:
                with self.subTest(karyotype=lbl):
                    rates = _sample_rates(
                        contigs,
                        starts,
                        ends,
                        _FULL_LENGTHS,
                        base_rate=500.0,
                        bin_profile=prof,
                        chrx_nonpar=x_np,
                        chrx_par=x_par,
                        chry_mult=y_m,
                    )
                    sp = _write_sample(
                        root / f"{lbl}.ccnv",
                        rates,
                        contigs,
                        starts,
                        ends,
                        _FULL_LENGTHS,
                        _BIN_50K,
                        rng,
                    )
                    out = run_predict(
                        PredictConfig(
                            sample=sp,
                            reference=ref_path,
                            prefix=root / f"pred_{lbl}",
                            plot=False,
                            vcf=False,
                        )
                    )
                    if out.qc_json_path is None:
                        self.fail("expected predict QC JSON")
                    qc = json.loads(out.qc_json_path.read_text(encoding="utf-8"))
                    self.assertEqual(qc["sex"], exp_sex)
                    auto_calls = [
                        s for s in out.segments if s.contig in _AUTO_LENGTHS and s.call
                    ]
                    quiet_calls = [
                        s for s in out.segments if s.contig == quiet_c and s.call
                    ]
                    self.assertEqual((auto_calls, quiet_calls), ([], []))
                    tgt_calls = [
                        s
                        for s in out.segments
                        if s.contig == tgt_c and s.call == exp_call
                    ]
                    self.assertGreaterEqual(len(tgt_calls), 1)
                    self.assertTrue(all(s.copy_number == exp_cn for s in tgt_calls))
                    exp_span = 16_000_000 if tgt_c == "chrX" else 7_400_000
                    self.assertGreaterEqual(
                        _covered_bp(out.segments, tgt_c, exp_call),
                        int(0.90 * exp_span),
                    )

    def test_flat_fasta_xy_reference_has_zero_false_calls(self) -> None:
        rng = np.random.default_rng(42)
        flat_lengths = {
            "chr1": 2_000_000,
            "chr2": 2_000_000,
            "chrX": 12_000_000,
            "chrY": 12_000_000,
        }
        self.enterContext(patch("ccnv.features.sex._HUMAN_CHRX_LENGTHS", (12_000_000,)))
        self.enterContext(patch("ccnv.features.sex._HUMAN_CHRY_LENGTHS", (12_000_000,)))
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            fasta_path = root / "flat_xy.fa"
            motif = "ACGT" * 25
            with fasta_path.open("w", encoding="utf-8") as fh:
                for cname, clen in flat_lengths.items():
                    fh.write(f">{cname}\n{(motif * (clen // len(motif)))[:clen]}\n")
            ref_path = build_reference(
                ReferenceConfig(
                    fasta=fasta_path,
                    prefix=root / "flat_ref",
                    bin_size=_BIN_50K,
                    sex_contigs=("chrX", "chrY"),
                    sex_signal_contig="chrY",
                )
            )
            contigs, starts, ends = _build_grid(flat_lengths, _BIN_50K)
            rates = _sample_rates(
                contigs,
                starts,
                ends,
                flat_lengths,
                base_rate=400.0,
                bin_profile=np.ones(len(contigs), dtype=np.float64),
                chrx_nonpar=0.5,
                chrx_par=1.0,
                chry_mult=0.5,
            )
            sp = _write_sample(
                root / "xy.ccnv",
                rates,
                contigs,
                starts,
                ends,
                flat_lengths,
                _BIN_50K,
                rng,
            )
            out = run_predict(
                PredictConfig(
                    sample=sp,
                    reference=ref_path,
                    prefix=root / "flat_xy",
                    plot=False,
                    vcf=False,
                )
            )
            if out.qc_json_path is None:
                self.fail("expected predict QC JSON")
            self.assertEqual(
                json.loads(out.qc_json_path.read_text(encoding="utf-8"))["sex"], "male"
            )
            self.assertEqual([s for s in out.segments if s.call is not None], [])


class TestGermlineMosaicTitrationsAndReporting(unittest.TestCase):
    def test_diploid_and_haploid_mosaic_titrations_across_bin_sizes_and_depths(
        self,
    ) -> None:
        rng = np.random.default_rng(42)
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            ref_50k, c50, s50, e50, prof50 = _build_cohort(
                root / "c50",
                contig_lengths=_FULL_LENGTHS,
                bin_size=_BIN_50K,
                n_female=8,
                n_male=8,
                base_rate=500.0,
                arm_wave_rms=0.0045,
                rng=rng,
            )

            # 1. Diploid read-mixing titrations at 50 kb across 0.1x, 1.5x, and 30x
            mosaic_errors: list[float] = []
            depth_grid = (
                ("0.1x", 33.3, (0.20, 0.25, 0.30, 0.50)),
                ("1.5x", 500.0, (0.10, 0.15, 0.20, 0.25, 0.30, 0.50)),
                ("30x", 10_000.0, (0.10, 0.15, 0.20, 0.25, 0.30, 0.50)),
            )
            for d_lbl, rate, fracs in depth_grid:
                for is_gain in (True, False):
                    exp_call = "gain" if is_gain else "loss"
                    sign = 1.0 if is_gain else -1.0
                    for m_true in fracs:
                        rates = _sample_rates(
                            c50,
                            s50,
                            e50,
                            _FULL_LENGTHS,
                            base_rate=rate,
                            bin_profile=prof50,
                            event=(
                                "chr1",
                                0,
                                20_000_000,
                                1.0 + sign * 0.5 * m_true,
                            ),
                        )
                        tag = f"dip_{d_lbl}_{exp_call}_{int(m_true * 100)}"
                        sp = _write_sample(
                            root / f"{tag}.ccnv",
                            rates,
                            c50,
                            s50,
                            e50,
                            _FULL_LENGTHS,
                            _BIN_50K,
                            rng,
                        )
                        out = run_predict(
                            PredictConfig(
                                sample=sp,
                                reference=ref_50k,
                                prefix=root / f"p_{tag}",
                                plot=False,
                                vcf=False,
                            )
                        )
                        hits = [
                            s
                            for s in out.segments
                            if s.contig == "chr1"
                            and s.call == exp_call
                            and (s.end - s.start) >= 10_000_000
                        ]
                        if m_true < 0.15:
                            self.assertEqual(hits, [], f"sub-floor called: {tag}")
                        else:
                            self.assertEqual(len(hits), 1, f"missed mosaic: {tag}")
                            seg = hits[0]
                            self.assertIsNone(seg.copy_number)
                            if seg.mosaic_fraction is None or seg.mosaic_ci is None:
                                self.fail(f"missing mosaic_fraction/CI for {tag}")
                            mosaic_errors.append(abs(seg.mosaic_fraction - m_true))

            # 2. Haploid 75% 45,X / 25% 46,XY and 25% 45,X / 75% 46,XY mixtures
            for d_lbl, rate in (("1.5x", 500.0), ("30x", 10_000.0)):
                for m_loss in (0.75, 0.25):
                    rates = _sample_rates(
                        c50,
                        s50,
                        e50,
                        _FULL_LENGTHS,
                        base_rate=rate,
                        bin_profile=prof50,
                        chrx_nonpar=0.5,
                        chrx_par=1.0,
                        chry_mult=0.5 * (1.0 - m_loss),
                    )
                    tag = f"hap_{d_lbl}_{int(m_loss * 100)}"
                    sp = _write_sample(
                        root / f"{tag}.ccnv",
                        rates,
                        c50,
                        s50,
                        e50,
                        _FULL_LENGTHS,
                        _BIN_50K,
                        rng,
                    )
                    out = run_predict(
                        PredictConfig(
                            sample=sp,
                            reference=ref_50k,
                            prefix=root / f"p_{tag}",
                            plot=False,
                            vcf=False,
                        )
                    )
                    if out.qc_json_path is None:
                        self.fail("expected predict QC JSON")
                    qc = json.loads(out.qc_json_path.read_text(encoding="utf-8"))
                    self.assertEqual(qc["sex"], "male")
                    y_calls = [
                        s
                        for s in out.segments
                        if s.contig == "chrY" and s.call == "loss"
                    ]
                    self.assertGreaterEqual(len(y_calls), 1)
                    y_seg = max(y_calls, key=lambda s: s.end - s.start)
                    self.assertEqual(y_seg.baseline_ploidy, 1)
                    self.assertIsNone(y_seg.copy_number)
                    if y_seg.mosaic_fraction is None:
                        self.fail("expected haploid mosaic_fraction on chrY")
                    mosaic_errors.append(abs(y_seg.mosaic_fraction - m_loss))
                    self.assertEqual(
                        [
                            s
                            for s in out.segments
                            if s.contig == "chrX" and s.call is not None
                        ],
                        [],
                    )

            mae = float(np.mean(mosaic_errors))
            self.assertLessEqual(mae, 0.03, f"mosaic MAE {mae:.4f} exceeded 0.03")

            # 3. 5 kb resolution: 20% mosaic recovery + preserved 0.1x focal CN=0 recall
            lengths_5k = {"chr1": 10_000_000, "chr2": 15_000_000, "chr3": 15_000_000}
            ref_5k, c5, s5, e5, prof5 = _build_cohort(
                root / "c5k",
                contig_lengths=lengths_5k,
                bin_size=5_000,
                n_female=6,
                n_male=6,
                base_rate=50.0,
                arm_wave_rms=0.004,
                rng=rng,
            )
            sp_5k_mos = _write_sample(
                root / "mos_5k_20.ccnv",
                _sample_rates(
                    c5,
                    s5,
                    e5,
                    lengths_5k,
                    base_rate=50.0,
                    bin_profile=prof5,
                    event=("chr1", 1_000_000, 9_000_000, 1.10),
                ),
                c5,
                s5,
                e5,
                lengths_5k,
                5_000,
                rng,
            )
            out_5k = run_predict(
                PredictConfig(
                    sample=sp_5k_mos,
                    reference=ref_5k,
                    prefix=root / "pred_5k_mos",
                    plot=False,
                    vcf=False,
                )
            )
            hits_5k = [
                s
                for s in out_5k.segments
                if s.contig == "chr1"
                and s.call == "gain"
                and (s.end - s.start) >= 6_000_000
            ]
            self.assertEqual(len(hits_5k), 1)
            self.assertIsNone(hits_5k[0].copy_number)
            self.assertAlmostEqual(
                float(hits_5k[0].mosaic_fraction or 0.0), 0.20, delta=0.03
            )

            sp_cn0 = _write_sample(
                root / "del_01x_cn0.ccnv",
                _sample_rates(
                    c5,
                    s5,
                    e5,
                    lengths_5k,
                    base_rate=3.33,
                    bin_profile=prof5,
                    event=("chr1", 4_000_000, 4_100_000, 0.0),
                ),
                c5,
                s5,
                e5,
                lengths_5k,
                5_000,
                rng,
            )
            out_cn0 = run_predict(
                PredictConfig(
                    sample=sp_cn0,
                    reference=ref_5k,
                    prefix=root / "pred_01x_cn0",
                    plot=False,
                    vcf=False,
                )
            )
            cn0_calls = [
                s
                for s in out_cn0.segments
                if s.contig == "chr1"
                and s.call == "loss"
                and s.copy_number == 0
                and s.start < 4_100_000
                and s.end > 4_000_000
            ]
            self.assertEqual(len(cn0_calls), 1)

    def test_mosaic_full_reporting_and_no_mosaic_opt_out(self) -> None:
        rng = np.random.default_rng(42)
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            ref_path, contigs, starts, ends, prof = _build_cohort(
                root / "rep_ref",
                contig_lengths=_AUTO_LENGTHS,
                bin_size=_BIN_50K,
                n_female=6,
                n_male=6,
                base_rate=1000.0,
                arm_wave_rms=0.002,
                rng=rng,
            )
            cyto_path = root / "cyto.txt"
            cyto_path.write_text(
                "chr1\t0\t10000000\tp12\tgneg\n"
                "chr1\t10000000\t20000000\tq21\tgpos50\n"
                "chr2\t0\t40000000\tq11\tgneg\n"
                "chr3\t0\t40000000\tq11\tgneg\n",
                encoding="utf-8",
            )
            sample_20 = _write_sample(
                root / "mos20.ccnv",
                _sample_rates(
                    contigs,
                    starts,
                    ends,
                    _AUTO_LENGTHS,
                    base_rate=2000.0,
                    bin_profile=prof,
                    event=("chr1", 2_000_000, 18_000_000, 1.10),
                ),
                contigs,
                starts,
                ends,
                _AUTO_LENGTHS,
                _BIN_50K,
                rng,
                deterministic=True,
            )
            out = run_predict(
                PredictConfig(
                    sample=sample_20,
                    reference=ref_path,
                    prefix=root / "mos20_out",
                    cytobands=cyto_path,
                    plot=True,
                    vcf=True,
                )
            )
            mos_calls = [
                s
                for s in out.segments
                if s.contig == "chr1"
                and s.call == "gain"
                and s.copy_number is None
                and s.mosaic_fraction is not None
            ]
            self.assertEqual(len(mos_calls), 1)
            self.assertAlmostEqual(
                float(mos_calls[0].mosaic_fraction or 0.0), 0.20, delta=0.01
            )

            with gzip.open(out.segments_bed, "rt", encoding="utf-8") as fh:
                seg_lines = [ln.split("\t") for ln in fh.read().splitlines()]
            self.assertEqual(tuple(seg_lines[0]), SEGMENTS_BED_HEADER)
            self.assertEqual(len(SEGMENTS_BED_HEADER), 11)
            gain_bed = [r for r in seg_lines[1:] if r[7] == "gain"]
            self.assertEqual(len(gain_bed), 1)
            mf_bed, lo_bed, hi_bed = (float(gain_bed[0][i]) for i in (8, 9, 10))
            self.assertLessEqual(lo_bed, mf_bed)
            self.assertLessEqual(mf_bed, hi_bed)

            with gzip.open(out.calls_bed, "rt", encoding="utf-8") as fh:
                call_lines = [ln.split("\t") for ln in fh.read().splitlines()]
            self.assertEqual(tuple(call_lines[0]), CALLS_BED_HEADER)
            self.assertEqual(len(CALLS_BED_HEADER), 10)
            self.assertEqual(len(call_lines), 2)
            self.assertIn("x3[0.20]", call_lines[1][9])

            if out.calls_vcf is None:
                self.fail("expected calls_vcf")
            with pysam.VariantFile(str(out.calls_vcf)) as vf:
                hdr_txt = str(vf.header)
                self.assertIn("ID=MOSAIC_FRAC,", hdr_txt)
                self.assertIn("ID=MOSAIC_CI,", hdr_txt)
                recs = list(vf)
                self.assertEqual(len(recs), 1)
                self.assertAlmostEqual(
                    float(recs[0].info["MOSAIC_FRAC"]), mf_bed, places=3
                )
                ci_vcf = recs[0].info["MOSAIC_CI"]
                self.assertEqual(len(ci_vcf), 2)
                self.assertAlmostEqual(float(ci_vcf[0]), lo_bed, places=3)
                self.assertAlmostEqual(float(ci_vcf[1]), hi_bed, places=3)
                self.assertIn("x3[0.20]", str(recs[0].info["ISCN"]))

            if out.plot_html is None or out.qc_json_path is None:
                self.fail("expected plot_html and predict_qc.json")
            vm_out = run_viewer_in_node(
                self,
                out.plot_html.read_text(encoding="utf-8"),
                actions=[{"kind": "click_id", "id": "ab-export-btn"}],
            )
            self.assertIn(f"mos ({mf_bed * 100:.1f}%)", str(vm_out["tbodyHtml"]))
            self.assertAlmostEqual(mf_bed, 0.20, delta=0.005)
            tsv_lines = str(vm_out["tsvText"]).strip().splitlines()
            tsv_hdr = tsv_lines[0].split("\t")
            mf_col = tsv_hdr.index("copy_number") + 1
            self.assertEqual(tsv_hdr[mf_col], "mosaic_fraction")
            self.assertAlmostEqual(
                float(tsv_lines[1].split("\t")[mf_col]), mf_bed, places=3
            )
            qc_on = json.loads(out.qc_json_path.read_text(encoding="utf-8"))
            self.assertEqual(qc_on["cnv_summary"]["mosaic_calls"], 1)

            # --no-mosaic opt-out suppresses 20% mosaic while preserving CN=3
            out_off = run_predict(
                PredictConfig(
                    sample=sample_20,
                    reference=ref_path,
                    prefix=root / "mos20_off",
                    mosaic=False,
                    plot=False,
                    vcf=False,
                )
            )
            self.assertEqual([s for s in out_off.segments if s.call is not None], [])
            if out_off.qc_json_path is None:
                self.fail("expected predict_qc.json")
            self.assertEqual(
                json.loads(out_off.qc_json_path.read_text(encoding="utf-8"))[
                    "cnv_summary"
                ]["mosaic_calls"],
                0,
            )

            sample_cn3 = _write_sample(
                root / "cn3.ccnv",
                _sample_rates(
                    contigs,
                    starts,
                    ends,
                    _AUTO_LENGTHS,
                    base_rate=1000.0,
                    bin_profile=prof,
                    event=("chr1", 2_000_000, 18_000_000, 1.50),
                ),
                contigs,
                starts,
                ends,
                _AUTO_LENGTHS,
                _BIN_50K,
                rng,
                deterministic=True,
            )
            out_cn3 = run_predict(
                PredictConfig(
                    sample=sample_cn3,
                    reference=ref_path,
                    prefix=root / "cn3_off",
                    mosaic=False,
                    plot=False,
                    vcf=False,
                )
            )
            cn3_calls = [
                s for s in out_cn3.segments if s.contig == "chr1" and s.call == "gain"
            ]
            self.assertEqual(len(cn3_calls), 1)
            self.assertEqual(cn3_calls[0].copy_number, 3)

    def test_euploid_wave_and_subfloor_specificity_across_depths(self) -> None:
        rng = np.random.default_rng(42)
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            ref_path, contigs, starts, ends, prof = _build_cohort(
                root / "spec_ref",
                contig_lengths=_AUTO_LENGTHS,
                bin_size=_BIN_50K,
                n_female=8,
                n_male=8,
                base_rate=500.0,
                arm_wave_rms=0.0045,
                rng=rng,
            )
            spec_cases: tuple[
                tuple[str, float, float, tuple[str, int, int, float] | None], ...
            ] = (
                ("wave", 0.018, 0.4, None),
                ("sub11", 0.0, 0.0, ("chr2", 8_000_000, 20_000_000, 1.055)),
            )
            for d_lbl, rate in (("0.1x", 33.3), ("1.5x", 500.0), ("30x", 10_000.0)):
                for tag, w_amp, w_phase, ev in spec_cases:
                    rates = _sample_rates(
                        contigs,
                        starts,
                        ends,
                        _AUTO_LENGTHS,
                        base_rate=rate,
                        bin_profile=prof,
                        wave_amp=w_amp,
                        wave_phase=w_phase,
                        event=ev,
                    )
                    sp = _write_sample(
                        root / f"{tag}_{d_lbl}.ccnv",
                        rates,
                        contigs,
                        starts,
                        ends,
                        _AUTO_LENGTHS,
                        _BIN_50K,
                        rng,
                    )
                    out = run_predict(
                        PredictConfig(
                            sample=sp,
                            reference=ref_path,
                            prefix=root / f"p_{tag}_{d_lbl}",
                            plot=False,
                            vcf=False,
                        )
                    )
                    fps = [
                        s
                        for s in out.segments
                        if s.call is not None and (s.end - s.start) >= 5_000_000
                    ]
                    self.assertEqual(fps, [], f"{tag} FP at {d_lbl}: {fps}")


class TestRepeatAutoMaskingMapqAndConfigValidation(unittest.TestCase):
    def test_trimmed_dispersion_masks_multisample_repeats_preserves_rare_cn0(
        self,
    ) -> None:
        rng = np.random.default_rng(42)
        n_bins, n_samples = 120, 25
        v_shot = np.full(n_bins, 0.01, dtype=np.float64)
        f_loco = np.ones(n_bins, dtype=np.float64)
        usable = np.ones(n_bins, dtype=np.bool_)
        r_store = rng.normal(0.0, math.sqrt(0.012), size=(n_bins, n_samples)).astype(
            np.float32
        )
        r_store[10:15, :] = rng.normal(0.0, 0.45, size=(5, n_samples)).astype(
            np.float32
        )
        r_store[50:53, 0] = -4.5

        masked = detect_dispersion_outlier_bins(
            r_store, f_loco, v_shot, usable, trim_frac=0.01, phi_floor=0.04
        )
        self.assertTrue(bool(np.all(masked[10:15])))
        self.assertFalse(bool(np.any(masked[50:53])))
        normal = np.ones(n_bins, dtype=np.bool_)
        normal[10:15] = False
        self.assertFalse(bool(np.any(masked[normal])))

    def test_non_nested_rebinning_preserves_mapq_sum_and_w_mapq(self) -> None:
        n_5k = 60
        counts_5k = np.full(n_5k, 100, dtype=np.uint32)
        mapq_5k = np.empty(n_5k, dtype=np.uint32)
        mapq_5k[:30] = 6_000
        mapq_5k[30:] = 1_000

        bufs_5k = make_sample_buffers(
            {"chr1": n_5k * 5_000}, 5_000, counts_5k, mapq_sums=mapq_5k
        )
        bufs_7k5 = rebin_sample_buffers(bufs_5k, 7_500)
        self.assertEqual((bufs_7k5.meta.bin_size, bufs_7k5.num_rows), (7_500, 40))
        self.assertTrue(
            bool(
                np.all(
                    bufs_7k5.mapq_sum.astype(np.uint64)
                    <= 60 * bufs_7k5.count.astype(np.uint64)
                )
            )
        )
        mean_q = bufs_7k5.mapq_sum.astype(np.float64) / np.maximum(
            bufs_7k5.count.astype(np.float64), 1.0
        )
        self.assertAlmostEqual(float(np.median(mean_q[:18])), 60.0, delta=0.5)
        self.assertAlmostEqual(float(np.median(mean_q[22:])), 10.0, delta=0.5)

        n_7k5 = bufs_7k5.num_rows
        starts = np.arange(n_7k5, dtype=np.int64) * 7_500
        bm = replace(
            make_branch_model(
                ("chr1",) * n_7k5,
                bufs_7k5.count.astype(np.float64),
                branch=BRANCH_AUTOSOMAL,
                bin_size=7_500,
                starts=starts,
                ends=starts + 7_500,
                pca_mean=150.0,
                bio_dispersion=0.0,
                ref_mean_mapq=np.full(n_7k5, 60.0, dtype=np.float32),
            ),
            mapq_sum=bufs_7k5.mapq_sum,
        )
        cfg = PredictConfig(
            sample=Path("s.ccnv"),
            reference=Path("r.ccnv"),
            prefix=Path("p"),
            min_reference_bins=1,
        )
        norm_res = normalize_branch(bm, cfg)
        w_hi = float(np.median(norm_res.weights[:18]))
        w_lo = float(np.median(norm_res.weights[22:]))
        self.assertAlmostEqual(w_lo / w_hi, (10.0 / 30.0) ** 2, delta=0.02)

    def test_predict_config_mosaic_validation(self) -> None:
        s, r, p = Path("sample.ccnv"), Path("ref.ccnv"), Path("out")
        default_cfg = PredictConfig(sample=s, reference=r, prefix=p)
        self.assertTrue(default_cfg.mosaic)
        self.assertAlmostEqual(default_cfg.min_mosaic_fraction, 0.15)
        self.assertFalse(
            PredictConfig(sample=s, reference=r, prefix=p, mosaic=False).mosaic
        )
        self.assertAlmostEqual(
            PredictConfig(
                sample=s, reference=r, prefix=p, min_mosaic_fraction=0.05
            ).min_mosaic_fraction,
            0.05,
        )
        self.assertAlmostEqual(
            PredictConfig(
                sample=s, reference=r, prefix=p, min_mosaic_fraction=0.85
            ).min_mosaic_fraction,
            0.85,
        )
        for bad_frac in (0.049, 0.851, -0.1, 1.0, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                PredictConfig(
                    sample=s, reference=r, prefix=p, min_mosaic_fraction=bad_frac
                )
        with self.assertRaises(ValueError):
            PredictConfig(sample=s, reference=r, prefix=p, min_mosaic_fraction=True)

    def test_cli_predict_mosaic_and_advisory_twins_flags(self) -> None:
        from unittest.mock import patch

        from typer.testing import CliRunner

        from ccnv.cli import app

        runner = CliRunner()
        help_res = runner.invoke(
            app,
            ["predict", "--help"],
            env={"COLUMNS": "200", "TERM": "xterm-256color"},
        )
        self.assertEqual(help_res.exit_code, 0, help_res.output)
        plain_help = re.sub(r"\x1b\[[0-9;]*m", "", help_res.output)
        self.assertIn("--mosaic", plain_help)
        self.assertIn("--no-mosaic", plain_help)
        self.assertIn("--min-mosaic-fraction", plain_help)
        self.assertIn("advisory", plain_help.lower())

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            s_path = root / "s.ccnv"
            r_path = root / "r.ccnv"
            s_path.write_bytes(b"PAR1")
            r_path.write_bytes(b"PAR1")
            with patch("ccnv.predict.run") as run_mock:
                res = runner.invoke(app, ["predict", str(s_path), str(r_path)])
                self.assertEqual(res.exit_code, 0, res.output)
                cfg = run_mock.call_args.args[0]
                self.assertTrue(cfg.mosaic)
                self.assertAlmostEqual(cfg.min_mosaic_fraction, 0.15)
            with patch("ccnv.predict.run") as run_mock:
                res = runner.invoke(
                    app,
                    [
                        "predict",
                        str(s_path),
                        str(r_path),
                        "--no-mosaic",
                        "--min-mosaic-fraction",
                        "0.25",
                    ],
                )
                self.assertEqual(res.exit_code, 0, res.output)
                cfg = run_mock.call_args.args[0]
                self.assertFalse(cfg.mosaic)
                self.assertAlmostEqual(cfg.min_mosaic_fraction, 0.25)
            for bad in ("0.04", "0.90", "nan", "inf"):
                bad_res = runner.invoke(
                    app,
                    ["predict", str(s_path), str(r_path), "--min-mosaic-fraction", bad],
                )
                self.assertNotEqual(bad_res.exit_code, 0, f"expected failure for {bad}")


if __name__ == "__main__":
    unittest.main()
