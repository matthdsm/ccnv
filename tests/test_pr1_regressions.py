"""Regression tests for PR 1 numerical, SCA prior, twin, origin, and PELT fixes."""

from __future__ import annotations

import itertools
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import ruptures as rpt
from helpers import make_sample_buffers, metadata_for
from scipy.stats import norm
from test_qc import _make_predict_sample_table
from test_stats_segmentation import WeightedL2Cost

from ccnv._core import pelt_weighted_l2
from ccnv.features._prenatal_lod import _compute_prenatal_lod
from ccnv.features.prenatal import _evaluate_sca_and_active_ff, predict_prenatal
from ccnv.features.prenatal_origin import (
    annotate_sample_prenatal_segments,
    classify_segment_origin_5state,
)
from ccnv.models import (
    BRANCH_AUTOSOMAL,
    BRANCH_FEMALE_SEX,
    BRANCH_PRENATAL_AUTOSOMAL,
    BRANCH_PRENATAL_FFY,
    BinResult,
    BranchFitArrays,
    FetalFractionResult,
    PredictError,
    PrenatalModelMetadata,
    SampleBuffers,
    SampleMetadata,
    SCAResult,
    SegmentResult,
)
from ccnv.predict import _sample_gc_from_inputs
from ccnv.qc.predict import build_predict_qc_payload, write_predict_qc_json
from ccnv.reference import assemble_reference_table
from ccnv.stats.mosaic import integrate_bounded_loglik_gl16_summary
from ccnv.stats.prenatal_sca import (
    DEFAULT_SCA_ANEUPLOID_PRIOR,
    SCA_ANEUPLOID_PRIOR_ENV,
    _truncated_normal_lower_mean,
    classify_sca_ray_4d,
    classify_twin_pregnancy,
    fuse_active_fetal_fraction_student_t4,
    resolve_sca_priors,
)


class TestPR1NumericalRegressions(unittest.TestCase):
    def test_delayed_pruning_beats_ruptures_premature_prune_counterexamples(
        self,
    ) -> None:
        def _total_cost(signal: np.ndarray, bkps: list[int], penalty: float) -> float:
            cost = WeightedL2Cost().fit(signal)
            total = 0.0
            start = 0
            for end in bkps:
                total += cost.error(start, end) + penalty
                start = end
            return total

        cases = [
            (np.array([0.0, 0.0, 0.0, 20.0, -20.0]), 40.0, 840.0, 880.0),
            (np.array([0.0, 0.0, 0.0, 3.0, -3.0]), 1.0, 19.0, 20.0),
        ]
        for vals, penalty, opt_cost, rpt_cost in cases:
            sig = np.column_stack((vals, np.ones_like(vals)))
            rust_bkps = pelt_weighted_l2(sig, penalty, 2, 1)
            rpt_bkps = [
                int(bp)
                for bp in rpt.Pelt(custom_cost=WeightedL2Cost(), min_size=2, jump=1)
                .fit(sig)
                .predict(pen=penalty)
            ]
            self.assertEqual(rust_bkps, [5])
            self.assertAlmostEqual(_total_cost(sig, rust_bkps, penalty), opt_cost)
            self.assertEqual(rpt_bkps, [2, 5])
            self.assertAlmostEqual(_total_cost(sig, rpt_bkps, penalty), rpt_cost)

    def test_pelt_matches_exact_optimal_partitioning_on_random_short_arrays(
        self,
    ) -> None:
        rng = np.random.default_rng(202612)
        min_sizes = (1, 2, 3, 5)
        jumps = (1, 2, 3)
        for trial in range(60):
            n = int(rng.integers(5, 25))
            vals = rng.normal(0.0, 2.0, size=n)
            weights = rng.uniform(0.25, 10.0, size=n)
            sig = np.column_stack((vals, weights))
            ms = min_sizes[trial % len(min_sizes)]
            jp = jumps[(trial // len(min_sizes)) % len(jumps)]
            pen = float(rng.uniform(0.5, 40.0))
            cost = WeightedL2Cost().fit(sig)
            if n < 2 * ms:
                want = [n]
            else:
                best = [math.inf] * (n + 1)
                prev = [0] * (n + 1)
                best[0] = 0.0
                adm: list[int] = []
                for bkp in [k for k in range(0, n, jp) if k >= ms] + [n]:
                    nt = ((bkp - ms) // jp) * jp
                    if not adm or adm[-1] != nt:
                        adm.append(nt)
                    for t in adm:
                        if not math.isfinite(best[t]):
                            continue
                        cand = best[t] + cost.error(t, bkp) + pen
                        if cand < best[bkp]:
                            best[bkp] = cand
                            prev[bkp] = t
                want = []
                cur = n
                while cur > 0:
                    want.append(cur)
                    cur = prev[cur]
                want.reverse()
            got = pelt_weighted_l2(sig, pen, ms, jp)
            self.assertEqual(
                got, want, f"trial={trial} n={n} ms={ms} jp={jp} pen={pen}"
            )

    def test_resolve_sca_priors_env_overrides_and_validation(self) -> None:
        pf = resolve_sca_priors("F", env={})
        self.assertAlmostEqual(pf["XO"], DEFAULT_SCA_ANEUPLOID_PRIOR)
        self.assertAlmostEqual(pf["XXX"], DEFAULT_SCA_ANEUPLOID_PRIOR)
        self.assertAlmostEqual(sum(pf.values()), 1.0, places=12)

        pm = resolve_sca_priors("M", env={SCA_ANEUPLOID_PRIOR_ENV: "0.05"})
        self.assertAlmostEqual(pm["XXY"], 0.05)
        self.assertAlmostEqual(pm["XYY"], 0.05)
        self.assertAlmostEqual(pm["XY"], 1.0 - 0.10 - 3e-6, places=12)

        p_ov = resolve_sca_priors(
            "F",
            env={SCA_ANEUPLOID_PRIOR_ENV: "0.01", "CCNV_SCA_PRIOR_XO": "0.03"},
        )
        self.assertAlmostEqual(p_ov["XO"], 0.03)
        self.assertAlmostEqual(p_ov["XXX"], 0.01)

        for bad_env in (
            {SCA_ANEUPLOID_PRIOR_ENV: "not-a-float"},
            {SCA_ANEUPLOID_PRIOR_ENV: "0.0"},
            {SCA_ANEUPLOID_PRIOR_ENV: "0.6"},
            {"CCNV_SCA_PRIOR_XO": "0.8", "CCNV_SCA_PRIOR_XXX": "0.3"},
        ):
            with self.assertRaises(ValueError):
                resolve_sca_priors("F", env=bad_env)

    def test_student_t4_curvature_se_is_continuous_under_discordance(self) -> None:
        ses = [
            fuse_active_fetal_fraction_student_t4([0.10, 0.10 + d], [0.01, 0.01])[1]
            for d in (0.0, 0.01, 0.015, 0.02, 0.025, 0.03, 0.04, 0.06, 0.10)
        ]
        for prev_se, next_se in itertools.pairwise(ses):
            self.assertGreaterEqual(next_se, prev_se - 1e-12)

    def test_twin_continuity_capped_sigma_u_and_truncated_normal_fm_ff(self) -> None:
        e_below = _truncated_normal_lower_mean(0.05, 0.02, 0.10)
        e_at = _truncated_normal_lower_mean(0.10, 0.02, 0.10)
        e_far = _truncated_normal_lower_mean(-0.20, 0.02, 0.10)
        self.assertGreater(e_below, 0.10)
        self.assertGreater(e_at, e_below)
        self.assertTrue(math.isfinite(e_far) and e_far >= 0.10)

        res_fm = classify_twin_pregnancy(
            fetal_sex="M",
            chry_score=2e-4,
            yfrac_threshold=4e-5,
            ffy=0.12,
            sigma_ffy=0.005,
            delta_x=-0.06,
            sigma_x=0.008,
            ffa=0.10,
            sigma_ffa=0.015,
            ff_size=0.10,
            sigma_size=0.015,
            active_ff=0.12,
            active_ff_se=0.005,
            active_ff_source="FFY",
            twins=True,
        )
        self.assertTrue(math.isfinite(res_fm.active_ff) and res_fm.active_ff >= 0.12)

        res_zero = classify_twin_pregnancy(
            fetal_sex="M",
            chry_score=2e-4,
            yfrac_threshold=4e-5,
            ffy=0.0,
            sigma_ffy=0.01,
            delta_x=0.0,
            sigma_x=0.01,
            ffa=0.0,
            sigma_ffa=0.02,
            ff_size=None,
            sigma_size=0.02,
            active_ff=0.0,
            active_ff_se=0.01,
            active_ff_source="FFY",
            twins=True,
        )
        self.assertTrue(math.isfinite(res_zero.active_ff))

    def test_qc_payload_records_sca_priors_and_env_validation(self) -> None:
        table = _make_predict_sample_table()
        priors = {
            "XX": 0.995997,
            "XO": 0.002,
            "XXX": 0.002,
            "XY": 1e-6,
            "XXY": 1e-6,
            "XYY": 1e-6,
        }
        pr_with = FetalFractionResult(
            "F",
            0.10,
            "FFA",
            None,
            0.10,
            0.10,
            1.0,
            0.0,
            0.004,
            SCAResult("XX", False, 0.995, 0.1, priors=priors),
        )
        payload = build_predict_qc_payload(
            "prenatal", table, (), prenatal_result=pr_with
        )
        prenatal_block = payload["prenatal"]
        assert isinstance(prenatal_block, dict)
        sca_block = prenatal_block["sca"]
        assert isinstance(sca_block, dict)
        self.assertEqual(sca_block["priors"], priors)

        pr_wo = FetalFractionResult(
            "F",
            0.10,
            "FFA",
            None,
            0.10,
            0.10,
            1.0,
            0.0,
            0.004,
            SCAResult("XX", False, 0.995, 0.1),
        )
        payload_wo = build_predict_qc_payload(
            "prenatal", table, (), prenatal_result=pr_wo
        )
        prenatal_wo = payload_wo["prenatal"]
        assert isinstance(prenatal_wo, dict)
        sca_wo = prenatal_wo["sca"]
        assert isinstance(sca_wo, dict)
        self.assertNotIn("priors", sca_wo)

        meta = PrenatalModelMetadata(
            prenatal_bin_size=100_000,
            yfrac_threshold=0.002,
            ffy_slope=1.0,
            olm_weights=[1.0],
            olm_bias=0.0,
            female_chrx_ratio_mean=1.0,
            female_chrx_ratio_std=0.01,
        )
        with (
            patch.dict("os.environ", {"CCNV_SCA_ANEUPLOID_PRIOR": "invalid"}),
            self.assertRaises(PredictError),
        ):
            _evaluate_sca_and_active_ff("F", None, None, 0.0, 0.10, 1.0, meta)

    def test_fm_twin_ambiguity_warning_only_on_xxy_or_discordant_mixed(self) -> None:
        from ccnv.models.metadata import ArtifactKind

        c_lens = {
            "chr1": 1_000_000,
            "chr2": 1_000_000,
            "chrX": 1_000_000,
            "chrY": 300_000,
        }
        pm = PrenatalModelMetadata(
            prenatal_bin_size=100_000,
            yfrac_threshold=0.0005,
            ffy_slope=1.0,
            olm_weights=[1.0],
            olm_bias=-1.5,
            female_chrx_ratio_mean=1.0,
            female_chrx_ratio_std=0.01,
            alpha_1=-0.5,
            ffy_std=0.01,
            ffa_std=0.01,
            msy_bg_rate=0.0,
            clean_msy_bins=list(range(60)),
        )
        ref_meta = metadata_for(
            ArtifactKind.REFERENCE,
            contig_lengths=c_lens,
            values={
                "model": {
                    "branches": [
                        BRANCH_AUTOSOMAL,
                        BRANCH_FEMALE_SEX,
                        BRANCH_PRENATAL_AUTOSOMAL,
                        BRANCH_PRENATAL_FFY,
                    ],
                    "bin_size": 100_000,
                    "mode": "prenatal",
                    "prenatal_bin_size": 100_000,
                    "sex_signal_contig": "chrY",
                    "sex_cutoff": 0.0005,
                }
            },
        )
        auto_fit = BranchFitArrays(
            branch=BRANCH_PRENATAL_AUTOSOMAL,
            contigs=tuple(["chr1"] * 10 + ["chr2"] * 10),
            starts=np.tile(np.arange(10, dtype=np.int64) * 100_000, 2),
            ends=np.tile(np.arange(1, 11, dtype=np.int64) * 100_000, 2),
            masked=np.zeros(20, dtype=np.bool_),
            pca_mean=np.zeros(20, dtype=np.float64),
            pca_loadings=np.zeros((20, 1), dtype=np.float32),
            null_mean=np.zeros(20, dtype=np.float64),
            bio_dispersion=np.zeros(20, dtype=np.float32),
            gc=np.full(20, 0.45, dtype=np.float64),
            mappability=np.ones(20, dtype=np.float64),
        )
        ffy_fit = BranchFitArrays(
            branch=BRANCH_PRENATAL_FFY,
            contigs=("chrY",) * 60,
            starts=np.arange(60, dtype=np.int64) * 5_000,
            ends=np.arange(1, 61, dtype=np.int64) * 5_000,
            masked=np.zeros(60, dtype=np.bool_),
            pca_mean=np.zeros(60, dtype=np.float64),
            null_mean=np.zeros(60, dtype=np.float64),
            bio_dispersion=np.zeros(60, dtype=np.float32),
            gc=np.full(60, 0.45, dtype=np.float64),
            mappability=np.ones(60, dtype=np.float64),
        )
        import json

        from ccnv.models.prenatal_meta import PRENATAL_METADATA_KEY

        ref_tbl = assemble_reference_table(
            [auto_fit, ffy_fit],
            metadata=ref_meta
            | {PRENATAL_METADATA_KEY: json.dumps(pm.to_dict()).encode("utf-8")},
        )
        counts_5k = np.concatenate(
            [
                np.full(200, 100.0),
                np.full(200, 100.0),
                np.full(200, 96.0),
                np.full(60, 8.0),
            ]
        )
        sample_5k = make_sample_buffers(c_lens, bin_size=5_000, counts=counts_5k)
        for sca_call, expect_warn in (
            ("XY", False),
            ("XXY", True),
            ("DISCORDANT_MIXED", True),
        ):
            fake_sca = SCAResult(sca_call, sca_call != "XY", 0.99, 0.0)
            with (
                patch(
                    "ccnv.features.prenatal._evaluate_sca_and_active_ff",
                    return_value=(fake_sca, 0.16, 0.01, "FUSED"),
                ),
                patch(
                    "ccnv.features.prenatal.classify_twin_pregnancy",
                    return_value=classify_twin_pregnancy(
                        fetal_sex="M",
                        chry_score=0.002,
                        yfrac_threshold=0.0005,
                        ffy=0.08,
                        sigma_ffy=0.005,
                        delta_x=-0.04,
                        sigma_x=0.008,
                        ffa=0.16,
                        sigma_ffa=0.01,
                        ff_size=0.16,
                        sigma_size=0.01,
                        active_ff=0.16,
                        active_ff_se=0.01,
                        active_ff_source="FUSED",
                        twins=True,
                    ),
                ),
            ):
                res = predict_prenatal(sample_5k, ref_tbl, pm, twins=True)
            self.assertEqual(res.fetal_sexes, ("F", "M"))
            self.assertEqual(
                "fm_twin_cotwin_sca_ambiguity" in res.warnings, expect_warn
            )

    def test_origin_prior_smooth_across_10mb_and_lod_fallback_unscaled_vsys(
        self,
    ) -> None:
        _, p_lo, _, _ = classify_segment_origin_5state(
            1.05,
            None,
            None,
            None,
            None,
            0.10,
            0.01,
            True,
            sigma_r=0.01,
            span_bp=9_999_999,
        )
        _, p_hi, _, _ = classify_segment_origin_5state(
            1.05,
            None,
            None,
            None,
            None,
            0.10,
            0.01,
            True,
            sigma_r=0.01,
            span_bp=10_000_000,
        )
        for state in p_lo:
            self.assertLess(abs(p_lo[state] - p_hi[state]), 0.01)

        v_sys = 4e-4
        z_t = 5.0 + 2.3263479
        lod_hi = _compute_prenatal_lod(
            sample_depth_per_mb=1e9,
            sys_var_per_mb=v_sys,
            z_threshold=5.0,
            lod_scale=1.0,
            bins=None,
        )
        self.assertAlmostEqual(
            lod_hi.lod_ff_35mb, 2.0 * z_t * math.sqrt(v_sys), places=4
        )
        self.assertLessEqual(lod_hi.lod_ff_35mb, lod_hi.lod_ff_3mb)

        lod_mod = _compute_prenatal_lod(
            sample_depth_per_mb=10_000.0,
            sys_var_per_mb=v_sys,
            z_threshold=5.0,
            lod_scale=1.0,
            bins=None,
        )
        self.assertLess(lod_mod.lod_ff_35mb, lod_mod.lod_ff_3mb)

    def test_gc_stratified_motif_raking_neutralizes_high_gc_maternal_bias(self) -> None:
        n_c1, n_c2 = 50, 5
        bin_sz = 100_000
        n_tot = n_c1 + n_c2
        pf8 = np.array([0.28, 0.22, 0.10, 0.10, 0.08, 0.08, 0.07, 0.07], float)
        pm8 = np.array([0.08, 0.08, 0.12, 0.12, 0.15, 0.15, 0.15, 0.15], float)
        p_low = np.array([0.10, 0.10, 0.13, 0.13, 0.14, 0.14, 0.13, 0.13], float)
        p_high = np.array([0.26, 0.22, 0.10, 0.10, 0.08, 0.08, 0.08, 0.08], float)
        motifs = np.zeros((n_tot, 8), dtype=np.uint32)
        motifs[:n_c1] = np.round(p_low * 2_000.0).astype(np.uint32)
        motifs[40:50] = np.round(p_high * 2_000.0).astype(np.uint32)
        motifs[n_c1:] = np.round(p_high * 2_000.0).astype(np.uint32)
        gc_vals = np.concatenate(
            [np.linspace(0.32, 0.48, 40), np.full(10, 0.65), np.full(n_c2, 0.65)]
        )
        meta = SampleMetadata(
            bin_size=bin_sz,
            contig_lengths={"chr1": n_c1 * bin_sz, "chr2": n_c2 * bin_sz},
            contig_order=("chr1", "chr2"),
            qc={},
            filters={},
        )
        bufs = SampleBuffers(
            meta=meta,
            count=np.full(n_tot, 2000, dtype=np.uint32),
            paired_count=np.full(n_tot, 2000, dtype=np.uint32),
            frag_len_sum=np.full(n_tot, 320_000, dtype=np.uint64),
            short_frag_count=np.full(n_tot, 400, dtype=np.uint32),
            endpoint_count=np.full(n_tot, 4000, dtype=np.uint32),
            frag_gc_sum=(gc_vals * 2000.0).astype(np.float32),
            motif_groups=motifs,
        )
        ff = 0.10
        seg_neut = SegmentResult("chr1", 0, n_c1 * bin_sz, 0.0, 0.0, 500.0, n_c1, None)
        seg_mat = SegmentResult(
            "chr2",
            0,
            n_c2 * bin_sz,
            math.log2(1.0 + 0.5 * (1.0 - ff)),
            60.0,
            200.0,
            n_c2,
            "gain",
        )
        pm = PrenatalModelMetadata(
            prenatal_bin_size=bin_sz,
            yfrac_threshold=0.002,
            ffy_slope=1.0,
            olm_weights=[1.0],
            olm_bias=0.0,
            female_chrx_ratio_mean=1.0,
            female_chrx_ratio_std=0.01,
            p_fetal_motif_8=pf8.tolist(),
            p_maternal_motif_8=pm8.tolist(),
            alpha_dm_motif=5_000.0,
        )
        pr = FetalFractionResult(
            "F",
            ff,
            "FFA",
            None,
            ff,
            ff,
            1.0,
            0.0,
            0.002,
            SCAResult("XX", False, 0.99, 0.0),
        )
        auto_bin = BinResult(
            branch=BRANCH_AUTOSOMAL,
            contigs=("chr1",) * n_c1 + ("chr2",) * n_c2,
            starts=np.concatenate(
                [np.arange(n_c1) * bin_sz, np.arange(n_c2) * bin_sz]
            ).astype(np.int64),
            ends=np.concatenate(
                [(np.arange(n_c1) + 1) * bin_sz, (np.arange(n_c2) + 1) * bin_sz]
            ).astype(np.int64),
            ratios=np.zeros(n_tot),
            zscores=np.zeros(n_tot),
            weights=np.ones(n_tot),
            reference_sizes=np.full(n_tot, 10, dtype=np.int64),
            masked=np.zeros(n_tot, dtype=np.bool_),
        )
        ann_global, _, _ = annotate_sample_prenatal_segments(
            (seg_neut, seg_mat),
            bufs,
            prenatal_meta=pm,
            prenatal_result=pr,
            bins=(auto_bin,),
            bin_gc=None,
        )
        self.assertEqual(ann_global[1].origin_call, "FETAL_CONSTITUTIONAL")
        ann_gc, _, _ = annotate_sample_prenatal_segments(
            (seg_neut, seg_mat),
            bufs,
            prenatal_meta=pm,
            prenatal_result=pr,
            bins=(auto_bin,),
            bin_gc=gc_vals,
        )
        self.assertEqual(ann_gc[1].origin_call, "MATERNAL_UNINHERITED")

    def test_sample_gc_from_inputs_rejects_negative_sentinel(self) -> None:
        raw_sample = make_sample_buffers(
            {"chr1": 10000},
            bin_size=5000,
            counts=[100, 100],
            frag_gc_sums=[45.0, 55.0],
        )
        ref_table = pa.table(
            {
                "contig": pa.array(["chr1", "chr1"]).dictionary_encode(),
                "start": pa.array([0, 5000], type=pa.int64()),
                "end": pa.array([5000, 10000], type=pa.int64()),
                "gc": pa.array([-1.0, 0.42], type=pa.float64()),
            }
        )
        gc = _sample_gc_from_inputs(raw_sample, ref_table)
        self.assertIsNotNone(gc)
        assert gc is not None
        self.assertAlmostEqual(float(gc[0]), 0.45, places=12)
        self.assertAlmostEqual(float(gc[1]), 0.42, places=12)

    def test_gl16_summary_inverts_posterior_cdf_quantiles(self) -> None:
        mu, sig = 0.28, 0.004
        _, _, _, ci_lo, ci_hi = integrate_bounded_loglik_gl16_summary(
            lambda x: -0.5 * np.square((x - mu) / sig),
            0.15,
            0.90,
            mode_hint=0.28,
            peak_half_width=0.032,
        )
        dist = norm(mu, sig)
        p_lo, p_hi = dist.cdf(0.15), dist.cdf(0.90)
        exp_lo = float(dist.ppf(p_lo + 0.025 * (p_hi - p_lo)))
        exp_hi = float(dist.ppf(p_lo + 0.975 * (p_hi - p_lo)))
        self.assertAlmostEqual(ci_lo, exp_lo, delta=1e-5)
        self.assertAlmostEqual(ci_hi, exp_hi, delta=1e-5)

        _, _, _, u_lo, u_hi = integrate_bounded_loglik_gl16_summary(
            lambda x: np.zeros_like(x),
            0.0,
            1.0,
        )
        self.assertAlmostEqual(u_lo, 0.025, delta=1e-6)
        self.assertAlmostEqual(u_hi, 0.975, delta=1e-6)

        mu_b, sig_b = 0.15, 0.01
        _, _, _, b_lo, b_hi = integrate_bounded_loglik_gl16_summary(
            lambda x: -0.5 * np.square((x - mu_b) / sig_b),
            0.15,
            0.90,
            mode_hint=0.15,
            peak_half_width=0.08,
        )
        dist_b = norm(mu_b, sig_b)
        pb_lo, pb_hi = dist_b.cdf(0.15), dist_b.cdf(0.90)
        exp_b_lo = float(dist_b.ppf(pb_lo + 0.025 * (pb_hi - pb_lo)))
        exp_b_hi = float(dist_b.ppf(pb_lo + 0.975 * (pb_hi - pb_lo)))
        self.assertAlmostEqual(b_lo, exp_b_lo, delta=1e-5)
        self.assertAlmostEqual(b_hi, exp_b_hi, delta=1e-5)

    def test_resolve_sca_priors_enforces_shared_lower_bound(self) -> None:
        with self.assertRaisesRegex(ValueError, "1e-12"):
            resolve_sca_priors("F", env={"CCNV_SCA_PRIOR_XO": "1e-20"})
        priors = resolve_sca_priors("F", env={"CCNV_SCA_PRIOR_XO": "1e-12"})
        self.assertEqual(priors["XO"], 1e-12)
        res = classify_sca_ray_4d(
            0.0,
            0.01,
            None,
            0.01,
            0.10,
            0.02,
            clinical_priors=priors,
        )
        self.assertTrue(math.isfinite(res.posterior))
        priors_higher = dict(priors)
        priors_higher["XO"] = 1e-11
        res_hi = classify_sca_ray_4d(
            0.0,
            0.01,
            None,
            0.01,
            0.10,
            0.02,
            clinical_priors=priors_higher,
        )
        self.assertGreater(res_hi.posteriors["XO"], res.posteriors["XO"])

    def test_classify_twin_pregnancy_caps_ffy_above_max_total_ff(self) -> None:
        res = classify_twin_pregnancy(
            "M",
            0.70,
            0.02,
            0.70,
            0.01,
            -0.35,
            0.01,
            0.90,
            0.01,
            None,
            0.02,
            0.70,
            0.01,
            "FFY",
            twins=True,
            ffa_cal=(0.0, 1.0),
        )
        self.assertEqual(res.twin.call, "FM")
        self.assertGreaterEqual(res.twin.male_ff, 0.0)
        self.assertLessEqual(res.twin.male_ff, res.active_ff)
        self.assertLessEqual(res.active_ff, 0.60)
        self.assertGreaterEqual(res.twin.female_ff, 0.0)
        self.assertTrue(
            math.isclose(
                res.twin.male_ff + res.twin.female_ff,
                res.active_ff,
                abs_tol=1e-12,
            )
        )

    def test_gl16_summary_does_not_clip_decreasing_boundary_likelihood(self) -> None:
        lam = 100.0
        _, _, _, ci_lo, ci_hi = integrate_bounded_loglik_gl16_summary(
            lambda x: -lam * x,
            0.0,
            1.0,
            mode_hint=0.0,
            peak_half_width=0.5,
        )
        norm_const = 1.0 - math.exp(-lam)
        exp_lo = -math.log(1.0 - 0.025 * norm_const) / lam
        exp_hi = -math.log(1.0 - 0.975 * norm_const) / lam
        self.assertAlmostEqual(ci_lo, exp_lo, delta=1e-6)
        self.assertAlmostEqual(ci_hi, exp_hi, delta=1e-5)

    def test_sample_gc_from_inputs_prefers_override_with_fallbacks(self) -> None:
        raw_sample = make_sample_buffers(
            {"chr1": 15000},
            bin_size=5000,
            counts=[100, 100, 100],
            frag_gc_sums=[41.0, 42.0, 43.0],
        )
        ref_table = pa.table(
            {
                "contig": pa.array(["chr1", "chr1", "chr1"]).dictionary_encode(),
                "start": pa.array([0, 5000, 10000], type=pa.int64()),
                "end": pa.array([5000, 10000, 15000], type=pa.int64()),
                "gc": pa.array([0.50, 0.52, -1.0], type=pa.float64()),
            }
        )
        override = np.array([0.33, np.nan, np.nan], dtype=np.float64)
        gc = _sample_gc_from_inputs(raw_sample, ref_table, override_gc=override)
        self.assertIsNotNone(gc)
        assert gc is not None
        self.assertAlmostEqual(float(gc[0]), 0.33, places=12)
        self.assertAlmostEqual(float(gc[1]), 0.52, places=12)
        self.assertAlmostEqual(float(gc[2]), 0.43, places=12)
        with self.assertRaisesRegex(ValueError, "override_gc must have shape"):
            _sample_gc_from_inputs(
                raw_sample,
                ref_table,
                override_gc=np.array([0.33], dtype=np.float64),
            )

    def test_write_predict_qc_json_preserves_sca_prior_precision(self) -> None:
        priors = resolve_sca_priors("F", env={"CCNV_SCA_PRIOR_XO": "1e-12"})
        table = _make_predict_sample_table()
        pr = FetalFractionResult(
            "F",
            0.123456789,
            "FFA",
            None,
            0.123456789,
            0.123456789,
            1.0,
            0.0,
            0.004,
            SCAResult("XX", False, 0.995, 0.1, priors=priors),
        )
        payload = build_predict_qc_payload("prenatal", table, (), prenatal_result=pr)
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "sample.ccnv.predict_qc.json"
            write_predict_qc_json(out_path, payload)
            data = json.loads(out_path.read_text(encoding="utf-8"))
        self.assertEqual(data["prenatal"]["sca"]["priors"]["XO"], 1e-12)
        self.assertEqual(data["prenatal"]["sca"]["priors"]["XX"], priors["XX"])
        self.assertEqual(data["prenatal"]["active_ff"], round(0.123456789, 6))

    def test_resolve_sca_priors_validates_opposite_sex_env_and_keeps_floor(
        self,
    ) -> None:
        priors = resolve_sca_priors(
            "F",
            env={"CCNV_SCA_PRIOR_XO": "0.03", "CCNV_SCA_PRIOR_XXY": "0.05"},
        )
        self.assertAlmostEqual(priors["XO"], 0.03)
        self.assertAlmostEqual(priors["XXY"], 1e-6)
        with self.assertRaisesRegex(ValueError, "CCNV_SCA_PRIOR_XXY"):
            resolve_sca_priors("F", env={"CCNV_SCA_PRIOR_XXY": "not-a-float"})


if __name__ == "__main__":
    unittest.main()
