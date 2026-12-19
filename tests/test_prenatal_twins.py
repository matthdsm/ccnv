"""Tests for concordant male twin (MM) chrY calling, mosaic MSY losses, and MSY preparation."""

from __future__ import annotations

import math
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
from test_prenatal import _make_sample_buffers, _setup_synthetic_cohort_and_references
from test_prenatal_chry import _build_chry_unit_cohort

import ccnv.features.prenatal as prenatal_mod
import ccnv.features.prenatal_grid as pgrid_mod
from ccnv.features.prenatal import (
    fit_prenatal_models,
    normalize_prenatal_chry,
    predict_prenatal,
)
from ccnv.features.prenatal_origin import annotate_sample_prenatal_segments
from ccnv.io.parquet import write_sample_parquet
from ccnv.models import (
    FetalFractionResult,
    PredictConfig,
    PrenatalModelMetadata,
    SampleBuffers,
    SamplesheetEntry,
    SCAResult,
    TwinResult,
    assemble_reference_table,
)
from ccnv.predict import run as run_predict
from ccnv.predict import segment_and_call


class TestConcordantMaleTwinAndMosaicChrY(unittest.TestCase):
    contig_lengths: dict[str, int]
    pm: PrenatalModelMetadata

    @classmethod
    def setUpClass(cls) -> None:
        rng = np.random.default_rng(2026)
        cls.contig_lengths = {
            "chr1": 1_000_000,
            "chr2": 1_000_000,
            "chrX": 1_000_000,
            "chrY": 5_000_000,
        }
        cohort: list[SampleBuffers] = []
        entries: list[SamplesheetEntry] = []
        for idx in range(8):
            is_m = idx >= 4
            ff = 0.08 + 0.03 * (idx - 4) if is_m else 0.0
            counts = np.concatenate(
                [
                    rng.poisson(240.0, 200),
                    rng.poisson(240.0, 200),
                    rng.poisson(240.0 * (1.0 - 0.5 * ff), 200),
                    rng.poisson(240.0 * (0.001 + 0.5 * ff) if is_m else 0.24, 1000),
                ]
            ).astype(np.uint32)
            cohort.append(_make_sample_buffers(cls.contig_lengths, 5000, counts))
            entries.append(
                SamplesheetEntry(
                    filepath=Path(f"mm_ref_{idx}.ccnv"),
                    sex="M" if is_m else "F",
                    ff=ff if is_m else None,
                )
            )
        raw_pm, fits, _ = fit_prenatal_models(
            cohort, entries, prenatal_bin_size=100_000, seed=42
        )
        cls.pm = replace(raw_pm, ffy_std=0.008, ffa_std=0.012, ff_size_std=0.012)
        cls.ref_tbl = assemble_reference_table(fits)

    def _mm_prenatal_result(self, total_ff: float = 0.16) -> FetalFractionResult:
        twin = TwinResult(
            is_twin=True,
            call="MM",
            fetal_sexes=("M", "M"),
            confidence=0.98,
            twin_probability=0.98,
            posteriors={"FF": 0.0, "FM": 0.02, "MM": 0.98},
            male_ff=total_ff,
            female_ff=0.0,
        )
        return FetalFractionResult(
            fetal_sex="M",
            active_ff=total_ff,
            active_ff_source="FUSED",
            active_ff_se=0.008,
            ffy=total_ff,
            ffx=total_ff,
            ffa=total_ff,
            ff_size=total_ff,
            chrx_ratio=1.0 - 0.5 * total_ff,
            chry_score=0.025,
            yfrac_threshold=self.pm.yfrac_threshold,
            sca=SCAResult(
                call="XY", is_aneuploid=False, confidence=0.99, chrx_zscore=-4.0
            ),
            low_ff_warning=False,
            twin=twin,
        )

    def test_mm_twin_single_twin_azfc_deletion_and_duplication_copy_numbers(
        self,
    ) -> None:
        rng = np.random.default_rng(701)
        depth = 250.0  # ~20 expected MSY reads/bin at combined 16% FF
        f_tot = 0.16
        pr_mm = self._mm_prenatal_result(f_tot)

        # Build chrY with:
        # [0:300] euploid MM (2 Y copies, f=0.16) -> CN=2, call=None
        # [300:450] single-twin deletion (1 Y copy, f=0.08, 50% drop) -> CN=1, call="loss"
        # [450:650] euploid MM -> CN=2, call=None
        # [650:800] both-twin deletion (0 Y copies, bg only) -> CN=0, call="loss"
        # [800:1000] single-twin duplication (3 Y copies, f=0.24, 1.5x) -> CN=3, call="gain"
        cy = rng.poisson(depth * (0.001 + 0.5 * f_tot), 1000)
        cy[300:450] = rng.poisson(depth * (0.001 + 0.25 * f_tot), 150)
        cy[650:800] = rng.poisson(depth * 0.001, 150)
        cy[800:1000] = rng.poisson(depth * (0.001 + 0.75 * f_tot), 200)

        counts = np.concatenate(
            [
                rng.poisson(depth, 200),
                rng.poisson(depth, 200),
                rng.poisson(depth * (1.0 - 0.5 * f_tot), 200),
                cy,
            ]
        ).astype(np.uint32)
        sb = _make_sample_buffers(self.contig_lengths, 5000, counts)
        br_y = normalize_prenatal_chry(sb, self.ref_tbl, self.pm, pr_mm)
        if br_y is None:
            self.fail("expected chrY BinResult for MM twin pregnancy")

        segs = segment_and_call(
            (br_y,),
            self.contig_lengths,
            penalty=1.0,
            z_threshold=3.0,
            mode="prenatal",
            prenatal_result=pr_mm,
        )
        ann_segs, _, _ = annotate_sample_prenatal_segments(
            segs, sb, prenatal_meta=self.pm, prenatal_result=pr_mm, z_threshold=3.0
        )

        # Locate overlapping segments for each engineered interval
        def _seg_at(mid_bp: int):
            matches = [s for s in ann_segs if s.start <= mid_bp < s.end]
            self.assertEqual(
                len(matches), 1, f"expected 1 segment at {mid_bp}, got {matches}"
            )
            return matches[0]

        s_eup = _seg_at(750_000)
        s_1del = _seg_at(1_875_000)
        s_0del = _seg_at(3_625_000)
        s_3dup = _seg_at(4_500_000)

        self.assertEqual((s_eup.call, s_eup.copy_number), (None, 2))
        self.assertEqual((s_1del.call, s_1del.copy_number), ("loss", 1))
        self.assertFalse(s_1del.discordant)
        self.assertEqual((s_0del.call, s_0del.copy_number), ("loss", 0))
        self.assertEqual((s_3dup.call, s_3dup.copy_number), ("gain", 3))

    def test_singleton_xy_50pct_placental_mosaic_msy_loss_called(self) -> None:
        rng = np.random.default_rng(909)
        depth = 320.0
        ff = 0.12
        cy = rng.poisson(depth * (0.001 + 0.5 * ff), 1000)
        cy[200:350] = rng.poisson(depth * (0.001 + 0.25 * ff), 150)  # 50% mosaic loss
        cy[700:850] = rng.poisson(
            depth * (0.001 + 2.25 * ff), 150
        )  # 4.5x amplification (4+)

        counts = np.concatenate(
            [
                rng.poisson(depth, 200),
                rng.poisson(depth, 200),
                rng.poisson(depth * (1.0 - 0.5 * ff), 200),
                cy,
            ]
        ).astype(np.uint32)
        sb = _make_sample_buffers(self.contig_lengths, 5000, counts)
        pr_xy = predict_prenatal(sb, self.ref_tbl, self.pm)
        self.assertEqual(pr_xy.fetal_sex, "M")

        br_y = normalize_prenatal_chry(sb, self.ref_tbl, self.pm, pr_xy)
        if br_y is None:
            self.fail("expected chrY BinResult for singleton XY")
        segs = segment_and_call(
            (br_y,),
            self.contig_lengths,
            penalty=1.0,
            z_threshold=3.0,
            mode="prenatal",
            prenatal_result=pr_xy,
        )
        mosaic_losses = [
            s for s in segs if s.start <= 1_375_000 < s.end and s.call == "loss"
        ]
        self.assertEqual(len(mosaic_losses), 1)
        self.assertIsNone(mosaic_losses[0].copy_number)

        amp_gains = [
            s for s in segs if s.start <= 3_875_000 < s.end and s.call == "gain"
        ]
        self.assertEqual(len(amp_gains), 1)
        self.assertEqual(amp_gains[0].copy_number, 4)

    def test_prepared_msy_dataclass_and_single_pass_male_predict_pipeline(self) -> None:
        contig_lengths, sample_tables, entries = _build_chry_unit_cohort()
        pm, (auto_fit, ffy_fit), _ = fit_prenatal_models(
            sample_tables, entries, prenatal_bin_size=100_000, seed=42
        )
        ref_tbl = assemble_reference_table([auto_fit, ffy_fit])
        ffy_ref = ffy_fit.to_table()
        sample_bufs = SampleBuffers.from_table(sample_tables[5])

        prep = pgrid_mod.prepare_5k_msy_sample(
            sample_bufs, ref_tbl, ffy_ref, pm.clean_msy_bins
        )
        self.assertNotIsInstance(prep, tuple)
        self.assertTrue(
            hasattr(prep, "sample_chry_counts") or hasattr(prep, "sample_chry_c")
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            prenatal_ref, _ = _setup_synthetic_cohort_and_references(
                root, contig_lengths
            )
            sample_path = root / "male_twin.ccnv"
            write_sample_parquet(sample_tables[6], sample_path)

            orig_prep = prenatal_mod.prepare_5k_msy_sample
            orig_exp = prenatal_mod.compute_5k_msy_exposure
            prep_calls = 0
            exp_calls = 0

            def _spy_prep(*args: object, **kwargs: object) -> object:
                nonlocal prep_calls
                prep_calls += 1
                return orig_prep(*args, **kwargs)

            def _spy_exp(*args: object, **kwargs: object) -> object:
                nonlocal exp_calls
                exp_calls += 1
                return orig_exp(*args, **kwargs)

            with (
                patch.object(
                    prenatal_mod, "prepare_5k_msy_sample", side_effect=_spy_prep
                ),
                patch.object(
                    prenatal_mod, "compute_5k_msy_exposure", side_effect=_spy_exp
                ),
            ):
                run_predict(
                    PredictConfig(
                        sample=sample_path,
                        reference=prenatal_ref,
                        prefix=root / "out_male",
                        mode="prenatal",
                        plot=False,
                    )
                )

            self.assertEqual(prep_calls, 1)
            self.assertEqual(exp_calls, 1)

    def test_classify_sca_ray_4d_female_ghost_ffy_df_and_xyy_arclength_invariance(
        self,
    ) -> None:
        from ccnv.stats.prenatal_math import classify_sca_ray_4d

        p0 = dict.fromkeys(("XX", "XY", "XO", "XXX", "XXY", "XYY"), 1e-6)
        fem_priors = p0 | {"XX": 0.90, "XO": 0.0499985, "XXX": 0.0499985}
        res_ghost = classify_sca_ray_4d(
            delta_x=0.0,
            sigma_x=0.01,
            ffy=0.0,
            sigma_ffy=0.005,
            ffa=0.10,
            sigma_ffa=0.01,
            ff_size=0.1535,
            sigma_size=0.01,
            clinical_priors=fem_priors,
        )
        res_none = classify_sca_ray_4d(
            delta_x=0.0,
            sigma_x=0.01,
            ffy=None,
            sigma_ffy=0.005,
            ffa=0.10,
            sigma_ffa=0.01,
            ff_size=0.1535,
            sigma_size=0.01,
            clinical_priors=fem_priors,
        )
        self.assertEqual(res_ghost.call, "DISCORDANT_MIXED")
        self.assertEqual(res_none.call, "DISCORDANT_MIXED")
        self.assertAlmostEqual(
            res_ghost.mahalanobis_d2, res_none.mahalanobis_d2, places=6
        )
        self.assertAlmostEqual(res_ghost.posterior, res_none.posterior, places=6)

        unif = dict.fromkeys(("XX", "XY", "XO", "XXX", "XXY", "XYY"), 1.0 / 6.0)
        res_xy = classify_sca_ray_4d(
            delta_x=-0.05,
            sigma_x=0.01,
            ffy=0.10,
            sigma_ffy=0.005,
            ffa=0.10,
            sigma_ffa=0.02,
            ff_size=0.10,
            sigma_size=0.02,
            clinical_priors=unif,
        )
        res_xyy = classify_sca_ray_4d(
            delta_x=-0.05,
            sigma_x=0.01,
            ffy=0.20,
            sigma_ffy=0.005,
            ffa=0.10,
            sigma_ffa=0.02,
            ff_size=0.10,
            sigma_size=0.02,
            clinical_priors=unif,
        )
        self.assertEqual(res_xy.call, "XY")
        self.assertEqual(res_xyy.call, "XYY")
        self.assertGreaterEqual(
            res_xyy.posteriors["XYY"], res_xy.posteriors["XY"] - 0.05
        )

    def test_female_singleton_twin_posteriors_and_symmetric_fm_interval(self) -> None:
        from ccnv.stats.prenatal_math import classify_twin_pregnancy

        res_fem = classify_twin_pregnancy(
            fetal_sex="F",
            chry_score=0.85 * 0.0001,
            yfrac_threshold=0.0001,
            ffy=None,
            sigma_ffy=0.005,
            delta_x=0.0,
            sigma_x=0.008,
            ffa=0.08,
            sigma_ffa=0.008,
            ff_size=0.08,
            sigma_size=0.008,
            active_ff=0.08,
            active_ff_se=0.006,
            active_ff_source="FUSED",
            twins=False,
        )
        self.assertEqual(res_fem.gestation, "singleton")
        self.assertFalse(res_fem.twin.is_twin)
        self.assertGreater(res_fem.twin.posteriors["FF"], 0.90)
        self.assertGreater(res_fem.twin.posteriors["FM"], res_fem.twin.posteriors["MM"])
        self.assertLess(res_fem.twin.posteriors["MM"], 0.03)
        self.assertLess(res_fem.twin.twin_probability, 0.05)

        fm_lo = classify_twin_pregnancy(
            fetal_sex="M",
            chry_score=0.00010,
            yfrac_threshold=0.000043,
            ffy=0.036,
            sigma_ffy=0.004,
            delta_x=-0.018,
            sigma_x=0.006,
            ffa=0.20,
            sigma_ffa=0.004,
            ff_size=0.20,
            sigma_size=0.004,
            active_ff=0.20,
            active_ff_se=0.003,
            active_ff_source="FUSED",
            twins=True,
        )
        self.assertEqual(fm_lo.twin.call, "FM")
        self.assertGreater(fm_lo.twin.posteriors["FM"], 0.98)

    def test_fisher_weighted_super_fetal_ratio_uses_biological_coordinate_system(
        self,
    ) -> None:
        from ccnv.features.prenatal_origin import annotate_prenatal_origin_and_lod
        from ccnv.models.results import SegmentResult

        p_f = np.ones(571, dtype=np.float64) / 571.0
        p_m = np.ones(571, dtype=np.float64) / 571.0
        # active_ff=0.10, mu_f=4, mu_m=1 => f_eff = 4/13; fetal autosomal gain is log2(1 + 2/13)
        gain_ratio = float(np.log2(1.0 + 2.0 / 13.0))
        whole_x_loss_ratio = float(np.log2(1.0 - 2.0 / 13.0))
        extreme_ratio = float(np.log2(2.5))
        segs = (
            SegmentResult("chr21", 0, 10_000_000, gain_ratio, 6.0, 1.0, 100, "gain"),
            SegmentResult(
                "chrX", 0, 10_000_000, whole_x_loss_ratio, -6.0, 1.0, 100, "loss"
            ),
            SegmentResult(
                "chr18", 0, 10_000_000, extreme_ratio, 15.0, 1.0, 100, "gain"
            ),
        )
        annotated, _, _ = annotate_prenatal_origin_and_lod(
            segs,
            prefix_sums=None,
            p_fetal_density=p_f,
            p_maternal_density=p_m,
            mu_fetal_w=4.0,
            mu_maternal_w=1.0,
            active_ff=0.10,
            active_ff_se=0.01,
            sca_call="XY",
            sample_depth_per_mb=1000.0,
            sys_var_per_mb=1e-4,
            z_threshold=3.0,
        )
        self.assertAlmostEqual(annotated[0].implied_ff or 0.0, 0.10, places=5)
        self.assertFalse(annotated[0].discordant)
        self.assertIsNone(annotated[0].discordance_reason)
        self.assertFalse(annotated[1].discordant)
        self.assertIsNone(annotated[1].discordance_reason)
        self.assertTrue(annotated[2].discordant)
        self.assertEqual(annotated[2].discordance_reason, "SUPER_FETAL_RATIO")
        self.assertAlmostEqual(annotated[2].implied_ff or 0.0, 1.0, places=5)

        # Physically excessive raw_imp_eff > 1.0 when mu_maternal_w > mu_fetal_w and
        # 2.5 * active_ff > 1.0 must not saturate below the biological threshold.
        ext_segs = (
            SegmentResult("chr21", 0, 10_000_000, 20.0, 18.0, 1.0, 100, "gain"),
            SegmentResult(
                "chr18",
                0,
                10_000_000,
                float(np.log2(10.0)),
                14.0,
                1.0,
                100,
                "gain",
            ),
            SegmentResult("chrX", 0, 10_000_000, -20.0, -18.0, 1.0, 100, "loss"),
        )
        ext_ann, _, _ = annotate_prenatal_origin_and_lod(
            ext_segs,
            prefix_sums=None,
            p_fetal_density=p_f,
            p_maternal_density=p_m,
            mu_fetal_w=1.0,
            mu_maternal_w=4.0,
            active_ff=0.6,
            active_ff_se=0.02,
            sca_call="XY",
            sample_depth_per_mb=1000.0,
            sys_var_per_mb=1e-4,
            z_threshold=3.0,
        )
        self.assertTrue(ext_ann[0].discordant)
        self.assertEqual(ext_ann[0].discordance_reason, "SUPER_FETAL_RATIO")
        self.assertAlmostEqual(ext_ann[0].implied_ff or 0.0, 1.0, places=5)
        self.assertTrue(ext_ann[1].discordant)
        self.assertEqual(ext_ann[1].discordance_reason, "SUPER_FETAL_RATIO")
        self.assertAlmostEqual(ext_ann[1].implied_ff or 0.0, 1.0, places=5)
        self.assertTrue(ext_ann[2].discordant)
        self.assertEqual(ext_ann[2].discordance_reason, "SCA_DISCORDANT")
        self.assertAlmostEqual(ext_ann[2].implied_ff or 0.0, 1.0, places=5)

    def test_nested_summary_coarsening_preserves_uint64_sums_without_wraparound(
        self,
    ) -> None:
        import ccnv.features.rebinning as rebin_mod
        from ccnv._core import FRAG_BAND_EDGES
        from ccnv.features.cohort_prenatal import (
            _read_pruned_fisher_with_dm,
            _weighted_sample_with_dm,
        )
        from ccnv.features.rebinning import rebin_sample_buffers

        num_bands = len(FRAG_BAND_EDGES) - 1
        base_bufs = _make_sample_buffers(
            {"chr1": 20_000}, 5_000, np.zeros(4, dtype=np.uint32)
        )
        half_u32 = 2_147_483_648
        bands = np.zeros((4, num_bands), dtype=np.uint32)
        bands[0, 0] = half_u32
        bands[1, 0] = half_u32
        bands[2, 0] = 10
        bands[3, 0] = 20
        bufs = SampleBuffers(
            meta=base_bufs.meta,
            count=np.array([half_u32, half_u32, 10, 20], dtype=np.uint32),
            paired_count=np.array([half_u32, half_u32, 10, 20], dtype=np.uint32),
            frag_len_sum=np.array(
                [half_u32 * 150, half_u32 * 150, 1500, 3000], dtype=np.uint64
            ),
            short_frag_count=np.array([half_u32, half_u32, 10, 20], dtype=np.uint32),
            endpoint_count=np.array([half_u32, half_u32, 10, 20], dtype=np.uint32),
            frag_gc_sum=np.zeros(4, dtype=np.float32),
            frag_bands=bands,
        )
        w_24 = np.ones(num_bands, dtype=np.float64)
        w_sq_24 = np.ones(num_bands, dtype=np.float64)
        w_mid_24 = np.full(num_bands, 150.0, dtype=np.float64)
        inmem_mom = _weighted_sample_with_dm(
            bufs, 10_000, w_24, w_sq_24, w_mid_24, None
        )[0]
        expected_big = float(2 * half_u32)
        self.assertEqual(float(inmem_mom[1][0]), expected_big)
        self.assertEqual(float(inmem_mom[1][1]), 30.0)
        self.assertEqual(float(inmem_mom[3][0]), expected_big)
        self.assertEqual(float(inmem_mom[3][1]), 30.0)

        with tempfile.TemporaryDirectory() as tmpdir:
            pq_path = Path(tmpdir) / "big_sample.ccnv"
            write_sample_parquet(bufs.to_table(), pq_path)
            disk_mom = _read_pruned_fisher_with_dm(
                pq_path,
                10_000,
                2,
                {"chr1": 20_000},
                w_24,
                w_sq_24,
                w_mid_24,
                None,
            )[0]
        self.assertEqual(float(disk_mom[1][0]), expected_big)
        self.assertEqual(float(disk_mom[1][1]), 30.0)
        self.assertEqual(float(disk_mom[3][0]), expected_big)
        self.assertEqual(float(disk_mom[3][1]), 30.0)

        # Unpaired count-only path (paired_count == 0, frag_bands is None) must also
        # preserve uint64 count sums [4_294_967_296.0, 30.0] in mom[0].
        zeros_u32 = np.zeros(4, dtype=np.uint32)
        unpaired_bufs = SampleBuffers(
            meta=base_bufs.meta,
            count=np.array([half_u32, half_u32, 10, 20], dtype=np.uint32),
            paired_count=zeros_u32,
            frag_len_sum=np.zeros(4, dtype=np.uint64),
            short_frag_count=zeros_u32,
            endpoint_count=zeros_u32,
            frag_gc_sum=np.zeros(4, dtype=np.float32),
            frag_bands=None,
        )
        unpaired_inmem = _weighted_sample_with_dm(
            unpaired_bufs, 10_000, w_24, w_sq_24, w_mid_24, None
        )[0]
        np.testing.assert_array_equal(unpaired_inmem[0], [expected_big, 30.0])

        with tempfile.TemporaryDirectory() as tmpdir:
            unpaired_pq = Path(tmpdir) / "unpaired_big.ccnv"
            write_sample_parquet(unpaired_bufs.to_table(), unpaired_pq)
            unpaired_disk = _read_pruned_fisher_with_dm(
                unpaired_pq,
                10_000,
                2,
                {"chr1": 20_000},
                w_24,
                w_sq_24,
                w_mid_24,
                None,
            )[0]
        np.testing.assert_array_equal(unpaired_disk[0], [expected_big, 30.0])

        # SampleBuffers remains strictly uint32-typed on integer channels; wide moment
        # coarsening returns a dedicated tuple without constructing uint64 SampleBuffers.
        self.assertFalse(hasattr(rebin_mod, "_rebin_sample_buffers_wide"))
        rebinned_u32 = rebin_sample_buffers(bufs, 10_000)
        self.assertEqual(rebinned_u32.count.dtype, np.uint32)
        self.assertEqual(rebinned_u32.paired_count.dtype, np.uint32)
        self.assertEqual(rebinned_u32.short_frag_count.dtype, np.uint32)
        self.assertEqual(rebinned_u32.endpoint_count.dtype, np.uint32)
        self.assertEqual(int(rebinned_u32.count[0]), np.iinfo(np.uint32).max)
        self.assertEqual(int(rebinned_u32.count[1]), 30)

    def test_prepared_msy_recomputes_exposure_when_overrides_or_min_map_change(
        self,
    ) -> None:
        rng = np.random.default_rng(77)
        counts = np.concatenate(
            [
                rng.poisson(240.0, 200),
                rng.poisson(240.0, 200),
                rng.poisson(240.0 * 0.95, 200),
                rng.poisson(240.0 * 0.051, 1000),
            ]
        ).astype(np.uint32)
        s_xy = _make_sample_buffers(self.contig_lengths, 5000, counts)
        msy_ctx = prenatal_mod._prepare_prenatal_msy(s_xy, self.ref_tbl, self.pm)
        if msy_ctx is None:
            self.fail("expected PreparedMSYSample")
        ff_res = predict_prenatal(
            s_xy,
            self.ref_tbl,
            self.pm,
            min_mappability=0.5,
            prepared_msy=msy_ctx,
        )
        cached_first = msy_ctx.chry_exposure
        self.assertIsNotNone(cached_first)

        # Identical inputs reuse cached array
        chry_same = normalize_prenatal_chry(
            s_xy,
            self.ref_tbl,
            self.pm,
            ff_res,
            min_mappability=0.5,
            prepared_msy=msy_ctx,
        )
        self.assertIs(msy_ctx.chry_exposure, cached_first)
        self.assertIsNotNone(chry_same)

        # Masking all bins via sample_n_mask_override must invalidate cache and zero exposures
        all_masked = np.ones(s_xy.num_rows, dtype=np.bool_)
        chry_masked = normalize_prenatal_chry(
            s_xy,
            self.ref_tbl,
            self.pm,
            ff_res,
            sample_n_mask_override=all_masked,
            min_mappability=0.5,
            prepared_msy=msy_ctx,
        )
        self.assertIsNot(msy_ctx.chry_exposure, cached_first)
        if msy_ctx.chry_exposure is None or chry_masked is None:
            self.fail("expected recomputed chry_exposure and BinResult")
        self.assertTrue(bool(np.all(msy_ctx.chry_exposure == 0.0)))
        self.assertTrue(bool(np.all(chry_masked.masked)))

        # Passing prepared_msy built from ref_tbl with a different reference_table or
        # altered clean_msy_bins must rebuild rather than reusing stale ffy_ref/exposure.
        import pyarrow as pa

        fresh_ctx = prenatal_mod._prepare_prenatal_msy(s_xy, self.ref_tbl, self.pm)
        if fresh_ctx is None:
            self.fail("expected fresh PreparedMSYSample")
        _ = predict_prenatal(
            s_xy,
            self.ref_tbl,
            self.pm,
            min_mappability=0.5,
            prepared_msy=fresh_ctx,
        )
        map_idx = self.ref_tbl.schema.get_field_index("mappability")
        ref_zero_map = self.ref_tbl.set_column(
            map_idx,
            self.ref_tbl.schema.field(map_idx),
            pa.array(np.zeros(self.ref_tbl.num_rows, dtype=np.float32)),
        )
        chry_other_ref = normalize_prenatal_chry(
            s_xy,
            ref_zero_map,
            self.pm,
            ff_res,
            min_mappability=0.5,
            prepared_msy=fresh_ctx,
        )
        if chry_other_ref is None:
            self.fail("expected BinResult for ref_zero_map")
        self.assertTrue(bool(np.all(chry_other_ref.masked)))

        pm_subset = replace(self.pm, clean_msy_bins=[0, 1])
        chry_subset = normalize_prenatal_chry(
            s_xy,
            self.ref_tbl,
            pm_subset,
            ff_res,
            min_mappability=0.5,
            prepared_msy=fresh_ctx,
        )
        if chry_subset is None:
            self.fail("expected BinResult for pm_subset")
        self.assertLessEqual(int(np.sum(~chry_subset.masked)), 2)

    def test_sca_4d_ray_densities_integrate_to_one(self) -> None:
        from ccnv.stats.prenatal_sca import classify_sca_ray_4d

        # Recover exact p(y | k) = p(y | XX) * P(k | y) / P(XX | y) under uniform priors
        sig = 0.15
        unif = dict.fromkeys(("XX", "XY", "XO", "XXX", "XXY", "XYY"), 1.0 / 6.0)
        gx = np.linspace(-1.05, 1.05, 71)
        gy = np.linspace(-0.75, 2.05, 95)
        dx, dy = float(gx[1] - gx[0]), float(gy[1] - gy[0])
        log_norm = -math.log(2.0 * math.pi * sig * sig)
        integrals = dict.fromkeys(("XY", "XO", "XXX", "XXY", "XYY"), 0.0)
        for xv in gx:
            for yv in gy:
                log_p_xx = log_norm - 0.5 * (xv * xv + yv * yv) / (sig * sig)
                res = classify_sca_ray_4d(
                    delta_x=float(xv),
                    sigma_x=sig,
                    ffy=float(yv),
                    sigma_ffy=sig,
                    ffa=None,
                    sigma_ffa=0.02,
                    ff_size=None,
                    clinical_priors=unif,
                )
                post_xx = res.posteriors["XX"]
                if post_xx <= 0.0:
                    continue
                log_post_xx = math.log(post_xx)
                for ray_k in integrals:
                    pk = res.posteriors[ray_k]
                    if pk > 0.0:
                        integrals[ray_k] += (
                            math.exp(log_p_xx + math.log(pk) - log_post_xx) * dx * dy
                        )
        for ray_k, val in integrals.items():
            self.assertAlmostEqual(
                val, 1.0, delta=1e-3, msg=f"ray {ray_k} 2D integral {val:.6f} != 1.0"
            )


if __name__ == "__main__":
    unittest.main()
