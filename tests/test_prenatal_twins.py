"""Tests for concordant male twin (MM) chrY calling, mosaic MSY losses, and MSY preparation."""

from __future__ import annotations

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
        ann_segs, _ = annotate_sample_prenatal_segments(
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
        fem_priors = p0 | {"XX": 0.90, "XO": 0.05, "XXX": 0.05}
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


if __name__ == "__main__":
    unittest.main()
