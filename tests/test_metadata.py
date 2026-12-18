"""Unit tests for SampleMetadata, ReferenceMetadata, PrenatalModelMetadata, and FragmentomicsMetadata."""

from __future__ import annotations

import json
import tempfile
import unittest
from collections.abc import Callable
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
from helpers import make_prenatal_metadata, make_reference_table, metadata_for

from ccnv.extract import extract_sample_table
from ccnv.models import (
    BRANCH_AUTOSOMAL,
    COORDINATE_SYSTEM,
    FRAGMENTOMICS_METADATA_KEY,
    PRENATAL_METADATA_KEY,
    SAMPLE_SCHEMA,
    SCHEMA_VERSION,
    ArtifactKind,
    BranchFitArrays,
    CcnvError,
    ExtractConfig,
    ExtractError,
    FetalFractionResult,
    FragmentomicsMetadata,
    PredictConfig,
    PrenatalModelMetadata,
    ReadFilters,
    ReferenceMetadata,
    SampleMetadata,
    SCAResult,
    SchemaError,
    SchemaVersionError,
    SegmentResult,
    TwinResult,
    decode_metadata,
    encode_metadata,
    validate_metadata,
    validate_reference_table,
    validate_schema,
)
from ccnv.qc.sample import summarize_fragmentomics_qc


def _call[T](fn: Callable[..., T], *args: object, **kwargs: object) -> T:
    return fn(*args, **kwargs)


class TestMetadataContracts(unittest.TestCase):
    def test_fragmentomics_metadata_dataclass_and_serialization(self) -> None:
        meta = FragmentomicsMetadata(
            paired_end=True,
            total_paired_fragments=123_456,
            chromatosome_mode_bp=166.2,
            core_shoulder_bp=143.1,
            sizing_shift_bp=0.2,
            self_referenced_peak_ratio=0.35,
            dinucleosome_fraction=0.08,
            high_mw_fraction=0.012,
            helical_10bp_amplitude=0.045,
            helical_10bp_phase=1.23,
            motif_diversity_score=0.92,
            hist_autosomal=[1] * 571,
            hist_chry=[0] * 571,
            hist_chrx=[2] * 571,
            end_motif_counts=[10] * 256,
        )
        self.assertTrue(meta.paired_end)
        self.assertEqual(len(meta.hist_autosomal), 571)
        self.assertEqual(len(meta.end_motif_counts), 256)
        encoded = json.dumps(asdict(meta))
        decoded = json.loads(encoded)
        restored = FragmentomicsMetadata.from_dict(decoded)
        self.assertEqual(meta, restored)
        self.assertEqual(FRAGMENTOMICS_METADATA_KEY, b"ccnv.fragmentomics")

    def test_prenatal_model_metadata_with_fragmentomics_fields(self) -> None:
        p_fetal = [0.001] * 571
        p_maternal = [0.002] * 571
        weights = [0.1] * 35
        meta = PrenatalModelMetadata(
            prenatal_bin_size=100_000,
            yfrac_threshold=0.0041,
            ffy_slope=0.985,
            olm_weights=[0.02 for _ in range(50)],
            olm_bias=0.005,
            female_chrx_ratio_mean=1.0003,
            female_chrx_ratio_std=0.0112,
            alpha_1=-0.498,
            p_fetal_density=p_fetal,
            p_maternal_density=p_maternal,
            ff_frag_weights=weights,
            ff_frag_bias=-1.25,
            ff_frag_feature_mean=[0.0] * 35,
            ff_frag_feature_scale=[1.0] * 35,
            ff_size_std=0.018,
        )
        self.assertEqual(meta.p_fetal_density, p_fetal)
        self.assertEqual(meta.ff_size_std, 0.018)
        self.assertEqual(meta.ff_frag_bias, -1.25)
        self.assertEqual(meta.alpha_1, -0.498)
        for removed in (
            "ffy_intercept",
            "ffx_intercept",
            "ffx_slope",
            "ffx_std",
            "alpha_0",
            "sigma_x_sys",
        ):
            self.assertFalse(hasattr(meta, removed))

    def test_results_and_config_fragmentomics_fields(self) -> None:
        sca_res = SCAResult(
            call="XY",
            is_aneuploid=False,
            confidence=0.99,
            chrx_zscore=-0.1,
        )
        ff_res = FetalFractionResult(
            fetal_sex="M",
            active_ff=0.12,
            active_ff_source="FFY",
            ffy=0.12,
            ffx=0.11,
            ffa=0.10,
            chrx_ratio=0.95,
            chry_score=0.05,
            yfrac_threshold=0.004,
            sca=sca_res,
            ff_size=0.115,
        )
        self.assertEqual(ff_res.ff_size, 0.115)

        seg_res = SegmentResult(
            contig="chr1",
            start=0,
            end=100_000,
            ratio=1.1,
            zscore=3.2,
            weight=1.0,
            bin_count=20,
            call="gain",
            frag_short_ratio=0.42,
            frag_llr_size=2.85,
            origin_call="FETAL_CONFIRMED",
        )
        self.assertEqual(seg_res.frag_short_ratio, 0.42)
        self.assertEqual(seg_res.frag_llr_size, 2.85)
        self.assertEqual(seg_res.origin_call, "FETAL_CONFIRMED")

        cfg = ExtractConfig(
            alignment=Path("sample.bam"),
            prefix=Path("out"),
        )
        self.assertFalse(hasattr(cfg, "min_frag_len"))
        self.assertFalse(hasattr(cfg, "max_frag_len"))
        with self.assertRaisesRegex(ValueError, "bin_size must be a positive integer"):
            ExtractConfig(
                alignment=Path("sample.bam"),
                prefix=Path("out"),
                bin_size=0,
            )

    def test_unsupported_schema_version_rejected(self) -> None:
        for bad_ver in ("9.9.9", "1.0.0", "2.0.0"):
            with self.assertRaisesRegex(
                SchemaVersionError, f"unsupported schema version '{bad_ver}'"
            ) as ctx:
                metadata_for(
                    ArtifactKind.REFERENCE,
                    contig_lengths={"chr1": 200},
                    values={
                        "schema_version": bad_ver,
                        "model": {"branches": ["autosomal"]},
                    },
                )
            self.assertIsInstance(ctx.exception, CcnvError)
            self.assertNotIsInstance(ctx.exception, SchemaError)

    def test_prenatal_model_metadata_serialization_round_trip(self) -> None:
        meta = make_prenatal_metadata()
        as_dict = meta.to_dict()
        self.assertEqual(as_dict["prenatal_bin_size"], 100_000)
        self.assertEqual(as_dict["alpha_1"], -0.5)
        self.assertNotIn("mlp_w1", as_dict)
        self.assertNotIn("preface_std", as_dict)

        encoded = meta.encode()
        decoded = PrenatalModelMetadata.decode(encoded)
        self.assertEqual(decoded, meta)

        from_dict_meta = PrenatalModelMetadata.from_dict(as_dict)
        self.assertEqual(from_dict_meta, meta)

    def test_prenatal_model_metadata_roundtrip_all_fragmentomic_fields(self) -> None:
        meta = make_prenatal_metadata(
            alpha_1=-0.498,
            p_fetal_density=[0.01] * 571,
            p_maternal_density=[0.02] * 571,
            ff_frag_weights=[0.5] * 35,
            ff_frag_bias=-1.25,
            ff_frag_feature_mean=[0.1] * 35,
            ff_frag_feature_scale=[1.2] * 35,
            ff_size_std=0.035,
        )
        as_dict = meta.to_dict()
        for key in (
            "alpha_1",
            "p_fetal_density",
            "p_maternal_density",
            "ff_frag_weights",
            "ff_frag_bias",
            "ff_frag_feature_mean",
            "ff_frag_feature_scale",
            "ff_size_std",
        ):
            self.assertIn(key, as_dict)

        restored = PrenatalModelMetadata.from_dict(as_dict)
        self.assertEqual(restored, meta)
        self.assertEqual(restored.ff_size_std, 0.035)

        encoded = meta.encode()
        decoded = PrenatalModelMetadata.decode(encoded)
        self.assertEqual(decoded, meta)
        self.assertEqual(decoded.ff_size_std, 0.035)

    def test_prenatal_model_metadata_defaults_for_optional_keys(self) -> None:
        meta = make_prenatal_metadata()
        as_dict = meta.to_dict()
        for k in ("alpha_1", "ffy_std", "ffa_std", "ffa_logit_mode"):
            as_dict.pop(k, None)

        loaded = PrenatalModelMetadata.from_dict(as_dict)
        self.assertEqual(loaded.alpha_1, -0.5)
        self.assertEqual(loaded.ffy_std, 0.01)
        self.assertEqual(loaded.ffa_std, 0.02)
        self.assertTrue(loaded.ffa_logit_mode)

    def test_prenatal_model_metadata_rejects_missing_keys_or_empty_dict(self) -> None:
        with self.assertRaises(KeyError):
            PrenatalModelMetadata.from_dict({})

        with self.assertRaises(SchemaError):
            metadata_for(
                ArtifactKind.REFERENCE,
                contig_lengths={"chr1": 200},
                values={
                    "schema_version": SCHEMA_VERSION,
                    "model": {"branches": ["autosomal"]},
                    "prenatal": {},
                },
            )

    def test_prenatal_model_metadata_validation(self) -> None:
        with self.assertRaisesRegex(ValueError, "positive integer"):
            PrenatalModelMetadata(
                prenatal_bin_size=0,
                yfrac_threshold=0.0,
                ffy_slope=1.0,
                olm_weights=[],
                olm_bias=0.0,
                female_chrx_ratio_mean=1.0,
                female_chrx_ratio_std=0.0,
            )
        with self.assertRaisesRegex(ValueError, "alpha_1 must be negative"):
            PrenatalModelMetadata(
                prenatal_bin_size=100_000,
                yfrac_threshold=0.0,
                ffy_slope=1.0,
                olm_weights=[],
                olm_bias=0.0,
                female_chrx_ratio_mean=1.0,
                female_chrx_ratio_std=0.01,
                alpha_1=0.0,
            )

    def test_reference_metadata_round_trip(self) -> None:
        prenatal_meta = make_prenatal_metadata()
        ref_meta = ReferenceMetadata(
            bin_size=5000,
            contig_lengths={"chr1": 1_000_000, "chrY": 500_000},
            branches=("autosomal", "prenatal_autosomal", "prenatal_ffy"),
            mode="prenatal",
            prenatal_bin_size=100_000,
            prenatal=prenatal_meta,
        )
        self.assertEqual(ref_meta.mode, "prenatal")
        self.assertEqual(ref_meta.prenatal_bin_size, 100_000)

        metadata_dict = ref_meta.to_metadata()
        model_dict = metadata_dict["model"]
        if not isinstance(model_dict, dict):
            self.fail("expected dict for metadata_dict['model']")
        self.assertEqual(model_dict["mode"], "prenatal")
        self.assertEqual(model_dict["prenatal_bin_size"], 100_000)
        self.assertIn("prenatal", metadata_dict)

        arrow_meta = ref_meta.build_arrow_metadata()
        self.assertIn(PRENATAL_METADATA_KEY, arrow_meta)

        reconstructed = ReferenceMetadata.from_dict(
            decode_metadata(arrow_meta)
            | {"contig_lengths": {"chr1": 1_000_000, "chrY": 500_000}}
        )
        self.assertEqual(reconstructed.mode, "prenatal")
        self.assertEqual(reconstructed.bin_size, 5000)
        self.assertEqual(reconstructed.prenatal_bin_size, 100_000)
        if reconstructed.prenatal is None:
            self.fail("expected non-None reconstructed.prenatal")
        self.assertEqual(
            reconstructed.prenatal.yfrac_threshold, prenatal_meta.yfrac_threshold
        )

    def test_reference_metadata_validation(self) -> None:
        with self.assertRaisesRegex(SchemaError, "bin_size must be a positive integer"):
            ReferenceMetadata(
                bin_size=-1,
                contig_lengths={"chr1": 100},
                branches=("autosomal",),
            )
        with self.assertRaisesRegex(
            SchemaError, "mode must be 'germline' or 'prenatal'"
        ):
            _call(
                ReferenceMetadata,
                bin_size=5000,
                contig_lengths={"chr1": 100},
                branches=("autosomal",),
                mode="invalid_mode",
            )
        with self.assertRaisesRegex(
            SchemaError, "contig_lengths must be a non-empty object"
        ):
            ReferenceMetadata(
                bin_size=5000,
                contig_lengths={},
                branches=("autosomal",),
            )

    def test_sample_metadata_validation_and_error_boundary(self) -> None:
        with self.assertRaises(SchemaError):
            SampleMetadata(
                bin_size=0,
                contig_lengths={"chr1": 100},
                contig_order=("chr1",),
                qc={},
                filters={},
            )
        with self.assertRaises(SchemaError):
            SampleMetadata.from_dict({"bin_size": 5000, "contig_lengths": "invalid"})
        with self.assertRaises(SchemaError):
            ReferenceMetadata.from_dict(
                {"contig_lengths": {"chr1": 100}, "model": {"pca_components": "bad"}}
            )

    def test_metadata_schema_error_boundary_and_sample_metadata_post_init(
        self,
    ) -> None:
        with self.assertRaises(SchemaError):
            SampleMetadata(
                bin_size=0,
                contig_lengths={"chr1": 10_000},
                contig_order=("chr1",),
                qc={},
                filters={},
            )
        with self.assertRaises(SchemaError):
            SampleMetadata(
                bin_size=True,
                contig_lengths={"chr1": 10_000},
                contig_order=("chr1",),
                qc={},
                filters={},
            )
        with self.assertRaises(SchemaError):
            SampleMetadata(
                bin_size=5_000,
                contig_lengths={"chr1": 0},
                contig_order=("chr1",),
                qc={},
                filters={},
            )
        with self.assertRaises(SchemaError):
            SampleMetadata(
                bin_size=5_000,
                contig_lengths={"chr1": 10_000},
                contig_order=("chr2",),
                qc={},
                filters={},
            )

        base_s_meta = decode_metadata(
            metadata_for(
                ArtifactKind.SAMPLE,
                contig_lengths={"chr1": 5_000},
                values={
                    "bin_size": 5_000,
                    "qc": {},
                    "filters": asdict(ReadFilters()),
                },
            )
        )
        for bad_frag in (123, ["not", "mapping"], {"paired_end": True}):
            bad_dict = {**base_s_meta, "fragmentomics": bad_frag}
            with self.assertRaises(SchemaError):
                validate_metadata(bad_dict, ArtifactKind.SAMPLE)
            with self.assertRaises(SchemaError):
                validate_schema(
                    SAMPLE_SCHEMA.with_metadata(encode_metadata(bad_dict)),
                    ArtifactKind.SAMPLE,
                )
            with self.assertRaises(SchemaError):
                SampleMetadata.from_dict(bad_dict)

        with self.assertRaises(SchemaError):
            SampleMetadata.from_dict({})
        with self.assertRaises(SchemaError):
            SampleMetadata.from_dict({**base_s_meta, "bin_size": "five_kb"})

        base_ref = make_reference_table(
            branches=["autosomal", "autosomal"],
            contigs=["chr1", "chr1"],
            starts=[0, 5_000],
            ends=[5_000, 10_000],
            contig_lengths={"chr1": 10_000},
            pca_loadings=[[0.0], [0.0]],
            model={
                "bin_size": 5_000,
                "branches": ["autosomal"],
                "pca_components": 1,
            },
            sample_count=2,
        )
        ref_dict = decode_metadata(base_ref.schema.metadata)
        model_obj = ref_dict["model"]
        if not isinstance(model_obj, dict):
            self.fail("expected dict for ref_dict['model']")
        for bad_field, bad_val in (
            ("pca_components", "five"),
            ("min_mappability", "high"),
            ("max_batch_memory_mb", "many"),
            ("sample_count", "two"),
        ):
            corrupt_ref_dict = {
                **ref_dict,
                "model": {**model_obj, bad_field: bad_val},
            }
            corrupt_table = base_ref.replace_schema_metadata(
                encode_metadata(corrupt_ref_dict)
            )
            with self.assertRaises(SchemaError):
                ReferenceMetadata.from_dict(corrupt_ref_dict)
            with self.assertRaises(SchemaError):
                ReferenceMetadata.from_table(corrupt_table)
            with self.assertRaises(SchemaError):
                validate_reference_table(corrupt_table)

    def test_metadata_post_init_contracts(self) -> None:
        for bad_ver in ("1.0.0", "2.0.0"):
            with self.assertRaises(SchemaVersionError):
                SampleMetadata(
                    schema_version=bad_ver,
                    coordinate_system=COORDINATE_SYSTEM,
                    bin_size=5000,
                    contig_order=("chr1",),
                    contig_lengths={"chr1": 5000},
                    filters={"min_mapping_quality": 1},
                    qc={"effective_reads_examined": 1, "effective_reads_kept": 1},
                )
        with self.assertRaises(SchemaError):
            ReferenceMetadata(
                schema_version=SCHEMA_VERSION,
                coordinate_system="1-based-closed",
                bin_size=5000,
                contig_lengths={"chr1": 5000},
                branches=("autosomal",),
                autosomal_contigs=("chr1",),
                sex_contigs=(),
                pca_components=0,
            )

    def test_rfc8259_metadata_rejects_non_finite_floats(self) -> None:
        with self.assertRaises(SchemaError):
            encode_metadata({"bad": {"x": float("nan")}})
        with self.assertRaises(SchemaError):
            decode_metadata({b"ccnv.bad": b'{"x":NaN}'})
        with self.assertRaises(SchemaError):
            PrenatalModelMetadata.decode(b'{"prenatal_bin_size":100000,"x":Infinity}')

    def test_upfront_schema_contig_and_coordinate_bounds(self) -> None:
        import ccnv.models.schemas as schemas_mod

        max_contigs = getattr(schemas_mod, "MAX_SCHEMA_CONTIGS", None)
        max_coord = getattr(schemas_mod, "MAX_SCHEMA_COORD", None)
        self.assertEqual(max_contigs, 32_768)
        self.assertEqual(max_coord, 4_294_967_295)

        ok_contigs = {f"c{i}": 1_000 for i in range(32_768)}
        SampleMetadata(
            bin_size=1_000,
            contig_lengths=ok_contigs,
            contig_order=tuple(ok_contigs.keys()),
            qc={},
            filters={},
        )
        ReferenceMetadata(
            bin_size=1_000,
            contig_lengths=ok_contigs,
            branches=("autosomal",),
        )

        too_many = {f"c{i}": 1_000 for i in range(32_769)}
        with self.assertRaises(SchemaError):
            SampleMetadata(
                bin_size=1_000,
                contig_lengths=too_many,
                contig_order=tuple(too_many.keys()),
                qc={},
                filters={},
            )
        with self.assertRaises(SchemaError):
            ReferenceMetadata(
                bin_size=1_000,
                contig_lengths=too_many,
                branches=("autosomal",),
            )

        SampleMetadata(
            bin_size=5_000,
            contig_lengths={"chr1": 4_294_967_295},
            contig_order=("chr1",),
            qc={},
            filters={},
        )
        ReferenceMetadata(
            bin_size=5_000,
            contig_lengths={"chr1": 4_294_967_295},
            branches=("autosomal",),
        )
        with self.assertRaises(SchemaError):
            SampleMetadata(
                bin_size=5_000,
                contig_lengths={"chr1": 4_294_967_296},
                contig_order=("chr1",),
                qc={},
                filters={},
            )
        with self.assertRaises(SchemaError):
            ReferenceMetadata(
                bin_size=5_000,
                contig_lengths={"chr1": 4_294_967_296},
                branches=("autosomal",),
            )

        for bad_starts, bad_ends in (
            (np.array([0], dtype=np.int64), np.array([4_294_967_296], dtype=np.int64)),
            (np.array([-1], dtype=np.int64), np.array([5_000], dtype=np.int64)),
        ):
            fit = BranchFitArrays(
                branch=BRANCH_AUTOSOMAL,
                contigs=("chr1",),
                starts=bad_starts,
                ends=bad_ends,
                masked=np.array([False], dtype=np.bool_),
            )
            with self.assertRaises(SchemaError):
                fit.to_table()

        with tempfile.TemporaryDirectory() as tmpdir:
            bam_path = Path(tmpdir) / "sample.bam"
            bam_path.write_bytes(b"bam")
            for bad_header in (
                [("chr1", 4_294_967_296)],
                [(f"scaf_{i}", 1_000) for i in range(32_769)],
            ):
                with (
                    patch(
                        "ccnv.extract.read_alignment_header", return_value=bad_header
                    ),
                    patch(
                        "ccnv.extract.scan_alignment_bins",
                        side_effect=AssertionError("scan_alignment_bins must not run"),
                    ),
                    self.assertRaises(ExtractError),
                ):
                    extract_sample_table(
                        ExtractConfig(
                            alignment=bam_path,
                            prefix=Path(tmpdir) / "out",
                            bin_size=5_000,
                            all_contigs=True,
                        )
                    )

    def test_select_layout_enforces_schema_contig_and_coord_bounds(self) -> None:
        from ccnv.models.domain import select_layout

        self.assertEqual(
            select_layout([("chr1", 4_294_967_295)]), [("chr1", 4_294_967_295)]
        )
        with self.assertRaises(ExtractError):
            select_layout([("chr1", 4_294_967_296)])
        with self.assertRaises(ExtractError):
            select_layout(
                [(f"scaf_{i}", 1_000) for i in range(32_769)], all_contigs=True
            )

    def test_prenatal_metadata_drops_chrx_cov_mean_and_validates_35_frag_features(
        self,
    ) -> None:
        base = make_prenatal_metadata()
        self.assertFalse(hasattr(base, "female_chrx_cov_mean"))
        self.assertNotIn("female_chrx_cov_mean", base.to_dict())

        valid_35 = make_prenatal_metadata(
            ff_frag_weights=[0.1] * 35,
            ff_frag_bias=-1.5,
            ff_frag_feature_mean=[0.0] * 35,
            ff_frag_feature_scale=[1.0] * 35,
        )
        self.assertEqual(PrenatalModelMetadata.decode(valid_35.encode()), valid_35)

        for field_name in (
            "ff_frag_weights",
            "ff_frag_feature_mean",
            "ff_frag_feature_scale",
        ):
            for bad_len in (34, 36):
                bad_payload = valid_35.to_dict()
                bad_payload[field_name] = [1.0] * bad_len
                with self.assertRaises(ValueError):
                    PrenatalModelMetadata.from_dict(bad_payload)

    def test_fragmentomics_ultra_hmw_fraction_and_leukocyte_qc_gate(self) -> None:
        def _frag_with(
            *, total: int, dinuc_380: int, ultra_381: int, high_mw: float
        ) -> FragmentomicsMetadata:
            hist = [0] * 571
            hist[136] = max(0, total - dinuc_380 - ultra_381)
            hist[350] = dinuc_380  # 380 bp (within dinucleosome upper bound)
            hist[351] = ultra_381  # 381 bp (first ultra-HMW bin)
            return FragmentomicsMetadata(
                paired_end=True,
                total_paired_fragments=total,
                chromatosome_mode_bp=166.0,
                core_shoulder_bp=143.0,
                sizing_shift_bp=0.0,
                self_referenced_peak_ratio=0.35,
                dinucleosome_fraction=0.12,
                high_mw_fraction=high_mw,
                helical_10bp_amplitude=0.04,
                helical_10bp_phase=1.0,
                motif_diversity_score=0.9,
                hist_autosomal=hist,
                hist_chry=[0] * 571,
                hist_chrx=[0] * 571,
                end_motif_counts=[1] * 256,
            )

        normal_dinuc = _frag_with(total=1000, dinuc_380=150, ultra_381=0, high_mw=0.15)
        self.assertAlmostEqual(normal_dinuc.ultra_hmw_fraction, 0.0)
        qc_normal = summarize_fragmentomics_qc(normal_dinuc)
        if qc_normal is None:
            self.fail("expected non-None fragmentomics QC summary")
        self.assertAlmostEqual(float(str(qc_normal["high_mw_fraction"])), 0.15)
        self.assertAlmostEqual(float(str(qc_normal["ultra_hmw_fraction"])), 0.0)
        self.assertEqual(qc_normal["warnings"], [])

        boundary = _frag_with(total=1000, dinuc_380=100, ultra_381=30, high_mw=0.13)
        self.assertAlmostEqual(boundary.ultra_hmw_fraction, 0.03)
        qc_boundary = summarize_fragmentomics_qc(boundary)
        if qc_boundary is None:
            self.fail("expected non-None fragmentomics QC summary")
        self.assertEqual(qc_boundary["warnings"], [])

        lysed = _frag_with(total=1000, dinuc_380=10, ultra_381=31, high_mw=0.041)
        self.assertAlmostEqual(lysed.ultra_hmw_fraction, 0.031)
        qc_lysed = summarize_fragmentomics_qc(lysed)
        if qc_lysed is None:
            self.fail("expected non-None fragmentomics QC summary")
        self.assertAlmostEqual(float(str(qc_lysed["ultra_hmw_fraction"])), 0.031)
        self.assertEqual(qc_lysed["warnings"], ["WARN_HIGH_LEUKOCYTE_DNA"])

        empty_frag = _frag_with(total=0, dinuc_380=0, ultra_381=0, high_mw=0.0)
        self.assertEqual(empty_frag.ultra_hmw_fraction, 0.0)

    def test_schema_v3_reference_and_prenatal_metadata_fields(self) -> None:
        from ccnv.models.prenatal_meta import (
            PrenatalModelMetadata as DirectPrenatalMeta,
        )

        self.assertIs(PrenatalModelMetadata, DirectPrenatalMeta)
        motif_f = [0.20, 0.15, 0.10, 0.05, 0.15, 0.10, 0.15, 0.10]
        motif_m = [0.10, 0.15, 0.15, 0.10, 0.15, 0.10, 0.15, 0.10]
        pm = make_prenatal_metadata(
            ff_frag_weights=[0.1] * 35,
            ff_frag_bias=-0.5,
            ff_frag_feature_mean=[0.0] * 35,
            ff_frag_feature_scale=[1.0] * 35,
            ffa_oof_r2=0.82,
            alpha_dm_frag=4500.0,
            alpha_dm_motif=3200.0,
            p_fetal_motif_8=motif_f,
            p_maternal_motif_8=motif_m,
        )
        restored_pm = PrenatalModelMetadata.decode(pm.encode())
        self.assertEqual(restored_pm, pm)
        self.assertEqual(restored_pm.ffa_oof_r2, 0.82)
        self.assertEqual(restored_pm.alpha_dm_frag, 4500.0)
        self.assertEqual(restored_pm.alpha_dm_motif, 3200.0)
        self.assertEqual(restored_pm.p_fetal_motif_8, motif_f)
        self.assertEqual(restored_pm.p_maternal_motif_8, motif_m)

        with self.assertRaises(ValueError):
            make_prenatal_metadata(p_fetal_motif_8=[0.25] * 4)
        with self.assertRaises(ValueError):
            make_prenatal_metadata(
                p_maternal_motif_8=[-0.1, 0.3, 0.2, 0.1, 0.1, 0.1, 0.2, 0.1]
            )

        ref_meta = ReferenceMetadata(
            bin_size=5000,
            contig_lengths={"chr1": 100_000},
            branches=("autosomal",),
            branch_sys_var_log2={"autosomal": 4e-5},
            repeat_mask_summary={"autosomal": 3, "total": 3},
        )
        decoded_ref = ReferenceMetadata.from_dict(
            decode_metadata(ref_meta.build_arrow_metadata())
        )
        self.assertEqual(decoded_ref.branch_sys_var_log2, {"autosomal": 4e-5})
        self.assertEqual(decoded_ref.repeat_mask_summary, {"autosomal": 3, "total": 3})

    def test_predict_config_mosaic_and_result_v3_contracts(self) -> None:
        default_cfg = PredictConfig(
            sample=Path("s.ccnv"), reference=Path("r.ccnv"), prefix=Path("out")
        )
        self.assertTrue(default_cfg.mosaic)
        self.assertAlmostEqual(default_cfg.min_mosaic_fraction, 0.15)
        for lo_hi in (0.05, 0.85):
            ok_cfg = PredictConfig(
                sample=Path("s.ccnv"),
                reference=Path("r.ccnv"),
                prefix=Path("out"),
                mosaic=False,
                min_mosaic_fraction=lo_hi,
            )
            self.assertFalse(ok_cfg.mosaic)
            self.assertAlmostEqual(ok_cfg.min_mosaic_fraction, lo_hi)
        for bad_frac in (0.049, 0.851, 0.0, -0.1, 1.0, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                PredictConfig(
                    sample=Path("s.ccnv"),
                    reference=Path("r.ccnv"),
                    prefix=Path("out"),
                    min_mosaic_fraction=bad_frac,
                )
        with self.assertRaises(TypeError):
            _call(
                PredictConfig,
                sample=Path("s.ccnv"),
                reference=Path("r.ccnv"),
                prefix=Path("out"),
                mosaic="yes",
            )

        seg_default = SegmentResult("chr1", 0, 10_000, 0.0, 0.0, 1.0, 2, None)
        self.assertEqual(seg_default.baseline_ploidy, 2)
        self.assertIsNone(seg_default.mosaic_ci_low)
        self.assertIsNone(seg_default.mosaic_ci_high)

        seg_mos = SegmentResult(
            "chrX",
            0,
            10_000,
            -0.3,
            -5.0,
            1.0,
            2,
            "loss",
            mosaic_fraction=0.22,
            mosaic_ci=(0.16, 0.28),
            baseline_ploidy=1,
        )
        self.assertEqual(seg_mos.baseline_ploidy, 1)
        self.assertAlmostEqual(seg_mos.mosaic_ci_low or 0.0, 0.16)
        self.assertAlmostEqual(seg_mos.mosaic_ci_high or 0.0, 0.28)

        advisory_twin = TwinResult(
            call="FM",
            fetal_sexes=("F", "M"),
            is_twin=False,
            twin_probability=0.88,
            confidence=0.88,
            posteriors={"FF": 0.02, "FM": 0.88, "MM": 0.10},
            male_ff=0.06,
            female_ff=0.05,
        )
        ff_adv = FetalFractionResult(
            fetal_sex="M",
            active_ff=0.06,
            active_ff_source="FFY",
            ffy=0.06,
            ffx=0.06,
            ffa=0.11,
            chrx_ratio=0.97,
            chry_score=0.01,
            yfrac_threshold=0.004,
            sca=SCAResult("XY", False, 0.99, -2.0),
            gestation="singleton",
            twin=advisory_twin,
        )
        self.assertEqual(ff_adv.gestation, "singleton")
        self.assertEqual(ff_adv.twin, advisory_twin)

    def test_prenatal_metadata_forward_calibration_and_zero_weight_invariant(
        self,
    ) -> None:
        meta = make_prenatal_metadata(
            olm_weights=[0.2, -0.1],
            ffa_cal_intercept=0.035,
            ffa_cal_slope=0.42,
            ffa_cal_sigma=0.028,
            ff_size_cal_intercept=0.018,
            ff_size_cal_slope=0.64,
            ff_size_cal_sigma=0.021,
        )
        as_dict = meta.to_dict()
        for key in (
            "ffa_cal_intercept",
            "ffa_cal_slope",
            "ffa_cal_sigma",
            "ff_size_cal_intercept",
            "ff_size_cal_slope",
            "ff_size_cal_sigma",
        ):
            self.assertIn(key, as_dict)
        self.assertEqual(PrenatalModelMetadata.from_dict(as_dict), meta)
        self.assertEqual(PrenatalModelMetadata.decode(meta.encode()), meta)

        stripped = dict(as_dict)
        for key in (
            "ffa_cal_intercept",
            "ffa_cal_slope",
            "ffa_cal_sigma",
            "ff_size_cal_intercept",
            "ff_size_cal_slope",
            "ff_size_cal_sigma",
        ):
            stripped.pop(key)
        stripped["ffa_std"] = 0.10
        stripped["ffa_oof_r2"] = 0.5
        stripped["ff_size_std"] = 0.045
        defaulted = PrenatalModelMetadata.from_dict(stripped)
        self.assertEqual(defaulted.ffa_cal_intercept, 0.0)
        self.assertEqual(defaulted.ffa_cal_slope, 1.0)
        self.assertEqual(defaulted.ffa_cal_sigma, 0.10)
        self.assertEqual(defaulted.ff_size_cal_intercept, 0.0)
        self.assertEqual(defaulted.ff_size_cal_slope, 1.0)
        self.assertEqual(defaulted.ff_size_cal_sigma, 0.08)

        stripped_ens = dict(stripped)
        stripped_ens["ff_frag_weights"] = [0.05] * 35
        stripped_ens["ff_frag_bias"] = -2.2
        stripped_ens["ff_frag_feature_mean"] = [0.0] * 35
        stripped_ens["ff_frag_feature_scale"] = [1.0] * 35
        stripped_ens["ffa_oof_r2"] = -0.1
        defaulted_ens = PrenatalModelMetadata.from_dict(stripped_ens)
        self.assertEqual(defaulted_ens.ffa_cal_slope, 0.0)
        self.assertEqual(defaulted_ens.ffa_cal_sigma, 0.10)
        self.assertEqual(defaulted_ens.ff_size_cal_sigma, 0.045)

        zero_direct = make_prenatal_metadata(olm_weights=[0.0, 0.0], ffa_cal_slope=0.75)
        self.assertEqual(zero_direct.ffa_cal_slope, 0.0)
        empty_direct = make_prenatal_metadata(olm_weights=[], ffa_cal_slope=0.75)
        self.assertEqual(empty_direct.ffa_cal_slope, 0.0)
        replaced_zero = replace(meta, olm_weights=[0.0, 0.0])
        self.assertEqual(replaced_zero.ffa_cal_slope, 0.0)
        self.assertEqual(replaced_zero.ff_size_cal_slope, 0.64)
        zero_frag = make_prenatal_metadata(
            ff_frag_weights=[0.0] * 35,
            ff_frag_bias=-2.2,
            ff_frag_feature_mean=[0.0] * 35,
            ff_frag_feature_scale=[1.0] * 35,
            ff_size_cal_slope=0.82,
        )
        self.assertEqual(zero_frag.ff_size_cal_slope, 0.0)
        self.assertEqual(
            replace(zero_frag, ff_size_cal_slope=0.5).ff_size_cal_slope, 0.0
        )

        for bad_kwargs in (
            {"ffa_cal_intercept": float("nan")},
            {"ff_size_cal_intercept": float("inf")},
            {"ffa_cal_slope": -0.01},
            {"ff_size_cal_slope": -1e-4},
            {"ffa_cal_sigma": 0.0},
            {"ff_size_cal_sigma": -0.01},
            {"ffa_cal_sigma": float("nan")},
        ):
            with self.assertRaises(ValueError):
                _call(make_prenatal_metadata, **bad_kwargs)
        with self.assertRaises(SchemaError):
            PrenatalModelMetadata.decode(json.dumps({**as_dict, "ffa_cal_slope": None}))


if __name__ == "__main__":
    unittest.main()
