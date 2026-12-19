"""Prenatal model metadata container and RFC-8259 JSON codecs for ccnv."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, fields
from typing import Final

import pyarrow as pa

from ccnv.models.exceptions import SchemaError

PRENATAL_METADATA_KEY: Final[bytes] = b"ccnv.prenatal"

_MISSING: Final[object] = object()
_NUM_MOTIF_GROUPS: Final[int] = 8
_NUM_FRAG_BANDS: Final[int] = 24
_FRAG_DENSITY_LEN: Final[int] = 571
_FF_FRAG_DIM: Final[int] = 35
_SIMPLEX_SUM_TOL: Final[float] = 1e-3

__all__ = [
    "PRENATAL_METADATA_KEY",
    "PrenatalModelMetadata",
]


def _as_bool(raw: object, name: str) -> bool:
    if not isinstance(raw, bool):
        raise TypeError(f"{name} must be a boolean, got {raw!r}")
    return raw


def _as_int(raw: object, name: str) -> int:
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise TypeError(f"{name} must be an integer, got {raw!r}")
    return int(raw)


def _as_float(raw: object, name: str, *, finite: bool = False) -> float:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise TypeError(f"{name} must be numeric, got {raw!r}")
    val = float(raw)
    if finite and not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {raw!r}")
    return val


def _req_bool(data: Mapping[str, object], key: str, default: object = _MISSING) -> bool:
    raw = data[key] if default is _MISSING else data.get(key, default)
    return _as_bool(raw, key)


def _req_int(data: Mapping[str, object], key: str, default: object = _MISSING) -> int:
    raw = data[key] if default is _MISSING else data.get(key, default)
    return _as_int(raw, key)


def _opt_int(data: Mapping[str, object], key: str) -> int | None:
    raw = data.get(key)
    return None if raw is None else _as_int(raw, key)


def _req_float(
    data: Mapping[str, object],
    key: str,
    default: object = _MISSING,
    *,
    finite: bool = False,
) -> float:
    raw = data[key] if default is _MISSING else data.get(key, default)
    return _as_float(raw, key, finite=finite)


def _opt_float(data: Mapping[str, object], key: str) -> float | None:
    raw = data.get(key)
    return None if raw is None else _as_float(raw, key)


def _req_float_list(data: Mapping[str, object], key: str) -> list[float]:
    raw = data[key]
    if not isinstance(raw, (list, tuple)):
        raise TypeError(f"{key} must be a sequence of floats, got {raw!r}")
    return [_as_float(item, key) for item in raw]


def _opt_float_list(data: Mapping[str, object], key: str) -> list[float] | None:
    if data.get(key) is None:
        return None
    return _req_float_list(data, key)


def _req_int_list(data: Mapping[str, object], key: str) -> list[int]:
    raw = data[key]
    if not isinstance(raw, (list, tuple)):
        raise TypeError(f"{key} must be a sequence of integers, got {raw!r}")
    return [_as_int(item, key) for item in raw]


def _opt_int_list(data: Mapping[str, object], key: str) -> list[int] | None:
    if data.get(key) is None:
        return None
    return _req_int_list(data, key)


def _is_pos_int(val: object) -> bool:
    return isinstance(val, int) and not isinstance(val, bool) and val > 0


def _reject_json_constant(token: str) -> object:
    raise ValueError(f"non-RFC-8259 JSON constant {token!r}")


def _validate_motif_simplex_8(vec: object, name: str) -> None:
    if not isinstance(vec, (list, tuple)) or len(vec) != _NUM_MOTIF_GROUPS:
        actual: object = (
            len(vec) if isinstance(vec, (list, tuple)) else type(vec).__name__
        )
        raise ValueError(
            f"{name} must contain {_NUM_MOTIF_GROUPS} probabilities, got {actual}"
        )
    vals = [_as_float(item, name, finite=True) for item in vec]
    if any(v < 0.0 for v in vals):
        raise ValueError(f"{name} probabilities must be non-negative")
    total = sum(vals)
    if abs(total - 1.0) > _SIMPLEX_SUM_TOL:
        raise ValueError(f"{name} probabilities must sum to 1.0, got {total:.6f}")


def _validate_corr_matrix_4x4(mat: object, name: str) -> list[list[float]]:
    if not isinstance(mat, (list, tuple)) or len(mat) != 4:
        raise ValueError(f"{name} must be a 4x4 sequence of floats")
    rows: list[list[float]] = []
    for row in mat:
        if not isinstance(row, (list, tuple)) or len(row) != 4:
            raise ValueError(f"{name} must be a 4x4 sequence of floats")
        rows.append([_as_float(item, name, finite=True) for item in row])
    for i in range(4):
        if abs(rows[i][i] - 1.0) > 1e-6:
            raise ValueError(f"{name} diagonal entries must be 1.0")
        for j in range(i + 1, 4):
            if abs(rows[i][j] - rows[j][i]) > 1e-6:
                raise ValueError(f"{name} must be symmetric")
            if abs(rows[i][j]) > 0.99:
                raise ValueError(
                    f"{name} off-diagonal entries must lie in [-0.99, 0.99]"
                )
    chol = [[0.0] * 4 for _ in range(4)]
    for i in range(4):
        for j in range(i + 1):
            acc = rows[i][j] - sum(chol[i][k] * chol[j][k] for k in range(j))
            if i == j:
                if acc <= 1e-9:
                    raise ValueError(f"{name} must be strictly positive definite")
                chol[i][j] = math.sqrt(acc)
            else:
                chol[i][j] = acc / chol[j][j]
    return rows


def _opt_corr_matrix_4x4(
    data: Mapping[str, object], key: str
) -> list[list[float]] | None:
    raw = data.get(key)
    if raw is None:
        return None
    if not isinstance(raw, (list, tuple)):
        raise TypeError(f"{key} must be a 4x4 sequence of floats")
    out: list[list[float]] = []
    for row in raw:
        if not isinstance(row, (list, tuple)):
            raise TypeError(f"{key} must be a 4x4 sequence of floats")
        out.append([_as_float(item, key, finite=True) for item in row])
    return out


@dataclass(frozen=True, slots=True)
class PrenatalModelMetadata:
    """Scalar parameters for prenatal models serialized under ccnv.prenatal."""

    prenatal_bin_size: int
    yfrac_threshold: float
    ffy_slope: float
    olm_weights: list[float]
    olm_bias: float
    female_chrx_ratio_mean: float
    female_chrx_ratio_std: float
    alpha_1: float = -0.5
    ffy_std: float = 0.01
    ffa_std: float = 0.02
    ffa_logit_mode: bool = True
    p_fetal_density: list[float] | None = None
    p_maternal_density: list[float] | None = None
    ff_frag_weights: list[float] | None = None
    ff_frag_bias: float | None = None
    ff_frag_feature_mean: list[float] | None = None
    ff_frag_feature_scale: list[float] | None = None
    ff_size_std: float = 0.018
    msy_bg_rate: float | None = None
    clean_msy_bins: list[int] | None = None
    quarantined_samples: list[int] | None = None
    band_fisher_weights: list[float] | None = None
    mu_fetal_w: float | None = None
    mu_maternal_w: float | None = None
    ffa_oof_r2: float | None = None
    alpha_dm_frag: float = 10_000.0
    alpha_dm_motif: float = 10_000.0
    p_fetal_motif_8: list[float] | None = None
    p_maternal_motif_8: list[float] | None = None
    ffa_cal_intercept: float = 0.0
    ffa_cal_slope: float = 1.0
    ffa_cal_sigma: float = 0.02
    ff_size_cal_intercept: float = 0.0
    ff_size_cal_slope: float = 1.0
    ff_size_cal_sigma: float = 0.018
    sca_corr_4x4: list[list[float]] | None = None

    def __post_init__(self) -> None:
        """Validate prenatal model metadata invariants and forward-model parameters."""
        if not _is_pos_int(self.prenatal_bin_size):
            raise ValueError(
                f"prenatal_bin_size must be a positive integer, got {self.prenatal_bin_size!r}"
            )
        for attr in ("female_chrx_ratio_mean", "female_chrx_ratio_std", "alpha_1"):
            _as_float(getattr(self, attr), attr, finite=True)
        yfrac_val = _as_float(self.yfrac_threshold, "yfrac_threshold", finite=True)
        if yfrac_val < 0.0:
            raise ValueError(f"yfrac_threshold must be non-negative, got {yfrac_val!r}")
        ffy_slope_val = _as_float(self.ffy_slope, "ffy_slope", finite=True)
        if ffy_slope_val <= 0.0:
            raise ValueError(f"ffy_slope must be positive, got {ffy_slope_val!r}")
        for attr in ("female_chrx_ratio_std", "ffy_std", "ffa_std", "ff_size_std"):
            std_val = _as_float(getattr(self, attr), attr, finite=True)
            if std_val < 0.0:
                raise ValueError(f"{attr} must be non-negative, got {std_val!r}")
        for attr in ("mu_fetal_w", "mu_maternal_w"):
            mu_val = getattr(self, attr)
            if mu_val is not None:
                parsed_mu = _as_float(mu_val, attr, finite=True)
                if parsed_mu <= 0.0:
                    raise ValueError(f"{attr} must be positive, got {parsed_mu!r}")
        if self.band_fisher_weights is not None:
            if (
                not isinstance(self.band_fisher_weights, (list, tuple))
                or len(self.band_fisher_weights) != _NUM_FRAG_BANDS
            ):
                raise ValueError(
                    f"band_fisher_weights must contain {_NUM_FRAG_BANDS} elements"
                )
            for item in self.band_fisher_weights:
                w_val = _as_float(item, "band_fisher_weights", finite=True)
                if w_val < 0.0:
                    raise ValueError(
                        f"band_fisher_weights entries must be non-negative, got {w_val!r}"
                    )
        for attr in ("p_fetal_density", "p_maternal_density"):
            dens = getattr(self, attr)
            if dens is not None:
                if not isinstance(dens, (list, tuple)) or len(dens) not in (
                    _NUM_FRAG_BANDS,
                    _FRAG_DENSITY_LEN,
                ):
                    raise ValueError(
                        f"{attr} must contain {_NUM_FRAG_BANDS} or {_FRAG_DENSITY_LEN} elements"
                    )
                for item in dens:
                    d_val = _as_float(item, attr, finite=True)
                    if d_val < 0.0:
                        raise ValueError(
                            f"{attr} entries must be non-negative, got {d_val!r}"
                        )
        if self.alpha_1 >= 0.0:
            raise ValueError(f"alpha_1 must be negative, got {self.alpha_1!r}")
        if self.ffa_oof_r2 is not None:
            _as_float(self.ffa_oof_r2, "ffa_oof_r2", finite=True)
        for attr in ("alpha_dm_frag", "alpha_dm_motif"):
            alpha_val = _as_float(getattr(self, attr), attr, finite=True)
            if alpha_val <= 0.0:
                raise ValueError(f"{attr} must be positive, got {alpha_val!r}")
        for attr in (
            "ff_frag_weights",
            "ff_frag_feature_mean",
            "ff_frag_feature_scale",
        ):
            vec = getattr(self, attr)
            if vec is not None:
                if not isinstance(vec, (list, tuple)) or len(vec) != _FF_FRAG_DIM:
                    actual: object = (
                        len(vec)
                        if isinstance(vec, (list, tuple))
                        else type(vec).__name__
                    )
                    raise ValueError(
                        f"{attr} must contain {_FF_FRAG_DIM} elements, got {actual}"
                    )
                for item in vec:
                    _as_float(item, attr, finite=True)
        for attr in ("p_fetal_motif_8", "p_maternal_motif_8"):
            motif_vec = getattr(self, attr)
            if motif_vec is not None:
                _validate_motif_simplex_8(motif_vec, attr)
        for attr in ("ffa_cal_intercept", "ff_size_cal_intercept"):
            _as_float(getattr(self, attr), attr, finite=True)
        for attr in ("ffa_cal_slope", "ff_size_cal_slope"):
            slope_val = _as_float(getattr(self, attr), attr, finite=True)
            if slope_val < 0.0:
                raise ValueError(f"{attr} must be non-negative, got {slope_val!r}")
        for attr in ("ffa_cal_sigma", "ff_size_cal_sigma"):
            sigma_val = _as_float(getattr(self, attr), attr, finite=True)
            if sigma_val <= 0.0:
                raise ValueError(f"{attr} must be positive, got {sigma_val!r}")
        if not any(abs(w) > 1e-12 for w in self.olm_weights):
            object.__setattr__(self, "ffa_cal_slope", 0.0)
        if self.ff_frag_weights is not None and not any(
            abs(w) > 1e-12 for w in self.ff_frag_weights
        ):
            object.__setattr__(self, "ff_size_cal_slope", 0.0)
        if self.sca_corr_4x4 is not None:
            object.__setattr__(
                self,
                "sca_corr_4x4",
                _validate_corr_matrix_4x4(self.sca_corr_4x4, "sca_corr_4x4"),
            )

    def to_dict(self) -> dict[str, object]:
        """Convert metadata container to a JSON-serializable dictionary."""
        out: dict[str, object] = {}
        for f in fields(self):
            val = getattr(self, f.name)
            if val is None or isinstance(val, bool):
                out[f.name] = val
            elif f.name == "prenatal_bin_size":
                out[f.name] = int(val)
            elif f.name in ("clean_msy_bins", "quarantined_samples") and isinstance(
                val, (list, tuple)
            ):
                out[f.name] = [int(x) for x in val]
            elif f.name == "sca_corr_4x4" and isinstance(val, (list, tuple)):
                out[f.name] = [[float(x) for x in row] for row in val]
            elif isinstance(val, (list, tuple)):
                out[f.name] = [float(x) for x in val]
            else:
                out[f.name] = float(val)
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> PrenatalModelMetadata:
        """Construct prenatal model metadata from a parsed dictionary."""
        ffa_std = _req_float(data, "ffa_std", 0.02)
        ff_frag_weights = _opt_float_list(data, "ff_frag_weights")
        ff_size_std = _req_float(data, "ff_size_std", 0.018)
        ffa_oof_r2 = _opt_float(data, "ffa_oof_r2")
        default_ffa_slope = (
            0.0
            if (
                ffa_oof_r2 is not None
                and math.isfinite(ffa_oof_r2)
                and ffa_oof_r2 <= 0.0
            )
            else 1.0
        )
        default_ffa_sigma = (
            ffa_std if (math.isfinite(ffa_std) and ffa_std > 0.0) else 0.02
        )
        valid_size_std = (
            ff_size_std if (math.isfinite(ff_size_std) and ff_size_std > 0.0) else 0.018
        )
        default_size_sigma = (
            max(valid_size_std, 0.08) if ff_frag_weights is None else valid_size_std
        )
        return cls(
            prenatal_bin_size=_req_int(data, "prenatal_bin_size"),
            yfrac_threshold=_req_float(data, "yfrac_threshold"),
            ffy_slope=_req_float(data, "ffy_slope"),
            olm_weights=_req_float_list(data, "olm_weights"),
            olm_bias=_req_float(data, "olm_bias"),
            female_chrx_ratio_mean=_req_float(
                data, "female_chrx_ratio_mean", finite=True
            ),
            female_chrx_ratio_std=_req_float(
                data, "female_chrx_ratio_std", finite=True
            ),
            alpha_1=_req_float(data, "alpha_1", -0.5, finite=True),
            ffy_std=_req_float(data, "ffy_std", 0.01),
            ffa_std=ffa_std,
            ffa_logit_mode=_req_bool(data, "ffa_logit_mode", True),
            p_fetal_density=_opt_float_list(data, "p_fetal_density"),
            p_maternal_density=_opt_float_list(data, "p_maternal_density"),
            ff_frag_weights=ff_frag_weights,
            ff_frag_bias=_opt_float(data, "ff_frag_bias"),
            ff_frag_feature_mean=_opt_float_list(data, "ff_frag_feature_mean"),
            ff_frag_feature_scale=_opt_float_list(data, "ff_frag_feature_scale"),
            ff_size_std=ff_size_std,
            msy_bg_rate=_opt_float(data, "msy_bg_rate"),
            clean_msy_bins=_opt_int_list(data, "clean_msy_bins"),
            quarantined_samples=_opt_int_list(data, "quarantined_samples"),
            band_fisher_weights=_opt_float_list(data, "band_fisher_weights"),
            mu_fetal_w=_opt_float(data, "mu_fetal_w"),
            mu_maternal_w=_opt_float(data, "mu_maternal_w"),
            ffa_oof_r2=ffa_oof_r2,
            alpha_dm_frag=_req_float(data, "alpha_dm_frag", 10_000.0, finite=True),
            alpha_dm_motif=_req_float(data, "alpha_dm_motif", 10_000.0, finite=True),
            p_fetal_motif_8=_opt_float_list(data, "p_fetal_motif_8"),
            p_maternal_motif_8=_opt_float_list(data, "p_maternal_motif_8"),
            ffa_cal_intercept=_req_float(data, "ffa_cal_intercept", 0.0, finite=True),
            ffa_cal_slope=_req_float(
                data, "ffa_cal_slope", default_ffa_slope, finite=True
            ),
            ffa_cal_sigma=_req_float(
                data, "ffa_cal_sigma", default_ffa_sigma, finite=True
            ),
            ff_size_cal_intercept=_req_float(
                data, "ff_size_cal_intercept", 0.0, finite=True
            ),
            ff_size_cal_slope=_req_float(data, "ff_size_cal_slope", 1.0, finite=True),
            ff_size_cal_sigma=_req_float(
                data, "ff_size_cal_sigma", default_size_sigma, finite=True
            ),
            sca_corr_4x4=_opt_corr_matrix_4x4(data, "sca_corr_4x4"),
        )

    def encode(self) -> bytes:
        """Serialize metadata container to canonical RFC-8259 JSON UTF-8 bytes."""
        try:
            return json.dumps(
                self.to_dict(),
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            ).encode()
        except (TypeError, ValueError) as error:
            raise SchemaError(f"invalid prenatal metadata: {error}") from error

    @classmethod
    def decode(cls, raw: bytes | str | Mapping[str, object]) -> PrenatalModelMetadata:
        """Decode prenatal model metadata from JSON bytes, string, or mapping."""
        try:
            parsed: object = (
                raw.decode("utf-8") if isinstance(raw, (bytes, bytearray)) else raw
            )
            if isinstance(parsed, str):
                parsed = json.loads(parsed, parse_constant=_reject_json_constant)
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as error:
            raise SchemaError(f"invalid prenatal metadata JSON: {error}") from error
        if not isinstance(parsed, Mapping):
            raise SchemaError(
                f"invalid prenatal metadata payload: expected mapping, got {type(parsed)}"
            )
        try:
            return cls.from_dict(parsed)
        except (ValueError, TypeError, KeyError) as error:
            raise SchemaError(f"invalid prenatal metadata: {error}") from error

    @classmethod
    def from_metadata(
        cls, metadata: Mapping[bytes, bytes] | None
    ) -> PrenatalModelMetadata | None:
        """Extract and decode prenatal model metadata from Arrow schema metadata."""
        raw = None if metadata is None else metadata.get(PRENATAL_METADATA_KEY)
        return None if raw is None else cls.decode(raw)

    @classmethod
    def from_table(cls, table: pa.Table) -> PrenatalModelMetadata | None:
        """Extract and decode prenatal model metadata from an Arrow Table."""
        return cls.from_metadata(table.schema.metadata)
