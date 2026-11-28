"""Empirical prediction intervals and relative reliability for SYMBIOSE-TTA V4.

Intervals come from a calibration artifact (``uncertainty_calibration_v4.json``).
The active calibration is spatial out-of-fold (OOF) residual quantiles from a
nested Spatial Block CV, with interval width scaled to the predicted density.
Its independent coverage is validated: 82.48 % (CI95 80.4-84.3 %), Rif study
domain only; the constant-width variant was rejected after showing uneven
coverage across density ranges. A clearly-labelled provisional approximation
derived from the spatial CV RMSE remains as fallback, with
``coverage_validated = false``: no 80 % coverage claim is made for it.

Nothing here is a statistical guarantee; levels are relative indicators.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
CALIBRATION_PATH = HERE / "uncertainty_calibration_v4.json"

CO2_FACTOR = 44.0 / 12.0

# Relative interval-width heuristics (documented, NOT calibrated probabilities).
REL_WIDTH_MODERATE = 0.60
REL_WIDTH_WIDE = 1.00

_calibration_cache: dict[str, Any] | None = None


def load_calibration(path: Path = CALIBRATION_PATH) -> dict[str, Any]:
    """Load the calibration artifact; falls back to a marked provisional default."""
    global _calibration_cache
    if _calibration_cache is not None:
        return _calibration_cache
    calibration: dict[str, Any]
    try:
        calibration = json.loads(path.read_text(encoding="utf-8"))
        if calibration.get("q10") is None or calibration.get("q90") is None:
            raise ValueError("null quantiles")
    except (OSError, ValueError, TypeError):
        calibration = {
            "model_version": "v4_gedi_meta3d",
            "method": "unavailable",
            "interval": "P10-P90",
            "q10": None,
            "q90": None,
            "coverage_validated": False,
            "note": "Aucune calibration disponible : intervalle non calculé.",
        }
    _calibration_cache = calibration
    return calibration


def reset_calibration_cache() -> None:
    """Testing helper: force the next load_calibration to re-read the file."""
    global _calibration_cache
    _calibration_cache = None


def prediction_interval(
    y_hat: float,
    calibration: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Empirical P10-P90 interval for one density prediction (t C/ha).

    L = max(0, y_hat + q10), U = max(0, y_hat + q90) with q10/q90 the calibrated
    residual quantiles. Returns ``available: false`` when no calibration exists.
    """
    cal = calibration or load_calibration()
    if not (math.isfinite(y_hat) and y_hat >= 0):
        raise ValueError("y_hat must be a finite, non-negative density")
    q10, q90 = cal.get("q10"), cal.get("q90")
    if q10 is None or q90 is None or not (math.isfinite(float(q10)) and math.isfinite(float(q90))):
        return {
            "available": False,
            "method": cal.get("method", "unavailable"),
            "level": cal.get("interval", "P10-P90"),
            "density_low": None,
            "density_high": None,
            "coverage_validated": False,
            "note": cal.get("note", "Calibration indisponible."),
        }
    scale_cfg = cal.get("scale")
    if scale_cfg:  # density-scaled interval: s(y)=max(1, a+b*y); L=max(0,y+z10*s); U=max(0,y+z90*s)
        s_hat = max(1.0, float(scale_cfg["a"]) + float(scale_cfg["b"]) * y_hat)
        q10, q90 = float(scale_cfg["z10"]) * s_hat, float(scale_cfg["z90"]) * s_hat
    low = max(0.0, y_hat + float(q10))
    high = max(low, y_hat + float(q90))
    return {
        "available": True,
        "method": cal.get("method"),
        "level": cal.get("interval", "P10-P90"),
        "density_low": round(low, 4),
        "density_high": round(high, 4),
        "coverage_validated": bool(cal.get("coverage_validated", False)),
        "provisional": bool(cal.get("provisional", False)),
        "note": cal.get("note", ""),
    }


def parcel_intervals(
    mean_density: float,
    area_ha: float,
    calibration: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Aggregate a density interval to parcel stock and CO2e bounds.

    Stock_low = D_low x A_parcel ; CO2e = stock x 44/12. Aggregating pixel-level
    bounds this way does NOT by itself guarantee parcel-level coverage, because
    neighbouring pixel errors can be correlated.
    """
    if not (math.isfinite(area_ha) and area_ha > 0):
        raise ValueError("area_ha must be a positive finite number")
    interval = prediction_interval(mean_density, calibration)
    if not interval.get("available"):
        return {**interval, "stock_low_t": None, "stock_high_t": None,
                "co2_low_t": None, "co2_high_t": None}
    stock_low = interval["density_low"] * area_ha
    stock_high = interval["density_high"] * area_ha
    return {
        **interval,
        "stock_low_t": round(stock_low, 4),
        "stock_high_t": round(stock_high, 4),
        "co2_low_t": round(stock_low * CO2_FACTOR, 4),
        "co2_high_t": round(stock_high * CO2_FACTOR, 4),
        "aggregation_note": (
            "Bornes agrégées pixel-par-pixel ; la couverture au niveau parcelle "
            "n'est pas garantie (erreurs spatialement corrélées)."
        ),
    }


def domain_range_check(
    feature_row: dict[str, Any],
    ranges: dict[str, tuple[float, float]],
) -> dict[str, Any]:
    """Flag features outside documented training-domain ranges.

    This is a bounded-range check, not a kNN out-of-domain distance: it says
    whether each feature stays inside the value ranges seen at training time.
    """
    out_of_range: list[str] = []
    checked = 0
    for name, (low, high) in ranges.items():
        value = feature_row.get(name)
        if value is None:
            continue
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(numeric):
            continue
        checked += 1
        if numeric < low or numeric > high:
            out_of_range.append(name)
    return {
        "status": "within_domain" if not out_of_range else "partially_out_of_domain",
        "out_of_range_features": out_of_range,
        "checked_features": checked,
        "method": "bounded_range_check",
    }


def reliability_assessment(
    y_hat: float,
    interval: dict[str, Any],
    domain_check: dict[str, Any] | None = None,
    data_quality: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Relative reliability level (eleve / moyen / faible) with reasons.

    Combines: relative interval width, domain-range check, and data quality
    (valid-pixel coverage, image counts). With a non-coverage-validated
    calibration the level can never be "eleve".
    """
    reasons: list[str] = []
    score = 0  # higher = worse

    if interval.get("available"):
        width = float(interval["density_high"]) - float(interval["density_low"])
        rel_width = width / max(abs(y_hat), 1e-6)
        if rel_width > REL_WIDTH_WIDE:
            score += 2
            reasons.append(f"Intervalle très large ({rel_width:.0%} de l'estimation)")
        elif rel_width > REL_WIDTH_MODERATE:
            score += 1
            reasons.append(f"Intervalle large ({rel_width:.0%} de l'estimation)")
        if not interval.get("coverage_validated"):
            score += 1
            reasons.append("Calibration : couverture non validée sur blocs spatiaux indépendants")
    else:
        score += 1
        reasons.append("Intervalle d'incertitude non calculé (calibration indisponible)")

    if domain_check:
        oor = domain_check.get("out_of_range_features") or []
        if oor:
            score += 2
            reasons.append("Variables hors domaine d'entraînement : " + ", ".join(oor[:5]))

    if data_quality:
        coverage = data_quality.get("valid_coverage_pct")
        if coverage is not None and coverage < 60:
            score += 2
            reasons.append(f"Couverture de pixels valides faible ({coverage:.0f} %)")
        elif coverage is not None and coverage < 85:
            score += 1
            reasons.append(f"Couverture de pixels valides moyenne ({coverage:.0f} %)")
        summer_images = data_quality.get("s2_summer_image_count")
        if summer_images is not None and summer_images < 3:
            score += 1
            reasons.append(f"Peu d'images Sentinel-2 été ({summer_images})")
        pixels = data_quality.get("sampled_pixel_count")
        if pixels is not None and pixels < 3:
            score += 1
            reasons.append("Très peu de pixels 300 m analysés")

    if score >= 4:
        level = "faible"
    elif score >= 1:
        level = "moyen"
    else:
        level = "eleve"
    if not reasons:
        reasons.append("Intervalle resserré, variables dans le domaine, données de bonne qualité")
    return {"level": level, "score": score, "reasons": reasons,
            "note": "Indicateur de fiabilité relatif, pas une probabilité d'exactitude."}
