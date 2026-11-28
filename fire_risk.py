"""Fire Risk Assessment — SYMBIOSE-TTA 2.0 (module 2).

Rule-based fire *susceptibility* index computed from the same parcel indicators
the V4 model uses (mean_indicators). This is NOT a fire prediction: it is a
relative, explainable susceptibility score derived from documented factors
(fuel dryness, fuel load, slope, climate). No probability of ignition, no date,
no exact prediction is claimed.
"""
from __future__ import annotations

from typing import Any

FIRE_RISK_DISCLAIMER = (
    "Indice de susceptibilité au feu fondé sur des règles expertes (sécheresse du combustible, "
    "charge de combustible, pente, climat). Ce N'EST PAS une prédiction d'incendie : aucune "
    "probabilité, date ou localisation d'un départ de feu n'est affirmée."
)

FIRE_RISK_METHOD = "rule_based_susceptibility_index_v1"

# Weights documented and fixed before use (expert rules, not fitted).
_W_DRYNESS = 0.30
_W_FUEL = 0.25
_W_CLIMATE = 0.20
_W_SLOPE = 0.15
_W_NBR = 0.10

_CLASSES = [
    (25.0, "faible"),
    (50.0, "modéré"),
    (75.0, "élevé"),
    (101.0, "très élevé"),
]

_REQUIRED = ("NDWI_summer", "NDVI_summer", "Slope", "Temp_Annual", "Precip_Annual")


def _clip(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _lin(value: float, low: float, high: float) -> float:
    """Map value from [low, high] onto [0, 1] (clipped)."""
    if high <= low:
        return 0.0
    return _clip((value - low) / (high - low), 0.0, 1.0)


def assess_fire_risk(indicators: dict[str, Any], *, season: str = "summer") -> dict[str, Any]:
    """Compute a 0-100 susceptibility score from parcel mean indicators.

    Missing indicators degrade the score honestly: the factor is reported as
    unavailable and its weight is redistributed over the available factors.
    """
    if not isinstance(indicators, dict) or not indicators:
        return {"available": False, "reason": "Aucun indicateur de parcelle fourni.",
                    "disclaimer": FIRE_RISK_DISCLAIMER, "method": FIRE_RISK_METHOD}

    factors: list[dict[str, Any]] = []

    def add(name: str, weight: float, score: float | None, detail: str) -> None:
        factors.append({"name": name, "weight": weight,
                        "score01": None if score is None else round(score, 3),
                        "available": score is not None, "detail": detail})

    ndwi = indicators.get("NDWI_summer")
    ndmi = indicators.get("NDMI_summer")
    dryness = None
    if ndwi is not None or ndmi is not None:
        # Low moisture (low NDWI / NDMI) -> high dryness.
        parts = []
        if ndwi is not None:
            parts.append(1.0 - _lin(float(ndwi), -0.4, 0.4))
        if ndmi is not None:
            parts.append(1.0 - _lin(float(ndmi), -0.2, 0.5))
        dryness = sum(parts) / len(parts)
    add("Sécheresse du combustible (NDWI/NDMI été)", _W_DRYNESS, dryness,
        "NDWI/NDMI estivaux faibles = végétation sèche")

    ndvi = indicators.get("NDVI_summer")
    forest = indicators.get("Forest_Frac")
    shrub = indicators.get("Shrub_Frac")
    grass = indicators.get("Grass_Frac")
    fuel = None
    if ndvi is not None or forest is not None or shrub is not None or grass is not None:
        fuel = (0.4 * _lin(float(ndvi or 0.0), 0.0, 0.8)
                + 0.3 * _clip(float(forest or 0.0), 0.0, 1.0)
                + 0.2 * _clip(float(shrub or 0.0), 0.0, 1.0)
                + 0.1 * _clip(float(grass or 0.0), 0.0, 1.0))
    add("Charge de combustible (NDVI, couvert forestier/arbustif)", _W_FUEL, fuel,
        "Végétation dense ou arbustive = combustible disponible")

    temp = indicators.get("Temp_Annual")
    precip = indicators.get("Precip_Annual")
    climate = None
    if temp is not None or precip is not None:
        parts = []
        if temp is not None:
            parts.append(_lin(float(temp), 5.0, 25.0))
        if precip is not None:
            parts.append(1.0 - _lin(float(precip), 200.0, 1200.0))
        climate = sum(parts) / len(parts)
    add("Climat (température / précipitations annuelles)", _W_CLIMATE, climate,
        "Chaud et sec = conditions favorables au feu")

    slope = indicators.get("Slope")
    slope_score = None if slope is None else _lin(float(slope), 0.0, 35.0)
    add("Pente (propagation)", _W_SLOPE, slope_score, "Pente forte = propagation plus rapide")

    nbr = indicators.get("NBR_summer")
    nbr_score = None if nbr is None else 1.0 - _lin(float(nbr), -0.1, 0.6)
    add("NBR estival (vigueur / stress)", _W_NBR, nbr_score, "NBR faible = végétation stressée")

    available = [f for f in factors if f["available"]]
    if not available:
        return {"available": False, "reason": "Indicateurs insuffisants pour le calcul.",
                    "factors": factors, "disclaimer": FIRE_RISK_DISCLAIMER, "method": FIRE_RISK_METHOD}

    total_weight = sum(f["weight"] for f in available)
    score01 = sum(f["weight"] * f["score01"] for f in available) / total_weight
    score = round(100.0 * score01, 1)
    risk_class = next(label for limit, label in _CLASSES if score < limit)

    return {
        "available": True,
        "score_0_100": score,
        "risk_class": risk_class,
        "season_reference": season,
        "factors": factors,
        "method": FIRE_RISK_METHOD,
        "disclaimer": FIRE_RISK_DISCLAIMER,
    }


def vegetation_state(monitor: dict[str, Any] | None) -> dict[str, Any]:
    """Classify the vegetation state of a parcel from its NDVI monitoring result."""
    if not monitor:
        return {"available": False, "reason": "Suivi NDVI non fourni."}
    delta = monitor.get("mean_delta_ndvi")
    threshold = monitor.get("delta_threshold", 0.10)
    if delta is None:
        return {"available": False, "reason": "Delta NDVI moyen indisponible."}
    if delta > threshold:
        state = "en_amélioration"
    elif delta < -threshold:
        state = "en_dégradation"
    else:
        state = "stable"
    return {
        "available": True,
        "state": state,
        "mean_ndvi_2019": monitor.get("mean_ndvi_2019"),
        "mean_ndvi_2024": monitor.get("mean_ndvi_2024"),
        "mean_delta_ndvi": delta,
        "note": "Signal de végétation NDVI : ne démontre ni reboisement, ni variation du stock de carbone.",
    }
