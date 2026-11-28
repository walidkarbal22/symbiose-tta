"""Carbon Evolution — SYMBIOSE-TTA 2.0 (module 3).

Honest temporal view: the V4 carbon model is anchored on the GEDI L4B V2
reference period (2019-04 to 2021-08) with 2023 covariates. We therefore DO NOT
produce per-year carbon estimates and we DO NOT invent data for years Earth
Engine cannot serve. What we expose:

- observed NDVI trajectory points (only for years the monitoring extraction covers),
- the single carbon estimate with its reference period and uncertainty,
- an explicit statement of what cannot be claimed.
"""
from __future__ import annotations

from typing import Any

EVOLUTION_DISCLAIMER = (
    "Le modèle carbone V4 est ancré sur la période de référence GEDI L4B V2 (2019-2021) "
    "avec des covariables 2023 : il ne produit PAS d'estimation de carbone par année. "
    "Seule la trajectoire NDVI observée est temporelle ; aucune donnée n'est extrapolée "
    "au-delà des périodes réellement disponibles dans Earth Engine."
)


def build_carbon_evolution(carbon: dict[str, Any] | None,
                           monitor: dict[str, Any] | None) -> dict[str, Any]:
    points: list[dict[str, Any]] = []
    if monitor:
        years = monitor.get("analysis_years") or [2019, 2024]
        if monitor.get("mean_ndvi_2019") is not None:
            points.append({"year": years[0], "kind": "ndvi_observation",
                           "value": monitor["mean_ndvi_2019"], "unit": "NDVI",
                           "label": "NDVI estival moyen observé (Sentinel-2)"})
        if monitor.get("mean_ndvi_2024") is not None:
            points.append({"year": years[-1], "kind": "ndvi_observation",
                           "value": monitor["mean_ndvi_2024"], "unit": "NDVI",
                           "label": "NDVI estival moyen observé (Sentinel-2)"})
    if carbon and carbon.get("predicted_carbon_t_ha") is not None:
        points.append({
            "year": None,
            "kind": "carbon_estimate",
            "value": carbon["predicted_carbon_t_ha"],
            "unit": "t C/ha",
            "label": "Estimation carbone V4 — période de référence GEDI 2019-2021, covariables 2023",
            "uncertainty": carbon.get("uncertainty"),
        })

    claims: list[str] = [
        "Aucune série annuelle de carbone n'est produite : le modèle n'est pas entraîné sur une série temporelle.",
        "Les points NDVI sont des observations Sentinel-2 réelles, pas des reconstructions.",
        "Aucune valeur n'est projetée pour 2026 ou au-delà.",
        "Une évolution NDVI ne démontre pas une évolution du stock de carbone.",
    ]
    return {
        "available": bool(points),
        "points": points,
        "reference_period": "GEDI L4B V2 : 2019-04-18 à 2021-08-04 ; covariables Sentinel 2023",
        "claims": claims,
        "disclaimer": EVOLUTION_DISCLAIMER,
    }
