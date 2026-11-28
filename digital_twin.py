"""Forest Digital Twin — SYMBIOSE-TTA 2.0 (module 1).

Assembles one per-parcel "digital twin" record from the analyses the platform
already runs honestly: carbon stock with uncertainty (V4), NDVI monitoring,
vegetation state, evolution, fire/degradation risk. Nothing new is claimed:
every section keeps its source and its limits.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from carbon_evolution import build_carbon_evolution
from fire_risk import assess_fire_risk, vegetation_state

TWIN_DISCLAIMER = (
    "Jumeau numérique indicatif de parcelle : synthèse des analyses SYMBIOSE-TTA existantes "
    "(carbone V4 + incertitude, suivi NDVI, risques). Chaque section conserve sa source "
    "et ses limites ; aucune nouvelle mesure n'est créée par agrégation."
)

# Official SYMBIOSE 2.0 honesty labels (validated in the ChatGPT design review):
# OBSERVÉ (satellite/field observation), ESTIMÉ (model output), DÉTECTÉ (observed
# change, cause not assumed), SIMULÉ (theoretical scenario), VÉRIFIÉ TERRAIN
# (documented field measurement — never used yet, no field data exists).
LABEL_OBSERVE = "OBSERVÉ"
LABEL_ESTIME = "ESTIMÉ"
LABEL_DETECTE = "DÉTECTÉ"
LABEL_SIMULE = "SIMULÉ"
LABEL_VERIFIE_TERRAIN = "VÉRIFIÉ TERRAIN"


def build_digital_twin(parcel_label: str,
                       geometry: dict[str, Any] | None,
                       carbon: dict[str, Any] | None,
                       monitor: dict[str, Any] | None,
                       carbon_provenance: dict[str, str] | None = None,
                       monitor_provenance: dict[str, str] | None = None) -> dict[str, Any]:
    indicators = (carbon or {}).get("mean_indicators") or {}
    fire = assess_fire_risk(indicators)
    vegetation = vegetation_state(monitor)
    evolution = build_carbon_evolution(carbon, monitor)

    # Degradation risk from the NDVI class distribution (heuristic, labelled).
    degradation: dict[str, Any] = {"available": False}
    if monitor and monitor.get("percentages"):
        pct = monitor["percentages"]
        degraded_pct = float(pct.get("degraded", 0.0) or 0.0)
        degradation = {
            "available": True,
            "degraded_area_pct": degraded_pct,
            "risk_class": ("élevé" if degraded_pct >= 30 else
                           "modéré" if degraded_pct >= 10 else "faible"),
            "note": "Part des cellules 300 m classées 'degraded' (NDVI). Heuristique indicative, "
                    "seuil non calibré sur référence terrain.",
        }

    return {
        "record_type": "symbiose_digital_twin_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "parcel_label": parcel_label,
        "geometry": geometry,
        "area_ha": (carbon or {}).get("area_ha") or (monitor or {}).get("area_ha"),
        "carbon": {
            "data_label": LABEL_ESTIME,
            "label_note": "Stock de carbone aérien estimé (pas le carbone total de l'écosystème) ; "
                          "carte 300 m désagrégée, référence validée à 1 km.",
            "predicted_carbon_t_ha": (carbon or {}).get("predicted_carbon_t_ha"),
            "estimated_carbon_stock_t": (carbon or {}).get("estimated_carbon_stock_t"),
            "co2_stock_equivalent_t": (carbon or {}).get("co2_stock_equivalent_t"),
            "spatial_p10_carbon_t_ha": (carbon or {}).get("spatial_p10_carbon_t_ha"),
            "spatial_p90_carbon_t_ha": (carbon or {}).get("spatial_p90_carbon_t_ha"),
            "uncertainty": (carbon or {}).get("uncertainty"),
            "reliability": (carbon or {}).get("reliability"),
            "provenance": carbon_provenance,
        },
        "vegetation": {**vegetation, "data_label": LABEL_OBSERVE},
        "indices": {
            "data_label": LABEL_OBSERVE,
            "ndvi_summer": indicators.get("NDVI_summer"),
            "ndwi_summer": indicators.get("NDWI_summer"),
            "ndmi_summer": indicators.get("NDMI_summer"),
            "mean_ndvi_2019": (monitor or {}).get("mean_ndvi_2019"),
            "mean_ndvi_2024": (monitor or {}).get("mean_ndvi_2024"),
            "mean_delta_ndvi": (monitor or {}).get("mean_delta_ndvi"),
        },
        "evolution": {**evolution, "data_label": LABEL_OBSERVE},
        "fire_risk": {**fire, "data_label": LABEL_SIMULE},
        "degradation_risk": {**degradation, "data_label": LABEL_DETECTE},
        "provenance": {
            "carbon": carbon_provenance,
            "monitor": monitor_provenance,
        },
        "disclaimer": TWIN_DISCLAIMER,
    }
