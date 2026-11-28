"""Classified vegetation-change map (2019-2024) with indicative area statistics.

Builds on vegetation_monitor pixel classifications: improved / degraded / stable,
plus an explicit no-data class. Areas are INDICATIVE: each valid 300 m sample
centre is counted as one nominal 9 ha cell; they are not exact surveyed areas.
An NDVI change is not a carbon-stock change.
"""
from __future__ import annotations

import math
from typing import Any

PIXEL_AREA_HA = 9.0  # nominal 300 m x 300 m cell

CLASS_LABELS: dict[str, str] = {
    "reverdissement_potentiel": "improved",
    "degradation_potentielle": "degraded",
    "stable": "stable",
}


def area_stats(monitor_result: dict[str, Any], *, pixel_area_ha: float = PIXEL_AREA_HA) -> dict[str, Any]:
    """Indicative per-class areas from a monitor-parcel result.

    Counts valid classified pixels per class and scales by the nominal 300 m
    cell area. No-data = sampled grid cells without a valid two-year measure.
    Percentages are of valid pixels only; a coverage note is attached.
    """
    if not (math.isfinite(pixel_area_ha) and pixel_area_ha > 0):
        raise ValueError("pixel_area_ha must be a positive finite number")
    counts = monitor_result.get("counts")
    if not counts:
        raise ValueError("Résultat sans classes de pixels (parcelle sous-pixel ou sans grille).")
    valid = int(monitor_result.get("valid_pixel_count") or 0)
    sampled = int(monitor_result.get("sampled_grid_count") or 0)
    if valid <= 0:
        raise ValueError("Aucun pixel valide pour une statistique surfacique.")
    areas: dict[str, float] = {}
    percentages: dict[str, float] = {}
    for raw_key, out_key in CLASS_LABELS.items():
        n = int(counts.get(raw_key, 0))
        areas[out_key] = round(n * pixel_area_ha, 2)
        percentages[out_key] = round(100 * n / valid, 2)
    no_data = max(0, sampled - valid)
    areas["no_data"] = round(no_data * pixel_area_ha, 2)
    percentages["no_data"] = round(100 * no_data / sampled, 2) if sampled else None
    return {
        "period": "2019-2024",
        "classification": "NDVI_change",
        "threshold": monitor_result.get("delta_threshold"),
        "threshold_method": "heuristic_fixed",  # à calibrer sur zones stables de référence
        "pixel_area_ha": pixel_area_ha,
        "areas_ha": areas,
        "percentages_of_valid_pixels": percentages,
        "valid_pixel_count": valid,
        "sampled_grid_count": sampled,
        "valid_coverage_pct": monitor_result.get("valid_coverage_pct"),
        "note": (
            "Surfaces indicatives : 1 pixel valide = 1 cellule nominale de 9 ha. "
            "Une évolution NDVI ne démontre ni déforestation, ni reboisement, "
            "ni variation du stock de carbone."
        ),
    }


def change_map_result(monitor_result: dict[str, Any]) -> dict[str, Any]:
    """Full change-map payload: classification stats + map-ready pixels."""
    stats = area_stats(monitor_result)
    pixels = monitor_result.get("pixels") or []
    return {
        **stats,
        "mean_delta_ndvi": monitor_result.get("mean_delta_ndvi"),
        "alert": monitor_result.get("alert"),
        "pixels": pixels,
        "map": monitor_result.get("map"),
    }
