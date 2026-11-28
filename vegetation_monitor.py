"""Offline NDVI change classification and Folium layers for exploratory monitoring.

All thresholds and statuses are screening heuristics; they are NOT calibrated
forest-change detection or carbon MRV certification.
"""
from __future__ import annotations

import math
from typing import Any

import folium
from branca.element import Element

DEFAULT_DELTA_THRESHOLD = 0.10
DISPLAY_CAP = 1200

CHANGE_CLASSES: dict[str, dict[str, str]] = {
    "degradation_potentielle": {"label": "Baisse de végétation", "color": "#c43c39"},
    "stable": {"label": "Variation faible / stable", "color": "#547da3"},
    "reverdissement_potentiel": {"label": "Hausse de végétation", "color": "#278e55"},
}


def classify_ndvi_delta(delta: float, threshold: float = DEFAULT_DELTA_THRESHOLD) -> str:
    """Classify an absolute NDVI index difference, not a percent change."""
    if not (math.isfinite(delta) and math.isfinite(threshold)) or threshold <= 0:
        raise ValueError("NDVI delta and threshold must be finite; threshold must be positive")
    if delta <= -threshold + 1e-10:
        return "degradation_potentielle"
    if delta >= threshold - 1e-10:
        return "reverdissement_potentiel"
    return "stable"


def _pixel_centers(features: list[dict[str, Any]]) -> list[tuple[float, float] | None]:
    """Recover lon/lat of 300 m sample centres from GEE features."""
    centers: list[tuple[float, float] | None] = []
    for sample in features:
        geometry = sample.get("geometry") or {}
        coords = geometry.get("coordinates") if geometry.get("type") == "Point" else None
        try:
            if not isinstance(coords, (list, tuple)) or len(coords) < 2:
                raise ValueError("Coordinates are absent")
            lon, lat = float(coords[0]), float(coords[1])
            if not (math.isfinite(lon) and math.isfinite(lat) and -180 <= lon <= 180 and -90 <= lat <= 90):
                raise ValueError("Coordinates outside Earth")
            centers.append((lon, lat))
        except (TypeError, ValueError):
            centers.append(None)
    return centers


def summarize_monitor_samples(
    features: list[dict[str, Any]],
    threshold: float = DEFAULT_DELTA_THRESHOLD,
    display_cap: int = DISPLAY_CAP,
) -> dict[str, Any]:
    """Summarize mutually valid 300 m locations, with display sampling kept separate.

    Percentages are of complete sampled 300 m pixel centres, not a precise
    area-weighted land-cover fraction. Null/masked rows are coverage failures.
    """
    if not (0.02 <= threshold <= 0.30):
        raise ValueError("The screening threshold must be between 0.02 and 0.30 NDVI")
    if display_cap < 1:
        raise ValueError("display_cap must be positive")

    candidates = len(features)
    centers = _pixel_centers(features)
    classified: list[dict[str, Any]] = []
    for f, center in zip(features, centers):
        props = f.get("properties") or {}
        try:
            base = float(props["NDVI_2019"])
            end = float(props["NDVI_2024"])
        except (KeyError, TypeError, ValueError):
            continue
        if not (math.isfinite(base) and math.isfinite(end) and -1.0 <= base <= 1.0 and -1.0 <= end <= 1.0):
            continue
        delta = end - base
        category = classify_ndvi_delta(delta, threshold)
        pixel: dict[str, Any] = {
            "ndvi_2019": round(base, 5),
            "ndvi_2024": round(end, 5),
            "delta_ndvi": round(delta, 5),
            "class": category,
        }
        if center is not None:
            pixel.update({"lon": round(center[0], 6), "lat": round(center[1], 6)})
        classified.append(pixel)

    valid_count = len(classified)
    if valid_count == 0:
        raise ValueError("Aucun pixel avec des mesures NDVI valides pour les deux années.")
    counts = {key: sum(p["class"] == key for p in classified) for key in CHANGE_CLASSES}
    percentages = {key: round(100 * value / valid_count, 2) for key, value in counts.items()}
    delta_mean = sum(p["delta_ndvi"] for p in classified) / valid_count
    base_mean = sum(p["ndvi_2019"] for p in classified) / valid_count
    end_mean = sum(p["ndvi_2024"] for p in classified) / valid_count
    coverage = 100 * valid_count / candidates if candidates else 0.0
    # Low valid coverage cannot be described as representative of the parcel.
    if valid_count < 3 or coverage < 60:
        alert = "DONNEES_LIMITEES"
        alert_label = "Données limitées : interprétation prudente"
    elif percentages["degradation_potentielle"] >= 25:
        alert = "ALERTE_DEGRADATION"
        alert_label = "Alerte : baisse de végétation sur une part importante des pixels"
    elif percentages["degradation_potentielle"] >= 10:
        alert = "VIGILANCE"
        alert_label = "Vigilance : baisse de végétation localisée"
    elif percentages["reverdissement_potentiel"] >= 25:
        alert = "REVERDISSEMENT_POTENTIEL"
        alert_label = "Hausse de végétation détectée (à vérifier)"
    else:
        alert = "STABLE"
        alert_label = "Pas d'évolution forte dominante détectée"

    points = [p for p in classified if "lat" in p and "lon" in p]
    if len(points) > display_cap:
        # Deterministic, uniform sub-selection for UI, never for statistics.
        from math import floor
        indices = [floor(i * (len(points) - 1) / (display_cap - 1)) for i in range(display_cap)] if display_cap > 1 else [0]
        points = [points[i] for i in indices]

    return {
        "sampled_grid_count": candidates,
        "valid_pixel_count": valid_count,
        "invalid_pixel_count": candidates - valid_count,
        "valid_coverage_pct": round(coverage, 2),
        "mean_ndvi_2019": round(base_mean, 5),
        "mean_ndvi_2024": round(end_mean, 5),
        "mean_delta_ndvi": round(delta_mean, 5),
        "counts": counts,
        "percentages": percentages,
        "alert": {"code": alert, "label": alert_label},
        "pixels": points,
        "map": {"point_count": len(points), "display_cap": display_cap, "is_downsampled": len(points) < len(classified)},
    }


def add_vegetation_change_layer(parcel_map: folium.Map, pixels: list[dict[str, Any]]) -> int:
    """Render discrete coloured pixel-centre markers on an independent togglable layer."""
    layer = folium.FeatureGroup(name="Évolution NDVI 2019–2024 (pixels 300 m)", show=True, overlay=True)
    added = 0
    for p in pixels:
        try:
            lat, lon, delta = float(p["lat"]), float(p["lon"]), float(p["delta_ndvi"])
            category = str(p["class"])
            n19, n24 = float(p["ndvi_2019"]), float(p["ndvi_2024"])
        except (KeyError, TypeError, ValueError):
            continue
        if not all(map(math.isfinite, (lat, lon, delta, n19, n24))):
            continue
        if not (-90 <= lat <= 90 and -180 <= lon <= 180) or category not in CHANGE_CLASSES:
            continue
        style = CHANGE_CLASSES[category]
        folium.CircleMarker(
            [lat, lon],
            radius=6,
            color=style["color"],
            weight=1,
            fill=True,
            fill_color=style["color"],
            fill_opacity=0.78,
            tooltip=(f"{style['label']} | 2019 : {n19:.3f} | 2024 : {n24:.3f} "
                     f"| ΔNDVI : {delta:+.3f}"),
        ).add_to(layer)
        added += 1
    if not added:
        return 0
    layer.add_to(parcel_map)
    legend = """
    <div style="position:fixed;z-index:9999;bottom:28px;right:24px;
      padding:10px 12px;background:rgba(255,255,255,0.94);
      border:1px solid #999;border-radius:8px;color:#20312a;
      font:12px Arial,sans-serif;max-width:245px;box-shadow:0 2px 9px #0002;">
      <div style="font-weight:700;margin-bottom:5px;">Évolution NDVI · 2019–2024</div>
      <div><span style="color:#c43c39;">●</span> Baisse de végétation potentielle</div>
      <div><span style="color:#547da3;">●</span> Variation faible / stable</div>
      <div><span style="color:#278e55;">●</span> Hausse de végétation potentielle</div>
      <div style="margin-top:5px;color:#44554c;line-height:1.3;">
        Points de grille 300 m. Une évolution NDVI n'est pas une mesure de carbone.
      </div>
    </div>
    """
    parcel_map.get_root().html.add_child(Element(legend))
    return added
