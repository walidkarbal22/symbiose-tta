"""Folium map layers for SYMBIOSE-TTA pixel-wise carbon estimates.

The heat layer interpolates display values from 300 m pixel centres; it is not a
higher-resolution prediction raster or an exact outline of WCMC source cells.
"""
from __future__ import annotations

import math
from typing import Any

import folium
from branca.element import Element
from folium.plugins import HeatMap
from shapely.geometry import box, mapping, shape

# Colour progression: pale sand (low carbon) to dark green (high carbon).
STOPS = [
    (0.00, "#f2d6a2"),
    (0.25, "#e6bd6d"),
    (0.50, "#a6cf83"),
    (0.75, "#52a86a"),
    (1.00, "#126844"),
]


def _valid_pixels(pixels: list[dict[str, Any]]) -> list[dict[str, float]]:
    """Accept only finite, geographic, nonnegative numerical pixel predictions."""
    valid: list[dict[str, float]] = []
    for pixel in pixels:
        try:
            lat = float(pixel["lat"])
            lon = float(pixel["lon"])
            value = float(pixel["predicted_carbon_t_ha"])
        except (KeyError, TypeError, ValueError):
            continue
        if not (math.isfinite(lat) and math.isfinite(lon) and math.isfinite(value)):
            continue
        if -90 <= lat <= 90 and -180 <= lon <= 180 and value >= 0:
            valid.append({"lat": lat, "lon": lon, "predicted_carbon_t_ha": value})
    return valid


def _interpolated_color(position: float) -> str:
    """Return an interpolated HTML colour on a fixed 0..1 display gradient."""
    position = max(0.0, min(1.0, position))
    for (p1, start), (p2, end) in zip(STOPS, STOPS[1:]):
        if position <= p2:
            ratio = (position - p1) / (p2 - p1)
            rgb1 = tuple(int(start[i : i + 2], 16) for i in (1, 3, 5))
            rgb2 = tuple(int(end[i : i + 2], 16) for i in (1, 3, 5))
            mixed = (round(a + ratio * (b - a)) for a, b in zip(rgb1, rgb2))
            return "#" + "".join(f"{n:02x}" for n in mixed)
    return STOPS[-1][1]


def add_carbon_heatmap(parcel_map: folium.Map, pixels: list[dict[str, Any]], parcel_geometry: dict[str, Any] | None = None) -> int:
    """Attach a continuous heat layer, exact-value markers, and a parcel-relative legend.

    Returns the number of valid points displayed. Empty data creates no layers.
    """
    points = _valid_pixels(pixels)
    if not points:
        return 0

    carbon_values = [p["predicted_carbon_t_ha"] for p in points]
    low, high = min(carbon_values), max(carbon_values)
    span = high - low

    def relative(value: float) -> float:
        return (value - low) / span if span > 1e-9 else 0.5

    # The interpolated layer is explicitly visual. Raw predictions remain at 300 m centres.
    gradient = {position: color for position, color in STOPS}
    intensity_points = [
        [p["lat"], p["lon"], 0.20 + 0.80 * relative(p["predicted_carbon_t_ha"])]
        for p in points
    ]
    HeatMap(
        intensity_points,
        name="Carte thermique du carbone (lissage visuel)",
        min_opacity=0.45,
        max_zoom=15,
        radius=28,
        blur=16,
        gradient=gradient,
        show=False,
    ).add_to(parcel_map)

    # A separate togglable layer keeps each *actual* model value inspectable.
    parcel_shape = None
    if parcel_geometry:
        try:
            parcel_shape = shape(parcel_geometry)
            if not parcel_shape.is_valid:
                parcel_shape = parcel_shape.buffer(0)
        except Exception:
            parcel_shape = None

    point_layer = folium.FeatureGroup(
        name="Valeurs par pixel 300 m (survol)", show=True, overlay=True, control=True
    )
    for pt in points:
        c = pt["predicted_carbon_t_ha"]
        col = _interpolated_color(relative(c))
        dlat, dlon = 0.00142, 0.00172
        tip = f"Carbone estim\u00e9 : {c:.2f} t C/ha"
        if parcel_shape is not None:
            cell = box(pt["lon"] - dlon, pt["lat"] - dlat, pt["lon"] + dlon, pt["lat"] + dlat)
            clipped = cell.intersection(parcel_shape)
            geoms = (
                [g for g in clipped.geoms if g.geom_type in {"Polygon", "MultiPolygon"}]
                if clipped.geom_type == "GeometryCollection"
                else [clipped]
            )
            for g in geoms:
                if g.is_empty or g.area <= 0:
                    continue
                folium.GeoJson(
                    mapping(g),
                    style_function=lambda _f, color=col: {
                        "color": color,
                        "weight": 0.6,
                        "fillColor": color,
                        "fillOpacity": 0.78,
                    },
                    tooltip=folium.Tooltip(tip),
                ).add_to(point_layer)
        else:
            folium.Rectangle(
                bounds=[
                    [pt["lat"] - dlat, pt["lon"] - dlon],
                    [pt["lat"] + dlat, pt["lon"] + dlon],
                ],
                color=col,
                weight=0.8,
                fill=True,
                fill_color=col,
                fill_opacity=0.72,
                tooltip=tip,
            ).add_to(point_layer)
    point_layer.add_to(parcel_map)

    colour_bar = ",".join(color for _, color in STOPS)
    # Only rendered values are interpolated; the text explicitly prevents map overclaiming.
    legend = f"""
    <div style="position:fixed;z-index:9999;bottom:28px;left:24px;
        padding:10px 12px;background:rgba(255,255,255,0.94);
        border:1px solid #999;border-radius:8px;color:#20312a;
        font:12px Arial,sans-serif;max-width:255px;box-shadow:0 2px 9px #0002;">
      <div style="font-weight:700;margin-bottom:5px;">Carbone estimé (t C/ha)</div>
      <div style="width:215px;height:12px;border-radius:4px;
        background:linear-gradient(to right,{colour_bar});"></div>
      <div style="display:flex;justify-content:space-between;margin-top:3px;">
        <span>{low:.1f} (min)</span><span>{high:.1f} (max)</span>
      </div>
      <div style="margin-top:5px;color:#44554c;line-height:1.3;">
        Échelle relative à la parcelle. Lissage visuel à partir des points 300 m.
      </div>
    </div>
    """
    parcel_map.get_root().html.add_child(Element(legend))
    return len(points)


def geometry_bounds(geometry: dict[str, Any]) -> list[list[float]] | None:
    """Return [[south, west], [north, east]] for Polygon or MultiPolygon GeoJSON."""
    coordinates = geometry.get("coordinates")
    positions: list[tuple[float, float]] = []

    def walk(part: Any) -> None:
        if not isinstance(part, (list, tuple)):
            return
        if len(part) >= 2 and all(isinstance(v, (float, int)) for v in part[:2]):
            positions.append((float(part[0]), float(part[1])))
        else:
            for child in part:
                walk(child)

    walk(coordinates)
    if not positions:
        return None
    return [[min(lat for _, lat in positions), min(lon for lon, _ in positions)],
            [max(lat for _, lat in positions), max(lon for lon, _ in positions)]]


def add_uncertainty_layer(parcel_map: folium.Map, pixels: list[dict[str, Any]],
                          q10: float | None, q90: float | None) -> int:
    """Per-pixel P10-P90 bounds and a relative-uncertainty colour map.

    Each valid 300 m centre gets L = max(0, pred + q10), U = max(0, pred + q90)
    from the calibration artifact; marker colour shows the relative interval
    width (green narrow -> red wide). Empirical interval, not a confidence map.
    Returns the number of points displayed; 0 if calibration is unavailable.
    """
    if q10 is None or q90 is None:
        return 0
    try:
        q10f, q90f = float(q10), float(q90)
    except (TypeError, ValueError):
        return 0
    if not (math.isfinite(q10f) and math.isfinite(q90f)):
        return 0
    points = _valid_pixels(pixels)
    if not points:
        return 0

    def rel_width(value: float) -> float:
        return min(1.0, (q90f - q10f) / max(value, 1e-6) / 2.0)

    def color(position: float) -> str:
        position = max(0.0, min(1.0, position))
        r = round(46 + position * (196 - 46))
        g = round(139 - position * (139 - 60))
        b = round(87 - position * (87 - 57))
        return f"#{r:02x}{g:02x}{b:02x}"

    layer = folium.FeatureGroup(name="Incertitude P10–P90 par pixel (survol)", show=False, overlay=True, control=True)
    added = 0
    for pt in points:
        pred = pt["predicted_carbon_t_ha"]
        low_b = max(0.0, pred + q10f)
        high_b = max(0.0, pred + q90f)
        folium.CircleMarker(
            [pt["lat"], pt["lon"]],
            radius=5,
            color=color(rel_width(pred)),
            weight=1,
            fill=True,
            fill_color=color(rel_width(pred)),
            fill_opacity=0.7,
            tooltip=(f"Estimation : {pred:.2f} t C/ha | P10–P90 : {low_b:.2f} – {high_b:.2f} "
                     f"| largeur relative : {rel_width(pred)*2:.0%}"),
        ).add_to(layer)
        added += 1
    if not added:
        return 0
    layer.add_to(parcel_map)
    legend = """
    <div style="position:fixed;z-index:9999;bottom:28px;left:24px;
      padding:10px 12px;background:rgba(255,255,255,0.94);
      border:1px solid #999;border-radius:8px;color:#20312a;
      font:12px Arial,sans-serif;max-width:250px;box-shadow:0 2px 9px #0002;">
      <div style="font-weight:700;margin-bottom:5px;">Incertitude P10–P90 (par pixel)</div>
      <div><span style="color:#2e8b57;">●</span> Intervalle relativement étroit</div>
      <div><span style="color:#c43c39;">●</span> Intervalle relativement large</div>
      <div style="margin-top:5px;color:#44554c;line-height:1.3;">
        Intervalle empirique de prédiction, pas une mesure. Calibration par
        validation spatiale imbriquée (couverture indépendante ≈ 82 %, domaine Rif) ;
        pas une garantie à l'échelle du pixel.
      </div>
    </div>
    """
    parcel_map.get_root().html.add_child(Element(legend))
    return added
