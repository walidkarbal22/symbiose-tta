"""Preset parcels, explicit synthetic fixtures, and validated live GEE response cache.

Synthetic fixtures MUST NEVER be described as Earth Engine observations.
"""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
CACHE_DIR = Path(os.getenv("SYMBIOSE_CACHE_DIR", str(HERE / ".live_cache")))
FIXTURE_DIR = HERE / "demo_fixtures"
MODEL_VERSION = "v4_gedi_meta3d"


def rectangle(center_lat: float, center_lon: float, half_lat: float = 0.010, half_lon: float = 0.011) -> dict[str, Any]:
    """Return an illustrative square near a locality, not its official land boundary."""
    west, east = round(center_lon-half_lon, 6), round(center_lon+half_lon, 6)
    south, north = round(center_lat-half_lat, 6), round(center_lat+half_lat, 6)
    return {"type": "Polygon", "coordinates": [[[west,south], [east,south], [east,north], [west,north], [west,south]]]}


PRESETS: dict[str, dict[str, Any]] = {
    "talassemtane": {
        "label": "Talassemtane — secteur forestier illustratif",
        "description": "Secteur de la forêt de Talassemtane. Rectangle pédagogique, pas une limite officielle du parc.",
        "center": [35.1350, -5.13835],
        "geometry": rectangle(35.1350, -5.13835),
    },
    "bab_berred": {
        "label": "Bab Berred — secteur montagnard illustratif",
        "description": "Rectangle de démonstration près de Bab Berred ; type de couvert à vérifier sur place.",
        "center": [34.9833, -4.91667],
        "geometry": rectangle(34.9833, -4.91667),
    },
    "derdara": {
        "label": "Vallée de Derdara — secteur agricole illustratif",
        "description": "Rectangle près de Derdara (Oued Laou), choisi pour illustrer une zone rurale ; occupation du sol non certifiée.",
        "center": [35.1213, -5.2903],
        "geometry": rectangle(35.1213, -5.2903),
    },
}


def geometry_key(geometry: dict[str, Any]) -> str:
    """Stable geometry identifier; ensure result cannot be reused for a different polygon."""
    if not isinstance(geometry, dict) or geometry.get("type") not in {"Polygon", "MultiPolygon"}:
        raise ValueError("Expected Polygon or MultiPolygon geometry")
    if not geometry.get("coordinates"):
        raise ValueError("Missing polygon coordinates")
    payload = json.dumps(geometry, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def cache_key(kind: str, geometry: dict[str, Any], *, threshold: float = 0.10) -> str:
    if kind not in {"carbon", "monitor"}:
        raise ValueError("Unknown analysis kind")
    suffix = "" if kind == "carbon" else f"_{threshold:.4f}"
    return f"{MODEL_VERSION}_{kind}_{geometry_key(geometry)}{suffix}.json"


def save_live_result(kind: str, geometry: dict[str, Any], result: dict[str, Any], *, threshold: float = 0.10) -> dict[str, str]:
    """Cache only successfully returned GEE API responses; never cache synthetic demo fixtures."""
    if not isinstance(result, dict) or "error" in result:
        raise ValueError("Cannot cache invalid result")
    # A synthetic fixture must NEVER be relabelled as genuine GEE data.
    if (result.get("synthetic") is True or
        "SIMULATION" in str(result.get("method", "")).upper() or
        "SYNTHETIC" in str(result.get("method", "")).upper()):
        raise ValueError("Synthetic responses cannot be stored as live GEE cache")
    required = ("predicted_carbon_t_ha", "mean_indicators") if kind == "carbon" else ("mean_delta_ndvi", "delta_threshold")
    if any(field not in result for field in required):
        raise ValueError("Result missing expected metrics")
    if kind == "monitor" and abs(float(result["delta_threshold"]) - threshold) > 1e-8:
        raise ValueError("Threshold mismatch")
    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    record = {
        "origin": "live_gee", "cached_at_utc": stamp,
        "geometry_hash": geometry_key(geometry), "model_version": MODEL_VERSION,
        "analysis_kind": kind, "threshold": threshold if kind == "monitor" else None,
        "result": result,
    }
    serialized = json.dumps(record, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    if len(serialized.encode("utf-8")) > 4_000_000:
        raise ValueError("Response too large for local cache")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = CACHE_DIR / cache_key(kind, geometry, threshold=threshold)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(serialized, encoding="utf-8")
    tmp.replace(path)
    return {"origin": "live_gee", "timestamp_utc": stamp}


def load_live_result(kind: str, geometry: dict[str, Any], *, threshold: float = 0.10) -> tuple[dict[str, Any], dict[str, str]] | None:
    path = CACHE_DIR / cache_key(kind, geometry, threshold=threshold)
    if not path.is_file() or path.stat().st_size > 4_000_000:
        return None
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
        if (record.get("origin") != "live_gee" or record.get("analysis_kind") != kind or
            record.get("model_version") != MODEL_VERSION or
            record.get("geometry_hash") != geometry_key(geometry)):
            return None
        if kind == "monitor" and abs(float(record.get("threshold")) - threshold) > 1e-8:
            return None
        result = record["result"]
        expected = "predicted_carbon_t_ha" if kind == "carbon" else "mean_delta_ndvi"
        if not isinstance(result, dict) or expected not in result:
            return None
        return result, {"origin": "cache_gee", "timestamp_utc": record["cached_at_utc"]}
    except (OSError, ValueError, TypeError, KeyError):
        return None


def load_demo_result(preset_id: str, kind: str, geometry: dict[str, Any], *, threshold: float = 0.10) -> tuple[dict[str, Any], dict[str, str]] | None:
    """Explicit SYNTHETIC demo. Never silently fallback to a fabricated observation."""
    if preset_id not in PRESETS or kind not in {"carbon", "monitor"}:
        return None
    if geometry_key(geometry) != geometry_key(PRESETS[preset_id]["geometry"]):
        return None
    if kind == "monitor" and abs(threshold - 0.10) > 1e-8:
        return None
    try:
        fixture = json.loads((FIXTURE_DIR / f"{preset_id}.json").read_text(encoding="utf-8"))
        if fixture.get("synthetic") is not True or fixture.get("preset_id") != preset_id:
            return None
        data = fixture[kind]
        return data, {"origin": "synthetic_fixture", "timestamp_utc": fixture.get("created_at_utc", "not applicable")}
    except (OSError, KeyError, ValueError):
        return None


def provenance_label(provenance: dict[str, str] | None) -> str:
    origin = (provenance or {}).get("origin")
    if origin == "live_gee":
        return "Résultat direct GEE (session actuelle)"
    if origin == "cache_gee":
        return "Copie locale d'un ancien résultat GEE (non actualisée)"
    if origin == "synthetic_fixture":
        return "SIMULATION SYNTHÉTIQUE : valeurs fictives, aucune extraction GEE"
    return "Origine non vérifiée"
