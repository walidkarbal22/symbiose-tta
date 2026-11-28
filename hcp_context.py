"""Official HCP territorial context for SYMBIOSE-TTA parcels.

Data: Haut-Commissariat au Plan (HCP), Direction régionale Tanger-Tétouan-Al Hoceïma.
"Cartographie de la pauvreté multidimensionnelle : paysage territorial et dynamique",
May 2025 — multidimensional poverty indicators by commune, reference years 2014 & 2024.
Provenance and method: data/hcp/README.md and data/hcp/commune_mapping.json.

Honesty rules (project convention):
- HCP values are OFFICIAL COMMUNE-LEVEL STATISTICS (label: STATISTIQUE OFFICIELLE HCP).
- They are NEVER per-pixel or per-forest measurements and NEVER model features.
- Parcel -> commune association is a documented spatial join of the INDICATIVE
  preset rectangle against OSM administrative boundaries (see commune_mapping.json);
  every commune a rectangle overlaps is reported separately, never averaged.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd

HERE = Path(__file__).resolve().parent
CSV_PATH = HERE / "data" / "hcp" / "processed" / "hcp_communes_2014_2024.csv"
MAPPING_PATH = HERE / "data" / "hcp" / "commune_mapping.json"

HCP_SOURCE = {
    "name": "Cartographie de la pauvreté multidimensionnelle — Mai 2025",
    "publisher": "Haut-Commissariat au Plan (HCP), Direction régionale TTA",
    "page_url": "https://www.hcp.ma/region-tanger/Cartographie-de-la-pauvrete-multidimensionnelle-paysage-territorial-et-dynamique-Mai-2025_a713.html",
    "file_url": "https://www.hcp.ma/region-tanger/attachment/2748121/",
    "unit": "commune",
    "years": (2014, 2024),
    "label": "STATISTIQUE OFFICIELLE HCP",
}

METRICS = (
    ("mpi", "Indice de pauvreté multidimensionnelle (MPI, 0-1)"),
    ("poverty_rate_pct", "Taux de pauvreté multidimensionnelle (% population)"),
    ("intensity_pct", "Intensité de la pauvreté A (% moyen de privations)"),
    ("vulnerability_rate_pct", "Taux de vulnérabilité à la pauvreté (% population)"),
)


@lru_cache(maxsize=1)
def load_hcp_dataset() -> pd.DataFrame:
    """Load the extracted HCP commune-level table (2014 & 2024)."""
    return pd.read_csv(CSV_PATH, dtype={"commune_code": str})


@lru_cache(maxsize=1)
def resolve_parcel_communes() -> dict[str, list[dict[str, Any]]]:
    """Preset parcel -> list of HCP communes (documented spatial association)."""
    mapping = json.loads(MAPPING_PATH.read_text(encoding="utf-8"))
    return {k: v["communes"] for k, v in mapping["parcels"].items()}


def get_hcp_commune_indicators(commune_code: str, year: int | None = None) -> dict[str, Any] | None:
    """HCP indicators for one commune; both years when year is None."""
    df = load_hcp_dataset()
    hit = df[(df["commune_code"] == str(commune_code)) & (df["level"] == "commune")]
    if year is not None:
        hit = hit[hit["year"] == year]
    if hit.empty:
        return None
    rows = {int(r["year"]): r.to_dict() for _, r in hit.iterrows()}
    out: dict[str, Any] = {"commune_code": str(commune_code), "years": rows}
    metrics = {}
    r24, r14 = rows.get(2024), rows.get(2014)
    for key, label in METRICS:
        v24 = r24.get(key) if r24 else None
        v14 = r14.get(key) if r14 else None
        ok24 = v24 is not None and pd.notna(v24)
        ok14 = v14 is not None and pd.notna(v14)
        metrics[key] = {
            "label": label,
            "value_2024": round(float(v24), 4) if ok24 else None,
            "value_2014": round(float(v14), 4) if ok14 else None,
            "delta_2014_2024": round(float(v24) - float(v14), 4) if ok24 and ok14 else None,
        }
    out["metrics"] = metrics
    return out


def get_parcel_context(preset_id: str) -> dict[str, Any] | None:
    """Full HCP context for one preset parcel: every overlapped commune, separately."""
    communes = resolve_parcel_communes().get(preset_id)
    if not communes:
        return None
    enriched = []
    for c in communes:
        ind = get_hcp_commune_indicators(c["commune_code"])
        if ind is not None:
            enriched.append({**c, "metrics": ind["metrics"]})
    if not enriched:
        return None
    return {
        "preset_id": preset_id,
        "communes": enriched,
        "source": HCP_SOURCE,
        "integration_status": "IMPLEMENTED — COMMUNE-LEVEL INTEGRATION",
        "caveat": ("Indicateurs communaux officiels HCP ; ils décrivent le contexte "
                   "socio-territorial des communes associées à la parcelle indicative, "
                   "jamais la pauvreté par pixel ou par zone forestière."),
    }


def all_parcels_context() -> dict[str, dict[str, Any]]:
    return {pid: ctx for pid in resolve_parcel_communes() if (ctx := get_parcel_context(pid))}


# ---------------------------------------------------------------------------
# Dynamic spatial join: any drawn/loaded parcel -> overlapping HCP communes
# ---------------------------------------------------------------------------
BOUNDARIES_PATH = HERE / "data" / "hcp" / "processed" / "osm_communes_study_zone.geojson"
PROVENANCE_PATH = HERE / "data" / "hcp" / "osm_boundaries_provenance.json"

MIN_OVERLAP_PCT = 1.0  # ignore slivers below 1% of the parcel area


@lru_cache(maxsize=1)
def load_commune_boundaries() -> list[dict[str, Any]]:
    """OSM commune polygons covering the study zone (see osm_boundaries_provenance.json)."""
    from shapely.geometry import shape

    fc = json.loads(BOUNDARIES_PATH.read_text(encoding="utf-8"))
    out = []
    for f in fc["features"]:
        geom = shape(f["geometry"])
        if not geom.is_valid:
            geom = geom.buffer(0)
        out.append({
            "commune_code": f["properties"]["commune_code"],
            "commune_name": f["properties"]["commune_name"],
            "geometry": geom,
        })
    return out


def boundary_coverage() -> dict[str, int]:
    """How many study-zone HCP communes have an OSM boundary (documented coverage)."""
    report = json.loads(PROVENANCE_PATH.read_text(encoding="utf-8"))
    return {"matched": len(report["matched"]), "unmatched": len(report["unmatched"])}


def join_parcel_to_communes(geometry: dict[str, Any]) -> list[dict[str, Any]]:
    """Real spatial join of an arbitrary parcel polygon against OSM commune boundaries.

    Returns one entry per overlapped commune (>= MIN_OVERLAP_PCT of the parcel
    area), sorted by descending overlap. Never averaged; each commune separate.
    """
    from shapely.geometry import shape

    parcel = shape(geometry)
    if not parcel.is_valid:
        parcel = parcel.buffer(0)
    area = parcel.area
    if area <= 0:
        return []
    centroid = parcel.representative_point()
    rows = []
    for comm in load_commune_boundaries():
        geom = comm["geometry"]
        if not geom.bounds[0] <= parcel.bounds[2] or not geom.bounds[2] >= parcel.bounds[0]:
            continue
        if not (geom.bounds[1] <= parcel.bounds[3] and geom.bounds[3] >= parcel.bounds[1]):
            continue
        if not geom.intersects(parcel):
            continue
        share = geom.intersection(parcel).area / area * 100.0
        if share < MIN_OVERLAP_PCT:
            continue
        rows.append({
            "commune_code": comm["commune_code"],
            "commune_name": comm["commune_name"],
            "overlap_pct": round(share, 1),
            "centroid_inside": bool(geom.covers(centroid)),
        })
    rows.sort(key=lambda r: r["overlap_pct"], reverse=True)
    return rows


def get_parcel_context_dynamic(geometry: dict[str, Any]) -> dict[str, Any]:
    """HCP context for ANY parcel geometry (drawn or preset), dynamic spatial join.

    Honesty rules: commune-level official statistics only; every overlapped
    commune reported separately; uncovered area (outside available OSM
    boundaries) stated explicitly; an overlapped commune without an HCP row
    would be reported as such (boundaries are fetched per HCP commune, so a
    match always has a row).
    """
    communes = join_parcel_to_communes(geometry)
    covered = round(sum(c["overlap_pct"] for c in communes), 1)
    enriched = []
    for c in communes:
        ind = get_hcp_commune_indicators(c["commune_code"])
        enriched.append({**c, "indicators": ind, "hcp_row_available": ind is not None})
    cov = boundary_coverage()
    return {
        "mode": "dynamic_spatial_join",
        "label": HCP_SOURCE["label"],
        "source": HCP_SOURCE,
        "communes": enriched,
        "covered_pct": min(covered, 100.0),
        "uncovered_pct": max(0.0, round(100.0 - covered, 1)),
        "boundary_coverage": cov,
        "notes": [
            "Jointure spatiale dynamique : parcelle x limites communales OpenStreetMap (ODbL), "
            "recouvrement surfacique reel; chaque commune est affichee separement, jamais moyennee.",
            f"Couverture des limites OSM : {cov['matched']} communes de la zone avec limite "
            f"disponible, {cov['unmatched']} sans limite OSM (lacune OpenStreetMap documentee).",
        ],
    }
