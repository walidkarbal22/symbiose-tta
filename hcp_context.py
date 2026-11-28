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
