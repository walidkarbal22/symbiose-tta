"""Fetch OSM commune boundaries (admin_level=8) for the Rif/TTA study zone via Nominatim.

Reproducible source for data/hcp/processed/osm_communes_study_zone.geojson.
Source: OpenStreetMap via Nominatim (polygon_geojson), queried with a bounded
viewbox of the study zone (lon -5.8..-4.5, lat 34.7..35.5). One request per
HCP commune of the provinces overlapping the study zone, 1.1 s between
requests (Nominatim usage policy). OSM boundaries are community data (ODbL),
not official HCP administrative limits; they only associate a parcel with its
HCP commune(s).
"""
from __future__ import annotations

import json
import re
import sys
import time
import unicodedata
from pathlib import Path

import pandas as pd
import requests

HERE = Path(__file__).resolve().parent.parent
CSV_PATH = HERE / "data" / "hcp" / "processed" / "hcp_communes_2014_2024.csv"
OUT_GEOJSON = HERE / "data" / "hcp" / "processed" / "osm_communes_study_zone.geojson"
OUT_REPORT = HERE / "data" / "hcp" / "osm_boundaries_provenance.json"

ZONE_PROVINCE_CODES = {"1151", "1227", "1331", "1405", "1511", "1571", "1573", "3531"}
VIEWBOX = "-5.8,35.5,-4.5,34.7"  # left,top,right,bottom (lon/lat)
NOMINATIM = "https://nominatim.openstreetmap.org/search"
HEADERS = {"User-Agent": "symbiose-tta-datathon-hcp-join/1.0 (educational)"}


def short_name(commune_name: str) -> str:
    name = re.sub(r"^Commune\s+(de|d'|du)\s+", "", commune_name, flags=re.IGNORECASE)
    name = re.sub(r"\s*\((?:CA|MU|MN|AR)\)\s*$", "", name)
    return name.strip()


def norm(text: str) -> str:
    text = unicodedata.normalize("NFKD", text)
    return "".join(c for c in text if not unicodedata.combining(c)).lower().strip()


def main() -> int:
    df = pd.read_csv(CSV_PATH, dtype={"commune_code": str})
    communes = (
        df[df["level"] == "commune"][["commune_code", "commune_name"]]
        .drop_duplicates()
        .sort_values("commune_code")
    )
    targets = [r for _, r in communes.iterrows() if r["commune_code"][:4] in ZONE_PROVINCE_CODES]
    print(f"{len(targets)} communes in study-zone provinces", flush=True)

    PARTIAL = HERE / "data" / "hcp" / "processed" / "_osm_partial.json"
    done_codes: set[str] = set()
    features: list[dict] = []
    prior_unmatched: list[dict] = []
    if PARTIAL.exists():
        saved = json.loads(PARTIAL.read_text(encoding="utf-8"))
        features = saved.get("features", [])
        prior_unmatched = saved.get("unmatched", [])
        done_codes = {f["properties"]["commune_code"] for f in features} | {u["commune_code"] for u in prior_unmatched}
        print(f"resuming: {len(done_codes)} already fetched", flush=True)
    features, report = features, {"queried_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                            "pass": 1,
                            "source": "OpenStreetMap via Nominatim (polygon_geojson), bounded viewbox "
                                      "lon -5.8..-4.5, lat 34.7..35.5; 1 req / 1.1 s per usage policy",
                            "license": "ODbL - OpenStreetMap contributors (community boundaries, "
                                       "not official HCP administrative limits)",
                            "matched": [], "unmatched": prior_unmatched}
    for i, row in enumerate(targets):
        code, full = row["commune_code"], row["commune_name"]
        if code in done_codes:
            continue
        q = short_name(full)
        try:
            resp = requests.get(NOMINATIM, headers=HEADERS, timeout=30, params={
                "q": f"{q}, Maroc", "format": "jsonv2", "polygon_geojson": 1,
                "limit": 1, "viewbox": VIEWBOX, "bounded": 1,
            })
            results = resp.json()
        except Exception as exc:  # noqa: BLE001
            results = []
            print(f"  ! {full}: request error {exc}", flush=True)
        if results:
            r0 = results[0]
            geom = r0.get("geojson")
            if geom and geom.get("type") in {"Polygon", "MultiPolygon"}:
                features.append({"type": "Feature",
                                 "properties": {"commune_code": code, "commune_name": full,
                                                "osm_id": r0.get("osm_id"), "osm_type": r0.get("osm_type"),
                                                "osm_display_name": r0.get("display_name")},
                                 "geometry": geom})
                report["matched"].append({"commune_code": code, "commune_name": full,
                                          "osm_id": r0.get("osm_id"),
                                          "osm_display_name": r0.get("display_name"),
                                          "query_name": q})
            else:
                report["unmatched"].append({"commune_code": code, "commune_name": full,
                                            "reason": "no polygon geometry"})
        else:
            report["unmatched"].append({"commune_code": code, "commune_name": full,
                                        "reason": "no result in bounded viewbox"})
        if (i + 1) % 10 == 0:
            print(f"  {i+1}/{len(targets)} ({len(features)} matched)", flush=True)
        PARTIAL.write_text(json.dumps({"features": features, "unmatched": report["unmatched"]}, ensure_ascii=False), encoding="utf-8")
        time.sleep(1.1)
    if PARTIAL.exists():
        PARTIAL.unlink()

    fc = {"type": "FeatureCollection", "features": features}
    OUT_GEOJSON.write_text(json.dumps(fc, ensure_ascii=False), encoding="utf-8")
    OUT_REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"DONE: {len(features)} matched, {len(report['unmatched'])} unmatched", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
