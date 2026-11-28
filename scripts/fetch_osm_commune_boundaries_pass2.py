"""Pass 2: retry unmatched HCP communes with unbounded Nominatim search.

The bounded viewbox excluded communes whose seat lies outside the study bbox
even though their polygon overlaps it (e.g. coastal M'diq at 35.68N). Pass 2
searches unbounded and validates each candidate: polygon geometry, display
name tied to the TTA region / a study-zone province, and polygon intersecting
the study bbox. Results are merged into the pass-1 GeoJSON and report.
"""
from __future__ import annotations

import json
import re
import sys
import time
import unicodedata
from pathlib import Path

import requests
from shapely.geometry import box, shape

HERE = Path(__file__).resolve().parent.parent
GEOJSON = HERE / "data" / "hcp" / "processed" / "osm_communes_study_zone.geojson"
REPORT = HERE / "data" / "hcp" / "osm_boundaries_provenance.json"
STUDY_BBOX = box(-5.8, 34.7, -4.5, 35.5)
NOMINATIM = "https://nominatim.openstreetmap.org/search"
HEADERS = {"User-Agent": "symbiose-tta-datathon-hcp-join/1.0 (educational)"}
ZONE_HINTS = ("tanger", "tétouan", "tetouan", "chefchaouen", "ouezzane", "fahs",
              "anjra", "m'diq", "mdiq", "fnideq", "larache", "taounate", "assilah")


def norm(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.lower())
    return "".join(c for c in text if not unicodedata.combining(c))


def short_name(commune_name: str) -> str:
    name = re.sub(r"^(Commune|Arrondissement)\s+(de|d'|du)\s+", "", commune_name, flags=re.IGNORECASE)
    name = re.sub(r"\s*\((?:CA|MU|MN|AR)\)\s*$", "", name)
    return name.strip()


def main() -> int:
    fc = json.loads(GEOJSON.read_text(encoding="utf-8"))
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    unmatched = report["unmatched"]
    PARTIAL = HERE / "data" / "hcp" / "processed" / "_osm_partial2.json"
    done: set[str] = set()
    still = []
    if PARTIAL.exists():
        saved = json.loads(PARTIAL.read_text(encoding="utf-8"))
        done = set(saved.get("done", []))
        fc["features"] = saved.get("features", fc["features"])
        still = saved.get("still", [])
        print(f"resuming pass 2: {len(done)} already retried", flush=True)
    print(f"pass 2: {len(unmatched)} communes to retry", flush=True)
    for i, u in enumerate(unmatched):
        code, full = u["commune_code"], u["commune_name"]
        if code in done:
            continue
        done.add(code)
        q = short_name(full)
        found = None
        try:
            resp = requests.get(NOMINATIM, headers=HEADERS, timeout=30, params={
                "q": f"{q}, Maroc", "format": "jsonv2", "polygon_geojson": 1, "limit": 3})
            cands = resp.json()
        except Exception as exc:  # noqa: BLE001
            cands = []
            print(f"  ! {full}: {exc}", flush=True)
        for r0 in cands:
            geom = r0.get("geojson")
            disp = norm(r0.get("display_name") or "")
            if not geom or geom.get("type") not in {"Polygon", "MultiPolygon"}:
                continue
            if not any(h in disp for h in ZONE_HINTS):
                continue
            try:
                if not shape(geom).intersects(STUDY_BBOX):
                    continue
            except Exception:  # noqa: BLE001
                continue
            found = r0
            break
        if found:
            fc["features"].append({"type": "Feature",
                                   "properties": {"commune_code": code, "commune_name": full,
                                                  "osm_id": found.get("osm_id"),
                                                  "osm_type": found.get("osm_type"),
                                                  "osm_display_name": found.get("display_name")},
                                   "geometry": found["geojson"]})
            report["matched"].append({"commune_code": code, "commune_name": full,
                                      "osm_id": found.get("osm_id"),
                                      "osm_display_name": found.get("display_name"),
                                      "query_name": q, "pass": 2})
        else:
            still.append(u)
        if (i + 1) % 15 == 0:
            print(f"  {i+1}/{len(unmatched)} ({len(fc['features'])} total matched)", flush=True)
            PARTIAL.write_text(json.dumps({"done": sorted(done), "features": fc["features"],
                                           "still": still}, ensure_ascii=False), encoding="utf-8")
        time.sleep(1.1)
    if PARTIAL.exists():
        PARTIAL.unlink()

    report["unmatched"] = still
    report["matched"] = [{"commune_code": f["properties"]["commune_code"],
                          "commune_name": f["properties"]["commune_name"],
                          "osm_id": f["properties"].get("osm_id"),
                          "osm_display_name": f["properties"].get("osm_display_name")}
                         for f in fc["features"]]
    report["pass"] = 2
    report["pass2_note"] = ("Unbounded Nominatim search; accepted only candidates whose display "
                            "name ties them to the TTA region / a study-zone province and whose "
                            "polygon intersects the study bbox.")
    GEOJSON.write_text(json.dumps(fc, ensure_ascii=False), encoding="utf-8")
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"DONE pass2: total {len(fc['features'])} matched, {len(still)} still unmatched", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
