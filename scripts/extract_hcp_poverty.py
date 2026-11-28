#!/usr/bin/env python3
"""Extract HCP multidimensional poverty data (official XLS) into a clean CSV.

Source (official, Haut-Commissariat au Plan, Direction régionale TTA):
  "Cartographie de la pauvreté multidimensionnelle : paysage territorial et
  dynamique" — Mai 2025.
  Page: https://www.hcp.ma/region-tanger/Cartographie-de-la-pauvrete-multidimensionnelle-paysage-territorial-et-dynamique-Mai-2025_a713.html
  XLS:  https://www.hcp.ma/region-tanger/attachment/2748121/
  ("BASE DE DONNEES DE LA CARTOGRAPHIE DE LA PAUVRETE MULTIDIMENSIONNELLE",
  unit: communes, reference years 2014 and 2024, RGPH-based.)
  SHA-256 of the downloaded XLS is recorded in data/hcp/README.md.

Reproducible: the downloaded XLS lives at
  data/hcp/raw/hcp_cartographie_pauvrete_multidimensionnelle_mai2025.xls
Run:
    python scripts/extract_hcp_poverty.py

Requires: xlrd (extraction only; the app reads the CSV with pandas).
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
RAW = HERE / "data" / "hcp" / "raw"
OUT = HERE / "data" / "hcp" / "processed" / "hcp_communes_2014_2024.csv"

COLUMNS = [
    "commune_code", "commune_name", "level", "year",
    "mpi", "poverty_rate_pct", "intensity_pct", "vulnerability_rate_pct",
    "health_contribution", "education_contribution", "living_conditions_contribution",
]

KEEP_LEVELS = {"commune", "province", "cercle"}


def main() -> None:
    import xlrd  # extraction-only dependency

    raw_files = sorted(RAW.glob("*.xls"))
    if not raw_files:
        sys.exit(f"no .xls found in {RAW} — download it from the URL in this file's docstring")
    book = xlrd.open_workbook(str(raw_files[0]))
    sheet = book.sheet_by_name("Ensemble")

    rows = []
    for r in range(6, sheet.nrows):
        level = str(sheet.cell_value(r, 2)).strip().lower()
        if level not in KEEP_LEVELS:
            continue
        year = sheet.cell_value(r, 3)
        if year not in (2014.0, 2024.0):
            continue
        code = sheet.cell_value(r, 1)

        def num(c):
            v = sheet.cell_value(r, c)
            return round(v, 6) if isinstance(v, float) else ""

        rows.append([
            str(int(code)) if code else "",
            str(sheet.cell_value(r, 0)).strip(),
            level,
            int(year),
            num(4),   # mpi
            num(5),   # poverty_rate_pct
            num(6),   # intensity_pct (A)
            num(7),   # vulnerability_rate_pct
            num(28),  # health contribution to MPI
            num(29),  # education contribution to MPI
            num(30),  # living conditions contribution to MPI
        ])

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(COLUMNS)
        w.writerows(rows)
    print(f"wrote {OUT} ({len(rows)} rows) from {raw_files[0].name}")


if __name__ == "__main__":
    main()
