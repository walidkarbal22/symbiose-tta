"""HCP integration regression tests (no network, no GEE).

Checks the integrity of the extracted official HCP table, the documented
parcel -> commune mapping, and the coherence identity MPI ~= H x A.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

CSV_PATH = HERE / "data" / "hcp" / "processed" / "hcp_communes_2014_2024.csv"
RAW_XLS = HERE / "data" / "hcp" / "raw" / "hcp_cartographie_pauvrete_multidimensionnelle_mai2025.xls"
MAPPING_PATH = HERE / "data" / "hcp" / "commune_mapping.json"
EXPECTED_SHA256 = "25f99b881e4ba3a74f7b54e853916c27c023f6ce5229e36e5b60c004fb960311"


def _df() -> pd.DataFrame:
    return pd.read_csv(CSV_PATH, dtype={"commune_code": str})


def test_raw_file_sha256():
    digest = hashlib.sha256(RAW_XLS.read_bytes()).hexdigest()
    assert digest == EXPECTED_SHA256, "the raw HCP workbook changed — re-document provenance"


def test_codes_and_years_unique():
    df = _df()
    key = df[["commune_code", "level", "year"]]
    assert not key.duplicated().any(), "duplicate (commune_code, level, year) rows"


def test_value_ranges():
    df = _df()
    assert df["mpi"].dropna().between(0, 1).all(), "MPI must be in [0, 1]"
    for col in ("poverty_rate_pct", "intensity_pct", "vulnerability_rate_pct"):
        assert df[col].dropna().between(0, 100).all(), f"{col} must be a percentage"


def test_mpi_equals_h_times_a():
    df = _df().dropna(subset=["mpi", "poverty_rate_pct", "intensity_pct"])
    est = (df["poverty_rate_pct"] / 100.0) * (df["intensity_pct"] / 100.0)
    assert (df["mpi"] - est).abs().max() < 0.002, "MPI should equal H x A (fractions)"


def test_mapping_communes_exist_with_both_years():
    mapping = json.loads(MAPPING_PATH.read_text(encoding="utf-8"))
    df = _df()
    for parcel, info in mapping["parcels"].items():
        communes = info["communes"]
        assert communes, f"{parcel}: no commune mapped"
        total = sum(c["overlap_pct"] for c in communes)
        assert 99.0 <= total <= 101.0, f"{parcel}: overlaps sum to {total}"
        for c in communes:
            rows = df[(df["commune_code"] == c["commune_code"]) & (df["level"] == "commune")]
            assert set(rows["year"]) == {2014, 2024}, f"{c['commune_name']}: missing a reference year"


def test_parcel_context_complete():
    from hcp_context import all_parcels_context
    ctx = all_parcels_context()
    assert set(ctx) == {"talassemtane", "bab_berred", "derdara"}
    for parcel, c in ctx.items():
        assert c["source"]["label"] == "STATISTIQUE OFFICIELLE HCP"
        for commune in c["communes"]:
            m = commune["metrics"]["poverty_rate_pct"]
            assert m["value_2024"] is not None and m["value_2014"] is not None
            assert m["delta_2014_2024"] is not None


def test_dynamic_join_reproduces_preset_mapping():
    """Dynamic join on the preset rectangles matches the documented mapping."""
    from demo_support import PRESETS
    from hcp_context import get_parcel_context_dynamic
    expected = {
        "talassemtane": {"Commune de Talambote": 62.3, "Commune de Bab Taza": 37.7},
        "bab_berred": {"Commune de Bab Berred": 100.0},
        "derdara": {"Commune de Derdara": 50.3, "Commune de Bab Taza": 49.7},
    }
    for pid, exp in expected.items():
        ctx = get_parcel_context_dynamic(PRESETS[pid]["geometry"])
        got = {c["commune_name"]: c["overlap_pct"] for c in ctx["communes"]}
        assert set(got) == set(exp), f"{pid}: {got}"
        for name, pct in exp.items():
            assert abs(got[name] - pct) <= 1.0, f"{pid}/{name}: {got[name]} vs {pct}"
        assert ctx["uncovered_pct"] <= 1.0


def test_dynamic_join_every_commune_has_hcp_row():
    from demo_support import PRESETS
    from hcp_context import get_parcel_context_dynamic
    ctx = get_parcel_context_dynamic(PRESETS["talassemtane"]["geometry"])
    for c in ctx["communes"]:
        assert c["hcp_row_available"] is True
        assert c["indicators"]["metrics"]["poverty_rate_pct"]["value_2024"] is not None


def test_dynamic_join_uncovered_area_is_explicit():
    """A parcel outside all available boundaries yields zero communes + 100% uncovered, never a guess."""
    from hcp_context import get_parcel_context_dynamic
    far = {"type": "Polygon", "coordinates": [[[-4.0, 34.0], [-3.99, 34.0],
                                               [-3.99, 34.01], [-4.0, 34.01], [-4.0, 34.0]]]}
    ctx = get_parcel_context_dynamic(far)
    assert ctx["communes"] == []
    assert ctx["uncovered_pct"] == 100.0


def test_dynamic_join_no_implausible_region_polygon():
    """No boundary polygon may be region-sized (the Tétouan-region regression)."""
    from hcp_context import load_commune_boundaries
    for c in load_commune_boundaries():
        km2 = c["geometry"].area * 111 * 95
        assert km2 <= 1500, f"{c['commune_name']}: {km2:.0f} km2 implausible for a commune"
