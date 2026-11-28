"""Smart Reforestation Simulator — SYMBIOSE-TTA 2.0 (module 4).

Decision support: ranks 300 m cells of an analysed parcel by theoretical
restoration potential, then evaluates the additional sequestration with the
existing (theoretical, documented) restoration scenario engine. It suggests
WHERE restoration effort would have the most effect; it does not decide, and
every figure stays labelled as theoretical.
"""
from __future__ import annotations

from typing import Any

from economic_scenarios import calculate_restoration

REFORESTATION_DISCLAIMER = (
    "Simulation d'aide à la décision : zones classées par potentiel théorique à partir des "
    "pixels 300 m du modèle et des classes NDVI. Ce n'est ni un plan d'aménagement validé, "
    "ni un engagement de séquestration ; toute valorisation exige méthodologie, "
    "additionnalité, permanence et vérification indépendantes."
)

# Nominal area of one valid 300 m cell, as documented in change_detection.py.
CELL_AREA_HA = 9.0


def identify_priority_zones(carbon: dict[str, Any],
                            monitor: dict[str, Any] | None = None,
                            *, max_zones: int = 5) -> dict[str, Any]:
    """Rank cells by theoretical restoration potential.

    Priority score rewards low current carbon density (room to grow) and
    degraded vegetation (NDVI class 'degraded'), so effort goes where the gap
    between current and reference density is largest.
    """
    pixels = (carbon or {}).get("pixels") or []
    densities = [p.get("predicted_carbon_t_ha") for p in pixels
                 if p.get("predicted_carbon_t_ha") is not None]
    if not densities:
        return {"available": False, "reason": "Aucun pixel carbone fourni.",
                "disclaimer": REFORESTATION_DISCLAIMER}

    reference = max(densities)  # best observed density inside the parcel
    degraded_cells: set[tuple[float, float]] = set()
    if monitor:
        for mp in monitor.get("pixels") or []:
            if mp.get("class") == "degraded":
                degraded_cells.add((round(mp.get("lat", 0), 6), round(mp.get("lon", 0), 6)))

    zones: list[dict[str, Any]] = []
    for p in pixels:
        d = p.get("predicted_carbon_t_ha")
        if d is None:
            continue
        gap = reference - d
        if gap <= 0:
            continue
        is_degraded = (round(p.get("lat", 0), 6), round(p.get("lon", 0), 6)) in degraded_cells
        score = gap * (1.5 if is_degraded else 1.0)
        zones.append({
            "lat": p.get("lat"), "lon": p.get("lon"),
            "current_density_t_c_ha": round(d, 2),
            "density_gap_t_c_ha": round(gap, 2),
            "ndvi_degraded": is_degraded,
            "priority_score": round(score, 3),
            "cell_area_ha": CELL_AREA_HA,
        })

    zones.sort(key=lambda z: z["priority_score"], reverse=True)
    zones = zones[:max(1, int(max_zones))]
    return {
        "available": bool(zones),
        "reference_density_t_c_ha": round(reference, 2),
        "reference_note": "Référence = densité maximale observée dans la parcelle (interne, indicative).",
        "zones": zones,
        "disclaimer": REFORESTATION_DISCLAIMER,
    }


def simulate_reforestation(carbon: dict[str, Any],
                           monitor: dict[str, Any] | None = None,
                           *, max_zones: int = 5,
                           duration_years: float = 20.0,
                           survival_rate: float = 0.7,
                           sequestration_rate_t_c_ha_year: float = 1.0,
                           baseline_rate_t_c_ha_year: float = 0.0,
                           setup_cost_mad_ha: float = 0.0,
                           maintenance_cost_mad_ha_year: float = 0.0,
                           fixed_cost_mad: float = 0.0) -> dict[str, Any]:
    """Priority zones + theoretical restoration scenario over their total area."""
    zones_result = identify_priority_zones(carbon, monitor, max_zones=max_zones)
    if not zones_result.get("available"):
        return {**zones_result, "scenario": None}
    area_ha = sum(z["cell_area_ha"] for z in zones_result["zones"])
    scenario = calculate_restoration(
        area_ha=area_ha,
        duration_years=duration_years,
        project_rate_tC_ha_yr=sequestration_rate_t_c_ha_year,
        baseline_rate_tC_ha_yr=baseline_rate_t_c_ha_year,
        survival_rate=survival_rate,
        setup_cost_mad_ha=setup_cost_mad_ha,
        maintenance_cost_mad_ha_yr=maintenance_cost_mad_ha_year,
        fixed_cost_mad=fixed_cost_mad,
    )
    return {**zones_result, "total_priority_area_ha": area_ha, "scenario": scenario}
