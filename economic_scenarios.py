"""Theoretical economic scenarios for SYMBIOSE-TTA (restoration, conservation, agroforestry).

Every result is a THEORETICAL simulation tied to user-supplied assumptions:
additional sequestration is not a certified carbon credit, avoided loss is not a
removal, and no monetary value of carbon is claimed. Cost figures are in MAD and
come from the caller (a devis, a study, or an illustrative hypothesis); the
registry records each parameter's unit, source and assumption type.
"""
from __future__ import annotations

import math
from typing import Any

CO2_FACTOR = 44.0 / 12.0

DISCLAIMER = (
    "Simulation théorique non certifiée : ni crédit carbone, ni engagement de résultat. "
    "Toute valorisation carbone nécessite une méthodologie applicable, un scénario de "
    "référence, une démonstration de l'additionnalité, une gestion des risques de "
    "permanence et de fuite, et une validation/vérification indépendantes."
)

SCENARIO_TYPES = ("restoration", "conservation", "agroforestry")

# Parameter registry: every economic input carries unit, source and assumption type.
PARAMETER_REGISTRY: dict[str, dict[str, Any]] = {
    "area_ha": {"unit": "ha", "source": "parcelle analysée ou saisie", "assumption_type": "measured"},
    "duration_years": {"unit": "années", "source": "conception du projet", "assumption_type": "user_input"},
    "project_rate_tC_ha_yr": {"unit": "t C/ha/an", "source": "étude / mesures", "assumption_type": "literature"},
    "baseline_rate_tC_ha_yr": {"unit": "t C/ha/an", "source": "scénario de référence", "assumption_type": "literature"},
    "baseline_loss_tC_ha_yr": {"unit": "t C/ha/an", "source": "scénario de référence", "assumption_type": "literature"},
    "project_loss_tC_ha_yr": {"unit": "t C/ha/an", "source": "étude / mesures", "assumption_type": "literature"},
    "survival_rate": {"unit": "fraction 0-1", "source": "données de terrain", "assumption_type": "measured"},
    "tree_density_per_ha": {"unit": "arbres/ha", "source": "conception du projet", "assumption_type": "user_input"},
    "setup_cost_mad_ha": {"unit": "MAD/ha", "source": "devis / étude", "assumption_type": "user_input"},
    "maintenance_cost_mad_ha_yr": {"unit": "MAD/ha/an", "source": "coopérative", "assumption_type": "user_input"},
    "fixed_cost_mad": {"unit": "MAD", "source": "devis / étude", "assumption_type": "user_input"},
}

# Sensitivity multipliers for the Low / Base / High levels (documented heuristic).
SENSITIVITY = {
    "conservative": {"rate": 0.75, "cost": 1.20},
    "central": {"rate": 1.00, "cost": 1.00},
    "optimistic": {"rate": 1.25, "cost": 0.85},
}


def _validate_common(area_ha: float, duration_years: float) -> None:
    if not (math.isfinite(area_ha) and 0 < area_ha <= 1_000_000):
        raise ValueError("area_ha doit être un nombre fini entre 0 et 1 000 000 ha.")
    if not (math.isfinite(duration_years) and 0 < duration_years <= 100):
        raise ValueError("duration_years doit être un nombre fini entre 0 et 100 ans.")


def _validate_rate(name: str, value: float, *, allow_negative: bool = False) -> None:
    if not math.isfinite(value):
        raise ValueError(f"{name} doit être fini (unité t C/ha/an).")
    if not allow_negative and value < 0:
        raise ValueError(f"{name} ne peut pas être négatif.")


def _costs(area_ha: float, duration_years: float, setup_cost_mad_ha: float,
           maintenance_cost_mad_ha_yr: float, fixed_cost_mad: float,
           cost_multiplier: float = 1.0) -> dict[str, float]:
    for name, value in (("setup_cost_mad_ha", setup_cost_mad_ha),
                        ("maintenance_cost_mad_ha_yr", maintenance_cost_mad_ha_yr),
                        ("fixed_cost_mad", fixed_cost_mad)):
        if not (math.isfinite(value) and value >= 0):
            raise ValueError(f"{name} doit être un montant fini >= 0 (MAD).")
    setup = area_ha * setup_cost_mad_ha
    maintenance = area_ha * duration_years * maintenance_cost_mad_ha_yr
    total = (setup + maintenance + fixed_cost_mad) * cost_multiplier
    return {
        "setup_cost_mad": round(setup * cost_multiplier, 2),
        "maintenance_cost_mad": round(maintenance * cost_multiplier, 2),
        "fixed_cost_mad": round(fixed_cost_mad * cost_multiplier, 2),
        "total_cost_mad": round(total, 2),
    }


def _cost_efficiency(total_cost_mad: float, co2e_additional: float) -> float | None:
    """MAD per additional tCO2e; not computed when the additional amount is zero or negative."""
    if co2e_additional <= 0:
        return None
    return round(total_cost_mad / co2e_additional, 2)


def _result(scenario_type: str, variant: str, area_ha: float, duration_years: float,
            impact_t_c: float, impact_kind: str, costs: dict[str, float],
            assumptions: dict[str, Any]) -> dict[str, Any]:
    co2e = round(impact_t_c * CO2_FACTOR, 4)
    return {
        "scenario_type": scenario_type,
        "variant": variant,
        "theoretical": True,
        "disclaimer": DISCLAIMER,
        "area_ha": area_ha,
        "duration_years": duration_years,
        "impact_kind": impact_kind,
        "impact_t_c": round(impact_t_c, 4),
        "impact_t_co2e": co2e,
        **costs,
        "cost_efficiency_mad_per_tco2e": _cost_efficiency(costs["total_cost_mad"], co2e),
        "assumptions": assumptions,
    }


def calculate_restoration(
    area_ha: float,
    duration_years: float,
    project_rate_tC_ha_yr: float,
    baseline_rate_tC_ha_yr: float,
    survival_rate: float = 1.0,
    setup_cost_mad_ha: float = 0.0,
    maintenance_cost_mad_ha_yr: float = 0.0,
    fixed_cost_mad: float = 0.0,
    variant: str = "central",
    assumptions_source: str = "Hypothèse de simulation",
) -> dict[str, Any]:
    """Additional sequestration: max(0, A x T x (r_project - r_baseline)), survival-adjusted."""
    _validate_common(area_ha, duration_years)
    _validate_rate("project_rate_tC_ha_yr", project_rate_tC_ha_yr)
    _validate_rate("baseline_rate_tC_ha_yr", baseline_rate_tC_ha_yr)
    if not (math.isfinite(survival_rate) and 0 < survival_rate <= 1):
        raise ValueError("survival_rate doit être une fraction dans ]0, 1].")
    mult = SENSITIVITY.get(variant, SENSITIVITY["central"])
    effective_rate = project_rate_tC_ha_yr * survival_rate * mult["rate"]
    additional = max(0.0, area_ha * duration_years * (effective_rate - baseline_rate_tC_ha_yr))
    costs = _costs(area_ha, duration_years, setup_cost_mad_ha,
                   maintenance_cost_mad_ha_yr, fixed_cost_mad, mult["cost"])
    return _result(
        "restoration", variant, area_ha, duration_years, additional,
        "sequestration_additionnelle_theorique", costs,
        {"project_rate_tC_ha_yr": project_rate_tC_ha_yr,
         "baseline_rate_tC_ha_yr": baseline_rate_tC_ha_yr,
         "survival_rate": survival_rate,
         "sensitivity_multipliers": mult,
         "source": assumptions_source,
         "note": "Séquestration additionnelle théorique, pas des credits vendables."},
    )


def calculate_conservation(
    area_ha: float,
    duration_years: float,
    baseline_loss_tC_ha_yr: float,
    project_loss_tC_ha_yr: float,
    setup_cost_mad_ha: float = 0.0,
    maintenance_cost_mad_ha_yr: float = 0.0,
    fixed_cost_mad: float = 0.0,
    variant: str = "central",
    assumptions_source: str = "Hypothèse de simulation",
) -> dict[str, Any]:
    """Avoided loss: max(0, A x T x (L_baseline - L_project)). NOT a removal."""
    _validate_common(area_ha, duration_years)
    _validate_rate("baseline_loss_tC_ha_yr", baseline_loss_tC_ha_yr)
    _validate_rate("project_loss_tC_ha_yr", project_loss_tC_ha_yr)
    mult = SENSITIVITY.get(variant, SENSITIVITY["central"])
    avoided = max(0.0, area_ha * duration_years
                  * (baseline_loss_tC_ha_yr * mult["rate"] - project_loss_tC_ha_yr))
    costs = _costs(area_ha, duration_years, setup_cost_mad_ha,
                   maintenance_cost_mad_ha_yr, fixed_cost_mad, mult["cost"])
    return _result(
        "conservation", variant, area_ha, duration_years, avoided,
        "emissions_potentiellement_evitees", costs,
        {"baseline_loss_tC_ha_yr": baseline_loss_tC_ha_yr,
         "project_loss_tC_ha_yr": project_loss_tC_ha_yr,
         "sensitivity_multipliers": mult,
         "source": assumptions_source,
         "note": "Perte évitée théorique : à ne pas confondre avec un removal de carbone."},
    )


def calculate_agroforestry(
    area_ha: float,
    duration_years: float,
    accumulation_rate_tC_ha_yr: float,
    baseline_rate_tC_ha_yr: float = 0.0,
    tree_density_per_ha: float | None = None,
    setup_cost_mad_ha: float = 0.0,
    maintenance_cost_mad_ha_yr: float = 0.0,
    fixed_cost_mad: float = 0.0,
    variant: str = "central",
    assumptions_source: str = "Hypothèse de simulation",
) -> dict[str, Any]:
    """Stock difference between agroforestry and baseline at year T (aboveground only)."""
    _validate_common(area_ha, duration_years)
    _validate_rate("accumulation_rate_tC_ha_yr", accumulation_rate_tC_ha_yr)
    _validate_rate("baseline_rate_tC_ha_yr", baseline_rate_tC_ha_yr)
    if tree_density_per_ha is not None and not (math.isfinite(tree_density_per_ha) and tree_density_per_ha > 0):
        raise ValueError("tree_density_per_ha doit être positif lorsqu'il est renseigné.")
    mult = SENSITIVITY.get(variant, SENSITIVITY["central"])
    delta = max(0.0, area_ha * duration_years
                * (accumulation_rate_tC_ha_yr * mult["rate"] - baseline_rate_tC_ha_yr))
    costs = _costs(area_ha, duration_years, setup_cost_mad_ha,
                   maintenance_cost_mad_ha_yr, fixed_cost_mad, mult["cost"])
    return _result(
        "agroforestry", variant, area_ha, duration_years, delta,
        "sequestration_additionnelle_theorique", costs,
        {"accumulation_rate_tC_ha_yr": accumulation_rate_tC_ha_yr,
         "baseline_rate_tC_ha_yr": baseline_rate_tC_ha_yr,
         "tree_density_per_ha": tree_density_per_ha,
         "sensitivity_multipliers": mult,
         "source": assumptions_source,
         "note": "Carbone aérien uniquement ; le carbone du sol est exclu faute de modèle indépendant."},
    )


def evaluate_scenario(payload: dict[str, Any]) -> dict[str, Any]:
    """Dispatch one scenario evaluation and attach its three sensitivity variants."""
    scenario_type = str(payload.get("scenario_type", "")).strip().lower()
    if scenario_type not in SCENARIO_TYPES:
        raise ValueError(f"scenario_type doit être l'un de : {', '.join(SCENARIO_TYPES)}.")

    area_ha = float(payload.get("area_ha"))
    duration_years = float(payload.get("duration_years"))
    setup = float(payload.get("setup_cost_mad_ha", 0.0))
    maintenance = float(payload.get("maintenance_cost_mad_ha_yr", 0.0))
    fixed = float(payload.get("fixed_cost_mad", 0.0))
    source = str(payload.get("assumptions_source", "Hypothèse de simulation"))

    def run(variant: str) -> dict[str, Any]:
        common = dict(area_ha=area_ha, duration_years=duration_years,
                      setup_cost_mad_ha=setup, maintenance_cost_mad_ha_yr=maintenance,
                      fixed_cost_mad=fixed, variant=variant, assumptions_source=source)
        if scenario_type == "restoration":
            return calculate_restoration(
                project_rate_tC_ha_yr=float(payload.get("project_rate_tC_ha_yr")),
                baseline_rate_tC_ha_yr=float(payload.get("baseline_rate_tC_ha_yr", 0.0)),
                survival_rate=float(payload.get("survival_rate", 1.0)),
                **common)
        if scenario_type == "conservation":
            return calculate_conservation(
                baseline_loss_tC_ha_yr=float(payload.get("baseline_loss_tC_ha_yr")),
                project_loss_tC_ha_yr=float(payload.get("project_loss_tC_ha_yr", 0.0)),
                **common)
        return calculate_agroforestry(
            accumulation_rate_tC_ha_yr=float(payload.get("accumulation_rate_tC_ha_yr")),
            baseline_rate_tC_ha_yr=float(payload.get("baseline_rate_tC_ha_yr", 0.0)),
            tree_density_per_ha=(None if payload.get("tree_density_per_ha") is None
                                 else float(payload["tree_density_per_ha"])),
            **common)

    central = run("central")
    return {
        **central,
        "variants": {name: run(name) for name in SENSITIVITY},
        "parameter_registry": PARAMETER_REGISTRY,
    }
