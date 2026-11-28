"""Green Carbon Marketplace — SYMBIOSE-TTA 2.0 (module 5), CONCEPT only.

Builds a demonstration "project sheet" (fiche projet) from a parcel's digital
twin. This module is a labelled concept: it creates no listing, no transaction,
no price, and above all no carbon credits. Every output repeats that the
underlying numbers are exploratory satellite estimates, not certified assets.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

MARKETPLACE_LABEL = (
    "CONCEPT — NON TRANSACTIONNEL. Green Carbon Marketplace : espace conceptuel de mise en "
    "relation entre coopératives forestières et entreprises. Aucun crédit carbone certifié "
    "disponible. Aucune transaction carbone effectuée. Les quantités affichées sont des "
    "estimations satellitaires exploratoires et ne constituent pas des actifs carbone."
)


def build_project_sheet(parcel_label: str, twin: dict[str, Any]) -> dict[str, Any]:
    """One concept project sheet from a parcel digital twin."""
    carbon = twin.get("carbon") or {}
    stock = carbon.get("estimated_carbon_stock_t")
    uncertainty = carbon.get("uncertainty") or {}
    return {
        "concept": True,
        "label": MARKETPLACE_LABEL,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "project_name": f"Projet forestier — {parcel_label}",
        # Project status taxonomy: project_proposal / financing_committed /
        # verified_carbon_credits_issued. Only the first may ever appear here.
        "status": "project_proposal",
        "status_note": "Statut 'projet proposé' uniquement ; aucun financement engagé ni crédit vérifié émis.",
        "location": {
            "region": "Rif / Province de Chefchaouen (zone d'étude SYMBIOSE-TTA)",
            "parcel_label": parcel_label,
            "area_ha": twin.get("area_ha"),
        },
        "estimated_state": {
            "carbon_density_t_c_ha": carbon.get("predicted_carbon_t_ha"),
            "carbon_stock_t": stock,
            "co2_stock_equivalent_t": carbon.get("co2_stock_equivalent_t"),
            "uncertainty_interval": {
                "level": uncertainty.get("level"),
                "density_low": uncertainty.get("density_low"),
                "density_high": uncertainty.get("density_high"),
                "coverage_validated": uncertainty.get("coverage_validated"),
            } if uncertainty.get("available") else None,
            "vegetation_state": (twin.get("vegetation") or {}).get("state"),
            "fire_risk_class": (twin.get("fire_risk") or {}).get("risk_class"),
        },
        "what_this_is_not": [
            "Pas un crédit carbone (aucune certification, aucune méthodologie appliquée).",
            "Pas une offre de vente ni un prix.",
            "Pas une mesure de terrain.",
        ],
        "path_to_real_value": [
            "Validation terrain (placettes, inventaire).",
            "Méthodologie reconnue (ex. Verra VM0047) et démonstration de l'additionnalité.",
            "MRV complet et vérification indépendante (ex. exigences ICVCM).",
        ],
    }


def list_concept_projects(twins: list[dict[str, Any]]) -> dict[str, Any]:
    """Concept catalogue from already-built twins (demo only)."""
    sheets = [build_project_sheet(t.get("parcel_label", "parcelle"), t) for t in twins]
    return {
        "concept": True,
        "label": MARKETPLACE_LABEL,
        "count": len(sheets),
        "projects": sheets,
    }
