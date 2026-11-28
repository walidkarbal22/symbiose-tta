"""Smart MRV — SYMBIOSE-TTA 2.0 (module 6).

Builds a per-parcel MRV (Measurement, Reporting, Verification) record: what was
measured, from which source, on which image dates, at which precision, with
which model version and which uncertainty, and what is missing for real
verification (field validation). Aligned with where the project wants to go
(ICVCM Core Carbon Principles, Verra VM0047) without claiming compliance.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from typing import Any

MRV_DISCLAIMER = (
    "Registre de suivi prototype : il documente la provenance et l'incertitude d'une "
    "estimation satellitaire. Il ne constitue PAS un MRV conforme (ICVCM, Verra VM0047) : "
    "ces référentiels exigent validation terrain, additionnalité, permanence et audit "
    "indépendant, non réalisés ici."
)


def _sha256_of(obj: Any) -> str:
    blob = json.dumps(obj, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def build_mrv_record(parcel_label: str,
                     geometry: dict[str, Any] | None,
                     carbon: dict[str, Any] | None,
                     monitor: dict[str, Any] | None,
                     carbon_provenance: dict[str, str] | None,
                     monitor_provenance: dict[str, str] | None,
                     *, model_metadata: dict[str, Any],
                     calibration: dict[str, Any]) -> dict[str, Any]:
    origin = (carbon_provenance or {}).get("origin", "unknown")
    uncertainty = (carbon or {}).get("uncertainty") or {}
    coverage = (calibration.get("coverage") or {})
    record = {
        "record_type": "symbiose_mrv_record_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "parcel": {
            "label": parcel_label,
            "geometry_sha256": _sha256_of(geometry) if geometry else None,
            "area_ha": (carbon or {}).get("area_ha") or (monitor or {}).get("area_ha"),
        },
        "measurement": {
            "source": origin,
            "source_detail": (carbon_provenance or {}).get("timestamp_utc"),
            "monitor_source": (monitor_provenance or {}).get("origin", "unknown"),
            "imagery": (carbon or {}).get("imagery"),
            "image_periods": {
                "carbon_reference": "GEDI L4B V2 : 2019-04-18 à 2021-08-04 ; covariables Sentinel 2023",
                "ndvi_monitoring": (monitor or {}).get("analysis_years"),
                "s2_scene_counts": (monitor or {}).get("s2_image_counts"),
            },
            "precision": {
                "model_reference_support_m": 1000,
                "display_resolution_m": 300,
                "note": "Estimation de référence validée à 1 km ; carte 300 m = désagrégation indicative.",
            },
        },
        "model": {
            "version": model_metadata.get("model_version"),
            "type": model_metadata.get("model_type"),
            "file": model_metadata.get("model_file"),
            "target": model_metadata.get("target"),
            "target_source": model_metadata.get("target_source"),
            "feature_count": len(model_metadata.get("features") or []),
            "metrics_spatial_cv": model_metadata.get("metrics"),
        },
        "uncertainty": {
            "available": bool(uncertainty.get("available")),
            "level": uncertainty.get("level"),
            "density_low": uncertainty.get("density_low"),
            "density_high": uncertainty.get("density_high"),
            "method": uncertainty.get("method"),
            "independent_outer_test_coverage": coverage.get("independent_outer_test_coverage"),
            "coverage_ci95": coverage.get("coverage_ci95_block_bootstrap"),
            "coverage_validated": uncertainty.get("coverage_validated"),
        },
        "field_validation": {
            "status": "absente",
            "required": ["placettes GPS", "DBH", "hauteur", "espèces", "date de mesure"],
            "note": "Aucune mesure de terrain n'a encore été confrontée à cette estimation.",
        },
        "methodology_alignment": {
            "current": "prototype exploratoire — aucune méthodologie de certification appliquée",
            "future_candidates": ["ICVCM Core Carbon Principles", "Verra VM0047 (ARR, télédétection + parcelles de contrôle)"],
        },
        "disclaimer": MRV_DISCLAIMER,
    }
    record["record_sha256"] = _sha256_of(record)
    return record
