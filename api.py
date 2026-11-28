"""FastAPI backend for SYMBIOSE-TTA V4 (XGBoost 300m + S2/Red-Edge + S1 SAR + SRTM + WorldCover + WorldClim)."""
from __future__ import annotations
from data_sources import GEDI_PRODUCT, GEDI_ASSET, GEDI_PERIOD, GEDI_DOI, GEDI_METHOD_LINES

import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from vegetation_monitor import DEFAULT_DELTA_THRESHOLD, summarize_monitor_samples, classify_ndvi_delta
from uncertainty import (
    load_calibration, parcel_intervals, prediction_interval,
    domain_range_check, reliability_assessment,
)
from economic_scenarios import evaluate_scenario, SCENARIO_TYPES, PARAMETER_REGISTRY
from change_detection import change_map_result

try:
    import ee  # type: ignore
except ImportError:  # Keep manual XGBoost prediction available without EE installed.
    ee = None

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = Path(os.getenv("SYMBIOSE_XGB_MODEL", str(BASE_DIR / "symbiose_xgb_model_v4.json")))
if not MODEL_PATH.is_absolute():
    MODEL_PATH = BASE_DIR / MODEL_PATH

METADATA_PATH = Path(os.getenv("SYMBIOSE_XGB_METADATA", str(BASE_DIR / "model_metadata_v4.json")))
if not METADATA_PATH.is_absolute():
    METADATA_PATH = BASE_DIR / METADATA_PATH

# Exact 30-feature order matching symbiose_xgb_model_v4.json and model_metadata_v4.json
FEATURES = [
    "NDVI_summer",
    "NDVI_summer_std",
    "NDVI_winter",
    "NDVI_diff",
    "NDRE_summer",
    "NDWI_summer",
    "NDMI_summer",
    "NBR_summer",
    "EVI_summer",
    "VV",
    "VH",
    "VH_minus_VV",
    "Elevation",
    "Elevation_std",
    "Slope",
    "Aspect_sin",
    "Aspect_cos",
    "Forest_Frac",
    "Shrub_Frac",
    "Grass_Frac",
    "Crop_Frac",
    "Bare_Frac",
    "Temp_Annual",
    "Temp_Seasonality",
    "Precip_Annual",
    "Precip_Seasonality",
    "Meta_H_mean",
    "Meta_H_std",
    "Meta_H_p90",
    "Meta_Tree_Frac",
]

GEE_PROJECT = os.getenv("SYMBIOSE_GEE_PROJECT", "symbiose-tta")
S2_SUMMER_START = "2023-06-01"
S2_SUMMER_END = "2023-09-30"
S2_WINTER_START = "2023-01-01"
S2_WINTER_END = "2023-05-01"
S1_START_DATE = "2023-01-01"
S1_END_DATE = "2024-01-01"
SAMPLE_SCALE_M = 300
MAX_SAMPLE_PIXELS = 2000
MAX_HEATMAP_POINTS = 1200  # Limit JSON and browser rendering without changing prediction statistics.
MAX_PARCEL_AREA_HA = 5000.0
MONITOR_YEARS = (2019, 2024)
MONITOR_CLOUD_PERCENT = 60
MONITOR_MIN_CLEAR_OBSERVATIONS = 2
MONITOR_MIN_CLEAR_FRACTION = 0.70
MONITOR_MAX_GRID_SAMPLES = 2000
STUDY_BOUNDS = [-5.8, 34.7, -4.5, 35.5]  # min lon, min lat, max lon, max lat

# Documented training-domain ranges for the bounded domain check (bounded_range_check,
# not a kNN OOD distance). Aligned with the CarbonInput validation bounds below.
FEATURE_RANGES: dict[str, tuple[float, float]] = {
    "NDVI_summer": (-1, 1), "NDVI_summer_std": (0, 1), "NDVI_winter": (-1, 1),
    "NDVI_diff": (-2, 2), "NDRE_summer": (-1, 1), "NDWI_summer": (-1, 1),
    "NDMI_summer": (-1, 1), "NBR_summer": (-1, 1), "EVI_summer": (-1, 1),
    "VV": (-50, 20), "VH": (-50, 20), "VH_minus_VV": (-40, 40),
    "Elevation": (-500, 5000), "Elevation_std": (0, 1000), "Slope": (0, 90),
    "Aspect_sin": (-1, 1), "Aspect_cos": (-1, 1),
    "Forest_Frac": (0, 1), "Shrub_Frac": (0, 1), "Grass_Frac": (0, 1),
    "Crop_Frac": (0, 1), "Bare_Frac": (0, 1),
    "Temp_Annual": (-20, 50), "Temp_Seasonality": (0, 200),
    "Precip_Annual": (0, 5000), "Precip_Seasonality": (0, 200),
    "Meta_H_mean": (0, 60), "Meta_H_std": (0, 40), "Meta_H_p90": (0, 60),
    "Meta_Tree_Frac": (0, 1),
}

model: xgb.XGBRegressor | None = None
model_load_error: str | None = None
metadata: dict[str, Any] = {}
_gee_initialized = False
_gee_error: str | None = None

app = FastAPI(
    title="SYMBIOSE-TTA API V4",
    description="XGBoost V4 (NASA GEDI L4B + Meta 3D + multi-sensor) carbon-density estimation",
    version="6.0.0",
)


class CarbonInput(BaseModel):
    ndvi_summer: float = Field(default=0.68, ge=-1, le=1, allow_inf_nan=False)
    ndvi_summer_std: float = Field(default=0.05, ge=0, le=1, allow_inf_nan=False)
    ndvi_winter: float = Field(default=0.72, ge=-1, le=1, allow_inf_nan=False)
    ndvi_diff: float | None = Field(default=None, ge=-2, le=2, allow_inf_nan=False)
    ndre_summer: float = Field(default=0.45, ge=-1, le=1, allow_inf_nan=False)
    ndwi_summer: float = Field(default=-0.55, ge=-1, le=1, allow_inf_nan=False)
    ndmi_summer: float = Field(default=0.22, ge=-1, le=1, allow_inf_nan=False)
    nbr_summer: float = Field(default=0.45, ge=-1, le=1, allow_inf_nan=False)
    evi_summer: float = Field(default=0.38, ge=-1, le=1, allow_inf_nan=False)
    vv: float = Field(default=-8.5, ge=-50, le=20, allow_inf_nan=False)
    vh: float = Field(default=-14.8, ge=-50, le=20, allow_inf_nan=False)
    vh_minus_vv: float | None = Field(default=None, ge=-40, le=40, allow_inf_nan=False)
    elevation: float = Field(default=1050.0, allow_inf_nan=False)
    elevation_std: float = Field(default=25.0, ge=0, le=1000, allow_inf_nan=False)
    slope: float = Field(default=18.0, ge=0, le=90, allow_inf_nan=False)
    aspect_sin: float = Field(default=0.0, ge=-1, le=1, allow_inf_nan=False)
    aspect_cos: float = Field(default=1.0, ge=-1, le=1, allow_inf_nan=False)
    forest_frac: float = Field(default=0.85, ge=0, le=1, allow_inf_nan=False)
    shrub_frac: float = Field(default=0.10, ge=0, le=1, allow_inf_nan=False)
    grass_frac: float = Field(default=0.05, ge=0, le=1, allow_inf_nan=False)
    crop_frac: float = Field(default=0.0, ge=0, le=1, allow_inf_nan=False)
    bare_frac: float = Field(default=0.0, ge=0, le=1, allow_inf_nan=False)
    temp_annual: float = Field(default=14.5, ge=-20, le=50, allow_inf_nan=False)
    temp_seasonality: float = Field(default=56.0, ge=0, le=200, allow_inf_nan=False)
    precip_annual: float = Field(default=920.0, ge=0, le=5000, allow_inf_nan=False)
    precip_seasonality: float = Field(default=78.0, ge=0, le=200, allow_inf_nan=False)
    meta_h_mean: float = Field(default=7.5, ge=0, le=60, allow_inf_nan=False)
    meta_h_std: float = Field(default=3.2, ge=0, le=40, allow_inf_nan=False)
    meta_h_p90: float = Field(default=12.0, ge=0, le=60, allow_inf_nan=False)
    meta_tree_frac: float = Field(default=0.85, ge=0, le=1, allow_inf_nan=False)
    area_ha: float = Field(default=25.0, gt=0, allow_inf_nan=False)


class ParcelPredictionInput(BaseModel):
    geometry: dict[str, Any]
    sample_pixels: int = Field(default=MAX_SAMPLE_PIXELS, ge=10, le=5000)


class ParcelMonitorInput(BaseModel):
    geometry: dict[str, Any]
    delta_threshold: float = Field(default=DEFAULT_DELTA_THRESHOLD, ge=0.02, le=0.30, allow_inf_nan=False)


class ScenarioInput(BaseModel):
    scenario_type: str
    area_ha: float = Field(gt=0, le=1_000_000, allow_inf_nan=False)
    duration_years: float = Field(gt=0, le=100, allow_inf_nan=False)
    baseline_rate_tC_ha_yr: float = Field(default=0.0, ge=0, le=100, allow_inf_nan=False)
    project_rate_tC_ha_yr: float | None = Field(default=None, ge=0, le=100, allow_inf_nan=False)
    baseline_loss_tC_ha_yr: float | None = Field(default=None, ge=0, le=100, allow_inf_nan=False)
    project_loss_tC_ha_yr: float | None = Field(default=None, ge=0, le=100, allow_inf_nan=False)
    accumulation_rate_tC_ha_yr: float | None = Field(default=None, ge=0, le=100, allow_inf_nan=False)
    survival_rate: float = Field(default=1.0, gt=0, le=1, allow_inf_nan=False)
    tree_density_per_ha: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    setup_cost_mad_ha: float = Field(default=0.0, ge=0, allow_inf_nan=False)
    maintenance_cost_mad_ha_yr: float = Field(default=0.0, ge=0, allow_inf_nan=False)
    fixed_cost_mad: float = Field(default=0.0, ge=0, allow_inf_nan=False)
    assumptions_source: str = "Hypothèse de simulation"


def load_model() -> None:
    """Load the native XGBoost V4 JSON model and verify its declared feature order."""
    global model, model_load_error, metadata
    model = None
    model_load_error = None
    metadata = {}

    if not MODEL_PATH.is_file():
        model_load_error = f"Model file not found: {MODEL_PATH.name}"
        return

    try:
        candidate = xgb.XGBRegressor()
        candidate.load_model(str(MODEL_PATH))
        if METADATA_PATH.is_file():
            metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
            saved_features = metadata.get("features")
            if saved_features and saved_features != FEATURES:
                raise ValueError(
                    f"Feature order mismatch. Metadata has {len(saved_features)} features; API expects {len(FEATURES)}."
                )
        model = candidate
    except Exception as exc:
        model_load_error = f"Could not load XGBoost V4 model: {exc}"
        model = None


def _ee_service_account_key() -> dict[str, Any] | None:
    """Service-account JSON for non-interactive GEE access on hosted deployments.

    Provided via SYMBIOSE_GEE_SA_KEY_JSON (full JSON string) or a file path in
    SYMBIOSE_GEE_SA_KEY_PATH. The key lives only in the host's secrets/env,
    never in the repo.
    """
    raw = os.getenv("SYMBIOSE_GEE_SA_KEY_JSON", "").strip()
    path = os.getenv("SYMBIOSE_GEE_SA_KEY_PATH", "").strip()
    if not raw and path:
        try:
            raw = Path(path).read_text(encoding="utf-8").strip()
        except OSError:
            raw = ""
    if not raw:
        return None
    try:
        info = json.loads(raw)
    except ValueError:
        return None
    if info.get("type") != "service_account" or not info.get("client_email"):
        return None
    return info


def _ee_credentials_present() -> bool:
    """Cheap pre-check so ee.Initialize (and its google.auth metadata lookup)
    never runs on hosts with no credentials - that lookup can hang there."""
    if _ee_service_account_key() is not None:
        return True
    if os.getenv("GOOGLE_APPLICATION_CREDENTIALS"):
        return True
    cred_file = Path.home() / ".config" / "earthengine" / "credentials"
    return cred_file.is_file()


def initialize_earth_engine() -> None:
    """Initialize EE using credentials already authenticated in this Python environment."""
    global _gee_initialized, _gee_error
    if _gee_initialized:
        return
    if ee is None:
        _gee_error = "earthengine-api is not installed. Run: python -m pip install earthengine-api"
        raise RuntimeError(_gee_error)
    sa_key = _ee_service_account_key()
    if sa_key is None and not _ee_credentials_present():
        _gee_error = (
            "No Earth Engine credentials on this host (no GEE service account in env/secrets, "
            "no GOOGLE_APPLICATION_CREDENTIALS and no ~/.config/earthengine/credentials). "
            "Instance running in precomputed cache mode."
        )
        raise RuntimeError(_gee_error)
    try:
        if sa_key is not None:
            credentials = ee.ServiceAccountCredentials(
                sa_key["client_email"],
                key_data=json.dumps(sa_key),
            )
            ee.Initialize(credentials, project=GEE_PROJECT)
        else:
            ee.Initialize(project=GEE_PROJECT)
        _gee_initialized = True
        _gee_error = None
    except Exception as exc:
        _gee_error = str(exc)
        raise RuntimeError(
            "Google Earth Engine could not initialize. Authenticate this Python environment "
            f"with project '{GEE_PROJECT}'. Run: python -c \"import ee; ee.Authenticate(); "
            f"ee.Initialize(project='{GEE_PROJECT}')\". Details: {exc}"
        ) from exc


def normalize_geojson(raw_geometry: dict[str, Any]) -> dict[str, Any]:
    """Extract a Polygon/MultiPolygon geometry from a GeoJSON Geometry or Feature."""
    candidate: Any = raw_geometry
    if candidate.get("type") == "Feature":
        candidate = candidate.get("geometry")
    if not isinstance(candidate, dict):
        raise HTTPException(status_code=422, detail="La géométrie GeoJSON est invalide.")
    if candidate.get("type") not in {"Polygon", "MultiPolygon"}:
        raise HTTPException(
            status_code=422,
            detail="Dessinez une parcelle fermée avec l'outil Polygone ou Rectangle.",
        )
    if not candidate.get("coordinates"):
        raise HTTPException(status_code=422, detail="La parcelle ne contient pas de coordonnées.")
    return candidate


def _scl_clear_mask(img: Any) -> Any:
    scl = img.select("SCL")
    return (
        scl.neq(3)
        .And(scl.neq(8))
        .And(scl.neq(9))
        .And(scl.neq(10))
        .And(scl.neq(11))
    )


def _mask_s2_summer(img: Any) -> Any:
    return (
        img.select(["B2", "B3", "B4", "B5", "B8", "B8A", "B11", "B12"])
        .updateMask(_scl_clear_mask(img))
        .divide(10000.0)
    )


def _mask_s2_winter(img: Any) -> Any:
    return img.select(["B4", "B8"]).updateMask(_scl_clear_mask(img)).divide(10000.0)


def _predict_from_feature_rows(feature_rows: list[dict[str, Any]]) -> tuple[np.ndarray, pd.DataFrame]:
    """Apply XGBoost V4 to extracted 300 m pixel rows."""
    if model is None:
        raise HTTPException(
            status_code=503,
            detail=(
                "XGBoost V4 model is not loaded. Run train_benchmark_v3.py and restart FastAPI. "
                + (model_load_error or "")
            ),
        )
    frame = pd.DataFrame(feature_rows)
    missing = [name for name in FEATURES if name not in frame.columns]
    if missing:
        raise HTTPException(status_code=502, detail=f"Earth Engine sample is missing bands: {missing}")

    frame = frame[FEATURES].apply(pd.to_numeric, errors="coerce")
    frame = frame.replace([np.inf, -np.inf], np.nan)
    # Single-subpixel edge cells can yield NaN stdDev; treat observed intra-pixel variance as 0.0
    frame["NDVI_summer_std"] = frame["NDVI_summer_std"].fillna(0.0)
    frame["Elevation_std"] = frame["Elevation_std"].fillna(0.0)
    frame = frame.dropna()

    if frame.empty:
        raise HTTPException(
            status_code=422,
            detail="Aucun pixel complet exploitable dans cette parcelle (nuages ou hors couverture).",
        )

    raw_preds = np.asarray(model.predict(frame.astype("float32")), dtype=float)
    if metadata.get("log1p_target"):
        raw_preds = np.expm1(raw_preds)
    if not np.isfinite(raw_preds).all():
        raise HTTPException(status_code=500, detail="XGBoost a retourné des valeurs non finies.")

    predictions = np.maximum(raw_preds, 0.0)
    return predictions, frame


def _serialize_pixel_predictions(
    predictions: np.ndarray,
    cleaned_features: pd.DataFrame,
    centers: list[tuple[float, float] | None],
    max_points: int = MAX_HEATMAP_POINTS,
) -> list[dict[str, float]]:
    """Pair predictions with original EE pixel centres after dropping invalid feature rows.

    Coordinates are for map display only, never included in the model input.
    """
    valid: list[dict[str, float]] = []
    for source_index, carbon_value in zip(cleaned_features.index, predictions):
        index = int(source_index)
        if index < 0 or index >= len(centers):
            continue
        center = centers[index]
        if center is None:
            continue
        lon, lat = center
        if not (np.isfinite(lon) and np.isfinite(lat) and -180 <= lon <= 180 and -90 <= lat <= 90):
            continue
        valid.append({
            "lat": round(float(lat), 6),
            "lon": round(float(lon), 6),
            "predicted_carbon_t_ha": round(float(carbon_value), 4),
        })

    if len(valid) > max_points:
        # Uniformly select across the EE-sampled sequence for a bounded UI payload.
        indices = np.linspace(0, len(valid) - 1, num=max_points, dtype=int)
        return [valid[int(i)] for i in indices]
    return valid


def _get_sample_centers(samples: list[dict[str, Any]]) -> list[tuple[float, float] | None]:
    """Read Point geometries returned by ee.Image.sample(geometries=True)."""
    centers: list[tuple[float, float] | None] = []
    for feature in samples:
        geom = feature.get("geometry") or {}
        coords = geom.get("coordinates") if geom.get("type") == "Point" else None
        if isinstance(coords, (list, tuple)) and len(coords) >= 2:
            try:
                centers.append((float(coords[0]), float(coords[1])))
            except (TypeError, ValueError):
                centers.append(None)
        else:
            centers.append(None)
    return centers


load_model()


@app.get("/")
def home() -> dict[str, str]:
    return {"message": "SYMBIOSE-TTA XGBoost V4 API is running", "status": "success"}


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "healthy" if model is not None else "model_not_ready",
        "model_loaded": model is not None,
        "model_version": metadata.get("model_version", "v4_gedi_meta3d"),
        "model_file": MODEL_PATH.name,
        "feature_count": len(FEATURES),
        "detail": model_load_error,
    }


@app.get("/model-info")
def model_info() -> dict[str, Any]:
    return {
        "model_type": metadata.get("model_type", "XGBRegressor"),
        "model_version": metadata.get("model_version", "v4_gedi_meta3d"),
        "model_loaded": model is not None,
        "model_file": MODEL_PATH.name,
        "spatial_resolution_m": metadata.get("spatial_resolution_m", SAMPLE_SCALE_M),
        "valid_rows": metadata.get("valid_rows"),
        "spatial_blocks": metadata.get("spatial_blocks"),
        "features_in_order": FEATURES,
        "target": metadata.get("target", "GEDI_Carbon_t_ha"),
        "target_unit": "tonnes of carbon per hectare (t C/ha)",
        "validation_metrics": metadata.get("metrics"),
        "benchmark": metadata.get("benchmark"),
        "validation_method": metadata.get("validation_method"),
        "target_source_citation": {"product": GEDI_PRODUCT, "asset": GEDI_ASSET, "period": GEDI_PERIOD, "doi": GEDI_DOI, "band": "MU", "unit_native": "Mg/ha", "carbon_fraction": 0.47, "native_resolution_m": 1000, "notes": GEDI_METHOD_LINES},
    }


@app.get("/gee/health")
def gee_health() -> dict[str, Any]:
    try:
        initialize_earth_engine()
        return {"gee_ready": True, "project": GEE_PROJECT, "detail": None}
    except Exception as exc:
        return {"gee_ready": False, "project": GEE_PROJECT, "detail": str(exc)}


@app.post("/predict")
@app.post("/carbon", include_in_schema=False)
def predict_carbon(data: CarbonInput) -> dict[str, Any]:
    if model is None:
        raise HTTPException(
            status_code=503,
            detail=(
                "XGBoost V4 model is not loaded. Verify symbiose_xgb_model_v4.json and restart FastAPI. "
                + (model_load_error or "")
            ),
        )

    ndvi_diff = data.ndvi_diff if data.ndvi_diff is not None else (data.ndvi_summer - data.ndvi_winter)
    vh_minus_vv = data.vh_minus_vv if data.vh_minus_vv is not None else (data.vh - data.vv)

    row = [
        data.ndvi_summer,
        data.ndvi_summer_std,
        data.ndvi_winter,
        ndvi_diff,
        data.ndre_summer,
        data.ndwi_summer,
        data.ndmi_summer,
        data.nbr_summer,
        data.evi_summer,
        data.vv,
        data.vh,
        vh_minus_vv,
        data.elevation,
        data.elevation_std,
        data.slope,
        data.aspect_sin,
        data.aspect_cos,
        data.forest_frac,
        data.shrub_frac,
        data.grass_frac,
        data.crop_frac,
        data.bare_frac,
        data.temp_annual,
        data.temp_seasonality,
        data.precip_annual,
        data.precip_seasonality,
        data.meta_h_mean,
        data.meta_h_std,
        data.meta_h_p90,
        data.meta_tree_frac,
    ]
    input_data = pd.DataFrame([row], columns=FEATURES, dtype="float32")
    try:
        raw_prediction = float(model.predict(input_data)[0])
        if metadata.get("log1p_target"):
            raw_prediction = float(np.expm1(raw_prediction))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}") from exc

    predicted_carbon_t_ha = max(raw_prediction, 0.0)
    total_carbon_t = predicted_carbon_t_ha * data.area_ha
    co2_stock_equivalent_t = total_carbon_t * (44.0 / 12.0)

    feature_row = {name: float(value) for name, value in zip(FEATURES, row)}
    interval = parcel_intervals(predicted_carbon_t_ha, data.area_ha)
    domain = domain_range_check(feature_row, FEATURE_RANGES)
    reliability = reliability_assessment(predicted_carbon_t_ha, interval, domain)
    return {
        "model": "XGBoost V4 (NASA GEDI L4B + Meta 3D + Multi-Sensor)",
        "features_used": FEATURES,
        "computed_features": {"NDVI_diff": ndvi_diff, "VH_minus_VV": vh_minus_vv},
        "predicted_carbon_t_ha": predicted_carbon_t_ha,
        "area_ha": data.area_ha,
        "estimated_carbon_stock_t": total_carbon_t,
        "co2_stock_equivalent_t": co2_stock_equivalent_t,
        "units": {
            "carbon_density": "t C/ha",
            "carbon_stock": "t C",
            "co2_stock_equivalent": "t CO2e",
        },
        "interpretation": "Estimated carbon stock equivalent only; not a verified or issuable carbon credit.",
        "uncertainty": interval,
        "reliability": reliability,
    }


@app.post("/gee/predict-parcel")
def predict_parcel(data: ParcelPredictionInput) -> dict[str, Any]:
    """Extract all 30 V4 features (incl. Meta Canopy Height 3D) (S2 seasonal/Red-Edge + S1 SAR + SRTM + WorldCover + WorldClim) at 300m."""
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Le modèle XGBoost V4 n'est pas chargé. Vérifiez /health.",
        )
    try:
        initialize_earth_engine()
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    geojson = normalize_geojson(data.geometry)
    try:
        parcel = ee.Geometry(geojson)
        study_area = ee.Geometry.Rectangle(STUDY_BOUNDS)
        contained = bool(study_area.contains(right=parcel, maxError=1).getInfo())
        if not contained:
            raise HTTPException(
                status_code=422,
                detail=(
                    "La parcelle est hors de la zone d'étude du modèle. "
                    "Dessinez-la dans la zone Rif/Chefchaouen affichée sur la carte."
                ),
            )

        area_ha = float(parcel.area(maxError=1).divide(10000).getInfo())
        if not np.isfinite(area_ha) or area_ha <= 0:
            raise HTTPException(status_code=422, detail="La superficie de la parcelle est invalide.")
        if area_ha > MAX_PARCEL_AREA_HA:
            raise HTTPException(
                status_code=422,
                detail=f"Parcelle trop grande ({area_ha:.1f} ha). Maximum autorisé : {MAX_PARCEL_AREA_HA:.0f} ha.",
            )

        carbon_proj = (
            ee.Image("WCMC/biomass_carbon_density/v1_0/2010")
            .select("carbon_tonnes_per_ha")
            .projection()
        )

        # 1. Sentinel-2 seasonal composites (Summer w/ Red-Edge + Winter) with SCL cloud mask
        s2_sum_col = (
            ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
            .filterBounds(parcel)
            .filterDate(S2_SUMMER_START, S2_SUMMER_END)
            .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 30))
        )
        s2_win_col = (
            ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
            .filterBounds(parcel)
            .filterDate(S2_WINTER_START, S2_WINTER_END)
            .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 30))
        )

        s2_sum_count = int(s2_sum_col.size().getInfo())
        s2_win_count = int(s2_win_col.size().getInfo())
        if s2_sum_count == 0 or s2_win_count == 0:
            raise HTTPException(
                status_code=422,
                detail=(
                    f"Images Sentinel-2 insuffisantes pour cette parcelle en 2023 "
                    f"(été={s2_sum_count}, hiver={s2_win_count})."
                ),
            )

        s2_sum = s2_sum_col.map(_mask_s2_summer).median().setDefaultProjection("EPSG:4326", None, 30)
        s2_win = s2_win_col.map(_mask_s2_winter).median().setDefaultProjection("EPSG:4326", None, 30)

        ndvi_sum = s2_sum.normalizedDifference(["B8", "B4"]).rename("NDVI_summer")
        ndvi_win = s2_win.normalizedDifference(["B8", "B4"]).rename("NDVI_winter")
        ndvi_diff = ndvi_sum.subtract(ndvi_win).rename("NDVI_diff")
        ndre_sum = s2_sum.normalizedDifference(["B8A", "B5"]).rename("NDRE_summer")
        ndwi_sum = s2_sum.normalizedDifference(["B3", "B8"]).rename("NDWI_summer")
        ndmi_sum = s2_sum.normalizedDifference(["B8", "B11"]).rename("NDMI_summer")
        nbr_sum = s2_sum.normalizedDifference(["B8", "B12"]).rename("NBR_summer")
        evi_sum = (
            s2_sum.expression(
                "2.5 * ((NIR - RED) / (NIR + 6 * RED - 7.5 * BLUE + 1))",
                {"NIR": s2_sum.select("B8"), "RED": s2_sum.select("B4"), "BLUE": s2_sum.select("B2")},
            )
            .clamp(-1, 1)
            .rename("EVI_summer")
        )

        s2_raw = ee.Image.cat([
            ndvi_sum, ndvi_win, ndvi_diff, ndre_sum, ndwi_sum, ndmi_sum, nbr_sum, evi_sum
        ])
        s2_mean_300m = s2_raw.reduceResolution(reducer=ee.Reducer.mean(), maxPixels=1024)
        ndvi_std_300m = ndvi_sum.reduceResolution(
            reducer=ee.Reducer.stdDev(), maxPixels=1024
        ).rename("NDVI_summer_std")

        # 2. Sentinel-1 SAR (DESCENDING pass matching training, with fallback to all orbits)
        s1_base = (
            ee.ImageCollection("COPERNICUS/S1_GRD")
            .filterBounds(parcel)
            .filterDate(S1_START_DATE, S1_END_DATE)
            .filter(ee.Filter.eq("instrumentMode", "IW"))
            .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
            .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
        )
        s1_desc = s1_base.filter(ee.Filter.eq("orbitProperties_pass", "DESCENDING"))
        s1_count = int(s1_desc.size().getInfo())
        s1_orbit_used = "DESCENDING"
        if s1_count == 0:
            s1_count = int(s1_base.size().getInfo())
            s1_orbit_used = "ALL_FALLBACK"
            s1_selected = s1_base
        else:
            s1_selected = s1_desc

        if s1_count == 0:
            raise HTTPException(
                status_code=422,
                detail="Aucune image radar Sentinel-1 disponible pour cette parcelle en 2023.",
            )

        s1_med = s1_selected.select(["VV", "VH"]).median().setDefaultProjection("EPSG:4326", None, 30)
        vh_vv = s1_med.select("VH").subtract(s1_med.select("VV")).rename("VH_minus_VV")
        s1_raw = ee.Image.cat([s1_med.select(["VV", "VH"]), vh_vv])
        s1_300m = s1_raw.reduceResolution(reducer=ee.Reducer.mean(), maxPixels=1024)

        # 3. SRTM Topography + Elevation_std
        srtm = ee.Image("USGS/SRTMGL1_003").select("elevation")
        slope = ee.Terrain.slope(srtm).rename("Slope")
        aspect_rad = ee.Terrain.aspect(srtm).multiply(math.pi / 180.0)
        topo_raw = ee.Image.cat([
            srtm.rename("Elevation"),
            slope,
            aspect_rad.sin().rename("Aspect_sin"),
            aspect_rad.cos().rename("Aspect_cos"),
        ])
        topo_mean_300m = topo_raw.reduceResolution(reducer=ee.Reducer.mean(), maxPixels=512)
        elev_std_300m = srtm.reduceResolution(
            reducer=ee.Reducer.stdDev(), maxPixels=512
        ).rename("Elevation_std")

        # 4. ESA WorldCover v200 (5 classes)
        esa = ee.ImageCollection("ESA/WorldCover/v200").first().select("Map")
        esa_raw = ee.Image.cat([
            esa.eq(10).toFloat().rename("Forest_Frac"),
            esa.eq(20).toFloat().rename("Shrub_Frac"),
            esa.eq(30).toFloat().rename("Grass_Frac"),
            esa.eq(40).toFloat().rename("Crop_Frac"),
            esa.eq(60).toFloat().rename("Bare_Frac"),
        ]).setDefaultProjection(esa.projection())
        esa_300m = esa_raw.reduceResolution(reducer=ee.Reducer.mean(), maxPixels=4096)

        # 5. WorldClim BIO (~1 km bilinear)
        worldclim = ee.Image("WORLDCLIM/V1/BIO").resample("bilinear")
        climate = ee.Image.cat([
            worldclim.select("bio01").divide(10.0).rename("Temp_Annual"),
            worldclim.select("bio04").divide(100.0).rename("Temp_Seasonality"),
            worldclim.select("bio12").rename("Precip_Annual"),
            worldclim.select("bio15").rename("Precip_Seasonality"),
        ])

        # 6. Meta Canopy Height 3D (1 m native -> 15 m pyramid -> 300 m, zero GEDI circularity)
        meta_raw = (
            ee.ImageCollection("projects/meta-forest-monitoring-okw37/assets/CanopyHeight")
            .mosaic()
            .select("cover_code")
            .unmask(0)
            .toFloat()
            .setDefaultProjection("EPSG:4326", None, 15)
            .rename("Meta_H")
        )
        meta_r_stats = (
            ee.Reducer.mean()
            .combine(ee.Reducer.stdDev(), "", True)
            .combine(ee.Reducer.percentile([90]), "", True)
        )
        meta_stats_300m = (
            meta_raw.reduceResolution(reducer=meta_r_stats, bestEffort=True, maxPixels=4096)
            .select(["Meta_H_mean", "Meta_H_stdDev", "Meta_H_p90"])
            .rename(["Meta_H_mean", "Meta_H_std", "Meta_H_p90"])
        )
        meta_tree_300m = (
            meta_raw.gte(2)
            .toFloat()
            .reduceResolution(reducer=ee.Reducer.mean(), bestEffort=True, maxPixels=4096)
            .rename("Meta_Tree_Frac")
        )
        meta_300m = ee.Image.cat([meta_stats_300m, meta_tree_300m])

        # Assemble 30-band 300 m stack (1 km GEDI model disaggregated to 300 m)
        feature_image_300m = (
            ee.Image.cat([
                s2_mean_300m,
                ndvi_std_300m,
                s1_300m,
                topo_mean_300m,
                elev_std_300m,
                esa_300m,
                climate,
                meta_300m,
            ])
            .toFloat()
            .select(FEATURES)
        )

        # Extract 300 m grid pixels inside parcel; fallback to parcel mean + stdDev if parcel < 1 cell
        extraction_mode = "300m_grid_sampling"
        sampled = (
            feature_image_300m.sample(
                region=parcel,
                projection=carbon_proj,
                geometries=True,  # Include 300 m cell centres for the Folium heatmap.
                tileScale=16,
            )
            .limit(data.sample_pixels)
            .getInfo()
        )
        sampled_features = sampled.get("features", [])
        raw_features = [item.get("properties", {}) for item in sampled_features]
        pixel_centers = _get_sample_centers(sampled_features)

        if not raw_features:
            extraction_mode = "small_parcel_mean_fallback_30m"
            mean_stack_raw = ee.Image.cat([
                s2_raw,
                s1_raw,
                topo_raw,
                esa_raw,
                climate,
                meta_raw.rename("Meta_H_mean"),
                meta_raw.gte(2).toFloat().rename("Meta_Tree_Frac"),
            ]).toFloat()
            std_stack_raw = ee.Image.cat([
                ndvi_sum.rename("NDVI_summer_std"),
                srtm.rename("Elevation_std"),
                meta_raw.rename("Meta_H_std"),
            ]).toFloat()

            reduced_mean = mean_stack_raw.reduceRegion(
                reducer=ee.Reducer.mean(),
                geometry=parcel,
                scale=30,
                maxPixels=1e7,
                tileScale=8,
                bestEffort=True,
            ).getInfo() or {}
            reduced_std = std_stack_raw.reduceRegion(
                reducer=ee.Reducer.stdDev(),
                geometry=parcel,
                scale=30,
                maxPixels=1e7,
                tileScale=8,
                bestEffort=True,
            ).getInfo() or {}

            reduced_meta_p90 = meta_raw.reduceRegion(
                reducer=ee.Reducer.percentile([90]),
                geometry=parcel,
                scale=15,
                maxPixels=1e7,
                tileScale=8,
                bestEffort=True,
            ).getInfo() or {}

            if reduced_mean:
                combined_row = dict(reduced_mean)
                combined_row["NDVI_summer_std"] = (
                    reduced_std.get("NDVI_summer_std")
                    if reduced_std.get("NDVI_summer_std") is not None
                    else 0.0
                )
                combined_row["Elevation_std"] = (
                    reduced_std.get("Elevation_std")
                    if reduced_std.get("Elevation_std") is not None
                    else 0.0
                )
                combined_row["Meta_H_mean"] = (
                    combined_row.get("Meta_H_mean")
                    if combined_row.get("Meta_H_mean") is not None
                    else 0.0
                )
                combined_row["Meta_H_std"] = (
                    reduced_std.get("Meta_H_std")
                    if reduced_std.get("Meta_H_std") is not None
                    else 0.0
                )
                combined_row["Meta_H_p90"] = (
                    reduced_meta_p90.get("Meta_H_p90")
                    if reduced_meta_p90.get("Meta_H_p90") is not None
                    else combined_row["Meta_H_mean"]
                )
                combined_row["Meta_Tree_Frac"] = (
                    combined_row.get("Meta_Tree_Frac")
                    if combined_row.get("Meta_Tree_Frac") is not None
                    else 0.0
                )
                raw_features = [combined_row]
                pixel_centers = [None]  # The fallback is a parcel aggregate, not a 300 m cell.

        if not raw_features:
            raise HTTPException(
                status_code=422,
                detail="Aucun pixel exploitable trouvé dans cette parcelle. Essayez une autre zone.",
            )

        pixel_predictions, feature_frame = _predict_from_feature_rows(raw_features)
        heatmap_pixels = (
            _serialize_pixel_predictions(pixel_predictions, feature_frame, pixel_centers)
            if extraction_mode == "300m_grid_sampling"
            else []
        )
        mean_density = float(np.mean(pixel_predictions))
        median_density = float(np.median(pixel_predictions))
        p10_density, p90_density = [float(v) for v in np.quantile(pixel_predictions, [0.10, 0.90])]
        spatial_std = float(np.std(pixel_predictions, ddof=0))
        total_carbon_t = mean_density * area_ha
        co2_stock_equivalent_t = total_carbon_t * (44.0 / 12.0)
        mean_indicators = {name: float(feature_frame[name].mean()) for name in FEATURES}

        val_metrics = metadata.get("metrics") or {}
        r2_val = val_metrics.get("r2")
        rmse_val = val_metrics.get("rmse_t_C_per_ha")
        validation_note = (
            f"Spatial Block Cross-Validation (5-fold, ~15 km blocks): "
            f"R² = {r2_val:.4f}, RMSE = {rmse_val:.2f} t C/ha."
            if r2_val is not None and rmse_val is not None
            else "Validated using 5-fold Spatial Block Cross-Validation."
        )

        return {
            "model": "XGBoost V4 (NASA GEDI L4B + Meta 3D + Multi-Sensor)",
            "model_version": metadata.get("model_version", "v4_gedi_meta3d"),
            "method": (
                "Earth Engine 300 m spatial disaggregation (30 variables incl. Meta 3D) + XGBoost V4 (NASA GEDI L4B)"
                if extraction_mode == "300m_grid_sampling"
                else "Small parcel (<300 m cell): parcel-level aggregation (30 variables incl. Meta 3D) + XGBoost V4 (NASA GEDI L4B)"
            ),
            "extraction_mode": extraction_mode,
            "area_ha": area_ha,
            "imagery": {
                "s2_collection": "COPERNICUS/S2_SR_HARMONIZED (SCL cloud-masked + Red-Edge)",
                "s2_summer_window": f"{S2_SUMMER_START} -> {S2_SUMMER_END}",
                "s2_winter_window": f"{S2_WINTER_START} -> {S2_WINTER_END}",
                "s2_summer_image_count": s2_sum_count,
                "s2_winter_image_count": s2_win_count,
                "s1_collection": "COPERNICUS/S1_GRD (IW VV/VH)",
                "s1_orbit": s1_orbit_used,
                "s1_image_count": s1_count,
                "terrain_dataset": "USGS/SRTMGL1_003 (mean + stdDev)",
                "landcover_dataset": "ESA/WorldCover/v200 (5 classes)",
                "climate_dataset": "WORLDCLIM/V1/BIO (Temp & Precip)",
                "canopy_height_dataset": "Meta Global Canopy Height 1 m (mean, std, p90, tree_frac)",
                "training_target_dataset": "NASA GEDI L4B V2 (asset LARSE/GEDI/GEDI04_B_002, 2019-04-18 to 2021-08-04, AGBC = 0.47 x AGBD)",
                "sampling_scale_m": SAMPLE_SCALE_M if extraction_mode == "300m_grid_sampling" else 30,
                "sampled_pixel_count": int(len(pixel_predictions)),
            },
            "mean_indicators": mean_indicators,
            "pixels": heatmap_pixels,
            "heatmap": {
                "point_count": len(heatmap_pixels),
                "display_cap": MAX_HEATMAP_POINTS,
                "is_downsampled": len(heatmap_pixels) < len(pixel_predictions)
                if extraction_mode == "300m_grid_sampling" else False,
                "available": bool(heatmap_pixels),
                "note": (
                    "Points at the centers of sampled 300 m disaggregation grid cells; "
                    "a smoothed heatmap is visual only, not measured raster cell boundaries."
                    if heatmap_pixels else
                    "No pixel-level map for the small-parcel 30 m aggregate fallback."
                ),
            },
            "predicted_carbon_t_ha": mean_density,
            "median_pixel_carbon_t_ha": median_density,
            "spatial_p10_carbon_t_ha": p10_density,
            "spatial_p90_carbon_t_ha": p90_density,
            "spatial_std_carbon_t_ha": spatial_std,
            "estimated_carbon_stock_t": total_carbon_t,
            "co2_stock_equivalent_t": co2_stock_equivalent_t,
            "units": {
                "carbon_density": "t C/ha",
                "carbon_stock": "t C",
                "co2_stock_equivalent": "t CO2e",
            },
            "uncertainty": parcel_intervals(mean_density, area_ha),
            "reliability": reliability_assessment(
                mean_density,
                parcel_intervals(mean_density, area_ha),
                domain_range_check(mean_indicators, FEATURE_RANGES),
                {
                    "s2_summer_image_count": s2_sum_count,
                    "sampled_pixel_count": int(len(pixel_predictions)),
                },
            ),
            "caveats": [
                "P10-P90 and standard deviation describe spatial variation among sampled pixels, not a statistical confidence interval.",
                "The heatmap visualizes sampled 300 m pixel centres; colour smoothing does not imply higher spatial resolution.",
                "The training target is NASA GEDI L4B V2 (asset LARSE/GEDI/GEDI04_B_002, 2019-04-18 to 2021-08-04, 1 km aboveground biomass converted via IPCC 0.47 factor), spatially disaggregated to 300 m; this is not a field-verified carbon inventory and excludes belowground/soil carbon.",
                "CO2e is the stoichiometric equivalent of estimated carbon stock (C × 44/12), not a certified or issuable carbon credit.",
                validation_note,
            ],
        }
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Erreur pendant l'extraction Google Earth Engine ou l'estimation: {exc}",
        ) from exc

# Task 2: exploratory temporal NDVI screening, intentionally separate from the
# 2010-reference XGBoost carbon-stock prediction and carbon-credit claims.
def _monitor_s2_image(img: Any) -> Any:
    """Select 10 m reflectances after removing invalid, shadow, cloud and snow SCL."""
    scl = img.select("SCL")
    clear = (_scl_clear_mask(img)
             .And(scl.neq(0)).And(scl.neq(1)).And(scl.neq(2)).And(scl.neq(7)))
    return img.select(["B4", "B8"]).updateMask(clear).divide(10000.0)


def _summer_ndvi_and_quality(parcel: Any, year: int) -> tuple[Any, Any, int]:
    """Return 10 m NDVI and a >=2 clear-observations mask for one summer.

    The two year-level masks must be intersected BEFORE averaging to 300 m,
    so comparisons are made over the same 10 m ground footprints.
    """
    start, end = f"{year}-06-01", f"{year}-10-01"  # end exclusive
    collection = (ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
                  .filterBounds(parcel)
                  .filterDate(start, end)
                  .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", MONITOR_CLOUD_PERCENT)))
    image_count = int(collection.size().getInfo())
    if image_count == 0:
        raise HTTPException(
            status_code=422,
            detail=f"Aucune image Sentinel-2 admissible durant l'été {year}."
        )

    clear_reflectance = collection.map(_monitor_s2_image)
    median_10m = clear_reflectance.median().setDefaultProjection("EPSG:4326", None, 10)
    # Compute NDVI of median reflectances, consistently in both years.
    ndvi_10m = median_10m.normalizedDifference(["B8", "B4"]).rename(f"NDVI_{year}")
    enough_obs_10m = (clear_reflectance.select("B8").count()
                      .gte(MONITOR_MIN_CLEAR_OBSERVATIONS)
                      .unmask(0)
                      .toFloat()
                      .setDefaultProjection("EPSG:4326", None, 10))
    return ndvi_10m, enough_obs_10m, image_count


@app.post("/gee/monitor-parcel")
def monitor_parcel(data: ParcelMonitorInput) -> dict[str, Any]:
    """2019 vs 2024 summer NDVI differences at 300 m, not carbon-stock change."""
    try:
        initialize_earth_engine()
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    geojson = normalize_geojson(data.geometry)
    try:
        parcel = ee.Geometry(geojson)
        bounds = ee.Geometry.Rectangle(STUDY_BOUNDS)
        if not bool(bounds.contains(right=parcel, maxError=1).getInfo()):
            raise HTTPException(
                status_code=422,
                detail="Parcelle hors de la zone Rif/Chefchaouen autorisée.",
            )
        area_ha = float(parcel.area(maxError=1).divide(10000).getInfo())
        if not (math.isfinite(area_ha) and 0 < area_ha <= MAX_PARCEL_AREA_HA):
            raise HTTPException(
                status_code=422,
                detail=f"Surface invalide ou supérieure à {MAX_PARCEL_AREA_HA:.0f} ha.",
            )

        ndvi19_10m, quality19_10m, count19 = _summer_ndvi_and_quality(parcel, 2019)
        ndvi24_10m, quality24_10m, count24 = _summer_ndvi_and_quality(parcel, 2024)
        # Pair 2019/2024 over precisely the same cloud-valid 10 m subpixels.
        common_10m = (quality19_10m.And(quality24_10m)
                      .And(ndvi19_10m.mask().gt(0))
                      .And(ndvi24_10m.mask().gt(0))
                      .unmask(0)
                      .toFloat()
                      .setDefaultProjection("EPSG:4326", None, 10))
        paired_coverage_300m = common_10m.reduceResolution(
            reducer=ee.Reducer.mean(), maxPixels=4096
        )
        valid_300m = paired_coverage_300m.gte(MONITOR_MIN_CLEAR_FRACTION)
        ndvi19_300m = (ndvi19_10m.updateMask(common_10m)
                       .reduceResolution(ee.Reducer.mean(), maxPixels=4096))
        ndvi24_300m = (ndvi24_10m.updateMask(common_10m)
                       .reduceResolution(ee.Reducer.mean(), maxPixels=4096))
        image_300m = (ee.Image.cat([ndvi19_300m, ndvi24_300m])
                      .updateMask(valid_300m)
                      .toFloat())
        carbon_proj = (ee.Image("WCMC/biomass_carbon_density/v1_0/2010")
                       .select("carbon_tonnes_per_ha").projection())
        sample = (image_300m.sample(
            region=parcel,
            projection=carbon_proj,
            dropNulls=False,
            geometries=True,
            tileScale=16,
        ).limit(MONITOR_MAX_GRID_SAMPLES + 1).getInfo())
        candidate_features = sample.get("features", [])
        if len(candidate_features) > MONITOR_MAX_GRID_SAMPLES:
            raise HTTPException(
                status_code=422,
                detail="Parcelle trop complexe pour un bilan intégral (limite de pixels atteinte).",
            )

        mode = "300m_grid_sampling"
        if candidate_features:
            try:
                summary = summarize_monitor_samples(
                    candidate_features, threshold=data.delta_threshold,
                )
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
        else:
            # Small-parcel fallback: compare the SAME cloud-valid 10 m subpixels
            # in both years, sampled for a parcel mean at 30 m. No percent map.
            mode = "small_parcel_mean_fallback_30m"
            common = (ee.Image.cat([ndvi19_10m, ndvi24_10m])
                      .updateMask(common_10m))
            aggregated = (common.reduceRegion(
                reducer=ee.Reducer.mean(),
                geometry=parcel,
                scale=30,
                tileScale=16,
                maxPixels=1e7,
                bestEffort=True,
            ).getInfo() or {})
            base, later = aggregated.get("NDVI_2019"), aggregated.get("NDVI_2024")
            if base is None or later is None:
                raise HTTPException(
                    status_code=422,
                    detail="Parcelle trop petite ou sans observations communes fiables en 2019/2024.",
                )
            delta = float(later) - float(base)
            category = classify_ndvi_delta(delta, data.delta_threshold)
            summary = {
                "sampled_grid_count": 0,
                "valid_pixel_count": 0,
                "invalid_pixel_count": 0,
                "valid_coverage_pct": None,
                "mean_ndvi_2019": round(float(base), 5),
                "mean_ndvi_2024": round(float(later), 5),
                "mean_delta_ndvi": round(delta, 5),
                "counts": None,
                "percentages": None,
                "alert": {"code": "DONNEES_LIMITEES", "label": "Parcelle sous-pixel : variation NDVI moyenne uniquement"},
                "parcel_mean_class": category,
                "pixels": [],
                "map": {"point_count": 0, "display_cap": 1200, "is_downsampled": False},
            }

        return {
            "method": "Comparaison estivale Sentinel-2 NDVI 2019 et 2024 (évaluation exploratoire)",
            "area_ha": round(area_ha, 4),
            "analysis_years": list(MONITOR_YEARS),
            "summer_window": "1 juin au 30 septembre (identique pour les deux années)",
            "s2_collection": "COPERNICUS/S2_SR_HARMONIZED",
            "s2_image_counts": {"2019": count19, "2024": count24},
            "s2_scene_cloud_filter_pct_lt": MONITOR_CLOUD_PERCENT,
            "scl_masked": True,
            "min_clear_observations_per_10m_pixel": MONITOR_MIN_CLEAR_OBSERVATIONS,
            "min_clear_subpixel_fraction_per_300m_cell": MONITOR_MIN_CLEAR_FRACTION,
            "grid": "WCMC 2010 reference projection; nominal 300 m sampling cells",
            "delta_threshold": data.delta_threshold,
            "extraction_mode": mode,
            **summary,
            "caveats": [
                "Les pourcentages représentent des fractions de pixels 300 m exploitables (centres), pas des superficies exactes pondérées.",
                "Les deux années sont comparées sur les mêmes sous-pixels 10 m avec au moins 2 observations claires par année (couverture commune >= 70 %).",
                "Une hausse de NDVI ne prouve pas un reboisement; une baisse ne confirme pas une déforestation.",
                "Les seuils ±0,10 NDVI et les règles d'alerte sont des heuristiques non calibrées localement.",
                "Les différences interannuelles peuvent refléter climat, sécheresse, phénologie, nuages résiduels ou interventions humaines.",
                "L'analyse NDVI 2019/2024 ne mesure pas le changement de stock de carbone et n'est pas un MRV certifié.",
                "La référence de l'estimateur carbone XGBoost V4 reste WCMC 2010; aucun crédit carbone n'est généré.",
            ],
        }
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Erreur Google Earth Engine lors de la comparaison NDVI : {exc}",
        ) from exc


# --- Améliorations Datathon (27/11/2026) : incertitude, scénarios, carte de changement ---

@app.get("/validation/summary")
def validation_summary() -> dict[str, Any]:
    """Spatial-CV metrics, benchmark and ablation as recorded in model_metadata_v4.json."""
    if not metadata:
        raise HTTPException(status_code=503, detail="Métadonnées du modèle non chargées.")
    return {
        "model_version": metadata.get("model_version"),
        "validation_method": metadata.get("validation_method"),
        "target": metadata.get("target"),
        "target_source": metadata.get("target_source"),
        "target_unit": metadata.get("target_unit"),
        "training_resolution_m": metadata.get("training_resolution_m"),
        "spatial_resolution_m": metadata.get("spatial_resolution_m"),
        "valid_rows": metadata.get("valid_rows"),
        "spatial_blocks": metadata.get("spatial_blocks"),
        "metrics": metadata.get("metrics"),
        "benchmark": metadata.get("benchmark"),
        "ablation_study": metadata.get("ablation_study"),
        "note": (
            "r2 = R² poolé out-of-fold ; fold_r2_mean/std = moyenne et écart-type des 5 folds. "
            "Les deux sont affichés séparément pour éviter toute confusion."
        ),
    }


@app.get("/uncertainty/metadata")
def uncertainty_metadata() -> dict[str, Any]:
    """Calibration artifact driving the P10-P90 intervals (provisional until OOF export)."""
    return load_calibration()


@app.post("/scenarios/evaluate")
def scenarios_evaluate(data: ScenarioInput) -> dict[str, Any]:
    """Theoretical economic scenarios (restoration / conservation / agroforestry).

    Results are simulations tied to the caller's assumptions: no certified
    credit, no removal claim for avoided losses, costs in MAD supplied by user.
    """
    payload = data.model_dump(exclude_none=True)
    try:
        return evaluate_scenario(payload)
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/scenarios/parameters")
def scenarios_parameters() -> dict[str, Any]:
    """Parameter registry: unit, source and assumption type for each economic input."""
    return {"scenario_types": list(SCENARIO_TYPES), "parameters": PARAMETER_REGISTRY}


@app.post("/gee/change-map")
def change_map(data: ParcelMonitorInput) -> dict[str, Any]:
    """Classified 2019-2024 change map (improved / degraded / stable / no-data).

    Reuses the exploratory NDVI monitoring extraction, then attaches indicative
    per-class areas (1 valid 300 m pixel = 1 nominal 9 ha cell). NDVI change is
    not a carbon-stock change.
    """
    monitor = monitor_parcel(data)
    try:
        return change_map_result(monitor)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


# ---------------------------------------------------------------------------
# SYMBIOSE-TTA 2.0 — six vision modules (twin, fire risk, evolution,
# reforestation, marketplace concept, smart MRV)
# ---------------------------------------------------------------------------
from digital_twin import build_digital_twin  # noqa: E402
from fire_risk import assess_fire_risk  # noqa: E402
from carbon_evolution import build_carbon_evolution  # noqa: E402
from reforestation import identify_priority_zones, simulate_reforestation  # noqa: E402
from marketplace import build_project_sheet, list_concept_projects  # noqa: E402
from mrv import build_mrv_record  # noqa: E402

_V2_METADATA = json.loads((BASE_DIR / "model_metadata_v4.json").read_text(encoding="utf-8"))
_V2_CALIBRATION = json.loads((BASE_DIR / "uncertainty_calibration_v4.json").read_text(encoding="utf-8"))


class FireRiskInput(BaseModel):
    indicators: dict[str, Any]
    season: str = "summer"


class TwinInput(BaseModel):
    parcel_label: str
    geometry: dict[str, Any] | None = None
    carbon: dict[str, Any] | None = None
    monitor: dict[str, Any] | None = None
    carbon_provenance: dict[str, str] | None = None
    monitor_provenance: dict[str, str] | None = None


class EvolutionInput(BaseModel):
    carbon: dict[str, Any] | None = None
    monitor: dict[str, Any] | None = None


class ReforestationInput(BaseModel):
    carbon: dict[str, Any]
    monitor: dict[str, Any] | None = None
    max_zones: int = Field(default=5, ge=1, le=50)
    duration_years: float = Field(default=20.0, gt=0, le=100)
    survival_rate: float = Field(default=0.7, gt=0, le=1)
    sequestration_rate_t_c_ha_year: float = Field(default=1.0, ge=0)
    baseline_rate_t_c_ha_year: float = Field(default=0.0, ge=0)
    setup_cost_mad_ha: float = Field(default=0.0, ge=0)
    maintenance_cost_mad_ha_year: float = Field(default=0.0, ge=0)
    fixed_cost_mad: float = Field(default=0.0, ge=0)


class MarketplaceSheetInput(BaseModel):
    parcel_label: str
    twin: dict[str, Any]


class MarketplaceCatalogueInput(BaseModel):
    twins: list[dict[str, Any]]


class MRVInput(BaseModel):
    parcel_label: str
    geometry: dict[str, Any] | None = None
    carbon: dict[str, Any] | None = None
    monitor: dict[str, Any] | None = None
    carbon_provenance: dict[str, str] | None = None
    monitor_provenance: dict[str, str] | None = None


@app.post("/risk/fire")
def risk_fire(data: FireRiskInput) -> dict[str, Any]:
    """Heuristic fire RISK (hazard/exposure/vulnerability), never a fire probability."""
    return assess_fire_risk(data.indicators, season=data.season)


@app.post("/twin/build")
def twin_build(data: TwinInput) -> dict[str, Any]:
    """Assemble the per-parcel Forest Digital Twin (all sections labelled)."""
    return build_digital_twin(data.parcel_label, data.geometry, data.carbon, data.monitor,
                              data.carbon_provenance, data.monitor_provenance)


@app.post("/evolution/carbon")
def evolution_carbon(data: EvolutionInput) -> dict[str, Any]:
    """Carbon evolution: only time-consistent EE-verifiable points, no invented series."""
    return build_carbon_evolution(data.carbon, data.monitor)


@app.post("/reforestation/simulate")
def reforestation_simulate(data: ReforestationInput) -> dict[str, Any]:
    """Priority zones + theoretical restoration scenario (decision support)."""
    payload = data.model_dump(exclude_none=True)
    carbon = payload.pop("carbon")
    monitor = payload.pop("monitor", None)
    try:
        return simulate_reforestation(carbon, monitor, **payload)
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/marketplace/sheet")
def marketplace_sheet(data: MarketplaceSheetInput) -> dict[str, Any]:
    """Concept project sheet — CONCEPT / NON TRANSACTIONNEL, no credit claims."""
    return build_project_sheet(data.parcel_label, data.twin)


@app.post("/marketplace/catalogue")
def marketplace_catalogue(data: MarketplaceCatalogueInput) -> dict[str, Any]:
    """Concept catalogue of project sheets (status project_proposal only)."""
    return list_concept_projects(data.twins)


@app.post("/mrv/record")
def mrv_record(data: MRVInput) -> dict[str, Any]:
    """Smart MRV per-parcel record (ICVCM alignment; Verra VM0047 as future candidate)."""
    return build_mrv_record(data.parcel_label, data.geometry, data.carbon, data.monitor,
                            data.carbon_provenance, data.monitor_provenance,
                            model_metadata=_V2_METADATA, calibration=_V2_CALIBRATION)


class HcpContextInput(BaseModel):
    preset_id: str | None = None
    geometry: dict[str, Any] | None = None


@app.post("/hcp/context")
def hcp_context_endpoint(data: HcpContextInput) -> dict[str, Any]:
    """Official HCP commune-level context (multidimensional poverty 2014/2024).

    Scope: preset parcels (documented precomputed join) or any arbitrary
    polygon (real dynamic spatial join against OSM commune boundaries,
    data/hcp/processed/osm_communes_study_zone.geojson). Communes without an
    available OSM boundary are reported as uncovered, never guessed.
    """
    from hcp_context import get_parcel_context, get_parcel_context_dynamic, HCP_SOURCE
    if data.geometry:
        try:
            return get_parcel_context_dynamic(data.geometry)
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"Géométrie invalide : {exc}") from exc
    if not data.preset_id:
        raise HTTPException(
            status_code=400,
            detail=("preset_id ou geometry requis : jointure spatiale documentée "
                    "(presets, data/hcp/commune_mapping.json) ou dynamique "
                    "(polygone arbitraire × limites OSM)."),
        )
    ctx = get_parcel_context(data.preset_id)
    if ctx is None:
        raise HTTPException(status_code=404, detail=f"Aucune commune HCP associée à '{data.preset_id}'.")
    return ctx


@app.get("/hcp/source")
def hcp_source() -> dict[str, Any]:
    """Provenance of the official HCP dataset used by /hcp/context."""
    from hcp_context import HCP_SOURCE
    return HCP_SOURCE
