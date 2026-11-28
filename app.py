"""Streamlit frontend for SYMBIOSE-TTA V4 parcel-based carbon estimation."""
from __future__ import annotations

import json
import math
import os
from typing import Any

import folium
import pandas as pd
import requests

_API_SESSION = requests.Session()
_API_SESSION.trust_env = False  # never route localhost API calls through a proxy (Streamlit Cloud)

import streamlit as st
from folium.plugins import Draw
from branca.element import Element
from carbon_heatmap import add_carbon_heatmap, add_uncertainty_layer, geometry_bounds
from vegetation_monitor import add_vegetation_change_layer, CHANGE_CLASSES
from change_detection import area_stats
from streamlit_folium import st_folium
from datetime import datetime, timezone
from pathlib import Path
from demo_support import (
    PRESETS, load_live_result, load_demo_result, save_live_result, provenance_label,
)
from pitch_charts import validation_chart, importance_chart
from report_export import summary_csv, pixels_csv, pdf_report
from hcp_context import all_parcels_context, get_parcel_context_dynamic, HCP_SOURCE

PROJECT_DIR = Path(__file__).resolve().parent


_API_DIAG: dict = {}


def _ensure_local_api(base_url: str) -> None:
    """Single-service hosting (HF Spaces, Streamlit Cloud, Render): spawn the
    FastAPI backend next to Streamlit when it is not already reachable."""
    if not base_url.startswith("http://127.0.0.1") and not base_url.startswith("http://localhost"):
        return
    import socket
    import sys
    import threading
    import time

    port = int(base_url.rsplit(":", 1)[-1])
    try:
        r = _API_SESSION.get(f"{base_url}/health", timeout=2)
        _API_DIAG["initial_health"] = r.status_code
        return
    except requests.RequestException as exc:
        _API_DIAG["initial_health_error"] = f"{type(exc).__name__}: {exc}"
    sock = socket.socket()
    sock.settimeout(3)
    try:
        sock.connect(("127.0.0.1", port))
        _API_DIAG["port_open"] = True
    except OSError as exc:
        _API_DIAG["port_open"] = False
        _API_DIAG["port_error"] = str(exc)
    finally:
        sock.close()

    def _serve() -> None:
        try:
            _API_DIAG["thread"] = "importing"
            import uvicorn
            from api import app as _api_app
            _API_DIAG["thread"] = "serving"
            uvicorn.run(_api_app, host="127.0.0.1", port=port, log_level="warning")
        except Exception:
            import traceback
            _API_DIAG["thread_error"] = traceback.format_exc()[-1500:]
            print("[symbiose] in-process API thread failed:", file=sys.stderr)
            traceback.print_exc()

    threading.Thread(target=_serve, daemon=True, name="symbiose-api").start()
    for _ in range(90):
        try:
            _API_SESSION.get(f"{base_url}/health", timeout=2)
            _API_DIAG["final"] = "healthy"
            return
        except requests.RequestException as exc:
            _API_DIAG["final_error"] = f"{type(exc).__name__}"
            time.sleep(1)
    print("[symbiose] local API did not become healthy within 90s", file=sys.stderr)


def _load_gee_service_account_from_secrets() -> None:
    """Expose a GEE service account stored in Streamlit secrets to the API via env,
    so hosted instances can run live Earth Engine with no credential file in the repo."""
    if os.getenv("SYMBIOSE_GEE_SA_KEY_JSON") or os.getenv("SYMBIOSE_GEE_SA_KEY_PATH"):
        return
    try:
        table = st.secrets.get("gee_service_account")
    except Exception:
        return
    if not table:
        return
    try:
        os.environ["SYMBIOSE_GEE_SA_KEY_JSON"] = json.dumps(dict(table))
    except Exception:
        pass


_load_gee_service_account_from_secrets()

_DEFAULT_API_URL = os.getenv("SYMBIOSE_API_URL", "http://127.0.0.1:8000")
_ensure_local_api(_DEFAULT_API_URL)

st.set_page_config(
    page_title="SYMBIOSE-TTA | Carbon Estimator V4",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      h1 {color: #1b4f41; font-weight: 650; letter-spacing: 0.2px;}
      h2, h3 {color: #23564a;}
      div[data-testid="stMetric"] {background: #f4f7f6; padding: 12px; border-radius: 8px; border: 1px solid #dde5e1;}
      div[data-testid="stMetricValue"] {font-size: 1.45rem; white-space: normal; overflow: visible;}
      div[data-testid="stMetricValue"] > div {white-space: normal; overflow: visible; text-overflow: clip; overflow-wrap: anywhere;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("SYMBIOSE-TTA — V4")
def _offline_label_enabled(api_base: str) -> bool:
    """True when this instance can only serve precomputed results:
    explicit flag (env or st.secrets), or the API answers but GEE is not live."""
    if os.getenv("SYMBIOSE_OFFLINE_LABEL") == "1":
        return True
    try:
        if str(st.secrets.get("SYMBIOSE_OFFLINE_LABEL", "")) == "1":
            return True
    except Exception:
        pass
    try:
        health = _API_SESSION.get(f"{api_base}/gee/health", timeout=20).json()
        return not bool(health.get("gee_ready"))
    except Exception:
        return False


if _offline_label_enabled(_DEFAULT_API_URL):
    st.warning(
        "PRÉCALCULÉ — NON LIVE : cette instance hébergée n'est pas connectée à Google Earth Engine. "
        "Les parcelles de démonstration affichent des résultats GEE réels enregistrés le 28/11/2026 (cache horodaté) ; "
        "toute nouvelle extraction satellite est désactivée."
    )


st.subheader("Estimation géospatiale multi-capteurs du stock de carbone forestier (300 m)")
st.caption(
    "Dessinez une parcelle dans la zone d'étude Rif/Chefchaouen. Google Earth Engine extrait "
    "30 variables (Sentinel-2 saisonnier & Red-Edge, Radar Sentinel-1, SRTM, ESA WorldCover, Climat & Canopée 3D (Meta)), "
    "puis XGBoost V4 estime le stock de carbone."
)

with st.sidebar:
    st.header("Connexion aux services")
    api_base_url = st.text_input(
        "Adresse du Backend FastAPI",
        value=os.getenv("SYMBIOSE_API_URL", "http://127.0.0.1:8000"),
    ).strip().rstrip("/")
    st.divider()
    st.caption("Zone d'étude (Rif / TTA)")
    st.code("Lon: -5.8 à -4.5\nLat: 34.7 à 35.5", language="text")
    if st.button("Vérifier les services", use_container_width=True):
        try:
            api_health = _API_SESSION.get(f"{api_base_url}/health", timeout=8).json()
            gee_health = _API_SESSION.get(f"{api_base_url}/gee/health", timeout=45).json()
            if api_health.get("model_loaded"):
                st.success(
                    f"FastAPI & XGBoost prêts ({api_health.get('model_version', 'V4')} — "
                    f"{api_health.get('feature_count', 30)} variables)."
                )
            else:
                st.error(f"Modèle XGBoost indisponible : {api_health.get('detail')}")
            if gee_health.get("gee_ready"):
                st.success("Google Earth Engine est connecté.")
            else:
                st.warning(gee_health.get("detail", "Earth Engine indisponible."))
        except requests.RequestException as exc:
            st.error(f"Backend inaccessible : {exc}")

map_tab, manual_tab, scenarios_tab, twin_tab, info_tab, pitch_tab = st.tabs(
    ["Parcelle sur la carte", "Simulation manuelle (V4)", "Scénarios économiques",
     "Vision 2.0 — Jumeau & MRV", "Méthodologie & Benchmark", "Jury Pack & Graphiques"]
)

with map_tab:
    st.markdown("### 1. Sélectionner votre parcelle")
    st.write(
        "Utilisez l'outil **polygone** ou **rectangle** en haut à gauche de la carte. "
        "Dessinez le contour complet de la parcelle dans le cadre bleu, puis cliquez sur « Estimer le stock de carbone »."
    )

    if "symbiose_selected_geometry" not in st.session_state:
        st.session_state.symbiose_selected_geometry = None
    if "symbiose_parcel_result" not in st.session_state:
        st.session_state.symbiose_parcel_result = None
    if "symbiose_result_geometry" not in st.session_state:
        st.session_state.symbiose_result_geometry = None
    if "symbiose_monitor_result" not in st.session_state:
        st.session_state.symbiose_monitor_result = None
    if "symbiose_monitor_geometry" not in st.session_state:
        st.session_state.symbiose_monitor_geometry = None
    if "symbiose_map_epoch" not in st.session_state:
        st.session_state.symbiose_map_epoch = 0
    for field in ("symbiose_carbon_provenance", "symbiose_monitor_provenance", "symbiose_selected_preset"):
        if field not in st.session_state:
            st.session_state[field] = None

    st.markdown("### Parcelles pilotes & exports (TTA)")
    st.caption(
        "Les parcelles prédéfinies sont des rectangles indicatifs proches des lieux nommés : "
        "elles ne correspondent pas aux limites officielles des sites."
    )
    preset_id = st.selectbox(
        "Parcelle prédéfinie",
        options=[""] + list(PRESETS),
        format_func=lambda key: PRESETS[key]["label"] if key else "Aucune - dessin libre",
        key="symbiose_preset_choice",
    )
    if preset_id:
        st.caption(PRESETS[preset_id]["description"])
    chooser_col, synthetic_col, cache_col = st.columns([2, 3, 2])
    with chooser_col:
        apply_preset = st.button("Charger cette parcelle", disabled=not bool(preset_id), use_container_width=True)
    with synthetic_col:
        synthetic_demo = st.checkbox(
            "Autoriser la simulation synthétique hors connexion",
            value=False,
            help="Valeurs fictives sans extraction GEE ; la simulation est toujours signalée dans les cartes et exports.",
        )
    with cache_col:
        reuse_cache = st.checkbox(
            "Réutiliser l'ancien cache GEE", value=True,
            help="Copie d'une réponse GEE réelle déjà obtenue, horodatée et liée à la même géométrie.",
        )
    if apply_preset:
        st.session_state.symbiose_selected_geometry = PRESETS[preset_id]["geometry"]
        st.session_state.symbiose_selected_preset = preset_id
        for name in ("symbiose_parcel_result", "symbiose_result_geometry",
                     "symbiose_monitor_result", "symbiose_monitor_geometry",
                     "symbiose_carbon_provenance", "symbiose_monitor_provenance"):
            st.session_state[name] = None
        st.session_state.symbiose_map_epoch += 1
        st.rerun()

    fast_col, offline_col = st.columns(2)
    with fast_col:
        fast_synthetic = st.button(
            "Charger la simulation instantanée (2 analyses)",
            disabled=not (synthetic_demo and st.session_state.symbiose_selected_preset),
            use_container_width=True,
        )
    with offline_col:
        fast_cache = st.button(
            "Charger le cache GEE existant (sans connexion)",
            disabled=st.session_state.symbiose_selected_geometry is None,
            use_container_width=True,
        )
    if fast_synthetic:
        chosen = st.session_state.symbiose_selected_preset
        geom = st.session_state.symbiose_selected_geometry
        if chosen and geom:
            for kind, result_key, geo_key, provenance_key in (
                ("carbon", "symbiose_parcel_result", "symbiose_result_geometry", "symbiose_carbon_provenance"),
                ("monitor", "symbiose_monitor_result", "symbiose_monitor_geometry", "symbiose_monitor_provenance"),
            ):
                fixture = load_demo_result(chosen, kind, geom, threshold=0.10)
                if fixture:
                    st.session_state[result_key], st.session_state[provenance_key] = fixture
                    st.session_state[geo_key] = geom
            st.rerun()
    if fast_cache:
        geom = st.session_state.symbiose_selected_geometry
        hits = 0
        for kind, result_key, geo_key, provenance_key in (
            ("carbon", "symbiose_parcel_result", "symbiose_result_geometry", "symbiose_carbon_provenance"),
            ("monitor", "symbiose_monitor_result", "symbiose_monitor_geometry", "symbiose_monitor_provenance"),
        ):
            found = load_live_result(kind, geom, threshold=0.10)
            if found:
                st.session_state[result_key], st.session_state[provenance_key] = found
                st.session_state[geo_key] = geom
                hits += 1
        if hits:
            st.rerun()
        st.warning("Aucun cache GEE authentique trouvé pour cette géométrie et le seuil NDVI 0,10.")

    if any((st.session_state.get(field) or {}).get("origin") == "synthetic_fixture" for field in
           ("symbiose_carbon_provenance", "symbiose_monitor_provenance")):
        st.error("Mode simulation synthétique : la carte et les chiffres sont fictifs et ne proviennent pas de Google Earth Engine.")
    elif any((st.session_state.get(field) or {}).get("origin") == "cache_gee" for field in
             ("symbiose_carbon_provenance", "symbiose_monitor_provenance")):
        st.warning("Mode cache : résultats GEE enregistrés précédemment, sans actualisation satellite.")

    # ---- Contexte socio-territorial : statistiques officielles HCP (commune) ----
    with st.expander("Contexte socio-territorial — Données HCP (pauvreté multidimensionnelle)", expanded=False):
        st.caption(
            f"**{HCP_SOURCE['label']}** — {HCP_SOURCE['publisher']}, « {HCP_SOURCE['name']} ». "
            f"Unité : {HCP_SOURCE['unit']} · années de référence : 2014 et 2024. "
            f"[Source officielle]({HCP_SOURCE['page_url']}) — provenance et méthode : `data/hcp/README.md`."
        )
        _selected = st.session_state.get("symbiose_selected_geometry")
        if _selected is not None:
            _dyn = get_parcel_context_dynamic(_selected)
            if _dyn["communes"]:
                dyn_rows = []
                for _c in _dyn["communes"]:
                    _m = _c["indicators"]["metrics"] if _c.get("indicators") else None
                    dyn_rows.append({
                        "Commune HCP": _c["commune_name"].replace("Commune de ", "").replace("Commune d'", ""),
                        "Recouvrement": f"{_c['overlap_pct']:.0f} %",
                        "Taux pauvreté 2014": f"{_m['poverty_rate_pct']['value_2014']:.1f} %" if _m else "pas de ligne HCP",
                        "Taux pauvreté 2024": f"{_m['poverty_rate_pct']['value_2024']:.1f} %" if _m else "pas de ligne HCP",
                        "Δ 2014→2024": f"{_m['poverty_rate_pct']['delta_2014_2024']:+.1f} pts" if _m else "—",
                        "MPI 2024": f"{_m['mpi']['value_2024']:.4f}" if _m else "—",
                        "Vulnérabilité 2024": f"{_m['vulnerability_rate_pct']['value_2024']:.1f} %" if _m else "—",
                    })
                st.markdown("**Parcelle sélectionnée — jointure spatiale dynamique (temps réel)**")
                st.dataframe(pd.DataFrame(dyn_rows), use_container_width=True, hide_index=True)
            if _dyn["uncovered_pct"] > 0:
                st.warning(
                    f"{_dyn['uncovered_pct']:.0f} % de la parcelle tombe en dehors des limites communales "
                    "OpenStreetMap disponibles (lacune documentée dans `data/hcp/osm_boundaries_provenance.json`) "
                    "— commune indéterminée pour cette partie, aucune valeur n'est extrapolée."
                )
            if not _dyn["communes"]:
                st.info("Aucune commune avec limite OSM disponible ne recouvre cette parcelle — "
                        "aucune association n'est devinée.")
            st.caption(
                "Jointure spatiale réelle : polygone dessiné × limites communales OpenStreetMap (ODbL), "
                "recouvrement surfacique ; chaque commune affichée séparément, jamais moyennée. "
                f"Couverture : {_dyn['boundary_coverage']['matched']} communes de la zone avec limite OSM, "
                f"{_dyn['boundary_coverage']['unmatched']} sans (lacune OpenStreetMap documentée)."
            )
            st.divider()
            st.markdown("**Parcelles pilotes (rectangles indicatifs)**")
        hcp_rows = []
        for _pid, _ctx in all_parcels_context().items():
            _label = PRESETS[_pid]['label'].split(' — ')[0]
            for _c in _ctx["communes"]:
                _m = _c["metrics"]
                hcp_rows.append({
                    "Parcelle (indicative)": _label,
                    "Commune HCP": _c["commune_name"].replace("Commune de ", "").replace("Commune d'", ""),
                    "Recouvrement": f"{_c['overlap_pct']:.0f} %",
                    "Taux pauvreté 2014": f"{_m['poverty_rate_pct']['value_2014']:.1f} %",
                    "Taux pauvreté 2024": f"{_m['poverty_rate_pct']['value_2024']:.1f} %",
                    "Δ 2014→2024": f"{_m['poverty_rate_pct']['delta_2014_2024']:+.1f} pts",
                    "MPI 2024": f"{_m['mpi']['value_2024']:.4f}",
                    "Vulnérabilité 2024": f"{_m['vulnerability_rate_pct']['value_2024']:.1f} %",
                })
        st.dataframe(pd.DataFrame(hcp_rows), use_container_width=True, hide_index=True)
        st.caption(
            "Indicateur statistique communal publié par le HCP. Il décrit le contexte socio-territorial "
            "des habitants de la commune et **non** les conditions socio-économiques des utilisateurs ou "
            "propriétaires de la parcelle forestière — jamais une mesure de pauvreté par pixel. "
            "Association parcelle ↔ commune : jointure spatiale documentée des rectangles indicatifs "
            "(limites communales OpenStreetMap) ; chaque commune concernée est affichée séparément, "
            "sans moyenne pondérée. Ces indicateurs ne sont pas des variables du modèle XGBoost V4."
        )

    parcel_map = folium.Map(
        location=[35.1706, -5.2676],
        zoom_start=10,
        tiles="OpenStreetMap",
        control_scale=True,
    )
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Tiles © Esri",
        name="Imagerie satellite",
        overlay=False,
        control=True,
    ).add_to(parcel_map)
    # Keep provenance visible even in a screenshot cropped to the Folium canvas.
    result_origins = {
        (st.session_state.get(key) or {}).get("origin")
        for key in ("symbiose_carbon_provenance", "symbiose_monitor_provenance")
    }
    if "synthetic_fixture" in result_origins:
        parcel_map.get_root().html.add_child(Element(
            '<div style="position:fixed;z-index:9999;top:12px;right:60px;'
            'background:#8a2f2f;color:white;padding:7px 11px;border-radius:4px;'
            'font:600 12px Arial;">SIMULATION SYNTHÉTIQUE — données fictives</div>'
        ))
    elif "cache_gee" in result_origins:
        parcel_map.get_root().html.add_child(Element(
            '<div style="position:fixed;z-index:9999;top:12px;right:60px;'
            'background:#7a5a1e;color:white;padding:7px 11px;border-radius:4px;'
            'font:600 12px Arial;">Cache GEE — données non actualisées</div>'
        ))

    folium.Rectangle(
        bounds=[[34.7, -5.8], [35.5, -4.5]],
        color="#2e9bf5",
        weight=2,
        fill=False,
        tooltip="Limite de la zone d'étude (Rif / Chefchaouen)",
    ).add_to(parcel_map)

    selected_geometry = st.session_state.symbiose_selected_geometry
    mapped_result = st.session_state.symbiose_parcel_result
    has_current_result = (
        selected_geometry is not None
        and st.session_state.symbiose_result_geometry == selected_geometry
        and isinstance(mapped_result, dict)
    )
    if has_current_result:
        # Heatmap points are centres of 300 m samples, not a finer-resolution raster.
        add_carbon_heatmap(parcel_map, mapped_result.get("pixels") or [], parcel_geometry=selected_geometry)
        cal = {}
        try:
            import json as _json
            cal = _json.loads((PROJECT_DIR / "uncertainty_calibration_v4.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            cal = {}
        add_uncertainty_layer(parcel_map, mapped_result.get("pixels") or [], cal.get("q10"), cal.get("q90"))
    monitor_result = st.session_state.symbiose_monitor_result
    has_current_monitor = (
        selected_geometry is not None
        and st.session_state.symbiose_monitor_geometry == selected_geometry
        and isinstance(monitor_result, dict)
    )
    if has_current_monitor:
        add_vegetation_change_layer(parcel_map, monitor_result.get("pixels") or [])

    if selected_geometry:
        folium.GeoJson(
            {"type": "Feature", "properties": {"name": "Parcelle sélectionnée"}, "geometry": selected_geometry},
            name="Parcelle sélectionnée",
            style_function=lambda _feature: {
                "color": "#00d084",
                "weight": 3,
                "fillColor": "#00d084",
                "fillOpacity": 0.06,
            },
        ).add_to(parcel_map)
        if has_current_result or has_current_monitor:
            bounds = geometry_bounds(selected_geometry)
            if bounds and bounds[0] != bounds[1]:
                parcel_map.fit_bounds(bounds, padding=(28, 28), max_zoom=14)

    Draw(
        export=False,
        position="topleft",
        draw_options={
            "polyline": False,
            "polygon": True,
            "rectangle": True,
            "circle": False,
            "circlemarker": False,
            "marker": False,
        },
        edit_options={"edit": True, "remove": True},
    ).add_to(parcel_map)
    folium.LayerControl(collapsed=True).add_to(parcel_map)

    map_output = st_folium(
        parcel_map,
        height=540,
        use_container_width=True,
        returned_objects=["last_active_drawing"],
        key=f"symbiose_parcel_map_{st.session_state.symbiose_map_epoch}",
    )
    drawing = map_output.get("last_active_drawing") if map_output else None
    if drawing:
        geometry = drawing.get("geometry") if drawing.get("type") == "Feature" else drawing
        if geometry and geometry.get("type") in {"Polygon", "MultiPolygon"}:
            if geometry != st.session_state.symbiose_selected_geometry:
                st.session_state.symbiose_selected_geometry = geometry
                st.session_state.symbiose_parcel_result = None
                st.session_state.symbiose_result_geometry = None
                st.session_state.symbiose_monitor_result = None
                st.session_state.symbiose_monitor_geometry = None
                st.session_state.symbiose_selected_preset = None
                st.session_state.symbiose_carbon_provenance = None
                st.session_state.symbiose_monitor_provenance = None
                st.rerun()  # Remove outdated layers after a geometry change.

    selected_geometry = st.session_state.symbiose_selected_geometry
    if selected_geometry:
        st.success("Parcelle sélectionnée. Vous pouvez lancer l'extraction multi-capteurs V4.")
    else:
        st.info("Aucune parcelle sélectionnée pour le moment. Dessinez un polygone ou un rectangle sur la carte.")

    st.markdown("### 2. Analyses disponibles")
    st.caption(
        "Carbone V4 : estimation du stock. Suivi temporel : comparaison NDVI 2019/2024, "
        "indépendante de l'estimation du carbone."
    )
    ndvi_threshold = st.slider(
        "Seuil exploratoire de variation absolue NDVI (±)",
        min_value=0.02, max_value=0.30, value=0.10, step=0.01,
        help="Seuil de dépistage heuristique : il ne constitue pas une classification écologique validée.",
        key="symbiose_ndvi_threshold",
    )
    action_col, monitor_col, reset_col = st.columns([3, 3, 1])
    with action_col:
        estimate_parcel = st.button(
            "Estimer le stock de carbone (Earth Engine + XGBoost V4)",
            type="primary",
            use_container_width=True,
            disabled=selected_geometry is None,
        )
    with monitor_col:
        monitor_parcel = st.button(
            "Comparer le NDVI 2019–2024",
            use_container_width=True,
            disabled=selected_geometry is None,
        )
    with reset_col:
        clear_parcel = st.button("Effacer", use_container_width=True)

    if clear_parcel:
        st.session_state.symbiose_selected_geometry = None
        st.session_state.symbiose_parcel_result = None
        st.session_state.symbiose_result_geometry = None
        st.session_state.symbiose_monitor_result = None
        st.session_state.symbiose_monitor_geometry = None
        st.session_state.symbiose_selected_preset = None
        st.session_state.symbiose_carbon_provenance = None
        st.session_state.symbiose_monitor_provenance = None
        st.session_state.symbiose_map_epoch += 1  # Reset the Folium Draw widget itself.
        st.rerun()

    def run_live_or_fallback(kind: str, geometry: dict[str, Any], threshold: float = 0.10) -> None:
        """Call GEE first; on failure use only real matching cache or EXPLICIT synthetic fixture."""
        is_carbon = kind == "carbon"
        url = "/gee/predict-parcel" if is_carbon else "/gee/monitor-parcel"
        payload = {"geometry": geometry, "sample_pixels": 2000} if is_carbon else {
            "geometry": geometry, "delta_threshold": threshold,
        }
        result_key = "symbiose_parcel_result" if is_carbon else "symbiose_monitor_result"
        geo_key = "symbiose_result_geometry" if is_carbon else "symbiose_monitor_geometry"
        prov_key = "symbiose_carbon_provenance" if is_carbon else "symbiose_monitor_provenance"
        error_message = None
        try:
            response = _API_SESSION.post(f"{api_base_url}{url}", json=payload, timeout=240)
            response.raise_for_status()
            result = response.json()
            expected = "predicted_carbon_t_ha" if is_carbon else "mean_delta_ndvi"
            if not isinstance(result, dict) or expected not in result:
                raise ValueError("Réponse API sans métriques attendues")
            timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
            provenance = {"origin": "live_gee", "timestamp_utc": timestamp}
            try:
                provenance = save_live_result(kind, geometry, result, threshold=threshold)
            except (OSError, ValueError) as exc:
                st.warning(f"Réponse GEE obtenue, mais cache impossible à enregistrer : {exc}")
            st.session_state[result_key] = result
            st.session_state[geo_key] = geometry
            st.session_state[prov_key] = provenance
            st.rerun()
        except requests.HTTPError as exc:
            api_detail = None
            try:
                body = exc.response.json() if exc.response is not None else None
                if isinstance(body, dict):
                    api_detail = body.get("detail")
            except ValueError:
                api_detail = None
            error_message = f"{exc} — détail API : {api_detail}" if api_detail else str(exc)
        except (requests.RequestException, ValueError) as exc:
            error_message = str(exc)

        found = load_live_result(kind, geometry, threshold=threshold) if reuse_cache else None
        if found:
            st.session_state[result_key], st.session_state[prov_key] = found
            st.session_state[geo_key] = geometry
            st.warning(f"Service GEE inaccessible ({error_message}). Ancien cache authentique chargé.")
            st.rerun()

        chosen = st.session_state.symbiose_selected_preset
        synthetic = load_demo_result(chosen, kind, geometry, threshold=threshold) if synthetic_demo and chosen else None
        if synthetic:
            st.session_state[result_key], st.session_state[prov_key] = synthetic
            st.session_state[geo_key] = geometry
            st.error(f"Service GEE inaccessible ({error_message}). SIMULATION SYNTHÉTIQUE affichée à titre de démonstration.")
            st.rerun()
        st.error(f"Échec de l'analyse {'carbone' if is_carbon else 'NDVI'} ({error_message}). "
                 "Pas de réponse authentique en cache. Activez explicitement le mode synthétique pour la démo.")

    if estimate_parcel:
        with st.spinner("Analyse carbone V4 via Google Earth Engine..."):
            run_live_or_fallback("carbon", selected_geometry)

    if monitor_parcel:
        with st.spinner("Comparaison Sentinel-2 NDVI 2019 ↔ 2024 via Google Earth Engine..."):
            run_live_or_fallback("monitor", selected_geometry, threshold=ndvi_threshold)

    current_monitor = st.session_state.symbiose_monitor_result
    if has_current_monitor and isinstance(current_monitor, dict):
        st.divider()
        monitor_prov = st.session_state.symbiose_monitor_provenance
        if (monitor_prov or {}).get("origin") == "synthetic_fixture":
            st.error("SIMULATION SYNTHÉTIQUE (NDVI) : valeurs fictives, aucune observation satellite 2019/2024.")
        else:
            st.caption(f"Provenance NDVI : {provenance_label(monitor_prov)} | {(monitor_prov or {}).get('timestamp_utc', '')}")
        st.markdown("### Résultat du suivi temporel (2019 → 2024)")
        st.caption(
            "Sentinel-2 SR Harmonized | même saison : juin–septembre | "
            "différence absolue d'indice NDVI, pas un pourcentage relatif."
        )
        a, b, c = st.columns(3)
        a.metric("NDVI moyen · été 2019", f"{current_monitor['mean_ndvi_2019']:.3f}")
        b.metric("NDVI moyen · été 2024", f"{current_monitor['mean_ndvi_2024']:.3f}")
        c.metric("Variation moyenne ΔNDVI", f"{current_monitor['mean_delta_ndvi']:+.3f}")
        threshold_used = current_monitor.get("delta_threshold", 0.10)
        if abs(float(threshold_used) - float(ndvi_threshold)) > 1e-8:
            st.info("Le seuil affiché a changé. Relancez « Comparer NDVI » pour actualiser le résultat.")
        mode = current_monitor.get("extraction_mode")
        percentages = current_monitor.get("percentages")
        if mode == "300m_grid_sampling" and percentages:
            x, y, z = st.columns(3)
            x.metric("Pixels en baisse", f"{percentages['degradation_potentielle']:.1f} %")
            y.metric("Pixels stables", f"{percentages['stable']:.1f} %")
            z.metric("Pixels en hausse", f"{percentages['reverdissement_potentiel']:.1f} %")
            chart_rows = [
                {"Évolution": CHANGE_CLASSES[key]["label"], "Part des pixels valides (%)": pct}
                for key, pct in percentages.items()
            ]
            st.bar_chart(
                pd.DataFrame(chart_rows).set_index("Évolution"),
                horizontal=True,
                x_label="Proportion parmi les pixels exploitables (%)",
            )
            st.caption(
                f"{current_monitor['valid_pixel_count']} pixels valides parmi "
                f"{current_monitor['sampled_grid_count']} centres de grille analysés "
                f"(couverture exploitable : {current_monitor['valid_coverage_pct']:.1f} %). "
                "Pourcentages de pixels exploitables uniquement, non des surfaces exactes."
            )
            try:
                stats = area_stats(current_monitor)
                st.markdown("#### Carte de changement 2019–2024 — surfaces indicatives par classe")
                area_rows = [
                    ("Zones en hausse (améliorées)", stats["areas_ha"]["improved"], stats["percentages_of_valid_pixels"]["improved"]),
                    ("Zones stables", stats["areas_ha"]["stable"], stats["percentages_of_valid_pixels"]["stable"]),
                    ("Zones en baisse (dégradées)", stats["areas_ha"]["degraded"], stats["percentages_of_valid_pixels"]["degraded"]),
                    ("Sans données valides", stats["areas_ha"]["no_data"], stats["percentages_of_valid_pixels"]["no_data"]),
                ]
                st.dataframe(
                    pd.DataFrame(area_rows, columns=["Classe", "Surface indicative (ha)", "% des pixels valides"]),
                    hide_index=True, use_container_width=True,
                )
                st.caption(stats["note"])
            except ValueError:
                pass
            if current_monitor.get("map", {}).get("is_downsampled"):
                st.caption("La couche cartographique est allégée ; les statistiques portent sur tous les pixels valides.")
            st.caption("Sur la carte, activez la couche « Évolution NDVI 2019–2024 » pour inspecter chaque point.")
        else:
            st.info(
                "Parcelle trop petite pour une cartographie 300 m : seule la variation NDVI "
                "moyenne est calculée. Les pourcentages par classe ne seraient pas défendables."
            )
        alert = current_monitor.get("alert") or {}
        alert_code = alert.get("code", "")
        alert_label = alert.get("label", "")
        if alert_code == "ALERTE_DEGRADATION":
            st.error(f"Alerte automatique : {alert_label}")
        elif alert_code in ("VIGILANCE", "DONNEES_LIMITEES"):
            st.warning(f"Suivi automatique : {alert_label}")
        else:
            st.info(f"Suivi automatique : {alert_label}")
        st.caption(
            f"Seuil = ±{threshold_used:.2f} NDVI ; scènes Sentinel-2 2019/2024 : "
            f"{current_monitor['s2_image_counts']['2019']} / {current_monitor['s2_image_counts']['2024']}. "
            "Un indicateur NDVI ne prouve ni une déforestation ni un reboisement. "
            "La variation du carbone n'est pas calculée."
        )
        with st.expander("Méthode, limites et données du suivi temporel"):
            for item in current_monitor.get("caveats", []):
                st.write(f"• {item}")
            st.json(current_monitor)

    result: dict[str, Any] | None = st.session_state.symbiose_parcel_result
    if result:
        st.divider()
        carbon_prov = st.session_state.symbiose_carbon_provenance
        if (carbon_prov or {}).get("origin") == "synthetic_fixture":
            st.error("SIMULATION SYNTHÉTIQUE (carbone) : valeurs hypothétiques, aucune extraction GEE.")
        else:
            st.caption(f"Provenance carbone : {provenance_label(carbon_prov)} | {(carbon_prov or {}).get('timestamp_utc', '')}")
        st.markdown("### Résultats du stock de carbone (V4)")
        st.caption(
            f"Superficie calculée : **{result['area_ha']:,.2f} ha** | "
            f"Méthode : {result.get('method', '')}"
        )
        metric1, metric2, metric3 = st.columns(3)
        metric1.metric("Densité moyenne prédite", f"{result['predicted_carbon_t_ha']:,.2f} t C/ha")
        metric2.metric("Stock total estimé", f"{result['estimated_carbon_stock_t']:,.2f} t C")
        metric3.metric("Équivalent du stock en CO₂", f"{result['co2_stock_equivalent_t']:,.2f} t CO₂e")

        uncertainty = result.get("uncertainty") or {}
        reliability = result.get("reliability") or {}
        if uncertainty.get("available"):
            u1, u2, u3 = st.columns(3)
            u1.metric(f"Intervalle {uncertainty.get('level', 'P10-P90')} — densité",
                      f"{uncertainty['density_low']:,.2f} – {uncertainty['density_high']:,.2f} t C/ha")
            if uncertainty.get("stock_low_t") is not None:
                u2.metric("Stock total (bornes)",
                          f"{uncertainty['stock_low_t']:,.0f} – {uncertainty['stock_high_t']:,.0f} t C")
                u3.metric("CO₂e (bornes)",
                          f"{uncertainty['co2_low_t']:,.0f} – {uncertainty['co2_high_t']:,.0f} t CO₂e")
            if uncertainty.get("provisional") or not uncertainty.get("coverage_validated"):
                st.caption(
                    "Intervalle de prédiction empirique (calibration provisoire, couverture non validée "
                    "sur blocs spatiaux indépendants) — pas une garantie statistique à 80 %."
                )
            else:
                st.caption("Intervalle P10–P90 empirique, proportionnel à la densité prédite, calibré par validation spatiale imbriquée (couverture indépendante ≈ 82 %, domaine Rif).")
        elif "uncertainty" in result:
            st.caption("Intervalle d'incertitude non calculé pour ce résultat (calibration indisponible).")
        level = reliability.get("level")
        if level:
            level_label = {"eleve": "Élevée", "moyen": "Moyenne", "faible": "Faible"}.get(level, level)
            badge_text = f"Fiabilité relative de l'estimation : **{level_label}**"
            if level == "eleve":
                st.success(badge_text)
            elif level == "moyen":
                st.info(badge_text)
            else:
                st.error(badge_text)
            with st.expander("Pourquoi ce niveau de fiabilité ?"):
                for reason in reliability.get("reasons", []):
                    st.write(f"• {reason}")
                st.caption(reliability.get("note", "Indicateur relatif, pas une probabilité d'exactitude."))

        with st.expander("Comment lire ce résultat ?"):
            st.markdown(
                "**1. Densité de carbone (t C/ha)** : estimation du modèle XGBoost V4 du carbone **aérien** "
                "(cible NASA GEDI L4B, AGBC = 0,47 × AGBD), désagrégée à 300 m. Ce n'est pas une mesure de terrain "
                "et le carbone du sol/racinaire est exclu.\n\n"
                "**2. Stock total (t C)** : densité moyenne × superficie de la parcelle calculée par Earth Engine.\n\n"
                "**3. Équivalent CO₂ (t CO₂e)** : conversion stœchiométrique C × 44/12. Cela ne constitue **pas** "
                "un crédit carbone certifié ou vendable.\n\n"
                "**4. Intervalle P10–P90** : gamme empirique d'incertitude autour de l'estimation centrale. "
                "Calibration out-of-fold spatiale (table reconstruite) : couverture indépendante mesurée ≈ 82 % (IC95 80–84 %) sur blocs de test jamais vus, valable dans le domaine d'étude (Rif) seulement ; non garantie pour une parcelle isolée. "
                "Le P10–P90 « spatial » de l'encadré des 30 indicateurs décrit, lui, la variation **entre pixels** "
                "de la parcelle, ce n'est pas le même objet.\n\n"
                "**5. Fiabilité (élevée / moyenne / faible)** : indicateur relatif combinant la largeur de "
                "l'intervalle, la présence des variables dans le domaine d'entraînement et la qualité des données "
                "(couverture de pixels, nombre d'images satellites). Voir les raisons listées ci-dessus."
            )

        heatmap_meta = result.get("heatmap") or {}
        if heatmap_meta.get("available"):
            st.success(
                f"Carte thermique générée à partir de {heatmap_meta.get('point_count', 0)} "
                "centres de pixels 300 m. Activez « Valeurs par pixel 300 m » dans les couches "
                "de la carte pour afficher les prédictions individuelles."
            )
            if heatmap_meta.get("is_downsampled"):
                st.caption("Seule la visualisation est sous-échantillonnée, pas les statistiques du modèle.")
            st.caption(
                "La carte thermique est un lissage graphique, pas une mesure à résolution "
                "plus fine que 300 m. Les couleurs sont relatives à la parcelle."
            )
        else:
            st.info(
                "Pas de carte pixel par pixel : cette très petite parcelle utilise "
                "l'agrégation de secours à 30 m pour produire une seule estimation."
            )

        with st.expander("30 indicateurs extraits automatiquement (multi-capteurs, climat, canopée 3D)"):
            ind = result["mean_indicators"]
            rows = [
                ("Sentinel-2 Optique", "NDVI été", f"{ind['NDVI_summer']:.4f}"),
                ("Sentinel-2 Optique", "NDVI été (écart-type intra-300 m)", f"{ind['NDVI_summer_std']:.4f}"),
                ("Sentinel-2 Optique", "NDVI hiver", f"{ind['NDVI_winter']:.4f}"),
                ("Sentinel-2 Optique", "Delta NDVI (été − hiver)", f"{ind['NDVI_diff']:+.4f}"),
                ("Sentinel-2 Red-Edge", "NDRE été (B8A / B5)", f"{ind['NDRE_summer']:.4f}"),
                ("Sentinel-2 Optique", "EVI été", f"{ind['EVI_summer']:.4f}"),
                ("Sentinel-2 Optique", "NDWI été", f"{ind['NDWI_summer']:.4f}"),
                ("Sentinel-2 Optique", "NDMI été (humidité)", f"{ind['NDMI_summer']:.4f}"),
                ("Sentinel-2 Optique", "NBR été (structure)", f"{ind['NBR_summer']:.4f}"),
                ("Sentinel-1 Radar SAR", "VV (dB)", f"{ind['VV']:.2f} dB"),
                ("Sentinel-1 Radar SAR", "VH (dB)", f"{ind['VH']:.2f} dB"),
                ("Sentinel-1 Radar SAR", "VH − VV (dB)", f"{ind['VH_minus_VV']:.2f} dB"),
                ("SRTM Topographie", "Elevation (m)", f"{ind['Elevation']:.1f} m"),
                ("SRTM Topographie", "Rugosité / Elevation std (m)", f"{ind['Elevation_std']:.1f} m"),
                ("SRTM Topographie", "Slope (°)", f"{ind['Slope']:.2f} °"),
                ("SRTM Topographie", "Aspect (sin / cos)", f"{ind['Aspect_sin']:.3f} / {ind['Aspect_cos']:.3f}"),
                ("ESA WorldCover", "Fraction Forêt", f"{ind['Forest_Frac'] * 100:.1f} %"),
                ("ESA WorldCover", "Fraction Arbustes", f"{ind['Shrub_Frac'] * 100:.1f} %"),
                ("ESA WorldCover", "Fraction Prairies (Grass)", f"{ind['Grass_Frac'] * 100:.1f} %"),
                ("ESA WorldCover", "Fraction Cultures (Crop)", f"{ind['Crop_Frac'] * 100:.1f} %"),
                ("ESA WorldCover", "Fraction Sol nu (Bare)", f"{ind['Bare_Frac'] * 100:.1f} %"),
                ("WorldClim Climat", "Température annuelle moyenne", f"{ind['Temp_Annual']:.2f} °C"),
                ("WorldClim Climat", "Saisonnalité thermique (BIO04/100)", f"{ind['Temp_Seasonality']:.2f}"),
                ("WorldClim Climat", "Précipitations annuelles", f"{ind['Precip_Annual']:.0f} mm/an"),
                ("WorldClim Climat", "Saisonnalité pluviométrique (BIO15)", f"{ind['Precip_Seasonality']:.1f}"),
                ("Meta Canopée 3D", "Hauteur moyenne de canopée", f"{ind['Meta_H_mean']:.2f} m"),
                ("Meta Canopée 3D", "Hauteur de canopée (écart-type)", f"{ind['Meta_H_std']:.2f} m"),
                ("Meta Canopée 3D", "Hauteur de canopée dominante (P90)", f"{ind['Meta_H_p90']:.2f} m"),
                ("Meta Canopée 3D", "Fraction arborée ≥ 2 m", f"{ind['Meta_Tree_Frac'] * 100:.1f} %"),
            ]
            st.dataframe(
                pd.DataFrame(rows, columns=["Source", "Indicateur", "Valeur moyenne"]),
                hide_index=True,
                use_container_width=True,
            )

            imagery = result["imagery"]
            st.write(
                f"Images Sentinel-2 : été = **{imagery['s2_summer_image_count']}**, "
                f"hiver = **{imagery['s2_winter_image_count']}** | "
                f"Images Sentinel-1 ({imagery['s1_orbit']}) : **{imagery['s1_image_count']}** | "
                f"Pixels analysés : **{imagery['sampled_pixel_count']}** ({imagery['sampling_scale_m']} m)"
            )
            if imagery["sampled_pixel_count"] > 1:
                st.write(
                    "Variabilité spatiale entre pixels 300 m : "
                    f"P10 = **{result['spatial_p10_carbon_t_ha']:.2f}** ; "
                    f"médiane = **{result['median_pixel_carbon_t_ha']:.2f}** ; "
                    f"P90 = **{result['spatial_p90_carbon_t_ha']:.2f} t C/ha** "
                    f"(σ = {result['spatial_std_carbon_t_ha']:.2f})"
                )
                st.caption(
                    "P10–P90 et l'écart-type décrivent la variation spatiale entre pixels ; "
                    "ce ne sont pas des intervalles de confiance statistiques."
                )

        st.warning(
            "Résultat de modélisation géospatiale exploratoire, pas un inventaire de terrain vérifié. "
            "La cible d'entraînement provient de NASA GEDI L4B V2 (2019-04 à 2021-08), 1 km AGBC = 0,47 × AGBD) désagrégée à 300 m (carbone aérien uniquement). Le CO₂e représente "
            "l'équivalent stœchiométrique du stock estimé (C × 44/12) et non des crédits carbone certifiés."
        )
        with st.expander("Détails techniques de la réponse API (JSON)"):
            st.json(result)

    st.divider()
    st.markdown("### 3. Exporter le rapport de la parcelle (Task 3)")
    active_carbon = st.session_state.symbiose_parcel_result if has_current_result else None
    active_monitor = st.session_state.symbiose_monitor_result if has_current_monitor else None
    if active_carbon or active_monitor:
        displayed_label = (
            PRESETS[st.session_state.symbiose_selected_preset]["label"]
            if st.session_state.symbiose_selected_preset in PRESETS
            else "Parcelle dessinée manuellement"
        )
        cp = st.session_state.symbiose_carbon_provenance if active_carbon else None
        mp = st.session_state.symbiose_monitor_provenance if active_monitor else None
        st.caption("Chaque export indique la provenance des données ; la mention « SIMULATION SYNTHÉTIQUE » figure dans le PDF et les CSV lorsque ce mode est utilisé.")
        export_col1, export_col2, export_col3 = st.columns(3)
        with export_col1:
            st.download_button("Télécharger bilan CSV", data=summary_csv(displayed_label, active_carbon, active_monitor, cp, mp),
                               file_name="SYMBIOSE_TTA_bilan_parcelle.csv", mime="text/csv", use_container_width=True)
        with export_col2:
            st.download_button("Télécharger pixels CSV", data=pixels_csv(active_carbon, active_monitor, cp, mp),
                               file_name="SYMBIOSE_TTA_pixels_parcelle.csv", mime="text/csv", use_container_width=True)
        with export_col3:
            try:
                with st.spinner("Création du rapport PDF..."):
                    report_data = pdf_report(displayed_label, active_carbon, active_monitor, cp, mp,
                                             scenario=st.session_state.get("symbiose_scenario_result"))
                st.download_button("Télécharger rapport PDF", data=report_data,
                                   file_name="SYMBIOSE_TTA_rapport_parcelle.pdf", mime="application/pdf", use_container_width=True)
            except Exception as exc:
                st.error(f"Export PDF indisponible : {exc}")
    else:
        st.info("Effectuez l'analyse carbone ou NDVI pour activer les téléchargements CSV/PDF.")

with manual_tab:
    st.markdown("### Simulation manuelle — test du endpoint `/predict` (30 variables V4)")
    st.caption(
        "Permet de tester l'impact direct des variables optiques, Red-Edge, radar, topographiques, "
        "d'occupation du sol et climatiques sur XGBoost V4."
    )

    c_opt, c_rad, c_topo, c_clim = st.columns(4)
    with c_opt:
        st.markdown("**Sentinel-2 & Red-Edge**")
        ndvi_summer = st.slider("NDVI été", -1.0, 1.0, 0.68, 0.01)
        ndvi_summer_std = st.slider("NDVI été (std)", 0.0, 0.4, 0.05, 0.01)
        ndvi_winter = st.slider("NDVI hiver", -1.0, 1.0, 0.72, 0.01)
        ndre_summer = st.slider("NDRE été (Red-Edge)", -1.0, 1.0, 0.45, 0.01)
        evi_summer = st.slider("EVI été", -1.0, 1.0, 0.38, 0.01)
        ndwi_summer = st.slider("NDWI été", -1.0, 1.0, -0.55, 0.01)
        ndmi_summer = st.slider("NDMI été", -1.0, 1.0, 0.22, 0.01)
        nbr_summer = st.slider("NBR été", -1.0, 1.0, 0.45, 0.01)

    with c_rad:
        st.markdown("**Sentinel-1 & WorldCover**")
        vv = st.slider("VV (dB)", -25.0, 0.0, -8.5, 0.1)
        vh = st.slider("VH (dB)", -30.0, -5.0, -14.8, 0.1)
        st.caption(f"`VH − VV = {vh - vv:.2f} dB`")
        forest_frac = st.slider("Forêt", 0.0, 1.0, 0.85, 0.05)
        shrub_frac = st.slider("Arbustes", 0.0, 1.0, 0.10, 0.05)
        grass_frac = st.slider("Prairies", 0.0, 1.0, 0.05, 0.05)
        crop_frac = st.slider("Cultures", 0.0, 1.0, 0.00, 0.05)
        bare_frac = st.slider("Sol nu", 0.0, 1.0, 0.00, 0.05)
        total_frac = forest_frac + shrub_frac + grass_frac + crop_frac + bare_frac
        if total_frac > 1.0 + 1e-6:
            st.warning(f"Somme des fractions = {total_frac:.2f} (> 1.0).")

    with c_topo:
        st.markdown("**Topographie & surface**")
        elevation = st.number_input("Elevation (m)", -100.0, 4000.0, 1050.0, 25.0)
        elevation_std = st.number_input("Elevation std (m)", 0.0, 300.0, 25.0, 5.0)
        slope = st.slider("Slope (°)", 0.0, 90.0, 18.0, 0.5)
        aspect_deg = st.slider("Aspect (°)", 0, 360, 0, 5)
        aspect_rad = math.radians(aspect_deg)
        st.caption(f"`sin={math.sin(aspect_rad):.2f}`, `cos={math.cos(aspect_rad):.2f}`")
        area_ha = st.number_input("Surface (ha)", min_value=0.01, value=25.0, step=1.0)

    with c_clim:
        st.markdown("**Climat WorldClim**")
        temp_annual = st.slider("Temp. annuelle (°C)", 5.0, 25.0, 14.5, 0.5)
        temp_seasonality = st.slider("Saisonnalité temp.", 20.0, 90.0, 56.0, 1.0)
        precip_annual = st.number_input("Précip. annuelles (mm)", 100.0, 2000.0, 920.0, 25.0)
        precip_seasonality = st.slider("Saisonnalité précip.", 30.0, 120.0, 78.0, 1.0)
        meta_h_mean = st.slider("Hauteur canopée moy. (m)", 0.0, 30.0, 7.5, 0.5)
        meta_h_std = st.slider("Hauteur canopée std (m)", 0.0, 15.0, 3.2, 0.2)
        meta_h_p90 = st.slider("Hauteur canopée P90 (m)", 0.0, 40.0, 12.0, 0.5)
        meta_tree_frac = st.slider("Couvert arboré >=2m (Meta)", 0.0, 1.0, 0.85, 0.05)

    if st.button("Tester le endpoint XGBoost V4", type="primary", key="manual_predict"):
        payload = {
            "ndvi_summer": ndvi_summer,
            "ndvi_summer_std": ndvi_summer_std,
            "ndvi_winter": ndvi_winter,
            "ndvi_diff": ndvi_summer - ndvi_winter,
            "ndre_summer": ndre_summer,
            "ndwi_summer": ndwi_summer,
            "ndmi_summer": ndmi_summer,
            "nbr_summer": nbr_summer,
            "evi_summer": evi_summer,
            "vv": vv,
            "vh": vh,
            "vh_minus_vv": vh - vv,
            "elevation": elevation,
            "elevation_std": elevation_std,
            "slope": slope,
            "aspect_sin": math.sin(aspect_rad),
            "aspect_cos": math.cos(aspect_rad),
            "forest_frac": forest_frac,
            "shrub_frac": shrub_frac,
            "grass_frac": grass_frac,
            "crop_frac": crop_frac,
            "bare_frac": bare_frac,
            "temp_annual": temp_annual,
            "temp_seasonality": temp_seasonality,
            "precip_annual": precip_annual,
            "precip_seasonality": precip_seasonality,
            "meta_h_mean": meta_h_mean,
            "meta_h_std": meta_h_std,
            "meta_h_p90": meta_h_p90,
            "meta_tree_frac": meta_tree_frac,
            "area_ha": area_ha,
        }
        with st.spinner("Calcul de la prédiction XGBoost V4..."):
            try:
                response = _API_SESSION.post(f"{api_base_url}/predict", json=payload, timeout=30)
                if response.ok:
                    manual_result = response.json()
                    st.success("Prédiction XGBoost V4 terminée.")
                    c1, c2, c3 = st.columns(3)
                    c1.metric("Densité carbone", f"{manual_result['predicted_carbon_t_ha']:,.2f} t C/ha")
                    c2.metric("Stock total", f"{manual_result['estimated_carbon_stock_t']:,.2f} t C")
                    c3.metric("Équivalent CO₂", f"{manual_result['co2_stock_equivalent_t']:,.2f} t CO₂e")
                else:
                    try:
                        detail = response.json().get("detail", response.text)
                    except ValueError:
                        detail = response.text
                    st.error(f"Erreur API ({response.status_code}) : {detail}")
            except requests.RequestException as exc:
                st.error(f"Backend inaccessible : {exc}")

with scenarios_tab:
    st.markdown("### Scénarios économiques — simulation théorique")
    st.warning(
        "Simulation théorique non certifiée : ni crédit carbone, ni engagement de résultat. "
        "Toute valorisation carbone nécessite une méthodologie applicable, un scénario de référence, "
        "une démonstration de l'additionnalité, une gestion des risques de permanence et de fuite, "
        "et une validation/vérification indépendantes."
    )
    scenario_labels = {
        "restoration": "Restauration écologique — augmentation potentielle du stock vs sans intervention",
        "conservation": "Conservation — perte de stock potentiellement évitée (pas un removal)",
        "agroforestry": "Agroforesterie — intégration d'arbres sur terres agricoles (carbone aérien)",
    }
    scenario_type = st.selectbox(
        "Type de scénario",
        options=list(scenario_labels),
        format_func=lambda k: scenario_labels[k],
        key="symbiose_scenario_type",
    )
    st.caption(scenario_labels[scenario_type])

    current_area = None
    if st.session_state.get("symbiose_parcel_result"):
        current_area = float(st.session_state.symbiose_parcel_result.get("area_ha", 0)) or None
    sc_col1, sc_col2 = st.columns(2)
    with sc_col1:
        sc_area = st.number_input(
            "Surface (ha)", min_value=0.1, max_value=1000000.0,
            value=float(current_area) if current_area else 10.0, step=1.0,
            help="Préremplie avec la superficie de la parcelle analysée si disponible.",
        )
        sc_duration = st.number_input("Durée du projet (années)", min_value=1, max_value=100, value=10, step=1)
        sc_survival = 1.0
        sc_tree_density = None
        if scenario_type == "restoration":
            sc_project_rate = st.number_input("Taux d'accroissement avec projet (t C/ha/an)", min_value=0.0, max_value=100.0, value=1.5, step=0.1)
            sc_baseline_rate = st.number_input("Taux d'accroissement sans projet — référence (t C/ha/an)", min_value=0.0, max_value=100.0, value=0.2, step=0.1)
            sc_survival = st.number_input("Taux de survie des plants (fraction)", min_value=0.01, max_value=1.0, value=0.85, step=0.05)
        elif scenario_type == "conservation":
            sc_baseline_loss = st.number_input("Perte annuelle sans protection (t C/ha/an)", min_value=0.0, max_value=100.0, value=0.8, step=0.1)
            sc_project_loss = st.number_input("Perte annuelle avec protection (t C/ha/an)", min_value=0.0, max_value=100.0, value=0.1, step=0.1)
        else:
            sc_accumulation = st.number_input("Accumulation carbone agroforesterie (t C/ha/an)", min_value=0.0, max_value=100.0, value=1.2, step=0.1)
            sc_baseline_rate = st.number_input("Taux d'accroissement usage actuel — référence (t C/ha/an)", min_value=0.0, max_value=100.0, value=0.1, step=0.1)
            sc_tree_density = st.number_input("Densité d'arbres (arbres/ha, optionnel)", min_value=0.0, max_value=10000.0, value=0.0, step=10.0) or None
    with sc_col2:
        sc_setup = st.number_input("Coût d'installation (MAD/ha)", min_value=0.0, value=0.0, step=1000.0,
                                   help="0 par défaut : renseignez un devis ou une étude ; aucune valeur n'est recommandée.")
        sc_maintenance = st.number_input("Maintenance (MAD/ha/an)", min_value=0.0, value=0.0, step=500.0)
        sc_fixed = st.number_input("Coûts fixes (MAD)", min_value=0.0, value=0.0, step=1000.0)
        sc_source = st.text_input("Source des hypothèses", value="Hypothèse de simulation",
                                  help="Chaque paramètre doit avoir une source : devis, étude, donnée terrain ou hypothèse illustrée.")

    if st.button("Développer ce scénario", type="primary", use_container_width=True):
        payload: dict[str, Any] = {
            "scenario_type": scenario_type,
            "area_ha": sc_area,
            "duration_years": sc_duration,
            "setup_cost_mad_ha": sc_setup,
            "maintenance_cost_mad_ha_yr": sc_maintenance,
            "fixed_cost_mad": sc_fixed,
            "assumptions_source": sc_source,
        }
        if scenario_type == "restoration":
            payload.update({"project_rate_tC_ha_yr": sc_project_rate,
                            "baseline_rate_tC_ha_yr": sc_baseline_rate,
                            "survival_rate": sc_survival})
        elif scenario_type == "conservation":
            payload.update({"baseline_loss_tC_ha_yr": sc_baseline_loss,
                            "project_loss_tC_ha_yr": sc_project_loss})
        else:
            payload.update({"accumulation_rate_tC_ha_yr": sc_accumulation,
                            "baseline_rate_tC_ha_yr": sc_baseline_rate,
                            "tree_density_per_ha": sc_tree_density})
        try:
            resp = _API_SESSION.post(f"{api_base_url}/scenarios/evaluate", json=payload, timeout=30)
            if not resp.ok:
                raise ValueError(resp.json().get("detail", resp.text))
            st.session_state.symbiose_scenario_result = resp.json()
        except (requests.RequestException, ValueError) as exc:
            st.error(f"Évaluation indisponible : {exc}")
            st.session_state.symbiose_scenario_result = None

    scenario_result = st.session_state.get("symbiose_scenario_result")
    if scenario_result:
        st.divider()
        impact_labels = {
            "sequestration_additionnelle_theorique": "Séquestration additionnelle théorique",
            "emissions_potentiellement_evitees": "Émissions potentiellement évitées",
        }
        impact_label = impact_labels.get(scenario_result.get("impact_kind"), scenario_result.get("impact_kind"))
        r1, r2, r3 = st.columns(3)
        r1.metric(impact_label, f"{scenario_result['impact_t_c']:,.2f} t C")
        r2.metric("Équivalent CO₂", f"{scenario_result['impact_t_co2e']:,.2f} t CO₂e")
        efficiency = scenario_result.get("cost_efficiency_mad_per_tco2e")
        r3.metric("Coût par t CO₂e additionnelle", f"{efficiency:,.0f} MAD" if efficiency is not None else "n/a (impact nul)")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Installation", f"{scenario_result['setup_cost_mad']:,.0f} MAD")
        c2.metric("Maintenance", f"{scenario_result['maintenance_cost_mad']:,.0f} MAD")
        c3.metric("Coûts fixes", f"{scenario_result['fixed_cost_mad']:,.0f} MAD")
        c4.metric("Coût total", f"{scenario_result['total_cost_mad']:,.0f} MAD")
        variants = scenario_result.get("variants") or {}
        if variants:
            st.markdown("#### Niveaux de simulation (conservateur / central / optimiste)")
            variant_rows = []
            for name, label in (("conservative", "Conservateur"), ("central", "Central"), ("optimistic", "Optimiste")):
                v = variants.get(name) or {}
                eff = v.get("cost_efficiency_mad_per_tco2e")
                variant_rows.append((label, v.get("impact_t_co2e"), v.get("total_cost_mad"),
                                     f"{eff:,.0f}" if eff is not None else "n/a"))
            st.dataframe(
                pd.DataFrame(variant_rows, columns=["Niveau", "Impact (t CO₂e)", "Coût total (MAD)", "MAD / t CO₂e"]),
                hide_index=True, use_container_width=True,
            )
        with st.expander("Hypothèses et registre des paramètres"):
            st.json(scenario_result.get("assumptions", {}))
            registry = scenario_result.get("parameter_registry") or {}
            if registry:
                reg_rows = [(k, v.get("unit"), v.get("source"), v.get("assumption_type")) for k, v in registry.items()]
                st.dataframe(
                    pd.DataFrame(reg_rows, columns=["Paramètre", "Unité", "Source", "Type d'hypothèse"]),
                    hide_index=True, use_container_width=True,
                )
        st.caption(scenario_result.get("disclaimer", ""))

with info_tab:
    st.markdown("### Suivi temporel NDVI (Task 2)")
    st.write(
        "Deux composites estivaux Sentinel-2 SR Harmonized (1 juin au 30 septembre, "
        "2019 vs 2024) sont comparés après masquage SCL. Les pixels 300 m avec moins "
        "de 70 % de sous-pixels disposant d'au moins deux observations claires par année "
        "sont exclus. Seuil exploratoire ±0,10 NDVI : baisse, stable, hausse. "
        "Alerte à partir de 25 % de pixels en baisse, vigilance dès 10 %. "
        "En deçà de 60 % de pixels valides ou de trois pixels valides, une alerte de "
        "qualité des données remplace l'interprétation habituelle."
    )
    st.warning(
        "Suivi indicatif de végétation : ni preuve de déforestation/reboisement, "
        "ni mesure de Δstock de carbone, ni MRV certifié."
    )
    from data_sources import GEDI_METHOD_LINES, GEDI_CITATION, IPCC_CITATION
    with st.expander("Source de la cible : NASA GEDI L4B (version, bande, unités, citation)", expanded=False):
        for _line in GEDI_METHOD_LINES:
            st.markdown("- " + _line)
        st.caption("Référence données : " + GEDI_CITATION)
        st.caption("Facteur carbone : " + IPCC_CITATION)
    st.markdown("### Architecture multi-capteurs V4 (30 variables — NASA GEDI L4B + Meta 3D)")
    st.markdown(
        "- **Cible LiDAR spatiale moderne (NASA GEDI L4B V2, 2019-04 à 2021-08)** : biomasse aérienne (`AGBD`, grille native 1 km, "
        "filtrée `QF=2`, `SE ≤ 15`, `NS ≥ 20`) convertie en carbone aérien via le facteur IPCC (`AGBC = 0,47 × AGBD`), "
        "puis **désagrégée spatialement à 300 m** à l'inférence.\n"
        "- **Meta Global Canopy Height 3D (1 m)** : hauteur moyenne (`Meta_H_mean`), hétérogénéité (`Meta_H_std`), "
        "canopée dominante (`Meta_H_p90`) et fraction arborée ≥ 2 m (`Meta_Tree_Frac`). Entraînée sur Maxar + LiDAR aéroporté "
        "(**zéro circularité avec NASA GEDI** ; la couche ETH Canopy Height a été volontairement exclue pour cette raison).\n"
        "- **Sentinel-2 SR Harmonized (2023)** : composites médians **été** et **hiver** masqués par `SCL` ; "
        "`NDVI_summer`, `NDVI_summer_std`, `NDVI_winter`, `NDVI_diff`, **`NDRE_summer` (Red-Edge B8A/B5)**, "
        "`EVI_summer`, `NDWI_summer`, `NDMI_summer`, `NBR_summer`.\n"
        "- **Sentinel-1 GRD SAR (2023)** : rétrodiffusion radar (`VV`, `VH`, `VH − VV`) sensible à la structure ligneuse.\n"
        "- **SRTM (`USGS/SRTMGL1_003`)** : altitude, rugosité locale (`Elevation_std`), pente et exposition (`Aspect_sin`, `Aspect_cos`).\n"
        "- **ESA WorldCover v200 & WorldClim BIO** : 5 classes d'occupation du sol + 4 variables bioclimatiques."
    )

    live_info: dict[str, Any] | None = None
    try:
        resp = _API_SESSION.get(f"{api_base_url}/model-info", timeout=5)
        if resp.ok:
            live_info = resp.json()
    except requests.RequestException:
        live_info = None

    metrics = (live_info or {}).get("validation_metrics") or {
        "r2": 0.7152,
        "rmse_t_C_per_ha": 5.73,
        "mae_t_C_per_ha": 3.86,
        "fold_r2_mean": 0.7099,
        "fold_r2_std": 0.0262,
    }

    st.markdown("### Validation scientifique (5-fold Spatial Block Cross-Validation)")
    v1, v2, v3, v4 = st.columns(4)
    v1.metric("Spatial R² (OOF)", f"{metrics['r2']:.4f}", delta=f"{metrics['r2'] - 0.4554:+.4f} vs V3")
    v2.metric("RMSE Spatial", f"{metrics['rmse_t_C_per_ha']:.2f} t C/ha", delta=f"{metrics['rmse_t_C_per_ha'] - 10.01:+.2f} vs V3", delta_color="inverse")
    v3.metric("MAE Spatial", f"{metrics['mae_t_C_per_ha']:.2f} t C/ha", delta=f"{metrics['mae_t_C_per_ha'] - 7.37:+.2f} vs V3", delta_color="inverse")
    v4.metric("Stabilité Folds (σ)", f"±{metrics['fold_r2_std']:.4f}", delta=f"{metrics['fold_r2_std'] - 0.0584:+.4f} vs V3", delta_color="inverse")
    st.caption(
        "V4 remplace la cible historique WCMC 2010 par le LiDAR spatial NASA GEDI L4B V2 (2019-04 à 2021-08) et ajoute la hauteur 3D Meta (zéro circularité). "
        "V1 utilise un split aléatoire et n'est pas directement comparable."
    )

    st.markdown("### Progression méthodologique & étude d'ablation (V1 → V2 → V3 → V4)")
    progression_df = pd.DataFrame(
        [
            ("V1 Baseline (30 m, 4 vars)", "WCMC 2010", "Random Split 80/20", "0.2366", "—", "12.30", "9.22"),
            ("V2 Multi-capteurs (300 m, 17 vars)", "WCMC 2010", "5-fold Spatial Block CV", "0.4433", "0.4253 ± 0.0624", "10.12", "7.46"),
            ("V3 Climat + Red-Edge (300 m, 26 vars)", "WCMC 2010", "5-fold Spatial Block CV", "0.4554", "0.4381 ± 0.0584", "10.01", "7.37"),
            ("V4-A Ablation (+ Meta 3D, 30 vars)", "WCMC 2010", "5-fold Spatial Block CV", "0.4749", "0.4658 ± 0.0536", "9.82", "7.20"),
            ("V4-B Ablation (26 vars sans 3D)", "NASA GEDI L4B (1 km)", "5-fold Spatial Block CV", "0.6946", "0.6889 ± 0.0253", "5.93", "4.00"),
            ("V4 Production (30 vars + Meta 3D)", "NASA GEDI L4B (1 km)", "5-fold Spatial Block CV", "0.7152", "0.7099 ± 0.0262", "5.73", "3.86"),
        ],
        columns=["Version", "Cible", "Protocole", "R²", "Fold R² (moy ± std)", "RMSE (t C/ha)", "MAE (t C/ha)"],
    )
    st.dataframe(progression_df, hide_index=True, use_container_width=True)

    st.markdown("### Benchmark comparatif des 5 modèles (V4 — 5-fold Spatial Block CV)")
    benchmark_data = (live_info or {}).get("benchmark") or {
        "XGBoost_V4": {"r2": 0.7152, "fold_r2_mean": 0.7099, "fold_r2_std": 0.0262, "rmse_t_C_per_ha": 5.73, "mae_t_C_per_ha": 3.86},
        "Ensemble_XGB+HistGB_V4": {"r2": 0.7136, "fold_r2_mean": 0.7085, "fold_r2_std": 0.0272, "rmse_t_C_per_ha": 5.74, "mae_t_C_per_ha": 3.86},
        "XGBoost_V4_LogTarget": {"r2": 0.7053, "fold_r2_mean": 0.7037, "fold_r2_std": 0.0401, "rmse_t_C_per_ha": 5.83, "mae_t_C_per_ha": 3.83},
        "HistGB_V4": {"r2": 0.7046, "fold_r2_mean": 0.6992, "fold_r2_std": 0.0289, "rmse_t_C_per_ha": 5.83, "mae_t_C_per_ha": 3.91},
        "RandomForest_V4": {"r2": 0.7004, "fold_r2_mean": 0.6960, "fold_r2_std": 0.0302, "rmse_t_C_per_ha": 5.87, "mae_t_C_per_ha": 3.95},
    }

    bench_rows = []
    for name, m in sorted(benchmark_data.items(), key=lambda item: item[1]["r2"], reverse=True):
        status = "Déployé (meilleur score)" if name == "XGBoost_V4" else "Comparé"
        bench_rows.append(
            (
                name,
                f"{m['r2']:.4f}",
                f"{m['fold_r2_mean']:.4f} ± {m['fold_r2_std']:.4f}",
                f"{m['rmse_t_C_per_ha']:.2f}",
                f"{m['mae_t_C_per_ha']:.2f}",
                status,
            )
        )
    st.dataframe(
        pd.DataFrame(
            bench_rows,
            columns=["Modèle", "Spatial R² (OOF)", "Fold R² (moy ± std)", "RMSE (t C/ha)", "MAE (t C/ha)", "Statut"],
        ),
        hide_index=True,
        use_container_width=True,
    )

    st.info(
        f"Protocole : **{(live_info or {}).get('validation_method', '5-fold Spatial Block GroupKFold (~15 km blocks; zero GEDI circularity)')}** "
        f"| Cellules NASA GEDI 1 km valides : **{(live_info or {}).get('valid_rows', 6216):,}** "
        f"| Blocs géographiques : **{(live_info or {}).get('spatial_blocks', 51)}**. "
        "XGBoost V4 surpasse l'Ensemble tout en restant léger (fichier JSON natif unique)."
    )
    st.warning(
        "Limites scientifiques : V4 estime le carbone aérien (AGBC) issu de NASA GEDI L4B V2 (1 km, 2019-04 à 2021-08) désagrégé à 300 m ; "
        "il exclut le carbone racinaire/sol et ne remplace pas un inventaire forestier certifié (MRV). "
        "La couche ETH Canopy Height (R² = 0,7317) a été volontairement écartée pour garantir zéro circularité avec GEDI."
    )

st.divider()
st.caption("SYMBIOSE-TTA V4 | GEE (S2/Red-Edge + S1 SAR + SRTM + WorldCover + WorldClim) + XGBoost 300 m + FastAPI + Streamlit")
with pitch_tab:
    st.markdown("### Graphiques prêts pour la présentation")
    st.caption("Résultats du benchmark issus du fichier de métadonnées V4 ; aucune valeur extrapolée.")
    try:
        import json
        meta = json.loads((PROJECT_DIR / "model_metadata_v4.json").read_text(encoding="utf-8"))
        validation_png = validation_chart(meta)
        st.image(validation_png, caption="V2, V3 et V4 comparables sous validation spatiale ; V1 n'utilise pas le même protocole.", use_container_width=True)
        st.download_button("Télécharger progression V2 → V4 (PNG)", data=validation_png,
                           file_name="SYMBIOSE_validation_spatiale.png", mime="image/png")
        importance_png = importance_chart(PROJECT_DIR / "symbiose_xgb_model_v4.json")
        st.image(importance_png, caption="Importance XGBoost V4 par gain de split ; ce graphique ne constitue pas une analyse SHAP.", use_container_width=True)
        st.download_button("Télécharger importance des variables (PNG)", data=importance_png,
                           file_name="SYMBIOSE_importance_gain_v4.png", mime="image/png")
        st.markdown("### Benchmark complet V4")
        data_rows = [{"Modèle": k, "R² spatial": float(v["r2"]), "RMSE (t C/ha)": float(v["rmse_t_C_per_ha"]),
                      "MAE (t C/ha)": float(v["mae_t_C_per_ha"])}
                     for k, v in meta["benchmark"].items()]
        st.dataframe(pd.DataFrame(data_rows).sort_values("R² spatial", ascending=False),
                     hide_index=True, use_container_width=True)
        st.markdown("### Calibration de l'incertitude (intervalle P10–P90)")
        cal = json.loads((PROJECT_DIR / "uncertainty_calibration_v4.json").read_text(encoding="utf-8"))
        cal_rows = [
            ("Méthode", cal.get("method")),
            ("Quantile q10 (t C/ha)", cal.get("q10")),
            ("Quantile q90 (t C/ha)", cal.get("q90")),
            ("Blocs spatiaux", cal.get("n_spatial_blocks")),
            ("Couverture validée", "Oui" if cal.get("coverage_validated") else "Non"),
        ]
        st.dataframe(pd.DataFrame(cal_rows, columns=["Champ", "Valeur"]).astype(str), hide_index=True, use_container_width=True)
        st.caption(cal.get("note", ""))
        st.warning("V1 (R² 0,2366) : partition aléatoire ; V2, V3 et V4 : validation spatiale 5-fold. "
                   "Gain = importance statistique du modèle, pas causalité, pas SHAP. "
                   "Cible NASA GEDI L4B V2 (2019-04 à 2021-08), non vérifiée sur le terrain.")
    except (OSError, ValueError, KeyError) as exc:
        st.error(f"Graphiques du jury indisponibles : {exc}")


with twin_tab:
    st.markdown("### SYMBIOSE-TTA 2.0 — Jumeau numérique, risques, MRV")
    st.caption(
        "Les modules 2.0 synthétisent les analyses déjà réalisées sur la parcelle "
        "(onglet « Parcelle sur la carte »). Ils ne créent aucune mesure nouvelle : "
        "chaque section garde sa source et ses limites."
    )
    carbon_2 = st.session_state.get("symbiose_parcel_result")
    monitor_2 = st.session_state.get("symbiose_monitor_result")
    if not carbon_2 and not monitor_2:
        st.info("Analysez d'abord une parcelle (carbone et/ou suivi NDVI) pour activer les modules 2.0.")
    else:
        label_2 = st.session_state.get("symbiose_selected_preset") or "Parcelle dessinée"
        geom_2 = st.session_state.get("symbiose_result_geometry") or st.session_state.get("symbiose_monitor_geometry")
        prov_c = st.session_state.get("symbiose_carbon_provenance")
        prov_m = st.session_state.get("symbiose_monitor_provenance")

        if st.button("Construire le jumeau numérique", use_container_width=True):
            try:
                twin_resp = _API_SESSION.post(
                    f"{api_base_url}/twin/build",
                    json={"parcel_label": label_2, "geometry": geom_2, "carbon": carbon_2,
                          "monitor": monitor_2, "carbon_provenance": prov_c,
                          "monitor_provenance": prov_m},
                    timeout=60,
                )
                twin_resp.raise_for_status()
                st.session_state.symbiose_twin = twin_resp.json()
            except requests.RequestException as exc:
                st.error(f"Jumeau indisponible : {exc}")

        twin = st.session_state.get("symbiose_twin")
        if twin:
            st.warning(twin.get("disclaimer", ""))
            st.markdown("#### 1. Jumeau numérique de la parcelle")
            t1, t2, t3, t4 = st.columns(4)
            if twin.get("area_ha"):
                t1.metric("Superficie", f"{twin['area_ha']:,.1f} ha")
            if (twin.get("carbon") or {}).get("predicted_carbon_t_ha") is not None:
                t2.metric("Densité carbone", f"{twin['carbon']['predicted_carbon_t_ha']:,.2f} t C/ha")
                t3.metric("Stock estimé", f"{twin['carbon']['estimated_carbon_stock_t']:,.0f} t C")
            veg = twin.get("vegetation") or {}
            if veg.get("available"):
                t4.metric("État de végétation", veg.get("state", ""))
                st.caption(veg.get("note", ""))

            st.markdown("#### 2. Risque d'incendie (susceptibilité, pas une prédiction)")
            fire = twin.get("fire_risk") or {}
            if fire.get("available"):
                st.progress(min(100, int(fire["score_0_100"])), 
                            text=f"Indice {fire['score_0_100']}/100 — risque {fire['risk_class']}")
                with st.expander("Facteurs du score"):
                    st.dataframe(pd.DataFrame(fire["factors"]), hide_index=True, use_container_width=True)
                st.caption(fire.get("disclaimer", ""))
            else:
                st.info(fire.get("reason", "Indice feu indisponible."))
            deg = twin.get("degradation_risk") or {}
            if deg.get("available"):
                st.markdown("#### Risque de dégradation")
                st.write(f"Cellules en dégradation NDVI : **{deg['degraded_area_pct']:.1f} %** — risque **{deg['risk_class']}**")
                st.caption(deg.get("note", ""))

            st.markdown("#### 3. Évolution temporelle (données vérifiables uniquement)")
            evo = twin.get("evolution") or {}
            for pt in evo.get("points", []):
                evo_val = pt['value']
                if isinstance(evo_val, float):
                    evo_val = f"{evo_val:,.2f}"
                st.write(f"- **{pt.get('year') or 'réf.'}** — {pt['label']} : {evo_val}")
            for claim in evo.get("claims", []):
                st.caption(f"• {claim}")

            st.markdown("#### 4. Simulateur de reforestation (aide à la décision)")
            if carbon_2 and st.button("Identifier les zones prioritaires", use_container_width=True):
                try:
                    ref_resp = _API_SESSION.post(
                        f"{api_base_url}/reforestation/simulate",
                        json={"carbon": carbon_2, "monitor": monitor_2, "max_zones": 5},
                        timeout=60,
                    )
                    ref_resp.raise_for_status()
                    st.session_state.symbiose_reforestation = ref_resp.json()
                except requests.RequestException as exc:
                    st.error(f"Simulation indisponible : {exc}")
            refo = st.session_state.get("symbiose_reforestation")
            if refo and refo.get("available"):
                st.dataframe(pd.DataFrame(refo["zones"]), hide_index=True, use_container_width=True)
                scen = refo.get("scenario") or {}
                if scen:
                    st.write(f"Surface prioritaire : **{refo['total_priority_area_ha']:.0f} ha** — "
                             f"séquestration additionnelle théorique : **{scen['impact_t_co2e']:,.0f} t CO₂e** "
                             f"sur {scen['duration_years']:.0f} ans")
                st.warning(refo.get("disclaimer", ""))

            st.markdown("#### 5. Marketplace carbone verte (CONCEPT)")
            if st.button("Générer la fiche projet concept", use_container_width=True):
                try:
                    sheet_resp = _API_SESSION.post(
                        f"{api_base_url}/marketplace/sheet",
                        json={"parcel_label": label_2, "twin": twin}, timeout=30,
                    )
                    sheet_resp.raise_for_status()
                    sheet = sheet_resp.json()
                    st.error(sheet.get("label", ""))
                    st.json(sheet)
                except requests.RequestException as exc:
                    st.error(f"Fiche indisponible : {exc}")

            st.markdown("#### 6. Smart MRV (registre prototype)")
            if st.button("Générer le registre MRV", use_container_width=True):
                try:
                    mrv_resp = _API_SESSION.post(
                        f"{api_base_url}/mrv/record",
                        json={"parcel_label": label_2, "geometry": geom_2, "carbon": carbon_2,
                              "monitor": monitor_2, "carbon_provenance": prov_c,
                              "monitor_provenance": prov_m},
                        timeout=30,
                    )
                    mrv_resp.raise_for_status()
                    record = mrv_resp.json()
                    st.warning(record.get("disclaimer", ""))
                    st.json(record)
                    st.download_button(
                        "Télécharger le registre MRV (JSON)",
                        data=json.dumps(record, ensure_ascii=False, indent=2),
                        file_name="symbiose_mrv_record.json", mime="application/json",
                    )
                except requests.RequestException as exc:
                    st.error(f"Registre indisponible : {exc}")
