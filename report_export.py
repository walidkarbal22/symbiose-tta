"""French CSV/PDF reports with unavoidable source-provenance disclosures."""
from __future__ import annotations

import csv
import io
from datetime import datetime, timezone
from typing import Any
from xml.sax.saxutils import escape

from demo_support import provenance_label
from data_sources import GEDI_METHOD_LINES, GEDI_CITATION, IPCC_CITATION

SCIENTIFIC_NOTES = [
    "Carbone aérien (AGBC) : cible NASA GEDI L4B V2 (2019-04 à 2021-08, 0,47 x AGBD), désagrégé à 300 m (Meta 3D + S1/S2). Non validé par inventaire terrain ; exclut le carbone sol/racinaire.",
    "CO2e = C x 44/12 : équivalent stoechiométrique, pas un crédit carbone certifié.",
    "Intervalle P10-P90 (incertitude) : gamme empirique de prédiction ; calibré par validation spatiale imbriquée sur une table reconstruite ; couverture indépendante mesurée ≈ 82 % (IC95 80-84 %), valable dans le domaine d'étude (Rif), non garantie à l'échelle d'une parcelle isolée.",
    "P10-P90 spatial (30 indicateurs) : dispersion spatiale entre pixels, pas intervalle de confiance.",
    "Fiabilité (élevée/moyenne/faible) : indicateur relatif, pas une probabilité d'exactitude.",
    "NDVI 2019-2024 : signal de végétation, ni preuve de reboisement ni variation de stock carbone. Surfaces par classe indicatives (1 pixel 300 m = 9 ha nominales).",
    "Classes NDVI / alertes : seuils heuristiques non calibrés pour la zone d'étude.",
    "Scénarios économiques : simulations théoriques liées aux hypothèses renseignées ; ni crédits carbone, ni removals ; toute valorisation exige méthodologie, additionnalité, permanence, fuite et vérification indépendantes.",
]


def _csv_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.6g}"
    if isinstance(value, (dict, list)):
        value = __import__("json").dumps(value, ensure_ascii=False)
    s = str(value)
    return "'" + s if s.lstrip().startswith(("=", "+", "-", "@")) and not s.lstrip().replace("-", "", 1).replace(".", "", 1).isdigit() else s


def _csv_table(header: list[str], rows: list[list[Any]]) -> bytes:
    buf = io.StringIO(newline="")
    writer = csv.writer(buf, delimiter=";", lineterminator="\r\n")
    writer.writerow(header)
    for row in rows:
        writer.writerow([_csv_value(value) for value in row])
    return b"\xef\xbb\xbf" + buf.getvalue().encode("utf-8")


def _summary_rows(
    preset_label: str, carbon: dict[str, Any] | None, monitor: dict[str, Any] | None,
    carbon_provenance: dict[str, str] | None, monitor_provenance: dict[str, str] | None,
) -> list[list[Any]]:
    rows: list[list[Any]] = [["Parcelle", "Libellé", preset_label, "", "user/preset"]]
    for kind, result, provenance in (("Carbone", carbon, carbon_provenance), ("NDVI", monitor, monitor_provenance)):
        if not result:
            continue
        rows += [
            [kind, "Source", provenance_label(provenance), "", (provenance or {}).get("origin", "unknown")],
            [kind, "Horodatage source (UTC)", (provenance or {}).get("timestamp_utc", ""), "", ""],
        ]
    if carbon:
        for key, label, unit in (
            ("area_ha", "Superficie", "ha"),
            ("predicted_carbon_t_ha", "Densité de carbone prédite", "t C/ha"),
            ("estimated_carbon_stock_t", "Stock de carbone estimé", "t C"),
            ("co2_stock_equivalent_t", "Équivalent stoechiométrique CO2", "t CO2e"),
            ("spatial_p10_carbon_t_ha", "P10 spatial", "t C/ha"),
            ("spatial_p90_carbon_t_ha", "P90 spatial", "t C/ha"),
        ):
            rows.append(["Carbone", label, carbon.get(key), unit, "XGBoost V4 / NASA GEDI L4B"])
        uncertainty = carbon.get("uncertainty") or {}
        if uncertainty.get("available"):
            rows.append(["Carbone", f"Intervalle {uncertainty.get('level', 'P10-P90')} - densité basse", uncertainty.get("density_low"), "t C/ha", uncertainty.get("method", "")])
            rows.append(["Carbone", f"Intervalle {uncertainty.get('level', 'P10-P90')} - densité haute", uncertainty.get("density_high"), "t C/ha", uncertainty.get("method", "")])
            if uncertainty.get("stock_low_t") is not None:
                rows.append(["Carbone", "Stock - borne basse", uncertainty.get("stock_low_t"), "t C", "agrégation parcelle"])
                rows.append(["Carbone", "Stock - borne haute", uncertainty.get("stock_high_t"), "t C", "agrégation parcelle"])
            rows.append(["Carbone", "Couverture de l'intervalle validée", "Oui" if uncertainty.get("coverage_validated") else "Non (calibration non validée)", "", ""])
        reliability = carbon.get("reliability") or {}
        if reliability.get("level"):
            rows.append(["Carbone", "Fiabilité relative", reliability.get("level"), "", " | ".join(reliability.get("reasons", []))])
    if monitor:
        for key, label in (("mean_ndvi_2019", "NDVI été 2019"), ("mean_ndvi_2024", "NDVI été 2024"), ("mean_delta_ndvi", "Delta NDVI 2024 - 2019")):
            rows.append(["NDVI", label, monitor.get(key), "indice NDVI", "Sentinel-2"])
        for key, label in (("degradation_potentielle", "Baisse de végétation"), ("stable", "Stabilité"), ("reverdissement_potentiel", "Hausse de végétation")):
            rows.append(["NDVI", label, (monitor.get("percentages") or {}).get(key), "% pixels valides", "Seuil heuristique"])
        rows.append(["NDVI", "Statut de suivi", (monitor.get("alert") or {}).get("label"), "", "heuristique"])
    for note in SCIENTIFIC_NOTES:
        rows.append(["Limite", "Information scientifique", note, "", ""])
    return rows


def summary_csv(
    preset_label: str, carbon: dict[str, Any] | None, monitor: dict[str, Any] | None,
    carbon_provenance: dict[str, str] | None, monitor_provenance: dict[str, str] | None,
) -> bytes:
    return _csv_table(["Section", "Indicateur", "Valeur", "Unité", "Origine / méthode"],
                      _summary_rows(preset_label, carbon, monitor, carbon_provenance, monitor_provenance))


def pixels_csv(carbon: dict[str, Any] | None, monitor: dict[str, Any] | None,
               carbon_provenance: dict[str, str] | None, monitor_provenance: dict[str, str] | None) -> bytes:
    header = ["Analyse", "Origine", "Lat", "Lon", "Carbone_prédit_t_C_ha", "NDVI_2019", "NDVI_2024", "Delta_NDVI", "Classe"]
    rows: list[list[Any]] = []
    for point in (carbon or {}).get("pixels", []):
        rows.append(["Carbone", (carbon_provenance or {}).get("origin", "unknown"), point.get("lat"), point.get("lon"),
                     point.get("predicted_carbon_t_ha"), "", "", "", ""])
    for point in (monitor or {}).get("pixels", []):
        rows.append(["NDVI", (monitor_provenance or {}).get("origin", "unknown"), point.get("lat"), point.get("lon"), "",
                     point.get("ndvi_2019"), point.get("ndvi_2024"), point.get("delta_ndvi"), point.get("class")])
    return _csv_table(header, rows)


def pdf_report(
    preset_label: str, carbon: dict[str, Any] | None, monitor: dict[str, Any] | None,
    carbon_provenance: dict[str, str] | None, monitor_provenance: dict[str, str] | None,
    *, chart_png: bytes | None = None, scenario: dict[str, Any] | None = None,
) -> bytes:
    """Create a conservative PDF for the selected parcel; data source printed prominently."""
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_LEFT
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import cm
    from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer, Image, KeepTogether

    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=1.65*cm, rightMargin=1.65*cm,
                            topMargin=1.6*cm, bottomMargin=1.7*cm, title="SYMBIOSE-TTA - Rapport parcelle")
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="Sect", parent=styles["Heading2"], textColor=colors.HexColor("#185a52"), spaceBefore=13, spaceAfter=7))
    styles.add(ParagraphStyle(name="Note", parent=styles["BodyText"], fontSize=8, leading=12, spaceAfter=5))
    styles.add(ParagraphStyle(name="BodyLocal", parent=styles["BodyText"], fontSize=10, leading=15, alignment=TA_LEFT))
    story: list[Any] = [
        Paragraph("SYMBIOSE-TTA | Bilan de parcelle", styles["Title"]),
        Paragraph(escape(preset_label), styles["Heading3"]),
        Paragraph(f"Édition : {datetime.now(timezone.utc):%d/%m/%Y %H:%M} UTC | Prototype exploratoire V4 (NASA GEDI + Meta 3D)", styles["Note"]),
        Spacer(1, 0.25*cm),
    ]

    for kind, result, prov in (("Carbone 300 m", carbon, carbon_provenance), ("Suivi NDVI 2019 - 2024", monitor, monitor_provenance)):
        if not result:
            continue
        label = provenance_label(prov)
        is_synthetic = (prov or {}).get("origin") == "synthetic_fixture"
        story.append(Paragraph(escape(kind), styles["Sect"]))
        signal = "SIMULATION SYNTHÉTIQUE — aucune mesure GEE" if is_synthetic else label
        table = Table([[Paragraph(escape(signal), styles["Note"])]], colWidths=[17.5*cm])
        table.setStyle(TableStyle([
            ("BACKGROUND", (0,0),(-1,-1), colors.HexColor("#fff0e7" if is_synthetic else "#e9f2ef")),
            ("BOX", (0,0),(-1,-1), 0.7, colors.HexColor("#c66635" if is_synthetic else "#6b918a")),
            ("LEFTPADDING", (0,0),(-1,-1), 9), ("TOPPADDING",(0,0),(-1,-1),7),
        ]))
        story.append(table)
        story.append(Paragraph(f"Source horodatée : {escape(str((prov or {}).get('timestamp_utc', 'inconnue')))}", styles["Note"]))
        if kind.startswith("Carbone"):
            entries = [
                ("Surface", f"{result['area_ha']:,.2f} ha"),
                ("Densité moyenne prédite", f"{result['predicted_carbon_t_ha']:,.2f} t C/ha"),
                ("Stock estimé", f"{result['estimated_carbon_stock_t']:,.2f} t C"),
                ("Équivalent du stock", f"{result['co2_stock_equivalent_t']:,.2f} t CO2e"),
                ("Variabilité spatiale P10-P90", f"{result['spatial_p10_carbon_t_ha']:.2f} à {result['spatial_p90_carbon_t_ha']:.2f} t C/ha"),
            ]
            unc = result.get("uncertainty") or {}
            if unc.get("available"):
                entries.append((f"Intervalle {unc.get('level', 'P10-P90')} (incertitude)",
                                f"{unc['density_low']:,.2f} à {unc['density_high']:,.2f} t C/ha"))
                if unc.get("stock_low_t") is not None:
                    entries.append(("Stock (bornes)", f"{unc['stock_low_t']:,.0f} à {unc['stock_high_t']:,.0f} t C"))
                entries.append(("Couverture validée", "Oui" if unc.get("coverage_validated") else "Non (calibration non validée)"))
            rel = result.get("reliability") or {}
            if rel.get("level"):
                entries.append(("Fiabilité relative", f"{rel['level']} — {' ; '.join(rel.get('reasons', []))}"))
        else:
            entries = [
                ("NDVI été 2019", f"{result['mean_ndvi_2019']:.3f}"),
                ("NDVI été 2024", f"{result['mean_ndvi_2024']:.3f}"),
                ("Variation ΔNDVI", f"{result['mean_delta_ndvi']:+.3f}"),
                ("Pixels exploitables", str(result.get("valid_pixel_count", "n/a"))),
                ("Alerte exploratoire", str((result.get("alert") or {}).get("label", "non disponible"))),
            ]
        rows = [[Paragraph(escape(str(a)), styles["Note"]), Paragraph(escape(str(b)), styles["Note"])] for a,b in entries]
        t = Table(rows, colWidths=[8.1*cm, 9.4*cm], hAlign="LEFT")
        t.setStyle(TableStyle([("ROWBACKGROUNDS",(0,0),(-1,-1),[colors.white,colors.HexColor("#f4f7f6")]),
                                ("VALIGN",(0,0),(-1,-1),"TOP"), ("LEFTPADDING",(0,0),(-1,-1),7)]))
        story.append(t)

    if scenario:
        story.append(Paragraph("Scénario économique (simulation théorique)", styles["Sect"]))
        impact_labels = {
            "sequestration_additionnelle_theorique": "Séquestration additionnelle théorique",
            "emissions_potentiellement_evitees": "Émissions potentiellement évitées (pas un removal)",
        }
        sc_entries = [
            ("Type", str(scenario.get("scenario_type", ""))),
            ("Variante", str(scenario.get("variant", "central"))),
            ("Surface / durée", f"{scenario.get('area_ha')} ha / {scenario.get('duration_years')} ans"),
            (impact_labels.get(scenario.get("impact_kind"), "Impact"),
             f"{scenario.get('impact_t_c'):,.2f} t C = {scenario.get('impact_t_co2e'):,.2f} t CO2e"),
            ("Coût total", f"{scenario.get('total_cost_mad'):,.0f} MAD"),
            ("Coût par t CO2e additionnelle",
             f"{scenario['cost_efficiency_mad_per_tco2e']:,.0f} MAD" if scenario.get("cost_efficiency_mad_per_tco2e") is not None else "n/a (impact nul)"),
            ("Source des hypothèses", str((scenario.get("assumptions") or {}).get("source", "Hypothèse de simulation"))),
        ]
        rows = [[Paragraph(escape(str(a)), styles["Note"]), Paragraph(escape(str(b)), styles["Note"])] for a, b in sc_entries]
        t = Table(rows, colWidths=[8.1*cm, 9.4*cm], hAlign="LEFT")
        t.setStyle(TableStyle([("ROWBACKGROUNDS", (0,0),(-1,-1), [colors.white, colors.HexColor("#f4f7f6")]),
                               ("VALIGN", (0,0),(-1,-1), "TOP"), ("LEFTPADDING", (0,0),(-1,-1), 7)]))
        story.append(t)
        story.append(Paragraph(escape(str(scenario.get("disclaimer", ""))), styles["Note"]))
    elif scenario is None:
        story.append(Paragraph("Scénario économique : Non renseigné", styles["Note"]))

    if chart_png:
        story.append(Paragraph("Validation du modèle (protocole spatial)", styles["Sect"]))
        img = Image(io.BytesIO(chart_png), width=15.5*cm, height=8.1*cm, kind="proportional")
        img.hAlign = "CENTER"
        story.append(img)

    story.append(Paragraph("Sources et méthode (cible GEDI)", styles["Sect"]))
    for line in GEDI_METHOD_LINES:
        story.append(Paragraph("• " + escape(line), styles["Note"]))
    story.append(Paragraph("Référence données : " + escape(GEDI_CITATION), styles["Note"]))
    story.append(Paragraph("Facteur carbone : " + escape(IPCC_CITATION), styles["Note"]))

    story.append(Paragraph("Limites et interprétation", styles["Sect"]))
    for note in SCIENTIFIC_NOTES:
        story.append(Paragraph("• " + escape(note), styles["Note"]))
    story.append(Spacer(1, 0.25*cm))
    story.append(Paragraph("Ce rapport est destiné à la démonstration technique et à la recherche exploratoire, "
                           "pas à la certification carbone, ni à la décision réglementaire.", styles["Note"]))

    def footer(canvas, document):
        canvas.saveState(); canvas.setFont("Helvetica", 8); canvas.setFillColor(colors.grey)
        canvas.drawRightString(A4[0] - 1.6*cm, 1.1*cm, f"SYMBIOSE-TTA • page {document.page}")
        canvas.restoreState()
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return buf.getvalue()
