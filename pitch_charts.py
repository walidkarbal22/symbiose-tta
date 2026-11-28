"""Honest, presentation-ready model-validation and model gain plots.

V1 random split is deliberately separated from V2/V3/V4 spatial validation.
Gain importance is NOT SHAP and does not imply feature causality.
"""
from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def validation_chart(metadata: dict[str, Any]) -> bytes:
    """PNG of spatial validation progression (V2 -> V3 -> V4) plus explicit V1 & ablation notes."""
    v4 = metadata["metrics"]
    v4_r2 = float(v4["r2"])
    v4_rmse = float(v4["rmse_t_C_per_ha"])
    fig, ax = plt.subplots(figsize=(8.6, 4.9), dpi=160)
    labels = [
        "V2 — 17 vars (WCMC 2010)",
        "V3 — 26 vars (WCMC 2010)",
        "V4-B — 26 vars (NASA GEDI)",
        "V4 Prod — 30 vars + Meta 3D (GEDI)",
    ]
    scores = [0.4433, 0.4554, 0.6946, v4_r2]
    colors = ["#8ca0b3", "#648299", "#3b8f7a", "#176b56"]
    bars = ax.barh(labels, scores, color=colors, height=0.55)
    ax.set_xlim(0, 0.84)
    ax.invert_yaxis()
    ax.set_xlabel("R² hors-échantillon — 5-fold Spatial Block CV (~15 km, sans coordonnées)")
    ax.set_title("Progression scientifique (5-fold Spatial Block CV) : V2 → V3 → V4", fontweight="bold", loc="left")
    for bar, score in zip(bars, scores):
        ax.text(score + 0.012, bar.get_y() + bar.get_height() / 2, f"{score:.4f}", va="center", fontsize=10, fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    fig.subplots_adjust(top=0.82, bottom=0.28, left=0.33, right=0.96)
    fig.text(
        0.04, 0.14,
        f"V3 RMSE 10.01 → V4 RMSE {v4_rmse:.2f} t C/ha (MAE 7.37 → {float(v4['mae_t_C_per_ha']):.2f}) | Meta 3D indépendant de GEDI (0 circularité).",
        fontsize=8.5, color="#2e3a46",
    )
    fig.text(
        0.04, 0.06,
        "V1 (R² = 0.2366, split aléatoire) non comparable. ETH Canopy Height (0.7317) écartée volontairement (circularité GEDI).",
        fontsize=8.2, color="#52606d",
    )
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


def gain_importance(model_path: str | Path, *, top_n: int = 12) -> list[tuple[str, float]]:
    """Read XGBoost native split gain, not approximate SHAP values."""
    import xgboost as xgb
    booster = xgb.Booster(model_file=str(model_path))
    gain = booster.get_score(importance_type="gain")
    return sorted(((name, float(value)) for name, value in gain.items()), key=lambda p: p[1], reverse=True)[:top_n]


def importance_chart(model_path: str | Path, *, top_n: int = 12) -> bytes:
    importance = gain_importance(model_path, top_n=top_n)
    if not importance:
        raise ValueError("No split-gain importances in model")
    names, values = zip(*importance)
    fig, ax = plt.subplots(figsize=(8.2, 5.2), dpi=160)
    bar_colors = ["#1b7a5e" if n.startswith("Meta_") else "#2b6e84" for n in reversed(names)]
    ax.barh(list(reversed(names)), list(reversed(values)), color=bar_colors, height=0.72)
    ax.set_title("XGBoost V4 — importance des variables (30 vars, Meta 3D + Multi-capteurs)", loc="left", fontweight="bold")
    ax.set_xlabel("Gain moyen des splits (unité relative)")
    ax.text(0, -0.14, "Gain XGBoost (vert = hauteur 3D Meta), pas SHAP. Association statistique, pas causalité.", transform=ax.transAxes, fontsize=8, color="#414b59")
    ax.spines[["top", "right"]].set_visible(False)
    fig.subplots_adjust(left=0.31, bottom=0.17)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()
