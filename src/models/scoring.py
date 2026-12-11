"""Service de scoring : charge les modèles et score un dossier avec explication SHAP.

Logique séparée de l'API (FastAPI) pour être testable indépendamment. Les modèles et
l'explainer SHAP sont chargés une seule fois (cache module).
"""

from __future__ import annotations

import json
from functools import lru_cache
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap

from src.utils.paths import MODELS_DIR


@lru_cache(maxsize=1)
def _load_state() -> dict[str, Any]:
    """Charge modèles, gabarit, seuil et explainer SHAP (une seule fois)."""
    template = json.loads((MODELS_DIR / "feature_template.json").read_text(encoding="utf-8"))
    calibrated = joblib.load(MODELS_DIR / "lightgbm_calibrated.joblib")
    base = joblib.load(MODELS_DIR / "lightgbm.joblib")
    prep = base.named_steps["prep"]
    clf = base.named_steps["clf"]
    # Seuil de décision : on privilégie le seuil coût métier (minimise le coût
    # attendu FN >> FP) s'il est disponible, sinon le seuil F1 calibré.
    bt_file = MODELS_DIR / "business_threshold.json"
    if bt_file.exists():
        threshold = float(json.loads(bt_file.read_text(encoding="utf-8"))["threshold"])
    else:
        calib_metrics = json.loads(
            (MODELS_DIR / "calibration_metrics.json").read_text(encoding="utf-8")
        )
        threshold = float(calib_metrics["threshold_calibre"])
    feature_names = [n.split("__", 1)[-1] for n in prep.get_feature_names_out()]
    return {
        "template": template,
        "calibrated": calibrated,
        "prep": prep,
        "explainer": shap.TreeExplainer(clf),
        "feature_names": feature_names,
        "threshold": threshold,
    }


def build_feature_row(features: dict[str, Any]) -> pd.DataFrame:
    """Construit une ligne complète (toutes les colonnes) à partir des défauts.

    Seules les variables fournies (non ``None``) remplacent les valeurs par défaut.
    """
    t = _load_state()["template"]
    row: dict[str, Any] = {}
    for col in t["columns"]:
        row[col] = t["numeric"][col] if col in t["numeric"] else t["categorical"][col]
    for key, value in features.items():
        if value is not None and key in row:
            row[key] = value
    df = pd.DataFrame([row], columns=t["columns"])
    for col in t["numeric"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in t["categorical"]:
        df[col] = df[col].astype(str)
    return df


def score_applicant(features: dict[str, Any], top_k: int = 6) -> dict[str, Any]:
    """Score un dossier : PD calibrée, décision, et principaux facteurs SHAP."""
    s = _load_state()
    df = build_feature_row(features)

    pd_hat = float(s["calibrated"].predict_proba(df)[:, 1][0])
    decision = "refusé" if pd_hat >= s["threshold"] else "accordé"

    # Explication SHAP du dossier (sur le modèle de base ; la calibration est monotone)
    X_t = s["prep"].transform(df)
    if hasattr(X_t, "toarray"):
        X_t = X_t.toarray()
    expl = s["explainer"](X_t)
    vals = expl.values
    if vals.ndim == 3:
        vals = vals[:, :, 1]
    vals = vals[0]
    order = np.argsort(np.abs(vals))[::-1][:top_k]
    top_factors = [
        {
            "variable": s["feature_names"][j],
            "contribution": round(float(vals[j]), 4),
            "sens": "augmente le risque" if vals[j] > 0 else "diminue le risque",
        }
        for j in order
    ]
    return {
        "probability_default": round(pd_hat, 4),
        "decision": decision,
        "threshold": round(s["threshold"], 4),
        "top_factors": top_factors,
    }
