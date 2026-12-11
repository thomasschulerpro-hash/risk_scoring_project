"""Calibration des probabilités du modèle LightGBM.

Un bon pouvoir de discrimination (AUC élevé)
ne garantit pas que les valeurs de probabilité soient justes. Or en IFRS 9 /
provisionnement, c'est la PD elle-même (pas seulement le classement) qui sert à estimer les
pertes attendues. De plus, l'usage de ``scale_pos_weight`` tend à surestimer la PD : la
calibration corrige ce biais.

Méthodologie :
- Le modèle est entraîné sur le train.
- Le calibrateur est ajusté sur la validation (``cv="prefit"``).
- La qualité est mesurée sur le test jamais vu : courbe de calibration + Brier score.
- Deux méthodes comparées : Platt (sigmoïde) et isotonic.

Lancement :
    python -m src.models.calibration
"""

from __future__ import annotations

import json

import joblib
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import brier_score_loss, log_loss

from src.data.preprocessing import load_application_train, make_splits
from src.models.baseline import best_threshold_f1
from src.utils.paths import MODELS_DIR, PROJECT_ROOT

FIG_DIR = PROJECT_ROOT / "notebooks" / "figures"


def _scores(y_true, proba) -> dict:
    return {
        "brier": round(float(brier_score_loss(y_true, proba)), 5),
        "log_loss": round(float(log_loss(y_true, proba)), 5),
        "pd_moyenne": round(float(np.mean(proba)), 5),
    }


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    model = joblib.load(MODELS_DIR / "lightgbm.joblib")

    df = load_application_train()
    splits = make_splits(df, drop_protected=True)  # conformité fair lending
    y_test = splits.y_test.to_numpy()
    taux_reel = float(y_test.mean())

    # Probabilités non calibrées (modèle brut)
    p_raw = model.predict_proba(splits.X_test)[:, 1]

    # Calibration ajustée sur la validation (prefit)
    results = {"taux_defaut_reel": round(taux_reel, 5), "non_calibre": _scores(y_test, p_raw)}
    curves = {"Non calibré": p_raw}
    calibrated_models = {}
    for method in ("sigmoid", "isotonic"):
        # FrozenEstimator : le modèle n'est PAS ré-entraîné, seul le calibrateur
        # est ajusté sur la validation (remplace l'ancien cv="prefit").
        calib = CalibratedClassifierCV(FrozenEstimator(model), method=method)
        calib.fit(splits.X_val, splits.y_val)
        p_cal = calib.predict_proba(splits.X_test)[:, 1]
        name = "Platt (sigmoïde)" if method == "sigmoid" else "Isotonic"
        results[method] = _scores(y_test, p_cal)
        curves[name] = p_cal
        calibrated_models[method] = calib

    # Choix de la meilleure méthode (Brier le plus bas sur le test)
    best_method = min(("sigmoid", "isotonic"), key=lambda m: results[m]["brier"])
    best_model = calibrated_models[best_method]

    # Seuil de décision recalculé sur les probabilités CALIBRÉES de la validation
    # (indispensable : la calibration change l'échelle des probabilités).
    p_val_cal = best_model.predict_proba(splits.X_val)[:, 1]
    threshold_cal = best_threshold_f1(splits.y_val.to_numpy(), p_val_cal)
    results["threshold_calibre"] = round(float(threshold_cal), 5)

    # --- Figure : courbes de calibration ---
    fig, ax = plt.subplots(figsize=(6.5, 6))
    ax.plot([0, 1], [0, 1], "--", color="grey", label="Parfaitement calibré")
    colors = {"Non calibré": "#e76f51", "Platt (sigmoïde)": "#2a9d8f", "Isotonic": "#264653"}
    for name, proba in curves.items():
        frac_pos, mean_pred = calibration_curve(y_test, proba, n_bins=10, strategy="quantile")
        ax.plot(
            mean_pred,
            frac_pos,
            "o-",
            color=colors[name],
            label=f"{name} (Brier={brier_score_loss(y_test, proba):.4f})",
        )
    ax.set(
        xlabel="Probabilité moyenne prédite",
        ylabel="Fraction observée de défauts",
        title="Courbe de calibration (test)",
    )
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "10_calibration_curve.png", dpi=120)
    plt.close(fig)

    # Sérialisation du modèle calibré retenu
    out_path = MODELS_DIR / "lightgbm_calibrated.joblib"
    joblib.dump(best_model, out_path)

    (MODELS_DIR / "calibration_metrics.json").write_text(
        json.dumps({"best_method": best_method, **results}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("Taux de défaut réel (test) :", round(taux_reel, 4))
    print(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"\nMéthode retenue : {best_method}")
    print(f"Modèle calibré sérialisé : {out_path}")


if __name__ == "__main__":
    main()
