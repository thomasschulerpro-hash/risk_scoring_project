"""Baseline - régression logistique pour le scoring crédit.

Modèle interprétable et standard en scoring. Points clés :
- Préprocessing ajusté uniquement sur le train (pipeline anti-fuite).
- Déséquilibre géré via ``class_weight="balanced"`` (pas de sur-échantillonnage naïf).
- Sélection du seuil de décision sur la validation (on maximise le F1), puis
  évaluation finale sur le test jamais vu.
- Sérialisation du pipeline complet + export CSV des prédictions sur le test.

Lancement :
    python -m src.models.baseline
"""

from __future__ import annotations

import json

import joblib
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve, roc_curve
from sklearn.pipeline import Pipeline

from src.data.preprocessing import (
    RANDOM_STATE,
    build_preprocessor,
    load_application_train,
    make_splits,
)
from src.evaluation.metrics import compute_metrics
from src.utils.paths import MODELS_DIR, PROCESSED_DIR, PROJECT_ROOT, ensure_dirs

FIG_DIR = PROJECT_ROOT / "notebooks" / "figures"


def best_threshold_f1(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Seuil qui maximise le F1 sur l'ensemble fourni (validation)."""
    precision, recall, thresholds = precision_recall_curve(y_true, y_score)
    f1 = np.where((precision + recall) > 0, 2 * precision * recall / (precision + recall), 0.0)
    # precision_recall_curve renvoie len(thresholds) = len(precision) - 1
    best_idx = int(np.argmax(f1[:-1]))
    return float(thresholds[best_idx])


def plot_roc_pr(y_true, y_score, out_path) -> None:
    """Trace les courbes ROC et précision-rappel côte à côte."""
    fpr, tpr, _ = roc_curve(y_true, y_score)
    precision, recall, _ = precision_recall_curve(y_true, y_score)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].plot(fpr, tpr, color="#2a9d8f", lw=2)
    axes[0].plot([0, 1], [0, 1], "--", color="grey", lw=1)
    axes[0].set(
        xlabel="Taux de faux positifs", ylabel="Taux de vrais positifs", title="Courbe ROC (test)"
    )
    axes[1].plot(recall, precision, color="#e76f51", lw=2)
    axes[1].axhline(
        y_true.mean(), ls="--", color="grey", lw=1, label=f"hasard = {y_true.mean():.3f}"
    )
    axes[1].set(xlabel="Rappel", ylabel="Précision", title="Courbe précision-rappel (test)")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def main() -> None:
    ensure_dirs()
    print("Chargement des données ...")
    df = load_application_train()
    splits = make_splits(df, drop_protected=True)  # conformité fair lending
    print("Dimensions des jeux :", json.dumps(splits.shapes(), indent=2))

    preprocessor = build_preprocessor(splits.X_train)
    model = Pipeline(
        steps=[
            ("prep", preprocessor),
            (
                "clf",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    C=0.1,
                    solver="lbfgs",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )

    print("Entraînement de la régression logistique ...")
    model.fit(splits.X_train, splits.y_train)

    # Probabilités de défaut
    p_val = model.predict_proba(splits.X_val)[:, 1]
    p_test = model.predict_proba(splits.X_test)[:, 1]

    # Seuil choisi sur la validation (on NE l'optimise jamais sur le test)
    threshold = best_threshold_f1(splits.y_val.to_numpy(), p_val)
    print(f"\nSeuil retenu (F1 max sur validation) : {threshold:.3f}")

    m_val = compute_metrics(splits.y_val.to_numpy(), p_val, threshold)
    m_test = compute_metrics(splits.y_test.to_numpy(), p_test, threshold)
    print("\n--- VALIDATION ---")
    print(m_val.summary())
    print("\n--- TEST (jamais vu) ---")
    print(m_test.summary())

    # Sérialisation du pipeline complet (préprocessing + modèle)
    model_path = MODELS_DIR / "baseline_logreg.joblib"
    joblib.dump(model, model_path)
    print(f"\nModèle sérialisé : {model_path}")

    # Sauvegarde des métriques
    metrics_path = MODELS_DIR / "baseline_metrics.json"
    metrics_path.write_text(
        json.dumps(
            {"threshold": threshold, "validation": m_val.to_dict(), "test": m_test.to_dict()},
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Métriques sauvegardées : {metrics_path}")

    # Figures ROC / PR
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plot_roc_pr(splits.y_test.to_numpy(), p_test, FIG_DIR / "04_baseline_roc_pr.png")

    # Export CSV des prédictions sur le test : sous-ensemble de variables lisibles
    # + la PD prédite et la décision. (Variables protégées déjà exclues du modèle.)
    readable_cols = [
        "NAME_CONTRACT_TYPE",
        "NAME_EDUCATION_TYPE",
        "NAME_INCOME_TYPE",
        "OCCUPATION_TYPE",
        "AMT_INCOME_TOTAL",
        "AMT_CREDIT",
        "AMT_ANNUITY",
        "AMT_GOODS_PRICE",
        "EXT_SOURCE_1",
        "EXT_SOURCE_2",
        "EXT_SOURCE_3",
    ]
    cols = [c for c in readable_cols if c in splits.X_test.columns]
    export = splits.X_test[cols].copy()
    export["AGE"] = (-splits.X_test["DAYS_BIRTH"] / 365.25).round(1)
    export["YEARS_EMPLOYED"] = (-splits.X_test["DAYS_EMPLOYED"] / 365.25).round(1)
    export["TARGET"] = splits.y_test.values
    export["PD_predite"] = p_test.round(4)
    export["decision"] = (p_test >= threshold).astype(int)
    export_path = PROCESSED_DIR / "baseline_test_predictions.csv"
    export.to_csv(export_path, index=False, encoding="utf-8-sig")
    print(f"Prédictions exportées : {export_path} ({len(export)} lignes)")


if __name__ == "__main__":
    main()
