"""Modèle performant - LightGBM (gradient boosting).

Comparé à la baseline logistique sur le même split (seed identique) et les
mêmes métriques, pour une comparaison honnête.

Points clés :
- Préprocessing identique à la baseline (imputation + one-hot), ajusté sur le train seul.
- Déséquilibre géré par ``scale_pos_weight = n_négatifs / n_positifs`` (pas de
  sur-échantillonnage).
- Early stopping sur la validation (AUC) pour éviter le surapprentissage.
- Seuil de décision choisi sur la validation, puis évaluation sur le test jamais vu.

Lancement :
    python -m src.models.lightgbm_model
"""

from __future__ import annotations

import json

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import lightgbm as lgb
import matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline

from src.data.preprocessing import (
    RANDOM_STATE,
    build_preprocessor,
    load_application_train,
    make_splits,
)
from src.evaluation.metrics import compute_metrics
from src.models.baseline import best_threshold_f1, plot_roc_pr
from src.utils.paths import MODELS_DIR, PROCESSED_DIR, PROJECT_ROOT, ensure_dirs

FIG_DIR = PROJECT_ROOT / "notebooks" / "figures"


def plot_importances(feature_names, importances, out_path, top: int = 20) -> None:
    """Trace les importances (gain) des variables les plus influentes."""
    order = np.argsort(importances)[-top:]
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.barh(np.array(feature_names)[order], np.array(importances)[order], color="#264653")
    ax.set_xlabel("Importance (gain)")
    ax.set_title(f"LightGBM - top {top} variables")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def main() -> None:
    ensure_dirs()
    print("Chargement des données ...")
    df = load_application_train()
    splits = make_splits(df, drop_protected=True)  # fair lending + même split

    # Préprocessing ajusté sur le train uniquement
    prep = build_preprocessor(splits.X_train)
    X_train = prep.fit_transform(splits.X_train, splits.y_train)
    X_val = prep.transform(splits.X_val)
    X_test = prep.transform(splits.X_test)
    feature_names = prep.get_feature_names_out()

    # Déséquilibre : poids de la classe positive
    n_pos = int(splits.y_train.sum())
    n_neg = int(len(splits.y_train) - n_pos)
    scale_pos_weight = n_neg / n_pos
    print(f"scale_pos_weight = {scale_pos_weight:.2f}")

    clf = lgb.LGBMClassifier(
        n_estimators=3000,
        learning_rate=0.03,
        num_leaves=31,
        max_depth=-1,
        min_child_samples=100,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=0.1,
        scale_pos_weight=scale_pos_weight,
        metric="auc",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    print("Entraînement LightGBM (early stopping sur l'AUC de la validation) ...")
    clf.fit(
        X_train,
        splits.y_train,
        eval_set=[(X_val, splits.y_val)],
        eval_metric="auc",
        # first_metric_only : on ne surveille QUE l'AUC (sinon le logloss, dégradé
        # par scale_pos_weight, déclenche un arrêt prématuré).
        callbacks=[lgb.early_stopping(100, first_metric_only=True), lgb.log_evaluation(0)],
    )
    print(f"Nombre d'arbres retenus : {clf.best_iteration_}")

    p_val = clf.predict_proba(X_val)[:, 1]
    p_test = clf.predict_proba(X_test)[:, 1]

    threshold = best_threshold_f1(splits.y_val.to_numpy(), p_val)
    print(f"Seuil retenu (F1 max sur validation) : {threshold:.3f}")

    m_val = compute_metrics(splits.y_val.to_numpy(), p_val, threshold)
    m_test = compute_metrics(splits.y_test.to_numpy(), p_test, threshold)
    print("\n--- VALIDATION ---")
    print(m_val.summary())
    print("\n--- TEST (jamais vu) ---")
    print(m_test.summary())

    # Sérialisation du pipeline complet (préprocessing déjà ajusté + modèle)
    model = Pipeline(steps=[("prep", prep), ("clf", clf)])
    model_path = MODELS_DIR / "lightgbm.joblib"
    joblib.dump(model, model_path)
    print(f"\nModèle sérialisé : {model_path}")

    metrics_path = MODELS_DIR / "lightgbm_metrics.json"
    metrics_path.write_text(
        json.dumps(
            {
                "threshold": threshold,
                "best_iteration": int(clf.best_iteration_),
                "validation": m_val.to_dict(),
                "test": m_test.to_dict(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # Figures
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plot_roc_pr(splits.y_test.to_numpy(), p_test, FIG_DIR / "05_lightgbm_roc_pr.png")
    plot_importances(
        feature_names, clf.feature_importances_, FIG_DIR / "06_lightgbm_importances.png"
    )

    # Tableau comparatif baseline vs LightGBM (sur le test)
    comparison = {"LightGBM": m_test.to_dict()}
    baseline_file = MODELS_DIR / "baseline_metrics.json"
    if baseline_file.exists():
        comparison["Régression logistique"] = json.loads(baseline_file.read_text(encoding="utf-8"))[
            "test"
        ]
    comp_df = pd.DataFrame(comparison).T[["auc", "gini", "ks", "pr_auc"]].round(4)
    comp_df.to_csv(PROCESSED_DIR / "model_comparison.csv")
    print("\n=== COMPARAISON (test) ===")
    print(comp_df.to_string())


if __name__ == "__main__":
    main()
