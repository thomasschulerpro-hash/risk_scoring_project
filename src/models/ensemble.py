"""Ensemble de modèles par blending (anti-fuite).

Principe (Wolpert, stacked generalization version holdout) :
- Les modèles de base sont entraînés sur le train uniquement.
- Un méta-modèle (régression logistique) est entraîné sur leurs prédictions pour la
  validation, que les modèles de base n'ont jamais vue, ce qui évite toute fuite.
- Le test ne sert qu'à la mesure finale.

Modèles de base :
- LightGBM tuné (réutilisé, déjà sérialisé),
- XGBoost (autre implémentation de gradient boosting),
- Régression logistique (perspective linéaire, décorrélée des arbres).

Lancement :
    python -m src.models.ensemble
"""

from __future__ import annotations

import json

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import xgboost as xgb
from sklearn.linear_model import LogisticRegression

from src.data.preprocessing import RANDOM_STATE, make_splits
from src.evaluation.metrics import compute_metrics
from src.models.baseline import best_threshold_f1, plot_roc_pr
from src.utils.paths import MODELS_DIR, PROCESSED_DIR, PROJECT_ROOT, ensure_dirs

FIG_DIR = PROJECT_ROOT / "notebooks" / "figures"


def main() -> None:
    ensure_dirs()
    df = pd.read_parquet(PROCESSED_DIR / "train_enriched.parquet")
    splits = make_splits(df)

    # Réutilise le préprocesseur et le LightGBM déjà tunés (ajustés sur le train)
    tuned = joblib.load(MODELS_DIR / "lightgbm_fe_tuned.joblib")
    prep, lgbm = tuned.named_steps["prep"], tuned.named_steps["clf"]
    X_train = prep.transform(splits.X_train)
    X_val = prep.transform(splits.X_val)
    X_test = prep.transform(splits.X_test)

    n_pos = int(splits.y_train.sum())
    scale_pos_weight = (len(splits.y_train) - n_pos) / n_pos

    # --- Modèles de base entraînés sur le TRAIN ---
    print("Entraînement XGBoost ...")
    xgb_clf = xgb.XGBClassifier(
        n_estimators=700,
        learning_rate=0.05,
        max_depth=5,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        scale_pos_weight=scale_pos_weight,
        tree_method="hist",
        eval_metric="auc",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    xgb_clf.fit(X_train, splits.y_train)

    print("Entraînement régression logistique ...")
    logreg = LogisticRegression(
        max_iter=1000, C=0.1, class_weight="balanced", random_state=RANDOM_STATE
    )
    logreg.fit(X_train, splits.y_train)

    base_models = {"lightgbm": lgbm, "xgboost": xgb_clf, "logreg": logreg}

    def base_preds(X):
        return np.column_stack([m.predict_proba(X)[:, 1] for m in base_models.values()])

    meta_val, meta_test = base_preds(X_val), base_preds(X_test)

    # --- Méta-modèle entraîné sur la VALIDATION ---
    meta = LogisticRegression(max_iter=1000)
    meta.fit(meta_val, splits.y_val)
    p_val = meta.predict_proba(meta_val)[:, 1]
    p_test = meta.predict_proba(meta_test)[:, 1]

    # AUC de chaque base (test) pour la transparence
    y_test = splits.y_test.to_numpy()
    print("\n=== AUC des modèles de base (test) ===")
    for name, col in zip(base_models, range(meta_test.shape[1]), strict=False):
        from sklearn.metrics import roc_auc_score

        print(f"  {name:10s} AUC={roc_auc_score(y_test, meta_test[:, col]):.4f}")
    print("  poids méta :", dict(zip(base_models, meta.coef_[0].round(3), strict=False)))

    threshold = best_threshold_f1(splits.y_val.to_numpy(), p_val)
    m_test = compute_metrics(y_test, p_test, threshold)
    print("\n--- ENSEMBLE - TEST (jamais vu) ---")
    print(m_test.summary())

    # Sérialisation de l'ensemble complet
    joblib.dump(
        {"prep": prep, "base_models": base_models, "meta": meta, "threshold": threshold},
        MODELS_DIR / "ensemble.joblib",
    )
    (MODELS_DIR / "ensemble_metrics.json").write_text(
        json.dumps(
            {
                "threshold": threshold,
                "meta_weights": dict(
                    zip(base_models, meta.coef_[0].round(4).tolist(), strict=False)
                ),
                "test": m_test.to_dict(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plot_roc_pr(y_test, p_test, FIG_DIR / "15_ensemble_roc_pr.png")

    # Comparaison finale
    rows = {"Ensemble (stacking)": m_test.to_dict()}
    for name, file in [
        ("LightGBM enrichi + tuning", "lightgbm_fe_tuned_metrics.json"),
        ("LightGBM enrichi (FE)", "lightgbm_fe_metrics.json"),
        ("LightGBM (application seule)", "lightgbm_metrics.json"),
        ("Régression logistique", "baseline_metrics.json"),
    ]:
        f = MODELS_DIR / file
        if f.exists():
            rows[name] = json.loads(f.read_text(encoding="utf-8"))["test"]
    comp = pd.DataFrame(rows).T[["auc", "gini", "ks", "pr_auc"]].round(4)
    comp.to_csv(PROCESSED_DIR / "model_comparison.csv")
    print("\n=== COMPARAISON (test) ===")
    print(comp.to_string())


if __name__ == "__main__":
    main()
