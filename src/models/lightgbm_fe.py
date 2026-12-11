"""LightGBM sur données enrichies (feature engineering multi-tables).

Même configuration et même split que le LightGBM « application seule » :
on isole ainsi l'apport du feature engineering sur la performance.

Lancement (après `python -m src.data.features`) :
    python -m src.models.lightgbm_fe
"""

from __future__ import annotations

import json

import joblib
import matplotlib
import pandas as pd

matplotlib.use("Agg")
import lightgbm as lgb
from sklearn.pipeline import Pipeline

from src.data.preprocessing import RANDOM_STATE, build_preprocessor, make_splits
from src.evaluation.metrics import compute_metrics
from src.models.baseline import best_threshold_f1, plot_roc_pr
from src.models.lightgbm_model import plot_importances
from src.utils.paths import MODELS_DIR, PROCESSED_DIR, PROJECT_ROOT, ensure_dirs

FIG_DIR = PROJECT_ROOT / "notebooks" / "figures"


def main() -> None:
    ensure_dirs()
    path = PROCESSED_DIR / "train_enriched.parquet"
    print(f"Chargement du dataset enrichi : {path}")
    df = pd.read_parquet(path)
    print("Dimensions :", df.shape)
    splits = make_splits(df)  # même seed => même découpage que le modèle de base

    prep = build_preprocessor(splits.X_train)
    X_train = prep.fit_transform(splits.X_train, splits.y_train)
    X_val = prep.transform(splits.X_val)
    X_test = prep.transform(splits.X_test)
    feature_names = prep.get_feature_names_out()

    n_pos = int(splits.y_train.sum())
    scale_pos_weight = (len(splits.y_train) - n_pos) / n_pos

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
    print("Entraînement LightGBM enrichi ...")
    clf.fit(
        X_train,
        splits.y_train,
        eval_set=[(X_val, splits.y_val)],
        eval_metric="auc",
        callbacks=[lgb.early_stopping(100, first_metric_only=True), lgb.log_evaluation(0)],
    )
    print(f"Arbres retenus : {clf.best_iteration_}")

    p_val = clf.predict_proba(X_val)[:, 1]
    p_test = clf.predict_proba(X_test)[:, 1]
    threshold = best_threshold_f1(splits.y_val.to_numpy(), p_val)
    m_val = compute_metrics(splits.y_val.to_numpy(), p_val, threshold)
    m_test = compute_metrics(splits.y_test.to_numpy(), p_test, threshold)
    print("\n--- VALIDATION ---")
    print(m_val.summary())
    print("\n--- TEST (jamais vu) ---")
    print(m_test.summary())

    model = Pipeline(steps=[("prep", prep), ("clf", clf)])
    joblib.dump(model, MODELS_DIR / "lightgbm_fe.joblib")
    (MODELS_DIR / "lightgbm_fe_metrics.json").write_text(
        json.dumps(
            {
                "threshold": threshold,
                "best_iteration": int(clf.best_iteration_),
                "n_features": int(X_train.shape[1]),
                "validation": m_val.to_dict(),
                "test": m_test.to_dict(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plot_roc_pr(splits.y_test.to_numpy(), p_test, FIG_DIR / "11_lightgbm_fe_roc_pr.png")
    plot_importances(
        feature_names, clf.feature_importances_, FIG_DIR / "12_lightgbm_fe_importances.png"
    )

    # Comparaison des trois modèles sur le test
    rows = {"LightGBM enrichi (FE)": m_test.to_dict()}
    for name, file in [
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
