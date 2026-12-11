"""Optimisation des hyperparamètres de LightGBM (Optuna) sur données enrichies.

Méthodo (anti-fuite) :
- Préprocessing ajusté sur le train uniquement.
- Recherche bayésienne (TPE) : chaque essai entraîne sur le train et est évalué
  sur l'AUC de la validation (avec early stopping). On ne touche jamais au test.
- Le modèle final (meilleurs paramètres, learning rate plus faible) est évalué une
  seule fois sur le test jamais vu.

Lancement (après `python -m src.data.features`) :
    python -m src.models.tune_lightgbm --trials 40 --timeout 1800
"""

from __future__ import annotations

import argparse
import json

import joblib
import matplotlib
import pandas as pd

matplotlib.use("Agg")
import lightgbm as lgb
import optuna
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline

from src.data.preprocessing import RANDOM_STATE, build_preprocessor, make_splits
from src.evaluation.metrics import compute_metrics
from src.models.baseline import best_threshold_f1, plot_roc_pr
from src.models.lightgbm_model import plot_importances
from src.utils.paths import MODELS_DIR, PROCESSED_DIR, PROJECT_ROOT, ensure_dirs

FIG_DIR = PROJECT_ROOT / "notebooks" / "figures"
optuna.logging.set_verbosity(optuna.logging.WARNING)


def run(trials: int, timeout: int) -> None:
    ensure_dirs()
    df = pd.read_parquet(PROCESSED_DIR / "train_enriched.parquet")
    print("Dataset enrichi :", df.shape)
    splits = make_splits(df)

    prep = build_preprocessor(splits.X_train)
    X_train = prep.fit_transform(splits.X_train, splits.y_train)
    X_val = prep.transform(splits.X_val)
    X_test = prep.transform(splits.X_test)

    n_pos = int(splits.y_train.sum())
    scale_pos_weight = (len(splits.y_train) - n_pos) / n_pos
    y_tr, y_va = splits.y_train, splits.y_val

    def objective(trial: optuna.Trial) -> float:
        params = dict(
            n_estimators=1500,
            learning_rate=0.05,
            num_leaves=trial.suggest_int("num_leaves", 16, 128),
            max_depth=trial.suggest_int("max_depth", 3, 12),
            min_child_samples=trial.suggest_int("min_child_samples", 20, 400),
            subsample=trial.suggest_float("subsample", 0.6, 1.0),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.5, 1.0),
            reg_alpha=trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
            min_split_gain=trial.suggest_float("min_split_gain", 0.0, 1.0),
            subsample_freq=1,
            scale_pos_weight=scale_pos_weight,
            metric="auc",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        model = lgb.LGBMClassifier(**params)
        model.fit(
            X_train,
            y_tr,
            eval_set=[(X_val, y_va)],
            eval_metric="auc",
            callbacks=[lgb.early_stopping(50, first_metric_only=True, verbose=False)],
        )
        return roc_auc_score(y_va, model.predict_proba(X_val)[:, 1])

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE),
    )
    print(f"Recherche Optuna : {trials} essais max, timeout {timeout}s ...")
    study.optimize(objective, n_trials=trials, timeout=timeout, show_progress_bar=False)
    print(f"Meilleur AUC (validation) : {study.best_value:.4f}")
    print("Meilleurs paramètres :", json.dumps(study.best_params, indent=2))

    # Modèle final : meilleurs paramètres, learning rate plus faible, plus d'arbres
    best = dict(study.best_params)
    final = lgb.LGBMClassifier(
        n_estimators=6000,
        learning_rate=0.015,
        subsample_freq=1,
        scale_pos_weight=scale_pos_weight,
        metric="auc",
        random_state=RANDOM_STATE,
        n_jobs=-1,
        **best,
    )
    final.fit(
        X_train,
        y_tr,
        eval_set=[(X_val, y_va)],
        eval_metric="auc",
        callbacks=[lgb.early_stopping(150, first_metric_only=True, verbose=False)],
    )
    print(f"Arbres retenus (modèle final) : {final.best_iteration_}")

    p_val = final.predict_proba(X_val)[:, 1]
    p_test = final.predict_proba(X_test)[:, 1]
    threshold = best_threshold_f1(y_va.to_numpy(), p_val)
    m_test = compute_metrics(splits.y_test.to_numpy(), p_test, threshold)
    print("\n--- TEST (jamais vu) ---")
    print(m_test.summary())

    model = Pipeline(steps=[("prep", prep), ("clf", final)])
    joblib.dump(model, MODELS_DIR / "lightgbm_fe_tuned.joblib")
    (MODELS_DIR / "lightgbm_fe_tuned_metrics.json").write_text(
        json.dumps(
            {
                "threshold": threshold,
                "best_iteration": int(final.best_iteration_),
                "best_params": study.best_params,
                "val_auc_optuna": round(float(study.best_value), 5),
                "n_features": int(X_train.shape[1]),
                "test": m_test.to_dict(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plot_roc_pr(splits.y_test.to_numpy(), p_test, FIG_DIR / "13_lightgbm_tuned_roc_pr.png")
    plot_importances(
        prep.get_feature_names_out(),
        final.feature_importances_,
        FIG_DIR / "14_lightgbm_tuned_importances.png",
    )

    # Comparaison finale des modèles (test)
    rows = {"LightGBM enrichi + tuning": m_test.to_dict()}
    for name, file in [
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=40)
    parser.add_argument("--timeout", type=int, default=1800)
    args = parser.parse_args()
    run(args.trials, args.timeout)


if __name__ == "__main__":
    main()
