"""Explicabilité du modèle LightGBM avec SHAP.

SHAP (SHapley Additive exPlanations) attribue à chaque variable sa contribution à
la prédiction, de façon cohérente et additive. Deux niveaux de lecture :

- Globale : quelles variables pèsent le plus sur le risque, et dans quel sens
  (beeswarm + importance moyenne).
- Individuelle : pour un dossier donné, décomposition de la probabilité de défaut
  en contributions positives/négatives - indispensable pour justifier une décision
  de crédit (exigence réglementaire).

Lancement :
    python -m src.explain.shap_analysis
"""

from __future__ import annotations

import joblib
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap

from src.data.preprocessing import load_application_train, make_splits
from src.utils.paths import MODELS_DIR, PROJECT_ROOT

FIG_DIR = PROJECT_ROOT / "notebooks" / "figures"
SAMPLE_SIZE = 3000
RANDOM_STATE = 42


def clean_names(names) -> list[str]:
    """Retire les préfixes du ColumnTransformer (num__, cat__) pour la lisibilité."""
    return [n.split("__", 1)[-1] for n in names]


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    model = joblib.load(MODELS_DIR / "lightgbm.joblib")
    prep, clf = model.named_steps["prep"], model.named_steps["clf"]

    df = load_application_train()
    splits = make_splits(df, drop_protected=True)  # conformité fair lending

    # Échantillon du test pour l'analyse SHAP (TreeExplainer est rapide, mais on
    # limite pour des figures lisibles).
    rng = np.random.default_rng(RANDOM_STATE)
    idx = rng.choice(len(splits.X_test), size=min(SAMPLE_SIZE, len(splits.X_test)), replace=False)
    X_sample_raw = splits.X_test.iloc[idx]
    X_sample = prep.transform(X_sample_raw)
    if hasattr(X_sample, "toarray"):
        X_sample = X_sample.toarray()
    feature_names = clean_names(prep.get_feature_names_out())

    # Probabilités prédites sur l'échantillon
    proba = clf.predict_proba(X_sample)[:, 1]

    print("Calcul des valeurs SHAP (TreeExplainer) ...")
    explainer = shap.TreeExplainer(clf)
    expl = explainer(X_sample)
    # Pour un classifieur binaire, on garde la classe positive (défaut) si besoin
    values = expl.values
    if values.ndim == 3:
        values = values[:, :, 1]
        base = expl.base_values[:, 1]
    else:
        base = expl.base_values
    expl = shap.Explanation(
        values=values, base_values=base, data=X_sample, feature_names=feature_names
    )

    # --- Importance globale : beeswarm ---
    plt.figure()
    shap.plots.beeswarm(expl, max_display=20, show=False)
    plt.title("SHAP - impact des variables sur le risque de défaut")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "07_shap_beeswarm.png", dpi=120, bbox_inches="tight")
    plt.close()

    # --- Importance globale : barres (|SHAP| moyen) ---
    plt.figure()
    shap.plots.bar(expl, max_display=20, show=False)
    plt.title("SHAP - importance moyenne (|valeur SHAP|)")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "08_shap_bar.png", dpi=120, bbox_inches="tight")
    plt.close()

    # --- Explications individuelles : un dossier risqué, un dossier sain ---
    i_risky = int(np.argmax(proba))
    i_safe = int(np.argmin(proba))
    for label, i in [("risque", i_risky), ("sain", i_safe)]:
        plt.figure()
        shap.plots.waterfall(expl[i], max_display=14, show=False)
        plt.title(f"Dossier {label} - PD prédite = {proba[i]:.1%}")
        plt.tight_layout()
        plt.savefig(FIG_DIR / f"09_shap_waterfall_{label}.png", dpi=120, bbox_inches="tight")
        plt.close()

    # --- Résumé texte : top variables globales ---
    mean_abs = np.abs(values).mean(axis=0)
    order = np.argsort(mean_abs)[::-1][:12]
    print("\n=== Top variables (|SHAP| moyen) ===")
    for j in order:
        print(f"  {feature_names[j]:<28} {mean_abs[j]:.4f}")

    print(f"\nDossier le plus risqué de l'échantillon : PD = {proba[i_risky]:.1%}")
    print(f"Dossier le plus sain de l'échantillon   : PD = {proba[i_safe]:.1%}")
    print("\nFigures SHAP enregistrées dans", FIG_DIR)


if __name__ == "__main__":
    main()
