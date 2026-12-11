"""Seuil de décision piloté par le coût métier (et non par le F1).

En crédit, les deux erreurs n'ont pas le même coût :
- Faux négatif (FN) : accorder un crédit à un futur défaillant entraîne la perte d'une
  grande partie de l'exposition. Coût élevé.
- Faux positif (FP) : refuser un bon client fait perdre la marge attendue. Coût plus faible.

On choisit donc le seuil qui minimise le coût total attendu
``C_FN · #FN + C_FP · #FP`` sur la validation, puis on l'évalue sur le test.

Lien avec la calibration. Pour des probabilités calibrées, le seuil optimal admet une
forme analytique (règle de Bayes) :
    t* = C_FP / (C_FP + C_FN)
On vérifie que le seuil empirique (balayage) coïncide avec ce t* - c'est le cas si et seulement
si les probabilités sont bien calibrées. C'est pourquoi la calibration est un prérequis.

Lancement :
    python -m src.models.business_threshold --cost-fn 10 --cost-fp 1
"""

from __future__ import annotations

import argparse
import json

import joblib
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.data.preprocessing import load_application_train, make_splits
from src.utils.paths import MODELS_DIR, PROJECT_ROOT

FIG_DIR = PROJECT_ROOT / "notebooks" / "figures"


def total_cost(y_true, proba, threshold, c_fn, c_fp) -> float:
    """Coût total : on accepte si proba < threshold, on refuse sinon."""
    reject = proba >= threshold
    fn = int(np.sum((~reject) & (y_true == 1)))  # accepté mais défaut
    fp = int(np.sum(reject & (y_true == 0)))  # refusé mais bon payeur
    return c_fn * fn + c_fp * fp


def policy_report(y_true, proba, threshold) -> dict:
    """Décrit la politique de décision à un seuil donné."""
    accept = proba < threshold
    approval_rate = float(np.mean(accept))
    bad_rate_accepted = float(np.mean(y_true[accept])) if accept.any() else 0.0
    return {
        "seuil": round(float(threshold), 4),
        "taux_acceptation": round(approval_rate, 4),
        "taux_defaut_parmi_acceptes": round(bad_rate_accepted, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cost-fn", type=float, default=10.0, help="Coût d'un faux négatif (défaut accordé)."
    )
    parser.add_argument(
        "--cost-fp", type=float, default=1.0, help="Coût d'un faux positif (bon client refusé)."
    )
    args = parser.parse_args()
    c_fn, c_fp = args.cost_fn, args.cost_fp

    model = joblib.load(MODELS_DIR / "lightgbm_calibrated.joblib")
    df = load_application_train()
    splits = make_splits(df, drop_protected=True)  # conformité fair lending
    p_val = model.predict_proba(splits.X_val)[:, 1]
    p_test = model.predict_proba(splits.X_test)[:, 1]
    y_val = splits.y_val.to_numpy()
    y_test = splits.y_test.to_numpy()

    # Balayage de seuils sur la VALIDATION
    grid = np.linspace(0.01, 0.99, 197)
    costs = [total_cost(y_val, p_val, t, c_fn, c_fp) for t in grid]
    t_empirique = float(grid[int(np.argmin(costs))])

    # Seuil analytique (règle de Bayes pour probabilités calibrées)
    t_analytique = c_fp / (c_fp + c_fn)

    print(f"Coûts : FN={c_fn}, FP={c_fp}  ->  ratio {c_fn / c_fp:.0f}:1")
    print(f"Seuil analytique t* = C_FP/(C_FP+C_FN) = {t_analytique:.4f}")
    print(f"Seuil empirique (min coût sur validation) = {t_empirique:.4f}")
    print("(proches => probabilités bien calibrées)")

    # Comparaison sur le TEST : coût métier à différents seuils
    f1_threshold = json.loads(
        (MODELS_DIR / "calibration_metrics.json").read_text(encoding="utf-8")
    )["threshold_calibre"]
    print("\n=== Politique sur le TEST ===")
    for name, t in [("Naïf (0.5)", 0.5), ("Max F1", f1_threshold), ("Coût métier", t_empirique)]:
        rep = policy_report(y_test, p_test, t)
        cost = total_cost(y_test, p_test, t, c_fn, c_fp)
        print(
            f"  {name:14s} seuil={rep['seuil']:.3f}  "
            f"acceptation={rep['taux_acceptation']:.1%}  "
            f"défaut parmi acceptés={rep['taux_defaut_parmi_acceptes']:.2%}  "
            f"coût={cost}"
        )

    # Sensibilité au ratio de coûts
    print("\n=== Sensibilité (seuil analytique) ===")
    for ratio in (5, 10, 20, 50):
        print(f"  ratio {ratio:>2}:1  ->  t* = {1 / (1 + ratio):.4f}")

    # Figure : coût vs seuil (validation)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(grid, np.array(costs) / len(y_val), color="#264653", lw=2)
    ax.axvline(t_empirique, color="#e76f51", ls="--", label=f"seuil coût min = {t_empirique:.3f}")
    ax.axvline(t_analytique, color="#2a9d8f", ls=":", label=f"t* analytique = {t_analytique:.3f}")
    ax.set(
        xlabel="Seuil de décision",
        ylabel="Coût moyen par dossier",
        title=f"Coût métier vs seuil (validation) - FN={c_fn:.0f}, FP={c_fp:.0f}",
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "16_business_threshold.png", dpi=120)
    plt.close(fig)

    (MODELS_DIR / "business_threshold.json").write_text(
        json.dumps(
            {
                "cost_fn": c_fn,
                "cost_fp": c_fp,
                "threshold_analytique": round(t_analytique, 5),
                "threshold_empirique": round(t_empirique, 5),
                "threshold": round(t_empirique, 5),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSeuil coût métier retenu : {t_empirique:.4f} (sérialisé)")


if __name__ == "__main__":
    main()
