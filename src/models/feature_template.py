"""Génère un gabarit de features pour l'API.

L'API ne peut pas exiger les ~120 variables du modèle. On enregistre donc, à partir
du train uniquement, une valeur par défaut par variable (médiane pour les numériques,
mode pour les catégorielles). L'API partira de ces défauts et ne remplacera que les
variables fournies par l'utilisateur.

Lancement :
    python -m src.models.feature_template
"""

from __future__ import annotations

import json

from src.data.preprocessing import load_application_train, make_splits, split_columns
from src.utils.paths import MODELS_DIR


def main() -> None:
    df = load_application_train()
    splits = make_splits(df, drop_protected=True)  # conformité fair lending
    X = splits.X_train
    numeric, categorical = split_columns(X)

    template = {
        "columns": list(X.columns),
        "numeric": {c: float(X[c].median()) for c in numeric},
        "categorical": {c: str(X[c].mode(dropna=True).iloc[0]) for c in categorical},
    }
    out = MODELS_DIR / "feature_template.json"
    out.write_text(json.dumps(template, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Gabarit écrit : {out}")
    print(f"  {len(numeric)} variables numériques, {len(categorical)} catégorielles")


if __name__ == "__main__":
    main()
