"""Tests de conformité *fair lending* : les variables protégées ne doivent pas
atteindre le modèle de décision déployé."""

import json

import numpy as np
import pandas as pd

from src.data.preprocessing import ID_COL, PROTECTED_COLS, TARGET, make_splits
from src.utils.paths import MODELS_DIR


def test_make_splits_drops_protected_columns():
    rng = np.random.default_rng(0)
    n = 400
    df = pd.DataFrame(
        {
            ID_COL: range(n),
            "num": rng.normal(size=n),
            "CODE_GENDER": rng.choice(["M", "F"], n),
            "NAME_FAMILY_STATUS": rng.choice(["A", "B"], n),
            "CNT_CHILDREN": rng.integers(0, 3, n),
            "CNT_FAM_MEMBERS": rng.integers(1, 4, n),
            TARGET: rng.integers(0, 2, n),
        }
    )
    splits = make_splits(df, drop_protected=True)
    for col in PROTECTED_COLS:
        assert col not in splits.X_train.columns
    # Sans l'option, les colonnes restent (hors cible/identifiant)
    kept = make_splits(df, drop_protected=False)
    assert "CODE_GENDER" in kept.X_train.columns


def test_feature_template_excludes_protected():
    """Le gabarit servi par l'API ne contient aucune variable protégée."""
    template = json.loads((MODELS_DIR / "feature_template.json").read_text(encoding="utf-8"))
    for col in PROTECTED_COLS:
        assert col not in template["columns"]
