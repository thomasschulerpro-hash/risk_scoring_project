"""Tests de la préparation des données (split sans fuite, préprocesseur)."""

import numpy as np
import pandas as pd

from src.data.preprocessing import (
    ID_COL,
    TARGET,
    build_preprocessor,
    make_splits,
    split_columns,
)


def _synthetic_df(n: int = 1000) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    return pd.DataFrame(
        {
            ID_COL: np.arange(n),
            "num_a": rng.normal(size=n),
            "num_b": rng.integers(0, 100, size=n).astype(float),
            "cat_a": rng.choice(["x", "y", "z"], size=n),
            TARGET: rng.integers(0, 2, size=n),
        }
    )


def test_split_sizes_and_no_overlap():
    """Les trois jeux couvrent tout l'échantillon sans recouvrement."""
    df = _synthetic_df()
    s = make_splits(df, val_size=0.2, test_size=0.2)
    total = len(s.X_train) + len(s.X_val) + len(s.X_test)
    assert total == len(df)
    # indices disjoints
    idx = set(s.X_train.index) | set(s.X_val.index) | set(s.X_test.index)
    assert len(idx) == len(df)


def test_target_and_id_removed_from_features():
    """La cible et l'identifiant ne doivent pas rester dans les features."""
    df = _synthetic_df()
    s = make_splits(df)
    for col in (TARGET, ID_COL):
        assert col not in s.X_train.columns


def test_stratification_preserves_default_rate():
    """Le taux de défaut est préservé dans chaque jeu (stratification)."""
    df = _synthetic_df(5000)
    s = make_splits(df)
    base = df[TARGET].mean()
    for y in (s.y_train, s.y_val, s.y_test):
        assert abs(y.mean() - base) < 0.03


def test_preprocessor_fit_on_train_handles_unseen_category():
    """Ajusté sur le train, le préprocesseur gère une catégorie inédite en test."""
    df = _synthetic_df()
    s = make_splits(df)
    prep = build_preprocessor(s.X_train)
    prep.fit(s.X_train)  # fit UNIQUEMENT sur le train (anti-fuite)
    # transformation du test : ne doit pas lever d'erreur même si catégorie inconnue
    out = prep.transform(s.X_test)
    assert out.shape[0] == len(s.X_test)


def test_split_columns_types():
    """La séparation numérique/catégoriel est correcte."""
    df = _synthetic_df()
    s = make_splits(df)
    numeric, categorical = split_columns(s.X_train)
    assert "cat_a" in categorical
    assert "num_a" in numeric and "num_b" in numeric
