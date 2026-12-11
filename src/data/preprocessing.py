"""Préparation des données Home Credit - sans fuite de données.

Principes anti-fuite (regardés de près par les équipes risque) :
- On sépare d'abord les jeux train / validation / test, de façon stratifiée
  sur la cible (le taux de défaut est faible).
- Le préprocessing (imputation, standardisation, encodage) est encapsulé dans un
  ``Pipeline`` scikit-learn qui n'est ajusté que sur le train. Les statistiques
  (médianes, moyennes, catégories) ne voient jamais la validation ni le test.
- On ne touche qu'à ``application_train.csv`` : toutes ses variables sont connues
  au moment de la demande (pas d'information postérieure à l'octroi).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.utils.paths import RAW_DIR

TARGET = "TARGET"
ID_COL = "SK_ID_CURR"
RANDOM_STATE = 42

# Valeur sentinelle connue dans Home Credit : les chômeurs/retraités ont
# DAYS_EMPLOYED = 365243 (≈ 1000 ans), ce qui fausse toute statistique.
DAYS_EMPLOYED_ANOMALY = 365243

# Variables protégées / proxys à exclure pour la conformité fair lending
# (non-discrimination). Le genre est prohibé (UE, arrêt Test-Achats ; US, ECOA) ;
# le statut familial et le nombre d'enfants sont des critères protégés / proxys du
# sexe (risque de discrimination indirecte).
PROTECTED_COLS = ["CODE_GENDER", "NAME_FAMILY_STATUS", "CNT_CHILDREN", "CNT_FAM_MEMBERS"]


@dataclass
class DataSplits:
    """Jeux de données séparés (features brutes, non transformées)."""

    X_train: pd.DataFrame
    X_val: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_val: pd.Series
    y_test: pd.Series

    def shapes(self) -> dict:
        return {
            "train": self.X_train.shape,
            "val": self.X_val.shape,
            "test": self.X_test.shape,
            "taux_defaut_train": round(float(self.y_train.mean()), 4),
            "taux_defaut_val": round(float(self.y_val.mean()), 4),
            "taux_defaut_test": round(float(self.y_test.mean()), 4),
        }


def load_application_train() -> pd.DataFrame:
    """Charge la table principale et corrige l'anomalie DAYS_EMPLOYED."""
    df = pd.read_csv(RAW_DIR / "application_train.csv")
    if "DAYS_EMPLOYED" in df.columns:
        df["DAYS_EMPLOYED"] = df["DAYS_EMPLOYED"].replace(DAYS_EMPLOYED_ANOMALY, np.nan)
    return df


def make_splits(
    df: pd.DataFrame,
    val_size: float = 0.2,
    test_size: float = 0.2,
    random_state: int = RANDOM_STATE,
    drop_protected: bool = False,
) -> DataSplits:
    """Sépare en train / validation / test de façon stratifiée sur la cible.

    L'identifiant ``SK_ID_CURR`` est retiré des features. Si ``drop_protected`` est
    True, les variables protégées (``PROTECTED_COLS``) sont aussi retirées - c'est le
    cas pour le modèle de décision déployé (API/démo), afin de respecter les règles de
    non-discrimination.
    """
    y = df[TARGET].astype(int)
    to_drop = [TARGET, ID_COL]
    if drop_protected:
        to_drop += PROTECTED_COLS
    X = df.drop(columns=[c for c in to_drop if c in df.columns])

    # 1) on isole le test
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
    # 2) on isole la validation à partir du reste
    val_ratio = val_size / (1.0 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval,
        y_trainval,
        test_size=val_ratio,
        stratify=y_trainval,
        random_state=random_state,
    )
    return DataSplits(X_train, X_val, X_test, y_train, y_val, y_test)


def split_columns(X: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Sépare les colonnes numériques et catégorielles."""
    numeric = X.select_dtypes(include="number").columns.tolist()
    categorical = X.select_dtypes(exclude="number").columns.tolist()
    return numeric, categorical


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Construit le préprocesseur (imputation + standardisation + one-hot).

    À insérer dans un ``Pipeline`` et à n'ajuster que sur le train.
    """
    numeric, categorical = split_columns(X)

    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=True)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, numeric),
            ("cat", categorical_pipe, categorical),
        ]
    )
