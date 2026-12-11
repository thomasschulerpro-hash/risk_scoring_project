"""Feature engineering multi-tables (Home Credit).

On enrichit la table ``application`` avec le comportement passé du client, agrégé au
niveau ``SK_ID_CURR`` à partir des tables auxiliaires. Inspiré des solutions médaillées :

- Agrégations par fenêtres temporelles : les mêmes statistiques calculées sur tout
  l'historique, puis sur les périodes récentes (1 an, 3 ans / 12 mois, 36 mois). Un
  client qui se dégrade récemment se distingue ainsi d'un client stable.
- Features de récence : caractéristiques du premier et du dernier dossier.
- Ratios métier sur la table application (endettement, effort, etc.).

Ces informations concernent le passé du client (connues au moment de
l'octroi) et les agrégations n'utilisent jamais la cible : les calculer avant le split
n'introduit aucune fuite. Le préprocessing (imputation) reste ajusté sur le train seul.

Lancement :
    python -m src.data.features
"""

from __future__ import annotations

import gc

import numpy as np
import pandas as pd

from src.data.preprocessing import load_application_train
from src.utils.paths import PROCESSED_DIR, RAW_DIR, ensure_dirs

KEY = "SK_ID_CURR"
FULL_STATS = ["mean", "max", "min", "sum", "std"]  # fenêtre « tout l'historique »
SUB_STATS = ["mean", "max", "sum"]  # fenêtres récentes (plus compact)
# Fenêtres en jours (DAYS_*, négatifs) et en mois (MONTHS_BALANCE, négatifs)
WINDOWS_DAYS = [("ALL", None), ("1Y", -365), ("3Y", -1095)]
WINDOWS_MONTHS = [("ALL", None), ("12M", -12), ("36M", -36)]


def _agg_windows(df: pd.DataFrame, time_col: str, windows, prefix: str) -> pd.DataFrame:
    """Agrège les colonnes numériques par ``SK_ID_CURR`` sur plusieurs fenêtres."""
    numeric = [c for c in df.select_dtypes("number").columns if c != KEY]
    frames = []
    for wname, thr in windows:
        stats = FULL_STATS if thr is None else SUB_STATS
        sub = df if thr is None else df[df[time_col] >= thr]
        grouped = sub.groupby(KEY)
        agg = grouped[numeric].agg(stats)
        agg.columns = [f"{prefix}_{wname}_{c}_{s}".upper() for c, s in agg.columns]
        agg[f"{prefix}_{wname}_COUNT"] = grouped.size()
        frames.append(agg)
    return pd.concat(frames, axis=1).reset_index()


def _first_last(df: pd.DataFrame, time_col: str, cols: list[str], prefix: str) -> pd.DataFrame:
    """Caractéristiques du premier et du dernier enregistrement (par récence)."""
    d = df.sort_values(time_col)
    grouped = d.groupby(KEY)[cols]
    last = grouped.last().add_prefix(f"{prefix}_LAST_")
    first = grouped.first().add_prefix(f"{prefix}_FIRST_")
    return last.join(first).reset_index()


def bureau_balance_features() -> pd.DataFrame:
    bb = pd.read_csv(RAW_DIR / "bureau_balance.csv")
    bb["IS_LATE"] = bb["STATUS"].isin(["1", "2", "3", "4", "5"]).astype(int)
    agg = (
        bb.groupby("SK_ID_BUREAU")
        .agg(
            BB_MONTHS_COUNT=("MONTHS_BALANCE", "size"),
            BB_MONTHS_MIN=("MONTHS_BALANCE", "min"),
            BB_LATE_RATE=("IS_LATE", "mean"),
            BB_LATE_SUM=("IS_LATE", "sum"),
        )
        .reset_index()
    )
    del bb
    gc.collect()
    return agg


def bureau_features() -> pd.DataFrame:
    cols = [
        KEY,
        "SK_ID_BUREAU",
        "DAYS_CREDIT",
        "CREDIT_DAY_OVERDUE",
        "DAYS_CREDIT_ENDDATE",
        "AMT_CREDIT_SUM",
        "AMT_CREDIT_SUM_DEBT",
        "AMT_CREDIT_SUM_OVERDUE",
        "CNT_CREDIT_PROLONG",
        "DAYS_CREDIT_UPDATE",
        "CREDIT_ACTIVE",
    ]
    df = pd.read_csv(RAW_DIR / "bureau.csv", usecols=cols)
    df = df.merge(bureau_balance_features(), on="SK_ID_BUREAU", how="left")
    active = (
        df.assign(is_active=(df["CREDIT_ACTIVE"] == "Active").astype(int))
        .groupby(KEY)["is_active"]
        .sum()
        .rename("BURO_ACTIVE_COUNT")
    )
    df = df.drop(columns=["SK_ID_BUREAU", "CREDIT_ACTIVE"])
    feats = _agg_windows(df, "DAYS_CREDIT", WINDOWS_DAYS, "BURO")
    fl = _first_last(
        df, "DAYS_CREDIT", ["AMT_CREDIT_SUM", "AMT_CREDIT_SUM_DEBT", "DAYS_CREDIT"], "BURO"
    )
    feats = feats.merge(fl, on=KEY, how="left").merge(active, on=KEY, how="left")
    del df
    gc.collect()
    return feats


def previous_application_features() -> pd.DataFrame:
    cols = [
        KEY,
        "AMT_ANNUITY",
        "AMT_APPLICATION",
        "AMT_CREDIT",
        "AMT_DOWN_PAYMENT",
        "DAYS_DECISION",
        "CNT_PAYMENT",
        "NAME_CONTRACT_STATUS",
    ]
    df = pd.read_csv(RAW_DIR / "previous_application.csv", usecols=cols)
    status = df.groupby(KEY)["NAME_CONTRACT_STATUS"].agg(
        PREV_APPROVED_RATE=lambda s: (s == "Approved").mean(),
        PREV_REFUSED_RATE=lambda s: (s == "Refused").mean(),
    )
    df = df.drop(columns=["NAME_CONTRACT_STATUS"])
    feats = _agg_windows(df, "DAYS_DECISION", WINDOWS_DAYS, "PREV")
    fl = _first_last(df, "DAYS_DECISION", ["AMT_CREDIT", "AMT_ANNUITY", "CNT_PAYMENT"], "PREV")
    feats = feats.merge(fl, on=KEY, how="left").merge(status, on=KEY, how="left")
    del df
    gc.collect()
    return feats


def installments_features() -> pd.DataFrame:
    cols = [KEY, "DAYS_INSTALMENT", "DAYS_ENTRY_PAYMENT", "AMT_INSTALMENT", "AMT_PAYMENT"]
    df = pd.read_csv(RAW_DIR / "installments_payments.csv", usecols=cols)
    df["DPD"] = (df["DAYS_ENTRY_PAYMENT"] - df["DAYS_INSTALMENT"]).clip(lower=0)
    df["DBD"] = (df["DAYS_INSTALMENT"] - df["DAYS_ENTRY_PAYMENT"]).clip(lower=0)
    df["PAYMENT_RATIO"] = df["AMT_PAYMENT"] / df["AMT_INSTALMENT"].replace(0, np.nan)
    df["PAYMENT_DIFF"] = df["AMT_INSTALMENT"] - df["AMT_PAYMENT"]
    feats = _agg_windows(df, "DAYS_INSTALMENT", WINDOWS_DAYS, "INST")
    del df
    gc.collect()
    return feats


def pos_cash_features() -> pd.DataFrame:
    cols = [KEY, "MONTHS_BALANCE", "SK_DPD", "SK_DPD_DEF", "CNT_INSTALMENT_FUTURE"]
    df = pd.read_csv(RAW_DIR / "POS_CASH_balance.csv", usecols=cols)
    feats = _agg_windows(df, "MONTHS_BALANCE", WINDOWS_MONTHS, "POS")
    del df
    gc.collect()
    return feats


def credit_card_features() -> pd.DataFrame:
    cols = [
        KEY,
        "MONTHS_BALANCE",
        "AMT_BALANCE",
        "AMT_CREDIT_LIMIT_ACTUAL",
        "SK_DPD",
        "AMT_DRAWINGS_CURRENT",
        "AMT_PAYMENT_CURRENT",
    ]
    df = pd.read_csv(RAW_DIR / "credit_card_balance.csv", usecols=cols)
    df["UTILISATION"] = df["AMT_BALANCE"] / df["AMT_CREDIT_LIMIT_ACTUAL"].replace(0, np.nan)
    feats = _agg_windows(df, "MONTHS_BALANCE", WINDOWS_MONTHS, "CC")
    del df
    gc.collect()
    return feats


def add_application_ratios(df: pd.DataFrame) -> pd.DataFrame:
    """Ratios métier sur la table application (endettement, effort, etc.)."""
    eps = df["AMT_INCOME_TOTAL"].replace(0, np.nan)
    df["RATIO_CREDIT_INCOME"] = df["AMT_CREDIT"] / eps
    df["RATIO_ANNUITY_INCOME"] = df["AMT_ANNUITY"] / eps
    df["RATIO_CREDIT_TERM"] = df["AMT_ANNUITY"] / df["AMT_CREDIT"].replace(0, np.nan)
    df["RATIO_GOODS_CREDIT"] = df["AMT_GOODS_PRICE"] / df["AMT_CREDIT"].replace(0, np.nan)
    df["RATIO_EMPLOYED_AGE"] = df["DAYS_EMPLOYED"] / df["DAYS_BIRTH"].replace(0, np.nan)
    df["INCOME_PER_PERSON"] = df["AMT_INCOME_TOTAL"] / df["CNT_FAM_MEMBERS"].replace(0, np.nan)
    ext = df[["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]]
    df["EXT_SOURCE_MEAN"] = ext.mean(axis=1)
    df["EXT_SOURCE_STD"] = ext.std(axis=1)
    df["EXT_SOURCE_PROD"] = ext.prod(axis=1, skipna=False)
    return df.replace([np.inf, -np.inf], np.nan)


def build_enriched_dataset() -> pd.DataFrame:
    """Charge ``application_train``, ajoute les ratios et joint les agrégations."""
    ensure_dirs()
    base = add_application_ratios(load_application_train())
    print(f"Base application (+ ratios) : {base.shape}")

    builders = {
        "bureau(+balance)": bureau_features,
        "previous_application": previous_application_features,
        "installments": installments_features,
        "pos_cash": pos_cash_features,
        "credit_card": credit_card_features,
    }
    for name, fn in builders.items():
        feats = fn()
        print(f"  + {name:22s} -> {feats.shape[1] - 1} features")
        base = base.merge(feats, on=KEY, how="left")
        del feats
        gc.collect()

    count_cols = [c for c in base.columns if c.endswith("_COUNT")]
    base[count_cols] = base[count_cols].fillna(0)
    print(f"Dataset enrichi : {base.shape}")
    return base


def main() -> None:
    df = build_enriched_dataset()
    out = PROCESSED_DIR / "train_enriched.parquet"
    df.to_parquet(out, index=False)
    print(f"Écrit : {out}  ({df.shape[0]} lignes, {df.shape[1]} colonnes)")


if __name__ == "__main__":
    main()
