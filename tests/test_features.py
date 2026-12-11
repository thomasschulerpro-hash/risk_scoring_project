"""Tests du feature engineering (ratios métier, agrégations par fenêtres)."""

import numpy as np
import pandas as pd

from src.data.features import KEY, _agg_windows, add_application_ratios


def _app_row(income=100.0):
    return pd.DataFrame(
        {
            "AMT_INCOME_TOTAL": [income],
            "AMT_CREDIT": [500.0],
            "AMT_ANNUITY": [50.0],
            "AMT_GOODS_PRICE": [400.0],
            "DAYS_EMPLOYED": [-365.0],
            "DAYS_BIRTH": [-3650.0],
            "CNT_FAM_MEMBERS": [2.0],
            "EXT_SOURCE_1": [0.2],
            "EXT_SOURCE_2": [0.4],
            "EXT_SOURCE_3": [0.6],
        }
    )


def test_ratios_values():
    out = add_application_ratios(_app_row())
    assert out["RATIO_CREDIT_INCOME"].iloc[0] == 5.0  # 500 / 100
    assert out["RATIO_ANNUITY_INCOME"].iloc[0] == 0.5  # 50 / 100
    assert abs(out["EXT_SOURCE_MEAN"].iloc[0] - 0.4) < 1e-9  # (0.2+0.4+0.6)/3


def test_ratios_zero_income_gives_nan():
    """Un revenu nul ne doit pas produire d'infini (division protégée -> NaN)."""
    out = add_application_ratios(_app_row(income=0.0))
    assert np.isnan(out["RATIO_CREDIT_INCOME"].iloc[0])


def test_agg_windows_all_window():
    """L'agrégation 'tout l'historique' calcule bien les stats par client."""
    df = pd.DataFrame({KEY: [1, 1, 2], "DAYS_CREDIT": [-10, -20, -30], "X": [1.0, 3.0, 5.0]})
    out = _agg_windows(df, "DAYS_CREDIT", [("ALL", None)], "T")
    row1 = out[out[KEY] == 1].iloc[0]
    assert row1["T_ALL_X_MEAN"] == 2.0
    assert row1["T_ALL_X_MAX"] == 3.0
    assert row1["T_ALL_X_MIN"] == 1.0
    assert row1["T_ALL_COUNT"] == 2
