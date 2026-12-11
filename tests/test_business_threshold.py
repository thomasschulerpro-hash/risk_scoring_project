"""Tests du seuil de décision piloté par le coût métier."""

import numpy as np

from src.models.business_threshold import policy_report, total_cost


def test_total_cost_counts_fn_and_fp():
    # y=1 => défaut ; on accepte si proba < seuil, on refuse sinon.
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.8, 0.2, 0.9])
    # seuil 0.5 -> refusés {0.8, 0.9}. FN = accepté & défaut = (0.2, y=1) -> 1.
    # FP = refusé & bon = (0.8, y=0) -> 1.  coût = 10*1 + 1*1 = 11
    assert total_cost(y, p, 0.5, c_fn=10, c_fp=1) == 11


def test_total_cost_weights_fn_more():
    """Avec un coût FN plus élevé, le coût total augmente quand on accepte un défaut."""
    y = np.array([1])
    p = np.array([0.1])  # accepté (< 0.5) alors que c'est un défaut -> 1 FN
    assert total_cost(y, p, 0.5, c_fn=10, c_fp=1) == 10
    assert total_cost(y, p, 0.5, c_fn=20, c_fp=1) == 20


def test_policy_report_structure():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.8, 0.2, 0.9])
    rep = policy_report(y, p, 0.5)
    assert rep["seuil"] == 0.5
    assert 0.0 <= rep["taux_acceptation"] <= 1.0
    assert 0.0 <= rep["taux_defaut_parmi_acceptes"] <= 1.0
