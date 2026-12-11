"""Tests des métriques de scoring crédit."""

import numpy as np
from sklearn.metrics import roc_auc_score

from src.evaluation.metrics import compute_metrics, gini, ks_statistic


def test_gini_relation_auc():
    """Gini doit valoir exactement 2·AUC − 1."""
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, size=500)
    scores = rng.random(500)
    assert abs(gini(y, scores) - (2 * roc_auc_score(y, scores) - 1)) < 1e-9


def test_perfect_separation():
    """Une séparation parfaite donne Gini = 1 et KS = 1."""
    y = np.array([0, 0, 0, 1, 1, 1])
    scores = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    assert gini(y, scores) == 1.0
    assert ks_statistic(y, scores) == 1.0


def test_ks_bounds():
    """Le KS reste dans [0, 1]."""
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, size=300)
    scores = rng.random(300)
    ks = ks_statistic(y, scores)
    assert 0.0 <= ks <= 1.0


def test_confusion_counts():
    """La matrice de confusion correspond au seuil appliqué."""
    y = np.array([0, 0, 1, 1])
    scores = np.array([0.2, 0.8, 0.4, 0.9])
    m = compute_metrics(y, scores, threshold=0.5)
    # seuil 0.5 -> prédictions [0, 1, 0, 1]
    assert (m.tn, m.fp, m.fn, m.tp) == (1, 1, 1, 1)
    assert m.tn + m.fp + m.fn + m.tp == len(y)
