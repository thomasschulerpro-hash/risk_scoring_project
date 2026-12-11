"""Métriques d'évaluation adaptées au risque de crédit.

On privilégie des métriques robustes au déséquilibre de classes :
- AUC-ROC : capacité de discrimination globale.
- Gini = 2·AUC − 1 : forme standard dans le scoring crédit.
- KS (Kolmogorov–Smirnov) : écart maximal entre les distributions cumulées
  des bons et des mauvais payeurs - très utilisé en risque pour mesurer la séparation.
- AUC-PR (average precision) : pertinente quand la classe positive (défaut) est rare.
- Métriques à un seuil : precision, recall, F1, matrice de confusion.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def gini(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Coefficient de Gini = 2·AUC − 1."""
    return 2.0 * roc_auc_score(y_true, y_score) - 1.0


def ks_statistic(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Statistique de Kolmogorov–Smirnov.

    Écart maximal entre le taux de vrais positifs (défauts bien classés) et le
    taux de faux positifs le long des seuils. Plus il est élevé, mieux le score
    sépare les défauts des non-défauts.
    """
    fpr, tpr, _ = roc_curve(y_true, y_score)
    return float(np.max(tpr - fpr))


@dataclass
class CreditScoringMetrics:
    """Ensemble de métriques pour un jeu de prédictions."""

    auc: float
    gini: float
    ks: float
    pr_auc: float
    precision: float
    recall: float
    f1: float
    threshold: float
    tn: int
    fp: int
    fn: int
    tp: int

    def to_dict(self) -> dict:
        return asdict(self)

    def summary(self) -> str:
        return (
            f"AUC={self.auc:.4f} | Gini={self.gini:.4f} | KS={self.ks:.4f} | "
            f"PR-AUC={self.pr_auc:.4f}\n"
            f"@seuil={self.threshold:.3f} : precision={self.precision:.3f}, "
            f"recall={self.recall:.3f}, F1={self.f1:.3f}\n"
            f"Matrice de confusion [TN={self.tn}, FP={self.fp}, FN={self.fn}, TP={self.tp}]"
        )


def compute_metrics(
    y_true: np.ndarray, y_score: np.ndarray, threshold: float = 0.5
) -> CreditScoringMetrics:
    """Calcule l'ensemble des métriques à partir des probabilités prédites.

    Args:
        y_true: labels binaires (1 = défaut).
        y_score: probabilités prédites de défaut.
        threshold: seuil de décision pour les métriques par classe.
    """
    y_pred = (y_score >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return CreditScoringMetrics(
        auc=roc_auc_score(y_true, y_score),
        gini=gini(y_true, y_score),
        ks=ks_statistic(y_true, y_score),
        pr_auc=average_precision_score(y_true, y_score),
        precision=precision_score(y_true, y_pred, zero_division=0),
        recall=recall_score(y_true, y_pred, zero_division=0),
        f1=f1_score(y_true, y_pred, zero_division=0),
        threshold=float(threshold),
        tn=int(tn),
        fp=int(fp),
        fn=int(fn),
        tp=int(tp),
    )
