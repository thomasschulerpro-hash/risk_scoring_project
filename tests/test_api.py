"""Tests de l'API de scoring (endpoint /predict)."""

import pytest
from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)


def test_predict_returns_valid_score():
    """Une requête valide renvoie une PD dans [0, 1], une décision et des facteurs."""
    payload = {
        "EXT_SOURCE_1": 0.3,
        "EXT_SOURCE_2": 0.3,
        "EXT_SOURCE_3": 0.3,
        "AGE_YEARS": 30,
        "AMT_INCOME_TOTAL": 120000,
        "AMT_CREDIT": 600000,
    }
    r = client.post("/predict", json=payload)
    assert r.status_code == 200
    data = r.json()
    assert 0.0 <= data["probability_default"] <= 1.0
    assert data["decision"] in ("accordé", "refusé")
    assert len(data["top_factors"]) >= 1
    assert {"variable", "contribution", "sens"} <= set(data["top_factors"][0])


def test_risky_profile_scores_higher_than_safe():
    """Un profil risqué (scores externes faibles, jeune) doit avoir une PD plus élevée."""
    risky = {"EXT_SOURCE_1": 0.05, "EXT_SOURCE_2": 0.05, "EXT_SOURCE_3": 0.05, "AGE_YEARS": 22}
    safe = {"EXT_SOURCE_1": 0.9, "EXT_SOURCE_2": 0.9, "EXT_SOURCE_3": 0.9, "AGE_YEARS": 55}
    pd_risky = client.post("/predict", json=risky).json()["probability_default"]
    pd_safe = client.post("/predict", json=safe).json()["probability_default"]
    assert pd_risky > pd_safe


def test_empty_payload_uses_defaults():
    """Une requête vide est acceptée (toutes les variables prennent leurs défauts)."""
    r = client.post("/predict", json={})
    assert r.status_code == 200
    assert 0.0 <= r.json()["probability_default"] <= 1.0


@pytest.mark.parametrize("bad", [{"EXT_SOURCE_1": 5}, {"AGE_YEARS": 10}])
def test_validation_errors(bad):
    """Les bornes Pydantic rejettent les valeurs aberrantes (422)."""
    r = client.post("/predict", json=bad)
    assert r.status_code == 422
