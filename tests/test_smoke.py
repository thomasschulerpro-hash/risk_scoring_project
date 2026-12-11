"""Test minimal pour vérifier que l'environnement et l'API répondent."""

from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)


def test_health_endpoint():
    """L'endpoint /health doit renvoyer un statut OK."""
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
