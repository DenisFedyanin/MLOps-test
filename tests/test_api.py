"""
Тесты HTTP API.

Используем TestClient из FastAPI — он позволяет дёргать ручки
напрямую, без запуска настоящего сервера.
"""

from fastapi.testclient import TestClient

from src.api import app
from src.train import train_model

client = TestClient(app)


def setup_module(_):
    """Перед всеми тестами обучаем модель, чтобы она точно была на диске."""
    train_model()


def test_health_endpoint():
    """/health должен возвращать 200 OK."""
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "healthy"}


def test_predict_setosa():
    """
    Классические измерения setosa должны давать предсказание setosa.
    """
    payload = {
        "sepal_length": 5.1,
        "sepal_width": 3.5,
        "petal_length": 1.4,
        "petal_width": 0.2,
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["species_name"] == "setosa"
    assert 0.0 <= data["probabilities"]["setosa"] <= 1.0


def test_predict_validation_error():
    """Отрицательные значения должны давать ошибку валидации 422."""
    payload = {
        "sepal_length": -1.0,
        "sepal_width": 3.5,
        "petal_length": 1.4,
        "petal_width": 0.2,
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 422
