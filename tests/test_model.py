"""
Тесты для обучения и оценки модели.
"""

from src.evaluate import evaluate_model
from src.train import train_model


def test_train_model_returns_fitted_model():
    """После обучения модель должна уметь делать predict."""
    model = train_model()
    # Проверяем, что модель действительно обучена
    assert hasattr(model, "predict")
    assert hasattr(model, "n_classes_")
    assert model.n_classes_ == 3


def test_evaluate_meets_minimum_accuracy():
    """
    Главный тест качества: модель должна давать accuracy >= порога.
    Это типичный паттерн в MLOps — "тесты на качество модели".
    """
    # Сначала обучаем, чтобы файл модели точно существовал
    train_model()
    metrics = evaluate_model()
    assert metrics["accuracy"] >= 0.85, (
        f"Точность {metrics['accuracy']} ниже допустимой 0.85"
    )
