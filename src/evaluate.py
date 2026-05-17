"""
Оценка качества модели.

Что мы измеряем?
----------------
- accuracy (точность): доля правильных ответов. 0.95 = 95% угадали.
- precision: из тех, что модель назвала "класс А", сколько действительно класс А.
- recall: из всех реальных "класс А", сколько модель нашла.
- f1: компромисс между precision и recall.

В нашей задаче 3 класса (3 вида ирисов), и они сбалансированы,
поэтому accuracy — главная метрика.
"""

import json

import joblib
from sklearn.metrics import accuracy_score, classification_report

from src.config import get_absolute_path, load_config
from src.data import load_data, split_data


def load_model():
    """Загружает обученную модель из файла."""
    path = get_absolute_path(load_config()["model"]["save_path"])
    if not path.exists():
        raise FileNotFoundError(
            f"Модель не найдена: {path}\n"
            f"Сначала обучите её: python -m src.train"
        )
    return joblib.load(path)


def evaluate_model() -> dict:
    """
    Оценивает модель на тестовых данных и сохраняет метрики в JSON.
    """
    print("[evaluate] Загружаем модель и данные...")
    model = load_model()
    df = load_data()
    X_train, X_test, y_train, y_test = split_data(df)

    print("[evaluate] Делаем предсказания на тестовой выборке...")
    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True)

    metrics = {
        "accuracy": round(accuracy, 4),
        "n_test_samples": len(y_test),
        "per_class": {
            str(label): {
                "precision": round(report[str(label)]["precision"], 4),
                "recall": round(report[str(label)]["recall"], 4),
                "f1": round(report[str(label)]["f1-score"], 4),
            }
            for label in sorted(y_test.unique())
        },
    }

    # Сохраняем метрики в файл — это важно для MLOps:
    # позже можно сравнить разные эксперименты.
    metrics_path = get_absolute_path(load_config()["metrics"]["save_path"])
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    print(f"[evaluate] Accuracy = {accuracy:.4f}")
    print(f"[evaluate] Метрики сохранены: {metrics_path}")

    # Проверка качества: если точность ниже порога — это плохая модель.
    # В реальном CI/CD такая модель не должна попасть в продакшн.
    min_acc = load_config()["metrics"]["min_accuracy"]
    if accuracy < min_acc:
        raise ValueError(
            f"Точность {accuracy:.4f} ниже минимальной {min_acc}. "
            f"Модель отклонена!"
        )

    return metrics


if __name__ == "__main__":
    evaluate_model()
