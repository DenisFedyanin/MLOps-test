"""
Использование обученной модели для предсказаний.

Здесь мы загружаем сохранённую модель и кормим ей новые данные.
"""

from collections.abc import Iterable

import pandas as pd

from src.data import FEATURE_NAMES
from src.evaluate import load_model

# Имена видов в человеко-читаемом виде.
# Модель возвращает 0, 1, 2 — мы превращаем в названия.
SPECIES_NAMES = {
    0: "setosa",
    1: "versicolor",
    2: "virginica",
}


def predict_one(
    sepal_length: float,
    sepal_width: float,
    petal_length: float,
    petal_width: float,
) -> dict:
    """
    Предсказывает вид ириса по 4 измерениям.

    Пример
    ------
    >>> predict_one(5.1, 3.5, 1.4, 0.2)
    {'species_id': 0, 'species_name': 'setosa', 'probabilities': {...}}
    """
    model = load_model()

    # Модель ждёт pandas DataFrame с теми же именами колонок, что были при обучении.
    X = pd.DataFrame(
        [[sepal_length, sepal_width, petal_length, petal_width]],
        columns=FEATURE_NAMES,
    )

    species_id = int(model.predict(X)[0])
    probs = model.predict_proba(X)[0]

    return {
        "species_id": species_id,
        "species_name": SPECIES_NAMES[species_id],
        "probabilities": {
            SPECIES_NAMES[i]: round(float(p), 4)
            for i, p in enumerate(probs)
        },
    }


def predict_batch(rows: Iterable[dict]) -> list[dict]:
    """Предсказание для пачки записей сразу — это быстрее, чем по одной."""
    model = load_model()
    X = pd.DataFrame(rows, columns=FEATURE_NAMES)
    species_ids = model.predict(X)
    return [
        {"species_id": int(sid), "species_name": SPECIES_NAMES[int(sid)]}
        for sid in species_ids
    ]


if __name__ == "__main__":
    # Демонстрация: предсказываем для одного цветка
    example = predict_one(5.1, 3.5, 1.4, 0.2)
    print("Пример предсказания:")
    print(example)
