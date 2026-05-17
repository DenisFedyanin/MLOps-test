"""
Модуль для работы с данными.

Что такое "данные" в нашем проекте?
-----------------------------------
Мы решаем задачу классификации ирисов (цветов).
У каждого цветка измерены 4 признака:
    1. sepal_length — длина чашелистика
    2. sepal_width  — ширина чашелистика
    3. petal_length — длина лепестка
    4. petal_width  — ширина лепестка

Нужно по этим 4 числам угадать вид ириса:
    0 = setosa, 1 = versicolor, 2 = virginica

Этот датасет — классический "Hello World" в машинном обучении.
"""

from pathlib import Path

import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

from src.config import get_absolute_path, load_config

# Имена колонок — пусть будут на английском, как принято в ML
FEATURE_NAMES = [
    "sepal_length",
    "sepal_width",
    "petal_length",
    "petal_width",
]
TARGET_NAME = "species"


def download_data() -> pd.DataFrame:
    """
    Скачивает датасет ирисов.

    На самом деле он уже встроен в scikit-learn, так что мы его просто берём
    оттуда и оформляем как pandas DataFrame (таблицу).
    """
    iris = load_iris()
    df = pd.DataFrame(iris.data, columns=FEATURE_NAMES)
    df[TARGET_NAME] = iris.target
    return df


def save_raw_data() -> Path:
    """
    Сохраняет сырые данные в data/raw/iris.csv.

    "Сырые" — значит как есть, без предобработки.
    Это важная практика MLOps: всегда храним исходные данные отдельно.
    """
    config = load_config()
    df = download_data()

    path = get_absolute_path(config["data"]["raw_path"])
    # Создаём папку, если её ещё нет (как `mkdir -p` в Linux)
    path.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(path, index=False)
    print(f"[data] Сохранено сырых данных: {len(df)} строк -> {path}")
    return path


def load_data() -> pd.DataFrame:
    """
    Загружает данные с диска.

    Если файла нет — сначала скачивает и сохраняет.
    """
    config = load_config()
    path = get_absolute_path(config["data"]["raw_path"])

    if not path.exists():
        print("[data] Сырых данных нет, скачиваем...")
        save_raw_data()

    return pd.read_csv(path)


def split_data(df: pd.DataFrame):
    """
    Делит данные на:
      - X_train, y_train — для обучения модели
      - X_test, y_test   — для проверки качества

    Почему важно делить?
    --------------------
    Если проверять модель на тех же данных, на которых она училась,
    она покажет 100% — но это будет враньё (как готовиться к экзамену
    по списку ответов). Поэтому отделяем "тестовую" часть, которую
    модель не увидит во время обучения.
    """
    config = load_config()
    test_size = config["data"]["test_size"]
    random_state = config["data"]["random_state"]

    X = df[FEATURE_NAMES]
    y = df[TARGET_NAME]

    # stratify=y гарантирует, что в train и test будет одинаковая пропорция классов
    return train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )


if __name__ == "__main__":
    # Если запустить этот файл напрямую (python -m src.data),
    # он скачает и сохранит данные.
    save_raw_data()
