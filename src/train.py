"""
Обучение модели.

Что значит "обучить модель"?
----------------------------
Это значит дать алгоритму много примеров (X — признаки, y — правильный ответ),
и он сам подберёт внутренние правила, чтобы по X угадывать y.

В нашем случае: показываем модели сотню цветов и говорим, какие из них
какого вида. Модель запоминает закономерности и потом сможет
определять вид новых, незнакомых цветов.
"""

import joblib
from sklearn.ensemble import RandomForestClassifier

from src.config import get_absolute_path, load_config
from src.data import load_data, split_data


def build_model() -> RandomForestClassifier:
    """
    Создаёт пустую (необученную) модель с настройками из config.yaml.
    """
    config = load_config()
    m = config["model"]

    return RandomForestClassifier(
        n_estimators=m["n_estimators"],
        max_depth=m["max_depth"],
        random_state=m["random_state"],
    )


def train_model() -> RandomForestClassifier:
    """
    Полный цикл обучения:
      1. Загружаем данные
      2. Делим на train/test
      3. Создаём модель
      4. Обучаем (.fit)
      5. Сохраняем на диск
    """
    print("[train] Загружаем данные...")
    df = load_data()

    print("[train] Делим на обучающую и тестовую выборки...")
    X_train, X_test, y_train, y_test = split_data(df)

    print(f"[train] Train: {len(X_train)} строк, Test: {len(X_test)} строк")

    print("[train] Создаём и обучаем модель...")
    model = build_model()
    model.fit(X_train, y_train)  # <-- ВОТ ТУТ модель учится

    # Сохраняем модель в файл, чтобы её можно было использовать потом
    save_path = get_absolute_path(load_config()["model"]["save_path"])
    save_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, save_path)

    print(f"[train] Модель сохранена: {save_path}")
    return model


if __name__ == "__main__":
    train_model()
