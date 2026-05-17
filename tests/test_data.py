"""
Тесты для модуля данных.

Зачем тесты в MLOps?
--------------------
Чтобы случайно не сломать пайплайн, когда правишь код.
Запустил `pytest` — и сразу видно, всё ли работает.
"""

from src.data import FEATURE_NAMES, TARGET_NAME, download_data, split_data


def test_download_data_has_correct_columns():
    """Проверяем, что в данных есть все нужные колонки."""
    df = download_data()
    for col in FEATURE_NAMES + [TARGET_NAME]:
        assert col in df.columns, f"Не хватает колонки {col}"


def test_download_data_has_150_rows():
    """В классическом датасете ирисов ровно 150 цветков."""
    df = download_data()
    assert len(df) == 150


def test_target_has_three_classes():
    """Должно быть ровно 3 класса: setosa, versicolor, virginica."""
    df = download_data()
    assert df[TARGET_NAME].nunique() == 3


def test_split_data_proportions():
    """Проверяем, что разбиение train/test даёт правильные размеры."""
    df = download_data()
    X_train, X_test, y_train, y_test = split_data(df)

    # 80/20 от 150 = 120/30
    assert len(X_train) == 120
    assert len(X_test) == 30
    # Колонки в X должны совпадать с FEATURE_NAMES
    assert list(X_train.columns) == FEATURE_NAMES
