"""
Загрузка настроек из файла config.yaml.

Зачем это нужно?
----------------
Чтобы не "захардкоживать" (не вписывать в код) пути и числа.
Если завтра нужно поменять модель — мы правим только config.yaml,
а Python-код вообще не трогаем.
"""

from pathlib import Path

import yaml

# PROJECT_ROOT — это абсолютный путь к корню проекта.
# __file__ — путь к этому файлу (src/config.py)
# .parent.parent — поднимаемся на 2 уровня вверх, к корню MLOps-test
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Путь к файлу настроек
CONFIG_PATH = PROJECT_ROOT / "config.yaml"


def load_config() -> dict:
    """
    Читает config.yaml и возвращает словарь с настройками.

    Возвращает
    ----------
    dict
        Словарь вида {"data": {...}, "model": {...}, ...}
    """
    with open(CONFIG_PATH, encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_absolute_path(relative_path: str) -> Path:
    """
    Превращает относительный путь (например, "models/model.joblib")
    в абсолютный (например, "/home/user/MLOps-test/models/model.joblib").

    Зачем? Чтобы код одинаково работал из любой папки запуска.
    """
    return PROJECT_ROOT / relative_path
