# =============================================================================
# Makefile - удобные короткие команды для всего проекта.
#
# Как пользоваться?
#   make install   - установить зависимости
#   make data      - скачать данные
#   make train     - обучить модель
#   make evaluate  - проверить качество
#   make test      - запустить тесты
#   make serve     - запустить API
#   make all       - сделать всё по порядку
#
# Если у вас Windows и нет `make`, можно запускать команды напрямую
# (они написаны после двоеточия в каждой "цели").
# =============================================================================

.PHONY: help install data train evaluate test lint serve docker-build docker-run clean all

help:  ## Показать список команд
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-15s\033[0m %s\n", $$1, $$2}'

install:  ## Установить Python-зависимости
	pip install -r requirements.txt

data:  ## Скачать и сохранить датасет
	python -m src.data

train:  ## Обучить модель
	python -m src.train

evaluate:  ## Оценить качество модели
	python -m src.evaluate

predict:  ## Демо-предсказание для одного цветка
	python -m src.predict

test:  ## Запустить тесты
	pytest -v

lint:  ## Проверить код линтером
	ruff check src tests

format:  ## Автоматически отформатировать код
	ruff format src tests

serve:  ## Запустить HTTP-API на http://localhost:8000
	python -m src.api

docker-build:  ## Собрать Docker-образ
	docker build -t iris-mlops:latest .

docker-run:  ## Запустить контейнер с API
	docker run --rm -p 8000:8000 iris-mlops:latest

clean:  ## Удалить артефакты (модель, метрики, данные)
	rm -rf models/*.joblib metrics/*.json data/raw/*.csv data/processed/*.csv
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name .pytest_cache -exec rm -rf {} + 2>/dev/null || true

all: install data train evaluate test  ## Полный пайплайн: установить + обучить + проверить
