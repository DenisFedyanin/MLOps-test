"""
HTTP API для модели.

Что это?
--------
FastAPI — фреймворк, который превращает Python-функции в веб-сервис.
После запуска сервера можно "спросить" у модели предсказание по сети,
отправив HTTP-запрос (как делает браузер, когда открывает сайт).

Пример запроса (после `make serve`):
    curl -X POST http://localhost:8000/predict \\
         -H "Content-Type: application/json" \\
         -d '{"sepal_length": 5.1, "sepal_width": 3.5,
              "petal_length": 1.4, "petal_width": 0.2}'

Откройте http://localhost:8000/docs — там интерактивная документация
(Swagger UI), в которой можно потыкать API прямо из браузера.
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.predict import predict_one

# Создаём приложение
app = FastAPI(
    title="Iris Classifier API",
    description="Учебный MLOps-проект: классификация ирисов",
    version="1.0.0",
)


# Pydantic-модель описывает, какие данные мы ждём от пользователя.
# Field(..., gt=0) значит "обязательное число больше нуля".
# Если кто-то пришлёт мусор — FastAPI сам вернёт ошибку 422.
class IrisFeatures(BaseModel):
    sepal_length: float = Field(..., gt=0, le=20, json_schema_extra={"example": 5.1})
    sepal_width: float = Field(..., gt=0, le=20, json_schema_extra={"example": 3.5})
    petal_length: float = Field(..., gt=0, le=20, json_schema_extra={"example": 1.4})
    petal_width: float = Field(..., gt=0, le=20, json_schema_extra={"example": 0.2})


class PredictionResponse(BaseModel):
    species_id: int
    species_name: str
    probabilities: dict[str, float]


@app.get("/")
def root():
    """Корневая страница. Просто говорит, что сервис жив."""
    return {
        "service": "Iris Classifier",
        "status": "ok",
        "docs": "/docs",
    }


@app.get("/health")
def health():
    """
    Health-check для мониторинга.
    Kubernetes/Docker дёргает этот ручку, чтобы понять, жив ли сервис.
    """
    return {"status": "healthy"}


@app.post("/predict", response_model=PredictionResponse)
def predict(features: IrisFeatures):
    """
    Главная ручка: принимает 4 измерения цветка, возвращает предсказание.
    """
    try:
        result = predict_one(
            sepal_length=features.sepal_length,
            sepal_width=features.sepal_width,
            petal_length=features.petal_length,
            petal_width=features.petal_width,
        )
        return result
    except FileNotFoundError as e:
        # Если модель не обучена — отдаём понятную ошибку 503.
        raise HTTPException(status_code=503, detail=str(e)) from e


def run():
    """Запуск сервера через `python -m src.api`."""
    import uvicorn

    from src.config import load_config
    cfg = load_config()["api"]
    uvicorn.run(
        "src.api:app",
        host=cfg["host"],
        port=cfg["port"],
        reload=False,
    )


if __name__ == "__main__":
    run()
