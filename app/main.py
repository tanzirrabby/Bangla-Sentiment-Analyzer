from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.config import settings
from app.inference import SentimentInferenceService
from app.schemas import (
    PredictBatchRequest,
    PredictBatchResponse,
    PredictRequest,
    PredictResponse,
    PredictionResult,
)


@asynccontextmanager
async def lifespan(application: FastAPI):
    application.state.inference = SentimentInferenceService(
        model_dir=settings.model_dir,
        max_length=settings.max_length,
    )
    yield


app = FastAPI(
    title='Bangla Sentiment Analyzer API',
    version='1.0.0',
    description='Real-time sentiment classification API for Bangla text',
    lifespan=lifespan,
)


@app.get('/health')
def health() -> dict:
    return {'status': 'ok', 'model_dir': settings.model_dir}


@app.post('/predict', response_model=PredictResponse)
def predict(payload: PredictRequest):
    pred = app.state.inference.predict(payload.text)
    return PredictResponse(text=payload.text, prediction=PredictionResult(**pred))


@app.post('/predict-batch', response_model=PredictBatchResponse)
def predict_batch(payload: PredictBatchRequest):
    predictions = app.state.inference.predict_batch(payload.texts)
    results = [
        PredictResponse(text=text, prediction=PredictionResult(**pred))
        for text, pred in zip(payload.texts, predictions)
    ]
    return PredictBatchResponse(results=results)
