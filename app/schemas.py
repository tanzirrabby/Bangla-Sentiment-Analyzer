from typing import List

from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, description='Single Bangla text for sentiment prediction')


class PredictBatchRequest(BaseModel):
    texts: List[str] = Field(..., min_length=1, description='Batch of Bangla texts')


class PredictionResult(BaseModel):
    label: str
    label_id: int
    confidence: float


class PredictResponse(BaseModel):
    text: str
    prediction: PredictionResult


class PredictBatchResponse(BaseModel):
    results: List[PredictResponse]
