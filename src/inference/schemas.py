from typing import List
from pydantic import BaseModel, Field


class PredictionRequest(BaseModel):
    """
    Request schema for wine quality prediction.
    Feature names MUST match training data exactly.
    """

    fixed_acidity: float = Field(..., example=7.4)
    volatile_acidity: float = Field(..., example=0.7)
    citric_acid: float = Field(..., example=0.0)
    residual_sugar: float = Field(..., example=1.9)
    chlorides: float = Field(..., example=0.076)
    free_sulfur_dioxide: float = Field(..., example=11.0)
    total_sulfur_dioxide: float = Field(..., example=34.0)
    density: float = Field(..., example=0.9978)
    pH: float = Field(..., example=3.51)
    sulphates: float = Field(..., example=0.56)
    alcohol: float = Field(..., example=9.4)

    class Config:
        extra = "forbid"  # Reject unknown fields


class BatchPredictionRequest(BaseModel):
    """
    Batch inference support.
    """
    records: List[PredictionRequest]


class PredictionResponse(BaseModel):
    """
    Response schema for prediction output.
    """
    prediction: int
    model_name: str
    model_version: str


class BatchPredictionResponse(BaseModel):
    predictions: List[PredictionResponse]

