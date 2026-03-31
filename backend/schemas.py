from typing import List
from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: str
    loaded_models: List[str]


class TrainResponse(BaseModel):
    symbol: str
    model_type: str
    mae: float
    rmse: float
    r2: float
    message: str


class PredictionResponse(BaseModel):
    symbol: str
    model_type: str
    predicted_price: float
    current_price: float
    price_change_pct: float


class MetricsResponse(BaseModel):
    symbol: str
    model_type: str
    mae: float
    rmse: float
    r2: float
    train_size: int
    test_size: int
    test_actual: List[float]
    test_predicted: List[float]
    test_dates: List[str]


class LivePriceResponse(BaseModel):
    symbol: str
    price: float
    currency: str
    timestamp: str


class HistoricalDataResponse(BaseModel):
    symbol: str
    columns: List[str]
    data: List[dict]


class FeaturesResponse(BaseModel):
    symbol: str
    model_type: str
    importance: dict  # {feature_name: score} sorted descending


class NewsItem(BaseModel):
    title: str
    publisher: str
    link: str
    published: str


class NewsResponse(BaseModel):
    symbol: str
    news: List[NewsItem]
