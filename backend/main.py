import logging
import sys
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from backend import data_service, model_service
from backend.schemas import (
    HealthResponse,
    TrainResponse,
    PredictionResponse,
    MetricsResponse,
    LivePriceResponse,
    HistoricalDataResponse,
    FeaturesResponse,
    NewsItem,
    NewsResponse,
)
from ML import linearmodel, randomforest, xgboost_model, lightgbm_model, ensemble_model

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # On startup: load any models already saved on disk (restores data cache too)
    for joblib_file in config.MODELS_DIR.glob("*.joblib"):
        stem = joblib_file.stem  # e.g. "AAPL_randomforest"
        parts = stem.split("_", 1)
        if len(parts) == 2:
            sym, mtype = parts
            if mtype in config.SUPPORTED_MODELS:
                try:
                    model_service.load_model(sym, mtype)
                    logger.info(f"Pre-loaded: {sym}/{mtype}")
                except Exception as e:
                    logger.warning(f"Could not pre-load {joblib_file.name}: {e}")
    yield


app = FastAPI(
    title="Stock Prediction API",
    description="Live stock price prediction — data stays in memory, no CSV files.",
    version="3.0.0",
    lifespan=lifespan,
)


@app.get("/", response_model=HealthResponse)
def health():
    return HealthResponse(status="ok", loaded_models=model_service.list_loaded_models())


@app.post("/train/{symbol}", response_model=TrainResponse)
def train(symbol: str, model: str = "ensemble", period: str = "2y"):
    """
    Fetch live data from Yahoo Finance (in memory, no CSV) and train the selected model.
    Models: linearregression | randomforest | xgboost | ensemble (default, most accurate)
    """
    symbol = symbol.upper()
    model = model.lower()

    if model not in config.SUPPORTED_MODELS:
        raise HTTPException(400, f"model must be one of {config.SUPPORTED_MODELS}")

    try:
        if model == "linearregression":
            metrics = linearmodel.train_and_save(symbol, period)
        elif model == "randomforest":
            metrics = randomforest.train_and_save(symbol, period)
        elif model == "xgboost":
            metrics = xgboost_model.train_and_save(symbol, period)
        elif model == "lightgbm":
            metrics = lightgbm_model.train_and_save(symbol, period)
        else:  # ensemble
            metrics = ensemble_model.train_and_save(symbol, period)

        model_service.evict(symbol, model)
        # Load fresh bundle (which also restores data cache)
        bundle = model_service.load_model(symbol, model)
        model_service.store_data(symbol, bundle["data"])

        return TrainResponse(
            symbol=symbol, model_type=model,
            mae=metrics["mae"], rmse=metrics["rmse"], r2=metrics["r2"],
            message=f"Trained {model} for {symbol} — R²={metrics['r2']:.4f}",
        )
    except Exception as e:
        logger.error(f"Training failed {symbol}/{model}: {e}")
        raise HTTPException(500, str(e))


@app.get("/predict/{symbol}", response_model=PredictionResponse)
def predict(symbol: str, model: str = "ensemble"):
    """Return next-day price prediction. Data comes from in-memory cache — no CSV read."""
    symbol = symbol.upper()
    model = model.lower()
    try:
        df = model_service.get_data(symbol)
        latest = df.tail(1)
        current_price = float(df["Close"].iloc[-1])
        predicted_price = model_service.predict(symbol, model, latest)
        change_pct = (predicted_price - current_price) / current_price * 100

        return PredictionResponse(
            symbol=symbol, model_type=model,
            predicted_price=round(predicted_price, 4),
            current_price=round(current_price, 4),
            price_change_pct=round(change_pct, 4),
        )
    except FileNotFoundError as e:
        raise HTTPException(404, str(e))
    except Exception as e:
        logger.error(f"Prediction failed {symbol}/{model}: {e}")
        raise HTTPException(500, str(e))


@app.get("/data/{symbol}", response_model=HistoricalDataResponse)
def get_data(symbol: str):
    """Return historical data with all 35+ features from in-memory cache."""
    symbol = symbol.upper()
    try:
        df = model_service.get_data(symbol)
        df_reset = df.reset_index()
        df_reset["Date"] = df_reset["Date"].astype(str)
        return HistoricalDataResponse(
            symbol=symbol,
            columns=list(df_reset.columns),
            data=df_reset.to_dict(orient="records"),
        )
    except FileNotFoundError as e:
        raise HTTPException(404, str(e))


@app.get("/metrics/{symbol}", response_model=MetricsResponse)
def get_metrics(symbol: str, model: str = "ensemble"):
    symbol = symbol.upper()
    model = model.lower()
    try:
        m = model_service.get_metrics(symbol, model)
        return MetricsResponse(
            symbol=symbol, model_type=model,
            mae=m["mae"], rmse=m["rmse"], r2=m["r2"],
            train_size=m["train_size"], test_size=m["test_size"],
            test_actual=m["test_actual"],
            test_predicted=m["test_predicted"],
            test_dates=m["test_dates"],
        )
    except FileNotFoundError as e:
        raise HTTPException(404, str(e))
    except Exception as e:
        raise HTTPException(500, str(e))


@app.get("/features/{symbol}", response_model=FeaturesResponse)
def get_features(symbol: str, model: str = "ensemble"):
    """Return feature importance scores (available for RF, XGBoost, Ensemble)."""
    symbol = symbol.upper()
    model = model.lower()
    try:
        importance = model_service.get_feature_importance(symbol, model)
        return FeaturesResponse(symbol=symbol, model_type=model, importance=importance)
    except FileNotFoundError as e:
        raise HTTPException(404, str(e))
    except Exception as e:
        raise HTTPException(500, str(e))


@app.get("/live/{symbol}", response_model=LivePriceResponse)
def live_price(symbol: str):
    """Return current market price from Yahoo Finance (real-time)."""
    try:
        result = data_service.get_live_price(symbol)
        return LivePriceResponse(**result)
    except ValueError as e:
        raise HTTPException(404, str(e))
    except Exception as e:
        raise HTTPException(502, f"Failed to fetch live data: {e}")


@app.get("/news/{symbol}", response_model=NewsResponse)
def get_news(symbol: str, limit: int = 8):
    """Return latest news headlines for a ticker from Yahoo Finance."""
    import yfinance as yf
    from datetime import datetime, timezone
    symbol = symbol.upper()
    try:
        ticker = yf.Ticker(symbol)
        raw_news = ticker.news or []
        items = []
        for article in raw_news[:limit]:
            content = article.get("content", {})
            title = content.get("title", article.get("title", ""))
            publisher = content.get("provider", {}).get("displayName", article.get("publisher", ""))
            link = content.get("canonicalUrl", {}).get("url", article.get("link", ""))
            pub_ts = content.get("pubDate", article.get("providerPublishTime", 0))
            if isinstance(pub_ts, str):
                published = pub_ts[:10]
            elif isinstance(pub_ts, (int, float)) and pub_ts:
                published = datetime.fromtimestamp(pub_ts, tz=timezone.utc).strftime("%Y-%m-%d")
            else:
                published = ""
            if title:
                items.append(NewsItem(title=title, publisher=publisher, link=link, published=published))
        return NewsResponse(symbol=symbol, news=items)
    except Exception as e:
        logger.error(f"News fetch failed for {symbol}: {e}")
        return NewsResponse(symbol=symbol, news=[])
