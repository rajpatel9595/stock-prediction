import logging
import sys
import os

import joblib
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

logger = logging.getLogger(__name__)

# Model cache: (SYMBOL, model_type) → bundle dict
_MODEL_CACHE: dict = {}

# Data cache: SYMBOL → processed DataFrame (stored so chart/predict don't re-fetch)
_DATA_CACHE: dict = {}


# ── Model cache ────────────────────────────────────────────────────────────────

def load_model(symbol: str, model_type: str) -> dict:
    """Load joblib bundle from disk into both model and data caches."""
    symbol = symbol.upper()
    model_type = model_type.lower()
    path = config.model_path(symbol, model_type)

    if not path.exists():
        raise FileNotFoundError(
            f"No trained model at {path}. "
            f"Call POST /train/{symbol}?model={model_type} first."
        )

    bundle = joblib.load(path)
    _MODEL_CACHE[(symbol, model_type)] = bundle

    # Restore data cache from bundle (no CSV needed)
    if "data" in bundle and symbol not in _DATA_CACHE:
        _DATA_CACHE[symbol] = bundle["data"]
        logger.info(f"Restored data cache for {symbol} from bundle")

    logger.info(f"Loaded model into cache: {symbol}/{model_type}")
    return bundle


def get_bundle(symbol: str, model_type: str) -> dict:
    """Return bundle from cache, loading from disk if needed."""
    key = (symbol.upper(), model_type.lower())
    if key not in _MODEL_CACHE:
        load_model(symbol, model_type)
    return _MODEL_CACHE[key]


def predict(symbol: str, model_type: str, latest_features: pd.DataFrame) -> float:
    """Run prediction using cached model on a single-row DataFrame."""
    bundle = get_bundle(symbol, model_type)
    feature_cols = bundle["feature_names"]
    X = latest_features[feature_cols]

    if model_type.lower() == "ensemble":
        # Weighted average of three sub-models
        weights = bundle["weights"]
        xgb_pred = float(bundle["xgb_bundle"]["model"].predict(X)[0])
        rf_pred  = float(bundle["rf_bundle"]["model"].predict(X)[0])
        lr_pred  = float(bundle["lr_bundle"]["model"].predict(X)[0])
        return (
            weights["xgboost"] * xgb_pred +
            weights["randomforest"] * rf_pred +
            weights["linearregression"] * lr_pred
        )

    model = bundle["model"]
    return float(model.predict(X)[0])


def get_metrics(symbol: str, model_type: str) -> dict:
    """Return stored metrics dict from the model bundle."""
    bundle = get_bundle(symbol, model_type)
    return bundle["metrics"]


def get_feature_importance(symbol: str, model_type: str) -> dict:
    """
    Return feature importance dict {feature_name: importance_score}.
    Works for RandomForest and XGBoost (have .feature_importances_).
    Returns empty dict for LinearRegression.
    """
    bundle = get_bundle(symbol, model_type)
    feature_cols = bundle["feature_names"]

    # Check ensemble FIRST — ensemble bundle has no "model" key
    if model_type.lower() == "ensemble":
        xgb_model = bundle["xgb_bundle"]["model"]
        if hasattr(xgb_model, "feature_importances_"):
            importance = xgb_model.feature_importances_
            pairs = sorted(zip(feature_cols, importance), key=lambda x: x[1], reverse=True)
            return {name: round(float(val), 6) for name, val in pairs}
        return {}

    model = bundle["model"]
    if hasattr(model, "feature_importances_"):
        importance = model.feature_importances_
        pairs = sorted(zip(feature_cols, importance), key=lambda x: x[1], reverse=True)
        return {name: round(float(val), 6) for name, val in pairs}
    return {}


def evict(symbol: str, model_type: str) -> None:
    """Remove a model from cache (called after retraining)."""
    key = (symbol.upper(), model_type.lower())
    if key in _MODEL_CACHE:
        del _MODEL_CACHE[key]
        logger.info(f"Evicted model cache: {symbol}/{model_type}")


def list_loaded_models():
    """Return list of currently cached model identifiers."""
    return [f"{sym}_{mtype}" for (sym, mtype) in _MODEL_CACHE]


# ── Data cache ─────────────────────────────────────────────────────────────────

def store_data(symbol: str, df: pd.DataFrame) -> None:
    """Cache the processed DataFrame for a symbol (called after training)."""
    _DATA_CACHE[symbol.upper()] = df


def get_data(symbol: str) -> pd.DataFrame:
    """
    Return the cached processed DataFrame for a symbol.
    Raises KeyError with helpful message if not yet trained.
    """
    symbol = symbol.upper()
    if symbol not in _DATA_CACHE:
        raise FileNotFoundError(
            f"No data in memory for {symbol}. "
            f"Call POST /train/{symbol} first."
        )
    return _DATA_CACHE[symbol]
