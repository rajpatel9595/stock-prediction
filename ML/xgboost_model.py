import logging
import sys
import os

import numpy as np
import joblib
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from backend.data_service import fetch_and_process

logger = logging.getLogger(__name__)

MODEL_TYPE = "xgboost"


def train_and_save(symbol: str, period: str = config.DEFAULT_PERIOD, df=None) -> dict:
    """
    Fetch data in memory (or use provided df), train XGBoost, save bundle.
    Pass df= to reuse already-fetched data (e.g. from ensemble). No CSV files created.
    """
    symbol = symbol.upper()
    logger.info(f"Training XGBoost for {symbol} (period={period})")

    if df is None:
        df = fetch_and_process(symbol, period)

    df["Target"] = df["Close"].shift(-1)
    df = df.dropna()

    feature_cols = [c for c in df.columns if c != "Target"]
    X, y = df[feature_cols], df["Target"]

    split_idx = int(len(df) * config.TRAIN_RATIO)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    model = XGBRegressor(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=42,
        verbosity=0,
        n_jobs=-1,
    )
    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        verbose=False,
    )
    y_pred = model.predict(X_test)

    metrics = {
        "mae":           float(mean_absolute_error(y_test, y_pred)),
        "rmse":          float(np.sqrt(mean_squared_error(y_test, y_pred))),
        "r2":            float(r2_score(y_test, y_pred)),
        "feature_names": list(feature_cols),
        "train_size":    int(len(X_train)),
        "test_size":     int(len(X_test)),
        "test_dates":    [str(d.date()) for d in y_test.index],
        "test_actual":   [round(float(v), 4) for v in y_test.values],
        "test_predicted":[round(float(v), 4) for v in y_pred],
    }

    bundle = {"model": model, "feature_names": feature_cols, "metrics": metrics, "data": df.drop(columns=["Target"])}
    joblib.dump(bundle, config.model_path(symbol, MODEL_TYPE))
    logger.info(f"Saved XGBoost for {symbol} — R²={metrics['r2']:.4f}")
    return metrics
