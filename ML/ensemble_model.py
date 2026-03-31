import logging
import sys
import os

import numpy as np
import joblib
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from backend.data_service import fetch_and_process
from ML import linearmodel, randomforest, xgboost_model

logger = logging.getLogger(__name__)

MODEL_TYPE = "ensemble"

# Weighted average: XGBoost best, RF second, Linear third
WEIGHTS = {"xgboost": 0.5, "randomforest": 0.3, "linearregression": 0.2}


def train_and_save(symbol: str, period: str = config.DEFAULT_PERIOD) -> dict:
    """
    Fetch data ONCE, train all three base models on the identical dataset,
    then combine into a weighted ensemble. Single fetch prevents sample-count
    mismatches between sub-models. No CSV files created.
    """
    symbol = symbol.upper()
    logger.info(f"Training Ensemble for {symbol} (period={period})")

    # ── Fetch data exactly once ────────────────────────────────────────────────
    df = fetch_and_process(symbol, period)

    # ── Train all sub-models on the same df ───────────────────────────────────
    logger.info("  Training XGBoost sub-model...")
    xgb_metrics = xgboost_model.train_and_save(symbol, period, df=df.copy())

    logger.info("  Training RandomForest sub-model...")
    rf_metrics = randomforest.train_and_save(symbol, period, df=df.copy())

    logger.info("  Training LinearRegression sub-model...")
    lr_metrics = linearmodel.train_and_save(symbol, period, df=df.copy())

    # ── Load saved sub-bundles ────────────────────────────────────────────────
    xgb_bundle = joblib.load(config.model_path(symbol, "xgboost"))
    rf_bundle  = joblib.load(config.model_path(symbol, "randomforest"))
    lr_bundle  = joblib.load(config.model_path(symbol, "linearregression"))

    # ── Combine test predictions (all arrays are now identical length) ─────────
    xgb_pred = np.array(xgb_metrics["test_predicted"])
    rf_pred  = np.array(rf_metrics["test_predicted"])
    lr_pred  = np.array(lr_metrics["test_predicted"])

    ensemble_pred = (
        WEIGHTS["xgboost"] * xgb_pred +
        WEIGHTS["randomforest"] * rf_pred +
        WEIGHTS["linearregression"] * lr_pred
    )

    # y_test comes from any sub-model — they all used the same split
    y_test = np.array(xgb_metrics["test_actual"])

    metrics = {
        "mae":           float(mean_absolute_error(y_test, ensemble_pred)),
        "rmse":          float(np.sqrt(mean_squared_error(y_test, ensemble_pred))),
        "r2":            float(r2_score(y_test, ensemble_pred)),
        "feature_names": xgb_bundle["feature_names"],
        "train_size":    xgb_metrics["train_size"],
        "test_size":     xgb_metrics["test_size"],
        "test_dates":    xgb_metrics["test_dates"],
        "test_actual":   xgb_metrics["test_actual"],
        "test_predicted":[round(float(v), 4) for v in ensemble_pred],
        "weights":       WEIGHTS,
        "sub_r2": {
            "xgboost":         xgb_metrics["r2"],
            "randomforest":    rf_metrics["r2"],
            "linearregression":lr_metrics["r2"],
        },
    }

    bundle = {
        "xgb_bundle":    xgb_bundle,
        "rf_bundle":     rf_bundle,
        "lr_bundle":     lr_bundle,
        "feature_names": xgb_bundle["feature_names"],
        "metrics":       metrics,
        "data":          df,
        "weights":       WEIGHTS,
    }
    joblib.dump(bundle, config.model_path(symbol, MODEL_TYPE))
    logger.info(
        f"Saved Ensemble for {symbol} — R²={metrics['r2']:.4f} "
        f"(XGB={xgb_metrics['r2']:.4f}, RF={rf_metrics['r2']:.4f}, LR={lr_metrics['r2']:.4f})"
    )
    return metrics
