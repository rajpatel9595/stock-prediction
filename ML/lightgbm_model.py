import logging
import sys
import os

import numpy as np
import joblib
from lightgbm import LGBMRegressor, early_stopping, log_evaluation
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from backend.data_service import fetch_and_process

logger = logging.getLogger(__name__)

MODEL_TYPE = "lightgbm"

# ── Hyperparameters ─────────────────────────────────────────────────────────────
# LightGBM: leaf-wise tree growth (vs XGBoost's level-wise) → better accuracy
# 2000 estimators + early stopping → stops when validation stops improving
PARAMS = dict(
    boosting_type="gbdt",       # gradient boosted decision trees
    n_estimators=2000,          # max rounds; early stopping cuts this down
    num_leaves=127,             # 2^7 - 1: much richer trees than XGBoost default
    max_depth=-1,               # unlimited depth — num_leaves controls complexity
    learning_rate=0.01,         # low LR + many estimators → best generalisation
    feature_fraction=0.75,      # 75% of features per tree (prevents overfitting)
    bagging_fraction=0.8,       # 80% of rows sampled per iteration
    bagging_freq=5,             # bagging applied every 5 iterations
    min_child_samples=20,       # min data points required in a leaf
    min_child_weight=1e-3,      # min sum of hessian in a leaf
    reg_alpha=0.1,              # L1 regularisation
    reg_lambda=1.5,             # L2 regularisation
    subsample_for_bin=200000,   # rows used for histogram binning
    cat_smooth=10,              # smoothing for categorical features
    n_jobs=-1,
    random_state=42,
    verbose=-1,
)


def train_and_save(symbol: str, period: str = config.DEFAULT_PERIOD, df=None) -> dict:
    """
    Train LightGBM regressor with 2000 estimators + early stopping.
    Pass df= to reuse already-fetched data (e.g. from ensemble). No CSV files created.

    Why LightGBM beats XGBoost here:
    - Leaf-wise growth finds deeper, more informative splits
    - 2000 trees (vs XGBoost's 300) with early stopping = best accuracy without overfitting
    - feature_fraction + bagging_fraction reduce variance across diverse market regimes
    """
    symbol = symbol.upper()
    logger.info(f"Training LightGBM for {symbol} (period={period})")

    if df is None:
        df = fetch_and_process(symbol, period)

    df["Target"] = df["Close"].shift(-1)
    df = df.dropna()

    feature_cols = [c for c in df.columns if c != "Target"]
    X, y = df[feature_cols], df["Target"]

    split_idx = int(len(df) * config.TRAIN_RATIO)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    model = LGBMRegressor(**PARAMS)
    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        eval_metric="rmse",
        callbacks=[
            early_stopping(stopping_rounds=80, verbose=False),
            log_evaluation(period=-1),          # silence per-round output
        ],
    )

    y_pred = model.predict(X_test)
    best_iter = model.best_iteration_ if model.best_iteration_ else PARAMS["n_estimators"]
    logger.info(f"LightGBM best iteration: {best_iter}")

    metrics = {
        "mae":            float(mean_absolute_error(y_test, y_pred)),
        "rmse":           float(np.sqrt(mean_squared_error(y_test, y_pred))),
        "r2":             float(r2_score(y_test, y_pred)),
        "feature_names":  list(feature_cols),
        "train_size":     int(len(X_train)),
        "test_size":      int(len(X_test)),
        "test_dates":     [str(d.date()) for d in y_test.index],
        "test_actual":    [round(float(v), 4) for v in y_test.values],
        "test_predicted": [round(float(v), 4) for v in y_pred],
        "best_iteration": best_iter,
    }

    bundle = {
        "model":         model,
        "feature_names": feature_cols,
        "metrics":       metrics,
        "data":          df.drop(columns=["Target"]),
    }
    joblib.dump(bundle, config.model_path(symbol, MODEL_TYPE))
    logger.info(f"Saved LightGBM for {symbol} — R²={metrics['r2']:.4f} (iters={best_iter})")
    return metrics
