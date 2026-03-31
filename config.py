from pathlib import Path

# Project root — anchored to this file's location
PROJECT_ROOT = Path(__file__).resolve().parent

DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = DATA_DIR / "models"

# Ensure model directory exists at import time (no CSV dirs needed)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

# Supported model types
SUPPORTED_MODELS = ["linearregression", "randomforest", "xgboost", "lightgbm", "ensemble"]

# Default fetch period when training
DEFAULT_PERIOD = "2y"

# Train/test split ratio
TRAIN_RATIO = 0.8


def model_path(symbol: str, model_type: str) -> Path:
    return MODELS_DIR / f"{symbol.upper()}_{model_type.lower()}.joblib"
