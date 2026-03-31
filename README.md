# Stock Market Analysis & Prediction Platform

A full-stack, real-time stock prediction platform powered by machine learning. Fetches live data from Yahoo Finance, engineers 35+ technical indicators, trains multiple ML models, and serves predictions through an interactive Streamlit dashboard — no CSV files, everything runs in memory.

![Dashboard Preview](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?style=for-the-badge&logo=streamlit)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?style=for-the-badge&logo=fastapi)
![Python](https://img.shields.io/badge/Python-3.9+-3776AB?style=for-the-badge&logo=python)

---

## Features

- **Live Price** — real-time quotes from Yahoo Finance, auto-refreshes every 30 seconds
- **Next-Day Price Prediction** — ML models predict tomorrow's closing price
- **Buy / Sell Signal** — 5-level signal badge (Strong Buy → Strong Sell) based on predicted change + RSI
- **5 ML Models** — LightGBM, Ensemble, XGBoost, Random Forest, Linear Regression
- **35+ Technical Indicators** — SMA, EMA, RSI, MACD, Bollinger Bands, ATR, Stochastic, Williams %R, CCI, OBV, ROC, and more
- **Interactive Charts** — Candlestick + RSI + MACD subplots (Plotly)
- **Feature Importance** — horizontal bar chart showing which indicators drive the model
- **News Feed** — latest headlines per ticker from Yahoo Finance
- **Model Metrics** — R², MAE, RMSE with actual vs predicted chart on the test set
- **In-Memory Pipeline** — no CSV files written; processed data stored inside the `.joblib` bundle
- **Auto-Restart** — all trained models pre-load on server startup from saved bundles

---

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                   Streamlit UI (port 8501)               │
│   ui/app.py — dashboard, charts, signal badge, news     │
└────────────────────────┬────────────────────────────────┘
                         │ HTTP (httpx)
┌────────────────────────▼────────────────────────────────┐
│               FastAPI Backend (port 8000)                │
│   /train  /predict  /data  /metrics  /features  /news   │
└──────┬──────────────────────────────────────┬───────────┘
       │                                      │
┌──────▼──────┐                    ┌──────────▼──────────┐
│  ML Models  │                    │   Data Service      │
│  LightGBM   │                    │   yfinance fetch    │
│  XGBoost    │                    │   compute_features  │
│  RandomForest│                   │   get_live_price    │
│  LinearReg  │                    │   get_news          │
│  Ensemble   │                    └─────────────────────┘
└──────┬──────┘
       │
┌──────▼──────────────────┐
│  data/models/*.joblib   │
│  (model + data bundle)  │
└─────────────────────────┘
```

---

## ML Models

| Model | Description | Estimators |
|---|---|---|
| **LightGBM ⚡** | Leaf-wise gradient boosting, highest accuracy | 2000 + early stopping |
| **Ensemble ★** | Weighted average: 50% XGB + 30% RF + 20% LR | — |
| **XGBoost** | Level-wise gradient boosting | 300 |
| **Random Forest** | Bagged decision trees | 200 |
| **Linear Regression** | Baseline OLS model | — |

**Recommended:** Train LightGBM first for the best R², then compare with Ensemble.

---

## Technical Indicators (35+)

| Category | Features |
|---|---|
| Trend | SMA(10/20/50), EMA(10/20) |
| Momentum | RSI(14), MACD, Signal Line, MACD Histogram, Stochastic %K/%D, Williams %R, ROC(5/10/20), CCI(20) |
| Volatility | Bollinger Bands (upper/lower/width/%), ATR(14), Rolling Std(10/20) |
| Volume | OBV, Volume Change %, Volume/SMA Ratio |
| Price Patterns | High-Low %, Close-Open %, Price Change % |
| Lag Features | Close lag (1/2/3/5 days) |
| Returns | 1d / 5d / 10d / 20d rolling returns |
| Calendar | Day of Week, Month, Quarter, Week of Year |

---

## Project Structure

```
├── backend/
│   ├── main.py            # FastAPI app — 7 endpoints
│   ├── data_service.py    # yfinance fetch + live price + news
│   ├── model_service.py   # in-memory model + data cache
│   └── schemas.py         # Pydantic response models
├── ML/
│   ├── features.py        # compute_features() — 35+ indicators
│   ├── lightgbm_model.py  # LightGBM (2000 estimators, early stopping)
│   ├── xgboost_model.py   # XGBoost (300 estimators)
│   ├── randomforest.py    # Random Forest (200 estimators)
│   ├── linearmodel.py     # Linear Regression baseline
│   └── ensemble_model.py  # Weighted ensemble of all 3 tree models
├── ui/
│   └── app.py             # Streamlit dashboard (glassmorphism UI)
├── config.py              # Paths, model list, train ratio
├── requirements.txt
└── README.md
```

---

## Quick Start

### 1. Clone the repo

```bash
git clone https://github.com/<your-username>/Stock-Market-Analysis-And-Prediction-Platform.git
cd Stock-Market-Analysis-And-Prediction-Platform
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

> Requires Python 3.9+. Using Anaconda/Miniconda is recommended.

### 3. Start the backend

```bash
uvicorn backend.main:app --reload --port 8000
```

### 4. Start the dashboard (new terminal)

```bash
streamlit run ui/app.py
```

### 5. Open in browser

```
http://localhost:8501
```

---

## Usage

1. Enter a **ticker symbol** in the sidebar (e.g. `AAPL`, `NVDA`, `BTC-USD`, `RELIANCE.NS`)
2. Select a **training period** (2 Years recommended)
3. Choose a **model** (LightGBM for best accuracy)
4. Click **Train / Retrain Model**
5. View predictions, signal badge, charts, and news feed

**Supported tickers:** Any ticker on Yahoo Finance — US stocks, Indian stocks (`.NS` / `.BO`), crypto (`-USD`), commodities (`=F`), indices (`^GSPC`).

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Health check, lists loaded models |
| `POST` | `/train/{symbol}` | Train a model (`?model=lightgbm&period=2y`) |
| `GET` | `/predict/{symbol}` | Next-day price prediction |
| `GET` | `/data/{symbol}` | Historical OHLCV + all features |
| `GET` | `/metrics/{symbol}` | R², MAE, RMSE + test set data |
| `GET` | `/features/{symbol}` | Feature importance scores |
| `GET` | `/live/{symbol}` | Real-time price from Yahoo Finance |
| `GET` | `/news/{symbol}` | Latest news headlines |

Interactive API docs: `http://localhost:8000/docs`

---

## Requirements

```
fastapi, uvicorn, streamlit, yfinance, pandas, numpy
scikit-learn, xgboost, lightgbm, joblib
plotly, httpx, pydantic
```

---

## Disclaimer

Predictions are for **educational purposes only** and do not constitute financial advice. Past model performance does not guarantee future results.
