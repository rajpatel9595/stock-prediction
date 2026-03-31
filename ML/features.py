import pandas as pd
import numpy as np


def compute_features(data: pd.DataFrame) -> pd.DataFrame:
    """
    Compute 35+ technical indicator features from raw OHLCV data.
    Input must have Open, High, Low, Close, Volume columns.
    Returns enriched DataFrame with all features added, NaN rows dropped.
    No file I/O — pure transformation.
    """
    df = data.copy()

    # ── 1. TREND: Moving Averages ──────────────────────────────────────────────
    df["SMA_10"] = df["Close"].rolling(10).mean()
    df["SMA_20"] = df["Close"].rolling(20).mean()
    df["SMA_50"] = df["Close"].rolling(50).mean()
    df["EMA_10"] = df["Close"].ewm(span=10, adjust=False).mean()
    df["EMA_20"] = df["Close"].ewm(span=20, adjust=False).mean()

    # ── 2. MOMENTUM: RSI (14) with divide-by-zero guard ───────────────────────
    delta = df["Close"].diff()
    gain = delta.where(delta > 0, 0.0)
    loss = -delta.where(delta < 0, 0.0)
    avg_gain = gain.rolling(14).mean()
    avg_loss = loss.rolling(14).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    df["RSI"] = np.where(avg_loss == 0, 100.0, 100 - (100 / (1 + rs)))

    # ── 3. MOMENTUM: MACD ─────────────────────────────────────────────────────
    ema12 = df["Close"].ewm(span=12, adjust=False).mean()
    ema26 = df["Close"].ewm(span=26, adjust=False).mean()
    df["MACD"] = ema12 - ema26
    df["Signal_Line"] = df["MACD"].ewm(span=9, adjust=False).mean()
    df["MACD_Hist"] = df["MACD"] - df["Signal_Line"]

    # ── 4. VOLATILITY: Bollinger Bands (20-day, 2σ) ───────────────────────────
    bb_mid = df["Close"].rolling(20).mean()
    bb_std = df["Close"].rolling(20).std()
    df["BB_upper"] = bb_mid + 2 * bb_std
    df["BB_lower"] = bb_mid - 2 * bb_std
    df["BB_width"] = (df["BB_upper"] - df["BB_lower"]) / bb_mid
    df["BB_pct"] = (df["Close"] - df["BB_lower"]) / (df["BB_upper"] - df["BB_lower"]).replace(0, np.nan)

    # ── 5. VOLATILITY: ATR (Average True Range, 14-day) ───────────────────────
    high_low = df["High"] - df["Low"]
    high_close = (df["High"] - df["Close"].shift(1)).abs()
    low_close = (df["Low"] - df["Close"].shift(1)).abs()
    true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    df["ATR_14"] = true_range.rolling(14).mean()

    # ── 6. VOLATILITY: Rolling std ────────────────────────────────────────────
    df["Volatility_10"] = df["Close"].rolling(10).std()
    df["Volatility_20"] = df["Close"].rolling(20).std()

    # ── 7. MOMENTUM: Stochastic Oscillator (%K, %D) ───────────────────────────
    low_14  = df["Low"].rolling(14).min()
    high_14 = df["High"].rolling(14).max()
    denom = (high_14 - low_14).replace(0, np.nan)
    df["Stoch_K"] = 100 * (df["Close"] - low_14) / denom
    df["Stoch_D"] = df["Stoch_K"].rolling(3).mean()

    # ── 8. MOMENTUM: Williams %R ──────────────────────────────────────────────
    df["Williams_R"] = -100 * (high_14 - df["Close"]) / denom

    # ── 9. MOMENTUM: Rate of Change (5d, 10d, 20d) ────────────────────────────
    df["ROC_5"]  = df["Close"].pct_change(5) * 100
    df["ROC_10"] = df["Close"].pct_change(10) * 100
    df["ROC_20"] = df["Close"].pct_change(20) * 100

    # ── 10. TREND: CCI (Commodity Channel Index, 20-day) ──────────────────────
    typical_price = (df["High"] + df["Low"] + df["Close"]) / 3
    mean_deviation = typical_price.rolling(20).apply(
        lambda x: np.mean(np.abs(x - np.mean(x))), raw=True
    )
    df["CCI_20"] = (typical_price - typical_price.rolling(20).mean()) / (0.015 * mean_deviation.replace(0, np.nan))

    # ── 11. VOLUME: On-Balance Volume (OBV) ───────────────────────────────────
    obv = [0]
    for i in range(1, len(df)):
        if df["Close"].iloc[i] > df["Close"].iloc[i - 1]:
            obv.append(obv[-1] + df["Volume"].iloc[i])
        elif df["Close"].iloc[i] < df["Close"].iloc[i - 1]:
            obv.append(obv[-1] - df["Volume"].iloc[i])
        else:
            obv.append(obv[-1])
    df["OBV"] = obv

    # ── 12. VOLUME: Volume indicators ─────────────────────────────────────────
    df["Volume_Change_%"] = df["Volume"].pct_change() * 100
    df["Volume_SMA_ratio"] = df["Volume"] / df["Volume"].rolling(20).mean().replace(0, np.nan)

    # ── 13. PRICE PATTERNS: Intraday ratios ───────────────────────────────────
    df["High_Low_Pct"]   = (df["High"] - df["Low"]) / df["Close"].replace(0, np.nan) * 100
    df["Close_Open_Pct"] = (df["Close"] - df["Open"]) / df["Open"].replace(0, np.nan) * 100
    df["Price_Change_%"] = df["Close"].pct_change() * 100

    # ── 14. LAG FEATURES: Previous closing prices ─────────────────────────────
    for lag in [1, 2, 3, 5]:
        df[f"Close_lag_{lag}"] = df["Close"].shift(lag)

    # ── 15. RETURN FEATURES: Rolling returns ──────────────────────────────────
    df["Return_1d"]  = df["Close"].pct_change(1) * 100
    df["Return_5d"]  = df["Close"].pct_change(5) * 100
    df["Return_10d"] = df["Close"].pct_change(10) * 100
    df["Return_20d"] = df["Close"].pct_change(20) * 100

    # ── 16. CALENDAR FEATURES ─────────────────────────────────────────────────
    df["DayOfWeek"]  = df.index.dayofweek      # 0=Mon, 4=Fri
    df["Month"]      = df.index.month
    df["Quarter"]    = df.index.quarter
    df["WeekOfYear"] = df.index.isocalendar().week.astype(int)

    # Replace any inf/-inf produced by division (e.g. Bollinger, Stochastic, CCI)
    # with NaN so they get cleaned up cleanly — prevents XGBoost "inf" crash
    df = df.replace([np.inf, -np.inf], np.nan)

    # Forward-fill then backward-fill remaining NaN (from rolling windows and lags)
    df = df.ffill().bfill()

    # Drop any rows that are still NaN after filling (very start of series)
    df = df.dropna()
    return df
