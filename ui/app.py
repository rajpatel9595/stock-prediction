import time
import httpx
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

API_BASE = "http://localhost:8000"
REFRESH_INTERVAL = 30  # seconds between live-price auto-refreshes

st.set_page_config(
    page_title="Stock Live Predictor",
    layout="wide",
    page_icon="📈",
    initial_sidebar_state="expanded",
)

# ── World-class glassmorphism CSS ───────────────────────────────────────────────
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* Deep dark gradient background */
    .stApp {
        background: linear-gradient(135deg, #0a0e1a 0%, #0d1b2a 40%, #0f1923 100%);
        min-height: 100vh;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: rgba(13, 27, 42, 0.85);
        backdrop-filter: blur(20px);
        border-right: 1px solid rgba(99, 179, 237, 0.15);
    }
    [data-testid="stSidebar"] * { color: #e2e8f0 !important; }

    /* Glass metric cards */
    [data-testid="stMetric"] {
        background: rgba(255, 255, 255, 0.04);
        border: 1px solid rgba(99, 179, 237, 0.18);
        border-radius: 16px;
        padding: 20px 24px;
        backdrop-filter: blur(12px);
        transition: all 0.3s ease;
        box-shadow: 0 4px 24px rgba(0,0,0,0.3);
    }
    [data-testid="stMetric"]:hover {
        border-color: rgba(99, 179, 237, 0.45);
        box-shadow: 0 0 28px rgba(99, 179, 237, 0.18), 0 4px 24px rgba(0,0,0,0.4);
        transform: translateY(-2px);
    }
    [data-testid="stMetric"] label {
        color: #90cdf4 !important;
        font-size: 0.78rem !important;
        font-weight: 500 !important;
        letter-spacing: 0.06em !important;
        text-transform: uppercase;
    }
    [data-testid="stMetricValue"] {
        color: #f7fafc !important;
        font-size: 1.75rem !important;
        font-weight: 700 !important;
    }
    [data-testid="stMetricDelta"] { font-size: 0.9rem !important; font-weight: 600 !important; }

    /* Signal badge */
    .signal-badge {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        padding: 10px 24px;
        border-radius: 50px;
        font-size: 1rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        box-shadow: 0 0 30px rgba(0,0,0,0.4);
    }
    .signal-strong-buy  { background: linear-gradient(135deg,#00c896,#00e5a0); color:#002d20; }
    .signal-buy         { background: linear-gradient(135deg,#22c55e,#4ade80); color:#052e16; }
    .signal-hold        { background: linear-gradient(135deg,#f59e0b,#fbbf24); color:#1c1003; }
    .signal-sell        { background: linear-gradient(135deg,#f97316,#fb923c); color:#1c0a03; }
    .signal-strong-sell { background: linear-gradient(135deg,#ef4444,#f87171); color:#1c0303; }

    /* Section headers */
    .section-header {
        font-size: 1.1rem;
        font-weight: 600;
        color: #90cdf4;
        letter-spacing: 0.04em;
        text-transform: uppercase;
        margin: 28px 0 14px;
        padding-bottom: 8px;
        border-bottom: 1px solid rgba(99,179,237,0.2);
    }

    /* News cards */
    .news-card {
        background: rgba(255,255,255,0.04);
        border: 1px solid rgba(99,179,237,0.14);
        border-radius: 14px;
        padding: 18px 22px;
        margin-bottom: 12px;
        backdrop-filter: blur(10px);
        transition: all 0.25s ease;
    }
    .news-card:hover {
        border-color: rgba(99,179,237,0.4);
        background: rgba(255,255,255,0.07);
        box-shadow: 0 0 22px rgba(99,179,237,0.12);
    }
    .news-title {
        font-size: 0.95rem;
        font-weight: 600;
        color: #e2e8f0;
        margin-bottom: 6px;
        line-height: 1.45;
    }
    .news-meta {
        font-size: 0.78rem;
        color: #718096;
        display: flex;
        gap: 14px;
        align-items: center;
    }
    .news-publisher { color: #63b3ed; font-weight: 500; }
    .news-link {
        color: #63b3ed;
        text-decoration: none;
        font-size: 0.8rem;
        font-weight: 500;
        transition: color 0.2s;
    }
    .news-link:hover { color: #90cdf4; }

    /* Auto-refresh bar */
    .refresh-bar {
        background: rgba(255,255,255,0.04);
        border: 1px solid rgba(99,179,237,0.12);
        border-radius: 8px;
        padding: 8px 14px;
        font-size: 0.78rem;
        color: #718096;
        display: flex;
        align-items: center;
        gap: 8px;
    }

    /* Divider */
    hr { border-color: rgba(99,179,237,0.12) !important; }

    /* Streamlit buttons */
    [data-testid="stButton"] > button {
        border-radius: 10px !important;
        font-weight: 600 !important;
        transition: all 0.2s ease !important;
    }
    [data-testid="stButton"] > button:hover {
        transform: translateY(-1px) !important;
        box-shadow: 0 6px 20px rgba(99,179,237,0.25) !important;
    }

    /* Hide deploy button & main menu — but keep sidebar toggle visible */
    [data-testid="stDeployButton"] { display: none !important; }
    #MainMenu { visibility: hidden !important; }
    /* Hide the collapse arrow on the sidebar so it can never be hidden */
    [data-testid="stSidebarCollapseButton"] { display: none !important; }
    /* Ensure the sidebar expand button (shown when collapsed) is always visible */
    [data-testid="collapsedControl"] { display: flex !important; }

    /* Scrollbar */
    ::-webkit-scrollbar { width: 6px; height: 6px; }
    ::-webkit-scrollbar-track { background: transparent; }
    ::-webkit-scrollbar-thumb { background: rgba(99,179,237,0.25); border-radius: 3px; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ── API helper ──────────────────────────────────────────────────────────────────
def call_api(path: str, method: str = "GET"):
    try:
        url = f"{API_BASE}{path}"
        if method == "POST":
            resp = httpx.post(url, timeout=180.0)
        else:
            resp = httpx.get(url, timeout=20.0)
        resp.raise_for_status()
        return resp.json()
    except httpx.HTTPStatusError as e:
        detail = ""
        try:
            detail = e.response.json().get("detail", str(e))
        except Exception:
            detail = str(e)
        st.error(f"API error {e.response.status_code}: {detail}")
        return None
    except httpx.ConnectError:
        st.error(
            "Cannot connect to the backend.  \n"
            "Start it with:  \n`uvicorn backend.main:app --reload --port 8000`"
        )
        return None
    except Exception as e:
        st.error(f"Unexpected error: {e}")
        return None


# ── Buy/Sell signal logic ───────────────────────────────────────────────────────
def compute_signal(change_pct, rsi=None):
    """
    Combine predicted change % + RSI into a 5-level signal.
    RSI > 70 = overbought (dampen bullish), RSI < 30 = oversold (dampen bearish).
    """
    score = change_pct  # base score from predicted change

    if rsi is not None:
        if rsi > 70:
            score -= 0.5   # overbought penalty
        elif rsi < 30:
            score += 0.5   # oversold bonus

    if score > 2.0:
        return "STRONG BUY", "signal-strong-buy", "🚀"
    elif score > 0.5:
        return "BUY", "signal-buy", "📈"
    elif score > -0.5:
        return "HOLD", "signal-hold", "⏸"
    elif score > -2.0:
        return "SELL", "signal-sell", "📉"
    else:
        return "STRONG SELL", "signal-strong-sell", "🔻"


# ── Sidebar ─────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("📈 Stock Predictor")
    st.markdown("---")

    raw_symbol = st.text_input(
        "Ticker Symbol", value="AAPL", max_chars=25,
        help="Use the official stock ticker, not the company name",
    )
    symbol = raw_symbol.upper().strip().replace(" ", "")

    if " " in raw_symbol.strip():
        st.warning(
            "Use the ticker symbol, not the company name.\n\n"
            "Examples:\n- Visa → **V**\n- NVIDIA → **NVDA**\n- Google → **GOOGL**\n- Amazon → **AMZN**"
        )

    PERIOD_LABELS = {
        "6mo": "6 Months",
        "1y":  "1 Year",
        "2y":  "2 Years (recommended)",
        "5y":  "5 Years",
    }
    period = st.selectbox(
        "Training Period",
        list(PERIOD_LABELS.keys()),
        format_func=lambda x: PERIOD_LABELS[x],
        index=2,
        help="Minimum 6 months — the model uses a 50-day moving average which needs at least 50 trading days of data.",
    )

    MODEL_LABELS = {
        "lightgbm":         "LightGBM (Highest Accuracy ⚡)",
        "ensemble":         "Ensemble (Best ★)",
        "xgboost":          "XGBoost",
        "randomforest":     "Random Forest",
        "linearregression": "Linear Regression",
    }
    model_choice = st.selectbox(
        "ML Model",
        list(MODEL_LABELS.keys()),
        format_func=lambda x: MODEL_LABELS[x],
        index=1,  # default: Ensemble
    )

    st.markdown("---")
    train_btn   = st.button("🚀 Train / Retrain Model", type="primary", width="stretch")
    refresh_btn = st.button("🔄 Refresh Live Data",     width="stretch")

    st.markdown("---")
    with st.expander("Common Ticker Symbols"):
        st.markdown("""
| Company | Ticker |
|---------|--------|
| Apple | `AAPL` |
| NVIDIA | `NVDA` |
| Microsoft | `MSFT` |
| Google | `GOOGL` |
| Amazon | `AMZN` |
| Meta | `META` |
| Tesla | `TSLA` |
| Visa | `V` |
| Netflix | `NFLX` |
| Bitcoin | `BTC-USD` |
| Gold | `GC=F` |
| Reliance | `RELIANCE.NS` |
| TCS | `TCS.NS` |
| Infosys | `INFY.NS` |
        """)

    st.markdown("---")
    st.caption("Backend API")
    st.code("localhost:8000", language=None)
    st.caption("API Docs")
    st.code("localhost:8000/docs", language=None)


# ── Session-state cache helpers ─────────────────────────────────────────────────
cache_prefix = f"{symbol}__{model_choice}"


def clear_cache():
    for suffix in ["prediction", "live", "metrics", "historical", "features", "news"]:
        st.session_state.pop(f"{cache_prefix}__{suffix}", None)
    # Also clear live price independently (it changes every 30 s)
    st.session_state.pop(f"{symbol}__live", None)


def get_cached(suffix, path):
    key = f"{cache_prefix}__{suffix}"
    if key not in st.session_state:
        st.session_state[key] = call_api(path)
    return st.session_state.get(key)


# ── Auto-refresh live price (30-second countdown) ───────────────────────────────
_LIVE_KEY   = f"{symbol}__live"
_TIMER_KEY  = f"{symbol}__next_refresh"

if _TIMER_KEY not in st.session_state:
    st.session_state[_TIMER_KEY] = time.time() + REFRESH_INTERVAL

if time.time() >= st.session_state[_TIMER_KEY]:
    st.session_state.pop(_LIVE_KEY, None)           # invalidate live price
    st.session_state[_TIMER_KEY] = time.time() + REFRESH_INTERVAL

seconds_left = max(0, int(st.session_state[_TIMER_KEY] - time.time()))


# ── Train button ────────────────────────────────────────────────────────────────
if train_btn:
    with st.spinner(f"Training {model_choice} on {symbol} for {period}… (30–60 s)"):
        result = call_api(f"/train/{symbol}?model={model_choice}&period={period}", method="POST")
    if result:
        st.sidebar.success(
            f"Trained! R²={result['r2']:.4f}  MAE={result['mae']:.2f}  RMSE={result['rmse']:.2f}"
        )
        clear_cache()

# ── Refresh button ──────────────────────────────────────────────────────────────
if refresh_btn:
    clear_cache()
    st.session_state[_TIMER_KEY] = time.time() + REFRESH_INTERVAL


# ── Fetch all data ──────────────────────────────────────────────────────────────
# Live price uses its own independent cache key so auto-refresh only evicts it
if _LIVE_KEY not in st.session_state:
    st.session_state[_LIVE_KEY] = call_api(f"/live/{symbol}")
live = st.session_state[_LIVE_KEY]

pred     = get_cached("prediction", f"/predict/{symbol}?model={model_choice}")
metrics  = get_cached("metrics",    f"/metrics/{symbol}?model={model_choice}")
hist     = get_cached("historical", f"/data/{symbol}")
features = get_cached("features",   f"/features/{symbol}?model={model_choice}")
news     = get_cached("news",       f"/news/{symbol}")


# ── Page title ──────────────────────────────────────────────────────────────────
model_label = MODEL_LABELS.get(model_choice, model_choice)
st.title(f"{symbol} — Live Stock Prediction Dashboard")
st.caption(f"Model: {model_label}  |  Use the sidebar to train or switch tickers.")


# ── Top metrics row ─────────────────────────────────────────────────────────────
col1, col2, col3, col4, col5 = st.columns(5)

with col1:
    if live:
        st.metric("Live Price", f"${live['price']:,.2f}", help="Refreshes every 30 s")
    else:
        st.metric("Live Price", "—")

with col2:
    if pred:
        st.metric("Predicted Next Day", f"${pred['predicted_price']:,.2f}")
    else:
        st.metric("Predicted Next Day", "—", help="Train a model first")

with col3:
    if pred:
        delta = pred["price_change_pct"]
        st.metric("Expected Change", f"{delta:+.2f}%", delta=f"{delta:.2f}%")
    else:
        st.metric("Expected Change", "—")

with col4:
    if metrics:
        st.metric("Model R²", f"{metrics['r2']:.4f}", help="Closer to 1.0 is better")
    else:
        st.metric("Model R²", "—")

with col5:
    st.metric(
        "Live Refresh In",
        f"{seconds_left}s",
        help="Live price auto-refreshes every 30 seconds",
    )


# ── Buy/Sell signal badge ───────────────────────────────────────────────────────
if pred:
    change_pct = pred["price_change_pct"]
    rsi_value = None
    if hist:
        try:
            df_tmp = pd.DataFrame(hist["data"])
            if "RSI" in df_tmp.columns and len(df_tmp):
                rsi_value = float(df_tmp["RSI"].iloc[-1])
        except Exception:
            pass
    label, css_class, icon = compute_signal(change_pct, rsi_value)
    rsi_str = f" · RSI {rsi_value:.1f}" if rsi_value is not None else ""
    st.markdown(
        f"""
        <div style="margin:18px 0 24px;">
            <span class="signal-badge {css_class}">{icon} {label}</span>
            <span style="color:#718096;font-size:0.82rem;margin-left:16px;">
                Predicted change: {change_pct:+.2f}%{rsi_str}
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("---")


# ── Main price chart (candlestick + RSI + MACD) ─────────────────────────────────
if hist:
    df = pd.DataFrame(hist["data"])
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.set_index("Date").sort_index()

    fig = make_subplots(
        rows=3, cols=1,
        shared_xaxes=True,
        row_heights=[0.6, 0.2, 0.2],
        vertical_spacing=0.06,
        subplot_titles=(
            f"{symbol} — Price & Moving Averages",
            "RSI (14)",
            "MACD",
        ),
    )

    # Row 1: Candlestick + SMAs + EMA
    fig.add_trace(
        go.Candlestick(
            x=df.index,
            open=df["Open"], high=df["High"], low=df["Low"], close=df["Close"],
            name="OHLC",
            increasing_line_color="#26a69a",
            decreasing_line_color="#ef5350",
        ),
        row=1, col=1,
    )
    for col_name, color in {"SMA_10": "#f6c90e", "SMA_20": "#f97316", "SMA_50": "#3b82f6"}.items():
        if col_name in df.columns:
            fig.add_trace(
                go.Scatter(x=df.index, y=df[col_name], name=col_name,
                           line=dict(color=color, width=1.2)),
                row=1, col=1,
            )
    if "EMA_10" in df.columns:
        fig.add_trace(
            go.Scatter(x=df.index, y=df["EMA_10"], name="EMA_10",
                       line=dict(color="#a855f7", width=1, dash="dot")),
            row=1, col=1,
        )

    # Row 2: RSI
    if "RSI" in df.columns:
        fig.add_trace(
            go.Scatter(x=df.index, y=df["RSI"], name="RSI",
                       line=dict(color="#8b5cf6", width=1.5)),
            row=2, col=1,
        )
        fig.add_hline(y=70, line_dash="dash", line_color="red",   line_width=1, row=2, col=1)
        fig.add_hline(y=30, line_dash="dash", line_color="green", line_width=1, row=2, col=1)
        fig.add_hrect(y0=70, y1=100, fillcolor="red",   opacity=0.05, row=2, col=1)
        fig.add_hrect(y0=0,  y1=30,  fillcolor="green", opacity=0.05, row=2, col=1)

    # Row 3: MACD histogram + lines
    if "MACD" in df.columns and "Signal_Line" in df.columns:
        macd_hist = df["MACD"] - df["Signal_Line"]
        bar_colors = ["#26a69a" if v >= 0 else "#ef5350" for v in macd_hist]
        fig.add_trace(
            go.Bar(x=df.index, y=macd_hist, name="MACD Hist",
                   marker_color=bar_colors, opacity=0.7),
            row=3, col=1,
        )
        fig.add_trace(
            go.Scatter(x=df.index, y=df["MACD"], name="MACD",
                       line=dict(color="#3b82f6", width=1.5)),
            row=3, col=1,
        )
        fig.add_trace(
            go.Scatter(x=df.index, y=df["Signal_Line"], name="Signal",
                       line=dict(color="#f97316", width=1.5)),
            row=3, col=1,
        )

    # Push subplot title annotations down slightly so they sit inside each panel
    for ann in fig.layout.annotations:
        ann.font = dict(size=13, color="#90cdf4")
        if ann.text and "Price" in ann.text:
            ann.y = ann.y  # leave price panel title as-is
        else:
            ann.yshift = -4

    fig.update_layout(
        height=780,
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        showlegend=True,
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.04,
            xanchor="center",
            x=0.5,
            font=dict(size=11),
            bgcolor="rgba(0,0,0,0)",
        ),
        xaxis_rangeslider_visible=False,
        margin=dict(l=50, r=40, t=50, b=80),
    )
    fig.update_yaxes(title_text="Price", row=1, col=1,
                     gridcolor="rgba(99,179,237,0.08)")
    fig.update_yaxes(title_text="RSI", row=2, col=1, range=[0, 100],
                     gridcolor="rgba(99,179,237,0.08)")
    fig.update_yaxes(title_text="MACD", row=3, col=1,
                     gridcolor="rgba(99,179,237,0.08)")
    fig.update_xaxes(gridcolor="rgba(99,179,237,0.06)")
    st.plotly_chart(fig, use_container_width=True)
else:
    st.info("No chart data available. Train a model first using the sidebar.")


# ── Actual vs Predicted ─────────────────────────────────────────────────────────
if metrics and metrics.get("test_dates"):
    st.markdown('<div class="section-header">Actual vs Predicted (Test Set)</div>',
                unsafe_allow_html=True)
    ap_fig = go.Figure()
    ap_fig.add_trace(go.Scatter(
        x=metrics["test_dates"], y=metrics["test_actual"],
        name="Actual Close",
        line=dict(color="#3b82f6", width=2),
    ))
    ap_fig.add_trace(go.Scatter(
        x=metrics["test_dates"], y=metrics["test_predicted"],
        name="Predicted Close",
        line=dict(color="#f97316", width=2, dash="dash"),
    ))
    ap_fig.update_layout(
        height=350,
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        title=f"{symbol} — Test Set: Actual vs Predicted",
        xaxis_title="Date",
        yaxis_title="Price",
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1),
        margin=dict(l=40, r=40, t=60, b=20),
        xaxis=dict(gridcolor="rgba(99,179,237,0.06)"),
        yaxis=dict(gridcolor="rgba(99,179,237,0.08)"),
    )
    st.plotly_chart(ap_fig, width="stretch")


# ── Model metrics + Feature importance (side by side) ──────────────────────────
if metrics or (features and features.get("importance")):
    left, right = st.columns([1, 2])

    with left:
        if metrics:
            st.markdown('<div class="section-header">Model Performance</div>',
                        unsafe_allow_html=True)
            metrics_df = pd.DataFrame([
                {"Metric": "MAE",           "Value": f"{metrics['mae']:.4f}",  "Meaning": "Avg $ error"},
                {"Metric": "RMSE",          "Value": f"{metrics['rmse']:.4f}", "Meaning": "Root mean sq error"},
                {"Metric": "R²",            "Value": f"{metrics['r2']:.4f}",   "Meaning": "1.0 = perfect fit"},
                {"Metric": "Train Samples", "Value": str(metrics["train_size"]),"Meaning": "80% of data"},
                {"Metric": "Test Samples",  "Value": str(metrics["test_size"]), "Meaning": "20% of data"},
            ])
            st.table(metrics_df)

    with right:
        if features and features.get("importance"):
            importance_data = features["importance"]
            if importance_data:
                st.markdown('<div class="section-header">Feature Importance (Top 20)</div>',
                            unsafe_allow_html=True)
                top_n = dict(list(importance_data.items())[:20])
                fi_fig = go.Figure(go.Bar(
                    x=list(top_n.values()),
                    y=list(top_n.keys()),
                    orientation="h",
                    marker=dict(
                        color=list(top_n.values()),
                        colorscale="Blues",
                        showscale=False,
                    ),
                ))
                fi_fig.update_layout(
                    height=480,
                    template="plotly_dark",
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    title=f"Top 20 Features — {model_label}",
                    xaxis_title="Importance Score",
                    yaxis=dict(autorange="reversed", gridcolor="rgba(99,179,237,0.06)"),
                    xaxis=dict(gridcolor="rgba(99,179,237,0.06)"),
                    margin=dict(l=160, r=40, t=60, b=40),
                )
                st.plotly_chart(fi_fig, width="stretch")
                st.caption("Features with higher scores contribute more to the prediction.")


# ── News feed ───────────────────────────────────────────────────────────────────
if news and news.get("news"):
    st.markdown('<div class="section-header">Latest News</div>', unsafe_allow_html=True)
    news_items = news["news"]
    n_cols = 2
    rows = [news_items[i:i + n_cols] for i in range(0, len(news_items), n_cols)]
    for row in rows:
        cols = st.columns(n_cols)
        for col, item in zip(cols, row):
            with col:
                link_html = (
                    f'<a class="news-link" href="{item["link"]}" target="_blank">Read more →</a>'
                    if item.get("link") else ""
                )
                st.markdown(
                    f"""
                    <div class="news-card">
                        <div class="news-title">{item['title']}</div>
                        <div class="news-meta">
                            <span class="news-publisher">{item.get('publisher','')}</span>
                            <span>{item.get('published','')}</span>
                            {link_html}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
elif news is not None:
    st.markdown('<div class="section-header">Latest News</div>', unsafe_allow_html=True)
    st.caption("No news available for this ticker.")


# ── Raw data expander ───────────────────────────────────────────────────────────
if hist:
    with st.expander("Raw Preprocessed Data Table"):
        numeric_cols = [c for c in df.columns if c not in ["Volume"]]
        st.dataframe(
            df.sort_index(ascending=False).style.format("{:.4f}", subset=numeric_cols),
            use_container_width=True,
            height=400,
        )


# ── Footer ──────────────────────────────────────────────────────────────────────
st.markdown("---")
st.caption(
    "Data sourced from Yahoo Finance via yfinance.  "
    "Predictions are for educational purposes only — not financial advice."
)

# ── Schedule rerun for auto-refresh ────────────────────────────────────────────
# Rerun every second so the countdown ticks; full live-price refresh at 0
time.sleep(1)
st.rerun()
