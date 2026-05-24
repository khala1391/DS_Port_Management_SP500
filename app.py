"""
Portfolio Factor Model Analysis
Group 7 · Y2H101 · Data Science for Business Analytics · 2026

Interactive Streamlit app for Carhart/FF3/CAPM factor model analysis
across four risk-profile US equity portfolios (2015-2024).
"""

import base64
import io
import pathlib
import warnings
import zipfile

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st
import yfinance as yf
from scipy.optimize import minimize
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

warnings.filterwarnings("ignore")

# ─── Page config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Portfolio Factor Analysis",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Floating profile badge (top-right) ──────────────────────────────────────
_static = pathlib.Path(__file__).parent / "static"
_imgs = [p for p in _static.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg")]
if _imgs:
    _b64 = base64.b64encode(_imgs[0].read_bytes()).decode()
    _mime = "jpeg" if _imgs[0].suffix.lower() in (".jpg", ".jpeg") else "png"
    st.markdown(
        f"""
        <style>
        .profile-float {{
            position: fixed;
            top: 3.5rem;
            right: 1rem;
            z-index: 999999;
            display: flex;
            align-items: center;
            gap: 10px;
            background: #ffffff;
            border-radius: 40px;
            padding: 5px 14px 5px 5px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.15);
        }}
        .profile-float img.av {{
            width: 44px;
            height: 44px;
            border-radius: 50%;
            object-fit: cover;
            border: 3px solid #0A66C2;
        }}
        .li-btn {{
            display: inline-flex;
            align-items: center;
            gap: 6px;
            background: #3b6fc4;
            color: white !important;
            border-radius: 8px;
            padding: 6px 14px 6px 6px;
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
            font-size: 13px;
            font-weight: 600;
            text-decoration: none;
            line-height: 1;
        }}
        .li-btn:hover {{
            background: #2d57a8;
        }}
        </style>
        <div class="profile-float">
            <img class="av" src="data:image/{_mime};base64,{_b64}"/>
            <a class="li-btn" href="https://www.linkedin.com/in/yuttapong-m/" target="_blank">
                <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" width="18" height="18"><rect width="24" height="24" rx="4" fill="white"/><path fill="#0A66C2" d="M20.447 20.452h-3.554v-5.569c0-1.328-.027-3.037-1.852-3.037-1.853 0-2.136 1.445-2.136 2.939v5.667H9.351V9h3.414v1.561h.046c.477-.9 1.637-1.85 3.37-1.85 3.601 0 4.267 2.37 4.267 5.455v6.286zM5.337 7.433c-1.144 0-2.063-.926-2.063-2.065 0-1.138.92-2.063 2.063-2.063 1.14 0 2.064.925 2.064 2.063 0 1.139-.925 2.065-2.064 2.065zm1.782 13.019H3.555V9h3.564v11.452zM22.225 0H1.771C.792 0 0 .774 0 1.729v20.542C0 23.227.792 24 1.771 24h20.451C23.2 24 24 23.227 24 22.271V1.729C24 .774 23.2 0 22.222 0h.003z"/></svg>
                yuttapong-m
            </a>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ─── Portfolio configurations ─────────────────────────────────────────────────
PORTFOLIOS = {
    "A — Aggressive": {
        "id": "A",
        "risk": "Highest",
        "color": "#e74c3c",
        "stocks": ["NVDA", "PGR", "LLY", "COST", "RSG", "CTAS", "MSFT", "AMZN", "MSI", "AAPL"],
        "vol_annual": None,
        "desc": "Tech-heavy portfolio targeting maximum capital appreciation. No volatility ceiling — accepts the full range of market risk.",
        "insight": (
            "**Group A** is concentrated in high-growth technology and healthcare names "
            "(NVDA, AMZN, MSFT, AAPL, LLY). A large positive **RM-RF loading** confirms "
            "aggressive market amplification — the portfolio moves more than the index. "
            "Positive **UMD loading** (momentum) reflects its tilt toward recent winners, "
            "which paid off handsomely during the 2023–2024 US tech rally. "
            "**Alpha (α)** captures systematic outperformance beyond factor compensation; "
            "a strongly positive α suggests the stock selection added value independent of "
            "style tilts."
        ),
    },
    "B — Growth": {
        "id": "B",
        "risk": "High",
        "color": "#e67e22",
        "stocks": ["PGR", "LLY", "COST", "RSG", "CTAS", "MSFT", "AMZN", "MSI", "AAPL", "TT"],
        "vol_annual": 0.15,
        "desc": "Quality-growth portfolio with moderate risk controls (≤15% annual volatility).",
        "insight": (
            "**Group B** replaces NVDA with TT (Trane Technologies), diversifying away from "
            "pure semiconductor concentration while keeping the core compounders. The RM-RF "
            "beta is slightly lower than Group A. **HML loading is typically negative** — "
            "growth stocks trade at high price-to-book ratios, which is the opposite of the "
            "value factor definition. The 15% annual volatility ceiling used in portfolio "
            "management trims position sizes during volatile periods, reducing tail risk "
            "compared to Group A."
        ),
    },
    "C — Balanced": {
        "id": "C",
        "risk": "Moderate",
        "color": "#27ae60",
        "stocks": ["PGR", "LLY", "COST", "RSG", "CTAS", "MSFT", "AMZN", "MSI", "AAPL", "TT"],
        "vol_annual": 0.10,
        "desc": "Same constituents as Group B with a tighter ≤10% annual volatility constraint.",
        "insight": (
            "**Group C** shares the same universe as Group B but applies a stricter "
            "10% annual volatility ceiling in live management. This forces more frequent "
            "reductions to cash or smaller positions during turbulent periods, dampening "
            "both upside and downside. Factor loadings (α, β) are similar to Group B when "
            "using static equal-weight allocations here, but the **risk-adjusted Sharpe ratio** "
            "reflects the tighter regime controls. Cumulative return may lag Group B during "
            "rallies due to defensive trimming."
        ),
    },
    "D — Conservative": {
        "id": "D",
        "risk": "Low",
        "color": "#2980b9",
        "stocks": ["PGR", "COST", "RSG", "CTAS", "MSFT", "MSI", "TT", "WM", "BSX", "NDAQ"],
        "vol_annual": 0.05,
        "desc": "Capital-preservation focus with stable defensive names. ≤5% annual volatility.",
        "insight": (
            "**Group D** replaces speculative names with steady compounders: **WM** (Waste "
            "Management), **BSX** (Boston Scientific), and **NDAQ** (Nasdaq Inc). These "
            "businesses have stable cash flows and lower cyclical exposure. The **RM-RF beta "
            "is typically below 1**, meaning the portfolio underperforms in strong bull "
            "markets but outperforms on a risk-adjusted basis during downturns. A positive "
            "**HML (value) loading** may emerge as defensive stocks often trade at lower "
            "multiples. The 5% annual vol ceiling provides strong capital protection."
        ),
    },
}

# ─── Factor model configurations ─────────────────────────────────────────────
MODELS = {
    "CAPM  (1-Factor)": {
        "factors": ["RM-RF"],
        "color": "#9b59b6",
        "desc": (
            "**Capital Asset Pricing Model** relates portfolio excess return to a single "
            "market factor. The intercept **α** measures the average excess return beyond "
            "market risk compensation. Simple but often insufficient — one factor leaves "
            "significant variance unexplained for style-tilted portfolios."
        ),
    },
    "Fama-French  3-Factor": {
        "factors": ["RM-RF", "SMB", "HML"],
        "color": "#e67e22",
        "desc": (
            "**Fama-French 3-Factor** adds two empirically documented premiums: "
            "**SMB** (small-cap over large-cap) and **HML** (high book-to-market over low). "
            "This improves R² substantially for most equity portfolios. A negative HML "
            "beta is typical for growth-oriented portfolios that hold high P/B stocks."
        ),
    },
    "Carhart  4-Factor": {
        "factors": ["RM-RF", "SMB", "HML", "UMD"],
        "color": "#27ae60",
        "desc": (
            "**Carhart 4-Factor** extends FF3 with **UMD** (Up Minus Down: momentum). "
            "Momentum was identified by Jegadeesh & Titman (1993) and incorporated by "
            "Carhart (1997). This is the **benchmark model** used in this project to "
            "evaluate each portfolio's factor exposures and abnormal return."
        ),
    },
}

FACTOR_LABELS = {
    "RM-RF": "Market Excess Return  (market beta)",
    "SMB":   "Small Minus Big  (size premium)",
    "HML":   "High Minus Low B/M  (value premium)",
    "UMD":   "Up Minus Down  (momentum)",
}

# ─── Data fetchers (cached) ───────────────────────────────────────────────────

@st.cache_data(ttl=86_400, show_spinner=False)
def load_ff_factors(start_year: int = 2015) -> pd.DataFrame:
    """Download daily Fama-French 3-factor + Momentum from Kenneth French's website."""

    def _parse_zip(url: str, col_map: dict) -> pd.DataFrame:
        resp = requests.get(url, timeout=30)
        resp.raise_for_status()
        z = zipfile.ZipFile(io.BytesIO(resp.content))
        csv_name = next(n for n in z.namelist() if n.upper().endswith(".CSV"))
        raw = z.read(csv_name).decode("utf-8", errors="ignore")
        lines = raw.splitlines()
        # Find the header row that contains factor names
        header_idx = next(
            i for i, line in enumerate(lines)
            if any(k in line for k in col_map)
        )
        df = pd.read_csv(
            io.StringIO("\n".join(lines[header_idx:])),
            index_col=0,
            na_values=["-99.99", "-999"],
        )
        # Parse dates with coerce so footer text rows become NaT, then drop them
        df.index = pd.to_datetime(df.index.astype(str).str.strip(), format="%Y%m%d", errors="coerce")
        df = df[df.index.notna()]
        df.index.name = "Date"
        df = df.rename(columns=col_map)
        keep = [v for v in col_map.values() if v in df.columns]
        return (df[keep].astype(float) / 100).loc[f"{start_year}-01-01":]

    ff3 = _parse_zip(
        "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_Factors_daily_CSV.zip",
        {"Mkt-RF": "RM-RF", "SMB": "SMB", "HML": "HML", "RF": "RF"},
    )
    mom = _parse_zip(
        "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Momentum_Factor_daily_CSV.zip",
        {"Mom": "UMD"},
    )
    return ff3.join(mom, how="inner").dropna()


@st.cache_data(ttl=3_600, show_spinner=False)
def load_prices(stocks: tuple, start: str, end: str) -> pd.DataFrame:
    """Download adjusted close prices via yfinance and return a tidy DataFrame."""
    raw = yf.download(list(stocks), start=start, end=end, auto_adjust=True, progress=False)
    # yfinance ≥0.2 returns MultiIndex columns for multiple tickers
    close = raw.xs("Close", axis=1, level=0) if isinstance(raw.columns, pd.MultiIndex) else raw[["Close"]].rename(columns={"Close": stocks[0]})
    if isinstance(close, pd.Series):
        close = close.to_frame(stocks[0])
    return close.dropna(how="all")


def pct_returns(prices: pd.DataFrame) -> pd.DataFrame:
    return prices.pct_change().replace([np.inf, -np.inf], np.nan).dropna()


# ─── Portfolio utilities ──────────────────────────────────────────────────────

def max_sharpe_weights(mu: np.ndarray, cov: np.ndarray, rf: float = 0.0) -> np.ndarray:
    """Maximize Sharpe ratio (no short selling) via scipy.optimize."""
    n = len(mu)

    def neg_sharpe(w: np.ndarray) -> float:
        p_ret = float(w @ mu)
        p_vol = float(np.sqrt(w @ cov @ w))
        return -(p_ret - rf) / p_vol if p_vol > 1e-10 else 1e10

    result = minimize(
        neg_sharpe,
        x0=np.ones(n) / n,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * n,
        constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}],
        options={"ftol": 1e-12, "maxiter": 2000},
    )
    w = np.maximum(result.x, 0.0)
    return w / w.sum()


def calc_metrics(returns: pd.Series, rf_series: pd.Series | None = None, T: int = 252) -> dict:
    r = returns.dropna()
    ann_r = float(r.mean() * T)
    ann_v = float(r.std() * np.sqrt(T))
    cum = float((1 + r).prod() - 1)
    rf_avg = float(rf_series.reindex(r.index).ffill().mean() * T) if rf_series is not None else 0.0
    sharpe = (ann_r - rf_avg) / ann_v if ann_v > 0 else float("nan")
    return {
        "Cumulative Return": cum,
        "Ann. Return": ann_r,
        "Ann. Volatility": ann_v,
        "Sharpe Ratio": sharpe,
    }


# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️  Settings")
    port_name = st.selectbox("Portfolio Group", list(PORTFOLIOS.keys()), index=0)
    model_name = st.selectbox("Factor Model", list(MODELS.keys()), index=2)
    weight_mode = st.radio(
        "Portfolio Weights",
        ["Equal Weight", "Max Sharpe (Optimized)"],
        help="Max Sharpe uses scipy to find optimal long-only weights on the training period.",
    )
    st.divider()
    st.subheader("📅 Date Range")
    ca, cb = st.columns(2)
    train_start = ca.date_input("Train start", value=pd.Timestamp("2015-01-01"))
    train_end = cb.date_input("Train end", value=pd.Timestamp("2022-12-31"))
    test_end = st.date_input("Test end", value=pd.Timestamp("2024-12-31"))
    st.divider()
    st.caption("**Data sources**")
    st.caption("Factors: [Ken French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html)")
    st.caption("Prices: Yahoo Finance (yfinance)")

# ─── Resolve config ───────────────────────────────────────────────────────────
port = PORTFOLIOS[port_name]
mdl = MODELS[model_name]
facs = mdl["factors"]
stks = tuple(port["stocks"])
model_label = model_name.replace("  ", " ")

# ─── Page header ─────────────────────────────────────────────────────────────
st.title("📈 Portfolio Factor Model Analysis")
st.caption("Group 7 · Y2H101 · Data Science for Business Analytics · 2026")

# ─── Load data ────────────────────────────────────────────────────────────────
with st.spinner("Fetching factor & price data (first load ~15 s) …"):
    try:
        ff = load_ff_factors(start_year=train_start.year)
    except Exception as exc:
        st.error(f"Could not download Fama-French factors: {exc}")
        st.stop()

    prices_raw = load_prices(stks, str(train_start), str(test_end))
    spx_raw = load_prices(("^GSPC",), str(train_start), str(test_end))

ret_all = pct_returns(prices_raw)
spx_ret = pct_returns(spx_raw).squeeze()  # Series

# Align returns with factors
df = ret_all.join(ff[facs + ["RF"]], how="inner").dropna()
train = df[df.index <= str(train_end)]
test = df[(df.index > str(train_end)) & (df.index <= str(test_end))]

if train.empty or test.empty:
    st.error("Not enough data for the selected date range. Try widening the window.")
    st.stop()

# ─── Portfolio weights ────────────────────────────────────────────────────────
train_ret_only = train[list(stks)]

if weight_mode == "Max Sharpe (Optimized)":
    with st.spinner("Optimizing Max Sharpe weights …"):
        w = max_sharpe_weights(
            train_ret_only.mean().values,
            train_ret_only.cov().values,
            rf=float(train["RF"].mean()),
        )
else:
    w = np.ones(len(stks)) / len(stks)

weights = pd.Series(w, index=stks)

# ─── Fit factor model (training) ─────────────────────────────────────────────
train_port = train_ret_only.dot(weights)
train_excess = train_port - train["RF"]
X_tr = train[facs].values
y_tr = train_excess.values
valid_tr = ~np.isnan(y_tr) & ~np.any(np.isnan(X_tr), axis=1)

lr = LinearRegression().fit(X_tr[valid_tr], y_tr[valid_tr])
alpha_ann = float(lr.intercept_) * 252
betas = dict(zip(facs, lr.coef_.tolist()))
r2_in = r2_score(y_tr[valid_tr], lr.predict(X_tr[valid_tr]))

# ─── Out-of-sample evaluation ─────────────────────────────────────────────────
test_ret_only = test[list(stks)]
test_port = test_ret_only.dot(weights)
test_excess = test_port - test["RF"]
X_te = test[facs].values
y_te = test_excess.values
valid_te = ~np.isnan(y_te) & ~np.any(np.isnan(X_te), axis=1)

y_pred = lr.predict(X_te)
r2_out = r2_score(y_te[valid_te], y_pred[valid_te]) if valid_te.sum() > 2 else float("nan")
pred_port = pd.Series(y_pred + test["RF"].values, index=test.index)

actual_metrics = calc_metrics(test_port, test["RF"])
pred_metrics = calc_metrics(pred_port, test["RF"])

# ─── Tabs ─────────────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["📋  Overview", "🔬  Factor Model", "📈  Performance"])

# ════════════════════════════════════════════════════════════════════════════════
# Tab 1 · Overview
# ════════════════════════════════════════════════════════════════════════════════
with tab1:
    risk_icon = {"Highest": "🔴", "High": "🟠", "Moderate": "🟡", "Low": "🟢"}
    col_info, col_chart = st.columns([1, 1])

    with col_info:
        st.subheader(f"Group {port['id']}  ·  {port_name.split('—')[1].strip()}")
        st.markdown(port["desc"])
        st.markdown(f"**Risk Level:** {risk_icon[port['risk']]} {port['risk']}")
        if port["vol_annual"]:
            st.markdown(f"**Vol. Ceiling:** {port['vol_annual']:.0%} / year")
        st.markdown(f"**Stocks ({len(stks)}):** {', '.join(stks)}")
        st.markdown(f"**Weights:** {weight_mode}")
        st.markdown(f"**Model:** {model_label}")

        st.divider()
        w_tbl = weights.rename("Weight").to_frame()
        w_tbl["Weight %"] = (w_tbl["Weight"] * 100).round(2).astype(str) + "%"
        st.dataframe(w_tbl[["Weight %"]], use_container_width=True)

    with col_chart:
        fig_pie = px.pie(
            names=list(weights.index),
            values=weights.values,
            title=f"Portfolio Weights — {weight_mode}",
            hole=0.38,
            color_discrete_sequence=px.colors.qualitative.Pastel,
        )
        fig_pie.update_traces(textposition="inside", textinfo="label+percent")
        fig_pie.update_layout(showlegend=False, margin=dict(t=50, b=10))
        st.plotly_chart(fig_pie, use_container_width=True)

    st.divider()
    st.markdown("### 💡 Portfolio Insight")
    st.markdown(port["insight"])

# ════════════════════════════════════════════════════════════════════════════════
# Tab 2 · Factor Model
# ════════════════════════════════════════════════════════════════════════════════
with tab2:
    st.subheader(f"{model_label}  —  Training Period  ({train_start} → {train_end})")
    st.info(mdl["desc"])

    m1, m2, m3 = st.columns(3)
    m1.metric(
        "α  (annualized)",
        f"{alpha_ann:+.3%}",
        help="Daily intercept × 252. Positive = the portfolio earns above its factor-implied return.",
    )
    m2.metric(
        "R²  in-sample",
        f"{r2_in:.3f}",
        help="Fraction of daily excess-return variance explained by the model on the training set.",
    )
    m3.metric(
        "R²  out-of-sample",
        f"{r2_out:.3f}" if not np.isnan(r2_out) else "N/A",
        help="Out-of-sample fit on the test period.",
    )

    st.subheader("Factor Loadings (β)")
    betas_df = pd.DataFrame(
        [
            {
                "Factor": f,
                "β": round(v, 5),
                "Direction": "↑ Positive" if v > 0 else "↓ Negative",
                "Interpretation": FACTOR_LABELS[f],
            }
            for f, v in betas.items()
        ]
    )
    st.dataframe(betas_df, use_container_width=True, hide_index=True)

    # Beta bar chart
    colors = [port["color"] if v >= 0 else "#c0392b" for v in betas.values()]
    fig_bar = go.Figure(
        go.Bar(x=list(betas.keys()), y=list(betas.values()), marker_color=colors)
    )
    fig_bar.add_hline(y=0, line_dash="dot", line_color="#aaa")
    fig_bar.update_layout(
        title="Factor Loadings (β)",
        xaxis_title="Factor",
        yaxis_title="β",
        height=320,
        margin=dict(t=50, b=40),
    )
    st.plotly_chart(fig_bar, use_container_width=True)

    with st.expander("📖 Factor Definitions"):
        st.markdown(
            """
| Factor | Full Name | What a positive β means |
|--------|-----------|--------------------------|
| **RM-RF** | Market Excess Return | Portfolio moves more than the market (high market beta) |
| **SMB** | Small Minus Big | Tilts toward smaller-cap stocks |
| **HML** | High Minus Low B/M | Tilts toward value stocks (high book-to-market) |
| **UMD** | Up Minus Down | Tilts toward recent momentum winners |
"""
        )

# ════════════════════════════════════════════════════════════════════════════════
# Tab 3 · Performance
# ════════════════════════════════════════════════════════════════════════════════
with tab3:
    st.subheader(f"Out-of-Sample Performance  ({train_end} → {test_end})")

    # Metrics table
    met_df = pd.DataFrame(
        {
            "Metric": list(actual_metrics.keys()),
            "Actual Portfolio": [
                f"{v:.2%}" if k != "Sharpe Ratio" else f"{v:.2f}"
                for k, v in actual_metrics.items()
            ],
            "Model Predicted": [
                f"{v:.2%}" if k != "Sharpe Ratio" else f"{v:.2f}"
                for k, v in pred_metrics.items()
            ],
        }
    )
    st.dataframe(met_df, use_container_width=True, hide_index=True)

    # Cumulative return chart
    cum_actual = (1 + test_port).cumprod()
    cum_pred = (1 + pred_port).cumprod()
    spx_aligned = spx_ret.reindex(test.index).dropna()
    cum_spx = (1 + spx_aligned).cumprod()

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=cum_actual.index,
            y=cum_actual.values,
            name="Actual Portfolio",
            line=dict(color=port["color"], width=2.5),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=cum_pred.index,
            y=cum_pred.values,
            name=f"{model_label} Predicted",
            line=dict(color=mdl["color"], width=2, dash="dash"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=cum_spx.index,
            y=cum_spx.values,
            name="S&P 500",
            line=dict(color="#95a5a6", width=1.5),
        )
    )
    fig.update_layout(
        title="Cumulative Return — Test Period (Base = 1.0)",
        xaxis_title="Date",
        yaxis_title="Cumulative Return",
        hovermode="x unified",
        legend=dict(orientation="h", y=-0.18),
        height=480,
        margin=dict(t=50, b=80),
    )
    st.plotly_chart(fig, use_container_width=True)

    # Interpretation text
    st.divider()
    st.markdown("### 📝 Interpretation")
    direction = "above" if alpha_ann > 0 else "below"
    color_tag = "green" if alpha_ann > 0 else "red"
    st.markdown(
        f"""
The **actual portfolio return** reflects real price movements of the {len(stks)}-stock
portfolio ({weight_mode.lower()}) during the test period.

The **model-predicted return** reconstructs what the **{model_label}** would have
forecast given the realized factor returns. The gap between the two lines represents
**pricing error** — return components not captured by the selected factors.

**Alpha (α = {alpha_ann:+.2%} annualized):** the portfolio earned {direction} its
factor-implied return on average.
{'A positive alpha suggests the stock selection or weighting added value independent of market and style tilts.' if alpha_ann > 0 else 'A negative alpha suggests the selection or timing detracted from factor-implied performance.'}

**R² out-of-sample = {r2_out:.3f}:** the {model_label} explains
{r2_out * 100:.1f}% of the daily return variance in the test period.
{'Consider upgrading to the Carhart 4-Factor model for a better fit.' if r2_out < 0.6 and model_label != 'Carhart 4-Factor' else ''}
"""
    )
