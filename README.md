# Portfolio Optimization & Factor Model Analysis

**Data Science for Business Analytics · 2026**

Portfolio optimization and Fama-French / Carhart factor model analysis across four risk-profile US equity portfolios (2015–2024), with an interactive Streamlit web application.

---

## Overview

This project constructs and evaluates four US equity portfolios — spanning **Aggressive → Conservative** risk profiles — using:

1. **Max Sharpe optimization** (no short-selling, via convex transform) to set initial portfolio weights
2. **Carhart 4-factor model** (Market, SMB, HML, UMD) to decompose returns into factor exposures and abnormal return (α)
3. **Rule-based portfolio management** with volatility thresholds to control live drawdown

The interactive web app lets you compare CAPM, Fama-French 3-factor, and Carhart 4-factor models across all four groups side-by-side.

---

## Portfolio Groups

| Group | Profile | Stocks | Vol Ceiling |
|-------|---------|--------|-------------|
| **A** | Aggressive | NVDA PGR LLY COST RSG CTAS MSFT AMZN MSI AAPL | None |
| **B** | Growth | PGR LLY COST RSG CTAS MSFT AMZN MSI AAPL TT | 15% / yr |
| **C** | Balanced | PGR LLY COST RSG CTAS MSFT AMZN MSI AAPL TT | 10% / yr |
| **D** | Conservative | PGR COST RSG CTAS MSFT MSI TT WM BSX NDAQ | 5% / yr |

---

## Factor Models

| Model | Factors | Use |
|-------|---------|-----|
| **CAPM** | RM-RF | Baseline single-factor |
| **Fama-French 3-Factor** | RM-RF, SMB, HML | Adds size & value premia |
| **Carhart 4-Factor** | RM-RF, SMB, HML, UMD | Benchmark — adds momentum |

---

## Project Structure

```
Final/
├── app.py                  # Streamlit web app (run this)
├── requirements.txt
├── notebooks/
│   └── Project_V2_Edited_06.ipynb   # Full analysis notebook
├── docs/
│   └── Mini Project 2 - Group 7.pdf # Project report
├── .venv/                  # Virtual environment (gitignored)
├── .gitignore
└── .gitattributes
```

---

## Getting Started

### 1 · Clone & set up environment

```bash
git clone <repo-url>
cd Final
python -m venv .venv

# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 2 · Run the web app

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

### 3 · Run the full notebook

```bash
jupyter notebook notebooks/Project_V2_Edited_06.ipynb
```

> The notebook requires the raw data CSVs in a `data/` folder (downloaded via `gdown` in Cell 2).

---

## Web App Features

- **Select portfolio group** (A / B / C / D) and **factor model** (CAPM / FF3 / Carhart4)
- **Equal weight** or **Max Sharpe optimized** allocations
- Interactive pie chart of portfolio weights
- Factor loadings table (α, β per factor) with bar chart
- In-sample and out-of-sample R²
- Cumulative return chart vs S&P 500 for the test period
- Interpretation commentary per group and model

---

## Tech Stack

| Layer | Tool |
|-------|------|
| Web app | Streamlit + Plotly |
| Data | yfinance · Kenneth French Data Library |
| Models | scikit-learn LinearRegression · scipy optimize |
| Optimization | cvxpy (notebook) · scipy SLSQP (app) |
| Analysis | pandas · numpy |

---

## Author

<p align="center">
  <img src="https://github.com/khala1391.png" width="120" style="border-radius:50%;" alt="Yuttapong M."/>
  <br/><br/>
  <strong>Yuttapong M.</strong>
  <br/>
  <a href="https://www.linkedin.com/in/yuttapong-m/">
    <img src="https://img.shields.io/badge/LinkedIn-Yuttapong%20M.-0A66C2?logo=linkedin&logoColor=white&style=flat-square" alt="LinkedIn"/>
  </a>
</p>
