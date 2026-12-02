# Military Expenditure & Arms Transfer Analytics Platform

An end-to-end analytics project on public defence data, with a focus on India. It covers spending trends,
arms-import supplier dependency, forecasting, country clustering and anomaly detection, delivered as an
interactive Streamlit dashboard with an automated PDF summary.

# link : https://india-defence-analytics.streamlit.app/

## What it does
- **Spending:** SIPRI military expenditure for ~175 countries (constant US$, % of GDP, % of government spending), benchmarking India against China, Pakistan and the USA.
- **Arms imports:** supplier shares and Herfindahl-Hirschman Index (HHI) concentration for India, Pakistan and China, plus an arms-transfer network view.
- **Forecasting:** time-based backtesting of naive/drift baselines, ARIMA, Prophet, XGBoost and an ensemble. Outputs are shown as a statistical range (empirical backtest errors) alongside illustrative scenarios.
- **Clustering:** K-Means and hierarchical clustering of countries by defence profile (cluster structure is weak; see the dashboard caveat).
- **Anomaly detection:** Isolation Forest and a robust z-score flag unusual spending moves. Flags are prompts for investigation, not evidence of events.

## Stack
Python, Pandas, NumPy, MySQL, SQLAlchemy, Statsmodels, Prophet, XGBoost, Scikit-learn, Plotly, NetworkX, Streamlit, ReportLab.

## Project layout
- `app/app.py` - Streamlit dashboard; `app/report.py` - PDF generator
- `data/processed/` - cleaned tables the dashboard reads (exported from the MySQL database)
- The data collection, cleaning, MySQL loading and modelling were done in Google Colab notebooks.

## Notes and limitations
- The latest year (2025) is provisional; SIPRI revises recent years.
- Forecasts are statistical extrapolations and do not know about budgets, conflicts or policy.
- SIPRI TIV measures military capability transferred, not price paid.
- Missing arms import/export figures were treated as zero for clustering.

## Data sources and attribution
- SIPRI Military Expenditure Database and SIPRI Arms Transfers Database (c) SIPRI. Used under SIPRI's non-commercial fair-use terms.
- World Bank Open Data.

The processed data is derived from SIPRI and World Bank sources. Please check their terms before reusing it.
