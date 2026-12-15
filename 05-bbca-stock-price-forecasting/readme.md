# BBCA Stock Price Forecasting: LSTM vs. Linear Regression

An end-to-end time-series forecasting project predicting the daily closing price of **PT Bank Central Asia Tbk (`BBCA.JK`)** using historical market data fetched directly via the Yahoo Finance API (`yfinance`). This project benchmarks a Deep Learning **Long Short-Term Memory (LSTM)** network against a classical **Linear Regression** baseline across both historical backtesting and a 1-month (22 trading days) recursive out-of-sample forecast.

---

## Project Highlights
- **Live Data Ingestion:** Automated extraction of 5-year daily adjusted OHLCV data (`auto_adjust=True`) using `yfinance`.
- **Leakage-Free Preprocessing:** `MinMaxScaler` is fitted strictly on the 80% training split before transforming the 20% test split using a 60-day sliding window.
- **Model Benchmarking:** Side-by-side backtesting evaluation between a stacked 2-layer LSTM architecture (with Dropout regularization) and Linear Regression on aligned test dates.
- **1-Month Forward Projection:** Recursive multi-step forecasting comparing how LSTM and Linear Regression project price trajectories over the next 22 trading days (~1 calendar month).

---

## Model Performance (Backtesting)

| Model | RMSE (IDR) | MAE (IDR) | MAPE (%) |
| :--- | :---: | :---: | :---: |
| **LSTM** | `[Isi RMSE LSTM]` | `[Isi MAE LSTM]` | `[Isi MAPE LSTM]%` |
| **Linear Regression** | `[Isi RMSE LR]` | `[Isi MAE LR]` | `[Isi MAPE LR]%` |

*(Catatan: Ganti nilai di dalam tanda kurung siku dengan angka hasil output tabel evaluasi dari Sel 4 di notebook kamu).*

### Historical Backtesting Comparison
![Backtesting Comparison](images/bbca_backtesting_comparison.png)

### 1-Month Forward Forecast Comparison (22 Trading Days)
![1-Month Forecast Comparison](images/bbca_forecast_comparison_1month.png)

---

## Key Takeaways & Insights
- **Autoregressive Lag Behavior:** Daily stock prices exhibit strong random-walk characteristics ($y_t \approx y_{t-1}$), enabling simple linear baselines to achieve low single-step error metrics while LSTM captures non-linear momentum across 60-day sequences.
- **Forward Projection Dynamics:** In recursive multi-step forecasting, Linear Regression produces a smooth, nearly linear drift based on long-term trend slope, whereas LSTM reacts more dynamically to recent 60-day momentum before gradually flattening as prediction uncertainty compounds.

---

## Repository Structure
```text
05-bbca-stock-price-forecasting/
├── notebooks/
│   └── BBCA_Stock_Forecasting_LSTM_vs_LR.ipynb
├── images/
│   ├── bbca_backtesting_comparison.png
│   └── bbca_forecast_comparison_1month.png
├── requirements.txt
└── README.md
```

---

## How to Run
1. Clone the repository and navigate to this project folder:
   ```bash
   git clone https://github.com/tamskuy/data-analytics-portfolio.git
   cd data-analytics-portfolio/05-bbca-stock-price-forecasting
   ```
2. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Launch Jupyter Notebook and run all cells in `notebooks/BBCA_Stock_Forecasting_LSTM_vs_LR.ipynb`.

> **Disclaimer:** This project is developed strictly for educational and data analytics portfolio purposes and does not constitute financial or investment advice.