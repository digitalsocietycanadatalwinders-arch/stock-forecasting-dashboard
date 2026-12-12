# Stock Forecasting Dashboard

**LSTM-Based Stock Price Prediction Using Historical Market Data**

An interactive academic research web application developed with Python and Streamlit for the MSc dissertation:

> **"Stock Price Prediction Using LSTM Networks on Historical Market Data"**

---

## Academic Scope & Disclaimer

This application is an experimental academic research prototype designed to demonstrate Long Short-Term Memory (LSTM) neural networks on historical stock market data (with ServiceNow, ticker `NOW`, as the primary empirical case study).

- All predictions, charts, and accuracy metrics are generated dynamically from the uploaded CSV dataset.
- Multi-day recursive future forecasts are experimental projections and **not** actual observations.
- **Disclaimer:** Outputs are experimental academic demonstrations only and **do not constitute financial, investment, or trading advice**.

---

## Technology Stack

- **Python 3**
- **Streamlit** — Interactive multi-section financial analytics dashboard
- **TensorFlow / Keras** — LSTM neural network training, EarlyStopping, and `.keras` export
- **Pandas & NumPy** — Chronological data cleaning, validation, and sequence engineering
- **Scikit-learn** — Leakage-free feature/target scaling and regression evaluation metrics
- **Plotly & Matplotlib** — Interactive web charts and publication-quality PNG exports

All processing runs **100% locally** without paid APIs, external subscriptions, or cloud services.

---

## Dashboard Navigation Sections

1. **Dashboard Overview** — Stock metadata, observation counts, date range, latest closing price, split summary, LSTM training status, and evaluation summary.
2. **Upload Dataset** — CSV uploader with schema validation, chronological sorting, duplicate & missing-value audit, data preview, and sample CSV format template.
3. **Data Exploration** — Closing price chart, Open/High/Low/Close line & candlestick charts, trading volume, descriptive statistics, missing-value audit, correlation heatmap, and technical indicators (`MA20`, `EMA20`, `RSI-14` using Wilder's smoothing, `MACD`, and `MACD Signal Line`).
4. **LSTM Model Training** — Leakage-free preprocessing (`80:20` chronological split, training-only scaler fitting, `60`-trading-day lookback windows), return-based vs raw price options, live training progress, loss curves, and model architecture/parameter counts.
5. **Stock Price Prediction** — One-step-ahead actual vs predicted prices, prediction error breakdown, comparison table, and experimental multi-day future horizon projection.
6. **Model Evaluation** — MAE, MSE, RMSE, MAPE metric cards, directional accuracy, Naïve Persistence (`P_t-1`) benchmark comparison, residual distribution, residuals over time, and residual error summary.
7. **Download Results** — Download cleaned dataset (CSV), actual vs predicted prices (CSV), evaluation metrics (CSV), publication-ready charts (PNG), and the trained Keras model (`.keras`).

---

## Forecasting Methodology

### 1. Return-Based One-Step-Ahead Formulation (Primary)
Daily percentage return is computed chronologically as:

$$R(t) = \frac{P(t) - P(t-1)}{P(t-1)} \times 100$$

Model predictions $\hat{R}(t)$ are converted back to predicted closing prices via:

$$\hat{P}(t) = P(t-1) \times \left(1 + \frac{\hat{R}(t)}{100}\right)$$

*(An experimental raw closing-price option is also available and clearly labelled for comparison.)*

### 2. Leakage-Free Preprocessing Pipeline
1. Validate required columns (`Date`, `Open`, `High`, `Low`, `Close`, `Adj Close`, `Volume`) and sort strictly chronologically.
2. Handle missing values causally (drop incomplete rows or chronological forward-fill).
3. Compute technical indicators (`MA20`, `EMA20`, 14-day Wilder `RSI`, `MACD`, `MACD Signal Line`, `Daily Return`).
4. Trim initial rows affected by indicator warm-up periods (`33` rows for EMA26 + 9-day Signal stabilization).
5. Split chronologically (`80%` Training/Validation block, `20%` Held-Out Testing set; never shuffled).
6. Fit feature and target scalers **strictly on the training subset**, then transform validation and testing splits.
7. Construct sequential sliding windows of **60 trading days** (`[t-60, ..., t-1] -> t`).

### 3. Default LSTM Architecture
- **Input:** `(60, num_features)`
- **LSTM Layer:** `64` units
- **Dropout Layer:** `0.2`
- **Dense Layer:** `32` units (`ReLU`)
- **Output Layer:** `1` unit (linear)
- **Optimiser:** `Adam` (`learning_rate = 0.001`)
- **Loss Function:** Mean Squared Error (`MSE`)
- **Training Control:** Max `100` epochs, `EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)`

---

## Project Structure

```text
stock_forecasting_dashboard/
│
├── app.py                          # Main Streamlit web application
├── requirements.txt                # Python package dependencies
├── README.md                       # Setup, architecture, and usage guide
│
├── .streamlit/
│   └── config.toml                 # Light financial dashboard theme configuration
│
├── models/
│   ├── __init__.py
│   └── lstm_model.py               # Keras LSTM builder, training, and .keras export
│
├── utils/
│   ├── __init__.py
│   ├── data_processing.py          # CSV validation, cleaning, and summary stats
│   ├── feature_engineering.py      # Technical indicators, warm-up trim, 60-day sequences
│   ├── evaluation.py               # MAE, MSE, RMSE, MAPE, residuals & naive baseline
│   └── visualisation.py            # Plotly interactive charts & Matplotlib PNG renders
│
├── assets/
│   ├── sample_csv_format.csv       # 15-row CSV schema reference
│   └── sample_NOW_historical.csv   # Sample historical ServiceNow (NOW) dataset
│
├── outputs/                        # Optional directory for exported CSV/PNG/model files
│
└── tests/
    └── test_pipeline.py            # Automated unit and integration tests
```

---

## Required CSV Dataset Format

Uploaded CSV files must include these exact 7 column headers (additional columns are safely ignored):

```csv
Date,Open,High,Low,Close,Adj Close,Volume
2021-12-13,128.930,132.234,128.534,131.188,131.188,4997500
2021-12-14,128.418,129.380,121.438,124.938,124.938,8298500
2021-12-15,125.332,129.614,124.916,129.408,129.408,7907500
```

A schema reference file is included at `assets/sample_csv_format.csv`, along with a sample historical dataset at `assets/sample_NOW_historical.csv`.

---

## Local Installation & Execution

1. **Navigate to the project directory:**
   ```bash
   cd stock_forecasting_dashboard
   ```

2. **(Optional) Create and activate a virtual environment:**
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   # macOS/Linux:
   source .venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Launch the Streamlit dashboard:**
   ```bash
   streamlit run app.py
   ```
   *(If `streamlit` is not directly on your system `PATH` on Windows, run `python -m streamlit run app.py`.)*

5. **Open in browser:**
   Navigate to `http://localhost:8501`, open **Upload Dataset**, and upload your CSV file (for example `assets/sample_NOW_historical.csv`).

---

## Running Automated Tests

```bash
python -m pytest -v
```
