"""Stock Forecasting Dashboard — Streamlit Application.

MSc Dissertation Prototype:
    "Stock Price Prediction Using LSTM Networks on Historical Market Data"
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from models.lstm_model import (
    LSTMConfig,
    export_keras_model_bytes,
    predict_with_lstm,
    train_lstm_model,
)
from utils.data_processing import (
    REQUIRED_COLUMNS,
    get_descriptive_statistics,
    handle_missing_values,
    validate_and_load_csv,
)
from utils.evaluation import build_metrics_export_df, evaluate_predictions
from utils.feature_engineering import (
    STANDARD_INDICATOR_FEATURES,
    STATIONARY_FEATURES,
    TECHNICAL_INDICATOR_INFO,
    compute_technical_indicators,
    generate_experimental_future_forecast,
    prepare_lstm_datasets,
    reconstruct_prices,
)
from utils.visualisation import (
    plot_actual_vs_predicted_plotly,
    plot_closing_price_plotly,
    plot_correlation_heatmap_plotly,
    plot_future_forecast_plotly,
    plot_macd_plotly,
    plot_ohlc_trends_plotly,
    plot_prediction_error_plotly,
    plot_residual_distribution_plotly,
    plot_residuals_over_time_plotly,
    plot_rsi_plotly,
    plot_train_val_test_split_plotly,
    plot_training_loss_plotly,
    plot_volume_plotly,
    render_actual_vs_predicted_png,
    render_residual_analysis_png,
    render_technical_indicators_png,
    render_training_loss_png,
)

NAV_SECTIONS: list[str] = [
    "Dashboard Overview",
    "Upload Dataset",
    "Data Exploration",
    "LSTM Model Training",
    "Stock Price Prediction",
    "Model Evaluation",
    "Download Results",
]

OUTPUTS_DIR = Path(__file__).resolve().parent / "outputs"
ASSETS_DIR = Path(__file__).resolve().parent / "assets"


# ---------------------------------------------------------------------------
# Page Configuration & Styling
# ---------------------------------------------------------------------------

def configure_page() -> None:
    st.set_page_config(
        page_title="Stock Forecasting Dashboard",
        page_icon="📈",
        layout="wide",
        initial_sidebar_state="expanded",
    )


def inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        /* Main background and typography */
        .stApp {
            background-color: #F4F6F9;
            color: #0F172A;
        }
        .block-container {
            padding-top: 1.4rem;
            padding-bottom: 2.5rem;
        }

        /* Sidebar dark-blue academic palette */
        section[data-testid="stSidebar"] {
            background-color: #0B1F3A;
            color: #F8FAFC;
        }
        section[data-testid="stSidebar"] * {
            color: #E2E8F0;
        }
        section[data-testid="stSidebar"] .stRadio > div {
            gap: 0.25rem;
        }
        section[data-testid="stSidebar"] .stRadio label {
            background-color: rgba(255, 255, 255, 0.04);
            padding: 0.45rem 0.75rem;
            border-radius: 6px;
            border-left: 3px solid transparent;
            transition: background-color 0.15s ease;
        }
        section[data-testid="stSidebar"] .stRadio label:hover {
            background-color: rgba(59, 130, 246, 0.18);
        }
        section[data-testid="stSidebar"] button {
            background-color: #1E3A8A !important;
            color: #FFFFFF !important;
            border: 1px solid #3B82F6 !important;
        }
        section[data-testid="stSidebar"] button:hover {
            background-color: #2563EB !important;
        }

        /* Dashboard Header Banner */
        .dashboard-banner {
            background: linear-gradient(135deg, #0B1F3A 0%, #173763 100%);
            color: #FFFFFF;
            padding: 1.35rem 1.75rem;
            border-radius: 10px;
            margin-bottom: 1.25rem;
            border-bottom: 4px solid #2563EB;
            box-shadow: 0 4px 12px rgba(11, 31, 58, 0.12);
        }
        .dashboard-banner h1 {
            color: #FFFFFF;
            margin: 0;
            font-size: 1.85rem;
            font-weight: 700;
            letter-spacing: -0.01em;
        }
        .dashboard-banner .subtitle {
            color: #CBD5E1;
            margin-top: 0.25rem;
            font-size: 1.02rem;
            font-style: italic;
        }
        .dashboard-banner .badge {
            display: inline-block;
            margin-top: 0.65rem;
            padding: 0.22rem 0.65rem;
            background-color: rgba(37, 99, 235, 0.35);
            border: 1px solid rgba(147, 197, 253, 0.45);
            border-radius: 999px;
            font-size: 0.78rem;
            color: #E0F2FE;
        }

        /* Metric cards */
        div[data-testid="stMetric"] {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-top: 3px solid #1D4ED8;
            border-radius: 8px;
            padding: 0.85rem 1rem;
            box-shadow: 0 1px 4px rgba(15, 23, 42, 0.05);
        }
        div[data-testid="stMetric"] label {
            color: #475569 !important;
            font-weight: 600 !important;
            font-size: 0.82rem !important;
        }
        div[data-testid="stMetric"] div[data-testid="stMetricValue"] {
            color: #0B1F3A !important;
            font-weight: 700 !important;
        }

        /* Section cards & academic notes */
        .academic-card {
            background-color: #FFFFFF;
            border: 1px solid #DCE3EC;
            border-left: 4px solid #1D4ED8;
            border-radius: 8px;
            padding: 1rem 1.25rem;
            margin-bottom: 1rem;
        }
        .academic-card h4 {
            margin: 0 0 0.4rem 0;
            color: #0B1F3A;
        }
        .status-pill {
            display: inline-block;
            padding: 0.2rem 0.6rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
        }
        .status-ok {
            background-color: #DCFCE7;
            color: #166534;
        }
        .status-pending {
            background-color: #FEF3C7;
            color: #92400E;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Session State Management
# ---------------------------------------------------------------------------

def init_session_state() -> None:
    defaults: dict[str, Any] = {
        "nav_page": "Dashboard Overview",
        "uploader_key": 0,
        "dataset_hash": None,
        "ticker_name": None,
        "raw_df": None,
        "cleaned_df": None,
        "indicator_df": None,
        "validation_report": None,
        "cleaning_info": None,
        "missing_strategy": "drop",
        "forecast_mode": "return",
        "feature_preset": "stationary",
        "scaler_type": "StandardScaler",
        "sequence_length": 60,
        "train_ratio": 0.80,
        "lstm_units": 64,
        "dropout_rate": 0.2,
        "dense_units": 32,
        "learning_rate": 0.001,
        "max_epochs": 100,
        "patience": 10,
        "batch_size": 32,
        "prepared_data": None,
        "training_result": None,
        "trained_config_hash": None,
        "predictions_df": None,
        "eval_results": None,
        "future_forecast_df": None,
        "future_horizon": 5,
        "model_keras_bytes": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def clear_model_outputs() -> None:
    """Reset trained model, predictions, and evaluation state when data or settings change."""
    for key in (
        "prepared_data",
        "training_result",
        "trained_config_hash",
        "predictions_df",
        "eval_results",
        "future_forecast_df",
        "model_keras_bytes",
    ):
        st.session_state[key] = None


def reset_entire_application() -> None:
    """Clear all uploaded data, model state, and increment uploader key for a fresh start."""
    for key in (
        "dataset_hash",
        "ticker_name",
        "raw_df",
        "cleaned_df",
        "indicator_df",
        "validation_report",
        "cleaning_info",
    ):
        st.session_state[key] = None
    clear_model_outputs()
    st.session_state.uploader_key += 1
    st.session_state.nav_page = "Upload Dataset"


def compute_training_config_hash() -> str:
    """Create a deterministic fingerprint of dataset + preprocessing + LSTM hyperparameters."""
    payload = {
        "dataset_hash": st.session_state.dataset_hash,
        "missing_strategy": st.session_state.missing_strategy,
        "forecast_mode": st.session_state.forecast_mode,
        "feature_preset": st.session_state.feature_preset,
        "scaler_type": st.session_state.scaler_type,
        "sequence_length": st.session_state.sequence_length,
        "train_ratio": st.session_state.train_ratio,
        "lstm_units": st.session_state.lstm_units,
        "dropout_rate": st.session_state.dropout_rate,
        "dense_units": st.session_state.dense_units,
        "learning_rate": st.session_state.learning_rate,
        "max_epochs": st.session_state.max_epochs,
        "patience": st.session_state.patience,
        "batch_size": st.session_state.batch_size,
    }
    encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def safe_ticker_slug() -> str:
    ticker = st.session_state.ticker_name or "STOCK"
    cleaned = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in ticker.strip())
    return cleaned.strip("_") or "STOCK"


# ---------------------------------------------------------------------------
# Shared UI Helpers
# ---------------------------------------------------------------------------

def render_header() -> None:
    st.markdown(
        """
        <div class="dashboard-banner">
            <h1>Stock Forecasting Dashboard</h1>
            <div class="subtitle">LSTM-Based Stock Price Prediction Using Historical Market Data</div>
            <span class="badge">MSc Dissertation Research Prototype &bull; Experimental Academic Analysis Only</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar() -> str:
    with st.sidebar:
        st.markdown("### Navigation")
        selected = st.radio(
            "Select Dashboard Section",
            options=NAV_SECTIONS,
            key="nav_page",
            label_visibility="collapsed",
        )

        st.markdown("---")
        st.markdown("### Workspace Status")
        if st.session_state.cleaned_df is not None:
            df = st.session_state.cleaned_df
            ticker = st.session_state.ticker_name or "Uploaded Stock"
            st.markdown(f"**Stock / Ticker:** `{ticker}`")
            st.markdown(f"**Observations:** `{len(df):,}`")
            st.markdown(
                f"**Range:** `{df['Date'].min().strftime('%Y-%m-%d')}` to `{df['Date'].max().strftime('%Y-%m-%d')}`"
            )
        else:
            st.caption("No dataset loaded yet. Go to **Upload Dataset** to begin.")

        if st.session_state.training_result is not None:
            tr = st.session_state.training_result
            st.markdown(
                f"**LSTM Status:** Trained ({tr.epochs_completed} epochs, best @ {tr.best_epoch})"
            )
        else:
            st.markdown("**LSTM Status:** Not Trained")

        st.markdown("---")
        st.button(
            "Reset Application",
            key="sidebar_reset_btn",
            width="stretch",
            help="Clear dataset and trained model state",
            on_click=reset_entire_application,
        )

        st.markdown("---")
        st.caption(
            "Academic Notice: All forecasts and metrics are generated experimentally from uploaded "
            "historical market data for MSc research demonstration and do not constitute financial advice."
        )
    return selected


def require_dataset_or_prompt() -> bool:
    if st.session_state.cleaned_df is None:
        st.info(
            "No historical stock dataset is currently loaded. Please open **Upload Dataset** from the sidebar "
            "and upload a valid CSV file containing `Date, Open, High, Low, Close, Adj Close, Volume`."
        )
        return False
    return True


def require_trained_model_or_prompt() -> bool:
    if not require_dataset_or_prompt():
        return False
    if st.session_state.training_result is None or st.session_state.predictions_df is None:
        st.warning(
            "No trained LSTM model is available yet for the current dataset. "
            "Please navigate to **LSTM Model Training** and click **Train LSTM Model**."
        )
        return False
    return True


def _get_split_counts_preview(df: pd.DataFrame) -> dict[str, int] | None:
    """Compute preview split counts cleanly even before model training."""
    try:
        prep = prepare_lstm_datasets(
            df,
            forecast_mode=st.session_state.forecast_mode,
            feature_preset=st.session_state.feature_preset,
            sequence_length=st.session_state.sequence_length,
            train_ratio=st.session_state.train_ratio,
            scaler_type=st.session_state.scaler_type,
        )
        return {
            "clean_rows": prep.total_clean_rows,
            "train_block": prep.train_block_rows,
            "train_sub": prep.train_sub_rows,
            "val_rows": prep.val_rows,
            "test_rows": prep.test_rows,
            "train_seq": int(len(prep.X_train)),
            "val_seq": int(len(prep.X_val)),
            "test_seq": int(len(prep.X_test)),
        }
    except ValueError:
        return None


# ---------------------------------------------------------------------------
# Section 1: Dashboard Overview
# ---------------------------------------------------------------------------

def render_overview_page() -> None:
    st.subheader("1. Dashboard Overview")

    if st.session_state.cleaned_df is None:
        st.markdown(
            """
            <div class="academic-card">
                <h4>Welcome to the Stock Forecasting Dashboard</h4>
                <p>
                    This application supports the MSc dissertation <strong>"Stock Price Prediction Using LSTM Networks
                    on Historical Market Data"</strong> (primary empirical case study: ServiceNow, ticker <code>NOW</code>).
                    It implements an end-to-end, leakage-free Long Short-Term Memory (LSTM) forecasting pipeline locally
                    using Python, TensorFlow/Keras, Scikit-learn, Plotly, and Matplotlib.
                </p>
                <p><strong>How to Start:</strong></p>
                <ol>
                    <li>Open <strong>Upload Dataset</strong> in the sidebar and upload a historical stock CSV file.</li>
                    <li>Inspect price history, volume, correlations, and technical indicators in <strong>Data Exploration</strong>.</li>
                    <li>Review chronological 80:20 preprocessing and train the LSTM network in <strong>LSTM Model Training</strong>.</li>
                    <li>Examine one-step-ahead forecasts, evaluation metrics, and diagnostics across <strong>Stock Price Prediction</strong> and <strong>Model Evaluation</strong>.</li>
                    <li>Export CSV reports, publication-ready PNG figures, and the trained Keras model in <strong>Download Results</strong>.</li>
                </ol>
            </div>
            """,
            unsafe_allow_html=True,
        )

        col1, col2 = st.columns([1.2, 1])
        with col1:
            st.markdown("#### Required CSV Dataset Schema")
            schema_df = pd.DataFrame(
                [
                    ("Date", "Trading date (YYYY-MM-DD)", "2024-01-02"),
                    ("Open", "Opening market price", "139.25"),
                    ("High", "Intraday high price", "141.10"),
                    ("Low", "Intraday low price", "137.80"),
                    ("Close", "Closing market price", "140.42"),
                    ("Adj Close", "Dividend/split-adjusted close", "140.42"),
                    ("Volume", "Daily traded share volume", "5412000"),
                ],
                columns=["Column Name", "Description", "Example Value"],
            )
            st.dataframe(schema_df, width="stretch", hide_index=True)

        with col2:
            st.markdown("#### Core Dissertation Methodology")
            st.markdown(
                "- **Primary Model:** LSTM (`64` units) → Dropout (`0.2`) → Dense (`32`, ReLU) → Output (`1`)\n"
                "- **Forecasting Formulation:** Stationary daily percentage return forecasting (`R(t)`) with one-step-ahead price reconstruction\n"
                "- **Lookback Window:** `60` consecutive trading days per input tensor\n"
                "- **Leakage Prevention:** Chronological `80:20` split; scalers fitted strictly on training subset\n"
                "- **Training Safeguards:** Adam (`lr=0.001`), MSE loss, `EarlyStopping(patience=10, restore_best_weights=True)`"
            )
        return

    # Dataset is loaded
    df = st.session_state.cleaned_df
    ticker = st.session_state.ticker_name or "Uploaded Stock"
    latest_close = float(df["Close"].iloc[-1])
    prev_close = float(df["Close"].iloc[-2]) if len(df) > 1 else latest_close
    last_day_delta_pct = ((latest_close - prev_close) / prev_close) * 100.0 if prev_close else 0.0

    split_info = (
        {
            "train_block": st.session_state.prepared_data.train_block_rows,
            "train_sub": st.session_state.prepared_data.train_sub_rows,
            "val_rows": st.session_state.prepared_data.val_rows,
            "test_rows": st.session_state.prepared_data.test_rows,
        }
        if st.session_state.prepared_data is not None
        else _get_split_counts_preview(df)
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Selected Stock / Ticker", ticker)
    c2.metric("Historical Observations", f"{len(df):,}")
    c3.metric(
        "Date Range",
        df["Date"].min().strftime("%Y-%m-%d"),
        delta=f"to {df['Date'].max().strftime('%Y-%m-%d')}",
        delta_color="off",
    )
    c4.metric("Latest Closing Price", f"${latest_close:,.2f}", delta=f"{last_day_delta_pct:+.2f}% (1d)")

    c5, c6, c7, c8 = st.columns(4)
    if split_info:
        c5.metric(
            "Training Observations (80%)",
            f"{split_info['train_block']:,}",
            help=f"Training subset: {split_info['train_sub']} | Validation subset: {split_info['val_rows']}",
        )
        c6.metric("Testing Observations (20%)", f"{split_info['test_rows']:,}")
    else:
        c5.metric("Training Observations (80%)", "Insufficient rows")
        c6.metric("Testing Observations (20%)", "Insufficient rows")

    if st.session_state.training_result is not None:
        tr = st.session_state.training_result
        c7.metric("LSTM Training Status", f"Trained ({tr.epochs_completed} ep)")
        ev = st.session_state.eval_results["lstm_metrics"]
        c8.metric("Test RMSE / MAPE", f"${ev['RMSE']:.2f} ({ev['MAPE']:.2f}%)")
    else:
        c7.metric("LSTM Training Status", "Not Trained")
        c8.metric("Evaluation Metrics", "Pending Training")

    if st.session_state.eval_results is not None:
        st.markdown("#### Test-Set Evaluation Summary")
        ev = st.session_state.eval_results["lstm_metrics"]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Mean Absolute Error (MAE)", f"${ev['MAE']:.4f}")
        m2.metric("Mean Squared Error (MSE)", f"{ev['MSE']:.4f}")
        m3.metric("Root Mean Squared Error (RMSE)", f"${ev['RMSE']:.4f}")
        m4.metric("Mean Abs. Percentage Error (MAPE)", f"{ev['MAPE']:.2f}%")

        st.plotly_chart(
            plot_actual_vs_predicted_plotly(st.session_state.predictions_df, ticker, show_naive=False),
            width="stretch",
            key="overview_actual_vs_pred_chart",
        )
    else:
        st.info("Model training has not run yet. Proceed to **LSTM Model Training** to train the network and generate evaluation metrics.")
        st.plotly_chart(
            plot_closing_price_plotly(df, ticker, show_ma=False),
            width="stretch",
            key="overview_close_price_chart",
        )

    st.caption(
        "Disclaimer: Results shown above are experimental academic outputs generated for MSc research demonstration and must not be used for live trading or financial advice."
    )


# ---------------------------------------------------------------------------
# Section 2: Upload Dataset
# ---------------------------------------------------------------------------

def render_upload_page() -> None:
    st.subheader("2. Upload & Validate Historical Market Dataset")
    st.markdown(
        "Upload a CSV file exported from Yahoo Finance or equivalent market data sources containing the 7 required columns: "
        "`Date`, `Open`, `High`, `Low`, `Close`, `Adj Close`, and `Volume`."
    )

    col_up, col_opt = st.columns([2, 1])
    with col_up:
        uploaded_file = st.file_uploader(
            "Choose a CSV file",
            type=["csv"],
            key=f"csv_uploader_{st.session_state.uploader_key}",
            help="Upload any chronological daily stock market CSV with Date, Open, High, Low, Close, Adj Close, and Volume.",
        )

    with col_opt:
        missing_strategy = st.selectbox(
            "Missing Value Handling",
            options=["drop", "ffill"],
            index=0 if st.session_state.missing_strategy == "drop" else 1,
            format_func=lambda x: (
                "Drop incomplete rows (Recommended)" if x == "drop" else "Chronological forward-fill (no future leakage)"
            ),
            help="Forward-fill uses only past observations before dropping any remaining leading missing rows.",
        )

    # Provide sample CSV format reference download without hardcoding any dataset into the app
    sample_format_path = ASSETS_DIR / "sample_csv_format.csv"
    if sample_format_path.exists():
        st.download_button(
            label="Download Sample CSV Format Template (15-row schema example)",
            data=sample_format_path.read_bytes(),
            file_name="sample_csv_format.csv",
            mime="text/csv",
            help="Inspect the exact CSV column layout expected by the dashboard.",
        )

    if uploaded_file is not None:
        raw_bytes = uploaded_file.getvalue()
        file_hash = hashlib.sha256(raw_bytes + missing_strategy.encode("utf-8")).hexdigest()

        if file_hash != st.session_state.dataset_hash:
            try:
                raw_df, report = validate_and_load_csv(raw_bytes, source_name=uploaded_file.name)
                cleaned_df, cleaning_info = handle_missing_values(raw_df, strategy=missing_strategy)
                indicator_df = compute_technical_indicators(cleaned_df)

                st.session_state.dataset_hash = file_hash
                st.session_state.missing_strategy = missing_strategy
                st.session_state.raw_df = raw_df
                st.session_state.cleaned_df = cleaned_df
                st.session_state.indicator_df = indicator_df
                st.session_state.validation_report = report
                st.session_state.cleaning_info = cleaning_info
                st.session_state.ticker_name = report["ticker_guess"]
                clear_model_outputs()
                st.success(f"Dataset `{uploaded_file.name}` validated and sorted chronologically.")
            except ValueError as exc:
                st.error(f"Dataset Validation Error: {exc}")
                return
            except Exception as exc:
                st.error(f"Unexpected error reading the uploaded CSV file: {exc}")
                return

    if st.session_state.cleaned_df is None:
        st.info("Awaiting CSV upload. Once uploaded, validation diagnostics and data previews will appear here.")
        return

    report = st.session_state.validation_report
    cleaning_info = st.session_state.cleaning_info
    cleaned_df = st.session_state.cleaned_df

    # Editable stock ticker / label
    ticker_col, reset_col = st.columns([2, 1])
    with ticker_col:
        custom_ticker = st.text_input(
            "Stock Name / Ticker Label",
            value=st.session_state.ticker_name or "NOW",
            help="Displayed on charts and used in exported filenames.",
        )
        if custom_ticker.strip():
            st.session_state.ticker_name = custom_ticker.strip()
    with reset_col:
        st.write("")
        st.write("")
        st.button(
            "Upload Another Dataset (Reset)",
            key="upload_reset_btn",
            width="stretch",
            on_click=reset_entire_application,
        )

    st.markdown("#### Dataset Validation Summary")
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Raw Rows Read", f"{report['raw_rows']:,}")
    k2.metric("Valid Chronological Rows", f"{cleaning_info['rows_after']:,}")
    k3.metric("Missing Cells Detected", f"{report['total_missing']:,}")
    k4.metric("Duplicate Dates Removed", f"{report['duplicates_removed']:,}")
    k5.metric("Invalid Dates Dropped", f"{report['invalid_dates']:,}")

    d1, d2 = st.columns(2)
    d1.info(f"**Earliest Date:** `{cleaned_df['Date'].min().strftime('%Y-%m-%d')}`")
    d2.info(f"**Latest Date:** `{cleaned_df['Date'].max().strftime('%Y-%m-%d')}`")

    if cleaning_info["rows_removed"] > 0 or cleaning_info["cells_imputed"] > 0:
        st.caption(
            f"Cleaning summary ({cleaning_info['strategy']}): "
            f"{cleaning_info['cells_imputed']} missing cell(s) imputed chronologically; "
            f"{cleaning_info['rows_removed']} incomplete/invalid row(s) removed."
        )

    tab_prev, tab_miss = st.tabs(["Dataset Preview (Sorted Chronologically)", "Missing Values & Schema Audit"])
    with tab_prev:
        p1, p2 = st.columns(2)
        with p1:
            st.markdown("**Earliest 10 Observations**")
            st.dataframe(cleaned_df.head(10), width="stretch", hide_index=True)
        with p2:
            st.markdown("**Most Recent 10 Observations**")
            st.dataframe(cleaned_df.tail(10), width="stretch", hide_index=True)

    with tab_miss:
        st.markdown("**Missing Values per Required Column (Pre-Cleaning Audit)**")
        st.dataframe(report["missing_by_column"], width="stretch", hide_index=True)
        st.markdown(
            f"- Exact duplicate rows detected in raw file: **{report['duplicate_rows']}**\n"
            f"- Duplicate Date records detected: **{report['duplicate_dates']}**\n"
            f"- Non-positive Close price rows detected: **{report['non_positive_close_count']}**"
        )
        if report["extra_columns"]:
            st.caption(f"Unused extra columns ignored during standardization: {', '.join(report['extra_columns'])}")


# ---------------------------------------------------------------------------
# Section 3: Data Exploration
# ---------------------------------------------------------------------------

def render_exploration_page() -> None:
    st.subheader("3. Exploratory Data Analysis & Technical Indicators")
    if not require_dataset_or_prompt():
        return

    cleaned_df = st.session_state.cleaned_df
    ind_df = st.session_state.indicator_df
    ticker = st.session_state.ticker_name or "Stock"
    report = st.session_state.validation_report

    # Optional visual date-window filter (exploration view only)
    min_d = cleaned_df["Date"].min().date()
    max_d = cleaned_df["Date"].max().date()
    col_f1, col_f2 = st.columns([2, 1])
    with col_f1:
        date_window = st.slider(
            "Filter Exploration Date Range",
            min_value=min_d,
            max_value=max_d,
            value=(min_d, max_d),
            format="YYYY-MM-DD",
        )
    with col_f2:
        overlay_ma = st.checkbox("Overlay MA20 & EMA20 on Closing Chart", value=True)

    mask = (ind_df["Date"].dt.date >= date_window[0]) & (ind_df["Date"].dt.date <= date_window[1])
    view_df = ind_df.loc[mask].copy()
    if view_df.empty:
        st.warning("No observations match the selected exploration date filter.")
        return

    tab_price, tab_ind, tab_stats = st.tabs(
        ["Price & Volume Trends", "Technical Indicators", "Descriptive Statistics & Correlations"]
    )

    with tab_price:
        st.plotly_chart(
            plot_closing_price_plotly(view_df, ticker, show_ma=overlay_ma),
            width="stretch",
            key="eda_price_close_chart",
        )

        ohlc_style = st.radio(
            "OHLC Chart Style",
            options=["Lines", "Candlestick"],
            horizontal=True,
        )
        st.plotly_chart(
            plot_ohlc_trends_plotly(view_df, ticker, chart_style=ohlc_style),
            width="stretch",
            key="eda_ohlc_trends_chart",
        )
        st.plotly_chart(
            plot_volume_plotly(view_df, ticker),
            width="stretch",
            key="eda_volume_chart",
        )

    with tab_ind:
        with st.expander("Technical Indicator Definitions & Academic Purpose", expanded=True):
            for name, desc in TECHNICAL_INDICATOR_INFO.items():
                st.markdown(f"- **{name}**: {desc}")

        st.plotly_chart(
            plot_closing_price_plotly(view_df, ticker, show_ma=True),
            width="stretch",
            key="eda_ind_ma_chart",
        )
        st.plotly_chart(
            plot_rsi_plotly(view_df, ticker),
            width="stretch",
            key="eda_ind_rsi_chart",
        )
        st.plotly_chart(
            plot_macd_plotly(view_df, ticker),
            width="stretch",
            key="eda_ind_macd_chart",
        )

    with tab_stats:
        st.markdown("#### Descriptive Statistics (Cleaned Market Data)")
        stats_df = get_descriptive_statistics(view_df)
        st.dataframe(
            stats_df.style.format(
                {
                    "Count": "{:,.0f}",
                    "Mean": "{:,.3f}",
                    "Std Dev": "{:,.3f}",
                    "Min": "{:,.3f}",
                    "25%": "{:,.3f}",
                    "Median (50%)": "{:,.3f}",
                    "75%": "{:,.3f}",
                    "Max": "{:,.3f}",
                    "Skewness": "{:,.3f}",
                }
            ),
            width="stretch",
            hide_index=True,
        )

        col_miss, col_corr = st.columns([1, 1.4])
        with col_miss:
            st.markdown("#### Missing-Value Audit Summary")
            st.dataframe(report["missing_by_column"], width="stretch", hide_index=True)
            st.caption(
                f"Note: Technical indicator warm-up introduces expected leading NaNs during initial 33 rows "
                f"(MA20: 19, RSI14: 14, MACD Signal: 33), which are cleanly trimmed during preprocessing."
            )
        with col_corr:
            st.markdown("#### Feature Correlation Heatmap")
            corr_cols = [
                "Open",
                "High",
                "Low",
                "Close",
                "Adj Close",
                "Volume",
                "MA20",
                "EMA20",
                "RSI_14",
                "MACD",
                "Daily_Return",
            ]
            st.plotly_chart(
                plot_correlation_heatmap_plotly(view_df.dropna(subset=corr_cols), corr_cols),
                width="stretch",
                key="eda_correlation_heatmap",
            )


# ---------------------------------------------------------------------------
# Section 4: LSTM Model Training
# ---------------------------------------------------------------------------

def render_training_page() -> None:
    st.subheader("4. Data Preprocessing & LSTM Model Training")
    if not require_dataset_or_prompt():
        return

    cleaned_df = st.session_state.cleaned_df
    ticker = st.session_state.ticker_name or "Stock"

    st.markdown("#### Step A: Preprocessing & Leakage-Free Sequence Pipeline")
    col_p1, col_p2, col_p3 = st.columns(3)
    with col_p1:
        forecast_mode = st.selectbox(
            "Forecasting Target Formulation",
            options=["return", "raw_close"],
            index=0 if st.session_state.forecast_mode == "return" else 1,
            format_func=lambda x: (
                "Daily Percentage Return (Recommended)"
                if x == "return"
                else "Raw Closing Price (Experimental Comparison)"
            ),
            help=(
                "Return-based forecasting predicts stationary daily percentage returns R(t) and reconstructs "
                "one-step-ahead price P_hat(t) = P(t-1)*(1 + R_hat(t)/100), avoiding price non-stationarity."
            ),
        )
    with col_p2:
        feature_preset = st.selectbox(
            "Input Feature Representation",
            options=["stationary", "standard"],
            index=0 if st.session_state.feature_preset == "stationary" else 1,
            format_func=lambda x: (
                "Stationary Return & Technical Ratios"
                if x == "stationary"
                else "Raw OHLCV + Technical Indicators"
            ),
            help=(
                "Stationary ratios express price relative to MA20/EMA20/MACD% so features remain bounded across "
                "multi-year growth regimes."
            ),
        )
    with col_p3:
        scaler_type = st.selectbox(
            "Feature & Target Scaler",
            options=["StandardScaler", "MinMaxScaler"],
            index=0 if st.session_state.scaler_type == "StandardScaler" else 1,
            help="Fitted strictly on the training subset ONLY, then applied to validation and test splits.",
        )

    sequence_length = int(
        st.number_input(
            "Lookback Window (Trading Days)",
            min_value=10,
            max_value=120,
            value=int(st.session_state.sequence_length),
            step=5,
            help="Dissertation default is 60 trading days.",
        )
    )

    st.session_state.forecast_mode = forecast_mode
    st.session_state.feature_preset = feature_preset
    st.session_state.scaler_type = scaler_type
    st.session_state.sequence_length = sequence_length

    try:
        prepared = prepare_lstm_datasets(
            cleaned_ohlcv_df=cleaned_df,
            forecast_mode=forecast_mode,
            feature_preset=feature_preset,
            sequence_length=sequence_length,
            train_ratio=st.session_state.train_ratio,
            scaler_type=scaler_type,
        )
    except ValueError as exc:
        st.error(f"Preprocessing Error: {exc}")
        return

    # Display exact preprocessing & chronological split counts
    s1, s2, s3, s4, s5 = st.columns(5)
    s1.metric("Warm-Up Rows Removed", f"{prepared.warmup_rows_removed}")
    s2.metric("Clean Observations", f"{prepared.total_clean_rows:,}")
    s3.metric(
        "Training Block (80%)",
        f"{prepared.train_block_rows:,}",
        help=f"Training subset: {prepared.train_sub_rows} | Validation subset: {prepared.val_rows}",
    )
    s4.metric("Testing Observations (20%)", f"{prepared.test_rows:,}")
    s5.metric("Sequences (Train / Val / Test)", f"{len(prepared.X_train)} / {len(prepared.X_val)} / {len(prepared.X_test)}")

    with st.expander("View Chronological 80:20 Split & Selected Features", expanded=False):
        st.markdown(
            f"- **Selected Features ({len(prepared.feature_columns)}):** `{'`, `'.join(prepared.feature_columns)}`\n"
            f"- **Target Variable:** `{prepared.target_column}`\n"
            f"- **Leakage Safeguards:** Chronological order preserved (zero shuffling prior to split); "
            f"`{scaler_type}` fitted strictly on the first {prepared.train_sub_rows} training-subset rows "
            f"and applied identically to the {prepared.val_rows} validation and {prepared.test_rows} testing observations."
        )
        st.plotly_chart(
            plot_train_val_test_split_plotly(
                prepared.clean_feature_df,
                prepared.train_sub_rows,
                prepared.val_rows,
                ticker,
            ),
            width="stretch",
            key="train_split_chart",
        )

    st.markdown("#### Step B: LSTM Architecture & Hyperparameters")
    with st.expander("Configure LSTM Hyperparameters (Dissertation Defaults Pre-Loaded)", expanded=False):
        h1, h2, h3, h4 = st.columns(4)
        lstm_units = int(h1.number_input("LSTM Units", min_value=16, max_value=256, value=int(st.session_state.lstm_units), step=16))
        dropout_rate = float(h2.number_input("Dropout Rate", min_value=0.0, max_value=0.6, value=float(st.session_state.dropout_rate), step=0.05))
        dense_units = int(h3.number_input("Dense Units (ReLU)", min_value=8, max_value=128, value=int(st.session_state.dense_units), step=8))
        batch_size = int(h4.selectbox("Batch Size", options=[16, 32, 64], index=[16, 32, 64].index(int(st.session_state.batch_size))))

        h5, h6, h7, h8 = st.columns(4)
        learning_rate = float(
            h5.number_input("Adam Learning Rate", min_value=0.0001, max_value=0.01, value=float(st.session_state.learning_rate), step=0.0005, format="%.4f")
        )
        max_epochs = int(h6.number_input("Max Epochs", min_value=10, max_value=200, value=int(st.session_state.max_epochs), step=10))
        patience = int(h7.number_input("EarlyStopping Patience", min_value=3, max_value=30, value=int(st.session_state.patience), step=1))
        h8.write("")
        if h8.button("Restore Dissertation Defaults", width="stretch"):
            st.session_state.lstm_units = 64
            st.session_state.dropout_rate = 0.2
            st.session_state.dense_units = 32
            st.session_state.learning_rate = 0.001
            st.session_state.max_epochs = 100
            st.session_state.patience = 10
            st.session_state.batch_size = 32
            st.session_state.sequence_length = 60
            st.rerun()

        st.session_state.lstm_units = lstm_units
        st.session_state.dropout_rate = dropout_rate
        st.session_state.dense_units = dense_units
        st.session_state.learning_rate = learning_rate
        st.session_state.max_epochs = max_epochs
        st.session_state.patience = patience
        st.session_state.batch_size = batch_size

    st.info(
        f"**Active LSTM Architecture:** Input `({prepared.sequence_length}, {len(prepared.feature_columns)})` → "
        f"`LSTM({st.session_state.lstm_units})` → `Dropout({st.session_state.dropout_rate})` → "
        f"`Dense({st.session_state.dense_units}, relu)` → `Dense(1)` | "
        f"Optimizer: `Adam(lr={st.session_state.learning_rate})` | Loss: `MSE` | "
        f"EarlyStopping: `patience={st.session_state.patience}, restore_best_weights=True`"
    )

    current_hash = compute_training_config_hash()
    already_trained_same = (
        st.session_state.training_result is not None
        and st.session_state.trained_config_hash == current_hash
    )

    force_retrain = False
    if already_trained_same:
        st.success(
            "A trained LSTM model already exists for the current dataset and settings. "
            "Redundant retraining is skipped automatically unless you enable Force Retrain."
        )
        force_retrain = st.checkbox("Force Retrain with identical settings", value=False)
    elif st.session_state.training_result is not None:
        st.warning(
            "Preprocessing or model hyperparameters have changed since the previous training run. "
            "Click **Train LSTM Model** to retrain with the updated settings."
        )

    btn_col, _ = st.columns([1, 2])
    train_clicked = btn_col.button("Train LSTM Model", type="primary", width="stretch")

    if train_clicked:
        if already_trained_same and not force_retrain:
            st.info("Using cached LSTM model matching current dataset and configuration.")
        else:
            cfg = LSTMConfig(
                lstm_units=int(st.session_state.lstm_units),
                dropout_rate=float(st.session_state.dropout_rate),
                dense_units=int(st.session_state.dense_units),
                learning_rate=float(st.session_state.learning_rate),
                max_epochs=int(st.session_state.max_epochs),
                early_stopping_patience=int(st.session_state.patience),
                batch_size=int(st.session_state.batch_size),
                sequence_length=int(prepared.sequence_length),
            )
            progress_bar = st.progress(0, text="Initializing TensorFlow/Keras and preparing LSTM training...")
            status_text = st.empty()

            def _on_epoch(epoch: int, total: int, logs: dict[str, float]) -> None:
                pct = min(100, int((epoch / max(1, total)) * 100))
                tr_l = logs.get("loss", float("nan"))
                va_l = logs.get("val_loss", float("nan"))
                progress_bar.progress(
                    pct,
                    text=f"Training Epoch {epoch}/{total} — Train Loss: {tr_l:.5f} | Val Loss: {va_l:.5f}",
                )
                status_text.caption(f"Completed epoch {epoch} of up to {total} (EarlyStopping patience: {cfg.early_stopping_patience})")

            try:
                with st.spinner("Training LSTM neural network on uploaded market sequences..."):
                    tr_res = train_lstm_model(
                        prepared.X_train,
                        prepared.y_train,
                        prepared.X_val,
                        prepared.y_val,
                        config=cfg,
                        progress_callback=_on_epoch,
                    )
                    y_test_pred_scaled = predict_with_lstm(tr_res.model, prepared.X_test)
                    predictions_df = reconstruct_prices(
                        y_pred_scaled=y_test_pred_scaled,
                        meta_df=prepared.test_meta,
                        target_scaler=prepared.target_scaler,
                        forecast_mode=prepared.forecast_mode,
                    )
                    eval_results = evaluate_predictions(predictions_df)
                    future_df = generate_experimental_future_forecast(
                        cleaned_ohlcv_df=cleaned_df,
                        prepared=prepared,
                        model=tr_res.model,
                        horizon_days=int(st.session_state.future_horizon),
                    )
                    keras_bytes = export_keras_model_bytes(tr_res.model)

                progress_bar.progress(100, text="Training complete — best validation weights restored.")
                st.session_state.prepared_data = prepared
                st.session_state.training_result = tr_res
                st.session_state.trained_config_hash = current_hash
                st.session_state.predictions_df = predictions_df
                st.session_state.eval_results = eval_results
                st.session_state.future_forecast_df = future_df
                st.session_state.model_keras_bytes = keras_bytes
                st.success(
                    f"LSTM training finished in {tr_res.epochs_completed} epoch(s). "
                    f"Best weights restored from Epoch {tr_res.best_epoch} (Val Loss: {tr_res.best_val_loss:.6f})."
                )
            except Exception as exc:
                progress_bar.empty()
                st.error(f"LSTM Training Failed: {exc}")
                return

    if st.session_state.training_result is not None:
        tr = st.session_state.training_result
        st.markdown("#### Step C: Training Diagnostics & Model Summary")
        t1, t2, t3, t4 = st.columns(4)
        t1.metric("Epochs Completed", f"{tr.epochs_completed} / {tr.config.max_epochs}")
        t2.metric("Best Epoch Restored", f"Epoch {tr.best_epoch}")
        t3.metric("Best Validation Loss (MSE)", f"{tr.best_val_loss:.6f}")
        t4.metric("Total Model Parameters", f"{tr.total_params:,}")

        st.plotly_chart(
            plot_training_loss_plotly(tr.history_df, tr.best_epoch),
            width="stretch",
            key="train_loss_curve_chart",
        )

        col_arch, col_raw = st.columns([1.2, 1])
        with col_arch:
            st.markdown("**Model Architecture & Parameter Breakdown**")
            st.dataframe(tr.architecture_df, width="stretch", hide_index=True)
            st.caption(
                f"Trainable parameters: {tr.trainable_params:,} | Non-trainable parameters: {tr.non_trainable_params:,}"
            )
        with col_raw:
            st.markdown("**Keras `model.summary()` Output**")
            st.code(tr.summary_text, language="text")


# ---------------------------------------------------------------------------
# Section 5: Stock Price Prediction
# ---------------------------------------------------------------------------

def render_prediction_page() -> None:
    st.subheader("5. Stock Price Prediction & Horizon Projection")
    if not require_trained_model_or_prompt():
        return

    prepared = st.session_state.prepared_data
    predictions_df = st.session_state.predictions_df
    ticker = st.session_state.ticker_name or "Stock"
    cleaned_df = st.session_state.cleaned_df
    model = st.session_state.training_result.model

    if prepared.forecast_mode == "return":
        st.info(
            "**Active Forecasting Method — Return-Based One-Step-Ahead Forecasting (Primary):** "
            "The LSTM predicts daily percentage return `R_hat(t)` from the preceding 60 trading days, and converts it via "
            "`Predicted Price(t) = Actual Previous Price(t-1) × (1 + Predicted Return(t) / 100)`."
        )
    else:
        st.warning(
            "**Active Forecasting Method — Raw Closing-Price Forecasting (Experimental Comparison):** "
            "The LSTM predicts closing price levels directly. Note that raw price models can suffer from scale drift "
            "when test prices exceed the historical training price range."
        )

    show_naive = st.checkbox("Overlay Naïve Persistence Baseline (P_t-1) for comparison", value=False)
    st.plotly_chart(
        plot_actual_vs_predicted_plotly(predictions_df, ticker, show_naive=show_naive),
        width="stretch",
        key="pred_actual_vs_predicted_chart",
    )
    st.plotly_chart(
        plot_prediction_error_plotly(predictions_df, ticker),
        width="stretch",
        key="pred_error_chart",
    )

    st.markdown("#### Actual vs LSTM Predicted Closing Prices (Test Set)")
    display_df = predictions_df[
        [
            "Date",
            "Previous_Close",
            "Actual_Close",
            "Predicted_Close",
            "Actual_Return_Pct",
            "Predicted_Return_Pct",
            "Residual",
            "Abs_Error",
            "Abs_Pct_Error",
        ]
    ].copy()
    display_df["Date"] = pd.to_datetime(display_df["Date"]).dt.strftime("%Y-%m-%d")
    st.dataframe(
        display_df.style.format(
            {
                "Previous_Close": "${:,.2f}",
                "Actual_Close": "${:,.2f}",
                "Predicted_Close": "${:,.2f}",
                "Actual_Return_Pct": "{:+.2f}%",
                "Predicted_Return_Pct": "{:+.2f}%",
                "Residual": "{:+.2f}",
                "Abs_Error": "${:,.2f}",
                "Abs_Pct_Error": "{:.2f}%",
            }
        ),
        width="stretch",
        hide_index=True,
    )

    st.markdown("---")
    st.markdown("#### Experimental Multi-Step Future Forecast Horizon")
    st.warning(
        "Important Academic Notice: Step 1 (`t+1`) represents a true out-of-sample forecast using actual historical prices. "
        "Horizons `> 1` day recursively feed projected prices and assumed median volume forward; therefore, multi-day projections "
        "are **experimental estimates only**, not actual observations, and are excluded from test-set evaluation metrics."
    )

    horizon = st.slider(
        "Select Experimental Forecast Horizon (Trading Days Ahead)",
        min_value=1,
        max_value=14,
        value=int(st.session_state.future_horizon),
    )
    if horizon != st.session_state.future_horizon or st.session_state.future_forecast_df is None:
        st.session_state.future_horizon = horizon
        try:
            st.session_state.future_forecast_df = generate_experimental_future_forecast(
                cleaned_ohlcv_df=cleaned_df,
                prepared=prepared,
                model=model,
                horizon_days=horizon,
            )
        except Exception as exc:
            st.error(f"Could not generate future forecast: {exc}")
            return

    future_df = st.session_state.future_forecast_df
    st.plotly_chart(
        plot_future_forecast_plotly(cleaned_df, future_df, ticker),
        width="stretch",
        key="pred_future_horizon_chart",
    )

    f_disp = future_df.copy()
    f_disp["Date"] = pd.to_datetime(f_disp["Date"]).dt.strftime("%Y-%m-%d")
    st.dataframe(
        f_disp.style.format(
            {
                "Base_Previous_Close": "${:,.2f}",
                "Projected_Return_Pct": "{:+.3f}%",
                "Projected_Close": "${:,.2f}",
            }
        ),
        width="stretch",
        hide_index=True,
    )


# ---------------------------------------------------------------------------
# Section 6: Model Evaluation
# ---------------------------------------------------------------------------

def render_evaluation_page() -> None:
    st.subheader("6. LSTM Model Evaluation & Residual Analysis")
    if not require_trained_model_or_prompt():
        return

    ev = st.session_state.eval_results
    lstm_m = ev["lstm_metrics"]
    naive_m = ev["naive_metrics"]
    predictions_df = st.session_state.predictions_df
    ticker = st.session_state.ticker_name or "Stock"

    st.markdown("#### Primary Price Forecasting Accuracy Metrics (Held-Out Test Set)")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Mean Absolute Error (MAE)", f"${lstm_m['MAE']:.4f}")
    m2.metric("Mean Squared Error (MSE)", f"{lstm_m['MSE']:.4f}")
    m3.metric("Root Mean Squared Error (RMSE)", f"${lstm_m['RMSE']:.4f}")
    m4.metric("Mean Abs. Percentage Error (MAPE)", f"{lstm_m['MAPE']:.2f}%")

    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Return MAE (% pts)", f"{ev['return_mae']:.3f}%")
    d2.metric("Return RMSE (% pts)", f"{ev['return_rmse']:.3f}%")
    d3.metric("Directional Sign Accuracy", f"{ev['directional_accuracy']:.2f}%")
    d4.metric("Test Samples Evaluated", f"{len(predictions_df):,}")

    st.markdown("#### Supporting Benchmark Comparison (LSTM vs Naïve Persistence Baseline)")
    comp_df = ev["comparison_df"].copy()
    st.dataframe(
        comp_df.style.format(
            {
                "MAE": "${:,.4f}",
                "MSE": "{:,.4f}",
                "RMSE": "${:,.4f}",
                "MAPE (%)": "{:.3f}%",
                "Return MAE (% pts)": "{:.3f}%",
                "Return RMSE (% pts)": "{:.3f}%",
                "Directional Accuracy (%)": lambda v: "N/A" if pd.isna(v) else f"{v:.2f}%",
            }
        ),
        width="stretch",
        hide_index=True,
    )

    rmse_diff = lstm_m["RMSE"] - naive_m["RMSE"]
    if rmse_diff < 0:
        st.caption(
            f"Empirical Observation: On this test split, the LSTM achieved a lower RMSE (${lstm_m['RMSE']:.4f}) than the "
            f"naïve persistence baseline (${naive_m['RMSE']:.4f}, Δ = {rmse_diff:+.4f}). Results may vary across market regimes."
        )
    else:
        st.caption(
            f"Empirical Observation: On this test split, the LSTM RMSE (${lstm_m['RMSE']:.4f}) is higher than or close to the "
            f"naïve persistence baseline (${naive_m['RMSE']:.4f}, Δ = {rmse_diff:+.4f}). Consistent with the Efficient Market Hypothesis, "
            f"out-of-sample daily stock returns exhibit high stochastic noise and closely track random-walk dynamics."
        )

    st.plotly_chart(
        plot_actual_vs_predicted_plotly(predictions_df, ticker, show_naive=True),
        width="stretch",
        key="eval_actual_vs_predicted_chart",
    )

    col_r1, col_r2 = st.columns(2)
    with col_r1:
        st.plotly_chart(
            plot_residual_distribution_plotly(predictions_df, ticker),
            width="stretch",
            key="eval_residual_dist_chart",
        )
    with col_r2:
        st.plotly_chart(
            plot_residuals_over_time_plotly(predictions_df, ticker),
            width="stretch",
            key="eval_residuals_time_chart",
        )

    st.markdown("#### Prediction Error & Residual Summary")
    res_df = ev["residual_summary_df"].copy()
    st.dataframe(
        res_df.style.format({"Value": "{:,.4f}"}),
        width="stretch",
        hide_index=True,
    )


# ---------------------------------------------------------------------------
# Section 7: Download Results
# ---------------------------------------------------------------------------

def render_downloads_page() -> None:
    st.subheader("7. Download Datasets, Charts, Metrics & Trained Model")
    if not require_dataset_or_prompt():
        return

    ticker = safe_ticker_slug()
    cleaned_df = st.session_state.cleaned_df
    indicator_df = st.session_state.indicator_df

    st.markdown("#### Dataset & Indicator Downloads")
    col_d1, col_d2 = st.columns(2)
    with col_d1:
        cleaned_csv = cleaned_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download Cleaned Market Dataset (CSV)",
            data=cleaned_csv,
            file_name=f"{ticker}_cleaned_dataset.csv",
            mime="text/csv",
            width="stretch",
        )
    with col_d2:
        ind_png = render_technical_indicators_png(indicator_df.dropna(), ticker)
        st.download_button(
            label="Download Price & Technical Indicators Chart (PNG)",
            data=ind_png,
            file_name=f"{ticker}_technical_indicators.png",
            mime="image/png",
            width="stretch",
        )

    if st.session_state.training_result is None or st.session_state.predictions_df is None:
        st.info("Train the LSTM model in **LSTM Model Training** to unlock prediction CSVs, loss/residual PNG charts, evaluation metrics, and `.keras` model exports.")
        return

    predictions_df = st.session_state.predictions_df
    tr = st.session_state.training_result
    ev = st.session_state.eval_results
    prepared = st.session_state.prepared_data

    metrics_export_df = build_metrics_export_df(
        eval_results=ev,
        ticker=ticker,
        forecast_mode=prepared.forecast_mode,
        sequence_length=prepared.sequence_length,
        epochs_completed=tr.epochs_completed,
        best_epoch=tr.best_epoch,
        train_samples=len(prepared.X_train),
        val_samples=len(prepared.X_val),
        test_samples=len(prepared.X_test),
    )

    pred_csv_bytes = predictions_df.to_csv(index=False).encode("utf-8")
    metrics_csv_bytes = metrics_export_df.to_csv(index=False).encode("utf-8")
    pred_png_bytes = render_actual_vs_predicted_png(
        predictions_df, ticker, ev["lstm_metrics"], prepared.forecast_mode
    )
    loss_png_bytes = render_training_loss_png(tr.history_df, tr.best_epoch, ticker)
    resid_png_bytes = render_residual_analysis_png(predictions_df, ticker)
    keras_bytes = st.session_state.model_keras_bytes

    st.markdown("#### Model Outputs, Charts & Keras Model")
    r1c1, r1c2 = st.columns(2)
    r1c1.download_button(
        label="Download Actual & Predicted Prices (CSV)",
        data=pred_csv_bytes,
        file_name=f"{ticker}_lstm_predictions.csv",
        mime="text/csv",
        width="stretch",
    )
    r1c2.download_button(
        label="Download Evaluation Metrics Report (CSV)",
        data=metrics_csv_bytes,
        file_name=f"{ticker}_evaluation_metrics.csv",
        mime="text/csv",
        width="stretch",
    )

    r2c1, r2c2, r2c3 = st.columns(3)
    r2c1.download_button(
        label="Download Actual vs Predicted Chart (PNG)",
        data=pred_png_bytes,
        file_name=f"{ticker}_actual_vs_predicted.png",
        mime="image/png",
        width="stretch",
    )
    r2c2.download_button(
        label="Download Training Loss Curve (PNG)",
        data=loss_png_bytes,
        file_name=f"{ticker}_training_loss.png",
        mime="image/png",
        width="stretch",
    )
    r2c3.download_button(
        label="Download Residual Analysis Chart (PNG)",
        data=resid_png_bytes,
        file_name=f"{ticker}_residual_analysis.png",
        mime="image/png",
        width="stretch",
    )

    if keras_bytes:
        st.download_button(
            label="Download Trained LSTM Model (.keras)",
            data=keras_bytes,
            file_name=f"{ticker}_lstm_model.keras",
            mime="application/octet-stream",
            width="stretch",
        )

    st.markdown("---")
    if st.button("Save All Artifacts Locally to `outputs/` Directory", width="content"):
        try:
            target_dir = OUTPUTS_DIR / ticker
            target_dir.mkdir(parents=True, exist_ok=True)
            (target_dir / f"{ticker}_cleaned_dataset.csv").write_bytes(cleaned_csv)
            (target_dir / f"{ticker}_lstm_predictions.csv").write_bytes(pred_csv_bytes)
            (target_dir / f"{ticker}_evaluation_metrics.csv").write_bytes(metrics_csv_bytes)
            (target_dir / f"{ticker}_actual_vs_predicted.png").write_bytes(pred_png_bytes)
            (target_dir / f"{ticker}_training_loss.png").write_bytes(loss_png_bytes)
            (target_dir / f"{ticker}_residual_analysis.png").write_bytes(resid_png_bytes)
            (target_dir / f"{ticker}_technical_indicators.png").write_bytes(ind_png)
            if keras_bytes:
                (target_dir / f"{ticker}_lstm_model.keras").write_bytes(keras_bytes)
            st.success(f"All generated CSVs, PNG figures, and model files saved to `{target_dir}`.")
        except Exception as exc:
            st.error(f"Could not save artifacts to `outputs/`: {exc}")


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------

def main() -> None:
    configure_page()
    inject_custom_css()
    init_session_state()

    selected_page = render_sidebar()
    render_header()

    page_handlers = {
        "Dashboard Overview": render_overview_page,
        "Upload Dataset": render_upload_page,
        "Data Exploration": render_exploration_page,
        "LSTM Model Training": render_training_page,
        "Stock Price Prediction": render_prediction_page,
        "Model Evaluation": render_evaluation_page,
        "Download Results": render_downloads_page,
    }
    handler = page_handlers.get(selected_page, render_overview_page)
    handler()


if __name__ == "__main__":
    main()
