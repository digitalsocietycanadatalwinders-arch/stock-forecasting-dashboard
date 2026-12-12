"""Comprehensive unit and integration tests for the Stock Forecasting Dashboard pipeline."""

from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.lstm_model import (
    LSTMConfig,
    build_lstm_model,
    export_keras_model_bytes,
    extract_model_architecture,
    predict_with_lstm,
    train_lstm_model,
)
from utils.data_processing import (
    REQUIRED_COLUMNS,
    get_descriptive_statistics,
    handle_missing_values,
    validate_and_load_csv,
)
from utils.evaluation import (
    build_metrics_export_df,
    compute_regression_metrics,
    evaluate_predictions,
)
from utils.feature_engineering import (
    calculate_wilder_rsi,
    compute_technical_indicators,
    generate_experimental_future_forecast,
    prepare_lstm_datasets,
    reconstruct_prices,
    remove_warmup_rows,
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
    plot_training_loss_plotly,
    plot_volume_plotly,
    render_actual_vs_predicted_png,
    render_residual_analysis_png,
    render_technical_indicators_png,
    render_training_loss_png,
)


def _make_synthetic_ohlcv(n_rows: int = 260, seed: int = 123) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2023-01-02", periods=n_rows)
    returns = rng.normal(loc=0.0008, scale=0.015, size=n_rows)
    close = 100.0 * np.cumprod(1.0 + returns)
    open_p = close * (1.0 + rng.normal(0.0, 0.004, size=n_rows))
    high = np.maximum(open_p, close) * (1.0 + np.abs(rng.normal(0.005, 0.004, size=n_rows)))
    low = np.minimum(open_p, close) * (1.0 - np.abs(rng.normal(0.005, 0.004, size=n_rows)))
    volume = rng.integers(1_000_000, 8_000_000, size=n_rows)
    return pd.DataFrame(
        {
            "Date": dates.strftime("%Y-%m-%d"),
            "Open": np.round(open_p, 4),
            "High": np.round(high, 4),
            "Low": np.round(low, 4),
            "Close": np.round(close, 4),
            "Adj Close": np.round(close, 4),
            "Volume": volume,
        }
    )


def test_csv_validation_rejects_empty_and_missing_columns() -> None:
    with pytest.raises(ValueError, match="empty"):
        validate_and_load_csv(b"   ", source_name="empty.csv")

    bad_csv = b"Date,Open,Close\n2024-01-02,100,101\n"
    with pytest.raises(ValueError, match="Missing required column"):
        validate_and_load_csv(bad_csv, source_name="bad.csv")


def test_csv_validation_sorts_chronologically_and_deduplicates() -> None:
    df = _make_synthetic_ohlcv(40)
    # Shuffle rows, duplicate a date, and add a missing cell + comma formatting
    shuffled = df.sample(frac=1.0, random_state=7).copy()
    shuffled = pd.concat([shuffled, df.iloc[[5]]], ignore_index=True)
    shuffled["Close"] = shuffled["Close"].astype(str)
    shuffled.loc[0, "Close"] = f"${shuffled.loc[0, 'Close']}"
    csv_bytes = shuffled.to_csv(index=False).encode("utf-8")

    loaded, report = validate_and_load_csv(io.BytesIO(csv_bytes), source_name="NOW_historical.csv")
    assert list(loaded.columns) == REQUIRED_COLUMNS
    assert report["ticker_guess"] == "NOW"
    assert report["duplicates_removed"] == 1
    assert loaded["Date"].is_monotonic_increasing
    assert len(loaded) == 40

    cleaned, info = handle_missing_values(loaded, strategy="drop")
    assert len(cleaned) == 40
    assert info["rows_removed"] == 0
    stats = get_descriptive_statistics(cleaned)
    assert len(stats) == 6


def test_wilder_rsi_and_indicators_warmup() -> None:
    # Textbook sequence to validate Wilder's 14-period smoothing
    prices = pd.Series(
        [
            44.34, 44.09, 44.15, 43.61, 44.33, 44.83, 45.10, 45.42,
            45.84, 46.08, 45.89, 46.03, 45.61, 46.28, 46.28, 46.00,
        ]
    )
    rsi = calculate_wilder_rsi(prices, period=14)
    assert rsi.iloc[:14].isna().all()
    assert np.isclose(rsi.iloc[14], 70.46, atol=0.15)
    assert 0.0 <= rsi.iloc[15] <= 100.0

    df = _make_synthetic_ohlcv(100)
    loaded, _ = validate_and_load_csv(df.to_csv(index=False).encode("utf-8"), source_name="TEST.csv")
    cleaned, _ = handle_missing_values(loaded, strategy="drop")
    ind_df = compute_technical_indicators(cleaned)
    clean_ind, warmup_removed = remove_warmup_rows(ind_df)
    assert warmup_removed == 33
    assert len(clean_ind) == 67
    assert not clean_ind.isna().any().any()


def test_leakage_free_split_and_return_reconstruction() -> None:
    df = _make_synthetic_ohlcv(260)
    loaded, _ = validate_and_load_csv(df.to_csv(index=False).encode("utf-8"), source_name="TEST.csv")
    cleaned, _ = handle_missing_values(loaded, strategy="drop")

    # Inject extreme values in final 20% test portion to verify scaler ignores test data
    cleaned_shifted = cleaned.copy()
    cleaned_shifted.loc[210:, "Close"] = cleaned_shifted.loc[210:, "Close"] * 5.0
    cleaned_shifted.loc[210:, "High"] = cleaned_shifted.loc[210:, "High"] * 5.0
    cleaned_shifted.loc[210:, "Low"] = cleaned_shifted.loc[210:, "Low"] * 5.0
    cleaned_shifted.loc[210:, "Open"] = cleaned_shifted.loc[210:, "Open"] * 5.0

    prep = prepare_lstm_datasets(
        cleaned_shifted,
        forecast_mode="return",
        feature_preset="stationary",
        sequence_length=60,
        train_ratio=0.80,
        scaler_type="StandardScaler",
    )

    assert prep.test_rows == prep.total_clean_rows - prep.train_block_rows
    assert prep.train_sub_rows + prep.val_rows == prep.train_block_rows
    # Confirm scaler mean matches training subset ONLY
    expected_train_target_mean = float(prep.clean_feature_df.iloc[: prep.train_sub_rows]["Daily_Return"].mean())
    assert np.isclose(prep.target_scaler.mean_[0], expected_train_target_mean, atol=1e-6)
    # Confirm test sequence dates strictly follow training/val dates
    assert prep.test_meta["Date"].min() > prep.val_meta["Date"].max()
    assert prep.val_meta["Date"].min() > prep.train_meta["Date"].max()

    # Exact return -> price formula verification
    fake_pred_returns = np.full(len(prep.test_meta), 1.5)  # +1.5% predicted return
    scaled_fake = prep.target_scaler.transform(fake_pred_returns.reshape(-1, 1)).ravel()
    reconstructed = reconstruct_prices(scaled_fake, prep.test_meta, prep.target_scaler, forecast_mode="return")
    expected_prices = prep.test_meta["Prev_Close"].to_numpy() * 1.015
    assert np.allclose(reconstructed["Predicted_Close"].to_numpy(), expected_prices, rtol=1e-6)


def test_insufficient_rows_raises_clear_error() -> None:
    df = _make_synthetic_ohlcv(90)
    loaded, _ = validate_and_load_csv(df.to_csv(index=False).encode("utf-8"), source_name="SHORT.csv")
    cleaned, _ = handle_missing_values(loaded, strategy="drop")
    with pytest.raises(ValueError, match="Insufficient historical observations"):
        prepare_lstm_datasets(cleaned, sequence_length=60)


def test_end_to_end_lstm_training_evaluation_and_exports() -> None:
    sample_path = PROJECT_ROOT / "assets" / "sample_NOW_historical.csv"
    assert sample_path.exists()

    loaded, report = validate_and_load_csv(sample_path)
    assert report["ticker_guess"] == "NOW"
    cleaned, _ = handle_missing_values(loaded, strategy="drop")

    prep = prepare_lstm_datasets(
        cleaned,
        forecast_mode="return",
        feature_preset="stationary",
        sequence_length=60,
        train_ratio=0.80,
        scaler_type="StandardScaler",
    )

    cfg = LSTMConfig(
        lstm_units=64,
        dropout_rate=0.2,
        dense_units=32,
        learning_rate=0.001,
        max_epochs=3,
        early_stopping_patience=2,
        batch_size=32,
        sequence_length=60,
    )
    model_preview = build_lstm_model(60, len(prep.feature_columns), cfg)
    arch_df, _, total_params, _, _ = extract_model_architecture(model_preview)
    assert len(arch_df) == 4
    assert total_params > 0

    progress_calls = []
    tr_res = train_lstm_model(
        prep.X_train,
        prep.y_train,
        prep.X_val,
        prep.y_val,
        config=cfg,
        progress_callback=lambda ep, mx, logs: progress_calls.append(ep),
    )
    assert len(progress_calls) == tr_res.epochs_completed
    assert 1 <= tr_res.best_epoch <= tr_res.epochs_completed

    y_hat_scaled = predict_with_lstm(tr_res.model, prep.X_test)
    pred_df = reconstruct_prices(y_hat_scaled, prep.test_meta, prep.target_scaler, prep.forecast_mode)
    ev = evaluate_predictions(pred_df)

    for metric_name in ("MAE", "MSE", "RMSE", "MAPE"):
        assert np.isfinite(ev["lstm_metrics"][metric_name])
        assert ev["lstm_metrics"][metric_name] >= 0.0

    manual_check = compute_regression_metrics(
        pred_df["Actual_Close"].to_numpy(), pred_df["Predicted_Close"].to_numpy()
    )
    assert np.isclose(manual_check["RMSE"], ev["lstm_metrics"]["RMSE"])

    future_df = generate_experimental_future_forecast(cleaned, prep, tr_res.model, horizon_days=5)
    assert len(future_df) == 5
    assert future_df["Projection_Type"].iloc[0] == "One-Step-Ahead Out-of-Sample"
    assert future_df["Projection_Type"].iloc[1] == "Experimental Recursive Projection"

    metrics_csv = build_metrics_export_df(
        ev,
        ticker="NOW",
        forecast_mode=prep.forecast_mode,
        sequence_length=60,
        epochs_completed=tr_res.epochs_completed,
        best_epoch=tr_res.best_epoch,
        train_samples=len(prep.X_train),
        val_samples=len(prep.X_val),
        test_samples=len(prep.X_test),
    )
    assert len(metrics_csv) == 2

    keras_bytes = export_keras_model_bytes(tr_res.model)
    assert len(keras_bytes) > 1000

    # Verify PNG exports return valid PNG header bytes
    png_header = b"\x89PNG\r\n\x1a\n"
    assert render_actual_vs_predicted_png(pred_df, "NOW", ev["lstm_metrics"], "return").startswith(png_header)
    assert render_training_loss_png(tr_res.history_df, tr_res.best_epoch, "NOW").startswith(png_header)
    assert render_residual_analysis_png(pred_df, "NOW").startswith(png_header)
    assert render_technical_indicators_png(prep.clean_feature_df, "NOW").startswith(png_header)

    # Verify Plotly figures build cleanly
    assert len(plot_closing_price_plotly(prep.clean_feature_df, "NOW", show_ma=True).data) == 3
    assert len(plot_ohlc_trends_plotly(prep.clean_feature_df, "NOW", "Lines").data) == 4
    assert len(plot_ohlc_trends_plotly(prep.clean_feature_df, "NOW", "Candlestick").data) == 1
    assert len(plot_volume_plotly(prep.clean_feature_df, "NOW").data) == 1
    assert len(plot_correlation_heatmap_plotly(prep.clean_feature_df, ["Open", "Close", "RSI_14"]).data) == 1
    assert len(plot_rsi_plotly(prep.clean_feature_df, "NOW").data) == 1
    assert len(plot_macd_plotly(prep.clean_feature_df, "NOW").data) == 3
    assert len(plot_training_loss_plotly(tr_res.history_df, tr_res.best_epoch).data) == 2
    assert len(plot_actual_vs_predicted_plotly(pred_df, "NOW", show_naive=True).data) == 3
    assert len(plot_prediction_error_plotly(pred_df, "NOW").data) == 2
    assert len(plot_future_forecast_plotly(cleaned, future_df, "NOW").data) == 2
    assert len(plot_residual_distribution_plotly(pred_df, "NOW").data) == 1
    assert len(plot_residuals_over_time_plotly(pred_df, "NOW").data) == 1


def test_streamlit_app_smoke_navigation_and_reset() -> None:
    from streamlit.testing.v1 import AppTest

    app_path = PROJECT_ROOT / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=60)
    at.run()
    assert not at.exception

    for page in [
        "Upload Dataset",
        "Data Exploration",
        "LSTM Model Training",
        "Stock Price Prediction",
        "Model Evaluation",
        "Download Results",
        "Dashboard Overview",
    ]:
        at.sidebar.radio[0].set_value(page).run()
        assert not at.exception

