"""Forecasting evaluation metrics, residual diagnostics, and baseline comparisons."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Calculate MAE, MSE, RMSE, and MAPE for a forecast series."""
    y_t = np.asarray(y_true, dtype=float).ravel()
    y_p = np.asarray(y_pred, dtype=float).ravel()
    if len(y_t) == 0 or len(y_t) != len(y_p):
        raise ValueError("y_true and y_pred must be non-empty arrays of identical length.")

    mae = float(mean_absolute_error(y_t, y_p))
    mse = float(mean_squared_error(y_t, y_p))
    rmse = float(np.sqrt(mse))

    nonzero_mask = np.abs(y_t) > 1e-12
    if np.any(nonzero_mask):
        mape = float(np.mean(np.abs((y_t[nonzero_mask] - y_p[nonzero_mask]) / y_t[nonzero_mask])) * 100.0)
    else:
        mape = float("nan")

    return {
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "MAPE": mape,
    }


def compute_directional_accuracy(actual_returns: np.ndarray, predicted_returns: np.ndarray) -> float:
    """Compute directional sign accuracy (%) between actual and predicted daily returns."""
    a = np.asarray(actual_returns, dtype=float).ravel()
    p = np.asarray(predicted_returns, dtype=float).ravel()
    if len(a) == 0:
        return float("nan")
    actual_dir = np.sign(a)
    pred_dir = np.sign(p)
    return float(np.mean(actual_dir == pred_dir) * 100.0)


def compute_residual_summary(predictions_df: pd.DataFrame) -> pd.DataFrame:
    """Compute residual error distribution diagnostics on test predictions."""
    residuals = predictions_df["Residual"].to_numpy(dtype=float)
    abs_err = predictions_df["Abs_Error"].to_numpy(dtype=float)
    abs_pct = predictions_df["Abs_Pct_Error"].to_numpy(dtype=float)

    rows = [
        ("Mean Error (Bias)", float(np.mean(residuals))),
        ("Median Error", float(np.median(residuals))),
        ("Residual Std Dev", float(np.std(residuals, ddof=1)) if len(residuals) > 1 else 0.0),
        ("Min Residual (Worst Overprediction)", float(np.min(residuals))),
        ("Max Residual (Worst Underprediction)", float(np.max(residuals))),
        ("Median Absolute Error (MedAE)", float(np.median(abs_err))),
        ("95th Percentile Absolute Error", float(np.percentile(abs_err, 95))),
        ("Max Absolute Percentage Error (%)", float(np.max(abs_pct))),
    ]
    return pd.DataFrame(rows, columns=["Diagnostic Metric", "Value"])


def evaluate_predictions(predictions_df: pd.DataFrame) -> dict[str, Any]:
    """Compute full LSTM price metrics, return metrics, naïve baseline metrics, and residual summary."""
    actual = predictions_df["Actual_Close"].to_numpy(dtype=float)
    pred = predictions_df["Predicted_Close"].to_numpy(dtype=float)
    naive = predictions_df["Naive_Predicted_Close"].to_numpy(dtype=float)

    lstm_price_metrics = compute_regression_metrics(actual, pred)
    naive_price_metrics = compute_regression_metrics(actual, naive)

    actual_ret = predictions_df["Actual_Return_Pct"].to_numpy(dtype=float)
    pred_ret = predictions_df["Predicted_Return_Pct"].to_numpy(dtype=float)

    return_mae = float(mean_absolute_error(actual_ret, pred_ret))
    return_rmse = float(np.sqrt(mean_squared_error(actual_ret, pred_ret)))
    dir_acc = compute_directional_accuracy(actual_ret, pred_ret)

    # Naive baseline predicts 0% return (price unchanged from t-1)
    naive_ret = np.zeros_like(actual_ret)
    naive_return_mae = float(mean_absolute_error(actual_ret, naive_ret))
    naive_return_rmse = float(np.sqrt(mean_squared_error(actual_ret, naive_ret)))

    comparison_df = pd.DataFrame(
        [
            {
                "Model": "LSTM Network (Primary)",
                "MAE": lstm_price_metrics["MAE"],
                "MSE": lstm_price_metrics["MSE"],
                "RMSE": lstm_price_metrics["RMSE"],
                "MAPE (%)": lstm_price_metrics["MAPE"],
                "Return MAE (% pts)": return_mae,
                "Return RMSE (% pts)": return_rmse,
                "Directional Accuracy (%)": dir_acc,
            },
            {
                "Model": "Naïve Persistence Baseline (P_t-1)",
                "MAE": naive_price_metrics["MAE"],
                "MSE": naive_price_metrics["MSE"],
                "RMSE": naive_price_metrics["RMSE"],
                "MAPE (%)": naive_price_metrics["MAPE"],
                "Return MAE (% pts)": naive_return_mae,
                "Return RMSE (% pts)": naive_return_rmse,
                "Directional Accuracy (%)": np.nan,
            },
        ]
    )

    residual_summary_df = compute_residual_summary(predictions_df)

    return {
        "lstm_metrics": lstm_price_metrics,
        "naive_metrics": naive_price_metrics,
        "return_mae": return_mae,
        "return_rmse": return_rmse,
        "directional_accuracy": dir_acc,
        "comparison_df": comparison_df,
        "residual_summary_df": residual_summary_df,
    }


def build_metrics_export_df(
    eval_results: dict[str, Any],
    ticker: str,
    forecast_mode: str,
    sequence_length: int,
    epochs_completed: int,
    best_epoch: int,
    train_samples: int,
    val_samples: int,
    test_samples: int,
) -> pd.DataFrame:
    """Create a structured CSV-ready evaluation metrics report including metadata."""
    export_df = eval_results["comparison_df"].copy()
    export_df.insert(0, "Ticker", ticker)
    export_df["Forecast_Mode"] = forecast_mode
    export_df["Lookback_Days"] = sequence_length
    export_df["Epochs_Completed"] = epochs_completed
    export_df["Best_Epoch"] = best_epoch
    export_df["Train_Sequences"] = train_samples
    export_df["Validation_Sequences"] = val_samples
    export_df["Test_Sequences"] = test_samples
    return export_df
