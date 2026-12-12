"""Technical indicator calculation, warm-up handling, and leakage-free LSTM sequence preparation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler

TECHNICAL_INDICATOR_INFO: dict[str, str] = {
    "MA20": (
        "20-Day Simple Moving Average (MA20): Unweighted mean of the past 20 closing prices. "
        "Smooths short-term noise to highlight medium-term price trend direction."
    ),
    "EMA20": (
        "20-Day Exponential Moving Average (EMA20): Weighted moving average giving greater emphasis "
        "to recent closing prices, reacting faster to recent trend shifts than MA20."
    ),
    "RSI_14": (
        "14-Day Relative Strength Index (RSI, Wilder's Smoothing): Momentum oscillator scaled 0–100 "
        "measuring the speed and magnitude of recent price gains vs losses (typically >70 overbought, <30 oversold)."
    ),
    "MACD": (
        "Moving Average Convergence Divergence (MACD): Difference between the 12-day EMA and 26-day EMA, "
        "capturing trend momentum and shifts in bullish/bearish strength."
    ),
    "MACD_Signal": (
        "MACD Signal Line: 9-day EMA of the MACD line. Crossovers between MACD and the Signal Line "
        "indicate momentum acceleration or deceleration."
    ),
    "Daily_Return": (
        "Daily Percentage Return: Percentage change in closing price from day t-1 to day t, "
        "making the target series substantially more stationary than raw price levels."
    ),
}

STATIONARY_FEATURES: list[str] = [
    "Daily_Return",
    "RSI_14",
    "MACD_Pct",
    "MACD_Signal_Pct",
    "MA20_Diff_Pct",
    "EMA20_Diff_Pct",
    "HL_Range_Pct",
    "Volume_Log",
]

STANDARD_INDICATOR_FEATURES: list[str] = [
    "Close",
    "Open",
    "High",
    "Low",
    "Volume",
    "MA20",
    "EMA20",
    "RSI_14",
    "MACD",
    "MACD_Signal",
    "Daily_Return",
]


@dataclass
class PreparedLSTMData:
    """Container holding leakage-free chronologically split LSTM arrays and metadata."""

    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    train_meta: pd.DataFrame
    val_meta: pd.DataFrame
    test_meta: pd.DataFrame
    feature_scaler: Any
    target_scaler: Any
    feature_columns: list[str]
    target_column: str
    forecast_mode: str
    scaler_type: str
    sequence_length: int
    train_ratio: float
    val_ratio_within_train: float
    total_clean_rows: int
    warmup_rows_removed: int
    train_block_rows: int
    train_sub_rows: int
    val_rows: int
    test_rows: int
    clean_feature_df: pd.DataFrame


def calculate_wilder_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Calculate the 14-period Relative Strength Index using Wilder's smoothing method.

    Wilder's smoothing initializes AvgGain and AvgLoss with a simple average of the first
    `period` price differences and updates subsequent steps via:
        Avg_t = (Avg_{t-1} * (period - 1) + Current_t) / period
    """
    close_arr = close.to_numpy(dtype=float)
    n = len(close_arr)
    rsi = np.full(n, np.nan, dtype=float)
    if n <= period:
        return pd.Series(rsi, index=close.index, name=f"RSI_{period}")

    deltas = np.diff(close_arr, prepend=np.nan)
    gains = np.where(deltas > 0.0, deltas, 0.0)
    losses = np.where(deltas < 0.0, -deltas, 0.0)

    avg_gain = float(np.mean(gains[1 : period + 1]))
    avg_loss = float(np.mean(losses[1 : period + 1]))

    def _rsi_from_avgs(ag: float, al: float) -> float:
        if al == 0.0 and ag == 0.0:
            return 50.0
        if al == 0.0:
            return 100.0
        rs = ag / al
        return 100.0 - (100.0 / (1.0 + rs))

    rsi[period] = _rsi_from_avgs(avg_gain, avg_loss)
    for i in range(period + 1, n):
        avg_gain = (avg_gain * (period - 1) + gains[i]) / period
        avg_loss = (avg_loss * (period - 1) + losses[i]) / period
        rsi[i] = _rsi_from_avgs(avg_gain, avg_loss)

    return pd.Series(rsi, index=close.index, name=f"RSI_{period}")


def compute_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Compute technical indicators and daily percentage returns chronologically.

    Indicators calculated:
        - MA20: 20-day Simple Moving Average
        - EMA20: 20-day Exponential Moving Average (min_periods=20)
        - RSI_14: 14-day Wilder's Relative Strength Index
        - MACD: EMA(12) - EMA(26) (min_periods=12, 26)
        - MACD_Signal: 9-day EMA of MACD (min_periods=9)
        - MACD_Hist: MACD - MACD_Signal
        - Prev_Close & Daily_Return: ((Close_t - Close_{t-1}) / Close_{t-1}) * 100
        - Relative stationary ratios (MA20_Diff_Pct, EMA20_Diff_Pct, MACD_Pct, etc.)
    """
    feat = df.sort_values("Date", ascending=True, kind="mergesort").copy().reset_index(drop=True)
    close = feat["Close"].astype(float)

    feat["Prev_Close"] = close.shift(1)
    feat["Daily_Return"] = ((close - feat["Prev_Close"]) / feat["Prev_Close"]) * 100.0

    feat["MA20"] = close.rolling(window=20, min_periods=20).mean()
    feat["EMA20"] = close.ewm(span=20, adjust=False, min_periods=20).mean()
    feat["RSI_14"] = calculate_wilder_rsi(close, period=14)

    ema12 = close.ewm(span=12, adjust=False, min_periods=12).mean()
    ema26 = close.ewm(span=26, adjust=False, min_periods=26).mean()
    feat["MACD"] = ema12 - ema26
    feat["MACD_Signal"] = feat["MACD"].ewm(span=9, adjust=False, min_periods=9).mean()
    feat["MACD_Hist"] = feat["MACD"] - feat["MACD_Signal"]

    # Stationary percentage-normalized descriptors useful for return-based LSTM modeling
    feat["MA20_Diff_Pct"] = ((close - feat["MA20"]) / feat["MA20"]) * 100.0
    feat["EMA20_Diff_Pct"] = ((close - feat["EMA20"]) / feat["EMA20"]) * 100.0
    feat["MACD_Pct"] = (feat["MACD"] / close) * 100.0
    feat["MACD_Signal_Pct"] = (feat["MACD_Signal"] / close) * 100.0
    feat["HL_Range_Pct"] = ((feat["High"].astype(float) - feat["Low"].astype(float)) / close) * 100.0
    feat["Volume_Log"] = np.log1p(feat["Volume"].astype(float).clip(lower=0.0))

    return feat


def remove_warmup_rows(df_with_indicators: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Remove initial rows affected by technical indicator warm-up periods."""
    rows_before = int(len(df_with_indicators))
    clean = df_with_indicators.dropna().reset_index(drop=True)
    warmup_removed = rows_before - int(len(clean))
    return clean, warmup_removed


def _make_scaler(scaler_type: str):
    if scaler_type == "MinMaxScaler":
        return MinMaxScaler(feature_range=(0, 1))
    if scaler_type == "StandardScaler":
        return StandardScaler()
    raise ValueError(f"Unsupported scaler type: '{scaler_type}'. Choose 'StandardScaler' or 'MinMaxScaler'.")


def _build_sequences_for_range(
    scaled_features: np.ndarray,
    scaled_target: np.ndarray,
    df: pd.DataFrame,
    start_idx: int,
    end_idx: int,
    sequence_length: int,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Build causal sliding windows [t - sequence_length, t) -> target[t] for indices in [start_idx, end_idx)."""
    x_list: list[np.ndarray] = []
    y_list: list[float] = []
    meta_indices: list[int] = []

    for t in range(start_idx, end_idx):
        x_list.append(scaled_features[t - sequence_length : t])
        y_list.append(scaled_target[t])
        meta_indices.append(t)

    if not x_list:
        num_features = scaled_features.shape[1]
        return (
            np.empty((0, sequence_length, num_features), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
            df.iloc[0:0][["Date", "Close", "Prev_Close", "Daily_Return"]].copy(),
        )

    X = np.asarray(x_list, dtype=np.float32)
    y = np.asarray(y_list, dtype=np.float32)
    meta = df.iloc[meta_indices][["Date", "Close", "Prev_Close", "Daily_Return"]].copy().reset_index(drop=True)
    return X, y, meta


def prepare_lstm_datasets(
    cleaned_ohlcv_df: pd.DataFrame,
    forecast_mode: str = "return",
    feature_preset: str = "stationary",
    custom_features: list[str] | None = None,
    sequence_length: int = 60,
    train_ratio: float = 0.80,
    val_ratio_within_train: float = 0.15,
    scaler_type: str = "StandardScaler",
) -> PreparedLSTMData:
    """Run indicator calculation, warm-up trimming, chronological 80:20 split,
    leakage-free scaling (fit on training subset only), and 60-day sequence creation.
    """
    if forecast_mode not in {"return", "raw_close"}:
        raise ValueError("forecast_mode must be 'return' or 'raw_close'.")

    if sequence_length < 5:
        raise ValueError("Sequence lookback length must be at least 5 trading days.")

    df_ind = compute_technical_indicators(cleaned_ohlcv_df)
    clean_df, warmup_removed = remove_warmup_rows(df_ind)
    total_rows = int(len(clean_df))

    if custom_features:
        feature_columns = list(custom_features)
    elif feature_preset == "stationary":
        feature_columns = list(STATIONARY_FEATURES)
    elif feature_preset == "standard":
        feature_columns = list(STANDARD_INDICATOR_FEATURES)
    else:
        raise ValueError(f"Unknown feature_preset: '{feature_preset}'.")

    missing_feats = [c for c in feature_columns if c not in clean_df.columns]
    if missing_feats:
        raise ValueError(f"Selected feature(s) missing from feature table: {missing_feats}")

    target_column = "Daily_Return" if forecast_mode == "return" else "Close"

    # Chronological 80:20 split
    split_idx = int(np.floor(total_rows * train_ratio))
    val_rows = max(1, int(np.floor(split_idx * val_ratio_within_train)))
    train_end_idx = split_idx - val_rows
    test_rows = total_rows - split_idx

    min_train_sub = sequence_length + 10
    min_test_rows = 5
    if train_end_idx < min_train_sub or val_rows < 5 or test_rows < min_test_rows:
        min_total_clean = int(np.ceil(min_train_sub / (train_ratio * (1.0 - val_ratio_within_train))))
        min_raw_approx = min_total_clean + warmup_removed
        raise ValueError(
            f"Insufficient historical observations for a {sequence_length}-day lookback window and 80:20 split. "
            f"After removing {warmup_removed} indicator warm-up rows, {total_rows} clean rows remain "
            f"(Training subset: {train_end_idx}, Validation: {val_rows}, Testing: {test_rows}). "
            f"At least {min_train_sub} training-subset rows, 5 validation rows, and {min_test_rows} testing rows "
            f"are required (~{min_raw_approx}+ raw daily rows). Please upload a longer dataset or reduce the lookback window."
        )

    # Fit scalers STRICTLY on the training subset (0 .. train_end_idx - 1)
    feature_scaler = _make_scaler(scaler_type)
    target_scaler = _make_scaler(scaler_type)

    train_features_raw = clean_df.iloc[:train_end_idx][feature_columns].to_numpy(dtype=float)
    train_target_raw = clean_df.iloc[:train_end_idx][[target_column]].to_numpy(dtype=float)

    feature_scaler.fit(train_features_raw)
    target_scaler.fit(train_target_raw)

    # Transform entire chronological sequence using training-fitted scalers
    scaled_features = feature_scaler.transform(clean_df[feature_columns].to_numpy(dtype=float))
    scaled_target = target_scaler.transform(clean_df[[target_column]].to_numpy(dtype=float)).ravel()

    # Build causal sequences for train, validation, and test without boundary leakage
    X_train, y_train, train_meta = _build_sequences_for_range(
        scaled_features, scaled_target, clean_df, sequence_length, train_end_idx, sequence_length
    )
    X_val, y_val, val_meta = _build_sequences_for_range(
        scaled_features, scaled_target, clean_df, train_end_idx, split_idx, sequence_length
    )
    X_test, y_test, test_meta = _build_sequences_for_range(
        scaled_features, scaled_target, clean_df, split_idx, total_rows, sequence_length
    )

    if np.isnan(X_train).any() or np.isnan(X_val).any() or np.isnan(X_test).any():
        raise ValueError("NaN values detected in generated LSTM sequence tensors after scaling.")

    return PreparedLSTMData(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        train_meta=train_meta,
        val_meta=val_meta,
        test_meta=test_meta,
        feature_scaler=feature_scaler,
        target_scaler=target_scaler,
        feature_columns=feature_columns,
        target_column=target_column,
        forecast_mode=forecast_mode,
        scaler_type=scaler_type,
        sequence_length=sequence_length,
        train_ratio=train_ratio,
        val_ratio_within_train=val_ratio_within_train,
        total_clean_rows=total_rows,
        warmup_rows_removed=warmup_removed,
        train_block_rows=split_idx,
        train_sub_rows=train_end_idx,
        val_rows=val_rows,
        test_rows=test_rows,
        clean_feature_df=clean_df,
    )


def reconstruct_prices(
    y_pred_scaled: np.ndarray,
    meta_df: pd.DataFrame,
    target_scaler: Any,
    forecast_mode: str,
) -> pd.DataFrame:
    """Convert scaled LSTM predictions back into daily percentage returns and stock prices.

    In return-based mode:
        Predicted Price(t) = Actual Previous Price(t-1) * (1 + Predicted Return(t) / 100)
    """
    pred_unscaled = target_scaler.inverse_transform(np.asarray(y_pred_scaled).reshape(-1, 1)).ravel()
    result = meta_df.copy().reset_index(drop=True)
    result = result.rename(
        columns={
            "Close": "Actual_Close",
            "Prev_Close": "Previous_Close",
            "Daily_Return": "Actual_Return_Pct",
        }
    )

    if forecast_mode == "return":
        result["Predicted_Return_Pct"] = pred_unscaled
        result["Predicted_Close"] = result["Previous_Close"] * (1.0 + result["Predicted_Return_Pct"] / 100.0)
    else:
        result["Predicted_Close"] = pred_unscaled
        result["Predicted_Return_Pct"] = (
            (result["Predicted_Close"] - result["Previous_Close"]) / result["Previous_Close"]
        ) * 100.0

    result["Naive_Predicted_Close"] = result["Previous_Close"]
    result["Residual"] = result["Actual_Close"] - result["Predicted_Close"]
    result["Abs_Error"] = np.abs(result["Residual"])
    result["Pct_Error"] = (result["Residual"] / result["Actual_Close"]) * 100.0
    result["Abs_Pct_Error"] = np.abs(result["Pct_Error"])
    return result


def generate_experimental_future_forecast(
    cleaned_ohlcv_df: pd.DataFrame,
    prepared: PreparedLSTMData,
    model: Any,
    horizon_days: int = 5,
) -> pd.DataFrame:
    """Generate an experimental recursive multi-step future forecast beyond the dataset's final date.

    Note: Multi-day predictions use prior model predictions recursively and must never be
    interpreted as actual market observations or included in out-of-sample test metrics.
    """
    if horizon_days < 1:
        raise ValueError("Forecast horizon must be at least 1 trading day.")

    history = cleaned_ohlcv_df.sort_values("Date", ascending=True, kind="mergesort").copy().reset_index(drop=True)
    last_date = pd.to_datetime(history["Date"].iloc[-1])
    future_dates = pd.bdate_range(start=last_date + pd.Timedelta(days=1), periods=horizon_days)
    recent_median_vol = float(history["Volume"].tail(20).median())
    if not np.isfinite(recent_median_vol) or recent_median_vol < 0:
        recent_median_vol = 0.0

    forecasts: list[dict[str, Any]] = []
    # Keep last ~150 rows so indicators (EMA26 + 9 signal + 60 window) stay consistent and fast
    buffer_df = history.tail(max(150, prepared.sequence_length + 50)).copy().reset_index(drop=True)

    for step_idx, next_date in enumerate(future_dates, start=1):
        feat_df = compute_technical_indicators(buffer_df)
        clean_buf, _ = remove_warmup_rows(feat_df)
        if len(clean_buf) < prepared.sequence_length:
            raise ValueError("Insufficient history to generate recursive future forecast window.")

        last_window_raw = clean_buf.tail(prepared.sequence_length)[prepared.feature_columns].to_numpy(dtype=float)
        last_window_scaled = prepared.feature_scaler.transform(last_window_raw)
        X_next = np.expand_dims(last_window_scaled, axis=0).astype(np.float32)

        y_hat_scaled = np.asarray(model(X_next, training=False), dtype=float).ravel()
        y_hat_unscaled = float(
            prepared.target_scaler.inverse_transform(y_hat_scaled.reshape(-1, 1)).ravel()[0]
        )

        prev_close = float(buffer_df["Close"].iloc[-1])
        if prepared.forecast_mode == "return":
            pred_return = y_hat_unscaled
            pred_close = prev_close * (1.0 + pred_return / 100.0)
        else:
            pred_close = y_hat_unscaled
            pred_return = ((pred_close - prev_close) / prev_close) * 100.0

        pred_close = max(0.01, pred_close)
        forecasts.append(
            {
                "Date": next_date,
                "Horizon_Step": step_idx,
                "Base_Previous_Close": prev_close,
                "Projected_Return_Pct": pred_return,
                "Projected_Close": pred_close,
                "Projection_Type": (
                    "One-Step-Ahead Out-of-Sample"
                    if step_idx == 1
                    else "Experimental Recursive Projection"
                ),
            }
        )

        new_row = pd.DataFrame(
            [
                {
                    "Date": next_date,
                    "Open": pred_close,
                    "High": pred_close,
                    "Low": pred_close,
                    "Close": pred_close,
                    "Adj Close": pred_close,
                    "Volume": recent_median_vol,
                }
            ]
        )
        buffer_df = pd.concat([buffer_df, new_row], ignore_index=True)

    return pd.DataFrame(forecasts)
