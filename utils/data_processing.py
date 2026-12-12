"""Dataset loading, schema validation, cleaning, and summary utilities."""

from __future__ import annotations

import io
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REQUIRED_COLUMNS: list[str] = [
    "Date",
    "Open",
    "High",
    "Low",
    "Close",
    "Adj Close",
    "Volume",
]

NUMERIC_COLUMNS: list[str] = [
    "Open",
    "High",
    "Low",
    "Close",
    "Adj Close",
    "Volume",
]


def infer_ticker_from_filename(filename: str | None) -> str:
    """Infer a concise stock ticker or dataset label from an uploaded filename."""
    if not filename:
        return "Uploaded Stock"
    stem = Path(filename).stem
    # Strip common descriptive suffixes like _historical, _data, _stock, etc.
    cleaned = re.sub(
        r"[_-]?(historical|history|stock|data|prices|dataset|format|sample)$",
        "",
        stem,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(r"^(sample|dataset|stock)[_-]?", "", cleaned, flags=re.IGNORECASE)
    cleaned = cleaned.strip(" _-")
    if not cleaned:
        return stem.upper()
    if len(cleaned) <= 8 and cleaned.isalnum():
        return cleaned.upper()
    return cleaned.replace("_", " ").strip()


def _read_csv_with_fallback(raw_bytes: bytes) -> pd.DataFrame:
    """Decode raw CSV bytes trying common encodings and return a DataFrame."""
    if not raw_bytes or not raw_bytes.strip():
        raise ValueError(
            "The uploaded CSV file is empty. Please upload a valid CSV file containing stock market data."
        )

    last_error: Exception | None = None
    for encoding in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            text_stream = io.BytesIO(raw_bytes)
            df = pd.read_csv(text_stream, encoding=encoding)
            return df
        except UnicodeDecodeError as exc:
            last_error = exc
        except pd.errors.EmptyDataError as exc:
            raise ValueError(
                "The uploaded file contains no parseable CSV rows or headers."
            ) from exc
        except pd.errors.ParserError as exc:
            raise ValueError(
                f"Unable to parse the CSV file cleanly ({exc}). Please ensure it is a standard comma-separated CSV."
            ) from exc

    raise ValueError(
        f"Could not decode the uploaded CSV file with standard text encodings ({last_error})."
    )


def _parse_dates_column(series: pd.Series) -> pd.Series:
    """Parse date strings (including optional timezone offsets) into naive midnight/datetime64."""
    parsed = pd.to_datetime(series, errors="coerce")
    # Handle mixed or timezone-aware strings that remain object dtype
    if parsed.dtype == "object" or getattr(parsed.dt, "tz", None) is not None:
        parsed = pd.to_datetime(series, errors="coerce", utc=True)
        if getattr(parsed.dt, "tz", None) is not None:
            parsed = parsed.dt.tz_localize(None)
    return parsed


def _clean_numeric_series(series: pd.Series) -> pd.Series:
    """Coerce currency/comma-formatted strings or numeric columns into float64."""
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce").astype(float)
    cleaned = (
        series.astype(str)
        .str.strip()
        .str.replace(",", "", regex=False)
        .str.replace("$", "", regex=False)
        .replace({"": np.nan, "nan": np.nan, "None": np.nan, "N/A": np.nan, "null": np.nan})
    )
    return pd.to_numeric(cleaned, errors="coerce").astype(float)


def validate_and_load_csv(
    source: Any,
    source_name: str | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load and validate an uploaded stock market CSV file.

    Args:
        source: Streamlit UploadedFile, file path (str/Path), bytes, or binary stream.
        source_name: Optional filename used to infer ticker name.

    Returns:
        Tuple of (chronologically sorted DataFrame with standardized columns, validation report dict).

    Raises:
        ValueError: With a clear, user-friendly explanation if validation fails.
    """
    filename = source_name
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise ValueError(f"Dataset file not found: {path}")
        filename = filename or path.name
        raw_bytes = path.read_bytes()
    elif isinstance(source, (bytes, bytearray)):
        raw_bytes = bytes(source)
    else:
        filename = filename or getattr(source, "name", None)
        if hasattr(source, "seek"):
            source.seek(0)
        raw_bytes = source.read()
        if isinstance(raw_bytes, str):
            raw_bytes = raw_bytes.encode("utf-8")

    raw_df = _read_csv_with_fallback(raw_bytes)
    if raw_df.empty or len(raw_df.columns) == 0:
        raise ValueError(
            "The uploaded CSV has headers or structure without any data rows."
        )

    # Normalize column headers by stripping surrounding whitespace
    raw_df.columns = [str(col).strip() for col in raw_df.columns]
    extra_columns = [c for c in raw_df.columns if c not in REQUIRED_COLUMNS]
    missing_columns = [c for c in REQUIRED_COLUMNS if c not in raw_df.columns]

    if missing_columns:
        raise ValueError(
            "Missing required column(s): "
            + ", ".join(missing_columns)
            + f". Required columns are: {', '.join(REQUIRED_COLUMNS)}. "
            + f"Found columns: {', '.join(raw_df.columns.tolist())}."
        )

    df = raw_df[REQUIRED_COLUMNS].copy()
    raw_row_count = int(len(df))

    # Detect exact duplicate rows prior to date deduplication
    duplicate_rows_count = int(df.duplicated().sum())

    # Parse Date and numeric columns
    df["Date"] = _parse_dates_column(df["Date"])
    invalid_date_count = int(df["Date"].isna().sum())
    if invalid_date_count == raw_row_count:
        raise ValueError(
            "All values in the 'Date' column failed to parse as valid dates. "
            "Please ensure dates follow a standard format such as YYYY-MM-DD."
        )

    for col in NUMERIC_COLUMNS:
        df[col] = _clean_numeric_series(df[col])

    # Check if any required price column is entirely non-numeric/missing
    for col in ["Open", "High", "Low", "Close", "Adj Close"]:
        if df[col].notna().sum() == 0:
            raise ValueError(
                f"Column '{col}' contains no valid numeric values. "
                "Please verify the uploaded CSV contains numeric market prices."
            )

    # Missing value summary across required columns (before cleaning)
    missing_counts = df.isna().sum()
    missing_summary_df = pd.DataFrame(
        {
            "Column": missing_counts.index,
            "Missing Count": missing_counts.values.astype(int),
            "Missing (%)": np.round((missing_counts.values / raw_row_count) * 100.0, 2),
        }
    )
    total_missing_values = int(missing_counts.sum())

    # Drop invalid dates, sort chronologically, and track duplicate dates
    df_valid_dates = df.dropna(subset=["Date"]).copy()
    duplicate_dates_count = int(df_valid_dates["Date"].duplicated().sum())

    df_sorted = df_valid_dates.sort_values("Date", ascending=True, kind="mergesort")
    if duplicate_dates_count > 0:
        df_sorted = df_sorted.drop_duplicates(subset=["Date"], keep="last")
    df_sorted = df_sorted.reset_index(drop=True)

    if df_sorted.empty:
        raise ValueError(
            "No valid chronological records remain after removing invalid dates."
        )

    non_positive_close_count = int((df_sorted["Close"] <= 0).sum())
    non_positive_volume_count = int((df_sorted["Volume"] < 0).sum())

    report: dict[str, Any] = {
        "filename": filename or "uploaded_dataset.csv",
        "ticker_guess": infer_ticker_from_filename(filename),
        "raw_rows": raw_row_count,
        "valid_rows": int(len(df_sorted)),
        "invalid_dates": invalid_date_count,
        "duplicate_rows": duplicate_rows_count,
        "duplicate_dates": duplicate_dates_count,
        "duplicates_removed": duplicate_dates_count,
        "total_missing": total_missing_values,
        "missing_by_column": missing_summary_df,
        "extra_columns": extra_columns,
        "earliest_date": df_sorted["Date"].min(),
        "latest_date": df_sorted["Date"].max(),
        "non_positive_close_count": non_positive_close_count,
        "non_positive_volume_count": non_positive_volume_count,
    }

    return df_sorted, report


def handle_missing_values(
    df: pd.DataFrame,
    strategy: str = "drop",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Handle missing and invalid numeric OHLCV values chronologically without future leakage.

    Args:
        df: Chronologically sorted DataFrame with REQUIRED_COLUMNS.
        strategy: 'drop' (remove rows with missing OHLCV) or 'ffill' (causal forward-fill then drop leading NaNs).

    Returns:
        Tuple of (cleaned DataFrame, cleaning metadata dict).
    """
    if strategy not in {"drop", "ffill"}:
        raise ValueError(f"Unsupported missing value strategy: '{strategy}'. Use 'drop' or 'ffill'.")

    cleaned = df.sort_values("Date", ascending=True, kind="mergesort").copy()
    rows_before = int(len(cleaned))
    missing_before = int(cleaned[NUMERIC_COLUMNS].isna().sum().sum())

    # Replace infinite values with NaN so they are cleaned cleanly
    cleaned[NUMERIC_COLUMNS] = cleaned[NUMERIC_COLUMNS].replace([np.inf, -np.inf], np.nan)

    # Non-positive closing prices cannot yield valid percentage returns
    non_positive_mask = cleaned["Close"] <= 0
    non_positive_removed = int(non_positive_mask.sum())
    if non_positive_removed > 0:
        cleaned.loc[non_positive_mask, "Close"] = np.nan

    cells_imputed = 0
    if strategy == "ffill":
        after_ffill = cleaned[NUMERIC_COLUMNS].ffill()
        cells_imputed = int(cleaned[NUMERIC_COLUMNS].isna().sum().sum() - after_ffill.isna().sum().sum())
        cleaned[NUMERIC_COLUMNS] = after_ffill

    cleaned = cleaned.dropna(subset=REQUIRED_COLUMNS).reset_index(drop=True)
    rows_after = int(len(cleaned))

    if rows_after == 0:
        raise ValueError(
            "No valid observations remain after cleaning missing or non-positive values."
        )

    info: dict[str, Any] = {
        "strategy": strategy,
        "rows_before": rows_before,
        "rows_after": rows_after,
        "rows_removed": rows_before - rows_after,
        "missing_cells_before": missing_before,
        "cells_imputed": max(0, cells_imputed),
        "non_positive_close_flagged": non_positive_removed,
    }
    return cleaned, info


def get_descriptive_statistics(df: pd.DataFrame) -> pd.DataFrame:
    """Compute publication-ready descriptive statistics for numeric market columns."""
    cols = [c for c in NUMERIC_COLUMNS if c in df.columns]
    stats = df[cols].describe().T
    stats = stats.rename(
        columns={
            "count": "Count",
            "mean": "Mean",
            "std": "Std Dev",
            "min": "Min",
            "25%": "25%",
            "50%": "Median (50%)",
            "75%": "75%",
            "max": "Max",
        }
    )
    stats["Skewness"] = df[cols].skew()
    stats.index.name = "Feature"
    return stats.reset_index()
