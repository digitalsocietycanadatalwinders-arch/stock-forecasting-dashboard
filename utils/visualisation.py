"""Interactive Plotly visualisations and publication-quality Matplotlib PNG exports."""

from __future__ import annotations

import io
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Cohesive academic financial dashboard palette (dark blue, white, light grey)
NAVY_DARK = "#0B1F3A"
NAVY_MID = "#1E3A8A"
BLUE_PRIMARY = "#2563EB"
BLUE_LIGHT = "#60A5FA"
TEAL_ACCENT = "#0D9488"
AMBER_ACCENT = "#D97706"
CORAL_ACCENT = "#DC2626"
SLATE_TEXT = "#1E293B"
SLATE_MUTED = "#64748B"
GRID_COLOR = "#E2E8F0"
PAPER_BG = "#FFFFFF"
PLOT_BG = "#FAFBFC"


def _apply_plotly_theme(fig: go.Figure, title: str, yaxis_title: str = "", height: int = 420) -> go.Figure:
    """Apply consistent academic dark-blue/white styling to a Plotly figure."""
    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color=NAVY_DARK, family="Segoe UI, Arial, sans-serif")),
        height=height,
        template="plotly_white",
        paper_bgcolor=PAPER_BG,
        plot_bgcolor=PLOT_BG,
        font=dict(color=SLATE_TEXT, family="Segoe UI, Arial, sans-serif", size=12),
        hovermode="x unified",
        margin=dict(l=55, r=25, t=55, b=45),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
            bgcolor="rgba(255,255,255,0.85)",
        ),
        xaxis=dict(
            showgrid=True,
            gridcolor=GRID_COLOR,
            zeroline=False,
            linecolor="#CBD5E1",
        ),
        yaxis=dict(
            title=yaxis_title,
            showgrid=True,
            gridcolor=GRID_COLOR,
            zeroline=False,
            linecolor="#CBD5E1",
        ),
    )
    return fig


def fig_to_png_bytes(fig: plt.Figure, dpi: int = 200) -> bytes:
    """Serialize a Matplotlib Figure into PNG bytes and close the figure to free memory."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return buf.getvalue()


def _style_mpl_ax(ax: plt.Axes, title: str, ylabel: str = "", xlabel: str = "") -> None:
    ax.set_facecolor(PLOT_BG)
    ax.set_title(title, fontsize=12, fontweight="bold", color=NAVY_DARK, pad=10)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=10, color=SLATE_TEXT)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=10, color=SLATE_TEXT)
    ax.grid(True, linestyle="--", alpha=0.55, color="#CBD5E1")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#94A3B8")
    ax.spines["bottom"].set_color("#94A3B8")
    ax.tick_params(colors=SLATE_TEXT, labelsize=9)


# ---------------------------------------------------------------------------
# Data Exploration Visualisations
# ---------------------------------------------------------------------------

def plot_closing_price_plotly(df: pd.DataFrame, ticker: str, show_ma: bool = False) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df["Date"],
            y=df["Close"],
            mode="lines",
            name="Close Price",
            line=dict(color=NAVY_DARK, width=2.2),
            fill="tozeroy",
            fillcolor="rgba(37, 99, 235, 0.08)",
        )
    )
    if show_ma and "MA20" in df.columns:
        fig.add_trace(
            go.Scatter(
                x=df["Date"],
                y=df["MA20"],
                mode="lines",
                name="MA20",
                line=dict(color=BLUE_PRIMARY, width=1.6, dash="dash"),
            )
        )
    if show_ma and "EMA20" in df.columns:
        fig.add_trace(
            go.Scatter(
                x=df["Date"],
                y=df["EMA20"],
                mode="lines",
                name="EMA20",
                line=dict(color=AMBER_ACCENT, width=1.6, dash="dot"),
            )
        )
    return _apply_plotly_theme(fig, f"{ticker} Historical Closing Price", "Price ($)", height=410)


def plot_ohlc_trends_plotly(df: pd.DataFrame, ticker: str, chart_style: str = "Lines") -> go.Figure:
    fig = go.Figure()
    if chart_style == "Candlestick":
        fig.add_trace(
            go.Candlestick(
                x=df["Date"],
                open=df["Open"],
                high=df["High"],
                low=df["Low"],
                close=df["Close"],
                name="OHLC",
                increasing_line_color=TEAL_ACCENT,
                decreasing_line_color=CORAL_ACCENT,
            )
        )
        fig.update_layout(xaxis_rangeslider_visible=False)
    else:
        styles = [
            ("Open", "#475569", "dot", 1.3),
            ("High", TEAL_ACCENT, "dash", 1.4),
            ("Low", CORAL_ACCENT, "dash", 1.4),
            ("Close", NAVY_DARK, "solid", 2.2),
        ]
        for col, color, dash, width in styles:
            fig.add_trace(
                go.Scatter(
                    x=df["Date"],
                    y=df[col],
                    mode="lines",
                    name=col,
                    line=dict(color=color, dash=dash, width=width),
                )
            )
    return _apply_plotly_theme(fig, f"{ticker} Open, High, Low & Close Price Trends", "Price ($)", height=420)


def plot_volume_plotly(df: pd.DataFrame, ticker: str) -> go.Figure:
    colors = np.where(df["Close"] >= df["Open"], NAVY_MID, "#94A3B8")
    fig = go.Figure(
        data=[
            go.Bar(
                x=df["Date"],
                y=df["Volume"],
                name="Trading Volume",
                marker_color=colors,
            )
        ]
    )
    return _apply_plotly_theme(fig, f"{ticker} Daily Trading Volume", "Shares Traded", height=340)


def plot_correlation_heatmap_plotly(df: pd.DataFrame, columns: list[str]) -> go.Figure:
    valid_cols = [c for c in columns if c in df.columns]
    corr = df[valid_cols].corr()
    fig = go.Figure(
        data=go.Heatmap(
            z=corr.values,
            x=corr.columns.tolist(),
            y=corr.index.tolist(),
            colorscale=[[0.0, "#EFF6FF"], [0.5, "#60A5FA"], [1.0, NAVY_DARK]],
            zmin=-1.0,
            zmax=1.0,
            text=np.round(corr.values, 2),
            texttemplate="%{text:.2f}",
            textfont={"size": 11},
            hovertemplate="%{x} vs %{y}: %{z:.3f}<extra></extra>",
        )
    )
    _apply_plotly_theme(fig, "Feature & Price Correlation Matrix", "", height=460)
    fig.update_layout(hovermode="closest", yaxis=dict(autorange="reversed"))
    return fig


def plot_rsi_plotly(df: pd.DataFrame, ticker: str) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df["Date"],
            y=df["RSI_14"],
            mode="lines",
            name="RSI (14, Wilder)",
            line=dict(color=NAVY_MID, width=2.0),
        )
    )
    fig.add_hline(y=70, line_dash="dash", line_color=CORAL_ACCENT, annotation_text="Overbought (70)")
    fig.add_hline(y=30, line_dash="dash", line_color=TEAL_ACCENT, annotation_text="Oversold (30)")
    fig.add_hrect(y0=30, y1=70, fillcolor="rgba(37, 99, 235, 0.05)", line_width=0)
    fig = _apply_plotly_theme(fig, f"{ticker} Relative Strength Index (14-Day Wilder)", "RSI (0–100)", height=340)
    fig.update_yaxes(range=[0, 100])
    return fig


def plot_macd_plotly(df: pd.DataFrame, ticker: str) -> go.Figure:
    fig = go.Figure()
    hist_colors = np.where(df["MACD_Hist"] >= 0, "rgba(13, 148, 136, 0.45)", "rgba(220, 38, 38, 0.45)")
    fig.add_trace(go.Bar(x=df["Date"], y=df["MACD_Hist"], name="MACD Histogram", marker_color=hist_colors))
    fig.add_trace(
        go.Scatter(x=df["Date"], y=df["MACD"], mode="lines", name="MACD (12,26)", line=dict(color=NAVY_DARK, width=2.0))
    )
    fig.add_trace(
        go.Scatter(
            x=df["Date"],
            y=df["MACD_Signal"],
            mode="lines",
            name="Signal Line (9)",
            line=dict(color=AMBER_ACCENT, width=1.8),
        )
    )
    fig.add_hline(y=0, line_color="#94A3B8", line_width=1)
    return _apply_plotly_theme(fig, f"{ticker} MACD & Signal Line", "MACD Value", height=360)


def plot_train_val_test_split_plotly(
    clean_df: pd.DataFrame,
    train_sub_rows: int,
    val_rows: int,
    ticker: str,
) -> go.Figure:
    train_df = clean_df.iloc[:train_sub_rows]
    val_df = clean_df.iloc[train_sub_rows : train_sub_rows + val_rows]
    test_df = clean_df.iloc[train_sub_rows + val_rows :]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=train_df["Date"],
            y=train_df["Close"],
            mode="lines",
            name=f"Training Subset ({len(train_df)})",
            line=dict(color=NAVY_DARK, width=2.0),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=val_df["Date"],
            y=val_df["Close"],
            mode="lines",
            name=f"Validation Subset ({len(val_df)})",
            line=dict(color=BLUE_PRIMARY, width=2.0),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=test_df["Date"],
            y=test_df["Close"],
            mode="lines",
            name=f"Held-Out Testing Set ({len(test_df)})",
            line=dict(color=AMBER_ACCENT, width=2.2),
        )
    )
    if not val_df.empty:
        fig.add_vline(x=val_df["Date"].iloc[0], line_dash="dot", line_color=BLUE_PRIMARY)
    if not test_df.empty:
        fig.add_vline(x=test_df["Date"].iloc[0], line_dash="dash", line_color=CORAL_ACCENT)
    return _apply_plotly_theme(
        fig,
        f"{ticker} Chronological 80:20 Split (Training / Validation / Testing)",
        "Close Price ($)",
        height=390,
    )


# ---------------------------------------------------------------------------
# Training, Prediction, and Evaluation Visualisations
# ---------------------------------------------------------------------------

def plot_training_loss_plotly(history_df: pd.DataFrame, best_epoch: int) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=history_df["Epoch"],
            y=history_df["Train_Loss"],
            mode="lines+markers",
            name="Training Loss (MSE)",
            line=dict(color=NAVY_DARK, width=2.2),
            marker=dict(size=4),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=history_df["Epoch"],
            y=history_df["Val_Loss"],
            mode="lines+markers",
            name="Validation Loss (MSE)",
            line=dict(color=BLUE_PRIMARY, width=2.2, dash="dash"),
            marker=dict(size=4),
        )
    )
    fig.add_vline(
        x=best_epoch,
        line_dash="dot",
        line_color=TEAL_ACCENT,
        annotation_text=f"Best Weights (Epoch {best_epoch})",
        annotation_position="top right",
    )
    fig = _apply_plotly_theme(fig, "LSTM Training & Validation Loss Curves", "Mean Squared Error (Scaled)", height=400)
    fig.update_xaxes(title_text="Epoch", dtick=max(1, len(history_df) // 10))
    return fig


def plot_actual_vs_predicted_plotly(
    predictions_df: pd.DataFrame,
    ticker: str,
    show_naive: bool = False,
) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=predictions_df["Date"],
            y=predictions_df["Actual_Close"],
            mode="lines",
            name="Actual Close Price",
            line=dict(color=NAVY_DARK, width=2.4),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=predictions_df["Date"],
            y=predictions_df["Predicted_Close"],
            mode="lines",
            name="LSTM Predicted Price",
            line=dict(color=BLUE_PRIMARY, width=2.1, dash="dash"),
        )
    )
    if show_naive and "Naive_Predicted_Close" in predictions_df.columns:
        fig.add_trace(
            go.Scatter(
                x=predictions_df["Date"],
                y=predictions_df["Naive_Predicted_Close"],
                mode="lines",
                name="Naïve Baseline (P_t-1)",
                line=dict(color=SLATE_MUTED, width=1.4, dash="dot"),
            )
        )
    return _apply_plotly_theme(
        fig,
        f"{ticker} Out-of-Sample Test Set: Actual vs LSTM Predicted Closing Price",
        "Price ($)",
        height=440,
    )


def plot_prediction_error_plotly(predictions_df: pd.DataFrame, ticker: str) -> go.Figure:
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.1,
        subplot_titles=("Absolute Price Error ($)", "Percentage Error (%)"),
    )
    fig.add_trace(
        go.Bar(
            x=predictions_df["Date"],
            y=predictions_df["Abs_Error"],
            name="Absolute Error ($)",
            marker_color=BLUE_PRIMARY,
        ),
        row=1,
        col=1,
    )
    pct_colors = np.where(predictions_df["Pct_Error"] >= 0, TEAL_ACCENT, CORAL_ACCENT)
    fig.add_trace(
        go.Bar(
            x=predictions_df["Date"],
            y=predictions_df["Pct_Error"],
            name="Signed Pct Error (%)",
            marker_color=pct_colors,
        ),
        row=2,
        col=1,
    )
    fig.update_layout(
        title=dict(text=f"{ticker} One-Step-Ahead Prediction Errors", font=dict(size=16, color=NAVY_DARK)),
        height=470,
        template="plotly_white",
        paper_bgcolor=PAPER_BG,
        plot_bgcolor=PLOT_BG,
        showlegend=False,
        margin=dict(l=55, r=25, t=65, b=45),
    )
    fig.update_yaxes(title_text="$ Error", row=1, col=1, gridcolor=GRID_COLOR)
    fig.update_yaxes(title_text="% Error", row=2, col=1, gridcolor=GRID_COLOR)
    return fig


def plot_future_forecast_plotly(
    recent_history_df: pd.DataFrame,
    future_df: pd.DataFrame,
    ticker: str,
) -> go.Figure:
    tail_hist = recent_history_df.tail(60)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=tail_hist["Date"],
            y=tail_hist["Close"],
            mode="lines",
            name="Recent Historical Close (Actual)",
            line=dict(color=NAVY_DARK, width=2.3),
        )
    )
    # Connect bridge visually from last actual close to step 1
    bridge_x = [tail_hist["Date"].iloc[-1]] + future_df["Date"].tolist()
    bridge_y = [tail_hist["Close"].iloc[-1]] + future_df["Projected_Close"].tolist()
    fig.add_trace(
        go.Scatter(
            x=bridge_x,
            y=bridge_y,
            mode="lines+markers",
            name="Experimental Future Projection",
            line=dict(color=AMBER_ACCENT, width=2.3, dash="dash"),
            marker=dict(size=7, color=AMBER_ACCENT),
        )
    )
    fig.add_vline(
        x=tail_hist["Date"].iloc[-1],
        line_dash="dot",
        line_color=SLATE_MUTED,
        annotation_text="Dataset End",
        annotation_position="top left",
    )
    return _apply_plotly_theme(
        fig,
        f"{ticker} Experimental {len(future_df)}-Day Future Projection (Not Actual Observations)",
        "Price ($)",
        height=400,
    )


def plot_residual_distribution_plotly(predictions_df: pd.DataFrame, ticker: str) -> go.Figure:
    residuals = predictions_df["Residual"]
    mean_res = float(residuals.mean())
    fig = go.Figure()
    fig.add_trace(
        go.Histogram(
            x=residuals,
            nbinsx=min(30, max(10, len(residuals) // 6)),
            name="Residuals (Actual - Predicted)",
            marker_color=BLUE_PRIMARY,
            opacity=0.82,
        )
    )
    fig.add_vline(x=0.0, line_color=NAVY_DARK, line_width=2, annotation_text="Zero Error")
    fig.add_vline(
        x=mean_res,
        line_color=AMBER_ACCENT,
        line_dash="dash",
        annotation_text=f"Mean ({mean_res:.2f})",
        annotation_position="top right",
    )
    fig = _apply_plotly_theme(fig, f"{ticker} Prediction Residual Distribution", "Frequency", height=390)
    fig.update_xaxes(title_text="Residual ($ = Actual - Predicted)")
    return fig


def plot_residuals_over_time_plotly(predictions_df: pd.DataFrame, ticker: str) -> go.Figure:
    residuals = predictions_df["Residual"]
    std_res = float(residuals.std(ddof=1)) if len(residuals) > 1 else 0.0

    fig = go.Figure()
    fig.add_hrect(
        y0=-std_res,
        y1=std_res,
        fillcolor="rgba(37, 99, 235, 0.07)",
        line_width=0,
        annotation_text="±1 Std Dev",
        annotation_position="top left",
    )
    fig.add_trace(
        go.Scatter(
            x=predictions_df["Date"],
            y=residuals,
            mode="lines+markers",
            name="Residual ($)",
            line=dict(color=NAVY_MID, width=1.4),
            marker=dict(size=5, color=BLUE_PRIMARY),
        )
    )
    fig.add_hline(y=0.0, line_color=CORAL_ACCENT, line_dash="dash", line_width=1.5)
    return _apply_plotly_theme(fig, f"{ticker} Residuals Over Test Timeline", "Residual ($)", height=390)


# ---------------------------------------------------------------------------
# Publication-Quality Matplotlib PNG Exporters
# ---------------------------------------------------------------------------

def render_actual_vs_predicted_png(
    predictions_df: pd.DataFrame,
    ticker: str,
    metrics: dict[str, float],
    forecast_mode: str,
) -> bytes:
    """Render a crisp academic Actual vs Predicted PNG chart."""
    fig, ax = plt.subplots(figsize=(11, 5.2))
    dates = pd.to_datetime(predictions_df["Date"])
    ax.plot(dates, predictions_df["Actual_Close"], label="Actual Closing Price", color=NAVY_DARK, linewidth=2.0)
    ax.plot(
        dates,
        predictions_df["Predicted_Close"],
        label="LSTM Predicted Price",
        color=BLUE_PRIMARY,
        linestyle="--",
        linewidth=1.8,
    )
    mode_label = "Return-Based One-Step-Ahead" if forecast_mode == "return" else "Raw Price"
    subtitle = (
        f"{ticker} — Actual vs LSTM Predicted Price ({mode_label}) | "
        f"MAE: ${metrics['MAE']:.2f} | RMSE: ${metrics['RMSE']:.2f} | MAPE: {metrics['MAPE']:.2f}%"
    )
    _style_mpl_ax(ax, subtitle, ylabel="Closing Price ($)", xlabel="Date")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1")
    fig.tight_layout()
    return fig_to_png_bytes(fig)


def render_training_loss_png(history_df: pd.DataFrame, best_epoch: int, ticker: str) -> bytes:
    """Render Training and Validation Loss Curve PNG."""
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    ax.plot(history_df["Epoch"], history_df["Train_Loss"], label="Training Loss (MSE)", color=NAVY_DARK, linewidth=2.0)
    ax.plot(
        history_df["Epoch"],
        history_df["Val_Loss"],
        label="Validation Loss (MSE)",
        color=BLUE_PRIMARY,
        linestyle="--",
        linewidth=2.0,
    )
    ax.axvline(best_epoch, color=TEAL_ACCENT, linestyle=":", linewidth=1.8, label=f"Best Weights (Epoch {best_epoch})")
    _style_mpl_ax(ax, f"{ticker} — LSTM Training & Validation Loss Curve", ylabel="MSE Loss (Scaled)", xlabel="Epoch")
    ax.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1")
    fig.tight_layout()
    return fig_to_png_bytes(fig)


def render_residual_analysis_png(predictions_df: pd.DataFrame, ticker: str) -> bytes:
    """Render combined Residual Distribution + Residuals Over Time PNG."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))
    residuals = predictions_df["Residual"].to_numpy(dtype=float)
    dates = pd.to_datetime(predictions_df["Date"])

    ax1.hist(residuals, bins=min(28, max(10, len(residuals) // 6)), color=BLUE_PRIMARY, alpha=0.82, edgecolor="white")
    ax1.axvline(0.0, color=NAVY_DARK, linewidth=1.8, label="Zero Error")
    ax1.axvline(float(np.mean(residuals)), color=AMBER_ACCENT, linestyle="--", linewidth=1.6, label="Mean Error")
    _style_mpl_ax(ax1, f"{ticker} Residual Distribution", ylabel="Frequency", xlabel="Residual ($)")
    ax1.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.5)

    ax2.plot(dates, residuals, color=NAVY_MID, linewidth=1.2, marker="o", markersize=3, alpha=0.85)
    ax2.axhline(0.0, color=CORAL_ACCENT, linestyle="--", linewidth=1.5)
    _style_mpl_ax(ax2, f"{ticker} Residuals Over Time", ylabel="Residual ($)", xlabel="Date")
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    fig.tight_layout()
    return fig_to_png_bytes(fig)


def render_technical_indicators_png(df: pd.DataFrame, ticker: str) -> bytes:
    """Render Price + MA20/EMA20, RSI(14), and MACD multi-panel technical chart PNG."""
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(11.5, 9.0), sharex=True, gridspec_kw={"height_ratios": [2.2, 1, 1]})
    dates = pd.to_datetime(df["Date"])

    ax1.plot(dates, df["Close"], label="Close", color=NAVY_DARK, linewidth=1.8)
    ax1.plot(dates, df["MA20"], label="MA20", color=BLUE_PRIMARY, linestyle="--", linewidth=1.4)
    ax1.plot(dates, df["EMA20"], label="EMA20", color=AMBER_ACCENT, linestyle=":", linewidth=1.4)
    _style_mpl_ax(ax1, f"{ticker} — Price & Technical Indicators Overview", ylabel="Price ($)")
    ax1.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1", loc="upper left", ncol=3, fontsize=9)

    ax2.plot(dates, df["RSI_14"], label="RSI (14, Wilder)", color=NAVY_MID, linewidth=1.5)
    ax2.axhline(70, color=CORAL_ACCENT, linestyle="--", linewidth=1.0)
    ax2.axhline(30, color=TEAL_ACCENT, linestyle="--", linewidth=1.0)
    ax2.set_ylim(0, 100)
    _style_mpl_ax(ax2, "14-Day Relative Strength Index (Wilder's Smoothing)", ylabel="RSI")

    ax3.plot(dates, df["MACD"], label="MACD", color=NAVY_DARK, linewidth=1.4)
    ax3.plot(dates, df["MACD_Signal"], label="Signal Line", color=AMBER_ACCENT, linewidth=1.3)
    ax3.axhline(0, color="#94A3B8", linewidth=0.9)
    _style_mpl_ax(ax3, "MACD (12, 26, 9)", ylabel="MACD", xlabel="Date")
    ax3.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1", loc="upper left", ncol=2, fontsize=9)
    ax3.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

    fig.tight_layout()
    return fig_to_png_bytes(fig)
