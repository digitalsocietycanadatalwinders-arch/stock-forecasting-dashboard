"""TensorFlow/Keras LSTM model architecture, training, and serialization."""

from __future__ import annotations

import io
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd


@dataclass
class LSTMConfig:
    """Hyperparameters for the primary LSTM forecasting architecture."""

    lstm_units: int = 64
    dropout_rate: float = 0.2
    dense_units: int = 32
    learning_rate: float = 0.001
    max_epochs: int = 100
    early_stopping_patience: int = 10
    batch_size: int = 32
    sequence_length: int = 60
    random_seed: int = 42


@dataclass
class LSTMTrainingResult:
    """Container for trained LSTM model, training history, and architecture metadata."""

    model: Any
    history_df: pd.DataFrame
    epochs_completed: int
    best_epoch: int
    best_val_loss: float
    best_train_loss: float
    early_stopped: bool
    architecture_df: pd.DataFrame
    summary_text: str
    total_params: int
    trainable_params: int
    non_trainable_params: int
    config: LSTMConfig


def _import_tf():
    """Lazy-import TensorFlow and Keras to keep dashboard startup fast."""
    import tensorflow as tf
    from tensorflow import keras

    return tf, keras


def build_lstm_model(
    sequence_length: int,
    num_features: int,
    config: LSTMConfig | None = None,
):
    """Build and compile the dissertation LSTM architecture.

    Architecture:
        - Input: (sequence_length, num_features)
        - LSTM layer: 64 units (default)
        - Dropout: 0.2 (default)
        - Dense layer: 32 neurons with ReLU activation (default)
        - Output layer: 1 neuron (linear)
        - Optimizer: Adam(learning_rate=0.001)
        - Loss: Mean Squared Error ('mse')
    """
    cfg = config or LSTMConfig(sequence_length=sequence_length)
    tf, keras = _import_tf()
    np.random.seed(cfg.random_seed)
    tf.random.set_seed(cfg.random_seed)

    model = keras.Sequential(
        [
            keras.Input(shape=(sequence_length, num_features), name="sequence_input"),
            keras.layers.LSTM(units=cfg.lstm_units, name="lstm_layer"),
            keras.layers.Dropout(rate=cfg.dropout_rate, name="dropout_layer"),
            keras.layers.Dense(units=cfg.dense_units, activation="relu", name="dense_relu_layer"),
            keras.layers.Dense(units=1, name="output_layer"),
        ],
        name="stock_forecasting_lstm",
    )

    optimizer = keras.optimizers.Adam(learning_rate=cfg.learning_rate)
    model.compile(optimizer=optimizer, loss="mse", metrics=["mae"])
    return model


def extract_model_architecture(model: Any) -> tuple[pd.DataFrame, str, int, int, int]:
    """Extract structured layer table, text summary, and parameter counts from a Keras model."""
    rows: list[dict[str, Any]] = []
    for layer in model.layers:
        try:
            out_shape = str(layer.output.shape)
        except Exception:
            out_shape = "N/A"
        params = int(layer.count_params())
        cfg = layer.get_config() if hasattr(layer, "get_config") else {}
        activation = cfg.get("activation", "-") if isinstance(cfg, dict) else "-"
        rows.append(
            {
                "Layer Name": layer.name,
                "Layer Type": layer.__class__.__name__,
                "Output Shape": out_shape,
                "Activation": activation if activation else "-",
                "Parameters": params,
            }
        )

    arch_df = pd.DataFrame(rows)
    summary_buf = io.StringIO()
    model.summary(print_fn=lambda line: summary_buf.write(line + "\n"))
    summary_text = summary_buf.getvalue()

    trainable_params = int(sum(np.prod(w.shape) for w in model.trainable_weights))
    non_trainable_params = int(sum(np.prod(w.shape) for w in model.non_trainable_weights))
    total_params = trainable_params + non_trainable_params
    return arch_df, summary_text, total_params, trainable_params, non_trainable_params


def train_lstm_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    config: LSTMConfig | None = None,
    progress_callback: Callable[[int, int, dict[str, float]], None] | None = None,
) -> LSTMTrainingResult:
    """Train the LSTM model with EarlyStopping and best-weight restoration."""
    if len(X_train) == 0 or len(X_val) == 0:
        raise ValueError("Training and validation sequence arrays must be non-empty.")

    cfg = config or LSTMConfig(sequence_length=int(X_train.shape[1]))
    _, keras = _import_tf()

    model = build_lstm_model(
        sequence_length=int(X_train.shape[1]),
        num_features=int(X_train.shape[2]),
        config=cfg,
    )

    early_stopping = keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=cfg.early_stopping_patience,
        restore_best_weights=True,
        mode="min",
    )

    callbacks: list[Any] = [early_stopping]
    if progress_callback is not None:

        class _ProgressCallback(keras.callbacks.Callback):
            def on_epoch_end(self, epoch: int, logs: dict[str, Any] | None = None) -> None:
                clean_logs = {k: float(v) for k, v in (logs or {}).items()}
                progress_callback(epoch + 1, cfg.max_epochs, clean_logs)

        callbacks.append(_ProgressCallback())

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=cfg.max_epochs,
        batch_size=cfg.batch_size,
        shuffle=False,
        callbacks=callbacks,
        verbose=0,
    )

    hist_dict = history.history
    train_losses = [float(v) for v in hist_dict.get("loss", [])]
    val_losses = [float(v) for v in hist_dict.get("val_loss", [])]
    train_maes = [float(v) for v in hist_dict.get("mae", [])]
    val_maes = [float(v) for v in hist_dict.get("val_mae", [])]

    if not train_losses or not val_losses:
        raise RuntimeError("LSTM training did not record loss history.")
    if np.isnan(train_losses).any() or np.isnan(val_losses).any():
        raise RuntimeError(
            "Numerical instability (NaN loss) occurred during LSTM training. "
            "Try lowering the learning rate or verifying input features."
        )

    epochs_completed = len(train_losses)
    best_idx = int(np.argmin(val_losses))
    best_epoch = best_idx + 1
    best_val_loss = float(val_losses[best_idx])
    best_train_loss = float(train_losses[best_idx])
    early_stopped = epochs_completed < cfg.max_epochs

    history_df = pd.DataFrame(
        {
            "Epoch": np.arange(1, epochs_completed + 1, dtype=int),
            "Train_Loss": train_losses,
            "Val_Loss": val_losses,
            "Train_MAE": train_maes if len(train_maes) == epochs_completed else np.nan,
            "Val_MAE": val_maes if len(val_maes) == epochs_completed else np.nan,
        }
    )

    arch_df, summary_text, total_params, trainable_params, non_trainable_params = extract_model_architecture(model)

    return LSTMTrainingResult(
        model=model,
        history_df=history_df,
        epochs_completed=epochs_completed,
        best_epoch=best_epoch,
        best_val_loss=best_val_loss,
        best_train_loss=best_train_loss,
        early_stopped=early_stopped,
        architecture_df=arch_df,
        summary_text=summary_text,
        total_params=total_params,
        trainable_params=trainable_params,
        non_trainable_params=non_trainable_params,
        config=cfg,
    )


def predict_with_lstm(model: Any, X: np.ndarray) -> np.ndarray:
    """Generate scaled predictions from an LSTM model without predict retracing overhead."""
    if len(X) == 0:
        return np.empty((0,), dtype=float)
    preds = model(X, training=False)
    return np.asarray(preds, dtype=float).ravel()


def export_keras_model_bytes(model: Any) -> bytes:
    """Serialize a trained Keras model into `.keras` binary bytes for download."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        model_path = Path(tmp_dir) / "lstm_model.keras"
        model.save(model_path)
        return model_path.read_bytes()
