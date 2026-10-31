#!/usr/bin/env python3
"""Rolling linear quantile regression using an existing feature DataFrame.

Expected input: a DataFrame indexed by hourly timestamps (or a datetime column),
with a target such as ``Price`` and already-created numeric predictor columns.
The default walk-forward backtest refits the model every 24 hours and expands
the training set with newly observed target values.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import QuantileRegressor
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, mean_squared_error


def _prepare_dataframe(
    data: pd.DataFrame,
    target_col: str = "Price",
    datetime_col: str | None = None,
    feature_cols: Sequence[str] | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Validate the existing feature table and return it with chosen predictors."""
    frame = data.copy()
    if datetime_col is not None:
        if datetime_col not in frame.columns:
            raise ValueError(f"Datetime column {datetime_col!r} was not found.")
        frame[datetime_col] = pd.to_datetime(frame[datetime_col], errors="coerce")
        frame = frame.dropna(subset=[datetime_col]).set_index(datetime_col)
    elif not isinstance(frame.index, pd.DatetimeIndex):
        raise ValueError("Use a DatetimeIndex or pass the name of the datetime column.")

    if target_col not in frame.columns:
        raise ValueError(f"Target column {target_col!r} was not found.")
    if frame.index.has_duplicates:
        raise ValueError("Duplicate timestamps found. Keep one observation per timestamp.")
    frame = frame.sort_index()

    if feature_cols is None:
        # Use the numeric features already present; exclude the target itself.
        feature_cols = [
            col for col in frame.select_dtypes(include=[np.number]).columns
            if col != target_col
        ]
    else:
        feature_cols = list(feature_cols)
        missing = [col for col in feature_cols if col not in frame.columns]
        if missing:
            raise ValueError(f"Predictor columns were not found: {missing}")
        non_numeric = [col for col in feature_cols if not pd.api.types.is_numeric_dtype(frame[col])]
        if non_numeric:
            raise ValueError(f"Predictor columns must be numeric: {non_numeric}")

    if not feature_cols:
        raise ValueError("No numeric predictor columns found. Pass feature_cols explicitly.")
    return frame, list(feature_cols)


def rolling_quantile_forecast(
    data: pd.DataFrame,
    start: str | pd.Timestamp,
    target_col: str = "Price",
    datetime_col: str | None = None,
    feature_cols: Sequence[str] | None = None,
    quantiles: Sequence[float] = (0.1, 0.5, 0.9),
    block_hours: int = 24,
    n_blocks: int = 7,
    min_train_rows: int = 24 * 30,
    alpha: float = 0.0,
    require_realized_previous_block: bool = True,
) -> pd.DataFrame:
    """Run a walk-forward forecast, refitting once per block.

    For a seven-day historical backtest, ``data`` must contain the actual
    target values for the full evaluation week. Set ``n_blocks=1`` to forecast
    the next 24 hours in live use; rerun after actual prices arrive.
    """
    if block_hours < 1 or n_blocks < 1:
        raise ValueError("block_hours and n_blocks must be positive integers.")
    if alpha < 0:
        raise ValueError("alpha must be 0 or greater.")
    if any(not 0 < q < 1 for q in quantiles):
        raise ValueError("Each quantile must be strictly between 0 and 1.")

    frame, predictors = _prepare_dataframe(data, target_col, datetime_col, feature_cols)
    start_time = pd.Timestamp(start)
    if frame.index.tz is not None and start_time.tzinfo is None:
        start_time = start_time.tz_localize(frame.index.tz)
    elif frame.index.tz is None and start_time.tzinfo is not None:
        start_time = start_time.tz_localize(None)

    results: list[pd.DataFrame] = []
    for block in range(n_blocks):
        block_start = start_time + pd.Timedelta(hours=block_hours * block)
        target_times = pd.date_range(block_start, periods=block_hours, freq="h")

        if block > 0 and require_realized_previous_block:
            previous_times = pd.date_range(
                block_start - pd.Timedelta(hours=block_hours),
                periods=block_hours,
                freq="h",
            )
            previous_actuals = frame[target_col].reindex(previous_times)
            if previous_actuals.isna().any():
                raise ValueError(
                    f"Actual prices for the previous block are incomplete before {block_start}. "
                    "A rolling backtest needs those observations before it can expand the training window. "
                    "For a live forecast, use n_blocks=1 and rerun after actual prices arrive."
                )

        missing_targets = target_times.difference(frame.index)
        if len(missing_targets):
            raise ValueError(
                f"Feature rows are missing for forecast timestamps, starting at {missing_targets[0]}. "
                "Add the future rows to the DataFrame with their existing calendar features."
            )

        # Only observations strictly earlier than this forecast block can train the model.
        train_mask = (frame.index < block_start) & frame[target_col].notna()
        x_train = frame.loc[train_mask, predictors]
        y_train = pd.to_numeric(frame.loc[train_mask, target_col], errors="coerce")
        valid_train = x_train.notna().all(axis=1) & y_train.notna() & np.isfinite(y_train)
        x_train = x_train.loc[valid_train]
        y_train = y_train.loc[valid_train]
        if len(y_train) < min_train_rows:
            raise ValueError(
                f"Only {len(y_train)} usable training rows are available before {block_start}; "
                f"at least {min_train_rows} are required. Add history or lower min_train_rows."
            )

        x_future = frame.loc[target_times, predictors]
        if x_future.isna().any().any() or not np.isfinite(x_future.to_numpy(dtype=float)).all():
            raise ValueError(f"Missing or non-finite predictor values in the block starting {block_start}.")

        block_result = pd.DataFrame(index=target_times)
        block_result.index.name = "timestamp"
        for quantile in quantiles:
            model = QuantileRegressor(quantile=quantile, alpha=alpha, solver="highs")
            model.fit(x_train, y_train)
            block_result[f"q{quantile:g}"] = model.predict(x_future)
        block_result["trained_through"] = x_train.index.max()
        block_result["training_rows"] = len(y_train)
        results.append(block_result.reset_index())

    return pd.concat(results, ignore_index=True)


def calculate_metrics(
    y_true: pd.Series | Sequence[float] | np.ndarray,
    y_pred: pd.Series | Sequence[float] | np.ndarray | pd.DataFrame,
    model_name: str = "Linear Quantile Regression",
    prediction_col: str = "q0.5",
) -> pd.DataFrame:
    """Calculate MAE, RMSE, and MAPE, excluding zero actuals from MAPE."""
    if isinstance(y_pred, pd.DataFrame):
        if prediction_col not in y_pred.columns:
            raise ValueError(f"Prediction column {prediction_col!r} was not found in y_pred.")
        y_pred = y_pred[prediction_col]

    actual = np.asarray(y_true, dtype=float).reshape(-1)
    predicted = np.asarray(y_pred, dtype=float).reshape(-1)
    if len(actual) != len(predicted):
        raise ValueError("y_true and y_pred must have the same number of observations.")
    valid = np.isfinite(actual) & np.isfinite(predicted)
    actual, predicted = actual[valid], predicted[valid]
    if not len(actual):
        raise ValueError("No valid pairs of actual and predicted values were found.")

    non_zero = actual != 0
    mape = (
        mean_absolute_percentage_error(actual[non_zero], predicted[non_zero]) * 100
        if non_zero.any()
        else np.nan
    )
    return pd.DataFrame({
        "Model": [model_name],
        "MAE": [mean_absolute_error(actual, predicted)],
        "RMSE": [mean_squared_error(actual, predicted) ** 0.5],
        "MAPE": [mape],
    })


def plot_forecast(
    data: pd.DataFrame,
    forecast: pd.DataFrame,
    target_col: str = "Price",
    datetime_col: str | None = None,
    quantile_columns: Sequence[str] | None = None,
    title: str = "Rolling linear quantile regression forecast",
    ax: plt.Axes | None = None,
) -> tuple[plt.Figure, plt.Axes]:
    """Plot actual prices and the requested quantile forecasts."""
    frame, _ = _prepare_dataframe(data, target_col, datetime_col)
    predictions = forecast.copy()
    if "timestamp" in predictions.columns:
        predictions["timestamp"] = pd.to_datetime(predictions["timestamp"])
        predictions = predictions.set_index("timestamp")
    elif not isinstance(predictions.index, pd.DatetimeIndex):
        raise ValueError("Forecast must have a DatetimeIndex or a 'timestamp' column.")
    predictions = predictions.sort_index()

    if quantile_columns is None:
        quantile_columns = [col for col in predictions.columns if col.startswith("q") and col[1:].replace(".", "", 1).isdigit()]
    quantile_columns = list(quantile_columns)
    if not quantile_columns:
        raise ValueError("No quantile prediction columns found, for example 'q0.1' or 'q0.5'.")
    missing = [col for col in quantile_columns if col not in predictions.columns]
    if missing:
        raise ValueError(f"Forecast columns were not found: {missing}")

    if ax is None:
        fig, ax = plt.subplots(figsize=(14, 5))
    else:
        fig = ax.figure

    actual = frame[target_col].reindex(predictions.index)
    if actual.notna().any():
        ax.plot(predictions.index, actual, label="Actual", color="black", linewidth=1.5)

    for col in quantile_columns:
        ax.plot(predictions.index, predictions[col], label=col, linewidth=1.2)

    lower = next((col for col in quantile_columns if col in {"q0.1", "q0.05"}), None)
    upper = next((col for col in quantile_columns if col in {"q0.9", "q0.95"}), None)
    if lower and upper:
        ax.fill_between(
            predictions.index,
            predictions[lower].to_numpy(dtype=float),
            predictions[upper].to_numpy(dtype=float),
            alpha=0.18,
            label=f"{lower}–{upper} interval",
        )

    ax.set_title(title)
    ax.set_xlabel("Date")
    ax.set_ylabel(target_col)
    ax.legend()
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    return fig, ax


def main() -> None:
    """Run a CSV-based backtest; notebook users can import the functions above."""
    parser = argparse.ArgumentParser(description="Weekly rolling linear quantile regression using existing features.")
    parser.add_argument("csv", help="CSV containing timestamp, target, and precomputed feature columns")
    parser.add_argument("--datetime-col", default="Date", help="Name of the timestamp column")
    parser.add_argument("--target-col", default="Price", help="Name of the observed price column")
    parser.add_argument("--start", required=True, help="First forecast timestamp, e.g. 2025-09-23 00:00")
    parser.add_argument("--output", default="weekly_quantile_forecast.csv", help="Forecast output CSV")
    parser.add_argument("--min-train", type=int, default=24 * 30, help="Minimum valid training rows")
    args = parser.parse_args()

    frame = pd.read_csv(args.csv)
    forecasts = rolling_quantile_forecast(
        frame,
        start=args.start,
        target_col=args.target_col,
        datetime_col=args.datetime_col,
        n_blocks=7,
        min_train_rows=args.min_train,
    )
    forecasts.to_csv(args.output, index=False)
    print(f"Forecasts saved to: {Path(args.output).resolve()}")
    print(f"Rows generated: {len(forecasts)}")


if __name__ == "__main__":
    main()