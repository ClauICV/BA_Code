"""Three functions: weekday forecast, dated plot, and accuracy metrics.

Inputs: hourly prices with Date as the index.
DataFrames must contain Price; price Series are also accepted.
Weekdays: Monday=0, Tuesday=1, ..., Sunday=6.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    mean_absolute_percentage_error,
)


def forecast_weekday(train_data, test_data, weekday=0):
    """Forecast selected weekdays using the last observed price."""

    if weekday not in range(7):
        raise ValueError("weekday must be between 0 (Monday) and 6 (Sunday).")

    # Accept a DataFrame with Price or a price Series.
    train = (
        train_data["Price"]
        if isinstance(train_data, pd.DataFrame)
        else train_data
    )
    test = (
        test_data["Price"]
        if isinstance(test_data, pd.DataFrame)
        else test_data
    )

    train = train.sort_index().copy()
    test = test.sort_index().copy()

    if train.empty or test.empty:
        raise ValueError("Training and test data must not be empty.")

    # Select all dates of the chosen weekday.
    selected = test.loc[test.index.dayofweek == weekday]
    predictions = []

    for _, actual_day in selected.groupby(selected.index.normalize()):

        # Use training prices and actual test prices before this day.
        history = pd.concat([
            train,
            test.loc[test.index < actual_day.index[0]]
        ]).sort_index()

        # Naive forecast: repeat the last observed price.
        last_price = history.iloc[-1]

        day_forecast = pd.Series(
            last_price,
            index=actual_day.index,
            name="Forecast",
        )

        predictions.append(day_forecast)

    if not predictions:
        return pd.Series(
            index=test.index[:0],
            dtype=float,
            name="Forecast",
        )

    return pd.concat(predictions)


def plot_weekday_forecast(test_data, predictions):
    """Plot weekday forecasts with a date label for each selected day."""

    if predictions.empty:
        print("No predictions available to plot.")
        return

    weekday_names = [
        "Mondays", "Tuesdays", "Wednesdays", "Thursdays",
        "Fridays", "Saturdays", "Sundays"
    ]
    day_name = weekday_names[predictions.index[0].dayofweek]

    # Select actual prices at the forecast timestamps.
    actual_prices = test_data.loc[predictions.index]

    if isinstance(actual_prices, pd.DataFrame):
        actual_prices = actual_prices["Price"]

    # Find the first forecast hour of each day.
    day_starts = (
        ~predictions.index.normalize().duplicated()
    ).nonzero()[0]

    date_labels = predictions.index[day_starts].strftime("%d-%m-%Y")

    plt.figure(figsize=(15, 5))

    plt.plot(actual_prices.to_numpy(), label="Actual")
    plt.plot(predictions.to_numpy(), label="Naive forecast")

    plt.xticks(
        ticks=day_starts,
        labels=date_labels,
        rotation=45,
        ha="right",
    )

    plt.title(f"Naive — All {day_name}")
    plt.xlabel(f"Date — {day_name} only")
    plt.ylabel("Price (€/MWh)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()


def evaluate_weekday_forecast(test_data, predictions):
    """Return a Naive metrics table; zero actual prices are excluded from MAPE."""

    if predictions.empty:
        raise ValueError("No predictions available to evaluate.")

    test = (
        test_data["Price"]
        if isinstance(test_data, pd.DataFrame)
        else test_data
    )

    y_true = test.loc[predictions.index].to_numpy()
    y_pred = predictions.to_numpy()

    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)

    # MAPE is undefined when the actual price is zero.
    non_zero_mask = y_true != 0
    mape = np.nan

    if non_zero_mask.any():
        mape = mean_absolute_percentage_error(
            y_true[non_zero_mask],
            y_pred[non_zero_mask],
        ) * 100

    return pd.DataFrame({
        "Model": ["Naive"],
        "MAE": [mae],
        "MSE": [mse],
        "RMSE": [rmse],
        "MAPE": [mape],
    })