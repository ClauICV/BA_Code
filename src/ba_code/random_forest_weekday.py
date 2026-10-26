import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error


#def forecast_weekday(train_data, test_data, weekday=0):

def forecast_weekday( # allows to chose which lags to use
    train_data,
    test_data,
    weekday=0,
    lags=(1, 2, 6, 12),
):
    """Forecast complete selected weekdays using an expanding window."""

    if weekday not in range(7):
        raise ValueError("weekday must be between 0 (Monday) and 6 (Sunday).")

    # Accept a DataFrame with Price or a price Series.
    train = (
        train_data["Price"].copy()
        if isinstance(train_data, pd.DataFrame)
        else train_data.copy()
    )
    test = (
        test_data["Price"].copy()
        if isinstance(test_data, pd.DataFrame)
        else test_data.copy()
    )

    # Require timezone-aware timestamps.
    for prices in (train, test):
        if not isinstance(prices.index, pd.DatetimeIndex):
            raise ValueError("Date must be the DatetimeIndex.")

        if prices.index.tz is None:
            raise ValueError("The DatetimeIndex must include a timezone.")

        prices.index = prices.index.tz_convert("Europe/Berlin")

    if train.empty or test.empty:
        raise ValueError("Training and test data must not be empty.")

    # Keep actual prices only; original DataFrames remain unchanged.
    all_prices = pd.concat([train, test])

    expected_index = pd.date_range(
        start=all_prices.index[0],
        periods=len(all_prices),
        freq="h",
    )

    if (
        not all_prices.index.is_unique
        or not all_prices.index.equals(expected_index)
    ):
        raise ValueError(
            "Train and test must form one continuous, ordered hourly series."
        )

    if not np.isfinite(all_prices.to_numpy(dtype=float)).all():
        raise ValueError("Prices must not contain NaN or infinite values.")

    #lags = [1, 2, 6, 12]
    feature_columns = [f"Price_lag{lag}" for lag in lags]
    target_columns = [f"Price_h{h + 1}" for h in range(24)]

    selected_days = test.index.normalize().unique()
    selected_days = selected_days[selected_days.dayofweek == weekday]

    rolling_predictions = []

    for day in selected_days:

        # Select the local calendar day, starting at midnight.
        next_day = day + pd.DateOffset(days=1)

        expected_day = pd.date_range(
            start=day,
            end=next_day,
            freq="h",
            inclusive="left",
        )

        actual_day = test.loc[
            (test.index >= day) & (test.index < next_day)
        ]

        # The model has exactly 24 outputs.
        if len(expected_day) != 24:
            warnings.warn(
                f"Skipped {day.date()}: calendar day has "
                f"{len(expected_day)} hours.",
                stacklevel=2,
            )
            continue

        if not actual_day.index.equals(expected_day):
            warnings.warn(
                f"Skipped {day.date()}: incomplete day in the test set.",
                stacklevel=2,
            )
            continue

        # Expanding window: ALL actual prices before this midnight.
        # This includes actual prices from intervening weekdays.
        history = all_prices.loc[all_prices.index < day]

        training_examples = pd.DataFrame(index=history.index)

        # Inputs at origin t: prices at t-1, t-2, t-6 and t-12.
        for lag in lags:
            training_examples[f"Price_lag{lag}"] = history.shift(lag)

        # Outputs at origin t: prices at t through t+23.
        for h, column in enumerate(target_columns):
            training_examples[column] = history.shift(-h)

        # Remove incomplete examples only from this training table.
        training_examples = training_examples.dropna(
            subset=feature_columns + target_columns
        )

        if training_examples.empty:
            raise ValueError("Not enough history for complete training examples.")

        # Refit a fresh Random Forest at every selected midnight.
        model = RandomForestRegressor(
            random_state=42,
            n_jobs=-1,
        )

        model.fit(
            training_examples[feature_columns],
            training_examples[target_columns],
        )

        # Only observed prices are used as forecast inputs.
        x_next_day = pd.DataFrame({
            f"Price_lag{lag}": [history.iloc[-lag]]
            for lag in lags
        })

        forecast_values = model.predict(x_next_day)[0]

        rolling_predictions.append(
            pd.Series(
                forecast_values,
                index=actual_day.index,
                name="Predicted",
            )
        )

        print(
            f"Forecast: {day.date()} | "
            f"History ends: {history.index[-1]} | "
            f"Historical observations: {len(history)}"
            
        )


        # Verify the forecast origin and historical cutoff.
        assert history.index[-1] == day - pd.Timedelta(hours=1)
        assert (history.index < day).all()
        assert actual_day.index[0] == day
        assert (actual_day.index.dayofweek == weekday).all()
        assert len(forecast_values) == 24
        assert model.n_outputs_ == 24

        # Verify that the last training target is already observed.
        last_training_origin = training_examples.index[-1]
        last_training_target = (
            last_training_origin + pd.Timedelta(hours=23)
        )
        assert last_training_target < day

        print(
            f"\nForecast: {actual_day.index[0]} "
            f"to {actual_day.index[-1]}\n"
            f"History: {history.index[0]} "
            f"to {history.index[-1]}\n"
            f"Historical observations: {len(history)}\n"
            f"Complete training examples: {len(training_examples)}\n"
            f"Last training target: {last_training_target}\n"
            f"Inputs: {x_next_day.iloc[0].to_dict()}\n"
            f"Outputs: {model.n_outputs_}"
        )
        

    if not rolling_predictions:
        return pd.Series(
            index=test.index[:0],
            dtype=float,
            name="Predicted",
        )

    return pd.concat(rolling_predictions)



def plot_weekday_forecast(test_data, predictions):
    """Plot all predictions consecutively, with dates on the x-axis."""

    if predictions.empty:
        print("No predictions available to plot.")
        return

    predictions = predictions.sort_index()

    actual = (
        test_data["Price"]
        if isinstance(test_data, pd.DataFrame)
        else test_data
    )

    actual_prices = actual.loc[predictions.index]

    # One position for every prediction, without intervening days.
    x = np.arange(len(predictions))

    fig, ax = plt.subplots(figsize=(15, 5))

    ax.plot(
        x,
        actual_prices.to_numpy(),
        label="Actual",
        color="tab:blue",
        linewidth=1.2,
    )

    ax.plot(
        x,
        predictions.to_numpy(),
        label="Random Forest forecast",
        color="tab:orange",
        linewidth=1.2,
        marker=".",
        markersize=4,
    )

    # Identify the first observation of each forecast day.
    dates = predictions.index.normalize()
    day_starts = np.flatnonzero(
        np.r_[True, dates[1:] != dates[:-1]]
    )

    ax.set_xticks(day_starts)
    ax.set_xticklabels(
        predictions.index[day_starts].strftime("%d.%m.%Y"),
        rotation=45,
        ha="right",
    )

    # Separate forecast days visually.
    for start in day_starts[1:]:
        ax.axvline(
            start - 0.5,
            color="gray",
            linestyle=":",
            alpha=0.5,
        )

    day_name = predictions.index[0].day_name()

    ax.set_title(f"Random Forest — {day_name} forecasts")
    ax.set_xlabel("Time")
    ax.set_ylabel("Price (€/MWh)")
    ax.legend()
    ax.grid(alpha=0.3)
    ax.margins(x=0.01)

    fig.tight_layout()
    plt.show()

    print("Predicted values plotted:", len(predictions))

    return fig, ax






def forecast_metrics(test_data, predictions):
    """Calculate MAE, MSE, RMSE and MAPE for forecast timestamps."""

    if predictions.empty:
        raise ValueError("No predictions available to evaluate.")

    actual = (
        test_data["Price"]
        if isinstance(test_data, pd.DataFrame)
        else test_data
    )

    if not actual.index.is_unique or not predictions.index.is_unique:
        raise ValueError("Actual and predicted timestamps must be unique.")

    # Evaluate only the timestamps that were forecast.
    y_true = actual.loc[predictions.index]
    y_pred = predictions

    if not np.isfinite(
        np.column_stack([y_true.to_numpy(), y_pred.to_numpy()])
    ).all():
        raise ValueError("Actual and predicted prices must be finite.")

    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)

    # Exclude zero actual prices only from MAPE.
    non_zero = y_true != 0

    mape = (
        (
            (y_true[non_zero] - y_pred[non_zero]).abs()
            / y_true[non_zero].abs()
        ).mean() * 100
        if non_zero.any()
        else np.nan
    )

    print("Evaluated observations:", len(y_true))
    print("Observations excluded from MAPE:", int((~non_zero).sum()))

    return pd.DataFrame({
        "Model": ["Random Forest"],
        "MAE": [mae],
        "MSE": [mse],
        "RMSE": [rmse],
        "MAPE (%)": [mape],
    })