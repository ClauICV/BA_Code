import pandas as pd
import numpy as np
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_absolute_error, mean_squared_error


def forecast_weekday(
    train_data,
    test_data,
    weekday=0,
    order=(12, 1, 24),
    maxiter=200,
    refit=False
):
    """
    Forecast one weekday using an expanding history.

    weekday: Monday=0, Tuesday=1, ..., Sunday=6.
    Inputs: price Series with a chronological hourly DatetimeIndex.
    """
    if weekday not in range(7):
        raise ValueError("weekday must be between 0 and 6.")

    # Find the selected weekday at midnight.
    selected = (
        (test_data.index.dayofweek == weekday)
        & (test_data.index.hour == 0)
        & (test_data.index.minute == 0)
    )
    starts = selected.nonzero()[0]

    if len(starts) == 0:
        return pd.Series(
            dtype=float,
            index=test_data.index[:0],
            name="Predicted"
        )

    # Fit the initial model.
    rolling_results = ARIMA(
        train_data,
        order=order
    ).fit(
        method_kwargs={"maxiter": maxiter}
    )

    # Check convergence of the initial fit.
    fit_info = rolling_results.mle_retvals

    print(
        f"weekday={weekday} | "
        f"converged={fit_info.get('converged')} | "
        f"iterations={fit_info.get('iterations')} | "
        f"function_calls={fit_info.get('fcalls')}"
    )
 



    predictions = []
    previous_start = 0

    for start in starts:
        date = test_data.index[start]
        print("Forecasting for:", date)

        # Identify the complete calendar day, including DST changes.
        expected_index = pd.date_range(
            start=date,
            end=date + pd.DateOffset(days=1),
            freq="h",
            inclusive="left"
        )
        print(expected_index)

        actual_day = test_data.iloc[
            start:start + len(expected_index)
        ]
        print(actual_day)

        # Skip incomplete days or days with missing timestamps.
        if not actual_day.index.equals(expected_index):
            continue

        # Add only actual observations BEFORE this forecast.
        if start > previous_start:
            new_actual_prices = test_data.iloc[
                previous_start:start
            ]
            rolling_results = rolling_results.append(
                new_actual_prices,
                refit=refit,
                fit_kwargs=(
                    {"method_kwargs": {"maxiter": maxiter}}
                    if refit else None
                ),
            )
            # Check convergence after refitting.
            if refit:
                print(
                    "Refit converged:",
                    rolling_results.mle_retvals["converged"]
                )


            

        # Forecast the selected day.
        forecast = rolling_results.forecast(
            steps=len(expected_index)
        )

        predictions.append(
            pd.Series(
                forecast.to_numpy(),
                index=actual_day.index,
                name="Predicted"
            )
        )

        previous_start = start
        print("Forecast:", date)

    if not predictions:
        return pd.Series(
            dtype=float,
            index=test_data.index[:0],
            name="Predicted"
        )

    return pd.concat(predictions)





import matplotlib.pyplot as plt


import pandas as pd
import matplotlib.pyplot as plt


def plot_weekday_forecast(test_data, predictions):
    """Plot weekday forecasts with a date label for each selected day."""

    # Check whether predictions are available.
    if predictions.empty:
        print("No predictions available to plot.")
        return

    # Identify the weekday from the forecast timestamps.
    weekday_names = [
        "Mondays", "Tuesdays", "Wednesdays", "Thursdays",
        "Fridays", "Saturdays", "Sundays"
    ]
    day_name = weekday_names[predictions.index[0].dayofweek]

    # Select actual prices at the forecast timestamps.
    actual_prices = test_data.loc[predictions.index]

    if isinstance(actual_prices, pd.DataFrame):
        actual_prices = actual_prices["Price"]

    # Find the position of the first observation of each calendar day.
    day_starts = (
        ~predictions.index.normalize().duplicated()
    ).nonzero()[0]

    # Format the corresponding dates for the x-axis labels.
    date_labels = predictions.index[day_starts].strftime("%d-%m-%Y")

    # Plot actual and predicted prices.
    plt.figure(figsize=(15, 5))

    plt.plot(actual_prices.to_numpy(), label="Actual")
    plt.plot(predictions.to_numpy(), label="ARIMA forecast")

    # Show the date at the beginning of each selected day.
    plt.xticks(
        ticks=day_starts,
        labels=date_labels,
        rotation=45,
        ha="right"
    )

    plt.title(f"ARIMA — All {day_name}")
    plt.xlabel(f"Date — {day_name} only")
    plt.ylabel("Price (€/MWh)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()





def forecast_metrics(test_data, predictions):
    """Calculate error metrics for predictions aligned by timestamp."""

    # Check whether predictions are available.
    if predictions.empty:
        raise ValueError("No predictions available to evaluate.")

    # Select the price column if the input is a DataFrame.
    actual_prices = (
        test_data["Price"]
        if isinstance(test_data, pd.DataFrame)
        else test_data
    )

    # Require unique timestamps for unambiguous alignment.
    if not actual_prices.index.is_unique or not predictions.index.is_unique:
        raise ValueError("Actual and predicted timestamps must be unique.")

    # Match actual prices to the forecast timestamps.
    evaluation = pd.DataFrame({
        "Actual": actual_prices.loc[predictions.index],
        "Predicted": predictions
    })

    # Reject missing or infinite values.
    if not np.isfinite(evaluation.to_numpy()).all():
        raise ValueError("Actual and predicted prices must be finite.")

    # Calculate absolute and squared error metrics.
    mae = mean_absolute_error(
        evaluation["Actual"], evaluation["Predicted"]
    )
    mse = mean_squared_error(
        evaluation["Actual"], evaluation["Predicted"]
    )
    rmse = np.sqrt(mse)

    # Exclude zero actual prices only from MAPE.
    non_zero = evaluation["Actual"] != 0

    if non_zero.any():
        mape = (
            (
                evaluation.loc[non_zero, "Actual"]
                - evaluation.loc[non_zero, "Predicted"]
            ).abs()
            / evaluation.loc[non_zero, "Actual"].abs()
        ).mean() * 100
    else:
        mape = float("nan")

    # Store the metrics and their units.
    metrics = pd.DataFrame({
        "Metric": ["MAE", "MSE", "RMSE", "MAPE"],
        "Value": [mae, mse, rmse, mape],
        "Unit": ["€/MWh", "(€/MWh)²", "€/MWh", "%"]
    })

    # Report the number of evaluated observations.
    print("Evaluated observations:", len(evaluation))
    print("Observations excluded from MAPE:", (~non_zero).sum())

    return metrics



def plot_weekday_metrics(
    weekly_metrics,
    title="ARIMA — Forecast Errors by Weekday",
):
    """Plot MAE, MSE, RMSE and MAPE by weekday."""
    import matplotlib.pyplot as plt

    metric_units = {
        "MAE": "€/MWh",
        "MSE": "(€/MWh)²",
        "RMSE": "€/MWh",
        "MAPE (%)": "%",
    }

    fig, axes = plt.subplots(2, 2, figsize=(16, 9))

    for ax, (metric, unit) in zip(axes.flat, metric_units.items()):
        bars = ax.bar(
            weekly_metrics.index,
            weekly_metrics[metric],
            color="steelblue",
        )

        ax.set_title(metric)
        ax.set_ylabel(unit)
        ax.tick_params(axis="x", labelrotation=35)
        ax.set_ylim(bottom=0)
        ax.margins(y=0.15)
        ax.grid(axis="y", alpha=0.3)
        ax.set_axisbelow(True)

        ax.bar_label(
            bars,
            fmt="%.2f",
            padding=3,
            fontsize=9,
        )

    fig.suptitle(title, fontsize=16)

    fig.tight_layout()
    plt.show()

    return fig, axes