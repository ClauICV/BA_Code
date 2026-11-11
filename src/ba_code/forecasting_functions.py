"""Univariate forecasting functions for use in a notebook.

``train_set`` and ``test_set`` must be pandas Series with an hourly
DatetimeIndex. The test set is used for backtesting: after each daily
prediction, its real values are added to the training window.

Example:
    predictions_arima = arima(train_set, test_set, order=(1, 1, 1))
    predictions_hw = hw(train_set, test_set, seasonal_periods=24)
    predictions_rf = rf(train_set, test_set, lags=[1, 24, 168])
    predictions_lqr = lqr(train_set, test_set, [0.1, 0.5, 0.9], [1, 24, 168])
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import QuantileRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, median_absolute_error
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import ExponentialSmoothing


def arima(
    train_set,
    test_set,
    order,
    fitting=True,
    origin="fix",
    horizon_type="weekly",
    horizon="expansive_window",
):
    """Implement statsmodels ARIMA and return ``predictions_arima``.

    With ``fitting=True``, the model is refitted for every day. With
    ``False``, it retains the parameters from the first fit. ``origin='fix'``
    expands the window, while ``origin='rolling'`` keeps its initial length.
    """
    if not isinstance(train_set, pd.Series) or not isinstance(test_set, pd.Series):
        raise TypeError("train_set y test_set deben ser pandas.Series.")
    if not isinstance(train_set.index, pd.DatetimeIndex) or not isinstance(test_set.index, pd.DatetimeIndex):
        raise TypeError("train_set y test_set deben tener un DatetimeIndex.")
    if horizon != "expansive_window":
        raise ValueError("Solo está implementado horizon='expansive_window'.")
    if origin not in ("fix", "rolling"):
        raise ValueError("origin debe ser 'fix' o 'rolling'.")
    if horizon_type not in ("weekly", "day_of_the_week"):
        raise ValueError("horizon_type debe ser 'weekly' o 'day_of_the_week'.")

    train_set = train_set.astype(float).copy()
    test_set = test_set.astype(float).copy()
    days = [day for _, day in test_set.groupby(test_set.index.normalize(), sort=True)]
    if any(len(day) != 24 for day in days):
        raise ValueError("test_set debe contener días completos de 24 horas.")

    if horizon_type == "weekly":
        forecast_groups = [list(range(min(7, len(days))))]
    else:
        forecast_groups = [
            [position for position, day in enumerate(days) if day.index[0].dayofweek == weekday]
            for weekday in range(7)
        ]

    if not fitting:
        first_result = ARIMA(train_set, order=order).fit()

    predictions = []
    prediction_index = []
    window_size = len(train_set)

    for positions in forecast_groups:
        history = train_set.copy()
        next_observed_day = 0

        for position in positions:
            # Add the already observed days between two Mondays, Tuesdays, etc.
            for observed_day in days[next_observed_day:position]:
                history = pd.concat([history, observed_day])
                if origin == "rolling":
                    history = history.iloc[-window_size:]

            target_day = days[position]
            if fitting:
                result = ARIMA(history, order=order).fit()
            else:
                result = first_result.apply(history, refit=False)

            predictions.extend(result.forecast(steps=len(target_day)))
            prediction_index.extend(target_day.index)

            history = pd.concat([history, target_day])
            if origin == "rolling":
                history = history.iloc[-window_size:]
            next_observed_day = position + 1

    return pd.Series(predictions, index=prediction_index, name="predictions_arima").sort_index()


def hw(
    train_set,
    test_set,
    seasonal_periods,
    fitting=True,
    origin="fix",
    horizon_type="weekly",
    horizon="expansive_window",
):
    """Implement additive Holt-Winters and return ``predictions_hw``.

    With ``fitting=False``, it uses the smoothing parameters from the first
    fit without optimizing them again, as required for the no-refit case.
    """
    if not isinstance(train_set, pd.Series) or not isinstance(test_set, pd.Series):
        raise TypeError("train_set y test_set deben ser pandas.Series.")
    if not isinstance(train_set.index, pd.DatetimeIndex) or not isinstance(test_set.index, pd.DatetimeIndex):
        raise TypeError("train_set y test_set deben tener un DatetimeIndex.")
    if horizon != "expansive_window":
        raise ValueError("Solo está implementado horizon='expansive_window'.")
    if origin not in ("fix", "rolling"):
        raise ValueError("origin debe ser 'fix' o 'rolling'.")
    if horizon_type not in ("weekly", "day_of_the_week"):
        raise ValueError("horizon_type debe ser 'weekly' o 'day_of_the_week'.")
    if len(train_set) < 2 * seasonal_periods:
        raise ValueError("Holt-Winters necesita dos ciclos estacionales en train_set.")

    train_set = train_set.astype(float).copy()
    test_set = test_set.astype(float).copy()
    days = [day for _, day in test_set.groupby(test_set.index.normalize(), sort=True)]
    if any(len(day) != 24 for day in days):
        raise ValueError("test_set debe contener días completos de 24 horas.")

    if horizon_type == "weekly":
        forecast_groups = [list(range(min(7, len(days))))]
    else:
        forecast_groups = [
            [position for position, day in enumerate(days) if day.index[0].dayofweek == weekday]
            for weekday in range(7)
        ]

    if not fitting:
        first_result = ExponentialSmoothing(
            train_set,
            trend="add",
            seasonal="add",
            seasonal_periods=seasonal_periods,
        ).fit(optimized=True)

    predictions = []
    prediction_index = []
    window_size = len(train_set)

    for positions in forecast_groups:
        history = train_set.copy()
        next_observed_day = 0

        for position in positions:
            for observed_day in days[next_observed_day:position]:
                history = pd.concat([history, observed_day])
                if origin == "rolling":
                    history = history.iloc[-window_size:]

            target_day = days[position]
            if fitting:
                result = ExponentialSmoothing(
                    history,
                    trend="add",
                    seasonal="add",
                    seasonal_periods=seasonal_periods,
                ).fit(optimized=True)
            else:
                result = ExponentialSmoothing(
                    history,
                    trend="add",
                    seasonal="add",
                    seasonal_periods=seasonal_periods,
                    initialization_method="known",
                    initial_level=first_result.params["initial_level"],
                    initial_trend=first_result.params["initial_trend"],
                    initial_seasonal=first_result.params["initial_seasons"],
                ).fit(
                    optimized=False,
                    smoothing_level=first_result.params["smoothing_level"],
                    smoothing_trend=first_result.params["smoothing_trend"],
                    smoothing_seasonal=first_result.params["smoothing_seasonal"],
                )

            predictions.extend(result.forecast(steps=len(target_day)))
            prediction_index.extend(target_day.index)

            history = pd.concat([history, target_day])
            if origin == "rolling":
                history = history.iloc[-window_size:]
            next_observed_day = position + 1

    return pd.Series(predictions, index=prediction_index, name="predictions_hw").sort_index()


def rf(
    train_set,
    test_set,
    lags,
    fitting=True,
    origin="fix",
    horizon_type="weekly",
    horizon="expansive_window",
):
    """Implement RandomForestRegressor and return ``predictions_rf``."""
    if not isinstance(train_set, pd.Series) or not isinstance(test_set, pd.Series):
        raise TypeError("train_set y test_set deben ser pandas.Series.")
    if not isinstance(train_set.index, pd.DatetimeIndex) or not isinstance(test_set.index, pd.DatetimeIndex):
        raise TypeError("train_set y test_set deben tener un DatetimeIndex.")
    if horizon != "expansive_window":
        raise ValueError("Solo está implementado horizon='expansive_window'.")
    if origin not in ("fix", "rolling"):
        raise ValueError("origin debe ser 'fix' o 'rolling'.")
    if horizon_type not in ("weekly", "day_of_the_week"):
        raise ValueError("horizon_type debe ser 'weekly' o 'day_of_the_week'.")

    train_set = train_set.astype(float).copy()
    test_set = test_set.astype(float).copy()
    lags = list(lags)
    if not lags or any(lag <= 0 for lag in lags) or max(lags) >= len(train_set):
        raise ValueError("Los lags deben ser positivos y menores que train_set.")

    days = [day for _, day in test_set.groupby(test_set.index.normalize(), sort=True)]
    if any(len(day) != 24 for day in days):
        raise ValueError("test_set debe contener días completos de 24 horas.")

    if horizon_type == "weekly":
        forecast_groups = [list(range(min(7, len(days))))]
    else:
        forecast_groups = [
            [position for position, day in enumerate(days) if day.index[0].dayofweek == weekday]
            for weekday in range(7)
        ]

    if not fitting:
        X_train = np.array(
            [[train_set.iloc[position - lag] for lag in lags] for position in range(max(lags), len(train_set))]
        )
        y_train = train_set.iloc[max(lags) :]
        first_model = RandomForestRegressor(random_state=42).fit(X_train, y_train)

    predictions = []
    prediction_index = []
    window_size = len(train_set)

    for positions in forecast_groups:
        history = train_set.copy()
        next_observed_day = 0

        for position in positions:
            for observed_day in days[next_observed_day:position]:
                history = pd.concat([history, observed_day])
                if origin == "rolling":
                    history = history.iloc[-window_size:]

            target_day = days[position]
            if fitting:
                X_train = np.array(
                    [[history.iloc[time - lag] for lag in lags] for time in range(max(lags), len(history))]
                )
                y_train = history.iloc[max(lags) :]
                model = RandomForestRegressor(random_state=42).fit(X_train, y_train)
            else:
                model = first_model

            recursive_history = list(history)
            for _ in range(len(target_day)):
                X_next = np.array([[recursive_history[-lag] for lag in lags]])
                next_value = model.predict(X_next)[0]
                predictions.append(next_value)
                recursive_history.append(next_value)
            prediction_index.extend(target_day.index)

            history = pd.concat([history, target_day])
            if origin == "rolling":
                history = history.iloc[-window_size:]
            next_observed_day = position + 1

    return pd.Series(predictions, index=prediction_index, name="predictions_rf").sort_index()


def lqr(
    train_set,
    test_set,
    quantiles,
    lags,
    fitting=True,
    origin="fix",
    horizon_type="weekly",
    horizon="expansive_window",
):
    """Implement QuantileRegressor and return ``predictions_lqr``.

    The result is a DataFrame with one column for every requested quantile.
    """
    if not isinstance(train_set, pd.Series) or not isinstance(test_set, pd.Series):
        raise TypeError("train_set y test_set deben ser pandas.Series.")
    if not isinstance(train_set.index, pd.DatetimeIndex) or not isinstance(test_set.index, pd.DatetimeIndex):
        raise TypeError("train_set y test_set deben tener un DatetimeIndex.")
    if horizon != "expansive_window":
        raise ValueError("Solo está implementado horizon='expansive_window'.")
    if origin not in ("fix", "rolling"):
        raise ValueError("origin debe ser 'fix' o 'rolling'.")
    if horizon_type not in ("weekly", "day_of_the_week"):
        raise ValueError("horizon_type debe ser 'weekly' o 'day_of_the_week'.")

    train_set = train_set.astype(float).copy()
    test_set = test_set.astype(float).copy()
    lags = list(lags)
    quantiles = list(quantiles)
    if not lags or any(lag <= 0 for lag in lags) or max(lags) >= len(train_set):
        raise ValueError("Los lags deben ser positivos y menores que train_set.")
    if not quantiles or any(quantile <= 0 or quantile >= 1 for quantile in quantiles):
        raise ValueError("Los cuantiles deben estar entre 0 y 1.")

    days = [day for _, day in test_set.groupby(test_set.index.normalize(), sort=True)]
    if any(len(day) != 24 for day in days):
        raise ValueError("test_set debe contener días completos de 24 horas.")

    if horizon_type == "weekly":
        forecast_groups = [list(range(min(7, len(days))))]
    else:
        forecast_groups = [
            [position for position, day in enumerate(days) if day.index[0].dayofweek == weekday]
            for weekday in range(7)
        ]

    if not fitting:
        X_train = np.array(
            [[train_set.iloc[position - lag] for lag in lags] for position in range(max(lags), len(train_set))]
        )
        y_train = train_set.iloc[max(lags) :]
        first_models = {
            quantile: QuantileRegressor(quantile=quantile, alpha=0.0, solver="highs").fit(X_train, y_train)
            for quantile in quantiles
        }

    predictions = {f"q_{quantile}": [] for quantile in quantiles}
    prediction_index = []
    window_size = len(train_set)

    for positions in forecast_groups:
        history = train_set.copy()
        next_observed_day = 0

        for position in positions:
            for observed_day in days[next_observed_day:position]:
                history = pd.concat([history, observed_day])
                if origin == "rolling":
                    history = history.iloc[-window_size:]

            target_day = days[position]
            if fitting:
                X_train = np.array(
                    [[history.iloc[time - lag] for lag in lags] for time in range(max(lags), len(history))]
                )
                y_train = history.iloc[max(lags) :]
                models = {
                    quantile: QuantileRegressor(quantile=quantile, alpha=0.0, solver="highs").fit(X_train, y_train)
                    for quantile in quantiles
                }
            else:
                models = first_models

            recursive_histories = {quantile: list(history) for quantile in quantiles}
            for _ in range(len(target_day)):
                for quantile in quantiles:
                    X_next = np.array([[recursive_histories[quantile][-lag] for lag in lags]])
                    next_value = models[quantile].predict(X_next)[0]
                    predictions[f"q_{quantile}"].append(next_value)
                    recursive_histories[quantile].append(next_value)
            prediction_index.extend(target_day.index)

            history = pd.concat([history, target_day])
            if origin == "rolling":
                history = history.iloc[-window_size:]
            next_observed_day = position + 1

    return pd.DataFrame(predictions, index=prediction_index).sort_index()


def metrics(y_true, predictions, train_set):
    """Calculate MAE, RMSE, MASE, and MedAE for ARIMA, HW, or RF.

    MASE uses the one-step naïve scale from ``train_set`` because scikit-learn
    does not provide its own implementation of this metric.
    """
    y_true = y_true.loc[predictions.index]
    mae = mean_absolute_error(y_true, predictions)
    mase_scale = np.mean(np.abs(np.diff(train_set.to_numpy())))

    if mase_scale == 0:
        raise ValueError("No se puede calcular MASE con una serie de entrenamiento constante.")

    return {
        "MAE": mae,
        "RMSE": np.sqrt(mean_squared_error(y_true, predictions)),
        "MASE": mae / mase_scale,
        "MedAE": median_absolute_error(y_true, predictions),
    }


def plot(y_true, predictions, title="Predictions vs Real Values"):
    """Plot the actual values and predictions."""
    plt.figure(figsize=(12, 5))
    plt.plot(y_true.index, y_true, label="Real", color="black")

    if isinstance(predictions, pd.DataFrame):
        for column in predictions.columns:
            plt.plot(predictions.index, predictions[column], label=column)
    else:
        plt.plot(predictions.index, predictions, label=predictions.name or "Prediction")

    plt.title(title)
    plt.xlabel("Date")
    plt.ylabel("Price")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.show()

def plot_day_of_week(y_true, predictions, day, title=None):
    """Plot actual values and predictions for one selected weekday only.

    Each calendar day is drawn as a separate line segment, so consecutive
    Mondays, Tuesdays, and so on are not joined across the intervening days.
    ``day`` accepts an English or Spanish weekday name, or an integer from
    0 (Monday) to 6 (Sunday).
    """
    if not isinstance(y_true, pd.Series):
        raise TypeError("y_true must be a pandas Series.")
    if not isinstance(predictions, (pd.Series, pd.DataFrame)):
        raise TypeError("predictions must be a pandas Series or DataFrame.")
    if not isinstance(y_true.index, pd.DatetimeIndex) or not isinstance(predictions.index, pd.DatetimeIndex):
        raise TypeError("y_true and predictions must have a DatetimeIndex.")

    weekdays = {
        "monday": 0, "lunes": 0,
        "tuesday": 1, "martes": 1,
        "wednesday": 2, "miercoles": 2, "miércoles": 2,
        "thursday": 3, "jueves": 3,
        "friday": 4, "viernes": 4,
        "saturday": 5, "sabado": 5, "sábado": 5,
        "sunday": 6, "domingo": 6,
    }
    weekday_labels = [
        "Monday", "Tuesday", "Wednesday", "Thursday",
        "Friday", "Saturday", "Sunday",
    ]

    if isinstance(day, str):
        weekday = weekdays.get(day.strip().lower())
        if weekday is None:
            raise ValueError("day must be a weekday name or an integer from 0 to 6.")
    elif isinstance(day, (int, np.integer)) and 0 <= day <= 6:
        weekday = int(day)
    else:
        raise ValueError("day must be a weekday name or an integer from 0 to 6.")

    if not predictions.index.isin(y_true.index).all():
        raise ValueError("y_true must contain every prediction timestamp.")

    actual = y_true.loc[predictions.index]
    selected_mask = predictions.index.dayofweek == weekday
    actual = actual.loc[selected_mask]
    selected_predictions = predictions.loc[selected_mask]

    if actual.empty:
        raise ValueError(f"No {weekday_labels[weekday]} values were found in predictions.")

    plt.figure(figsize=(14, 5))
    actual_label_used = False
    prediction_labels_used = set()
    prediction_colors = ["#2563EB", "#D97706", "#059669", "#9333EA"]

    for _, actual_day in actual.groupby(actual.index.normalize(), sort=True):
        selected_index = actual_day.index

        plt.plot(
            selected_index,
            actual_day,
            color="#1F2937",
            linewidth=1.6,
            label="Actual" if not actual_label_used else None,
        )
        actual_label_used = True

        if isinstance(selected_predictions, pd.DataFrame):
            for position, column in enumerate(selected_predictions.columns):
                plt.plot(
                    selected_index,
                    selected_predictions.loc[selected_index, column],
                    color=prediction_colors[position % len(prediction_colors)],
                    linewidth=1.4,
                    label=column if column not in prediction_labels_used else None,
                )
                prediction_labels_used.add(column)
        else:
            prediction_name = selected_predictions.name or "Prediction"
            plt.plot(
                selected_index,
                selected_predictions.loc[selected_index],
                color=prediction_colors[0],
                linewidth=1.4,
                label=prediction_name if not prediction_labels_used else None,
            )
            prediction_labels_used.add(prediction_name)

    plt.title(title or f"{weekday_labels[weekday]} forecasts")
    plt.xlabel("Date")
    plt.ylabel("Price")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.show()
