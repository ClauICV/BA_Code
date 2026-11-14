"""Univariate forecasting functions for use in a notebook.

``train_set`` and ``test_set`` must be pandas Series with an hourly
DatetimeIndex. The test set is used for backtesting: after each daily
prediction, its real values are added to the training window.

Example:
    predictions_arima = arima(train_set, test_set, order=(1, 1, 1))
    predictions_hw = hw(train_set, test_set, seasonal_periods=24)
    predictions_rf = rf(train_set, test_set, lags=[1, 24, 168])
    predictions_lqr = lqr(train_set, test_set, [0.1, 0.5, 0.9], [1, 24, 168])
    predictions_naive = naive(train_set, test_set, lags=24)
"""

"""Implement statsmodels ARIMA and return ``predictions_arima``.

With ``fitting=True``, the model is refitted for every day. With
``False``, it retains the parameters from the first fit.
``origin='fix'`` expands the window, while ``origin='rolling'`` keeps
its initial length.

``horizon_type='weekly'`` forecasts the first seven days of ``test_set``.
``horizon_type='all_weeks'`` forecasts every complete day in ``test_set``.
``horizon_type='day_of_the_week'`` forecasts all dates grouped by weekday.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import QuantileRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, median_absolute_error
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from sktime.forecasting.naive import NaiveForecaster
import matplotlib.dates as mdates


# ============================================================================
# NAIVE FROM SKTIME
# ============================================================================




def naive_sktime(
    train_set,
    test_set,
    lags=24,
    fitting=True,
    origin="fix",
    horizon_type="weekly",
    horizon="expansive_window",
):
    """Forecast with sktime's NaiveForecaster for one or more selected lags.

    ``lags`` accepts one lag as an integer or several lags as a list or tuple.
    A single lag returns a Series named ``predictions_naive_sktime``. Multiple
    lags return a DataFrame with columns named ``naive_sktime_lag_<lag>``.
    The supported lags are 1, 12, 24, 48, and 168 hours.

    ``fitting=True`` creates and fits a new forecaster for every daily origin.
    With ``fitting=False``, a forecaster is fitted once per forecast group and
    receives observed values through ``update(..., update_params=False)``.
    NaiveForecaster has no estimated coefficients, so the two settings produce
    the same forecasts when they see the same observed history.
    """
    if not isinstance(train_set, pd.Series) or not isinstance(test_set, pd.Series):
        raise TypeError("train_set and test_set must be pandas Series.")
    if not isinstance(train_set.index, pd.DatetimeIndex) or not isinstance(test_set.index, pd.DatetimeIndex):
        raise TypeError("train_set and test_set must have a DatetimeIndex.")
    if not train_set.index.is_monotonic_increasing or not test_set.index.is_monotonic_increasing:
        raise ValueError("train_set and test_set must be sorted by timestamp.")
    if train_set.index.has_duplicates or test_set.index.has_duplicates:
        raise ValueError("train_set and test_set must not contain duplicate timestamps.")
    if train_set.isna().any() or test_set.isna().any():
        raise ValueError("train_set and test_set must not contain missing values.")
    if not isinstance(fitting, (bool, np.bool_)):
        raise TypeError("fitting must be a boolean.")
    if horizon != "expansive_window":
        raise ValueError("Only horizon='expansive_window' is implemented.")
    if origin not in ("fix", "rolling"):
        raise ValueError("origin must be 'fix' or 'rolling'.")
    if horizon_type not in ("weekly", "all_weeks", "day_of_the_week"):
        raise ValueError(
            "horizon_type must be 'weekly', 'all_weeks', or 'day_of_the_week'."
        )

    if isinstance(lags, (int, np.integer)) and not isinstance(lags, bool):
        lag_values = [int(lags)]
    else:
        try:
            lag_values = list(lags)
        except TypeError as error:
            raise TypeError("lags must be an integer, list, or tuple.") from error

    allowed_lags = {1, 12, 24, 48, 168}

    if not lag_values:
        raise ValueError("lags must contain at least one value.")
    if any(
        not isinstance(lag, (int, np.integer))
        or isinstance(lag, bool)
        or int(lag) not in allowed_lags
        for lag in lag_values
    ):
        raise ValueError("lags must be selected from 1, 12, 24, 48, and 168.")

    lag_values = [int(lag) for lag in lag_values]

    if len(set(lag_values)) != len(lag_values):
        raise ValueError("lags must not contain duplicate values.")
    if max(lag_values) >= len(train_set):
        raise ValueError("Every lag must be smaller than the training set length.")

    def _prepare_series(values):
        prepared_values = values.astype(float).copy()

        if prepared_values.index.freq is None:
            inferred_frequency = pd.infer_freq(prepared_values.index)

            if inferred_frequency is None:
                raise ValueError(
                    "The time index must be a continuous hourly DatetimeIndex."
                )

            prepared_values = prepared_values.asfreq(inferred_frequency)

        return prepared_values

    train_set = _prepare_series(train_set)
    test_set = _prepare_series(test_set)
    days = [day for _, day in test_set.groupby(test_set.index.normalize(), sort=True)]

    if any(len(day) != 24 for day in days):
        raise ValueError("test_set must contain complete 24-hour days.")

    if horizon_type == "weekly":
        forecast_groups = [list(range(min(7, len(days))))]
    elif horizon_type == "all_weeks":
        forecast_groups = [list(range(len(days)))]
    else:
        forecast_groups = [
            [
                position
                for position, day in enumerate(days)
                if day.index[0].dayofweek == weekday
            ]
            for weekday in range(7)
        ]

    predictions = {lag: [] for lag in lag_values}
    prediction_index = []
    window_size = len(train_set)

    for positions in forecast_groups:
        history = train_set.copy()
        next_observed_day = 0

        if not fitting:
            forecasters = {
                lag: NaiveForecaster(strategy="last", sp=lag).fit(
                    _prepare_series(history)
                )
                for lag in lag_values
            }

        for position in positions:
            for observed_day in days[next_observed_day:position]:
                history = pd.concat([history, observed_day])

                if origin == "rolling":
                    history = history.iloc[-window_size:]

                if not fitting:
                    observed_day = _prepare_series(observed_day)

                    for forecaster in forecasters.values():
                        forecaster.update(observed_day, update_params=False)

            target_day = days[position]

            if fitting:
                forecasters = {
                    lag: NaiveForecaster(strategy="last", sp=lag).fit(
                        _prepare_series(history)
                    )
                    for lag in lag_values
                }

            forecast_horizon = np.arange(1, len(target_day) + 1)

            for lag in lag_values:
                forecast = forecasters[lag].predict(fh=forecast_horizon)
                predictions[lag].extend(np.asarray(forecast, dtype=float))

            prediction_index.extend(target_day.index)

            history = pd.concat([history, target_day])

            if origin == "rolling":
                history = history.iloc[-window_size:]

            if not fitting:
                target_day = _prepare_series(target_day)

                for forecaster in forecasters.values():
                    forecaster.update(target_day, update_params=False)

            next_observed_day = position + 1

    if len(lag_values) == 1:
        return pd.Series(
            predictions[lag_values[0]],
            index=prediction_index,
            name="predictions_naive_sktime",
            dtype=float,
        ).sort_index()

    return pd.DataFrame(
        {f"naive_sktime_lag_{lag}": predictions[lag] for lag in lag_values},
        index=prediction_index,
        dtype=float,
    ).sort_index()

# ============================================================================
# NAIVE
# ============================================================================


def naive(
    train_set,
    test_set,
    lags=24,
    fitting=True,
    origin="fix",
    horizon_type="weekly",
    horizon="expansive_window",
):
    """Implement recursive naive forecasts for one or more selected lags.

    ``lags`` accepts one lag as an integer or several lags as a list or tuple.
    A single lag returns a Series named ``predictions_naive``. Multiple lags
    return a DataFrame whose columns are named ``naive_lag_<lag>``.
    The supported lags are 1, 12, 24, 48, and 168 hours.

    Naive forecasting has no parameters to fit. ``fitting`` is accepted only
    to keep the same call interface as the other forecasting methods and does
    not change the predictions.
    """
    if not isinstance(train_set, pd.Series) or not isinstance(test_set, pd.Series):
        raise TypeError("train_set and test_set must be pandas Series.")
    if not isinstance(train_set.index, pd.DatetimeIndex):
        raise TypeError("train_set must have a DatetimeIndex.")
    if not isinstance(test_set.index, pd.DatetimeIndex):
        raise TypeError("test_set must have a DatetimeIndex.")
    if not isinstance(fitting, (bool, np.bool_)):
        raise TypeError("fitting must be a boolean.")
    if horizon != "expansive_window":
        raise ValueError("Only horizon='expansive_window' is implemented.")
    if origin not in ("fix", "rolling"):
        raise ValueError("origin must be 'fix' or 'rolling'.")
    if horizon_type not in ("weekly", "all_weeks", "day_of_the_week"):
        raise ValueError(
            "horizon_type must be 'weekly', 'all_weeks', or 'day_of_the_week'."
        )

    if isinstance(lags, (int, np.integer)) and not isinstance(lags, bool):
        lag_values = [int(lags)]
    else:
        try:
            lag_values = list(lags)
        except TypeError as error:
            raise TypeError("lags must be an integer, list, or tuple.") from error

    allowed_lags = {1, 12, 24, 48, 168}

    if not lag_values:
        raise ValueError("lags must contain at least one value.")

    if any(
        not isinstance(lag, (int, np.integer))
        or isinstance(lag, bool)
        or int(lag) not in allowed_lags
        for lag in lag_values
    ):
        raise ValueError(
            "lags must be selected from 1, 12, 24, 48, and 168."
        )

    lag_values = [int(lag) for lag in lag_values]

    if len(set(lag_values)) != len(lag_values):
        raise ValueError("lags must not contain duplicate values.")

    if max(lag_values) >= len(train_set):
        raise ValueError(
            "Every lag must be smaller than the training set length."
        )

    train_set = train_set.astype(float).copy()
    test_set = test_set.astype(float).copy()

    days = [
        day
        for _, day in test_set.groupby(
            test_set.index.normalize(),
            sort=True,
        )
    ]

    if any(len(day) != 24 for day in days):
        raise ValueError("test_set must contain complete 24-hour days.")

    if horizon_type == "weekly":
        forecast_groups = [list(range(min(7, len(days))))]

    elif horizon_type == "all_weeks":
        forecast_groups = [list(range(len(days)))]

    else:
        forecast_groups = [
            [
                position
                for position, day in enumerate(days)
                if day.index[0].dayofweek == weekday
            ]
            for weekday in range(7)
        ]

    predictions = {lag: [] for lag in lag_values}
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

            recursive_histories = {
                lag: list(history)
                for lag in lag_values
            }

            for _ in range(len(target_day)):
                for lag in lag_values:
                    next_value = recursive_histories[lag][-lag]

                    predictions[lag].append(next_value)
                    recursive_histories[lag].append(next_value)

            prediction_index.extend(target_day.index)

            history = pd.concat([history, target_day])

            if origin == "rolling":
                history = history.iloc[-window_size:]

            next_observed_day = position + 1

    if len(lag_values) == 1:
        return pd.Series(
            predictions[lag_values[0]],
            index=prediction_index,
            name="predictions_naive",
            dtype=float,
        ).sort_index()

    return pd.DataFrame(
        {
            f"naive_lag_{lag}": predictions[lag]
            for lag in lag_values
        },
        index=prediction_index,
        dtype=float,
    ).sort_index()


# ============================================================================
# ARIMA
# ============================================================================


def arima(
    train_set,
    test_set,
    order,
    fitting=True,
    origin="fix",
    horizon_type="weekly",
    horizon="expansive_window",
):
    """Implement statsmodels ARIMA and return predictions_arima.

    With fitting=True, the model is refitted for every daily forecast origin.
    With fitting=False, it retains the parameters from the first fit.
    origin='fix' expands the history, while origin='rolling' keeps the
    original training-window length.
    """
    if not isinstance(train_set, pd.Series) or not isinstance(test_set, pd.Series):
        raise TypeError("train_set and test_set must be pandas Series.")
    if not isinstance(train_set.index, pd.DatetimeIndex):
        raise TypeError("train_set must have a DatetimeIndex.")
    if not isinstance(test_set.index, pd.DatetimeIndex):
        raise TypeError("test_set must have a DatetimeIndex.")
    if not isinstance(fitting, (bool, np.bool_)):
        raise TypeError("fitting must be a boolean.")
    if horizon != "expansive_window":
        raise ValueError("Only horizon='expansive_window' is implemented.")
    if origin not in ("fix", "rolling"):
        raise ValueError("origin must be 'fix' or 'rolling'.")
    if horizon_type not in ("weekly", "all_weeks", "day_of_the_week"):
        raise ValueError(
            "horizon_type must be 'weekly', 'all_weeks', or 'day_of_the_week'."
        )

    train_set = train_set.astype(float).copy()
    test_set = test_set.astype(float).copy()

    days = [
        day
        for _, day in test_set.groupby(
            test_set.index.normalize(),
            sort=True,
        )
    ]

    if any(len(day) != 24 for day in days):
        raise ValueError("test_set must contain complete 24-hour days.")

    if horizon_type == "weekly":
        forecast_groups = [list(range(min(7, len(days))))]

    elif horizon_type == "all_weeks":
        forecast_groups = [list(range(len(days)))]

    else:
        forecast_groups = [
            [
                position
                for position, day in enumerate(days)
                if day.index[0].dayofweek == weekday
            ]
            for weekday in range(7)
        ]

    if not fitting:
        first_result = ARIMA(
            train_set,
            order=order,
        ).fit()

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
                result = ARIMA(
                    history,
                    order=order,
                ).fit()
            else:
                result = first_result.apply(
                    history,
                    refit=False,
                )

            predictions.extend(
                result.forecast(steps=len(target_day))
            )
            prediction_index.extend(target_day.index)

            history = pd.concat([history, target_day])

            if origin == "rolling":
                history = history.iloc[-window_size:]

            next_observed_day = position + 1

    return pd.Series(
        predictions,
        index=prediction_index,
        name="predictions_arima",
        dtype=float,
    ).sort_index()





# ============================================================================
# HOLT WINTERS
# ============================================================================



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
    if horizon_type not in (
    "weekly",
    "all_weeks",
    "day_of_the_week",
):
       raise ValueError(
        "horizon_type must be 'weekly', 'all_weeks', or 'day_of_the_week'."
    )
    if len(train_set) < 2 * seasonal_periods:
        raise ValueError("Holt-Winters necesita dos ciclos estacionales en train_set.")

    train_set = train_set.astype(float).copy()
    test_set = test_set.astype(float).copy()
    days = [day for _, day in test_set.groupby(test_set.index.normalize(), sort=True)]
    if any(len(day) != 24 for day in days):
        raise ValueError("test_set debe contener días completos de 24 horas.")

    if horizon_type == "weekly":
        forecast_groups = [list(range(min(7, len(days))))]

    elif horizon_type == "all_weeks":
        forecast_groups = [list(range(len(days)))]
        
    else:
        forecast_groups = [
        [
            position
            for position, day in enumerate(days)
            if day.index[0].dayofweek == weekday
        ]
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


# ============================================================================
# RANDOM FOREST 
# ============================================================================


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
    if horizon_type not in (
    "weekly",
    "all_weeks",
    "day_of_the_week",
):
        raise ValueError(
        "horizon_type must be 'weekly', 'all_weeks', or 'day_of_the_week'."
    )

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

    elif horizon_type == "all_weeks":
        forecast_groups = [list(range(len(days)))]
        
    else:
        forecast_groups = [
        [
            position
            for position, day in enumerate(days)
            if day.index[0].dayofweek == weekday
        ]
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

# ============================================================================
# LINEAR QUANTILE REGRESSION
# ============================================================================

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
    if horizon_type not in (
    "weekly",
    "all_weeks",
    "day_of_the_week",
):
        raise ValueError(
        "horizon_type must be 'weekly', 'all_weeks', or 'day_of_the_week'."
    )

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

    elif horizon_type == "all_weeks":
        forecast_groups = [list(range(len(days)))]
        
    else:
        forecast_groups = [
        [
            position
            for position, day in enumerate(days)
            if day.index[0].dayofweek == weekday
        ]
        for weekday in range(7)
    ]

 #   if horizon_type == "weekly":
 #     forecast_groups = [list(range(min(7, len(days))))]
 #   else:
 #       forecast_groups = [
 #           [position for position, day in enumerate(days) if day.index[0].dayofweek == weekday]
 #           for weekday in range(7)
 #       ]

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


# ============================================================================
# METRICS 
# ============================================================================



def metrics(y_true, predictions, train_set=None):
    """Calculate MAE, RMSE, and MedAE for point forecasts."""
    y_true = y_true.loc[predictions.index]

    return {
        "MAE": mean_absolute_error(y_true, predictions),
        "RMSE": np.sqrt(mean_squared_error(y_true, predictions)),
        "MedAE": median_absolute_error(y_true, predictions),
    }



# ============================================================================
# PLOTTING
# ============================================================================

def plot(
    y_true,
    predictions,
    title=None,
    actual_color="#6D28D9",
    prediction_color="#16A34A",
    prediction_colors=None,
):
    """Plot actual values and forecasts with high-contrast colours."""
    if not isinstance(y_true, pd.Series):
        raise TypeError("y_true must be a pandas Series.")
    if not isinstance(predictions, (pd.Series, pd.DataFrame)):
        raise TypeError("predictions must be a pandas Series or DataFrame.")
    if not isinstance(y_true.index, pd.DatetimeIndex):
        raise TypeError("y_true must have a DatetimeIndex.")
    if not isinstance(predictions.index, pd.DatetimeIndex):
        raise TypeError("predictions must have a DatetimeIndex.")
    if not predictions.index.isin(y_true.index).all():
        raise ValueError("y_true must contain every prediction timestamp.")

    if prediction_colors is None:
        prediction_colors = [
            "#16A34A",
            "#F97316",
            "#0284C7",
            "#DC2626",
            "#CA8A04",
            "#0F766E",
            "#9333EA",
            "#DB2777",
            "#0891B2",
            "#65A30D",
            "#92400E",
            "#475569",
        ]

    predictions = predictions.sort_index()
    actual = y_true.loc[predictions.index].sort_index()

    plt.figure(figsize=(14, 6))

    plt.plot(
        actual.index,
        actual.to_numpy(),
        color=actual_color,
        linewidth=2.0,
        label="Actual",
        zorder=3,
    )

    if isinstance(predictions, pd.DataFrame):
        for position, column in enumerate(predictions.columns):
            plt.plot(
                predictions.index,
                predictions[column].to_numpy(),
                color=prediction_colors[position % len(prediction_colors)],
                linewidth=1.6,
                label=column,
                zorder=2,
            )
    else:
        plt.plot(
            predictions.index,
            predictions.to_numpy(),
            color=prediction_color,
            linewidth=1.8,
            label="Forecast",
            zorder=2,
        )

    plt.title(title or "Actual values and forecasts")
    plt.xlabel("Date")
    plt.ylabel("Price (€/MWh)")

    axis = plt.gca()
    axis.xaxis.set_major_locator(mdates.DayLocator(interval=1))
    axis.xaxis.set_major_formatter(
        mdates.DateFormatter("%a\n%d-%m-%Y", tz=actual.index.tz)
    )

    plt.xticks(rotation=45, ha="right")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()

# ============================================================================
# PLOTTING BY DAY OF THE WEEK
# ============================================================================


def plot_day_of_week(
    y_true,
    predictions,
    day,
    title=None,
    actual_color="#6D28D9",
    prediction_color="#16A34A",
    prediction_colors=None,
):
    """Plot one weekday continuously with actual and forecast values.

    The selected weekday observations are concatenated on a continuous axis.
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

    x_values = np.arange(len(actual))
    day_starts = np.flatnonzero(~actual.index.normalize().duplicated())
    date_labels = actual.index[day_starts].strftime("%d-%m-%Y")

    plt.figure(figsize=(15, 6))

    plt.plot(
        x_values,
        actual.to_numpy(),
        color=actual_color,
        linewidth=1.6,
        label="Actual",
    )

    if isinstance(selected_predictions, pd.DataFrame):
        if prediction_colors is None:
            prediction_colors = [
                "#16A34A",
                "#F97316",
                "#0284C7",
                "#DC2626",
                "#CA8A04",
                "#0F766E",
                "#9333EA",
                "#DB2777",
                "#0891B2",
                "#65A30D",
                "#92400E",
                "#475569",
            ]

        for position, column in enumerate(selected_predictions.columns):
            plt.plot(
                x_values,
                selected_predictions[column].to_numpy(),
                color=prediction_colors[position % len(prediction_colors)],
                linewidth=1.4,
                label=column,
            )
    else:
        plt.plot(
            x_values,
            selected_predictions.to_numpy(),
            color=prediction_color,
            linewidth=1.6,
            label=selected_predictions.name or "Forecast",
        )

    plt.xticks(day_starts, date_labels, rotation=45, ha="right")
    plt.title(title or f"{weekday_labels[weekday]} forecasts")
    plt.xlabel(f"Date — {weekday_labels[weekday]}s only")
    plt.ylabel("Price (€/MWh)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()


# ============================================================================
# METRICS FOR QUANTILE FORECASTS
# ============================================================================



def metrics_lqr(y_true, predictions, lower_quantile=None, upper_quantile=None):
    """Evaluate quantile forecasts with point and interval metrics."""
    if not isinstance(y_true, pd.Series):
        raise TypeError("y_true must be a pandas Series.")
    if not isinstance(predictions, pd.DataFrame):
        raise TypeError("predictions must be a pandas DataFrame.")
    if not predictions.index.isin(y_true.index).all():
        raise ValueError("y_true must contain every prediction timestamp.")

    columns_by_quantile = {}

    for column in predictions.columns:
        try:
            quantile = float(str(column).replace("q_", "", 1))
        except ValueError as error:
            raise ValueError(
                "Prediction columns must use names such as q_0.1 or q_0.5."
            ) from error

        if not 0 < quantile < 1:
            raise ValueError("Quantiles must be strictly between 0 and 1.")
        if quantile in columns_by_quantile:
            raise ValueError("Each quantile must appear only once.")

        columns_by_quantile[quantile] = column

    actual = y_true.loc[predictions.index].astype(float)
    evaluated_predictions = predictions.astype(float)

    if actual.isna().any() or evaluated_predictions.isna().any().any():
        raise ValueError("y_true and predictions must not contain missing values.")

    results = {}

    for quantile in sorted(columns_by_quantile):
        column = columns_by_quantile[quantile]
        errors = actual.to_numpy() - evaluated_predictions[column].to_numpy()

        results[f"PinballLoss_q_{quantile:.2f}"] = float(
            np.mean(np.maximum(quantile * errors, (quantile - 1) * errors))
        )

    if 0.5 in columns_by_quantile:
        median_column = columns_by_quantile[0.5]
        median_errors = actual.to_numpy() - evaluated_predictions[
            median_column
        ].to_numpy()
        absolute_median_errors = np.abs(median_errors)

        results["MAE_q_0.50"] = float(np.mean(absolute_median_errors))
        results["RMSE_q_0.50"] = float(np.sqrt(np.mean(median_errors**2)))
        results["MedAE_q_0.50"] = float(np.median(absolute_median_errors))

    if (
        lower_quantile is None
        and upper_quantile is None
        and len(columns_by_quantile) >= 2
    ):
        lower_quantile = min(columns_by_quantile)
        upper_quantile = max(columns_by_quantile)
    elif (lower_quantile is None) != (upper_quantile is None):
        raise ValueError(
            "lower_quantile and upper_quantile must be provided together."
        )

    if lower_quantile is not None:
        lower_quantile = float(lower_quantile)
        upper_quantile = float(upper_quantile)

        if lower_quantile not in columns_by_quantile:
            raise ValueError("The selected lower quantile is not available.")
        if upper_quantile not in columns_by_quantile:
            raise ValueError("The selected upper quantile is not available.")
        if lower_quantile >= upper_quantile:
            raise ValueError(
                "lower_quantile must be smaller than upper_quantile."
            )

        lower = evaluated_predictions[columns_by_quantile[lower_quantile]]
        upper = evaluated_predictions[columns_by_quantile[upper_quantile]]

        empirical_coverage = np.mean(
            (actual.to_numpy() >= lower.to_numpy())
            & (actual.to_numpy() <= upper.to_numpy())
        )
        nominal_coverage = upper_quantile - lower_quantile
        interval_width = np.mean(upper.to_numpy() - lower.to_numpy())
        crossing_rate = np.mean(lower.to_numpy() > upper.to_numpy())
        interval_name = f"{lower_quantile:.2f}_{upper_quantile:.2f}"

        results[f"NominalCoverage_{interval_name}"] = float(nominal_coverage)
        results[f"EmpiricalCoverage_{interval_name}"] = float(
            empirical_coverage
        )
        results[f"CoverageError_{interval_name}"] = float(
            empirical_coverage - nominal_coverage
        )
        results[f"MeanIntervalWidth_{interval_name}"] = float(interval_width)
        results[f"QuantileCrossingRate_{interval_name}"] = float(
            crossing_rate
        )

    return results
