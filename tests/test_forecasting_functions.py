"""Behavior tests for forecasting_functions without external ML packages."""

import ast
import importlib.util
import sys
import types
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "src" / "ba_code" / "forecasting_functions.py"


class Recorder:
    """Keep every call made to a fake forecasting dependency."""

    def reset(self):
        self.arima_fit_histories = []
        self.arima_apply_histories = []
        self.arima_forecast_histories = []
        self.hw_initializations = []
        self.hw_fit_calls = []
        self.rf_fit_calls = []
        self.rf_predict_calls = []
        self.lqr_fit_calls = []
        self.lqr_predict_calls = []
        self.figure_calls = []
        self.plot_calls = []
        self.title_calls = []
        self.show_calls = 0


RECORDER = Recorder()


class FakeArimaResult:
    def __init__(self, history):
        self.history = pd.Series(history).copy()

    def apply(self, history, refit=False):
        if refit:
            raise AssertionError("The no-refit path must use refit=False.")
        history = pd.Series(history).copy()
        RECORDER.arima_apply_histories.append(history)
        return FakeArimaResult(history)

    def forecast(self, steps):
        RECORDER.arima_forecast_histories.append(self.history.copy())
        return np.repeat(self.history.iloc[-1], steps)


class FakeARIMA:
    def __init__(self, history, order):
        self.history = pd.Series(history).copy()
        self.order = order

    def fit(self):
        RECORDER.arima_fit_histories.append(self.history.copy())
        return FakeArimaResult(self.history)


class FakeHoltWintersResult:
    def __init__(self, history):
        self.history = pd.Series(history).copy()
        self.params = {
            "initial_level": float(self.history.iloc[0]),
            "initial_trend": 0.0,
            "initial_seasons": np.zeros(24),
            "smoothing_level": 0.5,
            "smoothing_trend": 0.2,
            "smoothing_seasonal": 0.1,
        }

    def forecast(self, steps):
        return np.repeat(self.history.iloc[-1], steps)


class FakeExponentialSmoothing:
    def __init__(self, history, **kwargs):
        self.history = pd.Series(history).copy()
        self.kwargs = kwargs
        RECORDER.hw_initializations.append((self.history.copy(), kwargs.copy()))

    def fit(self, **kwargs):
        RECORDER.hw_fit_calls.append((self.history.copy(), kwargs.copy()))
        return FakeHoltWintersResult(self.history)


class FakeRandomForestRegressor:
    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def fit(self, X, y):
        RECORDER.rf_fit_calls.append((np.asarray(X).copy(), np.asarray(y).copy()))
        return self

    def predict(self, X):
        X = np.asarray(X).copy()
        RECORDER.rf_predict_calls.append(X)
        return X[:, 0] + 1.0


class FakeQuantileRegressor:
    def __init__(self, quantile, **kwargs):
        self.quantile = quantile
        self.kwargs = kwargs

    def fit(self, X, y):
        RECORDER.lqr_fit_calls.append((self.quantile, np.asarray(X).copy(), np.asarray(y).copy()))
        return self

    def predict(self, X):
        X = np.asarray(X).copy()
        RECORDER.lqr_predict_calls.append((self.quantile, X))
        return X[:, 0] + self.quantile


def fake_mean_absolute_error(y_true, predictions):
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(predictions))))


def fake_mean_squared_error(y_true, predictions):
    return float(np.mean((np.asarray(y_true) - np.asarray(predictions)) ** 2))


def fake_median_absolute_error(y_true, predictions):
    return float(np.median(np.abs(np.asarray(y_true) - np.asarray(predictions))))


def fake_figure(*args, **kwargs):
    RECORDER.figure_calls.append((args, kwargs))


def fake_plot(*args, **kwargs):
    RECORDER.plot_calls.append((args, kwargs))


def fake_title(*args, **kwargs):
    RECORDER.title_calls.append((args, kwargs))


def fake_show(*args, **kwargs):
    RECORDER.show_calls += 1


def install_fake_dependencies():
    """Install fake modules before importing the module under test."""
    sklearn = types.ModuleType("sklearn")
    sklearn_ensemble = types.ModuleType("sklearn.ensemble")
    sklearn_linear_model = types.ModuleType("sklearn.linear_model")
    sklearn_metrics = types.ModuleType("sklearn.metrics")
    statsmodels = types.ModuleType("statsmodels")
    statsmodels_tsa = types.ModuleType("statsmodels.tsa")
    statsmodels_arima = types.ModuleType("statsmodels.tsa.arima")
    statsmodels_arima_model = types.ModuleType("statsmodels.tsa.arima.model")
    statsmodels_holtwinters = types.ModuleType("statsmodels.tsa.holtwinters")
    matplotlib = types.ModuleType("matplotlib")
    pyplot = types.ModuleType("matplotlib.pyplot")

    sklearn_ensemble.RandomForestRegressor = FakeRandomForestRegressor
    sklearn_linear_model.QuantileRegressor = FakeQuantileRegressor
    sklearn_metrics.mean_absolute_error = fake_mean_absolute_error
    sklearn_metrics.mean_squared_error = fake_mean_squared_error
    sklearn_metrics.median_absolute_error = fake_median_absolute_error
    statsmodels_arima_model.ARIMA = FakeARIMA
    statsmodels_holtwinters.ExponentialSmoothing = FakeExponentialSmoothing
    pyplot.figure = fake_figure
    pyplot.plot = fake_plot
    pyplot.title = fake_title
    pyplot.xlabel = lambda *args, **kwargs: None
    pyplot.ylabel = lambda *args, **kwargs: None
    pyplot.legend = lambda *args, **kwargs: None
    pyplot.grid = lambda *args, **kwargs: None
    pyplot.show = fake_show

    sys.modules.update(
        {
            "sklearn": sklearn,
            "sklearn.ensemble": sklearn_ensemble,
            "sklearn.linear_model": sklearn_linear_model,
            "sklearn.metrics": sklearn_metrics,
            "statsmodels": statsmodels,
            "statsmodels.tsa": statsmodels_tsa,
            "statsmodels.tsa.arima": statsmodels_arima,
            "statsmodels.tsa.arima.model": statsmodels_arima_model,
            "statsmodels.tsa.holtwinters": statsmodels_holtwinters,
            "matplotlib": matplotlib,
            "matplotlib.pyplot": pyplot,
        }
    )


def load_module_under_test():
    """Load a fresh module after replacing unavailable external packages."""
    install_fake_dependencies()
    sys.modules.pop("forecasting_functions", None)
    specification = importlib.util.spec_from_file_location("forecasting_functions", MODULE_PATH)
    module = importlib.util.module_from_spec(specification)
    sys.modules["forecasting_functions"] = module
    specification.loader.exec_module(module)
    return module


class ForecastingFunctionsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = load_module_under_test()

    def setUp(self):
        RECORDER.reset()
        train_index = pd.date_range("2024-01-01", periods=24 * 14, freq="h")
        test_index = pd.date_range(train_index[-1] + pd.Timedelta(hours=1), periods=24 * 14, freq="h")
        self.train_set = pd.Series(np.arange(len(train_index), dtype=float), index=train_index)
        self.test_set = pd.Series(
            np.arange(len(train_index), len(train_index) + len(test_index), dtype=float),
            index=test_index,
        )

    def test_module_defines_only_the_six_requested_functions(self):
        tree = ast.parse(MODULE_PATH.read_text(encoding="utf-8"))
        functions = [node.name for node in tree.body if isinstance(node, ast.FunctionDef)]
        self.assertEqual(functions, ["arima", "hw", "rf", "lqr", "metrics", "plot"])

    def test_arima_weekly_refit_uses_the_first_week_and_an_expanding_window(self):
        predictions = self.module.arima(
            self.train_set,
            self.test_set,
            order=(1, 0, 0),
            fitting=True,
            origin="fix",
            horizon_type="weekly",
        )

        self.assertEqual(predictions.name, "predictions_arima")
        self.assertTrue(predictions.index.equals(self.test_set.index[: 24 * 7]))
        self.assertEqual(len(predictions), 24 * 7)
        self.assertEqual([len(history) for history in RECORDER.arima_fit_histories], [336 + 24 * day for day in range(7)])
        np.testing.assert_array_equal(predictions.iloc[::24].to_numpy(), [335 + 24 * day for day in range(7)])

    def test_arima_rolling_keeps_the_window_length_and_moves_its_start(self):
        self.module.arima(
            self.train_set,
            self.test_set,
            order=(1, 0, 0),
            fitting=True,
            origin="rolling",
        )

        histories = RECORDER.arima_fit_histories
        self.assertEqual([len(history) for history in histories], [len(self.train_set)] * 7)
        self.assertEqual(
            [history.index[0] for history in histories],
            [self.train_set.index[24 * day] for day in range(7)],
        )

    def test_arima_without_refitting_reuses_the_initial_fit(self):
        self.module.arima(self.train_set, self.test_set, order=(1, 0, 0), fitting=False)

        self.assertEqual(len(RECORDER.arima_fit_histories), 1)
        self.assertEqual(len(RECORDER.arima_apply_histories), 7)
        self.assertEqual([len(history) for history in RECORDER.arima_apply_histories], [336 + 24 * day for day in range(7)])

    def test_arima_day_of_the_week_covers_every_day_without_future_data(self):
        predictions = self.module.arima(
            self.train_set,
            self.test_set,
            order=(1, 0, 0),
            fitting=True,
            horizon_type="day_of_the_week",
        )

        self.assertTrue(predictions.index.equals(self.test_set.index))
        self.assertEqual(len(RECORDER.arima_fit_histories), 14)
        np.testing.assert_array_equal(predictions.iloc[::24].to_numpy(), [335 + 24 * day for day in range(14)])
        self.assertEqual(RECORDER.arima_fit_histories[0].index[-1], self.train_set.index[-1])
        self.assertEqual(RECORDER.arima_fit_histories[1].index[-1], self.test_set.index[24 * 7 - 1])
        self.assertEqual(RECORDER.arima_fit_histories[2].index[-1], self.test_set.index[23])

    def test_arima_day_of_the_week_uses_exactly_the_past_available_at_every_origin(self):
        extra_index = pd.date_range(self.test_set.index[-1] + pd.Timedelta(hours=1), periods=24 * 7, freq="h")
        long_test_set = pd.concat(
            [
                self.test_set,
                pd.Series(np.arange(672, 672 + len(extra_index), dtype=float), index=extra_index),
            ]
        )

        self.module.arima(
            self.train_set,
            long_test_set,
            order=(1, 0, 0),
            fitting=True,
            origin="fix",
            horizon_type="day_of_the_week",
        )

        expected_positions = [weekday + 7 * week for weekday in range(7) for week in range(3)]
        self.assertEqual(len(RECORDER.arima_fit_histories), len(expected_positions))
        for position, history in zip(expected_positions, RECORDER.arima_fit_histories):
            expected_history = pd.concat([self.train_set, long_test_set.iloc[: 24 * position]])
            self.assertTrue(history.equals(expected_history))

    def test_holt_winters_without_refitting_uses_known_states_and_fixed_smoothing(self):
        predictions = self.module.hw(
            self.train_set,
            self.test_set,
            seasonal_periods=24,
            fitting=False,
            origin="rolling",
        )

        self.assertTrue(predictions.index.equals(self.test_set.index[: 24 * 7]))
        self.assertEqual(len(RECORDER.hw_initializations), 8)
        self.assertEqual(len(RECORDER.hw_fit_calls), 8)
        self.assertTrue(RECORDER.hw_fit_calls[0][1]["optimized"])
        self.assertTrue(all(call[1]["optimized"] is False for call in RECORDER.hw_fit_calls[1:]))
        for _, kwargs in RECORDER.hw_initializations[1:]:
            self.assertEqual(kwargs["initialization_method"], "known")
            self.assertIn("initial_level", kwargs)
            self.assertIn("initial_trend", kwargs)
            self.assertIn("initial_seasonal", kwargs)
        self.assertEqual([len(history) for history, _ in RECORDER.hw_fit_calls[1:]], [336] * 7)

    def test_holt_winters_refits_with_optimization_for_each_weekly_day(self):
        predictions = self.module.hw(
            self.train_set,
            self.test_set,
            seasonal_periods=24,
            fitting=True,
            origin="fix",
        )

        self.assertTrue(predictions.index.equals(self.test_set.index[: 24 * 7]))
        self.assertEqual(len(RECORDER.hw_fit_calls), 7)
        self.assertTrue(all(call[1]["optimized"] is True for call in RECORDER.hw_fit_calls))
        self.assertEqual([len(history) for history, _ in RECORDER.hw_fit_calls], [336 + 24 * day for day in range(7)])

    def test_random_forest_refits_and_uses_recursive_lags(self):
        predictions = self.module.rf(
            self.train_set,
            self.test_set,
            lags=[1],
            fitting=True,
            origin="fix",
        )

        self.assertEqual(len(RECORDER.rf_fit_calls), 7)
        self.assertEqual([len(y) for _, y in RECORDER.rf_fit_calls], [335 + 24 * day for day in range(7)])
        np.testing.assert_array_equal(predictions.iloc[:48].to_numpy(), np.arange(336, 384, dtype=float))

    def test_random_forest_without_refitting_fits_once(self):
        self.module.rf(self.train_set, self.test_set, lags=[1], fitting=False)
        self.assertEqual(len(RECORDER.rf_fit_calls), 1)
        self.assertEqual(len(RECORDER.rf_predict_calls), 24 * 7)

    def test_random_forest_uses_real_test_values_before_the_next_daily_forecast(self):
        observed_test_set = pd.Series(
            np.arange(10_000, 10_000 + len(self.test_set), dtype=float),
            index=self.test_set.index,
        )
        predictions = self.module.rf(self.train_set, observed_test_set, lags=[1], fitting=False)

        self.assertEqual(predictions.iloc[0], 336.0)
        self.assertEqual(predictions.iloc[23], 359.0)
        self.assertEqual(predictions.iloc[24], 10_024.0)

    def test_linear_quantile_regression_returns_one_column_per_quantile(self):
        predictions = self.module.lqr(
            self.train_set,
            self.test_set,
            quantiles=[0.1, 0.5],
            lags=[1],
            fitting=False,
        )

        self.assertTrue(predictions.index.equals(self.test_set.index[: 24 * 7]))
        self.assertEqual(list(predictions.columns), ["q_0.1", "q_0.5"])
        self.assertEqual(len(RECORDER.lqr_fit_calls), 2)
        self.assertAlmostEqual(predictions.iloc[0, 0], 335.1)
        self.assertAlmostEqual(predictions.iloc[1, 0], 335.2)
        self.assertAlmostEqual(predictions.iloc[0, 1], 335.5)

    def test_linear_quantile_regression_refits_once_per_quantile_and_day(self):
        self.module.lqr(
            self.train_set,
            self.test_set,
            quantiles=[0.1, 0.5],
            lags=[1],
            fitting=True,
        )
        self.assertEqual(len(RECORDER.lqr_fit_calls), 2 * 7)

    def test_linear_quantile_regression_uses_real_test_values_before_the_next_daily_forecast(self):
        observed_test_set = pd.Series(
            np.arange(10_000, 10_000 + len(self.test_set), dtype=float),
            index=self.test_set.index,
        )
        predictions = self.module.lqr(
            self.train_set,
            observed_test_set,
            quantiles=[0.1],
            lags=[1],
            fitting=False,
        )

        self.assertAlmostEqual(predictions.iloc[0, 0], 335.1)
        self.assertAlmostEqual(predictions.iloc[23, 0], 337.4)
        self.assertAlmostEqual(predictions.iloc[24, 0], 10_023.1)

    def test_day_of_the_week_returns_all_dates_for_every_model(self):
        predictions = [
            self.module.arima(
                self.train_set,
                self.test_set,
                order=(1, 0, 0),
                fitting=False,
                horizon_type="day_of_the_week",
            ),
            self.module.hw(
                self.train_set,
                self.test_set,
                seasonal_periods=24,
                fitting=False,
                horizon_type="day_of_the_week",
            ),
            self.module.rf(
                self.train_set,
                self.test_set,
                lags=[1],
                fitting=False,
                horizon_type="day_of_the_week",
            ),
            self.module.lqr(
                self.train_set,
                self.test_set,
                quantiles=[0.5],
                lags=[1],
                fitting=False,
                horizon_type="day_of_the_week",
            ),
        ]

        for result in predictions:
            self.assertTrue(result.index.equals(self.test_set.index))
            self.assertEqual(len(result), len(self.test_set))

    def test_metrics_match_the_expected_values(self):
        index = pd.date_range("2024-02-01", periods=4, freq="h")
        y_true = pd.Series([1.0, 2.0, 3.0, 4.0], index=index)
        predictions = pd.Series([1.0, 3.0, 2.0, 6.0], index=index)
        train_set = pd.Series([0.0, 1.0, 2.0, 3.0], index=pd.date_range("2024-01-01", periods=4, freq="h"))

        result = self.module.metrics(y_true, predictions, train_set)

        self.assertEqual(result["MAE"], 1.0)
        self.assertAlmostEqual(result["RMSE"], np.sqrt(1.5))
        self.assertEqual(result["MASE"], 1.0)
        self.assertEqual(result["MedAE"], 1.0)

    def test_metrics_rejects_a_constant_training_series_for_mase(self):
        index = pd.date_range("2024-02-01", periods=2, freq="h")
        y_true = pd.Series([1.0, 2.0], index=index)
        predictions = pd.Series([1.0, 1.0], index=index)
        train_set = pd.Series([3.0, 3.0], index=pd.date_range("2024-01-01", periods=2, freq="h"))

        with self.assertRaises(ValueError):
            self.module.metrics(y_true, predictions, train_set)

    def test_metrics_aligns_the_actual_values_to_the_prediction_index(self):
        full_index = pd.date_range("2024-02-01", periods=4, freq="h")
        y_true = pd.Series([0.0, 1.0, 2.0, 3.0], index=full_index)
        predictions = pd.Series([0.0, 4.0], index=full_index[[1, 3]])
        train_set = pd.Series([0.0, 1.0, 2.0], index=pd.date_range("2024-01-01", periods=3, freq="h"))

        result = self.module.metrics(y_true, predictions, train_set)

        self.assertEqual(result["MAE"], 1.0)

    def test_plot_draws_the_actual_series_every_prediction_and_shows_the_figure(self):
        predictions = pd.DataFrame(
            {"q_0.1": self.test_set.iloc[:24], "q_0.5": self.test_set.iloc[:24] + 1},
            index=self.test_set.index[:24],
        )

        self.module.plot(self.test_set, predictions, title="Forecast comparison")

        self.assertEqual(len(RECORDER.figure_calls), 1)
        self.assertEqual(len(RECORDER.plot_calls), 3)
        self.assertEqual(RECORDER.title_calls[0][0][0], "Forecast comparison")
        self.assertEqual(RECORDER.show_calls, 1)

    def test_invalid_configuration_and_incomplete_days_raise_errors(self):
        with self.assertRaises(ValueError):
            self.module.arima(self.train_set, self.test_set, order=(1, 0, 0), origin="invalid")
        with self.assertRaises(ValueError):
            self.module.rf(self.train_set, self.test_set, lags=[0])
        with self.assertRaises(ValueError):
            self.module.arima(self.train_set, self.test_set.iloc[:-1], order=(1, 0, 0))


if __name__ == "__main__":
    unittest.main(verbosity=2)
