import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression

from src.data_preprocessing import (
    aggregate_daily_sales,
    clean_retail_data,
    load_dataset,
)
from src.evaluation import calculate_metrics
from src.feature_engineering import FEATURE_COLUMNS, chronological_split, create_features
from src.forecasting import generate_future_forecast


def sample_transactions():
    return pd.DataFrame({
        "InvoiceNo": ["1", "2", "C3", "4", "5", "5"],
        "StockCode": ["A", "B", "C", "A", "D", "D"],
        "Quantity": [2, 3, -1, 1, 0, 0],
        "InvoiceDate": [
            "2024-01-01", "2024-01-01", "2024-01-02",
            "2024-01-03", "2024-01-04", "2024-01-04",
        ],
        "UnitPrice": [10.0, 4.0, 5.0, 3.0, 2.0, 2.0],
        "CustomerID": [1, 1, 1, 2, 2, 2],
        "Description": ["Item A", "Item B", "Cancelled", "Item A", "Item D", "Item D"],
    })


def test_data_loading(tmp_path):
    frame = sample_transactions()
    path = tmp_path / "sample.csv"
    frame.to_csv(path, index=False)
    loaded = load_dataset(path)
    assert len(loaded) == len(frame)


def test_cleaning_revenue_and_exclusions():
    cleaned, report = clean_retail_data(sample_transactions())
    assert len(cleaned) == 3
    assert cleaned["Revenue"].sum() == 35
    assert report["removed_rows"].sum() >= 3


def test_missing_value_and_daily_aggregation():
    frame = sample_transactions()
    frame.loc[0, "InvoiceDate"] = None
    cleaned, _ = clean_retail_data(frame)
    daily = aggregate_daily_sales(cleaned)
    assert not daily["Date"].isna().any()
    assert len(daily) >= 2


def test_feature_generation_and_rolling_no_future_leakage():
    daily = pd.DataFrame({
        "Date": pd.date_range("2024-01-01", periods=40),
        "sales": np.arange(1, 41, dtype=float),
    })
    featured = create_features(daily)
    row = featured.iloc[30]
    assert row["lag_1"] == 30
    assert row["lag_7"] == 24
    assert row["lag_14"] == 17
    assert row["lag_30"] == 1
    assert row["rolling_7"] == np.mean(np.arange(24, 31, dtype=float))
    assert row["rolling_14"] == np.mean(np.arange(17, 31, dtype=float))
    assert row["rolling_30"] == np.mean(np.arange(1, 31, dtype=float))


def test_chronological_split():
    daily = pd.DataFrame({
        "Date": pd.date_range("2024-01-01", periods=80),
        "sales": np.arange(80, dtype=float),
    })
    train, test = chronological_split(create_features(daily), test_days=30)
    assert train["Date"].max() < test["Date"].min()


def test_metrics_handle_zero_actual():
    metrics = calculate_metrics([0, 100], [10, 90])
    assert metrics["MAE"] == 10
    assert metrics["MAPE"] == 10


def test_recursive_forecast_is_positive_and_chronological():
    daily = pd.DataFrame({
        "Date": pd.date_range("2024-01-01", periods=40),
        "sales": np.linspace(100, 140, 40),
    })
    model = LinearRegression().fit(
        np.arange(40).reshape(-1, 1), daily["sales"].to_numpy()
    )
    # The simple model has no sales feature names, while production forecasting
    # requires a 13-column feature frame. Use the Naive branch for this unit test.
    forecast = generate_future_forecast(None, daily, 14)
    assert len(forecast) == 14
    assert forecast["predicted_sales"].ge(0).all()
    assert forecast["Date"].is_monotonic_increasing


def test_future_features_use_latest_observation_and_prior_windows():
    daily = pd.DataFrame({
        "Date": pd.date_range("2024-01-01", periods=40),
        "sales": np.arange(1, 41, dtype=float),
    })

    class CaptureModel:
        def predict(self, features):
            self.features = features.copy()
            return np.array([50.0])

    model = CaptureModel()
    generate_future_forecast(model, daily, horizon=1)
    features = dict(zip(FEATURE_COLUMNS, model.features[0]))

    assert features["lag_1"] == 40
    assert features["lag_7"] == 34
    assert features["lag_14"] == 27
    assert features["lag_30"] == 11
    assert features["rolling_7"] == np.mean(np.arange(34, 41, dtype=float))
    assert features["rolling_14"] == np.mean(np.arange(27, 41, dtype=float))
    assert features["rolling_30"] == np.mean(np.arange(11, 41, dtype=float))


def test_recursive_forecast_uses_previous_predictions_for_lag_one():
    daily = pd.DataFrame({
        "Date": pd.date_range("2024-01-01", periods=40),
        "sales": np.arange(1, 41, dtype=float),
    })

    class IncrementLagOneModel:
        def __init__(self):
            self.lag_one_values = []

        def predict(self, features):
            lag_one = features[:, FEATURE_COLUMNS.index("lag_1")]
            self.lag_one_values.extend(lag_one.tolist())
            return lag_one + 1

    model = IncrementLagOneModel()
    forecast = generate_future_forecast(model, daily, horizon=3)

    assert forecast["predicted_sales"].tolist() == [41.0, 42.0, 43.0]
    assert model.lag_one_values == [40.0, 41.0, 42.0]
