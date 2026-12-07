"""Forecast model training and comparison."""

from pathlib import Path
import joblib

import pandas as pd
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.linear_model import LinearRegression

from .evaluation import calculate_metrics
from .feature_engineering import FEATURE_COLUMNS, make_feature_matrix
from .forecasting import generate_future_forecast


RANDOM_STATE = 42


def build_models() -> dict:
    return {
        "Naive": None,
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=200, min_samples_leaf=2, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "Extra Trees": ExtraTreesRegressor(
            n_estimators=200, min_samples_leaf=2, random_state=RANDOM_STATE, n_jobs=-1
        ),
    }


def train_and_evaluate(train: pd.DataFrame, test: pd.DataFrame) -> tuple[dict, dict, object, str]:
    """Train eligible models and return metrics, fitted models, and the selected model."""
    X_train, y_train = make_feature_matrix(train)
    X_test, y_test = make_feature_matrix(test)
    metrics = {}
    fitted = {}

    naive_pred = test["lag_1"].to_numpy(dtype=float)
    metrics["Naive"] = calculate_metrics(y_test, naive_pred)
    fitted["Naive"] = None

    for name, model in build_models().items():
        if name == "Naive":
            continue
        model.fit(X_train, y_train)
        prediction = model.predict(X_test)
        metrics[name] = calculate_metrics(y_test, prediction)
        fitted[name] = model

    backtest_history = train[["Date", "sales"]]
    for name, model in fitted.items():
        recursive_prediction = generate_future_forecast(
            model, backtest_history, horizon=len(test)
        )["predicted_sales"].to_numpy(dtype=float)
        recursive_metrics = calculate_metrics(y_test, recursive_prediction)
        metrics[name].update({
            f"Recursive_{key}": value
            for key, value in recursive_metrics.items()
        })

    selected_name = min(
        metrics, key=lambda name: metrics[name]["Recursive_MAE"]
    )
    selected_model = fitted[selected_name]
    return metrics, fitted, selected_model, selected_name


def save_model(model_object: object, model_name: str, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"model": model_object, "model_name": model_name, "features": FEATURE_COLUMNS},
        path,
    )
