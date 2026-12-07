"""Recursive future-sales forecasting."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .feature_engineering import FEATURE_COLUMNS


def generate_future_forecast(
    model_object,
    daily: pd.DataFrame,
    horizon: int = 30,
) -> pd.DataFrame:
    """Generate a 30-day-or-configurable forecast using lag-safe recursive features."""
    if horizon <= 0:
        raise ValueError("Forecast horizon must be positive.")
    history = daily.sort_values("Date").copy()
    sales_history = history["sales"].tolist()
    last_date = pd.Timestamp(history["Date"].max())
    rows = []

    for offset in range(1, horizon + 1):
        forecast_date = last_date + pd.DateOffset(days=offset)
        series = pd.Series(sales_history, dtype=float)
        lag_1 = float(series.iloc[-1])
        lag_7 = float(series.iloc[-7]) if len(series) >= 7 else float(series.mean())
        lag_14 = float(series.iloc[-14]) if len(series) >= 14 else float(series.mean())
        lag_30 = float(series.iloc[-30]) if len(series) >= 30 else float(series.mean())
        rolling_7 = float(series.iloc[-7:].mean())
        rolling_14 = float(series.iloc[-14:].mean())
        rolling_30 = float(series.iloc[-30:].mean())

        features = pd.DataFrame([{
            "day": forecast_date.day,
            "month": forecast_date.month,
            "year": forecast_date.year,
            "dayofweek": forecast_date.dayofweek,
            "weekofyear": int(forecast_date.isocalendar().week),
            "is_weekend": int(forecast_date.dayofweek in [5, 6]),
            "lag_1": lag_1,
            "lag_7": lag_7,
            "lag_14": lag_14,
            "lag_30": lag_30,
            "rolling_7": rolling_7,
            "rolling_14": rolling_14,
            "rolling_30": rolling_30,
        }], columns=FEATURE_COLUMNS)

        if model_object is None:
            prediction = lag_1
        else:
            prediction = float(model_object.predict(features.to_numpy(dtype=float))[0])
        prediction = max(prediction, 0.0)
        rows.append({"Date": forecast_date, "predicted_sales": prediction})
        sales_history.append(prediction)

    return pd.DataFrame(rows)


def save_forecast_chart(daily: pd.DataFrame, forecast: pd.DataFrame, output_dir: str | Path) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    recent = daily.sort_values("Date").tail(90)
    fig, ax = plt.subplots(figsize=(13, 6))
    ax.plot(recent["Date"], recent["sales"], label="Historical", color="#1f77b4")
    ax.plot(forecast["Date"], forecast["predicted_sales"], label="Forecast", color="#f28e2b")
    ax.axvline(recent["Date"].max(), color="gray", linestyle="--", linewidth=1)
    ax.set(title="Historical Sales and Future Forecast", xlabel="Date", ylabel="Revenue")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "historical_vs_forecast.png", dpi=150)
    plt.close(fig)
