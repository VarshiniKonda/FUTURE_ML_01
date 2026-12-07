"""Forecast model evaluation metrics and charts."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def calculate_metrics(actual, predicted) -> dict:
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    mask = actual != 0
    mape = (
        float(np.mean(np.abs((actual[mask] - predicted[mask]) / actual[mask])) * 100)
        if mask.any()
        else 0.0
    )
    r2 = r2_score(actual, predicted) if len(actual) > 1 else 0.0
    return {"MAE": float(mae), "RMSE": float(rmse), "MAPE": float(mape), "R2": float(r2)}


def save_evaluation_charts(dates, actual, predictions, model_results, output_dir: str | Path) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(dates, actual, label="Actual", color="#1f77b4")
    ax.plot(dates, predictions, label="Predicted", color="#ff7f0e")
    ax.set(
        title="One-Step-Ahead Actual vs Predicted Sales",
        xlabel="Date",
        ylabel="Revenue",
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "actual_vs_predicted.png", dpi=150)
    plt.close(fig)

    names = list(model_results.keys())
    maes = [model_results[name]["MAE"] for name in names]
    rmses = [model_results[name]["RMSE"] for name in names]
    recursive_maes = [model_results[name]["Recursive_MAE"] for name in names]
    recursive_rmses = [model_results[name]["Recursive_RMSE"] for name in names]
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for ax, values, title, color in zip(
        axes.flat,
        [maes, rmses, recursive_maes, recursive_rmses],
        [
            "One-Step MAE",
            "One-Step RMSE",
            "Recursive Backtest MAE",
            "Recursive Backtest RMSE",
        ],
        ["#4c78a8", "#f58518", "#4c78a8", "#f58518"],
    ):
        ax.bar(names, values, color=color)
        ax.set_title(title)
    for ax in axes.flat:
        ax.tick_params(axis="x", rotation=20)
        ax.set_ylabel("Error")
    fig.tight_layout()
    fig.savefig(output_dir / "model_comparison.png", dpi=150)
    plt.close(fig)

    residuals = np.asarray(actual) - np.asarray(predictions)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].scatter(predictions, residuals, alpha=0.7)
    axes[0].axhline(0, color="red", linestyle="--")
    axes[0].set(
        title="One-Step Residuals vs Predicted",
        xlabel="Predicted",
        ylabel="Residual",
    )
    axes[1].hist(residuals, bins=20, color="#59a14f")
    axes[1].axvline(0, color="red", linestyle="--")
    axes[1].set(title="Residual Distribution", xlabel="Residual", ylabel="Frequency")
    fig.tight_layout()
    fig.savefig(output_dir / "residual_analysis.png", dpi=150)
    plt.close(fig)
