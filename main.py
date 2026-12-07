"""Complete sales forecasting pipeline."""

from argparse import ArgumentParser
from pathlib import Path

import pandas as pd

from src.data_preprocessing import (
    aggregate_daily_sales,
    clean_retail_data,
    load_dataset,
    save_processed_data,
)
from src.evaluation import save_evaluation_charts
from src.exploratory_analysis import generate_eda
from src.feature_engineering import chronological_split, create_features, make_feature_matrix
from src.forecasting import generate_future_forecast, save_forecast_chart
from src.model_training import save_model, train_and_evaluate


PROJECT_ROOT = Path(__file__).resolve().parent


def run_pipeline(dataset_path: str | None = None, horizon: int = 30, test_days: int = 30) -> dict:
    if dataset_path:
        raw_path = Path(dataset_path)
        if not raw_path.is_absolute():
            raw_path = PROJECT_ROOT / raw_path
    else:
        raw_path = PROJECT_ROOT / "data" / "raw" / "Online Retail.xlsx"

    print(f"Loading dataset: {raw_path}")
    raw = load_dataset(raw_path)
    print(f"Source shape: {raw.shape}; columns: {list(raw.columns)}")
    print(f"Missing values:\n{raw.isna().sum().to_string()}")

    cleaned, exclusion_report = clean_retail_data(raw)
    daily = aggregate_daily_sales(cleaned)
    save_processed_data(cleaned, daily, PROJECT_ROOT / "data" / "processed")

    reports_dir = PROJECT_ROOT / "outputs" / "reports"
    visual_dir = PROJECT_ROOT / "outputs" / "visualizations"
    reports_dir.mkdir(parents=True, exist_ok=True)
    visual_dir.mkdir(parents=True, exist_ok=True)
    exclusion_report.to_csv(reports_dir / "data_exclusions.csv", index=False)

    eda_summary = generate_eda(daily, cleaned, visual_dir)
    featured = create_features(daily)
    train, test = chronological_split(featured, test_days=test_days)
    print(f"Chronological split: {len(train):,} training days, {len(test):,} test days")

    metrics, fitted, selected_model, selected_name = train_and_evaluate(train, test)
    X_test, y_test = make_feature_matrix(test)
    if selected_name == "Naive":
        test_prediction = test["lag_1"].to_numpy(dtype=float)
    else:
        test_prediction = selected_model.predict(X_test)

    save_evaluation_charts(
        test["Date"], y_test, test_prediction, metrics, visual_dir
    )
    comparison = pd.DataFrame(metrics).T.reset_index().rename(columns={"index": "model"})
    comparison["one_step_evaluation"] = (
        "One-step-ahead using actual prior observations"
    )
    comparison["recursive_backtest_days"] = len(test)
    comparison = comparison.rename(columns={
        "MAE": "one_step_MAE",
        "RMSE": "one_step_RMSE",
        "MAPE": "one_step_MAPE",
        "R2": "one_step_R2",
        "Recursive_MAE": "recursive_MAE",
        "Recursive_RMSE": "recursive_RMSE",
        "Recursive_MAPE": "recursive_MAPE",
        "Recursive_R2": "recursive_R2",
    })
    comparison = comparison.sort_values("recursive_MAE")
    comparison.to_csv(reports_dir / "model_comparison.csv", index=False)

    model_path = PROJECT_ROOT / "models" / "best_forecasting_model.joblib"
    save_model(selected_model, selected_name, model_path)

    forecast = generate_future_forecast(selected_model, daily, horizon=horizon)
    forecast.to_csv(reports_dir / "future_forecast.csv", index=False)
    save_forecast_chart(daily, forecast, visual_dir)

    recent_average = float(daily.tail(30)["sales"].mean())
    forecast_average = float(forecast["predicted_sales"].mean())
    forecast_total = float(forecast["predicted_sales"].sum())
    highest = forecast.loc[forecast["predicted_sales"].idxmax()]
    lowest = forecast.loc[forecast["predicted_sales"].idxmin()]
    trend = "increase" if forecast_average > recent_average else "decrease"

    insights = [
        f"The {horizon}-day forecast has an average predicted daily revenue of "
        f"{forecast_average:,.2f}, compared with {recent_average:,.2f} over the latest 30 historical days.",
        f"The selected model ({selected_name}) is expected to show an overall "
        f"{'upward' if trend == 'increase' else 'downward'} movement relative to recent daily performance.",
        f"The highest forecast period is {pd.Timestamp(highest['Date']).date()} "
        f"at {float(highest['predicted_sales']):,.2f}.",
        f"The lowest forecast period is {pd.Timestamp(lowest['Date']).date()} "
        f"at {float(lowest['predicted_sales']):,.2f}.",
        "Use the forecast for inventory planning, staffing, and purchasing scenarios, "
        "while retaining safety stock for days below or above the forecast range.",
    ]
    pd.DataFrame({
        "metric": [
            "historical_total_revenue", "average_daily_revenue", "highest_sales_day",
            "lowest_sales_day", "forecast_horizon", "forecast_total_revenue",
            "forecast_average_daily", "selected_model", "one_step_evaluation",
            "recursive_backtest_days", "selected_model_recursive_MAE",
        ],
        "value": [
            eda_summary["total_revenue"], eda_summary["average_daily"],
            str(pd.Timestamp(eda_summary["highest_day"]).date()),
            str(pd.Timestamp(eda_summary["lowest_day"]).date()),
            horizon, forecast_total, forecast_average, selected_name,
            "One-step-ahead using actual prior observations",
            len(test), metrics[selected_name]["Recursive_MAE"],
        ],
    }).to_csv(reports_dir / "business_summary.csv", index=False)
    pd.DataFrame({"insight": insights}).to_csv(reports_dir / "business_insights.csv", index=False)

    print("\nModel performance:")
    print(comparison.to_string(index=False))
    print(f"\nSelected model: {selected_name}")
    print(f"Forecast: {forecast['Date'].min().date()} to {forecast['Date'].max().date()}")
    print(f"Saved model: {model_path}")
    print("Pipeline completed successfully.")
    return {
        "metrics": metrics,
        "selected_model": selected_name,
        "forecast": forecast,
        "eda": eda_summary,
        "insights": insights,
    }


def parse_args() -> ArgumentParser:
    parser = ArgumentParser(description="Run the sales forecasting pipeline.")
    parser.add_argument("--dataset", type=str, default=None, help="Path to Excel or CSV dataset")
    parser.add_argument("--horizon", type=int, default=30, help="Future forecast horizon in days")
    parser.add_argument("--test-days", type=int, default=30, help="Chronological test period in days")
    return parser


if __name__ == "__main__":
    args = parse_args().parse_args()
    run_pipeline(args.dataset, args.horizon, args.test_days)
