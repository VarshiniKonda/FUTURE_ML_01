"""Interactive Streamlit dashboard for sales forecasting."""

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from src.forecasting import generate_future_forecast


PROJECT_ROOT = Path(__file__).resolve().parent
PROCESSED = PROJECT_ROOT / "data" / "processed" / "daily_sales.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "best_forecasting_model.joblib"
REPORTS = PROJECT_ROOT / "outputs" / "reports"
VISUALS = PROJECT_ROOT / "outputs" / "visualizations"

st.set_page_config(page_title="Sales & Demand Forecasting", layout="wide")
st.title("Sales & Demand Forecasting")
st.caption("Historical retail performance and forward sales projections")


@st.cache_data
def load_daily():
    frame = pd.read_csv(PROCESSED)
    frame["Date"] = pd.to_datetime(frame["Date"])
    return frame


@st.cache_data
def load_report(name):
    path = REPORTS / name
    if not path.exists():
        return None
    return pd.read_csv(path)


if not PROCESSED.exists():
    st.error("Processed data is missing. Run `python main.py` before opening the dashboard.")
    st.stop()

daily = load_daily()
comparison = load_report("model_comparison.csv")
insights = load_report("business_insights.csv")

st.sidebar.header("Dashboard Controls")
date_min = daily["Date"].min().date()
date_max = daily["Date"].max().date()
date_range = st.sidebar.date_input(
    "Historical date range", value=(date_min, date_max),
    min_value=date_min, max_value=date_max,
)
forecast_horizon = st.sidebar.slider("Forecast horizon (days)", 7, 90, 30)

if isinstance(date_range, tuple) and len(date_range) == 2:
    filtered = daily[
        (daily["Date"].dt.date >= date_range[0])
        & (daily["Date"].dt.date <= date_range[1])
    ].copy()
else:
    filtered = daily.copy()

forecast = None
if MODEL_PATH.exists():
    bundle = joblib.load(MODEL_PATH)
    forecast = generate_future_forecast(bundle["model"], daily, forecast_horizon)
else:
    st.warning("Saved model is missing. Run `python main.py` to train and save one.")

st.subheader("Overview")
col1, col2, col3, col4 = st.columns(4)
col1.metric("Historical Revenue", f"£{filtered['sales'].sum():,.0f}")
col2.metric("Average Daily Revenue", f"£{filtered['sales'].mean():,.0f}")
highest_row = filtered.loc[filtered["sales"].idxmax()]
col3.metric("Highest Sales Day", f"£{highest_row['sales']:,.0f}")
if forecast is not None:
    col4.metric("Expected Future Revenue", f"£{forecast['predicted_sales'].sum():,.0f}")
else:
    col4.metric("Forecast Horizon", f"{forecast_horizon} days")

overview, forecast_tab, performance, insight_tab = st.tabs(
    ["Historical Analysis", "Forecasting", "Model Performance", "Business Insights"]
)

with overview:
    st.line_chart(filtered.set_index("Date")["sales"], height=360)
    left, right = st.columns(2)
    with left:
        monthly = filtered.assign(Month=filtered["Date"].dt.to_period("M").astype(str))
        monthly = monthly.groupby("Month", as_index=False)["sales"].sum()
        st.bar_chart(monthly.set_index("Month")["sales"], height=300)
    with right:
        st.bar_chart(filtered.set_index("Date")["sales"].rolling(7).mean(), height=300)

with forecast_tab:
    if forecast is not None:
        combined = pd.concat([
            filtered.rename(columns={"sales": "Revenue"})[["Date", "Revenue"]],
            forecast.rename(columns={"predicted_sales": "Revenue"})[["Date", "Revenue"]],
        ])
        combined["Type"] = [
            "Historical" if date in set(filtered["Date"]) else "Forecast"
            for date in combined["Date"]
        ]
        st.line_chart(combined.pivot(index="Date", columns="Type", values="Revenue"), height=380)
        st.dataframe(
            forecast.rename(columns={"Date": "Forecast Date", "predicted_sales": "Predicted Sales"}),
            use_container_width=True,
        )
    else:
        st.info("Forecast unavailable until the pipeline is run.")

with performance:
    if comparison is not None:
        st.dataframe(comparison, use_container_width=True)
        chart_path = VISUALS / "model_comparison.png"
        if chart_path.exists():
            st.image(str(chart_path), caption="Model Comparison")
        actual_path = VISUALS / "actual_vs_predicted.png"
        if actual_path.exists():
            st.image(str(actual_path), caption="Actual vs Predicted")
    else:
        st.info("No model comparison report found.")

with insight_tab:
    if forecast is not None:
        recent = float(daily.tail(30)["sales"].mean())
        future = float(forecast["predicted_sales"].mean())
        st.metric("Forecast vs Recent 30-Day Average", f"{future - recent:,.0f}",
                  delta=f"{((future / recent) - 1) * 100:.1f}% " if recent else None)
    if insights is not None:
        for insight in insights["insight"]:
            st.write("- " + insight)
    st.write(
        "Use projections for planning scenarios and keep appropriate safety stock. "
        "The model is a decision-support tool, not a guarantee."
    )
