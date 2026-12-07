"""Exploratory analysis and chart creation."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd


sns.set_theme(style="whitegrid")


def generate_eda(daily: pd.DataFrame, cleaned: pd.DataFrame, output_dir: str | Path) -> dict:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    frame = daily.copy()
    frame["week"] = frame["Date"].dt.to_period("W").astype(str)
    frame["month"] = frame["Date"].dt.to_period("M").astype(str)
    frame["weekday"] = frame["Date"].dt.day_name()

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(frame["Date"], frame["sales"], color="#1f77b4", linewidth=1.2)
    ax.set(title="Daily Sales Revenue", xlabel="Date", ylabel="Revenue")
    fig.tight_layout()
    fig.savefig(output_dir / "daily_sales.png", dpi=150)
    plt.close(fig)

    monthly = frame.groupby("month", as_index=False)["sales"].sum()
    fig, ax = plt.subplots(figsize=(14, 5))
    sns.barplot(data=monthly, x="month", y="sales", ax=ax, color="#4c78a8")
    ax.set(title="Monthly Sales Revenue", xlabel="Month", ylabel="Revenue")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(output_dir / "monthly_sales.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.histplot(frame["sales"], bins=40, kde=True, ax=ax, color="#59a14f")
    ax.set(title="Distribution of Daily Sales", xlabel="Daily Revenue", ylabel="Frequency")
    fig.tight_layout()
    fig.savefig(output_dir / "sales_distribution.png", dpi=150)
    plt.close(fig)

    weekday_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    weekday = frame.groupby("weekday", as_index=False)["sales"].mean()
    weekday["weekday"] = pd.Categorical(weekday["weekday"], weekday_order, ordered=True)
    weekday = weekday.sort_values("weekday")
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(data=weekday, x="weekday", y="sales", ax=ax, hue="weekday", legend=False)
    ax.set(title="Average Revenue by Weekday", xlabel="Weekday", ylabel="Average Revenue")
    ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(output_dir / "weekday_sales.png", dpi=150)
    plt.close(fig)

    product_sales = (
        cleaned.groupby(["StockCode", "Description"], as_index=False)["Revenue"]
        .sum()
        .sort_values("Revenue", ascending=False)
        .head(15)
    )
    fig, ax = plt.subplots(figsize=(12, 7))
    sns.barplot(data=product_sales, y="Description", x="Revenue", ax=ax, color="#f28e2b")
    ax.set(title="Top 15 Products by Revenue", xlabel="Revenue", ylabel="Product")
    fig.tight_layout()
    fig.savefig(output_dir / "top_products.png", dpi=150)
    plt.close(fig)

    highest = frame.loc[frame["sales"].idxmax()]
    lowest = frame.loc[frame["sales"].idxmin()]
    return {
        "total_revenue": float(frame["sales"].sum()),
        "average_daily": float(frame["sales"].mean()),
        "highest_day": highest["Date"],
        "highest_sales": float(highest["sales"]),
        "lowest_day": lowest["Date"],
        "lowest_sales": float(lowest["sales"]),
    }
