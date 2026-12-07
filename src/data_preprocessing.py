"""Dataset loading and cleaning utilities."""

from pathlib import Path
from typing import Tuple

import pandas as pd


REQUIRED_COLUMNS = {"InvoiceNo", "StockCode", "Quantity", "InvoiceDate", "UnitPrice", "CustomerID", "Description"}


def load_dataset(path: str | Path) -> pd.DataFrame:
    """Load an Excel or CSV retail dataset."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    if path.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    raise ValueError(f"Unsupported dataset format: {path.suffix}")


def clean_retail_data(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Clean retail transactions and return cleaned rows plus an exclusion report."""
    missing = set(REQUIRED_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")

    work = df.copy()
    work["InvoiceDate"] = pd.to_datetime(work["InvoiceDate"], errors="coerce")
    initial_count = len(work)
    reasons = []

    def record(reason: str, mask: pd.Series) -> None:
        count = int(mask.sum())
        if count:
            reasons.append({"reason": reason, "removed_rows": count})

    duplicate_mask = work.duplicated()
    record("Duplicate records", duplicate_mask)
    work = work.loc[~duplicate_mask].copy()

    invoice_text = work["InvoiceNo"].astype("string")
    cancelled_mask = invoice_text.str.startswith("C", na=False)
    record("Cancelled invoices", cancelled_mask)
    work = work.loc[~cancelled_mask].copy()

    invalid_date_mask = work["InvoiceDate"].isna()
    record("Invalid transaction dates", invalid_date_mask)
    work = work.loc[~invalid_date_mask].copy()

    invalid_quantity_mask = pd.to_numeric(work["Quantity"], errors="coerce").le(0)
    record("Zero or negative quantities", invalid_quantity_mask)
    work = work.loc[~invalid_quantity_mask].copy()

    invalid_price_mask = pd.to_numeric(work["UnitPrice"], errors="coerce").le(0)
    record("Zero or negative unit prices", invalid_price_mask)
    work = work.loc[~invalid_price_mask].copy()

    work["Quantity"] = pd.to_numeric(work["Quantity"])
    work["UnitPrice"] = pd.to_numeric(work["UnitPrice"])
    work["Revenue"] = work["Quantity"] * work["UnitPrice"]
    work["Date"] = work["InvoiceDate"].dt.normalize()

    exclusion_report = pd.DataFrame(reasons)
    if exclusion_report.empty:
        exclusion_report = pd.DataFrame(columns=["reason", "removed_rows"])
    exclusion_report["removed_rows"] = exclusion_report["removed_rows"].astype(int)
    print(
        f"Data cleaning: {initial_count:,} source rows -> {len(work):,} valid rows "
        f"({initial_count - len(work):,} rows removed)."
    )
    return work, exclusion_report


def aggregate_daily_sales(cleaned_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate valid revenue by calendar day and fill missing dates with zero."""
    daily = (
        cleaned_df.groupby("Date", as_index=False)["Revenue"]
        .sum()
        .rename(columns={"Revenue": "sales"})
        .sort_values("Date")
        .reset_index(drop=True)
    )
    if daily.empty:
        raise ValueError("No valid daily sales could be calculated.")

    full_index = pd.date_range(daily["Date"].min(), daily["Date"].max(), freq="D")
    daily = (
        daily.set_index("Date")
        .reindex(full_index, fill_value=0.0)
        .rename_axis("Date")
        .reset_index()
    )
    return daily


def save_processed_data(cleaned_df: pd.DataFrame, daily_df: pd.DataFrame, output_dir: str | Path) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cleaned_df.to_csv(output_dir / "cleaned_transactions.csv", index=False)
    daily_df.to_csv(output_dir / "daily_sales.csv", index=False)
