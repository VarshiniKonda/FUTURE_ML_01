"""Time-series feature creation."""

import numpy as np
import pandas as pd


FEATURE_COLUMNS = [
    "day", "month", "year", "dayofweek", "weekofyear", "is_weekend",
    "lag_1", "lag_7", "lag_14", "lag_30",
    "rolling_7", "rolling_14", "rolling_30",
]


def create_features(daily: pd.DataFrame) -> pd.DataFrame:
    """Create calendar and leakage-safe lag/rolling features."""
    frame = daily.copy().sort_values("Date").reset_index(drop=True)
    frame["day"] = frame["Date"].dt.day
    frame["month"] = frame["Date"].dt.month
    frame["year"] = frame["Date"].dt.year
    frame["dayofweek"] = frame["Date"].dt.dayofweek
    frame["weekofyear"] = frame["Date"].dt.isocalendar().week.astype(int)
    frame["is_weekend"] = frame["dayofweek"].isin([5, 6]).astype(int)

    frame["lag_1"] = frame["sales"].shift(1)
    frame["lag_7"] = frame["sales"].shift(7)
    frame["lag_14"] = frame["sales"].shift(14)
    frame["lag_30"] = frame["sales"].shift(30)
    frame["rolling_7"] = frame["sales"].shift(1).rolling(7).mean()
    frame["rolling_14"] = frame["sales"].shift(1).rolling(14).mean()
    frame["rolling_30"] = frame["sales"].shift(1).rolling(30).mean()
    return frame


def chronological_split(
    frame: pd.DataFrame, test_days: int = 30
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split chronologically; test_days is also the minimum valid feature horizon."""
    if test_days <= 0:
        raise ValueError("test_days must be positive.")
    if len(frame) <= test_days + 30:
        raise ValueError("Not enough observations for model training.")
    frame = frame.dropna(subset=FEATURE_COLUMNS).copy()
    split_at = len(frame) - test_days
    return frame.iloc[:split_at].copy(), frame.iloc[split_at:].copy()


def make_feature_matrix(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    X = frame[FEATURE_COLUMNS].to_numpy(dtype=float)
    y = frame["sales"].to_numpy(dtype=float)
    return X, y
