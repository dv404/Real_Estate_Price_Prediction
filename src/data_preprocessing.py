"""
data_preprocessing.py
---------------------
Handles all data loading, cleaning, and feature engineering for the
NY House Price Prediction project.
"""

import numpy as np
import pandas as pd
from pathlib import Path

DATA_PATH = Path(__file__).resolve().parent.parent / "NY-House-Dataset.csv"

# Columns to drop — high-cardinality text identifiers with no predictive value
TEXT_COLUMNS_TO_DROP = [
    "BROKERTITLE",
    "TYPE",
    "ADDRESS",
    "MAIN_ADDRESS",
    "STATE",
    "ADMINISTRATIVE_AREA_LEVEL_2",
    "LOCALITY",
    "SUBLOCALITY",
    "STREET_NAME",
    "LONG_NAME",
    "FORMATTED_ADDRESS",
]

FEATURE_COLUMNS = ["LATITUDE", "LONGITUDE", "BEDS", "BATH", "PROPERTYSQFT"]
TARGET_COLUMN = "PRICE"

Z_SCORE_THRESHOLD = 3.0
IQR_MULTIPLIER = 3.0


def load_raw_data(path: str | Path = DATA_PATH) -> pd.DataFrame:
    """Load raw CSV data."""
    df = pd.read_csv(path)
    return df


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Drop duplicate listings based on ADDRESS."""
    before = len(df)
    df = df.drop_duplicates(subset=["ADDRESS"])
    after = len(df)
    print(f"[Dedup] Removed {before - after} duplicate rows. Remaining: {after}")
    return df


def remove_outliers_zscore(
    df: pd.DataFrame,
    columns: list[str],
    threshold: float = Z_SCORE_THRESHOLD,
    iqr_multiplier: float = IQR_MULTIPLIER,
) -> pd.DataFrame:
    """
    Remove rows where any of the specified columns falls outside the
    3*IQR fence or has a Z-score above the given threshold.
    Applying the IQR fence first prevents extreme skew (such as placeholder
    values) from inflating std and masking true outliers.
    """
    mask = pd.Series(True, index=df.index)
    for col in columns:
        col_data = df[col].dropna()
        q1, q3 = col_data.quantile(0.25), col_data.quantile(0.75)
        iqr = q3 - q1
        if iqr > 0:
            lower = q1 - iqr_multiplier * iqr
            upper = q3 + iqr_multiplier * iqr
            mask &= df[col].isna() | ((df[col] >= lower) & (df[col] <= upper))

    filtered = df[mask]
    z_mask = pd.Series(True, index=filtered.index)
    for col in columns:
        col_data = filtered[col].dropna()
        mean, std = col_data.mean(), col_data.std()
        if std == 0 or pd.isna(std):
            continue
        z = (filtered[col] - mean) / std
        z_mask &= filtered[col].isna() | (z.abs() <= threshold)

    before = len(df)
    df = filtered[z_mask].reset_index(drop=True)
    after = len(df)
    print(f"[Outliers] Removed {before - after} outlier rows. Remaining: {after}")
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Full cleaning pipeline:
      1. Remove duplicates
      2. Drop non-predictive text columns
      3. Fix BATH (fill NaN → 0, cast to int; exception to feature imputation below)
      4. Remove outliers (IQR + Z-score), preserving remaining NaN values for imputation
      5. Drop rows where target is NaN (features still missing after step 3 are left for the imputer)
    """
    df = remove_duplicates(df)

    # Drop text columns that carry no useful signal after dedup
    cols_to_drop = [c for c in TEXT_COLUMNS_TO_DROP if c in df.columns]
    df = df.drop(columns=cols_to_drop)

    # Fix BATH missing values
    if "BATH" in df.columns:
        df["BATH"] = df["BATH"].fillna(0).astype(int)

    # Remove price/feature outliers
    outlier_cols = [c for c in ["PRICE", "BEDS", "BATH", "PROPERTYSQFT"] if c in df.columns]
    df = remove_outliers_zscore(df, outlier_cols)

    # Drop rows where target is NaN
    df = df.dropna(subset=[TARGET_COLUMN])

    print(f"[Clean] Final dataset shape: {df.shape}")
    return df


def get_features_target(df: pd.DataFrame):
    """Split into feature matrix X and target series y."""
    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].copy()
    return X, y


if __name__ == "__main__":
    raw = load_raw_data()
    print("Raw shape:", raw.shape)
    clean = clean_data(raw)
    print("Cleaned shape:", clean.shape)
    print(clean.describe())
