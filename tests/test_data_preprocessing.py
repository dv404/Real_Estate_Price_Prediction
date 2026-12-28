"""Focused unit tests for data preprocessing and package imports."""

import importlib
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from data_preprocessing import clean_data, remove_outliers_zscore


class TestDataPreprocessing(unittest.TestCase):
    def test_clean_data_drops_missing_target_and_keeps_missing_features(self):
        df = pd.DataFrame({
            "ADDRESS": [f"addr_{i}" for i in range(6)],
            "PRICE": [500_000, 520_000, 510_000, 505_000, np.nan, 515_000],
            "BEDS": [2, 2, 2, 2, 2, np.nan],
            "BATH": [2, 2, 2, 2, 2, 2],
            "PROPERTYSQFT": [1000.0, 1050.0, 980.0, 1020.0, 1010.0, np.nan],
            "LATITUDE": [40.7, 40.7, 40.7, 40.7, 40.7, np.nan],
            "LONGITUDE": [-74.0, -74.0, -74.0, -74.0, -74.0, -74.0],
        })

        cleaned = clean_data(df)

        self.assertEqual(len(cleaned), 5)
        self.assertEqual(cleaned["PRICE"].isna().sum(), 0)
        self.assertEqual(cleaned["BEDS"].isna().sum(), 1)
        self.assertEqual(cleaned["PROPERTYSQFT"].isna().sum(), 1)
        self.assertEqual(cleaned["LATITUDE"].isna().sum(), 1)

    def test_remove_outliers_preserves_nan_and_removes_extreme_values(self):
        df = pd.DataFrame({
            "PRICE": [500_000, 510_000, 505_000, 515_000, 50_000_000, 512_000],
            "BEDS": [2, 2, 2, 2, 2, np.nan],
        })

        filtered = remove_outliers_zscore(df, ["PRICE", "BEDS"])

        self.assertEqual(len(filtered), 5)
        self.assertNotIn(50_000_000, filtered["PRICE"].values)
        self.assertEqual(filtered["BEDS"].isna().sum(), 1)

    def test_remove_outliers_handles_constant_columns_with_nan(self):
        df = pd.DataFrame({
            "PRICE": [500_000, 500_000, 500_000, 500_000],
            "BEDS": [2.0, 2.0, np.nan, 2.0],
        })

        filtered = remove_outliers_zscore(df, ["PRICE", "BEDS"])

        self.assertEqual(len(filtered), 4)
        self.assertEqual(filtered["BEDS"].isna().sum(), 1)

    def test_train_module_importable_as_package(self):
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        mod = importlib.import_module("src.train")
        self.assertTrue(callable(mod.train))


if __name__ == "__main__":
    unittest.main()
