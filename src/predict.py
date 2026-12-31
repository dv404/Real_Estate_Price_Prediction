"""
predict.py
----------
Inference utility – loads the saved model + imputer and returns a
price prediction for a given set of property features.
"""

import joblib
import numpy as np
import pandas as pd
from pathlib import Path

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
MODEL_PATH  = MODELS_DIR / "rf_model.joblib"
IMPUTER_PATH = MODELS_DIR / "imputer.joblib"

FEATURE_COLUMNS = ["LATITUDE", "LONGITUDE", "BEDS", "BATH", "PROPERTYSQFT"]

_model   = None
_imputer = None


def _load_artifacts():
    """Lazy-load model and imputer (cached for the process lifetime)."""
    global _model, _imputer
    if _model is None:
        if not MODEL_PATH.exists() or not IMPUTER_PATH.exists():
            raise FileNotFoundError(
                "Model artifacts not found. Run `python src/train.py` first."
            )
        # Publish the cache only after both reads succeed. A failed
        # imputer load must leave the model unset so the next call retries.
        model = joblib.load(MODEL_PATH)
        imputer = joblib.load(IMPUTER_PATH)
        _imputer = imputer
        _model = model


def get_model():
    """Return the loaded model instance, loading artifacts if needed."""
    _load_artifacts()
    return _model


def predict_price(
    latitude: float,
    longitude: float,
    beds: int,
    bath: int,
    propertysqft: float,
) -> float:
    """
    Return the predicted property price in USD.

    Parameters
    ----------
    latitude      : Decimal degrees latitude  (e.g. 40.7614)
    longitude     : Decimal degrees longitude (e.g. -73.9745)
    beds          : Number of bedrooms
    bath          : Number of bathrooms
    propertysqft  : Total property area in square feet

    Returns
    -------
    Predicted price as a Python float.
    """
    _load_artifacts()

    input_data = pd.DataFrame(
        [[latitude, longitude, beds, bath, propertysqft]],
        columns=FEATURE_COLUMNS,
    )
    input_imputed = _imputer.transform(input_data)
    price = float(_model.predict(input_imputed)[0])
    return max(price, 0.0)  # prices cannot be negative


if __name__ == "__main__":
    # Quick smoke-test
    price = predict_price(
        latitude=40.761255,
        longitude=-73.9744834,
        beds=2,
        bath=2,
        propertysqft=1400,
    )
    print(f"Predicted price: ${price:,.0f}")
