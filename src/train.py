"""
train.py
--------
Trains a Random Forest Regressor on the cleaned NY House dataset,
evaluates it, and persists the model + imputer to disk via joblib.
"""

import numpy as np
import joblib
from pathlib import Path

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    median_absolute_error,
    r2_score,
)
from sklearn.pipeline import Pipeline

if __package__:
    from .data_preprocessing import load_raw_data, clean_data, get_features_target, FEATURE_COLUMNS
else:
    from data_preprocessing import load_raw_data, clean_data, get_features_target, FEATURE_COLUMNS

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
MODELS_DIR.mkdir(exist_ok=True)

MODEL_PATH = MODELS_DIR / "rf_model.joblib"
IMPUTER_PATH = MODELS_DIR / "imputer.joblib"


def evaluate(y_true, y_pred, label: str = "") -> dict:
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    medae = median_absolute_error(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / np.clip(y_true, 1.0, None))) * 100
    r2 = r2_score(y_true, y_pred)
    prefix = f"[{label}] " if label else ""
    print(f"{prefix}RMSE  : ${rmse:,.0f}")
    print(f"{prefix}MAE   : ${mae:,.0f}")
    print(f"{prefix}MedAE : ${medae:,.0f}")
    print(f"{prefix}MAPE  : {mape:.2f}%")
    print(f"{prefix}R²    : {r2:.4f}")
    return {"rmse": rmse, "mae": mae, "medae": medae, "mape": mape, "r2": r2}


def train():
    print("=" * 60)
    print("NY House Price Prediction — Training Pipeline")
    print("=" * 60)

    # ── 1. Load & clean ──────────────────────────────────────────────
    raw_df = load_raw_data()
    df = clean_data(raw_df)
    X, y = get_features_target(df)

    # ── 2. Train / test split (before fitting imputer to prevent leakage) ──
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # ── 3. Impute remaining NaNs using training medians only ─────────
    imputer = SimpleImputer(strategy="median")
    X_train_imp = imputer.fit_transform(X_train)
    X_test_imp = imputer.transform(X_test)

    # ── 4. Baseline: Linear Regression ───────────────────────────────
    print("\n--- Baseline: Linear Regression ---")
    lr = LinearRegression()
    lr.fit(X_train_imp, y_train)
    lr_preds = lr.predict(X_test_imp)
    evaluate(y_test, lr_preds, "LR")

    # ── 5. Main model: Random Forest ─────────────────────────────────
    print("\n--- Main Model: Random Forest (n=200) ---")
    rf_params = dict(
        n_estimators=200,
        max_depth=None,
        min_samples_split=5,
        min_samples_leaf=2,
        n_jobs=-1,
        random_state=42,
    )
    rf = RandomForestRegressor(**rf_params)
    rf.fit(X_train_imp, y_train)
    rf_preds = rf.predict(X_test_imp)
    metrics = evaluate(y_test, rf_preds, "RF")

    # ── 6. Cross-validation (Pipeline prevents fold leakage) ─────────
    print("\n--- 5-Fold Cross-Validation (RF) ---")
    cv_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", RandomForestRegressor(**rf_params)),
    ])
    cv_scores = cross_val_score(cv_pipeline, X, y, cv=5, scoring="r2", n_jobs=-1)
    print(f"CV R² scores: {cv_scores}")
    print(f"Mean CV R²  : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    # ── 7. Feature importance ────────────────────────────────────────
    print("\n--- Feature Importances ---")
    importances = rf.feature_importances_
    for feat, imp in sorted(zip(FEATURE_COLUMNS, importances), key=lambda x: -x[1]):
        print(f"  {feat:<20s}: {imp:.4f}")

    # ── 8. Persist model + imputer ───────────────────────────────────
    joblib.dump(rf, MODEL_PATH)
    joblib.dump(imputer, IMPUTER_PATH)
    print(f"\n✅ Model saved   → {MODEL_PATH}")
    print(f"✅ Imputer saved → {IMPUTER_PATH}")

    return metrics


if __name__ == "__main__":
    train()
