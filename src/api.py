"""
api.py
------
FastAPI REST API for the NY House Price Prediction model.

Endpoints:
  GET  /             → health check
  GET  /health       → detailed health info
  POST /predict      → price prediction
  GET  /model-info   → model metadata
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator
import sys
import os

# Allow imports from src/ when running from project root
sys.path.insert(0, os.path.join(os.path.dirname(__file__)))

from predict import predict_price, FEATURE_COLUMNS, _load_artifacts, get_model, MODEL_PATH, IMPUTER_PATH

app = FastAPI(
    title="NY House Price Prediction API",
    description=(
        "Predicts New York property prices using a Random Forest Regressor "
        "trained on the NY House Dataset. Provide basic property features and "
        "receive an estimated market price in USD."
    ),
    version="1.0.0",
    contact={"name": "NY Price Prediction Project"},
)

# ── CORS (allow all origins — restrict in production) ─────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Request / Response schemas ────────────────────────────────────────────────

class PredictionRequest(BaseModel):
    latitude: float = Field(
        ..., ge=40.4, le=41.2,
        description="Property latitude (New York bounds: ~40.4–41.2)",
        examples=[40.761255],
    )
    longitude: float = Field(
        ..., ge=-74.3, le=-73.6,
        description="Property longitude (New York bounds: ~-74.3 to -73.6)",
        examples=[-73.9744834],
    )
    beds: int = Field(..., ge=0, le=20, description="Number of bedrooms", examples=[2])
    bath: int = Field(..., ge=0, le=20, description="Number of bathrooms", examples=[2])
    propertysqft: float = Field(
        ..., gt=0, le=50000,
        description="Property area in square feet",
        examples=[1400],
    )

    @field_validator("propertysqft")
    @classmethod
    def sqft_positive(cls, v):
        if v <= 0:
            raise ValueError("propertysqft must be positive")
        return v


class PredictionResponse(BaseModel):
    predicted_price: float = Field(..., description="Estimated property price in USD")
    predicted_price_formatted: str = Field(..., description="Human-readable price string")
    inputs: dict = Field(..., description="Echo of the inputs used for prediction")


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_path: str
    imputer_path: str
    features: list[str]


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/", tags=["Health"])
def root():
    return {"message": "NY House Price Prediction API is running. Visit /docs for the Swagger UI."}


@app.get("/health", response_model=HealthResponse, tags=["Health"])
def health():
    try:
        _load_artifacts()
        loaded = True
    except FileNotFoundError:
        loaded = False

    return HealthResponse(
        status="ok" if loaded else "model_not_found",
        model_loaded=loaded,
        model_path=str(MODEL_PATH),
        imputer_path=str(IMPUTER_PATH),
        features=FEATURE_COLUMNS,
    )


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
def predict(request: PredictionRequest):
    """
    Predict the market price of a New York property.

    Provide latitude/longitude, number of beds/baths, and square footage.
    Returns the estimated price in USD.
    """
    try:
        price = predict_price(
            latitude=request.latitude,
            longitude=request.longitude,
            beds=request.beds,
            bath=request.bath,
            propertysqft=request.propertysqft,
        )
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

    return PredictionResponse(
        predicted_price=round(price, 2),
        predicted_price_formatted=f"${price:,.0f}",
        inputs=request.model_dump(),
    )


@app.get("/model-info", tags=["Model"])
def model_info():
    """Return metadata about the trained model."""
    try:
        model = get_model()
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))

    return {
        "model_type": type(model).__name__,
        "n_estimators": getattr(model, "n_estimators", None),
        "max_depth": getattr(model, "max_depth", None),
        "feature_columns": FEATURE_COLUMNS,
        "feature_importances": dict(
            zip(FEATURE_COLUMNS, [round(float(x), 4) for x in model.feature_importances_])
        ),
    }
