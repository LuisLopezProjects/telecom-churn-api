"""
F5_02 - FastAPI REST Endpoint
Telecom Churn Prediction - Production inference API
Wraps the same schema-aligned prediction pipeline validated in app.py (F5_01).
"""

import json
from pathlib import Path
from datetime import date
from contextlib import asynccontextmanager

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Paths (identical artifact locations to app.py, F5_01)
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent

MODEL_PATH = (
    ROOT / "data" / "processed"
    / "F3_03_Hyperparameter_Optimization_and_Final_Model_Selection"
    / "optimization_candidate_model.pkl"
)

TRAIN_HEADERS_PATH = (
    ROOT / "data" / "processed"
    / "F3_01_Baseline_Modeling_and_Initial_Classification_Evaluation"
    / "X_train_encoded.csv"
)

# Dataset cutoff date, confirmed in F5_01 (begindate_2017-03-01 + tenure_days=1067)
CUTOFF_DATE = date(2020, 2, 1)

# ---------------------------------------------------------------------------
# Artifacts loaded once at startup, not per-request
# ---------------------------------------------------------------------------
ml_artifacts: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found at: {MODEL_PATH}")
    if not TRAIN_HEADERS_PATH.exists():
        raise FileNotFoundError(f"Train headers not found at: {TRAIN_HEADERS_PATH}")

    ml_artifacts["model"] = joblib.load(MODEL_PATH)
    ml_artifacts["train_columns"] = (
        pd.read_csv(TRAIN_HEADERS_PATH, nrows=0).columns.tolist()
    )
    ml_artifacts["begindate_options"] = sorted(
        c.replace("begindate_", "")
        for c in ml_artifacts["train_columns"]
        if c.startswith("begindate_")
    )
    yield
    ml_artifacts.clear()


app = FastAPI(
    title="Telecom Churn Prediction API",
    description="Production inference endpoint - Optimized Gradient Boosting, ROC-AUC 0.9338",
    version="1.0.0",
    lifespan=lifespan,
)


# ---------------------------------------------------------------------------
# Request / response schemas
# ---------------------------------------------------------------------------
class CustomerProfile(BaseModel):
    contract: str = Field(..., examples=["Month-to-month"])
    payment_method: str = Field(..., examples=["Electronic check"])
    paperless_billing: str = Field(..., examples=["Yes"])
    monthly_charges: float = Field(..., gt=0)
    total_charges: float = Field(..., ge=0)
    begindate: str = Field(
        ..., description="Must match one of the 76 trained contract start dates."
    )
    internet_service: str = Field(..., examples=["Fiber optic"])
    online_security: str
    online_backup: str
    device_protection: str
    tech_support: str
    streaming_tv: str
    streaming_movies: str
    multiple_lines: str
    gender: str
    senior_citizen: int = Field(..., ge=0, le=1)
    partner: str
    dependents: str


class PredictionResponse(BaseModel):
    churn_probability: float
    churn_label: str
    risk_classification: str


# ---------------------------------------------------------------------------
# Schema-aligned preprocessing
# Same column-by-column logic as build_feature_row() in app.py (F5_01).
# DECISION vs app.py: tenure_days is computed here from begindate against
# CUTOFF_DATE, instead of being received as a precomputed client input.
# This keeps the API contract self-contained (no client-side date math)
# and is flagged in Step 1 Key Findings for explicit confirmation.
# ---------------------------------------------------------------------------
def build_feature_row(raw: dict, train_columns: list) -> pd.DataFrame:
    row = {col: 0 for col in train_columns}

    row["seniorcitizen"] = int(raw["senior_citizen"])
    row["partner"] = 1 if raw["partner"] == "Yes" else 0
    row["dependents"] = 1 if raw["dependents"] == "Yes" else 0
    row["paperlessbilling"] = 1 if raw["paperless_billing"] == "Yes" else 0

    row["monthlycharges"] = float(raw["monthly_charges"])
    row["totalcharges"] = float(raw["total_charges"])

    begindate_str = raw["begindate"]
    begindate_col = f"begindate_{begindate_str}"
    if begindate_col not in row:
        raise HTTPException(
            status_code=422,
            detail=(
                f"begindate '{begindate_str}' is not one of the 76 trained "
                "contract start dates. Call GET /valid-begindates for the list."
            ),
        )
    row[begindate_col] = 1

    tenure_days = (CUTOFF_DATE - date.fromisoformat(begindate_str)).days
    row["tenure_days"] = tenure_days
    row["tenure_months"] = round(tenure_days / 30, 1)

    if raw["gender"] == "Male":
        row["gender_Male"] = 1

    # Contract type (base = Month-to-month)
    if raw["contract"] == "One year":
        row["type_One year"] = 1
    elif raw["contract"] == "Two year":
        row["type_Two year"] = 1

    # Payment method (base = Bank transfer (automatic))
    pm = raw["payment_method"]
    if pm == "Credit card (automatic)":
        row["paymentmethod_Credit card (automatic)"] = 1
    elif pm == "Electronic check":
        row["paymentmethod_Electronic check"] = 1
    elif pm == "Mailed check":
        row["paymentmethod_Mailed check"] = 1

    # Internet service (base = DSL)
    isv = raw["internet_service"]
    if isv == "Fiber optic":
        row["internetservice_Fiber optic"] = 1
    elif isv == "No":
        row["internetservice_No"] = 1

    # Internet add-on services (base = No, with "No internet service" variant)
    def set_addon(prefix, value):
        if value == "No internet service":
            row[f"{prefix}_No internet service"] = 1
        elif value == "Yes":
            row[f"{prefix}_Yes"] = 1

    set_addon("onlinesecurity", raw["online_security"])
    set_addon("onlinebackup", raw["online_backup"])
    set_addon("deviceprotection", raw["device_protection"])
    set_addon("techsupport", raw["tech_support"])
    set_addon("streamingtv", raw["streaming_tv"])
    set_addon("streamingmovies", raw["streaming_movies"])

    # Multiple lines (absorbs phone service status - base = No)
    ml = raw["multiple_lines"]
    if ml == "No phone service":
        row["multiplelines_No phone service"] = 1
    elif ml == "Yes":
        row["multiplelines_Yes"] = 1

    df = pd.DataFrame([row])[train_columns]
    assert df.shape == (1, len(train_columns)), (
        f"Shape mismatch: {df.shape} vs expected (1, {len(train_columns)})"
    )
    return df


def classify_risk(prob: float) -> str:
    if prob >= 0.60:
        return "HIGH RISK"
    elif prob >= 0.35:
        return "MEDIUM RISK"
    return "LOW RISK"


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.get("/health")
def health_check():
    return {"status": "ok", "model_loaded": "model" in ml_artifacts}


@app.get("/valid-begindates")
def valid_begindates():
    return {"begindate_options": ml_artifacts["begindate_options"]}


@app.post("/predict", response_model=PredictionResponse)
def predict(profile: CustomerProfile):
    raw = profile.model_dump()
    X_input = build_feature_row(raw, ml_artifacts["train_columns"])

    prob = float(ml_artifacts["model"].predict_proba(X_input)[0, 1])
    label = int(ml_artifacts["model"].predict(X_input)[0])

    return PredictionResponse(
        churn_probability=round(prob, 4),
        churn_label="Churn" if label == 1 else "No Churn",
        risk_classification=classify_risk(prob),
    )