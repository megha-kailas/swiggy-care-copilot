"""FastAPI application for the Swiggy Care Copilot."""

from pathlib import Path
import sys
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

# Ensure imports work when launched from the repository root.
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.predict import load_model, predict_one, RISK_THRESHOLD
from src.text import classify_ticket
from src.agent import run_agent
from src.memory import Memory


app = FastAPI(
    title="Swiggy Care Copilot API",
    description="Refund risk prediction, ticket triage and policy care assistant.",
    version="1.0.0",
)

MODEL_VERSION = "v2"

# One conversation memory per session ID.
sessions: dict[str, Memory] = {}


class OrderInput(BaseModel):
    """Cleaned order fields required by the refund-risk model."""

    model_config = ConfigDict(extra="forbid")

    customer_id: str = Field(min_length=1)
    order_date: str = Field(min_length=1)
    order_hour: int = Field(ge=0, le=23)
    city: str = Field(min_length=1)
    city_tier: str = Field(min_length=1)
    cuisine_category: str = Field(min_length=1)
    membership_level: str = Field(min_length=1)
    payment_mode: str = Field(min_length=1)
    weather: str = Field(min_length=1)
    items_count: int = Field(ge=1)
    order_value_inr: float = Field(gt=0)
    delivery_distance_km: float = Field(ge=0)
    promised_eta_min: int = Field(gt=0)
    actual_delivery_min: int = Field(gt=0)
    restaurant_rating: float = Field(ge=0, le=5)
    customer_age: float = Field(gt=0)
    customer_tenure_days: int = Field(ge=0)
    orders_last_90d: int = Field(ge=0)
    avg_order_value_inr: float = Field(ge=0)


class TriageInput(BaseModel):
    """Ticket text submitted for classification."""

    model_config = ConfigDict(extra="forbid")

    ticket_text: str = Field(min_length=3, max_length=5000)


class AskInput(BaseModel):
    """Customer message and conversation session identifier."""

    model_config = ConfigDict(extra="forbid")

    message: str = Field(min_length=1, max_length=5000)
    session_id: str = Field(min_length=1, max_length=100)


@app.get("/health")
def health() -> dict[str, str]:
    """Return API status and the configured model version."""

    try:
        load_model(MODEL_VERSION)
    except (FileNotFoundError, ValueError):
        raise HTTPException(
            status_code=503,
            detail="Refund-risk model is unavailable.",
        )

    return {
        "status": "healthy",
        "model_version": MODEL_VERSION,
    }


@app.post("/predict-risk")
def predict_risk(payload: OrderInput) -> dict[str, Any]:
    """Predict refund risk for one cleaned order."""

    try:
        order = payload.model_dump()
        probability = predict_one(order, version=MODEL_VERSION)

        return {
            "customer_id": order["customer_id"],
            "refund_risk_probability": probability,
            "risk_threshold": RISK_THRESHOLD,
            "predicted_risky": probability >= RISK_THRESHOLD,
            "model_version": MODEL_VERSION,
        }

    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except FileNotFoundError:
        raise HTTPException(
            status_code=503,
            detail="Required model or data artifact is unavailable.",
        )


@app.post("/triage")
def triage(payload: TriageInput) -> dict[str, Any]:
    """Classify a customer-care ticket."""

    try:
        category, confidence = classify_ticket(payload.ticket_text)

        return {
            "category": category,
            "confidence": float(confidence),
        }

    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=422, detail=str(exc))


@app.post("/ask")
def ask(payload: AskInput) -> dict[str, Any]:
    """Run the care agent with persistent memory for this session."""

    session_id = payload.session_id

    if session_id not in sessions:
        sessions[session_id] = Memory()

    try:
        result = run_agent(payload.message, sessions[session_id])

        return {
            "session_id": session_id,
            "answer": result["answer"],
            "trace": result["trace"],
        }

    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc))
