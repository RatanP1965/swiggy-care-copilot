from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.agent import run_agent
from src.memory import Memory
from src.predict import RISK_THRESHOLD, predict_one
from src.text import classify_ticket

app = FastAPI(
    title="Swiggy Care Copilot API",
    description="End-to-end care copilot serving refund-risk prediction, ticket triage, and the RAG-backed care agent.",
    version="1.0.0",
)

# One Memory instance per session_id
SESSIONS: dict[str, Memory] = {}


class OrderInput(BaseModel):
    order_id: str = Field(default="ORD000001", min_length=1)
    customer_id: str = Field(..., min_length=1)
    order_date: str = Field(..., min_length=8)
    order_hour: int = Field(..., ge=0, le=23)
    city: str = Field(..., min_length=1)
    city_tier: str = Field(..., min_length=1)
    cuisine_category: str = Field(..., min_length=1)
    membership_level: str = Field(..., min_length=1)
    payment_mode: str = Field(..., min_length=1)
    weather: str = Field(..., min_length=1)
    items_count: int = Field(..., ge=1)
    order_value_inr: float = Field(..., gt=0)
    delivery_distance_km: float = Field(..., gt=0)
    promised_eta_min: int = Field(..., gt=0)
    actual_delivery_min: int = Field(..., gt=0)
    restaurant_rating: float = Field(..., ge=1.0, le=5.0)
    customer_age: float = Field(..., ge=18, le=100)
    customer_tenure_days: int = Field(..., ge=0)
    orders_last_90d: int = Field(..., ge=0)
    avg_order_value_inr: float = Field(..., gt=0)
    is_high_value_order: bool = False


class TriageInput(BaseModel):
    text: str = Field(..., min_length=3)


class AskInput(BaseModel):
    message: str = Field(..., min_length=1)
    session_id: str = Field(default="default", min_length=1)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "service": "swiggy-care-copilot",
        "model_version": "v2",
        "risk_threshold": RISK_THRESHOLD,
    }


@app.post("/predict-risk")
def predict_risk(order: OrderInput):
    try:
        prob = float(predict_one(order.model_dump()))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {
        "order_id": order.order_id,
        "refund_risk_prob": round(prob, 6),
        "risk_threshold": RISK_THRESHOLD,
        "high_risk": bool(prob >= RISK_THRESHOLD),
    }


@app.post("/triage")
def triage(req: TriageInput):
    if not req.text.strip():
        raise HTTPException(status_code=422, detail="Ticket text must not be empty or whitespace.")
    category, confidence = classify_ticket(req.text)
    return {
        "category": category,
        "confidence": round(float(confidence), 4),
    }


@app.post("/ask")
def ask(req: AskInput):
    if not req.message.strip():
        raise HTTPException(status_code=422, detail="Message must not be empty or whitespace.")
    if req.session_id not in SESSIONS:
        SESSIONS[req.session_id] = Memory()
    res = run_agent(req.message, SESSIONS[req.session_id])
    return {
        "session_id": req.session_id,
        "answer": res["answer"],
        "tools_called": res["tools_called"],
        "trace": res["trace"],
    }