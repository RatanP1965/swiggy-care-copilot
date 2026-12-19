import os
import json
import pandas as pd
from src.text import classify_ticket
from src.rag import retrieve_policy
from src.predict import predict_one, RISK_THRESHOLD

ORDERS_CLEAN_PATH = os.path.join("data", "processed", "orders_model.csv")


def tool_classify_ticket(ticket_text: str) -> dict:
    """Classify a customer support ticket into one of 6 categories."""
    category, confidence = classify_ticket(ticket_text)
    return {
        "tool": "classify_ticket",
        "category": category,
        "confidence": round(confidence, 4),
    }


def tool_search_policy(query: str, top_k: int = 2) -> dict:
    """Retrieve the most relevant Swiggy policy chunks from ChromaDB."""
    hits = retrieve_policy(query, top_k=top_k)
    return {
        "tool": "search_policy",
        "results": hits,
    }

from src.predict import load_model, RISK_THRESHOLD


def tool_predict_refund_risk(order_id: str) -> dict:
    """Look up an order in orders_model.csv and predict its refund risk probability."""
    if not os.path.exists(ORDERS_CLEAN_PATH):
        return {
            "tool": "predict_refund_risk",
            "error": f"Orders file not found at {ORDERS_CLEAN_PATH}",
        }
    df = pd.read_csv(ORDERS_CLEAN_PATH)
    match = df[df["order_id"].astype(str) == str(order_id)]
    if match.empty:
        return {
            "tool": "predict_refund_risk",
            "order_id": order_id,
            "found": False,
            "message": f"Order {order_id} not found in records.",
        }

    artifact = load_model("v2")
    row = pd.get_dummies(match.copy(), columns=["segment"], drop_first=False, dtype=int)
    for col in artifact["feature_cols"]:
        if col not in row.columns:
            row[col] = 0
    X = row[artifact["feature_cols"]].astype(float)
    if artifact["scaler"] is not None:
        X = artifact["scaler"].transform(X)

    prob = float(artifact["model"].predict_proba(X)[0, 1])
    is_high_risk = prob >= RISK_THRESHOLD
    return {
        "tool": "predict_refund_risk",
        "order_id": order_id,
        "found": True,
        "refund_risk_prob": round(prob, 4),
        "threshold": RISK_THRESHOLD,
        "high_risk": bool(is_high_risk),
    }
TOOLS_REGISTRY = {
    "classify_ticket": tool_classify_ticket,
    "search_policy": tool_search_policy,
    "predict_refund_risk": tool_predict_refund_risk,
}