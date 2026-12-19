import os
import re
import pandas as pd

from src.predict import load_model, RISK_THRESHOLD
from src.rag import retrieve

ORDERS_CLEAN_PATH = os.path.join("data", "processed", "orders_clean.csv")
ORDERS_MODEL_PATH = os.path.join("data", "processed", "orders_model.csv")

ORDER_ID_RE = re.compile(r"^ORD\d{6}$")


def get_order_details(order_id: str) -> dict:
    """Look up a cleaned order by ID and return key delivery and customer fields."""
    if not isinstance(order_id, str) or not ORDER_ID_RE.match(order_id.strip().upper()):
        return {"error": f"Malformed order_id '{order_id}'. Expected ORD followed by exactly 6 digits."}

    oid = order_id.strip().upper()
    if not os.path.exists(ORDERS_CLEAN_PATH):
        return {"error": f"Cleaned orders file not found at {ORDERS_CLEAN_PATH}."}

    df = pd.read_csv(ORDERS_CLEAN_PATH)
    match = df[df["order_id"].astype(str) == oid]
    if match.empty:
        return {"error": f"Order '{oid}' not found."}

    row = match.iloc[0]
    promised = int(row["promised_eta_min"])
    actual = int(row["actual_delivery_min"])
    return {
        "order_id": oid,
        "city": str(row["city"]),
        "payment_mode": str(row["payment_mode"]),
        "promised_eta_min": promised,
        "actual_delivery_min": actual,
        "delay_min": max(0, actual - promised),
        "order_value_inr": int(row["order_value_inr"]),
        "membership_level": str(row["membership_level"]),
    }


def check_delay_compensation(order_id: str) -> dict:
    """Apply policy P01 late-delivery compensation rules to an order."""
    details = get_order_details(order_id)
    if "error" in details:
        return details

    delay = details["delay_min"]
    if delay >= 60:
        amount = 100
    elif delay >= 30:
        amount = 50
    else:
        amount = 0

    return {
        "order_id": details["order_id"],
        "promised_eta_min": details["promised_eta_min"],
        "actual_delivery_min": details["actual_delivery_min"],
        "delay_min": delay,
        "compensation_inr": amount,
        "policy_id": "P01",
    }


def predict_refund_risk(order_id: str) -> dict:
    """Predict refund risk probability for an order using models/model_v2.pkl."""
    if not isinstance(order_id, str) or not ORDER_ID_RE.match(order_id.strip().upper()):
        return {"error": f"Malformed order_id '{order_id}'. Expected ORD followed by exactly 6 digits."}

    oid = order_id.strip().upper()
    if not os.path.exists(ORDERS_MODEL_PATH):
        return {"error": f"Model orders file not found at {ORDERS_MODEL_PATH}."}

    df = pd.read_csv(ORDERS_MODEL_PATH)
    match = df[df["order_id"].astype(str) == oid]
    if match.empty:
        return {"error": f"Order '{oid}' not found."}

    artifact = load_model("v2")
    row = pd.get_dummies(match.copy(), columns=["segment"], drop_first=False, dtype=int)
    for col in artifact["feature_cols"]:
        if col not in row.columns:
            row[col] = 0
    X = row[artifact["feature_cols"]].astype(float)
    if artifact["scaler"] is not None:
        X = artifact["scaler"].transform(X)

    prob = float(artifact["model"].predict_proba(X)[0, 1])
    return {
        "order_id": oid,
        "refund_risk_prob": round(prob, 4),
        "threshold": RISK_THRESHOLD,
        "high_risk": bool(prob >= RISK_THRESHOLD),
    }


def search_policy(query: str) -> dict:
    """Search the Swiggy Care Policy Handbook (Part D) and return the top-3 chunks."""
    results = retrieve(query, k=3)
    return {
        "query": query,
        "results": results,
    }