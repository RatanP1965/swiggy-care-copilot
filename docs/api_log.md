# Swiggy Care Copilot API Log & Serving Benchmark (Part F)

## 1. Server Startup

```powershell
uvicorn app:app --reload --port 8000
'''
Base URL: http://127.0.0.1:8000

Interactive docs: http://127.0.0.1:8000/docs
## 2. Batch vs. Real-Time Prediction Benchmark (`src/predict.py`)

| Mode | Workload | Total Time | Per-Order Time | Agreement vs `predict_one` (20 orders) |
|---|---|---:|---:|---:|
| **Real-time (`predict_one`)** | 100 single calls | 5,847.70 ms | **58.477 ms/order** | Baseline |
| **Batch (`predict_batch`)** | 1 call over all 4,000 orders | **327.48 ms** | **0.0819 ms/order** | **`0.00e+00`** max abs diff (`< 1e-9`) |

**Use-case reasoning:**
* **Batch mode (`predict_batch`)** is over 700× faster per order because it reads the table, builds features, and runs vectorized model inference once. It should be used for scheduled offline jobs such as generating a nightly list of high-risk orders for proactive care outreach or weekly monitoring audits.
* **Real-time mode (`predict_one`)** should be used for interactive, single-order moments—such as when a customer opens a live chat message (`POST /ask`) or an operations dashboard checks a specific order on demand (`POST /predict-risk`).
## 3. Endpoint Request/Response Log (with Millisecond Timings)

### `GET /health` — HTTP 200 (`530.32 ms`)

```json
{
  "status": "ok",
  "service": "swiggy-care-copilot",
  "model_version": "v2",
  "risk_threshold": 0.2
}
POST /predict-risk
Call 1 (High Risk) — HTTP 200 (902.34 ms)
Request:
{"order_id": "ORD000266", "customer_id": "C0001", "order_date": "2026-03-10", "order_hour": 20, "city": "Pune", "city_tier": "Metro", "cuisine_category": "Biryani", "membership_level": "Gold", "payment_mode": "UPI", "weather": "Rain", "items_count": 3, "order_value_inr": 450, "delivery_distance_km": 4.5, "promised_eta_min": 30, "actual_delivery_min": 134, "restaurant_rating": 3.5, "customer_age": 32, "customer_tenure_days": 400, "orders_last_90d": 12, "avg_order_value_inr": 380, "is_high_value_order": false}
Response:
{
  "order_id": "ORD000266",
  "refund_risk_prob": 0.727534,
  "risk_threshold": 0.2,
  "high_risk": true
}
Call 2 (Standard Risk) — HTTP 200 (85.13 ms)
Request:
{"order_id": "ORD000002", "customer_id": "C0001", "order_date": "2026-03-10", "order_hour": 20, "city": "Pune", "city_tier": "Metro", "cuisine_category": "Biryani", "membership_level": "Gold", "payment_mode": "UPI", "weather": "Clear", "items_count": 3, "order_value_inr": 450, "delivery_distance_km": 4.5, "promised_eta_min": 29, "actual_delivery_min": 37, "restaurant_rating": 4.5, "customer_age": 32, "customer_tenure_days": 400, "orders_last_90d": 12, "avg_order_value_inr": 380, "is_high_value_order": false}
Response:
{
  "order_id": "ORD000002",
  "refund_risk_prob": 0.044115,
  "risk_threshold": 0.2,
  "high_risk": false
}
Call 3 (Invalid Payload Rejected) — HTTP 422 (7.49 ms)
Request:
{"order_id": "ORD000001", "order_value_inr": -50}
Response: Rejected with HTTP 422 (Field required for missing cleaned-order fields and Input should be greater than 0 for order_value_inr: -50).

POST /triage
Call 1 (Late Delivery) — HTTP 200 (74.33 ms)
Request:
{"text": "My order is very late and rider is stuck"}
Response:
{
  "category": "late_delivery",
  "confidence": 0.6425
}
Call 2 (Payment Failure) — HTTP 200 (22.98 ms)
Request:
{"text": "Money was debited from my UPI but order failed"}
Response:
{
  "category": "payment_failure",
  "confidence": 0.7592
}
Call 3 (Invalid Payload Rejected) — HTTP 422 (2.96 ms)
Request:
{"text": " "}
Response:
{
  "detail": [
    {
      "type": "string_too_short",
      "loc": ["body", "text"],
      "msg": "String should have at least 3 characters",
      "input": " ",
      "ctx": {"min_length": 3}
    }
  ]
}
POST /ask
Call 1 (Order Delay + Compensation + Risk) — HTTP 200 (867.61 ms)
Request:
{"message": "ORD000266 was delivered so late, what do I get?", "session_id": "s1"}
Response:
{
  "session_id": "s1",
  "answer": "Order ORD000266 (promised 30 min, actual 134 min) had a delay of 104 min. Compensation under P01: INR 100. Refund risk: 66.81% (high_risk=True). [P01]",
  "tools_called": ["get_order_details", "check_delay_compensation", "predict_refund_risk"]
}
Call 2 (Policy Question) — HTTP 200 (98.87 ms)
Request:
{"message": "How long does a card refund take?", "session_id": "s1"}
Response:
{
  "session_id": "s1",
  "answer": "Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02]",
  "tools_called": ["search_policy"]
}
Call 3 (Invalid Payload Rejected) — HTTP 422 (4.39 ms)
Request:
{"message": "   ", "session_id": "s1"}
Response:
{
  "detail": "Message must not be empty or whitespace."
}
---
