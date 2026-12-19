# # Swiggy Care Copilot API Log (Part F)

## 1. Server Startup

```powershell
uvicorn app:app --reload --port 8000
Base URL : http://127.0.0.1:8000
Interactive Swagger UI: http://127.0.0.1:8000/docs
##2. Endpoint Verification Logs
GET /health
{
    "status": "ok",
    "service": "swiggy-care-copilot"
}
POST /chat
Request:
{
    "text": "My order ORD000010 is delayed by 55 minutes and I want a refund."
}
Response:
{
    "order_id": "ORD000010",
    "classification": {
        "tool": "classify_ticket",
        "category": "late_delivery",
        "confidence": 0.565
    },
    "policy": {
        "tool": "search_policy",
        "results": [
            {
                "id": "late_delivery.md_chunk_0",
                "source": "late_delivery.md",
                "score": 0.6197,
                "text": "# Late Delivery Policy If an order is delayed beyond 45 minutes past the promised ETA without prior notice, the customer is eligible for a 50% coupon or full refund upon cancellation. Orders delayed over 60 minutes qualify for a full refund if the customer declines delivery."
            },
            {
                "id": "missing_item.md_chunk_0",
                "source": "missing_item.md",
                "score": 0.5414,
                "text": "# Missing or Wrong Item Policy If an item is missing or incorrect, customers must report it within 2 hours of delivery with a photo of the order and receipt. Verified missing items are refunded in full to the original payment method within 3 to 5 business days, or instantly to Swiggy Money."
            }
        ]
    },
    "refund_risk": {
        "tool": "predict_refund_risk",
        "order_id": "ORD000010",
        "found": true,
        "refund_risk_prob": 0.059,
        "threshold": 0.2,
        "high_risk": false
    },
    "reply": "**Detected Issue:** `late_delivery` (confidence: 0.56)\n**Order `ORD000010` Refund Risk:** `5.90%` (Standard Risk, threshold: 0.2)\n\n**Relevant Policy:**\n- *Source: `late_delivery.md` (score: 0.6197)*\n- # Late Delivery Policy If an order is delayed beyond 45 minutes past the promised ETA without prior notice, the customer is eligible for a 50% coupon or full refund upon cancellation. Orders delayed over 60 minutes qualify for a full refund if the customer declines delivery.\n\n**Recommended Action:**\nCheck actual delay against the 45/60-minute ETA threshold and issue coupon or full refund if eligible."
}
POST /classify
Request:
{
    "text": "Money was deducted from my card but the order failed."
}
Response:
{
    "tool": "classify_ticket",
    "category": "payment_failure",
    "confidence": 0.7347
}
---
###### 2. Commit & Push Part F (Final Project Push)

In your terminal at **`C:\swiggy-care-copilot`** (stop the `uvicorn` server with `Ctrl + C` first if needed, or run from the second terminal after `cd C:\swiggy-care-copilot`):

```powershell
