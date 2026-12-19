def synthesize_response(
    user_query: str,
    classification: dict,
    policy_hits: list[dict],
    risk_result: dict | None = None,
) -> str:
    """Generate a grounded, policy-compliant support response."""
    category = classification.get("category", "general")
    conf = classification.get("confidence", 0.0)

    lines = [
        f"**Detected Issue:** `{category}` (confidence: {conf:.2f})",
    ]

    if risk_result and risk_result.get("found"):
        risk_label = "HIGH RISK" if risk_result["high_risk"] else "Standard Risk"
        lines.append(
            f"**Order `{risk_result['order_id']}` Refund Risk:** "
            f"`{risk_result['refund_risk_prob']:.2%}` ({risk_label}, threshold: {risk_result['threshold']})"
        )

    lines.append("\n**Relevant Policy:**")
    if policy_hits:
        top = policy_hits[0]
        clean_snippet = top["text"].replace("\ufeff", "").strip()
        lines.append(f"- *Source: `{top['source']}` (score: {top['score']:.4f})*")
        lines.append(f"- {clean_snippet}")
    else:
        lines.append("- No specific policy document matched this request.")

    lines.append("\n**Recommended Action:**")
    if risk_result and risk_result.get("high_risk"):
        lines.append(
            "Priority escalation recommended: proactively offer an instant resolution "
            "(coupon/refund per policy) to prevent churn and reduce refund escalation cost."
        )
    elif category == "late_delivery":
        lines.append("Check actual delay against the 45/60-minute ETA threshold and issue coupon or full refund if eligible.")
    elif category == "wrong_or_missing_item":
        lines.append("Request a photo of the order and receipt within 2 hours of delivery, then process item refund.")
    elif category == "payment_failure":
        lines.append("Advise the customer of the 5–7 business day bank auto-reversal window; provide an ARN if overdue.")
    else:
        lines.append("Review ticket details and follow up with standard support resolution.")

    return "\n".join(lines)