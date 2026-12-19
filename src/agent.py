import re
from src.llm import build_prompt, mock_llm
from src.memory import Memory
from src.text import classify_ticket
from src.tools import (
    check_delay_compensation,
    get_order_details,
    predict_refund_risk,
    search_policy,
)

# Matches any ORD followed by 1+ digits (to catch malformed IDs like ORD00026)
ANY_ORD_RE = re.compile(r"\bORD\d+\b", re.IGNORECASE)
VALID_ORD_RE = re.compile(r"^ORD\d{6}$")


def _extract_order_token(text: str) -> str | None:
    m = ANY_ORD_RE.search(text)
    return m.group(0).upper() if m else None


def _is_memory_name_order_query(text: str) -> bool:
    low = text.lower()
    return ("remind me" in low) or ("what is my name" in low) or ("which order" in low)


def _is_recall_earlier_query(text: str) -> bool:
    low = text.lower()
    return ("what did i ask earlier" in low) or ("earlier about" in low)


def _is_late_or_comp_query(text: str) -> bool:
    low = text.lower()
    return any(w in low for w in ["late", "delay", "compensation", "wait", "arrived"])


def run_agent(message: str, session: Memory | None = None) -> dict:
    """Perceive -> Reason -> Act -> Observe agent loop returning answer and trace."""
    if session is None:
        session = Memory()

    trace: list[dict] = []

    # Validation: empty / whitespace message
    if not message or not message.strip():
        ans = "Please enter a valid message so I can help you with your Swiggy order or policy question."
        return {"answer": ans, "trace": trace, "tools_called": []}

    # Perceive
    order_token = _extract_order_token(message)
    category, conf = classify_ticket(message)
    session.add_user(message)

    # Validation: malformed order ID -> refuse with NO tool call
    if order_token and not VALID_ORD_RE.match(order_token):
        ans = (
            f"Sorry, '{order_token}' is not a valid order ID. "
            "Order IDs must start with ORD followed by exactly 6 digits (for example, ORD000266)."
        )
        session.add_ai(ans)
        return {"answer": ans, "trace": trace, "tools_called": []}

    # Determine order ID (explicit or remembered for lateness/compensation follow-ups)
    active_oid = order_token
    used_remembered_oid = False
    if not active_oid and _is_late_or_comp_query(message):
        remembered = session.get_fact("last_order_id")
        if remembered:
            active_oid = remembered
            used_remembered_oid = True

    tools_called: list[str] = []
    context_chunks: list[dict] = []

    # Case A: Memory recall — key facts ("Remind me which order ... and what is my name?")
    if _is_memory_name_order_query(message):
        name = session.get_fact("name", "unknown")
        oid = session.get_fact("last_order_id", "none")
        city = session.get_fact("city", "unknown")
        fact_text = f"Customer name: {name}; city: {city}; last order complained about: {oid}."
        context_chunks.append({"id": "MEMORY", "text": fact_text})
        thought = "User is asking about previously stated personal details and order ID from key facts."
        trace.append({
            "thought": thought,
            "action": "read_key_facts",
            "action_input": {"keys": ["name", "city", "last_order_id"]},
            "observation": fact_text,
        })

    # Case B: Vector memory recall ("What did I ask earlier about ...")
    elif _is_recall_earlier_query(message):
        recalled = session.recall(message, k=2, exclude_last=True)
        if recalled:
            top = recalled[0]
            mem_text = f"Earlier in turn {top['turn']} (similarity {top['score']:.4f}), you asked: \"{top['text']}\""
            context_chunks.append({"id": "MEMORY", "text": mem_text})
            trace.append({
                "thought": "User is asking about an earlier turn; searching vector memory.",
                "action": "vector_recall",
                "action_input": {"query": message, "k": 2},
                "observation": recalled,
            })
        else:
            context_chunks.append({"id": "MEMORY", "text": "No earlier matching turn found in memory."})

    # Case C: Valid order ID present -> get_order_details first
    elif active_oid:
        thought = (
            f"Using remembered order {active_oid} to check delivery delay and compensation."
            if used_remembered_oid
            else f"Detected valid order ID {active_oid} (category: {category}, conf: {conf:.2f}). Looking up order details first."
        )
        details = get_order_details(active_oid)
        tools_called.append("get_order_details")
        trace.append({
            "thought": thought,
            "action": "get_order_details",
            "action_input": {"order_id": active_oid},
            "observation": details,
        })

        # Unknown well-formed order ID -> ONLY get_order_details called, then polite refusal
        if "error" in details:
            ans = f"Sorry, I could not find order {active_oid} in our records. Please double-check the order ID."
            session.add_ai(ans)
            return {"answer": ans, "trace": trace, "tools_called": tools_called}

        comp = check_delay_compensation(active_oid)
        tools_called.append("check_delay_compensation")
        trace.append({
            "thought": f"Checking policy P01 late-delivery compensation for {active_oid}.",
            "action": "check_delay_compensation",
            "action_input": {"order_id": active_oid},
            "observation": comp,
        })

        risk = predict_refund_risk(active_oid)
        tools_called.append("predict_refund_risk")
        trace.append({
            "thought": f"Scoring refund risk for {active_oid} using model_v2.",
            "action": "predict_refund_risk",
            "action_input": {"order_id": active_oid},
            "observation": risk,
        })

        summary = (
            f"Order {active_oid} (promised {comp['promised_eta_min']} min, actual {comp['actual_delivery_min']} min) "
            f"had a delay of {comp['delay_min']} min. Compensation under P01: INR {comp['compensation_inr']}."
        )
        if not ("error" in risk):
            summary += f" Refund risk: {risk['refund_risk_prob']:.2%} (high_risk={risk['high_risk']})."
        context_chunks.append({"id": "P01", "text": summary})

    # Case D: Policy / general question -> search_policy
    else:
        pol = search_policy(message)
        tools_called.append("search_policy")
        trace.append({
            "thought": f"No order ID detected (category: {category}, conf: {conf:.2f}); searching policy handbook.",
            "action": "search_policy",
            "action_input": {"query": message},
            "observation": pol,
        })
        for r in pol.get("results", []):
            context_chunks.append({"id": r["id"], "text": r["text"]})

    # Observe & synthesize through build_prompt + mock_llm
    hist_str, buf_tokens, dropped = session.history_for_prompt()
    prompt = build_prompt(message, context_chunks, history=hist_str)
    ans = mock_llm(prompt)
    session.add_ai(ans)

    return {
        "answer": ans,
        "trace": trace,
        "tools_called": tools_called,
        "buffer_tokens": buf_tokens,
        "turns_dropped": dropped,
    }


def main():
    print("================ 8 SINGLE-MESSAGE SCENARIOS ================")
    scenarios = [
        "ORD000266 was delivered so late, what do I get?",
        "Order ORD000047 arrived late",
        "ORD000009 reached after a long wait",
        "ORD000001 was a bit late",
        "ORD000002 was fine, just checking the status",
        "ORD999999 never reached me",
        "Where is ORD00026?",
        "How long does a card refund take?",
    ]
    for i, msg in enumerate(scenarios, 1):
        res = run_agent(msg, Memory())
        print(f"\n[{i}] User: {msg}")
        print(f"    Tools: {res['tools_called']}")
        print(f"    Answer: {res['answer']}")

    print("\n================ 12-TURN SCRIPTED SESSION ================")
    scripted = [
        "Hi, I am Aarav from Pune.",
        "My order ORD000266 was very late.",
        "Will I get any compensation for it?",
        "Also what is the refund timeline for UPI?",
        "Can I use two promo codes next time?",
        "How do I change my registered mobile number?",
        "Do Gold members get free delivery?",
        "The app freezes on the cart page.",
        "What is the cancellation fee after the restaurant accepts?",
        "Is Cash on Delivery allowed for a 2500 rupee order?",
        "Remind me which order I complained about and what is my name?",
        "What did I ask earlier about changing my number?",
    ]
    sess = Memory()
    for t, msg in enumerate(scripted, 1):
        res = run_agent(msg, sess)
        print(f"\nTurn {t}: {msg}")
        print(f"  Tools: {res['tools_called']} | buf_tokens={res.get('buffer_tokens', 0)} | dropped={res.get('turns_dropped', False)}")
        print(f"  AI: {res['answer']}")


if __name__ == "__main__":
    main()