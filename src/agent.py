import re
from src.tools import (
    tool_classify_ticket,
    tool_search_policy,
    tool_predict_refund_risk,
)
from src.memory import ConversationMemory
from src.llm import synthesize_response


class SwiggyCareAgent:
    def __init__(self):
        self.memory = ConversationMemory(max_turns=10)

    def _extract_order_id(self, text: str) -> str | None:
        match = re.search(r"\bORD\d+\b", text.upper())
        return match.group(0) if match else None

    def handle_message(self, user_message: str) -> dict:
        self.memory.add("user", user_message)

        # 1. Classify ticket text (Part C)
        cls_out = tool_classify_ticket(user_message)

        # 2. Retrieve relevant policy via RAG (Part D)
        policy_out = tool_search_policy(user_message, top_k=2)

        # 3. If an order ID is present, predict refund risk (Part B)
        order_id = self._extract_order_id(user_message)
        risk_out = tool_predict_refund_risk(order_id) if order_id else None

        # 4. Synthesize grounded response
        reply = synthesize_response(
            user_query=user_message,
            classification=cls_out,
            policy_hits=policy_out.get("results", []),
            risk_result=risk_out,
        )
        self.memory.add("assistant", reply)

        return {
            "order_id": order_id,
            "classification": cls_out,
            "policy": policy_out,
            "refund_risk": risk_out,
            "reply": reply,
        }


def main():
    agent = SwiggyCareAgent()
    test_messages = [
        "My order ORD000010 is delayed by 55 minutes and I want a refund.",
        "My cold coffee was missing from the package when it arrived.",
        "Money was deducted from my card but the order failed and shows pending.",
    ]

    for i, msg in enumerate(test_messages, 1):
        print(f"\n{'=' * 60}")
        print(f"TEST CASE {i}: {msg}")
        print("=" * 60)
        res = agent.handle_message(msg)
        print(res["reply"])


if __name__ == "__main__":
    main()