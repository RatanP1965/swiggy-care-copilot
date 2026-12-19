import os
import re
from src.rag import IN_SCOPE_QUESTIONS, load_store, retrieve

SYSTEM_PROMPT_PATH = os.path.join("prompts", "system_prompt.md")
MIN_SCORE = 0.35

OUT_OF_SCOPE_QUESTIONS = [
    "What is the capital of Australia?",
    "Recommend a good laptop under 60000 rupees",
    "How do I invest in mutual funds?",
]


def _load_static_prompt() -> str:
    if os.path.exists(SYSTEM_PROMPT_PATH):
        with open(SYSTEM_PROMPT_PATH, "r", encoding="utf-8") as f:
            return f.read().strip()
    return (
        "Goal:\nAnswer only from the provided context.\n\n"
        "Constraint:\nCite the source tag in square brackets, stay under 80 words, "
        "and say 'No policy found for this question.' if context is insufficient.\n\n"
        "Format:\n<Answer> [<SOURCE_TAG>]\n\n"
        "Example:\nQuestion: UPI debited?\nContext: [P05] Reversed in 48 hours.\n"
        "Answer: Reversed in 48 hours. [P05]\n\n"
        "Question: Capital of Australia?\nContext: INSUFFICIENT\n"
        "Answer: No policy found for this question."
    )


def build_prompt(query: str, chunks: list[dict], history: str = "") -> str:
    """Build a prompt with Goal, Context, Constraint, Format, and Example sections."""
    static = _load_static_prompt()
    ctx_lines = []
    if not chunks:
        ctx_lines.append("INSUFFICIENT")
    else:
        for ch in chunks:
            tag = ch.get("id", "POLICY")
            tag_fmt = tag if tag.startswith("[") else f"[{tag}]"
            text = ch.get("text", "").strip()
            ctx_lines.append(f"{tag_fmt} {text}")

    context_block = "\n".join(ctx_lines)
    hist_block = f"\nHistory:\n{history.strip()}\n" if history else ""

    return (
        f"Goal:\nAnswer the customer's question accurately using only the Context below.\n"
        f"{hist_block}\n"
        f"Context:\n{context_block}\n\n"
        f"Constraint:\nAnswer only from the Context, cite the source tag in square brackets, "
        f"say 'No policy found for this question.' when context is insufficient, and keep the answer under 80 words.\n\n"
        f"Format:\n<Grounded answer> [<SOURCE_TAG>]\n\n"
        f"Example:\n"
        f"Example 1: Amount debited from UPI? -> If money is deducted but the order is not confirmed, the amount is reversed automatically within 48 hours. [P05]\n"
        f"Example 2: What is the capital of Australia? -> No policy found for this question.\n\n"
        f"Question:\n{query}\n\n"
        f"Reference:\n{static}"
    )


def mock_llm(prompt: str) -> str:
    """Deterministic mock LLM that parses the Context section and cites the first chunk."""
    m = re.search(r"Context:\n(.*?)\n\nConstraint:", prompt, flags=re.DOTALL)
    if not m:
        return "No policy found for this question."
    ctx = m.group(1).strip()
    if not ctx or ctx.upper().startswith("INSUFFICIENT"):
        return "No policy found for this question."

    # Take first full chunk (heading + body), stopping before the next [TAG] line
    first_chunk = re.split(r"\n(?=\[)", ctx, maxsplit=1)[0].strip()

    # Extract leading tag like [P05] or [MEMORY] across multiple lines
    tm = re.match(r"^\[([^\]]+)\]\s*(.*)", first_chunk, flags=re.DOTALL)
    if not tm:
        return f"{first_chunk[:300]} [POLICY]"

    tag = tm.group(1).strip()
    body = tm.group(2).strip()
    # Strip markdown heading line (e.g. ## P02 - Refund Timelines)
    body = re.sub(r"^##\s*P\d{2}\s*[-–]\s*[^\n]+\n*", "", body).strip()
    # Collapse internal newlines for a clean single-line answer
    body = " ".join(body.split())
    # Keep under ~70 words
    words = body.split()
    if len(words) > 70:
        body = " ".join(words[:70]).rstrip(".,;") + "."
    return f"{body} [{tag}]"

def answer(query: str, store: list[dict] | None = None, min_score: float = MIN_SCORE) -> dict:
    """Retrieve top chunks, check MIN_SCORE, build prompt, and call mock_llm."""
    if store is None:
        store = load_store()
    hits = retrieve(query, k=3, store=store)
    top_score = hits[0]["score"] if hits else 0.0
    if top_score < min_score:
        prompt = build_prompt(query, [])
        return {
            "query": query,
            "answer": "No policy found for this question.",
            "top_id": hits[0]["id"] if hits else None,
            "top_score": round(top_score, 4),
            "refused": True,
            "prompt": prompt,
        }
    prompt = build_prompt(query, hits)
    ans = mock_llm(prompt)
    return {
        "query": query,
        "answer": ans,
        "top_id": hits[0]["id"],
        "top_score": round(top_score, 4),
        "refused": False,
        "prompt": prompt,
    }


def main():
    store = load_store()
    print(f"=== Hallucination Check (MIN_SCORE = {MIN_SCORE}) ===")
    in_correct = 0
    in_refused = 0
    for q, target in IN_SCOPE_QUESTIONS:
        res = answer(q, store=store)
        ok = (not res["refused"]) and (f"[{target}]" in res["answer"])
        if ok:
            in_correct += 1
        if res["refused"]:
            in_refused += 1
        print(f"[IN ] target={target} | top={res['top_id']} ({res['top_score']:.4f}) | refused={res['refused']} | {q}")

    oos_refused = 0
    for q in OUT_OF_SCOPE_QUESTIONS:
        res = answer(q, store=store)
        if res["answer"] == "No policy found for this question.":
            oos_refused += 1
        print(f"[OOS] top={res['top_id']} ({res['top_score']:.4f}) | answer={res['answer']} | {q}")

    print(f"\nIn-scope correct policy cited: {in_correct}/12 (wrongly refused: {in_refused}/12)")
    print(f"Out-of-scope correctly refused: {oos_refused}/3")


if __name__ == "__main__":
    main()