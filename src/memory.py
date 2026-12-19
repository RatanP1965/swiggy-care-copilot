import re
from src.rag import cosine_sim, embed_texts

MAX_CONTEXT_TOKENS = 150


class Memory:
    """Three-part conversation memory: buffer, key facts, and vector memory."""

    def __init__(self, max_context_tokens: int = MAX_CONTEXT_TOKENS):
        self.max_context_tokens = max_context_tokens
        self.buffer: list[dict] = []          # [{"role": "user"|"AI", "text": "..."}]
        self.key_facts: dict = {}             # name, city, last_order_id
        self.vector_store: list[dict] = []    # [{"turn": int, "text": str, "vector": list[float]}]
        self._user_turn_count = 0

    def _update_key_facts(self, text: str):
        # Name: "I am <Name>" or "My name is <Name>"
        m_name = re.search(r"\b(?:I am|My name is)\s+([A-Z][a-z]+)", text)
        if m_name:
            self.key_facts["name"] = m_name.group(1)

        # City: "from <City>"
        m_city = re.search(r"\bfrom\s+([A-Z][a-z]+)", text)
        if m_city:
            self.key_facts["city"] = m_city.group(1)

        # Valid order ID (ORD + 6 digits)
        m_ord = re.search(r"\b(ORD\d{6})\b", text.upper())
        if m_ord:
            self.key_facts["last_order_id"] = m_ord.group(1)

    def add_user(self, text: str) -> int:
        self._user_turn_count += 1
        turn_no = self._user_turn_count
        self.buffer.append({"role": "user", "text": text})
        self._update_key_facts(text)
        vec = embed_texts([text])[0].tolist()
        self.vector_store.append({"turn": turn_no, "text": text, "vector": vec})
        return turn_no

    def add_ai(self, text: str):
        self.buffer.append({"role": "AI", "text": text})

    def get_fact(self, key: str, default=None):
        return self.key_facts.get(key, default)

    def recall(self, query: str, k: int = 2, exclude_last: bool = True) -> list[dict]:
        """Return the k most similar past user turns by cosine similarity."""
        candidates = self.vector_store[:-1] if exclude_last and len(self.vector_store) > 1 else self.vector_store
        if not candidates:
            return []
        q_vec = embed_texts([query])[0]
        scored = []
        for entry in candidates:
            score = cosine_sim(q_vec, entry["vector"])
            scored.append({"turn": entry["turn"], "text": entry["text"], "score": round(score, 4)})
        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[:k]

    def history_for_prompt(self) -> tuple[str, int, bool]:
        """Return most recent buffer turns fitting within MAX_CONTEXT_TOKENS (whitespace words)."""
        kept = []
        total_words = 0
        dropped = False

        for msg in reversed(self.buffer):
            line = f"{msg['role']}: {msg['text']}"
            words = len(line.split())
            if total_words + words <= self.max_context_tokens:
                kept.append(line)
                total_words += words
            else:
                dropped = True
                break

        kept.reverse()
        return "\n".join(kept), total_words, dropped