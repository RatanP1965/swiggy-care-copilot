class ConversationMemory:
    """Simple sliding-window memory for multi-turn agent conversations."""

    def __init__(self, max_turns: int = 10):
        self.max_turns = max_turns
        self.history: list[dict] = []

    def add(self, role: str, content: str):
        self.history.append({"role": role, "content": content})
        if len(self.history) > self.max_turns * 2:
            self.history = self.history[-self.max_turns * 2 :]

    def get_history(self) -> list[dict]:
        return list(self.history)

    def clear(self):
        self.history.clear()