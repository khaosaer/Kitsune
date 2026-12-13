"""Memory store with relevance ranking (keyword overlap x recency x usage) and undo."""
from __future__ import annotations

import re
import time

from .db import DB

STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "have", "will",
    "just", "your", "about", "into", "over", "them", "they", "what", "when",
    "where", "which", "who", "how", "why", "you", "are", "was", "were", "can",
    "could", "should", "would", "there", "their", "then", "than", "but", "not",
}

_WORD_RE = re.compile(r"[a-z0-9']+", re.IGNORECASE)


def _tokens(text: str) -> set[str]:
    return {
        w.lower() for w in _WORD_RE.findall(text or "")
        if len(w) >= 3 and w.lower() not in STOPWORDS
    }


class MemoryStore:
    def __init__(self, db: DB):
        self.db = db

    def save(self, text: str, kind: str = "fact") -> int | None:
        text = (text or "").strip()
        if not text:
            return None
        if self.db.memory_exists(text):
            return None
        return self.db.add_memory(text, kind)

    def update(self, mid: int, text: str, kind: str | None = None) -> bool:
        clean = (text or "").strip()
        if not clean:
            return False
        return self.db.update_memory(mid, clean, kind)

    def rank(self, query: str, limit: int = 5, bump: bool = True) -> list[dict]:
        """Return memories relevant to `query`, best first."""
        rows = self.db.list_memories(limit=1000)
        if not rows:
            return []
        q_tokens = _tokens(query)
        now = time.time()
        scored = []
        for row in rows:
            m_tokens = _tokens(row["text"])
            overlap = len(q_tokens & m_tokens)
            if overlap == 0:
                continue
            age_days = max(0.0, (now - row["created_at"]) / 86400)
            recency = 1.0 / (1.0 + age_days / 30.0)
            usage = 1.0 + 0.1 * row["use_count"]
            scored.append((overlap * recency * usage, row))
        scored.sort(key=lambda t: t[0], reverse=True)
        top = [row for _, row in scored[:limit]]
        if bump and top:
            now = time.time()
            for row in top:
                self.db.exec(
                    "UPDATE memories SET use_count = use_count + 1, last_used_at = ? WHERE id = ?",
                    (now, row["id"]),
                )
        return top

    def all(self, limit: int = 500) -> list[dict]:
        return self.db.list_memories(limit)

    def delete(self, mid: int) -> bool:
        return self.db.delete_memory(mid)

    def undo_last(self) -> dict | None:
        return self.db.undo_last_memory_change()

    def undo_count(self) -> int:
        return self.db.memory_history_count()
