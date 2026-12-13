"""Background passes: tool-safe context compaction, idle memory extraction, auto chat titling."""
from __future__ import annotations

import asyncio
import json
import re
import time

from .db import DB

EXTRACT_PROMPT = """You extract durable facts from a conversation between a user and a local AI assistant.

Return ONLY a JSON array of short facts (one sentence each) that would be
useful to remember across future conversations: user preferences, project
details, recurring tasks, important decisions. Return [] if nothing is worth
remembering. Do not include transient chit-chat.

Conversation:
{conversation}
"""

COMPACT_PROMPT = """Summarize this conversation excerpt so it can replace the original messages.
Keep: decisions made, facts established, file paths, code written, open questions.
Be concise (max ~300 words). Do not mention the summary itself.

{conversation}
"""

TITLE_PROMPT = """Name this conversation in 2 to 5 concise words.
Reply with ONLY the title — no quotes, no emojis, no trailing punctuation.

User: {user_msg}
Assistant: {assistant_msg}
"""


def _estimate_tokens(row: dict) -> int:
    total = len(row.get("content") or "") + len(row.get("reasoning") or "") + len(row.get("tool_calls") or "")
    return total // 4


class Compactor:
    def __init__(self, db: DB, engine, compact_after: int = 48_000, keep_recent: int = 8):
        self.db = db
        self.engine = engine
        self.compact_after = compact_after
        self.keep_recent = keep_recent
        self._locks: dict[int, asyncio.Lock] = {}

    async def maybe_compact(self, conv_id: int) -> bool:
        lock = self._locks.setdefault(conv_id, asyncio.Lock())
        async with lock:
            rows = self.db.messages(conv_id)
            active = [r for r in rows if not r["compacted"]]
            est = sum(_estimate_tokens(r) for r in active)
            if est < self.compact_after:
                return False

            cut = max(0, len(active) - self.keep_recent)
            # Never split a tool-call exchange across the compaction boundary:
            # move cut backwards until active[cut] is a clean user/assistant turn boundary.
            while cut > 0 and active[cut]["role"] == "tool":
                cut -= 1
            if cut > 0 and active[cut - 1]["role"] == "assistant" and active[cut - 1].get("tool_calls"):
                cut -= 1

            older = active[:cut]
            if len(older) < 4:
                return False
            transcript = "\n".join(
                f"[{r['role']}] {r['content'][:1500]}" for r in older if (r["content"] or "").strip()
            )
            try:
                summary = await self.engine.complete(
                    [{"role": "user", "content": COMPACT_PROMPT.format(conversation=transcript)}],
                    thinking="off",
                    max_tokens=800,
                )
            except Exception:
                return False
            if not summary.strip():
                return False
            self.db.append_summary(conv_id, summary.strip())
            self.db.mark_compacted([r["id"] for r in older])
            return True


class MemoryExtractor:
    def __init__(self, db: DB, engine, enabled: bool = True, min_messages: int = 6):
        self.db = db
        self.engine = engine
        self.enabled = enabled
        self.min_messages = min_messages
        self._last_run: dict[int, float] = {}
        self._locks: dict[int, asyncio.Lock] = {}

    async def maybe_extract(self, conv_id: int) -> bool:
        if not self.enabled:
            return False
        now = time.time()
        if now - self._last_run.get(conv_id, 0) < 120:  # debounce 2 min
            return False
        rows = self.db.messages(conv_id)
        if len(rows) < self.min_messages:
            return False
        lock = self._locks.setdefault(conv_id, asyncio.Lock())
        async with lock:
            self._last_run[conv_id] = time.time()
            recent = rows[-24:]
            transcript = "\n".join(
                f"[{r['role']}] {r['content'][:600]}" for r in recent if (r["content"] or "").strip()
            )
            try:
                raw = await self.engine.complete(
                    [{"role": "user", "content": EXTRACT_PROMPT.format(conversation=transcript)}],
                    thinking="off",
                    max_tokens=600,
                )
            except Exception:
                return False
            facts = _parse_json_array(raw)
            saved = 0
            for fact in facts[:8]:
                fact = str(fact).strip()
                if fact and not self.db.memory_exists(fact):
                    self.db.add_memory(fact, "auto")
                    saved += 1
            return saved > 0


class ChatTitler:
    """Auto-names new chats from their first exchange (Rhodes.Core/Chat/ChatTitler.cs)."""

    def __init__(self, db: DB, engine):
        self.db = db
        self.engine = engine
        self._titled: set[int] = set()

    async def maybe_title(self, conv_id: int) -> str | None:
        if conv_id in self._titled:
            return None
        conv = self.db.get_conversation(conv_id)
        if not conv or conv.get("title_manual"):
            self._titled.add(conv_id)
            return None
        msgs = self.db.messages(conv_id)
        user_msgs = [m for m in msgs if m["role"] == "user" and (m["content"] or "").strip()]
        asst_msgs = [m for m in msgs if m["role"] == "assistant" and (m["content"] or "").strip()]
        if len(user_msgs) != 1 or not asst_msgs:
            return None
        self._titled.add(conv_id)
        try:
            raw = await self.engine.complete(
                [{
                    "role": "user",
                    "content": TITLE_PROMPT.format(
                        user_msg=user_msgs[0]["content"][:600],
                        assistant_msg=asst_msgs[-1]["content"][:600],
                    ),
                }],
                thinking="off",
                max_tokens=32,
            )
        except Exception:
            return None
        title = _clean_title(raw, fallback=user_msgs[0]["content"])
        if title:
            self.db.rename_conversation(conv_id, title, manual=False)
            return title
        return None


def _clean_title(raw: str, fallback: str = "") -> str | None:
    cleaned = re.sub(r"<think>.*?</think>", "", raw or "", flags=re.IGNORECASE | re.DOTALL).strip()
    first = next((ln.strip() for ln in cleaned.splitlines() if ln.strip()), "")
    if first.lower().startswith("title:"):
        first = first[6:].strip()
    title = first.strip(" \"'*#`.!:")
    # Reject accidental model reasoning/prompt echoes (e.g. "The user wants a title...")
    low = title.lower()
    if (
        not title
        or len(title) < 2
        or low.startswith(("the user wants", "i need to", "here is a", "let me ", "thinking:", "okay,"))
    ):
        fb = " ".join((fallback or "").split()).strip()
        if not fb:
            return None
        title = fb[:48].rstrip() + ("…" if len(fb) > 48 else "")
    elif len(title) > 60:
        title = title[:60].rstrip() + "…"
    return title if len(title) >= 2 else None


def _parse_json_array(raw: str) -> list:
    raw = (raw or "").strip()
    if raw.startswith("```"):
        raw = raw.strip("`")
        if raw.lower().startswith("json"):
            raw = raw[4:]
    start = raw.find("[")
    end = raw.rfind("]")
    if start == -1 or end == -1:
        return []
    try:
        data = json.loads(raw[start:end + 1])
        return data if isinstance(data, list) else []
    except Exception:
        return []
