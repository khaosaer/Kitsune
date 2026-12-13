"""Thinking classifier, streaming <think> filter, and repetition loop detector.

Ported from Rhodes.Core/Chat (ThinkingLevel.cs, StreamingThinkingFilter.cs,
ThinkingSplitter.cs, RepetitionDetector.cs) for reliable local-model reasoning.
"""
from __future__ import annotations

import re

OPENING_TAG = "<think>"
CLOSING_TAG = "</think>"

EFFORT_MAP: dict[str, str] = {
    "off": "none",
    "light": "low",
    "full": "medium",
    "deep": "high",
    "code": "high",
}

_QUESTION_STARTS = {
    "why", "how", "what", "which", "who", "when", "where", "should", "can",
    "could", "would", "is", "are", "does", "did", "will", "explain", "compare",
}

_ACTION_STARTS = {
    "search", "look", "find", "read", "check", "fetch", "open", "browse",
    "google", "research", "investigate", "debug", "fix", "review", "build",
    "create", "edit", "write", "run", "test", "clone", "deploy",
}

_CODE_LIKE_RE = re.compile(
    r"`|[{};]|=>|\w+\.\w+\(|\b[A-Z]\w+\.[A-Z]\w+|[A-Za-z]:\\|\w+/\w+\.\w+"
    r"|\bv?\d+\.\d+(?:\.\d+)?\b|exception|error|crash|stack ?trace|traceback",
    re.IGNORECASE,
)

_CODING_WORDS_RE = re.compile(
    r"(?<![\w#+])(c#|c\+\+|python|javascript|typescript|rust|golang|java|lua|"
    r"xaml|xml|json|toml|yaml|sql|regex|html|css|bash|shell|git|github|docker|"
    r"api|code|method|function|class|script|snippet|compile|refactor|bug|patch|"
    r"endpoint|uvicorn|fastapi|sqlite)(?![\w#+])",
    re.IGNORECASE,
)

_WORD_RE = re.compile(r"[a-z0-9']+", re.IGNORECASE)


def classify_thinking(message_text: str) -> str:
    """Pick a thinking level ('off'|'light'|'full'|'code') cheaply, no LLM call."""
    trimmed = (message_text or "").strip()
    if not trimmed:
        return "off"
    if _CODE_LIKE_RE.search(trimmed) or _CODING_WORDS_RE.search(trimmed):
        return "code"
    words = [w for w in _WORD_RE.findall(trimmed) if len(w) >= 3]
    if len(words) > 12:
        return "full"
    first_word = trimmed.split(None, 1)[0].lower().rstrip(",.!?:;")
    if "?" in trimmed or first_word in _QUESTION_STARTS or first_word in _ACTION_STARTS:
        return "light"
    return "off"


def resolve_thinking_level(requested: str, user_text: str = "") -> str:
    """Resolve 'auto' via classify_thinking, or normalize an explicit level."""
    req = (requested or "auto").strip().lower()
    if req == "auto":
        return classify_thinking(user_text)
    if req in EFFORT_MAP:
        return req
    return "light"


def split_thinking(content: str | None, separate_reasoning: str | None = None) -> tuple[str, str]:
    """Separate inline <think>...</think> text from the answer cleanly."""
    remaining = content or ""
    reasoning = separate_reasoning or ""

    closing_idx = remaining.find(CLOSING_TAG)
    if closing_idx >= 0:
        before = remaining[:closing_idx]
        reasoning = (reasoning + "\n" + before) if reasoning else before
        remaining = remaining[closing_idx + len(CLOSING_TAG):]
        second_closing = remaining.find(CLOSING_TAG)
        if second_closing >= 0:
            remaining = remaining[:second_closing]

    clean_reasoning = reasoning.replace(OPENING_TAG, "").replace(CLOSING_TAG, "").strip()
    clean_answer = remaining.replace(OPENING_TAG, "").replace(CLOSING_TAG, "").strip()
    return clean_reasoning, clean_answer


class StreamingThinkingFilter:
    """Watches streamed content for <think> / </think> tags.

    Text before a lone </think> tag is reclassified as thinking via a
    `{"type": "move_to_reasoning"}` event; a second </think> tag signals a
    runaway loop and sets `stop_requested = True`.
    """

    def __init__(self) -> None:
        self._pending = ""
        self._closing_tags_seen = 0
        self.stop_requested = False

    @property
    def thinking_ended(self) -> bool:
        return self._closing_tags_seen > 0

    def feed(self, content_delta: str) -> list[dict]:
        events: list[dict] = []
        if self.stop_requested or not content_delta:
            return events

        text = self._pending + content_delta
        self._pending = ""

        closing_idx = text.find(CLOSING_TAG)
        while closing_idx >= 0:
            self._emit_content(events, text[:closing_idx])
            text = text[closing_idx + len(CLOSING_TAG):]
            self._closing_tags_seen += 1
            if self._closing_tags_seen > 1:
                self.stop_requested = True
                return events
            events.append({"type": "move_to_reasoning"})
            closing_idx = text.find(CLOSING_TAG)

        held = self._possible_tag_tail(text)
        if held:
            self._emit_content(events, text[:-held])
            self._pending = text[-held:]
        else:
            self._emit_content(events, text)
        return events

    def flush(self) -> list[dict]:
        events: list[dict] = []
        if not self.stop_requested and self._pending:
            self._emit_content(events, self._pending)
        self._pending = ""
        return events

    @staticmethod
    def _emit_content(events: list[dict], text: str) -> None:
        cleaned = text.replace(OPENING_TAG, "")
        if cleaned:
            events.append({"type": "delta", "text": cleaned})

    @staticmethod
    def _possible_tag_tail(text: str) -> int:
        max_len = min(len(text), len(CLOSING_TAG) - 1)
        for length in range(max_len, 0, -1):
            tail = text[-length:]
            if CLOSING_TAG.startswith(tail) or OPENING_TAG.startswith(tail):
                return length
        return 0


class RepetitionDetector:
    """Detects when a model's thinking loops word-for-word (3x 200-char probe)."""

    PROBE_CHARS = 200
    CHECK_EVERY_CHARS = 400
    LOOP_REPEATS = 3

    def __init__(self) -> None:
        self._buf: list[str] = []
        self._total_len = 0
        self._since_check = 0
        self.loop_detected = False

    def feed(self, piece: str) -> bool:
        if self.loop_detected:
            return True
        if not piece:
            return False
        self._buf.append(piece)
        self._total_len += len(piece)
        self._since_check += len(piece)
        if (
            self._since_check < self.CHECK_EVERY_CHARS
            or self._total_len < self.PROBE_CHARS * self.LOOP_REPEATS
        ):
            return False

        self._since_check = 0
        all_text = "".join(self._buf)
        probe = all_text[-self.PROBE_CHARS:]
        occurrences = 0
        search_from = 0
        limit = len(all_text) - self.PROBE_CHARS
        while search_from <= limit:
            found = all_text.find(probe, search_from)
            if found < 0:
                break
            occurrences += 1
            search_from = found + self.PROBE_CHARS

        if occurrences >= self.LOOP_REPEATS:
            self.loop_detected = True
        return self.loop_detected
