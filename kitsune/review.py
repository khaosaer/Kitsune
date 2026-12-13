"""Post-answer review mode (Off | Auto | On), ported from Rhodes.Core/Chat/ReviewModes.cs.

In Auto mode, only triggers a quick verification pass when a turn has unproven claims:
1. A file was edited/written/deleted with no `run_command`/`run_python` after it -> review.
2. Code ran and exited 0 after the edit -> skip.
3. The reply mentions no code filenames or `Type.Member` identifiers -> skip.
4. The reply names files/members never shown by any tool in this turn -> review.
5. Otherwise -> skip.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

REVIEW_MODES = ("off", "auto", "on")
_FILE_CHANGE_TOOLS = {"write_file", "edit_file", "delete_file"}
_RUN_TOOLS = {"run_command", "run_python"}

_CODE_BLOCK_RE = re.compile(r"```.*?(?:```|$)", re.DOTALL)
_FILE_NAME_RE = re.compile(
    r"[\w./\\-]*\w\.(?:cs|csproj|sln|xaml|xml|json|py|js|ts|jsx|tsx|html|css|rs|toml|java|lua|sh|yaml|yml|cfg|md|sql)\b",
    re.IGNORECASE,
)
_INLINE_CODE_RE = re.compile(r"`([^`\n]{1,80})`")
_MEMBER_RE = re.compile(r"\b[A-Z]\w*\.[A-Za-z_]\w*")

REVIEW_PROMPT = """\
You are doing a brief factual & code sanity check on an assistant's answer before showing it.
Compare the assistant's reply against the actual tool outputs from this turn.
If everything matches or is clearly marked as a suggestion, reply ONLY with: OK
Otherwise reply with a short bulleted warning (max 3 bullets) listing ONLY real bugs,
missing checks, or claims not backed up by the tool results.

Reason check ran: {reason}

Tool log:
{tool_log}

Assistant reply:
{reply}
"""


@dataclass(frozen=True)
class ReviewDecision:
    should_review: bool
    reason: str


def find_named_code(reply_text: str) -> list[str]:
    prose = _CODE_BLOCK_RE.sub(" ", reply_text or "")
    seen: list[str] = []
    seen_low: set[str] = set()
    for m in _FILE_NAME_RE.finditer(prose):
        name = Path(m.group(0).replace("\\", "/")).name
        low = name.lower()
        if name and low not in seen_low:
            seen_low.add(low)
            seen.append(name)
    for m in _INLINE_CODE_RE.finditer(prose):
        inner = m.group(1).strip()
        mm = _MEMBER_RE.search(inner)
        if mm:
            val = mm.group(0)
            low = val.lower()
            if low not in seen_low:
                seen_low.add(low)
                seen.append(val)
    return seen


def _was_shown(named: str, tool_text: str) -> bool:
    if named.lower() in tool_text.lower():
        return True
    if "." in named and _MEMBER_RE.fullmatch(named) and not _FILE_NAME_RE.fullmatch(named):
        cls_name, member_name = named.split(".", 1)
        return cls_name in tool_text and member_name in tool_text
    return False


def decide_review(mode: str, tool_steps: list[dict], reply_text: str) -> ReviewDecision:
    norm = (mode or "off").strip().lower()
    if norm == "off":
        return ReviewDecision(False, "review is off")
    if norm == "on":
        return ReviewDecision(True, "review is on")

    last_change_idx = -1
    for i, step in enumerate(tool_steps):
        if step.get("name") in _FILE_CHANGE_TOOLS and not str(step.get("result", "")).startswith("Error"):
            last_change_idx = i

    steps_after = tool_steps[last_change_idx + 1:] if last_change_idx >= 0 else tool_steps
    if last_change_idx >= 0 and not any(s.get("name") in _RUN_TOOLS for s in steps_after):
        return ReviewDecision(True, "changed files without running a check afterwards")

    if last_change_idx >= 0 and any(
        s.get("name") in _RUN_TOOLS and str(s.get("result", "")).startswith("exit code 0")
        for s in steps_after
    ):
        return ReviewDecision(False, "code ran and exited 0 after edit")

    named = find_named_code(reply_text)
    if not named:
        return ReviewDecision(False, "reply names no files or code members")

    tool_text = "\n".join(
        f"{s.get('args', '')}\n{s.get('result', '')}" for s in tool_steps
    )
    unseen = [n for n in named if not _was_shown(n, tool_text)]
    if unseen:
        return ReviewDecision(True, "reply names code not shown by tools: " + ", ".join(unseen[:3]))

    return ReviewDecision(False, "everything named appeared in tool output")


async def run_review(engine, decision: ReviewDecision, tool_steps: list[dict], reply_text: str) -> str | None:
    """Run a concise verification pass; returns warning text or None if clean."""
    if not decision.should_review:
        return None
    tool_log = "\n".join(
        f"[{s.get('name')}] args={str(s.get('args', ''))[:160]} -> {str(s.get('result', ''))[:600]}"
        for s in tool_steps[-8:]
    ) or "(no tools used)"
    prompt = REVIEW_PROMPT.format(
        reason=decision.reason,
        tool_log=tool_log,
        reply=(reply_text or "")[:3000],
    )
    try:
        out = (await engine.complete([{"role": "user", "content": prompt}], thinking="off", max_tokens=300)).strip()
    except Exception:
        return None
    if not out or out.upper().startswith("OK"):
        return None
    return out
