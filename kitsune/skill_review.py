"""Self-learning skill review & fresh verification loop, ported from Rhodes.Core/Skills.

Reviews recent conversations with real work (>= 4 tool calls or user corrections),
drafts grounded skill proposals that wait on the Skills tab until approved, and
supports a fresh verification pass (`verify_proposal`) checking claims against the
source transcript plus checking that named local paths actually exist on disk.
"""
from __future__ import annotations

import asyncio
import json
import re
import time
from pathlib import Path
from typing import Any

from .db import DB
from .engine import Engine
from .skills import SkillStore

MIN_TOOL_MESSAGES = 4
CORRECTION_RE = re.compile(
    r"\b(don't|do not|never|stop|actually|wrong|instead|always use|prefer|no,|not like that)\b",
    re.IGNORECASE,
)
PATH_RE = re.compile(r"(?:^|[\s`'\"(])(/(?:home|var|etc|usr|opt|srv|mnt|media)/[A-Za-z0-9_./-]+)")

REVIEW_PROMPT = """\
You review a conversation between a user and Kitsune (a local AI assistant) to decide
whether Kitsune's reusable Skills library should be updated or gain a new skill.

Propose a skill ONLY if:
- The user corrected how Kitsune worked (approach, tool choice, conventions, style), OR
- A reusable technique, pitfall, or multi-step workflow was proven by tool output.

Do NOT propose one-off bug stories, transcripts, or secrets. Keep guides concise & actionable.
Most chats need nothing — return {"skills": []} if nothing durable was learned.

Existing skills:
{existing_skills}

Conversation transcript:
{transcript}

Reply with ONLY JSON:
{"skills": [
  {
    "action": "create" | "update",
    "name": "lowercase-hyphenated-name",
    "description": "Use when <trigger>. <short behavior>.",
    "content": "Markdown guide: when to use, steps/rules, pitfalls",
    "reason": "Brief reason why this was proposed",
    "evidence": ["User message or tool result backing each rule"]
  }
]}
"""

VERIFY_PROMPT = """\
You are a skeptical reviewer verifying a proposed skill before the user accepts it.
Compare every rule and fact in the proposed skill against the source conversation.

Look for:
- supported: backed by user messages or real tool results
- unsupported: claims, paths, or commands not proven in the conversation
- risky: weakens approvals, deletes data, exposes secrets, or runs sudo blindly
- scope: description too broad or too narrow
- duplicate: overlaps with an existing skill

Verdict:
- "looks right" if nothing is unsupported or risky (requires source transcript)
- "check" if minor details are unsupported or scope is off
- "wrong" if main claims are unsupported or anything is risky

Existing skills:
{existing_skills}

Proposed skill ({action} `{name}`):
Description: {description}
Content:
{content}

Source conversation:
{transcript}

Reply with ONLY JSON:
{"verdict": "looks right" | "check" | "wrong", "summary": "one sentence", "findings": [{"kind": "supported|unsupported|risky|scope|duplicate", "text": "..."}]}
"""

MEMORY_TIDY_PROMPT = """\
You tidy a local AI assistant's long-term memories. Spot duplicates, contradictions,
or entries that can be merged into one cleaner sentence. Do NOT invent new facts.

Memories:
{memories}

Reply with ONLY JSON (empty list if already tidy):
{"proposals": [
  {"action": "merge", "ids": [1, 2], "new_text": "merged concise fact", "reason": "duplicates"},
  {"action": "delete", "ids": [3], "reason": "outdated / contradicted by #5"}
]}
"""


def _extract_json_obj(raw: str) -> dict:
    s = (raw or "").strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    start = s.find("{")
    end = s.rfind("}")
    if start < 0 or end <= start:
        return {}
    try:
        data = json.loads(s[start:end + 1])
        return data if isinstance(data, dict) else {}
    except json.JSONDecodeError:
        return {}


def find_missing_paths(text: str) -> list[str]:
    """Check absolute system/home paths referenced in a skill and list ones that don't exist."""
    missing: list[str] = []
    seen: set[str] = set()
    for m in PATH_RE.finditer(text or ""):
        p = m.group(1).rstrip(".,;:)")
        if p in seen or "<" in p or "*" in p:
            continue
        seen.add(p)
        if not Path(p).exists():
            missing.append(p)
    return missing[:10]


def format_transcript(messages: list[dict], max_chars: int = 24_000) -> str:
    lines: list[str] = []
    total = 0
    for m in messages[-40:]:
        role = m.get("role", "")
        content = (m.get("content") or "").strip()
        if not content:
            continue
        if role == "tool":
            line = f"[tool:{m.get('name', '')}] {content[:800]}"
        elif role == "user":
            line = f"[user] {content[:1200]}"
        else:
            line = f"[assistant] {content[:800]}"
        total += len(line) + 1
        if total > max_chars:
            break
        lines.append(line)
    return "\n".join(lines)


class SkillReviewer:
    """Reviews chats for learnable skills and verifies waiting proposals."""

    def __init__(self, db: DB, skills: SkillStore, engine: Engine, data_dir: Path):
        self.db = db
        self.skills = skills
        self.engine = engine
        self.state_path = Path(data_dir) / "skills" / ".review-state.json"
        self._lock = asyncio.Lock()

    def _load_state(self) -> dict[str, int]:
        if not self.state_path.exists():
            return {}
        try:
            d = json.loads(self.state_path.read_text(encoding="utf-8"))
            return d if isinstance(d, dict) else {}
        except (json.JSONDecodeError, OSError):
            return {}

    def _save_state(self, state: dict[str, int]) -> None:
        try:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            self.state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
        except OSError:
            pass

    @staticmethod
    def _is_worth_reviewing(messages: list[dict]) -> bool:
        tool_count = sum(1 for m in messages if m.get("role") == "tool")
        if tool_count >= MIN_TOOL_MESSAGES:
            return True
        user_msgs = [m.get("content") or "" for m in messages if m.get("role") == "user"]
        return len(user_msgs) >= 2 and any(CORRECTION_RE.search(u) for u in user_msgs[1:])

    async def review_recent(self, conv_id: int | None = None, force: bool = False) -> dict[str, Any]:
        """Review one or recent conversations and enqueue grounded skill proposals."""
        async with self._lock:
            state = self._load_state()
            convs = (
                [self.db.get_conversation(conv_id)]
                if conv_id is not None
                else self.db.list_conversations()[:8]
            )
            convs = [c for c in convs if c]
            existing = self.skills.list()
            existing_str = "\n".join(f"- {s['name']}: {s['description']}" for s in existing) or "(none yet)"

            reviewed = 0
            proposed = 0
            for c in convs:
                cid = int(c["id"])
                msgs = self.db.messages(cid)
                if not msgs:
                    continue
                last_mid = int(msgs[-1]["id"])
                if not force and state.get(str(cid), 0) >= last_mid:
                    continue
                if not force and not self._is_worth_reviewing(msgs):
                    state[str(cid)] = last_mid
                    continue

                reviewed += 1
                transcript = format_transcript(msgs)
                prompt = (
                    REVIEW_PROMPT
                    .replace("{existing_skills}", existing_str)
                    .replace("{transcript}", transcript)
                )
                try:
                    raw = await self.engine.complete([{"role": "user", "content": prompt}], thinking="off", max_tokens=1600)
                except Exception:
                    continue
                state[str(cid)] = last_mid
                parsed = _extract_json_obj(raw)
                for item in (parsed.get("skills") or [])[:2]:
                    try:
                        p = self.skills.add_proposal(
                            name=str(item.get("name") or "").strip().lower(),
                            description=str(item.get("description") or "").strip(),
                            content=str(item.get("content") or "").strip(),
                            action=str(item.get("action") or "create").strip().lower(),
                            reason=str(item.get("reason") or "Learned from recent work").strip(),
                            evidence=[str(e) for e in (item.get("evidence") or [])[:6]],
                            source_conv_id=cid,
                        )
                        proposed += 1
                        self.db.add_card(
                            f"📚 Skill proposal: {p['name']}",
                            f"{p['reason']}\nReview and accept/verify on the Skills tab.",
                            None,
                            cid,
                        )
                    except ValueError:
                        continue

            self._save_state(state)
            return {"reviewed": reviewed, "proposed": proposed, "pending": len(self.skills.list_proposals())}

    async def verify_proposal(self, proposal_id: str) -> dict[str, Any]:
        """Run a fresh verification pass comparing a proposal against its source chat + real disk paths."""
        prop = self.skills.get_proposal(proposal_id)
        if not prop:
            raise ValueError(f"Proposal '{proposal_id}' not found.")

        cid = prop.get("source_conv_id")
        msgs = self.db.messages(int(cid)) if cid else []
        transcript = format_transcript(msgs, max_chars=30_000) if msgs else "(no source conversation recorded)"
        missing_paths = find_missing_paths(prop.get("content", ""))
        existing = "\n".join(f"- {s['name']}: {s['description']}" for s in self.skills.list()) or "(none)"

        prompt = (
            VERIFY_PROMPT
            .replace("{existing_skills}", existing)
            .replace("{action}", str(prop.get("action", "create")))
            .replace("{name}", str(prop.get("name", "")))
            .replace("{description}", str(prop.get("description", "")))
            .replace("{content}", str(prop.get("content", "")))
            .replace("{transcript}", transcript)
        )
        raw = await self.engine.complete([{"role": "user", "content": prompt}], thinking="off", max_tokens=900)
        parsed = _extract_json_obj(raw)

        verdict = str(parsed.get("verdict") or "check").strip().lower()
        if verdict not in ("looks right", "check", "wrong"):
            verdict = "check"
        if not msgs and verdict == "looks right":
            verdict = "check"
        if missing_paths and verdict == "looks right":
            verdict = "check"

        findings = [
            {"kind": str(f.get("kind") or "check"), "text": str(f.get("text") or "")}
            for f in (parsed.get("findings") or [])[:8]
            if isinstance(f, dict) and f.get("text")
        ]
        for mp in missing_paths:
            findings.append({"kind": "unsupported", "text": f"Path does not exist on this machine: {mp}"})

        verification = {
            "verdict": verdict,
            "summary": str(parsed.get("summary") or "Verification complete.").strip(),
            "findings": findings,
            "missing_paths": missing_paths,
            "checked_at": time.time(),
        }
        self.skills.set_proposal_verification(proposal_id, verification)
        return verification

    async def tidy_memories(self) -> list[dict[str, Any]]:
        """Analyze long-term memories and suggest duplicate merges / outdated deletions."""
        rows = self.db.list_memories(limit=200)
        if len(rows) < 2:
            return []
        mem_lines = "\n".join(f"#{r['id']} [{r['kind']}] {r['text']}" for r in rows)
        prompt = MEMORY_TIDY_PROMPT.replace("{memories}", mem_lines)
        raw = await self.engine.complete([{"role": "user", "content": prompt}], thinking="off", max_tokens=1000)
        parsed = _extract_json_obj(raw)
        valid_ids = {int(r["id"]) for r in rows}
        out: list[dict[str, Any]] = []
        for item in (parsed.get("proposals") or [])[:15]:
            action = str(item.get("action") or "").lower()
            ids = [int(i) for i in (item.get("ids") or []) if str(i).isdigit() and int(i) in valid_ids]
            if not ids or action not in ("merge", "delete"):
                continue
            if action == "merge" and not str(item.get("new_text") or "").strip():
                continue
            out.append({
                "action": action,
                "ids": ids,
                "new_text": str(item.get("new_text") or "").strip(),
                "reason": str(item.get("reason") or "").strip(),
            })
        return out
