"""Chat session: system prompt, streaming tool loop, approvals, stop/cancel, compaction.

A "turn" is an async generator of SSE-style event dicts that the server streams
to the UI. Blocking tools run in worker threads (`asyncio.to_thread`) and share
a persistent per-conversation read-ledger and folder-notes cache.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import secrets
import time
from pathlib import Path
from typing import AsyncIterator, Optional

from .accounts import AccountStore
from .browser import BrowserManager
from .db import DB
from .desktop import capture_to_data_url
from .engine import Engine
from .knowledge import KnowledgeIndex
from .memory import MemoryStore
from .optimizer import (
    TokenOptimizerTracker,
    adaptive_round_thinking,
    build_optimized_schemas,
    distill_tool_output,
    normalize_mode,
    optimize_messages_for_llm,
    select_tool_groups,
)
from .review import decide_review, run_review
from .settings import clamp_tool_rounds
from .skills import SkillStore
from .thinking import resolve_thinking_level
from .tools import is_risky, run_tool, tool_schemas
from .waterfox import WaterfoxBridge

BASE_PROMPT = """\
You are Kitsune, a local-first AI assistant on the user's machine. Be direct, warm, and concise.
Use tools when helpful; never fabricate output. Call `enable_tools` if you need a dormant tool group.
For browsing, prefer `waterfox_*` (single reused tab, direct DOM — never hijack mouse/keyboard via ydotool/xdotool).
If you ever run `ydotool key`, pair every `:1` press with `:0` release. Track multi-step tasks with `todo`.
"""

APPROVAL_TIMEOUT = 600  # seconds


class ApprovalManager:
    """Pending approvals: id -> asyncio.Event. Resolved from the HTTP layer."""

    def __init__(self) -> None:
        self._events: dict[int, asyncio.Event] = {}

    def begin(self, db: DB, conv_id: int, tool: str, args: dict) -> int:
        aid = db.create_approval(conv_id, tool, args)
        assert aid is not None
        self._events[aid] = asyncio.Event()
        return aid

    async def wait(self, db: DB, aid: int, cancel_event: asyncio.Event | None = None) -> tuple[bool, str]:
        ev = self._events.get(aid)
        if ev is None:
            return False, "expired"
        try:
            if cancel_event is not None:
                wait_approval = asyncio.create_task(ev.wait())
                wait_cancel = asyncio.create_task(cancel_event.wait())
                done, pending = await asyncio.wait(
                    {wait_approval, wait_cancel},
                    timeout=APPROVAL_TIMEOUT,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                for p in pending:
                    p.cancel()
                if not done:
                    db.resolve_approval(aid, False, "timed out")
                    return False, "timed out"
                if cancel_event.is_set() and not ev.is_set():
                    db.resolve_approval(aid, False, "cancelled")
                    return False, "cancelled"
            else:
                await asyncio.wait_for(ev.wait(), timeout=APPROVAL_TIMEOUT)
        except asyncio.TimeoutError:
            db.resolve_approval(aid, False, "timed out")
            return False, "timed out"
        finally:
            self._events.pop(aid, None)
        row = db.approval(aid)
        if row is None or row["status"] == "pending":
            return False, "expired"
        return row["status"] == "approved", row.get("reason", "")

    def resolve(self, db: DB, aid: int, approved: bool, reason: str = "") -> bool:
        row = db.approval(aid)
        if row is None or row["status"] != "pending":
            return False
        db.resolve_approval(aid, approved, reason)
        ev = self._events.get(aid)
        if ev:
            ev.set()
        return True


class QuestionManager:
    """In-flight `ask_user` structured questions: qid -> (Event, answer)."""

    def __init__(self) -> None:
        self._events: dict[str, asyncio.Event] = {}
        self._answers: dict[str, str] = {}

    def begin(self) -> str:
        qid = secrets.token_hex(6)
        self._events[qid] = asyncio.Event()
        return qid

    async def wait(self, qid: str, cancel_event: asyncio.Event | None = None) -> str:
        ev = self._events.get(qid)
        if ev is None:
            return "(no answer)"
        try:
            if cancel_event is not None:
                t1 = asyncio.create_task(ev.wait())
                t2 = asyncio.create_task(cancel_event.wait())
                done, pending = await asyncio.wait(
                    {t1, t2}, timeout=APPROVAL_TIMEOUT, return_when=asyncio.FIRST_COMPLETED
                )
                for p in pending:
                    p.cancel()
                if not done or (cancel_event.is_set() and not ev.is_set()):
                    return "(cancelled)"
            else:
                await asyncio.wait_for(ev.wait(), timeout=APPROVAL_TIMEOUT)
            return self._answers.pop(qid, "(no answer)")
        except asyncio.TimeoutError:
            return "(timed out waiting for user answer)"
        finally:
            self._events.pop(qid, None)
            self._answers.pop(qid, None)

    def answer(self, qid: str, text: str) -> bool:
        ev = self._events.get(qid)
        if ev is None:
            return False
        self._answers[qid] = (text or "").strip() or "(empty answer)"
        ev.set()
        return True


def build_system_prompt(
    db: DB,
    conv_id: int,
    workspace: Path,
    memories: list[dict],
    persona: str = "",
    instructions: str = "",
    skills_index: str = "",
    accounts_summary: str = "",
    knowledge_summary: str = "",
) -> str:
    parts = [BASE_PROMPT.strip()]
    if persona.strip():
        parts.append("Your persona (stay in character as defined here):\n" + persona.strip())
    if instructions.strip():
        parts.append("User instructions:\n" + instructions.strip())
    parts.append(f"Today: {time.strftime('%A, %d %B %Y %H:%M %Z')}")
    parts.append(f"Workspace directory: {workspace} — all file tools operate here.")
    if accounts_summary:
        parts.append(accounts_summary)
    if knowledge_summary:
        parts.append(knowledge_summary)
    if skills_index:
        parts.append(skills_index)
    if memories:
        mem_lines = "\n".join(f"- [#{m['id']}] {m['text']}" for m in memories)
        parts.append(f"Long-term memory (relevant facts about the user):\n{mem_lines}")
    todos = db.list_todos(conv_id)
    if todos:
        todo_lines = "\n".join(
            f"{'[x]' if t['done'] else '[ ]'} #{t['id']} {t['text']}" for t in todos
        )
        parts.append(f"Current todo list (keep it updated):\n{todo_lines}")
    return "\n\n".join(parts)


class ChatSession:
    def __init__(
        self,
        db: DB,
        engine: Engine,
        memory: MemoryStore,
        workspace: Path,
        approvals: ApprovalManager,
        tools: dict,
        compactor=None,
        extractor=None,
        titler=None,
        skills: SkillStore | None = None,
        accounts: AccountStore | None = None,
        knowledge: KnowledgeIndex | None = None,
        skill_reviewer=None,
        questions: QuestionManager | None = None,
        browser: BrowserManager | None = None,
        waterfox: WaterfoxBridge | None = None,
        optimizer_tracker: TokenOptimizerTracker | None = None,
        settings: dict | None = None,
    ):
        self.db = db
        self.engine = engine
        self.memory = memory
        self.workspace = workspace
        self.approvals = approvals
        self.tools = tools
        self.compactor = compactor
        self.extractor = extractor
        self.titler = titler
        self.skills = skills
        self.accounts = accounts
        self.knowledge = knowledge
        self.skill_reviewer = skill_reviewer
        self.questions = questions or QuestionManager()
        self.browser = browser
        self.waterfox = waterfox
        self.optimizer_tracker = optimizer_tracker or TokenOptimizerTracker()
        self.ping_notifier = None
        self.settings = settings if settings is not None else {}
        # Persistent per-conversation read-ledger and folder-notes tracking!
        self._ledgers: dict[int, dict[str, float]] = {}
        self._seen_notes: dict[int, set[str]] = {}
        self._unlocked_groups: dict[int, set[str]] = {}
        self._cancel_events: dict[int, asyncio.Event] = {}

    def _optimize_mode(self) -> str:
        return normalize_mode(self.settings.get("optimize_mode", "balanced"))

    def _persona(self) -> str:
        return self.settings.get("persona", "")

    def _instructions(self) -> str:
        return self.settings.get("instructions", "")

    def _auto_approve(self, requested: bool) -> bool:
        return bool(requested) or bool(self.settings.get("auto_approve", False))

    def _max_tool_rounds(self, requested: int | None) -> int:
        if requested is not None:
            return clamp_tool_rounds(requested)
        return clamp_tool_rounds(self.settings.get("max_tool_rounds"))

    def cancel_turn(self, conv_id: int) -> bool:
        ev = self._cancel_events.get(conv_id)
        if ev:
            ev.set()
            return True
        return False

    def clear_conversation_state(self, conv_id: int) -> None:
        self._ledgers.pop(conv_id, None)
        self._seen_notes.pop(conv_id, None)
        self._unlocked_groups.pop(conv_id, None)
        if self.browser is not None:
            self.browser.close_tab(conv_id)

    async def turn(
        self,
        conv_id: int,
        user_text: str,
        thinking: str = "auto",
        auto_approve: bool = False,
        max_tool_rounds: int | None = None,
        images: list[str] | None = None,
    ) -> AsyncIterator[dict]:
        db = self.db
        effective_rounds = self._max_tool_rounds(max_tool_rounds)
        captures_dir = self.workspace.parent / "captures"
        attached_files = [f for f in (images or []) if isinstance(f, str) and f.strip()]
        stored_text = (
            user_text + ("\n\n[Attached screen capture: " + ", ".join(attached_files) + "]" if attached_files else "")
        )
        db.add_message(conv_id, "user", stored_text)
        auto_approve = self._auto_approve(auto_approve)
        effective_thinking = resolve_thinking_level(thinking, user_text)

        cancel_ev = asyncio.Event()
        self._cancel_events[conv_id] = cancel_ev

        ledger = self._ledgers.setdefault(conv_id, {})
        seen_notes = self._seen_notes.setdefault(conv_id, set())

        opt_mode = self._optimize_mode()
        memories = self.memory.rank(user_text, limit=3 if opt_mode == "aggressive" else 5)
        skills_index = self.skills.build_index() if self.skills else ""
        accounts_summary = self.accounts.summary_for_prompt() if self.accounts else ""
        knowledge_summary = self.knowledge.summary_for_prompt() if self.knowledge else ""
        system = build_system_prompt(
            db,
            conv_id,
            self.workspace,
            memories,
            persona=self._persona(),
            instructions=self._instructions(),
            skills_index=skills_index,
            accounts_summary=accounts_summary,
            knowledge_summary=knowledge_summary,
        )
        history = [{"role": "system", "content": system}] + db.active_history(conv_id)

        # Attach multimodal image payloads to the latest user turn (never stored as giant base64 in SQLite)
        if attached_files and history and history[-1].get("role") == "user":
            content_parts: list[dict] = [{"type": "text", "text": user_text}]
            for fname in attached_files[:12]:
                try:
                    data_url = capture_to_data_url(captures_dir, fname)
                    content_parts.append({"type": "image_url", "image_url": {"url": data_url}})
                except ValueError:
                    continue
            if len(content_parts) > 1:
                history[-1] = {"role": "user", "content": content_parts}

        # Dynamic context-aware tool routing + compact schema optimization
        unlocked_groups = self._unlocked_groups.setdefault(conv_id, set())
        wf_connected = bool(self.waterfox and self.waterfox.status().get("connected"))
        gh_connected = bool(self.accounts and self.accounts.get_token("github"))
        has_kb = bool(self.knowledge and self.knowledge.stats().get("total_files", 0) > 0)
        active_groups = select_tool_groups(
            user_text,
            available_tools=self.tools,
            history=history,
            waterfox_connected=wf_connected,
            github_connected=gh_connected,
            has_knowledge=has_kb,
            has_attached_images=bool(attached_files),
            is_autonomous=bool(auto_approve and not attached_files and "proactive autonomous check-in" in user_text.lower()),
            explicit_groups=unlocked_groups,
        )
        tools, full_schema_tok, opt_schema_tok = build_optimized_schemas(
            self.tools, active_groups, mode=opt_mode
        )
        turn_tool_steps: list[dict] = []

        yield {
            "type": "start",
            "conversation_id": conv_id,
            "thinking_level": effective_thinking,
            "max_tool_rounds": effective_rounds,
            "optimize_mode": opt_mode,
            "active_tools": len(tools),
            "total_tools": len(self.tools),
            "schema_tokens_saved": max(0, full_schema_tok - opt_schema_tok),
        }

        last_round_sig: str | None = None
        repeat_streak = 0
        last_round_had_error = False

        try:
            for _round in range(effective_rounds):
                if cancel_ev.is_set():
                    yield {"type": "stopped"}
                    return

                # Rebuild compact tool schemas if `enable_tools` unlocked new groups mid-turn
                if unlocked_groups - active_groups:
                    active_groups.update(unlocked_groups)
                    tools, full_schema_tok, opt_schema_tok = build_optimized_schemas(
                        self.tools, active_groups, mode=opt_mode
                    )

                # In-flight rolling context & vision pruner (never alters SQLite history!)
                messages, msg_opt = optimize_messages_for_llm(history, mode=opt_mode)
                schema_saved = max(0, full_schema_tok - opt_schema_tok)
                self.optimizer_tracker.record(
                    active_tools=len(tools),
                    total_tools=len(self.tools),
                    schema_saved=schema_saved,
                    history_saved=msg_opt["saved_tokens"],
                    pruned_tools=msg_opt["pruned_tools"],
                    pruned_images=msg_opt["pruned_images"],
                    prompt_tokens=msg_opt["after_tokens"] + opt_schema_tok,
                )

                round_thinking = adaptive_round_thinking(
                    thinking, effective_thinking, _round, last_round_had_error, mode=opt_mode
                )
                final: Optional[dict] = None
                partial_content: list[str] = []
                partial_reasoning: list[str] = []

                async for ev in self.engine.stream_chat(
                    messages, tools=tools, thinking=round_thinking
                ):
                    if cancel_ev.is_set():
                        if partial_content or partial_reasoning:
                            db.add_message(
                                conv_id,
                                "assistant",
                                "".join(partial_content),
                                "".join(partial_reasoning),
                            )
                        yield {"type": "stopped"}
                        return
                    if ev["type"] == "final":
                        final = ev
                        break
                    if ev["type"] == "delta":
                        partial_content.append(ev.get("text", ""))
                    elif ev["type"] == "thinking":
                        partial_reasoning.append(ev.get("text", ""))
                    elif ev["type"] == "move_to_reasoning":
                        partial_reasoning.extend(partial_content)
                        partial_content.clear()
                    yield ev

                if final is None:
                    yield {"type": "error", "text": "engine stream ended without final"}
                    return

                content = final["content"]
                reasoning = final["reasoning"]
                tool_calls = final["tool_calls"]

                db.add_message(
                    conv_id,
                    "assistant",
                    content,
                    reasoning,
                    tool_calls=tool_calls or None,
                )
                history.append({
                    "role": "assistant",
                    "content": content or "",
                    **({"tool_calls": tool_calls} if tool_calls else {}),
                })

                if not tool_calls:
                    # Optional Rhodes.Core post-answer review (Off | Auto | On)
                    rmode = str(self.settings.get("review_mode") or "off").strip().lower()
                    dec = decide_review(rmode, turn_tool_steps, content)
                    if dec.should_review and not auto_approve:
                        note = await run_review(self.engine, dec, turn_tool_steps, content)
                        if note:
                            yield {"type": "review", "reason": dec.reason, "text": note}
                    yield {
                        "type": "done",
                        "finish_reason": final.get("finish_reason"),
                        "loop_stopped": bool(final.get("loop_stopped")),
                        "token_stats": db.active_token_stats(conv_id),
                    }
                    new_title = await self.finalize(conv_id)
                    if new_title:
                        yield {"type": "title", "conversation_id": conv_id, "title": new_title}
                    return

                # Execute tool calls in worker threads so the FastAPI event loop stays responsive.
                pending_images: list[dict] = []
                round_sig_parts: list[str] = []
                last_round_had_error = False
                for call in tool_calls:
                    if cancel_ev.is_set():
                        yield {"type": "stopped"}
                        return

                    name = call["function"]["name"]
                    call_id = call["id"]
                    try:
                        args = json.loads(call["function"]["arguments"] or "{}")
                    except json.JSONDecodeError:
                        args = {}
                    yield {"type": "tool_call", "id": call_id, "name": name, "args": args}

                    # Interactive ask_user question card (Rhodes.Core)
                    if name == "ask_user":
                        if auto_approve:
                            result = "Autonomous turn: user unavailable to answer; proceed with your best judgment."
                        else:
                            qid = self.questions.begin()
                            yield {
                                "type": "question",
                                "id": qid,
                                "question": str(args.get("question") or "Please clarify:"),
                                "options": [str(o) for o in (args.get("options") or [])[:6]],
                            }
                            ans = await self.questions.wait(qid, cancel_ev)
                            if cancel_ev.is_set():
                                yield {"type": "stopped"}
                                return
                            result = f"User answered: {ans}"
                        db.add_message(conv_id, "tool", result, tool_call_id=call_id, name=name)
                        history.append({"role": "tool", "tool_call_id": call_id, "content": result})
                        yield {"type": "tool_result", "id": call_id, "name": name, "preview": result[:800]}
                        continue

                    if is_risky(self.tools, name) and not auto_approve:
                        aid = self.approvals.begin(db, conv_id, name, args)
                        yield {"type": "approval", "id": aid, "tool": name, "args": args}
                        approved, reason = await self.approvals.wait(db, aid, cancel_ev)
                        yield {
                            "type": "approval_result",
                            "id": aid,
                            "approved": approved,
                            "reason": reason,
                        }
                        if cancel_ev.is_set():
                            yield {"type": "stopped"}
                            return
                        if not approved:
                            result = (
                                f"User denied this action ({reason or 'no reason given'}). "
                                "Do not retry without asking."
                            )
                            db.add_message(conv_id, "tool", result, tool_call_id=call_id, name=name)
                            history.append({"role": "tool", "tool_call_id": call_id, "content": result})
                            continue

                    tool_ctx = {
                        "conv_id": conv_id,
                        "workspace": self.workspace,
                        "ledger": ledger,
                        "seen_notes": seen_notes,
                        "pending_images": pending_images,
                        "unlocked_groups": unlocked_groups,
                        "transcribe_command": self.settings.get("transcribe_command", ""),
                        "ping_notifier": getattr(self, "ping_notifier", None),
                    }
                    raw_result = await asyncio.to_thread(run_tool, self.tools, name, args, tool_ctx)
                    result = distill_tool_output(name, raw_result, mode=opt_mode)
                    if result.startswith("Error:"):
                        last_round_had_error = True
                    turn_tool_steps.append({"name": name, "args": args, "result": result})
                    db.add_message(conv_id, "tool", result, tool_call_id=call_id, name=name)
                    history.append({"role": "tool", "tool_call_id": call_id, "name": name, "content": result})
                    yield {
                        "type": "tool_result",
                        "id": call_id,
                        "name": name,
                        "preview": result[:800],
                    }
                    # Normalize volatile screenshot filename tokens before hashing so stuck scrolling loops are caught
                    norm_result = result.split("Screenshot attached:", 1)[0]
                    canon_args = json.dumps(args, sort_keys=True, ensure_ascii=False)
                    rhash = hashlib.sha256(norm_result.encode("utf-8", errors="ignore")).hexdigest()[:16]
                    round_sig_parts.append(f"{name}:{canon_args}:{rhash}")

                # Attach any screen captures / images / video frames produced by media/browser tools
                if pending_images:
                    parts: list[dict] = [
                        {
                            "type": "text",
                            "text": "Here are the captured image(s)/video frame(s) from the tool above. Inspect them carefully and answer the user.",
                        }
                    ]
                    for cap in pending_images[:12]:
                        yield {
                            "type": "image",
                            "url": cap["url"],
                            "filename": cap["filename"],
                            "width": cap.get("width"),
                            "height": cap.get("height"),
                            "backend": cap.get("backend"),
                            "mode": cap.get("mode"),
                        }
                        try:
                            data_url = capture_to_data_url(captures_dir, cap["filename"])
                            parts.append({"type": "image_url", "image_url": {"url": data_url}})
                        except ValueError:
                            continue
                    if len(parts) > 1:
                        history.append({"role": "user", "content": parts})

                # Smart identical-loop circuit breaker (prevents runaway loops at high round limits
                # without interrupting genuine progress like scrolling through a long page).
                round_sig = "|".join(round_sig_parts) if round_sig_parts else None
                if round_sig and round_sig == last_round_sig:
                    repeat_streak += 1
                    if repeat_streak == 2:
                        history.append({
                            "role": "user",
                            "content": (
                                "[Loop guard] The last 3 tool rounds produced identical calls and identical output. "
                                "Change strategy or present your final answer now instead of repeating the same call."
                            ),
                        })
                    elif repeat_streak >= 4:
                        yield {
                            "type": "error",
                            "text": "stopped: repeated identical tool loop detected (5 identical rounds)",
                        }
                        return
                else:
                    last_round_sig = round_sig
                    repeat_streak = 0

            yield {"type": "error", "text": f"tool round limit reached ({effective_rounds} rounds)"}
        finally:
            if self._cancel_events.get(conv_id) is cancel_ev:
                self._cancel_events.pop(conv_id, None)

    async def finalize(self, conv_id: int) -> str | None:
        """Post-turn housekeeping: auto-title, compaction, idle memory extraction."""
        new_title: str | None = None
        try:
            if self.titler:
                new_title = await self.titler.maybe_title(conv_id)
            if self.compactor:
                await self.compactor.maybe_compact(conv_id)
            if self.extractor:
                await self.extractor.maybe_extract(conv_id)
            if self.skill_reviewer:
                asyncio.create_task(self.skill_reviewer.review_recent(conv_id=conv_id, force=False))
        except Exception as e:  # noqa: BLE001
            print(f"[chat] finalize error: {e}")
        return new_title

    async def run_text(self, conv_id: int, user_text: str, thinking: str = "auto") -> str:
        """Run a fully autonomous turn (approvals auto-granted) and return final text."""
        parts: list[str] = []
        async for ev in self.turn(conv_id, user_text, thinking=thinking, auto_approve=True):
            if ev["type"] == "delta":
                parts.append(ev.get("text", ""))
            elif ev["type"] == "move_to_reasoning":
                parts.clear()
            elif ev["type"] == "error":
                return f"[error] {ev.get('text', 'unknown')}"
        return "".join(parts).strip() or "[no response]"
