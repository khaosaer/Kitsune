"""Automatic Token & Context Optimizer for Kitsune.

Dramatically cuts prompt, tool-schema, history, vision, and reasoning token usage
for local LLMs (Qwen4 / llama.cpp / PolyStrata) without losing any capabilities:

1. **Tool Schema Compaction**: strips verbose filler from tool & parameter
   descriptions while preserving all names, types, enums, and required fields
   (~50-60% smaller JSON per tool).
2. **Dynamic Context-Aware Tool Routing (`enable_tools`)**: sends only the
   minimal tool groups relevant to the user's message + active integrations
   (e.g. Waterfox OR headless browser, never both at once unless asked), while
   providing a tiny `enable_tools(groups=[...])` tool so the model can unlock
   any dormant group mid-turn in 1 call.
3. **Tool Output Distillation**: strips ANSI escapes, redundant whitespace, and
   overlong DOM/shell tails before inserting into conversation history.
4. **In-Flight Rolling Context & Vision Pruning**: before every LLM call
   (without modifying SQLite!), compresses tool outputs from completed prior
   turns into 1-line digests, distills tool outputs older than the last N rounds
   of the current turn, and prunes stale tool-captured images so only the most
   recent frames occupy multimodal vision tokens.
5. **Adaptive Multi-Round Thinking**: steps down redundant mid-loop `<think>`
   effort on mechanical follow-up tool rounds when `thinking="auto"`, stepping
   right back up if any tool errors.
"""
from __future__ import annotations

import copy
import json
import re
import threading
from dataclasses import dataclass
from typing import Any

# ANSI color / control sequence stripper
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[a-zA-Z]|\x1b\][^\x07]*\x07")
_MULTI_NL_RE = re.compile(r"\n{3,}")
_MULTI_SPACE_RE = re.compile(r"[ \t]{3,}")

OPTIMIZER_MODES = ("balanced", "aggressive", "off")


def normalize_mode(mode: str | None) -> str:
    m = (mode or "balanced").strip().lower()
    return m if m in OPTIMIZER_MODES else "balanced"


def estimate_tokens(text: str | None) -> int:
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def estimate_messages_tokens(messages: list[dict]) -> int:
    total = 0
    for m in messages:
        total += 6  # per-message framing overhead
        c = m.get("content")
        if isinstance(c, str):
            total += estimate_tokens(c)
        elif isinstance(c, list):
            for part in c:
                if not isinstance(part, dict):
                    continue
                if part.get("type") == "text":
                    total += estimate_tokens(part.get("text", ""))
                elif part.get("type") == "image_url":
                    # Local VLMs typically budget ~600-1200 tokens per image
                    total += 850
        tc = m.get("tool_calls")
        if tc:
            total += estimate_tokens(json.dumps(tc, ensure_ascii=False))
    return total


# --------------------------------------------------------------------------
# 1. Tool groups & compact schema builder
# --------------------------------------------------------------------------

TOOL_GROUPS: dict[str, tuple[str, ...]] = {
    "core": (
        "web_search",
        "web_fetch",
        "save_memory",
        "search_memory",
        "todo",
        "open_desktop",
        "ask_user",
        "enable_tools",
    ),
    "waterfox": (
        "waterfox_tabs",
        "waterfox_open",
        "waterfox_read",
        "waterfox_scroll",
        "waterfox_click",
        "waterfox_select",
        "waterfox_type",
        "waterfox_screenshot",
    ),
    "browser": (
        "browser_open",
        "browser_scroll",
        "browser_click",
        "browser_type",
        "browser_read",
        "browser_screenshot",
        "browser_close",
    ),
    "files": (
        "list_files",
        "search_files",
        "read_file",
        "write_file",
        "edit_file",
        "delete_file",
        "run_command",
        "run_python",
    ),
    "media": (
        "see_screen",
        "view_image",
        "read_video",
    ),
    "github": (
        "github_repos",
        "github_repo_info",
        "github_issues",
        "github_create_issue",
        "clone_repo",
    ),
    "knowledge": (
        "search_knowledge",
        "read_knowledge",
        "list_knowledge",
    ),
    "skills": (
        "skill_view",
        "skill_manage",
        "propose_skill",
        "update_memory",
        "forget_memory",
        "search_chats",
        "read_chat",
    ),
    "notify": (
        "ping_user",
        "leave_card",
        "send_webhook",
        "claude_code",
    ),
}

TOOL_TO_GROUP: dict[str, str] = {
    name: grp for grp, names in TOOL_GROUPS.items() for name in names
}

GROUP_HINTS: dict[str, str] = {
    "waterfox": "control user's open Waterfox tabs (read/scroll/click/select/type/screenshot)",
    "browser": "headless Chromium browser (open/scroll/click/type/read/screenshot)",
    "files": "workspace files & shell/python (list/read/write/edit/delete/run_command/run_python)",
    "media": "desktop screen capture, image crop/zoom, ffmpeg video frames",
    "github": "GitHub repos, issues, clone",
    "knowledge": "search & read indexed PDFs/docs/notes library",
    "skills": "skills, memory edit/delete, past chat search",
    "notify": "desktop ping, journal card, Discord/Slack webhook, claude_code",
}

# Keyword regexes that automatically activate relevant tool groups for a user turn
_GROUP_TRIGGERS: dict[str, re.Pattern] = {
    "waterfox": re.compile(
        r"\b(waterfox|browser|tab|tabs|site|website|webpage|page|scroll|click|select|dropdown|button|link|youtube|video|watch|twitch|reddit|twitter|x\.com|http|https|www\.|\.com|\.org|\.net|\.io|play|pause|open)\b",
        re.IGNORECASE,
    ),
    "browser": re.compile(
        r"\b(headless|chromium|chrome|browser_open|browser_scroll|scrape|render)\b",
        re.IGNORECASE,
    ),
    "files": re.compile(
        r"\b(file|files|folder|dir|directory|workspace|code|script|python|bash|shell|command|terminal|edit|write|create|patch|fix|bug|test|tests|build|run|install|grep|search_files|json|yaml|toml|html|css|js|ts|py|sh|md|log|logs|disk|cpu|gpu|system|process|kill|restart)\b|[./\\][\w-]+\.\w{1,5}",
        re.IGNORECASE,
    ),
    "media": re.compile(
        r"\b(screen|screenshot|desktop|look|see|seeing|monitor|window|image|picture|photo|png|jpg|jpeg|webp|gif|video|mp4|mkv|webm|mov|ffmpeg|frame|frames|crop|zoom)\b",
        re.IGNORECASE,
    ),
    "github": re.compile(
        r"\b(github|repo|repos|repository|repositories|issue|issues|pr|prs|pull request|commit|commits|clone|branch|git)\b",
        re.IGNORECASE,
    ),
    "knowledge": re.compile(
        r"\b(knowledge|library|doc|docs|document|documents|pdf|pdfs|manual|reference|indexed|notes|room'?s knowledge)\b",
        re.IGNORECASE,
    ),
    "skills": re.compile(
        r"\b(skill|skills|learn|learned|workflow|procedure|remember|memory|memories|forget|past chat|previous chat|earlier chat|history|habit)\b",
        re.IGNORECASE,
    ),
    "notify": re.compile(
        r"\b(ping|notify|notification|alert|remind|reminder|discord|slack|webhook|journal|card|claude|claude_code|autonomy|check-?in)\b",
        re.IGNORECASE,
    ),
}

# Tight hand-crafted 1-line tool descriptions used when compact schema optimization is ON
_COMPACT_TOOL_DESC: dict[str, str] = {
    "list_files": "List workspace files/dirs.",
    "search_files": "Regex search in workspace files.",
    "read_file": "Read workspace file lines (required before write/edit).",
    "write_file": "Write/overwrite workspace file (syntax-checked).",
    "edit_file": "Replace unique snippet in workspace file.",
    "delete_file": "Delete workspace file.",
    "run_command": "Run shell command in workspace.",
    "run_python": "Run Python code in workspace.",
    "open_desktop": "Open URL or file on user's desktop.",
    "see_screen": "Capture user's live desktop screen.",
    "view_image": "Inspect workspace/capture image (optional 0..1 crop).",
    "read_video": "Extract video frames (+ optional audio transcript) via ffmpeg.",
    "propose_skill": "Queue reusable skill proposal for user review.",
    "ask_user": "Ask user a concise clarifying question with optional choices.",
    "web_fetch": "HTTP fetch URL (cleaned text; GitHub via API).",
    "web_search": "Web search (DuckDuckGo).",
    "github_repos": "List user's GitHub repos.",
    "github_repo_info": "Read GitHub repo tree, README, or file.",
    "github_issues": "List GitHub repo issues/PRs.",
    "github_create_issue": "Create a GitHub issue.",
    "clone_repo": "Clone Git/GitHub repo into workspace.",
    "send_webhook": "Post message to Discord/Slack webhook.",
    "save_memory": "Save durable fact/preference to long-term memory.",
    "search_memory": "Search long-term memories.",
    "update_memory": "Update memory by id.",
    "forget_memory": "Delete memory by id.",
    "search_chats": "Search past conversations.",
    "read_chat": "Read messages from a past conversation.",
    "skill_view": "List or read a skill.",
    "skill_manage": "Create/update/archive a skill.",
    "search_knowledge": "BM25 search indexed knowledge library.",
    "read_knowledge": "Read line range from a knowledge doc.",
    "list_knowledge": "List indexed knowledge docs.",
    "leave_card": "Save a card to Autonomy Journal.",
    "ping_user": "Send interactive desktop ping notification to user.",
    "browser_open": "Open URL in headless Chromium + scroll/DOM info.",
    "browser_scroll": "Scroll headless Chromium page/container (supports infinite scroll).",
    "browser_click": "Click selector or text in headless Chromium.",
    "browser_type": "Type into selector in headless Chromium.",
    "browser_read": "Read viewport/full text from headless Chromium.",
    "browser_screenshot": "Screenshot headless Chromium page.",
    "browser_close": "Close headless Chromium tab.",
    "waterfox_tabs": "List open Waterfox tabs (zero mouse/key hijack).",
    "waterfox_open": "Open/reuse single dedicated Waterfox browsing tab (or focus tab_id).",
    "waterfox_read": "Read Waterfox tab text, scroll pos & elements.",
    "waterfox_scroll": "Scroll Waterfox tab/container directly in DOM.",
    "waterfox_click": "DOM-click element in Waterfox (ad-guarded, mouse untouched).",
    "waterfox_select": "Select dropdown option, checkbox/radio, ARIA item, or text in Waterfox.",
    "waterfox_type": "Fill input/textarea in Waterfox (keyboard untouched).",
    "waterfox_screenshot": "Capture Waterfox tab screenshot.",
    "todo": "Manage conversation todo list.",
    "claude_code": "Delegate coding task to Claude Code CLI.",
    "enable_tools": "Unlock dormant tool groups for this turn.",
}


def _shorten_desc(text: str, max_len: int = 72) -> str:
    s = " ".join((text or "").split()).strip()
    if len(s) <= max_len:
        return s
    # Keep first sentence/clause cleanly
    for sep in (". ", " — ", " ("):
        idx = s.find(sep)
        if 12 <= idx <= max_len:
            return s[:idx].rstrip(".,;:")
    return s[: max_len - 1].rstrip() + "…"


def compact_tool_schema(schema: dict, aggressive: bool = False) -> dict:
    """Return a token-optimized copy of an OpenAI tool function schema."""
    out = copy.deepcopy(schema)
    fn = out.get("function")
    if not isinstance(fn, dict):
        return out
    name = fn.get("name", "")
    if name in _COMPACT_TOOL_DESC:
        fn["description"] = _COMPACT_TOOL_DESC[name]
    else:
        fn["description"] = _shorten_desc(fn.get("description", ""), 70 if aggressive else 95)

    params = fn.get("parameters")
    if isinstance(params, dict):
        props = params.get("properties")
        if isinstance(props, dict):
            max_p = 36 if aggressive else 58
            for p_name, p_def in props.items():
                if not isinstance(p_def, dict):
                    continue
                # Enums are self-describing; drop redundant descriptions in aggressive mode
                if aggressive and "enum" in p_def:
                    p_def.pop("description", None)
                elif "description" in p_def:
                    p_def["description"] = _shorten_desc(str(p_def["description"]), max_p)
        if not params.get("required"):
            params.pop("required", None)
    return out


def select_tool_groups(
    user_text: str,
    *,
    available_tools: dict[str, Any],
    history: list[dict] | None = None,
    waterfox_connected: bool = False,
    github_connected: bool = False,
    has_knowledge: bool = False,
    has_attached_images: bool = False,
    is_autonomous: bool = False,
    explicit_groups: set[str] | None = None,
) -> set[str]:
    """Choose the minimal set of tool groups needed for this turn."""
    selected: set[str] = {"core"}
    if explicit_groups:
        selected.update(g for g in explicit_groups if g in TOOL_GROUPS)

    text = user_text or ""
    if has_attached_images:
        selected.add("media")
    if is_autonomous:
        selected.update({"notify", "files"})

    # Keep groups for any tools already invoked in recent conversation history
    if history:
        for msg in history[-16:]:
            for tc in msg.get("tool_calls") or []:
                tname = (tc.get("function") or {}).get("name")
                grp = TOOL_TO_GROUP.get(tname)
                if grp:
                    selected.add(grp)

    # Keyword-triggered activation
    for grp, pat in _GROUP_TRIGGERS.items():
        if not pat.search(text):
            continue
        if grp == "waterfox":
            if waterfox_connected:
                selected.add("waterfox")
            else:
                # Waterfox extension not connected -> fall back to headless Chromium
                selected.add("browser")
        elif grp == "github":
            if github_connected:
                selected.add("github")
        elif grp == "knowledge":
            if has_knowledge:
                selected.add("knowledge")
        else:
            selected.add(grp)

    # If user explicitly named "waterfox", expose waterfox tools even if disconnected (so error message guides install)
    if re.search(r"\bwaterfox\b", text, re.IGNORECASE):
        selected.add("waterfox")

    # Never duplicate both 8 Waterfox + 7 Chromium tools unless both were explicitly requested
    if "waterfox" in selected and "browser" in selected:
        if not _GROUP_TRIGGERS["browser"].search(text) and "browser" not in (explicit_groups or set()):
            selected.discard("browser")

    # Keep only groups that have at least one registered tool
    return {g for g in selected if any(t in available_tools for t in TOOL_GROUPS[g])}


def build_optimized_schemas(
    all_tools: dict[str, dict[str, Any]],
    active_groups: set[str],
    *,
    mode: str = "balanced",
) -> tuple[list[dict], int, int]:
    """Build active tool schema list and report (full_tokens, optimized_tokens)."""
    full_schemas = [t["schema"] for t in all_tools.values()]
    full_tok = estimate_tokens(json.dumps(full_schemas, ensure_ascii=False))

    if mode == "off":
        return full_schemas, full_tok, full_tok

    aggressive = mode == "aggressive"
    chosen_names: set[str] = set()
    for grp in active_groups:
        chosen_names.update(TOOL_GROUPS.get(grp, ()))
    # Include any custom/unclassified tools safely
    for name in all_tools:
        if name not in TOOL_TO_GROUP:
            chosen_names.add(name)

    dormant = [g for g in TOOL_GROUPS if g != "core" and g not in active_groups and any(t in all_tools for t in TOOL_GROUPS[g])]

    out: list[dict] = []
    for name, entry in all_tools.items():
        if name not in chosen_names:
            continue
        if name == "enable_tools" and not dormant:
            continue
        s = compact_tool_schema(entry["schema"], aggressive=aggressive)
        if name == "enable_tools" and dormant:
            hint_str = "; ".join(f"{g}: {GROUP_HINTS.get(g, g)}" for g in dormant)
            s["function"]["description"] = f"Unlock more tool groups if needed ({hint_str})."
            props = s["function"].get("parameters", {}).get("properties", {})
            if "groups" in props and isinstance(props["groups"].get("items"), dict):
                props["groups"]["items"]["enum"] = dormant
        out.append(s)

    opt_tok = estimate_tokens(json.dumps(out, ensure_ascii=False))
    return out, full_tok, opt_tok


# --------------------------------------------------------------------------
# 2. Tool output distillation & rolling context / vision pruning
# --------------------------------------------------------------------------

def distill_tool_output(tool_name: str, text: str, mode: str = "balanced") -> str:
    """Clean ANSI noise, excessive whitespace, and overlong tails from fresh tool output."""
    if not text or mode == "off":
        return text
    cleaned = _ANSI_RE.sub("", text)
    cleaned = _MULTI_SPACE_RE.sub("  ", cleaned)
    cleaned = _MULTI_NL_RE.sub("\n\n", cleaned).strip()

    # Tool-aware soft ceilings (still plenty for full DOM / code reading, without 20k bloat)
    if mode == "aggressive":
        cap = 4500 if tool_name.startswith(("waterfox_", "browser_", "web_")) else 7000
    else:
        cap = 7500 if tool_name.startswith(("waterfox_", "browser_", "web_")) else 11000

    if len(cleaned) <= cap:
        return cleaned
    head_len = int(cap * 0.72)
    tail_len = cap - head_len
    omitted = len(cleaned) - cap
    return (
        cleaned[:head_len].rstrip()
        + f"\n\n... [trimmed {omitted:,} chars to save tokens] ...\n\n"
        + cleaned[-tail_len:].lstrip()
    )


def _summarize_stale_tool(tool_name: str, content: str, max_chars: int = 240) -> str:
    """Compress an older tool output into a high-signal 1-3 line digest keeping key metadata."""
    if not content or len(content) <= max_chars:
        return content
    lines = [ln.strip() for ln in content.splitlines() if ln.strip()]
    kept: list[str] = []
    # Preserve URL, Title, Scroll, exit code, or header lines first
    for ln in lines[:12]:
        if ln.startswith(("URL:", "Title:", "Scroll:", "Waterfox Tab", "Opened ", "Navigated ", "Clicked ", "Selected ", "Scrolled ", "exit code ", "HTTP ", "Error:", "[input-guard]", "[ad-guard]")):
            kept.append(ln[:140])
            if len(kept) >= 3:
                break
    if not kept and lines:
        kept.append(lines[0][:160])
    summary = " | ".join(kept)
    if len(summary) > max_chars:
        summary = summary[: max_chars - 1].rstrip() + "…"
    return f"[Pruned earlier {tool_name or 'tool'} output ({len(content):,} chars): {summary}]"


def optimize_messages_for_llm(
    messages: list[dict],
    *,
    mode: str = "balanced",
    max_context_tokens: int = 28_000,
) -> tuple[list[dict], dict[str, int]]:
    """Return a token-optimized copy of `messages` ready for `stream_chat`.

    Never mutates the input list or SQLite DB:
    - Compresses tool results from COMPLETED prior turns into crisp 1-line digests.
    - Inside the CURRENT turn, keeps the latest N tool outputs verbatim (3 in
      balanced, 2 in aggressive) and distills older in-turn tool outputs.
    - Prunes stale multimodal `image_url` attachments so only the newest 1-2
      tool screenshots stay in context (protecting VRAM & vision tokens).
    - Enforces a rolling `max_context_tokens` budget on very long turns.
    """
    before_tok = estimate_messages_tokens(messages)
    if mode == "off" or len(messages) <= 2:
        return list(messages), {
            "before_tokens": before_tok,
            "after_tokens": before_tok,
            "saved_tokens": 0,
            "pruned_tools": 0,
            "pruned_images": 0,
        }

    aggressive = mode == "aggressive"
    keep_recent_tools = 2 if aggressive else 3
    keep_recent_images = 1 if aggressive else 2
    stale_tool_cap = 180 if aggressive else 260
    old_turn_tool_cap = 120 if aggressive else 180
    budget = 18_000 if aggressive else max_context_tokens

    # Locate index of the latest real user prompt (ignoring synthetic image-attachment user turns)
    last_user_idx = 0
    for i in range(len(messages) - 1, 0, -1):
        m = messages[i]
        if m.get("role") == "user":
            c = m.get("content")
            is_tool_img = (
                isinstance(c, list)
                and any(isinstance(p, dict) and "captured image(s)" in str(p.get("text", "")) for p in c)
            )
            if not is_tool_img:
                last_user_idx = i
                break

    # Map tool_call_id -> tool_name from assistant messages
    id_to_name: dict[str, str] = {}
    for m in messages:
        for tc in m.get("tool_calls") or []:
            tid = tc.get("id")
            tname = (tc.get("function") or {}).get("name", "")
            if tid and tname:
                id_to_name[tid] = tname

    # Collect indices of tool messages in current turn & image-bearing user messages
    cur_turn_tool_idxs = [i for i in range(last_user_idx + 1, len(messages)) if messages[i].get("role") == "tool"]
    keep_tool_set = set(cur_turn_tool_idxs[-keep_recent_tools:]) if keep_recent_tools > 0 else set()

    tool_img_idxs = [
        i for i, m in enumerate(messages)
        if m.get("role") == "user"
        and isinstance(m.get("content"), list)
        and any(isinstance(p, dict) and p.get("type") == "image_url" for p in m["content"])
        and i != last_user_idx
    ]
    keep_img_set = set(tool_img_idxs[-keep_recent_images:]) if keep_recent_images > 0 else set()

    pruned_tools = 0
    pruned_images = 0
    out: list[dict] = []

    for i, m in enumerate(messages):
        role = m.get("role")
        if role == "tool":
            content = str(m.get("content") or "")
            tname = m.get("name") or id_to_name.get(m.get("tool_call_id", ""), "tool")
            if i < last_user_idx:
                # Completed prior turn: compress bulky historical tool output
                if len(content) > old_turn_tool_cap + 60:
                    nm = dict(m)
                    nm["content"] = _summarize_stale_tool(tname, content, max_chars=old_turn_tool_cap)
                    out.append(nm)
                    pruned_tools += 1
                    continue
            elif i not in keep_tool_set:
                # Older round inside current multi-round turn
                if len(content) > stale_tool_cap + 80:
                    nm = dict(m)
                    nm["content"] = _summarize_stale_tool(tname, content, max_chars=stale_tool_cap)
                    out.append(nm)
                    pruned_tools += 1
                    continue
            out.append(m)
            continue

        if i in tool_img_idxs and i not in keep_img_set:
            # Drop stale base64 tool screenshots from earlier rounds so vision tokens don't explode
            img_cnt = sum(1 for p in m["content"] if isinstance(p, dict) and p.get("type") == "image_url")
            pruned_images += img_cnt
            out.append({
                "role": "user",
                "content": f"[{img_cnt} earlier tool screenshot(s) omitted to save vision tokens]",
            })
            continue

        out.append(m)

    # Hard rolling token-budget guard: if still over budget on very long turns, trim oldest non-system history
    cur_tok = estimate_messages_tokens(out)
    if cur_tok > budget and len(out) > 6:
        # Step A: trim any oversized non-recent assistant/tool messages first
        for idx in range(1, max(1, len(out) - 4)):
            if cur_tok <= budget:
                break
            c = out[idx].get("content")
            if isinstance(c, str) and len(c) > 600:
                nm = dict(out[idx])
                nm["content"] = c[:320].rstrip() + f"\n… [trimmed {len(c) - 320:,} chars for context budget]"
                out[idx] = nm
                cur_tok = estimate_messages_tokens(out)

        # Step B: drop oldest completed turns (keeping system[0] and the current active turn intact!)
        while cur_tok > budget and len(out) > 6:
            # Find the earliest safe slice boundary (before last_user_idx)
            drop_end = None
            for k in range(2, min(len(out) - 4, last_user_idx)):
                if out[k].get("role") == "user":
                    drop_end = k
                    break
            if drop_end is None:
                break
            dropped = drop_end - 1
            out = [out[0], {"role": "system", "content": f"[{dropped} earlier message(s) omitted to stay within fast token budget.]"}] + out[drop_end:]
            last_user_idx = max(1, last_user_idx - dropped + 1)
            cur_tok = estimate_messages_tokens(out)

    after_tok = estimate_messages_tokens(out)
    return out, {
        "before_tokens": before_tok,
        "after_tokens": after_tok,
        "saved_tokens": max(0, before_tok - after_tok),
        "pruned_tools": pruned_tools,
        "pruned_images": pruned_images,
    }


def adaptive_round_thinking(
    requested_thinking: str,
    effective_thinking: str,
    round_idx: int,
    last_had_error: bool,
    mode: str = "balanced",
) -> str:
    """Step down redundant `<think>` effort on routine follow-up tool rounds when thinking='auto'."""
    if mode == "off" or (requested_thinking or "auto").strip().lower() != "auto":
        return effective_thinking
    if round_idx == 0 or last_had_error:
        return effective_thinking
    if mode == "aggressive":
        return "off" if effective_thinking in ("off", "light", "full") else "light"
    # balanced: keep light on routine follow-up rounds instead of full/code reasoning every step
    if effective_thinking in ("full", "code", "deep"):
        return "light"
    return effective_thinking


# --------------------------------------------------------------------------
# 3. Runtime savings tracker (shown in Settings & /api/optimizer/status)
# --------------------------------------------------------------------------

@dataclass
class OptimizerStats:
    calls_optimized: int = 0
    schema_tokens_saved: int = 0
    history_tokens_saved: int = 0
    tools_pruned: int = 0
    images_pruned: int = 0
    last_active_tools: int = 0
    last_total_tools: int = 0
    last_prompt_tokens: int = 0
    last_saved_tokens: int = 0


class TokenOptimizerTracker:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stats = OptimizerStats()

    def record(
        self,
        *,
        active_tools: int,
        total_tools: int,
        schema_saved: int,
        history_saved: int,
        pruned_tools: int,
        pruned_images: int,
        prompt_tokens: int,
    ) -> None:
        with self._lock:
            s = self._stats
            s.calls_optimized += 1
            s.schema_tokens_saved += max(0, schema_saved)
            s.history_tokens_saved += max(0, history_saved)
            s.tools_pruned += max(0, pruned_tools)
            s.images_pruned += max(0, pruned_images)
            s.last_active_tools = active_tools
            s.last_total_tools = total_tools
            s.last_prompt_tokens = prompt_tokens
            s.last_saved_tokens = max(0, schema_saved) + max(0, history_saved)

    def snapshot(self, mode: str) -> dict[str, Any]:
        with self._lock:
            s = self._stats
            total_saved = s.schema_tokens_saved + s.history_tokens_saved
            return {
                "mode": normalize_mode(mode),
                "calls_optimized": s.calls_optimized,
                "total_tokens_saved": total_saved,
                "schema_tokens_saved": s.schema_tokens_saved,
                "history_tokens_saved": s.history_tokens_saved,
                "tools_pruned": s.tools_pruned,
                "images_pruned": s.images_pruned,
                "last_active_tools": s.last_active_tools,
                "last_total_tools": s.last_total_tools,
                "last_prompt_tokens": s.last_prompt_tokens,
                "last_saved_tokens": s.last_saved_tokens,
            }
