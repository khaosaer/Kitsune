"""Tool registry: OpenAI function-calling schemas + executors.

Every tool is `{"schema": {...}, "risky": bool, "run": fn(args, ctx) -> str}`.
Risky tools pause on an approval unless auto-approve is enabled. Executors run
in a worker thread (`asyncio.to_thread`) and receive a per-conversation `ctx`
containing persistent `ledger`, `seen_notes`, `db`, `memory`, `skills`,
`accounts`, `workspace`, and `conv_id`.
"""
from __future__ import annotations

import asyncio
import html
import json
import os
import re
import shutil
import subprocess
import sys
import urllib.parse
from pathlib import Path
from typing import Any

import httpx

from .accounts import AccountStore
from .browser import BrowserError, BrowserManager
from .db import DB
from .desktop import capture_screen, dispatch_desktop_ping, open_on_desktop, resolve_desktop_env
from .input_guard import KeyHoldGuard
from .knowledge import KnowledgeIndex
from .media import MediaError, extract_video_frames, prepare_image, transcribe_video
from .memory import MemoryStore
from .skills import SkillStore
from .syntax_check import check_syntax, collect_folder_notes, describe_problem
from .waterfox import WaterfoxBridge, WaterfoxError

MAX_OUTPUT = 20_000
_SKIP_DIRS = {
    ".git", "node_modules", "__pycache__", ".venv", "venv",
    "dist", "build", "target", ".next", ".kitsune-trash",
}


class ToolError(Exception):
    pass


def _truncate(s: str, n: int = MAX_OUTPUT) -> str:
    s = str(s)
    if len(s) <= n:
        return s
    return s[:n] + f"\n… [truncated {len(s) - n} chars]"


# --------------------------------------------------------------------------
# path guarding
# --------------------------------------------------------------------------

def _make_guard(workspace: Path):
    workspace = workspace.resolve()

    def guard(path: str) -> Path:
        p = Path(path)
        if p.is_absolute():
            raise ToolError(
                f"absolute paths are not allowed: {path} (use paths relative to the workspace)"
            )
        cand = (workspace / p).resolve()
        if cand != workspace and not cand.is_relative_to(workspace):
            raise ToolError(f"path escapes the workspace: {path}")
        return cand

    return guard, workspace


# --------------------------------------------------------------------------
# workspace file tools
# --------------------------------------------------------------------------

def _list_files(args: dict, ctx: dict) -> str:
    guard, workspace = ctx["guard"], ctx["workspace"]
    start = guard(args.get("path", "."))
    if not start.exists():
        raise ToolError(f"not found: {args.get('path', '.')}")
    notes = collect_folder_notes(start, workspace, ctx.setdefault("seen_notes", set()))
    if start.is_file():
        return f"{start.name}  ({start.stat().st_size} bytes){notes}"

    entries: list[str] = []
    for root_str, dirs, files in os.walk(start):
        root = Path(root_str)
        dirs[:] = sorted(d for d in dirs if d not in _SKIP_DIRS and not d.startswith("."))
        depth = len(root.relative_to(workspace).parts)
        if depth > 4:
            dirs[:] = []
            continue
        for f in sorted(files):
            fp = root / f
            try:
                size = fp.stat().st_size
            except OSError:
                continue
            entries.append(f"{fp.relative_to(workspace).as_posix()}  ({size} bytes)")
            if len(entries) >= 300:
                entries.append("… (more files omitted)")
                return "\n".join(entries) + notes
    body = "\n".join(entries) if entries else "(empty directory)"
    return body + notes


def _search_files(args: dict, ctx: dict) -> str:
    guard, workspace = ctx["guard"], ctx["workspace"]
    pattern = args["pattern"]
    start = guard(args.get("path", "."))
    if not start.exists():
        raise ToolError(f"not found: {args.get('path', '.')}")
    try:
        rx = re.compile(pattern, re.IGNORECASE)
    except re.error as e:
        raise ToolError(f"invalid regex: {e}")

    matches: list[str] = []
    files_to_scan: list[Path] = [start] if start.is_file() else []
    if start.is_dir():
        for root_str, dirs, files in os.walk(start):
            root = Path(root_str)
            dirs[:] = [d for d in dirs if d not in _SKIP_DIRS and not d.startswith(".")]
            for f in sorted(files):
                files_to_scan.append(root / f)

    for fp in files_to_scan:
        try:
            if fp.stat().st_size > 1_000_000:
                continue
            text = fp.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        rel = fp.relative_to(workspace).as_posix()
        for lineno, line in enumerate(text.splitlines(), 1):
            if rx.search(line):
                matches.append(f"{rel}:{lineno}: {line.strip()[:200]}")
                if len(matches) >= 80:
                    matches.append("… (more matches omitted)")
                    return "\n".join(matches)
    return "\n".join(matches) if matches else "No matches found."


def _read_file(args: dict, ctx: dict) -> str:
    guard, workspace = ctx["guard"], ctx["workspace"]
    path = guard(args["path"])
    if not path.exists():
        raise ToolError(f"not found: {args['path']}")
    if path.is_dir():
        raise ToolError(f"{args['path']} is a directory — use list_files")
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        raise ToolError(f"{args['path']} is not a valid UTF-8 text file ({path.stat().st_size} bytes)")
    lines = text.splitlines()
    offset = max(0, int(args.get("offset", 0)))
    limit = max(1, int(args.get("limit", 400)))
    chunk = lines[offset:offset + limit]
    numbered = "\n".join(f"{offset + i + 1:5d}| {line}" for i, line in enumerate(chunk))
    note = f"[lines {offset + 1}-{offset + len(chunk)} of {len(lines)}]"
    ctx.setdefault("ledger", {})[str(path)] = path.stat().st_mtime
    folder_notes = collect_folder_notes(path, workspace, ctx.setdefault("seen_notes", set()))
    return f"{args['path']} {note}\n{numbered}{folder_notes}"


def _write_file(args: dict, ctx: dict) -> str:
    guard = ctx["guard"]
    path = guard(args["path"])
    ledger = ctx.setdefault("ledger", {})
    key = str(path)
    if path.exists():
        mtime = path.stat().st_mtime
        if key not in ledger or abs(ledger[key] - mtime) > 1e-4:
            raise ToolError(
                f"{args['path']} exists and was not read (or changed on disk) in this conversation "
                "(stale-overwrite guard). Read it first with read_file, then rewrite."
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(args["content"], encoding="utf-8")
    ledger[key] = path.stat().st_mtime
    syntax_note = describe_problem(check_syntax(path), args["path"])
    return f"wrote {len(args['content'])} chars to {args['path']}{syntax_note}"


def _edit_file(args: dict, ctx: dict) -> str:
    guard = ctx["guard"]
    path = guard(args["path"])
    ledger = ctx.setdefault("ledger", {})
    key = str(path)
    if not path.exists():
        raise ToolError(f"not found: {args['path']}")
    mtime = path.stat().st_mtime
    if key not in ledger or abs(ledger[key] - mtime) > 1e-4:
        raise ToolError(f"{args['path']} was not read (or changed since) — read_file it first.")
    text = path.read_text(encoding="utf-8")
    old, new = args["old_text"], args["new_text"]
    count = text.count(old)
    if count == 0:
        raise ToolError("old_text not found in the file — check whitespace/context exactly.")
    if count > 1:
        raise ToolError(f"old_text matches {count} times — include more surrounding context to make it unique.")
    path.write_text(text.replace(old, new, 1), encoding="utf-8")
    ledger[key] = path.stat().st_mtime
    syntax_note = describe_problem(check_syntax(path), args["path"])
    return f"edited {args['path']}{syntax_note}"


def _delete_file(args: dict, ctx: dict) -> str:
    guard = ctx["guard"]
    path = guard(args["path"])
    if not path.exists():
        raise ToolError(f"not found: {args['path']}")
    if path.is_dir():
        raise ToolError(f"{args['path']} is a directory — refusing to delete directories.")
    path.unlink()
    ctx.get("ledger", {}).pop(str(path), None)
    return f"deleted {args['path']}"


# --------------------------------------------------------------------------
# execution tools
# --------------------------------------------------------------------------

def _run_command(args: dict, ctx: dict) -> str:
    workspace = ctx["workspace"]
    cmd = args["command"]
    timeout = float(args.get("timeout", 120))
    run_env = resolve_desktop_env()
    run_env["PYTHONUNBUFFERED"] = "1"
    guard: KeyHoldGuard = ctx.get("input_guard") or KeyHoldGuard()

    def _exec() -> str:
        try:
            proc = subprocess.run(
                cmd,
                shell=True,
                cwd=workspace,
                capture_output=True,
                text=True,
                timeout=timeout,
                env=run_env,
            )
        except subprocess.TimeoutExpired:
            raise ToolError(f"command timed out after {timeout}s")
        out = (proc.stdout or "") + (("\n--- stderr ---\n" + proc.stderr) if proc.stderr else "")
        return f"exit code {proc.returncode}\n{_truncate(out.strip()) or '(no output)'}"

    return guard.run_guarded(cmd, _exec)


def _open_desktop(args: dict, ctx: dict) -> str:
    target = (args.get("target") or "").strip()
    if not target:
        raise ToolError("target URL or workspace file path is required.")
    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", target):
        # Resolve relative paths against workspace
        p = Path(target).expanduser()
        if not p.is_absolute():
            p = (ctx["workspace"] / p).resolve()
        if not p.exists():
            raise ToolError(f"file does not exist: {target}")
        target = str(p)
    try:
        return open_on_desktop(target)
    except (ValueError, RuntimeError) as e:
        raise ToolError(str(e))


def _see_screen(args: dict, ctx: dict) -> str:
    captures_dir: Path = ctx["captures_dir"]
    mode = (args.get("mode") or "fullscreen").strip().lower()
    delay_ms = int(args.get("delay_ms") or 0)
    try:
        cap = capture_screen(captures_dir, mode=mode, delay_ms=delay_ms)
    except (ValueError, RuntimeError) as e:
        raise ToolError(str(e))
    ctx.setdefault("pending_images", []).append(cap)
    dims = f"{cap['width']}x{cap['height']}" if cap.get("width") and cap.get("height") else "unknown size"
    return (
        f"Captured desktop screen ({cap['mode']}, {dims}, {cap['bytes']} bytes) "
        f"via native backend '{cap['backend']}' -> {cap['filename']}. "
        "The image is attached to the next message for visual inspection."
    )


def _resolve_media_path(raw_path: str, ctx: dict) -> Path:
    """Resolve a workspace-relative path (or capture filename) safely."""
    clean = (raw_path or "").strip()
    if not clean:
        raise ToolError("path is required.")
    captures_dir: Path = ctx["captures_dir"]
    # Allow referring directly to a captured filename
    cap_cand = (captures_dir / Path(clean).name).resolve()
    if "/" not in clean and "\\" not in clean and cap_cand.is_relative_to(captures_dir.resolve()) and cap_cand.is_file():
        return cap_cand
    guard = ctx["guard"]
    p = guard(clean)
    if not p.is_file():
        raise ToolError(f"media file not found: {clean}")
    return p


def _view_image(args: dict, ctx: dict) -> str:
    ip = _resolve_media_path(args.get("path", ""), ctx)
    captures_dir: Path = ctx["captures_dir"]
    crop = None
    if any(args.get(k) is not None for k in ("crop_x", "crop_y", "crop_w", "crop_h")):
        crop = (
            float(args.get("crop_x", 0.0)),
            float(args.get("crop_y", 0.0)),
            float(args.get("crop_w", 1.0)),
            float(args.get("crop_h", 1.0)),
        )
    try:
        cap = prepare_image(ip, captures_dir, crop=crop, prefix="view")
    except MediaError as e:
        raise ToolError(str(e))
    ctx.setdefault("pending_images", []).append(cap)
    dims = f"{cap.get('orig_width') or cap.get('width')}x{cap.get('orig_height') or cap.get('height')}"
    crop_note = f" (cropped to {crop})" if crop else ""
    return f"Loaded image {args.get('path')} ({dims}{crop_note}) -> {cap['filename']}. Pixels attached for visual inspection."


def _read_video(args: dict, ctx: dict) -> str:
    vp = _resolve_media_path(args.get("path", ""), ctx)
    captures_dir: Path = ctx["captures_dir"]
    start_s = float(args.get("start_s") or 0.0)
    end_s = float(args["end_s"]) if args.get("end_s") is not None else None
    count = max(1, min(12, int(args.get("frames") or 6)))
    try:
        res = extract_video_frames(vp, captures_dir, start_s=start_s, end_s=end_s, count=count)
    except MediaError as e:
        raise ToolError(str(e))

    frames = res["frames"]
    info = res["info"]
    ctx.setdefault("pending_images", []).extend(frames)
    times_str = ", ".join(f["time_label"] for f in frames)
    msg = (
        f"Video {vp.name}: {info['description']}. "
        f"Extracted {len(frames)} stills via ffmpeg at {times_str} — attached in chronological order for visual inspection."
    )
    if args.get("transcribe"):
        cmd = (ctx.get("transcribe_command") or "").strip()
        if cmd:
            try:
                transcript = transcribe_video(vp, cmd)
                if transcript:
                    msg += "\n\nTranscript:\n" + _truncate(transcript, 6000)
            except MediaError as e:
                msg += f"\n\n[Transcript failed: {e}]"
        else:
            msg += "\n\n[No transcribe_command configured in Settings.]"
    return msg


def _propose_skill(args: dict, ctx: dict) -> str:
    skills: SkillStore = ctx["skills"]
    db: DB = ctx["db"]
    try:
        prop = skills.add_proposal(
            name=str(args.get("name") or "").strip().lower(),
            description=str(args.get("description") or "").strip(),
            content=str(args.get("content") or "").strip(),
            action=str(args.get("action") or "create").strip().lower(),
            reason=str(args.get("reason") or "Proposed by Kitsune during chat").strip(),
            evidence=[str(e) for e in (args.get("evidence") or [])[:6]],
            source_conv_id=ctx.get("conv_id"),
        )
    except ValueError as e:
        raise ToolError(str(e))
    db.add_card(
        f"📚 Skill proposal: {prop['name']}",
        f"{prop['reason']}\nReview, verify, or accept it on the Skills tab.",
        None,
        ctx.get("conv_id"),
    )
    return f"Queued skill proposal '{prop['name']}' (#{prop['id']}) for user review on the Skills tab."


def _run_python(args: dict, ctx: dict) -> str:
    workspace = ctx["workspace"]
    timeout = float(args.get("timeout", 60))
    try:
        proc = subprocess.run(
            [sys.executable, "-c", args["code"]],
            cwd=workspace,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        raise ToolError(f"python timed out after {timeout}s")
    out = (proc.stdout or "") + (("\n--- stderr ---\n" + proc.stderr) if proc.stderr else "")
    return f"exit code {proc.returncode}\n{_truncate(out.strip()) or '(no output)'}"


def _claude_code(args: dict, ctx: dict) -> str:
    claude_bin = shutil.which("claude")
    if not claude_bin:
        raise ToolError("Claude Code CLI (`claude`) is not installed.")
    prompt = (args.get("prompt") or "").strip()
    if not prompt:
        raise ToolError("prompt is required.")
    workspace = ctx["workspace"]
    max_turns = max(1, min(20, int(args.get("max_turns", 8))))
    timeout = float(args.get("timeout", 180))
    try:
        proc = subprocess.run(
            [claude_bin, "-p", prompt, "--max-turns", str(max_turns)],
            cwd=workspace,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        raise ToolError(f"Claude Code timed out after {timeout}s")
    out = ((proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")).strip()
    if "Not logged in" in out:
        raise ToolError("Claude Code CLI is not logged in. Run `claude auth login` in a terminal first.")
    return f"exit code {proc.returncode}\n{_truncate(out or '(no output)')}"


# --------------------------------------------------------------------------
# web & GitHub tools (with Rhodes.Core smart GitHub reader + curl fallback)
# --------------------------------------------------------------------------

def _strip_html(html_text: str) -> str:
    html_text = re.sub(
        r"<(script|style|noscript)[^>]*>.*?</\1>",
        " ",
        html_text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    html_text = re.sub(r"<[^>]+>", " ", html_text)
    html_text = html.unescape(html_text)
    return re.sub(r"[ \t]+", " ", re.sub(r"\n\s*\n+", "\n\n", html_text)).strip()


def _curl_fallback(url: str) -> tuple[int, str]:
    curl_bin = shutil.which("curl")
    if not curl_bin:
        raise ToolError("HTTP fetch blocked and curl is not installed.")
    proc = subprocess.run(
        [
            curl_bin, "-sSL", "--max-time", "25",
            "-A", "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/130.0.0.0 Safari/537.36",
            url,
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if proc.returncode != 0:
        raise ToolError(f"curl failed (exit {proc.returncode}): {(proc.stderr or '')[:200]}")
    return 200, proc.stdout


def _web_fetch(args: dict, ctx: dict) -> str:
    url = args["url"].strip()
    if not re.match(r"^https?://", url):
        raise ToolError("only http(s) URLs are supported")
    max_chars = int(args.get("max_chars", MAX_OUTPUT))

    # Smart GitHub API extraction (Rhodes.Core WebReader pattern)
    accounts: AccountStore | None = ctx.get("accounts")
    if accounts is not None:
        try:
            gh_text = accounts.read_github_url_sync(url)
            if gh_text is not None:
                return _truncate(gh_text, max_chars)
        except ValueError as e:
            raise ToolError(str(e))

    headers = {
        "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/130.0.0.0 Safari/537.36",
        "Accept": "text/html,application/xhtml+xml,text/plain,application/json;q=0.9,*/*;q=0.7",
    }
    try:
        r = httpx.get(url, follow_redirects=True, timeout=25, headers=headers)
        if r.status_code in (403, 429, 503):
            status, body = _curl_fallback(url)
            if body.lstrip().startswith("<"):
                body = _strip_html(body)
            return _truncate(f"HTTP {status} {url} (via curl)\n\n{body}", max_chars)
        ct = r.headers.get("content-type", "")
        if any(k in ct for k in ("text", "json", "xml", "html", "javascript")):
            body = _strip_html(r.text) if "html" in ct else r.text
        else:
            body = f"[binary content: {ct or 'unknown'}, {len(r.content)} bytes]"
        return _truncate(f"HTTP {r.status_code} {url}\n\n{body}", max_chars)
    except httpx.HTTPError:
        status, body = _curl_fallback(url)
        if body.lstrip().startswith("<"):
            body = _strip_html(body)
        return _truncate(f"HTTP {status} {url} (via curl)\n\n{body}", max_chars)


def _web_search(args: dict, ctx: dict) -> str:
    query = args["query"]
    try:
        r = httpx.get(
            "https://html.duckduckgo.com/html/",
            params={"q": query},
            timeout=20,
            headers={"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) Kitsune/0.2"},
        )
    except httpx.HTTPError as e:
        raise ToolError(f"search failed: {e}")
    results = re.findall(
        r'<a rel="nofollow" class="result__a" href="([^"]+)">(.*?)</a>', r.text
    )
    snippets = re.findall(r'class="result__snippet"[^>]*>(.*?)</a>', r.text, re.DOTALL)
    if not results:
        return "No results found."
    lines = []
    for i, (href, title) in enumerate(results[:8]):
        title = html.unescape(re.sub(r"<[^>]+>", "", title).strip())
        snippet = html.unescape(re.sub(r"<[^>]+>", "", snippets[i]).strip()) if i < len(snippets) else ""
        m = re.search(r"uddg=([^&]+)", href)
        if m:
            href = urllib.parse.unquote(m.group(1))
        lines.append(f"{i + 1}. {title}\n   {href}\n   {snippet}")
    return _truncate("\n".join(lines))


def _github_repos(args: dict, ctx: dict) -> str:
    accounts: AccountStore = ctx["accounts"]
    query = args.get("query", "")
    limit = int(args.get("limit", 20))
    try:
        repos = asyncio.run(accounts.list_github_repos(query=query, limit=limit))
    except ValueError as e:
        raise ToolError(str(e))
    if not repos:
        return "No repositories matched."
    lines = []
    for r in repos:
        vis = "private" if r["private"] else "public"
        lang = r["language"] or "—"
        desc = f" — {r['description'][:100]}" if r["description"] else ""
        lines.append(f"- {r['full_name']} ({vis}, {lang}, ★{r['stars']}){desc}")
    return "\n".join(lines)


def _github_repo_info(args: dict, ctx: dict) -> str:
    accounts: AccountStore = ctx["accounts"]
    repo = (args.get("repo") or "").strip()
    path = (args.get("path") or "").strip().lstrip("/")
    ref = (args.get("ref") or "").strip()
    if repo.startswith("https://github.com/"):
        url = repo
    elif "/" in repo:
        if path:
            kind = "blob" if "." in path.split("/")[-1] else "tree"
            url = f"https://github.com/{repo}/{kind}/{ref or 'HEAD'}/{path}"
        else:
            url = f"https://github.com/{repo}"
    else:
        raise ToolError("Provide repo as 'owner/repo' or a full https://github.com/... URL.")
    try:
        res = accounts.read_github_url_sync(url)
    except ValueError as e:
        raise ToolError(str(e))
    return res or "Could not parse GitHub URL."


def _github_issues(args: dict, ctx: dict) -> str:
    accounts: AccountStore = ctx["accounts"]
    repo = args["repo"].strip()
    state = args.get("state", "open")
    limit = int(args.get("limit", 15))
    try:
        items = asyncio.run(accounts.list_github_issues(repo, state=state, limit=limit))
    except ValueError as e:
        raise ToolError(str(e))
    if not items:
        return f"No {state} issues/PRs found in {repo}."
    lines = []
    for it in items:
        kind = "PR" if it["is_pr"] else "Issue"
        lbls = f" [{', '.join(it['labels'])}]" if it["labels"] else ""
        lines.append(f"#{it['number']} ({kind}, {it['state']}) {it['title']}{lbls} — by @{it['user']}")
    return "\n".join(lines)


def _github_create_issue(args: dict, ctx: dict) -> str:
    accounts: AccountStore = ctx["accounts"]
    try:
        res = asyncio.run(
            accounts.create_github_issue(
                args["repo"], args["title"], args.get("body", ""), args.get("labels")
            )
        )
    except ValueError as e:
        raise ToolError(str(e))
    return f"Created issue #{res['number']}: {res['title']}\n{res['html_url']}"


def _clone_repo(args: dict, ctx: dict) -> str:
    accounts: AccountStore = ctx["accounts"]
    workspace = ctx["workspace"]
    try:
        res = accounts.clone_repo_sync(args["repo"], workspace, args.get("folder", ""))
    except ValueError as e:
        raise ToolError(str(e))
    return f"Cloned into workspace folder '{res['folder']}' ({res['url']})."


def _send_webhook(args: dict, ctx: dict) -> str:
    accounts: AccountStore = ctx["accounts"]
    try:
        return asyncio.run(accounts.send_webhook(args["provider"], args["message"]))
    except ValueError as e:
        raise ToolError(str(e))


# --------------------------------------------------------------------------
# memory, chats, skills, cards & todos
# --------------------------------------------------------------------------

def _save_memory(args: dict, ctx: dict) -> str:
    mem: MemoryStore = ctx["memory"]
    mid = mem.save(args["text"], args.get("kind", "fact"))
    if mid is None:
        return "Memory already exists (or empty) — nothing saved."
    return f"Saved memory #{mid}."


def _search_memory(args: dict, ctx: dict) -> str:
    mem: MemoryStore = ctx["memory"]
    limit = int(args.get("limit", 8))
    rows = mem.rank(args["query"], limit=limit, bump=False)
    if not rows:
        return "No matching memories."
    return "\n".join(f"[#{r['id']}|{r['kind']}] {r['text']}" for r in rows)


def _update_memory(args: dict, ctx: dict) -> str:
    mem: MemoryStore = ctx["memory"]
    ok = mem.update(int(args["id"]), args["text"], args.get("kind"))
    if not ok:
        raise ToolError(f"Memory #{args['id']} not found or empty text.")
    return f"Updated memory #{args['id']} (undo available)."


def _forget_memory(args: dict, ctx: dict) -> str:
    mem: MemoryStore = ctx["memory"]
    ok = mem.delete(int(args["id"]))
    if not ok:
        raise ToolError(f"Memory #{args['id']} not found.")
    return f"Forgot memory #{args['id']} (undo available)."


def _search_chats(args: dict, ctx: dict) -> str:
    db: DB = ctx["db"]
    rows = db.search_messages(args["query"], limit=int(args.get("limit", 10)), exclude_conv=ctx.get("conv_id"))
    if not rows:
        return "No matching past chat messages found."
    lines = []
    for r in rows:
        snippet = (r["content"] or "").replace("\n", " ")[:180]
        lines.append(f"[conv #{r['conv_id']} '{r['conv_title']}'] ({r['role']}): {snippet}")
    return "\n".join(lines)


def _read_chat(args: dict, ctx: dict) -> str:
    db: DB = ctx["db"]
    cid = int(args["conversation_id"])
    conv = db.get_conversation(cid)
    if not conv:
        raise ToolError(f"Conversation #{cid} not found.")
    msgs = db.messages(cid)[-30:]
    lines = [f"Conversation #{cid}: {conv['title']}"]
    for m in msgs:
        if (m["content"] or "").strip():
            lines.append(f"[{m['role']}] {m['content'][:800]}")
    return "\n".join(lines)


def _skill_view(args: dict, ctx: dict) -> str:
    skills: SkillStore = ctx["skills"]
    name = (args.get("name") or "").strip()
    if not name:
        items = skills.list()
        if not items:
            return "No skills saved yet."
        return "\n".join(f"- {s['name']}: {s['description']}" for s in items)
    support = (args.get("file_path") or "").strip()
    if support:
        text = skills.read_support(name, support)
        if text is None:
            raise ToolError(f"Support file '{support}' not found in skill '{name}'.")
        return text
    data = skills.read(name, record_view=True)
    if not data:
        raise ToolError(f"Skill '{name}' not found.")
    sf_note = ("\n\nSupport files: " + ", ".join(data["support_files"])) if data["support_files"] else ""
    return f"# Skill: {data['name']}\n_{data['description']}_\n\n{data['content']}{sf_note}"


def _skill_manage(args: dict, ctx: dict) -> str:
    skills: SkillStore = ctx["skills"]
    action = args["action"]
    name = args["name"]
    try:
        if action == "save":
            skills.save(name, args["description"], args["content"])
            return f"Saved skill '{name}'."
        if action == "save_support":
            rel = skills.save_support(name, args["file_path"], args["content"])
            return f"Saved support file '{rel}' for skill '{name}'."
        if action == "archive":
            ok = skills.archive(name)
            return f"Archived skill '{name}'." if ok else f"Skill '{name}' not found."
    except ValueError as e:
        raise ToolError(str(e))
    raise ToolError(f"Unknown skill_manage action: {action}")


def _search_knowledge(args: dict, ctx: dict) -> str:
    kb: KnowledgeIndex = ctx["knowledge"]
    query = (args.get("query") or "").strip()
    if not query:
        raise ToolError("query is required.")
    collection = (args.get("collection") or "").strip() or None
    limit = int(args.get("limit", 10))
    hits = kb.search(query, collection=collection, limit=limit)
    if not hits:
        return "No matching knowledge chunks found."
    lines = []
    for h in hits:
        lines.append(
            f"- {h['path']} (lines {h['start_line']}-{h['end_line']}, collection={h['collection']}, "
            f"section='{h['title']}', score={h['score']}):\n  {h['snippet']}"
        )
    return "\n".join(lines)


def _read_knowledge(args: dict, ctx: dict) -> str:
    kb: KnowledgeIndex = ctx["knowledge"]
    path = (args.get("path") or "").strip()
    start_line = int(args.get("start_line", 1))
    end_line = int(args.get("end_line", start_line + 119))
    res = kb.read_lines(path, start_line=start_line, end_line=end_line)
    if not res:
        raise ToolError(f"Indexed knowledge document not found: {path}")
    return (
        f"{res['path']} [lines {res['start_line']}-{res['end_line']} of {res['total_lines']}]\n"
        f"{res['text']}"
    )


def _list_knowledge(args: dict, ctx: dict) -> str:
    kb: KnowledgeIndex = ctx["knowledge"]
    collection = (args.get("collection") or "").strip() or None
    files = kb.list_files(collection=collection)
    if not files:
        return "Knowledge library is empty."
    lines = [
        f"- {f['relative_path']} (collection={f['collection']}, {f['chunk_count']} chunks, {f['size_bytes']} bytes)"
        for f in files[:200]
    ]
    return "\n".join(lines)


def _leave_card(args: dict, ctx: dict) -> str:
    db: DB = ctx["db"]
    title = (args.get("title") or "").strip()
    body = (args.get("body") or "").strip()
    if not title:
        raise ToolError("title is required.")
    cid = db.add_card(title, body, None, ctx.get("conv_id"))
    return f"Left journal card #{cid}: {title}"


def _ping_user(args: dict, ctx: dict) -> str:
    title = (args.get("title") or "🦊 Kitsune").strip()
    message = (args.get("message") or "").strip()
    urgency = (args.get("urgency") or "normal").strip().lower()
    if not message:
        raise ToolError("message is required.")
    notifier = ctx.get("ping_notifier")
    if callable(notifier):
        res = notifier(title, message, conv_id=ctx.get("conv_id"), urgency=urgency)
    else:
        res = dispatch_desktop_ping(title, message, urgency=urgency, play_sound=True)
    if res and res.get("delivered"):
        return f"Sent desktop ping notification: '{title}' (actions enabled on {res.get('display')})."
    # Fallback to card if no desktop session is reachable
    cid = ctx["db"].add_card(title, message, None, ctx.get("conv_id"))
    return f"No live desktop session reachable; saved card #{cid} instead."


def _todo(args: dict, ctx: dict) -> str:
    db: DB = ctx["db"]
    conv_id = ctx["conv_id"]
    action = args.get("action", "list")
    if action == "list":
        todos = db.list_todos(conv_id)
        if not todos:
            return "Todo list is empty."
        return "\n".join(f"{'[x]' if t['done'] else '[ ]'} #{t['id']} {t['text']}" for t in todos)
    if action == "add":
        text = args.get("text", "").strip()
        if not text:
            raise ToolError("add requires 'text'")
        tid = db.add_todo(conv_id, text)
        return f"Added todo #{tid}: {text}"
    if action == "done":
        db.done_todo(int(args["id"]), True)
        return f"Marked todo #{args['id']} done."
    if action == "remove":
        db.remove_todo(int(args["id"]))
        return f"Removed todo #{args['id']}."
    if action == "clear":
        db.clear_todos(conv_id)
        return "Cleared all todos."
    raise ToolError(f"unknown todo action: {action}")


# --------------------------------------------------------------------------
# interactive headless browser (CDP Chromium: open, scroll, click, type, read)
# --------------------------------------------------------------------------

def _get_browser(ctx: dict) -> BrowserManager:
    bm = ctx.get("browser")
    if bm is None:
        raise ToolError("Browser manager is not initialized.")
    return bm


def _browser_open(args: dict, ctx: dict) -> str:
    bm = _get_browser(ctx)
    url = (args.get("url") or "").strip()
    wait_ms = max(0, min(5000, int(args.get("wait_ms", 1200))))
    screenshot = bool(args.get("screenshot", True))
    try:
        return bm.open_url(
            int(ctx.get("conv_id") or 0),
            url,
            wait_ms=wait_ms,
            screenshot=screenshot,
            pending_images=ctx.get("pending_images"),
        )
    except BrowserError as e:
        raise ToolError(str(e))


def _browser_scroll(args: dict, ctx: dict) -> str:
    bm = _get_browser(ctx)
    direction = (args.get("direction") or "down").strip().lower()
    amount = float(args.get("amount", 0.85))
    selector = (args.get("selector") or "").strip()
    wait_ms = max(100, min(5000, int(args.get("wait_ms", 900))))
    screenshot = bool(args.get("screenshot", True))
    try:
        return bm.scroll(
            int(ctx.get("conv_id") or 0),
            direction=direction,
            amount=amount,
            selector=selector,
            wait_ms=wait_ms,
            screenshot=screenshot,
            pending_images=ctx.get("pending_images"),
        )
    except BrowserError as e:
        raise ToolError(str(e))


def _browser_click(args: dict, ctx: dict) -> str:
    bm = _get_browser(ctx)
    selector = (args.get("selector") or "").strip()
    text = (args.get("text") or "").strip()
    wait_ms = max(100, min(5000, int(args.get("wait_ms", 1000))))
    screenshot = bool(args.get("screenshot", True))
    try:
        return bm.click(
            int(ctx.get("conv_id") or 0),
            selector=selector,
            text=text,
            wait_ms=wait_ms,
            screenshot=screenshot,
            pending_images=ctx.get("pending_images"),
        )
    except BrowserError as e:
        raise ToolError(str(e))


def _browser_type(args: dict, ctx: dict) -> str:
    bm = _get_browser(ctx)
    selector = (args.get("selector") or "").strip()
    text = str(args.get("text") or "")
    submit = bool(args.get("submit", False))
    clear = bool(args.get("clear", True))
    wait_ms = max(100, min(5000, int(args.get("wait_ms", 700))))
    screenshot = bool(args.get("screenshot", False))
    try:
        return bm.type_text(
            int(ctx.get("conv_id") or 0),
            selector,
            text,
            submit=submit,
            clear=clear,
            wait_ms=wait_ms,
            screenshot=screenshot,
            pending_images=ctx.get("pending_images"),
        )
    except BrowserError as e:
        raise ToolError(str(e))


def _browser_read(args: dict, ctx: dict) -> str:
    bm = _get_browser(ctx)
    full_page = bool(args.get("full_page", False))
    max_chars = max(500, min(40000, int(args.get("max_chars", 14000))))
    try:
        return bm.read_page(int(ctx.get("conv_id") or 0), full_page=full_page, max_chars=max_chars)
    except BrowserError as e:
        raise ToolError(str(e))


def _browser_screenshot(args: dict, ctx: dict) -> str:
    bm = _get_browser(ctx)
    full_page = bool(args.get("full_page", False))
    try:
        return bm.screenshot(
            int(ctx.get("conv_id") or 0),
            full_page=full_page,
            pending_images=ctx.get("pending_images"),
        )
    except BrowserError as e:
        raise ToolError(str(e))


def _browser_close(args: dict, ctx: dict) -> str:
    bm = _get_browser(ctx)
    closed = bm.close_tab(int(ctx.get("conv_id") or 0))
    return "Closed browser tab." if closed else "No active browser tab for this conversation."


# --------------------------------------------------------------------------
# Waterfox Bridge tools (direct DOM control in user's Waterfox — zero mouse/keyboard hijack)
# --------------------------------------------------------------------------

def _get_waterfox(ctx: dict) -> WaterfoxBridge:
    wf = ctx.get("waterfox")
    if wf is None:
        raise ToolError("Waterfox bridge is not initialized.")
    return wf


def _waterfox_tabs(args: dict, ctx: dict) -> str:
    wf = _get_waterfox(ctx)
    try:
        res = wf.call_sync("list_tabs", {})
    except WaterfoxError as e:
        raise ToolError(str(e))
    tabs = res.get("tabs") or []
    if not tabs:
        return "No open Waterfox tabs."
    lines = ["Open Waterfox tabs:"]
    for t in tabs:
        flags = []
        if t.get("ai_tab"):
            flags.append("AI-TAB")
        if t.get("active"):
            flags.append("ACTIVE")
        if t.get("audible"):
            flags.append("AUDIO")
        if t.get("pinned"):
            flags.append("PINNED")
        fstr = f" [{', '.join(flags)}]" if flags else ""
        lines.append(f"- tab_id={t['id']}{fstr}: {t.get('title', '')} — {t.get('url', '')}")
    return "\n".join(lines)


def _waterfox_read(args: dict, ctx: dict) -> str:
    wf = _get_waterfox(ctx)
    try:
        res = wf.call_sync(
            "read",
            {
                "tab_id": args.get("tab_id"),
                "full_page": bool(args.get("full_page", False)),
                "max_chars": max(500, min(40000, int(args.get("max_chars", 14000)))),
                "screenshot": bool(args.get("screenshot", False)),
            },
        )
    except WaterfoxError as e:
        raise ToolError(str(e))
    cap = wf._save_screenshot(res.get("screenshot"), ctx.get("pending_images"))
    return wf.format_snapshot(
        res.get("snapshot"),
        header="Read Waterfox tab directly via DOM (no mouse/keyboard used).",
        tab_id=res.get("tab_id"),
        cap=cap,
    )


def _waterfox_scroll(args: dict, ctx: dict) -> str:
    wf = _get_waterfox(ctx)
    direction = (args.get("direction") or "down").strip().lower()
    if direction not in ("down", "up", "top", "bottom", "page_down", "page_up", "left", "right"):
        raise ToolError("direction must be one of: down, up, top, bottom, page_down, page_up, left, right")
    try:
        res = wf.call_sync(
            "scroll",
            {
                "tab_id": args.get("tab_id"),
                "direction": direction,
                "amount": float(args.get("amount", 0.85)),
                "selector": (args.get("selector") or "").strip(),
                "wait_ms": max(100, min(5000, int(args.get("wait_ms", 800)))),
                "screenshot": bool(args.get("screenshot", False)),
            },
        )
    except WaterfoxError as e:
        raise ToolError(str(e))
    step = res.get("step") or {}
    snap = res.get("snapshot") or {}
    before_y = int(step.get("beforeY", 0))
    after_y = int(snap.get("scrollY", 0))
    grew_h = int(snap.get("scrollHeight", 0)) - int(step.get("beforeH", 0))
    note = f"Scrolled {direction} on {step.get('targetDesc', 'window')}: y {before_y}px -> {after_y}px (delta {after_y - before_y:+d}px)."
    if grew_h > 10:
        note += f" Dynamic content loaded (+{grew_h}px)."
    cap = wf._save_screenshot(res.get("screenshot"), ctx.get("pending_images"))
    return wf.format_snapshot(snap, tab_id=res.get("tab_id"), note=note, cap=cap)


def _waterfox_click(args: dict, ctx: dict) -> str:
    wf = _get_waterfox(ctx)
    selector = (args.get("selector") or "").strip()
    text = (args.get("text") or "").strip()
    if not selector and not text:
        raise ToolError("Provide either 'selector' or 'text' to click in Waterfox.")
    try:
        res = wf.call_sync(
            "click",
            {
                "tab_id": args.get("tab_id"),
                "selector": selector,
                "text": text,
                "wait_ms": max(100, min(5000, int(args.get("wait_ms", 900)))),
                "screenshot": bool(args.get("screenshot", False)),
            },
        )
    except WaterfoxError as e:
        raise ToolError(str(e))
    clicked = res.get("clicked") or {}
    notes: list[str] = []
    if res.get("navigated_same_tab"):
        notes.append("Navigated directly in the same tab (bypassed JS popunder hijackers).")
    if clicked.get("neutralized_overlays"):
        notes.append(f"Neutralized {clicked['neutralized_overlays']} transparent/ad overlay(s) covering the target.")
    blocked = res.get("blocked_popups") or []
    if blocked:
        notes.append(f"[ad-guard] Auto-closed {len(blocked)} hijacked ad/popup tab(s): {', '.join(blocked[:3])}")
    cap = wf._save_screenshot(res.get("screenshot"), ctx.get("pending_images"))
    return wf.format_snapshot(
        res.get("snapshot"),
        header=f"Clicked <{clicked.get('tag', 'element')}> {clicked.get('label', '')!r} in Waterfox (DOM click — mouse untouched).",
        tab_id=res.get("tab_id"),
        note=" ".join(notes),
        cap=cap,
    )


def _waterfox_select(args: dict, ctx: dict) -> str:
    wf = _get_waterfox(ctx)
    try:
        res = wf.call_sync(
            "select",
            {
                "tab_id": args.get("tab_id"),
                "selector": (args.get("selector") or "").strip(),
                "text": (args.get("text") or "").strip(),
                "value": args.get("value"),
                "option_text": args.get("option_text"),
                "checked": args.get("checked"),
                "highlight_text": (args.get("highlight_text") or "").strip(),
                "wait_ms": max(100, min(3000, int(args.get("wait_ms", 400)))),
                "screenshot": bool(args.get("screenshot", False)),
            },
        )
    except WaterfoxError as e:
        raise ToolError(str(e))
    sel = res.get("selection") or {}
    cap = wf._save_screenshot(res.get("screenshot"), ctx.get("pending_images"))
    return wf.format_snapshot(
        res.get("snapshot"),
        header=f"Selected in Waterfox ({sel.get('action', 'select')}): {json.dumps(sel, ensure_ascii=False)}",
        tab_id=res.get("tab_id"),
        cap=cap,
    )


def _waterfox_type(args: dict, ctx: dict) -> str:
    wf = _get_waterfox(ctx)
    selector = (args.get("selector") or "").strip()
    text = str(args.get("text") or "")
    try:
        res = wf.call_sync(
            "type",
            {
                "tab_id": args.get("tab_id"),
                "selector": selector,
                "text": text,
                "submit": bool(args.get("submit", False)),
                "clear": bool(args.get("clear", True)),
                "wait_ms": max(100, min(4000, int(args.get("wait_ms", 600)))),
                "screenshot": bool(args.get("screenshot", False)),
            },
        )
    except WaterfoxError as e:
        raise ToolError(str(e))
    cap = wf._save_screenshot(res.get("screenshot"), ctx.get("pending_images"))
    return wf.format_snapshot(
        res.get("snapshot"),
        header=f"Entered text into {selector or 'focused element'} in Waterfox (keyboard untouched).",
        tab_id=res.get("tab_id"),
        cap=cap,
    )


def _waterfox_open(args: dict, ctx: dict) -> str:
    wf = _get_waterfox(ctx)
    if args.get("tab_id") is not None and not (args.get("url") or "").strip():
        try:
            res = wf.call_sync("switch_tab", {"tab_id": int(args["tab_id"])})
        except WaterfoxError as e:
            raise ToolError(str(e))
        return f"Switched Waterfox to tab #{res['tab_id']}: {res.get('title', '')} — {res.get('url', '')}"
    url = (args.get("url") or "").strip()
    if not url:
        raise ToolError("Provide 'url' to open a new Waterfox tab or 'tab_id' to switch tabs.")
    try:
        res = wf.call_sync(
            "open_tab",
            {
                "url": url,
                "tab_id": args.get("tab_id"),
                "new_tab": bool(args.get("new_tab", False)),
                "active": bool(args.get("active", True)),
                "wait_ms": max(200, min(4000, int(args.get("wait_ms", 1200)))),
                "screenshot": bool(args.get("screenshot", False)),
            },
        )
    except WaterfoxError as e:
        raise ToolError(str(e))
    cap = wf._save_screenshot(res.get("screenshot"), ctx.get("pending_images"))
    verb = "Navigated existing browsing tab" if res.get("reused") else "Opened dedicated browsing tab"
    return wf.format_snapshot(
        res.get("snapshot"),
        header=f"{verb} #{res.get('tab_id')} to {res.get('url', url)}.",
        tab_id=res.get("tab_id"),
        cap=cap,
    )


def _waterfox_screenshot(args: dict, ctx: dict) -> str:
    wf = _get_waterfox(ctx)
    try:
        res = wf.call_sync("screenshot", {"tab_id": args.get("tab_id")})
    except WaterfoxError as e:
        raise ToolError(str(e))
    cap = wf._save_screenshot(res.get("screenshot"), ctx.get("pending_images"))
    if not cap:
        raise ToolError("Waterfox returned an empty screenshot.")
    return f"Captured Waterfox tab #{res.get('tab_id')} ({res.get('title', '')} — {res.get('url', '')}) -> {cap['filename']}."


def _enable_tools(args: dict, ctx: dict) -> str:
    """Unlock dormant tool groups dynamically for the current turn."""
    from .optimizer import TOOL_GROUPS

    raw = args.get("groups") or []
    if isinstance(raw, str):
        raw = [raw]
    valid = [str(g).strip().lower() for g in raw if str(g).strip().lower() in TOOL_GROUPS]
    if not valid:
        return f"No valid groups requested. Available groups: {', '.join(g for g in TOOL_GROUPS if g != 'core')}."
    unlocked = ctx.get("unlocked_groups")
    if isinstance(unlocked, set):
        unlocked.update(valid)
    names = [t for g in valid for t in TOOL_GROUPS[g]]
    return f"Enabled tool group(s) {', '.join(valid)}: {', '.join(names)}. You can call them now."


# --------------------------------------------------------------------------
# registry
# --------------------------------------------------------------------------

def _schema(name: str, description: str, parameters: dict, required: list[str] | None = None) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": parameters,
                "required": required or [],
            },
        },
    }


PATH_PARAM = {"type": "string", "description": "Path relative to the workspace, e.g. 'notes/todo.md'."}


def build_tools(
    db: DB,
    memory: MemoryStore,
    workspace: Path,
    skills: SkillStore | None = None,
    accounts: AccountStore | None = None,
    knowledge: KnowledgeIndex | None = None,
    browser: BrowserManager | None = None,
    waterfox: WaterfoxBridge | None = None,
    input_guard: KeyHoldGuard | None = None,
) -> dict[str, dict[str, Any]]:
    guard, workspace = _make_guard(workspace)
    skill_store = skills or SkillStore(workspace.parent / "skills")
    account_store = accounts or AccountStore(workspace.parent)
    knowledge_index = knowledge or KnowledgeIndex(workspace.parent / "knowledge.db", workspace.parent / "knowledge")
    captures_dir = workspace.parent / "captures"
    captures_dir.mkdir(parents=True, exist_ok=True)
    browser_mgr = browser or BrowserManager(captures_dir)
    waterfox_bridge = waterfox or WaterfoxBridge(captures_dir)
    key_guard = input_guard or KeyHoldGuard()

    tools: dict[str, dict[str, Any]] = {
        "list_files": {
            "schema": _schema(
                "list_files",
                "List files and directories under a workspace path.",
                {"path": {"type": "string", "description": "Directory relative to workspace, '.' for root."}},
            ),
            "risky": False,
            "run": _list_files,
        },
        "search_files": {
            "schema": _schema(
                "search_files",
                "Search text inside workspace files with a regex pattern.",
                {
                    "pattern": {"type": "string", "description": "Regex or substring to search for."},
                    "path": {"type": "string", "description": "Relative folder or file (default '.')."},
                },
                ["pattern"],
            ),
            "risky": False,
            "run": _search_files,
        },
        "read_file": {
            "schema": _schema(
                "read_file",
                "Read a text file from the workspace. Required before write_file/edit_file on existing files.",
                {
                    "path": PATH_PARAM,
                    "offset": {"type": "integer", "description": "First line (0-based)."},
                    "limit": {"type": "integer", "description": "Max lines to return."},
                },
                ["path"],
            ),
            "risky": False,
            "run": _read_file,
        },
        "write_file": {
            "schema": _schema(
                "write_file",
                "Create or overwrite a file in the workspace (auto syntax-checked). Existing files must be read first.",
                {"path": PATH_PARAM, "content": {"type": "string", "description": "Full file content."}},
                ["path", "content"],
            ),
            "risky": True,
            "run": _write_file,
        },
        "edit_file": {
            "schema": _schema(
                "edit_file",
                "Replace an exact unique snippet in a workspace file (auto syntax-checked). Must read_file first.",
                {
                    "path": PATH_PARAM,
                    "old_text": {"type": "string", "description": "Exact unique text to replace."},
                    "new_text": {"type": "string", "description": "Replacement text."},
                },
                ["path", "old_text", "new_text"],
            ),
            "risky": True,
            "run": _edit_file,
        },
        "delete_file": {
            "schema": _schema("delete_file", "Delete a file from the workspace.", {"path": PATH_PARAM}, ["path"]),
            "risky": True,
            "run": _delete_file,
        },
        "run_command": {
            "schema": _schema(
                "run_command",
                "Run a shell command with the workspace as working directory.",
                {
                    "command": {"type": "string", "description": "Shell command line."},
                    "timeout": {"type": "integer", "description": "Seconds before kill (default 120)."},
                },
                ["command"],
            ),
            "risky": True,
            "run": _run_command,
        },
        "run_python": {
            "schema": _schema(
                "run_python",
                "Run Python code with the workspace as working directory.",
                {
                    "code": {"type": "string", "description": "Python source to execute."},
                    "timeout": {"type": "integer", "description": "Seconds before kill (default 60)."},
                },
                ["code"],
            ),
            "risky": True,
            "run": _run_python,
        },
        "open_desktop": {
            "schema": _schema(
                "open_desktop",
                "Open a URL or local file in the user's live desktop session (xdg-open / kde-open).",
                {"target": {"type": "string", "description": "http(s) URL or local/workspace file path."}},
                ["target"],
            ),
            "risky": True,
            "run": _open_desktop,
        },
        "see_screen": {
            "schema": _schema(
                "see_screen",
                "Capture the user's live desktop screen natively (spectacle/Wayland/X11, no VNC) so you can inspect it visually.",
                {
                    "mode": {
                        "type": "string",
                        "enum": ["fullscreen", "current", "active_window"],
                        "description": "What to capture: 'fullscreen' (all monitors), 'current' (current monitor), or 'active_window'.",
                    },
                    "delay_ms": {"type": "integer", "description": "Optional delay in milliseconds before capture."},
                },
            ),
            "risky": True,
            "run": _see_screen,
        },
        "view_image": {
            "schema": _schema(
                "view_image",
                "Inspect an image file from the workspace or captures (with optional 0..1 fractional crop to zoom in on details).",
                {
                    "path": {"type": "string", "description": "Workspace-relative image path or capture filename."},
                    "crop_x": {"type": "number", "description": "Optional crop left fraction (0..1)."},
                    "crop_y": {"type": "number", "description": "Optional crop top fraction (0..1)."},
                    "crop_w": {"type": "number", "description": "Optional crop width fraction (0..1)."},
                    "crop_h": {"type": "number", "description": "Optional crop height fraction (0..1)."},
                },
                ["path"],
            ),
            "risky": False,
            "run": _view_image,
        },
        "read_video": {
            "schema": _schema(
                "read_video",
                "Inspect a video file in the workspace via ffprobe/ffmpeg: extracts evenly spread JPEG stills (and optional audio transcript) for visual inspection.",
                {
                    "path": {"type": "string", "description": "Workspace-relative video path (.mp4, .mkv, .webm, .mov, .avi, ...)."},
                    "start_s": {"type": "number", "description": "Optional start time in seconds (default 0)."},
                    "end_s": {"type": "number", "description": "Optional end time in seconds (default full duration)."},
                    "frames": {"type": "integer", "description": "How many stills to extract (1-12, default 6)."},
                    "transcribe": {"type": "boolean", "description": "Also transcribe audio if transcribe_command is configured."},
                },
                ["path"],
            ),
            "risky": False,
            "run": _read_video,
        },
        "propose_skill": {
            "schema": _schema(
                "propose_skill",
                "Propose a new or updated reusable skill for user review & verification on the Skills tab (does not overwrite without approval).",
                {
                    "name": {"type": "string", "description": "Lowercase hyphenated skill name (2-48 chars)."},
                    "description": {"type": "string", "description": "One-line trigger description ('Use when ...')."},
                    "content": {"type": "string", "description": "Concise markdown guide: when to use, steps, pitfalls."},
                    "action": {"type": "string", "enum": ["create", "update"]},
                    "reason": {"type": "string", "description": "Why this skill is worth learning."},
                    "evidence": {"type": "array", "items": {"type": "string"}, "description": "Tool outputs or user corrections backing the rules."},
                },
                ["name", "description", "content"],
            ),
            "risky": False,
            "run": _propose_skill,
        },
        "ask_user": {
            "schema": _schema(
                "ask_user",
                "Ask the user a structured question with optional clickable choices when a requirement is genuinely ambiguous.",
                {
                    "question": {"type": "string", "description": "Clear, concise question for the user."},
                    "options": {"type": "array", "items": {"type": "string"}, "description": "Optional 2-5 short clickable choices."},
                },
                ["question"],
            ),
            "risky": False,
            "run": lambda args, ctx: "ask_user handled interactively by ChatSession",
        },
        "web_fetch": {
            "schema": _schema(
                "web_fetch",
                "Fetch a URL (GitHub repos/files are parsed via GitHub API; HTML is cleaned).",
                {
                    "url": {"type": "string", "description": "http(s) URL."},
                    "max_chars": {"type": "integer", "description": "Max characters to return."},
                },
                ["url"],
            ),
            "risky": False,
            "run": _web_fetch,
        },
        "web_search": {
            "schema": _schema(
                "web_search",
                "Search the web (DuckDuckGo) and return top results.",
                {"query": {"type": "string", "description": "Search query."}},
                ["query"],
            ),
            "risky": False,
            "run": _web_search,
        },
        "github_repos": {
            "schema": _schema(
                "github_repos",
                "List repositories from the user's connected GitHub account.",
                {
                    "query": {"type": "string", "description": "Optional name/description filter."},
                    "limit": {"type": "integer", "description": "Max repos (default 20)."},
                },
            ),
            "risky": False,
            "run": _github_repos,
        },
        "github_repo_info": {
            "schema": _schema(
                "github_repo_info",
                "Inspect a GitHub repository file tree, README, or file contents via GitHub API.",
                {
                    "repo": {"type": "string", "description": "'owner/repo' or full GitHub URL."},
                    "path": {"type": "string", "description": "Optional file or folder path inside repo."},
                    "ref": {"type": "string", "description": "Optional branch or commit ref."},
                },
                ["repo"],
            ),
            "risky": False,
            "run": _github_repo_info,
        },
        "github_issues": {
            "schema": _schema(
                "github_issues",
                "List issues and pull requests in a GitHub repository.",
                {
                    "repo": {"type": "string", "description": "'owner/repo'."},
                    "state": {"type": "string", "enum": ["open", "closed", "all"]},
                    "limit": {"type": "integer", "description": "Max items (default 15)."},
                },
                ["repo"],
            ),
            "risky": False,
            "run": _github_issues,
        },
        "github_create_issue": {
            "schema": _schema(
                "github_create_issue",
                "Create a new GitHub issue on a repository (requires connected GitHub account).",
                {
                    "repo": {"type": "string", "description": "'owner/repo'."},
                    "title": {"type": "string", "description": "Issue title."},
                    "body": {"type": "string", "description": "Markdown issue body."},
                },
                ["repo", "title"],
            ),
            "risky": True,
            "run": _github_create_issue,
        },
        "clone_repo": {
            "schema": _schema(
                "clone_repo",
                "Clone a GitHub or Git repository into the workspace (uses connected GitHub auth automatically).",
                {
                    "repo": {"type": "string", "description": "'owner/repo' or https:// / git@ URL."},
                    "folder": {"type": "string", "description": "Optional target folder name inside workspace."},
                },
                ["repo"],
            ),
            "risky": True,
            "run": _clone_repo,
        },
        "send_webhook": {
            "schema": _schema(
                "send_webhook",
                "Send a message to a connected Discord or Slack webhook.",
                {
                    "provider": {"type": "string", "enum": ["discord", "slack"]},
                    "message": {"type": "string", "description": "Message text to send."},
                },
                ["provider", "message"],
            ),
            "risky": True,
            "run": _send_webhook,
        },
        "save_memory": {
            "schema": _schema(
                "save_memory",
                "Save a durable fact about the user or project to long-term memory.",
                {
                    "text": {"type": "string", "description": "The fact, one concise sentence."},
                    "kind": {"type": "string", "enum": ["fact", "pref"]},
                },
                ["text"],
            ),
            "risky": False,
            "run": _save_memory,
        },
        "search_memory": {
            "schema": _schema(
                "search_memory",
                "Search long-term memory for facts relevant to a query.",
                {
                    "query": {"type": "string", "description": "What to look for."},
                    "limit": {"type": "integer", "description": "Max results (default 8)."},
                },
                ["query"],
            ),
            "risky": False,
            "run": _search_memory,
        },
        "update_memory": {
            "schema": _schema(
                "update_memory",
                "Update an existing memory by ID (logged with Undo).",
                {
                    "id": {"type": "integer", "description": "Memory ID from search_memory."},
                    "text": {"type": "string", "description": "Updated fact text."},
                    "kind": {"type": "string", "enum": ["fact", "pref", "auto"]},
                },
                ["id", "text"],
            ),
            "risky": False,
            "run": _update_memory,
        },
        "forget_memory": {
            "schema": _schema(
                "forget_memory",
                "Delete an outdated or wrong memory by ID (logged with Undo).",
                {"id": {"type": "integer", "description": "Memory ID from search_memory."}},
                ["id"],
            ),
            "risky": False,
            "run": _forget_memory,
        },
        "search_chats": {
            "schema": _schema(
                "search_chats",
                "Search past conversations by keyword.",
                {
                    "query": {"type": "string", "description": "Keyword or phrase."},
                    "limit": {"type": "integer", "description": "Max matches (default 10)."},
                },
                ["query"],
            ),
            "risky": False,
            "run": _search_chats,
        },
        "read_chat": {
            "schema": _schema(
                "read_chat",
                "Read recent messages from a past conversation by ID.",
                {"conversation_id": {"type": "integer", "description": "Conversation ID from search_chats."}},
                ["conversation_id"],
            ),
            "risky": False,
            "run": _read_chat,
        },
        "skill_view": {
            "schema": _schema(
                "skill_view",
                "List skills or read a specific skill's SKILL.md or supporting file.",
                {
                    "name": {"type": "string", "description": "Skill name (omit to list all)."},
                    "file_path": {"type": "string", "description": "Optional support file e.g. 'references/guide.md'."},
                },
            ),
            "risky": False,
            "run": _skill_view,
        },
        "skill_manage": {
            "schema": _schema(
                "skill_manage",
                "Create, update, add support files to, or archive a reusable skill.",
                {
                    "action": {"type": "string", "enum": ["save", "save_support", "archive"]},
                    "name": {"type": "string", "description": "Lowercase hyphenated skill name."},
                    "description": {"type": "string", "description": "One-line trigger description (for save)."},
                    "content": {"type": "string", "description": "Markdown body (for save/save_support)."},
                    "file_path": {"type": "string", "description": "Relative path under references/, templates/, or scripts/."},
                },
                ["action", "name"],
            ),
            "risky": True,
            "run": _skill_manage,
        },
        "search_knowledge": {
            "schema": _schema(
                "search_knowledge",
                "Search the indexed reference knowledge library (docs, PDFs, notes, code) using FTS5 BM25.",
                {
                    "query": {"type": "string", "description": "Search keywords or identifier names."},
                    "collection": {"type": "string", "description": "Optional collection folder name."},
                    "limit": {"type": "integer", "description": "Max results (default 10)."},
                },
                ["query"],
            ),
            "risky": False,
            "run": _search_knowledge,
        },
        "read_knowledge": {
            "schema": _schema(
                "read_knowledge",
                "Read exact 1-based line range from an indexed knowledge document.",
                {
                    "path": {"type": "string", "description": "Relative path from search_knowledge/list_knowledge."},
                    "start_line": {"type": "integer", "description": "First line (1-based, default 1)."},
                    "end_line": {"type": "integer", "description": "Last line (inclusive)."},
                },
                ["path"],
            ),
            "risky": False,
            "run": _read_knowledge,
        },
        "list_knowledge": {
            "schema": _schema(
                "list_knowledge",
                "List indexed documents in the knowledge library (optionally filtered by collection).",
                {"collection": {"type": "string", "description": "Optional collection folder name."}},
            ),
            "risky": False,
            "run": _list_knowledge,
        },
        "leave_card": {
            "schema": _schema(
                "leave_card",
                "Leave a persistent notification/journal card for the user in Kitsune's feed.",
                {
                    "title": {"type": "string", "description": "Short headline."},
                    "body": {"type": "string", "description": "Details or summary."},
                },
                ["title"],
            ),
            "risky": False,
            "run": _leave_card,
        },
        "ping_user": {
            "schema": _schema(
                "ping_user",
                "Send an immediate interactive desktop ping notification to the user's computer (with sound and Open / Quick Reply actions).",
                {
                    "title": {"type": "string", "description": "Short notification headline."},
                    "message": {"type": "string", "description": "Concise message body (max 500 chars)."},
                    "urgency": {"type": "string", "enum": ["low", "normal", "critical"]},
                },
                ["title", "message"],
            ),
            "risky": False,
            "run": _ping_user,
        },
        "browser_open": {
            "schema": _schema(
                "browser_open",
                "Open a website in Kitsune's real headless Chromium browser (renders JavaScript, keeps session state, shows visible viewport text, scroll position, interactive buttons/links, and an optional viewport screenshot).",
                {
                    "url": {"type": "string", "description": "http:// or https:// URL to open."},
                    "wait_ms": {"type": "integer", "description": "Extra settle time in ms after load for JS rendering (default 1200)."},
                    "screenshot": {"type": "boolean", "description": "Attach a visual viewport screenshot so you can see the page (default true)."},
                },
                ["url"],
            ),
            "risky": False,
            "run": _browser_open,
        },
        "browser_scroll": {
            "schema": _schema(
                "browser_scroll",
                "Scroll the currently open website (or an inner scrollable container) up, down, to top, or to bottom. Supports infinite-scroll / lazy-loaded pages, reports exact scroll progress and newly loaded height, returns newly visible viewport text, and attaches a fresh screenshot.",
                {
                    "direction": {
                        "type": "string",
                        "enum": ["down", "up", "top", "bottom", "page_down", "page_up", "left", "right"],
                        "description": "Scroll direction (default 'down').",
                    },
                    "amount": {
                        "type": "number",
                        "description": "Viewport fraction if <= 5.0 (e.g. 0.85 = 85% of viewport, 2.0 = 2 screens) or exact pixels if > 5.0 (e.g. 600). Default 0.85.",
                    },
                    "selector": {
                        "type": "string",
                        "description": "Optional CSS selector for an inner scrollable panel/feed. If omitted, scrolls window or auto-detects the main scrollable container.",
                    },
                    "wait_ms": {"type": "integer", "description": "Ms to wait after scrolling for lazy/infinite-scroll content (default 900)."},
                    "screenshot": {"type": "boolean", "description": "Attach updated viewport screenshot (default true)."},
                },
            ),
            "risky": False,
            "run": _browser_scroll,
        },
        "browser_click": {
            "schema": _schema(
                "browser_click",
                "Click a button, link, tab, or 'Load more' element on the open website by CSS selector or visible label text.",
                {
                    "selector": {"type": "string", "description": "CSS selector (e.g. '#load-more', 'button.next')."},
                    "text": {"type": "string", "description": "Visible link/button text to match if selector is not provided."},
                    "wait_ms": {"type": "integer", "description": "Ms to wait after click (default 1000)."},
                    "screenshot": {"type": "boolean", "description": "Attach updated viewport screenshot (default true)."},
                },
            ),
            "risky": False,
            "run": _browser_click,
        },
        "browser_type": {
            "schema": _schema(
                "browser_type",
                "Type text into an input or textarea on the open website (and optionally press Enter to submit).",
                {
                    "selector": {"type": "string", "description": "CSS selector of the input/textarea."},
                    "text": {"type": "string", "description": "Text to enter."},
                    "submit": {"type": "boolean", "description": "Press Enter after typing (default false)."},
                    "clear": {"type": "boolean", "description": "Clear existing text before typing (default true)."},
                    "screenshot": {"type": "boolean", "description": "Attach updated viewport screenshot (default false)."},
                },
                ["selector", "text"],
            ),
            "risky": False,
            "run": _browser_type,
        },
        "browser_read": {
            "schema": _schema(
                "browser_read",
                "Read the current visible viewport text (or full rendered page text) and scroll telemetry without taking a screenshot.",
                {
                    "full_page": {"type": "boolean", "description": "Read full rendered page text instead of just current viewport (default false)."},
                    "max_chars": {"type": "integer", "description": "Max characters to return when full_page=true (default 14000)."},
                },
            ),
            "risky": False,
            "run": _browser_read,
        },
        "browser_screenshot": {
            "schema": _schema(
                "browser_screenshot",
                "Capture a viewport or full-page screenshot of the currently open website so you can inspect it visually.",
                {
                    "full_page": {"type": "boolean", "description": "Capture beyond viewport up to 4800px tall (default false)."},
                },
            ),
            "risky": False,
            "run": _browser_screenshot,
        },
        "browser_close": {
            "schema": _schema(
                "browser_close",
                "Close this conversation's headless browser tab when finished browsing.",
                {},
            ),
            "risky": False,
            "run": _browser_close,
        },
        "waterfox_tabs": {
            "schema": _schema(
                "waterfox_tabs",
                "List all open tabs in the user's real Waterfox browser (with tab_id, title, URL, active/audible state). Zero mouse/keyboard interaction.",
                {},
            ),
            "risky": False,
            "run": _waterfox_tabs,
        },
        "waterfox_read": {
            "schema": _schema(
                "waterfox_read",
                "Read visible text (or full page text), scroll telemetry, and selectable/clickable DOM elements from a tab in the user's Waterfox browser without touching mouse or keyboard.",
                {
                    "tab_id": {"type": "integer", "description": "Optional Waterfox tab_id from waterfox_tabs (defaults to active tab)."},
                    "full_page": {"type": "boolean", "description": "Return full page text instead of current viewport (default false)."},
                    "screenshot": {"type": "boolean", "description": "Also attach a visual screenshot of the tab (default false)."},
                },
            ),
            "risky": False,
            "run": _waterfox_read,
        },
        "waterfox_scroll": {
            "schema": _schema(
                "waterfox_scroll",
                "Scroll a tab in the user's Waterfox browser directly via the DOM without steering the mouse or pressing keys.",
                {
                    "direction": {
                        "type": "string",
                        "enum": ["down", "up", "top", "bottom", "page_down", "page_up", "left", "right"],
                        "description": "Scroll direction (default 'down').",
                    },
                    "amount": {"type": "number", "description": "Viewport fraction (<= 5.0) or pixels (> 5.0). Default 0.85."},
                    "selector": {"type": "string", "description": "Optional CSS selector for an inner scrollable container."},
                    "tab_id": {"type": "integer", "description": "Optional Waterfox tab_id (defaults to active tab)."},
                    "wait_ms": {"type": "integer", "description": "Wait ms for lazy-loaded content (default 800)."},
                    "screenshot": {"type": "boolean", "description": "Attach updated screenshot (default false)."},
                },
            ),
            "risky": False,
            "run": _waterfox_scroll,
        },
        "waterfox_click": {
            "schema": _schema(
                "waterfox_click",
                "Click a button, link, tab, or control directly inside the user's Waterfox DOM by CSS selector or visible text — without moving the user's mouse.",
                {
                    "selector": {"type": "string", "description": "CSS selector from waterfox_read."},
                    "text": {"type": "string", "description": "Visible text of the button/link if selector is not given."},
                    "tab_id": {"type": "integer", "description": "Optional Waterfox tab_id (defaults to active tab)."},
                    "wait_ms": {"type": "integer", "description": "Wait ms after click (default 900)."},
                    "screenshot": {"type": "boolean", "description": "Attach updated screenshot (default false)."},
                },
            ),
            "risky": False,
            "run": _waterfox_click,
        },
        "waterfox_select": {
            "schema": _schema(
                "waterfox_select",
                "Select a dropdown <option>, check/uncheck a checkbox or radio button, select an ARIA tab/option, or highlight text directly inside Waterfox without touching the user's mouse or keyboard.",
                {
                    "selector": {"type": "string", "description": "CSS selector of the <select>, checkbox, radio, or selectable element."},
                    "text": {"type": "string", "description": "Visible label text to locate element if selector is omitted."},
                    "value": {"type": "string", "description": "Option value attribute for <select>."},
                    "option_text": {"type": "string", "description": "Visible option text to choose in a <select> dropdown."},
                    "checked": {"type": "boolean", "description": "Desired checked state for checkbox/radio (default true)."},
                    "highlight_text": {"type": "string", "description": "Select/highlight this visible text string on the page via DOM Selection API."},
                    "tab_id": {"type": "integer", "description": "Optional Waterfox tab_id (defaults to active tab)."},
                    "screenshot": {"type": "boolean", "description": "Attach updated screenshot (default false)."},
                },
            ),
            "risky": False,
            "run": _waterfox_select,
        },
        "waterfox_type": {
            "schema": _schema(
                "waterfox_type",
                "Fill an input, search box, textarea, or contenteditable field inside Waterfox directly via DOM events — without sending real keyboard presses.",
                {
                    "selector": {"type": "string", "description": "CSS selector of the input/textarea."},
                    "text": {"type": "string", "description": "Text to enter."},
                    "submit": {"type": "boolean", "description": "Submit the form / dispatch Enter event after typing (default false)."},
                    "clear": {"type": "boolean", "description": "Clear existing value first (default true)."},
                    "tab_id": {"type": "integer", "description": "Optional Waterfox tab_id (defaults to active tab)."},
                    "screenshot": {"type": "boolean", "description": "Attach updated screenshot (default false)."},
                },
                ["selector", "text"],
            ),
            "risky": False,
            "run": _waterfox_type,
        },
        "waterfox_open": {
            "schema": _schema(
                "waterfox_open",
                "Navigate to a URL in Kitsune's single dedicated Waterfox browsing tab (opens one new tab the first time, then REUSES that same tab for subsequent URLs so it doesn't spam new tabs). Or pass tab_id without url to switch to an existing tab.",
                {
                    "url": {"type": "string", "description": "http(s) URL to open/navigate to."},
                    "tab_id": {"type": "integer", "description": "Optional existing Waterfox tab_id to navigate in place or focus."},
                    "new_tab": {"type": "boolean", "description": "Force opening another brand-new tab instead of reusing your browsing tab (default false — leave false unless the user asks for an extra tab)."},
                    "active": {"type": "boolean", "description": "Focus the tab (default true)."},
                    "screenshot": {"type": "boolean", "description": "Attach screenshot after open (default false)."},
                },
            ),
            "risky": False,
            "run": _waterfox_open,
        },
        "waterfox_screenshot": {
            "schema": _schema(
                "waterfox_screenshot",
                "Capture a screenshot of a Waterfox tab directly from the browser and attach it for visual inspection.",
                {
                    "tab_id": {"type": "integer", "description": "Optional Waterfox tab_id (defaults to active tab)."},
                },
            ),
            "risky": False,
            "run": _waterfox_screenshot,
        },
        "todo": {
            "schema": _schema(
                "todo",
                "Manage the conversation's todo list (survives context compaction).",
                {
                    "action": {"type": "string", "enum": ["list", "add", "done", "remove", "clear"]},
                    "text": {"type": "string", "description": "Todo text (for add)."},
                    "id": {"type": "integer", "description": "Todo id (for done/remove)."},
                },
                ["action"],
            ),
            "risky": False,
            "run": _todo,
        },
        "claude_code": {
            "schema": _schema(
                "claude_code",
                "Delegate a coding task in the workspace to Claude Code CLI (requires `claude auth login`).",
                {
                    "prompt": {"type": "string", "description": "Detailed coding instruction."},
                    "max_turns": {"type": "integer", "description": "Max turns (default 8)."},
                },
                ["prompt"],
            ),
            "risky": True,
            "run": _claude_code,
        },
        "enable_tools": {
            "schema": _schema(
                "enable_tools",
                "Unlock additional dormant tool groups for this turn when needed.",
                {
                    "groups": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Group names to enable (e.g. ['files'], ['waterfox'], ['media']).",
                    },
                },
                ["groups"],
            ),
            "risky": False,
            "run": _enable_tools,
        },
    }
    for t in tools.values():
        t["run"] = _bind(
            t["run"], guard, workspace, db, memory, skill_store,
            account_store, knowledge_index, captures_dir, browser_mgr,
            waterfox_bridge, key_guard,
        )
    return tools


def _bind(run, guard, workspace, db, memory, skills, accounts, knowledge, captures_dir, browser, waterfox, input_guard):
    def wrapper(args: dict, ctx: dict) -> str:
        # Preserve mutable per-conversation dicts (`ledger`, `seen_notes`, `pending_images`) on ctx!
        merged = dict(ctx)
        merged.setdefault("guard", guard)
        merged.setdefault("workspace", workspace)
        merged.setdefault("db", db)
        merged.setdefault("memory", memory)
        merged.setdefault("skills", skills)
        merged.setdefault("accounts", accounts)
        merged.setdefault("knowledge", knowledge)
        merged.setdefault("captures_dir", captures_dir)
        merged.setdefault("browser", browser)
        merged.setdefault("waterfox", waterfox)
        merged.setdefault("input_guard", input_guard)
        return run(args, merged)

    return wrapper


def tool_schemas(tools: dict) -> list[dict]:
    return [t["schema"] for t in tools.values()]


def is_risky(tools: dict, name: str) -> bool:
    tool = tools.get(name)
    return bool(tool and tool.get("risky", False))


def run_tool(tools: dict, name: str, args: dict, ctx: dict) -> str:
    tool = tools.get(name)
    if tool is None:
        return f"Error: unknown tool '{name}'."
    try:
        result = tool["run"](args or {}, ctx)
        return _truncate(result if isinstance(result, str) else json.dumps(result, ensure_ascii=False))
    except ToolError as e:
        return f"Error: {e}"
    except Exception as e:  # noqa: BLE001
        return f"Error: {type(e).__name__}: {e}"
