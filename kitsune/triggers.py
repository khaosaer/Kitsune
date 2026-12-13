"""Triggers: Rhodes.Core-style event & interval checks that wake Kitsune or post cards.

Supported modes:
- command:    shell command in workspace; fires on output or non-zero exit
- agent:      scheduled autonomous agent prompt
- git_remote: watches a git repo/branch via `git ls-remote` (uses connected GitHub token)
- http:       watches a URL for downtime (edge-triggered) or content change (SHA-256 cursor)
- log_watch:  tails a local file from saved byte offset (handles rotation) for regex matches
- once:       one-shot reminder at local `YYYY-MM-DD HH:MM`
- script:     drop a `.sh` or `.py` script into `data/trigger-scripts/` printing JSON on its last line
- webhook:    event-driven trigger woken immediately via `POST /api/triggers/webhook/{name}`

Actions on fire:
- card (default): post a journal card directly (zero LLM calls)
- wake:           wake Kitsune autonomously with the trigger's finding + optional wake_prompt
- log:            record status silently on the Triggers page

Also detects laptop suspend/sleep gaps (> 3 min between loop ticks) and immediately
runs catch-up checks for triggers with `check_on_wake=1` (Rhodes.Core TriggerService).
"""
from __future__ import annotations

import asyncio
import base64
import datetime
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import httpx

from .accounts import AccountStore
from .db import DB

TRIGGER_MODES = ("command", "agent", "git_remote", "http", "log_watch", "once", "script", "webhook")
TRIGGER_ACTIONS = ("ping", "wake", "card", "log")
MAX_LOG_READ_BYTES = 1024 * 1024
DEFAULT_LOG_PATTERN = r"(?i)\b(error|exception|fatal|crash)"
SLEEP_GAP_SECONDS = 180.0

_SCRIPTS_README = """# Kitsune Trigger Scripts

Drop `.sh` or `.py` scripts here and add a **script** trigger pointing to the filename.
Kitsune runs the script with `$TRIGGER_NAME`, `$TRIGGER_CURSOR`, `$TRIGGER_LAST_STATE`,
and `$TRIGGER_SETTINGS` in its environment, and parses the **last non-empty stdout line** as JSON:

```json
{"fire": true, "text": "What happened", "cursor": "optional-state", "event": false}
```

- `fire`: boolean (`true` = trigger fired)
- `text`: short summary posted as a card or handed to Kitsune if action=`wake`
- `cursor` (optional): persisted and passed back as `$TRIGGER_CURSOR` on the next run
- `event` (optional): if `true`, fires every time; if `false`, edge-triggered (fires once until `ok` again)
"""

_EXAMPLE_SCRIPT = """#!/usr/bin/env bash
# Example script trigger: checks free space on / and fires if under 10%.
set -euo pipefail
pct=$(df --output=pcent / | tail -n 1 | tr -dc '0-9')
if (( pct >= 90 )); then
  echo "{\\"fire\\": true, \\"text\\": \\"Root disk is ${pct}% full.\\"}"
else
  echo "{\\"fire\\": false, \\"text\\": \\"Root disk is ${pct}% used (ok).\\"}"
fi
"""


def _parse_config(trig: dict) -> dict[str, Any]:
    raw = trig.get("config") or "{}"
    if isinstance(raw, dict):
        return raw
    try:
        data = json.loads(raw)
        return data if isinstance(data, dict) else {}
    except json.JSONDecodeError:
        return {}


class TriggerRunner:
    def __init__(
        self,
        db: DB,
        workspace: Path,
        agent_runner=None,
        accounts: AccountStore | None = None,
        scripts_dir: Path | None = None,
        ping_notifier=None,
    ):
        self.db = db
        self.workspace = Path(workspace)
        self.scripts_dir = Path(scripts_dir or (self.workspace.parent / "trigger-scripts")).resolve()
        self.agent_runner = agent_runner
        self.accounts = accounts
        self.ping_notifier = ping_notifier
        self._task: asyncio.Task | None = None
        self._stop = asyncio.Event()
        self._last_loop_ts = time.time()
        self._ensure_scripts_dir()

    def _ensure_scripts_dir(self) -> None:
        self.scripts_dir.mkdir(parents=True, exist_ok=True)
        readme = self.scripts_dir / "README.md"
        if not readme.exists():
            readme.write_text(_SCRIPTS_README, encoding="utf-8")
        example = self.scripts_dir / "example-disk-check.sh"
        if not example.exists():
            example.write_text(_EXAMPLE_SCRIPT, encoding="utf-8")
            try:
                example.chmod(0o755)
            except OSError:
                pass

    def list_scripts(self) -> list[str]:
        self._ensure_scripts_dir()
        return sorted(
            p.name for p in self.scripts_dir.iterdir()
            if p.is_file() and p.name != "README.md" and not p.name.startswith(".")
        )

    def start(self) -> None:
        self._last_loop_ts = time.time()
        self._task = asyncio.create_task(self._loop())

    async def stop(self) -> None:
        self._stop.set()
        if self._task:
            self._task.cancel()

    async def _loop(self) -> None:
        while not self._stop.is_set():
            now = time.time()
            is_resume = (now - self._last_loop_ts) > SLEEP_GAP_SECONDS
            self._last_loop_ts = now
            try:
                await self.check_once(is_resume=is_resume)
            except Exception as e:  # noqa: BLE001
                print(f"[triggers] loop error: {e}")
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=30)
            except asyncio.TimeoutError:
                pass

    async def check_once(self, is_resume: bool = False) -> None:
        now = time.time()
        for trig in self.db.list_triggers():
            if not trig["enabled"]:
                continue
            if trig.get("mode") == "webhook":
                continue  # webhook triggers fire strictly on incoming events
            elapsed = now - float(trig["last_run"] or 0.0)
            due_interval = elapsed >= int(trig["interval_s"])
            due_resume = is_resume and bool(trig.get("check_on_wake", 1)) and elapsed > 60.0
            if not (due_interval or due_resume):
                continue
            await self.run_trigger(trig)

    async def run_now(self, tid: int) -> dict[str, Any]:
        trig = self.db.get_trigger(tid)
        if not trig:
            raise ValueError(f"Trigger #{tid} not found.")
        return await self.run_trigger(trig)

    async def fire_webhook(self, name: str, payload: Any) -> dict[str, Any]:
        """Fire a webhook trigger immediately with an external event payload."""
        trig = self.db.get_trigger_by_name(name)
        if not trig or trig.get("mode") != "webhook":
            raise ValueError(f"Webhook trigger '{name}' not found.")
        if not trig["enabled"]:
            return {"status": "paused", "fired": False, "output": "trigger is disabled"}
        if isinstance(payload, dict):
            summary = str(payload.get("text") or payload.get("message") or json.dumps(payload, ensure_ascii=False))
        else:
            summary = str(payload or "Webhook event received")
        summary = summary.strip()[:2000]
        self.db.update_trigger_run(trig["id"], "webhook", summary, state="bad")
        outcome = await self._dispatch_fire(trig, "🔔", summary)
        return {"status": "webhook", "fired": True, "output": summary, "outcome": outcome}

    async def _dispatch_fire(self, trig: dict, icon: str, finding: str) -> str:
        """Apply trigger's action ('ping', 'wake', 'card', or 'log') when it fires."""
        action = (trig.get("action") or "ping").strip().lower()
        if action == "log":
            return "logged"
        if action == "ping":
            if self.ping_notifier:
                res = self.ping_notifier(f"{icon} {trig['name']}", finding[:500])
                if res and res.get("delivered"):
                    return "pinged"
            self.db.add_card(f"{icon} {trig['name']}", finding[:2000], trig["id"])
            return "card"
        if action == "wake" and self.agent_runner:
            custom_prompt = (trig.get("wake_prompt") or "").strip()
            wake_msg = (
                f"Trigger '{trig['name']}' ({trig.get('mode')}) just fired with this finding:\n"
                f"{finding}\n\n"
                + (
                    f"Instructions for this trigger: {custom_prompt}"
                    if custom_prompt
                    else "Investigate briefly if needed and summarize what matters for the user."
                )
            )
            try:
                reply = await self.agent_runner(trig["name"], wake_msg)
                if reply:
                    conv = self.db.get_or_create_conversation(f"🤖 {trig['name']}")
                    pinged = False
                    if self.ping_notifier:
                        res = self.ping_notifier(f"🤖 {trig['name']}", reply[:500], conv_id=conv["id"])
                        pinged = bool(res and res.get("delivered"))
                    if not pinged:
                        self.db.add_card(f"🤖 {trig['name']}", reply[:2000], trig["id"], conv["id"])
                return "woke_agent"
            except Exception as e:  # noqa: BLE001
                self.db.add_card(f"{icon} {trig['name']} (wake failed)", f"{finding}\n\n[wake error: {e}]", trig["id"])
                return "wake_failed"
        self.db.add_card(f"{icon} {trig['name']}", finding[:2000], trig["id"])
        return "card"

    async def run_trigger(self, trig: dict) -> dict[str, Any]:
        mode = trig.get("mode") or "command"
        if mode == "agent":
            return await self._run_agent(trig)
        if mode == "git_remote":
            return await self._run_git_remote(trig)
        if mode == "http":
            return await self._run_http(trig)
        if mode == "log_watch":
            return await self._run_log_watch(trig)
        if mode == "once":
            return await self._run_once(trig)
        if mode == "script":
            return await self._run_script(trig)
        if mode == "webhook":
            return {"status": "waiting", "fired": False, "output": "waiting for POST /api/triggers/webhook/" + trig["name"]}
        return await self._run_command(trig)

    # -- command ------------------------------------------------------------
    async def _run_command(self, trig: dict) -> dict[str, Any]:
        cmd = trig["command"]
        try:
            proc = await asyncio.create_subprocess_shell(
                cmd,
                cwd=self.workspace,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            try:
                out, err = await asyncio.wait_for(proc.communicate(), timeout=300)
            except asyncio.TimeoutError:
                proc.kill()
                self.db.update_trigger_run(trig["id"], "timeout", "killed after 300s", state="error")
                return {"status": "timeout", "fired": False, "output": "killed after 300s"}
            text = (out or b"").decode(errors="replace")
            err_text = (err or b"").decode(errors="replace")
            if err_text.strip():
                text = (text + "\n" + err_text).strip()
            status = "ok" if proc.returncode == 0 else f"exit {proc.returncode}"
            fired = bool(text.strip() or proc.returncode != 0)
            self.db.update_trigger_run(trig["id"], status, text[:2000], state="bad" if fired else "ok")
            outcome = "none"
            if fired:
                outcome = await self._dispatch_fire(trig, "⚡", text[:2000] or f"failed: {status}")
            return {"status": status, "fired": fired, "output": text[:2000], "outcome": outcome}
        except Exception as e:  # noqa: BLE001
            self.db.update_trigger_run(trig["id"], "error", str(e)[:500], state="error")
            return {"status": "error", "fired": False, "output": str(e)[:500]}

    # -- agent --------------------------------------------------------------
    async def _run_agent(self, trig: dict) -> dict[str, Any]:
        if not self.agent_runner:
            self.db.update_trigger_run(trig["id"], "skipped", "no agent runner configured", state="error")
            return {"status": "skipped", "fired": False, "output": "no agent runner configured"}
        try:
            text = await self.agent_runner(trig["name"], trig["command"])
            status = "ok" if text else "empty"
            fired = bool(text)
            self.db.update_trigger_run(trig["id"], status, (text or "")[:2000], state="ok")
            if fired:
                self.db.add_card(f"🤖 {trig['name']}", text[:2000], trig["id"])
            return {"status": status, "fired": fired, "output": (text or "")[:2000]}
        except Exception as e:  # noqa: BLE001
            self.db.update_trigger_run(trig["id"], "error", str(e)[:500], state="error")
            return {"status": "error", "fired": False, "output": str(e)[:500]}

    # -- script (Rhodes.Core drop-in script triggers) -----------------------
    async def _run_script(self, trig: dict) -> dict[str, Any]:
        cfg = _parse_config(trig)
        fname = Path(str(cfg.get("file") or trig.get("command") or "")).name.strip()
        if not fname or fname in (".", ".."):
            self.db.update_trigger_run(trig["id"], "error", "no script filename set", state="error")
            return {"status": "error", "fired": False, "output": "no script filename set"}
        script_path = (self.scripts_dir / fname).resolve()
        if not script_path.is_relative_to(self.scripts_dir) or not script_path.is_file():
            msg = f"script not found in data/trigger-scripts/: {fname}"
            self.db.update_trigger_run(trig["id"], "error", msg, state="error")
            return {"status": "error", "fired": False, "output": msg}

        ext = script_path.suffix.lower()
        if ext == ".sh":
            cmd = ["bash", str(script_path)]
        elif ext == ".py":
            cmd = [sys.executable, str(script_path)]
        else:
            cmd = [str(script_path)]

        timeout = max(5, min(300, int(cfg.get("timeout_seconds") or 60)))
        env = {
            **os.environ,
            "TRIGGER_NAME": str(trig.get("name") or ""),
            "TRIGGER_CURSOR": str(trig.get("cursor") or ""),
            "TRIGGER_LAST_STATE": str(trig.get("last_state") or ""),
            "TRIGGER_SETTINGS": json.dumps(cfg, ensure_ascii=False),
        }
        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                cwd=self.scripts_dir,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=env,
            )
            try:
                out, err = await asyncio.wait_for(proc.communicate(), timeout=timeout)
            except asyncio.TimeoutError:
                proc.kill()
                msg = f"script timed out after {timeout}s"
                self.db.update_trigger_run(trig["id"], "timeout", msg, state="error")
                return {"status": "timeout", "fired": False, "output": msg}
        except OSError as e:
            msg = f"could not execute script: {e}"
            self.db.update_trigger_run(trig["id"], "error", msg, state="error")
            return {"status": "error", "fired": False, "output": msg}

        if proc.returncode != 0:
            err_msg = ((err or b"").decode(errors="replace") or (out or b"").decode(errors="replace")).strip()[:400]
            msg = f"script exited {proc.returncode}: {err_msg}"
            self.db.update_trigger_run(trig["id"], f"exit {proc.returncode}", msg, state="error")
            return {"status": f"exit {proc.returncode}", "fired": False, "output": msg}

        lines = [ln.strip() for ln in (out or b"").decode(errors="replace").splitlines() if ln.strip()]
        if not lines:
            self.db.update_trigger_run(trig["id"], "ok", "no output", state="ok")
            return {"status": "ok", "fired": False, "output": "no output"}

        try:
            res = json.loads(lines[-1])
            if not isinstance(res, dict):
                raise ValueError("not an object")
        except Exception:
            msg = f"last line must be JSON object, got: {lines[-1][:200]}"
            self.db.update_trigger_run(trig["id"], "error", msg, state="error")
            return {"status": "error", "fired": False, "output": msg}

        is_bad = bool(res.get("fire")) or str(res.get("state") or "").lower() == "bad"
        is_event = bool(res.get("event", False))
        text = str(res.get("text") or ("fired" if is_bad else "ok")).strip()
        next_cursor = str(res["cursor"]) if "cursor" in res and res["cursor"] is not None else None
        prev_state = (trig.get("last_state") or "").strip()

        fired = is_bad and (is_event or prev_state != "bad")
        status = "fired" if fired else ("bad" if is_bad else "ok")
        self.db.update_trigger_run(
            trig["id"], status, text[:2000], cursor=next_cursor, state="bad" if is_bad else "ok"
        )
        outcome = "none"
        if fired:
            outcome = await self._dispatch_fire(trig, "📜", text)
        return {"status": status, "fired": fired, "output": text[:2000], "outcome": outcome}

    # -- git_remote (Rhodes.Core GitRemoteCheck) ----------------------------
    async def _run_git_remote(self, trig: dict) -> dict[str, Any]:
        cfg = _parse_config(trig)
        raw_url = (cfg.get("url") or trig.get("command") or "").strip()
        branch = (cfg.get("branch") or "").strip()
        if not raw_url:
            self.db.update_trigger_run(trig["id"], "error", "no repository URL set", state="error")
            return {"status": "error", "fired": False, "output": "no repository URL set"}

        if re.match(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$", raw_url):
            url = f"https://github.com/{raw_url}.git"
        else:
            url = raw_url

        ref = "HEAD" if not branch else (branch if branch.startswith("refs/") else f"refs/heads/{branch}")
        cmd = ["git"]
        tok = self.accounts.get_token("github") if self.accounts else ""
        if tok and url.startswith("https://github.com/"):
            basic = base64.b64encode(f"x-access-token:{tok}".encode()).decode("ascii")
            cmd.extend(["-c", f"http.https://github.com/.extraheader=Authorization: Basic {basic}"])
        cmd.extend(["ls-remote", "--", url, ref])

        env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=env,
            )
            out, err = await asyncio.wait_for(proc.communicate(), timeout=30)
        except asyncio.TimeoutError:
            self.db.update_trigger_run(trig["id"], "timeout", "git ls-remote timed out", state="error")
            return {"status": "timeout", "fired": False, "output": "git ls-remote timed out"}
        except Exception as e:  # noqa: BLE001
            self.db.update_trigger_run(trig["id"], "error", str(e)[:500], state="error")
            return {"status": "error", "fired": False, "output": str(e)[:500]}

        if proc.returncode != 0:
            err_msg = (err or b"").decode(errors="replace").strip()
            if tok:
                err_msg = err_msg.replace(tok, "***")
            self.db.update_trigger_run(trig["id"], "error", f"git ls-remote failed: {err_msg[:300]}", state="error")
            return {"status": "error", "fired": False, "output": err_msg[:300]}

        stdout_text = (out or b"").decode(errors="replace").strip()
        commit_hash = stdout_text.split("\t", 1)[0].strip() if stdout_text else ""
        if not commit_hash:
            msg = f"remote has no {'default branch' if not branch else 'branch ' + branch}"
            self.db.update_trigger_run(trig["id"], "error", msg, state="error")
            return {"status": "error", "fired": False, "output": msg}

        prev = (trig.get("cursor") or "").strip()
        branch_label = branch or "default branch"
        if not prev or prev == commit_hash:
            msg = f"{branch_label} is at {commit_hash[:8]}"
            self.db.update_trigger_run(trig["id"], "ok", msg, cursor=commit_hash, state="ok")
            return {"status": "ok", "fired": False, "output": msg}

        msg = f"{branch_label} of {raw_url} moved from {prev[:8]} to {commit_hash[:8]}"
        self.db.update_trigger_run(trig["id"], "changed", msg, cursor=commit_hash, state="bad")
        outcome = await self._dispatch_fire(trig, "🔀", msg)
        return {"status": "changed", "fired": True, "output": msg, "outcome": outcome}

    # -- http (Rhodes.Core HttpCheck) ---------------------------------------
    async def _run_http(self, trig: dict) -> dict[str, Any]:
        cfg = _parse_config(trig)
        url = (cfg.get("url") or trig.get("command") or "").strip()
        if not url.startswith(("http://", "https://")):
            msg = "address must be a full http(s):// URL"
            self.db.update_trigger_run(trig["id"], "error", msg, state="error")
            return {"status": "error", "fired": False, "output": msg}

        watch = (cfg.get("watch") or "down").strip().lower()
        expect_status = int(cfg.get("expect_status") or 200)
        prev_state = (trig.get("last_state") or "").strip()
        prev_cursor = (trig.get("cursor") or "").strip()

        try:
            async with httpx.AsyncClient(timeout=20.0, follow_redirects=True) as client:
                r = await client.get(url)
        except Exception as e:  # noqa: BLE001
            reason = str(e)[:250]
            if watch == "change":
                self.db.update_trigger_run(trig["id"], "error", reason, state="error")
                return {"status": "error", "fired": False, "output": reason}
            msg = f"{url} unreachable: {reason}"
            fired = prev_state != "bad"
            self.db.update_trigger_run(trig["id"], "down", msg, state="bad")
            outcome = await self._dispatch_fire(trig, "🌐", msg) if fired else "none"
            return {"status": "down", "fired": fired, "output": msg, "outcome": outcome}

        if watch != "change":
            if r.status_code == expect_status:
                msg = f"answered HTTP {r.status_code}"
                self.db.update_trigger_run(trig["id"], "ok", msg, state="ok")
                return {"status": "ok", "fired": False, "output": msg}
            msg = f"{url} answered HTTP {r.status_code} (expected {expect_status})"
            fired = prev_state != "bad"
            self.db.update_trigger_run(trig["id"], f"http {r.status_code}", msg, state="bad")
            outcome = await self._dispatch_fire(trig, "🌐", msg) if fired else "none"
            return {"status": f"http {r.status_code}", "fired": fired, "output": msg, "outcome": outcome}

        digest = hashlib.sha256(r.content).hexdigest()
        if not prev_cursor or prev_cursor == digest:
            msg = f"unchanged ({len(r.content):,} bytes)"
            self.db.update_trigger_run(trig["id"], "ok", msg, cursor=digest, state="ok")
            return {"status": "ok", "fired": False, "output": msg}

        msg = f"{url} changed since last check ({len(r.content):,} bytes, sha256 {digest[:10]})"
        self.db.update_trigger_run(trig["id"], "changed", msg, cursor=digest, state="bad")
        outcome = await self._dispatch_fire(trig, "🌐", msg)
        return {"status": "changed", "fired": True, "output": msg, "outcome": outcome}

    # -- log_watch (Rhodes.Core LogWatchCheck) ------------------------------
    async def _run_log_watch(self, trig: dict) -> dict[str, Any]:
        cfg = _parse_config(trig)
        raw_path = (cfg.get("path") or trig.get("command") or "").strip()
        pattern = (cfg.get("pattern") or DEFAULT_LOG_PATTERN).strip()
        max_lines = max(1, min(100, int(cfg.get("max_lines") or 20)))

        if not raw_path:
            msg = "no log file path set"
            self.db.update_trigger_run(trig["id"], "error", msg, state="error")
            return {"status": "error", "fired": False, "output": msg}

        try:
            rx = re.compile(pattern)
        except re.error as e:
            msg = f"invalid regex: {e}"
            self.db.update_trigger_run(trig["id"], "error", msg, state="error")
            return {"status": "error", "fired": False, "output": msg}

        p = Path(raw_path).expanduser()
        if not p.is_absolute():
            p = (self.workspace / p).resolve()
        if not p.is_file():
            msg = f"file does not exist: {p}"
            self.db.update_trigger_run(trig["id"], "error", msg, state="error")
            return {"status": "error", "fired": False, "output": msg}

        try:
            size = p.stat().st_size
            prev_cursor = (trig.get("cursor") or "").strip()
            if not prev_cursor.isdigit():
                msg = f"watching {p.name} from byte {size}"
                self.db.update_trigger_run(trig["id"], "ok", msg, cursor=str(size), state="ok")
                return {"status": "ok", "fired": False, "output": msg}

            offset = int(prev_cursor)
            if size < offset:
                offset = 0
            elif size - offset > MAX_LOG_READ_BYTES:
                offset = size - MAX_LOG_READ_BYTES

            with p.open("rb") as f:
                f.seek(offset)
                chunk = f.read(size - offset)
            text = chunk.decode("utf-8", errors="replace")
        except OSError as e:
            msg = f"could not read {p}: {e}"
            self.db.update_trigger_run(trig["id"], "error", msg, state="error")
            return {"status": "error", "fired": False, "output": msg}

        matches = [ln.rstrip("\r") for ln in text.splitlines() if ln.strip() and rx.search(ln)]
        if not matches:
            self.db.update_trigger_run(trig["id"], "ok", "no new matching lines", cursor=str(size), state="ok")
            return {"status": "ok", "fired": False, "output": "no new matching lines"}

        shown = [ln[:300] + ("…" if len(ln) > 300 else "") for ln in matches[-max_lines:]]
        header = (
            f"1 new matching line in {p.name}:"
            if len(matches) == 1
            else f"{len(matches)} new matching lines in {p.name}"
            + (f" (last {max_lines}):" if len(matches) > max_lines else ":")
        )
        body = header + "\n" + "\n".join(shown)
        self.db.update_trigger_run(trig["id"], f"{len(matches)} match(es)", body[:2000], cursor=str(size), state="bad")
        outcome = await self._dispatch_fire(trig, "📜", body)
        return {"status": f"{len(matches)} match(es)", "fired": True, "output": body[:2000], "outcome": outcome}

    # -- once (Rhodes.Core OnceCheck) ---------------------------------------
    async def _run_once(self, trig: dict) -> dict[str, Any]:
        if (trig.get("cursor") or "").strip() == "fired":
            self.db.update_trigger_run(trig["id"], "fired", "already fired", cursor="fired", state="ok")
            return {"status": "fired", "fired": False, "output": "already fired"}

        cfg = _parse_config(trig)
        at_str = (cfg.get("at") or trig.get("command") or "").strip()
        note = (cfg.get("note") or f"Reminder: {trig['name']}").strip()
        try:
            fire_at = datetime.datetime.strptime(at_str, "%Y-%m-%d %H:%M")
        except ValueError:
            msg = f"'at' must use YYYY-MM-DD HH:MM (got '{at_str}')"
            self.db.update_trigger_run(trig["id"], "error", msg, state="error")
            return {"status": "error", "fired": False, "output": msg}

        if datetime.datetime.now() < fire_at:
            msg = f"waiting until {at_str}"
            self.db.update_trigger_run(trig["id"], "waiting", msg, state="ok")
            return {"status": "waiting", "fired": False, "output": msg}

        self.db.update_trigger_run(trig["id"], "fired", note[:2000], cursor="fired", state="bad")
        outcome = await self._dispatch_fire(trig, "⏰", note)
        return {"status": "fired", "fired": True, "output": note[:2000], "outcome": outcome}
