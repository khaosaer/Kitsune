"""Post-write/edit syntax checker and folder-notes loader.

Ported from Rhodes.Core/Workspace (SyntaxChecker.cs + AGENTS.md/CLAUDE.md folder notes).
"""
from __future__ import annotations

import json
import subprocess
import sys
import tomllib
import xml.etree.ElementTree as ET
from pathlib import Path

MAX_FILE_BYTES = 2 * 1024 * 1024
MAX_MSG_CHARS = 400
CHECKER_TIMEOUT = 4.0

_XML_EXTS = {".xml", ".csproj", ".props", ".targets", ".xaml", ".axaml", ".config", ".resx", ".svg"}
_JSON_EXTS = {".json"}
_TOML_EXTS = {".toml"}
_SH_EXTS = {".sh", ".bash"}
_JS_EXTS = {".js", ".mjs", ".cjs"}
_NOTE_FILES = ("AGENTS.md", "CLAUDE.md")


def _shorten(msg: str) -> str:
    one_line = " ".join(msg.splitlines()).strip()
    if len(one_line) <= MAX_MSG_CHARS:
        return one_line
    return "…" + one_line[-MAX_MSG_CHARS:]


def _run_checker(cmd: list[str], file_path: Path) -> str | None:
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=CHECKER_TIMEOUT,
            stdin=subprocess.DEVNULL,
        )
    except (FileNotFoundError, OSError, subprocess.TimeoutExpired):
        return None
    if proc.returncode == 0:
        return None
    msg = (proc.stderr or "").strip() or (proc.stdout or "").strip()
    if not msg:
        return None
    parent_prefix = str(file_path.parent) + "/"
    return _shorten(msg.replace(parent_prefix, ""))


def check_syntax(file_path: Path) -> str | None:
    """Return a concise syntax error description, or None if valid / unchecked."""
    try:
        if not file_path.is_file() or file_path.stat().st_size > MAX_FILE_BYTES:
            return None
    except OSError:
        return None

    ext = file_path.suffix.lower()
    if ext == ".py":
        try:
            source = file_path.read_bytes()
            compile(source, file_path.name, "exec")
            return None
        except SyntaxError as e:
            return _shorten(f"line {e.lineno}: {e.msg}")
        except OSError:
            return None

    if ext in _JSON_EXTS:
        try:
            json.loads(file_path.read_text(encoding="utf-8"))
            return None
        except (json.JSONDecodeError, OSError) as e:
            return _shorten(str(e))

    if ext in _TOML_EXTS:
        try:
            tomllib.loads(file_path.read_text(encoding="utf-8"))
            return None
        except (tomllib.TOMLDecodeError, OSError) as e:
            return _shorten(str(e))

    if ext in _XML_EXTS:
        try:
            ET.fromstring(file_path.read_text(encoding="utf-8"))
            return None
        except (ET.ParseError, OSError) as e:
            return _shorten(str(e))

    if ext in _SH_EXTS:
        return _run_checker(["bash", "-n", str(file_path)], file_path)

    if ext in _JS_EXTS:
        return _run_checker(["node", "--check", str(file_path)], file_path)

    return None


def describe_problem(problem: str | None, shown_path: str) -> str:
    if not problem:
        return ""
    return f"\n[Syntax check: {shown_path} doesn't parse: {problem}. Fix this before anything else.]"


def collect_folder_notes(target: Path, workspace: Path, seen_notes: set[str]) -> str:
    """Discover AGENTS.md / CLAUDE.md from workspace root down to target's folder.

    Returns newly discovered notes once per conversation (tracked in `seen_notes`).
    """
    workspace = workspace.resolve()
    cur = target.resolve()
    if cur.is_file():
        cur = cur.parent

    chain: list[Path] = []
    while True:
        if cur != workspace and not cur.is_relative_to(workspace):
            break
        chain.append(cur)
        if cur == workspace:
            break
        cur = cur.parent

    blocks: list[str] = []
    for folder in reversed(chain):
        for fname in _NOTE_FILES:
            note_path = folder / fname
            key = str(note_path)
            if key in seen_notes or not note_path.is_file():
                continue
            try:
                text = note_path.read_text(encoding="utf-8").strip()
            except OSError:
                continue
            seen_notes.add(key)
            if text:
                rel = note_path.relative_to(workspace)
                if len(text) > 4000:
                    text = text[:4000] + "\n… [truncated]"
                blocks.append(f"[Folder note: {rel}]\n{text}")

    return ("\n\n" + "\n\n".join(blocks)) if blocks else ""
