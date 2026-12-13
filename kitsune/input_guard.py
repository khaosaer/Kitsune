"""Automatic key & mouse release safety guardrail for shell automation commands.

Prevents `ydotool` / `xdotool` commands from ever leaving physical/virtual keys
or mouse buttons stuck held down on the user's desktop:
1. Parses commands for `ydotool key <code>:1` (press) vs `<code>:0` (release),
   `ydotool click` down-only masks (0x40..0x47), and `xdotool keydown`/`mousedown`.
2. Arms a watchdog timer (`max_hold_s`, default 3.0s) while the command runs so
   any held key is automatically released if not let go within the time frame.
3. Guarantees post-command release in `finally` for any unbalanced presses or
   interrupted/timed-out commands.
"""
from __future__ import annotations

import re
import shlex
import shutil
import subprocess
import threading
from dataclasses import dataclass, field
from typing import Callable

from .desktop import resolve_desktop_env

# Matches `<keycode>:<state>` tokens in ydotool key commands (e.g. 57:1, 45:0)
_YDOTOOL_KEY_TOKEN_RE = re.compile(r"\b(\d{1,3}):([01])\b")
# Matches `ydotool click <hex_or_dec>`
_YDOTOOL_CLICK_RE = re.compile(r"\bydotool\s+click\b([^;|&`\n]*)")
# Matches `ydotool key ...` segment
_YDOTOOL_KEY_SEG_RE = re.compile(r"\bydotool\s+key\b([^;|&`\n]*)")
# Matches `xdotool ...` segment
_XDOTOOL_SEG_RE = re.compile(r"\bxdotool\b([^;|&`\n]*)")


@dataclass
class InputPlan:
    ydotool_pressed: list[int] = field(default_factory=list)
    ydotool_unbalanced: list[int] = field(default_factory=list)
    ydotool_mouse_down: list[int] = field(default_factory=list)  # release codes (0x80 | btn)
    ydotool_mouse_unbalanced: list[int] = field(default_factory=list)
    xdotool_pressed: list[str] = field(default_factory=list)
    xdotool_unbalanced: list[str] = field(default_factory=list)
    xdotool_mouse_down: list[str] = field(default_factory=list)
    xdotool_mouse_unbalanced: list[str] = field(default_factory=list)

    @property
    def has_holds(self) -> bool:
        return bool(
            self.ydotool_pressed
            or self.ydotool_mouse_down
            or self.xdotool_pressed
            or self.xdotool_mouse_down
        )

    @property
    def has_unbalanced(self) -> bool:
        return bool(
            self.ydotool_unbalanced
            or self.ydotool_mouse_unbalanced
            or self.xdotool_unbalanced
            or self.xdotool_mouse_unbalanced
        )


def _parse_int_token(tok: str) -> int | None:
    s = tok.strip()
    if not s or s.startswith("-"):
        return None
    try:
        return int(s, 0)
    except ValueError:
        return None


def analyze_command_inputs(command: str) -> InputPlan:
    """Inspect a shell command for ydotool/xdotool key-down or mouse-down events."""
    plan = InputPlan()
    if not command or ("ydotool" not in command and "xdotool" not in command):
        return plan

    # 1. ydotool key <code>:1 / <code>:0
    ydo_down: dict[int, int] = {}
    ydo_up: dict[int, int] = {}
    for seg in _YDOTOOL_KEY_SEG_RE.findall(command):
        for code_s, state_s in _YDOTOOL_KEY_TOKEN_RE.findall(seg):
            code = int(code_s)
            if state_s == "1":
                ydo_down[code] = ydo_down.get(code, 0) + 1
            else:
                ydo_up[code] = ydo_up.get(code, 0) + 1
    plan.ydotool_pressed = sorted(ydo_down.keys())
    plan.ydotool_unbalanced = sorted(c for c, cnt in ydo_down.items() if cnt > ydo_up.get(c, 0))

    # 2. ydotool click 0x40..0x47 (down without 0x80 up flag)
    ym_down: dict[int, int] = {}
    ym_up: dict[int, int] = {}
    for seg in _YDOTOOL_CLICK_RE.findall(command):
        try:
            toks = shlex.split(seg)
        except ValueError:
            toks = seg.split()
        for tok in toks:
            val = _parse_int_token(tok)
            if val is None:
                continue
            btn = val & 0x07
            is_down = bool(val & 0x40)
            is_up = bool(val & 0x80)
            if is_down and not is_up:
                rel = 0x80 | btn
                ym_down[rel] = ym_down.get(rel, 0) + 1
            elif is_up and not is_down:
                rel = 0x80 | btn
                ym_up[rel] = ym_up.get(rel, 0) + 1
    plan.ydotool_mouse_down = sorted(ym_down.keys())
    plan.ydotool_mouse_unbalanced = sorted(r for r, cnt in ym_down.items() if cnt > ym_up.get(r, 0))

    # 3. xdotool keydown/keyup & mousedown/mouseup
    xk_down: dict[str, int] = {}
    xk_up: dict[str, int] = {}
    xm_down: dict[str, int] = {}
    xm_up: dict[str, int] = {}
    for seg in _XDOTOOL_SEG_RE.findall(command):
        try:
            toks = shlex.split(seg)
        except ValueError:
            toks = seg.split()
        i = 0
        while i < len(toks):
            op = toks[i]
            if op in ("keydown", "keyup", "mousedown", "mouseup"):
                j = i + 1
                while j < len(toks) and toks[j].startswith("-"):
                    # Skip flag and its argument when applicable
                    if toks[j] in ("--window", "--delay") and j + 1 < len(toks):
                        j += 2
                    else:
                        j += 1
                if j < len(toks):
                    target = toks[j]
                    if op == "keydown":
                        xk_down[target] = xk_down.get(target, 0) + 1
                    elif op == "keyup":
                        xk_up[target] = xk_up.get(target, 0) + 1
                    elif op == "mousedown":
                        xm_down[target] = xm_down.get(target, 0) + 1
                    elif op == "mouseup":
                        xm_up[target] = xm_up.get(target, 0) + 1
                    i = j + 1
                    continue
            i += 1

    plan.xdotool_pressed = sorted(xk_down.keys())
    plan.xdotool_unbalanced = sorted(k for k, cnt in xk_down.items() if cnt > xk_up.get(k, 0))
    plan.xdotool_mouse_down = sorted(xm_down.keys())
    plan.xdotool_mouse_unbalanced = sorted(b for b, cnt in xm_down.items() if cnt > xm_up.get(b, 0))
    return plan


def _default_runner(argv: list[str]) -> None:
    env = resolve_desktop_env()
    try:
        subprocess.run(
            argv,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=3,
        )
    except (OSError, subprocess.TimeoutExpired):
        pass


class KeyHoldGuard:
    """Enforces automatic release of any held virtual keys/buttons within a safe time window."""

    def __init__(
        self,
        max_hold_s: float = 3.0,
        runner: Callable[[list[str]], None] | None = None,
    ) -> None:
        self.max_hold_s = max(0.05, float(max_hold_s))
        self._runner = runner or _default_runner
        self._lock = threading.Lock()
        self._active_ydotool_keys: set[int] = set()
        self._active_ydotool_mouse: set[int] = set()
        self._active_xdotool_keys: set[str] = set()
        self._active_xdotool_mouse: set[str] = set()

    def _emit_release(
        self,
        *,
        ydo_keys: list[int] | None = None,
        ydo_mouse: list[int] | None = None,
        xdo_keys: list[str] | None = None,
        xdo_mouse: list[str] | None = None,
    ) -> list[str]:
        released: list[str] = []
        if ydo_keys:
            ydo = shutil.which("ydotool") or "ydotool"
            args = [f"{c}:0" for c in sorted(set(ydo_keys))]
            self._runner([ydo, "key", *args])
            released.extend(f"ydotool:{a}" for a in args)
        if ydo_mouse:
            ydo = shutil.which("ydotool") or "ydotool"
            for rel_code in sorted(set(ydo_mouse)):
                hx = f"0x{rel_code:02X}"
                self._runner([ydo, "click", hx])
                released.append(f"ydotool-mouse:{hx}")
        if xdo_keys:
            xdo = shutil.which("xdotool") or "xdotool"
            for key in sorted(set(xdo_keys)):
                self._runner([xdo, "keyup", key])
                released.append(f"xdotool:{key}")
        if xdo_mouse:
            xdo = shutil.which("xdotool") or "xdotool"
            for btn in sorted(set(xdo_mouse)):
                self._runner([xdo, "mouseup", btn])
                released.append(f"xdotool-mouse:{btn}")
        return released

    def run_guarded(self, command: str, execute_fn: Callable[[], str]) -> str:
        """Execute a shell command while guaranteeing held keys auto-release on timeout or exit."""
        plan = analyze_command_inputs(command)
        if not plan.has_holds:
            return execute_fn()

        watchdog_released: list[str] = []
        timer_lock = threading.Lock()
        finished = threading.Event()

        with self._lock:
            self._active_ydotool_keys.update(plan.ydotool_pressed)
            self._active_ydotool_mouse.update(plan.ydotool_mouse_down)
            self._active_xdotool_keys.update(plan.xdotool_pressed)
            self._active_xdotool_mouse.update(plan.xdotool_mouse_down)

        def _watchdog() -> None:
            if finished.is_set():
                return
            with timer_lock:
                if finished.is_set():
                    return
                rel = self._emit_release(
                    ydo_keys=plan.ydotool_pressed,
                    ydo_mouse=plan.ydotool_mouse_down,
                    xdo_keys=plan.xdotool_pressed,
                    xdo_mouse=plan.xdotool_mouse_down,
                )
                watchdog_released.extend(rel)

        timer = threading.Timer(self.max_hold_s, _watchdog)
        timer.daemon = True
        timer.start()

        failed = False
        try:
            output = execute_fn()
            return self._append_note(output, plan, watchdog_released, failed=False)
        except BaseException:
            failed = True
            raise
        finally:
            finished.set()
            timer.cancel()
            with timer_lock:
                # Release unbalanced keys ALWAYS, and release ALL pressed keys if command failed/timed out
                need_ydo_k = plan.ydotool_pressed if failed else plan.ydotool_unbalanced
                need_ydo_m = plan.ydotool_mouse_down if failed else plan.ydotool_mouse_unbalanced
                need_xdo_k = plan.xdotool_pressed if failed else plan.xdotool_unbalanced
                need_xdo_m = plan.xdotool_mouse_down if failed else plan.xdotool_mouse_unbalanced
                if need_ydo_k or need_ydo_m or need_xdo_k or need_xdo_m:
                    rel = self._emit_release(
                        ydo_keys=need_ydo_k,
                        ydo_mouse=need_ydo_m,
                        xdo_keys=need_xdo_k,
                        xdo_mouse=need_xdo_m,
                    )
                    watchdog_released.extend(rel)
            with self._lock:
                self._active_ydotool_keys.difference_update(plan.ydotool_pressed)
                self._active_ydotool_mouse.difference_update(plan.ydotool_mouse_down)
                self._active_xdotool_keys.difference_update(plan.xdotool_pressed)
                self._active_xdotool_mouse.difference_update(plan.xdotool_mouse_down)

    def _append_note(self, output: str, plan: InputPlan, released: list[str], failed: bool) -> str:
        # Note: post-command release happens in `finally`, so check plan.has_unbalanced too
        notes: list[str] = []
        if released:
            uniq = ", ".join(dict.fromkeys(released))
            notes.append(f"watchdog auto-released after {self.max_hold_s:.1f}s ({uniq})")
        if plan.has_unbalanced:
            unbal = (
                [f"ydotool:{c}:0" for c in plan.ydotool_unbalanced]
                + [f"ydotool-mouse:0x{m:02X}" for m in plan.ydotool_mouse_unbalanced]
                + [f"xdotool:{k}" for k in plan.xdotool_unbalanced]
                + [f"xdotool-mouse:{b}" for b in plan.xdotool_mouse_unbalanced]
            )
            notes.append(f"auto-released unbalanced key/button press(es) on exit ({', '.join(unbal)})")
        if not notes:
            return output
        banner = (
            "\n\n[input-guard] "
            + "; ".join(notes)
            + ". Prefer waterfox_* / browser_* tools over raw ydotool/xdotool, and always pair :1 with :0."
        )
        return output + banner

    def release_all_tracked(self) -> list[str]:
        """Emergency release of any currently tracked held keys (called on server shutdown)."""
        with self._lock:
            yk = list(self._active_ydotool_keys)
            ym = list(self._active_ydotool_mouse)
            xk = list(self._active_xdotool_keys)
            xm = list(self._active_xdotool_mouse)
            self._active_ydotool_keys.clear()
            self._active_ydotool_mouse.clear()
            self._active_xdotool_keys.clear()
            self._active_xdotool_mouse.clear()
        if not (yk or ym or xk or xm):
            return []
        return self._emit_release(ydo_keys=yk, ydo_mouse=ym, xdo_keys=xk, xdo_mouse=xm)
