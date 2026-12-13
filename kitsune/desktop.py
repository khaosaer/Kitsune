"""Desktop session discovery, non-blocking xdg-open, and native screen capture (no TigerVNC).

Hydrates live Linux Wayland/X11/D-Bus display environment variables from
`systemctl --user show-environment` (with `/run/user/<uid>` socket fallbacks)
so GUI openers (`xdg-open`/`kde-open`) and screen capture (`spectacle`, `grim`,
`gnome-screenshot`, `scrot`, `maim`, ImageMagick `import`) work reliably even
when Kitsune was started from a headless or background shell.
"""
from __future__ import annotations

import asyncio
import base64
import glob
import os
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Awaitable, Callable

_DISPLAY_KEYS = (
    "XDG_RUNTIME_DIR",
    "DBUS_SESSION_BUS_ADDRESS",
    "WAYLAND_DISPLAY",
    "DISPLAY",
    "XAUTHORITY",
    "XDG_CURRENT_DESKTOP",
    "XDG_SESSION_TYPE",
)

_ENV_CACHE: dict[str, Any] = {"ts": 0.0, "vals": {}}
_ENV_CACHE_TTL = 10.0

CAPTURE_MODES = ("fullscreen", "current", "active_window")
MAX_SAVED_CAPTURES = 20
MAX_VISION_WIDTH = 1600


def _systemd_user_env() -> dict[str, str]:
    """Query systemd --user for the live desktop session environment."""
    now = time.time()
    if (now - _ENV_CACHE["ts"]) < _ENV_CACHE_TTL:
        return dict(_ENV_CACHE["vals"])

    found: dict[str, str] = {}
    uid = os.getuid()
    runtime_dir = os.environ.get("XDG_RUNTIME_DIR") or f"/run/user/{uid}"
    probe_env = dict(os.environ)
    if Path(runtime_dir).is_dir():
        probe_env["XDG_RUNTIME_DIR"] = runtime_dir
        bus = Path(runtime_dir) / "bus"
        if bus.exists() and not probe_env.get("DBUS_SESSION_BUS_ADDRESS"):
            probe_env["DBUS_SESSION_BUS_ADDRESS"] = f"unix:path={bus}"

    systemctl = shutil.which("systemctl")
    if systemctl:
        try:
            proc = subprocess.run(
                [systemctl, "--user", "show-environment"],
                capture_output=True,
                text=True,
                timeout=3,
                env=probe_env,
            )
            if proc.returncode == 0:
                for line in proc.stdout.splitlines():
                    if "=" not in line:
                        continue
                    k, v = line.split("=", 1)
                    if k in _DISPLAY_KEYS and v:
                        found[k] = v
        except (OSError, subprocess.TimeoutExpired):
            pass

    # Filesystem fallbacks when systemd --user lacks or doesn't expose vars
    rt = Path(found.get("XDG_RUNTIME_DIR") or runtime_dir)
    if rt.is_dir():
        found.setdefault("XDG_RUNTIME_DIR", str(rt))
        if (rt / "bus").exists():
            found.setdefault("DBUS_SESSION_BUS_ADDRESS", f"unix:path={rt / 'bus'}")
        if not found.get("WAYLAND_DISPLAY"):
            for sock in sorted(rt.glob("wayland-*")):
                if not sock.name.endswith(".lock"):
                    found["WAYLAND_DISPLAY"] = sock.name
                    found.setdefault("XDG_SESSION_TYPE", "wayland")
                    break
        if not found.get("XAUTHORITY"):
            for xa in sorted(rt.glob("xauth_*")):
                if xa.is_file():
                    found["XAUTHORITY"] = str(xa)
                    break

    if not found.get("DISPLAY"):
        x_socks = sorted(glob.glob("/tmp/.X11-unix/X*"))
        if x_socks:
            num = Path(x_socks[0]).name.lstrip("X")
            if num.isdigit():
                found["DISPLAY"] = f":{num}"

    _ENV_CACHE["ts"] = now
    _ENV_CACHE["vals"] = dict(found)
    return found


def resolve_desktop_env(base_env: dict[str, str] | None = None) -> dict[str, str]:
    """Return an environment dict hydrated with live Wayland/X11/D-Bus display variables."""
    env = dict(os.environ if base_env is None else base_env)
    live = _systemd_user_env()
    for k in _DISPLAY_KEYS:
        if not env.get(k) and live.get(k):
            env[k] = live[k]
    return env


def has_display(env: dict[str, str] | None = None) -> bool:
    e = env if env is not None else resolve_desktop_env()
    return bool(e.get("WAYLAND_DISPLAY") or e.get("DISPLAY"))


def open_on_desktop(target: str) -> str:
    """Open a URL or local file in the user's live desktop session via xdg-open / kde-open."""
    clean = (target or "").strip()
    if not clean:
        raise ValueError("Nothing to open (empty target).")
    env = resolve_desktop_env()
    if not has_display(env):
        raise RuntimeError(
            "No live graphical desktop session detected (neither WAYLAND_DISPLAY nor DISPLAY found)."
        )
    opener = shutil.which("xdg-open") or shutil.which("kde-open")
    if not opener:
        raise RuntimeError("Neither xdg-open nor kde-open is installed.")

    proc = subprocess.Popen(
        [opener, clean],
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        start_new_session=True,
        text=True,
    )
    # Give opener a brief moment to catch immediate failures without blocking GUI apps
    try:
        _, err = proc.communicate(timeout=1.5)
        if proc.returncode not in (0, None):
            detail = (err or "").strip()[:300]
            raise RuntimeError(f"{Path(opener).name} exited {proc.returncode}: {detail}")
    except subprocess.TimeoutExpired:
        pass  # Still running / launched target cleanly in background
    return f"Opened '{clean}' on desktop ({env.get('WAYLAND_DISPLAY') or env.get('DISPLAY')})."


def detect_screen_backends() -> list[dict[str, Any]]:
    """Detect available native Linux screenshot tools (zero TigerVNC)."""
    candidates = [
        ("spectacle", "KDE Plasma Wayland/X11 native (spectacle)", ["fullscreen", "current", "active_window"]),
        ("grim", "wlroots Wayland native (grim)", ["fullscreen"]),
        ("gnome-screenshot", "GNOME native (gnome-screenshot)", ["fullscreen", "active_window"]),
        ("ffmpeg", "X11 grab (ffmpeg x11grab)", ["fullscreen"]),
        ("xwd", "X11 root window (xwd + convert)", ["fullscreen"]),
        ("scrot", "X11 native (scrot)", ["fullscreen", "active_window"]),
        ("maim", "X11 native (maim)", ["fullscreen"]),
        ("import", "ImageMagick X11 (import)", ["fullscreen"]),
    ]
    found: list[dict[str, Any]] = []
    for binary, label, modes in candidates:
        path = shutil.which(binary)
        if not path:
            continue
        if binary == "xwd" and not shutil.which("convert"):
            continue
        found.append({"id": binary, "label": label, "path": path, "modes": modes})
    return found


def _valid_png(path: Path) -> bool:
    try:
        if not path.is_file() or path.stat().st_size < 128:
            return False
        with path.open("rb") as f:
            return f.read(8) == b"\x89PNG\r\n\x1a\n"
    except OSError:
        return False


def latest_capture(captures_dir: Path) -> Path | None:
    root = Path(captures_dir)
    if not root.is_dir():
        return None
    files = sorted(
        [p for p in root.iterdir() if p.is_file() and p.suffix.lower() in (".png", ".jpg", ".jpeg")],
        key=lambda p: p.stat().st_mtime,
    )
    return files[-1] if files else None


def desktop_status() -> dict[str, Any]:
    env = resolve_desktop_env()
    backends = detect_screen_backends()
    return {
        "display_available": has_display(env),
        "wayland_display": env.get("WAYLAND_DISPLAY") or None,
        "x11_display": env.get("DISPLAY") or None,
        "desktop": env.get("XDG_CURRENT_DESKTOP") or None,
        "session_type": env.get("XDG_SESSION_TYPE") or None,
        "screen_capture_available": bool(has_display(env) and backends),
        "active_backend": backends[0] if backends else None,
        "backends": backends,
    }


def _downscale_to_jpeg(src_png: Path, dst_jpg: Path, max_width: int = MAX_VISION_WIDTH) -> bool:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return False
    try:
        proc = subprocess.run(
            [
                ffmpeg, "-y", "-loglevel", "error",
                "-i", str(src_png),
                "-vf", f"scale=min({max_width}\\,iw):-2",
                "-q:v", "4",
                str(dst_jpg),
            ],
            capture_output=True,
            timeout=15,
        )
        return proc.returncode == 0 and dst_jpg.is_file() and dst_jpg.stat().st_size > 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def _probe_dimensions(img_path: Path) -> tuple[int | None, int | None]:
    """Read PNG or JPEG dimensions from file header without external libraries."""
    try:
        data = img_path.read_bytes()
    except OSError:
        return None, None
    # PNG IHDR
    if len(data) >= 24 and data[:8] == b"\x89PNG\r\n\x1a\n":
        w = int.from_bytes(data[16:20], "big")
        h = int.from_bytes(data[20:24], "big")
        return w, h
    # JPEG SOF0/SOF2 marker scan
    if len(data) >= 4 and data[:2] == b"\xff\xd8":
        i = 2
        while i + 9 < len(data):
            if data[i] != 0xFF:
                i += 1
                continue
            marker = data[i + 1]
            if marker in (0xC0, 0xC1, 0xC2):
                h = int.from_bytes(data[i + 5:i + 7], "big")
                w = int.from_bytes(data[i + 7:i + 9], "big")
                return w, h
            if marker in (0xD8, 0xD9, 0x01) or (0xD0 <= marker <= 0xD7):
                i += 2
                continue
            seg_len = int.from_bytes(data[i + 2:i + 4], "big")
            if seg_len < 2:
                break
            i += 2 + seg_len
    return None, None


def _prune_captures(captures_dir: Path, keep: int = MAX_SAVED_CAPTURES) -> None:
    try:
        files = sorted(
            [p for p in captures_dir.iterdir() if p.is_file() and p.suffix.lower() in (".png", ".jpg", ".jpeg")],
            key=lambda p: p.stat().st_mtime,
        )
        for old in files[:-keep]:
            old.unlink(missing_ok=True)
    except OSError:
        pass


def capture_screen(captures_dir: Path, mode: str = "fullscreen", delay_ms: int = 0) -> dict[str, Any]:
    """Capture the live desktop screen using native Linux tools (preferring KDE spectacle)."""
    norm_mode = (mode or "fullscreen").strip().lower()
    if norm_mode not in CAPTURE_MODES:
        raise ValueError(f"mode must be one of: {', '.join(CAPTURE_MODES)}")

    env = resolve_desktop_env()
    if not has_display(env):
        raise RuntimeError(
            "No active desktop display found (WAYLAND_DISPLAY / DISPLAY unset and no live user session detected)."
        )

    backends = detect_screen_backends()
    if not backends:
        raise RuntimeError(
            "No native screenshot tool installed (checked: spectacle, grim, gnome-screenshot, scrot, maim, import)."
        )

    captures_dir = Path(captures_dir).resolve()
    captures_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S") + f"-{int(time.time() * 1000) % 1000:03d}"
    raw_png = captures_dir / f"screen-{stamp}.png"

    errors: list[str] = []
    used_backend: str | None = None

    for b in backends:
        bid = b["id"]
        cmd: list[str]
        if bid == "spectacle":
            flag = {"fullscreen": "-f", "current": "-m", "active_window": "-a"}[norm_mode]
            cmd = [b["path"], "-b", "-n", flag, "-o", str(raw_png)]
            if delay_ms > 0:
                cmd.extend(["-d", str(min(10_000, int(delay_ms)))])
        elif bid == "grim":
            cmd = [b["path"], str(raw_png)]
        elif bid == "gnome-screenshot":
            cmd = [b["path"], "-f", str(raw_png)]
            if norm_mode == "active_window":
                cmd.insert(1, "-w")
        elif bid == "ffmpeg":
            disp = env.get("DISPLAY")
            if not disp:
                errors.append("ffmpeg: DISPLAY not set")
                continue
            cmd = [b["path"], "-y", "-loglevel", "error", "-f", "x11grab", "-i", f"{disp}.0+0,0", "-frames:v", "1", str(raw_png)]
        elif bid == "xwd":
            disp = env.get("DISPLAY")
            conv = shutil.which("convert")
            if not disp or not conv:
                errors.append("xwd: DISPLAY or convert unavailable")
                continue
            try:
                xwd_p = subprocess.run([b["path"], "-root", "-silent"], env=env, capture_output=True, timeout=15)
                if xwd_p.returncode == 0 and xwd_p.stdout:
                    subprocess.run([conv, "xwd:-", str(raw_png)], input=xwd_p.stdout, env=env, capture_output=True, timeout=15)
                if _valid_png(raw_png):
                    used_backend = bid
                    break
                errors.append("xwd: invalid output")
                raw_png.unlink(missing_ok=True)
            except (OSError, subprocess.TimeoutExpired) as e:
                errors.append(f"xwd: {e}")
                raw_png.unlink(missing_ok=True)
            continue
        elif bid == "scrot":
            cmd = [b["path"], str(raw_png)]
            if norm_mode == "active_window":
                cmd.insert(1, "-u")
        elif bid == "maim":
            cmd = [b["path"], str(raw_png)]
        elif bid == "import":
            cmd = [b["path"], "-window", "root", str(raw_png)]
        else:
            continue

        try:
            proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=15)
            if proc.returncode == 0 and _valid_png(raw_png):
                used_backend = bid
                break
            err = (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip()[:200]
            errors.append(f"{bid}: {err}")
            raw_png.unlink(missing_ok=True)
        except (OSError, subprocess.TimeoutExpired) as e:
            errors.append(f"{bid}: {e}")
            raw_png.unlink(missing_ok=True)

    if not used_backend or not raw_png.is_file():
        raise RuntimeError("Screen capture failed — " + "; ".join(errors))

    # Downscale wide captures to JPEG for crisp, fast local VLM vision inference
    final_path = raw_png
    media_type = "image/png"
    jpg_path = captures_dir / f"screen-{stamp}.jpg"
    if _downscale_to_jpeg(raw_png, jpg_path, max_width=MAX_VISION_WIDTH):
        raw_png.unlink(missing_ok=True)
        final_path = jpg_path
        media_type = "image/jpeg"

    w, h = _probe_dimensions(final_path)
    size = final_path.stat().st_size
    _prune_captures(captures_dir)

    return {
        "filename": final_path.name,
        "path": str(final_path),
        "url": f"/api/screen/captures/{final_path.name}",
        "media_type": media_type,
        "width": w,
        "height": h,
        "bytes": size,
        "mode": norm_mode,
        "backend": used_backend,
        "captured_at": time.time(),
    }


def capture_to_data_url(captures_dir: Path, filename: str) -> str:
    """Safely load a saved capture filename and encode it as a data: URL for VLM vision."""
    clean = Path(filename or "").name
    if not clean or not re.match(r"^[A-Za-z0-9_.-]+\.(png|jpg|jpeg|webp)$", clean, re.IGNORECASE):
        raise ValueError("Invalid capture filename.")
    root = Path(captures_dir).resolve()
    fp = (root / clean).resolve()
    if not fp.is_relative_to(root) or not fp.is_file():
        raise ValueError(f"Capture not found: {clean}")
    ext = fp.suffix.lower()
    mime = "image/jpeg" if ext in (".jpg", ".jpeg") else ("image/webp" if ext == ".webp" else "image/png")
    b64 = base64.b64encode(fp.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


# --------------------------------------------------------------------------
# Desktop ping & interactive KDE/Wayland action notifications
# --------------------------------------------------------------------------

_SOUND_CANDIDATES = (
    "/usr/share/sounds/freedesktop/stereo/message-new-instant.oga",
    "/usr/share/sounds/freedesktop/stereo/complete.oga",
    "/usr/share/sounds/freedesktop/stereo/bell.oga",
)
_ACTIVE_PING_TASKS: set[asyncio.Task] = set()


def play_ping_sound(env: dict[str, str] | None = None) -> bool:
    """Play a gentle native desktop alert chime non-blockingly via PipeWire/Pulse/Canberra."""
    run_env = env if env is not None else resolve_desktop_env()
    sound_file = next((p for p in _SOUND_CANDIDATES if Path(p).is_file()), None)
    if sound_file:
        for player in ("pw-play", "paplay"):
            bin_path = shutil.which(player)
            if bin_path:
                try:
                    subprocess.Popen(
                        [bin_path, sound_file],
                        env=run_env,
                        stdin=subprocess.DEVNULL,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        start_new_session=True,
                    )
                    return True
                except OSError:
                    continue
    canberra = shutil.which("canberra-gtk-play")
    if canberra:
        try:
            subprocess.Popen(
                [canberra, "-i", "message-new-instant"],
                env=run_env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
            return True
        except OSError:
            pass
    return False


def _prompt_kdialog_reply(title: str, preview: str, env: dict[str, str]) -> str | None:
    """Open a native KDE kdialog input box so the user can reply right from the desktop."""
    kdialog = shutil.which("kdialog")
    if not kdialog:
        return None
    snippet = (preview or "").strip().replace("\n", " ")
    if len(snippet) > 220:
        snippet = snippet[:220] + "…"
    prompt = f"{title}\n\n{snippet}\n\nYour reply to Kitsune:" if snippet else f"{title}\n\nYour reply to Kitsune:"
    try:
        proc = subprocess.run(
            [kdialog, "--title", "🦊 Quick Reply to Kitsune", "--inputbox", prompt, ""],
            env=env,
            capture_output=True,
            text=True,
            timeout=300,
        )
        if proc.returncode == 0:
            text = (proc.stdout or "").strip()
            return text or None
    except (OSError, subprocess.TimeoutExpired):
        pass
    return None


def dispatch_desktop_ping(
    title: str,
    body: str,
    *,
    open_url: str = "",
    icon_path: Path | None = None,
    urgency: str = "normal",
    play_sound: bool = True,
    allow_reply: bool = True,
    on_open: Callable[[], Awaitable[None] | None] | None = None,
    on_reply: Callable[[str], Awaitable[None] | None] | None = None,
    on_dismiss: Callable[[], Awaitable[None] | None] | None = None,
    event_loop: asyncio.AbstractEventLoop | None = None,
) -> dict[str, Any]:
    """Send a native desktop notification with clickable action buttons (non-blocking).

    Spawns a background task watching `notify-send --action=... --wait` so clicking:
    - notification body / "Open in Kitsune" opens `open_url` in the browser
    - "Quick Reply" opens a native `kdialog` prompt and sends the reply straight to Kitsune
    - "Dismiss" calls `on_dismiss`
    """
    env = resolve_desktop_env()
    notify_bin = shutil.which("notify-send")
    if not notify_bin or not has_display(env):
        return {
            "delivered": False,
            "reason": "notify-send unavailable or no active desktop session",
        }

    norm_urgency = urgency if urgency in ("low", "normal", "critical") else "normal"
    clean_title = (title or "🦊 Kitsune").strip()[:140]
    clean_body = (body or "").strip()[:500]

    cmd = [
        notify_bin,
        "-a", "Kitsune",
        "-u", norm_urgency,
        "-c", "im.received",
        "-h", "string:desktop-entry:kitsune",
    ]
    if icon_path and Path(icon_path).is_file():
        cmd.extend(["-i", str(icon_path)])
    else:
        cmd.extend(["-i", "kitsune"])

    has_actions = bool(open_url or on_open or (allow_reply and on_reply and shutil.which("kdialog")) or on_dismiss)
    if has_actions:
        if open_url or on_open:
            cmd.extend(["-A", "default=Open in Kitsune"])
            cmd.extend(["-A", "open=Open in Kitsune"])
        if allow_reply and on_reply and shutil.which("kdialog"):
            cmd.extend(["-A", "reply=Quick Reply"])
        cmd.extend(["-A", "dismiss=Dismiss"])

    cmd.extend([clean_title, clean_body])

    if play_sound:
        play_ping_sound(env)

    async def _watch() -> None:
        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                env=env,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            try:
                # Wait up to 30 minutes for user action before detaching cleanly
                out, _ = await asyncio.wait_for(proc.communicate(), timeout=1800)
            except asyncio.TimeoutError:
                proc.terminate()
                return
            chosen = (out or b"").decode(errors="replace").strip()
            if chosen in ("default", "open"):
                if on_open:
                    res = on_open()
                    if asyncio.iscoroutine(res):
                        await res
                if open_url:
                    try:
                        await asyncio.to_thread(open_on_desktop, open_url)
                    except Exception as e:  # noqa: BLE001
                        print(f"[desktop-ping] open_on_desktop failed: {e}")
            elif chosen == "reply" and on_reply:
                reply_text = await asyncio.to_thread(_prompt_kdialog_reply, clean_title, clean_body, env)
                if reply_text:
                    res = on_reply(reply_text)
                    if asyncio.iscoroutine(res):
                        await res
            elif chosen == "dismiss" and on_dismiss:
                res = on_dismiss()
                if asyncio.iscoroutine(res):
                    await res
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001
            print(f"[desktop-ping] watcher error: {e}")

    def _schedule_on(lp: asyncio.AbstractEventLoop) -> None:
        task = lp.create_task(_watch())
        _ACTIVE_PING_TASKS.add(task)
        task.add_done_callback(_ACTIVE_PING_TASKS.discard)

    target_loop = event_loop
    if target_loop is None:
        try:
            target_loop = asyncio.get_running_loop()
        except RuntimeError:
            target_loop = None

    if target_loop is not None and not target_loop.is_closed():
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is target_loop:
            _schedule_on(target_loop)
        else:
            target_loop.call_soon_threadsafe(_schedule_on, target_loop)
    else:
        # Fallback if no asyncio loop is running: fire non-blocking notification
        fire_cmd = [
            notify_bin, "-a", "Kitsune", "-u", norm_urgency,
            "-c", "im.received", "-h", "string:desktop-entry:kitsune",
            "-i", str(icon_path) if (icon_path and Path(icon_path).is_file()) else "kitsune",
            clean_title, clean_body,
        ]
        subprocess.Popen(
            fire_cmd,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )

    return {
        "delivered": True,
        "backend": "notify-send",
        "actions": has_actions,
        "sound": bool(play_sound),
        "display": env.get("WAYLAND_DISPLAY") or env.get("DISPLAY"),
    }
