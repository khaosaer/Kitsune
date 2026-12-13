"""Compatibility facade delegating screen capture to `kitsune.desktop`."""
from __future__ import annotations

from pathlib import Path

from .desktop import capture_screen, latest_capture


def take_screenshot(dest_dir: Path, mode: str = "fullscreen") -> tuple[bool, str, str]:
    """Capture one screenshot into *dest_dir*; returns (ok, path_or_error, backend)."""
    try:
        cap = capture_screen(dest_dir, mode=mode)
        return True, cap["path"], cap["backend"]
    except (ValueError, RuntimeError) as e:
        return False, str(e), ""


def latest_screenshot(dest_dir: Path) -> Path | None:
    return latest_capture(dest_dir)
