"""UI-editable settings persisted to <data_dir>/settings.json."""
from __future__ import annotations

import copy
import json
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SETTINGS_PATH = ROOT / "data" / "settings.json"

MAX_TOOL_ROUNDS_MIN = 1
MAX_TOOL_ROUNDS_MAX = 250
MAX_TOOL_ROUNDS_DEFAULT = 100


def clamp_tool_rounds(value, default: int = MAX_TOOL_ROUNDS_DEFAULT) -> int:
    try:
        n = int(value)
    except (TypeError, ValueError):
        n = default
    return max(MAX_TOOL_ROUNDS_MIN, min(MAX_TOOL_ROUNDS_MAX, n))


DEFAULTS: dict = {
    "persona": "",
    "instructions": "",
    "auto_approve": False,
    "max_tool_rounds": MAX_TOOL_ROUNDS_DEFAULT,
    "optimize_mode": "balanced",
    "thinking_default": "auto",
    "review_mode": "off",
    "transcribe_command": "",
    "allow_localhost": True,
    "engine_base_url": "",
    "engine_model": "",
    "engine_api_key": "",
    "autonomy": {
        "enabled": False,
        "interval_minutes": 15,
        "notify_desktop": True,
        "ping_sound": True,
        "save_card": False,
        "proactive_prompt": (
            "You are running a proactive autonomous check-in — the user has NOT "
            "messaged you. Review your long-term memory and recent conversation "
            "for anything pending or noteworthy. If something is genuinely useful, "
            "do it with your tools and tell the user briefly. Otherwise send a "
            "short, warm greeting or one interesting observation (max 3 sentences). "
            "Approvals are pre-granted; act freely but never do anything destructive."
        ),
    },
}

_lock = threading.Lock()


def _path_for(data_dir: Path | None) -> Path:
    return (data_dir / "settings.json") if data_dir is not None else DEFAULT_SETTINGS_PATH


def load(data_dir: Path | None = None) -> dict:
    settings = copy.deepcopy(DEFAULTS)
    path = _path_for(data_dir)
    if path.exists():
        try:
            on_disk = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(on_disk, dict):
                for k, v in on_disk.items():
                    if k == "autonomy" and isinstance(v, dict):
                        settings["autonomy"].update(v)
                    else:
                        settings[k] = v
        except (json.JSONDecodeError, OSError):
            pass
    settings["max_tool_rounds"] = clamp_tool_rounds(settings.get("max_tool_rounds"))
    if settings.get("optimize_mode") not in ("balanced", "aggressive", "off"):
        settings["optimize_mode"] = "balanced"
    return settings


def save(settings: dict, data_dir: Path | None = None) -> None:
    path = _path_for(data_dir)
    with _lock:
        path.parent.mkdir(parents=True, exist_ok=True)
        # Preserve every known key cleanly without dropping runtime overrides.
        payload = copy.deepcopy(DEFAULTS)
        for k, v in settings.items():
            if k == "autonomy" and isinstance(v, dict):
                payload["autonomy"].update(v)
            else:
                payload[k] = v
        payload["auto_approve"] = bool(payload.get("auto_approve", False))
        payload["allow_localhost"] = bool(payload.get("allow_localhost", True))
        payload["max_tool_rounds"] = clamp_tool_rounds(payload.get("max_tool_rounds"))
        if payload.get("optimize_mode") not in ("balanced", "aggressive", "off"):
            payload["optimize_mode"] = "balanced"
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)


def update(patch: dict, data_dir: Path | None = None) -> dict:
    settings = load(data_dir)
    for k, v in patch.items():
        if k == "autonomy" and isinstance(v, dict):
            settings["autonomy"].update(v)
        else:
            settings[k] = v
    settings["max_tool_rounds"] = clamp_tool_rounds(settings.get("max_tool_rounds"))
    save(settings, data_dir)
    return settings
