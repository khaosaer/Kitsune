"""Configuration: defaults < config.toml < config.local.toml < data/settings.json."""
from __future__ import annotations

import json
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Maps nested TOML [section].key pairs onto flat Config attributes.
_SECTION_MAP: dict[str, dict[str, str]] = {
    "server": {
        "host": "host",
        "port": "port",
        "data_dir": "data_dir",
    },
    "security": {
        "allow_localhost": "allow_localhost",
        "access_token": "access_token",
    },
    "engine": {
        "base_url": "engine_base_url",
        "model": "engine_model",
        "api_key": "engine_api_key",
    },
    "context": {
        "compact_after_tokens": "compact_after_tokens",
        "keep_recent_messages": "keep_recent_messages",
        "optimize_mode": "optimize_mode",
    },
    "memory": {
        "extraction": "memory_extraction",
    },
    "tools": {
        "auto_approve": "auto_approve",
        "max_tool_rounds": "max_tool_rounds",
    },
}


@dataclass
class Config:
    host: str = "127.0.0.1"
    port: int = 8157
    engine_base_url: str = "http://localhost:8080/v1"  # PolyStrata default
    engine_model: str = ""          # empty = first model reported by /v1/models
    engine_api_key: str = ""
    data_dir: Path = field(default_factory=lambda: ROOT / "data")
    compact_after_tokens: int = 22_000   # keep local KV-cache fast & lean
    keep_recent_messages: int = 6
    optimize_mode: str = "balanced"      # balanced | aggressive | off
    memory_extraction: bool = True
    auto_approve: bool = False
    max_tool_rounds: int = 100
    allow_localhost: bool = True    # allow loopback without token (like Rhodes Security:AllowLocalhost)
    access_token: str = ""          # empty = generated into data/access-token.txt


def _assign(cfg: Config, attr: str, value) -> None:
    if not hasattr(cfg, attr) or value is None:
        return
    if attr == "data_dir":
        p = Path(str(value)).expanduser()
        if not p.is_absolute():
            p = (ROOT / p).resolve()
        cfg.data_dir = p
    elif attr == "max_tool_rounds":
        try:
            n = int(value)
        except (TypeError, ValueError):
            n = 100
        cfg.max_tool_rounds = max(1, min(250, n))
    elif attr in ("port", "compact_after_tokens", "keep_recent_messages"):
        setattr(cfg, attr, int(value))
    elif attr in ("memory_extraction", "auto_approve", "allow_localhost"):
        setattr(cfg, attr, bool(value))
    else:
        text = str(value).strip()
        # Never let a blank runtime override clobber a required non-empty URL/host
        if attr in ("engine_base_url", "host") and not text:
            return
        setattr(cfg, attr, text)


def _apply(d: dict, cfg: Config) -> None:
    if not isinstance(d, dict):
        return
    for k, v in d.items():
        if isinstance(v, dict):
            mapping = _SECTION_MAP.get(k)
            if mapping:
                for sub_k, sub_v in v.items():
                    target = mapping.get(sub_k)
                    if target and not isinstance(sub_v, dict):
                        _assign(cfg, target, sub_v)
        elif hasattr(cfg, k):
            _assign(cfg, k, v)


def load_config(root: Path | None = None) -> Config:
    base = root or ROOT
    cfg = Config(data_dir=base / "data")
    for name in ("config.toml", "config.local.toml"):
        p = base / name
        if p.exists():
            with open(p, "rb") as f:
                _apply(tomllib.load(f), cfg)
    sp = cfg.data_dir / "settings.json"
    if sp.exists():
        try:
            on_disk = json.loads(sp.read_text(encoding="utf-8"))
            if isinstance(on_disk, dict):
                # Apply engine/security/runtime overrides saved by the UI settings panel.
                _apply(on_disk, cfg)
        except (json.JSONDecodeError, OSError):
            pass
    return cfg
