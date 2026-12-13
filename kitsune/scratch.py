"""Scratch chat personas (throwaway sandbox chat without memory or tools).

Ported from Rhodes.Core/Scratch. Personas persist in `<data_dir>/scratch-personas.json`.
"""
from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

DEFAULT_PERSONAS: list[dict[str, Any]] = [
    {
        "name": "Blank Slate",
        "system_prompt": "You are a helpful, direct AI assistant.",
        "temperature": 0.7,
        "thinking": "light",
    },
    {
        "name": "Code Reviewer",
        "system_prompt": "You are a sharp senior engineer doing a concise code review. Point out real bugs, edge cases, and simpler designs first.",
        "temperature": 0.2,
        "thinking": "code",
    },
    {
        "name": "Creative Writer",
        "system_prompt": "You are an evocative, vivid writer with crisp pacing and strong character voice.",
        "temperature": 0.95,
        "thinking": "off",
    },
]


class ScratchPersonaStore:
    def __init__(self, data_dir: Path):
        self.path = Path(data_dir) / "scratch-personas.json"
        self._lock = threading.Lock()

    def list_personas(self) -> list[dict[str, Any]]:
        with self._lock:
            if not self.path.exists():
                return [dict(p) for p in DEFAULT_PERSONAS]
            try:
                raw = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(raw, list):
                    return raw
            except (json.JSONDecodeError, OSError):
                pass
            return [dict(p) for p in DEFAULT_PERSONAS]

    def _write(self, items: list[dict[str, Any]]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8")

    def save(
        self,
        name: str,
        system_prompt: str,
        temperature: float = 0.7,
        thinking: str = "auto",
    ) -> list[dict[str, Any]]:
        clean = (name or "").strip()
        if not clean or len(clean) > 60:
            raise ValueError("Persona name must be 1-60 characters.")
        temp = max(0.0, min(2.0, float(temperature)))
        entry = {
            "name": clean,
            "system_prompt": (system_prompt or "").strip(),
            "temperature": round(temp, 2),
            "thinking": (thinking or "auto").strip().lower(),
        }
        items = self.list_personas()
        with self._lock:
            updated = False
            for i, p in enumerate(items):
                if p.get("name", "").lower() == clean.lower():
                    items[i] = entry
                    updated = True
                    break
            if not updated:
                items.append(entry)
            self._write(items)
        return items

    def delete(self, name: str) -> list[dict[str, Any]]:
        items = self.list_personas()
        with self._lock:
            kept = [
                p for p in items
                if p.get("name", "").lower() != (name or "").strip().lower()
            ]
            if len(kept) == len(items):
                raise ValueError(f"Persona '{name}' not found.")
            self._write(kept)
        return kept
