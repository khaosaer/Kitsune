"""Procedural skills store (SKILL.md format), ported from Rhodes.Core/Skills.

Each skill lives in <data_dir>/skills/<name>/SKILL.md with frontmatter
(`name`, `description`) and optional `references/`, `templates/`, `scripts/`
supporting files. Archiving moves a skill into `.archive/` instead of deleting.
"""
from __future__ import annotations

import json
import re
import secrets
import shutil
import threading
import time
from pathlib import Path
from typing import Any

SKILL_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9-]{1,47}$")
SUPPORT_DIRS = ("references", "templates", "scripts")
MAX_DESC_CHARS = 200
MAX_CONTENT_CHARS = 12_000


def _parse_frontmatter(text: str) -> tuple[str, str]:
    normalized = text.replace("\r\n", "\n")
    if not normalized.startswith("---\n"):
        return "", normalized.strip()
    end = normalized.find("\n---", 4)
    if end < 0:
        return "", normalized.strip()
    header = normalized[4:end]
    desc = ""
    for line in header.splitlines():
        s = line.strip()
        if s.startswith("description:"):
            desc = s[len("description:"):].strip().strip('"').strip("'")
            break
    body = normalized[end + 4:].strip()
    return desc, body


def _build_skill_md(name: str, description: str, content: str) -> str:
    safe_desc = description.strip().replace("\n", " ").replace('"', "'")
    return f'---\nname: {name}\ndescription: "{safe_desc}"\n---\n\n{content.strip()}\n'


class SkillStore:
    def __init__(self, root: Path):
        self.root = Path(root)
        self._lock = threading.Lock()
        self.root.mkdir(parents=True, exist_ok=True)
        readme = self.root / "README.md"
        if not readme.exists():
            readme.write_text(
                "# Kitsune Skills\n\n"
                "Each folder is one reusable skill (`SKILL.md` with YAML frontmatter "
                "`name` and `description`, plus optional `references/`, `templates/`, "
                "and `scripts/` files). Archived skills move to `.archive/`.\n",
                encoding="utf-8",
            )

    @staticmethod
    def is_valid_name(name: str) -> bool:
        return bool(SKILL_NAME_RE.match(name or ""))

    @staticmethod
    def validate(name: str, description: str, content: str) -> None:
        if not SkillStore.is_valid_name(name):
            raise ValueError(
                f"Invalid skill name '{name}': use lowercase letters, digits, and dashes (2-48 chars)."
            )
        desc = (description or "").strip()
        if not desc or len(desc) > MAX_DESC_CHARS or "\n" in desc:
            raise ValueError(
                f"Description must be a single line of 1-{MAX_DESC_CHARS} characters."
            )
        body = (content or "").strip()
        if not body or len(body) > MAX_CONTENT_CHARS:
            raise ValueError(
                f"Skill content must be 1-{MAX_CONTENT_CHARS} characters."
            )

    def _skill_file(self, name: str) -> Path:
        return self.root / name / "SKILL.md"

    def _usage_file(self) -> Path:
        return self.root / ".usage.json"

    def _read_usage(self) -> dict:
        p = self._usage_file()
        if not p.exists():
            return {}
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (json.JSONDecodeError, OSError):
            return {}

    def _write_usage(self, usage: dict) -> None:
        try:
            self._usage_file().write_text(json.dumps(usage, indent=2), encoding="utf-8")
        except OSError:
            pass

    def _resolve_support(self, name: str, rel_path: str) -> Path | None:
        if not self.is_valid_name(name) or not rel_path:
            return None
        norm = rel_path.replace("\\", "/").strip().lstrip("/")
        parts = norm.split("/")
        if not parts or parts[0] not in SUPPORT_DIRS:
            return None
        if any(p in ("", ".", "..") for p in parts):
            return None
        skill_dir = (self.root / name).resolve()
        full = (skill_dir / norm).resolve()
        if not full.is_relative_to(skill_dir):
            return None
        return full

    def _list_support(self, name: str) -> list[str]:
        skill_dir = self.root / name
        found: list[str] = []
        for sub in SUPPORT_DIRS:
            d = skill_dir / sub
            if d.is_dir():
                for fp in sorted(d.rglob("*")):
                    if fp.is_file():
                        found.append(fp.relative_to(skill_dir).as_posix())
        return sorted(found)

    def list(self) -> list[dict]:
        with self._lock:
            usage = self._read_usage()
            out: list[dict] = []
            for entry in sorted(self.root.iterdir(), key=lambda p: p.name):
                if not entry.is_dir() or not self.is_valid_name(entry.name):
                    continue
                sf = entry / "SKILL.md"
                if not sf.is_file():
                    continue
                try:
                    desc, _ = _parse_frontmatter(sf.read_text(encoding="utf-8"))
                    mtime = sf.stat().st_mtime
                except OSError:
                    continue
                u = usage.get(entry.name) or {}
                out.append({
                    "name": entry.name,
                    "description": desc,
                    "updated_at": mtime,
                    "views": int(u.get("views", 0)),
                    "last_viewed_at": u.get("last_viewed_at"),
                    "support_files": self._list_support(entry.name),
                })
            return out

    def read(self, name: str, record_view: bool = False) -> dict | None:
        with self._lock:
            if not self.is_valid_name(name):
                return None
            sf = self._skill_file(name)
            if not sf.is_file():
                return None
            desc, body = _parse_frontmatter(sf.read_text(encoding="utf-8"))
            support = self._list_support(name)
            if record_view:
                usage = self._read_usage()
                prev = usage.get(name) or {}
                usage[name] = {
                    "views": int(prev.get("views", 0)) + 1,
                    "last_viewed_at": time.time(),
                }
                self._write_usage(usage)
            return {
                "name": name,
                "description": desc,
                "content": body,
                "support_files": support,
                "updated_at": sf.stat().st_mtime,
            }

    def read_support(self, name: str, rel_path: str) -> str | None:
        with self._lock:
            full = self._resolve_support(name, rel_path)
            if full is None or not full.is_file():
                return None
            return full.read_text(encoding="utf-8", errors="replace")

    def save(self, name: str, description: str, content: str) -> dict:
        self.validate(name, description, content)
        with self._lock:
            folder = self.root / name
            folder.mkdir(parents=True, exist_ok=True)
            sf = folder / "SKILL.md"
            sf.write_text(_build_skill_md(name, description, content), encoding="utf-8")
            return {
                "name": name,
                "description": description.strip(),
                "content": content.strip(),
                "support_files": self._list_support(name),
                "updated_at": sf.stat().st_mtime,
            }

    def save_support(self, name: str, rel_path: str, content: str) -> str:
        with self._lock:
            if not self._skill_file(name).is_file():
                raise ValueError(f"Skill '{name}' does not exist.")
            full = self._resolve_support(name, rel_path)
            if full is None:
                raise ValueError(
                    "Support file path must start with references/, templates/, or scripts/."
                )
            full.parent.mkdir(parents=True, exist_ok=True)
            full.write_text(content, encoding="utf-8")
            return rel_path

    def archive(self, name: str) -> bool:
        with self._lock:
            if not self.is_valid_name(name):
                return False
            folder = self.root / name
            if not folder.is_dir():
                return False
            arch_dir = self.root / ".archive"
            arch_dir.mkdir(parents=True, exist_ok=True)
            stamp = time.strftime("%Y%m%d-%H%M%S")
            dest = arch_dir / f"{name}-{stamp}"
            if dest.exists():
                dest = arch_dir / f"{name}-{stamp}-{int(time.time() * 1000) % 1000}"
            shutil.move(str(folder), str(dest))
            return True

    def build_index(self) -> str:
        skills = self.list()
        if not skills:
            return ""
        lines = [
            "## Your skills",
            "Reusable how-to guides saved for recurring tasks. When a task matches one, "
            "read it with `skill_view` before starting; create or update guides with `skill_manage`.",
        ]
        for s in skills:
            lines.append(f"- {s['name']}: {s['description']}")
        return "\n".join(lines)

    # -- skill learning proposals (Rhodes.Core/Skills) ----------------------
    def _proposals_file(self) -> Path:
        return self.root / ".proposals.json"

    def _read_proposals(self) -> list[dict[str, Any]]:
        p = self._proposals_file()
        if not p.exists():
            return []
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
        except (json.JSONDecodeError, OSError):
            return []

    def _write_proposals(self, items: list[dict[str, Any]]) -> None:
        p = self._proposals_file()
        tmp = p.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(p)

    def list_proposals(self) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(x) for x in self._read_proposals()]

    def get_proposal(self, proposal_id: str) -> dict[str, Any] | None:
        with self._lock:
            for item in self._read_proposals():
                if item.get("id") == proposal_id:
                    return dict(item)
            return None

    def add_proposal(
        self,
        name: str,
        description: str,
        content: str,
        action: str = "create",
        reason: str = "",
        evidence: list[str] | None = None,
        source_conv_id: int | None = None,
    ) -> dict[str, Any]:
        self.validate(name, description, content)
        norm_action = "update" if action == "update" or self._skill_file(name).is_file() else "create"
        with self._lock:
            items = self._read_proposals()
            # Replace an existing pending proposal for the same skill name to avoid duplicates
            items = [x for x in items if x.get("name") != name]
            entry: dict[str, Any] = {
                "id": secrets.token_hex(6),
                "name": name,
                "action": norm_action,
                "description": description.strip(),
                "content": content.strip(),
                "reason": (reason or "").strip(),
                "evidence": [str(e) for e in (evidence or [])][:8],
                "source_conv_id": source_conv_id,
                "created_at": time.time(),
                "verification": None,
            }
            items.insert(0, entry)
            self._write_proposals(items[:30])
            return dict(entry)

    def set_proposal_verification(self, proposal_id: str, verification: dict[str, Any]) -> bool:
        with self._lock:
            items = self._read_proposals()
            found = False
            for item in items:
                if item.get("id") == proposal_id:
                    item["verification"] = verification
                    found = True
                    break
            if found:
                self._write_proposals(items)
            return found

    def accept_proposal(self, proposal_id: str) -> dict[str, Any]:
        prop = self.get_proposal(proposal_id)
        if not prop:
            raise ValueError(f"Proposal '{proposal_id}' not found.")
        saved = self.save(prop["name"], prop["description"], prop["content"])
        self.reject_proposal(proposal_id)
        return saved

    def reject_proposal(self, proposal_id: str) -> bool:
        with self._lock:
            items = self._read_proposals()
            kept = [x for x in items if x.get("id") != proposal_id]
            if len(kept) == len(items):
                return False
            self._write_proposals(kept)
            return True
