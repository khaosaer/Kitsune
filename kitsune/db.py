"""SQLite storage: conversations, messages, memories (+ undo history), todos, approvals, triggers, cards."""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS conversations (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  title TEXT NOT NULL DEFAULT 'New chat',
  summary TEXT NOT NULL DEFAULT '',
  pinned INTEGER NOT NULL DEFAULT 0,
  title_manual INTEGER NOT NULL DEFAULT 0,
  created_at REAL NOT NULL,
  updated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS messages (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  conv_id INTEGER NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
  role TEXT NOT NULL,                 -- user | assistant | tool
  content TEXT NOT NULL DEFAULT '',
  reasoning TEXT NOT NULL DEFAULT '',
  tool_calls TEXT NOT NULL DEFAULT '',  -- JSON array
  tool_call_id TEXT NOT NULL DEFAULT '',
  name TEXT NOT NULL DEFAULT '',
  compacted INTEGER NOT NULL DEFAULT 0,
  created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_messages_conv ON messages(conv_id, id);
CREATE TABLE IF NOT EXISTS memories (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  text TEXT NOT NULL,
  kind TEXT NOT NULL DEFAULT 'fact',   -- fact | pref | auto
  created_at REAL NOT NULL,
  last_used_at REAL NOT NULL DEFAULT 0,
  use_count INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS memory_history (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  memory_id INTEGER NOT NULL,
  action TEXT NOT NULL,                -- update | delete
  prev_text TEXT NOT NULL,
  prev_kind TEXT NOT NULL DEFAULT 'fact',
  created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS approvals (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  conv_id INTEGER NOT NULL,
  tool TEXT NOT NULL,
  args TEXT NOT NULL DEFAULT '{}',
  status TEXT NOT NULL DEFAULT 'pending',  -- pending|approved|rejected|expired
  reason TEXT NOT NULL DEFAULT '',
  created_at REAL NOT NULL,
  decided_at REAL
);
CREATE TABLE IF NOT EXISTS todos (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  conv_id INTEGER NOT NULL,
  text TEXT NOT NULL,
  done INTEGER NOT NULL DEFAULT 0,
  created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS triggers (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  name TEXT NOT NULL,
  command TEXT NOT NULL,
  interval_s INTEGER NOT NULL DEFAULT 3600,
  enabled INTEGER NOT NULL DEFAULT 1,
  last_run REAL NOT NULL DEFAULT 0,
  last_status TEXT NOT NULL DEFAULT '',
  last_output TEXT NOT NULL DEFAULT '',
  mode TEXT NOT NULL DEFAULT 'command',
  config TEXT NOT NULL DEFAULT '{}',
  cursor TEXT NOT NULL DEFAULT '',
  last_state TEXT NOT NULL DEFAULT '',
  action TEXT NOT NULL DEFAULT 'card',
  wake_prompt TEXT NOT NULL DEFAULT '',
  check_on_wake INTEGER NOT NULL DEFAULT 1
);
CREATE TABLE IF NOT EXISTS cards (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  trigger_id INTEGER,
  title TEXT NOT NULL,
  body TEXT NOT NULL DEFAULT '',
  conv_id INTEGER,
  created_at REAL NOT NULL,
  read INTEGER NOT NULL DEFAULT 0
);
"""


class DB:
    def __init__(self, path: Path):
        self.path = str(path)
        self.lock = threading.Lock()
        self.conn = sqlite3.connect(self.path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        with self.lock:
            self.conn.execute("PRAGMA journal_mode=WAL")
            self.conn.execute("PRAGMA foreign_keys=ON")
            self.conn.executescript(SCHEMA)
            self._migrate()
            self.conn.commit()

    def _migrate(self) -> None:
        cols = {r["name"] for r in self.conn.execute("PRAGMA table_info(conversations)")}
        if "summary" not in cols:
            self.conn.execute("ALTER TABLE conversations ADD COLUMN summary TEXT NOT NULL DEFAULT ''")
        if "pinned" not in cols:
            self.conn.execute("ALTER TABLE conversations ADD COLUMN pinned INTEGER NOT NULL DEFAULT 0")
        if "title_manual" not in cols:
            self.conn.execute("ALTER TABLE conversations ADD COLUMN title_manual INTEGER NOT NULL DEFAULT 0")
        cols = {r["name"] for r in self.conn.execute("PRAGMA table_info(messages)")}
        if "compacted" not in cols:
            self.conn.execute("ALTER TABLE messages ADD COLUMN compacted INTEGER NOT NULL DEFAULT 0")
        cols = {r["name"] for r in self.conn.execute("PRAGMA table_info(triggers)")}
        if "mode" not in cols:
            self.conn.execute("ALTER TABLE triggers ADD COLUMN mode TEXT NOT NULL DEFAULT 'command'")
        if "config" not in cols:
            self.conn.execute("ALTER TABLE triggers ADD COLUMN config TEXT NOT NULL DEFAULT '{}'")
        if "cursor" not in cols:
            self.conn.execute("ALTER TABLE triggers ADD COLUMN cursor TEXT NOT NULL DEFAULT ''")
        if "last_state" not in cols:
            self.conn.execute("ALTER TABLE triggers ADD COLUMN last_state TEXT NOT NULL DEFAULT ''")
        if "action" not in cols:
            self.conn.execute("ALTER TABLE triggers ADD COLUMN action TEXT NOT NULL DEFAULT 'card'")
        if "wake_prompt" not in cols:
            self.conn.execute("ALTER TABLE triggers ADD COLUMN wake_prompt TEXT NOT NULL DEFAULT ''")
        if "check_on_wake" not in cols:
            self.conn.execute("ALTER TABLE triggers ADD COLUMN check_on_wake INTEGER NOT NULL DEFAULT 1")
        cols = {r["name"] for r in self.conn.execute("PRAGMA table_info(cards)")}
        if "conv_id" not in cols:
            self.conn.execute("ALTER TABLE cards ADD COLUMN conv_id INTEGER")

    def close(self) -> None:
        with self.lock:
            self.conn.close()

    def backup(self, backups_dir: Path, keep: int = 5) -> Path | None:
        """Create a safe online SQLite backup (Rhodes-style startup backup)."""
        try:
            backups_dir.mkdir(parents=True, exist_ok=True)
            stamp = time.strftime("%Y%m%d-%H%M%S")
            dest = backups_dir / f"kitsune-{stamp}.db"
            with self.lock:
                dst_conn = sqlite3.connect(str(dest))
                try:
                    self.conn.backup(dst_conn)
                finally:
                    dst_conn.close()
            existing = sorted(backups_dir.glob("kitsune-*.db"))
            for old in existing[:-keep]:
                try:
                    old.unlink()
                except OSError:
                    pass
            return dest
        except Exception:
            return None

    # -- low level ---------------------------------------------------------
    def all(self, sql: str, args=()) -> list[dict]:
        with self.lock:
            rows = self.conn.execute(sql, args).fetchall()
        return [dict(r) for r in rows]

    def one(self, sql: str, args=()) -> dict | None:
        with self.lock:
            row = self.conn.execute(sql, args).fetchone()
        return dict(row) if row else None

    def exec(self, sql: str, args=()):
        with self.lock:
            cur = self.conn.execute(sql, args)
            self.conn.commit()
            return cur.lastrowid

    # -- conversations -----------------------------------------------------
    def create_conversation(self, title: str = "New chat", manual: bool = False) -> dict:
        now = time.time()
        cid = self.exec(
            "INSERT INTO conversations (title, title_manual, created_at, updated_at) VALUES (?,?,?,?)",
            (title, 1 if manual else 0, now, now),
        )
        return self.one("SELECT * FROM conversations WHERE id=?", (cid,)) or {}

    def list_conversations(self) -> list[dict]:
        return self.all(
            """SELECT c.*, (SELECT COUNT(*) FROM messages m WHERE m.conv_id=c.id) AS msg_count
               FROM conversations c ORDER BY c.pinned DESC, c.updated_at DESC"""
        )

    def get_conversation(self, cid: int) -> dict | None:
        return self.one("SELECT * FROM conversations WHERE id=?", (cid,))

    def touch_conversation(self, cid: int) -> None:
        self.exec("UPDATE conversations SET updated_at=? WHERE id=?", (time.time(), cid))

    def rename_conversation(self, cid: int, title: str, manual: bool = True) -> None:
        self.exec(
            "UPDATE conversations SET title=?, title_manual=?, updated_at=? WHERE id=?",
            (title.strip() or "New chat", 1 if manual else 0, time.time(), cid),
        )

    def set_conversation_pinned(self, cid: int, pinned: bool) -> None:
        self.exec("UPDATE conversations SET pinned=? WHERE id=?", (1 if pinned else 0, cid))

    def delete_conversation(self, cid: int) -> None:
        self.exec("DELETE FROM messages WHERE conv_id=?", (cid,))
        self.exec("DELETE FROM todos WHERE conv_id=?", (cid,))
        self.exec("DELETE FROM approvals WHERE conv_id=?", (cid,))
        self.exec("DELETE FROM conversations WHERE id=?", (cid,))

    # -- messages ----------------------------------------------------------
    def add_message(
        self,
        conv_id: int,
        role: str,
        content: str = "",
        reasoning: str = "",
        tool_calls: list | None = None,
        tool_call_id: str = "",
        name: str = "",
    ) -> int | None:
        now = time.time()
        with self.lock:
            cur = self.conn.execute(
                """INSERT INTO messages (conv_id, role, content, reasoning, tool_calls, tool_call_id, name, created_at)
                   VALUES (?,?,?,?,?,?,?,?)""",
                (
                    conv_id,
                    role,
                    content,
                    reasoning,
                    json.dumps(tool_calls) if tool_calls else "",
                    tool_call_id,
                    name,
                    now,
                ),
            )
            self.conn.execute("UPDATE conversations SET updated_at=? WHERE id=?", (now, conv_id))
            self.conn.commit()
            return cur.lastrowid

    def messages(self, conv_id: int) -> list[dict]:
        return self.all("SELECT * FROM messages WHERE conv_id=? ORDER BY id", (conv_id,))

    def pop_last_turn_for_regenerate(self, conv_id: int) -> str | None:
        """Remove trailing assistant/tool messages after the last user message and return that user text."""
        msgs = self.messages(conv_id)
        last_user_idx = -1
        for i in range(len(msgs) - 1, -1, -1):
            if msgs[i]["role"] == "user":
                last_user_idx = i
                break
        if last_user_idx < 0:
            return None
        user_msg = msgs[last_user_idx]
        to_delete = [m["id"] for m in msgs[last_user_idx:]]
        with self.lock:
            for mid in to_delete:
                self.conn.execute("DELETE FROM messages WHERE id=?", (mid,))
            self.conn.commit()
        return user_msg["content"]

    def search_messages(self, query: str, limit: int = 12, exclude_conv: int | None = None) -> list[dict]:
        q = (query or "").strip()
        if not q:
            return []
        like = f"%{q}%"
        if exclude_conv is not None:
            return self.all(
                """SELECT m.id, m.conv_id, c.title AS conv_title, m.role, m.content, m.created_at
                   FROM messages m JOIN conversations c ON c.id = m.conv_id
                   WHERE m.content LIKE ? AND m.conv_id != ?
                   ORDER BY m.created_at DESC LIMIT ?""",
                (like, exclude_conv, limit),
            )
        return self.all(
            """SELECT m.id, m.conv_id, c.title AS conv_title, m.role, m.content, m.created_at
               FROM messages m JOIN conversations c ON c.id = m.conv_id
               WHERE m.content LIKE ?
               ORDER BY m.created_at DESC LIMIT ?""",
            (like, limit),
        )

    def openai_history(self, conv_id: int) -> list[dict]:
        out = []
        for m in self.messages(conv_id):
            if m["role"] == "assistant":
                msg: dict = {"role": "assistant", "content": m["content"] or ""}
                if m["tool_calls"]:
                    msg["tool_calls"] = json.loads(m["tool_calls"])
                out.append(msg)
            elif m["role"] == "tool":
                out.append({"role": "tool", "tool_call_id": m["tool_call_id"], "content": m["content"]})
            else:
                out.append({"role": "user", "content": m["content"]})
        return out

    # -- compaction --------------------------------------------------------
    def get_summary(self, conv_id: int) -> str:
        row = self.one("SELECT summary FROM conversations WHERE id=?", (conv_id,))
        return row["summary"] if row else ""

    def active_token_stats(self, conv_id: int) -> dict:
        rows = self.messages(conv_id)
        active = [r for r in rows if not r["compacted"]]
        compacted_cnt = len(rows) - len(active)
        chars = sum(
            len(r.get("content") or "") + len(r.get("reasoning") or "") + len(r.get("tool_calls") or "")
            for r in active
        )
        return {
            "active_messages": len(active),
            "compacted_messages": compacted_cnt,
            "estimated_tokens": chars // 4,
            "has_summary": bool(self.get_summary(conv_id)),
        }

    def append_summary(self, conv_id: int, text: str) -> None:
        existing = self.get_summary(conv_id)
        merged = (existing + "\n\n" + text) if existing else text
        self.exec("UPDATE conversations SET summary=? WHERE id=?", (merged, conv_id))

    def mark_compacted(self, message_ids: list[int]) -> None:
        if not message_ids:
            return
        with self.lock:
            self.conn.executemany(
                "UPDATE messages SET compacted=1 WHERE id=?",
                [(mid,) for mid in message_ids],
            )
            self.conn.commit()

    def active_history(self, conv_id: int) -> list[dict]:
        """OpenAI history excluding compacted messages, with summary prepended."""
        msgs = [m for m in self.messages(conv_id) if not m["compacted"]]
        # Drop any leading orphaned tool rows so upstream APIs never reject history.
        while msgs and msgs[0]["role"] == "tool":
            msgs.pop(0)
        out: list[dict] = []
        summary = self.get_summary(conv_id)
        if summary:
            out.append({"role": "system", "content": "Summary of earlier conversation:\n" + summary})
        for m in msgs:
            if m["role"] == "assistant":
                msg: dict = {"role": "assistant", "content": m["content"] or ""}
                if m["tool_calls"]:
                    msg["tool_calls"] = json.loads(m["tool_calls"])
                out.append(msg)
            elif m["role"] == "tool":
                out.append({"role": "tool", "tool_call_id": m["tool_call_id"], "content": m["content"]})
            else:
                out.append({"role": "user", "content": m["content"]})
        return out

    # -- memories (+ undo history) -----------------------------------------
    def add_memory(self, text: str, kind: str = "fact") -> int | None:
        now = time.time()
        return self.exec(
            "INSERT INTO memories (text, kind, created_at) VALUES (?,?,?)",
            (text, kind, now),
        )

    def get_memory(self, mid: int) -> dict | None:
        return self.one("SELECT * FROM memories WHERE id=?", (mid,))

    def memory_exists(self, text: str) -> bool:
        row = self.one("SELECT id FROM memories WHERE text=?", (text,))
        return row is not None

    def list_memories(self, limit: int = 500) -> list[dict]:
        return self.all("SELECT * FROM memories ORDER BY created_at DESC LIMIT ?", (limit,))

    def update_memory(self, mid: int, new_text: str, new_kind: str | None = None) -> bool:
        prev = self.get_memory(mid)
        if not prev:
            return False
        kind = new_kind or prev["kind"]
        with self.lock:
            self.conn.execute(
                "INSERT INTO memory_history (memory_id, action, prev_text, prev_kind, created_at) VALUES (?,?,?,?,?)",
                (mid, "update", prev["text"], prev["kind"], time.time()),
            )
            self.conn.execute("UPDATE memories SET text=?, kind=? WHERE id=?", (new_text, kind, mid))
            self.conn.commit()
        return True

    def delete_memory(self, mid: int) -> bool:
        prev = self.get_memory(mid)
        if not prev:
            return False
        with self.lock:
            self.conn.execute(
                "INSERT INTO memory_history (memory_id, action, prev_text, prev_kind, created_at) VALUES (?,?,?,?,?)",
                (mid, "delete", prev["text"], prev["kind"], time.time()),
            )
            self.conn.execute("DELETE FROM memories WHERE id=?", (mid,))
            self.conn.commit()
        return True

    def undo_last_memory_change(self) -> dict | None:
        last = self.one("SELECT * FROM memory_history ORDER BY id DESC LIMIT 1")
        if not last:
            return None
        with self.lock:
            if last["action"] == "delete":
                self.conn.execute(
                    "INSERT INTO memories (id, text, kind, created_at) VALUES (?,?,?,?)",
                    (last["memory_id"], last["prev_text"], last["prev_kind"], time.time()),
                )
            elif last["action"] == "update":
                self.conn.execute(
                    "UPDATE memories SET text=?, kind=? WHERE id=?",
                    (last["prev_text"], last["prev_kind"], last["memory_id"]),
                )
            self.conn.execute("DELETE FROM memory_history WHERE id=?", (last["id"],))
            self.conn.commit()
        return last

    def memory_history_count(self) -> int:
        row = self.one("SELECT COUNT(*) AS c FROM memory_history")
        return int(row["c"]) if row else 0

    # -- todos -------------------------------------------------------------
    def add_todo(self, conv_id: int, text: str) -> int | None:
        return self.exec(
            "INSERT INTO todos (conv_id, text, created_at) VALUES (?,?,?)",
            (conv_id, text, time.time()),
        )

    def list_todos(self, conv_id: int) -> list[dict]:
        return self.all("SELECT * FROM todos WHERE conv_id=? ORDER BY id", (conv_id,))

    def done_todo(self, todo_id: int, done: bool = True) -> None:
        self.exec("UPDATE todos SET done=? WHERE id=?", (1 if done else 0, todo_id))

    def remove_todo(self, todo_id: int) -> None:
        self.exec("DELETE FROM todos WHERE id=?", (todo_id,))

    def clear_todos(self, conv_id: int) -> None:
        self.exec("DELETE FROM todos WHERE conv_id=?", (conv_id,))

    # -- approvals ---------------------------------------------------------
    def create_approval(self, conv_id: int, tool: str, args: dict) -> int | None:
        return self.exec(
            "INSERT INTO approvals (conv_id, tool, args, created_at) VALUES (?,?,?,?)",
            (conv_id, tool, json.dumps(args, ensure_ascii=False), time.time()),
        )

    def resolve_approval(self, aid: int, approved: bool, reason: str = "") -> None:
        self.exec(
            "UPDATE approvals SET status=?, reason=?, decided_at=? WHERE id=?",
            ("approved" if approved else "rejected", reason, time.time(), aid),
        )

    def approval(self, aid: int) -> dict | None:
        return self.one("SELECT * FROM approvals WHERE id=?", (aid,))

    def pending_approvals(self) -> list[dict]:
        return self.all("SELECT * FROM approvals WHERE status='pending' ORDER BY id")

    def expire_pending(self) -> None:
        self.exec("UPDATE approvals SET status='expired' WHERE status='pending'")

    # -- triggers ----------------------------------------------------------
    def list_triggers(self) -> list[dict]:
        return self.all("SELECT * FROM triggers ORDER BY id")

    def get_trigger(self, tid: int) -> dict | None:
        return self.one("SELECT * FROM triggers WHERE id=?", (tid,))

    def add_trigger(
        self,
        name: str,
        command: str,
        interval_s: int,
        mode: str = "command",
        config: dict | None = None,
        action: str = "card",
        wake_prompt: str = "",
        check_on_wake: bool = True,
    ) -> int | None:
        return self.exec(
            """INSERT INTO triggers (name, command, interval_s, mode, config, action, wake_prompt, check_on_wake)
               VALUES (?,?,?,?,?,?,?,?)""",
            (
                name,
                command,
                interval_s,
                mode,
                json.dumps(config or {}, ensure_ascii=False),
                action if action in ("ping", "card", "wake", "log") else "ping",
                wake_prompt or "",
                1 if check_on_wake else 0,
            ),
        )

    def get_trigger_by_name(self, name: str) -> dict | None:
        return self.one("SELECT * FROM triggers WHERE LOWER(name)=LOWER(?) ORDER BY id LIMIT 1", (name,))

    def set_trigger_enabled(self, tid: int, enabled: bool) -> None:
        self.exec("UPDATE triggers SET enabled=? WHERE id=?", (1 if enabled else 0, tid))

    def delete_trigger(self, tid: int) -> None:
        self.exec("DELETE FROM cards WHERE trigger_id=?", (tid,))
        self.exec("DELETE FROM triggers WHERE id=?", (tid,))

    def update_trigger_run(
        self,
        tid: int,
        status: str,
        output: str,
        cursor: str | None = None,
        state: str | None = None,
    ) -> None:
        if cursor is None and state is None:
            self.exec(
                "UPDATE triggers SET last_run=?, last_status=?, last_output=? WHERE id=?",
                (time.time(), status, output[:4000], tid),
            )
            return
        cur_row = self.get_trigger(tid) or {}
        next_cursor = cur_row.get("cursor", "") if cursor is None else cursor
        next_state = cur_row.get("last_state", "") if state is None else state
        self.exec(
            "UPDATE triggers SET last_run=?, last_status=?, last_output=?, cursor=?, last_state=? WHERE id=?",
            (time.time(), status, output[:4000], next_cursor, next_state, tid),
        )

    # -- cards -------------------------------------------------------------
    def add_card(
        self,
        title: str,
        body: str,
        trigger_id: int | None = None,
        conv_id: int | None = None,
    ) -> int | None:
        return self.exec(
            "INSERT INTO cards (trigger_id, title, body, conv_id, created_at) VALUES (?,?,?,?,?)",
            (trigger_id, title, body, conv_id, time.time()),
        )

    def get_or_create_conversation(self, title: str) -> dict:
        row = self.one("SELECT id FROM conversations WHERE title=? ORDER BY id LIMIT 1", (title,))
        if row:
            self.touch_conversation(row["id"])
            return self.get_conversation(row["id"]) or {}
        return self.create_conversation(title, manual=True)

    def list_cards(self, limit: int = 50, unread_only: bool = False) -> list[dict]:
        q = "SELECT * FROM cards"
        if unread_only:
            q += " WHERE read=0"
        q += " ORDER BY created_at DESC LIMIT ?"
        return self.all(q, (limit,))

    def mark_card_read(self, cid: int) -> None:
        self.exec("UPDATE cards SET read=1 WHERE id=?", (cid,))

    def mark_all_cards_read(self) -> None:
        self.exec("UPDATE cards SET read=1 WHERE read=0")

    def delete_card(self, cid: int) -> None:
        self.exec("DELETE FROM cards WHERE id=?", (cid,))
