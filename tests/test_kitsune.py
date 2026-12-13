"""Comprehensive test suite for Kitsune."""
from __future__ import annotations

import asyncio
import json
import subprocess
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest import mock

from fastapi.testclient import TestClient

from kitsune.accounts import AccountStore
from kitsune.config import Config, load_config
from kitsune.db import DB
from kitsune.desktop import capture_to_data_url, desktop_status, resolve_desktop_env
from kitsune.files import FileAccessError, FileManager, FileRoot
from kitsune.knowledge import KnowledgeIndex, split_identifiers
from kitsune.media import extract_video_frames, prepare_image, probe_video
from kitsune.memory import MemoryStore
from kitsune.review import decide_review
from kitsune.scratch import ScratchPersonaStore
from kitsune.server import create_app
from kitsune.skill_review import find_missing_paths
from kitsune.skills import SkillStore
from kitsune.syntax_check import check_syntax, collect_folder_notes
from kitsune.thinking import (
    RepetitionDetector,
    StreamingThinkingFilter,
    classify_thinking,
    split_thinking,
)
from kitsune.tools import build_tools, run_tool


class ConfigTests(unittest.TestCase):
    def test_nested_toml_sections_are_parsed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "config.toml").write_text(
                """
[server]
host = "0.0.0.0"
port = 9999

[security]
allow_localhost = false

[engine]
base_url = "http://127.0.0.1:1234/v1"
model = "qwen-test"
api_key = "secret"

[context]
compact_after_tokens = 32000
keep_recent_messages = 6

[memory]
extraction = false

[tools]
auto_approve = true
""",
                encoding="utf-8",
            )
            cfg = load_config(root)
            self.assertEqual(cfg.host, "0.0.0.0")
            self.assertEqual(cfg.port, 9999)
            self.assertFalse(cfg.allow_localhost)
            self.assertEqual(cfg.engine_base_url, "http://127.0.0.1:1234/v1")
            self.assertEqual(cfg.engine_model, "qwen-test")
            self.assertEqual(cfg.engine_api_key, "secret")
            self.assertEqual(cfg.compact_after_tokens, 32000)
            self.assertEqual(cfg.keep_recent_messages, 6)
            self.assertFalse(cfg.memory_extraction)
            self.assertTrue(cfg.auto_approve)

            # Empty engine_base_url in data/settings.json must NOT clobber config.toml
            (root / "data").mkdir(exist_ok=True)
            (root / "data" / "settings.json").write_text(
                json.dumps({"engine_base_url": "", "auto_approve": False}), encoding="utf-8"
            )
            cfg2 = load_config(root)
            self.assertEqual(cfg2.engine_base_url, "http://127.0.0.1:1234/v1")
            self.assertFalse(cfg2.auto_approve)


class ThinkingTests(unittest.TestCase):
    def test_classifier(self) -> None:
        self.assertEqual(classify_thinking("hello!"), "off")
        self.assertEqual(classify_thinking("what time is it?"), "light")
        self.assertEqual(classify_thinking("fix this python traceback in server.py"), "code")
        long_msg = "please carefully compare these different architectural approaches for storing historical telemetry records across distributed storage nodes"
        self.assertEqual(classify_thinking(long_msg), "full")

    def test_streaming_filter_and_split(self) -> None:
        flt = StreamingThinkingFilter()
        evs = flt.feed("<think>ponder") + flt.feed("ing</thi") + flt.feed("nk>final answer") + flt.flush()
        types = [e["type"] for e in evs]
        self.assertIn("move_to_reasoning", types)
        self.assertFalse(flt.stop_requested)
        # Second </think> triggers loop stop
        flt.feed("again</think>")
        self.assertTrue(flt.stop_requested)

        r, a = split_thinking("<think>step 1</think>Hello world")
        self.assertEqual(r, "step 1")
        self.assertEqual(a, "Hello world")

    def test_repetition_detector(self) -> None:
        det = RepetitionDetector()
        block = "This is a repeated reasoning paragraph that keeps looping verbatim across tokens. " * 4
        self.assertFalse(det.feed(block))
        triggered = False
        for _ in range(5):
            if det.feed(block):
                triggered = True
                break
        self.assertTrue(triggered)


class SyntaxAndToolsTests(unittest.TestCase):
    def test_syntax_checker_and_folder_notes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            good_py = ws / "ok.py"
            good_py.write_text("x = 1 + 2\n", encoding="utf-8")
            self.assertIsNone(check_syntax(good_py))

            bad_py = ws / "bad.py"
            bad_py.write_text("def broken(:\n    pass\n", encoding="utf-8")
            err = check_syntax(bad_py)
            self.assertIsNotNone(err)
            self.assertIn("line 1", err or "")

            bad_json = ws / "bad.json"
            bad_json.write_text('{"a": }', encoding="utf-8")
            self.assertIsNotNone(check_syntax(bad_json))

            (ws / "AGENTS.md").write_text("Always run tests.", encoding="utf-8")
            sub = ws / "pkg"
            sub.mkdir()
            seen: set[str] = set()
            notes1 = collect_folder_notes(sub, ws, seen)
            self.assertIn("Always run tests.", notes1)
            notes2 = collect_folder_notes(sub, ws, seen)
            self.assertEqual(notes2, "")

    def test_list_files_and_persistent_ledger(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)
            ws = data / "workspace"
            ws.mkdir()
            (ws / "hello.py").write_text("print('hi')\n", encoding="utf-8")
            db = DB(data / "test.db")
            mem = MemoryStore(db)
            tools = build_tools(db, mem, ws)

            ctx = {"conv_id": 1, "workspace": ws, "ledger": {}, "seen_notes": set()}
            listed = run_tool(tools, "list_files", {"path": "."}, ctx)
            self.assertIn("hello.py", listed)

            # Edit before read should fail stale-overwrite guard
            res_fail = run_tool(
                tools, "edit_file", {"path": "hello.py", "old_text": "hi", "new_text": "yo"}, ctx
            )
            self.assertIn("Error:", res_fail)

            # Read populates persistent ctx["ledger"], then edit succeeds!
            read_out = run_tool(tools, "read_file", {"path": "hello.py"}, ctx)
            self.assertIn("print('hi')", read_out)
            edit_out = run_tool(
                tools, "edit_file", {"path": "hello.py", "old_text": "hi", "new_text": "yo"}, ctx
            )
            self.assertIn("edited hello.py", edit_out)

            # Writing broken Python surfaces syntax check warning immediately
            bad_write = run_tool(
                tools, "write_file", {"path": "broken.py", "content": "def oops(:\n"}, ctx
            )
            self.assertIn("Syntax check:", bad_write)
            db.close()


class SubsystemsTests(unittest.TestCase):
    def test_skills_store(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = SkillStore(Path(tmp) / "skills")
            store.save("git-workflow", "Use when committing code.", "Always check git diff first.")
            items = store.list()
            self.assertEqual(len(items), 1)
            self.assertEqual(items[0]["name"], "git-workflow")
            data = store.read("git-workflow", record_view=True)
            self.assertIsNotNone(data)
            self.assertIn("git diff", data["content"])
            self.assertTrue(store.archive("git-workflow"))
            self.assertEqual(store.list(), [])

    def test_file_manager_guards_traversal_and_trashes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "ws"
            fm = FileManager([FileRoot("Workspace", ws)])
            fm.create_folder("Workspace", "", "docs")
            fm.save_upload("Workspace", "docs", "note.txt", b"hello kitsune")
            listing = fm.list_dir("Workspace", "docs")
            self.assertEqual(listing["entries"][0]["name"], "note.txt")
            prev = fm.preview("Workspace", "docs/note.txt")
            self.assertEqual(prev["kind"], "text")
            self.assertEqual(prev["text"], "hello kitsune")

            with self.assertRaises(FileAccessError):
                fm.list_dir("Workspace", "../../etc")

            fm.move_to_trash("Workspace", "docs/note.txt")
            self.assertEqual(fm.list_dir("Workspace", "docs")["entries"], [])
            trash_entries = fm.list_dir("Workspace", ".kitsune-trash")["entries"]
            self.assertEqual(len(trash_entries), 1)

    def test_accounts_masking(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = AccountStore(Path(tmp))
            # Save a custom webhook directly to verify secret masking
            store._data["discord"] = {
                "connected": True,
                "webhook_url": "https://discord.com/api/webhooks/123456/supersecrettoken",
                "label": "#dev",
            }
            store._save()
            pub = store.list_public()
            disc = next(a for a in pub if a["id"] == "discord")
            self.assertTrue(disc["connected"])
            self.assertNotIn("supersecrettoken", disc["values"]["webhook_url"])
            self.assertIn("••••", disc["values"]["webhook_url"])

    def test_memory_undo_and_scratch_personas(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)
            db = DB(data / "test.db")
            mem = MemoryStore(db)
            mid = mem.save("User prefers Fedora KDE.", "pref")
            assert mid is not None
            mem.update(mid, "User runs Bazzite KDE.")
            self.assertEqual(db.get_memory(mid)["text"], "User runs Bazzite KDE.")
            mem.undo_last()
            self.assertEqual(db.get_memory(mid)["text"], "User prefers Fedora KDE.")
            mem.delete(mid)
            self.assertIsNone(db.get_memory(mid))
            mem.undo_last()
            self.assertEqual(db.get_memory(mid)["text"], "User prefers Fedora KDE.")
            db.close()

            sp = ScratchPersonaStore(data)
            sp.save("Pirate", "Talk like a pirate.", 0.9, "off")
            names = [p["name"] for p in sp.list_personas()]
            self.assertIn("Pirate", names)
            sp.delete("Pirate")
            self.assertNotIn("Pirate", [p["name"] for p in sp.list_personas()])


class ServerAPITests(unittest.TestCase):
    def _make_client(self, tmp: str, allow_localhost: bool = True) -> tuple[TestClient, str]:
        cfg = Config(
            data_dir=Path(tmp),
            allow_localhost=allow_localhost,
            access_token="test-secret-token-1234567890",
        )
        app = create_app(cfg)
        return TestClient(app), cfg.access_token

    def test_localhost_bypass_eliminates_401_spam(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            client, _ = self._make_client(tmp, allow_localhost=True)
            with client:
                st = client.get("/api/auth/status").json()
                self.assertTrue(st["authenticated"])
                self.assertEqual(client.get("/api/conversations").status_code, 200)
                self.assertEqual(client.get("/api/cards").status_code, 200)
                self.assertEqual(client.get("/api/settings").status_code, 200)
                self.assertEqual(client.get("/api/accounts").status_code, 200)
                self.assertEqual(client.get("/api/skills").status_code, 200)
                self.assertEqual(client.get("/api/files/roots").status_code, 200)
                self.assertEqual(client.get("/api/system/status").status_code, 200)

    def test_strict_token_mode_and_cookie_login(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            client, token = self._make_client(tmp, allow_localhost=False)
            with client:
                self.assertFalse(client.get("/api/auth/status").json()["authenticated"])
                self.assertEqual(client.get("/api/conversations").status_code, 401)
                self.assertEqual(client.get("/api/cards").status_code, 401)
                # Wrong token rejected
                self.assertEqual(
                    client.post("/api/auth/login", json={"token": "wrong"}).status_code, 401
                )
                # Valid login sets HttpOnly session cookie
                r = client.post("/api/auth/login", json={"token": token})
                self.assertEqual(r.status_code, 200)
                self.assertTrue(client.get("/api/auth/status").json()["authenticated"])
                self.assertEqual(client.get("/api/conversations").status_code, 200)
                # Logout revokes session
                client.post("/api/auth/logout")
                self.assertEqual(client.get("/api/conversations").status_code, 401)

    def test_end_to_end_crud_endpoints(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            client, _ = self._make_client(tmp, allow_localhost=True)
            with client:
                # Conversations: create, rename, pin, delete
                c = client.post("/api/conversations", json={"title": "Test Chat"}).json()["conversation"]
                cid = c["id"]
                self.assertEqual(client.post(f"/api/conversations/{cid}/pin", json={"pinned": True}).status_code, 200)
                self.assertEqual(client.post(f"/api/conversations/{cid}/rename", json={"title": "Renamed"}).status_code, 200)
                convs = client.get("/api/conversations").json()["conversations"]
                self.assertEqual(convs[0]["title"], "Renamed")
                self.assertEqual(convs[0]["pinned"], 1)

                # Memories: create, edit, delete, undo
                m = client.post("/api/memories", json={"text": "Prefers dark UI", "kind": "pref"}).json()
                mid = m["id"]
                self.assertEqual(client.put(f"/api/memories/{mid}", json={"text": "Loves dark UI"}).status_code, 200)
                self.assertEqual(client.delete(f"/api/memories/{mid}").status_code, 200)
                self.assertEqual(client.post("/api/memories/undo").status_code, 200)
                mems = client.get("/api/memories").json()["memories"]
                self.assertEqual(len(mems), 1)
                self.assertEqual(mems[0]["text"], "Loves dark UI")

                # Skills: save, get, archive
                self.assertEqual(
                    client.post(
                        "/api/skills",
                        json={"name": "test-skill", "description": "Use for tests.", "content": "Run unittest."},
                    ).status_code,
                    200,
                )
                self.assertEqual(client.get("/api/skills/test-skill").status_code, 200)
                self.assertEqual(client.delete("/api/skills/test-skill").status_code, 200)

                # Cards: create via DB and mark read
                app_db: DB = client.app.state.kitsune["db"]
                card_id = app_db.add_card("Hello", "Body text")
                self.assertEqual(len(client.get("/api/cards").json()["cards"]), 1)
                self.assertEqual(client.post(f"/api/cards/{card_id}/read").status_code, 200)
                self.assertEqual(client.get("/api/cards").json()["cards"][0]["read"], 1)

    def test_dns_rebinding_and_cross_origin_blocked_on_localhost_bypass(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            client, token = self._make_client(tmp, allow_localhost=True)
            with client:
                # Legitimate loopback hosts succeed
                for valid_host in ("127.0.0.1:8157", "localhost:8157", "[::1]:8157"):
                    r = client.get("/api/conversations", headers={"Host": valid_host})
                    self.assertEqual(r.status_code, 200, f"failed for valid host {valid_host}")

                # DNS rebinding: malicious Host header from loopback MUST be rejected with 401
                for evil_host in ("evil.com:8157", "evil.com", "127.0.0.1.evil.com:8157", "127.0.0.1@evil.com"):
                    r = client.get("/api/conversations", headers={"Host": evil_host})
                    self.assertEqual(r.status_code, 401, f"DNS rebinding allowed for {evil_host}")
                    st = client.get("/api/auth/status", headers={"Host": evil_host}).json()
                    self.assertFalse(st["authenticated"])

                # Cross-origin CSRF POST from malicious site to localhost MUST be rejected
                r_csrf = client.post(
                    "/api/conversations",
                    json={"title": "pwn"},
                    headers={"Host": "127.0.0.1:8157", "Origin": "https://evil.com"},
                )
                self.assertEqual(r_csrf.status_code, 401)

                # Same-origin loopback POST succeeds
                r_ok = client.post(
                    "/api/conversations",
                    json={"title": "legit"},
                    headers={"Host": "127.0.0.1:8157", "Origin": "http://127.0.0.1:8157"},
                )
                self.assertEqual(r_ok.status_code, 200)

                # Explicit Bearer token still works for authorized remote clients
                r_remote = client.get(
                    "/api/conversations",
                    headers={"Host": "my-lan-host.local:8157", "Authorization": f"Bearer {token}"},
                )
                self.assertEqual(r_remote.status_code, 200)

    def test_expanded_triggers_log_once_git_and_http(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            client, _ = self._make_client(tmp, allow_localhost=True)
            ws = Path(tmp) / "workspace"
            with client:
                # 1. log_watch: EOF baseline -> quiet -> new ERROR fires -> rotation catches new line
                log_file = ws / "app.log"
                log_file.write_text("ERROR old line that should be ignored\n", encoding="utf-8")
                tid = client.post(
                    "/api/triggers",
                    json={
                        "name": "App Errors",
                        "mode": "log_watch",
                        "interval_s": 300,
                        "config": {"path": "app.log"},
                    },
                ).json()["id"]
                r1 = client.post(f"/api/triggers/{tid}/run").json()
                self.assertFalse(r1["fired"])
                with log_file.open("a", encoding="utf-8") as f:
                    f.write("INFO all good\n")
                r2 = client.post(f"/api/triggers/{tid}/run").json()
                self.assertFalse(r2["fired"])
                with log_file.open("a", encoding="utf-8") as f:
                    f.write("FATAL database exploded\n")
                r3 = client.post(f"/api/triggers/{tid}/run").json()
                self.assertTrue(r3["fired"])
                self.assertIn("FATAL database exploded", r3["output"])
                # Rotation (file shrinks)
                log_file.write_text("ERROR after rotation\n", encoding="utf-8")
                r4 = client.post(f"/api/triggers/{tid}/run").json()
                self.assertTrue(r4["fired"])
                self.assertIn("after rotation", r4["output"])

                # 2. once: future waits, past fires exactly once
                t_future = client.post(
                    "/api/triggers",
                    json={
                        "name": "Future Ping",
                        "mode": "once",
                        "interval_s": 60,
                        "config": {"at": "2099-01-01 12:00", "note": "future"},
                    },
                ).json()["id"]
                self.assertFalse(client.post(f"/api/triggers/{t_future}/run").json()["fired"])

                t_past = client.post(
                    "/api/triggers",
                    json={
                        "name": "Past Ping",
                        "mode": "once",
                        "interval_s": 60,
                        "config": {"at": "2020-01-01 00:00", "note": "wake up"},
                    },
                ).json()["id"]
                self.assertTrue(client.post(f"/api/triggers/{t_past}/run").json()["fired"])
                self.assertFalse(client.post(f"/api/triggers/{t_past}/run").json()["fired"])

                # 3. git_remote: local bare repo baseline silent, new push fires
                bare = Path(tmp) / "remote.git"
                work = Path(tmp) / "work"
                subprocess.run(["git", "init", "--bare", str(bare)], check=True, capture_output=True)
                subprocess.run(["git", "clone", str(bare), str(work)], check=True, capture_output=True)
                git_env = {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t"}
                (work / "a.txt").write_text("v1\n", encoding="utf-8")
                subprocess.run(["git", "-C", str(work), "add", "a.txt"], check=True, capture_output=True)
                subprocess.run(["git", "-C", str(work), "commit", "-m", "c1"], check=True, capture_output=True, env=git_env)
                subprocess.run(["git", "-C", str(work), "push", "origin", "HEAD"], check=True, capture_output=True)

                t_git = client.post(
                    "/api/triggers",
                    json={
                        "name": "Repo Watch",
                        "mode": "git_remote",
                        "interval_s": 60,
                        "config": {"url": str(bare)},
                    },
                ).json()["id"]
                self.assertFalse(client.post(f"/api/triggers/{t_git}/run").json()["fired"])
                (work / "a.txt").write_text("v2\n", encoding="utf-8")
                subprocess.run(["git", "-C", str(work), "commit", "-am", "c2"], check=True, capture_output=True, env=git_env)
                subprocess.run(["git", "-C", str(work), "push", "origin", "HEAD"], check=True, capture_output=True)
                rg = client.post(f"/api/triggers/{t_git}/run").json()
                self.assertTrue(rg["fired"])
                self.assertIn("moved from", rg["output"])

                # 4. http: down (edge-triggered) & change (SHA-256 cursor)
                status_code = [200]
                resp_body = [b"hello v1"]

                class Handler(BaseHTTPRequestHandler):
                    def do_GET(self) -> None:
                        self.send_response(status_code[0])
                        self.end_headers()
                        self.wfile.write(resp_body[0])

                    def log_message(self, format: str, *args) -> None:  # noqa: A002
                        return

                srv = HTTPServer(("127.0.0.1", 0), Handler)
                port = srv.server_address[1]
                th = threading.Thread(target=srv.serve_forever, daemon=True)
                th.start()
                try:
                    url = f"http://127.0.0.1:{port}/"
                    t_down = client.post(
                        "/api/triggers",
                        json={"name": "Health", "mode": "http", "interval_s": 60, "config": {"url": url, "watch": "down"}},
                    ).json()["id"]
                    self.assertFalse(client.post(f"/api/triggers/{t_down}/run").json()["fired"])
                    status_code[0] = 500
                    self.assertTrue(client.post(f"/api/triggers/{t_down}/run").json()["fired"])
                    # Still 500 -> edge-triggered so no repeat spam!
                    self.assertFalse(client.post(f"/api/triggers/{t_down}/run").json()["fired"])

                    status_code[0] = 200
                    t_chg = client.post(
                        "/api/triggers",
                        json={"name": "Release Page", "mode": "http", "interval_s": 60, "config": {"url": url, "watch": "change"}},
                    ).json()["id"]
                    self.assertFalse(client.post(f"/api/triggers/{t_chg}/run").json()["fired"])
                    resp_body[0] = b"hello v2"
                    self.assertTrue(client.post(f"/api/triggers/{t_chg}/run").json()["fired"])
                    self.assertFalse(client.post(f"/api/triggers/{t_chg}/run").json()["fired"])
                finally:
                    srv.shutdown()
                    srv.server_close()

    def test_knowledge_fts5_bm25_document_map_and_tools(self) -> None:
        self.assertIn("access", split_identifiers("AccessGate"))
        self.assertIn("localhost", split_identifiers("allow_localhost"))
        with tempfile.TemporaryDirectory() as tmp:
            client, _ = self._make_client(tmp, allow_localhost=True)
            with client:
                # Upload markdown doc into a named collection & python file into another
                md_bytes = (
                    b"# Kitsune Architecture\n"
                    b"Kitsune runs local-first with PolyStrata.\n\n"
                    b"## Security Model\n"
                    b"AccessGate verifies Host and Origin headers to prevent DNS rebinding.\n"
                )
                r_up = client.post(
                    "/api/knowledge/upload?collection=Docs&name=arch.md",
                    content=md_bytes,
                )
                self.assertEqual(r_up.status_code, 200)
                self.assertGreaterEqual(r_up.json()["total_chunks"], 2)

                py_bytes = (
                    b"class QuantumFluxEngine:\n"
                    b"    def calibrate_stabilizer(self):\n"
                    b"        return 42\n"
                )
                self.assertEqual(
                    client.post("/api/knowledge/upload?collection=Code&name=flux.py", content=py_bytes).status_code,
                    200,
                )

                # Search via split identifier parts ("quantum flux" finds QuantumFluxEngine!)
                hits = client.get("/api/knowledge/search?q=quantum+stabilizer").json()["results"]
                self.assertTrue(any(h["path"] == "Code/flux.py" for h in hits))

                # Collection filter isolates Docs from Code
                docs_only = client.get("/api/knowledge/search?q=AccessGate&collection=Docs").json()["results"]
                self.assertEqual(len(docs_only), 1)
                self.assertEqual(docs_only[0]["path"], "Docs/arch.md")
                code_none = client.get("/api/knowledge/search?q=AccessGate&collection=Code").json()["results"]
                self.assertEqual(code_none, [])

                # Exact line reading & DocumentMap outline
                read = client.get("/api/knowledge/read?path=Code/flux.py&start=1&end=10").json()
                self.assertIn("class QuantumFluxEngine", read["text"])
                self.assertIn("calibrate_stabilizer", read["map"])

                # Agent tools exercise the same KnowledgeIndex
                tools = getattr(client.app, "state").kitsune["tools"]
                ctx = {"conv_id": 1, "workspace": Path(tmp) / "workspace", "ledger": {}, "seen_notes": set()}
                t_search = run_tool(tools, "search_knowledge", {"query": "DNS rebinding"}, ctx)
                self.assertIn("Docs/arch.md", t_search)
                t_read = run_tool(tools, "read_knowledge", {"path": "Docs/arch.md", "start_line": 1, "end_line": 10}, ctx)
                self.assertIn("AccessGate", t_read)

                # Delete purges file & chunks from index
                self.assertEqual(client.delete("/api/knowledge/file?path=Code/flux.py").status_code, 200)
                self.assertEqual(client.get("/api/knowledge/search?q=QuantumFluxEngine").json()["results"], [])

    def test_launcher_ignores_polluted_pythonpath(self) -> None:
        # Simulate a polluted shell PYTHONPATH containing a broken pydantic_core shim
        with tempfile.TemporaryDirectory() as poison:
            (Path(poison) / "pydantic_core.py").write_text("raise RuntimeError('POISONED')\n", encoding="utf-8")
            launcher = Path(__file__).resolve().parent.parent / "kitsune-launch.sh"
            env = {
                "PATH": "/usr/local/bin:/usr/bin:/bin",
                "PYTHONPATH": poison,
                "PYTHONHOME": "/nonexistent",
            }
            proc = subprocess.run(
                [str(launcher), "--check-env"],
                capture_output=True,
                text=True,
                env=env,
                timeout=15,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("ENV_OK", proc.stdout)

    def test_desktop_display_hydration_and_screen_vision_endpoints(self) -> None:
        # Even starting from an empty env without DISPLAY/WAYLAND_DISPLAY, resolve_desktop_env
        # hydrates from systemd --user / /run/user when a desktop session is active.
        hydrated = resolve_desktop_env({})
        self.assertIsInstance(hydrated, dict)
        st = desktop_status()
        self.assertIn("display_available", st)
        self.assertIn("backends", st)
        # Ensure tigervnc is never used as a capture backend
        self.assertNotIn("tigervnc", [b["id"] for b in st["backends"]])

        with tempfile.TemporaryDirectory() as tmp:
            client, _ = self._make_client(tmp, allow_localhost=True)
            with client:
                # /api/screen/status works on loopback and blocks DNS rebinding
                r_ok = client.get("/api/screen/status")
                self.assertEqual(r_ok.status_code, 200)
                self.assertIn("display_available", r_ok.json())
                self.assertEqual(
                    client.get("/api/screen/status", headers={"Host": "evil.com:8157"}).status_code,
                    401,
                )

                # Create a synthetic valid PNG capture and verify serving + traversal defense + data URL
                caps_dir = Path(tmp) / "captures"
                caps_dir.mkdir(exist_ok=True)
                # Minimal valid 1x1 PNG header + bytes
                png_bytes = (
                    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
                    b"\x08\x02\x00\x00\x00\x90wS\xde" + b"\x00" * 160
                )
                (caps_dir / "screen-test.png").write_bytes(png_bytes)

                r_img = client.get("/api/screen/captures/screen-test.png")
                self.assertEqual(r_img.status_code, 200)
                self.assertEqual(r_img.headers["content-type"], "image/png")

                # Traversal blocked
                self.assertIn(client.get("/api/screen/captures/..%2Fkitsune.db").status_code, (400, 404))
                with self.assertRaises(ValueError):
                    capture_to_data_url(caps_dir, "../kitsune.db")

                # Data URL encoding for multimodal VLM payload
                durl = capture_to_data_url(caps_dir, "screen-test.png")
                self.assertTrue(durl.startswith("data:image/png;base64,"))

                # /api/system/screenshot/latest serves the latest capture
                r_latest = client.get("/api/system/screenshot/latest")
                self.assertEqual(r_latest.status_code, 200)

    def test_video_and_image_ffmpeg_upload_and_tools(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            client, _ = self._make_client(tmp, allow_localhost=True)
            ws = Path(tmp) / "workspace"
            # Generate a real 1.5s test MP4 video + PNG image using system ffmpeg
            sample_mp4 = ws / "demo.mp4"
            sample_png = ws / "sample.png"
            subprocess.run(
                [
                    "ffmpeg", "-y", "-v", "error",
                    "-f", "lavfi", "-i", "testsrc=duration=1.5:size=320x240:rate=10",
                    "-pix_fmt", "yuv420p", str(sample_mp4),
                ],
                check=True,
                capture_output=True,
            )
            subprocess.run(
                [
                    "ffmpeg", "-y", "-v", "error",
                    "-f", "lavfi", "-i", "color=c=blue:s=200x120:d=1",
                    "-frames:v", "1", str(sample_png),
                ],
                check=True,
                capture_output=True,
            )

            info = probe_video(sample_mp4)
            self.assertEqual(info["width"], 320)
            self.assertEqual(info["height"], 240)
            self.assertGreater(info["duration_s"], 1.0)

            with client:
                # Upload image directly via /api/chat/upload
                r_img = client.post("/api/chat/upload?name=sample.png", content=sample_png.read_bytes())
                self.assertEqual(r_img.status_code, 200, r_img.text)
                self.assertEqual(r_img.json()["kind"], "image")
                self.assertEqual(client.get(r_img.json()["url"]).status_code, 200)

                # Upload video directly via /api/chat/upload -> extracts JPEG stills via ffmpeg
                r_vid = client.post("/api/chat/upload?name=demo.mp4&frames=3", content=sample_mp4.read_bytes())
                self.assertEqual(r_vid.status_code, 200, r_vid.text)
                vid_data = r_vid.json()
                self.assertEqual(vid_data["kind"], "video")
                self.assertEqual(len(vid_data["frames"]), 3)
                self.assertEqual(client.get(vid_data["frames"][0]["url"]).status_code, 200)

                # Agent tools: view_image (with crop) & read_video
                tools = getattr(client.app, "state").kitsune["tools"]
                pending: list[dict] = []
                ctx = {"conv_id": 1, "workspace": ws, "ledger": {}, "seen_notes": set(), "pending_images": pending}
                out_img = run_tool(
                    tools, "view_image",
                    {"path": "sample.png", "crop_x": 0.1, "crop_y": 0.1, "crop_w": 0.5, "crop_h": 0.5},
                    ctx,
                )
                self.assertIn("Pixels attached", out_img)
                out_vid = run_tool(tools, "read_video", {"path": "demo.mp4", "frames": 2}, ctx)
                self.assertIn("Extracted 2 stills", out_vid)
                self.assertEqual(len(pending), 3)  # 1 cropped image + 2 video frames

    def test_script_webhook_triggers_skill_proposals_and_review_decider(self) -> None:
        # ReviewDecider rules (Rhodes.Core/Chat/ReviewModes.cs)
        self.assertFalse(decide_review("off", [], "anything").should_review)
        self.assertTrue(decide_review("on", [], "anything").should_review)
        self.assertTrue(
            decide_review("auto", [{"name": "edit_file", "args": "{}", "result": "edited a.py"}], "Done.").should_review
        )
        self.assertFalse(
            decide_review(
                "auto",
                [
                    {"name": "edit_file", "args": "{}", "result": "edited a.py"},
                    {"name": "run_command", "args": "pytest", "result": "exit code 0\nOK"},
                ],
                "Edited a.py and tests passed.",
            ).should_review
        )
        self.assertTrue(
            decide_review("auto", [], "Check `Server.MissingMethod` in secret.py.").should_review
        )

        # Missing path detector
        self.assertIn("/var/nonexistent_kitsune_path_xyz", find_missing_paths("Run /var/nonexistent_kitsune_path_xyz"))

        with tempfile.TemporaryDirectory() as tmp:
            client, _ = self._make_client(tmp, allow_localhost=True)
            scripts_dir = Path(tmp) / "trigger-scripts"
            with client:
                # 1. Drop-in Python script trigger with cursor + edge trigger
                py_script = scripts_dir / "check_counter.py"
                py_script.write_text(
                    "import json, os\n"
                    "c = int(os.environ.get('TRIGGER_CURSOR') or '0') + 1\n"
                    "print(json.dumps({'fire': c >= 2, 'text': f'count={c}', 'cursor': str(c), 'event': True}))\n",
                    encoding="utf-8",
                )
                t_scr = client.post(
                    "/api/triggers",
                    json={
                        "name": "Counter Script",
                        "mode": "script",
                        "action": "card",
                        "interval_s": 300,
                        "config": {"file": "check_counter.py"},
                    },
                ).json()["id"]
                r1 = client.post(f"/api/triggers/{t_scr}/run").json()
                self.assertFalse(r1["fired"])
                r2 = client.post(f"/api/triggers/{t_scr}/run").json()
                self.assertTrue(r2["fired"])
                self.assertIn("count=2", r2["output"])

                # 2. Webhook trigger wakes immediately via POST /api/triggers/webhook/{name}
                client.post(
                    "/api/triggers",
                    json={"name": "deploy-hook", "mode": "webhook", "action": "card"},
                )
                rw = client.post("/api/triggers/webhook/deploy-hook", json={"text": "v1.2 deployed!"}).json()
                self.assertTrue(rw["fired"])
                cards = client.get("/api/cards").json()["cards"]
                self.assertTrue(any("v1.2 deployed!" in c["body"] for c in cards))

                # 3. Skill learning proposal lifecycle (propose_skill -> list -> accept -> live SKILL.md)
                tools = getattr(client.app, "state").kitsune["tools"]
                ctx = {"conv_id": 1, "workspace": Path(tmp) / "workspace", "ledger": {}, "seen_notes": set()}
                out_p = run_tool(
                    tools, "propose_skill",
                    {
                        "name": "ffmpeg-clips",
                        "description": "Use when inspecting videos. Extract evenly spread stills.",
                        "content": "Use read_video with 6 frames first.",
                        "reason": "Worked cleanly for video inspection.",
                    },
                    ctx,
                )
                self.assertIn("Queued skill proposal", out_p)
                props = client.get("/api/skills/proposals").json()["proposals"]
                self.assertEqual(len(props), 1)
                pid = props[0]["id"]
                self.assertEqual(client.post(f"/api/skills/proposals/{pid}/accept").status_code, 200)
                self.assertEqual(client.get("/api/skills/proposals").json()["proposals"], [])
                self.assertEqual(client.get("/api/skills/ffmpeg-clips").status_code, 200)

                # 4. Token stats & memory tidy apply (with Undo)
                c = client.post("/api/conversations", json={"title": "Ctx"}).json()["conversation"]
                conv_data = client.get(f"/api/conversations/{c['id']}").json()
                self.assertIn("token_stats", conv_data)
                m1 = client.post("/api/memories", json={"text": "Uses Fedora KDE"}).json()["id"]
                m2 = client.post("/api/memories", json={"text": "Runs Fedora KDE Plasma"}).json()["id"]
                self.assertEqual(
                    client.post(
                        "/api/memories/tidy/apply",
                        json={"action": "merge", "ids": [m1, m2], "new_text": "Runs Fedora KDE Plasma 6."},
                    ).status_code,
                    200,
                )
                mems = client.get("/api/memories").json()["memories"]
                self.assertEqual(len(mems), 1)
                self.assertEqual(mems[0]["text"], "Runs Fedora KDE Plasma 6.")

    def test_autonomy_desktop_ping_and_trigger_ping_action(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            client, _ = self._make_client(tmp, allow_localhost=True)
            with client:
                # Default autonomy settings deliver via desktop ping (save_card=False)
                st = client.get("/api/settings").json()
                self.assertTrue(st["autonomy"]["notify_desktop"])
                self.assertTrue(st["autonomy"]["ping_sound"])
                self.assertFalse(st["autonomy"]["save_card"])

                # DNS rebinding blocked on test-ping endpoint
                self.assertEqual(
                    client.post("/api/autonomy/test-ping", headers={"Host": "evil.com:8157"}).status_code,
                    401,
                )

                # Mock dispatch_desktop_ping so tests don't pop real notifications on the user's screen
                sent: list[dict] = []

                def fake_ping(title: str, body: str, **kwargs):
                    sent.append({"title": title, "body": body, **kwargs})
                    return {"delivered": True, "backend": "notify-send", "actions": True, "display": "wayland-0"}

                with mock.patch("kitsune.autonomy.dispatch_desktop_ping", side_effect=fake_ping):
                    # 1. Test-ping endpoint sends interactive notification with Open & Quick Reply callbacks
                    r_tp = client.post("/api/autonomy/test-ping")
                    self.assertEqual(r_tp.status_code, 200)
                    self.assertTrue(r_tp.json()["ok"])
                    self.assertEqual(len(sent), 1)
                    self.assertIn("/?conv=", sent[0]["open_url"])
                    self.assertTrue(callable(sent[0]["on_reply"]))

                    # 2. Autonomy check-in delivers via desktop ping WITHOUT cluttering Autonomy cards tab
                    state_bag = getattr(client.app, "state").kitsune
                    async def fake_run_text(cid: int, prompt: str, thinking: str = "auto") -> str:
                        return "Everything looks clean — no pending tasks."

                    with mock.patch.object(state_bag["chat"], "run_text", side_effect=fake_run_text):
                        r_chk = client.post("/api/agent/checkin")
                        self.assertEqual(r_chk.status_code, 200)
                        body = r_chk.json()
                        self.assertIsNone(body["card_id"])
                        self.assertTrue(body["ping"]["delivered"])
                        self.assertEqual(client.get("/api/cards").json()["cards"], [])

                    # 3. Trigger with action='ping' pings desktop directly instead of saving a card
                    client.post(
                        "/api/triggers",
                        json={"name": "build-done", "mode": "webhook", "action": "ping"},
                    )
                    rw = client.post("/api/triggers/webhook/build-done", json={"text": "Build green!"}).json()
                    self.assertEqual(rw["outcome"], "pinged")
                    self.assertEqual(client.get("/api/cards").json()["cards"], [])
                    self.assertTrue(any("Build green!" in p["body"] for p in sent))

                    # 4. ping_user agent tool delivers desktop ping cleanly
                    tools = state_bag["tools"]
                    ctx = {
                        "conv_id": 1,
                        "workspace": Path(tmp) / "workspace",
                        "ledger": {},
                        "seen_notes": set(),
                        "ping_notifier": state_bag["autonomy"].notify_desktop,
                    }
                    out = run_tool(tools, "ping_user", {"title": "Heads up", "message": "Tests passed!"}, ctx)
                    self.assertIn("Sent desktop ping", out)

    def test_max_tool_rounds_high_ceiling_override_and_loop_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            client, _ = self._make_client(tmp, allow_localhost=True)
            with client:
                # 1. Default max_tool_rounds is way higher than old 12 (now 100)
                st = client.get("/api/settings").json()
                self.assertEqual(st["max_tool_rounds"], 100)

                # 2. Settings override persists and clamps to [1, 250]
                self.assertEqual(
                    client.post("/api/settings", json={"max_tool_rounds": 999}).json()["max_tool_rounds"],
                    250,
                )
                self.assertEqual(
                    client.post("/api/settings", json={"max_tool_rounds": 0}).json()["max_tool_rounds"],
                    1,
                )
                self.assertEqual(
                    client.post("/api/settings", json={"max_tool_rounds": 120}).json()["max_tool_rounds"],
                    120,
                )
                self.assertEqual(client.get("/api/settings").json()["max_tool_rounds"], 120)

                # 3. Real multi-round turn runs 25 distinct tool rounds (past old 12 wall) cleanly
                bag = getattr(client.app, "state").kitsune
                chat = bag["chat"]
                db = bag["db"]
                cid = db.create_conversation("long-run")["id"]

                call_counter = {"n": 0}

                async def fake_long_stream(messages, tools=None, thinking="auto"):
                    call_counter["n"] += 1
                    n = call_counter["n"]
                    if n <= 25:
                        yield {
                            "type": "final",
                            "content": "",
                            "reasoning": "",
                            "tool_calls": [
                                {
                                    "id": f"call_{n}",
                                    "type": "function",
                                    "function": {
                                        "name": "todo",
                                        "arguments": json.dumps({"action": "add", "text": f"step-{n}"}),
                                    },
                                }
                            ],
                            "finish_reason": "tool_calls",
                            "loop_stopped": False,
                        }
                    else:
                        yield {"type": "delta", "text": "Finished 25 rounds!"}
                        yield {
                            "type": "final",
                            "content": "Finished 25 rounds!",
                            "reasoning": "",
                            "tool_calls": [],
                            "finish_reason": "stop",
                            "loop_stopped": False,
                        }

                async def run_collect(conv_id: int, prompt: str) -> list[dict]:
                    evs = []
                    async for ev in chat.turn(conv_id, prompt, auto_approve=True):
                        evs.append(ev)
                    return evs

                with (
                    mock.patch.object(chat.engine, "stream_chat", side_effect=fake_long_stream),
                    mock.patch.object(chat.engine, "complete", return_value="{}"),
                ):
                    events = asyncio.run(run_collect(cid, "Do 25 steps"))
                self.assertEqual(events[0]["type"], "start")
                self.assertEqual(events[0]["max_tool_rounds"], 120)
                self.assertEqual(sum(1 for e in events if e["type"] == "tool_call"), 25)
                self.assertTrue(any(e["type"] == "done" for e in events))

                # 4. Runaway identical tool loop is caught cleanly at round 5 instead of burning 120 rounds
                cid_loop = db.create_conversation("loop-guard-test")["id"]
                loop_calls = {"n": 0}

                async def fake_stuck_stream(messages, tools=None, thinking="auto"):
                    loop_calls["n"] += 1
                    n = loop_calls["n"]
                    yield {
                        "type": "final",
                        "content": "",
                        "reasoning": "",
                        "tool_calls": [
                            {
                                "id": f"stuck_{n}",
                                "type": "function",
                                "function": {
                                    "name": "todo",
                                    "arguments": json.dumps({"action": "list"}),
                                },
                            }
                        ],
                        "finish_reason": "tool_calls",
                        "loop_stopped": False,
                    }

                with (
                    mock.patch.object(chat.engine, "stream_chat", side_effect=fake_stuck_stream),
                    mock.patch.object(chat.engine, "complete", return_value="{}"),
                ):
                    loop_events = asyncio.run(run_collect(cid_loop, "Loop forever"))
                self.assertEqual(loop_calls["n"], 5)
                self.assertEqual(loop_events[-1]["type"], "error")
                self.assertIn("repeated identical tool loop", loop_events[-1]["text"])

    def test_headless_browser_scroll_infinite_load_click_and_auth_guard(self) -> None:
        html_page = """<!doctype html>
<html>
<head><title>Kitsune Scroll Test</title></head>
<body style="margin:0;font-family:sans-serif">
  <div style="height:1000px;background:#eef;padding:24px">
    <h1>TOP_SECTION_MARKER</h1>
    <input id="note-input" placeholder="Type note">
    <button id="load-more-btn" onclick="document.getElementById('extra').textContent='CLICKED_EXTRA_CONTENT'">Load Extra</button>
    <div id="extra"></div>
  </div>
  <div style="height:1200px;background:#efe;padding:24px"><h2>MID_SECTION_MARKER</h2></div>
  <div id="bottom-zone" style="height:1000px;background:#fee;padding:24px"><h2>BOTTOM_SECTION_MARKER</h2></div>
  <div id="infinite-feed"></div>
  <script>
    let loaded = false;
    window.addEventListener('scroll', () => {
      if (!loaded && window.scrollY > 1400) {
        loaded = true;
        const d = document.createElement('div');
        d.style.height = '600px';
        d.style.padding = '24px';
        d.textContent = 'INFINITE_LOADED_ITEM_99';
        document.getElementById('infinite-feed').appendChild(d);
      }
    });
  </script>
</body>
</html>""".encode("utf-8")

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                self.wfile.write(html_page)

            def log_message(self, format, *args):  # noqa: A002
                pass

        srv = HTTPServer(("127.0.0.1", 0), Handler)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()

        try:
            with tempfile.TemporaryDirectory() as tmp:
                client, _ = self._make_client(tmp, allow_localhost=True)
                with client:
                    # 1. Auth & DNS-rebinding guards on new /api/browser/* routes
                    self.assertEqual(
                        client.get("/api/browser/status", headers={"Host": "evil.com:8157"}).status_code,
                        401,
                    )
                    self.assertEqual(
                        client.post("/api/browser/close", headers={"Origin": "https://evil.com"}).status_code,
                        401,
                    )
                    st = client.get("/api/browser/status").json()
                    self.assertTrue(st["available"], f"Chromium not found: {st}")
                    self.assertFalse(st["running"])

                    bag = getattr(client.app, "state").kitsune
                    tools = bag["tools"]
                    ws = Path(tmp) / "workspace"
                    pending: list[dict] = []
                    ctx = {
                        "conv_id": 7,
                        "workspace": ws,
                        "ledger": {},
                        "seen_notes": set(),
                        "pending_images": pending,
                    }

                    # 2. Non-http(s) URL schemes blocked
                    bad = run_tool(tools, "browser_open", {"url": "file:///etc/passwd"}, ctx)
                    self.assertIn("Only http:// and https://", bad)

                    # 3. Open tall JS page -> sees TOP_SECTION_MARKER + attaches JPEG screenshot
                    url = f"http://127.0.0.1:{port}/"
                    out_open = run_tool(tools, "browser_open", {"url": url, "wait_ms": 300, "screenshot": True}, ctx)
                    self.assertIn("Kitsune Scroll Test", out_open)
                    self.assertIn("TOP_SECTION_MARKER", out_open)
                    self.assertIn("AT TOP", out_open)
                    self.assertEqual(len(pending), 1)
                    self.assertEqual(client.get(pending[0]["url"]).status_code, 200)

                    # 4. Scroll down -> moves scrollY past top into MID_SECTION_MARKER
                    out_mid = run_tool(
                        tools, "browser_scroll",
                        {"direction": "down", "amount": 1.2, "wait_ms": 250, "screenshot": False},
                        ctx,
                    )
                    self.assertIn("MID_SECTION_MARKER", out_mid)
                    self.assertIn("delta +", out_mid)

                    # 5. Scroll to bottom -> triggers JS infinite scroll (+600px) and reveals INFINITE_LOADED_ITEM_99
                    out_bot = run_tool(
                        tools, "browser_scroll",
                        {"direction": "bottom", "wait_ms": 300, "screenshot": True},
                        ctx,
                    )
                    self.assertIn("Dynamic/infinite-scroll content loaded", out_bot)
                    # Scroll once more to reach the newly appended infinite-scroll div
                    out_inf = run_tool(
                        tools, "browser_scroll",
                        {"direction": "bottom", "wait_ms": 250, "screenshot": False},
                        ctx,
                    )
                    self.assertIn("INFINITE_LOADED_ITEM_99", out_inf)
                    self.assertIn("AT BOTTOM", out_inf)

                    # 6. Scroll back to top, click button, type input, read page
                    out_top = run_tool(tools, "browser_scroll", {"direction": "top", "wait_ms": 200, "screenshot": False}, ctx)
                    self.assertIn("AT TOP", out_top)
                    out_clk = run_tool(tools, "browser_click", {"text": "Load Extra", "wait_ms": 250, "screenshot": False}, ctx)
                    self.assertIn("CLICKED_EXTRA_CONTENT", out_clk)
                    out_typ = run_tool(tools, "browser_type", {"selector": "#note-input", "text": "hello fox"}, ctx)
                    self.assertIn("Typed into '#note-input'", out_typ)

                    # 7. Running status shows 1 active tab, then browser_close shuts Chrome down cleanly
                    st2 = client.get("/api/browser/status").json()
                    self.assertTrue(st2["running"])
                    self.assertEqual(st2["active_tabs"], 1)

                    out_close = run_tool(tools, "browser_close", {}, ctx)
                    self.assertIn("Closed browser tab", out_close)
                    st3 = client.get("/api/browser/status").json()
                    self.assertFalse(st3["running"])
                    self.assertEqual(st3["active_tabs"], 0)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_input_guard_auto_releases_unbalanced_and_timed_holds(self) -> None:
        import time as _time
        from kitsune.input_guard import KeyHoldGuard, analyze_command_inputs

        # 1. Parser detects unbalanced vs balanced ydotool & xdotool holds
        p_unbal = analyze_command_inputs("ydotool key 57:1 45:1; ydotool click 0x40; xdotool keydown space")
        self.assertEqual(p_unbal.ydotool_unbalanced, [45, 57])
        self.assertEqual(p_unbal.ydotool_mouse_unbalanced, [0x80])
        self.assertEqual(p_unbal.xdotool_unbalanced, ["space"])

        p_bal = analyze_command_inputs("ydotool key 57:1 57:0; ydotool click 0xC0; xdotool keydown a keyup a")
        self.assertFalse(p_bal.has_unbalanced)
        self.assertEqual(p_bal.ydotool_pressed, [57])

        # 2. Unbalanced press auto-releases immediately on command exit
        calls: list[list[str]] = []
        guard = KeyHoldGuard(max_hold_s=2.0, runner=lambda argv: calls.append(argv))
        out = guard.run_guarded("ydotool key 57:1 49:1", lambda: "exit code 0\n(no output)")
        self.assertIn("[input-guard]", out)
        self.assertTrue(any("49:0" in c and "57:0" in c for c in calls), calls)

        # 3. Balanced fast command does NOT emit redundant releases
        calls.clear()
        out_ok = guard.run_guarded("ydotool key 57:1 57:0", lambda: "exit code 0\n(no output)")
        self.assertNotIn("[input-guard]", out_ok)
        self.assertEqual(calls, [])

        # 4. Watchdog timer auto-releases keys held longer than max_hold_s DURING command execution
        calls.clear()
        fast_guard = KeyHoldGuard(max_hold_s=0.12, runner=lambda argv: calls.append(argv))
        observed_mid_run: list[int] = []

        def slow_hold() -> str:
            _time.sleep(0.32)
            observed_mid_run.append(len(calls))
            return "exit code 0\ndone"

        out_wd = fast_guard.run_guarded("ydotool key 32:1 32:0; xdotool keydown x keyup x", slow_hold)
        self.assertGreaterEqual(observed_mid_run[0], 2, f"Watchdog should have fired mid-run: {calls}")
        self.assertIn("watchdog auto-released", out_wd)
        self.assertTrue(any("32:0" in c for c in calls), calls)
        self.assertTrue(any("keyup" in c and "x" in c for c in calls), calls)

    def test_waterfox_bridge_xpi_rpc_select_scroll_and_auth_guards(self) -> None:
        import base64 as _b64
        import io as _io
        import zipfile as _zipfile
        from kitsune.waterfox import EXTENSION_ID, install_waterfox_extension

        with tempfile.TemporaryDirectory() as tmp:
            client, token = self._make_client(tmp, allow_localhost=True)
            with client:
                # 1. Auth & DNS-rebinding guards on Waterfox HTTP routes
                self.assertEqual(
                    client.get("/api/waterfox/status", headers={"Host": "evil.com:8157"}).status_code,
                    401,
                )
                self.assertEqual(
                    client.get("/api/waterfox/extension.xpi", headers={"Origin": "https://evil.com"}).status_code,
                    401,
                )
                self.assertEqual(
                    client.post("/api/waterfox/install", headers={"Host": "evil.com:8157"}).status_code,
                    401,
                )

                # 2. Download .xpi & validate ZIP contents + JS syntax with node --check
                r_xpi = client.get("/api/waterfox/extension.xpi")
                self.assertEqual(r_xpi.status_code, 200)
                self.assertEqual(r_xpi.headers["content-type"], "application/x-xpinstall")
                with _zipfile.ZipFile(_io.BytesIO(r_xpi.content)) as zf:
                    names = set(zf.namelist())
                    self.assertTrue({"manifest.json", "config.json", "background.js", "popup.html", "popup.js", "icon.svg"} <= names)
                    cfg = json.loads(zf.read("config.json").decode("utf-8"))
                    self.assertIn(f"/api/waterfox/ws?token={token}", cfg["ws_url"])
                    for js_name in ("background.js", "popup.js"):
                        js_tmp = Path(tmp) / js_name
                        js_tmp.write_bytes(zf.read(js_name))
                        chk = subprocess.run(["node", "--check", str(js_tmp)], capture_output=True, text=True)
                        self.assertEqual(chk.returncode, 0, f"{js_name} syntax error: {chk.stderr}")

                # 3. Profile installer writes .xpi + user.js cleanly
                fake_prof = Path(tmp) / "fake-wf-profile"
                fake_prof.mkdir()
                inst = install_waterfox_extension("http://127.0.0.1:8157", token, profile_dir=fake_prof)
                self.assertTrue(inst["installed"])
                self.assertTrue((fake_prof / "extensions" / f"{EXTENSION_ID}.xpi").is_file())
                self.assertIn('extensions.autoDisableScopes", 0', (fake_prof / "user.js").read_text(encoding="utf-8"))

                # 4. WebSocket rejects bad token and rejects evil webpage Origin
                with self.assertRaises(Exception):
                    with client.websocket_connect("/api/waterfox/ws?token=wrong-token") as ws:
                        ws.receive_text()
                with self.assertRaises(Exception):
                    with client.websocket_connect(
                        f"/api/waterfox/ws?token={token}",
                        headers={"Origin": "https://evil.com"},
                    ) as ws:
                        ws.receive_text()

                # 5. Authenticated WebSocket RPC executes waterfox_tabs & waterfox_select without mouse/keyboard
                bag = getattr(client.app, "state").kitsune
                tools = bag["tools"]
                pending: list[dict] = []
                ctx = {
                    "conv_id": 9,
                    "workspace": Path(tmp) / "workspace",
                    "ledger": {},
                    "seen_notes": set(),
                    "pending_images": pending,
                }
                tiny_jpg = _b64.b64encode(b"\xff\xd8\xff\xe0" + b"\x00" * 32 + b"\xff\xd9").decode("ascii")

                with client.websocket_connect(
                    f"/api/waterfox/ws?token={token}",
                    headers={"Origin": "moz-extension://test-addon-uuid"},
                ) as ws:
                    ws.send_text(json.dumps({"type": "hello", "browser": "waterfox", "version": "0.2.0"}))
                    self.assertTrue(client.get("/api/waterfox/status").json()["connected"])

                    results: dict[str, str] = {}

                    def run_wf_tools():
                        results["tabs"] = run_tool(tools, "waterfox_tabs", {}, ctx)
                        results["select"] = run_tool(
                            tools,
                            "waterfox_select",
                            {"selector": "#quality", "option_text": "1080p", "screenshot": True},
                            ctx,
                        )

                    worker = threading.Thread(target=run_wf_tools)
                    worker.start()

                    # Respond to list_tabs RPC
                    req1 = json.loads(ws.receive_text())
                    self.assertEqual(req1["action"], "list_tabs")
                    ws.send_text(json.dumps({
                        "id": req1["id"],
                        "ok": True,
                        "result": {"tabs": [{"id": 42, "active": True, "title": "Example Tab", "url": "https://example.com"}]},
                    }))

                    # Respond to select RPC
                    req2 = json.loads(ws.receive_text())
                    self.assertEqual(req2["action"], "select")
                    self.assertEqual(req2["params"]["option_text"], "1080p")
                    ws.send_text(json.dumps({
                        "id": req2["id"],
                        "ok": True,
                        "result": {
                            "tab_id": 42,
                            "selection": {"ok": True, "action": "select_option", "value": "1080", "label": "1080p"},
                            "snapshot": {
                                "url": "https://example.com",
                                "title": "Example Tab",
                                "scrollY": 0,
                                "maxScrollY": 1200,
                                "scrollHeight": 2100,
                                "percent": 0,
                                "atTop": True,
                                "atBottom": False,
                                "visibleText": "Selected 1080p",
                                "interactives": [],
                            },
                            "screenshot": f"data:image/jpeg;base64,{tiny_jpg}",
                        },
                    }))
                    worker.join(timeout=10)

                    self.assertIn("tab_id=42", results["tabs"])
                    self.assertIn("1080p", results["select"])
                    self.assertEqual(len(pending), 1)
                    self.assertEqual(client.get(pending[0]["url"]).status_code, 200)

    def test_waterfox_ad_hijack_defense_and_single_tab_reuse(self) -> None:
        """Verify Waterfox v0.3.0 ad-overlay filtering, direct same-tab nav, and single AI tab reuse."""
        import io as _io
        import zipfile as _zipfile
        from kitsune.browser import BrowserManager

        # 1. Verify background.js + injected DOM functions against a real ad-hijacked page in Chromium!
        ad_trap_html = """<!doctype html>
<html>
<head><title>Ad Trap Test</title></head>
<body style="margin:0;height:1200px;font-family:sans-serif">
  <div id="popunder-log">0</div>
  <ins class="adsbygoogle" style="display:block;width:300px;height:100px">
    <a id="banner-ad-link" href="https://doubleclick.net/adclick?id=1">Win Free Prize</a>
  </ins>
  <a id="real-link" href="/episode-2" target="_blank" style="display:inline-block;margin:40px;padding:12px 20px;background:#36f;color:#fff">Next Episode</a>
  <button id="real-btn" onclick="document.getElementById('btn-state').textContent='BTN_OK'" style="margin:40px;padding:12px 20px">Play Video</button>
  <div id="btn-state">idle</div>
  <!-- Nasty transparent clickjacking overlay covering the whole viewport -->
  <a id="invisible-trap" href="https://popads.net/popunder" style="position:fixed;inset:0;opacity:0.001;z-index:2147483647"></a>
  <script>
    document.addEventListener('click', () => {
      const el = document.getElementById('popunder-log');
      el.textContent = String(Number(el.textContent) + 1);
    }, true);
  </script>
</body>
</html>""".encode("utf-8")

        class AdHandler(BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                self.wfile.write(ad_trap_html)

            def log_message(self, format, *args):  # noqa: A002
                pass

        srv = HTTPServer(("127.0.0.1", 0), AdHandler)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()

        try:
            with tempfile.TemporaryDirectory() as tmp:
                client, token = self._make_client(tmp, allow_localhost=True)
                with client:
                    # Extract background.js from generated .xpi
                    r_xpi = client.get("/api/waterfox/extension.xpi")
                    self.assertEqual(r_xpi.status_code, 200)
                    with _zipfile.ZipFile(_io.BytesIO(r_xpi.content)) as zf:
                        bg_js = zf.read("background.js").decode("utf-8")
                        manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
                    self.assertEqual(manifest["version"], "0.3.0")

                    # Run background.js single-tab & popup-guard logic in Node with a mocked browser API!
                    node_harness = Path(tmp) / "test_bg.js"
                    node_harness.write_text(
                        """
const assert = require('assert');
let nextId = 100;
const tabs = new Map([
  [1, { id: 1, windowId: 1, active: true, status: 'complete', title: 'Kitsune', url: 'http://127.0.0.1:8157/' }],
]);
const createdListeners = [];
const updatedListeners = [];
const removedListeners = [];
let removedIds = [];

global.fetch = async () => ({ json: async () => ({ ws_url: '', http_url: 'http://127.0.0.1:8157' }) });
global.browser = {
  runtime: { getURL: () => '', getManifest: () => ({ version: '0.3.0' }), onMessage: { addListener: () => {} } },
  storage: { local: { get: async () => ({}), set: async () => {} } },
  browserAction: { setBadgeText: () => {}, setBadgeBackgroundColor: () => {} },
  windows: { update: async () => {} },
  tabs: {
    onCreated: { addListener: (fn) => createdListeners.push(fn) },
    onUpdated: { addListener: (fn) => updatedListeners.push(fn) },
    onRemoved: { addListener: (fn) => removedListeners.push(fn) },
    query: async (q) => {
      const arr = Array.from(tabs.values());
      if (q && q.active) return arr.filter((t) => t.active);
      return arr;
    },
    get: async (id) => {
      const t = tabs.get(id);
      if (!t) throw new Error('missing tab ' + id);
      return t;
    },
    create: async ({ url, active }) => {
      const id = nextId++;
      if (active) for (const t of tabs.values()) t.active = false;
      const tab = { id, windowId: 1, active: !!active, status: 'complete', title: 'New', url };
      tabs.set(id, tab);
      return tab;
    },
    update: async (id, patch) => {
      const tab = tabs.get(id);
      if (!tab) throw new Error('missing tab ' + id);
      if (patch.active) for (const t of tabs.values()) t.active = false;
      Object.assign(tab, patch);
      return tab;
    },
    remove: async (id) => {
      removedIds.push(id);
      tabs.delete(id);
      for (const fn of removedListeners) fn(id);
    },
    executeScript: async (id, { code }) => {
      if (code.includes('DOM_INSPECT') || code.includes('visibleLines')) {
        return [{ url: tabs.get(id).url, title: 'Mock', scrollY: 0, maxScrollY: 0, scrollHeight: 900, percent: 100, atTop: true, atBottom: true, visibleText: 'ok', interactives: [] }];
      }
      // Simulate clicking a button that spawns a rogue ad popup tab!
      const pop = { id: nextId++, windowId: 1, openerTabId: id, active: true, status: 'loading', url: 'https://exoclick.com/popunder?x=1' };
      tabs.set(pop.id, pop);
      for (const fn of createdListeners) fn(pop);
      return [{ found: true, tag: 'button', label: 'Play', neutralized_overlays: 1 }];
    },
    captureVisibleTab: async () => null,
  },
};
"""
                        + bg_js
                        + """
(async () => {
  await loadConfig();
  // 1. First waterfox_open creates ONE dedicated browsing tab (id=100), leaving Kitsune UI tab (id=1) intact
  const r1 = await handleAction('open_tab', { url: 'https://example.com/a', wait_ms: 10 });
  assert.strictEqual(r1.reused, false);
  assert.strictEqual(r1.tab_id, 100);
  assert.strictEqual(tabs.size, 2);

  // 2. Second waterfox_open REUSES tab 100 instead of opening tab 101!
  const r2 = await handleAction('open_tab', { url: 'https://example.com/b', wait_ms: 10 });
  assert.strictEqual(r2.reused, true);
  assert.strictEqual(r2.tab_id, 100);
  assert.strictEqual(tabs.size, 2);
  assert.strictEqual(tabs.get(100).url, 'https://example.com/b');

  // 3. Even if user focuses Kitsune UI tab (id=1), resolveTab() still targets AI browsing tab (id=100)
  await browser.tabs.update(1, { active: true });
  const resolved = await resolveTab(null);
  assert.strictEqual(resolved.id, 100);

  // 4. Direct navigation to known ad URL is blocked
  let blockedAdNav = false;
  try { await handleAction('open_tab', { url: 'https://popads.net/pop', wait_ms: 10 }); } catch (e) { blockedAdNav = /Blocked/.test(e.message); }
  assert.strictEqual(blockedAdNav, true);

  // 5. Clicking a button that spawns an exoclick popup tab auto-closes the rogue popup tab!
  const rClick = await handleAction('click', { text: 'Play', wait_ms: 200 });
  assert.strictEqual(rClick.blocked_popups.length, 1);
  assert.strictEqual(tabs.size, 2);
  assert.strictEqual(removedIds.length, 1);
  console.log('BG_TESTS_OK');
})().catch((e) => { console.error(e); process.exit(1); });
""",
                        encoding="utf-8",
                    )
                    run_bg = subprocess.run(["node", str(node_harness)], capture_output=True, text=True, timeout=15)
                    self.assertEqual(run_bg.returncode, 0, run_bg.stdout + "\n" + run_bg.stderr)
                    self.assertIn("BG_TESTS_OK", run_bg.stdout)

                    # 2. Extract AD_HELPER_JS, DOM_INSPECT_FN, DOM_CLICK_FN & run them in real Chromium against AdHandler!
                    extractor = Path(tmp) / "extract_fns.js"
                    extractor.write_text(
                        "global.browser={runtime:{getURL:()=>'',getManifest:()=>({version:'0.3.0'}),onMessage:{addListener:()=>{}}},storage:{local:{get:async()=>({})}},browserAction:{setBadgeText:()=>{},setBadgeBackgroundColor:()=>{}},tabs:{onCreated:{addListener:()=>{}},onUpdated:{addListener:()=>{}},onRemoved:{addListener:()=>{}}}};\n"
                        "global.fetch=async()=>({json:async()=>({})});\n"
                        + bg_js
                        + "\nconsole.log(JSON.stringify({inspect: DOM_INSPECT_FN, click: DOM_CLICK_FN}));\n",
                        encoding="utf-8",
                    )
                    ext_out = subprocess.run(["node", str(extractor)], capture_output=True, text=True, check=True)
                    fns = json.loads(ext_out.stdout.strip().splitlines()[-1])

                    bm = BrowserManager(Path(tmp) / "caps")
                    try:
                        bm.open_url(99, f"http://127.0.0.1:{port}/", wait_ms=200, screenshot=False)
                        tab = bm._tabs[99]
                        # Inspect must exclude both #invisible-trap and #banner-ad-link, keeping real controls
                        snap = tab.eval_js(f"({fns['inspect']})({{}})")
                        sels = [el["selector"] for el in snap["interactives"]]
                        self.assertIn("#real-link", sels)
                        self.assertIn("#real-btn", sels)
                        self.assertNotIn("#invisible-trap", sels)
                        self.assertNotIn("#banner-ad-link", sels)

                        # Clicking #invisible-trap directly is refused by ad-guard
                        ad_res = tab.eval_js(f"({fns['click']})({{selector: '#invisible-trap'}})")
                        self.assertFalse(ad_res["found"])
                        self.assertTrue(ad_res["blocked_ad"])

                        # Clicking #real-link neutralizes #invisible-trap and returns navigate_url WITHOUT triggering document popunder listener!
                        link_res = tab.eval_js(f"({fns['click']})({{text: 'Next Episode'}})")
                        self.assertTrue(link_res["found"])
                        self.assertEqual(link_res["neutralized_overlays"], 1)
                        self.assertTrue(link_res["navigate_url"].endswith("/episode-2"))
                        self.assertEqual(tab.eval_js("document.getElementById('popunder-log').textContent"), "0")

                        # Clicking #real-btn activates button cleanly
                        btn_res = tab.eval_js(f"({fns['click']})({{text: 'Play Video'}})")
                        self.assertTrue(btn_res["found"])
                        self.assertEqual(tab.eval_js("document.getElementById('btn-state').textContent"), "BTN_OK")
                    finally:
                        bm.close_all()
        finally:
            srv.shutdown()
            srv.server_close()

    def test_token_auto_optimizer_routing_compaction_pruning_and_enable_tools(self) -> None:
        from kitsune.optimizer import (
            adaptive_round_thinking,
            build_optimized_schemas,
            distill_tool_output,
            optimize_messages_for_llm,
            select_tool_groups,
        )

        with tempfile.TemporaryDirectory() as tmp:
            client, _ = self._make_client(tmp, allow_localhost=True)
            with client:
                # 1. Auth & DNS-rebinding guard on /api/optimizer/status
                self.assertEqual(
                    client.get("/api/optimizer/status", headers={"Host": "evil.com:8157"}).status_code,
                    401,
                )
                st = client.get("/api/optimizer/status").json()
                self.assertEqual(st["mode"], "balanced")

                # Settings supports balanced / aggressive / off
                for m in ("aggressive", "off", "balanced"):
                    r = client.post("/api/settings", json={"optimize_mode": m})
                    self.assertEqual(r.status_code, 200)
                    self.assertEqual(r.json()["optimize_mode"], m)

                bag = getattr(client.app, "state").kitsune
                tools = bag["tools"]

                # 2. Casual chat activates ONLY core (8 compact tools) and cuts >85% of tool-schema tokens!
                g_chat = select_tool_groups("Hey, how are you doing today?", available_tools=tools)
                self.assertEqual(g_chat, {"core"})
                opt_chat, full_tok, chat_tok = build_optimized_schemas(tools, g_chat, mode="balanced")
                self.assertEqual(len(opt_chat), 8)
                self.assertGreater(full_tok, 5000)
                self.assertLess(chat_tok, full_tok * 0.20)  # >80% schema token savings!

                # 3. Waterfox request activates waterfox (NOT duplicate 7 Chromium browser_* tools)
                g_wf = select_tool_groups(
                    "Scroll down on this website and click next",
                    available_tools=tools,
                    waterfox_connected=True,
                )
                self.assertIn("waterfox", g_wf)
                self.assertNotIn("browser", g_wf)
                opt_wf, _, wf_tok = build_optimized_schemas(tools, g_wf, mode="balanced")
                self.assertLess(wf_tok, full_tok * 0.38)

                # 4. Distiller strips ANSI escapes and trims giant DOM dumps
                noisy = "\x1b[31mError\x1b[0m\n\n\n\n" + ("DOM line\n" * 1500)
                distilled = distill_tool_output("waterfox_read", noisy, mode="balanced")
                self.assertNotIn("\x1b[31m", distilled)
                self.assertIn("trimmed", distilled)
                self.assertLess(len(distilled), 8200)

                # 5. Rolling context & vision pruner compresses old-turn tools + stale screenshots
                big_dom = "URL: https://example.com\nTitle: Demo\nScroll: y=900px\n" + ("item text\n" * 800)
                fake_hist = [
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": "old question"},
                    {"role": "assistant", "content": "", "tool_calls": [{"id": "t0", "function": {"name": "waterfox_read", "arguments": "{}"}}]},
                    {"role": "tool", "tool_call_id": "t0", "name": "waterfox_read", "content": big_dom},
                    {"role": "assistant", "content": "old answer"},
                    {"role": "user", "content": "new question"},
                    {"role": "assistant", "content": "", "tool_calls": [{"id": "t1", "function": {"name": "waterfox_scroll", "arguments": "{}"}}]},
                    {"role": "tool", "tool_call_id": "t1", "name": "waterfox_scroll", "content": big_dom},
                    {"role": "user", "content": [{"type": "text", "text": "Here are the captured image(s)..."}, {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AAA"}}]},
                    {"role": "assistant", "content": "", "tool_calls": [{"id": "t2", "function": {"name": "waterfox_scroll", "arguments": "{}"}}]},
                    {"role": "tool", "tool_call_id": "t2", "name": "waterfox_scroll", "content": big_dom},
                    {"role": "user", "content": [{"type": "text", "text": "Here are the captured image(s)..."}, {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,BBB"}}]},
                    {"role": "assistant", "content": "", "tool_calls": [{"id": "t3", "function": {"name": "waterfox_scroll", "arguments": "{}"}}]},
                    {"role": "tool", "tool_call_id": "t3", "name": "waterfox_scroll", "content": big_dom},
                    {"role": "user", "content": [{"type": "text", "text": "Here are the captured image(s)..."}, {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,CCC"}}]},
                    {"role": "assistant", "content": "", "tool_calls": [{"id": "t4", "function": {"name": "waterfox_scroll", "arguments": "{}"}}]},
                    {"role": "tool", "tool_call_id": "t4", "name": "waterfox_scroll", "content": big_dom},
                ]
                pruned_msgs, stats = optimize_messages_for_llm(fake_hist, mode="balanced")
                self.assertGreater(stats["saved_tokens"], 3000)
                self.assertGreaterEqual(stats["pruned_tools"], 2)  # old turn t0 + stale in-turn t1
                self.assertEqual(stats["pruned_images"], 1)       # kept latest 2 screenshots, dropped oldest
                # Latest tool output t4 remains verbatim!
                self.assertEqual(pruned_msgs[-1]["content"], big_dom)

                # 6. Adaptive thinking steps down routine follow-up rounds but restores on error
                self.assertEqual(adaptive_round_thinking("auto", "code", 0, False, "balanced"), "code")
                self.assertEqual(adaptive_round_thinking("auto", "code", 2, False, "balanced"), "light")
                self.assertEqual(adaptive_round_thinking("auto", "code", 2, True, "balanced"), "code")
                self.assertEqual(adaptive_round_thinking("full", "full", 2, False, "balanced"), "full")

                # 7. Mid-turn `enable_tools` dynamically unlocks dormant group & updates schemas on next round!
                chat = bag["chat"]
                db = bag["db"]
                cid = db.create_conversation("opt-unlock")["id"]
                seen_tool_counts: list[int] = []

                async def fake_unlock_stream(messages, tools=None, thinking="auto"):
                    seen_tool_counts.append(len(tools or []))
                    if len(seen_tool_counts) == 1:
                        yield {
                            "type": "final",
                            "content": "",
                            "reasoning": "",
                            "tool_calls": [{
                                "id": "en1",
                                "type": "function",
                                "function": {"name": "enable_tools", "arguments": json.dumps({"groups": ["files"]})},
                            }],
                            "finish_reason": "tool_calls",
                            "loop_stopped": False,
                        }
                    else:
                        yield {"type": "delta", "text": "Unlocked files!"}
                        yield {
                            "type": "final",
                            "content": "Unlocked files!",
                            "reasoning": "",
                            "tool_calls": [],
                            "finish_reason": "stop",
                            "loop_stopped": False,
                        }

                async def run_collect():
                    evs = []
                    async for ev in chat.turn(cid, "Hello there!", auto_approve=True):
                        evs.append(ev)
                    return evs

                with (
                    mock.patch.object(chat.engine, "stream_chat", side_effect=fake_unlock_stream),
                    mock.patch.object(chat.engine, "complete", return_value="{}"),
                ):
                    evs = asyncio.run(run_collect())
                # Round 0 sent only 8 core tools; after enable_tools(['files']), round 1 sent 16 tools!
                self.assertEqual(seen_tool_counts, [8, 16])
                self.assertGreater(evs[0]["schema_tokens_saved"], 4500)
                opt_live = client.get("/api/optimizer/status").json()
                self.assertGreaterEqual(opt_live["calls_optimized"], 2)
                self.assertGreater(opt_live["total_tokens_saved"], 8000)


if __name__ == "__main__":
    unittest.main()
