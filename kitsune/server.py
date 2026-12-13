"""Kitsune server: FastAPI app, Auth Gate, REST + SSE chat, Accounts, Files, Skills, Scratch, /v1."""
from __future__ import annotations

import asyncio
import json
import os
import secrets
import time
import urllib.parse
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import httpx
from fastapi import BackgroundTasks, FastAPI, Request, WebSocket
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from . import settings as settings_mod
from .accounts import AccountStore, detect_cli_tools
from .autonomy import AutonomyWorker
from .background import ChatTitler, Compactor, MemoryExtractor
from .browser import BrowserManager
from .chat import ApprovalManager, ChatSession, QuestionManager
from .config import Config, load_config
from .db import DB
from .desktop import capture_screen, desktop_status, latest_capture
from .engine import Engine
from .files import FileAccessError, FileManager, FileRoot
from .input_guard import KeyHoldGuard
from .knowledge import KnowledgeIndex
from .media import MediaError, extract_video_frames, is_image, is_video, prepare_image
from .memory import MemoryStore
from .optimizer import TokenOptimizerTracker
from .scratch import ScratchPersonaStore
from .skill_review import SkillReviewer
from .skills import SkillStore
from .system_status import SystemStatusReader
from .thinking import resolve_thinking_level
from .tools import build_tools
from .triggers import TRIGGER_ACTIONS, TRIGGER_MODES, TriggerRunner
from .waterfox import WaterfoxBridge, build_xpi_bytes, install_waterfox_extension

STATIC_DIR = Path(__file__).parent / "static"
SESSION_COOKIE = "kitsune_session"
VERSION = "0.2.0"
_LOOPBACK_HOSTS = {"127.0.0.1", "::1", "localhost", "testclient"}
_ALLOWED_LOCAL_HOSTNAMES = {"127.0.0.1", "localhost", "::1"}


def create_app(config: Optional[Config] = None) -> FastAPI:
    config = config or load_config()
    data_dir = Path(config.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    workspace_dir = data_dir / "workspace"
    workspace_dir.mkdir(exist_ok=True)
    skills_dir = data_dir / "skills"
    skills_dir.mkdir(exist_ok=True)
    knowledge_dir = data_dir / "knowledge"
    knowledge_dir.mkdir(exist_ok=True)
    captures_dir = data_dir / "captures"
    captures_dir.mkdir(exist_ok=True)
    scripts_dir = data_dir / "trigger-scripts"
    scripts_dir.mkdir(exist_ok=True)

    db = DB(data_dir / "kitsune.db")
    memory = MemoryStore(db)
    skills = SkillStore(skills_dir)
    knowledge = KnowledgeIndex(data_dir / "knowledge.db", knowledge_dir)
    accounts = AccountStore(data_dir)
    scratch_personas = ScratchPersonaStore(data_dir)
    file_manager = FileManager([
        FileRoot("Workspace", workspace_dir, read_only=False),
        FileRoot("Knowledge", knowledge_dir, read_only=False),
        FileRoot("Skills", skills_dir, read_only=False),
        FileRoot("Trigger Scripts", scripts_dir, read_only=False),
    ])
    system_status = SystemStatusReader(data_dir)

    ui_settings = settings_mod.load(data_dir)
    # Seed runtime defaults from config when settings.json doesn't specify them yet.
    if not ui_settings.get("engine_base_url"):
        ui_settings["engine_base_url"] = config.engine_base_url
    if not ui_settings.get("engine_model") and config.engine_model:
        ui_settings["engine_model"] = config.engine_model
    if not ui_settings.get("engine_api_key") and config.engine_api_key:
        ui_settings["engine_api_key"] = config.engine_api_key
    if "allow_localhost" not in ui_settings:
        ui_settings["allow_localhost"] = config.allow_localhost
    else:
        # Respect explicit config.allow_localhost when settings file does not exist yet
        if not (data_dir / "settings.json").exists():
            ui_settings["allow_localhost"] = config.allow_localhost
    if not (data_dir / "settings.json").exists():
        ui_settings["max_tool_rounds"] = config.max_tool_rounds
        ui_settings["optimize_mode"] = config.optimize_mode

    engine = Engine(
        ui_settings.get("engine_base_url") or config.engine_base_url,
        ui_settings.get("engine_api_key") or config.engine_api_key,
        ui_settings.get("engine_model") or config.engine_model,
    )
    approvals = ApprovalManager()
    questions = QuestionManager()
    browser = BrowserManager(captures_dir)
    waterfox = WaterfoxBridge(captures_dir)
    input_guard = KeyHoldGuard(max_hold_s=3.0)
    optimizer_tracker = TokenOptimizerTracker()
    tools = build_tools(
        db, memory, workspace_dir,
        skills=skills, accounts=accounts, knowledge=knowledge,
        browser=browser, waterfox=waterfox, input_guard=input_guard,
    )
    compactor = Compactor(db, engine, config.compact_after_tokens, config.keep_recent_messages)
    extractor = MemoryExtractor(db, engine, config.memory_extraction)
    titler = ChatTitler(db, engine)
    skill_reviewer = SkillReviewer(db, skills, engine, data_dir)
    session = ChatSession(
        db,
        engine,
        memory,
        workspace_dir,
        approvals,
        tools,
        compactor=compactor,
        extractor=extractor,
        titler=titler,
        skills=skills,
        accounts=accounts,
        knowledge=knowledge,
        skill_reviewer=skill_reviewer,
        questions=questions,
        browser=browser,
        waterfox=waterfox,
        optimizer_tracker=optimizer_tracker,
        settings=ui_settings,
    )
    triggers = TriggerRunner(db, workspace_dir, agent_runner=None, accounts=accounts, scripts_dir=scripts_dir)

    token_file = data_dir / "access-token.txt"
    if config.access_token:
        access_token = config.access_token.strip()
    elif token_file.exists() and token_file.read_text(encoding="utf-8").strip():
        access_token = token_file.read_text(encoding="utf-8").strip()
    else:
        access_token = secrets.token_urlsafe(24)
        token_file.write_text(access_token, encoding="utf-8")
        try:
            token_file.chmod(0o600)
        except OSError:
            pass

    # -- agent-driven autonomous turns --------------------------------------
    autonomy_lock = asyncio.Lock()

    async def agent_runner(trigger_name: str, prompt: str) -> str | None:
        conv = db.get_or_create_conversation(f"🤖 {trigger_name}")
        async with autonomy_lock:
            return await session.run_text(conv["id"], prompt)

    triggers.agent_runner = agent_runner
    base_url = f"http://{config.host}:{config.port}"
    icon_path = STATIC_DIR / "kitsune-icon.svg"
    autonomy = AutonomyWorker(
        db, session, lock=autonomy_lock, data_dir=data_dir,
        base_url=base_url, icon_path=icon_path,
    )
    triggers.ping_notifier = autonomy.notify_desktop
    session.ping_notifier = autonomy.notify_desktop

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        db.expire_pending()
        db.backup(data_dir / "backups", keep=5)
        await asyncio.to_thread(knowledge.reindex)
        triggers.start()
        autonomy.start()
        try:
            yield
        finally:
            await triggers.stop()
            await autonomy.stop()
            input_guard.release_all_tracked()
            browser.close_all()
            knowledge.close()
            db.close()

    app = FastAPI(title="Kitsune", version=VERSION, lifespan=lifespan)

    # -- auth helpers (Rhodes.Core AccessGate pattern) ----------------------
    def _token_matches(candidate: str | None) -> bool:
        if not candidate or not access_token:
            return False
        return secrets.compare_digest(candidate.strip(), access_token)

    def _extract_hostname(host_value: str) -> str | None:
        raw = (host_value or "").strip()
        if not raw or any(c in raw for c in (" ", "\t", "\r", "\n", "@", "/", "\\")):
            return None
        try:
            parsed = urllib.parse.urlsplit(f"http://{raw}")
            return (parsed.hostname or "").lower() or None
        except ValueError:
            return None

    def _is_localhost(request: Request) -> bool:
        # Never trust loopback bypass if proxied from outside.
        if request.headers.get("x-forwarded-for") or request.headers.get("x-real-ip"):
            return False
        client_host = request.client.host if request.client else ""
        if client_host not in _LOOPBACK_HOSTS:
            return False

        # Defend against DNS rebinding: require Host header to explicitly name loopback.
        allowed = (
            _ALLOWED_LOCAL_HOSTNAMES | {"testserver"}
            if client_host == "testclient"
            else _ALLOWED_LOCAL_HOSTNAMES
        )
        req_hostname = _extract_hostname(request.headers.get("host", ""))
        if req_hostname not in allowed:
            return False

        # Defend against cross-origin browser requests (CSRF) targeting localhost.
        origin = request.headers.get("origin", "").strip()
        if origin:
            try:
                origin_host = (urllib.parse.urlsplit(origin).hostname or "").lower()
            except ValueError:
                return False
            if origin_host not in allowed:
                return False
        return True

    def authorized(request: Request) -> bool:
        if not access_token:
            return True
        if bool(ui_settings.get("allow_localhost", True)) and _is_localhost(request):
            return True
        if _token_matches(request.cookies.get(SESSION_COOKIE)):
            return True
        auth = request.headers.get("authorization", "")
        if auth.lower().startswith("bearer ") and _token_matches(auth[7:]):
            return True
        if _token_matches(request.headers.get("x-kitsune-token")):
            return True
        if _token_matches(request.query_params.get("token")):
            return True
        return False

    def deny() -> JSONResponse:
        return JSONResponse(
            {"error": "unauthorized", "detail": "Sign in with your Kitsune access token."},
            status_code=401,
        )

    # -- auth endpoints -----------------------------------------------------
    @app.get("/api/auth/status")
    async def auth_status(request: Request):
        allow_local = bool(ui_settings.get("allow_localhost", True))
        return {
            "authenticated": authorized(request),
            "auth_required": bool(access_token) and not (allow_local and _is_localhost(request)),
            "allow_localhost": allow_local,
            "is_localhost": _is_localhost(request),
        }

    @app.post("/api/auth/login")
    async def auth_login(request: Request):
        try:
            body = await request.json()
        except Exception:
            return JSONResponse({"error": "invalid JSON"}, status_code=400)
        cand = str(body.get("token") or "").strip()
        if not _token_matches(cand):
            return JSONResponse({"error": "invalid access token"}, status_code=401)
        resp = JSONResponse({"ok": True})
        resp.set_cookie(
            key=SESSION_COOKIE,
            value=access_token,
            httponly=True,
            samesite="lax",
            max_age=60 * 60 * 24 * 30,
            path="/",
        )
        return resp

    @app.post("/api/auth/logout")
    async def auth_logout():
        resp = JSONResponse({"ok": True})
        resp.delete_cookie(SESSION_COOKIE, path="/")
        return resp

    @app.get("/api/auth/token")
    async def auth_get_token(request: Request):
        if not authorized(request):
            return deny()
        return {"token": access_token, "token_file": str(token_file)}

    # -- health / state -----------------------------------------------------
    health_ts: float = 0.0
    health_data: dict | None = None

    @app.get("/api/health")
    async def health(request: Request):
        nonlocal health_ts, health_data
        now = time.time()
        if health_data is not None and (now - health_ts) < 4.0:
            cached = dict(health_data)
            cached["authenticated"] = authorized(request)
            return cached
        eng = await engine.health()
        data = {
            "ok": True,
            "version": VERSION,
            "engine": eng,
            "auth_required": bool(access_token) and not (bool(ui_settings.get("allow_localhost", True)) and _is_localhost(request)),
            "allow_localhost": bool(ui_settings.get("allow_localhost", True)),
            "authenticated": authorized(request),
            "workspace": str(workspace_dir),
        }
        health_ts = now
        health_data = data
        return data

    # -- system vitals & native desktop screen vision -----------------------
    @app.get("/api/system/status")
    async def get_system_status(request: Request):
        if not authorized(request):
            return deny()
        return await system_status.read()

    @app.get("/api/optimizer/status")
    async def get_optimizer_status(request: Request):
        if not authorized(request):
            return deny()
        return optimizer_tracker.snapshot(ui_settings.get("optimize_mode", "balanced"))

    @app.get("/api/browser/status")
    async def get_browser_status(request: Request):
        if not authorized(request):
            return deny()
        return browser.status()

    @app.post("/api/browser/close")
    async def close_browser(request: Request):
        if not authorized(request):
            return deny()
        try:
            body = await request.json() if (await request.body()) else {}
        except Exception:
            body = {}
        cid = body.get("conversation_id")
        if cid is not None:
            closed = await asyncio.to_thread(browser.close_tab, int(cid))
            return {"ok": True, "closed": closed}
        await asyncio.to_thread(browser.close_all)
        return {"ok": True, "closed": True}

    # -- Waterfox Bridge (WebSocket + XPI install + status) -----------------
    @app.websocket("/api/waterfox/ws")
    async def waterfox_ws(ws: WebSocket):
        # Strictly require loopback client, non-webpage Origin, and valid access token
        client_host = ws.client.host if ws.client else ""
        if client_host not in _LOOPBACK_HOSTS:
            await ws.close(code=1008)
            return
        if ws.headers.get("x-forwarded-for") or ws.headers.get("x-real-ip"):
            await ws.close(code=1008)
            return
        origin = (ws.headers.get("origin") or "").strip().lower()
        if origin and not origin.startswith("moz-extension://"):
            await ws.close(code=1008)
            return
        tok = ws.query_params.get("token") or ""
        if not _token_matches(tok):
            await ws.close(code=1008)
            return
        await waterfox.handle_ws(ws)

    @app.get("/api/waterfox/status")
    async def get_waterfox_status(request: Request):
        if not authorized(request):
            return deny()
        return waterfox.status()

    @app.get("/api/waterfox/extension.xpi")
    async def download_waterfox_xpi(request: Request):
        if not authorized(request):
            return deny()
        xpi = build_xpi_bytes(base_url, access_token, icon_path=icon_path)
        return Response(
            content=xpi,
            media_type="application/x-xpinstall",
            headers={"Content-Disposition": 'inline; filename="kitsune-waterfox@local.xpi"'},
        )

    @app.post("/api/waterfox/install")
    async def install_waterfox_ext(request: Request):
        if not authorized(request):
            return deny()
        res = await asyncio.to_thread(
            install_waterfox_extension, base_url, access_token, icon_path=icon_path
        )
        status_code = 200 if res.get("installed") else 404
        return JSONResponse(res, status_code=status_code)

    @app.get("/api/screen/status")
    async def get_screen_status(request: Request):
        if not authorized(request):
            return deny()
        return await asyncio.to_thread(desktop_status)

    @app.post("/api/screen/capture")
    async def post_screen_capture(request: Request):
        if not authorized(request):
            return deny()
        try:
            body = await request.json() if (await request.body()) else {}
        except Exception:
            body = {}
        mode = str(body.get("mode") or "fullscreen")
        delay_ms = int(body.get("delay_ms") or 0)
        try:
            cap = await asyncio.to_thread(capture_screen, captures_dir, mode, delay_ms)
            return {"ok": True, **cap}
        except (ValueError, RuntimeError) as e:
            return JSONResponse({"error": str(e)}, status_code=400)

    @app.get("/api/screen/captures/{filename}")
    async def get_screen_capture(filename: str, request: Request):
        if not authorized(request):
            return deny()
        clean = Path(filename).name
        if clean != filename or "/" in filename or "\\" in filename or ".." in filename:
            return JSONResponse({"error": "invalid filename"}, status_code=400)
        fp = (captures_dir.resolve() / clean).resolve()
        if not fp.is_relative_to(captures_dir.resolve()) or not fp.is_file():
            return JSONResponse({"error": "capture not found"}, status_code=404)
        ext = fp.suffix.lower()
        ctype = "image/jpeg" if ext in (".jpg", ".jpeg") else "image/png"
        return FileResponse(fp, media_type=ctype)

    @app.post("/api/system/screenshot")
    async def capture_screenshot(request: Request):
        if not authorized(request):
            return deny()
        try:
            cap = await asyncio.to_thread(capture_screen, captures_dir, "fullscreen", 0)
            return {
                "ok": True,
                "path": cap["path"],
                "method": cap["backend"],
                "url": cap["url"],
                "filename": cap["filename"],
                "width": cap.get("width"),
                "height": cap.get("height"),
            }
        except (ValueError, RuntimeError) as e:
            return JSONResponse({"ok": False, "error": str(e)}, status_code=500)

    @app.get("/api/system/screenshot/latest")
    async def get_latest_screenshot(request: Request):
        if not authorized(request):
            return deny()
        latest = latest_capture(captures_dir)
        if latest is None:
            return JSONResponse({"error": "no screenshots yet"}, status_code=404)
        ext = latest.suffix.lower()
        ctype = "image/jpeg" if ext in (".jpg", ".jpeg") else "image/png"
        return FileResponse(latest, media_type=ctype)

    # -- conversations ------------------------------------------------------
    @app.get("/api/conversations")
    async def list_convs(request: Request):
        if not authorized(request):
            return deny()
        return {"conversations": db.list_conversations()}

    @app.post("/api/conversations")
    async def new_conversation(request: Request):
        if not authorized(request):
            return deny()
        body = await request.json()
        title = (body.get("title") or "New chat").strip()
        manual = bool(body.get("manual", False))
        conv = db.create_conversation(title, manual=manual)
        return {"conversation": conv}

    @app.get("/api/conversations/{cid}")
    async def get_conversation(cid: int, request: Request):
        if not authorized(request):
            return deny()
        conv = db.get_conversation(cid)
        if not conv:
            return JSONResponse({"error": "not found"}, status_code=404)
        return {
            "conversation": conv,
            "messages": db.messages(cid),
            "todos": db.list_todos(cid),
            "token_stats": db.active_token_stats(cid),
            "compact_after": config.compact_after_tokens,
        }

    @app.post("/api/conversations/{cid}/compact")
    async def compact_conversation(cid: int, request: Request):
        if not authorized(request):
            return deny()
        if not db.get_conversation(cid):
            return JSONResponse({"error": "not found"}, status_code=404)
        # Allow manual compaction even below threshold if there are enough messages
        prev_thresh = compactor.compact_after
        compactor.compact_after = 0
        try:
            compacted = await compactor.maybe_compact(cid)
        finally:
            compactor.compact_after = prev_thresh
        return {
            "ok": True,
            "compacted": compacted,
            "token_stats": db.active_token_stats(cid),
        }

    @app.delete("/api/conversations/{cid}")
    async def delete_conversation(cid: int, request: Request):
        if not authorized(request):
            return deny()
        session.cancel_turn(cid)
        session.clear_conversation_state(cid)
        db.delete_conversation(cid)
        return {"ok": True}

    @app.post("/api/conversations/{cid}/rename")
    async def rename_conversation(cid: int, request: Request):
        if not authorized(request):
            return deny()
        body = await request.json()
        db.rename_conversation(cid, body.get("title", "New chat"), manual=True)
        return {"ok": True}

    @app.post("/api/conversations/{cid}/pin")
    async def pin_conversation(cid: int, request: Request):
        if not authorized(request):
            return deny()
        body = await request.json()
        db.set_conversation_pinned(cid, bool(body.get("pinned", True)))
        return {"ok": True}

    # -- chat (SSE) ---------------------------------------------------------
    def _stream_turn(
        cid: int,
        text: str,
        thinking: str,
        auto_ap: bool,
        images: list[str] | None = None,
        max_tool_rounds: int | None = None,
    ) -> StreamingResponse:
        async def gen():
            try:
                async for ev in session.turn(
                    cid,
                    text,
                    thinking=thinking,
                    auto_approve=auto_ap,
                    max_tool_rounds=max_tool_rounds,
                    images=images,
                ):
                    yield f"event: {ev['type']}\ndata: {json.dumps(ev, ensure_ascii=False)}\n\n"
            except Exception as e:  # noqa: BLE001
                yield f"event: error\ndata: {json.dumps({'text': str(e)})}\n\n"

        return StreamingResponse(
            gen(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.post("/api/chat")
    async def chat(request: Request):
        if not authorized(request):
            return deny()
        body = await request.json()
        cid = body.get("conversation_id")
        text = (body.get("message") or "").strip()
        images = body.get("images") if isinstance(body.get("images"), list) else None
        if not cid or (not text and not images):
            return JSONResponse({"error": "conversation_id and message required"}, status_code=400)
        if not db.get_conversation(cid):
            return JSONResponse({"error": "conversation not found"}, status_code=404)
        if not text and images:
            text = "What is on my screen right now?"
        thinking = body.get("thinking") or ui_settings.get("thinking_default", "auto")
        auto_ap = bool(body.get("auto_approve", False)) or bool(ui_settings.get("auto_approve", False))
        req_rounds = body.get("max_tool_rounds")
        max_rounds = settings_mod.clamp_tool_rounds(req_rounds) if req_rounds is not None else None
        return _stream_turn(cid, text, thinking, auto_ap, images=images, max_tool_rounds=max_rounds)

    @app.post("/api/chat/{cid}/stop")
    async def stop_chat(cid: int, request: Request):
        if not authorized(request):
            return deny()
        return {"ok": True, "stopped": session.cancel_turn(cid)}

    @app.post("/api/chat/{cid}/regenerate")
    async def regenerate_chat(cid: int, request: Request):
        if not authorized(request):
            return deny()
        if not db.get_conversation(cid):
            return JSONResponse({"error": "conversation not found"}, status_code=404)
        body = await request.json() if (await request.body()) else {}
        user_text = db.pop_last_turn_for_regenerate(cid)
        if not user_text:
            return JSONResponse({"error": "nothing to regenerate"}, status_code=400)
        thinking = body.get("thinking") or ui_settings.get("thinking_default", "auto")
        auto_ap = bool(body.get("auto_approve", False)) or bool(ui_settings.get("auto_approve", False))
        return _stream_turn(cid, user_text, thinking, auto_ap)

    @app.post("/api/chat/upload")
    async def chat_upload_media(request: Request, name: str = "upload.png", frames: int = 6):
        """Upload a user image or video for multimodal chat inspection."""
        if not authorized(request):
            return deny()
        data = await request.body()
        if not data:
            return JSONResponse({"error": "Empty upload"}, status_code=400)
        if len(data) > 100 * 1024 * 1024:
            return JSONResponse({"error": "Media file too large (100 MB limit)"}, status_code=413)

        clean_name = Path(name or "upload.png").name
        ext = Path(clean_name).suffix.lower() or ".png"
        uploads_tmp = data_dir / "uploads"
        uploads_tmp.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d-%H%M%S") + f"-{secrets.token_hex(3)}"
        saved_raw = uploads_tmp / f"{stamp}{ext}"
        saved_raw.write_bytes(data)

        try:
            if is_video(clean_name):
                res = await asyncio.to_thread(
                    extract_video_frames, saved_raw, captures_dir, 0.0, None, max(1, min(12, int(frames or 6)))
                )
                return {
                    "ok": True,
                    "kind": "video",
                    "name": clean_name,
                    "info": res["info"],
                    "frames": res["frames"],
                }
            if is_image(clean_name) or ext in (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".tiff", ".tif"):
                cap = await asyncio.to_thread(prepare_image, saved_raw, captures_dir, None, 1600, "upload")
                return {"ok": True, "kind": "image", "name": clean_name, **cap}
            return JSONResponse(
                {"error": f"Unsupported media type '{ext}'. Upload an image (PNG/JPG/WebP/GIF) or video (MP4/MKV/WebM/MOV)."},
                status_code=400,
            )
        except MediaError as e:
            return JSONResponse({"error": str(e)}, status_code=400)
        finally:
            saved_raw.unlink(missing_ok=True)

    # -- approvals & ask_user questions -------------------------------------
    @app.get("/api/approvals/pending")
    async def pending_approvals(request: Request):
        if not authorized(request):
            return deny()
        return {"approvals": db.pending_approvals()}

    @app.post("/api/approvals/{aid}")
    async def resolve_approval(aid: int, request: Request):
        if not authorized(request):
            return deny()
        body = await request.json()
        ok = approvals.resolve(db, aid, bool(body.get("approved")), body.get("reason", ""))
        return {"ok": ok}

    @app.post("/api/questions/{qid}")
    async def answer_question(qid: str, request: Request):
        if not authorized(request):
            return deny()
        body = await request.json()
        ok = questions.answer(qid, str(body.get("answer") or ""))
        return {"ok": ok}

    # -- memory (+ manual add/edit/undo) ------------------------------------
    @app.get("/api/memories")
    async def list_memories(request: Request):
        if not authorized(request):
            return deny()
        return {"memories": memory.all(), "undo_count": memory.undo_count()}

    @app.post("/api/memories")
    async def create_memory(request: Request):
        if not authorized(request):
            return deny()
        body = await request.json()
        text = (body.get("text") or "").strip()
        kind = body.get("kind") or "fact"
        if not text:
            return JSONResponse({"error": "text is required"}, status_code=400)
        mid = memory.save(text, kind)
        if mid is None:
            return JSONResponse({"error": "memory already exists"}, status_code=409)
        return {"ok": True, "id": mid}

    @app.put("/api/memories/{mid}")
    async def edit_memory(mid: int, request: Request):
        if not authorized(request):
            return deny()
        body = await request.json()
        ok = memory.update(mid, body.get("text", ""), body.get("kind"))
        if not ok:
            return JSONResponse({"error": "memory not found or empty text"}, status_code=404)
        return {"ok": True}

    @app.delete("/api/memories/{mid}")
    async def delete_memory(mid: int, request: Request):
        if not authorized(request):
            return deny()
        memory.delete(mid)
        return {"ok": True, "undo_count": memory.undo_count()}

    @app.post("/api/memories/undo")
    async def undo_memory(request: Request):
        if not authorized(request):
            return deny()
        restored = memory.undo_last()
        if not restored:
            return JSONResponse({"error": "nothing to undo"}, status_code=404)
        return {"ok": True, "restored": restored, "undo_count": memory.undo_count()}

    @app.post("/api/memories/tidy")
    async def tidy_memories(request: Request):
        if not authorized(request):
            return deny()
        try:
            proposals = await skill_reviewer.tidy_memories()
            return {"ok": True, "proposals": proposals}
        except Exception as e:  # noqa: BLE001
            return JSONResponse({"error": str(e)}, status_code=500)

    @app.post("/api/memories/tidy/apply")
    async def apply_memory_tidy(request: Request):
        if not authorized(request):
            return deny()
        body = await request.json()
        action = str(body.get("action") or "").lower()
        ids = [int(i) for i in (body.get("ids") or []) if str(i).isdigit()]
        if not ids:
            return JSONResponse({"error": "ids required"}, status_code=400)
        if action == "delete":
            for mid in ids:
                memory.delete(mid)
            return {"ok": True, "undo_count": memory.undo_count()}
        if action == "merge":
            new_text = str(body.get("new_text") or "").strip()
            if not new_text:
                return JSONResponse({"error": "new_text required"}, status_code=400)
            memory.update(ids[0], new_text)
            for mid in ids[1:]:
                memory.delete(mid)
            return {"ok": True, "undo_count": memory.undo_count()}
        return JSONResponse({"error": "action must be merge or delete"}, status_code=400)

    # -- persona / settings -------------------------------------------------
    @app.get("/api/persona")
    async def get_persona(request: Request):
        if not authorized(request):
            return deny()
        return {"text": settings_mod.load(data_dir).get("persona", "")}

    @app.post("/api/persona")
    async def set_persona(request: Request):
        if not authorized(request):
            return deny()
        body = await request.json()
        s = settings_mod.update({"persona": body.get("text", "")}, data_dir)
        ui_settings.update(s)
        return {"ok": True}

    @app.get("/api/settings")
    async def get_settings(request: Request):
        if not authorized(request):
            return deny()
        s = settings_mod.load(data_dir)
        s["autonomy_active"] = bool(s.get("autonomy", {}).get("enabled", False))
        s["engine_base_url"] = engine.base_url
        s["engine_model"] = engine.model
        s["has_engine_api_key"] = bool(engine.api_key)
        s["engine_api_key"] = ""  # never leak raw API key
        s["allow_localhost"] = bool(ui_settings.get("allow_localhost", True))
        return s

    @app.post("/api/settings")
    async def set_settings(request: Request):
        if not authorized(request):
            return deny()
        body = await request.json()
        allowed = (
            "persona",
            "instructions",
            "auto_approve",
            "max_tool_rounds",
            "optimize_mode",
            "autonomy",
            "thinking_default",
            "review_mode",
            "transcribe_command",
            "allow_localhost",
            "engine_base_url",
            "engine_model",
            "engine_api_key",
        )
        patch = {k: v for k, v in body.items() if k in allowed}
        # Avoid wiping saved engine_api_key when client sends empty string intentionally unchanged
        if patch.get("engine_api_key") == "" and not body.get("clear_engine_api_key"):
            patch.pop("engine_api_key", None)

        s = settings_mod.update(patch, data_dir)
        ui_settings.update(s)

        if any(k in patch for k in ("engine_base_url", "engine_model", "engine_api_key")):
            engine.reconfigure(
                base_url=patch.get("engine_base_url"),
                model=patch.get("engine_model"),
                api_key=patch.get("engine_api_key"),
            )
            nonlocal health_ts
            health_ts = 0.0

        resp = dict(s)
        resp["engine_api_key"] = ""
        resp["has_engine_api_key"] = bool(engine.api_key)
        return resp

    # -- autonomous agent & cards -------------------------------------------
    @app.post("/api/agent/checkin")
    async def agent_checkin(request: Request):
        if not authorized(request):
            return deny()
        res = await autonomy.check_in()
        return {"ok": True, **res}

    @app.post("/api/autonomy/test-ping")
    async def test_desktop_ping(request: Request):
        if not authorized(request):
            return deny()
        res = autonomy.send_test_ping()
        return {"ok": bool(res.get("delivered")), **res}

    @app.get("/api/cards")
    async def list_cards(request: Request):
        if not authorized(request):
            return deny()
        return {"cards": db.list_cards(limit=60)}

    @app.post("/api/cards/read-all")
    async def mark_all_cards_read(request: Request):
        if not authorized(request):
            return deny()
        db.mark_all_cards_read()
        return {"ok": True}

    @app.post("/api/cards/{cid}/read")
    async def mark_card_read(cid: int, request: Request):
        if not authorized(request):
            return deny()
        db.mark_card_read(cid)
        return {"ok": True}

    @app.delete("/api/cards/{cid}")
    async def delete_card(cid: int, request: Request):
        if not authorized(request):
            return deny()
        db.delete_card(cid)
        return {"ok": True}

    # -- triggers / scheduled jobs ------------------------------------------
    @app.get("/api/triggers")
    async def list_triggers(request: Request):
        if not authorized(request):
            return deny()
        return {
            "triggers": db.list_triggers(),
            "modes": list(TRIGGER_MODES),
            "actions": list(TRIGGER_ACTIONS),
            "scripts": triggers.list_scripts(),
        }

    @app.post("/api/triggers")
    async def add_trigger(request: Request):
        if not authorized(request):
            return deny()
        body = await request.json()
        name = (body.get("name") or "").strip()
        command = (body.get("command") or "").strip()
        mode = (body.get("mode") or "command").strip().lower()
        action = (body.get("action") or "card").strip().lower()
        wake_prompt = (body.get("wake_prompt") or "").strip()
        check_on_wake = bool(body.get("check_on_wake", True))
        cfg_obj = body.get("config") if isinstance(body.get("config"), dict) else {}
        interval_s = max(60, int(body.get("interval_s") or 3600))
        if mode not in TRIGGER_MODES:
            return JSONResponse(
                {"error": f"mode must be one of: {', '.join(TRIGGER_MODES)}"},
                status_code=400,
            )
        if action not in TRIGGER_ACTIONS:
            return JSONResponse(
                {"error": f"action must be one of: {', '.join(TRIGGER_ACTIONS)}"},
                status_code=400,
            )
        if not command:
            command = str(
                cfg_obj.get("url")
                or cfg_obj.get("path")
                or cfg_obj.get("file")
                or cfg_obj.get("at")
                or ("webhook" if mode == "webhook" else "")
            ).strip()
        if not name or not command:
            return JSONResponse({"error": "name and target/command required"}, status_code=400)
        tid = db.add_trigger(
            name, command, interval_s, mode, cfg_obj,
            action=action, wake_prompt=wake_prompt, check_on_wake=check_on_wake,
        )
        return {"ok": True, "id": tid}

    @app.post("/api/triggers/webhook/{name}")
    async def webhook_trigger(name: str, request: Request):
        if not authorized(request):
            return deny()
        try:
            payload = await request.json()
        except Exception:
            payload = (await request.body()).decode(errors="replace")
        try:
            res = await triggers.fire_webhook(name, payload)
            return {"ok": True, **res}
        except ValueError as e:
            return JSONResponse({"error": str(e)}, status_code=404)

    @app.post("/api/triggers/{tid}/run")
    async def run_trigger_now(tid: int, request: Request):
        if not authorized(request):
            return deny()
        try:
            res = await triggers.run_now(tid)
            return {"ok": True, **res}
        except ValueError as e:
            return JSONResponse({"error": str(e)}, status_code=404)

    @app.post("/api/triggers/{tid}/toggle")
    async def toggle_trigger(tid: int, request: Request):
        if not authorized(request):
            return deny()
        body = await request.json()
        db.set_trigger_enabled(tid, bool(body.get("enabled", True)))
        return {"ok": True}

    @app.delete("/api/triggers/{tid}")
    async def delete_trigger(tid: int, request: Request):
        if not authorized(request):
            return deny()
        db.delete_trigger(tid)
        return {"ok": True}

    # -- connected accounts (GitHub first-class + others) -------------------
    @app.get("/api/accounts")
    async def list_accounts(request: Request):
        if not authorized(request):
            return deny()
        cli_status = await asyncio.to_thread(detect_cli_tools)
        return {"accounts": accounts.list_public(), "cli_tools": cli_status}

    @app.post("/api/accounts/github/connect")
    async def connect_github(request: Request):
        if not authorized(request):
            return deny()
        body = await request.json()
        try:
            acc = await accounts.connect_github(body.get("token", ""))
            return {"ok": True, "account": acc}
        except ValueError as e:
            return JSONResponse({"error": str(e)}, status_code=400)

    @app.post("/api/accounts/github/import-cli")
    async def import_github_cli(request: Request):
        if not authorized(request):
            return deny()
        try:
            acc = await accounts.import_github_from_gh_cli()
            return {"ok": True, "account": acc}
        except ValueError as e:
            return JSONResponse({"error": str(e)}, status_code=400)

    @app.post("/api/accounts/github/test")
    async def test_github(request: Request):
        if not authorized(request):
            return deny()
        try:
            acc = await accounts.test_github()
            return {"ok": True, "account": acc}
        except ValueError as e:
            return JSONResponse({"error": str(e)}, status_code=400)

    @app.get("/api/accounts/github/repos")
    async def github_repos(request: Request, q: str = "", limit: int = 30):
        if not authorized(request):
            return deny()
        try:
            repos = await accounts.list_github_repos(query=q, limit=limit)
            return {"repos": repos}
        except ValueError as e:
            return JSONResponse({"error": str(e)}, status_code=400)

    @app.get("/api/accounts/github/notifications")
    async def github_notifications(request: Request, limit: int = 20):
        if not authorized(request):
            return deny()
        try:
            items = await accounts.list_github_notifications(limit=limit)
            return {"notifications": items}
        except ValueError as e:
            return JSONResponse({"error": str(e)}, status_code=400)

    @app.get("/api/accounts/github/issues")
    async def github_issues(request: Request, repo: str, state: str = "open", limit: int = 20):
        if not authorized(request):
            return deny()
        try:
            items = await accounts.list_github_issues(repo, state=state, limit=limit)
            return {"issues": items}
        except ValueError as e:
            return JSONResponse({"error": str(e)}, status_code=400)

    @app.post("/api/accounts/github/clone")
    async def github_clone(request: Request):
        if not authorized(request):
            return deny()
        body = await request.json()
        try:
            res = await asyncio.to_thread(
                accounts.clone_repo_sync,
                body.get("repo", ""),
                workspace_dir,
                body.get("folder", ""),
            )
            return {"ok": True, **res}
        except ValueError as e:
            return JSONResponse({"error": str(e)}, status_code=400)

    @app.post("/api/accounts/{provider}/connect")
    async def connect_provider(provider: str, request: Request):
        if not authorized(request):
            return deny()
        body = await request.json()
        try:
            acc = await accounts.connect_provider(provider, body)
            return {"ok": True, "account": acc}
        except ValueError as e:
            return JSONResponse({"error": str(e)}, status_code=400)

    @app.post("/api/accounts/{provider}/webhook-test")
    async def test_webhook(provider: str, request: Request):
        if not authorized(request):
            return deny()
        try:
            msg = await accounts.send_webhook(provider, "🦊 Kitsune test notification — webhook connected!")
            return {"ok": True, "message": msg}
        except ValueError as e:
            return JSONResponse({"error": str(e)}, status_code=400)

    @app.delete("/api/accounts/{provider}")
    async def disconnect_provider(provider: str, request: Request):
        if not authorized(request):
            return deny()
        accounts.disconnect(provider)
        return {"ok": True}

    # -- knowledge & document index (from Rhodes.Core) ----------------------
    @app.get("/api/knowledge/stats")
    async def knowledge_stats(request: Request):
        if not authorized(request):
            return deny()
        return knowledge.stats()

    @app.get("/api/knowledge/files")
    async def knowledge_files(request: Request, collection: str = ""):
        if not authorized(request):
            return deny()
        col = collection.strip() or None
        return {"files": knowledge.list_files(collection=col), **knowledge.stats()}

    @app.get("/api/knowledge/search")
    async def knowledge_search(request: Request, q: str = "", collection: str = "", limit: int = 15):
        if not authorized(request):
            return deny()
        col = collection.strip() or None
        return {"results": knowledge.search(q, collection=col, limit=limit)}

    @app.get("/api/knowledge/read")
    async def knowledge_read(request: Request, path: str = "", start: int = 1, end: int = 120):
        if not authorized(request):
            return deny()
        res = knowledge.read_lines(path, start_line=start, end_line=end)
        if not res:
            return JSONResponse({"error": "document not found"}, status_code=404)
        return res

    @app.post("/api/knowledge/reindex")
    async def knowledge_reindex(request: Request):
        if not authorized(request):
            return deny()
        summary = await asyncio.to_thread(knowledge.reindex)
        return {"ok": True, **summary}

    @app.post("/api/knowledge/upload")
    async def knowledge_upload(request: Request, collection: str = "General", name: str = ""):
        if not authorized(request):
            return deny()
        data = await request.body()
        if len(data) > 20 * 1024 * 1024:
            return JSONResponse({"error": "File too large (20 MB limit)"}, status_code=413)
        try:
            res = await asyncio.to_thread(knowledge.add_document, collection, name or "document.txt", data)
            return {"ok": True, **res}
        except ValueError as e:
            return JSONResponse({"error": str(e)}, status_code=400)

    @app.delete("/api/knowledge/file")
    async def knowledge_delete(request: Request, path: str = ""):
        if not authorized(request):
            return deny()
        ok = knowledge.delete_document(path)
        if not ok:
            return JSONResponse({"error": "document not found"}, status_code=404)
        return {"ok": True, **knowledge.stats()}

    # -- skills & learned proposals (from Rhodes.Core) ----------------------
    @app.get("/api/skills")
    async def list_skills(request: Request):
        if not authorized(request):
            return deny()
        return {"skills": skills.list(), "proposals": skills.list_proposals()}

    @app.get("/api/skills/proposals")
    async def list_skill_proposals(request: Request):
        if not authorized(request):
            return deny()
        return {"proposals": skills.list_proposals()}

    @app.post("/api/skills/review")
    async def review_skills_now(request: Request):
        if not authorized(request):
            return deny()
        try:
            body = await request.json() if (await request.body()) else {}
        except Exception:
            body = {}
        cid = body.get("conversation_id")
        res = await skill_reviewer.review_recent(conv_id=cid, force=bool(body.get("force", True)))
        return {"ok": True, **res}

    @app.post("/api/skills/proposals/{pid}/verify")
    async def verify_skill_proposal(pid: str, request: Request):
        if not authorized(request):
            return deny()
        try:
            ver = await skill_reviewer.verify_proposal(pid)
            return {"ok": True, "verification": ver}
        except ValueError as e:
            return JSONResponse({"error": str(e)}, status_code=404)

    @app.post("/api/skills/proposals/{pid}/accept")
    async def accept_skill_proposal(pid: str, request: Request):
        if not authorized(request):
            return deny()
        try:
            saved = skills.accept_proposal(pid)
            return {"ok": True, "skill": saved}
        except ValueError as e:
            return JSONResponse({"error": str(e)}, status_code=404)

    @app.delete("/api/skills/proposals/{pid}")
    async def reject_skill_proposal(pid: str, request: Request):
        if not authorized(request):
            return deny()
        ok = skills.reject_proposal(pid)
        if not ok:
            return JSONResponse({"error": "proposal not found"}, status_code=404)
        return {"ok": True}

    @app.get("/api/skills/{name}")
    async def get_skill(name: str, request: Request):
        if not authorized(request):
            return deny()
        s = skills.read(name, record_view=False)
        if not s:
            return JSONResponse({"error": "skill not found"}, status_code=404)
        return {"skill": s}

    @app.post("/api/skills")
    async def save_skill(request: Request):
        if not authorized(request):
            return deny()
        body = await request.json()
        try:
            saved = skills.save(
                body.get("name", ""),
                body.get("description", ""),
                body.get("content", ""),
            )
            return {"ok": True, "skill": saved}
        except ValueError as e:
            return JSONResponse({"error": str(e)}, status_code=400)

    @app.delete("/api/skills/{name}")
    async def archive_skill(name: str, request: Request):
        if not authorized(request):
            return deny()
        ok = skills.archive(name)
        if not ok:
            return JSONResponse({"error": "skill not found"}, status_code=404)
        return {"ok": True}

    # -- workspace files browser (from Rhodes.Core) -------------------------
    @app.get("/api/files/roots")
    async def files_roots(request: Request):
        if not authorized(request):
            return deny()
        return {"roots": file_manager.list_roots()}

    @app.get("/api/files/list")
    async def files_list(request: Request, root: str = "Workspace", path: str = ""):
        if not authorized(request):
            return deny()
        try:
            return file_manager.list_dir(root, path)
        except FileAccessError as e:
            return JSONResponse({"error": str(e)}, status_code=400)

    @app.get("/api/files/preview")
    async def files_preview(request: Request, root: str = "Workspace", path: str = ""):
        if not authorized(request):
            return deny()
        try:
            return file_manager.preview(root, path)
        except FileAccessError as e:
            return JSONResponse({"error": str(e)}, status_code=400)

    @app.get("/api/files/raw")
    async def files_raw(request: Request, root: str = "Workspace", path: str = "", download: bool = False):
        if not authorized(request):
            return deny()
        try:
            fp, ctype, force_dl = file_manager.raw_file(root, path)
            filename = fp.name if (download or force_dl) else None
            return FileResponse(fp, media_type=ctype, filename=filename)
        except FileAccessError as e:
            return JSONResponse({"error": str(e)}, status_code=400)

    @app.get("/api/files/zip")
    async def files_zip(
        request: Request,
        background_tasks: BackgroundTasks,
        root: str = "Workspace",
        path: str = "",
    ):
        if not authorized(request):
            return deny()
        try:
            tmp_path, dl_name = await asyncio.to_thread(file_manager.create_zip, root, path)
            background_tasks.add_task(lambda p=tmp_path: p.unlink(missing_ok=True))
            return FileResponse(tmp_path, media_type="application/zip", filename=dl_name)
        except FileAccessError as e:
            return JSONResponse({"error": str(e)}, status_code=400)

    @app.post("/api/files/folder")
    async def files_mkdir(request: Request):
        if not authorized(request):
            return deny()
        body = await request.json()
        try:
            name = file_manager.create_folder(
                body.get("root", "Workspace"), body.get("path", ""), body.get("name", "")
            )
            return {"ok": True, "name": name}
        except FileAccessError as e:
            return JSONResponse({"error": str(e)}, status_code=400)

    @app.post("/api/files/rename")
    async def files_rename(request: Request):
        if not authorized(request):
            return deny()
        body = await request.json()
        try:
            name = file_manager.rename(
                body.get("root", "Workspace"), body.get("path", ""), body.get("name", "")
            )
            return {"ok": True, "name": name}
        except FileAccessError as e:
            return JSONResponse({"error": str(e)}, status_code=400)

    @app.post("/api/files/delete")
    async def files_delete(request: Request):
        if not authorized(request):
            return deny()
        body = await request.json()
        try:
            trashed = file_manager.move_to_trash(body.get("root", "Workspace"), body.get("path", ""))
            return {"ok": True, "trashed": trashed}
        except FileAccessError as e:
            return JSONResponse({"error": str(e)}, status_code=400)

    @app.post("/api/files/upload")
    async def files_upload(request: Request, root: str = "Workspace", path: str = "", name: str = ""):
        if not authorized(request):
            return deny()
        data = await request.body()
        if len(data) > 50 * 1024 * 1024:
            return JSONResponse({"error": "File too large (50 MB limit)"}, status_code=413)
        try:
            saved = file_manager.save_upload(root, path, name or "upload.bin", data)
            return {"ok": True, "name": saved}
        except FileAccessError as e:
            return JSONResponse({"error": str(e)}, status_code=400)

    # -- scratch chat (throwaway sandbox from Rhodes.Core) ------------------
    @app.get("/api/scratch/personas")
    async def list_scratch_personas(request: Request):
        if not authorized(request):
            return deny()
        return {"personas": scratch_personas.list_personas()}

    @app.post("/api/scratch/personas")
    async def save_scratch_persona(request: Request):
        if not authorized(request):
            return deny()
        body = await request.json()
        try:
            items = scratch_personas.save(
                body.get("name", ""),
                body.get("system_prompt", ""),
                body.get("temperature", 0.7),
                body.get("thinking", "auto"),
            )
            return {"ok": True, "personas": items}
        except ValueError as e:
            return JSONResponse({"error": str(e)}, status_code=400)

    @app.delete("/api/scratch/personas/{name}")
    async def delete_scratch_persona(name: str, request: Request):
        if not authorized(request):
            return deny()
        try:
            items = scratch_personas.delete(name)
            return {"ok": True, "personas": items}
        except ValueError as e:
            return JSONResponse({"error": str(e)}, status_code=404)

    @app.post("/api/scratch/stream")
    async def scratch_stream(request: Request):
        if not authorized(request):
            return deny()
        body = await request.json()
        raw_msgs = body.get("messages") or []
        if not raw_msgs or raw_msgs[-1].get("role") != "user":
            return JSONResponse({"error": "Last message must be from user"}, status_code=400)
        messages: list[dict] = []
        sys_prompt = (body.get("system_prompt") or "").strip()
        if sys_prompt:
            messages.append({"role": "system", "content": sys_prompt})
        for m in raw_msgs:
            role = "assistant" if m.get("role") == "assistant" else "user"
            messages.append({"role": role, "content": str(m.get("content") or "")})
        last_user = messages[-1]["content"]
        thinking = resolve_thinking_level(body.get("thinking", "auto"), last_user)
        temperature = body.get("temperature")

        async def gen():
            try:
                async for ev in engine.stream_chat(
                    messages, tools=None, thinking=thinking, temperature=temperature
                ):
                    yield f"event: {ev['type']}\ndata: {json.dumps(ev, ensure_ascii=False)}\n\n"
            except Exception as e:  # noqa: BLE001
                yield f"event: error\ndata: {json.dumps({'text': str(e)})}\n\n"

        return StreamingResponse(
            gen(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    # -- /v1 OpenAI-compatible IDE endpoint (kitsune + kitsune-direct) ------
    @app.get("/v1/models")
    async def v1_models(request: Request):
        if not authorized(request):
            return deny()
        try:
            upstream_models = await engine.list_models()
        except Exception:
            upstream_models = []
        ids = ["kitsune", "kitsune-direct", *[m for m in upstream_models if m not in ("kitsune", "kitsune-direct")]]
        return {
            "object": "list",
            "data": [{"id": m, "object": "model", "owned_by": "kitsune"} for m in ids],
        }

    @app.post("/v1/chat/completions")
    async def v1_completions(request: Request):
        if not authorized(request):
            return deny()
        body = await request.json()
        req_model = body.get("model") or ""
        stream = bool(body.get("stream"))

        # Full Kitsune agent mode (memory + skills + tools, like Rhodes `closure` model)
        if req_model == "kitsune":
            msgs = body.get("messages") or []
            user_msgs = [m for m in msgs if m.get("role") == "user"]
            if not user_msgs:
                return JSONResponse({"error": "at least one user message is required"}, status_code=400)
            first_text = str(user_msgs[0].get("content") or "")
            latest_text = str(user_msgs[-1].get("content") or "")
            conv = db.get_or_create_conversation(f"IDE: {first_text[:36]}")
            cid = conv["id"]
            cmpl_id = f"chatcmpl-kitsune-{int(time.time())}"

            if stream:
                async def ide_stream():
                    async for ev in session.turn(cid, latest_text, thinking="code", auto_approve=True):
                        if ev["type"] == "delta":
                            chunk = {
                                "id": cmpl_id,
                                "object": "chat.completion.chunk",
                                "created": int(time.time()),
                                "model": "kitsune",
                                "choices": [{"index": 0, "delta": {"content": ev["text"]}, "finish_reason": None}],
                            }
                            yield f"data: {json.dumps(chunk)}\n\n"
                        elif ev["type"] == "done":
                            end_chunk = {
                                "id": cmpl_id,
                                "object": "chat.completion.chunk",
                                "created": int(time.time()),
                                "model": "kitsune",
                                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                            }
                            yield f"data: {json.dumps(end_chunk)}\n\n"
                            yield "data: [DONE]\n\n"

                return StreamingResponse(ide_stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})

            reply = await session.run_text(cid, latest_text, thinking="code")
            return {
                "id": cmpl_id,
                "object": "chat.completion",
                "created": int(time.time()),
                "model": "kitsune",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": reply}, "finish_reason": "stop"}],
            }

        # Direct passthrough to engine (`kitsune-direct` or specific model ID)
        payload = {k: v for k, v in body.items() if k != "model"}
        try:
            payload["model"] = (
                await engine.resolve_default_model()
                if not req_model or req_model == "kitsune-direct"
                else req_model
            )
        except Exception as e:
            return JSONResponse({"error": f"Engine unreachable: {e}"}, status_code=503)

        url = engine.base_url + "/chat/completions"
        headers = engine._headers()
        if stream:
            async def upstream():
                async with httpx.AsyncClient(timeout=httpx.Timeout(900, connect=10)) as client:
                    async with client.stream("POST", url, json=payload, headers=headers) as resp:
                        async for line in resp.aiter_lines():
                            yield line + "\n"

            return StreamingResponse(upstream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})

        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(900, connect=10)) as client:
                r = await client.post(url, json=payload, headers=headers)
            try:
                return JSONResponse(r.json(), status_code=r.status_code)
            except Exception:
                return JSONResponse({"error": r.text[:500]}, status_code=r.status_code)
        except httpx.HTTPError as e:
            return JSONResponse({"error": f"Upstream engine error: {e}"}, status_code=502)

    # -- static UI ----------------------------------------------------------
    @app.get("/")
    async def index():
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/favicon.ico")
    async def favicon():
        svg = STATIC_DIR / "kitsune-icon.svg"
        if svg.exists():
            return FileResponse(svg, media_type="image/svg+xml")
        return JSONResponse({}, status_code=404)

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    # Expose internals cleanly for tests & debugging
    app.state.kitsune = {
        "config": config,
        "db": db,
        "engine": engine,
        "memory": memory,
        "skills": skills,
        "knowledge": knowledge,
        "accounts": accounts,
        "files": file_manager,
        "scratch": scratch_personas,
        "system_status": system_status,
        "chat": session,
        "tools": tools,
        "approvals": approvals,
        "access_token": access_token,
        "settings": ui_settings,
        "autonomy": autonomy,
        "browser": browser,
        "waterfox": waterfox,
        "input_guard": input_guard,
        "optimizer": optimizer_tracker,
    }
    return app


def main() -> None:
    import uvicorn

    config = load_config()
    app = create_app(config)
    print(f"🦊 Kitsune v{VERSION} starting at http://{config.host}:{config.port}")
    uvicorn.run(app, host=config.host, port=config.port)


if __name__ == "__main__":
    main()
