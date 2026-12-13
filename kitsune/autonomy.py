"""Autonomy worker: proactive check-ins delivered as native desktop pings/actions
(with optional journal archiving). Runs fully autonomous turns (approvals
pre-granted) in the agent's inbox conversation and pings the user's desktop with
clickable Open / Quick Reply / Dismiss actions.
"""
from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Any

from . import settings as settings_mod
from .db import DB
from .desktop import dispatch_desktop_ping

AGENT_CONV_TITLE = "🦊 Agent (autonomous)"


class AutonomyWorker:
    def __init__(
        self,
        db: DB,
        chat,
        lock: asyncio.Lock | None = None,
        data_dir: Path | None = None,
        base_url: str = "http://127.0.0.1:8157",
        icon_path: Path | None = None,
    ):
        self.db = db
        self.chat = chat
        self.lock = lock or asyncio.Lock()
        self.data_dir = data_dir
        self.base_url = base_url.rstrip("/")
        self.icon_path = icon_path
        self._task: asyncio.Task | None = None
        self._loop_ref: asyncio.AbstractEventLoop | None = None
        self._stop = asyncio.Event()
        self._last_checkin = time.time()

    def start(self) -> None:
        self._loop_ref = asyncio.get_running_loop()
        self._task = asyncio.create_task(self._loop())

    async def stop(self) -> None:
        self._stop.set()
        if self._task:
            self._task.cancel()

    async def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                await self.tick()
            except Exception as e:  # noqa: BLE001
                print(f"[autonomy] tick error: {e}")
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=30)
            except asyncio.TimeoutError:
                pass

    async def tick(self, force: bool = False) -> bool:
        cfg = settings_mod.load(self.data_dir).get("autonomy", {})
        if not cfg.get("enabled", False) and not force:
            return False
        interval = max(1, int(cfg.get("interval_minutes", 15))) * 60
        now = time.time()
        if not force and now - self._last_checkin < interval:
            return False
        self._last_checkin = now
        await self.check_in(force=force)
        return True

    def notify_desktop(
        self,
        title: str,
        body: str,
        *,
        conv_id: int | None = None,
        card_id: int | None = None,
        urgency: str = "normal",
        force_sound: bool | None = None,
    ) -> dict[str, Any]:
        """Fire a native KDE/Wayland desktop ping wired to Open / Quick Reply / Dismiss."""
        cfg = settings_mod.load(self.data_dir).get("autonomy", {})
        play_sound = bool(cfg.get("ping_sound", True)) if force_sound is None else force_sound
        open_url = f"{self.base_url}/?conv={conv_id}" if conv_id else self.base_url

        def _mark_read() -> None:
            if card_id is not None:
                self.db.mark_card_read(card_id)

        async def _handle_reply(reply_text: str) -> None:
            _mark_read()
            target_cid = conv_id
            if target_cid is None:
                c = self.db.get_or_create_conversation(AGENT_CONV_TITLE)
                target_cid = c["id"]
            async with self.lock:
                answer = await self.chat.run_text(target_cid, reply_text)
            self.notify_desktop(
                "🦊 Kitsune replied",
                answer[:500],
                conv_id=target_cid,
                urgency="normal",
            )

        return dispatch_desktop_ping(
            title,
            body,
            open_url=open_url,
            icon_path=self.icon_path,
            urgency=urgency,
            play_sound=play_sound,
            allow_reply=True,
            on_open=_mark_read,
            on_reply=_handle_reply,
            on_dismiss=_mark_read,
            event_loop=self._loop_ref,
        )

    async def check_in(self, force: bool = False) -> dict[str, Any]:
        cfg = settings_mod.load(self.data_dir).get("autonomy", {})
        prompt = cfg.get("proactive_prompt") or settings_mod.DEFAULTS["autonomy"]["proactive_prompt"]
        conv = self.db.get_or_create_conversation(AGENT_CONV_TITLE)
        async with self.lock:
            text = await self.chat.run_text(conv["id"], prompt)

        want_desktop = bool(cfg.get("notify_desktop", True))
        want_card = bool(cfg.get("save_card", False))
        card_id: int | None = None
        ping_res: dict[str, Any] = {"delivered": False}

        if want_card:
            card_id = self.db.add_card("🦊 Autonomous check-in", text[:2000], None, conv["id"])

        if want_desktop:
            ping_res = self.notify_desktop(
                "🦊 Kitsune check-in",
                text[:500],
                conv_id=conv["id"],
                card_id=card_id,
            )

        # Fallback: if desktop ping wasn't delivered AND card wasn't saved, keep a card so it's never lost.
        if not ping_res.get("delivered") and card_id is None:
            card_id = self.db.add_card("🦊 Autonomous check-in", text[:2000], None, conv["id"])

        return {
            "text": text,
            "conversation_id": conv["id"],
            "card_id": card_id,
            "ping": ping_res,
        }

    def send_test_ping(self) -> dict[str, Any]:
        """Send an immediate interactive test ping to verify KDE desktop notifications + actions."""
        conv = self.db.get_or_create_conversation(AGENT_CONV_TITLE)
        return self.notify_desktop(
            "🦊 Kitsune is connected!",
            "Autonomy pings now appear right on your desktop. Click 'Open in Kitsune' or 'Quick Reply' to try it.",
            conv_id=conv["id"],
        )
