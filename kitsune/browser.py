"""Headless Chromium CDP browser manager for Kitsune.

Gives Kitsune real web browsing with JavaScript rendering, smooth scrolling
(including infinite-scroll / lazy-loaded pages and inner scrollable containers),
clicking, form typing, visible-viewport text extraction, and viewport/full-page
screenshots that feed directly into Kitsune's multimodal vision pipeline.

Uses Chrome DevTools Protocol (CDP) directly over `websockets.sync.client` +
`httpx` — zero Playwright/Selenium dependency overhead and automatic process
cleanup on server shutdown.
"""
from __future__ import annotations

import atexit
import base64
import glob
import json
import os
import re
import secrets
import shutil
import socket
import subprocess
import tempfile
import threading
import time
import urllib.parse
from pathlib import Path
from typing import Any

import httpx
from websockets.sync.client import connect as ws_connect


class BrowserError(Exception):
    pass


_ALLOWED_SCHEMES = ("http", "https")
_DEFAULT_VIEWPORT = (1280, 900)
_IDLE_TIMEOUT_S = 900.0  # auto-close idle headless Chrome after 15 min


def find_chromium() -> str | None:
    """Locate a Chromium/Chrome binary on the host machine."""
    env_bin = os.environ.get("KITSUNE_CHROME_BIN", "").strip()
    if env_bin and Path(env_bin).is_file():
        return env_bin

    for name in (
        "chromium",
        "google-chrome",
        "google-chrome-stable",
        "chromium-browser",
        "brave-browser",
        "chrome",
    ):
        found = shutil.which(name)
        if found:
            return found

    home = Path.home()
    candidates = [
        home / ".local" / "bin" / "chromium",
        home / ".local" / "bin" / "google-chrome",
        home / ".local" / "bin" / "chrome",
        Path("/usr/bin/chromium"),
        Path("/usr/bin/chromium-browser"),
        Path("/usr/bin/google-chrome"),
    ]
    for pattern in (
        str(home / ".hermes" / "tools" / "chromium-*" / "chrome-linux64" / "chrome"),
        str(home / ".cache" / "ms-playwright" / "chromium-*" / "chrome-linux*" / "chrome"),
    ):
        candidates.extend(Path(p) for p in sorted(glob.glob(pattern), reverse=True))

    for p in candidates:
        if p.is_file() and os.access(p, os.X_OK):
            return str(p)
    return None


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _validate_url(url: str) -> str:
    raw = (url or "").strip()
    if not raw:
        raise BrowserError("URL is required.")
    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", raw):
        raw = "https://" + raw
    parsed = urllib.parse.urlsplit(raw)
    if parsed.scheme.lower() not in _ALLOWED_SCHEMES or not parsed.netloc:
        raise BrowserError(f"Only http:// and https:// URLs are supported (got: {raw[:80]}).")
    return raw


class _CDPTab:
    """Persistent CDP WebSocket connection to a single headless Chromium tab."""

    def __init__(self, target_id: str, ws_url: str) -> None:
        self.target_id = target_id
        self.ws_url = ws_url
        self._ws_cm = ws_connect(ws_url, max_size=32 * 1024 * 1024, open_timeout=10, close_timeout=3)
        self._ws = self._ws_cm.__enter__()
        self._next_id = 1
        self.last_used = time.time()
        self.last_url = "about:blank"
        self.last_title = ""
        self.send("Page.enable")
        self.send("Runtime.enable")
        self.send(
            "Emulation.setDeviceMetricsOverride",
            {
                "width": _DEFAULT_VIEWPORT[0],
                "height": _DEFAULT_VIEWPORT[1],
                "deviceScaleFactor": 1,
                "mobile": False,
            },
        )

    def send(self, method: str, params: dict[str, Any] | None = None, timeout: float = 20.0) -> dict[str, Any]:
        msg_id = self._next_id
        self._next_id += 1
        payload = {"id": msg_id, "method": method}
        if params:
            payload["params"] = params
        try:
            self._ws.send(json.dumps(payload))
        except Exception as e:  # noqa: BLE001
            raise BrowserError(f"CDP send failed ({method}): {e}") from e

        deadline = time.monotonic() + timeout
        while True:
            rem = deadline - time.monotonic()
            if rem <= 0:
                raise BrowserError(f"CDP command timed out after {timeout:.0f}s: {method}")
            try:
                raw = self._ws.recv(timeout=rem)
            except Exception as e:  # noqa: BLE001
                raise BrowserError(f"CDP recv failed ({method}): {e}") from e
            data = json.loads(raw)
            if data.get("id") == msg_id:
                self.last_used = time.time()
                if "error" in data:
                    err = data["error"]
                    raise BrowserError(f"CDP error in {method}: {err.get('message', err)}")
                return data.get("result") or {}

    def eval_js(self, expression: str, timeout: float = 15.0) -> Any:
        res = self.send(
            "Runtime.evaluate",
            {
                "expression": expression,
                "returnByValue": True,
                "awaitPromise": True,
            },
            timeout=timeout,
        )
        if "exceptionDetails" in res:
            exc = res["exceptionDetails"]
            desc = (
                exc.get("exception", {}).get("description")
                or exc.get("text")
                or "JavaScript error"
            )
            raise BrowserError(f"Page JS error: {str(desc)[:300]}")
        return res.get("result", {}).get("value")

    def close_ws(self) -> None:
        try:
            self._ws_cm.__exit__(None, None, None)
        except Exception:  # noqa: BLE001
            try:
                self._ws.close()
            except Exception:  # noqa: BLE001
                pass


# JS snippet returning scroll telemetry, visible viewport text, and interactive items
_INSPECT_JS = r"""(() => {
  const vh = window.innerHeight || 900;
  const vw = window.innerWidth || 1280;
  const docEl = document.scrollingElement || document.documentElement || document.body;
  const scrollY = Math.round(window.scrollY || (docEl ? docEl.scrollTop : 0) || 0);
  const scrollHeight = Math.round(Math.max(
    docEl ? docEl.scrollHeight : 0,
    document.body ? document.body.scrollHeight : 0,
    vh
  ));
  const maxScrollY = Math.max(0, scrollHeight - vh);
  const pct = maxScrollY > 0 ? Math.min(100, Math.round((scrollY / maxScrollY) * 100)) : 100;

  // Collect visible text from elements intersecting the current viewport
  const visibleLines = [];
  const seen = new Set();
  const walker = document.createTreeWalker(document.body || document.documentElement, NodeFilter.SHOW_TEXT);
  let node;
  while ((node = walker.nextNode())) {
    const txt = (node.nodeValue || '').replace(/\s+/g, ' ').trim();
    if (!txt) continue;
    const parent = node.parentElement;
    if (!parent) continue;
    const tag = parent.tagName;
    if (tag === 'SCRIPT' || tag === 'STYLE' || tag === 'NOSCRIPT' || tag === 'TEMPLATE') continue;
    const style = window.getComputedStyle(parent);
    if (style.display === 'none' || style.visibility === 'hidden' || style.opacity === '0') continue;
    const rect = parent.getBoundingClientRect();
    if (rect.width === 0 && rect.height === 0) continue;
    if (rect.bottom < -40 || rect.top > vh + 40) continue;
    if (!seen.has(txt)) {
      seen.add(txt);
      visibleLines.push(txt);
      if (visibleLines.length >= 220) break;
    }
  }

  // Collect interactive elements currently in or near the viewport
  const interactives = [];
  const els = document.querySelectorAll('a[href], button, input, textarea, select, [role="button"], [role="link"]');
  for (const el of els) {
    const rect = el.getBoundingClientRect();
    if (rect.width < 4 || rect.height < 4) continue;
    if (rect.bottom < 0 || rect.top > vh) continue;
    const st = window.getComputedStyle(el);
    if (st.display === 'none' || st.visibility === 'hidden' || st.opacity === '0') continue;
    const label = (
      el.innerText ||
      el.getAttribute('aria-label') ||
      el.getAttribute('placeholder') ||
      el.getAttribute('title') ||
      el.getAttribute('name') ||
      el.value ||
      ''
    ).replace(/\s+/g, ' ').trim();
    const href = el.tagName === 'A' ? (el.getAttribute('href') || '') : '';
    if (!label && !href) continue;
    let sel = el.tagName.toLowerCase();
    if (el.id) sel = '#' + CSS.escape(el.id);
    else if (el.getAttribute('name')) sel += `[name="${el.getAttribute('name').replace(/"/g, '\\"')}"]`;
    interactives.push({
      tag: el.tagName.toLowerCase(),
      text: label.slice(0, 90),
      href: href.slice(0, 120),
      selector: sel,
    });
    if (interactives.length >= 25) break;
  }

  return {
    url: location.href,
    title: document.title || '',
    scrollY,
    maxScrollY,
    scrollHeight,
    viewportHeight: vh,
    viewportWidth: vw,
    percent: pct,
    atTop: scrollY <= 2,
    atBottom: maxScrollY <= 2 || scrollY >= maxScrollY - 4,
    visibleText: visibleLines.join('\n').slice(0, 9000),
    interactives,
  };
})()"""


class BrowserManager:
    """Manages a single lazy-launched headless Chromium process and per-conversation CDP tabs."""

    def __init__(self, captures_dir: Path) -> None:
        self.captures_dir = Path(captures_dir)
        self.captures_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._proc: subprocess.Popen | None = None
        self._port: int | None = None
        self._user_data_dir: str | None = None
        self._tabs: dict[int, _CDPTab] = {}
        self._binary: str | None = find_chromium()
        atexit.register(self.close_all)

    def status(self) -> dict[str, Any]:
        with self._lock:
            running = self._proc is not None and self._proc.poll() is None
            return {
                "available": bool(self._binary),
                "binary": self._binary,
                "running": running,
                "pid": self._proc.pid if running and self._proc else None,
                "port": self._port if running else None,
                "active_tabs": len(self._tabs),
                "tabs": [
                    {
                        "conversation_id": cid,
                        "url": tab.last_url,
                        "title": tab.last_title,
                    }
                    for cid, tab in self._tabs.items()
                ],
            }

    def _ensure_browser(self) -> int:
        if self._proc is not None and self._proc.poll() is None and self._port is not None:
            return self._port

        # Clean any stale state before launching fresh
        self._cleanup_process_unlocked()

        binary = self._binary or find_chromium()
        if not binary:
            raise BrowserError(
                "No Chromium/Chrome binary found on this machine. "
                "Install chromium or set KITSUNE_CHROME_BIN."
            )
        self._binary = binary

        port = _pick_free_port()
        profile_dir = tempfile.mkdtemp(prefix="kitsune-chrome-")
        cmd = [
            binary,
            "--headless=new",
            "--no-sandbox",
            "--disable-gpu",
            "--disable-dev-shm-usage",
            "--disable-background-networking",
            "--disable-default-apps",
            "--disable-extensions",
            "--disable-sync",
            "--metrics-recording-only",
            "--mute-audio",
            "--no-first-run",
            f"--window-size={_DEFAULT_VIEWPORT[0]},{_DEFAULT_VIEWPORT[1]}",
            "--remote-debugging-address=127.0.0.1",
            f"--remote-debugging-port={port}",
            f"--user-data-dir={profile_dir}",
            "about:blank",
        ]
        try:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                start_new_session=True,
            )
        except OSError as e:
            shutil.rmtree(profile_dir, ignore_errors=True)
            raise BrowserError(f"Failed to launch Chromium ({binary}): {e}") from e

        self._proc = proc
        self._port = port
        self._user_data_dir = profile_dir

        # Poll DevTools HTTP endpoint until ready (up to 10s)
        deadline = time.monotonic() + 10.0
        last_err = ""
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                err_txt = ""
                try:
                    err_txt = (proc.stderr.read() or b"").decode(errors="replace")[:300] if proc.stderr else ""
                except Exception:  # noqa: BLE001
                    pass
                self._cleanup_process_unlocked()
                raise BrowserError(f"Chromium exited during startup (code {proc.returncode}): {err_txt}")
            try:
                r = httpx.get(f"http://127.0.0.1:{port}/json/version", timeout=1.0)
                if r.status_code == 200:
                    return port
            except Exception as e:  # noqa: BLE001
                last_err = str(e)
            time.sleep(0.15)

        self._cleanup_process_unlocked()
        raise BrowserError(f"Timed out waiting for Chromium CDP on port {port}: {last_err}")

    def _create_tab_unlocked(self, port: int) -> _CDPTab:
        # Chrome 115+ uses PUT /json/new; older Chromium accepts GET
        resp = None
        for method in ("PUT", "GET"):
            try:
                r = httpx.request(method, f"http://127.0.0.1:{port}/json/new?about:blank", timeout=5.0)
                if r.status_code == 200:
                    resp = r.json()
                    break
            except Exception:  # noqa: BLE001
                continue
        if not resp or not resp.get("webSocketDebuggerUrl"):
            # Fallback: reuse an existing page target
            r = httpx.get(f"http://127.0.0.1:{port}/json/list", timeout=5.0)
            pages = [t for t in r.json() if t.get("type") == "page" and t.get("webSocketDebuggerUrl")]
            if not pages:
                raise BrowserError("Could not allocate a Chromium tab via CDP.")
            resp = pages[0]
        return _CDPTab(resp["id"], resp["webSocketDebuggerUrl"])

    def _get_tab_unlocked(self, conv_id: int) -> _CDPTab:
        port = self._ensure_browser()
        tab = self._tabs.get(conv_id)
        if tab is not None:
            try:
                tab.eval_js("1", timeout=3.0)
                return tab
            except Exception:  # noqa: BLE001
                tab.close_ws()
                self._tabs.pop(conv_id, None)
        tab = self._create_tab_unlocked(port)
        self._tabs[conv_id] = tab
        return tab

    def _capture_screenshot_unlocked(self, tab: _CDPTab, full_page: bool = False) -> dict[str, Any]:
        params: dict[str, Any] = {
            "format": "jpeg",
            "quality": 82,
        }
        if full_page:
            # Cap full-page height to avoid massive images that blow out vision tokens
            metrics = tab.send("Page.getLayoutMetrics")
            cs = metrics.get("contentSize") or {}
            w = min(1440, max(320, int(cs.get("width", _DEFAULT_VIEWPORT[0]))))
            h = min(4800, max(200, int(cs.get("height", _DEFAULT_VIEWPORT[1]))))
            params["clip"] = {"x": 0, "y": 0, "width": w, "height": h, "scale": 1}
            params["captureBeyondViewport"] = True
        res = tab.send("Page.captureScreenshot", params, timeout=20.0)
        b64 = res.get("data")
        if not b64:
            raise BrowserError("Chromium returned empty screenshot.")
        raw = base64.b64decode(b64)
        stamp = time.strftime("%Y%m%d-%H%M%S") + f"-{secrets.token_hex(3)}"
        fname = f"browser-{stamp}.jpg"
        out = self.captures_dir / fname
        out.write_bytes(raw)
        return {
            "filename": fname,
            "path": str(out),
            "url": f"/api/screen/captures/{fname}",
            "size_bytes": len(raw),
            "width": _DEFAULT_VIEWPORT[0],
            "height": _DEFAULT_VIEWPORT[1],
            "backend": "chromium-cdp",
            "mode": "browser-full" if full_page else "browser-viewport",
        }

    def _wait_ready_unlocked(self, tab: _CDPTab, wait_ms: int = 1000, max_ready_s: float = 12.0) -> None:
        deadline = time.monotonic() + max_ready_s
        while time.monotonic() < deadline:
            try:
                state = tab.eval_js("document.readyState", timeout=3.0)
                if state in ("interactive", "complete"):
                    if state == "complete":
                        break
            except Exception:  # noqa: BLE001
                pass
            time.sleep(0.15)
        settle = max(0.05, min(5.0, (wait_ms or 0) / 1000.0))
        time.sleep(settle)

    def _inspect_unlocked(self, tab: _CDPTab) -> dict[str, Any]:
        info = tab.eval_js(_INSPECT_JS, timeout=15.0) or {}
        tab.last_url = str(info.get("url") or tab.last_url)
        tab.last_title = str(info.get("title") or "")
        return info

    def _format_snapshot(
        self,
        info: dict[str, Any],
        *,
        header: str = "",
        scroll_note: str = "",
        screenshot_info: dict[str, Any] | None = None,
    ) -> str:
        lines: list[str] = []
        if header:
            lines.append(header)
        lines.append(f"URL: {info.get('url', '')}")
        if info.get("title"):
            lines.append(f"Title: {info.get('title')}")
        sy = info.get("scrollY", 0)
        my = info.get("maxScrollY", 0)
        sh = info.get("scrollHeight", 0)
        vh = info.get("viewportHeight", _DEFAULT_VIEWPORT[1])
        pct = info.get("percent", 100)
        pos_flags = []
        if info.get("atTop"):
            pos_flags.append("AT TOP")
        if info.get("atBottom"):
            pos_flags.append("AT BOTTOM")
        flag_str = f" [{', '.join(pos_flags)}]" if pos_flags else ""
        lines.append(f"Scroll: y={sy}px / max={my}px ({pct}%, page height={sh}px, viewport={vh}px){flag_str}")
        if scroll_note:
            lines.append(scroll_note)
        if screenshot_info:
            lines.append(f"Screenshot attached: {screenshot_info['filename']} ({screenshot_info['size_bytes']} bytes)")

        vis = (info.get("visibleText") or "").strip()
        lines.append("\n--- Visible viewport text ---")
        lines.append(vis if vis else "(no visible text in viewport)")

        inter = info.get("interactives") or []
        if inter:
            lines.append("\n--- Interactive elements in viewport ---")
            for idx, el in enumerate(inter[:20], 1):
                href_part = f" -> {el['href']}" if el.get("href") else ""
                lines.append(f"{idx}. <{el['tag']}> {el['text']!r} (selector: {el['selector']}){href_part}")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Public browser operations (called from tools.py inside worker threads)
    # ------------------------------------------------------------------

    def open_url(
        self,
        conv_id: int,
        url: str,
        *,
        wait_ms: int = 1200,
        screenshot: bool = True,
        pending_images: list[dict] | None = None,
    ) -> str:
        clean_url = _validate_url(url)
        with self._lock:
            tab = self._get_tab_unlocked(conv_id)
            nav = tab.send("Page.navigate", {"url": clean_url}, timeout=25.0)
            if nav.get("errorText"):
                raise BrowserError(f"Navigation failed for {clean_url}: {nav['errorText']}")
            self._wait_ready_unlocked(tab, wait_ms=wait_ms)
            info = self._inspect_unlocked(tab)
            cap = None
            if screenshot:
                cap = self._capture_screenshot_unlocked(tab, full_page=False)
                if pending_images is not None:
                    pending_images.append(cap)
            return self._format_snapshot(info, header="Opened page in browser.", screenshot_info=cap)

    def scroll(
        self,
        conv_id: int,
        *,
        direction: str = "down",
        amount: float = 0.85,
        selector: str = "",
        wait_ms: int = 900,
        screenshot: bool = True,
        pending_images: list[dict] | None = None,
    ) -> str:
        direction = (direction or "down").strip().lower()
        if direction not in ("down", "up", "top", "bottom", "page_down", "page_up", "left", "right"):
            raise BrowserError("direction must be one of: down, up, top, bottom, page_down, page_up, left, right")
        with self._lock:
            tab = self._get_tab_unlocked(conv_id)
            if tab.last_url == "about:blank":
                raise BrowserError("No page is open yet. Call browser_open(url) first.")

            scroll_js = f"""(() => {{
              const dir = {json.dumps(direction)};
              const rawAmt = {float(amount)};
              const sel = {json.dumps((selector or "").strip())};
              const vh = window.innerHeight || 900;
              const vw = window.innerWidth || 1280;

              let target = null;
              let targetDesc = 'window';
              if (sel) {{
                target = document.querySelector(sel);
                if (!target) return {{ error: 'Selector not found: ' + sel }};
                targetDesc = sel;
              }} else {{
                // Auto-detect an inner scrollable container if window itself cannot scroll
                const docEl = document.scrollingElement || document.documentElement;
                const docCanScroll = docEl && (docEl.scrollHeight - vh > 20);
                if (!docCanScroll) {{
                  let best = null;
                  let bestSpan = 20;
                  for (const el of document.querySelectorAll('main, [role="main"], section, div, article')) {{
                    const st = window.getComputedStyle(el);
                    if (!/(auto|scroll)/.test(st.overflowY)) continue;
                    const span = el.scrollHeight - el.clientHeight;
                    if (span > bestSpan && el.clientHeight > vh * 0.35) {{
                      bestSpan = span;
                      best = el;
                    }}
                  }}
                  if (best) {{
                    target = best;
                    targetDesc = best.id ? ('#' + best.id) : (best.tagName.toLowerCase() + ' (scrollable container)');
                  }}
                }}
              }}

              const isElem = !!target;
              const beforeY = Math.round(isElem ? target.scrollTop : (window.scrollY || 0));
              const beforeX = Math.round(isElem ? target.scrollLeft : (window.scrollX || 0));
              const beforeH = Math.round(isElem ? target.scrollHeight : Math.max(
                (document.scrollingElement || document.documentElement).scrollHeight,
                document.body ? document.body.scrollHeight : 0
              ));
              const clientH = isElem ? target.clientHeight : vh;
              const clientW = isElem ? target.clientWidth : vw;

              // Fraction (<= 5.0) means fraction of viewport; > 5.0 means explicit pixels
              const pxY = rawAmt <= 5.0 ? Math.round(clientH * Math.max(0.1, rawAmt)) : Math.round(rawAmt);
              const pxX = rawAmt <= 5.0 ? Math.round(clientW * Math.max(0.1, rawAmt)) : Math.round(rawAmt);

              const doScrollTo = (x, y) => {{
                if (isElem) target.scrollTo({{ left: x, top: y, behavior: 'instant' }});
                else window.scrollTo({{ left: x, top: y, behavior: 'instant' }});
              }};
              const doScrollBy = (dx, dy) => {{
                if (isElem) target.scrollBy({{ left: dx, top: dy, behavior: 'instant' }});
                else window.scrollBy({{ left: dx, top: dy, behavior: 'instant' }});
              }};

              if (dir === 'top') doScrollTo(beforeX, 0);
              else if (dir === 'bottom') doScrollTo(beforeX, beforeH);
              else if (dir === 'down' || dir === 'page_down') doScrollBy(0, pxY);
              else if (dir === 'up' || dir === 'page_up') doScrollBy(0, -pxY);
              else if (dir === 'right') doScrollBy(pxX, 0);
              else if (dir === 'left') doScrollBy(-pxX, 0);

              // Trigger scroll/wheel listeners for lazy-loading & infinite scroll frameworks
              const evTarget = isElem ? target : window;
              evTarget.dispatchEvent(new Event('scroll', {{ bubbles: true }}));

              const immediateY = Math.round(isElem ? target.scrollTop : (window.scrollY || 0));
              const immediateX = Math.round(isElem ? target.scrollLeft : (window.scrollX || 0));
              return {{
                targetDesc,
                isElem,
                beforeY,
                beforeX,
                beforeH,
                immediateY,
                immediateX,
                elemScrollH: isElem ? Math.round(target.scrollHeight) : null,
                elemClientH: isElem ? Math.round(target.clientHeight) : null,
              }};
            }})()"""

            step = tab.eval_js(scroll_js, timeout=15.0) or {}
            if step.get("error"):
                raise BrowserError(step["error"])

            # Wait for infinite scroll / lazy images / IntersectionObserver updates
            time.sleep(max(0.1, min(5.0, (wait_ms or 0) / 1000.0)))

            info = self._inspect_unlocked(tab)

            # Re-measure container metrics if scrolled an inner element
            after_h = info.get("scrollHeight", 0)
            after_y = info.get("scrollY", 0)
            if step.get("isElem"):
                post = tab.eval_js(
                    f"""(() => {{
                      const el = {json.dumps(selector.strip())} ? document.querySelector({json.dumps(selector.strip())}) : null;
                      return el ? {{ y: Math.round(el.scrollTop), h: Math.round(el.scrollHeight), ch: Math.round(el.clientHeight) }} : null;
                    }})()""",
                    timeout=5.0,
                )
                if post:
                    after_y = post["y"]
                    after_h = post["h"]
                    info["scrollY"] = after_y
                    info["scrollHeight"] = after_h
                    info["maxScrollY"] = max(0, after_h - post["ch"])
                    info["percent"] = (
                        min(100, round((after_y / info["maxScrollY"]) * 100))
                        if info["maxScrollY"] > 0
                        else 100
                    )
                    info["atTop"] = after_y <= 2
                    info["atBottom"] = info["maxScrollY"] <= 2 or after_y >= info["maxScrollY"] - 4

            moved_y = after_y - int(step.get("beforeY", 0))
            grew_h = after_h - int(step.get("beforeH", 0))
            parts = [
                f"Scrolled {direction} on {step.get('targetDesc', 'window')}: "
                f"y {step.get('beforeY', 0)}px -> {after_y}px (delta {moved_y:+d}px)."
            ]
            if grew_h > 10:
                parts.append(f"Dynamic/infinite-scroll content loaded (+{grew_h}px page height)!")
            elif moved_y == 0 and direction in ("down", "page_down", "bottom") and info.get("atBottom"):
                parts.append("Already at the bottom of the scrollable area — no further content loaded.")
            elif moved_y == 0 and direction in ("up", "page_up", "top") and info.get("atTop"):
                parts.append("Already at the top of the scrollable area.")

            cap = None
            if screenshot:
                cap = self._capture_screenshot_unlocked(tab, full_page=False)
                if pending_images is not None:
                    pending_images.append(cap)

            return self._format_snapshot(info, scroll_note=" ".join(parts), screenshot_info=cap)

    def click(
        self,
        conv_id: int,
        *,
        selector: str = "",
        text: str = "",
        wait_ms: int = 1000,
        screenshot: bool = True,
        pending_images: list[dict] | None = None,
    ) -> str:
        sel = (selector or "").strip()
        txt = (text or "").strip()
        if not sel and not txt:
            raise BrowserError("Provide either 'selector' (CSS selector) or 'text' (visible link/button label).")

        with self._lock:
            tab = self._get_tab_unlocked(conv_id)
            if tab.last_url == "about:blank":
                raise BrowserError("No page is open yet. Call browser_open(url) first.")

            locate_js = f"""(() => {{
              const sel = {json.dumps(sel)};
              const want = {json.dumps(txt.lower())};
              let el = null;
              if (sel) {{
                el = document.querySelector(sel);
              }}
              if (!el && want) {{
                const pool = Array.from(document.querySelectorAll('a, button, input[type="submit"], input[type="button"], [role="button"], [role="link"], summary, label'));
                // Prefer exact match first, then substring match
                el = pool.find(e => ((e.innerText || e.getAttribute('aria-label') || e.value || '').trim().toLowerCase() === want))
                  || pool.find(e => ((e.innerText || e.getAttribute('aria-label') || e.value || '').trim().toLowerCase().includes(want)));
              }}
              if (!el) return {{ found: false }};
              el.scrollIntoView({{ block: 'center', inline: 'center', behavior: 'instant' }});
              const r = el.getBoundingClientRect();
              return {{
                found: true,
                tag: el.tagName.toLowerCase(),
                label: (el.innerText || el.getAttribute('aria-label') || el.value || '').trim().slice(0, 80),
                x: Math.round(r.left + r.width / 2),
                y: Math.round(r.top + r.height / 2),
                visible: r.width > 0 && r.height > 0,
              }};
            }})()"""
            loc = tab.eval_js(locate_js, timeout=10.0) or {}
            if not loc.get("found"):
                raise BrowserError(f"Could not find clickable element (selector={sel!r}, text={txt!r}).")

            if loc.get("visible"):
                x, y = int(loc["x"]), int(loc["y"])
                tab.send("Input.dispatchMouseEvent", {"type": "mouseMoved", "x": x, "y": y})
                tab.send("Input.dispatchMouseEvent", {"type": "mousePressed", "x": x, "y": y, "button": "left", "clickCount": 1})
                tab.send("Input.dispatchMouseEvent", {"type": "mouseReleased", "x": x, "y": y, "button": "left", "clickCount": 1})
            else:
                # Fallback direct DOM click
                tab.eval_js(
                    f"""(() => {{
                      const el = {json.dumps(sel)} ? document.querySelector({json.dumps(sel)}) : null;
                      if (el) el.click();
                    }})()""",
                    timeout=5.0,
                )

            self._wait_ready_unlocked(tab, wait_ms=wait_ms)
            info = self._inspect_unlocked(tab)
            cap = None
            if screenshot:
                cap = self._capture_screenshot_unlocked(tab, full_page=False)
                if pending_images is not None:
                    pending_images.append(cap)
            return self._format_snapshot(
                info,
                header=f"Clicked <{loc.get('tag')}> {loc.get('label')!r}.",
                screenshot_info=cap,
            )

    def type_text(
        self,
        conv_id: int,
        selector: str,
        text: str,
        *,
        submit: bool = False,
        clear: bool = True,
        wait_ms: int = 700,
        screenshot: bool = False,
        pending_images: list[dict] | None = None,
    ) -> str:
        sel = (selector or "").strip()
        if not sel:
            raise BrowserError("selector is required.")
        with self._lock:
            tab = self._get_tab_unlocked(conv_id)
            if tab.last_url == "about:blank":
                raise BrowserError("No page is open yet. Call browser_open(url) first.")

            fill_js = f"""(() => {{
              const el = document.querySelector({json.dumps(sel)});
              if (!el) return {{ found: false }};
              el.scrollIntoView({{ block: 'center', behavior: 'instant' }});
              el.focus();
              const val = {json.dumps(text)};
              const doClear = {json.dumps(bool(clear))};
              if ('value' in el) {{
                const proto = el.tagName === 'TEXTAREA' ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype;
                const setter = Object.getOwnPropertyDescriptor(proto, 'value')?.set;
                const next = doClear ? val : (String(el.value || '') + val);
                if (setter) setter.call(el, next);
                else el.value = next;
              }} else if (el.isContentEditable) {{
                el.textContent = doClear ? val : ((el.textContent || '') + val);
              }}
              el.dispatchEvent(new Event('input', {{ bubbles: true }}));
              el.dispatchEvent(new Event('change', {{ bubbles: true }}));
              return {{ found: true, tag: el.tagName.toLowerCase() }};
            }})()"""
            res = tab.eval_js(fill_js, timeout=10.0) or {}
            if not res.get("found"):
                raise BrowserError(f"Input selector not found: {sel!r}")

            if submit:
                tab.send("Input.dispatchKeyEvent", {"type": "keyDown", "key": "Enter", "code": "Enter", "windowsVirtualKeyCode": 13, "text": "\r"})
                tab.send("Input.dispatchKeyEvent", {"type": "keyUp", "key": "Enter", "code": "Enter", "windowsVirtualKeyCode": 13})
                self._wait_ready_unlocked(tab, wait_ms=wait_ms)
            else:
                time.sleep(0.15)

            info = self._inspect_unlocked(tab)
            cap = None
            if screenshot:
                cap = self._capture_screenshot_unlocked(tab, full_page=False)
                if pending_images is not None:
                    pending_images.append(cap)
            return self._format_snapshot(
                info,
                header=f"Typed into {sel!r}" + (" and pressed Enter." if submit else "."),
                screenshot_info=cap,
            )

    def read_page(self, conv_id: int, *, full_page: bool = False, max_chars: int = 14000) -> str:
        with self._lock:
            tab = self._get_tab_unlocked(conv_id)
            if tab.last_url == "about:blank":
                raise BrowserError("No page is open yet. Call browser_open(url) first.")
            info = self._inspect_unlocked(tab)
            if not full_page:
                return self._format_snapshot(info, header="Current browser viewport.")
            full_text = tab.eval_js("(document.body ? document.body.innerText : '') || ''", timeout=10.0) or ""
            full_text = re.sub(r"\n{3,}", "\n\n", str(full_text)).strip()
            if len(full_text) > max_chars:
                full_text = full_text[:max_chars] + f"\n\n... [truncated {len(full_text) - max_chars} chars]"
            return (
                f"URL: {info.get('url', '')}\n"
                f"Title: {info.get('title', '')}\n"
                f"Scroll: y={info.get('scrollY', 0)}px / max={info.get('maxScrollY', 0)}px ({info.get('percent', 100)}%)\n\n"
                f"--- Full rendered page text ---\n{full_text}"
            )

    def screenshot(
        self,
        conv_id: int,
        *,
        full_page: bool = False,
        pending_images: list[dict] | None = None,
    ) -> str:
        with self._lock:
            tab = self._get_tab_unlocked(conv_id)
            if tab.last_url == "about:blank":
                raise BrowserError("No page is open yet. Call browser_open(url) first.")
            info = self._inspect_unlocked(tab)
            cap = self._capture_screenshot_unlocked(tab, full_page=full_page)
            if pending_images is not None:
                pending_images.append(cap)
            return self._format_snapshot(
                info,
                header=f"Captured {'full-page' if full_page else 'viewport'} browser screenshot.",
                screenshot_info=cap,
            )

    def close_tab(self, conv_id: int) -> bool:
        with self._lock:
            tab = self._tabs.pop(conv_id, None)
            if tab is None:
                return False
            tab.close_ws()
            if self._port and self._proc and self._proc.poll() is None:
                try:
                    httpx.get(f"http://127.0.0.1:{self._port}/json/close/{tab.target_id}", timeout=2.0)
                except Exception:  # noqa: BLE001
                    pass
            if not self._tabs:
                self._cleanup_process_unlocked()
            return True

    def _cleanup_process_unlocked(self) -> None:
        for tab in list(self._tabs.values()):
            tab.close_ws()
        self._tabs.clear()
        if self._proc is not None:
            try:
                if self._proc.poll() is None:
                    self._proc.terminate()
                    try:
                        self._proc.wait(timeout=3.0)
                    except subprocess.TimeoutExpired:
                        self._proc.kill()
                        self._proc.wait(timeout=2.0)
            except Exception:  # noqa: BLE001
                pass
            if self._proc.stderr is not None:
                try:
                    self._proc.stderr.close()
                except Exception:  # noqa: BLE001
                    pass
            self._proc = None
        self._port = None
        if self._user_data_dir:
            shutil.rmtree(self._user_data_dir, ignore_errors=True)
            self._user_data_dir = None

    def close_all(self) -> None:
        with self._lock:
            self._cleanup_process_unlocked()
