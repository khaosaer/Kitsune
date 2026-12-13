"""Waterfox Bridge: direct DOM automation inside the user's real Waterfox browser
without steering the physical mouse or keyboard.

Architecture:
- Ships a tiny, zero-dependency MV2 WebExtension (`kitsune-waterfox@local`) that
  Waterfox accepts natively (Waterfox has `xpinstall.signatures.required=false`).
- The extension maintains an authenticated loopback WebSocket connection to
  `ws://127.0.0.1:<port>/api/waterfox/ws?token=<access_token>`.
- Kitsune agent tools (`waterfox_tabs`, `waterfox_read`, `waterfox_scroll`,
  `waterfox_click`, `waterfox_select`, `waterfox_type`, `waterfox_open`,
  `waterfox_screenshot`) send JSON-RPC requests over that WebSocket and operate
  directly on Waterfox's tabs and DOM — zero cursor movement, zero fake keystrokes.
"""
from __future__ import annotations

import asyncio
import base64
import configparser
import io
import json
import os
import secrets
import threading
import time
import zipfile
from pathlib import Path
from typing import Any

from fastapi import WebSocket

EXTENSION_ID = "kitsune-waterfox@local"
EXTENSION_VERSION = "0.3.0"


class WaterfoxError(Exception):
    pass


# --------------------------------------------------------------------------
# Embedded Waterfox MV2 WebExtension source
# --------------------------------------------------------------------------

_MANIFEST_JSON = {
    "manifest_version": 2,
    "name": "Kitsune Waterfox Bridge",
    "version": EXTENSION_VERSION,
    "description": "Lets your local Kitsune AI harness read, scroll, click, and select inside Waterfox tabs directly — without steering your mouse or keyboard.",
    "browser_specific_settings": {
        "gecko": {
            "id": EXTENSION_ID,
            "strict_min_version": "102.0",
        }
    },
    "permissions": [
        "tabs",
        "activeTab",
        "<all_urls>",
        "storage",
    ],
    "icons": {
        "48": "icon.svg",
        "96": "icon.svg",
    },
    "browser_action": {
        "default_title": "Kitsune Waterfox Bridge",
        "default_icon": "icon.svg",
        "default_popup": "popup.html",
    },
    "background": {
        "scripts": ["background.js"],
        "persistent": True,
    },
}

_POPUP_HTML = """<!doctype html>
<html>
<head>
<meta charset="utf-8">
<style>
  body { font-family: system-ui, sans-serif; width: 250px; margin: 0; padding: 12px; background: #141022; color: #f1ecff; }
  h3 { margin: 0 0 8px 0; font-size: 14px; display: flex; align-items: center; gap: 6px; }
  .pill { display: inline-block; padding: 3px 8px; border-radius: 999px; font-size: 12px; font-weight: 600; margin-bottom: 10px; }
  .ok { background: #164431; color: #7af0b3; }
  .off { background: #44222b; color: #ff9eb5; }
  .paused { background: #3f3518; color: #ffd97a; }
  button { width: 100%; padding: 7px 10px; border: 1px solid #3c2e63; border-radius: 8px; background: #261d40; color: #f1ecff; cursor: pointer; font-size: 12px; }
  button:hover { background: #342856; }
  p { margin: 8px 0 0 0; font-size: 11px; color: #b5a7d6; line-height: 1.4; }
</style>
</head>
<body>
  <h3>🦊 Kitsune Bridge</h3>
  <div id="status" class="pill off">Checking…</div>
  <button id="toggle">Pause AI Control</button>
  <p>Direct DOM control on localhost only — Kitsune never steals your mouse or keyboard.</p>
  <script src="popup.js"></script>
</body>
</html>
"""

_POPUP_JS = """
async function refresh() {
  const st = await browser.runtime.sendMessage({ type: 'kitsune_status' });
  const el = document.getElementById('status');
  const btn = document.getElementById('toggle');
  if (st.paused) {
    el.textContent = 'Paused by user';
    el.className = 'pill paused';
    btn.textContent = 'Resume AI Control';
  } else if (st.connected) {
    el.textContent = 'Connected to Kitsune ✓';
    el.className = 'pill ok';
    btn.textContent = 'Pause AI Control';
  } else {
    el.textContent = 'Waiting for Kitsune…';
    el.className = 'pill off';
    btn.textContent = 'Reconnect Now';
  }
}
document.getElementById('toggle').onclick = async () => {
  await browser.runtime.sendMessage({ type: 'kitsune_toggle_pause' });
  refresh();
};
refresh();
"""

# Background script: maintains authenticated loopback WebSocket + executes DOM actions
# with single-tab AI browsing reuse and 4-layer ad/popunder hijack protection.
_BACKGROUND_JS = r"""
let ws = null;
let cfg = null;
let paused = false;
let connected = false;
let retryDelay = 1200;
let retryTimer = null;

// Dedicated single AI browsing tab (opened once on first browse, reused thereafter)
let aiTabId = null;

// Active click/select popup-hijack guard window
let clickGuard = null;
const guardedPopupTabs = new Map(); // newTabId -> { sourceTabId, originRoot, createdAt }

const AD_URL_RE = /(doubleclick\.net|googlesyndication\.com|googleadservices\.com|adservice\.google|amazon-adsystem\.com|popads\.net|popcash\.net|propellerads\.|adsterra\.|exoclick\.|exosrv\.|juicyads\.|trafficjunky\.|trafficstars\.|clickadu\.|hilltopads\.|tsyndicate\.|magsrv\.|realsrv\.|plugrush\.|ero-advertising\.|outbrain\.com|taboola\.com|mgid\.com|revcontent\.|adnxs\.com|criteo\.|pubmatic\.|rubiconproject\.|openx\.net|adsrvr\.org|bongacams\.|chaturbate\.|stripchat\.|livejasmin\.|cam4\.|adskeeper\.|monetag\.|onclkds\.|highcpmgate\.|profitablegate\.|topcreativeformat\.|syndication\.|adserver\.|\/adclick|\/ads\/|\/adv\/|\/popunder|click\.php\?|redirect\.php\?|out\.php\?|utm_medium=cpc)/i;

function hostOf(u) {
  try { return new URL(u).hostname.toLowerCase(); } catch { return ''; }
}

function rootDomain(host) {
  const parts = String(host || '').split('.').filter(Boolean);
  if (parts.length <= 2) return parts.join('.');
  return parts.slice(-2).join('.');
}

function isKitsuneUiUrl(u) {
  if (!u) return false;
  const base = (cfg && cfg.http_url) ? cfg.http_url.replace(/\/+$/, '') : 'http://127.0.0.1:8157';
  return u.startsWith(base) || /^http:\/\/(127\.0\.0\.1|localhost):8157(\/|$)/i.test(u);
}

function isAdUrl(u) {
  if (!u) return false;
  return AD_URL_RE.test(String(u));
}

function armClickGuard(tab) {
  clickGuard = {
    sourceTabId: tab.id,
    originRoot: rootDomain(hostOf(tab.url || '')),
    startedAt: Date.now(),
    expiresAt: Date.now() + 3000,
    blocked: [],
    redirectedSameTab: null,
  };
  return clickGuard;
}

async function inspectGuardedPopup(tabId, url) {
  const entry = guardedPopupTabs.get(tabId);
  if (!entry) return;
  const u = String(url || '');
  if (!u || u === 'about:blank' || u === 'about:newtab') {
    // Give blank popunder redirects a brief moment; if still blank after 700ms, kill it
    setTimeout(async () => {
      const still = guardedPopupTabs.get(tabId);
      if (!still) return;
      try {
        const cur = await browser.tabs.get(tabId);
        const curUrl = String(cur.url || '');
        if (!curUrl || curUrl === 'about:blank' || isAdUrl(curUrl) || (still.originRoot && rootDomain(hostOf(curUrl)) !== still.originRoot)) {
          guardedPopupTabs.delete(tabId);
          await browser.tabs.remove(tabId);
          if (clickGuard && clickGuard.sourceTabId === still.sourceTabId) {
            clickGuard.blocked.push(curUrl || 'about:blank');
          }
          try { await browser.tabs.update(still.sourceTabId, { active: true }); } catch {}
        }
      } catch {
        guardedPopupTabs.delete(tabId);
      }
    }, 700);
    return;
  }

  guardedPopupTabs.delete(tabId);
  const popRoot = rootDomain(hostOf(u));
  const crossSite = !!(entry.originRoot && popRoot && popRoot !== entry.originRoot);
  if (isAdUrl(u) || crossSite) {
    // Rogue ad/popunder or cross-domain hijacked tab: close immediately & keep user on source tab
    try { await browser.tabs.remove(tabId); } catch {}
    if (clickGuard && clickGuard.sourceTabId === entry.sourceTabId) {
      clickGuard.blocked.push(u.slice(0, 140));
    }
    try { await browser.tabs.update(entry.sourceTabId, { active: true }); } catch {}
    return;
  }

  // Same-site link that forced target="_blank" into a new tab: consolidate into source tab!
  try {
    await browser.tabs.remove(tabId);
    await browser.tabs.update(entry.sourceTabId, { url: u, active: true });
    if (clickGuard && clickGuard.sourceTabId === entry.sourceTabId) {
      clickGuard.redirectedSameTab = u;
    }
  } catch {}
}

browser.tabs.onRemoved.addListener((tabId) => {
  if (tabId === aiTabId) aiTabId = null;
  guardedPopupTabs.delete(tabId);
});

browser.tabs.onCreated.addListener((tab) => {
  if (!clickGuard || Date.now() > clickGuard.expiresAt) return;
  if (tab.id === clickGuard.sourceTabId) return;
  const fromSource = tab.openerTabId === clickGuard.sourceTabId || (Date.now() - clickGuard.startedAt) < 1500;
  if (!fromSource) return;
  guardedPopupTabs.set(tab.id, {
    sourceTabId: clickGuard.sourceTabId,
    originRoot: clickGuard.originRoot,
    createdAt: Date.now(),
  });
  inspectGuardedPopup(tab.id, tab.url || tab.pendingUrl || '');
});

browser.tabs.onUpdated.addListener((tabId, changeInfo, tab) => {
  if (!guardedPopupTabs.has(tabId)) return;
  if (changeInfo.url) {
    inspectGuardedPopup(tabId, changeInfo.url);
  } else if (tab && tab.url && tab.url !== 'about:blank') {
    inspectGuardedPopup(tabId, tab.url);
  }
});

function setBadge() {
  if (paused) {
    browser.browserAction.setBadgeText({ text: 'II' });
    browser.browserAction.setBadgeBackgroundColor({ color: '#c48a12' });
  } else if (connected) {
    browser.browserAction.setBadgeText({ text: 'ON' });
    browser.browserAction.setBadgeBackgroundColor({ color: '#1b8a5a' });
  } else {
    browser.browserAction.setBadgeText({ text: '' });
  }
}

async function loadConfig() {
  const url = browser.runtime.getURL('config.json');
  const r = await fetch(url);
  cfg = await r.json();
  const saved = await browser.storage.local.get(['paused']);
  paused = !!saved.paused;
}

function scheduleReconnect() {
  if (retryTimer || paused) return;
  retryTimer = setTimeout(() => {
    retryTimer = null;
    connect();
  }, retryDelay);
  retryDelay = Math.min(10000, Math.round(retryDelay * 1.5));
}

function connect() {
  if (paused || !cfg || !cfg.ws_url) return;
  if (ws && (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING)) return;
  try {
    ws = new WebSocket(cfg.ws_url);
  } catch (e) {
    scheduleReconnect();
    return;
  }
  ws.onopen = () => {
    connected = true;
    retryDelay = 1200;
    setBadge();
    ws.send(JSON.stringify({
      type: 'hello',
      browser: 'waterfox',
      version: browser.runtime.getManifest().version,
    }));
  };
  ws.onclose = () => {
    connected = false;
    setBadge();
    ws = null;
    scheduleReconnect();
  };
  ws.onerror = () => {
    try { ws && ws.close(); } catch {}
  };
  ws.onmessage = async (ev) => {
    let msg;
    try { msg = JSON.parse(ev.data); } catch { return; }
    if (msg.type === 'ping') {
      ws && ws.readyState === WebSocket.OPEN && ws.send(JSON.stringify({ type: 'pong' }));
      return;
    }
    if (!msg.id || !msg.action) return;
    if (paused) {
      ws.send(JSON.stringify({ id: msg.id, ok: false, error: 'Waterfox bridge is paused by the user.' }));
      return;
    }
    try {
      const result = await handleAction(msg.action, msg.params || {});
      ws.send(JSON.stringify({ id: msg.id, ok: true, result }));
    } catch (err) {
      ws.send(JSON.stringify({ id: msg.id, ok: false, error: String(err && err.message ? err.message : err) }));
    }
  };
}

async function getLiveAiTab() {
  if (aiTabId == null) return null;
  try {
    const t = await browser.tabs.get(aiTabId);
    if (t && t.id && !isKitsuneUiUrl(t.url || '')) return t;
  } catch {}
  aiTabId = null;
  return null;
}

async function resolveTab(tabId) {
  if (tabId != null && Number.isFinite(Number(tabId))) {
    return await browser.tabs.get(Number(tabId));
  }
  const active = await browser.tabs.query({ active: true, currentWindow: true });
  const cur = (active && active.length) ? active[0] : null;
  // If user is currently viewing Kitsune's own UI tab (or about: page), operate on the dedicated AI browsing tab!
  if (cur && !isKitsuneUiUrl(cur.url || '') && !/^(about:|moz-extension:|chrome:)/i.test(cur.url || '')) {
    return cur;
  }
  const aiTab = await getLiveAiTab();
  if (aiTab) return aiTab;
  if (cur) return cur;
  const anyActive = await browser.tabs.query({ active: true });
  if (anyActive && anyActive.length) return anyActive[0];
  const all = await browser.tabs.query({});
  if (all && all.length) return all[0];
  throw new Error('No open Waterfox tabs found.');
}

async function runInTab(tabId, fnCode, argsObj) {
  const tab = await resolveTab(tabId);
  if (!tab || !tab.id) throw new Error('Tab not found.');
  if (/^(about:|moz-extension:|chrome:|resource:|view-source:)/i.test(tab.url || '')) {
    throw new Error(`Cannot script privileged Waterfox page (${tab.url}). Switch to a regular http(s) tab or pass tab_id.`);
  }
  const code = `(${fnCode})(${JSON.stringify(argsObj || {})})`;
  const res = await browser.tabs.executeScript(tab.id, { code });
  return { tab, data: res && res[0] };
}

function sleep(ms) {
  return new Promise((r) => setTimeout(r, ms));
}

async function waitForTabLoad(tabId, waitMs) {
  const deadline = Date.now() + 8000;
  while (Date.now() < deadline) {
    try {
      const t = await browser.tabs.get(tabId);
      if (t.status === 'complete') break;
    } catch { break; }
    await sleep(150);
  }
  await sleep(Math.max(150, Math.min(4000, Number(waitMs || 900))));
}

// Shared ad & clickjacking-overlay detector injected inside DOM helper functions
const AD_HELPER_JS = `
  const _AD_URL_RE = /(doubleclick\\.net|googlesyndication\\.com|googleadservices\\.com|adservice\\.google|amazon-adsystem\\.com|popads\\.net|popcash\\.net|propellerads\\.|adsterra\\.|exoclick\\.|exosrv\\.|juicyads\\.|trafficjunky\\.|trafficstars\\.|clickadu\\.|hilltopads\\.|tsyndicate\\.|magsrv\\.|realsrv\\.|plugrush\\.|ero-advertising\\.|outbrain\\.com|taboola\\.com|mgid\\.com|revcontent\\.|adnxs\\.com|criteo\\.|pubmatic\\.|rubiconproject\\.|openx\\.net|adsrvr\\.org|bongacams\\.|chaturbate\\.|stripchat\\.|livejasmin\\.|cam4\\.|adskeeper\\.|monetag\\.|onclkds\\.|highcpmgate\\.|profitablegate\\.|topcreativeformat\\.|syndication\\.|adserver\\.|\\/adclick|\\/ads\\/|\\/adv\\/|\\/popunder|click\\.php\\?|redirect\\.php\\?|out\\.php\\?|utm_medium=cpc)/i;
  const _AD_SEL_RE = /(^|[\\s_-])(ads?|advert|adsbygoogle|sponsored|sponsor|popunder|clickunder|ad-banner|ad-slot|ad-wrapper|ad-container|ad-overlay|promo-banner|banner-ad)([\\s_-]|$)/i;
  function _isAdHref(u) { return !!u && _AD_URL_RE.test(String(u)); }
  function _isTransparentOverlay(el) {
    if (!el || el.nodeType !== 1) return false;
    const st = window.getComputedStyle(el);
    const r = el.getBoundingClientRect();
    const vw = window.innerWidth || 1280;
    const vh = window.innerHeight || 900;
    const areaFrac = (r.width * r.height) / Math.max(1, vw * vh);
    const op = parseFloat(st.opacity || '1');
    if (op < 0.08) return true;
    const pos = st.position;
    const z = parseInt(st.zIndex || '0', 10) || 0;
    const txtLen = ((el.innerText || '').trim()).length;
    if ((pos === 'fixed' || pos === 'absolute') && areaFrac > 0.32 && (txtLen === 0 || op < 0.2 || z >= 999)) {
      if (el.tagName === 'A' || el.tagName === 'DIV' || el.tagName === 'IFRAME' || el.tagName === 'SPAN') {
        if (!el.querySelector('input, textarea, video, article, main, form')) return true;
      }
    }
    return false;
  }
  function _isAdElement(el) {
    if (!el || el.nodeType !== 1) return false;
    if (_isTransparentOverlay(el)) return true;
    const a = el.tagName === 'A' ? el : (el.closest ? el.closest('a[href]') : null);
    if (a && _isAdHref(a.href || a.getAttribute('href') || '')) return true;
    let cur = el;
    for (let depth = 0; cur && cur.nodeType === 1 && depth < 5; depth++, cur = cur.parentElement) {
      if (cur.tagName === 'INS' && cur.classList && cur.classList.contains('adsbygoogle')) return true;
      if (cur.hasAttribute('data-ad') || cur.hasAttribute('data-ad-slot') || cur.hasAttribute('data-ad-client') || cur.hasAttribute('data-exo') || cur.hasAttribute('data-zone')) return true;
      const idCls = ((cur.id || '') + ' ' + (typeof cur.className === 'string' ? cur.className : '')).trim();
      if (idCls && _AD_SEL_RE.test(idCls)) {
        // Avoid false-positive on huge main wrappers containing the whole page
        const r = cur.getBoundingClientRect();
        const vh = window.innerHeight || 900;
        if (r.height < vh * 1.4) return true;
      }
    }
    return false;
  }
  function _neutralizeOverlaysAt(targetEl) {
    const r = targetEl.getBoundingClientRect();
    const cx = Math.max(1, Math.min((window.innerWidth || 1280) - 1, r.left + r.width / 2));
    const cy = Math.max(1, Math.min((window.innerHeight || 900) - 1, r.top + r.height / 2));
    const stack = document.elementsFromPoint ? document.elementsFromPoint(cx, cy) : [];
    let neutralized = 0;
    for (const topEl of stack) {
      if (topEl === targetEl || topEl.contains(targetEl) || targetEl.contains(topEl)) break;
      if (_isTransparentOverlay(topEl) || _isAdElement(topEl)) {
        topEl.style.setProperty('pointer-events', 'none', 'important');
        if (_isTransparentOverlay(topEl)) {
          topEl.style.setProperty('display', 'none', 'important');
        }
        neutralized++;
      }
    }
    return neutralized;
  }
`;

// Reusable DOM inspector injected into page (filters out ads & invisible clickjack overlays)
const DOM_INSPECT_FN = `function(opts) {
  ${AD_HELPER_JS}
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

  function uniqueSelector(el) {
    if (!el || el.nodeType !== 1) return '';
    if (el.id) {
      const idSel = '#' + CSS.escape(el.id);
      if (document.querySelectorAll(idSel).length === 1) return idSel;
    }
    const dt = el.getAttribute('data-testid') || el.getAttribute('data-test-id');
    if (dt) {
      const s = '[data-testid="' + dt.replace(/"/g, '\\\\"') + '"]';
      if (document.querySelectorAll(s).length === 1) return s;
    }
    const nm = el.getAttribute('name');
    if (nm) {
      const s = el.tagName.toLowerCase() + '[name="' + nm.replace(/"/g, '\\\\"') + '"]';
      if (document.querySelectorAll(s).length === 1) return s;
    }
    const aria = el.getAttribute('aria-label');
    if (aria && aria.length <= 60) {
      const s = el.tagName.toLowerCase() + '[aria-label="' + aria.replace(/"/g, '\\\\"') + '"]';
      if (document.querySelectorAll(s).length === 1) return s;
    }
    const parts = [];
    let cur = el;
    while (cur && cur.nodeType === 1 && cur !== document.body && parts.length < 5) {
      let seg = cur.tagName.toLowerCase();
      if (cur.id) {
        parts.unshift('#' + CSS.escape(cur.id));
        break;
      }
      let idx = 1;
      let sib = cur.previousElementSibling;
      while (sib) {
        if (sib.tagName === cur.tagName) idx++;
        sib = sib.previousElementSibling;
      }
      seg += ':nth-of-type(' + idx + ')';
      parts.unshift(seg);
      cur = cur.parentElement;
    }
    return parts.join(' > ');
  }

  const visibleLines = [];
  const seen = new Set();
  const walker = document.createTreeWalker(document.body || document.documentElement, NodeFilter.SHOW_TEXT);
  let node;
  while ((node = walker.nextNode())) {
    const txt = (node.nodeValue || '').replace(/\\s+/g, ' ').trim();
    if (!txt) continue;
    const parent = node.parentElement;
    if (!parent) continue;
    const tag = parent.tagName;
    if (tag === 'SCRIPT' || tag === 'STYLE' || tag === 'NOSCRIPT' || tag === 'TEMPLATE') continue;
    const st = window.getComputedStyle(parent);
    if (st.display === 'none' || st.visibility === 'hidden' || st.opacity === '0') continue;
    if (_isAdElement(parent)) continue;
    const r = parent.getBoundingClientRect();
    if (r.width === 0 && r.height === 0) continue;
    if (r.bottom < -40 || r.top > vh + 40) continue;
    if (!seen.has(txt)) {
      seen.add(txt);
      visibleLines.push(txt);
      if (visibleLines.length >= 220) break;
    }
  }

  const interactives = [];
  const selQuery = 'a[href], button, input, textarea, select, [role="button"], [role="link"], [role="tab"], [role="option"], [role="checkbox"], [role="radio"], summary';
  for (const el of document.querySelectorAll(selQuery)) {
    const r = el.getBoundingClientRect();
    if (r.width < 4 || r.height < 4) continue;
    if (r.bottom < 0 || r.top > vh) continue;
    const st = window.getComputedStyle(el);
    if (st.display === 'none' || st.visibility === 'hidden' || st.opacity === '0') continue;
    if (_isAdElement(el)) continue;
    const label = (
      el.innerText ||
      el.getAttribute('aria-label') ||
      el.getAttribute('placeholder') ||
      el.getAttribute('title') ||
      el.getAttribute('name') ||
      el.value ||
      ''
    ).replace(/\\s+/g, ' ').trim();
    const tag = el.tagName.toLowerCase();
    const item = {
      tag,
      type: (el.getAttribute('type') || el.getAttribute('role') || '').toLowerCase(),
      text: label.slice(0, 90),
      href: tag === 'a' ? (el.getAttribute('href') || '').slice(0, 120) : '',
      selector: uniqueSelector(el),
    };
    if (tag === 'select') {
      item.options = Array.from(el.options || []).slice(0, 20).map((o) => ({
        value: o.value,
        text: (o.textContent || '').trim().slice(0, 60),
        selected: !!o.selected,
      }));
    }
    if (tag === 'input' && (item.type === 'checkbox' || item.type === 'radio')) {
      item.checked = !!el.checked;
    }
    if (!item.text && !item.href && !item.options) continue;
    interactives.push(item);
    if (interactives.length >= 30) break;
  }

  const out = {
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
    visibleText: visibleLines.join('\\n').slice(0, 9000),
    interactives,
  };
  if (opts && opts.full_page) {
    const full = ((document.body && document.body.innerText) || '').replace(/\\n{3,}/g, '\\n\\n').trim();
    const cap = Math.max(500, Math.min(40000, Number(opts.max_chars || 14000)));
    out.fullText = full.slice(0, cap);
    out.fullTruncated = Math.max(0, full.length - cap);
  }
  return out;
}`;

const DOM_SCROLL_FN = `function(opts) {
  const dir = String(opts.direction || 'down').toLowerCase();
  const rawAmt = Number(opts.amount != null ? opts.amount : 0.85);
  const sel = String(opts.selector || '').trim();
  const vh = window.innerHeight || 900;
  const vw = window.innerWidth || 1280;

  let target = null;
  let targetDesc = 'window';
  if (sel) {
    target = document.querySelector(sel);
    if (!target) return { error: 'Selector not found: ' + sel };
    targetDesc = sel;
  } else {
    const docEl = document.scrollingElement || document.documentElement;
    const docCanScroll = docEl && (docEl.scrollHeight - vh > 20);
    if (!docCanScroll) {
      let best = null;
      let bestSpan = 20;
      for (const el of document.querySelectorAll('main, [role="main"], section, div, article')) {
        const st = window.getComputedStyle(el);
        if (!/(auto|scroll)/.test(st.overflowY)) continue;
        const span = el.scrollHeight - el.clientHeight;
        if (span > bestSpan && el.clientHeight > vh * 0.35) {
          bestSpan = span;
          best = el;
        }
      }
      if (best) {
        target = best;
        targetDesc = best.id ? ('#' + best.id) : (best.tagName.toLowerCase() + ' (scrollable container)');
      }
    }
  }

  const isElem = !!target;
  const beforeY = Math.round(isElem ? target.scrollTop : (window.scrollY || 0));
  const beforeX = Math.round(isElem ? target.scrollLeft : (window.scrollX || 0));
  const beforeH = Math.round(isElem ? target.scrollHeight : Math.max(
    (document.scrollingElement || document.documentElement).scrollHeight,
    document.body ? document.body.scrollHeight : 0
  ));
  const clientH = isElem ? target.clientHeight : vh;
  const clientW = isElem ? target.clientWidth : vw;

  const pxY = rawAmt <= 5.0 ? Math.round(clientH * Math.max(0.1, rawAmt)) : Math.round(rawAmt);
  const pxX = rawAmt <= 5.0 ? Math.round(clientW * Math.max(0.1, rawAmt)) : Math.round(rawAmt);

  const doScrollTo = (x, y) => {
    if (isElem) target.scrollTo({ left: x, top: y, behavior: 'instant' });
    else window.scrollTo({ left: x, top: y, behavior: 'instant' });
  };
  const doScrollBy = (dx, dy) => {
    if (isElem) target.scrollBy({ left: dx, top: dy, behavior: 'instant' });
    else window.scrollBy({ left: dx, top: dy, behavior: 'instant' });
  };

  if (dir === 'top') doScrollTo(beforeX, 0);
  else if (dir === 'bottom') doScrollTo(beforeX, beforeH);
  else if (dir === 'down' || dir === 'page_down') doScrollBy(0, pxY);
  else if (dir === 'up' || dir === 'page_up') doScrollBy(0, -pxY);
  else if (dir === 'right') doScrollBy(pxX, 0);
  else if (dir === 'left') doScrollBy(-pxX, 0);

  (isElem ? target : window).dispatchEvent(new Event('scroll', { bubbles: true }));
  return { targetDesc, isElem, beforeY, beforeH, sel };
}`;

const DOM_CLICK_FN = `function(opts) {
  ${AD_HELPER_JS}
  const sel = String(opts.selector || '').trim();
  const want = String(opts.text || '').trim().toLowerCase();
  let el = null;
  if (sel) el = document.querySelector(sel);
  if (!el && want) {
    const pool = Array.from(document.querySelectorAll('a, button, input[type="submit"], input[type="button"], input[type="checkbox"], input[type="radio"], [role="button"], [role="link"], [role="tab"], [role="option"], [role="menuitem"], summary, label'))
      .filter((e) => !_isAdElement(e));
    const labelOf = (e) => (e.innerText || e.getAttribute('aria-label') || e.getAttribute('title') || e.value || '').replace(/\\s+/g, ' ').trim().toLowerCase();
    el = pool.find((e) => labelOf(e) === want) || pool.find((e) => labelOf(e).includes(want));
  }
  if (!el) return { found: false };
  if (_isAdElement(el)) {
    return { found: false, blocked_ad: true, reason: 'Blocked click on ad / transparent overlay element.' };
  }
  el.scrollIntoView({ block: 'center', inline: 'center', behavior: 'instant' });
  const neutralized = _neutralizeOverlaysAt(el);
  const tag = el.tagName.toLowerCase();
  const label = (el.innerText || el.getAttribute('aria-label') || el.value || '').replace(/\\s+/g, ' ').trim().slice(0, 80);

  // Safe direct same-tab navigation for <a href="http(s)://..."> links:
  // completely bypasses document-level JS clickjacking / popunder ad scripts AND target="_blank" tab spam!
  const linkEl = tag === 'a' ? el : (el.closest ? el.closest('a[href]') : null);
  if (linkEl && !linkEl.hasAttribute('download')) {
    const rawHref = (linkEl.getAttribute('href') || '').trim();
    if (rawHref && !rawHref.startsWith('#') && !/^javascript:/i.test(rawHref)) {
      let absUrl = '';
      try { absUrl = new URL(rawHref, location.href).href; } catch {}
      if (/^https?:\\/\\//i.test(absUrl)) {
        if (_isAdHref(absUrl)) {
          return { found: false, blocked_ad: true, reason: 'Blocked navigation to ad/tracker URL: ' + absUrl.slice(0, 120) };
        }
        return {
          found: true,
          tag: 'a',
          label,
          navigate_url: absUrl,
          neutralized_overlays: neutralized,
        };
      }
    }
    // Strip target="_blank" if it's a JS/hash link so it never spawns unwanted tabs
    if (linkEl.getAttribute('target') === '_blank') {
      linkEl.removeAttribute('target');
    }
  }

  // For interactive JS controls/buttons: invoke direct .click() (avoid synthetic bubbling mousedown/pointerdown popunder traps)
  el.click();
  return {
    found: true,
    tag,
    label,
    neutralized_overlays: neutralized,
  };
}`;

const DOM_SELECT_FN = `function(opts) {
  ${AD_HELPER_JS}
  const sel = String(opts.selector || '').trim();
  const wantText = String(opts.text || '').trim().toLowerCase();
  const wantValue = opts.value != null ? String(opts.value) : null;
  const wantOption = opts.option_text != null ? String(opts.option_text).trim().toLowerCase() : null;
  const highlight = String(opts.highlight_text || '').trim();

  // Mode A: Highlight/select a span of text on the page without dragging the mouse
  if (highlight) {
    const targetLower = highlight.toLowerCase();
    const walker = document.createTreeWalker(document.body || document.documentElement, NodeFilter.SHOW_TEXT);
    let node;
    while ((node = walker.nextNode())) {
      const txt = node.nodeValue || '';
      const idx = txt.toLowerCase().indexOf(targetLower);
      if (idx >= 0) {
        const range = document.createRange();
        range.setStart(node, idx);
        range.setEnd(node, idx + highlight.length);
        const s = window.getSelection();
        s.removeAllRanges();
        s.addRange(range);
        if (node.parentElement) node.parentElement.scrollIntoView({ block: 'center', behavior: 'instant' });
        return { ok: true, action: 'highlight', selected: s.toString().slice(0, 200) };
      }
    }
    return { ok: false, error: 'Text not found on page to select: ' + highlight };
  }

  let el = sel ? document.querySelector(sel) : null;
  if (!el && wantText) {
    const pool = Array.from(document.querySelectorAll('select, input[type="checkbox"], input[type="radio"], option, [role="option"], [role="tab"], [role="checkbox"], [role="radio"], [role="menuitem"], label, button, a'))
      .filter((e) => !_isAdElement(e));
    const labelOf = (e) => (e.innerText || e.getAttribute('aria-label') || e.getAttribute('name') || e.value || '').replace(/\\s+/g, ' ').trim().toLowerCase();
    el = pool.find((e) => labelOf(e) === wantText) || pool.find((e) => labelOf(e).includes(wantText));
  }
  if (!el) return { ok: false, error: 'Element not found for selection.' };
  if (_isAdElement(el)) return { ok: false, error: 'Blocked selection on ad/overlay element.' };
  el.scrollIntoView({ block: 'center', behavior: 'instant' });
  _neutralizeOverlaysAt(el);

  const tag = el.tagName.toLowerCase();
  if (tag === 'select') {
    const optsArr = Array.from(el.options || []);
    let chosen = null;
    if (wantValue !== null) chosen = optsArr.find((o) => o.value === wantValue);
    if (!chosen && wantOption) {
      chosen = optsArr.find((o) => (o.textContent || '').trim().toLowerCase() === wantOption)
        || optsArr.find((o) => (o.textContent || '').trim().toLowerCase().includes(wantOption));
    }
    if (!chosen) return { ok: false, error: 'Matching <option> not found in <select>.' };
    el.value = chosen.value;
    chosen.selected = true;
    el.dispatchEvent(new Event('input', { bubbles: true }));
    el.dispatchEvent(new Event('change', { bubbles: true }));
    return { ok: true, action: 'select_option', value: chosen.value, label: (chosen.textContent || '').trim() };
  }

  if (tag === 'input' && (el.type === 'checkbox' || el.type === 'radio')) {
    const desired = opts.checked != null ? !!opts.checked : true;
    if (el.checked !== desired) {
      el.click();
      if (el.checked !== desired) {
        el.checked = desired;
        el.dispatchEvent(new Event('input', { bubbles: true }));
        el.dispatchEvent(new Event('change', { bubbles: true }));
      }
    }
    return { ok: true, action: el.type, checked: !!el.checked, label: el.getAttribute('aria-label') || el.name || el.value || '' };
  }

  // Generic selectable ARIA tab / option / menuitem / label
  el.click();
  return { ok: true, action: 'select_element', tag, label: (el.innerText || el.getAttribute('aria-label') || '').trim().slice(0, 80) };
}`;

const DOM_TYPE_FN = `function(opts) {
  const sel = String(opts.selector || '').trim();
  const text = String(opts.text || '');
  const clear = opts.clear !== false;
  const submit = !!opts.submit;
  const el = sel ? document.querySelector(sel) : document.activeElement;
  if (!el || el === document.body) return { found: false };
  el.scrollIntoView({ block: 'center', behavior: 'instant' });
  el.focus();
  if ('value' in el) {
    const proto = el.tagName === 'TEXTAREA' ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype;
    const setter = Object.getOwnPropertyDescriptor(proto, 'value')?.set;
    const next = clear ? text : (String(el.value || '') + text);
    if (setter) setter.call(el, next);
    else el.value = next;
  } else if (el.isContentEditable) {
    el.textContent = clear ? text : ((el.textContent || '') + text);
  }
  el.dispatchEvent(new Event('input', { bubbles: true }));
  el.dispatchEvent(new Event('change', { bubbles: true }));
  if (submit) {
    const keyEv = { key: 'Enter', code: 'Enter', keyCode: 13, which: 13, bubbles: true, cancelable: true };
    el.dispatchEvent(new KeyboardEvent('keydown', keyEv));
    el.dispatchEvent(new KeyboardEvent('keypress', keyEv));
    el.dispatchEvent(new KeyboardEvent('keyup', keyEv));
    if (el.form) {
      if (typeof el.form.requestSubmit === 'function') el.form.requestSubmit();
      else el.form.submit();
    }
  }
  return { found: true, tag: el.tagName.toLowerCase() };
}`;

async function maybeCapture(tab, wantScreenshot) {
  if (!wantScreenshot) return null;
  try {
    const dataUrl = await browser.tabs.captureVisibleTab(tab.windowId, { format: 'jpeg', quality: 80 });
    return dataUrl;
  } catch {
    return null;
  }
}

async function handleAction(action, params) {
  if (action === 'list_tabs') {
    const tabs = await browser.tabs.query({});
    return {
      ai_tab_id: aiTabId,
      tabs: tabs.map((t) => ({
        id: t.id,
        windowId: t.windowId,
        active: !!t.active,
        ai_tab: t.id === aiTabId,
        pinned: !!t.pinned,
        audible: !!t.audible,
        title: t.title || '',
        url: t.url || '',
      })),
    };
  }

  if (action === 'open_tab') {
    const url = String(params.url || '').trim();
    if (!/^https?:\/\//i.test(url)) throw new Error('Only http(s) URLs are allowed.');
    if (isAdUrl(url)) throw new Error('Blocked navigation to known ad/tracker URL: ' + url.slice(0, 120));

    const wantNew = !!params.new_tab;
    const active = params.active !== false;
    let tab = null;
    let reused = false;

    if (params.tab_id != null && Number.isFinite(Number(params.tab_id))) {
      // Navigate explicit tab_id in place
      tab = await browser.tabs.update(Number(params.tab_id), { url, active });
      if (!isKitsuneUiUrl(url)) aiTabId = tab.id;
      reused = true;
    } else if (!wantNew) {
      // Reuse Kitsune's single dedicated AI browsing tab if already open
      const existing = await getLiveAiTab();
      if (existing) {
        tab = await browser.tabs.update(existing.id, { url, active });
        reused = true;
      }
    }

    if (!tab) {
      // Open ONE dedicated browsing tab for the AI (keeps user's own tabs untouched)
      tab = await browser.tabs.create({ url, active });
      if (!isKitsuneUiUrl(url)) aiTabId = tab.id;
    }

    await waitForTabLoad(tab.id, params.wait_ms || 1200);
    const updated = await browser.tabs.get(tab.id);
    let snap = null;
    try {
      const r = await runInTab(updated.id, DOM_INSPECT_FN, {});
      snap = r.data;
    } catch {}
    const screenshot = await maybeCapture(updated, !!params.screenshot);
    return { tab_id: updated.id, reused, url: updated.url, title: updated.title, snapshot: snap, screenshot };
  }

  if (action === 'switch_tab') {
    const tab = await resolveTab(params.tab_id);
    await browser.tabs.update(tab.id, { active: true });
    if (tab.windowId != null && !isKitsuneUiUrl(tab.url || '')) {
      aiTabId = tab.id;
    }
    if (tab.windowId != null) {
      try { await browser.windows.update(tab.windowId, { focused: true }); } catch {}
    }
    return { tab_id: tab.id, title: tab.title, url: tab.url };
  }

  if (action === 'read') {
    const { tab, data } = await runInTab(params.tab_id, DOM_INSPECT_FN, {
      full_page: !!params.full_page,
      max_chars: params.max_chars || 14000,
    });
    const screenshot = await maybeCapture(tab, !!params.screenshot);
    return { tab_id: tab.id, snapshot: data, screenshot };
  }

  if (action === 'scroll') {
    const { tab, data: step } = await runInTab(params.tab_id, DOM_SCROLL_FN, params);
    if (step && step.error) throw new Error(step.error);
    await sleep(Math.max(100, Math.min(5000, Number(params.wait_ms || 800))));
    const { data: snap } = await runInTab(tab.id, DOM_INSPECT_FN, {});
    const screenshot = await maybeCapture(tab, !!params.screenshot);
    return { tab_id: tab.id, step, snapshot: snap, screenshot };
  }

  if (action === 'click') {
    const targetTab = await resolveTab(params.tab_id);
    const guard = armClickGuard(targetTab);
    const { tab, data: clicked } = await runInTab(targetTab.id, DOM_CLICK_FN, params);
    if (!clicked || !clicked.found) {
      if (clicked && clicked.blocked_ad) {
        throw new Error(clicked.reason || 'Blocked click on ad/overlay element.');
      }
      throw new Error(`Clickable element not found (selector=${params.selector || ''}, text=${params.text || ''}).`);
    }

    let navigatedSameTab = false;
    if (clicked.navigate_url) {
      // Direct tab navigation — completely immune to JS popunder hijackers and target="_blank" tab spawning!
      await browser.tabs.update(tab.id, { url: clicked.navigate_url, active: true });
      if (!isKitsuneUiUrl(clicked.navigate_url)) aiTabId = tab.id;
      navigatedSameTab = true;
      await waitForTabLoad(tab.id, params.wait_ms || 900);
    } else {
      await sleep(Math.max(200, Math.min(5000, Number(params.wait_ms || 900))));
    }

    let snap = null;
    try {
      const r = await runInTab(tab.id, DOM_INSPECT_FN, {});
      snap = r.data;
    } catch {}
    const updated = await browser.tabs.get(tab.id);
    const screenshot = await maybeCapture(updated, !!params.screenshot);
    return {
      tab_id: updated.id,
      clicked,
      navigated_same_tab: navigatedSameTab,
      blocked_popups: guard.blocked.slice(),
      url: updated.url,
      title: updated.title,
      snapshot: snap,
      screenshot,
    };
  }

  if (action === 'select') {
    const targetTab = await resolveTab(params.tab_id);
    const guard = armClickGuard(targetTab);
    const { tab, data: selRes } = await runInTab(targetTab.id, DOM_SELECT_FN, params);
    if (!selRes || !selRes.ok) {
      throw new Error((selRes && selRes.error) || 'Could not select target element.');
    }
    await sleep(Math.max(100, Math.min(3000, Number(params.wait_ms || 400))));
    const { data: snap } = await runInTab(tab.id, DOM_INSPECT_FN, {});
    const screenshot = await maybeCapture(tab, !!params.screenshot);
    return {
      tab_id: tab.id,
      selection: selRes,
      blocked_popups: guard.blocked.slice(),
      snapshot: snap,
      screenshot,
    };
  }

  if (action === 'type') {
    const { tab, data: res } = await runInTab(params.tab_id, DOM_TYPE_FN, params);
    if (!res || !res.found) throw new Error(`Input element not found: ${params.selector || ''}`);
    await sleep(Math.max(100, Math.min(4000, Number(params.wait_ms || 600))));
    let snap = null;
    try {
      const r = await runInTab(tab.id, DOM_INSPECT_FN, {});
      snap = r.data;
    } catch {}
    const screenshot = await maybeCapture(tab, !!params.screenshot);
    return { tab_id: tab.id, typed: res, snapshot: snap, screenshot };
  }

  if (action === 'screenshot') {
    const tab = await resolveTab(params.tab_id);
    if (!tab.active) {
      await browser.tabs.update(tab.id, { active: true });
      await sleep(250);
    }
    const screenshot = await maybeCapture(tab, true);
    if (!screenshot) throw new Error('Could not capture Waterfox tab screenshot.');
    return { tab_id: tab.id, url: tab.url, title: tab.title, screenshot };
  }

  throw new Error('Unknown Waterfox action: ' + action);
}

browser.runtime.onMessage.addListener((msg) => {
  if (!msg || !msg.type) return;
  if (msg.type === 'kitsune_status') {
    return Promise.resolve({ connected, paused });
  }
  if (msg.type === 'kitsune_toggle_pause') {
    paused = !paused;
    browser.storage.local.set({ paused });
    if (paused && ws) {
      try { ws.close(); } catch {}
    } else if (!paused) {
      retryDelay = 1200;
      connect();
    }
    setBadge();
    return Promise.resolve({ connected, paused });
  }
});

loadConfig().then(() => {
  setBadge();
  connect();
});
"""

_DEFAULT_ICON_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">'
    '<rect width="64" height="64" rx="14" fill="#1b1430"/>'
    '<path d="M12 16l12 10 8-4 8 4 12-10-4 26-16 12-16-12z" fill="#ff8a3d"/>'
    '<path d="M22 36l10 14 10-14-10 4z" fill="#fff3e6"/>'
    '<circle cx="24" cy="32" r="3" fill="#1b1430"/><circle cx="40" cy="32" r="3" fill="#1b1430"/>'
    '</svg>'
)


# --------------------------------------------------------------------------
# Waterfox profile discovery & XPI packaging/installation
# --------------------------------------------------------------------------

def find_waterfox_profile() -> Path | None:
    """Locate the default Waterfox user profile directory (Flatpak or native)."""
    home = Path.home()
    roots = [
        home / ".var" / "app" / "net.waterfox.waterfox" / ".waterfox",
        home / ".waterfox",
    ]
    for root in roots:
        if not root.is_dir():
            continue
        ini = root / "profiles.ini"
        if ini.is_file():
            cp = configparser.RawConfigParser()
            try:
                cp.read(ini, encoding="utf-8")
                # Prefer Install* Default, then Default=1 profile, then first Profile*
                for sec in cp.sections():
                    if sec.startswith("Install") and cp.has_option(sec, "Default"):
                        cand = root / cp.get(sec, "Default")
                        if cand.is_dir():
                            return cand
                for sec in cp.sections():
                    if sec.startswith("Profile") and cp.get(sec, "Default", fallback="0") == "1":
                        p = cp.get(sec, "Path", fallback="")
                        cand = Path(p) if cp.get(sec, "IsRelative", fallback="1") == "0" else (root / p)
                        if cand.is_dir():
                            return cand
            except Exception:  # noqa: BLE001
                pass
        # Fallback: *.default-release directory
        for d in sorted(root.glob("*.default*")):
            if d.is_dir():
                return d
    return None


def build_xpi_bytes(base_url: str, access_token: str, icon_path: Path | None = None) -> bytes:
    """Package the Kitsune Waterfox Bridge MV2 WebExtension into an unsigned .xpi archive."""
    ws_base = base_url.rstrip("/").replace("https://", "wss://").replace("http://", "ws://")
    ws_url = f"{ws_base}/api/waterfox/ws?token={access_token}"
    config_json = json.dumps(
        {"ws_url": ws_url, "http_url": base_url.rstrip("/")},
        indent=2,
    )
    icon_svg = icon_path.read_text(encoding="utf-8") if (icon_path and icon_path.is_file()) else _DEFAULT_ICON_SVG

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("manifest.json", json.dumps(_MANIFEST_JSON, indent=2))
        zf.writestr("config.json", config_json)
        zf.writestr("background.js", _BACKGROUND_JS.lstrip())
        zf.writestr("popup.html", _POPUP_HTML.lstrip())
        zf.writestr("popup.js", _POPUP_JS.lstrip())
        zf.writestr("icon.svg", icon_svg)
    return buf.getvalue()


def install_waterfox_extension(
    base_url: str,
    access_token: str,
    *,
    profile_dir: Path | None = None,
    icon_path: Path | None = None,
) -> dict[str, Any]:
    """Install the Waterfox Bridge .xpi into the user's Waterfox profile and enable sideloading."""
    prof = profile_dir or find_waterfox_profile()
    if prof is None or not prof.is_dir():
        return {"installed": False, "error": "No Waterfox profile directory found."}

    ext_dir = prof / "extensions"
    ext_dir.mkdir(parents=True, exist_ok=True)
    xpi_path = ext_dir / f"{EXTENSION_ID}.xpi"
    xpi_bytes = build_xpi_bytes(base_url, access_token, icon_path=icon_path)
    tmp = xpi_path.with_suffix(".xpi.tmp")
    tmp.write_bytes(xpi_bytes)
    try:
        os.chmod(tmp, 0o600)
    except OSError:
        pass
    tmp.replace(xpi_path)

    # Ensure Waterfox auto-enables sideloaded profile extensions without manual clicks
    user_js = prof / "user.js"
    existing = user_js.read_text(encoding="utf-8", errors="replace") if user_js.is_file() else ""
    wanted_lines = [
        'user_pref("extensions.autoDisableScopes", 0);',
        'user_pref("extensions.enabledScopes", 15);',
    ]
    added = False
    lines = existing.splitlines()
    for wl in wanted_lines:
        if wl not in existing:
            lines.append(wl)
            added = True
    if added or not user_js.is_file():
        user_js.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")

    return {
        "installed": True,
        "profile_dir": str(prof),
        "xpi_path": str(xpi_path),
        "extension_id": EXTENSION_ID,
        "version": EXTENSION_VERSION,
        "size_bytes": len(xpi_bytes),
    }


# --------------------------------------------------------------------------
# Live WebSocket RPC bridge
# --------------------------------------------------------------------------

class WaterfoxBridge:
    """Thread-safe RPC bridge between Kitsune's tools and the Waterfox extension."""

    def __init__(self, captures_dir: Path, profile_dir: Path | None = None) -> None:
        self.captures_dir = Path(captures_dir)
        self.captures_dir.mkdir(parents=True, exist_ok=True)
        self._profile_dir = profile_dir
        self._lock = threading.Lock()
        self._ws: WebSocket | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._pending: dict[str, asyncio.Future] = {}
        self._connected_at: float | None = None
        self._client_version: str = ""

    def _effective_profile(self) -> Path | None:
        return self._profile_dir if self._profile_dir is not None else find_waterfox_profile()

    def status(self) -> dict[str, Any]:
        prof = self._effective_profile()
        xpi_present = bool(prof and (prof / "extensions" / f"{EXTENSION_ID}.xpi").is_file())
        with self._lock:
            connected = self._ws is not None
            conn_at = self._connected_at
            ver = self._client_version
        return {
            "connected": connected,
            "connected_at": conn_at,
            "client_version": ver,
            "extension_id": EXTENSION_ID,
            "extension_version": EXTENSION_VERSION,
            "extension_installed": xpi_present,
            "profile_dir": str(prof) if prof else None,
        }

    async def handle_ws(self, ws: WebSocket) -> None:
        await ws.accept()
        loop = asyncio.get_running_loop()
        with self._lock:
            old_ws = self._ws
            self._ws = ws
            self._loop = loop
            self._connected_at = time.time()
            self._client_version = EXTENSION_VERSION
        if old_ws is not None and old_ws is not ws:
            try:
                await old_ws.close()
            except Exception:  # noqa: BLE001
                pass

        try:
            while True:
                raw = await ws.receive_text()
                try:
                    msg = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                mtype = msg.get("type")
                if mtype == "hello":
                    with self._lock:
                        self._client_version = str(msg.get("version") or EXTENSION_VERSION)
                    continue
                if mtype == "pong":
                    continue
                req_id = msg.get("id")
                if req_id:
                    with self._lock:
                        fut = self._pending.pop(str(req_id), None)
                    if fut is not None and not fut.done():
                        if msg.get("ok"):
                            fut.set_result(msg.get("result"))
                        else:
                            fut.set_exception(WaterfoxError(str(msg.get("error") or "Waterfox action failed.")))
        except Exception:  # noqa: BLE001
            pass
        finally:
            with self._lock:
                if self._ws is ws:
                    self._ws = None
                    self._connected_at = None
                    for fut in self._pending.values():
                        if not fut.done():
                            fut.set_exception(WaterfoxError("Waterfox bridge disconnected."))
                    self._pending.clear()

    async def _call_async(self, action: str, params: dict[str, Any] | None = None, timeout: float = 20.0) -> Any:
        with self._lock:
            ws = self._ws
        if ws is None:
            raise WaterfoxError(
                "Waterfox Bridge extension is not connected yet. "
                "Open Kitsune Settings in Waterfox and click 'Install in Waterfox' (or restart Waterfox if already installed)."
            )
        req_id = secrets.token_hex(8)
        fut = asyncio.get_running_loop().create_future()
        with self._lock:
            self._pending[req_id] = fut
        try:
            await ws.send_text(json.dumps({"id": req_id, "action": action, "params": params or {}}))
            return await asyncio.wait_for(fut, timeout=timeout)
        except asyncio.TimeoutError as e:
            with self._lock:
                self._pending.pop(req_id, None)
            raise WaterfoxError(f"Waterfox action '{action}' timed out after {timeout:.0f}s.") from e

    def call_sync(self, action: str, params: dict[str, Any] | None = None, timeout: float = 20.0) -> Any:
        """Invoke a Waterfox extension action from a sync tool worker thread."""
        with self._lock:
            loop = self._loop
            ws = self._ws
        if ws is None or loop is None or loop.is_closed():
            raise WaterfoxError(
                "Waterfox Bridge extension is not connected yet. "
                "Open Kitsune Settings in Waterfox and click 'Install in Waterfox' (or restart Waterfox if already installed)."
            )
        cfut = asyncio.run_coroutine_threadsafe(self._call_async(action, params, timeout=timeout), loop)
        try:
            return cfut.result(timeout=timeout + 2.0)
        except WaterfoxError:
            raise
        except Exception as e:  # noqa: BLE001
            raise WaterfoxError(f"Waterfox RPC error: {e}") from e

    def _save_screenshot(self, data_url: str | None, pending_images: list[dict] | None) -> dict[str, Any] | None:
        if not data_url or not isinstance(data_url, str) or ";base64," not in data_url:
            return None
        try:
            raw = base64.b64decode(data_url.split(";base64,", 1)[1])
        except Exception:  # noqa: BLE001
            return None
        stamp = time.strftime("%Y%m%d-%H%M%S") + f"-{secrets.token_hex(3)}"
        fname = f"waterfox-{stamp}.jpg"
        out = self.captures_dir / fname
        out.write_bytes(raw)
        cap = {
            "filename": fname,
            "path": str(out),
            "url": f"/api/screen/captures/{fname}",
            "size_bytes": len(raw),
            "backend": "waterfox-bridge",
            "mode": "waterfox-tab",
        }
        if pending_images is not None:
            pending_images.append(cap)
        return cap

    def format_snapshot(
        self,
        snap: dict[str, Any] | None,
        *,
        header: str = "",
        tab_id: int | None = None,
        note: str = "",
        cap: dict[str, Any] | None = None,
    ) -> str:
        lines: list[str] = []
        if header:
            lines.append(header)
        if tab_id is not None:
            lines.append(f"Waterfox Tab #{tab_id}")
        if snap:
            lines.append(f"URL: {snap.get('url', '')}")
            if snap.get("title"):
                lines.append(f"Title: {snap.get('title')}")
            sy = snap.get("scrollY", 0)
            my = snap.get("maxScrollY", 0)
            sh = snap.get("scrollHeight", 0)
            pct = snap.get("percent", 100)
            flags = [f for f, ok in (("AT TOP", snap.get("atTop")), ("AT BOTTOM", snap.get("atBottom"))) if ok]
            fstr = f" [{', '.join(flags)}]" if flags else ""
            lines.append(f"Scroll: y={sy}px / max={my}px ({pct}%, page height={sh}px){fstr}")
        if note:
            lines.append(note)
        if cap:
            lines.append(f"Screenshot attached: {cap['filename']} ({cap['size_bytes']} bytes)")

        if snap and snap.get("fullText") is not None:
            lines.append("\n--- Full rendered page text ---")
            lines.append(snap["fullText"] or "(empty)")
            if snap.get("fullTruncated"):
                lines.append(f"\n... [truncated {snap['fullTruncated']} chars]")
        elif snap:
            vis = (snap.get("visibleText") or "").strip()
            lines.append("\n--- Visible viewport text ---")
            lines.append(vis if vis else "(no visible text)")
            inter = snap.get("interactives") or []
            if inter:
                lines.append("\n--- Interactive / selectable elements ---")
                for idx, el in enumerate(inter[:25], 1):
                    extra = ""
                    if el.get("options"):
                        opts_preview = ", ".join(
                            f"{'*' if o.get('selected') else ''}{o.get('text')!r} (val={o.get('value')!r})"
                            for o in el["options"][:8]
                        )
                        extra = f" options=[{opts_preview}]"
                    elif "checked" in el:
                        extra = f" checked={el['checked']}"
                    elif el.get("href"):
                        extra = f" -> {el['href']}"
                    lines.append(f"{idx}. <{el['tag']}> {el.get('text', '')!r} (selector: {el['selector']}){extra}")
        return "\n".join(lines)
