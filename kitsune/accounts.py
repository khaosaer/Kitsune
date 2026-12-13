"""Connected external accounts (GitHub first-class, GitLab, Webhooks, APIs, Custom).

Secrets are persisted locally in `<data_dir>/accounts.json` with 0600 permissions
and are NEVER sent back in plaintext over HTTP responses (only masked previews).
Also includes Rhodes.Core-inspired GitHub API repository & raw-file reader.
"""
from __future__ import annotations

import base64
import json
import os
import re
import shutil
import subprocess
import threading
import time
import urllib.parse
from pathlib import Path
from typing import Any

import httpx

GITHUB_API = "https://api.github.com"
GITHUB_LINK_RE = re.compile(
    r"^https?://(?:www\.)?github\.com/(?P<owner>[A-Za-z0-9_.-]+)/(?P<repo>[A-Za-z0-9_.-]+)"
    r"(?:/(?P<kind>tree|blob)/(?P<ref>[^/?#]+)(?:/(?P<path>[^?#]*))?)?/?(?:\?.*)?$",
    re.IGNORECASE,
)

PROVIDER_CATALOG: list[dict[str, Any]] = [
    {
        "id": "github",
        "name": "GitHub",
        "icon": "🐙",
        "category": "git",
        "description": "Access repositories, issues, PRs, notifications, smart code fetching, and one-click cloning into your workspace.",
        "fields": [
            {"key": "token", "label": "Personal Access Token", "secret": True, "placeholder": "ghp_... or github_pat_..."},
        ],
        "help_url": "https://github.com/settings/tokens/new?description=Kitsune&scopes=repo,read:user,notifications",
    },
    {
        "id": "gitlab",
        "name": "GitLab",
        "icon": "🦊",
        "category": "git",
        "description": "Connect GitLab.com or a self-hosted GitLab instance for repositories and issues.",
        "fields": [
            {"key": "base_url", "label": "Instance URL", "secret": False, "placeholder": "https://gitlab.com", "default": "https://gitlab.com"},
            {"key": "token", "label": "Personal Access Token", "secret": True, "placeholder": "glpat-..."},
        ],
        "help_url": "https://gitlab.com/-/user_settings/personal_access_tokens",
    },
    {
        "id": "discord",
        "name": "Discord Webhook",
        "icon": "💬",
        "category": "messaging",
        "description": "Let Kitsune post notifications, job summaries, or autonomous updates straight to a Discord channel.",
        "fields": [
            {"key": "webhook_url", "label": "Webhook URL", "secret": True, "placeholder": "https://discord.com/api/webhooks/..."},
            {"key": "label", "label": "Channel Label", "secret": False, "placeholder": "#kitsune-updates"},
        ],
    },
    {
        "id": "slack",
        "name": "Slack Webhook",
        "icon": "📣",
        "category": "messaging",
        "description": "Send autonomous cards and trigger outputs to a Slack incoming webhook.",
        "fields": [
            {"key": "webhook_url", "label": "Webhook URL", "secret": True, "placeholder": "https://hooks.slack.com/services/..."},
            {"key": "label", "label": "Channel Label", "secret": False, "placeholder": "#alerts"},
        ],
    },
    {
        "id": "openrouter",
        "name": "OpenRouter / Cloud LLM",
        "icon": "🌐",
        "category": "ai",
        "description": "Optional cloud OpenAI-compatible provider key (OpenRouter, OpenAI, Anthropic-compatible proxy).",
        "fields": [
            {"key": "base_url", "label": "Base URL", "secret": False, "placeholder": "https://openrouter.ai/api/v1", "default": "https://openrouter.ai/api/v1"},
            {"key": "token", "label": "API Key", "secret": True, "placeholder": "sk-or-..."},
            {"key": "model", "label": "Default Model (optional)", "secret": False, "placeholder": "anthropic/claude-sonnet-4"},
        ],
    },
    {
        "id": "custom",
        "name": "Custom HTTP / API Service",
        "icon": "🔌",
        "category": "custom",
        "description": "Connect any REST API with a base URL and Bearer/API-Key header for Kitsune tools.",
        "fields": [
            {"key": "label", "label": "Service Name", "secret": False, "placeholder": "My Home API"},
            {"key": "base_url", "label": "Base URL", "secret": False, "placeholder": "https://api.example.com"},
            {"key": "header_name", "label": "Auth Header", "secret": False, "placeholder": "Authorization", "default": "Authorization"},
            {"key": "token", "label": "Token / Header Value", "secret": True, "placeholder": "Bearer ..."},
        ],
    },
]


def _mask_secret(value: str) -> str:
    s = (value or "").strip()
    if not s:
        return ""
    if len(s) <= 8:
        return "••••"
    return f"{s[:4]}••••{s[-4:]}"


def _format_size(n: int) -> str:
    if n < 1024:
        return f"{n} B"
    if n < 1024 * 1024:
        return f"{n / 1024:.1f} KB"
    return f"{n / (1024 * 1024):.1f} MB"


class AccountStore:
    """Manages connected external accounts stored in `<data_dir>/accounts.json`."""

    def __init__(self, data_dir: Path):
        self.path = Path(data_dir) / "accounts.json"
        self._lock = threading.Lock()
        self._data: dict[str, dict[str, Any]] = {}
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            self._data = {}
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            self._data = raw if isinstance(raw, dict) else {}
        except (json.JSONDecodeError, OSError):
            self._data = {}

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self._data, indent=2, ensure_ascii=False), encoding="utf-8")
        os.chmod(tmp, 0o600)
        tmp.replace(self.path)

    # -- read / mask --------------------------------------------------------
    def get_raw(self, provider_id: str) -> dict[str, Any] | None:
        with self._lock:
            entry = self._data.get(provider_id)
            return dict(entry) if entry else None

    def get_token(self, provider_id: str) -> str:
        raw = self.get_raw(provider_id)
        return (raw.get("token") or "").strip() if raw else ""

    def list_public(self) -> list[dict[str, Any]]:
        """Return catalog entries merged with masked connection state (no raw secrets)."""
        with self._lock:
            snapshot = {k: dict(v) for k, v in self._data.items()}
        out: list[dict[str, Any]] = []
        for meta in PROVIDER_CATALOG:
            pid = meta["id"]
            stored = snapshot.get(pid)
            connected = bool(stored and stored.get("connected"))
            public_fields: dict[str, Any] = {}
            if stored:
                for f in meta["fields"]:
                    key = f["key"]
                    val = stored.get(key, "")
                    public_fields[key] = _mask_secret(val) if f.get("secret") else val
            out.append({
                **meta,
                "connected": connected,
                "profile": stored.get("profile") if stored else None,
                "connected_at": stored.get("connected_at") if stored else None,
                "last_checked": stored.get("last_checked") if stored else None,
                "scopes": stored.get("scopes", []) if stored else [],
                "rate_limit": stored.get("rate_limit") if stored else None,
                "values": public_fields,
            })
        return out

    def summary_for_prompt(self) -> str:
        """Compact summary of connected accounts for the agent's system prompt."""
        with self._lock:
            snapshot = {k: dict(v) for k, v in self._data.items()}
        lines: list[str] = []
        gh = snapshot.get("github")
        if gh and gh.get("connected"):
            login = (gh.get("profile") or {}).get("login") or "connected"
            lines.append(
                f"- GitHub: connected as @{login} (tools: github_repos, github_repo_info, github_issues, clone_repo)"
            )
        gl = snapshot.get("gitlab")
        if gl and gl.get("connected"):
            user = (gl.get("profile") or {}).get("username") or "connected"
            lines.append(f"- GitLab ({gl.get('base_url', 'https://gitlab.com')}): connected as @{user}")
        for hook in ("discord", "slack"):
            h = snapshot.get(hook)
            if h and h.get("connected"):
                lbl = h.get("label") or hook
                lines.append(f"- {hook.title()} webhook: connected ({lbl}) — use `send_webhook`")
        custom = snapshot.get("custom")
        if custom and custom.get("connected"):
            lines.append(
                f"- Custom API: {custom.get('label') or 'custom'} ({custom.get('base_url', '')})"
            )
        if not lines:
            return ""
        return "## Connected accounts\n" + "\n".join(lines)

    def disconnect(self, provider_id: str) -> bool:
        with self._lock:
            if provider_id not in self._data:
                return False
            del self._data[provider_id]
            self._save()
            return True

    # -- GitHub verification & API ------------------------------------------
    def _github_headers(self, token: str | None = None) -> dict[str, str]:
        tok = token if token is not None else self.get_token("github")
        headers = {
            "Accept": "application/vnd.github+json",
            "User-Agent": "Kitsune/0.2",
            "X-GitHub-Api-Version": "2022-11-28",
        }
        if tok:
            headers["Authorization"] = f"Bearer {tok}"
        return headers

    async def connect_github(self, token: str) -> dict[str, Any]:
        tok = (token or "").strip()
        if not tok:
            raise ValueError("GitHub token is required.")
        info = await self.verify_github_token(tok)
        now = time.time()
        record = {
            "connected": True,
            "token": tok,
            "profile": info["profile"],
            "scopes": info["scopes"],
            "rate_limit": info["rate_limit"],
            "connected_at": now,
            "last_checked": now,
        }
        with self._lock:
            self._data["github"] = record
            self._save()
        return self._public_single("github")

    async def import_github_from_gh_cli(self) -> dict[str, Any]:
        """Try importing an active token from `gh auth token` if the user logged into gh CLI."""
        gh_bin = shutil.which("gh")
        if not gh_bin:
            raise ValueError("GitHub CLI (`gh`) is not installed.")
        try:
            proc = subprocess.run(
                [gh_bin, "auth", "token"],
                capture_output=True,
                text=True,
                timeout=8,
            )
        except (OSError, subprocess.TimeoutExpired) as e:
            raise ValueError(f"Could not query gh CLI: {e}") from e
        tok = (proc.stdout or "").strip()
        if proc.returncode != 0 or not tok:
            raise ValueError("GitHub CLI is not logged in. Run `gh auth login` or paste a Personal Access Token.")
        return await self.connect_github(tok)

    async def verify_github_token(self, token: str) -> dict[str, Any]:
        async with httpx.AsyncClient(timeout=15.0) as client:
            r = await client.get(f"{GITHUB_API}/user", headers=self._github_headers(token))
        if r.status_code == 401:
            raise ValueError("GitHub rejected that token (401 Unauthorized). Check that it is valid and not expired.")
        if r.status_code != 200:
            raise ValueError(f"GitHub API returned HTTP {r.status_code}: {r.text[:200]}")
        u = r.json()
        scopes_hdr = r.headers.get("x-oauth-scopes", "")
        scopes = [s.strip() for s in scopes_hdr.split(",") if s.strip()]
        rate_limit = {
            "remaining": _to_int(r.headers.get("x-ratelimit-remaining")),
            "limit": _to_int(r.headers.get("x-ratelimit-limit")),
            "reset": _to_int(r.headers.get("x-ratelimit-reset")),
        }
        return {
            "profile": {
                "login": u.get("login"),
                "name": u.get("name") or u.get("login"),
                "avatar_url": u.get("avatar_url"),
                "html_url": u.get("html_url"),
                "public_repos": u.get("public_repos", 0),
                "total_private_repos": u.get("total_private_repos"),
                "bio": u.get("bio") or "",
            },
            "scopes": scopes,
            "rate_limit": rate_limit,
        }

    async def test_github(self) -> dict[str, Any]:
        tok = self.get_token("github")
        if not tok:
            raise ValueError("GitHub is not connected.")
        info = await self.verify_github_token(tok)
        with self._lock:
            entry = self._data.get("github", {})
            entry.update({
                "connected": True,
                "profile": info["profile"],
                "scopes": info["scopes"],
                "rate_limit": info["rate_limit"],
                "last_checked": time.time(),
            })
            self._data["github"] = entry
            self._save()
        return self._public_single("github")

    async def list_github_repos(self, query: str = "", limit: int = 30) -> list[dict[str, Any]]:
        tok = self.get_token("github")
        if not tok:
            raise ValueError("Connect GitHub first to list your repositories.")
        params = {"sort": "updated", "per_page": min(max(limit, 1), 100), "affiliation": "owner,collaborator,organization_member"}
        async with httpx.AsyncClient(timeout=20.0) as client:
            r = await client.get(f"{GITHUB_API}/user/repos", headers=self._github_headers(tok), params=params)
        if r.status_code != 200:
            raise ValueError(f"GitHub repos error HTTP {r.status_code}: {r.text[:200]}")
        repos = r.json()
        q = (query or "").strip().lower()
        out = []
        for repo in repos:
            full_name = repo.get("full_name", "")
            desc = repo.get("description") or ""
            if q and q not in full_name.lower() and q not in desc.lower():
                continue
            out.append({
                "full_name": full_name,
                "name": repo.get("name"),
                "owner": (repo.get("owner") or {}).get("login"),
                "private": bool(repo.get("private")),
                "description": desc,
                "language": repo.get("language"),
                "stars": repo.get("stargazers_count", 0),
                "default_branch": repo.get("default_branch", "main"),
                "html_url": repo.get("html_url"),
                "clone_url": repo.get("clone_url"),
                "updated_at": repo.get("updated_at"),
                "open_issues_count": repo.get("open_issues_count", 0),
            })
        return out[:limit]

    async def list_github_notifications(self, limit: int = 20) -> list[dict[str, Any]]:
        tok = self.get_token("github")
        if not tok:
            raise ValueError("Connect GitHub first.")
        async with httpx.AsyncClient(timeout=15.0) as client:
            r = await client.get(
                f"{GITHUB_API}/notifications",
                headers=self._github_headers(tok),
                params={"per_page": min(max(limit, 1), 50)},
            )
        if r.status_code == 403:
            return []  # token may not have notifications scope
        if r.status_code != 200:
            raise ValueError(f"GitHub notifications error HTTP {r.status_code}")
        out = []
        for n in r.json():
            subj = n.get("subject") or {}
            repo = n.get("repository") or {}
            out.append({
                "id": n.get("id"),
                "unread": bool(n.get("unread")),
                "reason": n.get("reason"),
                "type": subj.get("type"),
                "title": subj.get("title"),
                "repo": repo.get("full_name"),
                "updated_at": n.get("updated_at"),
                "repo_url": repo.get("html_url"),
            })
        return out

    async def list_github_issues(self, repo: str, state: str = "open", limit: int = 20) -> list[dict[str, Any]]:
        if "/" not in repo:
            raise ValueError("Repository must be in 'owner/repo' format.")
        async with httpx.AsyncClient(timeout=15.0) as client:
            r = await client.get(
                f"{GITHUB_API}/repos/{repo}/issues",
                headers=self._github_headers(),
                params={"state": state, "per_page": min(max(limit, 1), 50)},
            )
        if r.status_code != 200:
            raise ValueError(f"GitHub issues error HTTP {r.status_code}: {r.text[:200]}")
        out = []
        for it in r.json():
            out.append({
                "number": it.get("number"),
                "title": it.get("title"),
                "state": it.get("state"),
                "is_pr": "pull_request" in it,
                "user": (it.get("user") or {}).get("login"),
                "labels": [lb.get("name") for lb in (it.get("labels") or [])],
                "html_url": it.get("html_url"),
                "updated_at": it.get("updated_at"),
                "body_preview": (it.get("body") or "")[:300],
            })
        return out

    async def create_github_issue(self, repo: str, title: str, body: str = "", labels: list[str] | None = None) -> dict[str, Any]:
        tok = self.get_token("github")
        if not tok:
            raise ValueError("Connect GitHub with a token that has `repo` scope to create issues.")
        if "/" not in repo or not title.strip():
            raise ValueError("Both 'owner/repo' and a non-empty title are required.")
        payload: dict[str, Any] = {"title": title.strip(), "body": body}
        if labels:
            payload["labels"] = labels
        async with httpx.AsyncClient(timeout=15.0) as client:
            r = await client.post(
                f"{GITHUB_API}/repos/{repo}/issues",
                headers=self._github_headers(tok),
                json=payload,
            )
        if r.status_code not in (200, 201):
            raise ValueError(f"GitHub create issue failed HTTP {r.status_code}: {r.text[:250]}")
        d = r.json()
        return {"number": d.get("number"), "title": d.get("title"), "html_url": d.get("html_url")}

    def read_github_url_sync(self, url: str) -> str | None:
        """Ported from Rhodes.Core WebReader.cs: turn GitHub repo/blob URLs into clean trees/files."""
        m = GITHUB_LINK_RE.match(url.strip())
        if not m:
            return None
        owner = m.group("owner")
        repo = m.group("repo")
        if repo.endswith(".git"):
            repo = repo[:-4]
        kind = (m.group("kind") or "").lower()
        ref = m.group("ref")
        subpath = urllib.parse.unquote((m.group("path") or "").strip("/"))

        headers = self._github_headers()
        with httpx.Client(timeout=20.0, follow_redirects=True) as client:
            if kind == "blob" and ref:
                raw_url = f"https://raw.githubusercontent.com/{owner}/{repo}/{ref}/{subpath}"
                r = client.get(raw_url, headers=headers)
                if r.status_code == 200:
                    return f"GitHub file {owner}/{repo}@{ref}:{subpath}\n\n{r.text}"
                # Private repos may need the contents API instead of raw.githubusercontent.com
                api_r = client.get(
                    f"{GITHUB_API}/repos/{owner}/{repo}/contents/{subpath}",
                    headers=headers,
                    params={"ref": ref},
                )
                if api_r.status_code == 200:
                    data = api_r.json()
                    if data.get("encoding") == "base64" and data.get("content"):
                        decoded = base64.b64decode(data["content"]).decode("utf-8", errors="replace")
                        return f"GitHub file {owner}/{repo}@{ref}:{subpath}\n\n{decoded}"
                raise ValueError(f"GitHub file fetch failed HTTP {r.status_code}")

            info_r = client.get(f"{GITHUB_API}/repos/{owner}/{repo}", headers=headers)
            if info_r.status_code == 404:
                raise ValueError("GitHub repository not found (or private — connect your GitHub account in Accounts).")
            if info_r.status_code in (403, 429):
                raise ValueError("GitHub rate limit reached. Connect a GitHub token in Accounts to raise the limit to 5,000/hr.")
            info_r.raise_for_status()
            info = info_r.json()
            branch = ref or info.get("default_branch") or "main"

            tree_r = client.get(
                f"{GITHUB_API}/repos/{owner}/{repo}/git/trees/{urllib.parse.quote(branch, safe='')}",
                headers=headers,
                params={"recursive": "1"},
            )
            tree_entries = []
            truncated = False
            if tree_r.status_code == 200:
                td = tree_r.json()
                truncated = bool(td.get("truncated"))
                prefix = f"{subpath}/" if subpath else ""
                for e in td.get("tree", []):
                    p = e.get("path", "")
                    if p.startswith(prefix):
                        tree_entries.append((p[len(prefix):], e.get("type"), e.get("size") or 0))

            lines = [f"GitHub repository {owner}/{repo}" + (f", folder {subpath}" if subpath else "")]
            if info.get("description"):
                lines.append(f"Description: {info['description']}")
            lines.append(
                f"Branch: {branch} · language: {info.get('language') or 'unknown'} · "
                f"stars: {info.get('stargazers_count', 0)} · private: {bool(info.get('private'))}"
            )
            lines.append("")
            shown = tree_entries[:250]
            trunc_note = ", truncated by GitHub" if truncated else ""
            lines.append(f"Files ({len(shown)} of {len(tree_entries)}{trunc_note}):")
            for rel, etype, size in shown:
                lines.append(f"  {rel}/" if etype == "tree" else f"  {rel} ({_format_size(size)})")

            if not subpath:
                readme_r = client.get(f"{GITHUB_API}/repos/{owner}/{repo}/readme", headers=headers)
                if readme_r.status_code == 200:
                    rd = readme_r.json()
                    if rd.get("encoding") == "base64" and rd.get("content"):
                        readme_text = base64.b64decode(rd["content"]).decode("utf-8", errors="replace")
                        if len(readme_text) > 4000:
                            readme_text = readme_text[:4000] + "\n[README continues]"
                        lines.append("\nREADME:\n" + readme_text)

            lines.append(f"\nTo read a file, fetch https://github.com/{owner}/{repo}/blob/{branch}/<path>")
            return "\n".join(lines)

    def clone_repo_sync(self, repo_or_url: str, workspace: Path, folder_name: str = "") -> dict[str, Any]:
        """Clone a GitHub/Git repository into workspace without writing secrets to disk."""
        raw = (repo_or_url or "").strip()
        if not raw:
            raise ValueError("Repository name or URL is required.")
        if re.match(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$", raw):
            clone_url = f"https://github.com/{raw}.git"
            default_folder = raw.split("/")[-1]
        elif raw.startswith("https://") or raw.startswith("http://") or raw.startswith("git@"):
            clone_url = raw
            default_folder = raw.rstrip("/").split("/")[-1].removesuffix(".git")
        else:
            raise ValueError("Provide either 'owner/repo' or an https:// / git@ URL.")

        target_name = re.sub(r"[^A-Za-z0-9_.-]+", "-", (folder_name or default_folder).strip())
        if not target_name or target_name in (".", ".."):
            raise ValueError("Invalid target folder name.")

        dest = (workspace.resolve() / target_name).resolve()
        if not dest.is_relative_to(workspace.resolve()):
            raise ValueError("Target folder escapes workspace.")
        if dest.exists():
            raise ValueError(f"Folder '{target_name}' already exists in workspace.")

        cmd = ["git", "clone", "--depth", "1"]
        env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
        tok = self.get_token("github")
        # Inject auth header transiently for github.com HTTPS clones; never persisted to .git/config.
        if tok and clone_url.startswith("https://github.com/"):
            basic = base64.b64encode(f"x-access-token:{tok}".encode()).decode("ascii")
            cmd.extend(["-c", f"http.https://github.com/.extraheader=Authorization: Basic {basic}"])
        cmd.extend([clone_url, str(dest)])

        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180, env=env)
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or "git clone failed").strip()
            # Ensure token never leaks into error output.
            if tok:
                err = err.replace(tok, "***")
            raise ValueError(err[:500])

        return {"folder": target_name, "path": str(dest), "url": clone_url}

    # -- Generic providers (GitLab, Discord, Slack, OpenRouter, Custom) -----
    async def connect_provider(self, provider_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        if provider_id == "github":
            return await self.connect_github(payload.get("token", ""))

        meta = next((p for p in PROVIDER_CATALOG if p["id"] == provider_id), None)
        if not meta:
            raise ValueError(f"Unknown account provider: {provider_id}")

        existing = self.get_raw(provider_id) or {}
        record: dict[str, Any] = {**existing}
        for f in meta["fields"]:
            key = f["key"]
            val = payload.get(key)
            if val is not None:
                val = str(val).strip()
                # Ignore masked placeholder if user didn't re-enter secret
                if f.get("secret") and "••••" in val:
                    continue
                record[key] = val
            elif key not in record and f.get("default"):
                record[key] = f["default"]

        profile: dict[str, Any] = {}
        if provider_id == "gitlab":
            base = (record.get("base_url") or "https://gitlab.com").rstrip("/")
            tok = record.get("token", "")
            if not tok:
                raise ValueError("GitLab Personal Access Token is required.")
            async with httpx.AsyncClient(timeout=15.0) as client:
                r = await client.get(f"{base}/api/v4/user", headers={"PRIVATE-TOKEN": tok})
            if r.status_code != 200:
                raise ValueError(f"GitLab rejected token (HTTP {r.status_code}).")
            u = r.json()
            profile = {
                "username": u.get("username"),
                "name": u.get("name"),
                "avatar_url": u.get("avatar_url"),
                "web_url": u.get("web_url"),
            }
        elif provider_id in ("discord", "slack"):
            url = record.get("webhook_url", "")
            if not url.startswith("https://"):
                raise ValueError("A valid https:// webhook URL is required.")
            profile = {"label": record.get("label") or provider_id.title()}
        elif provider_id == "openrouter":
            base = (record.get("base_url") or "https://openrouter.ai/api/v1").rstrip("/")
            tok = record.get("token", "")
            if not tok:
                raise ValueError("API key is required.")
            async with httpx.AsyncClient(timeout=15.0) as client:
                r = await client.get(f"{base}/models", headers={"Authorization": f"Bearer {tok}"})
            if r.status_code == 401:
                raise ValueError("Provider rejected API key (401 Unauthorized).")
            profile = {"base_url": base, "model": record.get("model") or ""}
        elif provider_id == "custom":
            base = (record.get("base_url") or "").rstrip("/")
            if not base.startswith(("http://", "https://")):
                raise ValueError("Base URL must start with http:// or https://.")
            profile = {"label": record.get("label") or base, "base_url": base}

        now = time.time()
        record.update({
            "connected": True,
            "profile": profile,
            "connected_at": record.get("connected_at") or now,
            "last_checked": now,
        })
        with self._lock:
            self._data[provider_id] = record
            self._save()
        return self._public_single(provider_id)

    async def send_webhook(self, provider_id: str, message: str) -> str:
        if provider_id not in ("discord", "slack"):
            raise ValueError("Provider must be 'discord' or 'slack'.")
        raw = self.get_raw(provider_id)
        if not raw or not raw.get("connected") or not raw.get("webhook_url"):
            raise ValueError(f"{provider_id.title()} webhook is not connected.")
        body = {"content": message[:2000]} if provider_id == "discord" else {"text": message[:3000]}
        async with httpx.AsyncClient(timeout=15.0) as client:
            r = await client.post(raw["webhook_url"], json=body)
        if r.status_code >= 400:
            raise ValueError(f"{provider_id.title()} webhook error HTTP {r.status_code}: {r.text[:200]}")
        return f"Sent message to {provider_id.title()} ({raw.get('label') or 'webhook'})."

    def _public_single(self, provider_id: str) -> dict[str, Any]:
        for item in self.list_public():
            if item["id"] == provider_id:
                return item
        raise ValueError(f"Unknown provider: {provider_id}")


def detect_cli_tools() -> dict[str, Any]:
    """Check local developer CLI login status (Claude Code CLI & GitHub CLI)."""
    result: dict[str, Any] = {
        "claude_code": {"installed": False, "logged_in": False, "version": None},
        "gh_cli": {"installed": False, "logged_in": False},
    }
    claude_bin = shutil.which("claude")
    if claude_bin:
        result["claude_code"]["installed"] = True
        try:
            st = subprocess.run([claude_bin, "auth", "status"], capture_output=True, text=True, timeout=5)
            data = json.loads(st.stdout or "{}")
            result["claude_code"]["logged_in"] = bool(data.get("loggedIn"))
            result["claude_code"]["auth_method"] = data.get("authMethod")
        except Exception:
            pass
    gh_bin = shutil.which("gh")
    if gh_bin:
        result["gh_cli"]["installed"] = True
        try:
            st = subprocess.run([gh_bin, "auth", "status"], capture_output=True, text=True, timeout=5)
            result["gh_cli"]["logged_in"] = st.returncode == 0
        except Exception:
            pass
    return result


def _to_int(v: str | None) -> int | None:
    try:
        return int(v) if v is not None else None
    except ValueError:
        return None
