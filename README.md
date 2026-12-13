[README.md](https://github.com/user-attachments/files/36296540/README.md)
# Kitsune
A local custom AI harness
# Kitsune 🦊

A local-first AI assistant harness for OpenAI-compatible model servers
(PolyStrata, llama.cpp, RustingStrata, vLLM, …) inspired by [Rhodes.Core](https://github.com/Shapto/Rhodes.Core).

## One-Click Launch

Click the **Kitsune** icon on your Desktop or in the KDE Application Launcher.
It automatically starts the Kitsune server (if it isn't already running) and opens `http://127.0.0.1:8157` in your browser. Right-click the icon for **Restart Server**, **Stop Server**, or **Open Project Folder**.

CLI equivalents (optional):
```bash
./kitsune-launch.sh            # start (if needed) and open browser
./kitsune-launch.sh --restart  # restart server cleanly
./kitsune-launch.sh --stop     # stop server
./kitsune-launch.sh --status   # check health
```

## Key Features

- **Streaming Chat + Smart Thinking**: Auto/Off/Light/Full/Code thinking levels, inline `<think>` splitter, repetition loop protection, Stop/Regenerate, pinning, and automatic chat titling.
- **Connected Accounts (GitHub first-class)**: Connect GitHub (PAT or `gh` CLI import), browse your repos & notifications, one-click clone into workspace, inspect repos/issues/PRs via tools; plus GitLab, Discord/Slack webhooks, OpenRouter/Cloud LLM, and Custom HTTP services.
- **Workspace File Browser**: Browse, preview text/code/images, upload, download, zip folders, rename, and safe move-to-trash (`.kitsune-trash`).
- **Procedural Skills (`SKILL.md`)**: Reusable guides stored in `data/skills/<name>/SKILL.md`, indexed in the system prompt, editable in the UI, and safely archived on delete.
- **Scratch Chat**: Throwaway LM Studio–style sandbox with custom system prompts, temperature slider, thinking selector, and saved personas — zero memory or tool pollution.
- **Long-Term Memory with Undo**: SQLite keyword/recency/usage ranking, manual add/edit/forget, automatic background extraction, and instant Undo history.
- **Safe Workspace Tools**: Persistent per-conversation read-ledger, post-edit syntax checking (Python, JSON, TOML, XML/SVG, Bash, JS), `AGENTS.md`/`CLAUDE.md` folder notes, and approval gates for risky actions.
- **Autonomy & Journal Cards**: Scheduled command/agent triggers, proactive check-ins, and a readable Journal Cards feed.
- **System & GPU Vitals**: Live CPU %, temperature, RAM, Disk, Battery, and NVIDIA GPU utilization/VRAM/power draw.
- **IDE Endpoint (`/v1`)**: Exposes `kitsune` (full agent with memory & tools) and `kitsune-direct` (direct engine passthrough) for VS Code, Rider, and other OpenAI-compatible clients.
- **Local-First Security**: Seamless loopback access (`allow_localhost = true` by default) + HttpOnly cookie login & Bearer token auth for remote/IDE access.

## Configuration

Precedence: defaults < `config.toml` < `config.local.toml` < `data/settings.json` (editable from Settings UI).

## Tests

```bash
.venv/bin/python -m unittest discover -s tests -v
```
