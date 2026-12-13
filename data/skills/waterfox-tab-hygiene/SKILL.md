---
name: waterfox-tab-hygiene
description: "Use when browsing with the waterfox_* tools. Navigate inside an existing tab instead of spawning new ones, and verify tab IDs before use."
---

# Waterfox tab hygiene

## When to use
Any time you open a page, click through a site, or 'go back' in Waterfox.

## Rules
1. **Reuse one working tab.** The user explicitly asked not to keep opening new tabs that the assistant then switches to. Pick a single scratch tab and navigate it with `waterfox_open` against that tab id; do not create a new tab per page.
2. **Never guess a tab id.** Call `waterfox_tabs` first to list real ids, pinned state, and URLs. A guessed id returns `Error: Invalid tab ID` (e.g. tab 27 did not exist).
3. **Respect PINNED tabs** — they belong to the user (whiteboard, mail, VPN console). Never navigate or close them.
4. **After any navigation, read the returned URL/Title** to confirm you landed where you meant. If it's wrong, go back in the same tab rather than opening a fresh one.

## Pitfalls proven this session
- Opening `about:blank` still created a new tab (#45) and broke the 'stay put' promise — prefer navigating an existing tab over creating blank ones.
- Tab ids drift upward as tabs are created; re-list before assuming an id is still valid.
