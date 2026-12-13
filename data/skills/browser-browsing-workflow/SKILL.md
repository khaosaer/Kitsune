---
name: browser-browsing-workflow
description: "Use when asked to browse, scroll, or click through a site in the user's Waterfox browser. Follow the open → read viewport text → scroll → click loop and report results with tab id/URL."
---

# Interactive browsing in Waterfox

## Workflow
1. `waterfox_open <url>` — returns the new tab id, URL, title, scroll position (y / max, % of page height) and a screenshot.
2. Read the **"Visible viewport text"** block in the tool result to decide what's on screen; don't infer from the title alone.
3. `waterfox_scroll` with a delta to move down/up; note the reported `y=...px / max=...px (NN%)` to know how much page is left.
4. `waterfox_click` on the element you want; the result echoes the resulting URL/title/scroll position — use it to confirm the click actually navigated somewhere.

## Rules & pitfalls
- Always report back the tab id, final URL and what was opened, so the user can find the tab.
- Check the scroll percentage before concluding a page has been fully reviewed.
- `waterfox_click` performs a DOM click (mouse untouched) — it works even if the element is only in the DOM, but verify via the returned title/URL that navigation happened.
- If any call returns the bridge-not-connected error, switch to the waterfox-bridge-troubleshooting skill.

## Content boundaries
For adult or otherwise sensitive sites, keep activity limited and descriptions non-graphic; ask before opening further material.
