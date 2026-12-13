---
name: cloudflare-blocked-fallback-fetch
description: "Use when a headless browser_open returns a Cloudflare 'Just a moment...' challenge instead of page content. Stop retrying the browser and switch to web_fetch for the same URL."
---

# When the headless browser hits a Cloudflare wall

## Trigger
`browser_open` (or any browser tool) returns:
- Title: `Just a moment...`
- Viewport text mentioning "We need to review the security of your browser and network" / "Security checks are being performed by Cloudflare"
- A `Request ID:` line, and page height pinned at ~900px with 0% scroll

That is an interstitial, not the page. The real content never loaded.

## Rules
1. **Do not retry the browser.** Re-opening the same URL just mints a new Request ID and returns the same challenge. Retrying with a longer settle time does not help either — headless browsers are fingerprinted, so waiting is not the fix.
2. **Switch to `web_fetch` on the same URL immediately.** It uses a different fetch path that usually clears Cloudflare for wikis/docs sites.
3. If the fetch succeeds (HTTP 200 with real body text), continue all remaining research via `web_fetch`. Batch multiple URLs in parallel rather than serially.
4. Tell the user which tool actually delivered the content, and flag anything you fell back to general knowledge for instead of a verified source.

## Pitfalls seen
- Burning 3 browser_open calls on one challenge before switching tools wastes turns and draws more attention from the WAF.
- `search_knowledge` returning "No matching knowledge chunks found" is unrelated to the block — don't treat it as a signal about the site.
- 404s during wiki crawling are usually wrong page titles, not a block. Probe the index/nav page for real titles (e.g. Fandom used `Canto_I`, not `Canto_I:_Selvaggio_Oscura`), and note that a 404 body still returns the site chrome — check the HTTP status, not just whether text came back.
- If one wiki mirror 404s or is thin, try the other mirror (wiki.gg vs fandom) rather than assuming the content doesn't exist.
