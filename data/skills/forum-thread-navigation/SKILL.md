---
name: forum-thread-navigation
description: "Use when looking up a specific thread/game on forum software (XenForo-style, e.g. f95zone). Click links from a listing page instead of constructing URLs."
---

# Finding a thread on a forum

## Rule: click, don't construct URLs
Forum thread slugs include version/bracket fragments and numeric ids that cannot be guessed. Guessing produced repeated failures:
- `https://f95zone.to/threads/` → "The requested thread could not be found"
- `https://f95zone.to/threads/?prefix=traces-of-summer` → same error

Instead: open the listing page (e.g. `/trending/`, search results), then click the `<a>` whose text matches the item. That resolved immediately and returned the real slug + numeric id.

## Also
- Site search form clicks may not submit (`waterfox_click` on a `<form>` did nothing). Prefer navigating to a known listing URL or clicking result links over driving forms.
- After landing, confirm via the returned Title — it carries prefix/category info (e.g. "VN - Others - Completed - ...").
