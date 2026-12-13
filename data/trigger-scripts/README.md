# Kitsune Trigger Scripts

Drop `.sh` or `.py` scripts here and add a **script** trigger pointing to the filename.
Kitsune runs the script with `$TRIGGER_NAME`, `$TRIGGER_CURSOR`, `$TRIGGER_LAST_STATE`,
and `$TRIGGER_SETTINGS` in its environment, and parses the **last non-empty stdout line** as JSON:

```json
{"fire": true, "text": "What happened", "cursor": "optional-state", "event": false}
```

- `fire`: boolean (`true` = trigger fired)
- `text`: short summary posted as a card or handed to Kitsune if action=`wake`
- `cursor` (optional): persisted and passed back as `$TRIGGER_CURSOR` on the next run
- `event` (optional): if `true`, fires every time; if `false`, edge-triggered (fires once until `ok` again)
