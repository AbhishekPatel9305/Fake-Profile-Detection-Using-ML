# Fake Profile Detector — Chrome Extension (Manifest V3)

1-click fake profile risk detection directly on **Instagram, X (Twitter), Bluesky, Mastodon, and TikTok** profile pages — **no typing, no paid APIs, no server required.**

Runs the exported 250-tree **Universal 3-count Random Forest** (`model.json`) **100% locally inside your browser**.

## Install in Chrome / Edge / Brave (30 seconds)

1. Open `chrome://extensions` (or `edge://extensions`).
2. Turn ON **Developer mode** (top-right toggle).
3. Click **Load unpacked** and select this `extension/` folder.
4. Open any profile page (Instagram, X, Bluesky, Mastodon, TikTok) and click the blue **Fake Profile Detector** shield icon!

## Privacy & permissions

- Uses only `activeTab` and `scripting` — it runs **only when you click the extension icon** (never in the background, never on unrelated sites).
- Zero network requests, zero cookies read, zero login bypasses, zero telemetry.

## Regenerate the embedded model

After retraining with `python -m src.train`, refresh `extension/model.json`:

```bash
python -m src.export_extension_model
```
