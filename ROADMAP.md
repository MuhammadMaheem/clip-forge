# Roadmap

## Shipped: gameplay montage (`--montage`)

Give Clip Forge a shooter VOD or gameplay clips (Call of Duty / Modern Warfare style, no commentary needed)
and get back **one** vertical video of the strongest moments, with one crop, one colour balance and one
loudness, so it feels like a single player in a single match. See [`CLIP_FACTORY.md`](CLIP_FACTORY.md) §3b.

Still to do for gameplay:

- Kill-feed / medal text reading (OCR) as a signal; today HUD events are a generic "pop" detector
- A crop that follows the action instead of one static crosshair column (`gameplay.focus_x` moves it by hand)
- Music bed and beat-synced transitions
- Multi-source rendering straight from the original files (today several inputs are merged into one master first)

## Later

- Auto-post through a publishing API / MCP
- Analytics feedback to retune the Virality Score weights
- A/B hook testing
- Animated (Remotion) caption styles
- Multi-language subtitles
- Voice separation so crosstalk words are subtitled
- Twitch VOD chat verification on a real VOD
