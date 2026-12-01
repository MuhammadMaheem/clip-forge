import json

from clipforge.chat import normalize_youtube, summarize, write_jsonl


def yt_line(offset_ms, renderer, runs=None, **extra):
    body = dict(extra)
    if runs is not None:
        body["message"] = {"runs": runs}
    return json.dumps({"replayChatItemAction": {
        "videoOffsetTimeMsec": str(offset_ms),
        "actions": [{"addChatItemAction": {"item": {renderer: body}}}],
    }})


def test_normalize_youtube_kinds_and_emoji():
    lines = [
        yt_line(1500, "liveChatTextMessageRenderer", [{"text": "SPEED "}, {"emoji": {"emojiId": "😂", "shortcuts": [":joy:"]}}]),
        yt_line(2000, "liveChatTextMessageRenderer", [{"emoji": {"emojiId": "UC/x", "isCustomEmoji": True, "shortcuts": [":_speedLaugh:"]}}]),
        yt_line(3000, "liveChatPaidMessageRenderer", [{"text": "W stream"}]),
        yt_line(4000, "liveChatMembershipItemRenderer", headerSubtext={"runs": [{"text": "Welcome!"}]}),
        yt_line(-5000, "liveChatTextMessageRenderer", [{"text": "before start"}]),
        yt_line(5000, "liveChatViewerEngagementMessageRenderer", [{"text": "system msg"}]),
        "not json",
        json.dumps({"somethingElse": {}}),
    ]
    recs = list(normalize_youtube(lines))
    assert recs == [
        {"t": 1.5, "text": "SPEED 😂", "kind": "text"},
        {"t": 2.0, "text": ":_speedLaugh:", "kind": "text"},
        {"t": 3.0, "text": "W stream", "kind": "paid"},
        {"t": 4.0, "text": "Welcome!", "kind": "member"},
    ]


def test_write_and_summarize(tmp_path):
    recs = [{"t": t, "text": "W", "kind": "text"} for t in [5, 61, 62, 63, 130]]
    dst = tmp_path / "chat.jsonl"
    assert write_jsonl(recs, dst) == 5
    s = summarize(dst)
    assert s["messages"] == 5
    assert s["busiest_minutes"][0] == {"minute": 1, "messages": 3}
