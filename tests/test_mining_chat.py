"""Chat spikes pinpointed per window (2026-11-28: the per-window peak read 1.00 everywhere on a chatty VOD)."""
import json

import numpy as np

from clipforge.mining import signals


def _chat(tmp_path, per_second):
    f = tmp_path / "chat.jsonl"
    with f.open("w") as fh:
        for t, n in enumerate(per_second):
            for _ in range(n):
                fh.write(json.dumps({"t": t + 0.5, "text": "W", "kind": "text"}) + "\n")
    return f


def test_chat_spikes_point_at_the_seconds_chat_exploded(tmp_path):
    base = [10] * 600
    for t in range(118, 124):
        base[t] = 60                      # big spike around 2:00
    for t in range(398, 402):
        base[t] = 35                      # smaller one around 6:40
    base[300] = 14                        # noise, not a spike
    rate = signals.chat_rate(_chat(tmp_path, base), 600)
    spikes = signals.chat_spikes(rate, 0, 600)
    assert [round(t / 10) * 10 for t, _ in spikes] == [120, 400]   # biggest first, seconds from video start
    assert spikes[0][1] > spikes[1][1] >= 1.5                       # x usual chat (noise at 1.4x is not listed)
    assert signals.chat_spikes(rate, 200, 350) == []                 # quiet window: nothing to report


def test_spikes_line_only_when_chat_exists():
    assert signals.spikes_text([]) == ""
    text = signals.spikes_text([(1745.2, 3.24), (1802.0, 2.1)])
    assert "[1745]" in text and "3.2x" in text and "after" in text
