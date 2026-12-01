import os
import time

from clipforge.sources import Ledger, expand_sources, read_link_list, scan_inbox


def test_read_link_list(tmp_path):
    f = tmp_path / "links.txt"
    f.write_text("# my streams\nhttps://youtu.be/abcdefghijk\n\n  /videos/a.mp4  \n")
    assert read_link_list(f) == ["https://youtu.be/abcdefghijk", "/videos/a.mp4"]


def test_windows_url_shortcut(tmp_path):
    f = tmp_path / "stream.url"
    f.write_text("[InternetShortcut]\nURL=https://youtu.be/abcdefghijk\n")
    assert read_link_list(f) == ["https://youtu.be/abcdefghijk"]


def test_expand_sources_dedupes(tmp_path):
    f = tmp_path / "links.txt"
    f.write_text("https://a.example/1\nhttps://a.example/2\n")
    assert expand_sources(["https://a.example/1", str(f), "x.mp4"]) == [
        "https://a.example/1", "https://a.example/2", "x.mp4"]


def _age(p, seconds):
    t = time.time() - seconds
    os.utime(p, (t, t))


def test_scan_inbox_settle_ledger_and_retry(tmp_path):
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    old = inbox / "old.mp4"
    old.write_bytes(b"x")
    _age(old, 60)
    fresh = inbox / "copying.mp4"
    fresh.write_bytes(b"x")             # just modified -> still being copied
    links = inbox / "links.txt"
    links.write_text("https://youtu.be/abcdefghijk\n")
    _age(links, 60)
    (inbox / "notes.md").write_text("ignored")
    _age(inbox / "notes.md", 60)

    ledger = Ledger(inbox)
    items = scan_inbox(inbox, ledger, settle_seconds=10)
    assert [i.origin for i in items] == ["links.txt", "old.mp4"]

    ledger.mark(items[0].key, "failed", error="boom")
    ledger.mark(items[1].key, "done", job="j")
    reloaded = Ledger(inbox)
    assert scan_inbox(inbox, reloaded, settle_seconds=10) == []
    retry = scan_inbox(inbox, reloaded, settle_seconds=10, retry_failed=True)
    assert [i.source for i in retry] == ["https://youtu.be/abcdefghijk"]


# --- folders (D-21 factory input) ---------------------------------------------------------------

def test_directory_expands_to_videos_only(tmp_path):
    for name in ("b.mp4", "a.mkv", "notes.txt", "cover.jpg", ".hidden.mp4"):
        (tmp_path / name).write_bytes(b"x")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "deep.mp4").write_bytes(b"x")
    assert expand_sources([str(tmp_path)]) == [str(tmp_path / "a.mkv"), str(tmp_path / "b.mp4")]


def test_empty_directory_expands_to_nothing(tmp_path):
    assert expand_sources([str(tmp_path)]) == []


def test_single_file_path_unchanged(tmp_path):
    f = tmp_path / "v.mp4"
    f.write_bytes(b"x")
    assert expand_sources([str(f)]) == [str(f)]
