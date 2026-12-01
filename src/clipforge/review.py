"""Owner review of a `Completed -` folder (Phase 11): approve / reject clips and swap hook variants.

`clipforge review <folder>` serves a local page (127.0.0.1 only). Decisions are saved to
`<folder>/review.json`. Applying them:
- rejected clips are moved to `<folder>/_rejected/` (never deleted) and the rest renumbered, so clip N,
  caption N (.md and .txt) and cover N still match (OUTPUT_SPEC); manifest.json and schedule.csv follow,
  and the kept clips take the first posting slots;
- a different hook variant needs a re-render (the hook text is burned in): the choice is written to
  `work/<job>/review_overrides.json`, which the hook stage honours, and the command to run is returned.
"""

from __future__ import annotations

import html
import json
import re
import secrets
import shutil
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

KINDS = (("clips", "clip", "mp4"), ("covers", "cover", "jpg"), ("captions", "caption", "md"),
         ("captions", "caption", "txt"))


def _manifest(root: Path) -> dict:
    return json.loads((root / "manifest.json").read_text())


def items(root: Path) -> list[dict]:
    m = _manifest(root)
    saved = _decisions(root)
    out = []
    for c in m["clips"]:
        n = c["n"]
        txt = root / "captions" / f"caption_{n:02d}.txt"
        out.append({"n": n, "title": c["title"], "score": round(c["score"]), "duration_s": c["duration_s"],
                    "video": f"clips/clip_{n:02d}.mp4", "cover": f"covers/cover_{n:02d}.jpg",
                    "caption": txt.read_text() if txt.exists() else "", "post_at": c.get("post_at", ""),
                    "variants": c["hook"].get("variants", []), "hook": c["hook"].get("text", ""),
                    "decision": saved.get(str(n), {})})
    return out


def _decisions(root: Path) -> dict:
    p = root / "review.json"
    return json.loads(p.read_text()) if p.exists() else {}


def _work_clip(m: dict, row: dict, work_root: Path) -> tuple[Path, int] | None:
    """The job's work dir and the clip number there (matched by source start; packaging renumbers)."""
    work = work_root / m["run"]["job_id"]
    clips = work / "hook" / "clips.json"
    if not clips.exists():
        return None
    for c in json.loads(clips.read_text()):
        if abs(c["start"] - row["source_start"]) < 1e-3:
            return work, c["n"]
    return None


def apply(root: Path, decisions: dict, *, work_root: Path) -> dict:
    root = Path(root)
    m = _manifest(root)
    rows = m["clips"]
    old_numbers = {r["n"]: r for r in rows}
    rejected = [r for r in rows if decisions.get(str(r["n"]), {}).get("status") == "rejected"]
    kept = [r for r in rows if r not in rejected]

    # hook swaps -> overrides for the hook stage (re-render needed)
    rerender = ""
    swaps: dict[Path, dict] = {}
    for r in kept:
        v = decisions.get(str(r["n"]), {}).get("variant")
        if v is None:
            continue
        current = next((i for i, x in enumerate(r["hook"].get("variants", [])) if x.get("winner")), None)
        if v == current:
            continue
        hit = _work_clip(m, r, Path(work_root))
        if hit:
            swaps.setdefault(hit[0], {})[f"clip_{hit[1]:02d}"] = int(v)
    for work, ov in swaps.items():
        path = work / "review_overrides.json"
        old = json.loads(path.read_text()) if path.exists() else {}
        path.write_text(json.dumps(old | ov, indent=1))
        rerender = f'uv run clipforge run "{m["source"]["path"]}" --force hook'

    # move rejected clips aside, then renumber what is left (two passes: no name clashes)
    if rejected:
        aside = root / "_rejected"
        aside.mkdir(exist_ok=True)
        for r in rejected:
            for sub, stem, ext in KINDS:
                f = root / sub / f"{stem}_{r['n']:02d}.{ext}"
                if f.exists():
                    shutil.move(str(f), _unique(aside / f"{f.stem}_{int(r['source_start'])}s{f.suffix}"))
            m["rejected"].append({"start": r["source_start"], "end": r["source_end"], "title": r["title"],
                                  "reason": "review: rejected by owner"})
        slots = _slots(root)
        for r in kept:
            for sub, stem, ext in KINDS:
                f = root / sub / f"{stem}_{r['n']:02d}.{ext}"
                if f.exists():
                    f.rename(f.with_name(f"_tmp_{f.name}"))
        for new, r in enumerate(kept, 1):
            for sub, stem, ext in KINDS:
                f = root / sub / f"_tmp_{stem}_{r['n']:02d}.{ext}"
                if f.exists():
                    dst = root / sub / f"{stem}_{new:02d}.{ext}"
                    f.rename(dst)
                    if ext == "md":
                        dst.write_text(re.sub(r"^# Clip \d+", f"# Clip {new:02d}", dst.read_text()))
            r["n"], r["file"] = new, f"clips/clip_{new:02d}.mp4"
        if slots:
            lines = ["clip,date,time"] + [f"{i},{d},{t}" for i, (d, t) in enumerate(slots[:len(kept)], 1)]
            (root / "schedule.csv").write_text("\n".join(lines) + "\n")
            for r, (d, t) in zip(kept, slots):
                if r.get("post_at"):
                    r["post_at"] = f"{d}T{t}{r['post_at'][19:]}"
        m["clips"] = kept
        (root / "manifest.json").write_text(json.dumps(m, indent=1, ensure_ascii=False))
        with (root / "report.md").open("a") as fh:
            fh.write("\n## Review\n\n" + "".join(f"- rejected by owner: {r['title']}\n" for r in rejected))
    # saved under the NEW numbers: after a reject, the clip that takes number N must not inherit N's choice
    saved = {}
    for r in kept:
        d = {"status": "approved"}
        old_n = next((k for k, v in old_numbers.items() if v is r), None)
        if old_n is not None and decisions.get(str(old_n), {}).get("variant") is not None:
            d["variant"] = decisions[str(old_n)]["variant"]
        saved[str(r["n"])] = d
    (root / "review.json").write_text(json.dumps(saved, indent=1))
    return {"kept": len(kept), "rejected": len(rejected), "rerender": rerender}


def _unique(path: Path) -> Path:
    k = 2
    out = path
    while out.exists():
        out, k = path.with_name(f"{path.stem}_{k}{path.suffix}"), k + 1
    return out


def _slots(root: Path) -> list[tuple[str, str]]:
    p = root / "schedule.csv"
    if not p.exists():
        return []
    return [tuple(line.split(",")[1:3]) for line in p.read_text().splitlines()[1:] if line.strip()]


def page(root: Path, token: str = "") -> str:
    cards = []
    for it in items(root):
        n, d = it["n"], it["decision"]
        status = d.get("status", "approved")
        variants = "".join(
            f'<label><input type="radio" name="v{n}" value="{i}" '
            f'{"checked" if d.get("variant", -1) == i or (d.get("variant") is None and v.get("winner")) else ""}>'
            f' {html.escape(v.get("type", ""))}: {html.escape(v.get("text", ""))}</label><br>'
            for i, v in enumerate(it["variants"]))
        cards.append(f"""
<section class="card" data-n="{n}">
  <video src="{it['video']}" poster="{it['cover']}" controls preload="none"></video>
  <div class="meta">
    <h2>{n:02d} · {html.escape(it['title'])}</h2>
    <p class="sub">Score {it['score']} · {it['duration_s']:.0f} s · posts {html.escape(it['post_at'][:16].replace('T', ' '))}</p>
    <pre>{html.escape(it['caption'])}</pre>
    <fieldset><legend>Hook</legend>{variants or html.escape(it['hook']) or 'none'}</fieldset>
    <label><input type="radio" name="s{n}" value="approved" {"checked" if status == "approved" else ""}> Approve</label>
    <label><input type="radio" name="s{n}" value="rejected" {"checked" if status == "rejected" else ""}> Reject</label>
  </div>
</section>""")
    return f"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Clip review</title><style>
:root{{--bg:#f6f6f4;--fg:#1d1d1b;--card:#fff;--muted:#6b6b66;--accent:#1f6feb}}
@media (prefers-color-scheme:dark){{:root{{--bg:#151514;--fg:#ececea;--card:#20201e;--muted:#9a9a94;--accent:#5b9cff}}}}
body{{margin:0;padding:16px;background:var(--bg);color:var(--fg);font:15px/1.45 system-ui,sans-serif}}
h1{{font-size:20px;margin:0 0 12px}} .card{{display:flex;gap:16px;background:var(--card);border-radius:10px;padding:12px;margin:0 0 14px;flex-wrap:wrap}}
video{{width:240px;max-width:100%;aspect-ratio:9/16;background:#000;border-radius:6px}} .meta{{flex:1;min-width:260px}}
h2{{font-size:17px;margin:0}} .sub{{color:var(--muted);margin:4px 0 8px}} pre{{white-space:pre-wrap;font:inherit;background:var(--bg);padding:8px;border-radius:6px}}
fieldset{{border:1px solid var(--muted);border-radius:6px;margin:8px 0}} button{{background:var(--accent);color:#fff;border:0;border-radius:6px;padding:10px 18px;font:inherit;cursor:pointer}}
#out{{margin-left:12px;color:var(--muted)}}
</style></head><body>
<h1>{html.escape(root.name)}</h1>
{''.join(cards)}
<button id="apply">Apply decisions</button><span id="out"></span>
<script>
document.getElementById('apply').onclick = async () => {{
  const d = {{}};
  document.querySelectorAll('.card').forEach(c => {{
    const n = c.dataset.n, s = c.querySelector(`input[name=s${{n}}]:checked`), v = c.querySelector(`input[name=v${{n}}]:checked`);
    d[n] = {{status: s ? s.value : 'approved'}};
    if (v) d[n].variant = Number(v.value);
  }});
  const r = await fetch('/apply', {{method: 'POST', headers: {{'Content-Type': 'application/json', 'X-Review-Token': '{token}'}}, body: JSON.stringify(d)}});
  const j = await r.json();
  document.getElementById('out').textContent = j.error ? 'Error: ' + j.error :
    `Kept ${{j.kept}}, rejected ${{j.rejected}}.` + (j.rerender ? ' Hook changed: run ' + j.rerender : '');
  if (!j.error && j.rejected) setTimeout(() => location.reload(), 1500);
}};
</script></body></html>"""


def allowed(headers, port: int, token: str, *, post: bool) -> bool:
    """Local review only: Host must be this server (blocks DNS rebinding); a POST must come from this page
    (same Origin, JSON body, the per-session token), so another website cannot apply decisions (CSRF)."""
    hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
    if headers.get("Host", "") not in hosts:
        return False
    if not post:
        return True
    origin = headers.get("Origin")
    return ((origin is None or origin in {f"http://{h}" for h in hosts})
            and headers.get("Content-Type", "").split(";")[0].strip() == "application/json"
            and secrets.compare_digest(headers.get("X-Review-Token", ""), token))


def serve(root: Path, *, work_root: Path, port: int = 8770) -> ThreadingHTTPServer:
    root = Path(root).resolve()
    token = secrets.token_urlsafe(32)

    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *a, **kw):
            super().__init__(*a, directory=str(root), **kw)

        def log_message(self, *a):  # quiet
            pass

        def do_GET(self):
            if not allowed(self.headers, port, token, post=False):
                self.send_error(403)
                return
            if self.path in ("/", "/index.html"):
                body = page(root, token).encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            super().do_GET()

        def do_POST(self):
            if self.path != "/apply":
                self.send_error(404)
                return
            if not allowed(self.headers, port, token, post=True):
                self.send_error(403)
                return
            try:
                decisions = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                res = apply(root, decisions, work_root=work_root)
            except Exception as exc:  # report to the page, keep serving
                res = {"error": f"{type(exc).__name__}: {exc}"}
            body = json.dumps(res).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)
