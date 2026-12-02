"""`clipforge` command line."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Literal

import typer
from rich.console import Console
from rich.table import Table

from clipforge import stages  # noqa: F401  (registers stages)
from clipforge.brief import resolve_brief, save_profile
from clipforge.config import Config, load_config
from clipforge.download import DownloadError
from clipforge.job import Job, is_url
from clipforge.queue import QueueRow, read_queue, write_queue
from clipforge.runner import REGISTRY, STAGE_ORDER, StageNotImplemented, job_status, run_job
from clipforge.sources import Ledger, expand_sources, scan_inbox

EXIT_NEEDS_AGENT = 3  # every job is done or waiting for the agent to answer task files (D-21)

app = typer.Typer(no_args_is_help=True, add_completion=False)
console = Console()

ConfigOpt = Annotated[Path | None, typer.Option("--config", "-c", help="config YAML (default ./config.yaml)")]
UntilOpt = Annotated[str | None, typer.Option(help="stop after this stage")]


@dataclass
class Outcome:
    source: str
    state: Literal["done", "waiting", "failed"]
    detail: str  # job id, or the error message when failed
    job: str = ""
    stage: str | None = None
    tasks: list[str] = field(default_factory=list)
    pending: int = 0

    @property
    def ok(self) -> bool:
        return self.state == "done"


def completed_folder(results) -> str | None:
    """The `Completed - <name>/` folder when this run reached the package stage."""
    return next((r.artifacts.get("folder") for r in results if r.stage == "package" and r.artifacts.get("folder")),
                None)


def process(src: str, cfg: Config, *, until: str | None, force: tuple[str, ...] = ()) -> Outcome:
    """Run one source. A stage that needs the agent ends the run as state "waiting", not a failure."""
    try:
        job = Job.from_source(src, cfg)
        console.print(f"[bold]{job.id}[/]  {src}")
        results = run_job(job, until=until, force=force)
        for r in results:
            console.print(f"  {r.stage:<10} {r.status:<8} {r.seconds:>8.1f}s")
        if folder := completed_folder(results):
            console.print(f"[green]Completed:[/] {folder}", soft_wrap=True)
        last = results[-1] if results else None
        if last is not None and last.status == "waiting":
            return Outcome(src, "waiting", job.id, job.id, last.stage, last.artifacts.get("tasks", []),
                           last.artifacts.get("pending", 0))
        return Outcome(src, "done", job.id, job.id)
    except (FileNotFoundError, StageNotImplemented, NotImplementedError, ValueError, DownloadError) as exc:
        console.print(f"[red]error[/] {src}: {exc}")
        return Outcome(src, "failed", str(exc))
    except Exception as exc:  # stage crashed; work dir keeps finished stages for resume
        console.print(f"[red]failed[/] {src}: {type(exc).__name__}: {exc}")
        return Outcome(src, "failed", f"{type(exc).__name__}: {exc}")


def _row(o: Outcome) -> QueueRow:
    return QueueRow(job=o.job or o.source, source=o.source, state=o.state, stage=o.stage, tasks=o.tasks,
                    pending=o.pending, error=o.detail if o.state == "failed" else None)


@app.command()
def run(
    sources: Annotated[list[str], typer.Argument(help="video files, a folder of videos, URLs, or .txt files listing them")],
    until: UntilOpt = None,
    force: Annotated[list[str], typer.Option(help="re-run this stage (and everything after it)")] = [],
    brief_path: Annotated[Path | None, typer.Option("--brief", help="brief YAML (mode, platforms, ...)")] = None,
    profile: Annotated[str | None, typer.Option(help="saved brief in profiles/<name>.yaml")] = None,
    save_profile_as: Annotated[str | None, typer.Option("--save-profile", help="save the brief as a profile")] = None,
    device: Annotated[str | None, typer.Option(help="auto (a working GPU, else CPU) | cpu | gpu; default from config")] = None,
    montage: Annotated[bool, typer.Option("--montage", help="gameplay montage: best moments of game footage, merged into one video with one look")] = False,
    name: Annotated[str | None, typer.Option(help="montage: name of the merged video (default: the folder name)")] = None,
    config: ConfigOpt = None,
) -> None:
    """Run the pipeline (resumes where it left off). Exit code 3 = waiting for the agent's answers."""
    cfg = load_config(config)
    local = [Path(s).expanduser() for s in sources if not is_url(s)]
    folder = next((p for p in local if p.is_dir()), None) or next((p.parent for p in local if p.is_file()), None)
    try:
        brief = resolve_brief(brief_path=brief_path, profile=profile, folder=folder, profiles_dir=cfg.paths.profiles)
        if save_profile_as:
            if brief is None:
                raise ValueError("--save-profile needs a brief (--brief, --profile or <folder>/brief.yaml)")
            console.print(f"saved profile {save_profile(save_profile_as, brief, cfg.paths.profiles)}")
    except (FileNotFoundError, ValueError) as exc:
        console.print(f"[red]brief error[/] {exc}")
        raise typer.Exit(1)
    if brief is not None:
        cfg = cfg.model_copy(update={"brief": brief})
    if device is not None:
        if device not in ("auto", "cpu", "gpu"):
            console.print("[red]--device must be auto, cpu or gpu[/]")
            raise typer.Exit(1)
        cfg = cfg.model_copy(update={"hardware": cfg.hardware.model_copy(update={"device": device})})
    montage = montage or bool(brief is not None and brief.montage)
    if montage:  # gameplay montage mode (no ASR, hotspot mining, one crosshair crop, one look)
        cfg = cfg.model_copy(update={"gameplay": cfg.gameplay.model_copy(update={"enabled": True})})
    elif cfg.llm.provider == "agent":
        console.print("[yellow]no brief found[/] (mode and platforms unknown): running without campaign rules. "
                      "Add <folder>/brief.yaml, --brief or --profile.", soft_wrap=True)

    srcs = expand_sources(sources)
    if not srcs:
        console.print("[red]no videos found[/] in the given sources")
        raise typer.Exit(1)
    if montage and len(srcs) > 1:  # several clips -> one master timeline (same canvas, fps, audio format)
        from clipforge import merge
        label = name or (folder.name if folder is not None else "montage")
        console.print(f"merging {len(srcs)} inputs into one master ({label})...")
        try:
            srcs = [str(merge.build_master(srcs, cfg, label))]
        except (merge.MergeError, DownloadError, FileNotFoundError) as exc:
            console.print(f"[red]merge error[/] {exc}")
            raise typer.Exit(1)
    root, pid = cfg.paths.work_root, os.getpid()
    rows = [QueueRow(job=Path(s).stem if not is_url(s) else s, source=s, state="running") for s in srcs]
    write_queue(root, rows, run_state="running", pid=pid)  # lets a detached run be polled
    outcomes = []
    for i, s in enumerate(srcs):
        outcomes.append(process(s, cfg, until=until, force=tuple(force)))
        rows[i] = _row(outcomes[-1])
        write_queue(root, rows, run_state="running", pid=pid)
    write_queue(root, rows)
    waiting = [o for o in outcomes if o.state == "waiting"]
    if waiting:
        n = sum(len(o.tasks) for o in waiting)
        console.print(f"NEEDS_AGENT: {n} task files waiting (see {cfg.paths.work_root / '_queue.json'})",
                      soft_wrap=True)
    if any(o.state == "failed" for o in outcomes):
        raise typer.Exit(1)
    raise typer.Exit(EXIT_NEEDS_AGENT if waiting else 0)


@app.command()
def watch(
    once: Annotated[bool, typer.Option(help="scan the inbox once and exit")] = False,
    interval: Annotated[int, typer.Option(help="seconds between scans")] = 30,
    retry_failed: Annotated[bool, typer.Option(help="retry items that failed before")] = False,
    until: UntilOpt = None,
    config: ConfigOpt = None,
) -> None:
    """Watch the inbox folder: drop videos or .txt files of links into it."""
    cfg = load_config(config)
    inbox = cfg.paths.inbox
    inbox.mkdir(parents=True, exist_ok=True)
    console.print(f"watching [bold]{inbox.resolve()}[/] (Ctrl+C to stop)" if not once else f"scanning {inbox}")
    try:
        while True:
            ledger = Ledger(inbox)
            for item in scan_inbox(inbox, ledger, settle_seconds=cfg.ingest.inbox_settle_seconds,
                                   retry_failed=retry_failed):
                out = process(item.source, cfg, until=until)
                ledger.mark(item.key, out.state, source=item.source,
                            **({"error": out.detail[:500]} if out.state == "failed" else {"job": out.detail}))
            if once:
                return
            time.sleep(interval)
    except KeyboardInterrupt:
        console.print("stopped")


@app.command()
def status(source: str, config: ConfigOpt = None) -> None:
    """Show which stages are done for a source."""
    job = Job.from_source(source, load_config(config))
    table = Table(title=job.id)
    table.add_column("stage")
    table.add_column("state")
    for name, state in job_status(job):
        style = {"done": "green", "pending": "yellow"}.get(state, "dim")
        table.add_row(name, f"[{style}]{state}[/]")
    console.print(table)


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


@app.command()
def queue(config: ConfigOpt = None) -> None:
    """Show what the last run left: done, waiting for the agent, or failed."""
    data = read_queue(load_config(config).paths.work_root)
    if data is None:
        console.print("no queue yet (run `clipforge run` first)")
        return
    run = data.get("run", {})
    state = run.get("state", "finished")
    if state == "running" and run.get("pid") and not _alive(run["pid"]):
        state = "crashed (process gone, results may be partial)"
    table = Table(title=f"queue: run {state} (updated {data['updated']})")
    for col in ("job", "state", "stage", "pending tasks"):
        table.add_column(col)
    for r in data["rows"]:
        style = {"done": "green", "waiting": "yellow", "failed": "red", "running": "cyan"}[r["state"]]
        table.add_row(r["job"], f"[{style}]{r['state']}[/]", r["stage"] or "", str(r["pending"] or ""))
    console.print(table)


@app.command("hardware")
def hardware_cmd(config: ConfigOpt = None) -> None:
    """Show which CPU / GPU Clip Forge will use here (a GPU is used only after a real test)."""
    from clipforge import hardware as hw
    cfg = load_config(config)
    r = hw.report(cfg.hardware.device, cfg.asr.local_compute_type, cfg.render.facecam_ai_tool)
    table = Table(title=f"hardware ({r.system}, {r.cpu_threads} CPU threads, device={cfg.hardware.device})")
    table.add_column("what")
    table.add_column("state")
    for name, ok in r.encoders:
        table.add_row(f"video encoder {name}", "[green]works[/]" if ok else "[yellow]listed, but fails a test encode[/]")
    if not r.encoders:
        table.add_row("GPU video encoders", "none found in this ffmpeg")
    table.add_row("render uses", f"[bold]{r.selected.name}[/] ({'GPU' if r.selected.is_gpu else 'CPU'})")
    table.add_row("local transcription uses", f"{r.whisper[0]} ({r.whisper[1]})")
    table.add_row("facecam AI upscaler (Vulkan)", "installed" if r.upscaler else "not installed (CPU sharpening is used)")
    console.print(table)


@app.command("stages")
def list_stages() -> None:
    """List pipeline stages and whether they are implemented."""
    for name in STAGE_ORDER:
        mark = "✓" if name in REGISTRY.stages else "·"
        console.print(f" {mark} {name}")


@app.command()
def review(
    folder: Annotated[Path, typer.Argument(help="a 'Completed - <name>' folder")],
    port: Annotated[int, typer.Option(help="local port")] = 8770,
    config: ConfigOpt = None,
) -> None:
    """Review a Completed folder in the browser: approve / reject clips, swap hook variants (Phase 11)."""
    from clipforge import review as rv
    cfg = load_config(config)
    if not (folder / "manifest.json").exists():
        console.print(f"[red]not a Completed folder[/] (no manifest.json): {folder}")
        raise typer.Exit(1)
    server = rv.serve(folder, work_root=cfg.paths.work_root, port=port)
    console.print(f"Review at [bold]http://127.0.0.1:{port}/[/]  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.shutdown()


@app.command("agent-prompt")
def agent_prompt(
    full: Annotated[bool, typer.Option("--full", help="include the whole CLIP_FACTORY.md playbook")] = False,
) -> None:
    """Print instructions that turn any AI agent (custom agent, other CLI) into the Clip Forge operator."""
    repo = Path(__file__).resolve().parents[2]
    tmpl = (repo / "adapters" / "clip" / "SKILL.md.tmpl").read_text()
    body = tmpl.split("---", 2)[2].strip()  # drop the skill front matter
    text = body.replace("__CLIPFORGE_REPO__", str(repo)).replace("__INVOKE__", "clip")
    if full:
        text += "\n\n---\n\n" + (repo / "CLIP_FACTORY.md").read_text()
    typer.echo(text)
