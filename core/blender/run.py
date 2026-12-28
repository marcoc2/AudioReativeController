"""Jobs in Blender: one process a job, or a worker that stays up and takes them one by one.

Blender here takes ~3 minutes to start, and as long again to open a file (it asks every
drive for its name, and drive H: does not answer in time), so a render goes to a worker by
default: a Blender started once, in the background, that takes jobs from
``render_output/blender/.worker-live``, keeps the scene open between them (opening it again only
when the .blend changed on disk) and stops by itself after half an hour with nothing to do.
The first job starts it and waits; the next ones on the same scene begin at once.
``worker=False`` runs a job in a Blender of its own instead.

What a job is: tools/blender/arc_bridge.py.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
import uuid
from pathlib import Path
from typing import Callable, List, Optional

ROOT = Path(__file__).resolve().parents[2]
BRIDGE = ROOT / "tools" / "blender" / "arc_bridge.py"
WORKERS = ROOT / "render_output" / "blender"


WORKER = WORKERS / ".worker-live"   # a worker runs each job with the bridge as it is on disk then
KNOWN = ("F:/Blender/blender-5.2.4/blender.exe",)    # where Blender is kept here
IDLE = 1800.0           # seconds a worker waits for a job before it stops
START_WAIT = 900.0      # seconds a new worker may take to come up
BEAT_LATE = 420.0       # a worker that has not beaten for this long is gone (opening a file
                        # holds it up for minutes here)

status: Callable[[str], None] = lambda msg: print(msg, flush=True)


def render_version() -> int:
    """The bridge's ``RENDER_VERSION``: what its renders look like (the frame cache's key)."""
    import re
    found = re.search(r"^RENDER_VERSION = (\d+)", BRIDGE.read_text(encoding="utf-8"), re.M)
    if not found:
        raise BlenderError(f"{BRIDGE} has no RENDER_VERSION")
    return int(found.group(1))
stopped: Callable[[], bool] = lambda: False      # True: the job is not wanted any more (a preview's Stop)


class BlenderError(RuntimeError):
    """A job failed in Blender (its log says why)."""


class Stopped(RuntimeError):
    """The job was stopped before it was done."""


def blender_exe() -> str:
    """``ARC_BLENDER``, else Blender where it is kept here, else ``blender`` on the PATH."""
    env = os.environ.get("ARC_BLENDER")
    if env:
        return env
    for path in KNOWN:
        if Path(path).is_file():
            return path
    found = shutil.which("blender")
    if not found:
        raise BlenderError("Blender not found: set ARC_BLENDER to blender.exe")
    return found


def _alive(folder: Path) -> Optional[dict]:
    """The worker's last beat, when it is recent; a read that catches the file being
    rewritten is tried again."""
    beat = folder / "alive.json"
    for _ in range(5):
        try:
            info = json.loads(beat.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            time.sleep(0.1)
            continue
        return info if time.time() - float(info.get("beat", 0)) < BEAT_LATE else None
    return None


def start_worker(folder: Path = WORKER, idle: float = IDLE) -> None:
    """A Blender worker in the background, unless one is up; returns once it takes jobs."""
    folder.mkdir(parents=True, exist_ok=True)
    if _alive(folder):
        return
    for old in WORKERS.glob(".worker*"):         # workers of an older ARC: told to stop
        if old != folder and _alive(old):
            (old / "quit").write_text("quit", encoding="utf-8")
    (folder / "alive.json").unlink(missing_ok=True)
    (folder / "quit").unlink(missing_ok=True)
    flags = 0
    if os.name == "nt":
        flags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
    log = open(folder / "worker.log", "a", encoding="utf-8")
    subprocess.Popen([blender_exe(), "--factory-startup", "-b", "--python", str(BRIDGE), "--",
                      "--serve", str(folder), "--idle", str(idle)],
                     stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                     creationflags=flags, close_fds=True)
    status("blender: starting a worker (Blender takes a few minutes to start here)")
    t0 = time.time()
    while not _alive(folder):
        if stopped():
            raise Stopped("stopped while Blender was starting")
        if time.time() - t0 > START_WAIT:
            raise BlenderError(f"the Blender worker did not come up in {START_WAIT:.0f} s "
                               f"(see {folder / 'worker.log'})")
        time.sleep(1.0)
    status(f"blender: worker up after {time.time() - t0:.0f} s")


def run_job(job: dict, worker: bool = True, folder: Path = WORKER,
            on_line: Optional[Callable[[str], None]] = None) -> List[str]:
    """Run ``job`` (its ``file`` is the .blend) and return the lines it said ("ARC ...").
    ``on_line`` hears each as it comes. Raises BlenderError when it fails."""
    if not job.get("file"):
        raise ValueError("a Blender job needs file: (the .blend)")
    if worker:
        return _on_worker(job, folder, on_line)
    return _own_process(job, on_line)


def _on_worker(job: dict, folder: Path, on_line) -> List[str]:
    start_worker(folder)
    jid = f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
    tmp = folder / f"{jid}.tmp"
    tmp.write_text(json.dumps(job), encoding="utf-8")
    tmp.replace(folder / f"{jid}.json")
    log, done = folder / f"{jid}.log", folder / f"{jid}.done"
    lines: List[str] = []
    seen = missed = 0
    while True:
        if log.exists():
            text = log.read_text(encoding="utf-8", errors="replace").splitlines()
            for line in text[seen:]:
                if line.startswith("ARC "):
                    lines.append(line[4:])
                    if on_line:
                        on_line(line[4:])
            seen = len(text)
        if done.exists():
            result = done.read_text(encoding="utf-8").strip()
            if result != "ok":
                raise BlenderError(f"{result} (log: {log})")
            return lines
        if stopped():
            (folder / f"{jid}.stop").write_text("stop", encoding="utf-8")
            while not done.exists() and _alive(folder):
                time.sleep(0.2)
            raise Stopped("stopped")
        if _alive(folder):
            missed = 0
        else:
            missed += 1
            if missed >= 10:                             # gone for good, not one bad read
                raise BlenderError(f"the Blender worker went away during the job (log: {log})")
        time.sleep(0.3)


def _own_process(job: dict, on_line) -> List[str]:
    folder = WORKER.parent / ".jobs"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{uuid.uuid4().hex}.json"
    path.write_text(json.dumps(job), encoding="utf-8")
    cmd = [blender_exe(), "--factory-startup", "-b", str(job["file"]), "--python", str(BRIDGE), "--", str(path)]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            encoding="utf-8", errors="replace")
    lines: List[str] = []
    tail: List[str] = []
    for raw in proc.stdout:
        raw = raw.rstrip("\n")
        tail = (tail + [raw])[-40:]
        if raw.startswith("ARC "):
            lines.append(raw[4:])
            if on_line:
                on_line(raw[4:])
        if stopped():
            proc.kill()
            raise Stopped("stopped")
    if proc.wait() != 0:
        raise BlenderError("Blender failed:\n" + "\n".join(tail))
    path.unlink(missing_ok=True)
    return lines
