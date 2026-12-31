"""Burning paper: "Burn After Viewing" (https://github.com/nk412/burn, MIT, by Nagarjuna Kumarappan) as a
simulation this project steps and draws. The layer is core/video/burn.py.

It is a web page (three.js, WebGL): a Chrome without a window runs its modules on a page of ours
(``stage.js``), where the song is the clock. ``BurnStage`` serves the page and hands it orders one
at a time: hang a new picture, so many steps, draw. Each frame comes back when it is ready, however
long that takes, so none is ever dropped, and the same orders give the same frames.

Needs, besides Chrome (``ARC_CHROME``: its path, when it is not where it installs itself), a clone:

    git clone https://github.com/nk412/burn F:/workspace/vendor/burn      (``ARC_BURN``: another place)

The clone stays as it is: ``PATCHES`` changes a few lines as they are served. They fit commit 402c3ca.
"""
from __future__ import annotations

import atexit
import json
import os
import queue
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import List, Optional
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
CLONE = Path("F:/workspace/vendor/burn")
CHROMES = ("C:/Program Files/Google/Chrome/Application/chrome.exe",
           "C:/Program Files (x86)/Google/Chrome/Application/chrome.exe")
KINDS = {".html": "text/html", ".js": "text/javascript", ".png": "image/png", ".webp": "image/webp",
         ".jpg": "image/jpeg", ".woff2": "font/woff2"}
STEP = 1.0 / 60.0            # seconds to a step
CHUNK = 60                   # steps to an order, at most
START_WAIT = 60.0            # seconds the page has to come up (the first shaders take a while to build) ...
ORDER_WAIT = 120.0           # ... and to carry out an order
IDLE = 180.0                 # seconds unused before a stage closes and gives the GPU its memory back

# file: [(as it is, as we need it)]
PATCHES = {
    "fire.js": [
        # the gas the paper gives off, and the draught, follow the music
        ("u.uAmount.value = dt * 18 *", "u.uAmount.value = globalThis.arcFlames * dt * 18 *"),
        ("u.uWind.value = LEAN * (1 +", "u.uWind.value = 0.9 * globalThis.arcWind + LEAN * (1 +"),
        # a new sheet starts from the same moment, whatever burnt before it
        ("  function clear() {\n", "  function clear() {\n    time = 0;\n"),
    ],
    "camera.js": [
        # the film's grain comes from the moment alone: taking it from the common chance, a frame drawn or not
        # would change how the paper burns
        ("    if (frame === grainFrame) return;\n    grainFrame = frame;\n", ""),
        ("Math.floor(Math.random() * 3000), Math.floor(Math.random() * 3000)", "(frame * 1009 + 17) % 3000, (frame * 757 + 1301) % 3000"),
    ],
    "vendor/three.core.js": [                # it names everything it makes by chance: more of it for a stage's first sheet
        (f"const d{k} = Math.random()", f"const d{k} = otherChance()") for k in range(4)
    ],
    "blaze.js": [("(WIND + 22 *", "(WIND + 55 * globalThis.arcWind + 22 *")],
    "wall.js": [
        # a picture in place of the paint: it covers the view, takes the same light and shadow, and can shine by itself
        ("uniform float uStudio, uNight;\n",
         "uniform float uStudio, uNight, uShown, uShine;\nuniform sampler2D uBehind;\nuniform vec2 uFrame;\n"),
        ("  // White lines, for daytime only.\n",
         "  vec3 pic = textureLod(uBehind, vec2(gl_FragCoord.x, uFrame.y - gl_FragCoord.y) / uFrame,\n"
         "    log2(max(1.0, 0.8 * uBlur / max(length(dx), 1e-5)))).rgb;\n"
         "  paint = mix(paint, 0.8 * pic, uShown);\n"),
        ("0.37 * (across + up", "0.37 * (1.0 - uShown) * (across + up"),
        ("  vec3 c = mix(lamplit,", "  faint = mix(faint, 0.5 * pic, uShown);\n  vec3 c = mix(lamplit,"),
        ("  gl_FragColor = vec4(c, 1.0 / vDepth);", "  c += pic * uShown * uShine * (1.0 - 0.5 * shade);\n  gl_FragColor = vec4(c, 1.0 / vDepth);"),
        ("uBright: { value: new THREE.Vector3() },",
         "uBehind: { value: null }, uShown: { value: 0 }, uShine: { value: 0 }, uFrame: { value: new THREE.Vector2(1, 1) },\n"
         "      uBright: { value: new THREE.Vector3() },"),
    ],
}


class BurnError(RuntimeError):
    """The burning paper cannot be made: what is missing, or what the page said."""


def clone() -> Path:
    """The page's own files, in the clone."""
    folder = Path(os.environ.get("ARC_BURN") or CLONE) / "static"
    if not (folder / "blaze.js").is_file():
        raise BurnError(f"burn: no clone in {folder.parent} (git clone https://github.com/nk412/burn \"{folder.parent}\", "
                        "or set ARC_BURN to where it is)")
    return folder


def chrome_exe() -> str:
    for path in (os.environ.get("ARC_CHROME"), *CHROMES, shutil.which("chrome"), shutil.which("google-chrome")):
        if path and Path(path).is_file():
            return str(path)
    raise BurnError("burn: Google Chrome not found: set ARC_CHROME to chrome.exe")


def served(name: str, folder: Optional[Path] = None) -> bytes:
    """A file of the page: ours, else the clone's with its patches."""
    folder = folder or clone()
    for root in (HERE, folder):
        file = (root / name).resolve()
        if file.is_file() and root.resolve() in file.parents and file.suffix in KINDS:
            break
    else:
        raise FileNotFoundError(name)
    data = file.read_bytes()
    if root is folder and name in PATCHES:
        text = data.decode("utf-8").replace("\r\n", "\n")
        for old, new in PATCHES[name]:
            if text.count(old) != 1:
                raise BurnError(f"burn: {name} in the clone is not the one this was written for (commit 402c3ca): {old.strip()!r}")
            text = text.replace(old, new)
        data = text.encode("utf-8")
    return data


def _tie(proc: subprocess.Popen):
    """Have Windows close Chrome with this process, however this one ends. Returns what must be kept."""
    if sys.platform != "win32":
        return None
    import ctypes
    from ctypes import wintypes

    class Basic(ctypes.Structure):
        _fields_ = [("a", ctypes.c_int64), ("b", ctypes.c_int64), ("flags", wintypes.DWORD), ("c", ctypes.c_size_t),
                    ("d", ctypes.c_size_t), ("e", wintypes.DWORD), ("f", ctypes.c_size_t), ("g", wintypes.DWORD), ("h", wintypes.DWORD)]

    class Extended(ctypes.Structure):
        _fields_ = [("basic", Basic), ("io", ctypes.c_uint64 * 6), ("sizes", ctypes.c_size_t * 4)]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.restype = wintypes.HANDLE
    kernel.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    kernel.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    kernel.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    job, limits = kernel.CreateJobObjectW(None, None), Extended()
    limits.basic.flags = 0x2000                                          # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    kernel.SetInformationJobObject(job, 9, ctypes.byref(limits), ctypes.sizeof(limits))
    kernel.AssignProcessToJobObject(job, int(proc._handle))
    return job


class BurnStage:
    """A page burning paper in a Chrome of its own. One user at a time (``borrow``)."""

    def __init__(self):
        self.folder, exe = clone(), chrome_exe()
        for name in PATCHES:                                             # say now what would go wrong in the page
            served(name, self.folder)
        self.failed: Optional[str] = None
        self.left, self.pieces = 1.0, 0                                  # as of the last order: paper left (0..1), pieces falling
        self.free = False
        self.closed = False
        self._lock = threading.RLock()
        self._orders, self._made = queue.Queue(1), queue.Queue(1)
        self._up = False
        self._used = time.monotonic()
        self._server = self._serve()
        self._profile = tempfile.mkdtemp(prefix="arc_burn_")
        self._chrome = subprocess.Popen(
            [exe, "--headless=new", f"--user-data-dir={self._profile}", "--no-first-run", "--no-default-browser-check",
             "--disable-extensions", "--disable-background-timer-throttling", "--disable-renderer-backgrounding",
             "--force-device-scale-factor=1", "--window-size=1280,1280", "--ignore-gpu-blocklist",
             *(["--use-angle=d3d11"] if sys.platform == "win32" else []), f"http://127.0.0.1:{self._server.server_port}/"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self._job = _tie(self._chrome)
        threading.Thread(target=self._watch, daemon=True).start()

    # ------------------------------------------------------------------ the page's side

    def _serve(self) -> ThreadingHTTPServer:
        stage = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_):
                pass

            def answer(self, code: int, body: bytes = b"", kind: str = "application/octet-stream"):
                self.send_response(code)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                name = urlparse(self.path).path.lstrip("/") or "stage.html"
                try:
                    self.answer(200, served(name, stage.folder), KINDS[Path(name).suffix])
                except FileNotFoundError:
                    self.answer(404)

            def do_POST(self):
                url = urlparse(self.path)
                body = self.rfile.read(int(self.headers["Content-Length"] or 0))
                if url.path == "/error":
                    stage.failed = body.decode("utf-8", "replace")
                    return self.answer(200)
                query = {k: v[0] for k, v in parse_qs(url.query).items()}
                stage._up = True
                if query.get("made"):
                    stage.left, stage.pieces = float(query["left"]), int(query["pieces"])
                    stage._made.put(body)
                try:
                    self.answer(200, stage._orders.get(timeout=20.0))
                except queue.Empty:
                    self.answer(204)

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        server.daemon_threads = True
        server.handle_error = lambda *_: None                            # Chrome closing drops the connections it kept
        threading.Thread(target=server.serve_forever, daemon=True).start()
        return server

    def _watch(self):
        while not self.closed:
            time.sleep(5.0)
            if time.monotonic() - self._used > IDLE and self._lock.acquire(blocking=False):
                try:
                    if time.monotonic() - self._used > IDLE:
                        self.close()
                finally:
                    self._lock.release()

    # ------------------------------------------------------------------ our side

    def _order(self, order: dict, pictures: dict) -> bytes:
        parts = {name: cv2.cvtColor(p, cv2.COLOR_RGB2RGBA) for name, p in pictures.items()}
        order = {**order, "pictures": [{"name": n, "width": p.shape[1], "height": p.shape[0]} for n, p in parts.items()]}
        head = json.dumps(order).encode("utf-8")
        with self._lock:
            if self.closed:
                raise BurnError("burn: the stage is closed")
            began, waits = time.monotonic(), ORDER_WAIT if self._up else ORDER_WAIT + START_WAIT
            self._orders.put(struct.pack("<I", len(head)) + head + b"".join(p.tobytes() for p in parts.values()))
            while True:
                try:
                    made = self._made.get(timeout=0.25)
                    break
                except queue.Empty:
                    late = time.monotonic() - began > waits
                    why = self.failed or ("Chrome closed" if self._chrome.poll() is not None else None) or ("no answer" if late else None)
                    if why:
                        self.close()
                        raise BurnError(f"burn: {why}")
            self._used = time.monotonic()
        return made

    def reset(self, image: np.ndarray, width: int, height: int, seed: int, wall) -> None:
        """Hang a new print (RGB) in a frame of this size."""
        self.size = (width, height)
        self._order({"reset": {"seed": int(seed), "width": width, "height": height, "wall": wall}, "steps": [], "draw": False,
                     "behind": False}, {"image": image})

    def run(self, steps: List[dict], behind: Optional[np.ndarray] = None) -> np.ndarray:
        """Take the steps (stage.js says what is in one) and draw: a frame (RGB). ``behind``: the picture on the wall (RGB)."""
        while len(steps) > CHUNK:
            self._order({"steps": steps[:CHUNK], "draw": False, "behind": False}, {})
            steps = steps[CHUNK:]
        made = self._order({"steps": steps, "draw": True, "behind": behind is not None}, {} if behind is None else {"behind": behind})
        w, h = self.size
        return cv2.flip(cv2.cvtColor(np.frombuffer(made, np.uint8).reshape(h, w, 4), cv2.COLOR_RGBA2RGB), 0)

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        self._chrome.terminate()
        if self._job:                                                    # and the processes it started
            import ctypes
            ctypes.WinDLL("kernel32").CloseHandle(ctypes.c_void_p(self._job))
        try:
            self._chrome.wait(10)
        except subprocess.TimeoutExpired:
            self._chrome.kill()
        threading.Thread(target=self._server.shutdown, daemon=True).start()
        for _ in range(20):                                              # its files are let go of a moment later
            shutil.rmtree(self._profile, ignore_errors=True)
            if not os.path.exists(self._profile):
                break
            time.sleep(0.1)


_stages: List[BurnStage] = []
_pool = threading.Lock()


def borrow() -> BurnStage:
    """A stage nobody uses, or a new one. Hand it back with ``give_back``: starting Chrome takes seconds."""
    with _pool:
        _stages[:] = [s for s in _stages if not s.closed]
        stage = next((s for s in _stages if s.free), None)
        if stage is None:
            stage = BurnStage()
            _stages.append(stage)
        stage.free = False
        stage._used = time.monotonic()
        return stage


def give_back(stage: BurnStage) -> None:
    stage.free = True


@atexit.register
def close_all() -> None:
    for stage in _stages:
        stage.close()
