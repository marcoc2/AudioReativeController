"""A Blender scene as a layer: the music moves it, Blender renders it, ARC shows it.

    - source: blender
      file: F:/workspace/labs/capybara-drummer/capybara_drummer.blend
      camera: Camera_9x16        # optional: the scene's own camera otherwise
      view_layer: ViewLayer      # optional: one view layer of the scene (a FG lane: the characters)
      transparent: false         # true: the sky see-through, the layers below show there
      hide: [Forest, Ground]     # optional: collections left out of the picture (the .blend stays as it is)
      lens: 28                   # optional: the camera's lens in mm, and its shift: [x, y] (its own otherwise)
      lit:                       # optional (needs transparent: true): the characters under the light of the
        level: 0.6               # picture below them: their own light (a number or a knob: hits:, ...),
        spill: 0.5               # how much of the colour behind them falls on them,
        rim: 0.8                 # and how much shines round their edges
      # lit: {file: .., uniforms: {..}, surfaces: {..}, mirror: 0.5}: a shader lights them instead (below)
      scale: 1.0                 # of the render's size, what Blender renders at (0.5: softer, ~4x faster)
      samples: 0                 # EEVEE samples (0: the scene's own)
      performers:                # who plays: core/blender/drummer.py, core/blender/guitarist.py
        - {kind: drummer, rig: Capybara_rig, notes: {track: drums (midi)}}
      shots: {every: 2, list: []}   # the camera moved: a shot every few bars (core/blender/camera.py)
      drive: []                  # anything else the music moves (core/blender/motion.py)
      markers: {score: input/me_diz/sheetsage, snap: beat}   # perform: the timeline's names
      screens:                   # ARC layers painted onto the materials named ARC_screen_<name>
        painel: {source: shadertoy, file: shaders/shadertoy/ring_maze_arc.glsl}
      screen_size: 512           # pixels of the square picture a screen's layer is drawn at
      worker: true               # a Blender that stays up between renders (core/blender/run.py)
      parallel: 1                # Blenders rendering side by side, each its share of the frames
      sky:                       # a video for the sky, on a dome round the camera (needs
        file: render_output/uni/uni_capivara_9x16.mp4   # transparent: true and shots:)
        at: 22.696               # song second its first frame plays at (it loops after its end)
        around: 13               # copies of the picture side by side round the horizon
        bottom: 0                # elevation (degrees) of the picture's bottom edge
        top: 50                  # and of its top edge (the zenith is 90)
        lens: 39.7               # the camera's focal length and sensor (mm), and which side
        sensor: 36               # of the picture the sensor spans: auto (the longer),
        fit: auto                # horizontal or vertical

The first render (or preview) that shows a frame has Blender render it, with the music's
motion put into the scene (tools/blender/arc_bridge.py); the frames are kept in
``render_output/blender`` and every render after reads them from there. A frame is made
again only when something that shows in it changed: the .blend, the camera, the size, or
the motion at that frame (a new drum part re-renders where it plays differently). Only the
frames the render shows are made (its ``bars:``, the stretch rendered).

A screen is painted after Blender's render: Blender renders, with the frame, a map of where
each screen is (its texture coordinates, and what stands in front of it), and the screen's
layer is drawn and laid onto it through the map. Changing a screen's layer costs no Blender
render. A screen does not light the scene.

With ``lit: {file: ...}`` a shader lights them, from the places its own lights are at: Blender
gives, with each picture, which way every point faces, how far it is and how it shines
(``out_data`` in tools/blender/arc_bridge.py), and the scene as the ground mirrors it, at
``mirror`` of the size. The shader (written as a Shadertoy one, ``uniforms:`` as there) gets the
picture below as ``iChannel0`` and these as ``u_band_rgba``, ``u_band_data``,
``u_mirror_rgba`` and ``u_mirror_data``, and paints the whole result; changing its lights costs
no Blender render. ``surfaces:`` says of a material what it does not say itself
(``{gloss: 0..1, metal: 0..1, skin: true, thin: [shape keys of the ears]}``).

``python blender_perform.py`` (same arguments as clip_generator.py) writes the performance
into the .blend itself, with the song and the bars on its timeline, for the scene to be
opened in Blender and seen playing.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import cv2
import numpy as np

from core.blender import motion as motion_mod
from core.blender import run

CACHE = Path("render_output") / "blender"
ID_STEPS = 16.0                 # a screen's blue in the map (tools/blender/arc_bridge.py)
SURFACES_VERSION = 1            # what the bridge writes for ``lit: {file: ..}`` (the frame cache's key)
FRAMING = ("hide", "lens", "shift")     # what of the scene shows, and through which lens
MOTION_MARGIN = 1.5             # seconds of motion either side of the frames shown


def _sha1_file(path: Path) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def frames_shown(spec: dict, grid, span, fps: float) -> List[int]:
    """The song frames (Blender frame k = song second k / fps) the layer shows in ``span``
    (the song's seconds being rendered) and its ``bars:`` windows."""
    if span is None:
        raise ValueError("blender: needs the stretch being rendered (a render or preview gives it)")
    t0, t1 = float(span[0]), float(span[1])
    ks = range(int(round(t0 * fps)), int(round(t1 * fps)) + 1)
    if "bars" not in spec:
        return list(ks)
    from core.video.layers import BarWindow
    windows = BarWindow(spec, grid).spans
    return [k for k in ks if any(a <= k / fps < b for a, b, _u, _d in windows)]


class BlenderLayer:
    """Source layer: see the module docstring."""

    def __init__(self, spec: dict, notes: Sequence, width: int, height: int, fps: float,
                 features_at=None, onset_loader=None, grid=None, span=None, render=True):
        if not spec.get("file"):
            raise ValueError("blender: needs file: (the .blend)")
        self.spec, self.W, self.H, self.fps = spec, width, height, float(fps)
        self.blend = Path(spec["file"])
        if not self.blend.is_file():
            raise FileNotFoundError(f"blender: no such file {self.blend}")
        scale = float(spec.get("scale", 1.0))
        self.rw = max(2, int(round(width * scale / 2)) * 2)
        self.rh = max(2, int(round(height * scale / 2)) * 2)
        self.transparent = bool(spec.get("transparent", False))
        self.lit = None
        if spec.get("lit"):
            if not self.transparent:
                raise ValueError("blender: lit: needs transparent: true (the light is the picture below)")
            from core.video.layers import _music_knob
        self.lamps = None
        if spec.get("lit") and spec["lit"].get("file"):
            self.lamps = Lamps(spec["lit"], notes, self.W, self.H, features_at, onset_loader, grid)
        elif spec.get("lit"):
            self.lit = {k: _music_knob(k, spec["lit"].get(k, d), notes, features_at, onset_loader, grid)
                        for k, d in (("level", 0.6), ("spill", 0.5), ("rim", 0.8))}
        self.screen_names = list((spec.get("screens") or {}).keys())
        self.folder = CACHE / f"{self.blend.stem}_{self._static_key()}"
        self.frames = frames_shown(spec, grid, span, self.fps)
        self._screens = self._build_screens(spec, notes, features_at, onset_loader, grid, span)
        self.motion = None
        if self.frames:
            # a margin round the frames shown: Blender smooths the body over time, so a frame
            # near the edge looks the same whatever stretch is rendered (motion.frames_around)
            pad = int(math.ceil(MOTION_MARGIN * self.fps))
            start, end = max(0, min(self.frames) - pad), max(self.frames) + pad
            self.motion = motion_mod.build(spec, notes, start, end - start + 1, self.fps, grid,
                                           features_at, onset_loader)
            if render:
                self.ensure()
        self.sky = SkyDome(spec["sky"], self.W, self.H, self.fps, spec.get("camera"), self.motion) \
            if spec.get("sky") else None

    # ------------------------------------------------------------------ the cache

    def _static_key(self) -> str:
        spec = self.spec
        framing = {k: spec[k] for k in FRAMING if spec.get(k)}     # only when asked: older keys stay
        if self.lamps is not None:
            framing["surfaces"] = [SURFACES_VERSION, spec["lit"].get("surfaces") or {}, self.lamps.mirror]
        key = json.dumps({**framing, "blend": _sha1_file(self.blend), "bridge": run.render_version(), "size": [self.rw, self.rh],
                          "camera": spec.get("camera"), "view_layer": spec.get("view_layer"),
                          "transparent": self.transparent, "samples": int(spec.get("samples", 0) or 0),
                          "screens": self.screen_names, "fps": self.fps}, sort_keys=True)
        return hashlib.sha1(key.encode()).hexdigest()[:12]

    def _manifest(self) -> dict:
        try:
            return json.loads((self.folder / "manifest.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    def picture_path(self, k: int) -> Path:
        return self.folder / f"b_{k:06d}.png"

    def map_path(self, k: int) -> Path:
        return self.folder / f"u_{k:06d}.png"

    def extra_path(self, kind: str, k: int) -> Path:
        """What a shader lights frame ``k`` by: g surfaces, m mirrored picture, n its surfaces."""
        return self.folder / f"{kind}_{k:06d}.png"

    def missing(self) -> List[int]:
        """The frames shown whose picture (or map) is not there for the motion they have now."""
        if self.motion is None:
            return []
        have = self._manifest()
        digests = motion_mod.frame_digests(self.motion)
        start = int(self.motion["start"])
        self._digests = {k: digests[k - start] for k in self.frames}
        out = []
        for k in self.frames:
            ok = have.get(str(k)) == self._digests[k] and self.picture_path(k).is_file()
            if ok and self.screen_names:
                ok = have.get(f"u{k}") == self._digests[k] and self.map_path(k).is_file()
            if ok and self.lamps is not None:
                ok = all(self.extra_path(kind, k).is_file() for kind in "gmn")
            if not ok:
                out.append(k)
        return out

    def ensure(self) -> None:
        """Have Blender render what is missing (one job, all the frames)."""
        todo = self.missing()
        if not todo:
            return
        self.folder.mkdir(parents=True, exist_ok=True)
        spec = self.spec
        job = {"mode": "render", "file": str(self.blend.resolve()), "fps": self.fps, "motion": self.motion,
               "frames": todo, "out": str((self.folder / "b_{frame:06d}.png").resolve()),
               "resolution": [self.rw, self.rh], "transparent": self.transparent}
        for k in ("camera", "view_layer") + FRAMING:
            if spec.get(k):
                job[k] = spec[k]
        if spec.get("samples"):
            job["samples"] = int(spec["samples"])
        if self.screen_names:
            job["out_uv"] = str((self.folder / "u_{frame:06d}.png").resolve())
            job["screens"] = self.screen_names
        if self.lamps is not None:
            path = lambda kind: str((self.folder / (kind + "_{frame:06d}.png")).resolve())    # noqa: E731
            job["out_data"], job["surfaces"] = path("g"), spec["lit"].get("surfaces") or {}
            job["mirror"] = {"out": path("m"), "out_data": path("n"), "scale": self.lamps.mirror}
        have = self._manifest()
        run.status(f"blender: {len(todo)} frames of {self.blend.name} to render")

        def heard(line: str):
            parts = line.split()
            if len(parts) >= 3 and parts[0] in ("frame", "map", "mirror") and parts[1].isdigit():
                k = int(parts[1])
                if parts[0] != "mirror":                     # (a mirror comes before its frame)
                    have[str(k) if parts[0] == "frame" else f"u{k}"] = self._digests.get(k)
                if parts[2].split("/")[0] == parts[2].split("/")[-1] or int(parts[2].split("/")[0]) % 24 == 0:
                    run.status(f"blender: {parts[0]} {parts[2]} ({parts[3] if len(parts) > 3 else ''})")
                    self._save(have)
        # Blender spends most of a frame on the scene (its rigs, scattered plants, line art), not
        # on the pixels, and does it on one core: ``parallel: n`` splits the frames between n
        # Blenders of their own, side by side (each loads the scene: n times its memory)
        n = max(1, min(int(spec.get("parallel", 1)), len(todo)))
        if n == 1:
            try:
                run.run_job(job, worker=bool(spec.get("worker", True)), on_line=heard)
            finally:
                self._save(have)
            return
        import threading
        from concurrent.futures import ThreadPoolExecutor
        lock = threading.Lock()

        def heard_locked(line: str):
            with lock:
                heard(line)

        size = -(-len(todo) // n)
        parts = [todo[i:i + size] for i in range(0, len(todo), size)]
        try:
            with ThreadPoolExecutor(len(parts)) as pool:
                for f in [pool.submit(run.run_job, {**job, "frames": part}, False, run.WORKER, heard_locked)
                          for part in parts]:
                    f.result()
        finally:
            self._save(have)

    def _save(self, have: dict) -> None:
        tmp = self.folder / "manifest.json.tmp"
        tmp.write_text(json.dumps(have), encoding="utf-8")
        tmp.replace(self.folder / "manifest.json")

    # ------------------------------------------------------------------ the screens

    def _build_screens(self, spec, notes, features_at, onset_loader, grid, span) -> Dict[str, object]:
        out = {}
        size = int(spec.get("screen_size", 512))
        for name, layer in (spec.get("screens") or {}).items():
            from core.video.layers import build_compositor
            layers = layer if isinstance(layer, list) else [layer]
            out[name] = build_compositor(None, {"layers": layers}, notes, size, size, fps=int(round(self.fps)),
                                         features_at=features_at, grid=grid, span=span, onset_loader=onset_loader)
        return out

    def paint_screens(self, picture: np.ndarray, k: int, t: float) -> np.ndarray:
        """``picture`` with each screen's layer laid onto it through the frame's map."""
        uv = cv2.imread(str(self.map_path(k)), cv2.IMREAD_UNCHANGED)
        if uv is None:
            return picture
        if uv.shape[:2] != picture.shape[:2]:
            uv = cv2.resize(uv, (picture.shape[1], picture.shape[0]), interpolation=cv2.INTER_NEAREST)
        top = float(np.iinfo(uv.dtype).max)
        b, g, r = (uv[..., i].astype(np.float32) / top for i in range(3))
        alpha = uv[..., 3].astype(np.float32) / top if uv.shape[2] == 4 else np.ones_like(r)
        which = np.rint(b * ID_STEPS).astype(np.int32) - 1
        out = picture.astype(np.float32)
        for i, name in enumerate(self.screen_names):
            m = alpha * (which == i)
            if not m.any():
                continue
            tex = self._screens[name].frame_at(t)
            s = tex.shape[0] - 1
            mx = (r * (tex.shape[1] - 1)).astype(np.float32)
            my = ((1.0 - g) * s).astype(np.float32)
            laid = cv2.remap(tex, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
            out += (laid.astype(np.float32) - out) * m[..., None]
        return np.clip(out + 0.5, 0, 255).astype(np.uint8)

    # ------------------------------------------------------------------ frames

    def _frame(self, t: float):
        """(RGB, alpha 0..1 or None) of song second ``t``, or None when there is none."""
        k = int(round(t * self.fps))
        path = self.picture_path(k)
        img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if img is None:
            return None
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        alpha = None
        if img.shape[2] == 4:
            alpha = img[..., 3].astype(np.float32) / 255.0
            img = img[..., :3]
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if self.screen_names:
            rgb = self.paint_screens(rgb, k, t)
        if (rgb.shape[1], rgb.shape[0]) != (self.W, self.H):
            rgb = cv2.resize(rgb, (self.W, self.H), interpolation=cv2.INTER_LINEAR)
            if alpha is not None:
                alpha = cv2.resize(alpha, (self.W, self.H), interpolation=cv2.INTER_LINEAR)
        return rgb, alpha

    def frame_at_over(self, below: np.ndarray, t: float) -> Optional[np.ndarray]:
        if self.lamps is not None:
            k = int(round(t * self.fps))
            pics = [cv2.imread(str(p), cv2.IMREAD_UNCHANGED) for p in
                    (self.picture_path(k), *(self.extra_path(kind, k) for kind in "gmn"))]
            return None if any(p is None for p in pics) else self.lamps.light(below, t, *pics)
        got = self._frame(t)
        if got is None:
            return None
        rgb, alpha = got
        if alpha is None:
            return rgb
        if self.sky is not None:
            below = self.sky.frame_at(t)
        if self.lit is not None:
            rgb = under_light(rgb, alpha, below, *(self.lit[k](t) for k in ("level", "spill", "rim")))
        out = below.astype(np.float32)
        out += (rgb.astype(np.float32) - out) * alpha[..., None]
        return np.clip(out + 0.5, 0, 255).astype(np.uint8)

    def frame_rgba(self, t: float):
        """(the picture on black, its alpha 0..1 (H, W)), or None: what a track's own FX work on."""
        got = self._frame(t)
        if got is None:
            return None
        rgb, alpha = got
        if alpha is None:
            return rgb, np.ones((self.H, self.W), np.float32)
        return (rgb.astype(np.float32) * alpha[..., None] + 0.5).astype(np.uint8), alpha

    def frame_at(self, t: float) -> np.ndarray:
        black = np.zeros((self.H, self.W, 3), np.uint8)
        out = self.frame_at_over(black, t)
        return black if out is None else out


class Lamps:
    """The shader of ``lit: {file: ..}``: the characters under the lights it draws."""

    TEXTURES = ("u_band_rgba", "u_band_data", "u_mirror_rgba", "u_mirror_data")

    def __init__(self, spec: dict, notes, width: int, height: int, features_at, onset_loader, grid):
        from core.shader_pass import ShaderPass
        from core.shadertoy import load, wrap
        from core.video.layers import _music_knob
        self.mirror = float(spec.get("mirror", 0.5))
        self.knobs = {k: _music_knob(k, how, notes, features_at, onset_loader, grid)
                      for k, how in (spec.get("uniforms") or {}).items()}
        shader = load(spec["file"])
        self.sys = ShaderPass(wrap(shader["image"], tuple(self.knobs), shader.get("common", "")), width, height,
                              supersample=1)
        missing = [n for n in self.TEXTURES[:2] if n not in self.sys.prog]
        if missing:
            raise ValueError(f"blender: lit: {spec['file']} does not read {', '.join(missing)}")
        self.tex: dict = {}

    def _put(self, unit: int, img: np.ndarray, exact: bool = False):
        """``img`` (cv2's order) as texture ``unit``, bottom row first; ``exact``: numbers, not a picture."""
        order = [2, 1, 0] + ([3] if img.shape[2] == 4 else [])
        img = np.ascontiguousarray(img[::-1, :, order])
        size, n = (img.shape[1], img.shape[0]), img.shape[2]
        mgl, tex = self.sys._mgl, self.tex.get(unit)
        if tex is None or tex.size != size or tex.components != n:
            tex = self.tex[unit] = self.sys.ctx.texture(size, n, dtype="f4" if exact else "f1", alignment=1)
            tex.filter = (mgl.NEAREST, mgl.NEAREST) if exact else (mgl.LINEAR_MIPMAP_LINEAR, mgl.LINEAR)
            tex.repeat_x = tex.repeat_y = False
        tex.write((img.astype(np.float32) if exact else img).tobytes())
        if not exact:
            tex.build_mipmaps()
        return tex

    def light(self, below: np.ndarray, t: float, picture, surfaces, mirrored, mirrored_surfaces) -> np.ndarray:
        alpha = mirrored[..., 3:].astype(np.uint16)                      # blurred later: colour times alpha
        mirrored = np.concatenate([(mirrored[..., :3] * alpha // 255).astype(np.uint8), mirrored[..., 3:]], -1)
        with self.sys.ctx:
            textures = {1: self._put(1, below[..., ::-1]), 2: self._put(2, picture), 3: self._put(3, surfaces, True),
                        4: self._put(4, mirrored), 5: self._put(5, mirrored_surfaces, True)}
            return self.sys.draw(textures, iResolution=(float(self.W), float(self.H), 1.0), iTime=float(t), iChannel0=1,
                                 **{n: i + 2 for i, n in enumerate(self.TEXTURES)},
                                 **{k: float(f(t)) for k, f in self.knobs.items()})

    W = property(lambda self: self.sys.W)
    H = property(lambda self: self.sys.H)


def under_light(rgb: np.ndarray, alpha: np.ndarray, below: np.ndarray, level: float, spill: float,
                rim: float) -> np.ndarray:
    """``rgb`` as if it stood before ``below``: its own light at ``level``, the colour round it
    there falling on it (``spill``) and shining past its edges (``rim``)."""
    h, w = alpha.shape
    small = cv2.resize(below, (max(2, w // 8), max(2, h // 8)), interpolation=cv2.INTER_AREA).astype(np.float32)
    wide = min(h, w) / 8.0
    near, far = (cv2.resize(cv2.GaussianBlur(small, (0, 0), wide * s), (w, h), interpolation=cv2.INTER_LINEAR)
                 for s in (0.035, 0.18))
    inside = cv2.GaussianBlur(alpha, (0, 0), min(h, w) * 0.007)
    edge = np.clip(2.0 * (1.0 - inside), 0.0, 1.0)[..., None]
    out = rgb.astype(np.float32) * (level + spill * far / 100.0) + near * edge * rim
    return np.clip(out, 0.0, 255.0)


def euler_xyz(rx: float, ry: float, rz: float) -> np.ndarray:
    """Blender's XYZ Euler turn as a matrix (X first, then Y, then Z)."""
    cx, sx, cy, sy, cz, sz = math.cos(rx), math.sin(rx), math.cos(ry), math.sin(ry), math.cos(rz), math.sin(rz)
    rot_x = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    rot_y = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rot_z = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return rot_z @ rot_y @ rot_x


class SkyDome:
    """A video on a dome round the camera, seen where the Blender render is see-through: each
    pixel's ray (the camera's turn at that frame, its lens) finds its place on the dome, the
    picture repeated ``around`` times round the horizon, between ``bottom`` and ``top``
    degrees of elevation. The camera's place does not matter (the dome is far away)."""

    def __init__(self, spec: dict, width: int, height: int, fps: float, camera: Optional[str], motion):
        self.W, self.H, self.fps = width, height, fps
        path = Path(spec["file"])
        if not path.is_file():
            raise FileNotFoundError(f"blender: sky: no such file {path}")
        self.at = float(spec.get("at", 0.0))
        self.around = max(1, int(spec.get("around", 13)))
        self.bottom = math.radians(float(spec.get("bottom", 0.0)))
        self.top = math.radians(float(spec.get("top", 50.0)))
        lens, sensor = float(spec.get("lens", 50.0)), float(spec.get("sensor", 36.0))
        fit = str(spec.get("fit", "auto")).lower()
        vertical = fit == "vertical" or (fit == "auto" and height > width)
        half = sensor / 2.0 / lens
        half_h, half_w = (half, half * width / height) if vertical else (half * height / width, half)
        xs = ((np.arange(width) + 0.5) / width * 2.0 - 1.0) * half_w
        ys = (1.0 - (np.arange(height) + 0.5) / height * 2.0) * half_h
        gx, gy = np.meshgrid(xs, ys)
        self.rays = np.stack([gx, gy, -np.ones_like(gx)], axis=-1).reshape(-1, 3)   # camera space
        self.turns = self._turns(camera, motion)
        self.cap = cv2.VideoCapture(str(path))
        self.vfps = self.cap.get(cv2.CAP_PROP_FPS) or fps
        self.count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        self.next_index, self.last = -1, None

    @staticmethod
    def _turns(camera, motion):
        """The camera's XYZ Euler turn at each motion frame, from the shots' channels."""
        if motion is None or not camera:
            raise ValueError("blender: sky: needs camera: and shots: (the camera's turn at each frame)")
        start = int(motion["start"])
        rot = {}
        for ch in motion.get("channels", []):
            if ch.get("object") == camera and ch.get("path") == "rotation_euler":
                rot[int(ch["index"])] = np.asarray(ch["values"], np.float64)
        if len(rot) < 3:
            raise ValueError("blender: sky: needs shots: (the camera's turn at each frame)")
        return start, np.stack([rot[0], rot[1], rot[2]], axis=-1)

    def _video(self, t: float) -> np.ndarray:
        i = int(math.floor((t - self.at) * self.vfps)) % self.count
        if self.last is not None and i == self.next_index - 1:
            return self.last                                    # the same frame again
        if i != self.next_index:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, i)            # not the next one: seek
        ok, img = self.cap.read()
        if not ok:
            if self.last is not None:
                return self.last
            raise ValueError("blender: sky: cannot read its video")
        self.last, self.next_index = cv2.cvtColor(img, cv2.COLOR_BGR2RGB), i + 1
        return self.last

    def frame_at(self, t: float) -> np.ndarray:
        start, turns = self.turns
        k = min(max(int(round(t * self.fps)) - start, 0), len(turns) - 1)
        d = self.rays @ euler_xyz(*turns[k]).T
        az = np.arctan2(d[:, 0], d[:, 1])                       # round the horizon
        el = np.arctan2(d[:, 2], np.hypot(d[:, 0], d[:, 1]))     # up from it
        pic = self._video(t)
        ph, pw = pic.shape[:2]
        u = np.mod(az / (2.0 * math.pi) * self.around, 1.0) * (pw - 1)
        v = (1.0 - np.clip((el - self.bottom) / (self.top - self.bottom), 0.0, 1.0)) * (ph - 1)
        return cv2.remap(pic, u.reshape(self.H, self.W).astype(np.float32),
                         v.reshape(self.H, self.W).astype(np.float32), cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_WRAP)


def perform(spec: dict, notes: Sequence, fps: float, start: int, count: int, grid=None,
            features_at=None, onset_loader=None, audio: Optional[str] = None, worker: bool = True) -> List[str]:
    """Write the layer's performance into its .blend (an NLA track "ARC", the song in the
    sequencer, the bars and chords as markers) over song frames start .. start + count - 1."""
    mo = motion_mod.build(spec, notes, start, count, fps, grid, features_at, onset_loader, audio=audio)
    job = {"mode": "perform", "file": str(Path(spec["file"]).resolve()), "fps": float(fps), "motion": mo,
           "save": True}
    return run.run_job(job, worker=worker)
