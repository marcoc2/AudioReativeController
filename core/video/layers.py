"""Layer compositor — stack visual sources with blend modes.

A composition is a bottom-up list of layers. The base layer supplies the
canvas (normally the clip compositor); each further layer renders its own
RGB frame and is blended in with an opacity that may vary per frame
(trigger envelopes now; audio-driven modulation next).

Scene YAML:

    video:
      layers:
        - source: clips            # base — uses the video: section itself
        - source: solid
          color: [255, 255, 255]
          blend: add               # normal | add | screen | multiply
          triggers:
            snare: {notes: [38, 40], envelope: 0.1}   # flash decay (s)
"""
from __future__ import annotations

from typing import Callable, List, Optional, Sequence
import colorsys
import math
import collections
import time
from pathlib import Path
from scipy.ndimage import affine_transform

import numpy as np

from core.video.matte import LayerMatte, apply_matte

BLENDS = {"normal", "add", "screen", "multiply"}
# every ``source:`` build_compositor knows (the GUI's layer menu reads this)
LAYER_SOURCES = (
    "clips", "solid", "cells", "veils", "flame", "eyes", "mouths", "ossicone", "ferrofluid", "chladni",
    "orbiters", "particles", "feedback", "rgb_noise", "drops", "cast", "shadertoy", "sandlines",
    "shockwave", "slitscan", "grain", "echoes", "rgb_split", "mandelbox", "mandelbulb",
    "julia", "cubes", "chord_color", "transition", "flame_lens", "datamosh",
    "time_map", "kaleido_canon", "pixel_sort", "nebulabrot", "deep_zoom", "flythrough", "meters", "footage",
    "blender", "glyph_ticker", "ink", "murmuration", "mud", "refracta", "jellyfish", "spinor", "burn", "foam", "flight", "liquid", "group",
)


def draw_line_numpy(img: np.ndarray, x0: float, y0: float, x1: float, y1: float, color: tuple):
    steps = int(max(abs(x1 - x0), abs(y1 - y0)) * 1.5)
    steps = max(2, steps)
    t_vals = np.linspace(0, 1, steps)
    xs = x0 + t_vals * (x1 - x0)
    ys = y0 + t_vals * (y1 - y0)
    H, W = img.shape[:2]
    for x, y in zip(xs, ys):
        ix, iy = int(round(x)), int(round(y))
        if 0 <= ix < W and 0 <= iy < H:
            img[iy, ix] = color


def draw_circle_numpy(img: np.ndarray, cx: float, cy: float, r: float, color: tuple):
    H, W = img.shape[:2]
    x_min = max(0, int(math.floor(cx - r)))
    x_max = min(W - 1, int(math.ceil(cx + r)))
    y_min = max(0, int(math.floor(cy - r)))
    y_max = min(H - 1, int(math.ceil(cy + r)))
    
    if x_max < x_min or y_max < y_min:
        return
        
    yy, xx = np.ogrid[y_min : y_max + 1, x_min : x_max + 1]
    mask = (xx - cx)**2 + (yy - cy)**2 <= r*r
    img[y_min : y_max + 1, x_min : x_max + 1][mask] = color


def scale_rotate_image(img: np.ndarray, scale: float, angle: float) -> np.ndarray:
    H, W, C = img.shape
    cy, cx = (H - 1) / 2.0, (W - 1) / 2.0
    
    cos_a = np.cos(angle)
    sin_a = np.sin(angle)
    
    inv_s = 1.0 / max(1e-4, scale)
    M = np.array([
        [inv_s * cos_a, inv_s * sin_a],
        [-inv_s * sin_a, inv_s * cos_a]
    ])
    
    center = np.array([cy, cx])
    offset = center - M.dot(center)
    
    out = np.empty_like(img)
    for c in range(C):
        out[:, :, c] = affine_transform(
            img[:, :, c],
            matrix=M,
            offset=offset,
            order=1,
            mode='constant',
            cval=0
        )
    return out


def hue_shift_channels(img: np.ndarray, shift: float) -> np.ndarray:
    if shift <= 0.0:
        return img
    r = img[:, :, 0].astype(np.float32)
    g = img[:, :, 1].astype(np.float32)
    b = img[:, :, 2].astype(np.float32)
    
    k = shift % 1.0
    nr = (1.0 - k) * r + k * g
    ng = (1.0 - k) * g + k * b
    nb = (1.0 - k) * b + k * r
    
    out = np.stack([nr, ng, nb], axis=2)
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def blend_frames(base: np.ndarray, top: np.ndarray, mode: str, opacity: float) -> np.ndarray:
    """Blend ``top`` over ``base`` (both HxWx3 uint8) with 0..1 opacity."""
    if opacity <= 0.0:
        return base
    a = base.astype(np.float32)
    b = top.astype(np.float32) * float(min(1.0, opacity))
    if mode == "add":
        out = a + b
    elif mode == "screen":
        out = 255.0 - (255.0 - a) * (255.0 - b) / 255.0
    elif mode == "multiply":
        k = float(min(1.0, opacity))
        out = a * ((1.0 - k) + k * top.astype(np.float32) / 255.0)
    else:  # normal
        k = float(min(1.0, opacity))
        out = a * (1.0 - k) + top.astype(np.float32) * k
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


class EnvelopeOpacity:
    """Opacity from trigger hits: 1.0 at each hit, linear decay over ``dur``."""

    def __init__(self, times: Sequence[float], dur: float = 0.1):
        self.times = np.asarray(sorted(times), dtype=float)
        self.dur = max(1e-3, float(dur))

    def __call__(self, t: float) -> float:
        idx = int(np.searchsorted(self.times, t, side="right")) - 1
        if idx < 0:
            return 0.0
        dt = t - float(self.times[idx])
        return max(0.0, 1.0 - dt / self.dur)


class SolidLayer:
    """Constant-color frame; pair with EnvelopeOpacity for drum flashes."""

    def __init__(self, width: int, height: int, color=(255, 255, 255)):
        self._frame = np.empty((height, width, 3), dtype=np.uint8)
        self._frame[:] = np.asarray(color, dtype=np.uint8)

    def frame_at(self, t: float) -> np.ndarray:
        return self._frame


class Compositor:
    """Bottom-up layer stack. First layer is the base canvas.

    Set ``profile = {}`` to have ``frame_at`` add up, per layer, the seconds spent on its own
    work, on blending its result in and on its mask; ``profile_report(frames)`` prints them.

    Hybrid: blends and masks run on the GPU (core/video/gpu_compose.py) when there is one,
    the frame moving between CPU and GPU only when a layer needs the other side; layers keep
    taking and giving numpy frames. ``use_gpu``: None picks by itself, False keeps it all
    in numpy (the reference the GPU passes are checked against).

    A layer can also work on the GPU side, and then its picture never leaves it: with
    ``on_gpu`` true, a source's ``frame_gpu(t, g)`` returns a texture (``g.texture()``,
    rows in numpy's order) and a post-op's ``process_gpu(frame, t, g)`` takes the ``Frame``
    below and returns a ``Frame`` (the same one when it leaves the picture alone).
    """

    def __init__(self, use_gpu: Optional[bool] = None):
        self._layers: List[tuple] = []
        self.names: List[str] = []           # one per layer, for the profile
        self.profile: Optional[dict] = None
        self.use_gpu = use_gpu
        self._g = None                        # GpuComposer, made at the first frame
        self.size: Optional[tuple] = None     # (width, height) of the render, when known

    def add(self, source, blend: str = "normal",
            opacity: Optional[Callable[[float], float]] = None, matte=None) -> None:
        """``matte(t)`` (H×W×1, 0..1; see core/video/matte.py) keeps the layer's result only
        where it is, the picture below showing elsewhere."""
        if blend not in BLENDS:
            raise ValueError(f"unknown blend {blend!r}; expected {sorted(BLENDS)}")
        if not self._layers and hasattr(source, "process"):
            raise ValueError("a post-op cannot be the base layer")
        if not self._layers and matte is not None:
            raise ValueError("the base layer cannot have a mask (there is nothing below it)")
        self._layers.append((source, blend, opacity, matte))
        self.names.append(type(source).__name__)

    def __len__(self) -> int:
        return len(self._layers)

    def _spent(self, k: int, part: str, since: float) -> float:
        now = time.perf_counter()
        row = self.profile.setdefault(k, {"work": 0.0, "blend": 0.0, "mask": 0.0})
        row[part] += now - since
        return now

    def _gpu(self, shape):
        """The GPU composer for frames of ``shape``, or None when the stack stays in numpy."""
        if self.use_gpu is False or len(self._layers) < 2:
            return None
        W, H = self.size or (shape[1], shape[0])
        if self._g is None or (self._g.W, self._g.H) != (W, H):
            try:
                from core.video.gpu_compose import GpuComposer
                self._g = GpuComposer(W, H)
            except Exception:
                if self.use_gpu:                  # asked for explicitly: say why not
                    raise
                self.use_gpu = False
                return None
        return self._g

    def frame_at(self, t: float) -> np.ndarray:
        if not self._layers:
            raise RuntimeError("compositor has no layers")
        prof = self.profile is not None
        clock = time.perf_counter() if prof else 0.0
        base = self._layers[0][0].frame_at(t)
        if prof:
            clock = self._spent(0, "work", clock)
        g = self._gpu(base.shape)
        if g is not None:
            return self._frame_at_gpu(g, base, t, clock)
        out = base
        for k, (src, blend, opacity, matte) in enumerate(self._layers[1:], 1):
            below = out
            op = 1.0 if opacity is None else float(opacity(t))
            if hasattr(src, "process"):
                # post-op: transforms the composite built so far (a ``bars:`` window gates it)
                if op <= 0.0:
                    if hasattr(src, "observe"):         # a post-op with memory keeps watching while gated
                        src.observe(out, t)
                    if prof:
                        clock = self._spent(k, "work", clock)
                    continue
                done = src.process(out, t)
                if prof:
                    clock = self._spent(k, "work", clock)
                out = done if op >= 1.0 else blend_frames(out, done, "normal", op)
            else:
                if op <= 0.0:
                    continue
                # a source that paints itself with what lies below (``frame_at_over``) sees the composite so far
                top = src.frame_at_over(out, t) if hasattr(src, "frame_at_over") else src.frame_at(t)
                if prof:
                    clock = self._spent(k, "work", clock)
                if top is not None:
                    out = blend_frames(out, top, blend, op)
            if prof:
                clock = self._spent(k, "blend", clock)
            if matte is not None and out is not below:
                out = apply_matte(below, out, matte(t))
                if prof:
                    clock = self._spent(k, "mask", clock)
        return out

    def _frame_at_gpu(self, g, base: np.ndarray, t: float, clock: float) -> np.ndarray:
        from core.video.gpu_compose import Frame
        prof = self.profile is not None
        g.begin()
        out = Frame(g, cpu=base)
        for k, (src, blend, opacity, matte) in enumerate(self._layers[1:], 1):
            below = out
            op = 1.0 if opacity is None else float(opacity(t))
            on_gpu = getattr(src, "on_gpu", False)
            if hasattr(src, "process"):
                if op <= 0.0:
                    if hasattr(src, "observe"):         # a post-op with memory keeps watching while gated
                        src.observe(out.cpu(), t)
                    if prof:
                        clock = self._spent(k, "work", clock)
                    continue
                if on_gpu:
                    done = src.process_gpu(out, t, g)
                    changed = done is not out
                else:
                    given = out.cpu()
                    done = src.process(given, t)
                    changed = done is not given         # a post-op at rest hands the frame back
                    done = Frame(g, cpu=done)
                if prof:
                    clock = self._spent(k, "work", clock)
                if changed:
                    out = done if op >= 1.0 else Frame(g, tex=g.blend(below.tex(), done.tex(), "normal", op))
            else:
                if op <= 0.0:
                    continue
                if on_gpu:
                    top = src.frame_gpu(t, g)
                else:
                    top = src.frame_at_over(out.cpu(), t) if hasattr(src, "frame_at_over") else src.frame_at(t)
                    top = None if top is None else g.upload(top)
                if prof:
                    clock = self._spent(k, "work", clock)
                if top is not None:
                    out = Frame(g, tex=g.blend(below.tex(), top, blend, op))
            if prof:
                clock = self._spent(k, "blend", clock)
            if matte is not None and out is not below:
                m = g.matte(matte.selection(t), matte.grow, matte.feather, matte.where == "outside")
                out = Frame(g, tex=g.apply(below.tex(), out.tex(), m))
                if prof:
                    clock = self._spent(k, "mask", clock)
        moved = g.moving
        result = out.cpu()
        if prof:
            self._spent(-1, "work", clock)              # waiting for the GPU and the last download
            self.profile["moving"] = self.profile.get("moving", 0.0) + (g.moving - moved)
        return result

    def profile_report(self, frames: int) -> str:
        """Mean milliseconds per frame, per layer, from ``profile``."""
        lines = [f"  {'layer':32s} {'work':>8s} {'blend':>8s} {'mask':>8s} {'total':>8s}   (ms/frame)"]
        grand = 0.0
        for k, name in enumerate(self.names):
            row = (self.profile or {}).get(k) or {"work": 0.0, "blend": 0.0, "mask": 0.0}
            ms = [1000.0 * row[p] / max(1, frames) for p in ("work", "blend", "mask")]
            grand += sum(ms)
            lines.append(f"  {k}:{name:30s} {ms[0]:8.1f} {ms[1]:8.1f} {ms[2]:8.1f} {sum(ms):8.1f}")
        if self.profile and -1 in self.profile:
            ms = 1000.0 * self.profile[-1]["work"] / max(1, frames)
            grand += ms
            lines.append(f"  {'GPU finish + download':32s} {ms:8.1f}")
        if self._g is not None:
            lines.append(f"  (frames moved CPU<->GPU: {self._g.uploads / max(1, frames):.1f} up, "
                         f"{self._g.downloads / max(1, frames):.1f} down per frame, "
                         f"{1000.0 * self._g.moving / max(1, frames):.1f} ms)")
        lines.append(f"  {'layers, all':32s} {'':8s} {'':8s} {'':8s} {grand:8.1f}")
        return "\n".join(lines)


def _layer_events(spec: dict, notes: Sequence, onset_loader=None, grid=None) -> list:
    """The events behind a layer trigger, sorted by time: MIDI ``notes``, audio
    ``audio`` onsets or a transcription's ``score`` (same spec shape as composer
    triggers; score events are snapped onto ``grid`` the same way)."""
    if "audio" in spec:
        if onset_loader is None:
            from core.video.composer import _default_onset_loader
            onset_loader = _default_onset_loader
        src = onset_loader(spec)
    elif "score" in spec:
        from core.video.composer import _default_score_loader
        src = _default_score_loader(spec, grid)
        if "notes" in spec:
            wanted = set(spec["notes"])
            src = [n for n in src if n.pitch in wanted]
    else:
        from core.rhythm import select_notes
        src = select_notes(notes, spec)
    min_vel = int(spec.get("min_velocity", 0))
    return sorted((n for n in src if n.velocity >= min_vel), key=lambda n: n.time)


class BarWindow:
    """Opacity from the song's form: 1 inside the listed bars, 0 outside.

        bars: [[2, 21], [36, 51]]     # DAW bar numbers, inclusive
        fade_in: 1                    # bars the layer takes to come up (inside the window)
        fade_out: 2                   # bars it takes to go down (inside the window)
        mute: [[9, 12]]               # bars it is hidden in (the opposite: any layer, e.g. a
                                      # character cut by its REAPER cues, kept in sync)

    Works on every layer, post-ops included; the grid answers where the bars are,
    so meter changes are honoured.
    """

    def __init__(self, spec: dict, grid):
        if grid is None:
            raise ValueError("bars: needs a rhythm grid (render with --midi)")
        bars = spec["bars"]
        bars = [bars] if bars and not isinstance(bars[0], (list, tuple)) else bars
        self.spans = []
        for first, last in bars:
            t0, t1 = grid.bar_start(int(first) - 1), grid.bar_start(int(last))
            up = float(spec.get("fade_in", 0)) * (grid.bar_start(int(first)) - t0)
            down = float(spec.get("fade_out", 0)) * (t1 - grid.bar_start(int(last) - 1))
            self.spans.append((t0, t1, up, down))

    def __call__(self, t: float) -> float:
        for t0, t1, up, down in self.spans:
            if t0 <= t < t1:
                k = 1.0
                if up > 0:
                    k = min(k, (t - t0) / up)
                if down > 0:
                    k = min(k, (t1 - t) / down)
                return max(0.0, min(1.0, k))
        return 0.0


def _needs_canvas(spec: dict, built) -> bool:
    """Whether the stack's first layer needs black under it: it comes and goes (by bars, a
    mute, an opacity under 1), it is an FX, or it is masked. Otherwise it fills every frame
    and is the base itself, as it always was."""
    op = spec.get("opacity")
    return bool(hasattr(built, "process") or "bars" in spec or spec.get("mute") or spec.get("mask")
                or (op is not None and not (isinstance(op, (int, float)) and op >= 1)))


class BlackCanvas:
    """Black: what a bar with nothing in it shows. It lies under the stack when its first
    layer comes and goes by bars (or is an FX, or is masked), so that layer obeys them too."""

    def __init__(self, width: int, height: int):
        self.W, self.H = width, height

    def frame_at(self, t: float) -> np.ndarray:
        return np.zeros((self.H, self.W, 3), np.uint8)       # a fresh one: what is over it may write


class BlockCuts:
    """The cut schedule of a scene without a clip montage: a cut where a block of the
    background begins (a layer's ``bars:`` window, a clip block); with none, every bar. Its
    ``cut_times`` stands in for the montage's (``ClipComposer.cut_times``)."""

    def __init__(self, layers: list, grid):
        from core import arrangement as arr
        self.grid = grid
        firsts = set()
        for spec in layers or []:
            if not isinstance(spec, dict) or spec.get("enabled", True) is False or arr.kind_of(spec) == arr.FX:
                continue
            firsts.update(b.first for b in arr.windows_of(spec) + arr.blocks_of(spec))
        self.firsts = sorted(b for b in firsts if b > 1)
        self.every_bar = not self.firsts

    def cut_times(self, until: float) -> np.ndarray:
        if self.grid is None:
            return np.zeros(0)
        cuts, bar = [], 1
        while True:
            t = float(self.grid.bar_start(bar))
            if t > until or (not self.every_bar and bar + 1 > self.firsts[-1]):
                break
            if self.every_bar or bar + 1 in self.firsts:          # bar_start(bar): bar number bar + 1
                cuts.append(t)
            bar += 1
        return np.unique(np.round(cuts, 6))


def _feature(feats: dict, path: str, default: float = 0.0) -> float:
    """``"stems.piano"`` -> ``feats["stems"]["piano"]`` (a number, or ``default``)."""
    node = feats
    for key in path.split("."):
        if not isinstance(node, dict) or key not in node:
            return default
        node = node[key]
    try:
        return float(node)
    except (TypeError, ValueError):
        return default


def _source_features(how: dict, features_at, grid):
    """The features a feature or relative knob reads: the song's, or ``audio``'s (a file's own,
    core.feature_bank, at the grid's fps)."""
    audio = how.get("audio")
    if not audio:
        return features_at
    from core.feature_bank import features_of
    return features_of(str(audio), int(getattr(grid, "fps", 0) or 24))


class _Glided:
    """``raw(t)`` followed with ``attack`` seconds up and ``release`` seconds down (one pole),
    stepped on a fixed grid of ``hz`` from a few time constants back, so a frame's value is
    the same whatever was asked before it (a seek, a preview, the render)."""

    def __init__(self, raw: Callable[[float], float], attack: float, release: float, hz: int = 60):
        self.raw, self.hz = raw, hz
        self.up, self.down = max(0.0, attack), max(0.0, release)
        self.warm = max(1, math.ceil(6.0 * max(self.up, self.down) * hz))
        self.k, self.v = None, 0.0

    def _step(self, v: float, x: float, dt: float) -> float:
        tau = self.up if x > v else self.down
        return x if tau <= 0 else v + (x - v) * (1.0 - math.exp(-dt / tau))

    def __call__(self, t: float) -> float:
        kt = math.floor(t * self.hz)
        if self.k is None or kt < self.k or kt - self.k > self.warm:
            self.k = kt - self.warm
            self.v = float(self.raw(max(0.0, self.k / self.hz)))
        while self.k < kt:
            self.k += 1
            self.v = self._step(self.v, float(self.raw(self.k / self.hz)), 1.0 / self.hz)
        return self._step(self.v, float(self.raw(t)), t - kt / self.hz)


class _PitchFollower:
    """The pitch class of the latest note of a trigger spec (``None`` before the first)."""

    def __init__(self, spec, notes, onset_loader=None, grid=None):
        events = _layer_events(spec, notes, onset_loader, grid) if spec else []
        self.times = np.array([e.time for e in events], dtype=float)
        self.pitches = [int(e.pitch) % 12 for e in events]

    def __call__(self, t: float):
        i = int(np.searchsorted(self.times, t, side="right")) - 1
        return self.pitches[i] if i >= 0 else None


def _layer_hits(spec: dict, notes: Sequence, onset_loader=None, grid=None) -> list:
    """Hit times for a layer trigger (see ``_layer_events``)."""
    return [n.time for n in _layer_events(spec, notes, onset_loader, grid)]


class CellsLayer:
    """8-bit cells (core.cells) rendered per frame and nearest-upscaled.

    ``features_at(t) -> dict`` supplies audio controls (chroma/flux/...);
    ``mitosis`` trigger spec (notes or audio) splits cells on hits.
    """

    def __init__(self, spec: dict, notes: Sequence, width: int, height: int,
                 fps: int, features_at=None, onset_loader=None):
        from core.cells import CellSystem
        self.sys = CellSystem(
            n_base=int(spec.get("n_base", 12)),
            n_max=int(spec.get("n_max", 48)),
            grid=int(spec.get("resolution", 160)),
            seed=spec.get("seed"),
        )
        self.features_at = features_at
        self.fps = fps
        self.W, self.H = width, height
        mit = spec.get("mitosis") or {}
        self.hits = sorted(_layer_hits(mit, notes, onset_loader)) if mit else []
        self._ptr = 0

    def frame_at(self, t: float) -> np.ndarray:
        while self._ptr < len(self.hits) and self.hits[self._ptr] <= t:
            self.sys.mitosis()
            self._ptr += 1
        controls = (self.features_at(t) if self.features_at else None) or {}
        self.sys.step(1.0 / self.fps, controls)
        img = self.sys.render()
        g = img.shape[0]
        iy = np.arange(self.H) * g // self.H
        ix = np.arange(self.W) * g // self.W
        return img[iy][:, ix]


class JuliaLayer:
    """Audio-driven Julia set (core.fractal), nearest-upscaled.

    ``zoom_pulse`` and ``invert`` trigger specs (notes or audio) drive
    envelopes: kick sucks the camera in, snare flips the palette.
    """

    def __init__(self, spec: dict, notes: Sequence, width: int, height: int,
                 fps: int, features_at=None, onset_loader=None):
        from core.fractal import JuliaSystem
        self.sys = JuliaSystem(grid=int(spec.get("resolution", 256)),
                               iters=int(spec.get("iters", 48)),
                               aspect=height / width)
        self.features_at = features_at
        self.fps = fps
        self.W, self.H = width, height
        def env(key, default_dur):
            tspec = spec.get(key) or {}
            if not tspec:
                return None
            hits = _layer_hits(tspec, notes, onset_loader)
            return EnvelopeOpacity(hits, tspec.get("envelope", default_dur))
        self._zoom = env("zoom_pulse", 0.25)
        self._invert = env("invert", 0.1)

    def frame_at(self, t: float) -> np.ndarray:
        controls = (self.features_at(t) if self.features_at else None) or {}
        self.sys.step(1.0 / self.fps, controls)
        img = self.sys.render(
            zoom=self._zoom(t) if self._zoom else 0.0,
            invert=self._invert(t) if self._invert else 0.0,
        )
        gh, gw = img.shape[:2]
        iy = np.arange(self.H) * gh // self.H
        ix = np.arange(self.W) * gw // self.W
        return img[iy][:, ix]


class MandelbulbLayer:
    """GPU ray-marched Mandelbulb (core.mandelbulb) at native resolution."""

    def __init__(self, spec: dict, notes: Sequence, width: int, height: int,
                 fps: int, features_at=None, onset_loader=None):
        from core.mandelbulb import MandelbulbSystem
        self.sys = MandelbulbSystem(width, height,
                                    supersample=int(spec.get("supersample", 2)))
        self.features_at = features_at
        self.fps = fps
        tspec = spec.get("zoom_pulse") or {}
        self._zoom = (EnvelopeOpacity(_layer_hits(tspec, notes, onset_loader),
                                      tspec.get("envelope", 0.3))
                      if tspec else None)

    def frame_at(self, t: float) -> np.ndarray:
        controls = (self.features_at(t) if self.features_at else None) or {}
        self.sys.step(1.0 / self.fps, controls)
        return self.sys.render(zoom=self._zoom(t) if self._zoom else 0.0)


class MandelboxLayer:
    """Infinite-zoom KIFS (core.mandelbox); loop period locked to bars."""

    def __init__(self, spec: dict, notes: Sequence, width: int, height: int,
                 fps: int, features_at=None, onset_loader=None, grid=None):
        from core.mandelbox import MandelboxSystem
        self.sys = MandelboxSystem(width, height,
                                   supersample=int(spec.get("supersample", 2)))
        self.sys.hue_spread = float(spec.get("hue_spread", 0.35))
        self.features_at = features_at
        self.fps = fps
        if grid is not None:
            self.loop_s = float(spec.get("loop_bars", 4)) * grid.bar_duration
        else:
            self.loop_s = float(spec.get("loop_seconds", 8.0))
        tspec = spec.get("zoom_pulse") or {}
        self._pulse = (EnvelopeOpacity(_layer_hits(tspec, notes, onset_loader),
                                       tspec.get("envelope", 0.3))
                       if tspec else None)

    def frame_at(self, t: float) -> np.ndarray:
        controls = (self.features_at(t) if self.features_at else None) or {}
        self.sys.step(1.0 / self.fps, controls)
        return self.sys.render(phase=(t / self.loop_s) % 1.0,
                               pulse=self._pulse(t) if self._pulse else 0.0)


class VeilsLayer:
    """A luminous mist that breathes with the sound (``core/veils``), for music
    with no attacks to follow. CPU only.

        - source: veils
          detail: 0.5            # fraction of the output size the mist is computed at
          seed: 7
          hue: 0.8               # colour when there is no harmony to follow (0..1)
          brightness: 1.0
          harmony:               # optional: the chord sets the colour
            score: input/song/sheetsage
            snap: auto           # as in composer triggers
            bloom: 1.5           # seconds the glow of a chord change lasts
          ripples:               # optional: a ring per hit
            notes: [36]

    Loudness, swell, tremolo, noisiness and percussive come from
    ``features['texture']``; without it the mist just drifts at half light.
    """

    def __init__(self, spec: dict, notes: Sequence, width: int, height: int,
                 fps: int, features_at=None, onset_loader=None, grid=None):
        from core.veils import VeilsSystem
        self.fps = fps
        self.features_at = features_at
        self.sys = VeilsSystem(width, height, seed=int(spec.get("seed", 0)),
                               detail=float(spec.get("detail", 0.5)),
                               hue=float(spec.get("hue", 0.8)),
                               brightness=float(spec.get("brightness", 1.0)))
        hspec = spec.get("harmony")
        self._chords = _layer_events(hspec, notes, onset_loader, grid) if hspec else []
        self._chord_times = np.array([e.time for e in self._chords], dtype=float)
        self._bloom = (EnvelopeOpacity(list(self._chord_times), float(hspec.get("bloom", 1.5)))
                       if hspec else None)
        rspec = spec.get("ripples")
        self._ripples = np.array(_layer_hits(rspec, notes, onset_loader, grid), dtype=float) if rspec else np.zeros(0)
        self._smooth: dict = {}
        self._last_t: Optional[float] = None

    @staticmethod
    def hue_of_root(root: int) -> float:
        """Roots a fifth apart sit next to each other on the wheel, so the usual
        chord moves are short glides rather than jumps across the spectrum."""
        return ((int(root) * 7) % 12) / 12.0

    def _lowpass(self, name: str, value: float, dt: float, tau: float) -> float:
        prev = self._smooth.get(name, value)
        prev += (value - prev) * (1 - math.exp(-dt / tau)) if dt > 0 else 0.0
        self._smooth[name] = prev
        return prev

    def frame_at(self, t: float) -> np.ndarray:
        dt = 1.0 / self.fps if self._last_t is None else min(0.1, max(0.0, t - self._last_t))
        self._last_t = t
        tex = (self.features_at(t) or {}).get("texture", {}) if self.features_at else {}
        controls = {
            "loudness":      self._lowpass("loudness", tex.get("loudness", 0.5), dt, 0.20),
            "swell":         self._lowpass("swell", tex.get("swell", 0.0), dt, 0.30),
            "tremolo_depth": self._lowpass("tremolo_depth", tex.get("tremolo_depth", 0.0), dt, 0.50),
            "tremolo_rate":  self._lowpass("tremolo_rate", tex.get("tremolo_rate", 0.0), dt, 0.50),
            "noisiness":     self._lowpass("noisiness", tex.get("noisiness", 0.0), dt, 0.30),
            "percussive":    self._lowpass("percussive", tex.get("percussive", 0.0), dt, 0.30),
        }
        target_hue = None
        if len(self._chords):
            i = int(np.searchsorted(self._chord_times, t, side="right")) - 1
            if i >= 0:
                target_hue = self.hue_of_root(self._chords[i].pitch)
        ages = t - self._ripples[(self._ripples <= t) & (self._ripples > t - 2.0)] if len(self._ripples) else ()
        return self.sys.render(dt, target_hue=target_hue,
                               bloom=self._bloom(t) if self._bloom else 0.0,
                               ripple_ages=ages, **controls)


GESTURES = ("punch", "twist", "sizzle", "ring")


def _parse_gestures(specs, notes, onset_loader=None, grid=None, who="layer") -> list:
    """``hits:`` of a layer -> [(gesture, hit times, envelope seconds)]."""
    out = []
    for g in specs or []:
        if g.get("gesture") not in GESTURES:
            raise ValueError(f"{who}: unknown gesture {g.get('gesture')!r} (use one of {GESTURES})")
        out.append((g["gesture"], np.array(_layer_hits(g, notes, onset_loader, grid), dtype=float),
                    max(1e-3, float(g.get("envelope", 0.1)))))
    return out


def _gestures_at(gestures, t: float) -> dict:
    """Full strength on the frame of the hit, linear decay; a twist alternates sides hit by hit."""
    out = {"punch": 0.0, "twist": 0.0, "sizzle": 0.0, "ring_ages": []}
    for gesture, times, dur in gestures:
        i = int(np.searchsorted(times, t, side="right")) - 1
        if i < 0:
            continue
        if gesture == "ring":
            out["ring_ages"] += [t - h for h in times[max(0, i - 3):i + 1] if t - h < 1.0]
            # a wave is born small at the centre: a short punch gives it an attack to see
            out["punch"] = max(out["punch"], 0.6 * max(0.0, 1.0 - (t - times[i]) / 0.08))
            continue
        env = max(0.0, 1.0 - (t - times[i]) / dur)
        if gesture == "twist":
            env = env if i % 2 == 0 else -env
            out["twist"] = env if abs(env) > abs(out["twist"]) else out["twist"]
        else:
            out[gesture] = max(out[gesture], env)
    return out


class ChladniLayer:
    """Sand on a vibrating plate (``core/chladni``): the chord picks the figure,
    the loudness shakes the sand onto it, a hit throws it off again. CPU only.

        - source: chladni
          grains: 120000
          seed: 3
          root: 10               # chord root before the first change (0 = C … 11 = B)
          modes: {10: [1, 2]}    # optional: your own figure (n, m) for a root
          fineness: [0.8, 1.5]   # figure scale from the darkest to the brightest sound
          pour: 25               # seconds of full-level sound until all the sand is on the plate
          harmony:               # optional: chord changes (as in composer triggers)
            score: input/song/sheetsage
            snap: auto
            bloom: 1.5
          jolt: {notes: [36], envelope: 0.25}    # optional: hits that really scatter the sand (slow)
          hits:                  # optional: one instant gesture per drum voice
            - {notes: [36], gesture: punch, envelope: 0.10}     # punch | twist | sizzle | ring
            - {notes: [40], gesture: sizzle, envelope: 0.09}

    Reads ``features['texture']`` (loudness, swell, harmonic_change, noisiness,
    tremolo, percussive) and ``features['centroid']``.
    """
    GESTURES = GESTURES                  # its hits: rows (the module's gestures; the GUIs list them)

    CENTROID_RANGE = (0.02, 0.25)     # fraction of Nyquist mapped onto ``fineness`` (log scale)

    def __init__(self, spec: dict, notes: Sequence, width: int, height: int,
                 fps: int, features_at=None, onset_loader=None, grid=None):
        from core.chladni import MODES, ChladniSystem
        self.fps = fps
        self.features_at = features_at
        self._table = {r: MODES[(r * 7) % 12] for r in range(12)}
        self._table.update({int(k) % 12: (float(v[0]), float(v[1]))
                            for k, v in (spec.get("modes") or {}).items()})
        self._root = int(spec.get("root", 0)) % 12
        self._follow_hue = "hue" not in spec
        self.sys = ChladniSystem(width, height, seed=int(spec.get("seed", 0)),
                                 grains=int(spec.get("grains", 120_000)),
                                 modes=self._table[self._root],
                                 hue=float(spec.get("hue", VeilsLayer.hue_of_root(self._root))),
                                 brightness=float(spec.get("brightness", 1.0)))
        lo, hi = spec.get("fineness", (1.0, 1.0))
        self._fineness = (float(lo), float(hi))
        self._pour_s = float(spec.get("pour", 0.0))
        self._poured = 0.0 if self._pour_s > 0 else 1.0
        hspec = spec.get("harmony")
        self._chords = _layer_events(hspec, notes, onset_loader, grid) if hspec else []
        self._chord_times = np.array([e.time for e in self._chords], dtype=float)
        self._bloom = (EnvelopeOpacity(list(self._chord_times), float(hspec.get("bloom", 1.5)))
                       if hspec else None)
        jspec = spec.get("jolt")
        self._jolt = (EnvelopeOpacity(_layer_hits(jspec, notes, onset_loader, grid),
                                      float(jspec.get("envelope", 0.25))) if jspec else None)
        self._gestures = _parse_gestures(spec.get("hits"), notes, onset_loader, grid, who="chladni")
        self._level_from = spec.get("level_from")          # e.g. "stems.piano" instead of the mix loudness
        self._level_gain = float(spec.get("level_gain", 1.0))
        self._smooth: dict = {}
        self._last_t: Optional[float] = None

    def _lowpass(self, name: str, value: float, dt: float, tau: float) -> float:
        prev = self._smooth.get(name, value)
        prev += (value - prev) * (1 - math.exp(-dt / tau)) if dt > 0 else 0.0
        self._smooth[name] = prev
        return prev

    def frame_at(self, t: float) -> np.ndarray:
        dt = 1.0 / self.fps if self._last_t is None else min(0.1, max(0.0, t - self._last_t))
        self._last_t = t
        feats = (self.features_at(t) or {}) if self.features_at else {}
        tex = feats.get("texture", {})
        loud = self._lowpass("loudness", tex.get("loudness", 0.5), dt, 0.20)
        perc = self._lowpass("percussive", tex.get("percussive", 0.0), dt, 0.15)
        # loudness arrives on a dB scale; the useful part of it is the top two thirds
        level = float(np.clip((loud - 0.25) / 0.65, 0.0, 1.0)) ** 1.3
        if self._level_from:
            level = float(np.clip(self._level_gain * self._lowpass(
                "level_from", _feature(feats, self._level_from), dt, 0.25), 0.0, 1.0))
        self._poured = min(1.0, self._poured + dt * level / self._pour_s) if self._pour_s > 0 else 1.0

        c_lo, c_hi = self.CENTROID_RANGE
        cen = float(np.clip(feats.get("centroid", c_lo) or c_lo, c_lo, c_hi))
        bright = self._lowpass("bright", math.log(cen / c_lo) / math.log(c_hi / c_lo), dt, 2.5)
        fineness = self._fineness[0] + (self._fineness[1] - self._fineness[0]) * bright

        root = self._root
        if len(self._chords):
            i = int(np.searchsorted(self._chord_times, t, side="right")) - 1
            if i >= 0:
                root = int(self._chords[i].pitch) % 12
        return self.sys.render(
            dt, level=min(1.0, level + 0.3 * perc), modes=self._table[root], fineness=fineness,
            harmonic_change=self._lowpass("harmonic_change", tex.get("harmonic_change", 0.0), dt, 0.5),
            swell=self._lowpass("swell", tex.get("swell", 0.0), dt, 0.30),
            jolt=self._jolt(t) if self._jolt else 0.0,
            noisiness=self._lowpass("noisiness", tex.get("noisiness", 0.0), dt, 0.30),
            tremolo_depth=self._lowpass("tremolo_depth", tex.get("tremolo_depth", 0.0), dt, 0.50),
            tremolo_rate=self._lowpass("tremolo_rate", tex.get("tremolo_rate", 0.0), dt, 0.50),
            target_hue=VeilsLayer.hue_of_root(root) if self._follow_hue else None,
            bloom=self._bloom(t) if self._bloom else 0.0, pour=self._poured,
            **_gestures_at(self._gestures, t))


class FlameLayer:
    """A fractal flame (``core/flame``) turned by the music. GPU (moderngl compute);
    falls back to a grainier CPU render when no 4.3 context can be had.

        - source: flame
          genome: {random: 5}    # or {xforms: [{affine: [a,b,c,d,e,f], variations: {swirl: 1}, ...}]}
          symmetry: 1            # rotational symmetry order
          samples: 6             # millions of points per frame
          supersample: 2
          backend: auto          # auto | gpu | cpu
          spin: 0.02             # turns per second the xforms rotate at full level
          pose: 0.25             # how far a chord change re-poses the figure (0 = colour only)
          root: 10               # chord root before the first change
          harmony: {score: input/song/sheetsage, snap: auto, bloom: 1.5}
          hits:                  # instant gestures, as in ``chladni``
            - {notes: [36], gesture: punch, envelope: 0.10}
          paint: under           # colour every point with the layers below it (a video):
          paint_mix: 0.9         # the figure becomes a kaleidoscope of that picture
          paint_gain: 5          # undo a dimming solid below: the mandala shows the video at full colour
          estimator: 0           # flam3's density estimation (GPU): blur up to this many pixels where
          estimator_curve: 1.2   # the points are sparse, narrowing where dense (0: off; try 4)
          weights:               # optional: an xform's weight follows the music (by index from 0; any knob,
            0: {adsr: {track: organ}, gain: 3, bias: 0.2}     # see the shadertoy layer's uniforms), so
            1: {hits: {track: kick}, envelope: 0.4, gain: 3, bias: 0.3}   # the arrangement reshapes it

    Loudness drives the light and the speed, swell the zoom, harmonic change makes
    the figure wander; the chord sets the palette and the pose.
    """
    GESTURES = GESTURES                  # its hits: rows (the module's gestures; the GUIs list them)

    def __init__(self, spec: dict, notes: Sequence, width: int, height: int,
                 fps: int, features_at=None, onset_loader=None, grid=None):
        from core.flame import FlameSystem, Genome
        self.fps = fps
        self.features_at = features_at
        genome = Genome.from_spec(spec.get("genome") or {"random": 5}).with_symmetry(int(spec.get("symmetry", 1)))
        self._base_weights = [x.weight for x in genome.xforms]
        wspec = spec.get("weights") or {}
        bad = [k for k in wspec if not (0 <= int(k) < len(genome.xforms))]
        if bad:
            raise ValueError(f"flame: weights for xforms {bad}, but the genome has {len(genome.xforms)} (0..)")
        self._weights = {int(k): _music_knob(f"weight {k}", how, notes, features_at, onset_loader, grid)
                         for k, how in wspec.items()}
        self.sys = FlameSystem(width, height, genome, seed=int(spec.get("seed", 0)),
                               samples=float(spec.get("samples", 6.0)),
                               supersample=int(spec.get("supersample", 2)),
                               backend=str(spec.get("backend", "auto")),
                               exposure=float(spec.get("exposure", 3.0)),
                               white=float(spec.get("white", 40.0)), gamma=float(spec.get("gamma", 2.4)),
                               centered=int(spec.get("symmetry", 1)) > 1,
                               estimator=float(spec.get("estimator", 0.0)),
                               estimator_curve=float(spec.get("estimator_curve", 1.2)))
        self._spin = float(spec.get("spin", 0.02))
        self._pose_amount = float(spec.get("pose", 0.25))
        self._root = int(spec.get("root", 0)) % 12
        hspec = spec.get("harmony")
        self._chords = _layer_events(hspec, notes, onset_loader, grid) if hspec else []
        self._chord_times = np.array([e.time for e in self._chords], dtype=float)
        self._bloom = (EnvelopeOpacity(list(self._chord_times), float(hspec.get("bloom", 1.5)))
                       if hspec else None)
        self._gestures = _parse_gestures(spec.get("hits"), notes, onset_loader, grid, who="flame")
        self._hue_notes = _PitchFollower(spec.get("hue_notes"), notes, onset_loader, grid)
        if spec.get("paint") not in (None, "under"):
            raise ValueError(f"flame: paint must be 'under', got {spec.get('paint')!r}")
        self._paint_mix = float(spec.get("paint_mix", 1.0)) if spec.get("paint") == "under" else 0.0
        self._paint_gain = float(spec.get("paint_gain", 1.0))
        self._under = None
        self._pose_notes = _PitchFollower(spec.get("pose_notes"), notes, onset_loader, grid)
        self._glide = float(spec.get("glide", 1.2))
        self._level_from = spec.get("level_from")
        self._level_gain = float(spec.get("level_gain", 1.0))
        self._smooth: dict = {}
        self._last_t: Optional[float] = None
        self.phase = 0.0
        self.breath = 0.0
        self.hue = float(spec.get("hue", VeilsLayer.hue_of_root(self._root)))
        self._follow_hue = "hue" not in spec
        self.pose = self._pose_of(self._root)

    def _pose_of(self, root: int) -> float:
        return 2 * math.pi * self._pose_amount * VeilsLayer.hue_of_root(root)

    def _lowpass(self, name: str, value: float, dt: float, tau: float) -> float:
        prev = self._smooth.get(name, value)
        prev += (value - prev) * (1 - math.exp(-dt / tau)) if dt > 0 else 0.0
        self._smooth[name] = prev
        return prev

    def frame_at_over(self, under: np.ndarray, t: float) -> np.ndarray:
        self._under = under if self._paint_mix > 0 else None
        return self.frame_at(t)

    def frame_at(self, t: float) -> np.ndarray:
        dt = 1.0 / self.fps if self._last_t is None else min(0.1, max(0.0, t - self._last_t))
        self._last_t = t
        feats = (self.features_at(t) or {}) if self.features_at else {}
        tex = feats.get("texture", {})
        loud = self._lowpass("loudness", tex.get("loudness", 0.5), dt, 0.20)
        level = float(np.clip((loud - 0.25) / 0.65, 0.0, 1.0)) ** 1.3
        if self._level_from:
            level = float(np.clip(self._level_gain * self._lowpass(
                "level_from", _feature(feats, self._level_from), dt, 0.25), 0.0, 1.0))
        change = self._lowpass("harmonic_change", tex.get("harmonic_change", 0.0), dt, 0.5)
        swell = self._lowpass("swell", tex.get("swell", 0.0), dt, 0.30)
        self.phase += dt * (2 * math.pi * self._spin * (0.25 + 0.75 * level) + 0.35 * change)
        self.breath += dt * (0.35 * swell - self.breath / 6.0)
        self.breath = float(np.clip(self.breath, -0.4, 0.4))

        root = self._root
        if len(self._chords):
            i = int(np.searchsorted(self._chord_times, t, side="right")) - 1
            if i >= 0:
                root = int(self._chords[i].pitch) % 12
        glide = 1 - math.exp(-dt / self._glide)
        pose_root = self._pose_notes(t)                    # a track's notes beat the chord
        hue_root = self._hue_notes(t)
        self.pose += (self._pose_of(root if pose_root is None else pose_root) - self.pose) * glide
        if self._follow_hue or hue_root is not None:
            root = root if hue_root is None else hue_root
            gap = ((VeilsLayer.hue_of_root(root) - self.hue + 0.5) % 1.0) - 0.5
            self.hue = (self.hue + gap * glide) % 1.0
        for k, f in self._weights.items():                 # the arrangement reshapes the flame
            self.sys.genome.xforms[k].weight = self._base_weights[k] * max(0.0, float(f(t)))
        return self.sys.render(dt, phase=self.phase, pose=self.pose, hue=self.hue, level=level,
                               zoom=math.exp(self.breath), bloom=self._bloom(t) if self._bloom else 0.0,
                               paint=self._under, paint_mix=self._paint_mix, paint_gain=self._paint_gain,
                               **_gestures_at(self._gestures, t))


class EyesLayer:
    """A Voronoi wall of eyes in patches of skin (``core/eyes``, GPU) that follows a gaze.

        - source: eyes
          rows: 5                # eyes down the height (about 9 across at 16:9)
          seed: 3
          supersample: 2
          variety: 0.45          # whose skins: 0 all the same light one, 1 all the skins there are
          depth: 0.9             # how far in front of the wall the gaze point floats (bigger = eyes look straighter)
          hue: 0.55              # iris colour (0..1 round the wheel); a ``harmony:`` block lets the chord choose it,
          iris_hues: [0.08, 0.6] # ... mapped onto real iris colours: amber -> green -> blue
          pupil_from: texture.loudness   # what dilates the pupils (0..1): a feature or any knob
          wander: 0.15           # how far the gaze drifts on its own (frame height units)
          pores: 1.0             # how deep the skin's pores and creases are (0 smooth, 1 as skin, 3 rough)
          scatter: 1.0           # how far light travels inside the skin (0 clay, 1 flesh, 3 wax)
          light: 1.0             # how lit the wall is
          camera: {from: 60, keys: [...]}   # flies over the wall, which then has no end (core/flight.py; an eye is
                                 # about 1 across, the wall z = 0); the eyes look at the camera
          hits:                  # gestures: saccade (gaze jumps) | dilate | blink
            - {track: snare, gesture: saccade}
            - {track: kick, gesture: dilate, envelope: 0.25}
            - {track: lead, gesture: blink, envelope: 0.20}

    depth, hue, pupil_from, wander, pores, scatter and light are knobs (``_knob``): a number, or something in the
    music that moves them; rows, seed, variety and supersample are fixed (the wall is laid out once).
    """

    GESTURES = ("saccade", "dilate", "blink")

    def __init__(self, spec: dict, notes: Sequence, width: int, height: int,
                 fps: int, features_at=None, onset_loader=None, grid=None):
        from core.eyes import EyesSystem
        from core.flight import Flight
        self.fps = fps
        self.features_at = features_at
        self.sys = EyesSystem(width, height, rows=float(spec.get("rows", 5)), seed=int(spec.get("seed", 0)),
                              supersample=int(spec.get("supersample", 2)),   # depth: a knob, each frame
                              variety=float(spec.get("variety", 0.45)))
        self.aspect = width / height
        knob = lambda key, default: _music_knob(key, spec.get(key, default), notes, features_at,  # noqa: E731
                                                onset_loader, grid)
        self._pupil_from = knob("pupil_from", "texture.loudness")
        lo, hi = spec.get("iris_hues", (0.08, 0.6))
        self._iris_hues = (float(lo), float(hi))
        self._wander = knob("wander", 0.15)
        self._flight = Flight(spec["camera"], grid) if spec.get("camera") else None
        self._depth = knob("depth", 0.9)
        self._light = knob("light", 1.0)
        self._pores = knob("pores", 1.0)
        self._scatter = knob("scatter", 1.0)
        self._hue = knob("hue", 0.55)
        self._rng = np.random.default_rng(int(spec.get("seed", 0)))
        hspec = spec.get("harmony")
        self._chords = _layer_events(hspec, notes, onset_loader, grid) if hspec else []
        self._chord_times = np.array([e.time for e in self._chords], dtype=float)
        self._gestures = []
        for g in spec.get("hits") or []:
            if g.get("gesture") not in self.GESTURES:
                raise ValueError(f"eyes: unknown gesture {g.get('gesture')!r} (use one of {self.GESTURES})")
            self._gestures.append((g["gesture"], np.array(_layer_hits(g, notes, onset_loader, grid), dtype=float),
                                   max(1e-3, float(g.get("envelope", 0.2)))))
        sacc = [t for g, t, _ in self._gestures if g == "saccade"]
        self._saccades = np.sort(np.concatenate(sacc)) if sacc else np.zeros(0)
        self._n_sacc = 0
        self._target = np.zeros(2)
        self._gaze = np.zeros(2)
        self._smooth: dict = {}
        self._last_t: Optional[float] = None
        self.hue = None

    def _lowpass(self, name, value, dt, tau):
        prev = self._smooth.get(name, value)
        prev += (value - prev) * (1 - math.exp(-dt / tau)) if dt > 0 else 0.0
        self._smooth[name] = prev
        return prev

    def frame_at(self, t: float) -> np.ndarray:
        dt = 1.0 / self.fps if self._last_t is None else min(0.1, max(0.0, t - self._last_t))
        self._last_t = t
        pupil = self._lowpass("pupil", float(self._pupil_from(t)), dt, 0.15)
        dilate = blink = 0.0
        for gesture, times, dur in self._gestures:
            i = int(np.searchsorted(times, t, side="right")) - 1
            if i < 0:
                continue
            age = t - times[i]
            if gesture == "dilate":
                dilate = max(dilate, max(0.0, 1.0 - age / dur))
            elif gesture == "blink" and age < dur:
                blink = max(blink, math.sin(math.pi * age / dur))
        n_sacc = int(np.searchsorted(self._saccades, t, side="right"))
        if n_sacc != self._n_sacc:                                        # the gaze jumps somewhere new
            self._n_sacc = n_sacc
            self._target = self._rng.uniform(-1, 1, 2) * np.array([self.aspect * 0.8, 0.7])
        # slow drift around the target
        drift = float(self._wander(t)) * np.array([math.sin(0.37 * t), math.sin(0.23 * t + 1.0)])
        self._gaze += (self._target + drift - self._gaze) * (1 - math.exp(-dt / 0.06))
        hue = float(self._hue(t))
        if self.hue is None or not len(self._chords):
            self.hue = hue
        i = int(np.searchsorted(self._chord_times, t, side="right")) - 1 if len(self._chords) else -1
        if i >= 0:                                                        # the chord chooses it
            lo, hi = self._iris_hues
            target_hue = lo + (hi - lo) * VeilsLayer.hue_of_root(self._chords[i].pitch)
            self.hue += (target_hue - self.hue) * (1 - math.exp(-dt / 1.2))
        self.sys.depth = float(self._depth(t))
        self.sys.pores, self.sys.scatter = float(self._pores(t)), float(self._scatter(t))
        # an eye does not teleport: it gets to its own new place in 60 ms, as the shared gaze does
        settle = min(1.0, (t - self._saccades[n_sacc - 1]) / 0.06) if n_sacc else 1.0
        return self.sys.render(t, gaze=tuple(self._gaze), saccade=n_sacc, settle=settle,
                               pupil=min(1.0, 0.15 + 0.5 * pupil + 0.6 * dilate), blink=blink, hue=self.hue,
                               light=float(self._light(t)), view=self._flight(t) if self._flight else None)


class MouthsLayer:
    """A Voronoi wall of singing mouths (``core/mouths``, GPU), the companion of ``eyes``.

        - source: mouths
          rows: 5
          seed: 3
          supersample: 2
          voice: stems_output/<hash>/demucs/<song>_(Vocals)_htdemucs_6s.flac
                                 # the vocal stem: its level and F1 drop the jaw, its F2
                                 # spreads the lips ("i") or rounds them ("u"); see core/voice
          jaw_from: stems.vocals # without ``voice:``, what opens the mouths (0..1): a feature or any knob
          tint: 0.0              # how bruised the lips are (0..1); a ``harmony:`` block lets the chord choose it
          variety: 0.45          # whose skins: 0 all the same light one, 1 all the skins there are
          pores: 1.0             # how deep the skin's pores and creases are (0 smooth, 1 as skin, 3 rough)
          scatter: 1.0           # how far light travels inside the skin (0 clay, 1 flesh, 3 wax)
          light: 1.0             # how lit the wall is
          harmony: {score: input/song/sheetsage, snap: auto}   # the chord bruises the lips
          hits:                  # gestures: clench (teeth bared) | tremble | gasp (jaw drops)
            - {track: snare, gesture: clench, envelope: 0.2}
            - {track: kick, gesture: tremble, envelope: 0.15}

    jaw_from, tint, pores, scatter and light are knobs (``_knob``): a number, or something in the
    music that moves them; rows, seed, variety and supersample are fixed (the wall is laid out once).
    """

    GESTURES = ("clench", "tremble", "gasp")

    def __init__(self, spec: dict, notes: Sequence, width: int, height: int,
                 fps: int, features_at=None, onset_loader=None, grid=None):
        from core.mouths import MouthsSystem
        self.fps = fps
        self.features_at = features_at
        self.sys = MouthsSystem(width, height, rows=float(spec.get("rows", 5)), seed=int(spec.get("seed", 0)),
                                supersample=int(spec.get("supersample", 2)), variety=float(spec.get("variety", 0.45)))
        self._voice = None
        if spec.get("voice"):
            from core.voice import read_voice
            self._voice = read_voice(spec["voice"])
        knob = lambda key, default: _music_knob(key, spec.get(key, default), notes, features_at,  # noqa: E731
                                                onset_loader, grid)
        self._jaw_from = knob("jaw_from", "stems.vocals")
        self._tint = knob("tint", 0.0)
        self._pores = knob("pores", 1.0)
        self._scatter = knob("scatter", 1.0)
        self._light = knob("light", 1.0)
        hspec = spec.get("harmony")
        self._chords = _layer_events(hspec, notes, onset_loader, grid) if hspec else []
        self._chord_times = np.array([e.time for e in self._chords], dtype=float)
        self._gestures = []
        for g in spec.get("hits") or []:
            if g.get("gesture") not in self.GESTURES:
                raise ValueError(f"mouths: unknown gesture {g.get('gesture')!r} (use one of {self.GESTURES})")
            self._gestures.append((g["gesture"], np.array(_layer_hits(g, notes, onset_loader, grid), dtype=float),
                                   max(1e-3, float(g.get("envelope", 0.2)))))
        self._smooth: dict = {}
        self._last_t: Optional[float] = None
        self.tint = None

    def _lowpass(self, name, value, dt, tau):
        prev = self._smooth.get(name, value)
        prev += (value - prev) * (1 - math.exp(-dt / tau)) if dt > 0 else 0.0
        self._smooth[name] = prev
        return prev

    def frame_at(self, t: float) -> np.ndarray:
        dt = 1.0 / self.fps if self._last_t is None else min(0.1, max(0.0, t - self._last_t))
        self._last_t = t
        if self._voice is not None:
            jaw, spread, _ = self._voice.at(t)
        else:
            jaw, spread = float(self._jaw_from(t)), 0.0
        # the jaw drops fast and closes a little slower, as a real one does
        tau = 0.025 if jaw > self._smooth.get("jaw", 0.0) else 0.05
        jaw = self._lowpass("jaw", jaw, dt, tau)
        spread = self._lowpass("spread", spread, dt, 0.06)
        clench = tremble = gasp = 0.0
        for gesture, times, dur in self._gestures:
            i = int(np.searchsorted(times, t, side="right")) - 1
            if i < 0:
                continue
            k = max(0.0, 1.0 - (t - times[i]) / dur)
            if gesture == "clench":
                clench = max(clench, k)
            elif gesture == "tremble":
                tremble = max(tremble, k)
            else:
                gasp = max(gasp, math.sin(math.pi * min(1.0, (t - times[i]) / dur)))
        tint = float(self._tint(t))
        if self.tint is None or not len(self._chords):
            self.tint = tint
        i = int(np.searchsorted(self._chord_times, t, side="right")) - 1 if len(self._chords) else -1
        if i >= 0:                                                        # the chord chooses it
            target = VeilsLayer.hue_of_root(self._chords[i].pitch)
            self.tint += (target - self.tint) * (1 - math.exp(-dt / 1.2))
        self.sys.pores, self.sys.scatter = float(self._pores(t)), float(self._scatter(t))
        return self.sys.render(t, jaw=max(jaw, 0.9 * gasp), spread=spread * (1.0 - gasp), clench=clench,
                               tremble=tremble, tint=self.tint, light=float(self._light(t)))


class OssiconeLayer:
    """A biomechanical vertebral column and ribcage erupting through a Voronoi wall of flesh (``core/ossicone``, GPU).

        - source: ossicone
          rows: 5
          seed: 2
          supersample: 2
          groove: 43690          # 0..65535: 16-step bitmask setting which vertebrae grow ribs and dorsal horns
          breath: subbands.bass  # 0..1: how wide the ribcage opens and the spine sways
          arch: 0.0              # 0..1: dorsal arch tension before a strike (e.g. before: {track: snare})
          marrow: 0.0            # 0..1: hue of the bioluminescent spinal cord; a ``harmony:`` block lets the chord choose it
          light: 1.0             # how lit the wall is (0..2)
          harmony: {score: input/song/sheetsage, snap: auto}   # the chord colours the spinal marrow
          hits:                  # gestures: strike (ribs lash) | pulse (cord shockwave) | shiver (bone tremor)
            - {track: snare, gesture: strike, envelope: 0.22}
            - {track: kick, gesture: pulse, envelope: 0.25}

    groove, breath, arch, marrow and light are knobs (``_knob``): a number, or something in the
    music that moves them; rows, seed and supersample are fixed.
    """

    GESTURES = ("strike", "pulse", "shiver")

    def __init__(self, spec: dict, notes: Sequence, width: int, height: int,
                 fps: int, features_at=None, onset_loader=None, grid=None):
        from core.ossicone import OssiconeSystem
        self.fps = fps
        self.features_at = features_at
        self.sys = OssiconeSystem(width, height, rows=float(spec.get("rows", 5)), seed=int(spec.get("seed", 0)),
                                  supersample=int(spec.get("supersample", 2)))
        knob = lambda key, default: _music_knob(key, spec.get(key, default), notes, features_at,  # noqa: E731
                                                onset_loader, grid)
        self._groove = knob("groove", 43690.0)
        self._breath = knob("breath", "subbands.bass")
        self._arch = knob("arch", 0.0)
        self._marrow = knob("marrow", 0.0)
        self._light = knob("light", 1.0)
        hspec = spec.get("harmony")
        self._chords = _layer_events(hspec, notes, onset_loader, grid) if hspec else []
        self._chord_times = np.array([e.time for e in self._chords], dtype=float)
        self._gestures = []
        for g in spec.get("hits") or []:
            if g.get("gesture") not in self.GESTURES:
                raise ValueError(f"ossicone: unknown gesture {g.get('gesture')!r} (use one of {self.GESTURES})")
            self._gestures.append((g["gesture"], np.array(_layer_hits(g, notes, onset_loader, grid), dtype=float),
                                   max(1e-3, float(g.get("envelope", 0.22)))))
        self._smooth: dict = {}
        self._last_t: Optional[float] = None
        self.marrow = None

    def _lowpass(self, name, value, dt, tau):
        prev = self._smooth.get(name, value)
        prev += (value - prev) * (1 - math.exp(-dt / tau)) if dt > 0 else 0.0
        self._smooth[name] = prev
        return prev

    def frame_at(self, t: float) -> np.ndarray:
        dt = 1.0 / self.fps if self._last_t is None else min(0.1, max(0.0, t - self._last_t))
        self._last_t = t
        breath = self._lowpass("breath", float(self._breath(t)), dt, 0.045)
        arch = self._lowpass("arch", float(self._arch(t)), dt, 0.035)
        strike = pulse = shiver = 0.0
        for gesture, times, dur in self._gestures:
            i = int(np.searchsorted(times, t, side="right")) - 1
            if i < 0:
                continue
            k = max(0.0, 1.0 - (t - times[i]) / dur)
            if gesture == "strike":
                strike = max(strike, k)
            elif gesture == "pulse":
                pulse = max(pulse, k)
            else:
                shiver = max(shiver, k)
        marrow = float(self._marrow(t))
        if self.marrow is None or not len(self._chords):
            self.marrow = marrow
        i = int(np.searchsorted(self._chord_times, t, side="right")) - 1 if len(self._chords) else -1
        if i >= 0:
            target = VeilsLayer.hue_of_root(self._chords[i].pitch)
            self.marrow += (target - self.marrow) * (1 - math.exp(-dt / 1.0))
        return self.sys.render(t, groove=float(self._groove(t)), breath=breath, arch=arch,
                               strike=strike, pulse=pulse, shiver=shiver, marrow=self.marrow,
                               light=float(self._light(t)))


class FerrofluidLayer:
    """A pool of ferrofluid under magnets (``core/ferrofluid``, GPU): the music is the field.

        - source: ferrofluid
          supersample: 2
          level_from: subbands.bass   # the steady pull of every magnet (0..1): the low end
          base: 0.25                  # pull that is always there, so the pool never goes flat
          magnets:                    # up to 4; each can answer to its own part of the song
            - {track: kick, at: [0, 0.35], strength: 1.0, pulse: 1.0}
            - {track: snare, at: [-1.0, 0.8], strength: 0.6, pulse: 0.8}
            - {at: [1.1, 1.4], strength: 0.4}          # no trigger: only the steady pull
          spring: {freq: 2.5, damping: 0.3}           # how a pulse rings: spikes shoot up and wobble back
          harmony: {score: input/song/sheetsage, snap: auto}   # each chord turns the spike lattice
          spin: 0.02                  # slow turn of the lattice (radians per second)
          light_hue: 0.05             # tint of the side strip lights ...
          light_sat: 0.0              # ... 0 keeps the studio white
    """

    def __init__(self, spec: dict, notes: Sequence, width: int, height: int,
                 fps: int, features_at=None, onset_loader=None, grid=None):
        from core.ferrofluid import MAX_MAGNETS, FerrofluidSystem
        self.fps = fps
        self.features_at = features_at
        self.sys = FerrofluidSystem(width, height, supersample=int(spec.get("supersample", 2)),
                                    spacing=float(spec.get("spacing", 0.11)))
        self._level_from = spec.get("level_from", "subbands.bass")
        self._base = float(spec.get("base", 0.25))
        mspecs = spec.get("magnets") or [{"at": [0.0, 0.35]}]
        if len(mspecs) > MAX_MAGNETS:
            raise ValueError(f"ferrofluid: at most {MAX_MAGNETS} magnets")
        self._magnets = []
        for m in mspecs:
            trig = {k: v for k, v in m.items() if k not in ("at", "strength", "pulse")}
            hits = _layer_events(trig, notes, onset_loader, grid) if trig else []
            self._magnets.append({
                "at": tuple(float(c) for c in m.get("at", (0.0, 0.35))),
                "strength": float(m.get("strength", 1.0)), "pulse": float(m.get("pulse", 1.0)),
                "times": np.array([e.time for e in hits], dtype=float),
                "vel": np.array([e.velocity / 127.0 for e in hits], dtype=float),
                "x": 0.0, "v": 0.0, "n": 0})
        spring = spec.get("spring") or {}
        self._omega = 2 * math.pi * float(spring.get("freq", 2.5))
        self._zeta = float(spring.get("damping", 0.3))
        hspec = spec.get("harmony")
        self._chords = _layer_events(hspec, notes, onset_loader, grid) if hspec else []
        self._chord_times = np.array([e.time for e in self._chords], dtype=float)
        self._spin = float(spec.get("spin", 0.02))
        self._hue = float(spec.get("light_hue", 0.05))
        self._sat = float(spec.get("light_sat", 0.0))
        self._angle = 0.0
        self._level: Optional[float] = None
        self._last_t: Optional[float] = None

    def _ring(self, m: dict, t: float, dt: float) -> float:
        """Kick the magnet's spring with every hit up to ``t`` and let it ring for ``dt``."""
        n = int(np.searchsorted(m["times"], t, side="right"))
        if n < m["n"] or self._last_t is None:           # first frame, or time went back: start fresh,
            m["x"] = m["v"] = 0.0                         # hearing only the hits of this frame
            m["n"] = int(np.searchsorted(m["times"], t - dt, side="right"))
        if n >= m["n"]:
            for i in range(m["n"], n):
                m["v"] += m["pulse"] * m["vel"][i] * self._omega * 0.8
        m["n"] = n
        steps = max(1, int(math.ceil(dt * 240)))         # semi-implicit Euler, stable at 240 Hz
        h = dt / steps
        for _ in range(steps):
            m["v"] += (-self._omega ** 2 * m["x"] - 2 * self._zeta * self._omega * m["v"]) * h
            m["x"] += m["v"] * h
        return m["x"]

    def frame_at(self, t: float) -> np.ndarray:
        dt = 1.0 / self.fps if self._last_t is None else min(0.1, max(0.0, t - self._last_t))
        feats = (self.features_at(t) or {}) if self.features_at else {}
        level = _feature(feats, self._level_from, 0.0)
        self._level = level if self._level is None else self._level + (level - self._level) * (1 - math.exp(-dt / 0.12))
        mags = []
        for m in self._magnets:
            pull = m["strength"] * (self._base + 2.0 * self._level) + max(-0.3, self._ring(m, t, dt))
            mags.append((m["at"][0], m["at"][1], max(0.0, pull)))
        target = 0.0
        if len(self._chords):
            i = int(np.searchsorted(self._chord_times, t, side="right")) - 1
            if i >= 0:
                target = VeilsLayer.hue_of_root(self._chords[i].pitch) * (math.pi / 3)   # the lattice repeats every 60 degrees
        step = (target - self._angle + math.pi / 6) % (math.pi / 3) - math.pi / 6    # the short way round
        self._angle += step * (1 - math.exp(-dt / 0.8))
        self._last_t = t
        return self.sys.render(t, magnets=mags, rotation=self._angle + self._spin * t, hue=self._hue, sat=self._sat)


class OrbitersLayer:
    """Nested orbiting mandalas (layer source).

    Orbit speed of parents tied to bar_phase + bass, satellites tied to beat_phase + flux.
    Radii are modulated by centroid and flux.
    """

    def __init__(self, spec: dict, notes: Sequence, width: int, height: int,
                 fps: int, features_at=None, onset_loader=None, grid=None):
        self.W, self.H = width, height
        self.fps = fps
        self.features_at = features_at
        self.grid = grid
        self.seed = spec.get("seed", 7)
        self.rng = np.random.default_rng(self.seed)
        self.n_parents = int(spec.get("n_parents", 6))
        self.n_satellites = int(spec.get("n_satellites", 4))
        self.parent_radius_spec = spec.get("parent_radius_spec", "centroid")
        self.satellite_radius_spec = spec.get("satellite_radius_spec", "flux")
        self.grid_res = int(spec.get("resolution", 160))
        
        # Base scale values (as fractions of grid size)
        self.parent_r_base = float(spec.get("parent_r_base", 0.22))
        self.sat_r_base = float(spec.get("sat_r_base", 0.08))
        
        # Angle accumulators for audio-reactive speed
        self.p_angle_accum = 0.0
        self.s_angle_accum = 0.0

    def frame_at(self, t: float) -> np.ndarray:
        g = self.grid_res
        img = np.zeros((g, g, 3), dtype=np.uint8)
        controls = (self.features_at(t) if self.features_at else None) or {}
        
        # Feature inputs
        p_mod = float(controls.get(self.parent_radius_spec, 0.5) or 0.5)
        s_mod = float(controls.get(self.satellite_radius_spec, 0.5) or 0.5)
        
        # Dynamic rotation speed based on bass & flux
        dt = 1.0 / self.fps
        bass = float(controls.get("bass", controls.get("bass_energy", 0.5)) or 0.5)
        flux = float(controls.get("flux", 0.5) or 0.5)
        
        self.p_angle_accum += dt * (1.0 + 8.0 * bass)
        self.s_angle_accum += dt * (2.0 + 12.0 * flux)
        
        # Chroma feature for colors (fallback to all 0.5 if not present)
        chroma = controls.get("chroma", [0.5] * 12)
        if len(chroma) < 12:
            chroma = [0.5] * 12
            
        cx_c, cy_c = g / 2.0, g / 2.0
        
        from core.cells import PALETTE
        
        # Draw connections and nodes
        for i in range(self.n_parents):
            # Map parent to a chroma hue
            p_bin = (i * 12 // self.n_parents) % 12
            p_energy = float(chroma[p_bin])
            
            # Parent color based on chroma
            col_float = PALETTE[p_bin] * (0.35 + 0.65 * p_energy)
            color = tuple(int(c) for c in col_float)
            
            # Parent angle (accumulated + offset) and radius (scaled up modulation)
            p_angle = self.p_angle_accum + (2.0 * math.pi * i / self.n_parents)
            p_r = g * (self.parent_r_base + 0.35 * p_mod)
            
            px = cx_c + p_r * math.cos(p_angle)
            py = cy_c + p_r * math.sin(p_angle)
            
            # Draw line from center to parent (dimmed color)
            draw_line_numpy(img, cx_c, cy_c, px, py, tuple(int(c * 0.25) for c in color))
            
            # Draw satellites
            for j in range(self.n_satellites):
                s_angle = -self.s_angle_accum + (2.0 * math.pi * j / self.n_satellites)
                s_r = g * (self.sat_r_base + 0.15 * s_mod)
                
                sx = px + s_r * math.cos(s_angle)
                sy = py + s_r * math.sin(s_angle)
                
                # Draw line from parent to satellite
                draw_line_numpy(img, px, py, sx, sy, tuple(int(c * 0.45) for c in color))
                
                # Draw satellite circle
                draw_circle_numpy(img, sx, sy, g * 0.02, color)
                
            # Draw parent circle
            draw_circle_numpy(img, px, py, g * 0.035, tuple(int(c * 0.8) for c in color))
            
        # Draw central hub circle
        draw_circle_numpy(img, cx_c, cy_c, g * 0.05, (255, 255, 255))
        
        # Nearest-neighbor upscale to H x W
        iy = np.arange(self.H) * g // self.H
        ix = np.arange(self.W) * g // self.W
        return img[iy][:, ix]


class ParticlesLayer:
    """Unifies ParticleSystem and emits particles from a central rotating mutant polygon.

    Emissions are triggered on MIDI or audio onset triggers. Physics forces (bass, flux)
    continuously deform the simulation.
    """

    def __init__(self, spec: dict, notes: Sequence, width: int, height: int,
                 fps: int, features_at=None, onset_loader=None):
        self.W, self.H = width, height
        self.fps = fps
        self.features_at = features_at
        self.seed = spec.get("seed", 42)
        self.rng = np.random.default_rng(self.seed)
        
        self.grid_res = int(spec.get("resolution", 200))
        self.n_particles = int(spec.get("n_particles", 10000))
        
        # Core particle arrays
        self.pos = self.rng.random((self.n_particles, 2), dtype=np.float32)
        self.vel = (self.rng.random((self.n_particles, 2), dtype=np.float32) - 0.5) * 0.02
        self.life = self.rng.random(self.n_particles, dtype=np.float32)
        self.life_max = self.rng.random(self.n_particles, dtype=np.float32) * 1.5 + 0.5
        self.hue_off = self.rng.random(self.n_particles, dtype=np.float32)
        
        # Central emitter polygon
        self.n_vertices = int(spec.get("n_vertices", 5))
        self.poly_r = float(spec.get("emitter_radius", 0.2)) # fraction of grid
        self.rot_speed = float(spec.get("rotation_speed", 1.5)) # rad/s
        
        # Trigger config
        tspec = spec.get("triggers", {}).get("burst") or spec.get("mitosis") or {}
        self.hits = sorted(_layer_hits(tspec, notes, onset_loader)) if tspec else []
        self.ptr_trigger = 0
        self.burst_qty = int(tspec.get("quantity", 250))
        
        # Current index to cycle through for respawning particles
        self.respawn_idx = 0

    def frame_at(self, t: float) -> np.ndarray:
        g = self.grid_res
        dt = 1.0 / self.fps
        
        # Process trigger hits
        bursts_to_trigger = 0
        while self.ptr_trigger < len(self.hits) and self.hits[self.ptr_trigger] <= t:
            bursts_to_trigger += 1
            self.ptr_trigger += 1
            
        controls = (self.features_at(t) if self.features_at else None) or {}
        
        # Rotate the emitter polygon
        theta = t * self.rot_speed
        
        # Calculate polygon vertices (normalized 0..1 coordinates)
        vertices = []
        for i in range(self.n_vertices):
            angle = theta + 2.0 * math.pi * i / self.n_vertices
            vx = 0.5 + self.poly_r * math.cos(angle)
            vy = 0.5 + self.poly_r * math.sin(angle)
            vertices.append((vx, vy, angle))
            
        # If triggers occurred, respawn particles at vertices and shoot them out
        if bursts_to_trigger > 0 and self.n_vertices > 0:
            qty_per_vertex = max(1, self.burst_qty // self.n_vertices)
            for vx, vy, angle in vertices:
                for _ in range(qty_per_vertex):
                    idx = self.respawn_idx
                    self.pos[idx] = [vx, vy]
                    # Velocity pointing outwards + random spray
                    spray = self.rng.normal(0, 0.05, 2)
                    vel_dir = np.array([math.cos(angle), math.sin(angle)], dtype=np.float32)
                    self.vel[idx] = vel_dir * self.rng.uniform(0.12, 0.28) + spray
                    self.life[idx] = 0.0
                    self.life_max[idx] = self.rng.uniform(0.8, 2.0)
                    self.respawn_idx = (self.respawn_idx + 1) % self.n_particles
                    
        # Update physics
        center = np.array([0.5, 0.5], dtype=np.float32)
        diff = self.pos - center
        dist = np.linalg.norm(diff, axis=1, keepdims=True).clip(1e-6)
        radial = diff / dist
        
        # Audio-reactive continuous forces
        bass = float(controls.get("bass", controls.get("bass_energy", 0.0)) or 0.0)
        flux = float(controls.get("flux", 0.0) or 0.0)
        
        # Bass -> radial explosion from center
        self.vel += radial * (bass * 0.02)
        
        # Flux -> turbulence (noise)
        if flux > 0.05:
            noise = self.rng.random((self.n_particles, 2), dtype=np.float32) - 0.5
            self.vel += noise * (flux * 0.008)
            
        # Attract to center attractor
        to_center = center - self.pos
        self.vel += to_center * 0.02 * dt
        
        # Drag
        self.vel *= 0.90
        
        # Move
        self.pos += self.vel * (dt * 60.0)
        self.pos %= 1.0  # wrap at edges
        
        # Age
        self.life += dt / self.life_max
        
        # Respawn naturally dead particles randomly
        dead = self.life >= 1.0
        n_dead = int(dead.sum())
        if n_dead > 0:
            self.pos[dead] = self.rng.random((n_dead, 2), dtype=np.float32)
            self.vel[dead] = (self.rng.random((n_dead, 2), dtype=np.float32) - 0.5) * 0.01
            self.life[dead] = 0.0
            
        # Draw particles additive buffer
        px = (self.pos[:, 0] * (g - 1)).astype(np.int32)
        py = (self.pos[:, 1] * (g - 1)).astype(np.int32)
        brightness = np.sin(self.life * np.pi).astype(np.float32)
        
        centroid = float(controls.get("centroid", 0.5) or 0.5)
        bar_phase = float(t / 4.0) % 1.0
        
        base_hue = centroid * 0.67
        hue = (base_hue + self.hue_off * 0.25 + bar_phase * 0.08) % 1.0
        
        from core.particles import _hsv_to_rgb_vec
        r_f, g_f, b_f = _hsv_to_rgb_vec(hue, 0.85, brightness)
        
        buf = np.zeros((g, g, 3), dtype=np.float32)
        np.add.at(buf[:, :, 0], (py, px), r_f)
        np.add.at(buf[:, :, 1], (py, px), g_f)
        np.add.at(buf[:, :, 2], (py, px), b_f)
        
        np.clip(buf, 0.0, 1.0, out=buf)
        buf_u8 = (buf * 255).astype(np.uint8)
        
        # Draw the central polygon outline on the buffer
        poly_pts = [(int(vx * g), int(vy * g)) for vx, vy, _ in vertices]
        for i in range(len(poly_pts)):
            x0, y0 = poly_pts[i]
            x1, y1 = poly_pts[(i + 1) % len(poly_pts)]
            draw_line_numpy(buf_u8, x0, y0, x1, y1, (100, 200, 255))
            
        # Nearest-neighbor upscale to output resolution
        iy = np.arange(self.H) * g // self.H
        ix = np.arange(self.W) * g // self.W
        return buf_u8[iy][:, ix]


class FeedbackLayer:
    """Post-op: accumulates feedback by blending the previous frame,

    slightly scaled and rotated, under the current frame.
    """

    def __init__(self, spec: dict, notes: Sequence, fps: int,
                 features_at=None, onset_loader=None):
        self.fps = fps
        self.features_at = features_at
        self.decay = float(spec.get("decay", 0.85))
        self.max_scale = float(spec.get("max_scale", 1.05))
        self.base_scale = float(spec.get("base_scale", 0.96))
        self.max_rotate = float(spec.get("max_rotate", 0.1)) # rad
        self.hue_shift = float(spec.get("hue_shift", 0.0))   # 0..1 per pass: the trail walks round the colour wheel
        
        # Trigger for zoom (e.g. kick)
        zspec = spec.get("zoom_pulse")
        self._zoom_env = (EnvelopeOpacity(_layer_hits(zspec, notes, onset_loader),
                                          zspec.get("envelope", 0.25))
                          if zspec else None)
                          
        # Smooth state for rotation (centroid lowpass)
        self.rot_smooth = 0.0
        self._prev = None

    def process(self, frame: np.ndarray, t: float) -> np.ndarray:
        if self.decay <= 0.0:
            return frame
            
        if self._prev is None or self._prev.shape != frame.shape:
            self._prev = frame.copy()
            return frame
            
        # Compute scale
        if self._zoom_env is not None:
            env_val = self._zoom_env(t)
            scale = self.base_scale + (self.max_scale - self.base_scale) * env_val
        else:
            scale = self.base_scale
            
        # Compute rotation (angle)
        dt = 1.0 / self.fps
        x = 0.5
        if self.features_at is not None:
            feats = self.features_at(t) or {}
            x = float(feats.get("centroid", 0.5) or 0.5)
            
        tau = 0.15
        self.rot_smooth += (x - self.rot_smooth) * (1.0 - math.exp(-dt / tau))
        angle = self.max_rotate * (self.rot_smooth - 0.5)
        
        # Scale and rotate self._prev
        warped = scale_rotate_image(self._prev, scale, angle)
        if self.hue_shift > 0.0:
            warped = hue_shift_channels(warped, self.hue_shift)
        
        # Blend: current frame composed over warped history using screen mode
        out = blend_frames(frame, warped, "screen", self.decay)
        
        # Save output for next iteration
        self._prev = out.copy()
        return out


class GrainLayer:
    """Post-op: film grain, to take the synthetic edge off a render.

        - source: grain
          amount: 0.06           # strength (0..1): standard deviation of the noise, in units of full white
          size: 1.2              # grain radius in output pixels (soft-edged, never square)
          oversample: 2          # the grain is made at this multiple of the output size and averaged down
          color: 0.25            # 0 = monochrome grain, 1 = independent per channel
          seed: 1
          trigger: {track: kick, envelope: 0.2}   # optional: an extra burst on hits
          burst: 0.15            # how much a hit adds
          bars: [[6, 14]]        # optional: only inside these bars (works on every layer)

    The noise is drawn at ``oversample`` times the frame, blurred to the grain size
    and area-averaged down, so each grain is a soft blob rather than a block. It is
    strongest in the mid-tones and fades in the blacks and the whites, as on film.
    Each frame's noise is seeded by (seed, frame), so a render replays.
    """

    def __init__(self, spec: dict, notes: Sequence, fps: int, features_at=None, onset_loader=None, grid=None):
        self.fps = fps
        self.amount = float(spec.get("amount", 0.06))
        self.size = max(0.3, float(spec.get("size", 1.2)))
        self.over = max(1, int(spec.get("oversample", 2)))
        self.color = float(np.clip(spec.get("color", 0.25), 0.0, 1.0))
        self.seed = int(spec.get("seed", 1))
        self.burst = float(spec.get("burst", 0.15))
        tspec = spec.get("trigger")
        self._burst = (EnvelopeOpacity(_layer_hits(tspec, notes, onset_loader, grid), float(tspec.get("envelope", 0.2)))
                       if tspec else None)

    BANK = 12                # grain planes made once; a frame draws one at a random offset

    def _plane(self, H: int, W: int, rng) -> np.ndarray:
        """One unit-variance grain plane, (H, W, 3) float32: oversampled, softened, averaged down."""
        h, w = H * self.over, W * self.over
        planes = 3 if self.color > 0 else 1
        raw = rng.standard_normal((h, w, planes), dtype=np.float32)
        sigma = 0.5 * self.size * self.over
        try:
            import cv2
            soft = cv2.GaussianBlur(raw, (0, 0), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REFLECT)
            soft = soft.reshape(h, w, planes)
        except ImportError:
            from scipy.ndimage import gaussian_filter
            soft = np.stack([gaussian_filter(raw[..., i], sigma, mode="wrap") for i in range(planes)], axis=2)
        if self.over > 1:                                                   # area average down
            soft = soft.reshape(H, self.over, W, self.over, planes).mean(axis=(1, 3))
        soft /= max(1e-6, float(soft.std()))
        if planes == 3:
            mono = soft.mean(axis=2, keepdims=True)
            soft = mono * (1 - self.color) + soft * self.color
            soft /= max(1e-6, float(soft.std()))
            return np.ascontiguousarray(soft)
        return np.ascontiguousarray(np.repeat(soft, 3, axis=2))

    def _noise(self, H: int, W: int, t: float) -> np.ndarray:
        if getattr(self, "_bank_shape", None) != (H, W):
            rng = np.random.default_rng([self.seed, 0xB4A8])
            self._bank = [self._plane(H, W, rng) for _ in range(self.BANK)]
            self._bank_shape = (H, W)
        rng = np.random.default_rng([self.seed, int(round(t * self.fps))])
        plane = self._bank[int(rng.integers(self.BANK))]
        return np.roll(plane, (int(rng.integers(H)), int(rng.integers(W))), axis=(0, 1))

    def process(self, frame: np.ndarray, t: float) -> np.ndarray:
        amount = self.amount + (self.burst * self._burst(t) if self._burst else 0.0)
        if amount <= 0.0:
            return frame
        H, W = frame.shape[:2]
        f = frame.astype(np.float32)
        lum = f.mean(axis=2, keepdims=True) / 255.0
        weight = 1.0 - (2.0 * lum - 1.0) ** 2                              # mid-tones grain most
        out = f + self._noise(H, W, t) * (amount * 255.0) * (0.25 + 0.75 * weight)
        return np.clip(out, 0.0, 255.0).astype(np.uint8)


class RgbNoiseLayer:
    """Post-op: RGB noise the way GIMP/GEGL's ``noise-rgb`` does it — per pixel, no blur.

        - source: rgb_noise
          amount: 0.2            # 0..1; or per channel: red / green / blue
          correlated: true       # true: multiplicative (out = in * (1 + amount * n)) — noise scales
                                 #       with the pixel's light, blacks stay clean; false: additive
          independent: true      # a different draw per channel (colour noise) or one for all three
          linear: true           # work in linear light (sRGB decoded), as GEGL does
          gaussian: true         # gaussian or uniform draws
          seed: 0
          trigger: {track: kick, envelope: 0.2}   # optional: an extra burst on hits
          burst: 0.2
          bars: [[6, 14]]        # optional window

    Each frame's noise is seeded by (seed, frame), so a render replays.
    """

    def __init__(self, spec: dict, notes: Sequence, fps: int, features_at=None, onset_loader=None, grid=None):
        self.fps = fps
        amount = float(spec.get("amount", 0.2))
        self.amount = np.array([float(spec.get(k, amount)) for k in ("red", "green", "blue")], dtype=np.float32)
        self.correlated = bool(spec.get("correlated", True))
        self.independent = bool(spec.get("independent", True))
        self.linear = bool(spec.get("linear", True))
        self.gaussian = bool(spec.get("gaussian", True))
        self.seed = int(spec.get("seed", 0))
        self.burst = float(spec.get("burst", 0.2))
        tspec = spec.get("trigger")
        self._burst = (EnvelopeOpacity(_layer_hits(tspec, notes, onset_loader, grid), float(tspec.get("envelope", 0.2)))
                       if tspec else None)
        x = np.arange(256, dtype=np.float32) / 255.0                        # sRGB -> linear, as a table
        self._to_lin = np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4).astype(np.float32)

    @staticmethod
    def _to_srgb(x: np.ndarray) -> np.ndarray:
        x = np.clip(x, 0.0, 1.0)
        return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)

    def process(self, frame: np.ndarray, t: float) -> np.ndarray:
        gain = 1.0 + (self.burst / max(1e-6, float(self.amount.max())) * self._burst(t) if self._burst else 0.0)
        amt = self.amount * gain
        if amt.max() <= 0.0:
            return frame
        H, W = frame.shape[:2]
        rng = np.random.default_rng([self.seed, int(round(t * self.fps))])
        shape = (H, W, 3) if self.independent else (H, W, 1)
        n = rng.standard_normal(shape, dtype=np.float32) if self.gaussian             else rng.random(shape, dtype=np.float32) * 2.0 - 1.0
        work = self._to_lin[frame] if self.linear else frame.astype(np.float32) / 255.0
        if self.correlated:
            out = work * (1.0 + amt * n)
        else:
            out = work + 0.5 * amt * n                                      # the 0.5 matches GEGL
        out = np.clip(out, 0.0, 1.0)
        if self.linear:
            out = self._to_srgb(out)
        return (out * 255.0 + 0.5).astype(np.uint8)


class SlitScanLayer:
    """Post-op: slit-scan (``core/slitscan``, GPU): each line of the frame is a different moment.

        - source: slitscan
          mode: down                # down | up | right | left | radial | center: where the oldest moment is
          depth: 60                 # frames kept (the longest delay); 60 at 720p is ~170 MB of VRAM
          delay: 4                  # delay (frames) at the far end that is always there
          amount: 30                # extra delay at full ``amount_from``
          amount_from: texture.loudness   # the louder, the deeper the smear
          wave: {track: kick, envelope: 0.5, depth: 25}   # each hit sends a band of the past across
          bars: [[6, 14]]           # optional window; the buffer keeps filling outside it

    Put it after the layers it should bend; it bends everything composited so far.
    """

    def __init__(self, spec: dict, notes: Sequence, width: int, height: int, fps: int,
                 features_at=None, onset_loader=None, grid=None):
        from core.slitscan import SlitScan
        self.fps = fps
        self.features_at = features_at
        self.scan = SlitScan(width, height, depth=int(spec.get("depth", 60)), mode=spec.get("mode", "down"))
        self._delay = float(spec.get("delay", 4.0))
        self._amount = float(spec.get("amount", 30.0))
        self._amount_from = spec.get("amount_from", "texture.loudness")
        wspec = spec.get("wave")
        self._wave_times = np.array(_layer_hits(wspec, notes, onset_loader, grid), dtype=float) if wspec else np.zeros(0)
        self._wave_dur = max(1e-3, float(wspec.get("envelope", 0.5))) if wspec else 1.0
        self._wave_depth = float(wspec.get("depth", 25.0)) if wspec else 0.0
        self._level: Optional[float] = None
        self._last_t: Optional[float] = None

    def observe(self, frame: np.ndarray, t: float) -> None:
        self.scan.push(frame)
        self._last_t = t

    def process(self, frame: np.ndarray, t: float) -> np.ndarray:
        dt = 1.0 / self.fps if self._last_t is None else min(0.1, max(0.0, t - self._last_t))
        self._last_t = t
        feats = (self.features_at(t) or {}) if self.features_at else {}
        level = _feature(feats, self._amount_from, 0.0)
        self._level = level if self._level is None else self._level + (level - self._level) * (1 - math.exp(-dt / 0.2))
        front, depth = -1.0, 0.0
        i = int(np.searchsorted(self._wave_times, t, side="right")) - 1
        if i >= 0 and t - self._wave_times[i] < self._wave_dur:
            age = (t - self._wave_times[i]) / self._wave_dur
            front, depth = age, self._wave_depth * (1.0 - age)
        return self.scan.render(frame, self._delay + self._amount * self._level, front, depth)


class ShockwaveLayer:
    """Post-op: shock waves through a drawing (``core/shockwave``, GPU), the sand's ``ring`` on any image.

        - source: shockwave
          invert: true              # the drawing inside out: ink -> white lines, fills -> dim negatives
          fill: 0.3                 # how much of the (inverted) fills is left
          ink: 1.0                  # how readily a dark stroke counts as a line (higher = more lines)
          rings: {track: piano}     # each note sends a ring out (a chord: rings on top of each other)
          center: middle            # middle | random (each ring from its own point)
          speed: 3.2                # frame heights per second / 2 (the sand's numbers)
          width: 0.12
          push: 0.06                # how far the ring pushes the picture
          life: 0.6                 # seconds a ring lasts
          glow: 1.0                 # how hard the ring lights the lines
          swell: 0.05               # how much a punch enlarges the picture
          split: 0.0                # the ring tears red and blue apart (0 = off, 1 = as far as it pushes)
          scatter: 0.0              # sand: the ring scatters the picture into grains (0 = a clean lens)
          punch: {track: kick-2, envelope: 0.3}   # the picture swells and flashes on a hit
          hue: 0.9                  # colour the rings give the lines; a ``harmony:`` block lets the chord pick it
          sat: 0.75
          seed: 0
    """

    def __init__(self, spec: dict, notes: Sequence, width: int, height: int, fps: int,
                 features_at=None, onset_loader=None, grid=None):
        from core.shockwave import MAX_RINGS, RING_LIFE, RING_PUSH, RING_SPEED, RING_WIDTH, Shockwave
        self.fps = fps
        self.aspect = width / height
        self.wave = Shockwave(width, height, invert=bool(spec.get("invert", True)), fill=float(spec.get("fill", 0.3)),
                              ink=float(spec.get("ink", 1.0)), width_=float(spec.get("width", RING_WIDTH)),
                              push=float(spec.get("push", RING_PUSH)), glow=float(spec.get("glow", 1.0)),
                              swell=float(spec.get("swell", 0.05)), split=float(spec.get("split", 0.0)),
                              scatter=float(spec.get("scatter", 0.0)))
        self._max = MAX_RINGS
        self._speed = float(spec.get("speed", RING_SPEED))
        self._life = max(1e-3, float(spec.get("life", RING_LIFE)))
        center = spec.get("center", "middle")
        if center not in ("middle", "random"):
            raise ValueError(f"shockwave: unknown center {center!r} (use middle or random)")
        rspec = spec.get("rings")
        events = _layer_events(rspec, notes, onset_loader, grid) if rspec else []
        self._times = np.array([e.time for e in events], dtype=float)
        self._vel = np.array([e.velocity / 127.0 for e in events], dtype=float)
        rng = np.random.default_rng(int(spec.get("seed", 0)))
        pts = rng.uniform(-1, 1, (len(events), 2)) * np.array([self.aspect * 0.8, 0.8])
        self._centers = pts if center == "random" else np.zeros((len(events), 2))
        pspec = spec.get("punch")
        self._punch = EnvelopeOpacity(_layer_hits(pspec, notes, onset_loader, grid),
                                      float(pspec.get("envelope", 0.3))) if pspec else None
        hspec = spec.get("harmony")
        self._chords = _layer_events(hspec, notes, onset_loader, grid) if hspec else []
        self._chord_times = np.array([e.time for e in self._chords], dtype=float)
        self.hue = float(spec.get("hue", 0.9))
        self._sat = float(spec.get("sat", 0.75))
        self._last_t: Optional[float] = None

    def process(self, frame: np.ndarray, t: float) -> np.ndarray:
        dt = 1.0 / self.fps if self._last_t is None else min(0.1, max(0.0, t - self._last_t))
        self._last_t = t
        hi = int(np.searchsorted(self._times, t, side="right"))
        lo = int(np.searchsorted(self._times, t - self._life, side="right"))
        rings = []
        for i in range(max(lo, hi - self._max), hi):                 # the youngest rings, if there are too many
            age = t - self._times[i]
            k = 1.0 - age / self._life
            rings.append((self._centers[i, 0], self._centers[i, 1], age * self._speed,
                          k * (0.4 + 0.6 * self._vel[i])))
        if len(self._chords):
            i = int(np.searchsorted(self._chord_times, t, side="right")) - 1
            if i >= 0:
                target = VeilsLayer.hue_of_root(self._chords[i].pitch)
                step = (target - self.hue + 0.5) % 1.0 - 0.5             # round the colour wheel the short way
                self.hue += step * (1 - math.exp(-dt / 1.2))
        punch = float(self._punch(t)) if self._punch else 0.0
        return self.wave.render(frame, rings, punch=punch, hue=self.hue, sat=self._sat,
                                frame_index=int(round(t * self.fps)))


class SandLinesLayer:
    """Post-op: the white outlines of the picture become sand, and shock waves scatter it (``core/sandlines``, GPU).

    The picture goes away: the drawing is inverted (its ink turns white), its contrast
    stretched, and what is near white becomes white sand on black. Once a bar (the
    first frame of the bar's clip) the sand is given the new drawing and travels to its
    lines. Rings run out through the sand, colour it and throw it out and up; it flies,
    falls, slides to a stop, and the humming plate brings it back to the lines.

        - source: sandlines
          white: 0.8                # how near white (after inverting and stretching) a pixel must be to be sand
          grains: 200000
          rings: {track: piano}     # each note sends a ring out
          center: middle            # middle | random (each ring from its own point)
          speed: 3.2                # how fast a ring runs (frame heights / 2 per second)
          width: 0.12
          life: 0.6                 # seconds a ring lasts
          push: 1.2                 # the speed a ring throws the sand outwards with (frame heights / 2 per second)
          lift: 2.5                 # ... and up into the air
          gravity: 22               # how fast it falls back
          friction: 3.0             # how soon it stops sliding on the plate
          bounce: 0.3               # how much of its fall it bounces back
          pull: 3.0                 # how strongly the plate brings it back to its lines (0: it stays scattered)
          travel: 2.5               # the fastest it creeps back (frame heights / 2 per second)
          cool: 0.8                 # seconds a heated grain takes to turn white again
          jump: {track: kick-2}     # each hit makes the whole plate hop
          jump_gain: 1.0
          size: 1.5                 # a grain, in pixels at 720p
          bright: 0.35              # how bright a grain is (lines are many grains)
          glow: 0.25
          hue: 0.9                  # the colour the rings give the sand; ``harmony:`` lets the chord pick it
          sat: 0.75
          harmony: {score: input/song/sheetsage, snap: auto}
          cut: 40                   # without a rhythm grid: a picture change this big is a new drawing
          seed: 0
    """

    def __init__(self, spec: dict, notes: Sequence, width: int, height: int, fps: int,
                 features_at=None, onset_loader=None, grid=None):
        from core.sandlines import MAX_RINGS, SandLines
        from core.shockwave import RING_LIFE, RING_SPEED, RING_WIDTH
        self.fps = fps
        self.aspect = width / height
        self.grid = grid
        self.sand = SandLines(width, height, grains=int(spec.get("grains", 200_000)), seed=int(spec.get("seed", 0)),
                              white=float(spec.get("white", 0.8)), push=float(spec.get("push", 1.2)),
                              lift=float(spec.get("lift", 2.5)), width_=float(spec.get("width", RING_WIDTH)),
                              ring_speed=float(spec.get("speed", RING_SPEED)),
                              gravity=float(spec.get("gravity", 22.0)), friction=float(spec.get("friction", 3.0)),
                              bounce=float(spec.get("bounce", 0.3)), pull=float(spec.get("pull", 3.0)),
                              travel=float(spec.get("travel", 2.5)), cool=float(spec.get("cool", 0.8)),
                              size=float(spec.get("size", 1.5)), bright=float(spec.get("bright", 0.35)),
                              glow=float(spec.get("glow", 0.25)))
        self._max = MAX_RINGS
        self._speed = float(spec.get("speed", RING_SPEED))
        self._life = max(1e-3, float(spec.get("life", RING_LIFE)))
        center = spec.get("center", "middle")
        if center not in ("middle", "random"):
            raise ValueError(f"sandlines: unknown center {center!r} (use middle or random)")
        rspec = spec.get("rings")
        events = _layer_events(rspec, notes, onset_loader, grid) if rspec else []
        self._times = np.array([e.time for e in events], dtype=float)
        self._vel = np.array([e.velocity / 127.0 for e in events], dtype=float)
        rng = np.random.default_rng(int(spec.get("seed", 0)))
        pts = rng.uniform(-1, 1, (len(events), 2)) * np.array([self.aspect * 0.8, 0.8])
        self._centers = pts if center == "random" else np.zeros((len(events), 2))
        jspec = spec.get("jump")
        jumps = _layer_events(jspec, notes, onset_loader, grid) if jspec else []
        self._jump_times = np.array([e.time for e in jumps], dtype=float)
        self._jump_vel = np.array([e.velocity / 127.0 for e in jumps], dtype=float)
        self._jump_gain = float(spec.get("jump_gain", 1.0))
        hspec = spec.get("harmony")
        self._chords = _layer_events(hspec, notes, onset_loader, grid) if hspec else []
        self._chord_times = np.array([e.time for e in self._chords], dtype=float)
        self.hue = float(spec.get("hue", 0.9))
        self._sat = float(spec.get("sat", 0.75))
        self._cut = float(spec.get("cut", 40))
        self._bar: Optional[int] = None
        self._prev: Optional[np.ndarray] = None
        self._last_t: Optional[float] = None

    def _bar_of(self, t: float) -> Optional[int]:
        g = self.grid
        if g is None:
            return None
        db = getattr(g, "downbeats", None)
        if db is not None and len(db) > 0:
            return max(0, int(np.searchsorted(db, t, side="right")) - 1)
        return int((t - g.start_offset) // g.bar_duration)

    def process(self, frame: np.ndarray, t: float) -> np.ndarray:
        first = self._last_t is None
        dt = 1.0 / self.fps if first else min(0.1, max(0.0, t - self._last_t))
        lo = t - 1.0 / self.fps if first else self._last_t     # first frame: only its own hits
        self._last_t = t
        # a new drawing: the first frame of each bar (its clip's first frame), or a cut
        bar = self._bar_of(t)
        small = frame[::16, ::16].astype(np.int16)
        if bar is not None:
            new = bar != self._bar
            self._bar = bar
        else:
            new = self._prev is None or np.abs(small - self._prev).mean() > self._cut
        self._prev = small
        if new:
            self.sand.lines(frame, bar if bar is not None else int(round(t * self.fps)))
        for i in range(int(np.searchsorted(self._jump_times, lo, side="right")),
                       int(np.searchsorted(self._jump_times, t, side="right"))):
            self.sand.jump(self._jump_gain * (0.4 + 0.6 * self._jump_vel[i]))
        hi = int(np.searchsorted(self._times, t, side="right"))
        low = int(np.searchsorted(self._times, t - self._life, side="right"))
        rings = []
        for i in range(max(low, hi - self._max), hi):
            age = t - self._times[i]
            rings.append((self._centers[i, 0], self._centers[i, 1], age * self._speed,
                          (1.0 - age / self._life) * (0.4 + 0.6 * self._vel[i])))
        if len(self._chords):
            i = int(np.searchsorted(self._chord_times, t, side="right")) - 1
            if i >= 0:
                target = VeilsLayer.hue_of_root(self._chords[i].pitch)
                step = (target - self.hue + 0.5) % 1.0 - 0.5
                self.hue += step * (1 - math.exp(-dt / 1.2))
        return self.sand.render(dt, rings, hue=self.hue, sat=self._sat)


def _chord_part(part: str, root: int, quality: str, tones: tuple, tone: int = 0, key: int = 0) -> float:
    """One number about a chord (see ``_music_knob``'s ``chord:``); ``key`` the tonic, for fifths."""
    if part == "root":
        return float(root)
    if part == "fifths":
        # a fifth is 7 semitones and 7 * 7 = 49 is 1 (mod 12), so 7 * (root - key) counts the
        # steps round the circle of fifths; -6..5, the tritone at -6
        return float((7 * (root - key) + 6) % 12 - 6)
    if part == "tone":
        return float(tones[tone % len(tones)])
    if part == "size":
        return float(len(tones))
    steps = {(p - root) % 12 for p in tones}
    if part == "mode":
        return 1.0 if 4 in steps else 0.0 if 3 in steps else 0.5
    # tension: nothing for a plain major or minor triad; dim/aug and sus add some, each
    # note past the triad a quarter more
    odd = 0.5 if (6 in steps or 8 in steps) else 0.25 if quality.startswith("sus") else 0.0
    return float(min(1.0, odd + 0.25 * max(0, len(tones) - 3)))


STRUCK_PARTS = ("notes", "size", "since", "count", "level", "pitch", "has")


def pack_chord(pitches) -> float:
    """Up to four MIDI pitches as one number a shader can take in a float uniform: the lowest
    (0..127) + 128 x the step up to the next (1..31 semitones, 0: no more notes) + 4096 x the
    next step + 131072 x the last. 0: no notes. Of more than four, octave doublings in the middle
    go first, then the notes under the top one."""
    ps = sorted({int(p) for p in pitches})
    while len(ps) > 4:
        inner = [p for p in ps[1:-1] if any(q != p and (q - p) % 12 == 0 for q in ps)]
        ps.remove(inner[-1] if inner else ps[-2])
    if not ps:
        return 0.0
    steps = [min(31, b - a) for a, b in zip(ps, ps[1:])] + [0, 0, 0]
    return float(max(1, min(127, ps[0])) + 128 * steps[0] + 4096 * steps[1] + 131072 * steps[2])


def _struck_chords(name: str, spec: dict, notes: Sequence, onset_loader, grid, within: float) -> list:
    """(time, end, pitches) of each chord a trigger strikes: its notes starting within ``within``
    seconds of each other, and those already sounding that are held through; a score's chords are
    voiced upwards from the root in the octave under middle C."""
    if "score" in spec:
        from core.score.sheetsage_reader import parse_chord
        from core.video.composer import load_score
        out = []
        for span in load_score(spec, grid).chords:
            root, _, tones = parse_chord(span.label)
            if root is not None:
                out.append((span.start, span.end, [48 + root + (p - root) % 12 for p in tones]))
        return out
    if "audio" in spec:
        raise ValueError(f"uniform {name!r}: struck needs notes (a MIDI track or a score), not audio")
    events = _layer_events(spec, notes, onset_loader, grid)
    end = lambda e: e.time + max(float(getattr(e, "duration", 0.0) or 0.0), 0.05)       # noqa: E731
    out, i = [], 0
    while i < len(events):
        j, t0 = i, events[i].time
        while j < len(events) and events[j].time - t0 <= within:
            j += 1
        new = events[i:j]
        held = [e for e in events[:i] if end(e) > t0 + within + 0.12]
        out.append((t0, max(end(e) for e in new + held), [e.pitch for e in new + held]))
        i = j
    return out


def _key_of(name: str, how: dict, score, t: float) -> int:
    """The tonic (0..11) at ``t``: the knob's ``key:`` (E, F#, Bb, E:minor or a number), else the
    score's key.lab."""
    from core.score.sheetsage_reader import parse_chord
    given = how.get("key")
    if given is not None:
        if isinstance(given, (int, float)):
            return int(given) % 12
        root = parse_chord(str(given))[0]
        if root is None:
            raise ValueError(f"uniform {name!r}: key {given!r} (use a note name: E, F#, Bb)")
        return root
    span = score.key_at(t) or (score.keys[0] if score.keys else None)
    root = parse_chord(span.label)[0] if span is not None else None
    if root is None:
        raise ValueError(f"uniform {name!r}: chord part fifths needs the key; the score has none "
                         f"(key.lab), so give one: key: E")
    return root


CHORD_PARTS = ("root", "tone", "size", "mode", "tension", "fifths")
CUT_PARTS = ("count", "since", "until", "phase")


def _music_knob(name: str, how, notes: Sequence, features_at=None, onset_loader=None, grid=None,
                cuts=None, track=None):
    """See ``_knob``; any of the forms below also takes ``gain`` and ``bias``: bias + gain * value,
    and ``clip: [lo, hi]``: the value held inside lo..hi (after gain and bias), so a rare peak
    cannot throw the parameter out of its range."""
    f = _knob(name, how, notes, features_at, onset_loader, grid, cuts, track)
    if isinstance(how, dict) and "feature" not in how and ("gain" in how or "bias" in how):
        gain, bias = float(how.get("gain", 1.0)), float(how.get("bias", 0.0))
        f = lambda t, g=f: bias + gain * g(t)  # noqa: E731
    clip = how.get("clip") if isinstance(how, dict) else None
    if isinstance(clip, (list, tuple)) and len(clip) == 2:
        lo, hi = min(map(float, clip)), max(map(float, clip))
        f = lambda t, g=f: min(hi, max(lo, g(t)))  # noqa: E731
    return f


def _knob(name: str, how, notes: Sequence, features_at=None, onset_loader=None, grid=None,
          cuts=None, track=None):
    """A value that follows the music, as ``t -> float`` (called once a frame, in time order):

        0.5                                       a constant
        subbands.bass                             an audio feature
        {feature: texture.noisiness, gain: 1, bias: 0}   an audio feature, scaled: bias + gain * feature
        {feature: subbands.bass, attack: 0.1, release: 0.5}   ... gliding: seconds to rise, to fall (0: as is)
        {feature: texture.noisiness, audio: stems/piano.wav}   ... of that audio file (a stem): its level,
                                                  sub-bands, texture, centroid, flux (the song's without it)
                                                  (and every form takes clip: [lo, hi], the value held inside)
                                                  (every form below takes gain and bias too)
        {hits: <trigger>, envelope: 0.25, amount: 1}   1 -> 0 after each hit
        {count: <trigger>, per: bar}              hits so far in the current bar (0 at the bar's start);
                                                  per: song, since the song's start
        {pitch: <trigger>, low: 36, high: 84, glide: 0.1}   the latest note's pitch, low..high -> 0..1
        {rate: 2.0, base: 0.3, from: <any of these>}   keeps adding (base + rate * from) per second
        {bar: {step: 1, offset: 0, morph: 0.35}}  goes up by ``step`` at each bar, over its first
                                                  ``morph`` seconds (a shape per bar, melting into the next);
                                                  steady: true climbs evenly instead: the song's place in
                                                  bars (0 at bar 1, 2.5 halfway through bar 3)
        {harmony: {score: ..., snap: auto}, glide: 1.2}   the hue (0..1) of the chord's root, gliding
                                                  the short way round the colour wheel
        {since: <trigger>, nth: 0}                seconds since the latest hit (nth: 1 the one before, ...);
                                                  1000 before there was one
        {progress: <trigger>, ease: 0}            the hits so far plus the way to the next: 2.5 halfway
                                                  from the 2nd to the 3rd, a whole number on each hit (from
                                                  the song's start to the first; on at the last stretch's
                                                  pace after the last); ease 0..1 slows into each hit and
                                                  away from it (1 stops on it): a journey that arrives on
                                                  each hit, however far apart they fall
        {chord: {score: ..., snap: auto}, part: root, glide: 0}   the chord sounding now (held through
                                                  no-chord stretches; the first one before it starts):
                                                  root   its root, 0..11 (C = 0)
                                                  tone   its ``tone``-th note (0 root, 1 third, 2 fifth, 3 the
                                                         seventh..), 0..11; a smaller chord wraps round
                                                  size   how many notes (3 a triad, 4 a seventh chord..)
                                                  mode   1 a major third, 0 a minor one, 0.5 neither (sus, 5)
                                                  tension  0 a plain triad, up to 1 (dim/aug, sus, added notes)
                                                  fifths  how far its root is from the key's tonic round
                                                         the circle of fifths, -6..5: 0 the tonic, 1 the
                                                         dominant, -1 the subdominant (the key from the
                                                         score's key.lab, or ``key: E``)
                                                  glide: seconds to slide there (root, tones and fifths
                                                  the short way round the 12); 0 jumps
                                                  ahead: seconds early (the score knows what is coming):
                                                  the value turns toward a chord before it sounds
        {cut: count, morph: 0}                    the clip cuts (``cuts``: the composer's schedule, so a
                                                  cut is known before it comes): count  cuts so far (0 in
                                                  the first shot; ``morph`` seconds to step up) | since
                                                  seconds since the last one | until  seconds to the next
                                                  (1000 when there is none) | phase  0 -> 1 across the shot
        {groove: <trigger>, division: 16, ago: 0} the bar's pattern of hits: bit k set when step k (from the
                                                  bar's 1; ``division`` steps to a whole note, so 16 in 4/4,
                                                  12 in 3/4, 20 in 5/4) has one; ago: 1 the bar before;
                                                  part: steps  how many steps the bar has
        {relative: subbands.bass, window: 6, attack: 0.05, release: 0.3}   an audio feature against its own
                                                  recent average (1 = as usual lately, 2 = twice that), so a
                                                  quiet verse still moves and a loud chorus does not saturate
        {adsr: <trigger>, attack: 0.02, decay: 0.2, sustain: 0.6, release: 0.4, velocity: true}
                                                  each note's envelope: up, down to ``sustain`` while the note
                                                  is held, then away over ``release`` once it ends (the loudest
                                                  of the notes sounding); velocity scales the peak
        {before: <trigger>, window: 0.5}          0 -> 1 over the ``window`` seconds before each hit, then 0:
                                                  something that starts ahead of the beat
        {lfo: sine, period: 1/1, phase: 0, width: 0.5}   an oscillator, 0..1: sine | tri | saw | square |
                                                  pulse (high for ``width`` of the period); the period in
                                                  seconds or a note value on the song's grid, in step with it
        {random_on: <trigger>, ease: 0.1, seed: 0}   a new random value (0..1) on each hit, slid to over
                                                  ``ease`` seconds
        {voice: <trigger>, k: 0, part: pitch, release: 0.3}   the k-th note sounding now, lowest first:
                                                  pitch  its MIDI pitch (held after it ends) | level
                                                  1 while it sounds (velocity: true scales it), fading
                                                  over ``release`` after; 0 when there is no k-th note
        {struck: <trigger>, part: notes, ago: 0}  the chord struck last (notes starting together, within
                                                  ``within``: 0.1 s, plus those held through it; or the
                                                  {score: ...}'s chord); ago: 1 the one before it, ...,
                                                  -1 the one that comes next (its since: seconds, below 0,
                                                  until it is struck; -1000: none)
                                                  notes  its (up to 4) pitches in one number
                                                         (``pack_chord``), 0 when there is none
                                                  size   how many notes it has (up to 4)
                                                  since  seconds since it was struck (1000: never)
                                                  count  chords struck so far
                                                  level  1 while it is held, fading over ``release``: 0.3
                                                  pitch  its ``k``-th note (k: 0 the lowest), a MIDI pitch
                                                  has    1 while the note ``note`` (0..11, in any octave)
                                                         is in it, gliding there and away over ``release``
        {mouth: input/song/voice.mp3, part: open, smooth: 0.06}   the mouth that sings a vocal stem
                                                  (``core/voice``): open 0..1 how far the jaw drops ("a"
                                                  wide, "i", "u" little), wide -1..1 lips round ("u",
                                                  "o") .. spread ("i", "e"), level 0..1 how loud; the
                                                  mean over ``smooth`` seconds round now
        {tune: input/song/bass.mp3, part: note, low: 28, high: 60, smooth: 0.05}   the melody of a stem
                                                  with one voice in it (``core/pitch``): note  the MIDI
                                                  pitch, held through its rests | level  0..1 how loud;
                                                  looked for between the notes ``low`` and ``high``
        {lead: input/song/solo.wav, part: wah, smooth: 0}   a solo's own track, read as one line that is played
                                                  (``core/lead``): note (a MIDI pitch, bends and vibrato in it) | level |
                                                  pick 1 -> 0 at each note | bend (semitones) | shake (vibrato) |
                                                  wah 0 closed .. 1 open | quack (it opening) | hold (a held note) |
                                                  swell (the phrase) | flow (a place that moves as much as is played) |
                                                  has: 1 while it is on the pitch class ``note`` (0..11)
        {shot: {every: 2, list: [...]}, part: x}  the camera of a Blender layer's shots: block
                                                  (core/blender/camera.py), for a 3D shader to film from
                                                  the same place: x, y, z where it stands, to_x, to_y,
                                                  to_z what it looks at (metres of the Blender scene)
        {figure: largest, part: x, glide: 0.15}   a figure of the mask track (``track``: --masks or the
                                                  layer's track:): largest | second | third, by its share
                                                  of the frame now; x, y its centre (0..1 across, down),
                                                  size its share; held while there is none
    """
    if isinstance(how, (int, float)):
        return lambda t, v=float(how): v
    if isinstance(how, str):
        return lambda t: _feature((features_at(t) if features_at else None) or {}, how)
    if isinstance(how, dict) and ("feature" in how or "relative" in how):
        features_at = _source_features(how, features_at, grid)       # audio: that file's own features
    if isinstance(how, dict) and "feature" in how:
        path, gain, bias = str(how["feature"]), float(how.get("gain", 1.0)), float(how.get("bias", 0.0))
        raw = lambda t: _feature((features_at(t) if features_at else None) or {}, path)  # noqa: E731
        attack, release = float(how.get("attack", 0.0)), float(how.get("release", 0.0))
        f = _Glided(raw, attack, release) if attack > 0 or release > 0 else raw
        return lambda t: bias + gain * f(t)
    if isinstance(how, dict) and "hits" in how:
        env = EnvelopeOpacity(_layer_hits(how["hits"], notes, onset_loader, grid), float(how.get("envelope", 0.25)))
        return lambda t, k=float(how.get("amount", 1.0)): k * env(t)
    if isinstance(how, dict) and "count" in how:
        per = how.get("per", "bar")
        if per not in ("bar", "song"):
            raise ValueError(f"uniform {name!r}: count per {per!r} (bar or song)")
        if per == "bar" and grid is None:
            raise ValueError(f"uniform {name!r}: count per bar needs a rhythm grid (render with --midi)")
        times = np.array(sorted(_layer_hits(how["count"], notes, onset_loader, grid)), dtype=float)
        db = getattr(grid, "downbeats", None)

        def count(t):
            if per == "song":
                return float(np.searchsorted(times, t, side="right"))
            if db is not None and len(db):
                i = int(np.searchsorted(db, t, side="right")) - 1
                start = float(db[i]) if i >= 0 else -np.inf
            else:
                start = grid.start_offset + ((t - grid.start_offset) // grid.bar_duration) * grid.bar_duration
            return float(np.searchsorted(times, t, side="right") - np.searchsorted(times, start, side="left"))
        return count
    if isinstance(how, dict) and "pitch" in how:
        events = _layer_events(how["pitch"], notes, onset_loader, grid)
        times = np.array([e.time for e in events], dtype=float)
        low, high = float(how.get("low", 36)), float(how.get("high", 84))
        pitches = np.clip((np.array([e.pitch for e in events], dtype=float) - low) / max(1.0, high - low), 0, 1)
        glide = max(1e-3, float(how.get("glide", 0.1)))
        state = {"v": None, "t": None}

        def pitch(t):
            i = int(np.searchsorted(times, t, side="right")) - 1
            target = float(pitches[i]) if i >= 0 else 0.5
            if state["v"] is None:
                state["v"] = target
            else:
                state["v"] += (target - state["v"]) * (1 - np.exp(-max(0.0, t - state["t"]) / glide))
            state["t"] = t
            return state["v"]
        return pitch
    if isinstance(how, dict) and "rate" in how:
        src = _music_knob(name, how.get("from", 1.0), notes, features_at, onset_loader, grid, cuts, track)
        rate, base = float(how["rate"]), float(how.get("base", 0.0))
        state = {"v": 0.0, "t": None}

        def accumulate(t):
            v = src(t)
            if state["t"] is not None:
                state["v"] += max(0.0, t - state["t"]) * (base + rate * v)
            state["t"] = t
            return state["v"]
        return accumulate
    if isinstance(how, dict) and "since" in how:
        times = np.array(sorted(_layer_hits(how["since"], notes, onset_loader, grid)), dtype=float)
        nth = int(how.get("nth", 0))

        def since(t):
            i = int(np.searchsorted(times, t, side="right")) - 1 - nth
            return float(t - times[i]) if i >= 0 else 1000.0
        return since
    if isinstance(how, dict) and "progress" in how:
        times = np.array(sorted(_layer_hits(how["progress"], notes, onset_loader, grid)), dtype=float)
        if not len(times):
            raise ValueError(f"uniform {name!r}: progress has no hits to go by")
        times = np.concatenate([[min(0.0, times[0] - 1.0)], times])    # the song's start: the 0th milestone
        ease = float(np.clip(how.get("ease", 0.0), 0.0, 1.0))
        last_leg = max(1e-3, float(times[-1] - times[-2]))

        def progress(t):
            i = int(np.searchsorted(times, t, side="right")) - 1        # milestones passed
            if i < 0:
                return 0.0
            if i >= len(times) - 1:                                     # past the last: same pace on
                done, x = divmod((t - times[-1]) / last_leg, 1.0)
                i += int(done)
            else:
                x = (t - times[i]) / (times[i + 1] - times[i])
            return i + x + ease * (x * x * (3 - 2 * x) - x)
        return progress
    if isinstance(how, dict) and "bar" in how:
        if grid is None:
            raise ValueError(f"uniform {name!r}: bar needs a rhythm grid (render with --midi)")
        cfg = how["bar"] or {}
        step, offset = float(cfg.get("step", 1.0)), float(cfg.get("offset", 0.0))
        morph = max(1e-3, float(cfg.get("morph", 0.35)))
        db = getattr(grid, "downbeats", None)
        if cfg.get("steady"):
            def place(t):
                i = grid.bar_index(t)
                start = grid.bar_start(i)
                return offset + step * (i + (t - start) / max(1e-6, grid.bar_start(i + 1) - start))
            return place

        def bar(t):
            if db is not None and len(db):
                i = int(np.searchsorted(db, t, side="right")) - 1
                start = float(db[max(i, 0)])
            else:
                i = int((t - grid.start_offset) // grid.bar_duration)
                start = grid.start_offset + i * grid.bar_duration
            x = float(np.clip((t - start) / morph, 0.0, 1.0))
            return offset + step * (i - 1 + x * x * (3 - 2 * x))
        return bar
    if isinstance(how, dict) and "harmony" in how:
        chords = _layer_events(how["harmony"], notes, onset_loader, grid)
        times = np.array([e.time for e in chords], dtype=float)
        glide = max(1e-3, float(how.get("glide", 1.2)))
        state = {"h": None, "t": None}

        def hue(t):
            i = int(np.searchsorted(times, t, side="right")) - 1
            if i < 0:
                return state["h"] if state["h"] is not None else float(how.get("start", 0.6))
            target = VeilsLayer.hue_of_root(chords[i].pitch)
            if state["h"] is None:
                state["h"] = target
            else:
                gap = (target - state["h"] + 0.5) % 1.0 - 0.5
                state["h"] = (state["h"] + gap * (1 - math.exp(-max(0.0, t - state["t"]) / glide))) % 1.0
            state["t"] = t
            return state["h"]
        return hue
    if isinstance(how, dict) and "chord" in how:
        from core.score.sheetsage_reader import parse_chord
        from core.video.composer import load_score
        part, tone = how.get("part", "root"), int(how.get("tone", 0))
        if part not in CHORD_PARTS:
            raise ValueError(f"uniform {name!r}: chord part {part!r} (use {', '.join(CHORD_PARTS)})")
        score = load_score(how["chord"], grid)
        times, vals = [], []
        for span in score.chords:
            root, quality, tones = parse_chord(span.label)
            if root is not None:                       # a no-chord stretch keeps the last chord
                key = _key_of(name, how, score, span.start) if part == "fifths" else 0
                times.append(span.start)
                vals.append(_chord_part(part, root, quality, tones, tone, key))
        if not vals:
            raise ValueError(f"uniform {name!r}: the score has no chords")
        times, vals = np.array(times), np.array(vals)
        glide, wheel = float(how.get("glide", 0.0)), part in ("root", "tone", "fifths")
        ahead = float(how.get("ahead", 0.0))
        low = -6.0 if part == "fifths" else 0.0          # the wheel's numbers: -6..5 or 0..11
        state = {"v": None, "t": None}

        def chord(t):
            target = float(vals[max(0, int(np.searchsorted(times, t + ahead, side="right")) - 1)])
            if glide <= 0 or state["v"] is None:
                state["v"] = target
            else:
                gap = ((target - state["v"] + 6.0) % 12.0 - 6.0) if wheel else target - state["v"]
                state["v"] += gap * (1 - math.exp(-max(0.0, t - state["t"]) / glide))
                if wheel:
                    state["v"] = (state["v"] - low) % 12.0 + low
            state["t"] = t
            return state["v"]
        return chord
    if isinstance(how, dict) and "cut" in how:
        part = how["cut"]
        if part not in CUT_PARTS:
            raise ValueError(f"uniform {name!r}: cut {part!r} (use {', '.join(CUT_PARTS)})")
        if cuts is None:
            raise ValueError(f"uniform {name!r}: cut needs the clips (a scene with - source: clips)")
        morph = float(how.get("morph", 0.0))
        known = {"to": -np.inf, "times": np.zeros(0)}

        def cut(t):
            if t + 600.0 > known["to"]:               # the schedule, a good stretch ahead
                known["to"] = t + 3600.0
                known["times"] = np.asarray(cuts(known["to"]), dtype=float)
            ts = known["times"]
            i = int(np.searchsorted(ts, t, side="right"))     # cuts so far
            last = float(ts[i - 1]) if i > 0 else None
            nxt = float(ts[i]) if i < len(ts) else None
            if part == "since":
                return t - last if last is not None else 1000.0
            if part == "until":
                return nxt - t if nxt is not None else 1000.0
            if part == "phase":
                return (t - last) / (nxt - last) if last is not None and nxt is not None else 0.0
            if morph > 0 and last is not None:
                x = min(1.0, (t - last) / morph)
                return i - 1 + x * x * (3 - 2 * x)
            return float(i)
        return cut
    if isinstance(how, dict) and "groove" in how:
        if grid is None:
            raise ValueError(f"uniform {name!r}: groove needs a rhythm grid (render with --midi)")
        division, back = int(how.get("division", 16)), -int(how.get("ago", 0))
        steps_only = how.get("part", "pattern") == "steps"
        times = np.array(sorted(_layer_hits(how["groove"], notes, onset_loader, grid)), dtype=float)

        def groove(t):
            i = grid.bar_index(t) + back
            start, end = grid.bar_start(i), grid.bar_start(i + 1)
            n = max(1, int(round(grid.beats_in_bar(i) * division / 4)))
            if steps_only:
                return float(n)
            step = (end - start) / n
            hits = times[(times >= start - step / 2) & (times < end - step / 2)]
            bits = 0
            for k in np.round((hits - start) / step).astype(int):
                bits |= 1 << int(min(max(k, 0), n - 1))
            return float(bits)
        return groove
    if isinstance(how, dict) and "relative" in how:
        path = str(how["relative"])
        window = max(1e-3, float(how.get("window", 6.0)))
        attack, release = max(1e-3, float(how.get("attack", 0.05))), max(1e-3, float(how.get("release", 0.3)))
        state = {"avg": None, "env": 0.0, "t": None}

        def relative(t):
            v = max(0.0, float(_feature((features_at(t) if features_at else None) or {}, path)))
            if state["avg"] is None:
                state["avg"], state["env"] = v, v
            else:
                dt = max(0.0, t - state["t"])
                tau = attack if v > state["env"] else release
                state["env"] += (v - state["env"]) * (1 - math.exp(-dt / tau))
                state["avg"] += (v - state["avg"]) * (1 - math.exp(-dt / window))
            state["t"] = t
            return state["env"] / max(state["avg"], 1e-4)
        return relative
    if isinstance(how, dict) and "adsr" in how:
        events = _layer_events(how["adsr"], notes, onset_loader, grid)
        a, d = max(1e-3, float(how.get("attack", 0.02))), max(1e-3, float(how.get("decay", 0.2)))
        sus, r = float(how.get("sustain", 0.6)), max(1e-3, float(how.get("release", 0.4)))
        use_vel = bool(how.get("velocity", True))
        starts = np.array([e.time for e in events], dtype=float)
        ends = np.array([e.time + max(float(getattr(e, "duration", 0.0) or 0.0), 1e-3) for e in events])
        peaks = np.array([(e.velocity / 127.0 if use_vel else 1.0) for e in events], dtype=float)
        longest = float((ends - starts).max()) if len(events) else 0.0

        def level(x, held):
            """The envelope ``x`` seconds into a note held for ``held`` seconds."""
            def on(y):
                return y / a if y < a else sus + (1 - sus) * math.exp(-(y - a) / d)
            if x < held:
                return on(x)
            return on(held) * math.exp(-(x - held) / r * 3.0)

        def adsr(t):
            hi = int(np.searchsorted(starts, t, side="right"))
            lo = int(np.searchsorted(starts, t - longest - 4.0 * r, side="left"))
            best = 0.0
            for k in range(lo, hi):
                x = t - starts[k]
                if x - (ends[k] - starts[k]) > 4.0 * r:
                    continue
                best = max(best, peaks[k] * level(x, ends[k] - starts[k]))
            return best
        return adsr
    if isinstance(how, dict) and "before" in how:
        times = np.array(sorted(_layer_hits(how["before"], notes, onset_loader, grid)), dtype=float)
        window = max(1e-3, float(how.get("window", 0.5)))

        def before(t):
            i = int(np.searchsorted(times, t, side="right"))
            if i >= len(times):
                return 0.0
            x = (times[i] - t) / window
            return float(1.0 - x) if x < 1.0 else 0.0
        return before
    if isinstance(how, dict) and "lfo" in how:
        from core.video.cast import _Role
        shape = how["lfo"]
        if shape not in ("sine", "tri", "saw", "square", "pulse"):
            raise ValueError(f"uniform {name!r}: lfo {shape!r} (sine, tri, saw, square or pulse)")
        period = _Role._period(how.get("period", "1/1" if grid is not None else 2.0), grid, 0)
        origin = float(grid.start_offset) if grid is not None and isinstance(how.get("period", "1/1"), str) else 0.0
        phase0, width = float(how.get("phase", 0.0)), float(how.get("width", 0.5))

        def lfo(t):
            x = ((t - origin) / period + phase0) % 1.0
            if shape == "sine":
                return 0.5 - 0.5 * math.cos(2 * math.pi * x)
            if shape == "tri":
                return 1.0 - abs(2.0 * x - 1.0)
            if shape == "saw":
                return x
            return 1.0 if x < (0.5 if shape == "square" else width) else 0.0
        return lfo
    if isinstance(how, dict) and "random_on" in how:
        times = np.array(sorted(_layer_hits(how["random_on"], notes, onset_loader, grid)), dtype=float)
        values = np.random.default_rng(int(how.get("seed", 0))).uniform(0, 1, len(times) + 1)
        ease = max(0.0, float(how.get("ease", 0.1)))

        def random_on(t):
            i = int(np.searchsorted(times, t, side="right"))
            if i == 0 or ease <= 0:
                return float(values[i])
            x = min(1.0, (t - times[i - 1]) / ease)
            x = x * x * (3 - 2 * x)
            return float(values[i - 1] + (values[i] - values[i - 1]) * x)
        return random_on
    if isinstance(how, dict) and "voice" in how:
        events = _layer_events(how["voice"], notes, onset_loader, grid)
        k, part = int(how.get("k", 0)), how.get("part", "pitch")
        if part not in ("pitch", "level"):
            raise ValueError(f"uniform {name!r}: voice part {part!r} (pitch or level)")
        release = max(1e-3, float(how.get("release", 0.3)))
        use_vel = bool(how.get("velocity", False))
        starts = np.array([e.time for e in events], dtype=float)
        ends = np.array([e.time + max(float(getattr(e, "duration", 0.0) or 0.0), 0.05) for e in events])
        longest = float((ends - starts).max()) if len(events) else 0.0
        state = {"pitch": 60.0}

        def voice(t):
            lo = int(np.searchsorted(starts, t - longest - release, side="left"))
            hi = int(np.searchsorted(starts, t, side="right"))
            live = []
            for j in range(lo, hi):
                if t < ends[j] + release:
                    lev = 1.0 if t < ends[j] else 1.0 - (t - ends[j]) / release
                    if use_vel:
                        lev *= events[j].velocity / 127.0
                    live.append((events[j].pitch, lev))
            live.sort()
            if k < len(live):
                state["pitch"] = float(live[k][0])
                return state["pitch"] if part == "pitch" else float(live[k][1])
            return state["pitch"] if part == "pitch" else 0.0
        return voice
    if isinstance(how, dict) and "struck" in how:
        part, ago = how.get("part", "notes"), int(how.get("ago", 0))
        if part not in STRUCK_PARTS:
            raise ValueError(f"uniform {name!r}: struck part {part!r} (use {', '.join(STRUCK_PARTS)})")
        chords = _struck_chords(name, how["struck"], notes, onset_loader, grid, float(how.get("within", 0.1)))
        starts, release = np.array([c[0] for c in chords], dtype=float), max(1e-3, float(how.get("release", 0.3)))
        packed = [pack_chord(c[2]) for c in chords]
        sizes = [float(min(4, len(set(c[2])))) for c in chords]

        def struck(t):
            n = int(np.searchsorted(starts, t, side="right"))
            if part == "count":
                return float(max(0, n - ago))
            i = n - 1 - ago
            if i < 0:
                return 1000.0 if part == "since" else 0.0
            if i >= len(chords):                       # ago: -1 past the last one: nothing is coming
                return -1000.0 if part == "since" else 0.0
            if part == "notes":
                return packed[i]
            if part == "size":
                return sizes[i]
            if part == "pitch":
                own = sorted(set(chords[i][2]))
                return float(own[int(how.get("k", 0)) % len(own)]) if own else 0.0
            if part == "has":
                holds = [float(int(how.get("note", 0)) % 12 in {int(p) % 12 for p in chords[j][2]}) if j >= 0 else 0.0 for j in (i - 1, i)]
                x = min(1.0, (t - starts[i]) / release)
                return holds[0] + (holds[1] - holds[0]) * x * x * (3.0 - 2.0 * x)
            if part == "since":
                return float(t - starts[i])
            if t < starts[i]:                          # not struck yet
                return 0.0
            return float(np.clip(1.0 - (t - chords[i][1]) / release, 0.0, 1.0))
        return struck
    if isinstance(how, dict) and "shot" in how:
        from core.blender.camera import part_at
        return part_at(how["shot"], grid, how.get("part", "x"))
    if isinstance(how, dict) and "mouth" in how:
        part = {"open": "jaw", "wide": "spread", "level": "level"}.get(how.get("part", "open"))
        if part is None:
            raise ValueError(f"uniform {name!r}: mouth part {how.get('part')!r} (use open, wide, level)")
        from core.voice import read_voice
        track, half = read_voice(how["mouth"]), max(0.0, float(how.get("smooth", 0.06))) / 2
        values = getattr(track, part)

        def mouth(t):
            if len(track.times) == 0:
                return 0.0
            around = np.linspace(t - half, t + half, 7) if half > 0 else np.array([t])
            return float(np.interp(around, track.times, values, left=0.0, right=0.0).mean())
        return mouth
    if isinstance(how, dict) and "tune" in how:
        part = how.get("part", "note")
        if part not in ("note", "level"):
            raise ValueError(f"uniform {name!r}: tune part {part!r} (use note, level)")
        from core.pitch import read_pitch
        tune = read_pitch(how["tune"], float(how.get("low", 40)), float(how.get("high", 84)))
        half_, heard = max(0.0, float(how.get("smooth", 0.05))) / 2, getattr(tune, part)

        def tuned(t):
            if len(tune.times) == 0:
                return 0.0
            around = np.linspace(t - half_, t + half_, 5) if half_ > 0 else np.array([t])
            ends = {} if part == "note" else {"left": 0.0, "right": 0.0}
            return float(np.interp(around, tune.times, heard, **ends).mean())
        return tuned
    if isinstance(how, dict) and "lead" in how:
        from core.lead import PARTS, read_lead
        part = how.get("part", "level")
        if part != "has" and part not in PARTS:
            raise ValueError(f"uniform {name!r}: lead part {part!r} (use {', '.join(PARTS)}, has)")
        line, half_ = read_lead(how["lead"], float(how.get("low", 46)), float(how.get("high", 88))), max(0.0, float(how.get("smooth", 0.0))) / 2
        if part == "has":                               # is it on this note (0..11, any octave) now?
            on = np.where(np.mod(np.round(line.note), 12) == int(how.get("note", 0)) % 12, line.level, 0.0)
            heard = np.convolve(on, np.ones(9) / 9, "same")
        else:
            heard = getattr(line, part)
        return lambda t: float(np.interp(np.linspace(t - half_, t + half_, 7) if half_ > 0 else t, line.times, heard).mean())
    if isinstance(how, dict) and "figure" in how:
        if track is None:
            raise ValueError(f"uniform {name!r}: figure needs a mask track (track: <folder>) or the render's --masks")
        rank = {"largest": 0, "second": 1, "third": 2}.get(how["figure"])
        part = {"x": "cx", "y": "cy", "size": "share"}.get(how.get("part", "x"))
        if rank is None or part is None:
            raise ValueError(f"uniform {name!r}: figure largest|second|third, part x|y|size")
        glide = max(0.0, float(how.get("glide", 0.15)))
        state = {"v": None, "t": None}

        def figure(t):
            tr = track()
            i = tr.frame_at(t)
            ids = tr.in_view(i) if i is not None else []
            target = tr.stat(i, ids[rank])[part] if len(ids) > rank else state["v"]
            if target is None:
                target = 0.5 if part != "share" else 0.0
            if state["v"] is None or glide <= 0:
                state["v"] = target
            else:
                state["v"] += (target - state["v"]) * (1 - math.exp(-max(0.0, t - state["t"]) / glide))
            state["t"] = t
            return float(state["v"])
        return figure
    raise ValueError(f"uniform {name!r}: use a number, a feature path, or {{feature|hits|count|pitch|rate|bar|"
                     f"harmony|since|chord|cut|groove|relative|adsr|before|lfo|random_on|voice|struck|mouth|tune|figure: ...}}")


class ShadertoyLayer:
    """A shader from shadertoy.com, run as it is (``core/shadertoy``, GPU); the music drives its clock and knobs.

        - source: shadertoy
          file: shaders/shadertoy/some_shader.glsl   # or a folder: image.glsl, buffer_a.glsl .., common.glsl
          channel0: frame           # what the Image pass reads (overrides the file's ``// iChannel0:`` line):
                                    # frame: the picture below (the layer is then a post-op) | previous: its
                                    # own last output | buffer_a .. buffer_d | sound: the music as Shadertoy's
                                    # sound input (spectrum + waveform) | mask: the figures of the mask track
                                    # (--masks, or track:), white on black | mask_distance: the signed distance
                                    # to their outline, 0.5 on it, +1/255 per pixel inside (at 720p) | a path
                                    # to an image | none
          supersample: 1
          speed: 1.0                # how fast the shader's clock (iTime) runs
          start: 0.0                # the clock at the first frame (default: the song's time there)
          rush: {hits: {track: kick}, amount: 3.0, envelope: 0.3}   # the clock rushes on each hit
          subframes: 1              # > 1: motion blur, the frame averaged over that many renders
          shutter: 0.5              #      spread over this share of the frame's time (0..1)
          uniforms:                 # float knobs of the shader's own (declared for it if it does not)
            u_bass: subbands.bass   # an audio feature
            u_kick: {hits: {track: kick}, envelope: 0.25}           # a pulse on each hit, 1 -> 0
            u_amount: 0.5           # a constant
            u_count: {count: {track: kick}, per: bar}               # hits so far in this bar (0 at its start)
            u_note: {pitch: {track: bass}, low: 36, high: 60, glide: 0.1}   # the last note's pitch, 0..1
            u_spin: {rate: 2.0, base: 0.3, from: {hits: {track: bass}, envelope: 0.2}}
                                    # an angle that keeps turning: base + rate * (a knob as above) per second
            u_third: {chord: {score: input/song/sheetsage}, part: tone, tone: 1, glide: 0.5}
                                    # the chord's third, 0..11 (also root, size, mode, tension)
            u_cut: {cut: until}     # seconds to the next clip cut (also count, since, phase)
          camera: {from: 58, keys: [...]}   # flies it along a path (core/flight.py), if the shader has u_flown

    When any pass reads ``frame`` it is a post-op (the picture under it goes in);
    otherwise a source, blended like any other.
    """

    def __init__(self, spec: dict, notes: Sequence, width: int, height: int, fps: int,
                 features_at=None, onset_loader=None, grid=None, cuts=None, default_track=None, tracks=None):
        from core.shadertoy import BUFFERS, Shadertoy, load
        if not spec.get("file"):
            raise ValueError("shadertoy: needs file: (a .glsl or a folder in shaders/shadertoy/)")
        shader = load(spec["file"])
        self.meta = shader["meta"]
        self.fps = fps
        self.features_at = features_at
        channels = shader["channels"]
        image = dict(channels.get("image", {}))
        for i in range(4):
            if f"channel{i}" in spec:
                image[i] = spec[f"channel{i}"]
        channels["image"] = image

        def resolve(src):
            if src in (None, "none"):
                return None
            if src in ("frame", "previous", "sound", "mask", "mask_distance") or str(src).startswith("buffer_"):
                return src
            from PIL import Image
            picture = Image.open(src)                          # a cut-out keeps its alpha
            return np.asarray(picture.convert("RGBA" if "A" in picture.getbands() else "RGB"))
        channels = {p: {i: resolve(src) for i, src in chans.items() if resolve(src) is not None}
                    for p, chans in channels.items()}
        tracks = tracks if tracks is not None else {}
        folder = spec.get("track") or default_track

        def track():
            if not folder:
                raise ValueError("shadertoy: needs a mask track (track: <folder>) or the render's --masks")
            if folder not in tracks:
                from core.segment.mask_track import MaskTrack
                tracks[folder] = MaskTrack(folder)
            return tracks[folder]
        self._track = track
        self._knobs = {name: _music_knob(name, how, notes, features_at, onset_loader, grid, cuts,
                                         track if folder else None)
                       for name, how in (spec.get("uniforms") or {}).items()}
        if spec.get("camera"):
            from core.flight import Flight
            if not any("u_flown" in str(shader.get(p) or "") for p in ("image", "common", *BUFFERS)):
                raise ValueError(f"shadertoy: {spec['file']} has no camera to move (no u_flown in it)")
            self._knobs.update(Flight(spec["camera"], grid).knobs())
        self.toy = Shadertoy(shader["image"], width, height, supersample=int(spec.get("supersample", 1)),
                             extra=tuple(self._knobs), buffers={b: shader.get(b) for b in BUFFERS},
                             common=shader.get("common", ""), channels=channels)
        self._speed = float(spec.get("speed", 1.0))
        self._start = spec.get("start")
        self.subframes = max(1, int(spec.get("subframes", 1)))
        self.shutter = float(np.clip(float(spec.get("shutter", 0.5)), 0.0, 1.0))
        rspec = spec.get("rush")
        self._rush = EnvelopeOpacity(_layer_hits(rspec["hits"], notes, onset_loader, grid),
                                     float(rspec.get("envelope", 0.3))) if rspec else None
        self._rush_amount = float(rspec.get("amount", 3.0)) if rspec else 0.0
        self._clock = 0.0
        self._clock_before = None
        self._last_t = None
        self._hears = self.toy.reads("sound")
        self._sees = "mask_distance" if self.toy.reads("mask_distance") else "mask" if self.toy.reads("mask") else None
        self.track = None
        if self._sees:
            if not folder:
                raise ValueError("shadertoy: a mask channel needs a mask track (track: <folder>) or the render's --masks")
            self.track = track()
        self.W, self.H = width, height

    def _mask(self, t: float) -> np.ndarray:
        """The figures at ``t`` for a mask channel: white on black, or the signed distance to
        their outline (128 on it, a level per pixel at 720p, brighter inside)."""
        import cv2
        lab = self.track.labels_at(t)
        if lab is None:
            return np.zeros((self.H, self.W), np.uint8)
        inside = cv2.resize((lab > 0).astype(np.uint8), (self.W, self.H), interpolation=cv2.INTER_NEAREST)
        if self._sees == "mask":
            return inside * np.uint8(255)
        per = 720.0 / self.H                                  # levels per pixel of this frame
        d_in = cv2.distanceTransform(inside, cv2.DIST_L2, 5)
        d_out = cv2.distanceTransform(1 - inside, cv2.DIST_L2, 5)
        return np.clip(128.0 + (d_in - d_out) * per, 0, 255).astype(np.uint8)

    def _draw(self, below, t: float, target=None):
        dt = 1.0 / self.fps if self._last_t is None else max(0.0, t - self._last_t)
        if self._last_t is None:
            self._clock = t * self._speed if self._start is None else float(self._start)   # where the song is
        else:
            rush = self._rush_amount * self._rush(t) if self._rush else 0.0
            self._clock += dt * (self._speed + rush)
        self._last_t = t
        sound = None
        if self._hears:                                      # Shadertoy's sound input, from our music
            from core.shadertoy import sound_texture
            feats = (self.features_at(t) if self.features_at else None) or {}
            sound = sound_texture(feats.get("spectrum"), float(feats.get("nyquist", 22050.0)), feats.get("wave"))
        mask = self._mask(t) if self._sees else None
        if self.subframes > 1:
            # the shutter open over the last ``shutter`` of the frame: renders at times in step,
            # the knobs asked in time order, the pictures averaged
            acc = None
            rate = (self._clock - self._clock_before) / dt if self._clock_before is not None and dt > 0 else self._speed
            for j in range(self.subframes):
                back = self.shutter * dt * (1.0 - (j + 1) / self.subframes)
                img = self.toy.render(self._clock - rate * back, dt / self.subframes, frame=below, sound=sound,
                                      mask=mask, **{k: f(t - back) for k, f in self._knobs.items()})
                acc = img.astype(np.float32) if acc is None else acc + img
            self._clock_before = self._clock
            return np.clip(acc / self.subframes + 0.5, 0, 255).astype(np.uint8)
        self._clock_before = self._clock
        return self.toy.render(self._clock, dt, frame=below, sound=sound, target=target, mask=mask,
                               **{k: f(t) for k, f in self._knobs.items()})

    @property
    def is_post(self) -> bool:
        return self.toy.reads("frame")


class _ShadertoySource:
    def __init__(self, layer: ShadertoyLayer):
        self.layer = layer
        # its picture can stay on the GPU (not when it reads its own last output, nor when it
        # averages subframes: those are added up on the CPU)
        self.on_gpu = not layer.toy.reads("previous") and layer.subframes == 1

    def frame_at(self, t: float) -> np.ndarray:
        return self.layer._draw(None, t)

    def frame_gpu(self, t: float, g):
        return self.layer._draw(None, t, target=g.texture())


class _ShadertoyPost:
    def __init__(self, layer: ShadertoyLayer):
        self.layer = layer
        self.on_gpu = not layer.toy.reads("previous") and layer.subframes == 1

    def process(self, frame: np.ndarray, t: float) -> np.ndarray:
        return self.layer._draw(frame, t)

    def process_gpu(self, frame, t: float, g):
        from core.video.gpu_compose import Frame
        return Frame(g, tex=self.layer._draw(frame.tex(), t, target=g.texture()))


def drop_spot(frame: np.ndarray, rng, at: str = "random"):
    """Where a drop falls: the centre, or a random point off the lines (into a region)."""
    H, W = frame.shape[:2]
    if at == "center":
        return W / 2, H / 2
    for _ in range(8):
        x, y = rng.uniform(0.05, 0.95) * W, rng.uniform(0.05, 0.95) * H
        if frame[int(y), int(x)].mean() > 70:
            break
    return x, y


def drop_colour(frame: np.ndarray, x: float, y: float, mode: str, boost: float = 1.8,
                chord_hue: Optional[float] = None):
    """A drop's colour (rgb 0..1): ``under`` the colour where it fell made vivid, ``complement``
    the opposite hue, ``chord`` the hue of the chord playing (``chord_hue``; red when none)."""
    if mode == "chord":
        return colorsys.hsv_to_rgb(chord_hue or 0.0, 0.85, 1.0)
    x0, y0 = int(x), int(y)
    patch = frame[max(0, y0 - 2):y0 + 3, max(0, x0 - 2):x0 + 3].reshape(-1, 3).mean(axis=0) / 255.0
    h, sat, v = colorsys.rgb_to_hsv(*patch)
    if mode == "complement":
        h = (h + 0.5) % 1.0
    return colorsys.hsv_to_rgb(h, min(1.0, sat * boost + 0.15), min(1.0, max(v, 0.5) * 1.15))


class DropsLayer:
    """Post-op: drops of colour that spread until they meet the lines (``core/drops``, GPU).

        - source: drops
          hits: {track: snare}      # each note lets a drop fall
          at: random                # random (a point off the lines) | center
          color: under              # under: the colour where it fell, made vivid (``boost``)
                                    # complement: the opposite of it | chord: the chord's colour
          boost: 1.8                # how much more saturated than the picture the drop is
          speed: 6                  # how fast the paint creeps (pixels per frame at 720p)
          grow: 2.0                 # seconds a drop keeps spreading
          life: 4.0                 # seconds before a stain has dried away ...
          fade: 1.0                 # ... fading over the last this many
          radius: 6                 # the drop's size when it lands (pixels at 720p; velocity scales it)
          opacity: 0.9
          stain: 0.0                # 0: the colour replaces the fill; 1: it tints it, keeping its shading
          rim: 0.35                 # the darker wet edge, like watercolour
          rough: 0.35               # how ragged the spreading front is (0: a clean octagon)
          cut: 40                   # a picture change this big (mean 0..255) is a cut: old stains dry
          ink: 1.0                  # how readily a dark stroke counts as a wall
          wall: 0.5                 # lower: thin lines stop the paint; higher: it leaks through them
          shape: blob               # blob | spiral: the stain shows as an arm winding out from the drop
          pitch: 30                 # spiral: pixels between its turns (at 720p)
          turns: 2.0                # spiral: turns a second (how fast it winds out)
          arm: 0.55                 # spiral: the painted share of each turn (1: a solid snail shell)
          whirl: 1.5                # spiral: how fast it spins when it lands (turns a second; it slows as it dries)
          twirl: 1.5                # spiral: how far the drawing around it is twisted, like a whirlpool (radians; 0: not)
          spin: random              # spiral: cw | ccw | random (each drop its own way)
          harmony: {score: input/song/sheetsage, snap: auto}   # for color: chord
          seed: 0
    """

    COLORS = ("under", "complement", "chord")

    def __init__(self, spec: dict, notes: Sequence, width: int, height: int, fps: int,
                 features_at=None, onset_loader=None, grid=None):
        from core.drops import Drops
        self.fps = fps
        self.W, self.H = width, height
        scale = height / 720.0
        self.drops = Drops(width, height, speed=max(1, round(float(spec.get("speed", 6)) * scale)),
                           grow=float(spec.get("grow", 2.0)), life=float(spec.get("life", 4.0)),
                           fade=float(spec.get("fade", 1.0)), ink=float(spec.get("ink", 1.0)),
                           wall=float(spec.get("wall", 0.5)), opacity=float(spec.get("opacity", 0.9)),
                           rim=float(spec.get("rim", 0.35)), stain=float(spec.get("stain", 0.0)),
                           rough=float(spec.get("rough", 0.35)), shape=spec.get("shape", "blob"),
                           pitch=float(spec.get("pitch", 30)) * scale, turns=float(spec.get("turns", 2.0)),
                           arm=float(spec.get("arm", 0.55)), whirl=float(spec.get("whirl", 1.5)),
                           twirl=float(spec.get("twirl", 1.5)))
        self._spin = spec.get("spin", "random")
        if self._spin not in ("cw", "ccw", "random"):
            raise ValueError(f"drops: unknown spin {self._spin!r} (use cw, ccw or random)")
        self._radius = float(spec.get("radius", 6.0)) * scale
        self._at = spec.get("at", "random")
        if self._at not in ("random", "center"):
            raise ValueError(f"drops: unknown at {self._at!r} (use random or center)")
        self._color = spec.get("color", "under")
        if self._color not in self.COLORS:
            raise ValueError(f"drops: unknown color {self._color!r} (use one of {self.COLORS})")
        self._boost = float(spec.get("boost", 1.8))
        hspec = spec.get("hits")
        events = _layer_events(hspec, notes, onset_loader, grid) if hspec else []
        self._times = np.array([e.time for e in events], dtype=float)
        self._vel = np.array([e.velocity / 127.0 for e in events], dtype=float)
        hspec = spec.get("harmony")
        self._chords = _layer_events(hspec, notes, onset_loader, grid) if hspec else []
        self._chord_times = np.array([e.time for e in self._chords], dtype=float)
        self._rng = np.random.default_rng(int(spec.get("seed", 0)))
        self._cut = float(spec.get("cut", 40))
        self._prev: Optional[np.ndarray] = None
        self._last_t: Optional[float] = None

    def _where(self, frame: np.ndarray):
        return drop_spot(frame, self._rng, self._at)

    def _colour(self, frame: np.ndarray, x: float, y: float, t: float):
        hue = None
        if self._color == "chord":
            i = int(np.searchsorted(self._chord_times, t, side="right")) - 1
            hue = VeilsLayer.hue_of_root(self._chords[i].pitch) if i >= 0 else 0.0
        return drop_colour(frame, x, y, self._color, self._boost, hue)

    def process(self, frame: np.ndarray, t: float) -> np.ndarray:
        lo = t - 1.0 / self.fps if self._last_t is None else self._last_t   # first frame: only its own hits
        self._last_t = t
        small = frame[::16, ::16].astype(np.int16)
        if self._prev is not None and np.abs(small - self._prev).mean() > self._cut:
            self.drops.cut(t)                                # the clip changed: the old stains dry
        self._prev = small
        for i in range(int(np.searchsorted(self._times, lo, side="right")),
                       int(np.searchsorted(self._times, t, side="right"))):
            x, y = self._where(frame)
            spin = {"cw": 1.0, "ccw": -1.0}.get(self._spin) or float(self._rng.choice((-1.0, 1.0)))
            self.drops.drop(x, y, self._colour(frame, x, y, t), self._radius * (0.5 + self._vel[i]), t=t, spin=spin)
        return self.drops.render(frame, t)


class EchoesLayer:
    """Post-op: dynamically blends previous frames to create temporal echoes

    with Doppler scaling and hue shifting.
    """

    def __init__(self, spec: dict, notes: Sequence, fps: int,
                 features_at=None, onset_loader=None):
        self.fps = fps
        self.features_at = features_at
        self.depth = max(0, min(16, int(spec.get("depth", 5)))) # cap at 16 frames
        self.opacity_decay = float(spec.get("opacity_decay", 0.75))
        self.scale_decay = float(spec.get("scale_decay", 0.95))
        self.hue_shift = float(spec.get("hue_shift", 0.08))
        self.history = collections.deque(maxlen=self.depth)

    def process(self, frame: np.ndarray, t: float) -> np.ndarray:
        if self.depth <= 0 or self.opacity_decay <= 0.0:
            return frame
            
        # Add copy of current frame to history
        self.history.append(frame.copy())
        
        if len(self.history) < 2:
            return frame
            
        out = frame.copy()
        n = len(self.history)
        
        # Get current flux to modulate hue shift
        flux = 0.5
        if self.features_at is not None:
            flux = float((self.features_at(t) or {}).get("flux", 0.5) or 0.5)
            
        # Draw history from oldest to newest (index 0 to n-2)
        for i in range(n - 1):
            past_img = self.history[i]
            age = n - 1 - i
            
            scale = self.scale_decay ** age
            opacity = self.opacity_decay ** age
            
            # Scale past frame
            scaled = scale_rotate_image(past_img, scale, angle=0.0)
            
            # Apply hue shift
            shift_val = self.hue_shift * age * (0.3 + 0.7 * flux)
            shifted = hue_shift_channels(scaled, shift_val)
            
            # Additive/screen blend over current composite
            out = blend_frames(out, shifted, "screen", opacity)
            
        return out


class RgbSplit:
    """Post-op reference implementation: chromatic aberration on impact.

    Shifts the R and B channels apart by up to ``amount`` pixels, driven
    by a trigger envelope (e.g. snare hits) — the classic "camera hit"
    glitch that resolves with the drum's decay. Stateless; identity when
    the envelope is at zero, so scenes without hits are untouched.
    """

    def __init__(self, spec: dict, notes: Sequence, fps: int,
                 features_at=None, onset_loader=None):
        tspec = spec.get("trigger") or {}
        self._env = (EnvelopeOpacity(_layer_hits(tspec, notes, onset_loader),
                                     tspec.get("envelope", 0.12))
                     if tspec else None)
        self.amount = float(spec.get("amount", 8.0))
        self.features_at = features_at

    def process(self, frame: np.ndarray, t: float) -> np.ndarray:
        if self._env is not None:
            e = self._env(t)
        elif self.features_at is not None:
            e = float((self.features_at(t) or {}).get("flux", 0.0) or 0.0)
        else:
            e = 0.0
        px = int(round(self.amount * e))
        if px <= 0:
            return frame
        out = frame.copy()
        out[:, :, 0] = np.roll(frame[:, :, 0], px, axis=1)
        out[:, :, 2] = np.roll(frame[:, :, 2], -px, axis=1)
        return out


class CubesLayer:
    """Stage/scenography layer: reactive clips painted on a lattice of cubes
    that a camera flies through, over an otherwise empty solid-color space.

    This is a *stage*, not a generated world: it takes clip footage — the
    content — and shows it on the faces of cubes floating in space. It owns
    its own clip playback (``ClipLibrary`` + ``ClipComposer``), so it is
    self-contained and never touches the global clip base.

    Scene YAML (``source: cubes``)::

        - source: cubes
          clips_dir: C:/path/to/clips     # own clip pool (required)
          bg_color: [0, 0, 0]             # empty-space color
          n_cubes: 40                     # cubes in the periodic corridor
          faces_with_clips: 3             # 0..6 faces showing the clip screen
          face_resolution: 256            # per-face texture size (RAM/CPU)
          samples: 8                      # smooth cube edges (MSAA samples; 0 off)
          crop_faces: true                # center-crop 16:9 clips to fill (no bars)
          one_clip_per_face: false        # false: same screen on all faces;
                                          # true: an independent clip per face-index
          loop_bars: 2                    # camera advances 1 corridor / N bars
          zoom_pulse: {notes: [36], envelope: 0.25}   # kick = forward lurch
          clip_reactivity:                # a ClipComposer config (the "screen")
            clip_per_bar: true
            clip_order: shuffle           # per-face variety comes from seeded streams
            triggers:
              kick: {notes: [36], actions: [reverse]}

    ``one_clip_per_face`` toggles the depth of the recursion: false = a single
    internal ``ClipComposer`` shown on every clip face (Stage 0); true = one
    ``ClipComposer`` per face-index (0..``faces_with_clips``-1), each an
    independent reactive stream (Stage 1). All composers share one decode
    library, so per-face variety costs O(faces) RAM, not O(cubes). Distinct
    faces come from per-face seeds; use ``clip_order: shuffle`` or ``random``
    (``sequential`` keeps faces in lock-step by design).
    """

    def __init__(self, spec: dict, notes: Sequence, width: int, height: int,
                 fps: int, grid=None, features_at=None, onset_loader=None):
        from core.video.clip_library import ClipLibrary
        from core.video.composer import ClipComposer
        self.W, self.H = width, height
        self.fps = fps
        clips_dir = spec.get("clips_dir")
        if not clips_dir:
            raise ValueError("cubes layer requires 'clips_dir'")
        face_res = int(spec.get("face_resolution", 256))

        # one reactive screen shared by all faces (Stage 0), or one per
        # face-index when one_clip_per_face is set (Stage 1) — bounded to the
        # 0..6 face count, never to the cube count.
        k = max(0, min(6, int(spec.get("faces_with_clips", 3))))
        n_screens = k if (spec.get("one_clip_per_face") and k > 0) else 1

        # a single shared library (a decode cache): size it to hold every
        # screen's current clip at once, so per-face variety costs O(faces),
        # not O(cubes), in RAM.
        cache = max(int(spec.get("cache_size", 4)), n_screens + 2)
        # cover = center-crop 16:9 footage to fill the square faces (no bars)
        fit = "cover" if spec.get("crop_faces") else "contain"
        self.lib = ClipLibrary(clips_dir, face_res, face_res, fps,
                               cache_size=cache, fit=fit)

        base_react = dict(spec.get("clip_reactivity") or {})
        base_seed = spec.get("seed")
        self.composers = []
        for i in range(n_screens):
            react = dict(base_react)
            # distinct stream per face (shuffle/random spread apart by seed);
            # keep Stage 0's single-composer seed exactly as before.
            react["seed"] = base_react.get("seed", base_seed) if n_screens == 1 else (
                None if base_seed is None else int(base_seed) + i * 9973)
            comp = ClipComposer(self.lib, grid, notes, react, onset_loader=onset_loader)
            if n_screens > 1 and len(self.lib) > 1:
                comp._first_selection = False           # don't force clip 0 on bar 0
                comp.transport.set_clip(i % len(self.lib))   # distinct start per face
            self.composers.append(comp)

        self.bg = spec.get("bg_color", [0, 0, 0])
        if grid is not None:
            self.loop_s = float(spec.get("loop_bars", 2)) * grid.bar_duration
        else:
            self.loop_s = float(spec.get("loop_seconds", 8.0))
        zspec = spec.get("zoom_pulse") or {}
        self._pulse = (EnvelopeOpacity(_layer_hits(zspec, notes, onset_loader),
                                       zspec.get("envelope", 0.25))
                       if zspec else None)
        self._pulse_gain = float(spec.get("pulse_gain", 0.12))
        from core.cubes import CubeField
        self.field = CubeField(width, height, spec, seed=base_seed, n_screens=n_screens)
        self._seeked = False

    def frame_at(self, t: float) -> np.ndarray:
        if not self._seeked:
            for comp in self.composers:
                comp.seek(t)          # don't dump pre-start events on frame 0
            self._seeked = True
        screens = [comp.frame_at(t) for comp in self.composers]   # one per face-index
        phase = (t / self.loop_s) % 1.0
        if self._pulse is not None:                     # kick = transient lurch
            phase = (phase + self._pulse_gain * self._pulse(t)) % 1.0
        return self.field.render(phase, screens, self.bg)


def build_compositor(base, video_cfg: dict, notes: Sequence,
                     width: int, height: int, onset_loader=None,
                     fps: int = 24, features_at=None, grid=None,
                     masks: Optional[str] = None, span=None) -> "Compositor":
    """Compose ``base`` (ClipComposer) with the scene's extra layers.

    Layers with ``source: clips`` map to the base; unknown sources raise.
    Without a ``layers:`` section, the result is just the base (legacy).
    A layer with ``enabled: false`` is skipped (kept in the scene, left out of the picture).
    A source's ``opacity:`` is a number or a music knob (0..1).
    An FX (a post-op) with ``mix:`` (a number or a music knob, 0..1) shows that much of its
    result over the picture it was given: its dry/wet.
    A source layer with ``fx:`` (a list of FX layers) puts its own picture through them
    before it joins the stack; a ``group`` is a lane of the Arrange window, its layers and
    then its FX (core/video/track_fx.py).
    A layer with ``mask:`` shows only inside or outside the objects of a mask track
    (core/video/matte.py); ``masks`` is the track used when its ``mask:`` names none.
    Layer triggers accept MIDI ``notes`` or ``audio`` onset sources.
    """
    comp = Compositor()
    comp.size = (width, height)
    # no layers: section -> legacy single clips base; a layers: list is used as-is (an
    # empty one: black), so pure-generative scenes work
    from core.video.track_fx import expand_groups
    layers = video_cfg.get("layers")
    layers_cfg = expand_groups([{"source": "clips"}] if layers is None else layers)   # the background lane, spliced
    from core.video import sam_cutout                   # a clip's sam_cutout FX: its cutout (SAM2 once, cached)
    layers_cfg = [sam_cutout.resolve(spec, grid=grid, span=span) for spec in layers_cfg]   # span: the
    # song's seconds being rendered (None: all of it): SAM2 cuts out only what shows there
    if base is None:                                    # no clip montage: the cuts are where blocks begin
        base = BlockCuts(layers_cfg, grid)
    comp.add(BlackCanvas(width, height))                # taken out below when the first layer covers it all
    windows: list = []
    tracks: dict = {}                                   # one mask-track reader per folder, shared
    for spec in layers_cfg:
        if spec.get("enabled", True) is False:         # switched off, kept in the scene
            continue
        src_name = spec.get("source", "clips")
        blend = spec.get("blend", "normal")
        static_op = spec.get("opacity")
        op_fn = (lambda t, v=float(static_op): v) if isinstance(static_op, (int, float)) else None
        if isinstance(static_op, dict):                 # a music knob: how much of it shows, 0..1
            knob = _music_knob("opacity", static_op, notes, features_at, onset_loader, grid,
                               cuts=getattr(base, "cut_times", None))
            op_fn = lambda t, f=knob: min(1.0, max(0.0, float(f(t))))
        window = BarWindow(spec, grid) if "bars" in spec else None
        windows.append(window)
        if window is not None:
            op_fn = (lambda t, w=window, f=op_fn: w(t) * (f(t) if f is not None else 1.0))
        if spec.get("mute"):                            # bars it is hidden in (it goes on underneath:
            hush = BarWindow({"bars": spec["mute"]}, grid)  # a cued character stays in sync)
            op_fn = (lambda t, m=hush, f=op_fn: (1.0 - m(t)) * (f(t) if f is not None else 1.0))
        if src_name == "clips":
            if not hasattr(base, "frame_at"):
                raise ValueError("the scene has a clip montage (source: clips): it needs the clips folder (--clips)")
            comp.add(base, blend if len(comp) else "normal", op_fn)
            continue
        if src_name == "solid":
            src = SolidLayer(width, height, spec.get("color", [255, 255, 255]))
            opacity = op_fn
            trig = spec.get("triggers") or {}
            for name, tspec in trig.items():
                hits = _layer_hits(tspec, notes, onset_loader)
                opacity = EnvelopeOpacity(hits, tspec.get("envelope", 0.1))
            comp.add(src, blend, opacity)
            continue
        if src_name == "cells":
            comp.add(CellsLayer(spec, notes, width, height, fps,
                                features_at=features_at,
                                onset_loader=onset_loader),
                     blend, op_fn)
            continue
        if src_name == "veils":
            comp.add(VeilsLayer(spec, notes, width, height, fps,
                                features_at=features_at,
                                onset_loader=onset_loader, grid=grid),
                     blend if len(comp) else "normal", op_fn)
            continue
        if src_name == "flame":
            comp.add(FlameLayer(spec, notes, width, height, fps,
                                features_at=features_at,
                                onset_loader=onset_loader, grid=grid),
                     blend if len(comp) else "normal", op_fn)
            continue
        if src_name == "eyes":
            comp.add(EyesLayer(spec, notes, width, height, fps,
                               features_at=features_at,
                               onset_loader=onset_loader, grid=grid),
                     blend if len(comp) else "normal", op_fn)
            continue
        if src_name == "mouths":
            comp.add(MouthsLayer(spec, notes, width, height, fps,
                                 features_at=features_at,
                                 onset_loader=onset_loader, grid=grid),
                     blend if len(comp) else "normal", op_fn)
            continue
        if src_name == "ossicone":
            comp.add(OssiconeLayer(spec, notes, width, height, fps,
                                   features_at=features_at,
                                   onset_loader=onset_loader, grid=grid),
                     blend if len(comp) else "normal", op_fn)
            continue
        if src_name == "ferrofluid":
            comp.add(FerrofluidLayer(spec, notes, width, height, fps,
                                     features_at=features_at,
                                     onset_loader=onset_loader, grid=grid),
                     blend if len(comp) else "normal", op_fn)
            continue
        if src_name == "chladni":
            comp.add(ChladniLayer(spec, notes, width, height, fps,
                                  features_at=features_at,
                                  onset_loader=onset_loader, grid=grid),
                     blend if len(comp) else "normal", op_fn)
            continue
        if src_name == "orbiters":
            comp.add(OrbitersLayer(spec, notes, width, height, fps,
                                   features_at=features_at,
                                   onset_loader=onset_loader, grid=grid),
                     blend, op_fn)
            continue
        if src_name == "particles":
            comp.add(ParticlesLayer(spec, notes, width, height, fps,
                                    features_at=features_at,
                                    onset_loader=onset_loader),
                     blend, op_fn)
            continue
        if src_name == "feedback":
            comp.add(FeedbackLayer(spec, notes, fps,
                                   features_at=features_at,
                                   onset_loader=onset_loader),
                     "normal", None)
            continue
        if src_name == "rgb_noise":
            comp.add(RgbNoiseLayer(spec, notes, fps, features_at=features_at,
                                   onset_loader=onset_loader, grid=grid), "normal", None)
            continue
        if src_name == "drops":
            comp.add(DropsLayer(spec, notes, width, height, fps, features_at=features_at,
                                onset_loader=onset_loader, grid=grid), "normal", None)
            continue
        if src_name == "shadertoy":
            toy = ShadertoyLayer(spec, notes, width, height, fps, features_at=features_at,
                                 onset_loader=onset_loader, grid=grid, cuts=getattr(base, "cut_times", None),
                                 default_track=masks, tracks=tracks)
            if toy.is_post:
                comp.add(_ShadertoyPost(toy), "normal", None)
            else:
                comp.add(_ShadertoySource(toy), blend if len(comp) else "normal", op_fn)
            continue
        if src_name == "sandlines":
            comp.add(SandLinesLayer(spec, notes, width, height, fps, features_at=features_at,
                                    onset_loader=onset_loader, grid=grid), "normal", None)
            continue
        if src_name == "shockwave":
            comp.add(ShockwaveLayer(spec, notes, width, height, fps, features_at=features_at,
                                    onset_loader=onset_loader, grid=grid), "normal", None)
            continue
        if src_name == "cast":
            from core.video.cast import CastLayer
            comp.add(CastLayer(spec, notes, width, height, fps, onset_loader=onset_loader,
                               grid=grid, default_track=masks, tracks=tracks), "normal", None)
            continue
        if src_name == "transition":
            from core.video.transition import Transition
            comp.add(Transition(spec, width, height, fps, grid=grid, cuts=getattr(base, "cut_times", None),
                                default_track=masks, tracks=tracks), "normal", None)
            continue
        if src_name == "footage":
            from core.video.footage import Footage
            comp.add(Footage(spec, width, height, tracks=tracks, notes=notes, features_at=features_at,
                             onset_loader=onset_loader, grid=grid), blend if len(comp) else "normal", op_fn)
            continue
        if src_name == "blender":                     # a Blender scene the music moves (core/video/blender_layer.py)
            from core.video.blender_layer import BlenderLayer
            comp.add(BlenderLayer(spec, notes, width, height, fps, features_at=features_at,
                                  onset_loader=onset_loader, grid=grid, span=span),
                     blend if len(comp) else "normal", op_fn)
            continue
        if src_name == "flight":                      # a flat picture, flown over (core/video/flight.py)
            from core.video.flight import FlightLayer
            comp.add(FlightLayer(spec, notes, width, height, fps, features_at=features_at, onset_loader=onset_loader,
                                 grid=grid), blend if len(comp) else "normal", op_fn)
            continue
        if src_name == "ink":                         # ink in water, a simulated fluid (core/video/ink.py)
            from core.video.ink import InkLayer
            comp.add(InkLayer(spec, notes, width, height, fps, features_at=features_at, onset_loader=onset_loader,
                              grid=grid), blend if len(comp) else "normal", op_fn)
            continue
        if src_name == "foam":                        # foam that unseen shapes push about (core/video/foam.py)
            from core.video.foam import FoamLayer
            comp.add(FoamLayer(spec, notes, width, height, fps, features_at=features_at, onset_loader=onset_loader,
                               grid=grid), blend if len(comp) else "normal", op_fn)
            continue
        if src_name == "murmuration":                 # a flock of starlings at dusk (core/video/murmuration.py)
            from core.video.murmuration import MurmurationLayer
            comp.add(MurmurationLayer(spec, notes, width, height, fps, features_at=features_at, onset_loader=onset_loader,
                                      grid=grid), blend if len(comp) else "normal", op_fn)
            continue
        if src_name == "mud":                         # a plain of mud that dries (core/video/mud.py)
            from core.video.mud import MudLayer
            comp.add(MudLayer(spec, notes, width, height, fps, features_at=features_at, onset_loader=onset_loader,
                              grid=grid), blend if len(comp) else "normal", op_fn)
            continue
        if src_name == "refracta":                    # a ribbon of iridescent glass, ray traced (core/video/refracta.py)
            from core.video.refracta import RefractaLayer
            comp.add(RefractaLayer(spec, notes, width, height, fps, features_at=features_at, onset_loader=onset_loader,
                                   grid=grid), blend if len(comp) else "normal", op_fn)
            continue
        if src_name == "jellyfish":                   # a jellyfish of the same glass, swimming up (core/video/jellyfish.py)
            from core.video.jellyfish import JellyfishLayer
            comp.add(JellyfishLayer(spec, notes, width, height, fps, features_at=features_at, onset_loader=onset_loader,
                                    grid=grid), blend if len(comp) else "normal", op_fn)
            continue
        if src_name == "spinor":                      # a core six glass cables hold, turning for ever (core/video/spinor.py)
            from core.video.spinor import SpinorLayer
            comp.add(SpinorLayer(spec, notes, width, height, fps, features_at=features_at, onset_loader=onset_loader,
                                 grid=grid), blend if len(comp) else "normal", op_fn)
            continue
        if src_name == "burn":                        # a picture on paper that burns to the song (core/video/burn.py)
            from core.video.burn import BurnLayer
            comp.add(BurnLayer(spec, notes, width, height, fps, features_at=features_at, onset_loader=onset_loader,
                               grid=grid), blend if len(comp) else "normal", op_fn)
            continue
        if src_name == "glyph_ticker":                # a poster's frame of letters over the picture (core/video/glyph_ticker.py)
            from core.video.glyph_ticker import GlyphTicker
            comp.add(GlyphTicker(spec, notes, width, height, fps, onset_loader=onset_loader, grid=grid,
                                 cuts=getattr(base, "cut_times", None)),
                     blend if len(comp) else "normal", op_fn)
            continue
        if src_name == "group":                       # a lane drawn on its own (core/video/track_fx.py)
            from core.video.track_fx import Group

            def build(layers, given):
                return build_compositor(given, {"layers": layers}, notes, width, height,
                                        onset_loader=onset_loader, fps=fps, features_at=features_at,
                                        grid=grid, masks=masks, span=span)
            comp.add(Group(spec, build, width, height, base), blend if len(comp) else "normal", op_fn)
            continue
        if src_name == "flythrough":
            from core.video.flythrough import FlythroughLayer
            comp.add(FlythroughLayer(spec, notes, width, height, fps, features_at=features_at,
                                     onset_loader=onset_loader, grid=grid, cuts=getattr(base, "cut_times", None)),
                     blend if len(comp) else "normal", op_fn)
            continue
        if src_name == "deep_zoom":
            from core.video.deep_zoom import DeepZoomLayer
            comp.add(DeepZoomLayer(spec, notes, width, height, fps, features_at=features_at,
                                   onset_loader=onset_loader, grid=grid), blend if len(comp) else "normal", op_fn)
            continue
        if src_name == "nebulabrot":
            from core.video.nebulabrot import NebulabrotLayer
            comp.add(NebulabrotLayer(spec, notes, width, height, fps, features_at=features_at,
                                     onset_loader=onset_loader, grid=grid), blend if len(comp) else "normal", op_fn)
            continue
        if src_name == "kaleido_canon":
            from core.video.kaleido_canon import KaleidoCanon
            comp.add(KaleidoCanon(spec, notes, width, height, fps, features_at=features_at,
                                  onset_loader=onset_loader, grid=grid), "normal", None)
            continue
        if src_name == "time_map":
            from core.video.time_map import TimeMap
            comp.add(TimeMap(spec, notes, width, height, fps, features_at=features_at, onset_loader=onset_loader,
                             grid=grid, default_track=masks, tracks=tracks), "normal", None)
            continue
        if src_name == "pixel_sort":
            from core.video.pixel_sort import PixelSort
            comp.add(PixelSort(spec, notes, fps, features_at=features_at, onset_loader=onset_loader, grid=grid,
                               cuts=getattr(base, "cut_times", None)), "normal", None)
            continue
        if src_name == "datamosh":
            from core.video.datamosh import Datamosh
            comp.add(Datamosh(spec, notes, width, height, fps, onset_loader=onset_loader, grid=grid,
                              cuts=getattr(base, "cut_times", None)), "normal", None)
            continue
        if src_name == "liquid":                      # whatever moves, in liquid chrome (core/video/liquid.py)
            from core.video.liquid import LiquidLayer
            comp.add(LiquidLayer(spec, notes, width, height, fps, features_at=features_at,
                                 onset_loader=onset_loader, grid=grid), "normal", None)
            continue
        if src_name == "flame_lens":
            from core.video.flame_lens import FlameLens
            comp.add(FlameLens(spec, notes, width, height, fps, features_at=features_at,
                               onset_loader=onset_loader, grid=grid), "normal", None)
            continue
        if src_name == "meters":
            from core.video.meters import Meters
            comp.add(Meters(spec, notes, width, height, fps, features_at=features_at, onset_loader=onset_loader,
                            grid=grid, cuts=getattr(base, "cut_times", None), show_cuts=not getattr(base, "every_bar", False)),
                     "normal", None)
            continue
        if src_name == "chord_color":
            from core.video.chord_color import ChordColor
            comp.add(ChordColor(spec, notes, fps, features_at=features_at, onset_loader=onset_loader,
                                grid=grid), "normal", None)
            continue
        if src_name == "slitscan":
            comp.add(SlitScanLayer(spec, notes, width, height, fps, features_at=features_at,
                                   onset_loader=onset_loader, grid=grid), "normal", None)
            continue
        if src_name == "grain":
            comp.add(GrainLayer(spec, notes, fps, features_at=features_at,
                                onset_loader=onset_loader, grid=grid), "normal", None)
            continue
        if src_name == "echoes":
            comp.add(EchoesLayer(spec, notes, fps,
                                 features_at=features_at,
                                 onset_loader=onset_loader),
                     "normal", None)
            continue
        if src_name == "rgb_split":
            comp.add(RgbSplit(spec, notes, fps, features_at=features_at,
                              onset_loader=onset_loader), "normal", None)
            continue
        if src_name == "mandelbox":
            comp.add(MandelboxLayer(spec, notes, width, height, fps,
                                    features_at=features_at,
                                    onset_loader=onset_loader, grid=grid),
                     blend, op_fn)
            continue
        if src_name == "mandelbulb":
            comp.add(MandelbulbLayer(spec, notes, width, height, fps,
                                     features_at=features_at,
                                     onset_loader=onset_loader),
                     blend, op_fn)
            continue
        if src_name == "julia":
            comp.add(JuliaLayer(spec, notes, width, height, fps,
                                features_at=features_at,
                                onset_loader=onset_loader),
                     blend, op_fn)
            continue
        if src_name == "cubes":
            comp.add(CubesLayer(spec, notes, width, height, fps,
                                grid=grid, features_at=features_at,
                                onset_loader=onset_loader),
                     blend if len(comp) else "normal", op_fn)
            continue
        raise ValueError(f"unknown layer source {src_name!r}")
    enabled = [spec for spec in layers_cfg if spec.get("enabled", True) is not False]
    if enabled and not _needs_canvas(enabled[0], comp._layers[1][0]):
        comp._layers.pop(0)                             # the first layer fills every frame: it is the base
        comp.names.pop(0)
    off = len(comp) - len(enabled)                      # 1: the black canvas lies under them
    for i, spec in enumerate(enabled):                  # a track's own FX (core/video/track_fx.py)
        src, blend, opacity, matte = comp._layers[i + off]
        if spec.get("fx") and not hasattr(src, "process"):
            from core.video.track_fx import with_fx

            def build(layers, given):
                return build_compositor(given, {"layers": layers}, notes, width, height,
                                        onset_loader=onset_loader, fps=fps, features_at=features_at,
                                        grid=grid, masks=masks, span=span)
            comp._layers[i + off] = (with_fx(src, spec["fx"], build, base, bool(spec.get("spill", False))),
                                     blend, opacity, matte)
    for i, (window, spec) in enumerate(zip(windows, enabled)):   # post-ops are added without opacity:
        src, blend, opacity, matte = comp._layers[i + off]          # their window and mix set it here
        if not hasattr(src, "process"):
            continue
        mix = spec.get("mix")
        if mix is not None:                             # an FX's dry/wet: 0 the picture it got .. 1 its result
            wet = _music_knob("mix", mix, notes, features_at, onset_loader, grid,
                              cuts=getattr(base, "cut_times", None))
            comp._layers[i + off] = (src, blend, (lambda t, w=window, m=wet:
                                                  (w(t) if w is not None else 1.0) * min(1.0, max(0.0, float(m(t))))),
                                     matte)
        elif window is not None:
            comp._layers[i + off] = (src, blend, window, matte)
    for i, spec in enumerate(enabled):
        if spec.get("mask"):
            if i + off == 0:
                raise ValueError("the base layer cannot have a mask (there is nothing below it)")
            src, blend, opacity, _ = comp._layers[i + off]
            comp._layers[i + off] = (src, blend, opacity,
                                     LayerMatte(spec["mask"], width, height, masks, tracks))
    for i, spec in enumerate(enabled):                  # the profile names layers as the scene does
        name = spec.get("source", "clips")
        if spec.get("file"):
            name += " " + Path(str(spec["file"])).stem
        comp.names[i + off] = name
    return comp
