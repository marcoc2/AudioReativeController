"""Burning paper: a picture printed on photo paper burns to the song, and what is behind it shows.

The paper, the flames, the smoke and the ash are "Burn After Viewing" by Nagarjuna Kumarappan (MIT), run in a
Chrome without a window (``core/burn``, which says what it needs). The paper always lasts ``lasts`` bars: the
music says when things happen to it, and the fire hurries or waits so that it is all gone by the end.

    - source: burn
      image: under                  # what is printed: a picture (cover.png), or under: the picture below, as it is when the paper is hung
      images: []                    # several ([a.png, b.png]), one sheet after the other, in place of image
      behind: under                 # what is on the wall: under (the picture below, moving), wall (paint) or a picture
      light: {track: drums, notes: [36]}     # lights the paper: a bar's first hit in a new place, the others fan the fire
                                    # (without it: a new place each bar)
      every: bar                    # hit: every hit lights a new place
      spark: {track: drums, notes: [38]}     # a burst of embers
      tear: {track: drums, notes: [49]}      # tears the paper in two, and a half falls; near the end, all that is left falls
      flames: 1.0                   # 0..2: how much flame the paper gives (a knob: the bass, say)
      wind: 0.0                     # -1..1: blows the fire to the left or to the right (a knob: the voice, say)
      glow: 0.0                     # 0..1: how much the picture behind shines by itself, besides the light it takes (a knob)
      lasts: 8                      # bars a sheet lasts
      from:                         # the bar the first sheet is lit at (without it: the first of the layer's bars:, or bar 1)
      repeat: true                  # another sheet when one is gone; false: what is behind stays (a transition)
      dark: 0.14                    # 0..1: how much of the room's light is left once it burns (a knob)
      dark_after: 2.6               # bars until the room is that dark
      move: 1.0                     # 0..2: how much the paper turns and the camera moves (a knob)
      size: 1.0                     # 0.5..1.5: how much of the frame the paper takes (a knob)
      paint: [58, 72, 68]           # the wall's colour, with behind: wall
      seed: 1                       # another number, another fire

Once the paper has let go, the picture behind comes up to its own full colours. A sheet burns from its first
moment, so starting in the middle of one takes some seconds before the first frame (about 25 steps' work a
frame's); the frames after come one by one.
"""
from __future__ import annotations

import weakref
from pathlib import Path
from typing import Optional, Sequence

import cv2
import numpy as np

EARLY = 1.5                  # steps: what is done to the paper shows a step later
KICK_SPARKS, SPARKS, TEAR_SPARKS = 14, 45, 170
# share of the sheet's life: yaw, pitch, roll, distance (1: the paper fits), where the camera looks (cm)
PATH = ((0.0, -0.30, -0.30, 0.00, 0.98, 0.0, 1.0), (0.25, 0.16, -0.16, 0.03, 0.93, 0.3, 1.6),
        (0.44, 0.36, -0.10, -0.02, 0.96, 0.3, 1.4), (0.69, -0.12, 0.12, -0.05, 0.84, 0.4, 3.2),
        (0.94, -0.36, -0.04, 0.02, 0.86, 0.3, 4.0), (1.0, -0.42, -0.08, 0.02, 1.0, 0.0, 1.2))
TEARS = ((0.20, -0.29), (-0.55, 0.10), (0.85, 0.05), (-0.20, 0.25))        # angle (radians), how far off the middle


def ease(keys: Sequence, x: float) -> np.ndarray:
    """``(place, values...)`` read at ``x``, easing from one to the next."""
    k = max(0, min(len(keys) - 2, int(np.searchsorted([key[0] for key in keys], x, side="right")) - 1))
    a, b = keys[k], keys[k + 1]
    s = float(np.clip((x - a[0]) / max(b[0] - a[0], 1e-9), 0.0, 1.0))
    s = s * s * (3.0 - 2.0 * s)
    return np.asarray(a[1:], float) + (np.asarray(b[1:], float) - np.asarray(a[1:], float)) * s


def cover(image: np.ndarray, width: int, height: int) -> np.ndarray:
    """The picture filling a frame, its middle kept."""
    h, w = image.shape[:2]
    scale = max(width / w, height / h)
    big = cv2.resize(image, (max(width, round(w * scale)), max(height, round(h * scale))),
                     interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    y, x = (big.shape[0] - height) // 2, (big.shape[1] - width) // 2
    return big[y:y + height, x:x + width].copy()


def read_picture(path) -> np.ndarray:
    data = np.fromfile(str(path), np.uint8) if Path(path).is_file() else np.zeros(0, np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if image is None:
        raise FileNotFoundError(f"burn: no picture at {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


class BurnLayer:
    """A picture printed on paper burns to the song: hits light it, fan it and tear it, and what is behind shows."""

    def __init__(self, spec: dict, notes: Sequence, width: int, height: int, fps: float,
                 features_at=None, onset_loader=None, grid=None):
        from core.video.layers import _layer_hits, _music_knob
        self.W, self.H, self.grid = width, height, grid
        knob = lambda name, default: _music_knob(name, spec.get(name, default), notes, features_at, onset_loader, grid)  # noqa: E731
        hits = lambda k: np.array(sorted(_layer_hits(spec[k], notes, onset_loader, grid)), float) if spec.get(k) else None  # noqa: E731
        self.lights, self.sparks, self.tears = hits("light"), hits("spark"), hits("tear")
        self.flames, self.wind, self.glow = knob("flames", 1.0), knob("wind", 0.0), knob("glow", 0.0)
        self.every = str(spec.get("every", "bar"))
        if self.every not in ("bar", "hit"):
            raise ValueError(f"burn: every {self.every!r} (use bar or hit)")
        self.lasts = float(spec.get("lasts", 8))
        if self.lasts < 1:
            raise ValueError("burn: lasts is at least one bar")
        self.repeat = bool(spec.get("repeat", True))
        self.dark, self.move, self.size = knob("dark", 0.14), knob("move", 1.0), knob("size", 1.0)
        self.dark_after = float(spec.get("dark_after", 2.6))
        self.seed = int(spec.get("seed", 1))
        paint = np.asarray(spec.get("paint", [58, 72, 68]), float) / 255.0
        self.paint = [(paint ** 2.2).tolist(), (0.24 * paint ** 2.2).tolist()]        # in the light, and in the shade
        named = spec.get("images") or [spec.get("image") or "under"]
        self.images = [name if name == "under" else read_picture(name) for name in named]
        behind = spec.get("behind") or "under"
        self.behind = behind if behind in ("under", "wall") else cover(read_picture(behind), width, height)
        self.starts = self._starts(spec)
        self._stage, self._back = None, None
        self._at: Optional[tuple] = None                                 # (the sheet on the stage, steps it has taken)
        self._plan: Optional[tuple] = None

    # ------------------------------------------------------------------ the sheets, in song time

    def _starts(self, spec: dict) -> list:
        """The bars (0-based) a first sheet is lit at."""
        if spec.get("from") is not None:
            return [int(spec["from"]) - 1]
        bars = spec.get("bars")
        if not bars:
            return [0]
        return sorted(int(b[0]) - 1 for b in (bars if isinstance(bars[0], (list, tuple)) else [bars]))

    def _bar_time(self, bar: float) -> float:
        if self.grid is None:
            return 2.0 * bar
        whole = int(np.floor(bar))
        a = self.grid.bar_start(whole)
        return a + (bar - whole) * (self.grid.bar_start(whole + 1) - a)

    def _sheet(self, t: float) -> tuple:
        """(number, first bar) of the sheet that burns at ``t``."""
        now = t + 1e-4
        bar = self.grid.bar_index(now) if self.grid is not None else int(np.floor(now / 2.0))
        first = max([b for b in self.starts if b <= bar] or [self.starts[0]])
        n = max(0, int((bar - first) // self.lasts)) if self.repeat else 0
        return n, first + n * self.lasts

    def _bars_of(self, times: np.ndarray, first: float) -> np.ndarray:
        """Song seconds as bars since ``first``."""
        if self.grid is None:
            return times / 2.0 - first
        out = []
        for x in times:
            k = self.grid.bar_index(float(x) + 1e-4)
            a = self.grid.bar_start(k)
            out.append(k + (x - a) / (self.grid.bar_start(k + 1) - a) - first)
        return np.array(out, float)

    def plan(self, first: float) -> dict:
        """What happens to the sheet lit at bar ``first``: seconds since then, and how much is to be left when."""
        if self._plan is not None and self._plan[0] == first:
            return self._plan[1]
        t0, t1 = self._bar_time(first), self._bar_time(first + self.lasts)
        inside = lambda times: times[(times >= t0 - 1e-3) & (times < t1 - 1e-3)] if times is not None else np.zeros(0)  # noqa: E731
        lights, fans = [], []
        if self.lights is None:
            lights = [self._bar_time(first + k) for k in range(int(np.ceil(self.lasts)))]
        else:
            seen = set()
            for x, bar in zip(inside(self.lights), self._bars_of(inside(self.lights), first)):
                k = int(np.floor(bar + 1e-3))
                (fans if self.every == "bar" and k in seen else lights).append(float(x))
                seen.add(k)
            if not lights:
                lights = [t0]                                            # nobody plays: it is lit all the same
        tears = [float(x) for x in inside(self.tears)]
        life = t1 - t0
        late = [x for x in tears if x > t0 + 0.75 * life]
        release = late[0] if late else self._bar_time(first + self.lasts - min(0.5, 0.25 * self.lasts))
        tears = [x for x in tears if x < release]
        left = [(0.0, 1.0)]
        share = 0.88
        for x in tears:                                                  # a part of the paper falls with each
            now = x - t0
            if now > left[-1][0]:
                left.append((now, max(0.30, min(left[-1][1], share))))
            left.append((min(now + 0.12 * life, 0.9 * (release - t0)), max(0.25, left[-1][1] - 0.33)))
            share = left[-1][1] - 0.05
        left = [k for i, k in enumerate(left) if i == 0 or k[0] > left[i - 1][0]]
        left += [(release - t0, 0.16), (life, 0.0)]
        plan = {"start": t0, "life": life, "lights": np.array(lights) - t0, "fans": np.array(fans) - t0,
                "sparks": inside(self.sparks) - t0, "tears": np.array(tears) - t0, "release": release - t0, "left": left,
                "bar": self._bar_time(first + 1) - t0}
        self._plan = (first, plan)
        return plan

    def _step(self, plan: dict, n: int) -> dict:
        """The orders of step ``n`` (core/burn/stage.js)."""
        from core.burn import STEP
        t, life = n * STEP, plan["life"]
        a, b = (n - 1 + EARLY) * STEP if n else -np.inf, (n + EARLY) * STEP
        count = lambda times: int(((times > a) & (times <= b)).sum())    # noqa: E731
        lights, fans, torn = count(plan["lights"]), count(plan["fans"]), count(plan["tears"])
        letting_go = a < plan["release"] <= b
        before = int((plan["tears"] <= a).sum())
        tears = [TEARS[(before + k) % len(TEARS)] for k in range(torn)]
        if letting_go:
            tears = [(0.5, 0.2), (-0.75, -0.16), (1.45, 0.05)]
        song, path = plan["start"] + t, ease(PATH, t / life)
        move, size = float(np.clip(self.move(song), 0.0, 2.0)), float(np.clip(self.size(song), 0.2, 3.0))
        path[:3] *= move
        path[3] = (0.93 + (path[3] - 0.93) * move) / size
        path[4:] *= (0.4 + 0.6 * move) / size
        after, dark = min(self.dark_after * plan["bar"], 0.5 * life), float(np.clip(self.dark(song), 0.0, 1.0))
        return {
            "t": t, "dt": STEP, "camera": path.tolist(),
            "room": float(ease(((0.0, 1.0), (0.4 * after, 0.15 * dark + 0.85), (after, dark)), t)[0]),
            "left": float(ease(plan["left"], t)[0]),
            "flames": float(np.clip(self.flames(song), 0.0, 2.5)), "wind": float(np.clip(self.wind(song), -1.0, 1.0)),
            "shine": float(np.clip(self.glow(song), 0.0, 1.0)),
            "light": lights, "fan": 1.6 if tears else 1.0 if lights + fans else 0.0,
            "sparks": KICK_SPARKS * (lights + fans) + SPARKS * count(plan["sparks"]) + (TEAR_SPARKS if tears else 0),
            "tears": tears, "release": bool(letting_go),
        }

    # ------------------------------------------------------------------ frames

    def _hang(self, number: int, below: Optional[np.ndarray]) -> None:
        """A new sheet on the stage."""
        from core import burn
        if self._stage is None or self._stage.closed:
            self._stage = burn.borrow()
            self._back = weakref.finalize(self, burn.give_back, self._stage)
        image = self.images[number % len(self.images)]
        if isinstance(image, str):                                       # under
            image = below if below is not None else np.full((self.H, self.W, 3), 236, np.uint8)
        self._stage.reset(image, self.W, self.H, self.seed * 1000 + number, self.paint)

    def _frame(self, t: float, below: Optional[np.ndarray]) -> np.ndarray:
        from core.burn import STEP
        number, first = self._sheet(t)
        plan = self.plan(first)
        since = max(0.0, t - plan["start"])
        behind = below if isinstance(self.behind, str) and self.behind == "under" else None if isinstance(self.behind, str) else self.behind
        if behind is not None and since >= plan["life"] - 1e-6:          # gone, and no other comes
            return behind.copy()
        n = int(np.floor(since / STEP + 1e-3)) + 1                       # steps taken by then
        sheet = (number, first)
        if self._stage is None or self._stage.closed or self._at is None or self._at[0] != sheet or self._at[1] > n:
            self._at = None
            self._hang(number, below)
            self._at = (sheet, 0)
        taken = self._at[1]
        self._at = None                                                  # unknown, if this fails half way
        out = self._stage.run([self._step(plan, k) for k in range(taken, n)], behind)
        self._at = (sheet, n)
        if behind is not None:                                           # it comes up to its own colours at the end
            start = 0.5 * (plan["release"] + plan["life"])
            x = float(np.clip((since - start) / max(plan["life"] - start, 1e-6), 0.0, 1.0))
            if x > 0.0:
                x = x * x * (3.0 - 2.0 * x)
                out = cv2.addWeighted(out, 1.0 - x, behind, x, 0.0)
        return out

    def frame_at_over(self, below: np.ndarray, t: float) -> np.ndarray:
        return self._frame(t, below)

    def frame_at(self, t: float) -> np.ndarray:
        """As the first layer: nothing below, so what would be ``under`` is a white sheet or the wall."""
        return self._frame(t, None)
