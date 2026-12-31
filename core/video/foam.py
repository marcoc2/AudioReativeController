"""Foam seen from above, pushed about by unseen shapes: the harmony draws glyphs in it and the drums send rings through.

A thin 3D fluid with height and shadow (``core/foam_volume``, GPU). Nothing is drawn: a ring or a line shows because the
foam cannot stand there. A kick sends a wide ring out from the middle, a snare a thin quick one, a hat a ripple; each chord has a
glyph of its own, by its place on the circle of fifths from the key, so the same chord always brings the same one.
A crash blows it all to dust (millions of grains, ``core/foam``), and the foam grows again from the middle.

    - source: foam
      kick: {track: drums, notes: [36]}
      snare: {track: drums, notes: [38]}
      hat: {track: drums, notes: [42]}
      burst: {track: drums, notes: [49]}     # all to dust, and it grows again
      glyph: {struck: {score: input/song/harmony, snap: "off"}}   # the chord that draws (leave it out: glyph 0 stays)
      key: 0                        # the tonic, 0..11 (C = 0): its chord draws the box with the lenses
      size: 1.0                     # 0..1: how far the foam reaches (a knob: the voice, say)
      heart: 0.5                    # 0..1: how big the disc in the middle is (a knob: the bass, say)
      whirl: 0.3                    # how fast the foam turns, either way (a knob: a guitar, say)
      light: 1.0                    # how bright it is (a knob)
      grow: 2.0                     # bars the foam takes to grow back
      dark: 0.35                    # bars of nothing but dust before it does
      height: 0.075                 # how thick the foam is, in short sides of the frame
      puff: 1.0                     # how much the middle heaves
      pale: [204, 214, 235]         # the foam's colour in the light ...
      deep: [107, 97, 138]          # ... and in the shade
      grains: 1500000               # of dust
      fine: 900                     # cells of foam across the short side
      preroll: 3.0                  # seconds of the song played before the first frame, so there is foam in it
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

PI = float(np.pi)
SIDES, LENSES = (0.404, 3.0, 0.0, 0.004, 0, 0, 0, 0), (0.622, 0.400, 0.19, 0.016, 0, 0, 0, 1)


def _box(w, h=None, corner=0.004, groove=0.008, turn=0.0):
    return (w, w if h is None else h, corner, groove, 0.0, 0.0, turn, 0)


def _sided(n, wide, turn=0.0, groove=0.008):
    return (wide, 0.0, 0.0, groove, 0.0, 0.0, turn, n)


def _ring(r, y=0.0, groove=0.008):
    return (r, r, r, groove, 0.0, y, 0.0, 0)


# a glyph for each step of the circle of fifths from the key: up to three walls (core/foam). Plain geometry on purpose:
# no crossed triangles, no cross in a ring, nor any other sign that already means something to people
GLYPHS = (
    (_box(0.404), SIDES, LENSES),                                                    # the key's own
    (_ring(0.31, 0.27), _ring(0.31, -0.27), _box(0.404, 0.68)),                      # two rings that share the middle
    (_box(0.404, 0.21), _box(0.25, turn=PI / 4), _box(3.0, 0.60)),
    (_sided(6, 0.36), _box(3.0, 0.52), _sided(6, 0.22, PI / 6)),
    (_box(0.24, 0.72, 0.24), _box(0.404), SIDES),                                    # a capsule through a box
    (_sided(8, 0.40), _sided(4, 0.23), _box(3.0, 0.56)),
    (_box(0.40, 0.68, 0.40), _ring(0.40), SIDES),                                    # a ring in an oval
    (_box(0.31, turn=PI / 4), _box(0.404, 0.56), _box(3.0, 0.68)),                   # a diamond in a frame
    (_sided(8, 0.40, PI / 8), _box(0.24), LENSES),                                   # an octagon, a box in it
    (_sided(12, 0.41), _sided(6, 0.25), _box(0.404, 0.70)),
    (_sided(6, 0.40, PI / 6), _box(0.23, 0.70, 0.23), _box(3.0, 0.50)),              # a hexagon, a capsule through it
    (_sided(6, 0.40, PI / 6), _sided(6, 0.24, PI / 6), _box(3.0, 0.62)),
)
SHOTS = {"kick": (1.05, 0.021, 0.62, 1.0, 0.045, 0.70, 0.074), "snare": (1.50, 0.010, 0.75, 1.0, 0.028, 0.55, 0.052),
         "hat": (0.95, 0.0045, 0.35, 0.55, 0.022, 0.18, 0.050)}    # speed, half groove, carries, lip, behind, rings left, apart


class FoamLayer:
    """Foam from above: the drums send rings through it, the chords draw glyphs in it, a crash blows it to dust."""

    def __init__(self, spec: dict, notes: Sequence, width: int, height: int, fps: float, features_at=None, onset_loader=None, grid=None):
        from core.foam import FoamSystem
        from core.foam_volume import FoamVolume
        from core.video.layers import _layer_hits, _music_knob
        self.sys = FoamSystem(width, height, int(spec.get("grains", 1_500_000)), int(spec.get("seed", 0)))     # only the dust shows
        self.foam = FoamVolume(width, height, int(spec.get("fine", 900)))
        self.height, self.puff = float(spec.get("height", 0.075)), float(spec.get("puff", 1.0))
        knob = lambda name, how: _music_knob(name, how, notes, features_at, onset_loader, grid)     # noqa: E731
        hits = lambda k: np.array(sorted(_layer_hits(spec[k], notes, onset_loader, grid)), dtype=float) if spec.get(k) else np.zeros(0)  # noqa: E731
        self.shots = {k: hits(k) for k in SHOTS}
        self.bursts = hits("burst")
        self.size, self.heart = knob("size", spec.get("size", 1.0)), knob("heart", spec.get("heart", 0.5))
        self.whirl, self.light = knob("whirl", spec.get("whirl", 0.3)), knob("light", spec.get("light", 1.0))
        self.glyph = knob("glyph", spec["glyph"]) if spec.get("glyph") else None
        self.key = int(spec.get("key", 0))
        self.bar = float(grid.bar_duration) if grid is not None else 2.0
        self.grow, self.dark = float(spec.get("grow", 2.0)) * self.bar, float(spec.get("dark", 0.35)) * self.bar
        rgb = lambda k, d: tuple(np.asarray(spec.get(k, d), float) / 255.0)                         # noqa: E731
        self.pale, self.deep = rgb("pale", (204, 214, 235)), rgb("deep", (107, 97, 138))
        self.preroll = max(0.0, float(spec.get("preroll", 3.0)))
        self._t: Optional[float] = None

    # ------------------------------------------------------------------ what the song does

    def _since(self, times, t: float) -> float:
        i = int(np.searchsorted(times, t, side="right")) - 1
        return t - float(times[i]) if i >= 0 else 1e9

    def reach(self, t: float) -> float:
        """0..1: how much of the foam has grown since the last burst."""
        u = np.clip((self._since(self.bursts, t) - self.dark) / max(self.grow, 1e-3), 0.0, 1.0)
        return float(u ** 1.5 * (2.5 - 1.5 * u))

    def fronts(self, t: float) -> list:
        """The rings on their way out, oldest first."""
        out = []
        for name, (speed, groove, carries, lip, behind, left, apart) in SHOTS.items():
            times = self.shots[name]
            for t0 in times[np.searchsorted(times, t - 1.1):np.searchsorted(times, t, side="right")]:
                a = t - float(t0)
                out.append((a, (speed * a, groove * min(1.0, a / 0.05), speed, carries, lip, behind, left, apart)))
        return [row for _, row in sorted(out, key=lambda x: -x[0])][-16:]

    def glyph_of(self, packed: float) -> int:
        root = int(packed + 0.5) % 128
        return 0 if root == 0 else ((root - self.key) * 7) % 12

    def _walls(self, t: float) -> list:
        want = self.glyph_of(self.glyph(t)) if self.glyph is not None else 0
        if want != self._want:
            self._was, self._want, self._changed = self._want, want, t
        a, loose = t - self._changed, self._since(self.bursts, t)
        opens = np.clip(a / 0.22, 0.0, 1.0) * np.clip((loose - self.dark) / 0.3, 0.0, 1.0)
        rows = [(*w[:3], w[3] * float(opens), *w[4:]) for w in GLYPHS[want]] if opens > 0.02 else []
        if self._was is not None and a < 0.16 and loose > self.dark:
            rows += [(*w[:3], w[3] * (1.0 - a / 0.16), *w[4:]) for w in GLYPHS[self._was]]
        heart = 0.07 + 0.13 * self._heart
        if opens > 0.02:
            rows.insert(0, (heart, heart, heart, 0.0045 * float(opens), 0.0, 0.0, 0.0, 0))
        return rows[:8]

    def _step(self, t: float) -> None:
        from core.foam import STEP
        self._heart += (float(np.clip(self.heart(t), 0.0, 1.0)) - self._heart) * (1 - np.exp(-STEP / 0.08))
        blown = np.searchsorted(self.bursts, t, side="right") > np.searchsorted(self.bursts, self._last, side="right")     # (each burst once)
        self._last = t
        full = self.reach(t) * (0.72 + 0.28 * float(np.clip(self.size(t), 0.0, 1.0)))
        fronts, walls, size = self.fronts(t), self._walls(t), max(0.93 * full, 1e-3)
        self.foam.step(fronts, walls, size=size, ragged=0.10 + 0.10 * (1 - full), puff=self.puff, height=self.height, whirl=float(self.whirl(t)), burst=0.9 if blown else 0.0, now=t)
        self.sys.step(fronts, walls, size=size, ragged=0.12 + 0.18 * (1 - full), drift=0.09, whirl=float(self.whirl(t)),
                      boil=1.2, life=1.7, billow=1.5, under=0.08, burst=0.95 if blown else 0.0, field=(0.525, 0.86), now=t)

    def frame_at(self, t: float) -> np.ndarray:
        from core.foam import STEP
        if self._t is None or t < self._t - 1e-6 or t - self._t > 1.0:       # a new start
            self.sys.clear()
            self.foam.clear()
            self._t, self._want, self._was, self._changed, self._heart = t - self.preroll - STEP, None, None, t - 99.0, 0.5
            self._last = self._t
        for _ in range(int(np.floor((t - self._t) / STEP + 1e-3))):
            self._t += STEP
            self._step(self._t)
        loose = self._since(self.bursts, t)
        light, dust = 1.05 * float(np.clip(self.light(t), 0.0, 2.0)), 0.9 + 2.3 * float(np.exp(-loose / 0.15)) if loose < 4.0 else 0.0
        img = self.foam.render(light=light, pale=self.pale, deep=self.deep)
        if dust > 0.0:                                                      # laid over as light
            img = 255 - ((255 - img.astype(np.uint16)) * (255 - self.sys.render(foam=False, light=1.24 * light, dust=dust, pale=self.pale, deep=self.deep)) // 255).astype(np.uint8)
        return img
