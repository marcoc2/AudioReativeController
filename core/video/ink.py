"""Ink in water: each part of the song lets its own ink into a tank, and the fluid does the rest.

A real simulated fluid (``core/ink``, GPU). Every part has its side of the tank: a part with a ``note`` moves its
nozzle along that side with the melody, a part with a ``chord`` has a nozzle for each note of it.
How loud it is, is how fast and how much ink comes out; its colour is the note's place on the circle of
fifths from the key, as in stained_glass_arc. It is ink, not light: colours over pale water.

    - source: ink
      inks:                         # up to 6 parts
        - {note: {tune: voice.mp3}, level: {tune: voice.mp3, part: level}, from: top, low: 50, high: 76}
        - {note: {tune: bass.mp3}, level: {tune: bass.mp3, part: level}, from: bottom, low: 28, high: 48, width: 1.5}
        - {chord: {struck: {score: input/song/harmony}}, level: {feature: level, audio: guitar.mp3}, from: right}
      drop: {track: drums, notes: [36]}      # a drop of black ink in the middle: it drives the rest outwards
      cut: {track: drums, notes: [38]}       # a blade of clean water across, from one side and then the other
      sprinkle: {track: drums, notes: [42]}  # small drops along the top, left to right with the bar
      stir: {track: drums, notes: [49]}      # the whole tank is stirred, one way and then the other
      turbulence: 1.0               # how curly the flow is (a knob: the mix's level, say)
      tint: 0.0                     # 0..1: the water takes the colour of the chord (a knob: the organ, say)
      harmony: {score: input/song/harmony}   # the chord that tints the water
      key: 0                        # the tonic, 0..11 (C = 0)
      hue: 0.95                     # the tonic's colour, 0..1 round the wheel; a fifth up is a twelfth further
      water: [237, 242, 245]        # the water's own colour; ink shows on dark water too
      palette: [[255, 170, 30], [230, 30, 60]]   # inks of your own in place of the wheel, spread round the circle of fifths
      glow: 0.0                     # 0..1: the ink shines by itself (a knob), for dark water
      drop_color: [0, 0, 0]         # the ink of the drops and the sprinkles
      fade: 0.30                    # how much of the ink is lost a second
      floor: 0.0                    # 0..1 of the frame's height: how much of it is covered below the tank ...
      ceiling: 0.0                  # ... and above it
      since: 219.2                  # the song's second the water is clean at, instead of preroll: the same ink whatever the
                                    # frame rate and wherever the render starts after it
      preroll: 2.0                  # seconds of the song played before the first frame, so there is ink in it

A part also takes ``color: [r, g, b]`` (0..255, its own ink), ``at: 0..1`` (a fixed place along its side),
``width``, ``force``, ``amount`` and ``weight`` (above 0 it sinks, below 0 it rises), 1 as they come.
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

SIDES = {"top": (0.0, -1.0), "bottom": (0.0, 1.0), "left": (1.0, 0.0), "right": (-1.0, 0.0)}


def absorbs(rgb) -> np.ndarray:
    """What an ink of this colour (0..1) takes from the light, one in all on average."""
    a = -np.log(np.clip(np.asarray(rgb, float), 0.045, 1.0))
    return a / max(a.mean(), 1e-6)


class InkLayer:
    """Ink in water, a simulated fluid: each part of the song lets its own ink in from its side of the tank."""

    def __init__(self, spec: dict, notes: Sequence, width: int, height: int, fps: float,
                 features_at=None, onset_loader=None, grid=None):
        from core.ink import InkSystem
        from core.video.layers import _layer_hits, _music_knob
        self.sys = InkSystem(width, height)
        self.Ax, self.Ay = self.sys.A
        self.grid = grid
        knob = lambda name, how: _music_knob(name, how, notes, features_at, onset_loader, grid)     # noqa: E731
        self.parts = []
        for i, part in enumerate(spec.get("inks") or []):
            side = str(part.get("from", "top"))
            if side not in SIDES:
                raise ValueError(f"ink: from {side!r} (use {', '.join(SIDES)})")
            if ("note" in part) == ("chord" in part) and "at" not in part:
                raise ValueError(f"ink: part {i} needs note: or chord: (or at:, a fixed place)")
            color = part.get("color")
            self.parts.append({
                "side": side, "note": knob("note", part["note"]) if "note" in part else None,
                "chord": knob("chord", part["chord"]) if "chord" in part else None,
                "level": knob("level", part.get("level", 1.0)), "at": part.get("at"),
                "low": float(part.get("low", 45)), "high": float(part.get("high", 81)),
                "width": float(part.get("width", 1.0)), "force": float(part.get("force", 1.0)),
                "amount": float(part.get("amount", 1.0)), "weight": float(part.get("weight", 1.0 if side != "bottom" else -1.0)),
                "ink": None if color is None else absorbs(np.asarray(color, float) / 255.0), "was": {}})
        if len(self.parts) > 6:
            raise ValueError("ink: up to six parts")
        hits = lambda k: np.array(sorted(_layer_hits(spec[k], notes, onset_loader, grid)), dtype=float) if spec.get(k) else np.zeros(0)  # noqa: E731
        self.drop, self.cut, self.sprinkle, self.stirs = hits("drop"), hits("cut"), hits("sprinkle"), hits("stir")
        self.turbulence = knob("turbulence", spec.get("turbulence", 1.0))
        self.tint = knob("tint", spec.get("tint", 0.0))
        self.glow = knob("glow", spec.get("glow", 0.0))
        self.harmony = knob("harmony", {"struck": spec["harmony"]}) if spec.get("harmony") else None
        self.key, self.hue = float(spec.get("key", 0)), float(spec.get("hue", 0.95))
        rgb = lambda k: None if spec.get(k) is None else np.asarray(spec[k], float) / 255.0                           # noqa: E731
        self.pale, self.palette, dark = rgb("water"), rgb("palette"), rgb("drop_color")
        if self.palette is not None and (self.palette.ndim != 2 or self.palette.shape[1] != 3):
            raise ValueError("ink: palette is a list of [r, g, b]")
        self.dark = np.ones(3) if dark is None else absorbs(dark)
        self.fade, self.floor = float(spec.get("fade", 0.30)), float(spec.get("floor", 0.0)) * self.Ay
        self.top = self.Ay * (1.0 - float(spec.get("ceiling", 0.0)))
        self.preroll = max(0.0, float(spec.get("preroll", 2.0)))
        self.since = None if spec.get("since") is None else float(spec["since"])
        self.water = None
        self._t: Optional[float] = None

    # ------------------------------------------------------------------ colours and places

    def color(self, note: float) -> np.ndarray:
        """A note's colour, 0..1: its place on the circle of fifths from the key."""
        fifth = ((7.0 * (round(note) - self.key)) % 12.0) / 12.0
        if self.palette is not None:                                     # the nearest of its own inks: no mud between them
            return self.palette[int(fifth * len(self.palette) + 0.5) % len(self.palette)]
        h = self.hue + fifth
        return np.clip(np.abs((h + np.array([0.0, 2 / 3, 1 / 3])) % 1.0 * 6.0 - 3.0) - 1.0, 0.0, 1.0)

    def _place(self, side: str, along: float):
        """A nozzle on a side of the tank, ``along`` 0..1 of it."""
        u = 0.10 + 0.80 * float(np.clip(along, 0.0, 1.0))
        if side in ("top", "bottom"):
            return u * self.Ax, self.top - 0.012 if side == "top" else self.floor + 0.012
        return 0.012 if side == "left" else self.Ax - 0.012, self.floor + u * (self.top - self.floor)

    @staticmethod
    def _notes(packed: float) -> list:
        v = int(packed + 0.5)
        if v % 128 == 0:
            return []
        out = [v % 128]
        for d in (128, 4096, 131072):
            s = (v // d) % 32
            if s == 0:
                break
            out.append(out[-1] + s)
        return out

    # ------------------------------------------------------------------ the song into the tank

    def _jets(self, t: float) -> list:
        from core.ink import STEP
        jets = []
        for part in self.parts:
            level = float(np.clip(part["level"](t), 0.0, 1.5))
            if part["chord"] is not None:
                ns = self._notes(part["chord"](t))
                nozzles = [(k, n, (k + 0.5) / len(ns)) for k, n in enumerate(ns)]
            else:
                n = part["note"](t) if part["note"] is not None else self.key
                along = part["at"] if part["at"] is not None else (n - part["low"]) / max(part["high"] - part["low"], 1e-6)
                nozzles = [(0, n, along)]
            for k, n, along in nozzles:
                x, y = self._place(part["side"], along)
                px, py = part["was"].get(k, (x, y))
                x, y = px + (x - px) * (1 - np.exp(-STEP / 0.035)), py + (y - py) * (1 - np.exp(-STEP / 0.035))     # the nozzle glides
                part["was"][k] = (x, y)
                if level < 0.04:
                    continue
                dx, dy = SIDES[part["side"]]
                speed = part["force"] * (0.25 + 1.05 * level)
                sway = 0.20 * np.sin(2.3 * t + 1.7 * k + len(jets)) + 0.16 * np.sin(9.1 * t + 2.9 * len(jets))                           # no jet is quite straight
                ink = part["ink"] if part["ink"] is not None else absorbs(self.color(n))
                full = part["amount"] * (0.35 + 1.05 * level)
                jets.append((px, py, x, y, speed * (dx + sway * abs(dy)), speed * (dy + sway * abs(dx)), 0.021 * part["width"] * (0.7 + 0.5 * level),
                             0.55, *(ink * full), part["weight"] * full * 0.35))
        return jets

    def _drums(self, t: float, jets: list):
        from core.ink import STEP
        drops, stir = [], (0.5 * self.Ax, 0.5, 0.0, 0.5)
        mid = (0.5 * self.Ax, 0.5 * (self.floor + self.top))
        age = lambda times: (t - times[i], i) if (i := int(np.searchsorted(times, t, side="right")) - 1) >= 0 else (9.0, 0)      # noqa: E731
        a, _ = age(self.drop)
        if a < 0.10 + STEP:
            r = 0.055
            push = lambda s: 46.0 * (1.0 - s / 0.10) if 0.0 <= s < 0.10 else 0.0                                      # noqa: E731
            if a < STEP:                                                  # the ink all at once, in a ring of clean water (it shows on ink too)
                jets.append((*mid, *mid, 0.0, 0.0, r * 2.3, 0.0, 0.0, 0.0, 0.0, 0.0))
                jets.append((*mid, *mid, 0.0, 0.0, r, 0.0, *(2.8 * self.dark), 0.0))
            drops.append((*mid, r * 1.4, push(a), push(a - STEP)))
        a, i = age(self.cut)
        if a < 0.17:
            way = 1.0 if i % 2 == 0 else -1.0
            x0, x1 = (0.5 * self.Ax + way * self.Ax * (1.16 * u / 0.17 - 0.58) for u in (a, a + STEP))
            y = mid[1] + 0.16 * (0.5 * self.Ay) * np.sin(i * 2.4)
            jets.append((x0, y, x1, y, way * 3.2, 0.0, 0.046, 0.8, 0.0, 0.0, 0.0, 0.0))
        a, i = age(self.sprinkle)
        if a < 0.05:
            at = self.grid.phase(self.sprinkle[i] + 0.01) if self.grid is not None else (i % 8) / 8.0
            x, y = self._place("top", at)
            jets.append((x, y - 0.07, x, y - 0.07, 0.0, -0.9, 0.016, 0.6, *(1.7 * self.dark), 0.6))
        a, i = age(self.stirs)
        if a < 0.6:
            stir = (*mid, (1.0 if i % 2 == 0 else -1.0) * 26.0 * (1.0 - a / 0.6), 0.42)
        return drops, stir

    def _step(self, t: float) -> None:
        jets = self._jets(t)
        drops, stir = self._drums(t, jets)
        self.sys.step(jets, drops, stir, whirl=5.0 * float(np.clip(self.turbulence(t), 0.0, 3.0)), fade=self.fade)
        pale = np.array([0.93, 0.95, 0.96]) if self.pale is None else self.pale
        lift = 0.45 if self.pale is None else 0.45 * self.pale
        if self.harmony is not None:
            ns = self._notes(self.harmony(t))
            if ns:
                pale = pale + (lift + 0.55 * self.color(ns[0]) - pale) * 0.55 * float(np.clip(self.tint(t), 0.0, 1.0))
        self.water = pale if self.water is None else self.water + (pale - self.water) * 0.08

    def frame_at(self, t: float) -> np.ndarray:
        from core.ink import STEP
        if self._t is None or t < self._t - 1e-6 or t - self._t > 1.0:       # a new start: the water is clean
            self.sys.clear()
            self._t, self.water = t - self.preroll - STEP if self.since is None or self.since > t else self.since, None
            for part in self.parts:
                part["was"] = {}
        for _ in range(int(np.floor((t - self._t) / STEP + 1e-3))):
            self._t += STEP
            self._step(self._t)
        return self.sys.render(self.water if self.water is not None else (0.93, 0.95, 0.96), glow=float(np.clip(self.glow(self._t), 0.0, 2.0)))
