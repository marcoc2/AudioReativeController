"""The ``mud`` layer: a plain of mud that dries as the song goes, flown over. GPU (core/mud.py).

    layers:
      - source: mud
        kick: {track: drums, notes: [36]}       # the ground breaks there, and the cracks run out
        snare: {track: drums, notes: [38]}      # a wave through the ground; a soft hit (a ghost note) is a small one
        tick: {track: drums, notes: [51]}       # a drop, later a pock in the crust: the bar, left to right
        bass: {audio: stems/bass.mp3}           # each attack bursts a bubble that swelled before it; under a crust, it lights the cracks
        glow: {feature: level, audio: stems/bass.mp3, ...}      # the light under the crust
        haze: {feature: level, audio: stems/organ.mp3, ...}     # the light on the horizon
        harmony: {track: organ}                 # the chord: the colour of both
        note: {tune: stems/solo.mp3, part: note}                # a river drawn ahead: how far right it runs
        level: {tune: stems/solo.mp3, part: level}              # and how wide
        low: 57, high: 83                       # the notes at the left and at the right end
        scale: [0, 2, 4, 5, 7, 9, 11]           # the pitch classes it may be coloured by: a bend keeps the colour it is near
        dries: [20, 28]                         # bars: soft mud before the first, desert from the second on
        dry: 0.5                                # or a knob, 0..1

The camera goes on at an even pace, so the ground is the song written down: a line across it at every bar (a 6/4 bar is longer
than a 5/4 one), the hits between them where they were played, and the river the melody drew.

    pace: 0.85        # how far the camera goes in a second (its height is 1)
    key: 4            # the pitch class drawn in ``hue``; the others go round by fifths
    hue: 0.95
    lead: 0.45        # seconds a bubble swells before it bursts
    pen: 2.7          # how far ahead the river is drawn
    horizon: 0.7      # its place in the picture, from the bottom
    camera: {from: 111, keys: [...]}      # core/flight.py: eye [beside the way, over it, 0], to [.., .., ahead]
    samples: 2        # a pixel's rays, across and down
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from core.flight import Flight

KICK, SNARE, TICK, BUBBLE = 1.75, 2.35, 1.45, 2.0        # how far ahead of the camera each one lands
SIDE = 0.52                                              # and how far to the side
TURNS = 120.0                                            # places a second the river is known at
BEND, HELD = 30, 10                                      # places it takes to bend to a new note, and to take its colour


class MudLayer:
    """A plain of mud that dries: kicks crack it, the bass boils under it, the solo draws a river in it."""

    def __init__(self, spec: dict, notes: Sequence, width: int, height: int, fps: float,
                 features_at=None, onset_loader=None, grid=None):
        from core.mud import MudPlain
        from core.video.layers import _layer_events, _music_knob
        self.sys = MudPlain(width, height, samples=int(spec.get("samples", 2)))
        self.grid = grid
        knob = lambda name, d: _music_knob(name, spec.get(name, d), notes, features_at, onset_loader, grid)     # noqa: E731
        self.low, self.high = float(spec.get("low", 48)), float(spec.get("high", 84))
        if self.high <= self.low:
            raise ValueError("mud: high must be above low")
        self.note, self.level = knob("note", 0.5 * (self.low + self.high)), knob("level", 0.0)
        self.glow, self.haze = knob("glow", 0.5), knob("haze", 0.2)
        if spec.get("dries") is not None and "dry" in spec:
            raise ValueError("mud: give dries (bars) or dry (a knob), not both")
        self.dries = None
        if spec.get("dries") is not None:
            if grid is None:
                raise ValueError("mud: dries counts bars, so it needs a rhythm grid (render with --midi)")
            first, last = (float(v) for v in spec["dries"])
            if last <= first:
                raise ValueError("mud: dries is [first bar, last bar], the second one later")
            self.dries = grid.bar_start(int(first) - 1), grid.bar_start(int(last) - 1)
        self.dry_ = knob("dry", 0.5)

        def hits(name):
            """(times, how hard) of a trigger's hits."""
            ev = _layer_events(spec[name], notes, onset_loader, grid) if spec.get(name) else []
            return np.array([e.time for e in ev], dtype=float), np.array([min(1.0, e.velocity / 90.0) for e in ev], dtype=float)
        self.kick, self.snare, self.tick, self.bass = hits("kick"), hits("snare"), hits("tick"), hits("bass")
        self.harmony = _music_knob("harmony", {"struck": spec["harmony"], "within": 0.15}, notes, features_at, onset_loader, grid) if spec.get("harmony") else None
        self.key, self.hue = float(spec.get("key", 0)), float(spec.get("hue", 0.95))
        self.scale = sorted({int(v) % 12 for v in spec.get("scale") or range(12)})
        self.pace, self.lead = max(0.05, float(spec.get("pace", 0.85))), max(0.05, float(spec.get("lead", 0.45)))
        self.pen, self.horizon = max(0.8, float(spec.get("pen", 2.7))), float(spec.get("horizon", 0.7))
        self.flight = Flight(spec["camera"], grid) if spec.get("camera") else None
        self._drawn: dict = {}

    # ------------------------------------------------------------------ the song on the ground

    def color(self, note: float) -> np.ndarray:
        """A note's colour, 0..1: its place on the circle of fifths from the key."""
        h = self.hue + ((7.0 * (round(note) - self.key)) % 12.0) / 12.0
        return np.clip(np.abs((h + np.array([0.0, 2 / 3, 1 / 3])) % 1.0 * 6.0 - 3.0) - 1.0, 0.0, 1.0)

    def way(self, t: float) -> float:
        """How far the camera has gone."""
        return self.pace * t

    def dry(self, t: float) -> float:
        if self.dries is None:
            return float(np.clip(self.dry_(t), 0.0, 1.0))
        return float(np.clip((t - self.dries[0]) / (self.dries[1] - self.dries[0]), 0.0, 1.0))

    def _chord(self, t: float) -> np.ndarray:
        """The colours of the chord's root, fifth and third, gliding into a new one."""
        from core.video.ink import InkLayer
        out = np.zeros((3, 3))
        for ago in (0.0, 0.04, 0.08, 0.12, 0.16):
            ns = (InkLayer._notes(self.harmony(t - ago)) if self.harmony is not None else []) or [self.key]
            for i, k in enumerate((0, 2, 1)):
                c = self.color(ns[min(k, len(ns) - 1)])
                out[i] += (0.90 * c + 0.10 * c.mean()) / 5.0
        return out

    def _across(self, t: float) -> float:
        return self.grid.phase(t + 0.01) if self.grid is not None else (t / 2.0) % 1.0

    def _rows(self, hits, t: float, ahead: float, side, most: int) -> list:
        """Where the hits so far landed, those still in sight: (x, z, seconds since, how hard)."""
        times, hard = hits
        n = int(np.searchsorted(times, t + 1e-6))
        first = max(int(np.searchsorted(times, t - (ahead + 2.0) / self.pace)), n - most)
        return [(side(i), self.way(times[i]) + ahead, t - times[i], hard[i]) for i in range(first, n)]

    def kicks(self, t: float) -> list:
        return self._rows(self.kick, t, KICK, lambda i: (SIDE if i % 2 else -SIDE) + 0.16 * np.sin(i * 2.4), 12)

    def snares(self, t: float) -> list:
        return self._rows(self.snare, t, SNARE, lambda i: 0.95 * np.sin(i * 2.4 + 0.7), 14)

    def ticks(self, t: float) -> list:
        times = self.tick[0]
        return self._rows(self.tick, t, TICK, lambda i: 0.78 * (2.0 * self._across(times[i]) - 1.0), 24)

    def bubbles(self, t: float) -> list:
        """(x, z, seconds since it began to swell, seconds it swells)."""
        times = self.bass[0]
        n = int(np.searchsorted(times, t + self.lead + 1e-6))
        first = max(int(np.searchsorted(times, t - (BUBBLE + 1.0) / self.pace)), n - 12)
        return [(0.88 * np.sin(i * 2.4 + 2.2), self.way(times[i]) + BUBBLE, t - times[i] + self.lead, self.lead) for i in range(first, n)]

    def bars(self, t: float) -> list:
        """Where the bars begin on the ground: a hit on the one lands on the line."""
        if self.grid is None:
            return []
        i, out = self.grid.bar_index(t - (KICK + 1.0) / self.pace), []
        while len(out) < 16:
            z = self.way(self.grid.bar_start(i)) + KICK
            if z > self.way(t) + 22.0:
                break
            out.append(z)
            i += 1
        return out

    def _nearest(self, note: float) -> int:
        """The note of the scale closest to a pitch."""
        return min((o + c for o in range(12 * (int(note) // 12 - 1), 12 * (int(note) // 12 + 2), 12) for c in self.scale), key=lambda n: abs(n - note))

    def _pen_at(self, k: int):
        """What the river is told in the k-th place of the song: x, how wide, the note."""
        if k not in self._drawn:
            t = k / TURNS
            level = float(np.clip(self.level(t), 0.0, 1.2))
            u = float(np.clip((self.note(t) - self.low) / (self.high - self.low), 0.0, 1.0))
            self._drawn[k] = np.array([1.7 * (u - 0.5), 0.135 * level ** 0.7 if level > 0.03 else 0.0, self._nearest(self.note(t))])
        return self._drawn[k]

    def river(self, t: float):
        """(x and width, colours) from under the camera to the pen, which draws it now."""
        from core.mud import RIVER
        when = t - np.linspace(1.0, 0.0, RIVER) * self.pen / self.pace
        k0, k1 = int(np.floor(when[0] * TURNS)), int(np.ceil(when[-1] * TURNS)) + 1
        for k in [k for k in self._drawn if k < k0 - BEND]:
            del self._drawn[k]
        rows = np.array([self._pen_at(k) for k in range(k0 - BEND, k1 + BEND + 1)])
        around = lambda v, n: np.lib.stride_tricks.sliding_window_view(v[BEND - n: len(v) - BEND + n], 2 * n + 1)       # noqa: E731
        bend = np.hanning(2 * BEND + 3)[1:-1]
        x, wide = around(rows[:, 0], BEND) @ (bend / bend.sum()), around(rows[:, 1], 3).mean(axis=1)
        held = around(rows[:, 2], HELD)
        most = (held[:, :, None] == held[:, None, :]).sum(axis=2).argmax(axis=1)                                        # the note held there, not one passed by
        dyes = np.array([self.color(n) for n in held[np.arange(len(held)), most]])
        out = np.stack([np.interp(when * TURNS, np.arange(k0, k1 + 1), c) for c in (x, wide, *dyes.T)], axis=1)
        return out[:, :2], out[:, 2:]

    def eye(self, t: float) -> tuple:
        return 0.20 * np.sin(t * 0.37), 1.0 + 0.05 * np.sin(t * 0.23 + 1.0), self.way(t)

    def frame_at(self, t: float) -> np.ndarray:
        one = lambda k: float(np.clip(k(t), 0.0, 1.2))                                  # noqa: E731
        kicks = self.kicks(t)
        punch = kicks[-1][3] * float(np.exp(-kicks[-1][2] / 0.12)) if kicks else 0.0
        river, dyes = self.river(t)
        x, y, z = self.eye(t)
        seen = dict(horizon=self.horizon, turn=0.05 * np.sin(t * 0.29 + 0.5))
        if self.flight:                                    # beside the way and over it; it looks ahead, off to a side, up or down
            v = self.flight(t)
            x, y, ahead = v.eye[0], v.eye[1], max(v.to[2] - v.eye[2], 0.1)
            short = self.sys.H / min(self.sys.W, self.sys.H)
            seen = dict(turn=np.arctan2(v.to[0] - v.eye[0], ahead), horizon=0.5 + 0.5 * v.lens * (v.eye[1] - v.to[1]) / ahead / short, lens=v.lens, lean=v.roll)
        return self.sys.render((x, y - 0.022 * punch, z), t, self.dry(t), kicks=kicks, jolts=self.snares(t), ticks=self.ticks(t), bubbles=self.bubbles(t),
                               marks=self.bars(t), river=river, dyes=dyes, pen=self.pen, chord=self._chord(t), glow=0.25 + 0.85 * one(self.glow),
                               haze=one(self.haze), shine=one(self.level), punch=punch, **seen)
