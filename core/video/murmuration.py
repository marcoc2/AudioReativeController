"""A murmuration: a flock of starlings at dusk whose cloud follows the melody.

A hundred thousand birds that fly by their neighbours (``core/flock``, GPU), over water. The leader rises and falls with the
melody and the flock streams after it, so a leap in the tune is a tongue in the cloud. The sky has the colours
of the chord: a note's colour is its place on the circle of fifths from the key, as in stained_glass_arc.

    - source: murmuration
      note: {tune: voice.mp3}       # the melody: how high the flock flies
      low: 50                       # the note at the bottom of the sky ...
      high: 76                      # ... and at the top
      level: {tune: voice.mp3, part: level}  # 0..1: louder, they fly faster and closer together
      wave: {track: drums, notes: [36]}      # a dark wave of turning runs through the flock
      split: {track: drums, notes: [38]}     # a hawk dives through: the flock parts, then closes again
      glint: {track: drums, notes: [42]}     # the sun catches the wings, left to right with the bar
      scatter: {track: drums, notes: [49]}   # they all burst apart
      harmony: {score: input/song/harmony}   # the chord that colours the sky
      glow: 0.5                     # 0..1: the light left on the horizon (a knob: the organ, say)
      clouds: 0.3                   # 0..1: the light on the clouds (a knob: the guitar, say)
      water: 0.2                    # 0..1: how much the water moves (a knob: the bass, say)
      key: 0                        # the tonic, 0..11 (C = 0)
      hue: 0.95                     # the tonic's colour, 0..1 round the wheel; a fifth up is a twelfth further
      place: 4                      # bars until the flock moves to another part of the sky and circles the other way
      trail: 0.6                    # seconds: how far the last birds are behind the leader
      lead: 0.4                     # seconds: how far ahead the leader hears the melody, as a flock is slow to turn
      birds: 110000                 # how many
      size: 1.0                     # how large a bird is
      floor: 0.0                    # 0..1 of the frame's height: how much of it is covered below the picture ...
      ceiling: 0.0                  # ... and above it
      preroll: 4.0                  # seconds of the song flown before the first frame, so the flock has its shape
"""
from __future__ import annotations

from collections import deque
from typing import Optional, Sequence

import numpy as np

SPLIT, DIVE = 0.17, 0.30                   # seconds the birds are driven apart, and the hawk is seen


class MurmurationLayer:
    """A flock of starlings at dusk: the cloud follows the melody, a snare's hawk parts it, the sky is the chord."""

    def __init__(self, spec: dict, notes: Sequence, width: int, height: int, fps: float,
                 features_at=None, onset_loader=None, grid=None):
        from core.flock import Flock
        from core.video.layers import _layer_hits, _music_knob
        self.sys = Flock(width, height, birds=int(spec.get("birds", 110000)), size=0.0042 * float(spec.get("size", 1.0)))
        self.Ax, self.Ay = self.sys.A
        self.grid = grid
        knob = lambda name, d: _music_knob(name, spec.get(name, d), notes, features_at, onset_loader, grid)     # noqa: E731
        self.low, self.high = float(spec.get("low", 45)), float(spec.get("high", 81))
        if self.high <= self.low:
            raise ValueError("murmuration: high must be above low")
        self.note, self.level = knob("note", 0.5 * (self.low + self.high)), knob("level", 0.5)
        self.glow, self.clouds, self.water = knob("glow", 0.5), knob("clouds", 0.3), knob("water", 0.2)
        hits = lambda k: np.array(sorted(_layer_hits(spec[k], notes, onset_loader, grid)), dtype=float) if spec.get(k) else np.zeros(0)  # noqa: E731
        self.wave, self.split, self.glint, self.scatter = hits("wave"), hits("split"), hits("glint"), hits("scatter")
        self.harmony = _music_knob("harmony", {"struck": spec["harmony"]}, notes, features_at, onset_loader, grid) if spec.get("harmony") else None
        self.key, self.hue = float(spec.get("key", 0)), float(spec.get("hue", 0.95))
        self.place, self.trail = max(1, int(spec.get("place", 4))), max(0.05, float(spec.get("trail", 0.6)))
        self.lead = max(0.0, float(spec.get("lead", 0.4)))
        self.floor, self.top = float(spec.get("floor", 0.0)) * self.Ay, self.Ay * (1.0 - float(spec.get("ceiling", 0.0)))
        self.horizon = self.floor + 0.13 * (self.top - self.floor)
        self.preroll = max(0.0, float(spec.get("preroll", 4.0)))
        self._t: Optional[float] = None

    # ------------------------------------------------------------------ the song in the sky

    def color(self, note: float) -> np.ndarray:
        """A note's colour, 0..1: its place on the circle of fifths from the key."""
        h = self.hue + ((7.0 * (round(note) - self.key)) % 12.0) / 12.0
        return np.clip(np.abs((h + np.array([0.0, 2 / 3, 1 / 3])) % 1.0 * 6.0 - 3.0) - 1.0, 0.0, 1.0)

    def _sky(self, t: float) -> np.ndarray:
        """The chord's root on the horizon, its fifth above, its third on the clouds; softened as light in air is."""
        from core.video.ink import InkLayer
        ns = InkLayer._notes(self.harmony(t)) if self.harmony is not None else []
        ns = ns or [self.key]
        soft = lambda n: 0.10 + 0.90 * (0.74 * self.color(n) + 0.26 * self.color(n).mean())       # noqa: E731
        return np.array([soft(ns[0]), soft(ns[min(2, len(ns) - 1)]), soft(ns[min(1, len(ns) - 1)])])

    def height(self, note: float) -> float:
        """How high the leader flies for a note."""
        u = float(np.clip((note - self.low) / (self.high - self.low), 0.0, 1.0))
        return self.horizon + (0.27 + 0.56 * u) * (self.top - self.horizon)

    def _place(self, t: float):
        """The part of the sky the flock keeps to (x, z), and the way it circles there: another every few bars."""
        k = self.grid.bar_index(t + 1e-3) // self.place if self.grid is not None else int(t // 8.0)
        return (0.5 + 0.17 * np.sin(k * 2.4 + 0.6)) * self.Ax, 0.22 * np.sin(k * 1.7 + 0.4), 1.0 if k % 2 == 0 else -1.0

    def _middle(self) -> np.ndarray:
        """Where the flock is now, not where it was told to go."""
        return self.sys.birds()[::16, :3].mean(axis=0).astype(float)

    def _thick(self) -> np.ndarray:
        """A place where many fly: parted, the middle of the flock is empty air."""
        b = self.sys.birds()
        b = b[::max(1, len(b) // 400), :3]
        near = np.linalg.norm(b[:, None] - b[None], axis=2) < 0.10
        return b[near[near.sum(1).argmax()]].mean(axis=0).astype(float)

    @staticmethod
    def _age(times: np.ndarray, t: float):
        i = int(np.searchsorted(times, t + 1e-6, side="right")) - 1
        return (t - times[i], i) if i >= 0 else (99.0, 0)

    def _start(self, t: float) -> None:
        x, z, _ = self._place(t)
        self.at = np.array([x, self.height(self.note(t)), z])
        self.home, self.turned, self.sky = self.at.copy(), 0.0, self._sky(t)
        self.path = deque([self.at.copy()], maxlen=int(self.trail * 60) + 2)
        self.cut, self.cut_way, self.starts = self.at.copy(), np.array([0.0, 1.0, 0.0]), {}
        self.sys.reset(self.at)

    def _step(self, t: float) -> None:
        from core.flock import STEP, TRAIL
        level = float(np.clip(self.level(t), 0.0, 1.2))
        x, z, way = self._place(t)
        ease = lambda tau: 1.0 - np.exp(-STEP / tau)                                    # noqa: E731
        self.home += (np.array([x, self.height(self.note(t + self.lead)), z]) - self.home) * np.array([ease(0.55), ease(0.09), ease(0.55)])
        self.turned += way * STEP * (1.6 + 1.6 * level)
        self.at = self.home + np.array([0.15 * np.cos(self.turned), 0.035 * np.sin(2.0 * self.turned), 0.15 * np.sin(self.turned)])
        self.path.appendleft(self.at.copy())
        path = np.array(self.path)
        trail = path[np.minimum((np.linspace(0.0, 1.0, TRAIL) * self.trail * 60).astype(int), len(path) - 1)]

        a, i = self._age(self.split, t)
        if a < STEP * 1.001:
            tilt = 1.05 * np.sin(i * 2.1 + 0.5)                                         # the hawk's way through, never twice the same
            self.cut = self._middle()
            self.cut_way = np.array([-np.sin(tilt), np.cos(tilt), 0.0])
        parted = 15.0 * (1.0 - a / SPLIT) ** 0.5 if a < SPLIT else 0.0
        waves = []
        for k in range(max(0, int(np.searchsorted(self.wave, t + 1e-6)) - 4), int(np.searchsorted(self.wave, t + 1e-6))):
            if k not in self.starts:
                self.starts[k] = self._thick()
            if t - self.wave[k] < 0.9:
                waves.append((*self.starts[k], t - self.wave[k]))
        a, _ = self._age(self.scatter, t)
        burst = 13.0 * (1.0 - a / 0.24) if a < 0.24 else 0.0
        if a < STEP * 1.001:
            self.cut = self._middle()
        self.sys.step(trail, t, speed=0.42 + 0.55 * level, crowd=0.36 + 0.55 * level, split=(*self.cut_way, parted), cut=self.cut, waves=waves, scatter=burst, walls=(0.12 * self.Ax, 0.88 * self.Ax, self.horizon + 0.075, self.top - 0.08))
        self.sky += (self._sky(t) - self.sky) * ease(0.10)

    def _hawk(self, t: float):
        a, i = self._age(self.split, t)
        if a > DIVE:
            return None
        way = np.array([self.cut_way[1], -self.cut_way[0]]) * (1.0 if i % 2 == 0 else -1.0)
        at = self.cut[:2] + way * (a / DIVE - 0.22) * 1.5
        return (*at, *way)

    def frame_at(self, t: float) -> np.ndarray:
        from core.flock import STEP
        if self._t is None or t < self._t - 1e-6 or t - self._t > 1.0:                  # a new start: the flock gathers first
            self._t = t - self.preroll - STEP
            self._start(self._t)
        for _ in range(int(np.floor((t - self._t) / STEP + 1e-3))):
            self._t += STEP
            self._step(self._t)
        a, i = self._age(self.glint, t)
        across = self.grid.phase(self.glint[i] + 0.01) if self.grid is not None and len(self.glint) else (i % 8) / 8.0
        glint = ((0.10 + 0.80 * across) * self.Ax, 0.075, 0.34 * np.exp(-a / 0.05) if a < 0.3 else 0.0)
        one = lambda k: float(np.clip(k(t), 0.0, 1.0))                                  # noqa: E731
        return self.sys.render(t, *self.sky, horizon=self.horizon, glow=one(self.glow), lit=one(self.clouds), swell=one(self.water), glint=glint,
                               hawk=self._hawk(t))
