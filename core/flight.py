"""A camera that travels: the one path every generator can be flown along.

    camera:
      from: 58                  # the bar (1-based) the keys count from; default 1
      keys:                     # where it is, bars after ``from``; between two keys it glides
        - {at: 0,   eye: [2.0, -1.4, 6.5], to: [0, 0.2, 0], lens: 2.6}
        - {at: 1,   eye: [-3.5, 0.4, 5.0], to: [0, 0.2, 0]}
        - {at: 2,   eye: [-5.0, 2.6, 1.5], to: [0, 0.0, 0], lens: 3.2, roll: 12}

      follow: {lead: input/song/solo.wav}      # moved by a solo's own track as well (core/lead.py): the way along the
                                # path is gone at the pace it is played, a bend leans the picture (vibrato too), an
                                # opening wah widens the lens, a held note draws nearer, a high note looks up;
                                # low: 46, high: 88 as in the lead: knob, amount: 1 how much of it

``eye`` is where it stands and ``to`` what it looks at, in the effect's own units; ``lens`` how
long it is (1: the picture's half short side is as wide as it is far; bigger is closer), ``roll``
how far it leans (degrees, clockwise). A key that leaves one out keeps the last one given. The path is a cubic
spline through the keys, so the camera never stops at one, and it is still moving when its time is up:
a cut to another effect whose camera goes the same way carries the movement over.
"""
from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np

PARTS = ("x", "y", "z", "to_x", "to_y", "to_z", "lens", "roll")
# the uniforms of a shader that can be flown (it declares u_flown: 1 when a camera: is given)
UNIFORMS = dict(zip(("u_eye_x", "u_eye_y", "u_eye_z", "u_to_x", "u_to_y", "u_to_z", "u_focal", "u_roll"), PARTS))


class View(NamedTuple):
    eye: tuple
    to: tuple
    lens: float
    roll: float                                       # radians

    def axes(self, up=(0.0, 1.0, 0.0)):
        """(right, up, ahead) of the camera, unit vectors, leaned by its roll."""
        f = np.subtract(self.to, self.eye).astype(float)
        f /= max(np.linalg.norm(f), 1e-9)
        r = np.cross(f, up)
        r /= max(np.linalg.norm(r), 1e-9)
        u = np.cross(r, f)
        c, s = math.cos(self.roll), math.sin(self.roll)
        return c * r - s * u, s * r + c * u, f


class Flight:
    def __init__(self, spec: dict, grid=None):
        from scipy.interpolate import CubicSpline
        keys = spec.get("keys") if isinstance(spec, dict) else None
        if not keys or len(keys) < 2:
            raise ValueError("camera: needs keys: (two or more)")
        self.start, self.grid = float(spec.get("from", 1)), grid
        at, rows, last = [], [], {"lens": 1.6, "roll": 0.0}
        for key in keys:
            unknown = set(key) - {"at", "eye", "to", "lens", "roll"}
            if unknown:
                raise ValueError(f"camera: a key has no {sorted(unknown)} (at, eye, to, lens, roll)")
            last = {**last, **key}
            if "eye" not in last or "to" not in last or "at" not in key:
                raise ValueError("camera: every key needs at:, and the first one eye: and to:")
            if at and float(key["at"]) <= at[-1]:
                raise ValueError("camera: the keys' at: must go up")
            at.append(float(key["at"]))
            rows.append([*map(float, last["eye"]), *map(float, last["to"]), math.log(max(float(last["lens"]), 1e-3)), math.radians(float(last["roll"]))])
        self.at = np.array(at)
        self._path = CubicSpline(self.at, np.array(rows), bc_type="natural")
        self._ends = self._path(self.at[[0, -1]]), self._path(self.at[[0, -1]], 1)
        self._lead, follow = None, spec.get("follow")
        if follow:
            from core.lead import read_lead
            self._lead = read_lead(follow["lead"], float(follow.get("low", 46)), float(follow.get("high", 88)))
            self.amount = float(follow.get("amount", 1.0))

    def bars(self, t: float) -> float:
        """Bars since ``from`` (without a grid, a bar is two seconds)."""
        song = self.grid.bar_index(t) + self.grid.phase(t) if self.grid is not None else t / 2.0
        return song + 1.0 - self.start

    def at_bars(self, b: float) -> View:
        i = 0 if b < self.at[0] else -1 if b > self.at[-1] else None      # off the path it goes straight on
        v = self._path(b) if i is None else self._ends[0][i] + self._ends[1][i] * (b - self.at[i])
        return View(tuple(map(float, v[:3])), tuple(map(float, v[3:6])), math.exp(float(v[6])), float(v[7]))

    def second(self, b: float) -> float:
        """The song's second, ``b`` bars after ``from``."""
        return self.grid.bar_start(int(self.start + b) - 1) if self.grid is not None else (self.start - 1.0 + b) * 2.0

    def __call__(self, t: float) -> View:
        return self.at_bars(self.bars(t)) if self._lead is None else self._led(t)

    def _led(self, t: float) -> View:
        """The view as the solo moves it."""
        line, much = self._lead, self.amount
        b, last = self.bars(t), float(self.at[-1])
        if 0.0 < b < last:                            # as far along as has been played, a third of it at an even pace
            f0, f1 = (line.at("flow", self.second(x)) for x in (0.0, last))
            played = last * (line.at("flow", t) - f0) / max(f1 - f0, 1e-6)
            b += 0.67 * min(much, 1.0) * (played - b)
        v = self.at_bars(b)
        soft = lambda part, s: float(np.mean([line.at(part, t + d) for d in np.linspace(-s, s, 9)]))      # noqa: E731
        eye, to = np.array(v.eye), np.array(v.to)
        far = to - eye
        _, up, _ = v.axes()
        eye = eye + far * 0.10 * much * soft("hold", 0.10)
        to = to + up * np.linalg.norm(far) * 0.055 * much * float(np.clip((soft("note", 0.12) - 60.0) / 10.0, -1.0, 1.0))
        roll = v.roll + math.radians(5.0) * much * float(np.clip(soft("bend", 0.02), -2.0, 2.0))
        return View(tuple(map(float, eye)), tuple(map(float, to)), v.lens * math.exp(-0.15 * much * (soft("wah", 0.05) - 0.45)), roll)

    def knobs(self) -> dict:
        """The camera as uniforms of a shader (``UNIFORMS``, and u_flown: 1), each ``t -> float``."""
        def part(i):
            def value(t):
                v = self(t)
                return (*v.eye, *v.to, v.lens, v.roll)[i]
            return value
        return {"u_flown": lambda t: 1.0, **{name: part(PARTS.index(p)) for name, p in UNIFORMS.items()}}
