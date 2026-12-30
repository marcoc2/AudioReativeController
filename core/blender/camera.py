"""The camera of a Blender scene, moved by the song's form: a shot every few bars, each one
turning slowly round what it looks at.

The ``source: blender`` layer (core/video/blender_layer.py) describes it:

    camera: Camera_9x16          # the scene camera it renders through (as without shots)
    shots:                       # the camera's places, taken in turn
      every: 2                   # bars a shot lasts; then a cut to the next one
      turn: 12                   # degrees a shot turns round its target while it lasts (the
                                 # way round alternates shot by shot)
      list:
        - {target: [0.75, 0.1, 1.05], azimuth: 0, elevation: 10, distance: 6.5}
        - {target: [0.1, 0.5, 1.3], azimuth: -35, elevation: 2, distance: 3.2}

A shot's ``target`` is the point (scene metres) it looks at; ``azimuth`` (degrees) is where
round it the camera stands, 0 in front (the scene's -Y, where the band faces), positive
going round to its right (+X); ``elevation`` how far above it (degrees); ``distance`` how far
(metres), or ``[from, to]``: it travels between the two while the shot lasts. A shot may give its own ``turn``. The shots start at the first bar shown and keep
their place whatever stretch is rendered: a shot is chosen by its bar number, the bar the
camera list starts at being ``from`` (default 1).

A 3D shader can film the same way, so that its picture and Blender's fit together: the knob
``{shot: <the shots block>, part: x}`` (core/video/layers.py) is the same camera, a number
at a time (``PARTS``).

``channels`` turns it into ``value`` channels on the camera object (its location and its
rotation), one value a frame, for tools/blender/arc_bridge.py.
"""
from __future__ import annotations

import math
from typing import List, Sequence

import numpy as np


def _downbeats(grid) -> np.ndarray:
    db = getattr(grid, "downbeats", None)
    if db is None or len(db) < 2:
        raise ValueError("camera shots: need the bars (render with --midi)")
    return np.asarray(db, dtype=float)


def _bar_and_phase(db: np.ndarray, t: float):
    """The bar (1-based) a time falls in, and how far through it (0..1)."""
    i = int(np.searchsorted(db, t, side="right")) - 1
    if i < 0:
        return 1, 0.0
    if i >= len(db) - 1:
        more, phase = divmod((t - db[i]) / (db[-1] - db[-2]), 1.0)          # the song goes on after its MIDI: so do its bars
        return i + 1 + int(more), phase
    return i + 1, (t - db[i]) / (db[i + 1] - db[i])


def look_at(position: Sequence[float], target: Sequence[float]) -> List[float]:
    """The XYZ Euler turn (radians) of a Blender camera at ``position`` looking at ``target``,
    upright (a camera looks down its -Z, its Y up)."""
    d = np.asarray(target, dtype=float) - np.asarray(position, dtype=float)
    d /= max(float(np.linalg.norm(d)), 1e-9)
    pitch = math.acos(max(-1.0, min(1.0, -d[2])))
    yaw = math.atan2(-d[0], d[1])
    return [pitch, 0.0, yaw]


def place(shot: dict, azimuth_extra: float = 0.0, through: float = 0.5):
    """Where a shot's camera stands ``through`` (0..1) it, and its turn."""
    t = np.asarray(shot["target"], dtype=float)
    az = math.radians(float(shot.get("azimuth", 0.0)) + azimuth_extra)
    el = math.radians(float(shot.get("elevation", 10.0)))
    d = shot.get("distance", 5.0)
    if isinstance(d, (list, tuple)):
        d = float(d[0]) + (float(d[1]) - float(d[0])) * through
    d = float(d)
    pos = t + d * np.array([math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el)])
    return pos, look_at(pos, t)


PARTS = ("x", "y", "z", "to_x", "to_y", "to_z")          # where it stands, what it looks at


def shot_at(spec: dict, db: np.ndarray, t: float):
    """The shot at song second ``t``: where the camera stands, its turn, and what it looks at.
    ``spec`` is a ``shots:`` block, ``db`` the bars' starts."""
    shots = spec["list"]
    every = max(1, int(spec.get("every", 2)))
    first = int(spec.get("from", 1))
    bar, phase = _bar_and_phase(db, float(t))
    k = (bar - first) // every
    shot = shots[k % len(shots)]
    through = (((bar - first) % every) + phase) / every                # 0 -> 1 across the shot
    way = 1.0 if k % 2 == 0 else -1.0
    spin = float(shot.get("turn", spec.get("turn", 12.0)))
    pos, eul = place(shot, way * spin * (through - 0.5), through)
    return pos, eul, [float(v) for v in shot["target"]]


def part_at(spec: dict, grid, part: str):
    """One of ``PARTS`` of the camera, as ``t -> float``."""
    if part not in PARTS:
        raise ValueError(f"shot part {part!r} (use {', '.join(PARTS)})")
    if not isinstance(spec, dict) or not spec.get("list"):
        raise ValueError("shot: needs a shots: block (every, list)")
    db, i = _downbeats(grid), PARTS.index(part)

    def value(t):
        pos, _, to = shot_at(spec, db, t)
        return float(pos[i] if i < 3 else to[i - 3])
    return value


def channels(spec: dict, times: np.ndarray, grid) -> List[dict]:
    """``spec`` is the layer's ``shots:`` block, ``camera`` the camera object's name."""
    if not spec.get("list"):
        return []
    camera = spec["camera"]
    db = _downbeats(grid)
    loc = [[], [], []]
    rot = [[], [], []]
    for t in times:
        pos, eul, _ = shot_at(spec, db, t)
        for i in range(3):
            loc[i].append(round(float(pos[i]), 5))
            rot[i].append(round(float(eul[i]), 6))
    out = []
    for i in range(3):
        out.append({"kind": "value", "object": camera, "path": "location", "index": i, "values": loc[i]})
        out.append({"kind": "value", "object": camera, "path": "rotation_euler", "index": i, "values": rot[i]})
    return out
