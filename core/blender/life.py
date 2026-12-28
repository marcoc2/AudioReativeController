"""Life: what a performer's body does besides playing. The body gives with the beat, the head
nods, looks about and at the other player, the ears swing after the head.

    performers:
      - kind: drummer                  # or guitarist (its hips and feet are its ``sway:``)
        rig: Capybara_rig
        life:                          # left out: none of it (a drummer keeps its groove and nod)
          bounce: 0.02                 # metres the chest sinks into every beat, up on the (swung)
                                       # eighth between (a drummer's: its hips stay on the seat)
          shift: 0.03                  # metres the chest goes from side to side, ``beats`` a side
          beats: 2
          rock: 4                      # degrees the shoulders tilt into that side
          lean: 3                      # degrees the chest bows into the beat
          nod: 8                       # degrees the head nods, more on the backbeat (the 2 and the 4)
          swing: 0.5                   # where the eighth falls (a drummer's: measured from its notes)
          accent: 1                    # a crash: the body opens up before it and comes down on it
          hands: 1                     # a drummer's hands between their notes: carried by the body and
                                       # late after it, the stick bouncing back from the hit and
                                       # dipping with the beat, no two waits alike (0: held still)
          vary: 0.25                   # how much all of it grows and shrinks as the song goes
          look:                        # where the head turns, [to its left, down] in degrees
            at: {out: [0, 0], hands: [-12, 10]}   # one of these at a time, ``out`` the most
            partner: [30, 0]           # the other player: both look at each other at the end of
            phrase: 4                  # every 4 bars
            accent: [15, -8]           # the crash, on its way to it
            every: [1.5, 4]            # seconds a look lasts
          ears: {keys: [ARC_ear_L, ARC_ear_R], flop: 1, flick: [3, 8]}
                                       # shape keys (-1 up .. 1 down): they swing after the head,
                                       # and one flicks every 3 to 8 seconds
          head: head                   # the bone that nods and looks

Everything is worked out from the song's start with generators seeded by the rig's name, so a
frame moves the same whatever stretch is rendered. The movements are springs asked a little
ahead: nothing jumps, what stops goes a little past and settles. A wide turn of the head
comes with a blink (core/blender/face.py).
"""
from __future__ import annotations

import math
import zlib
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from core.blender.drummer import _r, _smooth
from core.blender.guitarist import STEPS, beat_phase, spring

LIFE = {"bounce": 0.02, "shift": 0.03, "beats": 2, "rock": 4.0, "lean": 3.0, "nod": 8.0, "swing": 0.5,
        "accent": 1.0, "vary": 0.25, "hands": 1.0, "head": "head"}
LOOK = {"at": {"out": [0.0, 0.0]}, "partner": None, "phrase": 4, "accent": None, "every": [1.5, 4.0]}
EARS = {"keys": ["ARC_ear_L", "ARC_ear_R"], "flop": 1.0, "flick": [3.0, 8.0]}

BODY = (17.0, 0.5)              # rad/s, damping: the chest up and down
SIDE = (8.0, 0.65)              # from side to side
NECK = (15.0, 0.4)              # the head's nod: past the beat, and back
GAZE = (8.5, 0.8)               # turning to look
EAR = (24.0, 0.16)              # an ear: loose
EAR_FULL = 0.007                # metres it lags its root by when it is all the way down
OFF_BEAT = 0.7                  # the nod on the beats that are not the backbeat
WIND_UP = (0.38, 0.09)          # an accent: the body opens from this long before it to this long
LAND = 0.12                     # and is down until this long after
OPEN_RISE, OPEN_LEAN, OPEN_HEAD = 0.025, 4.0, 9.0   # metres up, degrees back (the chest, the head)
OUT_SHARE = 0.55                # of the looks go out, to whoever watches
MEET = (2.0, 1.0)               # beats before and after a phrase's end the players look at each other
GLANCE = 0.45                   # seconds the shortest look lasts
WIDE = 14.0                     # degrees of a turn that comes with a blink
DRIFT = 2.6                     # seconds between the turns of the slow drift
HAND = (8.0, 0.35)              # a hand hanging from a moving body: late, and past it
STICK = (13.0, 0.25)            # the stick in it, loose too
STICK_LIFT = 0.2                # metres its tip lags by in a whole stroke's height
CARRY = 0.42                    # how much of the shoulders' way the stick's tip goes along (the wrist
                                # already goes with them: tools/blender/arc_bridge.py aims from there)
SHOULDER_HIGH = 0.42            # metres from the chest's pivot to the shoulders
WANDER = (0.016, 0.7)           # metres a waiting hand strays, seconds between its turns
TWIST = (7.0, 22.0)             # degrees the stick strays sideways, and lags a metre a second of the hand
REST = (-0.1, 0.2)              # each wait's own height, of a stroke, off the usual one
REBOUND = (0.34, 0.2, 2.4)      # the stick off a hit: of a stroke, seconds it dies in, times a second
KEEP = 0.3                      # how far, of a stroke, the waiting stick rocks with the beat: down on it
LOOSEN, GATHER = 0.22, 0.30     # seconds after a hit a hand is loose in, before the next it is ready in
SURE = 0.034                    # seconds before a hit there is nothing left of all this
FLICK = 0.22                    # seconds an ear's flick lasts


def _seed(rig: str, what: str) -> int:
    return zlib.crc32(f"{rig}/{what}".encode("utf-8"))


def steps(times: np.ndarray) -> Tuple[np.ndarray, float]:
    """The instants the springs step through, from the song's start: the same for any stretch (a
    few past its end, where a slope is taken on both sides)."""
    frame = 1.0 / round(1.0 / float(times[1] - times[0]), 6) if len(times) > 1 else 1.0 / 30.0
    dt = frame / STEPS
    return np.arange(0.0, float(times[-1]) + 4.5 * dt, dt), dt


def at_times(ts: np.ndarray, dt: float, times: np.ndarray, curve: np.ndarray) -> np.ndarray:
    return curve[np.clip(np.round(np.asarray(times) / dt).astype(int), 0, len(ts) - 1)]


def drift(ts: np.ndarray, seed: int) -> np.ndarray:
    """-1..1, wandering slowly: what keeps two bars from being the same."""
    knots = np.random.default_rng(seed).uniform(-1.0, 1.0, int(ts[-1] / DRIFT) + 3)
    x = ts / DRIFT
    i = x.astype(int)
    return knots[i] + (knots[i + 1] - knots[i]) * _smooth(x - i)


def _first(beats: np.ndarray, downbeats) -> int:
    """The index of the first beat that is a bar's 1."""
    if downbeats is None or not len(downbeats):
        return 0
    return int(np.argmin(np.abs(beats - float(np.asarray(downbeats, dtype=float)[0]))))


def into_beat(ts: np.ndarray, beats: np.ndarray, first: int, swing: float, ahead: float) -> np.ndarray:
    """0 (up, on the swung eighth) to 1 (down, on the beat; ``OFF_BEAT`` on the ones that are
    not the backbeat), ``ahead`` seconds early for a spring that lags as much."""
    sw = min(max(float(swing), 0.5), 0.85)
    t = ts + ahead
    ph = beat_phase(t, beats)
    j = np.clip(np.searchsorted(beats, t, side="right") - 1, 0, len(beats) - 2)
    leaving = ph < sw
    down = np.where(leaving, (1 + np.cos(math.pi * ph / sw)) / 2,
                    (1 - np.cos(math.pi * (ph - sw) / (1 - sw))) / 2)
    beat = np.where(leaving, j, j + 1)                       # the beat it comes from, or goes to
    return down * np.where((beat - first) % 2 == 1, 1.0, OFF_BEAT)


def accent_curve(ts: np.ndarray, dt: float, hits: Sequence[float]) -> np.ndarray:
    """-1 opened up just before a hit, 1 come down on it, settling to 0."""
    target = np.zeros(len(ts))
    for h in hits:
        target[(ts >= h - WIND_UP[0]) & (ts < h - WIND_UP[1])] = -1.0
        target[(ts >= h - WIND_UP[1]) & (ts < h + LAND)] = 1.0
    return spring(dt, target, 15.0, 0.55)[0]


def accents_of(hits: Sequence[float], apart: float = 0.8) -> List[float]:
    """The hits the body makes something of: not two closer than ``apart`` seconds."""
    out: List[float] = []
    for h in sorted(float(getattr(h, "time", h)) for h in hits):
        if not out or h - out[-1] >= apart:
            out.append(h)
    return out


def looks(cfg: dict, end: float, beats: Optional[np.ndarray], downbeats, accents: Sequence[float],
          seed: int) -> List[Tuple[float, float, float]]:
    """Where the head turns and when: (seconds, to its left, down), each held until the next.
    Looks picked at random, set off on a beat; over them, the other player at a phrase's end
    and the crash on the way to it."""
    rng = np.random.default_rng(seed)
    at: Dict[str, Sequence[float]] = cfg["at"]
    names = list(at)
    lo, hi = (float(v) for v in cfg["every"])
    if not 0.0 < lo <= hi:
        raise ValueError(f"life: look every {cfg['every']} (two seconds, low <= high)")
    picked: List[Tuple[float, str]] = []
    t, now = 0.0, "out" if "out" in at else names[0]
    while t < end:
        when = t
        if beats is not None and len(beats) and picked:
            when = float(beats[np.argmin(np.abs(beats - t))]) - 0.1
        picked.append((when, now))
        t += float(rng.uniform(lo, hi))
        roll, which = rng.random(), int(rng.integers(max(1, len(names) - 1)))
        others = [n for n in names if n != now]
        if others:
            now = "out" if now != "out" and "out" in at and roll < OUT_SHARE else others[which % len(others)]
    over: List[Tuple[float, float, Sequence[float]]] = []           # from, to, where
    if cfg.get("partner") and beats is not None and len(beats) > 1 and downbeats is not None:
        beat = float(np.median(np.diff(beats)))
        late = float(rng.uniform(0.0, 0.18))                        # one of the two looks first
        for bar in np.asarray(downbeats, dtype=float)[int(cfg["phrase"])::int(cfg["phrase"])]:
            over.append((bar - MEET[0] * beat + late, bar + MEET[1] * beat, cfg["partner"]))
    if cfg.get("accent"):
        over += [(h - WIND_UP[0] - 0.08, h + 0.25, cfg["accent"]) for h in accents]
    marks = sorted({w for w, _n in picked} | {x for a, b, _w in over for x in (a, b)})
    out: List[Tuple[float, float, float]] = []
    for m in marks:
        where = at[[n for w, n in picked if w <= m + 1e-9][-1]] if picked[0][0] <= m + 1e-9 else at[names[0]]
        for a, b, w in over:                                        # the later kind has the last word
            if a - 1e-9 <= m < b - 1e-9:
                where = w
        out.append((max(0.0, float(m)), float(where[0]), float(where[1])))
    # one cut short by the next is no look at all: the head goes straight on to that one
    held = [a for a, b in zip(out, out[1:]) if b[0] - a[0] >= GLANCE] + out[-1:]
    return [k for i, k in enumerate(held) if not i or k[1:] != held[i - 1][1:]]


def look_curves(ts: np.ndarray, dt: float, keys: Sequence[Tuple[float, float, float]]) -> Tuple[np.ndarray, np.ndarray]:
    """The head's turn and bow over the looks: it sets off, dips a little on the way, arrives."""
    if not keys:
        return np.zeros(len(ts)), np.zeros(len(ts))
    k = np.clip(np.searchsorted([key[0] for key in keys], ts, side="right") - 1, 0, None)
    yaw = spring(dt, np.array([key[1] for key in keys])[k], *GAZE)[0]
    pitch = spring(dt, np.array([key[2] for key in keys])[k], *GAZE)[0]
    return yaw, pitch + 0.025 * np.abs(np.gradient(yaw, dt))


def wide_turns(keys: Sequence[Tuple[float, float, float]]) -> List[float]:
    """When a turn of the head is wide enough to blink on the way."""
    return [b[0] + 0.03 for a, b in zip(keys, keys[1:]) if abs(b[1] - a[1]) > WIDE]


def hand_curves(ts: np.ndarray, dt: float, hits: Sequence[Tuple[float, float]], shoulders: Sequence[np.ndarray],
                down: np.ndarray, seed: int) -> Dict[str, np.ndarray]:
    """What a hand does between its ``hits`` (seconds, 0..1 how hard), on top of its strokes:
    ``side``, ``front`` and ``rise`` (metres the wrist goes), ``lift`` (of a stroke, the stick
    up) and ``twist`` (degrees it turns, + to the player's left). The hand hangs from the
    ``shoulders`` (their side, front and rise): it goes where they go, late, and past them. All
    of it is 0 on every hit, and from ``SURE`` before it."""
    n = len(ts)
    at = np.array([h[0] for h in hits], dtype=float)
    hard = np.array([h[1] for h in hits], dtype=float)
    k = np.searchsorted(at, ts, side="right")                       # the hit after each instant
    since = ts - np.concatenate([[-1e9], at])[k]
    until = np.concatenate([at, [1e9]])[k] - ts
    ready = _smooth((until - SURE) / GATHER)
    free = _smooth(since / LOOSEN) * ready
    way, pull = zip(*(spring(dt, CARRY * s, *HAND) for s in shoulders))

    def stray(i, every):
        knots = np.random.default_rng(seed + i).uniform(-1.0, 1.0, int(ts[-1] / every) + 3)
        x = ts / every
        j = x.astype(int)
        return knots[j] + (knots[j + 1] - knots[j]) * _smooth(x - j)

    out = {key: (w + WANDER[0] * stray(i, WANDER[1] * (1 + 0.2 * i))) * free
           for i, (key, w) in enumerate(zip(("side", "front", "rise"), way))}
    out["twist"] = (TWIST[0] * stray(3, 0.9) - TWIST[1] * np.gradient(way[0], dt)) * free
    own = np.random.default_rng(seed + 4).uniform(*REST, len(at) + 1)[k]            # each wait's own height
    strength = np.concatenate([[0.0], hard])[k]
    bounce = REBOUND[0] * strength * np.exp(-np.minimum(since, 50.0) / REBOUND[1]) \
        * np.sin(2 * math.pi * REBOUND[2] * np.minimum(since, 50.0))
    thrown = spring(dt, np.zeros(n), *STICK, push=-pull[2])[0] / STICK_LIFT      # the tip late after the hand
    out["lift"] = (own + 0.12 * stray(5, 0.8) + KEEP * (0.4 - down) + thrown) * free + bounce * ready
    return out


def ear_curves(ts: np.ndarray, dt: float, up: np.ndarray, cfg: dict, seed: int) -> List[np.ndarray]:
    """Each ear, -1 (up) to 1 (down): thrown by the head's own up and down (``up``, metres),
    and a quick flick now and then."""
    acc = np.gradient(np.gradient(up, dt), dt)
    out = []
    lo, hi = (float(v) for v in cfg["flick"])
    for side in range(2):
        rng = np.random.default_rng(seed + side)
        # the two are not quite alike, or they would move as one piece
        x, _ = spring(dt, np.zeros(len(ts)), EAR[0] * (1.0 + 0.12 * side), EAR[1], push=acc)
        ear = float(cfg["flop"]) * x / EAR_FULL
        t = float(rng.uniform(0.5, hi))
        while t < ts[-1]:
            on = (ts >= t) & (ts < t + FLICK)
            p = (ts[on] - t) / FLICK
            ear[on] -= 0.9 * np.sin(2 * math.pi * p) * (1 - p) ** 0.5 * (1.0 if cfg["flop"] else 0.0)
            t += float(rng.uniform(lo, hi))
        out.append(np.tanh(ear))
    return out


def curves(rig: str, spec: dict, times: np.ndarray, beats=None, downbeats=None,
           accents: Sequence[float] = (), hands: Optional[Dict[str, Sequence[Tuple[float, float]]]] = None) -> dict:
    """Everything ``life:`` moves, at ``times``: the chest's ``side`` and ``rise`` (metres),
    ``roll`` (degrees, + its left side up) and ``lean`` (+ forward); the head's ``turn`` (+ to
    its left), ``nod`` (+ down) and ``tilt`` (+ its left side up); the ``ears``; the
    ``hands`` between their hits (``hands``: each one's, seconds and 0..1 how hard; hand_curves); and
    ``blinks``, the seconds a wide turn blinks at."""
    c = {**LIFE, **spec}
    ts, dt = steps(times)
    zero = np.zeros(len(ts))
    side = rise = roll = lean = nod = tilt = down = zero
    size = 1.0 + float(c["vary"]) * drift(ts, _seed(rig, "drift"))
    hit = accent_curve(ts, dt, accents) * float(c["accent"]) if len(accents) else zero
    opened, landed = np.maximum(-hit, 0.0), np.maximum(hit, 0.0)
    if beats is not None and len(beats) > 1:
        beats = np.asarray(beats, dtype=float)
        first = _first(beats, downbeats)
        down = spring(dt, into_beat(ts, beats, first, c["swing"], 1.0 / BODY[0]) * size, *BODY)[0]
        rise = -float(c["bounce"]) * down
        lean = float(c["lean"]) * down
        nod = float(c["nod"]) * spring(dt, into_beat(ts, beats, first, c["swing"], 0.8 / NECK[0]) * size, *NECK)[0]
        per = max(1, int(c["beats"]))
        j = np.searchsorted(beats, ts + 1.6 / SIDE[0], side="right") - 1
        way = np.where(((j - first) // per) % 2 == 0, 1.0, -1.0) * (j >= 0)
        lateral = spring(dt, way * size, *SIDE)[0]
        side, roll = float(c["shift"]) * lateral, -float(c["rock"]) * lateral
        # the head stays nearer level, and gets there after the shoulders
        tilt = -0.55 * spring(dt, roll, *NECK)[0]
    rise = rise + OPEN_RISE * opened - 0.4 * OPEN_RISE * landed
    lean = lean - OPEN_LEAN * opened + OPEN_LEAN * landed
    nod = nod - OPEN_HEAD * opened + 0.7 * OPEN_HEAD * landed
    keys: List[Tuple[float, float, float]] = []
    turn = zero
    if c.get("look"):
        look = {**LOOK, **c["look"]}
        keys = looks(look, float(ts[-1]) + 1.0, beats, downbeats, accents, _seed(rig, "look"))
        turn, bow = look_curves(ts, dt, keys)
        nod = nod + bow
    out = {"side": side, "rise": rise, "roll": roll, "lean": lean, "turn": turn, "nod": nod, "tilt": tilt}
    # an ear is some 15 cm behind the neck's joint and over it: a nod throws it as a bounce does
    ears = (ear_curves(ts, dt, rise + 0.15 * np.radians(nod), {**EARS, **c["ears"]}, _seed(rig, "ears"))
            if c.get("ears") not in (None, False) else [])
    waiting = {}
    if hands and float(c["hands"]):
        # the shoulders go with the chest, and swing out over it as it tilts and bows
        shoulders = (side - SHOULDER_HIGH * np.radians(roll), SHOULDER_HIGH * np.radians(lean), rise)
        waiting = {h: {k: float(c["hands"]) * at_times(ts, dt, times, v)
                       for k, v in hand_curves(ts, dt, hits, shoulders, down, _seed(rig, f"hand {h}")).items()}
                   for h, hits in hands.items()}
    out = {k: at_times(ts, dt, times, v) for k, v in out.items()}
    out["hands"] = waiting
    out["ears"] = [at_times(ts, dt, times, e) for e in ears]
    out["blinks"] = wide_turns(keys)
    return out


def head_channels(rig: str, spec: dict, moved: dict) -> List[dict]:
    """The head's turn, tilt and nod about the way the body faces, and the ears' shapes."""
    bone = spec.get("head", LIFE["head"])
    out = [{"kind": "rotate", "object": rig, "bone": bone, "axis": axis, "degrees": _r(moved[key]), "optional": True}
           for axis, key in (("up", "turn"), ("front", "tilt"), ("side", "nod"))]
    out[0]["blinks"] = moved["blinks"]          # motion.py hands them to the eyes
    keys = {**EARS, **(spec.get("ears") or {})}["keys"]
    out += [{"kind": "shape", "object": rig, "key": key, "values": _r(ear), "optional": True}
            for key, ear in zip(keys, moved["ears"])]
    return out


def loose(moved: dict) -> dict:
    """The chest's own give, for a ``body`` channel to carry the shoulders with (put_body)."""
    return {k: _r(moved[k]) for k in ("side", "rise", "roll", "lean")}


def chest_channels(rig: str, moved: dict, bone: str = "chest") -> List[dict]:
    """The same on a chest no ``body`` channel moves."""
    turn = {"kind": "rotate", "object": rig, "bone": bone, "optional": True}
    return [{"kind": "move", "object": rig, "bone": bone, "side": _r(moved["side"]), "rise": _r(moved["rise"]),
             "optional": True},
            {**turn, "axis": "front", "degrees": _r(moved["roll"])},
            {**turn, "axis": "side", "degrees": _r(moved["lean"])}]
