"""The guitarist: the strumming hand on the strings' hits, the fretting hand on the chords.

    performers:
      - kind: guitarist
        rig: Capybara_guitar_rig
        strums: {audio: stems/guitar.wav}      # any trigger: when the strings are struck (MIDI
                                               # notes too: a chord's notes count as one strum)
        chords: {score: input/song/sheetsage, snap: beat}   # where the fretting hand goes
        swing: 0.5                             # where the eighth between two beats falls: 0.5
                                               # straight, 0.67 a triplet shuffle; or a trigger
                                               # ({track: drums (midi)}): where its notes between
                                               # beats fall. The strumming hand's ups and the
                                               # body's bounce follow it
        strum: {bone: hand_ik.R, top: ARC_strum_top, bottom: ARC_strum_bottom,
                sweep: 0.07, over: 0.5, away: 0.03, quiet: 2}
                                               # seconds the hand takes across the strings; how far
                                               # past them it goes (a share of top..bottom);
                                               # metres it pulls off them on an eighth unplayed;
                                               # beats without a strum before it stops strumming
        fret: {bone: hand_ik.L, nut: ARC_fret_nut, twelfth: ARC_fret_12, slide: 0.18}
        wrist: {}                              # each paw turns with its forearm as it does at
                                               # rest (Rigify's ORG-forearm.<side>, its pole
                                               # upper_arm_ik_target.<side>); false: the paws
                                               # keep their rest turn while the arms travel
        blink: {key: ARC_blink, every: [2, 6]} # the eyes blink at random (core/blender/face.py)
        life: {nod: 8, look: {...}, ears: {}}  # the head nods and looks about, the ears swing
                                               # (core/blender/life.py), on top of the sway
        hunch: {axis: X, degrees: -22}               # the strumming hand's shoulder (Rigify's
                                                     # shoulder.<side>) rolled forward, so the arm
                                                     # reaches the strings with the elbow bent
        sway:                  # the weight going from foot to foot in time (false: standing still)
          beats: 2             # beats on each foot (the left takes it on the bar's 1)
          shift: 0.07          # metres the hips travel toward the foot taking the weight
          lead: 0.4            # seconds before that beat the push starts: the weight lands on it
          bounce: 0.012        # metres the body sinks into every beat, rising on the (swung)
                               # eighth between
          lift: 0.04           # metres the free foot comes off the ground, its heel first (heel: 25
                               # degrees)
          roll: 4              # degrees the hips tilt, up on the side the weight is on (the
                               # shoulders tilt the other way)
          twist: 3             # degrees the hips turn toward that side (the shoulders less)
          give: 1              # how much the chest and the head give, lagging the hips (0: held)
          bones: {torso: torso, chest: chest, head: head, feet: [foot_ik.L, foot_ik.R],
                  heels: [foot_heel_ik.L, foot_heel_ik.R]}     # Rigify's; legs on IK, no stretch

The strumming hand keeps moving with the eighths, as a guitarist's does: down through the
strings on each beat (from ``top`` to ``bottom``, the low string first) and up on the eighth
between, going on past them and turning there. Each strum sounds where it falls (snapped to
its eighth); on an eighth with no strum the hand goes by off the strings; ``quiet`` beats from
any strum it stops, resting off them. With no beats: down on the beat, up between, coming
back off the strings when two strums in a row go the same way. The fretting hand slides
along the neck to each chord's place, arriving as the chord does: its root on the low E
string (E is the open position, F the 1st fret...), or on the A string when that is nearer
the nut. The scene's names: docs/BLENDER_PLAN.md.

The sway is a body with weight, not a tilt: the hips are a mass the support leg pushes from
one foot to the other (a spring: it sets off ``lead`` before the beat, after leaning into the
old foot a moment, lands on the beat, goes a little past and settles); they sink as they
pass between the feet and tilt up over the foot they reach. The chest and the head ride on
top and lag them (pendulums the hips' acceleration swings: they lean back as the hips set
off and swing past as they stop), the shoulders tilting against the hips. Every beat the
body sinks and rises on the swung eighth; the chest and the head give with it. The foot the
weight leaves lifts, heel first, and is down again before the weight comes back to it.
"""
from __future__ import annotations

import math
from typing import List, Optional, Sequence

import numpy as np

from core.blender.drummer import _r, _rotate, _smooth

TOGETHER = 0.04         # notes this close are one strum


def strum_times(events: Sequence) -> List[float]:
    """The strums: hits closer than ``TOGETHER`` (a chord's notes) count once."""
    out: List[float] = []
    for t in sorted(float(e.time) for e in events):
        if not out or t - out[-1] > TOGETHER:
            out.append(t)
    return out


def directions(times: Sequence[float], beats) -> List[int]:
    """+1 down (on the beat), -1 up (between beats), by where each strum falls in its beat."""
    out = []
    beats = None if beats is None else np.asarray(beats, dtype=float)
    for t in times:
        if beats is None or len(beats) < 2:
            out.append(1 if not out or out[-1] < 0 else -1)
            continue
        j = int(np.searchsorted(beats, t + 1e-6, side="right")) - 1
        j = min(max(j, 0), len(beats) - 2)
        phase = (t - beats[j]) / (beats[j + 1] - beats[j])
        out.append(1 if phase < 0.25 or phase >= 0.75 else -1)
    return out


def strum_curves(times: np.ndarray, strums: Sequence[float], dirs: Sequence[int],
                 sweep: float = 0.07):
    """The strumming hand's (travel, lift): 0 at ``top``, 1 at ``bottom``; a strum crosses in
    ``sweep`` seconds centred on its hit; lift 1 is off the strings (going back unheard)."""
    n = len(times)
    travel, lift = np.zeros(n), np.zeros(n)
    if not len(strums):
        return travel, lift
    start = [0.0 if d > 0 else 1.0 for d in dirs]
    end = [1.0 - s for s in start]
    st = np.asarray(strums, dtype=float)
    for k, tau in enumerate(times):
        j = int(np.searchsorted(st, tau + sweep / 2, side="right")) - 1    # the strum begun last
        if j >= 0 and tau <= st[j] + sweep / 2:                          # crossing the strings
            x = (tau - (st[j] - sweep / 2)) / sweep
            travel[k] = start[j] + (end[j] - start[j]) * float(_smooth(x))
            continue
        if j + 1 >= len(st):
            travel[k] = end[j] if j >= 0 else start[0]
            continue
        here = end[j] if j >= 0 else start[0]
        there = start[j + 1]
        if here == there:
            travel[k] = here
            continue
        t0 = st[j] + sweep / 2 if j >= 0 else st[0] - 1.0
        t1 = st[j + 1] - sweep / 2
        x = (tau - t0) / max(1e-6, t1 - t0)
        travel[k] = here + (there - here) * float(_smooth(x))
        lift[k] = math.sin(math.pi * min(max(x, 0.0), 1.0))
    return travel, lift


STRUM_REST = (0.5, 0.6)  # where the hand rests between strumming (beyond the bottom string: a share
                         # of ``over``) and how long it takes to get there and back (seconds)


def _hermite(t: np.ndarray, keys: Sequence) -> np.ndarray:
    """The C1 curve through ``keys`` [(time, value, slope)], cubic between them, held before
    the first and after the last."""
    kt = np.array([k[0] for k in keys])
    kv = np.array([k[1] for k in keys])
    ks = np.array([k[2] for k in keys])
    i = np.clip(np.searchsorted(kt, t, side="right") - 1, 0, len(kt) - 2)
    h = np.maximum(kt[i + 1] - kt[i], 1e-9)
    x = np.clip((t - kt[i]) / h, 0.0, 1.0)
    x2, x3 = x * x, x * x * x
    out = (2 * x3 - 3 * x2 + 1) * kv[i] + (x3 - 2 * x2 + x) * h * ks[i] \
        + (-2 * x3 + 3 * x2) * kv[i + 1] + (x3 - x2) * h * ks[i + 1]
    out = np.where(t <= kt[0], kv[0], out)
    return np.where(t >= kt[-1], kv[-1], out)


def _steps(t: np.ndarray, keys: Sequence) -> np.ndarray:
    """Easing from one of ``keys`` [(time, value)] to the next (smoothstep), held outside them."""
    kt = np.array([k[0] for k in keys])
    kv = np.array([k[1] for k in keys])
    i = np.clip(np.searchsorted(kt, t, side="right") - 1, 0, len(kt) - 2)
    x = (t - kt[i]) / np.maximum(kt[i + 1] - kt[i], 1e-9)
    out = kv[i] + (kv[i + 1] - kv[i]) * _smooth(x)
    out = np.where(t <= kt[0], kv[0], out)
    return np.where(t >= kt[-1], kv[-1], out)


def strum_path(times: np.ndarray, strums: Sequence[float], beats, swing: float = 0.5,
               sweep: float = 0.07, over: float = 0.5, quiet: float = 2.0):
    """The strumming hand's (travel, lift), a hand that keeps moving (the module's docstring):
    travel 0 at ``top``, 1 at ``bottom``, past them by ``over`` at the turns; lift 1 off the
    strings. It crosses them at 1 / ``sweep`` a second, in the middle as a strum sounds."""
    times = np.asarray(times, dtype=float)
    st = np.asarray(sorted(float(t) for t in strums), dtype=float)
    if beats is None or len(beats) < 2 or not len(st):
        return strum_curves(times, list(st), directions(list(st), beats), sweep)
    beats = np.asarray(beats, dtype=float)
    period = np.diff(beats)
    sw = min(max(float(swing), 0.5), 0.85)
    slots = np.ravel(np.column_stack([beats[:-1], beats[:-1] + sw * period]))
    ways = np.tile([1.0, -1.0], len(beats) - 1)
    hit = np.zeros(len(slots), dtype=bool)
    when = slots.copy()
    for t in st:                                   # each strum on its eighth, sounding when it does
        i = int(np.argmin(np.abs(slots - t)))
        if not hit[i]:
            hit[i], when[i] = True, t
    speed, far = 1.0 / sweep, 0.5 + over
    rest = 1.0 + over * STRUM_REST[0]
    edge = 0.6 / speed                            # time from the strings' middle to off them
    heard = when[hit]
    near = np.abs(slots[:, None] - heard[None, :]).min(axis=1) <= quiet * float(np.median(period))
    # a pause too short to go to rest and back in is played through, off the strings
    on = np.flatnonzero(near)
    need = 2 * (2 * far / speed + STRUM_REST[1]) + 0.1
    for a, b in zip(on[:-1], on[1:]):
        if b > a + 1 and when[b] - when[a] < need:
            near[a:b] = True
    path, lifts = [], []
    on = np.flatnonzero(near)
    for n, i in enumerate(on):
        j = on[n + 1] if n + 1 < len(on) else None
        prev = on[n - 1] if n else None
        d, t = ways[i], when[i]
        playing_on = j is not None and j == i + 1
        if prev is None or prev != i - 1:          # setting off from rest
            path += [(t - 2 * far / speed - STRUM_REST[1], rest, 0.0), (t - 2 * far / speed, 0.5 - d * far, 0.0)]
            lifts += [(t - 2 * far / speed - STRUM_REST[1], 1.0)]
        path.append((t, 0.5, d * speed))
        lifts += [(t - edge, 0.0 if hit[i] else 1.0), (t + edge, 0.0 if hit[i] else 1.0)]
        if playing_on:                             # on past the strings, turning for the next eighth
            reach = min(far, speed * (when[j] - t) / 4)
            turn = 2 * reach / speed
            path.append((t + turn, 0.5 + d * reach, 0.0))
            if when[j] - turn > t + turn + 1e-6:
                path.append((when[j] - turn, 0.5 + d * reach, 0.0))
        else:                                      # and to rest
            path += [(t + 2 * far / speed, 0.5 + d * far, 0.0), (t + 2 * far / speed + STRUM_REST[1], rest, 0.0)]
            lifts.append((t + 2 * far / speed + STRUM_REST[1], 1.0))
    if not path:
        return np.full(len(times), rest), np.ones(len(times))
    return _hermite(times, path), _steps(times, lifts)


def fret_of(root: int) -> int:
    """Where a chord on ``root`` (0 = C) is played: its root on the low E string, or on the A
    string when that is nearer the nut."""
    return min((root - 4) % 12, (root - 9) % 12)


def along_neck(fret: float) -> float:
    """0 at the nut, 1 at the 12th fret (frets get closer up the neck)."""
    return (1.0 - 2.0 ** (-fret / 12.0)) / 0.5


def fret_curves(times: np.ndarray, chords, slide: float = 0.18):
    """The fretting hand's (travel, lift) along the neck, nut (0) to the 12th fret (1): it
    slides to each chord's place over ``slide`` seconds, arriving as the chord starts, and
    eases off the strings on the way."""
    from core.score.sheetsage_reader import parse_chord
    places, starts = [], []
    for span in chords:
        root = parse_chord(span.label)[0]
        if root is None:
            continue
        place = along_neck(fret_of(root))
        if places and abs(place - places[-1]) < 1e-9:
            continue
        places.append(place)
        starts.append(float(span.start))
    n = len(times)
    travel, lift = np.zeros(n), np.zeros(n)
    if not places:
        return travel, lift
    st = np.asarray(starts)
    for k, tau in enumerate(times):
        j = int(np.searchsorted(st, tau + slide, side="right")) - 1     # the chord it is heading for
        if j < 0:
            travel[k] = places[0]
            continue
        x = 1.0 - (st[j] - tau) / slide
        before = places[j - 1] if j > 0 else places[0]
        if x >= 1.0:
            travel[k] = places[j]
        else:
            travel[k] = before + (places[j] - before) * float(_smooth(x))
            lift[k] = math.sin(math.pi * max(0.0, x))
    return travel, lift


SWAY = {"beats": 2, "shift": 0.07, "lead": 0.4, "bounce": 0.012, "swing": 0.5, "lift": 0.04,
        "heel": 25.0, "roll": 4.0, "twist": 3.0, "give": 1.0}
SWAY_BONES = {"torso": "torso", "chest": "chest", "head": "head",
              "feet": ["foot_ik.L", "foot_ik.R"], "heels": ["foot_heel_ik.L", "foot_heel_ik.R"]}
HIPS = (11.0, 0.55)     # the hips' spring: rad/s, damping (a little past the foot, then settles)
PUSH = 0.25             # seconds the leg's push takes to build and spend (the spring's target moves so)
SINK = (18.0, 0.45)     # the body's up and down
CHEST = (12.0, 0.3)     # the chest swinging on the hips (sideways), and nodding on the bounce
HEAD = (10.0, 0.25)     # the head on the chest
CHEST_HIGH = 0.4        # metres from the chest's pivot to the shoulders
HEAD_HIGH = 0.25        # from the neck to the head's middle
GIVE = (0.6, 0.35, 0.6) # how far the chest leans and the head rolls lagging the hips, and the head
                        # nods with the bounce, of what a loose body would
WIND = (0.15, 0.15)     # leaning into the old foot before the push: a share of the shift, seconds
DIP = 0.2               # the hips' sink passing between the feet, a share of the shift
FREE = (0.35, 0.85)     # the weight (0 between the feet, 1 over one) over which the other heel is up
LIFT = (0.08, 0.5)      # the free foot is highest this long after the weight lands, and down again
                        # this share of a beat after that
STEPS = 4               # simulation steps a frame


def swing_of(events, beats) -> float:
    """Where the eighth between two beats falls (0.5 straight, 2/3 a triplet shuffle): the
    median place in its beat of the events falling between 0.5 and 0.85 of one; 0.5 with
    fewer than 4 of those."""
    if beats is None or len(beats) < 2 or not len(events):
        return 0.5
    beats = np.asarray(beats, dtype=float)
    t = np.array(sorted(float(getattr(e, "time", e)) for e in events))
    j = np.clip(np.searchsorted(beats, t, side="right") - 1, 0, len(beats) - 2)
    phase = (t - beats[j]) / (beats[j + 1] - beats[j])
    off = phase[(phase > 0.5) & (phase < 0.85)]
    return float(np.median(off)) if len(off) >= 4 else 0.5


def beat_phase(t: np.ndarray, beats: np.ndarray) -> np.ndarray:
    """Where each of ``t`` falls in its beat, 0..1 (beyond the grid: as its first or last beat)."""
    j = np.clip(np.searchsorted(beats, t, side="right") - 1, 0, len(beats) - 2)
    return np.mod((t - beats[j]) / (beats[j + 1] - beats[j]), 1.0)


def spring(dt: float, target: np.ndarray, omega: float, zeta: float, push=None):
    """x'' = omega² (target - x) - 2 zeta omega x' + push, from rest at the first step, steps of
    ``dt``: (x, its acceleration)."""
    x = v = 0.0
    w2, c = omega * omega, 2.0 * zeta * omega
    xs, acc = np.empty(len(target)), np.empty(len(target))
    for i, g in enumerate(target):
        a = w2 * (g - x) - c * v + (push[i] if push is not None else 0.0)
        v += a * dt
        x += v * dt
        xs[i], acc[i] = x, a
    return xs, acc


def lift_of(weight: np.ndarray) -> np.ndarray:
    """0..1: how far off the ground a foot is, by the weight on the other one (``FREE``)."""
    return _smooth((weight - FREE[0]) / (FREE[1] - FREE[0]))


def sway_curves(times: np.ndarray, beats, downbeats=None, cfg: Optional[dict] = None) -> dict:
    """The sway at ``times`` (the module's docstring): the hips' ``side`` (metres, + its left)
    and ``rise``, ``roll`` (degrees, + its left side up) and ``twist`` (+ facing its left); the
    chest's and the head's ``*_roll`` (each on its parent: the torso), ``*_nod`` (+ bowing)
    and the chest's ``chest_twist``; each foot's heel up (``heel_L``/``heel_R``, 0..1) and the
    foot off the ground (``lift_L``/``lift_R``, 0..1). Worked out from
    the song's start, so a frame moves the same whatever stretch is asked for."""
    c = {**SWAY, **(cfg or {})}
    n = len(times)
    keys = ("side", "rise", "roll", "twist", "chest_roll", "chest_nod", "chest_twist",
            "head_roll", "head_nod", "heel_L", "heel_R", "lift_L", "lift_R")
    if beats is None or len(beats) < 2 or not n:
        return {k: np.zeros(n) for k in keys}
    beats = np.asarray(beats, dtype=float)
    # the frame rate rounded: any stretch of the song steps through the same instants
    frame = 1.0 / round(1.0 / float(times[1] - times[0]), 6) if n > 1 else 1.0 / 30.0
    dt = frame / STEPS
    ts = np.arange(0.0, float(times[-1]) + dt / 2, dt)
    shift, per = float(c["shift"]), max(1, int(c["beats"]))
    first = 0
    if downbeats is not None and len(downbeats):
        first = int(np.argmin(np.abs(beats - float(np.asarray(downbeats, dtype=float)[0]))))
    # the steps: the weight sets off for the left foot (+1) ``lead`` before the bar's 1, for
    # the right before its 3 (two beats a foot)
    idx = np.arange(len(beats))
    on = (idx - first) % per == 0
    sets = beats[on] - float(c["lead"])
    sides = np.where(((idx[on] - first) // per) % 2 == 0, 1.0, -1.0)
    k = np.searchsorted(sets, ts, side="right") - 1
    now = np.where(k >= 0, sides[np.clip(k, 0, None)], 0.0)
    was = np.where(k >= 1, sides[np.clip(k - 1, 0, None)], 0.0)
    nxt = np.clip(k + 1, 0, len(sets) - 1)
    # leaning into the foot it is on, the last moment before the push ...
    winding = np.where(k + 1 < len(sets), _smooth((ts - (sets[nxt] - WIND[1])) / WIND[1]), 0.0)
    # ... and the push from there, built up and spent over PUSH
    pushed = _smooth((ts - sets[np.clip(k, 0, None)]) / PUSH)
    target = np.where(k >= 0, was * (1 + WIND[0]) + (now - was * (1 + WIND[0])) * pushed, 0.0)
    target = target * (1 + WIND[0] * winding)
    x, ax = spring(dt, shift * target, *HIPS)
    weight = x / shift
    # up and down: sinking between the feet, into each beat (rising on the swung eighth) and
    # into the old foot before a push; the spring lags ~1/omega, so it is asked that much ahead
    sw = min(max(float(c["swing"]), 0.5), 0.85)
    ph = beat_phase(ts + 1.0 / SINK[0], beats)
    up = np.where(ph < sw, (1 - np.cos(math.pi * ph / sw)) / 2,
                  (1 + np.cos(math.pi * (ph - sw) / (1 - sw))) / 2)
    sink = -DIP * shift * (1 - np.clip(weight, -1, 1) ** 2) - float(c["bounce"]) * (1 - up) \
        - 0.5 * float(c["bounce"]) * winding
    z, az = spring(dt, sink, *SINK)
    roll = float(c["roll"]) * np.clip(weight, -1.2, 1.2)
    twist = float(c["twist"]) * np.clip(weight, -1.2, 1.2)
    give = float(c["give"])
    # the chest lags the hips sideways (r: metres it hangs back), the head lags them more but
    # holds itself nearly level
    r, _ = spring(dt, np.zeros(len(ts)), *CHEST, push=-ax)
    lean = -np.degrees(np.arctan2(r, CHEST_HIGH)) * give * GIVE[0]
    chest_world = -0.6 * roll + lean
    h, _ = spring(dt, np.zeros(len(ts)), *HEAD, push=-ax)
    head_world = 0.3 * chest_world - np.degrees(np.arctan2(h, HEAD_HIGH)) * give * GIVE[1]
    # and both give with the bounce: caught at the bottom, they keep going down a moment
    q, _ = spring(dt, np.zeros(len(ts)), *CHEST, push=-az)
    qh, _ = spring(dt, np.zeros(len(ts)), *HEAD, push=-az)
    # the foot the weight leaves: its heel comes up as the weight goes, and the foot itself
    # lifts off as the weight lands on the other one, and is put down again soon after
    period = float(np.median(np.diff(beats)))
    since = ts - sets[np.clip(k, 0, None)]
    lead = float(c["lead"])
    rising = _smooth((since - 0.5 * lead) / (0.5 * lead + LIFT[0]))
    up_foot = np.where(k >= 0, rising * (1 - _smooth((since - lead - LIFT[0]) / (LIFT[1] * period))), 0.0)
    out = {"side": x, "rise": z, "roll": roll, "twist": twist,
           "chest_roll": chest_world - roll, "chest_nod": np.degrees(np.arctan2(-q, CHEST_HIGH)) * give,
           "chest_twist": -0.6 * twist,
           "head_roll": head_world - roll,
           "head_nod": np.degrees(np.arctan2(-qh, HEAD_HIGH)) * give * GIVE[2],
           "heel_L": lift_of(-weight), "heel_R": lift_of(weight),
           "lift_L": np.where(now < 0, up_foot, 0.0), "lift_R": np.where(now > 0, up_foot, 0.0)}
    at = np.clip(np.round(times / dt).astype(int), 0, len(ts) - 1)
    return {key: v[at] for key, v in out.items()}


def sway_channels(rig: str, cfg: dict, times: np.ndarray, beats, downbeats) -> List[dict]:
    """The sway's move and rotate channels (tools/blender/arc_bridge.py)."""
    bones = {**SWAY_BONES, **(cfg.get("bones") or {})}
    sw = sway_curves(times, beats, downbeats, cfg)
    c = {**SWAY, **cfg}

    def turn(bone, axis, degrees):
        return {"kind": "rotate", "object": rig, "bone": bone, "axis": axis, "degrees": _r(degrees)}

    out = [{"kind": "move", "object": rig, "bone": bones["torso"], "side": _r(sw["side"]), "rise": _r(sw["rise"])},
           turn(bones["torso"], "front", sw["roll"]), turn(bones["torso"], "up", sw["twist"]),
           turn(bones["chest"], "front", sw["chest_roll"]), turn(bones["chest"], "side", sw["chest_nod"]),
           turn(bones["chest"], "up", sw["chest_twist"]),
           {**turn(bones["head"], "front", sw["head_roll"]), "optional": True},
           {**turn(bones["head"], "X", sw["head_nod"]), "optional": True}]     # its own: it rests turned aside
    for foot, heel, side in zip(bones["feet"], bones["heels"], ("L", "R")):
        out.append({"kind": "move", "object": rig, "bone": foot, "rise": _r(float(c["lift"]) * sw[f"lift_{side}"])})
        if heel:
            up = np.maximum(sw[f"heel_{side}"], sw[f"lift_{side}"])
            out.append({**turn(heel, "side", float(c["heel"]) * up), "optional": True})   # + : heel up, on the toes
    return out


def _wrist(spec: dict, hand: dict) -> dict:
    """A hand's ``wrist`` (tools/blender/arc_bridge.py): the paw turned with its forearm as at
    rest, not held still while the arm travels the strings or the neck."""
    if spec.get("wrist") is False or hand.get("wrist") is False:
        return {}
    side = hand["bone"][len(hand["bone"].rstrip("LR")):]           # hand_ik.L -> L
    return {"wrist": {"forearm": f"ORG-forearm.{side}", "pole": f"upper_arm_ik_target.{side}",
                      **(spec.get("wrist") or {}), **(hand.get("wrist") or {})}}


def channels(spec: dict, strum_events: Sequence, chords, times: np.ndarray, grid=None,
             swing_events: Optional[Sequence] = None) -> List[dict]:
    """The guitarist's channels (tools/blender/arc_bridge.py) at ``times`` (one a frame);
    ``swing_events``: the notes of a ``swing:`` trigger, what the swing is measured from."""
    rig = spec.get("rig")
    if not rig:
        raise ValueError("guitarist: needs rig: (the armature's object name)")
    out: List[dict] = []
    beats = getattr(grid, "beats", None)
    swing = spec.get("swing", 0.5)
    swing = swing_of(swing_events or [], beats) if isinstance(swing, dict) else float(swing)
    s = {"bone": "hand_ik.R", "top": "ARC_strum_top", "bottom": "ARC_strum_bottom",
         "sweep": 0.07, "over": 0.5, "away": 0.03, "quiet": 2.0, **(spec.get("strum") or {})}
    strums = strum_times(strum_events)
    if strums:
        travel, lift = strum_path(times, strums, beats, swing, float(s["sweep"]), float(s["over"]),
                                  float(s["quiet"]))
        out.append({"kind": "reach", "object": rig, "bone": s["bone"], "targets": [s["top"], s["bottom"]],
                    "from": [0] * len(times), "to": [1] * len(times), "travel": _r(travel),
                    "lift": _r(lift), "height": float(s["away"]), "angle": 0.0, "up": s.get("up"),
                    **_wrist(spec, s)})
    f = {"bone": "hand_ik.L", "nut": "ARC_fret_nut", "twelfth": "ARC_fret_12", "slide": 0.18,
         **(spec.get("fret") or {})}
    if chords:
        travel, lift = fret_curves(times, chords, float(f["slide"]))
        # the neck's targets are the nut and the 12th fret: travel 0..1 between them
        out.append({"kind": "reach", "object": rig, "bone": f["bone"], "targets": [f["nut"], f["twelfth"]],
                    "from": [0] * len(times), "to": [1] * len(times), "travel": _r(travel),
                    "lift": _r(lift), "height": float(f.get("away", 0.02)), "angle": 0.0, "up": f.get("up"),
                    **_wrist(spec, f)})
    hunch = spec.get("hunch", {"axis": "X", "degrees": -22})
    if hunch and strums:
        side = s["bone"][len(s["bone"].rstrip("LR")):]               # hand_ik.L -> L
        out.append(_rotate(rig, {"bone": f"shoulder.{side}", **hunch}, np.ones(len(times))))
    sway = spec.get("sway", {})
    if grid is not None and sway is not False:
        sway = {"swing": swing, **(sway or {})}
        out += sway_channels(rig, sway, times, beats, getattr(grid, "downbeats", None))
    if spec.get("life"):
        from core.blender import life
        # its body is the sway's: the life is the head's and the ears'
        alive = {"swing": swing, **spec["life"], "bounce": 0.0, "shift": 0.0, "rock": 0.0, "lean": 0.0}
        out += life.head_channels(rig, alive, life.curves(rig, alive, times, beats, getattr(grid, "downbeats", None)))
    for ch in out:
        if ch.get("up") is None:
            ch.pop("up", None)
    return out
