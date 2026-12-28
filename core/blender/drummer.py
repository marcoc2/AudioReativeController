"""The drummer: drum notes as strokes of the hands and feet that play them.

    performers:
      - kind: drummer
        rig: Capybara_rig
        notes: {track: drums (midi)}          # any trigger (MIDI notes, audio onsets): what is played
        pieces: {36: kick, 38: snare}         # MIDI pitch -> piece; the General MIDI drum map by
                                              # default (a pitch with no piece is not played)
        handed: right                         # left: a left-handed drummer (a mirrored kit)
        hands:                                # the defaults for a right-handed drummer:
          R: {bone: hand_ik.R, stick: Drumstick.R, home: hihat}   # the IK control, its stick,
          L: {bone: hand_ik.L, stick: Drumstick.L, home: snare}   # where it waits at the start
        reach: {R: [snare]}                   # the pieces a hand can play, when it cannot play
                                              # them all (by default the floor tom and the ride
                                              # are the lead hand's alone)
        height: 0.07                          # metres a stroke lifts the wrist at full velocity
        angle: 40                             # degrees the wrist turns the stick up at the top of one
        rest: 0.35                            # how high (0..1 of a full stroke) sticks wait between notes
        aim: {prefer: 15, front: 0.35, clear: 0.35}   # the stick points at the piece from in
                                              # front of the chest, down by ~prefer degrees, the
                                              # wrist clear metres in front of the shoulders, off
                                              # the belly (false: held as at rest); the arm's bones
                                              # are Rigify's (ORG-upper_arm.<hand>, ORG-forearm.<hand>)
                                              # (side: metres out to the hand's own side of the point the
                                              # stick comes from; one hand's own aim goes in hands:,
                                              # R: {..., aim: {side: 0.12}}: its stick comes in across her)
        wrist: {free: 10}                     # the paw stays turned against the forearm as at
                                              # rest: the stick is aimed so the wrist bends less
                                              # than ~free degrees for it, besides the stroke
                                              # (false: the hand holds the stick as at rest,
                                              # whatever the forearm does)
        body: {yaw: 30, pitch: [-6, 24], share: 0.35, smooth: 0.15}   # the chest turns and leans
                                              # toward what the hands play (false: it stays)
        feet:                                 # a foot presses its pedal on its piece's notes
          kick: {bone: foot_fk.R, axis: X, degrees: 14}
          hihat_pedal: {bone: foot_fk.L, axis: X, degrees: 10}
        beater: {object: ARC_kick_beater, axis: X, degrees: 50}   # swings into the head on the kick
                                              # (the degrees that touch it: the scene's own figure)
        swing:                                # a cymbal rocks on its stand after a hit, and settles
          crash: {object: ARC_cymbal_crash, axis: X, degrees: -9, decay: 1.4, hz: 2.0}
          ride: {object: ARC_cymbal_ride, axis: X, degrees: -4, decay: 0.9, hz: 2.6}
          hihat: {object: ARC_hihat_top, axis: X, degrees: -3, decay: 0.4, hz: 3.5}
        groove: {bone: torso, axis: X, degrees: 2.5}   # the body dips on every beat (more on the 1)
        nod: {bone: head, axis: X, degrees: 5}         # and the head nods
        blink: {key: ARC_blink, every: [2, 6]}         # the eyes blink at random (core/blender/face.py)
        life: {bounce: 0.02, nod: 8, ...}              # the body gives with the beat, the head nods and
                                              # looks about, the ears swing (core/blender/life.py), in
                                              # place of groove and nod; the free foot keeps the beat
                                              # (tap: degrees its toes lift, 0 not at all)

Which hand plays what: the snare is the left hand's, the hi-hat, the ride, the crash and the
toms the right's, as a right-handed drummer plays (``handed: left`` mirrors it all: the left
hand leads, the right plays the snare, the left foot the kick, the right the hi-hat pedal);
two notes at once go to different hands; a note that comes too soon after the hand's last
one (or that would need the hand to cross the kit in no time) goes to the other hand: a fast
roll alternates R L R L, except on the floor tom and the ride, out of the other hand's reach.

The scene's parts turn about their local X (docs/BLENDER_PLAN.md): a cymbal's edge dips
towards the drummer with negative degrees (the swing after a hit starts that way), the
beater reaches the head with positive ones.

A stroke is timed back from its note: the hand travels to the piece and lifts in the last
``WIND`` seconds before the note (higher the louder it is, and lower the sooner the next note
comes), and comes down on the note's frame exactly. Most of a stroke is the wrist turning the
stick, not the arm: the hand stays near the piece. The body leans and turns toward far pieces
so the arms reach them bent (tools/blender/arc_bridge.py, put_body): a rig whose IK stretches
the arm would reach them as a rubber tube. Between phrases the sticks wait a little
up (``rest``). The pieces are found in the scene by name: ``ARC_hit_<piece>`` (an empty on the
spot the stick hits; docs/BLENDER_PLAN.md).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

# General MIDI drum map -> the pieces of a kit
GM_PIECES = {35: "kick", 36: "kick", 37: "snare", 38: "snare", 39: "snare", 40: "snare",
             41: "floor_tom", 43: "floor_tom", 45: "tom2", 47: "tom2", 48: "tom1", 50: "tom1",
             42: "hihat", 46: "hihat", 44: "hihat_pedal", 49: "crash", 52: "crash", 55: "crash",
             57: "crash", 51: "ride", 53: "ride", 59: "ride"}
FEET = ("kick", "hihat_pedal")
OFF_HAND = ("snare",)                   # the pieces the hand that does not lead plays
LEAD_SIDE = ("floor_tom", "ride")       # and those on the lead hand's side, out of its reach
TOGETHER = 0.02                         # notes this close are played at once
FAST = 0.11                             # a hand cannot strike twice in less than this
CROSS = 0.17                            # nor go to another piece in less than this
WIND = 0.32                             # seconds a stroke takes to wind up and come down
MOVE = 0.30                             # longest a hand takes to travel between pieces
SETTLE = 0.05                           # seconds a stick takes to rebound to the rest height
WAIT_LOW = 0.2                          # the lowest a stick waits, of a stroke
PEDAL_UP = 0.12                         # seconds a foot rises before it presses
PEDAL_BACK = 0.07                       # seconds a pedal takes to come back after the hit


@dataclass
class Stroke:
    time: float
    piece: str
    velocity: int


def strokes_of(events: Sequence, pieces: Optional[Dict[int, str]] = None) -> List[Stroke]:
    """The notes as strokes on pieces (in time order); a note with no piece is left out."""
    table = GM_PIECES if pieces is None else {int(k): v for k, v in pieces.items()}
    out = [Stroke(float(e.time), table[e.pitch], int(getattr(e, "velocity", 100) or 100))
           for e in events if getattr(e, "pitch", None) in table]
    return sorted(out, key=lambda s: s.time)


def _groups(strokes: Sequence[Stroke]) -> List[List[Stroke]]:
    out: List[List[Stroke]] = []
    for s in strokes:
        if out and s.time - out[-1][0].time <= TOGETHER:
            out[-1].append(s)
        else:
            out.append([s])
    return out


def assign_hands(strokes: Sequence[Stroke], lead: str = "R",
                 reach: Optional[Dict[str, Sequence[str]]] = None) -> Dict[str, List[Stroke]]:
    """The hand strokes shared out between "R" and "L" (feet's pieces are left out); ``lead``
    is the hand on the hi-hat and the cymbals ("R" for a right-handed drummer). ``reach``: the
    pieces a hand can play, for a hand that cannot play them all (the other plays the rest,
    fast or not); the floor tom and the ride are out of the other hand's reach otherwise."""
    hands: Dict[str, List[Stroke]] = {"R": [], "L": []}
    last_t = {"R": -1e9, "L": -1e9}
    last_p = {"R": None, "L": None}
    other = "L" if lead == "R" else "R"

    def prefer(piece: str) -> str:
        return other if piece in OFF_HAND else lead

    def cost(hand: str, s: Stroke) -> float:
        c = 0.0 if prefer(s.piece) == hand else 1.0
        if reach and hand in reach:
            if s.piece not in reach[hand]:
                c += 6.0                            # out of its reach: the other hand plays it, fast or not
        elif hand == other and s.piece in LEAD_SIDE:
            c += 6.0
        gap = s.time - last_t[hand]
        if gap < FAST:
            c += 4.0
        elif last_p[hand] not in (None, s.piece) and gap < CROSS:
            c += 2.0
        return c

    for group in _groups([s for s in strokes if s.piece not in FEET]):
        seen: Dict[str, Stroke] = {}
        for s in group:                             # one stroke a piece; the loudest
            if s.piece not in seen or s.velocity > seen[s.piece].velocity:
                seen[s.piece] = s
        played = sorted(seen.values(), key=lambda s: -s.velocity)[:2]     # two hands
        if len(played) == 1:
            s = played[0]
            hand = min(("R", "L"), key=lambda h: (cost(h, s), 0 if h == prefer(s.piece) else 1))
            picks = [(hand, s)]
        else:
            a, b = played
            one = cost("R", a) + cost("L", b)
            two = cost("L", a) + cost("R", b)
            picks = [("R", a), ("L", b)] if one <= two else [("L", a), ("R", b)]
        for hand, s in picks:
            hands[hand].append(s)
            last_t[hand], last_p[hand] = s.time, s.piece
    return hands


def _snap(t: float, fps: float) -> float:
    return round(t * fps) / fps


def _smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def stroke_curves(strokes: Sequence[Stroke], times: np.ndarray, pieces: List[str], home: str,
                  rest: float = 0.35, fps: float = 30.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """One hand's (from, to, travel, lift) at each of ``times``: the indexes in ``pieces`` it
    goes from and to, 0..1 of the way, and 0..1 of a stroke up. ``lift`` is 0 on each note's
    frame: the stick is on the piece."""
    n = len(times)
    frm = np.full(n, pieces.index(home), dtype=int)
    to = frm.copy()
    travel = np.zeros(n)
    lift = np.full(n, rest)
    hits = [(_snap(s.time, fps), pieces.index(s.piece), s.velocity) for s in strokes]
    if not hits:
        return frm, to, travel, lift
    ht = np.array([h[0] for h in hits])
    nxt = np.searchsorted(ht, times - 1e-6, side="left")       # the first note at or after each time
    for k, tau in enumerate(times):
        j = int(nxt[k])
        prev = hits[j - 1] if j > 0 else None
        if j < len(hits) and abs(hits[j][0] - tau) < 0.5 / fps:  # the note's own frame
            frm[k] = to[k] = hits[j][1]
            travel[k], lift[k] = 1.0, 0.0
            continue
        t0, p0 = (prev[0], prev[1]) if prev else (-1e9, pieces.index(home))
        settled = rest * (1.0 - math.exp(-(tau - t0) / SETTLE)) if prev else rest
        if j >= len(hits):                                    # after the last note: wait up
            frm[k] = to[k] = p0
            lift[k] = settled
            continue
        t1, p1, v1 = hits[j]
        gap = t1 - t0
        frm[k], to[k] = p0, p1
        move = min(MOVE, 0.85 * gap)
        land = min(0.03, 0.15 * gap)
        travel[k] = float(_smooth((tau - (t1 - move)) / max(1e-6, move - land)))
        w = min(gap, WIND)
        if tau < t1 - w:
            lift[k] = settled
            continue
        x = (tau - (t1 - w)) / w
        base = rest * (1.0 - math.exp(-(t1 - w - t0) / SETTLE)) if prev else rest
        peak = (0.35 + 0.65 * v1 / 127.0) * min(1.0, (gap / 0.4) ** 0.7)
        lift[k] = max(0.0, base * (1 - x) ** 2 + peak * math.sin(math.pi * x ** 1.8))
    return frm, to, travel, lift


def pedal_curve(times: np.ndarray, hits: Sequence[float], fps: float = 30.0) -> np.ndarray:
    """A pedal (or the foot on it), 0 at rest to 1 pressed: down on each hit's frame, back over
    ``PEDAL_BACK``; it rises a little (negative) in the ``PEDAL_UP`` before."""
    out = np.zeros(len(times))
    hits = np.array(sorted(_snap(h, fps) for h in hits))
    if not len(hits):
        return out
    for k, tau in enumerate(times):
        j = int(np.searchsorted(hits, tau + 0.5 / fps, side="right")) - 1
        press = math.exp(-(tau - hits[j]) / PEDAL_BACK) if j >= 0 else 0.0
        up = 0.0
        if j + 1 < len(hits):
            x = 1.0 - (hits[j + 1] - tau) / PEDAL_UP
            if 0.0 <= x < 1.0:
                up = math.sin(math.pi * x) * 0.3
        out[k] = press - up
    return out


def swing_curve(times: np.ndarray, hits: Sequence[Stroke], decay: float, hz: float) -> np.ndarray:
    """A cymbal rocking after its hits: each starts a swing as loud as the hit, dying away
    over ``decay`` seconds at ``hz``; -1..1."""
    out = np.zeros(len(times))
    for s in hits:
        dt = times - s.time
        on = (dt >= 0) & (dt < 5 * decay)
        out[on] += (s.velocity / 127.0) * np.exp(-dt[on] / decay) * np.sin(2 * math.pi * hz * dt[on])
    return np.clip(out, -1.0, 1.0)


def beat_curve(times: np.ndarray, beats: np.ndarray, downbeats: np.ndarray) -> np.ndarray:
    """A dip on every beat, 0..1 (1 on the beat, more on the bar's 1)."""
    out = np.zeros(len(times))
    if beats is None or len(beats) < 2:
        return out
    beats = np.asarray(beats, dtype=float)
    down = set(np.round(np.asarray(downbeats if downbeats is not None else [], dtype=float), 3))
    for k, tau in enumerate(times):
        j = int(np.searchsorted(beats, tau, side="right")) - 1
        if j < 0 or j + 1 >= len(beats):
            continue
        phase = (tau - beats[j]) / (beats[j + 1] - beats[j])
        strength = 1.0 if round(float(beats[j]), 3) in down else 0.7
        out[k] = strength * math.exp(-phase * 4.0)
    return out


def channels(spec: dict, events: Sequence, times: np.ndarray, grid=None, fps: float = 30.0) -> List[dict]:
    """The drummer's channels (tools/blender/arc_bridge.py) at ``times`` (one a frame)."""
    rig = spec.get("rig")
    if not rig:
        raise ValueError("drummer: needs rig: (the armature's object name)")
    strokes = strokes_of(events, spec.get("pieces"))
    handed = str(spec.get("handed", "right")).lower()
    if handed not in ("right", "left"):
        raise ValueError(f"drummer: handed {handed!r} (right, left)")
    lead, other = ("R", "L") if handed == "right" else ("L", "R")
    hands_cfg = spec.get("hands") or {
        lead: {"bone": f"hand_ik.{lead}", "stick": f"Drumstick.{lead}", "home": "hihat"},
        other: {"bone": f"hand_ik.{other}", "stick": f"Drumstick.{other}", "home": "snare"}}
    shared = assign_hands(strokes, lead, spec.get("reach"))
    out: List[dict] = []
    aim = spec.get("aim", {})
    for hand, cfg in hands_cfg.items():
        mine = shared.get(hand, [])
        home = cfg.get("home", "hihat" if hand == lead else "snare")
        pieces = sorted({s.piece for s in mine} | {home})
        frm, to, travel, lift = stroke_curves(mine, times, pieces, home, float(spec.get("rest", 0.35)), fps)
        ch = {"kind": "reach", "object": rig, "bone": cfg["bone"], "tip": cfg.get("stick"),
              "targets": [f"ARC_hit_{p}" for p in pieces],
              "from": frm.tolist(), "to": to.tolist(), "travel": _r(travel), "lift": _r(lift),
              "height": float(spec.get("height", 0.07)), "angle": float(spec.get("angle", 40.0))}
        if aim is not False and cfg.get("stick"):
            ch["aim"] = {"shoulder": f"ORG-upper_arm.{hand}", "pair": ["ORG-upper_arm.L", "ORG-upper_arm.R"],
                         "hand": hand,
                         "arm": [f"ORG-upper_arm.{hand}", f"ORG-forearm.{hand}"],
                         "pitch": [-20, 55], "prefer": 15, "front": 0.35, "clear": 0.35, "fold": 0.45,
                         "most": 0.96, "smooth": 0.06, "turn": 60, **(aim or {}), **(cfg.get("aim") or {}),
                         "fps": fps}
        wrist = spec.get("wrist", {})
        if wrist is not False and cfg.get("wrist") is not False:
            ch["wrist"] = {"forearm": f"ORG-forearm.{hand}", "pole": f"upper_arm_ik_target.{hand}", "free": 10,
                           **(wrist or {}), **(cfg.get("wrist") or {})}
        out.append(ch)
    feet = spec.get("feet", {"kick": {"bone": f"foot_fk.{lead}", "axis": "X", "degrees": 14},
                             "hihat_pedal": {"bone": f"foot_fk.{other}", "axis": "X", "degrees": 10}})
    for piece, cfg in (feet or {}).items():
        hits = [s.time for s in strokes if s.piece == piece]
        if hits:
            out.append(_rotate(rig, cfg, pedal_curve(times, hits, fps)))
    beater = spec.get("beater", {"object": "ARC_kick_beater", "axis": "X", "degrees": 50})
    kicks = [s.time for s in strokes if s.piece == "kick"]
    if beater and kicks:
        out.append(_rotate(None, beater, pedal_curve(times, kicks, fps)))
    swing = spec.get("swing", {
        "crash": {"object": "ARC_cymbal_crash", "axis": "X", "degrees": -9, "decay": 1.4, "hz": 2.0},
        "ride": {"object": "ARC_cymbal_ride", "axis": "X", "degrees": -4, "decay": 0.9, "hz": 2.6},
        "hihat": {"object": "ARC_hihat_top", "axis": "X", "degrees": -3, "decay": 0.4, "hz": 3.5}})
    for piece, cfg in (swing or {}).items():
        hits = [s for s in strokes if s.piece == piece]
        if hits:
            curve = swing_curve(times, hits, float(cfg.get("decay", 1.0)), float(cfg.get("hz", 2.0)))
            out.append(_rotate(None, cfg, curve))
    beats, downbeats = getattr(grid, "beats", None), getattr(grid, "downbeats", None)
    alive = moved = None
    if spec.get("life"):
        from core.blender import life
        from core.blender.guitarist import swing_of
        alive = {"swing": swing_of([s for s in strokes if s.piece not in FEET], beats), **spec["life"]}
        moved = life.curves(rig, alive, times, beats, downbeats,
                            life.accents_of([s for s in strokes if s.piece == "crash"]),
                            {h: [(_snap(s.time, fps), s.velocity / 127.0) for s in shared.get(h, [])] for h in hands_cfg})
        for ch, hand in zip(list(out), hands_cfg):      # the reach channels, in the hands' order
            _loosen(ch, moved["hands"].get(hand))
        out += life.head_channels(rig, alive, moved)
        out += _tap(rig, alive, feet or {}, strokes, times, beats, fps)
    dip = beat_curve(times, beats, downbeats) if grid is not None and moved is None else None
    groove = spec.get("groove", {"bone": "torso", "axis": "X", "degrees": 2.5})
    body = spec.get("body", {})
    aimed = [c["bone"] for c in out if c.get("aim")]
    if body is not False and aimed:
        ch = {"kind": "body", "object": rig, "bone": "chest", "hands": aimed, "yaw": 30, "pitch": [-6, 24],
              "share": 0.35, "smooth": 0.15, **(body or {}), "fps": fps, "optional": True}
        if groove and dip is not None:            # the dip carries the shoulders: the body counts it
            ch["dip"] = {"bone": groove.get("bone", "torso"), "axis": groove.get("axis", "X"),
                         "degrees": _r(dip * float(groove.get("degrees", 2.5)))}
        if moved is not None:                     # and so does the chest's own give
            ch["loose"] = life.loose(moved)
        out.append(ch)
    elif moved is not None:
        out += life.chest_channels(rig, moved)
    elif groove and dip is not None:
        out.append(_rotate(rig, groove, dip))
    nod = spec.get("nod", {"bone": "head", "axis": "X", "degrees": 5})
    if nod and dip is not None:
        out.append(_rotate(rig, nod, dip))
    return out


def _loosen(ch: dict, loose: Optional[dict]) -> None:
    """A hand's reach with what it does between its hits (core/blender/life.py, hand_curves)."""
    if not loose:
        return
    lift = np.asarray(ch["lift"])
    # a waiting stick may come down, not onto the piece: that is a note
    ch["lift"] = _r(np.maximum(lift + loose["lift"], np.minimum(lift, WAIT_LOW)))
    ch.update({k: _r(loose[k]) for k in ("side", "front", "rise", "twist")})


def _tap(rig: str, alive: dict, feet: dict, strokes: Sequence[Stroke], times: np.ndarray, beats,
         fps: float) -> List[dict]:
    """The hi-hat's foot keeps the beat while it has nothing to play: the toes up before it,
    down on it."""
    degrees, cfg = float(alive.get("tap", 9.0)), feet.get("hihat_pedal")
    if beats is None or len(beats) < 2 or not degrees or not cfg:
        return []
    mine = np.array([s.time for s in strokes if s.piece == "hihat_pedal"])
    beat = float(np.median(np.diff(beats)))
    free = [b for b in beats if not len(mine) or np.abs(mine - b).min() > beat]
    curve = np.minimum(pedal_curve(times, free, fps), 0.0) / 0.3
    return [_rotate(rig, {**cfg, "degrees": degrees}, curve)]


def _rotate(rig: Optional[str], cfg: dict, curve: np.ndarray) -> dict:
    """A turn about a local axis; left out (with a word) where the scene lacks the part: the
    hands play without a separate cymbal to rock."""
    ch = {"kind": "rotate", "object": cfg.get("object", rig), "axis": cfg.get("axis", "X"),
          "degrees": _r(curve * float(cfg.get("degrees", 10.0))), "optional": True}
    if cfg.get("bone"):
        ch["bone"] = cfg["bone"]
    if not ch["object"]:
        raise ValueError(f"drummer: {cfg} needs an object (or a bone of the rig)")
    return ch


def _r(a) -> list:
    return [round(float(v), 5) for v in a]
