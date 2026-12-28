"""What moves in the Blender scene, frame by frame, from the music.

The ``source: blender`` layer (core/video/blender_layer.py) describes it:

    performers: [...]            # core/blender/drummer.py, core/blender/guitarist.py
    shots: {every: 2, list: [...]}   # the camera's shots, a cut every few bars (core/blender/camera.py)
    drive:                       # anything else the music moves: any knob (layers._knob)
      - {object: Lamp, path: energy, knob: {hits: {track: drums (midi), notes: [49]}, envelope: 0.8},
         gain: 400, add: true}                       # a value (add: on top of its value at rest)
      - {object: Capybara_rig, bone: head, rotate: Z, knob: {lfo: sine, period: 4/1}, gain: 8}
                                                     # a turn about a local axis, in degrees
    markers: {score: input/me_diz/sheetsage, snap: beat}   # the bars always; with a score, its
                                                     # sections and chords too

``build`` turns it into what tools/blender/arc_bridge.py takes: one value a frame for the
song frames asked for (Blender frame k = song second k / fps). Knobs that glide or count
are worked out from the song's start, so a frame looks the same whatever stretch is rendered.
"""
from __future__ import annotations

import math
from typing import List, Optional, Sequence

import numpy as np

from core.blender import camera, drummer, face, guitarist, life


def frame_times(start: int, count: int, fps: float) -> np.ndarray:
    return (start + np.arange(count)) / float(fps)


def _events(spec, notes, onset_loader, grid):
    from core.video.layers import _layer_events
    return _layer_events(spec, notes, onset_loader, grid)


def performer_channels(spec: dict, notes: Sequence, times: np.ndarray, fps: float, grid=None,
                       onset_loader=None) -> List[dict]:
    """A performer's channels: what it plays, its eyes blinking and its mouth singing (core/blender/face.py)."""
    playing = _playing(spec, notes, times, fps, grid, onset_loader)
    turns = next((ch.pop("blinks") for ch in playing if "blinks" in ch), [])
    return playing + face.blink_channel(spec["rig"], spec.get("blink", {}), times, turns) \
        + face.sing_channels(spec["rig"], spec.get("sing"), times)


def _playing(spec: dict, notes: Sequence, times: np.ndarray, fps: float, grid=None,
             onset_loader=None) -> List[dict]:
    kind = spec.get("kind")
    if kind == "drummer":
        if not spec.get("notes"):
            raise ValueError("drummer: needs notes: (a trigger: the drum notes it plays)")
        return drummer.channels(spec, _events(spec["notes"], notes, onset_loader, grid), times, grid, fps)
    if kind == "guitarist":
        strums = _events(spec["strums"], notes, onset_loader, grid) if spec.get("strums") else []
        chords = []
        if spec.get("chords"):
            from core.video.composer import load_score
            chords = load_score(spec["chords"], grid).chords
        swing = spec.get("swing")
        swung = _events(swing, notes, onset_loader, grid) if isinstance(swing, dict) else None
        return guitarist.channels(spec, strums, chords, times, grid, swung)
    raise ValueError(f"performer: unknown kind {kind!r} (drummer, guitarist)")


def drive_channels(drives: Sequence[dict], notes: Sequence, start: int, count: int, fps: float,
                   grid=None, features_at=None, onset_loader=None) -> List[dict]:
    """Each ``drive:`` entry as a channel: its knob asked frame by frame from the song's start."""
    from core.video.layers import _music_knob
    out = []
    for i, d in enumerate(drives or []):
        if not d.get("object") or "knob" not in d:
            raise ValueError(f"drive {i}: needs object: and knob:")
        f = _music_knob(f"drive {i}", d["knob"], notes, features_at, onset_loader, grid)
        gain, bias = float(d.get("gain", 1.0)), float(d.get("bias", 0.0))
        vals = [bias + gain * float(f(k / fps)) for k in range(0, start + count)][start:]
        ch = {"object": d["object"]}
        if d.get("bone"):
            ch["bone"] = d["bone"]
        if d.get("rotate"):
            ch.update(kind="rotate", axis=str(d["rotate"]).upper(), degrees=[round(v, 5) for v in vals])
        else:
            if not d.get("path"):
                raise ValueError(f"drive {i}: needs path: (or rotate: X|Y|Z)")
            ch.update(kind="value", path=d["path"], values=[round(v, 6) for v in vals], add=bool(d.get("add")))
            if d.get("index") is not None:
                ch["index"] = int(d["index"])
        out.append(ch)
    return out


def markers(grid, start: int, count: int, fps: float, spec: Optional[dict] = None) -> List[list]:
    """The bars (DAW numbers), and with a ``score:`` its sections and chords, as [frame, name]
    within the frames."""
    end = start + count
    out: List[list] = []
    if grid is not None and getattr(grid, "downbeats", None) is not None:
        for i, t in enumerate(np.asarray(grid.downbeats, dtype=float)):
            f = int(round(t * fps))
            if start <= f < end:
                out.append([f, str(i + 1)])
    if spec and spec.get("score"):
        from core.video.composer import load_score
        score = load_score(spec, grid)
        for span in score.sections:
            f = int(round(span.start * fps))
            if start <= f < end:
                out.append([f, f"[{span.label}]"])
        for span in score.chords:
            f = int(round(span.start * fps))
            if start <= f < end and span.label != "N":
                out.append([f, span.label])
    return out


def build(spec: dict, notes: Sequence, start: int, count: int, fps: float, grid=None,
          features_at=None, onset_loader=None, audio: Optional[str] = None) -> dict:
    """The motion of ``spec`` (a blender layer) over song frames start .. start + count - 1."""
    times = frame_times(start, count, fps)
    chans: List[dict] = []
    for p in spec.get("performers") or []:
        chans += performer_channels(p, notes, times, fps, grid, onset_loader)
    chans += drive_channels(spec.get("drive"), notes, start, count, fps, grid, features_at, onset_loader)
    if spec.get("shots"):                       # the camera's shots (core/blender/camera.py)
        if not spec.get("camera"):
            raise ValueError("blender: shots: need camera: (the camera they move)")
        chans += camera.channels({**spec["shots"], "camera": spec["camera"]}, times, grid)
    out = {"start": int(start), "count": int(count), "channels": chans,
           "markers": markers(grid, start, count, fps, spec.get("markers"))}
    if audio:
        out["audio"] = str(audio)
    return out


PER_FRAME = ("values", "degrees", "from", "to", "travel", "lift",    # a channel's lists, one value a frame
             "side", "front", "rise",                                # (a move's; "front" is a setting elsewhere)
             "roll", "lean", "twist")                                # (with side and rise: a body's or a hand's give)


def _settings_and_columns(ch: dict):
    """A channel's settings (everything but its per-frame lists, nested ones too) and those lists."""
    head, cols = {}, []
    for key in sorted(ch):
        value = ch[key]
        if key in PER_FRAME and isinstance(value, list):
            cols.append(value)
        elif isinstance(value, dict):
            head[key], more = _settings_and_columns(value)
            cols += more
        else:
            head[key] = value
    return head, cols


def frames_around(motion: dict) -> int:
    """How many frames on either side move a frame's picture: Blender smooths a body's turn and
    lean over time (tools/blender/arc_bridge.py, put_body) and a stick's pitch after it, so a
    frame there looks as its neighbours' notes say too."""
    body = aim = 0.0
    for ch in motion.get("channels", []):
        if ch.get("kind") == "body":
            body = max(body, 4 * float(ch.get("smooth", 0.15)) * float(ch.get("fps", 30.0)))
        if ch.get("aim"):
            a = ch["aim"]
            aim = max(aim, 3 * float(a.get("smooth", 0.06)) * float(a.get("fps", 30.0)))
    return int(math.ceil(body + aim))


def frame_digests(motion: dict) -> List[str]:
    """One short digest a frame of everything that sets how it looks: what the motion sets
    there, and on the ``frames_around`` it on either side. A frame whose digest is unchanged
    looks the same (the cache keeps it)."""
    import hashlib
    count = int(motion["count"])
    rows = [hashlib.blake2b(digest_size=8) for _ in range(count)]
    for ch in motion.get("channels", []):
        head, cols = _settings_and_columns(ch)
        head = repr(head).encode()
        for i in range(count):
            rows[i].update(head)
            rows[i].update(repr([c[i] for c in cols]).encode())
    local = [r.digest() for r in rows]
    around = frames_around(motion)
    out = []
    for i in range(count):
        h = hashlib.blake2b(digest_size=8)
        for d in local[max(0, i - around):i + around + 1]:
            h.update(d)
        out.append(h.hexdigest())
    return out
