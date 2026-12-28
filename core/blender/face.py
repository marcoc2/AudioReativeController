"""Faces: the eyes blink now and then, at random, and the mouth sings a voice's stem, as
shape keys the scene's face has.

    performers:
      - kind: drummer                       # any performer
        rig: Capybara_rig
        blink: {key: ARC_blink, every: [2, 6], double: 0.15, seed: 0}
                                            # a shape key (0 open, 1 shut) on the rig's meshes
                                            # (its children too: a face hanging from a bone);
                                            # a blink every 2 to 6 seconds, one in ~7 twice
                                            # over (false: the eyes stay open)

        sing: {audio: input/song/voices.mp3, open: 1.0, late: 0.0}
                                            # the mouth follows that file (the voice alone, as
                                            # long as the song): shut in its silences, wider on
                                            # loud and open vowels. ``open``: how wide (1: the
                                            # loudest "a" drops the jaw all the way); ``late``:
                                            # seconds after the voice (a second singer).
                                            # Without ``sing`` the mouth stays as it is drawn

The mouth has two shape keys: ``ARC_mouth_shut`` (0 as drawn, 1 shut) and ``ARC_mouth_open``
(0 as drawn, 1 the jaw down). Every frame has one opening, 0..1: up to ``DRAWN`` it lets go of
the first, past it it pulls the second.

The blinks are drawn from the song's start, by a generator seeded with the rig's name (and
``seed``): a frame blinks the same whatever stretch is rendered, and two capybaras don't blink
together. A blink shuts fast and opens slower: ``CLOSE`` seconds to shut, ``SHUT`` shut,
``OPEN`` to open (tools/blender/arc_bridge.py keys the value: put_shape).
"""
from __future__ import annotations

import subprocess
import zlib
from functools import lru_cache
from typing import List, Sequence, Tuple

import numpy as np

CLOSE = 0.07                    # seconds an eyelid takes to come down
SHUT = 0.04                     # stays down
OPEN = 0.14                     # takes to go back up
NEAR = 0.6                      # a random blink this close to a head turn's gives way to it
AGAIN = 0.12                    # a double blink's second one starts this long after the first opens

RATE = 16000                    # the voice is read at this many samples a second
HOP = 100                       # and measured this many times a second
WINDOW = 0.04                   # over this many seconds
FLOOR = 24.0                    # dB under the voice's loud level (its 95th percentile) where the mouth is shut
VOWEL = (0.42, 0.58)            # an opening's part any sound gives, and the part only an open vowel does
LOW, HIGH = (200.0, 500.0), (550.0, 1300.0)     # Hz: where a closed vowel (i, u) and an open one (a) are strong
DIP = 0.25                      # seconds round a moment its loudness is judged against: syllables show in a long phrase
RISE, FALL = 0.035, 0.07        # seconds the jaw takes to open, to close (one pole)
AHEAD = 0.04                    # the mouth shapes a sound this long before it is heard
DRAWN = 0.45                    # the opening that is the mouth as drawn


def blink_starts(seed: int, end: float, every: Sequence[float] = (2.0, 6.0), double: float = 0.15) -> List[float]:
    """When each blink starts, seconds from the song's start up to ``end``: one every
    ``every`` (low, high) seconds, at random, ``double`` of them twice over."""
    rng = np.random.default_rng(seed)
    lo, hi = float(every[0]), float(every[1])
    if not 0.0 < lo <= hi:
        raise ValueError(f"blink: every {list(every)} (two seconds, low <= high)")
    out: List[float] = []
    t = float(rng.uniform(0.0, hi))
    while t < end:
        out.append(t)
        if rng.random() < double:
            out.append(t + CLOSE + SHUT + OPEN + AGAIN)
        t = out[-1] + float(rng.uniform(lo, hi))
    return out


def blink_curve(times: np.ndarray, starts: Sequence[float]) -> np.ndarray:
    """How shut the eyes are at each of ``times``, 0 (open) to 1 (shut)."""
    out = np.zeros(len(times))
    t = np.asarray(times, dtype=float)
    for s in starts:
        x = t - s
        down = (x >= 0) & (x < CLOSE)
        out[down] = np.maximum(out[down], np.sin(0.5 * np.pi * x[down] / CLOSE))
        out[(x >= CLOSE) & (x < CLOSE + SHUT)] = 1.0
        up = (x >= CLOSE + SHUT) & (x < CLOSE + SHUT + OPEN)
        y = (x[up] - CLOSE - SHUT) / OPEN
        out[up] = np.maximum(out[up], 1.0 - y * y * (3 - 2 * y))
    return out


def blink_channel(rig: str, spec, times: np.ndarray, also: Sequence[float] = ()) -> List[dict]:
    """The blinks of ``rig``'s face at ``times`` as a shape channel ([] with ``blink: false``);
    left out, with a word, where the face has no such shape key. ``also``: seconds it blinks at
    besides (a wide turn of the head: core/blender/life.py); a random blink next to one is dropped."""
    if spec is False:
        return []
    cfg = {"key": "ARC_blink", "every": [2.0, 6.0], "double": 0.15, "seed": 0, **(spec or {})}
    seed = zlib.crc32(rig.encode("utf-8")) ^ int(cfg["seed"])
    starts = blink_starts(seed, float(times[-1]) + 1.0 if len(times) else 0.0, cfg["every"], float(cfg["double"]))
    starts = sorted([s for s in starts if all(abs(s - a) > NEAR for a in also)] + list(also))
    return [{"kind": "shape", "object": rig, "key": cfg["key"], "optional": True,
             "values": [round(float(v), 4) for v in blink_curve(times, starts)]}]


@lru_cache(maxsize=4)
def _voice(path: str) -> np.ndarray:
    """A sound file as mono floats at ``RATE``."""
    run = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-ac", "1", "-ar", str(RATE), "-f", "f32le", "-"],
                         capture_output=True)
    if run.returncode or not run.stdout:
        raise ValueError(f"sing: cannot read {path}: {run.stderr.decode(errors='replace').strip()}")
    return np.frombuffer(run.stdout, np.float32)


def _follow(x: np.ndarray) -> np.ndarray:
    """``x`` (``HOP`` a second) as a jaw follows it: ``RISE`` seconds up, ``FALL`` down."""
    up, down = (1.0 - np.exp(-1.0 / (HOP * tau)) for tau in (RISE, FALL))
    out = np.empty(len(x))
    v = 0.0
    for i, target in enumerate(x):
        v += (target - v) * (up if target > v else down)
        out[i] = v
    return out


def mouth_opening(voice: np.ndarray) -> np.ndarray:
    """How open the mouth singing ``voice`` (at ``RATE``) is, 0 shut to 1, ``HOP`` a second."""
    step, size = RATE // HOP, int(WINDOW * RATE)
    count = len(voice) // step + 1
    padded = np.pad(np.asarray(voice, dtype=np.float32), (size // 2, size))
    window = np.hanning(size)
    hz = np.fft.rfftfreq(size, 1.0 / RATE)
    low, high = ((hz >= a) & (hz < b) for a, b in (LOW, HIGH))
    level, bright = np.zeros(count), np.zeros(count)
    for a in range(0, count, 4096):                 # a few thousand windows at a time
        at = np.arange(a, min(a + 4096, count))
        power = np.abs(np.fft.rfft(padded[at[:, None] * step + np.arange(size)] * window, axis=1)) ** 2
        level[at] = power.sum(axis=1)
        bright[at] = power[:, high].sum(axis=1) / (power[:, low].sum(axis=1) + power[:, high].sum(axis=1) + 1e-12)
    db = 10.0 * np.log10(level + 1e-9)
    sung = db > db.max() - 40.0
    if level.max() < 1e-6 or not sung.any():
        return np.zeros(count)
    loud = np.percentile(db[sung], 95)
    heard = np.clip((db - (loud - FLOOR)) / FLOOR, 0.0, 1.0)
    # a syllable is a dip in the loudness next to what is around it, however loud the phrase
    reach = int(DIP * HOP)
    around = np.lib.stride_tricks.sliding_window_view(np.pad(db, reach, mode="edge"), 2 * reach + 1).max(axis=1)
    dip = np.clip(1.0 - (around - db) / 12.0, 0.0, 1.0)
    # the vowels against this singer's own: from their closed ones to their open ones
    lo, hi = np.percentile(bright[heard > 0.4], [15, 85]) if (heard > 0.4).any() else (0.0, 1.0)
    vowel = np.clip((bright - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    return _follow(np.sqrt(heard) * dip * (VOWEL[0] + VOWEL[1] * vowel))


@lru_cache(maxsize=4)
def _opening_of(path: str) -> np.ndarray:
    return mouth_opening(_voice(path))


def mouth_shapes(opening: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """(shut, open): the two shape keys' values for each opening, 0..1."""
    x = np.clip(opening, 0.0, 1.0)
    return np.clip(1.0 - x / DRAWN, 0.0, 1.0), np.clip((x - DRAWN) / (1.0 - DRAWN), 0.0, 1.0)


def sing_channels(rig: str, spec, times: np.ndarray) -> List[dict]:
    """The mouth of ``rig``'s face following ``spec``'s voice at ``times`` ([] without one)."""
    if not spec:
        return []
    if not spec.get("audio"):
        raise ValueError("sing: needs audio: (the voice alone, as long as the song)")
    curve = _opening_of(str(spec["audio"]))
    at = np.asarray(times, dtype=float) - float(spec.get("late", 0.0)) + AHEAD
    values = float(spec.get("open", 1.0)) * np.interp(at * HOP, np.arange(len(curve)), curve, left=0.0, right=0.0)
    return [{"kind": "shape", "object": rig, "key": key, "values": [round(float(v), 3) for v in column]}
            for key, column in zip(("ARC_mouth_shut", "ARC_mouth_open"), mouth_shapes(values))]
