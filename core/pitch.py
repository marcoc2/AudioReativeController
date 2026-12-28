"""The melody of a recording: the note a single voice (a singer, a bass, a flute) is on at each
moment, read from its stem.

``read_pitch(path, low, high)`` -> ``PitchTrack`` every ~12 ms: ``note``, a MIDI pitch with its
fraction (vibrato and slides included), held through breaths and consonants; ``level``, 0..1, how loud the stem is. ``low`` and ``high`` are the
MIDI notes to look between: a range that fits the part keeps it from landing an octave off.
One voice at a time: a strummed guitar has no single note to find. The analysis is cached next to
the stem (``.pitch-<low>-<high>.npz``).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

SR = 11025
HOP = 128
_CACHE_VERSION = 1


@dataclass
class PitchTrack:
    times: np.ndarray
    note: np.ndarray
    level: np.ndarray


def analyse(y: np.ndarray, low: float = 40, high: float = 84, sr: int = SR) -> PitchTrack:
    """The melody of a mono signal at ``sr``."""
    import librosa
    from scipy.ndimage import median_filter
    fmin, fmax = (float(librosa.midi_to_hz(n)) for n in (low, high))
    frame = 2 ** int(np.ceil(np.log2(4 * sr / fmin)))               # four periods of the lowest note
    f, voiced, _ = librosa.pyin(y, fmin=fmin, fmax=fmax, sr=sr, frame_length=frame, hop_length=HOP, resolution=0.2)
    rms = librosa.feature.rms(y=y, frame_length=512, hop_length=HOP)[0][:len(f)]
    loud = rms[rms > 0]
    level = np.clip(rms / ((np.percentile(loud, 95) if len(loud) else 1.0) + 1e-12), 0.0, 1.0)
    note = np.where(voiced & (level > 0.05), librosa.hz_to_midi(np.where(voiced, f, 440.0)), np.nan)
    at = np.flatnonzero(~np.isnan(note))
    if len(at) == 0:
        note = np.full(len(f), (low + high) / 2.0)
    else:                                                          # unsung: the last note sung (the first, before it)
        last = np.clip(np.searchsorted(at, np.arange(len(f)), side="right") - 1, 0, len(at) - 1)
        note = median_filter(note[at[last]], size=7)
    return PitchTrack(np.arange(len(f)) * HOP / sr, note, level)


def read_pitch(path, low: float = 40, high: float = 84) -> PitchTrack:
    """Analyse a stem (any format librosa reads), cached beside it."""
    path = Path(path)
    cache = path.with_name(f"{path.name}.pitch-{low:g}-{high:g}.npz")
    stamp = np.array([path.stat().st_mtime, path.stat().st_size, _CACHE_VERSION])
    if cache.exists():
        try:
            z = np.load(cache)
            if np.array_equal(z["stamp"], stamp):
                return PitchTrack(z["times"], z["note"], z["level"])
        except Exception:
            pass
    import librosa
    y, _ = librosa.load(str(path), sr=SR, mono=True)
    track = analyse(y, low, high)
    try:
        np.savez(cache, stamp=stamp, times=track.times, note=track.note, level=track.level)
    except OSError:
        pass
    return track
