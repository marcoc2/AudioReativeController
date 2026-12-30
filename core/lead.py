"""A solo instrument read as one line that is played: what a lead guitar does at each moment, from its own track.

``read_lead(path, low, high)`` -> ``LeadTrack``, every ~12 ms:

    note     the MIDI pitch with its fraction (bends and vibrato in it), held through rests; of two strings at once,
             the one that sounds most like a note of its own
    level    0..1 how strongly it sounds, evened out as an amplifier does (a held note stays up, a rest is 0)
    pick     1 -> 0 after each note begins, as high as the stroke is hard (less for a hammer-on or a pull-off)
    bend     semitones it has been pushed away from where the note began (-3..3), 0 once a new note is struck
    shake    0..1 vibrato: how much the pitch trembles
    wah      0..1 where the sound's own resonance is: 0 a wah pedal closed (450 Hz), 1 open (2500 Hz), the way it moves
    quack    0..1 how fast it is opening just now: the "wa" of a wah
    hold     0..1 how long the note has been held, 1 after about a second
    swell    0..1 the phrase: how much is being played lately, over a second or so
    flow     a place that only goes forward, by as much as is played: about 1 a second while it sounds, nearly still
             in a rest, and a leap at each hard stroke

``notes(track)`` are its notes, (start, end, pitch, velocity), and ``python -m core.lead solo.wav --midi song.mid
--output song_solo.mid`` puts them in a MIDI file, beside the tracks there, so that every trigger can follow them:
"solo" all its notes, "solo soft" the hammer-ons and pull-offs, "solo peaks" the hardest strokes, no two within a
second, "solo phrases" the first note after a rest. The track is told by its own recording: a stem with a rhythm guitar in it gives the rhythm guitar's pulse.
The analysis is cached beside the file (``.lead-<low>-<high>.npz``).
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, fields
from pathlib import Path
from typing import List, Tuple

import numpy as np

SR = 22050
HOP = 256
PARTS = ("note", "level", "pick", "bend", "shake", "wah", "quack", "hold", "swell", "flow")
_BINS = 5                                               # bins a semitone
_CACHE_VERSION = 5


@dataclass
class LeadTrack:
    times: np.ndarray
    note: np.ndarray
    level: np.ndarray
    pick: np.ndarray
    bend: np.ndarray
    shake: np.ndarray
    wah: np.ndarray
    quack: np.ndarray
    hold: np.ndarray
    swell: np.ndarray
    flow: np.ndarray
    strokes: np.ndarray                                 # seconds of each stroke
    force: np.ndarray                                   # 0..1 how hard each one is

    def at(self, part: str, t: float) -> float:
        return float(np.interp(t, self.times, getattr(self, part)))


def _glide(x: np.ndarray, rise: float, fall: float) -> np.ndarray:
    """``x`` followed with a time constant (seconds) up and another down."""
    up, down = (1 - np.exp(-HOP / SR / max(s, 1e-4)) for s in (rise, fall))
    out, v = np.empty(len(x)), 0.0
    for i, a in enumerate(x):
        v += (a - v) * (up if a > v else down)
        out[i] = v
    return out


def _pitch(y: np.ndarray, low: float, high: float, struck: np.ndarray) -> np.ndarray:
    """The line's pitch a frame: the note whose harmonics are all there, by the smoothest way through them."""
    import librosa
    span = int((min(high + 40, 122) - low) * _BINS)
    spec = np.abs(librosa.cqt(y, sr=SR, hop_length=HOP, fmin=librosa.midi_to_hz(low), n_bins=span, bins_per_octave=12 * _BINS, filter_scale=0.6))
    spec = np.sqrt(spec / (spec.max(axis=0, keepdims=True) + 1e-9))
    n = int((high - low) * _BINS)
    score = np.zeros((n, spec.shape[1]))
    for h in range(1, 9):
        at = int(round(12 * _BINS * np.log2(h)))
        if at + n <= span:
            score += 0.82 ** (h - 1) * spec[at:at + n]
        between = int(round(12 * _BINS * np.log2(h + 0.5)))     # sound between the harmonics: it is a lower note's
        if between + n <= span:
            score -= 0.45 * 0.82 ** (h - 1) * spec[between:between + n]
    score /= np.maximum(score.max(axis=0, keepdims=True), 1e-6)
    reach = 3                                           # bins it may slide in a frame (a fast bend); further is a leap
    best, came = score[:, 0].copy(), np.zeros(score.shape, dtype=np.int32)
    idx = np.arange(n)
    for t in range(1, score.shape[1]):
        leap = 0.35 if struck[t] else 1.6
        k = int(np.argmax(best))
        now, frm = np.full(n, best[k] - leap), np.full(n, k)
        for d in range(-reach, reach + 1):
            src = np.clip(idx + d, 0, n - 1)
            v = best[src] - 0.05 * abs(d)
            better = v > now
            now[better], frm[better] = v[better], src[better]
        best = now + score[:, t]
        best -= best.max()
        came[:, t] = frm
    path = np.empty(score.shape[1], dtype=int)
    path[-1] = int(np.argmax(best))
    for t in range(len(path) - 1, 0, -1):
        path[t - 1] = came[path[t], t]
    p = np.clip(path, 1, n - 2)                         # between the bins: the peak of the parabola through three
    a, b, c = (score[p + d, np.arange(len(p))] for d in (-1, 0, 1))
    curve = a - 2 * b + c
    return low + (p + np.where(np.abs(curve) > 1e-6, np.clip(0.5 * (a - c) / np.where(np.abs(curve) > 1e-6, curve, 1.0), -0.5, 0.5), 0.0)) / _BINS


def _with_legato(note: np.ndarray, sounding: np.ndarray, peaks: np.ndarray, force: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """The strokes, and with them, softer, the notes that begin without one: hammer-ons, pull-offs."""
    n, extra = len(note), []
    for i in np.flatnonzero(np.abs(np.diff(note)) > 0.6) + 1:
        if i < 6 or i + 6 >= n or not sounding[i]:
            continue
        if abs(np.median(note[i + 1:i + 6]) - np.median(note[i - 6:i - 1])) < 0.8:
            continue                                    # a slip of the reading, not a note
        if (len(peaks) and np.abs(peaks - i).min() < 8) or (extra and i - extra[-1] < 6):
            continue
        extra.append(i)
    at = np.concatenate([peaks, np.array(extra, dtype=int)]).astype(int)
    hard = np.concatenate([force, np.full(len(extra), 0.4)])
    order = np.argsort(at)
    return at[order], hard[order]


def _wah(y: np.ndarray, sounding: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Where the sound's resonance is, and how fast it opens: each third of an octave against its own usual share."""
    import librosa
    from scipy.ndimage import gaussian_filter, gaussian_filter1d
    n = len(sounding)
    if not sounding.any():
        return np.zeros(n), np.zeros(n)
    power = np.abs(librosa.stft(y, n_fft=2048, hop_length=HOP))[:, :n] ** 2
    f = np.maximum(librosa.fft_frequencies(sr=SR, n_fft=2048), 1.0)
    bands = np.linspace(np.log2(250.0), np.log2(4000.0), 64)
    w = np.exp(-0.5 * ((np.log2(f)[None, :] - bands[:, None]) / 0.16) ** 2)
    share = 0.5 * np.log(w / w.sum(axis=1, keepdims=True) @ power + 1e-10 * power.max())
    share -= share.mean(axis=0)
    share = gaussian_filter(share - np.median(share[:, sounding], axis=1, keepdims=True), (0, 1.5))
    pull = np.exp(3.0 * share)
    place = (pull * bands[:, None]).sum(axis=0) / pull.sum(axis=0)
    heard = np.flatnonzero(sounding)                    # through a rest it stays where it was
    place = place[heard[np.clip(np.searchsorted(heard, np.arange(n), side="right") - 1, 0, len(heard) - 1)]]
    wah = np.clip((gaussian_filter1d(place, 1.5) - np.log2(450.0)) / np.log2(2500.0 / 450.0), 0.0, 1.0)
    quack = np.clip(np.gradient(wah) * SR / HOP / 9.0, 0.0, 1.0) * sounding
    return wah, _glide(quack, 0.01, 0.10)


def analyse(y: np.ndarray, low: float = 46, high: float = 88) -> LeadTrack:
    """The line of a mono signal at ``SR``."""
    import librosa
    from scipy.ndimage import gaussian_filter1d, median_filter
    n = 1 + len(y) // HOP
    times, dt = np.arange(n) * HOP / SR, HOP / SR
    rms = librosa.feature.rms(y=y, frame_length=1024, hop_length=HOP)[0][:n]
    top = np.percentile(rms[rms > rms.max() * 0.02], 90) if rms.max() > 0 else 1.0
    loud = np.clip(rms / (top + 1e-12), 0.0, 1.0)
    level = _glide(np.clip((loud - 0.02) / 0.98, 0.0, 1.0) ** 0.45, 0.015, 0.09)
    flux = librosa.onset.onset_strength(y=y, sr=SR, hop_length=HOP, n_mels=64, fmax=8000)[:n]
    flux = np.where(loud > 0.03, flux, 0.0)
    peaks = librosa.onset.onset_detect(onset_envelope=flux, sr=SR, hop_length=HOP, backtrack=False, delta=0.12, wait=5)
    grown = np.array([loud[i:i + 6].max() - loud[max(i - 5, 0):max(i, 1)].min() for i in peaks])
    peaks = peaks[grown > 0.05] if len(peaks) else peaks
    force = np.array([loud[i:i + 6].max() for i in peaks]) if len(peaks) else np.zeros(0)
    force = np.clip(0.35 + 0.65 * force, 0.0, 1.0)
    struck = np.zeros(n, dtype=bool)
    for i in peaks:
        struck[max(i - 3, 0):i + 5] = True
    note = _pitch(y, low, high, struck)[:n]
    note = median_filter(note, size=5)
    sounding = level > 0.16
    solid = loud > 0.04                                 # the last of a note's sound has no pitch to read
    heard = np.flatnonzero(solid & np.append(solid[6:], np.zeros(6, dtype=bool)))
    if len(heard):                                      # through it, and a rest: the last note
        note = note[heard[np.clip(np.searchsorted(heard, np.arange(n), side="right") - 1, 0, len(heard) - 1)]]
    peaks, force = _with_legato(note, sounding, peaks, force)
    step = np.diff(note, prepend=note[0])
    smooth = np.cumsum(np.where(np.abs(step) > 0.6, 0.0, step))     # the pitch without its leaps: bends, slides, vibrato
    pick, since, bend, hold = np.zeros(n), np.full(n, 1e3), np.zeros(n), np.zeros(n)
    for k, i in enumerate(peaks):
        j = peaks[k + 1] if k + 1 < len(peaks) else n
        pick[i:j] = force[k] * np.exp(-np.arange(j - i) * dt / 0.14)
        since[i:j] = np.arange(j - i) * dt
        a = min(i + 4, j - 1)
        bend[a:j] = np.clip(smooth[a:j] - np.median(smooth[a:min(a + 5, j)]), -3.0, 3.0)
    bend = np.where(sounding, bend, 0.0)
    bend = gaussian_filter1d(bend, 2.0)
    hold = np.where(sounding, 1.0 - np.exp(-np.minimum(since, 30.0) / 0.5), 0.0) * level
    wave = gaussian_filter1d(smooth, 0.022 / dt) - gaussian_filter1d(smooth, 0.11 / dt)
    shake = np.clip(gaussian_filter1d(np.abs(wave) * (level > 0.3), 0.12 / dt) / 0.22, 0.0, 1.0)
    wah, quack = _wah(y, sounding)
    swell = np.clip(gaussian_filter1d(level + 0.35 * pick, 0.45 / dt) / 0.95, 0.0, 1.0)
    flow = np.cumsum((0.06 + 0.75 * level + 1.3 * pick) * dt)
    return LeadTrack(times, note, level, pick, bend, shake, wah, quack, hold, swell, flow, times[peaks] if len(peaks) else np.zeros(0), force)


def read_lead(path, low: float = 46, high: float = 88) -> LeadTrack:
    """Analyse a track (any format librosa reads), cached beside it."""
    path = Path(path)
    cache = path.with_name(f"{path.name}.lead-{low:g}-{high:g}.npz")
    stamp = np.array([path.stat().st_mtime, path.stat().st_size, _CACHE_VERSION])
    names = [f.name for f in fields(LeadTrack)]
    if cache.exists():
        try:
            z = np.load(cache)
            if np.array_equal(z["stamp"], stamp):
                return LeadTrack(*(z[k] for k in names))
        except Exception:
            pass
    import librosa
    y, _ = librosa.load(str(path), sr=SR, mono=True)
    track = analyse(y, low, high)
    try:
        np.savez(cache, stamp=stamp, **{k: getattr(track, k) for k in names})
    except OSError:
        pass
    return track


def notes(track: LeadTrack) -> List[Tuple[float, float, int, int]]:
    """(start, end, pitch, velocity) of its notes: one a stroke, and one more where a stroke's note leaps to another."""
    out = []
    dt = track.times[1] - track.times[0]
    for k, t in enumerate(track.strokes):
        i = int(round(t / dt))
        j = int(round(track.strokes[k + 1] / dt)) if k + 1 < len(track.strokes) else len(track.times)
        quiet = np.flatnonzero(track.level[i + 6:j] < 0.16)
        j = i + 6 + int(quiet[0]) if len(quiet) else j
        whole = np.round(track.note[i:j])
        a = 0
        while a < len(whole):                           # hammer-ons and pull-offs: a pitch that stays 60 ms
            b = a + 1
            while b < len(whole) and abs(whole[b] - whole[a]) < 1:
                b += 1
            if (b - a) * dt >= 0.06 or (a == 0 and b == len(whole)):
                if out and out[-1][0] >= t and out[-1][2] == int(whole[a]):
                    out[-1] = (out[-1][0], (i + b) * dt, out[-1][2], out[-1][3])
                else:
                    first = not (out and out[-1][0] >= t)
                    out.append((t if first else (i + a) * dt, (i + b) * dt, int(whole[a]), int(np.clip(track.force[k] * 127 * (1.0 if first else 0.75), 1, 127))))
            a = b
    return out


def tracks(track: LeadTrack) -> dict:
    """The notes by what they are for: see the module's own words."""
    every = notes(track)
    peaks, last = [], -1e9
    hard = np.percentile([v for *_, v in every], 80) if every else 0
    for n in every:
        if n[3] >= hard and n[0] - last > 1.0:
            peaks.append(n)
            last = n[0]
    phrases = [n for k, n in enumerate(every) if k == 0 or n[0] - every[k - 1][1] > 0.18]
    return {"solo": every, "solo soft": [n for n in every if n[3] <= 52] or every[:1], "solo peaks": peaks, "solo phrases": phrases}


def write_midi(track: LeadTrack, midi, output, offset: float = 0.0) -> dict:
    """``midi`` with the line's ``tracks`` added; ``offset``: seconds the song starts after the MIDI. How many notes in each."""
    import mido
    mid = mido.MidiFile(str(midi))
    tempo = next((m.tempo for t in mid.tracks for m in t if m.type == "set_tempo"), 500000)
    wrote = {}
    for name, line_notes in tracks(track).items():
        events = []
        for a, b, pitch, velocity in line_notes:
            events += [(a - offset, 1, pitch, velocity), (max(b, a + 0.03) - offset, 0, pitch, 0)]
        line, now = mido.MidiTrack([mido.MetaMessage("track_name", name=name)]), 0
        for t, on, pitch, velocity in sorted(events):
            tick = max(0, int(round(mido.second2tick(max(t, 0.0), mid.ticks_per_beat, tempo))))
            line.append(mido.Message("note_on" if on else "note_off", note=pitch, velocity=velocity, channel=11, time=max(0, tick - now)))
            now = max(now, tick)
        mid.tracks.append(line)
        wrote[name] = len(line_notes)
    mid.save(str(output))
    return wrote


def main() -> None:
    ap = argparse.ArgumentParser(description="Put the notes of a solo's own recording in a MIDI file, as a track named solo.")
    ap.add_argument("audio")
    ap.add_argument("--midi", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--midi-offset", type=float, default=0.0)
    ap.add_argument("--low", type=float, default=46)
    ap.add_argument("--high", type=float, default=88)
    a = ap.parse_args()
    print(write_midi(read_lead(a.audio, a.low, a.high), a.midi, a.output, a.midi_offset))


if __name__ == "__main__":
    main()
