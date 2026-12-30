"""The ``refracta`` layer: a ribbon of dark iridescent glass that turns in a studio. GPU (core/refracta.py).

    layers:
      - source: refracta
        pulse: {track: drums, notes: [36]}      # a light runs along the neon edge, and a wave through the film with it
        flash: {track: drums, notes: [38]}      # a studio lamp sweeps over the glass
        glint: {track: drums, notes: [42]}      # sparks across the blade: the bar, from one end to the other
        burst: {track: drums, notes: [49]}      # the whole film lights up, the black parts too
        note: {tune: stems/voice.mp3, part: note}       # a bead of light on the edge: how far along
        level: {tune: stems/voice.mp3, part: level}     # how bright it is, and how far the folds open
        low: 53, high: 63                       # the notes at the two ends
        thick: {tune: stems/bass.mp3, part: level}      # how thick the ribbon is
        strings: {feature: level, audio: stems/guitar.mp3, ...}     # the dark lines swing, and the film ripples
        harmony: {score: stems/harmony}         # the chord: the film's colours, the neon and the lamps; a tense one has more bands

Every ``phrase`` bars the piece winds itself into another shape, over the last ``morph`` of them.

    turn: 5             # bars it takes to turn once
    phrase: 4
    morph: 1
    key: 1              # the pitch class drawn in ``hue``; the others go round by fifths
    hue: 0.95
    film: 1.0           # how strong the iridescence is
    film_thickness: 280 # nanometres: which colours
    film_bands: 1.0     # how many bands cross the piece
    dispersion: 1.0     # how far the glass splits white light
    dark: 2.0           # how fast the glass swallows light
    place: 0.5          # its middle in the picture, from the bottom
    size: 1.0
    samples: 2          # a pixel's rays, across and down
    camera: {from: 58, keys: [...]}      # flies round it (core/flight.py); place: then has no say
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from core.flight import Flight

RUN = 0.55                              # seconds a pulse takes from one point to the other
SHAPES = (                              # what the phrases wind it into
    dict(turns=1.70, dome=1.05, height=1.15, flare=0.22, wave=0.10, lean=0.45, size=1.00),
    dict(turns=1.20, dome=1.30, height=1.05, flare=0.10, wave=0.16, lean=0.70, size=0.98),
    dict(turns=2.30, dome=0.75, height=1.55, flare=0.34, wave=0.05, lean=0.30, size=0.92),
    dict(turns=1.45, dome=0.95, height=0.80, flare=0.42, wave=0.22, lean=-0.40, size=0.95),
)
ROUGH = {1: 1.0, 2: 0.45, 6: 0.6, 10: 0.35, 11: 0.8}            # how much an interval rubs


class RefractaLayer:
    """A ribbon of dark glass that turns: iridescent, neon at its edges; kicks run along it, the voice opens it."""

    def __init__(self, spec: dict, notes: Sequence, width: int, height: int, fps: float,
                 features_at=None, onset_loader=None, grid=None):
        from core.refracta import Refracta
        from core.video.layers import _layer_events, _music_knob
        self.sys = Refracta(width, height, supersample=int(spec.get("samples", 2)))
        self.grid = grid
        knob = lambda name, d: _music_knob(name, spec.get(name, d), notes, features_at, onset_loader, grid)     # noqa: E731
        self.low, self.high = float(spec.get("low", 48)), float(spec.get("high", 84))
        if self.high <= self.low:
            raise ValueError("refracta: high must be above low")
        self.note, self.level = knob("note", 0.5 * (self.low + self.high)), knob("level", 0.0)
        self.thick, self.strings = knob("thick", 0.3), knob("strings", 0.0)
        self.film, self.nm, self.bands = knob("film", 1.0), knob("film_thickness", 280.0), knob("film_bands", 1.0)
        self.dispersion, self.dark = knob("dispersion", 1.0), knob("dark", 2.0)

        def hits(name):
            """(times, how hard) of a trigger's hits."""
            ev = _layer_events(spec[name], notes, onset_loader, grid) if spec.get(name) else []
            return np.array([e.time for e in ev], dtype=float), np.array([min(1.0, e.velocity / 90.0) for e in ev], dtype=float)
        self.pulse, self.flash, self.glint, self.burst = hits("pulse"), hits("flash"), hits("glint"), hits("burst")
        self.harmony = _music_knob("harmony", {"struck": spec["harmony"], "within": 0.15}, notes, features_at, onset_loader, grid) if spec.get("harmony") else None
        self.key, self.hue = float(spec.get("key", 0)), float(spec.get("hue", 0.95))
        self.turn, self.phrase = float(spec.get("turn", 5)), max(1, int(spec.get("phrase", 4)))
        self.morph = float(np.clip(spec.get("morph", 1), 0.01, self.phrase))
        self.place, self.size = float(spec.get("place", 0.5)), float(spec.get("size", 1.0))
        self.flight = Flight(spec["camera"], grid) if spec.get("camera") else None
        self.aspect = height / width

    # ------------------------------------------------------------------ the song in the glass

    def color(self, note: float) -> np.ndarray:
        """A note's colour, 0..1: its place on the circle of fifths from the key."""
        h = self.hue + ((7.0 * (round(note) - self.key)) % 12.0) / 12.0
        return np.clip(np.abs((h + np.array([0.0, 2 / 3, 1 / 3])) % 1.0 * 6.0 - 3.0) - 1.0, 0.0, 1.0)

    def bars(self, t: float) -> float:
        """Bars since the song began (without a grid, a bar is two seconds)."""
        return self.grid.bar_index(t) + self.grid.phase(t) if self.grid is not None else t / 2.0

    def _notes_at(self, t: float) -> list:
        from core.video.ink import InkLayer
        return (InkLayer._notes(self.harmony(t)) if self.harmony is not None else []) or [int(self.key) + 48]

    def chord(self, t: float) -> dict:
        """The chord as light: the neon's two colours, the lamps' tint, the film's thickness and how tense it is.
        Each glides for a fifth of a second into a new chord's."""
        out = np.zeros(11)
        for ago in (0.0, 0.05, 0.10, 0.15, 0.20):
            ns = self._notes_at(t - ago)
            fifths = ((7.0 * (ns[0] - self.key)) % 12.0) / 12.0
            pcs = sorted({n % 12 for n in ns})
            rub = [ROUGH.get((b - a) % 12, 0.0) for i, a in enumerate(pcs) for b in pcs[i + 1:]]
            out += np.concatenate([self.color(ns[0]), self.color(ns[min(1, len(ns) - 1)]), self.color(ns[min(2, len(ns) - 1)]),
                                   [math.sin(2.0 * math.pi * fifths), min(1.0, sum(rub))]]) / 5.0
        return dict(root=out[:3], third=out[3:6], fifth=out[6:9], nm=55.0 * out[9], tense=out[10])

    def shape(self, t: float) -> dict:
        """The phrase's shape, winding into the next one over the last bars; the voice opens it, the bass fills it."""
        b = max(self.bars(t), 0.0)
        k, into = int(b // self.phrase), b % self.phrase
        u = float(np.clip((into - (self.phrase - self.morph)) / self.morph, 0.0, 1.0))
        u = u * u * (3.0 - 2.0 * u)
        one, two = SHAPES[k % len(SHAPES)], SHAPES[(k + 1) % len(SHAPES)]
        out = {n: one[n] + (two[n] - one[n]) * u for n in one}
        sung, low = self._smooth(self.level, t, 0.20), self._smooth(self.thick, t, 0.08)
        out["height"] += 0.42 * sung
        out["flare"] += 0.16 * sung
        out["thick"] = 0.075 + 0.13 * low
        out["size"] *= self.size
        return out

    @staticmethod
    def _smooth(knob, t: float, over: float) -> float:
        return float(np.clip(np.mean([knob(t - over * k / 5.0) for k in range(6)]), 0.0, 1.2))

    @staticmethod
    def _since(hits, t: float, within: float) -> list:
        """(seconds since, how hard, when) of the hits just past, oldest first."""
        times, hard = hits
        n = int(np.searchsorted(times, t + 1e-6))
        return [(t - times[i], float(hard[i]), float(times[i])) for i in range(int(np.searchsorted(times, t - within)), n)]

    def pulses(self, t: float) -> list:
        """The kicks' lights on the edge: (where, how bright, nanometres they move the film)."""
        out = []
        for age, hard, _ in self._since(self.pulse, t, 1.6 * RUN)[-4:]:
            fade = float(np.clip(1.6 - age / RUN, 0.0, 1.0))
            out.append((-0.95 + 1.95 * age / RUN, hard * fade, 130.0 * hard * fade))
        return out

    def bead(self, t: float) -> tuple:
        """The voice's light: where on the edge its note is, and how bright."""
        heard = [(self.note(t - 0.03 * k), max(self.level(t - 0.03 * k), 0.0)) for k in range(6)]
        w = sum(l for _, l in heard)
        note = sum(n * l for n, l in heard) / w if w > 1e-3 else self.note(t)
        along = float(np.clip((note - self.low) / (self.high - self.low), 0.0, 1.0))
        return 0.80 * (2.0 * along - 1.0), float(np.clip(self.level(t), 0.0, 1.2)), 0.13

    def glints(self, t: float) -> list:
        """The hats' sparks: the bar runs from one end of the ribbon to the other."""
        phase = lambda x: self.grid.phase(x + 0.01) if self.grid is not None else (x / 2.0) % 1.0               # noqa: E731
        return [(0.85 * (2.0 * phase(when) - 1.0), hard * math.exp(-age / 0.07)) for age, hard, when in self._since(self.glint, t, 0.4)[-6:]]

    def frame_at(self, t: float) -> np.ndarray:
        c = self.chord(t)
        neon = lambda x: tuple(0.06 + 0.94 * x)                                                                 # noqa: E731
        lamp = lambda x: tuple(0.72 + 0.28 * x)                                                                 # noqa: E731
        flash = max(((h * math.exp(-a / 0.11), min(a / 0.30, 1.0)) for a, h, _ in self._since(self.flash, t, 0.8)), default=(0.0, 0.0))
        burst = max((h * math.exp(-a / 0.55) for a, h, _ in self._since(self.burst, t, 3.0)), default=0.0)
        pull = float(np.clip(self.strings(t), 0.0, 1.2))
        bead = self.bead(t)
        return self.sys.render(
            turn=2.0 * math.pi * self.bars(t) / self.turn if self.turn else 0.0, time=t, shape=self.shape(t),
            film=float(np.clip(self.film(t), 0.0, 1.5)), film_thickness=self.nm(t) + c["nm"],
            film_bands=max(0.0, self.bands(t)) * (0.7 + 1.1 * c["tense"]), film_flow=0.35 * t,
            dispersion=max(0.0, self.dispersion(t)), dark=max(0.0, self.dark(t)), neon=0.55 + 0.35 * bead[1],
            pulses=self.pulses(t), bead=bead, bead_colour=tuple(self.color(self.note(t))), glints=self.glints(t),
            flash=flash[0], sweep=flash[1], fill=0.55 * burst, shiver=pull, ripple=pull,
            neon_a=neon(c["root"]), neon_b=neon(c["fifth"]), lamp_a=lamp(c["root"]), lamp_b=lamp(c["third"]),
            **(self.flight(t)._asdict() if self.flight else dict(to=(0.0, -(2.0 * self.place - 1.0) * self.aspect * 7.0 / 3.3, 0.0))))
