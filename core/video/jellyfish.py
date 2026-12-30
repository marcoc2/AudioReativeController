"""The ``jellyfish`` layer: a jellyfish of dark iridescent glass that swims up, stroke after stroke. GPU (core/jellyfish.py).

    layers:
      - source: jellyfish
        stroke: 1                               # bars from one squeeze of the bell to the next: it never stops
        force: {tune: stems/bass.mp3, part: level}      # how deep a stroke is
        run: {track: drums, notes: [36]}        # a ring of light goes down from the crown, and on along the tentacles
        flash: {track: drums, notes: [38]}      # a lamp sweeps over the bell, and the sun flares
        glint: {track: drums, notes: [42]}      # plankton flashes: the bar, left to right
        burst: {track: drums, notes: [49]}      # the whole animal lights up, and all the plankton
        note: {tune: stems/voice.mp3, part: note}       # a light on the tentacles: the higher the note, the nearer the bell
        level: {tune: stems/voice.mp3, part: level}     # how bright it is, and the heart
        low: 53, high: 63                       # the notes at its lowest and at its highest
        tremor: {feature: level, audio: stems/guitar.mp3, ...}      # runs through the tentacles and the film
        harmony: {score: stems/harmony}         # the chord: the film's colours, the rim and the lamps

    turn: 16            # bars it takes to turn once
    climb: 1.1          # how far the water sinks past in a stroke (half widths of the picture)
    key: 1              # the pitch class drawn in ``hue``; the others go round by fifths
    hue: 0.95
    film: 1.0           # how strong the iridescence is
    film_thickness: 280 # nanometres: which colours
    film_bands: 1.0     # how many bands cross the bell
    dispersion: 1.0     # how far the glass splits white light
    dark: 5.0           # how fast the glass swallows light
    rays: 1.0           # the sunlight from above
    length: 2.7         # the tentacles', in bells
    place: 0.62         # the bell's height in the picture, from the bottom
    size: 1.25
    samples: 2          # a pixel's rays, across and down
    camera: {from: 58, keys: [...]}      # flies round it (core/flight.py); place: then has no say
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from core.flight import Flight

from core.video.refracta import RefractaLayer

RUN = 0.95                              # seconds a ring takes from the crown to the tentacles' ends


class JellyfishLayer(RefractaLayer):
    """A jellyfish of dark iridescent glass that swims up for ever: a stroke a bar, light down its tentacles on the kick."""

    def __init__(self, spec: dict, notes: Sequence, width: int, height: int, fps: float,
                 features_at=None, onset_loader=None, grid=None):
        from core.jellyfish import Jellyfish
        from core.video.layers import _layer_events, _music_knob
        self.sys = Jellyfish(width, height, supersample=int(spec.get("samples", 2)))
        self.grid = grid
        knob = lambda name, d: _music_knob(name, spec.get(name, d), notes, features_at, onset_loader, grid)     # noqa: E731
        self.low, self.high = float(spec.get("low", 48)), float(spec.get("high", 84))
        if self.high <= self.low:
            raise ValueError("jellyfish: high must be above low")
        self.stroke = float(spec.get("stroke", 1))
        if self.stroke <= 0:
            raise ValueError("jellyfish: stroke is bars from one squeeze to the next, above 0")
        self.note, self.level = knob("note", 0.5 * (self.low + self.high)), knob("level", 0.0)
        self.force, self.tremor, self.rays = knob("force", 0.7), knob("tremor", 0.0), knob("rays", 1.0)
        self.film, self.nm, self.bands = knob("film", 1.0), knob("film_thickness", 280.0), knob("film_bands", 1.0)
        self.dispersion, self.dark = knob("dispersion", 1.0), knob("dark", 5.0)

        def hits(name):
            """(times, how hard) of a trigger's hits."""
            ev = _layer_events(spec[name], notes, onset_loader, grid) if spec.get(name) else []
            return np.array([e.time for e in ev], dtype=float), np.array([min(1.0, e.velocity / 90.0) for e in ev], dtype=float)
        self.run, self.flash, self.glint, self.burst = hits("run"), hits("flash"), hits("glint"), hits("burst")
        self.harmony = _music_knob("harmony", {"struck": spec["harmony"], "within": 0.15}, notes, features_at, onset_loader, grid) if spec.get("harmony") else None
        self.key, self.hue = float(spec.get("key", 0)), float(spec.get("hue", 0.95))
        self.turn, self.climb = float(spec.get("turn", 16)), float(spec.get("climb", 1.1))
        self.length, self.place, self.size = float(spec.get("length", 2.7)), float(spec.get("place", 0.62)), float(spec.get("size", 1.25))
        self.flight = Flight(spec["camera"], grid) if spec.get("camera") else None

    # ------------------------------------------------------------------ the song in the water

    def strokes(self, t: float) -> float:
        """How many strokes into the swim: one begins on the bar."""
        return self.bars(t) / self.stroke

    def risen(self, t: float) -> float:
        """How far the camera has climbed: evenly, but for a little of each stroke's surge."""
        from core.jellyfish import surge
        b = self.strokes(t)
        return self.climb * (b + 0.07 * float(surge(b)))

    def runs(self, t: float) -> list:
        """The kicks' rings: (where: 0 the crown, 1 the rim, then the tentacles; how bright; nanometres they move the film)."""
        out = []
        for age, hard, _ in self._since(self.run, t, 1.15 * RUN)[-4:]:
            fade = float(np.clip((1.15 - age / RUN) / 0.4, 0.0, 1.0))
            out.append((0.12 + 2.8 * age / RUN, hard * fade, 130.0 * hard * fade))
        return out

    def band(self, t: float) -> tuple:
        """The voice's light on the tentacles: the higher the note, the nearer the bell."""
        heard = [(self.note(t - 0.03 * k), max(self.level(t - 0.03 * k), 0.0)) for k in range(6)]
        w = sum(l for _, l in heard)
        note = sum(n * l for n, l in heard) / w if w > 1e-3 else self.note(t)
        along = float(np.clip((note - self.low) / (self.high - self.low), 0.0, 1.0))
        return 2.25 - 1.05 * along, float(np.clip(self.level(t), 0.0, 1.2)), 0.20

    def glints(self, t: float) -> list:
        """The hats' plankton: the bar crosses the picture, each at a height of its own."""
        phase = lambda x: self.grid.phase(x + 0.01) if self.grid is not None else (x / 2.0) % 1.0               # noqa: E731
        times = self.glint[0]
        out = []
        for age, hard, when in self._since(self.glint, t, 0.6)[-6:]:
            i = int(np.searchsorted(times, when))
            out.append((0.88 * (2.0 * phase(when) - 1.0), -0.40 + 1.55 * ((0.618034 * i) % 1.0) - 0.25 * age, hard * math.exp(-age / 0.10)))
        return out

    def frame_at(self, t: float) -> np.ndarray:
        c = self.chord(t)
        neon = lambda x: tuple(0.05 + 0.95 * x)                                                                 # noqa: E731
        lamp = lambda x: tuple(0.72 + 0.28 * x)                                                                 # noqa: E731
        flash = max(((h * math.exp(-a / 0.13), min(a / 0.30, 1.0)) for a, h, _ in self._since(self.flash, t, 0.9)), default=(0.0, 0.0))
        burst = max((h * math.exp(-a / 0.60) for a, h, _ in self._since(self.burst, t, 3.2)), default=0.0)
        band = self.band(t)
        return self.sys.render(
            b=self.strokes(t), force=0.62 + 0.48 * self._smooth(self.force, t, 0.45), climb=self.risen(t), time=t,
            turn=2.0 * math.pi * self.bars(t) / self.turn if self.turn else 0.0,
            lean=0.20 * math.sin(0.31 * t + 0.6), tip=0.08 + 0.10 * math.sin(0.23 * t),
            length=self.length, size=self.size, place=self.place,
            film=float(np.clip(self.film(t), 0.0, 1.5)), film_thickness=self.nm(t) + c["nm"],
            film_bands=max(0.0, self.bands(t)) * (0.8 + 1.0 * c["tense"]), film_flow=0.45 * t,
            dispersion=max(0.0, self.dispersion(t)), dark=max(0.0, self.dark(t)), rays=max(0.0, self.rays(t)),
            neon=0.65 + 0.35 * band[1], heart=0.15 + 0.85 * band[1], runs=self.runs(t), band=band, band_colour=tuple(self.color(self.note(t))),
            glints=self.glints(t), flash=flash[0], sweep=flash[1], fill=0.50 * burst, ripple=float(np.clip(self.tremor(t), 0.0, 1.2)),
            neon_a=neon(c["root"]), neon_b=neon(c["fifth"]), lamp_a=lamp(c["root"]), lamp_b=lamp(c["third"]),
            **(self.flight(t)._asdict() if self.flight else {}))
