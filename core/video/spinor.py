"""The ``spinor`` layer: a white core that turns for ever, held by six cables of dark iridescent glass that never tangle,
though it takes two turns, not one, for them to be as they were. GPU (core/spinor.py).

    layers:
      - source: spinor
        round: 4                                # bars to the two turns after which everything is as it began
        cables:                                 # what each cable plays: up, down, near right, far left, far right, near left
          - {tune: stems/voice.mp3, part: level}        # its light leaves the core ring after ring
          - {tune: stems/bass.mp3, part: level}
          - {hits: {track: drums, notes: [36, 38]}, envelope: 0.1}
        parts: [note, root, white]              # their colours: note (the one sung), root, third, fifth or white
        pace: 16                                # rings the light passes in a bar: 16, and a ring is a sixteenth note
        wave: {track: drums, notes: [36]}       # the rings swell, from the core out
        flash: {track: drums, notes: [38]}      # the core flares and lights all the glass
        glint: {track: drums, notes: [42]}      # a spark on a ring's edge: the bar, left to right
        burst: {track: drums, notes: [49]}      # the iridescence opens, every ring alight
        note: {tune: stems/voice.mp3, part: note}
        level: {tune: stems/voice.mp3, part: level}     # how bright the core is
        harmony: {score: stems/harmony}         # the chord: the glass's colours

    key: 1              # the pitch class drawn in ``hue``; the others go round by fifths
    hue: 0.95
    film: 1.0           # how strong the iridescence is
    film_thickness: 330 # nanometres: which colours
    film_bands: 1.0     # how many bands cross the rings
    dispersion: 1.0     # how far the glass splits white light
    dark: 22.0          # how fast the glass swallows light
    reach: 1.65         # how far out the cables are wound (half widths of the picture)
    edge: 1.0           # how far the lens blurs the top and the bottom
    place: 0.5          # the core's height in the picture, from the bottom
    floor: 0.0          # no sparks below this height (where something covers the picture)
    samples: 2          # a pixel's rays, across and down
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from core.flight import Flight

from core.video.refracta import RefractaLayer

RUN = 0.60                              # seconds a kick's swelling takes to where the cables are still
SEEN = 20                               # rings on a cable that can be in the picture
TICKS = 120                             # moments a second at which what is played is looked at
PARTS = ("note", "root", "third", "fifth", "white")


class SpinorLayer(RefractaLayer):
    """A white core turning for ever in six cables of iridescent glass: each plays an instrument, its light goes out ring by ring."""

    def __init__(self, spec: dict, notes: Sequence, width: int, height: int, fps: float,
                 features_at=None, onset_loader=None, grid=None):
        from core.spinor import CABLES, Spinor
        from core.video.layers import _layer_events, _music_knob
        knob = lambda name, d: _music_knob(name, spec.get(name, d), notes, features_at, onset_loader, grid)     # noqa: E731
        self.grid, self.aspect = grid, height / width
        self.round, self.pace = float(spec.get("round", 4)), float(spec.get("pace", 16))
        if self.round <= 0 or self.pace <= 0:
            raise ValueError("spinor: round (bars) and pace (rings a bar) must be above 0")
        played = list(spec.get("cables") or [])
        self.parts = [str(p) for p in spec.get("parts") or []] or ["root", "root", "third", "fifth", "third", "fifth"]
        if len(played) > CABLES or len(self.parts) > CABLES:
            raise ValueError(f"spinor: it has {CABLES} cables")
        if set(self.parts) - set(PARTS):
            raise ValueError(f"spinor: a cable's part is one of {', '.join(PARTS)}")
        self.parts += ["root"] * (CABLES - len(self.parts))
        self.cables = [_music_knob(f"cables {i + 1}", k, notes, features_at, onset_loader, grid) for i, k in enumerate(played)]
        self.sys = Spinor(width, height, supersample=int(spec.get("samples", 2)))
        self.note, self.level = knob("note", 60.0), knob("level", 0.0)
        self.film, self.nm, self.bands = knob("film", 1.0), knob("film_thickness", 330.0), knob("film_bands", 1.0)
        self.dispersion, self.dark = knob("dispersion", 1.0), knob("dark", 22.0)

        def hits(name):
            """(times, how hard) of a trigger's hits."""
            ev = _layer_events(spec[name], notes, onset_loader, grid) if spec.get(name) else []
            return np.array([e.time for e in ev], dtype=float), np.array([min(1.0, e.velocity / 90.0) for e in ev], dtype=float)
        self.wave, self.flash, self.glint, self.burst = hits("wave"), hits("flash"), hits("glint"), hits("burst")
        self.harmony = _music_knob("harmony", {"struck": spec["harmony"], "within": 0.15}, notes, features_at, onset_loader, grid) if spec.get("harmony") else None
        self.key, self.hue = float(spec.get("key", 0)), float(spec.get("hue", 0.95))
        self.reach, self.edge = float(spec.get("reach", 1.65)), float(spec.get("edge", 1.0))
        self.place, self.floor = float(spec.get("place", 0.5)), float(spec.get("floor", 0.0))
        self.flight = Flight(spec["camera"], grid) if spec.get("camera") else None      # flies round it (core/flight.py); place: then has no say
        self._kept: dict = {}
        self._edges: dict = {}                                              # a hat's time -> the point of glass it lights

    # ------------------------------------------------------------------ the song in the cables

    def turned(self, t: float) -> float:
        """Turns of the core so far: evenly, two to a round."""
        return 2.0 * self.bars(t) / self.round

    def step(self, t: float) -> float:
        """Seconds the light takes from a ring to the next."""
        return 1.0 / (max(self.bars(t + 0.5) - self.bars(t - 0.5), 1e-3) * self.pace)

    def play(self, t: float) -> np.ndarray:
        """The light in every ring: what its cable played as long ago as the ring is far, in the colour it had then."""
        from core.spinor import CABLES, RINGS
        out, step = np.zeros((CABLES, RINGS, 3)), self.step(t)
        if self.cables:
            for k in range(1, SEEN):                                        # the ring at 0 is inside the core
                out[:, k] = self._played(round((t - (k - 1) * step) * TICKS)) * (1.0 - 0.45 * k / SEEN)
        return out

    def _played(self, tick: int) -> np.ndarray:
        """The light the six cables were given at a moment. Kept, for it is asked again as it passes each ring."""
        if tick not in self._kept:
            from core.spinor import CABLES
            t, out = tick / TICKS, np.zeros((CABLES, 3))
            chord = self.chord(t) if set(self.parts) & {"root", "third", "fifth"} else {}
            for c, knob in enumerate(self.cables):
                loud = float(np.clip(knob(t), 0.0, 1.2))
                part = self.parts[c]
                colour = np.ones(3) if part == "white" else self.color(self.note(t)) if part == "note" else chord[part]
                out[c] = loud * loud * (0.03 + 0.97 * colour)
            if len(self._kept) > 4000:
                self._kept.clear()
            self._kept[tick] = out
        return self._kept[tick]

    def waves(self, t: float) -> list:
        """The kicks' swellings: (how far along the cables, how strong)."""
        out = []
        for age, hard, _ in self._since(self.wave, t, 1.5 * RUN)[-4:]:
            out.append((0.30 + 2.9 * age / RUN, hard * float(np.clip((1.5 - age / RUN) / 0.7, 0.0, 1.0))))
        return out

    def glints(self, t: float, points: np.ndarray) -> list:
        """The hats' sparks: each on the edge of a ring, and it goes with that ring."""
        return [(points[self._edge(when)], hard * math.exp(-age / 0.09)) for age, hard, when in self._since(self.glint, t, 0.5)[-6:]]

    def _camera(self, t: float) -> dict:
        return dict(self.flight(t)._asdict(), place=0.5) if self.flight else dict(place=self.place)

    def _edge(self, when: float) -> tuple:
        """The point of the mesh a hat lights: on a ring's rounded end, in sight, across the picture where the bar is."""
        if when not in self._edges:
            from core.spinor import CABLES, ROUND, cables
            points, normals = (a[:, :CABLES * ROUND] for a in cables(self.turned(when), self.reach))
            seen = {k: v for k, v in self._camera(when).items() if k != "place"}
            eye = np.asarray(seen.get("eye", (0.0, 3.2, 5.7)))
            x, y = self.sys.project(points, **seen)
            deep = np.linalg.norm(points - eye, axis=-1)
            tall = 0.5 + 0.5 * y / self.aspect + (self._camera(when)["place"] - 0.5)         # how high in the picture
            cell = lambda q: np.clip(((q + 1.2) / 0.04).astype(int), 0, 199)                                    # noqa: E731
            i, j = cell(x), cell(y * 0.5)
            front = np.full((200, 200), 1e9)
            np.minimum.at(front, (i.ravel(), j.ravel()), deep.ravel())
            to_eye = (eye - points) / deep[..., None]
            row = np.arange(len(points))[:, None] % 16
            ok = np.isin(row, (6, 7, 12, 13)) & (deep < front[i, j] + 0.10) & ((normals * to_eye).sum(-1) > 0.35)
            ok &= (np.abs(x) < 0.95) & (tall > self.floor + 0.02) & (tall < 0.93) & (np.hypot(x, y) > 0.38)      # not lost in the core's own light
            n = int(np.searchsorted(self.glint[0], when))
            phase = self.grid.phase(when + 0.01) if self.grid is not None else (when / 2.0) % 1.0
            far = np.abs(x - 0.90 * (2.0 * phase - 1.0)) + 0.35 * np.abs(tall - self.floor - (0.93 - self.floor) * ((0.618034 * n) % 1.0))
            self._edges[when] = np.unravel_index(int(np.argmin(np.where(ok, far, 1e9))), far.shape)
        return self._edges[when]

    def frame_at(self, t: float) -> np.ndarray:
        from core.spinor import cables
        c = self.chord(t)
        lamp = lambda x: tuple(0.22 + 0.78 * x)                                                                 # noqa: E731
        flash = max((h * math.exp(-a / 0.12) for a, h, _ in self._since(self.flash, t, 0.9)), default=0.0)
        burst = max((h * math.exp(-a / 0.60) for a, h, _ in self._since(self.burst, t, 3.2)), default=0.0)
        sung, waves, turn = self._smooth(self.level, t, 0.12), self.waves(t), self.turned(t)
        points = cables(turn, self.reach, waves=waves)[0] if self._since(self.glint, t, 0.5) else None
        bright = 1.0 + 1.6 * burst
        return self.sys.render(
            turn=turn, reach=self.reach, **self._camera(t), edge=self.edge, waves=waves, play=self.play(t),
            glints=self.glints(t, points) if points is not None else (),
            core=4.0 + 4.0 * sung + 24.0 * flash, core_size=0.92 + 0.12 * sung + 0.26 * flash, fill=burst, bloom=0.06 + 0.06 * flash,
            film=float(np.clip(self.film(t), 0.0, 1.5)), film_thickness=self.nm(t) + c["nm"],
            film_bands=max(0.0, self.bands(t)) * (0.8 + 0.8 * c["tense"] + 1.4 * burst), film_flow=0.40 * t,
            dispersion=max(0.0, self.dispersion(t)), dark=max(0.0, self.dark(t)),
            lamp_a=tuple(bright * v for v in lamp(c["root"])), lamp_b=tuple(bright * v for v in lamp(c["third"])), spark=lamp(c["fifth"]))
