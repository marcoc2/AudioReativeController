"""Whatever moves, made of liquid chrome, of fire or of dots: an FX over any picture below it.

The motion of the picture (OpenCV's DIS optical flow, on a small copy) stirs a fluid of metal
(``core/liquid``, GPU). The figures are cast in grooved chrome; what they do drags the metal along, in
waves and long bright threads that go on flowing when they have stopped.

    - source: liquid
      material: chrome              # chrome | fire | dots (below)
      push: 1.6                     # how much faster than the picture the metal goes (a knob)
      thick: 0.3                    # 0 runs like water .. 1 like honey (a knob: the bass, say)
      whirl: 1.0                    # how curly the flow is (a knob)
      trail: 0.8                    # seconds the torn-off metal lasts
      burst: {track: drums, notes: [36]}    # the metal is thrown outwards from the figure (the kick)
      splash: {track: drums, notes: [38]}   # ... and torn every way at once (the snare)
      harmony: {score: input/song/harmony}  # the chord's root colours the metal
      key: 0                        # the tonic, 0..11 (C = 0): it has the metal's own colour
      hue: 0.0                      # the tonic's colour, 0..1 round the wheel; a fifth up is a twelfth further
      span: 1.0                     # how far round the wheel the chords take the colour, 0..1
      own: 0.0                      # 0..1: the picture's own colours come through the metal (a knob: the voice, say)
      shine: 1.0                    # the white glint of the grooves (a knob: the hi-hat, say)
      grooves: 70                   # grooves across the frame's short side
      relief: 1.0                   # how much the picture's own light and shade is carved in it
      burn: 1.0                     # fire: how fiercely they burn, 0..2 (a knob: the bass, say)
      rise: 1.0                     # fire: how fast the flames go up (a knob)
      flare: {track: drums, notes: [36]}    # fire: everything flares up (the kick)
      sparks: {track: drums, notes: [38]}   # fire: a shower of sparks from the figures (the snare)
      dots: 400000                  # dots: how many
      size: 1.0                     # dots: how big (a knob)
      loose: 0.2                    # dots: 0 they keep to the figure .. 1 they go with the flow (a knob)
      twinkle: 0.0                  # dots: some of them flash white (a knob: the hi-hat, say)

With ``material: fire`` the figures are embers and burn: a gesture feeds the flames, which rise, lick and go
out. ``trail`` is then how tall they are, ``shine`` the glow round it all, ``relief`` how brightly the picture's
edges glow in the embers, ``own`` how much of its own colours the fire lights; ``hue`` is the flames' colour,
and their heart is lighter. ``span`` is how far the chords take it: 0.09 (the fire's own) goes from red, the
tonic, to gold, the chord furthest from it on the circle of fifths; 1 (the chrome's own), all round the wheel.

With ``material: dots`` the figures are a cloud of dots, more of them where the picture is light. Gestures and
hits blow them off, and springs bring them back; at a cut the dots of one figure fly over and make the next.
The chord colours the middle tones, a hue further on the light ones and one before the shade.

What is black below stays black: put it over figures on black, in a lane of their own (``fx:`` of the layer
that brings them), or give it a ``mask:``. A cut is no gesture: the metal does not jump with it, the old
figure melts while the new one is poured. ``mix:`` is its dry/wet, as in any FX.
"""
from __future__ import annotations

import colorsys
from typing import Optional, Sequence

import cv2
import numpy as np

SMALL = 180                       # the short side of the copy the motion is measured on
FASTEST = 6.0                     # short sides a second: more than this is a mistake of the flow
MATERIALS = ("chrome", "fire", "dots")
CUT = 0.55                        # how much of the picture the motion leaves unexplained at a cut


def _light(hue: float) -> float:
    r, g, b = colorsys.hsv_to_rgb(hue % 1.0, 1.0, 1.0)
    return 0.30 * r + 0.59 * g + 0.11 * b


class LiquidLayer:
    """Whatever moves, turned into liquid chrome (a gesture drags it into waves and threads), set on fire or made of dots."""

    def __init__(self, spec: dict, notes: Sequence, width: int, height: int, fps: float,
                 features_at=None, onset_loader=None, grid=None, cuts=None):
        from core.liquid import LiquidSystem
        from core.video.layers import _layer_hits, _music_knob
        self.material = str(spec.get("material", "chrome"))
        if self.material not in MATERIALS:
            raise ValueError(f"liquid: material {self.material!r} (use {', '.join(MATERIALS)})")
        fire = self.material == "fire"
        short = min(width, height)
        self.small = (max(16, round(width / short * SMALL)), max(16, round(height / short * SMALL)))
        self.sys = LiquidSystem(width, height, motion=self.small)
        self.Ax, self.Ay = self.sys.A
        self.fps = float(fps)
        knob = lambda name, d: _music_knob(name, spec.get(name, d), notes, features_at, onset_loader, grid)              # noqa: E731
        self.push, self.thick, self.whirl = knob("push", 1.0 if fire else 1.6), knob("thick", 0.1 if fire else 0.3), knob("whirl", 1.0)
        self.size, self.loose, self.twinkle = knob("size", 1.0), knob("loose", 0.2), knob("twinkle", 0.0)
        self.count = int(min(2_000_000, max(512, float(spec.get("dots", 400000)))))
        self.burn, self.rise = knob("burn", 1.0), knob("rise", 1.0)
        self.own, self.shine, self.relief = knob("own", 0.0), knob("shine", 1.0), knob("relief", 1.0)
        self.trail = max(0.05, float(spec.get("trail", 0.8)))
        self.grooves = float(spec.get("grooves", 70))
        hits = lambda k: np.array(sorted(_layer_hits(spec[k], notes, onset_loader, grid)), dtype=float) if spec.get(k) else np.zeros(0)  # noqa: E731
        self.burst, self.splash, self.flare, self.sparks = hits("burst"), hits("splash"), hits("flare"), hits("sparks")
        self.harmony = _music_knob("harmony", {"struck": spec["harmony"]}, notes, features_at, onset_loader, grid) if spec.get("harmony") else None
        self.key, self.hue = float(spec.get("key", 0)), float(spec.get("hue", 0.0))
        self.span = float(spec.get("span", 0.09 if fire else 1.0))
        self._dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        self._dis.setFinestScale(0)
        yy, xx = np.mgrid[0:self.small[1], 0:self.small[0]].astype(np.float32)
        self._xx, self._yy = xx, yy
        self._forget()

    def _forget(self) -> None:
        self._t: Optional[float] = None                 # the metal's own clock
        self._seen: Optional[np.ndarray] = None         # the last picture that was new (grey, small), and when
        self._seen_t = 0.0
        self._motion = np.zeros((self.small[1], self.small[0], 3), np.float32)
        self._hue: Optional[float] = None
        self._cut_t = -9.0
        self._there: Optional[np.ndarray] = None        # where the figures are, on the small copy
        self._lit = -1                                  # the last hit whose sparks are out
        self._air = np.zeros((0, 8), np.float32)        # the sparks: x, y up, going x, y, age, life, size, seed
        self.middle = (0.5 * self.Ax, 0.5 * self.Ay, 0.3)
        self.box = (0.0, 0.0, self.Ax, self.Ay)

    # ------------------------------------------------------------------ the picture's motion

    def _look(self, frame: np.ndarray, t: float) -> None:
        """How the picture moved since the last one: ``_motion`` (x, y up, short sides a second; how sure)."""
        grey = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY), self.small, interpolation=cv2.INTER_AREA)
        there = (cv2.GaussianBlur(grey, (0, 0), 1.5) > 6).astype(np.float32)
        self._there = there
        if there.sum() > 20:                            # the figure's middle and size: where a burst comes from
            n, x, y = there.sum(), (there * self._xx).sum(), (there * self._yy).sum()
            ys, xs = np.nonzero(there)
            self.box = (xs.min() / SMALL, self.Ay - (ys.max() + 1) / SMALL, (xs.max() + 1) / SMALL, self.Ay - ys.min() / SMALL)
            self.middle = (x / n / SMALL, self.Ay - y / n / SMALL, float(np.sqrt(n) / SMALL * 0.5))
        if self._seen is None:
            self._seen, self._seen_t = grey, t
            return
        change = cv2.absdiff(grey, self._seen)
        if change.max() < 3 and t - self._seen_t < 0.09:        # the same picture shown again (a clip slower than the video)
            return
        f = self._dis.calc(self._seen, grey, None)
        came = cv2.remap(self._seen, self._xx - f[..., 0], self._yy - f[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        seen = np.maximum(grey, self._seen).astype(np.float32)
        left = float(cv2.absdiff(came, grey).astype(np.float32).sum() / max(seen.sum(), 1.0))
        gap = max(t - self._seen_t, 1e-3)
        self._seen, self._seen_t = grey, t
        if left > CUT:                                  # a cut: nothing moved there, it is another picture
            self._cut_t = t
            self._motion = np.zeros_like(self._motion)
            return
        v = f * np.float32(1.0 / SMALL / gap)
        speed = np.linalg.norm(v, axis=2)
        v *= (np.minimum(speed, FASTEST) / np.maximum(speed, 1e-6))[..., None]
        near = cv2.dilate(there, np.ones((5, 5), np.uint8))
        sure = np.clip(speed / 0.10, 0.0, 1.0) * near
        m = np.dstack([v[..., 0], -v[..., 1], sure]).astype(np.float32)
        self._motion = cv2.GaussianBlur(m, (0, 0), 1.6)

    # ------------------------------------------------------------------ the song into the metal

    def _glide(self, t: float) -> None:
        """The metal's hue, on its way to the chord's root."""
        hue = self.hue
        if self.harmony is not None:
            v = int(self.harmony(t) + 0.5)
            if v % 128:
                fifth = ((7.0 * (v % 128 - self.key)) % 12.0) / 12.0
                hue = self.hue + (fifth if self.span >= 1.0 else self.span * 2.0 * min(fifth, 1.0 - fifth))
        if self._hue is None:
            self._hue = hue
        self._hue += ((hue - self._hue + 0.5) % 1.0 - 0.5) * 0.10

    def color(self):
        """The metal's colour and its shade's."""
        return colorsys.hsv_to_rgb(self._hue % 1.0, 0.93, 0.95), colorsys.hsv_to_rgb((self._hue - 0.07) % 1.0, 0.85, 0.17)

    def flame(self):
        """The flames' colour, their heart's (towards the lighter colours) and their tips'."""
        h = self._hue % 1.0
        up = 0.115 if _light(h + 0.115) > _light(h - 0.115) else -0.115
        if h < 0.15:                                    # a fire's heart is yellow at most, never green
            up = min(up, 0.15 - h)
        return colorsys.hsv_to_rgb(h, 0.96, 1.0), colorsys.hsv_to_rgb((h + up) % 1.0, 0.82, 1.0), colorsys.hsv_to_rgb((h - 0.4 * up) % 1.0, 1.0, 0.34)

    def cloud(self):
        """The dots' colours: the middle tones', the light's and the shade's."""
        h = self._hue % 1.0
        return (colorsys.hsv_to_rgb(h, 0.80, 1.0), colorsys.hsv_to_rgb((h - 0.36) % 1.0, 0.38, 1.0), colorsys.hsv_to_rgb((h - 0.10) % 1.0, 0.92, 0.55))

    def _fly(self, t: float) -> None:
        """The sparks: a shower at each hit, from anywhere on the figures; they are blown about, fall and go out."""
        from core.ink import STEP
        a = self._air
        if len(a):
            sway = np.sin(a[:, 4] * 9.0 + a[:, 7] * 40.0) * 1.6
            a[:, 2] += STEP * (sway - 1.2 * a[:, 2])
            a[:, 3] += STEP * (0.35 - 1.5 * a[:, 3])
            a[:, :2] += STEP * a[:, 2:4]
            a[:, 4] += STEP
            self._air = a = a[a[:, 4] < a[:, 5]]
        i = int(np.searchsorted(self.sparks, t + 1e-6, side="right")) - 1
        if i <= self._lit or i < 0 or t - self.sparks[i] > 0.05:
            return
        self._lit = i
        ys, xs = np.nonzero(self._there) if self._there is not None else ((), ())
        if not len(xs):
            return
        rng = np.random.default_rng(1000 + i)
        n = 260
        k = rng.integers(0, len(xs), n)
        way, speed = rng.uniform(0.12, 0.88, n) * np.pi, rng.gamma(3.0, 0.42, n)
        new = np.stack([xs[k] / SMALL, self.Ay - ys[k] / SMALL, np.cos(way) * speed, np.sin(way) * speed, np.zeros(n),
                        rng.uniform(0.25, 1.1, n), rng.uniform(0.010, 0.026, n), rng.random(n)], 1).astype(np.float32)
        self._air = np.concatenate([a, new])[-1000:]

    def _step(self, t: float) -> None:
        from core.ink import STEP
        age = lambda times: (t - times[i], i) if (i := int(np.searchsorted(times, t + 1e-6, side="right")) - 1) >= 0 else (9.0, 0)      # noqa: E731
        self._glide(t)
        thick = float(np.clip(self.thick(t), 0.0, 1.0))
        x, y, size = self.middle
        bursts = []
        a, _ = age(self.burst)
        if a < 0.10:
            bursts.append((x, y, 0.9 * size + 0.1, 0.55 * (1.0 - a / 0.10)))
        a, i = age(self.splash)
        splash = (0.85 * (1.0 - a / 0.08), float(i % 97), 1.0) if a < 0.08 else (0.0, 0.0, 0.0)
        melting = t - self._cut_t < 0.5
        if self.material == "dots":
            a = min(age(self.burst)[0], age(self.splash)[0], t - self._cut_t)
            let_go = 0.62 * float(np.exp(-max(a, 0.0) / 0.11))             # a hit loosens the springs, and they take hold again
            self.sys.swarm(self.count, t, self.box, loose=min(1.0, float(np.clip(self.loose(t), 0.0, 1.0)) + let_go), push=float(np.clip(self.push(t), 0.0, 6.0)),
                           grip=0.35, whirl=8.0 * float(np.clip(self.whirl(t), 0.0, 3.0)), still=1.0 + 7.0 * thick * thick,
                           bursts=[(*b[:3], 1.9 * b[3]) for b in bursts], splash=(1.25 * splash[0], *splash[1:]))
            return
        if self.material == "fire":
            self._fly(t)
            a, _ = age(self.flare)
            rise = float(np.clip(self.rise(t), 0.0, 3.0))
            self.sys.step(push=float(np.clip(self.push(t), 0.0, 6.0)), grip=0.25, whirl=11.0 * float(np.clip(self.whirl(t), 0.0, 3.0)),
                          still=1.3 + 7.0 * thick * thick, fade=0.35 / self.trail, heal=2.2, bursts=bursts, splash=splash, lift=5.5 * rise,
                          fire=(float(np.clip(self.burn(t), 0.0, 2.0)), 0.85 * float(np.exp(-a / 0.10)) if a < 0.6 else 0.0,
                                (2.6 if melting else 1.05) / self.trail, t))
            return
        self.sys.step(push=float(np.clip(self.push(t), 0.0, 6.0)), grip=0.45, whirl=6.0 * float(np.clip(self.whirl(t), 0.0, 3.0)),
                      still=0.4 + 7.0 * thick * thick, fade=(3.0 if melting else 1.0) / self.trail, heal=1.1,
                      rate=0.10 if melting else 0.42, bursts=bursts, splash=splash)

    def observe(self, frame: np.ndarray, t: float) -> None:
        """Hidden (outside its bars): it starts afresh when it shows."""
        self._forget()

    def process(self, frame: np.ndarray, t: float) -> np.ndarray:
        from core.ink import STEP
        if self._t is None or t < self._t - 1e-6 or t - self._t > 1.0:
            self._forget()
            self.sys.clear()
            self._look(frame, t)
            self.sys.see(frame, self._motion)
            self._t = t - STEP
            self._glide(t)
            if self.material == "chrome":
                self.sys.step(rate=1.0)                 # the figure is there from the first picture
            elif self.material == "dots":
                self.sys.swarm(self.count, t - STEP, self.box, fresh=True)
            else:
                self._lit = int(np.searchsorted(self.sparks, t - 0.05, side="right")) - 1
                for i in range(40):                     # it has been burning for a while
                    self._step(t - (40 - i) * STEP)
        else:
            self._look(frame, t)
            self.sys.see(frame, self._motion)
        for _ in range(int(np.floor((t - self._t) / STEP + 1e-3))):
            self._t += STEP
            self._step(self._t)
        if self.material == "fire":
            a = self._air
            left = np.clip(1.0 - a[:, 4] / a[:, 5], 0.0, 1.0)
            rows = np.stack([a[:, 0], a[:, 1], a[:, 2], a[:, 3], 1.5 * left ** 0.7 * (0.75 + 0.25 * np.sin(a[:, 4] * 60.0 + a[:, 7] * 50.0)), a[:, 6]], 1)
            return self.sys.flames(*self.flame(), own=float(np.clip(self.own(t), 0.0, 1.0)), shine=float(np.clip(self.shine(t), 0.0, 3.0)),
                                   relief=float(np.clip(self.relief(t), 0.0, 3.0)), burn=float(np.clip(self.burn(t), 0.0, 2.0)), sparks=rows)
        if self.material == "dots":
            return self.sys.cloud(*self.cloud(), now=self._t, own=float(np.clip(self.own(t), 0.0, 1.0)), size=float(np.clip(self.size(t), 0.1, 6.0)),
                                  shine=float(np.clip(self.shine(t), 0.0, 3.0)), twinkle=float(np.clip(self.twinkle(t), 0.0, 2.0)), relief=float(np.clip(self.relief(t), 0.0, 3.0)))
        body, deep = self.color()
        return self.sys.render(body, deep, own=float(np.clip(self.own(t), 0.0, 1.0)), grooves=self.grooves,
                               relief=float(np.clip(self.relief(t), 0.0, 3.0)), shine=float(np.clip(self.shine(t), 0.0, 2.0)))
