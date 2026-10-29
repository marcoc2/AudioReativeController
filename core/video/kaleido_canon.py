"""A kaleidoscope in canon: every generation of its branches is the picture a note later.

A fractal kaleidoscope (after @uon.visuals' realtime one with a delay per branch): the
picture sits in a disc in the middle; round it, ``branches`` mirrored copies, smaller and
turned; round each of those, as many again, and so on. Each generation shows the picture
as it was a ``step`` earlier than the one inside it, so the outer branches echo what the
middle did a beat ago, as the voices of a canon enter one after another:

    - source: kaleido_canon
      step: 1/8                   # the delay from one generation to the next: seconds or a
                                  # note value on the song's grid (default: an eighth)
      delays: [0, 1/8, 1/4, 1/2]  # or each generation's own delay (the middle first); it
                                  # sets how many generations there are
      levels: 4                   # generations round the middle (1..6), without delays:
      branches: 6                 # copies round each disc (2..12, rounded): a knob too, e.g.
                                  # {chord: {score: ...}, part: size} (3 on a triad, 4 on a seventh)
      scale: 0.45                 # a branch's size against its parent (0.2..0.6, a knob)
      twist: 0.0                  # radians each generation turns against its parent (a knob,
                                  # e.g. {bar: {step: 0.26}}: the figure turns a step a bar)
      spin: 0.0                   # radians the whole figure turns (a knob, e.g. {rate: 0.2})
      zoom: 0.38                  # the middle disc's radius, a share of the frame's short side
      gap: 0.08                   # room between a disc and its branches (a share of the disc)
      amount: 1.0                 # 0 the plain picture .. 1 the canon (a knob)

The middle disc shows the central circle of the picture (its short side across); the
branches are the same circle, mirrored by the folds. What no generation covers is black.
The frames are kept in a ring as long as the longest delay (on the GPU when the stack is
there, as textures); until it has filled, a generation shows the oldest frame it has.
Numpy is the reference; the GPU matches it within a level or two, but for a few pixels on
the folds where a hair's difference of angle lands in the other mirror.
"""
from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np

MAX_LEVELS = 6

_FS = """
#version 330
out vec4 f_color;
uniform sampler2D u_now, u_g0, u_g1, u_g2, u_g3, u_g4, u_g5, u_g6;
uniform int u_levels, u_branches;
uniform float u_unit, u_src_unit, u_scale, u_twist, u_spin, u_reach, u_amount;
const float TAU = 6.28318530718;

int fold(int i, int n){            // OpenCV's BORDER_REFLECT: ..cba|abc..xyz|zyx..
    int m = i - 2 * n * int(floor(float(i) / float(2 * n)));
    return m < n ? m : 2 * n - 1 - m;
}

vec3 texel(sampler2D s, int x, int y, ivec2 n){
    return floor(texelFetch(s, ivec2(fold(x, n.x), fold(y, n.y)), 0).rgb * 255.0 + 0.5);
}

vec3 bilinear(sampler2D s, vec2 u, ivec2 n){
    vec2 f0 = floor(u);
    vec2 f = u - f0;
    int x0 = int(f0.x), y0 = int(f0.y);
    vec3 a = texel(s, x0, y0, n) * (1.0 - f.x) + texel(s, x0 + 1, y0, n) * f.x;
    vec3 b = texel(s, x0, y0 + 1, n) * (1.0 - f.x) + texel(s, x0 + 1, y0 + 1, n) * f.x;
    return a * (1.0 - f.y) + b * f.y;
}

void main(){
    ivec2 n = textureSize(u_now, 0);
    vec2 pix = gl_FragCoord.xy - 0.5;
    vec2 c = 0.5 * vec2(n);
    vec2 p = (pix - c) / u_unit;
    float cs = cos(u_spin), sn = sin(u_spin);
    p = vec2(cs * p.x - sn * p.y, sn * p.x + cs * p.y);
    float ct = cos(u_twist), st = sin(u_twist);
    float a = TAU / float(u_branches);
    float px = 1.0 / u_unit;                     // a pixel, in the generation's own units
    int level = -1;
    vec2 at = vec2(0.0);
    float cover = 0.0;
    for (int l = 0; l <= 6; l++) {
        if (l > u_levels) break;
        float r = length(p);
        float k = clamp((1.0 - r) / px + 0.5, 0.0, 1.0);
        if (k > 0.0) { level = l; at = p; cover = k; break; }
        float th = atan(p.y, p.x);
        float tf = abs(th + 0.5 * a - a * floor((th + 0.5 * a) / a) - 0.5 * a);
        vec2 q = vec2(r * cos(tf) - u_reach, r * sin(tf));
        p = vec2(ct * q.x - st * q.y, st * q.x + ct * q.y) / u_scale;
        px /= u_scale;
    }
    vec3 now = floor(texelFetch(u_now, ivec2(pix), 0).rgb * 255.0 + 0.5);
    vec3 canon = vec3(0.0);
    if (level >= 0) {
        vec2 u = clamp(at * u_src_unit + c, vec2(-1.0e5), vec2(1.0e5));
        vec3 s;
        if (level == 0) s = bilinear(u_g0, u, n);
        else if (level == 1) s = bilinear(u_g1, u, n);
        else if (level == 2) s = bilinear(u_g2, u, n);
        else if (level == 3) s = bilinear(u_g3, u, n);
        else if (level == 4) s = bilinear(u_g4, u, n);
        else if (level == 5) s = bilinear(u_g5, u, n);
        else s = bilinear(u_g6, u, n);
        canon = s * cover;
    }
    vec3 o = now + u_amount * (canon - now);
    f_color = vec4(floor(clamp(o + 0.5, 0.0, 255.0)) / 255.0, 1.0);
}
"""


def _fold(i: np.ndarray, n: int) -> np.ndarray:
    m = np.mod(i, 2 * n)
    return np.where(m < n, m, 2 * n - 1 - m)


def canon_map(W: int, H: int, levels: int, branches: int, scale: float, twist: float, spin: float,
              zoom: float, gap: float):
    """Where each pixel looks: (generation, -1 for none; x, y in the picture; coverage 0..1)."""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    unit = np.float32(zoom * min(W, H))
    p_x, p_y = (xx - np.float32(0.5 * W)) / unit, (yy - np.float32(0.5 * H)) / unit
    cs, sn = np.cos(np.float32(spin)), np.sin(np.float32(spin))
    x, y = cs * p_x - sn * p_y, sn * p_x + cs * p_y
    ct, st = np.cos(np.float32(twist)), np.sin(np.float32(twist))
    s = np.float32(scale)
    reach = np.float32(1.0 + gap + scale)
    a = np.float32(2.0 * np.pi / branches)
    px = np.float32(1.0) / unit
    level = np.full((H, W), -1, np.int8)
    at_x, at_y = np.zeros((H, W), np.float32), np.zeros((H, W), np.float32)
    cover = np.zeros((H, W), np.float32)
    for lv in range(levels + 1):
        r = np.sqrt(x * x + y * y)
        k = np.clip((1.0 - r) / px + 0.5, 0.0, 1.0).astype(np.float32)
        new = (level < 0) & (k > 0.0)
        level[new], at_x[new], at_y[new], cover[new] = lv, x[new], y[new], k[new]
        if lv == levels:
            break
        th = np.arctan2(y, x)
        h = th + np.float32(0.5) * a
        tf = np.abs(h - a * np.floor(h / a) - np.float32(0.5) * a)
        qx, qy = r * np.cos(tf) - reach, r * np.sin(tf)
        x, y = (ct * qx - st * qy) / s, (st * qx + ct * qy) / s
        px = px / s
    src_unit = np.float32(0.5 * min(W, H))
    ux = np.clip(at_x * src_unit + np.float32(0.5 * W), -1e5, 1e5)
    uy = np.clip(at_y * src_unit + np.float32(0.5 * H), -1e5, 1e5)
    return level, ux, uy, cover


def bilinear(frame: np.ndarray, ux: np.ndarray, uy: np.ndarray) -> np.ndarray:
    """``frame`` at the points (``ux``, ``uy``), mirrored past its edges, as float32 0..255."""
    H, W = frame.shape[:2]
    x0, y0 = np.floor(ux), np.floor(uy)
    fx, fy = (ux - x0)[..., None], (uy - y0)[..., None]
    x0, y0 = x0.astype(np.int64), y0.astype(np.int64)
    X0, X1 = _fold(x0, W), _fold(x0 + 1, W)
    Y0, Y1 = _fold(y0, H), _fold(y0 + 1, H)
    src = frame.astype(np.float32)
    a = src[Y0, X0] * (1 - fx) + src[Y0, X1] * fx
    b = src[Y1, X0] * (1 - fx) + src[Y1, X1] * fx
    return a * (1 - fy) + b * fy


class KaleidoCanon:
    """Post-op: see the module docstring."""

    def __init__(self, spec: dict, notes: Sequence, width: int, height: int, fps: float,
                 features_at=None, onset_loader=None, grid=None):
        from core.video.cast import _Role
        from core.video.layers import _music_knob
        knob = lambda name, how: _music_knob(name, how, notes, features_at, onset_loader, grid)  # noqa: E731
        self.fps = float(fps)
        if spec.get("delays") is not None:
            delays = [_Role._period(d, grid, 0) if d not in (0, "0") else 0.0 for d in spec["delays"]]
            if not 2 <= len(delays) <= MAX_LEVELS + 1:
                raise ValueError(f"kaleido_canon: delays: 2..{MAX_LEVELS + 1} of them (the middle first)")
        else:
            levels = int(spec.get("levels", 4))
            if not 1 <= levels <= MAX_LEVELS:
                raise ValueError(f"kaleido_canon: levels {levels} (1..{MAX_LEVELS})")
            step = _Role._period(spec.get("step", "1/8" if grid is not None else 0.25), grid, 0)
            delays = [lv * step for lv in range(levels + 1)]
        self.levels = len(delays) - 1
        self.back = [int(round(d * self.fps)) for d in delays]      # frames back, per generation
        self.n = max(self.back) + 1                                 # frames kept
        self._branches = knob("branches", spec.get("branches", 6))
        self._scale = knob("scale", spec.get("scale", 0.45))
        self._twist = knob("twist", spec.get("twist", 0.0))
        self._spin = knob("spin", spec.get("spin", 0.0))
        self._amount = knob("amount", spec.get("amount", 1.0))
        self.zoom = float(spec.get("zoom", 0.38))
        self.gap = float(spec.get("gap", 0.08))
        self.W, self.H = width, height
        self._ring: Optional[np.ndarray] = None        # numpy: (n, H, W, 3)
        self._gring: Optional[List] = None             # GPU: n kept textures
        self._g = None
        self._head = -1
        self._filled = 0
        self.on_gpu = True

    def state(self, t: float):
        """(branches, scale, twist, spin, amount) at ``t``, clamped as the docstring says."""
        branches = int(np.clip(round(float(self._branches(t))), 2, 12))
        scale = float(np.clip(self._scale(t), 0.2, 0.6))
        amount = float(np.clip(self._amount(t), 0.0, 1.0))
        return branches, scale, float(self._twist(t)), float(self._spin(t)), amount

    def _ages(self) -> List[int]:
        """Each generation's frame, as a slot of the ring (the oldest kept until it fills)."""
        return [(self._head - min(k, self._filled - 1)) % self.n for k in self.back]

    def _advance(self) -> None:
        self._head = (self._head + 1) % self.n
        self._filled = min(self._filled + 1, self.n)

    def _push(self, frame: np.ndarray) -> None:
        if self._ring is None or self._ring.shape[1:3] != frame.shape[:2]:
            self._ring = np.zeros((self.n,) + frame.shape, np.uint8)
            self._head, self._filled = -1, 0
        self._advance()
        self._ring[self._head] = frame

    def process(self, frame: np.ndarray, t: float) -> np.ndarray:
        self._push(frame)
        branches, scale, twist, spin, amount = self.state(t)
        if amount <= 0.0:
            return frame
        H, W = frame.shape[:2]
        level, ux, uy, cover = canon_map(W, H, self.levels, branches, scale, twist, spin, self.zoom, self.gap)
        canon = np.zeros((H, W, 3), np.float32)
        for lv, slot in enumerate(self._ages()):
            sel = level == lv
            if sel.any():
                canon[sel] = bilinear(self._ring[slot], ux[sel], uy[sel]) * cover[sel][:, None]
        now = frame.astype(np.float32)
        out = now + np.float32(amount) * (canon - now)
        return np.clip(np.floor(out + 0.5), 0, 255).astype(np.uint8)

    def _push_gpu(self, g, tex) -> None:
        if self._gring is None or self._g is not g:
            self._g, self._gring = g, [g.keep() for _ in range(self.n)]
            self._head, self._filled = -1, 0
        self._advance()
        g.copy(tex, self._gring[self._head])

    def process_gpu(self, frame, t: float, g):
        from core.video.gpu_compose import Frame
        self._push_gpu(g, frame.tex())
        branches, scale, twist, spin, amount = self.state(t)
        if amount <= 0.0:
            return frame
        ages = self._ages()
        gens = {f"u_g{lv}": self._gring[ages[min(lv, self.levels)]] for lv in range(MAX_LEVELS + 1)}
        unit = float(np.float32(self.zoom * min(g.W, g.H)))
        tex = g.run("kaleido_canon", g.texture(), {"u_now": frame.tex(), **gens}, fs=_FS,
                    u_levels=self.levels, u_branches=branches, u_unit=unit,
                    u_src_unit=float(np.float32(0.5 * min(g.W, g.H))), u_scale=float(np.float32(scale)),
                    u_twist=float(np.float32(twist)), u_spin=float(np.float32(spin)),
                    u_reach=float(np.float32(1.0 + self.gap + scale)), u_amount=float(amount))
        return Frame(g, tex=tex)

    def observe(self, frame: np.ndarray, t: float) -> None:
        """Gated by a ``bars:`` window: keep the ring going so it opens with a past."""
        if self._g is not None:
            self._push_gpu(self._g, self._g.upload(frame))
        else:
            self._push(frame)
