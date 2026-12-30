"""Ink in water — a 2D fluid carrying ink that absorbs light. GPU (moderngl).

Stable fluids: the flow (a coarse grid, float) is carried along by itself, pushed by jets, by the
ink's weight and by its own small whirls (vorticity confinement), and made free of divergence with
Jacobi steps that start from the pressure of the step before. The edges are open: what reaches them leaves.
The ink (a fine grid, up to the frame's own size) is carried by the flow with MacCormack's scheme, which keeps
its threads sharp. The flow is moved by a copy of the ink of a size that never changes, so a draft and the
full-size video have the same water: a fluid is chaotic, and the least difference sends a jet elsewhere. It is ink, not light: each channel holds how much of red, green and blue it takes away
(Beer-Lambert), over pale water lit from the upper left, so thick ink shades itself and drops a shadow behind.

Places are in units of the frame's short side, x right and y up from the lower left corner; speeds in those a
second. A step takes the jets and drops that act in it, as rows of twelve numbers (``jet``, ``drop``).
"""
from __future__ import annotations

import numpy as np

STEP = 1.0 / 60.0                         # seconds to a step
MAX_JETS = 24
JACOBI = 36

_VS = """
#version 330
out vec2 uv;
void main() { vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2); uv = p; gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0); }
"""
_HEAD = """
#version 330
in vec2 uv;
uniform vec2 A;                    // the frame in units
uniform float dt;
"""
_CARRY = _HEAD + """
uniform sampler2D flow, what;
uniform float back;                // 1: carried on, -1: carried back (MacCormack's check)
uniform float keep, clean;         // clean 1: what comes in over the edge is clean water
out vec4 o;
void main() {
    vec2 v = texture(flow, uv).xy, m = uv - 0.5 * back * dt * v / A, from = uv - back * dt * texture(flow, m).xy / A;
    vec2 out_ = max(-from, from - 1.0) * vec2(textureSize(what, 0));
    o = texture(what, from) * keep * (1.0 - clean * clamp(max(out_.x, out_.y) + 0.5, 0.0, 1.0));
}
"""
_SHARP = _HEAD + """
uniform sampler2D flow, what, on, again;
uniform float keep;
out vec4 o;
void main() {
    vec2 v = texture(flow, uv).xy, m = uv - 0.5 * dt * v / A, from = uv - dt * texture(flow, m).xy / A;
    vec2 size = vec2(textureSize(what, 0));
    ivec2 c = clamp(ivec2(floor(from * size - 0.5)), ivec2(0), ivec2(size) - 2);
    vec4 a = texelFetch(what, c, 0), b = texelFetch(what, c + ivec2(1, 0), 0), d = texelFetch(what, c + ivec2(0, 1), 0), e = texelFetch(what, c + 1, 0);
    vec4 lo = min(min(a, b), min(d, e)), hi = max(max(a, b), max(d, e));
    o = clamp(texture(on, uv) + 0.5 * (texture(what, uv) - texture(again, uv)), lo, hi) * keep;
    if (any(lessThan(from, vec2(0.0))) || any(greaterThan(from, vec2(1.0)))) o = vec4(0.0);      // clean water comes in over the edge
}
"""
_JETS = """
const int JETS = 24;
uniform int jets;
uniform vec4 seg[JETS];            // from, to
uniform vec4 push[JETS];           // the way and speed it pushes; how wide; how hard it takes hold, 0..1
uniform vec4 dyes[JETS];           // the ink it is full of (rgb, its weight): zeros, clean water
float near_(vec2 p, vec4 s) {
    vec2 d = s.zw - s.xy, q = p - s.xy;
    return length(q - d * clamp(dot(q, d) / max(dot(d, d), 1e-9), 0.0, 1.0));
}
"""
_FORCE = _HEAD + _JETS + """
uniform sampler2D flow, ink;
uniform float whirl, weight, still;
uniform vec4 stir;                 // where, how hard, how wide
const int DROPS = 8;
uniform int drops;
uniform vec4 drop[DROPS];          // where, how wide, how much harder it pushes out than a step ago
out vec2 o;
float curl(vec2 q, vec2 e) {
    return (texture(flow, q + vec2(e.x, 0.0)).y - texture(flow, q - vec2(e.x, 0.0)).y
          - texture(flow, q + vec2(0.0, e.y)).x + texture(flow, q - vec2(0.0, e.y)).x) * 0.5;
}
void main() {
    vec2 e = 1.0 / vec2(textureSize(flow, 0)), p = uv * A, v = texture(flow, uv).xy;
    float h = A.x * e.x, w = curl(uv, e) / h;
    vec2 g = vec2(abs(curl(uv + vec2(e.x, 0.0), e)) - abs(curl(uv - vec2(e.x, 0.0), e)),
                  abs(curl(uv + vec2(0.0, e.y), e)) - abs(curl(uv - vec2(0.0, e.y), e)));
    g /= length(g) + 1e-4;
    v += dt * whirl * h * w * vec2(g.y, -g.x);
    v.y -= dt * weight * textureLod(ink, uv, 2.0).a;
    v *= exp(-dt * still);
    for (int i = 0; i < jets; i++) {
        float d = near_(p, seg[i]) / push[i].z;
        v = mix(v, push[i].xy, push[i].w * exp(-d * d));
    }
    for (int i = 0; i < drops; i++) {      // the flow away from a source, so the pressure has little left to find
        vec2 d = p - drop[i].xy;
        float q = max(dot(d, d), 1e-8), s = drop[i].z * drop[i].z;
        v += d * drop[i].w * 0.5 * s * (1.0 - exp(-q / s)) / q;
    }
    vec2 r = (p - stir.xy) / stir.w;
    v += dt * stir.z * vec2(-r.y, r.x) * exp(-dot(r, r));
    o = v;
}
"""
_SPREAD = _HEAD + """
const int DROPS = 8;
uniform int drops;
uniform vec4 drop[DROPS];          // where, how wide, how hard it pushes out
uniform sampler2D flow;
out float o;
void main() {
    vec2 e = 1.0 / vec2(textureSize(flow, 0));
    float h = A.x * e.x;
    o = (texture(flow, uv + vec2(e.x, 0.0)).x - texture(flow, uv - vec2(e.x, 0.0)).x
       + texture(flow, uv + vec2(0.0, e.y)).y - texture(flow, uv - vec2(0.0, e.y)).y) * 0.5 / h;
    for (int i = 0; i < drops; i++) { vec2 d = (uv * A - drop[i].xy) / drop[i].z; o -= drop[i].w * exp(-dot(d, d)); }
}
"""
_PRESS = _HEAD + """
uniform sampler2D press, spread;
out float o;
float at(ivec2 c, ivec2 n) { return any(lessThan(c, ivec2(0))) || any(greaterThanEqual(c, n)) ? 0.0 : texelFetch(press, c, 0).x; }
void main() {
    ivec2 n = textureSize(press, 0), c = ivec2(gl_FragCoord.xy);
    float h = A.x / float(n.x);
    o = 0.25 * (at(c + ivec2(1, 0), n) + at(c - ivec2(1, 0), n) + at(c + ivec2(0, 1), n) + at(c - ivec2(0, 1), n) - h * h * texelFetch(spread, c, 0).x);
}
"""
_FREE = _HEAD + """
uniform sampler2D flow, press;
out vec2 o;
float at(ivec2 c, ivec2 n) { return any(lessThan(c, ivec2(0))) || any(greaterThanEqual(c, n)) ? 0.0 : texelFetch(press, c, 0).x; }
void main() {
    ivec2 n = textureSize(press, 0), c = ivec2(gl_FragCoord.xy);
    float h = A.x / float(n.x);
    o = texelFetch(flow, c, 0).xy - 0.5 / h * vec2(at(c + ivec2(1, 0), n) - at(c - ivec2(1, 0), n), at(c + ivec2(0, 1), n) - at(c - ivec2(0, 1), n));
}
"""
_POUR = _HEAD + _JETS + """
uniform sampler2D ink;
out vec4 o;
float hash(vec2 p) { vec3 q = fract(vec3(p.xyx) * 0.1031); q += dot(q, q.yzx + 33.33); return fract((q.x + q.y) * q.z); }
float noise(vec2 p) {
    vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash(i), hash(i + vec2(1, 0)), f.x), mix(hash(i + vec2(0, 1)), hash(i + 1.0), f.x), f.y);
}
void main() {
    vec2 p = uv * A;
    o = texture(ink, uv);
    for (int i = 0; i < jets; i++) {
        float d = near_(p, vec4(seg[i].xy, seg[i].zw + push[i].xy * dt * 1.5)) / (push[i].z * 0.72);     // as far as it flows in a step
        d *= 0.82 + 0.36 * noise(p * 26.0 / A.x + float(i) * 7.0 + seg[i].xy * 40.0);
        float w = smoothstep(1.25, 0.55, d);
        o = mix(o, dyes[i], w);                                       // held full, not added to: a jet has no ribs
    }
}
"""
_SHOW = _HEAD + """
uniform sampler2D ink;
uniform vec3 water;
uniform float shine, glow;
out vec4 o;
float thick(vec2 q, float l) { return dot(textureLod(ink, q, l).rgb, vec3(0.3333)); }
void main() {
    vec2 q = vec2(uv.x, 1.0 - uv.y);                                  // numpy's rows run down
    vec3 a = max(texture(ink, q).rgb, 0.0);
    float d = dot(a, vec3(0.3333)), lod = log2(max(float(textureSize(ink, 0).x), 1.0) / 270.0);
    vec2 to = normalize(vec2(-0.55, 0.83)) / A;                       // the light, from the upper left
    float over = 0.0, behind = 0.0;
    for (int i = 1; i <= 7; i++) over += thick(q + to * 0.011 * float(i), lod + 0.25 * float(i));
    for (int i = 0; i < 4; i++) behind += thick(q + to * (0.045 + 0.022 * float(i)), lod + 2.2);
    vec2 e = 0.004 / A;
    vec2 g = vec2(thick(q + vec2(e.x, 0.0), lod) - thick(q - vec2(e.x, 0.0), lod), thick(q + vec2(0.0, e.y), lod) - thick(q - vec2(0.0, e.y), lod));
    vec3 n = normalize(vec3(-g * 0.9, 1.0));
    float lit = max(dot(n, normalize(vec3(-0.50, 0.75, 0.75))), 0.0);
    vec2 c = (q - 0.5) * A;
    vec3 back = water * (1.03 - 0.16 * dot(c, c)) * (1.0 - 0.40 * (1.0 - exp(-0.22 * behind)));
    vec3 through = back * exp(-a);                                    // light that crossed it
    vec3 body = exp(-1.05 * a / max(d, 1e-3)) * (0.50 + 0.72 * lit) * (0.42 + 0.72 * exp(-0.16 * over));      // light it gives back
    vec3 col = mix(through, body, 0.80 * (1.0 - exp(-0.85 * d)));
    col += shine * pow(lit, 26.0) * (1.0 - exp(-1.5 * d)) * 0.30;
    if (glow > 0.0) {                                                 // ink that shines by itself, and lights the water round it
        col += glow * 0.75 * exp(-1.05 * a / max(d, 1e-3)) * (1.0 - exp(-0.85 * d)) * (0.55 + 0.45 * lit);
        for (int i = 0; i < 3; i++) {
            vec3 far = max(textureLod(ink, q, lod + 3.0 + 1.1 * float(i)).rgb, 0.0);
            float m = dot(far, vec3(0.3333));
            col += glow * 0.16 * exp(-1.05 * far / max(m, 1e-3)) * (1.0 - exp(-0.9 * m));
        }
    }
    float grain = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
    o = vec4(pow(clamp(col, 0.0, 1.0), vec3(0.88)) + (grain - 0.5) / 255.0, 1.0);
}
"""


class InkSystem:
    """The tank. ``step`` moves it on by 1/60 s, ``render`` gives the picture."""

    def __init__(self, width: int, height: int, flow: int = 270, sharp: float = 1.0):
        from core import gpu
        self.W, self.H = int(width), int(height)
        short = min(self.W, self.H)
        self.A = (self.W / short, self.H / short)
        self.ctx = ctx = gpu.context()
        fw, fh = max(16, round(self.A[0] * flow)), max(16, round(self.A[1] * flow))
        iw, ih = max(16, int(round(self.W * sharp))), max(16, int(round(self.H * sharp)))
        self._t = {}
        self._inks = [("ink", "ink2", "on", "again")]
        guide = (3 * fw, 3 * fh)                                      # the ink the flow feels: three points to one of its own
        self._felt = "ink"
        if guide != (iw, ih):
            self._felt = "guide"
            self._inks.append(("guide", "guide2", "guide_on", "guide_again"))
        for name, size, comps in (("flow", (fw, fh), 2), ("flow2", (fw, fh), 2), ("spread", (fw, fh), 1), ("press", (fw, fh), 1),
                                  ("press2", (fw, fh), 1), ("ink", (iw, ih), 4), ("ink2", (iw, ih), 4), ("on", (iw, ih), 4), ("again", (iw, ih), 4),
                                  *((k, guide, 4) for k in ("guide", "guide2", "guide_on", "guide_again") if self._felt == "guide")):
            t = ctx.texture(size, comps, dtype="f4" if comps < 4 else "f2")
            t.repeat_x = t.repeat_y = False
            t.filter = (ctx.LINEAR_MIPMAP_LINEAR if name in ("ink", "guide") else ctx.LINEAR, ctx.LINEAR)      # (without mipmaps such a filter reads nothing)
            self._t[name] = [t, ctx.framebuffer([t])]
        self._out = ctx.framebuffer([ctx.texture((self.W, self.H), 3, dtype="f1")])
        self._p = {}
        for name, fs in dict(carry=_CARRY, sharp=_SHARP, force=_FORCE, spread=_SPREAD, press=_PRESS, free=_FREE, pour=_POUR, show=_SHOW).items():
            prog = ctx.program(vertex_shader=_VS, fragment_shader=fs)
            self._p[name] = (prog, ctx.vertex_array(prog, []))
        self.clear()

    def clear(self) -> None:
        """Clean, still water."""
        for _, fbo in self._t.values():
            fbo.clear(0.0, 0.0, 0.0, 0.0)
        for ink, *_ in self._inks:
            self._t[ink][0].build_mipmaps()

    def _run(self, name: str, to, textures: dict, **values) -> None:
        prog, vao = self._p[name]
        fbo = self._t[to][1] if isinstance(to, str) else to
        fbo.use()
        self.ctx.viewport = (0, 0, *fbo.size)
        self.ctx.disable(self.ctx.BLEND | self.ctx.DEPTH_TEST | self.ctx.CULL_FACE)
        for unit, (key, tex) in enumerate(textures.items()):
            self._t[tex][0].use(unit)
            if key in prog:
                prog[key].value = unit
        for key, v in {"A": self.A, "dt": STEP, **values}.items():
            if key in prog:
                if isinstance(v, np.ndarray):
                    prog[key].write(v.astype("f4").tobytes())
                else:
                    prog[key].value = v
        vao.render(self.ctx.TRIANGLES, vertices=3)

    def _swap(self, a: str, b: str) -> None:
        self._t[a], self._t[b] = self._t[b], self._t[a]

    def step(self, jets=(), drops=(), stir=(0.5, 0.5, 0.0, 0.5), whirl: float = 6.0, weight: float = 0.35, still: float = 0.35,
             fade: float = 0.35) -> None:
        """One step. ``jets``: (from x, y, to x, y, push x, y, width, hold 0..1, r, g, b, weight): a stroke of
        flow and the ink it is full of (zeros: clean water, which washes ink away). ``drops``: (x, y, width,
        push, the push a step ago): water let in from nowhere, which drives everything outwards; end it with a push of 0. ``fade``: ink lost a second."""
        rows = np.zeros((MAX_JETS, 12), np.float32)
        jets = list(jets)[:MAX_JETS]
        if jets:
            rows[:len(jets)] = np.asarray(jets, np.float32)
        ds, more = np.zeros((8, 4), np.float32), np.zeros((8, 4), np.float32)
        drops = list(drops)[:8]
        for i, (x, y, wide, push, before) in enumerate(drops):
            ds[i], more[i] = (x, y, wide, push), (x, y, wide, push - before)
        arrays = {"jets": len(jets), "seg": rows[:, :4], "push": rows[:, 4:8], "dyes": rows[:, 8:]}
        self._run("carry", "flow2", {"flow": "flow", "what": "flow"}, back=1.0, keep=1.0, clean=0.0)
        self._run("force", "flow", {"flow": "flow2", "ink": self._felt}, whirl=whirl, weight=weight, still=still, stir=tuple(stir), drops=len(drops), drop=more, **arrays)
        self._run("spread", "spread", {"flow": "flow"}, drops=len(drops), drop=ds)
        for _ in range(JACOBI):
            self._run("press", "press2", {"press": "press", "spread": "spread"})
            self._swap("press", "press2")
        self._run("free", "flow2", {"flow": "flow", "press": "press"})
        self._swap("flow", "flow2")
        for ink, ink2, on, again in self._inks:
            self._run("carry", on, {"flow": "flow", "what": ink}, back=1.0, keep=1.0, clean=1.0)
            self._run("carry", again, {"flow": "flow", "what": on}, back=-1.0, keep=1.0, clean=0.0)
            self._run("sharp", ink2, {"flow": "flow", "what": ink, "on": on, "again": again}, keep=float(np.exp(-STEP * fade)))
            self._run("pour", ink, {"ink": ink2}, **arrays)
            self._t[ink][0].build_mipmaps()

    def render(self, water=(0.93, 0.95, 0.96), shine: float = 1.0, glow: float = 0.0) -> np.ndarray:
        self._run("show", self._out, {"ink": "ink"}, water=tuple(float(c) for c in water), shine=float(shine), glow=float(glow))
        return np.frombuffer(self._out.read(components=3, alignment=1), np.uint8).reshape(self.H, self.W, 3).copy()

    def thickness(self) -> np.ndarray:
        """How much ink there is (r, g, b, weight), rows from the top: for tests."""
        t = self._t["ink"][0]
        return np.frombuffer(t.read(), np.float16).reshape(t.height, t.width, 4)[::-1].astype(np.float32)
