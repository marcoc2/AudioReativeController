"""Foam seen from above: millions of grains that unseen shapes push about. GPU (compute shaders, OpenGL 4.3).

A grain lives a few seconds. It drifts back towards the middle, turned by a slow whirl and by curl noise, and unseen
things push it: a ``front`` is a ring that runs outwards, takes the foam behind it along (which packs into a sharp,
raised lip) and keeps a groove clear before it, over which the grains ahead fall back; a ``wall`` is a line no grain can
stand on, so it shows as a cut. The picture is the grains' own: how many fall on a pixel and how high they lie, lit by a
low light, with the hollows in shadow.

Places are in units of the frame's short side, from the middle, y up; times in seconds. The same calls give the same
picture: chance comes from each grain's number and the step's.
"""
from __future__ import annotations

import math

import numpy as np

STEP = 1.0 / 120.0                        # seconds to a step
FRONTS, WALLS = 16, 8
GROUP = 256

_NOISE = """
uint pcg(inout uint s) { s = s * 747796405u + 2891336453u; uint w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u; return (w >> 22u) ^ w; }
float rnd(inout uint s) { return float(pcg(s)) / 4294967296.0; }
float cell(vec3 c) { uvec3 u = uvec3(ivec3(c)); uint h = u.x * 73856093u ^ u.y * 19349663u ^ u.z * 83492791u; h = (h ^ (h >> 13u)) * 1274126177u; return float((h ^ (h >> 16u)) & 0xffffffu) / 16777215.0; }
float noise(vec3 p) {
    vec3 i = floor(p), f = p - i; f = f * f * (3.0 - 2.0 * f);
    return mix(mix(mix(cell(i), cell(i + vec3(1, 0, 0)), f.x), mix(cell(i + vec3(0, 1, 0)), cell(i + vec3(1, 1, 0)), f.x), f.y),
               mix(mix(cell(i + vec3(0, 0, 1)), cell(i + vec3(1, 0, 1)), f.x), mix(cell(i + vec3(0, 1, 1)), cell(i + vec3(1, 1, 1)), f.x), f.y), f.z);
}
"""

_STEP = """
#version 430
layout(local_size_x = 256) in;
struct Grain { vec4 at; vec4 going; vec4 own; };        // x y z age | velocity, life | tuft, chance, brightness, lip
layout(std430, binding = 0) buffer Grains { Grain g[]; };
uniform uint count, tick, seed;
uniform float dt, now;
uniform vec2 half_;                // half the field the foam may cover
uniform int fronts, walls;
uniform vec4 front[16];            // radius, half groove, speed, how much it carries (0..1)
uniform vec4 front2[16];           // how high its lip is, how far behind it carries, how deep the rings it leaves are, how far apart
uniform vec4 wall[8];              // half width, half height, corner radius, half groove
uniform vec4 wall2[8];             // centre x, y, turn, kind (0: a box; 1: lenses, a circle of half width cut half height above and below; 3..: a polygon of so many sides)
uniform float size, ragged;        // how far from the middle foam is born, and how uneven that edge is
uniform float drift, whirl, boil, life, burst, fur, billow, under;
""" + _NOISE + """
float reach(vec2 p) {              // how far out foam is born this way: the same opposite, more or less
    float a = atan(p.y, p.x); vec3 q = vec3(cos(2.0 * a), sin(2.0 * a), 0.3 * now) * 1.3 + 40.0;
    return size * (1.0 + ragged * (1.4 * noise(q) + 0.5 * noise(q * 5.0) + 0.25 * noise(q * 17.0) - 1.05));
}
float shape(vec2 p, int i) {       // a wall's distance
    vec4 w = wall[i], v = wall2[i]; float c = cos(v.z), s = sin(v.z); p -= v.xy; p = vec2(c * p.x + s * p.y, c * p.y - s * p.x);
    if (v.w > 2.5) { float a = atan(p.x, p.y), n = 6.2831853 / v.w; return length(p) * cos(a - n * floor(a / n + 0.5)) - w.x; }
    if (v.w > 0.5) { float a = length(p) - w.x, b = w.y - abs(p.y), k = w.z, m = max(k - abs(a - b), 0.0) / k; return max(a, b) + m * m * k * 0.25; }
    vec2 q = abs(p) - w.xy + w.z; return length(max(q, 0.0)) + min(max(q.x, q.y), 0.0) - w.z;
}
float domes(vec3 p) {              // round heads side by side, dark between them
    vec3 i = floor(p), f = p - i; float best = 9.0;
    for (int z = -1; z <= 1; z++) for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) {
        vec3 c = vec3(x, y, z), at = c + vec3(cell(i + c), cell(i + c + 37.0), cell(i + c + 91.0)) - f; best = min(best, dot(at, at)); }
    return 1.0 - min(best, 1.0);
}
float tuft(vec2 p, float along) {  // -1..1: strands that point away from the middle, and billows in it; along: outwards, with the foam
    float r = length(p); vec2 d = p / max(r, 1e-4);
    vec2 bent = vec2(noise(vec3(p * 19.0 + 11.0, 0.3 * now)), noise(vec3(p * 19.0 + 71.0, 0.3 * now))) - 0.5; d += bent * 0.055; along += bent.x * 0.05;
    float mid = smoothstep(0.25, 0.10, r + 0.5 * bent.y * 0.3);
    float strands = noise(vec3(d * 34.0 + 90.0, along * 13.0)) * 0.40 + noise(vec3(d * 78.0 + 200.0, along * 20.0)) * 0.45 + noise(vec3(d * 170.0 + 300.0, along * 28.0)) * 0.15;
    vec2 puffed = p * (13.0 - 9.0 * r) + bent * 0.7;
    float puffs = 0.62 * domes(vec3(puffed + 60.0, 0.55 * now)) + 0.28 * domes(vec3(puffed * 2.3 + 20.0, 0.8 * now)) + 0.14 * domes(vec3(puffed * 5.1 + 90.0, now));
    return (strands * 2.0 - 1.0) * fur * smoothstep(0.02, 0.2, r) + ((puffs * 3.2 - 2.1) - 1.0 * exp(-r * r / 0.0010)) * billow * mid;
}
float swell(vec2 p) { vec2 a = mat2(0.80, 0.60, -0.60, 0.80) * p, b = mat2(0.28, 0.96, -0.96, 0.28) * p, c = mat2(-0.6, 0.8, -0.8, -0.6) * p;
    return 0.6 * noise(vec3(a * 7.0 + 50.0, 0.35 * now)) + 0.5 * noise(vec3(b * 9.7 + 20.0, 0.4 * now + 5.0)) + 0.4 * noise(vec3(c * 21.0 + 80.0, 0.6 * now)); }
void main() {
    uint id = gl_GlobalInvocationID.x; if (id >= count) return;
    uint s = id * 1664525u + tick * 1013904223u + seed * 69069u; pcg(s); pcg(s);
    Grain e = g[id];
    e.at.w += dt;
    if (e.at.w > e.going.w) {                               // born again, somewhere in the foam
        bool first = e.going.w <= 0.0, found = false; vec2 p = vec2(0.0);
        float room = 3.1416 * size * size * (size > half_.x ? 0.55 : 1.0) / 1.25;      // the same thickness, however wide the foam is
        for (int k = 0; k < 6 && !found && float(id) < room * float(count); k++) { float a = 6.2831853 * rnd(s), r = 1.3 * size * sqrt(rnd(s)); p = r * vec2(cos(a), sin(a)); found = r < reach(p) && all(lessThan(abs(p), half_)); }
        if (!found) { e.at = vec4(0.0, 0.0, -9.0, 0.0); e.going = vec4(0.0, 0.0, 0.0, 0.05 + 0.1 * rnd(s)); g[id] = e; return; }
        float lasts = life * (0.35 - 0.65 * log(max(rnd(s), 0.02)));
        e.at = vec4(p, 0.0, first ? lasts * rnd(s) : 0.0);
        e.going = vec4(0.0, 0.0, 0.0, lasts);
        e.own = vec4(0.0, rnd(s), 0.65 + 0.7 * rnd(s), 0.0);
    }
    if (e.own.z < 0.0 && burst <= 0.0) {                    // dust flies free
        vec2 q = e.at.xy, c = vec2(swell(q + vec2(0, 0.012)) - swell(q - vec2(0, 0.012)), swell(q - vec2(0.012, 0)) - swell(q + vec2(0.012, 0))) * 0.6;
        e.going.xy += (c + 0.05 * q - e.going.xy) * (1.0 - exp(-2.6 * dt)); e.at.xy += e.going.xy * dt; g[id] = e; return;
    }
    vec2 p = e.at.xy, v = e.going.xy; float r = length(p) + 1e-5; vec2 out_ = p / r;
    float h = 0.012;
    vec2 curl = vec2(swell(p + vec2(0, h)) - swell(p - vec2(0, h)), swell(p - vec2(h, 0)) - swell(p + vec2(h, 0))) / (2.0 * h) * 0.007;
    vec2 aim = -out_ * drift * smoothstep(0.0, 0.15, r) + vec2(-out_.y, out_.x) * whirl * r + curl * boil;
    float lip = 0.0, hold = 5.0, ahead = 9.0, rest = 0.0; int mine = -1;
    for (int i = 0; i < fronts; i++) {
        float R = front[i].x, w = front[i].y, off = r - R;
        if (off < w && -off < ahead) { ahead = -off; mine = i; }
        if (off < -w) { float near = exp((off + w) / front2[i].y); aim += out_ * front[i].z * front[i].w * near; hold = max(hold, 60.0 * near); lip = max(lip, front2[i].x * (0.45 * exp((off + w) / 0.006) + 0.55 * exp((off + w) / 0.035))); }
    }
    if (mine >= 0 && front2[mine].z > 0.0) {                // the front goes in steps: each leaves a ring of its own, that settles
        float gone = max(ahead, 0.0) / max(front[mine].z, 0.1), k = fract((r + 0.06 * gone) / front2[mine].w);
        rest = front2[mine].z * (pow(k, 2.5) - 0.42 - 0.55 * smoothstep(0.10, 0.0, abs(k - 0.06))) * exp(-gone / 0.42) * smoothstep(0.0, 0.05, ahead);
    }
    v += (aim - v) * (1.0 - exp(-hold * dt));
    if (burst > 0.0 && e.own.z > 0.0 && e.at.z > -5.0) { e.own.z = -e.own.z; e.at.w = 0.2; e.going.w = 0.5 + 2.4 * e.own.y * rnd(s) + 0.6 * rnd(s); float a = 6.2831853 * rnd(s); v += burst * (out_ * (0.1 + 1.6 * pow(e.own.y, 3.0)) + 0.8 * rnd(s) * vec2(cos(a), sin(a))); }
    p += v * dt; r = length(p) + 1e-5; out_ = p / r;
    for (int i = 0; i < fronts; i++) {                      // nothing stays in the groove: what is ahead falls back over it
        float R = front[i].x, w = front[i].y, off = r - R;
        if (off > -w && off < w && e.own.y > under) { r = max(R - w - front2[i].y * 0.6 * -log(max(rnd(s), 0.01)), 0.0); p = out_ * r; }
    }
    if (abs(p.x) > half_.x) p.x = sign(p.x) * (half_.x - 0.02 * rnd(s));       // the field's sides hold
    float edge = 0.0; vec2 was = e.at.xy;
    for (int i = 0; i < walls; i++) {
        float w = wall[i].w; if (w <= 0.0) continue;
        float d = shape(p, i), before = shape(was, i);
        if (before * d < 0.0 && abs(before) > 0.5 * w) { p = was; d = before; }
        if (abs(d) < w + 0.03) {
            vec2 n = normalize(vec2(shape(p + vec2(1e-3, 0), i) - shape(p - vec2(1e-3, 0), i), shape(p + vec2(0, 1e-3), i) - shape(p - vec2(0, 1e-3), i)) + 1e-9);
            float side = d < 0.0 ? -1.0 : 1.0;
            if (abs(d) < w && e.own.y > under) { p += n * (side * (w + 0.006 * rnd(s) * rnd(s)) - d); v -= n * dot(v, n); d = side * w; }
            edge = max(edge, exp(-(abs(d) - w) / 0.010));
        }
    }
    float below = 0.0;
    for (int i = 0; i < fronts; i++) below = max(below, smoothstep(front[i].y + 1e-4, 0.6 * front[i].y, abs(r - front[i].x)));
    for (int i = 0; i < walls; i++) if (wall[i].w > 0.0) below = max(below, smoothstep(wall[i].w + 1e-4, 0.6 * wall[i].w, abs(shape(p, i))));
    e.own.x = tuft(p, (mine < 0 ? 0.6 : -ahead + 3.7 * float(mine))); float z = mix(0.42 * e.own.x + rest + max(lip, 0.5 * edge), -0.9, below);         // where it would lie, in heights of a lip
    e.at.z += (z - e.at.z) * (1.0 - exp(-(z > e.at.z ? 40.0 : 12.0) * dt));
    e.at.xy = p; e.going.xy = v; e.own.w = max(lip, 0.52 * edge) * (1.0 - below);
    g[id] = e;
}
"""

_DRAW_VS = """
#version 430
struct Grain { vec4 at; vec4 going; vec4 own; };
layout(std430, binding = 0) buffer Grains { Grain g[]; };
uniform vec2 A; uniform float zoom, streak, dot_, crumble, dust; uniform vec3 tilt; uniform vec2 aim;       // tilt: about x, about y, roll
uniform int copies;
flat out vec4 say;
void main() {
    Grain e = g[gl_VertexID];
    float odd = fract(e.own.y * 977.0); bool big = odd < 0.0012;
    float back = copies > 1 ? (float(gl_InstanceID) / float(copies - 1) - 0.5) : 0.0;
    vec2 trail = e.going.xy * streak * (big ? 0.4 + 1.2 * fract(e.own.y * 311.0) : 1.0);
    vec2 p = e.at.xy + trail * back * min(1.0, 0.019 / max(length(trail), 1e-5));      // (no longer than its dots can cover)
    float left = clamp(e.at.w / 0.12, 0.0, 1.0) * clamp((e.going.w - e.at.w) / 0.4, 0.0, 1.0);
    float old = clamp(e.at.w / crumble - 0.4, 0.0, 1.0), keep = 1.0 - 0.90 * old;                  // old foam falls apart into grains
    float w = e.at.z < -5.0 ? 0.0 : left * abs(e.own.z) * (fract(e.own.y * 7.31) < keep ? 1.0 : 0.0) * (1.0 + 1.6 * old) / float(copies);
    float a = atan(e.at.y, e.at.x);
    w *= mix(1.0, big ? 2.5 * fract(e.own.y * 57.0) : odd > 0.85 ? 0.02 : odd > 0.80 ? 0.45 * (0.35 + 2.2 * pow(0.5 + 0.5 * cos(2.0 * a + 1.3 + 2.0 * length(e.at.xy)), 3.0)) * exp(-3.0 * dot(e.at.xy, e.at.xy)) : 0.0, step(1e-4, dust)) * (dust > 0.0 ? 3.0 * dust : 1.0);
    if ((e.own.z < 0.0) != (dust > 0.0)) w = 0.0;
    vec3 q = vec3(p - aim, clamp(e.at.z, -1.0, 1.5) * 0.030); float c = cos(tilt.z), s = sin(tilt.z);
    q.xy = vec2(c * q.x - s * q.y, s * q.x + c * q.y);
    q = vec3(q.x, cos(tilt.x) * q.y - sin(tilt.x) * q.z, sin(tilt.x) * q.y + cos(tilt.x) * q.z);
    q = vec3(cos(tilt.y) * q.x + sin(tilt.y) * q.z, q.y, cos(tilt.y) * q.z - sin(tilt.y) * q.x);
    p = q.xy * zoom / max(1.0 - 0.6 * q.z, 0.2);
    gl_Position = w > 0.0 ? vec4(p * 2.0 / A, 0.0, 1.0) : vec4(9.0, 9.0, 9.0, 1.0);
    gl_PointSize = dot_ * (big ? 1.0 + 1.6 * step(1e-4, dust) * fract(e.own.y * 131.0) : 1.0);
    say = vec4(w, w * e.at.z, w * e.own.w, w * (1.0 - old));
}
"""
_DRAW_FS = """
#version 430
flat in vec4 say; out vec4 o;
void main() { vec2 q = gl_PointCoord * 2.0 - 1.0; float k = max(0.0, 1.0 - dot(q, q)); if (k <= 0.0) discard; o = say * k; }
"""
_VS = "#version 430\nout vec2 uv; void main() { uv = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2); gl_Position = vec4(uv * 2.0 - 1.0, 0.0, 1.0); }"
_SURFACE = """
#version 430
in vec2 uv; out vec2 o; uniform sampler2D pile; uniform float full;
void main() {                       // the height of the foam's surface, and how much of the ground it covers
    vec4 a = texture(pile, uv, 0.0), b = textureLod(pile, uv, 1.0), c = textureLod(pile, uv, 2.0);
    vec4 m = 0.35 * a + 0.4 * b + 0.25 * c; float cover = 1.0 - exp(-m.x * full);
    o = vec2(cover * (0.9 + m.y / max(m.x, 1e-4)), cover);
}
"""
_SHOW = """
#version 430
in vec2 uv; out vec3 o; uniform sampler2D pile, surface; uniform float full, light, unit; uniform vec3 pale, deep, lit;
float high(vec2 p, float l) { return textureLod(surface, p, l).x; }
void main() {
    vec2 px = 1.0 / vec2(textureSize(surface, 0));
    vec4 a = textureLod(pile, uv, 0.0), soft = textureLod(pile, uv, 1.0);
    float grain = 1.0 - exp(-a.x * full * 1.5), cover = mix(grain, textureLod(surface, uv, 0.0).y, 0.78);
    vec2 slope = vec2(0.0); float hollow = 0.0, base = log2(max(unit / 540.0, 1.0));
    for (int i = 0; i < 4; i++) { float l = base + float(i), s = exp2(l);
        slope += vec2(high(uv + vec2(s, 0) * px, l) - high(uv - vec2(s, 0) * px, l), high(uv + vec2(0, s) * px, l) - high(uv - vec2(0, s) * px, l)) * (i == 0 ? 0.45 : i == 1 ? 0.85 : i == 2 ? 0.5 : 0.3);
        hollow += max(high(uv, l + 2.0) - high(uv, l * 0.5), 0.0); }
    vec3 n = normalize(vec3(-slope * 2.5, 1.0));
    float lamp = max(dot(n, normalize(vec3(-0.35, 0.65, 0.65))), 0.0), high_ = soft.y / max(soft.x, 1e-4);
    float lip = soft.z / max(soft.x, 1e-4), young = soft.w / max(soft.x, 1e-4);
    float shade = (0.24 + 0.80 * lamp * lamp + 0.28 * n.z) * exp(-0.7 * hollow) * clamp(0.80 + 0.70 * high_, 0.04, 1.4);
    shade *= mix(0.6, 1.0, young); float sharp = a.z / max(a.x, 1e-4); shade += 0.9 * pow(mix(lip, sharp, 0.5), 4.0) * smoothstep(0.2, 0.9, cover);
    vec3 c = mix(deep, pale, clamp(shade * 1.2, 0.0, 1.0)) * shade + lit * max(shade - 0.95, 0.0) * 0.6;
    c = c * cover * light * 1.0; o = pow(1.0 - exp(-1.9 * c), vec3(0.85));
}
"""


class FoamSystem:
    """The foam. ``step`` moves it on by 1/120 s, ``render`` gives the picture."""

    def __init__(self, width: int, height: int, grains: int = 3_000_000, seed: int = 0):
        from core import gpu
        self.W, self.H = int(width), int(height)
        self.short = min(self.W, self.H)
        self.A = (self.W / self.short, self.H / self.short)
        self.count = max(1, math.ceil(grains / GROUP)) * GROUP
        self.seed, self.tick = int(seed), 0
        self.ctx = ctx = gpu.context()
        if ctx.version_code < 430:
            raise RuntimeError("foam needs OpenGL 4.3 (compute shaders)")
        self.grains = ctx.buffer(reserve=self.count * 48)
        self._cs = ctx.compute_shader(_STEP)
        self._draw = ctx.program(vertex_shader=_DRAW_VS, fragment_shader=_DRAW_FS)
        self._dots = ctx.vertex_array(self._draw, [])
        self._full = {k: ctx.program(vertex_shader=_VS, fragment_shader=fs) for k, fs in (("surface", _SURFACE), ("show", _SHOW))}
        self._tri = {k: ctx.vertex_array(p, []) for k, p in self._full.items()}
        self._pile, self._surface = ctx.texture((self.W, self.H), 4, dtype="f4"), ctx.texture((self.W, self.H), 2, dtype="f4")
        for t in (self._pile, self._surface):
            t.filter, t.repeat_x, t.repeat_y = (ctx.LINEAR_MIPMAP_LINEAR, ctx.LINEAR), False, False
        self._to_pile, self._to_surface = ctx.framebuffer([self._pile]), ctx.framebuffer([self._surface])
        self._out = ctx.framebuffer([ctx.texture((self.W, self.H), 3, dtype="f1")])
        self.clear()

    def clear(self) -> None:
        self.tick = 0
        self.grains.clear()

    @staticmethod
    def _set(prog, **values) -> None:
        for k, v in values.items():
            if k in prog:
                if isinstance(v, np.ndarray):
                    prog[k].write(v.astype("f4").tobytes())
                else:
                    prog[k].value = v

    def step(self, fronts=(), walls=(), size=0.7, ragged=0.12, drift=0.08, whirl=0.0, boil=1.0, life=2.6, burst=0.0, fur=1.0,
             billow=1.0, under=0.10, field=(0.485, 0.85), now=None) -> None:
        """``fronts``: (radius, half groove, speed, carries 0..1, lip's height, how far behind it carries[, how deep
        the rings it leaves are, how far apart]).
        ``walls``: (half width, half height, corner radius, half groove, x, y, turn, kind: 0 a box, 1 the lenses left of
        a circle of half width cut half height above and below, 3.. a polygon of so many sides). ``under``: how many grains lie in the grooves."""
        f, f2 = np.zeros((FRONTS, 4), np.float32), np.zeros((FRONTS, 4), np.float32)
        fronts = list(fronts)[-FRONTS:]
        for i, (radius, groove, speed, carries, high, behind, *more) in enumerate(fronts):
            f[i], f2[i] = (radius, groove, speed, carries), (high, behind, *(more or (0.0, 0.06)))
        w, w2 = np.zeros((WALLS, 4), np.float32), np.zeros((WALLS, 4), np.float32)
        walls = list(walls)[:WALLS]
        for i, row in enumerate(walls):
            w[i], w2[i] = row[:4], row[4:]
        self.tick += 1
        self._set(self._cs, count=self.count, tick=self.tick, seed=self.seed, dt=STEP, now=float(self.tick * STEP if now is None else now),
                  half_=tuple(field), fronts=len(fronts), walls=len(walls), front=f, front2=f2, wall=w, wall2=w2, size=float(size), ragged=float(ragged),
                  drift=float(drift), whirl=float(whirl), boil=float(boil), life=float(life), burst=float(burst), fur=float(fur), billow=float(billow), under=float(under))
        self.grains.bind_to_storage_buffer(0)
        self._cs.run(self.count // GROUP)
        self.ctx.memory_barrier()

    def render(self, foam=True, light=1.0, crumble=1.6, dust=0.0, streak=0.012, dot=1.6, zoom=1.0, tilt=(0.0, 0.0, 0.0), aim=(0.0, 0.0),
               pale=(0.80, 0.84, 0.92), deep=(0.42, 0.38, 0.54), lit=(0.9, 0.95, 1.0)) -> np.ndarray:
        """``foam``: False for the dust alone (core/foam_volume draws the foam itself). ``dust``: how bright the grains a burst let loose are. ``tilt``: the camera's, about x, about y and its roll;
        ``aim``: the place it looks at."""
        ctx = self.ctx
        self.grains.bind_to_storage_buffer(0)
        self._to_pile.use()
        ctx.viewport = (0, 0, self.W, self.H)
        self._to_pile.clear(0.0, 0.0, 0.0, 0.0)
        ctx.disable(ctx.DEPTH_TEST | ctx.CULL_FACE)
        ctx.enable(ctx.BLEND | ctx.PROGRAM_POINT_SIZE)
        ctx.blend_func = ctx.ONE, ctx.ONE
        wide = float(dot) * self.short / 1080 * 1.4                      # pixels; a point cannot be less than one, so it is paler instead
        for loose, copies, long in ((0.0, 3, streak), (float(dust), 14, 0.14)):
            if (loose <= 0.0) if copies == 14 else not foam:
                continue
            self._set(self._draw, A=self.A, zoom=float(zoom), streak=float(long), crumble=float(crumble) if copies == 3 else 9.0, dust=loose,
                      copies=copies, tilt=tuple(tilt), aim=tuple(aim), dot_=max(1.0, wide))
            self._dots.render(ctx.POINTS, vertices=self.count, instances=copies)
        ctx.disable(ctx.BLEND | ctx.PROGRAM_POINT_SIZE)
        ctx.blend_func = ctx.DEFAULT_BLENDING
        self._pile.build_mipmaps()
        full = 0.75 * min(1.0, wide) ** 2 * 3_000_000 / self.count      # (a dot covers as much of a small picture as of a large one)
        for name, fbo in (("surface", self._to_surface), ("show", self._out)):
            fbo.use(); ctx.viewport = (0, 0, self.W, self.H)
            self._pile.use(0); self._surface.use(1)
            self._set(self._full[name], pile=0, surface=1, full=full, light=float(light), unit=float(self.short), pale=tuple(pale), deep=tuple(deep), lit=tuple(lit))
            self._tri[name].render(ctx.TRIANGLES, vertices=3)
            if name == "surface":
                self._surface.build_mipmaps()
        return np.frombuffer(self._out.read(components=3, alignment=1), np.uint8).reshape(self.H, self.W, 3)[::-1].copy()
