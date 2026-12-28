"""A murmuration: a flock of a hundred thousand birds at dusk, over water. GPU (moderngl).

Boids with a mean field for neighbours: every step the birds are counted into a 3D grid (how many, and which
way they fly), the grid is smoothed, and each bird steers by what it reads there: along with the others
(alignment), away from where it is too crowded (separation), and towards its own place on the leader's trail
(cohesion) while it keeps its speed. So the cost grows with the birds, not with the pairs of them, and waves of
turning run through the flock as they do in the real thing. Birds are counted darker as they bank (more wing is seen).

Places: x right, y up from the lower left corner in units of the frame's short side, z away from the viewer.
"""
from __future__ import annotations

import numpy as np

STEP = 1.0 / 60.0                         # seconds to a step
TRAIL = 16                                # points of the leader's trail the shader gets
CELLS = (64, 64, 32)                      # the neighbour grid ...
HALF = (1.0, 1.0, 0.6)                    # ... and half its size
TILES = (8, 4)                            # its slices, laid side by side in one texture
EYE = 2.6                                 # how far off the viewer is

_VS = """
#version 330
out vec2 uv;
void main() { vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2); uv = p; gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0); }
"""
_GRID = """
const ivec3 CELLS = ivec3(%d, %d, %d);
const vec3 HALF = vec3(%f, %f, %f);
const ivec2 TILES = ivec2(%d, %d);
uniform vec3 mid;                  // the middle of the grid
""" % (*CELLS, *HALF, *TILES)
_COUNT_VS = "#version 330\n" + _GRID + """
in vec4 pos;
in vec4 vel;
out vec4 what;
void main() {
    vec3 c = (pos.xyz - mid + HALF) / (2.0 * HALF) * vec3(CELLS);
    ivec3 i = ivec3(floor(c));
    what = vec4(vel.xyz, 1.0);
    bool in_ = all(greaterThanEqual(i, ivec3(0))) && all(lessThan(i, CELLS));
    vec2 at = vec2(i.xy + ivec2(i.z % TILES.x, i.z / TILES.x) * CELLS.xy) + 0.5;
    gl_Position = in_ ? vec4(at / vec2(CELLS.xy * TILES) * 2.0 - 1.0, 0.0, 1.0) : vec4(9.0, 9.0, 0.0, 1.0);
    gl_PointSize = 1.0;
}
"""
_COUNT_FS = "#version 330\nin vec4 what;\nout vec4 o;\nvoid main() { o = what; }\n"
_SMOOTH = "#version 330\n" + _GRID + """
uniform sampler2D field;
out vec4 o;
void main() {
    ivec2 g = ivec2(gl_FragCoord.xy);
    ivec3 c = ivec3(g % CELLS.xy, (g.y / CELLS.y) * TILES.x + g.x / CELLS.x);
    o = vec4(0.0);
    for (int z = -1; z <= 1; z++) for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) {
        ivec3 q = c + ivec3(x, y, z);
        if (any(lessThan(q, ivec3(0))) || any(greaterThanEqual(q, CELLS))) continue;
        o += texelFetch(field, q.xy + ivec2(q.z % TILES.x, q.z / TILES.x) * CELLS.xy, 0) / float((1 + abs(x)) * (1 + abs(y)) * (1 + abs(z)));
    }
    o /= 8.0;
}
"""
_FLY = "#version 330\n" + _GRID + """
uniform sampler2D field;
uniform float per;                 // makes the count 1 for the flock at rest
uniform vec3 trail[%d];            // where the leader has been, now first
uniform float dt, now, speed, crowd, spread, turn;
uniform vec4 split;                // the way the flock is parted, and how hard
uniform vec3 cut;                  // a point of the plane between the halves
uniform vec4 waves[4];             // where each started, and its age (< 0: none)
uniform float scatter;
uniform vec4 walls;                // the sky they keep to: left, right, bottom, top
in vec4 pos;                       // w: its place along the trail, 0..1
in vec4 vel;                       // w: how far it banks, 0..1
out vec4 pos_;
out vec4 vel_;
float hash(float n) { return fract(sin(n * 12.9898) * 43758.5453); }
vec4 slice(vec2 q, int z) {
    z = clamp(z, 0, CELLS.z - 1);
    vec2 at = clamp(q, vec2(0.5), vec2(CELLS.xy) - 0.5) + vec2(ivec2(z %% TILES.x, z / TILES.x) * CELLS.xy);
    return texture(field, at / vec2(CELLS.xy * TILES));
}
vec4 at(vec3 p) {
    vec3 c = (p - mid + HALF) / (2.0 * HALF) * vec3(CELLS);
    float z = c.z - 0.5, k = floor(z);
    return mix(slice(c.xy, int(k)), slice(c.xy, int(k) + 1), z - k);
}
void main() {
    vec3 p = pos.xyz, v = vel.xyz, h = 2.0 * HALF / vec3(CELLS);
    float seed = hash(float(gl_VertexID %% 65536) + 0.37 * float(gl_VertexID / 65536)), s2 = hash(seed * 917.0 + 3.1);
    vec4 here = at(p);
    float n = here.w * per;
    vec3 grad = vec3(at(p + vec3(h.x, 0, 0)).w - at(p - vec3(h.x, 0, 0)).w, at(p + vec3(0, h.y, 0)).w - at(p - vec3(0, h.y, 0)).w,
                     at(p + vec3(0, 0, h.z)).w - at(p - vec3(0, 0, h.z)).w) * per / (2.0 * h);
    float f = pos.w * float(%d - 1);
    int i = int(f);
    vec3 home = mix(trail[i], trail[min(i + 1, %d - 1)], f - float(i)), to = home - p;
    float d = length(to);
    float loose = clamp(split.w * 0.16 + scatter * 0.12, 0.0, 0.9);                 // parted, they do not pull together yet
    vec3 a = to / max(d, 1e-4) * turn * smoothstep(0.0, spread, d) * (1.0 + 1.5 * d) * (1.0 - loose);
    a.y += to.y * turn * 3.2 * (1.0 - loose);                                      // the leader's height, above all
    a += (here.xyz / max(here.w, 1e-3) - v) * 3.4 * min(n * 3.0, 1.0);
    a -= grad * 0.055 * min(n / crowd, 4.0) / crowd;
    vec3 q = p * 5.5 + vec3(0.0, 0.0, now * 0.55);                                  // the air: slow folds the whole flock shares
    a += 0.95 * vec3(sin(q.y + 1.3 * sin(q.z)) + cos(q.z * 1.3), sin(q.z * 1.1 + 2.0) + cos(q.x * 1.2 + sin(q.y)), sin(q.x + 4.0) + cos(q.y * 1.4));
    a += 1.3 * (vec3(hash(seed + floor(now * 7.0 + s2)), hash(s2 + floor(now * 7.0 + seed) + 0.5), hash(seed + s2 + floor(now * 7.0 + s2))) - 0.5);
    float go = speed * (0.88 + 0.24 * s2), is = max(length(v), 1e-4);
    a += v / is * (go - is) * 4.0;
    float hard = length(a);
    a *= min(1.0, 9.0 / max(hard, 1e-4));
    float side = dot(p - cut, split.xyz);
    a += split.xyz * (side < 0.0 ? -1.0 : 1.0) * split.w * exp(-abs(side) / 0.22);
    vec3 from = p - cut;
    a += from / max(length(from), 0.03) * scatter * (0.5 + s2);
    a.xy += 70.0 * (max(walls.xz - p.xy, 0.0) - max(p.xy - walls.yw, 0.0));
    float bank = max(vel.w * exp(-dt / 0.07), smoothstep(3.0, 9.0, hard) * 0.30);
    for (int k = 0; k < 4; k++) if (waves[k].w >= 0.0) {                             // a wave of turning, from bird to bird
        vec3 off = p - waves[k].xyz;
        float r = length(off), w = r - 1.25 * waves[k].w - 0.03, on = exp(-w * w / 0.0036) * exp(-1.0 * waves[k].w);
        bank = max(bank, on);
        a += off / max(r, 0.03) * on * 5.0;
    }
    v += a * dt;
    v.y -= step(walls.w, p.y) * max(v.y, 0.0) * min(14.0 * dt, 1.0);               // they do not fly on past the top or the sides
    v.x -= (step(walls.y, p.x) * max(v.x, 0.0) + step(p.x, walls.x) * min(v.x, 0.0)) * min(14.0 * dt, 1.0);
    pos_ = vec4(p + v * dt, pos.w);
    vel_ = vec4(v, bank);
}
""" % (TRAIL, TRAIL, TRAIL)
_BIRD_VS = "#version 330\n" + """
uniform vec2 A;
uniform vec2 px;                   // the picture
uniform float size, now;
uniform vec3 mid;
uniform vec4 glint;                // where across the frame the sun catches the wings, how wide, how strong
in vec4 pos;
in vec4 vel;
out vec2 way;
out vec4 tone;                     // how dark, how lit, how far it flaps, how dark by banking
void main() {
    float near_ = %f / max(%f + pos.z, 0.2);
    vec2 c = vec2(0.5 * A.x, 0.45 * A.y), p = c + (pos.xy - c) * near_;
    gl_Position = vec4(p / A * 2.0 - 1.0, 0.0, 1.0);
    float want = size * near_ * (1.0 + 0.45 * vel.w) * px.x / A.x;
    gl_PointSize = max(want, 1.6);
    float thin = min(want / 1.6, 1.0);
    way = normalize(vel.xy + vec2(1e-5, 0.0));
    float d = (p.x - glint.x) / glint.y;
    float lit = glint.z * exp(-d * d);
    float full = thin * thin * smoothstep(1.4, 0.2, pos.z);
    tone = vec4(0.12 * full, lit * thin * thin, 0.45 + 0.55 * sin(now * 62.0 + float(gl_VertexID %% 997)), 1.25 * vel.w * full);
}
""" % (EYE, EYE)
_BIRD_FS = """
#version 330
in vec2 way;
in vec4 tone;
out vec4 o;
void main() {
    vec2 q = gl_PointCoord * 2.0 - 1.0;
    q.y = -q.y;
    float along = dot(q, way), across = abs(q.x * way.y - q.y * way.x);
    float wing = smoothstep(0.42, 0.10, abs(along + 0.45 * across - 0.10)) * smoothstep(0.95, 0.70, across / mix(0.7, 1.0, tone.z));
    float body = smoothstep(0.26, 0.08, across) * smoothstep(0.80, 0.50, abs(along));
    float m = max(wing, body);
    if (m < 0.01) discard;
    o = vec4(m * tone.x * (1.0 - min(tone.y, 0.7)), m * tone.y, m * tone.w * (1.0 - min(tone.y, 0.7)), 0.0);
}
"""
_SKY = """
#version 330
in vec2 uv;
uniform sampler2D birds;
uniform vec2 A;
uniform float now, horizon, glow, lit, swell;
uniform vec3 low, high, streak;    // the light on the horizon, higher up, on the clouds
uniform vec4 hawk;                 // where it is, the way it dives
uniform float hawk_on;
out vec4 o;
float hash(vec2 p) { vec3 q = fract(vec3(p.xyx) * 0.1031); q += dot(q, q.yzx + 33.33); return fract((q.x + q.y) * q.z); }
float noise(vec2 p) {
    vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash(i), hash(i + vec2(1, 0)), f.x), mix(hash(i + vec2(0, 1)), hash(i + 1.0), f.x), f.y);
}
float fbm(vec2 p) { float s = 0.0, a = 0.5; for (int i = 0; i < 5; i++) { s += a * noise(p); p = p * 2.03 + 11.7; a *= 0.5; } return s; }
// how much of the sky the birds hide: gliding, never all of it, so that a wave of turning shows in the thick of them too
float shade(vec3 b) { return 1.0 - (1.0 - 0.72 * (1.0 - exp(-1.5 * b.r))) * exp(-1.15 * b.b); }
vec3 sky(vec2 p) {
    float h = max(p.y - horizon, 0.0), x = p.x - 0.62 * A.x;
    vec3 night = vec3(0.115, 0.125, 0.165);
    vec3 c = mix(night, high * 0.62, exp(-h * 2.1));
    c = mix(c, low * 1.02, exp(-h * 4.2) * (0.72 + 0.28 * glow));
    c += (low * 0.75 + 0.25) * exp(-(x * x * 2.0 + h * h * 14.0) * 3.2) * (0.16 + 0.75 * glow);            // where the sun went down
    float s = smoothstep(0.50, 0.82, fbm(vec2(p.x * 1.5 + now * 0.010, h * 8.5 + 0.35 * noise(p * 2.0)) + 3.0));
    s *= smoothstep(0.03, 0.22, h) * smoothstep(1.35, 0.55, h);
    return mix(c, c * 0.62 + streak * (0.10 + 0.85 * lit), s * 0.62);
}
void main() {
    vec2 p = vec2(uv.x, 1.0 - uv.y) * A;                                                                    // numpy's rows run down
    vec3 c;
    float ridge = horizon + 0.012 + 0.050 * fbm(vec2(p.x * 2.2 + 4.0, 0.5)) + 0.004 * noise(vec2(p.x * 60.0, 1.0));
    if (p.y > horizon) {
        c = sky(p);
        vec3 b = texture(birds, p / A).rgb;
        c = mix(c, vec3(0.020, 0.022, 0.030) + low * 0.018, shade(b));
        c += (vec3(0.62) + 0.55 * low) * (1.0 - exp(-1.5 * b.g));
        if (hawk_on > 0.0) {
            vec2 w = hawk.zw, r = p - hawk.xy, q = vec2(dot(r, w), abs(dot(r, vec2(-w.y, w.x)))) / 0.040;     // in its own lengths
            float s = clamp(q.y / 1.15, 0.0, 1.0), front = 0.42 + 0.34 * s - 1.35 * s * s, back = -0.10 + 0.05 * s - 0.83 * s * s;
            float m = smoothstep(0.03, -0.03, max(max(q.x - front, back - q.x), q.y - 1.15));                 // swept, pointed wings
            float body = 0.17 * sqrt(max(1.0 - pow(abs(q.x - 0.05) / 0.85, 2.0), 0.0));
            m = max(m, smoothstep(0.03, -0.03, q.y - body) * step(abs(q.x - 0.05), 0.85));
            m = max(m, smoothstep(0.03, -0.03, max(q.y - 0.10 - 0.16 * (-0.55 - q.x), max(q.x + 0.55, -1.15 - q.x))));   // the tail
            c = mix(c, vec3(0.012), m * hawk_on);
        }
        c = mix(c, low * 0.055 + 0.018, smoothstep(0.0015, -0.0015, p.y - ridge));
    } else {
        float deep = horizon - p.y, far_ = 0.012 / (deep + 0.012);
        float rip = (noise(vec2(p.x * 9.0 * (0.4 + far_), 90.0 * far_ * 2.2 - now * 0.9)) - 0.5) + 0.5 * (noise(vec2(p.x * 26.0, 210.0 * far_ + now * 1.7)) - 0.5);
        vec2 q = vec2(p.x + rip * 0.010 * (1.0 + 2.0 * swell), horizon + deep * 1.9 + rip * (0.030 + 0.150 * swell) * (1.0 - far_));
        q.y = max(q.y, horizon + 0.001);
        c = sky(q) * 0.60;
        float b = shade(textureLod(birds, q / A, 1.5).rgb);
        c = mix(c, vec3(0.018, 0.020, 0.028), b * 0.85);
        c = mix(c, low * 0.05 + 0.016, smoothstep(ridge + 0.004, ridge - 0.012, q.y));
        c += (low * 0.7 + 0.3) * swell * 0.55 * smoothstep(0.18, 0.42, rip) * exp(-abs(p.x - 0.62 * A.x) * 2.6);
    }
    vec2 e = uv - 0.5;
    c *= 1.0 - 0.55 * dot(e, e);
    float grain = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
    o = vec4(pow(clamp(c, 0.0, 1.0), vec3(0.86)) + (grain - 0.5) / 255.0, 1.0);
}
"""


class Flock:
    """The birds and the sky they fly in. ``step`` moves them on by 1/60 s, ``render`` gives the picture."""

    def __init__(self, width: int, height: int, birds: int = 110000, size: float = 0.0042):
        from core import gpu
        self.W, self.H, self.n, self.size = int(width), int(height), int(birds), float(size)
        short = min(self.W, self.H)
        self.A = (self.W / short, self.H / short)
        self.ctx = ctx = gpu.context()
        grid = (CELLS[0] * TILES[0], CELLS[1] * TILES[1])
        self._grid = [ctx.texture(grid, 4, dtype="f4") for _ in range(2)]
        self._cover = ctx.texture((self.W, self.H), 4, dtype="f2")
        for t in (*self._grid, self._cover):
            t.repeat_x = t.repeat_y = False
        self._cover.filter = (ctx.LINEAR_MIPMAP_LINEAR, ctx.LINEAR)
        self._grid_to = [ctx.framebuffer([t]) for t in self._grid]
        self._cover_to = ctx.framebuffer([self._cover])
        self._out = ctx.framebuffer([ctx.texture((self.W, self.H), 3, dtype="f1")])
        self._p = {"count": ctx.program(vertex_shader=_COUNT_VS, fragment_shader=_COUNT_FS), "smooth": ctx.program(vertex_shader=_VS, fragment_shader=_SMOOTH),
                   "fly": ctx.program(vertex_shader=_FLY, varyings=["pos_", "vel_"]), "bird": ctx.program(vertex_shader=_BIRD_VS, fragment_shader=_BIRD_FS),
                   "sky": ctx.program(vertex_shader=_VS, fragment_shader=_SKY)}
        self._buf = [ctx.buffer(reserve=self.n * 32) for _ in range(2)]
        self._vao = {name: [ctx.vertex_array(self._p[name], [(b, "4f 4f", "pos", "vel")]) for b in self._buf] for name in ("count", "fly", "bird")}
        self._full = {name: ctx.vertex_array(self._p[name], []) for name in ("smooth", "sky")}
        cell = np.prod(2.0 * np.array(HALF) / np.array(CELLS))
        self.per = float(4.0 / 3.0 * np.pi * 0.20 ** 3 / (self.n * cell))          # 1: all of them in a ball of radius 0.2
        self.reset((0.5 * self.A[0], 0.6 * self.A[1], 0.0))

    def reset(self, where) -> None:
        """All of them in a loose ball round a place, the same way every time."""
        rng = np.random.default_rng(7)
        d = rng.normal(size=(self.n, 3))
        d *= (rng.random((self.n, 1)) ** (1 / 3)) * 0.22 / np.linalg.norm(d, axis=1, keepdims=True)
        a = np.zeros((self.n, 8), np.float32)
        a[:, :3], a[:, 3], a[:, 4] = d + np.asarray(where, float), rng.random(self.n) ** 1.25, 0.5
        self._buf[0].write(a.tobytes())
        self.mid = np.asarray(where, float)

    def _set(self, name: str, **values) -> None:
        prog = self._p[name]
        for key, v in values.items():
            if key in prog:
                if isinstance(v, np.ndarray):
                    prog[key].write(v.astype("f4").tobytes())
                else:
                    prog[key].value = v

    def step(self, trail, now: float, speed: float = 0.7, crowd: float = 1.0, spread: float = 0.16, turn: float = 5.0, split=(0.0, 0.0, 0.0, 0.0),
             cut=(0.0, 0.0, 0.0), waves=(), scatter: float = 0.0, walls=(-9.0, 9.0, -9.0, 9.0)) -> None:
        """One step. ``trail``: TRAIL places, where the leader is and has been. ``crowd``: how close they
        fly (2: twice the birds to a place). ``split``: the way they are parted and how hard, at the plane
        through ``cut``. ``waves``: (x, y, z, age) of up to 4 waves of turning. ``scatter``: how hard they burst
        away from ``cut``. ``walls``: left, right, bottom and top of the sky they keep to."""
        ctx, trail = self.ctx, np.asarray(trail, np.float32)
        self.mid = trail.mean(axis=0)
        mid = tuple(float(c) for c in self.mid)
        ctx.disable(ctx.DEPTH_TEST | ctx.CULL_FACE)
        ctx.enable(ctx.BLEND | ctx.PROGRAM_POINT_SIZE)
        ctx.blend_func = ctx.ONE, ctx.ONE
        self._grid_to[0].use()
        ctx.viewport = (0, 0, *self._grid_to[0].size)
        ctx.clear(0.0, 0.0, 0.0, 0.0)
        self._set("count", mid=mid)
        self._vao["count"][0].render(ctx.POINTS)
        ctx.disable(ctx.BLEND | ctx.PROGRAM_POINT_SIZE)
        ctx.blend_func = ctx.SRC_ALPHA, ctx.ONE_MINUS_SRC_ALPHA
        for a, b in ((0, 1), (1, 0)):
            self._grid_to[b].use()
            self._grid[a].use(0)
            self._set("smooth", mid=mid, field=0)
            self._full["smooth"].render(ctx.TRIANGLES, vertices=3)
        w = np.full((4, 4), -1.0, np.float32)
        for i, row in enumerate(list(waves)[-4:]):
            w[i] = row
        self._grid[0].use(0)
        self._set("fly", field=0, mid=mid, per=self.per, trail=trail, dt=STEP, now=float(now), speed=float(speed), crowd=float(crowd), spread=float(spread),
                  turn=float(turn), split=tuple(map(float, split)), cut=tuple(map(float, cut)), waves=w, scatter=float(scatter), walls=tuple(map(float, walls)))
        self._vao["fly"][0].transform(self._buf[1], ctx.POINTS)
        self._buf.reverse()
        for v in self._vao.values():
            v.reverse()

    def render(self, now: float, low=(1.0, 0.5, 0.3), high=(0.5, 0.3, 0.6), streak=(1.0, 0.7, 0.5), horizon: float = 0.2, glow: float = 0.5, lit: float = 0.3,
               swell: float = 0.0, glint=(0.0, 0.1, 0.0), hawk=None) -> np.ndarray:
        ctx = self.ctx
        ctx.disable(ctx.DEPTH_TEST | ctx.CULL_FACE)
        ctx.enable(ctx.BLEND | ctx.PROGRAM_POINT_SIZE)
        ctx.blend_func = ctx.ONE, ctx.ONE
        self._cover_to.use()
        ctx.viewport = (0, 0, self.W, self.H)
        ctx.clear(0.0, 0.0, 0.0, 0.0)
        self._set("bird", A=self.A, px=(float(self.W), float(self.H)), size=self.size, now=float(now), glint=(*map(float, glint), 0.0))
        self._vao["bird"][0].render(ctx.POINTS)
        ctx.disable(ctx.BLEND | ctx.PROGRAM_POINT_SIZE)
        ctx.blend_func = ctx.SRC_ALPHA, ctx.ONE_MINUS_SRC_ALPHA
        self._cover.build_mipmaps()
        self._out.use()
        ctx.viewport = (0, 0, self.W, self.H)
        self._cover.use(0)
        rgb = lambda c: tuple(float(x) for x in c)                                    # noqa: E731
        self._set("sky", birds=0, A=self.A, now=float(now), horizon=float(horizon), glow=float(glow), lit=float(lit), swell=float(swell), low=rgb(low), high=rgb(high),
                  streak=rgb(streak), hawk=rgb(hawk) if hawk else (0.0, 0.0, 1.0, 0.0), hawk_on=1.0 if hawk else 0.0)
        self._full["sky"].render(ctx.TRIANGLES, vertices=3)
        return np.frombuffer(self._out.read(components=3, alignment=1), np.uint8).reshape(self.H, self.W, 3).copy()

    def birds(self) -> np.ndarray:
        """Every bird: x, y, z, its place along the trail, its velocity, how far it banks."""
        return np.frombuffer(self._buf[0].read(), np.float32).reshape(-1, 8).copy()

    def cover(self) -> np.ndarray:
        """How dark the birds make each pixel, rows from the top (for tests)."""
        return np.frombuffer(self._cover.read(), np.float16).reshape(self.H, self.W, 4)[::-1].astype(np.float32)[..., [0, 2]].sum(axis=2)
