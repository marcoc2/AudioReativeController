"""A jellyfish whose bell is dark iridescent glass, swimming up through deep water. GPU (moderngl), ray traced.

The glass is core/glass.py's, as in core/refracta.py: refraction split by colour, a thin film, light in the
edges. The bell is a closed shell; tentacles and arms are strands of the same grid, so they are seen bent
through it. ``anatomy`` makes all the points of an instant from where the animal is in its stroke: the
squeeze runs from the crown to the rim and goes on down the strands, which trail where the rim was before.

``Jellyfish(width, height).render(...)`` -> uint8 H x W x 3.
"""
from __future__ import annotations

import math

import numpy as np

from core.glass import COLOURS, FILM_GLSL, NOISE_GLSL, TRACE_GLSL, TREE_GLSL, Traced, boxes, order, spectrum

N = 256                                 # cells down the bell (out and back in) and round it; the same for the strands
TENTACLES, ARMS, ROUND = 26, 6, 8       # strands, and the cells round one: (26 + 6) * 8 = 256
DOWN = 0.16                             # strokes the squeeze takes from the crown to the rim
TRAIL = 0.85                            # and from the rim to the strands' ends


def squeeze(b):
    """How contracted the bell is, 0..1, ``b`` strokes into the swim: it closes fast and opens slowly."""
    f = np.mod(b, 1.0)
    shut = np.clip(f / 0.26, 0.0, 1.0)
    opens = np.clip((f - 0.26) / 0.74, 0.0, 1.0) ** 0.75
    return np.where(f < 0.26, shut * shut * (3.0 - 2.0 * shut), 0.5 + 0.5 * np.cos(math.pi * opens))


def surge(b):
    """How far ahead of its even pace the animal is, -1..1: thrown up by each stroke, sinking back after it."""
    return np.sin(2.0 * math.pi * (np.asarray(b) - 0.25))


def _bell(w, c):
    """The outer face's radius and height, ``w`` 0 at the crown and 1 at the rim, contracted by ``c``."""
    psi = w * (1.46 + 0.50 * c)
    r = (1.06 - 0.34 * c * w) * np.sin(psi) ** 0.92 + 0.10 * (1.0 - c) * w ** 7
    return r, 0.74 * (1.0 + 0.30 * c) * np.cos(psi) - 0.10 * c


def _leaves():
    """The tree's cells: the bell's half, and the strands' (by length, then strand by strand)."""
    bu, bv = order(N, N)
    leaf, u, v = np.arange(N * N), np.zeros(N * N, int), np.zeros(N * N, int)
    plan = [(0, b) for b in (7, 6)] + [(1, b) for b in (7, 6, 5, 4, 3)] + [(0, b) for b in (5, 4, 3, 2, 1, 0)] + [(1, b) for b in (2, 1, 0)]
    for at, (way, bit) in zip(range(15, -1, -1), plan):
        (v if way else u)[:] |= ((leaf >> at) & 1) << bit
    return np.concatenate([bu, u + N + 1]), np.concatenate([bv, v])


_IU, _IV = _leaves()
_NEXT = np.where(_IU <= N, (_IV + 1) % N, (_IV & ~7) | ((_IV + 1) & 7))
_RAND = np.random.default_rng(7).random((TENTACLES + ARMS, 5)).astype(np.float32)


def anatomy(b=0.0, force=1.0, time=0.0, ripple=0.0, length=2.7):
    """Points and normals, 2 (N + 1) x N x 3, ``b`` strokes into the swim: the bell's rows (crown, rim, and
    back up inside), then the strands' (their length), eight columns to a strand."""
    x = np.linspace(0.0, 1.0, N + 1, dtype=np.float32)[:, None]
    th = (np.arange(N) * (2.0 * math.pi / N)).astype(np.float32)[None, :]
    w = 1.0 - np.abs(2.0 * x - 1.0)
    r, y = _bell(w, force * squeeze(b - DOWN * w))
    rim = w ** 9
    r = r + rim * 0.014 * np.cos(16.0 * th) + w ** 6 * 0.018 * np.sin(5.0 * th + 1.7 * time)
    y = y - rim * 0.032 * np.cos(16.0 * th) + w ** 6 * 0.022 * np.sin(3.0 * th - 1.3 * time)
    p = np.stack(np.broadcast_arrays(r * np.cos(th), y, r * np.sin(th)), -1)
    p[N // 2 + 1:] -= _normals(p[:N // 2 + 1])[::-1][1:] * ((0.17 * (1.0 - w ** 2) ** 0.8 + 0.022 * np.sqrt(1.0 - w ** 6))[N // 2 + 1:, :, None])
    bell = p.astype(np.float32)

    l = x[:, :, None]                                                                                # rows x strands x round
    k = np.arange(TENTACLES + ARMS)[None, :, None]
    arm = k >= TENTACLES
    R = [_RAND[None, :, i, None] for i in range(5)]
    at = np.where(arm, (k - TENTACLES) / ARMS, (k + 0.5) / TENTACLES) * 2.0 * math.pi
    r1, y1 = _bell(np.float32(1.0), force * squeeze(b - DOWN - TRAIL * l))                          # where the rim was
    r0, y0 = _bell(np.float32(1.0), force * squeeze(b - DOWN))
    long_ = np.where(arm, 0.80 * length, length * (0.72 + 0.45 * R[0]))
    out = np.where(arm, 0.13 + 0.17 * l, r1 * (0.985 - 0.050 * (1.0 - l) ** 20) * (1.0 - 0.34 * l))
    lag = 0.17 * force * (surge(b - TRAIL * l) - surge(b))
    down = np.where(arm, 0.42, y0 + 0.5 * (y1 - y0) * l + (0.030 - 0.032 * np.cos(16.0 * at)) * (1.0 - l) ** 12) - l * long_ + lag
    phase = 6.2832 * R[1]
    amp = l ** 1.3 * np.where(arm, 0.13, 0.20)
    sx = amp * np.sin(1.15 * time - 4.2 * l + phase) + 0.26 * l ** 1.6 * np.sin(0.43 * time - 1.2 * l)
    sz = amp * np.sin(0.93 * time - 3.6 * l + phase * 1.7 + 1.0) + 0.20 * l ** 1.6 * np.cos(0.37 * time - 1.0 * l)
    sx = sx + 0.040 * ripple * l ** 0.6 * np.sin(24.0 * l - 21.0 * time + phase)
    cx, cz = out * np.cos(at) + sx, out * np.sin(at) + sz
    a = np.arange(ROUND)[None, None, :] * (2.0 * math.pi / ROUND)
    c, s = np.cos(a), np.sin(a)
    # a tentacle is a thread; an arm a ribbon whose edges are too long for it, so they ruffle
    thread = 0.0175 * (1.0 - 0.72 * l) * np.where(l > 0.996, 0.05, 1.0)
    wide = 0.21 * np.clip(np.sin(math.pi * np.clip(0.10 + 0.90 * l, 0.0, 1.0)), 0.0, 1.0) ** 0.7 + 0.004
    frill = c * np.abs(c) * wide * (0.55 * np.sin(30.0 * l + 3.0 * np.sign(c) - 2.6 * time + phase) + 0.3 * np.sin(17.0 * l + 1.4 * time + phase))
    e1, e2 = np.where(arm, wide * c, thread * c), np.where(arm, 0.010 * s + frill, thread * s)
    q = np.stack(np.broadcast_arrays(cx - e1 * np.sin(at) + e2 * np.cos(at), down + np.where(arm, 0.25 * np.abs(frill), 0.0),
                                     cz + e1 * np.cos(at) + e2 * np.sin(at)), -1)
    rows = q.shape[0]
    n = np.cross(np.roll(q, -1, 2) - np.roll(q, 1, 2), np.gradient(q, axis=0))
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)
    points = np.concatenate([bell, q.reshape(rows, N, 3).astype(np.float32)])
    return points, np.concatenate([_normals(bell), n.reshape(rows, N, 3)]).astype(np.float32)


def _normals(p: np.ndarray) -> np.ndarray:
    """A bell's normals, out of its crown; ``p`` rows down it x columns round it."""
    n = np.cross(np.roll(p, -1, 1) - np.roll(p, 1, 1), np.gradient(p, axis=0))
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)
    if n[1, :, 1].mean() < 0:
        n = -n
    for end, beside in ((0, 1), (-1, -2)):                                                          # a crown is one point
        if np.ptp(p[end], axis=0).max() < 1e-3:
            m = n[beside].mean(0)
            n[end] = m / max(np.linalg.norm(m), 1e-9)
    return n


def tree(p: np.ndarray) -> np.ndarray:
    return boxes(np.stack([p[_IU, _IV], p[_IU + 1, _IV], p[_IU, _NEXT], p[_IU + 1, _NEXT]]), _IU, _IV)


# ----------------------------------------------------------------------------- the picture

_TRACE_FS = """#version 330
out vec4 o_colour;
uniform sampler2D u_boxes, u_points, u_normals, u_film;
uniform vec2 u_size;
uniform mat3 u_turn;                    // world = u_turn * animal * u_scale
uniform float u_roll;
uniform vec2 u_pan;
uniform vec3 u_eye, u_to, u_at, u_neon_a, u_neon_b, u_lamp_a, u_lamp_b, u_band_colour;
uniform float u_lens, u_film_on, u_film_nm, u_film_vary, u_film_flow, u_dark, u_neon, u_flash, u_sweep, u_lines, u_time,
              u_slats, u_fill, u_ripple, u_climb, u_heart, u_rays, u_scale;
uniform vec3 u_run[4];                  // the kick's rings: where (0 the crown, 1 the rim, on down the strands), how bright, how far the film moves
uniform vec3 u_band;                    // the voice's light on the strands: where, how bright, how long
uniform vec3 u_glint[6];                // plankton that flashes: where in the picture, how bright
uniform vec3 u_w[@N@ * 4];
uniform float u_ior[@N@ * 4];
const int COLOURS = @N@, N = 256, LEAVES = 2 * N * N, TENTACLES = 26;
const float PI = 3.14159265;

//TREE//

vec3 point(int u, int v) { return texelFetch(u_points, ivec2(v, u), 0).xyz; }
int beside(int u, int v) { return u <= N ? (v + 1) % N : ((v & ~7) | ((v + 1) & 7)); }

//TRACE//

//NOISE//

//FILM//

vec3 normalAt(vec2 g) {
    int u = int(g.x), v = int(g.y) & (N - 1), o = beside(u, v);
    vec2 f = fract(g);
    vec3 a = mix(texelFetch(u_normals, ivec2(v, u), 0).xyz, texelFetch(u_normals, ivec2(o, u), 0).xyz, f.y);
    vec3 b = mix(texelFetch(u_normals, ivec2(v, u + 1), 0).xyz, texelFetch(u_normals, ivec2(o, u + 1), 0).xyz, f.y);
    return normalize(mix(a, b, f.x));
}

bool strand(vec2 g) { return g.x > float(N) + 0.5; }
float down(vec2 g) { return 1.0 - abs(2.0 * g.x / float(N) - 1.0); }       // of the bell: 0 the crown, 1 the rim

// ---------------------------------------------------------------- the water

float caustic(vec2 p, float t) {
    p += 0.35 * vec2(sin(p.y * 1.7 + t), cos(p.x * 1.9 - 0.8 * t));
    float a = 1.0 - abs(sin(p.x * 2.1 + 1.2 * sin(p.y * 1.3 + 0.6 * t))), b = 1.0 - abs(sin(p.y * 2.3 + 1.2 * sin(p.x * 1.5 - 0.7 * t)));
    return pow(a, 5.0) + pow(b, 5.0) + 2.0 * pow(a * b, 3.0);
}

vec3 water(vec3 d) {
    vec3 c = mix(vec3(0.0005, 0.0018, 0.006), vec3(0.0015, 0.013, 0.030), smoothstep(-0.55, 0.40, d.y));
    c += vec3(0.006, 0.080, 0.140) * pow(smoothstep(0.02, 0.90, d.y), 2.2);
    if (d.y > 0.18) c += vec3(0.30, 0.85, 0.95) * caustic(d.xz / d.y * 1.5 + vec2(0.0, 0.05 * u_time), 0.9 * u_time) * smoothstep(0.24, 0.80, d.y) * (0.10 + 0.6 * u_flash);
    return c;
}

// what the glass sees: the water, and the lamps that make it shine as metal does
vec3 studio(vec3 d) {
    vec3 c = vec3(0.0);
    c += u_lamp_a * 1.9 * lamp(d, normalize(vec3(-0.80, 0.50, 0.40)), vec3(0, 1, 0), vec2(0.10, 0.80), 0.55);
    c += u_lamp_b * 1.5 * lamp(d, normalize(vec3(0.92, 0.20, 0.25)), vec3(0, 1, 0), vec2(0.05, 0.90), 0.45);
    c += vec3(0.85, 1.0, 1.0) * 2.0 * lamp(d, normalize(vec3(0.10, 0.95, 0.30)), vec3(0, 0, 1), vec2(0.70, 0.10), 0.45);
    c += vec3(0.9, 1.0, 1.0) * 5.0 * lamp(d, normalize(vec3(-0.55, 0.80, 0.25)), vec3(0, 0, 1), vec2(0.60, 0.015), 0.03);
    c += mix(u_lamp_a, u_lamp_b, 0.5) * 0.7 * lamp(d, normalize(vec3(-0.25, -0.50, 0.80)), vec3(0, 1, 0), vec2(0.7, 0.05), 0.35);
    c += u_lamp_b * 4.0 * lamp(d, normalize(vec3(-0.62, 0.30, -0.80)), vec3(0, 1, 0), vec2(0.03, 0.75), 0.10);
    c += u_lamp_a * 4.0 * lamp(d, normalize(vec3(0.55, -0.10, -0.85)), vec3(0, 1, 0), vec2(0.03, 0.80), 0.10);
    c += vec3(0.8, 1.0, 1.0) * 2.6 * lamp(d, normalize(vec3(0.0, 0.75, -0.70)), vec3(1, 0, 0), vec2(0.03, 0.80), 0.06);
    c += vec3(1.0) * u_flash * 14.0 * lamp(d, normalize(vec3(mix(-1.3, 1.3, u_sweep), 0.35, 0.80)), vec3(0, 1, 0), vec2(0.10, 1.6), 0.10);
    float slats = 0.5 + 0.5 * sin(dot(d, vec3(14.0, 23.0, 8.0)) + 2.8 * sin(dot(d, vec3(2.0, -3.0, 4.0)) + 0.5 * u_time));
    return c * mix(1.0, 0.12 + 1.5 * slats * slats, u_slats) + water(d) * 0.8 + u_fill * (0.65 + 0.35 * d.y);
}

// ---------------------------------------------------------------- the animal

float ring(float q) {                                                      // the kick's light where q is
    float sum = 0.0;
    for (int i = 0; i < 4; i++) { float d = (q - u_run[i].x) / (q > u_run[i].x ? 0.045 : 0.20); sum += u_run[i].y * exp(-d * d); }
    return sum;
}

// the light the bell makes: its rim, the canals that run down it, the four-leaved heart
vec3 glow(vec2 g, float wide) {
    float x = g.x / float(N), w = down(g), th = g.y / float(N) * 2.0 * PI;
    vec3 c = mix(u_neon_a, u_neon_b, 0.5 + 0.5 * sin(2.0 * th + 0.4 * u_time));
    float kick = ring(w), e = abs(x - 0.5) / wide;
    vec3 sum = c * smoothstep(0.020, 0.006, e) / wide * (3.2 + 2.2 * cos(16.0 * th)) * u_neon;
    float canal = abs(fract(th * 16.0 / (2.0 * PI)) - 0.5) * 2.0 * PI / 16.0 * max(sin(1.5 * w), 0.05);
    float line = smoothstep(0.016 * wide, 0.004 * wide, canal) * smoothstep(0.16, 0.40, w) * smoothstep(1.0, 0.92, w);
    if (x > 0.5) {
        sum += u_neon_b * line * (0.35 * u_neon + 5.0 * kick);
        float leaf = (w - 0.30 - 0.085 * cos(4.0 * th)) / 0.022;
        sum += u_band_colour * exp(-leaf * leaf) * (0.25 + 2.6 * u_heart);
    }
    return sum + mix(c, vec3(1.0), 0.08) * kick * (0.16 + 0.42 * smoothstep(0.6, 1.0, w));
}

float grooves(vec2 g) {                                                    // the thin dark lines, down the bell
    float w = down(g), f = abs(fract(g.y / float(N) * 32.0) - 0.5) * 2.0 * PI / 32.0 * max(sin(1.5 * w), 0.03);
    return g.x > 0.5 * float(N) ? 0.0 : smoothstep(0.007, 0.003, f) * u_lines * smoothstep(0.10, 0.30, w);
}

vec3 thrown(vec2 g, float cosine) {
    float w, th, flow;
    if (strand(g)) {
        w = (g.x - float(N) - 1.0) / float(N);
        flow = 0.9 * sin(9.0 * w - 2.0 * u_film_flow + floor(g.y / 8.0)) + 0.4 * sin(g.y * PI / 4.0);
        w += 1.0;
    } else {
        w = down(g); th = g.y / float(N) * 2.0 * PI;
        flow = 0.55 * sin(4.2 * w - 1.3 * u_film_flow + 0.6 * sin(2.0 * th)) + 0.40 * sin(3.0 * th + 2.6 * w + 0.8 * u_film_flow) + 0.60 * w - 0.2
             + 0.15 * sin(19.0 * w + 4.0 * sin(2.0 * th + 0.7 * u_film_flow));
        flow += u_ripple * 0.35 * sin(30.0 * w - 14.0 * u_time);
    }
    float nm = u_film_nm + u_film_vary * flow;
    for (int i = 0; i < 4; i++) { float d = (w - u_run[i].x) / 0.16; nm += u_run[i].z * exp(-d * d); }
    return filmed(nm, cosine);
}

// a strand met by a ray: its light in rgb, how much it hides in a
vec4 thread(Hit h, vec3 rd) {
    vec3 n = normalAt(h.g);
    if (dot(n, rd) > 0.0) n = -n;
    float l = (h.g.x - float(N) - 1.0) / float(N), k = floor(h.g.y / 8.0);
    bool arm = k > float(TENTACLES) - 0.5;
    float face = max(-dot(n, rd), 0.02), q = arm ? 0.55 + 1.6 * l : 1.0 + 1.9 * l;
    vec3 c = mix(u_neon_a, u_neon_b, 0.5 + 0.5 * sin(k * 1.9 + 3.0 * l));
    vec3 col = thrown(h.g, face) * studio(u_turn * reflect(rd, n)) * (arm ? 1.2 : 1.6);
    float b = (q - u_band.x) / u_band.z, sung = u_band.y * exp(-b * b), kick = ring(q);
    float beads = arm ? 1.0 : 0.80 + 0.45 * pow(0.5 + 0.5 * sin(70.0 * l + k), 4.0);
    float edge = arm ? 0.10 + 0.9 * pow(1.0 - face, 2.0) : 0.25 + 0.95 * face * face, round_ = arm ? 1.0 : 0.22 + 0.90 * face * face;
    col += c * beads * edge * (arm ? 0.60 : 0.34) * u_neon * mix(1.0, 0.25, l);
    col += u_band_colour * sung * round_ * (arm ? 0.45 : 2.0) + mix(c, vec3(1.0), 0.15) * kick * round_ * (arm ? 0.35 : 2.2);
    return vec4(col * mix(1.0, 0.55, l), arm ? 0.62 : 0.94);
}

vec3 skin(Hit h, vec3 rd, float wide) {
    vec3 n = normalAt(h.g);
    if (dot(n, rd) > 0.0) n = -n;
    return thrown(h.g, max(-dot(n, rd), 0.02)) * studio(u_turn * reflect(rd, n)) * (1.0 - 0.9 * grooves(h.g)) + glow(h.g, wide);
}

// what is seen of all that lies further on, once a ray is out of the glass it was in
vec3 beyond(vec3 p, vec3 d) {
    vec3 col = vec3(0.0);
    float left = 1.0;
    for (int i = 0; i < 4; i++) {
        Hit h = trace(p, d);
        if (h.t > 1e7) break;
        if (strand(h.g)) { vec4 s = thread(h, d); col += left * s.rgb; left *= 1.0 - s.a; p += d * (h.t + 0.03); }
        else { col += left * skin(h, d, 2.0); left *= 0.45; p += d * (h.t + 2e-3); }
        if (left < 0.05) break;
    }
    return col + left * studio(u_turn * d);
}

vec3 glass(vec3 ro, vec3 rd, Hit h) {
    vec3 p = ro + rd * h.t, n = normalAt(h.g);
    if (dot(n, rd) > 0.0) n = -n;
    vec3 back = thrown(h.g, max(-dot(n, rd), 0.02)), sum = vec3(0.0);
    float dark = 1.0 - 0.92 * grooves(h.g);
    vec3 col = 1.35 * back * studio(u_turn * reflect(rd, n)) * dark + glow(h.g, 1.0);
    int set_ = int(gl_FragCoord.x) % 2 + 2 * (int(gl_FragCoord.y) % 2);
    for (int k = 0; k < COLOURS; k++) {
        float ior = u_ior[set_ * COLOURS + k], left = 1.0;
        vec3 q = p - n * 2e-3, d = refract(rd, n, 1.0 / ior), through = vec3(0.0);
        for (int b = 0; b < 3; b++) {
            Hit w = trace(q, d);
            if (w.t > 1e7) { through += left * studio(u_turn * d); break; }
            if (strand(w.g)) { q += d * (w.t + 0.03); continue; }           // where a strand is rooted in the rim
            left *= exp(-w.t * u_dark);
            vec3 m = normalAt(w.g);
            if (dot(m, d) > 0.0) m = -m;
            vec3 x = q + d * w.t, out_ = refract(d, m, ior);
            float c = max(-dot(m, d), 0.02), f = 1.0;
            through += left * glow(w.g, 1.6);
            if (dot(out_, out_) > 0.5) {
                f = 0.043 + 0.957 * pow(1.0 - max(dot(out_, -m), 0.0), 5.0);
                through += 0.65 * left * (1.0 - f) * (b == 0 ? beyond(x - m * 2e-3, out_) : studio(u_turn * out_)) * (1.0 - 0.6 * grooves(w.g));
            }
            left *= max(f, dot(thrown(w.g, c), vec3(0.333)));
            if (left < 0.02) break;
            q = x + m * 2e-3; d = reflect(d, m);
        }
        sum += through * u_w[set_ * COLOURS + k];
    }
    return col + max(sum, 0.0) * (1.0 - clamp(back, 0.0, 1.0)) * dark;
}

// ---------------------------------------------------------------- the picture

float shafts(vec2 uv) {                                                    // sunlight from above, in rays
    uv += vec2(0.12, 0.10) * u_pan;
    vec2 p = uv - vec2(-0.35, 0.5 * u_size.y / (0.5 * u_size.x) + 1.1);
    float a = atan(p.x, -p.y), n = (0.35 + noise(vec2(a * 6.0 + 0.10 * u_time, 3.0))) * noise(vec2(a * 15.0 - 0.14 * u_time, 9.0)) * 0.8;
    return n * exp(-0.62 * length(p)) * smoothstep(1.4, 0.2, abs(a));
}

vec3 snow(vec2 uv, float cells, float size, float pace, float seed) {      // what drifts in the water falls as we climb
    vec2 p = (uv + u_pan * min(1.6, 9.0 / cells)) * cells + vec2(0.25 * sin(0.3 * u_time + seed), u_climb * pace * cells);
    vec2 i = floor(p);
    vec2 r = vec2(hash(i + seed), hash(i * 1.7 + seed + 4.1)), d = (fract(p) - 0.2 - 0.6 * r) * vec2(1.0, 0.55);   // drawn out as it goes by
    float on = step(0.72, hash(i + seed + 8.8)), a = exp(-dot(d, d) / (size * size * (0.12 + 1.1 * r.x * r.x)));
    vec3 c = mix(vec3(0.16, 0.62, 0.80), mix(u_neon_a, u_neon_b, r.y), 0.20 + 0.6 * u_fill);
    return c * a * on * (0.10 + 1.1 * r.y * r.y * r.y) * (1.0 + 9.0 * u_fill);
}

void main() {
    vec2 uv = (gl_FragCoord.xy - 0.5 * u_size) / (0.5 * u_size.x);
    vec3 f = normalize(u_to - u_eye), r = normalize(cross(f, vec3(0, 1, 0))), u = cross(r, f), r0 = r;
    r = cos(u_roll) * r0 - sin(u_roll) * u; u = sin(u_roll) * r0 + cos(u_roll) * u;
    vec3 rd = normalize(f * u_lens + r * uv.x + u * uv.y);
    vec3 po = (u_eye - u_at) * u_turn / u_scale, pd = rd * u_turn, col = vec3(0.0);
    float left = 1.0;
    for (int i = 0; i < 7; i++) {
        Hit h = trace(po, pd);
        if (h.t > 1e7) break;
        if (strand(h.g)) { vec4 s = thread(h, pd); col += left * s.rgb; left *= 1.0 - s.a; po += pd * (h.t + 0.03); }
        else { col += left * glass(po, pd, h); left = 0.0; }
        if (left < 0.03) { left = 0.0; break; }
    }
    float ray = shafts(uv);
    vec3 sun = vec3(0.09, 0.30, 0.42) * ray * (1.0 + 2.6 * u_flash) * u_rays;
    if (left > 0.0) col += left * (water(rd) + sun + 0.18 * snow(uv, 15.0, 0.050, 0.55, 1.0) + 0.32 * snow(uv, 8.0, 0.045, 0.8, 5.0));
    col += 0.35 * sun * (1.0 - left);
    col += 0.10 * snow(uv, 2.6, 0.085, 1.5, 11.0);                          // some of it is nearer than the animal, and out of focus
    for (int i = 0; i < 6; i++) {
        vec2 d = uv - u_glint[i].xy;
        float star = exp(-dot(d, d) / 0.00028) + 0.45 * exp(-abs(d.x) / 0.046 - abs(d.y) / 0.0034) + 0.45 * exp(-abs(d.y) / 0.046 - abs(d.x) / 0.0034);
        col += mix(vec3(0.7, 1.0, 1.0), u_neon_a, 0.35) * star * u_glint[i].z * 5.0;
    }
    o_colour = vec4(min(max(col, 0.0), vec3(40.0)), 1.0);
}
""".replace("@N@", str(COLOURS))
for _mark, _chunk in (("//TREE//", TREE_GLSL), ("//TRACE//", TRACE_GLSL), ("//NOISE//", NOISE_GLSL), ("//FILM//", FILM_GLSL)):
    _TRACE_FS = _TRACE_FS.replace(_mark, _chunk)


class Jellyfish(Traced):
    def __init__(self, width: int, height: int, supersample: int = 2):
        super().__init__(width, height, _TRACE_FS, 2 * (N + 1), N, 2 * N * N, supersample)

    def render(self, b=0.0, force=1.0, climb=None, turn=0.0, lean=0.20, tip=0.10, length=2.7, size=1.25, film=1.0, film_thickness=280.0,
               film_bands=1.0, film_flow=0.0, dispersion=1.0, dark=5.0, neon=1.0, lines=1.0, slats=0.6, flash=0.0, sweep=0.5,
               fill=0.0, ripple=0.0, heart=0.3, rays=1.0, runs=(), band=(1.5, 0.0, 0.2), band_colour=(1.0, 0.45, 0.8), glints=(),
               neon_a=(0.10, 0.95, 1.0), neon_b=(0.65, 0.25, 1.0), lamp_a=(1.0, 0.96, 0.92), lamp_b=(0.86, 0.93, 1.0),
               time=0.0, bloom=0.30, eye=(0.0, -0.9, 7.0), place=0.62, lens=3.3, to=None, roll=0.0) -> np.ndarray:
        """One picture. ``b`` strokes into the swim, ``force`` how deep a stroke is, ``climb`` how far the
        camera has risen (in half widths of the picture), ``turn``, ``lean`` and ``tip`` the animal's
        attitude (radians), ``place`` the bell's height in the picture. What the music does: ``runs`` (where: 0 the
        crown, 1 the rim, then the strands; how bright; nanometres the film moves), ``band`` (where on the
        strands, how bright, how long), ``heart`` the light inside, ``glints`` (x, y in half widths, how bright),
        ``flash`` with ``sweep`` a lamp that passes, ``fill`` everything alight, ``ripple`` a tremor."""
        runs = [tuple(p) for p in runs][-4:] + [(-9.0, 0.0, 0.0)] * (4 - min(4, len(runs)))
        glints = [tuple(g) for g in glints][-6:] + [(9.0, 9.0, 0.0)] * (6 - min(6, len(glints)))
        w, ior = spectrum(dispersion)
        rot = lambda a, i, j: np.array([[math.cos(a) if p == q and p in (i, j) else float(p == q) if p not in (i, j) or q not in (i, j)  # noqa: E731
                                         else (-math.sin(a) if p == i else math.sin(a)) for q in range(3)] for p in range(3)])
        m = rot(lean, 0, 1) @ rot(tip, 1, 2) @ rot(turn, 2, 0)
        tall = self.H / self.W
        pan = (0.0, 0.0)
        if to is None:
            to = (0.0, -(2.0 * place - 1.0) * tall * eye[2] / lens, 0.0)
        else:                                            # what drifts in the water goes by as the camera turns and moves
            d = np.subtract(to, eye)
            pan = (float(lens * math.atan2(d[0], -d[2]) + 0.25 * eye[0]), float(lens * math.atan2(d[1], math.hypot(d[0], d[2])) + 0.25 * eye[1]))
        values = dict(u_turn=tuple(m.T.ravel()), u_scale=size, u_eye=eye, u_to=to, u_roll=roll, u_pan=pan, u_at=(0.0, 0.20 * force * float(surge(b)), 0.0), u_lens=lens,
                      u_film_on=film, u_film_nm=film_thickness, u_film_vary=110.0 * film_bands, u_film_flow=film_flow, u_dark=dark,
                      u_neon=neon, u_lines=lines, u_slats=slats, u_flash=flash, u_sweep=sweep, u_fill=fill, u_ripple=ripple, u_heart=heart,
                      u_rays=rays, u_run=runs, u_band=band, u_band_colour=tuple(band_colour), u_glint=glints, u_time=time,
                      u_climb=0.8 * b if climb is None else climb, u_neon_a=neon_a, u_neon_b=neon_b, u_lamp_a=lamp_a, u_lamp_b=lamp_b,
                      u_w=w, u_ior=ior)
        points, normals = anatomy(b, force, time, ripple, length)
        with self.ctx:
            self.mesh(points, normals, tree(points))
            return self.draw(values, bloom)
