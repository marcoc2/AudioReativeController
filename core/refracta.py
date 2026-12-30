"""A thick ribbon of dark glass, wound like a shell, turning in a studio: refraction, a thin film's
iridescence, edges of neon. GPU (moderngl), ray traced.

The glass is traced, not faked: a ray enters it (bent by its colour: ``dispersion``), is absorbed on
the way, meets the far side from within, partly leaves and partly bounces on, and what leaves may
meet another fold. That is affordable because the ribbon is one regular grid of points: its tree of
boxes (a BVH) has always the same shape, a level of it is the least and the greatest of the one
below, and it is made anew each frame as the ribbon moves. Nothing is drawn at random, so nothing
flickers.

The film is a layer hundreds of nanometres thick on the glass. The light its two faces throw back
adds up or cancels by colour, thickness and angle; ``film_table`` works that out over the visible
colours and keeps it as a table the shader reads. ``film`` is how strong it is, ``film_thickness``
(nanometres) which colours, ``film_bands`` how much the thickness varies over the piece, so how
many bands cross it.

``Refracta(width, height).render(...)`` -> uint8 H x W x 3.
"""
from __future__ import annotations

import math

import numpy as np

from core.glass import COLOURS, FILM_GLSL, FILM_MAX, NOISE_GLSL, TRACE_GLSL, TREE_GLSL, Traced, film_table, order, spectrum, weights  # noqa: F401
from core.glass import boxes as _tree

NU, NV = 1024, 128                      # cells along the ribbon and round it (powers of two)
_IU, _IV = order(NU, NV)


# ----------------------------------------------------------------------------- the shape

def ribbon(turns=1.7, reach=1.30, dome=1.05, height=1.15, thick=0.14, flare=0.22, tuck=0.30, wave=0.10,
           phase=0.0, lean=0.45, size=1.0) -> np.ndarray:
    """The surface's points, (NU + 1) x NV x 3: a dome's shell wound ``turns`` times down an axis, so
    each turn covers the next. ``dome`` how deep the shell, ``flare`` how far its rim turns out,
    ``tuck`` how near the axis it begins; its ends are drawn out to points at the rim."""
    s = np.linspace(-1.0, 1.0, NU + 1, dtype=np.float32)[:, None]
    th = (np.arange(NV // 2 + 1) * (2.0 * math.pi / NV)).astype(np.float32)
    c = np.cos(th)
    v = (np.sign(c) * np.abs(c) ** 0.8)[None, :]                             # 1 the rim, -1 by the axis
    left = np.clip(1.0 - np.abs(s) ** 2.4, 0.0, 1.0)
    w = 1.0 - (1.0 - v) * 0.5 * left ** 0.8                                 # the points lie on the rim
    a = math.pi * turns * s + phase + 0.25 * w * w                          # swept back towards the rim
    r0 = reach * (0.86 - 0.16 * s - 0.30 * s * s) * (1.0 + 0.10 * np.sin(2.0 * a - 2.0 * phase + 0.9))
    psi = tuck + (1.62 - tuck) * w
    r = r0 * (np.sin(psi) + flare * w ** 5)
    y = dome * r0 * np.cos(psi) + 0.8 * height * s - 0.42 * r0 + wave * np.sin(3.0 * (a - phase) + 1.5 * w) * w * w
    m = np.stack([r * np.cos(a), y, r * np.sin(a)], -1)
    du, dv = np.gradient(m, axis=0), np.empty_like(m)
    dv[:, 1:-1] = m[:, :-2] - m[:, 2:]                                      # towards the rim
    dv[:, 0], dv[:, -1] = m[:, 0] - m[:, 1], m[:, -2] - m[:, -1]
    n = np.cross(dv, du)
    size_n = np.linalg.norm(n, axis=-1, keepdims=True)
    n /= np.maximum(size_n, 1e-12)
    n[0], n[-1] = n[1], n[-2]                                               # the very points have no face
    off = n * (thick * left ** 0.6 * np.sin(th)[None, :] * (1.25 - 0.35 * v))[..., None]
    p = np.concatenate([m + off, (m - off)[:, -2:0:-1]], 1)
    p -= 0.5 * (p.min((0, 1)) + p.max((0, 1)))                              # it turns about its own middle
    k, l = math.cos(lean), math.sin(lean)
    x, y = p[..., 0], p[..., 1]
    return (size * np.stack([x * k + y * l, y * k - x * l, p[..., 2]], -1)).astype(np.float32)


def normals_of(p: np.ndarray) -> np.ndarray:
    du = np.gradient(p, axis=0)
    dv = np.roll(p, -1, 1) - np.roll(p, 1, 1)
    n = np.cross(dv, du)
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)
    mid = p.mean(1, keepdims=True)
    return -n if np.einsum("ijk,ijk->", n, p - mid) < 0 else n


def boxes(p: np.ndarray) -> np.ndarray:
    """The ribbon's tree of boxes (core/glass.py)."""
    return _tree(np.stack([p[_IU, _IV], p[_IU + 1, _IV], p[_IU, (_IV + 1) % NV], p[_IU + 1, (_IV + 1) % NV]]), _IU, _IV)


# ----------------------------------------------------------------------------- the picture

_TRACE_FS = """#version 330
out vec4 o_colour;
uniform sampler2D u_boxes, u_points, u_normals, u_film;
uniform vec2 u_size;
uniform mat3 u_turn;                    // the piece's own turn: world = u_turn * piece
uniform float u_roll;
uniform vec3 u_eye, u_to, u_neon_a, u_neon_b, u_lamp_a, u_lamp_b;
uniform float u_lens, u_floor, u_film_on, u_film_nm, u_film_vary, u_film_flow, u_dispersion, u_dark, u_neon, u_flash,
              u_lines, u_time, u_studio, u_slats, u_fill, u_sweep, u_shiver, u_ripple;
uniform vec3 u_pulse[4];                // the kick's lights running the edge: where (-1..1), how bright, how far the film is moved
uniform vec4 u_bead;                    // the voice's: where, how bright, how long
uniform vec3 u_bead_colour;
uniform vec2 u_glint[6];                // the hats': where along the ribbon, how bright
uniform vec3 u_w[%(N)d * 4];                // what each wavelength adds to the picture
uniform float u_ior[%(N)d * 4];     // four sets, one for each point of a pixel's four
const int N = %(N)d, NU = %(NU)d, NV = %(NV)d;
const int LEAVES = NU * NV;
const float PI = 3.14159265;

//TREE//
vec3 point(int u, int v) { return texelFetch(u_points, ivec2(v, u), 0).xyz; }
int beside(int u, int v) { return (v + 1) %% NV; }

//TRACE//

vec3 normalAt(vec2 g) { return normalize(texture(u_normals, vec2((g.y + 0.5) / float(NV), (g.x + 0.5) / float(NU + 1))).xyz); }

//NOISE//

// the studio, as the glass sees it (world directions)
vec3 studio(vec3 d) {
    vec3 c = vec3(0.010, 0.011, 0.013) * (1.0 + d.y) + u_fill * (0.65 + 0.35 * d.y);
    c += u_lamp_a * 1.9 * lamp(d, normalize(vec3(-0.80, 0.50, 0.40)), vec3(0, 1, 0), vec2(0.10, 0.80), 0.55);
    c += u_lamp_b * 1.5 * lamp(d, normalize(vec3(0.92, 0.20, 0.25)), vec3(0, 1, 0), vec2(0.05, 0.90), 0.45);
    c += vec3(1.0) * 1.7 * lamp(d, normalize(vec3(0.10, 0.95, 0.30)), vec3(0, 0, 1), vec2(0.70, 0.10), 0.45);
    c += vec3(1.0) * 6.0 * lamp(d, normalize(vec3(-0.55, 0.80, 0.25)), vec3(0, 0, 1), vec2(0.60, 0.015), 0.03);
    c += mix(u_lamp_a, u_lamp_b, 0.5) * 0.7 * lamp(d, normalize(vec3(-0.25, -0.50, 0.80)), vec3(0, 1, 0), vec2(0.7, 0.05), 0.35);
    // from behind: what comes through the glass, bent and split by colour
    c += u_lamp_b * 5.0 * lamp(d, normalize(vec3(-0.62, 0.30, -0.80)), vec3(0, 1, 0), vec2(0.03, 0.75), 0.10);
    c += u_lamp_a * 5.0 * lamp(d, normalize(vec3(0.55, -0.10, -0.85)), vec3(0, 1, 0), vec2(0.03, 0.80), 0.10);
    c += vec3(1.0) * 3.0 * lamp(d, normalize(vec3(0.0, 0.75, -0.70)), vec3(1, 0, 0), vec2(0.03, 0.80), 0.06);
    c += u_lamp_a * 2.2 * lamp(d, normalize(vec3(0.10, -0.85, -0.30)), vec3(0, 0, 1), vec2(0.60, 0.05), 0.12);
    c += vec3(1.0) * u_flash * 14.0 * lamp(d, normalize(vec3(mix(-1.3, 1.3, u_sweep), 0.35, 0.80)), vec3(0, 1, 0), vec2(0.10, 1.6), 0.10);
    // cloths are lit through slats: across a curved wall of glass they run as stripes
    float slats = 0.5 + 0.5 * sin(dot(d, vec3(14.0, 23.0, 8.0)) + 2.8 * sin(dot(d, vec3(2.0, -3.0, 4.0))));
    return c * mix(1.0, 0.12 + 1.5 * slats * slats, u_slats) * u_studio;
}

float across(vec2 g) { return g.y / float(NV) * 2.0 * PI; }              // 0 the outer edge, PI the inner

vec3 edgeLight(float s, vec3 c) {                                         // what the music sends along the edge
    vec3 sum = vec3(0.0);
    for (int i = 0; i < 4; i++) {
        float d = (s - u_pulse[i].x) / (s > u_pulse[i].x ? 0.045 : 0.22);     // a head, and a tail behind it
        sum += mix(c, vec3(1.0), 0.30) * u_pulse[i].y * exp(-d * d) * 15.0;
    }
    float b = (s - u_bead.x) / u_bead.z;
    return sum + mix(u_bead_colour, vec3(1.0), 0.10) * u_bead.y * exp(-b * b) * 10.0;
}

// the neon along the edges: brighter in some stretches than in others
vec3 neon(vec2 g, float wide) {
    float s = g.x / float(NU) * 2.0 - 1.0, a = across(g), e = min(a, 2.0 * PI - a);
    float line = smoothstep(0.24, 0.10, e / wide) / wide, run = 0.5 + 0.5 * sin(s * 5.2 + u_time * 0.35 + 0.8);
    vec3 c = mix(u_neon_a, u_neon_b, smoothstep(0.25, 0.85, 0.5 + 0.5 * sin(s * 3.4 + 2.0 + u_time * 0.2)));
    return mix(c, vec3(1.0), 0.18 * smoothstep(0.6, 1.0, run)) * line * (0.12 + 0.88 * run * run) * smoothstep(1.0, 0.93, abs(s)) * u_neon * 6.0
         + line * edgeLight(s, c);
}

// the thin dark lines that follow the blade: six on each side
float lines(vec2 g) {
    float a = across(g), v = cos(a), s = g.x / float(NU);
    float q = (v + 0.55) / 1.36 * 6.0, i = floor(q);
    if (i < 0.0 || i > 5.0) return 0.0;
    float w = 0.030 + 0.020 * sin(s * 9.0 + i * 1.7) + 0.03 * abs(u_shiver);
    float swing = u_shiver * 0.40 * sin(s * (28.0 + 5.0 * i)) * sin(u_time * (52.0 + 7.0 * i));   // plucked strings
    return smoothstep(w, w * 0.35, abs(fract(q) - 0.5 - swing)) * u_lines * smoothstep(0.0, 0.12, s) * smoothstep(1.0, 0.88, s);
}

vec3 glints(vec2 g) {                                                     // six sparks across the blade, on its lines
    float s = g.x / float(NU) * 2.0 - 1.0, q = (cos(across(g)) + 0.55) / 1.36 * 6.0, sum = 0.0;
    if (q < 0.0 || q > 6.0) return vec3(0.0);
    for (int i = 0; i < 6; i++) {
        vec2 d = vec2((s - u_glint[i].x) / 0.0045, (fract(q) - 0.5) / 0.11);
        sum += u_glint[i].y * exp(-dot(d, d));
    }
    return vec3(1.0, 0.98, 0.94) * sum * 16.0;
}

//FILM//

// how much of a light the film and the glass under it throw back
vec3 thrown(vec2 g, float cosine) {
    float s = g.x / float(NU) * 2.0 - 1.0, v = cos(across(g)), side = sin(across(g)) > 0.0 ? 1.0 : -1.0;
    float flow = 0.60 * sin(3.1 * s + 1.3 * v + u_film_flow) + 0.40 * sin(5.3 * s - 2.4 * v * side + 1.7 - 0.7 * u_film_flow)
               + 0.55 * v - 0.5 * s * s
               + 0.16 * sin(17.0 * v + 5.0 * sin(3.0 * s + 0.8 * u_film_flow) + side) * (0.5 + 0.5 * sin(4.0 * s + 2.0 * v));                                 // thin at the points, thick in the folds
    flow += u_ripple * 0.35 * sin(34.0 * s + 6.0 * v - 14.0 * u_time);
    float nm = u_film_nm + u_film_vary * flow;
    for (int i = 0; i < 4; i++) { float d = (s - u_pulse[i].x) / 0.16; nm += u_pulse[i].z * exp(-d * d); }
    return filmed(nm, cosine);
}

// a fold met by a ray that has already been bent or thrown back: its skin alone
vec3 skin(Hit h, vec3 rd, float wide) {
    vec3 n = normalAt(h.g);
    if (dot(n, rd) > 0.0) n = -n;
    return thrown(h.g, max(-dot(n, rd), 0.02)) * studio(u_turn * reflect(rd, n)) * (1.0 - 0.9 * lines(h.g)) + neon(h.g, wide) + glints(h.g);
}

vec3 outside(vec3 p, vec3 d) {
    Hit h = trace(p, d);
    return h.t < 1e7 ? skin(h, d, 2.2) : studio(u_turn * d);
}

// the light that comes from the glass at a hit, in all
vec3 glass(vec3 ro, vec3 rd, Hit h) {
    vec3 p = ro + rd * h.t, n = normalAt(h.g);
    if (dot(n, rd) > 0.0) n = -n;
    vec3 back = thrown(h.g, max(-dot(n, rd), 0.02));
    float dark = 1.0 - 0.92 * lines(h.g);
    vec3 col = back * outside(p + n * 2e-3, reflect(rd, n)) * dark + neon(h.g, 1.0) + glints(h.g), sum = vec3(0.0);
    int set_ = int(gl_FragCoord.x) %% 2 + 2 * (int(gl_FragCoord.y) %% 2);
    for (int k = 0; k < N; k++) {                                         // each colour goes its own way
        float ior = u_ior[set_ * N + k], light = 0.0, left = 1.0;
        vec3 q = p - n * 2e-3, d = refract(rd, n, 1.0 / ior), through = vec3(0.0);
        for (int b = 0; b < 3; b++) {
            Hit w = trace(q, d);
            if (w.t > 1e7) { through += left * studio(u_turn * d); break; }
            left *= exp(-w.t * u_dark);
            vec3 m = normalAt(w.g);
            if (dot(m, d) > 0.0) m = -m;
            vec3 x = q + d * w.t, out_ = refract(d, m, ior);
            float c = max(-dot(m, d), 0.0), f = 1.0;
            through += left * neon(w.g, 2.6) * 1.1;
            if (dot(out_, out_) > 0.5) {
                f = 0.043 + 0.957 * pow(1.0 - max(dot(out_, -m), 0.0), 5.0);
                through += left * (1.0 - f) * outside(x - m * 2e-3, out_) * (1.0 - 0.6 * lines(w.g));
            }
            left *= max(f, dot(thrown(w.g, max(c, 0.02)), vec3(0.333)));
            if (left < 0.01) break;
            q = x + m * 2e-3; d = reflect(d, m);
        }
        sum += through * u_w[set_ * N + k];
    }
    return col + max(sum, 0.0) * (1.0 - clamp(back, 0.0, 1.0)) * dark;
}

vec3 wall(vec3 p) {
    float n = fbm(p.xy * vec2(1.5, 1.1) + 3.0), stain = smoothstep(0.42, 0.75, fbm(p.xy * vec2(2.6, 0.9) + 20.0));
    float grain = fbm(p.xy * 14.0);
    vec3 c = vec3(0.030, 0.031, 0.034) * (0.45 + 1.1 * n) * (1.0 - 0.45 * stain) * (0.80 + 0.40 * grain);
    float light = exp(-dot(p.xy - vec2(0.0, 0.5), p.xy - vec2(0.0, 0.5)) * 0.10);
    return c * (0.25 + 1.5 * light) * smoothstep(u_floor - 0.02, u_floor + 0.35, p.y + 0.12);
}

vec3 seen(vec3 ro, vec3 rd, bool floor_) {                                 // world space
    vec3 po = ro * u_turn, pd = rd * u_turn;                             // into the piece's (its turn undone)
    Hit h = trace(po, pd);
    if (h.t < 1e7) return floor_ ? skin(h, pd, 2.0) : glass(po, pd, h);
    if (rd.z < -1e-3) return wall(ro + rd * ((-3.2 - ro.z) / rd.z));
    return vec3(0.0);
}

void main() {
    vec2 uv = (gl_FragCoord.xy - 0.5 * u_size) / (0.5 * u_size.x);
    vec3 f = normalize(u_to - u_eye), r = normalize(cross(f, vec3(0, 1, 0))), u = cross(r, f), r0 = r;
    r = cos(u_roll) * r0 - sin(u_roll) * u; u = sin(u_roll) * r0 + cos(u_roll) * u;
    vec3 rd = normalize(f * u_lens + r * uv.x + u * uv.y), col;
    float down = rd.y < -1e-4 ? (u_floor - u_eye.y) / rd.y : 1e8;
    vec3 fp = u_eye + rd * down;
    Hit h = trace(u_eye * u_turn, rd * u_turn);
    if (h.t < min(down, 1e7)) col = glass(u_eye * u_turn, rd * u_turn, h);
    else if (fp.z > -3.2 && down < 1e7) {                                 // the floor: wet in places
        float wet = smoothstep(0.36, 0.62, fbm(fp.xz * vec2(0.9, 1.7) + 7.0)), grain = fbm(fp.xz * 11.0);
        vec2 slope = vec2(noise(fp.xz * 2.2) - 0.5, noise(fp.xz * vec2(1.3, 3.1) + 9.0) - 0.5) * vec2(0.05, 0.10);
        vec3 sum = vec3(0.0);
        for (int i = 0; i < 24; i++) {                                    // a rough floor smears towards the eye
            float a = float(i) * 2.39996 + 6.2832 * hash(gl_FragCoord.xy * 0.37), k = sqrt((float(i) + 0.5) / 24.0);
            vec3 n = normalize(vec3(slope.x + k * cos(a) * 0.10, 1.0, slope.y + k * sin(a) * 0.26 + 0.09));
            sum += min(seen(fp + vec3(0, 1e-3, 0), reflect(rd, n), true), vec3(1.6)) / 24.0;
        }
        float g = 0.06 + 0.94 * pow(1.0 - max(-rd.y, 0.0), 4.0);
        col = vec3(0.016, 0.017, 0.019) * (0.4 + grain) * exp(-dot(fp.xz, fp.xz) * 0.10) + sum * g * mix(0.30, 0.95, wet);
    } else col = wall(u_eye + rd * ((-3.2 - u_eye.z) / rd.z));
    o_colour = vec4(min(max(col, 0.0), vec3(40.0)), 1.0);
}
""" % {"N": COLOURS, "NU": NU, "NV": NV, "MAX": FILM_MAX}
for _mark, _chunk in (("//TREE//", TREE_GLSL), ("//TRACE//", TRACE_GLSL), ("//NOISE//", NOISE_GLSL), ("//FILM//", FILM_GLSL)):
    _TRACE_FS = _TRACE_FS.replace(_mark, _chunk)


class Refracta(Traced):
    def __init__(self, width: int, height: int, supersample: int = 2):
        super().__init__(width, height, _TRACE_FS, NU + 1, NV, NU * NV, supersample)
        self._made = None

    def _shape(self, shape: dict) -> None:
        key = tuple(sorted(shape.items()))
        if key != self._made:
            p = ribbon(**shape)
            self.mesh(p, normals_of(p), boxes(p))
            self._made = key

    def render(self, turn=0.0, tilt=0.12, shape=None, film=1.0, film_thickness=280.0, film_bands=1.0, film_flow=0.0,
               dispersion=1.0, dark=2.0, neon=1.0, lines=1.0, slats=0.75, flash=0.0, bloom=0.22, studio=1.0, time=0.0,
               pulses=(), bead=(0.0, 0.0, 0.1), bead_colour=(1.0, 1.0, 1.0), glints=(), sweep=0.5, fill=0.0,
               shiver=0.0, ripple=0.0, neon_a=(0.22, 1.0, 0.16), neon_b=(0.16, 0.42, 1.0), lamp_a=(1.0, 0.96, 0.92), lamp_b=(0.86, 0.93, 1.0),
               eye=(0.0, 0.15, 7.0), to=None, lens=3.3, roll=0.0, floor=-1.85) -> np.ndarray:
        """One picture. ``turn`` the piece's turn (radians) about the upright; ``dark`` how fast the
        glass absorbs light. What the music does: ``pulses`` (where -1..1, how bright, nanometres the film
        is moved there) run along the edge, ``bead`` (where, how bright, how long) sits on it, ``glints``
        (where, how bright) are sparks across the blade, ``flash`` with ``sweep`` (0..1) is a lamp that
        passes, ``fill`` lights the film everywhere, ``shiver`` swings the dark lines, ``ripple`` the film."""
        pulses = [tuple(p) for p in pulses][-4:] + [(9.0, 0.0, 0.0)] * (4 - min(4, len(pulses)))
        glints = [tuple(g) for g in glints][-6:] + [(9.0, 0.0)] * (6 - min(6, len(glints)))
        to = to or (0.0, -0.2 + 0.75 * max(self.H / self.W - 1.18, 0.0), 0.0)      # a tall picture sees more floor
        w, ior = spectrum(dispersion)
        c, s, k, h = math.cos(turn), math.sin(turn), math.cos(tilt), math.sin(tilt)
        m = np.array([[1, 0, 0], [0, k, -h], [0, h, k]]) @ np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
        values = dict(u_turn=tuple(m.T.ravel()), u_eye=eye, u_to=to, u_roll=roll,
                      u_lens=lens, u_floor=floor, u_film_on=film, u_film_nm=film_thickness, u_film_vary=110.0 * film_bands,
                      u_film_flow=film_flow, u_dispersion=dispersion, u_dark=dark, u_neon=neon, u_flash=flash, u_lines=lines,
                      u_time=time, u_studio=studio, u_pulse=pulses, u_glint=glints, u_bead=(*bead, 0.0), u_bead_colour=tuple(bead_colour),
                      u_sweep=sweep, u_fill=fill, u_shiver=shiver, u_ripple=ripple, u_slats=slats, u_neon_a=neon_a, u_neon_b=neon_b, u_lamp_a=lamp_a, u_lamp_b=lamp_b,
                      u_w=w, u_ior=ior)
        with self.ctx:
            self._shape(shape or {})
            return self.draw(values, bloom)
