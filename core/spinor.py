"""A spinor: a core that turns for ever, held by six cables that never tangle. GPU (moderngl), ray traced.

After one turn of the core the cables are twisted, after the second they are as they were. No physics: the
space round the core is an onion of shells, each turned as a whole by ``shell``. The innermost turns with
the core, the outermost stands still. As a shell only turns, two cables are never nearer on it than they were.

``cables`` makes all the points of an instant; ``Spinor(width, height).render(...)`` -> uint8 H x W x 3.
"""
from __future__ import annotations

import math

import numpy as np

from core.glass import COLOURS, FILM_GLSL, NOISE_GLSL, TRACE_GLSL, TREE_GLSL, Traced, boxes, order, spectrum

CABLES, RINGS = 6, 32                   # cables, and the rings on one
ALONG, ROUND = 16 * RINGS, 32           # cells along a cable and round it
SLOTS = 8                               # the tree halves evenly, so it has room for eight cables: two are a point
CORE = 0.17                             # the core's radius (half widths of the picture, at the core's distance)
PITCH = 0.305                           # from one ring to the next
TUBE, RING = 0.074, 0.098               # their radii
WAVE = 0.26                             # how long a swelling is that runs out along them

# up, down, and four across: as the reference holds them
WAYS = np.array([[0, 1, 0], [0, -1, 0], [1, 0, 1], [-1, 0, -1], [1, 0, -1], [-1, 0, 1]], float)
WAYS /= np.linalg.norm(WAYS, axis=1, keepdims=True)

AXIS = (1.0, 0.0, 1.0)                  # what the core turns round

# one ring and the tube before it: how far along (0..1), how far out from the tube to the ring (0..1),
# and how far the wall there faces along the cable (degrees; its ends are rounded)
_PROFILE = np.array([[0.00, 0, 0], [0.12, 0, 0], [0.24, 0, 0], [0.36, 0, 0], [0.425, 0, 0], [0.427, 0.35, -85], [0.440, 0.72, -58], [0.468, 0.93, -28],
                     [0.505, 1.0, 0], [0.64, 1.0, 0], [0.78, 1.0, 0], [0.915, 1.0, 0], [0.952, 0.93, 28], [0.980, 0.72, 58], [0.993, 0.35, 85], [0.995, 0, 0]])


def _spin(axis, angle):
    """Rotation matrices round ``axis`` by each of ``angle`` (Rodrigues)."""
    x, y, z = np.asarray(axis, float) / np.linalg.norm(axis)
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    a = np.asarray(angle, float)[..., None, None]
    return np.eye(3) + np.sin(a) * k + (1.0 - np.cos(a)) * (k @ k)


def shell(depth, turn, axis=AXIS, over=(0.0, 1.0, 0.0)):
    """How the shell at ``depth`` (0 the core, 1 where nothing moves) is turned, ``turn`` turns of the core in.

    The core turns round ``axis``; going out, that axis tips over (round ``over``) until it is upside down,
    where the turn and the half turns that carry it cancel. Back where it began after two turns, not after one."""
    a = math.pi * turn
    return _spin(axis, a) @ _spin(over, math.pi * np.asarray(depth, float)) @ _spin(axis, a) @ _spin(over, -math.pi)


def depth_at(r, reach=1.65):
    """Which shell is ``r`` from the middle. It starts and ends as gently as it can: of the curves tried
    (cubic, quintic, sine; several starts and powers) this one bends the cables least at their tightest."""
    x = np.clip(np.asarray(r, float) / reach, 0.0, 1.0)
    return x - np.sin(2.0 * math.pi * x) / (2.0 * math.pi)


def paths(turn=0.0, reach=1.65, axis=AXIS, count=900, far=9.0):
    """The cables' middle lines, CABLES x count x 3, and how each shell they cross is turned."""
    r = 0.6 * CORE + (far - 0.6 * CORE) * np.linspace(0.0, 1.0, count) ** 1.8
    m = shell(depth_at(r, reach), turn, axis)
    return np.einsum("nij,cj,n->cni", m, WAYS, r), m


def cables(turn=0.0, reach=1.65, axis=AXIS, slide=0.0, waves=()):
    """Points and normals, (ALONG + 1) x (SLOTS * ROUND) x 3. The rings are evenly spaced along each cable,
    whatever its bends; ``slide`` moves them out, in rings. ``waves``: (how far along, how strong), where they swell."""
    line, m = paths(turn, reach, axis)
    step = np.linalg.norm(np.diff(line, axis=1), axis=-1)
    gone = np.concatenate([np.zeros((CABLES, 1)), np.cumsum(step, 1)], 1)                           # how far along each point is
    x = (np.arange(ALONG + 1) // 16 + _PROFILE[np.arange(ALONG + 1) % 16, 0])
    out = _PROFILE[np.arange(ALONG + 1) % 16, 1]
    s = np.maximum((x - 1.0 + slide % 1.0) * PITCH, 0.0)
    radius = TUBE + (RING - TUBE) * out
    radius = radius * (1.0 + (0.10 + 0.32 * out) * sum((h * np.exp(-((s - w) / WAVE) ** 2) for w, h in waves), np.zeros_like(s)))
    way = np.einsum("nij,cj->cni", m, WAYS)                                                         # straight out, as its shell is turned
    side = np.einsum("nij,cj->cni", m, _across())
    tangent = np.gradient(line, axis=1)
    tangent /= np.linalg.norm(tangent, axis=-1, keepdims=True)
    # the frame that came with the shell, tipped the least that lays it across the cable
    axis_ = way + tangent
    side = side - axis_ * ((side * axis_).sum(-1) / (1.0 + (way * tangent).sum(-1)))[..., None]
    at = lambda a: np.stack([np.stack([np.interp(s, gone[c], a[c, :, i]) for i in range(3)], -1) for c in range(CABLES)])     # noqa: E731
    p, t, e = at(line), at(tangent), at(side)
    t /= np.linalg.norm(t, axis=-1, keepdims=True)
    e -= t * (e * t).sum(-1, keepdims=True)
    e /= np.linalg.norm(e, axis=-1, keepdims=True)
    f = np.cross(t, e)
    a = np.arange(ROUND) * (2.0 * math.pi / ROUND)
    round_ = e[:, :, None] * np.cos(a)[None, None, :, None] + f[:, :, None] * np.sin(a)[None, None, :, None]
    faces = np.radians(_PROFILE[np.arange(ALONG + 1) % 16, 2])[None, :, None, None]
    n = round_ * np.cos(faces) + t[:, :, None] * np.sin(faces)
    q = p[:, :, None] + round_ * radius[None, :, None, None]
    points, normals = (np.zeros((ALONG + 1, SLOTS * ROUND, 3), np.float32) for _ in range(2))
    points[:, :CABLES * ROUND] = q.transpose(1, 0, 2, 3).reshape(ALONG + 1, -1, 3)
    normals[:, :CABLES * ROUND] = n.transpose(1, 0, 2, 3).reshape(ALONG + 1, -1, 3)
    return points, normals


def _across():
    """A direction square to each cable's way."""
    e = np.cross(WAYS, [0.0, 0.0, 1.0])
    return e / np.linalg.norm(e, axis=1, keepdims=True)


_IU, _IV = (np.concatenate([a + k * ROUND * i for k in range(SLOTS)]) for i, a in enumerate(order(ALONG, ROUND)))
_NEXT = (_IV & ~(ROUND - 1)) | ((_IV + 1) & (ROUND - 1))


def tree(p: np.ndarray) -> np.ndarray:
    return boxes(np.stack([p[_IU, _IV], p[_IU + 1, _IV], p[_IU, _NEXT], p[_IU + 1, _NEXT]]), _IU, _IV)


# ----------------------------------------------------------------------------- the picture

_TRACE_FS = """#version 330
out vec4 o_colour;
uniform sampler2D u_boxes, u_points, u_normals, u_film;
uniform vec2 u_size;
uniform float u_roll;
uniform vec3 u_eye, u_to, u_lamp_a, u_lamp_b, u_spark, u_core;
uniform float u_place, u_core_size, u_fill, u_lens, u_film_on, u_film_nm, u_film_vary, u_film_flow, u_dark, u_split;
uniform vec3 u_play[@CABLES@ * @RINGS@];   // the light in each ring: what its cable plays, a ring a moment ago
uniform vec2 u_wave[4];                 // the kick's swellings: how far along the cables, how strong
uniform vec3 u_glint[6];                // sparks on the rings' edges: where in the picture, how bright
uniform vec3 u_w[@N@ * 4];
uniform float u_ior[@N@ * 4];
const int COLOURS = @N@, ALONG = @ALONG@, ROUND = @ROUND@, LEAVES = @SLOTS@ * ALONG * ROUND;
const float PITCH = @PITCH@, WAVE = @WAVE@, CORE = @CORE@, TUBE = @TUBE@, RING = @RING@, PI = 3.14159265;

//TREE//

vec3 point(int u, int v) { return texelFetch(u_points, ivec2(v, u), 0).xyz; }
int beside(int u, int v) { return (v & ~(ROUND - 1)) | ((v + 1) & (ROUND - 1)); }

//TRACE//

//NOISE//

//FILM//

vec3 normalAt(vec2 g) {
    int u = int(g.x), v = int(g.y), o = beside(u, v);
    vec2 f = fract(g);
    vec3 a = mix(texelFetch(u_normals, ivec2(v, u), 0).xyz, texelFetch(u_normals, ivec2(o, u), 0).xyz, f.y);
    vec3 b = mix(texelFetch(u_normals, ivec2(v, u + 1), 0).xyz, texelFetch(u_normals, ivec2(o, u + 1), 0).xyz, f.y);
    return normalize(mix(a, b, f.x));
}

// which way the cable runs where g is: square to two of its normals, a quarter of the way round from each other
vec3 along(vec2 g) {
    float k = mod(g.x, 16.0), base = g.x - k;
    k = k < 4.5 ? min(k, 3.9) : clamp(k, 8.0, 10.9);                        // where the wall is straight
    int v = int(g.y), o = (v & ~(ROUND - 1)) | ((v + ROUND / 4) & (ROUND - 1)), u = int(base + k);
    float f = fract(k);
    vec3 a = mix(texelFetch(u_normals, ivec2(v, u), 0).xyz, texelFetch(u_normals, ivec2(v, u + 1), 0).xyz, f);
    vec3 b = mix(texelFetch(u_normals, ivec2(o, u), 0).xyz, texelFetch(u_normals, ivec2(o, u + 1), 0).xyz, f);
    return normalize(cross(a, b));
}

bool ringed(vec2 g) { float k = mod(g.x, 16.0); return k > 4.0 && k < 15.0; }

// ---------------------------------------------------------------- the lamps, the only thing round the piece

// a lamp whose light a prism has spread: white in the middle, red to one side and blue to the other
vec3 bar(vec3 d, vec3 c, vec3 up, vec2 half_, float soft, float spread, float haze) {
    vec3 x = normalize(cross(up, c)), y = cross(c, x);
    float z = dot(d, c);
    if (z <= 0.02) return vec3(0.0);
    vec2 q = vec2(dot(d, x), dot(d, y)) / z;
    float dim = half_.x / (half_.x + 0.7 * haze);
    soft += haze;
    vec3 at = abs(vec3(q.x) + spread * u_split * vec3(1.0, 0.0, -1.0)) - half_.x;
    return dim * smoothstep(vec3(soft), vec3(-soft), at) * smoothstep(0.5, -0.1, abs(q.y) - half_.y);
}

// ``haze``: how far the lamps are out of focus, for what is seen at second hand (it would only be broken lines)
vec3 studio(vec3 d, float haze) {
    vec3 c = vec3(0.0);
    c += mix(u_lamp_a, vec3(1.0), 0.15) * 0.95 * bar(d, normalize(vec3(-0.45, 0.80, 0.05)), vec3(0, 0, 1), vec2(0.80, 1.1), 0.70, 0.35, haze);   // a wide cloth, above
    c += mix(u_lamp_b, vec3(1.0), 0.15) * 0.80 * bar(d, normalize(vec3(0.85, 0.15, -0.25)), vec3(0, 1, 0), vec2(0.45, 0.8), 0.50, 0.30, haze);
    c += mix(u_lamp_a, vec3(1.0), 0.30) * 7.0 * bar(d, normalize(vec3(-0.90, 0.35, 0.20)), vec3(0, 1, 0), vec2(0.055, 1.4), 0.05, 0.075, haze);     // thin tubes of light
    c += mix(u_lamp_b, vec3(1.0), 0.30) * 7.0 * bar(d, normalize(vec3(0.80, 0.55, 0.25)), vec3(0, 1, 0), vec2(0.050, 1.4), 0.05, 0.075, haze);
    c += mix(u_lamp_b, vec3(1.0), 0.20) * 5.0 * bar(d, normalize(vec3(0.10, -0.80, 0.55)), vec3(1, 0, 0), vec2(0.050, 1.6), 0.05, 0.080, haze);
    c += mix(u_lamp_a, vec3(1.0), 0.20) * 5.0 * bar(d, normalize(vec3(0.05, 0.95, -0.10)), vec3(1, 0, 0), vec2(0.045, 1.6), 0.05, 0.080, haze);
    c += u_lamp_a * vec3(0.5, 0.7, 1.0) * 5.0 * bar(d, normalize(vec3(-0.60, 0.05, -0.80)), vec3(0, 1, 0), vec2(0.10, 1.2), 0.12, 0.10, haze);        // from behind, for the outlines
    c += u_lamp_b * vec3(1.0, 0.7, 0.6) * 5.0 * bar(d, normalize(vec3(0.55, -0.25, -0.80)), vec3(0, 1, 0), vec2(0.10, 1.2), 0.12, 0.10, haze);
    return c;
}

// two small bright lamps, seen only in the rounded ends of the rings
vec3 spark(vec3 d) { return u_spark * 35.0 * (smoothstep(0.976, 0.988, dot(d, normalize(vec3(0.42, 0.50, 0.75)))) + smoothstep(0.976, 0.988, dot(d, normalize(vec3(-0.70, 0.10, 0.70))))); }

float core(vec3 ro, vec3 rd) {
    float b = dot(ro, rd), d = b * b - dot(ro, ro) + u_core_size * u_core_size;
    return d < 0.0 || -b - sqrt(max(d, 0.0)) < 0.0 ? 1e8 : -b - sqrt(d);
}

// ---------------------------------------------------------------- the glass

vec3 thrown(vec2 g, float cosine, bool ring) {
    float k = floor(g.y / float(ROUND)), x = g.x / 16.0 + 7.0 * k, a = g.y / float(ROUND) * 2.0 * PI;
    float flow = 0.8 * sin(0.9 * x - 1.3 * u_film_flow + 1.1 * k) + 0.5 * sin(a + 0.7 * x + u_film_flow) + 0.25 * sin(2.0 * a - 1.7 * x);
    vec3 film = filmed(u_film_nm + u_film_vary * flow + (ring ? 0.0 : 60.0), cosine);
    if (ring) return mix(vec3(dot(film, vec3(0.30, 0.55, 0.15))), film, 0.75) * 1.7 + 0.07;      // paler than the film alone, and never quite dark
    return vec3(0.030 + 0.55 * pow(1.0 - cosine, 5.0)) + 0.06 * film;
}

// how far a ray inside goes to the wall of a round bar (axis t through 0, radius r), leaving it or coming upon it
float wall(vec3 q, vec3 d, vec3 t, float r, float side) {
    vec3 a = q - t * dot(q, t), b = d - t * dot(d, t);
    float A = max(dot(b, b), 1e-6), B = dot(a, b), D = B * B - A * (dot(a, a) - r * r);
    return D < 0.0 ? -1.0 : (-B + side * sqrt(D)) / A;
}

// what comes back out of the glass: a ring is a sleeve with the black tube in it, the tube is solid and nearly black
vec3 inside(vec3 rd, vec3 n, vec3 t, float R, bool ring) {
    vec3 sum = vec3(0.0);
    int set_ = int(gl_FragCoord.x) % 2 + 2 * (int(gl_FragCoord.y) % 2);
    for (int k = 0; k < COLOURS; k++) {
        float ior = u_ior[set_ * COLOURS + k], left = 1.0, got = 0.0;
        vec3 q = n * R, d = refract(rd, n, 1.0 / ior), w = u_w[set_ * COLOURS + k];
        for (int b = 0; b < 3; b++) {
            float l = ring ? wall(q, d, t, TUBE, -1.0) : -1.0;
            if (l > 1e-4) {                                                 // the tube, inside its ring
                q += d * l;
                vec3 m = normalize(q - t * dot(q, t));
                left *= 0.10 + 0.90 * pow(1.0 - max(-dot(d, m), 0.0), 5.0);
                d = reflect(d, m); q += m * 1e-4;
            }
            l = max(wall(q, d, t, R, 1.0), 0.0);
            q += d * l;
            left *= exp(-l * u_dark * (ring ? 0.12 : 1.0));
            vec3 m = -normalize(q - t * dot(q, t)), out_ = refract(d, m, ior);
            if (dot(out_, out_) > 0.5) {
                float f = 0.043 + 0.957 * pow(1.0 - max(-dot(out_, m), 0.0), 5.0);
                sum += w * left * (1.0 - f) * studio(out_, b == 0 ? 0.02 : 0.15);
                left *= f;
            }
            if (left < 0.01) break;
            d = reflect(d, m); q += m * 1e-4;
        }
    }
    return max(sum, 0.0) * (ring ? 0.45 : 0.55);
}

// what a cable gives off itself: the light of the notes in its rings, the kick as it goes by, everything on a crash
vec3 playing(vec2 g, float cosine, bool ring) {
    int c = int(g.y) / ROUND, k = int(g.x) / 16;
    if (c >= @CABLES@) return vec3(0.0);
    float s = (g.x / 16.0 - 1.0) * PITCH, wave = 0.0, at = mod(g.x, 16.0);
    float deep = pow(cosine, 6.0) * smoothstep(5.0, 9.6, at) * smoothstep(14.5, 10.0, at), body = 0.10 + 1.15 * deep;    // the lamp is inside, round the tube
    for (int i = 0; i < 4; i++) { float d = (s - u_wave[i].x) / WAVE; wave += u_wave[i].y * exp(-d * d); }
    if (ring) return u_play[c * @RINGS@ + k] * (0.12 + 2.6 * deep) + mix(u_lamp_a, vec3(1.0), 0.25) * wave * body * 0.60
                   + (0.5 + 0.5 * cos(2.0 * PI * (0.23 * g.x / 16.0 + 0.17 * float(c) + vec3(0.0, 0.33, 0.67)))) * u_fill * body * 0.9;
    vec3 near = mix(u_play[c * @RINGS@ + max(k - 1, 0)], u_play[c * @RINGS@ + k], smoothstep(0.0, 6.8, mod(g.x, 16.0)));     // the tube between two rings
    float gap = abs(mod(g.x, 16.0) / 3.4 - 1.0);
    return near * (0.03 + 0.22 * gap * gap * gap) * (1.2 - cosine) + u_lamp_a * wave * 0.05;
}

// a smoothed normal may look away at the very outline: there it is tipped back until it is only just seen
vec3 facing(vec3 n, vec3 rd) { float c = dot(n, rd) + 0.10; return c > 0.0 ? normalize(n - rd * c) : n; }

// a cable seen in another
vec3 seen(vec3 p, vec3 rd, Hit h) {
    vec3 n = facing(normalAt(h.g), rd);
    return thrown(h.g, max(-dot(n, rd), 0.02), ringed(h.g)) * studio(reflect(rd, n), 0.18) + playing(h.g, max(-dot(n, rd), 0.02), ringed(h.g)) + u_core * 0.10 * max(dot(n, -normalize(p)), 0.0) * CORE * CORE / dot(p, p);
}

vec3 glass(vec3 ro, vec3 rd, Hit h) {
    vec3 p = ro + rd * h.t, n = facing(normalAt(h.g), rd), t = along(h.g);
    bool ring = ringed(h.g);
    float cosine = max(-dot(n, rd), 0.10);
    vec3 back = thrown(h.g, cosine, ring), d = reflect(rd, n), x = p + n * 2e-3, far;
    Hit o = trace(x, d);
    float c = core(x, d);
    if (c < min(o.t, 1e7)) far = u_core;
    else far = o.t < 1e7 ? seen(x + d * o.t, d, o) : studio(d, 0.0);
    float end = smoothstep(0.25, 0.5, abs(dot(n, t)));                      // on a ring's rounded end
    vec3 col = back * far * (1.0 - 0.55 * end) + spark(d) * end * step(1e7, o.t);
    vec3 m = normalize(n - t * dot(n, t));                                  // the ends are rounded: from there too the light goes in square to the cable
    if (dot(m, rd) < -0.02) col += (1.0 - clamp(back, 0.0, 1.0)) * inside(rd, m, t, ring ? RING : TUBE, ring) * (abs(dot(n, t)) < 0.3 ? 1.0 : 0.4);
    col += playing(h.g, cosine, ring) * (1.0 - 0.5 * end);
    float r2 = dot(p, p), lit = max(0.25 + 0.75 * dot(n, -p) / sqrt(r2), 0.0) * CORE * CORE / r2;
    float cloth = pow(0.5 + 0.5 * dot(n, normalize(vec3(-0.35, 0.85, 0.40))), 3.0);
    if (ring) col += mix(u_lamp_a, vec3(1.0), 0.55) * 0.050 * cloth * (1.0 - 0.7 * end);
    return col + u_core * lit * (ring ? 0.075 : 0.004);                     // the glass is a little milky, and the core lights it
}

void main() {
    vec2 uv = (gl_FragCoord.xy - 0.5 * u_size) / (0.5 * u_size.x);
    uv.y -= (2.0 * u_place - 1.0) * u_size.y / u_size.x;
    vec3 f = normalize(u_to - u_eye), r = normalize(cross(f, vec3(0, 1, 0))), u = cross(r, f), r0 = r;
    r = cos(u_roll) * r0 - sin(u_roll) * u; u = sin(u_roll) * r0 + cos(u_roll) * u;
    vec3 rd = normalize(f * u_lens + r * uv.x + u * uv.y), col = vec3(0.0);
    Hit h = trace(u_eye, rd);
    if (core(u_eye, rd) < min(h.t, 1e7)) col = u_core;
    else if (h.t < 1e7) col = glass(u_eye, rd, h);
    for (int i = 0; i < 6; i++) {
        vec2 d = uv - u_glint[i].xy;
        float star = exp(-dot(d, d) / 0.00022) + 0.45 * exp(-abs(d.x) / 0.050 - abs(d.y) / 0.0032) + 0.45 * exp(-abs(d.y) / 0.050 - abs(d.x) / 0.0032);
        col += mix(vec3(1.0), u_spark, 0.65) * star * u_glint[i].z * 6.0;
    }
    o_colour = vec4(min(max(col, 0.0), vec3(40.0)), 1.0);
}
"""
for _mark, _chunk in (("//TREE//", TREE_GLSL), ("//TRACE//", TRACE_GLSL), ("//NOISE//", NOISE_GLSL), ("//FILM//", FILM_GLSL),
                      ("@N@", str(COLOURS)), ("@ALONG@", str(ALONG)), ("@ROUND@", str(ROUND)), ("@SLOTS@", str(SLOTS)),
                      ("@CABLES@", str(CABLES)), ("@RINGS@", str(RINGS)), ("@PITCH@", str(PITCH)), ("@WAVE@", str(WAVE)),
                      ("@CORE@", str(CORE)), ("@TUBE@", str(TUBE)), ("@RING@", str(RING))):
    _TRACE_FS = _TRACE_FS.replace(_mark, _chunk)


class Spinor(Traced):
    def __init__(self, width: int, height: int, supersample: int = 2):
        super().__init__(width, height, _TRACE_FS, ALONG + 1, SLOTS * ROUND, SLOTS * ALONG * ROUND, supersample)

    def render(self, turn=0.0, reach=1.65, axis=AXIS, slide=0.0, film=1.0, film_thickness=330.0, film_bands=1.0, film_flow=0.0,
               dispersion=1.0, dark=22.0, split=0.7, core=6.0, core_size=1.0, play=None, waves=(), glints=(), fill=0.0,
               lamp_a=(0.75, 0.55, 1.0), lamp_b=(1.0, 0.65, 0.5), spark=(0.15, 1.0, 0.25),
               bloom=0.06, edge=1.0, eye=(0.0, 3.2, 5.7), lens=6.5, place=0.5,
               to=(0.0, 0.0, 0.0), roll=0.0) -> np.ndarray:
        """One picture, ``turn`` turns of the core into the round: the same again every two. ``place`` is the core's
        height in it. What the music does: ``play`` (CABLES x RINGS x 3) the light in each ring, ``waves`` (how far
        along the cables, how strong) swellings that go out, ``core`` and ``core_size`` the light in the middle,
        ``glints`` (a point of space, how bright) sparks, ``fill`` everything alight."""
        waves = [tuple(w) for w in waves][-4:]
        points, normals = cables(turn, reach, axis, slide, waves)
        glints = [(*self.project(p, eye, lens, to, roll), h) for p, h in glints][-6:]
        w, ior = spectrum(dispersion)
        play = np.zeros((CABLES, RINGS, 3)) if play is None else np.asarray(play, float)
        values = dict(u_eye=eye, u_to=to, u_roll=roll, u_lens=lens, u_place=place, u_film_on=film, u_film_nm=film_thickness,
                      u_film_vary=110.0 * film_bands, u_film_flow=film_flow, u_dark=dark, u_split=split, u_core=(core,) * 3,
                      u_core_size=CORE * core_size, u_fill=fill, u_play=[tuple(p) for p in play.reshape(-1, 3)],
                      u_wave=waves + [(-9.0, 0.0)] * (4 - len(waves)), u_glint=glints + [(9.0, 9.0, 0.0)] * (6 - len(glints)),
                      u_lamp_a=lamp_a, u_lamp_b=lamp_b, u_spark=spark, u_w=w, u_ior=ior)
        with self.ctx:
            self.mesh(points, normals, tree(points))
            return self.draw(values, bloom, edge)

    @staticmethod
    def project(p, eye=(0.0, 3.2, 5.7), lens=6.5, to=(0.0, 0.0, 0.0), roll=0.0):
        """Where points of space are in the picture: half widths from the core, right and up."""
        p, eye = np.asarray(p, float), np.asarray(eye, float)
        f = np.asarray(to, float) - eye
        f = f / np.linalg.norm(f)
        r = np.cross(f, [0.0, 1.0, 0.0])
        r /= np.linalg.norm(r)
        u, d = np.cross(r, f), p - eye
        if roll:
            r, u = math.cos(roll) * r - math.sin(roll) * u, math.sin(roll) * r + math.cos(roll) * u
        return lens * (d @ r) / (d @ f), lens * (d @ u) / (d @ f)
