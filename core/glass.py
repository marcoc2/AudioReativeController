"""Glass traced on the GPU, for pieces that are regular grids of points: what core/refracta.py and
core/jellyfish.py are made of.

A piece is 2^k cells of a grid, so its tree of boxes (a BVH) has always the same shape and is made
anew each frame as the piece moves. A ray enters the glass, bent by its colour (``spectrum``), and what it
meets is asked of the piece's own shader, built from the chunks here:

    TREE_GLSL    Hit, box, triangle            needs: uniform sampler2D u_boxes
    TRACE_GLSL   Hit trace(ro, rd)             needs: const int LEAVES, vec3 point(int u, int v),
                 int beside(int u, int v): the column after v
    NOISE_GLSL   hash, noise, fbm, lamp
    FILM_GLSL    vec3 filmed(nm, cosine)       needs: uniform sampler2D u_film, uniform float u_film_on

``film_table`` works out what a film hundreds of nanometres thick throws back: its two faces' light adds up
or cancels by colour, thickness and angle. ``Traced`` holds the textures and develops the picture.
"""
from __future__ import annotations

import math

import numpy as np

FILM_MAX = 1400.0                       # nanometres the film's table spans
COLOURS = 9                             # wavelengths a ray is traced for (another set for each of a pixel's four points)


# ----------------------------------------------------------------------------- the tree

def order(rows: int, columns: int):
    """The cells in the tree's order: halved along the longer way first, then each way in turn."""
    bu, bv = int(math.log2(rows)), int(math.log2(columns))
    leaf = np.arange(rows * columns)
    iu, iv, at, first = np.zeros_like(leaf), np.zeros_like(leaf), bu + bv - 1, bu - bv
    ku, kv = bu - 1, bv - 1
    while at >= 0:
        if ku >= 0 and (first > 0 or ku >= kv):
            iu |= ((leaf >> at) & 1) << ku
            ku, first = ku - 1, first - 1
        else:
            iv |= ((leaf >> at) & 1) << kv
            kv -= 1
        at -= 1
    return iu, iv


def boxes(corners: np.ndarray, iu: np.ndarray, iv: np.ndarray) -> np.ndarray:
    """The tree: node i's children are 2i and 2i + 1, the root 1; two texels a node (least corner and
    greatest; a leaf's fourth numbers are its cell, ``iu`` and ``iv``). ``corners``: 4 x cells x 3."""
    n = len(iu)
    out = np.zeros((2 * n, 2, 4), np.float32)
    lo, hi = corners.min(0) - 1e-5, corners.max(0) + 1e-5
    out[n:, 0, :3], out[n:, 1, :3], out[n:, 0, 3], out[n:, 1, 3] = lo, hi, iu, iv
    while n > 1:
        n //= 2
        lo, hi = np.minimum(lo[::2], lo[1::2]), np.maximum(hi[::2], hi[1::2])
        out[n:2 * n, 0, :3], out[n:2 * n, 1, :3] = lo, hi
    return out


# ----------------------------------------------------------------------------- colour from light

def _xyz(lam):
    """The eye's response at ``lam`` nanometres (Wyman, Sloan, Shirley's fit of CIE 1931)."""
    g = lambda m, a, b: np.exp(-0.5 * ((lam - m) * np.where(lam < m, a, b)) ** 2)      # noqa: E731
    return np.stack([1.056 * g(599.8, 0.0264, 0.0323) + 0.362 * g(442.0, 0.0624, 0.0374) - 0.065 * g(501.1, 0.0490, 0.0382),
                     0.821 * g(568.8, 0.0213, 0.0247) + 0.286 * g(530.9, 0.0613, 0.0322),
                     1.217 * g(437.0, 0.0845, 0.0278) + 0.681 * g(459.0, 0.0385, 0.0725)], -1)


_RGB = np.array([[3.2406, -1.5372, -0.4986], [-0.9689, 1.8758, 0.0415], [0.0557, -0.2040, 1.0570]])


def weights(lam) -> np.ndarray:
    """What each of these wavelengths adds to red, green and blue; together they are white."""
    w = _xyz(np.asarray(lam, float)) @ _RGB.T
    return w / w.sum(0)


def film_table(film=1.85, glass=1.52, size=(256, 512)) -> np.ndarray:
    """What a film on glass throws back, linear RGB: rows the angle's cosine, columns the thickness
    0 .. ``FILM_MAX`` (Airy's sum over both polarisations)."""
    lam = np.arange(390.0, 731.0, 5.0)
    cos0 = np.linspace(0.02, 1.0, size[0])[:, None]
    d = np.linspace(0.0, FILM_MAX, size[1])[None, :]
    c1 = np.sqrt(1.0 - (1.0 - cos0 ** 2) / film ** 2)
    c2 = np.sqrt(1.0 - (1.0 - cos0 ** 2) / glass ** 2)
    out = np.zeros(size + (3,))
    for w, k in zip(weights(lam), lam):
        turn = np.exp(2j * (2.0 * math.pi * film * d * c1 / k))
        back = 0.0
        for r01, r12 in (((cos0 - film * c1) / (cos0 + film * c1), (film * c1 - glass * c2) / (film * c1 + glass * c2)),
                         ((film * cos0 - c1) / (film * cos0 + c1), (glass * c1 - film * c2) / (glass * c1 + film * c2))):
            back = back + 0.5 * np.abs((r01 + r12 * turn) / (1.0 + r01 * r12 * turn)) ** 2
        out += back[..., None] * w
    return out.astype(np.float32)


def spectrum(dispersion: float):
    """The wavelengths' weights and the glass's index at each, for a pixel's four points in turn."""
    step = 250.0 / COLOURS
    lam = np.stack([425.0 + step * (np.arange(COLOURS) + (i + 0.5) / 4) for i in (0, 2, 3, 1)])
    ior = 1.52 + 0.09 * dispersion * ((550.0 / lam) ** 2 - 1.0) * 2.0
    return [tuple(w) for row in lam for w in weights(row)], [float(v) for v in ior.ravel()]


# ----------------------------------------------------------------------------- the shader's chunks

TREE_GLSL = """struct Hit { float t; vec2 g; };        // how far, and where on the ribbon (cells)

vec4 node(int i, int k) { int j = i * 2 + k; return texelFetch(u_boxes, ivec2(j % 1024, j / 1024), 0); }

float box(int i, vec3 ro, vec3 inv, float far) {
    vec3 a = (node(i, 0).xyz - ro) * inv, b = (node(i, 1).xyz - ro) * inv, lo = min(a, b), hi = max(a, b);
    float n = max(max(lo.x, lo.y), max(lo.z, 0.0)), f = min(min(hi.x, hi.y), min(hi.z, far));
    return n <= f ? n : 1e9;
}

void triangle(vec3 a, vec3 b, vec3 c, vec2 ga, vec2 gb, vec2 gc, vec3 ro, vec3 rd, inout Hit h) {
    vec3 e = b - a, f = c - a, p = cross(rd, f);
    float det = dot(e, p);
    if (abs(det) < 1e-12) return;
    vec3 s = ro - a, q = cross(s, e);
    float u = dot(s, p) / det, v = dot(rd, q) / det, t = dot(f, q) / det;
    if (u < 0.0 || v < 0.0 || u + v > 1.0 || t < 1e-4 || t > h.t) return;
    h.t = t; h.g = ga + (gb - ga) * u + (gc - ga) * v;
}
"""

TRACE_GLSL = """// the nearest wall of glass along a ray (in the piece's own space)
Hit trace(vec3 ro, vec3 rd) {
    Hit h = Hit(1e8, vec2(0.0));
    vec3 inv = 1.0 / (rd + vec3(equal(rd, vec3(0.0))) * 1e-9);
    int stack[24], n = 0, i = 1;
    if (box(1, ro, inv, 1e8) > 1e8) return h;
    for (int k = 0; k < 500; k++) {
        if (i >= LEAVES) {
            int u = int(node(i, 0).w + 0.5), v = int(node(i, 1).w + 0.5);
            int o = beside(u, v);
            vec3 a = point(u, v), b = point(u + 1, v), c = point(u, o), d = point(u + 1, o);
            vec2 g = vec2(u, v);
            triangle(a, b, d, g, g + vec2(1, 0), g + vec2(1, 1), ro, rd, h);
            triangle(a, d, c, g, g + vec2(1, 1), g + vec2(0, 1), ro, rd, h);
        } else {
            float l = box(i * 2, ro, inv, h.t), r = box(i * 2 + 1, ro, inv, h.t);
            if (min(l, r) < 1e8) {
                bool first = l <= r;
                if (max(l, r) < 1e8 && n < 24) stack[n++] = first ? i * 2 + 1 : i * 2;
                i = first ? i * 2 : i * 2 + 1;
                continue;
            }
        }
        if (n == 0) break;
        i = stack[--n];
    }
    return h;
}
"""

NOISE_GLSL = """float hash(vec2 p) { p = fract(p * vec2(123.34, 456.21)); p += dot(p, p + 45.32); return fract(p.x * p.y); }
float noise(vec2 p) {
    vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash(i), hash(i + vec2(1, 0)), f.x), mix(hash(i + vec2(0, 1)), hash(i + 1.0), f.x), f.y);
}
float fbm(vec2 p) { float s = 0.0, a = 0.5; for (int i = 0; i < 5; i++) { s += a * noise(p); p = p * 2.03 + 11.7; a *= 0.5; } return s; }

// a lamp with a cloth before it: towards c, as wide as half_, its edges soft
float lamp(vec3 d, vec3 c, vec3 up, vec2 half_, float soft) {
    vec3 x = normalize(cross(up, c)), y = cross(c, x);
    float z = dot(d, c);
    if (z <= 0.02) return 0.0;
    vec2 q = abs(vec2(dot(d, x), dot(d, y)) / z) - half_;
    return smoothstep(soft, -soft, q.x) * smoothstep(soft, -soft, q.y);
}
"""

FILM_GLSL = """// how much of a light a film ``nm`` thick, and the glass under it, throw back
vec3 filmed(float nm, float cosine) {
    vec3 film = texture(u_film, vec2(max(nm, 0.0) / 1400.0, (cosine - 0.02) / 0.98)).rgb;
    float plain = 0.043 + 0.957 * pow(1.0 - cosine, 5.0);
    // a real film is pale: what it does to white is kept, and its colour deepened
    float grey = dot(film, vec3(0.30, 0.55, 0.15));
    vec3 deep = max(mix(vec3(grey), film, 2.0), 0.0);
    deep = deep * (0.75 + 3.2 * deep) * 1.1;                              // darker between the bands
    deep = deep * mix(0.55, 1.0, cosine) + plain * 0.25;
    return clamp(mix(vec3(plain), deep, u_film_on), 0.0, 1.0);
}
"""

VS = """#version 330
in vec2 in_pos; void main(){ gl_Position = vec4(in_pos, 0.0, 1.0); }"""

DEVELOP_FS = """#version 330
out vec4 o_colour;
uniform sampler2D u_light;
uniform vec2 u_size;
uniform int u_ss;
uniform float u_bloom, u_edge;

// the lens at the top and the bottom of the picture: out of focus, and red and blue apart
vec3 smeared(vec2 uv, float much) {
    vec3 c = vec3(0.0), all = vec3(0.0);
    float lod = log2(max(0.0018 * much * u_size.y * float(u_ss), 1.0)), out_ = sign(uv.y - 0.5);
    for (int i = 0; i < 24; i++) {
        float a = 2.39996 * float(i), r = sqrt((float(i) + 0.5) / 24.0), l = (float(i) + 0.5) / 24.0;
        vec2 d = vec2(cos(a) * u_size.y / u_size.x, sin(a)) * r * 0.005 * much + vec2(0.0, out_ * (l - 0.5) * 0.012 * much);
        vec3 w = max(1.0 - abs(l - vec3(0.85, 0.5, 0.15)) * 2.6, 0.0), s = textureLod(u_light, uv + d, lod).rgb;
        c += w * s / (1.0 + 0.25 * max(s.r, max(s.g, s.b)));
        all += w;
    }
    return c / all;
}

void main() {
    vec2 at = vec2(gl_FragCoord.x, u_size.y - gl_FragCoord.y), uv = at / u_size;           // numpy's rows
    vec3 c = vec3(0.0), glow = vec3(0.0);
    ivec2 base = ivec2(floor(at)) * u_ss;
    for (int j = 0; j < u_ss; j++) for (int i = 0; i < u_ss; i++) {
        vec3 s = texelFetch(u_light, base + ivec2(i, j), 0).rgb;
        c += s / (1.0 + 0.25 * max(s.r, max(s.g, s.b)));                 // each sample on film: edges stay smooth
    }
    c /= float(u_ss * u_ss);
    if (u_edge > 0.0) {
        float much = u_edge * smoothstep(0.32, 0.50, abs(uv.y - 0.5));
        if (much > 0.02) c = mix(c, smeared(uv, much), smoothstep(0.02, 0.15, much));
    }
    float top = log2(u_size.y * float(u_ss) / 960.0), w = 0.0;
    for (int k = 2; k < 8; k++) {
        vec2 e = exp2(float(k) + top) / (u_size * float(u_ss));
        vec3 b = vec3(0.0);
        for (int j = -1; j < 2; j++) for (int i = -1; i < 2; i++)
            b += textureLod(u_light, uv + e * 0.7 * vec2(i, j), float(k) + top).rgb / 9.0;
        glow += max(b - 0.02, 0.0) / float(k);
        w += 1.0 / float(k);
    }
    c += glow / w * u_bloom;
    c = c * (2.51 * c + 0.03) / (c * (2.43 * c + 0.59) + 0.14);
    vec2 v = uv - 0.5;
    c = pow(clamp(c * (1.0 - 0.45 * dot(v, v)), 0.0, 1.0), vec3(1.0 / 2.2));
    o_colour = vec4(c + (fract(sin(dot(at, vec2(12.9898, 78.233))) * 43758.5453) - 0.5) / 255.0, 1.0);
}
"""


class Traced:
    """A piece's picture: its grid of points in textures, a pass that traces it, a pass that develops the film."""

    def __init__(self, width: int, height: int, trace_fs: str, rows: int, columns: int, leaves: int, supersample: int = 2):
        import moderngl
        from core.gpu import context
        self.W, self.H, self.ss = int(width), int(height), max(1, int(supersample))
        self.ctx, self._mgl = context(), moderngl
        with self.ctx:
            quad = self.ctx.buffer(np.array([-1, -1, 1, -1, -1, 1, 1, 1], "f4").tobytes())
            make = lambda fs: self.ctx.program(vertex_shader=VS, fragment_shader=fs)                   # noqa: E731
            self._trace, self._develop = make(trace_fs), make(DEVELOP_FS)
            self._vaos = [self.ctx.vertex_array(p, [(quad, "2f", "in_pos")]) for p in (self._trace, self._develop)]
            tex = lambda size, n, data=None: self.ctx.texture(size, n, data, dtype="f4")                # noqa: E731
            self._boxes = tex((1024, 4 * leaves // 1024), 4)
            self._points, self._normals = tex((columns, rows), 4), tex((columns, rows), 4)
            table = film_table()
            self._film = tex((table.shape[1], table.shape[0]), 3, table.tobytes())
            self._film.repeat_x = self._film.repeat_y = self._normals.repeat_y = False
            for t in (self._boxes, self._points):
                t.filter = (moderngl.NEAREST, moderngl.NEAREST)
            self._light = self.ctx.texture((self.W * self.ss, self.H * self.ss), 4, dtype="f2")
            self._light.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
            self._light.repeat_x = self._light.repeat_y = False
            self._lit = self.ctx.framebuffer([self._light])
            self._out = self.ctx.simple_framebuffer((self.W, self.H), 3)

    def mesh(self, points: np.ndarray, normals: np.ndarray, tree: np.ndarray) -> None:
        four = lambda a: np.concatenate([a, np.zeros(a.shape[:-1] + (1,), np.float32)], -1).astype(np.float32).tobytes()  # noqa: E731
        self._points.write(four(points))
        self._normals.write(four(normals))
        self._boxes.write(tree.tobytes())

    def draw(self, values: dict, bloom: float, edge: float = 0.0) -> np.ndarray:
        """Trace with these uniforms and develop: uint8 H x W x 3 (call it inside ``with self.ctx``).
        ``edge``: how far the lens blurs the top and the bottom, and parts their colours."""
        size = (float(self.W * self.ss), float(self.H * self.ss))
        for name, v in dict(values, u_size=size, u_boxes=0, u_points=1, u_normals=2, u_film=3).items():
            if name in self._trace:
                self._trace[name].value = v
        for i, t in enumerate((self._boxes, self._points, self._normals, self._film)):
            t.use(i)
        self._lit.use()
        self._vaos[0].render(self._mgl.TRIANGLE_STRIP)
        self._light.build_mipmaps()
        self._out.use()
        self._light.use(0)
        for name, v in dict(u_light=0, u_size=(float(self.W), float(self.H)), u_ss=self.ss, u_bloom=bloom, u_edge=edge).items():
            self._develop[name].value = v
        self._vaos[1].render(self._mgl.TRIANGLE_STRIP)
        data = self._out.read(components=3, alignment=1)
        return np.frombuffer(data, np.uint8).reshape(self.H, self.W, 3).copy()
