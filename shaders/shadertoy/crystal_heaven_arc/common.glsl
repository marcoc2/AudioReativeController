#include "fly.glsl"
// The place: dunes, gates of crystal lace with open sky between them, and the camera that flies through. Metres; +z is ahead.

uniform float u_bar = 20.4;
uniform float u_pace = 0.25;
uniform float u_first = -1000.0;
uniform float u_last = 100000.0;
uniform float u_chord = 12848.0;
uniform float u_key = 0.0;
uniform float u_tint = 0.4;
uniform float u_level = 0.3;
uniform float u_play = 0.4;
uniform float u_swell = 0.3;
uniform float u_sparkle = 1.0;
uniform float u_kick_t = 9.0;
uniform float u_snare_t = 9.0;
uniform float u_hat_t = 9.0;
uniform float u_crash_t = 9.0;
uniform float u_fine = 2.0;

const float TAU = 6.2831853;
const float HALF = 6.0, BAY = 36.0, TALL = 15.0;                       // half a gate's width, from one to the next, their height
const vec3 SUN = vec3(-0.0874, 0.4806, 0.8726);
const float FAR = 1e4;

float hash1(float p) { p = fract(p * 0.1031); p *= p + 33.33; p *= p + p; return fract(p); }
float hash2(vec2 p) { vec3 q = fract(vec3(p.xyx) * 0.1031); q += dot(q, q.yzx + 33.33); return fract((q.x + q.y) * q.z); }
vec3 hash32(vec2 p) { vec3 q = fract(vec3(p.xyx) * vec3(0.1031, 0.1030, 0.0973)); q += dot(q, q.yxz + 33.33); return fract((q.xxy + q.yzz) * q.zyx); }
float hash3(vec3 p) { p = fract(p * 0.1031); p += dot(p, p.zyx + 31.32); return fract((p.x + p.y) * p.z); }
vec3 hash33(vec3 p) { p = fract(p * vec3(0.1031, 0.1030, 0.0973)); p += dot(p, p.yxz + 33.33); return fract((p.xxy + p.yxx) * p.zyx); }
float noise3(vec3 p) {
    vec3 i = floor(p), f = p - i; f = f * f * (3.0 - 2.0 * f);
    return mix(mix(mix(hash3(i), hash3(i + vec3(1, 0, 0)), f.x), mix(hash3(i + vec3(0, 1, 0)), hash3(i + vec3(1, 1, 0)), f.x), f.y),
               mix(mix(hash3(i + vec3(0, 0, 1)), hash3(i + vec3(1, 0, 1)), f.x), mix(hash3(i + vec3(0, 1, 1)), hash3(i + vec3(1, 1, 1)), f.x), f.y), f.z);
}
float noise2(vec2 p) {
    vec2 i = floor(p), f = p - i; f = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash2(i), hash2(i + vec2(1, 0)), f.x), mix(hash2(i + vec2(0, 1)), hash2(i + vec2(1, 1)), f.x), f.y);
}
vec3 spectrum(float x) { return clamp(1.5 - abs(4.0 * clamp(x, 0.0, 1.0) - vec3(1.0, 2.1, 3.2)), 0.0, 1.0); }      // 0 red .. 1 violet
vec3 hueOf(float h) { return clamp(abs(fract(h + vec3(0.0, 2.0 / 3.0, 1.0 / 3.0)) * 6.0 - 3.0) - 1.0, 0.0, 1.0); }

// the chord: its k-th note, and a note's colour: the tonic is rose, a fifth up a twelfth of the wheel further
int noteAt(int k) {
    int c = int(u_chord + 0.5), n = c & 127, s[3] = int[3]((c >> 7) & 31, (c >> 12) & 31, (c >> 17) & 31);
    for (int i = 0; i < 3 && i < k; i++) { if (s[i] == 0) break; n += s[i]; }
    return n;
}
float hueOfNote(int n) { return fract(0.97 + float((7 * (n - int(u_key + 0.5)) % 12 + 12) % 12) / 12.0); }

float dune(vec2 p) {
    float h = 0.42 * sin(p.x * 0.23 + 1.4 * sin(p.y * 0.13)) + 0.30 * sin(p.y * 0.37 + 0.6 * p.x) + 0.12 * sin(p.x * 0.9 - p.y * 0.7);
    return h * (0.7 + 0.8 * u_swell);
}
float way() { return u_bar * u_pace * BAY; }                         // how far down the nave the camera is
void camera(vec2 frag, vec2 res, out vec3 ro, out vec3 rd, out mat3 axes, out float lens) {
    vec2 uv = (2.0 * frag - res) / min(res.x, res.y);
    vec3 to;
    if (flying()) { ro = flyEye(); to = flyTo(); lens = u_focal; }
    else { ro = vec3(1.3 * sin(u_bar * 0.9), 1.9, 0.0); to = ro + vec3(0.12 * sin(u_bar * 0.5), 2.6, 9.0); lens = 1.15; }
    float lift = dune(vec2(ro.x, ro.z + way()));
    ro += vec3(0.0, lift, way()); to += vec3(0.0, lift, way());
    vec3 f = normalize(to - ro), r = normalize(cross(vec3(0, 1, 0), f)), u = cross(f, r);
    float c = cos(u_roll), s = sin(u_roll);
    if (!flying()) { c = 1.0; s = 0.0; }
    axes = mat3(c * r - s * u, s * r + c * u, f);
    rd = normalize(axes * vec3(uv, lens));
}

vec3 sky(vec3 d) {
    float y = max(d.y, 0.0), near = max(dot(d, SUN), 0.0);
    vec3 c = mix(vec3(0.27, 0.40, 0.62), vec3(0.045, 0.085, 0.21), 1.0 - exp(-3.6 * y));
    c = mix(c, vec3(0.62, 0.58, 0.64), 0.55 * exp(-y * 16.0));
    return c + vec3(0.42, 0.50, 0.68) * (0.35 * pow(near, 10.0) + 0.7 * pow(near, 90.0)) * (0.7 + 0.5 * u_level);
}

// a gate: a trunk on each side, each opening like a trumpet till it meets its neighbours: the arches are where they meet
const float LEAN = 1.6;                                               // the arches come to a point
float gateOf(float z) { return clamp(floor(z / BAY + 0.5), u_first, u_last); }
float sunk(float n) { return 19.0 * smoothstep(58.0, 98.0, n * BAY - way()); }                 // a gate comes up out of the dunes as one draws near
float column(vec3 p, out vec2 at, out float skin) {
    float n = gateOf(p.z);
    p.y += sunk(n);
    vec2 q = vec2(abs(p.x) - HALF, p.z - n * BAY);
    float r = length(q), A = HALF - 0.38 + LEAN;
    vec2 e = vec2((max(HALF - r, -0.2) + LEAN) / A, max(p.y + 0.6, 0.0) / TALL);
    float k = length(e);
    skin = (k - 1.0) * k / max(length(e / vec2(A, TALL)), 1e-3);
    at = vec2(atan(q.y, q.x) / TAU, atan(e.y, max(e.x, 0.0)) + 0.075 * max(r - HALF, 0.0));
    float top = p.y - TALL + 0.5;
    return max(max(abs(skin), top), r - HALF - 1.9 - 0.5 * cos(at.x * TAU * 9.0));
}
// 0 the web, 1 a rib, 2 a pane
float nave(vec3 p, out float what) {
    vec2 at; float skin; what = 0.0;
    float d = column(p, at, skin);
    if (d > 0.7) return d - 0.35;
    float n = gateOf(p.z), side = sign(p.x);
    float r = length(vec2(abs(p.x) - HALF, p.z - n * BAY));
    float cells = r > 2.6 ? 36.0 : 18.0, cw = TAU * r / cells;                       // the web divides where it widens
    float u = at.x * cells, v = at.y * (r > 2.6 ? 17.0 : 8.5);
    vec2 l = vec2(u + v, u - v), f = 0.5 - abs(fract(l) - 0.5);
    float bw = 0.024 + 0.0060 * r, web = length(vec2(min(f.x, f.y) * cw * 0.75, skin)) - bw;
    float g = at.x * 9.0, rib = (0.5 - abs(fract(g) - 0.5)) * TAU * r / 9.0;
    float ribs = length(vec2(rib, skin + 0.03)) - (0.085 + 0.014 * r);
    float hoop = abs(fract(at.y * 5.2 + 0.5) - 0.5) / 5.2 * TALL * 0.75;
    ribs = min(ribs, length(vec2(hoop, skin)) - (0.045 + 0.008 * r));
    float o = min(web, ribs);
    if (ribs < web) what = 1.0;
    if (hash3(vec3(floor(l), n * 2.0 + side)) > 0.72) { float pane = abs(skin - 0.05) - 0.012; if (pane < o) { o = pane; what = 2.0; } }
    return max(o, d - 0.3);
}
