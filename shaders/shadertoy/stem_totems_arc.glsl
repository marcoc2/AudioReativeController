// title: Stem totems (the arrangement, standing in a room)
// url: (written for ARC, not from Shadertoy)
// author: ARC
// license: MIT
// iChannel0: none
// notes: a dark gallery with a tall screen for each instrument, in a horseshoe, and before each one a loudspeaker (motif from the
//        photographs of Pai Lactobacillus's Painting with Sound; written from scratch).
//        A screen is lit, moves and pumps its loudspeaker only by its own stem: one that rests goes dark, so the room is the
//        arrangement. Black and white is the playing; the colours that flow through all the screens at once are the chord.
//        The camera visits a screen a bar, left to right, then steps back for two bars to see them all.
//        The screens: 1 checks that swell (drums), 2 rings (bass), 3 lips (voice), 4 strings (guitar), 5 hexagons (organ),
//        6 dots (percussion).
//          u_bar        the song's place in bars ({bar: {steady: true}})
//          u_count      how many screens stand there, 3 to 6
//          u_level1     the first stem's level, 0..1 ({feature: level, audio: ..}): its screen's light, its loudspeaker
//          u_level2     the second's
//          u_level3     the third's
//          u_level4     the fourth's
//          u_level5     the fifth's
//          u_level6     the sixth's
//          u_run1       how far the first screen's pattern has moved ({rate: .., from: its level}): it stands still in a rest
//          u_run2       the second's
//          u_run3       the third's
//          u_run4       the fourth's
//          u_run5       the fifth's
//          u_run6       the sixth's
//          u_kick_t     seconds since the last kick: the checks swell, the first loudspeaker jumps
//          u_snare_n    snares so far ({count: .., per: song}): each one swaps the checks' black and white
//          u_hat_t      seconds since the last hat: a row of the checks lights up
//          u_crash_t    seconds since the last crash: the tubes on the ceiling
//          u_chord      the chord now, packed ({struck: .., part: notes}): its root, third and fifth colour every screen
//          u_key        the key's tonic, 0..11 (C = 0)
//          u_hue        the tonic's colour, 0..1 round the wheel; a fifth up is a twelfth further
//          u_tour       1: the camera visits; 0: it stays back
//          u_high       how far up the frame the room sits, in half its short side

#include "opart.glsl"
#include "fly.glsl"

uniform float u_bar = 0.2;
uniform float u_count = 6.0;
uniform float u_level1 = 0.8;
uniform float u_level2 = 0.7;
uniform float u_level3 = 0.7;
uniform float u_level4 = 0.6;
uniform float u_level5 = 0.6;
uniform float u_level6 = 0.5;
uniform float u_run1 = 0.0;
uniform float u_run2 = 0.0;
uniform float u_run3 = 0.0;
uniform float u_run4 = 0.0;
uniform float u_run5 = 0.0;
uniform float u_run6 = 0.0;
uniform float u_kick_t = 0.1;
uniform float u_snare_n = 0.0;
uniform float u_hat_t = 9.0;
uniform float u_crash_t = 9.0;
uniform float u_chord = 12848.0;
uniform float u_key = 0.0;
uniform float u_hue = 0.95;
uniform float u_tour = 1.0;
uniform float u_high = 0.0;

const int AA = 2;                          // samples a pixel, each way
const vec3 PANEL = vec3(0.52, 1.06, 0.035), BOX = vec3(0.130, 0.42, 0.13);       // half sizes
const float RING = 2.35, WALL = 3.35, ROOF = 3.1;

int N;
float lv[6], run[6];
vec3 pc[6], pn[6], pu[6], sc[6];           // each screen: middle, the way it faces, its right; its loudspeaker's middle
vec3 cA, cB, cC;                           // root, third, fifth
float kick, hat, crash;

vec3 hueOf(float h) { return clamp(abs(fract(h + vec3(0.0, 2.0 / 3.0, 1.0 / 3.0)) * 6.0 - 3.0) - 1.0, 0.0, 1.0); }
float noteOf(int k) {
    int v = int(u_chord + 0.5), s1 = (v / 128) % 32, s2 = (v / 4096) % 32;
    if (v <= 0 || (k > 0 && s1 == 0) || (k > 1 && s2 == 0)) return -1.0;
    return float(v % 128 + (k > 0 ? s1 : 0) + (k > 1 ? s2 : 0));
}
vec3 colourOf(int k) {
    float p = noteOf(k);
    if (p < 0.0) p = max(noteOf(0), u_key);
    return hueOf(u_hue + mod(7.0 * (p - floor(u_key + 0.5)), 12.0) / 12.0) * 0.94 + 0.06;
}
float noise(vec2 p) {
    vec2 i = floor(p), f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    return mix(mix(oaHash(i), oaHash(i + vec2(1, 0)), f.x), mix(oaHash(i + vec2(0, 1)), oaHash(i + 1.0), f.x), f.y);
}
float fbm(vec2 p) { float s = 0.0, a = 0.5; for (int i = 0; i < 4; i++) { s += a * noise(p); p = mat2(1.6, 1.2, -1.2, 1.6) * p + 7.1; a *= 0.5; } return s; }

// where the k-th screen stands (k may fall between two)
void stand(float k, out vec3 at, out vec3 face, out vec3 right) {
    float a = radians(mix(-84.0, 84.0, k / float(N - 1)));
    at = vec3(RING * sin(a), PANEL.y + 0.07, RING * cos(a));
    face = vec3(-sin(a * 0.58), 0.0, -cos(a * 0.58));
    right = vec3(-face.z, 0.0, face.x);
}

void build() {
    N = int(clamp(u_count, 3.0, 6.0) + 0.5);
    lv[0] = u_level1; lv[1] = u_level2; lv[2] = u_level3; lv[3] = u_level4; lv[4] = u_level5; lv[5] = u_level6;
    run[0] = u_run1; run[1] = u_run2; run[2] = u_run3; run[3] = u_run4; run[4] = u_run5; run[5] = u_run6;
    for (int i = 0; i < 6; i++) lv[i] = smoothstep(0.02, 0.10, lv[i]) * clamp(lv[i], 0.0, 1.2);
    cA = colourOf(0); cB = colourOf(1); cC = colourOf(2);
    kick = exp(-max(u_kick_t, 0.0) * 7.0); hat = exp(-max(u_hat_t, 0.0) * 12.0); crash = exp(-max(u_crash_t, 0.0) * 1.8);
    for (int i = 0; i < N; i++) {
        stand(float(i), pc[i], pn[i], pu[i]);
        float s = float(i) < 0.5 * float(N) - 0.25 ? 1.0 : -1.0;                             // on the side of the room's middle
        float by = abs(float(i) - 0.5 * float(N - 1)) < 0.75 ? 0.37 : 0.50;                   // the middle ones stand side by side
        sc[i] = vec3(pc[i].x, BOX.y, pc[i].z) + pn[i] * 0.34 + pu[i] * s * by;
    }
}

// ------------------------------------------------------------------ what the screens show

// the black and white of one stem: q in half widths (x -1..1, y about -2..2), w a pixel there
float ink(int i, vec2 q, float w, float l, float go) {
    if (i == 0) {                                                        // checks, swelling out at a kick
        vec2 c = q - vec2(0.0, 0.25);
        float r = length(c * vec2(1.0, 0.8)), big = 0.35 + 0.55 * kick;
        c *= 1.0 - big * exp(-r * r * 2.2);
        float v = opart(0, c * 1.6 + vec2(0.25, go), 0.0, vec2(w * 1.9));
        return mod(floor(u_snare_n + 0.5), 2.0) < 0.5 ? v : 1.0 - v;
    }
    if (i == 1) {                                                        // rings, out of the floor
        float r = length((q - vec2(0.0, -0.9)) * vec2(1.0, 0.85));
        r += 0.10 * l * sin(atan(q.x, q.y + 0.9) * 6.0 + go * 3.0);
        return 0.5 + 0.5 * oaWave(r * 2.9 - go, w * 2.9);
    }
    if (i == 2) {                                                        // lips, opening
        vec2 c = q - vec2(0.0, 0.15 * sin(go));
        float x = abs(c.x) / 1.12, arch = sqrt(max(1.0 - x * x, 0.0)), bow = 0.10 * cos(c.x * 5.0) * step(0.0, c.y);
        float gap = (0.06 + 0.62 * l) * arch, d = abs(c.y) - bow - gap;
        if (d < 0.0) return oaInk(abs(abs(c.y) - gap * 0.60) - 0.045 * step(0.18, l), w) * 0.9;        // the mouth, with its teeth's edge
        return 0.5 + 0.5 * oaWave(sqrt(d + 0.02) * 4.6 - go * 0.5 + 0.12 * c.x * c.x, w * 4.0 / sqrt(d + 0.08));
    }
    if (i == 3) {                                                        // strings, swinging
        float x = q.x + l * 0.16 * sin(q.y * 4.2 + go * 9.0) + l * 0.09 * sin(q.y * 9.5 - go * 13.0);
        return 0.5 + 0.5 * oaWave(x * 3.0 + 0.22 * abs(fract(q.y * 0.5 + go) - 0.5) * 4.0, w * 4.5);
    }
    if (i == 4) return opart(8, q * vec2(1.25, 1.25) + vec2(0.5 * mod(floor(q.y * 1.25), 2.0), 0.0), go, vec2(w * 1.4));
    vec2 cell = floor(q * 3.0), f = fract(q * 3.0) - 0.5;                                               // dots, each at its own moment
    float h = oaHash(cell), size = 0.10 + 0.40 * l * pow(0.5 + 0.5 * sin(OA_TAU * (h + go * (1.0 + floor(h * 3.0)))), 2.0);
    return oaFade(oaInk(length(f) - size, w * 3.0), 0.3, w * 3.0);
}

// a screen's picture: the ink, with the chord's colours flowing through its white
vec3 picture(int i, vec2 q, float w) {
    float l = lv[i], go = run[i];
    float v = ink(i, q, w, min(l, 1.0), go);
    vec2 s = q * 0.62 + float(i) * 3.7;
    s += 0.55 * vec2(noise(s * 1.3 + vec2(go * 0.7, 3.0)), noise(s * 1.3 + vec2(8.0, -go * 0.6))) - 0.27;
    float field = noise(s * 1.7 + vec2(0.0, go * 0.45)) * 0.72 + noise(s * 3.6 - go * 0.3) * 0.28, e = max(w * 1.6, 0.004);
    vec3 paper = vec3(0.95);
    paper = mix(paper, cC, smoothstep(0.44 + e, 0.44 - e, field));
    paper = mix(paper, cB, smoothstep(0.35 + e, 0.35 - e, field));
    paper = mix(paper, cA, smoothstep(0.55 - e, 0.55 + e, field));
    vec3 back = mix(vec3(0.012), cA * 0.10, smoothstep(0.52, 0.60, field));
    if (i == 0) paper = mix(paper, vec3(1.35), hat * step(abs(floor(q.y * 1.6 + go) - floor(1.6 * 1.1 + go)), 0.5));
    if (i == 4) {                                                        // the organ: a note a tile
        vec2 c = floor(q * 1.25 + vec2(0.5 * mod(floor(q.y * 1.25), 2.0), 0.0));
        float k = mod(c.x + c.y * 2.0, 3.0);
        paper = mix(paper, k < 0.5 ? cA : (k < 1.5 ? cB : cC), 0.75);
    }
    vec3 c = mix(back, paper, v);
    float edge = min(1.0 - abs(q.x), PANEL.y / PANEL.x - abs(q.y));       // a rainbow round it: the chord, once round
    float along = atan(q.y * 0.5, q.x) / OA_TAU;
    vec3 rim = foil(along + 0.1 * go, u_hue + mod(7.0 * (max(noteOf(0), u_key) - u_key), 12.0) / 12.0, 0.16);
    c = mix(c, rim, smoothstep(0.075 + e, 0.075 - e, edge));
    return c * (0.38 * smoothstep(0.0, 0.08, l) + 1.0 * l);               // lit while it plays, brighter as it gets louder
}

// the light a screen throws into the room
vec3 throws(int i) { return (mix(cA, vec3(1.0), 0.30) * 0.45 + 0.30 * cB + 0.18 * cC) * lv[i]; }

// ------------------------------------------------------------------ the room

vec2 boxAt(vec3 ro, vec3 rd, vec3 c, vec3 u, vec3 n, vec3 h, out vec3 at, out vec3 face) {
    vec3 o = ro - c, a = vec3(dot(o, u), o.y, dot(o, n)), d = vec3(dot(rd, u), rd.y, dot(rd, n));
    vec3 inv = 1.0 / d, k = abs(inv) * h, t0 = -inv * a - k, t1 = -inv * a + k;
    float t = max(max(t0.x, t0.y), t0.z), end = min(min(t1.x, t1.y), t1.z);
    if (t > end || t < 0.0) return vec2(1e3, 0.0);
    at = a + d * t;
    face = -sign(d) * step(t0.yzx, t0.xyz) * step(t0.zxy, t0.xyz);
    return vec2(t, 1.0);
}

// what the screens' light does to a surface
vec3 lightAt(vec3 p, vec3 n, float gloss) {
    vec3 sum = vec3(0.0);
    for (int i = 0; i < N; i++) {
        vec3 d = pc[i] - p;
        d.y = clamp(d.y, -PANEL.y, PANEL.y) * 0.5 + d.y * 0.5;
        float r2 = dot(d, d);
        vec3 w = d / sqrt(r2);
        sum += throws(i) * max(dot(n, w), 0.0) * (0.10 + 0.90 * max(-dot(w, pn[i]), 0.0)) / (0.35 + r2);
    }
    return sum + vec3(0.75, 0.80, 1.0) * crash * 0.25 * max(0.3 + 0.7 * n.y, 0.0);
}

// a loudspeaker's front, at its place a: two cones that go in and out
vec3 speaker(int i, vec3 a, vec3 face, vec3 rd, vec3 n, vec3 u, vec3 lit) {
    vec3 body = vec3(0.035, 0.036, 0.042) * (0.6 + 1.6 * lit) + lit * 0.012;
    if (face.z < 0.5) return body;
    vec3 d = vec3(dot(rd, u), rd.y, dot(rd, n));
    float out_ = (i == 0 ? max(kick, 0.35 * lv[0]) : lv[i]);
    vec3 c = body;
    for (int k = 0; k < 2; k++) {
        vec2 mid = vec2(0.0, k == 0 ? -0.15 : 0.18);
        float R = k == 0 ? 0.108 : 0.076;
        vec2 q = a.xy - mid;
        float r = length(q);
        if (r > R * 1.12) continue;
        if (r > R) { c = mix(vec3(0.10), cA * 0.9 * lv[i], 0.6) + lit * 0.08; continue; }           // its ring, lit by the stem
        float push = (out_ * 0.055 - 0.012) * (k == 0 ? 1.0 : 0.5), z = 0.0, was = 0.0;
        for (int j = 0; j < 14; j++) {                                                                // into the bowl
            z = float(j) * 0.0065;
            vec2 at = q + d.xy / max(-d.z, 0.15) * z;
            float x = min(length(at) / R, 1.0), deep = x < 0.36 ? 0.052 - 0.022 * sqrt(max(1.0 - x * x / 0.13, 0.0)) : 0.070 * (1.0 - smoothstep(0.30, 1.0, x));
            deep -= push * (1.0 - smoothstep(0.78, 1.0, x));
            if (z >= deep) break;
        }
        vec2 at = q + d.xy / max(-d.z, 0.15) * z;
        float x = min(length(at) / R, 1.0);
        vec2 way = at / max(length(at), 1e-4);
        float slope = x < 0.36 ? 0.9 * x / 0.36 : (x < 0.80 ? -0.75 : 1.2 * cos((x - 0.9) * 28.0));
        vec3 nn = normalize(vec3(way * slope, 1.0));
        float shine = pow(max(dot(nn, normalize(vec3(0.25, 0.55, 0.8))), 0.0), 14.0);
        c = (x < 0.36 ? vec3(0.09) : (x < 0.80 ? vec3(0.045) : vec3(0.02))) * (0.5 + 1.8 * lit) + shine * (0.10 + 0.9 * lit) * (0.35 + 0.65 * out_);
        c += cA * 0.30 * out_ * lv[i] * smoothstep(0.95, 0.40, x);
    }
    return c;
}

// the first thing along a ray, as seen; w: how wide a pixel is per unit of way; t: how far
vec3 trace(vec3 ro, vec3 rd, float w, float gone, out float t, out int what, out vec3 where) {
    t = 1e3; what = 0;
    vec3 col = vec3(0.0), at, face, keepAt, keepFace;
    int which = 0;
    for (int i = 0; i < N; i++) {
        vec2 h = boxAt(ro, rd, pc[i], pu[i], pn[i], PANEL, at, face);
        if (h.x < t) { t = h.x; what = 1; which = i; keepAt = at; keepFace = face; }
        h = boxAt(ro, rd, sc[i], pu[i], pn[i], BOX, at, face);
        if (h.x < t) { t = h.x; what = 2; which = i; keepAt = at; keepFace = face; }
    }
    if (rd.y < 0.0 && -ro.y / rd.y < t) { t = -ro.y / rd.y; what = 3; }
    if (rd.y > 0.0 && (ROOF - ro.y) / rd.y < t) { t = (ROOF - ro.y) / rd.y; what = 4; }
    float a = dot(rd.xz, rd.xz), b = dot(ro.xz, rd.xz), c = dot(ro.xz, ro.xz) - WALL * WALL, q = b * b - a * c;
    if (q > 0.0) {
        float far = (-b + sqrt(q)) / a;
        if (far > 0.0 && far < t && (ro + rd * far).z > -2.6) { t = far; what = 5; }
    }
    vec3 p = where = ro + rd * t;
    float px = (t + gone) * w;
    if (what == 1) {
        vec3 n = pu[which] * keepFace.x + vec3(0, 1, 0) * keepFace.y + pn[which] * keepFace.z;
        if (keepFace.z > 0.5) {
            float slant = 1.0 / max(-dot(rd, pn[which]), 0.12);
            col = picture(which, keepAt.xy / PANEL.x, px * mix(1.0, slant, 0.5) / PANEL.x);
            col += 0.010 * lightAt(p + n * 0.01, n, 0.0);
        } else col = vec3(0.05) * lightAt(p, n, 0.0) + 0.002;
    } else if (what == 2) {
        vec3 n = pu[which] * keepFace.x + vec3(0, 1, 0) * keepFace.y + pn[which] * keepFace.z;
        col = speaker(which, keepAt, keepFace, rd, pn[which], pu[which], lightAt(p + n * 0.02, n, 0.0) + 0.05);
    } else if (what == 5) {
        vec3 n = -normalize(vec3(p.x, 0.0, p.z));
        float ang = atan(p.x, p.z) * WALL, seam = smoothstep(0.012, 0.004, abs(fract(ang / 1.1) - 0.5) * 1.1);
        col = vec3(0.17) * (0.65 + 0.5 * fbm(vec2(ang, p.y) * 2.3)) * lightAt(p, n, 0.0) * (1.0 - 0.6 * seam);
        for (int i = 0; i < N; i++) {                                    // the glow behind each screen
            vec2 d = vec2(atan(p.x, p.z) - atan(pc[i].x, pc[i].z), 0.0) * WALL;
            d = max(abs(vec2(d.x, p.y - pc[i].y)) - PANEL.xy * vec2(1.25, 1.0), 0.0);
            col += throws(i) * 0.16 * exp(-dot(d, d) * 7.0);
        }
    } else if (what == 4) {                                              // tubes, and the beams they hang from
        float r = length(p.xz), ang = atan(p.x, p.z);
        float tube = smoothstep(0.030, 0.018, abs(fract(ang * 9.0 / OA_TAU) - 0.5) * r * OA_TAU / 9.0) * step(1.0, r) * step(r, 2.9);
        float beam = smoothstep(0.05, 0.03, abs(fract(p.x * 0.9) - 0.5)) + smoothstep(0.05, 0.03, abs(fract(p.z * 0.9) - 0.5));
        col = tube * mix(cC, vec3(0.9, 0.95, 1.0), 0.35 + 0.65 * crash) * (0.16 + 2.6 * crash) + beam * 0.05 * lightAt(p, vec3(0, -1, 0), 0.0);
    }
    return col;
}

// polished concrete: it mirrors the room, and the colours lie on it in pools before what is playing
vec3 floorAt(vec3 p, vec3 rd, float gone, float w) {
    vec3 n = vec3(0.0, 1.0, 0.0);
    float worn = fbm(p.xz * 2.1), fine = noise(p.xz * 38.0);
    vec3 col = vec3(0.13, 0.13, 0.14) * (0.55 + 0.7 * worn + 0.12 * fine) * lightAt(p, n, 0.0);
    float pool = 0.0, ring = 0.0;
    for (int i = 0; i < N; i++) {
        vec3 c = pc[i] + pn[i] * 0.80;
        vec2 d = vec2(dot(p - c, pu[i]), dot(p - c, pn[i])) / vec2(0.62, 0.36);
        float m = 1.0 - length(d) + 0.75 * (fbm(p.xz * 1.9 + float(i) * 5.0) - 0.5);
        m -= 0.85 * (1.0 - min(lv[i] * 1.3, 1.0)) + 2.0 * smoothstep(0.06, 0.0, lv[i]);                       // it spreads as the stem gets louder, and dries up
        if (m > pool) { pool = m; ring = m * 3.2 - run[i] * 0.8; }
    }
    float wet = smoothstep(0.0, 0.03, pool);
    vec3 r = reflect(rd, n);
    float rough = mix(0.016, 0.004, wet);
    r = normalize(r + rough * (vec3(noise(p.xz * vec2(23.0, 9.0)), 0.5, noise(p.xz * vec2(9.0, 23.0) + 4.0)) - 0.5) * 2.0);
    float t; int what; vec3 at;
    vec3 m = trace(p + n * 0.002, r, w * mix(5.0, 1.5, wet), gone, t, what, at);
    float fre = 0.05 + 0.95 * pow(1.0 - max(-rd.y, 0.0), 4.0);
    col += m * mix(0.20 + 0.55 * fre, 0.45 + 0.5 * fre, wet) * exp(-t * 0.10);
    if (wet > 0.0) {
        vec3 film = foil(ring + 0.25, u_hue + mod(7.0 * (max(noteOf(0), u_key) - u_key), 12.0) / 12.0, 0.20);
        float line = 0.5 + 0.5 * oaWave(ring * 1.5, gone * w * 6.0);
        col = mix(col, col * 0.75 + film * (0.10 + 0.34 * line) * (0.4 + 0.6 * dot(lightAt(p, n, 0.0), vec3(0.5))), wet * 0.85);
    }
    return col;
}

vec3 look(vec3 ro, vec3 rd, float w) {
    float t; int what; vec3 p;
    vec3 col = trace(ro, rd, w, 0.0, t, what, p);
    if (what == 3) col = floorAt(p, rd, t, w);
    float mist = 0.5 + 0.8 * fbm(rd.xy * 2.0 + vec2(iTime * 0.04, -iTime * 0.02));
    for (int i = 0; i < N; i++) {                                        // the air before the screens glows
        vec3 c = pc[i] + pn[i] * 0.25 - ro;
        float s = clamp(dot(c, rd), 0.0, t);
        vec3 d = rd * s - c;
        d.y = max(abs(d.y) - PANEL.y * 0.8, 0.0);
        col += throws(i) * 0.050 * mist * exp(-dot(d, d) * 2.6);
    }
    return col;
}

// the tour: a screen a bar, arriving on the one; then two bars of all of them
void camera(out vec3 ro, out vec3 to, out float lens) {
    float n = float(N), b = mod(u_bar + 1e-4, n + 2.0), k = floor(b), f = b - k;
    vec3 at, face, right;
    float go = smoothstep(0.62, 1.0, f), place = min(k + (k < n - 1.0 ? go : 0.0), n - 1.0);
    stand(place, at, face, right);
    float hop = sin(3.14159 * (k < n - 1.0 ? go : 0.0));                 // back a little on the way from one to the next
    ro = at + face * (2.05 - 0.22 * f * (1.0 - go) + 0.35 * hop) + right * (0.30 - 0.18 * f);
    ro.y = 1.00;
    to = vec3(at.x, 1.08, at.z) + face * 0.10;
    lens = 1.62;
    float in_ = clamp(b - n, 0.0, 2.0) * 0.5, all = u_tour < 0.5 ? 1.0 : (k < n - 1.0 ? 0.0 : (k < n ? go : (k < n + 1.0 ? 1.0 : 1.0 - go)));
    if (u_tour < 0.5) in_ = 0.5 + 0.5 * sin(u_bar * 0.35);
    vec3 r2 = vec3(0.55 * (in_ - 0.5), 1.25, -3.35 + 0.30 * in_), t2 = vec3(0.0, 1.08, 1.0);
    if (k >= n && u_tour > 0.5) stand(0.0, at, face, right);             // on the way back it goes to the first one
    if (k >= n && u_tour > 0.5) { ro = at + face * 2.05 + right * 0.30; ro.y = 1.00; to = vec3(at.x, 1.08, at.z) + face * 0.10; }
    ro = mix(ro, r2, all); to = mix(to, t2, all); lens = mix(lens, 1.20, all);
    if (flying()) { ro = flyEye(); to = flyTo(); lens = u_focal; }
}

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    build();
    vec3 ro, to;
    float lens;
    camera(ro, to, lens);
    vec3 f = normalize(to - ro), r = normalize(cross(vec3(0.0, 1.0, 0.0), f)), up = cross(f, r);
    float half_ = 0.5 * min(iResolution.x, iResolution.y), px = 1.4 / (half_ * lens * float(AA));
    vec3 col = vec3(0.0);
    for (int i = 0; i < AA * AA; i++) {
        vec2 o = (vec2(float(i % AA), float(i / AA)) + 0.5) / float(AA) - 0.5;
        vec2 uv = (fragCoord + o - 0.5 * iResolution.xy) / half_ - vec2(0.0, flying() ? 0.0 : u_high);
        uv = flyUv(uv, lens);
        vec3 c = look(ro, normalize(f * lens + r * uv.x + up * uv.y), px);
        col += c / (1.0 + 0.25 * max(c.r, max(c.g, c.b)));
    }
    col = col / float(AA * AA) * 1.32;
    vec2 v = fragCoord / iResolution.xy - 0.5;
    col *= 1.0 - 0.5 * dot(v, v);
    col = pow(clamp(col, 0.0, 1.0), vec3(0.80));
    fragColor = vec4(col + (oaHash(fragCoord + fract(iTime) * 61.0) - 0.5) / 255.0, 1.0);
}
