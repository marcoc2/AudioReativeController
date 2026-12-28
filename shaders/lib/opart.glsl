// The op-art vocabulary shared by ARC's shaders (included by name: opart.glsl): patterns in black and
// white, an iridescent foil and a mirror. Motifs from Pai Lactobacillus's work (see
// BACKLOG_PAI_LACTOBACILLUS.md), drawn from scratch. License: MIT.
//
//   opart(id, uv, phase, w)   a pattern at uv, 0 black .. 1 white, one period (or tile) per unit
//                             of uv; phase 0..1 moves it one whole period (dots, 2: swells them);
//                             w is the size of a pixel in uv units, per axis: finer than that the
//                             pattern fades to its own grey instead of boiling
//       0 checker   1 stripes   2 dots   3 zigzag   4 rings   5 nested squares
//       6 meander   7 QR code   8 nested hexagons
//   foil(x, hue, spread)      rainbow film: the hue runs `spread` of the wheel each way from `hue`
//                             and back as x goes round 0..1, with a sheen
//   mirror(uv, n)             uv folded into one of n mirrored sectors round the origin

const float OA_TAU = 6.2831853;

float oaHash(vec2 p) {
    vec3 q = fract(vec3(p.xyx) * 0.1031);
    q += dot(q, q.yzx + 33.33);
    return fract((q.x + q.y) * q.z);
}

// ink from a signed distance (negative: white), both in uv units, w a pixel
float oaInk(float d, float w) { return clamp(0.5 - d / max(w, 1e-5), 0.0, 1.0); }

// a pattern too fine for the pixel turns into its average
float oaFade(float v, float mean, float w) { return mix(v, mean, smoothstep(0.35, 0.9, w)); }

// a square wave of period 1, -1..1, averaged over a pixel w wide
float oaWave(float x, float w) {
    w = max(w, 1e-5);
    vec2 e = x + vec2(-0.5, 0.5) * w;
    vec2 tri = abs(fract(e) - 0.5) * 2.0;      // its integral, a triangle wave (slope 2 * wave)
    return (tri.x - tri.y) / (2.0 * w);
}

float oaSeg(vec2 p, vec2 a, vec2 b) {
    vec2 pa = p - a, ba = b - a;
    return length(pa - ba * clamp(dot(pa, ba) / dot(ba, ba), 0.0, 1.0));
}

float oaMeander(vec2 uv, float w) {            // a Greek key, 6 x 5 to a tile
    vec2 p = fract(uv) * vec2(6.0, 5.0);
    float d = 1e9;
    for (int i = -1; i <= 1; i++) {            // its neighbours along the band run into it
        vec2 q = p - vec2(6.0 * float(i), 0.0);
        d = min(d, oaSeg(q, vec2(0.5, 0.5), vec2(5.5, 0.5)));
        d = min(d, oaSeg(q, vec2(0.5, 0.5), vec2(0.5, 4.5)));
        d = min(d, oaSeg(q, vec2(0.5, 4.5), vec2(4.5, 4.5)));
        d = min(d, oaSeg(q, vec2(4.5, 4.5), vec2(4.5, 2.5)));
        d = min(d, oaSeg(q, vec2(4.5, 2.5), vec2(2.5, 2.5)));
        d = min(d, oaSeg(q, vec2(5.5, 0.5), vec2(6.5, 0.5)));
    }
    return oaFade(oaInk(d - 0.27, w * 6.0), 0.45, w * 3.0);
}

float oaQr(vec2 uv, float w) {                 // one code to a tile: 21 modules, three eyes
    vec2 tile = floor(uv), m = floor(fract(uv) * 23.0) - 1.0;      // a white module all round
    if (min(m.x, m.y) < 0.0 || max(m.x, m.y) > 20.0) return oaFade(1.0, 0.55, w * 12.0);
    vec2 c = vec2(m.x > 10.0 ? 17.0 : 3.0, m.y > 10.0 ? 17.0 : 3.0);
    vec2 e = abs(m - c);
    float r = max(e.x, e.y), v;
    bool eye = !(m.x > 10.0 && m.y < 10.0);    // the corner without one: bottom right
    if (eye && r <= 4.0) v = (r == 2.0 || r == 4.0) ? 1.0 : 0.0;
    else v = step(0.5, oaHash(m + tile * 37.0 + 5.0));
    return oaFade(v, 0.55, w * 12.0);
}

float oaHexDist(vec2 p) { p = abs(p); return max(p.y, p.x * 0.8660254 + p.y * 0.5); }

float opart(int id, vec2 uv, float phase, vec2 w) {
    float wm = max(w.x, w.y);
    if (id == 0) return 0.5 + 0.5 * oaWave(uv.x + phase, w.x) * oaWave(uv.y, w.y);
    if (id == 1) return 0.5 + 0.5 * oaWave(uv.x + uv.y + phase, w.x + w.y);
    if (id == 2) return oaFade(oaInk(length(fract(uv) - 0.5) - 0.32 - 0.14 * phase, wm), 0.35, wm);
    if (id == 3) return 0.5 + 0.5 * oaWave(uv.y + abs(fract(uv.x) - 0.5) * 1.6 + phase, w.y + 1.6 * w.x);
    vec2 c = fract(uv) - 0.5;
    if (id == 4) return 0.5 + 0.5 * oaWave(length(c) * 5.0 - phase, wm * 5.0);
    if (id == 5) return 0.5 + 0.5 * oaWave(max(abs(c.x), abs(c.y)) * 5.0 - phase + 0.25, wm * 5.0);
    if (id == 6) return oaMeander(uv + vec2(phase, 0.0), wm);
    if (id == 7) return oaQr(uv, wm);
    return 0.5 + 0.5 * oaWave(oaHexDist(c) * 5.0 - phase, wm * 5.0);
}

vec3 foil(float x, float hue, float spread) {
    float run = abs(fract(x) - 0.5) * 4.0 - 1.0;                    // -1..1..-1: no seam
    vec3 c = clamp(abs(fract(hue + spread * run + vec3(0.0, 2.0 / 3.0, 1.0 / 3.0)) * 6.0 - 3.0) - 1.0, 0.0, 1.0);
    float sheen = pow(0.5 + 0.5 * cos(OA_TAU * (x * 2.0 + 0.15)), 10.0);
    return mix(c, vec3(1.0), 0.45 * sheen);
}

vec2 mirror(vec2 uv, float n) {
    float s = OA_TAU / max(n, 1.0), a = atan(uv.y, uv.x);
    a = abs(a - s * floor(a / s + 0.5));
    return length(uv) * vec2(cos(a), sin(a));
}
