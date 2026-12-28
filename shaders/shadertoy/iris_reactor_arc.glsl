// title: Iris reactor (a ring for each drum, one tooth a hit)
// url: (written for ARC, not from Shadertoy)
// author: ARC
// license: MIT
// iChannel0: none
// notes: an op-art eye made of gears (motif from Pai Lactobacillus's Visual Therapy 16 and its
//        posters: toothed rings, polar QR and meanders, rainbow hoops, a pupil; written from
//        scratch, patterns in shaders/lib/opart.glsl). Every ring is a ratchet: it stands still
//        and jumps one tooth on each hit of its drum, the kick the big outer gear, the snare
//        the middle one the other way, the hat the fine inner one. The tooth that lands under the
//        pointer at the top is painted in the colour of the chord's root, and the last ones stay
//        behind it, fading: the ring keeps the hits it was given. Between them runs the circle of fifths, the key's
//        tonic at the top: the chord's notes are arcs of colour at their places on it, and they
//        colour the field outside in their directions. Black and white is the rhythm, the
//        rainbow the harmony.
//          u_kick_n     kicks so far ({count: .., per: song}): the outer gear, 12 teeth
//          u_kick_t     seconds since the last ({since: ..}): its spring
//          u_kick       pulse 1 -> 0: the whole iris jolts outward
//          u_snare_n    snares so far: the middle gear, 16 teeth, the other way round
//          u_snare_t    seconds since the last snare
//          u_snare      pulse 1 -> 0: its ring in negative
//          u_hat_n      hats so far: the inner gear, 32 teeth
//          u_hat_t      seconds since the last hat
//          u_crash      pulse 1 -> 0: a wave of negative from the pupil out over everything
//          u_bass       0..1: the pupil opens
//          u_voice      0..1: the hoop of light round the pupil
//          u_chord      the chord now, packed ({struck: .., part: notes})
//          u_chord_was  the chord before it (ago: 1), fading out
//          u_chord_t    seconds since the chord came ({struck: .., part: since})
//          u_play       0..1: how hard the chord is played (a stem's level): the length of the arcs
//          u_key        the key's tonic, 0..11 (C = 0): the note at the top of the circle of fifths
//          u_bar        the song's place in bars ({bar: {steady: true}}): the patterns move on to the
//                       next ring at each bar, sweeping round, and the field flows out a tile a bar
//          u_hue        the tonic's colour, 0..1 round the wheel; a fifth up is a twelfth further
//          u_high       how far up the frame the eye sits, in half its short side

#include "opart.glsl"

uniform float u_kick_n = 3.0;
uniform float u_kick_t = 1.0;
uniform float u_kick = 0.0;
uniform float u_snare_n = 2.0;
uniform float u_snare_t = 1.0;
uniform float u_snare = 0.0;
uniform float u_hat_n = 7.0;
uniform float u_hat_t = 1.0;
uniform float u_crash = 0.0;
uniform float u_bass = 0.3;
uniform float u_voice = 0.3;
uniform float u_chord = 12861.0;
uniform float u_chord_was = 0.0;
uniform float u_chord_t = 1.0;
uniform float u_play = 0.6;
uniform float u_key = 0.0;
uniform float u_bar = 4.5;
uniform float u_hue = 0.95;
uniform float u_high = 0.0;

const int AA = 3;             // samples a pixel, each way
const float WHITE = 0.94, BLACK = 0.012;

vec3 hueOf(float h) { return clamp(abs(fract(h + vec3(0.0, 2.0 / 3.0, 1.0 / 3.0)) * 6.0 - 3.0) - 1.0, 0.0, 1.0); }

vec3 paper(float ink) { return vec3(mix(BLACK, WHITE, ink)); }

// a ratchet's spring: from one tooth to the next, a little past it and back
float settle(float t) { return 1.0 - exp(-24.0 * max(t, 0.0)) * cos(40.0 * max(t, 0.0)); }

// the crash's wave of negative, going out from the pupil
float swapAt(float r) {
    if (u_crash <= 0.0) return 0.0;
    float head = (1.0 - u_crash) * 3.6;
    return step(r, head) * step(head - 1.3, r);
}

float negative(float ink, float amount) { return mix(ink, 1.0 - ink, clamp(amount, 0.0, 1.0)); }

// the five patterns the rings take turns with, moving on one ring at each bar, swept round from the top
int turnOf(int ring, float a) {
    float bar = floor(u_bar), here = fract(a) < fract(u_bar) * 5.0 ? 0.0 : -1.0;
    int k = int(mod(bar + here + float(ring) + 50.0, 5.0));
    return k == 0 ? 0 : k == 1 ? 7 : k == 2 ? 6 : k == 3 ? 5 : 3;
}

// the colour of the chord's root (its lowest note)
float rootHue() {
    float p = mod(floor(u_chord + 0.5), 128.0);
    return u_hue + (u_chord > 0.5 ? mod(7.0 * (p - floor(u_key + 0.5)), 12.0) / 12.0 : 0.0);
}

// one drum's gear at angle a (turns, clockwise from the top) and height y (0 its foot .. 1 its
// teeth's tips): n hits so far, t since the last, going round dir with N teeth; the pattern has kx
// tiles a tooth and ky up; w a pixel in turns and in y. alpha 0 where one sees through between teeth.
vec4 gear(int ring, float a, float y, float n, float t, float dir, float N, float kx, float ky, float neg, vec2 w) {
    float u = dir * a * N - (n - 1.0 + settle(t)), j = floor(u + 0.5), x = u - j;
    float tooth = mix(0.37, 0.27, clamp((y - 0.62) / 0.38, 0.0, 1.0));
    if (y > 0.62 && abs(x) > tooth) return vec4(0.0);
    float cell = mod(j, N), ink = opart(turnOf(ring, a), vec2((cell + x + 0.5) * kx, y * ky), 0.0, vec2(w.x * N * kx, w.y * ky));
    if (oaHash(vec2(cell, float(ring) * 7.0 + 3.0)) > 0.5) ink = 1.0 - ink;   // some teeth in negative, or a turn would not show
    ink = negative(ink, neg);
    float rim = min(y / 0.05, min((1.0 - y) / 0.05, y > 0.62 ? (tooth - abs(x)) / 0.05 : 1e3));     // its outline
    if (y > 0.57 && y < 0.62 && abs(x) > tooth) rim = min(rim, (0.62 - y) / 0.05);
    ink = rim < 1.0 ? negative(1.0, neg) : ink;
    vec3 col = paper(ink);
    float kept = 7.0, back = mod(j + n, N);                             // hits ago this tooth was under the pointer
    if (back < kept && n > back) {
        float fresh = 1.0 - back / kept;
        vec3 c = hueOf(rootHue() + 0.022 * back);
        col = mix(col, c * (0.25 + 0.75 * ink), 0.15 + 0.85 * fresh);
        if (back < 0.5) col = mix(col, vec3(1.0), 0.95 * exp(-9.0 * max(t, 0.0)));
    }
    return vec4(col, 1.0);
}

// the pointer a gear clicks against, at the top: a foil wedge that hops as a tooth goes by
void pointer(inout vec3 col, vec2 p, float tip, float size, float t, float px) {
    float hop = 0.55 * size * exp(-14.0 * max(t, 0.0)) * step(t, 5.0);
    vec2 q = p - vec2(0.0, tip + hop);                                  // the wedge's point, looking in
    float d = max(abs(q.x) * 1.9 - q.y, q.y - size) / 1.5;
    col = mix(col, vec3(0.0), oaInk(d - 0.012, px));
    col = mix(col, foil(q.y / size * 0.5 + 0.1, u_hue + 0.5, 0.12), oaInk(d, px));
}

// how much of note k of a packed chord sits at angle a: x inside its arc of the given half length, y its place
vec2 arc(float packed_, int k, float a, float half_) {
    int v = int(packed_ + 0.5);
    if (v <= 0) return vec2(0.0);
    int s1 = (v / 128) % 32, s2 = (v / 4096) % 32, s3 = (v / 131072) % 32;
    int p = v % 128;
    if (k >= 1) { if (s1 == 0) return vec2(0.0); p += s1; }
    if (k >= 2) { if (s2 == 0) return vec2(0.0); p += s2; }
    if (k >= 3) { if (s3 == 0) return vec2(0.0); p += s3; }
    float at = mod(7.0 * (float(p) - floor(u_key + 0.5)), 12.0) / 12.0, off = abs(fract(a - at + 0.5) - 0.5);
    return vec2(step(off, half_), at);
}

// the chord's colour at angle a: rgb, and how much (1 now, less as an old one goes)
vec4 chordAt(float a, float half_) {
    float come = 1.0 - exp(-14.0 * max(u_chord_t, 0.0));
    vec4 c = vec4(0.0);
    for (int k = 0; k < 4; k++) {
        vec2 was = arc(u_chord_was, k, a, half_);
        float left = was.x * exp(-7.0 * max(u_chord_t, 0.0));
        if (left > c.a) c = vec4(hueOf(u_hue + was.y), left);
    }
    for (int k = 0; k < 4; k++) {
        vec2 now = arc(u_chord, k, a, half_ * come);
        if (now.x > 0.0) c = vec4(hueOf(u_hue + now.y), 1.0);
    }
    return c;
}

// outside the iris: conformal polar tiles running outward for ever, coloured where the chord's notes point
vec3 field(vec2 p, float r, float a, float px) {
    const float N = 24.0;
    vec2 q = vec2(a * N, log(r) * N / OA_TAU - u_bar - 0.22 * u_kick * u_kick);
    vec2 tile = vec2(mod(floor(q.x), N), floor(q.y));
    float deal = oaHash(vec2(min(tile.x, N - 1.0 - tile.x), tile.y) + 11.0);        // the same left and right, as in a mirror
    int id = deal < 0.40 ? 5 : deal < 0.62 ? 7 : deal < 0.82 ? 6 : 0;
    float w = px * N / (OA_TAU * r), k = id == 0 ? 2.0 : 1.0;
    float ink = opart(id, vec2(tile.x + fract(q.x), q.y) * k, id == 5 ? u_bar : 0.0, vec2(w * k));
    ink = negative(ink, swapAt(r));
    vec4 c = chordAt(a, 0.5 / 12.0);
    vec3 col = paper(ink) * 0.62;
    col = mix(col, ink * c.rgb * (0.75 + 0.5 * u_play) + 0.03 * c.rgb, c.a);
    float seam = abs(fract(a * 12.0) - 0.5) - 0.5;                       // hairlines between the twelve directions
    return mix(col, vec3(0.0), oaInk(-seam * OA_TAU * r / 12.0 - 0.004, px));
}

vec3 look(vec2 p, float px) {
    float r = length(p) / (1.0 + 0.055 * u_kick * u_kick), a = fract(atan(p.x, p.y) / OA_TAU);
    float R0 = 0.10 + 0.17 * clamp(u_bass, 0.0, 1.0);                    // the pupil
    float s = (r - R0) / (1.0 - R0), ps = px / (1.0 - R0);               // 0 its edge .. 1 the big gear's tips
    float wa = px / (OA_TAU * max(r, 0.02)), swap = swapAt(r);
    vec3 col;
    vec4 g;
    if (s >= 1.0) return field(p, r, a, px) * mix(0.25, 1.0, smoothstep(0.0, 0.10, s - 1.0));
    if (s < 0.0) {                                                       // a well: rings falling into the dark
        float z = r / R0, ink = opart(1, vec2(log(max(z, 0.02)) * 1.6 + u_bar * 2.0, 0.0), 0.0, vec2(px / R0 / max(z, 0.02) * 1.6, 0.0));
        col = hueOf(u_hue + 0.15 * z) * ink * pow(z, 3.0) * 0.55;
        float glint = length(p / R0 - vec2(-0.34, 0.38));
        return mix(col, vec3(1.0), oaInk(glint - 0.13, px / R0));
    }
    if (s < 0.075) {                                                     // the voice's hoop
        vec3 c = foil(a * 2.0 - u_bar * 0.5, u_hue + 0.55, 0.5);
        return c * (0.22 + 1.1 * u_voice) + 0.55 * u_voice * u_voice;
    }
    if (s < 0.215) {                                                     // polar QR, falling into the pupil
        float N = 10.0, v = log(r) * N / OA_TAU + u_bar * 0.5;
        float ink = opart(7, vec2(a * N, v), 0.0, vec2(wa * N));
        return paper(negative(ink, swap)) * 0.9;
    }
    if (s < 0.235) return foil(a * 3.0 + u_bar * 0.25, u_hue + 0.3, 0.5);
    if (s < 0.41) {                                                      // the hat
        float y = (s - 0.235) / 0.175;
        g = gear(2, a, y, u_hat_n, u_hat_t, 1.0, 32.0, 0.5, 1.0, swap, vec2(wa, ps / 0.175));
        return mix(vec3(BLACK), g.rgb, g.a);
    }
    if (s < 0.435) return foil(a * 2.0 - u_bar * 0.25, u_hue + 0.6, 0.5);
    if (s < 0.635) {                                                     // the snare
        float y = (s - 0.435) / 0.20;
        g = gear(1, a, y, u_snare_n, u_snare_t, -1.0, 16.0, 1.0, 1.0, max(swap, step(0.45, u_snare)), vec2(wa, ps / 0.20));
        return mix(vec3(BLACK), g.rgb, g.a);
    }
    if (s < 0.745) {                                                     // the circle of fifths
        float y = (s - 0.635) / 0.11;
        col = vec3(0.035);
        float dotd = length(vec2((fract(a * 12.0 + 0.5) - 0.5) / 12.0 * OA_TAU * r, (y - 0.5) * 0.11 * (1.0 - R0)));
        col = mix(col, vec3(0.5), oaInk(dotd - 0.011, px));
        vec4 c = chordAt(a, (0.012 + 0.030 * clamp(u_play, 0.0, 1.0)));
        float in_ = step(0.10, y) * step(y, 0.90);
        return mix(col, c.rgb * (0.85 + 0.35 * u_play) + 0.12, c.a * in_);
    }
    float y = (s - 0.745) / 0.255;                                       // the kick
    g = gear(0, a, y, u_kick_n, u_kick_t, 1.0, 12.0, 2.0, 1.0, swap, vec2(wa, ps / 0.255));
    return mix(field(p, r, a, px) * 0.22, g.rgb, g.a);
}

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    float half_ = 0.5 * min(iResolution.x, iResolution.y), px = 1.0 / half_;
    vec3 col = vec3(0.0);
    vec2 p;
    for (int i = 0; i < AA * AA; i++) {
        vec2 o = (vec2(float(i % AA), float(i / AA)) + 0.5) / float(AA) - 0.5;
        p = (fragCoord + o - 0.5 * iResolution.xy) / half_ - vec2(0.0, u_high);
        col += clamp(look(p, px / float(AA)), 0.0, 1.0);
    }
    col /= float(AA * AA);
    p = (fragCoord - 0.5 * iResolution.xy) / half_ - vec2(0.0, u_high);
    float R0 = 0.10 + 0.17 * clamp(u_bass, 0.0, 1.0), k = 1.0 + 0.055 * u_kick * u_kick;
    pointer(col, p, (R0 + (1.0 - R0) * 0.955) * k, 0.11, u_kick_t, px);
    pointer(col, p, (R0 + (1.0 - R0) * 0.600) * k, 0.075, u_snare_t, px);
    pointer(col, p, (R0 + (1.0 - R0) * 0.385) * k, 0.055, u_hat_t, px);
    fragColor = vec4(col, 1.0);
}
