// title: Op-art room (a ring that winds up a turn a bar)
// url: (written for ARC, not from Shadertoy)
// author: ARC
// license: MIT
// iChannel0: none
// notes: a small room of op-art, and hanging in it a square ring held by a clasp (motif from Pai
//        Lactobacillus's Visual Therapy 11, 12 and 13: chequered rooms in perspective, a flat wall
//        of colour at the back, a twisted zebra ring, triangular rainbow tubes; written from
//        scratch, patterns in shaders/lib/opart.glsl). The clasp winds the ring one full turn more at
//        each bar, and lets it all go when a new phrase begins: how tightly it is wound is how far
//        into the phrase the song is. Behind it hang triangles of light, one for each note of
//        the chord: the lower the note the bigger, its colour its place on the circle of fifths (as in
//        iris_reactor_arc). They light the room. Black and white is the rhythm, colour the harmony.
//          u_bar        the song's place in bars ({bar: {steady: true}}): winds the ring, turns it, and
//                       makes the squares on the wall run
//          u_phrase     bars in a phrase; at each new one the ring unwinds and the walls change patterns
//          u_phrase_at  the bar a phrase begins at, counted from 0
//          u_kick       pulse 1 -> 0: the room lunges (the lens opens and the camera steps in; the
//                       ring keeps its size)
//          u_snare_n    snares so far ({count: .., per: song}): each swaps the walls' black and white
//          u_snare_t    seconds since the last snare: the swap runs from the back wall to the front
//          u_hat        pulse 1 -> 0: the light along the room's edges
//          u_crash      pulse 1 -> 0: the chord's colour floods the walls and drains away
//          u_bass       0..1: how thick the ring is
//          u_voice      0..1: the light of the back wall
//          u_play       0..1: how hard the chord is played: the triangles' light
//          u_chord      the chord now, packed ({struck: .., part: notes})
//          u_chord_was  the chord before it (ago: 1): each triangle goes from its note to the new one
//          u_chord_t    seconds since the chord came ({struck: .., part: since})
//          u_key        the key's tonic, 0..11 (C = 0)
//          u_hue        the tonic's colour, 0..1 round the wheel; a fifth up is a twelfth further
//          u_gloss      0..1: how much the floor and the ring mirror
//          u_high       how far up the frame the ring hangs, in half its short side

#include "opart.glsl"
#include "fly.glsl"

uniform float u_bar = 2.6;
uniform float u_phrase = 4.0;
uniform float u_phrase_at = 0.0;
uniform float u_kick = 0.0;
uniform float u_snare_n = 0.0;
uniform float u_snare_t = 9.0;
uniform float u_hat = 0.3;
uniform float u_crash = 0.0;
uniform float u_bass = 0.5;
uniform float u_voice = 0.5;
uniform float u_play = 0.7;
uniform float u_chord = 12848.0;
uniform float u_chord_was = 0.0;
uniform float u_chord_t = 9.0;
uniform float u_key = 0.0;
uniform float u_hue = 0.95;
uniform float u_gloss = 0.35;
uniform float u_high = 0.0;

const int AA = 2;             // samples a pixel, each way
const float BACK = 1.9;       // the back wall, behind the ring's middle
const float STAND = 2.15;     // the camera, before it
const float RING = 0.66;      // the ring's radius
const float TUBE = 0.034;     // half the width of a triangle's tube

// set once a frame in build()
vec2 room;                    // half the room's width and height
float wound, thick, phraseNo, swapHead;
mat3 pose;                    // the ring's own axes
float tri[4], turn_[4];       // each triangle: its inner radius (0: none), its angle
vec3 hue_[4];
vec3 rootHue, eye;

vec3 hueOf(float h) { return clamp(abs(fract(h + vec3(0.0, 2.0 / 3.0, 1.0 / 3.0)) * 6.0 - 3.0) - 1.0, 0.0, 1.0); }

float settle(float t) { return 1.0 - exp(-13.0 * max(t, 0.0)) * cos(19.0 * max(t, 0.0)); }

// note k of a packed chord, or -1
float noteOf(float packed_, int k) {
    int v = int(packed_ + 0.5), s1 = (v / 128) % 32, s2 = (v / 4096) % 32, s3 = (v / 131072) % 32;
    if (v <= 0 || (k > 0 && s1 == 0) || (k > 1 && s2 == 0) || (k > 2 && s3 == 0)) return -1.0;
    return float(v % 128 + (k > 0 ? s1 : 0) + (k > 1 ? s2 : 0) + (k > 2 ? s3 : 0));
}

float sizeOf(float p) { return p < 0.0 ? 0.0 : clamp(0.55 * exp2(-(p - 48.0) / 24.0), 0.14, 0.70); }

float placeOf(float p) { return mod(7.0 * (p - floor(u_key + 0.5)), 12.0) / 12.0; }

void build() {
    vec2 shape = iResolution.xy / min(iResolution.x, iResolution.y);
    room = vec2(clamp(shape.x, 1.0, 1.9), clamp(shape.y, 1.0, 1.4));
    // the winding: a turn more over the first beat of each bar; all let go as a phrase begins
    float phrase = max(1.0, floor(u_phrase + 0.5)), b = u_bar - floor(u_phrase_at + 0.5), bar = floor(b), in_ = b - bar;
    float k = mod(bar, phrase);
    phraseNo = floor(bar / phrase);
    float go = smoothstep(0.0, 0.25, in_);
    wound = k < 0.5 ? (phrase - 1.0) * exp(-11.0 * in_) * cos(16.0 * in_) : k - 1.0 + go;
    thick = 0.105 + 0.075 * clamp(u_bass, 0.0, 1.0);
    swapHead = BACK - max(u_snare_t, 0.0) * 34.0;
    // it hangs tilted towards the camera, swinging, and goes round in its own plane, the clasp with it
    float a = 0.80 * sin(OA_TAU * u_bar / 8.0), c = cos(a), s = sin(a), g = OA_TAU * u_bar / 8.0, cg = cos(g), sg = sin(g);
    float tilt = 1.02 + 0.22 * sin(OA_TAU * u_bar / 16.0), ct = cos(tilt), st = sin(tilt);
    pose = mat3(cg, 0.0, -sg, 0.0, 1.0, 0.0, sg, 0.0, cg) * mat3(1.0, 0.0, 0.0, 0.0, ct, st, 0.0, -st, ct) * mat3(c, 0.0, -s, 0.0, 1.0, 0.0, s, 0.0, c);
    float come = settle(u_chord_t), mixed = clamp(u_chord_t * 9.0, 0.0, 1.0);
    for (int i = 0; i < 4; i++) {
        float now = noteOf(u_chord, i), was = noteOf(u_chord_was, i);
        tri[i] = max(0.0, mix(sizeOf(was), sizeOf(now), come));
        vec3 cn = hueOf(u_hue + placeOf(now < 0.0 ? was : now)), cw = hueOf(u_hue + placeOf(was < 0.0 ? now : was));
        hue_[i] = mix(cw, cn, mixed);
        turn_[i] = OA_TAU * ((i == 1 ? -1.0 : 1.0) * u_bar / 24.0 + 0.5 * float(i) / 3.0) + OA_TAU / 3.0 * come;
    }
    rootHue = noteOf(u_chord, 0) < 0.0 ? hueOf(u_hue) : hue_[0];
}

// a triangle's tube: the distance to it, and where across it (w, -1 its inner edge .. 1 its outer)
float tube(vec3 p, int i, out float w) {
    w = 0.0;
    if (tri[i] < 0.02) return 1e3;
    p.z -= 0.35 + 0.42 * float(i);
    float c = cos(turn_[i]), s = sin(turn_[i]);
    vec2 q = mat2(c, s, -s, c) * p.xy;
    float d2 = max(-q.y, 0.5 * q.y + 0.8660254 * abs(q.x)) - tri[i];
    w = d2 / TUBE;
    vec2 g = abs(vec2(d2, p.z)) - TUBE;
    return min(max(g.x, g.y), 0.0) + length(max(g, 0.0));
}

// the ring, in its own axes: distance; phi round it (0 at the clasp), and the place on its square section
float ring(vec3 q, out float phi, out vec2 sec) {
    phi = atan(q.z, q.x);
    phi = phi < 0.0 ? phi + OA_TAU : phi;
    vec2 m = vec2(length(q.xz) - RING, q.y);
    float a = wound * phi + OA_TAU * u_bar / 8.0, c = cos(a), s = sin(a);
    sec = mat2(c, s, -s, c) * m;
    vec2 g = abs(sec) - thick * 0.80;
    return min(max(g.x, g.y), 0.0) + length(max(g, 0.0)) - thick * 0.10;
}

float clasp(vec3 q) {
    vec3 g = abs(q - vec3(RING, 0.0, 0.0)) - vec3(thick * 1.30, thick * 1.30, 0.085);
    return min(max(g.x, max(g.y, g.z)), 0.0) + length(max(g, 0.0)) - 0.03;
}

// the nearest thing in the room: what is 1 the ring, 2 the clasp, 3.. the triangles
float map(vec3 p, out int what) {
    float phi, w;
    vec2 sec;
    vec3 q = pose * p;
    float d = length(vec2(length(q.xz) - RING, q.y)) - thick * 1.4;
    what = 1;
    if (d < 0.12) {
        // twisted: slower the tighter it is wound
        float bend = thick * wound / (RING - thick);
        d = ring(q, phi, sec) / sqrt(1.0 + bend * bend);
    }
    float e = clasp(q);
    if (e < d) { d = e; what = 2; }
    for (int i = 0; i < 4; i++) { e = tube(p, i, w); if (e < d) { d = e; what = 3 + i; } }
    return d;
}

float mapd(vec3 p) { int w; return map(p, w); }

vec3 normalAt(vec3 p) {
    vec2 e = vec2(0.0012, -0.0012);
    return normalize(e.xyy * mapd(p + e.xyy) + e.yyx * mapd(p + e.yyx) + e.yxy * mapd(p + e.yxy) + e.xxx * mapd(p + e.xxx));
}

// the ring's shadow, from a lamp under the ceiling (the triangles are light, they cast none)
float shadow(vec3 p, vec3 lamp) {
    vec3 l = lamp - p;
    float far = length(l), t = 0.04, k = 1.0;
    l /= far;
    for (int i = 0; i < 26; i++) {
        vec3 q = pose * (p + l * t);
        float phi; vec2 sec;
        float d = length(vec2(length(q.xz) - RING, q.y)) - thick * 1.25;
        if (d < 0.05) d = min(ring(q, phi, sec) * 0.6, clasp(q));
        k = min(k, 9.0 * d / t);
        if (k < 0.01 || t > far) break;
        t += clamp(d, 0.03, 0.4);
    }
    return clamp(k, 0.0, 1.0);
}

// what the triangles throw on a surface
vec3 spill(vec3 p, vec3 n) {
    vec3 c = vec3(0.0);
    for (int i = 0; i < 4; i++) {
        if (tri[i] < 0.02) continue;
        float w, d = max(tube(p, i, w), 0.0);
        vec3 to = vec3(0.0, 0.0, 0.35 + 0.42 * float(i)) - p;
        c += hue_[i] * (0.45 + 0.55 * max(dot(n, normalize(to)), 0.0)) / (0.12 + 3.0 * d + 7.0 * d * d);
    }
    return c * (0.10 + 0.42 * u_play);
}

// a wall's picture: side 0 left, 1 right, 2 floor, 3 ceiling; uv along it (z first), w a pixel there
float wall(int side, vec2 uv, vec2 w) {
    float run = u_bar * 4.0;
    int deal = int(mod(float(side) + phraseNo * 1.0, 4.0));
    if (side == 2) return opart(0, uv * 4.0 + vec2(0.0, 0.5), 0.0, w * 4.0);
    if (deal == 0) return opart(0, uv * 4.0, 0.0, w * 4.0);
    if (deal == 1) return 0.5 + 0.5 * oaWave(max(abs(uv.x + 0.35), abs(uv.y)) * 4.2 - run * 0.5, max(w.x, w.y) * 4.2);   // squares, running
    if (deal == 2) return opart(3, uv.yx * 3.2, run * 0.25, w.yx * 3.2);
    return opart(2, uv * 5.0, 0.8 * u_hat, w * 5.0);
}

// the room's inside where a ray leaves it: its colour, lit
vec3 walls(vec3 ro, vec3 rd, float reach, float px, out vec3 p, out vec3 n) {
    vec3 half_ = vec3(room, BACK), inv = 1.0 / (abs(rd) + 1e-6), far = vec3((half_.xy - ro.xy * sign(rd.xy)) * inv.xy, rd.z > 0.0 ? (BACK - ro.z) * inv.z : (ro.z + 6.0) * inv.z);
    float t = min(far.x, min(far.y, far.z));
    p = ro + rd * t;
    float c = (reach + t) * px;
    vec3 col, lamp = vec3(0.25, room.y - 0.12, -0.9);
    vec2 edge = room - abs(p.xy);
    if (far.z <= min(far.x, far.y)) {
        n = vec3(0.0, 0.0, -sign(rd.z));
        if (rd.z < 0.0) return vec3(0.02);
        // the back wall: flat colour in a chequered frame, frames of black running into it
        float in_ = min(edge.x, edge.y), ink = opart(0, p.xy * 8.0, 0.0, vec2(c * 8.0));
        float lines = oaWave(in_ * 5.0 - u_bar * 2.0, c * 5.0);
        vec3 flat_ = mix(rootHue, hue_[1], 0.5 + 0.5 * p.y / room.y);
        col = flat_ * (0.16 + 1.0 * u_voice) * mix(1.0, 0.45, step(0.0, lines) * step(0.13, in_));
        col = in_ < 0.13 ? vec3(ink * 0.75) : col;
    } else {
        bool side = far.x < far.y;
        n = side ? vec3(-sign(rd.x), 0.0, 0.0) : vec3(0.0, -sign(rd.y), 0.0);
        float facing = max(abs(dot(rd, n)), 0.03);
        vec2 uv = side ? p.zy : p.zx, w = c * vec2(1.0 / facing, 1.0 + 0.2 / facing);
        int which = side ? (rd.x < 0.0 ? 0 : 1) : (rd.y < 0.0 ? 2 : 3);
        float ink = wall(which, uv, w);
        float flips = floor(u_snare_n + 0.5) - (p.z < swapHead ? 1.0 : 0.0);
        if (mod(flips, 2.0) > 0.5) ink = 1.0 - ink;
        vec3 white = mix(vec3(0.86, 0.87, 0.95), rootHue * 1.15, u_crash);
        col = white * ink + rootHue * 0.35 * u_crash * (1.0 - ink) + 0.006;
        col += rootHue * 0.8 * exp(-pow((p.z - swapHead) * 2.2, 2.0)) * step(-3.0, swapHead);        // the swap's front
    }
    // a lamp with the ring's shadow, corners darker, the triangles' colour
    vec3 l = lamp - p;
    float dl = length(l), lit = max(dot(n, l / dl), 0.0) / (0.55 + 0.22 * dl * dl);
    if (n.z == 0.0) {
        float dark = smoothstep(0.0, 0.5, min(max(edge.x, edge.y), 0.6)) * 0.5 + 0.5;
        col *= (0.17 + 0.95 * lit * shadow(p + n * 0.01, lamp)) * dark + spill(p, n);
    }
    // light along the edges
    float beam = min(length(edge), length(vec2(min(edge.x, edge.y), BACK - p.z)));
    vec3 bc = mix(hue_[2], rootHue, 0.5 + 0.5 * sin(p.z * 2.0));
    col = mix(col, bc * (0.45 + 1.1 * u_hat), oaInk(beam - 0.022, c * 1.5));
    col += bc * (0.05 + 0.35 * u_hat) * exp(-beam * 11.0);
    return col;
}

vec3 look(vec3 ro, vec3 rd, float px) {
    vec3 col = vec3(0.0), through = vec3(1.0);
    float reach = 0.0;
    for (int bounce = 0; bounce < 2; bounce++) {
        vec3 inv = 1.0 / (abs(rd) + 1e-6);
        float end = min(min((room.x - ro.x * sign(rd.x)) * inv.x, (room.y - ro.y * sign(rd.y)) * inv.y), rd.z > 0.0 ? (BACK - ro.z) * inv.z : (ro.z + 6.0) * inv.z);
        float t = bounce == 0 ? 0.35 : 0.02, d = 1.0, near[4] = float[4](9.0, 9.0, 9.0, 9.0), w;
        int what = 0;
        bool hit = false;
        for (int i = 0; i < 96; i++) {
            vec3 p = ro + rd * t;
            d = map(p, what);
            for (int k = 0; k < 4; k++) near[k] = min(near[k], what == 3 + k ? max(d, 0.0) : tube(p, k, w));
            if (d < 0.0006 * (1.0 + t)) { hit = true; break; }
            t += d * 0.85;
            if (t > end) break;
        }
        vec3 glow = vec3(0.0), here, p, n;
        for (int k = 0; k < 4; k++) if (tri[k] > 0.02) glow += hue_[k] * exp(-max(near[k], 0.0) * 13.0);
        col += through * glow * (0.04 + 0.38 * u_play);
        if (!hit) { here = walls(ro, rd, reach, px, p, n); }
        else {
            p = ro + rd * t;
            n = normalAt(p);
            float c = (reach + t) * px, facing = max(dot(n, -rd), 0.1), phi;
            vec3 lamp = vec3(0.25, room.y - 0.12, -0.9), l = lamp - p, q = pose * p;
            float dl = length(l), lit = max(dot(n, l / dl), 0.0) / (0.45 + 0.18 * dl * dl);
            float fill = 0.30 + 0.25 * max(-n.z, 0.0), shine = pow(max(dot(reflect(rd, n), l / dl), 0.0), 40.0);
            if (what == 1) {
                vec2 sec;
                ring(q, phi, sec);
                bool flat_ = abs(sec.x) > abs(sec.y);
                float across = (flat_ ? sec.y : sec.x) / thick, wide = c / facing;
                // its four faces: zebra, colour, chequer, colour
                if (flat_ && sec.x > 0.0) here = vec3(0.95) * opart(1, vec2(phi * 40.0 / OA_TAU, 0.0), 0.0, vec2(wide * 40.0 / OA_TAU / RING, 0.0));
                else if (flat_) here = vec3(0.95) * opart(0, vec2(phi * 28.0 / OA_TAU, across * 1.25 + 0.25), 0.0, vec2(wide * 28.0 / OA_TAU / RING, wide * 1.25 / thick));
                else here = (sec.y > 0.0 ? rootHue : hue_[1]) * (0.75 + 0.25 * across);
                here = mix(here, vec3(1.0), 0.35 * u_crash);
            } else if (what == 2) {
                vec3 g = q - vec3(RING, 0.0, 0.0);
                float r = max(abs(g.x), abs(g.y)) / (thick * 1.30 + 0.03);
                here = abs(g.z) > 0.10 ? vec3(0.95) * (0.5 + 0.5 * oaWave(r * 2.5, c * 2.5 / thick))
                                       : foil(atan(g.y, g.x) / OA_TAU * 2.0 + u_bar, u_hue, 0.5);
            } else {
                // a tube: a white core between two bands of its colour, black outside
                int k = what - 3;
                tube(p, k, w);
                float ww = c / TUBE / facing, core = oaInk(abs(w) - 0.28, ww), band = oaInk(abs(w) - 0.72, ww);
                float side = abs(n.z) > 0.5 ? 1.0 : 0.0;
                vec3 on = mix(hue_[k] * (0.35 + 1.0 * u_play), vec3(1.0), core * (0.25 + 0.75 * u_play));
                here = mix(hue_[k] * (0.25 + 0.8 * u_play), mix(vec3(0.015), on, band), side);
            }
            if (what < 3) here = here * (fill + 0.95 * lit + 0.8 * spill(p, n)) + 0.35 * shine;
        }
        bool mirror_ = hit ? what < 3 : n.y > 0.5;
        col += through * here;
        if (!mirror_ || u_gloss <= 0.0) break;
        through *= u_gloss * (0.18 + 0.82 * pow(1.0 - max(dot(n, -rd), 0.0), 4.0));
        reach += length(p - ro);
        ro = p + n * 0.006;
        rd = reflect(rd, n);
    }
    return col;
}

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    build();
    // the lunge: nearer and wider at once, so the ring keeps its size and the walls fly past
    float lunge = 1.0 - 0.36 * u_kick * u_kick, lens = 1.95 * lunge, back = STAND * lunge;
    float sway = OA_TAU * u_bar / 8.0;
    vec3 ro = vec3(0.22 * sin(sway), 0.13 * sin(sway * 0.5 + 0.6), -back);
    vec3 f = normalize(vec3(0.0) - ro), r = normalize(cross(vec3(0.0, 1.0, 0.0), f)), up = cross(f, r);
    float roll = 0.05 * sin(sway * 0.5);
    vec3 r2 = r * cos(roll) + up * sin(roll);
    up = up * cos(roll) - r * sin(roll);
    if (flying()) { ro = flyEye(); f = normalize(flyTo() - ro); r = normalize(cross(vec3(0.0, 1.0, 0.0), f)); up = cross(f, r); r2 = r; }
    float half_ = 0.5 * min(iResolution.x, iResolution.y), px = 1.0 / (half_ * lens * float(AA));
    vec3 col = vec3(0.0);
    for (int i = 0; i < AA * AA; i++) {
        vec2 o = (vec2(float(i % AA), float(i / AA)) + 0.5) / float(AA) - 0.5;
        vec2 uv = (fragCoord + o - 0.5 * iResolution.xy) / half_ - vec2(0.0, flying() ? 0.0 : u_high);
        uv = flyUv(uv, 1.95);
        col += clamp(look(ro, normalize(f * lens + r2 * uv.x + up * uv.y), px), 0.0, 1.0);
    }
    fragColor = vec4(pow(col / float(AA * AA), vec3(0.88)), 1.0);
}
